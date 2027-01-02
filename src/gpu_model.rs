//! GPU decode forward for the architectures in `config::arch`. Routed experts resident in the expert cache run on the GPU; the
//! rest run on the CPU (`cpu_moe`) while the GPU computes hits and the shared expert. Mirrors `model.rs`.

pub mod qwen4_codec;
pub mod kvbits;
use crate::config::LayerKind;
use crate::cpu_worker::{CpuWorker, TMAX};

/// Slots that `step_rows` decodes in one forward (its graphs are keyed by up to this many slots); `TMAX` is the
/// wider limit of a multi-token verify.
pub const STEP_ROWS: usize = 4;
pub fn step_rows_max() -> usize {
    static N: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| std::env::var("STRATA_STEP_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(STEP_ROWS).clamp(1, TMAX - 1));
    *N
}
/// Lazily grown scratch that does not depend on the model's shapes: the CUDA gemmd slot (16 MiB) and split-K slot (16 MiB).
const LAZY_FIXED: usize = 32 << 20;

/// VRAM the expert slots leave beyond `--vram-margin` for scratch the backend allocates lazily after them: the fixed
/// slots plus the int8 activation buffer of `q8_x`, which holds `rows x cols x 11/8` bytes for the widest GEMM input
/// (the hyper-connection read of Qwen4-35B-A3B takes its `hc_n * n_embd` = 8192 columns: 44 MiB at a 4096-token chunk),
/// and the MoE gate's copy of the routed experts' input, `n_embd` columns.
fn prefill_gemm_cols(c: &crate::config::ModelConfig) -> [usize; 12] {
    let (df_fc, df_ne, df_q, df_ff) = c.dflash.as_ref().map_or((0, 0, 0, 0), |dc| {
        (dc.target_layer_ids.len() * c.n_embd, dc.n_embd, dc.n_head * dc.head_dim, dc.n_ff)
    });
    let eg_fc = if c.eagle3.is_some() { 3 * c.n_embd } else { 0 };
    [c.n_embd, c.hc_n * c.n_embd, c.n_head * c.head_dim, c.n_ff, c.n_ff_exp, c.n_ff_shexp, c.ssm_d_inner, df_fc, df_ne, df_q, df_ff, eg_fc]
}

fn lazy_scratch(c: &crate::config::ModelConfig, chunk_rows: usize) -> usize {
    let cols = prefill_gemm_cols(c).into_iter().max().unwrap_or(0);
    LAZY_FIXED + (chunk_rows * cols * 11).div_ceil(8) + (chunk_rows * c.n_embd * 11).div_ceil(8)
}

/// Bytes of the growable int8 activation scratch (`q8_x`) for a prefill chunk of `chunk_rows` tokens: the larger
/// of the widest dense GEMM input (including DFlash/EAGLE3 projections) and the MoE down projection.
fn q8_prefill_bytes(c: &crate::config::ModelConfig, chunk_rows: usize) -> usize {
    let q8 = |cols: usize| if cols.is_multiple_of(128) { cols + cols / 8 + cols / 4 } else { 0 };
    let dense = prefill_gemm_cols(c).into_iter().map(q8).max().unwrap_or(0);
    let moe_down = if c.is_moe() { c.n_expert_used * q8(c.n_ff_exp) } else { 0 };
    chunk_rows * dense.max(moe_down)
}

/// Shared backend-aware lazy activation/Q8 scratch reservation used by `GpuModel` load placement.
fn lazy_scratch_for_backend(gpu_name: &str, c: &crate::config::ModelConfig, chunk_rows: usize) -> usize {
    match gpu_name {
        "cuda" | "hip" => lazy_scratch(c, chunk_rows),
        "vulkan" => lazy_scratch(c, chunk_rows).saturating_sub(LAZY_FIXED / 2),
        _ => 0,
    }
}

/// Total VRAM bytes of one copy of recurrent/DeltaNet state (`conv` + `s`) for layers in `range`.
fn recurrent_state_bytes(c: &crate::config::ModelConfig, range: std::ops::Range<usize>) -> anyhow::Result<usize> {
    let delta_layers = c.layers[range].iter().filter(|&&k| k == LayerKind::Delta).count();
    let channels = c.ssm_d_inner + 2 * c.ssm_n_group * c.ssm_d_state;
    let conv_elems = c.ssm_conv.saturating_sub(1) * channels;
    let state_elems = c.ssm_dt_rank * c.ssm_dv() * c.ssm_d_state;
    let per_delta = (conv_elems + state_elems) * std::mem::size_of::<f32>();
    delta_layers
        .checked_mul(per_delta)
        .context("recurrent state VRAM budget overflow")
}

/// Positions a slot's attention KV starts with when it grows on demand (`GpuModel::kv_need`).
const KV_START: usize = 512;
/// The start when the slots do not all fit at `KV_START`.
const KV_MIN: usize = 256;
/// Growth attempts at smaller sizes after a slot's K/V found no VRAM for the size it wanted (`GpuModel::kv_reserve`):
/// each halves the step from the cap it has. A prompt reserves its whole length at once, so without these a failure
/// at the reserve leaves the slot at `KV_START`, too small for a window.
const KV_LADDER: usize = 4;
/// A sliding K/V window drops rows in multiples of this, so a row has the alignment of its position to every period
/// the kernels index by: the QSA ring (32) and PLE ring (16), and the QSA mask words of 128 positions, which the
/// prefill attention reads per 32-key group (with 16-key tiles, HIP at head_dim 256, a tile at an odd 16 reads the
/// bits of the next 4 blocks; a drop of 32 moved where that lands and changed the output).
const KV_DROP_STEP: usize = 128;
/// Bound on exact image-source preservation records (pending/committed L3 identities and live archive leases).
/// Kept small alongside the bounded S5c queue and evicted FIFO with the lease dropped on supersession.
const IMAGE_PRESERVATION_MAX: usize = 4;

/// The old buffers stay live until every replacement has been allocated.
fn kv_replacement_bytes(bytes: usize, cap: usize, new: usize) -> usize {
    bytes / cap * new
}

/// Aim to leave the full placement margin and 64 MiB slack after allocating the replacements.
fn kv_growth_shrink(need: usize, free: usize, vram_margin: usize) -> usize {
    crate::gpu_arena::DeviceBudget::reclaim_for_growth(need, free, vram_margin, 64 << 20)
}
use crate::backend::{att_gqa_min, ATT_SPLITS, Backend, Buf, GpuTensor};
use crate::slot_archive::{ArchiveEntry, Lease};
use crate::expert_cache::ExpertCache;
use crate::model::Model;
use crate::ops::Sampler;
use crate::quant::GgmlType;
use anyhow::{bail, ensure, Context};
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::time::Duration;

/// Hits and misses of one layer's routing read from the mailbox (a slot < 0 is an expert on the CPU). R1 prints
/// their sum per run; `record` and the hit rate use the same numbers.
fn tally(routing: &[(i32, f32, i32)]) -> (usize, usize) {
    let misses = routing.iter().filter(|x| x.2 < 0).count();
    (routing.len() - misses, misses)
}

/// The decode attention `gq_min` for `nt` tokens from position `pos`. The kernels pick the regime per token; when all
/// tokens fall on one side of ATT_GQA_MIN, i32::MAX (one head per block) or 0 (GQA) gives the same result and lets the
/// backend launch only the kernel that works.
fn gq_min(pos: usize, nt: usize) -> i32 {
    let m = att_gqa_min();
    if pos + nt < m as usize { i32::MAX } else if pos + 1 >= m as usize { 0 } else { m }
}

/// A growth of a slot's K/V that found no VRAM and left the slot as it was (`GpuModel::kv_resize`): the caller may
/// keep a sliding window of the rows the slot has instead (`GpuModel::kv_reserve`).
#[derive(Debug)]
struct KvNoRoom(String);
impl std::fmt::Display for KvNoRoom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(&self.0) }
}
impl std::error::Error for KvNoRoom {}

/// Tests: a growth of a slot's K/V past this many positions finds no VRAM (`GpuModel::kv_resize`).
#[cfg(test)]
static KV_FAIL_ABOVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);

/// The narrower of two attention windows (0: none).
fn win_min(a: usize, b: usize) -> usize { if a == 0 || b == 0 { a.max(b) } else { a.min(b) } }

fn decode_needs_attq(input: crate::backend::GemvInput, ty: GgmlType, backend: &str, out_gemm: bool, rotated: bool) -> bool {
    // A zero result routes through mv instead of gemvq. CUDA's single-token BF16
    // gemv can then select STRATA_SK and change the reduction order.
    !out_gemm && !rotated && (input == crate::backend::GemvInput::Q8_32 || (ty == GgmlType::BF16 && backend == "cuda"))
}

use crate::gpu_arena::weights as arena;
mod adapters;
mod dense_stream;
mod dense_stream_runtime;
mod host_share;
pub mod pipe;
mod prefill;
mod slot;

/// The archive segmented-restore source abstraction (see [`GpuModel::restore_segmented_from`]).
pub use slot::SegmentSource;
/// The sink trait behind [`GpuModel::save_segmented_to`]; the archive's channel sink implements it.
pub use slot::SegmentSink;
/// Host-only serializer of a parked prompt state into the existing v2 segment payloads (no GPU access).
pub use slot::write_parked_spill;
/// A unified restore that would reclaim non-empty slots; the `/slots/{id}` route maps it to `409 Conflict`.
pub use slot::EvictionConflict;

pub mod pf_prof;
pub mod rpc;

pub use dense_stream::{
    CoordinatedPlacement, DensePlacementPlan, DenseStreamBudget, DenseStreamStats,
    OptimizedPlacement, PlacementEvaluation, WeightStreamConfig, WeightStreamMode,
};
use dense_stream::DenseStream;
#[cfg(test)]
use dense_stream::StreamFault;

use host_share::{HOST_BLOCKS, HostShare};

/// A tensor `GpuModel::load_part` never uploads: the PLE table stays on the CPU.
fn cpu_only(name: &str) -> bool { name == "per_layer_token_embd.weight" }

/// What is allocated in device memory after the expert slots and has no budget of its own: the prefetch's i32 per
/// token per expert used, `HostShare`'s hidden buffer, and the hyper-connection counts. Each takes an allocation of its
/// own, which HIP rounds to 2 MiB and Vulkan gives its own block, so the reserve adds a granule per buffer. The prefill
/// scratch is not in it (`small` covers it); the worker's mailbox is host memory on HIP and a BAR buffer on Vulkan.
fn after_pools(gpu: &dyn Backend, m: &Model, streaming: bool) -> usize {
    let c = &m.cfg;
    let mut buffers = 0usize;
    let mut bytes = 0usize;
    if c.is_moe() && gpu.moe_prefetch_supported()
        && std::env::var("STRATA_MOE_PREFETCH").is_ok_and(|v| v != "0") {
        buffers += 1;
        bytes += 4 * (c.n_layer + 1) * c.n_expert_used;
    }
    if HostShare::will_build(m, gpu) {
        buffers += 1;
        bytes += HostShare::device_bytes(m);
    }
    if c.hc_n > 0 { buffers += 1 }
    if !streaming && dense_prefetch_mib(gpu, c) > 0 {
        buffers += 1;
        bytes += 16 * DENSE_PF_MAX * c.n_layer;
    }
    (buffers << 21) + bytes
}

/// A tensor `GpuModel::load_part` converts on upload (`Backend::upload`): F16 to F32. Expert tensors (`*_exps.`) are
/// copied raw and keep their type.
fn f32_up(name: &str, ty: GgmlType) -> bool { ty == GgmlType::F16 && !name.contains("_exps.") && !name.starts_with("dflash.") }

/// The weight types a GPU load of `g` leaves for the kernels, in the order first seen: `cpu_only` tensors skipped,
/// `f32_up` tensors rewritten as `backend::upload_type` stores them, and tensors `load_part`'s gate rejects left out
/// (the load itself then fails). Used by the Vulkan shared-memory preflight; no model is loaded.
pub fn gpu_weight_types(g: &crate::gguf::Gguf) -> Vec<GgmlType> {
    let mut v: Vec<GgmlType> = vec![];
    for t in g.tensors.values() {
        if cpu_only(&t.name) { continue; }
        let Ok(ty) = GgmlType::from_u32(t.ty) else { continue };  // load_part rejects the tensor
        let ty = if f32_up(&t.name, ty) { crate::backend::upload_type(ty) } else { ty };
        if ty.gpu("vulkan") && !v.contains(&ty) { v.push(ty); }  // F16 has no kernels: load_part rejects it
    }
    v
}

/// Scratch rows for `hc_read` and `ple`: the decode buffers (`GpuModel::hc_at`) or the prefill slab, where `gemm`
/// runs their matrices as dense GEMMs over the chunk. `hq` 0: no int8 copy of h.
#[derive(Clone, Copy)]
struct HcAt { xn: u64, xnq: u64, lo: u64, hg: u64, inj: u64, h: u64, hq: u64, emb: u64, pk: u64, pq: u64, pg: u64, pn: u64, pv: u64, gemm: bool }

/// The PLE gates and normalized conv input for `nt` rows at `x` with PLE input `emb`, into `a.pk`..`pn`.
fn ple_prep(g: &dyn Backend, c: &crate::config::ModelConfig, pl: &Ple, x: u64, emb: u64, nt: usize, a: &HcAt) -> anyhow::Result<()> {
    let (ne, hc, d) = (c.n_embd, c.hc_n, c.hc_n * c.n_embd);
    let hmv = |w: &GpuTensor, xs: u64, xstr: usize, y: u64, ys: usize| -> anyhow::Result<()> {
        if a.gemm { g.gemm_dense(w, nt, xs, xstr, y, ys, 0) } else if nt == 1 { g.gemv(w, xs, y) } else { g.gemvn(w, xs, xstr, y, ys, nt) }
    };
    hmv(&pl.key, emb, ne, a.xn, d)?;
    g.rms_norm_streams(a.xn, pl.norm_key.ptr, a.pk, ne, hc, nt, c.eps, 0)?;
    g.rms_norm_streams(x, pl.norm_query.ptr, a.pq, ne, hc, nt, c.eps, 0)?;
    hmv(&pl.value, emb, ne, a.pv, ne)?;
    g.ple_gate(a.pk, a.pq, a.pv, a.pg, ne, hc, nt)?;
    g.rms_norm_streams(a.pg, pl.norm_conv.ptr, a.pn, ne, hc, nt, c.eps, 0)?;
    Ok(())
}

/// The PLE block for `nt` rows at `x`, PLE input `emb`, conv ring `ring`. `step` holds the position of row 0. `tile` > 0
/// runs `tile` rows a slice from position `pos0`, so `a.pk`..`pv` need only `tile` rows.
#[allow(clippy::too_many_arguments)]
fn ple_block(g: &dyn Backend, c: &crate::config::ModelConfig, pl: &Ple, x: u64, emb: u64, ring: u64, step: u64,
             ple_step: &Buf, pos0: i32, nt: usize, tile: usize, a: &HcAt) -> anyhow::Result<()> {
    let (ne, d) = (c.n_embd, c.hc_n * c.n_embd);
    if tile > 0 && tile < nt {
        // Tiled: the PLE temporaries (`pk`..`pv`) hold `tile` rows, so the block runs `tile` rows at a time in place.
        // The conv ring carries across slices as it does across chunks; the per-row math is unchanged.
        for r0 in (0..nt).step_by(tile) {
            let cnt = tile.min(nt - r0);
            let (xs, es) = (x + 4 * (r0 * d) as u64, emb + 4 * (r0 * ne) as u64);
            g.put(&[pos0 + r0 as i32, 0], ple_step, 0)?;
            ple_prep(g, c, pl, xs, es, cnt, a)?;
            g.ple_conv(xs, a.pg, a.pn, pl.conv.ptr, ring, ple_step.addr(), d, cnt)?;
        }
        return Ok(());
    }
    ple_prep(g, c, pl, x, emb, nt, a)?;
    g.ple_conv(x, a.pg, a.pn, pl.conv.ptr, ring, step, d, nt)
}


enum Mixer {
    Delta {
        qkv: GpuTensor, gate: GpuTensor, beta: GpuTensor, alpha: GpuTensor, dt_bias: GpuTensor, a: GpuTensor,
        /// Conv and DeltaNet states per slot (`use_slot`).
        conv_w: GpuTensor, norm: GpuTensor, out: GpuTensor, conv: Vec<Buf>, s: Vec<Buf>,
        /// Conv and DeltaNet checkpointed snapshots (`sc`, `ss`) + saved verify inputs (`y`, `b`, `g`) for strided
        /// rollback, one set per slot so a slot's last verify survives another slot's verify (`--parallel`).
        snap: Option<Vec<Snap>>,
    },
    /// `kc`, `vc`: the KV cache per slot.
    Attn { q: GpuTensor, k: GpuTensor, v: GpuTensor, qn: Option<GpuTensor>, kn: Option<GpuTensor>, gate: Option<GpuTensor>, o: GpuTensor, kc: Vec<Buf>, vc: Vec<Buf>, qsa: Option<Qsa>, sink: Option<GpuTensor> },
}

/// A cache that follows the slot capacity (`kv_cap`) and must be resized with it: an attention layer of `self.layers`,
/// or the MTP draft head's layer when that is the nextn block. The EAGLE3 head is allocated at `ctx` and never resized.
#[derive(Clone, Copy)]
enum KvTarget { Layer(usize), Mtp }

/// One slot's DeltaNet rollback scratch (`Mixer::Delta::snap`).
struct Snap { sc: Buf, ss: Buf, y: Buf, b: Buf, g: Buf }

/// QSA indexer of an attention layer (qwen4exp, see `Model::qsa`): projections and norms, the pooled keys (128 floats
/// per block of 4 positions, one buffer per slot) and the byte offset of this layer's 32 rows in `QsaBufs::ring`.
struct Qsa { kp: GpuTensor, qp: GpuTensor, kn: GpuTensor, qn: GpuTensor, pool: Vec<Buf>, ring: u64 }

/// QSA scratch shared by the layers: raw indexer keys of each layer's last 32 positions (`QSA_RING` floats a layer)
/// and their copy at `save_state`, block scores (rows of `nbs`), cell lists (rows of `sst`: decode rows 0 .. `TMAX`,
/// prefill rows 0 .. the chunk under `STRATA_QSA_GATHER`), prefill masks (rows of `mw` words).
struct QsaBufs { stats: Option<prefill::GatherStats>, ring: Vec<Buf>, saved: Vec<Buf>, score: Buf, sel: Buf, mask: Buf, top: usize, nbs: usize, sst: usize, mw: usize }

/// Positions a QSA pool block covers, the indexer head size and heads (the kernels' QSA_D and QSA_H).
const QSA_POOL: usize = 4;
const QSA_D: usize = 128;
const QSA_H: usize = 4;
const QSA_RING: usize = 32 * QSA_D;
/// Query rows per `qsa_select` launch in prefill (score rows).
const QSA_ROWS: usize = 64;
/// CUDA, HIP and Vulkan can select the QSA gather kernel from an eligible prompt position; a windowed slot or a
/// backend without a compatible gather implementation stays on the masked/tile path. HIP retains its existing
/// `STRATA_QSA_GATHER` policy and default. CUDA is experimental and opt-in through `STRATA_CUDA_QSA_GATHER`; unset
/// or zero leaves masked attention as the default. Vulkan is experimental and opt-in through `STRATA_VK_QSA_GATHER`;
/// unset or zero leaves the tile sweep as the default.

struct Shared { gate_inp: Option<GpuTensor>, gate: GpuTensor, up: GpuTensor, down: GpuTensor }

/// One adapter's `ffn_down_exps` factors of a layer for `lora_rows`: A (nexp x rank x n_ff_exp) and B (nexp x n_embd x
/// rank) as f32, and m = scale * alpha / rank.
struct LoraDown { mult: f32, rank: usize, nexp: usize, a: Buf, b: Buf }

enum Ffn {
    Dense { gate: GpuTensor, up: GpuTensor, down: GpuTensor },
    Moe { router: GpuTensor, shared: Option<Shared>, bias: Option<GpuTensor> },
}

/// Minimum ticket buffer size for fused `hc_write_norm`: `clear=true` needs one zeroed u32 per token, and the buffer
/// is sized to the prefill chunk (`chunk.max(HC_CNT)`); chunks larger than the buffer run the two kernels.
const HC_CNT: usize = 64;

/// Tokens of `hc_write_norm`'s ticket buffer: one zeroed u32 per prefill chunk token, at least `HC_CNT` (0 without HC).
fn hc_cnt_len(c: &crate::config::ModelConfig, ctx: usize, chunk: usize) -> usize {
    if c.hc_n > 0 { chunk.min(ctx).max(HC_CNT) } else { 0 }
}

/// qwen4exp hyper-connection read weights (`{p}norm/down/up/inject.weight`, see `Model::hc_read`).
struct HcRead { norm: GpuTensor, down: GpuTensor, up: GpuTensor, inject: Option<GpuTensor> }

/// qwen4exp PLE block weights (see `Model::ple`); `conv` as f32 [channel][tap].
struct Ple { key: GpuTensor, value: GpuTensor, norm_key: GpuTensor, norm_query: GpuTensor, norm_conv: GpuTensor, conv: GpuTensor }

/// `attn_norm` / `post_norm` for a plain residual; `hc` (attention and FFN reads) for hyper-connections.
/// Buffers of `step_batch`: positions (2 ints a row), the KV cache addresses of each row's slot (2 a row, per
/// layer) for `rows` rows; logits and argmax for `cap` rows; attention partials for `cap` rows at `ATT_SPLITS`
/// splits (more rows fit at fewer splits).
/// `dense`: every layer attention and a dense FFN (the forward of `batch_rows`); else `prefill_chunk` in rows mode.
struct Batch { dense: bool, cap: usize, rows: usize, step: Buf, kvt: Buf, logits: Buf, amax: Buf, attp: Buf }

/// SenseNova-Loop manifold-constrained hyper-connection (mHC) router (`mhc_attn` or `mhc_ffn`).
#[derive(Clone)]
struct MhcRouter { weight: GpuTensor, buf: Buf, out_dim: usize }

/// `Backend::dense_prefetch`'s ranges: `DENSE_PF_MAX` pairs (address, bytes) of `u64` per layer in `table`, `n` of them
/// in use for layer `il - first`.
struct DensePf { table: Buf, n: Vec<usize> }

const DENSE_PF_MAX: usize = 8;

/// `STRATA_DENSE_PREFETCH` in MiB (default 48, 0: off), where the backend has the kernel and the model has experts.
/// Qwen4-35B-A3B on gfx1201: 48, 64 and 96 MiB all decode 2 % faster; 48 reads the least.
const DENSE_PF_MIB: usize = 48;
fn dense_prefetch_mib(gpu: &dyn Backend, c: &crate::config::ModelConfig) -> usize {
    if !c.is_moe() || !gpu.dense_prefetch_supported() { return 0 }
    std::env::var("STRATA_DENSE_PREFETCH").ok().and_then(|v| v.parse().ok()).unwrap_or(DENSE_PF_MIB)
}

/// What the layer's attention or DeltaNet reads first, in reading order: the hyper-connection read, then the mixer's
/// projections. Each range is cut to what is left of `cap` bytes.
fn dense_ranges(l: &Layer, mut cap: usize) -> Vec<(u64, usize)> {
    let mut ts: Vec<&GpuTensor> = Vec::new();
    if let Some([r, _]) = &l.hc { ts.extend([&r.down, &r.up]); }
    match &l.mixer {
        Mixer::Delta { qkv, gate, beta, alpha, out, .. } => ts.extend([qkv, gate, beta, alpha, out]),
        Mixer::Attn { q, k, v, gate, o, .. } => { ts.extend([q, k, v]); ts.extend(gate.as_ref()); ts.push(o); }
    }
    let mut v = Vec::new();
    for t in ts.into_iter().take(DENSE_PF_MAX) {
        let n = t.bytes().min(cap) & !127;
        if n == 0 { continue }
        v.push((t.ptr, n));
        cap -= n;
    }
    v
}

struct Layer { attn_norm: Option<GpuTensor>, post_norm: Option<GpuTensor>, hc: Option<[HcRead; 2]>, mhc: Option<(u8, MhcRouter, MhcRouter)>, ple: Option<Ple>, mixer: Mixer, ffn: Ffn }

/// MTP draft head: the `nextn` block (layer n_layer) with its own KV cache and CPU worker.
/// Buffers for a copy of the DeltaNet (conv, s) states of `layers` (all or none).
/// `host`: in host memory where the backend has it (`Backend::host_buf`), as for the saved state of each of several
/// slots, which is copied only at a prompt's start and end; the VRAM goes to the slots' live state and the experts.
fn alloc_saved(g: &dyn Backend, layers: &[Layer], host: bool) -> anyhow::Result<Vec<(Buf, Buf)>> {
    let a = |n: usize| -> anyhow::Result<Buf> { match if host { g.host_buf(n)? } else { None } { Some(b) => Ok(b), None => g.alloc(n) } };
    saved_lens(layers).map(|(c, s)| Ok((a(c)?, a(s)?))).collect()
}

/// The lengths of the buffers `alloc_saved` makes: a pair for each recurrent layer.
fn saved_lens(layers: &[Layer]) -> impl Iterator<Item = (usize, usize)> + '_ {
    layers.iter().filter_map(|l| match &l.mixer { Mixer::Delta { conv, s, .. } => Some((conv[0].len(), s[0].len())), _ => None })
}

/// The request scope that state belongs to: the API-key owner and the optional conversation id. The live sequence,
/// the saved prefix, the system-prompt stash and a parked state each record their own scope, so the next request's
/// scope never changes what the installed state may be reused for.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Scope {
    pub owner: u64,
    pub conversation: Option<String>,
    /// Whether a runtime control vector was active when this state was installed. Kept in the scope so
    /// KV states produced with different control-vector settings never mix (cvec off by default).
    pub cvec: bool,
}

impl Scope {
    pub fn new(owner: u64, conversation: Option<&str>) -> Scope {
        Scope { owner, conversation: conversation.map(str::to_string), cvec: false }
    }

    pub fn with_cvec(mut self, cvec: bool) -> Scope {
        self.cvec = cvec;
        self
    }

    /// Legacy owner/conversation match (used by archive boundaries); cache matching compares the full scope.
    pub fn matches(&self, owner: u64, conversation: Option<&str>) -> bool {
        self.owner == owner && self.conversation.as_deref() == conversation
    }
}

/// Caller-held preservation proof for one slot overwritten or shrunk by an automatic archive restore.
///
/// An `L2` handle came from [`GpuModel::kv_pin_saved_state`] and must stay pinned until the restore finishes; an
/// `L3` lease came from a committed exact format-2 archive entry matching the slot's full saved boundary and must
/// stay alive through the restore transaction. The restore-only seam
/// [`GpuModel::kv_apply_archive_restore_plan`] revalidates every proof against the slot's current saved boundary
/// and that the archive lease is still live before authorizing any shrink; ordinary admission never accepts L3
/// proofs and keeps its L2-only save-before-shrink gate.
#[derive(Clone, Copy)]
pub enum SavedStateProof<'a> {
    /// A pinned exact-scope L2 copy of the slot's current saved state.
    L2 { slot: usize, handle: usize },
    /// A live lease on an exact committed format-2 L3 copy of the slot's current saved state.
    L3 { slot: usize, lease: &'a crate::slot_archive::Lease, scope: &'a Scope, tokens: &'a [u32], fingerprint: u64 },
}

impl SavedStateProof<'_> {
    fn slot(&self) -> usize {
        match self {
            SavedStateProof::L2 { slot, .. } | SavedStateProof::L3 { slot, .. } => *slot,
        }
    }
}

/// Fixed, bounded reason a real prompt-cache boundary missed the parked host-RAM prefix pool. Labels are the only
/// miss text logged or exported; no prompt, token, owner or conversation data is part of a reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParkedMissReason {
    ScopeMismatch,
    DivergencePosition,
    Capacity,
    Disabled,
}

impl ParkedMissReason {
    /// Fixed exposition order and complete label set (`scope_mismatch`, `divergence_position`, `capacity`, `disabled`).
    pub const ALL: [ParkedMissReason; 4] = [
        ParkedMissReason::ScopeMismatch,
        ParkedMissReason::DivergencePosition,
        ParkedMissReason::Capacity,
        ParkedMissReason::Disabled,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            ParkedMissReason::ScopeMismatch => "scope_mismatch",
            ParkedMissReason::DivergencePosition => "divergence_position",
            ParkedMissReason::Capacity => "capacity",
            ParkedMissReason::Disabled => "disabled",
        }
    }

    pub const fn index(self) -> usize {
        match self {
            ParkedMissReason::ScopeMismatch => 0,
            ParkedMissReason::DivergencePosition => 1,
            ParkedMissReason::Capacity => 2,
            ParkedMissReason::Disabled => 3,
        }
    }
}

/// Current parked host-RAM prompt-cache pool gauges and cumulative outcome counters since the model loaded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ParkedCacheSnapshot {
    pub entries: u64,
    pub bytes: u64,
    pub capacity_bytes: u64,
    pub hits: u64,
    pub misses: u64,
    /// Counts indexed by [`ParkedMissReason::index`] (`ALL` order); some misses have no provable reason.
    pub miss_reasons: [u64; 4],
    pub evictions: u64,
    pub restores: u64,
}

impl ParkedCacheSnapshot {
    pub fn miss_reason(&self, reason: ParkedMissReason) -> u64 { self.miss_reasons[reason.index()] }
}

/// The one fixed line logged for a parked-cache miss (at `STRATA_VERBOSE=1`): only the bounded reason or
/// `aggregate`, never request, token, owner or conversation data.
fn parked_miss_log_line(reason: Option<ParkedMissReason>) -> &'static str {
    match reason {
        Some(ParkedMissReason::ScopeMismatch) => "parked cache miss: scope_mismatch",
        Some(ParkedMissReason::DivergencePosition) => "parked cache miss: divergence_position",
        Some(ParkedMissReason::Capacity) => "parked cache miss: capacity",
        Some(ParkedMissReason::Disabled) => "parked cache miss: disabled",
        None => "parked cache miss: aggregate",
    }
}

/// Exact model/rope metadata captured at the snapshot boundary. A parked state loaded from a warm-start
/// `STRATAPC` file has none (the file has no archive fingerprint or slot rope offset), so it is never guessed into
/// an archive spill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SpillMeta {
    fingerprint: u64,
    rope_offset: i32,
}

/// Exact stable saved boundary captured before an image turn resets its source slot.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ImageBoundary {
    scope: Scope,
    tokens: Vec<u32>,
    fingerprint: u64,
    rope_offset: i32,
}

/// One bounded record of an image-source boundary preserved on the exact L3 path: either a pending handle-less
/// S5c job id (submitted for an oversize snapshot), a committed exact entry awaiting exact lookup, or a live lease
/// captured before the reset (with the exact committed entry) and transferred to the restore.
struct ImagePreservation {
    boundary: ImageBoundary,
    pending_job: Option<u64>,
    committed: bool,
    leased: Option<(ArchiveEntry, Lease)>,
}

/// What a matching return request gets from a committed image-source preservation record. `Leased` carries the
/// exact committed entry and the live lease captured before the image reset; `Committed` names the exact boundary
/// to lease via `lookup_exact_leased_conv` after an oversized S5c spill committed.
pub enum ImagePreservationRestore {
    Leased(ArchiveEntry, Lease),
    Committed { tokens: Vec<u32>, fingerprint: u64 },
}

/// One saved conversation state in the bounded host-RAM prompt-cache pool: its tokens, the PLE tokens before it,
/// the `slot` buffers and the KV rows of its positions in each attention layer, and the copied-payload byte total.
/// `sys`: the state right after a system prompt (`stash`). It is kept when a conversation that starts with it is parked,
/// and copied, not taken, when a prompt starts from it, so several system prompts stay reusable across conversations.
/// `scope` keeps the API-key owner and the optional conversation id, so a cached state cannot cross conversations.
#[derive(Clone)]
struct Parked {
    /// Prompt-cache keys for prefix matching and as the restored saved boundary (`Prompt::cache_keys` marks an
    /// image's first row with a top-bit hash).
    ids: Vec<u32>,
    /// Original live token ids for the same `ids.len()` rows (no image cache markers), restored into `history`.
    history: Vec<u32>,
    scope: Scope,
    parts: Vec<PartCopy>,
    sys: bool,
    /// Copied slot + KV payload bytes (not Rust metadata), computed once when the entry is built.
    bytes: usize,
    /// Stable handle and monotonic access stamp assigned by the pool on insertion.
    handle: usize,
    last_used: u64,
    /// In-flight restore protection: pinned entries are never evicted, replaced or shadowed.
    pinned: bool,
    /// Exact archive/rope metadata captured when the state was snapshotted from the live slot; `None` for states
    /// read from a warm-start file.
    spill_meta: Option<SpillMeta>,
}

/// One part's share of a parked state: its history ring position, logical token rows, saved slot buffers and KV rows.
#[derive(Clone)]
struct PartCopy { ple_prev: [i64; 2], rows: usize, slot: Vec<Vec<u8>>, kv: Vec<Vec<u8>> }

impl Parked {
    fn new(ids: Vec<u32>, scope: Scope, parts: Vec<PartCopy>, sys: bool) -> Parked {
        let bytes = parts.iter().flat_map(|p| p.slot.iter().chain(&p.kv)).map(Vec::len).sum();
        let history = ids.clone();
        Parked { ids, history, scope, parts, sys, bytes, handle: 0, last_used: 0, pinned: false, spill_meta: None }
    }

    /// Attach the original live token history for the same rows as `ids`.
    fn with_history(mut self, history: Vec<u32>) -> Parked {
        debug_assert_eq!(history.len(), self.ids.len(), "parked history length must match ids");
        self.history = history;
        self
    }

    fn bytes(&self) -> usize { self.bytes }

    /// A payload copy for another pool entry (fresh handle/recency/pin assigned on insertion).
    fn clone_entry(&self) -> Parked {
        let mut pk = Parked::new(self.ids.clone(), self.scope.clone(), self.parts.clone(), self.sys)
            .with_history(self.history.clone());
        pk.spill_meta = self.spill_meta;
        pk
    }

    /// Whether two states hold the same buffers. A draft head present or set aside changes which the model has, so a
    /// state parked with one must not replace or shadow a state parked without it. Slot buffers are whole copies and
    /// their lengths compare directly; a KV copy holds one row per token of its own state, so what must match is the
    /// per-row width (the two states may hold different numbers of tokens).
    fn same_shape(&self, other: &Parked) -> bool {
        // A state with no tokens holds no rows, so a copy length says nothing about its width.
        if self.ids.is_empty() || other.ids.is_empty() { return false }
        self.parts.len() == other.parts.len()
            && self.parts.iter().zip(&other.parts).all(|(x, y)| {
                x.rows == self.ids.len() && y.rows == other.ids.len()
                    && x.slot.len() == y.slot.len() && x.slot.iter().zip(&y.slot).all(|(m, n)| m.len() == n.len())
                    && x.kv.len() == y.kv.len() && x.rows > 0 && y.rows > 0
                    && x.kv.iter().zip(&y.kv).all(|(m, n)| m.len() % x.rows == 0
                        && n.len() % y.rows == 0 && m.len() / x.rows == n.len() / y.rows)
            })
    }
}

/// Bounded host-RAM prompt-cache pool: owner-scoped entries with exact copied-payload byte accounting, deterministic
/// access-based LRU eviction under the global `--cache-ram` cap, and pins for in-flight restores.
#[derive(Default)]
struct ParkedPool {
    entries: Vec<Parked>,
    total_bytes: usize,
    next_handle: usize,
    clock: u64,
    hits: u64,
    misses: u64,
    miss_reasons: [u64; 4],
    evictions: u64,
    restores: u64,
    /// Entries evicted by the byte cap that are still offered to / in flight on the asynchronous archive spill.
    /// They keep their stable handle and stay lookup-eligible until a durable commit consumes them; a failed or
    /// cancelled spill returns them to the active pool when they still fit.
    pending_spill: std::collections::BTreeMap<usize, Parked>,
}

impl ParkedPool {
    fn clear(&mut self) { self.entries.clear(); self.pending_spill.clear(); self.total_bytes = 0; }
    fn len(&self) -> usize { self.entries.len() }
    fn is_empty(&self) -> bool { self.entries.is_empty() && self.pending_spill.is_empty() }
    #[cfg(test)]
    fn entries(&self) -> &[Parked] { &self.entries }
    #[cfg(test)]
    fn iter(&self) -> std::slice::Iter<'_, Parked> { self.entries.iter() }
    fn total_bytes(&self) -> usize { self.total_bytes }
    #[cfg(test)]
    fn pending_spill_len(&self) -> usize { self.pending_spill.len() }
    fn index_of(&self, handle: usize) -> Option<usize> { self.entries.iter().position(|p| p.handle == handle) }
    fn get(&self, handle: usize) -> Option<&Parked> {
        self.entries.iter().find(|p| p.handle == handle)
            .or_else(|| self.pending_spill.get(&handle))
    }
    fn pending_is_pinned(&self, handle: usize) -> bool {
        self.pending_spill.get(&handle).is_some_and(|p| p.pinned)
    }
    fn pending_spill(&mut self, entry: Parked) {
        self.pending_spill.insert(entry.handle, entry);
    }
    fn remove_pending(&mut self, handle: usize) -> Option<Parked> {
        self.pending_spill.remove(&handle)
    }

    /// Pin an entry so target/victim snapshots during an in-flight restore cannot evict or replace it.
    fn pin(&mut self, handle: usize) -> bool {
        if let Some(i) = self.index_of(handle) {
            self.entries[i].pinned = true;
            return true;
        }
        if let Some(p) = self.pending_spill.get_mut(&handle) {
            p.pinned = true;
            return true;
        }
        false
    }
    fn unpin(&mut self, handle: usize) {
        if let Some(i) = self.index_of(handle) {
            self.entries[i].pinned = false;
        } else if let Some(p) = self.pending_spill.get_mut(&handle) {
            p.pinned = false;
        }
    }

    /// Advance an entry's monotonic access stamp (no wall clock); equal stamps tie-break on the stable handle.
    fn touch(&mut self, handle: usize) -> bool {
        if let Some(i) = self.index_of(handle) {
            self.clock += 1;
            self.entries[i].last_used = self.clock;
            return true;
        }
        if let Some(p) = self.pending_spill.get_mut(&handle) {
            self.clock += 1;
            p.last_used = self.clock;
            return true;
        }
        false
    }

    /// Remove an entry by stable handle and return it, updating the exact byte total.
    fn consume(&mut self, handle: usize) -> Option<Parked> {
        if let Some(i) = self.index_of(handle) {
            let entry = self.entries.remove(i);
            self.total_bytes -= entry.bytes;
            return Some(entry);
        }
        self.pending_spill.remove(&handle)
    }

    /// Longest entry matching the exact `Scope` whose tokens are a prefix of `prefix` and whose buffers pass `fits`.
    /// Returns `(tokens, stable handle)`; ties prefer the most recently used entry, then the newest handle.
    fn best_prefix<F>(&self, scope: &Scope, prefix: &[u32], fits: F) -> Option<(usize, usize)>
    where F: Fn(&Parked) -> bool {
        self.entries.iter().chain(self.pending_spill.values())
            .filter(|p| p.scope == *scope && prefix.starts_with(&p.ids) && fits(p))
            .max_by_key(|p| (p.ids.len(), p.last_used, p.handle))
            .map(|p| (p.ids.len(), p.handle))
    }

    /// Exact-scope, exact-token entry in the **active** L2 map only (never an evicted/spill-pending entry) whose
    /// buffers pass `fits`. Ties prefer the most recently used entry, then the newest handle.
    fn exact_active<F>(&self, scope: &Scope, ids: &[u32], fits: F) -> Option<usize>
    where F: Fn(&Parked) -> bool {
        self.entries.iter()
            .filter(|p| p.scope == *scope && p.ids == ids && fits(p))
            .max_by_key(|p| (p.last_used, p.handle))
            .map(|p| p.handle)
    }

    /// Entries sorted by recency (most recent first) with the stable handle as tie-break.
    fn recent(&self, n: usize) -> Vec<&Parked> {
        let mut v: Vec<&Parked> = self.entries.iter().collect();
        v.sort_by(|a, b| b.last_used.cmp(&a.last_used).then_with(|| b.handle.cmp(&a.handle)));
        v.truncate(n);
        v
    }
    fn recent_has_state(&self, scope: &Scope, ids: &[u32], n: usize) -> bool {
        self.recent(n).iter().any(|p| p.scope == *scope && p.ids == ids)
    }

    /// Insert an entry under `cap`: preserve the `sys` stash bit and same-shape/prefix replacement rules, assign a
    /// stable handle and access stamp, account its cached payload bytes, and evict deterministic LRU entries until
    /// within the cap. An oversized entry or one that cannot fit beside pinned entries is a miss and changes nothing.
    #[cfg(test)]
    fn insert(&mut self, entry: Parked, cap: usize) -> bool {
        self.insert_with_evictions(entry, cap).0
    }

    /// [`Self::insert`], also returning the LRU victims in eviction order with their stable handles so the caller
    /// can offer them to the asynchronous archive spill before they are dropped.
    fn insert_with_evictions(&mut self, entry: Parked, cap: usize) -> (bool, Vec<Parked>) {
        let (accepted, evicted, _) = self.insert_with_evictions_handle(entry, cap);
        (accepted, evicted)
    }

    /// [`Self::insert_with_evictions`], also returning the accepted entry's stable handle.
    fn insert_with_evictions_handle(&mut self, mut entry: Parked, cap: usize) -> (bool, Vec<Parked>, Option<usize>) {
        if entry.bytes > cap {
            crate::detail!("park: a {}-token state needs {} B, cache_ram is {cap} B: not parked",
                entry.ids.len(), entry.bytes);
            return (false, Vec::new(), None)
        }
        // A system-prompt state stays when a longer conversation that starts with it is parked. The scope keeps it
        // within the API-key owner and the conversation that created it. Only a state of the same shape is replaced
        // or shadowed: one parked with the draft head aside must not drop the one parked with it, which a later
        // text prompt can still use.
        let inherit_sys = self.entries.iter().any(|old| old.sys && old.scope == entry.scope
            && old.ids == entry.ids && old.same_shape(&entry));
        entry.sys |= inherit_sys;
        // An in-flight restore pins its candidate: a new state must not replace or shadow it.
        if self.entries.iter().any(|old| old.pinned && old.scope == entry.scope
            && old.ids == entry.ids && old.same_shape(&entry))
        {
            crate::detail!("park: the matching state is pinned by an in-flight restore; not parked");
            return (false, Vec::new(), None)
        }
        let pinned_bytes: usize = self.entries.iter().filter(|p| p.pinned).map(|p| p.bytes).sum();
        if pinned_bytes.saturating_add(entry.bytes) > cap {
            crate::detail!("park: {} B does not fit beside {pinned_bytes} B pinned in cache_ram {cap} B: not parked",
                entry.bytes);
            return (false, Vec::new(), None)
        }
        let mut removed_bytes = 0usize;
        self.entries.retain(|old| {
            let shadowed = old.scope == entry.scope && old.same_shape(&entry)
                && (old.ids == entry.ids || (!old.sys && entry.ids.starts_with(&old.ids)));
            if shadowed && !old.pinned {
                removed_bytes += old.bytes;
                false
            } else {
                true
            }
        });
        self.total_bytes -= removed_bytes;
        let handle = self.next_handle;
        self.next_handle += 1;
        self.clock += 1;
        entry.handle = handle;
        entry.last_used = self.clock;
        entry.pinned = false;
        self.total_bytes += entry.bytes;
        self.entries.push(entry);
        let mut dropped = 0usize;
        let mut evicted = Vec::new();
        while self.total_bytes > cap {
            let victim = self.entries.iter().enumerate()
                .filter(|(_, p)| !p.pinned)
                .min_by_key(|(_, p)| (p.last_used, p.handle))
                .map(|(i, _)| i);
            let Some(i) = victim else { break };
            let removed = self.entries.remove(i);
            self.total_bytes -= removed.bytes;
            self.evictions = self.evictions.saturating_add(1);
            dropped += 1;
            evicted.push(removed);
        }
        crate::detail!("park: {} states, {} of {cap} B, {dropped} evicted", self.entries.len(), self.total_bytes);
        (true, evicted, Some(handle))
    }

    /// Return a failed/cancelled spill candidate to the active pool with its original stable handle and recency, if
    /// it can fit without exceeding `cap`. The state stays retryable instead of disappearing on a queue failure.
    fn restore_pending(&mut self, handle: usize, cap: usize) -> bool {
        let Some(entry) = self.pending_spill.remove(&handle) else { return false };
        if entry.bytes > cap || self.index_of(handle).is_some() {
            return false;
        }
        if self.entries.iter().any(|old| old.pinned && old.scope == entry.scope
            && old.ids == entry.ids && old.same_shape(&entry))
        {
            return false;
        }
        let pinned_bytes: usize = self.entries.iter().filter(|p| p.pinned).map(|p| p.bytes).sum();
        if pinned_bytes.saturating_add(entry.bytes) > cap {
            return false;
        }
        let shadowed = |old: &Parked| old.scope == entry.scope && old.same_shape(&entry)
            && (old.ids == entry.ids || (!old.sys && entry.ids.starts_with(&old.ids)));
        let shadowed_bytes: usize = self.entries.iter()
            .filter(|old| !old.pinned && shadowed(old)).map(|p| p.bytes).sum();
        let base = self.total_bytes.saturating_sub(shadowed_bytes).saturating_add(entry.bytes);
        let need = base.saturating_sub(cap);
        let mut victim_handles = std::collections::BTreeSet::new();
        if need > 0 {
            let mut candidates: Vec<(u64, usize, usize)> = self.entries.iter().enumerate()
                .filter(|(_, old)| !old.pinned && !shadowed(old))
                .map(|(i, old)| (old.last_used, old.handle, i))
                .collect();
            candidates.sort_by_key(|&(stamp, h, _)| (stamp, h));
            let mut freed = 0usize;
            for (_, handle, i) in candidates {
                if freed >= need { break; }
                freed += self.entries[i].bytes;
                victim_handles.insert(handle);
            }
            if freed < need { return false; }
        }
        self.evictions = self.evictions.saturating_add(victim_handles.len() as u64);
        self.entries.retain(|old| !(victim_handles.contains(&old.handle)
            || (!old.pinned && shadowed(old))));
        self.entries.push(entry);
        self.total_bytes = self.entries.iter().map(|p| p.bytes).sum();
        true
    }

    /// Read-only miss classification from the current pool contents. Never touches recency or mutates an entry.
    /// `None` is an aggregate miss: a cold pool or one where the four bounded reasons are not provable.
    fn classify_miss<F>(&self, scope: &Scope, prefix: &[u32], cap: usize, fits: F) -> Option<ParkedMissReason>
    where F: Fn(&Parked) -> bool {
        if cap == 0 { return Some(ParkedMissReason::Disabled); }
        if self.entries.is_empty() { return None; }
        let (mut same_scope, mut same_prefix, mut same_fits, mut other_fits) = (false, false, false, false);
        for p in self.entries.iter().chain(self.pending_spill.values()) {
            let matches = prefix.starts_with(&p.ids);
            if p.scope == *scope {
                same_scope = true;
                if matches {
                    same_prefix = true;
                    if fits(p) { same_fits = true; }
                }
            } else if matches && fits(p) {
                other_fits = true;
            }
        }
        if !same_prefix {
            if other_fits { return Some(ParkedMissReason::ScopeMismatch); }
            if same_scope { return Some(ParkedMissReason::DivergencePosition); }
            return None;
        }
        if !same_fits { return Some(ParkedMissReason::Capacity); }
        None
    }

    fn record_hit(&mut self) { self.hits = self.hits.saturating_add(1); }
    fn record_restore(&mut self) { self.restores = self.restores.saturating_add(1); }
    fn record_miss(&mut self, reason: Option<ParkedMissReason>) {
        self.misses = self.misses.saturating_add(1);
        if let Some(r) = reason {
            let i = r.index();
            self.miss_reasons[i] = self.miss_reasons[i].saturating_add(1);
        }
    }

    fn snapshot(&self, capacity: usize) -> ParkedCacheSnapshot {
        ParkedCacheSnapshot {
            entries: self.len() as u64,
            bytes: self.total_bytes as u64,
            capacity_bytes: capacity as u64,
            hits: self.hits,
            misses: self.misses,
            miss_reasons: self.miss_reasons,
            evictions: self.evictions,
            restores: self.restores,
        }
    }
}

/// Host-only immutable snapshot of one parked prompt state offered to the asynchronous archive spill queue.
/// It carries the exact owner/conversation scope, model fingerprint and rope offset captured at snapshot time;
/// the worker serializes it with the existing v2 `STRKVSEG`/`STRRSEG` payloads and never touches the GPU.
#[derive(Clone)]
pub struct ParkedSpillJob {
    ids: Vec<u32>,
    scope: Scope,
    parts: Vec<PartCopy>,
    fingerprint: u64,
    rope_offset: i32,
    /// Stable L1 handle to consume on durable commit; `None` for an oversized state that was never in L1.
    handle: Option<usize>,
    bytes: usize,
}

impl ParkedSpillJob {
    pub fn handle(&self) -> Option<usize> { self.handle }
    pub fn bytes(&self) -> usize { self.bytes }
    pub fn tokens(&self) -> &[u32] { &self.ids }
    pub fn owner(&self) -> u64 { self.scope.owner }
    pub fn conversation(&self) -> Option<&str> { self.scope.conversation.as_deref() }
    pub fn fingerprint(&self) -> u64 { self.fingerprint }
    pub fn rope_offset(&self) -> i32 { self.rope_offset }
    /// Conservative upper bound of the committed archive entry's logical bytes (state file plus every KV segment
    /// file assuming none is deduplicated). Used by the spill writer to reserve no-eviction headroom before writing.
    pub fn archive_upper_bound(&self) -> anyhow::Result<u64> { slot::parked_spill_upper_bound(self) }

    /// Minimal single-part host-only job for tests and integrations without a live `GpuModel`. `slot` buffers are
    /// written as the `STRRSEG` payload; each entry of `kv_row_bytes` becomes one KV buffer with that row width.
    #[doc(hidden)]
    pub fn synthetic(
        tokens: Vec<u32>,
        owner: u64,
        conversation: Option<&str>,
        fingerprint: u64,
        handle: Option<usize>,
        slot: Vec<Vec<u8>>,
        kv_row_bytes: Vec<usize>,
    ) -> ParkedSpillJob {
        let rows = tokens.len();
        let kv = kv_row_bytes.into_iter().map(|row| vec![0u8; row.saturating_mul(rows)]).collect();
        let parts = vec![PartCopy { ple_prev: [-1, -1], rows, slot, kv }];
        let bytes = parts.iter().flat_map(|p| p.slot.iter().chain(&p.kv)).map(Vec::len).sum();
        ParkedSpillJob {
            ids: tokens,
            scope: Scope::new(owner, conversation),
            parts,
            fingerprint,
            rope_offset: 0,
            handle,
            bytes,
        }
    }
}

/// Outcome of one asynchronous spill job, returned on the model thread once the writer committed or failed.
#[derive(Clone, Debug)]
pub struct SpillCompletion {
    pub job_id: u64,
    pub handle: Option<usize>,
    pub ok: bool,
    pub error: Option<String>,
}

/// Non-blocking spill seam between the model thread and the server's bounded spill queue/archive worker.
/// Every method must return promptly: the request/model thread never waits for disk or the archive writer.
pub trait ParkedSpillSink: Send + Sync {
    /// Whether new spill work may be admitted right now (archive configured and not shut down).
    fn accepting(&self) -> bool;
    /// Reserve one job slot and `bytes` of queue payload credit without blocking. Returns a reservation id.
    fn reserve(&self, bytes: usize) -> Option<u64>;
    /// Release a reservation without submitting (snapshot failure, launch failure).
    fn release(&self, reservation: u64);
    /// Submit a prepared job using its reservation. Returns false when stopped/full/mismatched; the sink then
    /// releases the reservation and the caller drops the job. Never blocks on disk.
    fn try_submit(&self, job: ParkedSpillJob, reservation: u64) -> bool;
    /// Non-blocking poll of completed jobs. Credits for returned jobs are released by this call.
    fn poll_completions(&self) -> Vec<SpillCompletion>;
    /// Short read-only lookup of a committed exact format-2 entry matching the full boundary, returning its entry
    /// and a live lease. Never blocks on disk and never holds the archive lock across a wait; default none for
    /// model-only sinks.
    fn lease_exact(&self, _owner: u64, _conversation: Option<&str>, _tokens: &[u32], _fingerprint: u64)
        -> Option<(ArchiveEntry, Lease)> { None }
    /// Stop admission and cancel queued/in-flight work (shutdown cutoff).
    fn stop(&self) {}
}

/// Standalone EAGLE3 1-layer GPU weights and scratch buffers.
struct Eagle3Gpu {
    cfg: crate::config::Eagle3Config,
    fc: GpuTensor,
    output: GpuTensor,
    /// `[TMAX, 3 * n_embd]` concatenated hidden states extracted before `extract_layers`.
    feat: Buf,
    /// `[TMAX, n_embd]` output of `fc` for the last target forward.
    cur_g: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    att: Buf,
    attp: Buf,
    ge: Buf,
    ue: Buf,
}

struct DFlashConv {
    base: GpuTensor,
    proj: GpuTensor,
}

struct DFlash2Selector {
    hidden_proj: GpuTensor,
    h_proj: Buf,
    pred_raw: Vec<u8>,
    pred_ty: GgmlType,
    succ_raw: Vec<u8>,
    succ_ty: GgmlType,
    rank: usize,
    top_k: usize,
}

struct DSparkMarkov {
    w1_ty: GgmlType,
    w1_raw: Vec<u8>,
    w2: GpuTensor,
    rank: usize,
    w1buf: Buf,
    bias: Buf,
    amax: Buf,
    /// Dequantized DSpark confidence head: `conf_proj.weight` as `[n_embd + rank]` f32 + its bias.
    /// `None` when the draft ships no confidence head. Feature per position:
    /// `[normalized draft hidden(i); markov_w1[prev(i)]]`, conf = sigmoid(w · feat + b).
    conf: Option<(Vec<f32>, f32)>,
}

impl DFlash2Selector {
    fn dequant_codebook_row(raw: &[u8], ty: GgmlType, tok: u32, rank: usize, dst: &mut [f32]) {
        let rb = ty.row_bytes(rank as u64);
        let off = tok as usize * rb;
        if off + rb <= raw.len() {
            crate::quant::dequant_row(ty, &raw[off..off + rb], dst);
        } else {
            dst.fill(0.0);
        }
    }

    fn select_path_topk(
        &self,
        anchor_tok: u32,
        k_eff: usize,
        topk: &[(u32, f32)],
        k_top: usize,
        short_ids: Option<&[u32]>,
        h_proj: &[f32],
        out_mult: f32,
        smp: &mut Sampler,
    ) -> anyhow::Result<(Vec<u32>, Vec<Vec<(usize, f32)>>)> {
        let rank = self.rank;
        let mut pred = anchor_tok;
        let mut toks = Vec::with_capacity(k_eff);
        let mut q_dists = Vec::new();
        let mut pred_buf = [0f32; 256];
        let mut succ_buf = [0f32; 256];
        let mut q_buf = [0f32; 256];
        let mut scores_buf = [0f32; 32];
        let mut pred_heap = Vec::new();
        let mut succ_heap = Vec::new();
        let mut q_heap = Vec::new();
        let mut scores_heap = Vec::new();
        let pred_vec: &mut [f32] = if rank <= pred_buf.len() { &mut pred_buf[..rank] } else { pred_heap.resize(rank, 0.0); &mut pred_heap };
        let succ_vec: &mut [f32] = if rank <= succ_buf.len() { &mut succ_buf[..rank] } else { succ_heap.resize(rank, 0.0); &mut succ_heap };
        let q_vec: &mut [f32] = if rank <= q_buf.len() { &mut q_buf[..rank] } else { q_heap.resize(rank, 0.0); &mut q_heap };
        let scores: &mut [f32] = if k_top <= scores_buf.len() { &mut scores_buf[..k_top] } else { scores_heap.resize(k_top, 0.0); &mut scores_heap };

        for pos in 0..k_eff {
            let row_cands = &topk[pos * k_top..(pos + 1) * k_top];
            Self::dequant_codebook_row(&self.pred_raw, self.pred_ty, pred, rank, pred_vec);
            let hp = &h_proj[pos * rank..(pos + 1) * rank];
            for r in 0..rank {
                q_vec[r] = pred_vec[r] * hp[r];
            }
            let mut best_i = 0usize;
            let mut best_s = f32::NEG_INFINITY;
            for (j, &(idx_u32, u)) in row_cands.iter().enumerate() {
                let idx = idx_u32 as usize;
                let tok_id = short_ids.map_or(idx_u32, |ids| ids[idx]);
                Self::dequant_codebook_row(&self.succ_raw, self.succ_ty, tok_id, rank, succ_vec);
                let dot: f32 = q_vec.iter().zip(succ_vec.iter()).map(|(&a, &b)| a * b).sum();
                let s = u * out_mult + dot;
                scores[j] = s;
                if s > best_s {
                    best_s = s;
                    best_i = j;
                }
            }
            if smp.temp <= 0.0 {
                let chosen_idx = row_cands[best_i].0 as usize;
                pred = short_ids.map_or(chosen_idx as u32, |ids| ids[chosen_idx]);
                toks.push(pred);
            } else {
                let (loc_i, q_local) = smp.draft_dist(&scores[..row_cands.len()])?;
                let chosen_idx = row_cands[loc_i as usize].0 as usize;
                pred = short_ids.map_or(chosen_idx as u32, |ids| ids[chosen_idx]);
                toks.push(pred);
                let q_mapped = q_local
                    .into_iter()
                    .map(|(j, p)| {
                        let idx = row_cands[j].0 as usize;
                        (short_ids.map_or(idx, |ids| ids[idx] as usize), p)
                    })
                    .collect();
                q_dists.push(q_mapped);
            }
        }
        Ok((toks, q_dists))
    }

    fn select_path(
        &self,
        anchor_tok: u32,
        k_eff: usize,
        logits: &[f32],
        row_len: usize,
        short_ids: Option<&[u32]>,
        h_proj: &[f32],
        out_mult: f32,
        smp: &mut Sampler,
    ) -> anyhow::Result<(Vec<u32>, Vec<Vec<(usize, f32)>>)> {
        let k_top = self.top_k.min(row_len).max(1);
        let rank = self.rank;
        let mut pred = anchor_tok;
        let mut toks = Vec::with_capacity(k_eff);
        let mut q_dists = Vec::new();
        let mut pred_vec = vec![0f32; rank];
        let mut succ_vec = vec![0f32; rank];
        let mut q_vec = vec![0f32; rank];
        let mut row_cands: Vec<(usize, f32)> = Vec::with_capacity(row_len);
        let mut scores = vec![0f32; k_top];

        for pos in 0..k_eff {
            let row = &logits[pos * row_len..(pos + 1) * row_len];
            row_cands.clear();
            for (idx, &v) in row.iter().enumerate() {
                row_cands.push((idx, v));
            }
            if row_cands.len() > k_top {
                row_cands.select_nth_unstable_by(k_top - 1, |a, b| b.1.total_cmp(&a.1));
                row_cands.truncate(k_top);
            }
            Self::dequant_codebook_row(&self.pred_raw, self.pred_ty, pred, rank, &mut pred_vec);
            let hp = &h_proj[pos * rank..(pos + 1) * rank];
            for r in 0..rank {
                q_vec[r] = pred_vec[r] * hp[r];
            }
            let mut best_i = 0usize;
            let mut best_s = f32::NEG_INFINITY;
            for (j, &(idx, u)) in row_cands.iter().enumerate() {
                let tok_id = short_ids.map_or(idx as u32, |ids| ids[idx]);
                Self::dequant_codebook_row(&self.succ_raw, self.succ_ty, tok_id, rank, &mut succ_vec);
                let dot: f32 = q_vec.iter().zip(&succ_vec).map(|(&a, &b)| a * b).sum();
                let s = u * out_mult + dot;
                scores[j] = s;
                if s > best_s {
                    best_s = s;
                    best_i = j;
                }
            }
            if smp.temp <= 0.0 {
                let chosen_idx = row_cands[best_i].0;
                pred = short_ids.map_or(chosen_idx as u32, |ids| ids[chosen_idx]);
                toks.push(pred);
            } else {
                let (loc_i, q_local) = smp.draft_dist(&scores[..row_cands.len()])?;
                let chosen_idx = row_cands[loc_i as usize].0;
                pred = short_ids.map_or(chosen_idx as u32, |ids| ids[chosen_idx]);
                toks.push(pred);
                let q_mapped = q_local
                    .into_iter()
                    .map(|(j, p)| {
                        let idx = row_cands[j].0;
                        (short_ids.map_or(idx, |ids| ids[idx] as usize), p)
                    })
                    .collect();
                q_dists.push(q_mapped);
            }
        }
        Ok((toks, q_dists))
    }
}

/// One Transformer block of a standalone DFlash block-diffusion draft model.
struct DFlashLayer {
    attn_norm: GpuTensor,
    q: GpuTensor,
    k: GpuTensor,
    v: GpuTensor,
    qn: GpuTensor,
    kn: GpuTensor,
    o: GpuTensor,
    post_norm: GpuTensor,
    gate: GpuTensor,
    up: GpuTensor,
    down: GpuTensor,
    attn_conv: Option<DFlashConv>,
    mlp_conv: Option<DFlashConv>,
    kc: Vec<Buf>,
    vc: Vec<Buf>,
    is_swa: bool,
}

/// Standalone DFlash parallel block-diffusion draft model GPU weights, KV cache, and scratch.
struct DFlashGpu {
    cfg: crate::config::DFlashConfig,
    fc: GpuTensor,
    hidden_norm: GpuTensor,
    norm: GpuTensor,
    layers: Vec<DFlashLayer>,
    /// `[TMAX, n_target_layers * n_embd]` concatenated post-layer target hidden states.
    feat: Buf,
    /// hc stream gate for the mean collapse (all large => plain mean), `[hc_n * n_embd]`.
    dfg: Buf,
    /// hc-mean collapse output, `[TMAX, n_embd]`.
    dfm: Buf,
    /// `[TMAX, n_embd]` projected & normalized `target_hidden = hidden_norm(fc(feat))` from the last forward.
    th: Buf,
    x: Buf,
    h: Buf,
    h2: Buf,
    conv_dyn: Buf,
    q: Buf,
    k: Buf,
    v_ctx: Buf,
    k_ctx: Buf,
    att: Buf,
    attp: Buf,
    ge: Buf,
    ue: Buf,
    ctx_step: Buf,
    step_swa: Buf,
    step_full: Buf,
    selector: Option<DFlash2Selector>,
    markov: Option<DSparkMarkov>,
    /// Number of verified target tokens already committed into `layers[*].kc/vc`.
    pos: usize,
    /// Number of verified target rows (`0..=TMAX`) in `th` waiting to be committed to `layers[*].kc/vc`.
    pend_ctx: usize,
    short: Option<Shortlist>,
    short_oob: std::cell::Cell<u64>,
    use_short: std::cell::Cell<bool>,
    cur_block: std::cell::Cell<usize>,
    low_streak: std::cell::Cell<u8>,
    /// Draft length that follows acceptance under `STRATA_DFLASH_GATE` (the #154 controller); unused otherwise.
    gate: std::cell::Cell<DraftGate>,
}

/// For an offloaded eight-token DFlash2 block, two consecutive complete misses
/// switch to one draft. Two successful probes restore the configured depth.
fn dflash_probe(block: usize, streak: u8, accepted: usize) -> (usize, u8) {
    let probing = block == 2;
    if probing != (accepted > 0) { return (block, 0); }
    if streak == 0 { return (block, 1); }
    (if probing { 8 } else { 2 }, 0)
}

struct Shortlist {
    buf: Buf,
    ids: Vec<u32>,
    in_set: Vec<bool>,
}

/// Upload a raw-pointer kernel operand (norm gamma, conv base) strictly as F32 device storage.
/// Converts F16/BF16 (or any scaled/non-F32 tensor) via `to_f32()` so kernels reading raw `f32*`
/// pointers never misinterpret BF16 or quantized bytes as F32.
fn upload_f32_operand(gpu: &dyn Backend, arena: &arena::WeightArena, t: &crate::weights::Tensor<'_>) -> anyhow::Result<GpuTensor> {
    if t.ty == GgmlType::F32 && t.scale == 1.0 {
        return arena.upload_with_use(gpu, t, crate::backend::WeightUse::Other);
    }
    let f = t.to_f32();
    let b = gpu.alloc(f.len() * std::mem::size_of::<f32>())?;
    gpu.put(&f, &b, 0)?;
    Ok(GpuTensor::new(GgmlType::F32, t.rows, t.cols, b))
}

/// The draft file's metadata sizes the DFlash buffers and the kernels write its tensors' outputs through raw
/// addresses, so the two must agree (and fit the target's shared buffers) before anything is allocated.
pub(crate) fn dflash_check(m: &Model, dc: &crate::config::DFlashConfig, backend: &str) -> anyhow::Result<()> {
    let c = &m.cfg;
    let (ne, q, kv, hd, ff) = (dc.n_embd, dc.n_head * dc.head_dim, dc.n_head_kv * dc.head_dim, dc.head_dim, dc.n_ff);
    ensure!(dc.n_layer > 0 && ne == c.n_embd && hd > 0 && dc.n_head_kv > 0 && dc.n_head.is_multiple_of(dc.n_head_kv) && dc.n_head > 0
        && dc.n_rot <= hd && ff > 0 && (dc.mask_token_id as usize) < c.n_vocab,
        "draft model: bad DFlash metadata (layers {}, embd {ne} for a {} target, heads {}/{}x{hd}, rope {}, ff {ff}, mask token {})",
        dc.n_layer, c.n_embd, dc.n_head, dc.n_head_kv, dc.n_rot, dc.mask_token_id);
    let dim_mat = |name: String, rows: usize, cols: usize| -> anyhow::Result<()> {
        let t = m.w.get(&name)?;
        // Auxiliary drafts bypass the target GGUF type check. F16 is expanded on upload when needed.
        ensure!(t.ty == GgmlType::F16 || t.ty.gpu(backend),
            "draft model: {name} has type {}, which the {backend} backend does not support yet", t.ty.name());
        ensure!(t.rows == rows && t.cols == cols, "draft model: {name} is {}x{}, its metadata needs {rows}x{cols}", t.rows, t.cols);
        Ok(())
    };
    let check_raw_f32_ty = |name: &str, t: &crate::weights::Tensor<'_>| -> anyhow::Result<()> {
        // Raw-pointer operands (norms, conv bases) are always converted to F32 on upload; reject
        // arbitrary quantized/matrix storage types here rather than misinterpreting raw bytes.
        ensure!(matches!(t.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16),
            "draft model: {name} has type {}, expected F32, F16, or BF16 for raw F32 kernel operand", t.ty.name());
        ensure!(t.data.len() >= t.rows.saturating_mul(t.row_bytes()),
            "draft model: {name} is truncated ({} bytes for {}x{} {})", t.data.len(), t.rows, t.cols, t.ty.name());
        Ok(())
    };
    let dim_f32 = |name: String, rows: usize, cols: usize| -> anyhow::Result<()> {
        let t = m.w.get(&name)?;
        check_raw_f32_ty(&name, &t)?;
        ensure!(t.rows == rows && t.cols == cols, "draft model: {name} is {}x{}, its metadata needs {rows}x{cols}", t.rows, t.cols);
        Ok(())
    };
    dim_mat("dflash.fc.weight".into(), ne, dc.target_layer_ids.len() * c.n_embd)?;
    for n in ["hidden_norm", "norm"] { dim_f32(format!("dflash.{n}.weight"), 1, ne)?; }
    let (k, g) = (dc.conv_kernel_size, dc.conv_group_size);
    ensure!(k == 0 || (g > 0 && ne.is_multiple_of(g)), "draft model: conv group size {g} does not divide {ne}");
    for il in 0..dc.n_layer {
        let l_f32 = |s: &str, rows, cols| dim_f32(format!("dflash.blk.{il}.{s}.weight"), rows, cols);
        let l_mat = |s: &str, rows, cols| dim_mat(format!("dflash.blk.{il}.{s}.weight"), rows, cols);
        for (s, rows, cols) in [("attn_norm", 1, ne), ("ffn_norm", 1, ne), ("attn_q_norm", 1, hd), ("attn_k_norm", 1, hd)] {
            l_f32(s, rows, cols)?;
        }
        for (s, rows, cols) in [("attn_q", q, ne), ("attn_k", kv, ne), ("attn_v", kv, ne), ("attn_output", ne, q),
            ("ffn_gate", ff, ne), ("ffn_up", ff, ne), ("ffn_down", ne, ff)] {
            l_mat(s, rows, cols)?;
        }
        if k > 0 {
            for s in ["attn_conv", "mlp_conv"] {
                l_mat(&format!("{s}_proj"), 2 * k * (ne / g), ne)?;
                let bname = format!("dflash.blk.{il}.{s}_base.weight");
                let b = m.w.get(&bname)?;  // [2, K, H], indexed flat
                check_raw_f32_ty(&bname, &b)?;
                ensure!(b.rows * b.cols == 2 * k * ne, "draft model: layer {il} {s}_base has {} values, its metadata needs {}", b.rows * b.cols, 2 * k * ne);
            }
        }
    }
    if dc.selector_rank > 0 { dim_mat("dflash.selector.hidden_proj.weight".into(), dc.selector_rank, ne)?; }
    Ok(())
}

fn build_shortlist(m: &Model, gpu: &dyn Backend, output: Option<&GpuTensor>) -> anyhow::Result<Option<Shortlist>> {
    if std::env::var_os("STRATA_MTP_FULL_VOCAB").is_some() { return Ok(None); }
    let c = &m.cfg;
    if c.n_vocab <= 65536 || !gpu.supports_gemv_rows() { return Ok(None); }
    let Some(out) = output else { return Ok(None); };
    if out.ty.float_x() || out.adapter.is_some() { return Ok(None); }
    let Ok(crate::gguf::Value::Arr(arr)) = m.w.g.get("tokenizer.ggml.tokens") else { return Ok(None); };
    if arr.len() != c.n_vocab { return Ok(None); }

    let mut u2b = [0xFFFFu16; 512];
    for ch in (b'!'..=b'~').chain(0xA1..=0xAC).chain(0xAE..=0xFF) {
        u2b[ch as usize] = ch as u16;
    }
    let mut next_cp = 256usize;
    for b in 0..=255u8 {
        if u2b[b as usize] == 0xFFFF { u2b[next_cp] = b as u16; next_cp += 1; }
    }
    let decode_bpe = |s: &str| -> Vec<u8> {
        let mut raw = Vec::with_capacity(s.len());
        for ch in s.chars() {
            let cu = ch as usize;
            if cu < 512 && u2b[cu] != 0xFFFF { raw.push(u2b[cu] as u8); }
            else { return s.as_bytes().to_vec(); }
        }
        raw
    };

    let mut ids = Vec::with_capacity(c.n_vocab);
    let mut in_set = vec![false; c.n_vocab];
    for (i, v) in arr.iter().enumerate() {
        let Some(s) = v.as_str() else { return Ok(None); };
        let keep = i < 4096
            || s.starts_with("<|")
            || matches!(s, "<think>" | "</think>")
            || {
                let raw = decode_bpe(s);
                match std::str::from_utf8(&raw) {
                    Ok(txt) => txt.chars().all(|ch| (ch as u32) <= 0x03FF || (0x2000..=0x2BFF).contains(&(ch as u32))),
                    Err(_) => raw.len() <= 2,
                }
            };
        if keep {
            ids.push(i as u32);
            in_set[i] = true;
        }
    }
    if ids.is_empty() || ids.len() >= c.n_vocab * 4 / 5 { return Ok(None); }
    let gpu_ids: Vec<i32> = ids.iter().map(|&x| x as i32).collect();
    let buf = gpu.zeros::<i32>(gpu_ids.len())?;
    gpu.put(&gpu_ids, &buf, 0)?;
    Ok(Some(Shortlist { buf, ids, in_set }))
}

/// The draft-head state that belongs to one sequence (`MtpHead::slots`). The head's KV caches already live in `layer`,
/// one per slot; this is the scalar state that used to be single-sequence. The current slot's copy lives in the
/// `MtpHead` fields of the same names; `slots[cur]` is a stale placeholder, as `ngrams[ngram_cur]` is `None`.
struct MtpSlotState {
    /// Row 0 of the main model's `x` (or `eagle.cur_g`) at `save_state`.
    saved_x: Buf,
    /// Next draft-head entry position.
    pos: usize,
    /// Accepted drafts of the last `spec_step` whose draft head entries (from the main model's hidden rows 0..) are
    /// still to be written; the next `spec_step` writes them in its first draft pass.
    pend: Vec<u32>,
    /// Rows `0..nrows` of the main model's hidden state (`x`, or `eagle.cur_g`) from this slot's last forward. The
    /// next draft pass reads them here: under `--parallel` another slot's forward overwrites the shared `x`, so
    /// drafting from `x` would pair this slot's drafts with another sequence's hidden states.
    rows: Buf,
    /// How many rows of `rows` are valid; `0` means no row was kept (use the shared buffer).
    nrows: usize,
    /// 12-step rolling window of draft acceptance bits (LSB = latest step), used for adaptive speculative depth.
    adapt_window: u16,
    /// Remaining 1-token bypass steps before probing EAGLE3/MTP again on partially-resident MoE runs.
    adapt_skip: u8,
    /// Count of out-of-shortlist tokens seen in this sequence; >4 auto-disables shortlist cleanly.
    short_oob: std::cell::Cell<u64>,
    use_short: std::cell::Cell<bool>,
}

impl MtpSlotState {
    fn new(gpu: &dyn Backend, width: usize, use_short: bool) -> anyhow::Result<Self> {
        Ok(Self {
            saved_x: gpu.zeros::<f32>(width)?, pos: 0, pend: Vec::new(),
            rows: gpu.zeros::<f32>(TMAX * width)?, nrows: 0, adapt_window: 0x0FFF, adapt_skip: 0,
            short_oob: std::cell::Cell::new(0), use_short: std::cell::Cell::new(use_short),
        })
    }

    /// Forget the sequence's draft state (its KV rows are about to be cleared).
    fn clear(&mut self, use_short: bool) {
        self.pos = 0;
        self.pend.clear();
        self.nrows = 0;
        self.adapt_window = 0x0FFF;
        self.adapt_skip = 0;
        self.short_oob.set(0);
        self.use_short.set(use_short);
    }
}

struct MtpHead {
    /// Declared first so the worker thread is joined before any MTP GPU buffer is dropped.
    worker: Option<CpuWorker>,
    layer: Layer, eh_proj: Option<GpuTensor>, enorm: GpuTensor, hnorm: GpuTensor,
    /// The head's norm, or with hyper-connections its read (`nextn.hc_head_*`). Rows of `eh` and `x` are then per
    /// stream: hc_n times as wide.
    head_norm: Option<GpuTensor>, hc_head: Option<HcRead>,
    step_buf: Buf, emb: Buf, eh: Buf, x: Buf, pos: usize,
    eagle: Option<Eagle3Gpu>,
    /// Row 0 of the main model's `x` (or `eagle.cur_g`) at `save_state`.
    saved_x: Buf,
    /// Accepted drafts of the last `spec_step` whose draft head entries (from the main model's hidden rows 0..) are
    /// still to be written; the next `spec_step` writes them in its first draft pass.
    pend: Vec<u32>,
    /// See `MtpSlotState::rows`: the current slot's copy.
    rows: Buf,
    /// See `MtpSlotState::nrows`.
    nrows: usize,
    /// 12-step rolling window of draft acceptance bits (LSB = latest step), used for adaptive speculative depth.
    adapt_window: u16,
    /// Remaining plain/one-token bypass steps before probing MTP/EAGLE3 again after low acceptance.
    adapt_skip: u8,
    /// Sorted ASCII/Latin/Greek/Math/Code/Special vocab subset for fast MTP draft `lm_head` (`0.55 MB` index buffer).
    /// Shared and read-only: the per-sequence `short_oob`/`use_short` live in `MtpSlotState`.
    short: Option<Shortlist>,
    /// Count of out-of-shortlist tokens seen in the current sequence; >4 auto-disables shortlist cleanly.
    short_oob: std::cell::Cell<u64>,
    use_short: std::cell::Cell<bool>,
    /// The other slots' draft state (`use_slot`); `slots[cur]` is a stale placeholder, never the current state.
    slots: Vec<MtpSlotState>,
    /// Slot whose state the fields above hold.
    cur: usize,
}

impl MtpHead {
    /// Make slot `s`'s draft state current, exchanging it with the current one (`GpuModel::use_slot`).
    fn use_slot(&mut self, s: usize) {
        if s == self.cur || s >= self.slots.len() { return; }
        let q = &mut self.slots[s];
        std::mem::swap(&mut self.saved_x, &mut q.saved_x);
        std::mem::swap(&mut self.pos, &mut q.pos);
        std::mem::swap(&mut self.pend, &mut q.pend);
        std::mem::swap(&mut self.rows, &mut q.rows);
        std::mem::swap(&mut self.nrows, &mut q.nrows);
        std::mem::swap(&mut self.adapt_window, &mut q.adapt_window);
        std::mem::swap(&mut self.adapt_skip, &mut q.adapt_skip);
        std::mem::swap(&mut self.short_oob, &mut q.short_oob);
        std::mem::swap(&mut self.use_short, &mut q.use_short);
        // The state just moved into `slots[s]` belongs to the old current slot: keep it at that slot's index, and
        // leave the stale placeholder in `slots[s]` (the new current slot's entry).
        self.slots.swap(s, self.cur);
        self.cur = s;
    }
}

fn parse_mtp_adapt_thresh(s: &str) -> Option<(u32, u32)> {
    let mut it = s.split(',').filter_map(|p| p.trim().parse::<u32>().ok());
    Some((it.next()?, it.next()?))
}

fn graded_draft_len(k: usize, hits12: u32, hi: u32, mid: u32) -> usize {
    if hits12 >= hi { k } else if hits12 >= mid { k.min(2) } else { 1 }
}

/// Draft depth after the recent acceptance window. Partial-MoE runs are more sensitive because a verify pass can
/// spill experts to the CPU; fully resident runs only give up depth when acceptance has really collapsed.
/// Optional `STRATA_MTP_ADAPT_THRESH=hi,mid` (e.g. `7,5`) enables a graded curve on partially-resident MTP runs:
/// `hits12 >= hi` -> `k`, `hits12 >= mid` -> `k.min(2)`, else `1` (default `(11, 11)` matches prior behavior).
fn adaptive_draft_len(k: usize, hits12: u32, hits6: u32, partially_resident: bool, is_eagle: bool) -> usize {
    if k <= 1 { return k; }
    if partially_resident && !is_eagle {
        static THRESH: std::sync::OnceLock<(u32, u32)> = std::sync::OnceLock::new();
        let (hi, mid) = *THRESH.get_or_init(|| {
            std::env::var("STRATA_MTP_ADAPT_THRESH").ok().and_then(|s| parse_mtp_adapt_thresh(&s)).unwrap_or((11, 11))
        });
        return graded_draft_len(k, hits12, hi, mid);
    }
    let low = if partially_resident {
        hits12 < if is_eagle { 7 } else { 11 }
    } else {
        hits12 <= 2 && hits6 == 0
    };
    if low { 1 } else { k }
}

/// The acceptance gate's ceiling (`STRATA_DFLASH_GATE`): `--mtp` drafts, never more than the block can carry
/// (`block_size - 1`).
fn dflash_gate_max(k: usize, block_size: usize) -> usize {
    k.min(block_size.saturating_sub(1))
}

/// A DSpark draft length that follows acceptance (#154): one longer after a draft taken whole, one shorter after a
/// draft with nothing taken; a single rejected draft pauses drafting for `PAUSE` steps, then it tries one again.
/// Shared by the Inkling 2 DSpark path and the DFlash block path (`STRATA_DFLASH_GATE`).
/// ponytail: steps on the last verify only; weigh a moving acceptance against measured verify cost if this flaps.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct DraftGate { len: usize, pause: usize }

impl DraftGate {
    pub(crate) const PAUSE: usize = 16;

    /// Tokens to draft this step, at most `max` (0: step without a draft).
    pub(crate) fn take(&mut self, max: usize) -> usize {
        if self.pause > 0 { self.pause -= 1; return 0; }
        if self.len == 0 { self.len = max; }
        self.len.min(max)
    }

    /// `accepted` of `drafted` draft tokens were taken.
    pub(crate) fn feedback(&mut self, drafted: usize, accepted: usize, max: usize) {
        if drafted == 0 { return; }
        if accepted == drafted { self.len = (drafted + 1).min(max); }
        else if accepted == 0 && drafted == 1 { (self.len, self.pause) = (1, Self::PAUSE); }
        else if accepted == 0 { self.len = drafted - 1; }
    }
}

/// Whether a rejected speculative step should be followed by plain/one-token bypass steps. An MTP head pauses only once
/// its acceptance has collapsed, with experts partly on the CPU too: a head that drafts 3 tokens in 4 right often has 8
/// or fewer hits in a 12-step window, and pausing on that undrafted steps whose drafts paid. EAGLE3 keeps its threshold.
fn adaptive_pause_after_miss(hits12: u32, hits6: u32, partially_resident: bool, is_eagle: bool) -> bool {
    if partially_resident && is_eagle {
        hits12 <= 3 && hits6 <= 1
    } else {
        adaptive_draft_len(2, hits12, hits6, false, is_eagle) == 1
    }
}

/// What a slot keeps while another slot is current (`use_slot`): the `GpuModel` fields of the same names.
#[derive(Default)]
struct Seq { pos: usize, rope: i32, saved: Vec<(Buf, Buf)>, saved_pos: usize, saved_ids: Vec<u32>, saved_head: bool, history: Vec<u32>, live_scope: Scope, live_blocked: bool, saved_scope: Scope,
             checkpoints: Vec<Checkpoint>, snap_start: usize, snap_nt: usize,
             saved_owner: u64, reply_kept: bool, ple_prev: [i64; 2], saved_ple_prev: [i64; 2], ple_undo: ([i64; 2], Vec<u32>),
             #[cfg(feature = "cvec")]
             cvec_on: bool }

/// A saved state of a slot in host memory (see `GpuModel::checkpoints`): the tokens behind it and whose request they
/// belong to, and per pipeline part the buffers `save_state` fills (`slot`), with the position and the PLE tokens the
/// state had, and whether the control vector was on when it was computed (a state is only taken back under the
/// setting it was taken in, as for the saved and the parked states). The K/V rows of its positions stay in the
/// slot's cache and are not copied.
/// `sys`: the state at the end of the system prompt (`stash`) or the history before a kept reply (`save_reply_state`);
/// a slot keeps at most one of those. The others are context checkpoints taken while a prompt is prefilled
/// (`checkpoint`).
#[derive(Clone)]
struct Checkpoint { ids: Vec<u32>, scope: Scope, sys: bool, parts: Vec<CheckpointPart> }

/// One pipeline part's share of a `Checkpoint`.
#[derive(Clone)]
struct CheckpointPart { data: Vec<Vec<u8>>, pos: usize, ple_prev: [i64; 2] }

impl Checkpoint {
    /// The position of the state: the number of tokens behind it.
    fn n(&self) -> usize { self.ids.len() }

    /// The host memory it holds, in bytes.
    fn bytes(&self) -> usize { self.parts.iter().flat_map(|p| &p.data).map(Vec::len).sum::<usize>() + 4 * self.ids.len() }
}

// Design note, keeping checkpoints over a restart (not implemented): they would be a section after the `Parked`
// records of the files `write_states` writes (`.stratapc`, slot files): per entry its tokens, per part the position,
// the PLE tokens and the buffers, read back by `read_states` when they fit `slot_lens` as `parts_fit` checks a
// parked state. Without their K/V rows they would only serve a prompt that re-prefills their prefix, as the saved
// state does after `restore_slot`.

/// Maximum number of intermediate DeltaNet + conv state snapshots written during a multi-token verify pass.
/// Any rollback with `keep <= SNAP_MAX` restores directly via `dtod`; `keep > SNAP_MAX` restores `snap[SNAP_MAX - 1]`
/// and replays the remaining `keep - SNAP_MAX` accepted tokens in one batch pass.
pub const SNAP_MAX: usize = 16;
/// The longest n-gram drafts beside an MTP head on a DeltaNet model, where each one needs a snapshot.
const HYBRID_DRAFTS: usize = 3;
/// `--ctx-checkpoints` and `--checkpoint-min-step` defaults: on, 8 per slot, 4096 tokens apart.
pub const CK_DEFAULT: usize = 8;
pub const CK_STEP: usize = 4096;
pub const SNAP_STRIDE: usize = 4;

#[derive(Clone, Copy)]
struct PfAuto { min: usize, max: usize }

/// The thread registering the expert pages after load: told to stop and joined on drop, so it never registers into
/// a backend that is gone.
struct ExpertRegistration {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl ExpertRegistration {
    /// The registration on `thread`. One that could not be started (a limit on threads) costs only its speed: nothing is
    /// registered, and the copies go on through the ring.
    fn started(stop: std::sync::Arc<std::sync::atomic::AtomicBool>, thread: std::io::Result<std::thread::JoinHandle<()>>) -> Option<Self> {
        match thread {
            Ok(t) => Some(ExpertRegistration { stop, thread: Some(t) }),
            Err(e) => { crate::say!("warning: expert pages: not registered, the thread for it did not start ({e}); staging copies go through the ring"); None }
        }
    }
}

impl Drop for ExpertRegistration {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(t) = self.thread.take() { let _ = t.join(); }
    }
}

/// Register the expert pages, each a layer, an address and a length, until one is refused or `stop` is set, then say how much.
fn register_expert_pages(pages: impl Iterator<Item = (usize, usize, usize)>, pin: &dyn Fn(usize, usize) -> anyhow::Result<bool>,
                         stop: &std::sync::atomic::AtomicBool, how: &str) {
    let t0 = std::time::Instant::now();
    let mut bytes = 0usize;
    for (il, addr, len) in pages {
        if stop.load(std::sync::atomic::Ordering::Relaxed) { break; }
        match pin(addr, len) {
            Ok(true) => bytes += len,
            Ok(false) => break,
            Err(e) => { crate::say!("warning: registering the expert pages failed at layer {il} ({e:#}); the rest stage through the ring"); break; }
        }
    }
    if bytes > 0 { crate::say!("expert pages: registered {} MB with the device in {:.1} s{how} (staging copies DMA from them)", bytes >> 20, t0.elapsed().as_secs_f64()); }
}

/// `register_expert_pages` on this thread, for tensors that stay mapped longer than `gpu` lives. Neighbours share a page, which HIP registers only
/// once, so its ranges are of whole pages (`host_pins::ranges`).
fn register_at_load(gpu: &dyn Backend, pages: &[(usize, &[u8])], how: &str) {
    let tensors: Vec<&[u8]> = pages.iter().map(|p| p.1).collect();
    let layer = |s: usize, n: usize| pages.iter().find(|p| (s..s + n).contains(&(p.1.as_ptr() as usize))).map_or(0, |p| p.0);
    let ranges = crate::deepseek::host_pins::ranges(&tensors, gpu.pin_cold_only()).into_iter().map(|(s, n)| (layer(s, n), s, n));
    // SAFETY: every page holds bytes of a tensor.
    register_expert_pages(ranges, &|s, n| unsafe { gpu.pin_host_at(s, n) }, &std::sync::atomic::AtomicBool::new(false), how);
}

pub struct GpuModel<'a> {
    m: &'a Model<'a>,
    /// The expert pages' registration after load (`pin_host_bg`), held for its drop: declared before `gpu`, so it
    /// stops first.
    _expert_reg: Option<ExpertRegistration>,
    /// Declared before `gpu` (and also dropped first in `Drop::drop`) so the background CPU worker
    /// thread is joined before backend/buffer teardown and before `self.m`'s lifetime `'a` ends.
    worker: Option<CpuWorker>,
    /// The expert pages `--arena` holds in the mapped file (`Backend::copies_from_file`).
    _held: Option<crate::weights::HeldPages>,
    /// `STRATA_KV_HOST` prefill: VRAM copies of one host layer's K and V cache (see `load_part`).
    kv_stage: Option<(Buf, Buf)>,
    pub gpu: Box<dyn Backend>,
    kvbits: Option<Box<kvbits::Cache>>,
    qwen4_direct: Option<Box<qwen4_codec::shared::Direct>>,
    layers: Vec<Layer>,
    output_norm: Option<GpuTensor>,
    /// Hyper-connection read before the head (qwen4exp, in place of output_norm).
    output_hc: Option<HcRead>,
    /// None on all but the last part of a split model.
    output: Option<GpuTensor>,
    /// qwen4exp PLE: the normalized rows of the last 16 positions (see `ple_conv`), its copy at `save_state`, the two
    /// previous tokens for the n-gram hash and their copy. The rings are per slot (`cur` indexes them).
    ple_ring: Option<Vec<(Buf, Buf)>>,
    qsa: Option<QsaBufs>,
    ple_prev: [i64; 2],
    saved_ple_prev: [i64; 2],
    /// `ple_prev` before the last forward and that forward's tokens, for `rollback`.
    ple_undo: ([i64; 2], Vec<u32>),
    /// Scratch activations by name.
    bufs: HashMap<&'static str, Buf>,
    x: Buf,
    logits: Buf,
    /// Argmax of each logits row (greedy MTP: no full logits copy).
    amax: Buf,
    ids: Buf,
    slots: Buf,
    /// [position, CPU worker seq] for the current token, read by kernels so the graph can replay.
    step_buf: Buf,
    /// One [position, 0] pair for a PLE slice of a prefill chunk (`STRATA_PLE_TILE`).
    ple_step: Buf,
    /// [RoPE position, seq] for the current token when the RoPE position differs from the KV row (image prompts).
    rope_buf: Buf,
    /// RoPE position minus KV row for the next token (0 for text-only).
    pub rope_offset: i32,
    /// Set during an image token's `step_embed`: its M-RoPE positions [t, y, x, z] are in `mrope_buf`.
    mrope: bool,
    mrope_buf: Buf,
    /// Set while `prefill_chunk` runs image rows: segments (first row, rows, whether section s moves by one a row,
    /// else stays) and each segment's first M-RoPE positions as four [position, 0] pairs, put in `pf_mrope_buf`.
    pf_mrope: Option<(Vec<(usize, usize, [bool; 4])>, Vec<i32>)>,
    pf_mrope_buf: Option<Buf>,
    /// DeltaNet (conv, s) copies per recurrent layer and the position, for `restore_state`.
    saved: Vec<(Buf, Buf)>,
    saved_pos: usize,
    /// The tokens behind the saved state when `prefill_cached` saved it (else empty).
    saved_ids: Vec<u32>,
    /// Whether the saved state was captured with this part's draft head present: parked snapshots and the text
    /// draft-head take-back use it to tell head-shaped states from the head-aside image states.
    saved_head: bool,
    /// The full token history of the current slot (prompt and generated tokens), one per KV row in use.
    history: Vec<u32>,
    /// The prompt of the last `prefill_cached`, which `keep_reply` extends with the reply (empty after another prefill).
    reply_base: Vec<u32>,
    /// Position of the state `mark_reply` saved inside the reply (0: none), which `keep_reply` takes when the reply's
    /// trailing whitespace starts there.
    reply_mark: usize,
    /// The saved state is a reply `keep_reply` kept on top of the stash (the history before it). Swapped per slot.
    reply_kept: bool,
    /// Saved states of the current slot in host memory, by position (see `Checkpoint`; swapped per slot). One at most
    /// has `sys`: the host copy of the state at the end of the system prompt (`stash`), which a request whose history
    /// no longer extends the saved one (a rewritten or compacted conversation) restarts from. The others are the
    /// context checkpoints of the prompts prefilled since (`checkpoint`, `--ctx-checkpoints`), which a request that
    /// keeps only an earlier part of one resumes from. Their K/V rows stay in the slot's cache: they go when it is
    /// rewritten (`reset`, `unpark`, a sliding window), and those past the state a prompt starts from go with it.
    checkpoints: Vec<Checkpoint>,
    /// Bounded host-RAM prompt cache of saved states that a request with another history replaced (`park`).
    parked: ParkedPool,
    /// Asynchronous archive spill seam (server-owned queue) and its pending job-id → L1-handle map.
    spill_sink: Option<std::sync::Arc<dyn ParkedSpillSink>>,
    /// Bounded records of image-source saved boundaries preserved on the exact L3 path (issue #234).
    image_preservations: Vec<ImagePreservation>,
    pending_spills: std::collections::BTreeMap<u64, usize>,
    /// Completions deferred because their pending L1 candidate was pinned by an in-flight restore.
    deferred_spills: Vec<SpillCompletion>,
    /// Whose request `prefill_cached` serves (an API key's number): it reuses only states of the same owner, so one
    /// key cannot learn from the cached-token count or the response time what another key sent.
    pub owner: u64,
    /// The optional conversation id of the current request, scoped alongside `owner`.
    pub conversation: Option<String>,
    /// The owner of the saved state. Kept in sync with `saved_scope.owner` and swapped with the other per-slot state
    /// in `use_slot`.
    saved_owner: u64,
    /// The scope of the installed live history and of the saved prefix. Recorded when each state is installed, never
    /// derived from the next request.
    live_scope: Scope,
    /// Live history/KV computed before expert-cache growth: active replies keep decoding on it, but a new prompt must
    /// not reuse or extend it (its CPU/GPU expert placement changed).
    live_blocked: bool,
    saved_scope: Scope,
    #[cfg(feature = "cvec")]
    slot_cvec: bool,
    #[cfg(feature = "cvec")]
    cvec: Option<crate::cvec::GpuCvec>,
    /// Host memory for `parked`, in bytes (0 = keep none).
    pub cache_ram: usize,
    /// Context checkpoints per slot while a prompt is prefilled (`--ctx-checkpoints`; 0 = none), at least `ck_step`
    /// tokens apart (`--checkpoint-min-step`). See `checkpoints` and `checkpoint`.
    ck_max: usize,
    ck_step: usize,
    /// The position of the next context checkpoint of the prompt being prefilled: the first multiple of `ck_step`
    /// past the one the prompt resumed from (`prefill_cached_body`), then past each taken one.
    ck_next: usize,
    /// When each slot was last made current (`use_slot`; 0: never), and the counter: `cache_ram` being full drops
    /// the oldest checkpoint of the least recently used slot, the current one first.
    slot_used: Vec<u64>,
    use_tick: u64,
    /// Optional disk path for persisting `parked` / `saved` conversation states across restarts (Warm Start).
    pub prompt_cache_path: Option<std::path::PathBuf>,
    /// Resolved K/V cache mode identifiers (`STRATA_KV_K`/`STRATA_KV_V`, e.g. `("q4", "turbo4")`): part of the cache
    /// compatibility identity so a q4 and a turbo4 state never share a fingerprint merely because their row widths match.
    pub kv_kind: (String, String),
    /// Whether any `parked` state was saved to disk since the last successful write; `save_prompt_cache` skips a
    /// no-op rewrite when this is false.
    pub prompt_cache_dirty: bool,
    adapter_identity: std::sync::OnceLock<Vec<u8>>,
    ctx: usize,
    pub pos: usize,
    /// The last `verify` batch of the current slot: its start position and token count, for a tail rewind with the
    /// slot's DeltaNet snapshots. `snap_nt` is 0 when a step or prefill ran since (the snapshots no longer match).
    snap_start: usize,
    snap_nt: usize,
    /// Scratch name and final row of the latest plain forward. No extra copy during inference.
    last_head: Option<(&'static str, usize)>,
    pub cache: Option<ExpertCache>,
    /// Swap experts every this many tokens (0 = fixed placement).
    pub adapt_every: usize,
    /// Experts one `adapt` may swap per pool (default 64; `STRATA_ADAPT_SWAPS`).
    pub adapt_swaps: usize,
    /// Serve policy: a prefill may move only a few experts and leaves decode's routing counts as they were, so each
    /// turn starts with the last reply's hot set (`ExpertCache::settle`; `STRATA_RESET_COUNTS`; `serve` turns it on).
    pub keep_decode_set: bool,
    pub hits: usize,
    pub misses: usize,
    /// Forwards this part ran (decode tokens): the base of the per-token stats `Runner::finish` prints.
    pub tokens: usize,
    /// `moe_route` calls that wrote the mailbox (a GPU mailbox write) and `routing()` calls that read it back.
    pub mailbox_writes: std::cell::Cell<usize>,
    pub mailbox_reads: std::cell::Cell<usize>,
    /// Last token's routing ids of each layer, the next token's prefetch prediction (`STRATA_MOE_PREFETCH=1`).
    pids: Option<Buf>,
    /// `STRATA_DENSE_PREFETCH`: the dense weights of each layer to read while the combine waits for the CPU worker.
    dense_pf: Option<DensePf>,
    /// The GPU's share of the missed experts, read from pinned host memory (see `HostShare`).
    host_exp: Option<HostShare>,
    /// `forward` lets a layer leave its last hyper-connection stream write (of "mo") to the next layer's first
    /// hc_read, which runs it fused with its norm (`hc_write_norm`): `hc_pend` holds that buffer's address, 0 none.
    hc_defer: std::cell::Cell<bool>,
    hc_pend: std::cell::Cell<u64>,
    /// `hc_write_norm`'s per-token tickets (`chunk.max(HC_CNT)` zeroed u32, used only by `clear=true`).
    hc_cnt: Option<Buf>,
    /// Time the CPU worker spent computing missed experts (overlaps GPU work).
    pub cpu_time: Duration,
    /// Reusable host buffers for explicit MoE CPU-handoff (avoid per-layer heap allocations).
    handoff_route_scratch: std::cell::RefCell<Vec<u32>>,
    handoff_cpu_y: std::cell::RefCell<Vec<f32>>,
    /// Forwards run again from a MoE combine that gave up waiting for the CPU worker (`finish`).
    pub resumed: std::cell::Cell<usize>,
    /// LoRA overlays already added to the current forward's residual state (one entry per layer).
    lora_applied: std::cell::RefCell<std::collections::HashSet<usize>>,
    /// Routed-expert LoRA factors on the device per layer (`lora_rows`) and their scratch; empty with `lora_host`.
    lora_down: HashMap<usize, Vec<LoraDown>>,
    lora_tmp: Option<Buf>,
    /// Runtime LoRA factors targeting `output.weight` (applied via `lora_rows` to keep `output.weight` quantized).
    output_lora: Vec<LoraDown>,
    output_lora_zero: Option<Buf>,
    output_lora_tmp: Option<Buf>,
    /// An adapter on the old path: routed-expert deltas added on the host (`apply_lora_gpu_down`), no graphs, no
    /// chunked prefill.
    lora_host: bool,
    /// `lora_host`, or the test knob `STRATA_LORA_HOST` (deltas on the host, all else as on the device path; run it
    /// with `STRATA_NO_GRAPH`).
    lora_host_deltas: bool,
    /// MTP drafts (made, accepted).
    pub drafts: (usize, usize),
    /// Split model, all parts but the last: seconds from the start of this part's forward until its GPU is done, and
    /// for the copy of its hidden rows to the next part.
    pub split_time: (Duration, Duration),
    /// MTP drafts per speculative step (0 = no draft head). May be lowered after `load`, never raised.
    pub k: usize,
    /// DeltaNet snapshot slots allocated for speculative rollback (from MTP or `--spec-type`).
    nsnap: usize,
    /// Prompts shorter than this go through `step` instead of the batched prefill.
    pub short: usize,
    /// Prefill scratch (None: prompts go through `step`).
    pf: Option<prefill::Scratch>,
    pf_auto: Option<PfAuto>,
    pf_arena: Option<Buf>,
    /// Scratch of `step_batch` (`--parallel` above `STEP_ROWS` on a plain dense model).
    bt: Option<Batch>,
    mtp: Option<MtpHead>,
    /// Standalone DFlash parallel block-diffusion draft model (loaded via `--draft-model`).
    dflash: Option<DFlashGpu>,
    /// Standalone external causal LM draft model (e.g. `nvidia/Qwen3.5-4B-Qwen3.8-27B-Draft`, loaded via `--draft-model`).
    ext_draft: Option<Box<GpuModel<'a>>>,
    ext_draft_pend: Vec<u32>,
    /// The drafters an image prompt set aside (`prefill_image_with`); the next text prompt takes them back.
    drafts_off: Option<(Option<MtpHead>, Option<DFlashGpu>, Option<Box<GpuModel<'a>>>)>,
    mhc_ones: Option<Buf>,
    /// Gyro files (`config::Hadamard`): the signs of a hidden row and of an expert's inner row, as floats.
    hada: Option<[Buf; 3]>,
    graph_tag: u64,
    /// Speculative N-gram / lookup cache drafter of the current slot (`ngram_cur`), standalone or combined with
    /// `mtp`/`dflash` via `hybrid_spec_step`. `use_slot` swaps it with the target slot's entry, so every existing
    /// `self.ngram` use keeps seeing the current slot's drafter.
    pub ngram: Option<crate::ngram::NgramDrafter>,
    /// Drafters of the slots that are not current. `ngrams[ngram_cur]` is `None`: the current slot's drafter lives in
    /// `ngram` so that the single-slot code can keep reading the field directly.
    ngrams: Vec<Option<crate::ngram::NgramDrafter>>,
    /// Slot whose drafter `ngram` holds (always equal to `cur` once `use_slot` has run).
    ngram_cur: usize,
    /// The layers of this part are `first..first + layers.len()`.
    first: usize,
    /// The part on the next device of a model split by layers (`load_split`): this part's hidden state goes to it
    /// through host memory, and the last part computes the logits. Public calls go to the first part.
    next: Option<Box<GpuModel<'a>>>,
    /// Workers on other machines that run the layers before `first` (`--rpc`), in layer order. Only the first part
    /// holds them: it sends the embeddings through them and goes on with their rows.
    pub rpc: Vec<rpc::Remote>,
    /// The VRAM this part's load left free (`--vram-margin`): what `vram_reserve(None)` keeps free again.
    vram_margin: usize,
    /// Bytes of unified K/V per slot-capacity row across this part's slot-capacity targets (attention layers and the
    /// nextn MTP head); `kv_per_row * kv_budget` is the exact unified KV quota (issue #202).
    kv_per_row: usize,
    /// Whether this part installed the device's unified-KV quota and must clear it on drop.
    kv_quota_owned: bool,
    /// The current slot (`load_slots`), whose state the other methods use, and the others' (entry `cur` is stale).
    cur: usize,
    seqs: Vec<Seq>,
    /// Positions each slot's attention KV holds, when the slots' KV grows on demand (`kv_need`); empty when every
    /// KV cache holds `ctx`.
    kv_cap: Vec<usize>,
    /// A slot whose KV could not be restored after a failed resize: `kv_need` refuses it until `reset` rebuilds it.
    kv_invalid: Vec<bool>,
    /// Set while the single bounded idle-resource recovery pass runs, so a nested resize/rebuild failure never
    /// invokes it recursively (issue #204).
    kv_recovering: bool,
    /// Test-only per-instance fault schedule for the KV resize stages. A stage name at the front is consumed and
    /// fails that point; no process-global environment variable is needed (issue #204).
    #[cfg(test)]
    kv_faults: std::cell::RefCell<std::collections::VecDeque<&'static str>>,
    /// Positions a growing slot starts with and shrinks back to (`KV_START` or `KV_MIN`).
    kv0: usize,
    /// Total token budget shared by the slots (`--kv-unified`); 0 when `ctx` is per slot.
    kv_budget: usize,
    /// Slots a request holds (`serve`), so growth reclaims only from idle ones.
    active: Vec<bool>,
    /// Whole-prompt unified request reservations admitted before cache selection/prefill (see `KvRequestPlan`):
    /// the exact target for the full prompt, the victim list, and the minimum capacity a mid-prefill reset keeps.
    kv_request: Vec<Option<KvRequestPlan>>,
    /// Per slot (empty when the K/V does not grow): the sliding window its attention sees, 0 for none (`kv_reserve`
    /// opens one when the slot's K/V cannot grow), and the positions the window dropped from the front of its rows.
    /// Position p of a windowed slot is K/V row p - drop; positions stay absolute everywhere else.
    kv_win: Vec<usize>,
    kv_drop: Vec<usize>,
    /// Whether a slot that cannot grow may open such a window (`STRATA_KV_WINDOW=1`); off, it keeps the error.
    kv_window_on: bool,
    /// The paged KV streaming runtime (`--kv-stream`, qualifying single-sequence models): the pool + the page
    /// bookkeeping the full-attention layers' KV lives in, instead of their contiguous `kc`/`vc` (which stay empty when
    /// this is `Some`). Per ubatch, `kv_stream_ubatch` places the written pages; each paged layer then streams its own
    /// attended pages and uploads its own table (`paged_table_for`). Cleared on `reset`.
    kvrt: Option<crate::kv_runtime::KvRuntime>,
    /// [n_pool_layers] each paged layer's device page table (I32 per context page): the layer streams its attended
    /// pages into the shared ring slot and uploads this table just before its attention, so the tables of one ubatch's
    /// layers never race (each dispatch reads its own layer's buffer).
    ptables: Vec<Buf>,
    /// [n_layer] this part's paged pool slot of each full-attention layer (None: a Delta layer, another part's layer,
    /// or the paged pool off). The pool's layers are the Attn layers of `range`, in order.
    kv_pl: Vec<Option<usize>>,
    /// The (slot, position) of each token of the `step_rows` forward being run (empty otherwise).
    rows: Vec<(usize, usize)>,
    /// Graph keys of the `step_rows` forwards, one per (slot, attention regime) list.
    row_keys: HashMap<Vec<(usize, bool)>, u64>,
    /// Tokens `step_rows` ran, for the placement cadence.
    row_tokens: usize,
    /// Share of a batch step's or prompt chunk's missed experts that the CPU runs (`prefill_chunk`).
    cpu_frac: f64,
    /// Eligible MoE layers since the last CPU timing sample.
    cpu_unsampled: usize,
    /// Expert tensor slices registered via `gpu.pin_host` during `load_part`, unpinned in `Drop::drop`.
    pinned_host: Vec<&'a [u8]>,
    /// Pinned host buffers the part before this one hands its prefill rows over in (`prefill_pipelined`), reused.
    /// Declared after `gpu`, so they are freed after it.
    hand: Vec<Box<dyn crate::backend::SharedHost>>,
    /// Dense layer streaming state when `--resident-layers N < n_layer`.
    stream: Option<DenseStream>,
    /// Authoritative live per-device VRAM and host-memory budget ledger.
    ledger: crate::gpu_arena::DeviceLedger,
    host_kv_bytes: usize,
    /// Paged host-store bytes counted in `host_pinned_bytes` by the ledger (not `host_mapped_bytes`).
    paged_kv_pinned_bytes: usize,
    /// A failed `pipe_session` could not bring the cards back to a known state (`check_reload`).
    /// One flag for every part, which request threads read too (`reload_flag`).
    needs_reload: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Set from a card's failure in a `pipe_session` until it is cleared; stays set with `needs_reload` (`failing_flag`).
    failing: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// `Backend::card_id` of this part's card, read once at load.
    card: Option<[u8; 16]>,
    /// The next forward that passes this layer fails right after it (tests of `pipe`).
    #[cfg(test)]
    fail_after_layer: std::cell::Cell<Option<usize>>,
    /// Replacements may still be in use after a failed copy or queue synchronization.
    kv_replacements: Vec<Buf>,
    #[cfg(test)]
    kv_resize_fault: Option<KvResizeFault>,
}

#[cfg(test)]
#[derive(Clone, Copy)]
enum KvResizeFault {
    LaterCopy,
    Sync,
    SyncFreed,
}

impl Drop for GpuModel<'_> {
    fn drop(&mut self) {
        // Stop and join all CPU expert workers before backend/buffer teardown and before `self.m` ends.
        self.worker.take();
        if let Some(h) = self.mtp.as_mut() {
            h.worker.take();
        }
        if let Some((Some(h), _, _)) = self.drafts_off.as_mut() {
            h.worker.take();
        }
        if self.kv_quota_owned { self.gpu.kv_quota_clear(); }
        if !self.kv_replacements.is_empty() && self.gpu.sync().is_err() {
            crate::say!("gpu model drop: could not drain pending KV copies");
            std::process::abort();
        }
        let has_stream = self.stream.is_some();
        let has_pinned_evicted = self.cache.as_ref().is_some_and(|c| c.has_pinned_evicted());
        if has_stream || has_pinned_evicted || self.kvrt.as_ref().is_some_and(|rt| rt.pool.is_pinned()) {
            // Drain all outstanding async copy and compute queues before unpinning or dropping
            // packed host buffers, evicted-expert host caches, and device staging allocations.
            let (join_err, sync_err) = self.drain_stream_queues();
            if sync_err.is_some() {
                let _ = std::io::Write::write_all(
                    &mut std::io::stderr().lock(),
                    b"gpu model drop: final GPU drain failed; terminating before pinned host DMA buffers can be released\n",
                );
                std::process::abort();
            }
            if let Some(e) = join_err {
                eprintln!("dense streaming: copy_join failed ({e:#}); all GPU queues were drained by sync_freed");
            }
            if let Some(stream) = self.stream.as_mut() && stream.host_pinned {
                self.gpu.unpin_host(&stream.host_slab);
                stream.host_pinned = false;
            }
            if let Some(rt) = self.kvrt.as_mut() {
                let _ = self.gpu.sync();
                rt.pool.unpin(self.gpu.as_ref());
            }
            if let Some(cache) = self.cache.as_mut() {
                cache.unpin_evicted_after_drain(&*self.gpu);
            }
        }
        // Release host registrations while `self.gpu` and the mapped model file (`self.m`) are still alive.
        for s in self.pinned_host.drain(..) {
            self.gpu.unpin_host(s);
        }
        if let Some(cache) = self.cache.as_mut() {
            cache.unpin_mapped(&*self.gpu);
        }
    }
}

pub(super) fn dense_hadamard_extra_width(c: &crate::config::ModelConfig) -> anyhow::Result<usize> {
    let wide: Vec<usize> = [c.n_head * c.head_dim, c.ssm_d_inner]
        .into_iter()
        .filter(|&w| w != 0 && w != c.n_embd)
        .collect();
    anyhow::ensure!(
        wide.iter().all(|&w| w == wide[0]),
        "a rotated (prism.hadamard) dense file runs on the GPU with at most one attention and ssm_out width besides n_embd"
    );
    Ok(wide.first().copied().unwrap_or(c.n_embd))
}

pub(super) fn decode_sizes(c: &crate::config::ModelConfig, ke: usize, qsa_on: bool) -> Vec<(&'static str, usize)> {
    let nv = c.ssm_dt_rank;
    let channels = c.ssm_d_inner + 2 * c.ssm_n_group * c.ssm_d_state;
    let kv = c.n_head_kv * c.head_dim;
    let df_ff = c.dflash.as_ref().map_or(0, |d| d.n_ff);
    let df_q = c.dflash.as_ref().map_or(0, |d| d.n_head * d.head_dim);
    let ff = (ke * c.n_ff_exp).max(c.n_ff).max(df_ff);
    let att_dim = (c.n_head * c.head_dim).max(df_q);
    let mut sizes = vec![
        ("h", c.n_embd), ("hq", c.n_embd * 9 / 32), ("mix", c.n_embd), ("qkv", channels), ("z", c.ssm_d_inner), ("beta", nv), ("g", nv),
        ("y", channels), ("o", c.ssm_d_inner), ("qg", c.n_head * 2 * c.head_dim), ("q", c.n_head * c.head_dim),
        ("kraw", kv), ("k", kv), ("v", kv), ("att", c.n_head * c.head_dim), ("rl", c.n_expert), ("wts", ke),
        ("ge", ff), ("ue", ff), ("ye", ke * c.n_embd), ("shg", c.n_ff_shexp), ("shu", c.n_ff_shexp),
        ("shy", c.n_embd), ("sg", 1), ("wh", ke), ("attp", c.n_head * ATT_SPLITS * (c.head_dim + 2)),
        ("ffq", ff * 9 / 32), ("shq", c.n_ff_shexp * 9 / 32), ("attq", att_dim * 9 / 32),
        ("oq", c.ssm_d_inner * 9 / 32),
    ];
    if qsa_on {
        sizes.extend([("ik", QSA_D), ("iq", QSA_H * QSA_D), ("iqn", QSA_H * QSA_D)]);
    }
    if c.hc_n > 0 {
        let d = c.hc_n * c.n_embd;
        sizes.extend([
            ("xn", d), ("xnq", d * 9 / 32), ("lo", c.hc_rank), ("hg", d), ("inj", c.hc_n), ("mo", c.n_embd),
            ("pk", d), ("pq", d), ("pg", d), ("pn", d), ("pv", c.n_embd), ("emb", c.n_embd),
        ]);
    } else if c.mhc_streams > 0 {
        let d = c.mhc_streams * c.n_embd;
        sizes.extend([("mr", d), ("xn", d), ("mo", c.n_embd)]);
    }
    sizes
}

fn optional_hc_inject<'a>(m: &Model<'a>, name: &str) -> anyhow::Result<Option<crate::weights::Tensor<'a>>> {
    match m.w.get(name) {
        Ok(t) => Ok(Some(t)),
        Err(e) if e.to_string() == format!("missing tensor {name}") => Ok(None),
        Err(e) => Err(e),
    }
}

// ---------------------------------------------------------------------------
// Per-slot N-gram drafter storage
// ---------------------------------------------------------------------------
//
// `GpuModel::ngram` is the current slot's drafter (the public field the single-slot code has always used) and
// `GpuModel::ngrams` holds the other slots' entries. These helpers keep the invariant that `slots[cur]` is `None`
// while `cur` is selected, so one drafter always has exactly one owner. They are free functions rather than
// `GpuModel` methods so that the bookkeeping can be tested on the CPU without a GPU.

/// Make slot `s`'s drafter current, moving the current one into its slot's entry. A no-op when `s` is current (or
/// out of range, which the slot accessors reject before this).
fn ngram_swap(
    current: &mut Option<crate::ngram::NgramDrafter>,
    slots: &mut [Option<crate::ngram::NgramDrafter>],
    cur: &mut usize,
    s: usize,
) {
    if s == *cur || s >= slots.len() || *cur >= slots.len() { return; }
    slots[*cur] = current.take();
    *current = slots[s].take();
    *cur = s;
}

/// Borrow slot `s`'s drafter without selecting the slot.
fn ngram_at<'a>(
    current: &'a mut Option<crate::ngram::NgramDrafter>,
    slots: &'a mut [Option<crate::ngram::NgramDrafter>],
    cur: usize,
    s: usize,
) -> Option<&'a mut crate::ngram::NgramDrafter> {
    if s == cur { current.as_mut() } else { slots.get_mut(s).and_then(Option::as_mut) }
}

/// Install or remove slot `s`'s drafter without selecting the slot.
fn ngram_set(
    current: &mut Option<crate::ngram::NgramDrafter>,
    slots: &mut [Option<crate::ngram::NgramDrafter>],
    cur: usize,
    s: usize,
    drafter: Option<crate::ngram::NgramDrafter>,
) {
    if s == cur {
        *current = drafter;
    } else if let Some(entry) = slots.get_mut(s) {
        *entry = drafter;
    }
}

/// Whether slot `s` has a drafter.
fn ngram_present(
    current: &Option<crate::ngram::NgramDrafter>,
    slots: &[Option<crate::ngram::NgramDrafter>],
    cur: usize,
    s: usize,
) -> bool {
    if s == cur { current.is_some() } else { slots.get(s).is_some_and(Option::is_some) }
}

/// RAII cleanup for host registrations (`pin_host` and `ExpertCache`'s mapped ranges) if `load_part_snap`
/// returns early with an error before transferring ownership into `GpuModel`.
struct LoadPinGuard<'a, 'g> {
    gpu: &'g dyn Backend,
    cache: Option<ExpertCache>,
    pinned_host: Vec<&'a [u8]>,
}

impl Drop for LoadPinGuard<'_, '_> {
    fn drop(&mut self) {
        for s in self.pinned_host.drain(..) {
            self.gpu.unpin_host(s);
        }
        if let Some(cache) = self.cache.as_mut() {
            cache.unpin_mapped(self.gpu);
        }
    }
}

/// Clear captured GPU graphs whenever an `ExpertCache` placement update changed full-residency status
/// OR failed partway (so stale captured graphs can never survive a failed swap/settle/resize).
/// Returns whether the cache update changed placement/residency.
pub(super) fn finish_cache_update(gpu: &dyn Backend, res: anyhow::Result<bool>) -> anyhow::Result<bool> {
    match res {
        Ok(true) => {
            gpu.graph_clear()?;
            Ok(true)
        }
        Ok(false) => Ok(false),
        Err(e) => {
            let _ = gpu.graph_clear();
            Err(e)
        }
    }
}

/// Layer shares of `--split`: one positive number per device, such as `60,40`.
pub fn split_shares(spec: &str, n: usize) -> anyhow::Result<Vec<f64>> {
    let v = spec.split(',').map(|s| s.trim().parse::<f64>().ok().filter(|x| x.is_finite() && *x > 0.0)
        .with_context(|| format!("--split {spec}: `{}` is not a positive number", s.trim()))).collect::<anyhow::Result<Vec<_>>>()?;
    ensure!(v.len() == n, "--split {spec}: {} share(s) for {n} device(s) (give one per device in --device order)", v.len());
    Ok(v)
}

/// The ends of the layer ranges (after a leading 0) of `n` layers split in proportion to `share`.
pub fn split_ends(share: &[f64], n: usize) -> Vec<usize> {
    let total: f64 = share.iter().sum();
    let (mut ends, mut acc) = (vec![0], 0.0);
    for f in share { acc += f; ends.push((acc / total * n as f64).round() as usize); }
    ends
}

fn add_weight(total: &mut usize, t: anyhow::Result<crate::weights::Tensor<'_>>) {
    if let Ok(t) = t { *total += t.data.len(); }
}

/// The weights `load_part` uploads for `range`, and the output head in the last part: every non-expert tensor of
/// those layers' blocks, read off the file so that the list cannot drift from the load. A split part used to count
/// the whole model's weights, so a card with room for two slots saw no room for a second one: two requests then ran
/// one after the other instead of together. Routed experts (`_exps.`) live in the expert cache, not the weights; a
/// looped model's virtual layers share their block's weights, which `lt` uploads once per part; and the draft head
/// (`blk.{n_layer}`) is left out: `--parallel` turns MTP off (`resolve_flags`).
fn output_lora_baked_bytes(m: &Model<'_>, has_lora_rows: bool) -> Option<usize> {
    if has_lora_rows && m.cfg.hadamard.is_none() { return None; }
    let base = m.w.get("output.weight").ok()?;
    let has_out_lora = m.loras.iter().any(|l| {
        l.entries.get("output.weight")
            .is_some_and(|e| e.n_expert == 1 && base.cols == e.in_dim && base.rows == e.out_dim)
    });
    has_out_lora.then(|| base.rows.saturating_mul(base.cols).saturating_mul(4))
}

/// Device bytes allocated for runtime `output.weight` LoRA (when not baked into F32): every matching
/// adapter's F32 `A` and `B` factors, plus the shared `output_lora_zero` (`i32[max_rows]`) and
/// `output_lora_tmp` (`f32[max_rows * max_rank]`) buffers.
fn output_lora_runtime_bytes(m: &Model<'_>, has_lora_rows: bool, max_rows: usize) -> usize {
    if !has_lora_rows || m.cfg.hadamard.is_some() { return 0; }
    let Ok(base) = m.w.get("output.weight") else { return 0; };
    let mut factors = 0usize;
    let mut max_rank = 0usize;
    for l in &m.loras {
        if let Some(e) = l.entries.get("output.weight")
            && e.n_expert == 1 && base.cols == e.in_dim && base.rows == e.out_dim
        {
            let a_elems: usize = e.a.iter().map(Vec::len).sum();
            let b_elems: usize = e.b.iter().map(Vec::len).sum();
            factors = factors
                .saturating_add(a_elems.saturating_mul(std::mem::size_of::<f32>()))
                .saturating_add(b_elems.saturating_mul(std::mem::size_of::<f32>()));
            max_rank = max_rank.max(e.rank);
        }
    }
    if max_rank == 0 { return 0; }
    let zero_bytes = max_rows.saturating_mul(std::mem::size_of::<i32>());
    let tmp_bytes = max_rows.saturating_mul(max_rank).saturating_mul(std::mem::size_of::<f32>());
    factors.saturating_add(zero_bytes).saturating_add(tmp_bytes)
}

fn part_weight_bytes(m: &Model<'_>, range: std::ops::Range<usize>, last: bool, has_lora_rows: bool, max_lora_rows: usize) -> usize {
    let c = &m.cfg;
    let mut layers: Vec<usize> = range.map(|il| c.phys_layer.get(il).copied().unwrap_or(il)).collect();
    layers.sort_unstable();
    layers.dedup();
    let in_part = |name: &str| {
        !name.contains("_exps.")
            && name.strip_prefix("blk.").and_then(|r| r.split_once('.'))
                .and_then(|(il, _)| il.parse::<usize>().ok())
                .is_some_and(|il| layers.binary_search(&il).is_ok())
    };
    // `get` rather than the file's bytes: a repacked or LoRA-baked tensor is uploaded in its new size.
    let mut total: usize = m.w.g.tensors.values().filter(|t| in_part(&t.name))
        .filter_map(|t| m.w.get(&t.name).ok()).map(|t| t.data.len()).sum();
    // What baking added to the parts of a matrix the file stores as one: the file has no tensor of their name.
    for (n, before) in m.w.lora_baked.iter().filter(|(n, _)| in_part(n) && !m.w.g.tensors.contains_key(*n)) {
        total += m.w.built[n].data.len().saturating_sub(before.map_or(0, |t| t.data.len()));
    }
    if last {
        if c.hc_n > 0 {
            for s in ["norm", "down", "up", "inject"] { add_weight(&mut total, m.w.get(&format!("output_hc_{s}.weight"))); }
        } else {
            add_weight(&mut total, m.w.get("output_norm.weight"));
        }
        if m.adapters_beside() {
            add_weight(&mut total, m.w.get("output.weight").or_else(|_| m.w.get("token_embd.weight")));
        } else if let Some(baked) = output_lora_baked_bytes(m, has_lora_rows) {
            total = total.saturating_add(baked);
        } else {
            add_weight(&mut total, m.w.get("output.weight").or_else(|_| m.w.get("token_embd.weight")));
            total = total.saturating_add(output_lora_runtime_bytes(m, has_lora_rows, max_lora_rows));
        }
    }
    if m.adapters_beside() { total += m.run_time_bytes(|name| in_part(name) || last && name == "output.weight"); }
    total
}

/// Host-to-VRAM copy rate of `gpu` in MB/s over the path an expert upload takes (pageable host memory, so a fast
/// link reads as the host's copy rate). The second of two 64 MB copies is timed: the first pays the set-up.
fn copy_rate(gpu: &dyn Backend) -> anyhow::Result<f64> {
    let src = vec![1u8; 64 << 20];
    let buf = gpu.alloc(src.len())?;
    let mut secs = 0.0;
    for _ in 0..2 {
        let t = std::time::Instant::now();
        gpu.htod(&src, &buf, 0)?;
        gpu.sync()?;
        secs = t.elapsed().as_secs_f64();
    }
    Ok(64.0 / secs)
}

/// Fault injection for the KV resize tests: `STRATA_KV_RESIZE_FAIL` is a comma-separated list of stages (`graph`,
/// `stage`, `placeholder`, `alloc`, `copy`, `rollback`, `rebuild`). It does nothing unless that variable is set.
fn kv_resize_failpoint(stage: &str) -> anyhow::Result<()> {
    if let Ok(v) = std::env::var("STRATA_KV_RESIZE_FAIL") {
        if v.split(',').any(|s| s.trim() == stage) {
            anyhow::bail!("injected KV resize failure at {stage}");
        }
    }
    Ok(())
}

/// Slots a unified growth of `s` to `new` positions would reclaim, in the order it drops them: the inactive slots
/// with more than one KV position, largest capacity first, stopping once the total capacity fits `budget`. Pure:
/// reads only its arguments, so the reclaim plan and the growth itself cannot drift. `budget == 0` (not unified)
/// means no plan.
fn reclaim_plan(caps: &[usize], active: &[bool], budget: usize, s: usize, new: usize) -> Vec<usize> {
    if budget == 0 || s >= caps.len() { return Vec::new(); }
    let fits = |caps: &[usize]| caps.iter().sum::<usize>() - caps[s] + new <= budget;
    if fits(caps) { return Vec::new(); }
    let mut caps = caps.to_vec();
    let mut order: Vec<usize> = (0..caps.len())
        .filter(|&i| i != s && !active.get(i).copied().unwrap_or(false) && caps[i] > 1)
        .collect();
    order.sort_by_key(|&i| std::cmp::Reverse(caps[i]));
    let mut victims = Vec::new();
    for i in order {
        if fits(&caps) { break; }
        victims.push(i);
        caps[i] = 1;
    }
    victims
}

/// Physical VRAM view for a unified growth decision. Pure data built from the installed K/V buffers and a
/// `Backend::mem_info` snapshot, so planning uses the allocator's exact sizing for every KV type/layout instead of
/// a hard-coded bytes-per-token table. `kv_resize` grows a slot by staging its rows in host RAM, freeing the old
/// buffers and then allocating the whole replacement set: the bytes that matter are the *total* replacement size,
/// the old target rows released first, and what each reclaimed idle slot frees down to its one-row floor.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct KvHeadroom {
    /// Free device bytes at the snapshot (`mem_info().0`, including the backend's unused pool).
    free: usize,
    /// Effective `--vram-margin` floor the backend allocator keeps free.
    margin: usize,
    /// Installed K/V bytes at one KV row per slot: `sum(Buf::len() / kv_cap[s])`.
    per_row: Vec<usize>,
    /// Installed K/V bytes per slot: `sum(Buf::len())`.
    current: Vec<usize>,
    /// Slots whose published capacity disagrees with their buffers: never a byte victim (issue #194).
    blocked: Vec<bool>,
}

impl KvHeadroom {
    /// Bytes the replacement K/V set occupies for a slot at `cap` rows, sized exactly as `kv_resize` sizes it
    /// (`buffer.len() / published_cap * cap` per buffer).
    fn bytes_at(&self, s: usize, cap: usize) -> usize {
        self.per_row.get(s).copied().unwrap_or(0).saturating_mul(cap)
    }
    /// Bytes the slot's currently installed K/V buffers occupy.
    fn installed(&self, s: usize) -> usize { self.current.get(s).copied().unwrap_or(0) }
    /// Bytes a slot releases when reclaimed to its one-row floor.
    fn reclaimable(&self, s: usize) -> usize {
        self.installed(s).saturating_sub(self.bytes_at(s, 1))
    }
    fn usable(&self, s: usize) -> bool { !self.blocked.get(s).copied().unwrap_or(true) }
}

/// Slots a unified growth of `s` to `new` must reclaim so the replacement K/V set fits the device, in the same
/// deterministic largest-capacity-first order as [`reclaim_plan`]. The token budget is enforced first (its victims
/// are mandatory); then, unlike [`reclaim_plan`], a token-fitting growth is *not* accepted without checking that
/// the full replacement set can actually be allocated: each eligible idle slot's released bytes are added to the
/// allocatable headroom until `check_margin` accepts it. Fails before any mutation when even every eligible idle
/// slot cannot make it fit -- the recorded 20:31 shape, where the other slots were active agentic contexts.
fn reclaim_plan_physical(caps: &[usize], active: &[bool], budget: usize, s: usize, new: usize,
                         h: &KvHeadroom) -> anyhow::Result<Vec<usize>> {
    if budget == 0 || s >= caps.len() { return Ok(Vec::new()); }
    let need = h.bytes_at(s, new);
    if need == 0 {
        // No slot-capacity attention K/V (e.g. a recurrent-only part): there is nothing to stage or allocate.
        return Ok(reclaim_plan(caps, active, budget, s, new));
    }
    let mut after = caps.to_vec();
    let mut victims = Vec::new();
    let mut order: Vec<usize> = (0..caps.len())
        .filter(|&i| i != s && !active.get(i).copied().unwrap_or(false) && caps[i] > 1 && h.usable(i))
        .collect();
    order.sort_by_key(|&i| std::cmp::Reverse(caps[i]));
    // Growth frees the target's old rows before allocating the replacement; a victim shrink frees its rows too.
    let mut avail = h.free.saturating_add(h.installed(s));
    let fits_tokens = |caps: &[usize]| caps.iter().sum::<usize>() - caps[s] + new <= budget;
    for i in order {
        if fits_tokens(&after) && crate::backend::check_margin(need, avail, h.margin).is_ok() { break; }
        victims.push(i);
        avail = avail.saturating_add(h.reclaimable(i));
        after[i] = 1;
    }
    anyhow::ensure!(fits_tokens(&after),
        "unified KV budget exhausted: slot {s} needs {new} tokens, {} of {budget} are in use and the idle \
         slots cannot be reclaimed further", after.iter().sum::<usize>());
    crate::backend::check_margin(need, avail, h.margin).map_err(|e| anyhow::anyhow!(
        "unified KV headroom exhausted: slot {s} needs {} MiB for its {new}-token replacement but only {} MiB \
         is allocatable ({} MiB device free + {} MiB from the target's old KV + {} MiB reclaimed from idle slots) \
         with the {} MiB --vram-margin; lower --ctx or --parallel or free device VRAM: {e:#}",
        need >> 20, avail >> 20, h.free >> 20, h.installed(s) >> 20,
        victims.iter().map(|&v| h.reclaimable(v)).sum::<usize>() >> 20, h.margin >> 20))?;
    Ok(victims)
}

/// The single unified-growth decision: the capacity slot `s` will actually hold for `upto` tokens and the exact,
/// ordered victim list `kv_grow_unified` (or a restore) may reclaim. `kv_need`, the archive preview/checkpoint and the
/// restore preflight all use this, so the rounded target they report is the one that is applied.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvPlan {
    /// Capacity slot `s` holds after the growth (`caps[s]` when nothing grows).
    pub target: usize,
    /// Inactive slots whose KV is reclaimed, largest capacity first.
    pub victims: Vec<usize>,
}

impl KvPlan {
    /// A plan that leaves the capacities as they are.
    fn unchanged(cap: usize) -> Self { Self { target: cap, victims: Vec::new() } }
}

/// A whole-prompt unified request reservation admitted before cache selection and prefill (issue #200). It keeps
/// the exact growth plan (`kv_plan_exact`) for the complete logical prompt (`prompt` rows), and the minimum
/// capacity (`needed`) the slot must keep for the duration of the prompt. While it exists, `kv_need_plan` never
/// applies the 90%-capacity proactive policy for any `upto <= prompt`, and `reset()` does not shrink below `needed`
/// (so a divergence/draft reset during cache setup does not discard the reserved capacity). The prefill entry
/// points clear it on completion/error before decode, where `kv_step` returns to the ordinary `kv_need` path.
#[derive(Debug, Clone)]
struct KvRequestPlan {
    /// Full logical prompt length (expanded rows for an image prompt).
    prompt: usize,
    /// Exact plan for `prompt` (target capacity and ordered inactive victims).
    plan: KvPlan,
    /// Minimum capacity preserved across a reset during cache setup (the plan target when it grows, otherwise the
    /// rounded prompt floor or `kv0` when the prompt already fits).
    needed: usize,
    /// Net bytes this reservation currently claims from the device's unallocated unified-KV quota (0 once installed
    /// or cleared; ledger bookkeeping for the quota guard, issue #202).
    claim: usize,
}

/// Validate that a unified `ctx` can hold `ns` slots at the minimum capacity. A smaller budget used to be silently
/// overcommitted (`ns * KV_MIN` positions count against `ctx`), so fail with the exact fix instead.
fn check_unified_ctx(ns: usize, ctx: usize) -> anyhow::Result<()> {
    let min = ns.saturating_mul(KV_MIN);
    anyhow::ensure!(ctx >= min,
        "--kv-unified: --ctx {ctx} is below the {min}-token minimum for {ns} slots ({KV_MIN} each); \
         raise --ctx to at least {min} or lower --parallel");
    Ok(())
}

/// How a unified growth chooses its target. `Proactive` is the prefill policy: once a slot crosses 90% of its
/// capacity it grows by at least one 2%-of-`ctx` step, so a long prompt does not stage the whole KV every 1K tokens.
/// `Exact` grows only to the requested tokens; a restore needs exactly the saved rows, not a proactive extra step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Growth { Proactive, Exact }

/// The proactive step: 2% of `ctx`, rounded to the nearest 1 KiB and floored at 2048 positions. For the 524288-token
/// service this is 10240; a small `ctx` stays at the 2048 floor.
fn kv_growth_step(ctx: usize) -> usize {
    let two_pct = ctx / 50;
    let rounded = two_pct.saturating_add(512) / 1024 * 1024;
    rounded.max(2048)
}

/// Plan a unified growth of slot `s` to hold `upto` tokens. The target is rounded up to the 1K chunk and clamped to
/// `ctx` and to `budget - (slots - 1)`; the victims come from that target, not from the raw `upto`. It errors if
/// `upto` is past the reserved maximum or if the target still does not fit after every eligible idle slot is at its
/// one-token floor (`budget == 0`: not unified, nothing to plan). `growth` chooses the per-slot policy: proactive for
/// prompts, exact for restores.
#[cfg(test)]
fn unified_plan(caps: &[usize], active: &[bool], budget: usize, ctx: usize, s: usize, upto: usize,
                growth: Growth) -> anyhow::Result<KvPlan>
{
    unified_plan_with(caps, active, budget, ctx, s, upto, growth, None)
}

/// `unified_plan` with an optional physical-memory view. `None` keeps the original token-only planner (used by
/// the pure planner tests); the live `kv_plan`/`kv_plan_exact` paths pass the view built from installed buffers
/// and a fresh `mem_info` snapshot.
fn unified_plan_with(caps: &[usize], active: &[bool], budget: usize, ctx: usize, s: usize, upto: usize,
                     growth: Growth, headroom: Option<&KvHeadroom>) -> anyhow::Result<KvPlan>
{
    let Some(&cap) = caps.get(s) else { return Ok(KvPlan::unchanged(0)); };
    if budget == 0 || upto > ctx {
        return Ok(KvPlan::unchanged(cap));
    }
    let target_hint = match growth {
        Growth::Exact => {
            if upto <= cap { return Ok(KvPlan::unchanged(cap)); }
            upto
        }
        Growth::Proactive => {
            // 10% headroom: the copy is paid once per step, not once per 1K token. `ceil(cap / 0.9)` keeps the
            // post-growth usage at or below 90%, so the very next token cannot trigger a second copy; the 2% step is
            // a floor for a small `cap`, and `upto` wins when the prompt itself is longer.
            if upto <= cap.saturating_mul(9) / 10 { return Ok(KvPlan::unchanged(cap)); }
            let headroom = cap.saturating_mul(10).div_ceil(9);
            upto.max(cap.saturating_add(kv_growth_step(ctx))).max(headroom)
        }
    };
    // One token per other slot stays reserved, so the sum of the capacities never exceeds the budget.
    let max = budget.saturating_sub(caps.len().saturating_sub(1));
    anyhow::ensure!(upto <= max,
        "unified KV budget full: a slot can hold {max} tokens with the other slots reserved");
    let target = target_hint.next_multiple_of(1024).min(ctx).min(max);
    if target <= cap { return Ok(KvPlan::unchanged(cap)); }
    let victims = match headroom {
        Some(h) => reclaim_plan_physical(caps, active, budget, s, target, h)?,
        None => reclaim_plan(caps, active, budget, s, target),
    };
    let mut after = caps.to_vec();
    for &v in &victims { after[v] = 1; }
    let used = after.iter().sum::<usize>();
    anyhow::ensure!(used - after[s] + target <= budget,
        "unified KV budget exhausted: slot {s} needs {target} tokens, {used} of {budget} are in use and the idle \
         slots cannot be reclaimed further");
    Ok(KvPlan { target, victims })
    }
fn after_cache_shrink<T>(ready: anyhow::Result<()>, run: impl FnOnce() -> anyhow::Result<T>,
    restore: impl FnOnce() -> anyhow::Result<()>) -> anyhow::Result<T> {
    let result = ready.and_then(|()| run());
    let restored = restore();
    result.and_then(|value| restored.map(|()| value))
}

fn image_reuse_keys(tokens: &[u32], keep: usize, draft_head: bool) -> &[u32] {
    if draft_head { return &[]; }
    &tokens[..keep.min(tokens.len().saturating_sub(1))]
}

/// Bytes of slot-capacity K/V per capacity row for every attention layer in `layers`, plus the nextn MTP head when
/// it shares the slot capacity (not EAGLE3, whose cache is allocated at `ctx`). Derived from the installed buffers,
/// not a hard-coded type table, so every KV layout/quantization is sized exactly (issue #202).
fn slot_kv_per_row(layers: &[Layer], mtp: Option<&MtpHead>, cap: usize) -> usize {
    if cap == 0 { return 0; }
    let per = |l: &Layer| match &l.mixer {
        Mixer::Attn { kc, vc, .. } => kc.first().map_or(0, |b| b.len() / cap) + vc.first().map_or(0, |b| b.len() / cap),
        _ => 0,
    };
    layers.iter().map(per).sum::<usize>() + mtp.filter(|h| h.eagle.is_none()).map_or(0, |h| per(&h.layer))
}

/// The installed slot-capacity K/V bytes of every slot (all attention layers plus a shared nextn MTP head).
fn slot_kv_live(layers: &[Layer], mtp: Option<&MtpHead>) -> usize {
    let sum = |l: &Layer| match &l.mixer {
        Mixer::Attn { kc, vc, .. } => kc.iter().chain(vc).map(Buf::len).sum::<usize>(),
        _ => 0,
    };
    layers.iter().map(sum).sum::<usize>() + mtp.filter(|h| h.eagle.is_none()).map_or(0, |h| sum(&h.layer))
}

/// Updates the shortlist out-of-vocabulary sliding window and returns `(new_window, keep_shortlist)`.
/// - Long prompts (`tokens.len() > 64`): only disable when `> 4` AND `> 5%` of tokens fall outside the shortlist
///   (disables immediately for CJK/non-Latin prompts without false-triggering on Unicode symbols in 25K-128K code prompts).
/// - Decode / short sequences (`tokens.len() <= 64`): 64-token rolling bitmask — disables within 5 OOB tokens in a
///   64-token window without false-triggering on scattered Unicode comments over a long reply.
fn update_short_oob(in_set: &[bool], mut win: u64, tokens: &[u32]) -> (u64, bool) {
    if tokens.len() > 64 {
        let oob = tokens.iter().filter(|&&tok| !in_set.get(tok as usize).copied().unwrap_or(false)).count();
        return (win, !(oob > 4 && oob * 20 > tokens.len()));
    }
    for &tok in tokens {
        let miss = !in_set.get(tok as usize).copied().unwrap_or(false);
        win = (win << 1) | u64::from(miss);
        if win.count_ones() > 4 {
            return (win, false);
        }
    }
    (win, true)
}

// v4 binds the GGUF headers/sizes, adapters and KV layout and stores the cvec flag, live token history and sys marker.
const PROMPT_CACHE_VERSION: u32 = 4;

fn kv_kind() -> (String, String) {
    (crate::cuda::kv_k_mode().to_string(), crate::cuda::kv_v_mode().to_string())
}

impl<'a> GpuModel<'a> {
    /// `chunk`: prefill batch in tokens (0 = no batched prefill). `mtp`: load the MTP draft head (needs `nextn`).
    pub fn load(m: &'a Model<'a>, gpu: Box<dyn Backend>, ctx: usize, chunk: usize, vram_margin: usize, k: usize) -> anyhow::Result<GpuModel<'a>> {
        Self::load_part(m, gpu, ctx, chunk, vram_margin, k, 0..m.cfg.n_layer, 1, false, None)
    }

    /// `load` with `n` slots: sequences with their own KV cache and recurrent state each (`ctx` tokens a slot), which
    /// `step_rows` decodes together. No MTP draft head; not for hyper-connection, PLE or QSA models.
    pub fn load_slots(m: &'a Model<'a>, gpu: Box<dyn Backend>, ctx: usize, chunk: usize, vram_margin: usize, n: usize) -> anyhow::Result<GpuModel<'a>> {
        Self::load_slots_kv(m, gpu, ctx, chunk, vram_margin, n, false)
    }

    /// `load_slots` with the slots sharing one `ctx` token budget (`--kv-unified`).
    pub fn load_slots_kv(m: &'a Model<'a>, gpu: Box<dyn Backend>, ctx: usize, chunk: usize, vram_margin: usize, n: usize, unified: bool) -> anyhow::Result<GpuModel<'a>> {
        Self::load_slots_kv_mtp(m, gpu, ctx, chunk, vram_margin, 0, n, unified)
    }

    /// `load_slots_kv` with the requested MTP draft count `k` (`0` = no draft head). The single-device `--parallel`
    /// path uses this so that `--mtp` reaches `load_part`; the head's KV caches are allocated per slot there.
    pub fn load_slots_kv_mtp(m: &'a Model<'a>, gpu: Box<dyn Backend>, ctx: usize, chunk: usize, vram_margin: usize, k: usize, n: usize, unified: bool) -> anyhow::Result<GpuModel<'a>> {
        Self::load_part(m, gpu, ctx, chunk, vram_margin, k, 0..m.cfg.n_layer, n, unified, None)
    }

    /// `load_split` with the same VRAM margin on every device.
    pub fn load_split(m: &'a Model<'a>, gpus: Vec<Box<dyn Backend>>, ctx: usize, chunk: usize, vram_margin: usize, k: usize, ns: usize) -> anyhow::Result<GpuModel<'a>> {
        let margins = vec![vram_margin; gpus.len()];
        Self::load_split_auto(m, gpus, ctx, chunk, &margins, None, k, ns, false, None, 0)
    }

    /// `load` with the layers split over `gpus` in proportion to their free VRAM, or to the shares `split` (`--split`,
    /// or the layer counts `calibrate` chose) when given (each device then fills the rest
    /// of its VRAM with expert slots, keeping its entry of `vram_margin` free), and `ns` slots as in `load_slots`.
    pub fn load_split_margins(m: &'a Model<'a>, gpus: Vec<Box<dyn Backend>>, ctx: usize, chunk: usize, vram_margin: &[usize], split: Option<&[f64]>, k: usize, ns: usize) -> anyhow::Result<GpuModel<'a>> {
        Self::load_split_auto(m, gpus, ctx, chunk, vram_margin, split, k, ns, false, None, 0)
    }

    /// `load_split_margins` with `--kv-unified` (one device only for now).
    pub fn load_split_margins_kv(m: &'a Model<'a>, gpus: Vec<Box<dyn Backend>>, ctx: usize, chunk: usize, vram_margin: &[usize], split: Option<&[f64]>, k: usize, ns: usize, unified: bool) -> anyhow::Result<GpuModel<'a>> {
        ensure!(!unified || gpus.len() == 1, "--kv-unified: one GPU only for now (the layer split has a per-part KV budget)");
        Self::load_split_auto(m, gpus, ctx, chunk, vram_margin, split, k, ns, unified, None, 0)
    }

    /// `load_split_margins` with `--chunk dynamic`: `auto` is `(min, max)` tokens of the per-prompt prefill slab,
    /// which then shares its arena with the expert pools (see `pf_set`). `unified` carries `--kv-unified`.
    pub fn load_split_auto(m: &'a Model<'a>, gpus: Vec<Box<dyn Backend>>, ctx: usize, chunk: usize, vram_margin: &[usize], split: Option<&[f64]>, k: usize, ns: usize, unified: bool, auto: Option<(usize, usize)>, start: usize) -> anyhow::Result<GpuModel<'a>> {
        ensure!(!unified || gpus.len() == 1, "--kv-unified: one GPU only for now (the layer split has a per-part KV budget)");
        Self::load_split_from(m, gpus, ctx, chunk, vram_margin, split, k, ns, unified, auto, start)
    }

    /// `load_split_auto` of the layers `start..` only (the ones before run on `--rpc` workers).
    pub fn load_split_from(m: &'a Model<'a>, gpus: Vec<Box<dyn Backend>>, ctx: usize, chunk: usize, vram_margin: &[usize], split: Option<&[f64]>, k: usize, ns: usize, unified: bool, auto: Option<(usize, usize)>, start: usize) -> anyhow::Result<GpuModel<'a>> {
        ensure!(!unified || gpus.len() == 1, "--kv-unified: one GPU only for now (the layer split has a per-part KV budget)");
        ensure!(vram_margin.len() == gpus.len(), "{} VRAM margin(s) for {} device(s)", vram_margin.len(), gpus.len());
        ensure!(split.is_none_or(|s| s.len() == gpus.len()), "{} layer share(s) for {} device(s)", split.map_or(0, |s| s.len()), gpus.len());
        let n = m.cfg.n_layer;
        if gpus.len() == 1 {
            let g = gpus.into_iter().next().unwrap();
            let margin = vram_margin[0];
            // One device: keep the fork's per-slot MTP head at any slot count (upstream's fixed-chunk path used
            // `load_slots_kv_mtp`; the dynamic path needs `auto` to reach `load_part` too).
            return Self::load_part(m, g, ctx, chunk, margin, k, start..n, ns, unified, auto);
        }
        let rates = gpus.iter().map(|g| copy_rate(g.as_ref())).collect::<anyhow::Result<Vec<_>>>()?;
        let free = gpus.iter().map(|g| Ok(g.mem_info()?.0 as f64)).collect::<anyhow::Result<Vec<_>>>()?;
        let share = split.map_or_else(|| free.clone(), <[f64]>::to_vec);
        let total: f64 = share.iter().sum();
        // ponytail: EAGLE3/DFlash read features across multiple layers into one device's buffers; no drafts when split.
        let k = if gpus.len() > 1 && m.cfg.eagle3.is_some() { crate::say!("EAGLE3 draft head: not available with a multi-GPU layer split, decoding without drafts"); 0 }
            else if gpus.len() > 1 && m.cfg.dflash.is_some() { crate::say!("DFlash draft model: not available with a multi-GPU layer split, decoding without drafts"); 0 }
            else { k };
        let ends: Vec<usize> = split_ends(&share, n - start).into_iter().map(|e| e + start).collect();
        // The PLE layers share one history ring, which lives on one device.
        let ple: Vec<usize> = (0..n).filter(|&il| m.w.layer(il, "ple_key.weight").is_ok()).collect();
        let mut parts = vec![];
        for (i, gpu) in gpus.into_iter().enumerate() {
            let r = ends[i]..ends[i + 1];
            ensure!(!r.is_empty(), "device {i} gets no layers ({:.0}% of {n}, free VRAM {:.0} MB; see --split)", 100.0 * share[i] / total, free[i] / 1048576.0);
            ensure!(ple.iter().all(|il| r.contains(il)) || !ple.iter().any(|il| r.contains(il)), "the PLE layers would be split across devices");
            crate::say!("{} ({}): layers {}..{}, host-to-VRAM copy {:.0} MB/s", gpu.device(), gpu.name(), r.start, r.end, rates[i]);
            parts.push(Self::load_part(m, gpu, ctx, chunk, vram_margin[i], k, r, ns, false, auto)?);
        }
        if auto.is_some() {
            // A part without its arena sized its prefill buffers for its fixed chunk, so it cannot grow with the
            // others: then every part keeps its resting chunk.
            if parts.iter().any(|p| p.pf_auto.is_none()) {
                if parts.iter().any(|p| p.pf_auto.is_some()) {
                    crate::say!("--chunk dynamic: not every device got its expert arena, so this load runs a fixed chunk");
                }
                for p in &mut parts { p.pf_auto = None; }
            }
            let max = parts.iter().filter_map(|p| p.pf_auto).map(|a| a.max).min().unwrap_or(chunk);
            for p in &mut parts { if let Some(a) = p.pf_auto.as_mut() { a.max = max; } }
        }
        // Every part holds the state of every slot (a part short of VRAM takes fewer).
        let fit: Vec<usize> = parts.iter().map(|p| p.slots()).collect();
        ensure!(fit.iter().all(|&s| s == fit[0]), "--parallel {ns}: the devices fit {fit:?} slots; lower --parallel or --ctx");
        // One draft length for every part: each caps it by its own backend's verify rows.
        let k = parts.iter().map(|p| p.k).min().unwrap();
        let nsnap = parts.iter().map(|p| p.nsnap).min().unwrap();
        for p in &mut parts { p.k = k; p.nsnap = nsnap; }
        let reload = parts[0].needs_reload.clone();
        for p in &mut parts { p.needs_reload = reload.clone(); }
        let mut it = parts.into_iter().rev();
        let mut acc = it.next().unwrap();
        for mut p in it { p.next = Some(Box::new(acc)); acc = p; }
        Ok(acc)
    }

    fn load_part(m: &'a Model<'a>, gpu: Box<dyn Backend>, ctx: usize, chunk: usize, vram_margin: usize, k: usize, range: std::ops::Range<usize>, ns: usize, unified: bool, auto: Option<(usize, usize)>) -> anyhow::Result<GpuModel<'a>> {
        Self::load_part_snap(m, gpu, ctx, chunk, vram_margin, k, range, ns, unified, auto, std::env::var_os("STRATA_SPEC_SNAP").is_some())
    }

    /// `load_part` with the verify snapshots of n-gram drafts on or off (`snap`) instead of `STRATA_SPEC_SNAP`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_part_snap(m: &'a Model<'a>, gpu: Box<dyn Backend>, ctx: usize, chunk: usize, vram_margin: usize, k: usize, range: std::ops::Range<usize>, ns: usize, unified: bool, auto: Option<(usize, usize)>, snap: bool) -> anyhow::Result<GpuModel<'a>> {
        Self::load_part_with_placement(m, gpu, ctx, chunk, vram_margin, k, range, ns, unified, auto, snap, None, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn load_part_with_placement(m: &'a Model<'a>, gpu: Box<dyn Backend>, ctx: usize, chunk: usize, vram_margin: usize, k: usize, range: std::ops::Range<usize>, ns: usize, unified: bool, auto: Option<(usize, usize)>, snap: bool, stream_spec: Option<(DensePlacementPlan, WeightStreamConfig)>, host_cap: Option<u64>, prefill_kv: Option<kvbits::PrefillKv>) -> anyhow::Result<GpuModel<'a>> {
        let stream_resident = stream_spec.as_ref().map(|(plan, _)| plan.fully_resident_layer_count(m));
        let placement_guard = stream_spec.as_ref().map(|(plan, _)| plan.clone());
        ensure!((1..=255).contains(&ns), "--parallel {ns}: 1 to 255 slots");
        if m.cfg.arch == "minicpm5_moe" {
            ensure!(gpu.name() == "cuda", "MiniCPM5 GPU execution currently requires CUDA");
            ensure!(k == 0 || m.cfg.dflash.is_some(), "MiniCPM5 speculation currently supports only the DFlash draft model; MTP (--mtp without --draft-model) is not implemented");
        }
        let last = range.end == m.cfg.n_layer;
        // Every allocation on this device keeps the margin free, the K/V growth and scratch after the load included.
        // A margin larger than the card asks for no resident experts (the tests pass `usize::MAX / 2` for it); as a floor
        // it would refuse the weights and scratch too, so it only sets the budget there, and the after-load check below skips.
        let floor_on = crate::backend::margin_floor() && gpu.mem_info().is_ok_and(|(_, total)| vram_margin < total);
        if floor_on { gpu.set_vram_margin(vram_margin); }
        if let Some(t) = m.w.g.tensors.values().find(|t| !cpu_only(&t.name)
            && GgmlType::from_u32(t.ty).is_ok_and(|ty| !ty.gpu(gpu.name()) && !f32_up(&t.name, ty))) {
            anyhow::bail!("tensor {} has type {}, which the {} backend does not support yet", t.name, GgmlType::from_u32(t.ty)?.name(), gpu.name());
        }
        let c = &m.cfg;
        if let Some((plan, cfg)) = &stream_spec {
            dense_stream::validate_load(m, &*gpu, range.clone(), ns, k, snap, plan, *cfg)?;
        }
        // The dense weights come from 64 MiB chunks on HIP (2 MiB rounding; see `arena`). The chunks may drop after
        // the load: every view holds its chunk in the `Buf`'s keepalive.
        let arena = arena::WeightArena::new(&*gpu);
        // Prompts run in chunks of 4096 where the chunk follows the room.
        let loras = adapters::Adapters::upload(m, &*gpu, range.clone(), last, if auto.is_some() { chunk.max(4096) } else { chunk }.min(ctx))?;
        let up_use = |name: &str, usage: crate::backend::WeightUse| -> anyhow::Result<GpuTensor> {
            let t = m.w.get(name)?;
            loras.beside(&t, arena.upload_with_use(&*gpu, &t, usage)?)
        };
        let up = |name: &str| -> anyhow::Result<GpuTensor> { up_use(name, crate::backend::WeightUse::Other) };
        let up_mat = |name: &str| -> anyhow::Result<GpuTensor> { up_use(name, crate::backend::WeightUse::Matrix) };
        let auto_min = auto.map_or(0, |(min, _)| min);
        let auto = auto.filter(|&(min, _)| chunk >= min && chunk > 0);
        let blocked = auto.and_then(|_| Self::fixed_chunk_reason(m, ns));
        let auto = auto.filter(|_| blocked.is_none());
        let chunk = match blocked {
            Some(reason) => {
                let chunk = chunk.max(4096.min(ctx));
                crate::say!("--chunk dynamic: {reason} prevents sharing GPU memory with the expert pool, using a fixed chunk of {chunk}");
                chunk
            }
            None if auto_min > chunk => {
                crate::say!("--chunk dynamic: the chunk {chunk} is below the dynamic minimum {auto_min}, so this load uses a fixed chunk");
                chunk
            }
            _ => chunk,
        };
        let (free0_stream, total0_stream) = gpu.mem_info()?;
        let (stream_budget, stream_layout) = match stream_spec {
            Some((plan, cfg)) => {
                let (budget, layout) = dense_stream::prepare_load(m, &*gpu, ctx, chunk, vram_margin, plan, cfg, host_cap, (free0_stream, total0_stream))?;
                (Some(budget), Some((layout, cfg)))
            }
            None => (None, None),
        };
        let (mut dense_stream, stream_tensors) = dense_stream_runtime::initialize(m, &*gpu, stream_layout)?;
        let lt_cache = std::cell::RefCell::new(HashMap::<(usize, String), GpuTensor>::new());
        let lt_use = |il: usize, s: &str, usage: crate::backend::WeightUse| -> anyhow::Result<GpuTensor> {
            if let Some(gt) = stream_tensors.get(&(il, s)) {
                return Ok(gt.clone());
            }
            if let Some(plan) = &placement_guard {
                if !plan.is_resident(il, s) {
                    anyhow::bail!("dense layer streaming: unexpected tensor blk.{il}.{s} not in stream layout");
                }
            }
            let p = c.phys_layer.get(il).copied().unwrap_or(il);
            if p != il && !m.w.g.tensors.contains_key(&format!("blk.{il}.{s}")) {
                if let Some(cached) = lt_cache.borrow().get(&(p, s.to_string())) {
                    return Ok(cached.clone());
                }
            }
            let t = m.w.layer(il, s)?;
            let gt = loras.beside(&t, arena.upload_with_use(&*gpu, &t, usage)?)?;
            lt_cache.borrow_mut().insert((p, s.to_string()), gt.clone());
            Ok(gt)
        };
        let lt = |il: usize, s: &str| -> anyhow::Result<GpuTensor> { lt_use(il, s, crate::backend::WeightUse::Other) };
        let lt_mat = |il: usize, s: &str| -> anyhow::Result<GpuTensor> { lt_use(il, s, crate::backend::WeightUse::Matrix) };
        let mhc_rows = chunk.min(ctx).max(TMAX);
        let mhc_cache = std::cell::RefCell::new(HashMap::<(usize, String), MhcRouter>::new());
        let mhc_load = |il: usize, prefix: &str| -> anyhow::Result<MhcRouter> {
            let p = c.phys_layer.get(il).copied().unwrap_or(il);
            if p != il && !m.w.g.tensors.contains_key(&format!("blk.{il}.{prefix}.weight")) {
                if let Some(cached) = mhc_cache.borrow().get(&(p, prefix.to_string())) {
                    return Ok(cached.clone());
                }
            }
            let weight = lt_mat(il, &format!("{prefix}.weight"))?;
            let bias = m.w.layer(il, &format!("{prefix}.bias"))?.to_f32();
            let out_dim = bias.len();
            let buf = gpu.zeros::<f32>(32 + mhc_rows * out_dim.max(24))?;
            gpu.put(&bias, &buf, 0)?;
            let router = MhcRouter { weight, buf, out_dim };
            mhc_cache.borrow_mut().insert((p, prefix.to_string()), router.clone());
            Ok(router)
        };
        let hc_read = |p: &str| -> anyhow::Result<HcRead> {
            let norm = up(&format!("{p}norm.weight"))?;
            let mat = |s: &str| up_mat(&format!("{p}{s}.weight"));
            let inject = optional_hc_inject(m, &format!("{p}inject.weight"))?
                .map(|w| arena.upload_with_use(&*gpu, &w, crate::backend::WeightUse::Matrix)).transpose()?;
            Ok(HcRead { norm, down: mat("down")?, up: mat("up")?, inject })
        };
        let hcn = c.hc_n.max(1);
        let (free0, _) = gpu.mem_info()?;
        let uma = gpu.is_uma();
        let (dk, nk, nv) = (c.ssm_d_state, c.ssm_n_group, c.ssm_dt_rank);
        let channels = c.ssm_d_inner + 2 * nk * dk;
        let kv = c.n_head_kv * c.head_dim;
        // Several slots of a model without experts: each slot's attention KV starts at KV_START positions and doubles
        // when a request needs more (`kv_need`), up to `ctx`, so that short requests do not each hold `ctx` of VRAM.
        // ponytail: an MoE keeps `ctx` a slot, as its expert slots take the VRAM the KV would grow into.
        // `--kv-unified`: `ctx` is the total budget, each slot starts at `ctx / ns`, and `kv_need` moves capacity
        // between slots without changing the total.
        // A host-RAM KV layer (STRATA_KV_HOST) keeps its `ctx`: growing allocates in VRAM.
        // `STRATA_KV_GROW_MOE=1` grows the one slot of a model with experts too (the expert slots give up what the KV
        // takes); with `--parallel` each slot of such a model keeps `ctx`.
        ensure!(!unified || ns > 1, "--kv-unified needs --parallel greater than 1");
        ensure!(!unified || !(0..c.n_layer).any(crate::host_attn::on_host), "--kv-unified does not combine with STRATA_KV_HOST");
        // The advertised `ctx` is the total budget: every slot needs at least KV_MIN positions, so reject a budget
        // that cannot cover them instead of silently overcommitting beyond `--ctx`.
        if unified { check_unified_ctx(ns, ctx)?; }
        let grow_one = ns == 1 && std::env::var_os("STRATA_KV_GROW_MOE").is_some_and(|v| v != "0");
        let grow = (unified || ((ns > 1 && !c.is_moe() || grow_one) && ctx > KV_START))
            && !(0..c.n_layer).any(crate::host_attn::on_host);
        let base = if unified { (ctx / ns).max(KV_MIN) } else { ctx };
        let mut kv0 = if unified { base } else if grow { KV_START } else { ctx };
        let k = k.min(gpu.verify_rows() - 1);
        // The draft head goes with the last layers (a split model's last part): it reads their hidden rows.
        let mtp = k > 0 && c.n_nextn > 0 && range.end == c.n_layer;
        // Each slot owns its live state. Leave 512 MiB of scratch, and half the remaining room on MoE
        // models for experts. Snapshot storage is outside this estimate.
        let ns = if ns > 1 {
            // Attention-only models have no convolution state (ssm_conv is zero).
            let delta_bytes = 4 * (c.ssm_conv.saturating_sub(1) * channels + nv * c.ssm_dv() * dk);
            let attn_bytes = |rows, heads, dim| 2 * (gpu.kv_words(rows * heads * dim, dim) + gpu.kv_words_v(rows * heads * dim, dim));
            let on_host = crate::host_attn::on_host;
            let stage_bytes = if std::env::var_os("STRATA_HA_NO_STAGE").is_none()
                && range.clone().any(|il| c.layers[il] == LayerKind::Attn && on_host(il))
            {
                // Host KV disables growth, so the single shared staging pair covers ctx rows.
                attn_bytes(ctx, c.n_head_kv, c.head_dim)
            } else { 0 };
            let per = |rows| {
                let attn = attn_bytes(rows, c.n_head_kv, c.head_dim);
                let draft = if mtp {
                    c.eagle3.as_ref().map_or(attn, |ec| attn_bytes(ctx, ec.n_head_kv, ec.head_dim))
                } else { 0 };
                slot_state_bytes(range.clone(), &c.layers, delta_bytes, attn, uma, on_host) + draft
            };
            let max_lora_rows = TMAX.max(if chunk > 0 && ns > STEP_ROWS { ns.min(128) } else { 0 });
            let w = part_weight_bytes(m, range.clone(), last, gpu.has_lora_rows(), max_lora_rows);
            let room = free0.saturating_sub(w.saturating_add(vram_margin).saturating_add(1 << 29))
                / if c.is_moe() { 2 } else { 1 };
            let room = room.saturating_sub(stage_bytes);
            if unified {
                // The whole budget is reserved now: base per slot, so every slot can start without a reallocation.
                let total = per(kv0).saturating_mul(ns);
                ensure!(total <= room, "--kv-unified: a {ctx}-token budget needs {:.0} MB for the slots' KV and state,                     over the {:.0} MB this card leaves; lower --ctx or use --kv q8", total as f64 / 1048576.0, room as f64 / 1048576.0);
                crate::say!("--kv-unified: {} tokens total, {} base per slot ({} slots)", ctx, kv0, ns);
                ns
            } else {
                let fit = |rows| room.checked_div(per(rows)).unwrap_or(ns);
                // Short of VRAM for every slot (a BF16 4B on 12 GB): start at KV_MIN positions, which holds a short chat.
                if grow && fit(kv0) < ns { kv0 = KV_MIN; }
                let fit = fit(kv0).clamp(1, ns);
                if fit < ns { crate::say!("--parallel {ns}: the state of {fit} slots fits in GPU memory; the other requests wait for a free slot"); }
                fit
            }
        } else { ns };
        if unified {
            // The invariant the initial budget check above promises to callers: the starting capacities fit `--ctx`.
            ensure!(kv0.saturating_mul(ns) <= ctx,
                "--kv-unified: the initial {ns} x {kv0}-token capacities exceed the {ctx}-token budget");
        }
        let qsa_on = c.idx_top_k > 0 && (0..c.n_layer).any(|il| m.w.layer(il, "indexer.k_proj.weight").is_ok());
        if qsa_on { ensure!(c.idx_head_dim == QSA_D && c.idx_n_head == QSA_H, "QSA indexer: {} heads of {} (the GPU kernels take {QSA_H} of {QSA_D})", c.idx_n_head, c.idx_head_dim); }

        let k = k.min(gpu.verify_rows() - 1);
        // Paged KV streaming (--kv-stream): this part's full-attention layers take their KV from a paged pool
        // (KvRuntime) instead of contiguous kc/vc. Qualifying: one slot (the runtime is single-sequence), drafts
        // limited to the MTP head (the `nextn` block at layer n_layer can join the pool as one more logical layer
        // under --kv-stream-mtp ‒ head_paged below ‒ while DFlash and an external draft model do not compose), no
        // host-KV layers, and a non-turbo KV mode (the paged store does not rotate yet). QSA models qualify: each
        // layer streams its selected pages into the shared ring slot just before its attention (Stage C). The pool is
        // allocated before the layers so their kc/vc stay empty; one that does not fit falls back to contiguous.
        let kv_stream = crate::kv_stream::enabled();
        // The paged store/attention kernels implement modes 0..3 (f16/q8/q4/q2); turbo modes and q5 (mode 7) are not paged.
        let unsupported_kv = crate::cuda::kv_k_mode() >= 4 || crate::cuda::kv_v_mode() >= 4;
        let host_kv = (0..c.n_layer).any(crate::host_attn::on_host);
        // The MTP head composes with the paged pool (its layer's contiguous cache is the kv_pl.get fallback);
        // DFlash (its own draft machinery over the main model's states) and a draft without an MTP head do not.
        let mtp_ok = k == 0 || (c.n_nextn > 0 && c.dflash.is_none());
        let grow_moe = std::env::var_os("STRATA_KV_GROW_MOE").is_some_and(|v| v != "0");
        let mut paged_kv = kv_stream && gpu.name() != "metal" && ns == 1 && !grow && mtp_ok && !host_kv && !unsupported_kv && !crate::cuda::llama_numerics()
            && c.arch != "minicpm5_moe" && !grow_moe;
        // The in-file MTP head (il == n_layer) can ride the pool as logical layer n_pl too — opt-in
        // (--kv-stream-mtp, STRATA_KV_STREAM_MTP): its KV then shares the pool's slots, the ping-pong ring banks
        // and the LRU, saving the head's own full-context contiguous cache (at ctx 524288 q8 hd 256 that is
        // ~512 MB) for the expert cache. Off by default: at 450K+ context the graphed contiguous head decodes
        // faster — the pool's eviction churn costs the head's dense history more than the saved VRAM pays. An
        // EAGLE3 companion head (its own geometry + buffers) and a host-KV head layer (its CPU attention reads the
        // contiguous cache) stay contiguous either way.
        let head_paged = paged_kv && std::env::var("STRATA_KV_STREAM_MTP").map_or(false, |v| crate::kv_stream::stream_flag_on(&v))
            && k > 0 && c.n_nextn > 0 && range.end == c.n_layer
            && c.eagle3.is_none() && !crate::host_attn::on_host(c.n_layer);
        if kv_stream && !paged_kv {
            let why = if gpu.name() == "metal" { "Metal".to_string() } else if ns > 1 { format!("--parallel {ns} slots") }
                else if k > 0 { "a draft model".to_string() } else if host_kv { "host-KV layers".to_string() }
                else if crate::cuda::llama_numerics() { "--llama-numerics".to_string() }
                else if c.arch == "minicpm5_moe" { "MiniCPM5".to_string() }
                else if grow { "dynamic KV growth".to_string() } else if grow_moe { "STRATA_KV_GROW_MOE".to_string() }
                else { "unsupported KV modes (turbo/q5)".to_string() };
            crate::say!("gpu_model: --kv-stream is not used here ({why}); the contiguous caches are");
        }
        let mut kvrt = if paged_kv {
            let n_pl = range.clone().filter(|&il| c.layers[il] == LayerKind::Attn).count();
            // The head rides the pool as one more logical layer (its KV rows are the model's: same hd, same mode).
            let n_lay = n_pl + head_paged as usize;
            let (k_row, v_row) = (gpu.kv_words(kv, c.head_dim) * 2, gpu.kv_words_v(kv, c.head_dim) * 2);
            let page_size = crate::kv_stream::PAGE_SIZE;
            let n_pages = ctx.div_ceil(page_size);
            // The resident budget: STRATA_KV_RESIDENT_MIB (--kv-resident-mib), or a quarter of the VRAM the weights
            // and the margin leave (as inkling2's paged pool). The decode budget (STRATA_KV_RESIDENT_MIB_DECODE,
            // --kv-resident-mib-decode) sizes the pool to the larger of the two; prefill keeps the smaller active cap
            // so its streaming stays predictable, and a decode ubatch promotes its attended cold pages into the
            // extra slots instead of re-streaming them every token.
            let mib = std::env::var("STRATA_KV_RESIDENT_MIB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
            let mib_decode = std::env::var("STRATA_KV_RESIDENT_MIB_DECODE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
            let free_w = free0.saturating_sub(part_weight_bytes(m, range.clone(), last, gpu.has_lora_rows(), TMAX) + vram_margin);
            let resident = if mib > 0 { mib * (1 << 20) } else { free_w / 4 };
            let per_cell = n_lay * (k_row + v_row);
            let n_slots = crate::kv_stream::KvStream::slots_for(resident, per_cell).min(n_pages.max(1));
            let n_slots_decode = if mib_decode > 0 { crate::kv_stream::KvStream::slots_for(resident.max(mib_decode * (1 << 20)), per_cell).min(n_pages.max(1)) } else { n_slots };
            if n_slots == 0 {
                crate::say!("gpu_model: --kv-stream's resident budget ({:.0} MB) fits no pool slot; the contiguous caches are used", resident as f64 / 1048576.0);
                paged_kv = false;
                None
            } else {
                // The ring slot's pages per layer: room for one ubatch's streamed attended pages. QSA's selection can
                // scatter across a long context (a 4K chunk's union spans up to every page it has reached — 272 at
                // 90K tokens — so the slot defaults to the whole context), tunable (STRATA_KV_RING_PAGES); each extra
                // page costs page_size * (k_row + v_row) bytes per layer. The 4096 cap is a full 1M-token context.
                let n_ring = std::env::var("STRATA_KV_RING_PAGES").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&v| v > 0)
                    .unwrap_or_else(|| n_pages.saturating_sub(n_slots).max(1));
                let n_ring = n_ring.min(n_pages.max(1));
                match crate::kv_runtime::KvRuntime::new(gpu.as_ref(), n_lay, n_slots, n_slots_decode, n_ring, 2, page_size, k_row, v_row, n_pages, k_row + v_row) {
                    Ok(rt) => Some(rt),
                    Err(e) => { crate::say!("gpu_model: paged KV pool not allocated ({e:#}); the contiguous caches are used"); paged_kv = false; None }
                }
            }
        } else { None };
        // The pool slot of each full-attention layer of this part (the Attn layers of `range`, in order); None
        // elsewhere. The paged head (layer n_layer) takes the slot after them.
        let mut n_pl = 0usize;
        let mut kv_pl: Vec<Option<usize>> = (0..c.n_layer).map(|il| {
            if paged_kv && range.contains(&il) && c.layers[il] == LayerKind::Attn { let p = n_pl; n_pl += 1; Some(p) } else { None }
        }).collect();
        if paged_kv && head_paged { kv_pl.push(Some(n_pl)); }
        // The draft head goes with the last layers (a split model's last part): it reads their hidden rows.
        let mtp = k > 0 && c.n_nextn > 0 && range.end == c.n_layer;
        let nsnap = if k > 0 && snap && c.n_nextn > 0 {
            // N-grams beside the head (`hybrid_spec_step`) may draft past `--mtp`.
            k.max(HYBRID_DRAFTS.min(gpu.verify_rows() - 1)).min(SNAP_MAX)
        } else if k > 0 {
            k.min(SNAP_MAX)
        } else if snap {
            SNAP_MAX.min(gpu.verify_rows() - 1)
        } else {
            0
        };
        let load_layer = |il: usize, kind: LayerKind| -> anyhow::Result<Layer> {
            let mixer = if kind == LayerKind::Delta {
                Mixer::Delta {
                    qkv: lt_mat(il, "attn_qkv.weight")?, gate: lt_mat(il, "attn_gate.weight")?, beta: lt_mat(il, "ssm_beta.weight")?,
                    alpha: lt_mat(il, "ssm_alpha.weight")?, dt_bias: lt(il, "ssm_dt.bias")?, a: lt(il, "ssm_a")?,
                    conv_w: lt(il, "ssm_conv1d.weight")?, norm: lt(il, "ssm_norm.weight")?, out: lt_mat(il, "ssm_out.weight")?,
                    conv: (0..ns).map(|_| gpu.zeros::<f32>((c.ssm_conv - 1) * channels)).collect::<anyhow::Result<_>>()?,
                    s: (0..ns).map(|_| gpu.zeros::<f32>(nv * c.ssm_dv() * dk)).collect::<anyhow::Result<_>>()?,
                    snap: if nsnap > 0 {
                        let stride = gpu.delta_snap_stride().max(1);
                        Some((0..ns).map(|_| Ok::<_, anyhow::Error>(Snap {
                            sc: gpu.zeros::<f32>(nsnap * (c.ssm_conv - 1) * channels)?,
                            ss: gpu.zeros::<f32>(nsnap.div_ceil(stride) * c.ssm_d_inner * dk)?,
                            y: gpu.zeros::<f32>(TMAX * channels)?,
                            b: gpu.zeros::<f32>(TMAX * nv)?,
                            g: gpu.zeros::<f32>(TMAX * nv)?,
                        })).collect::<anyhow::Result<Vec<_>>>()?)
                    } else { None },
                }
            } else {
                let qsa_layer = qsa_on && il < c.n_layer && m.w.layer(il, "indexer.k_proj.weight").is_ok();
                // The MTP head's layer keeps its cache in VRAM (see `mtp_forward`): its verify rows decode on the GPU.
                let head = il >= c.n_layer;
                // The CPU attention runs only for a dense layer on the host: not a sparse one, no sinks and no window
                // (the decode path tests the same conditions), and not with the KV window dropping positions.
                let cpu_reads = !head && !qsa_layer && !c.attn_sinks && !c.swa.get(il).copied().unwrap_or(false)
                    && !std::env::var_os("STRATA_KV_WINDOW").is_some_and(|v| v != "0");
                Mixer::Attn {
                    q: lt_mat(il, "attn_q.weight")?, k: lt_mat(il, "attn_k.weight")?, v: lt_mat(il, "attn_v.weight")?,
                    qn: if c.arch == "minicpm5_moe" { None } else { Some(lt(il, "attn_q_norm.weight")?) },
                    kn: if c.arch == "minicpm5_moe" { None } else { Some(lt(il, "attn_k_norm.weight")?) },
                    gate: if c.arch == "minicpm5_moe" { Some(lt_mat(il, "attn_gate.weight")?) } else { None },
                    o: lt_mat(il, "attn_output.weight")?,
                    sink: if c.attn_sinks { Some(lt(il, "attn_sinks.weight")?) } else { None },
                    // The paged pool holds these layers' KV instead (kvrt Some): the contiguous caches stay empty.
                    // The paged MTP head (head_paged: layer n_layer rides the pool as the last logical layer) empties
                    // too; an unpaged head (no --kv-stream, EAGLE3, host-KV, turbo) keeps its contiguous cache.
                    kc: if let Some(buf) = &prefill_kv {
                        vec![buf.view(il, 0, ctx * kv * 2)?]
                    } else if paged_kv && (il < c.n_layer || head_paged) { vec![] } else { (0..ns).map(|_| if head { gpu.alloc(gpu.kv_words(kv0 * kv, c.head_dim) * 2) } else { kv_alloc(gpu.as_ref(), il, gpu.kv_words(kv0 * kv, c.head_dim) * 2, cpu_reads) }).collect::<anyhow::Result<_>>()? },
                    vc: if let Some(buf) = &prefill_kv {
                        vec![buf.view(il, 1, ctx * kv * 2)?]
                    } else if paged_kv && (il < c.n_layer || head_paged) { vec![] } else { (0..ns).map(|_| if head { gpu.alloc(gpu.kv_words_v(kv0 * kv, c.head_dim) * 2) } else { kv_alloc(gpu.as_ref(), il, gpu.kv_words_v(kv0 * kv, c.head_dim) * 2, cpu_reads) }).collect::<anyhow::Result<_>>()? },
                    qsa: if qsa_layer {
                        Some(Qsa {
                            kp: lt_mat(il, "indexer.k_proj.weight")?, qp: lt_mat(il, "indexer.q_proj.weight")?,
                            kn: lt(il, "indexer.k_norm.weight")?, qn: lt(il, "indexer.q_norm.weight")?,
                            // Rows of 128 floats per position, as the KV rows (`kv_bufs`): ctx / 4 blocks of 512.
                            pool: (0..ns).map(|_| gpu.zeros::<f32>(ctx * QSA_D / QSA_POOL)).collect::<anyhow::Result<_>>()?, ring: (4 * il * QSA_RING) as u64,
                        })
                    } else { None },
                }
            };
            let ffn = if c.is_moe_layer(il) {
                let shared = if m.w.layer(il, "ffn_up_shexp.weight").is_ok() {
                    Some(Shared {
                        gate_inp: lt_mat(il, "ffn_gate_inp_shexp.weight").ok(), gate: lt_mat(il, "ffn_gate_shexp.weight")?,
                        up: lt_mat(il, "ffn_up_shexp.weight")?, down: lt_mat(il, "ffn_down_shexp.weight")?,
                    })
                } else { None };
                Ffn::Moe { router: lt_mat(il, "ffn_gate_inp.weight")?, shared, bias: if c.arch == "minicpm5_moe" { Some(lt(il, "exp_probs_b.bias")?) } else { None } }
            } else {
                Ffn::Dense { gate: lt_mat(il, "ffn_gate.weight")?, up: lt_mat(il, "ffn_up.weight")?, down: lt_mat(il, "ffn_down.weight")? }
            };
            let hc = if c.hc_n > 0 { Some([hc_read(&format!("blk.{il}.hc_attn_"))?, hc_read(&format!("blk.{il}.hc_ffn_"))?]) } else { None };
            let mk = c.mhc_layer_kinds.get(il).copied().unwrap_or(0);
            let mhc = if c.mhc_streams > 0 && mk != 0 {
                Some((mk, mhc_load(il, "mhc_attn")?, mhc_load(il, "mhc_ffn")?))
            } else {
                None
            };
            let ple = if m.w.layer(il, "ple_key.weight").is_ok() {
                let conv = if stream_tensors.contains_key(&(il, "ple_conv1d.weight")) {
                    lt(il, "ple_conv1d.weight")?
                } else {
                    let kw = m.w.layer(il, "ple_conv1d.weight")?;
                    let conv = gpu.zeros::<f32>(kw.rows * kw.cols)?;
                    gpu.put(&kw.to_f32(), &conv, 0)?;
                    GpuTensor::new(GgmlType::F32, kw.rows, kw.cols, conv)
                };
                Some(Ple {
                    key: lt_mat(il, "ple_key.weight")?, value: lt_mat(il, "ple_value.weight")?, norm_key: lt(il, "ple_norm_key.weight")?,
                    norm_query: lt(il, "ple_norm_query.weight")?, norm_conv: lt(il, "ple_norm_conv.weight")?,
                    conv,
                })
            } else { None };
            let (attn_norm, post_norm) = if hc.is_some() { (None, None) } else { (Some(lt(il, "attn_norm.weight")?), Some(lt(il, "post_attention_norm.weight")?)) };
            Ok(Layer { attn_norm, post_norm, hc, mhc, ple, mixer, ffn })
        };
        let layers = range.clone().map(|il| load_layer(il, c.layers[il])).collect::<anyhow::Result<Vec<_>>>()?;
        let (output_norm, output_hc) = if !last { (None, None) } else if c.hc_n > 0 { (None, Some(hc_read("output_hc_")?)) } else { (Some(up("output_norm.weight")?), None) };
        let ple_ring = if c.n_embd_ple > 0 {
            Some((0..ns).map(|_| Ok((gpu.zeros::<f32>(16 * hcn * c.n_embd)?, gpu.zeros::<f32>(16 * hcn * c.n_embd)?))).collect::<anyhow::Result<Vec<_>>>()?)
        } else { None };
        let mut output_lora: Vec<LoraDown> = Vec::new();
        let output = if last {
            // One way only: beside the matrix like every other adapter (`Adapters`), or, where the backend has no such step (Metal), below.
            let mut out_adapters = Vec::new();
            if !m.adapters_beside() && let Ok(base) = m.w.get("output.weight") {
                for l in &m.loras {
                    if let Some(e) = l.entries.get("output.weight")
                        && e.n_expert == 1 && base.cols == e.in_dim && base.rows == e.out_dim
                    {
                        let mult = if l.alpha > 0.0 { l.scale * l.alpha / e.rank as f32 } else { l.scale };
                        out_adapters.push((mult, e));
                    }
                }
            }
            if !out_adapters.is_empty() && gpu.has_lora_rows() && c.hadamard.is_none() {
                let up_f32 = |v: &[Vec<f32>]| -> anyhow::Result<Buf> {
                    let f = v.concat();
                    let b = gpu.zeros::<f32>(f.len())?;
                    gpu.put(&f, &b, 0)?;
                    Ok(b)
                };
                for (mult, e) in out_adapters {
                    output_lora.push(LoraDown { mult, rank: e.rank, nexp: 1, a: up_f32(&e.a)?, b: up_f32(&e.b)? });
                }
                crate::say!("lora: output.weight ({} adapter(s)) applied at runtime on GPU", output_lora.len());
                Some(up_mat("output.weight")?)
            } else if !out_adapters.is_empty() {
                use rayon::prelude::*;
                let base = m.w.get("output.weight")?;
                let need = (base.rows as u64).checked_mul(base.cols as u64).and_then(|n| n.checked_mul(4))
                    .ok_or_else(|| anyhow::anyhow!("lora: output.weight F32 size overflow"))?;
                if let Some(avail) = crate::memory::available_ram() {
                    anyhow::ensure!(
                        need < avail,
                        "lora: output.weight takes {} MB of host RAM as F32 once applied, and only {} MB is available",
                        need >> 20, avail >> 20
                    );
                }
                let mut w = base.to_f32();
                for (mult, e) in out_adapters {
                    let (a, b, rank, in_dim) = (&e.a[0], &e.b[0], e.rank, e.in_dim);
                    w.par_chunks_mut(in_dim).enumerate().for_each(|(o, row)| {
                        for r in 0..rank {
                            let c = mult * b[o * rank + r];
                            for (wv, av) in row.iter_mut().zip(&a[r * in_dim..(r + 1) * in_dim]) { *wv += c * av; }
                        }
                    });
                }
                let b = gpu.alloc(w.len() * std::mem::size_of::<f32>())?;
                gpu.put(&w, &b, 0)?;
                Some(GpuTensor::new(GgmlType::F32, base.rows, base.cols, b))
            } else {
                Some(up_mat("output.weight").or_else(|_| up_use("token_embd.weight", crate::backend::WeightUse::Embedding))?)
            }
        } else { None };
        let dflash = if k > 0 && last && ns == 1 {
            if let Some(dc) = c.dflash.clone() {
                dflash_check(m, &dc, gpu.name())?;
                let df_kv = dc.n_head_kv * dc.head_dim;
                let df_q = dc.n_head * dc.head_dim;
                let df_attp = dc.n_head * ATT_SPLITS * (dc.head_dim + 2);
                let mut dl_layers = Vec::with_capacity(dc.n_layer);
                for il in 0..dc.n_layer {
                    let df_other = |s: &str| {
                        let t = m.w.get(&format!("dflash.blk.{il}.{s}.weight"))?;
                        let gt = upload_f32_operand(&*gpu, &arena, &t)?;
                        arena.record_owned(gt.buf(), gpu.name());
                        Ok::<_, anyhow::Error>(gt)
                    };
                    let df_mat = |s: &str| {
                        let t = m.w.get(&format!("dflash.blk.{il}.{s}.weight"))?;
                        let gt = gpu.upload_with_use(&t, crate::backend::WeightUse::Matrix)?;
                        arena.record_owned(gt.buf(), gpu.name());
                        Ok::<_, anyhow::Error>(gt)
                    };
                    dl_layers.push(DFlashLayer {
                        attn_norm: df_other("attn_norm")?,
                        q: df_mat("attn_q")?,
                        k: df_mat("attn_k")?,
                        v: df_mat("attn_v")?,
                        qn: df_other("attn_q_norm")?,
                        kn: df_other("attn_k_norm")?,
                        o: df_mat("attn_output")?,
                        post_norm: df_other("ffn_norm")?,
                        gate: df_mat("ffn_gate")?,
                        up: df_mat("ffn_up")?,
                        down: df_mat("ffn_down")?,
                        attn_conv: if dc.conv_kernel_size > 0 {
                            Some(DFlashConv { base: df_other("attn_conv_base")?, proj: df_mat("attn_conv_proj")? })
                        } else { None },
                        mlp_conv: if dc.conv_kernel_size > 0 {
                            Some(DFlashConv { base: df_other("mlp_conv_base")?, proj: df_mat("mlp_conv_proj")? })
                        } else { None },
                        kc: (0..ns).map(|_| gpu.zeros::<u16>(gpu.kv_words(ctx * df_kv, dc.head_dim))).collect::<anyhow::Result<_>>()?,
                        vc: (0..ns).map(|_| gpu.zeros::<u16>(gpu.kv_words_v(ctx * df_kv, dc.head_dim))).collect::<anyhow::Result<_>>()?,
                        is_swa: dc.layer_swa.get(il).copied().unwrap_or(false),
                    });
                }
                let swa_cnt = dl_layers.iter().filter(|l| l.is_swa).count();
                let markov = if dc.sample_from_anchor && m.w.get("dflash.markov_w1.weight").is_ok() && m.w.get("dflash.markov_w2.weight").is_ok() {
                    let w1t = m.w.get("dflash.markov_w1.weight")?;
                    let w2t = m.w.get("dflash.markov_w2.weight")?;
                    anyhow::ensure!(w1t.ty == w2t.ty && w1t.cols == w2t.cols && w1t.rows == w2t.rows && w2t.rows == c.n_vocab,
                        "DSpark markov weights: w1 {}x{} {}, w2 {}x{} {}, target vocab {}", w1t.cols, w1t.rows, w1t.ty.name(), w2t.cols, w2t.rows, w2t.ty.name(), c.n_vocab);
                    let rank = w1t.cols;
                    let conf = match m.w.get("dflash.conf_proj.weight") {
                        Ok(ct) => {
                            let mut cw = vec![0f32; ct.cols];
                            let rb = ct.row_bytes();
                            anyhow::ensure!(ct.rows == 1 && rb <= ct.data.len() && cw.len() == dc.n_embd + rank,
                                "DSpark conf_proj.weight: {}x{} {}, expected {} features (n_embd {} + rank {})",
                                ct.cols, ct.rows, ct.ty.name(), dc.n_embd + rank, dc.n_embd, rank);
                            crate::quant::dequant_row(ct.ty, &ct.data[..rb], &mut cw);
                            let cb = match m.w.get("dflash.conf_proj.bias") {
                                Ok(bt) => {
                                    anyhow::ensure!(bt.ty == GgmlType::F32 && bt.data.len() >= 4,
                                        "DSpark conf_proj.bias: {} {} bytes", bt.ty.name(), bt.data.len());
                                    f32::from_le_bytes(bt.data[..4].try_into().unwrap())
                                }
                                Err(_) => 0.0,
                            };
                            Some((cw, cb))
                        }
                        Err(_) => None,
                    };
                    Some(DSparkMarkov {
                        w1_ty: w1t.ty,
                        w1_raw: w1t.data.to_vec(),
                        w2: up_mat("dflash.markov_w2.weight")?,
                        rank,
                        w1buf: gpu.zeros::<f32>(rank)?,
                        bias: gpu.zeros::<f32>(c.n_vocab)?,
                        amax: gpu.zeros::<i32>(1)?,
                        conf,
                    })
                } else { None };
                // The DSpark markov bias spans the whole target vocab, so it cannot be added to shortlist-narrowed
                // logits: with a markov head the shortlist stays off.
                let short = if markov.is_some() || (!output_lora.is_empty() && !gpu.supports_lora_rows_subset()) { None } else { build_shortlist(m, &*gpu, output.as_ref())? };
                let has_short = short.is_some();
                let selector = if dc.selector_rank > 0 {
                    let pt = m.w.get("dflash.selector.pred_codebook.weight")?;
                    let st = m.w.get("dflash.selector.succ_codebook.weight")?;
                    Some(DFlash2Selector {
                        hidden_proj: up_mat("dflash.selector.hidden_proj.weight")?,
                        h_proj: gpu.zeros::<f32>(TMAX * dc.selector_rank)?,
                        pred_raw: pt.data.to_vec(),
                        pred_ty: pt.ty,
                        succ_raw: st.data.to_vec(),
                        succ_ty: st.ty,
                        rank: dc.selector_rank,
                        top_k: dc.selector_top_k.max(1),
                    })
                } else { None };
                let conv_dyn_len = if dc.conv_kernel_size > 0 && dc.conv_group_size > 0 {
                    TMAX * 2 * dc.conv_kernel_size * (dc.n_embd / dc.conv_group_size)
                } else { 1 };
                crate::detail!(
                    "DFlash{} block-diffusion drafter loaded: {} layers (SWA={swa_cnt}, full={}), block_size={}, k={k}, w={}, target_layers={:?}, markov_rank={}, conf_head={}",
                    if selector.is_some() { "2" } else { "" },
                    dc.n_layer,
                    dc.n_layer - swa_cnt,
                    dc.block_size,
                    dl_layers.first().map_or("?", |l| l.q.ty.name()),
                    dc.target_layer_ids,
                    markov.as_ref().map_or(0, |mk| mk.rank),
                    markov.as_ref().is_some_and(|mk| mk.conf.is_some()),
                );
                Some(DFlashGpu {
                    fc: up_mat("dflash.fc.weight")?,
                    hidden_norm: upload_f32_operand(&*gpu, &arena, &m.w.get("dflash.hidden_norm.weight")?)?,
                    norm: upload_f32_operand(&*gpu, &arena, &m.w.get("dflash.norm.weight")?)?,
                    layers: dl_layers,
                    feat: gpu.zeros::<f32>(TMAX * dc.target_layer_ids.len() * c.n_embd)?,
                    // hc_mix indexes its gate buffer per position (g[t*hc*n + c*n + i]), so it needs
                    // TMAX rows; 12.0 => sigmoid ~ 1 => plain stream mean.
                    dfg: { let n = (TMAX * c.hc_n * c.n_embd).max(1); let b = gpu.zeros::<f32>(n)?; gpu.put(&vec![12.0f32; n], &b, 0)?; b },
                    dfm: gpu.zeros::<f32>(TMAX * c.n_embd)?,
                    th: gpu.zeros::<f32>(TMAX * dc.n_embd)?,
                    x: gpu.zeros::<f32>(TMAX * dc.n_embd)?,
                    h: gpu.zeros::<f32>(TMAX * dc.n_embd)?,
                    h2: gpu.zeros::<f32>(if dc.conv_kernel_size > 0 { TMAX * dc.n_embd } else { 1 })?,
                    conv_dyn: gpu.zeros::<f32>(conv_dyn_len)?,
                    q: gpu.zeros::<f32>(TMAX * df_q)?,
                    k: gpu.zeros::<f32>(dc.n_layer.max(1) * TMAX * df_kv)?,
                    k_ctx: gpu.zeros::<f32>(dc.n_layer.max(1) * TMAX * df_kv)?,
                    v_ctx: gpu.zeros::<f32>(dc.n_layer.max(1) * TMAX * df_kv)?,
                    att: gpu.zeros::<f32>(TMAX * df_q)?,
                    attp: gpu.zeros::<f32>(TMAX * df_attp)?,
                    ge: gpu.zeros::<f32>(TMAX * dc.n_ff)?,
                    ue: gpu.zeros::<f32>(TMAX * dc.n_ff)?,
                    ctx_step: gpu.zeros::<i32>(2 * TMAX)?,
                    step_swa: gpu.zeros::<i32>(2 * TMAX)?,
                    step_full: gpu.zeros::<i32>(2 * TMAX)?,
                    selector,
                    markov,
                    pos: 0,
                    pend_ctx: 0,
                    short,
                    short_oob: std::cell::Cell::new(0),
                    use_short: std::cell::Cell::new(has_short),
                    cur_block: std::cell::Cell::new(dc.block_size),
                    low_streak: std::cell::Cell::new(0),
                    gate: std::cell::Cell::new(DraftGate::default()),
                    cfg: dc,
                })
            } else { None }
        } else { None };
        let mut pin_guard = LoadPinGuard { gpu: &*gpu, cache: None, pinned_host: Vec::new() };
        let mtp_head = if mtp {
            let il = c.n_layer;
            if let Some(ec) = c.eagle3.clone() {
                let eg_kv = ec.n_head_kv * ec.head_dim;
                let layer = Layer {
                    attn_norm: None,
                    post_norm: Some(lt(il, "post_attention_norm.weight")?),
                    hc: None,
                    mhc: None,
                    ple: None,
                    mixer: Mixer::Attn {
                        q: lt_mat(il, "attn_q.weight")?,
                        k: lt_mat(il, "attn_k.weight")?,
                        v: lt_mat(il, "attn_v.weight")?,
                        qn: Some(lt(il, "nextn.enorm.weight")?),
                        kn: Some(lt(il, "nextn.hnorm.weight")?),
                        gate: None,
                        o: lt_mat(il, "attn_output.weight")?,
                        // The head's cache stays in VRAM: its verify rows decode on the GPU, and a host-backed head
                        // would run its whole cache on the CPU every step (see `mtp_forward`).
                        kc: (0..ns).map(|_| gpu.alloc(gpu.kv_words(ctx * eg_kv, ec.head_dim) * 2)).collect::<anyhow::Result<_>>()?,
                        vc: (0..ns).map(|_| gpu.alloc(gpu.kv_words_v(ctx * eg_kv, ec.head_dim) * 2)).collect::<anyhow::Result<_>>()?,
                        qsa: None,
                        sink: None,
                    },
                    ffn: Ffn::Dense {
                        gate: lt_mat(il, "ffn_gate.weight")?,
                        up: lt_mat(il, "ffn_up.weight")?,
                        down: lt_mat(il, "ffn_down.weight")?,
                    },
                };
                let attp_len = ec.n_head * ATT_SPLITS * (ec.head_dim + 2);
                let eg = Eagle3Gpu {
                    fc: lt_mat(il, "eagle3.fc.weight")?,
                    output: lt_mat(il, "eagle3.output.weight")?,
                    feat: gpu.zeros::<f32>(TMAX * 3 * c.n_embd)?,
                    cur_g: gpu.zeros::<f32>(TMAX * c.n_embd)?,
                    q: gpu.zeros::<f32>(TMAX * ec.n_head * ec.head_dim)?,
                    k: gpu.zeros::<f32>(TMAX * eg_kv)?,
                    v: gpu.zeros::<f32>(TMAX * eg_kv)?,
                    att: gpu.zeros::<f32>(TMAX * ec.n_head * ec.head_dim)?,
                    attp: gpu.zeros::<f32>(TMAX * attp_len)?,
                    ge: gpu.zeros::<f32>(TMAX * ec.n_ff)?,
                    ue: gpu.zeros::<f32>(TMAX * ec.n_ff)?,
                    cfg: ec,
                };
                Some(MtpHead {
                    layer,
                    eh_proj: None,
                    enorm: lt(il, "nextn.enorm.weight")?,
                    hnorm: lt(il, "nextn.hnorm.weight")?,
                    head_norm: Some(lt(il, "nextn.shared_head_norm.weight")?),
                    hc_head: None,
                    worker: None,
                    step_buf: gpu.zeros::<i32>(2 * TMAX)?,
                    emb: gpu.zeros::<f32>(TMAX * c.n_embd)?,
                    eh: gpu.zeros::<f32>(TMAX * 2 * c.n_embd)?,
                    x: gpu.zeros::<f32>(TMAX * c.n_embd)?,
                    pos: 0,
                    eagle: Some(eg),
                    saved_x: gpu.zeros::<f32>(c.n_embd)?,
                    pend: vec![],
                    rows: gpu.zeros::<f32>(TMAX * c.n_embd)?, nrows: 0,
                    adapt_window: 0x0FFF,
                    adapt_skip: 0,
                    short: None,
                    short_oob: std::cell::Cell::new(0),
                    use_short: std::cell::Cell::new(false),
                    slots: (0..ns).map(|_| MtpSlotState::new(&*gpu, c.n_embd, false)).collect::<anyhow::Result<_>>()?,
                    cur: 0,
                })
            } else {
                let short = if !output_lora.is_empty() && !gpu.supports_lora_rows_subset() { None } else { build_shortlist(m, &*gpu, output.as_ref())? };
                let has_short = short.is_some();
                Some(MtpHead {
                    layer: load_layer(il, LayerKind::Attn)?,
                    eh_proj: Some(lt_mat(il, "nextn.eh_proj.weight")?),
                    enorm: lt(il, "nextn.enorm.weight")?,
                    hnorm: lt(il, "nextn.hnorm.weight")?,
                    head_norm: if c.hc_n > 0 { None } else { Some(lt(il, "nextn.shared_head_norm.weight")?) },
                    hc_head: if c.hc_n > 0 { Some(hc_read(&format!("blk.{il}.nextn.hc_head_"))?) } else { None },
                    // A dense head never raises the worker's mailbox: a worker there would wait on it forever (#141).
                    // SAFETY: `m: &'a Model<'a>` is borrowed for `'a`, keeping `*m` alive and at a stable
                    // address while `GpuModel<'a>` (and `MtpHead`) lives; `GpuModel::drop` (and `MtpHead`'s
                    // field drop order) stops and joins the worker before backend teardown and before `'a`
                    // ends, and any early error in `load_part` drops `mtp_head` before returning.
                    worker: if c.is_moe_layer(c.n_layer) { Some(unsafe { CpuWorker::new(m, &*gpu, vec![c.n_layer])? }) } else { None },
                    step_buf: gpu.zeros::<i32>(2 * TMAX)?,
                    emb: gpu.zeros::<f32>(TMAX * c.n_embd)?,
                    eh: gpu.zeros::<f32>(TMAX * 2 * hcn * c.n_embd)?,
                    x: gpu.zeros::<f32>(TMAX * hcn * c.n_embd)?,
                    pos: 0,
                    eagle: None,
                    saved_x: gpu.zeros::<f32>(hcn * c.n_embd)?,
                    pend: vec![],
                    rows: gpu.zeros::<f32>(TMAX * hcn * c.n_embd)?, nrows: 0,
                    adapt_window: 0x0FFF,
                    adapt_skip: 0,
                    short,
                    short_oob: std::cell::Cell::new(0),
                    use_short: std::cell::Cell::new(has_short),
                    slots: (0..ns).map(|_| MtpSlotState::new(&*gpu, hcn * c.n_embd, has_short)).collect::<anyhow::Result<_>>()?,
                    cur: 0,
                })
            }
        } else { None };

        // Establish the per-device unified-KV quota from the installed base K/V before the expert pools and the rest
        // of the post-load are sized (issue #202). The exact per-row bytes come from the installed buffers.
        let kv_per_row = if unified { slot_kv_per_row(&layers, mtp_head.as_ref(), kv0) } else { 0 };
        let kv_quota_owned = if unified && kv_per_row > 0 {
            let quota = kv_per_row.saturating_mul(ctx);
            let live = slot_kv_live(&layers, mtp_head.as_ref());
            gpu.kv_quota_configure(quota, live);
            true
        } else { false };

        let ke = c.n_expert_used.max(1);
        let mut sizes = decode_sizes(c, ke, qsa_on);
        let mhc_ones = if c.mhc_streams > 0 {
            let d = c.mhc_streams * c.n_embd;
            let b = gpu.zeros::<f32>(d)?;
            gpu.put(&vec![1.0f32; d], &b, 0)?;
            Some(b)
        } else {
            None
        };
        let hada = match &c.hadamard {
            Some(r) => {
                // ponytail: the rotated inputs stay floats. A rotated file with int8-input expert types needs a
                // `quant_xq` of "hr" and of the rotated SwiGLU output.
                for (name, info) in &m.w.g.tensors {
                    if name.contains("_exps.") && !GgmlType::from_u32(info.ty)?.float_x() {
                        anyhow::bail!("{name}: a rotated (prism.hadamard) expert matrix of type {} runs only on the CPU", GgmlType::from_u32(info.ty)?.name());
                    }
                }
                let up = |n: usize| -> anyhow::Result<Buf> { let b = gpu.zeros::<f32>(n)?; gpu.put(r.signs(n), &b, 0)?; Ok(b) };
                if r.dense {
                    // A dense file rotates the inputs of its mixer and FFN matrices; the attention and ssm_out inputs go
                    // through "hr" at their own width: n_embd (signs 0) or one other width for both (signs 2; Ternary
                    // Bonsai 2.5 27B: 6144 against an n_embd of 5120).
                    let w = dense_hadamard_extra_width(c)?;
                    sizes.push(("hr", w.max(c.n_embd)));
                    Some([up(c.n_embd)?, up(c.n_ff)?, up(w)?])
                } else {
                    sizes.push(("hr", c.n_embd));
                    Some([up(c.n_embd)?, up(c.n_ff_exp)?, up(c.n_embd)?]) // signs 2 unused: no attention rotation
                }
            }
            None => None,
        };
        let mut bufs = sizes.into_iter().map(|(name, n)| Ok((name, gpu.zeros::<f32>(TMAX * n)?))).collect::<anyhow::Result<HashMap<_, _>>>()?;
        // The value-head order the ssm_out of a dense rotated file reads (`config::Hadamard::ssm_out_perm`).
        if let Some(perm) = c.hadamard.as_ref().filter(|r| r.dense).and_then(|r| r.ssm_out_perm(c.ssm_d_inner, c.ssm_n_group, c.ssm_dt_rank)) {
            let b = gpu.zeros::<u32>(perm.len())?;
            gpu.put(&perm, &b, 0)?;
            bufs.insert("hperm", b);
        }
        let (x, logits, ids) = (gpu.zeros::<f32>(TMAX * hcn * c.n_embd)?, gpu.zeros::<f32>(TMAX * c.n_vocab)?, gpu.zeros::<i32>(TMAX * ke)?);
        let amax = gpu.zeros::<i32>(TMAX)?;
        let (slots, step_buf) = (gpu.zeros::<i32>(TMAX * ke)?, gpu.zeros::<i32>(2 * TMAX)?);
        let ple_step = gpu.zeros::<i32>(2)?;
        let rope_buf = gpu.zeros::<i32>(2 * TMAX)?;
        let gpu_mrope = gpu.zeros::<i32>(8)?;
        let pf_min = chunk.min(ctx);
        let pf_slab_rest = prefill::Scratch::slab_bytes(m, pf_min);
        let auto_cap = auto.map_or(ctx, |(_, cap)| if cap == 0 { ctx } else { cap.min(ctx) });
        let qsa_rows = auto_cap.max(pf_min).next_multiple_of(64);
        let qsa_reserve = if qsa_on {
            4 * qsa_rows * (c.idx_top_k + QSA_POOL + 1) + 4 * qsa_rows * (ctx / QSA_POOL + 1).div_ceil(32)
        } else { 0 };
        let att_reserve = 2 * ctx * c.n_head_kv * c.head_dim * 2 + (768 << 20) + qsa_reserve + (384 << 20) + (384 << 20);
        let pf_extras = prefill::Scratch::extra_bytes(m, auto_cap.min(ctx));
        // Under an enforced margin the arena leaves room on top of it for the buffers made after it (a margin above
        // `att_reserve` used to hide them there, and the check after the load then halved the chunk): the QSA scratch
        // (`QsaBufs`: `sel` and `mask` are `qsa_reserve`, plus `score` and each slot's `ring` and `saved`), the int8
        // activation scratch the first prompt grows at the largest chunk (`lazy_scratch`, two buffers) and the prefill
        // buffers outside the slab (`pf_extras`, up to six). Each rounds up to a 2 MiB granule on HIP; on the other
        // backends that over-reserves a few MB.
        let post_arena = if floor_on {
            let (qsa, qsa_bufs) = if qsa_on {
                (qsa_reserve + 4 * QSA_ROWS.max(TMAX) * (ctx / QSA_POOL) + 2 * ns * 4 * c.n_layer * QSA_RING, 3 + 2 * ns)
            } else { (0, 0) };
            let saved_bytes: usize = if ns == 1 { saved_lens(&layers).map(|(c, s)| c + s).sum() } else { 0 };
            qsa + saved_bytes + lazy_scratch(c, auto_cap) + ((qsa_bufs + 2 + 6) << 21)
        } else { 0 };
        let held = (vram_margin + post_arena).max(1536 << 20).max(att_reserve);
        let draft_reserve = m.draft_model.as_deref().map_or(0, |dm| {
            let d = &dm.cfg;
            let nattn = d.layers.iter().filter(|&&k| k == LayerKind::Attn).count();
            let dense: usize = dm.w.g.tensors.values().filter(|t| !t.name.contains("exps"))
                .map(|t| dm.w.g.bytes(t).len()).sum();
            dense + 2 * nattn * ctx * d.n_head_kv * d.head_dim * 2 + prefill::Scratch::bytes_for(dm, 4096.min(ctx))
        });
        let arena_bytes = if auto.is_some() && c.is_moe() && m.loras.is_empty() {
            (&*gpu).mem_info()?.0.saturating_sub(held).saturating_sub(pf_extras).saturating_sub(draft_reserve).saturating_sub(gpu.kv_quota_protected())
        } else {
            0
        };
        let pf_max = match auto {
            Some(_) if arena_bytes > pf_slab_rest + (64 << 20) => {
                prefill::Scratch::fit_chunk(m, arena_bytes - pf_slab_rest, pf_min, auto_cap.max(pf_min))
            }
            _ => pf_min,
        };
        // Hyper-connection prefill scratch is ~4x larger a token, so a large chunk leaves fewer expert slots: qwen4exp at
        // 943 tokens (warm) prefills 447 tok/s with 1024, 347 with 4096. Long prompts gain (each chunk restages the experts
        // not resident: Flash-Next at 4764 tokens 132 -> 158 tok/s on a 3060), so `calibrate` picks per machine.
        // Routed-expert LoRA factors go to the device before the expert budget is taken. The old path (host deltas in
        // `apply_lora_gpu_down`, no graphs, no chunked prefill) stays where the backend has no `lora_rows` (Vulkan) or
        // the experts read rotated inputs.
        let has_exp_lora = m.loras.iter().flat_map(|l| l.entries.keys()).any(|n| n.ends_with(".ffn_down_exps.weight"));
        let lora_host = has_exp_lora && !gpu.has_lora_rows() || !m.loras.is_empty() && c.hadamard.is_some();
        let mut lora_down: HashMap<usize, Vec<LoraDown>> = HashMap::new();
        let mut lora_tmp = None;
        if has_exp_lora && !lora_host {
            let up = |v: &[Vec<f32>]| -> anyhow::Result<Buf> { let f = v.concat(); let b = gpu.zeros::<f32>(f.len())?; gpu.put(&f, &b, 0)?; Ok(b) };
            let mut rank = 0;
            for l in &m.loras {
                for (name, e) in &l.entries {
                    let Some(il) = name.strip_prefix("blk.").and_then(|r| r.strip_suffix(".ffn_down_exps.weight")).and_then(|i| i.parse::<usize>().ok()) else { continue };
                    // The part's layers and the MTP block after them.
                    if il < range.start || il > range.end { continue; }
                    let mult = if l.alpha > 0.0 { l.scale * l.alpha / e.rank as f32 } else { l.scale };
                    lora_down.entry(il).or_default().push(LoraDown { mult, rank: e.rank, nexp: e.n_expert, a: up(&e.a)?, b: up(&e.b)? });
                    rank = rank.max(e.rank);
                }
            }
            if rank > 0 { lora_tmp = Some(gpu.zeros::<f32>(TMAX.max(chunk.min(ctx)) * ke * rank)?); }
        }
        let mut pf_arena: Option<Buf> = None;
        if auto.is_some() && arena_bytes <= pf_slab_rest + (64 << 20) {
            crate::say!("--chunk dynamic: the {} MB left after the margin and the attention buffers hold no arena with a prefill buffer; this load runs a fixed chunk", arena_bytes >> 20);
        }
        let want = prefill::Scratch::slab_bytes(m, pf_max).saturating_sub(pf_slab_rest);
        let cache_range = range.start..range.end + (mtp && c.eagle3.is_none()) as usize;
        let arena_fits = arena_bytes > pf_slab_rest + (64 << 20);
        // `--arena`: with all experts in host memory the GPU copies from, those a prompt's buffer pushes out come back
        // from there, and no RAM is set aside for them (the host K/V caches have their memory already). Not where the
        // arena holds every expert at rest, and not under `--fixed-experts`: then the very same experts must come back.
        let in_place = want > 0 && arena_fits && std::env::var_os("STRATA_FIXED_EXPERTS").is_none()
            && crate::expert_cache::full_cache_bytes(m)? > arena_bytes - pf_slab_rest && {
            home_experts(m, &*gpu, cache_range.clone());
            crate::expert_cache::experts_in_place(m, &*gpu, cache_range.clone())
        };
        let ram = crate::memory::available_ram().unwrap_or(0) as usize;
        let share = (crate::memory::total_ram().unwrap_or(0) / 4) as usize;
        let evict = want.min(ram.saturating_sub(2 << 30)).min(share);
        let no_ram = want > 0 && evict == 0 && !in_place;
        if no_ram && arena_fits {
            crate::say!("--chunk dynamic: no RAM to park the experts a prompt's buffer pushes out, so this load runs a fixed chunk");
        }
        if arena_fits && !no_ram {
            match { let _strict = crate::backend::strict_margin(); gpu.zeros::<u8>(arena_bytes) } {
                Ok(a) => match ExpertCache::new_in(m, &*gpu, 0, vram_margin, cache_range.clone(), Some((&a, ((a.addr() + a.len() as u64 - pf_slab_rest as u64) & !15).saturating_sub(a.addr()) as usize))) {
                    Ok(mut c) => {
                        c.uncap();
                        if !in_place && evict > 0 && evict < want {
                            crate::say!("--chunk dynamic: {} MB of RAM for the experts the prefill buffer pushes out ({} needed; past it a long prompt reads them from the model)", evict >> 20, want >> 20);
                        }
                        if in_place { c.set_in_place(); }
                        let kept = in_place || want > 0 && evict > 0 && c.reserve_evicted(evict);
                        if want > 0 && !kept {
                            c.unpin_mapped(&*gpu);
                            crate::say!("--chunk dynamic: no RAM to park the experts a prompt's buffer pushes out, so this load runs a fixed chunk");
                        } else {
                            if std::env::var_os("STRATA_EXPERT_MB").is_some() {
                                crate::say!("--chunk dynamic: STRATA_EXPERT_MB is not used, the arena sizes the expert pools");
                            }
                            let arena_mb = a.len() >> 20;
                            let slot_mb = c.slot_bytes_total() >> 20;
                            pin_guard.cache = Some(c);
                            pf_arena = Some(a);
                            crate::say!("--chunk dynamic: arena {arena_mb} MB of VRAM (expert pool {slot_mb} MB; {} MB kept outside it for the attention buffers of a deep pass), {}; VRAM {} MB free",
                                held >> 20,
                                if in_place { "no host cache needed".to_string() } else if kept { format!("host cache {} MB of RAM reserved", evict >> 20) }
                                else { "no room to grow the buffer, so no host cache".to_string() },
                                (&*gpu).mem_info()?.0 >> 20);
                        }
                    }
                    Err(e) => crate::say!("--chunk dynamic: {e:#}; the prefill buffer gets its own VRAM"),
                },
                Err(e) => crate::say!("--chunk dynamic: no single {} MB block for the expert arena ({e:#}); the prefill buffer gets its own VRAM", arena_bytes >> 20),
            }
        }
        let pf = if chunk > 0 && !lora_host {
            match &pf_arena {
                Some(a) => {
                    let base = (a.addr() + a.len() as u64 - pf_slab_rest as u64) & !15;
                    let view = Buf::new(base, (a.addr() + a.len() as u64 - base) as usize, a.clone());
                    Some(prefill::Scratch::with_slab(m, &*gpu, pf_min, view)?)
                }
                None => {
                    let big = if auto.is_some() { pf_min.max(4096.min(ctx)) } else { pf_min };
                    match prefill::Scratch::new(m, &*gpu, big) {
                        Ok(s) => Some(s),
                        Err(e) if big != pf_min => {
                            crate::say!("prefill buffer: {e:#}; the chunk stays {pf_min}");
                            Some(prefill::Scratch::new(m, &*gpu, pf_min)?)
                        }
                        Err(e) => return Err(e).context("prefill buffer"),
                    }
                }
            }
        } else { None };
        let pf_rows = if auto.is_some() && pf_arena.is_some() { pf_max } else { pf.as_ref().map_or(0, |p| p.chunk) };
        // Pre-allocate the prefill int8 activation scratch before sizing the expert pools so the first full-chunk
        // prompt does not allocate lazily after other processes lower free VRAM below `--vram-margin`.
        let q8_reserved = if floor_on {
            match pf.as_ref() {
                Some(p) if pf_arena.is_none() => gpu.reserve_q8(q8_prefill_bytes(c, p.chunk)).unwrap_or(false),
                Some(_) => gpu.reserve_q8(q8_prefill_bytes(c, pf_rows)).unwrap_or(false),
                None => false,
            }
        } else { false };
        let qsa = if qsa_on {
            let (top, nbs) = (c.idx_top_k / QSA_POOL, ctx / QSA_POOL);
            let (sst, mw) = (1 + c.idx_top_k + QSA_POOL, (nbs + 1).div_ceil(32));
            let rows = pf_rows.next_multiple_of(64);
            // Decode reads cell-list rows 0 .. TMAX; a prefill chunk (STRATA_QSA_GATHER) writes one row a token, so the
            let sel_rows = TMAX.max(pf_rows);
            let per = |_| gpu.zeros::<f32>(c.n_layer * QSA_RING);
            Some(QsaBufs { stats: std::env::var("STRATA_QSA_STATS").is_ok_and(|v| v == "1").then(prefill::GatherStats::default),
                ring: (0..ns).map(per).collect::<anyhow::Result<_>>()?, saved: (0..ns).map(per).collect::<anyhow::Result<_>>()?, score: gpu.zeros::<f32>(QSA_ROWS.max(TMAX) * nbs)?,
                           sel: gpu.zeros::<i32>(sel_rows * sst)?, mask: gpu.zeros::<u32>((rows * mw).max(1))?, top, nbs, sst, mw })
        } else { None };
        // Each slot's `save_state` copy, before the expert plan so that it leaves room for them (one slot allocates it
        // at its first `save_state`).
        let mut seqs: Vec<Seq> = (0..ns).map(|_| Seq { ple_prev: [-1, -1], saved_ple_prev: [-1, -1], ple_undo: ([-1, -1], vec![]), ..Default::default() }).collect();
        if ns > 1 {
            for q in &mut seqs { q.saved = alloc_saved(&*gpu, &layers, true)?; }
        } else if floor_on {
            seqs[0].saved = alloc_saved(&*gpu, &layers, false).unwrap_or_default();
        }
        let saved = std::mem::take(&mut seqs[0].saved);
        // `step_batch` covers plain dense attention models in one part; the rest decode `STEP_ROWS` rows a forward.
        // A model with DeltaNet layers or experts takes the layers of the prefill (`prefill_chunk` in rows mode), also
        // over the parts of a --device split.
        let dense = layers.iter().all(|l| matches!(l.mixer, Mixer::Attn { .. }) && matches!(l.ffn, Ffn::Dense { .. }));
        let one = range.start == 0 && last;
        let plain = (one || !dense) && (!last || output_norm.is_some() && output.is_some()) && !mtp && c.hc_n == 0 && c.n_embd_ple == 0 && !qsa_on
            && c.hadamard.is_none() && layers.iter().enumerate().all(|(il, l)| l.attn_norm.is_some() && l.post_norm.is_some() && l.mhc.is_none() && l.ple.is_none()
                && c.rope_layer.get(range.start + il).copied().unwrap_or(true));
        let bt = match &pf {
            // MiniCPM5 interleaves independent slots without a shared row forward for prefill or decode.
            Some(p) if ns > STEP_ROWS && plain && gpu.kv_rows() && c.arch != "minicpm5_moe" => {
                // ponytail: 128 rows a forward, the size of the CUDA argmax scratch; split the argmax to go past it.
                let cap = ns.min(pf_rows).min(128);
                let rows = pf_rows;
                Some(Batch { dense, cap, rows, step: gpu.zeros::<i32>(2 * rows)?, kvt: gpu.zeros::<u64>(layers.len() * 2 * rows)?, logits: gpu.zeros::<f32>(if last { cap * c.n_vocab } else { 1 })?,
                             amax: gpu.zeros::<i32>(cap)?, attp: gpu.zeros::<f32>(cap * c.n_head * ATT_SPLITS * (c.head_dim + 2))? })
            }
            _ => None,
        };
        let (output_lora_zero, output_lora_tmp) = if !output_lora.is_empty() {
            let max_rows = TMAX
                .max(bt.as_ref().map_or(0, |b| b.cap))
                .max(dflash.as_ref().map_or(0, |d| d.cfg.block_size));
            let max_rank = output_lora.iter().map(|d| d.rank).max().unwrap_or(0);
            (Some(gpu.zeros::<i32>(max_rows)?), Some(gpu.zeros::<f32>(max_rows * max_rank)?))
        } else {
            (None, None)
        };
        let mut ext_draft = if k > 0 && last && ns == 1 && m.draft_model.is_some() {
            let dm = m.draft_model.as_deref().unwrap();
            let d_gpu = gpu.share()?;
            let dchunk = if auto.is_some() { 4096.min(ctx) } else { chunk };
            let mut dg = match Self::load_part(dm, d_gpu, ctx, dchunk, vram_margin, 0, 0..dm.cfg.n_layer, 1, false, None) {
                Ok(g) => g,
                Err(e) if auto.is_some() && dchunk != chunk => {
                    crate::say!("draft model: {e:#}; loading it again with a {chunk} token chunk");
                    Self::load_part(dm, gpu.share()?, ctx, chunk, vram_margin, 0, 0..dm.cfg.n_layer, 1, false, None)?
                }
                Err(e) => return Err(e),
            };
            dg.graph_tag = 1u64 << 62;
            if dg.saved.is_empty() {
                dg.saved = alloc_saved(&*dg.gpu, &dg.layers, false)?;
            }
            Some(Box::new(dg))
        } else {
            None
        };
        // STRATA_KV_HOST: one layer's cache-sized VRAM buffer pair. Prefill copies a host layer's cache prefix into it
        // (a DMA copy, ~10x what the attention kernel reads from mapped memory) and runs the usual kernel on it.
        let kv_stage = match range.clone().zip(&layers).filter(|(il, _)| *il < c.n_layer && crate::host_attn::on_host(*il))
            .filter_map(|(_, l)| match &l.mixer { Mixer::Attn { kc, vc, .. } => Some((kc.first()?.len(), vc.first()?.len())), _ => None })
            .reduce(|a, b| (a.0.max(b.0), a.1.max(b.1))) {
            Some((bk, bv)) if std::env::var_os("STRATA_HA_NO_STAGE").is_none() => match (gpu.alloc(bk), gpu.alloc(bv)) {
                (Ok(k), Ok(v)) => Some((k, v)),
                _ => { crate::say!("host KV: no VRAM for the {} MB prefill staging, prefill reads the cache over PCIe", (bk + bv) >> 20); None }
            },
            _ => None,
        };
        let (free1, _) = gpu.mem_info()?;
        // Past the budget the driver spills buffers to system memory: RADV then runs a long prefill slowly enough to
        // hit amdgpu's job timeout and lose the device. The check now holds the whole margin, as the backend's `alloc`
        // floor does: a cap at 512 MB here let a run start below the margin it was asked to keep free.
        // Without a `--vram-margin` on the command line only the first 512 MB are checked, as before the floor.
        let floor = if floor_on { vram_margin } else if crate::backend::margin_floor() { 0 } else { vram_margin.min(512 << 20) };
        ensure!(free1 >= floor, "the model, KV cache and prefill scratch leave {} MB of VRAM free, under the {} MB \
            margin: lower --ctx or --parallel, use --kv q8 or a smaller --chunk (--vram-margin 0 skips this check)", free1 >> 20, floor >> 20);

        // Initialize the authoritative live per-device budget ledger for this GPU part.
        let (free1, total1) = gpu.mem_info()?;
        if let Some(b) = &stream_budget {
            let res = stream_resident.unwrap_or(c.n_layer);
            dense_stream::check_vram_budget(free1, total1, b.post_load_reserve(!saved.is_empty())?, ctx, chunk.min(ctx), res, c.n_layer, "loaded")?;
        }
        let slack = crate::gpu_arena::wddm_slack_bytes();
        let wddm_reserve = cfg!(target_os = "windows") || std::env::var_os("STRATA_WDDM_SLACK_MB").is_some();
        let init_strategy = if pin_guard.cache.is_some() {
            crate::gpu_arena::StorageStrategy::Contiguous
        } else if c.is_moe() && crate::expert_cache::map_wanted(m) {
            crate::gpu_arena::StorageStrategy::Mapped
        } else {
            crate::gpu_arena::StorageStrategy::select(&*gpu, false, false)
        };
        let mut ledger = crate::gpu_arena::DeviceLedger::new(
            total1,
            free0,
            vram_margin.saturating_add(slack),
            uma,
            init_strategy,
        );
        let mut kv_usage = measure_kv_usage(
            range.start,
            c.n_layer,
            layers.iter().map(attn_kv_bufs),
            mtp_head.as_ref().and_then(|h| attn_kv_bufs(&h.layer)),
            kv_stage.as_ref(),
            crate::host_attn::on_host,
        );
        // measure_kv_usage skips views. Count the dedicated prefill owner once.
        if let Some(slab) = &prefill_kv { kv_usage.device_bytes += slab.slab.len(); }
        if let Some(rt) = &kvrt {
            kv_usage.paged_device_bytes = paged_pool_bytes(&rt.pool.layout);
            kv_usage.paged_host_bytes = rt.pool.layout.host_bytes();
        }
        let mut saved_tracker = arena::OwnedAllocTracker::default();
        for (a, b) in saved.iter().chain(seqs.iter().flat_map(|q| q.saved.iter())) {
            saved_tracker.record(a, a.len());
            saved_tracker.record(b, b.len());
        }
        let saved_live_bytes = saved_tracker.bytes();
        let pending_saved = if saved.is_empty() {
            recurrent_state_bytes(c, range.clone())?
        } else {
            0
        };
        let pf_live_bytes = pf.as_ref().map_or(0, |p| p.bytes());
        let lazy = if floor_on || wddm_reserve {
            if q8_reserved {
                LAZY_FIXED
            } else {
                lazy_scratch_for_backend(gpu.name(), c, pf_rows)
            }
        } else {
            0
        };
        let mut staging_tracker = arena::OwnedAllocTracker::default();
        if let Some(ds) = &dense_stream {
            for sl in &ds.slots {
                staging_tracker.record(&sl.buf, sl.buf.len());
            }
        }
        let staging_live_bytes = staging_tracker.bytes();
        let after = after_pools(&*gpu, m, dense_stream.is_some());
        let dense_live_bytes = arena.allocated_bytes();
        ledger.set_category(crate::gpu_arena::BudgetCategory::ResidentDense, dense_live_bytes);
        ledger.set_category(crate::gpu_arena::BudgetCategory::Staging, staging_live_bytes);
        ledger.set_category(crate::gpu_arena::BudgetCategory::KvCache, kv_usage.ledger_kv_bytes(uma));
        ledger.set_category(crate::gpu_arena::BudgetCategory::SavedState, saved_live_bytes.saturating_add(pending_saved));
        ledger.set_category(crate::gpu_arena::BudgetCategory::PrefillScratch, pf_live_bytes.saturating_add(lazy));
        ledger.set_category(crate::gpu_arena::BudgetCategory::AfterPools, after);
        let mut host_pinned = 0usize;
        let mut host_mapped = kv_usage.host_bytes + kv_usage.paged_host_bytes;
        if let Some(ds) = &dense_stream {
            host_pinned += if ds.host_pinned { ds.host_slab.len() } else { 0 };
            host_mapped += ds.host_slab.len();
        }
        ledger.update_host_memory(0, host_pinned, 0, host_mapped);
        ledger.reconcile(free1);

        if pin_guard.cache.is_none() && c.is_moe() {
            let free_now = free1.min(gpu.mem_info()?.0);
            let addressing = crate::expert_cache::ExpertAddressing::from_env();
            let expert_plan = Self::planned_expert_reservation(m, &*gpu, 0)?;
            let override_bytes = std::env::var("STRATA_EXPERT_MB")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .map(|mb| mb << 20);
            let (mut budget, mut clamped) = ledger.plan_expert_budget(
                free_now,
                pending_saved.saturating_add(lazy).saturating_add(after),
                expert_plan.metadata_bytes,
                expert_plan.segment_slack_bytes,
                expert_plan.strategy,
                override_bytes,
            );
            let protected = gpu.kv_quota_protected();
            if protected > 0 {
                let capped = budget.saturating_sub(protected);
                if override_bytes.is_some_and(|req| req > capped) { clamped = true; }
                budget = capped;
            }
            if let Some(req) = override_bytes {
                if clamped {
                    crate::say!(
                        "note: STRATA_EXPERT_MB={} clamped to {} MB by device budget (free {} MB, margin+slack {} MB, saved {} MB, scratch {} MB, runtime {} MB, meta {} MB, unified-KV protected {} MB)",
                        req >> 20,
                        budget >> 20,
                        free_now >> 20,
                        ledger.budget.reserve_bytes >> 20,
                        ledger.budget.saved_state_bytes >> 20,
                        ledger.budget.prefill_scratch_bytes >> 20,
                        ledger.budget.after_pools_bytes >> 20,
                        ledger.budget.expert_metadata_bytes >> 20,
                        protected >> 20,
                    );
                } else {
                    crate::say!("note: STRATA_EXPERT_MB={} override active (reported free device heap: {} MB)", req >> 20, free_now >> 20);
                }
            }
            let _strict = crate::backend::strict_margin();
            pin_guard.cache = Some(ExpertCache::new_with_addressing(m, &*gpu, budget, vram_margin, range.start..range.end + (mtp && c.eagle3.is_none()) as usize, None, addressing)?);
        }
        if let Some(ca) = &pin_guard.cache {
            let res = ca.budget_reservation(0)?;
            ledger.commit_expert_cache(res.target_bytes, res.metadata_bytes, res.segment_slack_bytes, res.strategy);
        }
        crate::detail!("{}", ledger.detail_summary());
        if dense_stream.is_some() && c.is_moe() {
            Self::check_moe_stream_cache(&*gpu, pin_guard.cache.as_ref())?;
        }
        // STRATA_MLOCK_EXPERTS has locked the experts' pages already; registering them with the device (`pin_host`)
        // lets a prompt's staging copies DMA from the mapped file instead of a host copy through the pinned ring, which
        // held the copies under the link's rate. Qwen3.8-Flash-Next UD-IQ4_XS: 57.6 GB in 7 s at load (HIP).
        // Not when the model exceeds RAM: `weights::cold` drops each staged run's pages there, under the device.
        // A backend whose registration copies the pages (`pin_cold_only`: CUDA on cards without read-only
        // registration) takes only the layers with experts outside the slots, the only ones that ever stage.
        // `--arena` on HIP, unless every expert is in VRAM: those that fit in RAM are held there first, whether or not the model fits.
        let (mut expert_reg, mut held) = (None, None);
        let in_file = m.w.g.moe.arena && gpu.copies_from_file() && pin_guard.cache.as_ref().is_some_and(|c| !c.fully_resident());
        let asked = pin_guard.cache.is_some() && (in_file || crate::weights::mlock_experts_on());
        let skip = if !asked || in_file { "" } else if !crate::weights::fits_ram() { "the model does not fit in RAM" }
            else if gpu.host_share() && !m.w.g.anon_spans().is_empty() { "the experts are in the pinned arena" } else { "" };
        if !skip.is_empty() { crate::say!("expert pages: not registered with the device ({skip}); staging copies go through the ring"); }
        if let Some(cache) = pin_guard.cache.as_ref().filter(|_| asked && skip.is_empty()) {
            let cold = |il: usize| cache.layer(il).is_some() && !(0..c.n_expert).all(|e| cache.resident(il, e));
            let mut pages: Vec<(usize, &[u8])> = range.clone().filter(|&il| c.is_moe_layer(il) && (!gpu.pin_cold_only() || cold(il)))
                .flat_map(|il| crate::expert_cache::MATS.iter().filter_map(move |name| m.w.layer(il, name).ok().map(|w| (il, w.data))))
                .collect();
            let mut how = String::new();
            if in_file {
                let tensors: Vec<&[u8]> = pages.iter().map(|p| p.1).collect();
                let (n, h) = crate::weights::HeldPages::new(&tensors);
                how = h.note(&tensors[n..]);
                pages.truncate(n);
                held = Some(h);
            }
            match std::env::var("STRATA_REGISTER_EXPERTS").ok().as_deref() {
                Some("0") => crate::say!("expert pages: not registered (STRATA_REGISTER_EXPERTS=0); staging copies go through the ring"),
                _ if pages.is_empty() => {}
                v => match gpu.pin_host_bg().filter(|_| v != Some("load")) {
                    Some(pin) => {
                        let mb = pages.iter().map(|p| p.1.len()).sum::<usize>() >> 20;
                        crate::say!("expert pages: registering {mb} MB with the device in the background; staging copies go through the ring until then (STRATA_REGISTER_EXPERTS=load: at load)");
                        // The thread holds the model's mapping (`Gguf::mapping`), so the pages stay mapped for as long
                        // as it reads them, even if the model and this part are dropped or forgotten meanwhile.
                        // `ExpertRegistration` stops and joins it before the backend goes.
                        let mapping = m.w.g.mapping();
                        let pages: Vec<(usize, usize, usize)> = pages.iter().map(|&(il, d)| (il, d.as_ptr() as usize, d.len())).collect();
                        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                        let halt = stop.clone();
                        let thread = std::thread::Builder::new().name("strata-register".into()).spawn(move || {
                            let _mapping = mapping;
                            crate::weights::unpin_this_thread();
                            // SAFETY: each range lies in the model's mapped shards, which `_mapping` keeps mapped
                            // until this closure returns.
                            let pin = |p: usize, n: usize| pin(unsafe { std::slice::from_raw_parts(p as *const u8, n) });
                            register_expert_pages(pages.into_iter(), &pin, &halt, " in the background");
                        });
                        expert_reg = ExpertRegistration::started(stop, thread);
                    }
                    None => register_at_load(&*gpu, &pages, &how),
                },
            }
        }
        let moe_layers: Vec<usize> = range.clone().filter(|&il| c.is_moe_layer(il)).collect();
        let hc_cnt = if c.hc_n > 0 { Some(gpu.zeros::<u32>(hc_cnt_len(c, ctx, chunk))?) } else { None };
        let host_exp = if pin_guard.cache.is_some() && !moe_layers.is_empty() { HostShare::new(m, &*gpu, &moe_layers)? } else { None };
        // SAFETY: `m: &'a Model<'a>` is borrowed for `'a`, keeping `*m` alive and at a stable address
        // while `GpuModel<'a>` lives; `GpuModel::drop` stops and joins `self.worker` before backend
        // teardown and before `'a` ends, and any early error in `load_part` drops `worker` before returning.
        let worker = if !moe_layers.is_empty() { Some(unsafe { CpuWorker::new(m, &*gpu, moe_layers)? }) } else { None };
        // R3a: prefetch the next layer's experts predicted by the previous token's routing there. Disabled on gfx11xx/iGPU
        // where the small L2 cache causes prefetching to evict active lines and hurt decode throughput.
        let want_prefetch = std::env::var("STRATA_MOE_PREFETCH").is_ok_and(|v| v != "0");
        if c.is_moe() && want_prefetch && !gpu.moe_prefetch_supported() {
            crate::say!("note: STRATA_MOE_PREFETCH ignored on {} (gfx11xx/iGPU L2 cache too small for MoE expert prefetch)", gpu.device());
        }
        let prefetch = c.is_moe() && gpu.moe_prefetch_supported() && want_prefetch;
        let pids = if prefetch { Some(gpu.zeros::<i32>((c.n_layer + 1) * c.n_expert_used)?) } else { None };
        // Next-layer dense weight prefetch reads layer `il + 1`'s weight pointers directly, which alias
        // reusable staging slots while dense layer streaming is active.
        let dense_pf = match if dense_stream.is_none() { dense_prefetch_mib(&*gpu, c) } else { 0 } {
            0 => None,
            mib => {
                let table = gpu.zeros::<u64>(2 * DENSE_PF_MAX * layers.len().max(1))?;
                let mut n = Vec::new();
                for (i, l) in layers.iter().enumerate() {
                    let r = dense_ranges(l, mib << 20);
                    let flat: Vec<u64> = r.iter().flat_map(|&(p, b)| [p, b as u64]).collect();
                    if !flat.is_empty() { gpu.put(&flat, &table, 2 * DENSE_PF_MAX * i)?; }
                    n.push(r.len());
                }
                crate::say!("dense weights: next layer's first {mib} MiB are read while the combine waits for the CPU (STRATA_DENSE_PREFETCH)");
                Some(DensePf { table, n })
            }
        };
        let mb = |b: usize| b as f64 / 1048576.0;
        if let Some((chunks, bytes)) = arena.summary() {
            crate::say!("dense weights: {chunks} arena chunks, {} MB of them used", bytes >> 20);
        }
        let kv_summary = format_kv_summary(kv_usage, kv0, ns, grow, ctx);
        crate::say!(
            "GPU memory: {:.0} MB for weights and state ({kv_summary}, prefill {:.0} MB), expert slots {:.0} MB, resident experts{}",
            mb(free0.saturating_sub(free1)),
            mb(pf.as_ref().map_or(0, |p| p.bytes())),
            mb(pin_guard.cache.as_ref().map_or(0, |x| x.slot_bytes_total())),
            pin_guard.cache.as_ref().map_or(String::new(), |x| if x.mapped() {
                format!("; plus {} of {} experts read in place from the model file ({:.0} MB)", x.resident_count(), x.total_experts(), mb(x.mapped_bytes()))
            } else {
                format!("; plus {} of {} experts on the GPU in {:.0} MB", x.resident_count(), x.total_experts(), mb(x.slot_bytes_total()))
            }),
        );
        if let Some(rt) = kvrt.as_ref() {
            let lay = &rt.pool.layout;
            let page_b = lay.page_size * (lay.k_row + lay.v_row);
            crate::detail!("paged KV pool (--kv-stream): {} resident slots x {} layers + shared 2 x {}-page ping-pong ring ({:.0} MB VRAM; resident caps prefill {:.0} MB / decode {:.0} MB across layers), {:.0} MB pinned host store for {ctx} tokens (page {})",
                lay.n_slots, lay.n_layers, lay.n_ring,
                mb(lay.n_layers * (lay.n_slots * page_b) + 2 * lay.n_ring * page_b),
                mb(lay.n_layers * rt.stream.cap_prefill * page_b), mb(lay.n_layers * rt.stream.cap_decode * page_b),
                mb(lay.host_bytes()), lay.page_size);
        }
        // R3: expert bytes per token and the per-layer working set, against the 6 MB L2 of the V100, so the prefetch
        // decision has numbers in the log (the attained GB/s is printed after a bench run).
        if let Some(ca) = &pin_guard.cache {
            let k = c.n_expert_used;
            let per = (0..ca.layers_len()).map(|il| ca.active_set_bytes(il, k)).max().unwrap_or(0);
            crate::detail!("expert traffic: {:.1} MB per layer active set (top-{k}), {:.1} MB per token over {} MoE layers{}",
                mb(per), mb(ca.token_bytes(k)), ca.total_experts() / c.n_expert.max(1),
                if prefetch { ", next-layer L2 prefetch on (STRATA_MOE_PREFETCH)" } else { "" });
        }
        loras.all_used(c.n_layer)?;
        let mtp = mtp_head;
        let adapt_every = std::env::var("STRATA_ADAPT_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
        let adapt_swaps = std::env::var("STRATA_ADAPT_SWAPS").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
        let keep_decode_set = std::env::var_os("STRATA_RESET_COUNTS").is_some();
        let pf_auto = pf.is_some().then_some(PfAuto { min: pf_min, max: pf_max }).filter(|_| auto.is_some() && pf_arena.is_some());
        let _ = &mut ext_draft;
        // Each paged layer's page-table buffer (its attention reads its own; uploads never race across layers).
        let ptables = match &kvrt {
            Some(rt) => (0..rt.pool.layout.n_layers).map(|_| gpu.alloc(rt.pool.layout.n_pages * 4)).collect::<anyhow::Result<Vec<_>>>()?,
            None => Vec::new(),
        };
        let cache = pin_guard.cache.take();
        let pinned_host = std::mem::take(&mut pin_guard.pinned_host);
        drop(pin_guard);
        let mut cache = cache;
        // Last, so that every buffer of the load has its room first: the K/V caches of STRATA_KV_HOST take the same host
        // memory, at their full size.
        if let Some(ca) = cache.as_ref().filter(|ca| !ca.mapped() && !ca.fully_resident()) {
            let (bytes, all) = home_experts(m, &*gpu, (0..ca.layers_len()).filter(|&il| ca.layer(il).is_some()));
            if bytes < all { crate::say!("arena: only {} of {} MB of experts fit in host memory the GPU copies from", bytes >> 20, all >> 20); }
        }
        // Trimming the entire Windows process also discards resident arena
        // pages, including the host experts we are about to read.
        #[cfg(windows)]
        if m.w.g.anon_spans().is_empty() {
            crate::weights::trim_working_set();
        }
        if let Some(c) = &mut cache { let _ = c.pin_evicted(&*gpu); }
        if let Some(stream) = &mut dense_stream {
            let was_pinned = stream.host_pinned;
            stream.pin_slab(&*gpu);
            if stream.host_pinned && !was_pinned {
                ledger.update_host_memory(0, stream.host_slab.len(), 0, 0);
            }
        }
        // A failed load must never drop an mmap still registered for DMA. Only pin after
        // the last fallible allocation, when GpuModel will drain and unregister it.
        let mut kv_mapped_host = kv_usage.host_bytes + kv_usage.paged_host_bytes;
        let mut paged_kv_pinned_bytes = 0;
        if let Some(rt) = &mut kvrt {
            rt.pool.pin(&*gpu);
            if rt.pool.is_pinned() {
                paged_kv_pinned_bytes = kv_usage.paged_host_bytes;
                kv_mapped_host -= paged_kv_pinned_bytes;
                ledger.update_host_memory(0, paged_kv_pinned_bytes, paged_kv_pinned_bytes, 0);
            }
        }
        let short = if dense_stream.is_some() && chunk > 0 { 2 } else { 32 };
        let card = gpu.card_id();
        let model = GpuModel {
            m, kvbits: None, qwen4_direct: None, _expert_reg: expert_reg, worker, _held: held, kv_stage, gpu, layers, output_norm, output_hc, output, ple_ring, qsa,
            ple_prev: [-1, -1], saved_ple_prev: [-1, -1], ple_undo: ([-1, -1], vec![]),
            bufs, x, logits, amax, ids, slots, step_buf, ple_step, rope_buf, rope_offset: 0,
            mrope: false, mrope_buf: gpu_mrope, pf_mrope: None, pf_mrope_buf: None,
            saved, saved_pos: 0, saved_ids: vec![], saved_head: false, history: vec![],
            reply_base: vec![], reply_mark: 0, reply_kept: false,
            checkpoints: vec![], parked: ParkedPool::default(),
            spill_sink: None, image_preservations: Vec::new(), pending_spills: Default::default(),
            deferred_spills: Vec::new(),
            owner: 0, conversation: None, saved_owner: 0,
            live_scope: Scope::default(), live_blocked: false, saved_scope: Scope::default(),
            #[cfg(feature = "cvec")] slot_cvec: false,
            #[cfg(feature = "cvec")] cvec: None,
            cache_ram: 0, ck_max: CK_DEFAULT, ck_step: CK_STEP, ck_next: 0,
            slot_used: vec![0; ns], use_tick: 1,
            cache, adapt_every, adapt_swaps, keep_decode_set,
            hits: 0, misses: 0, tokens: 0, mailbox_writes: Default::default(), mailbox_reads: Default::default(),
            pids, dense_pf, host_exp, hc_defer: Default::default(), hc_pend: Default::default(), hc_cnt,
            cpu_time: Duration::ZERO, handoff_route_scratch: Default::default(), handoff_cpu_y: Default::default(),
            resumed: Default::default(), lora_applied: Default::default(), lora_down, lora_tmp,
            output_lora, output_lora_zero, output_lora_tmp, lora_host,
            lora_host_deltas: lora_host || std::env::var_os("STRATA_LORA_HOST").is_some(),
            drafts: (0, 0), split_time: Default::default(), k, nsnap, short, pf, pf_auto, pf_arena,
            prompt_cache_path: None, bt, mtp, dflash, ext_draft, ext_draft_pend: Vec::new(), drafts_off: None,
            mhc_ones, needs_reload: Default::default(), failing: Default::default(), card,
            #[cfg(test)] fail_after_layer: Default::default(),
            hada, graph_tag: 0, ngram: None, ngrams: (0..ns).map(|_| None).collect(), ngram_cur: 0,
            first: range.start, next: None, rpc: Vec::new(), vram_margin,
            kv_per_row, kv_quota_owned, kv_kind: kv_kind(), prompt_cache_dirty: false,
            adapter_identity: Default::default(),
            ctx, pos: 0, snap_start: 0, snap_nt: 0, last_head: None,
            cur: 0, seqs,
            kv_cap: if grow { vec![kv0; ns] } else { vec![] },
            kv_invalid: if grow { vec![false; ns] } else { vec![] },
            kv_recovering: false,
            #[cfg(test)]
            kv_faults: Default::default(),
            kv0,
            kv_budget: if unified { ctx } else { 0 },
            active: vec![false; ns],
            kv_request: vec![None; ns],
            kv_win: if grow { vec![0; ns] } else { vec![] },
            kv_drop: if grow { vec![0; ns] } else { vec![] },
            kv_window_on: std::env::var_os("STRATA_KV_WINDOW").is_some_and(|v| v != "0"),
            kvrt, ptables, kv_pl,
            rows: vec![], row_keys: HashMap::new(), row_tokens: 0, cpu_frac: 0.5, cpu_unsampled: 0,
            pinned_host, hand: Vec::new(),
            stream: dense_stream, ledger, host_kv_bytes: kv_mapped_host, paged_kv_pinned_bytes,
            kv_replacements: Vec::new(),
            #[cfg(test)]
            kv_resize_fault: None,
        };
        // Confirm the load's queued copies and refresh the CUDA pool's untrimmable residual baseline before any
        // unified-KV growth precheck can credit pool bytes (issue #286).
        model.gpu.sync_freed()?;
        if model.kv_quota_owned { model.kv_log_quota("load"); }
        Ok(model)
    }

    /// Dense streaming configuration, synchronization, memory, and timing telemetry when active.
    pub fn stream_stats(&self) -> Option<DenseStreamStats> {
        self.stream.as_ref().map(|s| s.stats(self.m.cfg.n_layer))
    }

    pub(super) fn graph_allowed(&self) -> bool { !self.lora_host && self.stream.is_none() }

    pub(super) fn can_reclaim_experts(&self) -> bool {
        self.stream.is_none() || !self.m.cfg.is_moe() || self.gpu.moe_stream_partial_cache_supported()
    }

    /// Clear KV and recurrent state (and forget the `prefill_cached` prefix, whose KV this zeroes).
    pub(super) fn reset_inner(&mut self) -> anyhow::Result<()> {
        self.last_head = None;
        crate::detail!("reset: slot {} drops {} saved ids and {} checkpoints", self.cur, self.saved_ids.len(), self.checkpoints.len());
        self.saved_ids.clear();
        self.saved_head = false;
        self.history.clear();
        self.snap_nt = 0;
        self.saved_pos = 0;
        self.live_scope = Scope::default();
        self.live_blocked = false;
        self.saved_scope = Scope::default();
        self.saved_owner = 0;
        self.saved_ple_prev = [-1, -1];
        self.reply_base.clear();
        self.reply_mark = 0;
        self.reply_kept = false;
        self.checkpoints.clear();
        if let Some(h) = self.mtp.as_mut() {
            h.pos = 0; h.pend.clear(); h.nrows = 0; h.adapt_window = 0x0FFF; h.adapt_skip = 0;
            h.short_oob.set(0); h.use_short.set(h.short.is_some());
        }
        if let Some(df) = self.dflash.as_mut() {
            df.pos = 0;
            df.pend_ctx = 0;
            df.short_oob.set(0);
            df.use_short.set(df.short.is_some());
            df.cur_block.set(df.cfg.block_size);
            df.low_streak.set(0);
            df.gate.set(DraftGate::default());
            for dl in &df.layers {
                self.gpu.memset(&dl.kc[self.cur])?;
                self.gpu.memset(&dl.vc[self.cur])?;
            }
        }
        if let Some(ed) = self.ext_draft.as_mut() {
            ed.reset()?;
        }
        self.ext_draft_pend.clear();
        // Only the current slot's drafter: `reset` clears the state of the selected slot (other slots keep theirs).
        if let Some(ng) = self.ngram.as_mut() { ng.reset(); }
        // A slot poisoned by a failed resize is rebuilt at its base capacity before anything uses its caches; the
        // rebuild gets the same single bounded idle-resource recovery pass as a failed resize (issue #204).
        if self.kv_invalid.get(self.cur).copied().unwrap_or(false) { self.kv_recover_baseline(self.cur)?; }
        // A window ends with its sequence: rows are positions again. The forwards recorded under it go.
        if self.windowed(self.cur) {
            (self.kv_win[self.cur], self.kv_drop[self.cur]) = (0, 0);
            self.gpu.graph_clear()?;
        }
        // A slot whose KV grew gives the VRAM back (its new caches are zeroed), except the capacity reserved by an
        // active whole-prompt request: a divergence/draft reset during cache setup must keep it (issue #200).
        let floor = self.kv_request.get(self.cur).and_then(Option::as_ref)
            .map_or(self.kv0, |r| r.needed.max(self.kv0));
        let shrink = self.kv_cap.get(self.cur).is_some_and(|&n| n > floor);
        if shrink { self.kv_resize(self.cur, floor, false)?; }
        for l in self.layers.iter().chain(self.mtp_head().map(|h| &h.layer)) {
            match &l.mixer {
                Mixer::Delta { conv, s, .. } => { self.gpu.memset(&conv[self.cur])?; self.gpu.memset(&s[self.cur])?; }
                // The paged layers' KV is not in contiguous caches (they stay empty); the pool is cleared below.
                Mixer::Attn { kc, vc, .. } if !shrink && !kc.is_empty() && !vc.is_empty() => { self.gpu.memset(&kc[self.cur])?; self.gpu.memset(&vc[self.cur])?; }
                Mixer::Attn { .. } => {}
            }
        }
        // The paged pool forgets every page (a replayed prompt rewrites the cells); its table buffers' contents go
        // stale with them (the next ubatch re-uploads each layer's before its attention reads it).
        if let Some(rt) = self.kvrt.as_mut() { rt.clear(); }
        self.pos = 0;
        self.rope_offset = 0;
        self.ple_prev = [-1, -1];
        for r in &mut self.rpc { r.send(rpc::RESET, &[])?; }
        if let Some(n) = self.next.as_mut() { n.reset()?; }
        Ok(())
    }

    /// Release an idle image-shifted slot before a text admission. The slot's M-RoPE-shifted rows can
    /// never be reused for text, and normal unified admission refuses shifted slots as victims, so
    /// leaving one idle could make a returning text request's plan fail victim eligibility even when
    /// its saved prefix is preserved in L2/L3. Reset it back to the base capacity; the caller has
    /// already verified scheduler idleness. Best-effort: returns `Ok(false)` for a non-shifted slot.
    pub fn reset_idle_image_slot(&mut self, slot: usize) -> anyhow::Result<bool> {
        if self.kv_budget == 0 || slot >= self.seqs.len() || self.slot_rope_offset(slot) == 0 {
            return Ok(false);
        }
        let prev = self.cur;
        if slot != prev { self.use_slot(slot); }
        // Keep the image prefix available for the next image turn after the reset below: its saved state is
        // head-aside shaped and fits the parked pool alongside the text states (kept L2-only, bounded by cache_ram).
        if let Err(e) = self.preserve_image_saved_state() {
            crate::detail!("image state: slot {slot} preservation failed: {e:#}");
        }
        self.kv_clear_request(slot);
        let r = self.reset();
        if slot != prev { self.use_slot(prev); }
        r.map(|()| true)
    }

    /// Whether any linked model part marks slot `s` as poisoned by a failed resize.
    fn slot_invalid_chain(&self, s: usize) -> bool {
        self.kv_invalid.get(s).copied().unwrap_or(false)
            || self.next.as_ref().is_some_and(|n| n.slot_invalid_chain(s))
    }

    /// Repair a unified-KV slot poisoned by a failed resize before anything uses its caches. `kv_need_plan` refuses an
    /// invalid slot (recursing into `next` before checking the current part), and its parked/restore paths reach it
    /// before the divergence branch that calls `reset()`. `reset()` already rebuilds every invalid linked part at its
    /// base capacity through `kv_rebuild_baseline`, clears the flag only on success, and recurses into `next`, so one
    /// call at a common prefill boundary repairs the whole chain. The parked RAM pool is global and untouched, so a
    /// matching candidate can still be restored after the rebuild. A healthy slot is a no-op.
    fn recover_invalid_slot(&mut self, s: usize) -> anyhow::Result<()> {
        if !self.slot_invalid_chain(s) { return Ok(()); }
        let cur = self.cur;
        if s != cur { self.use_slot(s); }
        let rebuilt = self.reset();
        if s != cur { self.use_slot(cur); }
        rebuilt?;
        crate::detail!("unified KV: rebuilt invalid slot {s} at base capacity");
        Ok(())
    }

    pub fn has_dflash(&self) -> bool { self.tail().dflash.is_some() }
    pub fn has_ext_draft(&self) -> bool { self.tail().ext_draft.is_some() }
    /// Whether any pipeline part has an expert cache that is not fully resident in VRAM.
    pub fn has_offloaded_experts(&self) -> bool {
        self.parts().any(|p| p.cache.as_ref().is_some_and(|c| !c.fully_resident()))
    }
    /// Lower the speculative draft count uniformly across every part (never raises past the loaded cap).
    pub fn cap_k(&mut self, max_k: usize) -> usize {
        let eff = self.parts().fold(max_k, |k, p| k.min(p.k));
        let mut p = Some(self);
        while let Some(q) = p {
            q.k = eff;
            p = q.next.as_deref_mut();
        }
        eff
    }

    fn verify_gemm(&self, nt: usize) -> bool {
        // MiniCPM5 decodes one token per slot with GEMV. Its GEMM path is prefill only.
        if self.serial_decode_only() { return false; }
        let min = std::env::var("STRATA_VERIFY_GEMM").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
        min > 0 && nt >= min && self.rows.is_empty()
    }

    pub(super) fn reset_shortlist(&self) {
        let t = self.tail();
        if let Some(h) = &t.mtp {
            h.short_oob.set(0);
            h.use_short.set(h.short.is_some());
        }
        if let Some(df) = &t.dflash {
            df.short_oob.set(0);
            df.use_short.set(df.short.is_some());
            df.cur_block.set(df.cfg.block_size);
            df.low_streak.set(0);
            df.gate.set(DraftGate::default());
        }
    }

    pub(super) fn note_short_tokens(&self, tokens: &[u32]) {
        let track = |short: &Option<Shortlist>, oob_c: &std::cell::Cell<u64>, use_c: &std::cell::Cell<bool>| {
            if !use_c.get() { return; }
            let Some(sl) = short else { return };
            let (win, keep) = update_short_oob(&sl.in_set, oob_c.get(), tokens);
            oob_c.set(win);
            if !keep { use_c.set(false); }
        };
        let t = self.tail();
        if let Some(h) = &t.mtp { track(&h.short, &h.short_oob, &h.use_short); }
        if let Some(d) = &t.dflash { track(&d.short, &d.short_oob, &d.use_short); }
    }

    /// Run an image prompt as a fresh sequence and return its last logits: text tokens through `step`, image tokens
    /// through `step_embed` with their M-RoPE positions. `step` then uses the RoPE offset for text past the image.
    pub fn prefill_image(&mut self, p: &crate::vision::Prompt, embs: &[Vec<Vec<f32>>]) -> anyhow::Result<Vec<f32>> {
        Ok(self.prefill_image_with(p, embs, &[], 0, &mut |_| Ok(()))?.0)
    }

    /// `prefill_image` with `prefill_cached`'s prefix cache and `between` every 64 tokens (the other slots' decode
    /// steps, under `--parallel`; this slot is made current again after it). `hashes` name each image's source
    /// (`Prompt::cache_keys`), so a cached prefix is reused across an image only when it is the same image; the
    /// state after `keep` rows is saved for the next turn. Returns the logits and the rows reused.
    pub fn prefill_image_with(&mut self, p: &crate::vision::Prompt, embs: &[Vec<Vec<f32>>], hashes: &[u64], keep: usize,
        between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>) -> anyhow::Result<(Vec<f32>, usize)> {
        self.prefill_image_cached_with(p, embs, hashes, 0, keep, between)
    }

    /// Like `prefill_image_with`, also saving the first `sys` rows for requests with different images.
    /// The system prefix must be within `keep` and end before the first image, otherwise it is ignored.
    pub fn prefill_image_cached_with(&mut self, p: &crate::vision::Prompt, embs: &[Vec<Vec<f32>>], hashes: &[u64], sys: usize, keep: usize,
        between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>) -> anyhow::Result<(Vec<f32>, usize)> {
        self.check_reload()?;
        ensure!(self.rpc.is_empty(), "images do not work with --rpc");
        let slot = self.cur;
        let r = self.prefill_image_body(p, embs, hashes, sys, keep, between);
        self.kv_clear_request(slot);
        if r.is_err() { let _ = self.pf_end(); }
        r
    }

    fn prefill_image_body(&mut self, p: &crate::vision::Prompt, embs: &[Vec<Vec<f32>>], hashes: &[u64], sys: usize, keep: usize,
        between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>) -> anyhow::Result<(Vec<f32>, usize)> {
        let slot = self.cur;
        // Preserve the stable pre-image saved boundary before any admission resize, reset or draft-head
        // detachment can drop it (issue #234). Idempotent when the serving admission path already captured it.
        if let Err(e) = self.preserve_image_source(slot) {
            crate::detail!("image source: slot {slot} preservation failed: {e:#}");
        }
        // An image-origin saved state (captured with the draft head aside) survives the head-aside reset below by
        // moving to the bounded L2 pool in its head-aside shape; the next image turn unparks it via `cache_begin`.
        if self.tail().mtp.is_some() || self.tail().dflash.is_some() {
            if let Err(e) = self.preserve_image_saved_state() {
                crate::detail!("image state: slot {slot} preservation failed: {e:#}");
            }
        }
        // The whole expanded image prompt is admitted once before any draft/cache reset or forward (issue #200);
        // the serving path may already have retained this reservation.
        if self.kv_budget > 0 {
            let stale = self.kv_request.get(slot).and_then(Option::as_ref).is_some_and(|r| r.prompt != p.ids.len());
            if stale { self.kv_clear_request(slot); }
            if stale || self.kv_request.get(slot).and_then(Option::as_ref).is_none() {
                self.kv_admit_request(slot, p.ids.len())?;
            }
            self.kv_apply_request(slot, false)?;
        }
        self.rows.clear();
        // The draft head has not seen the image rows; image prompts decode without MTP/DFlash. The drafters are set
        // aside until the next text prompt (`drafts_back`).
        let t = self.tail();
        let head = t.mtp.is_some() || t.dflash.is_some();
        if head || t.ext_draft.is_some() {
            // At the start size, the head's KV cache stays the size of the slot's while it is aside (`kv_resize`
            // changes both). The prompt starts over anyway: the saved states go below.
            if head { self.reset()?; }
            let t = self.tail_mut();
            t.drafts_off = Some((t.mtp.take(), t.dflash.take(), t.ext_draft.take()));
        }
        self.tail_mut().ext_draft_pend.clear();
        // The host copies of saved states (parked, stashed) hold the head's buffers too, so they no longer fit.
        if head {
            crate::detail!("forget_saved: an image prompt takes the drafters aside ({} parked, {} saved ids)", self.parked.len(), self.saved_ids.len());
            self.forget_saved();
        }
        // Without a hash per image the prompt is not keyed: no reuse, nothing saved.
        let keep = if hashes.len() == p.images.len() { keep.min(p.ids.len() - 1) } else { 0 };
        crate::detail!("prefill_image: {} ids, {} images, {} hashes, keep {keep}", p.ids.len(), p.images.len(), hashes.len());
        if let Err(e) = self.pf_grow(p.ids.len()) { crate::say!("prefill buffer: {e:#}; the image prompt runs in the buffer it has"); }
        let keys = p.cache_keys(hashes);
        // Stash the state at the end of the system prompt, as `prefill_cached` does for text, so the next image
        // request with the same system prompt (and a different image) resumes there instead of reading it again.
        // `sys` counts the rows before the first image, which are plain text ids, so their cache keys are the ids.
        let sys = if keep > 0 && sys <= keep && p.images.first().map_or(true, |s| s.start >= sys) { sys } else { 0 };
        let reused = self.cache_begin(&keys, keep)?;
        crate::term::reused(reused);
        let mut py = prefill::PromptYield::new(between, slot);
        if sys > reused {
            self.prefill_image_range(p, embs, reused, sys, &mut py)?;
            self.stash(&keys[..sys])?;
        }
        let from = reused.max(sys);
        if keep > from {
            self.prefill_image_range(p, embs, from, keep, &mut py)?;
            self.save_state()?;
            let scope = self.request_scope();
            (self.saved_ids, self.saved_scope, self.saved_owner) = (keys[..keep].to_vec(), scope.clone(), scope.owner);
            self.set_saved_scope_all(&scope);
        }
        let logits = self.prefill_image_range(p, embs, from.max(keep), p.ids.len(), &mut py)?;
        self.rope_offset = p.next_position - self.pos as i32;
        let scope = self.request_scope();
        self.set_live_scope_all(&scope);
        let resting = self.pf_end().unwrap_or_else(|e| { crate::say!("prefill buffer: {e:#}; the reply runs with the buffer it has"); false });
        if resting { if let Err(e) = self.adapt_experts() { crate::say!("prefill buffer: {e:#}; the experts stay where they are"); } }
        Ok((logits, reused))
    }

    /// Take back the drafters an image prompt set aside. A text state saved with the head present (unshifted,
    /// stable and fitting) survives: the head is restored and synchronized to the slot and only the live tail
    /// beyond the saved boundary is rewound, so the next prefill rebuilds the head rows consistently. States
    /// saved without the head go (`cache_begin` resets the drafters with the rest), after any image-origin state
    /// is preserved in the bounded L2 pool for a later image turn. An external draft model syncs itself
    /// (`ext_draft_sync_prompt`).
    pub(super) fn drafts_back(&mut self) -> anyhow::Result<()> {
        let Some((mtp, dflash, ext)) = self.tail_mut().drafts_off.take() else { return Ok(()) };
        let head = mtp.is_some() || dflash.is_some();
        let slot = self.cur;
        if head {
            let tail = self.tail();
            // Only the MTP head has per-slot scalar state synchronized by `use_slot`; DFlash keeps its own reset path.
            let text_state = tail.saved_head && mtp.is_some() && dflash.is_none()
                && !self.slot_shifted(slot) && !self.windowed(slot)
                && !self.saved_ids.is_empty() && self.saved_pos == self.saved_ids.len()
                && self.saved_ids.len() <= self.kv_rows();
            if text_state {
                crate::detail!("drafts_back: keeping text state saved with the head ({} tokens, {} parked)",
                    self.saved_ids.len(), self.parked.len());
                let t = self.tail_mut();
                (t.mtp, t.dflash, t.ext_draft) = (mtp, dflash, ext);
                if let Some(h) = t.mtp.as_mut() { h.use_slot(slot); }
                // A live tail decoded while the head was aside has no matching head rows: rewind to the saved
                // boundary so the next prefill fills them from the main rows.
                let saved_pos = self.saved_pos;
                let mut p = Some(&mut *self);
                while let Some(q) = p {
                    if q.pos > saved_pos { q.pos = saved_pos; q.history.truncate(saved_pos); }
                    q.snap_start = 0;
                    q.snap_nt = 0;
                    p = q.next.as_deref_mut();
                }
                return Ok(());
            }
            if let Err(e) = self.preserve_image_saved_state() {
                crate::detail!("image state: slot {slot} preservation failed: {e:#}");
            }
            // Back to the start size first, which the head's KV cache kept.
            crate::detail!("forget_saved: taking the drafters back after an image prompt ({} parked, {} saved ids)", self.parked.len(), self.saved_ids.len());
            let t = self.tail_mut();
            (t.mtp, t.dflash, t.ext_draft) = (mtp, dflash, ext);
            if let Some(h) = t.mtp.as_mut() { h.use_slot(slot); }
            self.reset()?;
            self.forget_saved();
            return Ok(());
        }
        let t = self.tail_mut();
        (t.mtp, t.dflash, t.ext_draft) = (mtp, dflash, ext);
        if let Some(h) = t.mtp.as_mut() { h.use_slot(slot); }
        Ok(())
    }

    /// Drop the saved state and the checkpoints whose buffers an image prompt is about to change, so nothing is taken
    /// back that no longer fits (`unstash` copies by position). The parked states stay: an image prompt takes the
    /// draft head aside, which changes its own buffers, but a parked state belongs to whichever conversation parked
    /// it, and `parked_fits` skips one whose buffers do not match rather than letting `unpark` fail the request.
    fn forget_saved(&mut self) {
        self.saved_ids.clear();
        self.saved_head = false;
        let mut p = Some(&mut *self);
        while let Some(q) = p { q.saved_ids.clear(); q.saved_head = false; q.checkpoints.clear(); p = q.next.as_deref_mut(); }
    }

    /// Whether `parts` fits this model's buffers for a state of `n` tokens. `unpark` enforces this before it copies
    /// anything; the selection asks it first, so a state that does not fit is skipped and left parked for a prompt
    /// whose shape does fit, instead of being chosen and failing the whole request.
    fn parts_fit(&self, parts: &[PartCopy], n: usize) -> bool {
        if parts.len() != self.parts().count() { return false }
        let mut q = self.parts();
        parts.iter().all(|c| {
            let Some(m) = q.next() else { return false };
            if c.rows != n { return false }
            let (slot, kv) = (m.slot_lens(), m.kv_bufs());
            slot.len() == c.slot.len() && slot.iter().zip(&c.slot).all(|(&b, d)| b == d.len())
                && kv.len() == c.kv.len() && kv.iter().zip(&c.kv).all(|((b, r), d)| d.len() == b.len() / r * n)
        })
    }

    /// `parts_fit` for a parked state.
    fn parked_fits(&self, p: &Parked) -> bool { self.parts_fit(&p.parts, p.ids.len()) }

    /// Rows `from..to` of an image prompt, from position `from`; returns the last row's logits. `py` is the
    /// prompt-scoped yield shared across text/image phases and spans, restoring this slot after every hook.
    fn prefill_image_range(&mut self, p: &crate::vision::Prompt, embs: &[Vec<Vec<f32>>], from: usize, to: usize,
        py: &mut prefill::PromptYield<'a, '_>) -> anyhow::Result<Vec<f32>> {
        let mut logits = Vec::new();
        // Text runs go through the batched prefill: their positions follow one another, shifted by `rope_offset`.
        // Image rows go in batched forwards of up to a chunk (`prefill_image_rows`).
        let text = |s: &mut Self, a: usize, b: usize, logits: &mut Vec<f32>, py: &mut prefill::PromptYield<'a, '_>| -> anyhow::Result<()> {
            if a >= b { return Ok(()) }
            s.rope_offset = p.positions[a][0] - s.pos as i32;
            *logits = py.prefill(s, &p.ids[a..b])?;
            Ok(())
        };
        let mut i = from;
        for (span, e) in p.images.iter().zip(embs) {
            let end = span.start + span.n_tokens();
            if end <= i { continue; }
            if span.start >= to { break; }
            ensure!(e.len() == span.n_tokens(), "image at {} has {} embeddings, expected {}", span.start, e.len(), span.n_tokens());
            text(self, i, span.start.min(to), &mut logits, py)?;
            // Yield before this span's first row when prior work exists, then after each batched run or after 64 rows
            // one per forward; the row count carries across spans of the same prompt.
            let mut k = i.max(span.start) - span.start;
            let stop = end.min(to) - span.start;
            if k < stop { py.boundary(self)?; }
            while k < stop {
                crate::serve::check_prefill()?;
                py.image_row_yield(self)?;
                let j = span.start + k;
                let n = self.prefill_image_rows(&e[k..stop], &p.positions[j..span.start + stop], &p.ids[j..span.start + stop])?;
                if n > 0 { py.image_work_done(true, n); k += n; continue; }
                logits = self.step_embed(&e[k], p.positions[j], p.ids[j])?;
                py.image_work_done(false, 1);
                k += 1;
            }
            i = end.min(to);
        }
        text(self, i, to, &mut logits, py)?;
        Ok(logits)
    }

    /// Append a projected audio row at the current text position.
    pub fn step_audio(&mut self, row: &[f32], pad: u32) -> anyhow::Result<Vec<f32>> {
        self.ensure_expert_caches_available()?;
        self.check_stream_ready()?;
        ensure!(row.len() == self.m.cfg.n_embd && (pad as usize) < self.m.cfg.n_vocab, "invalid audio embedding");
        let p = self.pos as i32 + self.rope_offset;
        self.stream_operation(|model| model.step_embed(row, [p; 4], pad))
    }

    /// `step` for an image token: `x` is its embedding (a projector row), `pos` its M-RoPE positions [t, y, x, z],
    /// `id` the placeholder token, whose PLE input the model takes as `Model::step_embed` does.
    fn step_embed(&mut self, x: &[f32], pos: [i32; 4], id: u32) -> anyhow::Result<Vec<f32>> {
        self.check_reload()?;
        if self.pos >= self.ctx { bail!("context full ({} tokens; raise --ctx)", self.ctx); }
        self.kv_need(self.cur, self.pos + 1)?;
        ensure!(!self.windowed(self.cur), "an image token into a sliding K/V window");
        let seq = self.begin_seq();
        self.gpu.put(&x.repeat(self.m.cfg.hc_n.max(1)), &self.x, 0)?;
        if self.ple_ring.is_some() {
            self.ple_undo = (self.ple_prev, vec![id]);
            let pe = self.m.ple_embed(&mut self.ple_prev, id);
            self.gpu.put(&pe, &self.bufs["emb"], 0)?;
        }
        self.gpu.put(&[self.pos as i32, seq as i32], &self.step_buf, 0)?;
        self.gpu.put(&pos.map(|p| [p, seq as i32]).concat(), &self.mrope_buf, 0)?;
        self.mrope = true;
        let r = self.pass(1);
        self.mrope = false;
        r?;
        let t = self.tail();
        #[cfg(test)]
        self.inject_stream_fault(StreamFault::ReadLogits)?;
        let mut logits = t.gpu.get::<f32>(&t.logits, 0, self.m.cfg.n_vocab)?;
        if t.finish(1, gq_min(self.pos, 1), None)? { logits = t.gpu.get::<f32>(&t.logits, 0, self.m.cfg.n_vocab)?; }
        self.after_forward(1)?;
        self.history_push_all(&[id]);
        Ok(logits)
    }

    /// Slots (`load_slots`).
    pub fn slots(&self) -> usize { self.seqs.len() }

    /// Make slot `s` current: `prefill`, `prefill_cached`, `step`, `reset` and the rest then use its state.
    pub fn use_slot(&mut self, s: usize) {
        if let Some(n) = self.next.as_mut() { n.use_slot(s); }
        // The current slot's n-gram drafter is swapped along with its history; `self.ngram` always holds the
        // current slot's drafter.
        ngram_swap(&mut self.ngram, &mut self.ngrams, &mut self.ngram_cur, s);
        // The draft head's scalar state (`pos`/`pend`/`saved_x`/...) follows its slot too; its KV is already per slot.
        if let Some(h) = self.mtp.as_mut() { h.use_slot(s); }
        if s == self.cur { return; }
        let mut q = std::mem::take(&mut self.seqs[s]);
        std::mem::swap(&mut self.pos, &mut q.pos);
        std::mem::swap(&mut self.rope_offset, &mut q.rope);
        std::mem::swap(&mut self.saved, &mut q.saved);
        std::mem::swap(&mut self.saved_pos, &mut q.saved_pos);
        std::mem::swap(&mut self.saved_ids, &mut q.saved_ids);
        std::mem::swap(&mut self.saved_head, &mut q.saved_head);
        std::mem::swap(&mut self.saved_owner, &mut q.saved_owner);
        std::mem::swap(&mut self.history, &mut q.history);
        std::mem::swap(&mut self.live_scope, &mut q.live_scope);
        std::mem::swap(&mut self.live_blocked, &mut q.live_blocked);
        std::mem::swap(&mut self.saved_scope, &mut q.saved_scope);
        std::mem::swap(&mut self.checkpoints, &mut q.checkpoints);
        std::mem::swap(&mut self.snap_start, &mut q.snap_start);
        std::mem::swap(&mut self.snap_nt, &mut q.snap_nt);
        #[cfg(feature = "cvec")]
        std::mem::swap(&mut self.slot_cvec, &mut q.cvec_on);
        std::mem::swap(&mut self.reply_kept, &mut q.reply_kept);
        std::mem::swap(&mut self.ple_prev, &mut q.ple_prev);
        std::mem::swap(&mut self.saved_ple_prev, &mut q.saved_ple_prev);
        std::mem::swap(&mut self.ple_undo, &mut q.ple_undo);
        self.seqs[self.cur] = q;
        self.cur = s;
        self.use_tick += 1;
        self.slot_used[s] = self.use_tick;
        #[cfg(feature = "cvec")]
        if let Some(cv) = self.cvec.as_mut()
            && let Err(e) = cv.set_enabled(&*self.gpu, self.slot_cvec)
        {
            crate::say!("warning: failed to update control vector state for slot {s}: {e:#}");
        }
    }

    /// Whether slot `s` holds an image prompt (its RoPE positions are offset from its KV rows) or a sliding K/V window
    /// (its rows are offset from its positions): `step_rows` and `step_batch` do not take it.
    pub fn slot_shifted(&self, s: usize) -> bool {
        (if s == self.cur { self.rope_offset != 0 } else { self.seqs[s].rope != 0 }) || self.windowed(s)
    }

    /// Current position, including any prefix reused for this prompt.
    pub fn slot_position(&self, s: usize) -> usize {
        if s == self.cur { self.pos } else { self.seqs[s].pos }
    }

    /// Whether the live sequence can be cut back to a shorter prefix: no recurrent layers and no auxiliary ring or
    /// draft state that exists only at the end of the sequence (all parts must qualify).
    fn live_rewind_safe(&self) -> bool {
        let mut p = Some(self);
        while let Some(q) = p {
            if q.has_delta() || q.ple_ring.is_some() || q.qsa.is_some() || q.dflash.is_some() || q.ext_draft.is_some() {
                return false;
            }
            p = q.next.as_deref();
        }
        true
    }

    /// Longest prefix of slot `s`'s live sequence that `tokens[..keep]` continues. When the live sequence is longer
    /// and the model can rewind, the caller may cut it back to this length before prefilling the rest; otherwise only
    /// a full live prefix is reusable. `0` when nothing can be reused (empty slot, image prompt, or a divergence the
    /// model cannot rewind from).
    pub fn slot_live_match(&self, s: usize, tokens: &[u32], keep: usize) -> usize {
        if self.slot_live_blocked(s) { return 0; }
        let live = self.slot_tokens(s);
        if live.is_empty() || self.slot_shifted(s) || self.slot_pos(s) != live.len() { return 0; }
        let target = live.len().min(keep);
        let common = (0..target).take_while(|&i| tokens[i] == live[i]).count();
        if common == live.len() || self.live_rewind_safe() { return common; }
        // Recurrent/ring models: only the last verify's DeltaNet snapshots can drop tokens, and only inside that
        // batch (`rollback` keeps 1..=nsnap tokens from `snap_start`). The snapshots are per slot now.
        let (snap_start, snap_nt) = if s == self.cur { (self.snap_start, self.snap_nt) }
            else { (self.seqs[s].snap_start, self.seqs[s].snap_nt) };
        if snap_nt == 0 { return 0; }
        match common.checked_sub(snap_start) {
            Some(keep) if (1..=self.nsnap).contains(&keep) && keep <= snap_nt => common,
            _ => 0,
        }
    }

    /// How far slot `s` lets a request of `owner` with the control vector `cvec` start into `tokens[..keep]`: its
    /// saved state when `tokens` extend it (as `slot_saved` lets a caller tell) and it was taken under the same
    /// control vector setting, and with context checkpoints on (`ck_max`) the longest of its checkpoints that
    /// `tokens` continue, taken under that setting too. A checkpoint needs this very slot, its K/V rows are in it,
    /// so a request that keeps an earlier part of a conversation goes to that conversation's slot.
    pub fn slot_match(&self, s: usize, tokens: &[u32], keep: usize, owner: u64, cvec: bool) -> usize {
        let (sv, _) = self.slot_saved(s);
        let saved_owner = if s == self.cur { self.saved_owner } else { self.seqs[s].saved_owner };
        let saved = if saved_owner == owner && self.slot_saved_cvec(s) == cvec && tokens[..keep].starts_with(sv) { sv.len() } else { 0 };
        if self.ck_max == 0 { return saved; }
        let checkpoints = if s == self.cur { &self.checkpoints } else { &self.seqs[s].checkpoints };
        checkpoints.iter()
            .filter(|c| !c.sys && c.scope.owner == owner && c.scope.cvec == cvec && tokens[..keep].starts_with(&c.ids))
            .map(Checkpoint::n).max().unwrap_or(0).max(saved)
    }

    /// Scope-exact context-checkpoint match for slot `s` (owner, conversation and cvec).
    pub fn slot_checkpoint_match(&self, s: usize, tokens: &[u32], keep: usize, scope: &Scope) -> usize {
        if self.ck_max == 0 { return 0; }
        let checkpoints = if s == self.cur { &self.checkpoints } else { &self.seqs[s].checkpoints };
        checkpoints.iter()
            .filter(|c| !c.sys && c.scope == *scope && tokens[..keep].starts_with(&c.ids))
            .map(Checkpoint::n).max().unwrap_or(0)
    }

    /// Cut the current sequence back to `n` tokens. KV rows past `n` are overwritten by the next prefill; the draft
    /// head is moved behind the new end. Only for `live_rewind_safe` models (the caller checks).
    fn rewind_live(&mut self, n: usize) {
        let mut p = Some(&mut *self);
        while let Some(q) = p {
            q.pos = n;
            q.history.truncate(n);
            if let Some(h) = q.mtp.as_mut() {
                h.pos = n.saturating_sub(1);
                h.pend.clear();
                h.nrows = 0;
            }
            p = q.next.as_deref_mut();
        }
    }

    /// Move every part's draft head behind a sequence that was cut back to `n` tokens (a rollback path that does not
    /// go through `rewind_live`).
    fn reset_draft_head(&mut self, n: usize) {
        let mut p = Some(&mut *self);
        while let Some(q) = p {
            if let Some(h) = q.mtp.as_mut() {
                h.pos = n.saturating_sub(1);
                h.pend.clear();
                h.nrows = 0;
            }
            p = q.next.as_deref_mut();
        }
    }

    /// The tokens behind slot `s`'s saved state and their owner (see `prefill_cached`).
    pub fn slot_saved(&self, s: usize) -> (&[u32], u64) {
        if s == self.cur { (&self.saved_ids, self.saved_scope.owner) } else { (&self.seqs[s].saved_ids, self.seqs[s].saved_scope.owner) }
    }

    /// Current saved-state position of slot `s` (equal to the saved token length for a stable snapshot).
    fn slot_saved_pos(&self, s: usize) -> usize {
        if s == self.cur { self.saved_pos } else { self.seqs[s].saved_pos }
    }

    /// The recorded scope of slot `s`'s saved prefix.
    pub fn slot_saved_scope(&self, s: usize) -> &Scope {
        if s == self.cur { &self.saved_scope } else { &self.seqs[s].saved_scope }
    }

    /// The recorded scope of slot `s`'s installed live history.
    pub fn slot_live_scope(&self, s: usize) -> &Scope {
        if s == self.cur { &self.live_scope } else { &self.seqs[s].live_scope }
    }

    /// Whether slot `s`'s live prefix may not be reused (expert-cache placement changed since it was computed).
    pub fn slot_live_blocked(&self, s: usize) -> bool {
        if s == self.cur { self.live_blocked } else { self.seqs.get(s).is_some_and(|q| q.live_blocked) }
    }

    /// The conversation id of slot `s`'s saved state (the state a checkpoint would write).
    pub fn slot_conversation(&self, s: usize) -> Option<&str> {
        if s == self.cur { self.saved_scope.conversation.as_deref() } else { self.seqs[s].saved_scope.conversation.as_deref() }
    }

    /// The full token history of slot `s` (prompt and generated tokens), one per KV row in use.
    pub fn slot_tokens(&self, s: usize) -> &[u32] {
        if s == self.cur { &self.history } else { &self.seqs[s].history }
    }

    /// Owner of slot `s`'s saved conversation (the API key id that produced it), not the current request's owner.
    pub fn slot_owner(&self, s: usize) -> u64 {
        if s == self.cur { self.saved_scope.owner } else { self.seqs[s].saved_scope.owner }
    }

    /// The current request's owner, conversation id and control-vector setting.
    fn request_scope(&self) -> Scope {
        Scope { owner: self.owner, conversation: self.conversation.clone(), cvec: self.cvec_enabled() }
    }

    /// MiniCPM5's attention path currently steps each slot separately instead of batching rows.
    pub fn serial_decode_only(&self) -> bool { self.m.cfg.arch == "minicpm5_moe" }

    pub fn has_cvec(&self) -> bool {
        #[cfg(feature = "cvec")]
        { self.cvec.is_some() }
        #[cfg(not(feature = "cvec"))]
        { false }
    }

    pub fn slot_saved_cvec(&self, s: usize) -> bool {
        if s == self.cur { self.saved_scope.cvec } else { self.seqs[s].saved_scope.cvec }
    }

    pub fn cvec_enabled(&self) -> bool {
        #[cfg(feature = "cvec")]
        { self.cvec.is_some() && self.slot_cvec }
        #[cfg(not(feature = "cvec"))]
        { false }
    }

    pub fn slot_cvec_state(&self, s: usize) -> bool {
        #[cfg(feature = "cvec")]
        { if s == self.cur { self.slot_cvec } else { self.seqs[s].cvec_on } }
        #[cfg(not(feature = "cvec"))]
        { let _ = s; false }
    }

    #[cfg(feature = "cvec")]
    pub fn set_slot_cvec(&mut self, s: usize, on: bool) -> anyhow::Result<()> {
        self.check_reload()?;
        let mut p = Some(self);
        while let Some(q) = p {
            if s == q.cur {
                q.slot_cvec = on;
                if let Some(cv) = q.cvec.as_mut() {
                    cv.set_enabled(&*q.gpu, on)?;
                }
            } else {
                q.seqs[s].cvec_on = on;
            }
            p = q.next.as_deref_mut();
        }
        Ok(())
    }

    #[cfg(feature = "cvec")]
    pub fn set_cvec(&mut self, host: &crate::cvec::CvecHost) -> anyhow::Result<()> {
        self.check_reload()?;
        for r in &mut self.rpc {
            r.set_cvec(host)?;
        }
        let mut p = Some(self);
        while let Some(q) = p {
            let rows_cap = q.bt.as_ref().map_or(step_rows_max(), |b| b.rows.max(step_rows_max()));
            q.cvec = Some(crate::cvec::GpuCvec::upload_with_rows(&*q.gpu, host, rows_cap)?);
            q.slot_cvec = host.default_on;
            for seq in &mut q.seqs { seq.cvec_on = host.default_on; }
            q.gpu.graph_clear()?;
            p = q.next.as_deref_mut();
        }
        Ok(())
    }

    #[cfg(feature = "cvec")]
    pub fn set_cvec_enabled(&mut self, on: bool) -> anyhow::Result<()> {
        self.check_reload()?;
        if self.slot_cvec != on {
            for r in &mut self.rpc {
                r.set_cvec_enabled(on)?;
            }
        }
        let mut p = Some(self);
        while let Some(q) = p {
            q.slot_cvec = on;
            if let Some(cv) = q.cvec.as_mut() {
                cv.set_enabled(&*q.gpu, on)?;
            }
            p = q.next.as_deref_mut();
        }
        Ok(())
    }

    #[cfg(feature = "cvec")]
    pub fn cvec_info(&self) -> Option<serde_json::Value> {
        let cv = self.cvec.as_ref()?;
        Some(serde_json::json!({
            "loaded": true,
            "enabled": cv.enabled,
            "mode": if cv.mode == 0 { "project" } else { "add" },
            "layers": [cv.first, cv.last],
            "steered": cv.steered.iter().filter(|&&b| b).count(),
            "summary": cv.summary,
        }))
    }

    /// Record `scope` as the scope of the installed live history in every part of a split model.
    fn set_live_scope_all(&mut self, scope: &Scope) {
        let mut p = Some(&mut *self);
        while let Some(q) = p {
            q.live_scope = scope.clone();
            q.live_blocked = false;
            p = q.next.as_deref_mut();
        }
    }

    /// Record `scope` as the scope of the saved prefix in every part of a split model.
    fn set_saved_scope_all(&mut self, scope: &Scope) {
        let mut p = Some(&mut *self);
        while let Some(q) = p {
            q.saved_scope = scope.clone();
            q.saved_owner = scope.owner;
            p = q.next.as_deref_mut();
        }
    }

    /// Current KV position of slot `s`.
    pub fn slot_pos(&self, s: usize) -> usize {
        if s == self.cur { self.pos } else { self.seqs[s].pos }
    }

    /// The slot whose buffers are currently selected.
    pub fn current_slot(&self) -> usize { self.cur }

    /// Install (`Some`) or remove (`None`) slot `slot`'s n-gram drafter without changing the current slot.
    pub fn set_slot_ngram(&mut self, slot: usize, drafter: Option<crate::ngram::NgramDrafter>) {
        ngram_set(&mut self.ngram, &mut self.ngrams, self.ngram_cur, slot, drafter);
    }

    /// Mutably borrow slot `slot`'s n-gram drafter without changing the current slot.
    pub fn slot_ngram(&mut self, slot: usize) -> Option<&mut crate::ngram::NgramDrafter> {
        ngram_at(&mut self.ngram, &mut self.ngrams, self.ngram_cur, slot)
    }

    /// Whether slot `slot` currently has an n-gram drafter.
    pub fn slot_ngram_any(&self, slot: usize) -> bool {
        ngram_present(&self.ngram, &self.ngrams, self.ngram_cur, slot)
    }

    fn slot_ids_mut(&mut self, s: usize) -> &mut Vec<u32> {
        if s == self.cur { &mut self.history } else { &mut self.seqs[s].history }
    }

    /// Append fed tokens to every part's current-slot history (decode/verify updates both halves of a split).
    fn history_push_all(&mut self, tokens: &[u32]) {
        let mut p = Some(&mut *self);
        while let Some(q) = p {
            q.history.extend_from_slice(tokens);
            p = q.next.as_deref_mut();
        }
    }

    /// Whether an MTP draft head is loaded (in any part: a layer split keeps it on the tail). The batched
    /// `step_rows`/`step_batch` paths do not support it, so the scheduler must use the serial `step`/`spec_step` path
    /// when this is true.
    pub fn mtp_active(&self) -> bool { self.parts().any(|p| p.mtp.is_some()) }

    /// The most rows `step_batch` takes (0: this model has no batched decode).
    /// Most tokens of one `verify` forward on this backend (4 on HIP, `TMAX` on CUDA and Vulkan).
    pub fn tmax(&self) -> usize { self.gpu.verify_rows() }

    pub fn batch_cap(&self) -> usize { if self.parts().all(|p| p.bt.is_some()) { self.bt.as_ref().map_or(0, |b| b.cap) } else { 0 } }

    pub fn is_moe(&self) -> bool { self.m.cfg.is_moe() }

    /// Whether this part's full-attention KV lives in the paged pool (`--kv-stream` on a qualifying model); the
    /// contiguous `kc`/`vc` stay empty when so.
    pub fn paged_kv(&self) -> bool { self.parts().any(|p| p.kvrt.is_some()) }

    /// Whether this part's MTP draft head (the `nextn` block at layer n_layer) rides the paged pool too: its KV
    /// shares the pool's slots, the ring banks and the LRU instead of its own contiguous full-context cache.
    pub fn mtp_paged(&self) -> bool { self.parts().any(|p| p.kvrt.is_some() && p.kv_pl.get(self.m.cfg.n_layer).is_some()) }

    /// Debug: the QSA mask buffer's first `n` words (comparing selection between two runs).
    #[doc(hidden)]
    pub fn qsa_mask_dbg(&self, n: usize) -> Vec<u32> {
        let b = self.qsa.as_ref().expect("no QSA");
        self.gpu.get::<u32>(&b.mask, 0, n).unwrap()
    }




    /// Context size in tokens (per slot; the total budget with `--kv-unified`).
    pub fn ctx(&self) -> usize { self.ctx }

    /// Positions each slot's KV currently holds (empty when every slot holds `ctx`).
    pub fn kv_caps(&self) -> &[usize] { &self.kv_cap }

    /// Test/diagnostic accessor: which slots a live request holds (the set `kv_need` must never reclaim).
    pub fn kv_active(&self) -> &[bool] { &self.active }

    /// Test/diagnostic accessor: the rows each slot-capacity KV buffer actually holds for slot `s`, as
    /// `(is_mtp, k_rows, v_rows)`, main attention layers first and the nextn MTP head last. Rows are derived from the
    /// buffer bytes and the allocation a cache of `kv_caps()[s]` rows should have, so a stale head shows fewer rows
    /// than the slot advertises. Empty when the slot's KV does not grow on demand. Read-only.
    pub fn kv_slot_rows(&self, s: usize) -> Vec<(bool, usize, usize)> {
        let Some(&cap) = self.kv_cap.get(s).filter(|&&n| n > 0) else { return Vec::new() };
        let kv = self.m.cfg.n_head_kv * self.m.cfg.head_dim;
        if kv == 0 { return Vec::new(); }
        let hd = self.m.cfg.head_dim;
        let (ek, ev) = (self.gpu.kv_words(cap * kv, hd) * 2, self.gpu.kv_words_v(cap * kv, hd) * 2);
        let rows = |b: &Buf, expected: usize| if expected == 0 { 0 } else { b.len() * cap / expected };
        let mut out = Vec::new();
        for l in &self.layers {
            if let Mixer::Attn { kc, vc, .. } = &l.mixer {
                out.push((false, rows(&kc[s], ek), rows(&vc[s], ev)));
            }
        }
        if let Some(h) = self.mtp_head().filter(|h| h.eagle.is_none()) {
            if let Mixer::Attn { kc, vc, .. } = &h.layer.mixer {
                out.push((true, rows(&kc[s], ek), rows(&vc[s], ev)));
            }
        }
        out
    }

    /// Whether slot `s`'s published capacity is backed by every installed K/V buffer of that capacity. The row
    /// counts come from [`Self::kv_slot_rows`], which derives them from the buffer bytes through the backend's own
    /// KV sizing, so a stale capacity cannot hide behind the number it publishes. A slot with no slot-capacity KV
    /// (or no capacity yet) has nothing to check and reports coherent.
    fn kv_cap_matches_buffers(&self, s: usize) -> bool {
        let Some(&cap) = self.kv_cap.get(s).filter(|&&n| n > 0) else { return true; };
        let rows = self.kv_slot_rows(s);
        rows.iter().all(|&(_, k, v)| k == cap && v == cap)
    }

    /// Test/diagnostic accessor: the DeltaNet snapshot depth of this model part (`0` when snapshots are off).
    /// Read-only; the depth is `min(k, SNAP_MAX, verify_rows - 1)` (or `SNAP_MAX` with `STRATA_SPEC_SNAP`).
    pub fn snapshot_depth(&self) -> usize { self.nsnap }

    /// Test/diagnostic accessor: the bytes of slot `s`'s per-slot DeltaNet snapshot buffers (`sc`, `ss`, `y`, `b`, `g`),
    /// one entry per DeltaNet layer in layer order. No allocation, no state change; empty when there are no snapshots.
    /// Patterned on `kv_slot_rows`: the exact `Buf::len()` sums, not an estimate.
    pub fn slot_snapshot_bytes(&self, s: usize) -> Vec<usize> {
        let mut out = Vec::new();
        for l in &self.layers {
            if let Mixer::Delta { snap: Some(v), .. } = &l.mixer {
                if let Some(b) = v.get(s) {
                    out.push(b.sc.len() + b.ss.len() + b.y.len() + b.b.len() + b.g.len());
                }
            }
        }
        out
    }

    /// Whether the slots share one `--ctx` budget (`--kv-unified`).
    pub fn kv_unified(&self) -> bool { self.kv_budget > 0 }

    /// Effective `--vram-margin` floor installed on this device (full margin when configured and smaller than the card).
    fn effective_vram_margin(&self) -> usize {
        let Ok((_, total)) = self.gpu.mem_info() else { return 0 };
        if crate::backend::margin_floor() && self.vram_margin < total { self.vram_margin } else { 0 }
    }

    /// Structured unified-KV quota diagnostics for the existing VRAM response (issue #202).
    pub fn kv_quota_diagnostics(&self) -> Option<serde_json::Value> {
        let s = self.gpu.kv_quota_stats()?;
        if s.quota == 0 { return None; }
        let free = self.gpu.mem_info().map(|(f, _)| f).unwrap_or(0);
        let margin = self.effective_vram_margin();
        let expert = self.cache.as_ref().map_or(0, |c| c.slot_bytes_total());
        let scratch = self.pf.as_ref().map_or(0, |p| p.bytes());
        if let Some(q) = self.gpu.kv_quota() { q.set_known_pools(expert, scratch); }
        Some(serde_json::json!({
            "quota_bytes": s.quota, "quota_mib": s.quota >> 20,
            "live_bytes": s.live, "live_mib": s.live >> 20,
            "reserved_bytes": s.reserved, "reserved_mib": s.reserved >> 20,
            "protected_bytes": s.protected, "protected_mib": s.protected >> 20,
            "inflight_bytes": s.inflight, "inflight_mib": s.inflight >> 20,
            "free_bytes": free, "free_mib": free >> 20,
            "margin_bytes": margin, "margin_mib": margin >> 20,
            "expert_bytes": expert, "expert_mib": expert >> 20,
            "prefill_scratch_bytes": scratch, "prefill_scratch_mib": scratch >> 20,
        }))
    }

    /// Structured quota log line: quota/live/reserved/protected, effective margin, free memory and known expert and
    /// prefill-scratch bytes.
    fn kv_log_quota(&self, tag: &str) {
        let Some(s) = self.gpu.kv_quota_stats() else { return };
        if s.quota == 0 { return; }
        let free = self.gpu.mem_info().map(|(f, _)| f).unwrap_or(0);
        let margin = self.effective_vram_margin();
        let expert = self.cache.as_ref().map_or(0, |c| c.slot_bytes_total());
        let scratch = self.pf.as_ref().map_or(0, |p| p.bytes());
        if let Some(q) = self.gpu.kv_quota() { q.set_known_pools(expert, scratch); }
        crate::say!("unified KV quota ({tag}): quota={}B live={}B reserved={}B protected={}B margin={}B free={}B experts={}B scratch={}B",
            s.quota, s.live, s.reserved, s.protected, margin, free, expert, scratch);
    }

    fn slot_pos_mut(&mut self, s: usize) -> &mut usize { if s == self.cur { &mut self.pos } else { &mut self.seqs[s].pos } }

    /// `kv_need` for slot `s`'s next token.
    pub fn kv_step(&mut self, s: usize) -> anyhow::Result<()> { self.check_reload()?; let p = *self.slot_pos_mut(s); self.kv_need(s, p + 1) }

    /// Make slot `s`'s attention KV hold `upto` positions, when the slots' KV grows on demand: it doubles, to at least
    /// `upto` and at most `ctx`, keeping its rows. Past `ctx` it leaves the "context full" error to the caller.
    /// Under a window (`kv_reserve`) the rows are positions past its drop.
    fn kv_need(&mut self, s: usize, upto: usize) -> anyhow::Result<()> { self.kv_need_plan(s, upto, None) }

    /// `kv_need` with an already computed unified plan (the restore path checks its victims before mutating and then
    /// applies exactly that plan).
    fn kv_need_plan(&mut self, s: usize, upto: usize, plan: Option<&KvPlan>) -> anyhow::Result<()> {
        self.kv_need_plan_mode(s, upto, plan, true)
    }

    /// Manual explicit restore (`?action=restore&force=1`) keeps its documented best-effort eviction contract: the
    /// planner already excludes active/protected slots, victims are parked best-effort rather than required in L2,
    /// and a victim shrink failure keeps the old immediate error (the slot is rebuilt by the next reset). This path
    /// is deliberately outside the automatic S5b save-first rule (manual restore semantics unchanged).
    fn kv_need_plan_manual_restore(&mut self, s: usize, upto: usize, plan: Option<&KvPlan>) -> anyhow::Result<()> {
        self.kv_need_plan_mode(s, upto, plan, false)
    }

    fn kv_need_plan_mode(&mut self, s: usize, upto: usize, plan: Option<&KvPlan>, require_saved: bool)
        -> anyhow::Result<()>
    {
        if let Some(n) = self.next.as_mut() { n.kv_need(s, upto)?; }
        if self.kv_invalid.get(s).copied().unwrap_or(false) {
            anyhow::bail!("slot {s}: KV cache was invalidated by a failed resize; reset the slot and retry");
        }
        let Some(&cap) = self.kv_cap.get(s) else { return Ok(()) };
        if upto > self.ctx { return Ok(()) }
        if self.kv_budget > 0 {
            // A published capacity is used as the row-count divisor for every staged K/V allocation (the growth
            // sizes `khost.len() / cap * new`). A slot whose buffers disagree with `kv_cap` would turn a routine
            // growth into a terabyte-scale request, and a successful rollback could republish the same mismatch
            // with `kv_invalid` cleared, failing every retry identically (issue #194). Fail closed before any plan
            // or allocation: poison the slot so `recover_invalid_slot` rebuilds it at the base capacity at the next
            // prefill boundary. A coherent slot (including one legitimately reclaimed to one token) is unaffected.
            if !self.kv_cap_matches_buffers(s) {
                self.kv_cap[s] = 1;
                if let Some(v) = self.kv_invalid.get_mut(s) { *v = true; }
                self.drop_slot_cache(s);
                let _ = self.gpu.graph_clear();
                anyhow::bail!(
                    "unified KV: slot {s} advertises {cap} tokens but its K/V buffers hold a different row count; \
                     the slot is invalid until reset");
            }
            // A whole-prompt request reservation covers every phase/chunk up to the full prompt: apply its exact
            // capacity once when needed and never run the 90%-capacity proactive policy for a position inside the
            // prompt (issue #200).
            if let Some(res) = self.kv_request.get(s).and_then(Clone::clone) {
                if upto <= res.prompt {
                    let live = self.kv_cap[s];
                    if live < res.needed || live < upto {
                        self.kv_apply_request(s, false)?;
                    }
                    let live = self.kv_cap[s];
                    if live >= upto { return Ok(()); }
                    anyhow::bail!(
                        "unified KV: slot {s} reservation for {} tokens left capacity {live}, short of {upto}",
                        res.prompt);
                }
            }
            // The proactive policy needs the plan even while `upto` is still inside the capacity; only the 90% fast
            // path (and the planner's final `target <= cap`) skip the copy. Decode and unadmitted callers keep it.
            if upto <= cap.saturating_mul(9) / 10 { return Ok(()); }
            let explicit = plan.is_some();
            // Proactive growth is an optimization: while `upto` still fits the published capacity, a planning or
            // growth refusal (headroom, budget, victim save, pool...) must not fail a request the current slot can
            // serve. Continue at the current capacity after ensuring no mutation, poison or claim was left behind;
            // explicit S1 admission/reservation/restore plans stay fail-closed (issue #245).
            let proactive = !explicit && upto <= cap;
            let plan = match plan {
                Some(p) => p.clone(),
                None => match self.kv_plan(s, upto) {
                    Ok(p) => p,
                    Err(e) if proactive => {
                        self.kv_clear_request(s);
                        crate::detail!("unified KV: slot {s} at {upto} of {cap}: proactive growth skipped ({e:#})");
                        return Ok(());
                    }
                    Err(e) => return Err(e),
                },
            };
            if plan.target <= cap { return Ok(()); }
            // Do not announce a proactive growth before knowing it is accepted: when the precheck refuses it, the
            // request now continues at the current capacity and repeating a "growing to" line on every token would be
            // misleading (issue #245). Successful proactive growth still logs in `kv_grow_unified_execute`.
            if !proactive {
                crate::say!("unified KV: slot {s} at {upto} of {cap} (growing to {})", plan.target);
            }
            let pos_before = self.slot_pos(s);
            let history_len_before = self.slot_tokens(s).len();
            let grown = if require_saved {
                self.kv_grow_unified(s, &plan)
            } else {
                self.kv_grow_unified_manual_restore(s, &plan)
            };
            match grown {
                Ok(()) => Ok(()),
                Err(e) if proactive => {
                    // The growth error paths already cleared the slot's request/quota claim; clear again so a
                    // failure before `kv_apply_request` cannot leave any reservation behind. Swallow the error only
                    // when the slot still holds the previous capacity, buffers, rows and history coherently: a
                    // failed rollback that rebuilt/poisoned the slot must propagate instead of writing over lost
                    // rows or past a smaller capacity.
                    self.kv_clear_request(s);
                    let intact = self.kv_cap.get(s).copied() == Some(cap)
                        && !self.kv_invalid.get(s).copied().unwrap_or(true)
                        && self.kv_cap_matches_buffers(s)
                        && self.slot_pos(s) == pos_before
                        && self.slot_tokens(s).len() == history_len_before;
                    if intact {
                        crate::detail!("unified KV: slot {s} at {upto} of {cap}: proactive growth skipped ({e:#})");
                        Ok(())
                    } else {
                        Err(e)
                    }
                }
                Err(e) => Err(e),
            }
        } else {
            // A windowed slot asked for a shorter prompt (`prefill_slots` before `cache_begin` resets it) needs no rows.
            let rows = upto.saturating_sub(self.kv_drop.get(s).copied().unwrap_or(0));
            if rows <= cap { return Ok(()); }
            let new = rows.max(2 * cap).next_multiple_of(self.kv0).min(self.ctx);
            self.kv_resize(s, new, true)
        }
    }

    /// Publish which slots a request holds (`serve`), so `kv_need` never reclaims from a decoding slot.
    pub fn set_active(&mut self, active: &[bool]) {
        if self.kv_budget == 0 { return; }
        if let Some(n) = self.next.as_mut() { n.set_active(active); }
        self.active.resize(self.kv_cap.len(), false);
        for (a, b) in self.active.iter_mut().zip(active) { *a = *b; }
    }

    fn kv_used(&self) -> usize { self.kv_cap.iter().sum() }

    /// Forget what a slot's KV prefix was, before its cache is reclaimed for another slot. The token history, the
    /// DeltaNet snapshots and the system-prompt stash all describe rows that are about to be zeroed.
    fn drop_slot_cache(&mut self, i: usize) {
        if i == self.cur { self.snap_nt = 0; } else if let Some(q) = self.seqs.get_mut(i) { q.snap_nt = 0; }
        // The slot's history goes with its KV rows, so its drafter's tables (keyed by those positions) are reset. The
        // configured drafter itself stays: removing it would make `run_spec` fall back to one-token steps for every
        // later request in this slot. `prefill_cached` reseeds the reset drafter with the next prompt.
        if i == self.ngram_cur {
            if let Some(ng) = self.ngram.as_mut() { ng.reset(); }
        } else if let Some(Some(ng)) = self.ngrams.get_mut(i) {
            ng.reset();
        }
        // Its draft-head position, pending drafts and shortlist flags describe the same rows.
        if let Some(h) = self.mtp.as_mut() {
            let has = h.short.is_some();
            if i == h.cur {
                h.pos = 0; h.pend.clear(); h.nrows = 0; h.adapt_window = 0x0FFF; h.adapt_skip = 0;
                h.short_oob.set(0); h.use_short.set(has);
            } else if let Some(st) = h.slots.get_mut(i) {
                st.clear(has);
            }
        }
        if i == self.cur {
            self.pos = 0; self.rope_offset = 0;
            self.saved_ids.clear(); self.saved_head = false; self.history.clear(); self.saved.clear(); self.saved_pos = 0;
            self.saved_ple_prev = [-1, -1];
            self.checkpoints.clear();
            self.live_scope = Scope::default(); self.live_blocked = false; self.saved_scope = Scope::default();
            self.saved_owner = 0;
        } else {
            let q = &mut self.seqs[i];
            q.pos = 0; q.rope = 0;
            q.saved_ids.clear(); q.saved_head = false; q.history.clear(); q.saved.clear(); q.saved_pos = 0;
            q.checkpoints.clear();
            q.live_scope = Scope::default(); q.live_blocked = false; q.saved_scope = Scope::default();
            q.saved_owner = 0;
        }
    }

    /// Build the physical input for a unified plan from a fresh `mem_info` snapshot and the exact installed K/V
    /// buffer lengths. The target must be coherent (the same test the #194 guard uses); a stale idle slot is
    /// skipped as a byte victim instead of blocking an unrelated growth. `mem_info` errors propagate: planning
    /// never silently falls back to token-only reasoning when the device state is unknown.
    fn kv_headroom(&self, target: usize) -> anyhow::Result<KvHeadroom> {
        let (free, total) = self.gpu.mem_info()?;
        // Match what `Backend::set_vram_margin` actually installed at load: the requested margin only becomes a
        // floor when the user gave one and it fits the device. The allocator's `check_margin` prefers the full
        // margin and accepts dipping to half; the same helper is used by the planner.
        let margin = if crate::backend::margin_floor() && self.vram_margin < total { self.vram_margin } else { 0 };
        let n = self.kv_cap.len();
        let mut h = KvHeadroom {
            free, margin,
            per_row: vec![0; n], current: vec![0; n], blocked: vec![true; n],
        };
        let targets = self.slot_kv_targets();
        for i in 0..n {
            let cap = self.kv_cap[i];
            if cap == 0 || !self.kv_cap_matches_buffers(i) { continue; }
            let (mut per, mut cur): (usize, usize) = (0, 0);
            for t in &targets {
                let (kc, vc) = self.kv_pair(*t, i);
                cur = cur.saturating_add(kc.len()).saturating_add(vc.len());
                per = per.saturating_add(kc.len() / cap).saturating_add(vc.len() / cap);
            }
            h.per_row[i] = per;
            h.current[i] = cur;
            h.blocked[i] = false;
        }
        if self.kv_cap.get(target).copied().unwrap_or(0) > 0 && !h.usable(target) {
            anyhow::bail!("unified KV: slot {target} advertises {} tokens but its K/V buffers hold a different \
                          row count", self.kv_cap[target]);
        }
        Ok(h)
    }

    /// The single unified capacity plan for slot `s` holding `upto` tokens: rounded target, ordered victims and
    /// physical headroom. `kv_need`, the archive preview/checkpoint and the restore preflight all use it, so the
    /// planned and actual victims cannot diverge.
    pub fn kv_plan(&self, s: usize, upto: usize) -> anyhow::Result<KvPlan> {
        let h = self.kv_headroom(s)?;
        unified_plan_with(&self.kv_cap, &self.active, self.kv_budget, self.ctx, s, upto, Growth::Proactive, Some(&h))
    }

    /// The exact plan for a restore: grow only to `upto` (rounded to the 1K chunk), never by the proactive step.
    pub fn kv_plan_exact(&self, s: usize, upto: usize) -> anyhow::Result<KvPlan> {
        let h = self.kv_headroom(s)?;
        unified_plan_with(&self.kv_cap, &self.active, self.kv_budget, self.ctx, s, upto, Growth::Exact, Some(&h))
    }

    /// Minimum capacity the exact planner needs for `prompt` rows: `kv0` when the prompt fits the base share,
    /// otherwise the 1K-rounded target clamped to `ctx` and the unified budget's per-slot maximum.
    fn prompt_capacity_floor(&self, prompt: usize) -> usize {
        if prompt <= self.kv0 { return self.kv0; }
        let max = self.kv_budget.saturating_sub(self.kv_cap.len().saturating_sub(1));
        prompt.next_multiple_of(1024).min(self.ctx).min(max).max(self.kv0)
    }

    /// Admit a unified request for slot `s` with `prompt_len` rows: validate the context bound, repair a poisoned
    /// slot, plan the exact target for the complete prompt (the #197 physical-headroom planner with the live active
    /// set), and retain the plan as the slot's reservation. No capacity, victim or cache state is mutated: the
    /// caller parks the returned victims and calls [`Self::kv_apply_request`] (or the prefill entry points apply
    /// it) before the first forward. A failed preflight clears any previous reservation. Outside unified KV this
    /// is a no-op returning the unchanged plan.
    pub fn kv_admit_request(&mut self, s: usize, prompt_len: usize) -> anyhow::Result<KvPlan> {
        if self.kv_budget == 0 || s >= self.kv_cap.len() {
            return Ok(KvPlan::unchanged(self.kv_cap.get(s).copied().unwrap_or(0)));
        }
        anyhow::ensure!(prompt_len <= self.ctx, "context full ({} tokens; raise --ctx)", self.ctx);
        self.kv_clear_request(s);
        if let Err(e) = self.recover_invalid_slot(s) {
            self.kv_clear_request(s);
            return Err(e);
        }
        let cap_before = self.kv_cap[s];
        let plan = match self.kv_plan_exact(s, prompt_len) {
            Ok(p) => p,
            Err(e) => { self.kv_clear_request(s); return Err(e); }
        };
        let needed = if plan.target > cap_before {
            plan.target
        } else {
            cap_before.min(self.prompt_capacity_floor(prompt_len).max(self.kv0))
        };
        if let Some(slot) = self.kv_request.get_mut(s) {
            *slot = Some(KvRequestPlan { prompt: prompt_len, plan: plan.clone(), needed, claim: 0 });
        }
        let claim = match self.kv_reserve_plan_claim(s, &plan) {
            Ok(c) => c,
            Err(e) => {
                if let Some(slot) = self.kv_request.get_mut(s) { *slot = None; }
                return Err(e);
            }
        };
        if let Some(Some(r)) = self.kv_request.get_mut(s) { r.claim = claim; }
        Ok(plan)
    }

    /// Bytes of installed slot-capacity K/V in slot `s` (attention layers plus a shared nextn MTP head).
    fn kv_slot_installed_bytes(&self, s: usize) -> usize {
        self.slot_kv_targets().iter().map(|&t| { let (kc, vc) = self.kv_pair(t, s); kc.len() + vc.len() }).sum()
    }

    /// Net unallocated-quota bytes and victim slots a whole-prompt plan claims (issue #202): the target's growth
    /// (`target_bytes - installed slot bytes`) minus the bytes its idle victims release to their one-row floor.
    fn kv_claim_for_plan(&self, s: usize, plan: &KvPlan) -> (usize, Vec<usize>) {
        // An unchanged plan (no growth, no victims) consumes no unallocated quota.
        if plan.target <= self.kv_cap.get(s).copied().unwrap_or(0) && plan.victims.is_empty() {
            return (0, Vec::new());
        }
        let current = self.kv_slot_installed_bytes(s);
        let target = self.kv_per_row.saturating_mul(plan.target);
        let gross = target.saturating_sub(current);
        let floor = self.kv_per_row;
        let mut victims = Vec::new();
        let mut release = 0usize;
        for &v in &plan.victims {
            if v == s || v >= self.kv_cap.len() || self.kv_cap[v] <= 1 || !self.kv_cap_matches_buffers(v) { continue; }
            let cur = self.kv_slot_installed_bytes(v);
            let rel = cur.saturating_sub(floor);
            if rel > 0 { release = release.saturating_add(rel); victims.push(v); }
        }
        (gross.saturating_sub(release), victims)
    }

    /// Register a reservation's claim in the per-device quota ledger, refusing before any mutation when it would
    /// overrun the unallocated quota or overlap another pending plan's target/victims.
    fn kv_reserve_plan_claim(&mut self, s: usize, plan: &KvPlan) -> anyhow::Result<usize> {
        let (bytes, victims) = self.kv_claim_for_plan(s, plan);
        if let Err(e) = self.gpu.kv_plan_claim(s, bytes, &victims) {
            self.kv_log_quota(&format!("refusal slot {s}"));
            return Err(e);
        }
        if bytes > 0 || !victims.is_empty() {
            self.kv_log_quota(&format!("claim slot {s} ({} MiB, victims {:?})", bytes >> 20, victims));
        }
        Ok(bytes)
    }

    /// Apply the whole-prompt reservation retained for slot `s` exactly once (no-op when none). In S5b the model
    /// always saves and pins the exact-scope L2 copy of every non-empty planned victim before shrinking it, so the
    /// legacy `victims_parked` hint no longer authorizes a shrink: the parameter is kept for API compatibility and
    /// ignored. This normal admission path remains **L2-only**: L3 archive preservation is accepted only by the
    /// restore-only [`Self::kv_apply_archive_restore_plan`] seam. If the live state changed since admission, the plan
    /// is revalidated/recomputed for the same full prompt length and the fresh plan's victims are saved before
    /// growing; never a shorter phase length.
    pub fn kv_apply_request(&mut self, s: usize, _victims_parked: bool) -> anyhow::Result<()> {
        let r = self.kv_apply_request_inner(s);
        if r.is_err() { self.kv_clear_request(s); }
        r
    }

    fn kv_apply_request_inner(&mut self, s: usize) -> anyhow::Result<()> {
        let Some(mut res) = self.kv_request.get(s).and_then(Clone::clone) else { return Ok(()) };
        let cap = self.kv_cap.get(s).copied().unwrap_or(0);
        if cap >= res.needed { return Ok(()); }
        let victim_ok = |v: usize| v != s && self.kv_cap.get(v).copied().unwrap_or(0) > 1
            && !self.active.get(v).copied().unwrap_or(false) && self.kv_cap_matches_buffers(v);
        let plan = if res.plan.target > cap && res.plan.target == res.needed
            && res.plan.victims.iter().all(|&v| victim_ok(v))
        {
            res.plan.clone()
        } else {
            // State changed during cache setup: replan for the same full prompt (never the phase length), replace the
            // reservation's quota claim; `kv_grow_unified` saves every fresh non-empty victim before any shrink.
            let fresh = self.kv_plan_exact(s, res.prompt)?;
            if fresh.target <= cap {
                self.gpu.kv_plan_clear(s);
                res.plan = fresh;
                res.needed = cap.min(res.needed.max(res.prompt));
                res.claim = 0;
                self.kv_request[s] = Some(res);
                return Ok(());
            }
            let claim = self.kv_reserve_plan_claim(s, &fresh)?;
            res.plan = fresh.clone();
            res.needed = fresh.target;
            res.claim = claim;
            self.kv_request[s] = Some(res.clone());
            fresh
        };
        if plan.target <= cap {
            self.gpu.kv_plan_clear(s);
            res.plan = plan;
            res.needed = cap.min(res.needed.max(res.prompt));
            res.claim = 0;
            self.kv_request[s] = Some(res);
            return Ok(());
        }
        // The admitted plan's pending claim is surrendered to the resize transaction (or a fresh plan's claim was
        // set just above); clear it once the growth is about to run.
        let had_claim = res.claim > 0 || !plan.victims.is_empty();
        self.gpu.kv_plan_clear(s);
        res.plan = plan.clone();
        res.needed = plan.target;
        res.claim = 0;
        self.kv_request[s] = Some(res);
        if had_claim { self.kv_log_quota(&format!("slot {s} claim released to resize")); }
        self.kv_grow_unified(s, &plan)
    }

    /// Apply an already computed unified exact plan without a stored whole-prompt reservation (automatic archive
    /// restore on the single-slot path). This remains the L2-only S5b path: `kv_grow_unified` revalidates the
    /// plan/victim predicate and saves/pins every non-empty victim's exact L2 copy before any shrink.
    pub fn kv_apply_exact_plan(&mut self, s: usize, plan: &KvPlan) -> anyhow::Result<()> {
        anyhow::ensure!(self.kv_budget > 0, "unified KV is off");
        anyhow::ensure!(s < self.kv_cap.len(), "slot {s} of {}", self.kv_cap.len());
        if plan.target <= self.kv_cap[s] { return Ok(()); }
        self.kv_grow_unified(s, plan)
    }

    /// Restore-only exact-plan seam for automatic archive restores: apply `plan` to slot `s`, authorizing every
    /// non-empty planned victim (and the overwritten target) through the caller's `proofs` — a pinned exact-scope L2
    /// handle or a **live** lease on a committed exact format-2 L3 entry matching the slot's current stable,
    /// unshifted saved boundary. Unlike [`Self::kv_apply_request`]/[`Self::kv_grow_unified`], this seam never
    /// invents or re-pins an L2 copy itself and never replans: the stored whole-prompt reservation (when present) must
    /// carry exactly `plan` (same target and victims). The model-side idle/active/pending/coherence/headroom/budget,
    /// quota-accounting, one-row-floor and shrink-recovery checks stay authoritative; any changed plan, missing or
    /// stale proof fails closed before any shrink, and the wrapper clears the request/quota claim on error. The
    /// caller owns the L2 pins and L3 leases and must keep them alive through the restore, reader join and failure
    /// cleanup.
    pub fn kv_apply_archive_restore_plan(
        &mut self,
        s: usize,
        plan: &KvPlan,
        proofs: &[SavedStateProof<'_>],
    ) -> anyhow::Result<()> {
        let r = self.kv_apply_archive_restore_plan_inner(s, plan, proofs);
        if r.is_err() && self.kv_budget > 0 { self.kv_clear_request(s); }
        r
    }

    fn kv_apply_archive_restore_plan_inner(
        &mut self,
        s: usize,
        plan: &KvPlan,
        proofs: &[SavedStateProof<'_>],
    ) -> anyhow::Result<()> {
        anyhow::ensure!(self.kv_budget > 0, "unified KV is off");
        anyhow::ensure!(s < self.kv_cap.len(), "slot {s} of {}", self.kv_cap.len());
        if let Some(res) = self.kv_request.get(s).and_then(Option::as_ref) {
            anyhow::ensure!(
                res.plan.target == plan.target && res.plan.victims == plan.victims,
                "unified KV archive restore: slot {s} exact plan changed since admission \
                 (reserved target {} victims {:?}, got target {} victims {:?})",
                res.plan.target, res.plan.victims, plan.target, plan.victims
            );
        }
        if plan.target <= self.kv_cap[s] {
            anyhow::ensure!(plan.victims.is_empty(),
                "unified KV archive restore: slot {s} plan names victims without growing");
            self.verify_restore_plan_proofs(s, plan, proofs)?;
            return Ok(());
        }
        anyhow::ensure!(self.kv_slot_usable_target(s),
            "unified KV archive restore: slot {s} is not a coherent, valid restore target");
        self.kv_grow_unified_precheck(s, plan)?;
        self.verify_restore_plan_proofs(s, plan, proofs)?;
        // Surrender the pending whole-prompt reservation's ledger claim to the resize transaction while keeping the
        // reservation (same target/plan, zero claim) for the prefill that follows the restore.
        let had_claim = if let Some(res) = self.kv_request.get_mut(s).and_then(Option::as_mut) {
            let had = res.claim > 0 || !res.plan.victims.is_empty();
            res.plan = plan.clone();
            res.needed = plan.target;
            res.claim = 0;
            Some(had)
        } else {
            None
        };
        if let Some(had) = had_claim {
            self.gpu.kv_plan_clear(s);
            if had { self.kv_log_quota(&format!("slot {s} claim released to archive restore resize")); }
        }
        self.kv_grow_unified_execute(s, plan, true)
    }

    /// Validate one caller-held preservation proof against slot `s`'s current saved boundary (stable, non-empty,
    /// unshifted saved state; for L2 a pinned exact-scope active copy; for L3 a live archive lease plus exact scope,
    /// token history and fingerprint). Fails closed on any mismatch or a shifted/windowed/unstable state.
    fn verify_saved_state_proof(&mut self, s: usize, proof: &SavedStateProof<'_>) -> anyhow::Result<()> {
        anyhow::ensure!(self.kv_slot_l3_backup_ready(s),
            "unified KV archive restore: slot {s} has no stable, unshifted saved boundary for preservation");
        let scope = self.slot_saved_scope(s).clone();
        let ids = self.slot_saved(s).0.to_vec();
        let fingerprint = self.slot_fingerprint();
        match proof {
            SavedStateProof::L2 { slot, handle } => {
                anyhow::ensure!(*slot == s,
                    "unified KV archive restore: L2 proof for slot {slot} cannot preserve slot {s}");
                let exact = self.parked.exact_active(&scope, &ids, |p| self.parked_fits(p)) == Some(*handle)
                    && self.parked.get(*handle).is_some_and(|p| p.pinned);
                anyhow::ensure!(exact,
                    "unified KV archive restore: slot {s} has no pinned exact-scope L2 copy at handle {handle}");
            }
            SavedStateProof::L3 { slot, lease, scope: pscope, tokens, fingerprint: pfp } => {
                anyhow::ensure!(*slot == s,
                    "unified KV archive restore: L3 proof for slot {slot} cannot preserve slot {s}");
                anyhow::ensure!(lease.is_live(),
                    "unified KV archive restore: slot {s} L3 archive lease is no longer live");
                anyhow::ensure!(**pscope == scope,
                    "unified KV archive restore: slot {s} L3 archive scope does not match its saved scope");
                anyhow::ensure!(tokens.as_ref() == ids.as_slice(),
                    "unified KV archive restore: slot {s} L3 archive token history does not match its saved boundary");
                anyhow::ensure!(*pfp == fingerprint,
                    "unified KV archive restore: slot {s} L3 archive fingerprint does not match the model");
            }
        }
        Ok(())
    }

    /// Require a valid preservation proof for the restore target (when non-empty) and every non-empty planned victim.
    /// Empty slots need no backup; extra proofs (for victims of the caller's other plan) are ignored.
    fn verify_restore_plan_proofs(&mut self, s: usize, plan: &KvPlan, proofs: &[SavedStateProof<'_>])
        -> anyhow::Result<()>
    {
        if !self.kv_slot_empty_for_reclaim(s) {
            let Some(proof) = proofs.iter().find(|p| p.slot() == s) else {
                anyhow::bail!("unified KV archive restore: non-empty restore target slot {s} has no preservation proof");
            };
            self.verify_saved_state_proof(s, proof)?;
        }
        let mut seen = std::collections::HashSet::new();
        for &v in &plan.victims {
            anyhow::ensure!(v != s && self.kv_victim_idle_model(v, s),
                "unified KV archive restore: slot {s} plan victim {v} is not an idle, coherent, unclaimed slot");
            anyhow::ensure!(seen.insert(v), "unified KV archive restore: slot {s} plan names victim {v} more than once");
            if self.kv_slot_empty_for_reclaim(v) { continue; }
            let Some(proof) = proofs.iter().find(|p| p.slot() == v) else {
                anyhow::bail!("unified KV archive restore: non-empty victim slot {v} has no preservation proof");
            };
            self.verify_saved_state_proof(v, proof)?;
        }
        Ok(())
    }

    /// Drop any whole-prompt reservation for slot `s` on every part (completion/error path before decode).
    pub fn kv_clear_request(&mut self, s: usize) {
        let had_claim = self.kv_request.get(s).and_then(Option::as_ref)
            .is_some_and(|r| r.claim > 0 || !r.plan.victims.is_empty());
        self.gpu.kv_plan_clear(s);
        if let Some(r) = self.kv_request.get_mut(s) { *r = None; }
        if had_claim { self.kv_log_quota(&format!("slot {s} claim released")); }
        if let Some(n) = self.next.as_mut() { n.kv_clear_request(s); }
    }

    /// Legacy preflight wrapper: retain the exact whole-prompt plan as the slot reservation and return it (same
    /// contract as [`Self::kv_admit_request`]).
    pub fn kv_plan_preflight(&mut self, s: usize, upto: usize) -> anyhow::Result<KvPlan> {
        self.kv_admit_request(s, upto)
    }

    /// Grow slot `s` within the total budget, reclaiming exactly the planned inactive slots (largest first) down to
    /// one token. Feasibility was checked by [`Self::kv_plan`] before this call, so no victim is touched for a growth
    /// that still cannot fit. Before any victim shrinks, S5b saves and pins an exact-scope L2 copy of every non-empty
    /// victim: a missing copy fails closed without mutation.
    fn kv_grow_unified(&mut self, s: usize, plan: &KvPlan) -> anyhow::Result<()> {
        self.kv_grow_unified_mode(s, plan, true)
    }

    /// Manual explicit `force=1` restore keeps the legacy best-effort eviction (see
    /// [`Self::kv_need_plan_manual_restore`]).
    fn kv_grow_unified_manual_restore(&mut self, s: usize, plan: &KvPlan) -> anyhow::Result<()> {
        self.kv_grow_unified_mode(s, plan, false)
    }

    fn kv_grow_unified_mode(&mut self, s: usize, plan: &KvPlan, require_saved: bool) -> anyhow::Result<()> {
        let r = self.kv_grow_unified_inner(s, plan, require_saved);
        if r.is_err() && self.kv_budget > 0 { self.kv_clear_request(s); }
        r
    }

    /// Validate an exact unified plan, the model-side victim idle predicate, the physical headroom and the budget
    /// end state before any buffer, victim or L2 pool mutation. Shared by normal S5b admission and the automatic
    /// archive-restore seam; never changes state.
    fn kv_grow_unified_precheck(&self, s: usize, plan: &KvPlan) -> anyhow::Result<()> {
        let budget = self.kv_budget;
        let new = plan.target;
        anyhow::ensure!(s < self.kv_cap.len(), "unified KV: slot {s} of {}", self.kv_cap.len());
        let cap = self.kv_cap[s];
        anyhow::ensure!(new > cap, "unified KV: slot {s} does not need growth");
        // Revalidate the exact plan and the model-side idle predicate before touching any buffer or the L2 pool.
        // The caller may only apply the plan it received: no duplicate/out-of-range/target victim, no active or
        // pending slot, coherent buffers, above the one-row floor, and not invalid.
        let mut seen = std::collections::HashSet::new();
        for &v in &plan.victims {
            anyhow::ensure!(seen.insert(v), "unified KV: slot {s} plan names victim {v} more than once");
            anyhow::ensure!(self.kv_victim_idle_model(v, s),
                "unified KV: slot {s} plan victim {v} is not an idle, coherent, unclaimed slot");
        }
        // Revalidate physical headroom for exactly this plan before touching a victim or any buffer. The snapshot
        // used to plan may have moved; never add a victim here, because a slot nominated after parking would lose
        // its prefix. The staged replacement allocates each larger K/V buffer afresh. The target's old buffers and
        // each reclaimed victim's bytes above its one-row floor are released before the fresh allocation runs, and a
        // backend whose `trim_pool` provably returns them to the driver (`growth_can_trim`) may have those releases
        // plus the currently-unused allocator-pool bytes above its non-trimmable residual baseline
        // (`growth_pool_reclaimable`) credited: `trim_pool()` before the fresh allocation is the proof for the
        // credit, and the precheck itself stays read-only (no trim, allocation, claim or pool mutation on refusal).
        // Pool credit is tied to the staged path that actually trims (`cap > 0`; `kv_resize` selects the
        // non-trimming `try_kv_resize` path when `cap == 0`). Per-block sizes remain opaque and are never relied on
        // for allocation fit; non-trim backends count only guaranteed driver-free bytes and a backend reporting
        // unknown refuses. A snapshot that no longer fits fails cleanly before any mutation instead of OOM-ing
        // mid-resize (#235).
        let h = self.kv_headroom(s)?;
        let need = h.bytes_at(s, new);
        if need > 0 {
            let driver_free = match self.gpu.growth_driver_free()? {
                Some(bytes) => bytes,
                None => anyhow::bail!(
                    "unified KV headroom unprovable: backend {} does not report guaranteed driver-free \
                     memory; slot {s} cannot prove its {new}-token replacement ({} MiB needed) can be allocated",
                    self.gpu.name(), need >> 20),
            };
            let (freed, pool) = if self.gpu.growth_can_trim() {
                let victims = plan.victims.iter().map(|&v| h.reclaimable(v)).sum::<usize>();
                let freed = h.installed(s).saturating_add(victims);
                let pool = if cap > 0 { self.gpu.growth_pool_reclaimable() } else { 0 };
                (freed, pool)
            } else {
                (0, 0)
            };
            let available = driver_free.saturating_add(freed).saturating_add(pool);
            crate::backend::check_margin(need, available, h.margin).map_err(|e| {
                if pool > 0 {
                    anyhow::anyhow!(
                        "unified KV headroom insufficient: slot {s} cannot prove its {new}-token replacement \
                         ({} MiB needed, {} MiB guaranteed driver-free + {} MiB provably freed by the target/victims \
                         + {} MiB reclaimable pool trimmed before allocation) can be allocated: {e:#}",
                        need >> 20, driver_free >> 20, freed >> 20, pool >> 20)
                } else if freed > 0 {
                    anyhow::anyhow!(
                        "unified KV headroom insufficient: slot {s} cannot prove its {new}-token replacement \
                         ({} MiB needed, {} MiB guaranteed driver-free + {} MiB provably freed by the target/victims) \
                         can be allocated: {e:#}",
                        need >> 20, driver_free >> 20, freed >> 20)
                } else {
                    anyhow::anyhow!(
                        "unified KV headroom insufficient: slot {s} cannot prove its {new}-token replacement \
                         ({} MiB needed, {} MiB guaranteed driver-free) can be allocated: {e:#}",
                        need >> 20, driver_free >> 20)
                }
            })?;
        }
        let fits = |caps: &[usize]| caps.iter().sum::<usize>() - caps[s] + new <= budget;
        // Recheck the planned end state on the live capacities: the caller may only apply the plan it received.
        let mut after = self.kv_cap.clone();
        for &i in &plan.victims { after[i] = 1; }
        anyhow::ensure!(fits(&after),
            "unified KV budget exhausted: slot {s} needs {new} tokens, {} of {budget} are in use", self.kv_used());
        Ok(())
    }

    /// Shrink every planned victim to its one-row floor (dropping its stale cache), verify the budget end state and
    /// grow the target. With `recover`, a post-release shrink failure is retried once through the existing baseline
    /// recovery while the caller's preservation pin/lease stays alive; manual force=1 keeps its old immediate error.
    fn kv_grow_unified_execute(&mut self, s: usize, plan: &KvPlan, recover: bool) -> anyhow::Result<()> {
        let budget = self.kv_budget;
        let new = plan.target;
        for &i in &plan.victims {
            // Drop the victim's history only after its caches really shrank: a failed shrink keeps the old rows.
            if let Err(e) = self.kv_resize(i, 1, false) {
                if !recover { return Err(e); }
                // A post-release shrink failure poisons the victim; immediately try the existing baseline
                // recovery while the saved L2/L3 proof stays pinned/leased. Pre-release failures keep old caches.
                let was_invalid = self.slot_invalid_chain(i);
                let recovered = self.recover_invalid_slot(i);
                if was_invalid && recovered.is_ok() {
                    return Err(e.context(format!(
                        "unified KV: reclaiming idle slot {i} failed; slot {i} was rebuilt at its base capacity")));
                }
                if let Err(rec) = recovered {
                    return Err(e.context(format!(
                        "unified KV: reclaiming idle slot {i} failed and baseline recovery failed: {rec:#}")));
                }
                return Err(e);
            }
            self.drop_slot_cache(i);
        }
        let fits = |caps: &[usize]| caps.iter().sum::<usize>() - caps[s] + new <= budget;
        anyhow::ensure!(fits(&self.kv_cap),
            "unified KV budget exhausted: slot {s} needs {new} tokens, {} of {budget} are in use", self.kv_used());
        crate::say!("unified KV: slot {s} grows to {new} tokens ({} of {budget} in use before the copy)", self.kv_used());
        self.kv_resize(s, new, true)
    }

    fn kv_grow_unified_inner(&mut self, s: usize, plan: &KvPlan, require_saved: bool) -> anyhow::Result<()> {
        self.kv_grow_unified_precheck(s, plan)?;
        let mut pins: Vec<usize> = Vec::new();
        let outcome = (|| -> anyhow::Result<()> {
            if require_saved {
                // Save-before-shrink: every non-empty victim needs a confirmed, pinned exact-scope L2 handle. A
                // handle-less S5c spill or an L2 miss returns None here and the grow aborts before any shrink or
                // capacity change.
                for &v in &plan.victims {
                    if self.kv_slot_empty_for_reclaim(v) { continue; }
                    let Some(handle) = self.kv_pin_saved_state(v)? else {
                        anyhow::bail!(
                            "unified KV: slot {v} has no pinned exact-scope L2 copy under --cache-ram; \
                             refusing to reclaim its state");
                    };
                    pins.push(handle);
                }
            } else {
                // Manual force=1 contract: keep the legacy best-effort parking before the planned eviction.
                for &v in &plan.victims {
                    if v != s { let _ = self.park_slot_ram(v); }
                }
            }
            self.kv_grow_unified_execute(s, plan, require_saved)
        })();
        for h in pins { self.parked.unpin(h); }
        outcome
    }

    /// The nextn MTP head whether loaded or temporarily set aside for an image prompt (`drafts_off`). Its KV
    /// buffers stay installed in both states, so slot-capacity target enumeration and quota accounting must see it.
    fn mtp_head(&self) -> Option<&MtpHead> {
        self.mtp.as_ref().or_else(|| self.drafts_off.as_ref().and_then(|d| d.0.as_ref()))
    }

    fn mtp_head_mut(&mut self) -> Option<&mut MtpHead> {
        let Self { mtp, drafts_off, .. } = self;
        match mtp.as_mut() {
            Some(h) => Some(h),
            None => drafts_off.as_mut().and_then(|d| d.0.as_mut()),
        }
    }

    /// The MTP head's KV caches share the slot capacity only for the nextn block. The EAGLE3 head is allocated at
    /// `ctx` up front, so resizing it like a slot cache would overallocate (and later index it as if it held `kv_cap`).
    fn mtp_uses_slot_kv(&self) -> bool { self.mtp_head().is_some_and(|h| h.eagle.is_none()) }

    /// The KV caches that follow `kv_cap[s]`: the main attention layers plus the nextn MTP head (when loaded,
    /// including while an image prompt has it in `drafts_off`).
    fn slot_kv_targets(&self) -> Vec<KvTarget> {
        let mut v: Vec<KvTarget> = self.layers.iter().enumerate()
            .filter(|(_, l)| matches!(l.mixer, Mixer::Attn { .. }))
            .map(|(i, _)| KvTarget::Layer(i)).collect();
        if self.mtp_uses_slot_kv() && self.mtp_head().is_some_and(|h| matches!(h.layer.mixer, Mixer::Attn { .. })) {
            v.push(KvTarget::Mtp);
        }
        v
    }

    fn kv_pair(&self, t: KvTarget, s: usize) -> (&Buf, &Buf) {
        let l = match t { KvTarget::Layer(i) => &self.layers[i], KvTarget::Mtp => &self.mtp_head().unwrap().layer };
        match &l.mixer { Mixer::Attn { kc, vc, .. } => (&kc[s], &vc[s]), _ => unreachable!() }
    }

    fn kv_pair_mut(&mut self, t: KvTarget, s: usize) -> (&mut Buf, &mut Buf) {
        let l = match t { KvTarget::Layer(i) => &mut self.layers[i], KvTarget::Mtp => &mut self.mtp_head_mut().unwrap().layer };
        match &mut l.mixer { Mixer::Attn { kc, vc, .. } => (&mut kc[s], &mut vc[s]), _ => unreachable!() }
    }

    /// Install a complete set of per-target buffers for slot `s` at once.
    fn kv_swap_in(&mut self, s: usize, fresh: Vec<(KvTarget, Buf, Buf)>) {
        for (t, k, v) in fresh {
            let (kc, vc) = self.kv_pair_mut(t, s);
            *kc = k;
            *vc = v;
        }
    }

    /// Allocate and fill every target's buffers from host rows, then swap them in together. `staged` holds `cap`
    /// rows; `rows` of them are copied. A failure before the swap leaves the current buffers untouched.
    fn kv_install_staged(&mut self, s: usize, cap: usize, rows: usize,
                         staged: &[(KvTarget, Vec<u8>, Vec<u8>)]) -> anyhow::Result<()> {
        let g = &*self.gpu;
        let mut fresh = Vec::with_capacity(staged.len());
        for (t, khost, vhost) in staged {
            let (kb, vb) = (khost.len() / cap * rows, vhost.len() / cap * rows);
            fresh.push((*t, g.alloc_kv(kb)?, g.alloc_kv(vb)?));
        }
        let copy = (|| -> anyhow::Result<()> {
            for ((_, khost, vhost), (_, kn, vn)) in staged.iter().zip(&fresh) {
                let (kb, vb) = (khost.len() / cap * rows, vhost.len() / cap * rows);
                g.put(&khost[..kb], kn, 0)?;
                g.put(&vhost[..vb], vn, 0)?;
            }
            Ok(())
        })();
        if let Err(e) = copy { let _ = g.sync(); return Err(e); }
        g.sync()?;
        self.kv_swap_in(s, fresh);
        self.kv_cap[s] = rows;
        Ok(())
    }

    /// Per-instance KV resize fault point: the test schedule fails first when its front stage matches; the old
    /// `STRATA_KV_RESIZE_FAIL` environment hook stays as an explicit manual/test fallback.
    fn kv_resize_failpoint(&self, stage: &str) -> anyhow::Result<()> {
        #[cfg(test)]
        {
            let mut faults = self.kv_faults.borrow_mut();
            if faults.front().copied() == Some(stage) {
                faults.pop_front();
                anyhow::bail!("injected KV resize failure at {stage}");
            }
        }
        kv_resize_failpoint(stage)
    }

    /// One bounded emergency reclaim pass for an invalid slot whose base rebuild failed: reclaim only coherent
    /// inactive KV slots, largest capacity first, saving and pinning each slot's exact-scope L2 state before shrinking
    /// it to its one-row floor. Never touches the target, an active or pending-reservation slot, model/expert weights,
    /// an invalid/coherent-broken slot or a slot without a pinned L2 copy, and never recurses (guarded by
    /// `kv_recovering`). Returns the number of slots reclaimed.
    fn kv_reclaim_idle_for_baseline(&mut self, s: usize) -> usize {
        let _ = self.gpu.graph_clear();
        let n = self.kv_cap.len();
        let mut victims: Vec<usize> = (0..n)
            .filter(|&i| i != s && self.kv_victim_idle_model(i, s))
            .collect();
        victims.sort_by_key(|&i| std::cmp::Reverse(self.kv_cap[i]));
        let mut reclaimed = 0usize;
        for i in victims {
            // Preserve the idle slot's reusable prefix in a pinned exact L2 copy before its rows are dropped
            // (issue #190/#191; S5b fail-closed: without a pinned copy the victim is not reclaimed).
            let pin = if self.kv_slot_empty_for_reclaim(i) {
                None
            } else {
                match self.kv_pin_saved_state(i) {
                    Ok(Some(h)) => Some(h),
                    Ok(None) => {
                        crate::say!("unified KV recovery: idle slot {i} has no pinned L2 copy; not reclaimed");
                        continue;
                    }
                    Err(e) => {
                        crate::say!("unified KV recovery: preserving idle slot {i} failed: {e:#}");
                        continue;
                    }
                }
            };
            let r = self.kv_resize(i, 1, false);
            if let Some(h) = pin { self.parked.unpin(h); }
            match r {
                Ok(()) => {
                    self.drop_slot_cache(i);
                    reclaimed += 1;
                }
                Err(e) => {
                    crate::say!("unified KV recovery: reclaiming idle slot {i} failed: {e:#}");
                    break;
                }
            }
        }
        reclaimed
    }

    /// Rebuild slot `s` at its base capacity with one bounded recovery pass if the first attempt cannot fit: trim
    /// unused pool blocks, attempt the base rebuild once, perform one idle-resource reclaim pass, trim again, then
    /// retry the base rebuild once. Recursion is refused while the pass runs. The caller keeps the slot marked invalid
    /// until `kv_rebuild_baseline` succeeds; trim and rebuild errors propagate (never a healthy-path trim or loop).
    fn kv_recover_baseline(&mut self, s: usize) -> anyhow::Result<()> {
        // A failed unified resize leaves old buffers cached in the stream-ordered pool, where blocks too small for a
        // fresh base set cannot satisfy it. Give the backend a chance to return them before the first attempt.
        if let Err(e) = self.gpu.trim_pool() {
            return Err(e.context(format!("unified KV: pool trim before base rebuild of slot {s} failed")));
        }
        let first = match self.kv_rebuild_baseline(s) {
            Ok(()) => return Ok(()),
            Err(e) => e,
        };
        if self.kv_recovering { return Err(first); }
        self.kv_recovering = true;
        let reclaimed = self.kv_reclaim_idle_for_baseline(s);
        self.kv_recovering = false;
        // The reclaim pass freed idle slots into the same pool; trim once before the single retry so the driver sees
        // those bytes for the base allocation.
        if let Err(e) = self.gpu.trim_pool() {
            return Err(anyhow::anyhow!(
                "unified KV: base rebuild of slot {s} failed ({first:#}); pool trim after reclaiming {reclaimed} \
                 idle slot(s) failed: {e:#}"));
        }
        match self.kv_rebuild_baseline(s) {
            Ok(()) => {
                if reclaimed > 0 {
                    crate::say!("unified KV: rebuilt slot {s} at base capacity after reclaiming {reclaimed} idle slot(s)");
                }
                Ok(())
            }
            Err(second) => Err(anyhow::anyhow!(
                "unified KV: base rebuild of slot {s} failed ({first:#}); emergency reclaim of {reclaimed} idle slot(s) \
                 did not make it fit ({second:#})")),
        }
    }

    /// Rebuild slot `s` at its base capacity (`kv0`) with zeroed caches, for a slot whose resize failed after its old
    /// buffers were freed. Returns the slot to a coherent state; its history is dropped because the rows are new.
    fn kv_rebuild_baseline(&mut self, s: usize) -> anyhow::Result<()> {
        self.kv_resize_failpoint("rebuild")?;
        self.gpu.graph_clear()?;
        let kv = self.m.cfg.n_head_kv * self.m.cfg.head_dim;
        let hd = self.m.cfg.head_dim;
        let (kb, vb) = (self.gpu.kv_words(self.kv0 * kv, hd) * 2, self.gpu.kv_words_v(self.kv0 * kv, hd) * 2);
        let targets = self.slot_kv_targets();
        let old = self.kv_slot_installed_bytes(s);
        let new = (kb + vb).saturating_mul(targets.len());
        self.gpu.kv_replace_begin(s, old, new, 0)?;
        let install = (|| -> anyhow::Result<Vec<(KvTarget, Buf, Buf)>> {
            let mut fresh = Vec::new();
            for t in targets {
                fresh.push((t, self.gpu.alloc_kv(kb)?, self.gpu.alloc_kv(vb)?));
            }
            self.gpu.sync()?;
            Ok(fresh)
        })();
        let fresh = match install {
            Ok(f) => f,
            Err(e) => {
                let actual = self.kv_slot_installed_bytes(s);
                self.gpu.kv_replace_abort(actual);
                return Err(e);
            }
        };
        self.kv_swap_in(s, fresh);
        self.kv_cap[s] = self.kv0;
        let actual = self.kv_slot_installed_bytes(s);
        self.gpu.kv_replace_commit(actual);
        if let Some(v) = self.kv_invalid.get_mut(s) { *v = false; }
        self.drop_slot_cache(s);
        Ok(())
    }

    /// A staged resize failed after the old buffers were freed. Restore them from `staged`, or rebuild the slot at its
    /// base capacity (with the one bounded idle-resource recovery pass), or poison it so `kv_need` refuses it until
    /// `reset` repairs it. Never leave a half-installed set. The staged host rows live only for the single rollback
    /// attempt and are released before fallback recovery.
    fn kv_resize_failed(&mut self, s: usize, cap: usize,
                        staged: Vec<(KvTarget, Vec<u8>, Vec<u8>)>, cause: anyhow::Error) -> anyhow::Result<()> {
        self.kv_clear_request(s);
        let old_bytes = staged.iter().map(|(_, k, v)| k.len() + v.len()).sum::<usize>();
        let rollback = (|| -> anyhow::Result<()> {
            self.kv_resize_failpoint("rollback")?;
            let current = self.kv_slot_installed_bytes(s);
            self.gpu.kv_replace_begin(s, current, old_bytes, 0)?;
            let r = self.kv_install_staged(s, cap, cap, &staged);
            match r {
                Ok(()) => { let actual = self.kv_slot_installed_bytes(s); self.gpu.kv_replace_commit(actual); Ok(()) }
                Err(e) => { let actual = self.kv_slot_installed_bytes(s); self.gpu.kv_replace_abort(actual); Err(e) }
            }
        })();
        let restore = match rollback {
            Ok(()) => {
                self.kv_cap[s] = cap;
                if let Some(v) = self.kv_invalid.get_mut(s) { *v = false; }
                let _ = self.gpu.graph_clear();
                return Err(cause.context(format!("unified KV resize failed; kept the previous {cap}-token caches")));
            }
            Err(e) => e,
        };
        // Rollback will not be attempted again: release the staged host rows before fallback recovery, and drop the
        // target's stale metadata now that its old rows are gone. The slot stays invalid/cap=1 until rebuilt.
        drop(staged);
        self.kv_cap[s] = 1;
        if let Some(v) = self.kv_invalid.get_mut(s) { *v = true; }
        self.drop_slot_cache(s);
        match self.kv_recover_baseline(s) {
            Ok(()) => Err(cause.context("unified KV resize failed; the slot was reset to its base capacity")),
            Err(base) => {
                // No allocation succeeds: publish a capacity no buffer claims to hold, refuse the slot and drop the
                // state (position, history, drafter) that described the lost rows.
                self.kv_cap[s] = 1;
                if let Some(v) = self.kv_invalid.get_mut(s) { *v = true; }
                self.drop_slot_cache(s);
                let _ = self.gpu.graph_clear();
                Err(cause.context(format!(
                    "unified KV resize failed and the caches could not be rebuilt ({restore:#}; {base:#}); slot {s} is invalid until reset")))
            }
        }
    }

    /// Whether slot `s` keeps a sliding K/V window (`kv_reserve`).
    fn windowed(&self, s: usize) -> bool { self.kv_win.get(s).is_some_and(|&w| w > 0) }

    /// The current slot's sliding window (0: none) and the positions it dropped.
    fn kv_window(&self) -> (usize, usize) {
        (self.kv_win.get(self.cur).copied().unwrap_or(0), self.kv_drop.get(self.cur).copied().unwrap_or(0))
    }

    /// The current slot's K/V row of position `pos`.
    fn kv_row(&self, pos: usize) -> usize { pos - self.kv_drop.get(self.cur).copied().unwrap_or(0) }

    /// How many positions a window trails its cache's cap: the most one forward writes (a prefill chunk or a verify)
    /// plus the `KV_DROP_STEP` its rows are dropped in steps of, so the window of a forward's first query and all its
    /// tokens fit.
    fn kv_slack(&self) -> usize {
        (self.pf_rows_max().max(self.tmax()) + KV_DROP_STEP).next_multiple_of(KV_DROP_STEP)
    }

    /// `kv_need` for the current slot's positions up to `upto` (a forward's, or a whole prompt's), falling back to a
    /// sliding window when the card has no VRAM for the growth: the slot grows as far as it can (`KV_LADDER` smaller
    /// sizes), keeps its rows, and its attention from then on sees the last `cap - kv_slack()` positions; `kv_room`
    /// drops the rows before that as the sequence passes them. The window stays until `reset`. Only a one-part model
    /// windows, only with `STRATA_KV_WINDOW=1`, and only when the failed growth left every layer as it was; any other
    /// failure stays an error.
    fn kv_reserve(&mut self, upto: usize) -> anyhow::Result<()> {
        let s = self.cur;
        if self.windowed(s) { return Ok(()) }
        let e = match self.kv_need(s, upto) { Ok(()) => return Ok(()), Err(e) => e };
        if !e.is::<KvNoRoom>() || self.next.is_some() || !self.rpc.is_empty() { return Err(e) }
        // The window drops the first positions, BOS and the system prompt with them: only when asked for.
        if !self.kv_window_on { return Err(e) }
        // Vulkan's QSA kernels have no window offset: a sparse-attention model there keeps the out-of-VRAM error.
        if self.qsa.is_some() && self.gpu.name() == "vulkan" { return Err(e) }
        // The MTP head's layer has a cache of the same rows that `kv_shift` does not move: it keeps the error too.
        if self.mtp.is_some() { return Err(e) }
        let mut size = (upto - self.kv_drop[s]).max(2 * self.kv_cap[s]).next_multiple_of(self.kv0).min(self.ctx);
        for _ in 0..KV_LADDER {
            let cap = self.kv_cap[s];
            size = (cap + (size - cap) / 2).next_multiple_of(self.kv0);
            if size <= cap { break }
            match self.kv_resize(s, size, true) {
                Ok(()) => break,
                Err(e) if e.is::<KvNoRoom>() => {}
                Err(e) => return Err(e),
            }
        }
        let (cap, slack) = (self.kv_cap[s], self.kv_slack());
        ensure!(cap >= 2 * slack, "{e:#}; {cap} positions are too few for a sliding window of the rest");
        self.kv_win[s] = cap - slack;
        // From here the rows slide: a checkpoint's rows are not the positions of its tokens any more.
        self.checkpoints.clear();
        crate::say!("KV window: slot {s} keeps the last {} positions in {cap} rows from position {} on; older ones are dropped ({e:#})",
                    cap - slack, self.pos);
        self.gpu.graph_clear()
    }

    /// Make room in the current slot's K/V for a forward that writes its next `nt` positions: grow it (`kv_reserve`),
    /// or under a window drop the rows before the window of the forward's first query, in steps of `KV_DROP_STEP`.
    /// Errors rather than let a forward write past the cache.
    fn kv_room(&mut self, nt: usize) -> anyhow::Result<()> {
        let (s, upto) = (self.cur, self.pos + nt);
        ensure!(self.kv_cap.is_empty() || upto <= self.ctx, "context full ({} tokens; raise --ctx)", self.ctx);
        self.kv_reserve(upto)?;
        let Some(&cap) = self.kv_cap.get(s) else { return Ok(()) };
        let (w, drop) = (self.kv_win[s], self.kv_drop[s]);
        if upto - drop <= cap { return Ok(()) }
        let to = (self.pos + 1).saturating_sub(w) / KV_DROP_STEP * KV_DROP_STEP;
        ensure!(w > 0 && to > drop && upto - to <= cap, "no K/V rows for positions {} .. {upto} (cap {cap}, window {w}, drop {drop})", self.pos);
        self.kv_shift(s, to - drop, self.pos - drop)?;
        self.kv_drop[s] = to;
        self.gpu.graph_clear()
    }

    /// Move the first `used` rows of slot `s`'s attention K/V (and the QSA pooled keys) `d` rows down, dropping the
    /// first `d`. The copies go in pieces of `d` rows from the front, so none overlaps the rows it reads.
    fn kv_shift(&self, s: usize, d: usize, used: usize) -> anyhow::Result<()> {
        let (g, cap) = (&*self.gpu, self.kv_cap[s]);
        // `b`'s first `n` units of `w` bytes, `d` units down.
        let mv = |b: &Buf, w: usize, d: usize, n: usize| -> anyhow::Result<()> {
            for i in (d..n).step_by(d) { g.dtod(b, i * w, b, (i - d) * w, d.min(n - i) * w)?; }
            Ok(())
        };
        for l in &self.layers {
            let Mixer::Attn { kc, vc, qsa, .. } = &l.mixer else { continue };
            for b in [&kc[s], &vc[s]] { mv(b, b.len() / cap, d, used)?; }
            // A pooled key per block of `QSA_POOL` rows; `d` is a multiple of it.
            // Main keeps one pooled-key buffer a slot: shift it with the slot's rows.
            if let Some(a) = qsa { mv(&a.pool[s], 4 * QSA_D, d / QSA_POOL, used.div_ceil(QSA_POOL))?; }
        }
        Ok(())
    }

    /// Give slot `s` attention KV caches of `new` positions (zeroed; `keep`: with the old caches' rows), the MTP
    /// head's too when it shares the slot capacity (#150). Either all of them change or, out of VRAM, the previous
    /// state (or a fresh base capacity) is restored. Recorded graphs hold the old addresses and are cleared first.
    /// A failed unified resize clears the slot's whole-prompt reservation/claim (issue #204). Unified resizes use the
    /// per-device KV quota transaction; non-unified resizes use the authoritative device ledger reservation path.
    fn kv_resize(&mut self, s: usize, new: usize, keep: bool) -> anyhow::Result<()> {
        if self.kv_budget > 0 {
            let cap = self.kv_cap.get(s).copied().unwrap_or(0);
            if new == cap { return Ok(()); }
            let result = if cap > 0 && (new < cap || keep) {
                self.kv_resize_unified_inner(s, new, keep)
            } else {
                // Unified growth without retained rows (or from an empty cache): the ledger-backed replacement path.
                self.try_kv_resize(s, new, keep)
            };
            self.ledger.set_category(crate::gpu_arena::BudgetCategory::KvCache, self.kv_cache_total_bytes());
            if let Ok((free, _)) = self.gpu.mem_info() { self.ledger.reconcile(free); }
            if result.is_err() { self.kv_clear_request(s); }
            return result;
        }
        let result = self.try_kv_resize(s, new, keep);
        if result.is_err() {
            if !self.kv_replacements.is_empty() {
                if self.gpu.sync().is_ok() {
                    self.kv_replacements.clear();
                    if self.kv_resize_sync_freed().is_ok() {
                        self.ledger.abort_reservation();
                    } else {
                        self.ledger.retain_reservation();
                    }
                } else {
                    self.ledger.retain_reservation();
                }
            } else if self.ledger.retained_bytes() == 0 {
                self.ledger.abort_reservation();
            }
        }
        result
    }

    /// Installed slot-capacity K/V bytes plus the host-layer prefill staging, for the device ledger's KV category.
    fn kv_cache_total_bytes(&self) -> usize {
        let kv_total: usize = self.layers.iter().chain(self.mtp_head().map(|h| &h.layer)).filter_map(|l| match &l.mixer {
            Mixer::Attn { kc, vc, .. } => Some(kc.iter().chain(vc.iter()).map(|b| b.len()).sum::<usize>()),
            _ => None,
        }).sum::<usize>();
        kv_total + self.kv_stage.as_ref().map_or(0, |(k, v)| k.len() + v.len())
    }

    fn kv_resize_sync_freed(&self) -> anyhow::Result<()> {
        #[cfg(test)]
        if matches!(self.kv_resize_fault, Some(KvResizeFault::SyncFreed)) {
            bail!("injected KV sync_freed failure");
        }
        self.gpu.sync_freed()
    }

    fn kv_resize_unified_inner(&mut self, s: usize, new: usize, keep: bool) -> anyhow::Result<()> {
        let cap = self.kv_cap[s];
        // A unified slot growing to 1M would need old + new rows at once. Stage the old rows in host RAM, free
        // them, then allocate the new size and put them back: the card only ever holds the new rows.
        if keep && self.kv_budget > 0 && new > cap && cap > 0 {
            self.kv_resize_failpoint("graph")?;
            // Graphs embed raw addresses: clear them before any buffer is replaced, so a failure below cannot leave
            // a recorded graph pointing at freed or replaced memory.
            self.gpu.graph_clear()?;
            let targets = self.slot_kv_targets();
            let mut staged: Vec<(KvTarget, Vec<u8>, Vec<u8>)> = Vec::with_capacity(targets.len());
            for t in targets {
                let (kc, vc) = self.kv_pair(t, s);
                staged.push((t, self.gpu.get::<u8>(kc, 0, kc.len())?, self.gpu.get::<u8>(vc, 0, vc.len())?));
            }
            self.kv_resize_failpoint("stage")?;
            let old_bytes = self.kv_slot_installed_bytes(s);
            let new_bytes: usize = staged.iter().map(|(_, k, v)| k.len() / cap * new + v.len() / cap * new).sum();
            // The transaction owns the replacement allowance and moves the ledger's live bytes to the planned result
            // at once, so non-KV allocations cannot spend the freed old rows while the replacement is in flight.
            self.gpu.kv_replace_begin(s, old_bytes, new_bytes, 2 * staged.len())?;
            let placeholders = (|| -> anyhow::Result<Vec<(Buf, Buf)>> {
                let mut ph = Vec::with_capacity(staged.len());
                for _ in 0..staged.len() { ph.push((self.gpu.alloc_kv(1)?, self.gpu.alloc_kv(1)?)); }
                Ok(ph)
            })();
            let placeholders = match placeholders {
                Ok(ph) => ph,
                Err(e) => {
                    // Old caches are still installed: restore the ledger and return without mutation.
                    let actual = self.kv_slot_installed_bytes(s);
                    self.gpu.kv_replace_abort(actual);
                    return Err(e);
                }
            };
            if let Err(e) = self.kv_resize_failpoint("placeholder") {
                drop(placeholders);
                let actual = self.kv_slot_installed_bytes(s);
                self.gpu.kv_replace_abort(actual);
                return Err(e);
            }
            // Free the old caches before allocating the larger set; an error before this point changed nothing.
            let mut old = Vec::with_capacity(2 * staged.len());
            for ((t, _, _), (pk, pv)) in staged.iter().zip(placeholders) {
                let (kc, vc) = self.kv_pair_mut(*t, s);
                old.push(std::mem::replace(kc, pk));
                old.push(std::mem::replace(vc, pv));
            }
            drop(old);
            // The slot holds placeholders now: publish no old capacity and mark it invalid until coherent rows are
            // installed (rollback, base rebuild or final poisoned placeholder state; issue #204).
            self.kv_cap[s] = 1;
            if let Some(v) = self.kv_invalid.get_mut(s) { *v = true; }
            let install = (|| -> anyhow::Result<Vec<(KvTarget, Buf, Buf)>> {
                self.gpu.sync()?;
                // The old target buffers (dropped above) and reclaimed victims (dropped by earlier shrinks) are in
                // the allocator's pool now: return them to the driver so the fresh replacement set uses the memory
                // credited by the trim-capable precheck (issue #245). A trim failure takes the existing post-release
                // failure path (rollback or baseline recovery); it is never ignored.
                self.gpu.trim_pool()?;
                // Allocate the whole set first: an allocation failure drops only zeroed buffers, no queued copies.
                let mut fresh = Vec::with_capacity(staged.len());
                for (t, khost, vhost) in &staged {
                    let kn = self.gpu.alloc_kv(khost.len() / cap * new).map_err(|e| anyhow::anyhow!(
                        "no VRAM for the {new}-token unified KV (lower --ctx or --parallel, or free device VRAM): {e:#}"))?;
                    let vn = self.gpu.alloc_kv(vhost.len() / cap * new).map_err(|e| anyhow::anyhow!(
                        "no VRAM for the {new}-token unified KV (lower --ctx or --parallel, or free device VRAM): {e:#}"))?;
                    fresh.push((*t, kn, vn));
                    if fresh.len() == 1 { self.kv_resize_failpoint("alloc")?; }
                }
                // Copy into the new buffers; a failure waits for the queued copies before dropping any of them.
                let copy = (|| -> anyhow::Result<()> {
                    for (i, ((_, khost, vhost), (_, kn, vn))) in staged.iter().zip(&fresh).enumerate() {
                        self.gpu.put(khost, kn, 0)?;
                        self.gpu.put(vhost, vn, 0)?;
                        if i == 0 { self.kv_resize_failpoint("copy")?; }
                    }
                    Ok(())
                })();
                if let Err(e) = copy { let _ = self.gpu.sync(); return Err(e); }
                // Confirm the copies and refresh the pool's untrimmable residual baseline after the fresh set is
                // allocated (issue #286); no pool bytes created by this growth are credited by a later precheck.
                self.gpu.sync_freed()?;
                Ok(fresh)
            })();
            let fresh = match install {
                Ok(f) => f,
                Err(e) => {
                    // The slot holds placeholders now: account the actual installed bytes, then try rollback/rebuild.
                    // The partial replacement buffers dropped with `install`; `staged` moves into the single rollback
                    // attempt and is released there before fallback recovery (issue #204).
                    let actual = self.kv_slot_installed_bytes(s);
                    self.gpu.kv_replace_abort(actual);
                    return self.kv_resize_failed(s, cap, staged, e);
                }
            };
            // Every buffer is allocated and filled: install them all, then publish the new capacity and commit live.
            self.kv_swap_in(s, fresh);
            self.kv_cap[s] = new;
            let actual = self.kv_slot_installed_bytes(s);
            self.gpu.kv_replace_commit(actual);
            if let Some(v) = self.kv_invalid.get_mut(s) { *v = false; }
            return Ok(());
        }
        // A unified slot shrinking (reset/erase back to base, or a victim reclaimed to one token) must never hold
        // the old and the new buffers at once: at full VRAM even a smaller replacement would not fit alongside
        // the old set, and the old fall-through allocated first and reported a misleading "no VRAM to grow"
        // error for a shrink (issue #174). Release the old set before allocating the smaller one, and publish
        // the new capacity only after every replacement is ready. A shrink has no room for the old rows, so
        // `keep` does not apply here.
        if self.kv_budget > 0 && new < cap && cap > 0 {
            // Graphs embed raw buffer addresses: clear them before any buffer is replaced.
            self.gpu.graph_clear()?;
            let targets = self.slot_kv_targets();
            // Byte sizes come from the installed buffers, so they honour the backend's KV layout/quantization.
            let mut sizes = Vec::with_capacity(targets.len());
            for t in &targets {
                let (kc, vc) = self.kv_pair(*t, s);
                sizes.push((kc.len() / cap * new, vc.len() / cap * new));
            }
            let old_bytes = self.kv_slot_installed_bytes(s);
            let new_bytes: usize = sizes.iter().map(|(kb, vb)| kb + vb).sum();
            self.gpu.kv_replace_begin(s, old_bytes, new_bytes, 2 * targets.len())?;
            // Allocate every placeholder before touching a real buffer: a failure here changes nothing.
            let placeholders = (|| -> anyhow::Result<Vec<Buf>> {
                let mut ph = Vec::with_capacity(2 * targets.len());
                for _ in 0..2 * targets.len() { ph.push(self.gpu.alloc_kv(1)?); }
                Ok(ph)
            })();
            let mut placeholders = match placeholders {
                Ok(ph) => ph,
                Err(e) => {
                    let actual = self.kv_slot_installed_bytes(s);
                    self.gpu.kv_replace_abort(actual);
                    return Err(e);
                }
            };
            let mut ph = placeholders.drain(..);
            let mut old = Vec::with_capacity(2 * targets.len());
            for t in &targets {
                let (kc, vc) = self.kv_pair_mut(*t, s);
                old.push(std::mem::replace(kc, ph.next().unwrap()));
                old.push(std::mem::replace(vc, ph.next().unwrap()));
            }
            drop(old);
            // The slot holds placeholders now: publish no old capacity and mark it invalid until the smaller set is
            // installed coherently (issue #204). On success below the capacity and flag are published together.
            self.kv_cap[s] = 1;
            if let Some(v) = self.kv_invalid.get_mut(s) { *v = true; }
            // Allocate the whole smaller set before installing any of it. If one allocation fails the slot holds
            // only placeholders: poison it so `kv_need` refuses it until `reset` rebuilds it at base capacity,
            // and drop the state that described rows that no longer exist.
            let install = (|| -> anyhow::Result<Vec<(KvTarget, Buf, Buf)>> {
                let mut fresh = Vec::with_capacity(targets.len());
                for (t, (kb, vb)) in targets.iter().zip(&sizes) {
                    fresh.push((*t, self.gpu.alloc_kv(*kb)?, self.gpu.alloc_kv(*vb)?));
                }
                // Release fully unused pool chunks and refresh the untrimmable residual baseline after the smaller
                // set is installed (issue #286): the reduction returns to the driver before any later precheck.
                self.gpu.sync_freed()?;
                Ok(fresh)
            })();
            let fresh = match install {
                Ok(f) => f,
                Err(e) => {
                    let actual = self.kv_slot_installed_bytes(s);
                    self.gpu.kv_replace_abort(actual);
                    self.kv_cap[s] = 1;
                    if let Some(v) = self.kv_invalid.get_mut(s) { *v = true; }
                    self.drop_slot_cache(s);
                    let _ = self.gpu.graph_clear();
                    return Err(e.context(format!(
                        "unified KV shrink to {new} failed after the old buffers were freed; slot {s} is invalid until reset")));
                }
            };
            self.kv_swap_in(s, fresh);
            self.kv_cap[s] = new;
            let actual = self.kv_slot_installed_bytes(s);
            self.gpu.kv_replace_commit(actual);
            if let Some(v) = self.kv_invalid.get_mut(s) { *v = false; }
            return Ok(());
        }
        Ok(())
    }

    fn try_kv_resize(&mut self, s: usize, new: usize, keep: bool) -> anyhow::Result<()> {
        use crate::gpu_arena::{BudgetCategory, ReclamationTarget, ReservationError};

        if !self.kv_replacements.is_empty() || self.ledger.retained_bytes() > 0 {
            // A previous attempt may have submitted work or left freed memory unconfirmed.
            if !self.kv_replacements.is_empty() {
                self.gpu.sync()?;
                self.kv_replacements.clear();
            }
            self.kv_resize_sync_freed()?;
            self.ledger.release_retained();
        }
        let g = &*self.gpu;
        let no_room = |why: &dyn std::fmt::Display| KvNoRoom(format!(
            "no VRAM to grow a slot's KV cache to {new} positions (lower --parallel or --ctx): {why}"));
        #[cfg(test)]
        if keep && new > KV_FAIL_ABOVE.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(no_room(&"injected capacity limit").into());
        }

        let cap = self.kv_cap[s];
        let sizes = self.layers.iter().chain(self.mtp.as_ref().map(|h| &h.layer))
            .filter_map(|l| match &l.mixer {
                Mixer::Attn { kc, vc, .. } => Some([kc[s].len(), vc[s].len()]),
                _ => None,
            }).flatten().map(|bytes| kv_replacement_bytes(bytes, cap, new)).collect::<Vec<_>>();
        let need = sizes.iter().sum();
        // Graphs can capture expert pool addresses as well as KV addresses.
        g.graph_clear()?;
        let mut may_reclaim = self.cache.as_ref().is_some_and(|c| c.can_resize_pools()) && self.can_reclaim_experts();
        loop {
            let (free, total) = g.mem_info()?;
            self.ledger.reconcile(free);
            let shortfall = match self.ledger.begin_reservation(BudgetCategory::KvCache, need, true) {
                Ok(()) => {
                    let mut alloc_err = None;
                    for &bytes in &sizes {
                        match g.alloc(bytes) {
                            Ok(buf) => {
                                self.ledger.record_reservation_alloc(buf.len()).map_err(|e| anyhow::anyhow!("record KV replacement: {e:?}"))?;
                                self.kv_replacements.push(buf);
                            }
                            Err(e) => {
                                alloc_err = Some(e);
                                break;
                            }
                        }
                    }
                    match alloc_err {
                        None => break,
                        Some(e) => {
                            if g.sync().is_ok() {
                                self.kv_replacements.clear();
                                if self.kv_resize_sync_freed().is_ok() {
                                    self.ledger.abort_reservation();
                                } else {
                                    self.ledger.retain_reservation();
                                    return Err(no_room(&format_args!("{e:#} (freed memory unconfirmed after sync_freed failure)")).into());
                                }
                            } else {
                                self.ledger.retain_reservation();
                                return Err(no_room(&format_args!("{e:#} (replacement buffers retained after sync failure)")).into());
                            }
                            if !may_reclaim { return Err(no_room(&format_args!("{e:#}")).into()); }
                            0
                        }
                    }
                }
                Err(ReservationError::InsufficientHeadroom { shortfall }) if may_reclaim => shortfall,
                Err(ReservationError::InsufficientHeadroom { shortfall }) => return Err(no_room(&format_args!("replacement peak is {shortfall} bytes short")).into()),
                Err(ReservationError::ActiveReservation(active)) => return Err(no_room(&format_args!(
                    "another reservation is already active ({} bytes {:?})",
                    active.allocated_bytes.max(active.reserved_bytes),
                    active.state
                )).into()),
                Err(ReservationError::NoActiveReservation) => return Err(no_room(&"no active reservation").into()),
            };
            may_reclaim = false;
            let free = g.mem_info()?.0;
            let margin = if crate::backend::margin_floor() && self.vram_margin < total { self.vram_margin } else { 0 };
            let reclaim = shortfall.max(kv_growth_shrink(need, free, margin));
            let cache = self.cache.as_mut().unwrap();
            let result = cache.reclaim(self.m, g, ReclamationTarget::Bytes(reclaim), &mut self.ledger);
            // Reclamation can release old pools before returning an error.
            let res = cache.budget_reservation(0)?;
            self.ledger.commit_expert_cache(res.target_bytes, res.metadata_bytes, res.segment_slack_bytes, res.strategy);
            result?;
            g.sync_freed()?;
        }

        if keep {
            let old = self.layers.iter().chain(self.mtp.as_ref().map(|h| &h.layer))
                .filter_map(|l| match &l.mixer {
                    Mixer::Attn { kc, vc, .. } => Some([&kc[s], &vc[s]]),
                    _ => None,
                }).flatten();
            #[cfg(test)]
            let mut copied_one = false;
            for (b, nb) in old.zip(&self.kv_replacements) {
                #[cfg(test)]
                if std::mem::replace(&mut copied_one, true) && matches!(self.kv_resize_fault, Some(KvResizeFault::LaterCopy)) {
                    bail!("injected later KV copy failure");
                }
                g.dtod(b, 0, nb, 0, b.len().min(nb.len()))?;
            }
        }
        #[cfg(test)]
        if matches!(self.kv_resize_fault, Some(KvResizeFault::Sync | KvResizeFault::SyncFreed)) {
            bail!("injected KV sync failure");
        }
        g.sync()?;

        let mut fresh = self.kv_replacements.drain(..);
        for l in self.layers.iter_mut().chain(self.mtp.as_mut().map(|h| &mut h.layer)) {
            if let Mixer::Attn { kc, vc, .. } = &mut l.mixer {
                for b in [&mut kc[s], &mut vc[s]] {
                    *b = fresh.next().unwrap();
                }
            }
        }
        self.kv_cap[s] = new;
        let mut kv_usage = measure_kv_usage(
            self.first,
            self.m.cfg.n_layer,
            self.layers.iter().map(attn_kv_bufs),
            self.mtp.as_ref().and_then(|h| attn_kv_bufs(&h.layer)),
            self.kv_stage.as_ref(),
            crate::host_attn::on_host,
        );
        if let Some(rt) = &self.kvrt {
            kv_usage.paged_device_bytes = paged_pool_bytes(&rt.pool.layout);
            kv_usage.paged_host_bytes = rt.pool.layout.host_bytes();
        }
        self.ledger.commit_reservation(kv_usage.ledger_kv_bytes(self.ledger.uma));
        let new_pinned = if self.kvrt.as_ref().is_some_and(|rt| rt.pool.is_pinned()) { kv_usage.paged_host_bytes } else { 0 };
        let new_mapped = kv_usage.host_bytes
            + if new_pinned == 0 { kv_usage.paged_host_bytes } else { 0 };
        self.ledger.update_host_memory(self.paged_kv_pinned_bytes, new_pinned, self.host_kv_bytes, new_mapped);
        self.paged_kv_pinned_bytes = new_pinned;
        self.host_kv_bytes = new_mapped;
        crate::detail!("{}", self.ledger.detail_summary());
        Ok(())
    }


    /// Positions the current slot's attention KV holds.
    fn kv_rows(&self) -> usize { self.kv_cap.get(self.cur).copied().unwrap_or(self.ctx) }

    /// One decode step for each of up to `STEP_ROWS` distinct slots in one forward (each weight read once): `rows` holds
    /// (slot, token, whether to return its logits). Returns per row the greedy next token (argmax, first on ties) and
    /// the logits if asked (else empty: greedy rows copy back only the token). Each forward is graphed by its slots
    /// and attention regimes, so keep the rows in slot order.
    pub fn step_rows(&mut self, rows: &[(usize, u32, bool)]) -> anyhow::Result<Vec<(u32, Vec<f32>)>> {
        self.ensure_expert_caches_available()?;
        ensure!(self.stream.is_none(), "step_rows is not supported with dense layer streaming");
        let (nt, nvoc) = (rows.len(), self.m.cfg.n_vocab);
        ensure!((1..=step_rows_max()).contains(&nt) && self.mtp.is_none(), "step_rows: {nt} rows");
        ensure!(rows.iter().all(|r| !self.windowed(r.0)), "step_rows: a slot with a sliding K/V window");
        ensure!(self.kvrt.is_none(), "paged KV: step_rows (multi-slot decode) is not supported yet");
        let pos: Vec<usize> = rows.iter().map(|&(s, ..)| *self.slot_pos_mut(s)).collect();
        if pos.iter().any(|&p| p >= self.ctx) { bail!("context full ({} tokens; raise --ctx)", self.ctx); }
        for (&(s, ..), &p) in rows.iter().zip(&pos) { self.kv_need(s, p + 1)?; }
        let hc = self.m.cfg.hc_n.max(1);
        self.gpu.put(&rows.iter().flat_map(|r| self.m.embed(r.1).repeat(hc)).collect::<Vec<f32>>(), &self.x, 0)?;
        if self.ple_ring.is_some() {
            // Each row's PLE n-gram context is its own slot's (`put_embed` used the current slot's).
            let pe: Vec<f32> = rows.iter().flat_map(|&(s, t, _)| {
                let prev = if s == self.cur { &mut self.ple_prev } else { &mut self.seqs[s].ple_prev };
                self.m.ple_embed(prev, t)
            }).collect();
            self.gpu.put(&pe, &self.bufs["emb"], 0)?;
        }
        let res = self.rows_pass(rows, &pos).and_then(|_| {
            let t = self.tail();
            let g = &t.gpu;
            g.argmax_rows(t.logits.addr(), nvoc, nt, t.amax.addr())?;
            let mut am = g.get::<i32>(&t.amax, 0, nt)?;
            if t.finish(nt, 0, None)? {
                g.argmax_rows(t.logits.addr(), nvoc, nt, t.amax.addr())?;
                am = g.get::<i32>(&t.amax, 0, nt)?;
            }
            rows.iter().zip(am).enumerate()
                .map(|(r, (&(.., want), t_))| Ok((t_ as u32, if want { g.get::<f32>(&t.logits, r * nvoc, nvoc)? } else { vec![] }))).collect()
        });
        let every = self.adapt_every;
        let swaps = self.adapt_swaps;
        let reset = self.keep_decode_set;
        let mut p = Some(&mut *self);
        while let Some(q) = p {
            q.rows.clear();
            if res.is_ok() {
                for &(s, ..) in rows { *q.slot_pos_mut(s) += 1; }
                for &(s, tok, _) in rows { q.slot_ids_mut(s).push(tok); }
                q.row_tokens += nt;
                q.adapt_every = every;
                q.adapt_swaps = swaps;
                q.keep_decode_set = reset;
                q.after_experts(nt, q.row_tokens)?;
            }
            p = q.next.as_deref_mut();
        }
        res
    }

    /// The forward of `step_rows` (input in `x`) through this part and the parts after it, as `pass`. Each forward
    /// is graphed by its slots and attention regimes; the last part's is left running.
    fn rows_pass(&mut self, rows: &[(usize, u32, bool)], pos: &[usize]) -> anyhow::Result<()> {
        self.ensure_expert_caches_available()?;
        let nt = rows.len();
        #[cfg(feature = "cvec")]
        if self.cvec.is_some() {
            let flags: Vec<i32> = rows.iter().map(|&(s, ..)| i32::from(self.slot_cvec_state(s))).collect();
            if self.cvec.as_mut().unwrap().set_row_flags(&*self.gpu, &flags)? {
                self.gpu.graph_clear()?;
            }
        }
        let seq = self.begin_seq();
        self.gpu.put(&pos.iter().flat_map(|&p| [p as i32, seq as i32]).collect::<Vec<_>>(), &self.step_buf, 0)?;
        self.gpu.put(&pos.iter().flat_map(|&p| [p as i32 + self.rope_offset, seq as i32]).collect::<Vec<_>>(), &self.rope_buf, 0)?;
        self.rows = rows.iter().zip(pos).map(|(r, &p)| (r.0, p)).collect();
        let id: Vec<_> = self.rows.iter().map(|&(sl, p)| (sl, gq_min(p, 1) == 0)).collect();
        let n = self.row_keys.len() as u64;
        let key = 1 << 63 | *self.row_keys.entry(id).or_insert(n);
        if self.forward_graph_allowed() { self.gpu.graph(key, &mut || self.forward(nt, 0, None))?; } else { self.forward(nt, 0, None)?; }
        if self.next.is_none() { return Ok(()); }
        self.gpu.sync()?;
        self.finish(nt, 0, None)?;
        // As in `pass`: every hyper-connection stream of the residual, and the PLE input.
        let c = &self.m.cfg;
        let xs = self.gpu.get::<f32>(&self.x, 0, nt * c.hc_n.max(1) * c.n_embd)?;
        let pe = match self.bufs.get("emb") { Some(e) => self.gpu.get::<f32>(e, 0, nt * c.n_embd)?, None => vec![] };
        let nx = self.next.as_deref_mut().unwrap();
        nx.gpu.put(&xs, &nx.x, 0)?;
        if !pe.is_empty() { nx.gpu.put(&pe, &nx.bufs["emb"], 0)?; }
        nx.rows_pass(rows, pos)
    }

    /// This part and the parts after it.
    /// Layers per part: the split of the layers over the devices.
    pub fn part_layers(&self) -> Vec<usize> { self.parts().map(|p| p.layers.len()).collect() }
    /// Read-only `DeviceLedger` snapshots for each GPU part (used by `--verbose` / `detail!` diagnostics).
    pub fn ledger_snapshots(&self) -> Vec<crate::gpu_arena::DeviceLedger> {
        self.parts().map(|p| p.ledger.clone()).collect()
    }

    fn ensure_expert_caches_available(&self) -> anyhow::Result<()> {
        self.check_reload()?;
        for part in self.parts() {
            if let Some(cache) = &part.cache { cache.ensure_available()?; }
        }
        Ok(())
    }

    pub fn parts(&self) -> impl Iterator<Item = &GpuModel<'a>> { std::iter::successors(Some(self), |p| p.next.as_deref()) }

    /// Only during load. A failed resize invalidates the cache, so the caller must drop the model.
    pub fn shrink_for_warmup(&mut self) -> anyhow::Result<bool> {
        self.check_reload()?;
        let mut changed = false;
        let mut part = Some(self);
        while let Some(g) = part {
            if !g.can_reclaim_experts() {
                part = g.next.as_deref_mut();
                continue;
            }
            if g.pf_arena.is_none() && let Some(cache) = g.cache.as_mut() {
                let before = cache.slot_bytes_total();
                let reclaim_bytes = (before / 8).max(128 << 20);
                if before > 0 && cache.reclaim(g.m, &*g.gpu, crate::gpu_arena::ReclamationTarget::Bytes(reclaim_bytes), &mut g.ledger)?.1 {
                    g.gpu.graph_clear()?;
                    g.gpu.sync_freed()?;
                    let res = cache.budget_reservation(0)?;
                    g.ledger.commit_expert_cache(res.target_bytes, res.metadata_bytes, res.segment_slack_bytes, res.strategy);
                    if let Ok((free_now, _)) = g.gpu.mem_info() { g.ledger.reconcile(free_now); }
                    crate::detail!("{}", g.ledger.detail_summary());
                    changed |= cache.slot_bytes_total() < before;
                }
            }
            part = g.next.as_deref_mut();
        }
        Ok(changed)
    }

    /// `POST /v1/vram`: resize each part's expert cache so that `reserve` bytes of its device stay free, counting
    /// every program's use (`None`: the `--vram-margin` the part loaded with), between one slot a pool and the size
    /// it loaded with. An expert that loses its slot runs on the CPU, so answers go on, slower; growing back takes the
    /// hottest experts by the routing counts. A mapped part (`STRATA_MAP_EXPERTS`) has no slots to resize: it reports
    /// its experts and leaves the device alone. After an error here the model should be loaded again.
    pub fn vram_reserve(&mut self, reserve: Option<usize>) -> anyhow::Result<serde_json::Value> {
        self.check_reload()?;
        let (mut slots, mut full_slots, mut bytes, mut full_bytes, mut free_min) = (0, 0, 0, 0, usize::MAX);
        let mut mapped = false;
        let mut devices = Vec::new();
        let mut grew = false;
        let mut part = Some(&mut *self);
        while let Some(g) = part {
            let can_reclaim = g.can_reclaim_experts();
            if let Some(cache) = g.cache.as_mut() {
                let keep = reserve.unwrap_or(g.vram_margin);
                let protected = g.gpu.kv_quota_protected();
                if g.pf_arena.is_none() {
                    g.gpu.sync_freed()?;
                    let old_slots = cache.slots();
                    let before = cache.slot_bytes_total();
                    let free_now = g.gpu.mem_info()?.0;
                    g.ledger.reconcile(free_now);
                    let res = cache.budget_reservation(0)?;
                    let want = crate::gpu_arena::DeviceBudget::target_expert_bytes(
                        before,
                        res.metadata_bytes,
                        res.segment_slack_bytes,
                        free_now,
                        keep.saturating_add(protected),
                    );
                    let changed_res = if want < before {
                        if !can_reclaim {
                            anyhow::bail!("cannot shrink expert cache while Vulkan MoE dense layer streaming requires full expert residency");
                        }
                        cache.reclaim(g.m, &*g.gpu, crate::gpu_arena::ReclamationTarget::Bytes(before - want), &mut g.ledger).map(|r| r.1)
                    } else {
                        cache.resize_accounted(g.m, &*g.gpu, want, &mut g.ledger)
                    };
                    if finish_cache_update(&*g.gpu, changed_res)? {
                        g.gpu.sync_freed()?;
                        let res = cache.budget_reservation(0)?;
                        g.ledger.commit_expert_cache(res.target_bytes, res.metadata_bytes, res.segment_slack_bytes, res.strategy);
                        if let Ok((free_after, _)) = g.gpu.mem_info() { g.ledger.reconcile(free_after); }
                        crate::detail!("{}", g.ledger.detail_summary());
                        crate::say!("vram: expert cache {} -> {} MB ({} of {} slots), {} MB of VRAM free ({} MB unified KV protected)",
                            before >> 20, cache.slot_bytes_total() >> 20, cache.slots(), cache.full().1,
                            g.gpu.mem_info()?.0 >> 20, protected >> 20);
                    }
                    grew |= cache.slots() > old_slots;
                }
                mapped |= cache.mapped();
                let (c_slots, c_bytes, c_mapped, c_full) = (cache.slots(), cache.slot_bytes_total(), cache.mapped_bytes(), cache.full());
                let free = g.gpu.mem_info()?.0;
                let quota = g.kv_quota_diagnostics();
                devices.push(serde_json::json!({"reserve_mib": keep >> 20, "expert_slots": c_slots,
                    "expert_cache_mib": c_bytes >> 20, "expert_mapped_mib": c_mapped >> 20,
                    "vram_free_mib": free >> 20, "kv_quota": quota}));
                (slots, full_slots) = (slots + c_slots, full_slots + c_full.1);
                (bytes, full_bytes) = (bytes + c_bytes, full_bytes + c_full.0);
                free_min = free_min.min(free);
            }
            part = g.next.as_deref_mut();
        }
        anyhow::ensure!(!devices.is_empty(), "this model has no expert cache to resize");
        if grew {
            // A CPU expert can round differently. Let active replies finish
            // with their live KV, but never extend those prefixes on reuse.
            let mut part = Some(&mut *self);
            while let Some(g) = part {
                g.forget_saved();
                g.parked.clear();
                g.reply_base.clear();
                g.reply_mark = 0;
                g.reply_kept = false;
                g.live_blocked = true;
                for slot in &mut g.seqs {
                    slot.saved_ids.clear();
                    slot.checkpoints.clear();
                    slot.reply_kept = false;
                    slot.live_blocked = true;
                }
                part = g.next.as_deref_mut();
            }
            crate::detail!("vram: cleared reusable prefixes after expert cache growth");
        }
        if mapped {
            crate::say!("vram: the experts are read in place (STRATA_MAP_EXPERTS), so there are no slots to resize; only the still-free device memory is reported");
        }
        Ok(serde_json::json!({"status": "ok", "reserve_mib": reserve.map(|r| r >> 20), "mapped": mapped, "expert_slots": slots,
            "expert_slots_full": full_slots, "expert_cache_mib": bytes >> 20, "expert_cache_full_mib": full_bytes >> 20,
            "vram_free_mib": free_min >> 20, "devices": devices}))
    }

    pub fn pf_chunk_bounds(&self) -> Option<(usize, usize)> { self.pf_auto.map(|a| (a.min, a.max)) }
    pub fn pf_chunk(&self) -> usize { self.pf.as_ref().map_or(0, |p| p.chunk) }
    pub(super) fn pf_chunk_min(&self) -> usize {
        let (mut min, mut all) = (usize::MAX, true);
        let mut part = Some(self);
        while let Some(q) = part {
            match q.pf.as_ref() { Some(p) => min = min.min(p.chunk), None => all = false }
            part = q.next.as_deref();
        }
        if !all || min == usize::MAX { 0 } else { min }
    }

    pub(super) fn pf_missing(&self) -> bool {
        let mut part = Some(self);
        while let Some(q) = part {
            if q.pf.is_none() { return true }
            part = q.next.as_deref();
        }
        false
    }
    pub(super) fn pf_rows_max(&self) -> usize {
        self.pf_auto.map_or_else(|| self.pf.as_ref().map_or(0, |p| p.chunk), |a| a.max)
    }

    /// The dynamic arena is per prompt, so more than one slot keeps a fixed chunk (`--kv-unified` needs more than
    /// one slot and therefore always falls back). Kept pure so the rule can be tested without loading a model.
    pub fn dynamic_arena_slots_ok(ns: usize) -> bool { ns == 1 }

    /// Whether a load of `m` can hold the dynamic arena. `--parallel` above 1, a LoRA, a multi-stream model, the
    /// mapped experts and the growing KV cache keep a fixed chunk instead, and only those loads run at a chunk other
    /// than the resting one.
    pub fn arena_possible(m: &Model, ns: usize) -> bool {
        Self::fixed_chunk_reason(m, ns).is_none()
    }

    fn fixed_chunk_reason(m: &Model, ns: usize) -> Option<&'static str> {
        if !m.cfg.is_moe() { return Some("a dense model"); }
        if m.cfg.mhc_streams != 0 { return Some("a multi-stream model"); }
        if !Self::dynamic_arena_slots_ok(ns) { return Some("--parallel above 1"); }
        if !m.loras.is_empty() { return Some("an active LoRA"); }
        if crate::expert_cache::map_wanted(m) { return Some("mapped experts"); }
        std::env::var_os("STRATA_KV_GROW_MOE").is_some_and(|v| v != "0").then_some("a growing KV cache")
    }

    fn pf_set(&mut self, chunk: usize) -> anyhow::Result<bool> {
        let mut applied = true;
        let mut part = Some(self);
        while let Some(q) = part {
            if q.pf.as_ref().map(|p| p.chunk) == Some(chunk) { part = q.next.as_deref_mut(); continue; }
            let t0 = std::time::Instant::now();
            q.gpu.sync()?;
            if let (Some(arena), Some(cache)) = (q.pf_arena.as_ref(), q.cache.as_mut()) {
                let end = arena.addr() + arena.len() as u64;
                let limit = end.saturating_sub(prefill::Scratch::slab_bytes(q.m, chunk) as u64) & !15;
                let (pools_end, moved) = match cache.reclaim(q.m, &*q.gpu, crate::gpu_arena::ReclamationTarget::BelowAddress(limit), &mut q.ledger) {
                    Ok(v) => v,
                    Err(e) => { let _ = q.gpu.graph_clear(); return Err(e) }
                };
                if moved { q.gpu.graph_clear()?; }
                debug_assert_eq!(pools_end % 16, 0, "pool slots are 16-byte strides from a 256-byte-aligned arena");
                let want = prefill::Scratch::slab_bytes(q.m, chunk);
                let avail = (end - pools_end) as usize;
                let floor = prefill::Scratch::slab_bytes(q.m, q.pf_auto.map_or(chunk, |a| a.min));
                if avail < floor {
                    return Err(anyhow::anyhow!("prefill buffer: the arena's free end holds {} MB, the resting buffer needs {} MB",
                        avail >> 20, floor >> 20));
                }
                let chunk = if avail < want {
                    let min = q.pf_auto.map_or(chunk, |a| a.min);
                    let fit = prefill::Scratch::fit_chunk(q.m, avail, min, chunk);
                    crate::say!("prefill buffer: {chunk} tokens needs {} MB, the host cache's free slots cover {} MB; using {fit} tokens", want >> 20, avail >> 20);
                    fit
                } else { chunk };
                let need = prefill::Scratch::slab_bytes(q.m, chunk);
                let base = end.saturating_sub(need as u64) & !15;
                let prev = q.pf.take().map(|old| old.chunk);
                q.gpu.sync_freed()?;
                let scratch = match pools_end <= base {
                    true => prefill::Scratch::with_slab(q.m, &*q.gpu, chunk, Buf::new(base, (end - base) as usize, arena.clone())),
                    false => Err(anyhow::anyhow!("prefill buffer: {chunk} tokens needs {} MB, the arena's free end holds {} MB", need >> 20, avail >> 20)),
                };
                let (scratch, built) = match scratch {
                    Ok(s) => (s, true),
                    Err(e) => match prev {
                        None => return Err(e).with_context(|| format!("prefill buffer of {chunk} tokens")),
                        Some(old) => {
                            let want = prefill::Scratch::slab_bytes(q.m, old);
                            let (pools_end, moved) = match cache.reclaim(q.m, &*q.gpu, crate::gpu_arena::ReclamationTarget::BelowAddress(end.saturating_sub(want as u64) & !15), &mut q.ledger) {
                                Ok(v) => v,
                                Err(e2) => { let _ = q.gpu.graph_clear(); return Err(e2) }
                            };
                            if moved { q.gpu.graph_clear()?; }
                            let avail = (end - pools_end) as usize;
                            let min = q.pf_auto.map_or(old, |a| a.min);
                            let old = if avail >= want { old } else { prefill::Scratch::fit_chunk(q.m, avail, min, old) };
                            let want = prefill::Scratch::slab_bytes(q.m, old);
                            let base = end.saturating_sub(want as u64) & !15;
                            if pools_end > base {
                                return Err(e).with_context(|| format!("prefill buffer of {old} tokens: the pools cover the slab"));
                            }
                            match prefill::Scratch::with_slab(q.m, &*q.gpu, old, Buf::new(base, (end - base) as usize, arena.clone())) {
                                Ok(s) => { crate::say!("prefill buffer: {e:#}; back to the {old} token buffer"); (s, false) }
                                Err(e2) => return Err(e2).with_context(|| format!("prefill buffer of {old} tokens")),
                            }
                        }
                    }
                };
                applied &= built;
                q.ledger.set_category(crate::gpu_arena::BudgetCategory::PrefillScratch, scratch.bytes());
                let res = cache.budget_reservation(0)?;
                q.ledger.commit_expert_cache(res.target_bytes, res.metadata_bytes, res.segment_slack_bytes, res.strategy);
                crate::detail!("{}", q.ledger.detail_summary());
                q.pf = Some(scratch);
                q.gpu.graph_clear()?;
                if built {
                    crate::say!("prefill buffer: {chunk} tokens, {} MB at {:#x}; expert slots {}; VRAM {} MB free ({:.0} ms)",
                        need >> 20, base, cache.slots(), q.gpu.mem_info()?.0 >> 20,
                        t0.elapsed().as_secs_f64() * 1e3);
                }
                part = q.next.as_deref_mut();
                continue;
            }
            q.gpu.sync_freed()?;
            let prev = q.pf.take().map(|p| p.chunk);
            q.gpu.sync_freed()?;
            let slots0 = q.cache.as_ref().map_or(0, |c| c.slots());
            let before = q.cache.as_ref().map_or(0, |c| c.slot_bytes_total());
            let protected = q.gpu.kv_quota_protected();
            let mut budget = (before + q.gpu.mem_info()?.0).saturating_sub(q.vram_margin)
                .saturating_sub(prefill::Scratch::bytes_for(q.m, chunk)).saturating_sub(protected);
            let mut scratch = None;
            let mut err = None;
            for attempt in 0..2 {
                if let Some(cache) = q.cache.as_mut() {
                    finish_cache_update(&*q.gpu, cache.resize_accounted(q.m, &*q.gpu, budget, &mut q.ledger))?;
                }
                q.gpu.sync_freed()?;
                match prefill::Scratch::new(q.m, &*q.gpu, chunk) {
                    Ok(s) => { scratch = Some(s); break }
                    Err(e) if attempt == 0 && q.cache.is_some() => {
                        crate::say!("prefill buffer of {chunk} tokens: {e:#}; giving the expert cache {} MB back to try again", budget / 4 >> 20);
                        budget -= budget / 4;
                    }
                    Err(e) => { err = Some(e); break }
                }
            }
            let Some(s) = scratch else {
                let e = err.unwrap_or_else(|| anyhow::anyhow!("prefill buffer of {chunk} tokens: no VRAM left after four tries"));
                if let Some(old) = prev {
                    if let Ok(s) = prefill::Scratch::new(q.m, &*q.gpu, old) {
                        crate::say!("prefill buffer: {e:#}; back to the {old} token buffer");
                        q.pf = Some(s);
                        applied = false;
                        part = q.next.as_deref_mut();
                        continue;
                    }
                }
                return Err(e).with_context(|| format!("prefill buffer of {chunk} tokens"));
            };
            q.pf = Some(s);
            q.gpu.graph_clear()?;
            crate::say!("prefill buffer: {chunk} tokens, {} MB; expert slots {slots0} -> {}; {} MB of VRAM free ({:.0} ms)",
                prefill::Scratch::bytes_for(q.m, chunk) >> 20, q.cache.as_ref().map_or(0, |c| c.slots()),
                q.gpu.mem_info()?.0 >> 20, t0.elapsed().as_secs_f64() * 1e3);
            part = q.next.as_deref_mut();
        }
        Ok(applied)
    }

    pub(super) fn pf_grow(&mut self, tokens: usize) -> anyhow::Result<()> {
        let Some((min, max)) = self.pf_chunk_bounds() else { return Ok(()) };
        if self.pf_missing() || tokens <= self.pf_chunk_min() { return Ok(()) }
        let max = max.max(1);
        let passes = tokens.div_ceil(max).max(1);
        let want = tokens.div_ceil(passes).next_multiple_of(256).min(max);
        let mut cand = want.max(min);
        loop {
            match self.pf_set(cand) {
                Ok(true) => return Ok(()),
                Ok(false) if cand > min => {
                    let next = ((cand / 2) / 256 * 256).max(min);
                    if next >= cand { return Ok(()) }
                    crate::say!("prefill buffer: {cand} tokens did not fit, trying {next}");
                    cand = next;
                }
                Ok(false) => return Ok(()),
                Err(e) if cand > min => {
                    let next = ((cand / 2) / 256 * 256).max(min);
                    if next >= cand { return Err(e) }
                    crate::say!("prefill buffer: {e:#}; trying {next} tokens");
                    cand = next;
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Give the VRAM the prompt's buffer took back to the pools. True when that happened, i.e. when there are slots
    /// for `adapt_experts` to place into; the pools already had them when the chunk never left the resting size.
    pub fn pf_end(&mut self) -> anyhow::Result<bool> {
        self.check_reload()?;
        let Some((min, _)) = self.pf_chunk_bounds() else { return Ok(false) };
        let mut big = false;
        let mut part = Some(&*self);
        while let Some(q) = part {
            if q.pf.as_ref().map_or(true, |p| p.chunk > min) { big = true; }
            part = q.next.as_deref();
        }
        if !big { return Ok(false) }
        let applied = self.pf_set(min)?;
        if !applied {
            crate::say!("prefill buffer: the {} token buffer does not fit back; the pools stay as they are", min);
        }
        Ok(applied)
    }

    /// Temporarily shrink GPU 0's expert cache so at least `need` bytes of VRAM are free while `f` runs (e.g.
    /// vision encoding when `--vram-margin 0` left GPU 0 full), then grow the cache back to its previous budget.
    pub fn with_vram_room<T>(&mut self, need: usize, f: impl FnOnce() -> anyhow::Result<T>) -> anyhow::Result<T> {
        self.check_reload()?;
        ensure!(self.stream.is_none(), "with_vram_room is not supported with dense layer streaming");
        let protected = self.gpu.kv_quota_protected();
        let Some(cache) = self.cache.as_mut().filter(|_| need > 0) else { return f(); };
        self.gpu.sync_freed()?;
        let free = self.gpu.mem_info()?.0;
        let need_total = need.saturating_add(protected);
        let prev_budget = cache.slot_bytes_total();
        crate::detail!("vision VRAM before encode (bytes): need {need}, free {free}, expert pool {prev_budget}, margin {}", self.vram_margin);
        if free >= need_total { return f(); }
        let want = (prev_budget + free).saturating_sub(need_total);
        let shrunk = match cache.resize_accounted(self.m, &*self.gpu, want, &mut self.ledger) {
            Ok(changed) => changed,
            Err(e) => {
                let _ = self.gpu.graph_clear();
                return Err(e);
            }
        };
        if !shrunk {
            crate::detail!("vision expert pool unchanged (bytes): target {want}, actual {}", cache.slot_bytes_total());
            return f();
        }
        crate::detail!("vision expert pool after shrink (bytes): target {want}, actual {}", cache.slot_bytes_total());
        let ready = self.gpu.graph_clear().and_then(|_| self.gpu.sync_freed());
        after_cache_shrink(ready, f, || {
            let cur_budget = cache.slot_bytes_total();
            self.gpu.sync_freed()?;
            let free = self.gpu.mem_info()?.0;
            let target = (cur_budget + free)
                .saturating_sub(self.vram_margin.saturating_add(protected))
                .min(prev_budget);
            let restore_res = match cache.resize_accounted(self.m, &*self.gpu, target, &mut self.ledger) {
                Ok(changed) => Ok(changed),
                Err(e) => {
                    crate::detail!("vision expert pool restore failed at {target} bytes: {e:#}");
                    // Target growth failed (e.g. VRAM taken elsewhere); recover the smaller valid pool size
                    // (or 1-slot floor) so the cache is never left with empty pools.
                    cache.resize_accounted(self.m, &*self.gpu, cur_budget, &mut self.ledger)
                        .or_else(|_| cache.resize_accounted(self.m, &*self.gpu, 0, &mut self.ledger))
                        .map(|_| true)
                        .map_err(|r| anyhow::anyhow!("restoring expert cache failed ({r:#}) after {e:#}"))
                }
            };
            crate::detail!("vision expert pool restore (bytes): free before {free}, target {target}, actual {}", cache.slot_bytes_total());
            if finish_cache_update(&*self.gpu, restore_res)? {
                self.gpu.sync_freed()?;
            }
            Ok(())
        })
    }

    /// Number of prefix rows `prefill_image_with` would reuse from the saved, stashed or parked states for `tokens`
    /// and `keep`, without mutating any state. Lets callers skip encoding images whose rows are already cached.
    ///
    /// A lower bound, never an over-estimate: `image_reuse_keys` asks nothing of a prompt with the draft head
    /// present, and a windowed slot's rows are not positions, so both report nothing here while `cache_begin` (which
    /// takes the head aside, and resets a window) may still find a state. Encoding an image this misses is wasteful,
    /// skipping one it claims is not: the fit predicate below is the same one `cache_begin` selects with.
    pub fn cached_image_prefix(&mut self, tokens: &[u32], keep: usize) -> usize {
        let t = self.tail();
        let keys = image_reuse_keys(tokens, keep, t.mtp.is_some() || t.dflash.is_some());
        // As `cache_begin`: a slot whose K/V slid starts over.
        if keys.is_empty() || self.windowed(self.cur) { return 0; }
        let (hit, scope) = (self.saved_ids.len(), self.request_scope());
        let stashed = self.sys().filter(|c| c.scope == scope)
            .map_or(0, |c| if keys.starts_with(&c.ids) { c.n() } else { 0 });
        let extends = hit > 0 && hit >= stashed && self.saved_scope == scope && keys.starts_with(&self.saved_ids);
        let ckn = self.checkpoints.iter()
            .filter(|c| !c.sys && c.scope == scope && keys.starts_with(&c.ids))
            .map(Checkpoint::n).max().unwrap_or(0);
        let local = if extends { hit.max(stashed).max(ckn) } else { stashed.max(ckn) };
        let best = self.parked.best_prefix(&scope, &keys, |p| self.parked_fits(p))
            .filter(|&(n, _)| n > local);
        if let Some((n, handle)) = best {
            self.parked.touch(handle);
            n
        } else if local > 0 { local } else { 0 }
    }

    /// Whether an image-preservation boundary matches `owner`, `conversation` and the requested control-vector state.
    fn preservation_matches(&self, scope: &Scope, owner: u64, conversation: Option<&str>, cvec: bool) -> bool {
        scope.owner == owner && scope.conversation.as_deref() == conversation && scope.cvec == cvec
    }

    /// The part that computes the logits.
    fn tail(&self) -> &GpuModel<'a> { self.parts().last().unwrap() }
    /// `tail`, which also holds the MTP draft head.
    fn tail_mut(&mut self) -> &mut GpuModel<'a> {
        let mut p = self;
        while p.next.is_some() { p = p.next.as_deref_mut().unwrap(); }
        p
    }

    /// Run the forward of `nt` tokens (input in `x`, per-token values in `step_buf`) through this part and the
    /// parts after it. The last part's forward is left running, as `run` leaves it.
    fn pass(&mut self, nt: usize) -> anyhow::Result<()> {
        let t0 = std::time::Instant::now();
        // Paged KV: this ubatch's placement (the written cells' pages resident for every layer, victims written back,
        // saved pages reloaded); each paged layer streams its own attended pages + uploads its own table in `run`.
        if self.kvrt.is_some() { self.kv_stream_ubatch(self.pos, nt)?; }
        self.run(nt)?;
        if self.next.is_none() { return Ok(()); }
        self.gpu.sync()?;
        let t1 = std::time::Instant::now();
        self.finish(nt, gq_min(self.pos, nt), None)?;
        let c = &self.m.cfg;
        let xs = self.gpu.get::<f32>(&self.x, 0, nt * c.hc_n.max(1) * c.n_embd)?;
        let pe = match self.bufs.get("emb") { Some(e) => self.gpu.get::<f32>(e, 0, nt * c.n_embd)?, None => vec![] };
        let nx = self.next.as_deref_mut().unwrap();
        nx.gpu.put(&xs, &nx.x, 0)?;
        if !pe.is_empty() { nx.gpu.put(&pe, &nx.bufs["emb"], 0)?; }
        let seq = nx.begin_seq();
        let steps: Vec<i32> = (0..nt).flat_map(|t| [(nx.pos + t) as i32, seq as i32]).collect();
        nx.gpu.put(&steps, &nx.step_buf, 0)?;
        nx.rope_offset = self.rope_offset;
        nx.mrope = self.mrope;
        if self.mrope { nx.gpu.put(&self.gpu.get::<i32>(&self.mrope_buf, 0, 8)?, &nx.mrope_buf, 0)?; }
        nx.gpu.put(&(0..nt).flat_map(|t| [(nx.pos + t) as i32 + nx.rope_offset, seq as i32]).collect::<Vec<_>>(), &nx.rope_buf, 0)?;
        self.split_time.0 += t1 - t0;
        self.split_time.1 += t1.elapsed();
        nx.pass(nt)
    }

    /// Put the embeddings of `tokens` into `x` (repeated per hyper-connection stream) and their PLE input into "emb".
    fn put_embed(&mut self, tokens: &[u32]) -> anyhow::Result<()> {
        let hc = self.m.cfg.hc_n.max(1);
        let mut emb: Vec<f32> = tokens.iter().flat_map(|&t| self.m.embed(t).repeat(hc)).collect();
        for r in &mut self.rpc { r.step(self.pos, tokens.len(), &mut emb)?; }
        self.gpu.put(&emb, &self.x, 0)?;
        if self.ple_ring.is_some() {
            self.ple_undo = (self.ple_prev, tokens.to_vec());
            let pe = self.m.ple_batch(&mut self.ple_prev, tokens);
            self.gpu.put(&pe, &self.bufs["emb"], 0)?;
        }
        self.note_short_tokens(tokens);
        Ok(())
    }

    fn decode_head_buffer(&self) -> &'static str {
        if self.tail().hada.is_some() && self.m.cfg.hadamard.as_ref().is_some_and(|r| r.dense) { "hr" } else { "h" }
    }

    /// The last n_embd floats fed to the output projection, before activation quantization.
    /// Call immediately after a successful nonempty step, verify or prefill on a single sequence
    /// without drafts or prompt caching. Other operations can reuse the scratch buffer.
    pub fn last_head_input(&self) -> anyhow::Result<Vec<f32>> {
        self.check_reload()?;
        let (name, row) = self.last_head.context("no head input available")?;
        let t = self.tail();
        let ne = self.m.cfg.n_embd;
        t.gpu.get::<f32>(&t.bufs[name], row * ne, ne)
    }

    /// Like `verify`, also returning one projection input per token in the same order.
    /// The batch size is limited by `tmax()`.
    #[allow(clippy::type_complexity)]
    pub fn verify_with_head_inputs(&mut self, tokens: &[u32]) -> anyhow::Result<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
        let logits = self.verify(tokens)?;
        let t = self.tail();
        let ne = self.m.cfg.n_embd;
        let inputs = t.gpu.get::<f32>(&t.bufs[self.decode_head_buffer()], 0, tokens.len() * ne)?;
        Ok((logits, inputs.chunks_exact(ne).map(|row| row.to_vec()).collect()))
    }

    /// One ubatch's paged KV placement: the sync lands the previous ubatch's attention (a layer's ring slot must not
    /// be refilled while it still reads), `place` makes the written cells' pages resident — the one residency every
    /// layer shares — and the evicted victims' KV writes back pool->host + the re-promoted saved pages load host->pool
    /// before any layer's stream-in reads the host store. The layers' attended pages stream per layer, just before each
    /// layer's attention (`paged_table_for`), since a QSA layer's selection is not known until its turn in the loop.
    fn kv_stream_ubatch(&mut self, pos0: usize, nt: usize) -> anyhow::Result<()> {
        self.gpu.sync()?;
        let written: Vec<usize> = (pos0..pos0 + nt).collect();
        let debug = std::env::var_os("STRATA_KV_DEBUG").is_some();
        let rt = self.kvrt.as_mut().unwrap();
        // A ubatch of decode size (a token, or a short batch) lifts the resident cap to the decode budget: its
        // layers promote attended cold pages into the extra slots; a prefill chunk keeps the prefill cap and demotes
        // the warm-up pages back.
        let (victims, reloades) = rt.place(&written, nt <= crate::kv_stream::DECODE_MAX_TOKENS)?;
        rt.write_back(self.gpu.as_ref(), &victims)?;
        rt.load_page(self.gpu.as_ref(), &reloades)?;
        if debug { crate::say!("kvdbg ubatch {pos0}+{nt}: victims {victims:?} reloads {reloades:?}"); }
        Ok(())
    }

    /// One paged layer's streaming coordination, just before its attention: stream the layer's attended non-resident
    /// pages host->device into the shared ring slot, upload its page table to its own buffer, and return that buffer's
    /// address (the layer's `kv_store_paged` + attention read it). `attended` = the layer's selected cells (QSA), all
    /// cells so far (dense attention), plus whatever the caller adds (the written cells, the window tail). `n_kv` sizes
    /// the table.
    fn paged_table_for(&self, pl: usize, attended: &[usize], n_kv: usize) -> anyhow::Result<u64> {
        let table = self.kvrt.as_ref().unwrap().layer_table(self.gpu.as_ref(), pl, attended, n_kv)?;
        self.gpu.put(&table, &self.ptables[pl], 0)?;
        Ok(self.ptables[pl].addr())
    }

    /// Run one token; returns logits over the vocabulary.
    pub fn step(&mut self, token: u32) -> anyhow::Result<Vec<f32>> {
        self.ensure_expert_caches_available()?;
        self.check_stream_ready()?;
        self.stream_operation(|model| model.step_inner(token))
    }

    fn step_inner(&mut self, token: u32) -> anyhow::Result<Vec<f32>> {
        if self.pos >= self.ctx { bail!("context full ({} tokens; raise --ctx)", self.ctx); }
        self.kv_room(1)?;
        self.dflash_commit_ctx()?;
        // A plain step does not write DeltaNet snapshots: the last verify's are no longer a valid rewind point.
        self.snap_nt = 0;
        let prof = std::env::var_os("STRATA_VK_PROF").is_some();
        let t0 = prof.then(std::time::Instant::now);
        let seq = self.begin_seq();
        self.put_embed(&[token])?;
        self.gpu.put(&[self.kv_row(self.pos) as i32, seq as i32], &self.step_buf, 0)?;
        self.gpu.put(&[self.pos as i32 + self.rope_offset, seq as i32], &self.rope_buf, 0)?;
        let t1 = prof.then(std::time::Instant::now);
        self.pass(1)?;
        let t2 = prof.then(std::time::Instant::now);
        let t = self.tail();
        #[cfg(test)]
        self.inject_stream_fault(StreamFault::ReadLogits)?;
        let mut logits = t.gpu.get::<f32>(&t.logits, 0, self.m.cfg.n_vocab)?;
        if t.finish(1, gq_min(self.pos, 1), None)? { logits = t.gpu.get::<f32>(&t.logits, 0, self.m.cfg.n_vocab)?; }
        let t3 = prof.then(std::time::Instant::now);
        self.after_forward(1)?;
        self.history_push_all(&[token]);
        self.last_head = Some((self.decode_head_buffer(), 0));
        if let (Some(t0), Some(t1), Some(t2), Some(t3)) = (t0, t1, t2, t3) {
            let t4 = std::time::Instant::now();
            crate::say!("step_prof pos={}: embed_htod={:.1}us pass_submit={:.1}us gpu_wait_dtoh={:.1}us after_experts={:.1}us total={:.1}us",
                self.pos, (t1 - t0).as_secs_f64() * 1e6, (t2 - t1).as_secs_f64() * 1e6, (t3 - t2).as_secs_f64() * 1e6, (t4 - t3).as_secs_f64() * 1e6, (t4 - t0).as_secs_f64() * 1e6);
        }
        if self.tail().mtp.is_some() { self.stash_draft_rows(0)?; }
        Ok(logits)
    }

    /// `step` that returns the greedy next token (argmax of the logits, first on ties) instead of the logits.
    pub fn step_greedy(&mut self, token: u32) -> anyhow::Result<u32> {
        let next = self.verify_greedy(&[token], |_| 0)?.1;
        if self.tail().mtp.is_some() { self.stash_draft_rows(0)?; }
        Ok(next)
    }

    /// Run up to `TMAX` tokens at positions pos.. in one forward (each weight read once); returns logits per token.
    /// Hidden state t stays in row t of `x` (see `mtp_draft`).
    pub fn verify(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<Vec<f32>>> {
        self.check_stream_ready()?;
        self.stream_operation(|model| model.verify_inner(tokens))
    }

    fn verify_inner(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<Vec<f32>>> {
        let nvoc = self.m.cfg.n_vocab;
        let logits = self.verify_flat(tokens)?;
        self.last_head = Some((self.decode_head_buffer(), tokens.len() - 1));
        Ok(logits.chunks(nvoc).map(|c| c.to_vec()).collect())
    }

    /// Flat version of `verify`: single contiguous `tokens.len() * n_vocab` buffer with zero per-row copy.
    fn verify_flat(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<f32>> {
        let nvoc = self.m.cfg.n_vocab;
        self.verify_run(tokens)?;
        let t = self.tail();
        #[cfg(test)]
        self.inject_stream_fault(StreamFault::ReadLogits)?;
        let mut logits = t.gpu.get::<f32>(&t.logits, 0, tokens.len() * nvoc)?;
        if t.finish(tokens.len(), gq_min(self.pos, tokens.len()), None)? { logits = t.gpu.get::<f32>(&t.logits, 0, tokens.len() * nvoc)?; }
        self.after_forward(tokens.len())?;
        self.history_push_all(tokens);
        Ok(logits)
    }

    /// Verify sampled (`smp.temp > 0`) speculative `toks = [t, d_1..d_m]` using:
    /// 1) GPU `topk_rows` (1 KB D2H instead of 4-6 MB D2H) when `smp.can_use_topk(32)`;
    /// 2) Zero-clone `verify_flat` + in-place `pick_mut`/`accept_mut` fallback otherwise.
    fn verify_spec_sampled(&mut self, toks: &[u32], smp: &mut Sampler) -> anyhow::Result<(usize, u32)> {
        let (m, nvoc) = (toks.len() - 1, self.m.cfg.n_vocab);
        const K_GPU: usize = 32;
        if smp.can_use_topk(K_GPU) && std::env::var_os("STRATA_NO_GPU_TOPK").is_none() {
            self.verify_run(toks)?;
            let t = self.tail();
            let mut tk = t.gpu.topk_rows(t.logits.addr(), nvoc, toks.len(), K_GPU)?;
            // Without a top-k nothing has waited for the step yet, and `finish` and `after_forward` read what it wrote.
            if tk.is_none() { t.gpu.sync()?; }
            if t.finish(toks.len(), gq_min(self.pos, toks.len()), None)? {
                tk = t.gpu.topk_rows(t.logits.addr(), nvoc, toks.len(), K_GPU)?;
            }
            self.after_forward(toks.len())?;
            self.history_push_all(toks);
            if let Some(tk) = tk {
                let mut n = 0;
                loop {
                    let row_tk = &tk[n * K_GPU..(n + 1) * K_GPU];
                    if n == m {
                        if let Some(x) = smp.pick_topk(row_tk)? { return Ok((n, x as u32)); }
                        let mut row = self.tail().gpu.get::<f32>(&self.tail().logits, n * nvoc, nvoc)?;
                        return Ok((n, smp.pick_mut(&mut row)? as u32));
                    }
                    match smp.accept_topk(row_tk, toks[n + 1] as usize)? {
                        Some(None) => n += 1,
                        Some(Some(x)) => return Ok((n, x as u32)),
                        None => {
                            let mut row = self.tail().gpu.get::<f32>(&self.tail().logits, n * nvoc, nvoc)?;
                            match smp.accept_mut(&mut row, toks[n + 1] as usize)? {
                                None => n += 1,
                                Some(x) => return Ok((n, x as u32)),
                            }
                        }
                    }
                }
            }
            let mut l = self.tail().gpu.get::<f32>(&self.tail().logits, 0, toks.len() * nvoc)?;
            let mut n = 0;
            loop {
                let row = &mut l[n * nvoc..(n + 1) * nvoc];
                if n == m { return Ok((n, smp.pick_mut(row)? as u32)); }
                match smp.accept_mut(row, toks[n + 1] as usize)? { None => n += 1, Some(x) => return Ok((n, x as u32)) }
            }
        }
        let mut l = self.verify_flat(toks)?;
        let mut n = 0;
        loop {
            let row = &mut l[n * nvoc..(n + 1) * nvoc];
            if n == m { return Ok((n, smp.pick_mut(row)? as u32)); }
            match smp.accept_mut(row, toks[n + 1] as usize)? { None => n += 1, Some(x) => return Ok((n, x as u32)) }
        }
    }

    /// Single-token sampled step (`smp.temp > 0`) using GPU `topk_rows` when eligible.
    fn step_sampled(&mut self, t: u32, smp: &mut Sampler) -> anyhow::Result<u32> {
        Ok(self.verify_spec_sampled(&[t], smp)?.1)
    }

    /// `verify` for greedy speculation: `keep` gets the argmax of every row; returns its row n and that row's argmax.
    fn verify_greedy(&mut self, tokens: &[u32], keep: impl FnOnce(&[u32]) -> usize) -> anyhow::Result<(usize, u32)> {
        self.check_reload()?;
        // A growing K/V grows here too (a long greedy decode passes the cap the prompt reserved).
        let (nt, nvoc) = (tokens.len(), self.m.cfg.n_vocab);
        // This batch's DeltaNet snapshots can rewind a tail that the client's tokenization lost (see `slot_live_match`).
        (self.snap_start, self.snap_nt) = (self.pos, nt);
        if self.pos + nt > self.ctx { bail!("context full ({} tokens; raise --ctx)", self.ctx); }
        self.kv_room(nt)?;
        self.dflash_commit_ctx()?;
        let prof = std::env::var_os("STRATA_VK_PROF").is_some();
        let t0 = prof.then(std::time::Instant::now);
        let seq = self.begin_seq();
        self.put_embed(tokens)?;
        let steps: Vec<i32> = (0..nt).flat_map(|t| [self.kv_row(self.pos + t) as i32, seq as i32]).collect();
        let rope: Vec<i32> = (0..nt).flat_map(|t| [(self.pos + t) as i32 + self.rope_offset, seq as i32]).collect();
        self.gpu.put(&steps, &self.step_buf, 0)?;
        self.gpu.put(&rope, &self.rope_buf, 0)?;
        let t1 = prof.then(std::time::Instant::now);
        self.pass(nt)?;
        let t2 = prof.then(std::time::Instant::now);
        let t = self.tail();
        let g = &t.gpu;
        g.argmax_rows(t.logits.addr(), nvoc, nt, t.amax.addr())?;
        let mut am: Vec<u32> = g.get::<i32>(&t.amax, 0, nt)?.into_iter().map(|x| x as u32).collect();
        if t.finish(nt, gq_min(self.pos, nt), None)? {
            g.argmax_rows(t.logits.addr(), nvoc, nt, t.amax.addr())?;
            am = g.get::<i32>(&t.amax, 0, nt)?.into_iter().map(|x| x as u32).collect();
        }
        let n = keep(&am);
        let t3 = prof.then(std::time::Instant::now);
        self.after_forward(nt)?;
        self.history_push_all(tokens);
        if let (Some(t0), Some(t1), Some(t2), Some(t3)) = (t0, t1, t2, t3) {
            let t4 = std::time::Instant::now();
            crate::say!("greedy_prof pos={}: embed_htod={:.1}us pass_submit={:.1}us gpu_wait_dtoh={:.1}us after_experts={:.1}us total={:.1}us",
                self.pos, (t1 - t0).as_secs_f64() * 1e6, (t2 - t1).as_secs_f64() * 1e6, (t3 - t2).as_secs_f64() * 1e6, (t4 - t3).as_secs_f64() * 1e6, (t4 - t0).as_secs_f64() * 1e6);
        }
        Ok((n, am[n]))
    }

    /// Enqueue the forward of `verify` (no logits copy).
    fn verify_run(&mut self, tokens: &[u32]) -> anyhow::Result<()> {
        self.ensure_expert_caches_available()?;
        let nt = tokens.len();
        // This batch's DeltaNet snapshots can rewind a tail that the client's tokenization lost (see `slot_live_match`).
        (self.snap_start, self.snap_nt) = (self.pos, nt);
        if !(1..=self.tmax()).contains(&nt) { bail!("verify: {nt} tokens (1 to {})", self.tmax()); }
        if self.pos + nt > self.ctx { bail!("context full ({} tokens; raise --ctx)", self.ctx); }
        self.kv_room(nt)?;
        self.dflash_commit_ctx()?;
        let seq = self.begin_seq();
        self.put_embed(tokens)?;
        let steps: Vec<i32> = (0..nt).flat_map(|t| [self.kv_row(self.pos + t) as i32, seq as i32]).collect();
        let rope: Vec<i32> = (0..nt).flat_map(|t| [(self.pos + t) as i32 + self.rope_offset, seq as i32]).collect();
        self.gpu.put(&steps, &self.step_buf, 0)?;
        self.gpu.put(&rope, &self.rope_buf, 0)?;
        self.pass(nt)
    }

    /// Save the DeltaNet and conv states (KV needs no copy: rewinding `pos` is enough).
    pub fn save_state(&mut self) -> anyhow::Result<()> {
        self.check_stream_ready()?;
        self.stream_operation(|model| {
            model.save_state_inner()?;
            if let Some(stream) = &mut model.stream { stream.saved_valid = true; }
            Ok(())
        })
    }

    pub(super) fn save_state_inner(&mut self) -> anyhow::Result<()> {
        self.dflash_commit_ctx()?;
        self.saved_head = self.mtp.is_some() || self.dflash.is_some();
        let g = &self.gpu;
        if self.saved.is_empty() { self.saved = alloc_saved(&**g, &self.layers, self.seqs.len() > 1)?; }
        let mut it = self.saved.iter();
        for l in &self.layers {
            if let Mixer::Delta { conv, s, .. } = &l.mixer {
                let (conv, s) = (&conv[self.cur], &s[self.cur]);
                let (bc, bs) = it.next().unwrap();
                g.dtod(conv, 0, bc, 0, conv.len())?;
                g.dtod(s, 0, bs, 0, s.len())?;
            }
        }
        if let Some(h) = &self.mtp {
            let src = h.eagle.as_ref().map_or(&self.x, |e| &e.cur_g);
            g.dtod(src, 0, &h.saved_x, 0, h.saved_x.len())?;
        }
        if let Some(pr) = &self.ple_ring { let (r, sr) = &pr[self.cur]; g.dtod(r, 0, sr, 0, r.len())?; }
        if let Some(q) = &self.qsa { let (r, sr) = (&q.ring[self.cur], &q.saved[self.cur]); g.dtod(r, 0, sr, 0, r.len())?; }
        self.saved_ple_prev = self.ple_prev;
        self.saved_pos = self.pos;
        self.saved_ids.clear();
        for r in &mut self.rpc { r.send(rpc::SAVE_STATE, &[])?; }
        if let Some(n) = self.next.as_mut() { n.save_state()?; }
        Ok(())
    }

    /// After a reply to a `prefill_cached` prompt: make the state after prompt + `fed` (the tokens decode fed) the
    /// saved one, so the next turn, whose history holds the reply, does not prefill it again. The state saved at the
    /// end of the history moves to the host stash (its KV rows stay in place): a next prompt that renders the reply
    /// differently (reasoning dropped) restarts from there, as before. `row` is the hidden row of the last token fed
    /// (decode's `row`, which the next `spec_step` would read). `drop`: trailing tokens of `fed` the next history
    /// leaves out (templates trim the reply's trailing whitespace); when the last `spec_step` verified them, the state
    /// goes back to before them (`rollback`, as a rejected draft does), or to the state `mark_reply` saved there;
    /// else the whole reply is kept.
    pub fn keep_reply(&mut self, fed: &[u32], row: usize, drop: usize) -> anyhow::Result<()> {
        self.check_reload()?;
        let n = self.reply_base.len() + fed.len();
        if self.reply_base.is_empty() || fed.is_empty() || self.pos != n || self.windowed(self.cur) {
            crate::detail!("reply cache: not kept (prompt {}, fed {}, pos {})", self.reply_base.len(), fed.len(), self.pos);
            return Ok(());
        }
        // `row` > 0: the last `spec_step` / `hybrid_spec_step` verified `row` + 1 tokens and kept them, so its
        // snapshots hold the states inside it. A plain step (row 0) or non-MTP drafter leaves the reply whole.
        let (fed, row) = if drop > 0 && drop <= row && drop < fed.len() && !self.has_dflash()
            && !self.has_ext_draft() && self.tail().mtp.is_some() {
            let keep = row + 1 - drop;
            self.rollback(self.pos - row - 1, keep)?;
            self.tail_mut().mtp.as_mut().unwrap().pend.truncate(keep - 1);
            crate::detail!("reply cache: {drop} trailing tokens dropped");
            (&fed[..fed.len() - drop], keep - 1)
        } else if drop > 0 && drop < fed.len() && std::mem::take(&mut self.reply_mark) == n - drop
            && self.tail().mtp.as_ref().is_none_or(|h| h.pos + 1 >= n - drop) {
            // The whitespace began before the last `spec_step`: the state `mark_reply` saved before it. The draft
            // head's entries before it come from main rows (the step after the mark ran them).
            let mut ids = std::mem::take(&mut self.reply_base);
            ids.extend_from_slice(&fed[..fed.len() - drop]);
            crate::detail!("reply cache: kept {} tokens ({} of reply, {drop} trailing dropped)", ids.len(), fed.len() - drop);
            (self.saved_ids, self.saved_owner) = (ids, self.owner);
            self.set_saved_scope_all(&self.request_scope());
            self.reply_kept = true;
            return Ok(());
        } else { (fed, row) };
        // The draft head: the entries of the drafts accepted last (made from draft hidden states) are redone from
        // the main rows, and the saved row is the last token's, as `spec_step` would do next. A head that fell
        // behind (plain steps near the context end) keeps no reply: `restore_state` takes it as filled.
        let pos = self.pos;
        let t = self.tail_mut();
        if let Some(h) = t.mtp.as_mut() {
            let pend = std::mem::take(&mut h.pend);
            if !pend.is_empty() && pend.len() == row { let hid = t.row_ptr(0); t.mtp_run(&pend, hid, false)?; }
            if t.mtp.as_ref().unwrap().pos + 1 != pos {
                crate::detail!("reply cache: not kept (draft head behind)");
                return Ok(());
            }
        }
        self.save_reply_state(row)?;
        let mut ids = std::mem::take(&mut self.reply_base);
        ids.extend_from_slice(fed);
        crate::detail!("reply cache: kept {} tokens ({} of reply)", ids.len(), fed.len());
        (self.saved_ids, self.saved_owner) = (ids, self.owner);
        self.set_saved_scope_all(&self.request_scope());
        self.reply_kept = true;
        Ok(())
    }

    /// Inside a reply, before decode feeds a token that starts trailing whitespace (`fed` tokens of the reply fed,
    /// `row` the hidden row of the last): save the state here, as `keep_reply` would. A reply that ends in this
    /// whitespace keeps the state before it even when the last `spec_step` did not verify all of it.
    pub fn mark_reply(&mut self, fed: usize, row: usize) -> anyhow::Result<()> {
        self.check_reload()?;
        if self.reply_base.is_empty() || fed == 0 || self.pos != self.reply_base.len() + fed || self.windowed(self.cur)
            || (self.ngram.is_some() && self.tail().mtp.is_none()) || self.has_dflash() || self.has_ext_draft() { return Ok(()); }
        self.save_reply_state(row)?;
        self.reply_mark = self.pos;
        Ok(())
    }

    /// `save_state` inside a reply (`row`: the hidden row of the last token fed). The state saved at the end of the
    /// history moves to the host stash first.
    fn save_reply_state(&mut self, row: usize) -> anyhow::Result<()> {
        // The history before the reply belongs to the scope that produced the saved prompt: keep that scope on the
        // stash, so a next request from another conversation cannot reuse the reply's earlier rows.
        let scope = self.request_scope();
        if self.rpc.is_empty() && !self.saved_ids.is_empty() && self.saved_pos == self.saved_ids.len() && self.saved_scope == scope {
            let ids = self.saved_ids.clone();
            let saved_scope = self.saved_scope.clone();
            let parts = self.read_parts()?;
            self.set_sys(Checkpoint { ids, scope: saved_scope, sys: true, parts });
        }
        self.save_state()?;
        let t = self.tail();
        if let Some(h) = t.mtp.as_ref().filter(|_| row > 0) {
            let src = h.eagle.as_ref().map_or(&t.x, |e| &e.cur_g);
            t.gpu.dtod(src, 4 * row * t.row_width(), &h.saved_x, 0, h.saved_x.len())?;
        }
        Ok(())
    }

    /// The buffers `save_state` fills. With `include_head` false the draft head's saved row is left out, matching
    /// the head-aside snapshot shape an image prompt parks and restores.
    fn slot_with_head(&self, include_head: bool) -> Vec<&Buf> {
        let mut v: Vec<&Buf> = self.saved.iter().flat_map(|(c, s)| [c, s]).collect();
        if include_head { v.extend(self.mtp.as_ref().map(|h| &h.saved_x)); }
        v.extend(self.ple_ring.as_ref().map(|pr| &pr[self.cur].1));
        v.extend(self.qsa.as_ref().map(|q| &q.saved[self.cur]));
        v
    }

    /// The buffers `save_state` fills.
    fn slot(&self) -> Vec<&Buf> { self.slot_with_head(true) }

    /// The lengths of `slot`'s buffers. A model that has not saved a state yet has no `saved` buffers (`save_state`
    /// allocates them), so they count as `alloc_saved` will size them: a model just loaded then knows that a state
    /// read from a prompt cache file fits it, as it will once `unpark` has made the buffers.
    fn slot_lens(&self) -> Vec<usize> {
        saved_lens(&self.layers).flat_map(|(c, s)| [c, s])
            .chain(self.slot()[2 * self.saved.len()..].iter().map(|b| b.len())).collect()
    }

    /// The slot's `sys` checkpoint (see `Checkpoint`), if it has one.
    fn sys(&self) -> Option<&Checkpoint> { self.checkpoints.iter().find(|c| c.sys) }

    /// Make `c` the slot's `sys` checkpoint in place of the one it has.
    fn set_sys(&mut self, c: Checkpoint) {
        self.checkpoints.retain(|x| !x.sys);
        self.insert_checkpoint(c);
    }

    /// Put `c` among the slot's checkpoints, in position order.
    fn insert_checkpoint(&mut self, c: Checkpoint) {
        let n = c.n();
        let i = self.checkpoints.partition_point(|x| x.n() <= n);
        self.checkpoints.insert(i, c);
    }

    /// A host copy of every part's saved state (`slot`): its buffers with the position and the PLE tokens `save_state`
    /// recorded, one `CheckpointPart` per pipeline part.
    fn read_parts(&self) -> anyhow::Result<Vec<CheckpointPart>> {
        self.parts().map(|q| Ok(CheckpointPart {
            data: q.slot().iter().map(|b| q.gpu.get::<u8>(b, 0, b.len())).collect::<anyhow::Result<_>>()?,
            pos: q.saved_pos, ple_prev: q.saved_ple_prev,
        })).collect()
    }

    /// Enable context checkpoints while a prompt is prefilled: at most `n` per slot, at least `step` tokens apart
    /// (`--ctx-checkpoints`, `--checkpoint-min-step`). None under `--rpc` (a worker's state has no host copy) and
    /// none for a model without recurrent layers (its saved state is a position, which the K/V rows in place give).
    pub fn set_ctx_checkpoints(&mut self, n: usize, step: usize) {
        self.ck_step = step.max(1);
        self.ck_max = if n > 0 && !self.rpc.is_empty() {
            crate::say!("ctx-checkpoints: off, a worker's state has no host copy under --rpc");
            0
        } else if n > 0 && !self.has_delta() {
            crate::say!("ctx-checkpoints: off, the model has no recurrent layers to save");
            0
        } else { n };
        if self.ck_max == 0 { return; }
        if self.cache_ram == 0 {
            crate::say!("ctx-checkpoints {n}: --cache-ram is 0, none are taken");
        } else {
            crate::say!("ctx-checkpoints {n}: at most {n} per slot, {step_min} tokens apart, within --cache-ram (parked conversations take precedence)",
                step_min = self.ck_step);
        }
    }

    /// The bytes of one checkpoint at position `n`: every part's saved state and the tokens behind it.
    fn ck_bytes_at(&self, n: usize) -> usize {
        self.parts().map(|q| q.slot_lens().iter().sum::<usize>()).sum::<usize>() + 4 * n
    }

    /// Host memory of the parked conversations and of the context checkpoints of every slot, the `sys` entries not
    /// counted (a slot keeps them whatever `cache_ram` is, as it did before `--ctx-checkpoints`).
    fn host_states_bytes(&self) -> usize {
        self.parked.total_bytes() + self.all_checkpoint_bytes()
    }

    /// The context checkpoints of every slot, the `sys` entries not counted.
    fn all_checkpoint_bytes(&self) -> usize {
        self.seqs.iter().flat_map(|q| &q.checkpoints).chain(self.checkpoints.iter())
            .filter(|c| !c.sys).map(Checkpoint::bytes).sum()
    }

    /// Drop the oldest context checkpoint (the `sys` entry stays) and return the bytes it held.
    fn take_oldest_checkpoint(&mut self) -> Option<usize> {
        let i = self.checkpoints.iter().position(|c| !c.sys)?;
        Some(self.checkpoints.remove(i).bytes())
    }

    /// `take_oldest_checkpoint` of slot `s`, whichever is current.
    fn take_oldest_checkpoint_of(&mut self, s: usize) -> Option<usize> {
        if s == self.cur { return self.take_oldest_checkpoint(); }
        let i = self.seqs[s].checkpoints.iter().position(|c| !c.sys)?;
        Some(self.seqs[s].checkpoints.remove(i).bytes())
    }

    /// The oldest checkpoint to drop for a full share: the current slot's first, else the one of the slot that was
    /// made current least recently (an idle slot before one answering a request).
    fn take_oldest_checkpoint_anywhere(&mut self) -> Option<usize> {
        if let Some(b) = self.take_oldest_checkpoint() { return Some(b); }
        let s = (0..self.seqs.len()).filter(|&s| self.seqs[s].checkpoints.iter().any(|c| !c.sys))
            .min_by_key(|&s| self.slot_used.get(s).copied().unwrap_or(0))?;
        self.take_oldest_checkpoint_of(s)
    }

    /// A context checkpoint at this chunk boundary of the whole prompt when one is due: the slot's position reached
    /// `ck_next`. Taken before the chunk runs, so it is the state after the tokens before it.
    fn checkpoint_due(&mut self, prompt: &[u32]) -> anyhow::Result<()> {
        if self.ck_max == 0 || self.pos < self.ck_next || self.pos > prompt.len() { return Ok(()) }
        self.ck_next = (self.pos / self.ck_step + 1) * self.ck_step;
        self.checkpoint(&prompt[..self.pos])
    }

    /// Take a context checkpoint: the state after `ids` (the prompt up to the current position), as `stash` keeps the
    /// system prompt's, without the parked copy: `save_state`, then a host copy of every part's saved state. As after
    /// `stash`, the GPU saved state and `saved_ids` are this state's; the end of the prompt saves over them. A slot
    /// keeps at most `ck_max`, one per position (a new one supersedes the old), and all slots together stay within
    /// `cache_ram` together with the parked conversations: for a new one the oldest checkpoint goes, the current
    /// slot's first; without room for it, none is taken, as a parked conversation is never dropped for one.
    fn checkpoint(&mut self, ids: &[u32]) -> anyhow::Result<()> {
        let n = ids.len();
        let bytes = self.ck_bytes_at(n);
        let cap = self.cache_ram;
        let (mut dropped, mut total) = (0, self.host_states_bytes());
        while total + bytes > cap {
            match self.take_oldest_checkpoint_anywhere() { Some(b) => { total -= b; dropped += 1; } None => break }
        }
        if total + bytes > cap {
            crate::detail!("checkpoint: slot {} at {n} not taken: {bytes} B, {total} of {cap} B in use", self.cur);
            return Ok(())
        }
        while self.checkpoints.iter().filter(|c| !c.sys).count() >= self.ck_max {
            if self.take_oldest_checkpoint().is_some() { dropped += 1; }
        }
        let t0 = std::time::Instant::now();
        self.save_state()?;
        let parts = self.read_parts()?;
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let scope = self.request_scope();
        let mut p = Some(&mut *self);
        while let Some(q) = p {
            q.saved_ids = ids.to_vec();
            q.saved_owner = scope.owner;
            q.saved_scope = scope.clone();
            p = q.next.as_deref_mut();
        }
        self.checkpoints.retain(|c| c.sys || c.n() != n);
        self.insert_checkpoint(Checkpoint { ids: ids.to_vec(), scope, sys: false, parts });
        let k = self.checkpoints.iter().filter(|c| !c.sys).count();
        crate::detail!("checkpoint: slot {} at {n} ({} MiB in {ms:.1} ms, {k} of {}, {dropped} dropped)",
            self.cur, bytes as f64 / 1048576.0, self.ck_max);
        Ok(())
    }

    /// `save_state`, and keep a host copy of it as the state after `ids` (the system prompt). A slot with a sliding
    /// window stashes nothing, as `snapshot_saved` parks nothing: its K/V rows are not the positions of `ids`.
    pub fn stash(&mut self, ids: &[u32]) -> anyhow::Result<()> {
        self.check_stream_ready()?;
        self.stream_operation(|model| model.stash_inner(ids))
    }

    pub(super) fn stash_inner(&mut self, ids: &[u32]) -> anyhow::Result<()> {
        self.save_state_inner()?;
        if let Some(stream) = &mut self.stream { stream.saved_valid = true; }
        // ponytail: a worker's state has no host copy, so `--rpc` keeps no stash; the saved state is the prompt's.
        if !self.rpc.is_empty() {
            (self.saved_ids, self.saved_owner) = (ids.to_vec(), self.owner);
            self.checkpoints.retain(|c| !c.sys);
            return Ok(());
        }
        if self.windowed(self.cur) {
            crate::detail!("stash: a windowed slot {} keeps no stash", self.cur);
            self.checkpoints.retain(|c| !c.sys);
            return Ok(());
        }
        let scope = self.request_scope();
        let parts = self.read_parts()?;
        let mut p = Some(&mut *self);
        while let Some(q) = p {
            q.saved_ids = ids.to_vec();
            q.saved_owner = scope.owner;
            q.saved_scope = scope.clone();
            q.live_scope = scope.clone();
            q.live_blocked = false;
            p = q.next.as_deref_mut();
        }
        self.set_sys(Checkpoint { ids: ids.to_vec(), scope: scope.clone(), sys: true, parts });
        // Also keep it among the parked states: the per-slot stash holds one system prompt, a caller that alternates
        // two would otherwise read each from scratch.
        if let Some(mut pk) = self.snapshot_saved(self.cache_ram)? {
            pk.sys = true;
            self.insert_parked(pk);
        }
        Ok(())
    }

    /// The KV caches of the attention layers (and of the draft head/DFlash when `include_head`) and their QSA pooled
    /// keys, whose rows are positions, each with the positions it holds. `include_head == false` yields the buffer
    /// shape a snapshot has with the drafters set aside.
    fn kv_bufs_with_head(&self, include_head: bool) -> Vec<(&Buf, usize)> {
        let (rows, ctx) = (self.kv_rows(), self.ctx);
        let mut v = Vec::new();
        for l in self.layers.iter().chain(if include_head { self.mtp.as_ref().map(|h| &h.layer) } else { None }) {
            if let Mixer::Attn { kc, vc, qsa, .. } = &l.mixer {
                // A paged layer's KV lives in the pool: its contiguous caches are empty (kvrt gates the park).
                if kc.len() > self.cur && vc.len() > self.cur { v.push((&kc[self.cur], rows)); v.push((&vc[self.cur], rows)); }
                if let Some(a) = qsa { v.push((&a.pool[self.cur], ctx)); }
            }
        }
        if include_head {
            if let Some(df) = &self.dflash {
                for dl in &df.layers {
                    v.push((&dl.kc[self.cur], ctx));
                    v.push((&dl.vc[self.cur], ctx));
                }
            }
        }
        v
    }

    /// The KV caches of the attention layers (and of the draft head/DFlash) and their QSA pooled keys, whose rows are
    /// positions, each with the positions it holds.
    fn kv_bufs(&self) -> Vec<(&Buf, usize)> { self.kv_bufs_with_head(true) }

    /// Payload size of `kind`'s snapshot shape, or `None` when it cannot be parked (no stable saved boundary,
    /// windowed slot, or `--rpc`). This never copies GPU bytes, so a spill can reserve a bounded queue credit
    /// before deciding whether to snapshot an over-cap state.
    fn saved_snapshot_size_as(&self, include_head: bool) -> Option<usize> {
        let n = self.saved_ids.len();
        if n == 0 || self.saved_pos != n || self.windowed(self.cur) || !self.rpc.is_empty() {
            return None;
        }
        let mut size = 0usize;
        let mut p = Some(self);
        while let Some(q) = p {
            size = size.saturating_add(
                q.kv_bufs_with_head(include_head).iter().map(|(b, r)| b.len() / r * n).sum::<usize>()
                    + q.slot_with_head(include_head).iter().map(|b| b.len()).sum::<usize>(),
            );
            p = q.next.as_deref();
        }
        Some(size)
    }

    /// Payload size of the current saved state, or `None` when it cannot be parked (no stable saved boundary,
    /// windowed slot, or `--rpc`).
    fn saved_snapshot_size(&self) -> Option<usize> { self.saved_snapshot_size_as(true) }

    /// Original live token ids for the saved boundary: the first `saved_ids.len()` tokens of the live history,
    /// which keep the real image placeholder ids where `saved_ids` holds top-bit cache markers. Falls back to
    /// `saved_ids` when the live history is shorter or does not correspond to the saved keys.
    fn saved_history_prefix(&self) -> Vec<u32> {
        let n = self.saved_ids.len();
        match self.history.get(..n) {
            Some(live) if live.iter().zip(&self.saved_ids)
                .all(|(&h, &id)| h == id || id & (1 << 31) != 0) => live.to_vec(),
            _ => self.saved_ids.clone(),
        }
    }

    /// Snapshot the current saved GPU state into a host-memory `Parked` entry if it fits in `cap`, in the buffer
    /// shape selected by `include_head`. Headless snapshots are L2-only (`spill_meta = None`): an archive entry
    /// must match the draft-head-present shape of a later warm start.
    fn snapshot_saved_as(&self, cap: usize, include_head: bool) -> anyhow::Result<Option<Parked>> {
        let n = self.saved_ids.len();
        // A window's rows are not the positions of its ids; a worker's state has no host copy.
        if n == 0 || self.saved_pos != n || self.windowed(self.cur) || !self.rpc.is_empty() {
            crate::detail!("park: nothing to park ({} saved ids at position {}, windowed {})", n, self.saved_pos, self.windowed(self.cur));
            return Ok(None)
        }
        // The paged KV lives in the pool and the host store, not in the per-layer contiguous caches a parked state
        // snapshots and restores: under --kv-stream there is nothing coherent to park (multi-turn then re-prefills).
        if self.parts().any(|p| p.kvrt.is_some()) { return Ok(None) }
        let size = self.saved_snapshot_size_as(include_head).unwrap_or(0);
        if size > cap {
            crate::detail!("park: a {n}-token state needs {size} B, cache_ram is {cap} B: not parked");
            return Ok(None)
        }
        let mut parts = vec![];
        let mut p = Some(self);
        while let Some(q) = p {
            let g = &q.gpu;
            let slot = q.slot_with_head(include_head).iter().map(|b| g.get::<u8>(b, 0, b.len())).collect::<anyhow::Result<_>>()?;
            let kv = q.kv_bufs_with_head(include_head).iter().map(|(b, r)| g.get::<u8>(b, 0, b.len() / r * n)).collect::<anyhow::Result<_>>()?;
            parts.push(PartCopy { ple_prev: q.saved_ple_prev, rows: n, slot, kv });
            p = q.next.as_deref();
        }
        let history = self.saved_history_prefix();
        let mut pk = Parked::new(self.saved_ids.clone(), self.saved_scope.clone(), parts, false)
            .with_history(history);
        if include_head {
            pk.spill_meta = Some(SpillMeta { fingerprint: self.slot_fingerprint(), rope_offset: self.rope_offset });
        }
        debug_assert_eq!(pk.bytes(), size, "snapshot payload byte accounting");
        Ok(Some(pk))
    }

    /// Snapshot the current saved GPU state into a host-memory `Parked` entry if it fits in `cap`.
    fn snapshot_saved(&self, cap: usize) -> anyhow::Result<Option<Parked>> { self.snapshot_saved_as(cap, true) }

    /// Payload bytes of the saved state at `n` rows across every part (slot buffers plus KV rows).
    fn snapshot_bytes(&self, n: usize) -> usize {
        let mut size = 0;
        let mut p = Some(self);
        while let Some(q) = p {
            size += q.kv_bufs().iter().map(|(b, r)| b.len() / r * n).sum::<usize>()
                + q.slot().iter().map(|b| b.len()).sum::<usize>();
            p = q.next.as_deref();
        }
        size
    }

    /// Keep an image-origin saved state in the bounded L2 pool in its head-aside shape, so an image turn after a
    /// reset (draft head taken aside or back, idle-slot release, interleaved text turn) can restore its prefix.
    /// Only states whose last `save_state` ran with the draft head absent qualify (`saved_head == false`).
    fn preserve_image_saved_state(&mut self) -> anyhow::Result<bool> {
        let n = self.saved_ids.len();
        if n == 0 || self.saved_pos != n || self.windowed(self.cur) || !self.rpc.is_empty() || self.tail().saved_head {
            return Ok(false);
        }
        if self.cache_ram == 0 { return Ok(false); }
        let Some(size) = self.saved_snapshot_size_as(false) else { return Ok(false); };
        if size > self.cache_ram {
            crate::detail!("park: image state ({n} tokens) needs {size} B, cache_ram is {}: not parked", self.cache_ram);
            return Ok(false);
        }
        let Some(pk) = self.snapshot_saved_as(self.cache_ram, false)? else { return Ok(false); };
        let ok = self.insert_parked(pk);
        if ok {
            crate::detail!("park: preserved image-shifted saved prefix ({n} tokens) with the draft head aside");
        }
        Ok(ok)
    }

    /// Snapshot the saved state under `cache_ram`; an over-cap state never copies unless the spill queue reserved
    /// bounded byte credit for it first. Returns `None` when it was not parked in RAM (including a direct queue).
    fn snapshot_for_ram(&mut self) -> anyhow::Result<Option<Parked>> {
        if self.cache_ram == 0 {
            if self.saved_snapshot_size().is_some() {
                crate::detail!("park: cache_ram is 0; not parking");
            }
            return Ok(None);
        }
        let Some(size) = self.saved_snapshot_size() else {
            crate::detail!("park: nothing to park ({} saved ids at position {}, windowed {})",
                self.saved_ids.len(), self.saved_pos, self.windowed(self.cur));
            return Ok(None);
        };
        if size > self.cache_ram {
            self.try_spill_oversized_snapshot(size)?;
            return Ok(None);
        }
        self.snapshot_saved(self.cache_ram)
    }

    /// Attach or clear the server's asynchronous archive spill queue.
    pub fn set_parked_spill_sink(&mut self, sink: Option<std::sync::Arc<dyn ParkedSpillSink>>) {
        self.spill_sink = sink;
    }

    /// Associate or resolve an oversized (handle-less) S5c completion with the bounded image-source preservation
    /// record carrying that exact job id. A durable success marks the record committed (the first matching return
    /// admission then leases the exact entry via `lookup_exact_leased_conv`); a failure/cancellation drops the
    /// record so it can never be used as proof. Completions without a matching record keep the old logging only.
    fn note_oversized_spill_completion(&mut self, c: &SpillCompletion) {
        let Some(i) = self.image_preservations.iter().position(|p| p.pending_job == Some(c.job_id)) else {
            if !c.ok {
                crate::detail!("park spill: oversized state was not archived: {}", c.error.as_deref().unwrap_or("save failed"));
            }
            return;
        };
        let tokens = self.image_preservations[i].boundary.tokens.len();
        self.image_preservations[i].pending_job = None;
        if c.ok {
            self.image_preservations[i].committed = true;
            crate::detail!("image source: S5c job {} committed exact L3 boundary ({tokens} tokens)", c.job_id);
        } else {
            self.image_preservations.remove(i);
            crate::detail!("image source: S5c job {} did not commit; preservation dropped: {}",
                c.job_id, c.error.as_deref().unwrap_or("save failed"));
        }
    }

    /// The longest bounded image-source preservation record matching this text request's exact scope, model
    /// fingerprint and full saved-token prefix. Ties prefer a committed/leased record over a pending job.
    fn best_image_preservation_match_cvec(&self, owner: u64, conversation: Option<&str>, cvec: bool, tokens: &[u32], keep: usize)
        -> Option<usize>
    {
        let keep = keep.min(tokens.len());
        if keep == 0 || tokens.is_empty() { return None; }
        let fp = self.slot_fingerprint();
        self.image_preservations.iter().enumerate()
            .filter(|(_, p)| {
                p.boundary.fingerprint == fp
                    && p.boundary.rope_offset == 0
                    && self.preservation_matches(&p.boundary.scope, owner, conversation, cvec)
                    && !p.boundary.tokens.is_empty()
                    && p.boundary.tokens.len() <= keep
                    && tokens[..keep].starts_with(&p.boundary.tokens)
            })
            .max_by_key(|(_, p)| {
                let ready = p.pending_job.is_none()
                    && (p.committed || p.leased.as_ref().is_some_and(|(_, l)| l.is_live()));
                (p.boundary.tokens.len(), u8::from(ready))
            })
            .map(|(i, _)| i)
    }

    /// Whether a matching image-source preservation record is still waiting on its exact handle-less S5c spill.
    /// The scheduler defers such a returning chat (leaving it queued and serving other slots) instead of letting
    /// it prefill from scratch before the durable commit.
    pub fn image_preservation_pending_for(&self, owner: u64, conversation: Option<&str>, tokens: &[u32], keep: usize) -> bool {
        self.image_preservation_pending_for_cvec(owner, conversation, self.cvec_enabled(), tokens, keep)
    }

    /// [`Self::image_preservation_pending_for`] for an explicit control-vector setting.
    pub fn image_preservation_pending_for_cvec(&self, owner: u64, conversation: Option<&str>, cvec: bool, tokens: &[u32], keep: usize) -> bool {
        let Some(i) = self.best_image_preservation_match_cvec(owner, conversation, cvec, tokens, keep) else { return false };
        self.image_preservations[i].pending_job.is_some()
    }

    /// Take the matching committed/leased image-source preservation record for a returning text admission.
    /// Pending or mismatched records are left untouched; a stale lease (no longer live) fails closed and is dropped.
    pub fn take_image_preservation_restore(&mut self, owner: u64, conversation: Option<&str>, tokens: &[u32], keep: usize)
        -> Option<ImagePreservationRestore>
    {
        self.take_image_preservation_restore_cvec(owner, conversation, self.cvec_enabled(), tokens, keep)
    }

    /// [`Self::take_image_preservation_restore`] for an explicit control-vector setting.
    pub fn take_image_preservation_restore_cvec(&mut self, owner: u64, conversation: Option<&str>, cvec: bool, tokens: &[u32], keep: usize)
        -> Option<ImagePreservationRestore>
    {
        let i = self.best_image_preservation_match_cvec(owner, conversation, cvec, tokens, keep)?;
        if self.image_preservations[i].pending_job.is_some() { return None; }
        let stale_lease = self.image_preservations[i].leased.as_ref().is_some_and(|(_, l)| !l.is_live());
        if stale_lease {
            self.image_preservations.remove(i);
            return None;
        }
        if self.image_preservations[i].leased.is_none() && !self.image_preservations[i].committed {
            return None;
        }
        let rec = self.image_preservations.remove(i);
        match rec.leased {
            Some((entry, lease)) => Some(ImagePreservationRestore::Leased(entry, lease)),
            None => Some(ImagePreservationRestore::Committed {
                tokens: rec.boundary.tokens, fingerprint: rec.boundary.fingerprint,
            }),
        }
    }

    /// Number of bounded image-source preservation records currently held (pending jobs or live leases).
    pub fn image_preservation_count(&self) -> usize { self.image_preservations.len() }

    /// Drop any preservation record for an exact boundary (e.g. after it entered the active L2 pool).
    fn remove_image_preservation(&mut self, scope: &Scope, tokens: &[u32], fingerprint: u64) -> bool {
        let before = self.image_preservations.len();
        self.image_preservations.retain(|p| !(p.boundary.scope == *scope
            && p.boundary.tokens == tokens && p.boundary.fingerprint == fingerprint));
        self.image_preservations.len() != before
    }

    /// Add or refresh one bounded image-source preservation record. Re-inserting the exact boundary updates it in
    /// place; over the bound, the oldest record is superseded and its lease released by drop.
    fn add_image_preservation(&mut self, boundary: ImageBoundary, pending_job: Option<u64>, committed: bool,
                              leased: Option<(ArchiveEntry, Lease)>) {
        if let Some(p) = self.image_preservations.iter_mut().find(|p| {
            p.boundary.scope == boundary.scope && p.boundary.tokens == boundary.tokens
                && p.boundary.fingerprint == boundary.fingerprint && p.boundary.rope_offset == boundary.rope_offset
        }) {
            if pending_job.is_some() { p.pending_job = pending_job; }
            p.committed |= committed;
            if leased.is_some() { p.leased = leased; }
            return;
        }
        if self.image_preservations.len() >= IMAGE_PRESERVATION_MAX {
            let old = self.image_preservations.remove(0);
            crate::detail!("image source: superseding preserved boundary ({} tokens)", old.boundary.tokens.len());
        }
        self.image_preservations.push(ImagePreservation { boundary, pending_job, committed, leased });
    }

    /// Idempotent pre-image preservation helper (issue #234): capture the selected slot's stable, unshifted,
    /// non-windowed, non-RPC saved boundary before the image path resets it. Prefers the bounded L2 `ParkedPool`
    /// within `--cache-ram`; otherwise takes an exact committed format-2 L3 lease through the spill sink when one
    /// exists, or submits an oversized state to the bounded S5c queue as a handle-less job whose service
    /// identity is recorded here. Deduplicates by exact scope + full saved tokens so the scheduled image
    /// admission and the direct `prefill_image_body` entry never double-account. A full queue/disabled pool/
    /// mismatched entry is a miss and never claims an uncommitted L3 proof.
    pub fn preserve_image_source(&mut self, slot: usize) -> anyhow::Result<bool> {
        if self.kv_budget == 0 || slot >= self.seqs.len() { return Ok(false); }
        self.poll_spill_completions();
        let prev = self.cur;
        if slot != prev { self.use_slot(slot); }
        let result = (|| -> anyhow::Result<bool> {
            if !self.rpc.is_empty() || self.windowed(slot) || self.slot_shifted(slot)
                || self.tail().drafts_off.is_some() || self.saved_ids.is_empty()
                || self.saved_pos != self.saved_ids.len() || self.saved_ids.len() > self.ctx
            {
                crate::detail!("image source: slot {slot} has no stable unshifted saved boundary to preserve");
                return Ok(false);
            }
            let scope = self.saved_scope.clone();
            let tokens = self.saved_ids.clone();
            let fingerprint = self.slot_fingerprint();
            if self.parked.exact_active(&scope, &tokens, |p| self.parked_fits(p)).is_some() {
                self.remove_image_preservation(&scope, &tokens, fingerprint);
                return Ok(true);
            }
            if self.image_preservations.iter().any(|p| {
                p.boundary.scope == scope && p.boundary.tokens == tokens
                    && p.boundary.fingerprint == fingerprint && p.boundary.rope_offset == 0
            }) {
                return Ok(true);
            }
            let size = self.saved_snapshot_size();
            if let Some(size) = size && self.cache_ram > 0 && size <= self.cache_ram {
                if let Some(pk) = self.snapshot_saved(self.cache_ram)? && self.insert_parked(pk) {
                    crate::detail!("image source: slot {slot} saved prefix ({} tokens) preserved in L2 RAM", tokens.len());
                    return Ok(true);
                }
            }
            let sink = self.spill_sink.clone();
            if let Some((entry, lease)) = sink.as_ref().and_then(|s| {
                s.lease_exact(scope.owner, scope.conversation.as_deref(), &tokens, fingerprint)
            }) {
                let (id, n) = (entry.id.clone(), tokens.len());
                let boundary = ImageBoundary { scope, tokens, fingerprint, rope_offset: 0 };
                self.add_image_preservation(boundary, None, true, Some((entry, lease)));
                crate::detail!("image source: slot {slot} preserved by committed exact L3 entry {id} ({n} tokens)");
                return Ok(true);
            }
            if let Some(size) = size && self.cache_ram > 0 && size > self.cache_ram {
                if let Some(job_id) = self.try_spill_oversized_snapshot_job(size)? {
                    let n = tokens.len();
                    let boundary = ImageBoundary { scope, tokens, fingerprint, rope_offset: 0 };
                    self.add_image_preservation(boundary, Some(job_id), false, None);
                    crate::detail!("image source: slot {slot} oversized prefix ({n} tokens, {size} B) queued as S5c job {job_id}");
                    return Ok(true);
                }
            }
            crate::detail!("image source: slot {slot} saved prefix ({} tokens) was not preserved (cache_ram {})",
                tokens.len(), self.cache_ram);
            Ok(false)
        })();
        if slot != prev { self.use_slot(prev); }
        result
    }

    /// Apply completed spill jobs on the model thread: consume the matching L1 handle only on a durable commit,
    /// restore a failed/cancelled candidate to the L1 pool, and never touch the `strata_parked_cache_*` counters.
    pub fn poll_spill_completions(&mut self) {
        let Some(sink) = self.spill_sink.clone() else {
            self.deferred_spills.clear();
            return;
        };
        let mut results = sink.poll_completions();
        if !self.deferred_spills.is_empty() {
            results.append(&mut self.deferred_spills);
        }
        let mut deferred = Vec::new();
        for c in results {
            let Some(handle) = c.handle else {
                self.note_oversized_spill_completion(&c);
                continue;
            };
            if self.parked.pending_is_pinned(handle) {
                deferred.push(c);
                continue;
            }
            if self.pending_spills.get(&c.job_id).copied() != Some(handle) {
                continue;
            }
            self.pending_spills.remove(&c.job_id);
            if c.ok {
                let consumed = self.parked.remove_pending(handle).is_some();
                crate::detail!("park spill: archived parked state {handle} (consumed L1={consumed})");
            } else {
                let restored = self.parked.restore_pending(handle, self.cache_ram);
                crate::detail!("park spill: state {handle} not archived ({}){}",
                    c.error.as_deref().unwrap_or("save failed"),
                    if restored { "; returned to L1 cache_ram pool" } else { "; L1 entry already gone or does not fit" });
            }
        }
        self.deferred_spills = deferred;
    }

    /// Whether a parked entry has exact metadata/shape that can be represented in the v2 archive without guessing.
    fn spill_eligible(&self, p: &Parked) -> bool {
        if self.cache_ram == 0 || p.sys || p.ids.is_empty() || p.ids.len() > self.ctx || p.pinned { return false; }
        // Archive entries carry owner/conversation/metadata but no control-vector flag: never guess a cvec=true
        // state into the archive (it would restore as cvec=false and never match). It stays in L1 only.
        if p.scope.cvec { return false; }
        let Some(meta) = p.spill_meta else { return false };
        if meta.rope_offset != 0 || self.parts().any(|q| q.rope_offset != 0) { return false; }
        if meta.fingerprint != self.slot_fingerprint() { return false; }
        if !self.parked_fits(p) { return false; }
        // The v2 STRRSEG state header holds one PLE token pair for all parts; do not guess if split parts differ.
        let Some(first) = p.parts.first() else { return false };
        p.parts.iter().all(|part| part.ple_prev == first.ple_prev && part.rows == p.ids.len()
            && part.kv.iter().all(|kv| !kv.is_empty() && kv.len() % part.rows == 0))
    }

    fn spill_job_from(&self, p: &Parked, handle: Option<usize>) -> Option<ParkedSpillJob> {
        let meta = p.spill_meta?;
        if !self.spill_eligible(p) { return None; }
        Some(ParkedSpillJob {
            ids: p.ids.clone(), scope: p.scope.clone(), parts: p.parts.clone(),
            fingerprint: meta.fingerprint, rope_offset: meta.rope_offset, handle, bytes: p.bytes,
        })
    }

    /// Offer one LRU-evicted L1 entry to the archive spill queue without blocking. On acceptance the victim stays in
    /// the pool's pending map under its stable handle until commit; rejection drops it as an ordinary RAM eviction.
    fn offer_parked_spill(&mut self, victim: Parked) {
        if !self.spill_eligible(&victim) { return; }
        let Some(sink) = self.spill_sink.clone() else { return; };
        if !sink.accepting() { return; }
        let Some(reservation) = sink.reserve(victim.bytes) else {
            crate::detail!("park spill: queue full or over budget; state evicted as a RAM miss");
            return;
        };
        let Some(job) = self.spill_job_from(&victim, Some(victim.handle)) else {
            sink.release(reservation);
            return;
        };
        let handle = victim.handle;
        if sink.try_submit(job, reservation) {
            self.parked.pending_spill(victim);
            self.pending_spills.insert(reservation, handle);
        } else {
            crate::detail!("park spill: queue rejected the state; evicted as a RAM miss");
        }
    }

    /// Try to spill the current saved state without an L1 copy when it is larger than `cache_ram`. The queue byte
    /// credit is reserved before any GPU→host copy; without credit or exact metadata the state stays a RAM miss.
    /// Returns the S5c reservation/job id when the job was accepted.
    fn try_spill_oversized_snapshot_job(&mut self, size: usize) -> anyhow::Result<Option<u64>> {
        if self.cache_ram == 0 || self.tail().drafts_off.is_some() || self.rope_offset != 0
            || self.parts().any(|q| q.rope_offset != 0) || self.saved_ids.is_empty()
            || self.saved_ids.len() > self.ctx
        {
            crate::detail!("park: oversized state is not spill-eligible; RAM miss");
            return Ok(None);
        }
        let Some(sink) = self.spill_sink.clone() else { return Ok(None); };
        if !sink.accepting() { return Ok(None); }
        let Some(reservation) = sink.reserve(size) else {
            crate::detail!("park: oversized state needs {size} B; spill queue full, RAM miss");
            return Ok(None);
        };
        let pk = match self.snapshot_saved(size) {
            Ok(Some(pk)) => pk,
            Ok(None) => { sink.release(reservation); return Ok(None); }
            Err(e) => { sink.release(reservation); return Err(e); }
        };
        let Some(job) = self.spill_job_from(&pk, None) else {
            sink.release(reservation);
            return Ok(None);
        };
        let staged = sink.try_submit(job, reservation);
        crate::detail!("park: oversized state {} B {} for archive spill", size, if staged { "queued" } else { "rejected (RAM miss);" });
        Ok(staged.then_some(reservation))
    }

    /// Boolean wrapper retained for the existing parking paths.
    fn try_spill_oversized_snapshot(&mut self, size: usize) -> anyhow::Result<bool> {
        Ok(self.try_spill_oversized_snapshot_job(size)?.is_some())
    }

    /// Drop the oldest context checkpoints (the current slot's first, then the least recently used slot's) until
    /// `bytes` more parked payload fits in the shared `--cache-ram` budget. Parked conversations take precedence
    /// over checkpoints, and a checkpoint is never allowed to drop a parked state.
    fn make_room_for_parked(&mut self, bytes: usize) {
        if bytes > self.cache_ram { return; }
        while self.parked.total_bytes().saturating_add(self.all_checkpoint_bytes()).saturating_add(bytes) > self.cache_ram {
            match self.take_oldest_checkpoint_anywhere() { Some(_) => {}, None => break }
        }
    }

    fn insert_parked(&mut self, pk: Parked) -> bool {
        self.poll_spill_completions();
        self.make_room_for_parked(pk.bytes);
        let (accepted, evicted) = self.parked.insert_with_evictions(pk, self.cache_ram);
        if accepted || !evicted.is_empty() { self.prompt_cache_dirty = true; }
        for victim in evicted {
            self.offer_parked_spill(victim);
        }
        accepted
    }

    /// Snapshot the current slot's saved state into the bounded RAM pool without any file I/O. `true` when a state
    /// was parked. This is the hot L1 path: a divergence/reclaim under `--kv-unified` copies the outgoing prefix to
    /// host RAM (fast, bounded by `cache_ram`) and never serialises the pool on the request path. An over-cap state
    /// is only copied after the bounded spill queue reserved its byte credit; otherwise it stays a RAM miss.
    fn park_ram(&mut self) -> anyhow::Result<bool> {
        self.poll_spill_completions();
        if let Some(pk) = self.snapshot_for_ram()? {
            return Ok(self.insert_parked(pk))
        }
        Ok(false)
    }

    /// Park slot `s`'s saved state into the global RAM pool. The slot is made current only for the copy, then the
    /// caller's cursor is restored, so the scheduler can retain a victim before `kv_grow_unified` reclaims it. A
    /// busy/slot without a stable saved boundary is skipped by `snapshot_saved` (no file I/O, no stale reuse).
    pub fn park_slot_ram(&mut self, s: usize) -> anyhow::Result<bool> {
        let cur = self.cur;
        if s != cur { self.use_slot(s); }
        let r = self.park_ram();
        if s != cur { self.use_slot(cur); }
        r
    }

    /// Retain the saved prefixes of `slots` for a reasoning-effort variant switch (S7): snapshot each slot's stable
    /// saved boundary into the existing bounded L2 `ParkedPool` through [`Self::park_slot_ram`], so the existing
    /// LRU accounting and S5c spill offer are unchanged. The caller has already applied the narrow idle/pin rule;
    /// this helper only snapshots and returns the slots that entered L2. Best-effort by design: a disabled pool, an
    /// unstable/missing boundary or a snapshot error leaves the resident slot and the request untouched, and the
    /// `strata_parked_cache_*` hit/miss/restore counters are not touched.
    pub fn park_variant_prefixes(&mut self, slots: &[usize]) -> Vec<usize> {
        let mut parked = Vec::new();
        for &s in slots {
            match self.park_slot_ram(s) {
                Ok(true) => parked.push(s),
                Ok(false) => {}
                Err(e) => crate::detail!("variant retain: slot {s} not parked: {e:#}"),
            }
        }
        parked
    }

    /// Whether slot `s` holds no reusable state at all (neither live history nor a saved boundary). Empty slots need
    /// no L2 copy before a shrink; any other slot must have one.
    pub fn kv_slot_empty_for_reclaim(&self, s: usize) -> bool {
        s < self.seqs.len() && self.slot_tokens(s).is_empty() && self.slot_saved(s).0.is_empty()
    }

    /// Published capacity of slot `s` matches every installed slot-capacity buffer on this part (fail-closed for
    /// out-of-range slots).
    pub fn kv_slot_capacity_coherent(&self, s: usize) -> bool {
        s < self.kv_cap.len() && self.kv_cap_matches_buffers(s)
    }

    /// Whether the model (any linked part) marks slot `s` invalid after a failed resize.
    pub fn kv_slot_invalid_flag(&self, s: usize) -> bool {
        self.slot_invalid_chain(s)
    }

    /// Model-side capacity/shape half of the S5b idle-victim predicate: above the one-row floor, coherent published
    /// rows, not invalid, and not active in the model's fresh active snapshot.
    pub fn kv_slot_reclaim_shape_ok(&self, s: usize) -> bool {
        self.kv_budget > 0
            && s < self.kv_cap.len()
            && self.kv_cap[s] > 1
            && !self.slot_invalid_chain(s)
            && self.kv_cap_matches_buffers(s)
            && !self.active.get(s).copied().unwrap_or(true)
    }

    /// Whether slot `s` currently carries a whole-prompt KV reservation (pending target).
    pub fn kv_slot_has_pending_request(&self, s: usize) -> bool {
        self.kv_request.get(s).is_some_and(Option::is_some)
    }

    /// Whether any pending whole-prompt reservation or quota claim other than `target`'s own plan overlaps slot `s`
    /// (as its own pending target, or as another pending request's victim). Fail-closed on out-of-range slots.
    pub fn kv_slot_pending_overlap(&self, s: usize, target: usize) -> bool {
        if s >= self.kv_cap.len() { return true; }
        if s != target && self.kv_request.get(s).is_some_and(Option::is_some) { return true; }
        for (i, r) in self.kv_request.iter().enumerate() {
            if i != target && r.as_ref().is_some_and(|r| r.plan.victims.contains(&s) || i == s) {
                return true;
            }
        }
        self.gpu.kv_quota().is_some_and(|q| q.claim_overlaps_other(s, target))
    }

    /// Full model-side narrow idle check for a planned victim `s` of `target` (S5b). Scheduler protections (held,
    /// prefill, pinned, admitted batch, queued step/spec work) are enforced separately by the scheduler.
    pub fn kv_victim_idle_model(&self, s: usize, target: usize) -> bool {
        s != target
            && self.kv_slot_reclaim_shape_ok(s)
            && !self.kv_slot_pending_overlap(s, target)
    }

    /// Whether a coherent, valid slot can receive a target/restore into it (empty or grown capacity allowed).
    pub fn kv_slot_usable_target(&self, s: usize) -> bool {
        s < self.kv_cap.len()
            && self.kv_cap[s] > 0
            && !self.kv_invalid.get(s).copied().unwrap_or(true)
            && self.kv_cap_matches_buffers(s)
    }

    /// Whether slot `s` has the exact stable, unshifted saved boundary an L2/L3 preservation proof can describe: a
    /// non-empty saved token history at a stable boundary (`saved_pos == saved_ids.len()`), not an image-shifted or
    /// sliding-window state (zero RoPE offset), and no RPC worker state.
    pub fn kv_slot_l3_backup_ready(&self, s: usize) -> bool {
        if s >= self.seqs.len() || !self.rpc.is_empty() || self.windowed(s) || self.slot_shifted(s) {
            return false;
        }
        let ids = self.slot_saved(s).0;
        !ids.is_empty() && self.slot_saved_pos(s) == ids.len() && self.slot_rope_offset(s) == 0
    }

    /// Read-only prediction whether an exact-scope L2 copy of slot `s` can be obtained: either an exact active entry
    /// with the slot's current saved boundary already exists, or the saved state has a stable boundary and fits under
    /// `--cache-ram` (so snapshotting it will insert an active L2 entry). Empty slots need no copy.
    pub fn kv_l2_snapshot_available(&mut self, s: usize) -> bool {
        if s >= self.seqs.len() { return false; }
        if self.kv_slot_empty_for_reclaim(s) { return true; }
        let n = self.slot_saved(s).0.len();
        if n == 0 || self.slot_saved_pos(s) != n || self.windowed(s) || !self.rpc.is_empty() { return false; }
        let scope = self.slot_saved_scope(s).clone();
        let ids = self.slot_saved(s).0.to_vec();
        if self.parked.exact_active(&scope, &ids, |p| self.parked_fits(p)).is_some() { return true; }
        if self.cache_ram == 0 { return false; }
        let cur = self.cur;
        if s != cur { self.use_slot(s); }
        let size = self.saved_snapshot_size();
        if s != cur { self.use_slot(cur); }
        size.is_some_and(|sz| sz > 0 && sz <= self.cache_ram)
    }

    /// Save slot `s`'s current saved state into the active L2 `ParkedPool` and pin the exact-scope, exact-token
    /// handle before returning it. The caller must call [`Self::kv_unpin_saved`] on every exit. An oversize state that
    /// only offers a handle-less asynchronous S5c spill, a disabled/too-small pool, an absent stable saved boundary,
    /// or a failed insertion returns `None`; no live slot state is changed. Parking/shrinking never touches the
    /// `strata_parked_cache_*` hit/restore counters.
    pub fn kv_pin_saved_state(&mut self, s: usize) -> anyhow::Result<Option<usize>> {
        if s >= self.seqs.len() { return Ok(None); }
        let cur = self.cur;
        if s != cur { self.use_slot(s); }
        let r = (|| -> anyhow::Result<Option<usize>> {
            let scope = self.saved_scope.clone();
            let ids = self.saved_ids.clone();
            // An empty or unstable saved boundary cannot be snapshotted; treat it as an L2 miss.
            if ids.is_empty() || self.saved_pos != ids.len() || self.windowed(s) || !self.rpc.is_empty() {
                return Ok(None);
            }
            let Some(pk) = self.snapshot_for_ram()? else { return Ok(None) };
            let Some(handle) = self.insert_parked_pinned(pk, &scope, &ids) else { return Ok(None) };
            let exact = self.parked.exact_active(&scope, &ids, |p| self.parked_fits(p)) == Some(handle)
                && self.parked.get(handle).is_some_and(|p| p.pinned);
            if !exact {
                self.parked.unpin(handle);
                return Ok(None);
            }
            Ok(Some(handle))
        })();
        if s != cur { self.use_slot(cur); }
        r
    }

    /// Insert a fresh parked snapshot and pin it immediately after insertion, returning its stable handle. The exact
    /// scope/token/shape match is verified; a rejected insertion returns `None`.
    fn insert_parked_pinned(&mut self, pk: Parked, scope: &Scope, ids: &[u32]) -> Option<usize> {
        self.poll_spill_completions();
        self.make_room_for_parked(pk.bytes);
        let (accepted, evicted, handle) = self.parked.insert_with_evictions_handle(pk, self.cache_ram);
        for victim in evicted {
            self.offer_parked_spill(victim);
        }
        if !accepted { return None; }
        self.prompt_cache_dirty = true;
        let handle = handle?;
        let exact = self.parked.get(handle).is_some_and(|p| p.scope == *scope && p.ids == ids
            && self.parked_fits(p));
        if !exact { return None; }
        self.parked.pin(handle);
        Some(handle)
    }

    /// Release a pin returned by [`Self::kv_pin_saved_state`]; the L2 copy itself stays available for reuse.
    pub fn kv_unpin_saved(&mut self, handle: usize) {
        self.parked.unpin(handle);
    }

    /// The longest parked state that `tokens[..keep]` continues exactly, for the given scope. The scheduler uses it to
    /// score the global RAM pool against resident states and disk hits, and `cache_begin` uses it to pick a state to
    /// unpark. A hit advances the entry's recency (`last_used`); returns `(tokens, stable handle)`.
    /// `conversation_id` is an optional namespace, never a requirement.
    pub fn best_parked_prefix(&mut self, owner: u64, conversation: Option<&str>, tokens: &[u32], keep: usize)
        -> Option<(usize, usize)> {
        let cvec = self.cvec_enabled();
        self.best_parked_prefix_cvec(owner, conversation, cvec, tokens, keep)
    }

    /// [`Self::best_parked_prefix`] for an explicit control-vector setting (the scheduler scores jobs before
    /// selecting their slot and setting its per-slot toggle).
    pub fn best_parked_prefix_cvec(&mut self, owner: u64, conversation: Option<&str>, cvec: bool, tokens: &[u32], keep: usize)
        -> Option<(usize, usize)> {
        self.poll_spill_completions();
        let scope = Scope::new(owner, conversation).with_cvec(cvec);
        let best = self.parked.best_prefix(&scope, &tokens[..keep], |p| self.parked_fits(p));
        if let Some((_, handle)) = best { self.parked.touch(handle); }
        best
    }

    /// Read-only miss classification at a real cache-use boundary, before any parking mutates the pool.
    fn parked_miss_reason(&self, scope: &Scope, tokens: &[u32], keep: usize) -> Option<ParkedMissReason> {
        self.parked.classify_miss(scope, &tokens[..keep], self.cache_ram, |p| self.parked_fits(p))
    }

    /// Record one parked-cache miss and log its fixed reason (or aggregate) at `STRATA_VERBOSE=1`. No request,
    /// token, owner or conversation data is logged.
    fn note_parked_miss(&mut self, reason: Option<ParkedMissReason>) {
        self.parked.record_miss(reason);
        crate::detail!("{}", crate::gpu_model::parked_miss_log_line(reason));
    }

    /// Current parked host-RAM prompt-cache pool gauges and cumulative outcome counters since the model loaded.
    pub fn parked_cache_snapshot(&self) -> ParkedCacheSnapshot {
        self.parked.snapshot(self.cache_ram)
    }

    /// Make parked state `handle` the saved state of the current slot under `--kv-unified`. Unlike the non-unified
    /// `unpark`, the candidate is cloned first and pinned while outgoing and planned-victim snapshots are inserted:
    /// no snapshot insertion or LRU eviction can lose it. The exact growth plan is computed before any mutation, the
    /// planned victims are snapshotted before they shrink, and the candidate is consumed only after the rows are
    /// installed. A failed restore unpins and leaves the candidate available.
    fn unpark_unified(&mut self, handle: usize) -> anyhow::Result<usize> {
        self.checkpoints.clear();
        let target = self.cur;
        let p = self.parked.get(handle).cloned()
            .ok_or_else(|| anyhow::anyhow!("unified unpark: parked state {handle} is gone"))?;
        let n = p.ids.len();
        anyhow::ensure!(self.parked_fits(&p), "unified unpark: parked state does not fit this slot's buffers");
        // The exact plan both sizes the target and names the victims. `kv_plan_exact` already errors when the
        // end state cannot fit the budget, so preflight here never mutates anything.
        let plan = self.kv_plan_exact(target, n)?;
        self.use_slot(target);
        if self.reply_on_stash() { self.unstash()?; }
        anyhow::ensure!(self.parked.pin(handle), "unified unpark: parked state {handle} is gone");
        let copied = (|| -> anyhow::Result<()> {
            // Snapshot the outgoing state while its KV rows are still intact. The candidate is pinned, so this
            // insertion cannot evict or replace it. Planned victims are saved/pinned by `kv_grow_unified` below.
            let _ = self.park_ram()?;
            self.use_slot(target);
            // Apply exactly the preflighted plan, then copy the owned rows in.
            self.kv_need_plan(target, n, Some(&plan))?;
            if self.saved.is_empty() { self.save_state()?; }
            anyhow::ensure!(self.parts_fit(&p.parts, n), "unified unpark: parked state does not fit after growth");
            let mut q = Some(&mut *self);
            for c in &p.parts {
                let Some(m) = q else { break };
                for (b, d) in m.slot().iter().zip(&c.slot) { m.gpu.put(d, b, 0)?; }
                for ((b, _), d) in m.kv_bufs().iter().zip(&c.kv) { m.gpu.put(d, b, 0)?; }
                (m.saved_pos, m.saved_ple_prev, m.saved_ids) = (n, c.ple_prev, p.ids.clone());
                m.saved_head = m.mtp.is_some() || m.dflash.is_some();
                m.saved_scope = p.scope.clone();
                m.saved_owner = p.scope.owner;
                m.live_scope = p.scope.clone();
                m.live_blocked = false;
                m.history = p.history.clone();
                q = m.next.as_deref_mut();
            }
            Ok(())
        })();
        if let Err(e) = copied {
            self.parked.unpin(handle);
            return Err(e)
        }
        // Only now, with the rows accepted, consume the candidate from the pool.
        self.parked.consume(handle);
        self.reply_kept = false;
        self.restore_state()?;
        Ok(n)
    }

    /// The saved state is a kept reply and the stash holds the history before it (as `save_slot` tests).
    pub(super) fn reply_on_stash(&self) -> bool {
        self.reply_kept && self.sys().is_some_and(|c| c.scope == self.saved_scope
            && c.n() < self.saved_ids.len() && self.saved_ids.starts_with(&c.ids))
    }

    /// On a conversation switch keep both ways of rendering the last turn
    /// when they fit. A template can omit reasoning, so the shorter history
    /// keeps priority if there is only room for one snapshot.
    fn park_conversation(&mut self) -> anyhow::Result<()> {
        if self.reply_on_stash() {
            let n = self.sys().unwrap().n();
            if self.cache_ram > 0 && let Some(cap) = self.cache_ram.checked_sub(self.snapshot_bytes(n))
                && let Some(pk) = self.snapshot_saved(cap)?
                && let Some(st) = self.stash_parked(&pk)?
            {
                self.insert_parked(pk);
                self.insert_parked(st);
                self.persist_parked();
                return Ok(());
            }
            self.unstash()?;
        }
        self.park()
    }

    /// Copy the saved state to host memory, so a later request that continues it can take it back (`unpark`); the
    /// least recently parked states go when they exceed the parked share of `cache_ram`.
    fn park(&mut self) -> anyhow::Result<()> {
        if self.park_ram()? {
            self.persist_parked();
        }
        Ok(())
    }

    /// RAM-only variant of [`Self::sync_saved_to_prompt_cache`]: snapshot the saved state (and the kept-reply stash)
    /// into the bounded RAM pool with the same `Scope` and v2 semantics, but never write the file. Called from the
    /// prefill/admission path, including under `--kv-unified`, so a request never serialises a multi-GB state to disk.
    fn sync_saved_to_prompt_cache_ram(&mut self) -> anyhow::Result<bool> {
        if self.prompt_cache_path.is_none() { return Ok(false) }
        // A state parked with the draft head set aside does not fit the current buffers.
        if self.tail().drafts_off.is_some() { return Ok(false) }
        if !self.saved_ids.is_empty()
            && self.parked.recent_has_state(&self.saved_scope, &self.saved_ids, 2)
        {
            return Ok(false);
        }
        if let Some(pk) = self.snapshot_for_ram()? {
            let stash = self.stash_parked(&pk)?;
            let accepted = self.insert_parked(pk);
            if let Some(st) = stash { self.insert_parked(st); }
            return Ok(accepted)
        }
        Ok(false)
    }

    fn persist_parked(&mut self) {
        if self.prompt_cache_path.is_some() {
            if let Err(e) = self.save_prompt_cache() {
                crate::say!("warning: could not save prompt cache: {e:#}");
            }
        }
    }

    /// Snapshot the current saved state into `parked` and persist to `prompt_cache_path` (Warm Start). This is the
    /// generation-completion flush, not the admission path: under `--kv-unified` the prefill uses the RAM-only
    /// variant above, so the multi-GB file serialisation never happens in the request path (issue #189). The v4
    /// `Scope` and the kept-reply stash semantics are unchanged.
    pub fn sync_saved_to_prompt_cache(&mut self) -> anyhow::Result<()> {
        self.check_reload()?;
        let Some(path) = &self.prompt_cache_path else { return Ok(()) };
        if self.tail().drafts_off.is_some() { return Ok(()) }
        if !self.prompt_cache_dirty && !self.saved_ids.is_empty()
            && path.exists()
            && self.parked.recent_has_state(&self.saved_scope, &self.saved_ids, 2)
        {
            return Ok(());
        }
        if let Some(pk) = self.snapshot_for_ram()? {
            // A kept reply supersedes the state at the end of its history (`insert_parked` drops a state the new one
            // continues), but a next turn that renders the reply differently (reasoning dropped) continues only that
            // history: in memory the stash serves it, so the file keeps it too, as `save_slot` does. Parked after
            // the reply, so the reply does not drop it. Only when `cache_ram` holds both: the stash is parked last,
            // so it would push the reply out, and the reply is the state a turn that keeps it continues.
            let stash = self.stash_parked(&pk)?.filter(|st| st.bytes() + pk.bytes() <= self.cache_ram);
            self.insert_parked(pk);
            if let Some(st) = stash { self.insert_parked(st); }
            self.save_prompt_cache()?;
        }
        Ok(())
    }

    /// Stable, versioned cache identity: format version, model architecture and config, resolved K/V modes,
    /// context/chunk, MTP draft length, part layout and row widths. Hashed with FNV-1a (stable across Rust releases,
    /// unlike `DefaultHasher`). A width match alone (q4 vs turbo4) is not compatibility.
    fn prompt_cache_identity(&self) -> Vec<u8> {
        let c = &self.m.cfg;
        let mut b = Vec::new();
        b.extend_from_slice(&PROMPT_CACHE_VERSION.to_le_bytes());
        b.extend_from_slice(&(c.arch.len() as u32).to_le_bytes());
        b.extend_from_slice(c.arch.as_bytes()); // arch string
        // GGUF header identity includes every shard's header and file size. It is a cheap guard, not a proof
        // that tensor payloads match; full weight hashing remains too expensive on the load path.
        let (model_size, model_header_hash) = self.m.w.g.header_hash();
        b.extend_from_slice(&model_size.to_le_bytes());
        b.extend_from_slice(&model_header_hash.to_le_bytes());
        b.extend_from_slice(&(c.n_layer as u32).to_le_bytes());
        b.extend_from_slice(&(c.n_embd as u32).to_le_bytes());
        b.extend_from_slice(&(c.n_head as u32).to_le_bytes());
        b.extend_from_slice(&(c.n_head_kv as u32).to_le_bytes());
        b.extend_from_slice(&(c.head_dim as u32).to_le_bytes());
        b.extend_from_slice(&(c.n_vocab as u32).to_le_bytes());
        b.extend_from_slice(&(c.n_rot as u32).to_le_bytes());
        b.extend_from_slice(&(c.ssm_d_inner as u32).to_le_bytes());
        b.extend_from_slice(&(c.ssm_d_state as u32).to_le_bytes());
        b.extend_from_slice(&(c.n_nextn as u32).to_le_bytes());
        b.extend_from_slice(&(self.kv_kind.0.len() as u32).to_le_bytes());
        b.extend_from_slice(self.kv_kind.0.as_bytes());
        b.extend_from_slice(&(self.kv_kind.1.len() as u32).to_le_bytes());
        b.extend_from_slice(self.kv_kind.1.as_bytes());
        b.extend_from_slice(&(self.ctx as u32).to_le_bytes());
        #[cfg(feature = "cvec")]
        if let Some(cv) = &self.cvec { b.extend_from_slice(&cv.digest.to_le_bytes()); }
        // A replacement adapter can have exactly the same shapes. Read its weights only on first cache use.
        b.extend_from_slice(self.adapter_identity.get_or_init(|| {
            let mut b = Vec::new();
            b.extend_from_slice(&(self.m.loras.len() as u32).to_le_bytes());
            for lora in &self.m.loras {
                b.extend_from_slice(&lora.scale.to_le_bytes());
                b.extend_from_slice(&lora.alpha.to_le_bytes());
                b.extend_from_slice(&(lora.entries.len() as u32).to_le_bytes());
                let mut names: Vec<&String> = lora.entries.keys().collect();
                names.sort();
                for name in names {
                    b.extend_from_slice(&(name.len() as u32).to_le_bytes());
                    b.extend_from_slice(name.as_bytes());
                    let e = &lora.entries[name];
                    b.extend_from_slice(&(e.rank as u32).to_le_bytes());
                    b.extend_from_slice(&(e.in_dim as u32).to_le_bytes());
                    b.extend_from_slice(&(e.out_dim as u32).to_le_bytes());
                    b.extend_from_slice(&(e.n_expert as u32).to_le_bytes());
                    let bytes = e.a.iter().chain(&e.b).flatten().flat_map(|x| x.to_le_bytes());
                    b.extend_from_slice(&crate::gguf::fnv1a64_iter(bytes).to_le_bytes());
                }
            }
            b
        }));

        let mut p = Some(self);
        while let Some(q) = p {
            b.extend_from_slice(&(q.layers.len() as u32).to_le_bytes());
            b.extend_from_slice(&(q.kv_bufs().len() as u32).to_le_bytes());
            for (buf, rows) in q.kv_bufs() {
                b.extend_from_slice(&((buf.len() / rows) as u32).to_le_bytes());
            }
            p = q.next.as_deref();
        }
        b
    }

    fn prompt_cache_fingerprint(&self) -> u64 {
        crate::gguf::fnv1a64(&self.prompt_cache_identity())
    }

    /// Save up to 4 most recent `Parked` states (in recency order) to `self.prompt_cache_path` atomically,
    /// skipping a no-op rewrite when nothing changed since the last save.
    pub fn save_prompt_cache(&mut self) -> anyhow::Result<()> {
        let Some(path) = &self.prompt_cache_path else { return Ok(()) };
        if self.parked.is_empty() { return Ok(()) }
        if !self.prompt_cache_dirty {
            crate::detail!("prompt cache: nothing changed since the last save, skipping rewrite");
            return Ok(());
        }
        let entries = self.parked.recent(4);
        let result = self.write_states(path, &entries);
        if result.is_ok() { self.prompt_cache_dirty = false; }
        result
    }

    /// Write `entries` to `path` (a temporary file, fsynced, renamed over the old file, then the parent directory
    /// fsynced), in the format `read_states` reads. Version 4 records the live token history, `sys` flag,
    /// conversation id and control-vector flag per entry.
    fn write_states(&self, path: &std::path::Path, entries: &[&Parked]) -> anyhow::Result<()> {
        use std::io::Write;
        if let Some(parent) = path.parent() && !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
        let mut tmp = path.as_os_str().to_os_string();
        tmp.push(".tmp");
        let tmp = std::path::PathBuf::from(tmp);
        let f = std::fs::File::create(&tmp)?;
        let mut w = std::io::BufWriter::with_capacity(8 << 20, f);
        w.write_all(b"STRATAPC")?;
        w.write_all(&PROMPT_CACHE_VERSION.to_le_bytes())?;
        w.write_all(&self.prompt_cache_fingerprint().to_le_bytes())?;
        w.write_all(&(entries.len() as u32).to_le_bytes())?;
        for pk in entries {
            w.write_all(&[u8::from(pk.scope.cvec)])?;
            w.write_all(&pk.scope.owner.to_le_bytes())?;
            match &pk.scope.conversation {
                Some(c) => {
                    w.write_all(&1u32.to_le_bytes())?;
                    w.write_all(&(c.len() as u32).to_le_bytes())?;
                    w.write_all(c.as_bytes())?;
                }
                None => w.write_all(&0u32.to_le_bytes())?,
            }
            w.write_all(&(pk.ids.len() as u32).to_le_bytes())?;
            for &id in &pk.ids {
                w.write_all(&id.to_le_bytes())?;
            }
            // The original live token history sits alongside the cache-key ids.
            w.write_all(&(pk.history.len() as u32).to_le_bytes())?;
            for &id in &pk.history {
                w.write_all(&id.to_le_bytes())?;
            }
            w.write_all(&(pk.sys as u32).to_le_bytes())?; // system-prompt marker
            w.write_all(&(pk.parts.len() as u32).to_le_bytes())?;
            for part in &pk.parts {
                w.write_all(&part.ple_prev[0].to_le_bytes())?;
                w.write_all(&part.ple_prev[1].to_le_bytes())?;
                w.write_all(&(part.slot.len() as u32).to_le_bytes())?;
                for s in &part.slot {
                    w.write_all(&(s.len() as u64).to_le_bytes())?;
                    w.write_all(s)?;
                }
                w.write_all(&(part.kv.len() as u32).to_le_bytes())?;
                for k in &part.kv {
                    w.write_all(&(k.len() as u64).to_le_bytes())?;
                    w.write_all(k)?;
                }
            }
        }
        w.flush()?;
        w.into_inner()?.sync_all()?;
        std::fs::rename(&tmp, path)?;
        // Windows cannot open a directory with File::open. The file itself was synced above.
        #[cfg(unix)]
        {
            let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(std::path::Path::new("."));
            std::fs::File::open(parent)?.sync_all()?;
        }
        Ok(())
    }

    /// Enable Warm Start persistence at `path` and load any existing compatible states into `self.parked`.
    pub fn load_prompt_cache(&mut self, path: &std::path::Path) -> anyhow::Result<()> {
        ensure!(self.stream.is_none(), "--prompt-cache is not supported with dense layer streaming");
        ensure!(self.rpc.is_empty(), "--prompt-cache does not work with --rpc");
        ensure!(!path.as_os_str().is_empty(), "prompt cache path is empty");
        ensure!(!path.is_dir(), "{}: is a directory", path.display());
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
            && parent.exists()
            && !parent.is_dir()
        {
            bail!("{}: parent path {} is not a directory", path.display(), parent.display());
        }
        if !path.exists() {
            self.prompt_cache_path = Some(path.to_path_buf());
            return Ok(());
        }
        let loaded = self.read_states(path)?;
        self.prompt_cache_path = Some(path.to_path_buf());
        let mut total_toks = 0usize;
        let mut total_bytes = 0usize;
        for pk in loaded.into_iter().rev() {
            total_toks += pk.ids.len();
            total_bytes += pk.bytes();
            self.insert_parked(pk);
        }
        self.prompt_cache_dirty = false;
        if !self.parked.is_empty() {
            crate::say!(
                "warm start: loaded {} cached prefix state(s) ({total_toks} tokens, {:.1} MB) from {}",
                self.parked.len(),
                total_bytes as f64 / 1048576.0,
                path.display()
            );
        }
        Ok(())
    }

    /// The states in a file of `write_states`; refused when `prompt_cache_identity` differs.
    fn read_states(&self, path: &std::path::Path) -> anyhow::Result<Vec<Parked>> {
        self.read_states_from(path).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))
    }

    fn read_states_from(&self, path: &std::path::Path) -> anyhow::Result<Vec<Parked>> {
        use std::io::Read;
        let f = std::fs::File::open(path)?;
        let file_len = f.metadata()?.len() as usize;
        let mut r = std::io::BufReader::with_capacity(8 << 20, f);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        ensure!(&magic == b"STRATAPC", "not a prompt cache file");
        let mut u4 = [0u8; 4];
        let mut u8b = [0u8; 8];
        r.read_exact(&mut u4)?;
        let ver = u32::from_le_bytes(u4);
        ensure!(ver == PROMPT_CACHE_VERSION,
            "prompt cache version {ver} is not compatible (expected {PROMPT_CACHE_VERSION}), use a new cache path");
        r.read_exact(&mut u8b)?;
        let fp = u64::from_le_bytes(u8b);
        let expected_fp = self.prompt_cache_fingerprint();
        ensure!(fp == expected_fp, "prompt cache fingerprint mismatch (model, --lora, --ctx, --kv, --control-vector, device split or drafts on/off changed)");
        r.read_exact(&mut u4)?;
        let n_entries = u32::from_le_bytes(u4) as usize;
        let n_parts_expected = self.parts().count();
        let mut loaded = Vec::new();
        for _ in 0..n_entries {
            let cvec = {
                let mut b = [0u8; 1];
                r.read_exact(&mut b)?;
                ensure!(b[0] <= 1, "corrupt prompt cache cvec flag");
                b[0] != 0
            };
            r.read_exact(&mut u8b)?;
            let owner = u64::from_le_bytes(u8b);
            let conversation = if ver >= 2 {
                r.read_exact(&mut u4)?;
                match u32::from_le_bytes(u4) {
                    0 => None,
                    1 => {
                        r.read_exact(&mut u4)?;
                        let n = u32::from_le_bytes(u4) as usize;
                        ensure!(n <= file_len, "truncated or corrupt");
                        let mut bytes = vec![0u8; n];
                        r.read_exact(&mut bytes)?;
                        Some(String::from_utf8(bytes).context("conversation id is not UTF-8")?)
                    }
                    other => bail!("prompt cache conversation flag {other} is not 0 or 1"),
                }
            } else {
                None
            };
            r.read_exact(&mut u4)?;
            let n_ids = u32::from_le_bytes(u4) as usize;
            if n_ids == 0 || n_ids > self.ctx {
                bail!("cached sequence length {n_ids} is not in 1..={} (--ctx)", self.ctx);
            }
            let mut ids = Vec::with_capacity(n_ids);
            for _ in 0..n_ids {
                r.read_exact(&mut u4)?;
                ids.push(u32::from_le_bytes(u4));
            }
            r.read_exact(&mut u4)?;
            let n_history = u32::from_le_bytes(u4) as usize;
            ensure!(n_history == n_ids, "prompt cache history length {n_history} != {n_ids}");
            let mut history = Vec::with_capacity(n_history);
            for _ in 0..n_history {
                r.read_exact(&mut u4)?;
                history.push(u32::from_le_bytes(u4));
            }
            r.read_exact(&mut u4)?; // system-prompt marker
            let sys = u32::from_le_bytes(u4) != 0;
            r.read_exact(&mut u4)?;
            let n_parts = u32::from_le_bytes(u4) as usize;
            ensure!(n_parts == n_parts_expected, "prompt cache part count {n_parts} != {n_parts_expected}");
            let mut parts = Vec::with_capacity(n_parts);
            for _ in 0..n_parts {
                r.read_exact(&mut u8b)?;
                let p0 = i64::from_le_bytes(u8b);
                r.read_exact(&mut u8b)?;
                let p1 = i64::from_le_bytes(u8b);
                r.read_exact(&mut u4)?;
                let n_slot = u32::from_le_bytes(u4) as usize;
                let mut slot = Vec::with_capacity(n_slot);
                for _ in 0..n_slot {
                    r.read_exact(&mut u8b)?;
                    let len = u64::from_le_bytes(u8b) as usize;
                    ensure!(len <= file_len, "truncated or corrupt");
                    let mut buf = vec![0u8; len];
                    r.read_exact(&mut buf)?;
                    slot.push(buf);
                }
                r.read_exact(&mut u4)?;
                let n_kv = u32::from_le_bytes(u4) as usize;
                let mut kv = Vec::with_capacity(n_kv);
                for _ in 0..n_kv {
                    r.read_exact(&mut u8b)?;
                    let len = u64::from_le_bytes(u8b) as usize;
                    ensure!(len <= file_len, "truncated or corrupt");
                    let mut buf = vec![0u8; len];
                    r.read_exact(&mut buf)?;
                    kv.push(buf);
                }
                parts.push(PartCopy { ple_prev: [p0, p1], rows: n_ids, slot, kv });
            }
            loaded.push(Parked::new(ids, Scope { owner, conversation, cvec }, parts, sys).with_history(history));
        }
        Ok(loaded)
    }

    // Upstream's `save_slot` / `restore_slot` / `erase_slot` stay in `gpu_model/slot.rs`: the fork made them
    // thin wrappers over the full live-state file API (PR #164 user decision). Only the shared stash helper is
    // added here, with `Scope` in place of upstream's bare owner.
    /// The stash that `pk` (a snapshot of the saved state) continues, the history before a kept reply, as a parked
    /// state of its own: its KV rows are `pk`'s first ones. None when the saved state does not continue the stash.
    /// ponytail: a second state with its KV rows again; a stash-only record would be smaller.
    fn stash_parked(&self, pk: &Parked) -> anyhow::Result<Option<Parked>> {
        let Some(s) = self.sys().filter(|c| c.scope == self.saved_scope && c.n() < pk.ids.len() && pk.ids.starts_with(&c.ids))
            else { return Ok(None) };
        let n = s.n();
        ensure!(s.parts.len() == self.parts().count() && pk.parts.len() == s.parts.len(), "stash missing in a part");
        let parts = s.parts.iter().zip(self.parts()).zip(&pk.parts).map(|((c, q), k)| {
            let kv = k.kv.iter().zip(q.kv_bufs()).map(|(d, (b, r))| d[..b.len() / r * n].to_vec()).collect();
            PartCopy { ple_prev: c.ple_prev, rows: n, slot: c.data.clone(), kv }
        }).collect();
        let history = pk.history.get(..n).filter(|h| *h == &s.ids[..]).map(<[u32]>::to_vec)
            .unwrap_or_else(|| s.ids.clone());
        let mut st = Parked::new(s.ids.clone(), pk.scope.clone(), parts, false).with_history(history);
        st.spill_meta = pk.spill_meta;
        Ok(Some(st))
    }

    /// Make parked state `handle` the saved state and return to it. The candidate is pinned while the outgoing state
    /// is snapshotted and is consumed only after the rows are accepted; the outgoing state is parked in its place
    /// afterwards. An incompatible shape is a miss and a failed restore unpins and keeps the candidate available.
    fn unpark(&mut self, handle: usize) -> anyhow::Result<()> {
        self.checkpoints.clear();
        let p = self.parked.get(handle).cloned()
            .ok_or_else(|| anyhow::anyhow!("unpark: parked state {handle} is gone"))?;
        let n = p.ids.len();
        // A state read from a file must fit the buffers it goes to; check before mutating anything.
        ensure!(self.parts_fit(&p.parts, n), "saved state does not fit this model's buffers");
        anyhow::ensure!(self.parked.pin(handle), "unpark: parked state {handle} is gone");
        let result = (|| -> anyhow::Result<Option<Parked>> {
            // Snapshot the outgoing saved state before mutating; it is inserted after the candidate is consumed, so
            // a tight cap can swap the two states and a failed restore keeps the candidate.
            let parked_out = self.snapshot_for_ram()?;
            self.kv_need(self.cur, n)?;
            // A slot that never saved has no buffers to take the state yet.
            if self.saved.is_empty() { self.save_state()?; }
            let mut q = Some(&mut *self);
            for c in &p.parts {
                let Some(m) = q else { break };
                for (b, d) in m.slot().iter().zip(&c.slot) { m.gpu.put(d, b, 0)?; }
                for ((b, _), d) in m.kv_bufs().iter().zip(&c.kv) { m.gpu.put(d, b, 0)?; }
                (m.saved_pos, m.saved_ple_prev, m.saved_ids) = (n, c.ple_prev, p.ids.clone());
                m.saved_head = m.mtp.is_some() || m.dflash.is_some();
                m.saved_scope = p.scope.clone();
                m.saved_owner = p.scope.owner;
                m.live_scope = p.scope.clone();
                m.live_blocked = false;
                m.history = p.history.clone();
                q = m.next.as_deref_mut();
            }
            Ok(parked_out)
        })();
        let parked_out = match result {
            Ok(parked_out) => parked_out,
            Err(e) => { self.parked.unpin(handle); return Err(e) }
        };
        // Copy accepted: consume the candidate, then park the outgoing state in its place (and flush if enabled).
        self.parked.consume(handle);
        if let Some(entry) = parked_out {
            if self.insert_parked(entry) && self.prompt_cache_path.is_some() {
                if let Err(e) = self.save_prompt_cache() {
                    crate::say!("warning: could not save prompt cache: {e:#}");
                }
            }
        }
        self.reply_kept = false;
        self.restore_state()
    }

    /// Return to the state of the last `stash`, which also becomes the saved state.
    pub fn unstash(&mut self) -> anyhow::Result<()> {
        self.check_stream_ready()?;
        if self.stream.is_some() { ensure!(self.checkpoints.iter().any(|c| c.sys), "unstash without stash"); }
        self.stream_operation(|model| {
            model.unstash_inner()?;
            if let Some(stream) = &mut model.stream { stream.saved_valid = true; }
            Ok(())
        })
    }

    pub(super) fn unstash_inner(&mut self) -> anyhow::Result<()> {
        let i = self.checkpoints.iter().position(|c| c.sys).ok_or_else(|| anyhow::anyhow!("unstash without stash"))?;
        self.restore_checkpoint(i)
    }

    /// Return to the state of `checkpoints[i]`, which also becomes the saved state (`unstash`): the entry is copied,
    /// not taken. Its K/V rows are in place; the caller has made sure of that.
    fn restore_checkpoint(&mut self, i: usize) -> anyhow::Result<()> {
        // The list is lent out for the copy, so the entry stays, as does the list when the copy fails.
        let checkpoints = std::mem::take(&mut self.checkpoints);
        let r = self.put_checkpoint(&checkpoints[i]);
        self.checkpoints = checkpoints;
        r?;
        self.reply_kept = false;
        self.restore_state_inner()
    }

    /// Copy checkpoint `c` into every part's saved state (`slot`), with its position and PLE tokens; `restore_state`
    /// takes it from there.
    fn put_checkpoint(&mut self, c: &Checkpoint) -> anyhow::Result<()> {
        let mut p = Some(&mut *self);
        for part in &c.parts {
            let Some(q) = p else { break };
            for (b, d) in q.slot().iter().zip(&part.data) { q.gpu.put(d, b, 0)?; }
            (q.saved_pos, q.saved_ple_prev, q.saved_ids, q.saved_owner) = (part.pos, part.ple_prev, c.ids.clone(), c.scope.owner);
            q.saved_scope = c.scope.clone();
            q.live_scope = c.scope.clone();
            q.live_blocked = false;
            q.history = c.ids.clone();
            p = q.next.as_deref_mut();
        }
        Ok(())
    }

    /// Whether the model has recurrent layers, on this part or not: every part, and an `rpc-worker`, then takes
    /// the same rollback path.
    fn has_delta(&self) -> bool {
        self.m.cfg.layers.contains(&LayerKind::Delta)
    }

    /// Keep only the first `keep` tokens of the last `verify`, which started at position `start` (1 <= keep <= `k`):
    /// recurrent states come from the snapshots it wrote, KV entries past them are dropped by rewinding `pos`.
    pub fn rollback(&mut self, start: usize, keep: usize) -> anyhow::Result<()> {
        self.check_reload()?;
        ensure!(self.stream.is_none(), "speculative rollback is not supported with dense layer streaming");
        // The PLE n-gram context goes back to the kept tokens. Its ring and the QSA ring are indexed by position
        // with more rows than a verify writes, so the rows a later token reads are still the kept ones.
        if self.ple_ring.is_some() {
            self.ple_prev = self.ple_undo.0;
            // Only the two token IDs are state. Re-reading the table here can fault 16 pages per kept token.
            for &t in self.ple_undo.1.iter().take(keep) {
                self.ple_prev = [i64::from(t), self.ple_prev[0]];
            }
        }
        if let Some(df) = self.dflash.as_mut() {
            df.pend_ctx = keep;
        }
        if !self.has_delta() {
            ensure!((1..=self.tmax()).contains(&keep) && start + keep <= self.pos, "rollback: keep {keep} of verify at {start}");
            self.pos = start + keep;
            self.history.truncate(start + keep);
            self.rpc_rollback(start, keep)?;
            if let Some(n) = self.next.as_mut() { n.rollback(start, keep)?; }
            return Ok(());
        }
        let nsnap = self.nsnap;
        if !(1..=nsnap).contains(&keep) || start + keep > self.pos { bail!("rollback: keep {keep} of verify at {start} (pos {}, snapshots {nsnap})", self.pos); }
        if self.layers.iter().any(|l| matches!(l.mixer, Mixer::Delta { .. })) {
            let g = &self.gpu;
            let stride = g.delta_snap_stride().max(1);
            let c = &self.m.cfg;
            let (dk, nk, nv) = (c.ssm_d_state, c.ssm_n_group, c.ssm_dt_rank);
            let (dv, channels) = (c.ssm_dv(), c.ssm_d_inner + 2 * nk * dk);
            let scale = 1.0 / (dk as f32).sqrt();
            let cp_tok = ((keep - 1) / stride) * stride;
            let cp_slot = cp_tok / stride;
            let rem = (keep - 1) - cp_tok;
            let mut do_rollback = || -> anyhow::Result<()> {
                g.batch(&mut || {
                    for l in &self.layers {
                        if let Mixer::Delta { conv, s, snap: Some(v), .. } = &l.mixer {
                            let b = &v[self.cur];
                            let (conv, s) = (&conv[self.cur], &s[self.cur]);
                            // Conv snapshots are kept for every verify position; DeltaNet state snapshots are strided every `stride`.
                            let (nc, ns) = (conv.len(), s.len());
                            g.dtod(&b.sc, (keep - 1) * nc, conv, 0, nc)?;
                            g.dtod(&b.ss, cp_slot * ns, s, 0, ns)?;
                        }
                    }
                    Ok(())
                })?;
                if rem > 0 {
                    let t0 = cp_tok + 1;
                    g.batch(&mut || {
                        for l in &self.layers {
                            if let Mixer::Delta { s, dt_bias, a, snap: Some(v), .. } = &l.mixer {
                                let b = &v[self.cur];
                                g.deltanet(
                                    b.y.addr() + 4 * (t0 * channels) as u64, s[self.cur].addr(),
                                    b.b.addr() + 4 * (t0 * nv) as u64, b.g.addr() + 4 * (t0 * nv) as u64,
                                    dt_bias.ptr, a.ptr, 0,
                                    nk, nv, c.k_interleave, dk, dv, scale, rem, channels, 0, 0,
                                )?;
                            }
                        }
                        Ok(())
                    })?;
                }
                Ok(())
            };
            if self.graph_allowed() {
                let key = 0x2FC0_0000_0000_0000u64 | self.graph_tag | (keep as u64) | ((self.cur as u64) << 16) | ((self.first as u64) << 24);
                g.graph(key, &mut do_rollback)?;
            } else {
                do_rollback()?;
            }
        }
        self.pos = start + keep;
        self.history.truncate(start + keep);
        self.rpc_rollback(start, keep)?;
        if let Some(n) = self.next.as_mut() { n.rollback(start, keep)?; }
        Ok(())
    }

    fn rpc_rollback(&mut self, start: usize, keep: usize) -> anyhow::Result<()> {
        for r in &mut self.rpc { r.send(rpc::ROLLBACK, &rpc::Body::new().u64(start as u64).u64(keep as u64).0)?; }
        Ok(())
    }

    /// Keep the first `keep` tokens (`1 <= keep < toks.len()`) of a `verify` that started at `start`.
    /// Pure-attention models only rewind `pos`; DeltaNet models restore up to `SNAP_MAX` snapshots and replay any remainder.
    pub fn rollback_tokens(&mut self, start: usize, keep: usize, toks: &[u32]) -> anyhow::Result<()> {
        self.check_reload()?;
        ensure!(self.stream.is_none(), "speculative rollback is not supported with dense layer streaming");
        if let Some(df) = self.dflash.as_mut() {
            df.pend_ctx = keep;
        }
        if !self.has_delta() {
            return self.rollback(start, keep);
        }
        let nsnap = self.nsnap;
        if keep <= nsnap {
            return self.rollback(start, keep);
        }
        self.rollback(start, nsnap)?;
        let rem = &toks[nsnap..keep];
        self.verify_run(rem)?;
        let t = self.tail();
        let _ = t.finish(rem.len(), gq_min(self.pos, rem.len()), None)?;
        t.gpu.sync()?;
        self.after_forward(rem.len())?;
        self.history_push_all(rem);
        Ok(())
    }

    /// Return to the state of the last `save_state`.
    pub fn restore_state(&mut self) -> anyhow::Result<()> {
        self.check_stream_ready()?;
        ensure!(
            !self.stream.as_ref().is_some_and(|stream| !stream.saved_valid),
            "no valid dense stream checkpoint; save state after a successful forward"
        );
        self.stream_operation(Self::restore_state_inner)
    }

    pub(super) fn restore_state_inner(&mut self) -> anyhow::Result<()> {
        let g = &self.gpu;
        let mut it = self.saved.iter();
        for l in &self.layers {
            if let Mixer::Delta { conv, s, .. } = &l.mixer {
                let (conv, s) = (&conv[self.cur], &s[self.cur]);
                let (bc, bs) = it.next().ok_or_else(|| anyhow::anyhow!("restore_state without save_state"))?;
                g.dtod(bc, 0, conv, 0, conv.len())?;
                g.dtod(bs, 0, s, 0, s.len())?;
            }
        }
        self.pos = self.saved_pos;
        // The token history follows the state: a restore rewinds the sequence too. Callers that install a whole
        // sequence set `saved_pos` and `history` together first, so this truncates nothing there.
        self.history.truncate(self.saved_pos);
        if let Some(pr) = &self.ple_ring { let (r, sr) = &pr[self.cur]; g.dtod(sr, 0, r, 0, r.len())?; }
        if let Some(q) = &self.qsa { let (r, sr) = (&q.ring[self.cur], &q.saved[self.cur]); g.dtod(sr, 0, r, 0, r.len())?; }
        self.ple_prev = self.saved_ple_prev;
        // The draft head's entries before the saved position are still the ones its prompt fill wrote (see `mtp_synced`).
        if let Some(h) = self.mtp.as_mut() {
            let dst = h.eagle.as_ref().map_or(&self.x, |e| &e.cur_g);
            g.dtod(&h.saved_x, 0, dst, 0, h.saved_x.len())?;
            h.pos = self.pos.saturating_sub(1);
            h.pend.clear();
            h.adapt_window = 0x0FFF;
            h.adapt_skip = 0;
        }
        if let Some(df) = self.dflash.as_mut() {
            df.pos = self.pos;
            df.pend_ctx = 0;
        }
        for r in &mut self.rpc { r.send(rpc::RESTORE_STATE, &[])?; }
        if let Some(n) = self.next.as_mut() { n.restore_state()?; }
        // `saved_x` just went back to row 0 of `x`; keep it as this slot's draft row too.
        if self.mtp.is_some() { self.stash_draft_rows(0)?; }
        Ok(())
    }

    /// Whether the draft head holds an entry for each token after the first (it is one entry behind the main model):
    /// prefill then extends it with the prompt, so its drafts see the whole context.
    fn mtp_synced(&self) -> bool { let t = self.tail(); t.mtp.as_ref().is_some_and(|h| h.pend.is_empty() && h.pos + 1 == t.pos.max(1)) }

    /// Whether the QSA rows of a forward of `nt` tokens select with the backend's multi-block kernels: from
    /// `Backend::qsa_par_min` positions on, counted as the positions the rows reach or the K/V window they select in,
    /// and only once the last row has more than `top` blocks (a dense row would pay the extra launches for nothing).
    /// It changes the launches of the forward, so `run` keys its graph by it. The draft head's layer and `step_rows`
    /// do not ask.
    fn qsa_par(&self, nt: usize) -> bool {
        let kw = self.kv_window().0;
        let n = if kw > 0 { kw } else { self.pos + nt };
        self.qsa.as_ref().is_some_and(|b| n >= self.gpu.qsa_par_min().max(4 * (b.top + 1)))
    }

    // Explicit handoff submits a route and waits on the host during the forward.
    fn forward_graph_allowed(&self) -> bool {
        self.graph_allowed() && !(self.worker.is_some() && !self.expert_fast_path() && self.gpu.moe_explicit_handoff())
    }

    /// Run the forward of `nt` tokens as a recorded graph (graph key `nt` and the attention regime), recorded on first use.
    #[cfg(test)]
    pub(crate) fn run_test_graph(&self) -> anyhow::Result<()> { self.run(1) }

    fn run(&self, nt: usize) -> anyhow::Result<()> {
        self.ensure_expert_caches_available()?;
        let gq = gq_min(self.pos, nt);
        // The paged pool's per-layer coordination (the selection read-back + the stream-ins) runs inside the forward
        // and needs host copies, which a recorded graph cannot carry: a paged model's forward records directly.
        if self.forward_graph_allowed() && self.kvrt.is_none() {
            // The RoPE path (fused, offset positions, M-RoPE) is part of the recorded ops.
            let rope = if self.mrope { 2 } else { (self.rope_offset != 0) as u64 } | (self.windowed(self.cur) as u64) << 2;
            self.gpu.graph(self.graph_tag | nt as u64 | (gq as u32 as u64) << 8 | (self.cur as u64) << 40 | rope << 48 | (self.qsa_par(nt) as u64) << 52, &mut || self.forward(nt, gq, None))
        } else { self.forward(nt, gq, None) }
    }

    /// Enqueue (or record into a graph) the forward of `nt` tokens; per-token values come from `step_buf`. `from`:
    /// resume at that layer's MoE combine (see `finish`).
    fn forward(&self, nt: usize, gq: i32, from: Option<usize>) -> anyhow::Result<()> {
        self.ensure_expert_caches_available()?;
        // A resume keeps the marks of layers that already ran; a fresh forward starts clean.
        if from.is_none() { self.lora_applied.borrow_mut().clear(); }
        let c = &self.m.cfg;
        let (g, eps, ne, step) = (&self.gpu, c.eps, c.n_embd, self.step_buf.addr());
        let p = |n: &str| self.bufs[n].addr();
        let x = self.x.addr();
        let vg = self.verify_gemm(nt);
        let mut res = 0;
        // Nothing reads the stacks between layers but the next layer (no EAGLE features, no DFlash taps, no resume).
        let no_cvec = {
            #[cfg(feature = "cvec")] { self.cvec.is_none() }
            #[cfg(not(feature = "cvec"))] { true }
        };
        self.hc_defer.set(no_cvec && c.hc_n > 0 && from.is_none() && self.dflash.is_none() && self.mtp.as_ref().is_none_or(|h| h.eagle.is_none()));
        let flush = || -> anyhow::Result<()> {
            self.hc_defer.set(false);
            let pend = self.hc_pend.take();
            if pend != 0 { g.hc_write(x, pend, p("inj"), ne, c.hc_n, nt, true)?; }
            Ok(())
        };
        let start_layer = from.unwrap_or(self.first);
        self.prefetch_first_stream_layer(start_layer)?;
        for (i, l) in self.layers.iter().enumerate().skip(from.map_or(0, |il| il - self.first)) {
            let il = self.first + i;
            if from != Some(il) {
                if let Some(eg) = self.mtp.as_ref().and_then(|h| h.eagle.as_ref()) {
                    if let Some(idx) = eg.cfg.extract_layers.iter().position(|&el| el == il) {
                        if res != 0 { g.add(x, res, nt * ne)?; res = 0; }
                        g.batch(&mut || {
                            for r in 0..nt {
                                g.dtod(&self.x, 4 * r * ne, &eg.feat, 4 * (r * 3 + idx) * ne, 4 * ne)?;
                            }
                            Ok(())
                        })?;
                    }
                }
            }
            self.begin_stream_layer(il)?;
            res = self.layer(il, l, &self.x, 0, step, self.worker.as_ref(), nt, res, gq, from == Some(il), false, None)?;
            #[cfg(feature = "cvec")]
            if let Some(cv) = &self.cvec && cv.covers(il) {
                if res != 0 { g.add(x, res, nt * ne)?; res = 0; }
                let (on_addr, on_stride) = cv.active_on(!self.rows.is_empty());
                let (target, hc_streams) = match &l.mhc {
                    Some((mk, _, _)) if mk & 2 == 0 => (p("mr"), c.mhc_streams),
                    Some(_) => (x, 1),
                    None => (x, c.hc_n.max(1)),
                };
                g.cvec_apply(target, cv.dir.addr(), cv.s.addr(), on_addr, cv.mode, il as i32, ne, hc_streams, nt, on_stride)?;
            }
            self.finish_stream_layer(il)?;
            #[cfg(test)]
            self.inject_stream_fault(StreamFault::BetweenLayers(il))?;
            #[cfg(test)]
            if self.fail_after_layer.get() == Some(il) { self.fail_after_layer.set(None); bail!("injected failure after layer {il}"); }
            if let Some(df) = &self.dflash {
                if let Some(idx) = df.cfg.target_layer_ids.iter().position(|&tl| tl == il) {
                    if res != 0 { g.add(x, res, nt * ne)?; res = 0; }
                    g.dflash_capture(&self.x, &df.feat, &df.dfg, &df.dfm, ne, c.hc_n, nt, idx, df.cfg.target_layer_ids.len())?;
                }
            }
        }
        flush()?;
        // A part without the head (one before another part, or an `rpc-worker`'s) leaves its rows in `x`.
        if self.output.is_none() { return if res != 0 { g.add(x, res, nt * ne) } else { Ok(()) }; }
        let out_w = self.output.as_ref().unwrap();
        // A dense rotated file's head reads the rotated h ("hr", quantized into "hq").
        let dense = self.hada.as_ref().zip(c.hadamard.as_ref()).filter(|(_, r)| r.dense);
        let out_use_xq = g.gemv_input(out_w.ty) == crate::backend::GemvInput::Q8_32;
        let out_gemm = vg && self.output_hc.is_none() && out_w.cols % 64 == 0 && dense.is_none();
        match (&self.output_norm, &self.output_hc) {
            (Some(on), _) => {
                let hq = if out_gemm || dense.is_some() || !out_use_xq { 0 } else { p("hq") };
                g.rms_norm_q(x, ne, on.ptr, p("h"), ne, ne, nt, eps, hq, res)?;
                if let Some((s, r)) = dense {
                    g.hadamard(p("h"), 0, s[0].addr(), 0, p("hr"), ne, r.block, nt)?;
                    g.quant_xq(p("hr"), ne, ne, nt, p("hq"))?;
                }
            }
            (None, Some(hr)) => self.hc_read(hr, x, nt, &self.hc_at(), None)?,
            _ => unreachable!(),
        }
        if let Some(eg) = self.mtp.as_ref().and_then(|h| h.eagle.as_ref()) {
            self.mv(&eg.fc, eg.feat.addr(), 3 * ne, eg.cur_g.addr(), ne, nt)?;
        }
        if let Some(df) = &self.dflash {
            let n_ids = df.cfg.target_layer_ids.len();
            if vg && df.fc.cols % 64 == 0 {
                g.gemm_dense(&df.fc, nt, df.feat.addr(), n_ids * ne, df.x.addr(), ne, 0)?;
            } else {
                self.mv(&df.fc, df.feat.addr(), n_ids * ne, df.x.addr(), ne, nt)?;
            }
            g.rms_norm(df.x.addr(), ne, df.hidden_norm.ptr, df.th.addr(), ne, ne, nt, df.cfg.eps)?;
        }
        let h_in = p(if dense.is_some() { "hr" } else { "h" });
        if out_gemm {
            g.gemm_dense(out_w, nt, p("h"), ne, self.logits.addr(), c.n_vocab, 0)?;
        } else {
            g.gemvq(out_w, h_in, ne, if out_use_xq { p("hq") } else { 0 }, self.logits.addr(), c.n_vocab, nt)?;
        }
        self.add_output_lora(h_in, nt, self.logits.addr())
    }

    /// Add runtime `output.weight` LoRA deltas (`mult * B (A h)`) onto `logits` (`nt` rows of `n_vocab`).
    fn add_output_lora(&self, h: u64, nt: usize, logits: u64) -> anyhow::Result<()> {
        if self.output_lora.is_empty() || nt == 0 {
            return Ok(());
        }
        let c = &self.m.cfg;
        let z = self.output_lora_zero.as_ref().unwrap().addr();
        let tmp = self.output_lora_tmp.as_ref().unwrap().addr();
        for d in &self.output_lora {
            self.gpu.lora_rows(d.a.addr(), d.b.addr(), d.rank, c.n_embd, c.n_vocab, 1, h, 0, nt, z, z, 0, d.mult, tmp, 1, logits)?;
        }
        Ok(())
    }

    /// Add runtime `output.weight` LoRA deltas onto shortlisted `logits` (`nt` rows of `n_out` indexed by `row_ids`).
    fn add_output_lora_subset(&self, h: u64, nt: usize, row_ids: u64, n_out: usize, logits: u64) -> anyhow::Result<()> {
        if self.output_lora.is_empty() || nt == 0 || n_out == 0 {
            return Ok(());
        }
        let c = &self.m.cfg;
        let z = self.output_lora_zero.as_ref().unwrap().addr();
        let tmp = self.output_lora_tmp.as_ref().unwrap().addr();
        for d in &self.output_lora {
            self.gpu.lora_rows_subset(d.a.addr(), d.b.addr(), d.rank, c.n_embd, c.n_vocab, 1, h, 0, nt, z, z, 0, d.mult, tmp, 1, row_ids, n_out, logits)?;
        }
        Ok(())
    }
    fn hc_at(&self) -> HcAt {
        let p = |n: &str| self.bufs.get(n).map_or(0, |b| b.addr());
        let hq = if self.gpu.gemv_input(GgmlType::Q4K) == crate::backend::GemvInput::Q8_32
            || self.gpu.gemv_input(GgmlType::Q8_0) == crate::backend::GemvInput::Q8_32
        {
            p("hq")
        } else {
            0
        };
        HcAt { xn: p("xn"), xnq: p("xnq"), lo: p("lo"), hg: p("hg"), inj: p("inj"), h: p("h"), hq, emb: p("emb"), pk: p("pk"), pq: p("pq"), pg: p("pg"), pn: p("pn"), pv: p("pv"), gemm: false }
    }

    /// y[t] = W x[t] for t < nt: GEMV, or a dense GEMM for `a.gemm`.
    fn hmv(&self, a: &HcAt, w: &GpuTensor, x: u64, xs: usize, y: u64, ys: usize, nt: usize) -> anyhow::Result<()> {
        if a.gemm { self.gpu.gemm_dense(w, nt, x, xs, y, ys, 0) } else { self.mv(w, x, xs, y, ys, nt) }
    }

    /// Hyper-connection read of the stacks at `r` (see `Model::hc_read`): the mixed vector into `a.h` (and `a.hq`),
    /// the injection weights into `a.inj`.
    /// `pre`: an `hc_write` of (`out`, `clear`) into the stacks to run first, fused with the norm.
    fn hc_read(&self, hr: &HcRead, r: u64, nt: usize, a: &HcAt, pre: Option<(u64, bool)>) -> anyhow::Result<()> {
        let (c, g) = (&self.m.cfg, &self.gpu);
        let (ne, hc, d) = (c.n_embd, c.hc_n, c.hc_n * c.n_embd);
        // The norm also quantizes its output for the down + inject GEMV, where the backend does both in one launch.
        let xq = if !a.gemm && hr.inject.is_some() && g.hc_norm_xq(ne) { a.xnq } else { 0 };
        // Prefill GEMMs on HIP: the norm also leaves xn quantized for the int8 GEMMs (`down`, then `inj` with SAME_X).
        // Keep the separate write + q8 norm for every chunk size: the fused kernel has no q8 output.
        // Prefill GEMMs on CUDA: the norm can also leave xn as f16 primed for the cuBLASLt GEMMs (`down`, then `inj`
        // with SAME_X); when it cannot (cuBLASLt off, capture, shape/cap, float weights), the plain norm runs.
        let hip_gemm = a.gemm && g.name() == "hip";
        let f16_gemm = a.gemm && hr.inject.is_some() && !hr.down.ty.float_x();
        let mut xq_done = false;
        let mut f16_done = false;
        match pre {
            Some((out, clear)) => {
                let cnt = self.hc_cnt.as_ref().filter(|b| nt <= b.len() / 4).map_or(0, |b| b.addr());
                if hip_gemm {
                    g.hc_write(r, out, a.inj, ne, hc, nt, clear)?;
                    xq_done = g.rms_norm_streams_q8(r, hr.norm.ptr, a.xn, ne, hc, nt, c.eps)?;
                    if !xq_done { g.rms_norm_streams(r, hr.norm.ptr, a.xn, ne, hc, nt, c.eps, 0)?; }
                } else {
                    if f16_gemm {
                        f16_done = g.hc_write_norm_f16(r, out, a.inj, hr.norm.ptr, a.xn, ne, hc, nt, clear, c.eps, cnt, xq)?;
                    }
                    if !f16_done {
                        g.hc_write_norm(r, out, a.inj, hr.norm.ptr, a.xn, ne, hc, nt, clear, c.eps, cnt, xq)?
                    }
                }
            }
            None => {
                if hip_gemm {
                    xq_done = g.rms_norm_streams_q8(r, hr.norm.ptr, a.xn, ne, hc, nt, c.eps)?;
                    if !xq_done { g.rms_norm_streams(r, hr.norm.ptr, a.xn, ne, hc, nt, c.eps, 0)?; }
                } else {
                    if f16_gemm {
                        f16_done = g.rms_norm_streams_f16(r, hr.norm.ptr, a.xn, ne, hc, nt, c.eps)?;
                    }
                    if !f16_done {
                        g.rms_norm_streams(r, hr.norm.ptr, a.xn, ne, hc, nt, c.eps, xq)?;
                    }
                }
            }
        }
        let mut silu_done = false;
        match &hr.inject {
            Some(inj) if a.gemm => {
                let down_act = if xq_done || f16_done { crate::backend::SAME_X } else { 0 };
                g.gemm_dense(&hr.down, nt, a.xn, d, a.lo, c.hc_rank, down_act)?;
                // a.xn still holds the rows `down` read: HIP/Vulkan int8 GEMMs keep them, and CUDA's `inj` reuses
                // the primed f16 (or the conversion `down` made). The injection reads the same normalized rows as down.
                g.gemm_dense(inj, nt, a.xn, d, a.inj, hc, crate::backend::SAME_X)?;
            }
            Some(inj) if g.gemvq2_silu(&hr.down, inj, a.xn, xq, a.lo, a.inj, 1.0 / hc as f32, nt)? => silu_done = true,
            Some(inj) => {
                // Pre-quantize wide multi-token `xn` once into unused `a.hg` (4*nt*d bytes >= 9/8*nt*d bytes)
                // so gemvn runs with 0 dynamic smem instead of re-quantizing across every block.
                let xq = if xq == 0 && nt >= 2 && d >= 4096 && d % 32 == 0
                    && g.gemv_input(hr.down.ty) == crate::backend::GemvInput::Q8_32
                {
                    g.quant_xq(a.xn, d, d, nt, a.hg)?;
                    a.hg
                } else { xq };
                g.gemvq2(&hr.down, inj, a.xn, d, xq, a.lo, a.inj, nt)?;
            }
            None => self.hmv(a, &hr.down, a.xn, d, a.lo, c.hc_rank, nt)?,
        }
        if !silu_done { g.hc_silu(a.lo, 1.0 / hc as f32, nt * c.hc_rank)?; }
        if a.gemm || !g.hc_up_mix_q(&hr.up, a.lo, a.xn, a.h, ne, hc, nt, a.hq)? {
            // Pre-quantize multi-token `a.lo` once into unused `a.hq` (written on the next line by hc_mix_q)
            // so gemvn skips redundant per-block quantizations and barriers on `hr.up`.
            if !a.gemm && nt >= 2 && a.hq != 0 && c.hc_rank <= ne && c.hc_rank % 32 == 0
                && g.gemv_input(hr.up.ty) == crate::backend::GemvInput::Q8_32
            {
                g.quant_xq(a.lo, c.hc_rank, c.hc_rank, nt, a.hq)?;
                g.gemvq(&hr.up, a.lo, c.hc_rank, a.hq, a.hg, d, nt)?;
            } else {
                self.hmv(a, &hr.up, a.lo, c.hc_rank, a.hg, d, nt)?;
            }
            g.hc_mix_q(a.xn, a.hg, a.h, ne, hc, nt, a.hq)?;
        }
        Ok(())
    }

    /// The PLE block (see `Model::ple`) on the stacks at `x`, PLE input in `a.emb`.
    /// `tile`: rows a PLE slice (`STRATA_PLE_TILE`, 0: the whole chunk, the untiled layout).
    fn ple(&self, pl: &Ple, x: u64, step: u64, nt: usize, a: &HcAt, tile: usize) -> anyhow::Result<()> {
        let c = &self.m.cfg;
        let g = self.gpu.as_ref();
        let ring = self.ple_ring.as_ref().unwrap();
        if self.rows.is_empty() {
            return ple_block(g, c, pl, x, a.emb, ring[self.cur].0.addr(), step, &self.ple_step, if tile > 0 { self.kv_row(self.pos) as i32 } else { 0 }, nt, tile, a);
        }
        ple_prep(g, c, pl, x, a.emb, nt, a)?;
        let d = c.hc_n * c.n_embd;
        // `step_rows`: each row convolves over its own slot's ring.
        for (r, &(sl, _)) in self.rows.iter().enumerate() {
            let o = (4 * r * d) as u64;
            g.ple_conv(x + o, a.pg + o, a.pn + o, pl.conv.ptr, ring[sl].0.addr(), step + 8 * r as u64, d, 1)?;
        }
        Ok(())
    }

    /// y[t] = W x[t] for t < nt (strides in floats).
    fn mv(&self, w: &GpuTensor, x: u64, xs: usize, y: u64, ys: usize, nt: usize) -> anyhow::Result<()> {
        if nt == 1 { self.gpu.gemv(w, x, y) } else { self.gpu.gemvn(w, x, xs, y, ys, nt) }
    }

    /// Last hidden state (before output_norm; the stack with hyper-connections) of the last `step`.
    pub fn hidden(&self) -> anyhow::Result<Vec<f32>> { self.check_reload()?; let t = self.tail(); t.gpu.get::<f32>(&t.x, 0, self.row_width()) }

    /// MTP draft: logits for the token after `token`, from hidden state `row` of the last `step` or `verify` (the
    /// position that predicted `token`). Mirrors `Model::mtp_step`; the draft head keeps its own position and KV cache.
    pub fn mtp_draft(&mut self, token: u32, row: usize) -> anyhow::Result<Vec<f32>> {
        self.check_reload()?;
        self.mtp_run_inner(&[token], self.row_ptr(row), true, false)?;
        let t = self.tail();
        Ok(t.gpu.get::<f32>(&t.logits, 0, self.m.cfg.n_vocab)?)
    }

    pub(super) fn dflash_commit_ctx(&mut self) -> anyhow::Result<()> {
        self.ensure_expert_caches_available()?;
        if self.next.is_some() {
            return self.tail_mut().dflash_commit_ctx();
        }
        let Some(df) = self.dflash.as_ref() else { return Ok(()) };
        if df.pend_ctx == 0 { return Ok(()); }
        let nt = df.pend_ctx;
        let start_pos = df.pos;
        anyhow::ensure!(start_pos + nt <= self.ctx, "dflash KV full ({} + {nt} > {})", start_pos, self.ctx);
        let steps: Vec<i32> = (0..nt).flat_map(|t| [(start_pos + t) as i32, 0]).collect();
        self.gpu.put(&steps, &df.ctx_step, 0)?;
        let key = 0xDFC0_0000_0000_0000u64 | nt as u64 | ((self.cur as u64) << 16);
        if self.graph_allowed() {
            self.gpu.graph(key, &mut || self.dflash_commit_forward(nt))?;
        } else {
            self.dflash_commit_forward(nt)?;
        }
        let df = self.dflash.as_mut().unwrap();
        df.pos += nt;
        df.pend_ctx = 0;
        Ok(())
    }

    fn dflash_commit_forward(&self, nt: usize) -> anyhow::Result<()> {
        let df = self.dflash.as_ref().unwrap();
        let dc = &df.cfg;
        let g = &self.gpu;
        let (ne, nkv, hd, eps) = (dc.n_embd, dc.n_head_kv, dc.head_dim, dc.eps);
        let kv = nkv * hd;
        let use_gemm = std::env::var_os("STRATA_DFLASH_GEMM").is_some_and(|v| v != "0") && nt >= 8 && df.layers[0].k.cols % 64 == 0;
        let hq = self.bufs["hq"].addr();
        if !use_gemm {
            g.quant_xq(df.th.addr(), ne, ne, nt, hq)?;
        }
        let off = |li: usize| (4 * li * nt * kv) as u64;
        if use_gemm {
            for (li, dl) in df.layers.iter().enumerate() {
                let first_act = if li == 0 { 0 } else { crate::backend::SAME_X };
                let o = off(li);
                g.gemm_dense(&dl.k, nt, df.th.addr(), ne, df.k_ctx.addr() + o, kv, first_act)?;
                g.gemm_dense(&dl.v, nt, df.th.addr(), ne, df.v_ctx.addr() + o, kv, crate::backend::SAME_X)?;
                g.rms_norm_rope_kv_with_params(
                    df.k_ctx.addr() + o, hd, dl.kn.ptr, df.k.addr() + o,
                    hd, nt * nkv, eps, nkv, dc.n_rot, df.ctx_step.addr(), &dc.rope,
                    df.v_ctx.addr() + o, dl.kc[self.cur].addr(), dl.vc[self.cur].addr(),
                )?;
            }
        } else {
            g.batch(&mut || {
                for (li, dl) in df.layers.iter().enumerate() {
                    let o = off(li);
                    g.gemvq2(&dl.k, &dl.v, df.th.addr(), ne, hq, df.k_ctx.addr() + o, df.v_ctx.addr() + o, nt)?;
                }
                Ok(())
            })?;
            g.batch(&mut || {
                for (li, dl) in df.layers.iter().enumerate() {
                    let o = off(li);
                    g.rms_norm_rope_kv_with_params(
                        df.k_ctx.addr() + o, hd, dl.kn.ptr, df.k.addr() + o,
                        hd, nt * nkv, eps, nkv, dc.n_rot, df.ctx_step.addr(), &dc.rope,
                        df.v_ctx.addr() + o, dl.kc[self.cur].addr(), dl.vc[self.cur].addr(),
                    )?;
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    fn dflash_block_forward(&self, b_len: usize, gq_swa: i32, gq_full: i32, greedy: bool) -> anyhow::Result<()> {
        let df = self.dflash.as_ref().unwrap();
        let dc = &df.cfg;
        let c = &self.m.cfg;
        let g = &self.gpu;
        let (ne, nh, nkv, hd, eps) = (dc.n_embd, dc.n_head, dc.n_head_kv, dc.head_dim, dc.eps);
        let kv = nkv * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        let use_gemm = std::env::var_os("STRATA_DFLASH_GEMM").is_some_and(|v| v != "0") && b_len >= 8 && df.layers[0].q.cols % 64 == 0;
        let hq = self.bufs["hq"].addr();
        let swa_step = df.step_swa.addr();
        let full_step = df.step_full.addr();
        let mut res = 0u64;

        let conv_prepare = |conv: Option<&DFlashConv>, in_buf: u64, is_gemm: bool, quantize: bool| -> anyhow::Result<u64> {
            let Some(cv) = conv else { return Ok(in_buf); };
            if is_gemm && cv.proj.cols % 64 == 0 {
                g.gemm_dense(&cv.proj, b_len, in_buf, ne, df.conv_dyn.addr(), cv.proj.rows, 0)?;
            } else {
                if is_gemm { g.quant_xq(in_buf, ne, ne, b_len, hq)?; }
                g.gemvq(&cv.proj, in_buf, ne, hq, df.conv_dyn.addr(), cv.proj.rows, b_len)?;
            }
            g.dflash2_conv(in_buf, df.conv_dyn.addr(), cv.base.ptr, df.h2.addr(), ne, dc.conv_group_size, dc.conv_kernel_size, b_len, 0)?;
            if quantize { g.quant_xq(df.h2.addr(), ne, ne, b_len, hq)?; }
            Ok(df.h2.addr())
        };
        let conv_finish = |conv: Option<&DFlashConv>, in_buf: u64| -> anyhow::Result<u64> {
            let Some(cv) = conv else { return Ok(in_buf); };
            g.dflash2_conv(in_buf, df.conv_dyn.addr(), cv.base.ptr, df.h2.addr(), ne, dc.conv_group_size, dc.conv_kernel_size, b_len, 1)?;
            Ok(df.h2.addr())
        };

        for dl in &df.layers {
            if use_gemm {
                g.rms_norm_q(df.x.addr(), ne, dl.attn_norm.ptr, df.h.addr(), ne, ne, b_len, eps, 0, res)?;
                res = 0;
                let q_in = conv_prepare(dl.attn_conv.as_ref(), df.h.addr(), true, false)?;
                g.gemm_dense(&dl.q, b_len, q_in, ne, df.q.addr(), nh * hd, 0)?;
                g.batch(&mut || {
                    g.gemm_dense(&dl.k, b_len, q_in, ne, df.k_ctx.addr(), kv, crate::backend::SAME_X)?;
                    g.gemm_dense(&dl.v, b_len, q_in, ne, df.v_ctx.addr(), kv, crate::backend::SAME_X)
                })?;
            } else {
                g.rms_norm_q(df.x.addr(), ne, dl.attn_norm.ptr, df.h.addr(), ne, ne, b_len, eps, hq, res)?;
                res = 0;
                let q_in = conv_prepare(dl.attn_conv.as_ref(), df.h.addr(), false, true)?;
                g.batch(&mut || {
                    g.gemvq(&dl.q, q_in, ne, hq, df.q.addr(), nh * hd, b_len)?;
                    g.gemvq2(&dl.k, &dl.v, q_in, ne, hq, df.k_ctx.addr(), df.v_ctx.addr(), b_len)
                })?;
            }

            g.rms_norm_rope_qk_with_params(
                df.q.addr(), hd, dl.qn.ptr, df.q.addr(), b_len * nh, nh,
                df.k_ctx.addr(), dl.kn.ptr, df.k.addr(), b_len * nkv, nkv,
                hd, eps, dc.n_rot, swa_step, &dc.rope,
                df.v_ctx.addr(), dl.kc[self.cur].addr(), dl.vc[self.cur].addr(),
            )?;

            let (attn_step, attn_gq, win) = if dl.is_swa && dc.conv_kernel_size == 0 {
                (swa_step, gq_swa, dc.sliding_window)
            } else if dl.is_swa {
                (full_step, gq_full, dc.sliding_window)
            } else {
                (full_step, gq_full, 0)
            };
            g.attn_decode_q(
                df.q.addr(), dl.kc[self.cur].addr(), dl.vc[self.cur].addr(), 0,
                df.att.addr(), df.attp.addr(), attn_step, nh, nkv, hd,
                scale, attn_gq, b_len, 0, 0, 0, 0, win,
            )?;

            if use_gemm && dl.o.cols % 64 == 0 {
                let post_res = if dl.attn_conv.is_some() {
                    g.gemm_dense(&dl.o, b_len, df.att.addr(), nh * hd, self.bufs["mix"].addr(), ne, 0)?;
                    conv_finish(dl.attn_conv.as_ref(), self.bufs["mix"].addr())?
                } else {
                    g.gemm_dense(&dl.o, b_len, df.att.addr(), nh * hd, df.x.addr(), ne, 2)?;
                    0
                };
                g.rms_norm_q(df.x.addr(), ne, dl.post_norm.ptr, df.h.addr(), ne, ne, b_len, eps, 0, post_res)?;
                let m_in = conv_prepare(dl.mlp_conv.as_ref(), df.h.addr(), true, false)?;
                g.gemm_dense(&dl.gate, b_len, m_in, ne, df.ge.addr(), dc.n_ff, 0)?;
                g.gemm_dense(&dl.up, b_len, m_in, ne, df.ge.addr(), dc.n_ff, 1 | crate::backend::SAME_X)?;
                if dl.down.cols % 64 == 0 && dl.mlp_conv.is_none() {
                    g.gemm_dense(&dl.down, b_len, df.ge.addr(), dc.n_ff, df.x.addr(), ne, 2)?;
                } else if dl.down.cols % 64 == 0 {
                    g.gemm_dense(&dl.down, b_len, df.ge.addr(), dc.n_ff, self.bufs["ye"].addr(), ne, 0)?;
                    res = conv_finish(dl.mlp_conv.as_ref(), self.bufs["ye"].addr())?;
                } else {
                    g.quant_xq(df.ge.addr(), dc.n_ff, dc.n_ff, b_len, self.bufs["ffq"].addr())?;
                    g.gemvq(&dl.down, df.ge.addr(), dc.n_ff, self.bufs["ffq"].addr(), self.bufs["ye"].addr(), ne, b_len)?;
                    res = conv_finish(dl.mlp_conv.as_ref(), self.bufs["ye"].addr())?;
                }
            } else {
                let attq = self.bufs["attq"].addr();
                g.quant_xq(df.att.addr(), nh * hd, nh * hd, b_len, attq)?;
                g.gemvq(&dl.o, df.att.addr(), nh * hd, attq, self.bufs["mix"].addr(), ne, b_len)?;
                let post_res = conv_finish(dl.attn_conv.as_ref(), self.bufs["mix"].addr())?;
                g.rms_norm_q(df.x.addr(), ne, dl.post_norm.ptr, df.h.addr(), ne, ne, b_len, eps, hq, post_res)?;
                let m_in = conv_prepare(dl.mlp_conv.as_ref(), df.h.addr(), false, true)?;
                g.batch(&mut || g.gemvq2(&dl.gate, &dl.up, m_in, ne, hq, df.ge.addr(), df.ue.addr(), b_len))?;
                let dq = if dl.down.ty.float_x() || (g.name() == "vulkan" && g.gemv_input(dl.down.ty) == crate::backend::GemvInput::F32) {
                    g.swiglu(df.ge.addr(), df.ue.addr(), b_len * dc.n_ff)?;
                    0
                } else {
                    g.swiglu_q(df.ge.addr(), df.ue.addr(), dc.n_ff, b_len, self.bufs["ffq"].addr())?
                };
                g.gemvq(&dl.down, df.ge.addr(), dc.n_ff, dq, self.bufs["ye"].addr(), ne, b_len)?;
                res = conv_finish(dl.mlp_conv.as_ref(), self.bufs["ye"].addr())?;
            }
        }

        let n_draft = b_len - 1;
        // A DSpark draft (markov head present => sample_from_anchor training) puts the first draft token at slot 0
        // (the anchor position) and draft i+1 at mask slot i, so its logits start at row 0; classic DFlash skips the
        // anchor slot and reads the mask slots from row 1. Gate on the markov head, not the raw metadata flag: the
        // flag defaults to true when absent, which classic DFlash files also lack.
        let row_off = if df.markov.is_some() { 0 } else { 4 * ne as u64 };
        let x_draft = df.x.addr() + row_off;
        let res_draft = if res != 0 { res + row_off } else { 0 };
        let out_w = self.output.as_ref().unwrap();
        let use_short = greedy && df.use_short.get() && df.short.is_some();
        let out_gemm = !use_short
            && std::env::var_os("STRATA_DFLASH_GEMM").is_some_and(|v| v != "0")
            && n_draft >= 8
            && out_w.cols % 64 == 0;
        g.rms_norm_q(x_draft, ne, df.norm.ptr, df.h.addr(), ne, ne, n_draft, eps, if out_gemm { 0 } else { hq }, res_draft)?;
        if let Some(sel) = &df.selector {
            if out_gemm {
                g.quant_xq(df.h.addr(), ne, ne, n_draft, hq)?;
            }
            g.gemvq(&sel.hidden_proj, df.h.addr(), ne, hq, sel.h_proj.addr(), sel.rank, n_draft)?;
        }
        if use_short {
            let sl = df.short.as_ref().unwrap();
            g.gemv_rows_n(out_w, df.h.addr(), ne, hq, sl.buf.addr(), sl.ids.len(), self.logits.addr(), n_draft)?;
            self.add_output_lora_subset(df.h.addr(), n_draft, sl.buf.addr(), sl.ids.len(), self.logits.addr())?;
            if df.selector.is_none() && df.markov.is_none() {
                g.argmax_rows(self.logits.addr(), sl.ids.len(), n_draft, self.amax.addr())?;
            }
        } else if out_gemm {
            g.gemm_dense(out_w, n_draft, df.h.addr(), ne, self.logits.addr(), c.n_vocab, 0)?;
            self.add_output_lora(df.h.addr(), n_draft, self.logits.addr())?;
            if greedy && df.selector.is_none() && df.markov.is_none() {
                g.argmax_rows(self.logits.addr(), c.n_vocab, n_draft, self.amax.addr())?;
            }
        } else {
            g.gemvq(out_w, df.h.addr(), ne, hq, self.logits.addr(), c.n_vocab, n_draft)?;
            self.add_output_lora(df.h.addr(), n_draft, self.logits.addr())?;
            if greedy && df.selector.is_none() && df.markov.is_none() {
                g.argmax_rows(self.logits.addr(), c.n_vocab, n_draft, self.amax.addr())?;
            }
        }
        Ok(())
    }

    /// Parallel block-diffusion speculative step using DFlash: generates `b_len - 1` draft tokens in one forward pass
    /// over `6` DFlash layers, verifies all `b_len` tokens `[t, d_1..]` on the target model in parallel, and
    /// preserves lossless output (`--temp 0` greedy / `--temp > 0` Leviathan residual rejection sampling).
    pub fn dflash_spec_step(&mut self, t: u32, smp: &mut Sampler) -> anyhow::Result<(Vec<u32>, u32, usize)> {
        self.check_reload()?;
        self.ensure_expert_caches_available()?;
        let cap_delta = if self.has_delta() { self.nsnap } else { self.tmax() - 1 };
        let ov = std::env::var("STRATA_DFLASH_BLOCK").ok().and_then(|s| s.parse::<usize>().ok());
        // Acceptance-following draft length (the #154 controller): `STRATA_DFLASH_GATE` replaces the fixed
        // `--mtp` depth (and the block ladder) with a length that ramps on acceptance within the
        // `--mtp` / block-size cap, and pauses drafting after a wholly rejected draft.
        let gate_on = ov.is_none()
            && std::env::var_os("STRATA_DFLASH_GATE").is_some_and(|v| v != "0");
        // Warn once if gate is enabled but --mtp is 0 (gate would never draft)
        if gate_on && self.k == 0 {
            static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                crate::say!("warning: STRATA_DFLASH_GATE=1 requires --mtp > 0; gate will not draft without it");
            }
        }
        let max_k = self.tail().dflash.as_ref().map_or(0, |df| {
            if gate_on {
                let mut g = df.gate.get();
                let d = g.take(dflash_gate_max(self.k, df.cfg.block_size));
                df.gate.set(g);
                d
            } else {
                let blk = match ov {
                    Some(v) => v,
                    None => df.cur_block.get().min(self.k + 1),
                };
                blk.clamp(2, df.cfg.block_size) - 1
            }
        }).min(cap_delta).min(self.tmax() - 1);
        let k_eff = self.ctx.saturating_sub(self.pos + 1).min(max_k);
        if k_eff == 0 || self.rope_offset != 0 || self.tail().dflash.is_none() {
            let next = if smp.is_raw_greedy() { self.step_greedy(t)? } else { smp.pick(&self.step(t)?)? as u32 };
            return Ok((vec![t], next, 0));
        }

        self.dflash_commit_ctx()?;
        let start = self.pos;
        let b_len = k_eff + 1;

        let (mask_id, emb_scale, out_mult) = {
            let df = self.tail().dflash.as_ref().unwrap();
            (df.cfg.mask_token_id, df.cfg.input_embedding_scale, df.cfg.output_multiplier)
        };
        let t_emb = self.m.embed(t);
        let mask_emb = self.m.embed(mask_id);
        let mut x_host = Vec::with_capacity(b_len * t_emb.len());
        if (emb_scale - 1.0).abs() < 1e-6 {
            x_host.extend_from_slice(&t_emb);
            for _ in 0..k_eff { x_host.extend_from_slice(&mask_emb); }
        } else {
            for &v in &t_emb { x_host.push(v * emb_scale); }
            for _ in 0..k_eff {
                for &v in &mask_emb { x_host.push(v * emb_scale); }
            }
        }
        let swa_steps: Vec<i32> = (0..b_len).flat_map(|i| [(start + i) as i32, 0]).collect();
        let full_pos = (start + b_len - 1) as i32;
        let full_steps: Vec<i32> = (0..b_len).flat_map(|_| [full_pos, 0]).collect();
        let gq_swa = gq_min(start, b_len);
        let gq_full = gq_min(start + b_len - 1, 1);
        let greedy = smp.temp <= 0.0;
        let use_short = greedy && self.tail().dflash.as_ref().is_some_and(|df| df.use_short.get() && df.short.is_some());

        {
            let tail = self.tail();
            let df = tail.dflash.as_ref().unwrap();
            tail.gpu.put(&x_host, &df.x, 0)?;
            tail.gpu.put(&swa_steps, &df.step_swa, 0)?;
            tail.gpu.put(&full_steps, &df.step_full, 0)?;
            let key = 0xDFB0_0000_0000_0000u64
                | (b_len as u64)
                | ((gq_swa == 0) as u64) << 8
                | ((gq_full == 0) as u64) << 9
                | (u64::from(greedy)) << 10
                | (u64::from(use_short)) << 11
                | ((tail.cur as u64) << 16);
            if !tail.lora_host {
                tail.gpu.graph(key, &mut || tail.dflash_block_forward(b_len, gq_swa, gq_full, greedy))?;
            } else {
                tail.dflash_block_forward(b_len, gq_swa, gq_full, greedy)?;
            }
            // Optional looped multi-step DFlash refinement (`STRATA_DFLASH_STEPS=2..4`): re-anchors the prefix of
            // the diffusion block with Pass-1 predicted embeddings and re-runs the shared 6-layer block drafter.
            // Skipped for DSpark (markov head present) due to different row layout.
            let refine_steps = std::env::var("STRATA_DFLASH_STEPS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(1)
                .clamp(1, 4);
            if greedy && refine_steps > 1 && k_eff >= 4 && df.markov.is_none() {
                let ne_df = t_emb.len();
                let short_ids = if use_short { df.short.as_ref().map(|s| s.ids.as_slice()) } else { None };
                for pass in 1..refine_steps {
                    let am_pass = tail.gpu.get::<i32>(&tail.amax, 0, k_eff)?;
                    let anchor = ((k_eff * pass) / refine_steps).clamp(1, k_eff - 1);
                    for i in 0..anchor {
                        let tok_i = short_ids.map_or(am_pass[i] as u32, |ids| ids[am_pass[i] as usize]);
                        let emb_i = self.m.embed(tok_i);
                        let dst = &mut x_host[(i + 1) * ne_df..(i + 2) * ne_df];
                        if (emb_scale - 1.0).abs() < 1e-6 {
                            dst.copy_from_slice(&emb_i);
                        } else {
                            for (d, &v) in dst.iter_mut().zip(&emb_i) {
                                *d = v * emb_scale;
                            }
                        }
                    }
                    tail.gpu.put(&x_host, &df.x, 0)?;
                    if !tail.lora_host {
                        tail.gpu.graph(key, &mut || tail.dflash_block_forward(b_len, gq_swa, gq_full, greedy))?;
                    } else {
                        tail.dflash_block_forward(b_len, gq_swa, gq_full, greedy)?;
                    }
                }
            }
        }

        let n_voc = self.m.cfg.n_vocab;
        let mut toks = Vec::with_capacity(b_len);
        toks.push(t);
        let mut q_dists = Vec::new();
        if let Some(sel) = &self.tail().dflash.as_ref().unwrap().selector {
            let tail = self.tail();
            let short_ids = if use_short { tail.dflash.as_ref().and_then(|d| d.short.as_ref()).map(|s| s.ids.as_slice()) } else { None };
            let row_len = short_ids.map_or(n_voc, |ids| ids.len());
            let k_top = sel.top_k.min(row_len).max(1);
            static CPU_TOPK_FORCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            static TOPK_CHECK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let cpu_topk_force = *CPU_TOPK_FORCE.get_or_init(|| {
                std::env::var_os("STRATA_DFLASH_CPU_TOPK").is_some_and(|v| !v.is_empty() && v != "0")
            });
            let topk_check = *TOPK_CHECK.get_or_init(|| {
                std::env::var_os("STRATA_DFLASH_TOPK_CHECK").is_some_and(|v| !v.is_empty() && v != "0")
            });
            let gpu_topk = if !cpu_topk_force {
                tail.gpu.topk_rows(tail.logits.addr(), row_len, k_eff, k_top)?
            } else {
                None
            };
            let h_proj = tail.gpu.get::<f32>(&sel.h_proj, 0, k_eff * sel.rank)?;
            let (sel_toks, sel_qdists) = if let Some(topk) = gpu_topk
                .filter(|t| t.len() == k_eff * k_top && t.iter().all(|&(idx, _)| (idx as usize) < row_len))
            {
                let res = sel.select_path_topk(t, k_eff, &topk, k_top, short_ids, &h_proj, out_mult, smp)?;
                if topk_check && smp.temp <= 0.0 {
                    let raw_logits = tail.gpu.get::<f32>(&tail.logits, 0, k_eff * row_len)?;
                    let cpu_res = sel.select_path(t, k_eff, &raw_logits, row_len, short_ids, &h_proj, out_mult, smp)?;
                    if res.0 != cpu_res.0 {
                        crate::say!("TOPK_CHECK MISMATCH: gpu={:?} cpu={:?}", res.0, cpu_res.0);
                    }
                }
                res
            } else {
                let raw_logits = tail.gpu.get::<f32>(&tail.logits, 0, k_eff * row_len)?;
                sel.select_path(t, k_eff, &raw_logits, row_len, short_ids, &h_proj, out_mult, smp)?
            };
            toks.extend_from_slice(&sel_toks);
            q_dists = sel_qdists;
        } else if greedy {
            let tail = self.tail();
            let mk = tail.dflash.as_ref().and_then(|d| d.markov.as_ref());
            let short_ids = if use_short { tail.dflash.as_ref().and_then(|d| d.short.as_ref()).map(|s| s.ids.as_slice()) } else { None };
            if let Some(mk) = mk {
                // Confidence-head gating (llama.cpp's --spec-draft-p-min, greedy only): gate each proposed
                // position on sigmoid(conf_proj·[h(i); markov_w1[prev(i)]] + b) and truncate the block below
                // the threshold. h = the draft's normalized hidden rows the logits came from (read back once
                // per step); STRATA_DFLASH_PMIN=0 (default) keeps the gate off.
                let p_min = std::env::var("STRATA_DFLASH_PMIN").ok().and_then(|s| s.parse::<f32>().ok()).unwrap_or(0.0);
                let conf_h = if p_min > 0.0 && mk.conf.is_some() {
                    let df = tail.dflash.as_ref().unwrap();
                    Some(tail.gpu.get::<f32>(&df.h, 0, k_eff * t_emb.len())?)
                } else {
                    None
                };
                let mut prev = t;
                let mut row = vec![0f32; mk.rank];
                for i in 0..k_eff {
                    let rb = mk.w1_ty.row_bytes(mk.rank as u64);
                    let off = prev as usize * rb;
                    crate::quant::dequant_row(mk.w1_ty, &mk.w1_raw[off..off + rb], &mut row);
                    if let (Some(h), Some((cw, cb))) = (conf_h.as_ref(), mk.conf.as_ref()) {
                        let ne_df = t_emb.len();
                        let dot = cw.iter()
                            .zip(h[i * ne_df..(i + 1) * ne_df].iter().chain(row.iter()))
                            .map(|(a, b)| a * b)
                            .sum::<f32>();
                        if 1.0 / (1.0 + (-(dot + cb)).exp()) < p_min {
                            break;
                        }
                    }
                    tail.gpu.put(&row, &mk.w1buf, 0)?;
                    tail.gpu.gemvq(&mk.w2, mk.w1buf.addr(), mk.rank, 0, mk.bias.addr(), n_voc, 1)?;
                    let row_ptr = tail.logits.addr() + (i * n_voc * 4) as u64;
                    tail.gpu.add(row_ptr, mk.bias.addr(), n_voc)?;
                    tail.gpu.argmax_rows(row_ptr, n_voc, 1, mk.amax.addr())?;
                    let idx = tail.gpu.get::<i32>(&mk.amax, 0, 1)?[0] as u32;
                    toks.push(idx);
                    prev = idx;
                }
            } else {
                let am = tail.gpu.get::<i32>(&tail.amax, 0, k_eff)?;
                for x in am {
                    toks.push(short_ids.map_or(x as u32, |ids| ids[x as usize]));
                }
            }
        } else {
                // Sampling path: markov correction is not applied (greedy-only limitation).
                // Rejection sampling still preserves losslessness, but acceptance will be below
                // the author's greedy measurements when --temp > 0 on a DSpark file.
                let tail = self.tail();
                let mut raw = tail.gpu.get::<f32>(&tail.logits, 0, k_eff * n_voc)?;
                if (out_mult - 1.0).abs() > 1e-6 {
                    for v in &mut raw { *v *= out_mult; }
                }
                q_dists.reserve(k_eff);
                for row in raw.chunks_exact(n_voc) {
                    let (d_i, q_i) = smp.draft_dist(row)?;
                    toks.push(d_i);
                    q_dists.push(q_i);
                }
        }

        let k_prop = toks.len() - 1;
        let (n, next) = if smp.is_raw_greedy() {
            self.verify_greedy(&toks, |am| (0..k_prop).take_while(|&i| am[i] == toks[i + 1]).count())?
        } else if greedy {
            self.verify_spec_sampled(&toks, smp)?
        } else {
            let l = self.verify(&toks)?;
            let mut n = 0;
            loop {
                if n == k_prop { break (n, smp.pick(&l[n])? as u32); }
                match smp.accept_dist(&l[n], toks[n + 1] as usize, &q_dists[n])? {
                    None => n += 1,
                    Some(x) => break (n, x as u32),
                }
            }
        };

        self.drafts.0 += k_prop;
        self.drafts.1 += n;
        if n < k_prop { self.rollback(start, n + 1)?; }
        if gate_on
            && let Some(df) = &self.tail().dflash
        {
            let cap = dflash_gate_max(self.k, df.cfg.block_size);
            let mut g = df.gate.get();
            g.feedback(k_prop, n, cap);
            df.gate.set(g);
        }
        if !gate_on && ov.is_none()
            && let Some(df) = &self.tail().dflash
        {
            let cur = df.cur_block.get().min(df.cfg.block_size);  // not clamp(8, ..): a block size under 8 would panic
            if df.cfg.block_size == 8 && df.selector.is_some() && self.k > 1 && self.has_offloaded_experts() {
                let (block, streak) = dflash_probe(cur, df.low_streak.get(), n);
                df.cur_block.set(block);
                df.low_streak.set(streak);
            } else if cur <= 8 {
                if n >= 6 || n == k_prop {
                    df.cur_block.set(12.min(df.cfg.block_size));
                }
                df.low_streak.set(0);
            } else if cur <= 12 {
                if n >= 9 || n == k_prop {
                    df.cur_block.set(16.min(df.cfg.block_size));
                    df.low_streak.set(0);
                } else if n <= 4 {
                    let s = df.low_streak.get() + 1;
                    if s >= 2 {
                        df.cur_block.set(8.min(df.cfg.block_size));
                        df.low_streak.set(0);
                    } else {
                        df.low_streak.set(s);
                    }
                } else {
                    df.low_streak.set(0);
                }
            } else if n <= 5 {
                let s = df.low_streak.get() + 1;
                if s >= 2 {
                    df.cur_block.set(12.min(df.cfg.block_size));
                    df.low_streak.set(0);
                } else {
                    df.low_streak.set(s);
                }
            } else {
                df.low_streak.set(0);
            }
        }
        toks.truncate(n + 1);
        Ok((toks, next, n))
    }

    /// Synchronize the standalone external draft model (`ext_draft`) with a fresh or cached prompt `tokens`.
    pub(super) fn ext_draft_sync_prompt(&mut self, tokens: &[u32]) -> anyhow::Result<()> {
        if self.next.is_some() {
            return self.tail_mut().ext_draft_sync_prompt(tokens);
        }
        let Some(ed) = self.ext_draft.as_mut() else { return Ok(()) };
        if tokens.is_empty() {
            ed.reset()?;
            self.ext_draft_pend.clear();
            return Ok(());
        }
        let prefix = &tokens[..tokens.len() - 1];
        let saved_len = ed.saved_ids.len();
        if saved_len > 0 && prefix.starts_with(&ed.saved_ids) && ed.saved_pos == saved_len {
            ed.restore_state()?;
            if prefix.len() > saved_len {
                ed.prefill_with(&prefix[saved_len..], &mut |_| Ok(()))?;
                ed.saved_ids.extend_from_slice(&prefix[saved_len..]);
                ed.save_state()?;
            }
        } else {
            ed.reset()?;
            if !prefix.is_empty() {
                ed.prefill_with(prefix, &mut |_| Ok(()))?;
                ed.saved_ids = prefix.to_vec();
                ed.save_state()?;
            }
        }
        self.ext_draft_pend = vec![tokens[tokens.len() - 1]];
        Ok(())
    }

    /// Speculative decode using a standalone external causal LM draft model (`--draft-model <model.gguf>`,
    /// e.g. `nvidia/Qwen3.5-4B-Qwen3.8-27B-Draft`). Preserves exact lossless output for both `--temp 0` (greedy)
    /// and `--temp > 0` (Leviathan residual rejection sampling).
    pub fn ext_draft_spec_step(&mut self, t: u32, smp: &mut Sampler) -> anyhow::Result<(Vec<u32>, u32, usize)> {
        self.check_reload()?;
        let cap_delta = if self.has_delta() { self.nsnap } else { self.tmax() - 1 };
        let k_eff = self.ctx.saturating_sub(self.pos + 1).min(self.k).min(cap_delta).min(self.tmax() - 1);
        if k_eff == 0 || self.rope_offset != 0 || self.tail().ext_draft.is_none() {
            let next = if smp.is_raw_greedy() { self.step_greedy(t)? } else { smp.pick(&self.step(t)?)? as u32 };
            return Ok((vec![t], next, 0));
        }
        let greedy = smp.temp <= 0.0;
        let mut toks = Vec::with_capacity(k_eff + 1);
        toks.push(t);
        let mut q_dists = Vec::new();
        {
            let tail = self.tail_mut();
            let mut pend = std::mem::take(&mut tail.ext_draft_pend);
            pend.push(t);
            let ed = tail.ext_draft.as_mut().unwrap();
            if greedy {
                let first_d = if pend.len() == 1 {
                    ed.step_greedy(pend[0])?
                } else if pend.len() <= ed.tmax() {
                    ed.verify_greedy(&pend, |_| pend.len() - 1)?.1
                } else {
                    for &pt in &pend[..pend.len() - 1] {
                        let _ = ed.step_greedy(pt)?;
                    }
                    ed.step_greedy(*pend.last().unwrap())?
                };
                toks.push(first_d);
            } else {
                let logits = if pend.len() == 1 {
                    ed.step(pend[0])?
                } else if pend.len() <= ed.tmax() {
                    ed.verify(&pend)?.pop().unwrap()
                } else {
                    let mut last_l = Vec::new();
                    for &pt in &pend {
                        last_l = ed.step(pt)?;
                    }
                    last_l
                };
                let (d0, q0) = smp.draft_dist(&logits)?;
                toks.push(d0);
                q_dists.push(q0);
            }
            ed.saved_ids.extend_from_slice(&pend);
            ed.save_state()?;
            for i in 1..k_eff {
                let prev_d = toks[i];
                if greedy {
                    toks.push(ed.step_greedy(prev_d)?);
                } else {
                    let l = ed.step(prev_d)?;
                    let (di, qi) = smp.draft_dist(&l)?;
                    toks.push(di);
                    q_dists.push(qi);
                }
            }
        }
        let start = self.pos;
        let (n, next) = if smp.is_raw_greedy() {
            self.verify_greedy(&toks, |am| (0..k_eff).take_while(|&i| am[i] == toks[i + 1]).count())?
        } else if greedy {
            self.verify_spec_sampled(&toks, smp)?
        } else {
            let l = self.verify(&toks)?;
            let mut n = 0;
            loop {
                if n == k_eff { break (n, smp.pick(&l[n])? as u32); }
                match smp.accept_dist(&l[n], toks[n + 1] as usize, &q_dists[n])? {
                    None => n += 1,
                    Some(x) => break (n, x as u32),
                }
            }
        };
        self.drafts.0 += k_eff;
        self.drafts.1 += n;
        if n < k_eff {
            self.rollback(start, n + 1)?;
        }
        {
            let tail = self.tail_mut();
            let ed = tail.ext_draft.as_mut().unwrap();
            if k_eff > 1 {
                if n == k_eff {
                    ed.saved_ids.extend_from_slice(&toks[1..k_eff]);
                    ed.save_state()?;
                    tail.ext_draft_pend = vec![toks[k_eff]];
                } else {
                    ed.restore_state()?;
                    tail.ext_draft_pend = toks[1..=n].to_vec();
                }
            } else {
                tail.ext_draft_pend = toks[1..=n].to_vec();
            }
        }
        toks.truncate(n + 1);
        Ok((toks, next, n))
    }

    /// Speculative decode with MTP or DFlash. `t` is the next token (picked from the last logits), predicted by hidden row `row`.
    /// Drafts `k` tokens after `t`, verifies [t, drafts..] in one forward and keeps the drafts up to the first one the
    /// main model rejects (`rollback`). Greedy picks the target's argmax of the verify forward, which can differ from plain
    /// `step` decoding at a near tie (other kernels, adaptive draft length); sampling keeps the exact target distribution.
    pub fn spec_step(&mut self, t: u32, row: usize, smp: &mut Sampler) -> anyhow::Result<(Vec<u32>, u32, usize)> {
        self.check_reload()?;
        if self.tail().dflash.is_some() {
            return self.dflash_spec_step(t, smp);
        }
        if self.tail().ext_draft.is_some() {
            return self.ext_draft_spec_step(t, smp);
        }
        let k = self.k;
        // No draft head (an image prompt dropped it, see `prefill_image`): plain steps.
        if self.pos + k + 1 > self.ctx || self.tail().mtp.is_none() {
            let next = if smp.is_raw_greedy() { self.step_greedy(t)? } else { self.step_sampled(t, smp)? };
            return Ok((vec![t], next, 0));
        }
        let partially_resident = self.parts().any(|p| p.cache.as_ref().is_some_and(|c| !c.fully_resident()));
        let adaptive = std::env::var_os("STRATA_MTP_ADAPT").is_none_or(|v| v != "0");
        let h = self.tail_mut().mtp.as_mut().unwrap();
        let mut first = std::mem::take(&mut h.pend);
        if first.len() != row { first.clear(); }
        first.push(t);
        let nf = first.len();
        let hp = h.pos + nf - 1;
        // Under `--parallel` the shared `x` may hold another slot's rows: use this slot's copy when it covers the
        // rows this draft pass reads (`pend` came back whole, so they start at row 0).
        let (stored, saved) = (h.nrows >= nf && row + 1 == nf, h.rows.addr());
        let hits12 = (h.adapt_window & 0x0FFF).count_ones();
        let hits6 = (h.adapt_window & 0x3F).count_ones();
        // `k` 0 (`decode` near its token limit): the head takes the tokens, nothing is drafted.
        if k == 0 || adaptive && h.adapt_skip > 0 {
            if k > 0 { h.adapt_skip -= 1; }
            let hid = if stored { saved } else { self.row_ptr(row + 1 - nf) };
            self.mtp_run(&first, hid, false)?;
            self.tail_mut().mtp.as_mut().unwrap().pos = hp + 1;
            let next = if smp.is_raw_greedy() {
                self.step_greedy(t)?
            } else {
                self.step_sampled(t, smp)?
            };
            return Ok((vec![t], next, 0));
        }
        let is_eagle = h.eagle.is_some();
        let k_eff = if adaptive {
            adaptive_draft_len(k, hits12, hits6, partially_resident, is_eagle)
        } else {
            k
        };
        let mut toks = vec![t];
        let mut hid = if stored { saved } else { self.row_ptr(row + 1 - nf) };
        for i in 0..k_eff {
            let d = if i == 0 { self.mtp_run(&first, hid, true)? } else { self.mtp_run(&toks[i..=i], hid, true)? };
            hid = self.tail().mtp.as_ref().unwrap().x.addr() + 4 * ((if i == 0 { nf } else { 1 } - 1) * self.row_width()) as u64;
            toks.push(d);
        }
        let start = self.pos;
        let (n, next) = if smp.is_raw_greedy() {
            self.verify_greedy(&toks, |am| (0..k_eff).take_while(|&i| am[i] == toks[i + 1]).count())?
        } else {
            self.verify_spec_sampled(&toks, smp)?
        };
        self.drafts.0 += k_eff;
        self.drafts.1 += n;
        if n < k_eff { self.rollback(start, n + 1)?; }
        // Draft head entries past t were made from draft hidden states: the next call redoes them from main rows.
        let h = self.tail_mut().mtp.as_mut().unwrap();
        h.pos = hp + 1;
        h.pend = toks[1..=n].to_vec();
        h.adapt_window = ((h.adapt_window << 1) | u16::from(n > 0)) & 0x0FFF;
        if adaptive && n == 0
            && adaptive_pause_after_miss(hits12, hits6, partially_resident, is_eagle)
        {
            h.adapt_skip = if is_eagle { 2 } else { 3 };
        }
        toks.truncate(n + 1);
        self.stash_draft_rows(n)?;
        Ok((toks, next, n))
    }

    /// The most tokens `hybrid_spec_step` drafts on a DeltaNet model; `--mtp` elsewhere.
    pub fn hybrid_drafts(&self) -> usize { if self.has_delta() { self.k.max(self.nsnap) } else { self.k } }

    /// Hybrid speculative decode combining context suffix/N-gram bursts (`NgramDrafter`) with DFlash / MTP / EAGLE3 drafting:
    /// uses zero-cost high-confidence suffix bursts when matched, falls back to `dflash_spec_step` / `spec_step` on misses,
    /// keeps DFlash KV / `MtpHead` synchronized across N-gram steps, and feeds verified tokens back into `NgramDrafter`.
    pub fn hybrid_spec_step(&mut self, t: u32, row: usize, smp: &mut Sampler) -> anyhow::Result<(Vec<u32>, u32, usize)> {
        self.check_reload()?;
        let max_draft = if self.has_delta() {
            self.nsnap
        } else {
            self.ngram.as_ref().map_or(self.k, |ng| ng.cfg.draft_max).min(self.tmax() - 1)
        };
        let room = self.ctx.saturating_sub(self.pos + 1).min(max_draft);
        if self.tail().dflash.is_some() {
            let (draft, order) = match self.ngram.as_mut() {
                Some(ng) if room > 0 => ng.draft_with_order(t, room),
                _ => (Vec::new(), 0),
            };
            // Only bypass DFlash when suffix/ngram has a full-block match (`len >= 14 && order >= 8`).
            let strong = draft.len() >= 14 && order >= 8;
            if strong {
                self.dflash_commit_ctx()?;
                let m = draft.len();
                let mut toks = Vec::with_capacity(1 + m);
                toks.push(t);
                toks.extend_from_slice(&draft);
                let start = self.pos;
                let (n, next) = if smp.is_raw_greedy() {
                    self.verify_greedy(&toks, |am| (0..m).take_while(|&i| am[i] == toks[i + 1]).count())?
                } else {
                    self.verify_spec_sampled(&toks, smp)?
                };
                self.drafts.0 += m;
                self.drafts.1 += n;
                if n < m { self.rollback_tokens(start, n + 1, &toks)?; }
                toks.truncate(n + 1);
                if let Some(ng) = self.ngram.as_mut() { ng.accept(&toks); }
                return Ok((toks, next, n));
            }
            let (toks, next, rw) = self.dflash_spec_step(t, smp)?;
            if let Some(ng) = self.ngram.as_mut() { ng.accept(&toks); }
            return Ok((toks, next, rw));
        }
        // On DeltaNet models n-grams draft only after a run of right guesses by the head (`Takeover`).
        let gated = self.has_delta() && self.tail().mtp.is_some();
        let mut draft = Vec::new();
        if let Some(ng) = self.ngram.as_mut() {
            let room = if gated { room.min(ng.takeover.room()) } else { room };
            draft = ng.draft(t, room);
            if room > 0 && draft.is_empty() { ng.takeover.ngram(0, 0); }
        }
        if draft.is_empty() {
            let before = self.drafts;
            let (toks, next, rw) = self.spec_step(t, row, smp)?;
            let (drafted, accepted) = (self.drafts.0 - before.0, self.drafts.1 - before.1);
            if let Some(ng) = self.ngram.as_mut() {
                ng.takeover.head(drafted, accepted);
                ng.accept(&toks);
            }
            return Ok((toks, next, rw));
        }
        if self.tail().ext_draft.is_some() {
            let m = draft.len();
            let mut toks = Vec::with_capacity(1 + m);
            toks.push(t);
            toks.extend_from_slice(&draft);
            let start = self.pos;
            let (n, next) = if smp.is_raw_greedy() {
                self.verify_greedy(&toks, |am| (0..m).take_while(|&i| am[i] == toks[i + 1]).count())?
            } else {
                self.verify_spec_sampled(&toks, smp)?
            };
            self.drafts.0 += m;
            self.drafts.1 += n;
            if n < m { self.rollback_tokens(start, n + 1, &toks)?; }
            toks.truncate(n + 1);
            self.tail_mut().ext_draft_pend.extend_from_slice(&toks);
            if let Some(ng) = self.ngram.as_mut() { ng.accept(&toks); }
            return Ok((toks, next, n));
        }
        if self.tail().mtp.is_none() { let (toks, next) = self.ngram_spec_step(t, smp)?; return Ok((toks, next, 0)); }
        // Advance the draft head over [pend.., t] using previous main hidden states before `verify` overwrites them.
        let h = self.tail_mut().mtp.as_mut().unwrap();
        let mut first = std::mem::take(&mut h.pend);
        if first.len() != row { first.clear(); }
        first.push(t);
        let nf = first.len();
        let hp = h.pos + nf - 1;
        // This slot's own rows, not the shared `x` another slot may have overwritten (`--parallel`).
        let (stored, saved) = (h.nrows >= nf && row + 1 == nf, h.rows.addr());
        let hid = if stored { saved } else { self.row_ptr(row + 1 - nf) };
        self.mtp_run(&first, hid, false)?;

        let m = draft.len();
        let mut toks = Vec::with_capacity(1 + m);
        toks.push(t);
        toks.extend_from_slice(&draft);
        let start = self.pos;
        let (n, next) = if smp.is_raw_greedy() {
            self.verify_greedy(&toks, |am| (0..m).take_while(|&i| am[i] == toks[i + 1]).count())?
        } else {
            self.verify_spec_sampled(&toks, smp)?
        };
        self.drafts.0 += m;
        self.drafts.1 += n;
        if n < m { self.rollback(start, n + 1)?; }
        let h = self.tail_mut().mtp.as_mut().unwrap();
        h.pos = hp + 1;
        h.pend = toks[1..=n].to_vec();
        if n > 0 {
            h.adapt_window = ((h.adapt_window << 1) | 1) & 0x0FFF;
            h.adapt_skip = 0;
        }
        toks.truncate(n + 1);
        self.stash_draft_rows(n)?;
        if let Some(ng) = self.ngram.as_mut() {
            ng.takeover.ngram(m, n);
            ng.accept(&toks);
        }
        Ok((toks, next, n))
    }

    /// Speculative decode with context N-gram / lookup cache drafting (`NgramDrafter`).
    /// When no N-gram match is found (`draft.is_empty()`), executes a normal 1-token decode step (`step_greedy` or `step`)
    /// with zero GPU overhead. When `m > 0` draft tokens are proposed, verifies `[t, draft..]` in a single pass and
    /// rolls back any rejected suffix via `rollback_tokens`.
    pub fn ngram_spec_step(&mut self, t: u32, smp: &mut Sampler) -> anyhow::Result<(Vec<u32>, u32)> {
        self.check_reload()?;
        let max_draft = if self.has_delta() && self.nsnap == 0 {
            0
        } else {
            self.ngram.as_ref().map_or(self.k, |ng| ng.cfg.draft_max.max(self.k)).min(self.tmax() - 1)
        };
        let room = self.ctx.saturating_sub(self.pos + 1).min(max_draft);
        let draft = match self.ngram.as_mut() {
            Some(ng) if room > 0 => ng.draft(t, room),
            _ => Vec::new(),
        };
        if draft.is_empty() {
            if let Some(ng) = self.ngram.as_mut() { ng.accept(&[t]); }
            let next = if smp.is_raw_greedy() {
                self.step_greedy(t)?
            } else {
                self.step_sampled(t, smp)?
            };
            return Ok((vec![t], next));
        }
        let m = draft.len();
        let mut toks = Vec::with_capacity(1 + m);
        toks.push(t);
        toks.extend_from_slice(&draft);
        let start = self.pos;
        let (n, next) = if smp.is_raw_greedy() {
            self.verify_greedy(&toks, |am| (0..m).take_while(|&i| am[i] == toks[i + 1]).count())?
        } else {
            self.verify_spec_sampled(&toks, smp)?
        };
        self.drafts.0 += m;
        self.drafts.1 += n;
        if n < m {
            self.rollback_tokens(start, n + 1, &toks)?;
        }
        toks.truncate(n + 1);
        if let Some(ng) = self.ngram.as_mut() {
            ng.accept(&toks);
        }
        Ok((toks, next))
    }

    /// Force-feed `tokens` sequentially while keeping `MtpHead` (`row` / `pend` / `pos`) and `NgramDrafter`
    /// synchronized with the KV cache. Used to inject `</think>\n\n` when `--thinking-budget` expires.
    pub fn force_tokens(&mut self, tokens: &[u32], row: &mut usize) -> anyhow::Result<Vec<f32>> {
        self.check_reload()?;
        let mut logits = Vec::new();
        for &t in tokens {
            if self.mtp.is_some() {
                let mut first = std::mem::take(&mut self.mtp.as_mut().unwrap().pend);
                if first.len() != *row { first.clear(); }
                first.push(t);
                let nf = first.len();
                let hp = self.mtp.as_ref().unwrap().pos + nf - 1;
                let hid = self.row_ptr(*row + 1 - nf);
                self.mtp_run(&first, hid, false)?;
                self.mtp.as_mut().unwrap().pos = hp + 1;
                *row = 0;
            }
            if self.tail().ext_draft.is_some() {
                self.tail_mut().ext_draft_pend.push(t);
            }
            logits = self.step(t)?;
        }
        if let Some(ng) = self.ngram.as_mut() { ng.accept(tokens); }
        Ok(logits)
    }

    /// Address of hidden row `row` of the last `step` or `verify`.
    fn row_ptr(&self, row: usize) -> u64 {
        let t = self.tail();
        let base = t.mtp.as_ref().and_then(|h| h.eagle.as_ref()).map_or_else(|| t.x.addr(), |e| e.cur_g.addr());
        base + 4 * (row * self.row_width()) as u64
    }

    /// Keep rows `0..=n` of the current slot's hidden state (`x`, or `eagle.cur_g`) for its next draft pass. The
    /// `--parallel` scheduler interleaves slots on the shared `x` buffer, so the next step must read a copy that
    /// no other slot's forward overwrites.
    fn stash_draft_rows(&mut self, n: usize) -> anyhow::Result<()> {
        let n = n.min(TMAX - 1);
        let d = self.row_width();
        let t = self.tail_mut();
        let Some(h) = t.mtp.as_mut() else { return Ok(()) };
        let src = h.eagle.as_ref().map_or(&t.x, |e| &e.cur_g);
        t.gpu.dtod(src, 0, &h.rows, 0, 4 * (n + 1) * d)?;
        h.nrows = n + 1;
        Ok(())
    }

    /// Floats per hidden row: n_embd, or the whole stack with hyper-connections.
    fn row_width(&self) -> usize { self.m.cfg.hc_n.max(1) * self.m.cfg.n_embd }

    /// Draft head on `tokens` with hidden states at `hid` (rows of n_embd), as one batch at the next draft positions;
    /// returns the argmax of the last token's logits (left in `logits` row 0), or 0 when `head` = false skips the head.
    fn mtp_run(&mut self, tokens: &[u32], hid: u64, head: bool) -> anyhow::Result<u32> {
        self.mtp_run_inner(tokens, hid, head, true)
    }

    fn mtp_run_inner(&mut self, tokens: &[u32], hid: u64, head: bool, allow_short: bool) -> anyhow::Result<u32> {
        self.ensure_expert_caches_available()?;
        if self.next.is_some() { return self.tail_mut().mtp_run_inner(tokens, hid, head, allow_short); }
        let nt = tokens.len();
        // The head's KV grows with the slot's (#150); under a paged pool with the head in it (kv_pl covers layer
        // n_layer), its written cells' pages go resident at the head's own position base instead — the eviction
        // write-backs and reloads land before the run, as every other ubatch's.
        let upto = self.mtp.as_ref().map_or(0, |h| h.pos) + nt;
        let head_paged = self.kvrt.is_some() && self.kv_pl.get(self.m.cfg.n_layer).is_some();
        if head_paged {
            let hpos = self.mtp.as_ref().unwrap().pos;
            self.kv_stream_ubatch(hpos, nt)?;
        } else {
            self.kv_need(self.cur, upto)?;
        }
        let c = &self.m.cfg;
        let Some(h) = self.mtp.as_mut() else { bail!("MTP head not loaded") };
        if h.pos + nt > self.ctx { bail!("context full ({} tokens; raise --ctx)", self.ctx); }
        let fast = h.eagle.is_some() || (self.cache.as_ref().is_some_and(|cache| cache.layer_fully_resident(c.n_layer)) && self.gpu.moe_mailbox_optional());
        let short_on = head && allow_short && h.eagle.is_none() && h.short.is_some() && h.use_short.get();
        let seq = match h.worker.as_mut() { Some(w) if !fast => w.begin(), _ => 0 };
        let g = &self.gpu;
        let emb: Vec<f32> = tokens.iter().flat_map(|&t| self.m.embed(t)).collect();
        g.put(&emb, &h.emb, 0)?;
        let steps: Vec<i32> = (0..nt).flat_map(|t| [(h.pos + t) as i32, seq as i32]).collect();
        g.put(&steps, &h.step_buf, 0)?;
        // The paged head's attention takes the non-fused rope path (the paged store splits it from the fused
        // norm+rope+store kernel), which reads its positions from `rope_buf`: the head's own history positions,
        // offset like the main model's rope buffer.
        if head_paged {
            let rp: Vec<i32> = (0..nt).flat_map(|t| [(h.pos + t) as i32 + self.rope_offset, seq as i32]).collect();
            g.put(&rp, &self.rope_buf, 0)?;
        }
        // `run` keys are token counts (below 8); the top bit keeps these keys apart from them.
        let gq = gq_min(h.pos, nt);
        let key = { let mut s = std::hash::DefaultHasher::new(); (hid, nt, head, gq, self.cur, short_on).hash(&mut s); s.finish() | 1 << 63 };
        let handoff = h.worker.is_some() && !fast && g.moe_explicit_handoff();
        // A paged head's run carries host copies (the ubatch's placement, the page-table upload) that a recorded
        // graph cannot carry: it records directly, as the paged model's forward does.
        if self.graph_allowed() && !handoff && !head_paged { g.graph(key, &mut || self.mtp_forward(hid, nt, head, gq, false, short_on))?; } else { self.mtp_forward(hid, nt, head, gq, false, short_on)?; }
        let is_eagle = self.mtp.as_ref().is_some_and(|h| h.eagle.is_some());
        let mut d = if head { g.get::<i32>(&self.amax, 0, 1)?[0] as u32 } else { if !is_eagle { g.sync()?; } 0 };
        if self.finish(nt, gq, Some((hid, head, short_on)))? && head { d = self.gpu.get::<i32>(&self.amax, 0, 1)?[0] as u32; }
        let h = self.mtp.as_mut().unwrap();
        h.pos += nt;
        if let Some(eg) = &h.eagle {
            if head { d = eg.cfg.d2t.get(d as usize).copied().unwrap_or(d as i32) as u32; }
            return Ok(d);
        }
        if short_on { d = h.short.as_ref().unwrap().ids.get(d as usize).copied().unwrap_or(d); }
        // Fast path: every expert of the draft layer is resident, so nothing can miss and there is nothing to record
        // (R2). The routing counters keep the head's share of the hit rate.
        if fast {
            self.hits += c.n_expert_used;  // the last row's: the rows before it stop at their K and V (`mtp_forward`)
        } else if let (Some(cache), Some(w)) = (self.cache.as_mut(), h.worker.as_ref()) {
            // One mailbox read per layer, as in `after_experts` (each is a bulk copy of the routing words).
            let r = w.routing(c.n_layer);
            self.mailbox_reads.set(self.mailbox_reads.get() + 1);
            let (hits, misses) = tally(&r);
            self.hits += hits;
            self.misses += misses;
            debug_assert!(misses == 0 || !cache.fully_resident(), "a missed expert in a fully resident cache");
            cache.record(c.n_layer, &r.iter().map(|x| x.0).collect::<Vec<_>>());
        }
        Ok(d)
    }

    /// After a forward and its wait: while a MoE combine gave up waiting for the CPU worker (which may be reading
    /// experts from a cold drive; one GPU submission must not outlast the driver's job timeout), wait for the worker
    /// and run the rest of the forward from that combine. `mtp`: the draft head's forward (`mtp_run`'s hid, head)
    /// instead of the model's. Returns whether anything ran again.
    fn finish(&self, nt: usize, gq: i32, mtp: Option<(u64, bool, bool)>) -> anyhow::Result<bool> {
        let mut again = false;
        let mut last = None;
        while self.gpu.stalled() {
            let w = match mtp { Some(_) => self.mtp.as_ref().unwrap().worker.as_ref().unwrap(), None => self.worker.as_ref().unwrap() };
            let il = w.stalled_layer().context("a MoE combine gave up waiting, but no layer says so")?;
            // The worker had answered the last time: the GPU does not see the mailbox.
            ensure!(last != Some(il), "moe_combine: the GPU does not see the CPU expert worker's answers. On an AMD RX 9000 \
                (RDNA4) GPU set radv_device_coherent_memory=true in the environment");
            last = Some(il);
            w.wait_done(il)?;
            match mtp {
                Some((hid, head, short_on)) => self.mtp_forward(hid, nt, head, gq, true, short_on)?,
                None => self.forward(nt, gq, Some(il))?,
            }
            self.gpu.sync()?;
            self.resumed.set(self.resumed.get() + 1);
            again = true;
        }
        Ok(again)
    }

    /// Enqueue the draft head (see `mtp_run`).
    fn mtp_forward(&self, hid: u64, nt: usize, head: bool, gq: i32, resume: bool, short_on: bool) -> anyhow::Result<()> {
        self.ensure_expert_caches_available()?;
        // A fresh MTP forward starts clean; a resume preserves layers already applied.
        if !resume { self.lora_applied.borrow_mut().clear(); }
        let (c, g, h) = (&self.m.cfg, &self.gpu, self.mtp.as_ref().unwrap());
        if let Some(eg) = &h.eagle {
            let ec = &eg.cfg;
            let (eps, ne, hp) = (ec.eps, c.n_embd, self.bufs["h"].addr());
            let (eh, x) = (h.eh.addr(), h.x.addr());
            let (nh, nkv, hd) = (ec.n_head, ec.n_head_kv, ec.head_dim);
            let kv = nkv * hd;
            g.rms_norm(h.emb.addr(), ne, h.enorm.ptr, eh, 2 * ne, ne, nt, eps)?;
            g.rms_norm(hid, ne, h.hnorm.ptr, eh + 4 * ne as u64, 2 * ne, ne, nt, eps)?;
            if ec.norm_before_residual {
                g.rms_norm(hid, ne, h.hnorm.ptr, x, ne, ne, nt, eps)?;
            } else if hid != x {
                g.memset(&h.x)?;
                g.add(x, hid, nt * ne)?;
            }
            let Mixer::Attn { q, k, v, o, kc, vc, .. } = &h.layer.mixer else { unreachable!() };
            let Ffn::Dense { gate, up, down } = &h.layer.ffn else { unreachable!() };
            g.batch(&mut || {
                self.mv(q, eh, 2 * ne, eg.q.addr(), nh * hd, nt)?;
                self.mv(k, eh, 2 * ne, eg.k.addr(), kv, nt)?;
                self.mv(v, eh, 2 * ne, eg.v.addr(), kv, nt)
            })?;
            g.batch(&mut || {
                g.rope_neox_with_params(eg.q.addr(), hd, nt * nh, nh, ec.n_rot, h.step_buf.addr(), &ec.rope)?;
                g.rope_neox_with_params(eg.k.addr(), hd, nt * nkv, nkv, ec.n_rot, h.step_buf.addr(), &ec.rope)
            })?;
            g.kv_store(eg.k.addr(), eg.v.addr(), kc[self.cur].addr(), vc[self.cur].addr(), kv, nt, h.step_buf.addr(), hd)?;
            // The head's cache is VRAM even under `STRATA_KV_HOST` (see its allocation): decode on the GPU.
            g.attn_decode_q(eg.q.addr(), kc[self.cur].addr(), vc[self.cur].addr(), 0, eg.att.addr(),
                eg.attp.addr(), h.step_buf.addr(), nh, nkv, hd, 1.0 / (hd as f32).sqrt(), gq, nt, 0, 0, 0, 0, 0)?;
            self.mv(o, eg.att.addr(), nh * hd, self.bufs["mix"].addr(), ne, nt)?;
            g.rms_norm_q(x, ne, h.layer.post_norm.as_ref().unwrap().ptr, hp, ne, ne, nt, eps, 0, self.bufs["mix"].addr())?;
            g.batch(&mut || {
                self.mv(gate, hp, ne, eg.ge.addr(), ec.n_ff, nt)?;
                self.mv(up, hp, ne, eg.ue.addr(), ec.n_ff, nt)
            })?;
            g.swiglu(eg.ge.addr(), eg.ue.addr(), nt * ec.n_ff)?;
            self.mv(down, eg.ge.addr(), ec.n_ff, self.bufs["ye"].addr(), ne, nt)?;
            g.add(x, self.bufs["ye"].addr(), nt * ne)?;
            if head {
                g.rms_norm(x + 4 * ((nt - 1) * ne) as u64, 0, h.head_norm.as_ref().unwrap().ptr, hp, 0, ne, 1, eps)?;
                g.gemv(&eg.output, hp, self.logits.addr())?;
                g.argmax_rows(self.logits.addr(), ec.draft_vocab, 1, self.amax.addr())?;
            }
            return Ok(());
        }
        let (eps, ne, hp) = (c.eps, c.n_embd, self.bufs["h"].addr());
        let (eh, x) = (h.eh.addr(), h.x.addr());
        // Hyper-connections (llama.cpp qwen4exp `graph_mtp`): every stream of the stack at `hid` is projected on its
        // own from [enorm(embed), hnorm(stream)]; `hnorm` is hc_n gammas. Rows of eh and x are hc times as wide.
        let hc = c.hc_n.max(1);
        let (d, e2) = (hc * ne, hc * 2 * ne);
        if !resume {
            for s in 0..hc {
                let (so, eo) = (4 * (s * ne) as u64, eh + 4 * (s * 2 * ne) as u64);
                g.rms_norm(h.emb.addr(), ne, h.enorm.ptr, eo, e2, ne, nt, eps)?;
                g.rms_norm(hid + so, d, h.hnorm.ptr + so, eo + 4 * ne as u64, e2, ne, nt, eps)?;
                self.mv(h.eh_proj.as_ref().unwrap(), eo, e2, x + so, d, nt)?;
            }
        }
        // Only the last row is read: by the head below, and by `spec_step` as the next draft's hidden state. The rows
        // before it are accepted tokens the head had not seen, and all its cache needs of them is their K and V
        // (one layer, so no later row reads their attention or FFN output). At 229K the dense attention they skip is
        // about half of a three-row call's time.
        let (xl, sl) = (x + 4 * ((nt - 1) * d) as u64, h.step_buf.addr() + 8 * (nt - 1) as u64);
        if nt > 1 && !resume { self.layer(c.n_layer, &h.layer, &h.x, 0, h.step_buf.addr(), None, nt - 1, 0, gq, false, true, Some(h.pos))?; }
        // The final-row call reads `rope_buf` from row 0 (one row at `sl`): after the kv-only run consumed rows 0..nt-1,
        // put the last row's entry back at 0 so its RoPE uses the last row's position.
        if nt > 1 && self.kv_pl.get(c.n_layer).is_some_and(|x| x.is_some()) {
            let rp = [(h.pos + nt - 1) as i32 + self.rope_offset, 0i32];
            self.gpu.put(&rp, &self.rope_buf, 0)?;
        }
        let res = self.layer(c.n_layer, &h.layer, &h.x, (nt - 1) * d, sl, h.worker.as_ref(), 1, 0, gq, resume, false, Some(h.pos + nt - 1))?;
        if res != 0 { g.add(xl, res, ne)?; }
        if head {
            let last = x + 4 * ((nt - 1) * d) as u64;
            if short_on {
                let sl = h.short.as_ref().unwrap();
                match &h.hc_head {
                    // hc_read leaves the head input in hp and (when Q8_32 input is active) its quantization in hq.
                    Some(hr) => {
                        let out_w = self.output.as_ref().unwrap();
                        let hq = if g.gemv_input(out_w.ty) == crate::backend::GemvInput::Q8_32 { self.bufs["hq"].addr() } else { 0 };
                        self.hc_read(hr, last, 1, &self.hc_at(), None)?;
                        g.gemv_rows_n(out_w, hp, ne, hq, sl.buf.addr(), sl.ids.len(), self.logits.addr(), 1)?;
                    }
                    None => {
                        g.rms_norm(last, 0, h.head_norm.as_ref().unwrap().ptr, hp, 0, ne, 1, eps)?;
                        self.dense_head(hp, 1)?; // the shared head of a dense rotated file reads H(s·h)
                        g.gemv_rows(self.output.as_ref().unwrap(), hp, sl.buf.addr(), sl.ids.len(), self.logits.addr())?;
                    }
                }
                self.add_output_lora_subset(hp, 1, sl.buf.addr(), sl.ids.len(), self.logits.addr())?;
                g.argmax_rows(self.logits.addr(), sl.ids.len(), 1, self.amax.addr())?;
            } else {
                match &h.hc_head {
                    Some(hr) => {
                        let out_w = self.output.as_ref().unwrap();
                        let hq = if g.gemv_input(out_w.ty) == crate::backend::GemvInput::Q8_32 { self.bufs["hq"].addr() } else { 0 };
                        self.hc_read(hr, last, 1, &self.hc_at(), None)?;
                        g.gemvq(out_w, hp, ne, hq, self.logits.addr(), c.n_vocab, 1)?;
                    }
                    None => {
                        g.rms_norm(last, 0, h.head_norm.as_ref().unwrap().ptr, hp, 0, ne, 1, eps)?;
                        self.dense_head(hp, 1)?; // the shared head of a dense rotated file reads H(s·h)
                        g.gemv(self.output.as_ref().unwrap(), hp, self.logits.addr())?;
                    }
                }
                self.add_output_lora(hp, 1, self.logits.addr())?;
                g.argmax_rows(self.logits.addr(), c.n_vocab, 1, self.amax.addr())?;
            }
        }
        Ok(())
    }

    /// One decoder block on `nt` tokens at `x` (rows of n_embd); `step` points at [position, worker seq] per token.
    /// One layer on x, after adding `res` (the previous layer's pending FFN output, or 0) to it. Returns this
    /// layer's pending FFN output (a dense FFN's, added by the next norm) or 0. `resume`: only the MoE down GEMV and
    /// combine onward, after a combine that gave up waiting for the CPU worker (see `finish`). `kv_only` (an attention
    /// layer, one sequence): stop once the rows' K and V are in the cache.
    fn layer(&self, il: usize, l: &Layer, x_buf: &Buf, x_off: usize, step: u64, worker: Option<&CpuWorker>, nt: usize, res: u64, gq: i32, resume: bool, kv_only: bool, kv_pos: Option<usize>) -> anyhow::Result<u64> {
        let x = x_buf.addr() + 4 * x_off as u64;
        let c = &self.m.cfg;
        let (g, eps, ne) = (&self.gpu, c.eps, c.n_embd);
        let p = |n: &str| self.bufs[n].addr();
        let rope = self.rope_buf.addr();
        // A dense rotated file (`config::Hadamard::dense`): the matrices that read "h" read its rotation "hr" (and "hq"
        // quantizes "hr"); ssm_beta and ssm_alpha read the plain "h". `rot` rotates n wide rows of `src` into "hr".
        // The MTP draft block (il = n_layer) is stored plain (`config::Hadamard::from_gguf`).
        let dense = self.hada.as_ref().zip(c.hadamard.as_ref()).filter(|(_, r)| r.dense && il < c.n_layer);
        let hx = if dense.is_some() { "hr" } else { "h" };
        let rot_h = || -> anyhow::Result<()> {
            let Some((s, r)) = dense else { return Ok(()) };
            g.hadamard(p("h"), 0, s[0].addr(), 0, p("hr"), ne, r.block, nt)?;
            g.quant_xq(p("hr"), ne, ne, nt, p("hq"))
        };
        let rot = |src: &'static str, n: usize, perm: u64| -> anyhow::Result<&'static str> {
            let Some((s, r)) = dense else { return Ok(src) };
            g.hadamard(p(src), 0, s[if n == ne { 0 } else { 2 }].addr(), perm, p("hr"), n, r.block, nt)?;
            Ok("hr")
        };
        // Inputs from "h" are quantized once ("hq", after each norm) when the matrix expects Q8_32.
        let mv = |w: &GpuTensor, x: &str, xs: usize, y: &str, ys: usize|
            if x == "h" {
                let xq = if g.gemv_input(w.ty) == crate::backend::GemvInput::Q8_32 { p("hq") } else { 0 };
                g.gemvq(w, p(hx), xs, xq, p(y), ys, nt)
            } else {
                self.mv(w, p(x), xs, p(y), ys, nt)
            };
        let mv2 = |a: &GpuTensor, b: &GpuTensor, ya: &str, yb: &str| {
            let xq = if g.gemv_input(a.ty) == crate::backend::GemvInput::Q8_32
                || g.gemv_input(b.ty) == crate::backend::GemvInput::Q8_32 { p("hq") } else { 0 };
            g.gemvq2(a, b, p(hx), ne, xq, p(ya), p(yb), nt)
        };
        // The SwiGLU for a down GEMV of type `ty` (float weights / F32-input GEMV read g itself). Returns the xq for the GEMV.
        let sw = |ty: GgmlType, ga: &str, ua: &str, n: usize, rows: usize, q: &str| -> anyhow::Result<u64> {
            if g.gemv_input(ty) == crate::backend::GemvInput::F32 { g.swiglu(p(ga), p(ua), rows * n)?; return Ok(0); }
            g.swiglu_q(p(ga), p(ua), n, rows, p(q))
        };
        let (dk, nk, nv) = (c.ssm_d_state, c.ssm_n_group, c.ssm_dt_rank);
        let (dv, channels) = (c.ssm_dv(), c.ssm_d_inner + 2 * nk * dk);
        let (hd, nh, nkv) = (c.head_dim, c.n_head, c.n_head_kv);
        let kv = nkv * hd;
        let sink_addr = match &l.mixer { Mixer::Attn { sink: Some(s), .. } => s.ptr, _ => 0 };
        // A slot with a sliding K/V window (`kv_reserve`) attends its last `kw` positions, rows past its drop `kd`.
        // The draft head's layer (`il` = n_layer) never runs under a window: `kv_reserve` opens none with an MTP head.
        let (kw, kd) = if il < c.n_layer && self.rows.is_empty() { self.kv_window() } else { (0, 0) };
        let win = win_min(c.swa.get(il).copied().unwrap_or(false).then_some(c.n_swa).unwrap_or(0), kw);
        let use_rope = c.rope_layer.get(il).copied().unwrap_or(true);
        let vg = self.verify_gemm(nt) && l.hc.is_none() && l.mhc.is_none() && dense.is_none();
        let mixer_gemm = vg && ne % 64 == 0 && !matches!(&l.mixer, Mixer::Attn { qsa: Some(_), .. });
        if !resume {
            let ha = self.hc_at();
            let attn_need_hq = match &l.mixer {
                Mixer::Attn { q, k, v, gate, qsa, .. } => {
                    g.gemv_input(q.ty) == crate::backend::GemvInput::Q8_32
                        || g.gemv_input(k.ty) == crate::backend::GemvInput::Q8_32
                        || g.gemv_input(v.ty) == crate::backend::GemvInput::Q8_32
                        || gate.as_ref().is_some_and(|w| g.gemv_input(w.ty) == crate::backend::GemvInput::Q8_32)
                        || qsa.as_ref().is_some_and(|a| {
                            g.gemv_input(a.qp.ty) == crate::backend::GemvInput::Q8_32
                                || g.gemv_input(a.kp.ty) == crate::backend::GemvInput::Q8_32
                        })
                }
                Mixer::Delta { qkv, gate, beta, alpha, .. } => {
                    g.gemv_input(qkv.ty) == crate::backend::GemvInput::Q8_32
                        || g.gemv_input(gate.ty) == crate::backend::GemvInput::Q8_32
                        || g.gemv_input(beta.ty) == crate::backend::GemvInput::Q8_32
                        || g.gemv_input(alpha.ty) == crate::backend::GemvInput::Q8_32
                }
            };
            // The previous layer's deferred stream write: fused into this layer's first hc_read, or run here when
            // something else reads the stacks first.
            let pend = self.hc_pend.take();
            let pre = (pend != 0).then_some((pend, true));
            if pre.is_some() && (l.ple.is_some() || l.hc.is_none() || l.mhc.is_some()) {
                g.hc_write(x, pend, p("inj"), ne, c.hc_n, nt, true)?;
            }
            let pre = pre.filter(|_| l.ple.is_none() && l.hc.is_some() && l.mhc.is_none());
            if let Some(pl) = &l.ple { self.ple(pl, x, step, nt, &ha, 0)?; }
            if let Some((mk, mhc_a, _)) = &l.mhc {
                let s = c.mhc_streams;
                let d = s * ne;
                if mk & 1 != 0 {
                    if res != 0 { g.add(x, res, nt * ne)?; }
                    g.hc_write(p("mr"), x, 0, ne, 0x100 | 0x400 | s, nt, false)?;
                }
                let ones = self.mhc_ones.as_ref().unwrap().addr();
                g.rms_norm(p("mr"), d, ones, p("xn"), d, d, nt, 1e-6)?;
                self.mv(&mhc_a.weight, p("xn"), d, mhc_a.buf.addr() + 128, mhc_a.out_dim, nt)?;
                let code_a = 0x100 | s | (mhc_a.out_dim << 16);
                g.hc_mix(p("mr"), mhc_a.buf.addr(), p("h"), ne, code_a, nt)?;
                g.rms_norm_q(p("h"), ne, l.attn_norm.as_ref().unwrap().ptr, p("h"), ne, ne, nt, eps, if mixer_gemm || !attn_need_hq { 0 } else { p("hq") }, 0)?;
            } else {
                match (&l.attn_norm, &l.hc) {
                    (Some(an), _) => g.rms_norm_q(x, ne, an.ptr, p("h"), ne, ne, nt, eps, if mixer_gemm || dense.is_some() || !attn_need_hq { 0 } else { p("hq") }, res)?,
                    (None, Some(hc)) => self.hc_read(&hc[0], x, nt, &ha, pre)?,
                    _ => unreachable!(),
                }
            }
            rot_h()?;
            match &l.mixer {
                Mixer::Delta { qkv, gate, beta, alpha, dt_bias, a, conv_w, norm, out, conv, s, snap } => {
                    // Every allocated snapshot, not `self.k` of them: the count is baked into the captured graph.
                    let (sc, ss, ns, y_sv, b_sv, g_sv) = snap.as_ref().map_or((0, 0, 0, 0, 0, 0), |v| {
                        let b = &v[self.cur];
                        (b.sc.addr(), b.ss.addr(), b.ss.len() / s[self.cur].len(), b.y.addr(), b.b.addr(), b.g.addr())
                    });
                    let rows = !self.rows.is_empty();
                    let save_snap = nt > 1 && !rows && ns > 0;
                    let (y_dst, b_dst, g_dst) = if save_snap { (y_sv, b_sv, g_sv) } else { (p("y"), p("beta"), p("g")) };
                    let nn = if (nt == 1 || rows) && dk == 128 { 2 * nk } else { 0 };
                    let at = |n: &str, r: usize, w: usize| p(n) + (4 * r * w) as u64;
                    if mixer_gemm && !rows {
                        g.gemm_dense(qkv, nt, p("h"), ne, p("qkv"), channels, 0)?;
                        g.prequant_gemm_x(gate, nt, p("h"), ne)?;
                        // conv_seq is two dependent passes on Vulkan (the second overwrites the state the first reads), and
                        // a batch has no barrier between its dispatches: it runs before the batch, conv_silu inside it.
                        if nt > 1 { g.conv_seq(p("qkv"), conv[self.cur].addr(), conv_w.ptr, y_dst, channels, c.ssm_conv, nt, sc, self.nsnap)?; }
                        g.batch(&mut || {
                            if nt == 1 { g.conv_silu(p("qkv"), conv[self.cur].addr(), conv_w.ptr, y_dst, channels, c.ssm_conv, nn, eps)?; }
                            g.gemm_dense(gate, nt, p("h"), ne, p("z"), c.ssm_d_inner, crate::backend::SAME_X)?;
                            g.gemm_dense(beta, nt, p("h"), ne, b_dst, nv, crate::backend::SAME_X)?;
                            g.gemm_dense(alpha, nt, p("h"), ne, g_dst, nv, crate::backend::SAME_X)
                        })?;
                    } else {
                        // A backend whose batch runs in order (HIP) reads gate in the qkv launch rather than beside conv_silu.
                        let gate_paired = dense.is_none() && !g.batch_overlaps() && qkv.ty == gate.ty && qkv.cols == gate.cols;
                        if gate_paired { mv2(qkv, gate, "qkv", "z")?; } else { mv(qkv, "h", ne, "qkv", channels)?; }
                        // One token with 128-wide heads: conv_silu also does the q and k l2 norms.
                        // Overlap conv_silu (reads "qkv", writes "y") with gate/beta/alpha GEMVs (read "hq", write "z"/"beta"/"g").
                        // conv_seq stays out of the batch (see above).
                        if nt > 1 && !rows { g.conv_seq(p("qkv"), conv[self.cur].addr(), conv_w.ptr, y_dst, channels, c.ssm_conv, nt, sc, self.nsnap)?; }
                        g.batch(&mut || {
                            if rows {
                                for (r, &(sl, _)) in self.rows.iter().enumerate() {
                                    g.conv_silu(at("qkv", r, channels), conv[sl].addr(), conv_w.ptr, at("y", r, channels), channels, c.ssm_conv, nn, eps)?;
                                }
                            } else if nt == 1 {
                                g.conv_silu(p("qkv"), conv[self.cur].addr(), conv_w.ptr, y_dst, channels, c.ssm_conv, nn, eps)?;
                            } else if nn == 0 {
                                g.l2_norm(y_dst, dk, 2 * nk, channels, nt * 2 * nk, eps)?;
                            }
                            if !gate_paired { mv(gate, "h", ne, "z", c.ssm_d_inner)?; }
                            if dense.is_some() {
                                self.mv(beta, p("h"), ne, b_dst, nv, nt)?;
                                return self.mv(alpha, p("h"), ne, g_dst, nv, nt);
                            }
                            let ba_hq = if g.gemv_input(beta.ty) == crate::backend::GemvInput::Q8_32
                                || g.gemv_input(alpha.ty) == crate::backend::GemvInput::Q8_32 { p("hq") } else { 0 };
                            g.gemvq2(beta, alpha, p("h"), ne, ba_hq, b_dst, g_dst, nt)
                        })?;
                    }
                    if nn == 0 && (mixer_gemm || rows || nt == 1) { g.l2_norm(y_dst, dk, 2 * nk, channels, nt * 2 * nk, eps)?; }
                    let scale = 1.0 / (dk as f32).sqrt();
                    if rows {
                        g.batch(&mut || {
                            for (r, &(sl, _)) in self.rows.iter().enumerate() {
                                g.deltanet(at("y", r, channels), s[sl].addr(), at("beta", r, nv), at("g", r, nv), dt_bias.ptr, a.ptr, at("o", r, c.ssm_d_inner),
                                           nk, nv, c.k_interleave, dk, dv, scale, 1, channels, 0, 0)?;
                            }
                            Ok(())
                        })?;
                    } else {
                        g.deltanet_strided(y_dst, s[self.cur].addr(), b_dst, g_dst, dt_bias.ptr, a.ptr, p("o"), nk, nv, c.k_interleave, dk, dv, scale, nt, channels, ss, ns, g.delta_snap_stride())?;
                    }
                    #[cfg(test)]
                    self.inject_stream_fault(StreamFault::AfterRecurrent(il))?;
                    if vg && c.ssm_d_inner % 64 == 0 {
                        g.norm_gate(p("o"), norm.ptr, p("z"), dv, nt * nv, eps)?;
                        g.gemm_dense(out, nt, p("o"), c.ssm_d_inner, p("mix"), ne, 0)?;
                    } else if dense.is_some() {
                        g.norm_gate(p("o"), norm.ptr, p("z"), dv, nt * nv, eps)?;
                        let perm = self.bufs.get("hperm").map_or(0, |b| b.addr());
                        let ox = rot("o", c.ssm_d_inner, perm)?;
                        mv(out, ox, c.ssm_d_inner, "mix", ne)?;
                    } else {
                        let oq = if l.hc.is_some() { g.norm_gate_sig(p("o"), norm.ptr, p("z"), dv, nt * nv, eps, p("oq"))? }
                                 else { g.norm_gate_q(p("o"), norm.ptr, p("z"), dv, nt * nv, eps, p("oq"))? };
                        if oq != 0 { g.gemvq(out, p("o"), c.ssm_d_inner, oq, p("mix"), ne, nt)?; } else { mv(out, "o", c.ssm_d_inner, "mix", ne)?; }
                    }
                }
                Mixer::Attn { q, k, v, gate: Some(gate), o, kc, vc, .. } if c.arch == "minicpm5_moe" => {
                    ensure!(self.rows.is_empty() && self.rope_offset == 0 && !self.mrope && kw == 0,
                        "MiniCPM5 decode supports single-slot rows only (no --parallel slots, M-RoPE or windowed KV)");
                    if nt != 1 || !g.minicpm5_qkvg([q, k, v, gate], p("hq"), [p("q"), p("kraw"), p("v"), p("att")])? {
                        g.batch(&mut || {
                            mv2(k, v, "kraw", "v")?;
                            mv2(q, gate, "q", "att")
                        })?;
                    }
                    // Once the gate has been packed into qg, its source can hold the attention result.
                    // The fork's config carries a full `RopeParams` plan (plain/linear/YaRN); pass it through
                    // the parameterized fused Q/K rotation (CUDA packs the gate when the plan is plain).
                    let packed = use_rope && g.minicpm5_rope(p("q"), p("kraw"), p("att"), p("qg"), hd, nh, nkv, nt, c.n_rot, rope, &c.rope)?;
                    let out = if packed { "att" } else { "qg" };
                    let xq = if packed && g.gemv_input(o.ty) == crate::backend::GemvInput::Q8_32 { p("attq") } else { 0 };
                    g.kv_store(p("kraw"), p("v"), kc[self.cur].addr(), vc[self.cur].addr(), kv, nt, step, hd)?;
                    let aq = g.attn_decode_q(p("q"), kc[self.cur].addr(), vc[self.cur].addr(), if packed { p("qg") } else { 0 }, p(out), p("attp"), step,
                        nh, nkv, hd, 1.0 / (hd as f32).sqrt(), gq, nt, xq, 0, 0, 0, 0)?;
                    if !packed { g.sigmoid_mul(p(out), p("att"), nt * nh * hd)?; }
                    if aq != 0 { g.gemvq(o, p(out), nh * hd, aq, p("mix"), ne, nt)?; }
                    else { mv(o, out, nh * hd, "mix", ne)?; }
                }
                Mixer::Attn { q, k, v, qn, kn, o, kc, vc, qsa, .. } => {
                    let (qn, kn) = (qn.as_ref().context("missing Q normalization")?, kn.as_ref().context("missing K normalization")?);
                    let qs = if c.q_gate { 2 * hd } else { hd };
                    // The paged pool's bases + the page table when this layer's KV lives in it (table 0: contiguous).
                    // The paged MTP head (kv_pl covers layer n_layer when head_paged) reads its own pool slot; an
                    // unpaged head's kv_pl.get is None and its KV stays contiguous.
                    let kv_pl = self.kv_pl.get(il).copied().flatten();
                    let (pool_k, pool_v, ring_k, ring_v, table, page_size) = match (self.kvrt.as_ref(), kv_pl) {
                        (Some(rt), Some(pl)) => {
                            let lay = &rt.pool.layout;
                            (lay.pool_k_base[pl], lay.pool_v_base[pl], lay.ring_k_base[pl], lay.ring_v_base[pl],
                             self.ptables[pl].addr(), lay.page_size)
                        }
                        _ => (0u64, 0u64, 0u64, 0u64, 0u64, 0usize),
                    };
                    let pl = kv_pl.unwrap_or(0);
                    let paged = table != 0;
                    if mixer_gemm {
                        g.gemm_dense(q, nt, p("h"), ne, p("qg"), nh * qs, 0)?;
                        g.batch(&mut || {
                            g.gemm_dense(k, nt, p("h"), ne, p("kraw"), kv, crate::backend::SAME_X)?;
                            g.gemm_dense(v, nt, p("h"), ne, p("v"), kv, crate::backend::SAME_X)
                        })?;
                    } else {
                        g.batch(&mut || { mv2(q, k, "qg", "kraw")?; mv(v, "h", ne, "v", kv) })?;
                    }
                    if let Some(cache) = &self.kvbits && cache.base > 0 {
                        // Only the single-sequence KVBits wrapper can install this cache.
                        ensure!(nt == 1 && !kv_only && self.rows.is_empty(), "KVBits expects single-token decode");
                        g.rms_norm(p("qg"), hd, qn.ptr, p("q"), hd, hd, nh, eps)?;
                        g.rms_norm(p("kraw"), hd, kn.ptr, p("k"), hd, hd, nkv, eps)?;
                        g.rope_neox(p("q"), hd, nh, nh, c.n_rot, step, c.rope_base)?;
                        g.rope_neox(p("k"), hd, nkv, nkv, c.n_rot, step, c.rope_base)?;
                        cache.attend(il, p("q"), p("k"), p("v"), kc[0].addr(), vc[0].addr(), p("att"), step)?;
                        mv(o, rot("att", nh * hd, 0)?, nh * hd, "mix", ne)?;
                    } else if !self.rows.is_empty() {
                        // One token per slot (`step_rows`): each row reads and extends its own slot's KV.
                        let at = |n: &str, r: usize, w: usize| p(n) + (4 * r * w) as u64;
                        g.batch(&mut || {
                            for (r, &(sl, _)) in self.rows.iter().enumerate() {
                                if use_rope && self.rope_offset == 0 {
                                    g.rms_norm_rope_qk_with_params(at("qg", r, nh * qs), qs, qn.ptr, at("q", r, nh * hd), nh, nh, at("kraw", r, kv), kn.ptr, at("k", r, kv), nkv, nkv,
                                                       hd, eps, c.n_rot, step + 8 * r as u64, &c.rope, at("v", r, kv), kc[sl].addr(), vc[sl].addr())?;
                                } else {
                                    g.rms_norm(at("qg", r, nh * qs), qs, qn.ptr, at("q", r, nh * hd), hd, hd, nh, eps)?;
                                    g.rms_norm(at("kraw", r, kv), hd, kn.ptr, at("k", r, kv), hd, hd, nkv, eps)?;
                                }
                            }
                            Ok(())
                        })?;
                        if use_rope && self.rope_offset != 0 {
                            g.batch(&mut || {
                                for r in 0..self.rows.len() {
                                    g.rope_neox_with_params(at("q", r, nh * hd), hd, nh, nh, c.n_rot, rope + 8 * r as u64, &c.rope)?;
                                    g.rope_neox_with_params(at("k", r, kv), hd, nkv, nkv, c.n_rot, rope + 8 * r as u64, &c.rope)?;
                                }
                                Ok(())
                            })?;
                        }
                        if !(use_rope && self.rope_offset == 0) {
                            g.batch(&mut || {
                                for (r, &(sl, _)) in self.rows.iter().enumerate() {
                                    g.kv_store(at("k", r, kv), at("v", r, kv), kc[sl].addr(), vc[sl].addr(), kv, 1, step + 8 * r as u64, hd)?;
                                }
                                Ok(())
                            })?;
                        }
                        // QSA: each row pools its key into and selects blocks from its own slot's pooled keys.
                        let (sel, sst) = match (qsa, &self.qsa) {
                            (Some(a), Some(b)) => {
                                mv2(&a.qp, &a.kp, "iq", "ik")?;
                                for (r, &(sl, _)) in self.rows.iter().enumerate() {
                                    g.qsa_pool(at("ik", r, QSA_D), b.ring[sl].addr() + a.ring, a.pool[sl].addr(), a.kn.ptr, step + 8 * r as u64, 1, c.n_rot, c.rope.base, eps, 0)?;
                                }
                                g.rms_norm(p("iq"), QSA_D, a.qn.ptr, p("iqn"), QSA_D, QSA_D, nt * QSA_H, eps)?;
                                for (r, &(sl, _)) in self.rows.iter().enumerate() {
                                    // rope_neox turns row t by position step[0] + t: one call a row, each at its own slot's.
                                    g.rope_neox_with_params(at("iqn", r, QSA_H * QSA_D), QSA_D, QSA_H, QSA_H, c.n_rot, rope + 8 * r as u64, &c.rope)?;
                                    g.qsa_select(at("iqn", r, QSA_H * QSA_D), a.pool[sl].addr(), b.score.addr() + (4 * r * b.nbs) as u64, b.sel.addr() + (4 * r * b.sst) as u64,
                                                 0, step + 8 * r as u64, 0, 1, b.nbs, b.top, b.sst, 0, 0, false)?;
                                }
                                (b.sel.addr(), b.sst)
                            }
                            _ => (0, 0),
                        };
                        for (r, &(sl, pos)) in self.rows.iter().enumerate() {
                            g.attn_decode_q(at("q", r, nh * hd), kc[sl].addr(), vc[sl].addr(), if c.q_gate { at("qg", r, nh * qs) } else { 0 }, at("att", r, nh * hd),
                                            p("attp"), step + 8 * r as u64, nh, nkv, hd, 1.0 / (hd as f32).sqrt(), gq_min(pos, 1), 1, 0,
                                            if sel == 0 { 0 } else { sel + (4 * r * sst) as u64 }, sst, sink_addr, win)?;
                        }
                        mv(o, rot("att", nh * hd, 0)?, nh * hd, "mix", ne)?;
                    } else {
                    // The fused kernel turns by `step`, a row under a window: there RoPE takes the positions in `rope`.
                    // The fused norm+rope+store kernel writes the contiguous cache; paged layers take the separate
                    // norm/rope/store path below (its store is the paged one).
                    let packed_qsa = self.qwen4_direct.is_some();
                    ensure!(!packed_qsa || (nt==1 && use_rope && self.rope_offset==0 && !self.mrope && kw==0 && !paged && !kv_only), "unsupported packed Qwen4 cache write");
                    if use_rope && self.rope_offset == 0 && !self.mrope && kw == 0 && !paged {
                        g.batch(&mut || g.rms_norm_rope_qk_with_params(p("qg"), qs, qn.ptr, p("q"), nt * nh, nh, p("kraw"), kn.ptr, p("k"), nt * nkv, nkv,
                                                           hd, eps, c.n_rot, step, &c.rope, p("v"), if packed_qsa { 0 } else { kc[self.cur].addr() }, if packed_qsa { 0 } else { vc[self.cur].addr() }))?;
                    } else {
                        g.batch(&mut || {
                            g.rms_norm(p("qg"), qs, qn.ptr, p("q"), hd, hd, nt * nh, eps)?;
                            g.rms_norm(p("kraw"), hd, kn.ptr, p("k"), hd, hd, nt * nkv, eps)?;
                            Ok(())
                        })?;
                        if use_rope {
                            g.batch(&mut || {
                                // An image token turns each section of pairs by its own position.
                                if let (true, Some(sec)) = (self.mrope, c.mrope_sections) {
                                    g.rope_mrope_with_params(p("q"), hd, nt * nh, nh, c.n_rot, self.mrope_buf.addr(), &c.rope, sec)?;
                                    return g.rope_mrope_with_params(p("k"), hd, nt * nkv, nkv, c.n_rot, self.mrope_buf.addr(), &c.rope, sec);
                                }
                                let rope = if self.mrope { self.mrope_buf.addr() } else { rope };
                                g.rope_neox_with_params(p("q"), hd, nt * nh, nh, c.n_rot, rope, &c.rope)?;
                                g.rope_neox_with_params(p("k"), hd, nt * nkv, nkv, c.n_rot, rope, &c.rope)?;
                                Ok(())
                            })?;
                        }
                        if !paged {
                            g.kv_store(p("k"), p("v"), kc[self.cur].addr(), vc[self.cur].addr(), kv, nt, step, hd)?;
                        }
                        // The paged store runs after this layer's streaming coordination below (its table is fresh
                        // there); the fused path above never serves a paged layer.
                    }
                    if kv_only {
                        if paged {
                            // The kv-only run extends the head's cache for the earlier rows of the ubatch; its
                            // attention is not read, so every cell so far (including these written cells) is attended.
                            let pos0 = if il >= c.n_layer { kv_pos.unwrap_or_else(|| self.mtp.as_ref().map_or(self.pos, |h| h.pos)) } else { self.pos };
                            let n_kv = pos0 + nt;
                            let attended: Vec<usize> = (0..n_kv).collect();
                            self.paged_table_for(pl, &attended, n_kv)?;
                            g.kv_store_paged(p("k"), p("v"), pool_k, pool_v, table, kv, nt, step, hd, page_size)?;
                        }
                        return Ok(0);
                    }
                    let (sel, sst) = match (qsa, &self.qsa) {
                        (Some(a), Some(b)) => {
                            mv2(&a.qp, &a.kp, "iq", "ik")?;
                            g.qsa_pool(p("ik"), b.ring[self.cur].addr() + a.ring, a.pool[self.cur].addr(), a.kn.ptr, step, nt, c.n_rot, c.rope.base, eps, kd)?;
                            g.rms_norm(p("iq"), QSA_D, a.qn.ptr, p("iqn"), QSA_D, QSA_D, nt * QSA_H, eps)?;
                            // An image row's query turns by its M-RoPE positions, as in attention.
                            match (self.mrope, c.mrope_sections) {
                                (true, Some(sec)) => g.rope_mrope_with_params(p("iqn"), QSA_D, nt * QSA_H, QSA_H, c.n_rot, self.mrope_buf.addr(), &c.rope, sec)?,
                                _ => g.rope_neox_with_params(p("iqn"), QSA_D, nt * QSA_H, QSA_H, c.n_rot, if self.mrope { self.mrope_buf.addr() } else { rope }, &c.rope)?,
                            }
                            g.qsa_select(p("iqn"), a.pool[self.cur].addr(), b.score.addr(), b.sel.addr(), 0, step, 0, nt, b.nbs, b.top, b.sst, 0, kw, il < c.n_layer && self.qsa_par(nt))?;
                            (b.sel.addr(), b.sst)
                        }
                        _ => (0, 0),
                    };
                    // Paged: this layer's attended non-resident pages stream into the shared ring slot here, and its page
                    // table uploads to its own buffer; the paged store then writes the ubatch's cells through it. A QSA
                    // layer attends its selected cells (read back from the device: rows of [count, cells ...], a
                    // negative count a dense row); a dense layer attends every cell so far. The window tail attends
                    // with them, and the written cells always do (their page is resident from the ubatch's placement).
                    if paged {
                        // The MTP head's KV history is the commit order of the generated tokens — its own position
                        // base (`h.pos`), not the main model's `pos`; its placement, table and store size to that.
                        // Model layers use `self.pos`.
                        let pos0 = if il >= c.n_layer { kv_pos.unwrap_or_else(|| self.mtp.as_ref().map_or(self.pos, |h| h.pos)) } else { self.pos };
                        let n_kv = pos0 + nt;
                        let mut attended: Vec<usize> = Vec::new();
                        if sel != 0 {
                            let mut raw = vec![0u8; 4 * nt * sst];
                            self.gpu.dtoh(&self.qsa.as_ref().unwrap().sel, 0, &mut raw)?;
                            let dense = (0..nt).any(|r| {
                                let c = i32::from_le_bytes(raw[4 * r * sst..4 * r * sst + 4].try_into().unwrap());
                                c < 0
                            });
                            if dense {
                                attended.extend(0..n_kv);
                            } else {
                                for r in 0..nt {
                                    let base = 4 * r * sst;
                                    let c = i32::from_le_bytes(raw[base..base + 4].try_into().unwrap()).max(0) as usize;
                                    for i in 0..c.min(sst - 1) {
                                        let cell = i32::from_le_bytes(raw[base + 4 + 4 * i..base + 8 + 4 * i].try_into().unwrap());
                                        if cell >= 0 && (cell as usize) < n_kv { attended.push(cell as usize); }
                                    }
                                }
                            }
                        } else if il >= c.n_layer {
                            // The head's dense causal attention (it carries no QSA selection): one representative cell
                            // per page — pages are what stream, and scanning the whole context cell by cell would be
                            // O(ctx) host work per token that the head's small runs do not need.
                            attended.extend((0..n_kv.div_ceil(page_size)).map(|p| p * page_size));
                        } else {
                            attended.extend(0..n_kv);
                        }
                        attended.extend(pos0..pos0 + nt);
                        if win > 0 { attended.extend(n_kv.saturating_sub(win)..n_kv); }
                        self.paged_table_for(pl, &attended, n_kv)?;
                        g.kv_store_paged(p("k"), p("v"), pool_k, pool_v, table, kv, nt, step, hd, page_size)?;
                    }
                    let out_gemm = vg && (nh * hd) % 64 == 0;
                    let host = sel == 0 && sink_addr == 0 && win == 0 && il < c.n_layer && crate::host_attn::on_host(il)
                        && g.attn_host(p("q"), &kc[self.cur], &vc[self.cur], if c.q_gate { p("qg") } else { 0 }, p("att"), step, nh, nkv, hd, 1.0 / (hd as f32).sqrt(), nt)?;
                    let attq = if !host && decode_needs_attq(g.gemv_input(o.ty), o.ty, g.name(), out_gemm, dense.is_some()) { p("attq") } else { 0 };
                    let aq = if let Some(cache) = &self.qwen4_direct {
                        ensure!(nt==1 && !paged && win==0 && sink_addr==0 && c.q_gate && hd==256 && nkv==2,"shared Qwen4 attention geometry");
                        cache.attend(&*self.gpu,il,p("q"),p("k"),p("v"),p("qg"),p("att"),step,sel,sst,nh)?;
                        0
                    } else if host { 0 } else if paged {
                        g.attn_decode_q_paged(p("q"), pool_k, pool_v, ring_k, ring_v, table, if c.q_gate { p("qg") } else { 0 }, p("att"), p("attp"), step, nh, nkv, hd,
                            1.0 / (hd as f32).sqrt(), gq, nt, page_size, attq, sel, sst, sink_addr, win)?
                    } else { g.attn_decode_q(p("q"), kc[self.cur].addr(), vc[self.cur].addr(), if c.q_gate { p("qg") } else { 0 }, p("att"), p("attp"), step, nh, nkv, hd,
                                             1.0 / (hd as f32).sqrt(), gq, nt, attq, sel, sst, sink_addr, win)? };
                    if out_gemm {
                        g.gemm_dense(o, nt, p("att"), nh * hd, p("mix"), ne, 0)?;
                    } else if aq != 0 {
                        g.gemvq(o, p("att"), nh * hd, aq, p("mix"), ne, nt)?;
                    } else {
                        mv(o, rot("att", nh * hd, 0)?, nh * hd, "mix", ne)?;
                    }
                    }
                }
            }
            let post_hq = match &l.ffn {
                _ if dense.is_some() => 0,
                Ffn::Dense { down, .. } if vg && ne % 64 == 0 && down.cols % 64 == 0 => 0,
                Ffn::Dense { gate, up, .. } if g.gemv_input(gate.ty) != crate::backend::GemvInput::Q8_32
                    && g.gemv_input(up.ty) != crate::backend::GemvInput::Q8_32 => 0,
                Ffn::Moe { router, shared, .. } => {
                    let need_r = g.gemv_input(router.ty) == crate::backend::GemvInput::Q8_32;
                    let need_s = shared.as_ref().is_some_and(|s| {
                        g.gemv_input(s.gate.ty) == crate::backend::GemvInput::Q8_32
                            || g.gemv_input(s.up.ty) == crate::backend::GemvInput::Q8_32
                            || s.gate_inp.as_ref().is_some_and(|gi| g.gemv_input(gi.ty) == crate::backend::GemvInput::Q8_32)
                    });
                    let need_e = self.cache.as_ref().and_then(|c| c.layer(il)).is_some_and(|lx| {
                        g.gemv_input(lx.mats[0].ty) == crate::backend::GemvInput::Q8_32
                            || g.gemv_input(lx.mats[1].ty) == crate::backend::GemvInput::Q8_32
                    });
                    if need_r || need_s || need_e { p("hq") } else { 0 }
                }
                _ => p("hq"),
            };
            if let Some((_, mhc_a, mhc_f)) = &l.mhc {
                let s = c.mhc_streams;
                let d = s * ne;
                let code_a = 0x100 | s | (mhc_a.out_dim << 16);
                g.hc_write(p("mr"), p("mix"), mhc_a.buf.addr(), ne, code_a, nt, false)?;
                let ones = self.mhc_ones.as_ref().unwrap().addr();
                g.rms_norm(p("mr"), d, ones, p("xn"), d, d, nt, 1e-6)?;
                self.mv(&mhc_f.weight, p("xn"), d, mhc_f.buf.addr() + 128, mhc_f.out_dim, nt)?;
                let code_f = 0x100 | s | (mhc_f.out_dim << 16);
                g.hc_mix(p("mr"), mhc_f.buf.addr(), p("h"), ne, code_f, nt)?;
                g.rms_norm_q(p("h"), ne, l.post_norm.as_ref().unwrap().ptr, p("h"), ne, ne, nt, eps, post_hq, 0)?;
            } else {
                match (&l.post_norm, &l.hc) {
                    (Some(pn), _) => g.rms_norm_q(x, ne, pn.ptr, p("h"), ne, ne, nt, eps, post_hq, p("mix"))?,
                    (None, Some(hc)) => self.hc_read(&hc[1], x, nt, &ha, Some((p("mix"), false)))?,
                    _ => unreachable!(),
                }
            }
            rot_h()?;
        }
        {
            match &l.ffn {
                Ffn::Dense { gate, up, down } => {
                    debug_assert!(!resume);
                    if vg && ne % 64 == 0 && down.cols % 64 == 0 {
                        g.gemm_dense(gate, nt, p("h"), ne, p("ge"), down.cols, 0)?;
                        g.gemm_dense(up, nt, p("h"), ne, p("ge"), down.cols, 1 | crate::backend::SAME_X)?;
                        g.gemm_dense(down, nt, p("ge"), down.cols, p("ye"), ne, 0)?;
                    } else {
                        g.batch(&mut || mv2(gate, up, "ge", "ue"))?;
                        if let Some((s, r)) = dense {
                            g.hadamard(p("ge"), p("ue"), s[1].addr(), 0, p("ge"), down.cols, r.block, nt)?;
                            self.mv(down, p("ge"), down.cols, p("ye"), ne, nt)?;
                        } else {
                            let q = sw(down.ty, "ge", "ue", down.cols, nt, "ffq")?;
                            if q != 0 && down.adapter.is_some() { g.swiglu(p("ge"), p("ue"), nt * down.cols)?; }  // its step reads x itself
                            g.gemvq(down, p("ge"), down.cols, q, p("ye"), ne, nt)?;
                        }
                    }
                    if let Some((mk, _, mhc_f)) = &l.mhc {
                        let leave_bit = if mk & 2 != 0 { 0x200 } else { 0 };
                        let code_f = 0x100 | leave_bit | c.mhc_streams | (mhc_f.out_dim << 16);
                        g.hc_write(p("mr"), p("ye"), mhc_f.buf.addr(), ne, code_f, nt, false)?;
                        if mk & 2 != 0 {
                            g.dtod(&self.bufs["ye"], 0, &self.x, 0, 4 * nt * ne)?;
                        }
                        return Ok(0);
                    }
                    if l.hc.is_some() {
                        g.hc_write(x, p("ye"), p("inj"), ne, c.hc_n, nt, false)?;
                        return Ok(0);
                    }
                    return Ok(p("ye"));
                }
                Ffn::Moe { router, shared, bias } => {
                    let k = c.n_expert_used;
                    let kt = nt * k;
                    let ids = self.ids.addr();
                    let cache = self.cache.as_ref().unwrap();
                    anyhow::ensure!(!cache.poisoned(), "expert cache is poisoned; cannot run MoE forward");
                    let lx = cache.layer(il).unwrap();
                    let [mg, mu, md] = lx.mats;
                    let [(wg, sg), (wu, su), (wd, sd)] = cache.mat_addrs(lx);
                    let slots = self.slots.addr();
                    let (mut sq, mut dq) = (0, 0);
                    let w = worker.unwrap();
                    // Fully resident layer (and the backend takes a null mailbox): no CPU part, so `mb = 0` makes the
                    // kernels skip every mailbox store and the combine never waits (R2). Vulkan reads the mailbox
                    // unconditionally, so `moe_mailbox_optional` keeps its behaviour unchanged.
                    let fast = cache.layer_fully_resident(il) && g.moe_mailbox_optional();
                    let explicit_handoff = !fast && g.moe_explicit_handoff();
                    debug_assert!(!fast || (0..c.n_expert).all(|e| cache.slot(il, e) >= 0),
                        "the fast path needs every expert of layer {il} in VRAM");
                    let mb = if fast { 0 } else { w.mb(il) };
                    if !fast { self.mailbox_writes.set(self.mailbox_writes.get() + 1); }
                    // The previous token's routing of this layer, for the next token's prefetch (R3a).
                    let pid = self.pids.as_ref().map_or(0, |b| b.addr() + (4 * k * il) as u64);
                    // Resuming: what the skipped part left (the swiglu_q of Vulkan, the only backend that resumes).
                    if resume { dq = if g.gemv_input(md.ty) != crate::backend::GemvInput::Q8_32 { 0 } else { p("ffq") }; }
                    // Gyro files: the routed experts read the rotated h ("hr") and the rotated SwiGLU output, both as
                    // floats (`config::Hadamard`). The CPU worker rotates the plain h of the mailbox itself.
                    let rot = self.hada.as_ref().zip(c.hadamard.as_ref());
                    let hx = if rot.is_some() { p("hr") } else { p("h") };
                    let swd = || match rot {
                        Some((s, r)) => g.hadamard(p("ge"), p("ue"), s[1].addr(), 0, p("ge"), c.n_ff_exp, r.block, kt).map(|_| 0),
                        None => sw(md.ty, "ge", "ue", c.n_ff_exp, kt, "ffq"),
                    };
                    // The host share needs the CPU part (a mailbox) and a backend that is not resuming.
                    let hs = self.host_exp.as_ref().filter(|_| !fast && !resume && rot.is_none())
                        .and_then(|h| h.layers.get(il).copied().flatten().map(|l| (h.hid.addr(), h.hmin, l)));
                    let (hid, hmin) = hs.map_or((0, 0), |(a, n, _)| (a, n));
                    // Prefetch the next layer's predicted experts while this layer runs (knob off by default).
                    if !resume { self.prefetch_next(il, &**g, cache, k)?; }
                    // The shared expert's GEMVs and swiglu share batches with the routed ones.
                    let sh_gemm = vg && ne % 64 == 0 && shared.as_ref().is_some_and(|s| s.gate.cols % 64 == 0 && s.down.cols % 64 == 0);
                    if !resume {
                    if sh_gemm {
                        let s = shared.as_ref().unwrap();
                        g.gemm_dense(&s.gate, nt, p("h"), ne, p("shg"), c.n_ff_shexp, 0)?;
                        g.batch(&mut || {
                            if let Some(gi) = &s.gate_inp { mv2(router, gi, "rl", "sg")?; } else { mv(router, "h", ne, "rl", c.n_expert)?; }
                            g.gemm_dense(&s.up, nt, p("h"), ne, p("shg"), c.n_ff_shexp, 1 | crate::backend::SAME_X)
                        })?;
                    } else {
                        g.batch(&mut || {
                            if let Some(s) = shared {
                                if let Some(gi) = &s.gate_inp { mv2(router, gi, "rl", "sg")?; } else { mv(router, "h", ne, "rl", c.n_expert)?; }
                                // With a CPU part the shared expert waits for the route below.
                                if fast { mv2(&s.gate, &s.up, "shg", "shu")?; }
                            } else { mv(router, "h", ne, "rl", c.n_expert)?; }
                            Ok(())
                        })?;
                    }
                    let route = || match bias {
                        Some(bias) => g.minicpm5_moe_route(p("rl"), bias.ptr, c.n_expert, k, c.expert_weights_scale, lx.table_dev.addr(), ids, p("wts"), slots, p("wh"), p("h"), mb, ne, w.layout().h(), step, nt, pid, hid, hmin),
                        None => g.moe_route(p("rl"), c.n_expert, k, c.expert_weights_scale, lx.table_dev.addr(), ids, p("wts"), slots, p("wh"), p("h"), mb, ne, w.layout().h(), step, nt, pid, c.router_sigmoid, hid, hmin),
                    };
                    // With a CPU part the route (which raises the worker's request) goes right after the router, so the
                    // shared expert's gate/up and the rotation run while the CPU computes its experts: Qwen3.8-Flash-Next
                    // Gyro decode 33.6 -> 33.9 tok/s (6 alternated runs, all 6 won).
                    if !fast {
                        if explicit_handoff { w.check_route_idle()?; }
                        route()?;
                        if explicit_handoff {
                            // Submit `moe_route` asynchronously (with its HOST_READ barrier) and publish its
                            // timeline token so `CpuWorker` waits on `vkWaitSemaphores` before reading `BAR`.
                            let sig = g.kick_signal()?.ok_or_else(|| anyhow::anyhow!("missing route completion signal"))?;
                            w.publish_route(il, sig)?;
                        }
                        if !sh_gemm && let Some(s) = shared { mv2(&s.gate, &s.up, "shg", "shu")?; }
                    }
                    // ponytail: a launch of its own; it fits the router's batch if it shows in the decode profile.
                    if let Some((s, r)) = rot { g.hadamard(p("h"), 0, s[0].addr(), 0, hx, ne, r.block, nt)?; }
                    if fast { route()?; }
                    // A backend whose batch runs in order (HIP) does the routed and the shared SwiGLU in one launch.
                    let sw2 = !sh_gemm && rot.is_none() && !g.batch_overlaps()
                        && g.gemv_input(md.ty) == crate::backend::GemvInput::Q8_32
                        && c.n_ff_exp % 32 == 0 && c.n_ff_shexp % 32 == 0
                        && shared.as_ref().is_some_and(|s| g.gemv_input(s.down.ty) == crate::backend::GemvInput::Q8_32);
                    let mut gu_fused = false;
                    g.batch(&mut || {
                        let mg_hq = if g.gemv_input(mg.ty) == crate::backend::GemvInput::Q8_32 { p("hq") } else { 0 };
                        let mu_hq = if g.gemv_input(mu.ty) == crate::backend::GemvInput::Q8_32 { p("hq") } else { 0 };
                        if mg.ty == mu.ty && (mg.rows, mg.cols) == (mu.rows, mu.cols) {
                            if !cache.indirect() && hs.is_none() && rot.is_none() && mg_hq == 0 && g.gemv_input(md.ty) == crate::backend::GemvInput::F32
                                && g.moe_gate_up_swiglu(mg.ty, mg.rows, mg.cols, wg, wu, sg, slots, kt, hx, ne, k, p("ge"))?
                            {
                                gu_fused = true;
                            } else {
                                let w2 = if cache.indirect() { (mu.off as i64) - (mg.off as i64) } else { wu.wrapping_sub(wg) as i64 };
                                let pair = (w2, p("ue") as i64 - p("ge") as i64);
                                g.moe_gemv(mg.ty, mg.rows, mg.cols, wg, sg, slots, kt, hx, ne, k, p("ge"), Some(pair), mg_hq)?;
                            }
                        } else {
                            g.moe_gemv(mg.ty, mg.rows, mg.cols, wg, sg, slots, kt, hx, ne, k, p("ge"), None, mg_hq)?;
                            g.moe_gemv(mu.ty, mu.rows, mu.cols, wu, su, slots, kt, hx, ne, k, p("ue"), None, mu_hq)?;
                        }
                        // The host share's gate and up beside the cached experts' (the other stream), in few blocks: its
                        // blocks wait on PCIe, and in the usual launch shape they held the SMs the cached GEMVs needed.
                        if let Some((hid, _, hl)) = hs {
                            g.moe_gemv_blocks(mg.ty, mg.rows, mg.cols, hl.gate, hl.stride_gu, hid, kt, hx, ne, k, p("ge"), Some((hl.up_off, p("ue") as i64 - p("ge") as i64)), p("hq"), HOST_BLOCKS)?;
                        }
                        if !sh_gemm && (!sw2 || gu_fused) {
                            if let Some(s) = shared { sq = sw(s.down.ty, "shg", "shu", c.n_ff_shexp, nt, "shq")?; }
                        }
                        Ok(())
                    })?;
                    if sw2 && !gu_fused {
                        if g.swiglu_q2((p("ge"), p("ue"), c.n_ff_exp, kt, p("ffq")), (p("shg"), p("shu"), c.n_ff_shexp, nt, p("shq")))? {
                            (dq, sq) = (p("ffq"), p("shq"));
                        } else {
                            if let Some(s) = shared { sq = sw(s.down.ty, "shg", "shu", c.n_ff_shexp, nt, "shq")?; }
                            dq = swd()?;
                        }
                    }
                    // The step of the down's adapter reads x itself, which a quantized SwiGLU leaves out.
                    if sq != 0 && shared.as_ref().is_some_and(|s| s.down.adapter.is_some()) { g.swiglu(p("shg"), p("shu"), nt * c.n_ff_shexp)?; }
                    if sh_gemm {
                        let s = shared.as_ref().unwrap();
                        g.gemm_dense(&s.down, nt, p("shg"), c.n_ff_shexp, p("shy"), ne, 0)?;
                        if !gu_fused { dq = swd()?; }
                    } else {
                        g.batch(&mut || {
                            if !sw2 && !gu_fused { dq = swd()?; }
                            if let Some(s) = shared { g.gemvq(&s.down, p("shg"), c.n_ff_shexp, sq, p("shy"), ne, nt)?; }
                            Ok(())
                        })?;
                    }
                    }
                    let (sh, sg) = match shared { Some(s) => (p("shy"), if s.gate_inp.is_some() { p("sg") } else { 0 }), None => (0, 0) };
                    // Hyper-connections: the FFN output collects in "mo" (zero) and goes to the streams from there.
                    let fx = if l.hc.is_some() { p("mo") } else { x };
                    if let Some((hid, _, hl)) = hs {
                        g.moe_gemv_blocks(md.ty, md.rows, md.cols, hl.down, hl.stride_d, hid, kt, p("ge"), md.cols, 1, p("ye"), None, dq, HOST_BLOCKS)?;
                    }
                    let combine_mb = if explicit_handoff { 0 } else { mb };
                    if self.dense_pf.is_some() && combine_mb != 0 && nt <= 4 {
                        // `moe_down_combine`'s two halves (the trait default, which HIP uses), with the prefetch between
                        // them: the resident experts' down GEMV stays ahead of it and overlaps the CPU worker.
                        g.moe_gemv(md.ty, md.rows, md.cols, wd, sd, slots, kt, p("ge"), md.cols, 1, p("ye"), None, dq)?;
                        self.dense_prefetch_next(il, &**g, combine_mb, slots, kt, step)?;
                        g.moe_combine(fx, p("ye"), p("wh"), k, sh, sg, combine_mb, w.layout().y(), step, slots, md.rows, nt)?;
                    } else {
                        g.moe_down_combine(md.ty, md.rows, md.cols, wd, sd, slots, k, p("ge"), p("ye"), dq,
                                            fx, p("wh"), sh, sg, combine_mb, w.layout().y(), step, nt)?;
                    }
                    if explicit_handoff {
                        // Submit GPU-resident gate/up/down/combine work to overlap with `CpuWorker`, then wait
                        // only for missed CPU expert results before accumulating into `fx`.
                        // Phase separation is architecturally inspired by `Engine::moe()` / `Engine::moe_add()`
                        // by `@VecSzn` in `https://github.com/simplexai-labs/PolyStrata` (commit `1be15a41`,
                        // PR #357); no PolyStrata source code is reused.
                        g.kick()?;
                        let mut route_scratch = self.handoff_route_scratch.borrow_mut();
                        let mut cpu_y = self.handoff_cpu_y.borrow_mut();
                        if w.read_missed_y(il, nt, &mut route_scratch, &mut cpu_y)? {
                            g.put(&cpu_y, &self.bufs["ye"], 0)?;
                            g.add(fx, p("ye"), nt * ne)?;
                        }
                    }
                    // The CPU worker adds the deltas of its experts (slot -1); these are the resident ones.
                    for d in self.lora_down.get(&il).into_iter().flatten().filter(|_| !self.lora_host_deltas) {
                        let tmp = self.lora_tmp.as_ref().unwrap().addr();
                        g.lora_rows(d.a.addr(), d.b.addr(), d.rank, c.n_ff_exp, ne, d.nexp, p("ge"), dq, kt, ids, slots, p("wts"), d.mult, tmp, k, fx)?;
                    }
                    if self.lora_host_deltas {
                        let use_ge = dq == 0;
                        let (res_buf, res_off) = if l.hc.is_some() { (&self.bufs["mo"], 0) } else { (x_buf, x_off) };
                        self.apply_lora_gpu_down(il, nt, k, c.n_ff_exp, c.n_embd, res_buf, res_off, use_ge)?;
                    }
                    // Deferred into the next layer's hc_read, where it runs fused with the norm (`hc_defer`).
                    if l.hc.is_some() {
                        if self.hc_defer.get() { self.hc_pend.set(p("mo")); } else { g.hc_write(x, p("mo"), p("inj"), ne, c.hc_n, nt, true)?; }
                    }
                }
            }
        }
        Ok(0)
    }

    /// Whether this part's experts are all in VRAM and the backend takes `mb = 0`: no worker request, no mailbox
    /// write or read, no `record`, no `adapt` (issue #34 R2). Recomputed on every call (after the load and after every
    /// `adapt`), so the flag can never disagree with the placement tables.
    pub fn expert_fast_path(&self) -> bool {
        self.cache.as_ref().is_some_and(|c| c.fully_resident()) && self.gpu.moe_mailbox_optional()
    }

    /// Serve policy: keep the reply's hot experts and routing counts across prompts (see `keep_decode_set`). `serve` turns it on;
    /// a split model's other parts follow through `next`.
    pub fn set_decode_only(&mut self, on: bool) {
        self.keep_decode_set = on;
        // Fewer swaps than a benchmark run while an upload is a host copy that may fault pages in: there 64 swaps every
        // 8 tokens spend more on uploads and page-cache churn than the extra hits return. Locked pages do not fault, and
        // the default cadence decodes faster.
        if !self.m.w.g.experts_locked() {
            if std::env::var_os("STRATA_ADAPT_EVERY").is_none() { self.adapt_every = 16; }
            if std::env::var_os("STRATA_ADAPT_SWAPS").is_none() { self.adapt_swaps = 16; }
        }
        if let Some(n) = self.next.as_mut() { n.set_decode_only(on); }
    }

    /// The worker sequence number to publish in `step_buf`: 0 on the fast path, where the GPU asks the worker nothing.
    fn begin_seq(&mut self) -> u32 {
        let fast = self.expert_fast_path();
        if fast {
            return 0;
        }
        let Some(w) = self.worker.as_mut() else { return 0; };
        if let Some(cache) = self.cache.as_ref().filter(|_| self.gpu.moe_mailbox_optional()) {
            let active: Vec<usize> = (self.first..self.first + self.layers.len())
                .filter(|&il| cache.layer(il).is_some() && !cache.layer_fully_resident(il))
                .collect();
            if active.is_empty() {
                return 0;
            }
            return w.begin_layers(active);
        }
        w.begin()
    }

    /// Bytes of routed-expert weights one decode token reads from this part (0: no expert cache).
    pub fn expert_bytes_per_token(&self) -> usize {
        self.cache.as_ref().map_or(0, |c| c.token_bytes(self.m.cfg.n_expert_used))
    }

    /// Hint the next MoE layer's predicted experts into L2 (their routing of the previous token: `pids`) while this
    /// layer runs. R3a, `STRATA_MOE_PREFETCH=1` only (`pids` is None otherwise), a hint with no correctness role.
    fn prefetch_next(&self, il: usize, g: &dyn Backend, cache: &ExpertCache, k: usize) -> anyhow::Result<()> {
        let Some(pids) = &self.pids else { return Ok(()) };
        let last = self.first + self.layers.len();
        let Some(nil) = (il + 1..last).find(|&j| cache.layer(j).is_some()) else { return Ok(()) };
        let Some((table, base, stride, bytes)) = cache.prefetch_geom(nil) else { return Ok(()) };
        g.moe_prefetch(pids.addr() + (4 * k * nil) as u64, k, table, base, stride, bytes)
    }

    /// Read the next layer's dense weights into cache while the combine of layer `il` may wait for the CPU worker
    /// (`STRATA_DENSE_PREFETCH`; `dense_pf` is None otherwise). A hint with no correctness role.
    fn dense_prefetch_next(&self, il: usize, g: &dyn Backend, mb: u64, slots: u64, kt: usize, step: u64) -> anyhow::Result<()> {
        let Some(d) = &self.dense_pf else { return Ok(()) };
        let nx = il + 1 - self.first;
        let Some(&n) = d.n.get(nx).filter(|&&n| n > 0) else { return Ok(()) };
        g.dense_prefetch(mb, slots, kt, step, d.table.addr() + (16 * DENSE_PF_MAX * nx) as u64, n)
    }

    /// Advance the position and update expert statistics and placement after a token.
    fn apply_lora_gpu_down(&self, il: usize, nt: usize, k: usize, ff: usize, ne: usize, res_buf: &Buf, res_off: usize, use_ge: bool) -> anyhow::Result<()> {
        if !self.lora_applied.borrow_mut().insert(il) { return Ok(()); }
        let name = format!("blk.{il}.ffn_down_exps.weight");
        let mut adapters: Vec<(f32, f32, &crate::model::LoraEntry)> = Vec::new();
        for lora in &self.m.loras {
            if let Some(e) = lora.entries.get(&name) {
                adapters.push((lora.scale, lora.alpha, e));
            }
        }
        if adapters.is_empty() { return Ok(()); }
        let kt = nt * k;
        let slots = self.gpu.get::<i32>(&self.slots, 0, kt)?;
        let ids = self.gpu.get::<i32>(&self.ids, 0, kt)?;
        let wts = self.gpu.get::<f32>(&self.bufs["wts"], 0, kt)?;
        // activation: float (ge, post-swiglu) for float weights; dequantized ffq (Q8) for quantized
        let mut acts = vec![0f32; kt * ff];
        if use_ge {
            let ge = self.gpu.get::<f32>(&self.bufs["ge"], 0, kt * ff)?;
            acts.copy_from_slice(&ge);
            // The delta reads the plain SwiGLU output, "ge" holds the rotated one.
            if let Some(r) = &self.m.cfg.hadamard { for a in acts.chunks_exact_mut(ff) { r.unrotate(a); } }
        } else {
            let quant_bytes = kt * ff;
            let quant_words = quant_bytes / 4;
            let scale_words = kt * (ff / 32);
            let packed = self.gpu.get::<f32>(&self.bufs["ffq"], 0, quant_words + scale_words)?;
            // quantized region: first quant_words f32s hold int8 bytes; scales follow
            let mut bytes = vec![0u8; quant_bytes];
            for w in 0..quant_words {
                let v = packed[w].to_bits();
                bytes[w*4] = (v & 0xff) as u8;
                bytes[w*4+1] = ((v >> 8) & 0xff) as u8;
                bytes[w*4+2] = ((v >> 16) & 0xff) as u8;
                bytes[w*4+3] = ((v >> 24) & 0xff) as u8;
            }
            let scales = &packed[quant_words..quant_words + scale_words];
            for slot in 0..kt {
                for blk in 0..(ff / 32) {
                    let scale = scales[slot * (ff / 32) + blk];
                    for i in 0..32 {
                        let byte = bytes[slot * ff + blk * 32 + i] as i8;
                        acts[slot * ff + blk * 32 + i] = byte as f32 * scale;
                    }
                }
            }
        }
        let mut residual = self.gpu.get::<f32>(res_buf, res_off, nt * ne)?;
        for t in 0..nt {
            for j in 0..k {
                let slot = t * k + j;
                if slots[slot] < 0 { continue; }
                let expert_id = ids[slot] as usize;
                let w = wts[slot];
                let act = &acts[slot * ff..(slot + 1) * ff];
                for (scale, alpha, entry) in &adapters {
                    let ei = if entry.n_expert == 1 { 0 } else { expert_id };
                    if ei >= entry.n_expert && entry.n_expert > 1 { continue; }
                    let a = &entry.a[ei];
                    let b = &entry.b[ei];
                    let rank = entry.rank;
                    let in_dim = entry.in_dim;
                    let out_dim = entry.out_dim;
                    let mult = if *alpha > 0.0 { *scale * *alpha / rank as f32 } else { *scale };
                    for o in 0..out_dim {
                        let mut s = 0f32;
                        for r in 0..rank {
                            let mut dot = 0f32;
                            for i in 0..in_dim {
                                dot += a[r * in_dim + i] * act[i];
                            }
                            s += b[o * rank + r] * dot;
                        }
                        residual[t * ne + o] += w * mult * s;
                    }
                }
            }
        }
        self.gpu.put(&residual, res_buf, res_off)?;
        Ok(())
    }

    fn after_forward(&mut self, nt: usize) -> anyhow::Result<()> {
        self.pos += nt;
        if let Some(df) = self.dflash.as_mut() {
            df.pend_ctx = nt;
        }
        self.after_experts(nt, self.pos)?;
        if let Some(n) = self.next.as_mut() {
            n.adapt_every = self.adapt_every;
            n.adapt_swaps = self.adapt_swaps;
            n.keep_decode_set = self.keep_decode_set;
            n.after_forward(nt)?;
        }
        Ok(())
    }

    /// Expert statistics after a forward of `nt` tokens, and the placement update every `adapt_every` tokens of
    /// `count`.
    fn after_experts(&mut self, nt: usize, count: usize) -> anyhow::Result<()> {
        self.tokens += nt;
        let fast = self.expert_fast_path();
        let k = self.m.cfg.n_expert_used;
        if let (Some(cache), Some(w)) = (self.cache.as_mut(), self.worker.as_ref()) {
            for il in self.first..self.first + self.layers.len() {
                if cache.layer(il).is_none() { continue; }
                // Fast path: every routed expert of the layer is resident by construction, so each token reads k
                // hits and the mailbox is not touched. Reading it back to learn that would cost what R2 removes.
                if fast || (cache.layer_fully_resident(il) && self.gpu.moe_mailbox_optional()) {
                    self.hits += k * nt;
                    continue;
                }
                let r = w.routing(il);
                self.mailbox_reads.set(self.mailbox_reads.get() + 1);
                let (hits, misses) = tally(&r);
                self.hits += hits;
                self.misses += misses;
                debug_assert!(misses == 0 || !cache.fully_resident(), "a missed expert in a fully resident cache");
                cache.record(il, &r.iter().map(|x| x.0).collect::<Vec<_>>());
            }
            self.cpu_time = w.busy();
            // No swap can be beneficial with no miss: `adapt` would only scan all 10240 entries (R2).
            if !fast && self.adapt_every > 0 && (count - nt) / self.adapt_every < count / self.adapt_every {
                finish_cache_update(&*self.gpu, cache.adapt(self.m, &*self.gpu, self.adapt_swaps))?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        adaptive_draft_len, adaptive_pause_after_miss, dflash_gate_max, DraftGate, GpuModel, Growth, KvHeadroom,
        KvPlan, KV_START, check_unified_ctx, kv_growth_step, ngram_at, ngram_present, ngram_set, ngram_swap,
        reclaim_plan, split_ends, split_shares, tally, unified_plan, unified_plan_with,
        graded_draft_len, parse_mtp_adapt_thresh,
    };
    use crate::ngram::{NgramConfig, NgramDrafter, SpecType};
    use crate::backend::GpuTensor;
    use crate::gguf::Gguf;
    use crate::model::Model;
    use crate::quant::GgmlType;

    #[test]
    fn decode_attq_follows_projection_input() {
        use crate::backend::GemvInput::{F32, Q8_32};
        for backend in ["cuda", "hip", "vulkan", "metal"] {
            for ty in [GgmlType::F32, GgmlType::F16, GgmlType::MXFP8] {
                assert!(!super::decode_needs_attq(F32, ty, backend, false, false));
            }
            for ty in [GgmlType::Q4K, GgmlType::Q8_0] {
                assert!(super::decode_needs_attq(Q8_32, ty, backend, false, false));
                // A backend can consume float activations even for integer weights.
                assert!(!super::decode_needs_attq(F32, ty, backend, false, false));
            }
            assert_eq!(super::decode_needs_attq(F32, GgmlType::BF16, backend, false, false), backend == "cuda");
        }
    }

    #[test]
    fn decode_attq_stays_off_for_gemm_and_rotation() {
        use crate::backend::GemvInput::{F32, Q8_32};
        for (input, ty) in [(Q8_32, GgmlType::Q4K), (F32, GgmlType::BF16)] {
            assert!(!super::decode_needs_attq(input, ty, "cuda", true, false));
            assert!(!super::decode_needs_attq(input, ty, "cuda", false, true));
        }
    }

    /// A registration thread that the system refuses (on Linux here for its stack) leaves none behind and no error; one that starts is
    /// told to stop and joined on drop.
    #[test]
    fn a_registration_thread_that_does_not_start_is_no_error() {
        use std::sync::{Arc, atomic::{AtomicBool, Ordering::Relaxed}};
        // Elsewhere such a stack may end the process instead.
        #[cfg(target_os = "linux")]
        {
            let refused = std::thread::Builder::new().stack_size(1 << 60).spawn(|| ());
            assert!(refused.is_err());
            assert!(super::ExpertRegistration::started(Arc::new(AtomicBool::new(false)), refused).is_none());
        }
        assert!(super::ExpertRegistration::started(Arc::new(AtomicBool::new(false)), Err(std::io::ErrorKind::OutOfMemory.into())).is_none());
        let (stop, ended) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
        let (halt, end) = (stop.clone(), ended.clone());
        let thread = std::thread::Builder::new().spawn(move || { while !halt.load(Relaxed) { std::thread::yield_now(); } end.store(true, Relaxed); });
        drop(super::ExpertRegistration::started(stop, thread).expect("started"));
        assert!(ended.load(Relaxed));
    }

    /// Expert tensors that share pages, on a card that takes each page once and whole (HIP): every byte is registered. A card that takes
    /// tensors (CUDA) gets them as they are.
    #[test]
    fn neighbouring_expert_tensors_are_all_registered() {
        const PAGE: usize = 4096;
        let v = vec![0u8; 12 * PAGE];
        let at = v.as_ptr().align_offset(PAGE);
        let t = |off: usize, n: usize| &v[at + off..at + off + n];
        // Layer 0's three tensors side by side, layer 1's in the last page of them, layer 2's apart.
        let pages = [(0, t(100, 5000)), (0, t(5100, 5000)), (0, t(10100, 5000)), (1, t(15100, 1000)), (2, t(6 * PAGE + 32, PAGE))];
        let be = crate::expert_cache::tests::StubPin::new(|_| Ok(true), vec![]);
        super::register_at_load(&be, &pages, "");
        let got = be.pinned.lock().unwrap().clone();
        let mut taken = std::collections::HashSet::new();
        for &(s, n) in &got { for p in s / PAGE..(s + n).div_ceil(PAGE) { assert!(taken.insert(p), "page {p:#x} registered twice"); } }
        for (il, d) in pages { let a = d.as_ptr() as usize; assert!(got.iter().any(|&(s, n)| s <= a && a + d.len() <= s + n), "a tensor of layer {il} is not registered"); }
    }

    /// PLE tiled in slices (`STRATA_PLE_TILE`) gives the bits of the untiled block on the same input, and the conv
    /// ring state carries across the slice boundary.
    #[test]
    fn ple_tiled_matches_untiled_bits() {
        let dir = std::env::temp_dir().join(format!("strata_ple_tile_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        crate::testutil::make_qwen3(&path, 0);
        let gg = Gguf::open(&path).unwrap();
        let mut m = Model::load(&gg).unwrap();
        m.cfg.hc_n = 4;
        m.cfg.hc_rank = 16;
        let c = &m.cfg;
        let (ne, hc) = (c.n_embd, c.hc_n);
        let d = hc * ne;
        let devs: Vec<Box<dyn crate::backend::Backend>> =
            [crate::hip::Gpu::new(0).map(|g| Box::new(g) as Box<dyn crate::backend::Backend>),
             crate::cuda::Gpu::new(0).map(|g| Box::new(g) as Box<dyn crate::backend::Backend>),
             crate::vulkan::Vk::new(0).map(|g| Box::new(g) as Box<dyn crate::backend::Backend>)].into_iter().flatten().collect();
        if devs.is_empty() { eprintln!("SKIP: no GPU backend"); return; }
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        let vals = |n: usize, seed: f32| -> Vec<f32> { (0..n).map(|i| (((i as f32 * 0.7548777 + seed).fract()) - 0.5) * 2.0).collect() };
        for gpu in devs {
            let g = gpu.as_ref();
            let mk = |ty: GgmlType, rows: usize, cols: usize, v: Vec<f32>| -> GpuTensor {
                let b = g.zeros::<f32>(v.len()).unwrap();
                g.put(&v, &b, 0).unwrap();
                GpuTensor::new(ty, rows, cols, b)
            };
            let pl = super::Ple {
                key: mk(GgmlType::F32, d, ne, vals(d * ne, 0.1)),
                value: mk(GgmlType::F32, ne, ne, vals(ne * ne, 0.2)),
                norm_key: mk(GgmlType::F32, d, 1, vals(d, 0.3).into_iter().map(|v| v + 1.0).collect()),
                norm_query: mk(GgmlType::F32, d, 1, vals(d, 0.4).into_iter().map(|v| v + 1.0).collect()),
                norm_conv: mk(GgmlType::F32, d, 1, vals(d, 0.5).into_iter().map(|v| v + 1.0).collect()),
                conv: mk(GgmlType::F32, d, 4, vals(d * 4, 0.6)),
            };
            let nt = 2048;
            let x0 = vals(nt * d, 0.7);
            let e0 = vals(nt * ne, 0.8);
            let run = |tile: usize| -> (Vec<f32>, Vec<f32>) {
                let xb = g.zeros::<f32>(nt * d).unwrap();
                let eb = g.zeros::<f32>(nt * ne).unwrap();
                g.put(&x0, &xb, 0).unwrap();
                g.put(&e0, &eb, 0).unwrap();
                let ring = g.zeros::<f32>(16 * d).unwrap();
                let ple_step = g.zeros::<i32>(2).unwrap();
                let pt = if tile == 0 { nt } else { tile.min(nt).max(1) };
                let mut off = 0usize;
                let mut take = |n: usize| { let o = off; off += n; o };
                let (xn, lo, hg, h, pk, pq, pg, pn, pv) = (take(d * nt), take(m.cfg.hc_rank * nt), take(d * nt), take(d * nt),
                    take(d * pt), take(d * pt), take(d * pt), take(d * pt), take(ne * pt));
                // Compare the shared prefill buffers with a reference using distinct storage.
                let (pg, pn) = if tile == 0 { (pg, pn) } else { (xn, pk) };
                let slab = g.zeros::<f32>(off).unwrap();
                let sb = slab.addr();
                let a = super::HcAt { xn: sb + 4 * xn as u64, xnq: 0, lo: sb + 4 * lo as u64, hg: sb + 4 * hg as u64, inj: 0,
                    h: sb + 4 * h as u64, hq: 0, emb: eb.addr(), pk: sb + 4 * pk as u64, pq: sb + 4 * pq as u64,
                    pg: sb + 4 * pg as u64, pn: sb + 4 * pn as u64, pv: sb + 4 * pv as u64, gemm: true };
                g.put(&[0i32, 0], &ple_step, 0).unwrap();
                super::ple_block(g, c, &pl, xb.addr(), eb.addr(), ring.addr(), ple_step.addr(), &ple_step, 0, nt, tile, &a).unwrap();
                (g.get::<f32>(&xb, 0, nt * d).unwrap(), g.get::<f32>(&ring, 0, 16 * d).unwrap())
            };
            let (xw, rw) = run(0);
            for tile in [nt, 1024usize, 333, 1] {
                let (xt, rt) = run(tile);
                assert!(bits(&xw) == bits(&xt), "PLE tiled in {tile} rows differs from the untiled block");
                assert!(bits(&rw) == bits(&rt), "PLE ring after tiling in {tile} rows differs");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn ngram_cfg() -> NgramConfig {
        NgramConfig {
            types: vec![SpecType::NgramMapK4v],
            draft_max: 8,
            size_n: 2,
            size_m: 4,
            min_hits: 1,
            ..Default::default()
        }
    }

    fn ngram_drafter(history: &[u32]) -> NgramDrafter {
        let mut d = NgramDrafter::new(ngram_cfg(), None).unwrap();
        d.begin(history);
        d
    }

    /// The per-slot n-gram fields of `GpuModel`, mirrored so the shared helpers can be tested without a GPU.
    struct NgramBank {
        cur: usize,
        current: Option<NgramDrafter>,
        slots: Vec<Option<NgramDrafter>>,
    }

    impl NgramBank {
        fn new(n: usize) -> Self {
            Self { cur: 0, current: None, slots: (0..n).map(|_| None).collect() }
        }
        fn use_slot(&mut self, s: usize) { ngram_swap(&mut self.current, &mut self.slots, &mut self.cur, s); }
        fn set(&mut self, s: usize, d: Option<NgramDrafter>) { ngram_set(&mut self.current, &mut self.slots, self.cur, s, d); }
        fn get(&mut self, s: usize) -> Option<&mut NgramDrafter> { ngram_at(&mut self.current, &mut self.slots, self.cur, s) }
        fn any(&self, s: usize) -> bool { ngram_present(&self.current, &self.slots, self.cur, s) }
    }

    const HIST0: [u32; 20] = [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4];
    const HIST1: [u32; 20] = [10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30, 40];

    /// Drafts and accepts stay in the drafter of the slot they were made for.
    #[test]
    fn ngram_drafters_are_independent_per_slot() {
        let mut bank = NgramBank::new(2);
        bank.set(0, Some(ngram_drafter(&HIST0)));
        bank.set(1, Some(ngram_drafter(&HIST1)));
        assert!(bank.any(0) && bank.any(1));

        assert_eq!(bank.get(0).unwrap().draft(5, 4), vec![6, 7, 8, 1]);
        bank.get(0).unwrap().accept(&[5, 6]);
        assert_eq!(bank.get(1).unwrap().draft(50, 4), vec![60, 70, 80, 10]);

        // Neither drafting nor accepting for slot 0 touched slot 1's history (or vice versa).
        assert_eq!(bank.get(0).unwrap().history, [HIST0.as_slice(), &[5, 6]].concat());
        assert_eq!(bank.get(1).unwrap().history, HIST1.to_vec());
    }

    /// `use_slot` carries the current drafter to its slot and takes the target slot's, so the current field always
    /// belongs to the selected slot.
    #[test]
    fn use_slot_swaps_the_current_ngram_drafter() {
        let mut bank = NgramBank::new(2);
        bank.set(0, Some(ngram_drafter(&HIST0)));
        bank.set(1, Some(ngram_drafter(&HIST1)));

        bank.use_slot(1);
        assert_eq!(bank.cur, 1);
        assert_eq!(bank.current.as_ref().unwrap().history, HIST1);
        assert!(bank.any(1));
        bank.current.as_mut().unwrap().accept(&[10, 20]);
        let hist1 = [HIST1.as_slice(), &[10, 20]].concat();
        assert_eq!(bank.current.as_ref().unwrap().history, hist1);

        bank.use_slot(0);
        assert_eq!(bank.cur, 0);
        assert_eq!(bank.current.as_ref().unwrap().history, HIST0);
        assert!(bank.any(0) && bank.any(1));

        bank.use_slot(1);
        assert_eq!(bank.current.as_ref().unwrap().history, hist1);
    }

    /// Borrowing another slot's drafter (`slot_ngram`) must not select that slot.
    #[test]
    fn slot_ngram_access_keeps_the_current_slot() {
        let mut bank = NgramBank::new(2);
        bank.set(0, Some(ngram_drafter(&HIST0)));
        bank.set(1, Some(ngram_drafter(&HIST1)));
        bank.use_slot(1);
        let before = bank.current.as_ref().unwrap().history.clone();

        assert_eq!(bank.get(0).unwrap().history, HIST0);
        assert_eq!(bank.cur, 1);
        assert_eq!(bank.current.as_ref().unwrap().history, before);
    }

    /// `set_slot_ngram` installs/removes a drafter for any slot without changing the current one.
    #[test]
    fn set_slot_ngram_round_trips_without_switching() {
        let mut bank = NgramBank::new(2);
        bank.set(0, Some(ngram_drafter(&HIST0)));
        bank.use_slot(1);
        bank.set(1, Some(ngram_drafter(&HIST1)));
        assert!(bank.any(0) && bank.any(1) && bank.current.is_some());
        bank.set(1, None);
        assert!(!bank.any(1));
        assert!(bank.get(1).is_none());
        assert!(bank.any(0) && bank.current.is_none());
        assert_eq!(bank.cur, 1);
    }

    /// `reset` clears only the selected slot's drafter.
    #[test]
    fn reset_clears_only_the_current_slots_ngram() {
        let mut bank = NgramBank::new(2);
        bank.set(0, Some(ngram_drafter(&HIST0)));
        bank.set(1, Some(ngram_drafter(&HIST1)));
        bank.use_slot(0);
        bank.current.as_mut().unwrap().reset();
        assert!(bank.current.as_ref().unwrap().history.is_empty());
        bank.use_slot(1);
        assert_eq!(bank.current.as_ref().unwrap().history, HIST1);
    }


    #[test]
    fn dflash_shortens_after_misses_and_recovers_within_cap() {
        let (mut block, mut streak) = (8, 0);
        for (accepted, expected) in [(0, 3), (2, 3), (0, 3), (0, 1), (1, 1), (0, 1), (1, 1), (1, 3)] {
            (block, streak) = super::dflash_probe(block, streak, accepted);
            assert_eq!((block - 1).min(3), expected);
        }
    }

    #[test]
    fn draft_head_excludes_saved_image_keys() {
        let ids = [4, 5, 6];
        assert!(!super::image_reuse_keys(&ids, 2, true).starts_with(&ids[..2]));
        assert!(super::image_reuse_keys(&ids, 2, false).starts_with(&ids[..2]));
    }

    fn pool_entry(ids: &[u32], scope: super::Scope, sys: bool) -> super::Parked {
        let rows = ids.len();
        super::Parked::new(ids.to_vec(), scope, vec![super::PartCopy {
            ple_prev: [0, 0], rows, slot: vec![vec![0u8; 8]], kv: vec![vec![0u8; rows * 4]],
        }], sys)
    }

    /// The RAM prompt-cache pool: exact copied-payload bytes, duplicate/prefix replacement, deterministic LRU with
    /// access touches and handle tie-break, oversized/large-beside-pinned rejection without flushing residents, and
    /// stable-handle consumption.
    #[test]
    fn prompt_cache_pool_lru_accounting_pin_and_tie_break() {
        use super::{ParkedPool, Scope};
        let entry = |ids: &[u32], sys: bool| pool_entry(ids, Scope::new(0, None), sys);
        let bytes = |ids: &[u32]| 8 + ids.len() * 4;
        let mut pool = ParkedPool::default();
        let a_ids = [1u32, 2, 3, 4];
        let a = entry(&a_ids, false);
        assert_eq!(a.bytes(), bytes(&a_ids), "slot + KV payload only");
        assert!(pool.insert(a, 1000));
        assert_eq!((pool.len(), pool.total_bytes()), (1, bytes(&a_ids)));
        // Replacing the same state keeps one copy and inherits the sys stash bit.
        assert!(pool.insert(entry(&a_ids, true), 1000));
        assert_eq!((pool.len(), pool.total_bytes()), (1, bytes(&a_ids)));
        assert!(pool.entries[0].sys);
        // A then B, touch A via a prefix match, then insert C under a two-entry cap: B is evicted.
        let b = [5u32, 6, 7, 8];
        let c = [9u32, 10, 11, 12];
        let cap = 2 * bytes(&a_ids);
        assert!(pool.insert(entry(&b, false), cap));
        let a_handle = pool.best_prefix(&Scope::new(0, None), &[1u32, 2, 3, 4, 9], |_| true).unwrap().1;
        assert!(pool.touch(a_handle));
        assert!(pool.insert(entry(&c, false), cap));
        assert_eq!(pool.len(), 2);
        assert!(pool.entries.iter().any(|p| p.ids == a_ids), "scored A survives");
        assert!(pool.entries.iter().any(|p| p.ids == c));
        assert!(!pool.entries.iter().any(|p| p.ids == b), "unscored B evicted");
        assert_eq!(pool.total_bytes(), cap);
        // Oversized entry is rejected without flushing residents.
        let big = pool_entry(&[1u32; 16], Scope::new(0, None), false);
        let before = (pool.len(), pool.total_bytes());
        assert!(big.bytes() > cap);
        assert!(!pool.insert(big, cap));
        assert_eq!((pool.len(), pool.total_bytes()), before);
        // Prefix shadowing drops a non-sys shorter state but keeps a sys state.
        let short = [1u32, 2, 3, 4];
        let long = [1u32, 2, 3, 4, 5, 6];
        let mut pool = ParkedPool::default();
        assert!(pool.insert(entry(&short, false), 1000));
        assert!(pool.insert(entry(&long, false), 1000));
        assert_eq!(pool.len(), 1);
        assert!(pool.entries[0].ids == long);
        assert_eq!(pool.total_bytes(), bytes(&long));
        let mut pool = ParkedPool::default();
        assert!(pool.insert(entry(&short, true), 1000));
        assert!(pool.insert(entry(&long, false), 1000));
        assert_eq!(pool.len(), 2, "a sys state is not shadowed");
        assert_eq!(pool.total_bytes(), bytes(&short) + bytes(&long));
        // Pin protection: a pinned candidate is never evicted or replaced; snapshots that cannot fit beside it are
        // rejected without flushing other residents; unpin keeps it retryable.
        let mut pool = ParkedPool::default();
        let cap = bytes(&long);
        assert!(pool.insert(entry(&long, false), cap));
        let h = pool.best_prefix(&Scope::new(0, None), &long, |_| true).unwrap().1;
        assert!(pool.pin(h));
        assert!(!pool.insert(entry(&long, false), cap), "a duplicate of the pinned candidate is rejected");
        let other = [7u32, 8, 9, 10];
        assert!(!pool.insert(entry(&other, false), cap), "does not fit beside the pinned candidate");
        assert_eq!(pool.len(), 1);
        assert!(pool.get(h).is_some());
        // A fitting entry beside a pinned one is accepted; eviction skips the pinned candidate.
        let mut pool2 = ParkedPool::default();
        let cap3 = 3 * bytes(&short);
        assert!(pool2.insert(entry(&short, false), cap3));
        let h2 = pool2.entries[0].handle;
        assert!(pool2.pin(h2));
        assert!(pool2.insert(entry(&long, false), cap3));
        assert!(pool2.insert(entry(&other, false), cap3));
        assert!(pool2.entries.iter().any(|p| p.handle == h2), "pinned entry never evicted");
        assert!(pool2.total_bytes() <= cap3);
        assert!(pool2.entries.iter().any(|p| p.ids == other));
        // Deterministic tie-break with equal access stamps: the older stable handle is evicted first.
        let mut pool3 = ParkedPool::default();
        let first = [1u32, 2, 3, 4];
        let second = [5u32, 6, 7, 8];
        let third = [9u32, 10, 11, 12];
        assert!(pool3.insert(entry(&first, false), 1000));
        assert!(pool3.insert(entry(&second, false), 1000));
        pool3.entries[0].last_used = 1;
        pool3.entries[1].last_used = 1;
        assert!(pool3.entries[0].handle < pool3.entries[1].handle);
        assert!(pool3.insert(entry(&third, false), 2 * bytes(&first)));
        assert!(!pool3.entries.iter().any(|p| p.ids == first), "the smaller handle is evicted on a timestamp tie");
        assert!(pool3.entries.iter().any(|p| p.ids == second));
        assert!(pool3.entries.iter().any(|p| p.ids == third));
        // Consume removes by stable handle and subtracts its cached payload bytes exactly.
        let handle = pool3.entries[0].handle;
        let before = pool3.total_bytes();
        let removed = pool3.consume(handle).unwrap();
        assert_eq!(pool3.total_bytes(), before - removed.bytes());
        assert_eq!(pool3.len(), 1);
        pool.unpin(h);
        assert!(pool.get(h).is_some(), "unpinned candidate remains retryable");
        // Spill offer around LRU eviction: insert_with_evictions returns the same deterministic victim with the
        // stable handle it had in L1, in eviction order, so a caller can offer exactly that state to the archive.
        let mut p = ParkedPool::default();
        let first = [1u32, 2, 3, 4];
        let second = [5u32, 6, 7, 8];
        let third = [9u32, 10, 11, 12];
        assert!(p.insert(entry(&first, false), 2 * bytes(&first)));
        let victim_handle = p.entries[0].handle;
        assert!(p.insert(entry(&second, false), 2 * bytes(&first)));
        let (accepted, evicted) = p.insert_with_evictions(entry(&third, false), 2 * bytes(&first));
        assert!(accepted);
        assert_eq!(evicted.len(), 1, "one LRU victim offered");
        assert_eq!(evicted[0].ids, first);
        assert_eq!(evicted[0].handle, victim_handle, "stable victim handle preserved");
        assert_eq!(evicted[0].bytes(), bytes(&first));
        assert_eq!((p.len(), p.total_bytes(), p.evictions), (2, 2 * bytes(&first), 1));
        assert!(p.entries.iter().any(|x| x.ids == second) && p.entries.iter().any(|x| x.ids == third));
    }

    /// Equal-length eligible parked prefixes break ties by most recent `last_used`, then stable handle, and scoring
    /// reads recency without changing it (the caller advances the stamp).
    #[test]
    fn parked_pool_best_prefix_orders_equal_length_by_last_used_then_handle() {
        use super::{ParkedPool, Scope};
        let scope = Scope::new(0, None);
        let ids = [1u32, 2, 3, 4];
        let mut pool = ParkedPool::default();
        // Two eligible entries of the same length/scope (e.g. a retained sys copy and its replacement): distinct
        // stable handles with equal access stamps first prove the deterministic handle tie-break.
        let mut first = pool_entry(&ids, scope.clone(), false);
        first.handle = 3;
        first.last_used = 0;
        let mut second = pool_entry(&ids, scope.clone(), false);
        second.handle = 7;
        second.last_used = 0;
        pool.entries.extend([first, second]);
        let query = [1u32, 2, 3, 4, 9];
        assert_eq!(pool.best_prefix(&scope, &query, |_| true), Some((4, 7)), "newer stable handle wins a recency tie");
        let stamps = pool.entries.iter().map(|p| p.last_used).collect::<Vec<_>>();
        assert_eq!(pool.best_prefix(&scope, &query, |_| true), Some((4, 7)));
        assert_eq!(pool.entries.iter().map(|p| p.last_used).collect::<Vec<_>>(), stamps, "lookup is read-only");
        // Recency beats the handle tie-break, and lookup still leaves the stamps untouched.
        assert!(pool.touch(3));
        assert_eq!(pool.best_prefix(&scope, &query, |_| true), Some((4, 3)), "most recent last_used wins");
        let touched = pool.entries.iter().map(|p| p.last_used).collect::<Vec<_>>();
        assert_eq!(pool.best_prefix(&scope, &query, |_| true), Some((4, 3)));
        assert_eq!(pool.entries.iter().map(|p| p.last_used).collect::<Vec<_>>(), touched, "lookup is read-only");
        assert!(pool.touch(7));
        assert_eq!(pool.best_prefix(&scope, &query, |_| true), Some((4, 7)));
    }

    /// Miss-reason labels and the verbose miss line are a fixed bounded set with no request, token, owner or
    /// conversation data; an unprovable miss logs only the aggregate form.
    #[test]
    fn parked_miss_reasons_are_fixed_and_private() {
        use super::{ParkedMissReason, parked_miss_log_line};
        let labels: Vec<_> = ParkedMissReason::ALL.iter().map(|r| r.label()).collect();
        assert_eq!(labels, ["scope_mismatch", "divergence_position", "capacity", "disabled"]);
        for (i, r) in ParkedMissReason::ALL.into_iter().enumerate() {
            assert_eq!(r.index(), i);
            let line = parked_miss_log_line(Some(r));
            assert_eq!(line, format!("parked cache miss: {}", r.label()));
            for forbidden in ["owner", "conversation", "token", "prompt", "=", "42", "101"] {
                assert!(!line.contains(forbidden), "{line:?} must stay fixed and private");
            }
        }
        assert_eq!(parked_miss_log_line(None), "parked cache miss: aggregate");
    }

    /// A parked state's shape is its buffers, not how many tokens it holds: a KV copy holds one row per token of its
    /// own state, so the same layout parked at two lengths is one shape. A draft head set aside drops KV buffers, and
    /// a different row width or slot buffer length is another shape.
    #[test]
    fn parked_shape_is_the_buffers_not_the_token_count() {
        // `kv` is each copy's length in bytes, as `snapshot_saved` writes it (`one row per token`).
        let parked = |ids: usize, slot: &[usize], kv: &[usize]| super::Parked::new(vec![0; ids], super::Scope::default(),
            vec![super::PartCopy { ple_prev: [0, 0], rows: ids, slot: slot.iter().map(|&n| vec![0u8; n]).collect(),
                kv: kv.iter().map(|&n| vec![0u8; n]).collect() }], false);
        let base = parked(10, &[4], &[80]);
        assert!(base.same_shape(&parked(20, &[4], &[160])), "the same row width at twice the tokens is one shape");
        assert!(!base.same_shape(&parked(10, &[4], &[80, 80])), "a KV buffer the head set aside changes the shape");
        assert!(!base.same_shape(&parked(10, &[4], &[160])), "a wider KV row is another shape");
        assert!(!base.same_shape(&parked(10, &[8], &[80])), "a longer slot buffer is another shape");
        assert!(!base.same_shape(&parked(20, &[4], &[85])), "a copy that is not a whole row has no width");
        assert!(!base.same_shape(&parked(0, &[4], &[])), "a state with no tokens is not a shape");
        assert!(!base.same_shape(&parked(0, &[], &[])), "neither is one compared with an empty other");
        // The widths are compared by dividing, so no product of two lengths can wrap into a false equality. Both
        // lengths are real allocations, so a wrap would need an allocation no machine has; the division is what keeps
        // that from being the reason the check holds.
    }

    #[test]
    fn cache_shrink_restores_on_setup_and_encoder_errors() {
        for setup_fails in [true, false] {
            let mut restored = false;
            let ready = if setup_fails { Err(anyhow::anyhow!("setup")) } else { Ok(()) };
            let result = super::after_cache_shrink::<()>(ready, || {
                assert!(!setup_fails);
                anyhow::bail!("encoder")
            }, || {
                restored = true;
                anyhow::bail!("restore")
            });
            assert!(restored);
            assert_eq!(result.unwrap_err().to_string(), if setup_fails { "setup" } else { "encoder" });
        }
    }

    /// Regression (Qwen3.8-27B, `--parallel 2`, `--kv q8`): a greedy decode past a slot's growing KV wrote the row at
    /// `pos` before reserving it. `verify_greedy` — the forward `step_greedy` runs — was the one forward of the model
    /// that did not call `kv_need`, so at `pos == cap` the KV store landed past the end of the buffer (the Vulkan
    /// "device is gone" of a lost device, one row past a full cache).
    #[test]
    fn greedy_step_grows_the_kv_cache() {
        let dir = std::env::temp_dir().join(format!("strata_kv_grow_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        crate::testutil::make_qwen3(&path, 0);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        if let Ok(bk) = crate::backend::open(None, 0) {
            // Two slots and a context past KV_START: each slot's KV starts small and grows on demand, as under
            // `--parallel` (`load_slots` is what serve uses then).
            let ctx = KV_START + 8;
            let mut gm = GpuModel::load_slots(&m, bk, ctx, 0, 0, 2).unwrap();
            let cap0 = *gm.kv_cap.first().expect("a slot's KV that grows on demand");
            assert!(cap0 <= ctx, "{} rows for a {ctx}-token slot", cap0);
            // Decode up to the last row the slot holds: the cache is exactly full, nothing grew yet.
            let mut t = 1u32;
            while gm.pos < cap0 { t = gm.step_greedy(t).unwrap(); }
            assert_eq!(gm.kv_cap[0], cap0, "growth before pos {cap0}");
            // The step that writes row `cap0`: without the reservation it stored past the buffer instead.
            t = gm.step_greedy(t).unwrap();
            assert_eq!(gm.pos, cap0 + 1);
            assert!(gm.kv_cap[0] > cap0, "step_greedy at pos {cap0} left the KV at {} rows", gm.kv_cap[0]);
            // Rows past the old end are filled in a grown cache, and the decode goes on over them.
            gm.step_greedy(t).unwrap();
            assert_eq!(gm.pos, cap0 + 2);
        } else {
            eprintln!("SKIP: no GPU backend");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The routed experts in host memory the GPU copies from (`--arena` on Vulkan) give every logit the bits of the
    /// mapped file: a model with a third of its experts in VRAM, with none, two and all of its nine expert tensors moved
    /// (host memory that runs out part way), and `--arena` as the engine loads it.
    #[test]
    fn arena_keeps_every_bit() {
        let open = || crate::vulkan::Vk::new(0).map(|g| Box::new(g) as Box<dyn crate::backend::Backend>);
        if !open().is_ok_and(|b| matches!(b.alloc_host_mapped(1 << 20), Ok(Some(_)))) { eprintln!("SKIP: no host memory a Vulkan device copies from in place"); return; }
        let dir = std::env::temp_dir().join(format!("strata_moe_arena_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        crate::testutil::make_qwen3moe_sized(&path, 3, 32);
        let prompt: Vec<u32> = (0..600u32).map(|i| (i * i + 3 * i) % 8).collect();
        // `slots`: a third of the experts in VRAM, else none.
        let run = |gm: &mut GpuModel, slots: bool| -> Vec<u32> {
            if slots {
                let ca = gm.cache.as_mut().unwrap();
                let third = ca.slot_bytes_total() / 3;
                assert!(ca.resize(gm.m, &*gm.gpu, third).unwrap() && ca.resident_count() > 0 && !ca.fully_resident());
            }
            let swaps = gm.cache.as_ref().unwrap().swaps;
            let mut out = gm.prefill(&prompt).unwrap();
            for t in 0..64 { out.extend(gm.step(t * t % 8).unwrap()); }
            eprintln!("arena_keeps_every_bit: {} decode swaps", gm.cache.as_ref().unwrap().swaps - swaps);
            assert!(out.iter().all(|v| v.is_finite()));
            out.iter().map(|v| v.to_bits()).collect()
        };
        let g = Gguf::open(&path).unwrap();
        let one = g.bytes(&g.tensors["blk.0.ffn_up_exps.weight"]).len();
        let mut want = vec![];
        for (cap, moved) in [(None, 0), (Some(one - 1), 0), (Some(one * 5 / 2), 2), (Some(usize::MAX), 9)] {
            let m = Model::load(&g).unwrap();
            let bk = open().unwrap();
            if let Some(cap) = cap { assert_eq!(m.w.home_experts(&*bk, 0..3, cap), (moved * one, 9 * one)); }
            let mut gm = GpuModel::load(&m, bk, 1024, 256, 0, 0).unwrap();
            let got = run(&mut gm, true);
            if cap.is_none() { want = got; } else { assert!(got == want, "{moved} tensors moved: the logits differ"); }
        }
        let ga = Gguf::open_with_moe_options(&path, crate::gguf::MoeOptions { arena: true, ..Default::default() }).unwrap();
        let mut logits = vec![];
        for g in [&g, &ga] {
            let m = Model::load(g).unwrap();
            let mut gm = GpuModel::load(&m, open().unwrap(), 1024, 256, usize::MAX / 2, 0).unwrap();
            let up = m.w.layer(1, "ffn_up_exps.weight").unwrap().data;
            let file = g.bytes(&g.tensors["blk.1.ffn_up_exps.weight"]);
            if cfg!(target_os = "linux") { assert_eq!(up.as_ptr() != file.as_ptr(), g.moe.arena, "--arena moves the experts, nothing else does"); }
            assert!(up == file);
            logits.push(run(&mut gm, false));
        }
        assert!(logits[0] == logits[1], "--arena: the logits differ from the mapped file's");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// `step_greedy` past `ctx` reports the "context full" error `step` does, rather than forwarding past the end of
    /// a KV that has no room left to grow into.
    #[test]
    fn greedy_step_bails_at_the_context_limit() {
        let dir = std::env::temp_dir().join(format!("strata_kv_ctx_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        crate::testutil::make_qwen3(&path, 0);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        if let Ok(bk) = crate::backend::open(None, 0) {
            // One slot: no growth, so the KV holds exactly `ctx` rows.
            let ctx = 32;
            let mut gm = GpuModel::load(&m, bk, ctx, 0, 0, 0).unwrap();
            for _ in 0..ctx { gm.step(1).unwrap(); }
            assert_eq!(gm.pos, ctx);
            let err = gm.step_greedy(1).unwrap_err().to_string();
            assert!(err.starts_with("context full"), "{err}");
        } else {
            eprintln!("SKIP: no GPU backend");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Layer counts given as shares come back as the same counts: a calibrated split loads as it was measured.
    #[test]
    fn split_ends_keep_layer_counts() {
        assert_eq!(split_ends(&[12.0, 28.0], 40), [0, 12, 40]);
        assert_eq!(split_ends(&[7.0, 13.0, 21.0], 41), [0, 7, 20, 41]);
        assert_eq!(split_ends(&[30.0, 70.0], 48), [0, 14, 48]);
    }

    /// A split part pays for its own layers; only the last part pays for the output head. Counting the whole model
    /// on every part made a two-slot split believe it had room for one slot.
    #[test]
    fn a_split_part_counts_its_layers_and_the_last_the_head() {
        let dir = std::env::temp_dir().join(format!("strata_part_weights_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        crate::testutil::make_qwen3(&path, 0);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        let layers = super::part_weight_bytes(&m, 0..m.cfg.n_layer, false, true, super::TMAX);
        let head = super::part_weight_bytes(&m, 0..0, true, true, super::TMAX);
        let full = super::part_weight_bytes(&m, 0..m.cfg.n_layer, true, true, super::TMAX);
        assert!(layers > 0 && head > 0);
        let mut free = [100., 200., (300 + head) as f64];
        super::rpc::dense_shares(&m, &mut free).unwrap();
        assert_eq!(free, [100., 200., 300.]);
        assert!(super::rpc::dense_shares(&m, &mut [head as f64]).is_err());
        assert_eq!(full, layers + head);
        assert_eq!(super::part_weight_bytes(&m, 0..0, false, true, super::TMAX), 0);
        // A range split in two adds up to the whole: no layer counted twice, none missed.
        let half = m.cfg.n_layer / 2;
        assert_eq!(
            super::part_weight_bytes(&m, 0..half, false, true, super::TMAX)
                + super::part_weight_bytes(&m, half..m.cfg.n_layer, true, true, super::TMAX),
            full
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn part_weight_bytes_includes_runtime_output_lora_factors_and_scratch() {
        let dir = std::env::temp_dir().join(format!("strata_out_lora_budget_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        crate::testutil::make_qwen3(&path, 0);
        let g = Gguf::open(&path).unwrap();
        let mut m = Model::load(&g).unwrap();
        let out_t = m.w.get("output.weight").unwrap();
        let (rows, cols) = (out_t.rows, out_t.cols);
        let max_rows = 32usize;
        let base_head = super::part_weight_bytes(&m, 0..0, true, true, max_rows);

        // Attach two runtime output LoRA adapters with distinct ranks (4 and 12).
        for rank in [4usize, 12] {
            let mut entries = std::collections::HashMap::new();
            entries.insert(
                "output.weight".to_string(),
                crate::model::LoraEntry {
                    rank,
                    in_dim: cols,
                    out_dim: rows,
                    n_expert: 1,
                    a: vec![vec![0.0f32; rank * cols]],
                    b: vec![vec![0.0f32; rows * rank]],
                },
            );
            m.loras.push(crate::model::Lora { scale: 1.0, alpha: rank as f32, entries });
        }
        let expected_factors = ((4 * cols + rows * 4) + (12 * cols + rows * 12)) * 4;
        let expected_scratch = max_rows * 4 + max_rows * 12 * 4;
        let with_runtime_lora = super::part_weight_bytes(&m, 0..0, true, true, max_rows);
        assert_eq!(with_runtime_lora, base_head + expected_factors + expected_scratch);
        // Non-last part does not pay for output LoRA.
        assert_eq!(super::part_weight_bytes(&m, 0..0, false, true, max_rows), 0);
        // Without `has_lora_rows`, output.weight is baked to full F32 instead of runtime factors.
        let with_baked_lora = super::part_weight_bytes(&m, 0..0, true, false, max_rows);
        let norm_bytes = m.w.get("output_norm.weight").unwrap().data.len();
        assert_eq!(with_baked_lora, norm_bytes + rows * cols * 4);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn finish_cache_update_clears_graphs_on_change_and_on_error() {
        use crate::backend::{Backend, Buf, GpuTensor};
        use crate::quant::GgmlType;
        struct CountClear(std::sync::atomic::AtomicUsize);
        impl Backend for CountClear {
            fn name(&self) -> &'static str { "count-clear" }
            fn device(&self) -> String { "count-clear".into() }
            fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> { Ok(Buf::new(0x1000, bytes.max(1), ())) }
            fn htod(&self, _: &[u8], _: &Buf, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn dtoh(&self, _: &Buf, _: usize, _: &mut [u8]) -> anyhow::Result<()> { Ok(()) }
            fn dtod(&self, _: &Buf, _: usize, _: &Buf, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn memset(&self, _: &Buf) -> anyhow::Result<()> { Ok(()) }
            fn mem_info(&self) -> anyhow::Result<(usize, usize)> { Ok((1 << 30, 2 << 30)) }
            fn sync(&self) -> anyhow::Result<()> { Ok(()) }
            fn graph_clear(&self) -> anyhow::Result<()> {
                self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            fn host_mailbox(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)> {
                let v = vec![0u32; words.max(1)].into_boxed_slice();
                Ok((Buf::new(0x2000, words.max(1) * 4, ()), Box::into_raw(v).cast::<u32>()))
            }
            fn kv_words(&self, n: usize, hd: usize) -> usize { n * hd }
            fn kv_rows(&self) -> bool { true }
            fn int8_gemm(&self, _: GgmlType) -> bool { false }
            fn graph(&self, _: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
            fn gemm(&self, _: GgmlType, _: usize, _: usize, _: u64, _: usize, _: u64, _: usize, _: usize, _: u64, _: u64, _: usize, _: i32) -> anyhow::Result<()> { Ok(()) }
            fn gemm_dense(&self, _: &GpuTensor, _: usize, _: u64, _: usize, _: u64, _: usize, _: i32) -> anyhow::Result<()> { Ok(()) }
            fn gemv(&self, _: &GpuTensor, _: u64, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn gemvn(&self, _: &GpuTensor, _: u64, _: usize, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn gemvq(&self, _: &GpuTensor, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn moe_gemv(&self, _: GgmlType, _: usize, _: usize, _: u64, _: usize, _: u64, _: usize, _: u64, _: usize, _: usize, _: u64, _: Option<(i64, i64)>, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn dequant(&self, _: &GpuTensor, _: usize, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn quant_xq(&self, _: u64, _: usize, _: usize, _: usize, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn rms_norm(&self, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32) -> anyhow::Result<()> { Ok(()) }
            fn rms_norm_q(&self, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32, _: u64, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn argmax_rows(&self, _: u64, _: usize, _: usize, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn l2_norm(&self, _: u64, _: usize, _: usize, _: usize, _: usize, _: f32) -> anyhow::Result<()> { Ok(()) }
            fn rope_pairs(&self, _: u64, _: usize, _: usize, _: usize, _: usize, _: u64, _: f32, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn rms_norm_rope_kv(&self, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize, _: f32, _: usize, _: usize, _: u64, _: f32, _: u64, _: u64, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn add(&self, _: u64, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn swiglu(&self, _: u64, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn ssm_gates(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn conv_silu(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32) -> anyhow::Result<()> { Ok(()) }
            fn deltanet(&self, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: bool, _: usize, _: usize, _: f32, _: usize, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn conv_seq(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn dflash2_conv(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn attn_prefill_m(&self, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: usize, _: f32, _: u64, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn moe_combine_seq(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn norm_gate(&self, _: u64, _: u64, _: u64, _: usize, _: usize, _: f32) -> anyhow::Result<()> { Ok(()) }
            fn kv_store(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn attn_decode_gq(&self, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32, _: i32, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn router_topk(&self, _: u64, _: usize, _: usize, _: f32, _: u64, _: u64, _: usize, _: bool) -> anyhow::Result<()> { Ok(()) }
            fn moe_route(&self, _: u64, _: usize, _: usize, _: f32, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: u64, _: usize, _: u64, _: bool, _: u64, _: i32) -> anyhow::Result<()> { Ok(()) }
            fn moe_combine(&self, _: u64, _: u64, _: u64, _: usize, _: u64, _: u64, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
        }
        let gpu = CountClear(std::sync::atomic::AtomicUsize::new(0));
        assert!(!super::finish_cache_update(&gpu, Ok(false)).unwrap());
        assert_eq!(gpu.0.load(std::sync::atomic::Ordering::Relaxed), 0);
        assert!(super::finish_cache_update(&gpu, Ok(true)).unwrap());
        assert_eq!(gpu.0.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert!(super::finish_cache_update(&gpu, Err(anyhow::anyhow!("swap failed"))).is_err());
        assert_eq!(gpu.0.load(std::sync::atomic::Ordering::Relaxed), 2, "failed cache update must clear captured graphs");
    }

    #[test]
    fn resize_error_clears_graphs_poisoned_refuses_moe_forward_and_drop_unpins() {
        use crate::backend::{Backend, Buf, GpuTensor};
        use crate::quant::GgmlType;
        use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
        use std::sync::{Arc, Mutex};

        struct StubState {
            next: AtomicU64,
            mem: Mutex<std::collections::HashMap<u64, Vec<u8>>>,
            fail_alloc: AtomicBool,
            free_bytes: AtomicUsize,
            graph_clears: AtomicUsize,
            pinned: Mutex<Vec<(usize, usize)>>,
            unpinned: Mutex<Vec<(usize, usize)>>,
        }
        struct ResizeStub(Arc<StubState>);
        impl Backend for ResizeStub {
            fn name(&self) -> &'static str { "resize-stub" }
            fn device(&self) -> String { "resize-stub".into() }
            fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> {
                if self.0.fail_alloc.load(Relaxed) {
                    anyhow::bail!("injected alloc OOM");
                }
                let len = bytes.max(1);
                let addr = self.0.next.fetch_add(((len as u64).next_multiple_of(4096)).max(4096), Relaxed);
                self.0.mem.lock().unwrap().insert(addr, vec![0u8; len]);
                Ok(Buf::new(addr, len, ()))
            }
            fn htod(&self, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> {
                let mut guard = self.0.mem.lock().unwrap();
                guard.get_mut(&dst.addr()).unwrap()[off..off + src.len()].copy_from_slice(src);
                Ok(())
            }
            fn dtoh(&self, src: &Buf, off: usize, dst: &mut [u8]) -> anyhow::Result<()> {
                let guard = self.0.mem.lock().unwrap();
                dst.copy_from_slice(&guard.get(&src.addr()).unwrap()[off..off + dst.len()]);
                Ok(())
            }
            fn dtod(&self, a: &Buf, ao: usize, c: &Buf, co: usize, n: usize) -> anyhow::Result<()> {
                let mut guard = self.0.mem.lock().unwrap();
                let tmp = guard.get(&a.addr()).unwrap()[ao..ao + n].to_vec();
                guard.get_mut(&c.addr()).unwrap()[co..co + n].copy_from_slice(&tmp);
                Ok(())
            }
            fn memset(&self, dst: &Buf) -> anyhow::Result<()> {
                if let Some(buf) = self.0.mem.lock().unwrap().get_mut(&dst.addr()) { buf.fill(0); }
                Ok(())
            }
            fn mem_info(&self) -> anyhow::Result<(usize, usize)> {
                Ok((self.0.free_bytes.load(Relaxed), 2 << 30))
            }
            fn sync(&self) -> anyhow::Result<()> { Ok(()) }
            fn graph_clear(&self) -> anyhow::Result<()> {
                self.0.graph_clears.fetch_add(1, Relaxed);
                Ok(())
            }
            fn pin_host(&self, data: &[u8]) -> anyhow::Result<bool> {
                self.0.pinned.lock().unwrap().push((data.as_ptr() as usize, data.len()));
                Ok(true)
            }
            fn unpin_host(&self, data: &[u8]) {
                self.0.unpinned.lock().unwrap().push((data.as_ptr() as usize, data.len()));
            }
            fn host_mailbox(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)> {
                let len = words.max(1);
                let mut v = vec![0u32; len].into_boxed_slice();
                let ptr = v.as_mut_ptr();
                Ok((Buf::new(0x2000, len * 4, v), ptr))
            }
            fn kv_words(&self, n: usize, hd: usize) -> usize { n * hd }
            fn kv_rows(&self) -> bool { true }
            fn int8_gemm(&self, _: GgmlType) -> bool { false }
            fn graph(&self, _: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
            fn gemm(&self, _: GgmlType, _: usize, _: usize, _: u64, _: usize, _: u64, _: usize, _: usize, _: u64, _: u64, _: usize, _: i32) -> anyhow::Result<()> { Ok(()) }
            fn gemm_dense(&self, _: &GpuTensor, _: usize, _: u64, _: usize, _: u64, _: usize, _: i32) -> anyhow::Result<()> { Ok(()) }
            fn gemv(&self, _: &GpuTensor, _: u64, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn gemvn(&self, _: &GpuTensor, _: u64, _: usize, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn gemvq(&self, _: &GpuTensor, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn moe_gemv(&self, _: GgmlType, _: usize, _: usize, _: u64, _: usize, _: u64, _: usize, _: u64, _: usize, _: usize, _: u64, _: Option<(i64, i64)>, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn dequant(&self, _: &GpuTensor, _: usize, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn quant_xq(&self, _: u64, _: usize, _: usize, _: usize, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn rms_norm(&self, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32) -> anyhow::Result<()> { Ok(()) }
            fn rms_norm_q(&self, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32, _: u64, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn argmax_rows(&self, _: u64, _: usize, _: usize, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn l2_norm(&self, _: u64, _: usize, _: usize, _: usize, _: usize, _: f32) -> anyhow::Result<()> { Ok(()) }
            fn rope_pairs(&self, _: u64, _: usize, _: usize, _: usize, _: usize, _: u64, _: f32, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn rms_norm_rope_kv(&self, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize, _: f32, _: usize, _: usize, _: u64, _: f32, _: u64, _: u64, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn add(&self, _: u64, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn swiglu(&self, _: u64, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn ssm_gates(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn conv_silu(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32) -> anyhow::Result<()> { Ok(()) }
            fn deltanet(&self, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: bool, _: usize, _: usize, _: f32, _: usize, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn conv_seq(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn dflash2_conv(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn attn_prefill_m(&self, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: usize, _: f32, _: u64, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn moe_combine_seq(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn norm_gate(&self, _: u64, _: u64, _: u64, _: usize, _: usize, _: f32) -> anyhow::Result<()> { Ok(()) }
            fn kv_store(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn attn_decode_gq(&self, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32, _: i32, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn router_topk(&self, _: u64, _: usize, _: usize, _: f32, _: u64, _: u64, _: usize, _: bool) -> anyhow::Result<()> { Ok(()) }
            fn moe_route(&self, _: u64, _: usize, _: usize, _: f32, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: u64, _: usize, _: u64, _: bool, _: u64, _: i32) -> anyhow::Result<()> { Ok(()) }
            fn moe_combine(&self, _: u64, _: u64, _: u64, _: usize, _: u64, _: u64, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
        }

        let dir = std::env::temp_dir().join(format!("strata_resize_poison_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny_moe.gguf");
        crate::testutil::make_qwen3moe(&path);
        let g = Gguf::open(&path).unwrap();
        let mut m = Model::load(&g).unwrap();
        let norm = m.w.get("blk.0.attn_norm.weight").unwrap();
        m.w.built.insert("blk.0.attn_q_norm.weight".into(), norm);
        m.w.built.insert("blk.0.attn_k_norm.weight".into(), norm);

        let state = Arc::new(StubState {
            next: AtomicU64::new(0x1_0000),
            mem: Default::default(),
            fail_alloc: AtomicBool::new(false),
            free_bytes: AtomicUsize::new(1 << 30),
            graph_clears: AtomicUsize::new(0),
            pinned: Default::default(),
            unpinned: Default::default(),
        });
        let mut gm = GpuModel::load(&m, Box::new(ResizeStub(state.clone())), 32, 8, 0, 0).unwrap();
        assert!(!gm.cache.as_ref().unwrap().poisoned());

        // 1. `vram_reserve` resize error clears captured graphs and leaves cache poisoned.
        let c0 = state.graph_clears.load(Relaxed);
        state.fail_alloc.store(true, Relaxed);
        assert!(gm.vram_reserve(Some(2 << 30)).is_err());
        assert!(state.graph_clears.load(Relaxed) > c0, "failed vram_reserve resize must clear graphs");
        assert!(gm.cache.as_ref().unwrap().poisoned());

        // 2. Poisoned cache refuses both decode (`layer`) and prefill (`prefill_chunk_to`) MoE forward cleanly.
        state.fail_alloc.store(false, Relaxed);
        let layer_err = gm
            .layer(0, &gm.layers[0], &gm.x, 0, gm.step_buf.addr(), gm.worker.as_ref(), 1, 0, 0, false, false, None)
            .unwrap_err();
        assert!(
            layer_err.to_string().contains("expert cache is poisoned")
                || layer_err.to_string().contains("expert cache is quarantined"),
            "{layer_err:#}"
        );
        let prefill_err = gm.prefill_chunk_to(&[1, 2], None, None, None).unwrap_err();
        assert!(
            prefill_err.to_string().contains("expert cache is poisoned")
                || prefill_err.to_string().contains("expert cache is quarantined"),
            "{prefill_err:#}"
        );

        // 3. Reload a fresh cache (quarantined caches stay refused), then verify `pf_set` resize error clears graphs.
        assert!(gm.vram_reserve(Some(0)).is_err(), "quarantined cache must stay refused");
        let mut gm = GpuModel::load(&m, Box::new(ResizeStub(state.clone())), 32, 8, 0, 0).unwrap();
        assert!(!gm.cache.as_ref().unwrap().poisoned());
        let c1 = state.graph_clears.load(Relaxed);
        gm.vram_margin = 1 << 30;
        state.free_bytes.store(0, Relaxed);
        state.fail_alloc.store(true, Relaxed);
        assert!(gm.pf_set(4).is_err());
        assert!(state.graph_clears.load(Relaxed) > c1, "failed pf_set resize must clear graphs");
        assert!(gm.cache.as_ref().unwrap().poisoned());
        gm.vram_margin = 0;

        // 4. Reload a fresh cache, then verify `with_vram_room` shrink error clears graphs.
        state.fail_alloc.store(false, Relaxed);
        state.free_bytes.store(1 << 30, Relaxed);
        let mut gm = GpuModel::load(&m, Box::new(ResizeStub(state.clone())), 32, 8, 0, 0).unwrap();
        let c2 = state.graph_clears.load(Relaxed);
        state.free_bytes.store(16 << 20, Relaxed);
        state.fail_alloc.store(true, Relaxed);
        assert!(gm.with_vram_room(64 << 20, || Ok(())).is_err());
        assert!(state.graph_clears.load(Relaxed) > c2, "failed with_vram_room shrink must clear graphs");
        assert!(gm.cache.as_ref().unwrap().poisoned());

        // 5. Reload a fresh cache, then verify `with_vram_room` restore error clears graphs.
        state.fail_alloc.store(false, Relaxed);
        state.free_bytes.store(1 << 30, Relaxed);
        let mut gm = GpuModel::load(&m, Box::new(ResizeStub(state.clone())), 32, 8, 0, 0).unwrap();
        let c3 = state.graph_clears.load(Relaxed);
        state.free_bytes.store(16 << 20, Relaxed);
        let st_for_cb = state.clone();
        let restore_err = gm
            .with_vram_room(64 << 20, move || {
                st_for_cb.fail_alloc.store(true, Relaxed);
                st_for_cb.free_bytes.store(1 << 30, Relaxed);
                Ok(())
            })
            .unwrap_err();
        assert!(restore_err.to_string().contains("restoring expert cache failed"), "{restore_err:#}");
        assert!(
            state.graph_clears.load(Relaxed) >= c3 + 2,
            "with_vram_room must clear graphs on shrink and on failed restore"
        );
        assert!(gm.cache.as_ref().unwrap().poisoned());

        // 6. `GpuModel::drop` unpins every registered slice in `pinned_host`.
        let w = m.w.layer(0, "ffn_gate_exps.weight").unwrap();
        assert!(gm.gpu.pin_host(w.data).unwrap());
        gm.pinned_host.push(w.data);
        drop(gm);
        let mut pinned = state.pinned.lock().unwrap().clone();
        let mut unpinned = state.unpinned.lock().unwrap().clone();
        pinned.sort_unstable();
        unpinned.sort_unstable();
        assert!(!pinned.is_empty());
        assert_eq!(pinned, unpinned, "GpuModel::drop must unpin every pinned host slice");

        // 7. `LoadPinGuard::drop` unpins slices on early load error.
        let guard_stub = ResizeStub(state.clone());
        let before_unpin = state.unpinned.lock().unwrap().len();
        {
            assert!(guard_stub.pin_host(w.data).unwrap());
            let _guard = super::LoadPinGuard {
                gpu: &guard_stub,
                cache: None,
                pinned_host: vec![w.data],
            };
        }
        assert_eq!(
            state.unpinned.lock().unwrap().len(),
            before_unpin + 1,
            "LoadPinGuard::drop must unpin on early return"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn dflash_raw_f32_operands_reject_quantized_and_upload_bf16_as_f32() {
        use crate::backend::{Backend, Buf, GpuTensor};
        use crate::quant::GgmlType;
        struct RecordUpload {
            next: std::sync::atomic::AtomicU64,
            mem: std::sync::Mutex<std::collections::HashMap<u64, Vec<u8>>>,
        }
        impl Backend for RecordUpload {
            fn name(&self) -> &'static str { "metal" }
            fn device(&self) -> String { "record".into() }
            fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> {
                let len = bytes.max(1);
                let addr = self.next.fetch_add((len as u64).next_multiple_of(256).max(256), std::sync::atomic::Ordering::Relaxed);
                self.mem.lock().unwrap().insert(addr, vec![0u8; len]);
                Ok(Buf::new(addr, len, ()))
            }
            fn htod(&self, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> {
                let mut guard = self.mem.lock().unwrap();
                guard.get_mut(&dst.addr()).unwrap()[off..off + src.len()].copy_from_slice(src);
                Ok(())
            }
            fn dtoh(&self, src: &Buf, off: usize, dst: &mut [u8]) -> anyhow::Result<()> {
                let guard = self.mem.lock().unwrap();
                dst.copy_from_slice(&guard.get(&src.addr()).unwrap()[off..off + dst.len()]);
                Ok(())
            }
            fn dtod(&self, _: &Buf, _: usize, _: &Buf, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn memset(&self, _: &Buf) -> anyhow::Result<()> { Ok(()) }
            fn mem_info(&self) -> anyhow::Result<(usize, usize)> { Ok((1 << 30, 2 << 30)) }
            fn sync(&self) -> anyhow::Result<()> { Ok(()) }
            fn host_mailbox(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)> {
                let v = vec![0u32; words.max(1)].into_boxed_slice();
                Ok((Buf::new(0x2000, words.max(1) * 4, ()), Box::into_raw(v).cast::<u32>()))
            }
            fn kv_words(&self, n: usize, hd: usize) -> usize { n * hd }
            fn kv_rows(&self) -> bool { true }
            fn int8_gemm(&self, _: GgmlType) -> bool { false }
            fn graph(&self, _: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
            fn gemm(&self, _: GgmlType, _: usize, _: usize, _: u64, _: usize, _: u64, _: usize, _: usize, _: u64, _: u64, _: usize, _: i32) -> anyhow::Result<()> { Ok(()) }
            fn gemm_dense(&self, _: &GpuTensor, _: usize, _: u64, _: usize, _: u64, _: usize, _: i32) -> anyhow::Result<()> { Ok(()) }
            fn gemv(&self, _: &GpuTensor, _: u64, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn gemvn(&self, _: &GpuTensor, _: u64, _: usize, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn gemvq(&self, _: &GpuTensor, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn moe_gemv(&self, _: GgmlType, _: usize, _: usize, _: u64, _: usize, _: u64, _: usize, _: u64, _: usize, _: usize, _: u64, _: Option<(i64, i64)>, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn dequant(&self, _: &GpuTensor, _: usize, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn quant_xq(&self, _: u64, _: usize, _: usize, _: usize, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn rms_norm(&self, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32) -> anyhow::Result<()> { Ok(()) }
            fn rms_norm_q(&self, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32, _: u64, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn argmax_rows(&self, _: u64, _: usize, _: usize, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn l2_norm(&self, _: u64, _: usize, _: usize, _: usize, _: usize, _: f32) -> anyhow::Result<()> { Ok(()) }
            fn rope_pairs(&self, _: u64, _: usize, _: usize, _: usize, _: usize, _: u64, _: f32, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn rms_norm_rope_kv(&self, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize, _: f32, _: usize, _: usize, _: u64, _: f32, _: u64, _: u64, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn add(&self, _: u64, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn swiglu(&self, _: u64, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn ssm_gates(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn conv_silu(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32) -> anyhow::Result<()> { Ok(()) }
            fn deltanet(&self, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: bool, _: usize, _: usize, _: f32, _: usize, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn conv_seq(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn dflash2_conv(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn attn_prefill_m(&self, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: usize, _: f32, _: u64, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn moe_combine_seq(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn norm_gate(&self, _: u64, _: u64, _: u64, _: usize, _: usize, _: f32) -> anyhow::Result<()> { Ok(()) }
            fn kv_store(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn attn_decode_gq(&self, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32, _: i32, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn router_topk(&self, _: u64, _: usize, _: usize, _: f32, _: u64, _: u64, _: usize, _: bool) -> anyhow::Result<()> { Ok(()) }
            fn moe_route(&self, _: u64, _: usize, _: usize, _: f32, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: u64, _: usize, _: u64, _: bool, _: u64, _: i32) -> anyhow::Result<()> { Ok(()) }
            fn moe_combine(&self, _: u64, _: u64, _: u64, _: usize, _: u64, _: u64, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
        }
        let gpu = RecordUpload { next: std::sync::atomic::AtomicU64::new(0x1000), mem: Default::default() };
        let arena = super::arena::WeightArena::new(&gpu);
        let vals = [1.5f32, -2.25, 0.5, 4.0];
        let bf16_bytes: Vec<u8> = vals.iter().flat_map(|&v| half::bf16::from_f32(v).to_le_bytes()).collect();
        let bf16_t = crate::weights::Tensor { ty: GgmlType::BF16, rows: 1, cols: 4, data: &bf16_bytes, scale: 1.0 };
        let gt = super::upload_f32_operand(&gpu, &arena, &bf16_t).unwrap();
        assert_eq!(gt.ty, GgmlType::F32, "BF16 raw operand must be uploaded as F32");
        let got: Vec<f32> = gpu.mem.lock().unwrap().get(&gt.ptr).unwrap()
            .chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        assert_eq!(got, vals);

        let f16_bytes: Vec<u8> = vals.iter().flat_map(|&v| half::f16::from_f32(v).to_le_bytes()).collect();
        let f16_t = crate::weights::Tensor { ty: GgmlType::F16, rows: 1, cols: 4, data: &f16_bytes, scale: 1.0 };
        let gt16 = super::upload_f32_operand(&gpu, &arena, &f16_t).unwrap();
        assert_eq!(gt16.ty, GgmlType::F32, "F16 raw operand must be uploaded as F32");
        let got16: Vec<f32> = gpu.mem.lock().unwrap().get(&gt16.ptr).unwrap()
            .chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        assert_eq!(got16, vals);

        // Verify dflash_check accepts BF16 norms/conv_base and rejects quantized (Q8_0) norms/conv_base.
        let dir = std::env::temp_dir().join(format!("strata_dflash_ty_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        crate::testutil::make_qwen3(&path, 0);
        let g = Gguf::open(&path).unwrap();
        let cfg = crate::config::ModelConfig::from_gguf(&g).unwrap();
        let (ne, hd, ff, k, grp) = (cfg.n_embd, cfg.head_dim, cfg.n_ff, 2usize, 4usize);
        let (q, kv) = (cfg.n_head * hd, cfg.n_head_kv * hd);
        let z_f32 = vec![0u8; 4 * ne.max(ff).max(q).max(2 * k * ne) * ne.max(ff).max(q)];
        let z_bf16 = vec![0u8; 2 * 2 * k * ne];
        let mut m = Model::load(&g).unwrap();
        let dc = crate::config::DFlashConfig {
            n_layer: 1,
            block_size: 4,
            mask_token_id: 0,
            n_embd: ne,
            n_ff: ff,
            n_head: m.cfg.n_head,
            n_head_kv: m.cfg.n_head_kv,
            head_dim: hd,
            n_rot: hd,
            rope_base: 10000.0,
            rope: crate::rope::RopeParams::plain(10000.0, hd),
            eps: 1e-6,
            target_layer_ids: vec![0],
            sliding_window: 0,
            layer_swa: vec![false],
            conv_kernel_size: k,
            conv_group_size: grp,
            selector_rank: 0,
            selector_top_k: 0,
            sample_from_anchor: false,
            input_embedding_scale: 1.0,
            output_multiplier: 1.0,
        };
        fn insert_tensor<'a>(w: &mut crate::weights::Weights<'a>, name: &str, ty: GgmlType, rows: usize, cols: usize, data: &'a [u8]) {
            let need = rows * ty.row_bytes(cols as u64);
            w.built.insert(name.into(), crate::weights::Tensor { ty, rows, cols, data: &data[..need], scale: 1.0 });
        }
        insert_tensor(&mut m.w, "dflash.fc.weight", GgmlType::F32, ne, ne, &z_f32);
        insert_tensor(&mut m.w, "dflash.hidden_norm.weight", GgmlType::BF16, 1, ne, &z_bf16);
        insert_tensor(&mut m.w, "dflash.norm.weight", GgmlType::BF16, 1, ne, &z_bf16);
        insert_tensor(&mut m.w, "dflash.blk.0.attn_norm.weight", GgmlType::BF16, 1, ne, &z_bf16);
        insert_tensor(&mut m.w, "dflash.blk.0.ffn_norm.weight", GgmlType::BF16, 1, ne, &z_bf16);
        insert_tensor(&mut m.w, "dflash.blk.0.attn_q_norm.weight", GgmlType::BF16, 1, hd, &z_bf16);
        insert_tensor(&mut m.w, "dflash.blk.0.attn_k_norm.weight", GgmlType::BF16, 1, hd, &z_bf16);
        insert_tensor(&mut m.w, "dflash.blk.0.attn_q.weight", GgmlType::F32, q, ne, &z_f32);
        insert_tensor(&mut m.w, "dflash.blk.0.attn_k.weight", GgmlType::F32, kv, ne, &z_f32);
        insert_tensor(&mut m.w, "dflash.blk.0.attn_v.weight", GgmlType::F32, kv, ne, &z_f32);
        insert_tensor(&mut m.w, "dflash.blk.0.attn_output.weight", GgmlType::F32, ne, q, &z_f32);
        insert_tensor(&mut m.w, "dflash.blk.0.ffn_gate.weight", GgmlType::F32, ff, ne, &z_f32);
        insert_tensor(&mut m.w, "dflash.blk.0.ffn_up.weight", GgmlType::F32, ff, ne, &z_f32);
        insert_tensor(&mut m.w, "dflash.blk.0.ffn_down.weight", GgmlType::F32, ne, ff, &z_f32);
        insert_tensor(&mut m.w, "dflash.blk.0.attn_conv_proj.weight", GgmlType::F32, 2 * k * (ne / grp), ne, &z_f32);
        insert_tensor(&mut m.w, "dflash.blk.0.mlp_conv_proj.weight", GgmlType::F32, 2 * k * (ne / grp), ne, &z_f32);
        insert_tensor(&mut m.w, "dflash.blk.0.attn_conv_base.weight", GgmlType::BF16, 2 * k, ne, &z_bf16);
        insert_tensor(&mut m.w, "dflash.blk.0.mlp_conv_base.weight", GgmlType::BF16, 2 * k, ne, &z_bf16);
        super::dflash_check(&m, &dc, "metal").unwrap();

        // Quantized norm or conv_base must be rejected even though Q8_0 is a supported GPU matrix type.
        for bad_name in ["dflash.hidden_norm.weight", "dflash.blk.0.attn_norm.weight", "dflash.blk.0.attn_conv_base.weight"] {
            let orig = m.w.built[bad_name];
            m.w.built.insert(bad_name.into(), crate::weights::Tensor { ty: GgmlType::Q8_0, ..orig });
            let err = super::dflash_check(&m, &dc, "metal").unwrap_err().to_string();
            assert!(err.contains(bad_name) && err.contains("Q8_0"), "{err}");
            m.w.built.insert(bad_name.into(), orig);
        }
        drop(m);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn apply_lora_gpu_down_updates_target_residual_buffer_and_offset() {
        use crate::backend::{Backend, Buf, GpuTensor};
        use crate::quant::GgmlType;
        struct MemBackend {
            next: std::sync::atomic::AtomicU64,
            mem: std::sync::Mutex<std::collections::HashMap<u64, Vec<u8>>>,
        }
        impl Backend for MemBackend {
            fn name(&self) -> &'static str { "metal" }
            fn device(&self) -> String { "mem-stub".into() }
            fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> {
                let len = bytes.max(1);
                let addr = self.next.fetch_add((len as u64).next_multiple_of(4096).max(4096), std::sync::atomic::Ordering::Relaxed);
                self.mem.lock().unwrap().insert(addr, vec![0u8; len]);
                Ok(Buf::new(addr, len, ()))
            }
            fn htod(&self, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> {
                let mut guard = self.mem.lock().unwrap();
                guard.get_mut(&dst.addr()).unwrap()[off..off + src.len()].copy_from_slice(src);
                Ok(())
            }
            fn dtoh(&self, src: &Buf, off: usize, dst: &mut [u8]) -> anyhow::Result<()> {
                let guard = self.mem.lock().unwrap();
                dst.copy_from_slice(&guard.get(&src.addr()).unwrap()[off..off + dst.len()]);
                Ok(())
            }
            fn dtod(&self, a: &Buf, ao: usize, c: &Buf, co: usize, n: usize) -> anyhow::Result<()> {
                let mut guard = self.mem.lock().unwrap();
                let tmp = guard.get(&a.addr()).unwrap()[ao..ao + n].to_vec();
                guard.get_mut(&c.addr()).unwrap()[co..co + n].copy_from_slice(&tmp);
                Ok(())
            }
            fn memset(&self, dst: &Buf) -> anyhow::Result<()> {
                if let Some(buf) = self.mem.lock().unwrap().get_mut(&dst.addr()) { buf.fill(0); }
                Ok(())
            }
            fn mem_info(&self) -> anyhow::Result<(usize, usize)> { Ok((1 << 30, 2 << 30)) }
            fn sync(&self) -> anyhow::Result<()> { Ok(()) }
            fn host_mailbox(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)> {
                let len = words.max(1);
                let mut v = vec![0u32; len].into_boxed_slice();
                let ptr = v.as_mut_ptr();
                Ok((Buf::new(0x2000, len * 4, v), ptr))
            }
            fn kv_words(&self, n: usize, hd: usize) -> usize { n * hd }
            fn kv_rows(&self) -> bool { true }
            fn int8_gemm(&self, _: GgmlType) -> bool { false }
            fn graph(&self, _: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
            fn gemm(&self, _: GgmlType, _: usize, _: usize, _: u64, _: usize, _: u64, _: usize, _: usize, _: u64, _: u64, _: usize, _: i32) -> anyhow::Result<()> { Ok(()) }
            fn gemm_dense(&self, _: &GpuTensor, _: usize, _: u64, _: usize, _: u64, _: usize, _: i32) -> anyhow::Result<()> { Ok(()) }
            fn gemv(&self, _: &GpuTensor, _: u64, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn gemvn(&self, _: &GpuTensor, _: u64, _: usize, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn gemvq(&self, _: &GpuTensor, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn moe_gemv(&self, _: GgmlType, _: usize, _: usize, _: u64, _: usize, _: u64, _: usize, _: u64, _: usize, _: usize, _: u64, _: Option<(i64, i64)>, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn dequant(&self, _: &GpuTensor, _: usize, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn quant_xq(&self, _: u64, _: usize, _: usize, _: usize, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn rms_norm(&self, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32) -> anyhow::Result<()> { Ok(()) }
            fn rms_norm_q(&self, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32, _: u64, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn argmax_rows(&self, _: u64, _: usize, _: usize, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn l2_norm(&self, _: u64, _: usize, _: usize, _: usize, _: usize, _: f32) -> anyhow::Result<()> { Ok(()) }
            fn rope_pairs(&self, _: u64, _: usize, _: usize, _: usize, _: usize, _: u64, _: f32, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn rms_norm_rope_kv(&self, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize, _: f32, _: usize, _: usize, _: u64, _: f32, _: u64, _: u64, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn add(&self, _: u64, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn swiglu(&self, _: u64, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn ssm_gates(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn conv_silu(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32) -> anyhow::Result<()> { Ok(()) }
            fn deltanet(&self, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: bool, _: usize, _: usize, _: f32, _: usize, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn conv_seq(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn dflash2_conv(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn attn_prefill_m(&self, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: usize, _: f32, _: u64, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn moe_combine_seq(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn norm_gate(&self, _: u64, _: u64, _: u64, _: usize, _: usize, _: f32) -> anyhow::Result<()> { Ok(()) }
            fn kv_store(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn attn_decode_gq(&self, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32, _: i32, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn router_topk(&self, _: u64, _: usize, _: usize, _: f32, _: u64, _: u64, _: usize, _: bool) -> anyhow::Result<()> { Ok(()) }
            fn moe_route(&self, _: u64, _: usize, _: usize, _: f32, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: u64, _: usize, _: u64, _: bool, _: u64, _: i32) -> anyhow::Result<()> { Ok(()) }
            fn moe_combine(&self, _: u64, _: u64, _: u64, _: usize, _: u64, _: u64, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
        }
        let dir = std::env::temp_dir().join(format!("strata_mtp_lora_res_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny_moe.gguf");
        crate::testutil::make_qwen3moe(&path);
        let g = Gguf::open(&path).unwrap();
        let mut m = Model::load(&g).unwrap();
        let norm = m.w.get("blk.0.attn_norm.weight").unwrap();
        m.w.built.insert("blk.0.attn_q_norm.weight".into(), norm);
        m.w.built.insert("blk.0.attn_k_norm.weight".into(), norm);
        let (k, ff, ne) = (m.cfg.n_expert_used, m.cfg.n_ff_exp, m.cfg.n_embd);
        let mut entries = std::collections::HashMap::new();
        entries.insert(
            "blk.0.ffn_down_exps.weight".to_string(),
            crate::model::LoraEntry {
                rank: 1,
                in_dim: ff,
                out_dim: ne,
                n_expert: 1,
                a: vec![vec![1.0f32; ff]],
                b: vec![vec![2.0f32; ne]],
            },
        );
        m.loras.push(crate::model::Lora { scale: 1.0, alpha: 1.0, entries });
        let bk = Box::new(MemBackend { next: std::sync::atomic::AtomicU64::new(0x1_0000), mem: Default::default() });
        let gm = GpuModel::load(&m, bk, 16, 0, 0, 0).unwrap();
        assert!(gm.lora_host_deltas);

        gm.gpu.put(&vec![0i32; k], &gm.slots, 0).unwrap();
        gm.gpu.put(&vec![0i32; k], &gm.ids, 0).unwrap();
        gm.gpu.put(&vec![1.0f32; k], &gm.bufs["wts"], 0).unwrap();
        gm.gpu.put(&vec![1.0f32; k * ff], &gm.bufs["ge"], 0).unwrap();
        gm.gpu.put(&vec![99.0f32; super::TMAX * ne], &gm.x, 0).unwrap();

        // Simulate MTP's `h.x` buffer with 3 rows, updating only row 2 (`res_off = 2 * ne`).
        let mtp_x = gm.gpu.zeros::<f32>(3 * ne).unwrap();
        let mut init = vec![10.0f32; ne];
        init.extend(vec![20.0f32; ne]);
        init.extend(vec![30.0f32; ne]);
        gm.gpu.put(&init, &mtp_x, 0).unwrap();

        let expected_delta = (k * ff) as f32 * 2.0;
        gm.apply_lora_gpu_down(0, 1, k, ff, ne, &mtp_x, 2 * ne, true).unwrap();

        let main_x = gm.gpu.get::<f32>(&gm.x, 0, ne).unwrap();
        assert!(main_x.iter().all(|&v| v == 99.0), "target self.x must not be modified");
        let after = gm.gpu.get::<f32>(&mtp_x, 0, 3 * ne).unwrap();
        assert!(after[..ne].iter().all(|&v| v == 10.0), "row 0 unchanged");
        assert!(after[ne..2 * ne].iter().all(|&v| v == 20.0), "row 1 unchanged");
        assert!(after[2 * ne..].iter().all(|&v| (v - (30.0 + expected_delta)).abs() < 1e-4), "row 2 updated: {:?}", &after[2 * ne..]);

        // Re-invoking without clearing `lora_applied` (resume) must not double-apply.
        gm.apply_lora_gpu_down(0, 1, k, ff, ne, &mtp_x, 2 * ne, true).unwrap();
        let after_resume = gm.gpu.get::<f32>(&mtp_x, 2 * ne, ne).unwrap();
        assert!(after_resume.iter().all(|&v| (v - (30.0 + expected_delta)).abs() < 1e-4));

        // Clearing `lora_applied` (fresh forward) applies the delta again.
        gm.lora_applied.borrow_mut().clear();
        gm.apply_lora_gpu_down(0, 1, k, ff, ne, &mtp_x, 2 * ne, true).unwrap();
        let after_fresh = gm.gpu.get::<f32>(&mtp_x, 2 * ne, ne).unwrap();
        assert!(after_fresh.iter().all(|&v| (v - (30.0 + 2.0 * expected_delta)).abs() < 1e-4));

        drop(gm);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn split_shares_take_one_positive_number_per_device() {
        assert_eq!(split_shares("30, 70", 2).unwrap(), [30.0, 70.0]);
        assert_eq!(split_shares("1,2.5,1", 3).unwrap(), [1.0, 2.5, 1.0]);
        for bad in ["30", "30,70,10", "30,0", "30,-1", "30,x", "30,inf", ""] {
            assert!(split_shares(bad, 2).unwrap_err().to_string().starts_with("--split"), "{bad:?}");
        }
    }

    /// A prefill chunk belongs to its own slot after `between` ran another slot's decode. Writing it under the
    /// decoding slot's state wrote past that slot's KV capacity (Qwen3.8-27B, `--parallel 2`, two 3k prompts).
    #[test]
    fn a_prefill_chunk_stays_on_its_slot_after_between() {
        let dir = std::env::temp_dir().join(format!("strata_prefill_slot_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        crate::testutil::make_qwen3(&path, 0);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        if let Ok(bk) = crate::backend::open(None, 0) {
            let mut gm = GpuModel::load_slots(&m, bk, 256, 16, 0, 2).unwrap();
            if gm.slots() >= 2 {
                gm.short = 0;  // take the chunked prefill, not `step_all`
                // Without the scratch, or with a prompt of one chunk, `prefill_with` never calls `between` and the test
                // would pass without testing anything.
                let chunk = gm.pf.as_ref().expect("no batched prefill scratch: the prompt would go through `step_all`").chunk;
                // Slot 0 is decoding at position 1, as the other request is while a second prompt prefills.
                gm.step(1).unwrap();
                gm.use_slot(1);
                let tokens: Vec<u32> = (1..=20).map(|i| i % 7 + 1).collect();
                assert!(tokens.len() > chunk, "a {} token prompt is one chunk of {chunk}: `between` never runs", tokens.len());
                gm.prefill_with(&tokens, &mut |s| { s.use_slot(0); Ok(()) }).unwrap();
                assert_eq!((gm.cur, gm.pos), (1, tokens.len()), "the next chunk ran on slot {}", gm.cur);
                gm.use_slot(0);
                assert_eq!(gm.pos, 1, "the decoding slot's position moved");
            } else {
                eprintln!(
                    "SKIP: a_prefill_chunk_stays_on_its_slot_after_between requires 2 slots to exercise between; only {} fit in VRAM",
                    gm.slots()
                );
            }
        } else {
            eprintln!("SKIP: no GPU backend");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Issue #176: the six-slot batched-prefill regression skips with this exact line when fewer than six slots fit.
    fn batched_prefill_six_slot_skip(slots: usize) -> Option<String> {
        (slots < 6).then(|| {
            format!(
                "SKIP: batched_prefill_seeds_each_slot_ngram_after_interleaving_forwards requires 6 slots to exercise batched prefill; only {slots} fit in VRAM"
            )
        })
    }

    /// Issue #176: five fitted slots produce the skip line; six run the batched assertions.
    #[test]
    fn batched_prefill_six_slot_skip_boundary() {
        assert_eq!(
            batched_prefill_six_slot_skip(5).as_deref(),
            Some(
                "SKIP: batched_prefill_seeds_each_slot_ngram_after_interleaving_forwards requires 6 slots to exercise batched prefill; only 5 fit in VRAM"
            )
        );
        assert_eq!(batched_prefill_six_slot_skip(6), None);
    }

    /// Issue #55: a genuinely batched prefill (non-unified, more slots than `STEP_ROWS`) must seed every job's
    /// n-gram drafter from that job's own prompt, even after `between` ran other slots' forwards over the shared
    /// hidden-row slab. Five distinct repeating cycles give each slot a known, different `draft(1, 4)`.
    #[test]
    fn batched_prefill_seeds_each_slot_ngram_after_interleaving_forwards() {
        let dir = std::env::temp_dir().join(format!("strata_batch_ngram_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        crate::testutil::make_qwen3(&path, 0);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        let Ok(bk) = crate::backend::open(None, 0) else {
            eprintln!("SKIP: batched_prefill_seeds_each_slot_ngram_after_interleaving_forwards: no GPU backend");
            std::fs::remove_dir_all(&dir).ok();
            return;
        };
        // Six slots: jobs take 0..4, slot 5 is free for an interleaved forward in `between`. `k=0`, no MTP and no
        // unified KV keep the batched path; chunk 8 and ctx 64 hold five 16-token prompts (CLI: --parallel 6,
        // --chunk 8, --ctx 64, --mtp 0, --spec-type ngram-simple, without --kv-unified).
        let mut gm = GpuModel::load_slots(&m, bk, 64, 8, 0, 6).unwrap();
        if let Some(skip) = batched_prefill_six_slot_skip(gm.slots()) {
            eprintln!("{skip}");
            std::fs::remove_dir_all(&dir).ok();
            return;
        }
        assert_eq!(gm.slots(), 6, "six slots must fit to exercise the batched path");
        assert!(gm.batch_cap() >= 5, "no batched prefill: capacity {}", gm.batch_cap());
        assert!(!gm.mtp_active(), "the tiny fixture must not load an MTP head");
        assert!(!gm.kv_unified(), "unified KV serializes prefill admission");

        let cycles: [[u32; 4]; 5] = [[1, 2, 3, 4], [1, 3, 4, 5], [1, 4, 5, 6], [1, 5, 6, 7], [1, 6, 7, 2]];
        let prompts: Vec<Vec<u32>> = cycles.iter().map(|c| c.repeat(4)).collect();
        // For each 16-token prompt the last earlier `[cycle[3], 1]` match leaves three tail tokens; `draft(1, 4)`
        // must be exactly those, and they differ per prompt.
        let wanted: [[u32; 3]; 5] = [[2, 3, 4], [3, 4, 5], [4, 5, 6], [5, 6, 7], [6, 7, 2]];

        // Drafters start empty: without the batched `ngram.begin` below, every history stays empty and this fails.
        for sl in 0..5 {
            let cfg = NgramConfig {
                types: vec![SpecType::NgramSimple], draft_max: 4, size_n: 2, size_m: 4, ..Default::default()
            };
            gm.set_slot_ngram(sl, Some(NgramDrafter::new(cfg, None).unwrap()));
        }
        let jobs: Vec<(usize, u64, Option<&str>, &[u32], usize, usize)> = prompts.iter().enumerate()
            .map(|(i, p)| (i, 0, None, &p[..], 0, 0)).collect();
        let mut between_calls = 0;
        let out = gm.prefill_slots(&jobs, &mut |g| {
            between_calls += 1;
            // A real forward on a non-job slot overwrites the shared hidden rows; the prefill must still restore
            // the job slot and keep its own drafter, not a draft seeded from the interfering forward.
            g.use_slot(5);
            g.step(1).unwrap();
            Ok(())
        }).unwrap().into_iter().map(|r| r.unwrap()).collect::<Vec<_>>();
        assert!(between_calls > 0, "one forward took every row: `between` never ran");
        assert_eq!(out.len(), prompts.len());

        for i in 0..prompts.len() {
            let d = gm.slot_ngram(i).expect("a job slot lost its n-gram drafter");
            assert_eq!(d.history, prompts[i], "slot {i} history is not its own prompt");
            assert_eq!(d.draft(1, 4), wanted[i], "slot {i} draft is not its own prompt's");
        }

        // Batched logits must still match a fresh single-prompt prefill of the very same tokens.
        let bk2 = crate::backend::open(None, 0).unwrap();
        let mut fresh = GpuModel::load_slots(&m, bk2, 64, 8, 0, 1).unwrap();
        for (i, p) in prompts.iter().enumerate() {
            fresh.reset().unwrap();
            let want = fresh.prefill(p).unwrap();
            let diff = out[i].0.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            // The batched GEMM and the single-slot prefill round differently; a dense model stays within 0.5
            // (the same bound the other batched-vs-single regression uses) and picks the same greedy token.
            assert!(diff < 0.5, "slot {i}: batched logits differ from a fresh prefill by {diff}");
            assert_eq!(crate::ops::argmax(&out[i].0), crate::ops::argmax(&want), "slot {i} greedy token");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// R1: a layer's routing gives the hit rate its numbers; a slot < 0 is an expert left on the CPU.
    #[test]
    fn routing_tally_of_a_partial_cache_counts_every_miss() {
        let r = [(4, 0.5, 3), (11, 0.25, -1), (7, 0.25, 0), (9, 0.0, -1)];
        assert_eq!(tally(&r), (2, 2));
        assert_eq!(tally(&[(1, 1.0, -1); 8]), (0, 8));
    }

    /// R1: a fully resident layer cannot miss, which is what the fast path asserts instead of reading the mailbox.
    #[test]
    fn routing_tally_of_a_resident_layer_has_no_miss() {
        let r: Vec<(i32, f32, i32)> = (0..8).map(|e| (e, 0.125, e)).collect();
        assert_eq!(tally(&r), (8, 0));
    }

    #[test]
    fn adaptive_spec_keeps_depth_until_acceptance_collapses() {
        // Cold start has a full 12-step window (adapt_window initializes to 0x0FFF).
        assert_eq!(adaptive_draft_len(4, 12, 6, false, false), 4);
        // Fully resident: one bad step does not throw away MTP depth.
        assert_eq!(adaptive_draft_len(4, 11, 5, false, false), 4);
        assert_eq!(adaptive_draft_len(4, 6, 2, false, false), 4);
        // Fully resident, sustained collapse: one draft, then pause.
        assert_eq!(adaptive_draft_len(4, 2, 0, false, false), 1);
        assert!(adaptive_pause_after_miss(2, 0, false, false));
        // Partial MoE keeps the stricter threshold; no draft slot stays no draft.
        assert_eq!(adaptive_draft_len(4, 10, 6, true, false), 1);
        assert_eq!(adaptive_draft_len(4, 11, 5, true, false), 4);
        assert_eq!(adaptive_draft_len(4, 7, 4, true, true), 4);
        assert_eq!(adaptive_draft_len(4, 6, 3, true, true), 1);
        assert_eq!(adaptive_draft_len(1, 0, 0, false, false), 1);
        // Partial MoE, MTP: a miss pauses drafting only once acceptance has collapsed, as on a fully resident run.
        assert!(!adaptive_pause_after_miss(8, 3, true, false));
        assert!(adaptive_pause_after_miss(2, 0, true, false));
        // Partial MoE, EAGLE3 keeps its own threshold.
        assert!(adaptive_pause_after_miss(3, 1, true, true));
        assert!(!adaptive_pause_after_miss(4, 1, true, true));
        // Graded partial-MoE MTP thresholds: default (11, 11) matches prior cliff; (7, 5) steps k -> 2 -> 1.
        assert_eq!(parse_mtp_adapt_thresh("7,5"), Some((7, 5)));
        assert_eq!(parse_mtp_adapt_thresh("10, 8"), Some((10, 8)));
        assert_eq!(parse_mtp_adapt_thresh("bad"), None);
        assert_eq!(graded_draft_len(3, 11, 11, 11), 3);
        assert_eq!(graded_draft_len(3, 10, 11, 11), 1);
        assert_eq!(graded_draft_len(3, 7, 7, 5), 3);
        assert_eq!(graded_draft_len(3, 6, 7, 5), 2);
        assert_eq!(graded_draft_len(3, 5, 7, 5), 2);
        assert_eq!(graded_draft_len(3, 4, 7, 5), 1);
    }

    #[test]
    fn dflash_gate_ramps_down_to_a_pause_and_back() {
        // The cap: --mtp drafts, never more than the 7-token DSpark block can carry (block_size - 1).
        assert_eq!(dflash_gate_max(6, 7), 6);
        assert_eq!(dflash_gate_max(4, 7), 4);
        assert_eq!(dflash_gate_max(15, 7), 6);
        let mut g = DraftGate::default();
        assert_eq!(g.take(dflash_gate_max(6, 7)), 6); // cold start drafts the full cap
        g.feedback(6, 6, 6); // taken whole: holds the cap
        assert_eq!(g.take(6), 6);
        g.feedback(6, 0, 6); // nothing taken: one shorter
        assert_eq!(g.take(6), 5);
        g.feedback(5, 3, 6); // partial accept: unchanged
        assert_eq!(g.take(6), 5);
        g.feedback(5, 0, 6);
        assert_eq!(g.take(6), 4);
        g.feedback(4, 0, 6);
        assert_eq!(g.take(6), 3);
        g.feedback(3, 0, 6);
        assert_eq!(g.take(6), 2);
        g.feedback(2, 0, 6);
        assert_eq!(g.take(6), 1);
        g.feedback(1, 0, 6); // a single rejected draft pauses drafting
        for _ in 0..DraftGate::PAUSE {
            assert_eq!(g.take(6), 0);
        }
        assert_eq!(g.take(6), 1); // then it tries one again
        g.feedback(1, 1, 6); // accepted: ramps back
        assert_eq!(g.take(6), 2);
    }

    #[test]
    fn kv_retry_needs_the_entire_replacement() {
        let mib = 1 << 20;
        let need = super::kv_replacement_bytes(768 * mib, 3072, 4096);
        assert_eq!(need, 1024 * mib);
        let short = super::kv_growth_shrink(need, 512 * mib, 512 * mib);
        assert_eq!(short, 1088 * mib);
    }

    #[test]
    fn kv_growth_shrink_covers_vram_margin() {
        let (need, free, margin) = (70usize << 20, 515usize << 20, 1024usize << 20);
        let short = super::kv_growth_shrink(need, free, margin);
        assert_eq!(short, (70 + 1024 - 515 + 64) << 20);
        assert!(free + short >= need + margin, "after the shrink and growth the margin is still free");
        // When free is below the margin, the old `need - free + 64 MiB` left only 64 MiB after the growth.
        let old = need.saturating_sub(free).saturating_add(64 << 20);
        assert!(free + old - need < margin);
        // A shrink never underflows when free already covers margin + need.
        assert_eq!(super::kv_growth_shrink(10 << 20, 2000 << 20, margin), 64 << 20);
    }

    fn check_kv_resize_fault(fault: super::KvResizeFault, message: &str) {
        let Some(path) = std::env::var_os("STRATA_KV_RESIZE_TEST_MODEL") else {
            eprintln!("STRATA_KV_RESIZE_TEST_MODEL unset, skipping Vulkan KV fault injection");
            return;
        };
        let gguf = crate::gguf::Gguf::open(path.as_ref()).unwrap();
        let model = crate::model::Model::load(&gguf).unwrap();
        let gpu = Box::new(crate::vulkan::Vk::new(0).unwrap());
        let mut gm = GpuModel::load_slots(&model, gpu, 2048, 256, 0, 2).unwrap();
        let cap = gm.kv_cap[0];
        let addresses = |gm: &GpuModel| {
            gm.layers.iter().filter_map(|l| match &l.mixer {
                super::Mixer::Attn { kc, vc, .. } => Some([kc[0].addr(), vc[0].addr()]),
                _ => None,
            }).flatten().collect::<Vec<_>>()
        };
        let old_addrs = addresses(&gm);
        assert!(old_addrs.len() > 2);
        gm.prefill(&prompt(16, 0)).unwrap();
        gm.step_greedy(100).unwrap();
        let old_bytes = attn_kv(&gm);
        let committed = gm.ledger.allocated_bytes();
        let old_kv = gm.ledger.budget.kv_cache_bytes;
        let evicted = gm.ledger.expert_evicted_bytes;
        let new = 2 * cap;
        assert!(new <= gm.ctx);

        gm.kv_resize_fault = Some(fault);
        let err = gm.kv_resize(0, new, true).unwrap_err();
        assert_eq!(err.to_string(), message);
        assert_eq!(gm.kv_cap[0], cap);
        assert_eq!(addresses(&gm), old_addrs);
        assert_eq!(gm.ledger.pending_peak_bytes, 0);
        assert_eq!(gm.ledger.allocated_bytes(), committed);
        assert_eq!(gm.ledger.budget.kv_cache_bytes, old_kv);
        assert_eq!(gm.ledger.expert_evicted_bytes, evicted);
        assert!(gm.kv_replacements.is_empty());
        assert_eq!(attn_kv(&gm), old_bytes);

        gm.kv_resize_fault = None;
        gm.kv_resize(0, new, true).unwrap();
        assert_eq!(gm.kv_cap[0], new);
        assert!(addresses(&gm).iter().zip(old_addrs).all(|(&a, b)| a != b));
        assert_eq!(gm.ledger.pending_peak_bytes, 0);
        assert!(gm.kv_replacements.is_empty());
        let new_bytes = attn_kv(&gm);
        let old_slot = old_bytes.iter().map(Vec::len).sum::<usize>();
        let new_slot = new_bytes.iter().map(Vec::len).sum::<usize>();
        assert_eq!(gm.ledger.budget.kv_cache_bytes, old_kv - old_slot + new_slot);
        assert!(new_bytes.iter().zip(&old_bytes).all(|(a, b)| &a[..b.len()] == b));
        gm.step_greedy(100).unwrap();
    }

    #[test]
    fn kv_resize_later_copy_failure_is_retryable() {
        check_kv_resize_fault(super::KvResizeFault::LaterCopy, "injected later KV copy failure");
    }

    #[test]
    fn kv_resize_sync_failure_is_retryable() {
        check_kv_resize_fault(super::KvResizeFault::Sync, "injected KV sync failure");
    }

    #[test]
    fn kv_resize_sync_freed_failure_fails_closed_until_recovery() {
        let Some(path) = std::env::var_os("STRATA_KV_RESIZE_TEST_MODEL") else {
            eprintln!("STRATA_KV_RESIZE_TEST_MODEL unset, skipping Vulkan KV sync_freed fault injection");
            return;
        };
        let gguf = crate::gguf::Gguf::open(path.as_ref()).unwrap();
        let model = crate::model::Model::load(&gguf).unwrap();
        let gpu = Box::new(crate::vulkan::Vk::new(0).unwrap());
        let mut gm = GpuModel::load_slots(&model, gpu, 2048, 256, 0, 2).unwrap();
        let cap = gm.kv_cap[0];
        let addresses = |gm: &GpuModel| {
            gm.layers.iter().filter_map(|l| match &l.mixer {
                super::Mixer::Attn { kc, vc, .. } => Some([kc[0].addr(), vc[0].addr()]),
                _ => None,
            }).flatten().collect::<Vec<_>>()
        };
        let old_addrs = addresses(&gm);
        gm.prefill(&prompt(16, 0)).unwrap();
        gm.step_greedy(100).unwrap();
        let old_bytes = attn_kv(&gm);
        let old_kv = gm.ledger.budget.kv_cache_bytes;
        let old_slot = old_bytes.iter().map(Vec::len).sum::<usize>();
        let new = 2 * cap;
        let expected_need = old_bytes.iter().map(|v| super::kv_replacement_bytes(v.len(), cap, new)).sum::<usize>();

        // Attempt 1: sync() succeeds and buffers are dropped, but sync_freed() fails.
        // Reservation must stay Retained (fail-closed) until device-memory availability is confirmed.
        gm.kv_resize_fault = Some(super::KvResizeFault::SyncFreed);
        let err = gm.kv_resize(0, new, true).unwrap_err();
        assert_eq!(err.to_string(), "injected KV sync failure");
        assert!(gm.kv_replacements.is_empty());
        assert_eq!(gm.kv_cap[0], cap);
        assert_eq!(addresses(&gm), old_addrs);
        assert_eq!(gm.ledger.retained_bytes(), expected_need);
        assert_eq!(gm.ledger.pending_peak_bytes, expected_need);
        assert_eq!(
            gm.ledger.active_reservation.map(|r| r.state),
            Some(crate::gpu_arena::ReservationState::Retained)
        );
        assert_eq!(gm.ledger.budget.kv_cache_bytes, old_kv);
        assert_eq!(attn_kv(&gm), old_bytes);

        // Attempt 2: retry while sync_freed() still fails must fail closed before begin_reservation.
        let err2 = gm.kv_resize(0, new, true).unwrap_err();
        assert_eq!(err2.to_string(), "injected KV sync_freed failure");
        assert!(gm.kv_replacements.is_empty());
        assert_eq!(gm.kv_cap[0], cap);
        assert_eq!(addresses(&gm), old_addrs);
        assert_eq!(gm.ledger.retained_bytes(), expected_need);
        assert_eq!(gm.ledger.pending_peak_bytes, expected_need);
        assert_eq!(gm.ledger.budget.kv_cache_bytes, old_kv);
        assert_eq!(attn_kv(&gm), old_bytes);

        // Attempt 3: sync_freed() recovers -> releases retained accounting and completes replacement.
        gm.kv_resize_fault = None;
        gm.kv_resize(0, new, true).unwrap();
        assert_eq!(gm.kv_cap[0], new);
        assert!(addresses(&gm).iter().zip(old_addrs).all(|(&a, b)| a != b));
        assert_eq!(gm.ledger.retained_bytes(), 0);
        assert_eq!(gm.ledger.pending_peak_bytes, 0);
        assert_eq!(gm.ledger.active_reservation, None);
        assert!(gm.kv_replacements.is_empty());
        let new_bytes = attn_kv(&gm);
        let new_slot = new_bytes.iter().map(Vec::len).sum::<usize>();
        assert_eq!(gm.ledger.budget.kv_cache_bytes, old_kv - old_slot + new_slot);
        assert!(new_bytes.iter().zip(&old_bytes).all(|(a, b)| &a[..b.len()] == b));
        gm.step_greedy(100).unwrap();
    }

    /// The fast-path method is off without a cache (CPU experts or a dense model): the compile-time check that the
    /// signature stays usable by `Runner::finish`.
    #[test]
    fn no_cache_has_no_fast_path_bytes() {
        fn _uses(g: &GpuModel) -> (bool, usize) { (g.expert_fast_path(), g.expert_bytes_per_token()) }
    }

    /// A growth the budget already holds reclaims nothing.
    #[test]
    fn reclaim_plan_already_fits() {
        assert_eq!(reclaim_plan(&[4, 4], &[false, false], 16, 0, 6), Vec::<usize>::new());
    }

    /// One oversized slot: only that slot is reclaimed.
    #[test]
    fn reclaim_plan_one_victim() {
        assert_eq!(reclaim_plan(&[4, 4], &[false, false], 8, 0, 6), vec![1]);
    }

    /// Victims go largest capacity first, whatever the slot order.
    #[test]
    fn reclaim_plan_largest_first() {
        assert_eq!(reclaim_plan(&[2, 8, 4], &[false, false, false], 12, 0, 9), vec![1, 2]);
    }

    /// A held (active) slot is never a victim, even when it is the largest.
    #[test]
    fn reclaim_plan_active_excluded() {
        let victims = reclaim_plan(&[2, 3, 8], &[false, true, false], 10, 0, 5);
        assert_eq!(victims, vec![2]);
        assert!(!victims.contains(&1));
    }

    /// A slot already at the one-position floor is not worth reclaiming.
    #[test]
    fn reclaim_plan_cap_one_excluded() {
        let victims = reclaim_plan(&[2, 1, 8], &[false, false, false], 10, 0, 5);
        assert_eq!(victims, vec![2]);
        assert!(!victims.contains(&1));
    }

    /// The target slot is never its own victim.
    #[test]
    fn reclaim_plan_target_excluded() {
        let victims = reclaim_plan(&[8, 4, 4], &[false, false, false], 10, 0, 9);
        assert_eq!(victims, vec![1, 2]);
        assert!(!victims.contains(&0));
    }

    /// No candidate left: the plan is empty even though the growth does not fit.
    #[test]
    fn reclaim_plan_budget_exhausted_without_candidates() {
        assert_eq!(reclaim_plan(&[4, 1], &[false, false], 4, 0, 5), Vec::<usize>::new());
    }

    /// Reclaiming stops as soon as the total lands exactly on the budget.
    #[test]
    fn reclaim_plan_exact_boundary() {
        assert_eq!(reclaim_plan(&[4, 4], &[false, false], 8, 0, 7), vec![1]);
    }

    /// Without a unified budget there is no reclaim plan.
    #[test]
    fn reclaim_plan_without_budget_is_empty() {
        assert_eq!(reclaim_plan(&[4, 4], &[false, false], 0, 0, 6), Vec::<usize>::new());
    }

    /// A unified budget below `slots * KV_MIN` is rejected before allocating anything; equal and above are accepted.
    #[test]
    fn unified_ctx_below_equal_above_minimum() {
        assert!(check_unified_ctx(4, 4 * 256 - 1).is_err());
        let msg = format!("{:#}", check_unified_ctx(4, 4 * 256 - 1).unwrap_err());
        assert!(msg.contains("--ctx") && msg.contains("--parallel"), "{msg}");
        assert!(check_unified_ctx(4, 4 * 256).is_ok());
        assert!(check_unified_ctx(4, 4 * 256 + 1).is_ok());
    }

    /// The base share is a floor: `upto` below or equal to it does not grow, and one token above grows to the next
    /// 1K chunk rather than doubling the slot.
    #[test]
    fn unified_plan_below_equal_above_base_share() {
        let caps = [256, 256, 256, 256];
        let active = [false; 4];
        let plan = |upto| unified_plan(&caps, &active, 4096, 4096, 0, upto, Growth::Exact).unwrap();
        assert_eq!(plan(255), KvPlan { target: 256, victims: vec![] });
        assert_eq!(plan(256), KvPlan { target: 256, victims: vec![] });
        assert_eq!(plan(257), KvPlan { target: 1024, victims: vec![] });
    }

    /// The 1K rounding boundary is inclusive on the low side; past it the target doubles, and `budget - (slots - 1)`
    /// clamps it. Victims are computed from that final target, never from the raw count.
    #[test]
    fn unified_plan_rounds_at_boundary_and_clamps_to_max() {
        let caps = [256, 256, 256, 256];
        let active = [false; 4];
        assert_eq!(unified_plan(&caps, &active, 4096, 4096, 0, 1024, Growth::Exact).unwrap(),
            KvPlan { target: 1024, victims: vec![] });
        assert_eq!(unified_plan(&caps, &active, 4096, 4096, 0, 1025, Growth::Exact).unwrap(),
            KvPlan { target: 2048, victims: vec![] });
        // 4 x 450 = 1800; max is 1797, so 1025 rounds to 2048 and is clamped to 1797.
        assert_eq!(unified_plan(&[450, 450, 450, 450], &active, 1800, 1800, 0, 1025, Growth::Exact).unwrap(),
            KvPlan { target: 1797, victims: vec![1, 2, 3] });
    }

    /// The regression for #31: the 4-slot 1024-token layout grows a 300-token prompt to the clamped 1021, which needs
    /// slots 1, 2 and 3. Planning from the raw 300 names only slot 1, so slot 2/3 would be dropped without a
    /// checkpoint. This is the plan the archive and `kv_need` must share.
    #[test]
    fn unified_plan_uses_the_rounded_target_for_victims() {
        let caps = [256, 256, 256, 256];
        let active = [false; 4];
        assert_eq!(unified_plan(&caps, &active, 1024, 1024, 0, 300, Growth::Exact).unwrap(),
            KvPlan { target: 1021, victims: vec![1, 2, 3] });
        // The raw-count plan is the bug: it names only one victim.
        assert_eq!(reclaim_plan(&caps, &active, 1024, 0, 300), vec![1]);
    }

    /// A growth that still does not fit after every eligible idle slot is at its one-token floor is an error, and the
    /// pure planner does not change its inputs. The caller must return before dropping or resizing a victim.
    #[test]
    fn unified_plan_infeasible_is_an_error_without_mutation() {
        let caps = [2000, 999, 1];
        let active = [true, false, false];
        let (caps_before, active_before) = (caps, active);
        let err = unified_plan(&caps, &active, 3000, 3000, 2, 1000, Growth::Exact).unwrap_err();
        assert!(format!("{err:#}").contains("budget exhausted"), "{err:#}");
        assert_eq!(caps, caps_before);
        assert_eq!(active, active_before);
    }

    /// #72: a restore is exact even when the restored `n` is past 90% of the current capacity; the same request would
    /// trigger a proactive step for a prefill.
    #[test]
    fn unified_plan_exact_ignores_the_proactive_policy() {
        let caps = [1000];
        let active = [true];
        assert_eq!(unified_plan(&caps, &active, 10000, 10000, 0, 950, Growth::Exact).unwrap(),
            KvPlan { target: 1000, victims: vec![] });
        assert_eq!(unified_plan(&caps, &active, 10000, 10000, 0, 950, Growth::Proactive).unwrap(),
            KvPlan { target: 3072, victims: vec![] });
    }

    /// #72: the prefill policy triggers above 90% of the current capacity and grows by at least one 2%-of-ctx step,
    /// so a long prompt does not re-stage the whole KV every 1K tokens. At exactly 90% it does not grow.
    #[test]
    fn unified_plan_proactive_crosses_90_percent_by_a_step() {
        let caps = [1000, 1000, 1000];
        let active = [true, false, false];
        let plan = |upto| unified_plan(&caps, &active, 10000, 10000, 0, upto, Growth::Proactive).unwrap();
        assert_eq!(plan(899), KvPlan { target: 1000, victims: vec![] });
        assert_eq!(plan(900), KvPlan { target: 1000, victims: vec![] });
        // 2% of 10000 rounds to 0, floored at 2048; target max(901, 3048) rounded to 3072.
        assert_eq!(plan(901), KvPlan { target: 3072, victims: vec![] });
    }

    #[test]
    fn kv_growth_step_rounds_and_floors() {
        assert_eq!(kv_growth_step(524288), 10240);
        assert_eq!(kv_growth_step(32768), 2048);
        assert_eq!(kv_growth_step(1024), 2048);
        assert_eq!(kv_growth_step(1 << 20), 20480);
    }

    #[test]
    fn unified_plan_proactive_uses_the_new_target_for_victims() {
        let caps = [4000, 3000, 3000];
        let active = [true, false, false];
        // 3601 is past 90% of 4000; target max(3601, 6048, ceil(4000/0.9)) -> 6144, which needs the largest idle
        // slot (slot 1); the sum then fits.
        assert_eq!(unified_plan(&caps, &active, 10000, 10000, 0, 3601, Growth::Proactive).unwrap(),
            KvPlan { target: 6144, victims: vec![1] });
    }

    #[test]
    fn unified_plan_proactive_grows_to_upto_when_it_is_past_the_step() {
        let caps = [1000];
        let active = [true];
        // step 2048; upto 5000 > 3048, so the target is 5000 rounded to 5120.
        assert_eq!(unified_plan(&caps, &active, 10000, 10000, 0, 5000, Growth::Proactive).unwrap(),
            KvPlan { target: 5120, victims: vec![] });
    }

    /// Issue #197: the token budget already fits a 4,096-row target, but only 3,000 rows' worth of device bytes are
    /// free. The target releases its 512 old rows, leaving 3,512 -- short of 4,096 -- so an idle victim must be
    /// reclaimed. The token-only planner names no victim (the recorded OOM); the byte-aware planner does.
    #[test]
    fn unified_plan_uses_physical_headroom_even_when_the_token_budget_fits() {
        let caps = [512, 1024, 1];
        let active = [true, false, false];
        let h = KvHeadroom { free: 3000, margin: 0, per_row: vec![1; 3], current: caps.to_vec(), blocked: vec![false; 3] };
        assert_eq!(unified_plan(&caps, &active, 65536, 65536, 0, 4096, Growth::Exact).unwrap(),
            KvPlan { target: 4096, victims: vec![] });
        assert_eq!(unified_plan_with(&caps, &active, 65536, 65536, 0, 4096, Growth::Exact, Some(&h)).unwrap(),
            KvPlan { target: 4096, victims: vec![1] });
    }

    /// Issue #197: with enough physical headroom the byte-aware planner adds no victim beyond the token plan.
    #[test]
    fn unified_plan_with_ample_headroom_selects_no_victim() {
        let caps = [512, 1024, 21845];
        let active = [true, false, false];
        let h = KvHeadroom { free: 8 << 30, margin: 0, per_row: vec![1; 3], current: caps.to_vec(), blocked: vec![false; 3] };
        assert_eq!(unified_plan_with(&caps, &active, 65536, 65536, 0, 4096, Growth::Exact, Some(&h)).unwrap(),
            KvPlan { target: 4096, victims: vec![] });
    }

    /// Issue #197: the recorded 20:31 shape -- the other slots are active agentic contexts, so no idle victim can
    /// free bytes -- returns a headroom error before any mutation, leaving capacities and the active set intact.
    #[test]
    fn unified_plan_short_headroom_without_an_idle_victim_is_an_error() {
        let caps = [512, 1024, 21845];
        let active = [true, true, true];
        let h = KvHeadroom { free: 100, margin: 0, per_row: vec![1; 3], current: caps.to_vec(), blocked: vec![false; 3] };
        let err = unified_plan_with(&caps, &active, 65536, 65536, 0, 4096, Growth::Exact, Some(&h)).unwrap_err();
        assert!(format!("{err:#}").contains("headroom"), "{err:#}");
        assert_eq!(caps, [512, 1024, 21845]);
        assert_eq!(active, [true, true, true]);
    }

    /// Issue #197: the physical check uses the allocator's effective `--vram-margin` (full margin preferred, half
    /// margin is the hard boundary), not a different policy, and reports the limit in the error.
    #[test]
    fn unified_plan_headroom_obeys_the_vram_margin() {
        let caps = [512, 1024];
        let active = [true, false];
        let headroom = |free, margin| KvHeadroom {
            free, margin, per_row: vec![1, 1], current: caps.to_vec(), blocked: vec![false, false],
        };
        // need = 4,096, target old = 512; with 3,584 free the full replacement fits at margin 0.
        assert!(unified_plan_with(&caps, &active, 65536, 65536, 0, 4096, Growth::Exact,
            Some(&headroom(3584, 0))).is_ok());
        let err = unified_plan_with(&caps, &active, 65536, 65536, 0, 4096, Growth::Exact,
            Some(&headroom(3584, 1 << 20))).unwrap_err();
        assert!(format!("{err:#}").contains("--vram-margin"), "{err:#}");
    }

    #[test]
    fn proactive_growth_amortizes_the_live_service_range() {
        // 3 x 174762 = 524286, budget/ctx 524288; the live Ornith range 174762 -> 195584.
        let mut caps = vec![174762usize; 3];
        let active = [true, false, false];
        let mut growths = 0;
        for upto in 174763..=195584 {
            let plan = unified_plan(&caps, &active, 524288, 524288, 0, upto, Growth::Proactive).unwrap();
            if plan.target > caps[0] {
                caps[0] = plan.target;
                for &v in &plan.victims { caps[v] = 1; }
                growths += 1;
            }
        }
        assert!(growths <= 3, "proactive policy still copied {growths} times");
    }

    /// `MtpSlotState::clear` forgets only that sequence's draft state (the KV caches are per slot too). `MtpHead`
    /// itself needs GPU buffers, so the slot exchange is only exercised by a GPU run.
    #[test]
    fn mtp_slot_state_clear_is_per_slot() {
        use super::MtpSlotState;
        use crate::backend::Buf;
        let state = |pos, pend: &[u32], window, skip, oob, short| MtpSlotState {
            saved_x: Buf::new(0, 0, ()), pos, pend: pend.to_vec(), rows: Buf::new(0, 0, ()), nrows: 0,
            adapt_window: window, adapt_skip: skip,
            short_oob: std::cell::Cell::new(oob), use_short: std::cell::Cell::new(short),
        };
        let mut a = state(7, &[1, 2], 0x0003, 2, 5, false);
        let b = state(9, &[3], 0x00F0, 1, 2, false);
        a.clear(true);
        assert_eq!((a.pos, a.adapt_window, a.adapt_skip), (0, 0x0FFF, 0));
        assert!(a.pend.is_empty());
        assert_eq!((a.short_oob.get(), a.use_short.get()), (0, true));
        assert_eq!((b.pos, b.adapt_window, b.adapt_skip, b.short_oob.get(), b.use_short.get()), (9, 0x00F0, 1, 2, false));
        assert_eq!(b.pend, vec![3]);
    }

    /// Device 0 of HIP, else of CUDA; `None` (skip, with both reasons) when neither opens. A HIP error of any kind
    /// skips: in one process HIP does not open again after a Vulkan test (`backend::open(None, ..)` on an AMD card)
    /// ran between two HIP ones (`hipInit`: no ROCm-capable device).
    fn test_device(name: &str) -> Option<Box<dyn crate::backend::Backend>> {
        let hip = match crate::hip::Gpu::new(0) {
            Ok(g) => return Some(Box::new(g)),
            Err(e) => e,
        };
        match crate::cuda::Gpu::new(0) {
            Ok(g) => Some(Box::new(g)),
            Err(e) if e.chain().any(|c| c.to_string() == "CUDA init") => {
                eprintln!("{name}: no HIP or CUDA device, skipping (hip: {hip:#}; cuda: {e:#})");
                None
            }
            Err(e) => panic!("{name}: CUDA device 0: {e:#}"),
        }
    }

    /// Run `f` on the model at `STRATA_MODEL` (skipped without it or a HIP or CUDA device), one slot of 2048 positions whose
    /// attention K/V starts at `KV_START` and grows (`STRATA_KV_GROW_MOE`, so an MoE grows too). Expert placement and
    /// the prefill's CPU share are fixed, so two runs of one prompt compute the same bits.
    fn with_growing_slot(name: &str, f: impl FnOnce(&mut GpuModel<'_>)) { with_growing_slot_ctx(name, 2048, f) }

    /// `with_growing_slot` with a context of `ctx` positions.
    fn with_growing_slot_ctx(name: &str, ctx: usize, f: impl FnOnce(&mut GpuModel<'_>)) {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(p) = std::env::var_os("STRATA_MODEL") else { return eprintln!("{name}: STRATA_MODEL unset, skipping") };
        let Ok(g) = crate::gguf::Gguf::open(p.as_ref()) else { return eprintln!("{name}: {} is not a readable GGUF, skipping", std::path::Path::new(&p).display()) };
        let Some(gpu) = test_device(name) else { return };
        let m = crate::model::Model::load(&g).unwrap();
        // SAFETY: LOCK serializes the tests that set these; no other library test reads them.
        unsafe {
            std::env::set_var("STRATA_KV_GROW_MOE", "1");
            std::env::set_var("STRATA_FIXED_EXPERTS", "1");
            std::env::set_var("STRATA_CPU_FRAC", "0.5");
        }
        let gm = GpuModel::load(&m, gpu, ctx, 256, 3000 << 20, 0);
        unsafe { std::env::remove_var("STRATA_KV_GROW_MOE"); std::env::remove_var("STRATA_FIXED_EXPERTS") }
        let mut gm = gm.unwrap();
        gm.adapt_every = 0;
        assert_eq!((gm.kv_cap.as_slice(), gm.kv0), (&[super::KV_START][..], super::KV_START), "{name}: the slot's K/V does not grow");
        f(&mut gm);
        unsafe { std::env::remove_var("STRATA_CPU_FRAC") }
    }

    /// The current slot's attention K and V caches, read back.
    fn attn_kv(gm: &GpuModel) -> Vec<Vec<u8>> {
        gm.layers.iter().filter_map(|l| match &l.mixer { super::Mixer::Attn { kc, vc, .. } => Some([&kc[gm.cur], &vc[gm.cur]]), _ => None })
            .flatten().map(|b| gm.gpu.get::<u8>(b, 0, b.len()).unwrap()).collect()
    }

    /// `n` token ids from `seed`, past the control tokens.
    fn prompt(n: usize, seed: u32) -> Vec<u32> { (0..n as u32).map(|i| 100 + (i * 7919 + seed) % 20000).collect() }

    /// The token after `first` and the `n - 1` greedy steps after it.
    fn greedy(gm: &mut GpuModel, first: &[f32], n: usize) -> Vec<u32> {
        let mut t = crate::ops::argmax(first) as u32;
        let mut out = vec![];
        for _ in 0..n { out.push(t); t = crate::ops::argmax(&gm.step(t).unwrap()) as u32; }
        out
    }

    /// `greedy` through `step_greedy` (the argmax on the GPU), the decode of `generate` and `bench`.
    fn greedy_gpu(gm: &mut GpuModel, first: &[f32], n: usize) -> Vec<u32> {
        let mut t = crate::ops::argmax(first) as u32;
        let mut out = vec![];
        for _ in 0..n { out.push(t); t = gm.step_greedy(t).unwrap(); }
        out
    }

    /// A greedy decode on the GPU's argmax past the K/V the prompt reserved grows the slot (`verify_greedy` had no
    /// `kv_need` and wrote past the cap) and decodes what `step` does.
    #[test]
    fn greedy_decode_grows_past_the_prompt_reserve() {
        with_growing_slot("greedy_decode_grows_past_the_prompt_reserve", |gm| {
            let (p, n) = (prompt(700, 1), 400);
            let first = gm.prefill(&p).unwrap();
            let reserved = gm.kv_cap[0];
            assert!(p.len() + n > reserved, "the decode stays inside the {reserved} rows the prompt reserved");
            let got = greedy_gpu(gm, &first, n);
            assert!(gm.kv_cap[0] >= p.len() + n - 1, "cap {} after {} positions", gm.kv_cap[0], gm.pos);
            gm.reset().unwrap();
            let again = gm.prefill(&p).unwrap();
            assert_eq!(first, again);
            let want = greedy(gm, &again, n);
            let at = got.iter().zip(&want).position(|(a, b)| a != b);
            eprintln!("greedy_decode_grows_past_the_prompt_reserve: cap {reserved} -> grown; step_greedy and step part at {at:?}");
            assert_eq!(got, want, "step_greedy past the reserve decodes other tokens than step");
            gm.reset().unwrap();
        });
    }

    #[test]
    fn shortlist_oob_sliding_window_and_prompt_ratio() {
        use super::update_short_oob;
        let mut in_set = vec![true; 100];
        in_set[99] = false; // OOB token (e.g. CJK or rare symbol)
        // 1. Long 25K code prompt with 30 scattered Unicode/OOB tokens (< 5%): stays enabled.
        let mut long_code = vec![10u32; 25_000];
        for i in 0..30 { long_code[i * 800] = 99; }
        assert!(update_short_oob(&in_set, 0, &long_code).1);
        // 2. Long CJK prompt (20% OOB > 5%): disables immediately.
        let mut long_cjk = vec![10u32; 1000];
        for i in (0..1000).step_by(5) { long_cjk[i] = 99; }
        assert!(!update_short_oob(&in_set, 0, &long_cjk).1);
        // 3. 20K code decode with 1 OOB symbol every 200 tokens: never triggers > 4 in 64-tok window.
        let mut win = 0u64;
        for step in 0..5000 {
            let toks = if step % 50 == 0 { [99, 10, 11, 12] } else { [10, 11, 12, 13] };
            let (nw, keep) = update_short_oob(&in_set, win, &toks);
            assert!(keep, "scattered symbol at step {step} falsely disabled shortlist");
            win = nw;
        }
        // 4. Model switches to CJK during decode: disables within 5 OOB tokens.
        let (_, keep) = update_short_oob(&in_set, win, &[99, 99, 99, 99, 99]);
        assert!(!keep);
    }


    /// `reset` gives a grown slot's K/V back: the caches return to `kv0` positions and read zero, and the same prompt
    /// after it computes the bits it did before the shrink (also the control that the next test's bitwise
    /// comparison relies on).
    #[test]
    fn reset_shrinks_a_grown_slot() {
        with_growing_slot("reset_shrinks_a_grown_slot", |gm| {
            let (p, kv0) = (prompt(700, 0), gm.kv0);
            let first = gm.prefill(&p).unwrap();
            let grown = gm.kv_cap[0];
            assert!(grown > kv0 && grown >= p.len(), "cap {grown} after {} tokens", p.len());
            let lens: Vec<usize> = attn_kv(gm).iter().map(Vec::len).collect();
            gm.reset().unwrap();
            assert_eq!(gm.kv_cap[0], kv0);
            assert!(gm.pos == 0 && gm.saved_ids.is_empty() && gm.checkpoints.is_empty());
            for (i, (b, n)) in attn_kv(gm).iter().zip(&lens).enumerate() {
                assert_eq!(b.len(), n / grown * kv0, "buffer {i}");
                assert!(b.iter().all(|&x| x == 0), "buffer {i} is not zeroed");
            }
            let again = gm.prefill(&p).unwrap();
            assert_eq!(gm.kv_cap[0], grown);
            let diff = first.iter().zip(&again).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
            eprintln!("reset_shrinks_a_grown_slot: max |dlogit| before and after the shrink {diff}");
            assert!(first == again, "the prompt after the shrink computes other logits (max diff {diff})");
        });
    }

    /// The serve flow of a reused prefix: a slot's state is saved at a grown K/V cap, another prompt parks it and
    /// resets the slot (which shrinks its K/V to `kv0`), and the first prompt again takes it back (`unpark` regrows
    /// the K/V and copies the parked rows in). The restored rows, the logits and 16 greedy tokens are those of the
    /// slot before it shrank.
    #[test]
    fn unpark_regrows_a_shrunk_slot() {
        with_growing_slot("unpark_regrows_a_shrunk_slot", |gm| {
            gm.cache_ram = 4 << 30;
            let resident = gm.cache.as_ref().map(|c| c.resident_count());
            let (p, q, kv0) = (prompt(700, 0), prompt(40, 5), gm.kv0);
            let k = p.len() - 1;
            let rows = |gm: &GpuModel| -> Vec<Vec<u8>> { let cap = gm.kv_cap[0]; attn_kv(gm).into_iter().map(|b| b[..b.len() / cap * k].to_vec()).collect() };
            let (l0, reused) = gm.prefill_cached(&p, 0, k).unwrap();
            let grown = gm.kv_cap[0];
            assert!(reused == 0 && grown > kv0, "reused {reused}, cap {grown}");
            let kv_want = rows(gm);
            let want = greedy(gm, &l0, 16);
            // Another prompt parks P's state and resets the slot.
            let (_, reused) = gm.prefill_cached(&q, 0, q.len() - 1).unwrap();
            assert_eq!(reused, 0);
            assert_eq!(gm.kv_cap[0], kv0, "the reset did not shrink the slot");
            assert!(gm.parked.len() == 1 && gm.parked.entries()[0].ids == p[..k], "P's state is not parked");
            // P again: its parked state comes back into the regrown K/V.
            let (l1, reused) = gm.prefill_cached(&p, 0, k).unwrap();
            assert_eq!(reused, k, "P's state was not taken back");
            assert_eq!(gm.kv_cap[0], grown);
            for (i, (a, b)) in rows(gm).iter().zip(&kv_want).enumerate() { assert!(a == b, "K/V buffer {i}: the restored rows differ"); }
            let diff = l0.iter().zip(&l1).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
            eprintln!("unpark_regrows_a_shrunk_slot: max |dlogit| of the never-shrunk and the unparked slot {diff}");
            assert!(l0 == l1, "the unparked slot computes other logits (max diff {diff})");
            assert_eq!(greedy(gm, &l1, 16), want);
            assert_eq!(gm.cache.as_ref().map(|c| c.resident_count()), resident, "experts were released: placement changed");
        });
    }

    /// The positions of the slot's context checkpoints (the `sys` entry is not one).
    fn checkpoints_at(gm: &GpuModel) -> Vec<usize> { gm.checkpoints.iter().filter(|c| !c.sys).map(super::Checkpoint::n).collect() }

    /// A prompt that keeps only the first part of an earlier one starts from the context checkpoint inside that part
    /// (before, it started over), and what it computes is what the same prompt computes on a slot that never saw the
    /// earlier one: the logits are equal, and so are 16 greedy tokens.
    #[test]
    fn checkpoint_resume_is_a_fresh_prefill() {
        with_growing_slot("checkpoint_resume_is_a_fresh_prefill", |gm| {
            gm.cache_ram = 4 << 30;
            gm.set_ctx_checkpoints(8, 200);
            let (a, mut b) = (prompt(1500, 0), prompt(1500, 7));
            b[..800].copy_from_slice(&a[..800]);
            let (ka, kb) = (a.len() - 1, b.len() - 1);
            let (_, reused) = gm.prefill_cached(&a, 0, ka).unwrap();
            assert_eq!(reused, 0);
            let at = checkpoints_at(gm);
            let want = at.iter().copied().filter(|&n| n <= 800).max().unwrap_or_else(|| panic!("no checkpoint inside the first 800 tokens: {at:?}"));
            let (l1, reused) = gm.prefill_cached(&b, 0, kb).unwrap();
            assert_eq!(reused, want, "B did not start from its checkpoint");
            assert!(gm.checkpoints.iter().all(|c| b.starts_with(&c.ids)), "a checkpoint B does not continue stayed: {:?}", checkpoints_at(gm));
            let got = greedy(gm, &l1, 16);
            // The same prompt on a slot that never saw A.
            gm.reset().unwrap();
            let (l0, reused) = gm.prefill_cached(&b, 0, kb).unwrap();
            assert_eq!(reused, 0);
            let diff = l0.iter().zip(&l1).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
            eprintln!("checkpoint_resume_is_a_fresh_prefill: resumed at {want}, max |dlogit| of the fresh and the resumed prompt {diff}");
            assert!(l0 == l1, "the prompt resumed from a checkpoint computes other logits (max diff {diff})");
            assert_eq!(greedy(gm, &l0, 16), got);
        });
    }

    /// The checkpoints go with the K/V rows they name: another conversation's prompt resets the slot (and parks the
    /// first conversation's state), and taking that parked state back replaces the rows, so the checkpoints of the
    /// conversation in between go too.
    #[test]
    fn checkpoints_go_with_the_kv_rows() {
        with_growing_slot("checkpoints_go_with_the_kv_rows", |gm| {
            gm.cache_ram = 4 << 30;
            gm.set_ctx_checkpoints(8, 200);
            let (a, c) = (prompt(1500, 0), prompt(1500, 9));
            let k = a.len() - 1;
            gm.prefill_cached(&a, 0, k).unwrap();
            assert!(!checkpoints_at(gm).is_empty(), "A took no checkpoints");
            let (_, reused) = gm.prefill_cached(&c, 0, k).unwrap();
            assert_eq!(reused, 0);
            assert!(gm.parked.iter().any(|p| p.ids == a[..k]), "A's state is not parked");
            assert!(!checkpoints_at(gm).is_empty(), "C took no checkpoints");
            let (_, reused) = gm.prefill_cached(&a, 0, k).unwrap();
            assert_eq!(reused, k, "A's parked state was not taken back");
            assert!(gm.checkpoints.is_empty(), "C's checkpoints survived the parked state's K/V rows: {:?}", checkpoints_at(gm));
        });
    }

    /// At most `--ctx-checkpoints` per slot (the oldest goes); none without room in `cache_ram`, none with 0.
    #[test]
    fn checkpoints_cap_and_cache_ram() {
        with_growing_slot("checkpoints_cap_and_cache_ram", |gm| {
            let (a, k) = (prompt(1500, 0), 1500 - 1);
            gm.cache_ram = 4 << 30;
            gm.set_ctx_checkpoints(2, 200);
            gm.prefill_cached(&a, 0, k).unwrap();
            let at = checkpoints_at(gm);
            assert!(at.len() == 2, "two checkpoints expected, {at:?}");
            let one = gm.checkpoints.iter().filter(|c| !c.sys).map(super::Checkpoint::bytes).max().unwrap();
            // A byte less than one checkpoint holds: none.
            gm.set_ctx_checkpoints(8, 200);
            gm.cache_ram = one - 1;
            gm.reset().unwrap();
            gm.prefill_cached(&a, 0, k).unwrap();
            assert!(checkpoints_at(gm).is_empty(), "a checkpoint without room in the share: {:?}", checkpoints_at(gm));
            // Exactly one fits: the oldest goes for each new one.
            gm.cache_ram = one;
            gm.reset().unwrap();
            gm.prefill_cached(&a, 0, k).unwrap();
            assert!(checkpoints_at(gm).len() == 1, "one checkpoint expected, {:?}", checkpoints_at(gm));
            // Off: none, and the slot holds nothing.
            gm.set_ctx_checkpoints(0, 8192);
            gm.cache_ram = 4 << 30;
            gm.reset().unwrap();
            gm.prefill_cached(&a, 0, k).unwrap();
            assert!(gm.checkpoints.is_empty(), "checkpoints with --ctx-checkpoints 0: {:?}", checkpoints_at(gm));
        });
    }

    /// A slot whose K/V cannot grow past `fail` positions keeps a sliding window and decodes on. Its reference is the
    /// same prompt on a slot that holds every position and attends through the same window (`kv_win` set by hand,
    /// nothing dropped): the windowed slot must give the same greedy tokens. The prompt is long enough that the QSA
    /// indexer selects blocks inside the window, and the decode slides the window again. Also prints where a fresh
    /// slot given only the window's last positions parts from it: that is not a sliding window of a model with
    /// stacked attention and DeltaNet layers (the window's first K/V rows saw the positions before it), so it is
    /// reported, not asserted.
    #[test]
    fn a_slot_that_cannot_grow_slides_its_window() {
        with_growing_slot_ctx("a_slot_that_cannot_grow_slides_its_window", 8192, |gm| {
            use std::sync::atomic::Ordering::Relaxed;
            // 7020 positions end the prefill 21 rows short of the cap the window gets (4096), so the decode slides too.
            let (p, n, fail) = (prompt(7020, 3), 40, 5632);
            let deltas = gm.layers.iter().filter(|l| matches!(l.mixer, super::Mixer::Delta { .. })).count();
            super::KV_FAIL_ABOVE.store(fail, Relaxed);
            // Without STRATA_KV_WINDOW the out-of-VRAM error stays.
            gm.kv_window_on = false;
            let off = gm.prefill(&p);
            gm.reset().unwrap();
            gm.kv_window_on = true;
            let first = gm.prefill(&p);
            super::KV_FAIL_ABOVE.store(usize::MAX, Relaxed);
            let off = off.err().expect("the slot opened a window without STRATA_KV_WINDOW");
            assert!(off.chain().any(|c| c.to_string().contains("no VRAM to grow")), "{off:#}");
            let first = first.unwrap();
            let (cap, w, drop) = (gm.kv_cap[0], gm.kv_win[0], gm.kv_drop[0]);
            eprintln!("windowed: cap {cap}, window {w}, dropped {drop} of {} positions; {deltas} DeltaNet layers", p.len());
            assert!(cap <= fail && w > 0 && w == cap - gm.kv_slack() && drop > 0, "no window: cap {cap}, window {w}, drop {drop}");
            let got = greedy_gpu(gm, &first, n);
            assert!(gm.kv_drop[0] > drop, "the decode did not slide the window (drop {drop})");
            // The last decode step's cell list (row 0, the last QSA layer): selective, and every cell inside the window.
            // A model without QSA (e.g. a dense test model) has no cell list to check.
            if let Some(q) = gm.qsa.as_ref() {
                let row = gm.pos - 1 - gm.kv_drop[0];
                let sel = gm.gpu.get::<i32>(&q.sel, 0, q.sst).unwrap();
                assert!(sel[0] >= 0, "the decode attended its window densely: QSA never selected");
                let cells = &sel[1..1 + sel[0] as usize];
                assert!(cells.iter().all(|&c| c as usize + w > row && c as usize <= row), "a QSA cell outside rows {} ..= {row}: {cells:?}", row + 1 - w);
            }
            // The reference: every position in the cache, the same window.
            gm.reset().unwrap();
            gm.kv_need(0, p.len() + n).unwrap();
            gm.kv_win[0] = w;
            gm.gpu.graph_clear().unwrap();
            let l_ref = gm.prefill(&p).unwrap();
            assert_eq!(gm.kv_drop[0], 0);
            let diff = first.iter().zip(&l_ref).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
            let want = greedy_gpu(gm, &l_ref, n);
            eprintln!("a_slot_that_cannot_grow_slides_its_window: max |dlogit| after the prompt, windowed vs reference {diff}");
            eprintln!("  windowed  {got:?}\n  reference {want:?}");
            assert_eq!(got, want, "the windowed slot decodes other tokens than the reference window");
            // A fresh slot on the last `w` positions only.
            gm.reset().unwrap();
            let l_fresh = gm.prefill(&p[p.len() - w..]).unwrap();
            let fresh = greedy_gpu(gm, &l_fresh, n);
            match got.iter().zip(&fresh).position(|(a, b)| a != b) {
                Some(i) => eprintln!("  fresh on the last {w} positions parts at step {i}: {fresh:?}"),
                None => eprintln!("  fresh on the last {w} positions gives the same {n} tokens"),
            }
            gm.reset().unwrap();
        });
    }

    fn fake_buf(addr: u64, len: usize) -> super::Buf {
        super::Buf::new(addr, len, ())
    }

    #[test]
    fn kv_usage_gpu_only_host_all_and_partial() {
        let l0 = (vec![fake_buf(1, 10)], vec![fake_buf(2, 20)]);
        let l1 = (vec![fake_buf(3, 30)], vec![fake_buf(4, 40)]);
        let l2 = (vec![fake_buf(5, 50)], vec![fake_buf(6, 60)]);
        let stage = (fake_buf(7, 50), fake_buf(8, 60));
        let layers = [
            Some((l0.0.as_slice(), l0.1.as_slice())),
            Some((l1.0.as_slice(), l1.1.as_slice())),
            Some((l2.0.as_slice(), l2.1.as_slice())),
        ];

        // GPU-only: all layers in device_bytes, zero host_bytes.
        let gpu_only = super::measure_kv_usage(0, 3, layers, None, None, |_| false);
        assert_eq!(gpu_only.device_bytes, 210);
        assert_eq!(gpu_only.host_bytes, 0);
        assert_eq!(gpu_only.ledger_kv_bytes(false), 210);
        assert_eq!(gpu_only.ledger_kv_bytes(true), 210);

        // Host-all: model layers in host_bytes, kv_stage retained in device_bytes.
        let host_all = super::measure_kv_usage(0, 3, layers, None, Some(&stage), |_| true);
        assert_eq!(host_all.device_bytes, 110);
        assert_eq!(host_all.host_bytes, 210);
        assert_eq!(host_all.ledger_kv_bytes(false), 110);
        assert_eq!(host_all.ledger_kv_bytes(true), 320);

        // Partial host placement (layers 1..3 on host) + duplicate clone and view excluded.
        let dup_clone = l0.0[0].clone();
        let view = l0.1[0].view(0, 10).unwrap();
        let l0_dup = (vec![l0.0[0].clone(), dup_clone], vec![l0.1[0].clone(), view]);
        let partial_layers = [
            Some((l0_dup.0.as_slice(), l0_dup.1.as_slice())),
            Some((l1.0.as_slice(), l1.1.as_slice())),
            Some((l2.0.as_slice(), l2.1.as_slice())),
        ];
        let partial = super::measure_kv_usage(0, 3, partial_layers, None, Some(&stage), |il| il >= 1);
        assert_eq!(partial.device_bytes, 30 + 110);
        assert_eq!(partial.host_bytes, 180);
    }

    #[test]
    fn kv_usage_uses_global_indices_on_split_models() {
        // Model has 6 layers; this split part owns global layers 3..6 (local indices 0..3).
        let l3 = (vec![fake_buf(1, 100)], vec![fake_buf(2, 120)]);
        let l4 = (vec![fake_buf(3, 200)], vec![fake_buf(4, 240)]);
        let l5 = (vec![fake_buf(5, 300)], vec![fake_buf(6, 360)]);
        let layers = [
            Some((l3.0.as_slice(), l3.1.as_slice())),
            Some((l4.0.as_slice(), l4.1.as_slice())),
            Some((l5.0.as_slice(), l5.1.as_slice())),
        ];
        let on_host = |il: usize| il >= 4;
        let stage = (fake_buf(7, 300), fake_buf(8, 360));
        let usage = super::measure_kv_usage(3, 6, layers, None, Some(&stage), on_host);
        assert_eq!(usage.device_bytes, 220 + 660);
        assert_eq!(usage.host_bytes, 440 + 660);
    }

    #[test]
    fn kv_usage_keeps_mtp_on_device_even_when_all_layers_on_host() {
        let l0 = (vec![fake_buf(1, 40)], vec![fake_buf(2, 60)]);
        let mtp = (vec![fake_buf(3, 15)], vec![fake_buf(4, 25)]);
        let stage = (fake_buf(5, 40), fake_buf(6, 60));
        let layers = [Some((l0.0.as_slice(), l0.1.as_slice()))];
        // Even if on_host(_) returns true for il >= n_layer, MTP head KV stays in device_bytes.
        let usage = super::measure_kv_usage(
            0,
            1,
            layers,
            Some((mtp.0.as_slice(), mtp.1.as_slice())),
            Some(&stage),
            |_| true,
        );
        assert_eq!(usage.host_bytes, 100);
        assert_eq!(usage.device_bytes, 40 + 100);
        assert_eq!(usage.mtp_bytes, 40);
        assert_eq!(usage.stage_bytes, 100);
        assert_eq!(usage.ledger_kv_bytes(false), 140);
        assert_eq!(usage.ledger_kv_bytes(true), 240);
    }

    #[test]
    fn kv_usage_uma_ledger_reconciles_without_false_pressure() {
        let total = 2usize << 30;
        let free_at_open = 1800usize << 20;
        let mut ledger = crate::gpu_arena::DeviceLedger::new(
            total,
            free_at_open,
            256 << 20,
            true,
            crate::gpu_arena::StorageStrategy::Contiguous,
        );
        // Simulate dense streaming (#472) already recording 32 MiB pinned host memory.
        ledger.update_host_memory(0, 32 << 20, 0, 0);

        let usage = super::KvUsage { device_bytes: 100 << 20, host_bytes: 300 << 20, ..Default::default() };
        ledger.set_category(crate::gpu_arena::BudgetCategory::KvCache, usage.ledger_kv_bytes(ledger.uma));
        ledger.update_host_memory(0, 0, 0, usage.host_bytes);

        // Shared UMA pool drops by device + host KV (400 MiB): zero false external pressure.
        ledger.reconcile(free_at_open - (400 << 20));
        assert_eq!(ledger.external_pressure_bytes, 0);
        assert_eq!(ledger.budget.kv_cache_bytes, 400 << 20);
        assert_eq!(ledger.host_pinned_bytes, 32 << 20);
        assert_eq!(ledger.host_mapped_bytes, 300 << 20);
        assert!(ledger.budget.check_invariants());
    }

    #[test]
    fn kv_usage_counts_paged_pool_and_host_store() {
        let usage = super::KvUsage {
            device_bytes: 100 << 20,
            host_bytes: 32 << 20,
            stage_bytes: 16 << 20,
            mtp_bytes: 8 << 20,
            paged_device_bytes: 256 << 20,
            paged_host_bytes: 512 << 20,
        };
        // Discrete: only device-side KV (contiguous + paged pool) is charged to VRAM; the host store is host RAM.
        assert_eq!(usage.ledger_kv_bytes(false), (100 + 256) << 20);
        // UMA: the host-mapped contiguous and paged host stores share the same physical pool.
        assert_eq!(usage.ledger_kv_bytes(true), (100 + 256 + 32 + 512) << 20);
        let summary = super::format_kv_summary(usage, 4096, 1, false, 4096);
        assert!(summary.contains("356 MiB total"), "{summary}");
        assert!(summary.contains("256 MiB paged pool"), "{summary}");
        assert!(summary.contains("16 MiB staging"), "{summary}");
        assert!(summary.contains("host KV 544 MiB total"), "{summary}");
    }

    #[test]
    fn paged_pool_staging_and_replacement_peak_in_ledger_under_pressure() {
        use crate::gpu_arena::{BudgetCategory, DeviceLedger, StorageStrategy};
        let mut ledger = DeviceLedger::new(
            2usize << 30,
            1800usize << 20,
            256 << 20,
            false,
            StorageStrategy::Contiguous,
        );
        // Pool (resident slots + ring banks) is charged as KV; staging is its own device category.
        let usage = super::KvUsage {
            device_bytes: 64 << 20,
            stage_bytes: 32 << 20,
            paged_device_bytes: 256 << 20,
            paged_host_bytes: 128 << 20,
            ..Default::default()
        };
        ledger.set_category(BudgetCategory::ResidentDense, 864 << 20);
        ledger.set_category(BudgetCategory::KvCache, usage.ledger_kv_bytes(false));
        ledger.set_category(BudgetCategory::Staging, usage.stage_bytes);
        ledger.update_host_memory(0, 0, 0, usage.paged_host_bytes);
        ledger.reconcile((1800usize << 20) - (864 + 320 + 32) * (1 << 20));
        assert_eq!(ledger.external_pressure_bytes, 0);
        assert_eq!(ledger.budget.kv_cache_bytes, 320 << 20);
        assert_eq!(ledger.budget.staging_bytes, 32 << 20);
        assert_eq!(ledger.host_mapped_bytes, 128 << 20);
        assert!(ledger.budget.check_invariants());

        // A paged-pool replacement (old + new live at peak = +256 MiB) under external pressure:
        // first fails strict accounting, then fits after pressure eases or with the half-margin cushion.
        ledger.reconcile((1800usize << 20) - (864 + 320 + 32) * (1 << 20) - (200 << 20));
        assert_eq!(ledger.external_pressure_bytes, 200 << 20);
        assert_eq!(ledger.check_replacement_peak(256 << 20, false), Err(128 << 20));
        assert_eq!(ledger.pending_peak_bytes, 0);
        ledger.check_replacement_peak(256 << 20, true).unwrap();
        ledger.record_reservation_alloc(128 << 20).unwrap();
        ledger.commit_reservation(256 << 20).unwrap();
        ledger.clear_pending_peak();
        assert_eq!(ledger.budget.kv_cache_bytes, 256 << 20);
        assert!(ledger.budget.check_invariants());
    }

    #[test]
    fn kv_summary_reports_aggregate_device_host_staging_and_mtp_bytes() {
        let single = super::format_kv_summary(
            super::KvUsage { device_bytes: 256 << 20, ..Default::default() },
            4096,
            1,
            false,
            4096,
        );
        assert_eq!(single, "device KV 256 MiB total for 4096 tokens");

        let multi = super::format_kv_summary(
            super::KvUsage {
                device_bytes: 144 << 20,
                host_bytes: 1024 << 20,
                stage_bytes: 64 << 20,
                mtp_bytes: 16 << 20,
                paged_device_bytes: 0,
                paged_host_bytes: 0,
            },
            4096,
            4,
            false,
            4096,
        );
        assert_eq!(
            multi,
            "device KV 144 MiB total incl. 64 MiB staging, 16 MiB MTP, host KV 1024 MiB total across 4 slots, 4096 tokens/slot"
        );
        assert!(!multi.contains("in each of"));
    }
    #[test]
    fn parallel_slot_state_bytes_respects_host_kv_split_ranges_and_uma() {
        use crate::config::LayerKind;
        let kinds = [
            LayerKind::Delta,
            LayerKind::Attn,
            LayerKind::Attn,
            LayerKind::Delta,
            LayerKind::Attn,
        ];
        let delta = 10;
        let attn = 100;
        let on_host = |il: usize| il == 2 || il == 4;

        // Full model, discrete: excludes host-KV attn layers 2 and 4; keeps Delta 0,3 and attn 1.
        assert_eq!(super::slot_state_bytes(0..5, &kinds, delta, attn, false, on_host), 120);
        // Split range 2..5, discrete: uses global indices so attn 2 and 4 are excluded, Delta 3 kept.
        assert_eq!(super::slot_state_bytes(2..5, &kinds, delta, attn, false, on_host), 10);
        // UMA: host-KV attn layers share physical memory with the GPU so they remain counted.
        assert_eq!(super::slot_state_bytes(0..5, &kinds, delta, attn, true, on_host), 320);
        assert_eq!(super::slot_state_bytes(2..5, &kinds, delta, attn, true, on_host), 210);

        // Parallel slots (ns = 2): measure_kv_usage sums both slots per layer separately by pool.
        let l0 = (vec![fake_buf(1, 50), fake_buf(2, 50)], vec![fake_buf(3, 60), fake_buf(4, 60)]);
        let l1 = (vec![fake_buf(5, 50), fake_buf(6, 50)], vec![fake_buf(7, 60), fake_buf(8, 60)]);
        let layers = [
            Some((l0.0.as_slice(), l0.1.as_slice())),
            Some((l1.0.as_slice(), l1.1.as_slice())),
        ];
        let usage = super::measure_kv_usage(0, 2, layers, None, None, |il| il == 1);
        assert_eq!(usage.device_bytes, 220);
        assert_eq!(usage.host_bytes, 220);
    }

    /// End-to-end verification: Dense Qwen3 GGUF forward (`step` + `prefill`) on GPU matches CPU `Model` logits
    /// (including both `STRATA_METAL_XQ=1` and `STRATA_METAL_XQ=0` paths on macOS).
    #[test]
    fn dense_qwen3_gpu_matches_cpu() {
        let dir = std::env::temp_dir().join(format!("strata_dense_e2e_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny_dense.gguf");
        crate::testutil::make_qwen3(&path, 0);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();

        let rel_err = |a: &[f32], b: &[f32]| -> f32 {
            let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
            let den: f32 = b.iter().map(|y| y * y).sum();
            (num / den.max(1e-30)).sqrt()
        };

        let mut cpu_st = crate::model::State::new(&m.cfg);
        let decode_tokens = [1u32, 3, 5, 2, 7];
        let mut cpu_decode_logits = Vec::new();
        for &tok in &decode_tokens {
            cpu_decode_logits.push(m.step(&mut cpu_st, tok));
        }

        let prompt: Vec<u32> = (0..36u32).map(|i| (i * 3 + 1) % 8).collect();
        let mut cpu_pf_st = crate::model::State::new(&m.cfg);
        let mut cpu_pf_last = vec![];
        for &tok in &prompt {
            cpu_pf_last = m.step(&mut cpu_pf_st, tok);
        }

        #[cfg(target_os = "macos")]
        let modes: &[Option<bool>] = &[Some(true), Some(false)];
        #[cfg(not(target_os = "macos"))]
        let modes: &[Option<bool>] = &[None];

        for &mode in modes {
            let bk_res: anyhow::Result<Box<dyn crate::backend::Backend>> = match mode {
                #[cfg(target_os = "macos")]
                Some(force_xq) => crate::metal::Metal::new_with_xq(0, force_xq).map(|m| Box::new(m) as _),
                _ => crate::backend::open(None, 0),
            };
            if let Ok(bk) = bk_res {
                let mut gm = GpuModel::load(&m, bk, 64, 16, 0, 0).unwrap();
                gm.short = 0; // force prefill path as well
                let argmax = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap();
                // GPU stores F16 KV while CPU `Model` stores F32 KV (~2.8e-4 F16 rounding floor).
                for (i, &tok) in decode_tokens.iter().enumerate() {
                    let got = gm.step(tok).unwrap();
                    let err = rel_err(&got, &cpu_decode_logits[i]);
                    eprintln!("dense_qwen3_gpu_matches_cpu decode step {i} (mode={mode:?}): rel_l2={err:.3e}");
                    assert!(err <= 1e-3, "decode step {i} (mode={mode:?}): rel_l2 {err}");
                    assert_eq!(argmax(&got), argmax(&cpu_decode_logits[i]), "decode step {i} (mode={mode:?}) argmax mismatch");
                }
                gm.reset().unwrap();
                let got_pf = gm.prefill(&prompt).unwrap();
                let err_pf = rel_err(&got_pf, &cpu_pf_last);
                eprintln!("dense_qwen3_gpu_matches_cpu prefill 36 tokens (mode={mode:?}): rel_l2={err_pf:.3e}");
                assert!(err_pf <= 5e-3, "prefill 36 tokens (mode={mode:?}): rel_l2 {err_pf}");
                assert_eq!(argmax(&got_pf), argmax(&cpu_pf_last), "prefill 36 tokens (mode={mode:?}) argmax mismatch");
            } else {
                eprintln!("SKIP: no GPU backend");
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// `--arena` on a discrete Vulkan card: the routed experts of `layers` move to host memory the GPU copies from
/// (`Weights::home_experts`, whose bytes it returns). Does nothing on other backends, and for layers that are there already.
fn home_experts(m: &Model, gpu: &dyn Backend, layers: impl Iterator<Item = usize>) -> (usize, usize) {
    let layers: Vec<usize> = layers.collect();
    if !m.w.g.moe.arena || gpu.copies_from_file() || !matches!(gpu.alloc_host_mapped(1 << 20), Ok(Some(_))) { return (0, 0); }
    if crate::expert_cache::experts_in_place(m, gpu, layers.iter().copied()) { return (0, 0); }
    m.w.home_experts(gpu, layers.into_iter(), usize::MAX)
}

/// `STRATA_KV_HOST=N`: the KV cache of the attention layers from block N on lives in host RAM (mapped pinned
/// memory the GPU reads over PCIe), freeing VRAM for a longer context. `all` = every layer. `cpu_reads`: the CPU
/// decodes this layer's attention, so the cache must stay coherent with it; otherwise only the GPU reads it.
fn kv_alloc(gpu: &dyn Backend, il: usize, bytes: usize, cpu_reads: bool) -> anyhow::Result<Buf> {
    if !crate::host_attn::on_host(il) { gpu.alloc(bytes) }
    else if cpu_reads { gpu.alloc_host(bytes) }
    else { gpu.alloc_host_gpu_reads(bytes) }
}

fn attn_kv_bufs(l: &Layer) -> Option<(&[Buf], &[Buf])> {
    match &l.mixer {
        Mixer::Attn { kc, vc, .. } => Some((kc.as_slice(), vc.as_slice())),
        _ => None,
    }
}

/// Measured KV cache allocations split by backing memory pool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct KvUsage {
    /// Device-resident KV cache allocations (including MTP head KV and any `kv_stage` buffer pair).
    device_bytes: usize,
    /// Host-RAM KV cache allocations (`STRATA_KV_HOST`).
    host_bytes: usize,
    stage_bytes: usize,
    mtp_bytes: usize,
    /// Paged KV streaming device pool + ring banks (`--kv-stream`).
    paged_device_bytes: usize,
    /// Paged KV streaming pinned host store.
    paged_host_bytes: usize,
}

impl KvUsage {
    /// Bytes to charge to `BudgetCategory::KvCache`: on UMA, host-mapped KV shares physical memory
    /// with the GPU so both pools count against the shared budget; on discrete GPUs only device KV
    /// (plus MTP head KV and `kv_stage`) counts against VRAM.
    fn ledger_kv_bytes(self, uma: bool) -> usize {
        let device = self.device_bytes.saturating_add(self.paged_device_bytes);
        if uma {
            device.saturating_add(self.host_bytes).saturating_add(self.paged_host_bytes)
        } else {
            device
        }
    }
}

/// VRAM the paged KV pool holds: the layers' resident slots plus the two ping-pong ring banks.
fn paged_pool_bytes(lay: &crate::kv_pool::KvLayout) -> usize {
    let cell = lay.page_size * (lay.k_row + lay.v_row);
    lay.n_layers * lay.n_slots * cell + 2 * lay.n_ring * cell
}

/// Collect unique owned device and host KV allocations across `layers` (starting at global index
/// `first_layer`), an optional MTP head layer (always device-resident at `il >= n_layer`), and an
/// optional `kv_stage` VRAM buffer pair. Paged-stream pool bytes are added by the caller from the
/// pool layout (`paged_pool_bytes`).
fn measure_kv_usage<'a>(
    first_layer: usize,
    n_layer: usize,
    layers: impl IntoIterator<Item = Option<(&'a [Buf], &'a [Buf])>>,
    mtp: Option<(&'a [Buf], &'a [Buf])>,
    kv_stage: Option<&'a (Buf, Buf)>,
    on_host: impl Fn(usize) -> bool,
) -> KvUsage {
    let mut dev = arena::OwnedAllocTracker::default();
    let mut host = arena::OwnedAllocTracker::default();
    for (il, kv) in (first_layer..).zip(layers) {
        let Some((kc, vc)) = kv else { continue };
        let tracker = if il < n_layer && on_host(il) { &mut host } else { &mut dev };
        for b in kc.iter().chain(vc.iter()) {
            tracker.record(b, b.len());
        }
    }
    let model_device_bytes = dev.bytes();
    if let Some((kc, vc)) = mtp {
        for b in kc.iter().chain(vc.iter()) {
            dev.record(b, b.len());
        }
    }
    let with_mtp = dev.bytes();
    if let Some((k, v)) = kv_stage {
        dev.record(k, k.len());
        dev.record(v, v.len());
    }
    KvUsage {
        device_bytes: dev.bytes(),
        host_bytes: host.bytes(),
        stage_bytes: dev.bytes() - with_mtp,
        mtp_bytes: with_mtp - model_device_bytes,
        paged_device_bytes: 0,
        paged_host_bytes: 0,
    }
}

/// Format an unambiguous aggregate KV memory summary describing total device KV (including any
/// `kv_stage` VRAM pair and MTP head KV) and total host-RAM KV across all slots.
fn format_kv_summary(
    kv_usage: KvUsage,
    kv0: usize,
    ns: usize,
    grow: bool,
    ctx: usize,
) -> String {
    let mb = |b: usize| b as f64 / 1048576.0;
    let mut incl = Vec::new();
    if kv_usage.stage_bytes > 0 {
        incl.push(format!("{:.0} MiB staging", mb(kv_usage.stage_bytes)));
    }
    if kv_usage.mtp_bytes > 0 {
        incl.push(format!("{:.0} MiB MTP", mb(kv_usage.mtp_bytes)));
    }
    if kv_usage.paged_device_bytes > 0 {
        incl.push(format!("{:.0} MiB paged pool", mb(kv_usage.paged_device_bytes)));
    }
    let incl_s = if incl.is_empty() {
        String::new()
    } else {
        format!(" incl. {}", incl.join(", "))
    };
    let host_total = kv_usage.host_bytes.saturating_add(kv_usage.paged_host_bytes);
    let host_s = if host_total > 0 {
        format!(", host KV {:.0} MiB total", mb(host_total))
    } else {
        String::new()
    };
    let span_s = if ns > 1 {
        format!("across {ns} slots, {kv0} tokens/slot")
    } else {
        format!("for {kv0} tokens")
    };
    let grow_s = if grow {
        format!(", growing to {ctx} on demand")
    } else {
        String::new()
    };
    format!("device KV {:.0} MiB total{incl_s}{host_s} {span_s}{grow_s}",
        mb(kv_usage.device_bytes.saturating_add(kv_usage.paged_device_bytes)))
}

/// Per-slot device state bytes for `--parallel` budget estimation across `range`.
/// Host-KV attention layers are excluded on discrete GPUs (`!uma`), while on UMA they still
/// share physical memory with the GPU and remain counted.
fn slot_state_bytes(
    range: std::ops::Range<usize>,
    layers: &[LayerKind],
    delta_bytes: usize,
    attn_kv_bytes: usize,
    uma: bool,
    on_host: impl Fn(usize) -> bool,
) -> usize {
    range
        .map(|il| match layers[il] {
            LayerKind::Delta => delta_bytes,
            LayerKind::Attn if !uma && on_host(il) => 0,
            LayerKind::Attn => attn_kv_bytes,
        })
        .sum()
}
