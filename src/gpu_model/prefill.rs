//! Chunked prefill: the prompt runs through each layer `chunk` tokens at a time with tensor-core GEMMs. Routed experts
//! run as grouped GEMMs over the chunk's (token, expert) pairs sorted by expert; experts not resident in the cache are
//! copied into a small staging area, a group of them at a time, each group's copy beside the previous group's GEMMs.

#[derive(Default)]
pub(super) struct GatherStats {
    chunks: usize,
    gathered: usize,
}

impl GatherStats {
    fn record(&mut self, layers: usize) {
        self.chunks += 1;
        self.gathered += usize::from(layers > 0);
    }
}

use super::{Ffn, GpuModel, HcAt, Mixer};
use anyhow::Context;
use crate::backend::{BATCHED, Backend, Buf, GEMM_BM, MOE_GATE_X, SAME_X};
use crate::expert_cache::{ExpertCache, MATS};
use crate::model::Model;
use crate::weights::Prefetch;
use rayon::prelude::*;
use super::pf_prof::{self, Pp};

/// Bounded, content-free facts for the unified-cache divergence trace. Only lengths, indices and a fixed-width
/// hash of a few token ids are ever logged -- never prompt text, token ids, owner, conversation or API key.
fn trace_common(a: &[u32], b: &[u32]) -> (usize, usize) {
    let n = a.len().min(b.len());
    let mut i = 0;
    while i < n && a[i] == b[i] { i += 1; }
    (i, i)
}

fn trace_fingerprint(tokens: &[u32], at: usize) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &t in tokens.iter().skip(at).take(8) {
        h ^= t as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// What one part of a pipelined prefill hands the next: the chunk's `n` hidden-row values in `buf` (pinned, reused)
/// or else in `xs`, and the PLE input.
#[derive(Default)]
pub(super) struct HandOut {
    buf: Option<Box<dyn crate::backend::SharedHost>>,
    pub(super) xs: Vec<f32>,
    pe: Vec<f32>,
    n: usize,
}

/// Experts staged per group when a layer routes to experts outside the cache. Staging holds three groups.
const STAGE: usize = 16;

/// `STRATA_ZERO_COPY_EXPERTS=1`: the GEMMs of a missed expert read its weights in place, from the file pages
/// `STRATA_MLOCK_EXPERTS` registered with the device (`Backend::host_ptr`, HIP only), instead of a staged copy.
/// Off by default because it is slower. A direct read moves the same bytes over the link as the copy (an expert's
/// second 128-slot tile comes from the cache), but kernel reads reach ~11.8 GB/s against the DMA's 14.1, and blocks
/// waiting on the bus hold the CUs that the resident experts' tiles would use. RX 9070 XT on PCIe 3.0 x16, this step loop
/// on 10 GB of Qwen3.8-Flash-Next UD-IQ4_XS experts with a 4096-token chunk's slot counts: 2.91 ms a step staged,
/// 4.18 in place. Prefill, two runs each: pp 9000 953/1023 tok/s staged, 879/906 in place; pp 32000 1005/1001
/// staged, 894/892 in place. The logits are bit-identical either way.
static ZERO_COPY: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("STRATA_ZERO_COPY_EXPERTS").is_some_and(|v| v != "0"));
static MTP_FILL_FULL: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("STRATA_MTP_FILL_FULL").is_some_and(|v| v == "1"));

/// Number of staging sections rotated by the copy and compute pipeline.
const STAGE_GROUPS: usize = 3;

/// `STRATA_STAGE_EARLY=N`: stage up to N of the next layer's predicted missed experts while its mixer runs (HIP: on a
/// copy queue of its own, see `hip::STAGE_EARLY`) instead of the three sections (48 experts). The sections past the first `STAGE_GROUPS` live in the slab,
/// so `--chunk dynamic` lends expert slots for them only while a prompt's buffer is grown. Unset: as before.
static STAGE_EARLY: std::sync::LazyLock<Option<usize>> = std::sync::LazyLock::new(||
    std::env::var("STRATA_STAGE_EARLY").ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|&n| n > 0));

/// `STRATA_STAGE_EARLY_SCALE=1`: N is the window at a 16384-token chunk and scales with the chunk's tokens, as the
/// mixer's time does (a 4096-token chunk stages N / 4), so a short mixer is not left waiting on copies.
static STAGE_EARLY_SCALE: std::sync::LazyLock<bool> = std::sync::LazyLock::new(||
    std::env::var_os("STRATA_STAGE_EARLY_SCALE").is_some_and(|v| v != "0"));

/// Chunks below this keep the three sections: a resting buffer does not pay slab bytes for the early window.
const EARLY_MIN_CHUNK: usize = 1024;

/// Experts the early window holds for a chunk of `t` tokens (`STRATA_STAGE_EARLY`), at least the three sections.
fn early_window(n: usize, t: usize) -> usize {
    let n = if *STAGE_EARLY_SCALE { n * t / 16384 } else { n };
    n.max(STAGE_GROUPS * STAGE)
}

/// Staging sections for a buffer of `chunk` tokens.
fn stage_groups(chunk: usize) -> usize {
    match *STAGE_EARLY {
        Some(n) if chunk >= EARLY_MIN_CHUNK => early_window(n, chunk).div_ceil(STAGE),
        _ => STAGE_GROUPS,
    }
}

/// Pick whole experts by transfer and compute cost. Every miss saves one expert's
/// weight transfer, and its CPU cost grows with the number of routed rows.
fn split_cpu_experts(missed: &mut Vec<usize>, off: &[usize], early_ids: &[usize], frac: f64, fixed: bool, probe: bool) -> Vec<usize> {
    let count = missed.len();
    let n_cpu = (count as f64 * frac).round() as usize;
    if fixed || n_cpu == 0 && !probe || n_cpu == count {
        return missed.split_off(count - n_cpu);
    }
    let rows = |e: usize| off[e + 1] - off[e];
    let row_total: usize = missed.iter().map(|&e| rows(e)).sum();
    let cost = |e: usize| row_total + count * rows(e);
    let target = 2.0 * count as f64 * row_total as f64 * frac;
    missed.sort_unstable_by_key(|&e| (early_ids.binary_search(&e).is_ok(), rows(e), std::cmp::Reverse(e)));
    let mut cpu_cost = 0;
    let mut take = 0;
    for &e in missed.iter() {
        let c = cost(e);
        if (cpu_cost as f64 + c as f64 * 0.5) > target { break; }
        cpu_cost += c;
        take += 1;
    }
    let mut cpu: Vec<_> = missed.drain(..take.max(1)).collect();
    cpu.sort_unstable();
    missed.sort_unstable();
    cpu
}

/// Keep GPU expert rows in expert order, with CPU expert rows in one contiguous tail.
fn pack_expert_rows(off: &[usize], cpu: &[usize]) -> Vec<std::ops::Range<usize>> {
    if cpu.is_empty() { return off.windows(2).map(|p| p[0]..p[1]).collect(); }
    let mut ranges: Vec<_> = off.windows(2).map(|p| p[0]..p[1]).collect();
    let mut next = 0;
    for on_cpu in [false, true] {
        for (e, range) in ranges.iter_mut().enumerate() {
            if cpu.binary_search(&e).is_ok() == on_cpu {
                let end = next + off[e + 1] - off[e];
                *range = next..end;
                next = end;
            }
        }
    }
    ranges
}

fn adjust_cpu_frac(frac: f64, cpu: std::time::Duration, gpu: std::time::Duration) -> f64 {
    const STEP: f64 = 0.02;
    (frac + if cpu > gpu { -STEP } else { STEP }).clamp(STEP, 1.0)
}

/// Float offsets into the scratch slab (each region holds `chunk` rows). Mixer and FFN regions alias, and so do the
/// hyper-connection read and PLE temporaries (`xn` .. `pv`), which run outside both.
struct Lay { h: usize, a: usize, b: usize, c: usize, d: usize, e: usize, rl: usize, wts: usize, ge: usize, ye: usize, shg: usize, shy: usize, sg: usize, hr: usize,
             xn: usize, lo: usize, hg: usize, pk: usize, pq: usize, pg: usize, pn: usize, pv: usize, inj: usize, mix: usize, mo: usize, emb: usize }

pub(super) struct Scratch {
    pub chunk: usize,
    /// `STRATA_PLE_TILE` rows a PLE slice (0: the whole chunk, today's layout and behaviour).
    pub ple_rows: usize,
    lay: Lay,
    slab: Buf,
    /// `[chunk, 3 * n_embd]` hidden states captured before EAGLE3 `extract_layers`.
    feat: Option<Buf>,
    /// `[chunk, n_ids * n_embd]` post-layer hidden states captured for DFlash `target_layer_ids`.
    dflash_feat: Option<Buf>,
    /// ids | xrow | inv, `chunk * k` each.
    ints: Buf,
    tiles: Buf,
    /// The first `STAGE_GROUPS` staging sections; sections past them (`STRATA_STAGE_EARLY`) are in the slab.
    staging: Buf,
    /// Staging sections in all, the bytes of one, and the slab byte offset of section `STAGE_GROUPS`.
    groups: usize,
    sec: usize,
    stage_off: usize,
}

struct Plan { lay: Lay, total: usize, ple_rows: usize, feat: usize, dflash_feat: usize, ints: usize, tiles: usize, staging: usize, groups: usize, sec: usize, stage_off: usize }

fn plan(m: &Model, chunk: usize) -> Plan {
    let ple_rows = if m.cfg.hc_n > 0 { std::env::var("STRATA_PLE_TILE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0) } else { 0 };
    plan_with(m, chunk, ple_rows)
}

/// `plan` with the PLE slice rows given (`0`: the whole chunk).
fn plan_with(m: &Model, chunk: usize, ple_rows: usize) -> Plan {
    let c = &m.cfg;
    let mut stage_bytes = 0;
    let max_il = if c.n_nextn > 0 && c.eagle3.is_none() { c.n_layer + 1 } else { c.n_layer };
    for il in 0..max_il {
        if il < c.n_layer && !c.is_moe_layer(il) { continue; }
        let mut b = 0;
        for name in MATS {
            if let Ok(t) = m.w.layer(il, name) {
                b = (b + t.expert(0, c.n_expert).data.len()).next_multiple_of(16); // as ExpertCache lays out a slot
            }
        }
        stage_bytes = stage_bytes.max(b);
    }
    let (ne, k) = (c.n_embd, c.n_expert_used.max(1));
    let (nv, kv, channels) = (c.ssm_dt_rank, c.n_head_kv * c.head_dim, c.ssm_d_inner + 2 * c.ssm_n_group * c.ssm_d_state);
    let q = c.n_head * c.head_dim;
    let hd = c.hc_n.max(1) * ne;
    let (h, base) = (hd * chunk, (hd + ne) * chunk); // x (hc_n streams a token) at 0, then h
    let mut at = base;
    let mut take = |n: usize| { let o = at; at += n * chunk; o };
    let (a, b, c2, d, e) = (take((2 * q).max(channels).max(2 * ne)), take(q.max(c.ssm_d_inner)), take(channels.max(3 * kv).max(if c.idx_top_k > 0 { (1 + 2 * super::QSA_H) * super::QSA_D } else { 0 })), take(q.max(c.ssm_d_inner)), take(2 * nv));
    let mix_end = at;
    at = base;
    let mut take = |n: usize| { let o = at; at += n * chunk; o };
    let (rl, wts, ge) = (take(c.n_expert), take(k), take((k * c.n_ff_exp).max(c.n_ff)));
    let (ye, shg, shy, sg) = (take(k * ne), take(c.n_ff_shexp), take(ne), take(1));
    let hr = take(if c.hadamard.is_some() { ne } else { 0 });  // Gyro files: the rotated h
    let mut total = at.max(mix_end);
    // A dense file's hr also holds the rotated attention and ssm_out inputs, which can be wider than n_embd.
    let hw = ne.max(c.n_head * c.head_dim).max(c.ssm_d_inner);
    let hr = if c.hadamard.as_ref().is_some_and(|r| r.dense) { total += hw * chunk; total - hw * chunk } else { hr };
    let (mut xn, mut lo, mut hg, mut pk, mut pq, mut pg, mut pn, mut pv, mut inj, mut mix, mut mo, mut emb) = Default::default();
    // STRATA_PLE_TILE=N: the PLE temporaries (`pk pq pg pn pv`) hold N rows of a slice, not the whole chunk, so the
    // shared region they alias is sized by the mixer/FFN or by the PLE slice, whichever is larger. 0 = off.
    if c.hc_n > 0 {
        at = base;
        let mut take = |n: usize| { let o = at; at += n * chunk; o };
        (xn, lo, hg) = (take(hd), take(c.hc_rank), take(hd));
        let pt = if ple_rows == 0 { chunk } else { ple_rows.min(chunk).max(crate::cpu_worker::TMAX.min(chunk)).max(1) };
        // ple_prep finishes before hc_read uses lo and hg. Start the PLE slice there.
        // After key normalization xn is free for the gate output. Once the gate has
        // consumed pk, the conv norm can overwrite it. ple_conv needs only pg and pn.
        let hc_end = at;
        at = lo;
        let mut take_p = |n: usize| { let o = at; at += n * pt; o };
        (pk, pq, pv) = (take_p(hd), take_p(hd), take_p(ne));
        (pg, pn) = (xn, pk);
        at = at.max(hc_end).max(total);
        let mut take = |n: usize| { let o = at; at += n * chunk; o };
        (inj, mix, mo, emb) = (take(c.hc_n), take(ne), take(ne), take(ne));
        total = at;
    } else if c.mhc_streams > 0 {
        let md = c.mhc_streams * ne;
        at = base;
        let mut take = |n: usize| { let o = at; at += n * chunk; o };
        xn = take(md);
        at = at.max(total);
        let mut take = |n: usize| { let o = at; at += n * chunk; o };
        (hg, mix, mo) = (take(md), take(ne), take(ne));
        total = at;
    }
    let n_tiles = 3 * (chunk * k / GEMM_BM + 2 * c.n_expert);
    let sec = STAGE * stage_bytes;
    let groups = if c.is_moe() { stage_groups(chunk) } else { STAGE_GROUPS };
    // The early window's sections past the first three, at the end of the slab on a 256-byte boundary.
    let stage_off = 4 * total.next_multiple_of(64);
    if groups > STAGE_GROUPS { total = (stage_off + (groups - STAGE_GROUPS) * sec).div_ceil(4); }
    Plan {
        lay: Lay { h, a, b, c: c2, d, e, rl, wts, ge, ye, shg, shy, sg, hr, xn, lo, hg, pk, pq, pg, pn, pv, inj, mix, mo, emb },
        total, ple_rows,
        feat: if c.eagle3.is_some() { 3 * ne * chunk } else { 0 },
        dflash_feat: c.dflash.as_ref().map_or(0, |dc| dc.target_layer_ids.len() * ne * chunk),
        ints: 4 * chunk * k,
        tiles: 2 * n_tiles,
        staging: if c.is_moe() { STAGE_GROUPS * sec } else { 0 },
        groups, sec, stage_off,
    }
}

impl Scratch {
    pub fn new(m: &Model, gpu: &dyn Backend, chunk: usize) -> anyhow::Result<Scratch> {
        let p = plan(m, chunk);
        Scratch::from_plan(gpu, chunk, gpu.zeros::<f32>(p.total)?, p)
    }

    pub fn with_slab(m: &Model, gpu: &dyn Backend, chunk: usize, slab: Buf) -> anyhow::Result<Scratch> {
        let p = plan(m, chunk);
        anyhow::ensure!(slab.len() >= 4 * p.total, "prefill slab: {} bytes, {} needed for {chunk} tokens", slab.len(), 4 * p.total);
        gpu.memset(&slab)?;
        Scratch::from_plan(gpu, chunk, slab, p)
    }

    fn from_plan(gpu: &dyn Backend, chunk: usize, slab: Buf, p: Plan) -> anyhow::Result<Scratch> {
        if p.ple_rows > 0 && chunk > 0 {
            crate::say!("prefill slab: {} bytes per token ({} KB), PLE tiled in {} rows a slice (STRATA_PLE_TILE)",
                p.total * 4 / chunk, p.total * 4 / chunk >> 10, p.ple_rows.min(chunk));
        }
        Ok(Scratch {
            chunk, ple_rows: p.ple_rows, lay: p.lay,
            slab,
            feat: (p.feat > 0).then(|| gpu.zeros::<f32>(p.feat)).transpose()?,
            dflash_feat: (p.dflash_feat > 0).then(|| gpu.zeros::<f32>(p.dflash_feat)).transpose()?,
            ints: gpu.zeros::<i32>(p.ints)?, tiles: gpu.zeros::<u64>(p.tiles)?,
            staging: gpu.zeros::<u8>(p.staging)?,
            groups: p.groups, sec: p.sec, stage_off: p.stage_off,
        })
    }

    /// Staging section `j` (< `groups`): its buffer and byte offset there.
    fn section(&self, j: usize) -> (&Buf, usize) {
        if j < STAGE_GROUPS { (&self.staging, j * self.sec) } else { (&self.slab, self.stage_off + (j - STAGE_GROUPS) * self.sec) }
    }

    pub(super) fn clear_hc_output(&self, gpu: &dyn Backend) -> anyhow::Result<()> {
        gpu.memset(&self.slab.view(4 * self.lay.mo, 4 * (self.lay.emb - self.lay.mo))?)
    }

    pub fn slab_bytes(m: &Model, chunk: usize) -> usize { 4 * plan(m, chunk).total }

    pub fn bytes_for(m: &Model, chunk: usize) -> usize {
        let p = plan(m, chunk);
        4 * (p.total + p.feat + p.dflash_feat + p.ints) + 8 * p.tiles + p.staging
    }

    pub fn extra_bytes(m: &Model, chunk: usize) -> usize { Scratch::bytes_for(m, chunk) - Scratch::slab_bytes(m, chunk) }

    pub fn fit_chunk(m: &Model, budget: usize, min: usize, max: usize) -> usize {
        let (mut lo, mut hi, mut best) = (min, max.max(min), min);
        while lo <= hi {
            let mid = lo + (hi - lo) / 2;
            if Scratch::slab_bytes(m, mid) <= budget { best = mid; lo = mid + 1 } else { hi = mid - 1 }
        }
        best
    }

    /// Bytes of VRAM this scratch takes.
    pub fn bytes(&self) -> usize {
        self.slab.len()
            + self.feat.as_ref().map_or(0, Buf::len)
            + self.dflash_feat.as_ref().map_or(0, Buf::len)
            + self.ints.len()
            + self.tiles.len()
            + self.staging.len()
    }
}

/// Prompt-scoped cooperative yield shared by `prefill_cached`'s phases and the image/text spans of an image prompt.
/// The prompt's first forward is never preempted; after a completed forward a boundary calls `between` before the next
/// forward, unless a hook already ran since that forward (so a chunk-boundary yield is not repeated at a following
/// phase/span boundary). The hook may make another slot current, so the prompt's slot is made current again after
/// every call. `image_since` preserves the image-row policy across spans of one prompt: batched image forwards yield
/// after each batch, and single-row image forwards yield after 64 rows.
pub(super) struct PromptYield<'g, 'h> {
    between: &'h mut dyn FnMut(&mut GpuModel<'g>) -> anyhow::Result<()>,
    slot: usize,
    worked: bool,
    yielded: bool,
    image_since: usize,
}

impl<'g, 'h> PromptYield<'g, 'h> {
    pub(super) fn new(between: &'h mut dyn FnMut(&mut GpuModel<'g>) -> anyhow::Result<()>, slot: usize) -> Self {
        Self { between, slot, worked: false, yielded: false, image_since: 0 }
    }

    /// Run the external hook, then restore the prompt's slot and record that a hook ran since the last forward.
    pub(super) fn hook(&mut self, g: &mut GpuModel<'g>) -> anyhow::Result<()> {
        let r = (self.between)(g);
        g.use_slot(self.slot);
        if r.is_ok() {
            self.yielded = true;
            self.image_since = 0;
        }
        r
    }

    /// Yield before the next work unit when a previous unit completed and no hook ran since it.
    pub(super) fn boundary(&mut self, g: &mut GpuModel<'g>) -> anyhow::Result<()> {
        if self.worked && !self.yielded { self.hook(g)?; }
        Ok(())
    }

    /// Record that a work unit completed; the next boundary or chunk boundary may yield.
    pub(super) fn after_work(&mut self) {
        self.worked = true;
        self.yielded = false;
    }

    /// Run one cached text phase: yield at its start if prior prompt work exists, forward through `prefill_with`
    /// (which uses `hook` at its own chunk boundaries), then record the completed work.
    pub(super) fn prefill(&mut self, g: &mut GpuModel<'g>, tokens: &[u32]) -> anyhow::Result<Vec<f32>> {
        self.boundary(g)?;
        let logits = g.prefill_with_inner(tokens, &mut |s| self.hook(s))?;
        self.after_work();
        Ok(logits)
    }

    /// Run a cached prompt phase, taking context checkpoints at its chunk boundaries as `prefill_with_ckpt` does
    /// while preserving the prompt-scoped yields.
    pub(super) fn prefill_ckpt(&mut self, g: &mut GpuModel<'g>, tokens: &[u32], all: &[u32])
        -> anyhow::Result<Vec<f32>> {
        self.boundary(g)?;
        let logits = g.prefill_with_ckpt(tokens, Some(all), &mut |s| self.hook(s))?;
        self.after_work();
        Ok(logits)
    }

    /// Yield before the next image row when a batched forward or 64 single-row forwards ran since the last yield.
    pub(super) fn image_row_yield(&mut self, g: &mut GpuModel<'g>) -> anyhow::Result<()> {
        if self.image_since >= 64 { self.hook(g)?; }
        Ok(())
    }

    /// Record one image work unit: a batched forward yields before the next batch (the existing `since = 64`), while
    /// a single-row forward counts toward the 64-row threshold across spans.
    pub(super) fn image_work_done(&mut self, batched: bool, rows: usize) {
        self.after_work();
        if batched { self.image_since = 64; } else { self.image_since = self.image_since.saturating_add(rows); }
    }
}

impl GpuModel<'_> {
    /// Run `tokens` from the current position; returns the logits after the last one. Short prompts (and models
    /// loaded without a prefill chunk) go through the decode step.
    pub fn prefill(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<f32>> {
        self.ensure_expert_caches_available()?;
        self.check_stream_ready()?;
        if self.stream.is_some() {
            anyhow::ensure!(!tokens.is_empty() && tokens.len() <= self.ctx.saturating_sub(self.pos),
                "streamed dense prefill requires a nonempty prompt that fits the remaining context");
        }
        let slot = self.cur;
        let r = self.stream_operation(|model| {
            if model.kv_budget > 0 {
                model.kv_apply_request(slot, false).and_then(|()| model.prefill_inner(tokens))
            } else {
                model.prefill_inner(tokens)
            }
        });
        self.kv_clear_request(slot);
        r
    }

    fn prefill_inner(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<f32>> {
        let t0 = std::time::Instant::now();
        let fresh = self.pos == 0;
        if fresh { self.reset_shortlist(); }
        self.note_short_tokens(tokens);
        if self.prompt_cache_path.is_some() && fresh && tokens.len() > 1 {
            let (logits, reused) = self.prefill_cached_with_inner(tokens, 0, tokens.len() - 1, &mut |_| Ok(()))?;
            if reused > 0 {
                crate::say!(
                    "warm start: reused {reused}/{} prompt tokens from cache (TTFT {:.1} ms)",
                    tokens.len(),
                    t0.elapsed().as_secs_f64() * 1e3
                );
            }
            return Ok(logits);
        }
        let r = self.prefill_with_inner(tokens, &mut |_| Ok(()));
        let done = self.pf_end().and_then(|rest| if rest { self.adapt_experts() } else { Ok(()) });
        let r = r?;
        if let Err(e) = done {
            if self.stream.is_some() || self.ensure_expert_caches_available().is_err() { return Err(e); }
            crate::say!("prefill buffer: {e:#}; the reply runs with the buffer it has");
        }
        if fresh {
            self.ext_draft_sync_prompt(tokens)?;
        } else if self.tail().ext_draft.is_some() {
            self.tail_mut().ext_draft_pend.extend_from_slice(tokens);
        }
        if let Some(ng) = self.ngram.as_mut() { ng.begin(tokens); }
        Ok(r)
    }

    /// `prefill`, calling `between` between two chunks (`serve --parallel` decodes the other slots there; it may
    /// make another slot current, and the prompt's slot is made current again after it).
    pub fn prefill_with(&mut self, tokens: &[u32], between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>) -> anyhow::Result<Vec<f32>> {
        self.ensure_expert_caches_available()?;
        self.check_stream_ready()?;
        if self.stream.is_some() {
            anyhow::ensure!(!tokens.is_empty() && tokens.len() <= self.ctx.saturating_sub(self.pos),
                "streamed dense prefill requires a nonempty prompt that fits the remaining context");
        }
        let slot = self.cur;
        self.stream_operation(|model| {
            if model.kv_budget > 0 { model.kv_apply_request(slot, false)?; }
            model.prefill_with_inner(tokens, between)
        })
    }

    fn prefill_with_inner(&mut self, tokens: &[u32], between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>) -> anyhow::Result<Vec<f32>> {
        self.prefill_with_ckpt(tokens, None, between)
    }

    /// `prefill_with` on `tokens`, which are `prompt[from..]`. With `prompt` (the whole prompt the slot is prefilled
    /// with, from its current position on), a context checkpoint is taken at each chunk boundary whose position
    /// reaches `ck_next` (`checkpoint_due`), before the chunk runs.
    fn prefill_with_ckpt(&mut self, tokens: &[u32], prompt: Option<&[u32]>, between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>) -> anyhow::Result<Vec<f32>> {
        crate::serve::check_prefill()?;
        let short = |s: &mut Self| { let logits = s.step_all_inner(tokens)?; crate::term::prefilled(tokens.len()); Ok(logits) };
        if self.pf_missing() {
            if let Some((min, _)) = self.pf_chunk_bounds() {
                if let Err(e) = self.pf_set(min) { crate::say!("prefill buffer: {e:#}; the prompt goes through the decode step"); }
            }
        }
        let Some(chunk) = self.pf.as_ref().map(|p| p.chunk) else { return short(self) };
        if tokens.len() < self.short { return short(self); }
        if let Err(e) = self.pf_grow(tokens.len()) {
            let now = self.pf.as_ref().map_or(0, |p| p.chunk);
            crate::say!("prefill buffer: {e:#}; the prompt takes {now} tokens a pass");
        }
        if self.pf_missing() {
            if let Some((min, _)) = self.pf_chunk_bounds() {
                if let Err(e) = self.pf_set(min) { crate::say!("prefill buffer: {e:#}; the prompt goes through the decode step"); }
            }
            if self.pf_missing() { return short(self); }
        }
        let chunk = match self.pf_chunk_min() { 0 => chunk, c => c };
        anyhow::ensure!(self.pos + tokens.len() <= self.ctx, "context full ({} tokens; raise --ctx)", self.ctx);
        // The whole prompt's K/V at once, or a window when it does not fit (each chunk then makes its own room).
        self.kv_reserve(self.pos + tokens.len())?;
        // STRATA_PF_ADAPT=N: place the hot experts after every N-th chunk of a long prompt, not only after all of it,
        // so the later chunks run with the placement the first ones showed (0 = off, the default; untested on real hardware).
        let every = std::env::var("STRATA_PF_ADAPT").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
        let nchunks = tokens.len().div_ceil(chunk);
        // The n-gram (PLE) table is not preloaded, so each prompt reads its rows from the drive. Queue the whole
        // prompt's rows on a `Prefetch` thread, `PLE_AHEAD_BATCH` tokens a batch in order, so they arrive while the chunks run
        // instead of one page fault per row at the start of each chunk. STRATA_PLE_AHEAD=0 turns it off.
        let ple_pre = (self.ple_ring.is_some() && std::env::var("STRATA_PLE_AHEAD").map_or(true, |v| v != "0")).then(|| {
            let pre = crate::weights::Prefetch::start();
            for rs in self.m.ple_page_batches(self.ple_prev, tokens) {
                if rs.is_empty() { break; }
                pre.send(rs);
            }
            pre
        });
        if self.pipe_ok(every, nchunks) {
            self.prefill_pipelined(tokens, chunk)?;
        } else {
            for (i, ch) in tokens.chunks(chunk).enumerate() {
                if i > 0 {
                    // A chunk boundary, not the start of the call: the state there is the one the prompt resumed
                    // from or the one the end of the history saves. Taken before `between`, which may end the
                    // prefill early: the checkpoint of the last completed boundary stays for the next attempt.
                    if let Some(prompt) = prompt { self.checkpoint_due(prompt)?; }
                    crate::serve::check_prefill()?;
                    let cur = self.cur;
                    let result = between(self);
                    self.use_slot(cur);
                    result?;
                    crate::serve::check_prefill()?;
                }
                self.kv_room(ch.len())?;
                self.prefill_chunk(ch, None, None)?;
                crate::term::prefilled(ch.len());
                if every > 0 && (i + 1) % every == 0 && i + 1 < nchunks { self.adapt_experts()?; }
            }
        }
        drop(ple_pre);
        // The prompt's routing predicts the reply's: place its hot experts now instead of 64 per adapt during decode.
        self.adapt_experts()?;
        self.prefill_logits()
    }

    pub(super) fn prefill_logits(&mut self) -> anyhow::Result<Vec<f32>> {
        let s = self.tail();
        let (g, ne) = (&s.gpu, s.m.cfg.n_embd);
        let h = s.bufs["h"].addr();
        // `prefill_chunk` leaves the last hidden state in row 0 of `x`, as after `step` (the MTP draft reads it).
        match (&s.output_norm, &s.output_hc) {
            (Some(on), _) => g.rms_norm(s.x.addr(), 0, on.ptr, h, 0, ne, 1, s.m.cfg.eps)?,
            (None, Some(hr)) => s.hc_read(hr, s.x.addr(), 1, &s.hc_at(), None)?,
            _ => unreachable!(),
        }
        let h = s.dense_head(h, 1)?;
        g.gemv(s.output.as_ref().unwrap(), h, s.logits.addr())?;
        s.add_output_lora(h, 1, s.logits.addr())?;
        let logits = g.get::<f32>(&s.logits, 0, s.m.cfg.n_vocab)?;
        // Chunked prefill rotates the dense head in place, unlike decode.
        self.last_head = Some(("h", 0));
        Ok(logits)
    }

    /// Whether `prefill_with` may pipeline this prompt over the parts of a `--device` split: one request
    /// (`--parallel 1`, so `between` has no other slot to decode), a text prompt of two or more chunks, no
    /// `STRATA_PF_ADAPT`, no DFlash draft. `STRATA_PF_PIPE=0` turns it off.
    fn pipe_ok(&self, every: usize, nchunks: usize) -> bool {
        self.next.is_some() && nchunks > 1 && every == 0 && self.slots() == 1 && self.pf_mrope.is_none()
            && self.parts().all(|p| p.dflash.is_none() && p.pf.is_some())
            && std::env::var("STRATA_PF_PIPE").map_or(true, |v| v != "0")
    }

    /// Pipelined prefill over a `--device` split: each part runs on its own thread, and a part starts chunk k + 1
    /// as soon as it has handed chunk k to the next part, so the devices compute different chunks at the same time
    /// instead of taking turns. Each part reads only its own layers' state (KV, recurrent state) from the chunks
    /// before, and it takes the chunks in order, so the result is the same as the sequential loop's.
    fn prefill_pipelined(&mut self, tokens: &[u32], chunk: usize) -> anyhow::Result<()> {
        use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
        type Hand = (usize, HandOut);
        type Pool = Box<dyn crate::backend::SharedHost>;
        // Detach the parts after this one, so that each can be lent to its own thread; reattached below.
        let ro = self.rope_offset;
        let mut rest: Vec<Box<Self>> = Vec::new();
        let mut nx = self.next.take();
        while let Some(mut b) = nx { nx = b.next.take(); b.rope_offset = ro; rest.push(b); }
        let n = rest.len();
        // Two pinned hand-off buffers per hop, kept on the receiving part and reused (`STRATA_PF_PINNED=0`: Vecs).
        // A sender takes a free one from the hop's return channel, the receiver gives it back once its upload is done.
        let cap = self.pf.as_ref().unwrap().chunk * self.m.cfg.hc_n.max(1) * self.m.cfg.n_embd;
        let pinned = std::env::var("STRATA_PF_PINNED").map_or(true, |v| v != "0");
        let mut pools: Vec<(Option<SyncSender<Pool>>, Option<Receiver<Pool>>)> = Vec::with_capacity(n);
        for part in rest.iter_mut() {
            if part.hand.iter_mut().any(|b| b.f32s().len() < cap) { part.hand.clear(); }
            // A failed allocation falls back to Vecs for this hop: an early return here would lose the detached parts.
            while pinned && part.hand.len() < 2 {
                let Ok(Some(b)) = part.gpu.alloc_shared_host(cap) else { break };
                part.hand.push(b);
            }
            if part.hand.is_empty() { pools.push((None, None)); continue; }
            let (rtx, rrx) = sync_channel::<Pool>(part.hand.len());
            for b in part.hand.drain(..) { rtx.send(b).expect("hand-off pool"); }
            pools.push((Some(rtx), Some(rrx)));
        }
        // A sender: run the chunk, waiting first for a free buffer of the hop after it (when it has a pool).
        fn send_chunk<P: FnOnce(&mut HandOut) -> anyhow::Result<()>>(run: P, ci: usize, free: Option<&Receiver<Pool>>, tx: &SyncSender<Hand>)
                                                                     -> anyhow::Result<bool> {
            let tw = std::time::Instant::now();
            let mut out = HandOut { buf: free.and_then(|r| r.recv().ok()), ..Default::default() };
            pf_prof::add_wait(0.0, tw.elapsed().as_secs_f64());
            run(&mut out)?;
            let tw = std::time::Instant::now();
            let ok = tx.send((ci, out)).is_ok();
            pf_prof::add_wait(0.0, tw.elapsed().as_secs_f64());
            Ok(ok)
        }
        let mut leftovers: Vec<(usize, Receiver<Pool>)> = Vec::new();
        // A panic on this (the head's) thread must not skip the reattachment below: the server catches a request's
        // panic and keeps the model, which would be left without its later parts.
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| std::thread::scope(|sc| -> anyhow::Result<()> {
            let (mut txs, mut rxs) = (Vec::with_capacity(n), Vec::with_capacity(n));
            for _ in 0..n { let (tx, rx) = sync_channel::<Hand>(1); txs.push(Some(tx)); rxs.push(Some(rx)); }
            let head_tx = txs[0].take().unwrap();
            let mut frees: Vec<Option<Receiver<Pool>>> = pools.iter_mut().map(|p| p.1.take()).collect();
            let head_free = frees[0].take();
            let mut handles = Vec::with_capacity(n);
            for (i, part) in rest.iter_mut().enumerate() {
                let rx = rxs[i].take().unwrap();
                let tx = txs.get_mut(i + 1).and_then(Option::take);
                let back = pools[i].0.take();
                let free = frees.get_mut(i + 1).and_then(Option::take);
                handles.push(sc.spawn(move || -> anyhow::Result<Option<(usize, Receiver<Pool>)>> {
                    let mut rx = rx.into_iter();
                    loop {
                        let tw = std::time::Instant::now();
                        let Some((ci, mut hin)) = rx.next() else { break };
                        pf_prof::add_wait(tw.elapsed().as_secs_f64(), 0.0);
                        let ch = &tokens[ci * chunk..((ci + 1) * chunk).min(tokens.len())];
                        let pe = std::mem::take(&mut hin.pe);
                        let nrow = hin.n;
                        let xs: &[f32] = match hin.buf.as_mut() { Some(b) => &b.f32s()[..nrow], None => &hin.xs };
                        let go = match &tx {
                            Some(tx) => send_chunk(|out| part.prefill_chunk_to(ch, Some((xs, &pe)), None, Some(out)), ci, free.as_ref(), tx)?,
                            None => {
                                part.prefill_chunk_to(ch, Some((xs, &pe)), None, None)?;
                                // The upload from the buffer is asynchronous: done before the buffer goes back.
                                if hin.buf.is_some() { part.gpu.sync()?; }
                                crate::term::prefilled(ch.len());
                                true
                            }
                        };
                        // A part with a next part ends `prefill_chunk_to` with a blocking `dtoh` on the stream that ran
                        // the upload, so that upload is done here too; only the last part needed the `sync` above.
                        if let (Some(b), Some(back)) = (hin.buf.take(), &back) { let _ = back.send(b); }
                        if !go { break; }
                    }
                    Ok(free.map(|f| (i + 1, f)))
                }));
            }
            let mut r = Ok(());
            for (ci, ch) in tokens.chunks(chunk).enumerate() {
                // Close the input and drain already submitted chunks before reattaching the parts.
                if let Err(e) = crate::serve::check_prefill() { r = Err(e); break; }
                match send_chunk(|out| self.prefill_chunk_to(ch, None, None, Some(out)), ci, head_free.as_ref(), &head_tx) {
                    Err(e) => { r = Err(e); break; }
                    Ok(false) => break,
                    Ok(true) => {}
                }
            }
            drop(head_tx);
            if let Some(f) = head_free { leftovers.push((0, f)); }
            for h in handles {
                match h.join().unwrap_or_else(|_| Err(anyhow::anyhow!("prefill pipeline: a device thread panicked"))) {
                    Ok(f) => leftovers.extend(f),
                    Err(e) => if r.is_ok() { r = Err(e) },
                }
            }
            r
        })));
        // Every buffer is back in its hop's return channel (or lost with an error, then allocated again next time).
        for (i, rrx) in leftovers { rest[i].hand.extend(rrx.try_iter()); }
        let mut acc = None;
        for mut b in rest.into_iter().rev() { b.next = acc; acc = Some(b); }
        self.next = acc;
        res.unwrap_or_else(|p| std::panic::resume_unwind(p))
    }

    /// Image rows of a prompt in one batched forward, up to a chunk. Returns how many rows it ran: 0 when this model
    /// has no batched prefill for them, and never `ids`' last row (the caller takes that row's logits from
    /// `step_embed`).
    pub(super) fn prefill_image_rows(&mut self, embs: &[Vec<f32>], pos: &[[i32; 4]], ids: &[u32]) -> anyhow::Result<usize> {
        self.check_reload()?;
        let c = &self.m.cfg;
        let Some(chunk) = self.pf.as_ref().map(|p| p.chunk) else { return Ok(0) };
        if c.mrope_sections.is_none() { return Ok(0); }
        let min = self.pf_chunk_min();
        let chunk = if min == 0 { chunk } else { min.min(chunk) }.max(1);
        let n = embs.len().min(chunk).min(pos.len().saturating_sub(1));
        if n < 2 { return Ok(0); }
        let segs = crate::backend::mrope_segments(&pos[..n]);
        let first = segs.iter().flat_map(|&(a, ..)| pos[a].map(|p| [p, 0]).concat()).collect();
        anyhow::ensure!(self.pos + n <= self.ctx, "context full ({} tokens; raise --ctx)", self.ctx);
        self.kv_need(self.cur, self.pos + n)?;
        let emb: Vec<f32> = embs[..n].iter().flat_map(|x| x.repeat(c.hc_n.max(1))).collect();
        let pe: Vec<f32> = if self.ple_ring.is_some() {
            ids[..n].iter().flat_map(|&tk| self.m.ple_embed(&mut self.ple_prev, tk)).collect()
        } else {
            vec![]
        };
        self.pf_mrope = Some((segs, first));
        let r = self.prefill_chunk(&ids[..n], Some((&emb, &pe)), None);
        self.pf_mrope = None;
        r?;
        crate::term::prefilled(n);
        Ok(n)
    }

    /// `rope_neox` of `t` tokens' heads at `x` (`per` a token, `stride` floats apart). Image rows (`pf_mrope`) turn
    /// each M-RoPE section by its own position: in each segment a section that moves turns token by token, one that
    /// stays turns the segment's rows as one token.
    fn rope_chunk(&self, x: u64, stride: usize, t: usize, per: usize, rope: u64) -> anyhow::Result<()> {
        let c = &self.m.cfg;
        let (Some((segs, _)), Some(sec), Some(buf)) = (&self.pf_mrope, c.mrope_sections, &self.pf_mrope_buf) else {
            return self.gpu.rope_neox_with_params(x, stride, t * per, per, c.n_rot, rope, &c.rope);
        };
        crate::backend::rope_mrope_segments_with_params(&*self.gpu, x, stride, per, segs, buf.addr(), c.n_rot, &c.rope, sec)
    }

    /// A dense rotated file (`config::Hadamard::dense`): the head reads H(s·h), in place over `nr` rows at `h`.
    pub(super) fn dense_head(&self, h: u64, nr: usize) -> anyhow::Result<u64> {
        if let Some((s, r)) = self.hada.as_ref().zip(self.m.cfg.hadamard.as_ref()).filter(|(_, r)| r.dense) {
            self.gpu.hadamard(h, 0, s[0].addr(), 0, h, self.m.cfg.n_embd, r.block, nr)?;
        }
        Ok(h)
    }

    /// Move the hot missed experts into VRAM (all parts of a split model). A fully resident cache has no hot missed
    pub(super) fn adapt_experts(&mut self) -> anyhow::Result<()> {
        let (adapt, keep) = (self.adapt_every > 0, self.keep_decode_set);
        let mut p = Some(&mut *self);
        while let Some(q) = p {
            let big = q.pf_chunk() > q.pf_chunk_bounds().map_or(usize::MAX, |b| b.0);
            if let Some(cache) = q.cache.as_mut() {
                if adapt && !big && !cache.fully_resident() {
                    super::finish_cache_update(&*q.gpu, cache.settle(q.m, &*q.gpu, keep))?;
                }
            }
            p = q.next.as_deref_mut();
        }
        Ok(())
    }

    /// A fresh sequence: `prefill(tokens)` from position 0, reusing earlier work. The state after `tokens[..keep]` is
    /// saved; when the saved tokens are a prefix of the next call's `tokens[..keep]`, that call starts from them
    /// (KV past them is rewritten, the recurrent state is copied back). The state after `tokens[..sys]` (the system
    /// prompt, `sys <= keep`) is stashed in host memory: a call whose history does not extend the saved one but
    /// starts with the same system prompt starts from there. A saved state that a call replaces is parked in host
    /// memory (up to `cache_ram`), and a later call that continues it takes it back, so a side request with another
    /// prompt does not cost the main conversation its cache. With `--ctx-checkpoints`, the state is also checkpointed
    /// in host memory every `--checkpoint-min-step` tokens while the prompt is prefilled (at most that many per
    /// slot): a call that keeps only an earlier part of the prompt starts from the last checkpoint inside that part.
    /// Returns the logits and the tokens reused.
    pub fn prefill_cached(&mut self, tokens: &[u32], sys: usize, keep: usize) -> anyhow::Result<(Vec<f32>, usize)> {
        self.prefill_cached_with(tokens, sys, keep, &mut |_| Ok(()))
    }

    /// `prefill_cached` with `prefill_with`'s `between`.
    pub fn prefill_cached_with(&mut self, tokens: &[u32], sys: usize, keep: usize, between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>)
        -> anyhow::Result<(Vec<f32>, usize)> {
        self.check_stream_ready()?;
        let slot = self.cur;
        let r = self.stream_operation(|model| model.prefill_cached_body(tokens, sys, keep, between));
        self.kv_clear_request(slot);
        if r.is_err() { let _ = self.pf_end(); }
        r
    }

    fn prefill_cached_with_inner(&mut self, tokens: &[u32], sys: usize, keep: usize, between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>)
        -> anyhow::Result<(Vec<f32>, usize)> {
        let slot = self.cur;
        let r = self.prefill_cached_body(tokens, sys, keep, between);
        self.kv_clear_request(slot);
        if r.is_err() { let _ = self.pf_end(); }
        r
    }

    fn prefill_cached_body(&mut self, tokens: &[u32], sys: usize, keep: usize, between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>)
        -> anyhow::Result<(Vec<f32>, usize)> {
        self.ensure_expert_caches_available()?;
        anyhow::ensure!(sys <= keep && keep < tokens.len(), "prefill_cached: sys {sys}, keep {keep} of {} tokens", tokens.len());
        // A direct unified prefill call (outside the scheduler admission) still preflights the complete prompt
        // before cache selection; an admission already made by the serving path is reused as-is.
        let slot = self.cur;
        if self.kv_budget > 0 {
            let stale = self.kv_request.get(slot).and_then(Option::as_ref).is_some_and(|r| r.prompt != tokens.len());
            if stale { self.kv_clear_request(slot); }
            if stale || self.kv_request.get(slot).and_then(Option::as_ref).is_none() {
                self.kv_admit_request(slot, tokens.len())?;
            }
            self.kv_apply_request(slot, false)?;
        }
        self.drafts_back()?;
        self.reset_shortlist();
        self.note_short_tokens(tokens);
        let reused = if self.kv_budget > 0 { self.cache_begin_unified(tokens, keep)? } else { self.cache_begin(tokens, keep)? };
        crate::term::reused(reused);
        let mut py = PromptYield::new(between, slot);
        // A context checkpoint from the first multiple of the step past the position the prompt resumed from; the
        // ones before it are the slot's already (`cache_begin` keeps those it does not go past).
        self.ck_next = (reused / self.ck_step + 1) * self.ck_step;
        if sys > reused {
            py.prefill_ckpt(self, &tokens[reused..sys], tokens)?;
            self.stash(&tokens[..sys])?;
        }
        let from = reused.max(sys);
        if keep > from {
            py.prefill_ckpt(self, &tokens[from..keep], tokens)?;
            self.save_state()?;
            let scope = self.request_scope();
            (self.saved_ids, self.saved_scope) = (tokens[..keep].to_vec(), scope.clone());
            self.set_saved_scope_all(&scope);
            self.set_live_scope_all(&scope);
            // Under unified KV this is the admission path: park into RAM only, never serialise a multi-GB state to
            // the prompt-cache file here (issue #189). The file flush happens at generation completion.
            let r: anyhow::Result<()> = if self.kv_budget > 0 {
                self.sync_saved_to_prompt_cache_ram().map(|_| ())
            } else {
                self.sync_saved_to_prompt_cache()
            };
            if let Err(e) = r {
                crate::say!("warning: could not save prompt cache: {e:#}");
            }
        }
        let logits = py.prefill_ckpt(self, &tokens[keep..], tokens)?;
        let scope = self.request_scope();
        self.set_live_scope_all(&scope);
        // The chunked prefill leaves the last token's hidden row in row 0 of `x`; keep it for the first draft pass
        // (another slot's forward overwrites `x` under `--parallel`).
        if self.tail().mtp.is_some() { self.stash_draft_rows(0)?; }
        let resting = self.pf_end().unwrap_or_else(|e| { crate::say!("prefill buffer: {e:#}; the reply runs with the buffer it has"); false });
        if resting { if let Err(e) = self.adapt_experts() { crate::say!("prefill buffer: {e:#}; the experts stay where they are"); } }
        self.ext_draft_sync_prompt(tokens)?;
        if let Some(ng) = self.ngram.as_mut() { ng.begin(tokens); }
        self.reply_base = tokens.to_vec();
        Ok((logits, reused))
    }

    /// The start of `prefill_cached`: return to the longest state that `tokens[..keep]` continues — the saved one, the
    /// `sys` stash, a context checkpoint or a parked state — and return its length. The checkpoints past it go: this
    /// prompt rewrites their K/V rows.
    pub(super) fn cache_begin(&mut self, tokens: &[u32], keep: usize) -> anyhow::Result<usize> {
        self.poll_spill_completions();
        // The live sequence (the prompt plus the reply it generated) is the longest state the slot still holds.
        // Reuse it, cutting it back to the common prefix when the client's history is shorter or diverges at the
        // tail (a reply cut mid-token, an edited message). llama.cpp's slot cache reuses the common prefix the same
        // way; an image prompt's rows (shifted RoPE) are never reused for a text prompt.
        let live = self.reuse_live(tokens, keep)?;
        // A text prompt: positions are KV rows again (after an image prompt they were offset).
        self.rope_offset = 0;
        self.reply_base.clear();
        self.reply_mark = 0;
        // A slot whose K/V slid (`kv_reserve`) holds no prefix any prompt could reuse: it starts over.
        let win = self.windowed(self.cur);
        if win { self.reset()?; }
        let (hit, scope) = (self.saved_ids.len(), self.request_scope());
        let stashed = self.sys().filter(|c| c.scope == scope)
            .map_or(0, |c| if tokens[..keep].starts_with(&c.ids) { c.n() } else { 0 });
        let extends = hit > 0 && hit >= stashed && self.saved_scope == scope && tokens[..keep].starts_with(&self.saved_ids);
        let ckn = self.checkpoints.iter()
            .filter(|c| !c.sys && c.scope == scope && tokens[..keep].starts_with(&c.ids))
            .map(super::Checkpoint::n).max().unwrap_or(0);
        let local = if extends { hit.max(stashed).max(ckn) } else { stashed.max(ckn) };
        // The longest parked state this prompt continues, if it beats the saved one, the stash and the context
        // checkpoints. Only a state whose buffers this prompt's shape still fits: an image prompt leaves the head
        // aside, so a state parked with it is skipped, not dropped, and the text prompt that follows takes it back.
        // Scope keeps a state within its owner and conversation.
        let best = self.parked.best_prefix(&scope, &tokens[..keep], |p| self.parked_fits(p))
            .filter(|&(n, _)| n > local);
        if live > 0 && live >= stashed && live >= ckn && best.map_or(true, |(n, _)| n <= live)
            && (live > hit || !extends) {
            let reason = self.parked_miss_reason(&scope, tokens, keep);
            // The live tail continues the prompt, but a diverging saved prefix is about to be overwritten: keep it
            // in the bounded host-RAM pool for its own conversation (as the stash and divergence paths do).
            if !extends && hit > 0 { self.park()?; }
            self.checkpoints.retain(|c| c.n() <= live);
            self.note_parked_miss(reason);
            return Ok(live);
        }
        let reused = if let Some((n, handle)) = best {
            let copy = self.parked.get(handle).filter(|p| p.sys).map(|p| p.clone_entry());
            self.parked.touch(handle);
            self.unpark(handle)?;
            self.parked.record_hit();
            self.parked.record_restore();
            if let Some(c) = copy { self.insert_parked(c); }
            n
        } else if extends && hit >= stashed && hit >= ckn {
            let reason = self.parked_miss_reason(&scope, tokens, keep);
            self.restore_state()?;
            self.note_parked_miss(reason);
            hit
        } else if ckn > stashed {
            // The state the slot holds is parked for its own conversation (a kept reply too: the stash it sits on is
            // past this checkpoint and goes below), then the checkpoint's state is taken back.
            // Parking may drop the oldest checkpoints to fit `cache_ram`: the chosen one may have moved or gone, so
            // it is found again by its position, owner and tokens; without it the prompt goes on from the stash, or
            // starts over.
            self.park_conversation()?;
            match self.checkpoints.iter().position(|c| !c.sys && c.scope == scope && c.n() == ckn && tokens[..keep].starts_with(&c.ids)) {
                Some(i) => { self.restore_checkpoint(i)?; ckn }
                None if stashed > 0 => { self.unstash()?; stashed }
                None => { self.reset()?; 0 }
            }
        } else if stashed > 0 {
            // A shared prefix can also start a different conversation under the same owner. Keep the outgoing
            // state before overwriting its KV.
            let reason = self.parked_miss_reason(&scope, tokens, keep);
            self.park()?;
            self.unstash()?;
            self.note_parked_miss(reason);
            stashed
        } else {
            let reason = self.parked_miss_reason(&scope, tokens, keep);
            self.park_conversation()?;
            self.reset()?;
            self.note_parked_miss(reason);
            0
        };
        self.reply_kept = false;
        // The checkpoints (the stash among them) stay valid while their K/V entries do: this prompt rewrites them
        // only past `reused`. A parked state brings its own K/V, which may have been computed in other chunks
        // (`unpark` dropped them).
        self.checkpoints.retain(|c| c.n() <= reused);
        crate::detail!("cache_begin: reused {reused} of keep {keep}");
        Ok(reused)
    }

    /// `cache_begin` for `--kv-unified`: reuse the longest of the live sequence, the intact saved prefix and a
    /// matching bounded host-RAM `Parked` state (the L1 prefix cache). A divergence parks the outgoing saved prefix
    /// into that pool instead of dropping it, so a same-owner unscoped context can return without a synchronous
    /// multi-GB archive write (issue #189). `conversation_id` stays an optional namespace, never a requirement.
    fn cache_begin_unified(&mut self, tokens: &[u32], keep: usize) -> anyhow::Result<usize> {
        // A slot poisoned by a failed resize must be rebuilt before any parked-prefix lookup or KV planning:
        // `unpark_unified` calls `kv_need_plan`, which refuses an invalid slot before this entry's divergence
        // branch could reach `reset()` (issue #191). `reset()` rebuilds the slot at base capacity through
        // `kv_rebuild_baseline` and leaves the global parked pool intact, so a matching candidate below is still
        // usable (reset-then-unpark). A failure propagates with the slot still invalid and the candidate parked.
        self.recover_invalid_slot(self.cur)?;
        let shifted = self.rope_offset != 0;
        let scope = self.request_scope();
        // Verbose-only divergence facts, captured before `reuse_live` can rewind the live sequence. Nothing is
        // computed when verbosity is off, so the hot path is unchanged.
        let trace = if crate::term::verbose() {
            let live_ids = self.slot_tokens(self.cur);
            let (live_common, live_diff) = trace_common(&tokens[..keep], live_ids);
            let (saved_common, saved_diff) = trace_common(&tokens[..keep], &self.saved_ids);
            let stash = self.sys().filter(|c| c.scope == scope)
                .map_or(0, |c| if tokens[..keep].starts_with(&c.ids) { c.n() } else { 0 });
            let ck = self.checkpoints.iter()
                .filter(|c| !c.sys && c.scope == scope && tokens[..keep].starts_with(&c.ids))
                .map(super::Checkpoint::n).max().unwrap_or(0);
            let fp = trace_fingerprint(&tokens[..keep], live_diff.min(keep));
            Some((live_ids.len(), live_common, live_diff, self.saved_ids.len(), saved_common, saved_diff, stash, ck, self.rope_offset, fp))
        } else { None };
        let live = self.reuse_live(tokens, keep)?;
        self.rope_offset = 0;
        // As `cache_begin`: a new sequence starts a new reply, so a mark left by the previous one cannot match.
        self.reply_base.clear();
        self.reply_mark = 0;
        let hit = self.saved_ids.len();
        let extends = !shifted && hit > 0 && hit <= keep && hit <= self.kv_rows() && self.saved_pos == hit
            && self.saved_scope == scope && tokens[..keep].starts_with(&self.saved_ids);
        let stashed = self.sys().filter(|c| c.scope == scope)
            .map_or(0, |c| if tokens[..keep].starts_with(&c.ids) { c.n() } else { 0 });
        let ckn = self.checkpoints.iter()
            .filter(|c| !c.sys && c.scope == scope && tokens[..keep].starts_with(&c.ids))
            .map(super::Checkpoint::n).max().unwrap_or(0);
        let local = if extends { hit.max(stashed).max(ckn) } else { stashed.max(ckn) };
        // The pool is global, not attached to a slot: score a parked hit here rather than adding the same score to
        // every slot. A parked state is a hit only for the same scope, an exact saved-token prefix, buffers that fit,
        // and a feasible exact growth plan (checked in `unpark_unified` before anything is removed or reclaimed).
        let best = self.best_parked_prefix(scope.owner, scope.conversation.as_deref(), tokens, keep)
            .filter(|&(n, _)| n > live && n > local);
        if let Some((live_len, live_common, live_diff, saved_len, saved_common, saved_diff, stash, ck, rope, fp)) = trace {
            crate::detail!("cache_begin_unified trace: keep={keep} live={live_len} live_common={live_common} live_diff={live_diff} saved={saved_len} saved_common={saved_common} saved_diff={saved_diff} stash={stash} ck={ck} best_parked={} shifted={shifted} rope={rope} fp={fp:x}", best.map_or(0, |(n, _)| n));
        }
        if let Some((n, handle)) = best {
            crate::detail!("cache_begin_unified: unparking {n} tokens from the RAM prefix pool");
            let reused = self.unpark_unified(handle)?;
            self.parked.record_hit();
            self.parked.record_restore();
            return Ok(reused);
        }
        // The live sequence may be longer than the saved prefix (the reply decoded after the prompt boundary): keep
        // it when it continues the prompt, even if the saved prefix alone would be shorter. A prompt that does not
        // extend the saved prefix will overwrite it at the end of this prefill, so park it in RAM first.
        if live > 0 && live >= local && (live > hit || !extends) {
            let reason = self.parked_miss_reason(&scope, tokens, keep);
            if !extends && hit > 0 { let _ = self.park_ram()?; }
            self.note_parked_miss(reason);
            self.checkpoints.retain(|c| c.n() <= live);
            return Ok(live);
        }
        if extends && hit >= stashed && hit >= ckn {
            let reason = self.parked_miss_reason(&scope, tokens, keep);
            self.restore_state()?;
            self.note_parked_miss(reason);
            self.checkpoints.retain(|c| c.n() <= hit);
            return Ok(hit);
        }
        if ckn > stashed {
            // Restore the context checkpoint whose K/V rows are still in this slot; the outgoing state is parked
            // into RAM first (never synchronously serialised to disk on the unified admission path).
            let reason = self.parked_miss_reason(&scope, tokens, keep);
            if !self.reply_on_stash() { let _ = self.park_ram()?; }
            let found = self.checkpoints.iter().position(|c| !c.sys && c.scope == scope && c.n() == ckn
                && tokens[..keep].starts_with(&c.ids));
            if let Some(i) = found {
                self.restore_checkpoint(i)?;
                self.note_parked_miss(reason);
                self.checkpoints.retain(|c| c.n() <= ckn);
                return Ok(ckn);
            }
        }
        if stashed > 0 {
            let reason = self.parked_miss_reason(&scope, tokens, keep);
            if !self.reply_on_stash() { let _ = self.park_ram()?; }
            self.unstash()?;
            self.note_parked_miss(reason);
            self.checkpoints.retain(|c| c.n() <= stashed);
            return Ok(stashed);
        }
        // Divergence: keep the outgoing prefix in the bounded RAM pool so the conversation can be restored
        // later. The synchronous archive write on the admission path is skipped under a unified budget; explicit
        // checkpoints and graceful-shutdown saves still write to disk.
        let reason = self.parked_miss_reason(&scope, tokens, keep);
        if self.reply_on_stash() { self.unstash()?; }
        let _ = self.park_ram()?;
        self.reset()?;
        self.note_parked_miss(reason);
        Ok(0)
    }

    /// The longest reusable prefix of the current slot's live sequence (see `GpuModel::slot_live_match`). When it is
    /// shorter than the live sequence, cut the sequence back first: the KV rows past it are overwritten by the prefill.
    fn reuse_live(&mut self, tokens: &[u32], keep: usize) -> anyhow::Result<usize> {
        // The live history may only be reused by the scope that installed it (owner, conversation and control-vector
        // setting), even when the token prefix matches.
        let scope = self.request_scope();
        if self.live_scope != scope || self.live_blocked { return Ok(0); }
        let common = self.slot_live_match(self.cur, tokens, keep);
        if common == 0 || common >= self.history.len() { return Ok(common); }
        if self.live_rewind_safe() {
            self.rewind_live(common);
        } else {
            // The last verify's DeltaNet snapshots restore the state at `snap_start` and replay up to `common`.
            let keep_n = common - self.snap_start;
            self.rollback(self.snap_start, keep_n)?;
            self.reset_draft_head(common);
        }
        Ok(common)
    }

    /// Keep row `row` of the tail prefill slab, the last prompt token of `slot` in the chunk that just ran, as the
    /// slot's first MTP draft row: the shared slab and `x` are overwritten by the next chunk or another slot.
    fn stash_prefill_row(&mut self, slot: usize, row: usize) -> anyhow::Result<()> {
        let d = self.row_width();
        let t = self.tail_mut();
        let Some(pf) = t.pf.as_ref() else { return Ok(()) };
        let Some(h) = t.mtp.as_mut() else { return Ok(()) };
        let (dst, n) = if slot == h.cur { (&mut h.rows, &mut h.nrows) }
            else if let Some(q) = h.slots.get_mut(slot) { (&mut q.rows, &mut q.nrows) }
            else { return Ok(()) };
        t.gpu.dtod(&pf.slab, 4 * row * d, dst, 0, 4 * d)?;
        *n = 1;
        Ok(())
    }

    /// `prefill_cached` for several slots in shared forwards (models with `batch_cap`): `jobs` holds (slot, owner,
    /// conversation, tokens, sys, keep) for distinct slots, each prompt within the context. The rows of all prompts go
    /// through the batched forward in job order; `between` runs between two forwards (it may make another slot current,
    /// and an unshifted slot is made current again after it). Returns one result per job (in job order): the logits and
    /// tokens reused for an accepted job, or its own error for an admission/resize failure. On a batch-wide error the
    /// jobs' slots are reset (as before); a per-job admission failure leaves the healthy jobs/contexts untouched.
    pub fn prefill_slots(&mut self, jobs: &[(usize, u64, Option<&str>, &[u32], usize, usize)], between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>)
        -> anyhow::Result<Vec<anyhow::Result<(Vec<f32>, usize)>>> {
        self.prefill_slots_cancellable(jobs, between, &|_| false)
    }

    /// The callback takes the job index. A dropped client loses only its own slot,
    /// even when the same forward also contains the end of another prompt.
    pub fn prefill_slots_cancellable(&mut self, jobs: &[(usize, u64, Option<&str>, &[u32], usize, usize)],
        between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>, cancelled: &dyn Fn(usize) -> bool)
        -> anyhow::Result<Vec<anyhow::Result<(Vec<f32>, usize)>>> {
        let r = self.prefill_slots_run(jobs, between, cancelled);
        for j in jobs { self.kv_clear_request(j.0); }
        match r {
            Ok(v) => Ok(v),
            Err(e) => {
                for j in jobs { self.use_slot(j.0); self.reset()?; }
                Err(e)
            }
        }
    }

    fn prefill_slots_run(&mut self, jobs: &[(usize, u64, Option<&str>, &[u32], usize, usize)],
        between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>, cancelled: &dyn Fn(usize) -> bool)
        -> anyhow::Result<Vec<anyhow::Result<(Vec<f32>, usize)>>> {
        self.ensure_expert_caches_available()?;
        use crate::backend::ATT_SPLITS;
        let (cap, max) = (self.batch_cap(), self.bt.as_ref().map_or(0, |b| b.rows));
        anyhow::ensure!((1..=cap).contains(&jobs.len()), "prefill_slots: {} prompts, {cap} at most", jobs.len());
        for &(_, _, _, tokens, sys, keep) in jobs {
            anyhow::ensure!(sys <= keep && keep < tokens.len() && tokens.len() <= self.ctx, "prefill_slots: sys {sys}, keep {keep} of {} tokens", tokens.len());
        }
        let dense = self.bt.as_ref().is_some_and(|b| b.dense);
        // Rows of three phases: up to `sys`, up to `keep`, the rest. A model without recurrent state runs them as one
        // (a saved state is a position, and the forwards write its KV); else a phase's forwards end where the
        // states of its prompts are stashed or saved. A job whose admission/resize setup fails gets its own error and
        // takes no part in the shared forwards, leaving the healthy co-batched jobs and their slots untouched.
        let (mut phases, mut reused) = ([vec![], vec![], vec![]], vec![]);
        let mut next = vec![usize::MAX; jobs.len()];
        let mut results: Vec<Option<anyhow::Result<(Vec<f32>, usize)>>> = (0..jobs.len()).map(|_| None).collect();
        let mut admitted: Vec<usize> = Vec::with_capacity(jobs.len());
        for (ji, &(sl, owner, conversation, tokens, sys, keep)) in jobs.iter().enumerate() {
            self.use_slot(sl);
            let setup = (|| -> anyhow::Result<usize> {
                // `kv_need` calls `kv_need_plan`, which refuses an invalid slot before `cache_begin_unified` (and its
                // recovery) runs. Rebuild the poisoned slot at the same prefill boundary as the single-admission path
                // (issue #191); a healthy slot is a no-op.
                self.recover_invalid_slot(sl)?;
                if self.kv_budget > 0 {
                    if self.kv_request.get(sl).and_then(Option::as_ref).is_none() {
                        self.kv_admit_request(sl, tokens.len())?;
                    }
                    self.kv_apply_request(sl, false)?;
                } else {
                    self.kv_need(sl, tokens.len())?;
                }
                self.owner = owner;
                self.conversation = conversation.map(str::to_string);
                let n = if self.kv_budget > 0 { self.cache_begin_unified(tokens, keep)? } else { self.cache_begin(tokens, keep)? };
                // Its next context checkpoint: the first multiple of the step past the position it resumed from.
                next[ji] = if self.ck_max > 0 { (n / self.ck_step + 1) * self.ck_step } else { usize::MAX };
                let scope = self.request_scope();
                if dense {
                    if sys > n { self.pos = sys; self.stash(&tokens[..sys])?; }
                    if keep > n.max(sys) {
                        self.pos = keep;
                        self.save_state()?;
                        (self.saved_ids, self.saved_scope) = (tokens[..keep].to_vec(), scope.clone());
                        self.set_saved_scope_all(&scope);
                    }
                }
                self.set_live_scope_all(&scope);
                self.pos = n;
                Ok(n)
            })();
            let n = match setup {
                Ok(n) => n,
                Err(e) => {
                    self.kv_clear_request(sl);
                    results[ji] = Some(Err(e));
                    continue;
                }
            };
            let cut = if dense { [n, n, n] } else { [n, sys.max(n), keep.max(n)] };
            for (ph, w) in phases.iter_mut().zip([cut[0]..cut[1], cut[1]..cut[2], cut[2]..tokens.len()]) {
                ph.extend(w.map(|i| (sl, tokens[i], i + 1 == tokens.len())));
            }
            reused.push((ji, n));
            admitted.push(ji);
        }
        if admitted.is_empty() {
            return Ok(results.into_iter().map(|r| r.expect("every job was resolved")).collect());
        }
        // A failed last setup may have left its slot current: make an admitted job's slot current before the phases.
        self.use_slot(jobs[*admitted.last().unwrap()].0);
        // The attention partials hold `cap` rows at ATT_SPLITS splits; short prompts need fewer splits a row.
        let splits = admitted.iter().map(|&ji| jobs[ji].3.len()).max().unwrap().div_ceil(256).clamp(1, ATT_SPLITS);
        let mut out = vec![None; self.slots()];
        let mut dropped = vec![false; self.slots()];
        let mut filtered = Vec::new();
        let mut first = true;
        for (p, rows) in phases.iter().enumerate() {
            for ch in rows.chunks(max.min(cap * ATT_SPLITS / splits)) {
                for (i, job) in jobs.iter().enumerate() { dropped[job.0] |= cancelled(i); }
                let ch = if ch.iter().any(|r| dropped[r.0]) {
                    filtered.clear();
                    filtered.extend(ch.iter().copied().filter(|r| !dropped[r.0]));
                    if filtered.is_empty() { continue; }
                    &filtered[..]
                } else { ch };
                if !first {
                    let cur = self.cur;
                    let r = between(self);
                    self.use_slot(cur);
                    r?;
                }
                first = false;
                let logits = self.batch_rows(ch, false)?;
                // Each slot's last prompt row stays in the tail slab only until the next `batch_rows` overwrites it:
                // keep it for the slot's first MTP draft pass (`--parallel` interleaves the slots).
                for (r, &(sl, _, last)) in ch.iter().enumerate() {
                    if last { self.stash_prefill_row(sl, r)?; }
                }
                for (row, (_, l)) in ch.iter().filter(|r| r.2).zip(logits) { out[row.0] = Some(l); }
                if self.ck_max > 0 {
                    // Each prompt whose position passed its next checkpoint in this forward gets it, on its own slot,
                    // as `prefill_cached` does at a chunk boundary; not at `sys` or `keep`, where the phase's stash or
                    // save follows.
                    let cur = self.cur;
                    for (j, &(sl, owner, conversation, tokens, sys, keep)) in jobs.iter().enumerate() {
                        if !ch.iter().any(|r| r.0 == sl) { continue; }
                        let pos = self.slot_position(sl);
                        if pos < next[j] || pos == sys || pos == keep { continue; }
                        next[j] = (pos / self.ck_step + 1) * self.ck_step;
                        self.use_slot(sl);
                        self.owner = owner;
                        self.conversation = conversation.map(str::to_string);
                        self.checkpoint(&tokens[..pos])?;
                    }
                    self.use_slot(cur);
                }
            }
            if rows.is_empty() || p == 2 { continue; }
            for &ji in &admitted {
                let &(sl, owner, conversation, tokens, sys, keep) = &jobs[ji];
                let at = if p == 0 { sys } else { keep };
                if dropped[sl] || !rows.iter().any(|r| r.0 == sl) { continue; }
                self.use_slot(sl);
                self.owner = owner;
                self.conversation = conversation.map(str::to_string);
                anyhow::ensure!(self.pos == at, "prefill_slots: slot {sl} at {} after phase {p}, not {at}", self.pos);
                if p == 0 { self.stash(&tokens[..sys])?; } else {
                    self.save_state()?;
                    let scope = self.request_scope();
                    (self.saved_ids, self.saved_scope) = (tokens[..keep].to_vec(), scope.clone());
                    self.set_saved_scope_all(&scope);
                }
            }
        }
        // The live sequence each slot now holds belongs to the scope of the job that prefilled it.
        // A cancelled job is reset below and keeps no scope.
        for &ji in &admitted {
            let &(sl, owner, conversation, _, _, _) = &jobs[ji];
            if dropped[sl] { continue; }
            self.use_slot(sl);
            self.owner = owner;
            self.conversation = conversation.map(str::to_string);
            let scope = self.request_scope();
            self.set_live_scope_all(&scope);
        }
        // Seed each slot's ngram drafter with its prompt, as `prefill_cached_with` does for a lone request. Without
        // this the batched path (two or more prompts admitted together) leaves every drafter empty, so the hybrid
        // speculative path falls back to MTP only.
        for &ji in &admitted {
            let &(sl, _, _, tokens, _, _) = &jobs[ji];
            if dropped[sl] { continue; }
            self.use_slot(sl);
            if let Some(ng) = self.ngram.as_mut() { ng.begin(tokens); }
        }
        for &(ji, n) in &reused {
            let sl = jobs[ji].0;
            if dropped[sl] {
                // Dense slots register their saved prefix before the first forward.
                // Discard it because its KV rows may never have been written.
                self.use_slot(sl);
                self.reset()?;
                results[ji] = Some(Err(crate::serve::ClientGone.into()));
            } else {
                let l = out[sl].take().context("missing prompt logits")?;
                results[ji] = Some(Ok((l, n)));
            }
        }
        Ok(results.into_iter().map(|r| r.expect("every job was resolved")).collect())
    }

    fn step_all_inner(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<f32>> {
        let mut logits = Vec::new();
        // Hyper-connection / mHC models: TMAX tokens per forward (prompts too short for the chunked GEMM prefill).
        if self.m.cfg.hc_n > 0 || self.m.cfg.mhc_streams > 0 {
            // The draft head's entry for a token pairs it with the stack of the token before: row 0 of `x` at the
            // start (as below), then the rows of the chunk.
            let mut last = 0;
            for ch in tokens.chunks(self.tmax()) {
                crate::serve::check_prefill()?;
                let fill = self.mtp_synced();
                if fill && self.pos > 0 { let r = self.row_ptr(last); self.mtp_run(&ch[..1], r, false)?; }
                logits = self.verify(ch)?.pop().unwrap();
                if fill && ch.len() > 1 { let r = self.row_ptr(0); self.mtp_run(&ch[1..], r, false)?; }
                last = ch.len() - 1;
            }
            return Ok(logits);
        }
        for &t in tokens {
            crate::serve::check_prefill()?;
            // The draft head's entry for `t` pairs it with the hidden state of the token before (row 0 of `x`).
            if self.pos > 0 && self.mtp_synced() { let r = self.row_ptr(0); self.mtp_run(&[t], r, false)?; }
            logits = self.step(t)?;
        }
        Ok(logits)
    }

    /// `input`: the hidden rows and PLE input from the part before (None: embed `toks`).
    /// `rows`: the chunk is a step of a batch (`batch_rows` on a model with recurrent layers or experts): per row its
    /// slot, and the attention splits. Row r runs at the position in `Batch::step` on its own slot's state, the KV
    /// through `Batch::kvt`; the hidden rows are left in the slab, and no position moves.
    fn prefill_chunk(&mut self, toks: &[u32], input: Option<(&[f32], &[f32])>, rows: Option<(&[usize], usize)>) -> anyhow::Result<()> {
        self.prefill_chunk_to(toks, input, rows, None)
    }

    /// `prefill_chunk` on this part only. With `out`, the hidden rows and PLE input this part leaves for the next
    /// part are returned there instead of being handed to `next` (the pipelined prefill hands them on itself).
    pub(super) fn prefill_chunk_to(&mut self, toks: &[u32], input: Option<(&[f32], &[f32])>, rows: Option<(&[usize], usize)>,
                        out: Option<&mut HandOut>) -> anyhow::Result<()> {
        self.ensure_expert_caches_available()?;
        let chunk = match self.pf.as_ref() { Some(p) => p.chunk, None => anyhow::bail!("prefill pass without a prefill buffer") };
        anyhow::ensure!(toks.len() <= chunk, "prefill pass of {} tokens into a buffer of {chunk}", toks.len());
        let tl0 = std::time::Instant::now();
        self.dflash_commit_ctx()?;
        // A prefill moves the sequence past its last verify: the snapshots no longer describe the current tail.
        self.snap_nt = 0;
        // Paged KV: this chunk's placement (the written cells' pages resident for every layer, victims written back,
        // saved pages reloaded); each Attn layer's attended pages stream + its table uploads in its branch below
        // (a QSA layer's selection is not known until its turn). Image/batch rows keep contiguous caches (the runtime
        // is single-sequence). Before the self borrows below; its sync lands the previous chunk's attention (a ring
        // slot must not refill while it reads).
        let (pos0, nt0) = (self.pos, toks.len());
        let kv_prof = std::env::var_os("STRATA_KV_PROF").is_some() && self.kvrt.is_some();
        let mut stream_ms = 0.0f64;
        if self.kvrt.is_some() {
            anyhow::ensure!(rows.is_none(), "paged KV: image/batch-row prefill is not supported yet");
            let t0 = std::time::Instant::now();
            let hpos = self.mtp.as_ref().filter(|_| self.kv_pl.get(self.m.cfg.n_layer).is_some_and(|x| x.is_some())).map(|h| h.pos);
            let place0 = hpos.map_or(pos0, |hp| hp.min(pos0));
            self.kv_stream_ubatch(place0, pos0 + nt0 - place0)?;
            stream_ms = t0.elapsed().as_secs_f64() * 1e3;
        }
        let t_compute = std::time::Instant::now();
        if let Some((_, first)) = &self.pf_mrope {
            if self.pf_mrope_buf.is_none() { self.pf_mrope_buf = Some(self.gpu.zeros::<i32>(8 * self.pf_rows_max())?); }
            self.gpu.put(first, self.pf_mrope_buf.as_ref().unwrap(), 0)?;
        }
        // Missed experts are read from the mapped weights in the order the staging copies take them.
        let pre = (self.cache.is_some() && !(crate::weights::fits_ram() && crate::weights::preloaded())).then(Prefetch::start);
        let anon = pre.as_ref().map(|_| self.m.w.g.anon_spans()).unwrap_or_default();
        let tl1 = std::time::Instant::now();
        let owned: (Vec<f32>, Vec<f32>);
        let (emb, pe): (&[f32], &[f32]) = match input {
            Some(v) => v,
            None => {
                let hcn = self.m.cfg.hc_n.max(1);
                // Rows dequantized (and un-rotated) on the rayon pool: one thread took ~300 ms a 4096-token chunk on
                // the head part, outside its GPU work, and set the whole pipeline's pace.
                let (m, ne) = (&self.m, self.m.cfg.n_embd);
                // Upstream's evolved parallel n-gram (PLE) row read; our old ple_rows/ple_read loop is already
                // upstream in this form (fd8db310). Keep it, together with the fork's in-place `w.row` fast path
                // for models without hyper-connections, PLE input or a dense Hadamard rotation.
                let pe = if self.ple_ring.is_some() { m.ple_batch(&mut self.ple_prev, toks) } else { Vec::new() };
                // The token rows dequantize independently: spread them over the rayon pool when the model has no
                // hyper-connection stack, PLE input or dense Hadamard rotation (that one is applied by `embed_into`).
                // The rows are written in token order, so the output is bit-identical to the `embed_into` path.
                let dense = self.m.cfg.hadamard.as_ref().is_some_and(|r| r.dense);
                if hcn == 1 && pe.is_empty() && !dense {
                    let w = self.m.w.get("token_embd.weight")?;
                    let nv = self.m.cfg.n_vocab;
                    let mut emb = vec![0f32; toks.len() * ne];
                    emb.par_chunks_mut(ne).zip(toks.par_iter()).for_each(|(dst, &tk)| {
                        w.row((tk as usize).min(nv.saturating_sub(1)), dst);
                    });
                    // Upstream's RPC workers rewrite embedding rows, so the hook runs on this path too.
                    for r in &mut self.rpc { r.prefill(self.pos, toks, &mut emb)?; }
                    owned = (emb, pe);
                } else {
                    let mut e = vec![0f32; toks.len() * ne * hcn];
                    e.par_chunks_mut(ne * hcn).zip(toks.par_iter()).for_each(|(o, &tk)| {
                        let (first, rest) = o.split_at_mut(ne);
                        m.embed_into(tk, first);
                        for h in rest.chunks_mut(ne) { h.copy_from_slice(first); }
                    });
                    for r in &mut self.rpc { r.prefill(self.pos, toks, &mut e)?; }
                    owned = (e, pe);
                }
                (&owned.0, &owned.1)
            }
        };
        let c = &self.m.cfg;
        let pf = self.pf.as_ref().unwrap();
        let (g, mut t, n, eps, ne) = (&self.gpu, toks.len(), pf.chunk, c.eps, c.n_embd);
        let d = c.hc_n.max(1) * ne;
        let tl2 = std::time::Instant::now();
        let mut pp = Pp::new(&**g)?;
        pf_prof::lead((tl1 - tl0).as_secs_f64(), (tl2 - tl1).as_secs_f64());
        let pos0 = self.pos;
        g.put(emb, &pf.slab, 0)?;
        if !pe.is_empty() { g.put(pe, &pf.slab, pf.lay.emb)?; }
        g.put(&[self.kv_row(self.pos) as i32, 0], &self.step_buf, 0)?;
        g.put(&[self.pos as i32 + self.rope_offset, 0], &self.rope_buf, 0)?;
        let mut step = self.step_buf.addr();
        let mut rope = self.rope_buf.addr();
        if rows.is_some() { step = self.bt.as_ref().unwrap().step.addr(); }
        pp.mark(&**g, pf_prof::IN)?;
        let base = pf.slab.addr();
        let at = |o: usize| base + 4 * o as u64;
        let l = &pf.lay;
        let (x, h) = (at(0), at(l.h));
        let ple_rows = pf.ple_rows;
        let ha = HcAt { xn: at(l.xn), xnq: 0, lo: at(l.lo), hg: at(l.hg), inj: at(l.inj), h, hq: 0, emb: at(l.emb), pk: at(l.pk), pq: at(l.pq), pg: at(l.pg),
                        pn: at(l.pn), pv: at(l.pv), gemm: true };
        // The end-of-FFN stream write (`out`, `clear`) is deferred into the next layer's pre-attention `hc_read`, which
        // runs it fused with that layer's norm (`hc_write_norm`); every other reader of `x` flushes it first.
        let mut hc_pending: Option<(u64, bool)> = None;
        macro_rules! flush_hc {
            () => {
                if let Some((out, clear)) = hc_pending.take() {
                    g.hc_write(x, out, ha.inj, ne, c.hc_n, t, clear)?;
                }
            };
        }
        let (dk, nk, nv) = (c.ssm_d_state, c.ssm_n_group, c.ssm_dt_rank);
        let (dv, channels) = (c.ssm_dv(), c.ssm_d_inner + 2 * nk * dk);
        let (hd, nh, nkv) = (c.head_dim, c.n_head, c.n_head_kv);
        let kv = nkv * hd;
        // QSA gather is selected per eligible prompt position. CUDA exposes an explicit threshold opt-in and an
        // `auto` mode resolved against this model's QSA top-k; HIP retains its existing STRATA_QSA_GATHER/default
        // policy; Vulkan is opt-in through STRATA_VK_QSA_GATHER.
        let mut gather_layers = 0;
        let gather = self.gpu.qsa_gather_min(self.m.cfg.idx_top_k).is_some_and(|n| self.pos + t >= n)
            && self.kv_window().0 == 0;  // the gather kernel has no window: a windowed slot takes the mask path
        // The draft head runs as one more layer on the chunk while it is in step with the main model.
        // Skip during M-RoPE image chunks (matching `step_embed`, which does not feed placeholder tokens to MTP).
        let fill = self.mtp_synced() && self.pf_mrope.is_none();
        let is_eagle = self.mtp.as_ref().is_some_and(|mh| mh.eagle.is_some());
        // STRATA_MTP_FILL_STEP=1: fill a hyper-connection head after the chunk, TMAX rows a time (the old way; to compare).
        let hc_step = c.hc_n > 0 && std::env::var("STRATA_MTP_FILL_STEP").is_ok_and(|v| v == "1");
        let mtp = self.mtp.as_ref().filter(|mh| fill && mh.eagle.is_none() && !hc_step);
        // STRATA_NAN_TRACE[=N]: from position N (default 0), one line per layer with the largest magnitude of each intermediate buffer, and the first
        // row of one holding a non-finite value. Each probe waits for the GPU: diagnostic runs only.
        let trace = std::env::var("STRATA_NAN_TRACE").is_ok_and(|v| self.pos >= v.parse::<usize>().unwrap_or(0));
        let mut tr = String::new();
        let probe = |tr: &mut String, what: &str, b: &Buf, o: u64, w: usize, rows: usize| -> anyhow::Result<()> {
            if !trace { return Ok(()); }
            let v: Vec<f32> = g.get(b, ((o - b.addr()) / 4) as usize, rows * w)?;
            let max = v.iter().filter(|a| a.is_finite()).fold(0f32, |m, a| m.max(a.abs()));
            tr.push_str(&format!(" {what} {max:.2e}"));
            if let Some(i) = v.iter().position(|a| !a.is_finite()) { tr.push_str(&format!(" (non-finite row {})", i / w)); }
            Ok(())
        };
        // A dense rotated file (`config::Hadamard::dense`): the matrices that read h read its rotation (`hm`, region
        // hr), except ssm_beta and ssm_alpha; the attention and ssm_out outputs and the SwiGLU output are rotated
        // before their matrices. SAME_X never spans h and hr. Set per block in the loop: the MTP draft block (il =
        // n_layer) is stored plain (`config::Hadamard::from_gguf`).
        let file_dense = self.hada.as_ref().zip(c.hadamard.as_ref()).filter(|(_, r)| r.dense);
        let cpu_enabled = c.hadamard.is_none() && (rows.is_some() || self.m.w.g.moe.prefill_cpu);
        let fixed_cpu_frac = self.m.w.g.moe.cpu_frac
            .filter(|v| v.is_finite()).map(|v| v.clamp(0.0, 1.0));
        let early_enabled = self.stream.is_none() && rows.is_none() && g.beside_overlaps() && g.copy_beside_overlaps();
        let mut early_utilization = 1.0f64;
        let mut ahead = None;
        let mut pending_timing: Option<(Box<dyn crate::backend::DeviceTimer>, std::time::Duration)> = None;
        let model = self.m;
        let plan_early = |cache: &ExpertCache, il: usize, t: usize, frac: f64, utilization: f64, predicted: bool| {
            if !early_enabled || il >= c.n_layer || t * c.n_expert_used < 4 * c.n_expert {
                return Vec::new();
            }
            if cache.layer(il).is_none() { return Vec::new(); }
            let mut cold: Vec<_> = if predicted { cache.cold_experts(il) }
                else { (0..c.n_expert).filter(|&e| cache.slot(il, e) < 0).collect() };
            let window = STAGE_EARLY.map_or(pf.groups * STAGE, |n| early_window(n, t).min(pf.groups * STAGE)) as f64 * utilization;
            let gpu_share = cold.len() - (cold.len() as f64 * frac).round() as usize;
            cold.truncate(gpu_share.min(window.round() as usize));
            cold.sort_unstable();
            cold
        };
        // Returns a copy mark per staged group when `STRATA_STAGE_EARLY` is set: the step that reads group j waits for
        // mark j only, so the resident experts' GEMMs start while the later groups still copy.
        let stage_early = |cache: &ExpertCache, il, experts: &[usize]| -> anyhow::Result<Vec<usize>> {
            let mut marks = Vec::new();
            let Some(lx) = cache.layer(il).filter(|_| !experts.is_empty()) else { return Ok(marks); };
            g.copy_beside(&mut || {
                for (j, grp) in experts.chunks(STAGE).enumerate() {
                    for (name, mat) in MATS.iter().zip(&lx.mats) {
                        let w = model.w.layer(il, name)?;
                        let mut i = 0;
                        for run in grp.chunk_by(|a, b| *b == a + 1) {
                            let slice = &w.data[run[0] * mat.bytes..(run[0] + run.len()) * mat.bytes];
                            let (buf, o) = pf.section(j);
                            g.htod(slice, buf, o + STAGE * mat.off + i * mat.bytes)?;
                            crate::weights::cold(slice);
                            i += run.len();
                        }
                    }
                    if STAGE_EARLY.is_some() { marks.push(g.copy_mark()?); }
                }
                Ok(())
            })?;
            Ok(marks)
        };
        self.prefetch_first_stream_layer(self.first)?;
        for (il, ly) in self.layers.iter().enumerate().map(|(i, ly)| (self.first + i, ly)).chain(mtp.map(|mh| (c.n_layer, &mh.layer))) {
            // A layer-wise KVBits pass reuses one KV allocation across layers.
            if let Some(only) = self.kvbits.as_ref().and_then(|c| c.only_layer) && only != il { continue; }
            let dense = file_dense.filter(|_| il < c.n_layer);
            let hm = if dense.is_some() { at(l.hr) } else { h };
            let rot = |src: u64, n: usize, perm: u64, t: usize| -> anyhow::Result<u64> {
                let Some((s, r)) = dense else { return Ok(src) };
                g.hadamard(src, 0, s[if n == ne { 0 } else { 2 }].addr(), perm, at(l.hr), n, r.block, t)?;
                Ok(at(l.hr))
            };
            let sx = if dense.is_some() { 0 } else { SAME_X };
            let cpu_frac = if cpu_enabled { fixed_cpu_frac.unwrap_or(self.cpu_frac) } else { 0.0 };
            let (early, early_marks) = if let Some(ahead) = ahead.take() {
                ahead
            } else if let Some(cache) = self.cache.as_ref().filter(|_| matches!(ly.ffn, Ffn::Moe { .. })) {
                let experts = plan_early(cache, il, t, cpu_frac, early_utilization, false);
                let marks = stage_early(cache, il, &experts)?;
                (experts, marks)
            } else {
                (Vec::new(), Vec::new())
            };
            if il < c.n_layer {
                self.begin_stream_layer(il)?;
                if let (Some(pff), Some(eg)) = (&pf.feat, self.mtp.as_ref().and_then(|mh| mh.eagle.as_ref()).filter(|_| fill)) {
                    if let Some(idx) = eg.cfg.extract_layers.iter().position(|&el| el == il) {
                        flush_hc!();
                        for r in 0..t {
                            g.dtod(&pf.slab, 4 * r * ne, pff, 4 * (r * 3 + idx) * ne, 4 * ne)?;
                        }
                    }
                }
            }
            if let Some(mh) = mtp.filter(|_| il == c.n_layer && c.hc_n > 0) {
                flush_hc!();
                // Hyper-connections: every stream of the stack before each token is projected on its own from
                // [enorm(embed), hnorm(stream)] (`mtp_forward`), in place: output row r is token skip + r, whose
                // stack is row skip + r - 1 (row 0 of `x` before the chunk when skip = 0).
                let skip = (self.pos == 0) as usize;
                let tm = t - skip;
                if tm == 0 {
                    g.dtod(&pf.slab, 0, &self.x, 0, 4 * d)?;
                    t = 0;
                    break;
                }
                let emb: Vec<f32> = toks[skip..].iter().flat_map(|&tk| self.m.embed(tk)).collect();
                g.put(&emb, &pf.slab, l.emb)?;
                g.rms_norm(at(l.emb), ne, mh.enorm.ptr, at(l.a), 2 * ne, ne, tm, eps)?;
                for s in 0..c.hc_n {
                    let so = 4 * (s * ne) as u64;
                    let eo = at(l.a + ne);
                    if skip == 0 {
                        g.rms_norm(self.x.addr() + so, d, mh.hnorm.ptr + so, eo, 2 * ne, ne, 1, eps)?;
                        if t > 1 {
                            g.rms_norm(x + so, d, mh.hnorm.ptr + so, eo + 4 * (2 * ne) as u64, 2 * ne, ne, t - 1, eps)?;
                        }
                    } else {
                        g.rms_norm(x + so, d, mh.hnorm.ptr + so, eo, 2 * ne, ne, tm, eps)?;
                    }
                    // The last stack goes to row 0 of `x` (the next chunk's first entry, and the logits) before it is
                    // overwritten.
                    g.dtod(&pf.slab, 4 * ((t - 1) * d + s * ne), &self.x, 4 * s * ne, 4 * ne)?;
                    g.gemm_dense(mh.eh_proj.as_ref().unwrap(), tm, at(l.a), 2 * ne, x + so, d, 0)?;
                }
                t = tm;
                g.put(&[mh.pos as i32, 0], &self.step_buf, 2)?;
                g.put(&[mh.pos as i32 + self.rope_offset, 0], &self.rope_buf, 2)?;
                step += 8;
                rope += 8;
            } else if let Some(mh) = mtp.filter(|_| il == c.n_layer) {
                flush_hc!();
                // Its entry for token i pairs the token with the hidden state before it (`mtp_run`): h gets the last
                // hidden state of the previous chunk, then rows 0..t - 1; the first token of the sequence has none.
                let skip = (self.pos == 0) as usize;
                let tm = t - skip;
                if tm == 0 {
                    g.dtod(&pf.slab, 0, &self.x, 0, 4 * d)?;
                    t = 0;
                    break;
                }
                if skip == 0 { g.dtod(&self.x, 0, &pf.slab, 4 * l.h, 4 * ne)?; }
                if t > 1 { g.dtod(&pf.slab, 0, &pf.slab, 4 * (l.h + (1 - skip) * ne), 4 * (t - 1) * ne)?; }
                g.dtod(&pf.slab, 4 * (t - 1) * ne, &self.x, 0, 4 * ne)?;
                let emb: Vec<f32> = toks[skip..].iter().flat_map(|&tk| self.m.embed(tk)).collect();
                g.put(&emb, &pf.slab, 0)?;
                t = tm;
                g.rms_norm(x, ne, mh.enorm.ptr, at(l.a), 2 * ne, ne, t, eps)?;
                g.rms_norm(h, ne, mh.hnorm.ptr, at(l.a + ne), 2 * ne, ne, t, eps)?;
                g.gemm_dense(mh.eh_proj.as_ref().unwrap(), t, at(l.a), 2 * ne, x, ne, 0)?;
                g.put(&[mh.pos as i32, 0], &self.step_buf, 2)?;
                g.put(&[mh.pos as i32 + self.rope_offset, 0], &self.rope_buf, 2)?;
                step += 8;
                rope += 8;
            }
            // Hyper-connections / mHC: mixer and FFN outputs go to "mix" and "mo", then into the streams.
            // A batched step (`rows`) may take the decode GEMM; one request keeps the prefill GEMM's bits.
            let bf = if rows.is_some() { BATCHED } else { 0 };
            let (mx, mact) = if c.hc_n > 0 || ly.mhc.is_some() { (at(l.mix), 0) } else { (x, 2) };
            if let Some(pl) = &ly.ple { flush_hc!(); self.ple(pl, x, step, t, &ha, ple_rows)?; }
            if let Some((mk, mhc_a, _)) = &ly.mhc {
                flush_hc!();
                let s = c.mhc_streams;
                let md = s * ne;
                let ones = self.mhc_ones.as_ref().unwrap().addr();
                if mk & 1 != 0 {
                    g.hc_write(at(l.hg), x, 0, ne, 0x100 | 0x400 | s, t, false)?;
                }
                g.rms_norm(at(l.hg), md, ones, at(l.xn), md, md, t, 1e-6)?;
                if mhc_a.weight.cols % 64 == 0 {
                    g.gemm_dense(&mhc_a.weight, t, at(l.xn), md, mhc_a.buf.addr() + 128, mhc_a.out_dim, 0)?;
                } else {
                    self.mv(&mhc_a.weight, at(l.xn), md, mhc_a.buf.addr() + 128, mhc_a.out_dim, t)?;
                }
                g.hc_mix(at(l.hg), mhc_a.buf.addr(), h, ne, 0x100 | s | (mhc_a.out_dim << 16), t)?;
                g.rms_norm(h, ne, ly.attn_norm.as_ref().unwrap().ptr, h, ne, ne, t, eps)?;
            } else {
                match (&ly.attn_norm, &ly.hc) {
                    (Some(an), _) => { flush_hc!(); g.rms_norm(x, ne, an.ptr, h, ne, ne, t, eps)?; }
                    (None, Some(hr)) => self.hc_read(&hr[0], x, t, &ha, hc_pending.take())?,
                    _ => unreachable!(),
                }
            }
            if dense.is_some() { rot(h, ne, 0, t)?; }
            pp.mark(&**g, pf_prof::PRE)?;
            match &ly.mixer {
                Mixer::Delta { qkv, gate, beta, alpha, dt_bias, a, conv_w, norm, out, conv, s, .. } => {
                    let (eb, eg) = (at(l.e), at(l.e + n * nv));
                    // Rows mode: this layer's part of `Batch::kvt` holds each row's conv and scan state (`batch_rows`).
                    // Rows of one slot scan in order, so a launch takes a run of rows with distinct slots.
                    let tab = |r0: usize| self.bt.as_ref().map_or(0, |bt| bt.kvt.addr() + (8 * ((il - self.first) * bt.rows + r0) * 2) as u64);
                    let runs = |sl: &[usize]| {
                        let mut v = vec![];
                        let mut r0 = 0;
                        for r in 1..=sl.len() {
                            if r == sl.len() || sl[r0..r].contains(&sl[r]) { v.push((r0, r)); r0 = r; }
                        }
                        v
                    };
                    g.gemm_dense(qkv, t, hm, ne, at(l.a), channels, bf)?;
                    // The qkv GEMM above already quantized `h`; when it did not (IQ2_XS, or a shape the int8 GEMM
                    // skips), prepare it now so beta, alpha and the gate can all reuse one copy.
                    if dense.is_none() { g.prequant_gemm_x(gate, t, h, ne)?; }
                    let fused_l2 = rows.is_none();
                    match rows {
                        // A row a slot: each its own conv state, in row order.
                        Some((sl, _)) => for (r0, r1) in runs(sl) {
                            let (st, o) = (sl[r0..r1].iter().map(|&s| conv[s].addr()).collect::<Vec<_>>(), (4 * r0 * channels) as u64);
                            g.conv_silu_rows(at(l.a) + o, tab(r0), &st, conv_w.ptr, at(l.c) + o, channels, c.ssm_conv, eps)?;
                        },
                        // Single-sequence prefill: fused conv+SiLU+l2 (bit-identical to conv_seq then l2_norm).
                        None => g.conv_seq_l2(at(l.a), conv[self.cur].addr(), conv_w.ptr, at(l.c), channels, c.ssm_conv, t, dk, 2 * nk, nv, eps)?,
                    }
                    // The beta and alpha GEMMs (16 blocks each) run beside the norm when rows keep the separate l2_norm:
                    // batch launches alternate streams.
                    g.batch(&mut || {
                        g.gemm_dense(beta, t, h, ne, eb, nv, sx | bf)?;
                        if !fused_l2 { g.l2_norm(at(l.c), dk, 2 * nk, channels, t * 2 * nk, eps)?; }
                        g.gemm_dense(alpha, t, h, ne, eg, nv, SAME_X | bf)
                    })?;
                    g.ssm_gates(eb, eg, dt_bias.ptr, a.ptr, t * nv, nv)?;
                    probe(&mut tr, "qkv", &pf.slab, at(l.a), channels, t)?;
                    probe(&mut tr, "conv", &pf.slab, at(l.c), channels, t)?;
                    probe(&mut tr, "beta", &pf.slab, eb, nv, t)?;
                    probe(&mut tr, "alpha", &pf.slab, eg, nv, t)?;
                    let scan = || -> anyhow::Result<()> {
                        let scale = 1.0 / (dk as f32).sqrt();
                        match rows {
                            Some((sl, _)) => for (r0, r1) in runs(sl) {
                                let st: Vec<u64> = sl[r0..r1].iter().map(|&q| s[q].addr()).collect();
                                g.deltanet_rows(at(l.c) + (4 * r0 * channels) as u64, tab(r0), &st, eb + (4 * r0 * nv) as u64, eg + (4 * r0 * nv) as u64,
                                                at(l.d) + (4 * r0 * c.ssm_d_inner) as u64, nk, nv, c.k_interleave, dk, dv, scale, channels)?;
                            },
                            None => g.deltanet(at(l.c), s[self.cur].addr(), eb, eg, 0, 0, at(l.d), nk, nv, c.k_interleave, dk, dv, scale, t, channels, 0, 0)?,
                        }
                        Ok(())
                    };
                    // The z GEMM runs beside the scan, on the SMs its last wave of blocks leaves idle. Runs of rows of
                    // one slot read each other's state, so those go in order, outside a batch.
                    if rows.is_some_and(|(sl, _)| runs(sl).len() > 1) {
                        scan()?;
                        g.gemm_dense(gate, t, hm, ne, at(l.b), c.ssm_d_inner, sx | bf)?;
                    } else {
                        g.batch(&mut || { scan()?; g.gemm_dense(gate, t, hm, ne, at(l.b), c.ssm_d_inner, sx | bf) })?;
                    }
                    probe(&mut tr, "deltanet", &pf.slab, at(l.d), c.ssm_d_inner, t)?;
                    probe(&mut tr, "state", &s[self.cur], s[self.cur].addr(), s[self.cur].len() / 4, 1)?;
                    probe(&mut tr, "z", &pf.slab, at(l.b), c.ssm_d_inner, t)?;
                    if ly.hc.is_some() { g.norm_gate_sig(at(l.d), norm.ptr, at(l.b), dv, t * nv, eps, 0)?; } else { g.norm_gate(at(l.d), norm.ptr, at(l.b), dv, t * nv, eps)?; }
                    let perm = self.bufs.get("hperm").map_or(0, |b| b.addr());
                    g.gemm_dense(out, t, rot(at(l.d), c.ssm_d_inner, perm, t)?, c.ssm_d_inner, mx, ne, mact | bf)?;
                    pp.mark(&**g, pf_prof::DELTA)?;
                }
                Mixer::Attn { q, k, v, gate: Some(gate), o, kc, vc, .. } if c.arch == "minicpm5_moe" => {
                    anyhow::ensure!(rows.is_none(), "MiniCPM5 prefill currently supports one sequence");
                    let (kk, vv) = (at(l.c), at(l.c + 2 * n * kv));
                    g.gemm_dense(q, t, hm, ne, at(l.b), nh * hd, 0)?;
                    g.gemm_dense(k, t, hm, ne, kk, kv, SAME_X)?;
                    g.gemm_dense(v, t, hm, ne, vv, kv, SAME_X)?;
                    g.gemm_dense(gate, t, hm, ne, at(l.a), nh * hd, SAME_X)?;
                    if c.rope_layer.get(il).copied().unwrap_or(true) {
                        self.rope_chunk(at(l.b), hd, t, nh, rope)?;
                        self.rope_chunk(kk, hd, t, nkv, rope)?;
                    }
                    g.kv_store(kk, vv, kc[self.cur].addr(), vc[self.cur].addr(), kv, t, step, hd)?;
                    g.attn_prefill_m_at(at(l.b), kc[self.cur].addr(), vc[self.cur].addr(), 0, at(l.d), step, t, nh, nkv, hd,
                        1.0 / (hd as f32).sqrt(), 0, 0, 0, 0, self.pos)?;
                    g.sigmoid_mul(at(l.d), at(l.a), t * nh * hd)?;
                    g.gemm_dense(o, t, at(l.d), nh * hd, mx, ne, mact)?;
                }
                Mixer::Attn { q, k, v, qn, kn, o, sink, .. } if let Some((_, splits)) = rows => {
                    let (qn, kn) = (qn.as_ref().context("missing Q normalization")?, kn.as_ref().context("missing K normalization")?);
                    // As `batch_rows` on a dense model: each row reads and extends its own slot's KV.
                    let (kraw, kk, vv) = (at(l.c), at(l.c + n * kv), at(l.c + 2 * n * kv));
                    let qs = if c.q_gate { 2 * hd } else { hd };
                    let bt = self.bt.as_ref().unwrap();
                    let kvt = bt.kvt.addr() + (8 * (il - self.first) * 2 * bt.rows) as u64;
                    g.gemm_dense(q, t, hm, ne, at(l.a), nh * qs, BATCHED)?;
                    g.gemm_dense(k, t, hm, ne, kraw, kv, SAME_X | BATCHED)?;
                    g.gemm_dense(v, t, hm, ne, vv, kv, SAME_X | BATCHED)?;
                    let win = c.swa.get(il).copied().unwrap_or(false).then_some(c.n_swa).unwrap_or(0);
                    g.rms_norm_rope_qk_rows_with_params(at(l.a), qs, qn.ptr, at(l.b), nh, kraw, kn.ptr, kk, nkv, hd, eps, c.n_rot, step, &c.rope, vv, kvt, t)?;
                    g.attn_rows(at(l.b), if c.q_gate { at(l.a) } else { 0 }, at(l.d), bt.attp.addr(), step, nh, nkv, hd, 1.0 / (hd as f32).sqrt(), t,
                                sink.as_ref().map_or(0, |s| s.ptr), win, kvt, splits)?;
                    g.gemm_dense(o, t, rot(at(l.d), nh * hd, 0, t)?, nh * hd, mx, ne, mact | BATCHED)?;
                }
                Mixer::Attn { q, k, v, qn, kn, o, kc, vc, qsa, sink, .. } => {
                    let (qn, kn) = (qn.as_ref().context("missing Q normalization")?, kn.as_ref().context("missing K normalization")?);
                    // A sliding K/V window (`kv_reserve`): `step` holds rows. None opens with an MTP head, so the draft layer has none.
                    let (kw, kd) = if il < c.n_layer { self.kv_window() } else { (0, 0) };
                    let win = super::win_min(c.swa.get(il).copied().unwrap_or(false).then_some(c.n_swa).unwrap_or(0), kw);
                    let (kraw, kk, vv) = (at(l.c), at(l.c + n * kv), at(l.c + 2 * n * kv));
                    let qs = if c.q_gate { 2 * hd } else { hd };
                    // The paged pool's bases + this layer's page table when its KV lives in it (table 0: contiguous).
                    // The MTP head layer (il == n_layer) is outside kv_pl: its KV stays contiguous.
                    let kv_pl = self.kv_pl.get(il).copied().flatten();
                    let pl = kv_pl.unwrap_or(0);
                    let (pool_k, pool_v, ring_k, ring_v, table, page_size) = match (self.kvrt.as_ref(), kv_pl) {
                        (Some(rt), Some(pl)) => {
                            let lay = &rt.pool.layout;
                            (lay.pool_k_base[pl], lay.pool_v_base[pl], lay.ring_k_base[pl], lay.ring_v_base[pl],
                             self.ptables[pl].addr(), lay.page_size)
                        }
                        _ => (0u64, 0u64, 0u64, 0u64, 0u64, 0usize),
                    };
                    let paged = table != 0;
                    let use_rope = c.rope_layer.get(il).copied().unwrap_or(true);
                    g.gemm_dense(q, t, hm, ne, at(l.a), nh * qs, 0)?;
                    g.rms_norm(at(l.a), qs, qn.ptr, at(l.b), hd, hd, t * nh, eps)?;
                    if use_rope { self.rope_chunk(at(l.b), hd, t, nh, rope)?; }
                    g.gemm_dense(k, t, hm, ne, kraw, kv, SAME_X)?;
                    g.gemm_dense(v, t, hm, ne, vv, kv, SAME_X)?;
                    g.rms_norm(kraw, hd, kn.ptr, kk, hd, hd, t * nkv, eps)?;
                    if use_rope { self.rope_chunk(kk, hd, t, nkv, rope)?; }
                    if paged {
                        // The store runs before the QSA block below: that block's indexer scratch aliases this
                        // layer's k/v scratch (region c, free only after the store), so the store must read kk/vv
                        // first. Its table is fresh: the placement-only table (the written pages' current slots,
                        // uploaded here); the layer's attention reads the full table re-uploaded after its
                        // selection streams (below).
                        let pos_end = if il >= c.n_layer { self.mtp.as_ref().map_or(self.pos, |h| h.pos) + t } else { self.pos + t };
                        let place = self.kvrt.as_ref().unwrap().placement_table(pos_end);
                        self.gpu.put(&place, &self.ptables[pl], 0)?;
                        g.kv_store_paged(kk, vv, pool_k, pool_v, table, kv, t, step, hd, page_size)?;
                    } else {
                        g.kv_store(kk, vv, kc[self.cur].addr(), vc[self.cur].addr(), kv, t, step, hd)?;
                        if let Some(cache) = &self.kvbits {
                            cache.observe(at(l.b), kc[self.cur].addr(), self.pos, t)?;
                        }
                    }
                    pp.mark(&**g, pf_prof::ATTN_PROJ)?;
                    // The draft head's prompt rows only fill its KV: nothing reads its attention, FFN or output
                    // rows (row 0 of `x` took the last hidden state above). STRATA_MTP_FILL_FULL=1 runs them (A/B).
                    if il == c.n_layer && qsa.is_none() && !*MTP_FILL_FULL { g.kick()?; continue; }
                    // QSA: region c (free after kv_store) holds the raw indexer keys, raw queries and normed queries.
                    // Under `gather` the QSA rows are prefill's own cell lists instead of a block mask (same binary,
                    // the mask path as the default A/B side).
                    // A layer the gather kernel has no variant for, or with a sink or window, keeps the mask.
                    // The gather kernel reads the contiguous caches, so a paged layer keeps the mask path.
                    let gather = gather && !paged && sink.is_none() && win == 0 && crate::cuda::attn_prefill_gather_fits(nh, nkv, hd);
                    let (qm, mw, qsel) = match (qsa, &self.qsa) {
                        (Some(a), Some(b)) => {
                            let (ik, iq, iqn) = (at(l.c), at(l.c + n * super::QSA_D), at(l.c + n * (1 + super::QSA_H) * super::QSA_D));
                            let (dq, nq) = (super::QSA_D, super::QSA_H * super::QSA_D);
                            g.gemm_dense(&a.kp, t, h, ne, ik, dq, 0)?;
                            g.gemm_dense(&a.qp, t, h, ne, iq, nq, SAME_X)?;
                            // A sliding K/V window (`kv_reserve`): `step` holds rows, so the pool's RoPE turns by row + `kd`.
                            g.qsa_pool(ik, b.ring[self.cur].addr() + a.ring, a.pool[self.cur].addr(), a.kn.ptr, step, t, c.n_rot, c.rope.base, eps, kd)?;
                            // Rows with at most `top` complete blocks attend densely: no mask while all of them do.
                            if self.pos + t >= super::QSA_POOL * (b.top + 1) {
                                g.rms_norm(iq, dq, a.qn.ptr, iqn, dq, dq, t * super::QSA_H, eps)?;
                                self.rope_chunk(iqn, dq, t, super::QSA_H, rope)?;
                                pp.mark(&**g, pf_prof::QSA_IDX)?;
                                for r0 in (0..t).step_by(super::QSA_ROWS) {
                                    let rows = super::QSA_ROWS.min(t - r0);
                                    if gather {
                                        g.qsa_select(iqn + (4 * r0 * nq) as u64, a.pool[self.cur].addr(), b.score.addr(), b.sel.addr() + (4 * r0 * b.sst) as u64,
                                                     0, step, r0, rows, b.nbs, b.top, b.sst, 0, kw, false)?;
                                    } else {
                                        g.qsa_select(iqn + (4 * r0 * nq) as u64, a.pool[self.cur].addr(), b.score.addr(), 0, b.mask.addr() + (4 * r0 * b.mw) as u64,
                                                     step, r0, rows, b.nbs, b.top, 0, b.mw, kw, false)?;
                                    }
                                }
                                pp.mark(&**g, pf_prof::QSA_SEL)?;
                                if gather { (0, 0, (b.sel.addr(), b.sst)) } else { (b.mask.addr(), b.mw, (0, 0)) }
                            } else { pp.mark(&**g, pf_prof::QSA_IDX)?; (0, 0, (0, 0)) }
                        }
                        _ => (0, 0, (0, 0)),
                    };
                    let sink_addr = sink.as_ref().map_or(0, |s| s.ptr);
                    if paged {
                        // This layer's attended non-resident pages stream into the shared ring slab here, and its full
                        // page table (the placement the store ran on, plus this layer's streamed pages) re-uploads to
                        // its own buffer for the attention below. A QSA row attends its selected blocks (the mask read
                        // back from the device; every bit set is a dense row, cells clamped to the context); rows
                        // without a mask yet (or a dense layer) attend every cell so far. The window tail and the
                        // chunk's own cells always attend.
                        let n_kv = self.pos + t;
                        let mut attended: Vec<usize> = Vec::new();
                        if qm != 0 {
                            let b = self.qsa.as_ref().unwrap();
                            let mut raw = vec![0u8; 4 * t * mw];
                            self.gpu.dtoh(&b.mask, 0, &mut raw)?;
                            for r in 0..t {
                                for w in 0..mw {
                                    let at = 4 * (r * mw + w);
                                    let mut word = u32::from_le_bytes(raw[at..at + 4].try_into().unwrap());
                                    while word != 0 {
                                        let blk = w * 32 + word.trailing_zeros() as usize;
                                        word &= word - 1;
                                        attended.extend((4 * blk..(4 * blk + 4).min(n_kv)).map(|c| c as usize));
                                    }
                                }
                            }
                        } else {
                            attended.extend(0..n_kv);
                        }
                        attended.extend(self.pos..self.pos + t);
                        // The window's tail. `win` can exceed the context so far (the first chunk of a layer whose
                        // window is wider than the prompt): subtracting naively underflows usize — a panic in a debug
                        // build, and a wrapped start that yields an empty range in release, silently dropping the tail.
                        // Saturating gives the window's intended meaning there: it covers everything so far.
                        if win > 0 { attended.extend((n_kv.saturating_sub(win))..n_kv); }
                        self.paged_table_for(pl, &attended, n_kv)?;
                        g.attn_prefill_m_paged(at(l.b), pool_k, pool_v, ring_k, ring_v, table, if c.q_gate { at(l.a) } else { 0 },
                            at(l.d), step, t, nh, nkv, hd, 1.0 / (hd as f32).sqrt(), page_size, qm, mw, sink_addr, win)?;
                    } else {
                        let (kca, vca) = match &self.kv_stage {
                            Some((sk, sv)) if crate::host_attn::on_host(il) => {
                                // K and V may have types of their own (`--k`, `--v`), so rows of different sizes.
                                let rows = (self.pos + t) * kv;
                                g.dtod(&kc[self.cur], 0, sk, 0, (g.kv_words(rows, hd) * 2).min(sk.len()))?;
                                g.dtod(&vc[self.cur], 0, sv, 0, (g.kv_words_v(rows, hd) * 2).min(sv.len()))?;
                                (sk.addr(), sv.addr())
                            }
                            _ => (kc[self.cur].addr(), vc[self.cur].addr()),
                        };
                        if qsel.0 != 0 {
                            // `gather` held for this layer; a batch step keeps the mask path (its KV lives in the per-row
                            // table, not this slot's cache, and rows never take the gather gate).
                            g.attn_prefill_gather(at(l.b), kca, vca, if c.q_gate { at(l.a) } else { 0 }, at(l.d), step, t, nh, nkv, hd,
                                                  1.0 / (hd as f32).sqrt(), qsel.0, qsel.1)?;
                            gather_layers += 1;
                        } else if rows.is_none() {
                            g.attn_prefill_m_at(at(l.b), kca, vca, if c.q_gate { at(l.a) } else { 0 }, at(l.d), step, t, nh, nkv, hd, 1.0 / (hd as f32).sqrt(), qm, mw, sink_addr, win, self.pos)?;
                        } else {
                            g.attn_prefill_m(at(l.b), kca, vca, if c.q_gate { at(l.a) } else { 0 }, at(l.d), step, t, nh, nkv, hd, 1.0 / (hd as f32).sqrt(), qm, mw, sink_addr, win)?;
                        }
                    }
                    probe(&mut tr, "q", &pf.slab, at(l.a), nh * qs, t)?;
                    probe(&mut tr, "k", &pf.slab, kk, kv, t)?;
                    probe(&mut tr, "v", &pf.slab, vv, kv, t)?;
                    probe(&mut tr, "attn", &pf.slab, at(l.d), nh * hd, t)?;
                    g.gemm_dense(o, t, rot(at(l.d), nh * hd, 0, t)?, nh * hd, mx, ne, mact)?;
                    pp.mark(&**g, pf_prof::ATTN)?;
                }
            }
            probe(&mut tr, "| mixer", &pf.slab, x, d, t)?;
            if let Some((_, mhc_a, mhc_f)) = &ly.mhc {
                let s = c.mhc_streams;
                let md = s * ne;
                let ones = self.mhc_ones.as_ref().unwrap().addr();
                g.hc_write(at(l.hg), mx, mhc_a.buf.addr(), ne, 0x100 | s | (mhc_a.out_dim << 16), t, false)?;
                g.rms_norm(at(l.hg), md, ones, at(l.xn), md, md, t, 1e-6)?;
                if mhc_f.weight.cols % 64 == 0 {
                    g.gemm_dense(&mhc_f.weight, t, at(l.xn), md, mhc_f.buf.addr() + 128, mhc_f.out_dim, 0)?;
                } else {
                    self.mv(&mhc_f.weight, at(l.xn), md, mhc_f.buf.addr() + 128, mhc_f.out_dim, t)?;
                }
                g.hc_mix(at(l.hg), mhc_f.buf.addr(), h, ne, 0x100 | s | (mhc_f.out_dim << 16), t)?;
                g.rms_norm(h, ne, ly.post_norm.as_ref().unwrap().ptr, h, ne, ne, t, eps)?;
            } else {
                match (&ly.post_norm, &ly.hc) {
                    (Some(pn), _) => g.rms_norm(x, ne, pn.ptr, h, ne, ne, t, eps)?,
                    (None, Some(hr)) => self.hc_read(&hr[1], x, t, &ha, Some((mx, false)))?,
                    _ => unreachable!(),
                }
            }
            if dense.is_some() { rot(h, ne, 0, t)?; }
            pp.mark(&**g, pf_prof::POST)?;
            match &ly.ffn {
                Ffn::Dense { gate, up, down } => {
                    g.gemm_dense(gate, t, hm, ne, at(l.ge), c.n_ff, bf)?;
                    g.gemm_dense(up, t, hm, ne, at(l.ge), c.n_ff, 1 | SAME_X | bf)?;
                    probe(&mut tr, "gate_up", &pf.slab, at(l.ge), c.n_ff, t)?;
                    if let Some((s, r)) = dense { g.hadamard(at(l.ge), 0, s[1].addr(), 0, at(l.ge), c.n_ff, r.block, t)?; }
                    if let Some((mk, _, mhc_f)) = &ly.mhc {
                        g.gemm_dense(down, t, at(l.ge), c.n_ff, at(l.mo), ne, 0)?;
                        let leave_bit = if mk & 2 != 0 { 0x200 } else { 0 };
                        let code_f = 0x100 | leave_bit | c.mhc_streams | (mhc_f.out_dim << 16);
                        g.hc_write(at(l.hg), at(l.mo), mhc_f.buf.addr(), ne, code_f, t, false)?;
                        if mk & 2 != 0 {
                            g.dtod(&pf.slab, 4 * l.mo, &pf.slab, 0, 4 * t * ne)?;
                        }
                    } else if ly.hc.is_some() {
                        g.gemm_dense(down, t, at(l.ge), c.n_ff, at(l.mo), ne, 0)?;
                        hc_pending = Some((at(l.mo), false));
                    } else {
                        g.gemm_dense(down, t, at(l.ge), c.n_ff, x, ne, 2 | bf)?;
                    }
                }
                Ffn::Moe { router, shared, bias } => {
                    let k = c.n_expert_used;
                    let ids_d = pf.ints.addr();
                    let read = if cpu_enabled && fixed_cpu_frac != Some(0.0) {
                        g.begin_prefill_read(&pf.slab, 4 * l.h, t * ne)?
                    } else { None };
                    // The 1-row shared gate_inp GEMM runs beside the router GEMM (both float: one launch each).
                    g.batch(&mut || {
                        g.gemm_dense(router, t, h, ne, at(l.rl), c.n_expert, 0)?;
                        if let Some(s) = shared { if let Some(gi) = &s.gate_inp { g.gemm_dense(gi, t, h, ne, at(l.sg), 1, SAME_X)?; } }
                        Ok(())
                    })?;
                    if let Some(bias) = bias {
                        g.minicpm5_router_topk(at(l.rl), bias.ptr, c.n_expert, k, c.expert_weights_scale, ids_d, at(l.wts), t)?;
                    } else {
                        g.router_topk(at(l.rl), c.n_expert, k, c.expert_weights_scale, ids_d, at(l.wts), t, c.router_sigmoid)?;
                    }
                    let (sh, sg) = match shared {
                        Some(s) => {
                            g.gemm_dense(&s.gate, t, h, ne, at(l.shg), c.n_ff_shexp, SAME_X | bf)?;
                            g.gemm_dense(&s.up, t, h, ne, at(l.shg), c.n_ff_shexp, 1 | SAME_X | bf)?;
                            (at(l.shy), if s.gate_inp.is_some() { at(l.sg) } else { 0 })
                        }
                        None => (0, 0),
                    };
                    pp.mark(&**g, pf_prof::MOE_SHARED)?;
                    probe(&mut tr, "router", &pf.slab, at(l.rl), c.n_expert, t)?;
                    probe(&mut tr, "weights", &pf.slab, at(l.wts), k, t)?;
                    let ids = g.get::<i32>(&pf.ints, 0, t * k)?;
                    // Ids outside 0..n_expert mean the router ran on corrupt logits (issue #25: one prefill past ~128k
                    // tokens). Fail here with the place, not in the index math below. ponytail: the root cause is still open.
                    if let Some(&bad) = ids.iter().find(|&&e| e < 0 || e as usize >= c.n_expert) {
                        anyhow::bail!("prefill: router gave expert id {bad} at layer {il}, chunk of {t} tokens from position {}; \
                            lower --chunk (for example --chunk 1024) or --ctx, and try STRATA_NAN_TRACE=1 for a non-finite hidden state", self.pos);
                    }
                    if let Some((timer, cpu_time)) = pending_timing.take() {
                        self.cpu_frac = adjust_cpu_frac(self.cpu_frac, cpu_time, timer.elapsed()?);
                    }
                    let cpu_frac = if cpu_enabled { fixed_cpu_frac.unwrap_or(self.cpu_frac) } else { 0.0 };
                    let cache = self.cache.as_mut().unwrap();
                    anyhow::ensure!(!cache.poisoned(), "expert cache is poisoned; cannot run MoE forward");
                    cache.record_prompt(il, &ids);
                    // Sort (token, j) pairs by expert: slot s holds token xrow[s]; inv maps t * k + j to its slot.
                    let mut off = vec![0usize; c.n_expert + 1];
                    for &e in &ids { off[e as usize + 1] += 1; }
                    for e in 0..c.n_expert { off[e + 1] += off[e]; }
                    let lx = cache.layer(il).unwrap();
                    let used = |e: &usize| off[e + 1] > off[*e];
                    let mut missed: Vec<usize> = (0..c.n_expert).filter(used).filter(|&e| cache.slot(il, e) < 0).collect();
                    let probe_cpu = cpu_enabled && fixed_cpu_frac.is_none() && self.cpu_unsampled >= 7;
                    let cpu_experts = split_cpu_experts(&mut missed, &off, &early, cpu_frac, fixed_cpu_frac.is_some(), probe_cpu);
                    if cpu_enabled && fixed_cpu_frac.is_none() && (!missed.is_empty() || !cpu_experts.is_empty()) {
                        self.cpu_unsampled = if cpu_experts.is_empty() { self.cpu_unsampled + 1 } else { 0 };
                    }
                    let row_ranges = pack_expert_rows(&off, &cpu_experts);
                    let mut fill: Vec<_> = row_ranges.iter().map(|r| r.start).collect();
                    let (mut xrow, mut inv) = (vec![0i32; t * k], vec![0i32; t * k]);
                    for (i, &e) in ids.iter().enumerate() {
                        let slot = &mut fill[e as usize];
                        xrow[*slot] = (i / k) as i32;
                        inv[i] = *slot as i32;
                        *slot += 1;
                    }
                    g.put(&xrow, &pf.ints, n * k)?;
                    g.put(&inv, &pf.ints, 2 * n * k)?;
                    let cpu = if cpu_experts.is_empty() { None } else {
                        let mut pairs: Vec<_> = cpu_experts.iter().flat_map(|&e| {
                            let xrow = &xrow;
                            row_ranges[e].clone().map(move |s| (xrow[s] as usize, e, 0.0))
                        }).collect();
                        let mut remap = vec![usize::MAX; t];
                        for &(row, _, _) in &pairs { remap[row] = 0; }
                        let needed: Vec<_> = (0..t).filter(|&row| remap[row] == 0).collect();
                        let runs = needed.chunk_by(|a, b| *b == a + 1);
                        let hs: Vec<Vec<f32>> = if let Some(read) = &read {
                            let all = read.rows()?;
                            for (i, &row) in needed.iter().enumerate() { remap[row] = i; }
                            for (row, _, _) in &mut pairs { *row = remap[*row]; }
                            needed.iter().map(|&row| all[row * ne..(row + 1) * ne].to_vec()).collect()
                        } else {
                            // Few rows in few runs: gather them into `ye` (not written yet in this layer) and read only those.
                            let hv = if needed.len() * 4 <= t * 3 && runs.clone().count() <= 16 {
                                let mut dst = 0;
                                for run in runs {
                                    g.dtod(&pf.slab, 4 * (l.h + run[0] * ne), &pf.slab, 4 * (l.ye + dst * ne), 4 * run.len() * ne)?;
                                    dst += run.len();
                                }
                                for (i, &row) in needed.iter().enumerate() { remap[row] = i; }
                                for (row, _, _) in &mut pairs { *row = remap[*row]; }
                                g.get::<f32>(&pf.slab, l.ye, needed.len() * ne)?
                            } else {
                                g.get::<f32>(&pf.slab, l.h, t * ne)?
                            };
                            hv.chunks_exact(ne).map(<[f32]>::to_vec).collect()
                        };
                        Some((pairs, hs))
                    };
                    drop(read);
                    let mut early_runs = Vec::new();
                    if !early.is_empty() {
                        early_runs = early.chunks(STAGE).map(|grp| grp.iter().enumerate()
                            .filter(|&(_, e)| missed.binary_search(e).is_ok())
                            .map(|(i, &e)| (e, i)).collect::<Vec<_>>()).collect();
                        let used = early_runs.iter().map(Vec::len).sum::<usize>();
                        early_utilization = (0.5 * early_utilization + 0.5 * used as f64 / early.len() as f64).max(0.25);
                        missed.retain(|e| early.binary_search(e).is_err());
                        early_runs.truncate(early_runs.iter().rposition(|grp| !grp.is_empty()).map_or(0, |j| j + 1));
                    }
                    if let Some(pre) = &pre {
                        let w: Vec<_> = MATS.iter().map(|name| self.m.w.layer(il, name)).collect::<anyhow::Result<_>>()?;
                        let mut rs: Vec<(usize, usize)> = missed.chunks(STAGE).flat_map(|grp| w.iter().zip(&lx.mats).flat_map(move |(w, mat)| grp.chunk_by(|a, b| *b == a + 1)
                            .map(move |run| (w.data.as_ptr() as usize + run[0] * mat.bytes, run.len() * mat.bytes)))).collect();
                        // Overlap NVMe read-ahead for the next MoE layer's hottest cold experts behind this layer's GEMMs.
                        if let Some(next_il) = (il + 1..c.n_layer).find(|&j| cache.layer(j).is_some()) {
                            rs.extend(cache.cold_ranges_for_next(self.m, next_il, 16));
                        }
                        rs.retain(|&(p, n)| !anon.iter().any(|&(a, len)| p >= a && p + n <= a + len));
                        if !rs.is_empty() { pre.send(rs); }
                    }
                    // Staged groups of at most STAGE missed experts, group j in staging section j % pf.groups. Staging holds
                    // each matrix in its own section (all gates, then ups, then downs), so experts with consecutive
                    // ids are contiguous there as in the weights and copy in one call.
                    let half = |j: usize| pf.section(j % pf.groups);  // group j's section: buffer and offset
                    let ne0 = early_runs.len();
                    let npin: Option<Vec<u64>> = if *ZERO_COPY {
                        MATS.iter().map(|name| self.m.w.layer(il, name).ok().and_then(|w| g.host_ptr(w.data))).collect()
                    } else { None };
                    let slot_at = |j: usize, i: usize| { let (b, o) = half(j); lx.mats.each_ref().map(|m| b.addr() + (o + STAGE * m.off + i * m.bytes) as u64) };
                    // A run's expert addresses: its weights in the registered file (STRATA_ZERO_COPY_EXPERTS) or its
                    // staging slot. Only experts missed at this layer read in place; the early (pre-staged) ones stay
                    // in their slots.
                    let run_at = |j: usize, run: &[(usize, usize)]| -> Vec<(usize, [u64; 3])> {
                        run.iter().map(|&(e, i)| (e, match &npin {
                            Some(b) if j >= ne0 => [0, 1, 2].map(|mi| b[mi] + (e * lx.mats[mi].bytes) as u64),
                            _ => slot_at(j, i),
                        })).collect()
                    };
                    let staged: Vec<Vec<(usize, [u64; 3])>> = early_runs.iter().enumerate()
                        .map(|(j, run)| run_at(j, run))
                        .chain(missed.chunks(STAGE).enumerate()
                            .map(|(jj, grp)| run_at(ne0 + jj, &grp.iter().enumerate().map(|(i, &e)| (e, i)).collect::<Vec<_>>())))
                        .collect();
                    // The resident experts split into one chunk per staged group, of about equal positions, so the
                    // copies run beside them too: step s runs group s - 2 and chunk s beside the copy of group s
                    // (into the section group s - pf.groups used, done by step s - 1 or earlier). A step waits only for the copies of the
                    // step two before it (`beside`), so each copy has two steps of GEMMs to hide behind.
                    // Without overlap (Vulkan without a transfer queue) one chunk: more, smaller GEMMs only cost there.
                    let ns = if g.beside_overlaps() { staged.len().max(1) } else { 1 };
                    let res: Vec<(usize, [u64; 3])> = (0..c.n_expert).filter(used)
                        .filter_map(|e| cache.expert_mat_addrs(il, e).map(|addrs| (e, addrs))).collect();
                    let total = res.iter().map(|r| off[r.0 + 1] - off[r.0]).sum::<usize>().max(1);
                    let mut chunks = vec![Vec::new(); ns];
                    let mut acc = 0;
                    for &r in &res {
                        chunks[(acc * ns / total).min(ns - 1)].push(r);
                        acc += off[r.0 + 1] - off[r.0];
                    }
                    let mut chunks = chunks.into_iter();
                    let mut groups = vec![];
                    // Per step: its groups and the staged group it copies.
                    let mut steps = vec![];
                    for s in 0..staged.len() + 2 {
                        let g0 = groups.len();
                        groups.extend(s.checked_sub(2).and_then(|j| staged.get(j)).cloned());
                        groups.extend(chunks.next());
                        steps.push((g0..groups.len(), (s < staged.len()).then_some(s)));
                    }
                    let mut tiles = Vec::new();
                    let push = |tiles: &mut Vec<u64>, grp: &[(usize, [u64; 3])], mi: usize, base: usize| {
                        let start = tiles.len() / 2;
                        for &(e, w) in grp {
                            for m0 in row_ranges[e].clone().step_by(GEMM_BM) {
                                tiles.extend([w[mi], (m0 - base) as u64 | (GEMM_BM.min(row_ranges[e].end - m0) as u64) << 32]);
                            }
                        }
                        (start, tiles.len() / 2 - start)
                    };
                    // Per step: the gate and up tiles of all its groups (one launch each: more blocks, less tail), then
                    // per group its down tiles and the slot rows lo..hi it covers. The down GEMM reads rows lo..hi of
                    // `ge` only, so its tiles count from lo and it quantizes just those rows.
                    let mut spans = Vec::new();
                    for (gs, _) in &steps {
                        let gu = [0, 1].map(|mi| { let s = tiles.len() / 2; for gi in gs.clone() { push(&mut tiles, &groups[gi], mi, 0); } (s, tiles.len() / 2 - s) });
                        let downs: Vec<_> = gs.clone().filter(|&gi| !groups[gi].is_empty()).map(|gi| {
                            let grp = &groups[gi];
                            let (lo, hi) = (row_ranges[grp[0].0].start, row_ranges[grp[grp.len() - 1].0].end);
                            (push(&mut tiles, grp, 2, lo), lo, hi)
                        }).collect();
                        spans.push((gu, downs));
                    }
                    anyhow::ensure!(8 * tiles.len() <= pf.tiles.len(), "prefill tile list overflow");
                    g.put(&tiles, &pf.tiles, 0)?;
                    let tp = |s: usize| pf.tiles.addr() + 16 * s as u64;
                    let xrow_d = pf.ints.addr() + 4 * (n * k) as u64;
                    let [mg, mu, md] = lx.mats;
                    // Gyro files: the routed experts read the rotated h and the rotated SwiGLU output (`config::Hadamard`).
                    let rot = self.hada.as_ref().zip(c.hadamard.as_ref());
                    let hx = match rot {
                        Some((s, r)) => { g.hadamard(h, 0, s[0].addr(), 0, at(l.hr), ne, r.block, t)?; at(l.hr) }
                        None => h,
                    };
                    // Groups the layer start staged already (`early`): their copies are not repeated.
                    let pre_staged = |j: usize| j < ne0;
                    // The routed GEMMs below read the early groups: wait for their copies (long done behind the mixer).
                    // With per-group marks (`STRATA_STAGE_EARLY`) each step waits for its own early group instead.
                    if !early.is_empty() && early_marks.is_empty() { g.copy_join()?; }
                    let copy = |j: usize| -> anyhow::Result<()> {
                        if npin.is_some() { return Ok(()); }
                        let grp = &staged[j];
                        for (name, mat) in MATS.iter().zip(&lx.mats) {
                            let w = self.m.w.layer(il, name)?;
                            let mut i = 0;
                            for run in grp.chunk_by(|a, b| b.0 == a.0 + 1) {
                                let e = run[0].0;
                                let slice = &w.data[e * mat.bytes..(e + run.len()) * mat.bytes];
                                let (buf, o) = half(j);
                                g.htod(slice, buf, o + STAGE * mat.off + i * mat.bytes)?;
                                // Release cold streamed prefill experts from OS page cache when the model exceeds RAM.
                                crate::weights::cold(slice);
                                i += run.len();
                            }
                        }
                        Ok(())
                    };
                    // `beside` starts a step's copies after the GEMMs before it. They queue last, so the GEMMs need not
                    // wait for the host to stage them.
                    // The CPU experts run as a job of the current rayon pool (a `serve` load with the page's threads
                    // has its own), beside the host side of the staging copies below.
                    let m = self.m;
                    let balance = cpu.is_some() && fixed_cpu_frac.is_none();
                    let mut timer = if balance { g.device_timer()? } else { None };
                    let start = std::time::Instant::now();
                    let mut cpu_out = None;
                    let gpu_time = rayon::in_place_scope(|sc| -> anyhow::Result<_> {
                        if let Some((pairs, hs)) = cpu.as_ref() {
                            let out = &mut cpu_out;
                            sc.spawn(move |_| *out = Some((crate::cpu_moe::expert_rows(m, il, hs, pairs), start.elapsed())));
                        }
                        let mut gate_flags = MOE_GATE_X;
                        pp.mark(&**g, pf_prof::MOE_SETUP)?;
                        for (s, ((_, cp), (gu, downs))) in steps.iter().zip(&spans).enumerate() {
                            // Step s runs staged group s - 2: an early one waits for its copy mark.
                            if let Some(&m) = s.checked_sub(2).filter(|&j| j < ne0).and_then(|j| early_marks.get(j)) { g.copy_wait(m)?; }
                            // A copy into a section whose early group was dropped as unused (past ne0) waits for that
                            // early copy first, so the two queues never write one section at once.
                            if let Some(&m) = cp.filter(|&j| !pre_staged(j)).map(|j| j % pf.groups).filter(|&k| k >= ne0).and_then(|k| early_marks.get(k)) { g.copy_wait(m)?; }
                            g.beside(&mut || {
                                if gu[0].1 > 0 {
                                    g.gemm_grouped(mg.ty, mg.rows, mg.cols, tp(gu[0].0), &tiles[2 * gu[0].0..2 * (gu[0].0 + gu[0].1)], hx, ne, t, xrow_d, at(l.ge), c.n_ff_exp, gate_flags)?;
                                    pp.mark(&**g, pf_prof::MOE_GATE)?;
                                    gate_flags |= SAME_X;
                                    g.gemm_grouped(mu.ty, mu.rows, mu.cols, tp(gu[1].0), &tiles[2 * gu[1].0..2 * (gu[1].0 + gu[1].1)], hx, ne, t, xrow_d, at(l.ge), c.n_ff_exp, 1 | gate_flags)?;
                                    pp.mark(&**g, pf_prof::MOE_UP)?;
                                }
                                for &((s0, n0), lo, hi) in downs {
                                    let ge = at(l.ge) + (4 * lo * c.n_ff_exp) as u64;
                                    if let Some((s, r)) = rot { g.hadamard(ge, 0, s[1].addr(), 0, ge, c.n_ff_exp, r.block, hi - lo)?; }
                                    g.gemm_grouped(md.ty, md.rows, md.cols, tp(s0), &tiles[2 * s0..2 * (s0 + n0)], at(l.ge) + (4 * lo * c.n_ff_exp) as u64, c.n_ff_exp, hi - lo, 0, at(l.ye) + (4 * lo * ne) as u64, ne, 0)?;
                                }
                                if !downs.is_empty() { pp.mark(&**g, pf_prof::MOE_DOWN)?; }
                                if let Some(j) = *cp { if !pre_staged(j) { copy(j)?; pp.mark(&**g, pf_prof::MOE_COPY)?; } }
                                Ok(())
                            })?;
                        }
                        g.beside_join()?;
                        let gpu_time = if let Some(timer) = timer.as_mut() {
                            timer.stop()?;
                            None
                        } else if balance {
                            g.sync()?;
                            Some(start.elapsed())
                        } else { None };
                        Ok(gpu_time)
                    })?;
                    if let Some((o, cpu_time)) = cpu_out {
                        let dst = l.ye + (t * k * ne - o.len());
                        g.copy_independent(&mut || g.put(&o, &pf.slab, dst))?;
                        g.copy_join()?;
                        if let Some(timer) = timer {
                            pending_timing = Some((timer, cpu_time));
                        } else if let Some(gpu_time) = gpu_time {
                            self.cpu_frac = adjust_cpu_frac(self.cpu_frac, cpu_time, gpu_time);
                        }
                    }
                    // The shared down runs last, so the routed gate and up above reuse the int8 h of the shared up.
                    if let Some(s) = shared { g.gemm_dense(&s.down, t, at(l.shg), c.n_ff_shexp, at(l.shy), ne, bf)?; }
                    pp.mark(&**g, pf_prof::MOE_SHARED_DOWN)?;
                    // Expert rows are slots (token, j) sorted by expert, not tokens.
                    probe(&mut tr, "experts_gate_up", &pf.slab, at(l.ge), c.n_ff_exp, t * k)?;
                    probe(&mut tr, "experts_down", &pf.slab, at(l.ye), ne, t * k)?;
                    if shared.is_some() {
                        probe(&mut tr, "shared_gate_up", &pf.slab, at(l.shg), c.n_ff_shexp, t)?;
                        probe(&mut tr, "shared_down", &pf.slab, at(l.shy), ne, t)?;
                        probe(&mut tr, "shared_gate", &pf.slab, at(l.sg), 1, t)?;
                    }
                    // "mo" is zero: hc_write clears it after use.
                    let fx = if ly.hc.is_some() { at(l.mo) } else { x };
                    if early_enabled && c.hadamard.is_none()
                        && self.layers.get(il + 1 - self.first).is_some_and(|next| matches!(next.ffn, Ffn::Moe { .. }))
                        && MATS.iter().all(|name| model.w.layer(il + 1, name).is_ok_and(|w| g.host_is_pinned(w.data))) {
                        let frac = if cpu_enabled { fixed_cpu_frac.unwrap_or(self.cpu_frac) } else { 0.0 };
                        let experts = plan_early(cache, il + 1, t, frac, early_utilization, true);
                        let marks = stage_early(cache, il + 1, &experts)?;
                        ahead = Some((experts, marks));
                    }
                    // Routed-expert LoRA on the resident rows of `ye` (unweighted, before the combine). The CPU rows
                    // (expert -1 here) come from `expert_rows` with their delta added.
                    if let Some(ds) = self.lora_down.get(&il) {
                        let mut rexp = vec![-1i32; t * k];
                        for e in (0..c.n_expert).filter(|e| cpu_experts.binary_search(e).is_err()) {
                            for s in row_ranges[e].clone() { rexp[s] = e as i32; }
                        }
                        g.put(&rexp, &pf.ints, 3 * n * k)?;
                        let (re, tmp) = (pf.ints.addr() + 4 * (3 * n * k) as u64, self.lora_tmp.as_ref().unwrap().addr());
                        for d in ds {
                            g.lora_rows(d.a.addr(), d.b.addr(), d.rank, c.n_ff_exp, ne, d.nexp, at(l.ge), 0, t * k, re, re, 0, d.mult, tmp, 1, at(l.ye))?;
                        }
                    }
                    g.moe_combine_seq(fx, at(l.ye), at(l.wts), pf.ints.addr() + 4 * (2 * n * k) as u64, k, sh, sg, ne, t)?;
                    if ly.hc.is_some() {
                        if ly.mhc.is_none() { hc_pending = Some((fx, true)); }
                        else { g.hc_write(x, fx, at(l.inj), ne, c.hc_n, t, true)?; }
                    }
                }
            }
            #[cfg(feature = "cvec")]
            if let Some(cv) = &self.cvec && cv.covers(il) {
                flush_hc!();
                let (on_addr, on_stride) = cv.active_on(rows.is_some());
                let (target, hc_streams) = match &ly.mhc {
                    Some((mk, _, _)) if mk & 2 == 0 => (at(l.hg), c.mhc_streams),
                    Some(_) => (x, 1),
                    None => (x, c.hc_n.max(1)),
                };
                g.cvec_apply(target, cv.dir.addr(), cv.s.addr(), on_addr, cv.mode, il as i32, ne, hc_streams, t, on_stride)?;
            }
            pp.mark(&**g, pf_prof::MOE)?;
            if trace { flush_hc!(); }
            probe(&mut tr, "| ffn", &pf.slab, x, d, t)?;
            if trace { crate::say!("nan-trace pos {} layer {il}:{tr}", self.pos); tr.clear(); }
            if il < c.n_layer {
                self.finish_stream_layer(il)?;
                if let (Some(dff), Some(df)) = (&pf.dflash_feat, self.dflash.as_ref()) {
                    if let Some(idx) = df.cfg.target_layer_ids.iter().position(|&tl| tl == il) {
                        flush_hc!();
                        g.dflash_capture(&pf.slab, dff, &df.dfg, &df.dfm, ne, c.hc_n, t, idx, df.cfg.target_layer_ids.len())?;
                    }
                }
            }
            g.kick()?;
        }
        flush_hc!();
        if kv_prof {
            crate::say!("KVPROF chunk at {pos0} +{nt0} tok: stream {stream_ms:.2} ms, layers {:.2} ms", t_compute.elapsed().as_secs_f64() * 1e3);
        }
        if let Some((timer, cpu_time)) = pending_timing {
            self.cpu_frac = adjust_cpu_frac(self.cpu_frac, cpu_time, timer.elapsed()?);
        }
        if rows.is_some() {
            // A --device split: the next part takes the rows' hidden states as its input.
            let Some(nx) = self.next.as_deref_mut() else { return Ok(()) };
            let xs = self.gpu.get::<f32>(&self.pf.as_ref().unwrap().slab, 0, t * d)?;
            return nx.prefill_chunk(toks, Some((&xs, pe)), rows);
        }
        if fill && is_eagle {
            g.dtod(&pf.slab, 4 * (t - 1) * d, &self.x, 0, 4 * d)?;
            let (lh, slab_h, old_cur_g) = {
                let pf = self.pf.as_ref().unwrap();
                let eg = self.mtp.as_ref().unwrap().eagle.as_ref().unwrap();
                self.gpu.gemm_dense(&eg.fc, t, pf.feat.as_ref().unwrap().addr(), 3 * ne, pf.slab.addr() + 4 * l.h as u64, ne, 0)?;
                (l.h, pf.slab.addr() + 4 * l.h as u64, eg.cur_g.addr())
            };
            if self.pos > 0 {
                self.mtp_run(&toks[..1], old_cur_g, false)?;
            }
            let tm = self.tmax();
            for (off, ch) in toks[1..].chunks(tm).enumerate() {
                self.mtp_run(ch, slab_h + 4 * (off * tm * ne) as u64, false)?;
            }
            let pf = self.pf.as_ref().unwrap();
            let eg = self.mtp.as_ref().unwrap().eagle.as_ref().unwrap();
            self.gpu.dtod(&pf.slab, 4 * (lh + (t - 1) * ne), &eg.cur_g, 0, 4 * ne)?;
        } else if fill && hc_step {
            // A hyper-connection draft head runs after the chunk, as `step_all` runs it: the first token with the
            // stack before the chunk (row 0 of `x`), then the rest with the chunk's rows, TMAX at a time through `x`
            // so one recorded graph serves every block. Without it the head starts with no prompt and drafts poorly.
            if self.pos > 0 { self.mtp_run(&toks[..1], self.x.addr(), false)?; }
            let tm = self.tmax();
            for (off, ch) in toks[1..].chunks(tm).enumerate() {
                self.gpu.dtod(&self.pf.as_ref().unwrap().slab, 4 * off * tm * d, &self.x, 0, 4 * ch.len() * d)?;
                self.mtp_run(ch, self.x.addr(), false)?;
            }
            let pf = self.pf.as_ref().unwrap();
            self.gpu.dtod(&pf.slab, 4 * (t - 1) * d, &self.x, 0, 4 * d)?;
        } else {
            if let Some(mh) = self.mtp.as_mut().filter(|_| fill) { mh.pos += t; }
            // Row 0 of `x` gets the last hidden state (the draft head's layer above did it when it ran).
            if !fill { g.dtod(&pf.slab, 4 * (t - 1) * d, &self.x, 0, 4 * d)?; }
        }
        if let (Some(pf), Some(df)) = (&self.pf, &self.dflash)
            && let Some(dff) = &pf.dflash_feat
        {
            let g = &self.gpu;
            let (l, n, base) = (&pf.lay, pf.chunk, pf.slab.addr());
            let at = |o: usize| base + 4 * o as u64;
            let h = at(l.h);
            let dc = &df.cfg;
            let n_ids = dc.target_layer_ids.len();
            let (df_ne, df_nkv, df_hd, df_eps) = (dc.n_embd, dc.n_head_kv, dc.head_dim, dc.eps);
            let df_kv = df_nkv * df_hd;
            g.gemm_dense(&df.fc, t, dff.addr(), n_ids * ne, at(l.a), df_ne, 0)?;
            g.rms_norm(at(l.a), df_ne, df.hidden_norm.ptr, h, df_ne, df_ne, t, df_eps)?;
            g.put(&[df.pos as i32, 0], &df.ctx_step, 0)?;
            let (kraw, kk, vv) = (at(l.c), at(l.c + n * df_kv), at(l.c + 2 * n * df_kv));
            for (li, dl) in df.layers.iter().enumerate() {
                let first_act = if li == 0 { 0 } else { SAME_X };
                g.gemm_dense(&dl.k, t, h, df_ne, kraw, df_kv, first_act)?;
                g.gemm_dense(&dl.v, t, h, df_ne, vv, df_kv, SAME_X)?;
                g.rms_norm_rope_kv_with_params(
                    kraw, df_hd, dl.kn.ptr, kk,
                    df_hd, t * df_nkv, df_eps, df_nkv, dc.n_rot, df.ctx_step.addr(), &dc.rope,
                    vv, dl.kc[self.cur].addr(), dl.vc[self.cur].addr(),
                )?;
            }
        }
        if let Some(df) = self.dflash.as_mut() {
            df.pos += t;
            df.pend_ctx = 0;
        }
        self.pos += toks.len();
        // The prompt tokens this chunk covers. A batched step (`rows`) carries one slot per row: `batch_rows`
        // appends each row to its own slot's history instead (the current slot's would collect every row).
        if rows.is_none() { self.history.extend_from_slice(toks); }
        pp.mark(&*self.gpu, pf_prof::TAIL)?;
        if let Some(stats) = self.qsa.as_mut().and_then(|q| q.stats.as_mut()) {
            stats.record(gather_layers);
            crate::say!("QSA first_layer={} pos={pos0} rows={t} gather_layers={gather_layers} gather_chunks={}/{}",
                self.first, stats.gathered, stats.chunks);
        }
        if let Some(o) = out {
            let nrow = toks.len() * d;
            let slab = &self.pf.as_ref().unwrap().slab;
            match o.buf.as_mut() {
                Some(b) => {
                    let s = &mut b.f32s()[..nrow];
                    self.gpu.dtoh(slab, 0, unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr().cast::<u8>(), 4 * nrow) })?;
                }
                None => o.xs = self.gpu.get::<f32>(slab, 0, nrow)?,
            }
            (o.n, o.pe) = (nrow, pe.to_vec());
            pp.mark(&*self.gpu, pf_prof::OUT)?;
            pp.report(self.first, pos0, toks.len());
            return Ok(());
        }
        let Some(nx) = self.next.as_deref_mut() else { pp.report(self.first, pos0, toks.len()); return Ok(()) };
        (nx.rope_offset, nx.pf_mrope) = (self.rope_offset, self.pf_mrope.clone());
        let xs = self.gpu.get::<f32>(&self.pf.as_ref().unwrap().slab, 0, toks.len() * d)?;
        pp.mark(&*self.gpu, pf_prof::OUT)?;
        pp.report(self.first, pos0, toks.len());
        let r = nx.prefill_chunk(toks, Some((&xs, pe)), None);
        nx.pf_mrope = None;
        r
    }

    /// `step_rows` for up to `batch_cap` distinct slots, on the GEMM kernels of prefill: one decode step a row, each
    /// row reading and extending its own slot's KV. Faster than `step_rows` forwards from some row count up; its
    /// logits differ from theirs in the last bits (as prefill's do), so a greedy token at a near-tie can differ.
    pub fn step_batch(&mut self, rows: &[(usize, u32, bool)]) -> anyhow::Result<Vec<(u32, Vec<f32>)>> { self.batch_rows(rows, true) }

    /// `step_batch` over up to `Batch::rows` rows, where adjacent rows of one slot take consecutive positions (K/V of
    /// every row is stored before attention reads it, and a row reads up to its own position). `all`: an answer for
    /// every row; else only for the rows that ask for logits (a prompt's last row), in row order.
    fn batch_rows(&mut self, rows: &[(usize, u32, bool)], all: bool) -> anyhow::Result<Vec<(u32, Vec<f32>)>> {
        self.ensure_expert_caches_available()?;
        anyhow::ensure!(self.stream.is_none(), "step_batch is not supported with dense layer streaming");
        let t = rows.len();
        // A batched forward advances every row's slot past its last verify: their snapshots no longer match.
        for &(s, ..) in rows {
            if s == self.cur { self.snap_nt = 0; } else if let Some(q) = self.seqs.get_mut(s) { q.snap_nt = 0; }
        }
        // ponytail: the attention-only branch below has no dense rotation; no such file exists yet (Bonsai has GDN).
        anyhow::ensure!(!self.bt.as_ref().is_some_and(|b| b.dense) || !self.m.cfg.hadamard.as_ref().is_some_and(|r| r.dense), "step_batch: dense Hadamard needs recurrent layers");
        let pos: Vec<usize> = rows.iter().enumerate().map(|(r, &(s, ..))| self.slot_pos(s) + rows[..r].iter().filter(|x| x.0 == s).count()).collect();
        let heads: Vec<usize> = (0..t).filter(|&r| all || rows[r].2).collect();
        // The batched forwards address K/V by position: a slot with a sliding window steps alone (`slot_shifted`).
        anyhow::ensure!(rows.iter().all(|r| !self.windowed(r.0)), "step_batch: a slot with a sliding K/V window");
        for (&(s, ..), &p) in rows.iter().zip(&pos) { self.kv_need(s, p + 1)?; }
        // Recurrent layers or experts: the layers of `prefill_chunk` in rows mode (`Batch::dense` is the forward below).
        if self.bt.as_ref().is_some_and(|b| !b.dense) {
            let (bt_rows, bt_cap) = { let bt = self.bt.as_ref().unwrap(); (bt.rows, bt.cap) };
            anyhow::ensure!((1..=bt_rows).contains(&t) && heads.len() <= bt_cap && self.rope_offset == 0, "step_batch: {t} rows, {} answers", heads.len());
            if pos.iter().any(|&p| p >= self.ctx) { anyhow::bail!("context full ({} tokens; raise --ctx)", self.ctx); }
            // Every part of a --device split holds the positions and the cache table of its own layers.
            #[cfg(feature = "cvec")]
            let cvec_flags: Vec<i32> = rows.iter().map(|&(sl, ..)| i32::from(self.slot_cvec_state(sl))).collect();
            let mut qp = Some(&mut *self);
            while let Some(q) = qp {
                let (g, bt) = (&q.gpu, q.bt.as_ref().unwrap());
                g.put(&pos.iter().flat_map(|&p| [p as i32, 0]).collect::<Vec<_>>(), &bt.step, 0)?;
                let mut table = vec![0u64; q.layers.len() * 2 * bt.rows];
                for (i, ly) in q.layers.iter().enumerate() {
                    let (a, b) = match &ly.mixer { Mixer::Attn { kc, vc, .. } => (kc, vc), Mixer::Delta { conv, s, .. } => (conv, s) };
                    for (r, &(sl, ..)) in rows.iter().enumerate() { table[(i * bt.rows + r) * 2..][..2].copy_from_slice(&[a[sl].addr(), b[sl].addr()]); }
                }
                g.put(&table, &bt.kvt, 0)?;
                #[cfg(feature = "cvec")]
                if let Some(cv) = q.cvec.as_mut() {
                    if cv.set_row_flags(&*q.gpu, &cvec_flags)? {
                        q.gpu.graph_clear()?;
                    }
                }
                qp = q.next.as_deref_mut();
            }
            let splits = (pos.iter().max().unwrap() + 1).div_ceil(256).clamp(1, crate::backend::ATT_SPLITS);
            anyhow::ensure!(t * splits <= bt_cap * crate::backend::ATT_SPLITS, "step_batch: {t} rows at {splits} splits");
            let (toks, slots): (Vec<u32>, Vec<usize>) = rows.iter().map(|r| (r.1, r.0)).unzip();
            self.prefill_chunk(&toks, None, Some((&slots, splits)))?;
        }
        #[cfg(feature = "cvec")]
        if self.bt.as_ref().is_some_and(|b| b.dense) && self.cvec.is_some() {
            let flags: Vec<i32> = rows.iter().map(|&(sl, ..)| i32::from(self.slot_cvec_state(sl))).collect();
            if self.cvec.as_mut().unwrap().set_row_flags(&*self.gpu, &flags)? {
                self.gpu.graph_clear()?;
            }
        }
        let res = {
            // The logits come from the last part of a --device split (only a model with recurrent layers or experts
            // splits here, so the dense forward below runs on one part).
            let tl = self.tail();
            let (Some(bt), Some(pf)) = (&tl.bt, &tl.pf) else { anyhow::bail!("step_batch: this model decodes with step_rows") };
            anyhow::ensure!((1..=bt.rows).contains(&t) && heads.len() <= bt.cap && self.rope_offset == 0, "step_batch: {t} rows, {} answers", heads.len());
            if pos.iter().any(|&p| p >= self.ctx) { anyhow::bail!("context full ({} tokens; raise --ctx)", self.ctx); }
            let c = &self.m.cfg;
            let (g, eps, ne, nvoc) = (&tl.gpu, c.eps, c.n_embd, c.n_vocab);
            let (hd, nh, nkv) = (c.head_dim, c.n_head, c.n_head_kv);
            let (kv, qs) = (nkv * hd, if c.q_gate { 2 * hd } else { hd });
            let base = pf.slab.addr();
            let at = |o: usize| base + 4 * o as u64;
            let (l, n, step) = (&pf.lay, pf.chunk, bt.step.addr());
            let (x, h) = (at(0), at(l.h));
            if bt.dense {
            g.put(&rows.iter().flat_map(|r| self.m.embed(r.1)).collect::<Vec<f32>>(), &pf.slab, 0)?;
            g.put(&pos.iter().flat_map(|&p| [p as i32, 0]).collect::<Vec<_>>(), &bt.step, 0)?;
            let mut table = vec![0u64; self.layers.len() * 2 * bt.rows];
            for (i, ly) in self.layers.iter().enumerate() {
                let Mixer::Attn { kc, vc, .. } = &ly.mixer else { unreachable!() };
                for (r, &(sl, ..)) in rows.iter().enumerate() { table[(i * bt.rows + r) * 2..][..2].copy_from_slice(&[kc[sl].addr(), vc[sl].addr()]); }
            }
            g.put(&table, &bt.kvt, 0)?;
            // The GQA kernel in every regime: with many rows the GPU is full of blocks already, so a head group takes
            // one block per 256 positions of the longest row (64 rows of 130 positions, 36 layers of Qwen3-4B on a
            // 3060: 17 ms with the splits of `step_rows`, 3.5 ms so).
            let splits = (pos.iter().max().unwrap() + 1).div_ceil(256).clamp(1, crate::backend::ATT_SPLITS);
            anyhow::ensure!(t * splits <= bt.cap * crate::backend::ATT_SPLITS, "step_batch: {t} rows at {splits} splits");
            let (kraw, kk, vv) = (at(l.c), at(l.c + n * kv), at(l.c + 2 * n * kv));
            for (i, ly) in self.layers.iter().enumerate() {
                let (Mixer::Attn { q, k, v, qn, kn, o, sink, .. }, Ffn::Dense { gate, up, down }) = (&ly.mixer, &ly.ffn) else { unreachable!() };
                let (qn, kn) = (qn.as_ref().context("missing Q normalization")?, kn.as_ref().context("missing K normalization")?);
                let kvt = bt.kvt.addr() + (8 * i * 2 * bt.rows) as u64;
                g.rms_norm(x, ne, ly.attn_norm.as_ref().unwrap().ptr, h, ne, ne, t, eps)?;
                g.gemm_dense(q, t, h, ne, at(l.a), nh * qs, BATCHED)?;
                g.gemm_dense(k, t, h, ne, kraw, kv, SAME_X | BATCHED)?;
                g.gemm_dense(v, t, h, ne, vv, kv, SAME_X | BATCHED)?;
                let win = c.swa.get(self.first + i).copied().unwrap_or(false).then_some(c.n_swa).unwrap_or(0);
                g.rms_norm_rope_qk_rows_with_params(at(l.a), qs, qn.ptr, at(l.b), nh, kraw, kn.ptr, kk, nkv, hd, eps, c.n_rot, step, &c.rope, vv, kvt, t)?;
                g.attn_rows(at(l.b), if c.q_gate { at(l.a) } else { 0 }, at(l.d), bt.attp.addr(), step, nh, nkv, hd, 1.0 / (hd as f32).sqrt(), t,
                            sink.as_ref().map_or(0, |s| s.ptr), win, kvt, splits)?;
                g.gemm_dense(o, t, at(l.d), nh * hd, x, ne, 2 | BATCHED)?;
                g.rms_norm(x, ne, ly.post_norm.as_ref().unwrap().ptr, h, ne, ne, t, eps)?;
                g.gemm_dense(gate, t, h, ne, at(l.ge), c.n_ff, BATCHED)?;
                g.gemm_dense(up, t, h, ne, at(l.ge), c.n_ff, 1 | SAME_X | BATCHED)?;
                g.gemm_dense(down, t, at(l.ge), c.n_ff, x, ne, 2 | BATCHED)?;
                #[cfg(feature = "cvec")]
                if let Some(cv) = &self.cvec && cv.covers(self.first + i) {
                    let (on_addr, on_stride) = cv.active_on(true);
                    g.cvec_apply(x, cv.dir.addr(), cv.s.addr(), on_addr, cv.mode, (self.first + i) as i32, ne, 1, t, on_stride)?;
                }
                g.kick()?;
            }
            }
            // Region a, not h: the next forward's first GEMM reads h, and the backend may keep the quantized rows of
            // the last GEMM input by its address.
            let (on, nr) = (tl.output_norm.as_ref().unwrap().ptr, heads.len());
            if nr == 0 { vec![] } else {
            if all { g.rms_norm(x, ne, on, at(l.a), ne, ne, t, eps)?; }
            else { for (j, &r) in heads.iter().enumerate() { g.rms_norm(at(r * ne), ne, on, at(l.a + j * ne), ne, ne, 1, eps)?; } }
            let hx = tl.dense_head(at(l.a), nr)?;
            g.gemm_dense(tl.output.as_ref().unwrap(), nr, hx, ne, bt.logits.addr(), nvoc, BATCHED)?;
            tl.add_output_lora(hx, nr, bt.logits.addr())?;
            g.argmax_rows(bt.logits.addr(), nvoc, nr, bt.amax.addr())?;
            let am = g.get::<i32>(&bt.amax, 0, nr)?;
            heads.iter().zip(am).enumerate()
                .map(|(j, (&r, tk))| Ok((tk as u32, if rows[r].2 { g.get::<f32>(&bt.logits, j * nvoc, nvoc)? } else { vec![] })))
                .collect::<anyhow::Result<Vec<_>>>()?
            }
        };
        let mut q = Some(&mut *self);
        while let Some(p) = q {
            for &(s, ..) in rows { *p.slot_pos_mut(s) += 1; }
            // Every row's token belongs to that row's slot (a prefill chunk or a batched decode step).
            for &(s, tok, _) in rows { p.slot_ids_mut(s).push(tok); }
            p.row_tokens += t;
            p.after_experts(t, p.row_tokens)?;
            q = p.next.as_deref_mut();
        }
        Ok(res)
    }
}

#[cfg(test)]
mod tests {
    use super::{GpuModel, Mixer, pack_expert_rows, split_cpu_experts, trace_common, trace_fingerprint};
    use crate::gpu_model::Parked;
    use crate::backend::{Backend, Buf, GpuTensor, KvQuota, KvQuotaStats};

    #[test]
    fn gather_counts_chunks_once_even_with_many_layers() {
        let mut stats = super::GatherStats::default();
        for layers in [0, 0, 10, 4, 0] { stats.record(layers); }
        assert_eq!((stats.gathered, stats.chunks), (2, 5));
    }
    use crate::gguf::Gguf;
    use crate::model::Model;
    use crate::quant::GgmlType;
    use crate::rope::RopeParams;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    #[test]
    fn divergence_trace_fields_are_bounded_and_content_free() {
        let a = [11u32, 22, 33, 44, 55, 66, 77, 88, 99, 100];
        let b = [11u32, 22, 33, 44, 99, 55];
        assert_eq!(trace_common(&a, &b), (4, 4));
        assert_eq!(trace_common(&a, &a), (10, 10));
        assert_eq!(trace_common(&[], &a), (0, 0));
        // The fingerprint is a fixed-width hash of at most 8 token ids, stable for the same tokens and
        // position; it is not a reversible encoding of prompt content.
        let fp = trace_fingerprint(&a, 4);
        assert_eq!(fp, trace_fingerprint(&a, 4));
        assert_ne!(fp, trace_fingerprint(&b, 4));
        assert_eq!(trace_fingerprint(&a, 100), 0xcbf29ce484222325u64);
    }

    /// The owner of a stub `Buf`: returns its bytes to the backend's live counter when the buffer is dropped.
    struct LiveBytes {
        live: std::sync::Arc<AtomicUsize>,
        bytes: usize,
    }
    impl Drop for LiveBytes {
        fn drop(&mut self) { self.live.fetch_sub(self.bytes, Ordering::Relaxed); }
    }

    /// Handle to a stub's live-byte counter and ceiling, so a test can model a full card: `ceiling == 0` is unlimited.
    #[derive(Clone)]
    struct StubControl {
        live: std::sync::Arc<AtomicUsize>,
        ceiling: std::sync::Arc<AtomicUsize>,
        fail_min: std::sync::Arc<AtomicUsize>,
        fail_once_min: std::sync::Arc<std::sync::Mutex<Option<usize>>>,
        mem_free: std::sync::Arc<AtomicUsize>,
        /// Aggregate pool bytes `mem_info` adds to the raw driver-free figure; `growth_driver_free`
        /// deliberately excludes them like CUDA's raw free, while `growth_pool_reclaimable` reports them
        /// so `kv_grow_unified_precheck` credits them only on a proven trim-capable backend.
        pool_cached: std::sync::Arc<AtomicUsize>,
        /// Maximum single allocation size the synthetic allocator can satisfy (`0` unlimited): models
        /// cached pool blocks too small for a larger replacement while raw driver free is insufficient.
        alloc_limit: std::sync::Arc<AtomicUsize>,
        /// Number of upcoming `trim_pool` calls that fail with an injected error.
        trim_fail: std::sync::Arc<AtomicUsize>,
        /// Allocation-log index at each `trim_pool` call (proves recovery ordering).
        trim_log: std::sync::Arc<std::sync::Mutex<Vec<usize>>>,
        /// Report the growth-safety capability as unknown (`None`), exercising the fail-closed refusal.
        driver_free_unknown: std::sync::Arc<std::sync::atomic::AtomicBool>,
        /// Whether `growth_can_trim` is proven (`trim_pool` returns freed pool blocks to the driver).
        trim_capable: std::sync::Arc<std::sync::atomic::AtomicBool>,
        track_live: std::sync::Arc<std::sync::atomic::AtomicBool>,
        base_live: std::sync::Arc<AtomicUsize>,
        alloc_log: std::sync::Arc<std::sync::Mutex<Vec<usize>>>,
        ops: std::sync::Arc<AtomicUsize>,
        dtoh_count: std::sync::Arc<AtomicUsize>,
        quota: std::sync::Arc<KvQuota>,
        /// Whether the stub's `*_f16` HC norm methods report a primed f16 x (the CUDA cuBLASLt path).
        prime_f16: std::sync::Arc<std::sync::atomic::AtomicBool>,
        /// Ordered kernel names/arguments for HC ordering tests.
        op_log: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    }
    impl StubControl {
        fn live_bytes(&self) -> usize { self.live.load(Ordering::Relaxed) }
        fn set_ceiling(&self, bytes: usize) { self.ceiling.store(bytes, Ordering::Relaxed); }
        /// Extra allocator-cached pool bytes reported by `mem_info` but excluded from `growth_driver_free`.
        fn set_pool_cached(&self, bytes: usize) { self.pool_cached.store(bytes, Ordering::Relaxed); }
        fn pool_cached_bytes(&self) -> usize { self.pool_cached.load(Ordering::Relaxed) }
        /// Fail any single allocation larger than `bytes` (`0` disables): a synthetic per-size limit.
        fn arm_alloc_limit(&self, bytes: usize) { self.alloc_limit.store(bytes, Ordering::Relaxed); }
        /// Fail the next `times` pool trims (0 disables).
        fn arm_trim_failure(&self, times: usize) { self.trim_fail.store(times, Ordering::Relaxed); }
        /// Allocation-log index at each pool trim, in call order.
        fn trim_marks(&self) -> Vec<usize> { self.trim_log.lock().unwrap().clone() }
        fn trim_count(&self) -> usize { self.trim_log.lock().unwrap().len() }
        /// Make `growth_driver_free` return `None` (backend cannot prove a driver-free bound).
        fn set_driver_free_unknown(&self, yes: bool) { self.driver_free_unknown.store(yes, Ordering::Relaxed); }
        /// Enable/disable the proven pool-trim capability (`growth_can_trim`); disabled by default to preserve the
        /// fail-closed precheck on non-trim backends.
        fn set_trim_capable(&self, yes: bool) { self.trim_capable.store(yes, Ordering::Relaxed); }
        /// Fail any allocation of at least `bytes`; `0` disables. The shrink's placeholders are tiny, so a
        /// threshold above them targets only the real replacement buffers allocated after the old set is freed.
        fn arm_fail_min(&self, bytes: usize) { self.fail_min.store(bytes, Ordering::Relaxed); }
        /// Fail the next allocation of at least `bytes` once, then allow subsequent allocations (models a
        /// post-release shrink failure followed by a successful baseline rebuild).
        fn arm_fail_once_min(&self, bytes: usize) { *self.fail_once_min.lock().unwrap() = Some(bytes); }
        fn disarm(&self) {
            self.fail_min.store(0, Ordering::Relaxed);
            *self.fail_once_min.lock().unwrap() = None;
        }
        /// Device free bytes `mem_info` reports. Set **after** load (load sizes the expert pool from `mem_info`).
        fn set_mem_free(&self, bytes: usize) {
            self.track_live.store(false, Ordering::Relaxed);
            self.mem_free.store(bytes, Ordering::Relaxed);
        }
        /// Track allocations against the reported free VRAM starting **now**: `mem_info` returns `bytes` minus
        /// every net byte allocated since this call, modelling a card whose free memory really falls as it grows.
        fn set_mem_free_tracking(&self, bytes: usize) {
            self.base_live.store(self.live.load(Ordering::Relaxed), Ordering::Relaxed);
            self.mem_free.store(bytes, Ordering::Relaxed);
            self.track_live.store(true, Ordering::Relaxed);
        }
        fn alloc_count(&self) -> usize { self.alloc_log.lock().unwrap().len() }
        fn allocations_since(&self, n: usize) -> Vec<usize> {
            let g = self.alloc_log.lock().unwrap();
            g[n.min(g.len())..].to_vec()
        }
        /// Number of kernel-gate ops recorded (forward activity).
        fn ops(&self) -> usize { self.ops.load(Ordering::Relaxed) }
        /// Unified-KV quota ledger snapshot of the stub backend.
        fn kv_stats(&self) -> KvQuotaStats { self.quota.stats() }
        /// Device→host copies recorded by the stub (proves over-cap preflight avoids copying).
        fn dtoh_count(&self) -> usize { self.dtoh_count.load(Ordering::Relaxed) }
        /// Make `rms_norm_streams_f16` / `hc_write_norm_f16` report a primed f16 x (the CUDA cuBLASLt path).
        fn set_prime_f16(&self, on: bool) { self.prime_f16.store(on, Ordering::Relaxed); }
        fn op_log(&self) -> Vec<String> { self.op_log.lock().unwrap().clone() }
        fn clear_op_log(&self) { self.op_log.lock().unwrap().clear(); }
    }

    struct StubBackend {
        next_addr: AtomicU64,
        live: std::sync::Arc<AtomicUsize>,
        ceiling: std::sync::Arc<AtomicUsize>,
        fail_min: std::sync::Arc<AtomicUsize>,
        fail_once_min: std::sync::Arc<std::sync::Mutex<Option<usize>>>,
        mem_free: std::sync::Arc<AtomicUsize>,
        pool_cached: std::sync::Arc<AtomicUsize>,
        alloc_limit: std::sync::Arc<AtomicUsize>,
        trim_fail: std::sync::Arc<AtomicUsize>,
        trim_log: std::sync::Arc<std::sync::Mutex<Vec<usize>>>,
        driver_free_unknown: std::sync::Arc<std::sync::atomic::AtomicBool>,
        trim_capable: std::sync::Arc<std::sync::atomic::AtomicBool>,
        track_live: std::sync::Arc<std::sync::atomic::AtomicBool>,
        base_live: std::sync::Arc<AtomicUsize>,
        alloc_log: std::sync::Arc<std::sync::Mutex<Vec<usize>>>,
        ops: std::sync::Arc<AtomicUsize>,
        dtoh_count: std::sync::Arc<AtomicUsize>,
        quota: std::sync::Arc<KvQuota>,
        prime_f16: std::sync::Arc<std::sync::atomic::AtomicBool>,
        op_log: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    }

    impl StubBackend {
        fn new() -> Box<dyn Backend> { Self::new_with_control().0 }
        fn log(&self, s: impl Into<String>) { self.op_log.lock().unwrap().push(s.into()); }
        fn new_with_control() -> (Box<dyn Backend>, StubControl) {
            let live = std::sync::Arc::new(AtomicUsize::new(0));
            let ceiling = std::sync::Arc::new(AtomicUsize::new(0));
            let fail_min = std::sync::Arc::new(AtomicUsize::new(0));
            let fail_once_min = std::sync::Arc::new(std::sync::Mutex::new(None));
            let mem_free = std::sync::Arc::new(AtomicUsize::new(4 << 30));
            let pool_cached = std::sync::Arc::new(AtomicUsize::new(0));
            let alloc_limit = std::sync::Arc::new(AtomicUsize::new(0));
            let trim_fail = std::sync::Arc::new(AtomicUsize::new(0));
            let trim_log = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            let driver_free_unknown = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let trim_capable = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let track_live = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let base_live = std::sync::Arc::new(AtomicUsize::new(0));
            let alloc_log = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            let ops = std::sync::Arc::new(AtomicUsize::new(0));
            let dtoh_count = std::sync::Arc::new(AtomicUsize::new(0));
            let quota = std::sync::Arc::new(KvQuota::default());
            let prime_f16 = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let op_log = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            let backend = Box::new(StubBackend {
                next_addr: AtomicU64::new(0x1000),
                live: std::sync::Arc::clone(&live),
                ceiling: std::sync::Arc::clone(&ceiling),
                fail_min: std::sync::Arc::clone(&fail_min),
                fail_once_min: std::sync::Arc::clone(&fail_once_min),
                mem_free: std::sync::Arc::clone(&mem_free),
                pool_cached: std::sync::Arc::clone(&pool_cached),
                alloc_limit: std::sync::Arc::clone(&alloc_limit),
                trim_fail: std::sync::Arc::clone(&trim_fail),
                trim_log: std::sync::Arc::clone(&trim_log),
                driver_free_unknown: std::sync::Arc::clone(&driver_free_unknown),
                trim_capable: std::sync::Arc::clone(&trim_capable),
                track_live: std::sync::Arc::clone(&track_live),
                base_live: std::sync::Arc::clone(&base_live),
                alloc_log: std::sync::Arc::clone(&alloc_log),
                ops: std::sync::Arc::clone(&ops),
                dtoh_count: std::sync::Arc::clone(&dtoh_count),
                quota: std::sync::Arc::clone(&quota),
                prime_f16: std::sync::Arc::clone(&prime_f16),
                op_log: std::sync::Arc::clone(&op_log),
            });
            (backend, StubControl { live, ceiling, fail_min, fail_once_min, mem_free, pool_cached, alloc_limit,
                trim_fail, trim_log, driver_free_unknown, trim_capable, track_live, base_live, alloc_log, ops, dtoh_count, quota,
                prime_f16, op_log })
        }

        /// Raw driver-free bytes: the reported `mem_free`, minus net allocations since tracking started. The
        /// allocator pool is separate and added only by `mem_info`.
        fn raw_free(&self) -> usize {
            let reported = self.mem_free.load(Ordering::Relaxed);
            if self.track_live.load(Ordering::Relaxed) {
                let used = self.live.load(Ordering::Relaxed).saturating_sub(self.base_live.load(Ordering::Relaxed));
                reported.saturating_sub(used)
            } else { reported }
        }

        /// The raw allocation path (allocator log, injected failures and the physical ceiling).
        fn raw_alloc(&self, bytes: usize) -> anyhow::Result<Buf> {
            let len = bytes.max(1);
            self.alloc_log.lock().unwrap().push(len);
            {
                let mut once = self.fail_once_min.lock().unwrap();
                if let Some(threshold) = *once {
                    if len >= threshold {
                        *once = None;
                        anyhow::bail!("stub backend injected one-shot allocation failure for {len} bytes");
                    }
                }
            }
            let fail_min = self.fail_min.load(Ordering::Relaxed);
            if fail_min != 0 && len >= fail_min {
                anyhow::bail!("stub backend injected allocation failure for {len} bytes");
            }
            let limit = self.alloc_limit.load(Ordering::Relaxed);
            if limit != 0 && len > limit {
                anyhow::bail!("stub backend per-size allocation limit: {len} bytes exceeds {limit} bytes \
                               (cached pool blocks are too small and raw driver free is insufficient)");
            }
            let ceiling = self.ceiling.load(Ordering::Relaxed);
            if ceiling != 0 {
                let mut cur = self.live.load(Ordering::Relaxed);
                loop {
                    anyhow::ensure!(cur.saturating_add(len) <= ceiling,
                        "stub backend ceiling: {len} more bytes over {cur} of {ceiling}");
                    match self.live.compare_exchange_weak(cur, cur + len, Ordering::Relaxed, Ordering::Relaxed) {
                        Ok(_) => break,
                        Err(actual) => cur = actual,
                    }
                }
            } else {
                self.live.fetch_add(len, Ordering::Relaxed);
            }
            let addr = self.next_addr.fetch_add((len as u64).next_multiple_of(256), Ordering::Relaxed);
            Ok(Buf::new(addr, len, LiveBytes { live: std::sync::Arc::clone(&self.live), bytes: len }))
        }
    }

    impl Backend for StubBackend {
        fn name(&self) -> &'static str { "stub" }
        fn device(&self) -> String { "stub".into() }
        fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> {
            let len = bytes.max(1);
            if self.quota.protected() > 0 {
                let (free, _) = self.mem_info()?;
                self.quota.check_non_kv(len, free, 0, false)?;
            }
            self.raw_alloc(bytes)
        }
        fn alloc_kv(&self, bytes: usize) -> anyhow::Result<Buf> {
            let len = bytes.max(1);
            let permit = self.quota.reserve_tx(len)?;
            let r = self.raw_alloc(bytes);
            if r.is_err() { self.quota.release_tx(permit); }
            r
        }
        fn kv_quota(&self) -> Option<&KvQuota> { Some(&self.quota) }
        fn htod(&self, _src: &[u8], _dst: &Buf, _off: usize) -> anyhow::Result<()> { Ok(()) }
        fn dtoh(&self, _src: &Buf, _off: usize, dst: &mut [u8]) -> anyhow::Result<()> {
            self.dtoh_count.fetch_add(1, Ordering::Relaxed);
            dst.fill(0); Ok(())
        }
        fn dtod(&self, src: &Buf, src_off: usize, dst: &Buf, dst_off: usize, bytes: usize) -> anyhow::Result<()> {
            anyhow::ensure!(bytes > 0, "dtod: zero bytes");
            anyhow::ensure!(src_off + bytes <= src.len() && dst_off + bytes <= dst.len(), "dtod: {bytes} bytes out of range");
            Ok(())
        }
        fn memset(&self, _dst: &Buf) -> anyhow::Result<()> { Ok(()) }
        fn mem_info(&self) -> anyhow::Result<(usize, usize)> {
            let total = 8 << 30;
            let free = self.raw_free().saturating_add(self.pool_cached.load(Ordering::Relaxed));
            Ok((free.min(total), total))
        }
        fn growth_driver_free(&self) -> anyhow::Result<Option<usize>> {
            if self.driver_free_unknown.load(Ordering::Relaxed) { return Ok(None); }
            Ok(Some(self.raw_free()))
        }
        fn growth_can_trim(&self) -> bool { self.trim_capable.load(Ordering::Relaxed) }
        fn growth_pool_reclaimable(&self) -> usize { self.pool_cached.load(Ordering::Relaxed) }
        fn sync(&self) -> anyhow::Result<()> { Ok(()) }
        fn trim_pool(&self) -> anyhow::Result<()> {
            self.trim_log.lock().unwrap().push(self.alloc_log.lock().unwrap().len());
            let fail = self.trim_fail.load(Ordering::Relaxed);
            if fail > 0 {
                self.trim_fail.fetch_sub(1, Ordering::Relaxed);
                anyhow::bail!("stub backend injected pool trim failure");
            }
            self.pool_cached.store(0, Ordering::Relaxed);
            Ok(())
        }
        fn graph(&self, _key: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
        fn host_mailbox(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)> {
            let mut v = vec![0u32; words.max(1)].into_boxed_slice();
            let ptr = v.as_mut_ptr();
            let addr = self.next_addr.fetch_add(((words.max(1) * 4) as u64).next_multiple_of(256), Ordering::Relaxed);
            Ok((Buf::new(addr, words.max(1) * 4, v), ptr))
        }
        fn kv_words(&self, n: usize, _hd: usize) -> usize { n }
        fn kv_rows(&self) -> bool { true }
        fn rms_norm_rope_qk_rows_with_params(&self, _q: u64, _qs: usize, _qw: u64, _qo: u64, _nh: usize, _k: u64, _kw: u64, _ko: u64, _nkv: usize, _hd: usize, _eps: f32, _nr: usize, _step: u64, _rope: &RopeParams, _v: u64, _kvt: u64, _nt: usize) -> anyhow::Result<()> { self.ops.fetch_add(1, Ordering::Relaxed); Ok(()) }
        fn attn_rows(&self, _q: u64, _qg: u64, _out: u64, _part: u64, _step: u64, _nh: usize, _nkv: usize, _hd: usize, _scale: f32, _nt: usize, _sink: u64, _win: usize, _kvt: u64, _splits: usize) -> anyhow::Result<()> { self.ops.fetch_add(1, Ordering::Relaxed); Ok(()) }
        fn gemm(&self, _ty: GgmlType, _r: usize, _c: usize, _t: u64, _nt: usize, _x: u64, _xs: usize, _nx: usize, _xr: u64, _y: u64, _ys: usize, _act: i32) -> anyhow::Result<()> { Ok(()) }
        fn int8_gemm(&self, _ty: GgmlType) -> bool { false }
        fn gemm_dense(&self, _w: &GpuTensor, n: usize, _x: u64, _xs: usize, _y: u64, _ys: usize, _act: i32) -> anyhow::Result<()> {
            self.ops.fetch_add(1, Ordering::Relaxed);
            self.log(format!("gemm_dense rows={} cols={} n={n} act={_act}", _w.rows, _w.cols));
            anyhow::ensure!(n > 0, "launch gemm_dense: zero rows");
            Ok(())
        }
        fn gemv(&self, _w: &GpuTensor, _x: u64, _y: u64) -> anyhow::Result<()> { self.ops.fetch_add(1, Ordering::Relaxed); Ok(()) }
        fn gemvn(&self, _w: &GpuTensor, _x: u64, _xs: usize, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn gemvq(&self, _w: &GpuTensor, _x: u64, _xs: usize, _xq: u64, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn moe_gemv(&self, _ty: GgmlType, _r: usize, _c: usize, _w: u64, _s: usize, _ids: u64, _k: usize, _x: u64, _xs: usize, _xg: usize, _y: u64, _pair: Option<(i64, i64)>, _xq: u64) -> anyhow::Result<()> { Ok(()) }
        fn dequant(&self, _w: &GpuTensor, _r: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
        fn quant_xq(&self, _x: u64, _xs: usize, _n: usize, _nt: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm(&self, _x: u64, _xs: usize, _w: u64, _out: u64, _os: usize, _n: usize, r: usize, _eps: f32) -> anyhow::Result<()> {
            self.ops.fetch_add(1, Ordering::Relaxed);
            anyhow::ensure!(r > 0, "launch rms_norm: zero rows");
            Ok(())
        }
        fn rms_norm_q(&self, _x: u64, _xs: usize, _w: u64, _out: u64, _os: usize, _n: usize, r: usize, _eps: f32, _xq: u64, _res: u64) -> anyhow::Result<()> {
            self.ops.fetch_add(1, Ordering::Relaxed);
            anyhow::ensure!(r > 0, "launch rms_norm: zero rows");
            Ok(())
        }
        fn rms_norm_streams(&self, _x: u64, _w: u64, _out: u64, n: usize, hc: usize, nt: usize, _eps: f32, xq: u64) -> anyhow::Result<()> {
            self.ops.fetch_add(1, Ordering::Relaxed);
            self.log(format!("rms_norm_streams n={n} hc={hc} nt={nt} xq={xq}"));
            Ok(())
        }
        fn rms_norm_streams_f16(&self, _x: u64, _w: u64, _out: u64, n: usize, hc: usize, nt: usize, _eps: f32) -> anyhow::Result<bool> {
            self.log(format!("rms_norm_streams_f16 n={n} hc={hc} nt={nt}"));
            Ok(self.prime_f16.load(Ordering::Relaxed))
        }
        fn hc_silu(&self, _x: u64, _sc: f32, n: usize) -> anyhow::Result<()> {
            anyhow::ensure!(n > 0, "launch hc_silu: zero elements");
            Ok(())
        }
        fn hc_mix(&self, _xn: u64, _g: u64, _out: u64, _n: usize, _hc: usize, nt: usize) -> anyhow::Result<()> {
            anyhow::ensure!(nt > 0, "launch hc_mix: zero rows");
            Ok(())
        }
        fn hc_write(&self, _r: u64, _out: u64, _inj: u64, _n: usize, _hc: usize, nt: usize, clear: bool) -> anyhow::Result<()> {
            self.log(format!("hc_write nt={nt} clear={clear}"));
            anyhow::ensure!(nt > 0, "launch hc_write: zero rows");
            Ok(())
        }
        fn hc_write_norm(&self, _r: u64, _out: u64, _inj: u64, _w: u64, _xn: u64, _n: usize, _hc: usize, nt: usize, clear: bool, _eps: f32, cnt: u64, _xq: u64) -> anyhow::Result<()> {
            self.log(format!("hc_write_norm nt={nt} clear={clear} cnt={cnt}"));
            anyhow::ensure!(nt > 0, "launch hc_write_norm: zero rows");
            Ok(())
        }
        fn hc_write_norm_f16(&self, _r: u64, _out: u64, _inj: u64, _w: u64, _xn: u64, _n: usize, _hc: usize, nt: usize, clear: bool, _eps: f32, cnt: u64, _xq: u64) -> anyhow::Result<bool> {
            self.log(format!("hc_write_norm_f16 nt={nt} clear={clear} cnt={cnt}"));
            Ok(self.prime_f16.load(Ordering::Relaxed))
        }
        #[cfg(feature = "cvec")]
        fn cvec_apply(&self, _r: u64, _dir: u64, _s: u64, _on: u64, _mode: i32, _layer: i32, _n: usize, _hc: usize, _nt: usize, _on_stride: i32) -> anyhow::Result<()> { Ok(()) }
        fn argmax_rows(&self, _x: u64, _n: usize, _r: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
        fn l2_norm(&self, _x: u64, _n: usize, _p: usize, _s: usize, _r: usize, _eps: f32) -> anyhow::Result<()> { Ok(()) }
        fn rope_pairs_with_params(&self, _x: u64, _s: usize, _h: usize, _p: usize, _nr: usize, _step: u64, _rope: &RopeParams, _lo: usize, _hi: usize) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm_rope_kv_with_params(&self, _x: u64, _xs: usize, _w: u64, _out: u64, _n: usize, _r: usize, _eps: f32, _p: usize, _nr: usize, _step: u64, _rope: &RopeParams, _v: u64, _kc: u64, _vc: u64) -> anyhow::Result<()> { Ok(()) }
        fn add(&self, _x: u64, _y: u64, _n: usize) -> anyhow::Result<()> { Ok(()) }
        fn swiglu(&self, _g: u64, _u: u64, _n: usize) -> anyhow::Result<()> { Ok(()) }
        fn ssm_gates(&self, _b: u64, _g: u64, _d: u64, _a: u64, _n: usize, _nv: usize) -> anyhow::Result<()> { Ok(()) }
        fn conv_silu(&self, _qkv: u64, _st: u64, _w: u64, _y: u64, _ch: usize, _kw: usize, _nn: usize, _eps: f32) -> anyhow::Result<()> { Ok(()) }
        fn deltanet(&self, _y: u64, _s: u64, _b: u64, _g: u64, _d: u64, _a: u64, _o: u64, _nk: usize, _nv: usize, _i: bool, _dk: usize, _dv: usize, _sc: f32, _t: usize, _ych: usize, _snap: u64, _nsnap: usize) -> anyhow::Result<()> { Ok(()) }
        fn conv_seq(&self, _qkv: u64, _st: u64, _w: u64, _y: u64, _ch: usize, _kw: usize, _t: usize, _snap: u64, _nsnap: usize) -> anyhow::Result<()> { Ok(()) }
        fn dflash2_conv(&self, _x: u64, _dw: u64, _base: u64, _out: u64, _h: usize, _gs: usize, _k: usize, _t: usize, _part: usize) -> anyhow::Result<()> { Ok(()) }
        fn attn_prefill_m(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _out: u64, _step: u64, _t: usize, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _qm: u64, _mw: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { self.ops.fetch_add(1, Ordering::Relaxed); Ok(()) }
        fn moe_combine_seq(&self, _x: u64, _ye: u64, _wts: u64, _inv: u64, _k: usize, _sh: u64, _sg: u64, _n: usize, _t: usize) -> anyhow::Result<()> { Ok(()) }
        fn norm_gate(&self, _o: u64, _w: u64, _z: u64, _n: usize, _h: usize, _eps: f32) -> anyhow::Result<()> { Ok(()) }
        fn kv_store(&self, _k: u64, _v: u64, _kc: u64, _vc: u64, _n: usize, _t: usize, _step: u64, _hd: usize) -> anyhow::Result<()> { self.ops.fetch_add(1, Ordering::Relaxed); Ok(()) }
        fn attn_decode_gq(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _out: u64, _part: u64, _step: u64, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _gq: i32, _nt: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { Ok(()) }
        fn router_topk(&self, _p: u64, _n: usize, _k: usize, _es: f32, _ids: u64, _wts: u64, _t: usize, _sig: bool) -> anyhow::Result<()> { Ok(()) }
        fn moe_route(&self, _p: u64, _n: usize, _k: usize, _es: f32, _tbl: u64, _ids: u64, _wts: u64, _sl: u64, _wh: u64, _h: u64, _mb: u64, _nh: usize, _ho: usize, _step: u64, _t: usize, _pid: u64, _sig: bool, _hid: u64, _hmin: i32) -> anyhow::Result<()> { Ok(()) }
        fn moe_combine(&self, _x: u64, _ye: u64, _w: u64, _k: usize, _sh: u64, _sg: u64, _mb: u64, _yo: usize, _step: u64, _sl: u64, _n: usize, _t: usize) -> anyhow::Result<()> { Ok(()) }
    }

    struct TempFile(std::path::PathBuf);
    impl Drop for TempFile {
        fn drop(&mut self) { let _ = std::fs::remove_file(&self.0); }
    }

    fn write_tiny_qwen3_gguf(tag: &str) -> TempFile {
        let mut kvs = Vec::new();
        let w_s = |b: &mut Vec<u8>, s: &str| { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); };
        let w_kv = |b: &mut Vec<u8>, k: &str, t: u32, p: &[u8]| { w_s(b, k); b.extend(t.to_le_bytes()); b.extend(p); };
        let mut arch_v = Vec::new();
        w_s(&mut arch_v, "qwen3");
        w_kv(&mut kvs, "general.architecture", 8, &arch_v);
        w_kv(&mut kvs, "qwen3.block_count", 4, &1u32.to_le_bytes());
        w_kv(&mut kvs, "qwen3.embedding_length", 4, &64u32.to_le_bytes());
        w_kv(&mut kvs, "qwen3.feed_forward_length", 4, &64u32.to_le_bytes());
        w_kv(&mut kvs, "qwen3.attention.head_count", 4, &1u32.to_le_bytes());
        w_kv(&mut kvs, "qwen3.attention.head_count_kv", 4, &1u32.to_le_bytes());
        w_kv(&mut kvs, "qwen3.attention.key_length", 4, &64u32.to_le_bytes());
        w_kv(&mut kvs, "qwen3.attention.layer_norm_rms_epsilon", 6, &1e-6f32.to_le_bytes());

        let mut hdr = Vec::new();
        let mut body = Vec::new();
        let mut add_t = |name: &str, dims: &[u64]| {
            w_s(&mut hdr, name);
            hdr.extend((dims.len() as u32).to_le_bytes());
            for &d in dims { hdr.extend(d.to_le_bytes()); }
            hdr.extend(0u32.to_le_bytes()); // F32
            hdr.extend((body.len() as u64).to_le_bytes());
            let n: usize = dims.iter().product::<u64>() as usize;
            body.resize(body.len() + n * 4, 0);
            while body.len() % 32 != 0 { body.push(0); }
        };
        add_t("token_embd.weight", &[64, 16]);
        add_t("output_norm.weight", &[64]);
        add_t("output.weight", &[64, 16]);
        add_t("blk.0.attn_norm.weight", &[64]);
        add_t("blk.0.ffn_norm.weight", &[64]);
        add_t("blk.0.attn_q_norm.weight", &[64]);
        add_t("blk.0.attn_k_norm.weight", &[64]);
        add_t("blk.0.attn_q.weight", &[64, 64]);
        add_t("blk.0.attn_k.weight", &[64, 64]);
        add_t("blk.0.attn_v.weight", &[64, 64]);
        add_t("blk.0.attn_output.weight", &[64, 64]);
        add_t("blk.0.ffn_gate.weight", &[64, 64]);
        add_t("blk.0.ffn_up.weight", &[64, 64]);
        add_t("blk.0.ffn_down.weight", &[64, 64]);

        let mut gg = Vec::new();
        gg.extend(b"GGUF");
        gg.extend(3u32.to_le_bytes());
        gg.extend(14u64.to_le_bytes());
        gg.extend(8u64.to_le_bytes());
        gg.extend(kvs);
        gg.extend(hdr);
        while gg.len() % 32 != 0 { gg.push(0); }
        gg.extend(body);

        let path = std::env::temp_dir().join(format!("strata_prefill_slots_{}_{}.gguf", tag, std::process::id()));
        std::fs::write(&path, &gg).unwrap();
        TempFile(path)
    }

    #[test]
    fn prefill_packs_cpu_rows_after_gpu_rows_without_reordering_each_group() {
        let off = [0, 3, 5, 5, 6, 10];
        assert_eq!(pack_expert_rows(&off, &[0, 3]), [6..9, 0..2, 2..2, 9..10, 2..6]);
        assert_eq!(pack_expert_rows(&off, &[]), [0..3, 3..5, 5..5, 5..6, 6..10]);
    }

    #[test]
    fn prefill_cpu_split_uses_routed_rows_and_keeps_staged_experts_on_gpu_first() {
        let off = [0, 3, 4, 5, 15, 16];
        let mut missed = vec![0, 1, 2, 3, 4];
        assert_eq!(split_cpu_experts(&mut missed, &off, &[0, 1], 0.4, false, false), [2, 4]);
        assert_eq!(missed, [0, 1, 3]);
    }

    #[test]
    fn prefill_cpu_split_can_probe_a_small_batch_without_changing_fixed_shares() {
        let off = [0, 1, 4];
        let mut missed = vec![0, 1];
        assert!(split_cpu_experts(&mut missed, &off, &[], 0.02, true, true).is_empty());
        assert_eq!(split_cpu_experts(&mut missed, &off, &[], 0.02, false, true), [0]);
        assert_eq!(missed, [1]);
    }

    #[test]
    fn cancelled_prefill_stops_at_boundary_and_slot_can_retry() {
        let path = write_tiny_qwen3_gguf("cancel_prompt");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut g = GpuModel::load_slots(&m, StubBackend::new(), 128, 4, 0, 5).unwrap();
        let ids: Vec<u32> = (0..100).map(|i| i % 16).collect();
        let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let result = crate::serve::PrefillWatch::Flag(flag.clone()).run(|| {
            g.prefill_cached_with(&ids, 0, 99, &mut |_| {
                flag.store(true, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            })
        });
        assert!(result.unwrap_err().is::<crate::serve::ClientGone>());
        assert!((1..99).contains(&g.slot_position(0)));
        assert!(g.slot_saved(0).0.is_empty());
        // The fork's live-prefix reuse resumes the tokens completed before the cancellation.
        let resumed = g.slot_position(0);
        assert_eq!(g.prefill_cached(&ids, 0, 99).unwrap().1, resumed);
        assert_eq!(g.slot_position(0), ids.len());
    }

    #[test]
    fn cancelled_prefill_in_a_batch_does_not_cancel_its_neighbor() {
        let path = write_tiny_qwen3_gguf("cancel_batch");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut g = GpuModel::load_slots(&m, StubBackend::new(), 128, 4, 0, 5).unwrap();
        let ids: Vec<u32> = (0..100).map(|i| i % 16).collect();
        let jobs = [(1, 1, None, &ids[..], 0, 99), (0, 2, None, &ids[..], 0, 99)];
        let cancel = std::cell::Cell::new(false);
        let result = g.prefill_slots_cancellable(&jobs, &mut |_| { cancel.set(true); Ok(()) },
            &|i| i == 0 && cancel.get()).unwrap();
        assert!(result[0].as_ref().unwrap_err().is::<crate::serve::ClientGone>());
        assert_eq!(g.slot_position(1), 0);
        assert!(g.slot_saved(1).0.is_empty());
        assert!(!result[1].as_ref().unwrap().0.is_empty());
        assert_eq!(g.slot_position(0), ids.len());
        assert_eq!(g.slot_saved(0).0, &ids[..99]);
        g.use_slot(1);
        assert_eq!(g.prefill_cached(&ids, 0, 99).unwrap().1, 0);
    }

    /// An error from `between` (a card that failed for good while other slots decoded) ends a batched prompt at once.
    #[test]
    fn an_error_between_two_chunks_ends_a_batched_prefill() {
        let path = write_tiny_qwen3_gguf("between_error");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load_slots(&m, StubBackend::new(), 64, 4, 0, 5).unwrap();
        assert!(gm.batch_cap() > 0);
        let ids: Vec<u32> = (0..30).map(|i| i % 16).collect();
        let mut calls = 0;
        let r = gm.prefill_slots(&[(0, 0, None, &ids, 0, 0), (1, 0, None, &ids, 0, 0)], &mut |_| { calls += 1; anyhow::bail!("lost") });
        assert!(r.unwrap_err().to_string().contains("lost"));
        assert_eq!(calls, 1);
    }

    /// Under `--parallel`, `between` runs `Sched::run`. When only a shifted image slot (`rope_offset != 0`) decodes
    /// alone in `lone`, `Sched::run` leaves `self.cur` on that shifted slot, so `prefill_slots` must make an unshifted
    /// job slot current again before calling `batch_rows` for the next chunk.
    #[test]
    fn prefill_slots_restores_unshifted_slot_after_between_switches_to_shifted_slot() {
        let path = write_tiny_qwen3_gguf("shifted");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        // ns > STEP_ROWS (4) enables `Batch` (`batch_cap() > 0`) for `prefill_slots`.
        let mut gm = GpuModel::load_slots(&m, StubBackend::new(), 64, 4, 0, 5).unwrap();
        assert!(gm.batch_cap() > 0);

        // Slot 0 holds an image prompt with a non-zero RoPE offset.
        gm.use_slot(0);
        gm.rope_offset = 7;

        let p1 = [1u32, 2, 3, 4, 5];
        let p2 = [6u32, 7, 8, 9, 10];
        let jobs = [(1usize, 0u64, None, &p1[..], 0usize, 4usize), (2usize, 0u64, None, &p2[..], 0usize, 4usize)];
        let mut between_calls = 0usize;
        let out = gm.prefill_slots(&jobs, &mut |g| {
            between_calls += 1;
            g.use_slot(0);
            Ok(())
        }).unwrap().into_iter().map(|r| r.unwrap()).collect::<Vec<_>>();
        assert_eq!(out.len(), 2);
        assert_eq!(between_calls, 2);
        assert_eq!(gm.slot_pos(1), p1.len());
        assert_eq!(gm.slot_pos(2), p2.len());
        assert_eq!(gm.slot_pos(0), 0);
        assert!(gm.slot_shifted(0), "slot 0's rope_offset must remain intact");
        assert!(!gm.slot_shifted(gm.cur), "prefill_slots must leave an unshifted slot current");

        // Follow-up batched decode on the prefilled slots must also succeed.
        let dec = gm.step_batch(&[(1, 11, true), (2, 12, true)]).unwrap();
        assert_eq!(dec.len(), 2);
        assert_eq!(gm.slot_pos(1), p1.len() + 1);
        assert_eq!(gm.slot_pos(2), p2.len() + 1);
    }

    /// The saved-state boundary (`keep`) and the slot's live sequence are different lengths: prefilling four tokens
    /// with `keep = 3` saves the first three tokens while the fourth token is still prefilled into the live sequence.
    /// A continuation whose own `keep` covers all four live tokens must reuse four, not the three-token saved prefix
    /// (issue #168; the batched prefill parity test's prompt 2).
    #[test]
    fn prefill_cached_reuses_live_tail_beyond_saved_boundary() {
        let path = write_tiny_qwen3_gguf("live_tail_reuse");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load_slots(&m, StubBackend::new(), 64, 4, 0, 2).unwrap();
        gm.use_slot(1);
        gm.owner = 0;
        gm.conversation = None;
        let seeded = [1u32, 2, 3, 4];
        let (_, reused) = gm.prefill_cached(&seeded, 0, 3).unwrap();
        assert_eq!(reused, 0, "the first prefill of the slot reuses nothing");
        assert_eq!(gm.saved_ids, seeded[..3], "keep = 3 saves the first three tokens as the saved boundary");
        assert_eq!(gm.slot_tokens(1), &seeded[..], "the keep tail is still prefilled into the live sequence");
        let continuation = [1u32, 2, 3, 4, 5];
        let (_, reused) = gm.prefill_cached(&continuation, 0, 4).unwrap();
        assert_eq!(reused, 4, "the continuation reuses all four live tokens, not just the three saved tokens");
    }

    /// The unified prefill entry (`--kv-unified`, `kv_budget > 0`) resets the reply state like `cache_begin`: a mark
    /// left by the previous reply must not survive into the next sequence, or `keep_reply` could match it against a
    /// later reply (F7 of the 1.7.0 sync). The saved prefix is extended (not reset), so only the entry's own reset
    /// clears the fields: without it `reply_mark` keeps its stale value.
    #[test]
    fn unified_prefill_entry_resets_reply_state() {
        let path = write_tiny_qwen3_gguf("reply_reset");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load_slots_kv(&m, StubBackend::new(), 1024, 4, 0, 2, true).unwrap();
        assert!(gm.kv_unified());
        // A previous reply left a mark behind.
        gm.reply_base = vec![9, 9];
        gm.reply_mark = 7;
        // A saved prefix the next prompt extends: the unified entry restores it without resetting the slot.
        let saved = vec![1u32, 2, 3];
        gm.saved_ids = saved.clone();
        gm.saved_pos = saved.len();
        gm.saved_scope = gm.request_scope();
        let tokens = [1u32, 2, 3, 4, 5];
        let (_, reused) = gm.prefill_cached(&tokens, 0, 3).unwrap();
        assert_eq!(reused, saved.len(), "the saved prefix is reused");
        assert_eq!(gm.reply_mark, 0, "the unified prefill entry must reset the reply mark");
        assert_eq!(gm.reply_base, tokens.to_vec(), "the reply base is rebuilt from the prompt");
    }

    /// Under `--kv-unified`, a prompt that diverges from the slot's saved prefix must park that prefix in the
    /// bounded host-RAM pool instead of dropping it, and a later request that returns to it must reuse it from RAM.
    /// The parked entry keeps the `Scope` that created it; a different owner or an explicit conversation id cannot
    /// use it, and a small `cache_ram` evicts the least recently used state. This is the CPU form of the A→B→A
    /// agentic workload (issue #189): before the fix `cache_begin_unified` never parks or unparks, so returning to A
    /// re-prefills it from the two-token live common prefix (or from zero).
    #[test]
    fn unified_park_reuses_a_diverged_prefix() {
        use crate::gpu_model::Scope;
        let path = write_tiny_qwen3_gguf("unified_park");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load_slots_kv(&m, StubBackend::new(), 1024, 4, 0, 2, true).unwrap();
        assert!(gm.kv_unified());
        gm.cache_ram = 8 << 20;

        let a = [1u32, 2, 3, 4, 5];
        let b = [1u32, 2, 9, 9, 9];
        gm.owner = 0;
        gm.conversation = None;
        // Save A, diverge to B, then return to A.
        assert_eq!(gm.prefill_cached(&a, 0, 4).unwrap().1, 0);
        assert_eq!(gm.saved_ids, a[..4]);
        let (_, rb) = gm.prefill_cached(&b, 0, 4).unwrap();
        assert_eq!(rb, 2, "only A's first two tokens are a common prefix with B");
        assert_eq!(gm.saved_ids, b[..4]);
        assert_eq!(gm.parked.len(), 1, "the diverging prefix must be parked in host RAM");
        assert_eq!(gm.parked.entries()[0].ids, a[..4]);
        assert_eq!(gm.parked.entries()[0].scope, Scope::new(0, None));
        let (_, ra) = gm.prefill_cached(&a, 0, 4).unwrap();
        assert_eq!(ra, 4, "the parked A prefix must be reused, not re-prefilled");
        assert_eq!(gm.saved_ids, a[..4]);
        let hits = gm.parked_cache_snapshot();
        assert_eq!((hits.hits, hits.restores), (1, 1), "a successful RAM restore counts as one hit and one restore");
        assert!(hits.bytes > 0 && hits.bytes <= hits.capacity_bytes && hits.capacity_bytes == (8 << 20));

        // A different owner cannot use the unscoped parked state.
        gm.owner = 1;
        let (_, rx) = gm.prefill_cached(&[7u32, 8, 9, 10, 11], 0, 4).unwrap();
        assert_eq!(rx, 0, "a foreign owner must not reuse the parked prefix");
        assert!(gm.parked.iter().any(|p| p.ids == a[..4] && p.scope.owner == 0),
            "a scope mismatch must leave the parked state in place");

        // An explicit conversation is a separate namespace.
        gm.owner = 0;
        gm.conversation = Some("chat-1".into());
        let (_, ry) = gm.prefill_cached(&a, 0, 4).unwrap();
        assert!(ry < 4, "an explicit conversation must not reuse the unscoped parked state");
        gm.conversation = None;

        // A small cache_ram evicts the least recently used state (the cap counts copied payload bytes).
        gm.prefill_cached(&a, 0, 4).unwrap();
        let _ = gm.park();
        gm.cache_ram = gm.parked.entries()[0].bytes();
        gm.prefill_cached(&b, 0, 4).unwrap();
        let _ = gm.park();
        assert_eq!(gm.parked.len(), 1, "the pool must stay within cache_ram");
        assert_eq!(gm.parked.entries()[0].ids, b[..4], "the least recently parked state must be evicted");
    }

    /// S7 regression: a Qwen4 reasoning-effort switch A→B uses another free slot (the same-slot divergence path
    /// would park A by itself); the outgoing variant's idle saved prefix must be retained in L2 by the preservation
    /// helper. Clearing A's resident slot then switching back to A must reuse the parked exact-scope prefix, prefill
    /// only the suffix and match a fresh run's logits and state. Without retention, the switch-back reuses 0 tokens.
    #[test]
    fn variant_switch_retains_outgoing_prefix_for_warm_return() {
        use crate::gpu_model::Scope;
        let path = write_tiny_qwen3_gguf("variant_retain_aba");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 1024, 4, 0, 3, true).unwrap();
        assert!(gm.kv_unified());
        gm.cache_ram = 8 << 20;
        let (owner, conv) = (7u64, Some("variant-aba"));
        let scope = Scope::new(owner, conv);
        gm.owner = owner;
        gm.conversation = conv.map(str::to_string);

        // A (high effort) installs its saved prefix in slot 0.
        let a = [1u32, 2, 3, 4, 5, 6, 7, 8];
        let a_saved = a[..6].to_vec();
        gm.use_slot(0);
        let (_, ra) = gm.prefill_cached(&a, 0, 6).unwrap();
        assert_eq!(ra, 0);
        assert_eq!(gm.slot_saved(0).0, &a_saved[..]);
        assert_eq!(gm.slot_saved_scope(0), &scope);

        // B (low effort) has no compatible prefix and takes another free slot.
        let b = [20u32, 21, 22, 23, 24, 25, 26, 27];
        gm.use_slot(1);
        let (_, rb) = gm.prefill_cached(&b, 0, 6).unwrap();
        assert_eq!(rb, 0, "A's variant prefix must not be reused for B");
        assert!(gm.parked.iter().all(|p| p.ids != a_saved),
            "with B on another slot, A is resident but not yet in L2 (the S7 bug)");

        // Scheduler transition preservation helper: snapshots the idle outgoing slot into the bounded L2 pool.
        assert_eq!(gm.park_variant_prefixes(&[0]), vec![0]);
        assert!(gm.parked.iter().any(|p| p.ids == a_saved && p.scope == scope),
            "A's saved prefix must enter the L2 pool with its exact scope");

        // Clear A's resident slot so only the L2 copy can answer the switch back to A.
        gm.use_slot(0);
        gm.reset().unwrap();
        assert!(gm.slot_tokens(0).is_empty() && gm.slot_saved(0).0.is_empty());

        // Switch back to A with a prompt continuing the saved prefix (keep = 8, suffix beyond the 6 saved tokens).
        let mut a_back = a_saved.clone();
        a_back.extend([31u32, 32, 33, 34]);
        let keep = 8;
        gm.use_slot(0);
        gm.owner = owner;
        gm.conversation = conv.map(str::to_string);
        let before = gm.parked_cache_snapshot();
        let ops_before = control.ops();
        let (logits, reused) = gm.prefill_cached(&a_back, 0, keep)
            .unwrap_or_else(|e| panic!("switch back to A failed: {e:#}"));
        let switch_ops = control.ops() - ops_before;
        assert_eq!(reused, a_saved.len(), "A must warm-restore exactly its saved prefix from L2");
        let after = gm.parked_cache_snapshot();
        assert_eq!((after.hits - before.hits, after.restores - before.restores, after.misses - before.misses),
            (1, 1, 0), "the RAM restore is one hit and one restore, no miss");
        assert!(gm.parked.iter().all(|p| p.ids != a_saved), "an accepted restore consumes the parked copy");
        assert_eq!(gm.slot_tokens(0), &a_back[..]);
        assert_eq!(gm.slot_saved(0).0, &a_back[..keep]);

        // Fresh-run parity: a clean model prefills the whole switch-back prompt; logits and state must match.
        let oracle_path = write_tiny_qwen3_gguf("variant_retain_aba_oracle");
        let oracle_gg = Gguf::open(&oracle_path.0).unwrap();
        let oracle_m = Model::load(&oracle_gg).unwrap();
        let (oracle_backend, oracle_control) = StubBackend::new_with_control();
        let mut oracle = GpuModel::load_slots_kv(&oracle_m, oracle_backend, 1024, 4, 0, 3, true).unwrap();
        oracle.cache_ram = 8 << 20;
        oracle.owner = owner;
        oracle.conversation = conv.map(str::to_string);
        let oracle_ops_before = oracle_control.ops();
        let (fresh_logits, fresh_reused) = oracle.prefill_cached(&a_back, 0, keep).unwrap();
        let fresh_ops = oracle_control.ops() - oracle_ops_before;
        assert_eq!(fresh_reused, 0);
        assert_eq!(logits, fresh_logits, "restored switch-back logits must match a fresh run of A");
        assert_eq!(gm.slot_tokens(0), oracle.slot_tokens(0));
        assert_eq!(gm.slot_saved(0), oracle.slot_saved(0));
        assert_eq!(gm.slot_pos(0), oracle.slot_pos(0));
        assert!(switch_ops > 0 && switch_ops < fresh_ops,
            "suffix-only prefill must do less forward work than the full fresh prompt: {switch_ops} vs {fresh_ops}");
    }

    /// An infeasible unified restore must fail cleanly: the parked candidate stays in the pool and the target slot
    /// keeps its own (short) saved state, so no stale KV from the parked prefix is installed. The stub's injected
    /// allocation failure models a full card when `unpark_unified` tries to regrow the slot for the parked tokens.
    #[test]
    fn unified_park_infeasible_restore_keeps_the_candidate_and_no_stale_slot() {
        let path = write_tiny_qwen3_gguf("unified_park_fail");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 1024, 4, 0, 2, true).unwrap();
        gm.cache_ram = 8 << 20;
        let base = gm.kv0;

        let a: Vec<u32> = (0..700).collect();
        let ak = a.len() - 1;
        let b = [1u32, 2, 9, 9, 9];
        gm.owner = 0;
        gm.conversation = None;
        gm.prefill_cached(&a, 0, ak).unwrap();
        assert!(gm.kv_cap[0] > base, "A must have grown the slot");
        // A short divergence parks the grown A state and shrinks the slot back to base.
        gm.prefill_cached(&b, 0, 4).unwrap();
        assert_eq!(gm.kv_cap[0], base);
        assert!(gm.parked.iter().any(|p| p.ids == a[..ak]), "A was not parked");

        // Now fail any real growth allocation: the restore cannot fit and must not install stale rows.
        control.arm_fail_min(1024);
        let err = gm.prefill_cached(&a, 0, ak).unwrap_err();
        assert!(!err.to_string().is_empty(), "a full card must fail the restore");
        control.disarm();
        assert!(gm.parked.iter().any(|p| p.ids == a[..ak]), "the candidate must survive a failed restore");
        assert_ne!(gm.saved_ids.as_slice(), &a[..ak], "the failed restore must not install the parked prefix");
        // The install, the staged rollback and the base rebuild all hit the injected failure, so the slot is
        // poisoned: `kv_need_plan` now refuses it until `reset()` rebuilds it (issue #191).
        assert!(gm.kv_invalid[0], "a failed growth with no feasible rebuild must poison the slot");
        assert!(gm.saved_ids.is_empty() && gm.history.is_empty(), "a poisoned slot keeps no stale live state");

        // Retry the same prompt on the same slot now that VRAM is available again. Before the fix the parked-prefix
        // branch entered `unpark_unified` -> `kv_need_plan`, which rejected the invalid slot before the divergence
        // branch's `reset()` could rebuild it, so this call failed. The fix rebuilds the slot at base first and then
        // restores the still-valid parked candidate (or, if that no longer fits, re-prefills A from zero).
        let (logits, reused) = gm.prefill_cached(&a, 0, ak)
            .unwrap_or_else(|e| panic!("retry on a poisoned slot failed: {e:#}"));
        assert_eq!(reused, ak, "the retry must rebuild the slot and then restore the still-valid parked prefix");
        assert!(!gm.kv_invalid[0], "a successful retry must leave the slot coherent");
        assert!(gm.kv_cap[0] > base, "the slot must be grown again for A");
        assert_eq!(gm.saved_ids.as_slice(), &a[..ak], "no stale rows from B may survive the retry");
        assert!(!gm.parked.iter().any(|p| p.ids == a[..ak]), "an accepted retry consumes the candidate");

        // State and output parity with a fresh prefill of A on a clean model (StubBackend logits are deterministic).
        let oracle_path = write_tiny_qwen3_gguf("unified_park_fail_oracle");
        let oracle_gg = Gguf::open(&oracle_path.0).unwrap();
        let oracle_m = Model::load(&oracle_gg).unwrap();
        let mut oracle = GpuModel::load_slots_kv(&oracle_m, StubBackend::new(), 1024, 4, 0, 2, true).unwrap();
        oracle.cache_ram = 8 << 20;
        let (fresh_logits, _) = oracle.prefill_cached(&a, 0, ak).unwrap();
        assert_eq!(logits, fresh_logits, "retry logits must match a fresh prefill of A");
        assert_eq!(gm.saved_ids, oracle.saved_ids, "retry state must match a fresh prefill of A");
        assert_eq!(gm.saved_pos, oracle.saved_pos);
        assert_eq!(gm.history, oracle.history);
    }

    /// LRU is based on access, not insertion: with two entries under a two-entry byte budget, scoring a matching A
    /// makes B the least recently used state, so inserting C evicts B and keeps A. On the base vector,
    /// `best_parked_prefix` did not touch A and insertion order evicted A instead (issue #213).
    #[test]
    fn prompt_cache_lru_touches_scored_prefix_before_eviction() {
        let path = write_tiny_qwen3_gguf("prompt_cache_lru");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
        gm.cache_ram = 8 << 20;
        gm.owner = 0;
        gm.conversation = None;
        let a = [1u32, 2, 3, 4, 5];
        let b = [9u32, 8, 7, 6, 5];
        let c = [11u32, 12, 13, 14, 15];
        // A is saved, B diverges at the first token and parks A, then parking the saved B puts two entries in the pool.
        assert_eq!(gm.prefill_cached(&a, 0, 4).unwrap().1, 0);
        assert_eq!(gm.prefill_cached(&b, 0, 4).unwrap().1, 0);
        gm.park().unwrap();
        assert_eq!(gm.parked.len(), 2, "A and B form a two-entry pool");
        let entry_bytes = gm.parked.iter().next().unwrap().bytes();
        assert!(gm.parked.iter().all(|p| p.bytes() == entry_bytes), "A and B have the same copied payload size");
        gm.cache_ram = 2 * entry_bytes;
        // Score a matching A: this must advance A's last_used so B, not A, is the next LRU victim. Scoring is a
        // probe, not a real cache use: it must not count a hit or a restore.
        assert_eq!(gm.best_parked_prefix(0, None, &a, 4).map(|(n, _)| n), Some(4));
        let probe = gm.parked_cache_snapshot();
        assert_eq!((probe.hits, probe.restores), (0, 0), "a scoring probe is not a cache hit");
        // Insert C by parking the current saved boundary with C's tokens (same token-row shape and payload size).
        gm.saved_ids = c[..4].to_vec();
        gm.saved_pos = 4;
        gm.saved_scope = crate::gpu_model::Scope::new(0, None);
        gm.park().unwrap();
        assert_eq!(gm.parked.len(), 2, "the pool must stay within the two-entry cap");
        let ids: Vec<Vec<u32>> = gm.parked.iter().map(|p| p.ids.clone()).collect();
        assert!(ids.iter().any(|p| p == &c[..4]), "C must be resident");
        assert!(ids.iter().any(|p| p == &a[..4]), "the scored A must survive");
        assert!(!ids.iter().any(|p| p == &b[..4]), "the unscored B must be evicted");
        assert!(gm.parked.iter().map(|p| p.bytes()).sum::<usize>() <= gm.cache_ram);
        let evicted = gm.parked_cache_snapshot();
        assert_eq!(evicted.evictions, 1, "only the budget-driven LRU removal is an eviction");
        assert_eq!((evicted.entries, evicted.bytes, evicted.capacity_bytes),
            (2, 2 * entry_bytes as u64, gm.cache_ram as u64));
    }

    /// Exact owner + conversation scoping on the pool lookup: foreign scopes are misses that leave the parked entry
    /// available, and returning to the matching scope restores it from RAM.
    #[test]
    fn prompt_cache_pool_scope_isolation_keeps_entry() {
        use crate::gpu_model::Scope;
        let path = write_tiny_qwen3_gguf("prompt_cache_scope");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
        gm.cache_ram = 8 << 20;
        gm.owner = 0;
        gm.conversation = None;
        let a = [1u32, 2, 3, 4, 5];
        let b = [9u32, 8, 7, 6, 5];
        gm.prefill_cached(&a, 0, 4).unwrap();
        gm.prefill_cached(&b, 0, 4).unwrap();
        assert_eq!(gm.parked.len(), 1);
        assert!(gm.best_parked_prefix(1, None, &a, 4).is_none(), "another owner must miss");
        assert!(gm.best_parked_prefix(0, Some("chat-1"), &a, 4).is_none(), "an explicit conversation must miss");
        assert!(gm.best_parked_prefix(0, Some("chat-2"), &a, 4).is_none(), "another conversation must miss");
        assert_eq!(gm.parked.len(), 1, "scope misses must keep the entry available");
        assert!(gm.parked.iter().any(|p| p.ids == a[..4] && p.scope == Scope::new(0, None)));
        assert_eq!(gm.best_parked_prefix(0, None, &a, 4).map(|(n, _)| n), Some(4));
        // A different conversation must not reuse the unscoped parked prefix and leaves it parked.
        gm.conversation = Some("chat-1".into());
        let (_, r) = gm.prefill_cached(&a, 0, 4).unwrap();
        assert!(r < 4, "an explicit conversation must not reuse the unscoped parked state");
        assert!(gm.parked.iter().any(|p| p.ids == a[..4] && p.scope == Scope::new(0, None)),
            "the unscoped entry must remain after a conversation miss");
        // The unscoped conversation restores the still-parked A prefix from RAM.
        gm.conversation = None;
        let (_, r) = gm.prefill_cached(&a, 0, 4).unwrap();
        assert_eq!(r, 4, "the unscoped parked prefix must be reused");
    }

    /// A parked state whose buffers do not match the model's shape is a cache miss: it is skipped by lookup and
    /// stays in the pool untouched, never selected and failed mid-copy.
    #[test]
    fn prompt_cache_incompatible_shape_is_a_miss_and_keeps_candidate() {
        let path = write_tiny_qwen3_gguf("prompt_cache_shape_miss");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
        gm.cache_ram = 8 << 20;
        let a = [1u32, 2, 3, 4, 5];
        gm.prefill_cached(&a, 0, 4).unwrap();
        let mut pk = gm.snapshot_saved(usize::MAX).unwrap().unwrap();
        assert_eq!(pk.ids, a[..4]);
        pk.parts[0].kv[0].push(0); // change the KV copy length: the row shape no longer fits this model
        let corrupted_bytes = pk.bytes();
        let corrupted_kv_len = pk.parts[0].kv[0].len();
        gm.insert_parked(pk);
        gm.reset().unwrap();
        assert_eq!(gm.parked.len(), 1);
        let before = gm.parked_cache_snapshot();
        let (_, reused) = gm.prefill_cached(&a, 0, 4).unwrap();
        assert_eq!(reused, 0, "an incompatible-shape entry must be a cache miss");
        let after = gm.parked_cache_snapshot();
        assert_eq!(after.misses - before.misses, 1);
        assert_eq!(after.hits, before.hits);
        assert_eq!(after.miss_reason(crate::gpu_model::ParkedMissReason::Capacity)
            - before.miss_reason(crate::gpu_model::ParkedMissReason::Capacity), 1,
            "a same-scope prefix candidate that does not fit is a capacity miss");
        assert_eq!(gm.parked.len(), 1, "the incompatible entry must remain parked");
        assert!(gm.parked.iter().any(|p| p.ids == a[..4] && p.bytes() == corrupted_bytes
            && p.parts[0].kv[0].len() == corrupted_kv_len), "the incompatible entry must stay untouched");
    }

    /// Miss classification at the real cache-use boundary is read-only and bounded: disabled, scope mismatch,
    /// divergence position and capacity are only recorded when provable; a cold empty pool adds an aggregate miss
    /// without inventing a reason; a real restore increments both hit and restore only after installation succeeds.
    #[test]
    fn parked_cache_miss_reasons_are_bounded_and_aggregate_when_unprovable() {
        use crate::gpu_model::ParkedMissReason;
        let path = write_tiny_qwen3_gguf("parked_miss_reasons");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let a = [1u32, 2, 3, 4, 5];
        let b = [9u32, 8, 7, 6, 5];

        // Disabled: cache_ram = 0 is provable even with an empty pool.
        let mut off = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
        off.cache_ram = 0;
        off.owner = 0;
        let (_, r) = off.prefill_cached(&a, 0, 4).unwrap();
        assert_eq!(r, 0);
        let s = off.parked_cache_snapshot();
        assert_eq!((s.hits, s.misses, s.restores, s.entries, s.capacity_bytes), (0, 1, 0, 0, 0));
        assert_eq!(s.miss_reason(ParkedMissReason::Disabled), 1);
        assert_eq!(s.miss_reasons.iter().sum::<u64>(), 1);

        let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
        gm.cache_ram = 8 << 20;
        gm.owner = 0;
        gm.conversation = None;
        // Cold/empty enabled pool: aggregate miss only, no invented reason.
        gm.prefill_cached(&a, 0, 4).unwrap();
        let s = gm.parked_cache_snapshot();
        assert_eq!((s.hits, s.misses, s.restores, s.entries), (0, 1, 0, 0));
        assert_eq!(s.miss_reasons, [0; 4], "a cold empty pool has no provable reason");
        // Divergence parks A; a foreign owner presenting A's exact tokens is a provable scope mismatch.
        gm.prefill_cached(&b, 0, 4).unwrap();
        assert_eq!(gm.parked.len(), 1);
        let before = gm.parked_cache_snapshot();
        gm.owner = 1;
        let (_, r) = gm.prefill_cached(&a, 0, 4).unwrap();
        assert_eq!(r, 0, "another owner cannot reuse A");
        let after = gm.parked_cache_snapshot();
        assert_eq!((after.hits - before.hits, after.restores - before.restores, after.misses - before.misses), (0, 0, 1));
        assert_eq!(after.miss_reason(ParkedMissReason::ScopeMismatch)
            - before.miss_reason(ParkedMissReason::ScopeMismatch), 1);
        assert_eq!(after.miss_reasons.iter().sum::<u64>() - before.miss_reasons.iter().sum::<u64>(), 1);

        // A same-scope prompt that diverges from every parked prefix is a provable divergence_position miss.
        gm.owner = 0;
        let before = gm.parked_cache_snapshot();
        let c = [21u32, 22, 23, 24, 25];
        let (_, r) = gm.prefill_cached(&c, 0, 4).unwrap();
        assert_eq!(r, 0);
        let after = gm.parked_cache_snapshot();
        assert_eq!(after.misses - before.misses, 1);
        assert_eq!(after.miss_reason(ParkedMissReason::DivergencePosition)
            - before.miss_reason(ParkedMissReason::DivergencePosition), 1);

        // Returning to A reuses the parked prefix: one hit and one restore, with no miss for this request.
        let before = gm.parked_cache_snapshot();
        let (_, r) = gm.prefill_cached(&a, 0, 4).unwrap();
        assert_eq!(r, 4, "A must come back from the parked pool");
        let after = gm.parked_cache_snapshot();
        assert_eq!((after.hits - before.hits, after.restores - before.restores, after.misses - before.misses), (1, 1, 0));
        assert_eq!(after.miss_reasons, before.miss_reasons, "a hit does not add a miss reason");
    }

    /// Exact copied-payload accounting, duplicate/prefix replacement, and an oversized entry rejected without
    /// flushing residents under the global `cache_ram` cap.
    #[test]
    fn prompt_cache_bytes_accounting_replacement_and_oversized_miss() {
        let path = write_tiny_qwen3_gguf("prompt_cache_bytes");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
        gm.cache_ram = 8 << 20;
        let a = [1u32, 2, 3, 4, 5];
        gm.prefill_cached(&a, 0, 4).unwrap();
        let pk = gm.snapshot_saved(usize::MAX).unwrap().unwrap();
        let payload: usize = pk.parts.iter().flat_map(|p| p.slot.iter().chain(&p.kv)).map(Vec::len).sum();
        assert_eq!(pk.bytes(), payload, "entry bytes are exactly the copied slot+KV payload");
        let bytes_a = payload;
        // Inserting the same state twice replaces the duplicate, so the total stays exactly one copy.
        gm.insert_parked(pk);
        let pk2 = gm.snapshot_saved(usize::MAX).unwrap().unwrap();
        gm.insert_parked(pk2);
        assert_eq!(gm.parked.len(), 1);
        assert_eq!(gm.parked.iter().map(|p| p.bytes()).sum::<usize>(), bytes_a);
        // A shorter non-sys state followed by a longer continuation is shadowed by the longer state.
        let short = [1u32, 2, 3, 4, 5, 6];
        gm.saved_ids = short[..4].to_vec();
        gm.saved_pos = 4;
        gm.saved_scope = crate::gpu_model::Scope::new(0, None);
        let short_entry = gm.snapshot_saved(usize::MAX).unwrap().unwrap();
        let short_bytes = short_entry.bytes();
        gm.saved_ids = short.to_vec();
        gm.saved_pos = short.len();
        let long_entry = gm.snapshot_saved(usize::MAX).unwrap().unwrap();
        let long_bytes = long_entry.bytes();
        assert!(long_bytes > short_bytes);
        gm.parked = Default::default();
        gm.insert_parked(short_entry);
        gm.insert_parked(long_entry);
        assert_eq!(gm.parked.len(), 1, "the longer state shadows the non-sys prefix");
        assert!(gm.parked.iter().any(|p| p.ids == short));
        assert_eq!(gm.parked.iter().map(|p| p.bytes()).sum::<usize>(), long_bytes);
        // With room for one current state, an entry larger than the cap is a miss and must not flush the resident.
        gm.cache_ram = long_bytes;
        gm.saved_ids = vec![7u32; 8];
        gm.saved_pos = 8;
        let oversized = gm.snapshot_saved(usize::MAX).unwrap().unwrap();
        assert!(oversized.bytes() > gm.cache_ram);
        gm.insert_parked(oversized);
        assert_eq!(gm.parked.len(), 1, "an oversized entry must not flush the resident state");
        assert!(gm.parked.iter().any(|p| p.ids == short), "the resident state must remain");
        assert_eq!(gm.parked.iter().map(|p| p.bytes()).sum::<usize>(), long_bytes);
        assert!(gm.parked.iter().map(|p| p.bytes()).sum::<usize>() <= gm.cache_ram);
    }

    /// A `sys` stash entry is copied, not taken, by restore, stays reusable across conversations, and is not
    /// shadowed by a longer non-sys state that starts with the same prefix.
    #[test]
    fn prompt_cache_sys_stash_reuse_and_longer_state_keeps_it() {
        use crate::gpu_model::Scope;
        let path = write_tiny_qwen3_gguf("prompt_cache_sys");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
        gm.cache_ram = 8 << 20;
        gm.owner = 0;
        gm.conversation = None;
        let sys = [1u32, 2, 3];
        gm.prefill_cached(&[1u32, 2, 3, 4, 5], sys.len(), 4).unwrap();
        assert!(gm.parked.iter().any(|p| p.ids == sys && p.sys), "the system prompt must be parked with its sys bit");
        gm.reset().unwrap();
        let (_, r) = gm.prefill_cached(&[1u32, 2, 3, 6, 7], 0, 4).unwrap();
        assert_eq!(r, sys.len(), "a prompt starting with the system prompt reuses the parked sys entry");
        assert!(gm.parked.iter().any(|p| p.ids == sys && p.sys), "the sys entry is copied, not taken");
        gm.reset().unwrap();
        let (_, r) = gm.prefill_cached(&[1u32, 2, 3, 8, 9], 0, 4).unwrap();
        assert_eq!(r, sys.len(), "the sys entry stays reusable across conversations");
        assert!(gm.parked.iter().any(|p| p.ids == sys && p.sys));
        // A longer non-sys state that starts with the sys prompt must not shadow the sys entry.
        gm.reset().unwrap();
        let longer_ids = [1u32, 2, 3, 4];
        gm.saved_ids = longer_ids.to_vec();
        gm.saved_pos = longer_ids.len();
        gm.saved_scope = Scope::new(0, None);
        let longer = gm.snapshot_saved(usize::MAX).unwrap().unwrap();
        gm.insert_parked(longer);
        assert!(gm.parked.iter().any(|p| p.ids == sys && p.sys), "the sys entry must not be shadowed");
        assert!(gm.parked.iter().any(|p| p.ids == longer_ids));
        assert_eq!(gm.parked.len(), 2);
    }

    /// A failed unified restore under a tight cap: the in-flight candidate is pinned while the outgoing state is
    /// snapshotted (the snapshot cannot evict it) and a failed growth leaves it available; a retry restores and
    /// consumes it. On the base vector the snapshot insertion evicted the candidate before the failure.
    #[test]
    fn prompt_cache_failed_restore_keeps_the_candidate() {
        let path = write_tiny_qwen3_gguf("prompt_cache_failed_restore");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 1024, 4, 0, 2, true).unwrap();
        assert!(gm.kv_unified());
        gm.cache_ram = 8 << 20;
        let base = gm.kv0;
        let a: Vec<u32> = (0..700).collect();
        let ak = a.len() - 1;
        let b = [1u32, 2, 9, 9, 9];
        gm.owner = 0;
        gm.conversation = None;
        gm.prefill_cached(&a, 0, ak).unwrap();
        assert!(gm.kv_cap[0] > base, "A must have grown the slot");
        // A short divergence parks the grown A state and shrinks the slot back to base.
        gm.prefill_cached(&b, 0, 4).unwrap();
        assert_eq!(gm.kv_cap[0], base);
        assert!(gm.parked.iter().any(|p| p.ids == a[..ak]), "A must be parked in RAM");
        // Tight cap: only the candidate fits, so snapshotting the outgoing state must not evict it.
        let a_bytes = gm.parked.iter().find(|p| p.ids == a[..ak]).unwrap().bytes();
        gm.cache_ram = a_bytes;
        // Fail real growth allocations on restore; call the unified cache entry directly so the failure happens
        // inside the unpark path (after the outgoing snapshot, not at the request admission preflight).
        control.arm_fail_min(1024);
        let before = gm.parked_cache_snapshot();
        let err = gm.cache_begin_unified(&a, ak).unwrap_err();
        assert!(!err.to_string().is_empty(), "a full card must fail the restore");
        control.disarm();
        let failed = gm.parked_cache_snapshot();
        assert_eq!((failed.hits, failed.restores), (before.hits, before.restores),
            "a failed restore is neither a cache hit nor a successful restore");
        assert_eq!(failed.entries, 1, "the candidate remains the only entry");
        assert!(gm.parked.iter().any(|p| p.ids == a[..ak]), "the pinned candidate must survive a failed restore");
        assert_ne!(gm.saved_ids.as_slice(), &a[..ak], "the failed restore must not install the parked prefix");
        // Retry once the card has room again: the still-parked candidate is restored and consumed.
        let reused = gm.cache_begin_unified(&a, ak)
            .unwrap_or_else(|e| panic!("retry after failed restore: {e:#}"));
        assert_eq!(reused, ak, "the retry must reuse the surviving candidate");
        let restored = gm.parked_cache_snapshot();
        assert_eq!((restored.hits - before.hits, restored.restores - before.restores), (1, 1));
        assert!(!gm.parked.iter().any(|p| p.ids == a[..ak]), "an accepted restore consumes the candidate");
    }

    /// `prefill_slots` calls `kv_need` in its preflight before `cache_begin_unified`, so a slot poisoned by a failed
    /// resize is rejected before the unified entry's `reset()` can rebuild it (issue #191). A poisoned slot must be
    /// recovered at the common prefill boundary before the capacity preflight; a healthy slot behaves unchanged.
    #[test]
    fn prefill_slots_recovers_a_poisoned_slot_before_capacity_preflight() {
        let path = write_tiny_qwen3_gguf("prefill_slots_poisoned");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        // ns > STEP_ROWS (4) enables `Batch` (`batch_cap() > 0`) for `prefill_slots`.
        let mut gm = GpuModel::load_slots_kv(&m, StubBackend::new(), 2048, 4, 0, 5, true).unwrap();
        assert!(gm.kv_unified() && gm.batch_cap() > 0);

        // The state left by a failed resize: `kv_need_plan` refuses the slot until `reset` rebuilds it.
        gm.use_slot(1);
        gm.kv_cap[1] = 1;
        gm.kv_invalid[1] = true;
        gm.drop_slot_cache(1);
        let p = [1u32, 2, 3, 4, 5];
        let jobs = [(1usize, 0u64, None, &p[..], 0usize, 4usize)];
        let out = gm.prefill_slots(&jobs, &mut |_| Ok(()))
            .unwrap_or_else(|e| panic!("batched preflight rejected a recoverable slot: {e:#}"))
            .into_iter().map(|r| r.unwrap_or_else(|e| panic!("job failed: {e:#}"))).collect::<Vec<_>>();
        assert_eq!(out.len(), 1);
        assert!(!gm.kv_invalid[1], "the batched preflight must recover the poisoned slot");
        assert!(gm.kv_cap[1] > 1, "the slot must be rebuilt at base capacity");
    }

    /// A grown unified slot shrinks back to its base capacity when only the smaller replacement buffers fit.
    /// The bug (issue #174) allocated the new set while the old, larger set was still live, so a shrink needed
    /// old+new VRAM and reported the misleading "no VRAM to grow" error. The stub's live-byte ceiling models a
    /// full card: with only a few bytes of slack above the current live total, the smaller set fits only if the
    /// old buffers are released first.
    #[test]
    fn unified_kv_shrink_succeeds_when_only_new_buffers_fit() {
        let path = write_tiny_qwen3_gguf("shrink");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 1025, 4, 0, 2, true).unwrap();
        assert!(gm.kv_unified());
        let base = gm.kv0;
        assert_eq!(gm.kv_cap[0], base);
        // Leave the token budget room for slot 0 to double: one spare token plus slot 1 at its floor.
        gm.kv_resize(1, 1, false).unwrap();

        // Grow slot 0 through the normal staged path while VRAM is still unlimited.
        gm.kv_resize(0, base * 2, true).unwrap();
        assert_eq!(gm.kv_cap[0], base * 2);
        let grown = match &gm.layers[0].mixer {
            Mixer::Attn { kc, .. } => kc[0].len(),
            _ => unreachable!(),
        };

        // Model a full card: the only free bytes are a small slack for the two placeholder buffers used while
        // the old set is released. The smaller set fits only after the larger one is freed.
        control.set_ceiling(control.live_bytes() + 64);

        gm.erase_slot(0).expect("a unified shrink must not need old+new buffers at once");
        assert_eq!(gm.kv_cap[0], base, "the slot returns to its base capacity");
        let shrunk = match &gm.layers[0].mixer {
            Mixer::Attn { kc, .. } => kc[0].len(),
            _ => unreachable!(),
        };
        assert_eq!(shrunk, grown / 2, "kv_cap and the installed buffers agree");
    }

    /// If the smaller set cannot be allocated after the old buffers were released, the slot must be poisoned
    /// (`kv_cap = 1`, invalid) instead of claiming buffers/capacity it no longer has. A later `reset` rebuilds it.
    #[test]
    fn unified_kv_shrink_failure_after_release_poisons_slot() {
        let path = write_tiny_qwen3_gguf("shrink_fail");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 1025, 4, 0, 2, true).unwrap();
        let base = gm.kv0;
        gm.kv_resize(1, 1, false).unwrap();
        gm.kv_resize(0, base * 2, true).unwrap();

        // The fixed path allocates tiny placeholders, releases the old set, then allocates the real buffers.
        // Failing any allocation of at least 1 KiB targets only those real, post-release buffers.
        control.arm_fail_min(1024);
        let err = gm.erase_slot(0).unwrap_err();
        assert!(err.to_string().contains("invalid until reset"),
            "a post-release failure must report a poisoned slot, got: {err:#}");
        assert_eq!(gm.kv_cap[0], 1, "a poisoned slot claims no real capacity");
        assert!(gm.kv_invalid[0], "the slot is invalid until reset");

        control.disarm();
        gm.erase_slot(0).expect("reset rebuilds a poisoned slot at its base capacity");
        assert_eq!(gm.kv_cap[0], base);
        assert!(!gm.kv_invalid[0], "the rebuilt slot is usable again");
    }

    /// S5b: a non-empty idle victim is saved into a pinned exact-scope L2 handle before its shrink, the target grows
    /// once, quota/claims settle, S6 hit/restore counters do not move, and the saved prefix is reusable afterwards.
    #[test]
    fn unified_kv_save_before_shrink_pins_exact_l2_and_reuses() {
        use crate::gpu_model::Scope;
        let path = write_tiny_qwen3_gguf("s5b_save_shrink");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 2048, 4, 0, 2, true).unwrap();
        assert_eq!(gm.kv_caps(), &[1024, 1024]);
        gm.cache_ram = 8 << 20;
        gm.owner = 7;
        gm.conversation = Some("s5b-victim".into());
        let a = [1u32, 2, 3, 4, 5];
        gm.use_slot(1);
        let (_, reused) = gm.prefill_cached(&a, 0, 4).unwrap();
        assert_eq!(reused, 0);
        assert_eq!(gm.slot_saved(1).0, &a[..4]);
        assert_eq!(gm.slot_tokens(1), &a[..]);
        let before = gm.parked_cache_snapshot();
        gm.set_active(&[true, false]);
        gm.use_slot(0);
        let plan = gm.kv_admit_request(0, 1500).unwrap();
        assert_eq!(plan.target, 2047);
        assert_eq!(plan.victims, vec![1]);
        let installed_before = installed_kv_bytes(&gm);
        gm.kv_apply_request(0, false).unwrap();
        assert_eq!(gm.kv_caps(), &[2047, 1], "victim shrank to the floor and target grew");
        assert!(gm.slot_tokens(1).is_empty() && gm.slot_saved(1).0.is_empty());
        assert_coherent_slot(&gm, 0, 2047);
        assert_coherent_slot(&gm, 1, 1);
        assert!(gm.kv_invalid.iter().all(|&v| !v));
        let scope = Scope::new(7, Some("s5b-victim".into()));
        let h = gm.parked.exact_active(&scope, &a[..4], |p| gm.parked_fits(p))
            .expect("the victim's exact saved state must stay in the active L2 pool");
        assert_eq!(gm.parked.get(h).unwrap().scope, scope);
        assert!(!gm.parked.get(h).unwrap().pinned, "temporary pin released after the shrink");
        assert_eq!(gm.parked.pending_spill_len(), 0);
        let after = gm.parked_cache_snapshot();
        assert_eq!((after.hits, after.restores), (before.hits, before.restores),
            "parking/shrinking must not count as a RAM hit or restore");
        assert_eq!(installed_kv_bytes(&gm), installed_before, "total K/V bytes stay at the unified budget");
        let st = control.kv_stats();
        assert_eq!(st.live, installed_kv_bytes(&gm), "ledger live equals installed buffers");
        assert_eq!((st.reserved, st.inflight), (0, 0));
        gm.kv_clear_request(0);
        assert_quota_clean(&gm, &control);

        // The saved prefix is usable later: reset the target, grow the victim slot and reuse the parked A prefix.
        gm.use_slot(0);
        gm.reset().unwrap();
        assert_eq!(gm.kv_caps(), &[1024, 1]);
        gm.set_active(&[false, false]);
        gm.use_slot(1);
        gm.owner = 7;
        gm.conversation = Some("s5b-victim".into());
        let before_reuse = gm.parked_cache_snapshot();
        let (logits, reused) = gm.prefill_cached(&a, 0, 4).unwrap();
        assert!(logits.iter().all(|x| x.is_finite()));
        assert_eq!(reused, 4, "the preserved victim state must be reusable from L2");
        assert_eq!(gm.slot_tokens(1), &a[..]);
        let after_reuse = gm.parked_cache_snapshot();
        assert_eq!((after_reuse.hits - before_reuse.hits, after_reuse.restores - before_reuse.restores), (1, 1));
        assert!(!gm.parked.iter().any(|p| p.ids == a[..4] && p.scope == scope), "an accepted restore consumes the copy");
        assert_quota_clean(&gm, &control);
    }

    /// S5b regression (save-miss): under `--cache-ram 0`, a non-empty victim cannot be saved, so admission must fail
    /// cleanly before shrinking: capacities, history, installed bytes and quota stay intact, the reservation/claim
    /// is cleared and no parked copy is invented. On base `212e15a7` the caller ignored `park_slot_ram(false)` and
    /// this request succeeded with the victim reclaimed.
    #[test]
    fn unified_kv_l2_miss_does_not_shrink_or_mutate() {
        let path = write_tiny_qwen3_gguf("s5b_l2_miss");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 2048, 4, 0, 2, true).unwrap();
        gm.cache_ram = 0;
        gm.owner = 7;
        gm.conversation = Some("s5b-miss".into());
        let a = [1u32, 2, 3, 4, 5];
        gm.use_slot(1);
        gm.prefill_cached(&a, 0, 4).unwrap();
        let caps_before = gm.kv_caps().to_vec();
        let installed_before = installed_kv_bytes(&gm);
        let history_before = gm.slot_tokens(1).to_vec();
        assert!(!gm.kv_l2_snapshot_available(1), "disabled cache_ram has no L2 copy");
        gm.set_active(&[true, false]);
        gm.use_slot(0);
        let plan = gm.kv_admit_request(0, 1500).unwrap();
        assert_eq!(plan.victims, vec![1]);
        assert!(gm.kv_request[0].is_some(), "admission retains the pending plan claim");
        let err = gm.kv_apply_request(0, false).unwrap_err();
        assert!(format!("{err:#}").contains("exact-scope L2 copy"), "{err:#}");
        assert_eq!(gm.kv_caps(), &caps_before[..], "a save miss must not shrink any slot");
        assert_eq!(installed_kv_bytes(&gm), installed_before, "no K/V buffer may change");
        assert_eq!(gm.slot_tokens(1), &history_before[..], "victim live history is unchanged");
        assert!(gm.parked.len() == 0 && gm.parked.pending_spill_len() == 0, "no L2 copy may be invented");
        assert!(gm.kv_request[0].is_none(), "the request claim is cleared on failure");
        assert_quota_clean(&gm, &control);
    }

    /// S5b: an oversized state that only has a handle-less asynchronous S5c spill offer is not an L2 copy and does
    /// not authorize a shrink: capacities/history stay unchanged, the request claim is cleared, and the slot is not
    /// inserted into the active L2 pool or the spill-pending map.
    #[test]
    fn unified_kv_oversized_spill_offer_does_not_authorize_shrink() {
        use crate::gpu_model::{ParkedSpillJob, ParkedSpillSink, SpillCompletion};
        struct RecordingSink {
            submitted: std::sync::Mutex<Vec<Option<usize>>>,
        }
        impl ParkedSpillSink for RecordingSink {
            fn accepting(&self) -> bool { true }
            fn reserve(&self, _bytes: usize) -> Option<u64> { Some(1) }
            fn release(&self, _reservation: u64) {}
            fn try_submit(&self, job: ParkedSpillJob, _reservation: u64) -> bool {
                self.submitted.lock().unwrap().push(job.handle());
                true
            }
            fn poll_completions(&self) -> Vec<SpillCompletion> { Vec::new() }
        }
        let path = write_tiny_qwen3_gguf("s5b_oversized_spill");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 2048, 4, 0, 2, true).unwrap();
        gm.cache_ram = 1; // any snapshot is over-cap: only a handle-less S5c spill is offered
        gm.owner = 7;
        gm.conversation = Some("s5b-oversized".into());
        let a = [1u32, 2, 3, 4, 5];
        gm.use_slot(1);
        gm.prefill_cached(&a, 0, 4).unwrap();
        let sink = std::sync::Arc::new(RecordingSink { submitted: std::sync::Mutex::new(Vec::new()) });
        gm.set_parked_spill_sink(Some(sink.clone() as std::sync::Arc<dyn ParkedSpillSink>));
        let caps_before = gm.kv_caps().to_vec();
        let installed_before = installed_kv_bytes(&gm);
        gm.set_active(&[true, false]);
        gm.use_slot(0);
        let plan = gm.kv_admit_request(0, 1500).unwrap();
        assert_eq!(plan.victims, vec![1]);
        let err = gm.kv_apply_request(0, false).unwrap_err();
        assert!(format!("{err:#}").contains("exact-scope L2 copy"), "{err:#}");
        assert_eq!(*sink.submitted.lock().unwrap(), vec![None],
            "an over-cap state offers a handle-less S5c job");
        assert_eq!(gm.kv_caps(), &caps_before[..]);
        assert_eq!(installed_kv_bytes(&gm), installed_before);
        assert_eq!(gm.slot_tokens(1), &a[..]);
        assert_eq!(gm.parked.len(), 0, "pending/oversized spill alone is not an L2 entry");
        assert_eq!(gm.parked.pending_spill_len(), 0);
        assert!(gm.kv_request[0].is_none());
        assert_quota_clean(&gm, &control);
    }

    /// Build a committed synthetic format-2 entry. The model seam only validates the caller's live archive lease
    /// and exact saved-state identity; it never reads the payload itself.
    fn v2_archive_entry(
        archive: &mut crate::slot_archive::Archive,
        owner: u64,
        conversation: Option<&str>,
        tokens: &[u32],
        fingerprint: u64,
    ) -> crate::slot_archive::ArchiveEntry {
        let mut save = archive
            .begin_segmented_conv(tokens, owner, conversation, fingerprint, 0, "test")
            .unwrap();
        let mut parent = save.parent().map(str::to_string);
        for chunk in tokens.chunks(4) {
            let payload: Vec<u8> = chunk.iter().flat_map(|t| t.to_le_bytes()).collect();
            parent = Some(archive.put_segment(&mut save, parent.as_deref(), chunk, &payload).unwrap());
        }
        archive.put_state(&mut save, tokens, b"test-state").unwrap();
        archive.finish_segmented(&mut save).unwrap()
    }

    /// #229 restore-only seam: an exact L3-backed non-empty idle victim with **no L2 copy** authorizes the unified
    /// exact plan only through the caller's live archive lease; normal `kv_apply_request` stays L2-only. Caps/history
    /// are unchanged on every rejected proof/plan/protection path and quota/claim accounting settles cleanly; the
    /// exact archive lease survives the shrink and is released by its owner.
    #[test]
    fn unified_archive_restore_seam_accepts_exact_l3_backup_without_l2() {
        use crate::gpu_model::{KvPlan, SavedStateProof, Scope};
        use crate::slot_archive::{Archive, ArchiveConfig, RESERVE_BYTES};
        use std::sync::{Arc, Mutex};
        let path = write_tiny_qwen3_gguf("l3_seam_accept");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 2048, 4, 0, 2, true).unwrap();
        gm.cache_ram = 0; // no L2 pool: only an exact committed L3 copy can preserve the victim
        gm.owner = 7;
        gm.conversation = Some("l3-restore".into());
        let a = [1u32, 2, 3, 4, 5];
        gm.use_slot(1);
        gm.prefill_cached(&a, 0, 4).unwrap();
        let tokens = gm.slot_saved(1).0.to_vec();
        let scope = gm.slot_saved_scope(1).clone();
        let fp = gm.slot_fingerprint();
        assert_eq!(tokens, a[..4]);
        assert_eq!(scope, Scope::new(7, Some("l3-restore".into())));
        assert!(!gm.kv_l2_snapshot_available(1), "cache_ram 0 must have no L2 copy");
        assert!(gm.kv_slot_l3_backup_ready(1));

        let dir = std::env::temp_dir().join(format!("strata-l3-seam-accept-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let archive = Arc::new(Mutex::new(Archive::open(ArchiveConfig {
            dir: dir.clone(), budget_bytes: RESERVE_BYTES + (16 << 20), min_tokens: 1, min_delta: 0, versions: 1,
        }).unwrap()));
        let entry = v2_archive_entry(&mut archive.lock().unwrap(), 7, Some("l3-restore"), &tokens, fp);
        let (_, lease) = archive.lock().unwrap()
            .lookup_exact_leased_conv(7, Some("l3-restore"), &tokens, fp).unwrap()
            .expect("committed exact entry");
        assert_eq!(lease.id(), entry.id);
        assert!(lease.is_live());

        let caps_before = gm.kv_caps().to_vec();
        let installed_before = installed_kv_bytes(&gm);
        let history_before = gm.slot_tokens(1).to_vec();
        let saved_before = gm.slot_saved(1).0.to_vec();

        // 1. Normal admission remains L2-only: the same plan is refused without an L2 copy and nothing changes.
        gm.set_active(&[true, false]);
        gm.use_slot(0);
        let plan = gm.kv_admit_request(0, 1500).unwrap();
        assert_eq!(plan.victims, vec![1]);
        let err = gm.kv_apply_request(0, false).unwrap_err();
        assert!(format!("{err:#}").contains("exact-scope L2 copy"), "{err:#}");
        assert_eq!(gm.kv_caps(), &caps_before[..]);
        assert_eq!(installed_kv_bytes(&gm), installed_before);
        assert_eq!(gm.slot_tokens(1), &history_before[..]);
        assert_eq!(gm.slot_saved(1).0, &saved_before[..]);
        assert_eq!(gm.parked.len(), 0);
        assert!(gm.kv_request[0].is_none(), "L2-only refusal clears its request claim");
        assert_quota_clean(&gm, &control);
        assert!(lease.is_live());

        // 2. The restore seam refuses missing or mismatched proofs before any shrink.
        let proofs = [SavedStateProof::L3 {
            slot: 1, lease: &lease, scope: &scope, tokens: &tokens, fingerprint: fp,
        }];
        let plan = gm.kv_admit_request(0, 1500).unwrap();
        assert!(gm.kv_apply_archive_restore_plan(0, &plan, &[]).is_err());
        assert_eq!(gm.kv_caps(), &caps_before[..]);
        assert_eq!(gm.slot_tokens(1), &history_before[..]);
        assert_eq!(installed_kv_bytes(&gm), installed_before);
        assert!(gm.kv_request[0].is_none());
        assert_quota_clean(&gm, &control);

        let mut wrong_tokens = tokens.clone();
        wrong_tokens[0] = 99;
        let wrong_scope = Scope::new(7, Some("other".into()));
        let bad_proofs = [
            SavedStateProof::L3 { slot: 1, lease: &lease, scope: &scope, tokens: &wrong_tokens, fingerprint: fp },
            SavedStateProof::L3 { slot: 1, lease: &lease, scope: &wrong_scope, tokens: &tokens, fingerprint: fp },
            SavedStateProof::L3 { slot: 1, lease: &lease, scope: &scope, tokens: &tokens, fingerprint: fp ^ 1 },
            SavedStateProof::L3 { slot: 0, lease: &lease, scope: &scope, tokens: &tokens, fingerprint: fp },
        ];
        for bad in &bad_proofs {
            let plan = gm.kv_admit_request(0, 1500).unwrap();
            let err = gm.kv_apply_archive_restore_plan(0, &plan, std::slice::from_ref(bad)).unwrap_err();
            assert!(format!("{err:#}").contains("unified KV archive restore"), "{err:#}");
            assert_eq!(gm.kv_caps(), &caps_before[..], "a rejected proof must not shrink");
            assert_eq!(gm.slot_tokens(1), &history_before[..]);
            assert_eq!(installed_kv_bytes(&gm), installed_before);
            assert!(gm.kv_request[0].is_none());
            assert_quota_clean(&gm, &control);
        }

        // 3. Protected/active victim, changed exact plan and shifted state all fail closed before mutation.
        let plan = gm.kv_admit_request(0, 1500).unwrap();
        gm.set_active(&[true, true]);
        let err = gm.kv_apply_archive_restore_plan(0, &plan, &proofs).unwrap_err();
        assert!(format!("{err:#}").contains("not an idle, coherent, unclaimed slot"), "{err:#}");
        assert_eq!(gm.kv_caps(), &caps_before[..]);
        assert_eq!(gm.slot_tokens(1), &history_before[..]);
        assert!(gm.kv_request[0].is_none());
        assert_quota_clean(&gm, &control);

        gm.set_active(&[true, false]);
        let plan = gm.kv_admit_request(0, 1500).unwrap();
        let changed = KvPlan { target: plan.target + 1024, victims: vec![1] };
        let err = gm.kv_apply_archive_restore_plan(0, &changed, &proofs).unwrap_err();
        assert!(format!("{err:#}").contains("exact plan changed"), "{err:#}");
        assert_eq!(gm.kv_caps(), &caps_before[..]);
        assert_eq!(gm.slot_tokens(1), &history_before[..]);
        assert!(gm.kv_request[0].is_none());
        assert_quota_clean(&gm, &control);

        gm.use_slot(1);
        gm.rope_offset = 5;
        gm.use_slot(0);
        assert!(!gm.kv_slot_l3_backup_ready(1), "a rope-shifted saved state is not L3-preservable");
        let plan = gm.kv_admit_request(0, 1500).unwrap();
        let err = gm.kv_apply_archive_restore_plan(0, &plan, &proofs).unwrap_err();
        assert!(format!("{err:#}").contains("stable, unshifted saved boundary"), "{err:#}");
        assert_eq!(gm.kv_caps(), &caps_before[..]);
        assert!(gm.kv_request[0].is_none());
        assert_quota_clean(&gm, &control);
        gm.use_slot(1);
        gm.rope_offset = 0;
        gm.use_slot(0);
        assert!(gm.kv_slot_l3_backup_ready(1));

        // 4. With the caller's live lease and exact proof, the exact plan shrinks the idle victim and grows target 0.
        let plan = gm.kv_admit_request(0, 1500).unwrap();
        gm.kv_apply_archive_restore_plan(0, &plan, &proofs).unwrap();
        assert_eq!(gm.kv_caps(), &[2047, 1], "victim shrank to floor, target grew");
        assert!(gm.slot_tokens(1).is_empty() && gm.slot_saved(1).0.is_empty());
        assert_coherent_slot(&gm, 0, 2047);
        assert_coherent_slot(&gm, 1, 1);
        assert!(gm.kv_invalid.iter().all(|&v| !v));
        assert_eq!(gm.parked.len(), 0, "the seam never invents an L2 copy");
        assert_eq!(gm.kv_request[0].as_ref().unwrap().claim, 0, "pending claim moved to the resize transaction");
        assert_quota_clean(&gm, &control);
        assert!(lease.is_live());
        assert_eq!(archive.lock().unwrap().leases(&entry.id), 1, "the caller's lease stays alive through the shrink");
        gm.kv_clear_request(0);
        assert_quota_clean(&gm, &control);
        drop(lease);
        assert_eq!(archive.lock().unwrap().leases(&entry.id), 0, "dropping the lease releases it");
        assert!(archive.lock().unwrap()
            .lookup_exact_leased_conv(7, Some("l3-restore"), &tokens, fp).unwrap().is_some(),
            "the committed L3 backup is still usable after the lease is released");
        drop(gm);
        drop(archive);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// #229 restore seam L2 proofs and failure cleanup: a caller-pinned L2 handle is accepted and remains pinned
    /// until the caller unpins it, a stale handle is rejected, and a post-release shrink failure runs the existing
    /// baseline recovery while the caller's live L3 lease stays alive with clean quota/request accounting.
    #[test]
    fn unified_archive_restore_seam_proofs_l2_and_recovery() {
        use crate::gpu_model::{SavedStateProof, Scope};
        use crate::slot_archive::{Archive, ArchiveConfig, RESERVE_BYTES};
        use std::sync::{Arc, Mutex};
        let path = write_tiny_qwen3_gguf("l3_seam_l2_recover");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 2048, 4, 0, 2, true).unwrap();
        gm.cache_ram = 8 << 20;
        gm.owner = 7;
        gm.conversation = Some("l2-seam".into());
        let a = [1u32, 2, 3, 4, 5];
        gm.use_slot(1);
        gm.prefill_cached(&a, 0, 4).unwrap();
        gm.set_active(&[true, false]);
        gm.use_slot(0);
        let plan = gm.kv_admit_request(0, 1500).unwrap();
        assert_eq!(plan.victims, vec![1]);
        // An L2 proof with a handle that is not the pinned exact copy is rejected.
        let err = gm.kv_apply_archive_restore_plan(0, &plan, &[SavedStateProof::L2 { slot: 1, handle: 999 }]).unwrap_err();
        assert!(format!("{err:#}").contains("pinned exact-scope L2 copy"), "{err:#}");
        assert!(gm.kv_request[0].is_none());
        assert_eq!(gm.kv_caps(), &[1024, 1024]);
        assert_eq!(gm.slot_tokens(1), &a[..]);
        assert_quota_clean(&gm, &control);

        // A caller-pinned exact-scope L2 handle authorizes the seam; the seam does not unpin it.
        let plan = gm.kv_admit_request(0, 1500).unwrap();
        let h = gm.kv_pin_saved_state(1).unwrap().expect("pin exact L2 copy");
        gm.kv_apply_archive_restore_plan(0, &plan, &[SavedStateProof::L2 { slot: 1, handle: h }]).unwrap();
        assert_eq!(gm.kv_caps(), &[2047, 1]);
        assert!(gm.parked.get(h).is_some_and(|p| p.pinned), "caller-owned pin stays held after the seam");
        gm.kv_unpin_saved(h);
        assert!(!gm.parked.get(h).unwrap().pinned);
        gm.kv_clear_request(0);
        assert_quota_clean(&gm, &control);
        let scope = Scope::new(7, Some("l2-seam".into()));
        assert!(gm.parked.exact_active(&scope, &a[..4], |p| gm.parked_fits(p)).is_some(),
            "the preserved L2 copy remains reusable after the temporary pin is released");

        // Fresh model for a post-release shrink failure under an L3 proof: baseline recovery runs and settles all
        // accounting while the caller's lease stays live.
        let (backend2, control2) = StubBackend::new_with_control();
        let mut gm2 = GpuModel::load_slots_kv(&m, backend2, 2048, 4, 0, 2, true).unwrap();
        gm2.cache_ram = 0;
        gm2.owner = 7;
        gm2.conversation = Some("l3-recover".into());
        gm2.use_slot(1);
        gm2.prefill_cached(&a, 0, 4).unwrap();
        let tokens = gm2.slot_saved(1).0.to_vec();
        let scope2 = gm2.slot_saved_scope(1).clone();
        let fp2 = gm2.slot_fingerprint();
        let dir = std::env::temp_dir().join(format!("strata-l3-seam-recover-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let archive = Arc::new(Mutex::new(Archive::open(ArchiveConfig {
            dir: dir.clone(), budget_bytes: RESERVE_BYTES + (16 << 20), min_tokens: 1, min_delta: 0, versions: 1,
        }).unwrap()));
        let entry = v2_archive_entry(&mut archive.lock().unwrap(), 7, Some("l3-recover"), &tokens, fp2);
        let (_, lease) = archive.lock().unwrap()
            .lookup_exact_leased_conv(7, Some("l3-recover"), &tokens, fp2).unwrap().unwrap();
        gm2.set_active(&[true, false]);
        gm2.use_slot(0);
        let plan = gm2.kv_admit_request(0, 1500).unwrap();
        let proof = [SavedStateProof::L3 {
            slot: 1, lease: &lease, scope: &scope2, tokens: &tokens, fingerprint: fp2,
        }];
        // Placeholders are 1 byte; fail only the first real replacement allocation (>= 2 bytes) once.
        control2.arm_fail_once_min(2);
        let err = gm2.kv_apply_archive_restore_plan(0, &plan, &proof).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("rebuilt at its base capacity"), "{msg}");
        assert_eq!(gm2.kv_caps(), &[1024, 1024], "target stayed base; victim rebuilt at base");
        assert!(gm2.kv_invalid.iter().all(|&v| !v));
        assert_coherent_slot(&gm2, 0, 1024);
        assert_coherent_slot(&gm2, 1, 1024);
        assert!(gm2.slot_tokens(1).is_empty());
        assert!(gm2.kv_request[0].is_none());
        assert!(lease.is_live(), "the caller's archive lease stays alive through failure cleanup");
        assert_eq!(archive.lock().unwrap().leases(&entry.id), 1);
        assert_quota_clean(&gm2, &control2);
        drop(lease);
        assert_eq!(archive.lock().unwrap().leases(&entry.id), 0);
        drop(gm);
        drop(gm2);
        drop(archive);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// S5b: a post-release shrink failure is recovered immediately with the existing baseline rebuild while the
    /// saved L2 copy stays pinned; the failure returns cleanly, the slot is coherent at base, quota/claims settle,
    /// and the preserved copy can still be restored/reused afterwards.
    #[test]
    fn unified_kv_post_release_shrink_failure_recovers_and_keeps_l2_copy() {
        use crate::gpu_model::Scope;
        let path = write_tiny_qwen3_gguf("s5b_shrink_recover");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 2048, 4, 0, 2, true).unwrap();
        gm.cache_ram = 8 << 20;
        gm.owner = 7;
        gm.conversation = Some("s5b-recover".into());
        let a = [1u32, 2, 3, 4, 5];
        gm.use_slot(1);
        gm.prefill_cached(&a, 0, 4).unwrap();
        let before = gm.parked_cache_snapshot();
        gm.set_active(&[true, false]);
        gm.use_slot(0);
        let plan = gm.kv_admit_request(0, 1500).unwrap();
        assert_eq!(plan.victims, vec![1]);
        // Placeholders are 1 byte; the victim's real 1-row replacement is 128 bytes per K/V buffer. Fail only the
        // first real replacement allocation once so the immediate baseline rebuild succeeds afterwards.
        control.arm_fail_once_min(2);
        let err = gm.kv_apply_request(0, false).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("rebuilt at its base capacity"), "{msg}");
        assert_eq!(gm.kv_caps(), &[1024, 1024], "target stayed base; victim rebuilt at base");
        assert!(gm.kv_invalid.iter().all(|&v| !v), "the failed victim is coherent/usable again");
        assert_coherent_slot(&gm, 0, 1024);
        assert_coherent_slot(&gm, 1, 1024);
        assert!(gm.slot_tokens(1).is_empty(), "the poisoned slot's stale state was dropped");
        assert!(gm.kv_request[0].is_none(), "the request claim is cleared");
        assert_quota_clean(&gm, &control);
        let scope = Scope::new(7, Some("s5b-recover".into()));
        let h = gm.parked.exact_active(&scope, &a[..4], |p| gm.parked_fits(p))
            .expect("the saved L2 copy must survive the post-release failure");
        assert!(!gm.parked.get(h).unwrap().pinned, "temporary pin released after recovery");
        let after = gm.parked_cache_snapshot();
        assert_eq!((after.hits, after.restores), (before.hits, before.restores));
        // The surviving copy is reusable after recovery.
        gm.set_active(&[false, false]);
        gm.use_slot(1);
        gm.owner = 7;
        gm.conversation = Some("s5b-recover".into());
        let (logits, reused) = gm.prefill_cached(&a, 0, 4).unwrap();
        assert!(logits.iter().all(|x| x.is_finite()));
        assert_eq!(reused, 4, "the preserved copy must be reusable without re-prefill");
        let reused_snapshot = gm.parked_cache_snapshot();
        assert_eq!((reused_snapshot.hits - after.hits, reused_snapshot.restores - after.restores), (1, 1));
        assert_quota_clean(&gm, &control);
    }

    /// S5b: when a plan has two non-empty victims and the second cannot be saved, the first saved handle is unpinned
    /// and the whole shrink aborts before mutation; no pin or claim leaks and no history changes.
    #[test]
    fn unified_kv_multi_victim_save_failure_releases_prior_pin() {
        let path = write_tiny_qwen3_gguf("s5b_two_victims");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 3072, 4, 0, 3, true).unwrap();
        assert_eq!(gm.kv_caps(), &[1024, 1024, 1024]);
        gm.cache_ram = 8 << 20;
        gm.owner = 7;
        gm.conversation = Some("s5b-two".into());
        let a = [1u32, 2, 3, 4, 5];
        let b = [6u32, 7, 8, 9, 10];
        gm.use_slot(1);
        gm.prefill_cached(&a, 0, 4).unwrap(); // savable saved boundary
        gm.use_slot(2);
        gm.prefill(&b).unwrap(); // non-empty history but no saved boundary: unsavable
        assert!(gm.slot_saved(2).0.is_empty());
        gm.set_active(&[true, false, false]);
        gm.use_slot(0);
        let plan = gm.kv_admit_request(0, 2500).unwrap();
        assert_eq!(plan.victims, vec![1, 2]);
        let caps_before = gm.kv_caps().to_vec();
        let installed_before = installed_kv_bytes(&gm);
        let err = gm.kv_apply_request(0, false).unwrap_err();
        assert!(format!("{err:#}").contains("exact-scope L2 copy"), "{err:#}");
        assert_eq!(gm.kv_caps(), &caps_before[..]);
        assert_eq!(installed_kv_bytes(&gm), installed_before);
        assert_eq!(gm.slot_tokens(1), &a[..]);
        assert_eq!(gm.slot_tokens(2), &b[..]);
        assert!(gm.parked.iter().all(|p| !p.pinned), "the first victim's pin must be released");
        assert!(gm.parked.iter().any(|p| p.ids == a[..4]), "its saved copy may remain available in L2");
        assert!(gm.kv_request[0].is_none());
        assert_quota_clean(&gm, &control);
    }

    /// S5b: the save/pin API keeps an exact-scope L2 entry pinned while in flight, refuses to replace/duplicate a
    /// pinned entry (fail-closed), leaves S6 counters untouched, and unpins to a still-available copy.
    #[test]
    fn unified_kv_pin_saved_state_is_exact_and_releasable() {
        use crate::gpu_model::Scope;
        let path = write_tiny_qwen3_gguf("s5b_pin_api");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load_slots_kv(&m, StubBackend::new(), 2048, 4, 0, 2, true).unwrap();
        gm.cache_ram = 8 << 20;
        gm.owner = 7;
        gm.conversation = Some("s5b-pin".into());
        let a = [1u32, 2, 3, 4, 5];
        gm.use_slot(1);
        gm.prefill_cached(&a, 0, 4).unwrap();
        let counters = gm.parked_cache_snapshot();
        let h = gm.kv_pin_saved_state(1).unwrap().expect("saved state must be pinned");
        let scope = Scope::new(7, Some("s5b-pin".into()));
        let entry = gm.parked.get(h).unwrap();
        assert!(entry.pinned && entry.ids == a[..4] && entry.scope == scope);
        assert!(gm.kv_pin_saved_state(1).unwrap().is_none(),
            "a pinned exact copy cannot be replaced while in flight");
        assert!(gm.parked.get(h).unwrap().pinned && gm.parked.len() == 1);
        let mid = gm.parked_cache_snapshot();
        assert_eq!((mid.hits, mid.restores), (counters.hits, counters.restores));
        gm.kv_unpin_saved(h);
        assert!(!gm.parked.get(h).unwrap().pinned);
        assert!(gm.parked.get(h).is_some(), "unpin retains the saved copy");
        let h2 = gm.kv_pin_saved_state(1).unwrap().expect("a fresh copy can be pinned after unpin");
        assert!(gm.parked.get(h2).unwrap().pinned && gm.parked.get(h2).unwrap().ids == a[..4]);
        gm.kv_unpin_saved(h2);
        assert!(!gm.parked.get(h2).unwrap().pinned);
        let end = gm.parked_cache_snapshot();
        assert_eq!((end.hits, end.restores), (counters.hits, counters.restores));
    }

    /// S5b preserves the explicit manual restore contract: without `force` a non-empty victim is refused with the
    /// typed conflict before mutation; with `force=1` the idle non-empty victim is still evicted best-effort even
    /// with no L2 cache (`cache_ram = 0`), exactly as before S5b.
    #[test]
    fn manual_restore_force_keeps_its_eviction_contract() {
        let path = write_tiny_qwen3_gguf("s5b_manual_restore");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load_slots_kv(&m, StubBackend::new(), 2048, 4, 0, 2, true).unwrap();
        gm.cache_ram = 0;
        let victim = [1u32, 2, 3, 4, 5];
        gm.use_slot(1);
        gm.prefill(&victim).unwrap();
        assert!(!gm.slot_tokens(1).is_empty());
        gm.use_slot(0);
        let caps_before = gm.kv_caps().to_vec();
        let err = gm.prepare_segmented_restore(0, 1500, false).unwrap_err();
        assert!(err.chain().any(|e| e.downcast_ref::<crate::gpu_model::EvictionConflict>().is_some()),
            "force=0 must refuse a non-empty victim: {err:#}");
        assert_eq!(gm.kv_caps(), &caps_before[..]);
        assert_eq!(gm.slot_tokens(1), &victim[..]);
        gm.set_active(&[true, false]);
        gm.prepare_segmented_restore(0, 1500, true)
            .expect("manual force=1 keeps its best-effort eviction contract");
        assert_eq!(gm.kv_caps(), &[2047, 1]);
        assert!(gm.slot_tokens(1).is_empty(), "manual force=1 evicted the idle victim");
        assert!(gm.kv_invalid.iter().all(|&v| !v));
    }

    /// Issue #194: a unified slot can advertise `kv_cap = 1` while its K/V buffers still hold thousands of rows.
    /// Growth sizes the staged copy as `buffer_len / cap * target`, so the stale `cap` turns a routine growth into a
    /// multi-terabyte allocation; a successful rollback then republishes `cap = 1` with the large buffers still
    /// installed and `kv_invalid = false`, so every retry fails identically. The regression injects that observed
    /// precondition, allows only a correctly sized allocation, and requires the slot to be poisoned and rebuilt
    /// through the #192 recovery path before a retry can grow it coherently.
    #[test]
    fn unified_kv_growth_recovers_stale_cap_without_oversized_alloc() {
        let path = write_tiny_qwen3_gguf("unified_stale_cap");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 1024, 4, 0, 2, true).unwrap();
        assert!(gm.kv_unified());
        gm.use_slot(0);
        let base = gm.kv0;
        let upto = 700usize;

        // A coherent plan from the real base capacity and the actual installed buffer byte length. The correct
        // growth allocation is `buffer_len / base * plan.target`; the stale-cap one is `buffer_len / 1 * target`.
        let target = gm.kv_plan(0, upto).unwrap().target;
        let buffer_len = match &gm.layers[0].mixer {
            Mixer::Attn { kc, .. } => kc[0].len(),
            _ => unreachable!(),
        };
        assert!(buffer_len > 0 && target > base && target >= upto);

        // Inject the observed inconsistent state: publish one token, keep the healthy flag, leave the base buffers.
        gm.kv_cap[0] = 1;
        assert!(!gm.kv_invalid[0]);
        assert!(gm.kv_slot_rows(0).iter().any(|&(_, k, v)| k > 1 && v > 1),
            "the injected slot must still hold many rows in its buffers");

        // Reject any allocation at or above the stale-cap request but accept the correct growth, the victim shrink
        // and the staged rollback/restores (all far smaller than this limit).
        let correct = buffer_len / base * target;
        control.arm_fail_min(correct + 4096);

        // The first growth must not succeed with a stale cap. Pre-fix this is the injected oversized allocation and
        // leaves `kv_cap = 1` with `kv_invalid = false`; post-fix the coherence guard poisons the slot before any
        // allocation. Both are errors; the distinction is asserted on the resulting slot state below.
        let err = gm.kv_need(0, upto).unwrap_err();
        eprintln!("first growth with a stale cap failed as expected: {err:#}");
        assert!(gm.kv_invalid[0],
            "the stale-cap slot must be invalid, not left healthy with cap=1 after a rollback: {err:#}");

        // Recovery rebuilds the slot at base capacity while the allocation limit is still armed, so a repeated
        // stale-cap request could not pass. The retry then grows through the normal, correctly sized staged path.
        gm.recover_invalid_slot(0).unwrap();
        assert_eq!(gm.kv_cap[0], base);
        assert!(!gm.kv_invalid[0]);
        gm.kv_need(0, upto).unwrap_or_else(|e| panic!("retry after recovery failed: {e:#}"));
        assert!(!gm.kv_invalid[0], "a successful retry must leave the slot healthy");
        let cap = gm.kv_cap[0];
        assert!(cap >= upto, "the slot must grow to hold the prompt, got cap {cap}");
        for (_, k, v) in gm.kv_slot_rows(0) {
            assert_eq!((k, v), (cap, cap), "the published cap must match every installed K/V buffer");
        }
        control.disarm();
    }

    /// Issue #197 / #235: the token budget fits a 4,096-row target, but the aggregate 3,000 rows' worth of free
    /// bytes make the physical planner name an idle victim. That aggregate figure includes opaque pool/installed
    /// credit, so the conservative growth precheck must refuse without proven driver-free headroom and leave every
    /// capacity, buffer, victim and quota byte untouched.
    #[test]
    fn unified_kv_short_physical_headroom_plans_victim_but_refuses_unproven_growth() {
        // Controlled layout: a 65,536-token budget over three slots, target at 512 rows and one idle slot at
        // 1,024. The token budget has room for a 4,096-row target without reclaiming, so only physical headroom
        // can name a victim. `per_row` is the exact K+V bytes per KV row of this one-layer stub model.
        let path = write_tiny_qwen3_gguf("unified_headroom_victim");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 65536, 4, 0, 3, true).unwrap();
        assert!(gm.kv_unified());
        let base = gm.kv_caps()[0];
        assert_eq!(base, 65536 / 3);
        let per_row = match &gm.layers[0].mixer {
            Mixer::Attn { kc, vc, .. } => (kc[0].len() + vc[0].len()) / base,
            _ => unreachable!(),
        };
        assert!(per_row > 0);
        gm.kv_resize(0, 512, false).unwrap();
        gm.kv_resize(1, 1024, false).unwrap();
        control.set_mem_free(3000 * per_row);
        gm.set_active(&[true, false, false]);
        let upto = 4096usize;
        let plan = gm.kv_plan(0, upto).unwrap();
        assert!(plan.target >= upto, "target {}= too small", plan.target);
        assert!(!plan.victims.is_empty(),
            "the token budget (65536) fits; only a headroom-aware planner names a victim: {plan:?}");
        let victim = plan.victims[0];
        assert!(victim != 0 && !gm.kv_active()[victim]);
        let victim_cap = gm.kv_caps()[victim];
        let caps_before = gm.kv_caps().to_vec();
        let installed_before = installed_kv_bytes(&gm);
        let live_before = control.live_bytes();
        let err = gm.kv_need(0, upto).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("headroom") && msg.contains("guaranteed driver-free"), "{msg}");
        assert_eq!(gm.kv_caps(), &caps_before[..], "a refused precheck must not change capacities");
        assert_eq!(gm.kv_caps()[victim], victim_cap, "the planned victim must not be shrunk");
        assert_eq!(installed_kv_bytes(&gm), installed_before, "no K/V buffer may change");
        assert!(gm.kv_invalid.iter().all(|&v| !v), "a pre-mutation refusal must not poison any slot");
        assert_eq!(control.live_bytes(), live_before, "no allocation may happen");
        assert_quota_clean(&gm, &control);
    }

    /// Issue #235: the aggregate precheck (`mem_info` free + target installed bytes + victim-released bytes) admits a
    /// staged growth whose larger replacement buffers the old pool blocks cannot satisfy. The conservative driver-free
    /// precheck must refuse before pinning, shrinking the victim, allocating placeholders or touching any KV buffer,
    /// leaving both slots, caches and quota accounting exactly unchanged. On base 8c046c47 the aggregate precheck admits
    /// the plan and the synthetic per-size limit is hit only after mutation has started.
    #[test]
    fn unified_kv_growth_rejects_aggregate_pool_headroom_before_mutation() {
        let path = write_tiny_qwen3_gguf("kv235_aggregate_pool_refusal");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 4096, 4, 0, 2, true).unwrap();
        assert!(gm.kv_unified());
        gm.cache_ram = 8 << 20;
        gm.owner = 7;
        gm.conversation = None;
        let a = [1u32, 2, 3, 4, 5];
        let b = [6u32, 7, 8, 9, 10];
        gm.use_slot(0);
        gm.prefill_cached(&a, 0, 4).unwrap();
        gm.use_slot(1);
        gm.prefill_cached(&b, 0, 4).unwrap();
        gm.set_active(&[true, false]);
        gm.use_slot(0);
        let per_row = per_row_bytes(&gm);
        assert_eq!(gm.kv_caps(), &[2048, 2048]);
        let caps_before = gm.kv_caps().to_vec();
        let installed_before = installed_kv_bytes(&gm);
        let k0_before = match &gm.layers[0].mixer { Mixer::Attn { kc, .. } => kc[0].len(), _ => unreachable!() };
        let k1_before = match &gm.layers[0].mixer { Mixer::Attn { kc, .. } => kc[1].len(), _ => unreachable!() };
        let tokens0_before = gm.slot_tokens(0).to_vec();
        let tokens1_before = gm.slot_tokens(1).to_vec();
        let saved0_before = gm.slot_saved(0).0.to_vec();
        let saved1_before = gm.slot_saved(1).0.to_vec();
        let parked_before = gm.parked_cache_snapshot();
        let live_before = control.live_bytes();
        let allocs_before = control.alloc_count();
        assert_eq!(parked_before.entries, 0);

        // Aggregate pool report passes the old precheck (`free + installed + victim-released >= need`), but the raw
        // driver-free bound is tiny and a replacement buffer larger than the old cached blocks can never be served.
        control.set_mem_free(100 * per_row);
        control.set_pool_cached(500 * per_row);
        let old_buf = per_row / 2 * 2048;
        control.arm_alloc_limit(old_buf);

        let plan = gm.kv_admit_request(0, 3000).unwrap();
        assert_eq!(plan.target, 3072);
        assert_eq!(plan.victims, vec![1], "the plan still names the idle victim under the token budget");
        let allocs_after_admit = control.alloc_count();
        assert_eq!(allocs_after_admit, allocs_before, "admission must not allocate");
        let err = gm.kv_apply_request(0, false).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("headroom") && msg.contains("guaranteed driver-free"),
            "the refusal must explain the unproven driver-free headroom: {msg}");

        assert_eq!(gm.kv_caps(), &caps_before[..], "a refused plan must not change capacities");
        assert_eq!(installed_kv_bytes(&gm), installed_before, "no K/V buffer may be replaced");
        assert_eq!(match &gm.layers[0].mixer { Mixer::Attn { kc, .. } => kc[0].len(), _ => unreachable!() },
            k0_before, "the target's buffers must be untouched");
        assert_eq!(match &gm.layers[0].mixer { Mixer::Attn { kc, .. } => kc[1].len(), _ => unreachable!() },
            k1_before, "the victim's buffers must be untouched");
        assert_eq!(gm.slot_tokens(0), &tokens0_before[..]);
        assert_eq!(gm.slot_tokens(1), &tokens1_before[..]);
        assert_eq!(gm.slot_saved(0).0, &saved0_before[..], "the target's saved state must stay untouched");
        assert_eq!(gm.slot_saved(1).0, &saved1_before[..], "the victim's cache must stay untouched");
        assert!(gm.kv_invalid.iter().all(|&v| !v), "a pre-mutation refusal must keep both slots valid");
        let parked_after = gm.parked_cache_snapshot();
        assert_eq!((parked_after.entries, parked_after.hits, parked_after.restores),
            (parked_before.entries, parked_before.hits, parked_before.restores), "no L2 pool change on refusal");
        assert!(gm.kv_request.iter().all(Option::is_none), "the request claim must be cleared");
        assert_eq!(control.allocations_since(allocs_before), Vec::<usize>::new(), "no allocation may be attempted");
        assert_eq!(control.live_bytes(), live_before);
        assert_eq!(control.trim_count(), 0, "the healthy growth path must not trim the pool");
        let st = control.kv_stats();
        assert_eq!(st.reserved, 0, "no pending claim may remain: {st:?}");
        assert_eq!(st.inflight, 0, "no resize transaction may remain: {st:?}");
        assert_eq!(st.live, installed_kv_bytes(&gm), "live must match installed bytes: {st:?}");
        assert_quota_clean(&gm, &control);
        control.arm_alloc_limit(0);
    }

    /// Issue #235: a backend that cannot give a trustworthy driver-free bound reports unknown, and the unified
    /// growth precheck refuses fail-closed before any mutation instead of assuming its aggregate free is safe.
    #[test]
    fn unified_kv_growth_refuses_when_driver_free_is_unknown() {
        let path = write_tiny_qwen3_gguf("kv235_unknown_driver_free");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 4096, 4, 0, 2, true).unwrap();
        gm.kv_resize(1, 1, false).unwrap();
        gm.set_active(&[true, false]);
        gm.use_slot(0);
        let caps_before = gm.kv_caps().to_vec();
        let installed_before = installed_kv_bytes(&gm);
        control.set_driver_free_unknown(true);
        let plan = gm.kv_admit_request(0, 3000).unwrap();
        assert_eq!(plan.target, 3072);
        assert!(plan.victims.is_empty());
        let allocs_before = control.alloc_count();
        let err = gm.kv_apply_request(0, false).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("headroom") && msg.contains("unprovable") && msg.contains("driver-free"), "{msg}");
        assert_eq!(gm.kv_caps(), &caps_before[..]);
        assert_eq!(installed_kv_bytes(&gm), installed_before);
        assert!(gm.kv_invalid.iter().all(|&v| !v));
        assert_eq!(control.allocations_since(allocs_before), Vec::<usize>::new());
        assert!(gm.kv_request.iter().all(Option::is_none));
        let st = control.kv_stats();
        assert_eq!((st.reserved, st.inflight), (0, 0));
        assert_eq!(st.live, installed_kv_bytes(&gm));
        assert_quota_clean(&gm, &control);
        control.set_driver_free_unknown(false);
    }

    /// Rule 15 / issue #235: deterministic same-owner, unscoped (`conversation_id` absent) two-context A→B→A
    /// interleaving under synthetic unified slot/pool pressure. Returning A needs a 2,048→3,072 row growth while the
    /// aggregate pool/installed credit would pass the old precheck but raw driver-free cannot satisfy the larger
    /// replacement. The fix refuses before mutation, preserving B's live/saved rows, A's parked candidate and clean
    /// quota accounting; after lifting the pressure the retry restores A without stale B rows and matches a fresh
    /// prefill's state and logits exactly. On base 8c046c47 the aggregate precheck admits the growth, the synthetic
    /// per-size limit fails the allocation, and the refusal/no-allocation assertions fail before this retry.
    #[test]
    fn two_context_unscoped_aba_survives_unprovable_headroom_pressure() {
        let path = write_tiny_qwen3_gguf("kv235_aba_pressure");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 4096, 4, 0, 2, true).unwrap();
        assert!(gm.kv_unified());
        gm.cache_ram = 8 << 20;
        gm.owner = 7;
        gm.conversation = None;
        let a: Vec<u32> = (0..3000).map(|i| 1 + (i % 15) as u32).collect();
        let b: Vec<u32> = (0..1000).map(|i| 1 + ((i * 7 + 3) % 15) as u32).collect();
        assert_ne!(a[0], b[0]);
        let (ka, kb) = (a.len() - 1, b.len() - 1);
        let per_row = per_row_bytes(&gm);

        // A (slot 0) grows past the base share and reclaims the empty slot 1 to its one-row floor.
        gm.use_slot(0);
        let (_, ra0) = gm.prefill_cached(&a, 0, ka).unwrap();
        assert_eq!(ra0, 0);
        assert_eq!(gm.kv_caps(), &[3072, 1], "A must grow slot 0 and reclaim slot 1");
        assert_eq!(gm.slot_saved(0).0, &a[..ka]);
        assert!(!gm.kv_invalid[0]);

        // B diverges on the same slot: A's saved prefix is parked in the bounded RAM pool, slot 0 shrinks to base.
        let (_, rb0) = gm.prefill_cached(&b, 0, kb).unwrap();
        assert_eq!(rb0, 0, "B must not reuse A's prefix");
        assert_eq!(gm.kv_caps(), &[2048, 1], "the divergence reset returns slot 0 to its base capacity");
        assert_eq!(gm.slot_saved(0).0, &b[..kb]);
        assert_eq!(gm.slot_tokens(0), &b[..]);
        let parked_hit = gm.best_parked_prefix(7, None, &a, ka);
        assert!(parked_hit.is_some_and(|(n, _)| n == ka), "A's saved prefix must be in the RAM pool");
        let parked_before = gm.parked_cache_snapshot();

        // Synthetic slot/pool pressure: aggregate `mem_info` reports cached pool plus installed credit, while raw
        // driver-free is tiny and no replacement buffer larger than the old cached block can be satisfied.
        let old_buf = per_row / 2 * 2048;
        control.set_mem_free(100 * per_row);
        control.set_pool_cached(1000 * per_row);
        control.arm_alloc_limit(old_buf);
        let caps_before = gm.kv_caps().to_vec();
        let installed_before = installed_kv_bytes(&gm);
        let b_tokens_before = gm.slot_tokens(0).to_vec();
        let b_saved_before = gm.slot_saved(0).0.to_vec();
        let live_before = control.live_bytes();
        let allocs_before = control.alloc_count();
        gm.use_slot(0);
        gm.owner = 7;
        gm.conversation = None;
        let err = gm.prefill_cached(&a, 0, ka).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("headroom") && msg.contains("guaranteed driver-free"),
            "returning A must fail closed on unproven driver headroom: {msg}");
        assert_eq!(gm.kv_caps(), &caps_before[..], "the refusal must not change capacities");
        assert_eq!(installed_kv_bytes(&gm), installed_before, "the refusal must not replace buffers");
        assert_eq!(gm.slot_tokens(0), &b_tokens_before[..], "B's live rows must stay coherent");
        assert_eq!(gm.slot_saved(0).0, &b_saved_before[..], "B's saved boundary must stay intact");
        assert!(gm.kv_invalid.iter().all(|&v| !v));
        assert!(gm.kv_request.iter().all(Option::is_none), "no request claim may leak");
        let parked_after = gm.parked_cache_snapshot();
        assert_eq!(parked_after.entries, parked_before.entries, "A's candidate must survive the refusal");
        assert_eq!((parked_after.hits, parked_after.restores), (parked_before.hits, parked_before.restores));
        assert!(gm.best_parked_prefix(7, None, &a, ka).is_some_and(|(n, _)| n == ka),
            "A must remain restorable after the refused growth");
        assert_eq!(control.allocations_since(allocs_before), Vec::<usize>::new(), "no allocation may be attempted");
        assert_eq!(control.live_bytes(), live_before);
        let st = control.kv_stats();
        assert_eq!(st.reserved, 0);
        assert_eq!(st.inflight, 0);
        assert_eq!(st.live, installed_kv_bytes(&gm));
        assert_quota_clean(&gm, &control);

        // Lift the synthetic pressure and return to A: restore its parked prefix with no stale B rows and parity
        // against a fresh prefill of A.
        control.set_mem_free(8 << 30);
        control.set_pool_cached(0);
        control.arm_alloc_limit(0);
        let (logits, ra1) = gm.prefill_cached(&a, 0, ka)
            .unwrap_or_else(|e| panic!("returning A after lifting pressure failed: {e:#}"));
        assert_eq!(ra1, ka, "returning A must reuse its parked prefix");
        assert_eq!(gm.slot_tokens(0), &a[..], "the final A history must not contain stale B rows");
        assert_eq!(gm.slot_saved(0).0, &a[..ka]);
        assert_eq!(gm.kv_caps(), &[3072, 1], "A regrew slot 0 without extra victims");
        assert!(gm.kv_invalid.iter().all(|&v| !v));
        assert_coherent_slot(&gm, 0, 3072);
        assert_coherent_slot(&gm, 1, 1);
        assert!(gm.kv_request.iter().all(Option::is_none));
        let parked_final = gm.parked_cache_snapshot();
        assert_eq!((parked_final.hits - parked_before.hits, parked_final.restores - parked_before.restores), (1, 1));
        assert_quota_clean(&gm, &control);

        // Fresh oracle of A on a clean model with the same owner and no conversation_id.
        let oracle_path = write_tiny_qwen3_gguf("kv235_aba_pressure_oracle");
        let oracle_gg = Gguf::open(&oracle_path.0).unwrap();
        let oracle_m = Model::load(&oracle_gg).unwrap();
        let mut oracle = GpuModel::load_slots_kv(&oracle_m, StubBackend::new(), 4096, 4, 0, 2, true).unwrap();
        oracle.cache_ram = 8 << 20;
        oracle.owner = 7;
        oracle.conversation = None;
        oracle.use_slot(0);
        let (fresh_logits, fresh_reused) = oracle.prefill_cached(&a, 0, ka).unwrap();
        assert_eq!(fresh_reused, 0);
        assert_eq!(logits, fresh_logits, "restored A logits must match a fresh prefill");
        assert_eq!(gm.slot_tokens(0), oracle.slot_tokens(0));
        assert_eq!(gm.slot_saved(0), oracle.slot_saved(0));
        assert_eq!(gm.slot_pos(0), oracle.slot_pos(0));
        assert_eq!(gm.history, oracle.history);
        assert_eq!(gm.saved_ids, oracle.saved_ids);
    }

    /// The recorded 20:31 shape: every other slot is an active agentic context, so no idle victim can be reclaimed.
    /// With headroom short the planner must fail **before** any allocation or victim shrink, leaving capacities,
    /// installed buffer lengths and the valid flag untouched (the previous path OOM'd and poisoned the slot).
    #[test]
    fn unified_kv_growth_without_an_idle_victim_fails_before_mutation() {
        let path = write_tiny_qwen3_gguf("unified_headroom_no_victim");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 65536, 4, 0, 3, true).unwrap();
        let base = gm.kv_caps()[0];
        let per_row = match &gm.layers[0].mixer {
            Mixer::Attn { kc, vc, .. } => (kc[0].len() + vc[0].len()) / base,
            _ => unreachable!(),
        };
        gm.kv_resize(0, 512, false).unwrap();
        gm.kv_resize(1, 1024, false).unwrap();
        control.set_mem_free(100 * per_row);
        gm.set_active(&[true, true, true]);
        let caps_before = gm.kv_caps().to_vec();
        let len_before = match &gm.layers[0].mixer { Mixer::Attn { kc, .. } => kc[0].len(), _ => unreachable!() };
        let live_before = control.live_bytes();
        let upto = 4096usize;
        let err = gm.kv_need(0, upto).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("headroom"), "error must explain the physical limit: {msg}");
        assert_eq!(gm.kv_caps(), &caps_before, "a failed preflight must not change capacities");
        assert!(gm.kv_invalid.iter().all(|&v| !v), "a pre-mutation failure must not poison any slot");
        assert_eq!(match &gm.layers[0].mixer { Mixer::Attn { kc, .. } => kc[0].len(), _ => unreachable!() }, len_before);
        assert_eq!(control.live_bytes(), live_before, "no allocation may have happened");
    }

    /// Issue #245: crossing 90% of the current capacity triggers proactive decode growth, but when that growth cannot
    /// be proven/allocated (production: slot 1 at 314,664 of 349,525 with 599 MiB driver-free), the position still fits
    /// the current capacity. The refusal must be ignored and the decode must continue at the unchanged capacity, with
    /// no allocation, mutation, poisoning or stale request/quota state. On base 50f795b2 `step` returns the headroom
    /// error and the request fails even though `pos + 1 <= cap`.
    #[test]
    fn unified_kv_proactive_growth_refusal_keeps_serving_at_current_capacity() {
        let path = write_tiny_qwen3_gguf("kv245_proactive_refusal");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 4096, 4, 0, 2, true).unwrap();
        assert!(gm.kv_unified());
        assert_eq!(gm.kv_caps(), &[2048, 2048]);
        let per_row = per_row_bytes(&gm);
        let prompt: Vec<u32> = (0..1900).map(|i| ((i % 100) + 1) as u32).collect();
        gm.use_slot(0);
        gm.set_active(&[true, false]);
        let (logits, reused) = gm.prefill_cached(&prompt, 0, 1000).unwrap();
        assert_eq!(reused, 0);
        assert!(logits.iter().all(|x| x.is_finite()));
        assert_eq!(gm.kv_caps(), &[2048, 2048], "a fitting prompt must not grow during prefill");
        assert_eq!(gm.slot_pos(0), prompt.len());

        // Low guaranteed driver-free memory after prefill: the next decode token crosses 90% of 2048 and the
        // proactive plan (target 4095, victim slot 1) cannot pass the #235 headroom precheck.
        control.set_mem_free(100 * per_row);
        let caps_before = gm.kv_caps().to_vec();
        let installed_before = installed_kv_bytes(&gm);
        let live_before = control.live_bytes();
        let allocs_before = control.alloc_count();
        let pos_before = gm.slot_pos(0);
        let tokens_before = gm.slot_tokens(0).to_vec();
        let logits = gm.step(7).unwrap_or_else(|e| {
            panic!("decode at {pos_before}/{caps_before:?} must continue at the current capacity: {e:#}")
        });
        assert!(logits.iter().all(|x| x.is_finite()));
        assert_eq!(gm.kv_caps(), &caps_before[..], "a skipped proactive growth must keep capacities unchanged");
        assert_eq!(installed_kv_bytes(&gm), installed_before, "no K/V buffer may be replaced");
        assert_eq!(control.live_bytes(), live_before, "no allocation may happen");
        assert_eq!(control.allocations_since(allocs_before), Vec::<usize>::new());
        assert!(gm.kv_invalid.iter().all(|&v| !v), "the refusal must not poison any slot");
        assert!(gm.kv_request.iter().all(Option::is_none), "no request reservation or claim may leak");
        assert_eq!(gm.slot_pos(0), pos_before + 1, "the decoded token must advance the slot");
        assert_eq!(gm.slot_tokens(0).len(), tokens_before.len() + 1);
        assert_eq!(&gm.slot_tokens(0)[..tokens_before.len()], &tokens_before[..]);
        assert_coherent_slot(&gm, 0, 2048);
        assert_coherent_slot(&gm, 1, 2048);
        assert_quota_clean(&gm, &control);
    }

    /// Issue #245: proactive `kv_plan`/`kv_grow_unified` refusals are swallowed only on the fresh (`plan == None`)
    /// path when `upto <= cap`; an explicit S1/restore plan keeps its fail-closed behavior even inside the capacity.
    /// The planner refusal fixture has no idle victim (slot 1 is at one row), so `kv_plan` itself fails headroom.
    #[test]
    fn unified_kv_proactive_plan_refusal_is_best_effort_but_explicit_plan_stays_fail_closed() {
        let path = write_tiny_qwen3_gguf("kv245_proactive_plan_refusal");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 4096, 4, 0, 2, true).unwrap();
        let per_row = per_row_bytes(&gm);
        gm.kv_resize(1, 1, false).unwrap();
        gm.set_active(&[true, false]);
        gm.use_slot(0);
        control.set_mem_free(100 * per_row);
        let caps_before = gm.kv_caps().to_vec();
        let installed_before = installed_kv_bytes(&gm);
        let live_before = control.live_bytes();
        let allocs_before = control.alloc_count();

        // The proactive planner cannot prove a 4,095-row target; the position still fits 2,048, so it is skipped.
        gm.kv_need(0, 1900).unwrap_or_else(|e| panic!("proactive plan refusal must not fail a fitting position: {e:#}"));
        assert_eq!(gm.kv_caps(), &caps_before[..]);
        assert_eq!(installed_kv_bytes(&gm), installed_before);
        assert_eq!(control.live_bytes(), live_before);
        assert_eq!(control.allocations_since(allocs_before), Vec::<usize>::new());
        assert!(gm.kv_invalid.iter().all(|&v| !v));
        assert!(gm.kv_request.iter().all(Option::is_none));
        assert_eq!(control.trim_count(), 0);
        assert_quota_clean(&gm, &control);

        // The same failing growth requested through an explicit plan (S1 admission/restore) must stay fail-closed.
        let explicit = crate::gpu_model::KvPlan { target: 3072, victims: Vec::new() };
        let err = gm.kv_need_plan(0, 1900, Some(&explicit))
            .expect_err("an explicit plan must propagate its headroom error");
        let msg = format!("{err:#}");
        assert!(msg.contains("headroom") && msg.contains("guaranteed driver-free"), "{msg}");
        assert_eq!(gm.kv_caps(), &caps_before[..]);
        assert_eq!(installed_kv_bytes(&gm), installed_before);
        assert_eq!(control.live_bytes(), live_before);
        assert_eq!(control.allocations_since(allocs_before), Vec::<usize>::new());
        assert!(gm.kv_invalid.iter().all(|&v| !v));
        assert!(gm.kv_request.iter().all(Option::is_none));
        assert_quota_clean(&gm, &control);
    }

    /// Issue #245: a non-trim backend still fails closed with only guaranteed driver-free bytes even when the plan
    /// names a victim; enabling `growth_can_trim` credits the target's old rows and the victim's reclaimable bytes,
    /// trims the pool before the fresh allocation, and grows coherently with clean quota accounting. This fixture
    /// does not need the cached pool bytes for the credit (target/victim releases alone cover the replacement), and
    /// the trim still returns the pool to the driver; issue #286 pool credit is covered by the regressions below.
    #[test]
    fn unified_kv_growth_trim_capability_credits_target_and_victim_releases() {
        let path = write_tiny_qwen3_gguf("kv245_trim_credit");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 4096, 4, 0, 2, true).unwrap();
        let per_row = per_row_bytes(&gm);
        gm.kv_resize(1, 1024, false).unwrap();
        gm.set_active(&[true, false]);
        gm.use_slot(0);
        control.set_mem_free(100 * per_row);
        let caps_before = gm.kv_caps().to_vec();
        let installed_before = installed_kv_bytes(&gm);
        let live_before = control.live_bytes();

        // Capability off: driver-free alone (100 rows) cannot cover the 3,072-row replacement; fail before mutation.
        let plan = gm.kv_admit_request(0, 3000).unwrap();
        assert_eq!(plan.target, 3072);
        assert_eq!(plan.victims, vec![1], "the idle 1,024-row slot must be reclaimed for physical headroom");
        let err = gm.kv_apply_request(0, false).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("headroom") && msg.contains("guaranteed driver-free"), "{msg}");
        assert_eq!(gm.kv_caps(), &caps_before[..]);
        assert_eq!(installed_kv_bytes(&gm), installed_before);
        assert_eq!(control.live_bytes(), live_before);
        assert_eq!(control.trim_count(), 0);
        assert!(gm.kv_invalid.iter().all(|&v| !v));
        assert!(gm.kv_request.iter().all(Option::is_none));
        assert_quota_clean(&gm, &control);

        // Capability on: 100 MiB-equivalent free + 2,048 target rows + 1,023 victim rows >= 3,072 needed, so this
        // fixture proves the target/victim credit alone; the cached pool is also returned to the driver by the trim.
        control.set_trim_capable(true);
        control.set_pool_cached(500 * per_row);
        control.set_ceiling(control.live_bytes() + 2 * per_row + 1024);
        let allocs_before = control.alloc_count();
        let trims_before = control.trim_count();
        let plan = gm.kv_admit_request(0, 3000).unwrap();
        assert_eq!(plan.target, 3072);
        assert_eq!(plan.victims, vec![1]);
        gm.kv_apply_request(0, false).unwrap_or_else(|e| panic!("trim-credited growth failed: {e:#}"));
        assert_eq!(gm.kv_caps(), &[3072, 1]);
        assert_coherent_slot(&gm, 0, 3072);
        assert_coherent_slot(&gm, 1, 1);
        assert_eq!(control.trim_count(), trims_before + 1, "exactly one staged-growth trim");
        let log = control.allocations_since(allocs_before);
        let fresh_buf = per_row / 2 * 3072;
        let fresh_positions: Vec<usize> = log.iter().enumerate()
            .filter_map(|(i, &b)| (b == fresh_buf).then_some(i)).collect();
        assert_eq!(fresh_positions.len(), 2, "two fresh K/V buffers at the 3,072-row target: {log:?}");
        let mark = control.trim_marks()[trims_before] - allocs_before;
        assert_eq!(mark, fresh_positions[0], "the trim must precede the fresh allocation set with nothing between: {log:?}");
        assert_eq!(control.pool_cached_bytes(), 0, "the trim returns opaque cached pool bytes to the driver");
        assert_eq!(control.live_bytes(), live_before + per_row, "the target grew by exactly one row net; victim released");
        assert!(gm.kv_invalid.iter().all(|&v| !v));
        assert!(gm.kv_request[0].as_ref().is_some_and(|r| r.claim == 0),
            "a successful apply keeps the reservation with no pending quota claim");
        gm.kv_clear_request(0);
        assert!(gm.kv_request.iter().all(Option::is_none));
        assert_quota_clean(&gm, &control);
    }

    /// Issue #235 / #286: a non-trim backend never credits allocator-pool bytes: with tiny raw driver-free, target
    /// rows and victim rows alone below the replacement, a large cached pool must still refuse before any
    /// allocation, trim or mutation, leaving the pool and every slot untouched.
    #[test]
    fn unified_kv_nontrim_growth_still_refuses_pool_headroom() {
        let path = write_tiny_qwen3_gguf("kv286_nontrim_pool_refusal");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 4096, 4, 0, 2, true).unwrap();
        let per_row = per_row_bytes(&gm);
        gm.kv_resize(1, 2, false).unwrap();
        gm.set_active(&[true, false]);
        gm.use_slot(0);
        control.set_mem_free(10 * per_row);
        control.set_pool_cached(2000 * per_row);
        let caps_before = gm.kv_caps().to_vec();
        let installed_before = installed_kv_bytes(&gm);
        let live_before = control.live_bytes();
        let allocs_before = control.alloc_count();
        let plan = gm.kv_admit_request(0, 3000).unwrap();
        assert_eq!(plan.target, 3072);
        assert!(plan.victims.is_empty(), "the aggregate pool let the planner skip victims; precheck must still refuse");
        let err = gm.kv_apply_request(0, false).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("headroom") && msg.contains("guaranteed driver-free"), "{msg}");
        assert_eq!(gm.kv_caps(), &caps_before[..]);
        assert_eq!(installed_kv_bytes(&gm), installed_before);
        assert_eq!(control.live_bytes(), live_before);
        assert_eq!(control.allocations_since(allocs_before), Vec::<usize>::new());
        assert_eq!(control.trim_count(), 0, "a refused precheck must not trim");
        assert_eq!(control.pool_cached_bytes(), 2000 * per_row, "non-trim pool bytes are neither credited nor touched");
        assert!(gm.kv_invalid.iter().all(|&v| !v));
        assert!(gm.kv_request.iter().all(Option::is_none));
        assert_quota_clean(&gm, &control);
    }

    /// Issue #286: on a proven trim-capable backend, unused allocator-pool bytes cover the gap between raw
    /// driver-free + released target bytes and the replacement need. The read-only precheck credits
    /// `growth_pool_reclaimable`; the staged growth trims the pool exactly once before the fresh K/V allocation,
    /// releases the request claim and settles the quota ledger. On base b45a4206 the precheck ignores the pool and
    /// refuses before any mutation.
    #[test]
    fn unified_kv_trim_capable_growth_credits_reclaimable_pool_before_allocation() {
        let path = write_tiny_qwen3_gguf("kv286_pool_credit_success");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 4096, 4, 0, 2, true).unwrap();
        let per_row = per_row_bytes(&gm);
        gm.kv_resize(1, 2, false).unwrap();
        gm.set_active(&[true, false]);
        gm.use_slot(0);
        // Raw driver-free (10 rows) + the target's old 2,048 rows are below the 3,072-row replacement; the
        // 2,000-row cached pool covers the gap on a proven trim-capable backend.
        control.set_trim_capable(true);
        control.set_mem_free(10 * per_row);
        control.set_pool_cached(2000 * per_row);
        control.set_ceiling(control.live_bytes() + 1024 * per_row + 4 * per_row + 4096);
        let installed_before = installed_kv_bytes(&gm);
        let live_before = control.live_bytes();
        let allocs_before = control.alloc_count();
        let trims_before = control.trim_count();
        let plan = gm.kv_admit_request(0, 3000).unwrap();
        assert_eq!(plan.target, 3072);
        assert!(plan.victims.is_empty(), "the aggregate pool lets the planner skip victims: {plan:?}");
        assert_eq!(control.alloc_count(), allocs_before, "admission must not allocate");
        assert_eq!(control.trim_count(), trims_before, "admission must not trim");
        gm.kv_apply_request(0, false).unwrap_or_else(|e| panic!("pool-credited growth failed: {e:#}"));
        assert_eq!(gm.kv_caps(), &[3072, 2]);
        assert_coherent_slot(&gm, 0, 3072);
        assert_coherent_slot(&gm, 1, 2);
        assert_eq!(control.trim_count(), trims_before + 1, "exactly one staged-growth trim");
        let log = control.allocations_since(allocs_before);
        let fresh_buf = per_row / 2 * 3072;
        let fresh_positions: Vec<usize> = log.iter().enumerate()
            .filter_map(|(i, &b)| (b == fresh_buf).then_some(i)).collect();
        assert_eq!(fresh_positions.len(), 2, "two fresh K/V buffers at the 3,072-row target: {log:?}");
        let mark = control.trim_marks()[trims_before] - allocs_before;
        assert_eq!(mark, fresh_positions[0], "the trim must precede the fresh allocation set with nothing between: {log:?}");
        assert_eq!(control.pool_cached_bytes(), 0, "the trim returns the credited pool bytes to the driver");
        assert_eq!(control.live_bytes(), live_before + 1024 * per_row, "the slot grew by exactly 1,024 rows net");
        assert_eq!(installed_kv_bytes(&gm), installed_before + 1024 * per_row);
        assert!(gm.kv_invalid.iter().all(|&v| !v));
        assert!(gm.kv_request[0].as_ref().is_some_and(|r| r.claim == 0),
            "a successful apply keeps the reservation with no pending quota claim");
        gm.kv_clear_request(0);
        assert!(gm.kv_request.iter().all(Option::is_none));
        assert_quota_clean(&gm, &control);
    }

    /// Issue #286: even on a trim-capable backend the credit is bounded by the unused pool bytes actually reported.
    /// Admitting while the pool covers the gap, then lowering the pool before apply, makes the revalidated precheck
    /// refuse before any mutation, trim or allocation, leaving the pool, capacities, buffers, slots and quota
    /// accounting unchanged and clearing the request claim.
    #[test]
    fn unified_kv_trim_capable_growth_still_refuses_when_pool_is_insufficient() {
        let path = write_tiny_qwen3_gguf("kv286_pool_insufficient");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 4096, 4, 0, 2, true).unwrap();
        let per_row = per_row_bytes(&gm);
        gm.kv_resize(1, 2, false).unwrap();
        gm.set_active(&[true, false]);
        gm.use_slot(0);
        control.set_trim_capable(true);
        control.set_mem_free(10 * per_row);
        control.set_pool_cached(2000 * per_row);
        let plan = gm.kv_admit_request(0, 3000).unwrap();
        assert_eq!(plan.target, 3072);
        assert!(plan.victims.is_empty());
        // Shrink the cached pool after admission: 10 driver-free + 2,048 target + 500 pool rows < 3,072.
        control.set_pool_cached(500 * per_row);
        let caps_before = gm.kv_caps().to_vec();
        let installed_before = installed_kv_bytes(&gm);
        let live_before = control.live_bytes();
        let allocs_before = control.alloc_count();
        let trims_before = control.trim_count();
        let err = gm.kv_apply_request(0, false).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("headroom") && msg.contains("guaranteed driver-free") && msg.contains("reclaimable pool"),
            "{msg}");
        assert_eq!(gm.kv_caps(), &caps_before[..]);
        assert_eq!(installed_kv_bytes(&gm), installed_before);
        assert_eq!(control.live_bytes(), live_before);
        assert_eq!(control.allocations_since(allocs_before), Vec::<usize>::new(), "no allocation may be attempted");
        assert_eq!(control.trim_count(), trims_before, "a refused precheck must not trim");
        assert_eq!(control.pool_cached_bytes(), 500 * per_row, "the pool must stay untouched on refusal");
        assert!(gm.kv_invalid.iter().all(|&v| !v));
        assert!(gm.kv_request.iter().all(Option::is_none), "the refused apply must clear the request claim");
        assert_quota_clean(&gm, &control);
    }

    /// Issue #286: a pool-credited admission whose staged trim fails propagates the error through the existing
    /// rollback path: previous caches/capacity restored coherently, request claim cleared, quota ledger settled, and
    /// the cached pool stays intact on the failed trim. A later retry trims successfully and grows coherently.
    #[test]
    fn unified_kv_growth_pool_credited_trim_failure_rolls_back_and_clears_claim() {
        let path = write_tiny_qwen3_gguf("kv286_pool_trim_failure");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 4096, 4, 0, 2, true).unwrap();
        let per_row = per_row_bytes(&gm);
        gm.kv_resize(1, 2, false).unwrap();
        gm.set_active(&[true, false]);
        gm.use_slot(0);
        control.set_trim_capable(true);
        control.set_mem_free(10 * per_row);
        control.set_pool_cached(2000 * per_row);
        control.set_ceiling(control.live_bytes() + 1024 * per_row + 4 * per_row + 4096);
        let caps_before = gm.kv_caps().to_vec();
        let installed_before = installed_kv_bytes(&gm);
        let plan = gm.kv_admit_request(0, 3000).unwrap();
        assert_eq!(plan.target, 3072);
        assert!(plan.victims.is_empty());
        control.arm_trim_failure(1);
        let err = gm.kv_apply_request(0, false).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("injected pool trim failure") && msg.contains("kept the previous 2048-token caches"), "{msg}");
        assert_eq!(gm.kv_caps(), &caps_before[..]);
        assert_eq!(installed_kv_bytes(&gm), installed_before);
        assert_coherent_slot(&gm, 0, 2048);
        assert_coherent_slot(&gm, 1, 2);
        assert!(gm.kv_invalid.iter().all(|&v| !v));
        assert!(gm.kv_request.iter().all(Option::is_none), "the failed apply must clear the request claim");
        assert_eq!(control.trim_count(), 1, "only the failed trim ran");
        assert_eq!(control.pool_cached_bytes(), 2000 * per_row, "the failed trim left the pool untouched");
        assert_quota_clean(&gm, &control);
        // Retry: the replenished reservation passes, the trim clears the pool before the fresh allocation, and the
        // slot grows coherently.
        let plan = gm.kv_admit_request(0, 3000).unwrap();
        assert_eq!(plan.target, 3072);
        let allocs_before = control.alloc_count();
        let trims_before = control.trim_count();
        gm.kv_apply_request(0, false).unwrap_or_else(|e| panic!("retry after pool-credited trim failure failed: {e:#}"));
        assert_eq!(gm.kv_caps(), &[3072, 2]);
        assert_coherent_slot(&gm, 0, 3072);
        assert_coherent_slot(&gm, 1, 2);
        assert_eq!(control.trim_count(), trims_before + 1);
        assert_eq!(control.pool_cached_bytes(), 0);
        let log = control.allocations_since(allocs_before);
        let fresh_buf = per_row / 2 * 3072;
        let first_fresh = log.iter().position(|&b| b == fresh_buf).expect("fresh K/V allocation logged");
        assert_eq!(control.trim_marks()[trims_before] - allocs_before, first_fresh,
            "the retry trim precedes the fresh allocation set: {log:?}");
        assert!(gm.kv_invalid.iter().all(|&v| !v));
        gm.kv_clear_request(0);
        assert_quota_clean(&gm, &control);
    }

    /// Issue #286: the automatic archive-restore seam shares `kv_grow_unified_precheck`; an empty target growing
    /// under low raw driver-free with cached pool covering the gap gets the same pool credit and trims once before
    /// the fresh allocation.
    #[test]
    fn unified_kv_archive_restore_growth_credits_reclaimable_pool() {
        use crate::gpu_model::KvPlan;
        let path = write_tiny_qwen3_gguf("kv286_archive_pool_credit");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 4096, 4, 0, 2, true).unwrap();
        let per_row = per_row_bytes(&gm);
        gm.kv_resize(1, 1, false).unwrap();
        gm.set_active(&[true, false]);
        gm.use_slot(0);
        control.set_trim_capable(true);
        control.set_mem_free(10 * per_row);
        control.set_pool_cached(2000 * per_row);
        control.set_ceiling(control.live_bytes() + 1024 * per_row + 4 * per_row + 4096);
        let installed_before = installed_kv_bytes(&gm);
        let live_before = control.live_bytes();
        let allocs_before = control.alloc_count();
        let trims_before = control.trim_count();
        let plan = KvPlan { target: 3072, victims: Vec::new() };
        assert!(gm.kv_slot_empty_for_reclaim(0), "restore target must be empty");
        gm.kv_apply_archive_restore_plan(0, &plan, &[])
            .unwrap_or_else(|e| panic!("pool-credited archive restore growth failed: {e:#}"));
        assert_eq!(gm.kv_caps(), &[3072, 1]);
        assert_coherent_slot(&gm, 0, 3072);
        assert_coherent_slot(&gm, 1, 1);
        assert_eq!(control.trim_count(), trims_before + 1, "exactly one restore-growth trim");
        let log = control.allocations_since(allocs_before);
        let fresh_buf = per_row / 2 * 3072;
        let first_fresh = log.iter().position(|&b| b == fresh_buf).expect("fresh K/V allocation logged");
        assert_eq!(control.trim_marks()[trims_before] - allocs_before, first_fresh,
            "the restore trim precedes the fresh allocation set: {log:?}");
        assert_eq!(control.pool_cached_bytes(), 0, "the trim returns the credited pool bytes to the driver");
        assert_eq!(control.live_bytes(), live_before + 1024 * per_row);
        assert_eq!(installed_kv_bytes(&gm), installed_before + 1024 * per_row);
        assert!(gm.kv_invalid.iter().all(|&v| !v));
        assert!(gm.kv_request.iter().all(Option::is_none));
        assert_quota_clean(&gm, &control);
    }

    /// Rule 15 / issue #286: deterministic same-owner, unscoped (`conversation_id` absent) two-context A→B→A
    /// interleaving under synthetic unified slot/pool pressure on a proven trim-capable backend. A grows slot 0 past
    /// the base share and reclaims slot 1; B diverges, parks A in the bounded L2 pool and resets slot 0 back to base,
    /// releasing rows into the cached pool; returning A needs a 2,048→3,072 replacement while raw driver-free is
    /// tiny and the cached pool covers the gap together with the target's released rows. Before the fix (base
    /// b45a4206) the precheck ignores the pool and refuses with `unified KV headroom insufficient`; after the fix
    /// the growth trims once before the fresh allocation, restores A's parked prefix and matches a fresh oracle
    /// exactly with no stale B rows and clean quota/request state.
    #[test]
    fn two_context_unscoped_aba_credits_reclaimable_pool_headroom() {
        let path = write_tiny_qwen3_gguf("kv286_aba_pool_credit");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 4096, 4, 0, 2, true).unwrap();
        assert!(gm.kv_unified());
        gm.cache_ram = 8 << 20;
        gm.owner = 7;
        gm.conversation = None;
        let a: Vec<u32> = (0..3000).map(|i| 1 + (i % 15) as u32).collect();
        let b: Vec<u32> = (0..1000).map(|i| 1 + ((i * 7 + 3) % 15) as u32).collect();
        assert_ne!(a[0], b[0]);
        let (ka, kb) = (a.len() - 1, b.len() - 1);
        let per_row = per_row_bytes(&gm);

        // A (slot 0) grows past the base share and reclaims the empty slot 1 to its one-row floor.
        gm.use_slot(0);
        let (_, ra0) = gm.prefill_cached(&a, 0, ka).unwrap();
        assert_eq!(ra0, 0);
        assert_eq!(gm.kv_caps(), &[3072, 1], "A must grow slot 0 and reclaim slot 1");
        assert_eq!(gm.slot_saved(0).0, &a[..ka]);
        assert!(!gm.kv_invalid[0]);

        // B diverges on the same slot: A's saved prefix is parked in the bounded RAM pool, slot 0 shrinks to base
        // and releases rows that remain cached in the allocator pool.
        let (_, rb0) = gm.prefill_cached(&b, 0, kb).unwrap();
        assert_eq!(rb0, 0, "B must not reuse A's prefix");
        assert_eq!(gm.kv_caps(), &[2048, 1], "the divergence reset returns slot 0 to its base capacity");
        assert_eq!(gm.slot_saved(0).0, &b[..kb]);
        assert_eq!(gm.slot_tokens(0), &b[..]);
        let parked_hit = gm.best_parked_prefix(7, None, &a, ka);
        assert!(parked_hit.is_some_and(|(n, _)| n == ka), "A's saved prefix must be in the RAM pool");
        let parked_before = gm.parked_cache_snapshot();

        // Synthetic slot/pool pressure: raw driver-free is tiny, while the cached pool holds the rows released by
        // the reset above. The target's old 2,048 rows + 10 driver-free rows + 1,024 pooled rows cover 3,072.
        control.set_trim_capable(true);
        control.set_mem_free(10 * per_row);
        control.set_pool_cached(1024 * per_row);
        control.set_ceiling(control.live_bytes() + 1024 * per_row + 4 * per_row + 4096);
        let installed_before = installed_kv_bytes(&gm);
        let allocs_before = control.alloc_count();
        let trims_before = control.trim_count();
        gm.use_slot(0);
        gm.owner = 7;
        gm.conversation = None;
        let (logits, ra1) = gm.prefill_cached(&a, 0, ka).unwrap_or_else(|e| {
            panic!("returning A must credit the reclaimable pool and restore its parked prefix: {e:#}")
        });
        assert_eq!(ra1, ka, "returning A must reuse its parked prefix");
        assert_eq!(gm.kv_caps(), &[3072, 1], "A must regrow slot 0 without extra victims");
        assert_eq!(gm.slot_tokens(0), &a[..], "the final A history must not contain stale B rows");
        assert_eq!(gm.slot_saved(0).0, &a[..ka]);
        assert_eq!(control.trim_count(), trims_before + 1, "exactly one staged-growth trim before the fresh set");
        let log = control.allocations_since(allocs_before);
        let fresh_buf = per_row / 2 * 3072;
        let fresh_positions: Vec<usize> = log.iter().enumerate()
            .filter_map(|(i, &b)| (b == fresh_buf).then_some(i)).collect();
        assert_eq!(fresh_positions.len(), 2, "two fresh K/V buffers at the 3,072-row target: {log:?}");
        assert_eq!(control.trim_marks()[trims_before] - allocs_before, fresh_positions[0],
            "the trim must precede the fresh allocation set: {log:?}");
        assert_eq!(control.pool_cached_bytes(), 0, "the trim returns the credited pool bytes to the driver");
        assert_eq!(installed_kv_bytes(&gm), installed_before + 1024 * per_row);
        assert!(gm.kv_invalid.iter().all(|&v| !v));
        assert_coherent_slot(&gm, 0, 3072);
        assert_coherent_slot(&gm, 1, 1);
        assert!(gm.kv_request.iter().all(Option::is_none), "no request claim may leak");
        let parked_after = gm.parked_cache_snapshot();
        assert_eq!((parked_after.hits - parked_before.hits, parked_after.restores - parked_before.restores), (1, 1));
        assert_quota_clean(&gm, &control);

        // Fresh oracle of A on a clean model with the same owner and no conversation_id.
        let oracle_path = write_tiny_qwen3_gguf("kv286_aba_pool_credit_oracle");
        let oracle_gg = Gguf::open(&oracle_path.0).unwrap();
        let oracle_m = Model::load(&oracle_gg).unwrap();
        let mut oracle = GpuModel::load_slots_kv(&oracle_m, StubBackend::new(), 4096, 4, 0, 2, true).unwrap();
        oracle.cache_ram = 8 << 20;
        oracle.owner = 7;
        oracle.conversation = None;
        oracle.use_slot(0);
        let (fresh_logits, fresh_reused) = oracle.prefill_cached(&a, 0, ka).unwrap();
        assert_eq!(fresh_reused, 0);
        assert_eq!(logits, fresh_logits, "restored A logits must match a fresh prefill");
        assert_eq!(gm.slot_tokens(0), oracle.slot_tokens(0));
        assert_eq!(gm.slot_saved(0), oracle.slot_saved(0));
        assert_eq!(gm.slot_pos(0), oracle.slot_pos(0));
        assert_eq!(gm.history, oracle.history);
        assert_eq!(gm.saved_ids, oracle.saved_ids);
    }

    /// Issue #245: a trim failure in the staged growth path propagates through the existing rollback/cleanup path:
    /// the original error surfaces, the previous target caches are restored coherently, the request claim clears and
    /// the quota ledger settles on the installed bytes; a later retry without the fault succeeds.
    #[test]
    fn unified_kv_growth_trim_failure_rolls_back_and_clears_claim() {
        let path = write_tiny_qwen3_gguf("kv245_trim_failure_rollback");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 4096, 4, 0, 2, true).unwrap();
        let per_row = per_row_bytes(&gm);
        gm.kv_resize(1, 1, false).unwrap();
        gm.set_active(&[true, false]);
        gm.use_slot(0);
        // 1,100 driver-free + 2,048 target rows cover 3,072 only with the trim-capable target credit; no victim.
        control.set_trim_capable(true);
        control.set_mem_free(1100 * per_row);
        let caps_before = gm.kv_caps().to_vec();
        let installed_before = installed_kv_bytes(&gm);
        // The 1,024-row net growth plus the transient placeholders/rollback must fit the synthetic physical ceiling.
        control.set_ceiling(control.live_bytes() + 1024 * per_row + 2 * per_row + 1024);
        let plan = gm.kv_admit_request(0, 3000).unwrap();
        assert_eq!(plan.target, 3072);
        assert!(plan.victims.is_empty());
        control.arm_trim_failure(1);
        let err = gm.kv_apply_request(0, false).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("injected pool trim failure") && msg.contains("kept the previous 2048-token caches"), "{msg}");
        assert_eq!(gm.kv_caps(), &caps_before[..], "the rollback restores the previous capacity");
        assert_eq!(installed_kv_bytes(&gm), installed_before, "the rollback restores the previous caches");
        assert_coherent_slot(&gm, 0, 2048);
        assert_coherent_slot(&gm, 1, 1);
        assert!(gm.kv_invalid.iter().all(|&v| !v));
        assert!(gm.kv_request.iter().all(Option::is_none), "the failed apply must clear the request claim");
        assert_eq!(control.trim_count(), 1, "only the failed trim ran");
        assert_quota_clean(&gm, &control);

        // Without the injected fault the same admitted growth succeeds with one trim.
        let plan = gm.kv_admit_request(0, 3000).unwrap();
        assert_eq!(plan.target, 3072);
        gm.kv_apply_request(0, false).unwrap_or_else(|e| panic!("retry after trim failure failed: {e:#}"));
        assert_eq!(gm.kv_caps(), &[3072, 1]);
        assert_coherent_slot(&gm, 0, 3072);
        assert_coherent_slot(&gm, 1, 1);
        assert_eq!(control.trim_count(), 2);
        assert!(gm.kv_invalid.iter().all(|&v| !v));
        assert_quota_clean(&gm, &control);
    }

    /// Plenty of headroom: the token-fitting growth needs no victim and leaves the idle slot alone.
    #[test]
    fn unified_kv_growth_with_headroom_reclaims_no_victim() {
        let path = write_tiny_qwen3_gguf("unified_headroom_plenty");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 65536, 4, 0, 3, true).unwrap();
        let base = gm.kv_caps()[0];
        let per_row = match &gm.layers[0].mixer {
            Mixer::Attn { kc, vc, .. } => (kc[0].len() + vc[0].len()) / base,
            _ => unreachable!(),
        };
        assert!(per_row > 0);
        gm.kv_resize(0, 512, false).unwrap();
        gm.kv_resize(1, 1024, false).unwrap();
        let _ = per_row;
        control.set_mem_free(8 << 30);
        gm.set_active(&[true, false, false]);
        let upto = 4096usize;
        let plan = gm.kv_plan(0, upto).unwrap();
        assert!(plan.victims.is_empty(), "unexpected victims with 8 GiB free: {plan:?}");
        gm.kv_need(0, upto).unwrap_or_else(|e| panic!("growth with free VRAM failed: {e:#}"));
        assert!(gm.kv_caps()[0] >= upto);
        assert_eq!(gm.kv_caps()[1], 1024, "an idle slot must not be reclaimed when headroom is enough");
    }

    /// Issue #197 / review F1: the scheduler preflights/parks for the whole prompt (4,096), but chat prefill grows in
    /// `sys`/`keep`/tail phases whose `upto` is smaller. The first phase must apply the preflighted target and victim
    /// list, not a fresh plan for that phase: with the strict `upto` match the 3,000-row phase grew only to 3,072.
    #[test]
    fn unified_kv_keep_phase_applies_the_preflighted_target() {
        let path = write_tiny_qwen3_gguf("unified_preflight_phase");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        // 6,144 tokens over three slots: the 4,096-row target must reclaim the largest idle slot under the token
        // budget as well, and the default synthetic driver-free headroom easily covers the replacement set.
        let mut gm = GpuModel::load_slots_kv(&m, backend, 6144, 4, 0, 3, true).unwrap();
        gm.kv_resize(0, 512, false).unwrap();
        gm.kv_resize(1, 2048, false).unwrap();
        gm.kv_resize(2, 1024, false).unwrap();
        gm.set_active(&[true, false, false]);
        let plan = gm.kv_plan_preflight(0, 4096).unwrap();
        assert_eq!(plan.target, 4096);
        assert_eq!(plan.victims, vec![1], "the largest idle slot must be reclaimed for the 4,096-row target");
        // A `keep`-phase request for fewer tokens at the same snapshot must still take the preflighted 4,096-row
        // plan (the fresh 3,000-row plan would round to 3,072).
        gm.kv_need(0, 3000).unwrap_or_else(|e| panic!("keep-phase growth failed: {e:#}"));
        assert_eq!(gm.kv_caps()[0], 4096, "the phase must apply the preflighted target, not replan for 3,000");
        assert_eq!(gm.kv_caps()[1], 1);
        assert_eq!(gm.kv_caps()[2], 1024);
        assert_quota_clean(&gm, &control);
    }

    /// Issue #197 / review F1: if the VRAM snapshot fell after preflight, the old strict `upto` check replanned for
    /// the keep phase and reclaimed slot 2, which the scheduler never preflighted or parked. The preflighted plan is
    /// now applied for any phase up to the prompt length; when it no longer fits, growth fails cleanly **before** any
    /// victim is shrunk, leaving capacities, buffer lengths and the valid flags untouched.
    #[test]
    fn unified_kv_tighter_snapshot_in_a_keep_phase_never_shrinks_an_unparked_victim() {
        let path = write_tiny_qwen3_gguf("unified_preflight_tighter");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 6144, 4, 0, 3, true).unwrap();
        let base = gm.kv_caps()[0];
        let per_row = match &gm.layers[0].mixer {
            Mixer::Attn { kc, vc, .. } => (kc[0].len() + vc[0].len()) / base,
            _ => unreachable!(),
        };
        gm.kv_resize(0, 512, false).unwrap();
        gm.kv_resize(1, 2048, false).unwrap();
        gm.kv_resize(2, 1024, false).unwrap();
        gm.set_active(&[true, false, false]);
        control.set_mem_free(2000 * per_row);
        let plan = gm.kv_plan_preflight(0, 4096).unwrap();
        assert_eq!(plan.victims, vec![1]);
        // 20:31-shaped headroom change between preflight and the keep phase. A fresh plan would need both idle
        // slots; the preflighted one still names only slot 1, so it must fail before touching either.
        control.set_mem_free(1000 * per_row);
        let caps_before = gm.kv_caps().to_vec();
        let len_before = match &gm.layers[0].mixer { Mixer::Attn { kc, .. } => kc[0].len(), _ => unreachable!() };
        let live_before = control.live_bytes();
        let err = gm.kv_need(0, 4090).unwrap_err();
        assert!(format!("{err:#}").contains("headroom"), "{err:#}");
        assert_eq!(gm.kv_caps(), &caps_before, "no victim may be shrunk when the preflighted plan no longer fits");
        assert!(gm.kv_invalid.iter().all(|&v| !v));
        assert_eq!(match &gm.layers[0].mixer { Mixer::Attn { kc, .. } => kc[0].len(), _ => unreachable!() }, len_before);
        assert_eq!(control.live_bytes(), live_before, "no allocation may have happened");
    }

    /// K+V bytes per KV row of the one-layer stub model, from the installed buffers.
    fn per_row_bytes(gm: &GpuModel<'_>) -> usize {
        let cap = gm.kv_caps()[0];
        assert!(cap > 0, "fixture slot has no KV capacity");
        match &gm.layers[0].mixer {
            Mixer::Attn { kc, vc, .. } => (kc[0].len() + vc[0].len()) / cap,
            _ => unreachable!(),
        }
    }

    /// Allocations that can only be real K/V replacement buffers (not the 1-byte shrink placeholders or the
    /// placeholders of a target growth, which are smaller than one KV row).
    fn growth_allocs(allocs: &[usize], per_row: usize) -> Vec<usize> {
        allocs.iter().copied().filter(|&b| b >= per_row).collect()
    }

    /// Issue #202: shrinking an idle unified slot returns rows to the unallocated KV quota, but that quota must stay
    /// reserved against non-KV allocations. A 2,000-row non-KV allocation fits the 3,000 rows of free VRAM yet would
    /// eat 2,000 of the 2,047 protected rows; it must fail before the allocator. The admitted 3,000-token growth of
    /// slot 0 then spends its lease and succeeds inside the same physical ceiling, and the remaining reserve still
    /// blocks the next over-reserve allocation while unreserved headroom stays allocatable.
    #[test]
    fn unified_kv_shrink_reserves_released_bytes_from_non_kv_allocation() {
        let path = write_tiny_qwen3_gguf("unified_kv_quota_reserve");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 4096, 4, 0, 2, true).unwrap();
        let per_row = per_row_bytes(&gm);
        assert_eq!(gm.kv_caps(), &[2048, 2048]);
        gm.kv_resize(1, 1, false).unwrap();
        assert_eq!(gm.kv_caps(), &[2048, 1], "slot 1 is back to its one-row floor");

        // Model 3,072 rows of free VRAM after the shrink (freed slot-1 rows included), with the stub ceiling
        // enforcing the same physical limit on live buffers. That exactly covers the 3,072-row replacement under
        // the conservative driver-free growth precheck (issue #235).
        let free_rows = 3072usize;
        control.set_ceiling(control.live_bytes() + free_rows * per_row);
        control.set_mem_free_tracking(free_rows * per_row);
        let before = control.alloc_count();
        // Expert pools and lazy scratch both allocate through Backend::alloc.
        let non_kv = gm.gpu.alloc(2000 * per_row);
        assert!(non_kv.is_err(), "a non-KV allocation must not consume the unified KV reserve: {:?}", non_kv.as_ref().err());
        assert_eq!(control.alloc_count(), before, "the refusal must happen before reaching the allocator");

        // The authorized whole-prompt growth of slot 0 may consume its own lease: 3,000 rows round to 3,072.
        gm.set_active(&[true, false]);
        gm.use_slot(0);
        let plan = gm.kv_admit_request(0, 3000).unwrap();
        assert_eq!(plan.target, 3072);
        gm.kv_apply_request(0, false).unwrap();
        assert_eq!(gm.kv_caps()[0], 3072);
        assert!(gm.kv_invalid.iter().all(|&v| !v), "a successful growth must leave both slots valid");
        assert_eq!(gm.slot_pos(0), 0);
        assert!(gm.slot_tokens(0).is_empty(), "growth must not alter the slot's sequence state");
        gm.kv_clear_request(0);
        // Live K/V is now 3,073 of 4,096 budget rows, leaving 1,023 protected rows. After the 1,024-row growth the
        // card has 2,048 rows of physical free memory, so 1,025 rows remain available to non-KV allocations.
        let refused = gm.gpu.alloc(1100 * per_row);
        assert!(refused.is_err(), "the remaining KV reserve must still block non-KV allocations: {:?}", refused.as_ref().err());
        let allowed = gm.gpu.alloc(500 * per_row);
        assert!(allowed.is_ok(), "non-KV memory outside the reserve must stay allocatable: {:?}", allowed.err());
    }

    /// Issue #202: two whole-prompt reservations cannot both draw the same protected quota. After shrinking both
    /// slots to 512 rows, slot 0's 1,500-token plan (1,536 rows) claims 1,024 of the 1,024 free quota rows; slot 1's
    /// identical plan must fail before mutating anything. Clearing slot 0's reservation releases the claim, and a
    /// replan of slot 0 to a fitting prompt releases it too.
    #[test]
    fn unified_kv_overlapping_prompt_reservations_cannot_double_commit() {
        let path = write_tiny_qwen3_gguf("unified_kv_quota_claims");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 4096, 4, 0, 2, true).unwrap();
        let per_row = per_row_bytes(&gm);
        gm.kv_resize(0, 512, false).unwrap();
        gm.kv_resize(1, 512, false).unwrap();
        control.set_mem_free(8192 * per_row);

        // 2,048 rows of quota are unallocated; each 2,500-token plan rounds to 3,072 rows and needs 2,560 more.
        let plan0 = gm.kv_admit_request(0, 2500).unwrap();
        assert_eq!(plan0.target, 3072);
        assert!(plan0.victims.is_empty());
        assert_eq!(gm.kv_caps(), &[512, 512], "admission does not mutate capacities");
        let err = gm.kv_admit_request(1, 2500).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("quota") || msg.contains("reserve"), "error must name the quota reservation: {msg}");
        assert!(gm.kv_request[0].is_some(), "the first reservation must stay intact");
        assert!(gm.kv_request[1].is_none(), "the rejected reservation must not be retained");
        assert_eq!(gm.kv_caps(), &[512, 512]);
        gm.kv_clear_request(0);
        let plan1 = gm.kv_admit_request(1, 2500).unwrap();
        assert_eq!(plan1.target, 3072, "clearing slot 0's claim must release the reserved bytes");

        // Replanning the same slot replaces its claim: a fitting prompt drops the 2,560-row claim, so the other
        // slot's plan is admitted again.
        gm.kv_clear_request(1);
        gm.kv_admit_request(0, 2500).unwrap();
        let replan = gm.kv_admit_request(0, 512).unwrap();
        assert_eq!(replan.target, 512);
        let plan1 = gm.kv_admit_request(1, 2500).unwrap();
        assert_eq!(plan1.target, 3072);
        gm.kv_clear_request(1);
    }

    /// Issue #202: outside unified KV (`kv_budget == 0`) there is no KV quota reserve, so the ordinary allocation
    /// path behaves as before (the configured margin stays the only policy, and #463's non-unified path is untouched).
    #[test]
    fn non_unified_kv_has_no_quota_reserve() {
        let path = write_tiny_qwen3_gguf("non_unified_no_quota");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let gm = GpuModel::load_slots(&m, backend, 2048, 4, 0, 2).unwrap();
        assert!(!gm.kv_unified());
        let per_row = per_row_bytes(&gm);
        control.set_mem_free(100 * per_row);
        let b = gm.gpu.alloc(200 * per_row);
        assert!(b.is_ok(), "a non-unified model must not reserve unified KV bytes: {:?}", b.as_ref().err());
    }

    /// Issue #202: the ledger follows exact installed bytes across load, shrink, admission/replan/clear, apply,
    /// reset and model drop, and the structured VRAM diagnostics report the same quota state.
    #[test]
    fn unified_kv_quota_ledger_tracks_admit_apply_reset_and_drop() {
        let path = write_tiny_qwen3_gguf("unified_kv_quota_ledger");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 4096, 4, 0, 2, true).unwrap();
        let per_row = per_row_bytes(&gm);
        let st = control.kv_stats();
        assert_eq!(st.quota, 4096 * per_row);
        assert_eq!(st.live, 4096 * per_row, "base K/V occupies the budget");
        assert_eq!(st.protected, 0);
        assert_eq!(st.reserved, 0);
        let diag = gm.kv_quota_diagnostics().expect("unified diagnostics");
        assert_eq!(diag["quota_bytes"], st.quota);
        assert_eq!(diag["live_bytes"], st.live);
        assert_eq!(diag["protected_bytes"], st.protected);
        assert_eq!(diag["reserved_bytes"], 0);
        for key in ["inflight_bytes", "free_bytes", "margin_bytes", "expert_bytes", "prefill_scratch_bytes"] {
            assert!(diag.get(key).is_some(), "diagnostics must report {key}: {diag}");
        }

        gm.kv_resize(1, 1, false).unwrap();
        let st = control.kv_stats();
        assert_eq!(st.live, 2049 * per_row);
        assert_eq!(st.protected, (4096 - 2049) * per_row);

        let plan = gm.kv_admit_request(0, 3000).unwrap();
        assert_eq!(plan.target, 3072);
        let st = control.kv_stats();
        assert_eq!(st.reserved, (3072 - 2048) * per_row, "admission claims only its net growth");
        assert_eq!(st.live, 2049 * per_row, "admission does not install bytes");
        assert_eq!(gm.kv_quota_diagnostics().unwrap()["reserved_bytes"], st.reserved);

        // Replanning to a fitting prompt releases the pending claim.
        let replan = gm.kv_admit_request(0, 1500).unwrap();
        assert_eq!(replan.target, 2048);
        let st = control.kv_stats();
        assert_eq!(st.reserved, 0);
        assert_eq!(st.live, 2049 * per_row);

        gm.kv_admit_request(0, 3000).unwrap();
        gm.kv_apply_request(0, false).unwrap();
        let st = control.kv_stats();
        assert_eq!((gm.kv_caps()[0], gm.kv_caps()[1]), (3072, 1));
        assert_eq!(st.live, 3073 * per_row);
        assert_eq!(st.reserved, 0);
        assert_eq!(st.protected, (4096 - 3073) * per_row);
        gm.kv_clear_request(0);

        gm.use_slot(0);
        gm.reset().unwrap();
        let st = control.kv_stats();
        assert_eq!((gm.kv_caps()[0], gm.kv_caps()[1]), (2048, 1));
        assert_eq!(st.live, 2049 * per_row, "reset shrink releases the live bytes back to the quota");
        assert_eq!(st.reserved, 0);
        assert_eq!(st.protected, (4096 - 2049) * per_row);

        drop(gm);
        assert_eq!(control.kv_stats(), KvQuotaStats::default(), "model drop clears the device quota ledger");
    }

    /// Issue #202: a failed growth with working rollback restores the exact previous live/reserved/protected bytes;
    /// a failed shrink that poisons the slot accounts its placeholders, and reset's baseline rebuild restores the
    /// exact base bytes without leaking a lease or claim.
    #[test]
    fn unified_kv_quota_failed_growth_and_poison_restore_exact_bytes() {
        let path = write_tiny_qwen3_gguf("unified_kv_quota_failure");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 4096, 4, 0, 2, true).unwrap();
        let per_row = per_row_bytes(&gm);
        gm.kv_resize(1, 1, false).unwrap();
        let before = control.kv_stats();
        assert_eq!(before.live, 2049 * per_row);

        // Fail only the new 3,072-row buffers; the 2,048-row rollback buffers are smaller than the threshold.
        control.arm_fail_min(3072 * per_row / 2);
        let err = gm.kv_resize(0, 3072, true).unwrap_err();
        assert!(format!("{err:#}").contains("kept the previous 2048-token caches"), "{err:#}");
        assert_eq!(gm.kv_caps(), &[2048, 1]);
        assert_eq!(control.kv_stats(), before, "rollback must restore the exact installed bytes");
        control.disarm();

        gm.kv_resize(0, 3072, true).unwrap();
        let grown = control.kv_stats();
        assert_eq!(grown.live, 3073 * per_row);
        assert_eq!(grown.protected, (4096 - 3073) * per_row);

        // Shrink failure after release: the slot holds two 1-byte placeholders until reset rebuilds it.
        control.arm_fail_min(1024);
        let err = gm.erase_slot(0).unwrap_err();
        assert!(format!("{err:#}").contains("invalid until reset"), "{err:#}");
        assert!(gm.kv_invalid[0]);
        let poisoned = control.kv_stats();
        assert_eq!(poisoned.live, per_row + 2, "the ledger accounts only slot 1's row plus the two 1-byte placeholders");
        assert_eq!(poisoned.reserved, 0);
        assert_eq!(poisoned.protected, 4096 * per_row - (per_row + 2));
        control.disarm();

        gm.erase_slot(0).unwrap();
        assert!(!gm.kv_invalid[0]);
        assert_eq!(gm.kv_caps()[0], 2048);
        let rebuilt = control.kv_stats();
        assert_eq!(rebuilt.live, 2049 * per_row);
        assert_eq!(rebuilt.reserved, 0);
        assert_eq!(rebuilt.protected, (4096 - 2049) * per_row);
    }

    /// Issue #208: taking the nextn MTP head aside for an image prompt must not change unified quota accounting.
    /// The head's KV buffers stay installed (the ledger's `live` still counts them), so an unchanged admission for
    /// a short prompt must keep zero claim and succeed. On `4854facb`, the load-time `kv_per_row` includes the head
    /// while `slot_kv_installed_bytes` omits it once `self.mtp` is `None`, turning an unchanged plan into a bogus
    /// protected-quota growth refusal that also prevents the next text prefill from reaching `drafts_back`.
    #[test]
    fn unified_kv_admission_while_mtp_head_set_aside_keeps_zero_claim() {
        let path = write_tiny_mtp_gguf("kv208_admit", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv_mtp(&m, backend, 1025, 4, 0, 2, 2, true).unwrap();
        assert!(gm.kv_unified());
        assert!(gm.mtp.is_some(), "fixture must load the nextn MTP head");
        assert_eq!(gm.kv_caps(), &[512, 512]);
        let per_row = gm.kv_per_row;
        let installed_before: Vec<usize> = (0..gm.slots()).map(|s| gm.kv_slot_installed_bytes(s)).collect();
        assert!(installed_before.iter().all(|&b| b == per_row * 512));
        let rows_before = gm.kv_slot_rows(0);
        assert_eq!(rows_before.len(), 2, "fixture must have its main attention target + the MTP head: {rows_before:?}");
        assert_eq!(rows_before.iter().filter(|r| r.0).count(), 1);

        // What `prefill_image_body` does for an image prompt (gpu_model.rs:2704): set the head aside, keeping its
        // KV buffers installed.
        let mtp = gm.mtp.take();
        gm.drafts_off = Some((mtp, None, None));
        assert!(gm.mtp.is_none() && gm.drafts_off.as_ref().is_some_and(|d| d.0.is_some()));

        // 100 tokens fit the 512-row base capacity: unchanged plan, zero claim, no quota refusal.
        let prompt: Vec<u32> = (1..=100u32).map(|i| 1 + i % 16).collect();
        let plan = gm.kv_admit_request(0, prompt.len())
            .unwrap_or_else(|e| panic!("short admission with the MTP head set aside must not be refused: {e:#}"));
        assert_eq!(plan.target, 512);
        assert!(plan.victims.is_empty());
        assert_eq!(gm.kv_caps(), &[512, 512], "admission mutates no capacities");
        let st = control.kv_stats();
        assert_eq!(st.reserved, 0, "an unchanged plan claims no unallocated quota: {st:?}");
        assert_eq!(st.live, per_row * 1024);

        // Setting the head aside must not change the installed target set, its bytes, or the coherence view.
        let installed_aside: Vec<usize> = (0..gm.slots()).map(|s| gm.kv_slot_installed_bytes(s)).collect();
        assert_eq!(installed_aside, installed_before, "taking the MTP head aside keeps its KV bytes installed");
        assert_eq!(gm.kv_slot_rows(0), rows_before);
        assert!(gm.kv_cap_matches_buffers(0) && gm.kv_cap_matches_buffers(1));

        gm.kv_apply_request(0, false).unwrap();
        gm.use_slot(0);
        let (_, reused) = gm.prefill_cached(&prompt, 0, 0).unwrap();
        assert_eq!(reused, 0);
        assert!(gm.mtp.is_some(), "the next text prefill takes the draft head back");
        assert!(gm.drafts_off.is_none());
        assert_eq!(gm.kv_caps(), &[512, 512]);
        assert_coherent_slot(&gm, 0, 512);
        assert_quota_clean(&gm, &control);
    }

    /// Issue #208: an admission that grows a unified slot while the MTP head is in `drafts_off` must size and
    /// account the aside head like the live one: the plan's net claim includes the head bytes, the resize
    /// transaction moves its buffers to the new capacity, `kv_slot_rows`/coherence see the new rows, and the quota
    /// ledger settles on the exact installed bytes.
    #[test]
    fn unified_kv_growth_while_mtp_head_set_aside_resizes_head_and_settles_quota() {
        let path = write_tiny_mtp_gguf("kv208_grow", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv_mtp(&m, backend, 2049, 4, 0, 2, 2, true).unwrap();
        assert!(gm.kv_unified());
        assert!(gm.mtp.is_some());
        assert_eq!(gm.kv_caps(), &[1024, 1024]);
        let per_row = gm.kv_per_row;
        assert_eq!(gm.kv_slot_rows(0).len(), 2, "fixture must have its main attention target + the MTP head");
        let mtp = gm.mtp.take();
        gm.drafts_off = Some((mtp, None, None));
        assert!(gm.mtp.is_none());

        gm.use_slot(0);
        gm.set_active(&[true, false]);
        // 1,500 tokens grow slot 0 to 2,048 rows and reclaim idle slot 1 to its one-row floor.
        let plan = gm.kv_admit_request(0, 1500)
            .unwrap_or_else(|e| panic!("growth admission with the MTP head set aside must not be refused: {e:#}"));
        assert_eq!(plan.target, 2048);
        assert_eq!(plan.victims, vec![1]);
        let st = control.kv_stats();
        assert_eq!(st.reserved, per_row, "net growth: slot 0 +1,024 rows minus slot 1's 1,023 released rows");
        assert_eq!(st.live, per_row * 2048, "live stays at the two base slots before the growth");
        gm.kv_apply_request(0, false).unwrap();
        assert_eq!(gm.kv_caps(), &[2048, 1]);
        // The head was aside during the resize but shares the slot capacity: every target, including the MTP head,
        // must now hold the new row count for the grown slot.
        let rows = gm.kv_slot_rows(0);
        assert_eq!(rows.len(), 2, "main attention target + the aside MTP head: {rows:?}");
        assert_eq!(rows.iter().filter(|r| r.0).count(), 1);
        for (mtp, k, v) in rows {
            assert_eq!((k, v), (2048, 2048), "slot 0 rows (mtp {mtp})");
        }
        assert_eq!(gm.kv_slot_installed_bytes(0), per_row * 2048);
        assert_eq!(gm.kv_slot_installed_bytes(1), per_row);
        let st = control.kv_stats();
        assert_eq!(st.live, per_row * 2049);
        assert_eq!(st.reserved, 0);
        assert_eq!(st.inflight, 0);
        assert_eq!(st.live, installed_kv_bytes(&gm));

        // The next text prefill's `drafts_back` restores the head while the whole-prompt reservation is active;
        // reset keeps the reserved capacity and the restored slot stays coherent.
        gm.drafts_back().unwrap();
        assert!(gm.mtp.is_some());
        assert!(gm.drafts_off.is_none());
        assert_eq!(gm.kv_caps(), &[2048, 1]);
        assert_coherent_slot(&gm, 0, 2048);
        gm.kv_clear_request(0);
        assert_quota_clean(&gm, &control);
    }

    /// Issue #234: under unified KV with an MTP draft head, an image turn resets the selected slot and takes the
    /// head aside. Before the fix that reset dropped the slot's stable saved prefix without preserving it in L2, so
    /// the next same-owner unscoped text turn had to prefill from zero. A→B→image(A)→A→B with prompts above the
    /// base share exercises target growth, victim reclamation and the bounded L2 pool: A and B must both return
    /// with `reused > 0`, exact saved scope/tokens, coherent capacities, valid slots and no leaked reservation.
    #[test]
    fn unified_image_turn_preserves_saved_prefix_a_b_image_a_a_b() {
        use crate::gpu_model::Scope;
        let path = write_tiny_mtp_gguf("image_turn_preserve_234", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        // ctx 5000 over 3 slots = base 1666 each; prompts of 1800/1801 grow targets to 2048.
        let mut gm = GpuModel::load_slots_kv_mtp(&m, backend, 5000, 4, 0, 2, 3, true).unwrap();
        assert!(gm.kv_unified());
        assert!(gm.mtp.is_some(), "fixture must load the MTP draft head onto the slots");
        assert_eq!(gm.kv_caps(), &[1666, 1666, 1666]);
        gm.cache_ram = 64 << 20;
        let (owner, scope) = (7u64, Scope::new(7, None));
        gm.owner = owner;
        gm.conversation = None;
        let a: Vec<u32> = (0..1800).map(|i| 1 + ((i * 7 + 3) % 15) as u32).collect();
        let b: Vec<u32> = (0..1801).map(|i| 1 + ((i * 5 + 9) % 15) as u32).collect();
        let (ka, kb) = (1799usize, 1800usize);

        // A grows slot 0 to 2048 and reclaims the idle slot 1; slot 2 stays at its base capacity.
        gm.use_slot(0);
        let (_, r0) = gm.prefill_cached(&a, 0, ka).unwrap();
        assert_eq!(r0, 0);
        assert_eq!(gm.kv_caps(), &[2048, 1, 1666]);
        assert_eq!(gm.slot_saved(0).0, &a[..ka]);
        assert_eq!(gm.slot_saved_scope(0), &scope);

        // B grows slot 2 to 2048 while A remains resident in slot 0 (growth reuses the already-reclaimed slot 1).
        gm.use_slot(2);
        let (_, rb0) = gm.prefill_cached(&b, 0, kb).unwrap();
        assert_eq!(rb0, 0);
        assert_eq!(gm.kv_caps(), &[2048, 1, 2048]);
        assert_eq!(gm.slot_saved(2).0, &b[..kb]);
        assert_eq!(gm.slot_saved(0).0, &a[..ka], "A must still be resident before the image turn");

        // Image turn of A on A's slot: the MTP head is set aside and the slot reset; the saved A boundary must be
        // preserved before that reset, with the head-shaped buffers still present.
        gm.use_slot(0);
        gm.owner = owner;
        gm.conversation = None;
        let mut base_ids = vec![4u32; 300];
        base_ids.extend([1, 2, 3]); // vision_start, image_pad, vision_end
        base_ids.extend(vec![5u32; 300]);
        let p = crate::vision::expand_images(&base_ids, 1, 3, 2, &[(2, 2)]).unwrap();
        assert_eq!(p.ids.len(), 606);
        let embs = vec![vec![vec![0.1f32; 64]; p.images[0].n_tokens()]];
        let hashes = [7u64];
        let (image_logits, image_reused) = gm.prefill_image_cached_with(&p, &embs, &hashes, 0, 0, &mut |_| Ok(()))
            .unwrap_or_else(|e| panic!("image prompt failed: {e:#}"));
        assert!(!image_logits.is_empty());
        assert_eq!(image_reused, 0);
        assert!(gm.mtp.is_none() && gm.drafts_off.is_some(),
            "the fixture must actually enter the MTP head / drafts_off image branch");
        assert!(gm.parked.iter().any(|pk| pk.ids == a[..ka] && pk.scope == scope),
            "the image-source saved boundary A must be parked in the bounded L2 pool before reset");

        // Returning A with its saved boundary must restore the pre-image prefix from L2 (no re-prefill of A)
        // while B remains resident in slot 2.
        gm.use_slot(0);
        gm.owner = owner;
        gm.conversation = None;
        let (logits_a, r1) = gm.prefill_cached(&a, 0, ka)
            .unwrap_or_else(|e| panic!("returning A failed: {e:#}"));
        assert!(logits_a.iter().all(|x| x.is_finite()));
        assert!(gm.mtp.is_some() && gm.drafts_off.is_none(), "returning text takes the MTP head back");
        assert_eq!(r1, ka, "returning A must reuse the pre-image saved prefix from L2");
        assert_eq!(gm.slot_saved(0).0, &a[..ka]);
        assert_eq!(gm.slot_saved_scope(0), &scope);
        assert_eq!(gm.kv_caps(), &[2048, 1, 2048]);
        let snapshot = gm.parked_cache_snapshot();
        assert!(snapshot.hits >= 1 && snapshot.restores >= 1, "the restored prefix must count as an L2 restore");
        assert!(snapshot.bytes <= gm.cache_ram as u64, "the bounded L2 pool must stay within cache_ram");

        // Returning B reuses B's resident saved prefix as well: neither unscoped context lost its state.
        gm.use_slot(2);
        gm.owner = owner;
        gm.conversation = None;
        let (logits_b, r2) = gm.prefill_cached(&b, 0, kb)
            .unwrap_or_else(|e| panic!("returning B failed: {e:#}"));
        assert!(logits_b.iter().all(|x| x.is_finite()));
        assert_eq!(r2, kb, "returning B must reuse its resident saved prefix");
        assert_eq!(gm.slot_saved(2).0, &b[..kb]);
        assert_eq!(gm.slot_saved_scope(2), &scope);

        for s in 0..3 {
            let cap = gm.kv_caps()[s];
            assert_coherent_slot(&gm, s, cap);
        }
        assert!(gm.kv_invalid.iter().all(|&v| !v));
        assert!(gm.kv_request.iter().all(Option::is_none), "no whole-prompt reservation may remain");
        assert!(gm.parked_cache_snapshot().bytes <= gm.cache_ram as u64);
        assert_quota_clean(&gm, &control);
    }

    /// Issue #239: repeated image turns must reuse the image-shifted saved prefix even when an interleaved text
    /// turn restores the draft head and the scheduler released the idle image slot (parking its head-aside prefix
    /// in L2) before the next image turn. On the base revision `reset_idle_image_slot` and `prefill_image_body` drop
    /// the image prefix and the next image prompt reuses 0 tokens.
    #[test]
    fn unified_image_prefix_reuses_across_interleaved_text_and_reset_idle() {
        use crate::gpu_model::Scope;
        let path = write_tiny_mtp_gguf("image_prefix_reuse_239", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv_mtp(&m, backend, 5000, 4, 0, 2, 3, true).unwrap();
        assert!(gm.kv_unified());
        assert!(gm.mtp.is_some(), "fixture must load the MTP draft head onto the slots");
        gm.cache_ram = 64 << 20;
        let (owner, scope) = (7u64, Scope::new(7, None));
        gm.owner = owner;
        gm.conversation = None;
        // ~1706 rows, above the 1666 base share: the image turn grows slot 0 to 2048 and reclaims an idle slot.
        let mut base_ids = vec![4u32; 850];
        base_ids.extend([1, 2, 3]); // vision_start, image_pad, vision_end
        base_ids.extend(vec![5u32; 850]);
        let p = crate::vision::expand_images(&base_ids, 1, 3, 2, &[(2, 2)]).unwrap();
        assert!(p.ids.len() > 1666, "the image prompt must exceed the base per-slot share");
        let embs = vec![vec![vec![0.1f32; 64]; p.images[0].n_tokens()]];
        let hashes = [7u64];
        let keys = p.cache_keys(&hashes);
        let keep = p.ids.len() - 1;

        gm.use_slot(0);
        let (_, r0) = gm.prefill_image_cached_with(&p, &embs, &hashes, 0, keep, &mut |_| Ok(()))
            .unwrap_or_else(|e| panic!("first image prompt failed: {e:#}"));
        assert_eq!(r0, 0);
        assert!(gm.mtp.is_none() && gm.drafts_off.is_some(), "fixture must enter the head-aside image branch");
        assert_eq!(gm.kv_caps()[0], 2048, "the image prompt must grow its slot above the base share");
        assert!(gm.kv_caps()[1] == 1 || gm.kv_caps()[2] == 1, "the growth must reclaim an idle victim");
        assert_eq!(gm.slot_saved(0).0, &keys[..keep]);
        assert_eq!(gm.slot_saved_scope(0), &scope);

        // Scheduler-style idle release parks the head-aside image prefix in L2 and resets the shifted slot.
        assert!(gm.reset_idle_image_slot(0).unwrap());
        assert_eq!(gm.kv_caps()[0], 1666, "the released image slot returns to the base share");
        assert!(gm.slot_saved(0).0.is_empty());
        assert_eq!(gm.parked_cache_snapshot().entries, 1, "the image prefix must be parked while idle");

        // An interleaved text turn on another slot takes the draft head back and leaves the parked image state alone.
        let text: Vec<u32> = (0..80).map(|i| 1 + ((i * 3 + 1) % 15) as u32).collect();
        gm.use_slot(1);
        gm.owner = owner;
        gm.conversation = None;
        let (_, rt) = gm.prefill_cached(&text, 0, text.len() - 1).unwrap();
        assert_eq!(rt, 0);
        assert!(gm.mtp.is_some() && gm.drafts_off.is_none(), "text takes the MTP head back");

        // The repeated image turn (head present again) restores the saved prefix from L2 instead of prefilling it.
        gm.use_slot(0);
        gm.owner = owner;
        gm.conversation = None;
        let (logits, r1) = gm.prefill_image_cached_with(&p, &embs, &hashes, 0, keep, &mut |_| Ok(()))
            .unwrap_or_else(|e| panic!("repeated image prompt failed: {e:#}"));
        assert!(logits.iter().all(|x| x.is_finite()));
        assert_eq!(r1, keep, "the repeated image prompt must reuse the saved image prefix from L2");
        assert_eq!(gm.slot_saved(0).0, &keys[..keep]);
        assert_eq!(gm.slot_saved_scope(0), &scope);
        assert_eq!(
            gm.slot_tokens(0),
            &p.ids[..],
            "the restored live history must keep the original image_pad token ids, not the saved cache keys"
        );
        assert!(gm.mtp.is_none() && gm.drafts_off.is_some());
        let snapshot = gm.parked_cache_snapshot();
        assert!(snapshot.hits >= 1 && snapshot.restores >= 1, "the restored image prefix must count as an L2 restore");
        assert!(snapshot.bytes <= gm.cache_ram as u64);
        for s in 0..3 { assert_coherent_slot(&gm, s, gm.kv_caps()[s]); }
        assert!(gm.kv_invalid.iter().all(|&v| !v));
        assert!(gm.kv_request.iter().all(Option::is_none), "no whole-prompt reservation may remain");
        assert_quota_clean(&gm, &control);
    }

    /// Issue #239: a text state saved with the MTP head present must survive an interleaved image turn.
    /// `drafts_back` restores the head, synchronizes it to the slot and rewinds only the live tail beyond the
    /// saved boundary, so the returning text prompt reuses the saved prefix with `mtp_synced()` true instead of
    /// resetting the slot. On the base revision `drafts_back` resets the slot and the returning text reuses 0.
    #[test]
    fn unified_text_prefix_survives_an_image_turn_with_mtp() {
        use crate::gpu_model::Scope;
        let path = write_tiny_mtp_gguf("text_prefix_reuse_239", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv_mtp(&m, backend, 5000, 4, 0, 2, 3, true).unwrap();
        assert!(gm.kv_unified());
        assert!(gm.mtp.is_some(), "fixture must load the MTP draft head onto the slots");
        gm.cache_ram = 64 << 20;
        let (owner, scope) = (7u64, Scope::new(7, None));
        gm.owner = owner;
        gm.conversation = None;
        // ~1800 rows, above the 1666 base share: the text turn grows slot 0 to 2048 and reclaims an idle slot.
        let a: Vec<u32> = (0..1800).map(|i| 1 + ((i * 7 + 3) % 15) as u32).collect();
        let ka = 1799usize;

        gm.use_slot(0);
        let (_, r0) = gm.prefill_cached(&a, 0, ka).unwrap();
        assert_eq!(r0, 0);
        assert_eq!(gm.kv_caps()[0], 2048, "the text prompt must grow its slot above the base share");
        assert!(gm.kv_caps()[1] == 1 || gm.kv_caps()[2] == 1, "the growth must reclaim an idle victim");
        assert_eq!(gm.slot_saved(0).0, &a[..ka]);
        assert_eq!(gm.slot_saved_scope(0), &scope);

        // An image turn on another slot takes the draft head aside; the text slot's saved state stays resident.
        let mut base_ids = vec![4u32; 40];
        base_ids.extend([1, 2, 3]);
        base_ids.extend(vec![5u32; 40]);
        let p = crate::vision::expand_images(&base_ids, 1, 3, 2, &[(2, 2)]).unwrap();
        let embs = vec![vec![vec![0.1f32; 64]; p.images[0].n_tokens()]];
        let hashes = [7u64];
        gm.use_slot(1);
        gm.owner = owner;
        gm.conversation = None;
        let (_, rimg) = gm.prefill_image_cached_with(&p, &embs, &hashes, 0, p.ids.len() - 1, &mut |_| Ok(()))
            .unwrap_or_else(|e| panic!("image prompt failed: {e:#}"));
        assert_eq!(rimg, 0);
        assert!(gm.mtp.is_none() && gm.drafts_off.is_some());

        // Returning with an extended text prompt reuses the saved prefix and re-synchronizes the MTP head.
        let mut a2 = a.clone();
        a2.extend([6u32, 7, 8, 9]);
        let ka2 = a2.len() - 1;
        gm.use_slot(0);
        gm.owner = owner;
        gm.conversation = None;
        let (logits, r1) = gm.prefill_cached(&a2, 0, ka2)
            .unwrap_or_else(|e| panic!("returning text failed: {e:#}"));
        assert!(logits.iter().all(|x| x.is_finite()));
        assert_eq!(r1, ka, "returning text must reuse the prefix saved before the image turn");
        assert!(gm.mtp.is_some() && gm.drafts_off.is_none());
        assert!(gm.mtp_synced(), "the MTP head must be synchronized after the kept prefix prefill");
        assert_eq!(gm.slot_saved(0).0, &a2[..ka2]);
        assert_eq!(gm.slot_saved_scope(0), &scope);
        for s in 0..3 { assert_coherent_slot(&gm, s, gm.kv_caps()[s]); }
        assert!(gm.kv_invalid.iter().all(|&v| !v));
        assert!(gm.kv_request.iter().all(Option::is_none), "no whole-prompt reservation may remain");
        assert!(gm.parked_cache_snapshot().bytes <= gm.cache_ram as u64);
        assert_quota_clean(&gm, &control);
    }

    /// Issue #200: a token-budget-fitting prompt whose exact whole-prompt target does not fit the device headroom
    /// (with every other slot active, so no eligible victim) must fail at admission, before any cache/prefill
    /// mutation or forward. On the base revision the first `sys` phase grows the slot and runs forwards, then a
    /// later phase fails after partial prefill/state changes (or a later growth is silently planned from a shorter
    /// phase).
    #[test]
    fn unified_infeasible_whole_prompt_fails_before_mutation() {
        let path = write_tiny_qwen3_gguf("unified_whole_prompt_infeasible");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 32768, 64, 0, 3, true).unwrap();
        gm.kv_resize(0, 512, false).unwrap();
        let per_row = per_row_bytes(&gm);
        // The card starts with 3,000 rows of free VRAM and falls as the slot grows; the 5,120-row target would
        // need 4,608 additional rows, more than the 2,560 rows free above the target's old 512 rows.
        control.set_mem_free_tracking(3000 * per_row);
        gm.set_active(&[true, true, true]);
        gm.use_slot(0);
        let tokens: Vec<u32> = (0..5000).map(|i| (i % 100 + 1) as u32).collect();
        let caps_before = gm.kv_caps().to_vec();
        let buf_before = match &gm.layers[0].mixer { Mixer::Attn { kc, .. } => kc[0].len(), _ => unreachable!() };
        let live_before = control.live_bytes();
        let allocs_before = control.alloc_count();
        let ops_before = control.ops();
        let err = gm.prefill_cached_with(&tokens, 3000, 4000, &mut |_| Ok(())).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("headroom"), "error must explain the physical limit: {msg}");
        assert_eq!(gm.kv_caps(), &caps_before[..], "a rejected whole prompt must not change capacities");
        assert!(gm.kv_invalid.iter().all(|&v| !v), "a rejected whole prompt must not poison any slot");
        assert_eq!(match &gm.layers[0].mixer { Mixer::Attn { kc, .. } => kc[0].len(), _ => unreachable!() },
            buf_before, "a rejected whole prompt must not replace K/V buffers");
        assert_eq!(control.live_bytes(), live_before, "no allocation may happen before admission rejects the prompt");
        assert!(control.allocations_since(allocs_before).is_empty(), "no buffer allocation before rejection");
        assert_eq!(control.ops(), ops_before, "no forward may run before admission rejects the prompt");
        assert_eq!(gm.slot_pos(0), 0, "no token may be prefilled before admission rejects the prompt");
        assert!(gm.slot_tokens(0).is_empty(), "the slot must keep no partial prompt history");
        assert!(gm.saved_ids.is_empty() && gm.history.is_empty(), "no cache state may change before rejection");
    }

    /// Issue #200: a feasible long prompt (5,000 rows, `sys=3,000`, `keep=4,000`, target 5,120 from 512) must grow
    /// its K/V target exactly once, even though the final prompt is above 90% of the planned capacity and goes
    /// through three prefill phases and many chunks. On the base revision each phase/chunk boundary re-plans and
    /// grows proactively (3,072 -> 5,120 -> 7,168): three target growths.
    #[test]
    fn unified_feasible_long_prompt_grows_target_once_across_phases() {
        let path = write_tiny_qwen3_gguf("unified_whole_prompt_once");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 32768, 64, 0, 3, true).unwrap();
        gm.kv_resize(0, 512, false).unwrap();
        let per_row = per_row_bytes(&gm);
        gm.set_active(&[true, true, true]);
        gm.use_slot(0);
        let tokens: Vec<u32> = (0..5000).map(|i| ((i * 7) % 100 + 1) as u32).collect();
        let allocs_before = control.alloc_count();
        let (logits, reused) = gm.prefill_cached_with(&tokens, 3000, 4000, &mut |_| Ok(())).unwrap();
        assert_eq!(reused, 0);
        assert_eq!(gm.kv_caps()[0], 5120, "the whole prompt must use the exact 5,120-row target once");
        let allocs = growth_allocs(&control.allocations_since(allocs_before), per_row);
        assert_eq!(allocs.len(), 2, "exactly one K/V growth pair (one layer): {allocs:?}");
        let want_buf = per_row / 2 * 5120;
        assert!(allocs.iter().all(|&b| b == want_buf), "growth buffers {allocs:?} != {want_buf}");
        assert_eq!(gm.slot_tokens(0), &tokens[..]);
        assert_eq!(gm.slot_pos(0), 5000);
        // A fresh model with enough capacity upfront prefills the same prompt through the raw prefill path.
        let oracle_path = write_tiny_qwen3_gguf("unified_whole_prompt_once_oracle");
        let oracle_gg = Gguf::open(&oracle_path.0).unwrap();
        let oracle_m = Model::load(&oracle_gg).unwrap();
        let mut oracle = GpuModel::load_slots_kv(&oracle_m, StubBackend::new(), 32768, 64, 0, 3, true).unwrap();
        oracle.kv_resize(0, 8192, false).unwrap();
        oracle.use_slot(0);
        let ref_logits = oracle.prefill_with(&tokens, &mut |_| Ok(())).unwrap();
        assert_eq!(gm.slot_tokens(0), oracle.slot_tokens(0), "prompt history must match a fresh reference");
        assert_eq!(logits, ref_logits, "prompt logits must match a fresh reference");
    }

    /// Issue #200: a prompt that already fits the slot above 90% of its capacity must not trigger the proactive
    /// growth policy. On the base revision the tail phase sees 950 > 90% of 1,024 and grows proactively (to 3,070);
    /// with the whole-prompt reservation the 1,024-row capacity is kept and nothing is allocated.
    #[test]
    fn unified_fitting_prompt_above_ninety_percent_does_not_grow() {
        let path = write_tiny_qwen3_gguf("unified_whole_prompt_fits");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 3072, 64, 0, 3, true).unwrap();
        assert_eq!(gm.kv_caps(), &[1024, 1024, 1024]);
        gm.use_slot(0);
        let tokens: Vec<u32> = (0..950).map(|i| (i % 100 + 1) as u32).collect();
        let allocs_before = control.alloc_count();
        let (_, reused) = gm.prefill_cached_with(&tokens, 0, 900, &mut |_| Ok(())).unwrap();
        assert_eq!(reused, 0);
        assert_eq!(gm.kv_caps(), &[1024, 1024, 1024], "a fitting prompt above 90% must not grow proactively");
        assert!(control.allocations_since(allocs_before).is_empty(), "no allocation is needed for a fitting prompt");
        assert_eq!(gm.slot_tokens(0), &tokens[..]);
        assert_eq!(gm.slot_pos(0), 950);
    }

    /// Issue #200: the admitted whole-prompt plan stays effective across the phases even when a later `mem_info`
    /// snapshot is much tighter. The admission plan names only slot 1 as victim; a lower snapshot after the first
    /// forward must not replan for a shorter phase, nominate slot 2 (which the scheduler never parked), or resize
    /// the target again. On the base revision the lowered snapshot fails the next proactive growth.
    #[test]
    fn unified_request_plan_stays_effective_after_tighter_snapshot() {
        let path = write_tiny_qwen3_gguf("unified_whole_prompt_tighter");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 6144, 64, 0, 3, true).unwrap();
        gm.kv_resize(0, 512, false).unwrap();
        gm.kv_resize(1, 2048, false).unwrap();
        gm.kv_resize(2, 1024, false).unwrap();
        let per_row = per_row_bytes(&gm);
        gm.set_active(&[true, false, false]);
        gm.use_slot(0);
        let tokens: Vec<u32> = (0..4096).map(|i| (i % 100 + 1) as u32).collect();
        let allocs_before = control.alloc_count();
        let mut lowered = false;
        let ctl = control.clone();
        let (_, reused) = gm.prefill_cached_with(&tokens, 3000, 3500, &mut |_| {
            if !lowered {
                lowered = true;
                ctl.set_mem_free(100 * per_row);
            }
            Ok(())
        }).unwrap_or_else(|e| panic!("plan must stay effective across phases: {e:#}"));
        assert_eq!(reused, 0);
        assert!(lowered, "the between hook must have run");
        assert_eq!(gm.kv_caps(), &[4096, 1, 1024], "only the admitted plan's victim may be reclaimed");
        let allocs = growth_allocs(&control.allocations_since(allocs_before), per_row);
        assert_eq!(allocs.len(), 2, "one target growth total: {allocs:?}");
        let want = per_row / 2 * 4096;
        assert!(allocs.iter().all(|&b| b == want), "growth buffers {allocs:?} != {want}");
        assert_eq!(gm.slot_tokens(0), &tokens[..]);
        assert_eq!(gm.slot_pos(0), 4096);
    }

    /// Issue #200: an image prompt must use the same exact whole-prompt target over its text/image/text rows and
    /// grow once. On the base revision the text/image/text paths trigger proactive growths (3,072 -> 5,120 ->
    /// 7,168); with admission the 5,120-row target is applied once and the image steps reuse it.
    #[test]
    fn unified_image_prompt_grows_full_target_once() {
        let path = write_tiny_qwen3_gguf("unified_image_prompt_once");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 32768, 64, 0, 3, true).unwrap();
        gm.kv_resize(0, 512, false).unwrap();
        let per_row = per_row_bytes(&gm);
        gm.set_active(&[true, true, true]);
        gm.use_slot(0);
        let mut base_ids = vec![4u32; 1000];
        base_ids.extend([1, 2, 3]); // vision_start, image_pad, vision_end
        base_ids.extend(vec![5u32; 998]);
        let p = crate::vision::expand_images(&base_ids, 1, 3, 2, &[(100, 30)]).unwrap();
        assert_eq!(p.ids.len(), 5000, "expanded prompt rows");
        assert_eq!(p.images[0].n_tokens(), 3000);
        let embs = vec![vec![vec![0.1f32; 64]; p.images[0].n_tokens()]];
        let allocs_before = control.alloc_count();
        let (logits, reused) = gm.prefill_image_cached_with(&p, &embs, &[], 0, 0, &mut |_| Ok(()))
            .unwrap_or_else(|e| panic!("image prompt failed: {e:#}"));
        assert_eq!(reused, 0);
        assert_eq!(gm.kv_caps()[0], 5120, "the image prompt must use the exact 5,120-row target once");
        let allocs = growth_allocs(&control.allocations_since(allocs_before), per_row);
        assert_eq!(allocs.len(), 2, "one K/V growth pair over the whole image prompt: {allocs:?}");
        let want = per_row / 2 * 5120;
        assert!(allocs.iter().all(|&b| b == want), "growth buffers {allocs:?} != {want}");
        assert!(!logits.is_empty());
        assert_eq!(gm.slot_tokens(0).len(), 5000, "all expanded image rows must be in the slot history");
        assert_eq!(gm.slot_pos(0), 5000);
    }

    /// Issue #206: cached prompts call `prefill_with` separately for the `sys`, `keep` and tail phases. With
    /// `chunk = 4`, `short = 0`, a 9-token prompt and `sys = 3`, `keep = 6`, each phase is one chunk, so on the base
    /// revision the between-chunk hook never runs and a held decoding slot is not serviced until the whole prompt ends.
    /// The prompt-scoped yield must run the held slot's decode step after the phase boundary at positions 3 and 6,
    /// keep the prompt's slot current and its whole-prompt reservation active, and leave the prompt's logits, history,
    /// saved prefix/scope, capacity and cleared reservation equal to a no-interleave run.
    #[test]
    fn unified_cached_prompt_yields_between_phases_without_changing_state() {
        use crate::gpu_model::Scope;
        let tokens = [1u32, 2, 3, 4, 5, 6, 7, 8, 9];
        let (sys, keep) = (3usize, 6usize);
        let (owner, conversation) = (7u64, Some("interleave-conv"));
        let scope = Scope::new(owner, conversation);

        let path = write_tiny_qwen3_gguf("interleave_phases");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load_slots_kv(&m, StubBackend::new(), 1024, 4, 0, 2, true).unwrap();
        assert!(gm.kv_unified());
        gm.short = 0;
        gm.set_active(&[true, true]);
        // Slot 1 holds an active decoding sequence while slot 0 prefills its cached prompt.
        gm.use_slot(1);
        gm.step(10).unwrap();
        gm.use_slot(0);
        gm.owner = owner;
        gm.conversation = conversation.map(str::to_string);

        let mut yields = Vec::new();
        let mut guard_active = true;
        let (logits, reused) = gm.prefill_cached_with(&tokens, sys, keep, &mut |g| {
            assert_eq!(g.current_slot(), 0, "the prefill slot must be current at a yield");
            let pos = g.slot_pos(0);
            assert_eq!(g.slot_tokens(0), &tokens[..pos], "prompt history must match the current phase position");
            yields.push(pos);
            guard_active &= g.kv_request[0].is_some();
            // Leave another slot current, as the real scheduler hook may: the prompt must restore its own slot.
            g.use_slot(1);
            g.step(11 + yields.len() as u32 - 1)?;
            Ok(())
        }).unwrap_or_else(|e| panic!("cached prompt failed: {e:#}"));

        assert_eq!(yields, vec![3, 6], "one yield after each cached phase boundary, none before the first forward");
        assert!(guard_active, "the whole-prompt reservation must stay active across phase yields");
        assert_eq!(gm.current_slot(), 0, "the prefill slot must be current after the prompt");
        assert_eq!(gm.slot_pos(0), tokens.len());
        assert_eq!(gm.slot_tokens(0), &tokens[..]);
        assert_eq!(reused, 0);
        assert_eq!(gm.slot_saved(0).0, &tokens[..keep], "the saved prefix must be the keep phase's prompt prefix");
        assert_eq!(gm.slot_saved_scope(0), &scope);
        assert_eq!(gm.slot_live_scope(0), &scope);
        assert!(gm.kv_request[0].is_none(), "the reservation must be cleared before decode");
        // Both yields ran a real decode step on the held slot.
        assert_eq!(gm.slot_pos(1), 3);
        assert_eq!(gm.slot_tokens(1), &[10, 11, 12]);

        // The identical prompt without interleaving must produce the same result and slot state.
        let oracle_path = write_tiny_qwen3_gguf("interleave_phases_oracle");
        let oracle_gg = Gguf::open(&oracle_path.0).unwrap();
        let oracle_m = Model::load(&oracle_gg).unwrap();
        let mut oracle = GpuModel::load_slots_kv(&oracle_m, StubBackend::new(), 1024, 4, 0, 2, true).unwrap();
        oracle.short = 0;
        oracle.set_active(&[true, true]);
        oracle.use_slot(1);
        oracle.step(10).unwrap();
        oracle.use_slot(0);
        oracle.owner = owner;
        oracle.conversation = conversation.map(str::to_string);
        let (want_logits, want_reused) = oracle.prefill_cached_with(&tokens, sys, keep, &mut |_| Ok(())).unwrap();
        assert_eq!(logits, want_logits);
        assert_eq!(reused, want_reused);
        assert_eq!(gm.slot_tokens(0), oracle.slot_tokens(0));
        assert_eq!(gm.slot_pos(0), oracle.slot_pos(0));
        assert_eq!(gm.slot_saved(0), oracle.slot_saved(0));
        assert_eq!(gm.slot_saved_scope(0), oracle.slot_saved_scope(0));
        assert_eq!(gm.slot_live_scope(0), oracle.slot_live_scope(0));
        assert_eq!(gm.current_slot(), oracle.current_slot());
        assert_eq!(gm.kv_caps(), oracle.kv_caps());
        assert_eq!(gm.kv_request[0].is_some(), oracle.kv_request[0].is_some());
        assert_eq!(oracle.slot_tokens(1), &[10], "the no-interleave run leaves the held slot untouched");
    }

    /// Issue #206: three image spans of 30 rows each (all under the per-span 64-row threshold, 90 rows in total)
    /// separated by short text runs. On the base revision `since` reset for each span and every text run fit in one
    /// chunk, so the held slot was never serviced; the prompt-scoped hook must yield across text/image and span
    /// boundaries, keep the prompt's state equal to a no-interleave run and not yield before the first or after the
    /// final forward.
    #[test]
    fn unified_image_prompt_yields_across_short_spans_without_changing_state() {
        use crate::gpu_model::Scope;
        let path = write_tiny_qwen3_gguf("interleave_image_spans");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load_slots_kv(&m, StubBackend::new(), 1024, 4, 0, 2, true).unwrap();
        assert!(gm.kv_unified());
        gm.short = 0;
        gm.set_active(&[true, true]);
        gm.use_slot(1);
        gm.step(10).unwrap();
        gm.use_slot(0);
        let (owner, conversation) = (5u64, None);
        let scope = Scope::new(owner, conversation);
        gm.owner = owner;
        gm.conversation = None;

        // 4 (text), then three [vision_start, image_pad x 30, vision_end] groups separated by text tokens.
        let base_ids: Vec<u32> = vec![4, 1, 3, 2, 4, 1, 3, 2, 4, 1, 3, 2, 4];
        let p = crate::vision::expand_images(&base_ids, 1, 2, 3, &[(6, 5), (6, 5), (6, 5)]).unwrap();
        assert_eq!(p.images.len(), 3);
        assert!(p.images.iter().all(|s| s.n_tokens() == 30 && s.n_tokens() < 64));
        assert!(p.images.iter().map(|s| s.n_tokens()).sum::<usize>() == 90);
        assert_eq!(p.ids.len(), 100);
        let embs = vec![vec![vec![0.1f32; 64]; 30]; 3];
        let hashes = [7u64, 8, 9];
        let keys = p.cache_keys(&hashes);
        let (sys, keep) = (1usize, 35usize);

        let mut yields = Vec::new();
        let mut guard_active = true;
        let (logits, reused) = gm.prefill_image_cached_with(&p, &embs, &hashes, sys, keep, &mut |g| {
            assert_eq!(g.current_slot(), 0, "the image prompt slot must be current at a yield");
            let pos = g.slot_pos(0);
            yields.push(pos);
            guard_active &= g.kv_request[0].is_some();
            g.use_slot(1);
            g.step(11 + (yields.len() as u32 - 1) % 4)?;
            Ok(())
        }).unwrap_or_else(|e| panic!("image prompt failed: {e:#}"));

        assert!(!yields.is_empty(), "short image/text spans must not bypass every yield");
        assert!(yields.len() >= 4, "expected yields across the text/image/phase boundaries, got {yields:?}");
        assert!(yields.windows(2).all(|w| w[0] < w[1]), "duplicate or out-of-order yields: {yields:?}");
        assert!(yields.iter().all(|&pos| pos > 0 && pos < p.ids.len()),
            "no yield before the first forward or after the final one: {yields:?}");
        assert!(guard_active, "the whole-prompt reservation must stay active across image yields");
        assert_eq!(gm.current_slot(), 0);
        assert_eq!(gm.slot_pos(0), p.ids.len());
        assert_eq!(gm.slot_tokens(0), &p.ids[..]);
        assert_eq!(reused, 0);
        assert_eq!(gm.slot_saved(0).0, &keys[..keep]);
        assert_eq!(gm.slot_saved_scope(0), &scope);
        assert_eq!(gm.slot_live_scope(0), &scope);
        assert!(gm.kv_request[0].is_none(), "the reservation must be cleared before decode");
        assert_eq!(gm.slot_pos(1), 1 + yields.len());
        assert_eq!(gm.slot_tokens(1).len(), 1 + yields.len());

        let oracle_path = write_tiny_qwen3_gguf("interleave_image_spans_oracle");
        let oracle_gg = Gguf::open(&oracle_path.0).unwrap();
        let oracle_m = Model::load(&oracle_gg).unwrap();
        let mut oracle = GpuModel::load_slots_kv(&oracle_m, StubBackend::new(), 1024, 4, 0, 2, true).unwrap();
        oracle.short = 0;
        oracle.set_active(&[true, true]);
        oracle.use_slot(1);
        oracle.step(10).unwrap();
        oracle.use_slot(0);
        oracle.owner = owner;
        oracle.conversation = None;
        let (want_logits, want_reused) = oracle.prefill_image_cached_with(&p, &embs, &hashes, sys, keep, &mut |_| Ok(())).unwrap();
        assert_eq!(logits, want_logits);
        assert_eq!(reused, want_reused);
        assert_eq!(gm.slot_tokens(0), oracle.slot_tokens(0));
        assert_eq!(gm.slot_pos(0), oracle.slot_pos(0));
        assert_eq!(gm.slot_saved(0), oracle.slot_saved(0));
        assert_eq!(gm.slot_saved_scope(0), oracle.slot_saved_scope(0));
        assert_eq!(gm.slot_live_scope(0), oracle.slot_live_scope(0));
        assert_eq!(gm.current_slot(), oracle.current_slot());
        assert_eq!(gm.kv_caps(), oracle.kv_caps());
        assert_eq!(oracle.slot_tokens(1), &[10], "the no-interleave run leaves the held slot untouched");
    }

    /// Issue #206: the first forward of a prompt is never preempted and an ordinary chunk-boundary yield is not
    /// repeated at the following phase boundary. With chunk 4, `sys = 3`, `keep = 8` and 14 tokens: the sys phase is
    /// one chunk (phase yield at 3), the keep phase spans chunks 3..7 and 7..8 (chunk yield at 7, phase yield at 8),
    /// the tail spans 8..12 and 12..14 (chunk yield at 12, none after the final chunk).
    #[test]
    fn prefill_cached_with_yields_once_per_completed_work_unit() {
        let path = write_tiny_qwen3_gguf("interleave_units");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load_slots_kv(&m, StubBackend::new(), 1024, 4, 0, 2, true).unwrap();
        gm.short = 0;
        let tokens: Vec<u32> = (1..=14).map(|i| i % 15 + 1).collect();
        let mut positions = Vec::new();
        gm.prefill_cached_with(&tokens, 3, 8, &mut |g| {
            positions.push(g.slot_pos(0));
            Ok(())
        }).unwrap();
        assert_eq!(positions, vec![3, 7, 8, 12]);
    }

    /// Issue #200: a RAM prefix shorter than the prompt must reuse the whole-prompt reservation instead of growing
    /// once for the parked prefix and again for the prompt. On the base revision unparking 999 tokens grows the
    /// slot to 1,024, then the keep/tail phases grow proactively to 4,096 and 6,144 (three target growths).
    #[test]
    fn unified_parked_prefix_under_whole_prompt_reservation_grows_once() {
        let path = write_tiny_qwen3_gguf("unified_parked_prefix_whole");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 16384, 64, 0, 2, true).unwrap();
        let per_row = per_row_bytes(&gm);
        gm.cache_ram = 8 << 20;
        gm.owner = 0;
        gm.conversation = None;
        gm.use_slot(0);
        let a: Vec<u32> = (0..1000).map(|i| (i % 100 + 1) as u32).collect();
        gm.prefill_cached(&a, 0, a.len() - 1).unwrap();
        let b = [a[0], a[1], 9, 9, 9];
        gm.prefill_cached(&b, 0, 4).unwrap();
        assert!(gm.parked.iter().any(|p| p.ids == a[..a.len() - 1]), "A's prefix must be parked in RAM");
        gm.kv_resize(0, 512, false).unwrap();
        let mut ext = a.clone();
        ext.extend((0..4000).map(|i| ((i + 37) % 100 + 1) as u32));
        assert_eq!(ext.len(), 5000);
        let allocs_before = control.alloc_count();
        let (logits, reused) = gm.prefill_cached_with(&ext, 0, 4000, &mut |_| Ok(()))
            .unwrap_or_else(|e| panic!("prompt with parked prefix failed: {e:#}"));
        assert!(reused >= 999, "the parked prefix should be reused, got {reused}");
        assert_eq!(gm.kv_caps()[0], 5120, "whole prompt target applied once despite the parked prefix");
        let allocs = growth_allocs(&control.allocations_since(allocs_before), per_row);
        assert_eq!(allocs.len(), 2, "one K/V growth pair for prefix + prompt: {allocs:?}");
        let want = per_row / 2 * 5120;
        assert!(allocs.iter().all(|&b| b == want), "growth buffers {allocs:?} != {want}");
        assert!(!logits.is_empty());
        assert_eq!(gm.slot_tokens(0), &ext[..]);
        assert_eq!(gm.slot_pos(0), 5000);
    }

    /// Issue #200: once the prompt reservation is cleared after completion, decode keeps its existing `kv_need`
    /// growth path and grows past the prompt capacity on 90% as before.
    #[test]
    fn unified_decode_after_prompt_clears_still_grows() {
        let path = write_tiny_qwen3_gguf("unified_decode_after_clear");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load_slots_kv(&m, StubBackend::new(), 32768, 64, 0, 3, true).unwrap();
        gm.kv_resize(0, 512, false).unwrap();
        gm.set_active(&[true, false, false]);
        gm.use_slot(0);
        let tokens: Vec<u32> = (0..400).map(|i| (i % 100 + 1) as u32).collect();
        let (_, reused) = gm.prefill_cached_with(&tokens, 0, 399, &mut |_| Ok(())).unwrap();
        assert_eq!(reused, 0);
        assert_eq!(gm.kv_caps()[0], 512, "a fitting short prompt must not grow");
        for _ in 0..80 {
            gm.use_slot(0);
            let logits = gm.step(1).unwrap_or_else(|e| panic!("decode after the prompt failed: {e:#}"));
            assert!(!logits.is_empty());
        }
        assert!(gm.kv_caps()[0] > 512, "decode must still grow past the prompt capacity (cap {})", gm.kv_caps()[0]);
        assert_eq!(gm.slot_pos(0), 480);
    }

    /// Issue #200: a shorter prefix restore (RAM/archive) reuses the whole-prompt reservation rather than growing
    /// only for the prefix, and a failed automatic restore that erases the target keeps the reservation and its
    /// capacity for the normal-prefill fallback. The guard is cleared before decode.
    #[test]
    fn unified_restore_and_failed_erase_reuse_whole_prompt_reservation() {
        let path = write_tiny_qwen3_gguf("unified_reservation_restore");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 32768, 64, 0, 3, true).unwrap();
        gm.kv_resize(0, 512, false).unwrap();
        let per_row = per_row_bytes(&gm);
        gm.set_active(&[true, true, true]);
        gm.use_slot(0);
        let allocs_before = control.alloc_count();
        let plan = gm.kv_admit_request(0, 5000).unwrap();
        assert_eq!(plan.target, 5120);
        assert!(plan.victims.is_empty());
        gm.kv_apply_request(0, false).unwrap();
        assert_eq!(gm.kv_caps()[0], 5120);
        let allocs = growth_allocs(&control.allocations_since(allocs_before), per_row);
        assert_eq!(allocs.len(), 2, "one target growth pair for admission: {allocs:?}");
        assert_eq!(allocs.iter().copied().collect::<std::collections::BTreeSet<_>>(),
            std::collections::BTreeSet::from([per_row / 2 * 5120]));
        // A restore for a shorter prefix must reuse the full-prompt target with no growth or allocation.
        let before = control.alloc_count();
        gm.prepare_segmented_restore(0, 1000, false).unwrap();
        assert_eq!(gm.kv_caps()[0], 5120);
        assert!(control.allocations_since(before).is_empty(),
            "a restore prefix under the reservation must not allocate: {:?}", control.allocations_since(before));
        // A failed automatic restore erases the target; the reservation and its capacity must survive the reset.
        gm.use_slot(0);
        gm.erase_slot(0).unwrap();
        assert_eq!(gm.kv_caps()[0], 5120, "erase/reset must preserve the reserved capacity");
        assert!(gm.kv_request[0].is_some(), "the reservation must survive an erased restore target");
        let tokens: Vec<u32> = (0..5000).map(|i| (i % 100 + 1) as u32).collect();
        let before = control.alloc_count();
        let (_, reused) = gm.prefill_cached_with(&tokens, 0, 4000, &mut |_| Ok(())).unwrap();
        assert_eq!(reused, 0);
        assert_eq!(gm.kv_caps()[0], 5120);
        let allocs = growth_allocs(&control.allocations_since(before), per_row);
        assert!(allocs.is_empty(), "fallback prefill must reuse the reservation, not grow: {allocs:?}");
        assert_eq!(gm.slot_tokens(0), &tokens[..]);
        assert!(gm.kv_request[0].is_none(), "the guard must be cleared on completion before decode");
    }

    /// Issue #200: a standalone (explicit) restore with no request reservation keeps its current exact-prefix
    /// planning: a 1,000-token prefix grows to 1,024 rows, not to a whole-prompt target.
    #[test]
    fn unified_standalone_restore_keeps_exact_prefix_plan() {
        let path = write_tiny_qwen3_gguf("unified_restore_exact_prefix");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 32768, 64, 0, 3, true).unwrap();
        gm.kv_resize(0, 512, false).unwrap();
        let per_row = per_row_bytes(&gm);
        gm.set_active(&[true, true, true]);
        gm.use_slot(0);
        let before = control.alloc_count();
        gm.prepare_segmented_restore(0, 1000, false).unwrap();
        assert_eq!(gm.kv_caps()[0], 1024, "an explicit restore grows only to the exact rounded prefix");
        let allocs = growth_allocs(&control.allocations_since(before), per_row);
        assert_eq!(allocs.len(), 2, "one exact-prefix growth pair: {allocs:?}");
        assert!(allocs.iter().all(|&b| b == per_row / 2 * 1024), "{allocs:?}");
    }

    /// Issue #200: the whole-prompt guard exists while the prompt prefills and is gone before decode.
    #[test]
    fn unified_request_guard_is_cleared_before_decode() {
        let path = write_tiny_qwen3_gguf("unified_guard_cleared");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load_slots_kv(&m, StubBackend::new(), 3072, 64, 0, 3, true).unwrap();
        gm.use_slot(0);
        let tokens: Vec<u32> = (0..950).map(|i| (i % 100 + 1) as u32).collect();
        let mut saw_guard = false;
        let r = gm.prefill_cached_with(&tokens, 0, 900, &mut |g| {
            saw_guard |= g.kv_request[0].is_some();
            Ok(())
        });
        r.unwrap();
        assert!(saw_guard, "the request reservation must stay active through the prefill phases");
        assert!(gm.kv_request[0].is_none(), "the reservation must be cleared before decode");
        assert_eq!(gm.kv_caps()[0], 1024);
    }

    /// Arm the test-only per-instance KV resize fault schedule (front stage consumed in order).
    fn arm_kv_faults(gm: &mut GpuModel<'_>, stages: &[&'static str]) {
        let mut q = gm.kv_faults.borrow_mut();
        q.clear();
        q.extend(stages.iter().copied());
    }
    fn kv_faults_left(gm: &GpuModel<'_>) -> usize { gm.kv_faults.borrow().len() }

    /// Exact installed slot-capacity K/V bytes across every slot (K + V buffered lengths).
    fn installed_kv_bytes(gm: &GpuModel<'_>) -> usize {
        (0..gm.slots()).map(|s| gm.kv_slot_installed_bytes(s)).sum()
    }

    /// Slot `s` publishes `cap` and every installed K/V buffer really holds `cap` rows, with the valid flag set.
    fn assert_coherent_slot(gm: &GpuModel<'_>, s: usize, cap: usize) {
        assert_eq!(gm.kv_caps()[s], cap, "slot {s} capacity");
        assert!(!gm.kv_invalid[s], "slot {s} must be valid");
        let rows = gm.kv_slot_rows(s);
        assert!(!rows.is_empty(), "slot {s} has no slot-capacity KV");
        for (mtp, k, v) in rows {
            assert_eq!((k, v), (cap, cap), "slot {s} rows (mtp {mtp})");
        }
    }

    /// The quota ledger has no active transaction, no stale reservation, and its live bytes equal the exactly
    /// installed K/V buffers (placeholders included for a still-invalid slot).
    fn assert_quota_clean(gm: &GpuModel<'_>, control: &StubControl) {
        let st = control.kv_stats();
        assert_eq!(st.inflight, 0, "no resize transaction may remain: {st:?}");
        assert_eq!(st.reserved, 0, "no stale whole-prompt reservation may remain: {st:?}");
        assert_eq!(st.live, installed_kv_bytes(gm), "ledger live must equal installed K/V bytes: {st:?}");
        assert!(st.live <= st.quota, "live bytes exceed the quota: {st:?}");
    }

    /// Issue #204: every unified growth stage failing before the old buffers are released keeps the old caches and
    /// leaves no transaction or S1 request claim behind. On the base revision a direct `kv_apply_request` failure
    /// leaves `kv_request[slot]` set with the stale plan; the fix clears it at the resize boundary.
    #[test]
    fn unified_kv_pre_release_failures_keep_caches_and_clear_request_claim() {
        for &stage in &["graph", "stage", "placeholder"] {
            let path = write_tiny_qwen3_gguf(&format!("kv204_pre_{stage}"));
            let gg = Gguf::open(&path.0).unwrap();
            let m = Model::load(&gg).unwrap();
            let (backend, control) = StubBackend::new_with_control();
            let mut gm = GpuModel::load_slots_kv(&m, backend, 4096, 4, 0, 2, true).unwrap();
            gm.use_slot(0);
            gm.kv_resize(1, 1, false).unwrap();
            let before = control.kv_stats();
            let caps_before = gm.kv_caps().to_vec();
            let plan = gm.kv_admit_request(0, 3000).unwrap();
            assert_eq!(plan.target, 3072);

            arm_kv_faults(&mut gm, &[stage]);
            let err = gm.kv_apply_request(0, false).unwrap_err();
            assert!(format!("{err:#}").contains(&format!("injected KV resize failure at {stage}")), "{err:#}");
            assert_eq!(kv_faults_left(&gm), 0, "the schedule must be consumed exactly once");
            assert_eq!(gm.kv_caps(), &caps_before[..], "{stage} must not change capacities");
            assert_coherent_slot(&gm, 0, 2048);
            assert_coherent_slot(&gm, 1, 1);
            assert!(gm.kv_request[0].is_none(), "{stage} must clear the S1 request reservation on error");
            assert_eq!(control.kv_stats(), before, "{stage} must leave the quota ledger unchanged");
            assert_quota_clean(&gm, &control);
        }
    }

    /// Issue #204: a post-release allocation/copy failure either restores the previous caches via the single
    /// rollback attempt (keeping the slot's metadata) or reports the original cause; every exit settles the quota
    /// transaction on actual installed bytes and clears the whole-prompt request claim.
    #[test]
    fn unified_kv_post_release_growth_failure_rolls_back_and_clears_claim() {
        for &stage in &["alloc", "copy"] {
            let path = write_tiny_qwen3_gguf(&format!("kv204_rollback_{stage}"));
            let gg = Gguf::open(&path.0).unwrap();
            let m = Model::load(&gg).unwrap();
            let (backend, control) = StubBackend::new_with_control();
            let mut gm = GpuModel::load_slots_kv(&m, backend, 4096, 4, 0, 2, true).unwrap();
            gm.use_slot(0);
            let prefix = [1u32, 2, 3, 4, 5];
            let (_, reused) = gm.prefill_cached(&prefix, 0, 4).unwrap();
            assert_eq!(reused, 0);
            let saved_ids = gm.saved_ids.clone();
            let history = gm.history.clone();
            gm.kv_resize(1, 1, false).unwrap();
            let before = control.kv_stats();

            let plan = gm.kv_admit_request(0, 3000).unwrap();
            assert_eq!(plan.target, 3072);
            arm_kv_faults(&mut gm, &[stage]);
            let err = gm.kv_apply_request(0, false).unwrap_err();
            let msg = format!("{err:#}");
            assert!(msg.contains("kept the previous 2048-token caches"), "{stage}: {msg}");
            assert_eq!(kv_faults_left(&gm), 0);
            assert_eq!(gm.kv_caps(), &[2048, 1], "{stage}: rollback restores the old capacity");
            assert_coherent_slot(&gm, 0, 2048);
            assert_coherent_slot(&gm, 1, 1);
            assert_eq!(gm.saved_ids, saved_ids, "{stage}: rollback keeps the saved prefix");
            assert_eq!(gm.history, history, "{stage}: rollback keeps the live history");
            assert!(gm.kv_request[0].is_none(), "{stage}: failed apply must clear the request reservation");
            assert_eq!(control.kv_stats(), before, "{stage}: rollback restores exact ledger bytes");
            assert_quota_clean(&gm, &control);
        }
    }

    /// Issue #204 acceptance: one call combines a low-memory post-release growth failure, an injected rollback
    /// failure, and low-memory baseline rebuild failures. The one bounded recovery pass reclaims the coherent idle
    /// slot (parking its prefix first) and the single final baseline rebuild succeeds; the active slot is untouched.
    /// On the base revision no reclaim is attempted, the target stays poisoned, and the idle slot is not parked.
    #[test]
    fn unified_kv_recovery_reclaims_one_idle_slot_after_growth_rollback_and_low_memory_rebuild_failures() {
        let path = write_tiny_qwen3_gguf("kv204_lowmem_recover");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 6144, 4, 0, 3, true).unwrap();
        assert_eq!(gm.kv_caps(), &[2048, 2048, 2048]);
        let per_row = per_row_bytes(&gm);
        gm.cache_ram = 8 << 20;
        gm.owner = 0;
        gm.conversation = None;

        let h1 = [1u32, 2, 3, 4, 5];
        let h2 = [6u32, 7, 8, 9, 10];
        gm.use_slot(1);
        gm.prefill_cached(&h1, 0, 4).unwrap();
        gm.use_slot(2);
        gm.prefill_cached(&h2, 0, 4).unwrap();
        gm.kv_resize(0, 1, false).unwrap();
        gm.set_active(&[true, true, false]);
        let caps_before = gm.kv_caps().to_vec();
        assert_eq!(caps_before, vec![1, 2048, 2048]);

        // Room for the two 1-byte placeholders only: the 1,024-row growth, 1-row rollback and 2,048-row base
        // rebuild all fail at the physical ceiling; reclaiming idle slot 2 (2,048 -> 1 row) makes the base fit.
        control.set_ceiling(control.live_bytes() + 2);
        let plan = gm.kv_admit_request(0, 500).unwrap();
        assert_eq!(plan.target, 1024, "exact target for the 500-token prompt");
        assert!(plan.victims.is_empty(), "the token budget fits without a planned victim");
        assert!(control.kv_stats().reserved > 0, "admission claims its net growth");
        arm_kv_faults(&mut gm, &["rollback"]);
        let allocs_before = control.alloc_count();

        let err = gm.kv_apply_request(0, false).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("reset to its base capacity"), "{msg}");
        assert_eq!(kv_faults_left(&gm), 0);
        assert_eq!(gm.kv_caps(), &[2048, 2048, 1], "target rebuilt at base; active slot kept; idle slot reclaimed");
        assert_coherent_slot(&gm, 0, 2048);
        assert_coherent_slot(&gm, 1, 2048);
        assert_coherent_slot(&gm, 2, 1);
        assert!(gm.kv_invalid.iter().all(|&v| !v));
        assert_eq!(gm.slot_tokens(1), &h1[..], "the active slot keeps its live context");
        assert!(gm.slot_tokens(2).is_empty(), "the reclaimed idle slot drops its live history after parking");
        assert!(gm.parked.iter().any(|p| p.ids == h2[..4] && p.scope.owner == 0),
            "the idle slot's reusable prefix must be parked in the RAM pool before shrinking");
        assert!(gm.kv_request[0].is_none(), "the failed request claim must be cleared");
        let st = control.kv_stats();
        assert_eq!(st.inflight, 0);
        assert_eq!(st.reserved, 0);
        assert_eq!(st.live, (2048 + 2048 + 1) * per_row);
        assert_eq!(st.live, installed_kv_bytes(&gm));
        assert_eq!(st.quota, 6144 * per_row);

        // Boundedness: the growth attempt logged its one failed replacement buffer, the first baseline rebuild its
        // one failed buffer, and the single final baseline rebuild its two buffers; no repeated base retries.
        let allocs = growth_allocs(&control.allocations_since(allocs_before), per_row);
        let base_buf = per_row / 2 * 2048;
        assert_eq!(allocs, vec![per_row / 2 * 1024, base_buf, base_buf, base_buf],
            "unexpected allocation sequence: {allocs:?}");

        // A healthy active slot still serves a short request immediately after the failure.
        gm.set_active(&[false, true, false]);
        gm.use_slot(1);
        let mut h1b = h1.to_vec();
        h1b.push(11);
        let (logits, _) = gm.prefill_cached(&h1b, 0, h1.len())
            .unwrap_or_else(|e| panic!("healthy active slot request failed: {e:#}"));
        assert!(logits.iter().all(|x| x.is_finite()));
        assert_eq!(gm.slot_tokens(1), &h1b[..], "healthy slot context is retained and extended");
        assert_eq!(gm.slot_pos(1), h1b.len());
        assert_quota_clean(&gm, &control);
    }

    /// Issue #235 / #245: a late injected allocation failure after the old buffers were released reaches baseline
    /// recovery. The stub records the allocation-log index at each pool trim: the staged growth trims after releasing
    /// the old target rows before its fresh allocation, then baseline recovery trims once before the first base
    /// rebuild attempt and once after the single emergency-reclaim pass before the one retry. The bounded recovery
    /// restores coherent base slots with exact quota accounting and no unbounded retries.
    #[test]
    fn unified_kv_recovery_trims_pool_before_first_rebuild_and_before_retry() {
        let path = write_tiny_qwen3_gguf("kv235_trim_order");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 6144, 4, 0, 3, true).unwrap();
        assert_eq!(gm.kv_caps(), &[2048, 2048, 2048]);
        let per_row = per_row_bytes(&gm);
        gm.cache_ram = 8 << 20;
        gm.owner = 0;
        gm.conversation = None;
        let h1 = [1u32, 2, 3, 4, 5];
        let h2 = [6u32, 7, 8, 9, 10];
        gm.use_slot(1);
        gm.prefill_cached(&h1, 0, 4).unwrap();
        gm.use_slot(2);
        gm.prefill_cached(&h2, 0, 4).unwrap();
        gm.kv_resize(0, 1, false).unwrap();
        gm.set_active(&[true, true, false]);
        assert_eq!(gm.kv_caps(), &[1, 2048, 2048]);

        // Room for the two 1-byte placeholders only: the 1,024-row growth, 1-row rollback and 2,048-row base
        // rebuild all fail at the physical ceiling; reclaiming idle slot 2 (2,048 -> 1 row) makes the base fit.
        control.set_pool_cached(512 * per_row);
        control.set_ceiling(control.live_bytes() + 2);
        let plan = gm.kv_admit_request(0, 500).unwrap();
        assert_eq!(plan.target, 1024, "exact target for the 500-token prompt");
        assert!(plan.victims.is_empty(), "the token budget fits without a planned victim");
        assert!(control.kv_stats().reserved > 0, "admission claims its net growth");
        arm_kv_faults(&mut gm, &["rollback"]);
        let allocs_before = control.alloc_count();
        let live_before = control.live_bytes();

        let err = gm.kv_apply_request(0, false).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("reset to its base capacity"), "{msg}");
        assert_eq!(kv_faults_left(&gm), 0);
        assert_eq!(gm.kv_caps(), &[2048, 2048, 1], "target rebuilt at base; active slot kept; idle slot reclaimed");
        assert_coherent_slot(&gm, 0, 2048);
        assert_coherent_slot(&gm, 1, 2048);
        assert_coherent_slot(&gm, 2, 1);
        assert!(gm.kv_invalid.iter().all(|&v| !v));
        assert_eq!(gm.slot_tokens(1), &h1[..], "the active slot keeps its live context");
        assert!(gm.slot_tokens(2).is_empty(), "the reclaimed idle slot drops its live history after parking");
        assert!(gm.parked.iter().any(|p| p.ids == h2[..4] && p.scope.owner == 0),
            "the idle slot's reusable prefix must be parked in the RAM pool before shrinking");
        assert!(gm.kv_request[0].is_none(), "the failed request claim must be cleared");
        assert_quota_clean(&gm, &control);

        // Ordering evidence from the allocation log: the first baseline attempt fails once, and the final retry
        // allocates the two base buffers; the reclaim pass allocates only placeholders/small one-row buffers.
        let log = control.allocations_since(allocs_before);
        let base_buf = per_row / 2 * 2048;
        let base_positions: Vec<usize> = log.iter().enumerate()
            .filter_map(|(i, &b)| (b == base_buf).then_some(i)).collect();
        assert_eq!(base_positions.len(), 3, "one failed baseline attempt then the retried pair: {log:?}");
        let trims: Vec<usize> = control.trim_marks().into_iter()
            .map(|abs| abs.saturating_sub(allocs_before)).collect();
        assert_eq!(trims.len(), 3, "the staged-growth trim plus two recovery trims: {trims:?}");
        let failed_growth = log.iter().position(|&b| b == per_row / 2 * 1024)
            .expect("the failed 1,024-row growth allocation must be logged");
        assert_eq!(trims[0], failed_growth, "the staged-growth trim must precede its fresh replacement allocation");
        assert_eq!(trims[1], base_positions[0], "the second trim must precede the first baseline rebuild allocation");
        assert_eq!(trims[2], base_positions[1], "the third trim must follow the reclaim pass and precede the retry");
        assert_eq!(control.pool_cached_bytes(), 0, "trim returns cached pool bytes to the driver");
        assert_eq!(control.live_bytes(), live_before, "the rebuilt base slot replaces slot 0's one old row exactly");
        let st = control.kv_stats();
        assert_eq!(st.inflight, 0);
        assert_eq!(st.reserved, 0);
        assert_eq!(st.live, (2048 + 2048 + 1) * per_row);
        assert_eq!(st.live, installed_kv_bytes(&gm));
        assert_eq!(st.quota, 6144 * per_row);
    }

    /// Issue #235 / #245: a trim error on the recovery path is surfaced, not ignored: the error precedes any baseline
    /// rebuild allocation, the slot stays explicitly invalid with its placeholders exactly accounted, and the next
    /// recovery after the trim failure succeeds with a coherent base slot. The healthy staged growth now trims once
    /// before its fresh allocation; failed shrinks without recovery do not trim.
    #[test]
    fn unified_kv_recovery_surfaces_pool_trim_failure_and_keeps_slot_invalid() {
        let path = write_tiny_qwen3_gguf("kv235_trim_failure");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 4096, 4, 0, 2, true).unwrap();
        let per_row = per_row_bytes(&gm);
        gm.kv_resize(1, 1, false).unwrap();
        gm.kv_resize(0, 3072, true).unwrap();
        assert_eq!(control.trim_count(), 1, "the healthy staged growth must trim once before its fresh allocation");

        // Shrink failure after release poisons slot 0 with two 1-byte placeholders.
        control.arm_fail_min(1024);
        gm.use_slot(0);
        let err = gm.erase_slot(0).unwrap_err();
        assert!(format!("{err:#}").contains("invalid until reset"), "{err:#}");
        assert_eq!(gm.kv_caps(), &[1, 1]);
        assert!(gm.kv_invalid[0] && !gm.kv_invalid[1]);
        assert_eq!(gm.kv_slot_installed_bytes(0), 2);
        let poisoned_live = control.kv_stats().live;
        assert_eq!(poisoned_live, installed_kv_bytes(&gm));
        assert_eq!(poisoned_live, per_row + 2);
        control.disarm();
        assert_eq!(control.trim_count(), 1, "a failed shrink without recovery must not trim");

        // Inject a trim failure on the invalid slot's recovery.
        control.arm_trim_failure(1);
        let allocs_before = control.alloc_count();
        let err = gm.erase_slot(0).expect_err("a pool trim failure must fail recovery");
        let msg = format!("{err:#}");
        assert!(msg.contains("pool trim") && msg.contains("injected pool trim failure"), "{msg}");
        assert_eq!(control.allocations_since(allocs_before), Vec::<usize>::new(),
            "the trim failure must return before any baseline rebuild allocation");
        assert_eq!(control.trim_count(), 2);
        assert!(gm.kv_invalid[0], "the slot must stay explicitly invalid when its recovery failed");
        assert_eq!(gm.kv_caps(), &[1, 1]);
        assert_eq!(gm.kv_slot_installed_bytes(0), 2, "the placeholders must stay installed until a rebuild succeeds");
        assert!(gm.kv_request.iter().all(Option::is_none));
        let st = control.kv_stats();
        assert_eq!(st.inflight, 0);
        assert_eq!(st.reserved, 0);
        assert_eq!(st.live, installed_kv_bytes(&gm));
        assert_eq!(st.live, poisoned_live);

        // The next recovery after the injected trim failure succeeds and restores a coherent base slot.
        gm.erase_slot(0).unwrap_or_else(|e| panic!("recovery after the trim failure failed: {e:#}"));
        assert_eq!(gm.kv_caps(), &[2048, 1]);
        assert_coherent_slot(&gm, 0, 2048);
        assert_coherent_slot(&gm, 1, 1);
        assert!(gm.kv_invalid.iter().all(|&v| !v));
        assert_eq!(control.trim_count(), 3, "the healthy growth trim, the failing trim and the successful recovery trim only");
        assert_quota_clean(&gm, &control);
    }

    /// Issue #204: with no eligible idle slot (the other slot is active) and no headroom, recovery returns one
    /// bounded error, leaves only the target invalid with its placeholders exactly accounted, preserves the active
    /// slot's context (whose short request succeeds), and a later admission rebuilds once memory is available,
    /// parking and reclaiming the now-idle slot before planning.
    #[test]
    fn unified_kv_unrecoverable_failure_poisons_only_target_and_later_admission_recovers() {
        let path = write_tiny_qwen3_gguf("kv204_poison_later");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 4096, 4, 0, 2, true).unwrap();
        let per_row = per_row_bytes(&gm);
        gm.cache_ram = 8 << 20;
        gm.owner = 0;
        gm.conversation = None;
        gm.use_slot(1);
        let h1 = [1u32, 2, 3, 4, 5];
        gm.prefill_cached(&h1, 0, 4).unwrap();
        gm.kv_resize(0, 1, false).unwrap();
        gm.set_active(&[true, true]);
        control.set_ceiling(control.live_bytes() + per_row);
        let plan = gm.kv_admit_request(0, 500).unwrap();
        assert_eq!(plan.target, 1024);
        arm_kv_faults(&mut gm, &["rollback"]);
        let allocs_before = control.alloc_count();

        let err = gm.kv_apply_request(0, false).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("invalid until reset"), "{msg}");
        assert_eq!(kv_faults_left(&gm), 0);
        assert_eq!(gm.kv_caps(), &[1, 2048], "only the target is invalid; the active slot is untouched");
        assert!(gm.kv_invalid[0] && !gm.kv_invalid[1]);
        let codes = installed_kv_bytes(&gm);
        assert_eq!(control.kv_stats().live, codes);
        assert_eq!(control.kv_stats().inflight, 0);
        assert_eq!(control.kv_stats().reserved, 0);
        assert!(gm.kv_request[0].is_none());
        assert_eq!(gm.kv_slot_installed_bytes(0), 2, "one layer has two 1-byte placeholders (K and V)");
        assert_eq!(gm.slot_tokens(1), &h1[..], "active slot context preserved");
        // Bounded retries: one failed growth buffer + one failed buffer in each of the two baseline attempts.
        let base_buf = per_row / 2 * 2048;
        let allocs = growth_allocs(&control.allocations_since(allocs_before), per_row);
        assert_eq!(allocs.len(), 3, "unexpected allocation attempts: {allocs:?}");
        assert_eq!(allocs.iter().filter(|&&b| b == base_buf).count(), 2,
            "at most two baseline rebuild attempts: {allocs:?}");

        // The healthy active slot's short request succeeds after the failure and keeps its context.
        gm.use_slot(1);
        let mut h1b = h1.to_vec();
        h1b.push(11);
        let (logits, _) = gm.prefill_cached(&h1b, 0, h1.len())
            .unwrap_or_else(|e| panic!("healthy slot short request failed: {e:#}"));
        assert!(logits.iter().all(|x| x.is_finite()));
        assert_eq!(gm.slot_tokens(1), &h1b[..]);
        assert_eq!(gm.kv_caps(), &[1, 2048], "healthy request must not grow or reset the failed slot");
        assert!(gm.kv_invalid[0]);
        assert_eq!(gm.kv_slot_installed_bytes(0), 2);

        // Later admission on the invalid target with the other slot now idle: low ceiling fails the first base
        // rebuild, the bounded reclaim pass parks/shrinks the idle slot, and the final rebuild succeeds before the
        // request is planned.
        gm.set_active(&[false, false]);
        let live_now = control.live_bytes();
        control.set_ceiling(live_now + 100 * per_row);
        let plan = gm.kv_admit_request(0, 5)
            .unwrap_or_else(|e| panic!("later admission must recover the invalid slot: {e:#}"));
        assert_eq!(plan.target, 2048);
        assert_eq!(gm.kv_caps(), &[2048, 1], "target rebuilt at base, idle slot reclaimed");
        assert!(!gm.kv_invalid[0], "the coherent rebuild clears the invalid flag");
        assert_coherent_slot(&gm, 0, 2048);
        assert_coherent_slot(&gm, 1, 1);
        assert!(gm.slot_tokens(1).is_empty(), "the reclaimed idle slot drops its live history after parking");
        assert!(gm.parked.iter().any(|p| p.ids == h1[..4]),
            "the idle slot's reusable state must be parked before shrinking");
        assert!(gm.kv_request[0].is_some(), "admission retains its plan");
        let st = control.kv_stats();
        assert_eq!(st.inflight, 0);
        assert_eq!(st.live, (2048 + 1) * per_row);
        assert_eq!(st.live, installed_kv_bytes(&gm));
        gm.kv_clear_request(0);
        assert_eq!(control.kv_stats().reserved, 0);
    }

    /// Issue #204: a post-release shrink failure poisons the slot with placeholders accounted, drops the stale
    /// request reservation (S1), and releases no quota lease; reset/rebuild recovers it later.
    #[test]
    fn unified_kv_shrink_failure_accounts_placeholders_and_clears_request() {
        let path = write_tiny_qwen3_gguf("kv204_shrink_fail_request");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 4096, 4, 0, 2, true).unwrap();
        let per_row = per_row_bytes(&gm);
        gm.use_slot(0);
        gm.kv_resize(1, 1, false).unwrap();
        gm.kv_admit_request(0, 3000).unwrap();
        gm.kv_apply_request(0, false).unwrap();
        assert_eq!(gm.kv_caps(), &[3072, 1]);
        // A fitting reservation keeps only the base floor; resetting the slot tries to shrink 3,072 -> 2,048.
        let plan = gm.kv_admit_request(0, 500).unwrap();
        assert_eq!(plan.target, 3072);
        assert!(gm.kv_request[0].is_some());
        control.arm_fail_min(1024);
        let err = gm.erase_slot(0).unwrap_err();
        assert!(format!("{err:#}").contains("invalid until reset"), "{err:#}");
        assert_eq!(gm.kv_caps(), &[1, 1]);
        assert!(gm.kv_invalid[0] && !gm.kv_invalid[1]);
        assert!(gm.kv_request[0].is_none(), "failed shrink must clear the S1 reservation");
        let st = control.kv_stats();
        assert_eq!(st.inflight, 0);
        assert_eq!(st.reserved, 0);
        assert_eq!(gm.kv_slot_installed_bytes(0), 2, "shrink placeholders accounted exactly");
        assert_eq!(st.live, installed_kv_bytes(&gm));
        assert_eq!(st.live, per_row + 2);
        control.disarm();
        gm.erase_slot(0).unwrap();
        assert_eq!(gm.kv_caps(), &[2048, 1]);
        assert!(!gm.kv_invalid[0]);
        assert_coherent_slot(&gm, 0, 2048);
        assert_quota_clean(&gm, &control);
    }

    /// Issue #204: in a batched prefill, a resize failure on one job is returned only to that job; a healthy active
    /// slot keeps its context and its co-batched continuation succeeds, and another co-batched short job runs.
    #[test]
    fn prefill_slots_isolates_resize_failure_from_healthy_co_batched_jobs() {
        let path = write_tiny_qwen3_gguf("kv204_batch_resize_isolated");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        // 5 slots, ctx 4096 -> base 819 each; chunk 4 enables batched prefill (`ns > STEP_ROWS`).
        let mut gm = GpuModel::load_slots_kv(&m, backend, 4096, 4, 0, 5, true).unwrap();
        assert!(gm.batch_cap() >= 3, "fixture needs batched prefill");
        gm.cache_ram = 8 << 20;
        gm.kv_resize(2, 512, false).unwrap();
        gm.kv_resize(3, 1, false).unwrap();
        gm.kv_resize(4, 1, false).unwrap();
        let base = gm.kv0;
        assert_eq!(gm.kv_caps(), &[base, base, 512, 1, 1]);
        gm.use_slot(0);
        let h = [1u32, 2, 3, 4, 5];
        gm.prefill_cached(&h, 0, 4).unwrap();
        gm.kv_clear_request(0);
        gm.set_active(&[true, false, false, false, false]);

        let long: Vec<u32> = (0..1200).map(|i| ((i % 100) + 1) as u32).collect();
        let short = [6u32, 7, 8, 9, 10];
        let mut cont = h.to_vec();
        cont.push(11);
        arm_kv_faults(&mut gm, &["alloc"]);
        let jobs = [
            (1usize, 0u64, None, &long[..], 0usize, long.len() - 1),
            (2usize, 0u64, None, &short[..], 0usize, 4usize),
            (0usize, 0u64, None, &cont[..], 0usize, h.len()),
        ];
        let results = gm.prefill_slots(&jobs, &mut |_| Ok(()))
            .unwrap_or_else(|e| panic!("batch should contain per-job results: {e:#}"));
        assert_eq!(results.len(), 3);
        let failed = results[0].as_ref().err().unwrap_or_else(|| panic!("long job must fail"));
        assert!(format!("{failed:#}").contains("kept the previous 819-token caches"), "{failed:#}");
        assert_eq!(kv_faults_left(&gm), 0, "the resize fault must have fired");
        let (ok_short, reused_short) = results[1].as_ref().unwrap_or_else(|e| panic!("short job failed: {e:#}"));
        assert!(ok_short.iter().all(|x| x.is_finite()));
        assert_eq!(*reused_short, 0);
        let (ok_cont, reused_cont) = results[2].as_ref().unwrap_or_else(|e| panic!("continuation failed: {e:#}"));
        assert!(ok_cont.iter().all(|x| x.is_finite()));
        assert!(*reused_cont >= h.len(), "the healthy active slot must reuse its context (reused {reused_cont})");

        assert_eq!(gm.slot_tokens(0), &cont[..], "healthy active slot context is retained in the batch");
        assert_eq!(gm.slot_pos(0), cont.len());
        assert_eq!(gm.slot_tokens(2), &short[..], "the co-batched short job ran and kept its history");
        assert_eq!(gm.slot_pos(2), short.len());
        assert!(gm.slot_tokens(1).is_empty(), "failed job holds no partial history");
        assert_eq!(gm.kv_caps(), &[base, base, 512, 1, 1], "failed resize rolled back; healthy slots untouched");
        assert_coherent_slot(&gm, 0, base);
        assert_coherent_slot(&gm, 1, base);
        assert_coherent_slot(&gm, 2, 512);
        assert!(gm.kv_invalid.iter().all(|&v| !v));
        assert_quota_clean(&gm, &control);
    }

    /// Issue #204: an admission failure (physical headroom exhausted before any mutation) in one batch job is
    /// confined to that job; a feasible co-batched short job runs and the healthy slot keeps its context.
    #[test]
    fn prefill_slots_isolates_admission_failure_from_co_batched_job() {
        let path = write_tiny_qwen3_gguf("kv204_batch_admit_isolated");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load_slots_kv(&m, backend, 4096, 4, 0, 5, true).unwrap();
        gm.kv_resize(2, 512, false).unwrap();
        gm.kv_resize(3, 1, false).unwrap();
        gm.kv_resize(4, 1, false).unwrap();
        let base = gm.kv0;
        let per_row = per_row_bytes(&gm);
        gm.use_slot(0);
        let h = [1u32, 2, 3, 4, 5];
        gm.prefill_cached(&h, 0, 4).unwrap();
        gm.kv_clear_request(0);
        gm.use_slot(4);
        gm.set_active(&[true, true, true, true, false]);
        // No physical headroom and the target itself is active; no idle slot may be a victim.
        control.set_mem_free(10 * per_row);
        let long: Vec<u32> = (0..1200).map(|i| ((i % 100) + 1) as u32).collect();
        let short = [6u32, 7, 8, 9, 10];
        let jobs = [
            (1usize, 0u64, None, &long[..], 0usize, long.len() - 1),
            (2usize, 0u64, None, &short[..], 0usize, 4usize),
        ];
        let allocs_before = control.alloc_count();
        let results = gm.prefill_slots(&jobs, &mut |_| Ok(()))
            .unwrap_or_else(|e| panic!("batch should return per-job results: {e:#}"));
        assert_eq!(results.len(), 2);
        let err = results[0].as_ref().err().unwrap_or_else(|| panic!("long job must fail admission"));
        assert!(format!("{err:#}").contains("headroom"), "{err:#}");
        let (logits, reused) = results[1].as_ref().unwrap_or_else(|e| panic!("short job failed: {e:#}"));
        assert!(logits.iter().all(|x| x.is_finite()));
        assert_eq!(*reused, 0);
        assert_eq!(gm.kv_caps(), &[base, base, 512, 1, 1], "failed admission mutates no capacity");
        assert_eq!(gm.slot_tokens(0), &h[..], "healthy slot keeps its context");
        assert_eq!(gm.slot_tokens(2), &short[..], "short co-batched job runs");
        assert!(control.allocations_since(allocs_before).is_empty(), "rejected admission must not allocate");
        assert!(gm.kv_request.iter().all(Option::is_none));
        assert_quota_clean(&gm, &control);
    }

    #[test]
    fn interrupted_prefill_reuses_completed_checkpoint() {
        let path = write_tiny_mtp_gguf("interrupted_prefix", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load(&m, StubBackend::new(), 4200, 512, 0, 0).unwrap();
        gm.short = 1;
        gm.cache_ram = 8 << 20;
        let tokens = vec![1; 4100];
        let result = gm.prefill_cached_with(&tokens, 0, 4099, &mut |g| {
            anyhow::ensure!(g.pos < 4096, "interrupt");
            Ok(())
        });
        assert_eq!(result.unwrap_err().to_string(), "interrupt");
        assert_eq!(gm.prefill_cached(&tokens, 0, 4099).unwrap().1, 4096);
    }

    #[test]
    fn live_prefix_survives_diverging_tails() {
        let path = write_tiny_mtp_gguf("live_prefix", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
        gm.short = 1;
        gm.cache_ram = 8 << 20;
        gm.prefill(&[1, 2, 3]).unwrap();
        gm.checkpoint(&[1, 2, 3]).unwrap();
        for tail in [4, 5, 6] {
            assert_eq!(gm.prefill_cached(&[1, 2, 3, tail, 7], 0, 4).unwrap().1, 3);
        }
        gm.owner += 1;
        assert_eq!(gm.prefill_cached(&[1, 2, 3, 5, 7], 0, 4).unwrap().1, 0);
        assert!(gm.checkpoints.iter().all(|c| c.sys));
    }

    /// A prompt that keeps only an earlier part of a conversation goes to the slot holding that conversation's
    /// context checkpoints (`--ctx-checkpoints` on); with them off a slot counts its saved state only, and the
    /// choice is exactly what it was.
    #[test]
    fn slot_match_counts_checkpoints_only_when_on() {
        let path = write_tiny_qwen3_gguf("slot_match");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load_slots(&m, StubBackend::new(), 64, 4, 0, 5).unwrap();
        let ids: Vec<u32> = (100..164).collect();
        gm.ck_max = 0;
        // Slot 1: a checkpoint after 40 of these tokens. Slot 2: a saved state after 60 that `ids` extend.
        gm.use_slot(1);
        gm.checkpoints.push(super::super::Checkpoint { ids: ids[..40].to_vec(), scope: super::super::Scope::new(7, None), sys: false, parts: vec![] });
        gm.use_slot(2);
        (gm.saved_ids, gm.saved_owner) = (ids[..60].to_vec(), 7);
        gm.use_slot(0);
        assert_eq!((gm.slot_match(1, &ids, 50, 7, false), gm.slot_match(0, &ids, 50, 7, false)), (0, 0), "off: a checkpoint must not count");
        assert_eq!(gm.slot_match(2, &ids, 60, 7, false), 60, "off: the saved state counts, as before");
        assert_eq!(gm.slot_match(2, &ids, 50, 7, false), 0, "off: a saved state the prompt does not extend counts for nothing");
        gm.ck_max = 8;
        assert_eq!(gm.slot_match(1, &ids, 50, 7, false), 40, "on: the checkpoint the prompt continues");
        assert_eq!(gm.slot_match(1, &ids, 50, 8, false), 0, "another owner's checkpoint counts for nothing");
        assert_eq!(gm.slot_match(1, &ids, 30, 7, false), 0, "a checkpoint past keep counts for nothing");
        assert_eq!(gm.slot_match(2, &ids, 60, 7, false), 60, "the saved state still counts");
        // The current slot's checkpoints count too.
        gm.use_slot(1);
        assert_eq!(gm.slot_match(1, &ids, 50, 7, false), 40);
    }

    /// A checkpoint as the tests below build them: `n` of `ids`, `data` bytes of state in one part.
    fn fake_checkpoint(ids: &[u32], n: usize, data: usize) -> super::super::Checkpoint {
        super::super::Checkpoint {
            ids: ids[..n].to_vec(), scope: super::super::Scope::new(0, None), sys: false,
            parts: vec![super::super::CheckpointPart { data: vec![vec![0u8; data]], pos: n, ple_prev: [-1, -1] }],
        }
    }

    /// The parked conversations and the context checkpoints share `--cache-ram`: a parked state that needs room
    /// drops the oldest checkpoint first (of any slot), a checkpoint never drops a parked state, a slot holds at
    /// most `--ctx-checkpoints`, and off (0) takes none.
    #[test]
    fn checkpoints_and_parked_states_share_cache_ram() {
        let path = write_tiny_qwen3_gguf("shares");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load_slots(&m, StubBackend::new(), 64, 4, 0, 1).unwrap();
        let ids: Vec<u32> = (100..164).collect();
        // One checkpoint of this model is its (empty) state plus 4 B per token of its list: 256 B at 64 tokens.
        assert_eq!(gm.ck_bytes_at(64), 256);
        assert_eq!((gm.ck_max, gm.ck_step), (8, 4096), "on by default: 8 per slot, 4096 tokens apart");
        // Distinct id ranges: a parked state that continues another one replaces it (`insert_parked`).
        let parked = |base: u32, n: usize, bytes: usize| super::super::Parked::new(
            (base..base + n as u32).collect(), super::super::Scope::new(0, None),
            vec![super::super::PartCopy { ple_prev: [-1, -1], rows: n, slot: vec![vec![0u8; bytes]], kv: vec![] }],
            false,
        );
        // 4096 B for everything: two checkpoints (1040 and 1120 B) and a parked state of 1400 B fit (3660);
        // a second parked state needs room and drops the oldest checkpoint, not a parked state.
        gm.cache_ram = 4096;
        gm.checkpoints = vec![fake_checkpoint(&ids, 10, 1000), fake_checkpoint(&ids, 30, 1000)];
        gm.insert_parked(parked(1000, 10, 1400));
        assert_eq!(gm.checkpoints.iter().filter(|c| !c.sys).count(), 2);
        gm.insert_parked(parked(2000, 20, 1400));
        let at: Vec<usize> = gm.checkpoints.iter().filter(|c| !c.sys).map(super::super::Checkpoint::n).collect();
        assert_eq!(at, [30], "the oldest checkpoint went for the parked state");
        assert_eq!(gm.parked.len(), 2, "both parked states stay");
        // A new checkpoint of 40 B fits in what is left (3920 + 40); a parked state is never dropped for one.
        gm.checkpoint(&ids[..10]).unwrap();
        let at: Vec<usize> = gm.checkpoints.iter().filter(|c| !c.sys).map(super::super::Checkpoint::n).collect();
        assert_eq!(at, [10, 30]);
        assert_eq!(gm.parked.len(), 2);
        // A slot holds at most `ck_max`: the oldest goes for a new one.
        gm.ck_max = 2;
        gm.cache_ram = 1 << 20;
        gm.checkpoint(&ids[..50]).unwrap();
        let at: Vec<usize> = gm.checkpoints.iter().filter(|c| !c.sys).map(super::super::Checkpoint::n).collect();
        assert_eq!(at, [30, 50], "the oldest of three went for the third");
        // Parked states filling the budget: a checkpoint that does not fit is not taken, the parked states stay.
        gm.parked.clear();
        gm.cache_ram = 1 << 20;
        gm.insert_parked(parked(1000, 10, 2045));
        gm.insert_parked(parked(2000, 20, 2045));
        gm.checkpoints.clear();
        gm.cache_ram = 4096;
        gm.checkpoint(&ids[..10]).unwrap();
        assert!(gm.checkpoints.iter().all(|c| c.sys), "40 B over a full budget: not taken");
        assert_eq!(gm.parked.len(), 2);
        // Off: nothing taken, the budget is the parked states' alone.
        gm.set_ctx_checkpoints(0, 4096);
        assert_eq!(gm.ck_max, 0);
        gm.insert_parked(parked(3000, 30, 2045));
        assert_eq!(gm.parked.len(), 2, "the parked states evict each other within cache_ram alone");
    }

    /// Taking a checkpoint back parks the state the slot holds first, and in the shared budget that may drop the
    /// oldest checkpoints to fit `cache_ram` (`insert_parked`): the checkpoint the prompt continues is then found
    /// again by its position, not restored through an index that has moved; without it the prompt starts over.
    #[test]
    fn checkpoint_is_found_again_after_parking() {
        let path = write_tiny_qwen3_gguf("park_then_checkpoint");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load_slots(&m, StubBackend::new(), 64, 4, 0, 1).unwrap();
        let ids: Vec<u32> = (100..164).collect();
        gm.ck_max = 8;
        let ck = |n: usize| fake_checkpoint(&ids, n, 0);
        // Two checkpoints after 20 and 40 tokens (80 and 160 B), and a saved state of 60 tokens that a prompt of 50
        // does not extend.
        let parked = gm.kv_bufs().iter().map(|(b, r)| b.len() / r * 60).sum::<usize>() + gm.slot().iter().map(|b| b.len()).sum::<usize>();
        let setup = |gm: &mut GpuModel<'_>| {
            gm.checkpoints = vec![ck(20), ck(40)];
            (gm.saved_ids, gm.saved_owner, gm.saved_pos) = (ids[..60].to_vec(), 0, 60);
            gm.history.clear();
            gm.pos = 0;
            gm.live_scope = super::super::Scope::default();
        };
        // Room for the parked state and the checkpoint at 40, not for the one at 20: parking drops the latter, and
        // the prompt still resumes from the checkpoint at 40.
        setup(&mut gm);
        gm.cache_ram = parked + 160;
        assert_eq!(gm.cache_begin(&ids[..50], 50).unwrap(), 40, "the prompt resumes from the checkpoint at 40");
        assert_eq!((gm.saved_ids.clone(), gm.pos), (ids[..40].to_vec(), 40));
        let at: Vec<usize> = gm.checkpoints.iter().map(super::super::Checkpoint::n).collect();
        assert_eq!(at, [40], "the oldest checkpoint went for the parked state");
        assert_eq!(gm.parked.len(), 1);
        // Room for the parked state only: both checkpoints go, and the prompt starts over.
        setup(&mut gm);
        gm.cache_ram = parked;
        assert_eq!(gm.cache_begin(&ids[..50], 50).unwrap(), 0, "without its checkpoint the prompt starts over");
        assert!(gm.checkpoints.is_empty() && gm.pos == 0);
        assert_eq!(gm.parked.len(), 1);
        // Room for everything: the state is parked and both checkpoints stay.
        setup(&mut gm);
        gm.parked.clear();
        gm.cache_ram = parked + 1 << 10;
        assert_eq!(gm.cache_begin(&ids[..50], 50).unwrap(), 40);
        let at: Vec<usize> = gm.checkpoints.iter().map(super::super::Checkpoint::n).collect();
        assert_eq!(at, [20, 40]);
    }

    /// A full `cache_ram` drops the oldest checkpoint of the current slot first, then that of the slot made
    /// current least recently, never a parked state.
    #[test]
    fn a_full_cache_ram_drops_the_least_recently_used_slots_checkpoints_first() {
        let path = write_tiny_qwen3_gguf("share_slots");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load_slots(&m, StubBackend::new(), 64, 4, 0, 3).unwrap();
        let ids: Vec<u32> = (100..164).collect();
        gm.ck_max = 8;
        gm.cache_ram = 2048;
        // Each slot holds one checkpoint of 1040 bytes (slot 2 is used after slot 1, slot 0 last): 3120 in all.
        gm.use_slot(1);
        gm.checkpoints = vec![fake_checkpoint(&ids, 10, 1000)];
        gm.use_slot(2);
        gm.checkpoints = vec![fake_checkpoint(&ids, 10, 1000)];
        gm.use_slot(0);
        gm.checkpoints = vec![fake_checkpoint(&ids, 10, 1000)];
        // A new one of 40 bytes: the current slot's goes first, then slot 1's (used before slot 2); 1080 is left.
        gm.checkpoint(&ids[..10]).unwrap();
        let count = |gm: &GpuModel<'_>, s: usize| if s == gm.cur { gm.checkpoints.iter().filter(|c| !c.sys).count() }
            else { gm.seqs[s].checkpoints.iter().filter(|c| !c.sys).count() };
        assert_eq!((count(&gm, 0), count(&gm, 1), count(&gm, 2)), (1, 0, 1));
        assert_eq!(gm.all_checkpoint_bytes(), 1000 + 4 * 10 + 4 * 10);
        assert!(gm.parked.is_empty());
    }

    /// Fork integration: force the recurrent branch path (bypassing live/saved reuse) and verify it restores the
    /// prefix while parking the replaced saved state.
    #[test]
    fn branch_reuse_restores_prefix_and_parks_saved_state() {
        use crate::gpu_model::Scope;
        let path = write_tiny_mtp_gguf("branch_path", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
        gm.short = 1;
        gm.cache_ram = 8 << 20;
        gm.prefill(&[1, 2, 3]).unwrap();
        gm.checkpoint(&[1, 2, 3]).unwrap();
        assert_eq!(gm.prefill_cached(&[1, 2, 3, 4, 7], 0, 4).unwrap().1, 3);
        gm.live_scope = Scope::new(gm.owner.wrapping_add(1), None);
        assert_eq!(gm.prefill_cached(&[1, 2, 3, 5, 7], 0, 4).unwrap().1, 3);
        assert_eq!(gm.parked.len(), 1, "the replaced saved prefix is parked");
        assert!(gm.checkpoints.iter().any(|c| !c.sys && c.ids == [1, 2, 3]));
    }

    fn write_tiny_mtp_gguf(tag: &str, hc_n: usize) -> TempFile {
        write_tiny_hc_gguf(tag, hc_n, 1, true, false)
    }

    fn write_tiny_hc_gguf(tag: &str, hc_n: usize, n_layer: usize, mtp: bool, dense_ffn: bool) -> TempFile {
        let mut kvs = Vec::new();
        let w_s = |b: &mut Vec<u8>, s: &str| { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); };
        let w_kv = |b: &mut Vec<u8>, k: &str, t: u32, p: &[u8]| { w_s(b, k); b.extend(t.to_le_bytes()); b.extend(p); };
        let arch = if hc_n > 0 { "qwen3moe" } else { "qwen3" };
        let mut arch_v = Vec::new();
        w_s(&mut arch_v, arch);
        let mut kv_n = 0u64;
        let mut push_kv = |k: &str, t: u32, p: &[u8]| { w_kv(&mut kvs, k, t, p); kv_n += 1; };
        push_kv("general.architecture", 8, &arch_v);
        push_kv(&format!("{arch}.block_count"), 4, &((n_layer + usize::from(mtp)) as u32).to_le_bytes());
        if mtp { push_kv(&format!("{arch}.nextn_predict_layers"), 4, &1u32.to_le_bytes()); }
        push_kv(&format!("{arch}.embedding_length"), 4, &64u32.to_le_bytes());
        push_kv(&format!("{arch}.feed_forward_length"), 4, &64u32.to_le_bytes());
        push_kv(&format!("{arch}.attention.head_count"), 4, &1u32.to_le_bytes());
        push_kv(&format!("{arch}.attention.head_count_kv"), 4, &1u32.to_le_bytes());
        push_kv(&format!("{arch}.attention.key_length"), 4, &64u32.to_le_bytes());
        push_kv(&format!("{arch}.attention.layer_norm_rms_epsilon"), 6, &1e-6f32.to_le_bytes());
        if hc_n > 0 {
            if !dense_ffn {
                push_kv(&format!("{arch}.expert_count"), 4, &2u32.to_le_bytes());
                push_kv(&format!("{arch}.expert_used_count"), 4, &1u32.to_le_bytes());
                push_kv(&format!("{arch}.expert_feed_forward_length"), 4, &64u32.to_le_bytes());
            }
            push_kv(&format!("{arch}.hyper_connection.count"), 4, &(hc_n as u32).to_le_bytes());
            push_kv(&format!("{arch}.hyper_connection.low_rank"), 4, &16u32.to_le_bytes());
        }

        let mut hdr = Vec::new();
        let mut body = Vec::new();
        let mut t_n = 0u64;
        let mut add_raw = |name: &str, dims: &[u64], ty: u32| {
            w_s(&mut hdr, name);
            hdr.extend((dims.len() as u32).to_le_bytes());
            for &d in dims { hdr.extend(d.to_le_bytes()); }
            hdr.extend(ty.to_le_bytes());
            hdr.extend((body.len() as u64).to_le_bytes());
            let n: usize = dims.iter().product::<u64>() as usize;
            let bytes = if ty == 8 { n / 32 * 34 } else { n * 4 };
            body.resize(body.len() + bytes, 0);
            while body.len() % 32 != 0 { body.push(0); }
            t_n += 1;
        };
        macro_rules! add_t { ($name:expr, $dims:expr) => { add_raw($name, $dims, 0) }; }
        let add_hc = |add: &mut dyn FnMut(&str, &[u64], u32), p: &str| {
            let d = (hc_n * 64) as u64;
            add(&format!("{p}norm.weight"), &[d], 0);
            add(&format!("{p}down.weight"), &[d, 16], 8);
            add(&format!("{p}up.weight"), &[16, d], 0);
            add(&format!("{p}inject.weight"), &[d, hc_n as u64], 8);
        };

        add_t!("token_embd.weight", &[64, 16]);
        add_t!("output.weight", &[64, 16]);
        add_t!("output_norm.weight", &[64]);
        if hc_n > 0 {
            add_hc(&mut add_raw, "output_hc_");
        }
        for il in 0..n_layer + usize::from(mtp) {
            if hc_n > 0 {
                add_hc(&mut add_raw, &format!("blk.{il}.hc_attn_"));
                add_hc(&mut add_raw, &format!("blk.{il}.hc_ffn_"));
                if dense_ffn {
                    add_t!(&format!("blk.{il}.ffn_gate.weight"), &[64, 64]);
                    add_t!(&format!("blk.{il}.ffn_up.weight"), &[64, 64]);
                    add_t!(&format!("blk.{il}.ffn_down.weight"), &[64, 64]);
                } else {
                    add_t!(&format!("blk.{il}.ffn_gate_inp.weight"), &[64, 2]);
                    add_t!(&format!("blk.{il}.ffn_gate_exps.weight"), &[64, 64, 2]);
                    add_t!(&format!("blk.{il}.ffn_up_exps.weight"), &[64, 64, 2]);
                    add_t!(&format!("blk.{il}.ffn_down_exps.weight"), &[64, 64, 2]);
                }
            } else {
                add_t!(&format!("blk.{il}.attn_norm.weight"), &[64]);
                add_t!(&format!("blk.{il}.ffn_norm.weight"), &[64]);
                add_t!(&format!("blk.{il}.ffn_gate.weight"), &[64, 64]);
                add_t!(&format!("blk.{il}.ffn_up.weight"), &[64, 64]);
                add_t!(&format!("blk.{il}.ffn_down.weight"), &[64, 64]);
            }
            add_t!(&format!("blk.{il}.attn_q_norm.weight"), &[64]);
            add_t!(&format!("blk.{il}.attn_k_norm.weight"), &[64]);
            add_t!(&format!("blk.{il}.attn_q.weight"), &[64, 64]);
            add_t!(&format!("blk.{il}.attn_k.weight"), &[64, 64]);
            add_t!(&format!("blk.{il}.attn_v.weight"), &[64, 64]);
            add_t!(&format!("blk.{il}.attn_output.weight"), &[64, 64]);
        }
        if mtp {
            let nl = n_layer;
            add_t!(&format!("blk.{nl}.nextn.enorm.weight"), &[64]);
            add_t!(&format!("blk.{nl}.nextn.hnorm.weight"), &[(hc_n.max(1) * 64) as u64]);
            add_t!(&format!("blk.{nl}.nextn.eh_proj.weight"), &[128, 64]);
            if hc_n > 0 {
                add_hc(&mut add_raw, &format!("blk.{nl}.nextn.hc_head_"));
            } else {
                add_t!(&format!("blk.{nl}.nextn.shared_head_norm.weight"), &[64]);
            }
        }

        let mut gg = Vec::new();
        gg.extend(b"GGUF");
        gg.extend(3u32.to_le_bytes());
        gg.extend(t_n.to_le_bytes());
        gg.extend(kv_n.to_le_bytes());
        gg.extend(kvs);
        gg.extend(hdr);
        while gg.len() % 32 != 0 { gg.push(0); }
        gg.extend(body);

        let path = std::env::temp_dir().join(format!("strata_prefill_{}_{}_{}.gguf", tag, n_layer, std::process::id()));
        std::fs::write(&path, &gg).unwrap();
        TempFile(path)
    }

    fn hc_count(log: &[String], prefix: &str) -> usize {
        log.iter().filter(|l| l.starts_with(prefix)).count()
    }

    /// The end-of-FFN MoE write (clear=true) is deferred into the next layer's pre-attention `hc_read` as one fused
    /// `hc_write_norm_f16`; a primed f16 norm makes `down` and `inject` both `SAME_X`, and only the tail flushes a
    /// separate `hc_write`.
    #[test]
    fn prefill_hc_defers_write_and_primes_f16_for_next_read() {
        let path = write_tiny_hc_gguf("hc_defer_moe", 2, 2, false, false);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        assert!(m.cfg.hc_n == 2 && m.cfg.is_moe() && m.cfg.n_layer == 2);
        let (backend, control) = StubBackend::new_with_control();
        control.set_prime_f16(true);
        let mut gm = GpuModel::load(&m, backend, 32, 4, 0, 0).unwrap();
        assert_eq!(gm.hc_cnt.as_ref().unwrap().len(), 64 * 4, "ticket buffer has the HC_CNT minimum");
        gm.short = 0;
        control.clear_op_log();
        gm.prefill(&[1, 2, 3, 4]).unwrap();
        let log = control.op_log();
        assert_eq!(hc_count(&log, "rms_norm_streams_f16"), 1, "{log:?}");
        assert_eq!(hc_count(&log, "rms_norm_streams n=64 hc=2 nt=4"), 0, "{log:?}");
        assert_eq!(log.iter().filter(|l| l.starts_with("hc_write_norm_f16") && l.contains("clear=true")).count(), 1, "{log:?}");
        assert_eq!(log.iter().filter(|l| l.starts_with("hc_write_norm_f16") && l.contains("clear=false")).count(), 2, "{log:?}");
        assert_eq!(hc_count(&log, "hc_write_norm "), 0, "priming must skip the plain fused path: {log:?}");
        assert_eq!(hc_count(&log, "hc_write "), 1, "only the tail flush runs a separate write: {log:?}");
        assert!(log.iter().filter(|l| l.starts_with("hc_write_norm_f16")).all(|l| !l.contains("cnt=0")), "{log:?}");
        let tail = log.iter().rposition(|l| l.starts_with("hc_write ")).unwrap();
        let last_norm = log.iter().rposition(|l| l.starts_with("hc_write_norm_f16")).unwrap();
        assert!(tail > last_norm && log[tail].contains("clear=true"), "pending MoE write flushes after the loop: {log:?}");
        // The deferred write fuses into layer 1's pre norm, before that read's down/inject GEMMs.
        let fused = log.iter().position(|l| l.starts_with("hc_write_norm_f16") && l.contains("clear=true")).unwrap();
        let downs: Vec<usize> = log.iter().enumerate()
            .filter(|(_, l)| l.contains("gemm_dense rows=16 cols=128 n=4 act=4")).map(|(i, _)| i).collect();
        assert_eq!(downs.len(), 4, "all four reads' down GEMMs reuse the primed f16 x: {log:?}");
        assert!(downs[1] < fused && fused < downs[2], "layer 1 pre norm must sit before its down GEMM: {log:?}");
        assert_eq!(log.iter().filter(|l| l.contains("gemm_dense rows=2 cols=128 n=4 act=4")).count(), 4,
            "every inject GEMM keeps SAME_X on the unchanged xn: {log:?}");
    }

    /// With the f16 priming unavailable (cuBLASLt off/capture/shape), the plain norm runs and `down` is not marked
    /// `SAME_X`; `inject` still promises the same x the preceding `down` read.
    #[test]
    fn prefill_hc_f16_prime_fallback_keeps_same_x_on_inject_only() {
        let path = write_tiny_hc_gguf("hc_prime_fallback", 2, 2, false, false);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        control.set_prime_f16(false);
        let mut gm = GpuModel::load(&m, backend, 32, 4, 0, 0).unwrap();
        gm.short = 0;
        control.clear_op_log();
        gm.prefill(&[1, 2, 3, 4]).unwrap();
        let log = control.op_log();
        assert_eq!(hc_count(&log, "rms_norm_streams_f16"), 1, "{log:?}");
        assert_eq!(hc_count(&log, "rms_norm_streams n=64 hc=2 nt=4 xq=0"), 1, "{log:?}");
        assert_eq!(log.iter().filter(|l| l.starts_with("hc_write_norm_f16")).count(), 3, "{log:?}");
        assert_eq!(log.iter().filter(|l| l.starts_with("hc_write_norm ") && l.contains("clear=true")).count(), 1, "{log:?}");
        assert_eq!(log.iter().filter(|l| l.starts_with("hc_write_norm ") && l.contains("clear=false")).count(), 2, "{log:?}");
        assert_eq!(hc_count(&log, "hc_write "), 1, "{log:?}");
        assert_eq!(log.iter().filter(|l| l.contains("gemm_dense rows=16 cols=128 n=4 act=0")).count(), 4, "{log:?}");
        assert_eq!(log.iter().filter(|l| l.contains("gemm_dense rows=2 cols=128 n=4 act=4")).count(), 4, "{log:?}");
    }

    /// Dense FFN writes defer with clear=false and fuse into the next layer's pre norm the same way; the tail flush
    /// keeps clear=false (no ticket use).
    #[test]
    fn prefill_hc_dense_defers_write_with_clear_false() {
        let path = write_tiny_hc_gguf("hc_defer_dense", 2, 2, false, true);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        assert!(m.cfg.hc_n == 2 && !m.cfg.is_moe() && m.cfg.n_layer == 2);
        let (backend, control) = StubBackend::new_with_control();
        control.set_prime_f16(true);
        let mut gm = GpuModel::load(&m, backend, 32, 4, 0, 0).unwrap();
        gm.short = 0;
        control.clear_op_log();
        gm.prefill(&[1, 2, 3, 4]).unwrap();
        let log = control.op_log();
        assert_eq!(hc_count(&log, "rms_norm_streams_f16"), 1, "{log:?}");
        assert_eq!(log.iter().filter(|l| l.starts_with("hc_write_norm_f16") && l.contains("clear=false")).count(), 3, "{log:?}");
        assert_eq!(log.iter().filter(|l| l.starts_with("hc_write_norm_f16") && l.contains("clear=true")).count(), 0, "{log:?}");
        assert_eq!(hc_count(&log, "hc_write "), 1, "{log:?}");
        let tail = log.iter().rposition(|l| l.starts_with("hc_write ")).unwrap();
        assert!(log[tail].contains("clear=false"), "{log:?}");
        assert_eq!(log.iter().filter(|l| l.contains("gemm_dense rows=16 cols=128 n=4 act=4")).count(), 4, "{log:?}");
        assert_eq!(log.iter().filter(|l| l.contains("gemm_dense rows=2 cols=128 n=4 act=4")).count(), 4, "{log:?}");
    }

    /// The MTP pre-block reads and rewrites `x` before the draft layer's `hc_read`, so the main layer's pending write
    /// must flush first; the draft layer's own pending write flushes after the loop.
    #[test]
    fn prefill_hc_mtp_flushes_pending_before_draft_block() {
        let path = write_tiny_mtp_gguf("hc_mtp_defer", 2);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        control.set_prime_f16(true);
        let mut gm = GpuModel::load(&m, backend, 32, 4, 0, 2).unwrap();
        gm.short = 0;
        control.clear_op_log();
        gm.prefill(&[1, 2, 3, 4]).unwrap();
        let log = control.op_log();
        assert_eq!(hc_count(&log, "rms_norm_streams_f16"), 2, "main and draft pre norms: {log:?}");
        assert_eq!(log.iter().filter(|l| l.starts_with("hc_write_norm_f16") && l.contains("clear=false")).count(), 1, "{log:?}");
        assert_eq!(hc_count(&log, "hc_write "), 1, "the main pending write flushes before the draft block: {log:?}");
        let flush = log.iter().position(|l| l.starts_with("hc_write ")).unwrap();
        let pre_norms: Vec<usize> = log.iter().enumerate().filter(|(_, l)| l.starts_with("rms_norm_streams_f16")).map(|(i, _)| i).collect();
        assert!(flush < pre_norms[1], "main pending write must flush before the draft block reads x: {log:?}");
        assert!(log[flush].contains("clear=true"), "{log:?}");
    }

    #[test]
    fn hc_cnt_ticket_buffer_covers_prefill_chunk() {
        let path = write_tiny_hc_gguf("hc_cnt", 2, 2, false, false);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        assert_eq!(crate::gpu_model::hc_cnt_len(&m.cfg, 4096, 4), 64);
        assert_eq!(crate::gpu_model::hc_cnt_len(&m.cfg, 1_000_000, 4096), 4096);
        assert_eq!(crate::gpu_model::hc_cnt_len(&m.cfg, 32, 4096), 64, "HC_CNT minimum");
        assert_eq!(crate::gpu_model::hc_cnt_len(&m.cfg, 1_000_000, 32), 64, "HC_CNT minimum");
        let (backend, _control) = StubBackend::new_with_control();
        let gm = GpuModel::load(&m, backend, 32, 4, 0, 0).unwrap();
        assert_eq!(gm.hc_cnt.as_ref().unwrap().len(), 64 * 4);
        let (backend, _control) = StubBackend::new_with_control();
        let gm = GpuModel::load(&m, backend, 256, 256, 0, 0).unwrap();
        assert_eq!(gm.hc_cnt.as_ref().unwrap().len(), 256 * 4);
    }

    #[test]
    fn prefill_hc_mtp_handles_single_token_trailing_and_initial_chunks() {
        let path = write_tiny_mtp_gguf("hc_mtp", 2);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();

        // Trailing 1-token chunk (5 = 4 + 1 with chunk=4, pos > 0) reproduces issue #282:
        // `t - 1 == 0` must not launch `rms_norm` with zero rows.
        let mut gm = GpuModel::load(&m, StubBackend::new(), 32, 4, 0, 2).unwrap();
        gm.short = 1;
        gm.prefill(&[1, 2, 3, 4, 5]).unwrap();
        assert_eq!(gm.pos, 5);
        assert_eq!(gm.mtp.as_ref().unwrap().pos, 4);
        assert!(gm.mtp_synced());
        gm.prefill(&[6]).unwrap();
        assert_eq!(gm.pos, 6);
        assert_eq!(gm.mtp.as_ref().unwrap().pos, 5);
        assert!(gm.mtp_synced());

        // Single-token chunk at pos == 0 (`skip == 1`, `tm == 0`) followed by a second 1-token chunk.
        let mut gm1 = GpuModel::load(&m, StubBackend::new(), 32, 1, 0, 2).unwrap();
        gm1.short = 1;
        gm1.prefill(&[1]).unwrap();
        assert_eq!(gm1.pos, 1);
        assert_eq!(gm1.mtp.as_ref().unwrap().pos, 0);
        assert!(gm1.mtp_synced());
        gm1.prefill(&[2]).unwrap();
        assert_eq!(gm1.pos, 2);
        assert_eq!(gm1.mtp.as_ref().unwrap().pos, 1);
        assert!(gm1.mtp_synced());
    }

    #[test]
    fn prefill_plain_mtp_handles_single_token_trailing_and_initial_chunks() {
        let path = write_tiny_mtp_gguf("plain_mtp", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();

        let mut gm = GpuModel::load(&m, StubBackend::new(), 32, 4, 0, 2).unwrap();
        gm.short = 1;
        gm.prefill(&[1, 2, 3, 4, 5]).unwrap();
        assert_eq!(gm.pos, 5);
        assert_eq!(gm.mtp.as_ref().unwrap().pos, 4);
        assert!(gm.mtp_synced());
        gm.prefill(&[6]).unwrap();
        assert_eq!(gm.pos, 6);
        assert_eq!(gm.mtp.as_ref().unwrap().pos, 5);
        assert!(gm.mtp_synced());

        let mut gm1 = GpuModel::load(&m, StubBackend::new(), 32, 1, 0, 2).unwrap();
        gm1.short = 1;
        gm1.prefill(&[1]).unwrap();
        assert_eq!(gm1.pos, 1);
        assert_eq!(gm1.mtp.as_ref().unwrap().pos, 0);
        assert!(gm1.mtp_synced());
        gm1.prefill(&[2]).unwrap();
        assert_eq!(gm1.pos, 2);
        assert_eq!(gm1.mtp.as_ref().unwrap().pos, 1);
        assert!(gm1.mtp_synced());
    }

    #[test]
    fn prompt_cache_rejects_directory_or_file_parent_without_binding_path() {
        let path = write_tiny_mtp_gguf("pc_dir_guard", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();

        let dir = std::env::temp_dir().join(format!("strata_pc_guard_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("regular.bin");
        std::fs::write(&file, b"not-a-dir").unwrap();

        let mut gm = GpuModel::load(&m, StubBackend::new(), 32, 4, 0, 2).unwrap();
        gm.cache_ram = 1 << 20;

        assert!(gm.load_prompt_cache(&dir).is_err(), "passing a directory directly must fail");
        assert!(gm.prompt_cache_path.is_none(), "failed directory load must not bind prompt_cache_path");

        let under_file = file.join("model.stratapc");
        assert!(gm.load_prompt_cache(&under_file).is_err(), "passing a file as parent directory must fail");
        assert!(gm.prompt_cache_path.is_none(), "failed file-parent load must not bind prompt_cache_path");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prompt_cache_per_model_files_survive_model_switch_and_flush_kept_reply() {
        let path_a = write_tiny_mtp_gguf("pc_model_a", 2);
        let path_b = write_tiny_mtp_gguf("pc_model_b", 0);
        let gg_a = Gguf::open(&path_a.0).unwrap();
        let gg_b = Gguf::open(&path_b.0).unwrap();
        let m_a = Model::load(&gg_a).unwrap();
        let m_b = Model::load(&gg_b).unwrap();

        let dir = std::env::temp_dir().join(format!("strata_pc_models_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let file_a = dir.join("model_a.stratapc");
        let file_b = dir.join("model_b.stratapc");

        // Model A prefills, keeps a reply in saved state, and flushes on unload.
        {
            let mut gm_a = GpuModel::load(&m_a, StubBackend::new(), 32, 4, 0, 2).unwrap();
            gm_a.short = 1;
            gm_a.cache_ram = 8 << 20;
            gm_a.load_prompt_cache(&file_a).unwrap();
            let (_, reused) = gm_a.prefill_cached(&[1, 2, 3, 4], 0, 3).unwrap();
            assert_eq!(reused, 0);
            assert!(file_a.exists());
            // Simulate a generated reply token kept in GPU state before model switch.
            gm_a.prefill(&[5]).unwrap();
            gm_a.save_state().unwrap();
            (gm_a.saved_ids, gm_a.saved_owner) = (vec![1, 2, 3, 4, 5], gm_a.owner);
            gm_a.sync_saved_to_prompt_cache().unwrap();
            // Drafter-off image turn must not overwrite the drafter-enabled cache file.
            let before = std::fs::read(&file_a).unwrap();
            let mtp = gm_a.mtp.take();
            gm_a.drafts_off = Some((mtp, None, None));
            gm_a.saved_ids = vec![9, 10, 11, 12, 13];
            gm_a.sync_saved_to_prompt_cache().unwrap();
            assert_eq!(std::fs::read(&file_a).unwrap(), before);
        }

        // Switching to Model B (different layout/fingerprint: k=0 vs k=2) writes its own cache file without touching Model A's.
        {
            let mut gm_b = GpuModel::load(&m_b, StubBackend::new(), 64, 4, 0, 0).unwrap();
            gm_b.short = 1;
            gm_b.cache_ram = 8 << 20;
            gm_b.load_prompt_cache(&file_b).unwrap();
            let (_, reused) = gm_b.prefill_cached(&[7, 8, 9, 10], 0, 3).unwrap();
            assert_eq!(reused, 0);
            assert!(file_b.exists());
            assert!(file_a.exists());
        }

        // Reloading Model A and Model B restores each model's cached tokens (including A's flushed reply).
        {
            let mut gm_a = GpuModel::load(&m_a, StubBackend::new(), 32, 4, 0, 2).unwrap();
            gm_a.short = 1;
            gm_a.cache_ram = 8 << 20;
            gm_a.load_prompt_cache(&file_a).unwrap();
            let (_, reused_a) = gm_a.prefill_cached(&[1, 2, 3, 4, 5, 6], 0, 5).unwrap();
            assert_eq!(reused_a, 5, "Model A must reuse its flushed prompt + reply tokens after Model B ran");

            let mut gm_b = GpuModel::load(&m_b, StubBackend::new(), 64, 4, 0, 0).unwrap();
            gm_b.short = 1;
            gm_b.cache_ram = 8 << 20;
            gm_b.load_prompt_cache(&file_b).unwrap();
            let (_, reused_b) = gm_b.prefill_cached(&[7, 8, 9, 11], 0, 3).unwrap();
            assert_eq!(reused_b, 3, "Model B must reuse its own cached prefix after Model A reloaded");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prompt_cache_keeps_the_history_before_a_kept_reply() {
        // A kept reply's state supersedes the state at the end of its history, but a next turn that renders the
        // reply differently (its reasoning dropped) continues only that history. In memory the stash serves it;
        // after a restart the prompt cache file must too.
        let path = write_tiny_mtp_gguf("pc_stash", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let dir = std::env::temp_dir().join(format!("strata_pc_stash_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let file = dir.join("stash.stratapc");
        {
            let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
            gm.short = 1;
            gm.cache_ram = 8 << 20;
            gm.load_prompt_cache(&file).unwrap();
            // History [1, 2, 3] (kept), generation prompt [4], then a reply token 5 kept as the saved state.
            let (_, reused) = gm.prefill_cached(&[1, 2, 3, 4], 0, 3).unwrap();
            assert_eq!(reused, 0);
            gm.prefill(&[5]).unwrap();
            gm.save_reply_state(0).unwrap();
            (gm.saved_ids, gm.saved_owner, gm.reply_kept) = (vec![1, 2, 3, 4, 5], gm.owner, true);
            gm.sync_saved_to_prompt_cache().unwrap();
        }
        let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
        gm.short = 1;
        gm.cache_ram = 8 << 20;
        gm.load_prompt_cache(&file).unwrap();
        // The next turn renders the reply as 6, not 5: only the history before it is a prefix.
        let (_, reused) = gm.prefill_cached(&[1, 2, 3, 6, 7, 8], 0, 5).unwrap();
        assert_eq!(reused, 3, "the history before the kept reply must survive a restart");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The unified-KV form of [`prompt_cache_keeps_the_history_before_a_kept_reply`]: the prefill path parks into
    /// RAM only (no multi-GB file write in admission), the explicit generation-completion flush persists the v2
    /// `Scope` and the kept-reply stash, and after a reload the shorter history prefix is reused from the file.
    #[test]
    fn unified_prompt_cache_keeps_the_history_before_a_kept_reply() {
        use crate::gpu_model::Scope;
        let path = write_tiny_mtp_gguf("pc_unified_stash", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let dir = std::env::temp_dir().join(format!("strata_pc_unified_stash_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let file = dir.join("stash.stratapc");
        {
            let mut gm = GpuModel::load_slots_kv(&m, StubBackend::new(), 1024, 4, 0, 2, true).unwrap();
            assert!(gm.kv_unified());
            gm.short = 1;
            gm.cache_ram = 8 << 20;
            gm.load_prompt_cache(&file).unwrap();
            let (_, reused) = gm.prefill_cached(&[1, 2, 3, 4], 0, 3).unwrap();
            assert_eq!(reused, 0);
            gm.prefill(&[5]).unwrap();
            gm.save_reply_state(0).unwrap();
            (gm.saved_ids, gm.saved_owner, gm.reply_kept) = (vec![1, 2, 3, 4, 5], gm.owner, true);
            // The admission path parked into RAM but must not have serialised the pool to disk.
            assert!(!file.exists(), "prefill must not synchronously write the prompt-cache file");
            gm.sync_saved_to_prompt_cache().unwrap();
            assert!(file.exists(), "the explicit flush must persist the v2 prompt cache");
        }
        let mut gm = GpuModel::load_slots_kv(&m, StubBackend::new(), 1024, 4, 0, 2, true).unwrap();
        gm.short = 1;
        gm.cache_ram = 8 << 20;
        gm.load_prompt_cache(&file).unwrap();
        assert!(gm.parked.iter().any(|p| p.ids == [1u32, 2, 3] && p.scope == Scope::new(0, None)),
            "the v2 scope and the kept-reply stash must survive the round trip");
        // The next turn renders the reply as 6, not 5: only the history before it is a prefix.
        let (_, reused) = gm.prefill_cached(&[1, 2, 3, 6, 7, 8], 0, 5).unwrap();
        assert_eq!(reused, 3, "the history before the kept reply must survive a unified reload");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Issue #243: the prompt cache v3 persists the original live token history alongside the cache-key ids, so a
    /// warm-started image prefix restores `<|image_pad|>` rows into the live history while its saved boundary keeps
    /// the image hash key for matching.
    #[test]
    fn prompt_cache_v3_round_trips_image_history() {
        let path = write_tiny_mtp_gguf("pc_image_history", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let dir = std::env::temp_dir().join(format!("strata_pc_image_history_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let file = dir.join("image.stratapc");
        let mut base_ids = vec![4u32; 4];
        base_ids.extend([1, 2, 3]); // vision_start, image_pad, vision_end
        base_ids.extend(vec![5u32; 4]);
        let p = crate::vision::expand_images(&base_ids, 1, 3, 2, &[(2, 2)]).unwrap();
        let embs = vec![vec![vec![0.1f32; 64]; p.images[0].n_tokens()]];
        let hashes = [7u64];
        let keys = p.cache_keys(&hashes);
        let keep = p.ids.len() - 1;
        {
            let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
            gm.short = 1;
            gm.cache_ram = 8 << 20;
            gm.load_prompt_cache(&file).unwrap();
            let (_, reused) = gm.prefill_image_cached_with(&p, &embs, &hashes, 0, keep, &mut |_| Ok(()))
                .unwrap_or_else(|e| panic!("image prompt failed: {e:#}"));
            assert_eq!(reused, 0);
            assert_eq!(gm.slot_saved(0).0, &keys[..keep]);
            gm.sync_saved_to_prompt_cache().unwrap();
            assert!(file.exists());
        }
        let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
        gm.short = 1;
        gm.cache_ram = 8 << 20;
        gm.load_prompt_cache(&file).unwrap();
        let loaded = gm.parked.iter().find(|pk| pk.ids == keys[..keep])
            .expect("the image prefix must load from the prompt cache");
        assert_eq!(loaded.history, p.ids[..keep], "v3 must persist the original live token history");
        assert!(loaded.ids[p.images[0].start] & (1 << 31) != 0, "the saved boundary must keep the image cache key");
        let (_, reused) = gm.prefill_image_cached_with(&p, &embs, &hashes, 0, keep, &mut |_| Ok(()))
            .unwrap_or_else(|e| panic!("reloaded image prompt failed: {e:#}"));
        assert_eq!(reused, keep, "the warm-started image prefix must be reused");
        assert_eq!(gm.slot_saved(0).0, &keys[..keep]);
        assert_eq!(gm.slot_tokens(0), &p.ids[..], "warm start must restore original image_pad ids into live history");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Two histories with the same system prompt and owner alternate on one slot, one turn keeping a reply: the
    /// alternating turns are served the same with checkpoints on and off (the system-prompt stash, the parked states
    /// and the history before a kept reply decide; a checkpoint of one history never serves the other, whose tokens
    /// differ past the system prompt). A turn that then keeps the first tokens of its own conversation's last turn
    /// resumes from the live sequence's common prefix (the fork's live-tail reuse); checkpoints stay on throughout and
    /// must not change any answer.
    #[test]
    fn alternating_histories_with_a_kept_reply_serve_the_same_with_checkpoints_on_and_off() {
        let path = write_tiny_mtp_gguf("pc_alternating", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let run = |on: bool| {
            let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 2, 0, 0).unwrap();
            (gm.short, gm.cache_ram) = (1, 8 << 20);
            if on { (gm.ck_max, gm.ck_step) = (8, 1); } else { gm.ck_max = 0; }
            let (a, b, sys, keep) = ([1, 2, 3, 4, 5, 6, 7], [1, 2, 8, 9, 10, 11, 12], 2, 6);
            let mut reused = vec![];
            let (_, r) = gm.prefill_cached(&a, sys, keep).unwrap(); reused.push(r);   // A, fresh (a checkpoint at 4 when on)
            let (_, r) = gm.prefill_cached(&b, sys, keep).unwrap(); reused.push(r);   // B: the system-prompt stash, A parked
            let (_, r) = gm.prefill_cached(&a, sys, keep).unwrap(); reused.push(r);   // A again: its parked state
            // A's reply is kept: the saved state becomes prompt + reply, the stash the history before it.
            gm.prefill(&[13]).unwrap();
            gm.save_reply_state(0).unwrap();
            let mut kept = a.to_vec(); kept.push(13);
            (gm.saved_ids, gm.saved_owner, gm.reply_kept) = (kept, gm.owner, true);
            let (_, r) = gm.prefill_cached(&b, sys, keep).unwrap(); reused.push(r);   // B past the kept reply: its parked state
            let (next, other) = ([1, 2, 3, 4, 5, 6, 7, 13, 14, 15], [1, 2, 3, 4, 5, 6, 7, 16, 17, 18]);
            let (_, r) = gm.prefill_cached(&next, sys, 9).unwrap(); reused.push(r);  // A's next turn keeps the reply: the parked reply state (8)
            let (_, r) = gm.prefill_cached(&other, sys, 9).unwrap(); reused.push(r);  // the reply rendered differently: the system prompt
            let part = [1, 2, 3, 4, 19, 20];
            let (_, r) = gm.prefill_cached(&part, sys, 5).unwrap(); reused.push(r);  // A keeps the first four tokens of that turn
            (reused, gm.checkpoints.iter().filter(|c| !c.sys).map(super::super::Checkpoint::n).collect::<Vec<_>>())
        };
        let off = run(false).0;
        assert_eq!(off, [0, 2, 6, 6, 8, 7, 4], "with checkpoints off: {off:?}");
        let (on, left) = run(true);
        assert_eq!(on[..6], off[..6], "the alternating turns are served the same with checkpoints on: {on:?}");
        assert_eq!(on[6], 4, "the last turn resumes from the common live prefix of its conversation");
        assert!(left.is_empty(), "live reuse serves the shortened turn; no checkpoint is left behind: {left:?}");
    }

    /// A kept reply, then a prompt that branches off inside the history and resumes from a checkpoint: the reply's
    /// state is parked first, so the conversation can return to it.
    #[test]
    fn a_checkpoint_resume_parks_the_kept_reply() {
        let path = write_tiny_mtp_gguf("pc_ck_reply", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 2, 0, 0).unwrap();
        (gm.short, gm.cache_ram, gm.ck_max, gm.ck_step) = (1, 8 << 20, 8, 1);
        gm.prefill_cached(&[1, 2, 3, 4, 5, 6, 7], 2, 6).unwrap();
        gm.prefill(&[13]).unwrap();
        gm.save_reply_state(0).unwrap();
        (gm.saved_ids, gm.saved_owner, gm.reply_kept) = (vec![1, 2, 3, 4, 5, 6, 7, 13], gm.owner, true);
        let (_, reused) = gm.prefill_cached(&[1, 2, 3, 4, 19, 20], 2, 5).unwrap();
        assert_eq!(reused, 4, "the branch resumes from the checkpoint at 4");
        let (_, reused) = gm.prefill_cached(&[1, 2, 3, 4, 5, 6, 7, 13, 14, 15], 2, 9).unwrap();
        assert_eq!(reused, 8, "back on the first conversation: the kept reply's state");
    }

    #[test]
    fn prompt_cache_keeps_the_reply_when_cache_ram_holds_one_state() {
        // `--cache-ram` room for the kept reply's state but not for it and the history before it as well: the reply
        // stays parked (and in the file), the history is left out, rather than the history pushing the reply out.
        let path = write_tiny_mtp_gguf("pc_evict", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let dir = std::env::temp_dir().join(format!("strata_pc_evict_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let file = dir.join("evict.stratapc");
        let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
        gm.short = 1;
        gm.cache_ram = 8 << 20;
        gm.load_prompt_cache(&file).unwrap();
        gm.prefill_cached(&[1, 2, 3, 4], 0, 3).unwrap();
        gm.prefill(&[5]).unwrap();
        gm.save_reply_state(0).unwrap();
        (gm.saved_ids, gm.saved_owner, gm.reply_kept) = (vec![1, 2, 3, 4, 5], gm.owner, true);
        let reply = gm.snapshot_saved(usize::MAX).unwrap().unwrap();
        let stash = gm.stash_parked(&reply).unwrap().unwrap();
        gm.cache_ram = reply.bytes() + stash.bytes() - 1;
        gm.sync_saved_to_prompt_cache().unwrap();
        assert!(gm.parked.iter().any(|p| p.ids == [1, 2, 3, 4, 5]), "the kept reply's state must stay parked");
        let mut gm2 = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
        gm2.short = 1;
        gm2.cache_ram = 8 << 20;
        gm2.load_prompt_cache(&file).unwrap();
        let (_, reused) = gm2.prefill_cached(&[1, 2, 3, 4, 5, 6, 7], 0, 6).unwrap();
        assert_eq!(reused, 5, "a turn that keeps the reply continues its state after a restart");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prompt_cache_failed_validation_does_not_bind_or_overwrite_existing_file() {
        let path_a = write_tiny_mtp_gguf("pc_nobind_a", 2);
        let path_b = write_tiny_mtp_gguf("pc_nobind_b", 0);
        let gg_a = Gguf::open(&path_a.0).unwrap();
        let gg_b = Gguf::open(&path_b.0).unwrap();
        let m_a = Model::load(&gg_a).unwrap();
        let m_b = Model::load(&gg_b).unwrap();

        let dir = std::env::temp_dir().join(format!("strata_pc_nobind_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Unrelated non-STRATAPC file must not be bound or overwritten.
        let unrelated = dir.join("notes.txt");
        let sentinel = b"important user notes";
        std::fs::write(&unrelated, sentinel).unwrap();
        {
            let mut gm = GpuModel::load(&m_a, StubBackend::new(), 32, 4, 0, 2).unwrap();
            gm.short = 1;
            gm.cache_ram = 8 << 20;
            assert!(gm.load_prompt_cache(&unrelated).is_err());
            assert!(gm.prompt_cache_path.is_none(), "non-STRATAPC load error must not bind prompt_cache_path");
            gm.prefill_cached(&[1, 2, 3, 4], 0, 3).unwrap();
            gm.sync_saved_to_prompt_cache().unwrap();
            assert_eq!(std::fs::read(&unrelated).unwrap(), sentinel);
        }

        // 2. Truncated/corrupt STRATAPC file must not be bound or overwritten.
        let corrupt = dir.join("corrupt.stratapc");
        let corrupt_bytes = b"STRATAPC\x01\x00\x00\x00";
        std::fs::write(&corrupt, corrupt_bytes).unwrap();
        {
            let mut gm = GpuModel::load(&m_a, StubBackend::new(), 32, 4, 0, 2).unwrap();
            gm.short = 1;
            gm.cache_ram = 8 << 20;
            assert!(gm.load_prompt_cache(&corrupt).is_err());
            assert!(gm.prompt_cache_path.is_none(), "corrupt file load error must not bind prompt_cache_path");
            gm.prefill_cached(&[1, 2, 3, 4], 0, 3).unwrap();
            gm.sync_saved_to_prompt_cache().unwrap();
            assert_eq!(std::fs::read(&corrupt).unwrap(), corrupt_bytes);
        }

        // 3. Incompatible fingerprint (Model B loading Model A's file) must not bind or clobber Model A's cache.
        let shared = dir.join("shared.stratapc");
        {
            let mut gm_a = GpuModel::load(&m_a, StubBackend::new(), 32, 4, 0, 2).unwrap();
            gm_a.short = 1;
            gm_a.cache_ram = 8 << 20;
            gm_a.load_prompt_cache(&shared).unwrap();
            gm_a.prefill_cached(&[1, 2, 3, 4], 0, 3).unwrap();
            assert!(shared.exists());
        }
        let saved_a = std::fs::read(&shared).unwrap();
        {
            let mut gm_b = GpuModel::load(&m_b, StubBackend::new(), 64, 4, 0, 0).unwrap();
            gm_b.short = 1;
            gm_b.cache_ram = 8 << 20;
            assert!(gm_b.load_prompt_cache(&shared).is_err());
            assert!(gm_b.prompt_cache_path.is_none(), "fingerprint mismatch must not bind prompt_cache_path");
            gm_b.prefill_cached(&[7, 8, 9, 10], 0, 3).unwrap();
            gm_b.sync_saved_to_prompt_cache().unwrap();
            assert_eq!(std::fs::read(&shared).unwrap(), saved_a, "rejected cache file must remain intact");
        }
        // 4. Nor by Model A without drafts or with another context, and the error names them.
        for (ctx, drafts, named) in [(32, 0, "drafts on/off"), (64, 2, "--ctx")] {
            let mut gm_a = GpuModel::load(&m_a, StubBackend::new(), ctx, 4, 0, drafts).unwrap();
            let e = gm_a.load_prompt_cache(&shared).unwrap_err().to_string();
            assert!(e.contains(named), "{e}");
        }
        // Model A can still reload its intact cache after Model B refused it.
        {
            let mut gm_a = GpuModel::load(&m_a, StubBackend::new(), 32, 4, 0, 2).unwrap();
            gm_a.short = 1;
            gm_a.cache_ram = 8 << 20;
            gm_a.load_prompt_cache(&shared).unwrap();
            let (_, reused) = gm_a.prefill_cached(&[1, 2, 3, 5], 0, 3).unwrap();
            assert_eq!(reused, 3);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A slot file or archive segment under `--rpc` would hold only this machine's layers while claiming to be
    /// complete (docs/RPC.md refuses the combination). Every public seam must fail before writing or installing.
    #[test]
    fn rpc_refuses_slot_file_and_segmented_save_and_restore() {
        let path = write_tiny_qwen3_gguf("rpc-refuse");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load_slots(&m, StubBackend::new(), 32, 4, 0, 1).unwrap();
        gm.prefill(&[1, 2, 3, 4]).unwrap();

        // `Remote::connect` only needs a TCP peer here: the guards fire before any frame is sent.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let held = std::thread::spawn(move || {
            let (_stream, _) = listener.accept().unwrap();
        });
        let remote = crate::gpu_model::rpc::Remote::connect(&addr).unwrap();
        gm.set_rpc(vec![(remote, 0, 0)]);

        let file = path.0.with_extension("strataslot");
        let e = gm.save_slot_file(0, &file).unwrap_err().to_string();
        assert!(e.contains("saving a slot does not work with --rpc"), "{e}");
        assert!(!file.exists(), "a refused save must not create a file");
        let e = gm.restore_slot_file(0, &file, true).unwrap_err().to_string();
        assert!(e.contains("restoring a slot does not work with --rpc"), "{e}");

        struct NoopSink;
        impl crate::gpu_model::SegmentSink for NoopSink {
            fn begin(&mut self, _tokens: &[u32], _owner: u64, _fingerprint: u64, _rope_offset: i32) -> anyhow::Result<()> { Ok(()) }
            fn put(&mut self, _parent: Option<&str>, _tokens: &[u32], _payload: &[u8]) -> anyhow::Result<String> { Ok("unused".into()) }
            fn state(&mut self, _tokens: &[u32], _payload: &[u8]) -> anyhow::Result<()> { Ok(()) }
            fn finish(&mut self) -> anyhow::Result<()> { Ok(()) }
        }
        let e = gm.save_segmented_to(0, 0, &mut NoopSink, &mut |_| Ok(())).unwrap_err().to_string();
        assert!(e.contains("saving a slot does not work with --rpc"), "{e}");
        held.join().unwrap();
    }

    /// Controllable in-memory [`crate::gpu_model::ParkedSpillSink`] for the model-thread spill seam: records
    /// reservations/releases/jobs and lets a test deliver completions deterministically without any disk or sleeps.
    struct MockSpill {
        state: std::sync::Mutex<MockSpillState>,
    }
    #[derive(Default)]
    struct MockSpillState {
        next_id: u64,
        reserve_ok: bool,
        submit_ok: bool,
        stopped: bool,
        reserves: Vec<usize>,
        releases: Vec<u64>,
        reservations: std::collections::BTreeMap<u64, usize>,
        jobs: Vec<(u64, crate::gpu_model::ParkedSpillJob)>,
        completions: Vec<crate::gpu_model::SpillCompletion>,
    }
    impl MockSpill {
        fn new(reserve_ok: bool, submit_ok: bool) -> std::sync::Arc<Self> {
            std::sync::Arc::new(MockSpill { state: std::sync::Mutex::new(MockSpillState {
                reserve_ok, submit_ok, ..Default::default()
            }) })
        }
        fn reserve_calls(&self) -> Vec<usize> {
            self.state.lock().unwrap().reserves.clone()
        }
        fn release_calls(&self) -> Vec<u64> {
            self.state.lock().unwrap().releases.clone()
        }
        fn jobs(&self) -> Vec<(u64, crate::gpu_model::ParkedSpillJob)> {
            self.state.lock().unwrap().jobs.clone()
        }
        fn completion(&self, job_id: u64, handle: Option<usize>, ok: bool) {
            self.state.lock().unwrap().completions.push(crate::gpu_model::SpillCompletion {
                job_id, handle, ok, error: (!ok).then(|| "injected spill failure".to_string()),
            });
        }
    }
    impl crate::gpu_model::ParkedSpillSink for MockSpill {
        fn accepting(&self) -> bool { !self.state.lock().unwrap().stopped }
        fn reserve(&self, bytes: usize) -> Option<u64> {
            let mut st = self.state.lock().unwrap();
            st.reserves.push(bytes);
            if !st.reserve_ok || st.stopped { return None; }
            st.next_id += 1;
            let id = st.next_id;
            st.reservations.insert(id, bytes);
            Some(id)
        }
        fn release(&self, reservation: u64) {
            let mut st = self.state.lock().unwrap();
            st.releases.push(reservation);
            st.reservations.remove(&reservation);
        }
        fn try_submit(&self, job: crate::gpu_model::ParkedSpillJob, reservation: u64) -> bool {
            let mut st = self.state.lock().unwrap();
            let ok = st.submit_ok && !st.stopped
                && st.reservations.get(&reservation).copied() == Some(job.bytes());
            if ok {
                st.reservations.remove(&reservation);
                st.jobs.push((reservation, job));
            } else {
                st.reservations.remove(&reservation);
            }
            ok
        }
        fn poll_completions(&self) -> Vec<crate::gpu_model::SpillCompletion> {
            std::mem::take(&mut self.state.lock().unwrap().completions)
        }
        fn stop(&self) { self.state.lock().unwrap().stopped = true; }
    }

    /// Stable-handle spill offer around the LRU eviction: the evicted L1 entry stays available under its handle
    /// while the job is in flight, a stale/mismatched completion cannot consume it, and only the matching durable
    /// success consumes that handle; the RAM hit/restore counters stay untouched by spill bookkeeping.
    #[test]
    fn parked_spill_offers_stable_lru_victim_and_consumes_only_matching_success() {
        use crate::gpu_model::Scope;
        let path = write_tiny_qwen3_gguf("parked_spill_lru");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
        gm.cache_ram = 8 << 20;
        gm.owner = 0;
        gm.conversation = None;
        let a = [1u32, 2, 3, 4, 5];
        let b = [9u32, 8, 7, 6, 5];
        let c = [11u32, 12, 13, 14, 15];
        gm.prefill_cached(&a, 0, 4).unwrap();
        gm.prefill_cached(&b, 0, 4).unwrap();
        gm.park().unwrap();
        assert_eq!(gm.parked.len(), 2);
        let entry_bytes = gm.parked.iter().next().unwrap().bytes();
        gm.cache_ram = 2 * entry_bytes;
        // Touch A so B is the deterministic LRU victim of the next insertion.
        assert_eq!(gm.best_parked_prefix(0, None, &a, 4).map(|x| x.0), Some(4));
        let victim = gm.parked.iter().find(|p| p.ids == b[..4]).unwrap().clone();
        let (victim_handle, victim_ids) = (victim.handle, victim.ids.clone());
        let sink = MockSpill::new(true, true);
        gm.set_parked_spill_sink(Some(sink.clone()));
        let before = gm.parked_cache_snapshot();
        gm.saved_ids = c[..4].to_vec();
        gm.saved_pos = 4;
        gm.saved_scope = Scope::new(0, None);
        gm.park().unwrap();

        assert_eq!(gm.parked.len(), 2, "active pool stays within cap");
        assert_eq!(gm.parked.pending_spill_len(), 1, "evicted entry remains pending until commit");
        assert!(gm.parked.get(victim_handle).is_some(), "L1 entry available under its stable handle");
        assert_eq!(gm.best_parked_prefix(0, None, &b, 4).map(|x| x.1), Some(victim_handle),
            "the pending L1 entry is still reusable from RAM");
        let jobs = sink.jobs();
        assert_eq!(jobs.len(), 1);
        let (job_id, job) = &jobs[0];
        assert_eq!(job.handle(), Some(victim_handle), "same stable handle is offered");
        assert_eq!(job.tokens(), &victim_ids[..]);
        assert_eq!((job.owner(), job.conversation(), job.fingerprint(), job.rope_offset()),
            (0, None, gm.slot_fingerprint(), 0));
        let during = gm.parked_cache_snapshot();
        assert_eq!((during.hits, during.restores), (before.hits, before.restores),
            "spill bookkeeping is not a RAM hit/restore");
        assert_eq!((during.entries, during.bytes), (2, 2 * entry_bytes as u64),
            "pending spill entry is not counted in L1 gauges");

        // A mismatched job id (even with the right handle) must not consume the L1 entry.
        sink.completion(*job_id + 999, Some(victim_handle), true);
        gm.poll_spill_completions();
        assert_eq!(gm.parked.pending_spill_len(), 1, "mismatched completion ignored");
        assert!(gm.parked.get(victim_handle).is_some());

        // The matching durable success consumes exactly that handle.
        sink.completion(*job_id, Some(victim_handle), true);
        gm.poll_spill_completions();
        assert_eq!(gm.parked.pending_spill_len(), 0);
        assert!(gm.parked.get(victim_handle).is_none(), "success consumes matching handle");
        assert_eq!(gm.parked.len(), 2);
        let after = gm.parked_cache_snapshot();
        assert_eq!((after.hits, after.restores), (before.hits, before.restores));
        let _ = sink.release_calls();
    }

    /// A failed/cancelled spill leaves the L1 state retryable (restored with its original handle) and releases its
    /// pending marker; a full queue is a plain RAM miss. RAM hit/restore counters only change on actual reuse.
    #[test]
    fn parked_spill_failure_restores_l1_and_queue_rejection_is_a_miss() {
        use crate::gpu_model::Scope;
        let path = write_tiny_qwen3_gguf("parked_spill_fail");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
        gm.cache_ram = 8 << 20;
        gm.owner = 0;
        gm.conversation = None;
        let a = [1u32, 2, 3, 4, 5];
        let b = [9u32, 8, 7, 6, 5];
        let c = [11u32, 12, 13, 14, 15];
        gm.prefill_cached(&a, 0, 4).unwrap();
        gm.prefill_cached(&b, 0, 4).unwrap();
        gm.park().unwrap();
        let entry_bytes = gm.parked.iter().next().unwrap().bytes();
        gm.cache_ram = 2 * entry_bytes;
        gm.best_parked_prefix(0, None, &a, 4);
        let victim = gm.parked.iter().find(|p| p.ids == b[..4]).unwrap().clone();
        let victim_handle = victim.handle;
        let sink = MockSpill::new(true, true);
        gm.set_parked_spill_sink(Some(sink.clone()));
        gm.saved_ids = c[..4].to_vec();
        gm.saved_pos = 4;
        gm.saved_scope = Scope::new(0, None);
        gm.park().unwrap();
        let (job_id, _) = sink.jobs()[0].clone();
        let before = gm.parked_cache_snapshot();
        sink.completion(job_id, Some(victim_handle), false);
        gm.poll_spill_completions();
        let failed = gm.parked_cache_snapshot();
        assert_eq!(gm.parked.pending_spill_len(), 0, "pending marker released on failure");
        assert!(gm.parked.iter().any(|p| p.handle == victim_handle && p.ids == b[..4]),
            "the failed spill candidate is back in L1 with its stable handle");
        assert!(gm.parked.iter().any(|p| p.handle == victim_handle), "retryable handle preserved");
        assert_eq!(gm.parked.iter().map(|p| p.bytes()).sum::<usize>(), gm.parked.total_bytes());
        assert!(gm.parked.total_bytes() <= gm.cache_ram);
        assert_eq!((failed.hits, failed.restores), (before.hits, before.restores),
            "a failed spill is not a RAM hit or a successful restore");
        assert!(failed.restores == 0 || gm.parked.iter().any(|p| p.ids == a[..4] || p.ids == c[..4]));

        // Queue rejection: no reservation credit, no pending entry, plain cache miss.
        let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
        gm.cache_ram = 8 << 20;
        gm.owner = 0;
        gm.conversation = None;
        gm.prefill_cached(&a, 0, 4).unwrap();
        gm.prefill_cached(&b, 0, 4).unwrap();
        gm.park().unwrap();
        let entry_bytes = gm.parked.iter().next().unwrap().bytes();
        gm.cache_ram = 2 * entry_bytes;
        gm.best_parked_prefix(0, None, &a, 4);
        let denied = MockSpill::new(false, true);
        gm.set_parked_spill_sink(Some(denied.clone()));
        let before = gm.parked_cache_snapshot();
        gm.saved_ids = c[..4].to_vec();
        gm.saved_pos = 4;
        gm.saved_scope = Scope::new(0, None);
        gm.park().unwrap();
        assert_eq!(gm.parked.pending_spill_len(), 0, "rejected spill leaves no pending entry");
        assert!(denied.jobs().is_empty());
        assert_eq!(denied.reserve_calls(), vec![entry_bytes], "queue byte credit checked");
        assert!(denied.release_calls().is_empty(), "a denied reserve takes no credit");
        assert_eq!(gm.parked.len(), 2, "victim evicted as an ordinary RAM miss");
        let after = gm.parked_cache_snapshot();
        assert_eq!((after.hits, after.restores), (before.hits, before.restores));
    }

    /// Over-cap preflight: the queue byte credit is reserved before any GPU→host copy; without credit the state is
    /// a RAM miss with zero copies, with credit exactly one direct-spill job (no L1 handle) is submitted.
    #[test]
    fn parked_spill_oversized_reserves_credit_before_copying() {
        let path = write_tiny_qwen3_gguf("parked_spill_oversized");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (backend, control) = StubBackend::new_with_control();
        let mut gm = GpuModel::load(&m, backend, 64, 4, 0, 0).unwrap();
        gm.cache_ram = 8 << 20;
        gm.owner = 0;
        gm.conversation = None;
        let a = [1u32, 2, 3, 4, 5];
        gm.prefill_cached(&a, 0, 4).unwrap();
        assert_eq!(gm.saved_ids, a[..4]);
        let size = gm.saved_snapshot_size().expect("saved state size is computable without copying");
        gm.cache_ram = 1; // state is over the RAM cap
        assert!(size > gm.cache_ram);

        let denied = MockSpill::new(false, true);
        gm.set_parked_spill_sink(Some(denied.clone()));
        let copies = control.dtoh_count();
        gm.park().unwrap();
        assert_eq!(control.dtoh_count(), copies, "denied credit must reject before any payload copy");
        assert_eq!(denied.reserve_calls(), vec![size], "over-cap size reserved before snapshotting");
        assert!(denied.jobs().is_empty());
        assert_eq!(gm.parked.len(), 0, "over-cap state is not put in L1");
        assert_eq!(gm.parked.pending_spill_len(), 0);

        let accepted = MockSpill::new(true, true);
        gm.set_parked_spill_sink(Some(accepted.clone()));
        gm.park().unwrap();
        assert!(control.dtoh_count() > copies, "accepted credit allows the snapshot copy");
        assert_eq!(accepted.reserve_calls(), vec![size]);
        let jobs = accepted.jobs();
        assert_eq!(jobs.len(), 1);
        let (_, job) = &jobs[0];
        assert_eq!(job.handle(), None, "an over-cap state was never an L1 handle");
        assert_eq!(job.bytes(), size);
        assert_eq!(job.tokens(), &a[..4]);
        assert_eq!((job.owner(), job.conversation(), job.fingerprint(), job.rope_offset()),
            (0, None, gm.slot_fingerprint(), 0));
        assert_eq!(gm.parked.len(), 0);
        assert_eq!(gm.parked.pending_spill_len(), 0);
        let snap = gm.parked_cache_snapshot();
        assert_eq!((snap.entries, snap.bytes, snap.hits, snap.restores), (0, 0, 0, 0));
        let _ = accepted.release_calls();
    }

    #[cfg(feature = "cvec")]
    fn stub_cvec_host(n_layer: usize, n_embd: usize, val: f32, default_on: bool) -> crate::cvec::CvecHost {
        let mut dir = vec![0.0f32; n_layer * n_embd];
        let mut s = vec![0.0f32; n_layer];
        let mut steered = vec![false; n_layer];
        if n_layer > 1 {
            dir[n_embd] = val;
            s[1] = 1.0;
            steered[1] = true;
        }
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (crate::cvec::CvecMode::Add as i32).hash(&mut h);
        1usize.hash(&mut h);
        (n_layer - 1).hash(&mut h);
        for &v in &dir { v.to_bits().hash(&mut h); }
        for &v in &s { v.to_bits().hash(&mut h); }
        crate::cvec::CvecHost {
            dir,
            s,
            steered,
            mode: crate::cvec::CvecMode::Add,
            first: 1,
            last: n_layer - 1,
            n_embd,
            default_on,
            digest: h.finish().max(1),
            summary: "add:1-1 (1 steered)".to_string(),
        }
    }

    #[cfg(feature = "cvec")]
    #[test]
    fn cvec_cache_isolation_and_prompt_cache_survives_toggle() {
        let path = write_tiny_mtp_gguf("cvec_pc", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let dir = std::env::temp_dir().join(format!("strata_cvec_pc_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let file = dir.join("cvec.stratapc");

        let host_on = stub_cvec_host(2, 64, 1.0, true);
        let host_off = stub_cvec_host(2, 64, 1.0, false);
        let host_other = stub_cvec_host(2, 64, 2.0, true);


        {
            let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
            gm.short = 1;
            gm.cache_ram = 8 << 20;
            gm.set_cvec(&host_on).unwrap();
            gm.load_prompt_cache(&file).unwrap();

            let (_, reused) = gm.prefill_cached(&[1, 2, 3, 4], 0, 3).unwrap();
            assert_eq!(reused, 0);
            gm.sync_saved_to_prompt_cache().unwrap();

            gm.set_cvec_enabled(false).unwrap();
            let (_, reused) = gm.prefill_cached(&[1, 2, 3, 5], 0, 3).unwrap();
            assert_eq!(reused, 0, "cvec=false must not reuse cvec=true state");
            gm.sync_saved_to_prompt_cache().unwrap();

            gm.set_cvec_enabled(true).unwrap();
            let (_, reused) = gm.prefill_cached(&[1, 2, 3, 6], 0, 3).unwrap();
            assert_eq!(reused, 3, "parked cvec=true state must be preserved");
            gm.sync_saved_to_prompt_cache().unwrap();
        }

        // Reload with same vector (different default_on) — fingerprint must still match and both states survive.
        {
            let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
            gm.short = 1;
            gm.cache_ram = 8 << 20;
            gm.set_cvec(&host_off).unwrap();
            gm.load_prompt_cache(&file).unwrap();

            let (_, reused) = gm.prefill_cached(&[1, 2, 3, 7], 0, 3).unwrap();
            assert_eq!(reused, 3, "persisted cvec=false state must reload");

            gm.set_cvec_enabled(true).unwrap();
            let (_, reused) = gm.prefill_cached(&[1, 2, 3, 8], 0, 3).unwrap();
            assert_eq!(reused, 3, "persisted cvec=true state must reload");
        }

        // Different control vector digest must fail fingerprint check.
        {
            let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
            gm.short = 1;
            gm.cache_ram = 8 << 20;
            gm.set_cvec(&host_other).unwrap();
            assert!(gm.load_prompt_cache(&file).is_err(), "different cvec digest must fail fingerprint check");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "cvec")]
    #[test]
    fn cvec_save_slot_and_restore_slot_preserve_saved_and_sys_cvec() {
        let path = write_tiny_mtp_gguf("cvec_slot", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let dir = std::env::temp_dir().join(format!("strata_cvec_slot_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("slot0.stratapc");

        let host_on = stub_cvec_host(2, 64, 1.0, true);
        let host_off = stub_cvec_host(2, 64, 1.0, false);

        {
            let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
            gm.short = 1;
            gm.cache_ram = 8 << 20;
            gm.set_cvec(&host_on).unwrap();

            let (_, reused) = gm.prefill_cached(&[1, 2, 3, 4, 5], 2, 4).unwrap();
            assert_eq!(reused, 0);
            // Toggle off before save_slot to ensure current cv.enabled doesn't corrupt saved_cvec / sys_cvec metadata.
            gm.set_cvec_enabled(false).unwrap();
            gm.save_slot(0, &file).unwrap();
        }

        {
            let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
            gm.short = 1;
            gm.cache_ram = 8 << 20;
            gm.set_cvec(&host_off).unwrap();
            gm.restore_slot(0, &file, 0).unwrap();

            let (_, reused) = gm.prefill_cached(&[1, 2, 3, 4, 6], 0, 4).unwrap();
            assert_eq!(reused, 0, "cvec=false must not reuse restored cvec=true slot or stash");

            gm.restore_slot(0, &file, 0).unwrap();
            gm.set_cvec_enabled(true).unwrap();
            let (_, reused) = gm.prefill_cached(&[1, 2, 3, 4, 6], 0, 4).unwrap();
            assert_eq!(reused, 4, "cvec=true must reuse restored saved state");

            let (_, reused) = gm.prefill_cached(&[1, 2, 9, 10], 0, 3).unwrap();
            assert_eq!(reused, 2, "cvec=true must reuse restored sys stash");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "cvec")]
    #[test]
    fn cvec_same_prompt_toggle_isolates_cache() {
        let path = write_tiny_mtp_gguf("cvec_same", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let host_on = stub_cvec_host(2, 64, 1.0, true);
        let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
        gm.short = 1;
        gm.cache_ram = 8 << 20;
        gm.set_cvec(&host_on).unwrap();

        let prompt = [1u32, 2, 3, 4];
        let (_, reused) = gm.prefill_cached(&prompt, 2, 3).unwrap();
        assert_eq!(reused, 0);

        gm.set_cvec_enabled(false).unwrap();
        let (_, reused) = gm.prefill_cached(&prompt, 2, 3).unwrap();
        assert_eq!(reused, 0, "cvec=false must not reuse cvec=true state for the same prompt");

        let (_, reused) = gm.prefill_cached(&prompt, 2, 3).unwrap();
        assert_eq!(reused, 3, "repeated cvec=false same prompt should reuse its cached prefix");

        gm.set_cvec_enabled(true).unwrap();
        let (_, reused) = gm.prefill_cached(&prompt, 2, 3).unwrap();
        assert_eq!(reused, 3, "toggling back to cvec=true should reuse parked cvec=true state");

        gm.set_cvec_enabled(false).unwrap();
        let (_, reused) = gm.prefill_cached(&prompt, 2, 3).unwrap();
        assert_eq!(reused, 3, "toggling back to cvec=false should reuse parked cvec=false state");
    }



    #[test]
    fn prompt_cache_distinguishes_same_shape_adapter_weights() {
        let path = write_tiny_mtp_gguf("pc_lora", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let fingerprint = |a: f32, b: f32| {
            let mut m = Model::load(&gg).unwrap();
            let entry = crate::model::LoraEntry {
                rank: 1, in_dim: 64, out_dim: 64, n_expert: 1,
                a: vec![vec![a; 64]], b: vec![vec![b; 64]],
            };
            m.loras.push(crate::model::Lora {
                scale: 1.0, alpha: 1.0, entries: [("blk.0.attn_q.weight".into(), entry)].into(),
            });
            let gm = GpuModel::load(&m, StubBackend::new(), 32, 4, 0, 0).unwrap();
            gm.prompt_cache_fingerprint()
        };
        let fp = fingerprint(1.0, 1.0);
        assert_eq!(fp, fingerprint(1.0, 1.0));
        assert_ne!(fp, fingerprint(2.0, 1.0));
        assert_ne!(fp, fingerprint(1.0, 2.0));
    }

    /// K/V format collision: two models with the same row widths but different K/V mode identifiers must have
    /// different fingerprints. A width match alone is not format compatibility.
    #[test]
    fn prompt_cache_kv_format_collision_is_rejected() {
        let path = write_tiny_mtp_gguf("pc_kv_collide", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load(&m, StubBackend::new(), 32, 4, 0, 2).unwrap();
        let fp_default = gm.prompt_cache_fingerprint();
        // Simulate a different K/V mode (e.g. q4 vs turbo4) by changing kv_kind directly.
        gm.kv_kind = ("q4".to_string(), "turbo4".to_string());
        let fp_changed = gm.prompt_cache_fingerprint();
        assert_ne!(fp_default, fp_changed, "K/V mode change must alter the fingerprint");
    }

    /// sys flag preservation: a parked state with sys=true must survive save/load round-trip.
    #[test]
    fn prompt_cache_sys_flag_survives_save_load() {
        let path = write_tiny_mtp_gguf("pc_sys_flag", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let dir = std::env::temp_dir().join(format!("strata_pc_sys_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let file = dir.join("sys.stratapc");
        {
            let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
            gm.short = 1;
            gm.cache_ram = 8 << 20;
            gm.load_prompt_cache(&file).unwrap();
            gm.prefill(&[1, 2, 3]).unwrap();
            gm.save_state().unwrap();
            // save_state clears saved_ids; set it so snapshot_saved can capture the state.
            gm.saved_ids = vec![1, 2, 3];
            let pk = gm.snapshot_saved(usize::MAX).unwrap().unwrap();
            gm.insert_parked(Parked { sys: true, ..pk });
            assert!(gm.parked.iter().any(|p| p.sys), "sys flag must be set before save");
            gm.save_prompt_cache().unwrap();
        }
        {
            let mut gm2 = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
            gm2.short = 1;
            gm2.cache_ram = 8 << 20;
            gm2.load_prompt_cache(&file).unwrap();
            assert!(gm2.parked.iter().any(|p| p.sys), "sys flag must survive save/load round-trip");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// v1 format rejection: a v1 cache file must be rejected with a clear error and left untouched.
    #[test]
    fn prompt_cache_old_files_are_rejected_without_overwriting() {
        let path = write_tiny_mtp_gguf("pc_v1_reject", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let dir = std::env::temp_dir().join(format!("strata_pc_v1_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("v1.stratapc");
        for ver in [1u32, 2] {
            let bytes: Vec<u8> = b"STRATAPC".iter().copied().chain(ver.to_le_bytes()).collect();
            std::fs::write(&file, &bytes).unwrap();
            let mut gm = GpuModel::load(&m, StubBackend::new(), 32, 4, 0, 2).unwrap();
            gm.cache_ram = 8 << 20;
            let err = gm.load_prompt_cache(&file).unwrap_err().to_string();
            assert!(err.contains(&format!("version {ver}")), "{err}");
            assert!(gm.prompt_cache_path.is_none());
            assert_eq!(std::fs::read(&file).unwrap(), bytes);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
