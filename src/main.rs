use clap::{Args, Parser, Subcommand};
use anyhow::Context;
mod score;
use rusting_strata::{spark, memory};
use rusting_strata::calibrate::{self, KnobSpec, Knobs, Measurement, Objective, SearchConfig, Workload};
use std::cell::RefCell;
use std::process::{Command, Stdio};
use std::sync::atomic::AtomicUsize;
use rusting_strata::{detail, say, term};
use rusting_strata::model::{Model, State};
use rusting_strata::{backend, gpu_model::{GpuModel, ImagePreservationRestore, KvPlan, ParkedMissReason, ParkedSpillJob, ParkedSpillSink, SavedStateProof, Scope, SegmentSink, SpillCompletion, write_parked_spill, rpc::Remote}};
use rusting_strata::{config::ModelConfig, gguf::{Gguf, PleRows}, hf, ops, ops::{Sampler, ThinkBoundary, dry_breakers, seed}, quant::GgmlType, serve, tokenizer::Tokenizer};
use rusting_strata::chat::{Hold, Jinja, Msg, Template, Think};
use rusting_strata::jinja::JinjaTemplate;
use rusting_strata::slot_archive::{self, Archive, ArchiveConfig, ArchiveEntry, ChannelSegmentSink, Lease};
use rusting_strata::vision::{self, VisionProjector};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::{collections::BTreeMap, net::{TcpListener, TcpStream}, sync::atomic::Ordering::Relaxed, path::{Path, PathBuf}, time::{Duration, Instant, SystemTime}};
use std::sync::Arc;

#[derive(Parser)]
#[command(name = "rustingstrata", version, about = "Rust inference engine for Qwen3.5/3.6-family GGUF models")]
struct Cli {
    /// Without a command, strata serves the chat page on 127.0.0.1:8080 on the GPU (else the CPU) and opens it in
    /// the browser.
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

/// A clap parser for a sampling number in `lo..=hi` (`lo` excluded when `open`), the ranges `serve` checks per
/// request: a repeat penalty of 0 or a min-p above 1 otherwise ends every reply in "NaN or infinite logits".
fn range(lo: f32, hi: f32, open: bool) -> impl Fn(&str) -> Result<f32, String> + Clone + Send + Sync + 'static {
    move |s| {
        let f: f32 = s.parse().map_err(|e| format!("{e}"))?;
        let ok = f.is_finite() && (if open { f > lo } else { f >= lo }) && f <= hi;
        if ok { Ok(f) } else if hi == f32::MAX { Err(format!("must be a number >= {lo}")) } else { Err(format!("must be a number in {}{lo}, {hi}]", if open { "(" } else { "[" })) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChunkArg { Dynamic, Fixed(usize) }

impl std::str::FromStr for ChunkArg {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if s.eq_ignore_ascii_case("dynamic") { return Ok(ChunkArg::Dynamic); }
        s.parse::<usize>().map(ChunkArg::Fixed).map_err(|_| format!("`{s}`: expected a token count or `dynamic`"))
    }
}

fn auto_min_chunk(ctx: usize) -> usize {
    std::env::var("STRATA_CHUNK_MIN").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&n| n >= 64).unwrap_or(256).min(ctx.max(64))
}

fn auto_max_chunk() -> usize {
    std::env::var("STRATA_CHUNK_MAX").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&n| n >= 64).unwrap_or(16384)
}

/// `--chunk` for NemoChonk's own forward; `None` is no `--chunk`, whatever a calibration file says.
fn nemo_chunk(c: Option<ChunkArg>) -> rusting_strata::nemochonk::forward::Chunk {
    use rusting_strata::nemochonk::forward::Chunk;
    match c {
        None => Chunk::Unset,
        Some(ChunkArg::Fixed(n)) => Chunk::Fixed(n),
        Some(ChunkArg::Dynamic) => Chunk::Dynamic(auto_max_chunk()),
    }
}

/// Whether a calibration file's chunk applies to NemoChonk: `--chunk` wins over the file, and in fast mode on Vulkan the
/// chunk follows the card's room, which a size measured on the default path must not replace.
fn nemo_takes_calibration(chunk: Option<ChunkArg>, backend: &str, fast: bool) -> bool {
    chunk.is_none() && !(fast && backend == "vulkan")
}

#[derive(Args, Clone)]
struct Engine {
    #[arg(skip)]
    notes: Vec<String>,
    /// Render the inline progress panel and live metrics instead of the default timestamped speed logs.
    #[arg(long)]
    pretty: bool,
    /// Inline status refresh interval (100ms..=5s; default 500ms).
    #[arg(long, value_parser = parse_status_interval)]
    status_interval: Option<Duration>,
    /// Show a Braille graph of recent prefill and decode speed. Requires --pretty.
    #[arg(long, requires = "pretty")]
    graph: bool,
    /// Run on the GPU (experts that do not fit in VRAM run on the CPU) instead of the CPU reference.
    #[arg(long)]
    gpu: bool,
    /// Accelerate CPU generation using Q8_K activations. This can change logits and generated tokens.
    #[arg(long)]
    fast_cpu: bool,
    /// Load model weights into anonymous RAM when they fit with 6 GiB to spare. Pin for CUDA transfers when possible.
    /// NemoChonk on Vulkan: the experts alone, as many as fit, in RAM the GPU copies from directly.
    #[arg(long)]
    arena: bool,
    /// Pin CPU expert workers to physical cores and reserve the first core for the GPU driver thread (Linux).
    #[arg(long)]
    pin: bool,
    /// Compute some experts missing from VRAM on the CPU during prompt prefill. Can change prompt numerics.
    #[arg(long)]
    prefill_cpu: bool,
    /// Fix the CPU share of missing prefill experts between 0 and 1. By default the share adapts.
    #[arg(long, value_parser = parse_cpu_frac)]
    cpu_frac: Option<f64>,
    /// Let CUDA compute one expert from pinned host RAM when at least N experts miss VRAM. Requires --arena. Default 0 disables it.
    #[arg(long, default_value_t = 0, value_name = "N", value_parser = parse_host_share)]
    host_share: i32,
    /// Use the two-pass CPU expert path for decode and prefill.
    #[arg(long)]
    no_fused: bool,
    /// GPU context length (KV cache size) in tokens. Spark V1, Inkling 2, Hy4, GLM, DeepSeek and Gemma 4: the prompt plus reply
    /// limit, the model's trained context when not given (their caches grow with the text).
    #[arg(long, default_value_t = 4096)]
    ctx: usize,
    /// Prefill chunk in tokens (GPU; 0 = token by token; `dynamic` = the prompt's own buffer in the expert arena)
    /// [default: calibrated, else 4096].
    #[arg(long)]
    chunk: Option<ChunkArg>,
    /// RoPE scaling: `none`, `linear` or `yarn` (llama.cpp's `--rope-scaling`). `yarn` needs `--rope-scale` and
    /// `--yarn-orig-ctx`; it changes the values the model reports, not just the KV size.
    #[arg(long, value_parser = ["none", "linear", "yarn"])]
    rope_scaling: Option<String>,
    /// RoPE context extension factor (llama.cpp's `--rope-scale`): 2 doubles the trained context.
    #[arg(long)]
    rope_scale: Option<f32>,
    /// The context the model was trained on, for YaRN (llama.cpp's `--yarn-orig-ctx`, e.g. 262144).
    #[arg(long)]
    yarn_orig_ctx: Option<usize>,
    /// YaRN `beta_fast` (llama.cpp default 32).
    #[arg(long, default_value_t = 32.0)]
    yarn_beta_fast: f32,
    /// YaRN `beta_slow` (llama.cpp default 1).
    #[arg(long, default_value_t = 1.0)]
    yarn_beta_slow: f32,
    /// VRAM left free on each device, in MB [default: 512 for the expert slots]. Given, it is also a floor every later
    /// allocation keeps; not given, the engine sizes its buffers as before. One value applies to every device; `512,256`
    /// gives one per device in `--device` order, and `0:512,1:256` gives one per GPU index.
    #[arg(long, value_delimiter = ',')]
    vram_margin: Vec<String>,
    /// Speculative decoding with the model's MTP draft head, N drafts per step (GPU; sampling keeps its distribution, greedy output can differ at a near tie)
    /// [default: calibrated, else 0].
    #[arg(long, value_name = "N", default_missing_value = "1", num_args = 0..=1)]
    mtp: Option<usize>,
    /// Standalone MTP draft head GGUF (e.g. ~/models-local/mtp-Q8_0.gguf).
    #[arg(long)]
    mtp_model: Option<PathBuf>,
    /// External speculative draft model GGUF socket (e.g. future DFlash/EAGLE draft).
    #[arg(long)]
    draft_model: Option<PathBuf>,
    /// Speculative context-lookup drafter type(s), comma-separated: none, suffix, ngram-simple, ngram-map-k,
    /// ngram-map-k4v, ngram-mod, ngram-cache (combines with --mtp/--mtp-model/--draft-model in hybrid cascade).
    #[arg(long, default_value = "none")]
    spec_type: String,
    /// Maximum number of speculative draft tokens verified per step (1..=16).
    #[arg(long, default_value_t = 16)]
    spec_draft_n_max: usize,
    /// N-gram lookup key length in tokens (for ngram-simple, ngram-map-k, ngram-map-k4v, ngram-mod).
    #[arg(long, default_value_t = 12)]
    spec_ngram_size_n: usize,
    /// N-gram draft window length in tokens (for ngram-simple, ngram-map-k, ngram-map-k4v).
    #[arg(long, default_value_t = 48)]
    spec_ngram_size_m: usize,
    /// Minimum hit count before drafting (for ngram-map-k, ngram-map-k4v).
    #[arg(long, default_value_t = 1)]
    spec_ngram_min_hits: u16,
    /// Static lookup cache file (llama.cpp binary ngram cache or UTF-8 text scaffold corpus).
    #[arg(long)]
    lookup_cache_static: Option<PathBuf>,
    /// Dynamic lookup cache file loaded at startup and updated/saved across requests.
    #[arg(long)]
    lookup_cache_dynamic: Option<PathBuf>,
    /// Persistent disk cache file or directory for KV and recurrent prefix states (Warm Start across requests,
    /// model switches and restarts). A directory stores one `<model>-<hash>.stratapc` file per model; a non-existent
    /// directory path must end with `/`.
    #[arg(long, value_name = "PATH")]
    prompt_cache: Option<PathBuf>,
    /// Sampling temperature; 0 is greedy [default: the GGUF's `general.sampling.temp`, else 0].
    #[arg(long, value_parser = range(0.0, f32::MAX, false))]
    temp: Option<f32>,
    /// Sampling temperature while the model is inside `<think>` (unset: `--temp`). A request may override it.
    #[arg(long, value_parser = range(0.0, f32::MAX, false))]
    think_temp: Option<f32>,
    /// Sampling temperature after `</think>` (unset: `--temp`). A request may override it.
    #[arg(long, value_parser = range(0.0, f32::MAX, false))]
    answer_temp: Option<f32>,
    /// Sample only from the K most likely tokens (0 = all) [default: the GGUF's `general.sampling.top_k`, else 0].
    #[arg(long)]
    top_k: Option<usize>,
    /// Top-p [default: the GGUF's `general.sampling.top_p`, else 1].
    #[arg(long, value_parser = range(0.0, 1.0, true))]
    top_p: Option<f32>,
    /// Drop the tokens whose probability is below this times the best one's (llama.cpp min-p; 0 = off)
    /// [default: the GGUF's `general.sampling.min_p`, else 0].
    #[arg(long, value_parser = range(0.0, 1.0, false))]
    min_p: Option<f32>,
    /// Default presence penalty (OpenAI `presence_penalty`); needs --temp > 0. Qwen recommends 1.5 against loops.
    #[arg(long, default_value_t = 0.0, value_parser = range(-2.0, 2.0, false), allow_negative_numbers = true)]
    presence_penalty: f32,
    /// Default frequency penalty (OpenAI `frequency_penalty`); needs --temp > 0.
    #[arg(long, default_value_t = 0.0, value_parser = range(-2.0, 2.0, false), allow_negative_numbers = true)]
    frequency_penalty: f32,
    /// Repeat penalty (llama.cpp `repeat_penalty`; 1 = off, 1.1 is a usual value) on the tokens among the last
    /// --penalty-last-n of the reply. Needs --temp > 0 [default: the GGUF's `general.sampling.penalty_repeat`, else 1].
    #[arg(long, value_parser = range(0.0, 5.0, true))]
    repeat_penalty: Option<f32>,
    /// How many of the reply's last tokens the repeat, presence and frequency penalties look at (0 = off, -1 = the whole reply)
    /// [default: the GGUF's `general.sampling.penalty_last_n`, else 64].
    #[arg(long, allow_negative_numbers = true)]
    penalty_last_n: Option<i32>,
    /// DRY multiplier (0 = off; 0.8 is the usual value): penalizes a token that would repeat a sequence the reply
    /// already wrote, more the longer the repeat. Stops paragraph loops that a presence penalty does not. Needs --temp > 0.
    #[arg(long, default_value_t = 0.0, value_parser = range(0.0, 5.0, false))]
    dry_multiplier: f32,
    #[arg(long, default_value_t = 1.75, value_parser = range(1.0, 4.0, true))]
    dry_base: f32,
    /// Repeats up to this many tokens long are free.
    #[arg(long, default_value_t = 2)]
    dry_allowed_length: usize,
    /// Random seed for sampling [default: from the clock].
    #[arg(long)]
    seed: Option<u64>,
    /// `serve`: ignore the sampling fields of requests (temperature, top_k, top_p, min_p, the penalties, DRY), so the
    /// flags above hold for clients that send their own and cannot be told not to.
    #[arg(long)]
    force_sampling: bool,
    /// CPU threads for expert work [default: calibrated, else physical cores with --gpu or --fast-cpu (Linux, Windows, macOS), else all logical cores].
    #[arg(long)]
    threads: Option<usize>,
    /// Match llama.cpp's CPU numerics on the GPU (q8_K activations, f32 prefill attention, f16 decode attention
    /// accumulator) for parity runs; attention gets much slower.
    #[arg(long)]
    llama_numerics: bool,
    /// Enable verbose developer output.
    #[arg(long)]
    verbose: bool,
    /// Place experts in layer order and never move them, ignoring and keeping the routing profile, so parity runs
    /// repeat exactly.
    #[arg(long)]
    fixed_experts: bool,
    /// Decode faster on a card that holds few experts by not running some of them: an expert outside VRAM that a token
    /// ranks at R or lower among its picks (0-based, by routed weight; in a verify window, every token that picked
    /// it) is neither read nor computed, and its weight is dropped. Experts in VRAM and prompts are unchanged, but the
    /// answers differ from the model's (PolyStrata's route tail skip). 0 is off; main engine and Inkling 2 (there not
    /// with `--fixed-experts`), not with `--parallel`.
    #[arg(long, default_value_t = 0, value_name = "R")]
    tail_skip: usize,
    /// Qwen3.8 Flash-Next: the GGUF that holds the n-gram table (`per_layer_token_embd`), for a model file without it
    /// (`-noPLE`) or to use another quant of the table. Without it, a model with no table takes the one file next to
    /// it whose name has "PLE" in it (`STRATA_PLE`). Also the shard of a split model that is in another folder. With
    /// a table from `--ple`, one missing shard of a split model (the one that held the old table) is skipped.
    #[arg(long)]
    ple: Option<PathBuf>,
    /// Where the rows of the n-gram table (Qwen4's last shard, Qwen3.8 Flash-Next's `--ple`) are read from. `ram`: the
    /// table is read into the page cache in the background at load (when the model and the table fit in RAM with 4 GB
    /// to spare) and rows come from there. `disk`: every row is read from the drive with O_DIRECT, so the table takes no
    /// RAM and leaves it to other programs, for slower decoding (Linux only, elsewhere rows go through the page cache).
    /// `auto`: the page cache keeps what fits (O_DIRECT on ZFS when the model does not fit in RAM). Without the flag
    /// `STRATA_DIRECT_ROWS` and `STRATA_PRELOAD_PLE` decide.
    #[arg(long, value_name = "auto|ram|disk", value_parser = ["auto", "ram", "disk"])]
    ple_rows: Option<String>,
    /// Host RAM left free for the OS, in MB. The cap is `total RAM - margin` and bounds memory the process owns
    /// (baked tensors, LoRA factors, `--cache-ram`); the mmapped model is evictable page cache and is not counted.
    #[arg(long, default_value_t = 512)]
    ram_margin: usize,
    /// Absolute host RAM cap in MB; overrides `--ram-margin`. 0 uses the margin.
    #[arg(long, default_value_t = 0)]
    max_ram: usize,
    /// Host memory in MB for conversation states that a request with another history replaced (GPU): a later request
    /// that continues one of them takes it back instead of prefilling it again. 0 keeps none.
    #[arg(long, default_value_t = 4096)]
    cache_ram: usize,
    /// GGUF LoRA adapter(s) to apply at runtime as "path:scale" (repeatable; CPU and GPU).
    #[arg(long, value_name = "PATH:SCALE", action = clap::ArgAction::Append)]
    lora: Vec<String>,
    /// GGUF control vector(s) to apply on the residual stream at runtime (scale 1.0; repeatable).
    #[cfg(feature = "cvec")]
    #[arg(long = "control-vector", value_name = "FILE", action = clap::ArgAction::Append)]
    control_vector: Vec<String>,
    /// Scaled GGUF control vector(s) as "FILE:SCALE" (repeatable or comma-separated).
    #[cfg(feature = "cvec")]
    #[arg(long = "control-vector-scaled", value_name = "FILE:SCALE", action = clap::ArgAction::Append)]
    control_vector_scaled: Vec<String>,
    /// Inclusive layer range `FIRST LAST` for `--control-vector*` (default: 1 .. last layer).
    #[cfg(feature = "cvec")]
    #[arg(long = "control-vector-layer-range", num_args = 2, value_names = ["FIRST", "LAST"])]
    control_vector_layer_range: Vec<usize>,
    /// How `--control-vector*` modifies the residual stream: `add` (llama.cpp default) or `project`.
    #[cfg(feature = "cvec")]
    #[arg(long = "cvec-mode", default_value = "add", value_parser = rusting_strata::cvec::parse_cvec_mode)]
    cvec_mode: rusting_strata::cvec::CvecMode,
    /// Direction source per layer for `--control-vector*`: `per-layer` or `single:<layer>`.
    #[cfg(feature = "cvec")]
    #[arg(long = "cvec-dir", default_value = "per-layer", value_parser = rusting_strata::cvec::parse_cvec_dir)]
    cvec_dir: rusting_strata::cvec::CvecDir,
    /// Load `--control-vector*` in the OFF state at startup (requests or `/api/cvec` can enable it at runtime).
    #[cfg(feature = "cvec")]
    #[arg(long = "cvec-off")]
    cvec_off: bool,
    /// Keep the think block of earlier replies in the prompt (Qwen3.5/3.6 templates' `preserve_thinking`; a request
    /// can set it in `chat_template_kwargs`). The template drops it from replies before the last user message, so
    /// each new user message changes the earlier text and the whole conversation is prefilled again; with this, a
    /// coding agent's long history stays cached across user messages. `--preserve-thinking false` follows the
    /// template's default.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    preserve_thinking: bool,
    /// Think before answering in chat and serve, and in generate for SparkV1.1.
    /// Enabled by default. Use --think false to disable.
    /// A request's chat_template_kwargs.enable_thinking overrides this in serve.
    #[arg(long = "think", default_value_t = true, action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    think_default: bool,
    #[arg(skip)]
    spark_think_prefix: Option<String>,
    /// Render prompts with the model's own `tokenizer.chat_template` (llama.cpp's `--jinja`) instead of the
    /// built-in renderer. Off by default. `serve` also exposes `POST /apply-template`, which always renders the
    /// selected Jinja source (`--chat-template` / `--chat-template-file` when set, else the GGUF template), with or
    /// without this flag. Reply parsing is separate: the parser comes from the GGUF (`Template::detect`), so `<tool_call>`
    /// XML is only one of several formats and neither this flag nor the file flags selects it. Upstream's `--jinja`.
    #[arg(long)]
    jinja: bool,
    /// A Jinja chat template file to build the prompt with instead of the model's (chat and `serve`), as llama.cpp's
    /// `--chat-template-file`. Tool calls and thinking still follow the model's own format. Upstream's name.
    #[arg(long, value_name = "FILE")]
    chat_template: Option<PathBuf>,
    /// The fork's alias of `--chat-template`: reads the Jinja template from this file instead of the GGUF's
    /// `tokenizer.chat_template`; implies `--jinja` and is also served from `/apply-template`.
    #[arg(long, value_name = "PATH")]
    chat_template_file: Option<PathBuf>,
    /// Cap tokens inside `<think>` in `chat` and `serve`, then insert the template’s closing `</think>` tag (0 = unlimited). A request's `thinking_budget` overrides it.
    #[arg(long, default_value_t = 0)]
    thinking_budget: usize,
    /// `serve`: the reasoning effort of a request that names none, as its `reasoning_effort`: none, off, minimal,
    /// low, medium, high, xhigh, max, or a number from 0 to 0.99 (Inkling 2). A request's own value wins. `chat` of
    /// NemoChonk Nano reads it too.
    #[arg(long, value_parser = parse_effort)]
    reasoning_effort: Option<String>,
    /// KV cache format (GPU): f16, q8 (q8_0, half KV memory), q5 (5-bit codes), q4 (q4_0, quarter KV memory), q2
    /// (2-bit affine, 5.3x smaller KV memory for 512k-1M ctx; numerics differ from f16), or the TurboQuant types
    /// turbo4, turbo3, turbo2. A "K-V" pair like f16-q8 sets the two cache types independently.
    #[arg(long, default_value = "f16", value_parser = parse_kv_arg)]
    kv: String,
    /// K cache type; overrides the K half of `--kv`. Supported: f16, q8, q5, q4, q2, turbo4, turbo3, turbo2.
    #[arg(long, value_parser = ["f16", "q8", "q5", "q4", "q2", "turbo4", "turbo3", "turbo2"])]
    k: Option<String>,
    /// V cache type; overrides the V half of `--kv`. Supported: f16, q8, q5, q4, q2, turbo4, turbo3, turbo2.
    #[arg(long, value_parser = ["f16", "q8", "q5", "q4", "q2", "turbo4", "turbo3", "turbo2"])]
    v: Option<String>,
    /// KV cache in host RAM: `all` for every attention layer, or N for the layers from block N on (counted from 0).
    /// The VRAM it frees holds expert slots (docs/USAGE.md, "KV cache in host RAM"). Overrides `STRATA_KV_HOST`.
    #[arg(long, value_name = "all|N", value_parser = parse_kv_host)]
    kv_host: Option<String>,
    /// GPU backend: cuda, vulkan or hip [default: cuda if it loads, else vulkan].
    #[arg(long)]
    backend: Option<String>,
    /// GPU index, or several separated by commas (such as 0,1) to split the layers over those GPUs in proportion to
    /// their free VRAM.
    #[arg(long, default_value = "0", value_delimiter = ',')]
    device: Vec<usize>,
    /// Share of the layers per device of a `--device 0,1` split, in `--device` order (such as 30,70 to give a card
    /// on a slow PCIe link fewer layers) [default: in proportion to free VRAM].
    #[arg(long)]
    split: Option<String>,
    /// Run the first layers on RustingStrata workers at HOST:PORT (see docs/RPC.md).
    #[arg(long, value_delimiter = ',')]
    rpc: Vec<String>,
    /// Prompts shorter than this skip the batched prefill [default: from `strata calibrate`, else 32].
    #[arg(long)]
    short: Option<usize>,
    /// Run on the CPU when no GPU backend opens (the bare `strata` launch).
    #[arg(skip)]
    cpu_fallback: bool,
    /// Sequences in GPU memory at once (`serve --parallel`).
    #[arg(skip)]
    parallel: usize,
    /// `serve --parallel`: `--ctx` is the total token budget shared by the slots instead of per slot.
    #[arg(skip)]
    kv_unified: bool,
    /// `mtp_model` was found next to the model, not given: drafts stay at the calibrated count, else 0.
    #[arg(skip)]
    mtp_auto: bool,
    /// Multimodal projector (mmproj) GGUF used by `--image` (default: an `mmproj*.gguf` next to the model; `none`
    /// loads no projector).
    #[arg(long)]
    mmproj: Option<PathBuf>,
    /// `serve`: the projector and n-gram table the page chose for a model, by model file (`Engine::set_aux`).
    #[arg(skip)]
    aux: BTreeMap<PathBuf, (Option<PathBuf>, Option<PathBuf>)>,
    /// The sampling values the loaded GGUF's `general.sampling.*` supplied (`Sampling`, set before its sampler is
    /// built); empty for a model that has none or a command with no GGUF.
    #[arg(skip)]
    sampling: rusting_strata::sampling::Sampling,
}

/// Resolve the independent K and V cache types. `--kv` supplies both unless `--k`/`--v` override a half.
fn parse_kv_arg(s: &str) -> Result<String, String> {
    let valid = |x: &str| matches!(x, "f16" | "q8" | "q5" | "q4" | "q2" | "turbo4" | "turbo3" | "turbo2" | "4" | "3" | "2");
    if valid(s) || s.split_once('-').is_some_and(|(a, b)| valid(a) && valid(b)) { Ok(s.to_string()) }
    else { Err(format!("unsupported --kv {s} (f16, q8, q5, q4, q2, turbo4/3/2 or a pair like f16-q8)")) }
}

fn parse_kv_host(s: &str) -> Result<String, String> {
    if s == "all" || s.parse::<usize>().is_ok() { Ok(s.to_string()) }
    else { Err(format!("--kv-host must be `all` or a block number from 0, not {s}")) }
}

#[cfg(test)]
mod kv_host_tests {
    use super::parse_kv_host;
    #[test]
    fn kv_host_switches_back_to_the_environment() {
        use rusting_strata::host_attn::{on_host, set_kv_host};
        let before = on_host(0);
        set_kv_host(Some("all"));
        assert!(on_host(0));
        set_kv_host(Some("2"));
        assert!(!on_host(1) && on_host(2));
        set_kv_host(None);
        assert_eq!(on_host(0), before);
    }

    #[test]
    fn kv_host_values() {
        assert_eq!(parse_kv_host("all"), Ok("all".into()));
        assert_eq!(parse_kv_host("0"), Ok("0".into()));
        assert!(parse_kv_host("ALL").is_err());
        assert!(parse_kv_host("-1").is_err());
    }
}

fn effective_kv(kv: &str, k: Option<&str>, v: Option<&str>) -> anyhow::Result<(String, String)> {
    let valid = |s: &str| matches!(s, "f16" | "q8" | "q5" | "q4" | "q2" | "turbo4" | "turbo3" | "turbo2");
    fn canon(s: &str) -> &str { match s { "4" => "turbo4", "3" => "turbo3", "2" => "turbo2", other => other } }
    let base = match kv {
        // "a-b" is a K/V pair, validated side by side below: "f16-q8", the legacy "turbo4-3" (short V names).
        s => match s.split_once('-') { Some((a, b)) => (canon(a), canon(b)), None => (canon(s), canon(s)) },
    };
    let (k, v) = match (k, v) {
        (None, None) => base,
        (Some(k), None) => (k, base.1),
        (None, Some(v)) => (base.0, v),
        (Some(k), Some(v)) => (k, v),
    };
    anyhow::ensure!(valid(k) && valid(v), "unsupported KV combination K={k}, V={v}");
    Ok((k.to_string(), v.to_string()))
}

/// Publish the resolved types to both backends. `STRATA_KV_K`/`STRATA_KV_V` are independent; `STRATA_KV` is
/// kept as a symmetric-only alias for code paths that have not been split yet (serve/Vulkan).
fn set_kv_env(k: &str, v: &str) {
    unsafe {
        std::env::set_var("STRATA_KV_K", k);
        std::env::set_var("STRATA_KV_V", v);
        if k == v { std::env::set_var("STRATA_KV", k); }
        else { std::env::remove_var("STRATA_KV"); }
        if k == "q8" || v == "q8" { std::env::set_var("STRATA_KV_Q8", "1"); }
        else { std::env::remove_var("STRATA_KV_Q8"); }
    }
}

fn set_kv_env_for(kv: &str, k: Option<&str>, v: Option<&str>) -> anyhow::Result<()> {
    let (k, v) = effective_kv(kv, k, v)?;
    set_kv_env(&k, &v);
    Ok(())
}

/// Flags of the other commands that `calibrate` hands to every measurement, so it tunes the run that is used later.
#[derive(clap::Args, Clone, Debug, Default)]
struct CalibSetup {
    /// K cache type, as `--k` of the other commands.
    #[arg(long, value_parser = ["f16", "q8", "q4", "q5", "q2", "turbo4", "turbo3", "turbo2"])]
    k: Option<String>,
    /// V cache type, as `--v` of the other commands.
    #[arg(long, value_parser = ["f16", "q8", "q4", "q5", "q2", "turbo4", "turbo3", "turbo2"])]
    v: Option<String>,
    /// Place the KV cache in host RAM for all layers or from block N on.
    #[arg(long, value_name = "all|N", value_parser = parse_kv_host)]
    kv_host: Option<String>,
    /// The GGUF with the n-gram table, or the shard that is in another folder, as `--ple` of the other commands.
    #[arg(long)]
    ple: Option<PathBuf>,
    /// Where the n-gram table's rows are read from, as `--ple-rows` of the other commands.
    #[arg(long, value_name = "auto|ram|disk", value_parser = ["auto", "ram", "disk"])]
    ple_rows: Option<String>,
    /// CPU threads for expert work, as `--threads` of the other commands.
    #[arg(long)]
    threads: Option<usize>,
    /// As `--cache-ram` of the other commands, in MB.
    #[arg(long)]
    cache_ram: Option<usize>,
    /// As `--ram-margin` of the other commands, in MB.
    #[arg(long)]
    ram_margin: Option<usize>,
    /// As `--max-ram` of the other commands, in MB.
    #[arg(long)]
    max_ram: Option<usize>,
    /// As `--arena` of the other commands.
    #[arg(long)]
    arena: bool,
    /// As `--pin` of the other commands.
    #[arg(long)]
    pin: bool,
    /// As `--prefill-cpu` of the other commands.
    #[arg(long)]
    prefill_cpu: bool,
    /// As `--cpu-frac` of the other commands.
    #[arg(long, value_parser = parse_cpu_frac)]
    cpu_frac: Option<f64>,
    /// As `--host-share` of the other commands.
    #[arg(long, value_name = "N", value_parser = parse_host_share)]
    host_share: Option<i32>,
}

impl CalibSetup {
    /// The flags as `bench` takes them. `--ple` is not here: the measurements inherit `STRATA_PLE`.
    fn args(&self) -> Vec<String> {
        let mut a = vec![];
        let mut val = |flag: &str, v: Option<String>| if let Some(v) = v { a.extend([flag.to_string(), v]); };
        val("--k", self.k.clone());
        val("--v", self.v.clone());
        val("--kv-host", self.kv_host.clone());
        val("--ple-rows", self.ple_rows.clone());
        val("--threads", self.threads.map(|n| n.to_string()));
        val("--cache-ram", self.cache_ram.map(|n| n.to_string()));
        val("--ram-margin", self.ram_margin.map(|n| n.to_string()));
        val("--max-ram", self.max_ram.map(|n| n.to_string()));
        val("--cpu-frac", self.cpu_frac.map(|n| n.to_string()));
        val("--host-share", self.host_share.map(|n| n.to_string()));
        for (flag, on) in [("--arena", self.arena), ("--pin", self.pin), ("--prefill-cpu", self.prefill_cpu)] {
            if on { a.push(flag.to_string()); }
        }
        a
    }
}

/// `serve` options for a server that other people use (docs/HOSTING.md).
#[derive(clap::Args, Clone, Debug)]
struct Hosting {
    /// File of customer keys, one `name key` pair a line (`#` comments). These keys reach only the chat APIs and
    /// the model list, and each key's cached conversations are kept apart from the others'. `--api-key` stays
    /// the admin key for every route. A changed file is read again before the next request.
    #[arg(long)]
    api_keys: Option<PathBuf>,
    /// Append one JSON line per chat request (time, key name, token counts, timings, how it finished) to this file.
    #[arg(long)]
    usage_log: Option<PathBuf>,
    /// Open connections (being read, generated or queued, health checks included); more get `503` with `Retry-After`
    /// [default: no limit, requests wait in the queue].
    #[arg(long)]
    max_waiting: Option<usize>,
    /// Requests one customer key may have read, generated or queued at once; more get `429` with `Retry-After`
    /// [default: no limit besides `--max-waiting`].
    #[arg(long)]
    max_per_key: Option<usize>,
    /// Extra `Host` header names accepted by the chat page, model list and stats, comma-separated. Needed when the
    /// server is reached through a LAN name while bound to `0.0.0.0`. [default: $STRATA_ALLOWED_HOSTS]
    #[arg(long, value_delimiter = ',')]
    allowed_hosts: Vec<String>,
    /// Origins whose web pages may call the server from a browser (CORS), comma-separated, or `*` for any. The
    /// responses then carry `Access-Control-Allow-*` headers and a preflight `OPTIONS` gets `204` without a key; every
    /// other request still needs the key. [default: none, no CORS headers]
    #[arg(long, value_delimiter = ',', value_name = "ORIGIN")]
    cors_origin: Vec<String>,
    /// No chat page at `/`: it answers `404` like any unknown path (only the API is served).
    #[arg(long)]
    no_webui: bool,
    /// Most reply tokens a request may ask for (and the default when it asks for none) [default: what the context
    /// leaves].
    #[arg(long)]
    max_tokens: Option<usize>,
    /// Largest HTTP request body in MiB. Saved chats (`/api/chat`, 256 MiB) and sandbox files
    /// (`/api/sandbox/file`, 48 MiB) keep at least their own limits.
    #[arg(long, value_name = "MIB", default_value_t = serve::MAX_BODY >> 20)]
    max_body: usize,
    /// Requests answered at once (GPU): each gets its own slot of `--ctx` tokens of KV cache, and the
    /// slots that decode share each forward, up to 4 at a time. Between the chunks of a prompt's prefill the others
    /// decode for as long as the chunk took (a smaller `--chunk` gives shorter pauses). MTP drafting is off.
    #[arg(long, default_value_t = 1)]
    parallel: usize,
    /// Share one `--ctx` token budget across the `--parallel` slots instead of allocating `ctx` per slot. A slot
    /// can grow past its base share and reclaim the KV of idle slots, up to the total.
    #[arg(long)]
    kv_unified: bool,
    /// Directory for explicit per-slot state files (`GET /slots`, `POST /slots/{id}?action=save|restore|erase`).
    /// Without it those endpoints answer 501. Files contain plaintext KV: treat the directory as sensitive.
    #[arg(long, value_name = "DIR")]
    slot_save_path: Option<PathBuf>,
    /// Enable the disk-backed conversation archive in this directory (`GET /slots/archive`). Idle slots are saved
    /// here automatically and restored when a later prompt continues them. Files contain plaintext KV and token
    /// history: this is opt-in, and the directory must differ from `--slot-save-path`.
    #[arg(long, value_name = "DIR")]
    slot_archive_dir: Option<PathBuf>,
    /// Logical size of the conversation archive, in GiB (1 << 30 bytes) [default: 50].
    #[arg(long, value_name = "N", default_value_t = 50)]
    slot_archive_gb: u64,
    /// Do not archive a slot whose history is shorter than this many tokens [default: 256].
    #[arg(long, value_name = "N", default_value_t = 256)]
    slot_archive_min_tokens: usize,
    /// Do not write a new archive entry unless the conversation grew by at least this many tokens since the
    /// longest archived prefix [default: 16384].
    #[arg(long, value_name = "N", default_value_t = 16384)]
    slot_archive_min_delta: usize,
    /// Archive entries kept per conversation lineage [default: 1].
    #[arg(long, value_name = "N", default_value_t = 1)]
    slot_archive_versions: usize,
    /// Delete archived conversations unused for this long. Units are `d`, `h`, `m` or `s` (a plain number is
    /// seconds), for example `30d` or `12h`; `0` disables the TTL [default: 0, off]. Pinned entries never expire,
    /// and the TTL is applied by GC and by a new checkpoint, not on a timer.
    #[arg(long, value_name = "DURATION", default_value = "0")]
    slot_archive_ttl: String,
    /// Archive quota per conversation owner, in GiB (0 = off) [default: 0]. At a checkpoint the owner's least
    /// recently used entries are evicted first; another owner's entries are never touched. 25% of the global
    /// budget (or 20 GiB) is a sensible value on a shared server.
    #[arg(long, value_name = "N", default_value_t = 0)]
    slot_archive_per_key_gb: u64,
    /// Cap on the bytes an admin may pin, in GiB [default: 10% of `--slot-archive-gb`; `0` = no cap]. The pin cap
    /// is a safety valve, not a target: a pin route that would exceed it answers 409.
    #[arg(long, value_name = "N")]
    slot_archive_pin_gb: Option<u64>,
    /// Checkpoint every non-empty resident slot into the conversation archive on a graceful stop (SIGTERM), most
    /// recently used first, before the model is freed. Off by default: the extra writes delay a restart. The deadline
    /// is admission-only: it is checked before each save, and a save already running or the accepted-request drain
    /// before this phase can overrun it. The server never calls `process::exit` in this path: drain, checkpoint and
    /// summary run to completion. `systemd`'s `TimeoutStopSec` is the only hard stop (the installed units use 300 s)
    /// and must allow `max_drain + deadline + largest_save_commit + expert_profile_save (about 3 s) + margin`; too
    /// small and systemd sends `SIGKILL` mid-save, losing the summary. The drain has no fixed limit: every request
    /// accepted before SIGTERM is answered, so measure it from your traffic. `TimeoutStopSec=60s` assumes a short
    /// drain (~20 s), the default 30 s deadline and a ~2 s save; for 10 GB states, a slow disk or a longer drain, use
    /// the formula instead.
    #[arg(long)]
    slot_archive_on_shutdown: bool,
    /// Admission deadline for `--slot-archive-on-shutdown`, for example `30s` or `2m`. Units are `d`, `h`, `m` or `s`
    /// (a plain number is seconds). Checked before each slot: an admitted save is not interrupted by the server and
    /// may finish after the deadline (the overrun is logged and reported in the summary, naming the slot); later slots
    /// are logged and skipped. Only systemd `SIGKILL` from an undersized `TimeoutStopSec` can cut a save [default: 30s].
    #[arg(long, value_name = "DURATION", default_value = "30s")]
    slot_archive_shutdown_timeout: String,
    /// Run archive GC (TTL, quota, unusable entries, orphan segments) this often while the archive is enabled, for
    /// example `5m` or `1h`; `0` disables the timer [default: 5m]. Units are `d`, `h`, `m` or `s` (a plain number is
    /// seconds). `POST /slots/archive/gc` stays available either way.
    #[arg(long, value_name = "DURATION", default_value = "5m")]
    slot_archive_gc_interval: String,
    /// Free the model (its VRAM and its memory in this process) after this many seconds without a chat request. The
    /// next chat request loads it again, with the same options, and is answered after the load.
    #[arg(long, value_name = "SECONDS")]
    auto_unload: Option<u64>,
    /// The model name in `/v1/models` and in the replies, whatever file is loaded [default: the file name]. Clients
    /// configured for this name keep working when another model is loaded.
    #[arg(long)]
    alias: Option<String>,
}

enum TextModel<'a> {
    Standard(Model<'a>),
    Spark(&'a Gguf),
}

impl TextModel<'_> {
    fn vocab(&self) -> usize {
        match self { Self::Standard(m) => m.cfg.n_vocab, Self::Spark(g) => spark::vocab(g) }
    }
}

/// `Own`: a model outside the main engine (`config::OWN_ARCHS`). Its chat answers a request whole, so the token
/// methods below do not apply to it.
enum Runner<'a> {
    Spark(Box<spark::Spark<'a>>),
    Cpu(&'a Model<'a>, State), Gpu(Box<GpuModel<'a>>), Slot(Client), Own(serve::Own<'a>),
    /// Test-only runner that returns logits forcing a fixed token sequence, so `decode` can be exercised on the CPU
    /// without a model or a GPU. The logit of the scripted token is far above the rest, so even with penalties every
    /// step is deterministic.
    #[cfg(test)]
    Scripted { tokens: Vec<u32>, at: usize },
}

/// Logits with `want` far above every other entry of a small fixed vocabulary, for the scripted test runner.
#[cfg(test)]
fn forced_logits(tokens: &[u32], want: u32) -> Vec<f32> {
    let size = tokens.iter().copied().chain([want]).max().unwrap_or(0) as usize + 1;
    let mut l = vec![-50.0f32; size];
    l[want as usize] = 50.0;
    l
}

impl Runner<'_> {
    fn step(&mut self, t: u32) -> anyhow::Result<Vec<f32>> {
        match self {
            Runner::Spark(m) => m.prefill(&[t]),
            Runner::Cpu(m, st) => Ok(m.step(st, t)),
            Runner::Gpu(g) => g.step(t),
            Runner::Slot(c) => Ok(c.step(t, true)?.1),
            Runner::Own(_) => anyhow::bail!("step on a model outside the main engine"),
            #[cfg(test)]
            Runner::Scripted { tokens, at } => {
                // `decode` picks `next` from the logits it already holds, then steps it to get the logits for the
                // *following* pick. So the first `step` must hand back the second scripted token.
                *at += 1;
                let want = tokens.get(*at).copied().or_else(|| tokens.last().copied()).context("empty script")?;
                Ok(forced_logits(tokens, want))
            }
        }
    }
    /// Feed a prompt; returns the logits after its last token.
    fn prefill(&mut self, ts: &[u32]) -> anyhow::Result<Vec<f32>> {
        match self {
            Runner::Spark(m) => m.prefill_with(ts, term::prefilled),
            Runner::Cpu(m, st) => Ok(m.prefill(st, ts, &mut term::prefilled)),
            Runner::Gpu(g) => g.prefill(ts),
            Runner::Slot(_) | Runner::Own(_) => anyhow::bail!("prefill on a slot or a model outside the main engine"),
            #[cfg(test)]
            Runner::Scripted { .. } => anyhow::bail!("prefill on a scripted test runner"),
        }
    }
    /// Feed a chat prompt as a fresh sequence, reusing the earlier request's state for the shared message history
    /// (GPU; `h` is the prompt without the assistant header, `system` its system and tools block, kept for
    /// later requests that rewrite the history). Returns the logits and the number of tokens reused.
    /// `ids`, `h`, `s`: the prompt, the history and the system block, tokenized.
    fn chat(&mut self, ids: Vec<u32>, h: &[u32], s: &[u32], live: &mut term::Live, effort: Option<&'static str>) -> anyhow::Result<(Vec<u32>, Vec<f32>, usize)> {
        let keep = if ids.starts_with(h) { h.len() } else {
            let at = ids.iter().zip(h).position(|(a, b)| a != b).unwrap_or(ids.len().min(h.len()));
            crate::detail!("chat: no history prefix ({} prompt ids, {} history ids, first difference at {at}): nothing is reused or saved", ids.len(), h.len());
            0
        };
        let sys = if ids.starts_with(s) && s.len() <= keep { s.len() } else {
            if keep > 0 { crate::detail!("chat: no system prefix ({} system ids, {keep} history ids)", s.len()); }
            0
        };
        live.prefill_total(ids.len().saturating_sub(keep));
        live.prefill_cached(keep);
        let (logits, reused) = match self {
            Runner::Spark(m) => {
                let reused = m.reuse_prefix(&ids);
                term::reused(reused);
                (m.prefill_with(&ids[reused..], term::prefilled)?, reused)
            }
            Runner::Gpu(g) => g.prefill_cached(&ids, sys, keep)?,
            Runner::Slot(c) => c.chat(&ids, sys, keep, effort)?,
            _ => { self.reset()?; term::reused(0); (self.prefill(&ids)?, 0) }
        };
        live.prefill_cached(reused);
        detail!("prompt cache: {reused} of {} tokens reused, history {keep}", ids.len());
        Ok((ids, logits, reused))
    }
    /// Feed a prompt that contains image embeddings as a fresh sequence; on the GPU it reuses the earlier request's
    /// state as `chat` does, by `p`'s rows and each image's hash (`hashes`), and keeps the state after `keep` rows.
    /// Returns the logits and the rows reused.
    fn chat_image(&mut self, p: &vision::Prompt, embs: &[Vec<Vec<f32>>], hashes: &[u64], sys: usize, keep: usize, live: &mut term::Live) -> anyhow::Result<(Vec<f32>, usize)> {
        live.prefill_total(p.ids.len());
        let (logits, reused) = match self {
            Runner::Spark(_) => anyhow::bail!("Spark V1 is text only"),
            Runner::Cpu(m, st) => { *st = State::new(&m.cfg); Ok((vision::feed_prompt(m, st, p, embs)?, 0)) }
            Runner::Gpu(g) => g.prefill_image_cached_with(p, embs, hashes, sys, keep, &mut |_| Ok(())),
            Runner::Slot(c) => c.chat_image(p, embs, hashes, sys, keep),
            Runner::Own(_) => anyhow::bail!("image input on a model outside the main engine"),
            #[cfg(test)]
            Runner::Scripted { .. } => anyhow::bail!("image input on a scripted test runner"),
        }?;
        live.prefill_cached(reused);
        Ok((logits, reused))
    }
    /// Number of prefix rows `chat_image` would reuse for `keys` and `keep`, without mutating GPU state (scoring a
    /// parked match advances its prompt-cache recency).
    fn cached_image_prefix(&mut self, keys: &[u32], keep: usize) -> usize {
        match self {
            Runner::Gpu(g) => g.cached_image_prefix(keys, keep),
            _ => 0,
        }
    }
    /// Temporarily ensure GPU 0 has at least `need` bytes of VRAM free while `f` runs.
    fn with_vram_room<T>(&mut self, need: usize, f: impl FnOnce() -> anyhow::Result<T>) -> anyhow::Result<T> {
        match self {
            Runner::Gpu(g) => g.with_vram_room(need, f),
            _ => f(),
        }
    }
    /// Forget the sequence so far.
    fn reset(&mut self) -> anyhow::Result<()> {
        match self {
            Runner::Spark(m) => { m.reset(); Ok(()) }
            Runner::Cpu(m, st) => { *st = State::new(&m.cfg); Ok(()) }
            Runner::Gpu(g) => g.reset(),
            Runner::Slot(_) | Runner::Own(_) => Ok(()),
            #[cfg(test)]
            Runner::Scripted { .. } => Ok(()),
        }
    }
    /// Seconds spent waiting on CPU experts so far (GPU only).
    fn cpu_secs(&self) -> f64 { if let Runner::Gpu(g) = self { g.parts().map(|p| p.cpu_time.as_secs_f64()).sum() } else { 0.0 } }
    /// Bytes of routed-expert weights one decode token reads from the cache (0 without an expert cache).
    fn expert_bytes_per_token(&self) -> usize {
        if let Runner::Gpu(g) = self { g.parts().map(|p| p.expert_bytes_per_token()).sum() } else { 0 }
    }
    /// Split model: seconds per part but the last (forward until its GPU is done, copy to the next part).
    fn split_secs(&self) -> Vec<(f64, f64)> {
        let Runner::Gpu(g) = self else { return vec![] };
        let mut v: Vec<_> = g.parts().map(|p| (p.split_time.0.as_secs_f64(), p.split_time.1.as_secs_f64())).collect();
        v.pop();
        v
    }
    /// Backend name of the first part (`"cpu"` on the CPU, `"slot"` for a serve slot).
    fn backend_name(&self) -> &'static str {
        match self {
            Runner::Spark(m) if m.is_cuda() => "cuda",
            Runner::Cpu(..) | Runner::Spark(_) => "cpu",
            Runner::Gpu(g) => g.parts().next().map_or("cpu", |p| p.gpu.name()),
            Runner::Slot(_) => "slot",
            Runner::Own(_) => "own",
            #[cfg(test)]
            Runner::Scripted { .. } => "scripted",
        }
    }
    /// Expert-cache counters summed over the parts, for `finish()` and the benchmark JSON (`None` off the GPU).
    fn expert_stats(&self) -> Option<ExpertStats> {
        let Runner::Gpu(g) = self else { return None };
        let sum = |f: &dyn Fn(&GpuModel) -> usize| g.parts().map(f).sum::<usize>();
        let parts: Vec<_> = g.parts().collect();
        let cached: Vec<_> = parts.iter().filter(|p| p.cache.is_some()).collect();
        Some(ExpertStats {
            hits: sum(&|p| p.hits),
            misses: sum(&|p| p.misses),
            swaps: sum(&|p| p.cache.as_ref().map_or(0, |c| c.swaps)),
            resident: sum(&|p| p.cache.as_ref().map_or(0, |c| c.resident_count())),
            total: sum(&|p| p.cache.as_ref().map_or(0, |c| c.total_experts())),
            bytes_per_token: sum(&|p| p.expert_bytes_per_token()),
            cached: !cached.is_empty(),
            all_fast: cached.iter().all(|p| p.expert_fast_path()),
        })
    }
    /// The same counters, but only when an expert cache exists (the benchmark record's top-level `expert`).
    fn expert_summary(&self) -> Option<ExpertStats> {
        self.expert_stats().filter(|s| s.cached)
    }
    fn finish(&mut self) -> anyhow::Result<()> {
        let st = self.expert_stats();
        if let Runner::Gpu(g) = self {
            let sum = |f: &dyn Fn(&GpuModel) -> usize| g.parts().map(f).sum::<usize>();
            let st = st.expect("Runner::Gpu has expert stats");
            if g.drafts.0 > 0 {
                term::quality(None, Some(g.drafts));
                let kind = gpu_draft_kind(g);
                say!("{kind} drafts accepted {}/{} ({:.1}%)", g.drafts.1, g.drafts.0, 100.0 * g.drafts.1 as f64 / g.drafts.0 as f64);
            }
            term::quality(Some((st.hits, st.misses)), None);
            if st.cached { say!("expert hit rate {:.1}% ({} misses), cache swaps {}", 100.0 * st.hits as f64 / (st.hits + st.misses).max(1) as f64, st.misses, st.swaps); }
            // With STRATA_VERBOSE a fully resident run prints a measured 0, not an absent line. `tokens` counts the
            // token forwards the worker could have been asked about.
            let tokens = sum(&|p| p.tokens);
            let busy: f64 = g.parts().map(|p| p.cpu_time.as_secs_f64()).sum();
            let stalls = sum(&|p| p.resumed.get());
            // Stalls are a problem the user can act on (see docs/AMD.md), so a run that had some says so.
            if stalls > 0 || term::verbose() { say!("worker busy {:.1} µs/token, worker stalls {stalls}", if tokens > 0 { 1e6 * busy / tokens as f64 } else { 0.0 }); }
            let mode = if !st.cached { "no expert cache".to_string() }
                else if st.all_fast { format!("fast path on, {}/{} experts resident", st.resident, st.total) }
                else { format!("fast path off, {}/{} experts resident", st.resident, st.total) };
            detail!("mailbox traffic: {} GPU writes, {} host routing reads ({mode})", sum(&|p| p.mailbox_writes.get()), sum(&|p| p.mailbox_reads.get()));
            if let Err(e) = g.sync_saved_to_prompt_cache() {
                say!("warning: could not save prompt cache: {e:#}");
            }
            for p in g.parts() { if let Some(c) = &p.cache { c.save_profile()?; } }
        }
        Ok(())
    }
}

fn gpu_draft_kind(g: &GpuModel) -> &'static str {
    let model = if g.has_dflash() {
        serve::DraftModel::DFlash
    } else if g.has_ext_draft() {
        serve::DraftModel::External
    } else {
        serve::DraftModel::Mtp
    };
    serve::draft_kind(model, serve::ngram_enabled(g.ngram.as_ref()))
}

/// Chunk variables an `own_calib` call set, with the value each had before it. `serve` loads several models in one
/// process; without restoring them, a model with no calibration runs with the previous model's chunk.
static CALIB_ENV: std::sync::Mutex<Vec<(&'static str, Option<std::ffi::OsString>)>> = std::sync::Mutex::new(Vec::new());

/// Undo the chunk variables set by the previous `own_calib` call, before a new model applies its own calibration.
fn restore_calib_env() {
    let saved = std::mem::take(&mut *CALIB_ENV.lock().unwrap_or_else(|e| e.into_inner()));
    for (key, old) in saved {
        // SAFETY: called before a model is loaded, before any thread of that model reads these variables.
        unsafe { match old { Some(v) => std::env::set_var(key, v), None => std::env::remove_var(key) } }
    }
}

fn parse_cpu_frac(value: &str) -> Result<f64, String> {
    value.parse().ok().filter(|v| (0.0..=1.0).contains(v))
        .ok_or_else(|| "CPU fraction must be between 0 and 1".into())
}

/// `--kv-unified` shares one budget across slots, so it needs more than one. Pure so the rule is testable without a
/// model or a server.
fn kv_unified_slots_ok(kv_unified: bool, parallel: usize) -> bool { !kv_unified || parallel > 1 }

#[cfg(test)]
mod kv_unified_chunk_tests {
    use super::{kv_unified_slots_ok, ChunkArg, Cli, Cmd};
    use clap::Parser;

    /// CPU-only: `--kv-unified` keeps `--parallel` above one, and more than one slot cannot hold the per-prompt
    /// dynamic arena, so `--chunk dynamic` falls back to a fixed chunk (the load says so). No behaviour change.
    #[test]
    fn kv_unified_keeps_multiple_slots_and_a_fixed_chunk() {
        assert!(!kv_unified_slots_ok(true, 1));
        for n in 2..=4 { assert!(kv_unified_slots_ok(true, n), "parallel {n}"); }
        assert!(kv_unified_slots_ok(false, 1));
        assert!(rusting_strata::gpu_model::GpuModel::dynamic_arena_slots_ok(1));
        for n in 2..=4 { assert!(!rusting_strata::gpu_model::GpuModel::dynamic_arena_slots_ok(n), "arena at {n} slots"); }
        let Some(Cmd::Serve { host, engine, .. }) = Cli::try_parse_from([
            "rustingstrata", "serve", "--kv-unified", "--parallel", "3", "--chunk", "dynamic",
        ]).unwrap().cmd else { panic!("serve expected") };
        assert!(host.kv_unified);
        assert_eq!(host.parallel, 3);
        assert_eq!(engine.chunk, Some(ChunkArg::Dynamic));
    }
}

/// `--reasoning-effort`: a level name, or Inkling 2's number from 0 to 0.99 (what a request may send).
fn parse_effort(value: &str) -> Result<String, String> {
    const NAMES: [&str; 8] = ["none", "off", "minimal", "low", "medium", "high", "xhigh", "max"];
    let v = value.trim();
    if NAMES.contains(&v) || v.parse::<f32>().is_ok_and(|n| (0.0..=0.99).contains(&n)) { return Ok(v.to_string()); }
    Err(format!("reasoning effort must be one of {} or a number from 0 to 0.99", NAMES.join(", ")))
}

fn parse_host_share(value: &str) -> Result<i32, String> {
    value.parse().ok().filter(|&n| n == 0 || n >= 2)
        .ok_or_else(|| "host share must be 0 or at least 2".into())
}

impl Engine {
    fn status_options(&self) -> anyhow::Result<(Duration, bool, bool)> {
        let interval = configured_status_interval(self.status_interval, std::env::var("STRATA_STATUS_INTERVAL").ok().as_deref(), self.pretty)?;
        Ok((interval, self.pretty, self.graph))
    }

    // Spark's template ignores enable_thinking. Apply the checkpoint's control
    // text to this turn before rendering, counting tokens or checking the cache.
    fn prepare_thinking(&self, msgs: &mut [Msg], requested: Option<bool>) -> bool {
        let think = requested.unwrap_or(self.think_default);
        if think && let Some(prefix) = &self.spark_think_prefix
            && let Some(user) = msgs.iter_mut().rev().find(|m| m.role == "user")
            && !user.content.starts_with(prefix) {
            user.content.insert_str(0, prefix);
        }
        think
    }

    fn open_model(&mut self, path: &Path) -> anyhow::Result<Gguf> {
        self.open_model_with_defer(path, false)
    }

    /// Whether `--arena` moves the experts of the model at `path` from the file to host memory the GPU copies from
    /// (`nemochonk::forward::expert_homes`): NemoChonk on a card whose backend has such memory.
    fn arena_moves(&self, path: &Path) -> bool {
        if !self.arena || std::env::var("STRATA_DS_GPU").as_deref() == Ok("0") || Gguf::arch(path).as_deref() != Some(rusting_strata::nemochonk::ARCH) { return false; }
        let kind = self.backend.clone().or_else(|| std::env::var("STRATA_DS_BACKEND").ok());
        self.device.first().and_then(|&d| backend::open(kind.as_deref(), d).ok()).is_some_and(|b| matches!(b.alloc_host_mapped(1 << 20), Ok(Some(_))))
    }

    fn open_model_with_defer(&mut self, path: &Path, defer_preload: bool) -> anyhow::Result<Gguf> {
        let g = Gguf::open_with_moe_options(path, rusting_strata::gguf::MoeOptions {
            arena: self.arena, arena_moves: self.arena_moves(path), pin: self.pin, prefill_cpu: self.prefill_cpu,
            cpu_frac: self.cpu_frac, host_share: self.host_share, no_fused: self.no_fused,
            defer_preload, ple_rows: self.ple_rows(),
        })?;
        self.spark_think_prefix = if spark::arch(&g) == spark::ARCH11 {
            Some(g.get("spark11.think_prefix")?.as_str().filter(|s| !s.is_empty())
                .context("invalid spark11.think_prefix")?.to_owned())
        } else { None };
        if spark::is(&g) {
            self.ctx = rusting_strata::ctx_limit(spark::default_ctx(&g));
            anyhow::ensure!(self.rpc.is_empty() && self.aux_model_path().is_none() && self.lora.is_empty()
                && self.mtp.unwrap_or(0) == 0, "Spark V1 does not support RPC, speculative decoding or LoRA");
            if self.gpu && spark::arch(&g) == spark::ARCH { say!("Spark V1 runs on CPU"); self.gpu = false; }
            if self.gpu {
                anyhow::ensure!(self.backend.as_deref().is_none_or(|b| b == "cuda") && self.device.len() <= 1, "SparkV1.1 supports a single CUDA device or CPU");
            }
            return Ok(g);
        }
        if !self.rpc.is_empty() && g.get("general.architecture").ok().and_then(|v| v.as_str()).is_some_and(|a| rusting_strata::config::OWN_ARCHS.contains(&a)) {
            anyhow::bail!("--rpc needs a Qwen-family model");
        }
        // A model without an MTP head takes the head file next to it, unless a draft file is given or `--mtp 0`.
        if self.gpu && self.aux_model_path().is_none() && self.mtp != Some(0) && !model_has_mtp(&g, false)
            && g.get("general.architecture").ok().and_then(|v| v.as_str()).is_some_and(|a| !rusting_strata::config::OWN_ARCHS.contains(&a))
            && let Some(p) = find_mtp_head(path, &g) {
            say!("MTP head: {}", p.display());
            self.mtp_model = Some(p);
            self.mtp_auto = true;
        }
        // PTQ1 repacking and tokenization can start Rayon before runner gets control.
        if self.fast_cpu && !self.gpu && g.get("general.architecture").ok().and_then(|v| v.as_str())
            .is_some_and(|arch| !rusting_strata::config::OWN_ARCHS.contains(&arch)) {
            let path_cal = calibration_path(path, "cuda", &self.device);
            let cal = read_calibration(path, &path_cal, "cuda", false);  // `runner` reads it again and says why it is ignored
            if let Some(n) = self.worker_threads(&cal, true) { global_pool(n); }
        }
        // `has_avx_vnni` caches the first read, so the calibration choice has to land before model load.
        self.apply_calibrated_avx_vnni(path);
        Ok(g)
    }

    fn worker_threads(&self, cal: &serde_json::Value, memory_bound: bool) -> Option<usize> {
        // `threads` 0 in a calibration file means unset.
        self.threads.or_else(|| cal["threads"].as_u64().map(|n| n as usize).filter(|&n| n > 0))
            .or_else(|| if memory_bound { physical_cores() } else { None })
    }

    /// The n-gram table for `model`: the page's choice for it, else `--ple` (a `--router` section's `ple`).
    fn ple_for(&self, model: &Path) -> Option<&Path> {
        self.aux.get(model).and_then(|a| a.1.as_deref()).or(self.ple.as_deref())
    }

    /// The projector for `model`: the page's choice for it, else `--mmproj`, else an `mmproj*.gguf` next to it, else
    /// the model itself when it embeds the vision tower; `none` gives none.
    fn mmproj_for(&self, model: &Path) -> Option<PathBuf> {
        match self.aux.get(model).and_then(|a| a.0.as_ref()).or(self.mmproj.as_ref()) {
            Some(p) if p.as_os_str() == "none" => None,
            Some(p) => Some(p.clone()),
            None => vision::find_sibling(model).or_else(|| vision::embedded(model)),
        }
    }

    /// Whether `--vram-margin` was given (or sent by `/api/load`). The floor and the reserves only apply then; a run
    /// without it keeps the 512 MB of slot margin and budgets it had before them.
    fn margin_given(&self) -> bool { !self.vram_margin.is_empty() }

    /// The `--vram-margin` value as the engine reads it: the 512 MB default when the flag was not given.
    fn margin_spec(&self) -> Vec<String> {
        if self.margin_given() { self.vram_margin.clone() } else { vec!["512".into()] }
    }

    /// Applies the calibration file's `avx_vnni` choice before the first kernel dispatch.
    ///
    /// A calibration child and an explicit `STRATA_NO_AVXVNNI` keep the environment they were given.
    fn apply_calibrated_avx_vnni(&self, model: &Path) {
        if std::env::var_os("STRATA_CALIB_CHILD").is_some() || std::env::var_os("STRATA_NO_AVXVNNI").is_some() {
            return;
        }
        let backend = if self.gpu {
            self.device.first().and_then(|&d| backend::open(self.backend.as_deref(), d).ok()).map(|b| b.name().to_string())
        } else {
            None
        };
        let backend = backend.as_deref().unwrap_or("cuda");
        let path = calibration_path(model, backend, &self.device);
        let v = read_calibration(model, &path, backend, false);
        if v.is_null() { return; }
        if let Some(gpu) = self.device.first().and_then(|&d| backend::open(self.backend.as_deref(), d).ok()).map(|b| b.device().to_string()) {
            if !calibration_fits(&v, &gpu) { return; }
        }
        apply_calibrated_avx_vnni(&v);
    }

    /// Update the vision encoder's GPU target and VRAM margin (the first `--device` and its margin, or 0 when
    /// `--vram-margin` was not given). Called at startup (`ds_env`) and before each `/api/load` (`serve_model`).
    fn vision_gpu(&self) -> anyhow::Result<()> {
        if self.gpu {
            // The vision encoder's GPU is the first `--device`, and keeps that device's margin free: it opens its own
            // backend instance, which nothing else sets the margin on.
            let mb = if self.margin_given() { vram_margins(&self.vram_margin, &self.device)? } else { vec![0] };
            vision::use_gpu(self.backend.clone(), self.device.first().copied().unwrap_or(0), mb.first().copied().unwrap_or(0) << 20);
        }
        Ok(())
    }

    /// Hand `--backend`, `--device`, `--kv` and `--vram-margin` (the vision encoder's and the `deepseek::mat` models')
    /// to the DeepSeek, GLM, Gemma 4, Inkling 2 and the other own-forward paths.
    fn ds_env(&self) -> anyhow::Result<()> {
        let given = DEVICE_GIVEN.load(std::sync::atomic::Ordering::Relaxed)
            || std::env::args().any(|a| a == "--device" || a.starts_with("--device="));
        self.ds_env_with(given)
    }

    /// As `ds_env`, with whether `--device` was explicitly set for this engine (e.g. from `--preset` or `--router`).
    fn ds_env_with(&self, device_given: bool) -> anyhow::Result<()> {
        self.vision_gpu()?;
        // SAFETY: called at the start of a command or between loads, before any thread reads these variables.
        if let Some(b) = &self.backend { unsafe { std::env::set_var("STRATA_DS_BACKEND", b) } }
        // An explicit `--device 0` is kept too: DeepSeek runs on every CUDA device when the flag is absent.
        if self.device != [0] || device_given { unsafe { std::env::set_var("STRATA_DS_DEVICES", self.device.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",")) } }
        if self.fixed_experts { unsafe { std::env::set_var("STRATA_FIXED_EXPERTS", "1") } }  // Hy4: every expert on the GPU
        // `--k`/`--v` must take effect even when `--kv` is left at its f16 default; otherwise an Inkling 2
        // mixed layout silently degrades to plain f16.
        if (self.kv != "f16" || self.k.is_some() || self.v.is_some()) && std::env::var_os("STRATA_KV_K").is_none() {
            set_kv_env_for(&self.kv, self.k.as_deref(), self.v.as_deref())?;
        }
        self.own_margin()
    }

    /// DeepSeek's rayon pool: `--threads`, else one thread a physical core. The CPU computes the experts VRAM
    /// misses, memory-bound work that SMT siblings only slow (as on the main engine). Before the first rayon use.
    fn ds_threads(&self) {
        if let Some(n) = self.threads.or_else(physical_cores) { global_pool(n); }
    }

    /// `--vram-margin` for the models that keep their VRAM state in `deepseek::mat` (DeepSeek, GLM, Gemma 4, Hy4,
    /// Kolibri, GigaChat 4, Raon and Inkling 2). Given: the weight budget leaves that much of every device free and
    /// every later allocation keeps it free (`Backend::set_vram_margin`). Not given: no margin and no floor, and
    /// `own_reserve` hands Inkling 2 and GigaChat 4, the two that always took it, the 512 MB default. Before the model
    /// opens the GPUs, so the budget is computed with it. The main engine's `GpuModel` takes the flag through
    /// `load_split_margins`. Also sets `--tail-skip`, which Inkling 2's CPU worker reads (it answers one request at a
    /// time).
    fn own_margin(&self) -> anyhow::Result<()> {
        rusting_strata::backend::set_margin_floor(self.margin_given());
        let mb = if self.margin_given() { vram_margins(&self.vram_margin, &self.device)? } else { vec![] };
        rusting_strata::deepseek::mat::dev_set_margin_mb(&mb);
        rusting_strata::cpu_worker::set_tail_skip(self.tail_skip);
        Ok(())
    }

    /// The VRAM a model's own forward needs beyond its weight budget and `--vram-margin`: the K/V cache, the state and
    /// the prompt scratch, which are allocated after the budget fills. `deepseek::mat::reserve_for` turns `--ctx` and
    /// the prefill chunk into a size; 0 for the architectures without a measurement. Only when `--vram-margin` was
    /// given: without it the budget is the fraction's, as before the floor, but for NemoChonk's prompt path on Vulkan,
    /// whose chunk scratch grows with `--chunk` past what the fraction leaves free. Called where the architecture is
    /// known, before its forward opens the GPUs; so it also hands NemoChonk its `--chunk`.
    fn own_reserve(&self, g: &Gguf) {
        let Some(arch) = g.get("general.architecture").ok().and_then(|v| v.as_str()) else { return };
        if !rusting_strata::config::OWN_ARCHS.contains(&arch) { return; }
        // What the engines read: `--ctx` through `crate::ctx_limit`, else the trained context (Hy4 and Raon default to
        // 32768 when the file does not say).
        let trained = g.meta.get(&format!("{arch}.context_length")).and_then(|v| v.as_u64()).map(|v| v as usize)
            .unwrap_or(if arch == rusting_strata::hy4::ARCH || arch == rusting_strata::raon::ARCH { 32768 } else { self.ctx });
        let ctx = rusting_strata::ctx_limit(trained);
        // NemoChonk's rows on the card grow with the tokens a session holds, not with the trained context (1M tokens,
        // 15 GB of reserve): `--ctx` when given, else at most 65536 tokens.
        let ctx_vk = if rusting_strata::CTX.load(std::sync::atomic::Ordering::Relaxed) == 0 { ctx.min(1 << 16) } else { ctx };
        if arch == rusting_strata::nemochonk::ARCH { rusting_strata::nemochonk::forward::set_chunk(nemo_chunk(self.chunk)); }
        let reserve_vk = rusting_strata::deepseek::mat::reserve_vulkan_for(arch, ctx_vk, g.moe.arena);
        if !self.margin_given() {
            // Inkling 2 and GigaChat 4 always sized their pool and budget with the 512 MB default; the others had none.
            if rusting_strata::inkling2::is_arch(arch) || arch == rusting_strata::gigachat4::ARCH {
                if let Ok(mb) = vram_margins(&self.margin_spec(), &self.device) { rusting_strata::deepseek::mat::dev_set_margin_mb(&mb); }
            }
            rusting_strata::deepseek::mat::dev_set_reserve_vulkan(reserve_vk);
            return;
        }
        rusting_strata::deepseek::mat::dev_set_reserve(rusting_strata::deepseek::mat::reserve_for(arch, ctx, own_chunk(arch)));
        rusting_strata::deepseek::mat::dev_set_reserve_vulkan(reserve_vk);
    }

    /// Models on their own code path never call `Engine::runner`, the only place that reads a calibration file.
    /// Apply the measured chunk through the environment those engines actually read. Context and threads are not
    /// searched (they are memory choices), so this never touches the global CTX: doing that once made an explicit
    /// --ctx look implicit to the main engine's runner.
    fn own_calib(&self, model: &Path) {
        restore_calib_env();
        // The header only: a full open maps the other shards and `--ple` and says so, and `open_model` says it again.
        let Some(arch) = Gguf::arch(model) else { return };
        if !rusting_strata::config::OWN_ARCHS.contains(&arch.as_str()) { return; }
        // A CPU-only DeepSeek run has no GPU chunk to calibrate. Avoid opening a device
        // and compiling its kernels just to look for a calibration file.
        if arch == "deepseek41" && std::env::var("STRATA_DS_GPU").as_deref() == Ok("0") { return; }
        // Like `runner`, look up the file under the backend that really opened: with no --backend, CUDA may fall
        // back to Vulkan, and `calibrate` writes the file under that name.
        let Some(&d) = self.device.first() else { return };
        let Ok(b) = backend::open(self.backend.as_deref(), d) else { return };
        let path = calibration_path(model, b.name(), &self.device);
        let v = read_calibration(model, &path, b.name(), true);
        let gpu = b.device();
        if !calibration_fits(&v, &gpu) { return; }
        if v["bytes"].as_u64().is_some_and(|n| std::fs::metadata(model).is_ok_and(|m| m.len() != n)) { return; }
        // GLM reads its own variable, Gemma 4 its own, the others read STRATA_DS_CHUNK. Explicit values win.
        if let Some(n) = v["chunk"].as_u64() {
            let mut saved = CALIB_ENV.lock().unwrap_or_else(|e| e.into_inner());
            let nemo = nemo_takes_calibration(self.chunk, b.name(), rusting_strata::nemochonk::forward::fast());
            for (k, value) in chunk_env_updates(n as usize, |k| std::env::var_os(k).is_some() || k == "STRATA_NEMO_CHUNK" && !nemo) {
                saved.push((k, std::env::var_os(k)));
                unsafe { std::env::set_var(k, value); }
            }
        }
    }

    /// Fills settings not given on the command line from the model's calibration file, else built-in defaults.
    fn ram_cap(&self) -> Option<u64> { memory::ram_cap((self.ram_margin as u64) << 20, (self.max_ram as u64) << 20) }
    /// A copy with the load options of an `/api/load` body applied (`ctx`, `kv`, `cache_ram`, `vram_margin`, `mtp`,
    /// `chunk`, `ple_rows`); a field that is absent or null keeps its value. `vram_margin` takes a number of MB for every device,
    /// as before, or the flag's per-device string (`512,256`, `0:512,1:256`).
    fn with(&self, v: &serde_json::Value) -> anyhow::Result<Engine> {
        let num = |k: &str, lo: u64, hi: u64| -> anyhow::Result<Option<usize>> {
            if v[k].is_null() { return Ok(None); }
            let n = v[k].as_u64().filter(|n| (lo..=hi).contains(n)).with_context(|| format!("{k} must be a whole number from {lo} to {hi}"))?;
            Ok(Some(n as usize))
        };
        let mut e = self.clone();
        if let Some(n) = num("ctx", 256, 1 << 20)? { e.ctx = n; }
        if let Some(n) = num("cache_ram", 0, 1 << 20)? { e.cache_ram = n; }
        if let Some(n) = num("mtp", 0, 8)? { e.mtp = Some(n); }
        if v["chunk"].as_str().is_some_and(|s| s.eq_ignore_ascii_case("dynamic")) { e.chunk = Some(ChunkArg::Dynamic); } else if let Some(n) = num("chunk", 0, 1 << 20)? { e.chunk = Some(ChunkArg::Fixed(n)); }
        // 0 is the server's own; `serve` puts `--threads` back for it.
        if let Some(n) = num("threads", 0, 1024)? { e.threads = (n > 0).then_some(n); }
        if let Some(n) = num("parallel", 1, 255)? {
            // A load with several slots turned MTP off (`resolve_flags`); with one slot again it takes its default back.
            if e.parallel > 1 && n == 1 && v["mtp"].is_null() { e.mtp = None; }
            e.parallel = n;
        }
        if !v["device"].is_null() {
            // As `--device` takes it: `0` or `0,1`.
            e.device = v["device"].as_str().and_then(|s| s.split(',').map(|d| d.trim().parse().ok()).collect::<Option<Vec<usize>>>())
                .context("device must be GPU indexes separated by commas, such as 0 or 0,1")?;
        }
        // After `device`: a per-device margin is checked against the devices this load will use, whether it came from
        // this request or was carried over from an earlier one; a carried `--split` is checked against the new count.
        if let Some(spec) = load_margin(&v["vram_margin"], &e.device)? {
            e.vram_margin = spec;
        } else if !v["device"].is_null() && e.margin_given() {
            vram_margins(&e.vram_margin, &e.device)?;
        }
        if !v["device"].is_null() { let _ = split_arg(e.split.as_deref(), e.device.len())?; }
        if !v["kv"].is_null() {
            // The values of `--kv`. A new `kv` replaces a `--k`/`--v` pair of the command line.
            e.kv = v["kv"].as_str().filter(|k| effective_kv(k, None, None).is_ok()).context("kv must be one of the --kv values, such as f16, q8, q5, q4, q2 or turbo4")?.into();
            (e.k, e.v) = (None, None);
        }
        if !v["status_interval"].is_null() {
            e.status_interval = Some(parse_status_interval(v["status_interval"].as_str().context("status_interval must be a duration string")?).map_err(anyhow::Error::msg)?);
        }
        if !v["pretty"].is_null() { e.pretty = v["pretty"].as_bool().context("pretty must be true or false")?; }
        if !v["graph"].is_null() {
            e.graph = v["graph"].as_bool().context("graph must be true or false")?;
        } else if !v["status_graph"].is_null() {
            // Accept the old key in API load bodies for existing clients.
            e.graph = v["status_graph"].as_bool().context("status_graph must be true or false")?;
        }
        if !v["ple_rows"].is_null() {
            // As `--ple-rows`; "" is the server's own, which `serve` puts back for it.
            let r = v["ple_rows"].as_str().filter(|r| ["", "auto", "ram", "disk"].contains(r))
                .context("ple_rows must be auto, ram, disk or \"\" (the server's own)")?;
            e.ple_rows = (!r.is_empty()).then(|| r.to_string());
        }
        Ok(e)
    }

    /// The `mmproj` and `ple` of an `/api/load` body, kept for `model` only: a GGUF file by its full path, `""` for
    /// the server's default (the flag, else a file next to the model) and, for `mmproj`, `"none"`.
    fn set_aux(&mut self, v: &serde_json::Value, model: &Path) -> anyhow::Result<()> {
        let mut a = self.aux.get(model).cloned().unwrap_or_default();
        for (k, slot) in [("mmproj", &mut a.0), ("ple", &mut a.1)] {
            if v[k].is_null() { continue; }
            let s = v[k].as_str().with_context(|| format!("{k} must be a path"))?.trim();
            *slot = match s {
                "" => None,
                "none" if k == "mmproj" => Some("none".into()),
                _ => { let p = PathBuf::from(s); gguf_file(&p)?; Some(p) }
            };
        }
        if a == (None, None) { self.aux.remove(model); } else { self.aux.insert(model.to_path_buf(), a); }
        Ok(())
    }

    fn runner<'a>(&mut self, m: &'a Model<'a>, model: &Path) -> anyhow::Result<Runner<'a>> {
        if let Some(cap) = self.ram_cap() {
            let used = m.ram_estimate() as u64;
            anyhow::ensure!(used <= cap, "model needs ~{} MB of host RAM (baked tensors, LoRA), over the {} MB cap; lower --ram-margin or raise --max-ram", used >> 20, cap >> 20);
            let want = (self.cache_ram as u64) << 20;
            let room = cap - used;
            if want > room {
                say!("RAM cap: clamping --cache-ram from {} MB to {} MB", self.cache_ram, room >> 20);
                self.cache_ram = (room >> 20) as usize;
            }
        }
        if self.llama_numerics { unsafe { std::env::set_var("STRATA_LLAMA_NUMERICS", "1") } }  // read by Gpu::new
        rusting_strata::host_attn::set_kv_host(self.kv_host.as_deref());
        set_kv_env_for(&self.kv, self.k.as_deref(), self.v.as_deref())?;  // read by Gpu::new and Vk::new
        let open = || backend::open_all(self.backend.as_deref(), &self.device);
        let bk = match self.gpu.then(open).transpose() {
            Err(e) if self.cpu_fallback => { say!("no GPU backend ({e:#}), running on the CPU"); None }
            r => r?,
        };
        let path = calibration_path(model, bk.as_ref().map_or("cuda", |b| b[0].name()), &self.device);
        let mut v = read_calibration(model, &path, bk.as_ref().map_or("cuda", |b| b[0].name()), true);
        if let Some(gpu) = bk.as_ref().map(|b| b[0].device()).filter(|gpu| !calibration_fits(&v, gpu)) {
            say!("warning: {} was measured on {}, not on {gpu}: ignored", path.display(), v["gpu"]);
            v = serde_json::Value::Null;
        }
        if !v.is_null() { say!("calibration: {}", path.display()); }
        else if let Some(b) = &bk {
            let devices = self.device.iter().map(usize::to_string).collect::<Vec<_>>().join(",");
            let device = if devices.is_empty() { String::new() } else { format!(" --device {devices}") };
            say!("note: using defaults. In the same shell as serve (same PATH and STRATA_NVRTC), run `rustingstrata calibrate --model \"{}\" --backend {}{device}`", model.display(), b[0].name());
        }
        apply_calibrated_avx_vnni(&v);
        let get = |k: &str| v[k].as_u64().map(|x| x as usize);
        if let Some(dp) = &self.draft_model {
            anyhow::ensure!(dp.exists(), "draft model path does not exist: {}", dp.display());
            say!("draft model socket: registered candidate {}", dp.display());
        }
        let mut ngram_cfg = self.ngram_config()?;
        ngram_cfg.n_vocab = m.cfg.n_vocab;
        if m.cfg.arch == "minicpm5_moe" {
            anyhow::ensure!(
                self.mtp_model.is_none()
                    && (m.cfg.dflash.is_some() || self.draft_model.is_none()),
                "MiniCPM5 speculative decoding supports only a DFlash draft model (--draft-model with a DFlash file); MTP and standalone draft models are not implemented for it");
        }
        let auto_given = self.chunk == Some(ChunkArg::Dynamic);
        let auto_chunk = self.chunk.is_none() || self.chunk == Some(ChunkArg::Dynamic);
        let (mtp_given, short_given, threads_given) = (self.mtp.is_some(), self.short.is_some(), self.threads.is_some());
        let mut mtp_cal = false;
        self.chunk = Some(match self.chunk {
            Some(c) => c,
            None => ChunkArg::Fixed(get("chunk").unwrap_or(4096)),
        });
        // The draft count was measured with this draft file (`calibrate --mtp-model/--draft-model`), or with none.
        let aux = self.aux_model_path().and_then(|p| p.file_name()).map(|n| n.to_string_lossy().into_owned());
        let cal_mtp = get("mtp").filter(|_| v["aux"].as_str() == aux.as_deref());
        if aux.is_some() && self.mtp.is_none() { self.mtp = cal_mtp; mtp_cal = cal_mtp.is_some(); }
        if let Some(df) = &m.cfg.dflash {
            if self.mtp.is_none() {
                self.mtp = Some(df.block_size.saturating_sub(1).max(1));
            }
        } else if m.draft_model.is_some() && self.mtp.is_none() {
            self.mtp = Some(4);
        } else if (self.mtp_model.is_some() || self.draft_model.is_some()) && !self.mtp_auto && self.mtp.is_none() {
            self.mtp = Some(1);
        } else if ngram_cfg.is_enabled() && self.mtp.is_none() {
            self.mtp = Some(0);
        } else if self.mtp.is_none() {
            self.mtp = Some(cal_mtp.unwrap_or(0));
            mtp_cal = cal_mtp.is_some();
        }
        let short = self.short.unwrap_or_else(|| get("short").unwrap_or(32));
        // The global pool can be built once; a model loaded later by `serve` keeps the first one's threads.
        // GPU expert work is memory-bound, so SMT siblings only add contention (6 threads beat 12 on the reference
        // 6-core/12-thread Ryzen). `--fast-cpu` is memory-bound the same way (Qwen4-35B-A3B IQ4_XS on a 16-core/32-thread
        // Ryzen 9 7945HX: 14.5 tok/s on 16 threads, 11.8 on 32). The F32 reference keeps every logical core.
        let fast_cpu = self.fast_cpu && !self.gpu;
        let threads = self.worker_threads(&v, bk.is_some() || fast_cpu);
        // Every tuning value and where it came from, so a run says what it uses.
        let settings = |e: &Self, chunk: usize, mtp: usize| {
            // The `--kv` flag alone lies when `--k`/`--v` override a half: say the resolved combination.
            let kv = match effective_kv(&e.kv, e.k.as_deref(), e.v.as_deref()) {
                Ok((k, v)) if k == v => k,
                Ok((k, v)) => format!("{k}/{v}"),
                Err(_) => e.kv.clone(),
            };
            say!("settings: ctx {}, kv {}, chunk {chunk} ({}), mtp {mtp} ({}), short {short} ({}), threads {} ({}), cache-ram {} MB",
            e.ctx, kv, setting_source("chunk", !auto_chunk || auto_given, get("chunk").is_some()), setting_source("mtp", mtp_given, mtp_cal),
            setting_source("short", short_given, get("short").is_some()),
            threads.map_or("all".into(), |n| n.to_string()), setting_source("threads", threads_given, get("threads").is_some()), e.cache_ram);
            if rusting_strata::cpu_moe::avx_vnni_supported() {
                let vnni_on = std::env::var("STRATA_NO_AVXVNNI").as_deref() != Ok("1");
                let src = if get("avx_vnni").is_some() { "calibration" } else if !vnni_on { "flag" } else { "default" };
                say!("avx-vnni {} ({src})", if vnni_on { "on" } else { "off" });
            }
        };
        if !fast_cpu && let Some(n) = threads { global_pool(n); }
        let aux_heads = m.cfg.n_nextn.max(usize::from(m.cfg.dflash.is_some() || m.draft_model.is_some()));
        let Some(bk) = bk else {
            #[cfg(feature = "cvec")]
            if let Some(host) = m.cvec_host() {
                say!("control vector: {} ({})", host.summary, if host.default_on { "on" } else { "off" });
            }
            let (notes, _, mtp) = resolve_flags(false, self.parallel, self.mtp(), aux_heads)?;
            self.notes = notes;
            for n in &self.notes { say!("{n}"); }
            self.mtp = Some(mtp);
            settings(self, 0, mtp);
            return Ok(Runner::Cpu(m, State::new(&m.cfg)));
        };
        let (notes, parallel, mtp) = resolve_flags(true, self.parallel, self.mtp(), aux_heads)?;
        self.notes = notes;
        for n in &self.notes { say!("{n}"); }
        (self.parallel, self.mtp) = (parallel, Some(mtp));
        // Under --parallel the slots share a step's experts, so one request's skips would depend on the others'.
        if self.tail_skip > 0 && parallel > 1 {
            say!("--tail-skip {} and --parallel {parallel}: not supported together, running every expert", self.tail_skip);
        }
        rusting_strata::cpu_worker::set_tail_skip(if parallel > 1 { 0 } else { self.tail_skip });
        if self.fixed_experts { unsafe { std::env::set_var("STRATA_FIXED_EXPERTS", "1") } }  // read by ExpertCache::new
        // Before the first weight is uploaded: fail if a pipeline these weight types need does not fit the device's
        // shared memory (Vulkan; a no-op elsewhere). No pipeline or model buffer exists yet.
        let mut types = rusting_strata::gpu_model::gpu_weight_types(&m.w.g);
        if let Some(dm) = &m.draft_model {
            for t in rusting_strata::gpu_model::gpu_weight_types(&dm.w.g) {
                if !types.contains(&t) {
                    types.push(t);
                }
            }
        }
        for b in &bk { b.preflight(&types, false)?; }
        rusting_strata::backend::set_margin_floor(self.margin_given());
        let margins = vram_margins(&self.margin_spec(), &self.device)?.into_iter().map(|mb| mb << 20).collect::<Vec<_>>();
        // A verify/rollback needs recurrent snapshots even when no MTP head is loaded; DFlash/draft-model keep their
        // single-slot gate. K4v under `--parallel` takes the same path, and MTP drafts/rolls back at any slot count
        // (its head state is per slot), so its snapshots are set too.
        if ngram_cfg.is_enabled() || mtp > 0 || ((m.cfg.dflash.is_some() || m.draft_model.is_some()) && self.parallel <= 1) {
            unsafe { std::env::set_var("STRATA_SPEC_SNAP", "1") };
        } else {
            unsafe { std::env::remove_var("STRATA_SPEC_SNAP") };
        }
        let mut mtp = mtp;
        let (ns, k) = (self.parallel, mtp);
        // `--rpc`: the workers load the first layers, this machine the rest. Once: a local retry below keeps them.
        let (remotes, start, split) = if self.rpc.is_empty() {
            // The layer split: `--split`, else the one `calibrate` measured as fastest for these devices, else by free VRAM.
            let split = match split_arg(self.split.as_deref(), self.device.len())? {
                Some(s) => Some(s),
                None => calibrated_split(&v, &self.device, &bk.iter().map(|b| b.device()).collect::<Vec<_>>()),
            };
            (vec![], 0, split)
        } else {
            anyhow::ensure!(self.parallel <= 1, "--parallel does not work with --rpc");
            anyhow::ensure!(!auto_given, "--chunk dynamic does not work with --rpc");
            anyhow::ensure!(self.prompt_cache.is_none(), "--prompt-cache does not work with --rpc");
            self.rpc_load(m, &bk, k)?
        };
        let mut auto = auto_given.then(|| (auto_min_chunk(self.ctx), auto_max_chunk().max(auto_min_chunk(self.ctx))));
        let mut bk = Some(bk);
        let mut g = loop {
            match GpuModel::load_split_auto(m, bk.take().unwrap(), self.ctx, self.chunk(), &margins, split.as_deref(), k, ns, self.kv_unified, auto, start) {
                // The prefill scratch grows with the chunk: when the default or calibrated chunk runs VRAM out or
                // leaves it under the margin, halve it (down to 512) and load again on freshly opened devices.
                Err(e) if auto_chunk && vram_short(&e) => {
                    let mut retried = false;
                    if let Some((min, max)) = auto.as_mut() {
                        let next = ((*max / 2) / 256 * 256).max(*min);
                        if next < *max {
                            say!("prefill buffer for {max} tokens leaves too little VRAM, loading again with {next} (STRATA_CHUNK_MAX bounds it): {e:#}");
                            *max = next;
                            retried = true;
                        }
                    }
                    if !retried && self.load_chunk(m, ns) > 512 {
                        let half = self.load_chunk(m, ns) / 2;
                        say!("prefill chunk {} leaves too little VRAM, loading again with {half} (--chunk sets it)", self.load_chunk(m, ns));
                        self.chunk = Some(ChunkArg::Fixed(half));
                        auto = None;
                        retried = true;
                    }
                    if !retried { break Err(e).context(LOAD_HINT)? }
                    bk = Some(backend::open_all(self.backend.as_deref(), &self.device)?);
                }
                r => break r.context(LOAD_HINT)?,
            }
        };
        match (auto_given, g.pf_chunk_bounds()) {
            (true, Some((min, max))) => say!("prefill chunk: dynamic, {min} tokens at rest and up to {max} for a prompt (STRATA_CHUNK_MIN/MAX bound it)"),
            (true, None) => say!("prefill chunk: dynamic was dropped, this load runs a {} token chunk", g.pf_chunk()),
            _ => {}
        }
        if !remotes.is_empty() {
            let line = remotes.iter().map(|(r, _, _)| format!("{}-{} on {}", r.range.start, r.range.end - 1, r.addr)).collect::<Vec<_>>().join(", ");
            say!("layers {line}, {start}-{} on this machine", m.cfg.n_layer - 1);
            let k = g.set_rpc(remotes);
            if k < mtp { mtp = k; self.mtp = Some(mtp); }
        }
        let post_capped = cap_default_mtp(mtp, mtp_given, mtp_cal, g.has_offloaded_experts());
        if post_capped < g.k {
            let actual = g.cap_k(post_capped);
            say!("--mtp: capping default {mtp} to {actual} (partially offloaded MoE; pass --mtp {mtp} to override)");
            mtp = actual;
            self.mtp = Some(mtp);
        }
        if ngram_cfg.is_enabled() {
            // One drafter per slot: `use_slot` swaps it with the slot's history, so each request drafts from its own
            // tokens and tables. With one slot this is the old `g.ngram = Some(..)` (slot 0 is the current slot);
            // with `--parallel` every holder gets one and the request thread drives it through `Job::SpecStep`.
            let tok = Tokenizer::from_gguf(&m.w.g).ok();
            for slot in 0..g.slots() {
                let drafter = rusting_strata::ngram::NgramDrafter::new(ngram_cfg.clone(), tok.as_ref())?;
                g.set_slot_ngram(slot, Some(drafter));
            }
        }
        // ponytail: no host copies of saved states with --rpc, the workers cannot take them back.
        if !self.rpc.is_empty() { self.cache_ram = 0; }
        #[cfg(feature = "cvec")]
        if let Some(host) = m.cvec_host() {
            say!("control vector: {} ({})", host.summary, if host.default_on { "on" } else { "off" });
            g.set_cvec(host)?;
        }
        settings(self, g.pf_chunk(), mtp);
        g.short = short;
        g.cache_ram = self.cache_ram << 20;
        if let Some(p) = &self.prompt_cache {
            if g.cache_ram == 0 {
                g.cache_ram = 2048 << 20;
            }
            let path = prompt_cache_path(p, model);
            if let Err(e) = g.load_prompt_cache(&path) {
                say!("warning: could not load prompt cache {}: {e:#}", path.display());
            }
        }
        Ok(Runner::Gpu(Box::new(g)))
    }
    /// Connect to the `--rpc` workers and load the first layers on them, split with the local devices `bk` by
    /// `--split` (workers first) or by free VRAM. Returns the workers with their rollback snapshots and draft length,
    /// the first local layer, and the local devices' shares.
    #[allow(clippy::type_complexity)]
    fn rpc_load(&self, m: &Model<'_>, bk: &[Box<dyn backend::Backend>], k: usize) -> anyhow::Result<(Vec<(Remote, usize, usize)>, usize, Option<Vec<f64>>)> {
        rusting_strata::gpu_model::rpc::refuse(m)?;
        let hash = m.w.g.header_hash();
        let mut conns = vec![];
        for a in &self.rpc {
            let mut r = Remote::connect(a)?;
            let h = r.hello()?;
            rusting_strata::gpu_model::rpc::check_model(a, &h, hash)?;
            detail!("worker {a}: {} {} ({}), {} MB free", h.backend, h.device, h.n_layer, h.free_vram >> 20);
            conns.push((r, h.free_vram as f64));
        }
        let n = self.rpc.len() + bk.len();
        let share = match split_arg(self.split.as_deref(), n)? {
            Some(s) => s,
            None => conns.iter().map(|c| Ok(c.1)).chain(bk.iter().map(|b| Ok(b.mem_info()?.0 as f64))).collect::<anyhow::Result<Vec<_>>>()?,
        };
        let ends = rusting_strata::gpu_model::split_ends(&share, m.cfg.n_layer);
        let start = ends[self.rpc.len()];
        anyhow::ensure!(start < m.cfg.n_layer, "this machine gets no layers (see --split)");
        let (kk, kv) = effective_kv(&self.kv, self.k.as_deref(), self.v.as_deref())?;
        let snap = std::env::var_os("STRATA_SPEC_SNAP").is_some();
        let mut out = vec![];
        for (i, (mut r, _)) in conns.into_iter().enumerate() {
            let range = ends[i]..ends[i + 1];
            anyhow::ensure!(!range.is_empty(), "worker {} gets no layers (see --split)", r.addr);
            let (nsnap, rk) = r.load(range, self.ctx, self.chunk(), k, &format!("{kk}/{kv}"), self.llama_numerics, snap)?;
            out.push((r, nsnap, rk));
        }
        Ok((out, start, (bk.len() > 1).then(|| share[self.rpc.len()..].to_vec())))
    }

    fn ngram_config(&self) -> anyhow::Result<rusting_strata::ngram::NgramConfig> {
        let types = rusting_strata::ngram::SpecType::parse_list(&self.spec_type)?;
        anyhow::ensure!((1..=rusting_strata::cpu_worker::TMAX - 1).contains(&self.spec_draft_n_max),
            "--spec-draft-n-max {}: must be between 1 and {}", self.spec_draft_n_max, rusting_strata::cpu_worker::TMAX - 1);
        Ok(rusting_strata::ngram::NgramConfig {
            types,
            draft_max: self.spec_draft_n_max,
            size_n: self.spec_ngram_size_n.max(1),
            size_m: self.spec_ngram_size_m.max(1),
            min_hits: self.spec_ngram_min_hits.max(1),
            mod_n_match: self.spec_ngram_size_n.max(1),
            mod_n_min: 2,
            lookup_cache_static: self.lookup_cache_static.clone(),
            lookup_cache_dynamic: self.lookup_cache_dynamic.clone(),
            n_vocab: 0,
        })
    }
    fn sampler(&self) -> Sampler {
        let d = self.sampling_flags().resolve(&self.sampling).defaults;
        Sampler { temp: d.temp, top_k: d.top_k, top_p: d.top_p, min_p: d.min_p, rng: seed(self.seed), think_temp: self.think_temp, answer_temp: self.answer_temp,
            presence: self.presence_penalty, frequency: self.frequency_penalty, repeat: d.repeat,
            last_n: d.last_n, dry_mult: self.dry_multiplier,
            dry_base: self.dry_base, dry_allowed: self.dry_allowed_length, ..Sampler::greedy() }
    }
    /// The sampling flags that were given, for `Sampling::resolve` (the ones that were not keep `None`).
    fn sampling_flags(&self) -> rusting_strata::sampling::Sampling {
        rusting_strata::sampling::Sampling { temp: self.temp, top_k: self.top_k, top_p: self.top_p, min_p: self.min_p,
            repeat: self.repeat_penalty, last_n: self.penalty_last_n }
    }
    /// Take the sampling defaults of a loaded GGUF (`general.sampling.*`) for the samplers built from here on, and
    /// say so once. A GGUF that sets no temperature stays greedy unless a flag says otherwise (a note with
    /// `STRATA_VERBOSE`). Models with their own decoder (`config::OWN_ARCHS`, except Inkling 2 and NemoChonk) decode greedily and
    /// never read the sampler, so they print neither line.
    fn take_sampling(&mut self, g: &Gguf) {
        self.sampling = rusting_strata::sampling::Sampling::from_meta(&g.meta);
        let arch = g.get("general.architecture").ok().and_then(|v| v.as_str()).unwrap_or("");
        if rusting_strata::config::OWN_ARCHS.contains(&arch) && !rusting_strata::inkling2::is_arch(arch) && arch != rusting_strata::nemochonk::ARCH { return; }
        if let Some(line) = self.sampling.describe() { say!("{line}"); }
        if let Some(line) = self.sampling_flags().resolve(&self.sampling).warning { rusting_strata::detail!("{line}"); }
    }
    fn chunk(&self) -> usize {
        match self.chunk { Some(ChunkArg::Fixed(n)) => n, Some(ChunkArg::Dynamic) => auto_min_chunk(self.ctx), None => 4096 }
    }
    /// The chunk a load of `m` starts from (see `GpuModel::load_part`): `--chunk dynamic` rests at its minimum when
    /// the model gets the arena, and loads the fixed chunk the loader substitutes when it does not.
    fn load_chunk(&self, m: &Model, ns: usize) -> usize {
        match self.chunk {
            Some(ChunkArg::Dynamic) if !GpuModel::arena_possible(m, ns) => auto_min_chunk(self.ctx).max(4096.min(self.ctx)),
            _ => self.chunk(),
        }
    }
    fn mtp(&self) -> usize { self.mtp.unwrap_or(0) }
    fn ple_rows(&self) -> Option<PleRows> {
        self.ple_rows.as_deref().map(|r| match r { "ram" => PleRows::Ram, "disk" => PleRows::Disk, _ => PleRows::Auto })
    }
    fn aux_model_path(&self) -> Option<&Path> { self.draft_model.as_deref().or(self.mtp_model.as_deref()) }

    fn calib_aux(&self) -> Option<(&'static str, PathBuf)> {
        self.draft_model.clone().map(|p| ("--draft-model", p))
            .or_else(|| self.mtp_model.clone().map(|p| ("--mtp-model", p)))
    }

    /// The `CalibSetup` flags matching this `Engine`, so web-triggered calibration measures the same run `serve` loads.
    fn calib_setup(&self) -> CalibSetup {
        CalibSetup {
            k: self.k.clone(),
            v: self.v.clone(),
            kv_host: self.kv_host.clone(),
            ple: None, // `serve` sets `STRATA_PLE` before calibrating; `CalibSetup::args` does not emit `--ple`
            ple_rows: self.ple_rows.clone(),
            threads: self.threads,
            cache_ram: (self.cache_ram != 4096).then_some(self.cache_ram),
            ram_margin: (self.ram_margin != 512).then_some(self.ram_margin),
            max_ram: (self.max_ram != 0).then_some(self.max_ram),
            arena: self.arena,
            pin: self.pin,
            prefill_cpu: self.prefill_cpu,
            cpu_frac: self.cpu_frac,
            host_share: (self.host_share != 0).then_some(self.host_share),
        }
    }

    /// Says which draft options do nothing for a model outside the main engine (`config::OWN_ARCHS`).
    fn own_warn(&self, g: &Gguf) {
        let Some(arch) = g.get("general.architecture").ok().and_then(|v| v.as_str()) else { return };
        if !rusting_strata::config::OWN_ARCHS.contains(&arch) { return; }
        if !self.lora.is_empty() { say!("warning: '{arch}' models do not apply LoRA adapters: --lora is ignored"); }
        #[cfg(feature = "cvec")]
        if !matches!(arch, "gemma4" | "glm5-next" | "deepseek41" | rusting_strata::hy4::ARCH)
            && (!self.control_vector.is_empty() || !self.control_vector_scaled.is_empty())
        {
            say!("warning: '{arch}' models do not apply control vectors: --control-vector is ignored");
        }
        let mtp = self.mtp.is_some_and(|n| n > 0) || self.mtp_model.is_some();
        // GigaChat 4 drafts one token a step with the MTP block of its own file.
        if arch == rusting_strata::gigachat4::ARCH {
            rusting_strata::gigachat4::MTP.store(self.mtp.is_some_and(|n| n > 0), std::sync::atomic::Ordering::Relaxed);
            if self.mtp.is_some_and(|n| n > 1) { say!("warning: '{arch}' models draft one MTP token a step: --mtp counts as 1"); }
            if self.mtp_model.is_some() || self.draft_model.is_some() || self.spec_type != "none" {
                say!("warning: '{arch}' models draft only with the MTP block of the file: --mtp-model, --draft-model and --spec-type are ignored");
            }
            return;
        }
        // Muse Glimmer drafts with its bundled DFlash2 file (`--draft-model`); it has no MTP head or n-grams.
        if arch == rusting_strata::muse_glimmer::ARCH {
            if mtp { say!("warning: '{arch}' models have no MTP drafts: --mtp and --mtp-model are ignored"); }
            if self.spec_type != "none" { say!("warning: '{arch}' models do not support --spec-type: ignored"); }
            return;
        }
        // Inkling 2 drafts with a DSpark file (`--draft-model`) and with n-grams (`--spec-type`); it has no MTP head.
        if rusting_strata::inkling2::is_arch(arch) {
            if mtp { say!("warning: '{arch}' models have no MTP drafts: --mtp and --mtp-model are ignored"); }
        } else if mtp || self.draft_model.is_some() || self.spec_type != "none" {
            say!("warning: '{arch}' models decode without drafts: --mtp, --mtp-model, --draft-model and --spec-type are ignored");
        }
    }
}

fn configured_status_interval(cli: Option<Duration>, env: Option<&str>, pretty: bool) -> anyhow::Result<Duration> {
    if let Some(interval) = cli { return Ok(interval); }
    // The plain speed lines keep the 2 s step they had before the panel.
    let default = Duration::from_millis(if pretty { 500 } else { 2000 });
    env.map(parse_status_interval).transpose().map(|v| v.unwrap_or(default)).map_err(anyhow::Error::msg)
}

fn parse_status_interval(s: &str) -> Result<Duration, String> {
    let (number, unit) = if let Some(v) = s.strip_suffix("ms") { (v, "ms") }
        else if let Some(v) = s.strip_suffix('s') { (v, "s") }
        else { return Err(format!("invalid status interval {s:?}: use milliseconds (e.g. 250ms) or seconds (e.g. 1s)")); };
    let n: u64 = number.parse().map_err(|_| format!("invalid status interval {s:?}: expected a positive duration"))?;
    let ms = if unit == "s" { n.checked_mul(1000).ok_or_else(|| "status interval is too large".to_string())? } else { n };
    if !(100..=5000).contains(&ms) { return Err(format!("status interval must be from 100ms to 5s; got {s:?}")); }
    Ok(Duration::from_millis(ms))
}

#[cfg(test)]
mod status_interval_tests {
    use super::{configured_status_interval, parse_status_interval};
    use std::time::Duration;

    #[test]
    fn parses_supported_intervals_and_rejects_out_of_range_values() {
        for (input, ms) in [("100ms", 100), ("250ms", 250), ("500ms", 500), ("1s", 1000), ("5s", 5000)] {
            assert_eq!(parse_status_interval(input).unwrap(), Duration::from_millis(ms));
        }
        for input in ["99ms", "5001ms", "", "1m", "250", "0s", "1.5s"] {
            assert!(parse_status_interval(input).is_err(), "{input:?}");
        }
    }

    #[test]
    fn defaults_to_500ms_with_the_panel_and_cli_overrides_the_environment() {
        assert_eq!(configured_status_interval(None, None, true).unwrap(), Duration::from_millis(500));
        assert_eq!(configured_status_interval(None, None, false).unwrap(), Duration::from_secs(2));
        assert_eq!(configured_status_interval(None, Some("1s"), false).unwrap(), Duration::from_secs(1));
        assert_eq!(configured_status_interval(Some(Duration::from_millis(250)), Some("bad"), false).unwrap(), Duration::from_millis(250));
    }
}

/// `/api/load`'s `vram_margin` option as a `--vram-margin` spec: a number for every device, or one of the flag's
/// per-device strings (`512,256`, `0:512,1:256`). `None` when absent or null, so the value stays.
fn load_margin(v: &serde_json::Value, devices: &[usize]) -> anyhow::Result<Option<Vec<String>>> {
    if v.is_null() { return Ok(None); }
    let spec = match v {
        serde_json::Value::Number(n) => {
            let mb = n.as_u64().context("vram_margin must be a whole number of MB from 0 to 1048576, or a string like `512,256` or `0:512,1:256`")?;
            anyhow::ensure!(mb <= 1 << 20, "vram_margin must be a whole number of MB from 0 to 1048576, or a string like `512,256` or `0:512,1:256`");
            vec![mb.to_string()]
        }
        serde_json::Value::String(s) => {
            let parts: Vec<String> = s.split(',').map(|p| p.trim().to_string()).collect();
            // An empty entry (`512,,256`, `512,`) is a typo; dropping it would load with other margins than were sent.
            anyhow::ensure!(parts.iter().all(|p| !p.is_empty()), "vram_margin `{s}` has an empty entry");
            parts
        }
        _ => anyhow::bail!("vram_margin must be a whole number of MB, or a string like `512,256` or `0:512,1:256`"),
    };
    anyhow::ensure!(!spec.is_empty(), "vram_margin: no value");
    // The same parser the flag uses, against the server's devices, so a bad value is refused when it is sent rather
    // than when the model loads.
    vram_margins(&spec, devices)?;
    Ok(Some(spec))
}

/// Per-device VRAM margins in MB from `--vram-margin`: one value for every device, one per device like `512,256`,
/// or one per GPU index like `0:512,1:256`. The result is in the order of `devices`.
fn vram_margins(spec: &[String], devices: &[usize]) -> anyhow::Result<Vec<usize>> {
    let parse = |s: &str| -> anyhow::Result<(Option<usize>, usize)> {
        let (idx, mb) = match s.split_once(':') {
            Some((i, m)) => (Some(i.trim().parse().with_context(|| format!("--vram-margin {s}: `{}` is not a GPU index", i.trim()))?), m),
            None => (None, s),
        };
        let mb = mb.trim().parse().with_context(|| format!("--vram-margin {s}: `{}` is not a value in MB", mb.trim()))?;
        Ok((idx, mb))
    };
    let vals = spec.iter().map(|s| parse(s)).collect::<anyhow::Result<Vec<_>>>()?;
    anyhow::ensure!(!vals.is_empty(), "--vram-margin needs at least one value");
    if vals.len() == 1 && vals[0].0.is_none() {
        return Ok(vec![vals[0].1; devices.len()]);
    }
    if vals.iter().all(|v| v.0.is_none()) {
        anyhow::ensure!(vals.len() == devices.len(), "--vram-margin {}: {} value(s) for {} device(s) (give one value, \
            or one per device in --device order)", spec.join(","), vals.len(), devices.len());
        return Ok(vals.into_iter().map(|v| v.1).collect());
    }
    anyhow::ensure!(vals.iter().all(|v| v.0.is_some()), "--vram-margin {}: mixing `IDX:MB` and plain MB values", spec.join(","));
    let mut out = vec![0; devices.len()];
    let mut seen = vec![false; devices.len()];
    for (idx, mb) in vals {
        let idx = idx.unwrap();
        let pos = devices.iter().position(|&d| d == idx)
            .with_context(|| format!("--vram-margin: GPU {idx} is not in --device"))?;
        anyhow::ensure!(!seen[pos], "--vram-margin: GPU {idx} is given twice");
        seen[pos] = true;
        out[pos] = mb;
    }
    if let Some(pos) = seen.iter().position(|&s| !s) {
        anyhow::bail!("--vram-margin: no value for GPU {} (give every device one)", devices[pos]);
    }
    Ok(out)
}

/// A projector opened once and the images encoded with it.
struct ImageInput {
    grids: Vec<(usize, usize)>,
    embeddings: Vec<Vec<Vec<f32>>>,
    /// Each image's source and projector, hashed: the prefix cache keys image rows by it.
    hashes: Vec<u64>,
}

/// Sizes rayon's global pool, which can be built once. Not from inside the pool of a `serve` load with the page's
/// `threads`: that size is for that load only.
fn global_pool(n: usize) {
    if rayon::current_thread_index().is_none() { let _ = rayon::ThreadPoolBuilder::new().num_threads(n).build_global(); }
}

/// Physical cores, not SMT siblings: the CPU expert workers are memory-bound, and oversubscribing them with the
/// hyperthreads slows the CPU/GPU token loop. Linux reads the CPU topology, Windows asks for its processor cores,
/// macOS reads hw.physicalcpu; other platforms keep every logical CPU.
fn physical_cores() -> Option<usize> {
    #[allow(unused_mut, unused_assignments)]
    let mut groups = 0;
    #[cfg(target_os = "linux")]
    { groups = cpu_topology_groups(std::path::Path::new("/sys/devices/system/cpu")); }
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetLogicalProcessorInformationEx(relation: u32, buf: *mut u8, len: *mut u32) -> i32;
        }
        const RELATION_PROCESSOR_CORE: u32 = 0;
        let mut len = 0u32;
        unsafe { GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, std::ptr::null_mut(), &mut len) };
        let mut buf = vec![0u8; len as usize];
        if len > 0 && unsafe { GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, buf.as_mut_ptr(), &mut len) } != 0 {
            groups = count_info_records(&buf[..(len as usize).min(buf.len())]);
        }
    }
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn sysctlbyname(name: *const std::ffi::c_char, oldp: *mut std::ffi::c_void, oldlenp: *mut usize,
                            newp: *mut std::ffi::c_void, newlen: usize) -> std::ffi::c_int;
        }
        let (mut cores, mut len) = (0i32, size_of::<i32>());
        // SAFETY: `cores` is an i32 and `len` its size, as hw.physicalcpu wants.
        let ok = unsafe { sysctlbyname(c"hw.physicalcpu".as_ptr(), (&raw mut cores).cast(), &mut len, std::ptr::null_mut(), 0) };
        if ok == 0 && cores > 0 { groups = cores as usize; }
    }
    let avail = std::thread::available_parallelism().map_or(0, |n| n.get());
    (groups > 0).then(|| if avail > 0 { groups.min(avail) } else { groups })
}

/// Records in a `GetLogicalProcessorInformationEx` buffer: each starts with its relationship and its size (two u32).
#[cfg_attr(not(windows), allow(dead_code))]
fn count_info_records(buf: &[u8]) -> usize {
    let (mut off, mut n) = (0, 0);
    while let Some(size) = buf.get(off + 4..off + 8).map(|b| u32::from_ne_bytes(b.try_into().unwrap()) as usize) {
        if size < 8 { break; }
        off += size;
        n += 1;
    }
    n
}

/// Distinct `thread_siblings_list` values under `dir` (one per physical core).
#[cfg(target_os = "linux")]
fn cpu_topology_groups(dir: &std::path::Path) -> usize {
    let groups: std::collections::BTreeSet<String> = std::fs::read_dir(dir).into_iter().flatten()
        .flatten()
        .filter_map(|e| {
            let name = e.file_name();
            let n = name.to_str()?.strip_prefix("cpu")?;
            if n.is_empty() || !n.bytes().all(|b| b.is_ascii_digit()) { return None; }
            std::fs::read_to_string(e.path().join("topology/thread_siblings_list")).ok().map(|s| s.trim().to_string())
        })
        .collect();
    groups.len()
}

const IMAGE_CACHE_MAX_BYTES: usize = 512 << 20;
const GRID_CACHE_MAX: usize = 1024;

struct ImageCache {
    entries: std::collections::VecDeque<(u64, (usize, usize), std::sync::Arc<Vec<Vec<f32>>>, usize)>,
    bytes: usize,
    max_bytes: usize,
}

impl ImageCache {
    const fn with_max_bytes(max_bytes: usize) -> Self {
        Self { entries: std::collections::VecDeque::new(), bytes: 0, max_bytes }
    }

    fn get(&mut self, key: u64) -> Option<((usize, usize), std::sync::Arc<Vec<Vec<f32>>>)> {
        let i = self.entries.iter().position(|e| e.0 == key)?;
        let e = self.entries.remove(i).unwrap();
        let out = (e.1, std::sync::Arc::clone(&e.2));
        self.entries.push_front(e);
        Some(out)
    }

    fn insert(&mut self, key: u64, grid: (usize, usize), feats: std::sync::Arc<Vec<Vec<f32>>>) {
        let sz: usize = feats.iter().map(|r| r.len() * 4).sum();
        if sz > self.max_bytes { return; }
        if let Some(i) = self.entries.iter().position(|e| e.0 == key) {
            self.bytes -= self.entries.remove(i).unwrap().3;
        }
        self.bytes += sz;
        self.entries.push_front((key, grid, feats, sz));
        while self.bytes > self.max_bytes {
            if let Some(old) = self.entries.pop_back() { self.bytes -= old.3; } else { break; }
        }
    }
}

static IMAGE_CACHE: std::sync::Mutex<ImageCache> = std::sync::Mutex::new(ImageCache::with_max_bytes(IMAGE_CACHE_MAX_BYTES));
static GRID_CACHE: std::sync::Mutex<std::collections::VecDeque<(u64, (usize, usize))>> = std::sync::Mutex::new(std::collections::VecDeque::new());

fn image_key(mmproj: &Path, src: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (mmproj, src).hash(&mut h);
    h.finish()
}

fn cache_grid(key: u64, grid: (usize, usize)) {
    let mut g = GRID_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(i) = g.iter().position(|e| e.0 == key) { g.remove(i); }
    g.push_front((key, grid));
    while g.len() > GRID_CACHE_MAX { g.pop_back(); }
}

/// The attachments of a request as the prompt sees them: one entry per image token span (an image is one span, a video
/// one per pair of frames), plus per source the stamps a video puts before its spans.
struct Media {
    grids: Vec<(usize, usize)>,
    hashes: Vec<u64>,
    /// The source (index into the request's images and videos) of each span, and the span's place within it.
    owner: Vec<usize>,
    group: Vec<usize>,
    /// Per source: a video's `<t seconds>` stamps, one per span; empty for an image.
    stamps: Vec<Vec<String>>,
    /// Per source: the bytes read while measuring it, so encoding decodes the same payload.
    raw: Vec<Option<Vec<u8>>>,
}

impl Media {
    /// The spans of the first `n` sources: grids and stamps for the prompt of a history.
    fn prefix(&self, n: usize) -> (ImageInput, &[Vec<String>]) {
        let spans = self.owner.iter().filter(|&&o| o < n).count();
        (ImageInput { grids: self.grids[..spans].to_vec(), embeddings: vec![], hashes: vec![] }, &self.stamps[..n])
    }
}

const VIDEO_LAYOUT_CACHE_MAX: usize = 32;
static VIDEO_LAYOUT_CACHE: std::sync::Mutex<std::collections::VecDeque<(u64, vision::video::VideoLayout)>> = std::sync::Mutex::new(std::collections::VecDeque::new());

/// The cache key of group `g` of the video keyed `key`: hashing the source once, not once a group.
fn video_group_key(key: u64, g: usize) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (key, "video-group", g).hash(&mut h);
    h.finish()
}

/// Compute the merged token grid `(nx, ny)` and cache hash of every span of `images` without running the vision
/// encoder. An entry of `images` is an image, or a video (`chat::VIDEO_TAG`) that is probed, not decoded.
/// When `keep_raw` is true, each cold miss reads the source once and returns its raw bytes so encoding decodes
/// the exact same payload without re-fetching URLs or re-reading files.
fn media_grids(mmproj: &Path, images: &[String], keep_raw: bool) -> anyhow::Result<Media> {
    let mut projector = None;
    let mut m = Media { grids: vec![], hashes: vec![], owner: vec![], group: vec![], stamps: vec![], raw: vec![] };
    for (si, src) in images.iter().enumerate() {
        let key = image_key(mmproj, src);
        if let Some(url) = rusting_strata::chat::video_source(src) {
            let cached = {
                let mut c = VIDEO_LAYOUT_CACHE.lock().unwrap_or_else(|e| e.into_inner());
                c.iter().position(|e| e.0 == key).map(|i| { let e = c.remove(i).unwrap(); c.push_front(e.clone()); e.1 })
            };
            let (layout, bytes) = match cached {
                Some(l) => (l, None),
                None => {
                    let projector = match &mut projector { Some(p) => p, None => projector.insert(VisionProjector::open(mmproj)?) };
                    let bytes = vision::load_remote_bytes(url, vision::video::max_video_bytes()).context("video")?;
                    let layout = vision::video::layout(projector, &vision::VideoSource::Bytes(std::sync::Arc::from(bytes.as_slice())))?;
                    let mut c = VIDEO_LAYOUT_CACHE.lock().unwrap_or_else(|e| e.into_inner());
                    c.push_front((key, layout.clone()));
                    c.truncate(VIDEO_LAYOUT_CACHE_MAX);
                    (layout, keep_raw.then_some(bytes))
                }
            };
            for g in 0..layout.stamps.len() {
                m.grids.push(layout.grid);
                m.hashes.push(video_group_key(key, g));
                m.owner.push(si);
                m.group.push(g);
            }
            m.stamps.push(layout.stamps);
            m.raw.push(bytes);
            continue;
        }
        let hit = {
            let mut g = GRID_CACHE.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(i) = g.iter().position(|e| e.0 == key) {
                let e = g.remove(i).unwrap();
                g.push_front(e);
                Some(e.1)
            } else {
                None
            }
        };
        let (grid, bytes) = match hit {
            Some(grid) => (grid, None),
            None => {
                let projector = match &mut projector { Some(p) => p, None => projector.insert(VisionProjector::open(mmproj)?) };
                let (w, h, bytes) = if keep_raw {
                    let bytes = vision::load_bytes(src)?;
                    let (w, h) = vision::dimensions_from_bytes(&bytes)?;
                    (w, h, Some(bytes))
                } else {
                    let (w, h) = vision::image_dimensions(src)?;
                    (w, h, None)
                };
                let grid = projector.count_tokens(w, h)?;
                cache_grid(key, grid);
                (grid, bytes)
            }
        };
        m.grids.push(grid);
        m.hashes.push(key);
        m.owner.push(si);
        m.group.push(0);
        m.stamps.push(vec![]);
        m.raw.push(bytes);
    }
    Ok(m)
}

/// Encode only the spans marked `needed` that are not already in `IMAGE_CACHE`, calling `reserve_vram` once with
/// the peak VRAM required (when GPU vision is enabled) so `--vram-margin 0` can still run on the GPU.
/// A video is decoded and encoded whole, once, and every one of its groups is cached.
fn encode_images_for<F>(
    mmproj: &Path,
    images: &[String],
    media: &Media,
    needed: &[bool],
    reserve_vram: F,
) -> anyhow::Result<Vec<Vec<Vec<f32>>>>
where
    F: FnOnce(usize, &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()>,
{
    let (grids, hashes) = (&media.grids, &media.hashes);
    let mut out: Vec<Vec<Vec<f32>>> = vec![Vec::new(); grids.len()];
    let mut missing: Vec<usize> = Vec::new();
    {
        let mut cache = IMAGE_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        for (i, &key) in hashes.iter().enumerate() {
            if !needed[i] { continue; }
            if let Some((grid, feats)) = cache.get(key) {
                anyhow::ensure!(grid == grids[i] && feats.len() == grids[i].0 * grids[i].1,
                    "cached image grid {}x{} does not match prompt grid {}x{}", grid.0, grid.1, grids[i].0, grids[i].1);
                out[i] = (*feats).clone();
            } else {
                missing.push(i);
            }
        }
    }
    if missing.is_empty() { return Ok(out); }
    // Deduplicate missing images by cache key so repeated images in one prompt are encoded once.
    let mut unique: Vec<usize> = Vec::new();
    for &i in &missing {
        if !unique.iter().any(|&j| hashes[j] == hashes[i]) { unique.push(i); }
    }
    let projector = VisionProjector::open(mmproj)?;
    let vram_need = if vision::gpu_enabled() {
        unique.iter().map(|&i| projector.vram_bytes(grids[i].0, grids[i].1)).max().unwrap_or(0)
    } else {
        0
    };
    let mut encoded: Vec<(u64, (usize, usize), std::sync::Arc<Vec<Vec<f32>>>)> = Vec::with_capacity(unique.len());
    reserve_vram(vram_need, &mut || {
        let mut videos_done: Vec<usize> = Vec::new();
        for &i in &unique {
            let si = media.owner[i];
            if let Some(url) = rusting_strata::chat::video_source(&images[si]) {
                if videos_done.contains(&si) { continue; }
                videos_done.push(si);
                let bytes = match media.raw.get(si).and_then(|b| b.as_deref()) {
                    Some(b) => b.to_vec(),
                    None => vision::load_remote_bytes(url, vision::video::max_video_bytes()).context("video")?,
                };
                let t0 = Instant::now();
                let video = vision::encode_video(&projector, &vision::VideoSource::Bytes(std::sync::Arc::from(bytes)))?;
                // The spans of one source are consecutive: this video's first, then one for each group.
                let first = i - media.group[i];
                anyhow::ensure!(video.groups.len() == media.stamps[si].len() && video.groups.iter().all(|g| (g.nx, g.ny) == grids[first]),
                    "video changed between size check and encode ({} groups vs {})", video.groups.len(), media.stamps[si].len());
                say!("video: {} groups of {}x{} tokens encoded in {:.1} s", video.groups.len(), grids[first].0, grids[first].1, t0.elapsed().as_secs_f64());
                for (g, grp) in video.groups.into_iter().enumerate() {
                    encoded.push((hashes[first + g], grids[first + g], std::sync::Arc::new(grp.embeddings)));
                }
                continue;
            }
            let img = match media.raw.get(si).and_then(|b| b.as_deref()) {
                Some(bytes) => vision::decode_bytes(bytes)?,
                None => vision::load_image(&images[si])?,
            };
            let t0 = Instant::now();
            let (feats, nx, ny) = vision::encode_image(&projector, &img)?;
            anyhow::ensure!((nx, ny) == grids[i] && feats.len() == grids[i].0 * grids[i].1,
                "image changed between size check and encode ({}x{} vs {}x{})", nx, ny, grids[i].0, grids[i].1);
            say!("image: {nx}x{ny} tokens encoded in {:.1} s", t0.elapsed().as_secs_f64());
            encoded.push((hashes[i], (nx, ny), std::sync::Arc::new(feats)));
        }
        Ok(())
    })?;
    {
        let mut cache = IMAGE_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        for &(key, grid, ref feats) in &encoded {
            cache.insert(key, grid, std::sync::Arc::clone(feats));
            cache_grid(key, grid);
        }
    }
    for i in missing {
        let key = hashes[i];
        if let Some((_, _, feats)) = encoded.iter().find(|e| e.0 == key) {
            out[i] = (**feats).clone();
        }
    }
    Ok(out)
}

/// Decode and encode every `--image` with the projector at `mmproj`. Encodings are kept in a bounded LRU cache.
fn load_images(mmproj: &Path, images: &[String]) -> anyhow::Result<ImageInput> {
    let media = media_grids(mmproj, images, true)?;
    let needed = vec![true; media.grids.len()];
    let embeddings = encode_images_for(mmproj, images, &media, &needed, |_, f| f())?;
    Ok(ImageInput { grids: media.grids, embeddings, hashes: media.hashes })
}

/// Decode and encode one `--video` with the projector at `mmproj`. Each group's embeddings become one image span
/// (all groups reuse the `<|image_pad|>` id) and its stamp line, returned apart.
fn load_video(mmproj: &Path, path: &Path) -> anyhow::Result<(ImageInput, Vec<String>)> {
    let path = vision::video::check_local_path(&path.to_string_lossy())?;
    let projector = VisionProjector::open(mmproj)?;
    let t0 = Instant::now();
    let video = vision::encode_video(&projector, &vision::VideoSource::Path(path.clone()))?;
    let (nx, ny) = video.groups.first().map_or((0, 0), |g| (g.nx, g.ny));
    let input = ImageInput {
        grids: video.groups.iter().map(|g| (g.nx, g.ny)).collect(),
        embeddings: video.groups.iter().map(|g| g.embeddings.clone()).collect(),
        hashes: video.groups.iter().enumerate().map(|(g, _)| image_key(mmproj, &format!("{}#video{g}", path.display()))).collect(),
    };
    let stamps: Vec<String> = video.groups.iter().map(|g| g.stamp.clone()).collect();
    say!("video: {} groups of {nx}x{ny} tokens in {:.1} s", input.grids.len(), t0.elapsed().as_secs_f64());
    Ok((input, stamps))
}

/// Put each group's stamp and vision tokens where the prompt has `<video>` (before it without a placeholder).
fn build_video_prompt(tok: &Tokenizer, input: &ImageInput, stamps: &[String], prompt: &str) -> anyhow::Result<vision::Prompt> {
    let n_mark = prompt.matches("<video>").count();
    anyhow::ensure!(n_mark <= 1, "prompt has {n_mark} <video> placeholders for one --video");
    let (before, after) = prompt.split_once("<video>").unwrap_or(("", prompt));
    vision::video::video_prompt(tok, before, stamps, after, &input.grids)
}

/// Expand `<image>` placeholders into the projector's vision tokens and assign M-RoPE positions.
fn build_image_prompt(tok: &Tokenizer, input: &ImageInput, images: &[String], prompt: &str) -> anyhow::Result<vision::Prompt> {
    build_media_prompt(tok, input, &vec![Vec::new(); images.len()], prompt)
}

/// Like `build_image_prompt` for sources that may be videos: `stamps` has one entry per source, and a video's entry
/// puts each group's `<t seconds>` line before its vision tokens, as llama.cpp's mtmd lays out a Qwen3-VL video.
fn build_media_prompt(tok: &Tokenizer, input: &ImageInput, stamps: &[Vec<String>], prompt: &str) -> anyhow::Result<vision::Prompt> {
    let (start, end, pad) = (
        tok.token_id("<|vision_start|>").context("tokenizer has no <vision_start|>")?,
        tok.token_id("<|vision_end|>").context("tokenizer has no <vision_end|>")?,
        tok.token_id("<|image_pad|>").context("tokenizer has no <image_pad|>")?,
    );
    let tokens = "<|vision_start|><|image_pad|><|vision_end|>";
    let unit = |s: &Vec<String>| if s.is_empty() { tokens.to_string() } else { s.iter().map(|t| format!("{t}{tokens}")).collect() };
    let mark = rusting_strata::chat::image_mark(prompt);
    let n_mark = if stamps.is_empty() { 0 } else { prompt.matches(mark).count() };
    // The text around each attachment is tokenized apart from it, as mtmd does with its chunks: a space before a
    // stamp must not merge with the stamp's `<`.
    let mut ids = Vec::new();
    if n_mark == 0 {
        for s in stamps { ids.extend(tok.encode(&unit(s))?); }
        ids.extend(tok.encode(prompt)?);
    } else {
        anyhow::ensure!(n_mark == stamps.len(), "prompt has {n_mark} <image> placeholder(s) for {} --image(s)", stamps.len());
        for (i, part) in prompt.split(mark).enumerate() {
            if i > 0 { ids.extend(tok.encode(&unit(&stamps[i - 1]))?); }
            ids.extend(tok.encode(part)?);
        }
    }
    vision::expand_images(&ids, start, end, pad, &input.grids)
}

/// The negative log-likelihood of `tok` under `logits`, and in `row` the log-probabilities as llama-perplexity stores
/// them: scale and minimum as two f32, then each logit as a u16 step over the 16 nats below the largest (0 below
/// that), padded to an even count. Same arithmetic as its `log_softmax`.
fn log_probs(logits: &[f32], tok: u32, row: &mut Vec<u16>) -> f64 {
    let max = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let min = logits.iter().fold(f32::INFINITY, |a, &b| a.min(b)).max(max - 16.0);
    let lse = logits.iter().map(|&x| (x - max).exp() as f64).sum::<f64>().ln() as f32;
    let scale = (max - min) / 65535.0;
    row.clear();
    for f in [scale, min - max - lse] { let b = f.to_bits(); row.extend([b as u16, (b >> 16) as u16]); }
    row.extend(logits.iter().map(|&x| if scale != 0.0 && x > min { ((x - min) * (1.0 / scale)).round_ties_even() as u16 } else { 0 }));
    if logits.len() % 2 == 1 { row.push(0); }
    (max + lse - logits[tok as usize]) as f64
}

/// A chunk as `perplexity` runs it: with a BOS id, BOS in place of its first token, as llama-perplexity does where the
/// vocabulary asks for one.
fn ppl_chunk(c: &[u32], bos: Option<u32>) -> Vec<u32> {
    let mut c = c.to_vec();
    if let (Some(b), Some(t)) = (bos, c.first_mut()) { *t = b; }
    c
}

/// Whether a load failed for VRAM: the driver's out-of-memory error (CUDA, HIP, Vulkan) or `GpuModel::load`'s check
/// that the loaded model leaves the margin free.
fn vram_short(e: &anyhow::Error) -> bool {
    let s = format!("{e:#}").to_lowercase();
    ["out_of_memory", "out of memory", "outofmemory", "out_of_device_memory", "of vram free, under the"].iter().any(|k| s.contains(k))
}
const LOAD_HINT: &str = "loading the model onto the GPU failed (if VRAM ran out: lower --ctx, add --kv q8, or close programs using VRAM)";

/// Default speculative draft cap when routed MoE experts are partially offloaded: verifying 4 tokens (1 + 3 drafts)
/// avoids the ~2x host expert miss jump seen at 8 tokens (1 + 7 drafts) on CUDA while keeping explicit `--mtp` and
/// calibrated values intact (applies to MTP, DFlash, and standalone draft models).
const PARTIAL_MOE_DEFAULT_MTP: usize = 3;

fn cap_default_mtp(mtp: usize, mtp_given: bool, mtp_cal: bool, offloaded_moe: bool) -> usize {
    if !mtp_given && !mtp_cal && offloaded_moe { mtp.min(PARTIAL_MOE_DEFAULT_MTP) } else { mtp }
}

/// Settle the flag combinations that cannot all take effect: an invalid request (`--parallel` outside 1..=255) is an
/// error; a feature that cannot run is turned off with one message naming the flag and the reason. `parallel` 0 means
/// "not set" (commands other than `serve`), treated as one slot. Returns the notices, the slots in effect and the MTP
/// drafts in effect.
fn resolve_flags(gpu: bool, parallel: usize, mtp: usize, n_nextn: usize) -> anyhow::Result<(Vec<String>, usize, usize)> {
    let p = parallel.max(1);
    anyhow::ensure!((1..=255).contains(&p), "--parallel {parallel}: 1 to 255 slots");
    let mut notes = vec![];
    if !gpu {
        if p > 1 { notes.push(format!("--parallel {p}: requires --gpu (the CPU answers one request at a time)")); }
        if mtp > 0 { notes.push(format!("--mtp {mtp}: requires --gpu: decoding without drafts")); }
        return Ok((notes, p, 0));
    }
    let why = if mtp == 0 { None }
        else if n_nextn == 0 { Some("this model has no MTP head") }
        else { None };
    let mut k = mtp;
    if let Some(why) = why { notes.push(format!("--mtp {mtp}: {why}: decoding without drafts")); k = 0; }
    Ok((notes, p, k))
}

/// Calibration file for `model` on `backend` and `devices`; CUDA keeps the original name, and a run on several
/// devices has its own file (`-dev0-1`), so it does not replace the one-GPU calibration.
fn calibration_path(model: &Path, backend: &str, devices: &[usize]) -> PathBuf {
    let stem = model.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
    let mut sfx = if backend == "cuda" { String::new() } else { format!("-{backend}") };
    if devices.len() > 1 { sfx += &format!("-dev{}", devices.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("-")); }
    rusting_strata::expert_cache::cache_dir().join(format!("strata-{stem}{sfx}.json"))
}

fn sanitize_cache_stem(raw: &str) -> String {
    const MAX_BYTES: usize = 120;
    let mut out = String::with_capacity(raw.len().min(MAX_BYTES));
    for ch in raw.chars() {
        let safe = if ch.is_control() || matches!(ch, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*') {
            '_'
        } else {
            ch
        };
        if out.len() + safe.len_utf8() > MAX_BYTES {
            break;
        }
        out.push(safe);
    }
    let trimmed = out.trim_matches(|c: char| c == '.' || c.is_whitespace());
    if trimmed.is_empty() {
        "model".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Resolve `--prompt-cache PATH` for `model`: an existing directory or a path ending in a directory separator holds one
/// `<model>-<hash>.stratapc` file per model path (issue #327); any other path stays a single file.
fn prompt_cache_path(cache: &Path, model: &Path) -> PathBuf {
    let is_dir = cache.is_dir() || {
        let bytes = cache.as_os_str().as_encoded_bytes();
        bytes.ends_with(b"/") || (cfg!(windows) && bytes.ends_with(b"\\"))
    };
    if !is_dir {
        return cache.to_path_buf();
    }
    let safe = sanitize_cache_stem(&stem(model));
    let id_path = std::fs::canonicalize(model).unwrap_or_else(|_| model.to_path_buf());
    let hash = rusting_strata::gguf::fnv1a64(id_path.as_os_str().as_encoded_bytes());
    cache.join(format!("{safe}-{hash:016x}.stratapc"))
}

/// The calibration file at `path`, or null when it was measured on another file with the model's name (`warn` says so).
fn read_calibration(model: &Path, path: &Path, backend: &str, warn: bool) -> serde_json::Value {
    let v: serde_json::Value = std::fs::read(path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    if let Some(other) = v["backend"].as_str().filter(|&b| b != backend) {
        if warn { say!("warning: {} measured on {other}, ignoring for {backend}", path.display()); }
        return serde_json::Value::Null;
    }
    if let Some(n) = v["bytes"].as_u64().filter(|&n| std::fs::metadata(model).is_ok_and(|m| m.len() != n)) {
        if warn { say!("warning: {} was measured on another file with this name ({n} bytes): ignored", path.display()); }
        return serde_json::Value::Null;
    }
    v
}

/// The layer shares of `--split` or, without the flag, of `STRATA_SPLIT`, for `n` devices (`None`: not given, or one
/// device).
fn split_arg(flag: Option<&str>, n: usize) -> anyhow::Result<Option<Vec<f64>>> {
    let Some(s) = flag.map(String::from).or_else(|| std::env::var("STRATA_SPLIT").ok()).filter(|s| !s.is_empty() && n > 1) else { return Ok(None) };
    rusting_strata::gpu_model::split_shares(&s, n).map(Some)
}

/// The layers per device that `calibrate` chose, if file `v` has them for these devices: the same GPU indices and
/// names (`Backend::device`) in the same `--device` order.
fn calibrated_split(v: &serde_json::Value, devices: &[usize], gpus: &[String]) -> Option<Vec<f64>> {
    let s = &v["split"];
    if s["devices"] != json!(devices) || s["gpus"] != json!(gpus) { return None; }
    let l: Vec<f64> = s["layers"].as_array()?.iter().filter_map(|x| x.as_f64()).filter(|&x| x > 0.0).collect();
    (l.len() == devices.len()).then_some(l)
}

/// Whether calibration file `v` may be used on `gpu` (`Backend::device`). A file names the GPU it was measured on;
/// one without a name (written before that was recorded, or the driver gave none) is accepted.
fn calibration_fits(v: &serde_json::Value, gpu: &str) -> bool {
    v["gpu"].as_str().is_none_or(|g| g.is_empty() || gpu.is_empty() || g == gpu)
}

/// Values a calibrated chunk may write to the environment. An explicit value set by the user must win, so the
/// caller skips names that are already present.
/// OpenAI stream deltas for tool calls (issue 122): a call not sent yet goes out with its id and name, then the part
/// of its arguments past what `sent` holds. Arguments that do not start with what was sent add nothing.
fn call_deltas(calls: &[(String, String)], sent: &mut Vec<String>) -> Vec<serde_json::Value> {
    let mut v = Vec::new();
    for (k, (f, a)) in calls.iter().enumerate() {
        if k == sent.len() {
            v.push(json!({"index": k, "id": serve::call_id(), "type": "function", "function": {"name": f, "arguments": ""}}));
            sent.push(String::new());
        }
        if a.len() > sent[k].len() && a.starts_with(sent[k].as_str()) {
            v.push(json!({"index": k, "function": {"arguments": &a[sent[k].len()..]}}));
            sent[k] = a.clone();
        }
    }
    v
}

/// The OpenAI finish reason and recognized tool calls of a finished reply (issue 42). Pure seam shared by the
/// response writer and its tests: no I/O, no model state, no behavior change. `tools_enabled` mirrors the request's
/// tool choice: an absent choice enables parsing, only `"none"` (or no tools) disables it; `stop` says the reply
/// ended naturally rather than at a token cap.
fn tool_outcome(text: &str, tpl: &Template, tools: &[rusting_strata::chat::Json], tools_enabled: bool, stop: bool)
    -> (&'static str, Option<(String, Vec<(String, String)>)>) {
    let full = if tools_enabled { tpl.parse_calls(text, tools) } else { None };
    let whole = full.is_some();
    let calls = full.or_else(|| tpl.finished_calls(text, tools).filter(|_| tools_enabled));
    let called = calls.is_some() && (whole || stop);
    let finish = if called { "tool_calls" } else if stop { "stop" } else { "length" };
    (finish, calls)
}

/// OpenAI assistant message for recognized tool calls (issue 42), used by the non-stream response writer. Pure so
/// the response-mapping tests can assert the exact payload without a server or GPU. Stream deltas come from
/// `call_deltas`, the same helper the SSE path uses. Call ids come from `serve::call_id()`, unique across requests
/// and server restarts.
fn openai_calls((content, calls): &(String, Vec<(String, String)>), think_open: bool) -> serde_json::Value {
    let c: Vec<_> = calls.iter().map(|(f, a)| {
        json!({"id": serve::call_id(), "type": "function", "function": {"name": f, "arguments": a}})
    }).collect();
    // The text before the calls opens with reasoning when the prompt ended in an open think block.
    let (r, a) = split_think(think_open, content);
    let mut m = json!({"role": "assistant", "content": if a.is_empty() { None } else { Some(a) }, "tool_calls": c});
    if !r.is_empty() { m["reasoning_content"] = r.into(); }
    m
}

#[cfg(test)]
mod call_id_tests {
    use super::*;

    #[test]
    fn streamed_call_delta_ids_survive_history_sent_back_after_a_tool_call() {
        // The server emits a unique call id on the first delta of each streamed call.
        let mut sent = vec![];
        let deltas = call_deltas(&[("calc".into(), r#"{"x":1}"#.into()), ("noop".into(), "{}".into())], &mut sent);
        let ids: Vec<_> = deltas.iter().filter_map(|d| d["id"].as_str().map(str::to_owned)).collect();
        assert_eq!(ids.len(), 2);
        assert_ne!(ids[0], ids[1]);
        assert!(ids.iter().all(|id| id.starts_with("call_")));
        for (k, want) in [r#"{"x":1}"#, "{}"].into_iter().enumerate() {
            let joined: String = deltas.iter()
                .filter(|d| d["index"].as_u64() == Some(k as u64))
                .filter_map(|d| d["function"]["arguments"].as_str())
                .collect();
            assert_eq!(joined, want);
        }
        // The client rebuilds the assistant message from those deltas and sends it back with both results.
        let body = json!({"messages": [
            {"role": "user", "content": "do it"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": ids[0], "type": "function", "function": {"name": "calc", "arguments": r#"{"x":1}"#}},
                {"id": ids[1], "type": "function", "function": {"name": "noop", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": ids[0], "content": "a"},
            {"role": "tool", "tool_call_id": ids[1], "content": "b"}
        ]});
        let req = serve::chat_request(body.to_string().as_bytes()).unwrap();
        let ctx = req.jinja_context(true, true, true).unwrap();
        let out = ctx["messages"].as_array().unwrap();
        assert_eq!(out[1]["tool_calls"][0]["id"], ids[0]);
        assert_eq!(out[1]["tool_calls"][1]["id"], ids[1]);
        assert_eq!(out[2]["tool_call_id"], ids[0]);
        assert_eq!(out[3]["tool_call_id"], ids[1]);
    }
}

/// Issue 42: response-mapping contract for structured tool replies on the main engine. CPU-only, no server or model:
/// the tests go through the same pure seams (`tool_outcome`, `openai_calls`, `call_deltas`) the response writer uses.
#[cfg(test)]
mod tool_reply_tests {
    use super::*;
    use rusting_strata::chat::{Json, Template};

    /// One tool whose `x` is an integer, so XML values parse as JSON numbers (`chat::xml_value`).
    fn tools() -> Vec<Json> {
        vec![serde_json::from_str(
            r#"{"type":"function","function":{"name":"calc","parameters":{"type":"object","properties":{"x":{"type":"integer"}}}}}"#,
        ).unwrap()]
    }

    #[test]
    fn xml_tool_call_maps_to_non_stream_openai_message() {
        let text = "Here you go.\n<tool_call>\n<function=calc>\n<parameter=x>\n2\n</parameter>\n</function>\n</tool_call>";
        let (finish, calls) = tool_outcome(text, &Template::Xml, &tools(), true, true);
        assert_eq!(finish, "tool_calls");
        let calls = calls.unwrap();
        assert_eq!(calls.0, "Here you go.");
        assert_eq!(calls.1, vec![("calc".to_string(), r#"{"x": 2}"#.to_string())]);

        let message = openai_calls(&calls, false);
        assert_eq!(message["role"], serde_json::json!("assistant"));
        assert_eq!(message["content"], serde_json::json!("Here you go."));
        let id = message["tool_calls"][0]["id"].as_str().expect("call id");
        assert!(id.starts_with("call_"), "unique call id, got {id:?}");
        assert_eq!(message["tool_calls"][0]["type"], serde_json::json!("function"));
        assert_eq!(message["tool_calls"][0]["function"]["name"], serde_json::json!("calc"));
        assert_eq!(message["tool_calls"][0]["function"]["arguments"], serde_json::json!(r#"{"x": 2}"#));
    }

    #[test]
    fn json_tool_call_maps_to_non_stream_openai_message() {
        let text = "Here you go.\n<tool_call>\n{\"name\": \"calc\", \"arguments\": {\"x\": 2}}\n</tool_call>";
        let tpl = Template::Json { reasoning: false, hybrid: false };
        let (finish, calls) = tool_outcome(text, &tpl, &tools(), true, true);
        assert_eq!(finish, "tool_calls");
        let calls = calls.unwrap();
        assert_eq!(calls.1, vec![("calc".to_string(), r#"{"x": 2}"#.to_string())]);

        let message = openai_calls(&calls, false);
        let id = message["tool_calls"][0]["id"].as_str().expect("call id");
        assert!(id.starts_with("call_"), "unique call id, got {id:?}");
        assert_eq!(message["tool_calls"][0]["function"]["name"], serde_json::json!("calc"));
        assert_eq!(message["tool_calls"][0]["function"]["arguments"], serde_json::json!(r#"{"x": 2}"#));
    }

    #[test]
    fn tool_calls_emit_structured_openai_stream_deltas_for_xml_and_json() {
        for (text, tpl) in [
            ("<tool_call>\n<function=calc>\n<parameter=x>\n2\n</parameter>\n</function>\n</tool_call>", Template::Xml),
            ("<tool_call>\n{\"name\": \"calc\", \"arguments\": {\"x\": 2}}\n</tool_call>", Template::Json { reasoning: false, hybrid: false }),
        ] {
            let (finish, calls) = tool_outcome(text, &tpl, &tools(), true, true);
            assert_eq!(finish, "tool_calls");
            let mut sent = Vec::new();
            let deltas = call_deltas(&calls.unwrap().1, &mut sent);
            let first = &deltas[0];
            assert_eq!(first["index"], serde_json::json!(0));
            assert!(first["id"].as_str().is_some_and(|id| id.starts_with("call_")), "unique call id: {first:?}");
            assert_eq!(first["function"]["name"], serde_json::json!("calc"));
            assert_eq!(first["function"]["arguments"], serde_json::json!(""));
            let joined: String = deltas.iter()
                .filter(|d| d["index"] == serde_json::json!(0))
                .filter_map(|d| d["function"]["arguments"].as_str())
                .collect();
            assert_eq!(serde_json::from_str::<serde_json::Value>(&joined).unwrap(), serde_json::json!({"x": 2}));
            // The handler wraps each delta as {"tool_calls": [delta]} in the SSE chunk.
            let payload = json!({"tool_calls": [first]});
            assert_eq!(payload["tool_calls"][0]["id"], first["id"]);
        }
    }

    /// An unrecognized reply format is not an HTTP error: the markup goes out as assistant content and the
    /// finish reason stays `stop`/`length` (JSON inside `<tool_call>` while the XML parser is selected).
    #[test]
    fn unrecognized_reply_format_falls_back_to_plain_content() {
        let text = "Here is the result: <tool_call>{\"name\":\"calc\",\"arguments\":{\"x\":2}}</tool_call>";
        for stop in [true, false] {
            let (finish, calls) = tool_outcome(text, &Template::Xml, &tools(), true, stop);
            assert!(calls.is_none(), "the XML parser must not read JSON-in-<tool_call> as a call");
            assert_eq!(finish, if stop { "stop" } else { "length" });
            // What the non-stream branch sends when `calls` is None (hold.text via split_think).
            let (_, answer) = split_think(false, text);
            assert_eq!(answer, text);
            assert!(answer.contains("<tool_call>"), "the markup is returned as content");
        }
    }

    /// With tool parsing disabled (no tools / tool_choice none) a well-formed XML call stays plain content.
    #[test]
    fn tool_parsing_disabled_keeps_calls_as_content() {
        let text = "<tool_call>\n<function=calc>\n<parameter=x>\n2\n</parameter>\n</function>\n</tool_call>";
        let (finish, calls) = tool_outcome(text, &Template::Xml, &tools(), false, true);
        assert!(calls.is_none());
        assert_eq!(finish, "stop");
    }
}


/// Turns a calibration `avx_vnni` value into the process override the kernels read.
///
/// `0` forces the stock AVX2 path. `1` leaves the runtime default (VNNI on when the CPU has it).
/// A missing key leaves the environment unchanged. `STRATA_CALIB_CHILD` and an already-set
/// `STRATA_NO_AVXVNNI` win, so a measurement sample and a user override are not rewritten.
fn apply_calibrated_avx_vnni(v: &serde_json::Value) {
    if std::env::var_os("STRATA_CALIB_CHILD").is_some() || std::env::var_os("STRATA_NO_AVXVNNI").is_some() {
        return;
    }
    if v["avx_vnni"].as_u64() == Some(0) {
        // SAFETY: called during model open, before worker threads read the kernels' OnceLock.
        unsafe { std::env::set_var("STRATA_NO_AVXVNNI", "1"); }
    }
}

/// Writes `avx_vnni` when this run measured it, and drops a stale value when it did not.
fn set_calibrated_avx_vnni(v: &mut serde_json::Value, knobs: &Knobs) {
    match knobs.i("avx_vnni") {
        Some(n) => v["avx_vnni"] = json!(n),
        None => { if let Some(o) = v.as_object_mut() { o.remove("avx_vnni"); } }
    }
}

/// Picks AVX-VNNI unless the stock AVX2 path beats it by [`calibrate::MIN_GAIN`].
///
/// The default without a calibration file is VNNI on, so AVX2 has to clear the same 2 % bar as a
/// thread-count change. A missing or non-positive score keeps the default.
fn pick_avx_vnni(vnni: f64, avx2: f64) -> usize {
    if vnni > 0.0 && avx2 > vnni * calibrate::MIN_GAIN { 0 } else { 1 }
}

fn chunk_env_updates(n: usize, present: impl Fn(&str) -> bool) -> Vec<(&'static str, String)> {
    if !(1..=(1 << 20)).contains(&n) { return vec![]; }
    ["STRATA_DS_CHUNK", "STRATA_GLM_CHUNK", "STRATA_G4_CHUNK", "STRATA_NEMO_CHUNK"].into_iter()
        .filter(|k| !present(k))
        .map(|k| (k, n.to_string()))
        .collect()
}

impl Engine {
    fn load_text_model<'a>(&self, g: &'a Gguf, aux: Option<&'a Gguf>) -> anyhow::Result<TextModel<'a>> {
        if spark::is(g) { return Ok(TextModel::Spark(g)); }
        self.load_inference_model(g, aux).map(TextModel::Standard)
    }

    fn text_runner<'a>(&mut self, model: &'a TextModel<'a>, path: &Path) -> anyhow::Result<Runner<'a>> {
        match model {
            TextModel::Standard(m) => self.runner(m, path),
            TextModel::Spark(g) => Ok(Runner::Spark(Box::new(if self.gpu {
                spark::Spark::new_cuda(g, self.ctx, self.device.first().copied().unwrap_or(0))?
            } else { spark::Spark::new(g, self.ctx)? }))),
        }
    }

    fn load_inference_model<'a>(&self, g: &'a Gguf, aux: Option<&'a Gguf>) -> anyhow::Result<Model<'a>> {
        let cfg = ModelConfig::from_gguf(g)?;
        let rope = self.rope_params(&cfg)?;
        #[cfg_attr(not(feature = "cvec"), allow(unused_mut))]
        let mut m = Model::load_with_matvec_rope(g, aux, &self.lora_specs(), self.fast_cpu && !self.gpu, rope)?;
        #[cfg(feature = "cvec")]
        if let Some(spec) = self.cvec_spec()? {
            let host = rusting_strata::cvec::CvecHost::load(&spec, m.cfg.n_layer, m.cfg.n_embd, &m.cfg.arch)?;
            m.set_cvec(host);
        }
        Ok(m)
    }

    #[cfg(feature = "cvec")]
    fn install_own_cvec(&self, arch: &str) -> anyhow::Result<Option<rusting_strata::cvec::ActiveGuard>> {
        if matches!(arch, "gemma4" | "glm5-next" | "deepseek41" | rusting_strata::hy4::ARCH) {
            Ok(self.cvec_spec()?.map(rusting_strata::cvec::install_spec))
        } else {
            Ok(None)
        }
    }

    /// The RoPE plan the CLI asked for, or `None` to keep the GGUF's own (`{arch}.rope.scaling.*`).
    fn rope_params(&self, cfg: &ModelConfig) -> anyhow::Result<Option<rusting_strata::rope::RopeParams>> {
        let Some(kind) = self.rope_scaling.as_deref() else {
            if self.rope_scale.is_some() || self.yarn_orig_ctx.is_some() {
                anyhow::bail!("--rope-scale/--yarn-orig-ctx need --rope-scaling yarn or linear");
            }
            return Ok(None);
        };
        let factor = self.rope_scale.unwrap_or(1.0);
        let rope = match kind {
            "none" => rusting_strata::rope::RopeParams::plain(cfg.rope.base, cfg.n_rot),
            "linear" => rusting_strata::rope::RopeParams::linear(cfg.rope.base, cfg.n_rot, factor)?,
            "yarn" => {
                let orig = self.yarn_orig_ctx.context("--rope-scaling yarn needs --yarn-orig-ctx (the trained context, e.g. 262144)")?;
                rusting_strata::rope::RopeParams::yarn(cfg.rope.base, cfg.n_rot, orig, factor, self.yarn_beta_fast, self.yarn_beta_slow)?
            }
            other => anyhow::bail!("unknown --rope-scaling {other}"),
        };
        say!("rope: {kind}, factor {factor}, corr [{:.0}, {:.0}], {} dims", rope.corr[0], rope.corr[1], cfg.n_rot);
        Ok(Some(rope))
    }

    pub fn lora_specs(&self) -> Vec<(String, f32)> {
        self.lora.iter().map(|s| {
            if let Some(idx) = s.rfind(':') {
                if let Ok(scale) = s[idx+1..].parse::<f32>() {
                    return (s[..idx].to_string(), scale);
                }
            }
            (s.clone(), 1.0)
        }).collect()
    }

    #[cfg(feature = "cvec")]
    fn cvec_spec(&self) -> anyhow::Result<Option<rusting_strata::cvec::CvecSpec>> {
        if self.control_vector.is_empty() && self.control_vector_scaled.is_empty() {
            return Ok(None);
        }
        let mut files = Vec::new();
        for f in &self.control_vector {
            files.push((f.clone(), 1.0f32));
        }
        for raw in &self.control_vector_scaled {
            if raw.contains(',') {
                let parts: Vec<&str> = raw.split(',').collect();
                let parsed: anyhow::Result<Vec<_>> = parts.iter().map(|p| rusting_strata::cvec::parse_scaled_item(p)).collect();
                if let Ok(items) = parsed {
                    files.extend(items);
                    continue;
                }
            }
            files.push(rusting_strata::cvec::parse_scaled_item(raw)?);
        }
        let first = self.control_vector_layer_range.first().copied();
        let last = self.control_vector_layer_range.get(1).copied();
        Ok(Some(rusting_strata::cvec::CvecSpec {
            files,
            first,
            last,
            mode: self.cvec_mode,
            dir: self.cvec_dir.clone(),
            default_on: !self.cvec_off,
        }))
    }
}

/// Expert-cache counters summed over the GPU parts (`Runner::finish` and the benchmark JSON share them).
#[derive(Debug, Clone, Copy, PartialEq)]
struct ExpertStats {
    hits: usize,
    misses: usize,
    swaps: usize,
    resident: usize,
    total: usize,
    bytes_per_token: usize,
    /// At least one part has an expert cache.
    cached: bool,
    /// Every part with a cache takes the fully-resident fast path.
    all_fast: bool,
}

/// Round to the one decimal the text block prints, so the JSON carries exactly those digits (no second, different
/// rounding of the raw float).
fn round1(x: f64) -> f64 {
    format!("{x:.1}").parse().unwrap_or(x)
}

/// Mean/min/max of a benchmark series. The text block and the JSON record both read these fields, so the numbers
/// cannot drift apart.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Stat {
    mean: f64,
    min: f64,
    max: f64,
}

impl Stat {
    fn of(v: &[f64]) -> Self {
        if v.is_empty() { return Self { mean: 0.0, min: 0.0, max: 0.0 }; }
        // The same fold as the text block always used, so formatting cannot change any printed digit.
        let (lo, hi) = v.iter().fold((f64::INFINITY, 0f64), |(a, b), &x| (a.min(x), b.max(x)));
        Self { mean: round1(v.iter().sum::<f64>() / v.len() as f64), min: round1(lo), max: round1(hi) }
    }
    /// The `MEAN (MIN-MAX)` field of the `pp …` line.
    fn text(&self) -> String { format!("{:.1} ({:.1}-{:.1})", self.mean, self.min, self.max) }
}

/// The run-wide values of a `strata bench` invocation (`strata.bench.v1`).
struct BenchMeta<'a> {
    backend: &'a str,
    backend_arg: Option<&'a str>,
    device: &'a [usize],
    model: &'a Path,
    ctx: usize,
    chunk: usize,
    kv: &'a str,
    mtp: usize,
    tg: usize,
    reps: usize,
}

/// One `--pp` length: the two `Stat`s the text prints and what the expert record needs.
struct BenchResult {
    pp: usize,
    prefill: Stat,
    decode: Stat,
    /// Bytes of expert weights one decode token reads (0 without an expert cache: no `expert` object).
    bytes_per_token: usize,
    /// The same median decode rate the `expert traffic:` line prints.
    decode_median: f64,
}

/// The `strata.bench.v1` record. Pure so it can be tested without a model or a GPU.
fn bench_record(meta: &BenchMeta, results: &[BenchResult], expert: Option<&ExpertStats>, unix_time: u64) -> serde_json::Value {
    let mut v = json!({
        "schema": "strata.bench.v1",
        "unix_time": unix_time,
        "backend": meta.backend,
        "device": meta.device,
        "model": {
            "path": meta.model.display().to_string(),
            "name": meta.model.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        },
        "ctx": meta.ctx,
        "chunk": meta.chunk,
        "kv": meta.kv,
        "mtp": meta.mtp,
        "tg": meta.tg,
        "reps": meta.reps,
    });
    if let Some(b) = meta.backend_arg { v["backend_arg"] = json!(b); }
    let results: Vec<_> = results.iter().map(|r| {
        let mut o = json!({
            "pp": r.pp,
            "prefill_tok_s": {"mean": r.prefill.mean, "min": r.prefill.min, "max": r.prefill.max},
            "decode_tok_s": {"mean": r.decode.mean, "min": r.decode.min, "max": r.decode.max},
        });
        if r.bytes_per_token > 0 {
            o["expert"] = json!({
                "bytes_per_token": r.bytes_per_token,
                "mb_per_token": round1(r.bytes_per_token as f64 / 1048576.0),
                "gb_per_s": round1(r.bytes_per_token as f64 * r.decode_median / 1e9),
                "at_decode_tok_s": round1(r.decode_median),
            });
        }
        o
    }).collect();
    v["results"] = json!(results);
    if let Some(e) = expert {
        v["expert"] = json!({
            "hit_rate_pct": if e.hits + e.misses == 0 { 100.0 } else { round1(100.0 * e.hits as f64 / (e.hits + e.misses) as f64) },
            "misses": e.misses,
            "swaps": e.swaps,
            "resident": e.resident,
            "total": e.total,
            "bytes_per_token": e.bytes_per_token,
            "mb_per_token": round1(e.bytes_per_token as f64 / 1048576.0),
        });
    }
    v
}

/// `--json-out` values: a file path, never `-` (stdout keeps the text block).
fn json_out_path(s: &str) -> Result<PathBuf, String> {
    if s == "-" {
        Err("`-` is not a file: stdout carries the text block, give a path".into())
    } else {
        Ok(PathBuf::from(s))
    }
}

#[derive(Subcommand)]
enum Cmd {
    /// Serve layers of a model to another machine.
    RpcWorker {
        #[arg(long)]
        model: PathBuf,
        /// Address to listen on. 0.0.0.0:50052 takes other machines.
        #[arg(long, default_value = "127.0.0.1:50052")]
        addr: String,
        #[command(flatten)]
        engine: Engine,
    },
    /// Print model config and tensor type histogram.
    Info {
        #[arg(long)]
        model: PathBuf,
    },
    /// Encode text with the model's native GGUF tokenizer and print JSON `{"tokens": [...]}`.
    Tokenize {
        #[arg(long)]
        model: PathBuf,
        /// Input text ("-" reads stdin).
        #[arg(long)]
        input: String,
        /// Prepend the model's BOS token when the vocabulary requests one (added special tokens such as `<|im_start|>` are always parsed).
        #[arg(long)]
        parse_special: bool,
    },
    /// Teacher-force token ids; print argmax and top-5 logprobs for each continuation position.
    /// Input JSON: {"prompt": [ids], "continuation": [ids]} ("-" reads stdin).
    /// With --full-logits PATH, writes raw FP32 little-endian logits [n_positions, vocab] row-major
    /// in continuation position order (0..continuation.len()) and GGUF vocabulary order (0..vocab).
    Score {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        input: String,
        /// Optional path to write full raw FP32 little-endian logits ([n_positions, vocab], row-major).
        /// Fails without modifying an existing file.
        #[arg(long)]
        full_logits: Option<PathBuf>,
        #[command(flatten)]
        engine: Engine,
    },
    /// Interactive chat on stdin (samples with the GGUF's general.sampling defaults, greedy if it has none or with
    /// --temp 0; on the GPU each turn prefills only what follows the previous turn's messages).
    Chat {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        system: Option<String>,
        /// Max tokens per reply.
        #[arg(short, default_value_t = 2048)]
        n: usize,
        /// Image path, data URL or http(s) URL (repeatable), attached to the conversation. Needs --mmproj (or a
        /// sibling mmproj next to the model).
        #[arg(long, action = clap::ArgAction::Append)]
        image: Vec<String>,
        /// Video file (one per run, not with --image), attached to the conversation. Needs --mmproj (or a sibling
        /// mmproj next to the model) and a qwen3vl_merger projector.
        #[arg(long)]
        video: Option<PathBuf>,
        #[command(flatten)]
        engine: Engine,
    },
    /// Print the tokens `serve` answered, by model and by API key name, over all runs. The totals are kept in
    /// usage.json next to the default models folder; delete that file to start again.
    #[command(alias = "statistics")]
    Stats,
    /// Replace this binary with the newest GitHub release (Linux and Windows x86_64). The old one is kept as
    /// `<name>.old`.
    Update {
        /// Only say whether a newer release is out.
        #[arg(long)]
        check: bool,
    },
    /// OpenAI-compatible HTTP server: POST /v1/chat/completions (streaming or not), GET /v1/models, and the Anthropic
    /// POST /v1/messages. One request at a time unless `--parallel`; temperature, top_k, top_p and seed are honored;
    /// left out, the flags and then the GGUF's general.sampling defaults apply (greedy if neither sets a temperature).
    /// A request that
    /// extends the previous one's messages prefills only the new part (usage.prompt_tokens_details.cached_tokens);
    /// one that keeps only the system prompt and tools (a compacted conversation) starts after them.
    /// GET / is a chat page that can also switch between the models in `--models-dir` (POST /api/load), so the
    /// server can start without `--model`.
    Serve {
        #[arg(long)]
        model: Option<PathBuf>,
        /// Folder of .gguf models the chat page offers [default: $XDG_DATA_HOME/rusting_strata/models,
        /// %LOCALAPPDATA%\rusting_strata\models on Windows, else ~/.local/share/rusting_strata/models].
        #[arg(long)]
        models_dir: Option<PathBuf>,
        /// Serve the models of FILE, one loaded at a time: the `name = value` lines above the first section are flags for
        /// the server and every model (as `--preset`), each `[name]` section is a model, `model = PATH` (relative to FILE's
        /// folder) or a Hugging Face `owner/repo/file.gguf` or `owner/repo:Q4_K_M` (downloaded into the models folder at
        /// startup), and the model flags that replace the shared ones for it. A chat request whose `model` is a section
        /// name loads that model; the models folder is offered too. Flags given here win over the file. A sampling flag
        /// (`temp`, `top_k`, ...) set in the file or here also wins over the same field of a chat request, for the models
        /// of the file.
        #[arg(long, value_name = "FILE", conflicts_with_all = ["model", "alias"])]
        router: Option<PathBuf>,
        /// With `--router`: the section NAME of FILE (or a model file, as `model` in a section) that the server loads at
        /// startup, instead of loading none until a chat request names one. Above the first section it is `default-model = NAME`.
        #[arg(long, value_name = "NAME", requires = "router")]
        default_model: Option<String>,
        #[arg(long, default_value = "127.0.0.1:8080")]
        addr: String,
        /// Open the chat page in the browser (if the address is taken, open it and exit: strata already runs there).
        #[arg(long)]
        open: bool,
        /// Require `Authorization: Bearer <key>` on every request [default: $STRATA_API_KEY, which keeps the key out
        /// of the process list].
        #[arg(long)]
        api_key: Option<String>,
        /// MCP servers whose tools the chat page may call: a JSON file `{"mcpServers": {"name": {"command": ..,
        /// "args": [..], "env": {..}} | {"url": .., "headers": {..}}}}` [default: $STRATA_MCP, else mcp.json beside the
        /// default models folder]. The servers start when the page first asks for them.
        #[arg(long)]
        mcp: Option<PathBuf>,
        #[command(flatten)]
        host: Hosting,
        #[command(flatten)]
        engine: Engine,
    },
    /// Benchmark a budgeted search over prefill chunk, MTP drafts and the short-prompt threshold on this machine,
    /// and write the best point to the model's calibration file, which later runs read unless flags override.
    Calibrate {
        /// Render the inline calibration progress and metrics instead of the default timestamped speed logs.
        #[arg(long)]
        pretty: bool,
        /// Inline status refresh interval (100ms..=5s; default 500ms).
        #[arg(long, value_parser = parse_status_interval)]
        status_interval: Option<Duration>,
        /// Show a Braille graph of recent calibration speeds. Requires --pretty.
        #[arg(long, requires = "pretty")]
        graph: bool,
        /// The GGUF to calibrate, or a folder: every model in it (and its subfolders, as the chat page lists them)
        /// is calibrated in turn. With the `spec` subcommand this may be omitted in favour of its own --model.
        #[arg(long)]
        model: Option<PathBuf>,
        /// GPU context length used while measuring and assumed for the results.
        #[arg(long, default_value_t = 4096)]
        ctx: usize,
        /// VRAM left free per device, as `--vram-margin` (not given: not passed on to the runs).
        #[arg(long, value_delimiter = ',')]
        vram_margin: Vec<String>,
        #[arg(long)]
        backend: Option<String>,
        /// GPU index, or several separated by commas (such as 0,1) to calibrate the layer split over those GPUs.
        #[arg(long, default_value = "0", value_delimiter = ',')]
        device: Vec<usize>,
        /// Share of the layers per device, as `--split` of the other commands: calibrate with this split and do not
        /// measure others.
        #[arg(long)]
        split: Option<String>,
        /// Accepted for consistency with the other commands; calibration always uses the base model.
        #[arg(long, value_name = "PATH:SCALE", action = clap::ArgAction::Append)]
        lora: Vec<String>,
        /// KV cache format to calibrate with (q8/q4/q2 leave more VRAM for experts), as `--kv` of the runs that use it.
        #[arg(long, default_value = "f16", value_parser = ["f16", "q8", "q4", "q2", "turbo4", "turbo4-3", "turbo4-2", "turbo3", "turbo2", "turbo3-2"])]
        kv: String,
        #[command(flatten)]
        setup: CalibSetup,
        /// Accepted for symmetry with the other commands: calibration always runs on the GPU.
        #[arg(long, hide = true)]
        gpu: bool,
        /// Standalone MTP head GGUF, as `--mtp-model` of the runs: calibrate the drafts with it.
        #[arg(long)]
        mtp_model: Option<PathBuf>,
        /// Draft model (DFlash, EAGLE3 or a small model of the same vocabulary), as `--draft-model` of the runs:
        /// calibrate the drafts with it.
        #[arg(long)]
        draft_model: Option<PathBuf>,

        /// Hard cap on benchmark samples: the search stops when this many have been taken, or earlier when it has
        /// converged. One sample benchmarks the whole workload matrix (all --pp lengths of one task).
        #[arg(long, default_value_t = 24)]
        samples: usize,
        /// Benchmark repetitions inside each sample; their mean is used and run-to-run spread is reported.
        #[arg(long, default_value_t = 2, value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..))]
        reps: usize,
        /// Extra discarded run before each sample (off by default: it loads the model a second time).
        #[arg(long, default_value_t = 0)]
        warmup: usize,
        /// Prompt depths of the workload matrix, comma-separated.
        #[arg(long, value_delimiter = ',', default_value = "128,512,2048", value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..))]
        pp: Vec<usize>,
        /// Tokens greedily decoded per workload.
        #[arg(long, default_value_t = 64)]
        tg: usize,
        /// Prefill chunk sizes to search, comma-separated. [default: 256,512,1024,2048,4096]
        #[arg(long, value_delimiter = ',', value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..))]
        chunk_values: Option<Vec<usize>>,
        /// Extra task corpus: `user:PATH` (a prompt file), `coding` or `prose`. Repeatable.
        #[arg(long)]
        task: Vec<String>,
        /// Deterministic seed for the low-discrepancy coarse sweep and the search.
        #[arg(long, default_value_t = 1)]
        seed: u64,
        /// Print the derived knob space, workload matrix and sample plan, then exit without benchmarking.
        #[arg(long)]
        dry_run: bool,
        /// Per-sample time limit in seconds (0 = no limit). A timeout is recorded as a failed sample.
        #[arg(long, default_value_t = 0)]
        timeout: u64,
        /// Time limit of the search in minutes (0 = none): no sample starts after it, and the best point so far is
        /// written. The baseline comes before it.
        #[arg(long, default_value_t = 30)]
        minutes: u64,
        /// Keep the full benchmark report and sample trace in this directory.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Sweep spec-type and draft settings for different tasks instead of tuning the engine knobs.
        #[command(subcommand)]
        sub: Option<CalibrateSub>,
    },
    /// Check that every Vulkan pipeline this model needs fits the device's `maxComputeSharedMemorySize`, naming the
    /// kernel, specialization, bytes needed and limit when one does not; exits non-zero on overflow. No model is
    /// loaded, no weight uploaded and no pipeline created: it is SPIR-V plus spec-constant arithmetic only.
    Check {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        backend: Option<String>,
        #[arg(long, default_value_t = 0)]
        device: usize,
    },
    /// Speed test: for each prompt length, prefill that many tokens of prose, then greedily decode `tg` more at that
    /// depth. Prints prefill and decode tok/s as mean (min-max) over `reps` runs. `--ctx` grows to fit.
    /// `--json-out PATH` also writes the same numbers as one `strata.bench.v1` JSON object plus a newline (`-` is
    /// rejected: stdout keeps the text block).
    Bench {
        #[arg(long)]
        model: PathBuf,
        /// Prompt lengths in tokens. Defaults to 512,4096 or 32,384 for Spark V1.
        #[arg(long, value_delimiter = ',', value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..))]
        pp: Vec<usize>,
        #[arg(long, default_value_t = 128)]
        tg: usize,
        #[arg(long, default_value_t = 3, value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..))]
        reps: usize,
        #[arg(long, value_parser = json_out_path)]
        json_out: Option<PathBuf>,
        /// Prefill this text file instead of the built-in paragraph (repeated when shorter than `--pp`). The built-in
        /// prose routes few experts; a real prompt shows what a first request costs.
        #[arg(long)]
        prompt_file: Option<PathBuf>,
        #[command(flatten)]
        engine: Engine,
    },
    /// Perplexity over a text file as llama-perplexity computes it: chunks of `ctx-len` tokens, each from an empty
    /// context, scored over their second half (the first half prefilled, the rest decoded token by token).
    /// `--kld-base` writes the log-probabilities in llama-perplexity's format, so
    /// `llama-perplexity -m MODEL --kl-divergence --kl-divergence-base FILE` compares llama.cpp's logits with these
    /// (KLD, top-token agreement and both perplexities) on the same tokens.
    Perplexity {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        file: PathBuf,
        #[arg(long, default_value_t = 512)]
        ctx_len: usize,
        /// Score only the first N chunks.
        #[arg(long)]
        chunks: Option<usize>,
        #[arg(long)]
        kld_base: Option<PathBuf>,
        #[command(flatten)]
        engine: Engine,
    },
    /// Ask for the model, the mode and the main settings in the terminal, then run the command they make.
    Interface {
        /// Folder of .gguf models to list, as `--models-dir` of `serve`.
        #[arg(long)]
        models_dir: Option<PathBuf>,
    },
    /// Text generation (the GGUF's general.sampling defaults, greedy if it has none or with --temp 0).
    Generate {
        #[arg(long)]
        model: PathBuf,
        /// Prompt text ("-" reads stdin; long prompts exceed the 128 KiB argument limit).
        #[arg(long)]
        prompt: String,
        #[arg(short, default_value_t = 32)]
        n: usize,
        /// Image path, data URL or http(s) URL (repeatable). Each is inserted where the prompt has `<image>`;
        /// without placeholders all images are prepended. Needs --mmproj (or a sibling mmproj next to the model).
        #[arg(long, action = clap::ArgAction::Append)]
        image: Vec<String>,
        /// Video file (one per run, not with --image); goes where the prompt has `<video>`, else before it. Needs
        /// --mmproj and a qwen3vl_merger projector.
        #[arg(long)]
        video: Option<PathBuf>,
        #[command(flatten)]
        engine: Engine,
    },
}

/// `rustingstrata calibrate spec …`: sweep speculative-decoding settings per task.
#[derive(Subcommand, Clone, Debug)]
enum CalibrateSub {
    /// Measure every combination of spec type, draft count and n-gram size on each task corpus, and store the best
    /// per task in the calibration file. Inkling 2 uses these with (or instead of) a DSpark draft; the main engine
    /// combines them with its MTP head.
    Spec {
        /// The model to sweep (a folder is not accepted: the sweep writes one calibration file).
        #[arg(long)]
        model: PathBuf,
        /// Tasks: `prose`, `coding`, `user:PATH` (a prompt file). Repeatable.
        #[arg(long, value_delimiter = ',', default_value = "prose,coding")]
        tasks: Vec<String>,
        /// Spec types: none, suffix, ngram-simple, ngram-map-k, ngram-map-k4v, ngram-mod, ngram-cache.
        #[arg(long, value_delimiter = ',', default_value = "none,ngram-simple,ngram-mod,ngram-cache")]
        spec_types: Vec<String>,
        /// Maximum drafts verified per step.
        #[arg(long, value_delimiter = ',', default_value = "4,8,16")]
        draft_max: Vec<usize>,
        /// N-gram lookup key lengths.
        #[arg(long, value_delimiter = ',', default_value = "3,6,12")]
        ngram_n: Vec<usize>,
        /// MTP draft counts to combine with the lookup (main engine only).
        #[arg(long, value_delimiter = ',', default_value = "0,2")]
        mtp: Vec<usize>,
        #[arg(long)]
        draft_model: Option<PathBuf>,
        #[arg(long)]
        backend: Option<String>,
        #[arg(long, value_delimiter = ',', default_value = "0")]
        device: Vec<usize>,
        #[arg(long, default_value_t = 4096)]
        ctx: usize,
        #[arg(long, value_delimiter = ',')]
        vram_margin: Vec<String>,
        #[arg(long, value_parser = ["f16", "q8", "q4", "q2", "turbo4", "turbo4-3", "turbo4-2", "turbo3", "turbo2", "turbo3-2"], default_value = "f16")]
        kv: String,
        #[command(flatten)]
        setup: CalibSetup,
        #[arg(long, default_value_t = 512)]
        pp: usize,
        #[arg(long, default_value_t = 128)]
        tg: usize,
        #[arg(long, default_value_t = 3)]
        reps: usize,
        #[arg(long, default_value_t = 24)]
        samples: usize,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        dry_run: bool,
    },
}
// Print the version to stderr after every bench, so stdout stays parseable.
fn print_bench_build() {
    eprintln!("\nRustingStrata {}", env!("CARGO_PKG_VERSION"));
}

// Private exit status for a calibration bench child. Preserve the typed GPU error
// across the process boundary without matching a filename or log message.
const BENCH_GPU_LOST: i32 = 73;

fn main() {
    no_power_throttling();
    let r = start();
    // The shared device lives in a static. Join its Vulkan driver workers before process
    // teardown unloads the shader compiler, including when a command returns an error.
    rusting_strata::deepseek::mat::dev_free();
    if let Some(line) = rusting_strata::cpu_worker::tail_skip_report() { say!("{line}"); }
    if let Err(e) = r {
        say!("error: {e:#}");
        if std::env::var_os("STRATA_CALIB_CHILD").is_some() && serve::gpu_dead(&e) {
            std::process::exit(BENCH_GPU_LOST);
        }
        std::process::exit(1);
    }
}

/// Windows 11 runs a process whose console window is not in front in "efficiency mode" (EcoQoS): lower clocks,
/// efficiency cores and coarse timers, so decode slowed down whenever the terminal was in the background. Opt out
/// of execution speed throttling and of the timer resolution being ignored.
#[cfg(windows)]
fn no_power_throttling() {
    #[repr(C)]
    struct State { version: u32, control: u32, state: u32 }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn SetProcessInformation(p: *mut core::ffi::c_void, class: i32, info: *mut core::ffi::c_void, size: u32) -> i32;
    }
    // ProcessPowerThrottling = 4; PROCESS_POWER_THROTTLING_EXECUTION_SPEED 1 | IGNORE_TIMER_RESOLUTION 4, state 0 = off.
    // Fails harmlessly before Windows 10 1709 (execution speed) and Windows 11 (timer resolution).
    let mut s = State { version: 1, control: 1 | 4, state: 0 };
    if unsafe { SetProcessInformation(GetCurrentProcess(), 4, (&raw mut s).cast(), size_of::<State>() as u32) } == 0 {
        s.control = 1;
        unsafe { SetProcessInformation(GetCurrentProcess(), 4, (&raw mut s).cast(), size_of::<State>() as u32) };
    }
}
#[cfg(not(windows))]
fn no_power_throttling() {}

/// `--preset FILE` of any command, and the flags it set that the command line did not (`settings_line`).
static PRESET: std::sync::OnceLock<(PathBuf, Vec<String>)> = std::sync::OnceLock::new();

/// A `[name]` section of `serve --router FILE`: its alias, its `model` value, and the engine of the command line,
/// the section and the lines above the first section, in that order of precedence.
#[derive(Clone)]
struct RouterEntry { alias: String, model: String, engine: Engine, ctx_given: bool, device_given: bool, forced: Vec<String> }

/// `serve --router FILE`: the file and its model sections (`expand_router`).
struct RouterFile { path: PathBuf, entries: Vec<RouterEntry> }

/// The `--router` file `start` read.
static ROUTER: std::sync::OnceLock<RouterFile> = std::sync::OnceLock::new();

/// Whether `--device` was explicitly set by the command line, `--preset`, or `--router` top-level flags.
static DEVICE_GIVEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a lower-precedence flag `id` is overridden by `higher`: either given directly, or `k`/`v` when `higher`
/// sets `kv` (which replaces both halves unless `higher` also sets its own `k`/`v`).
fn shadowed(id: &clap::Id, higher: &[clap::Id]) -> bool {
    higher.iter().any(|h| h == id) || ((id == "k" || id == "v") && higher.iter().any(|h| h == "kv"))
}

/// Whether `a` and `b` refer to the same file on disk (tolerating relative paths, `.`/`..`, and symlinks).
fn same_file(a: &Path, b: &Path) -> bool {
    a == b || std::fs::canonicalize(a).ok().zip(std::fs::canonicalize(b).ok()).is_some_and(|(a, b)| a == b)
}

/// The flag `--k` of `c`, by its long name or an alias.
fn find_flag(c: &clap::Command, k: &str) -> Option<clap::Arg> {
    c.get_arguments().find(|a| a.get_long() == Some(k) || a.get_all_aliases().is_some_and(|v| v.contains(&k))).cloned()
}

/// The ids of the flags of `c` that `args` give as `--name` or `--name=value`.
fn given_flags(c: &clap::Command, args: &[String]) -> Vec<clap::Id> {
    args.iter().filter_map(|a| a.strip_prefix("--")).filter_map(|a| find_flag(c, a.split('=').next().unwrap_or(a))).map(|a| a.get_id().clone()).collect()
}

/// A preset line as flags of `a`: `--key=value` per value for a flag that takes values, `--key` for `true`, none for
/// `false`; None when a switch has another value.
fn preset_flag(a: &clap::Arg, key: &str, vals: &[String]) -> Option<Vec<std::ffi::OsString>> {
    if a.get_action().takes_values() { return Some(vals.iter().map(|v| format!("--{key}={v}").into()).collect()) }
    match vals { [v] if v == "true" => Some(vec![format!("--{key}").into()]), [v] if v == "false" => Some(vec![]), _ => None }
}

/// `--preset FILE`: the preset's flags, put before the command line's own, which win over them. A preset has
/// `name = value` lines with the names of the flags (`ctx = 32768`, `kv = "q8"`, `fixed_experts = true`,
/// `device = [0, 1]`) and `#` comments. A key that is a flag of another command is skipped, so one preset serves
/// `serve`, `chat` and `calibrate`; a key that is no flag at all is an error.
fn expand_preset(args: Vec<std::ffi::OsString>) -> anyhow::Result<Vec<std::ffi::OsString>> {
    let s: Vec<String> = args.iter().map(|a| a.to_string_lossy().into_owned()).collect();
    let Some(i) = s.iter().position(|a| a == "--preset" || a.starts_with("--preset=")) else { return Ok(args) };
    let path = PathBuf::from(match s[i].strip_prefix("--preset=") { Some(p) => p, None => s.get(i + 1).context("--preset needs a file")? });
    let root = <Cli as clap::CommandFactory>::command();
    let sub = s.get(1).and_then(|n| root.find_subcommand(n))
        .with_context(|| format!("--preset goes after a command, as in `rustingstrata serve --preset {}`", path.display()))?;
    let given = given_flags(sub, &s[2..]);
    let text = std::fs::read_to_string(&path).with_context(|| format!("--preset {}", path.display()))?;
    let (mut out, mut set) = (args[..2].to_vec(), vec![]);
    for (n, k, vals) in parse_preset(&text).with_context(|| path.display().to_string())? {
        let key = k.replace('_', "-");
        anyhow::ensure!(key != "router", "{}:{n}: `router` cannot go in a preset: give --router on the command line", path.display());
        let Some(a) = find_flag(sub, &key) else {
            anyhow::ensure!(root.get_subcommands().any(|c| find_flag(c, &key).is_some()), "{}:{n}: `{k}` is not a flag of any command", path.display());
            continue
        };
        if shadowed(a.get_id(), &given) { continue }
        out.extend(preset_flag(&a, &key, &vals).with_context(|| format!("{}:{n}: `{k}` is true or false", path.display()))?);
        set.push(key);
    }
    out.extend_from_slice(&args[2..]);
    let _ = PRESET.set((path, set));
    Ok(out)
}

/// `serve --router FILE`: the command line with the flags above the first section put before its own (which win), and
/// each model section's engine, parsed from the command line, the section and those flags (in that order of precedence).
fn expand_router(args: Vec<std::ffi::OsString>) -> anyhow::Result<(Vec<std::ffi::OsString>, Option<RouterFile>)> {
    let s: Vec<String> = args.iter().map(|a| a.to_string_lossy().into_owned()).collect();
    if s.get(1).map(String::as_str) != Some("serve") { return Ok((args, None)) }
    let Some(i) = s.iter().position(|a| a == "--router" || a.starts_with("--router=")) else { return Ok((args, None)) };
    let path = PathBuf::from(match s[i].strip_prefix("--router=") { Some(p) => p, None => s.get(i + 1).context("--router needs a file")? });
    anyhow::ensure!(!s.iter().any(|a| a == "--preset" || a.starts_with("--preset=")), "--router holds the flags of every model above its first section: give it without --preset");
    let text = std::fs::read_to_string(&path).with_context(|| format!("--router {}", path.display()))?;
    let (top, sections) = parse_router(&text).with_context(|| path.display().to_string())?;
    anyhow::ensure!(!sections.is_empty(), "{}: no [name] section with a model", path.display());
    let root = <Cli as clap::CommandFactory>::command();
    let serve = root.find_subcommand("serve").expect("serve is a command");
    let engine_flags = <Engine as clap::Args>::augment_args(clap::Command::new("engine"));
    let given = given_flags(serve, &s[2..]);
    let at = |n: usize| format!("{}:{n}", path.display());
    // Above the first section: flags of serve, for the server and every model.
    let mut star: Vec<(clap::Id, Vec<std::ffi::OsString>)> = vec![];
    for (n, k, vals) in &top {
        let key = k.replace('_', "-");
        anyhow::ensure!(key != "preset", "{}: `preset` cannot go in a --router file: it holds the flags itself", at(*n));
        anyhow::ensure!(!["model", "alias", "router", "ple", "draft-model", "mtp-model", "mmproj", "lora"].contains(&key.as_str()), "{}: `{k}` cannot go above the first [name]: it belongs to one model, and each [name] section is a model and its alias", at(*n));
        let a = find_flag(serve, &key).with_context(|| format!("{}: `{k}` is not a flag of serve", at(*n)))?;
        star.push((a.get_id().clone(), preset_flag(&a, &key, vals).with_context(|| format!("{}: `{k}` is true or false", at(*n)))?));
    }
    let mut out = args[..2].to_vec();
    out.extend(star.iter().filter(|(id, _)| !shadowed(id, &given)).flat_map(|x| x.1.iter().cloned()));
    out.extend_from_slice(&args[2..]);
    let mut entries = vec![];
    for (line, alias, lines) in &sections {
        let (mut model, mut own) = (None, Vec::<(clap::Id, Vec<std::ffi::OsString>)>::new());
        for (n, k, vals) in lines {
            let key = k.replace('_', "-");
            anyhow::ensure!(key != "preset", "{}: `preset` cannot go in a --router file: it holds the flags itself", at(*n));
            if key == "model" {
                anyhow::ensure!(model.is_none() && vals.len() == 1, "{}: one `model` per section", at(*n));
                model = Some(vals[0].clone());
                continue;
            }
            // Model flags only: the status panel, the GPU, backend, pinning and VRAM margin are the server's, with the
            // rest of serve's flags, and are set above the first section.
            let Some(a) = find_flag(&engine_flags, &key).filter(|_| !["pretty", "status-interval", "graph", "gpu", "backend", "pin", "vram-margin"].contains(&key.as_str())) else {
                anyhow::ensure!(find_flag(serve, &key).is_none(), "{}: `{k}` is a flag of the server: put it above the first [name]", at(*n));
                anyhow::bail!("{}: `{k}` is not a flag of serve", at(*n));
            };
            own.push((a.get_id().clone(), preset_flag(&a, &key, vals).with_context(|| format!("{}: `{k}` is true or false", at(*n)))?));
        }
        let model = model.with_context(|| format!("{}: [{alias}] needs `model = PATH` or a Hugging Face `owner/repo/file.gguf`", at(*line)))?;
        let own_ids: Vec<clap::Id> = own.iter().map(|o| o.0.clone()).collect();
        let mut argv = args[..2].to_vec();
        argv.extend(star.iter().filter(|(id, _)| !shadowed(id, &given) && !shadowed(id, &own_ids)).flat_map(|x| x.1.iter().cloned()));
        argv.extend(own.iter().filter(|(id, _)| !shadowed(id, &given)).flat_map(|x| x.1.iter().cloned()));
        argv.extend_from_slice(&args[2..]);
        let m = cli_command().try_get_matches_from(&argv).map_err(|e| anyhow::anyhow!("{}: [{alias}]: {e}", at(*line)))?;
        let ctx_given = m.subcommand_matches("serve").is_some_and(|sm| sm.value_source("ctx") == Some(clap::parser::ValueSource::CommandLine));
        let device_given = m.subcommand_matches("serve").is_some_and(|sm| sm.value_source("device") == Some(clap::parser::ValueSource::CommandLine));
        // The sampling flags that the command line, `[name]` or the lines above it set win over a request's own fields.
        let forced = ["temp", "think_temp", "answer_temp", "top_k", "top_p", "min_p", "presence_penalty", "frequency_penalty", "repeat_penalty", "penalty_last_n", "dry_multiplier", "dry_base", "dry_allowed_length"]
            .into_iter().filter(|k| m.subcommand_matches("serve").is_some_and(|sm| sm.value_source(k) == Some(clap::parser::ValueSource::CommandLine))).map(String::from).collect();
        let Some(Cmd::Serve { engine, .. }) = <Cli as clap::FromArgMatches>::from_arg_matches(&m)?.cmd else { unreachable!("the arguments start with serve") };
        entries.push(RouterEntry { alias: alias.clone(), model, engine, ctx_given, device_given, forced });
    }
    Ok((out, Some(RouterFile { path, entries })))
}

/// The lines of a preset: (line number, name, values). A value is a number, `true`/`false`, a word, a string in `"`
/// (with `\\` and `\"`) or `'`, or a list of them in `[...]`.
fn parse_preset(text: &str) -> anyhow::Result<Vec<(usize, String, Vec<String>)>> {
    let mut out = vec![];
    for (n, l) in text.lines().enumerate().map(|(n, l)| (n + 1, l.trim())) {
        if l.is_empty() || l.starts_with('#') { continue }
        out.push(preset_line(n, l)?);
    }
    Ok(out)
}

/// One `name = value` line `l` (trimmed, line number `n`) of a preset.
fn preset_line(n: usize, l: &str) -> anyhow::Result<(usize, String, Vec<String>)> {
    let (k, v) = l.split_once('=').with_context(|| format!("line {n}: `name = value`, not {l:?}"))?;
    let k = k.trim();
    anyhow::ensure!(!k.is_empty() && k.bytes().all(|b| b.is_ascii_alphanumeric() || b"_-".contains(&b)), "line {n}: bad name {k:?}");
    let vals = preset_values(v.trim()).with_context(|| format!("line {n}: bad value {:?}", v.trim()))?;
    Ok((n, k.to_string(), vals))
}

/// The lines of a `--router` file: those above the first section, and the sections as (header line, name, its lines).
/// A line is as `parse_preset` gives it. A header is `[name]` or `["name"]`/`['name']`, optionally followed by a `#`
/// comment.
fn parse_router(text: &str) -> anyhow::Result<(Vec<(usize, String, Vec<String>)>, Vec<(usize, String, Vec<(usize, String, Vec<String>)>)>)> {
    let (mut top, mut out): (Vec<_>, Vec<(usize, String, Vec<(usize, String, Vec<String>)>)>) = (vec![], vec![]);
    for (n, l) in text.lines().enumerate().map(|(n, l)| (n + 1, l.trim())) {
        if l.is_empty() || l.starts_with('#') { continue }
        // A key never starts with `[`, so a line that does is a header, even with `=` in its name or comment.
        if l.starts_with('[') {
            let bad = || anyhow::anyhow!("line {n}: `[name]`, not {l:?}");
            let (name, rest) = l[1..].split_once(']').ok_or_else(bad)?;
            let rest = rest.trim();
            anyhow::ensure!(rest.is_empty() || rest.starts_with('#'), "line {n}: `[name]`, not {l:?}");
            let name = name.trim();
            let name = ['"', '\''].iter().find_map(|q| name.strip_prefix(*q).and_then(|x| x.strip_suffix(*q))).unwrap_or(name);
            anyhow::ensure!(!name.is_empty() && !name.chars().any(char::is_control), "line {n}: bad section name {name:?}");
            anyhow::ensure!(!out.iter().any(|x| x.1 == name), "line {n}: [{name}] is given twice");
            out.push((n, name.to_string(), vec![]));
            continue;
        }
        let line = preset_line(n, l)?;
        match out.last_mut() { Some(s) => s.2.push(line), None => top.push(line) }
    }
    Ok((top, out))
}

fn preset_values(v: &str) -> Option<Vec<String>> {
    let mut c = v.chars().peekable();
    let array = c.next_if_eq(&'[').is_some();
    let mut out = vec![];
    loop {
        while c.next_if(|ch| ch.is_whitespace() || array && *ch == ',').is_some() {}
        match c.peek().copied() {
            Some(']') if array => { c.next(); break }
            None | Some('#') if !array => break,
            None | Some('#') => return None,
            Some(q @ ('"' | '\'')) => {
                c.next();
                let mut s = String::new();
                loop {
                    match c.next()? {
                        ch if ch == q => break,
                        '\\' if q == '"' => s.push(c.next()?),
                        ch => s.push(ch),
                    }
                }
                out.push(s);
            }
            Some(_) => out.push(std::iter::from_fn(|| c.next_if(|ch| !ch.is_whitespace() && !"],#".contains(*ch))).collect()),
        }
        if !array { break }
    }
    while c.next_if(|ch| ch.is_whitespace()).is_some() {}
    (c.peek().is_none_or(|&ch| ch == '#') && (array || out.len() == 1 && !out[0].is_empty())).then_some(out)
}

/// `text` with each `key = value` line of `set` replaced, or added at the end (`calibrate --preset`).
fn set_preset_keys(text: &str, set: &[(&str, String)]) -> String {
    let mut lines: Vec<String> = text.lines().map(str::to_string).collect();
    for (k, v) in set {
        let line = format!("{k} = {v}");
        let same = |l: &String| l.split_once('=').is_some_and(|(a, _)| a.trim().replace('-', "_") == k.replace('-', "_") && !a.trim_start().starts_with('#'));
        match lines.iter().position(same) { Some(i) => lines[i] = line, None => lines.push(line) }
    }
    lines.join("\n") + "\n"
}

/// Where a tuning value came from, for `settings_line`.
fn setting_source(key: &str, given: bool, calibrated: bool) -> &'static str {
    if given { if PRESET.get().is_some_and(|(_, k)| k.iter().any(|k| k == key)) { "preset" } else { "flag" } }
    else if calibrated { "calibration" } else { "default" }
}

/// The command line, with `--preset` on every command (`expand_preset` has read it).
fn cli_command() -> clap::Command {
    <Cli as clap::CommandFactory>::command().mut_subcommands(|c| c.arg(clap::Arg::new("preset").long("preset").value_name("FILE")
        .help("Read flags from FILE (`name = value` lines, see docs/USAGE.md); flags given here win")))
}

fn verbose_requested(m: &clap::ArgMatches) -> bool {
    m.try_get_one::<bool>("verbose").ok().flatten() == Some(&true)
        || m.subcommand().is_some_and(|(_, sub)| verbose_requested(sub))
}

#[test]
fn verbose_is_known_before_loading_a_model() {
    for args in [vec!["serve", "--verbose"], vec!["generate", "--model", "unused.gguf", "--prompt", "test", "--verbose"]] {
        let m = cli_command().try_get_matches_from(std::iter::once("rustingstrata").chain(args)).unwrap();
        assert!(verbose_requested(&m));
    }
    assert!(!verbose_requested(&cli_command().try_get_matches_from(["rustingstrata", "serve"]).unwrap()));
}

fn start() -> anyhow::Result<()> {
    let (args, router) = expand_router(std::env::args_os().collect())?;
    if let Some(r) = router { let _ = ROUTER.set(r); }
    let m = cli_command().get_matches_from(expand_preset(args)?);
    // Own decoders bypass Engine::runner. Enable diagnostics before the loader and worker threads start.
    if verbose_requested(&m) {
        unsafe { std::env::set_var("STRATA_VERBOSE", "1") };
    }
    if let Some((_, sm)) = m.subcommand() && let Ok(Some(&n)) = sm.try_get_one::<usize>("ctx")
        && sm.value_source("ctx") == Some(clap::parser::ValueSource::CommandLine) {
        rusting_strata::CTX.store(n, std::sync::atomic::Ordering::Relaxed);
    }
    if let Some((_, sm)) = m.subcommand() && sm.ids().any(|id| id == "device")
        && sm.value_source("device") == Some(clap::parser::ValueSource::CommandLine) {
        DEVICE_GIVEN.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    // Read by `Gguf::open`, which every command calls before it looks at its engine flags.
    if let Some((_, sm)) = m.subcommand()
        && let Some(p) = [Some(sm), sm.subcommand().map(|x| x.1)].into_iter().flatten().find_map(|a| a.try_get_one::<PathBuf>("ple").ok().flatten()) {
        // SAFETY: no other thread runs yet.
        unsafe { std::env::set_var("STRATA_PLE", p) };
    }
    let Some(cmd) = <Cli as clap::FromArgMatches>::from_arg_matches(&m).unwrap_or_else(|e| e.exit()).cmd else {
        // Started without arguments, as by a double click: keep the window open on an error so it can be read.
        let Some(Cmd::Serve { model, models_dir, router, default_model, addr, api_key, mcp, open, host, mut engine }) = Cli::parse_from(["rustingstrata", "serve", "--gpu", "--open"]).cmd else { unreachable!() };
        engine.cpu_fallback = true;
        let r = run(Cmd::Serve { model, models_dir, router, default_model, addr, api_key, mcp, open, host, engine });
        if let Err(e) = &r {
            say!("error: {e:#}\npress Enter to close");
            let _ = std::io::stdin().read_line(&mut String::new());
            std::process::exit(1);
        }
        return r;
    };
    run(cmd)
}

fn run(cmd: Cmd) -> anyhow::Result<()> {
    // The CPU kernels are chosen at compile time. A build without AVX2 (RUSTFLAGS in the environment replaces
    // .cargo/config.toml's target-cpu=native) runs MoE experts that miss the VRAM cache about 10x slower (#44).
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    if std::arch::is_x86_feature_detected!("avx2") {
        say!("warning: this binary was built without AVX2 but this CPU has it: CPU work is about 10x slower. Rebuild with \
                   RUSTFLAGS=\"-C target-cpu=native\" (or x86-64-v3), or use a release binary.");
    }
    match cmd {
        Cmd::Stats => {
            let f = usage_file();
            let u = serve::Usage::load(&f)?;
            if u.models.is_empty() { println!("no requests recorded yet in {}", f.display()); }
            else { print!("{}", u.table()); println!("({})", f.display()); }
        }
        Cmd::Update { check } => rusting_strata::update::run(check)?,
        Cmd::RpcWorker { model, addr, mut engine } => {
            anyhow::ensure!(engine.device.len() == 1, "rpc-worker uses one GPU");
            anyhow::ensure!(engine.rpc.is_empty(), "rpc-worker does not take --rpc");
            engine.gpu = true;
            let g = engine.open_model(&model)?;
            anyhow::ensure!(g.get("general.architecture").ok().and_then(|v| v.as_str()).is_none_or(|a| !rusting_strata::config::OWN_ARCHS.contains(&a)),
                "--rpc needs a Qwen-family model");
            #[cfg(feature = "cvec")]
            if !engine.control_vector.is_empty() || !engine.control_vector_scaled.is_empty() {
                say!("warning: rpc-worker receives control vectors from the main node; --control-vector* on the worker is ignored");
                engine.control_vector.clear();
                engine.control_vector_scaled.clear();
            }
            let m = engine.load_inference_model(&g, None)?;
            rusting_strata::gpu_model::rpc::refuse(&m)?;
            if engine.llama_numerics { unsafe { std::env::set_var("STRATA_LLAMA_NUMERICS", "1") } }
            if engine.fixed_experts { unsafe { std::env::set_var("STRATA_FIXED_EXPERTS", "1") } }
            let (k, v) = effective_kv(&engine.kv, engine.k.as_deref(), engine.v.as_deref())?;
            set_kv_env(&k, &v);
            if let Some(n) = engine.threads.or_else(physical_cores) { global_pool(n); }
            rusting_strata::backend::set_margin_floor(engine.margin_given());
            let margin = vram_margins(&engine.margin_spec(), &engine.device)?[0] << 20;
            let types = rusting_strata::gpu_model::gpu_weight_types(&m.w.g);
            let (kind, dev) = (engine.backend.clone(), engine.device[0]);
            let open = || -> anyhow::Result<Box<dyn backend::Backend>> {
                let b = backend::open(kind.as_deref(), dev)?;
                b.preflight(&types, false)?;
                Ok(b)
            };
            let l = std::net::TcpListener::bind(&addr).with_context(|| format!("cannot listen on {addr}"))?;
            say!("listening on {}", l.local_addr()?);
            if !l.local_addr()?.ip().is_loopback() && rusting_strata::gpu_model::rpc::key().is_empty() {
                say!("warning: no STRATA_RPC_KEY, so anyone who can reach this port can use the GPU. Set the same key on both machines.");
            }
            let opts = rusting_strata::gpu_model::rpc::WorkerOpts { kv: format!("{k}/{v}"), llama_numerics: engine.llama_numerics,
                fixed_experts: engine.fixed_experts, vram_margin: margin };
            rusting_strata::gpu_model::rpc::serve_worker(&m, &open, &opts, l)?;
        }
        Cmd::Info { model } => {
            let g = Gguf::open(&model)?;
            if spark::is(&g) {
                let ns = spark::arch(&g);
                println!("Spark {ns} {}\n{}", g.get(&format!("{ns}.variant"))?.as_str().unwrap_or(""), g.get(&format!("{ns}.model_json"))?.as_str().context("Spark model_json")?);
            } else if g.get("general.architecture")?.as_str() == Some(rusting_strata::cascade::ARCH) {
                println!("{:#?}", rusting_strata::cascade::Config::from_gguf(&g)?);
            } else { println!("{:#?}", ModelConfig::from_gguf(&g)?); }
            let mut hist = BTreeMap::<String, usize>::new();
            for t in g.tensors.values() {
                let name = if spark::is(&g) && t.ty == 24 { "F8_E4M3FN".into() } else {
                    GgmlType::from_u32(t.ty).map(|ty| ty.name().to_string()).unwrap_or(format!("type{}", t.ty))
                };
                *hist.entry(name).or_default() += 1;
            }
            for (ty, n) in hist { println!("{n:5} {ty}"); }
        }
        Cmd::Tokenize { model, input, parse_special } => {
            let text = if input == "-" {
                let mut s = String::new();
                std::io::stdin().read_to_string(&mut s).context("reading stdin for tokenize --input")?;
                s
            } else {
                input
            };
            let g = Gguf::open(&model)?;
            let tok = Tokenizer::from_gguf(&g)?;
            let ids = tok.encode_special(&text, parse_special)?;
            println!("{}", serde_json::json!({"tokens": ids}));
        }
        Cmd::Score { model, input, full_logits, mut engine } => {
            let parsed = score::read_score_input(&input)?;
            score::ScoreWriter::preflight(full_logits.as_deref())?;
            let (prompt, cont) = (parsed.prompt, parsed.continuation);
            let g = engine.open_model(&model)?;
            // Models with their own forwards take the continuation one token at a time.
            macro_rules! score_tokenwise { ($chat:path, $model:path) => {{
                use $chat as chat; use $model as Fwd;
                engine.ds_env()?;
                engine.own_reserve(&g);
                chat::gpu_defaults();
                let mut m = Fwd::new(&g)?;
                let mut writer = score::ScoreWriter::create(full_logits.as_deref())?;
                let (mut argmax, mut top5) = (Vec::new(), Vec::new());
                let mut logits = m.prefill(&prompt).ran()?;
                for i in 0..cont.len() {
                    if i > 0 { logits = m.step(cont[i - 1]).ran()?; }
                    writer.record_position(&logits, &mut argmax, &mut top5)?;
                }
                writer.finish()?;
                println!("{}", serde_json::json!({"argmax": argmax, "top5": top5}));
                return Ok(());
            }} }
            let arch = g.get("general.architecture").ok().and_then(|v| v.as_str()).unwrap_or("");
            if arch == rusting_strata::hy4::ARCH {
                let cfg = rusting_strata::hy4::Hy4Config::from_gguf(&g)?;
                anyhow::ensure!(prompt.len() + cont.len() - 1 <= cfg.n_ctx, "score input exceeds context");
                anyhow::ensure!(prompt.iter().chain(&cont).all(|&id| (id as usize) < cfg.n_vocab), "token outside Hy4 vocabulary");
                score_tokenwise!(rusting_strata::hy4::chat, rusting_strata::hy4::forward::Hy4Model)
            }
            if arch == rusting_strata::cascade::ARCH {
                let cfg = rusting_strata::cascade::Config::from_gguf(&g)?;
                anyhow::ensure!(prompt.len() + cont.len() - 1 <= cfg.n_ctx, "score input exceeds context");
                anyhow::ensure!(prompt.iter().chain(&cont).all(|&id| (id as usize) < cfg.vocab), "token outside Cascade vocabulary");
                score_tokenwise!(rusting_strata::cascade::chat, rusting_strata::cascade::Cascade)
            }
            if arch == rusting_strata::kolibri::ARCH { score_tokenwise!(rusting_strata::kolibri::chat, rusting_strata::kolibri::forward::KolibriModel) }
            if arch == rusting_strata::gigachat4::ARCH { score_tokenwise!(rusting_strata::gigachat4::chat, rusting_strata::gigachat4::forward::GigaChat4Model) }
            if arch == rusting_strata::nemochonk::ARCH { score_tokenwise!(rusting_strata::nemochonk::chat, rusting_strata::nemochonk::forward::NemoModel) }
            if rusting_strata::inkling2::is_arch(arch) { score_tokenwise!(rusting_strata::inkling2::chat, rusting_strata::inkling2::forward::Inkling2Model) }
            if arch == rusting_strata::muse_glimmer::ARCH { score_tokenwise!(rusting_strata::muse_glimmer, rusting_strata::muse_glimmer::forward::MuseModel) }
            let aux_g = open_mtp_gguf(engine.aux_model_path())?;
            let m = engine.load_text_model(&g, aux_g.as_ref())?;
            if let Some(&t) = prompt.iter().chain(&cont).find(|&&t| t as usize >= m.vocab()) {
                anyhow::bail!("token id {t} out of range (vocabulary has {} tokens)", m.vocab());
            }
            let mut r = engine.text_runner(&m, &model)?;
            let mut writer = score::ScoreWriter::create(full_logits.as_deref())?;
            let feed: Vec<u32> = prompt.iter().chain(&cont[..cont.len() - 1]).copied().collect();
            let (mut argmax, mut top5) = (Vec::new(), Vec::new());
            let mut logits = r.prefill(&prompt)?;
            for i in prompt.len() - 1..feed.len() {
                if i >= prompt.len() { logits = r.step(feed[i])?; }
                writer.record_position(&logits, &mut argmax, &mut top5)?;
            }
            writer.finish()?;
            r.finish()?;
            println!("{}", serde_json::json!({"argmax": argmax, "top5": top5}));
        }
        Cmd::Generate { model, prompt, n, image, video, mut engine } => {
            anyhow::ensure!(engine.rpc.is_empty() || (image.is_empty() && video.is_none()), "images do not work with --rpc");
            let (interval, pretty, graph) = engine.status_options()?;
            term::live(false, interval, pretty, graph);
            engine.own_calib(&model);
            let _ = effective_kv(&engine.kv, engine.k.as_deref(), engine.v.as_deref())?;
            engine.ds_env()?;
            let g = engine.open_model(&model)?;
            engine.take_sampling(&g);
            engine.own_reserve(&g);
            engine.own_warn(&g);
            #[cfg(feature = "cvec")]
            let _cvec_own = engine.install_own_cvec(g.get("general.architecture").ok().and_then(|v| v.as_str()).unwrap_or(""))?;
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some("gemma4") {
                anyhow::ensure!(video.is_none(), "--video is not supported for gemma4");
                let prompt = if prompt == "-" { let mut s = String::new(); std::io::stdin().read_to_string(&mut s)?; s } else { prompt };
                let _live = term::Live::start();
                if image.is_empty() { return rusting_strata::gemma4::generate(&g, &prompt, n); }
                let mmproj = engine.mmproj_for(&model);
                let mmproj = mmproj.as_deref().context("--image needs --mmproj")?;
                let input = load_images(mmproj, &image)?;
                return rusting_strata::gemma4::generate_image(&g, &prompt, &input.grids, &input.embeddings, n);
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::muse_glimmer::ARCH) {
                anyhow::ensure!(video.is_none(), "--video is not supported for muse-glimmer");
                let prompt = if prompt == "-" { let mut s = String::new(); std::io::stdin().read_to_string(&mut s)?; s } else { prompt };
                let input = if image.is_empty() { None } else {
                    let mmproj = engine.mmproj_for(&model);
                    let mmproj = mmproj.as_deref().context("--image needs --mmproj")?;
                    Some(load_images(mmproj, &image)?)
                };
                let _live = term::Live::start();
                return rusting_strata::muse_glimmer::generate(&g, &prompt, n, input.as_ref().map(|i| (&i.grids[..], &i.embeddings[..])), engine.draft_model.as_deref());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some("glm5-next") {
                anyhow::ensure!(image.is_empty(), "--image is not supported for glm5-next");
                anyhow::ensure!(video.is_none(), "--video is not supported for glm5-next");
                let prompt = if prompt == "-" { let mut s = String::new(); std::io::stdin().read_to_string(&mut s)?; s } else { prompt };
                let _live = term::Live::start();
                return rusting_strata::glm::generate(&g, &prompt, n);
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some("deepseek41") {
                anyhow::ensure!(video.is_none(), "--video is not supported for deepseek41");
                let prompt = if prompt == "-" { let mut s = String::new(); std::io::stdin().read_to_string(&mut s)?; s } else { prompt };
                let _live = term::Live::start();
                engine.ds_threads();
                return rusting_strata::deepseek::chat::generate_images(&g, &prompt, n, &image, engine.mmproj_for(&model).as_deref());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::hy4::ARCH) {
                anyhow::ensure!(image.is_empty(), "--image is not supported for hy_v4_flash");
                anyhow::ensure!(video.is_none(), "--video is not supported for hy_v4_flash");
                let prompt = if prompt == "-" { let mut s = String::new(); std::io::stdin().read_to_string(&mut s)?; s } else { prompt };
                let _live = term::Live::start();
                return rusting_strata::hy4::chat::generate(&g, &prompt, n);
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::gigachat4::ARCH) {
                anyhow::ensure!(image.is_empty(), "--image is not supported for gigachat4");
                anyhow::ensure!(video.is_none(), "--video is not supported for gigachat4");
                let prompt = if prompt == "-" { let mut s = String::new(); std::io::stdin().read_to_string(&mut s)?; s } else { prompt };
                let _live = term::Live::start();
                return rusting_strata::gigachat4::chat::generate(&g, &prompt, n);
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::cascade::ARCH) {
                anyhow::ensure!(image.is_empty(), "--image is not supported for Cascade");
                anyhow::ensure!(video.is_none(), "--video is not supported for Cascade");
                let prompt = if prompt == "-" { let mut s = String::new(); std::io::stdin().read_to_string(&mut s)?; s } else { prompt };
                let _live = term::Live::start();
                return rusting_strata::cascade::chat::generate(&g, &prompt, n);
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::kolibri::ARCH) {
                anyhow::ensure!(image.is_empty(), "--image is not supported for kolibri1");
                anyhow::ensure!(video.is_none(), "--video is not supported for kolibri1");
                let prompt = if prompt == "-" { let mut s = String::new(); std::io::stdin().read_to_string(&mut s)?; s } else { prompt };
                let _live = term::Live::start();
                return rusting_strata::kolibri::chat::generate(&g, &prompt, n);
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::nemochonk::ARCH) {
                anyhow::ensure!(image.is_empty(), "--image is not supported for nemochonk");
                anyhow::ensure!(video.is_none(), "--video is not supported for nemochonk");
                let prompt = if prompt == "-" { let mut s = String::new(); std::io::stdin().read_to_string(&mut s)?; s } else { prompt };
                let _live = term::Live::start();
                return rusting_strata::nemochonk::chat::generate(&g, &prompt, n, engine.sampler());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::raon::ARCH) {
                anyhow::ensure!(image.is_empty(), "--image is not supported for raon1");
                anyhow::ensure!(video.is_none(), "--video is not supported for raon1");
                let prompt = if prompt == "-" { let mut s = String::new(); std::io::stdin().read_to_string(&mut s)?; s } else { prompt };
                let _live = term::Live::start();
                return rusting_strata::raon::chat::generate(&g, &prompt, n, engine.draft_model.as_deref());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) .is_some_and(rusting_strata::inkling2::is_arch) {
                anyhow::ensure!(video.is_none(), "--video is not supported for inkling2");
                let prompt = if prompt == "-" { let mut s = String::new(); std::io::stdin().read_to_string(&mut s)?; s } else { prompt };
                let _live = term::Live::start();
                let max_ctx = 0;
                let mmproj = engine.mmproj_for(&model);
                let opts = rusting_strata::inkling2::chat::Inkling2Opts {
                    max_ctx,
                    sampler: engine.sampler(),
                    seed: engine.seed,
                    thinking_budget: engine.thinking_budget,
                    think_default: engine.think_default,
                    mmproj: mmproj.clone(),
                    draft_model: engine.draft_model.clone(),
                    ngram_cfg: engine.ngram_config()?,
                };
                if image.is_empty() {
                    return rusting_strata::inkling2::chat::generate_opts(&g, &prompt, n, opts);
                }
                let mmproj = mmproj.as_deref().context("--image needs --mmproj")?;
                let input = load_images(mmproj, &image)?;
                return rusting_strata::inkling2::chat::generate_image_opts(&g, &prompt, Some((&input.grids, &input.embeddings)), n, opts);
            }
            let aux_g = open_mtp_gguf(engine.aux_model_path())?;
            let m = engine.load_text_model(&g, aux_g.as_ref())?;
            let tok = Tokenizer::from_gguf(&g)?;
            let prompt = if prompt == "-" {
                let mut s = String::new();
                std::io::stdin().read_to_string(&mut s)?;
                s
            } else { prompt };
            let prompt = if let Some(prefix) = &engine.spark_think_prefix && engine.think_default {
                if let Some((before, user)) = prompt.rsplit_once("<|user|>") {
                    format!("{before}<|user|>{prefix}{}", user.trim_start_matches(prefix.as_str()))
                } else {
                    let (tpl, jinja) = template(&g, &engine)?;
                    let mut msgs = [Msg::new("user", &prompt)];
                    engine.prepare_thinking(&mut msgs, None);
                    tpl.prompt(jinja.as_ref(), &msgs, &[], true, engine.preserve_thinking, true)?
                }
            } else { prompt };
            let vision_prompt = if image.is_empty() && video.is_none() {
                None
            } else {
                anyhow::ensure!(image.is_empty() || video.is_none(), "--video and --image cannot be combined");
                let mmproj = engine.mmproj_for(&model);
                let mmproj = mmproj.as_deref().context(if video.is_some() { "--video needs --mmproj" } else { "--image needs --mmproj" })?;
                if let Some(v) = &video {
                    let (input, stamps) = load_video(mmproj, v)?;
                    Some((build_video_prompt(&tok, &input, &stamps, &prompt)?, input))
                } else {
                    let input = load_images(mmproj, &image)?;
                    Some((build_image_prompt(&tok, &input, &image, &prompt)?, input))
                }
            };
            let ids = tok.encode(&prompt)?;
            anyhow::ensure!(!ids.is_empty() || vision_prompt.is_some(), "empty prompt");
            // The CPU state grows past --ctx; refuse the prompt the same way the GPU does.
            let n_in = vision_prompt.as_ref().map_or(ids.len(), |(p, _)| p.ids.len());
            anyhow::ensure!(n_in <= engine.ctx, "the prompt is {n_in} tokens, more than --ctx {}; raise --ctx", engine.ctx);
            let mut r = engine.text_runner(&m, &model)?;
            let mut _live = term::Live::start();
            _live.prefill_total(vision_prompt.as_ref().map_or(ids.len(), |(p, _)| p.ids.len()));
            let t0 = Instant::now();
            let (logits, n_prompt) = match vision_prompt {
                None => (r.prefill(&ids)?, ids.len()),
                Some((p, input)) => (r.chat_image(&p, &input.embeddings, &[], 0, 0, &mut _live)?.0, p.ids.len()),
            };
            let t1 = Instant::now();
            let (cpu0, split0) = (r.cpu_secs(), r.split_secs());
            let cap = room(&engine, n_prompt, n);
            let tpl = Template::detect(g.meta.get("tokenizer.chat_template").and_then(|v| v.as_str()));
            let think_cap = Some((prompt.trim_end().ends_with("<think>"), engine.thinking_budget, tpl.think_close_newlines()));
            let (out, _) = decode(&mut r, &tok, engine.mtp() > 0, &mut engine.sampler(), logits, cap, think_cap, &mut |t| { print!("{t}"); std::io::stdout().flush()?; Ok(false) })?;
            let (pp, tg) = ((t1 - t0).as_secs_f64(), t1.elapsed().as_secs_f64());
            if out.len() == cap && cap < n { eprint!("\n(stopped: the context is full at {} tokens; raise --ctx)", engine.ctx); }
            say!("\nprompt {} tok {:.2} tok/s | gen {} tok {:.2} tok/s", n_prompt, n_prompt as f64 / pp, out.len(), out.len() as f64 / tg);
            if r.expert_stats().is_some_and(|s| s.cached) { say!("experts on the CPU: {:.1}% of the gen time", 100.0 * (r.cpu_secs() - cpu0) / tg); }
            let ms = |s: f64| 1e3 * s / out.len().max(1) as f64;
            for (i, ((a, b), (a0, b0))) in r.split_secs().into_iter().zip(split0).enumerate() {
                say!("device {i}: {:.2} ms/token forward, {:.2} ms/token copy to the next device", ms(a - a0), ms(b - b0));
            }
            if !r.split_secs().is_empty() { say!("gen total {:.2} ms/token", ms(tg)); }
            r.finish()?;
        }
        Cmd::Perplexity { model, file, ctx_len: n, chunks, kld_base, mut engine } => {
            let g = engine.open_model(&model)?;
            let tok = Tokenizer::from_gguf(&g)?;
            let arch = g.get("general.architecture").ok().and_then(|v| v.as_str()).unwrap_or("");
            // ponytail: no BOS at chunk starts (llama-perplexity adds one where the vocabulary asks for it; Qwen does not).
            // NemoChonk and Cascade score llama-perplexity's tokens: their vocabularies ask for BOS, so the text starts with BOS and each
            // chunk runs with BOS in place of its first token, and `--kld-base` compares the same contexts as llama.cpp.
            let bos = if matches!(arch, rusting_strata::nemochonk::ARCH | rusting_strata::cascade::ARCH) { tok.bos() } else { None };
            let text = std::fs::read_to_string(&file).with_context(|| format!("--file {}", file.display()))?;
            let ids = tok.encode_special(&text, bos.is_some())?;
            let n_chunk = (ids.len() / n).min(chunks.unwrap_or(usize::MAX));
            anyhow::ensure!(n >= 4 && n_chunk > 0, "{} tokens: need at least one chunk of --ctx-len {n} (>= 4)", ids.len());
            engine.ctx = engine.ctx.max(n);
            // Inkling 2, Muse Glimmer, Cascade and NemoChonk run their own forwards (`Model` does not load those architectures);
            // they score the same way, so `--kld-base` compares them with another build the same as it compares
            // llama.cpp with the others.
            let mut ink = if rusting_strata::inkling2::is_arch(arch) {
                rusting_strata::inkling2::chat::gpu_defaults();
                engine.ds_env()?;
                engine.own_reserve(&g);
                Some(rusting_strata::inkling2::forward::Inkling2Model::new_with_ctx(&g, n)?)
            } else {
                None
            };
            let mut muse = if arch == rusting_strata::muse_glimmer::ARCH {
                rusting_strata::muse_glimmer::gpu_defaults();
                engine.ds_env()?;
                engine.own_reserve(&g);
                let mut mu = rusting_strata::muse_glimmer::forward::MuseModel::new(&g)?;
                mu.cfg.n_ctx = mu.cfg.n_ctx.max(n);
                Some(mu)
            } else {
                None
            };
            let mut nemo = if arch == rusting_strata::nemochonk::ARCH {
                rusting_strata::nemochonk::chat::gpu_defaults();
                engine.ds_env()?;
                engine.own_reserve(&g);
                let nm = rusting_strata::nemochonk::forward::NemoModel::new(&g)?;
                anyhow::ensure!(n <= nm.cfg.n_ctx, "--ctx-len {n} is past the context of {} tokens (--ctx)", nm.cfg.n_ctx);
                Some(nm)
            } else {
                None
            };
            let mut cascade = if arch == rusting_strata::cascade::ARCH {
                engine.ds_env()?;
                engine.own_reserve(&g);
                rusting_strata::cascade::chat::gpu_defaults();
                let model = rusting_strata::cascade::Cascade::new(&g)?;
                anyhow::ensure!(n <= model.cfg.n_ctx, "--ctx-len exceeds Cascade context");
                Some(model)
            } else { None };
            let own = ink.is_some() || muse.is_some() || nemo.is_some() || cascade.is_some();
            let aux_g = if !own { open_mtp_gguf(engine.aux_model_path())? } else { None };
            let m = if !own { Some(engine.load_text_model(&g, aux_g.as_ref())?) } else { None };
            let mut r = match &m { Some(m) => Some(engine.text_runner(m, &model)?), None => None };
            let nv = match (&ink, &muse, &nemo, &cascade, &m) {
                (Some(im), ..) => im.cfg.n_vocab,
                (_, Some(mu), ..) => mu.cfg.n_vocab,
                (_, _, Some(nm), ..) => nm.cfg.n_vocab,
                (_, _, _, Some(cm), _) => cm.cfg.vocab,
                (.., Some(m)) => m.vocab(),
                _ => unreachable!(),
            };
            let mut out = kld_base.map(|p| std::fs::File::create(p).map(std::io::BufWriter::new)).transpose()?;
            if let Some(o) = &mut out {
                o.write_all(b"_logits_")?;
                for v in [n, nv, n_chunk] { o.write_all(&(v as u32).to_le_bytes())?; }
                for &t in &ids[..n_chunk * n] { o.write_all(&t.to_le_bytes())?; }
            }
            let (mut nll, mut count, mut row) = (0f64, 0usize, Vec::new());
            let first = n / 2;
            for c in ids.chunks_exact(n).take(n_chunk) {
                let c = &ppl_chunk(c, bos);
                let mut logits = match (&mut ink, &mut muse, &mut nemo, &mut cascade, &mut r) {
                    (Some(im), ..) => { im.reset(); im.prefill(&c[..=first]) }
                    (_, Some(mu), ..) => { mu.reset(); mu.prefill(&c[..=first]) }
                    (_, _, Some(nm), ..) => { nm.reset(); nm.prefill(&c[..=first])? }
                    (_, _, _, Some(cm), _) => { cm.reset(); cm.prefill(&c[..=first]) }
                    (.., Some(run)) => { run.reset()?; run.prefill(&c[..=first])? }
                    _ => unreachable!(),
                };
                for i in first..n - 1 {
                    if i > first {
                        logits = match (&mut ink, &mut muse, &mut nemo, &mut cascade, &mut r) {
                            (Some(im), ..) => im.step(c[i]),
                            (_, Some(mu), ..) => mu.step(c[i]),
                            (_, _, Some(nm), ..) => nm.step(c[i])?,
                            (_, _, _, Some(cm), _) => cm.step(c[i]),
                            (.., Some(run)) => run.step(c[i])?,
                            _ => unreachable!(),
                        };
                    }
                    anyhow::ensure!(logits.len() == nv, "{} logits, vocabulary {nv}", logits.len());
                    nll += log_probs(&logits, c[i + 1], &mut row);
                    if let Some(o) = &mut out { for v in &row { o.write_all(&v.to_le_bytes())?; } }
                    count += 1;
                }
                eprint!("[{}]{:.4},", count / (n - 1 - first), (nll / count as f64).exp());
            }
            if let Some(o) = &mut out { o.flush()?; }
            println!("\nPPL = {:.4} over {n_chunk} chunks of {n} tokens ({count} scored)", (nll / count as f64).exp());
            if let Some(run) = &mut r { run.finish()?; }
        }
        Cmd::Bench { model, pp, tg, reps, json_out, prompt_file, mut engine } => {
            let _ = effective_kv(&engine.kv, engine.k.as_deref(), engine.v.as_deref())?;
            if let Some(f) = &prompt_file {
                let text = std::fs::read_to_string(f).with_context(|| format!("--prompt-file {}", f.display()))?;
                anyhow::ensure!(!text.trim().is_empty(), "--prompt-file {} is empty", f.display());
                let _ = BENCH_TEXT.set(text);
            }
            let g = engine.open_model(&model)?;
            engine.own_warn(&g);
            let pp = if !pp.is_empty() { pp } else if spark::is(&g) { vec![32, 384] } else { vec![512, 4096] };
            let needed = pp.iter().max().unwrap().checked_add(tg).context("benchmark context overflow")?;
            engine.ctx = engine.ctx.max(needed);
            if let Some(arch) = g.get("general.architecture").ok().and_then(|v| v.as_str()) {
                if arch == "deepseek41" || arch == "glm5-next" || arch == "gemma4" || arch == rusting_strata::hy4::ARCH || arch == rusting_strata::cascade::ARCH || arch == rusting_strata::kolibri::ARCH || arch == rusting_strata::gigachat4::ARCH || arch == rusting_strata::raon::ARCH || arch == rusting_strata::nemochonk::ARCH || arch == rusting_strata::muse_glimmer::ARCH || rusting_strata::inkling2::is_arch(arch) {
                    engine.ds_env()?;
                    // A --ctx below the test grows to fit it, as on the main engine.
                    if rusting_strata::CTX.load(std::sync::atomic::Ordering::Relaxed) != 0 { rusting_strata::CTX.store(engine.ctx, std::sync::atomic::Ordering::Relaxed); }
                    // After the context is final: the reserve is sized from the `--ctx` this run really uses.
                    engine.own_reserve(&g);
                    #[cfg(feature = "cvec")]
                    let _cvec_own = engine.install_own_cvec(arch)?;
                    let r = if arch == "deepseek41" {
                        bench_deepseek(&g, &model, &pp, tg, reps, json_out, &mut engine)
                    } else if arch == "gemma4" {
                        bench_gemma4(&g, &model, &pp, tg, reps, json_out, &mut engine)
                    } else if arch == rusting_strata::hy4::ARCH {
                        bench_hy4(&g, &model, &pp, tg, reps, json_out, &mut engine)
                    } else if arch == rusting_strata::cascade::ARCH {
                        bench_cascade(&g, &model, &pp, tg, reps, json_out, &mut engine)
                    } else if arch == rusting_strata::kolibri::ARCH {
                        bench_kolibri(&g, &model, &pp, tg, reps, json_out, &mut engine)
                    } else if arch == rusting_strata::gigachat4::ARCH {
                        bench_gigachat4(&g, &model, &pp, tg, reps, json_out, &mut engine)
                    } else if arch == rusting_strata::nemochonk::ARCH {
                        bench_nemochonk(&g, &model, &pp, tg, reps, json_out, &mut engine)
                    } else if arch == rusting_strata::raon::ARCH {
                        bench_raon(&g, &model, &pp, tg, reps, json_out, &mut engine)
                    } else if arch == rusting_strata::muse_glimmer::ARCH {
                        bench_muse(&g, &model, &pp, tg, reps, json_out, &mut engine)
                    } else if rusting_strata::inkling2::is_arch(arch) {
                        bench_inkling2(&g, &model, &pp, tg, reps, json_out, &mut engine)
                    } else {
                        bench_glm(&g, &model, &pp, tg, reps, json_out, &mut engine)
                    };
                    // What the weight budget holds at the end: the VRAM peak less the desktop and this is what the
                    // engine allocated outside the budget, the reserve `deepseek::mat::reserve_for` has to leave.
                    if let Some((_, slots, bytes)) = rusting_strata::deepseek::mat::dev_info() {
                        say!("gpu: {} MiB in the weight budget ({slots} expert slots), {} MiB of it left", bytes >> 20,
                            rusting_strata::deepseek::mat::budget_left() >> 20);
                    }
                    print_bench_build();
                    return r;
                }
            }
            let aux_g = open_mtp_gguf(engine.aux_model_path())?;
            let m = engine.load_text_model(&g, aux_g.as_ref())?;
            let tok = Tokenizer::from_gguf(&g)?;
            let mut r = engine.text_runner(&m, &model)?;
            let mut results = Vec::with_capacity(pp.len());
            for (depth, n) in pp.into_iter().enumerate() {
                let ids = prose(&tok, n)?;
                // Match the model-specific benches. Keep first-use work out of the samples.
                if depth == 0 {
                    r.reset()?;
                    r.prefill(&ids)?;
                }
                let (mut p, mut d) = (Vec::new(), Vec::new());
                for _ in 0..reps {
                    r.reset()?;
                    let t = Instant::now();
                    let l = r.prefill(&ids)?;
                    p.push(n as f64 / t.elapsed().as_secs_f64());
                    let t = Instant::now();
                    let k = if let Runner::Spark(m) = &mut r {
                        // On prose Spark V1 Chat often emits an end marker immediately.
                        // Time exactly tg forward steps, including after a marker.
                        let mut logits = l;
                        for _ in 0..tg { logits = m.prefill(&[ops::argmax(&logits) as u32])?; }
                        tg
                    } else {
                        decode(&mut r, &tok, engine.mtp() > 0, &mut Sampler::greedy(), l, tg, None, &mut |_| Ok(false))?.0.len()
                    };
                    d.push(k as f64 / t.elapsed().as_secs_f64());
                }
                let (prefill, decode_stat) = (Stat::of(&p), Stat::of(&d));
                println!("pp {n:6}: prefill {} tok/s | tg {tg}: decode {} tok/s", prefill.text(), decode_stat.text());
                // R3: the attained expert-read bandwidth (bytes per token x tokens per second), against the ~900 GB/s
                // of the V100, for the prefetch decision the window records.
                let eb = r.expert_bytes_per_token();
                let mid = if eb > 0 {
                    let mid = { let mut v = d.clone(); v.sort_by(f64::total_cmp); v[v.len() / 2] };
                    say!("expert traffic: {:.1} MB/token -> {:.1} GB/s at {mid:.1} tok/s", eb as f64 / 1048576.0, eb as f64 * mid / 1e9);
                    mid
                } else { 0.0 };
                results.push(BenchResult { pp: n, prefill, decode: decode_stat, bytes_per_token: eb, decode_median: mid });
            }
            r.finish()?;
            // After `finish()`: the expert counters are final, and the record cannot reorder `save_profile()`.
            if let Some(path) = json_out {
                let device: &[usize] = if r.backend_name() == "cpu" { &[] } else { &engine.device };
                let meta = BenchMeta {
                    backend: r.backend_name(),
                    backend_arg: engine.backend.as_deref(),
                    device,
                    model: &model,
                    ctx: engine.ctx,
                    chunk: engine.chunk(),
                    kv: &engine.kv,
                    mtp: engine.mtp(),
                    tg,
                    reps,
                };
                let unix_time = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_secs());
                let mut record = bench_record(&meta, &results, r.expert_summary().as_ref(), unix_time);
                // The arch-specific benchners print this; putting it in the JSON too gives tools one reliable source.
                let drafts = if let Runner::Gpu(g) = &r { g.drafts } else { (0, 0) };
                record["drafts"] = json!({"made": drafts.0, "accepted": drafts.1});
                let mut line = serde_json::to_string(&record)?;
                line.push('\n');
                std::fs::write(&path, line).with_context(|| format!("writing the JSON record to {}", path.display()))?;
            }
            print_bench_build();
        }
        Cmd::Calibrate { status_interval, pretty, graph, model, ctx, vram_margin, backend, device, split, kv, setup, lora, gpu: _, mtp_model, draft_model,
                         samples, reps, warmup, pp, tg, chunk_values, task, seed,
                         dry_run, timeout, minutes, out, sub } => {
            let interval = configured_status_interval(status_interval, std::env::var("STRATA_STATUS_INTERVAL").ok().as_deref(), pretty)?;
            term::live(false, interval, pretty, graph);
            set_kv_env_for(&kv, setup.k.as_deref(), setup.v.as_deref())?;  // read by Gpu::new and Vk::new; expands turbo pair aliases
            anyhow::ensure!(PRESET.get().is_none() || !model.as_ref().is_some_and(|m| m.is_dir()), "--preset holds the tuning of one model: give --model a file, not a folder");
            if !lora.is_empty() { say!("note: --lora is ignored by calibrate; calibration uses the base model"); }
            if split.is_some() { say!("note: --split is ignored by calibrate; measurements use the free-VRAM split"); }

            if let Some(CalibrateSub::Spec { model, tasks, spec_types, draft_max, ngram_n, mtp, draft_model, backend,
                                             device, ctx, vram_margin, kv, setup, pp, tg, reps, samples, seed, out, dry_run }) = sub {
                set_kv_env_for(&kv, setup.k.as_deref(), setup.v.as_deref())?;
                let mut s = CalibSettings::new(model);
                s.extra = setup.args();
                s.backend = backend; s.device = device; s.vram_margin = vram_margin; s.kv = kv;
                s.ctx = ctx; s.tasks = tasks; s.spec_types = spec_types; s.draft_max = draft_max; s.ngram_n = ngram_n;
                s.mtp_values = mtp; s.pp = vec![pp]; s.tg = tg; s.reps = reps; s.samples = samples;
                s.seed = seed; s.out = out; s.dry_run = dry_run;
                s.aux = draft_model.map(|p| ("--draft-model", p));
                ensure_spec_defaults(&mut s);
                return calibrate_spec(&s);
            }

            let Some(model) = model else { anyhow::bail!("--model PATH is required (or use `calibrate spec --model PATH`)") };
            let mut settings = CalibSettings::new(model.clone());
            settings.backend = backend;
            settings.device = device;
            settings.vram_margin = vram_margin;
            settings.kv = kv;
            settings.extra = setup.args();
            if let Some(v) = chunk_values { settings.chunk_values = v; }
            settings.threads_values = threads_to_search(setup.threads, physical_cores());
            settings.ctx = ctx;
            settings.aux = draft_model.map(|p| ("--draft-model", p)).or_else(|| mtp_model.map(|p| ("--mtp-model", p)));
            settings.samples = samples; settings.reps = reps; settings.warmup = warmup; settings.pp = pp;
            settings.tg = tg; settings.tasks = task;
            settings.seed = seed; settings.dry_run = dry_run; settings.timeout = timeout; settings.minutes = minutes; settings.out = out;
            if settings.pp.is_empty() || settings.pp.iter().any(|&n| n == 0) { anyhow::bail!("--pp needs at least one positive prompt depth"); }
            if settings.samples == 0 { anyhow::bail!("--samples must be positive"); }
            if !model.is_dir() { return calibrate_v2(&settings); }
            let list = rusting_strata::serve::list_models(&model);
            anyhow::ensure!(!list.is_empty(), "no .gguf models in {}", model.display());
            anyhow::ensure!(settings.aux.is_none(), "--mtp-model and --draft-model belong to one model: give --model a file");
            let mut failed = vec![];
            for (k, (id, path, _)) in list.iter().enumerate() {
                say!("calibrate {}/{}: {id}", k + 1, list.len());
                settings.model = path.clone();
                if let Err(e) = calibrate_v2(&settings) {
                    if serve::gpu_dead(&e) { return Err(e); }
                    say!("calibrate {id}: failed: {e:#}");
                    failed.push(id.as_str());
                }
            }
            anyhow::ensure!(failed.is_empty(), "calibration failed for {}", failed.join(", "));
        }
        Cmd::Check { model, backend, device } => {
            let g = Gguf::open(&model)?;
            if spark::is(&g) {
                let cuda = backend.as_deref() == Some("cuda") && spark::arch(&g) == spark::ARCH11;
                let mut m = if cuda {
                    spark::Spark::new_cuda(&g, spark::default_ctx(&g), device)?
                } else { spark::Spark::new(&g, spark::default_ctx(&g))? };
                let tok = Tokenizer::from_gguf(&g)?;
                m.prefill(&tok.encode("Hello")?)?;
                println!("check: {} {} ok, {} tensors, tokenizer and forward verified", spark::arch(&g), if cuda { "CUDA" } else { "CPU" }, g.tensors.len());
                return Ok(());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) .is_some_and(rusting_strata::inkling2::is_arch) {
                let m = rusting_strata::inkling2::forward::Inkling2Model::new(&g)?;
                println!("check: inkling2 ok: {} layers ({} layer runs a token), {} experts ({} used), {} tensors, every tensor of the forward is present", m.cfg.n_layer, m.cfg.n_slot(), m.cfg.n_expert, m.cfg.n_used, g.tensors.len());
                return Ok(());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::hy4::ARCH) {
                let m = rusting_strata::hy4::forward::Hy4Model::new(&g)?;
                println!("check: hy_v4_flash ok: {} layers, {} experts ({} used), {} tensors, every tensor of the forward is present", m.cfg.n_layer, m.cfg.n_expert, m.cfg.n_used, g.tensors.len());
                return Ok(());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::gigachat4::ARCH) {
                let m = rusting_strata::gigachat4::forward::GigaChat4Model::new(&g)?;
                println!("check: gigachat4 ok: {} layers, {} experts ({} used), {} tensors, every tensor of the forward is present", m.cfg.n_layer, m.cfg.n_expert, m.cfg.n_used, g.tensors.len());
                return Ok(());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::kolibri::ARCH) {
                let m = rusting_strata::kolibri::forward::KolibriModel::new(&g)?;
                println!("check: kolibri1 ok: {} layers, {} experts ({} used), {} tensors, every tensor of the forward is present", m.cfg.n_layer, m.cfg.n_expert, m.cfg.n_used, g.tensors.len());
                return Ok(());
            }
            if g.get("general.architecture")?.as_str() == Some(rusting_strata::cascade::ARCH) {
                let m = rusting_strata::cascade::Cascade::new(&g)?;
                println!("check: nemotron_h_moe ok: {} layers, {} experts, {} tensors", m.cfg.n_layer, m.cfg.n_expert, g.tensors.len());
                return Ok(());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::nemochonk::ARCH) {
                let m = rusting_strata::nemochonk::forward::NemoModel::new(&g)?;
                println!("check: nemochonk ok: {} layers ({} recurrent), {} experts ({} used), {} tensors, every tensor of the forward is present", m.cfg.n_layer, (0..m.cfg.n_layer).filter(|&il| m.cfg.recurrent(il)).count(), m.cfg.n_expert, m.cfg.n_used, g.tensors.len());
                return Ok(());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::raon::ARCH) {
                let m = rusting_strata::raon::forward::RaonModel::new(&g)?;
                println!("check: raon1 ok: {} layers, {} experts ({} used), {} tensors, every tensor of the forward is present", m.cfg.n_layer, m.cfg.n_expert, m.cfg.n_used, g.tensors.len());
                return Ok(());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::muse_glimmer::ARCH) {
                let m = rusting_strata::muse_glimmer::forward::MuseModel::new(&g)?;
                println!("check: muse-glimmer ok: {} layers, {} heads ({} kv), hidden {}, {} tensors, every tensor of the forward is present", m.cfg.n_layer, m.cfg.n_head, m.cfg.n_head_kv, m.cfg.n_embd, g.tensors.len());
                return Ok(());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some("deepseek41") {
                let c = rusting_strata::deepseek::DsConfig::from_gguf(&g)?;
                c.validate(&g)?;
                println!("check: deepseek41 ok: {} layers, {} experts ({} used), {} tensors, tensor table valid", c.n_layer, c.n_expert, c.n_used, g.tensors.len());
                return Ok(());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some("glm5-next") {
                let c = rusting_strata::glm::GlmConfig::from_gguf(&g)?;
                c.validate(&g)?;
                println!("check: glm5-next ok: {} layers ({} KDA, {} DSA) + {} NextN, {} experts ({} used), {} tensors, tensor table valid", c.n_layer, c.n_kda(), c.n_dsa(), c.n_nextn, c.n_expert, c.n_used, g.tensors.len());
                return Ok(());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some("flint") {
                let c = ModelConfig::from_gguf(&g)?;
                let n_moe = c.layers.iter().enumerate().filter(|&(il, _)| c.is_moe_layer(il)).count();
                println!("check: flint ok: {} layers ({} dense, {} MoE), {} experts ({} used), {}/{} sliding-window / no-RoPE layers, {} tensors", c.n_layer, c.n_dense, n_moe, c.n_expert, c.n_expert_used, c.swa.iter().filter(|&&s| s).count(), c.rope_layer.iter().filter(|&&r| !r).count(), g.tensors.len());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some("sensenova_loop") {
                let c = ModelConfig::from_gguf(&g)?;
                let phys_layers = c.phys_layer.iter().copied().collect::<std::collections::BTreeSet<_>>().len();
                let n_delta = c.layers.iter().filter(|&&k| k == rusting_strata::config::LayerKind::Delta).count();
                let n_attn = c.layers.len() - n_delta;
                println!("check: sensenova_loop ok: {} virtual layers ({phys_layers} physical, mhc_streams={}, {} DeltaNet, {} Attn), {} tensors", c.n_layer, c.mhc_streams, n_delta, n_attn, g.tensors.len());
            }
            let types = rusting_strata::gpu_model::gpu_weight_types(&g);
            let b = backend::open(backend.as_deref(), device)?;
            if b.name() != "vulkan" {
                say!("check: the shared-memory preflight is Vulkan-only; nothing to check on {}", b.name());
                return Ok(());
            }
            b.preflight(&types, true)?;
        }
        Cmd::Interface { models_dir } => {
            println!("{}", term::paint(term::out(), "1", concat!("RustingStrata ", env!("CARGO_PKG_VERSION"))));
            // The models picked in earlier runs come first, the last one at the top (issue #82).
            let hist = rusting_strata::expert_cache::cache_dir().join("interface-models.txt");
            let old: Vec<PathBuf> = std::fs::read_to_string(&hist).unwrap_or_default().lines().map(PathBuf::from).filter(|p| p.is_file()).collect();
            let mut models: Vec<_> = old.iter().map(|p| {
                let name = p.file_name().map_or_else(|| p.to_string_lossy(), |n| n.to_string_lossy()).into_owned();
                (name, p.clone(), std::fs::metadata(p).map_or(0, |m| m.len()))
            }).collect();
            let found = serve::list_models(&models_dir.clone().unwrap_or_else(models_dir_default)).into_iter().chain(serve::cached_models());
            for m in found {
                let p = m.1.canonicalize().unwrap_or_else(|_| m.1.clone());
                if !models.iter().any(|x| x.1 == p) { models.push(m); }
            }
            let mut args = interface_args(&mut std::io::stdin().lock(), models, rusting_strata::cuda::device_uuids().len())?;
            if let Ok(p) = std::path::Path::new(&args[2]).canonicalize() {
                let keep: Vec<_> = std::iter::once(&p).chain(old.iter().filter(|&o| *o != p)).take(10).map(|p| p.to_string_lossy()).collect();
                let _ = std::fs::create_dir_all(hist.parent().unwrap()).and_then(|_| std::fs::write(&hist, keep.join("\n") + "\n"));
            }
            if let Some(d) = models_dir.filter(|_| args[0] == "serve") { args.extend(["--models-dir".into(), d.to_string_lossy().into()]); }
            let shown: Vec<_> = args.iter().map(|a| if a.contains(' ') { format!("\"{a}\"") } else { a.clone() }).collect();
            println!("\n{} rustingstrata {}\n", term::paint(term::out(), "2", "running:"), shown.join(" "));
            // The same process image runs the command, so it behaves as if it were typed.
            let mut cmd = std::process::Command::new(std::env::current_exe()?);
            cmd.args(&args);
            #[cfg(unix)]
            return Err(std::os::unix::process::CommandExt::exec(&mut cmd).into());
            #[cfg(not(unix))]
            std::process::exit(cmd.status()?.code().unwrap_or(1));
        }
        Cmd::Chat { model, system, n, image, video, mut engine } => {
            let _ = effective_kv(&engine.kv, engine.k.as_deref(), engine.v.as_deref())?;
            let (interval, pretty, graph) = engine.status_options()?;
            term::live(false, interval, pretty, graph);
            engine.own_calib(&model);
            engine.ds_env()?;
            let g = engine.open_model(&model)?;
            let think = engine.think_default;
            engine.take_sampling(&g);
            engine.own_reserve(&g);
            engine.own_warn(&g);
            let (tpl, jinja) = template(&g, &engine)?;
            #[cfg(feature = "cvec")]
            let _cvec_own = engine.install_own_cvec(g.get("general.architecture").ok().and_then(|v| v.as_str()).unwrap_or(""))?;
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some("gemma4") {
                anyhow::ensure!(video.is_none(), "--video is not supported for gemma4");
                let input = if image.is_empty() { None } else {
                    let mmproj = engine.mmproj_for(&model);
                    let mmproj = mmproj.as_deref().context("--image needs --mmproj")?;
                    Some(load_images(mmproj, &image)?)
                };
                let _live = term::Live::start();
                return match &input {
                    Some(i) => rusting_strata::gemma4::chat(&g, system, n, think, Some((&i.grids, &i.embeddings))),
                    None => rusting_strata::gemma4::chat(&g, system, n, think, None),
                };
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::muse_glimmer::ARCH) {
                anyhow::ensure!(video.is_none(), "--video is not supported for muse-glimmer");
                let input = if image.is_empty() { None } else {
                    let mmproj = engine.mmproj_for(&model);
                    let mmproj = mmproj.as_deref().context("--image needs --mmproj")?;
                    Some(load_images(mmproj, &image)?)
                };
                let _live = term::Live::start();
                return rusting_strata::muse_glimmer::chat(&g, system, n, think, input.as_ref().map(|i| (&i.grids[..], &i.embeddings[..])), engine.draft_model.as_deref());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some("glm5-next") {
                anyhow::ensure!(image.is_empty(), "--image is not supported for glm5-next");
                anyhow::ensure!(video.is_none(), "--video is not supported for glm5-next");
                let _live = term::Live::start();
                return rusting_strata::glm::chat(&g, system, n);
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some("deepseek41") {
                anyhow::ensure!(video.is_none(), "--video is not supported for deepseek41");
                let _live = term::Live::start();
                engine.ds_threads();
                return rusting_strata::deepseek::chat::chat_images(&g, system, n, think, &image, engine.mmproj_for(&model).as_deref());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::hy4::ARCH) {
                anyhow::ensure!(image.is_empty(), "--image is not supported for hy_v4_flash");
                anyhow::ensure!(video.is_none(), "--video is not supported for hy_v4_flash");
                let _live = term::Live::start();
                return rusting_strata::hy4::chat::chat(&g, system, n, think);
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::gigachat4::ARCH) {
                anyhow::ensure!(image.is_empty(), "--image is not supported for gigachat4");
                anyhow::ensure!(video.is_none(), "--video is not supported for gigachat4");
                let _live = term::Live::start();
                return rusting_strata::gigachat4::chat::chat(&g, system, n, think);
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::cascade::ARCH) {
                anyhow::ensure!(image.is_empty(), "--image is not supported for Cascade");
                anyhow::ensure!(video.is_none(), "--video is not supported for Cascade");
                let _live = term::Live::start();
                return rusting_strata::cascade::chat::chat(&g, system, n, think);
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::kolibri::ARCH) {
                anyhow::ensure!(image.is_empty(), "--image is not supported for kolibri1");
                anyhow::ensure!(video.is_none(), "--video is not supported for kolibri1");
                let _live = term::Live::start();
                return rusting_strata::kolibri::chat::chat(&g, system, n, think);
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::nemochonk::ARCH) {
                anyhow::ensure!(image.is_empty(), "--image is not supported for nemochonk");
                anyhow::ensure!(video.is_none(), "--video is not supported for nemochonk");
                let _live = term::Live::start();
                let effort = rusting_strata::nemochonk::chat::effort(Some(think), engine.reasoning_effort.as_deref());
                return rusting_strata::nemochonk::chat::chat(&g, system, n, effort, engine.sampler(), engine.thinking_budget);
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::raon::ARCH) {
                anyhow::ensure!(image.is_empty(), "--image is not supported for raon1");
                anyhow::ensure!(video.is_none(), "--video is not supported for raon1");
                let _live = term::Live::start();
                return rusting_strata::raon::chat::chat(&g, system, n, think, engine.draft_model.as_deref());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) .is_some_and(rusting_strata::inkling2::is_arch) {
                anyhow::ensure!(video.is_none(), "--video is not supported for inkling2");
                let max_ctx = 0;
                let mmproj = engine.mmproj_for(&model);
                let opts = rusting_strata::inkling2::chat::Inkling2Opts {
                    max_ctx,
                    sampler: engine.sampler(),
                    seed: engine.seed,
                    thinking_budget: engine.thinking_budget,
                    think_default: think,
                    mmproj: mmproj.clone(),
                    draft_model: engine.draft_model.clone(),
                    ngram_cfg: engine.ngram_config()?,
                };
                let input = if image.is_empty() {
                    None
                } else {
                    let mmproj = mmproj.as_deref().context("--image needs --mmproj")?;
                    Some(load_images(mmproj, &image)?)
                };
                let _live = term::Live::start();
                return match &input {
                    Some(i) => rusting_strata::inkling2::chat::chat_image_opts(&g, system, n, Some((&i.grids, &i.embeddings)), opts),
                    None => rusting_strata::inkling2::chat::chat_opts(&g, system, n, opts),
                };
            }
            let aux_g = open_mtp_gguf(engine.aux_model_path())?;
            let m = engine.load_text_model(&g, aux_g.as_ref())?;
            let tok = Tokenizer::from_gguf(&g)?;
            let image_input = if image.is_empty() { None } else {
                let mmproj = engine.mmproj_for(&model);
                let mmproj = mmproj.as_deref().context("--image needs --mmproj")?;
                Some(load_images(mmproj, &image)?)
            };
            anyhow::ensure!(image_input.is_none() || video.is_none(), "--video and --image cannot be combined");
            let (video_input, video_stamps) = match &video {
                Some(v) => {
                    let mmproj = engine.mmproj_for(&model);
                    let mmproj = mmproj.as_deref().context("--video needs --mmproj")?;
                    let (input, stamps) = load_video(mmproj, v)?;
                    (Some(input), stamps)
                }
                None => (None, Vec::new()),
            };
            // The video belongs to the first user turn: `<video>` goes in front of that line.
            let mut video_pending = video_input.is_some();
            let mut r = engine.text_runner(&m, &model)?;
            let mut smp = engine.sampler();
            // The video's vision tokens (nx * ny a group), stamps and markers sit in every prompt, so they count against --ctx.
            let video_cost = match &video_input {
                Some(v) => v.grids.iter().map(|&(nx, ny)| nx * ny).sum::<usize>()
                    + video_stamps.iter().map(|t| tok.encode(t).map_or(0, |ids| ids.len())).sum::<usize>() + 2 * v.grids.len(),
                None => 0,
            };
            anyhow::ensure!(video_cost + n.min(engine.ctx / 4).max(1) < engine.ctx,
                "the video takes {video_cost} tokens of --ctx {}; raise --ctx", engine.ctx);
            let mut msgs: Vec<Msg> = system.iter().map(|s| Msg::new("system", s)).collect();
            let stdin = std::io::stdin();
            'turn: loop {
                print!("{}", rusting_strata::term::prompt());
                std::io::stdout().flush()?;
                let mut line = String::new();
                if stdin.lock().read_line(&mut line)? == 0 { break; }
                if line.trim().is_empty() { continue; }
                let text = if video_pending { video_pending = false; format!("<video>{}", line.trim_end()) } else { line.trim_end().to_string() };
                msgs.push(Msg::new("user", &text));
                engine.prepare_thinking(&mut msgs, None);
                // Keep room for a reply: drop the oldest user/assistant pairs (never the system message) while the
                // prompt would leave less than `n` (at most a quarter of --ctx) free. ponytail: text tokens only, an
                // image prompt can still run into "context full".
                let (first, reserve) = (system.is_some() as usize, n.min(engine.ctx / 4).max(1));
                let over = |m: &[Msg]| -> anyhow::Result<bool> { Ok(tok.encode(&tpl.prompt(jinja.as_ref(), m, &[], think, engine.preserve_thinking, true)?)?.len() + video_cost + reserve > engine.ctx) };
                let alone: Vec<Msg> = msgs[..first].iter().chain(msgs.last()).cloned().collect();
                if over(&alone)? {
                    eprintln!("(this message is too long for --ctx {}; raise --ctx)", engine.ctx);
                    msgs.pop();
                    continue;
                }
                // The first exchange carries the `<video>` placeholder, so it stays; the next oldest go instead.
                let keep = first + if video_input.is_some() { 2 } else { 0 };
                let mut dropped = 0;
                while over(&msgs)? {
                    if msgs.len() < keep + 3 {
                        eprintln!("(the video and this message do not fit --ctx {}; raise --ctx)", engine.ctx);
                        msgs.pop();
                        continue 'turn;
                    }
                    msgs.drain(keep..keep + 2);
                    dropped += 1;
                }
                if dropped > 0 { eprintln!("(context: dropped the {dropped} oldest exchange(s) to stay within --ctx {})", engine.ctx); }
                let mut _live = term::Live::start();
                let prompt = tpl.prompt(jinja.as_ref(), &msgs, &[], think, engine.preserve_thinking, true)?;
                let (ids, logits) = match &image_input {
                    Some(input) => {
                        let p = build_image_prompt(&tok, input, &image, &prompt)?;
                        let ids = p.ids.clone();
                        let logits = r.chat_image(&p, &input.embeddings, &[], 0, 0, &mut _live)?.0;
                        (ids, logits)
                    }
                    None => match &video_input {
                        Some(input) => {
                            let p = build_video_prompt(&tok, input, &video_stamps, &prompt)?;
                            let ids = p.ids.clone();
                            let logits = r.chat_image(&p, &input.embeddings, &[], 0, 0, &mut _live)?.0;
                            (ids, logits)
                        }
                        None => {
                            let (ids, logits, _) = r.chat(tok.encode(&prompt)?, &tok.encode(&tpl.prompt(jinja.as_ref(), &msgs, &[], think, engine.preserve_thinking, false)?)?, &[], &mut _live, tpl.effort_tag(think))?;
                            (ids, logits)
                        }
                    },
                };
                let think_cap = Some((prompt.trim_end().ends_with("<think>"), engine.thinking_budget, tpl.think_close_newlines()));
                smp.hist.clear();  // the penalties count this reply only, not the earlier turns
                // The reasoning is dim on a terminal; it starts in the prompt when the template opens the block itself.
                let dim = term::out();
                if dim && think_cap.is_some_and(|c| c.0) { print!("\x1b[2m"); }
                let (h0, t0) = (r.expert_summary(), Instant::now());
                let cap = room(&engine, ids.len(), n);
                let (out, _) = decode(&mut r, &tok, engine.mtp() > 0, &mut smp, logits, cap, think_cap, &mut |t| {
                    if dim { print!("{}", t.replace("<think>", "\x1b[2m<think>").replace("</think>", "</think>\x1b[0m")); } else { print!("{t}"); }
                    std::io::stdout().flush()?;
                    Ok(false)
                })?;
                println!("{}", if dim { "\x1b[0m" } else { "" });
                if out.len() == cap && cap < n { eprintln!("(stopped: the context is full at {} tokens; raise --ctx)", engine.ctx); }
                // One status line a reply: its decode speed and, with an expert cache, its own expert hit rate.
                let hit = match (h0, r.expert_summary()) {
                    (Some(a), Some(b)) if b.hits + b.misses > a.hits + a.misses =>
                        format!(", expert hit rate {:.1}%", 100.0 * (b.hits - a.hits) as f64 / (b.hits + b.misses - a.hits - a.misses) as f64),
                    _ => String::new(),
                };
                say!("decode: {:.1} tok/s, {} tok{hit}", out.len() as f64 / t0.elapsed().as_secs_f64().max(1e-9), out.len());
                msgs.push(Msg::new("assistant", &answer(&tok.decode(&out)?)));
            }
            r.finish()?;
        }
        Cmd::Serve { model, models_dir, router, default_model, addr, api_key, mcp, open, host, mut engine } => {
            rusting_strata::update::notice();
            let (interval, pretty, graph) = engine.status_options()?;
            let _server_status = term::server_status(interval, pretty, graph);
            let _ = effective_kv(&engine.kv, engine.k.as_deref(), engine.v.as_deref())?;
            engine.ds_env()?;
            // What `ds_env` set, so a `--router` load can start from it again.
            let env0: Vec<(&str, Option<std::ffi::OsString>)> = ["STRATA_DS_BACKEND", "STRATA_DS_DEVICES", "STRATA_FIXED_EXPERTS"].into_iter().map(|k| (k, std::env::var_os(k))).collect();
            anyhow::ensure!(host.auto_unload != Some(0), "--auto-unload must be at least 1 second");
            engine.parallel = host.parallel;
            engine.kv_unified = host.kv_unified;
            // Before the model is loaded: a slot count outside 1..=255 is an invalid request, not a downgrade.
            anyhow::ensure!((1..=255).contains(&engine.parallel), "--parallel {}: 1 to 255 slots", engine.parallel);
            anyhow::ensure!(kv_unified_slots_ok(engine.kv_unified, engine.parallel), "--kv-unified needs --parallel greater than 1");
            // Slot files and archive segments describe the whole model; with `--rpc` the first layers live on
            // workers, so refuse the combination at startup as documented in docs/RPC.md.
            anyhow::ensure!(engine.rpc.is_empty() || (host.slot_save_path.is_none() && host.slot_archive_dir.is_none()),
                "--slot-save-path and --slot-archive-dir do not work with --rpc");
            if let Some(p) = &host.slot_save_path {
                anyhow::ensure!(p.is_dir(), "--slot-save-path {} is not a directory", p.display());
            }
            // The conversation archive is opt-in and must not share the explicit slot-file directory.
            let archive: Option<ArchiveHandle> = match &host.slot_archive_dir {
                Some(dir) => {
                    if let Some(save) = &host.slot_save_path {
                        let same = save == dir || std::fs::canonicalize(save).ok()
                            .zip(std::fs::canonicalize(dir).ok()).is_some_and(|(a, b)| a == b);
                        anyhow::ensure!(!same, "--slot-archive-dir {} must differ from --slot-save-path {}",
                            dir.display(), save.display());
                    }
                    anyhow::ensure!(host.slot_archive_gb > 0, "--slot-archive-gb must be at least 1");
                    anyhow::ensure!(host.slot_archive_versions > 0, "--slot-archive-versions must be at least 1");
                    anyhow::ensure!(
                        host.slot_archive_per_key_gb == 0 || host.slot_archive_per_key_gb <= host.slot_archive_gb,
                        "--slot-archive-per-key-gb {} cannot exceed --slot-archive-gb {}",
                        host.slot_archive_per_key_gb,
                        host.slot_archive_gb
                    );
                    anyhow::ensure!(
                        host.slot_archive_pin_gb.is_none_or(|g| g <= host.slot_archive_gb),
                        "--slot-archive-pin-gb {} cannot exceed --slot-archive-gb {}",
                        host.slot_archive_pin_gb.unwrap_or_default(),
                        host.slot_archive_gb
                    );
                    let ttl_ms = parse_ttl(&host.slot_archive_ttl)
                        .with_context(|| format!("--slot-archive-ttl {:?}", host.slot_archive_ttl))?;
                    let cfg = ArchiveConfig {
                        dir: dir.clone(),
                        budget_bytes: host.slot_archive_gb.saturating_mul(1 << 30),
                        min_tokens: host.slot_archive_min_tokens,
                        min_delta: host.slot_archive_min_delta,
                        versions: host.slot_archive_versions,
                    };
                    let budget_bytes = cfg.budget_bytes;
                    let per_key_bytes = host.slot_archive_per_key_gb.saturating_mul(1 << 30);
                    // The default pin cap follows docs/SLOT-ARCHIVE-PHASE2.md §15: 10% of the budget. An explicit
                    // 0 means "no cap"; the pin route itself is admin-only.
                    let pin_bytes = host.slot_archive_pin_gb
                        .map_or(budget_bytes / 10, |gb| gb.saturating_mul(1 << 30));
                    let mut a = Archive::open(cfg).with_context(|| format!("opening the slot archive at {}", dir.display()))?;
                    a.set_policy(ttl_ms, per_key_bytes, pin_bytes);
                    say!("slot archive: {} ({} GiB, min {} tokens, min delta {}, {} version(s) per lineage; ttl {}, per-key {} GiB, pin cap {})",
                        dir.display(), host.slot_archive_gb, host.slot_archive_min_tokens, host.slot_archive_min_delta, host.slot_archive_versions,
                        host.slot_archive_ttl, host.slot_archive_per_key_gb,
                        if pin_bytes == 0 { "off".to_string() } else { format!("{pin_bytes} bytes") });
                    Some(std::sync::Arc::new(std::sync::Mutex::new(a)))
                }
                None => None,
            };
            // Shutdown checkpoint and periodic GC only exist with an archive. Both durations use the TTL parser
            // (`0` = off for GC); a shutdown deadline of zero would skip every slot, so it is refused when enabled.
            let (shutdown_checkpoint, gc_timer) = match &archive {
                Some(handle) => {
                    let shutdown_ms = parse_ttl(&host.slot_archive_shutdown_timeout)
                        .with_context(|| format!("--slot-archive-shutdown-timeout {:?}", host.slot_archive_shutdown_timeout))?;
                    anyhow::ensure!(!host.slot_archive_on_shutdown || shutdown_ms > 0,
                        "--slot-archive-shutdown-timeout must be at least 1s when --slot-archive-on-shutdown is set");
                    let gc_ms = parse_ttl(&host.slot_archive_gc_interval)
                        .with_context(|| format!("--slot-archive-gc-interval {:?}", host.slot_archive_gc_interval))?;
                    let shutdown = host.slot_archive_on_shutdown.then(|| Duration::from_millis(shutdown_ms));
                    if let Some(d) = shutdown {
                        say!("slot archive: shutdown checkpoint on (deadline {d:?}, then the expert-profile save)");
                    }
                    let gc = (gc_ms > 0).then(|| GcTimer::start(handle.clone(), Duration::from_millis(gc_ms)));
                    if gc.is_some() { say!("slot archive: periodic gc every {:?}", Duration::from_millis(gc_ms)); }
                    (shutdown, gc)
                }
                None => (None, None),
            };
            let dir = models_dir.unwrap_or_else(models_dir_default);
            // `--router`: find each model's file, downloading what is not on disk, before the server listens.
            let mut routed = Vec::new();
            let mut load = None;
            if router.is_some() && let Some(RouterFile { path: file, entries }) = ROUTER.get() {
                for r in entries {
                    let mut e = r.engine.clone();
                    e.parallel = host.parallel;
                    let _ = effective_kv(&e.kv, e.k.as_deref(), e.v.as_deref()).with_context(|| format!("{}: [{}]", file.display(), r.alias))?;
                    let path = resolve_model(&r.model, file.parent().unwrap_or(Path::new("")), &dir).with_context(|| format!("{}: [{}]", file.display(), r.alias))?;
                    say!("router: {} = {}", r.alias, path.display());
                    routed.push(Routed { alias: r.alias.clone(), path, engine: e, ctx_given: r.ctx_given, device_given: r.device_given, forced: r.forced.clone() });
                }
                if let Some(m) = &default_model {
                    let p = default_target(m, &routed, file.parent().unwrap_or(Path::new("")), &dir)
                        .with_context(|| format!("{}: default-model = {m}", file.display()))?;
                    say!("router: default-model = {}", p.path.display());
                    load = Some(p);
                }
            }
            let routed = std::sync::Arc::new(routed);
            let api_key = api_key.or_else(|| std::env::var("STRATA_API_KEY").ok());
            anyhow::ensure!(api_key.as_ref().is_none_or(|k| !k.is_empty()), "empty API key");
            let no_webui = host.no_webui;
            let mut allowed_hosts = host.allowed_hosts.clone();
            if allowed_hosts.is_empty() && let Ok(v) = std::env::var("STRATA_ALLOWED_HOSTS") {
                allowed_hosts.extend(v.split(',').map(str::trim).filter(|h| !h.is_empty()).map(str::to_owned));
            }
            let mut keys_time = host.api_keys.as_ref().and_then(|f| std::fs::metadata(f).and_then(|m| m.modified()).ok());
            let users = match &host.api_keys {
                Some(f) => serve::Keys::parse(&std::fs::read_to_string(f).with_context(|| format!("reading {}", f.display()))?)
                    .with_context(|| format!("in {}", f.display()))?,
                None => vec![],
            };
            anyhow::ensure!(!users.iter().any(|u| api_key.as_ref() == Some(&u.1)), "the admin key is also a customer key");
            // An empty key file would leave the server open to anyone.
            anyhow::ensure!(host.api_keys.is_none() || !users.is_empty() || api_key.is_some(), "the key file has no keys");
            let keys = std::sync::Arc::new(std::sync::RwLock::new(serve::Keys { admin: api_key, users }));
            // Beside the default models folder (its parent), whatever --models-dir says.
            let mcp = mcp.or_else(|| std::env::var_os("STRATA_MCP").map(PathBuf::from)).unwrap_or_else(|| models_dir_default().with_file_name("mcp.json"));
            // The page's chats (`chats/`) and the sandbox's files (`workspaces/`) go beside the MCP file.
            let store = std::sync::Arc::new(mcp.parent().map_or_else(PathBuf::new, PathBuf::from));
            let hub = std::sync::Arc::new(rusting_strata::mcp::Hub::new(mcp));
            let keys_file = host.api_keys.clone();
            let usage = match &host.usage_log {
                Some(f) => Some(std::sync::Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(f)
                    .with_context(|| format!("opening {}", f.display()))?)),
                None => None,
            };
            if !host.cors_origin.is_empty() { let _ = serve::CORS_ORIGINS.set(host.cors_origin.clone()); }
            let max_waiting = host.max_waiting.map_or(usize::MAX, |n| n.max(1));
            anyhow::ensure!(host.max_per_key != Some(0), "--max-per-key must be at least 1");
            anyhow::ensure!(host.max_body >= 1, "--max-body must be at least 1 MiB");
            let max_body = host.max_body.checked_mul(1 << 20).context("--max-body is too large")?;
            let url = format!("http://{addr}/");
            let listener = match TcpListener::bind(&addr) {
                Err(e) if open && e.kind() == std::io::ErrorKind::AddrInUse => { open_browser(&url); return Ok(()); }
                l => l?,
            };
            // Connections are read on their own threads, so a client that is slow to send its request does not hold
            // up the others; complete requests run one at a time, in arrival order.
            let (tx, rx) = std::sync::mpsc::channel();
            let open_conns = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let waiting = open_conns.clone();
            let stats = std::sync::Arc::new(std::sync::Mutex::new(serve::Stats::default()));
            let (st, a, k, allowed, t0) = (stats.clone(), addr.clone(), keys.clone(), allowed_hosts.clone(), Instant::now());
            let extra = std::sync::Arc::new(std::sync::Mutex::new(load.iter().filter(|m| m.section.is_none()).map(|m| m.path.clone()).collect::<Vec<_>>()));
            let offer = std::sync::Arc::new((dir.clone(), model.clone(), extra.clone(), routed.clone()));
            let (per_key, held) = (host.max_per_key, serve::Open::default());
            let stop = on_sigterm();
            // SIGTERM (systemctl stop or restart): new requests get 503, the requests accepted before it finish, and
            // the model thread then runs the optional shutdown checkpoint and the expert-profile save before the
            // process returns normally. There is deliberately no self-exit watchdog here: it could cut an admitted
            // save mid-commit (and race with the start of the checkpoint). systemd's `TimeoutStopSec` is the hard stop
            // for a drain or a wedged disk; the installed units use 300 s.
            let conn_archive = archive.clone();
            std::thread::spawn(move || for (i, conn) in listener.incoming().enumerate() {
                let mut c = match conn { Ok(c) => c, Err(e) => { say!("request {i}: {e:#}"); continue } };
                // The peer of a connection that fails before its request is read: a probe or a scanner, not the
                // client, and `netstat -ano` maps the port to the process that opened it.
                let peer = c.peer_addr().map(|p| p.to_string()).unwrap_or_else(|_| "?".into());
                if stop.load(Relaxed) {
                    let b = json!({"error": {"message": "server is stopping, retry later", "type": "overloaded_error"}}).to_string();
                    let _ = c.set_write_timeout(Some(Duration::from_secs(5)));
                    let _ = write!(c, "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 5\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len());
                    let _ = c.shutdown(std::net::Shutdown::Write);
                    continue;
                }
                // ponytail: one cap on connections read or queued (each may hold an 8 MB body), not one per key.
                if open_conns.fetch_add(1, Relaxed) >= max_waiting {
                    open_conns.fetch_sub(1, Relaxed);
                    say!("request {i}: {max_waiting} requests already waiting, answered 503");
                    let b = json!({"error": {"message": "server busy, retry later", "type": "overloaded_error"}}).to_string();
                    let _ = c.set_write_timeout(Some(Duration::from_secs(5)));
                    let _ = write!(c, "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 2\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len());
                    let _ = c.shutdown(std::net::Shutdown::Write);
                    continue;
                }
                // A changed key file takes effect from the next request; one that does not parse keeps the old keys.
                if let Some(f) = &keys_file && let Ok(t) = std::fs::metadata(f).and_then(|m| m.modified()) && Some(t) != keys_time {
                    keys_time = Some(t);
                    let mut kw = k.write().unwrap();
                    match std::fs::read_to_string(f).map_err(Into::into).and_then(|t| serve::Keys::parse(&t)) {
                        Ok(u) if u.iter().any(|u| kw.admin.as_ref() == Some(&u.1)) => say!("{}: an API key matches the admin key, keeping the old keys", f.display()),
                        // An empty file (or one caught mid-write) would leave the server open.
                        Ok(u) if u.is_empty() && kw.admin.is_none() => say!("{}: no keys, keeping the old keys", f.display()),
                        Ok(u) => { say!("{}: {} keys", f.display(), u.len()); kw.users = u; }
                        Err(e) => say!("{}: {e:#}, keeping the old keys", f.display()),
                    }
                }
                let (tx, oc, st, a, k, allowed, held, hub, offer, ar, store) = (tx.clone(), open_conns.clone(), st.clone(), a.clone(), k.clone(), allowed.clone(), held.clone(), hub.clone(), offer.clone(), conn_archive.clone(), store.clone());
                std::thread::spawn(move || {
                    // The guard of the MCP, sandbox and chat routes (see below). `local`: without keys only this
                    // computer, not through a proxy; `tools_ok`: that, the Host (or a key), an admin key, and JSON for a
                    // POST. It also decides who may send the larger bodies of a saved chat or a sandbox file.
                    let local = |r: &serve::Request| k.read().unwrap().any()
                        || (c.peer_addr().is_ok_and(|p| p.ip().to_canonical().is_loopback()) && !r.proxied && serve::host_ok(&r.host, "", &[]));
                    let tools_ok = |r: &serve::Request| local(r) && (r.method == "GET" || r.json) && {
                        let k = k.read().unwrap();
                        (k.any() || serve::host_ok(&r.host, &a, &allowed)) && k.who(&r.auth).is_some_and(|w| w.admin)
                    };
                    let q = c.set_write_timeout(Some(Duration::from_secs(30))).map_err(Into::into)
                        .and_then(|_| serve::read_request_limited(&mut BufReader::new(serve::Deadline::new(&c, Instant::now() + serve::REQUEST_TIME)), max_body, &tools_ok));
                    let reply = |v: serde_json::Value, status: &str| {
                        let b = v.to_string();
                        let _ = write!(&c, "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{b}", b.len(), cors = serve::cors(&c));
                        oc.fetch_sub(1, Relaxed);
                    };
                    // `--cors-origin`: every response head carries the CORS lines, and a browser's preflight is
                    // answered before the key check (it carries no key); the request after it still needs the key.
                    if let Ok(r) = &q { serve::cors_keep(&c, r); }
                    if let Ok(r) = &q && r.method == "OPTIONS" && serve::CORS_ORIGINS.get().is_some() {
                        let _ = serve::cors(&c);
                        let _ = write!(&c, "HTTP/1.1 204 No Content\r\n{}Content-Length: 0\r\nConnection: close\r\n\r\n", serve::cors_lines(&r.origin, &r.cors_headers));
                        oc.fetch_sub(1, Relaxed);
                        return;
                    }
                    // For load balancers: no key, no Host check, and an answer while a reply is generated.
                    if let Ok(r) = &q && r.method == "GET" && r.path == "/health" {
                        let (model, loading, slots, unloaded, name, max_context, notes, last_error) = { let g = st.lock().unwrap();
                            (g.model.is_some() && !g.loading, g.loading, g.slots, g.unloaded,
                             g.model.clone().unwrap_or_else(|| g.file.clone()), g.ctx, g.notes.clone(), g.last_error) };
                        let waiting = oc.load(Relaxed) - 1;
                        // A model that `--auto-unload` freed still answers chats (after its load), so it is "ok".
                        return if let Some(error) = last_error.filter(|_| !loading && !unloaded) {
                            reply(json!({"status":"degraded","service":"rustingstrata","model":name,"max_context":max_context,"last_error":error,"waiting":waiting,"slots":slots,"notes":notes}), "503 Service Unavailable")
                        } else if unloaded { reply(json!({"status": "ok", "service": "rustingstrata", "model": name, "max_context": max_context, "unloaded": true, "waiting": waiting}), "200 OK") }
                            else if model { reply(json!({"status": "ok", "service": "rustingstrata", "model": name, "max_context": max_context, "waiting": waiting, "slots": slots, "notes": notes}), "200 OK") }
                            else { reply(json!({"status": if loading { "loading" } else { "no model" }}), "503 Service Unavailable") };
                    }
                    // The page's side panel is answered here, so it stays current while a reply is generated or a
                    // model loads. A bad Host or key falls through to `handle`, which refuses it.
                    if let Ok(r) = &q && r.method == "GET" && matches!(r.path.as_str(), "/api/stats" | "/metrics") && let k = k.read().unwrap().clone()
                        && (k.any() || serve::host_ok(&r.host, &a, &allowed)) && k.who(&r.auth).is_some_and(|w| w.admin) {
                        if r.path == "/metrics" {
                            let mut b = st.lock().unwrap().prometheus(oc.load(Relaxed) - 1, t0.elapsed().as_secs());
                            if let Some(a) = &ar && let Ok(a) = a.lock() { archive_prometheus(&a.stats(), a.pinned_bytes(), &mut b); }
                            let _ = write!(&c, "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n\r\n{b}", b.len(), cors = serve::cors(&c));
                            oc.fetch_sub(1, Relaxed);
                            return;
                        }
                        let mut g = st.lock().unwrap();
                        g.refresh_live();
                        let mut v = json!(*g);
                        drop(g);
                        (v["system"], v["uptime_s"]) = (serve::system(), t0.elapsed().as_secs().into());
                        if let Some(a) = &ar && let Ok(a) = a.lock() { v["archive"] = archive_metrics(&a.stats(), a.pinned_bytes()); }
                        return reply(v, "200 OK");
                    }
                    // MCP tools, the sandbox and the stored chats of the page (one guard for all three). Answered here:
                    // a tool or a command can run for minutes and must not hold the model's queue. The checks are those
                    // of `handle`: Host (or a key), admin, and JSON for a POST (a form post from another site needs no
                    // CORS preflight, a JSON one does and gets no answer). A request that fails one falls through to
                    // `handle`, which refuses it.
                    // Without keys only this computer may use them: on `--addr 0.0.0.0` a tool call from the network
                    // would otherwise need nothing but a matching Host header. Behind a reverse proxy or a tunnel on
                    // this computer every peer is loopback, so a proxy's header or a Host that is not a loopback
                    // name is refused too. A proxy that sends neither cannot be told apart from a local browser:
                    // docs/USAGE.md says to set a key there.
                    if let Ok(r) = &q && let route = r.path.split('?').next().unwrap_or_default()
                        && (matches!((r.method.as_str(), route), ("GET", "/api/mcp") | ("POST", "/api/mcp/reload" | "/api/mcp/call"))
                            || rusting_strata::sandbox::route(&r.method, route) || rusting_strata::chats::route(&r.method, route)) {
                        if !local(r) {
                            return reply(json!({"error": {"message": "tools and saved chats need an API key (--api-key) for requests from another computer or through a proxy", "type": "forbidden"}}), "403 Forbidden");
                        }
                        if tools_ok(r) {
                            if rusting_strata::chats::route(&r.method, route) {
                                let (status, v) = rusting_strata::chats::answer(&store, &r.method, &r.path, &r.body);
                                return reply(v, status);
                            }
                            if rusting_strata::sandbox::route(&r.method, route) {
                                if route == "/api/sandbox/run" { say!("request {i}: run a command"); }
                                if route == "/api/sandbox/setup" { say!("request {i}: making the sandbox image, this takes minutes"); }
                                let (status, head, b) = rusting_strata::sandbox::answer(&store, &r.method, &r.path, &r.body, &|| serve::gone(&c));
                                if status.starts_with('5') { say!("request {i}: {}", serde_json::from_slice::<serde_json::Value>(&b).unwrap_or_default()["error"]["message"].as_str().unwrap_or(status)); }
                                let _ = write!(&c, "HTTP/1.1 {status}\r\n{head}Cache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n", b.len(), cors = serve::cors(&c));
                                let _ = c.write_all(&b);
                                oc.fetch_sub(1, Relaxed);
                                return;
                            }
                            if route != "/api/mcp/call" { return reply(hub.list(r.method == "POST"), "200 OK"); }
                            let v: serde_json::Value = serde_json::from_slice(&r.body).unwrap_or_default();
                            let (server, tool) = (v["server"].as_str().unwrap_or_default(), v["tool"].as_str().unwrap_or_default());
                            say!("request {i}: mcp {server} {tool}");
                            return match hub.call(server, tool, if v["arguments"].is_object() { v["arguments"].clone() } else { json!({}) }) {
                                Ok(v) => reply(v, "200 OK"),
                                Err(e) => { say!("request {i}: mcp {server} {tool}: {e:#}"); reply(json!({"error": {"message": format!("{e:#}"), "type": "server_error"}}), "502 Bad Gateway") }
                            };
                        }
                    }
                    // A malformed request, a wrong key, the page and the model list are answered here, not in the queue,
                    // where without `--parallel` they would wait for the reply being generated (`handle` checks the key
                    // again: the keys may change meanwhile). The page holds no secret, so it loads without the key (it
                    // asks for it); without keys the Host check stops DNS rebinding.
                    let who = q.as_ref().ok().and_then(|r| k.read().unwrap().who(&r.auth));
                    match &q {
                        Err(e) => {
                            say!("request {i} from {peer}: {e:#}");
                            let (status, cors, drain_cap) = match e.downcast_ref::<serve::BodyTooLarge>() {
                                Some(big) => ("413 Content Too Large", serve::cors_lines(&big.origin, ""), big.limit.saturating_mul(2).clamp(serve::DRAIN_BYTES, 512 << 20)),
                                None => ("400 Bad Request", String::new(), serve::DRAIN_BYTES),
                            };
                            let b = json!({"error": {"message": format!("{e:#}"), "type": "invalid_request_error"}}).to_string();
                            let resp = format!(
                                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{b}",
                                b.len()
                            );
                            if c.write_all(resp.as_bytes()).is_ok() && e.downcast_ref::<std::io::Error>().is_none() {
                                let _ = c.flush();
                                serve::drain_before_close(&c, drain_cap, serve::DRAIN_TIME, serve::DRAIN_IDLE);
                            } else {
                                let _ = c.shutdown(std::net::Shutdown::Write);
                            }
                            oc.fetch_sub(1, Relaxed);
                            return;
                        }
                        Ok(r) if r.method == "GET" && r.path == "/" && !no_webui && (k.read().unwrap().any() || serve::host_ok(&r.host, &a, &allowed)) => {
                            let _ = write!(&c, "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nX-Frame-Options: DENY\r\nContent-Security-Policy: frame-ancestors 'none'\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{PAGE}", PAGE.len(), cors = serve::cors(&c));
                            oc.fetch_sub(1, Relaxed);
                            return;
                        }
                        // The KaTeX files of the page (math in replies), under /katex/ with the same checks as the page.
                        // The files never change with the server running, so the browser may keep them.
                        Ok(r) if r.method == "GET" && (k.read().unwrap().any() || serve::host_ok(&r.host, &a, &allowed))
                            && let Some(file) = r.path.strip_prefix("/katex/")
                            && let Some((_, ty, b)) = serve::KATEX.iter().find(|&(n, _, _)| *n == file) => {
                            let _ = write!(&c, "HTTP/1.1 200 OK\r\nContent-Type: {ty}\r\nCache-Control: max-age=31536000, immutable\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", b.len());
                            let _ = c.write_all(b);
                            oc.fetch_sub(1, Relaxed);
                            return;
                        }
                        Ok(_) if who.is_none() =>
                            return reply(json!({"error": {"message": "missing or wrong API key", "type": "invalid_api_key"}}), "401 Unauthorized"),
                        // Clients list the models often; a model still loading is listed, as its chats wait for the load.
                        Ok(r) if r.method == "GET" && r.path.split('?').next().is_some_and(|p| p == "/v1/models" || p.starts_with("/v1/models/")) && (k.read().unwrap().any() || serve::host_ok(&r.host, &a, &allowed)) => {
                            let created = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_secs());
                            let (m, file, n_ctx, n_ctx_train, efforts) = {
                                let state = st.lock().unwrap();
                                (state.model.clone(), state.file.clone(), state.ctx, state.ctx_train, state.efforts.clone())
                            };
                            // Expose the context in the shapes common OpenAI-compatible clients read. The
                            // OpenAI schema has no context field, so clients disagree: OpenRouter-style
                            // `context_length`/`top_provider`, vLLM's `max_model_len`, and a nested `meta` for
                            // clients that already read the RustingStrata extension.
                            let mut data: Vec<_> = m.iter().map(|id| json!({
                                "id": id, "object": "model", "created": created, "owned_by": "strata",
                                "context_length": n_ctx,
                                "max_context_length": n_ctx,
                                "max_model_len": n_ctx,
                                "context_window": n_ctx,
                                "top_provider": {"context_length": n_ctx},
                                "reasoning_efforts": efforts,
                                "meta": {"n_ctx": n_ctx, "n_ctx_train": n_ctx_train, "context_length": n_ctx, "reasoning_effort": efforts}
                            })).collect();
                            // An admin key also sees the other models the server offers, by file name: a chat request
                            // that names one loads it (`Serving::other`). Customer keys may not load models.
                            // ponytail: the folders are read for every list; cache the names if a client polls hard.
                            if who.as_ref().is_some_and(|w| w.admin) {
                                let mut seen: Vec<String> = m.into_iter().collect();
                                for (id, p, _) in offered(&offer.0, offer.1.as_ref(), &offer.2.lock().unwrap(), &offer.3) {
                                    let id = if p.section.is_some() { id } else {
                                        let id = stem(&p.path);
                                        if id == file { continue; }
                                        id
                                    };
                                    if !seen.contains(&id) { data.push(json!({"id": id, "object": "model", "created": created, "owned_by": "strata"})); seen.push(id); }
                                }
                            }
                            if let Some(id) = r.path.split('?').next().unwrap_or_default().strip_prefix("/v1/models/") {
                                let model = percent_encoding::percent_decode_str(id).decode_utf8().ok()
                                    .and_then(|id| data.into_iter().find(|m| m["id"] == id.as_ref()));
                                return match model {
                                    Some(model) => reply(model, "200 OK"),
                                    None => reply(json!({"error":{"type":"model_not_found","message":"unknown model"}}), "404 Not Found"),
                                };
                            }
                            return reply(json!({"object": "list", "data": data}), "200 OK");
                        }
                        // llama-server's server properties: clients with a llama.cpp provider (maki, issue #131) read
                        // the context length here.
                        Ok(r) if r.method == "GET" && r.path.split('?').next() == Some("/props") && (k.read().unwrap().any() || serve::host_ok(&r.host, &a, &allowed)) => {
                            let state = st.lock().unwrap();
                            let alias = state.model.clone().unwrap_or_else(|| state.file.clone());
                            let b = json!({"role": "model", "model_alias": alias, "model_path": state.file, "total_slots": state.slots.max(1),
                                "default_generation_settings": {"n_ctx": state.ctx, "params": {}}, "n_ctx_train": state.ctx_train,
                                "build_info": concat!("rustingstrata ", env!("CARGO_PKG_VERSION"))});
                            drop(state);
                            return reply(b, "200 OK");
                        }
                        // `GET /slots` (gputaskman polls it) is answered here from the model thread's last snapshot, so it can answer during prefill.
                        Ok(r) if r.method == "GET" && r.path.split('?').next() == Some("/slots")
                            && (k.read().unwrap().any() || serve::host_ok(&r.host, &a, &allowed)) => {
                            let (status, body) = {
                                let mut st = st.lock().unwrap();
                                if st.slot_list.len() == 1 && st.state == "reading" {
                                    st.refresh_live();
                                    let read = st.live_prompt_read;
                                    st.slot_list[0].advance(read);
                                }
                                serve::inline_slots_reply(&st, who.as_ref())
                            };
                            return reply(body, status);
                        }
                        _ => {}
                    }
                    // A customer key over `--max-per-key` is refused here, before it takes a place in the queue.
                    let hold = match (who.as_ref(), per_key) {
                        (Some(w), Some(cap)) if !w.admin => match serve::Hold::take(&held, w.id, cap) {
                            Some(h) => Some(h),
                            None => {
                                say!("request {i}: {} already has {cap} requests open, answered 429", w.name);
                                let b = json!({"error": {"message": format!("this key already has {cap} requests open, retry later"), "type": "rate_limit_error"}}).to_string();
                                let _ = write!(&c, "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{b}", b.len(), cors = serve::cors(&c));
                                oc.fetch_sub(1, Relaxed);
                                return;
                            }
                        },
                        _ => None,
                    };
                    // A streamed chat for a model that answers one request at a time gets its head while it waits.
                    let mut q = q;
                    if let Ok(r) = &mut q && st.lock().unwrap().own && r.method == "POST" && r.path == "/v1/chat/completions" && who.is_some()
                        && (k.read().unwrap().any() || serve::host_ok(&r.host, &a, &allowed))
                        && serde_json::from_slice::<serde_json::Value>(&r.body).is_ok_and(|v| v["stream"] == true) {
                        r.queued = serve::Queued::start(&c).ok();
                    }
                    let _ = tx.send((c, q, i, hold));
                });
            });
            let spill = archive.as_ref().map(|a| SpillQueue::start(a.clone()));
            let s = Serving { rx: rx.into(), waiting, stop, addr, allowed_hosts, keys, usage, max_tokens: host.max_tokens.unwrap_or(usize::MAX), dir, model: model.clone(), extra,
                dl: Default::default(), stats, opts: Default::default(), idle: host.auto_unload.map(Duration::from_secs).into(),
                slot_dir: host.slot_save_path.clone(), archive, spill, pending: Default::default(), asleep: Default::default(), parked: Default::default(), alias: host.alias,
                #[cfg(feature = "cvec")] cvec_on: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(!engine.cvec_off)), #[cfg(feature = "cvec")] cvec_meta: Default::default(),
                shutdown_checkpoint, _gc: gc_timer, routed, base: engine.clone() };
            // The model to load next and the /api/load request waiting for the outcome (none for --model).
            let mut next = model.map(ModelTarget::file).or(load).map(|p| (p, None));
            // The user's own STRATA_PLE (or --ple, which start put there): the table of a model with no --ple and none chosen on the page.
            let ple0 = std::env::var_os("STRATA_PLE");
            // `--threads`, which sizes rayon's global pool: the page's `threads` 0 takes it back.
            let threads0 = engine.threads;
            // `--router`: `--ctx` as given on the command line or above the first section.
            let ctx0 = rusting_strata::CTX.load(Relaxed);
            say!("listening on {} (models folder: {})", term::hl(&url), s.dir.display());
            // Chats wait while a model loads; the page shows at once.
            if open { open_browser(&url); }
            loop {
                let (target, mut w) = match next.take() {
                    Some(x) => x,
                    None => match s.serve(None, &engine) {
                        // Another model replaces the one `--auto-unload` freed.
                        Next::Load(p, w) => { *s.asleep.lock().unwrap() = None; (p, Some(w)) }
                        Next::Wake(p) => (p, None),
                        Next::Unload(w) => {
                            let model = s.asleep.lock().unwrap().as_ref().map(|(t, _)| s.name(t));
                            send_unload_reply(w, model.as_deref());
                            continue;
                        }
                        _ => return Ok(()),
                    },
                };
                let p = &target.path;
                // The page's load options stay for later loads; a load that fails takes the old ones back.
                let (old, old_ctx, old_ds_devices) = (engine.clone(), rusting_strata::CTX.load(Relaxed), std::env::var_os("STRATA_DS_DEVICES"));
                let o = s.opts.lock().unwrap().take();
                // `--router`: each load starts from its model's flags (its section over the shared ones), or from the shared ones and the command line for
                // a model without a section; this load's options from the page go on top. The page's projector choices stay.
                let mut prep = Ok(());
                if !s.routed.is_empty() {
                    let r = target.route(&s.routed);
                    let aux = std::mem::take(&mut engine.aux);
                    engine = r.map_or_else(|| s.base.clone(), |r| r.engine.clone());
                    engine.aux = aux;
                    // SAFETY: between loads, as `set_kv_env_for` below; no model thread runs.
                    for (k, v) in &env0 { match v { Some(v) => unsafe { std::env::set_var(k, v) }, None => unsafe { std::env::remove_var(k) } } }
                    prep = engine.ds_env_with(r.map_or_else(|| DEVICE_GIVEN.load(Relaxed), |r| r.device_given))
                        .and_then(|()| set_kv_env_for(&engine.kv, engine.k.as_deref(), engine.v.as_deref()));
                    rusting_strata::CTX.store(r.map_or(ctx0, |r| if r.ctx_given { r.engine.ctx } else { 0 }), Relaxed);
                }
                if prep.is_ok() && !o.is_null() {
                    prep = engine.with(&o).and_then(|next_e| {
                        engine = next_e;
                        if o["threads"] == 0 { engine.threads = threads0; }
                        // Its --router section's, else the server's.
                        if o["ple_rows"] == "" { engine.ple_rows = target.route(&s.routed).map_or(&s.base, |r| &r.engine).ple_rows.clone(); }
                        // The models outside the main engine read their limit here (`ctx_limit`).
                        if !o["ctx"].is_null() { rusting_strata::CTX.store(engine.ctx, Relaxed); }
                        if !o["device"].is_null() {
                            // SAFETY: between loads, before the next model opens its GPUs.
                            unsafe { std::env::set_var("STRATA_DS_DEVICES", engine.device.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",")) }
                        }
                        // `runner` also sets it, and calibrate runs before `runner`.
                        set_kv_env_for(&engine.kv, engine.k.as_deref(), engine.v.as_deref())
                    });
                }
                // The n-gram table the page chose for this model, else its --ple (a --router section's), else STRATA_PLE. Gguf::open and calibrate's runs read it.
                let aux = if prep.is_ok() { engine.set_aux(&o, p) } else { Ok(()) };
                if prep.is_ok() && aux.is_ok() {
                    // SAFETY: as `set_kv_env_for` above, between loads.
                    match engine.ple_for(p).map(Path::as_os_str).or(ple0.as_deref()) {
                        Some(v) => unsafe { std::env::set_var("STRATA_PLE", v) },
                        None => unsafe { std::env::remove_var("STRATA_PLE") },
                    }
                }
                // The page's calibrate button: measure with no model loaded, then load with the measured chunk and MTP
                // (they replace `--chunk`/`--mtp` and the page's earlier values).
                let cal = if let Err(e) = prep.and(aux) { Err(e) } else if o["calibrate"] == true && engine.gpu {
                    (engine.chunk, engine.mtp) = (None, None);
                    set_kv_env_for(&engine.kv, engine.k.as_deref(), engine.v.as_deref())?;
                    s.stats.lock().unwrap().unload(Some(s.name(&target)));
                    // A margin the page never set stays unset in the measurements too.
                    vram_margins(&engine.margin_spec(), &engine.device)
                        .map(|mb| if engine.margin_given() { mb } else { vec![] })
                        .and_then(|mb| {
                            let _ = split_arg(engine.split.as_deref(), engine.device.len())?;
                            if engine.split.is_some() {
                                say!("note: --split is ignored by calibrate; measurements use the free-VRAM split");
                            }
                            calibrate(p, &engine, &mb)
                        })
                } else { Ok(()) };
                // The page's CPU threads: the load runs in a pool of its own, as rayon's global pool is built once.
                let run = cal.and_then(|()| match engine.threads.filter(|_| engine.threads != threads0) {
                    Some(n) => rayon::ThreadPoolBuilder::new().num_threads(n).thread_name(|i| format!("strata-cpu-{i}"))
                        .stack_size(8 << 20).build()?.install(|| serve_model(&target, engine.clone(), &s, &mut w)),
                    None => serve_model(&target, engine.clone(), &s, &mut w),
                });
                match run {
                    Ok((Next::Load(p, w), _)) => next = Some((p, Some(w))),
                    // A chat request named another model. This one comes back with the next chat if that load fails.
                    Ok((Next::Wake(q), ctx)) => { *s.asleep.lock().unwrap() = Some((target, ctx)); next = Some((q, None)); }
                    // `--auto-unload`: `serve_model` has freed the model. Its name stays in the model list, as a chat
                    // loads it again.
                    Ok((Next::Idle, ctx)) => {
                        say!("unloaded {} after {} s without a chat request", p.display(), s.idle.lock().unwrap().map_or(0, |d| d.as_secs()));
                        s.sleep(target, ctx);
                    }
                    Ok((Next::Unload(w), ctx)) => {
                        let name = s.name(&target);
                        s.sleep(target, ctx);
                        say!("unloaded {name} on request");
                        send_unload_reply(w, Some(&name));
                    }
                    Ok(_) => return Ok(()),
                    // The load for a chat request failed (after `--auto-unload` another program may hold the VRAM now):
                    // the chat that asked for it gets the error. The next chat loads the model that was there before
                    // (the one `--auto-unload` freed, or the one the request replaced); with none, no model is loaded.
                    Err(e) if w.is_none() && s.parked.lock().unwrap().is_some() => {
                        say!("loading {}: {e:#}", p.display());
                        let (mut c, ..) = s.parked.lock().unwrap().take().unwrap();
                        s.waiting.fetch_sub(1, Relaxed);
                        let b = json!({"error": {"message": format!("loading {}: {e:#}", stem(p)), "type": "server_error"}}).to_string();
                        let _ = write!(c, "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 10\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{b}", b.len(), cors = serve::cors(&c));
                        let back = s.asleep.lock().unwrap().take();
                        match back { Some((a, ctx)) => s.sleep(a, ctx), None => s.stats.lock().unwrap().unload(None) }
                    }
                    Err(e) if w.is_none() => return Err(e),
                    Err(e) => {
                        engine = old;
                        rusting_strata::CTX.store(old_ctx, Relaxed);
                        // SAFETY: between loads, after the failed load attempt has dropped.
                        match old_ds_devices {
                            Some(v) => unsafe { std::env::set_var("STRATA_DS_DEVICES", v) },
                            None => unsafe { std::env::remove_var("STRATA_DS_DEVICES") },
                        }
                        set_kv_env_for(&engine.kv, engine.k.as_deref(), engine.v.as_deref())?;
                        let _ = engine.own_margin();
                        let _ = engine.vision_gpu();
                        {
                            let mut st = s.stats.lock().unwrap();
                            st.unload(None);
                            if vram_short(&e) { st.last_error = Some("out of memory"); }
                        }
                        say!("loading {}: {e:#}", p.display());
                        let b = json!({"error": {"message": format!("{e:#}"), "type": "server_error"}}).to_string();
                        let mut w = w.unwrap(); let _ = write!(w, "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{b}", b.len(), cors = serve::cors(&w));
                    }
                }
            }
        }
    }
    Ok(())
}

/// `n` tokens of varied prose, repeated: the prefill prompt for `bench` and `calibrate`.
/// `bench --prompt-file`: the text `prose` repeats instead of its paragraph.
static BENCH_TEXT: std::sync::OnceLock<String> = std::sync::OnceLock::new();

fn prose(tok: &Tokenizer, n: usize) -> anyhow::Result<Vec<u32>> {
    if let Some(text) = BENCH_TEXT.get() {
        let mut ids = tok.encode(text)?;
        anyhow::ensure!(!ids.is_empty(), "--prompt-file gives no tokens");
        while ids.len() < n { ids.extend_from_within(..); }
        ids.truncate(n);
        return Ok(ids);
    }
    let text = "The river town woke before dawn. Fishermen checked their nets, bakers lit ovens, and a clockmaker \
        argued with his apprentice about gears, tides and the price of brass. In 1874 the bridge washed away; \
        the council voted 7 to 5 to rebuild it in stone. ";
    let ids: Vec<u32> = tok.encode(&text.repeat(n / 20 + 1))?.into_iter().take(n).collect();
    anyhow::ensure!(ids.len() == n, "prose prompt too short");
    Ok(ids)
}

/// Expert-cache counters for a DeepSeek/GLM bench run. `tensors_per_expert` is 3 (gate, up, down).
fn big_expert_stats(layers: usize, n_expert: usize) -> Option<ExpertStats> {
    let (_backend, resident, _bytes) = rusting_strata::deepseek::mat::dev_info()?;
    let l = &rusting_strata::deepseek::mat::EX_LOOKUPS;
    Some(ExpertStats {
        hits: l[0].swap(0, Relaxed) as usize,
        misses: l[1].swap(0, Relaxed) as usize,
        swaps: 0,
        resident,
        total: 3 * layers * n_expert,
        bytes_per_token: 0,
        cached: true,
        all_fast: false,
    })
}

fn write_bench_json(path: Option<PathBuf>, meta: &BenchMeta, results: &[BenchResult], expert: Option<&ExpertStats>) -> anyhow::Result<()> {
    let Some(path) = path else { return Ok(()) };
    let unix_time = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let record = bench_record(meta, results, expert, unix_time);
    let mut line = serde_json::to_string(&record)?;
    line.push('\n');
    std::fs::write(&path, line).with_context(|| format!("writing the JSON record to {}", path.display()))?;
    Ok(())
}

fn decode_greedy_big(m: &mut dyn FnMut(u32) -> anyhow::Result<Vec<f32>>, logits: Vec<f32>, eos: &[u32], tg: usize) -> anyhow::Result<usize> {
    let mut logits = logits;
    let mut n = 0;
    for i in 0..tg {
        let next = ops::argmax(&logits) as u32;
        if eos.contains(&next) { break; }
        n += 1;
        if i + 1 < tg { logits = m(next)?; }
    }
    Ok(n)
}

/// `strata bench` for DeepSeek-V4.1 (token-at-a-time reference forward, GPU matvecs when enabled).
fn bench_deepseek(g: &Gguf, model: &Path, pp: &[usize], tg: usize, reps: usize, json_out: Option<PathBuf>, engine: &mut Engine) -> anyhow::Result<()> {
    rusting_strata::deepseek::chat::ds_defaults();
    engine.ds_threads();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = rusting_strata::deepseek::forward::DsModel::new(g)?;
    let eos = tok.eos_ids();
    let mut results = Vec::with_capacity(pp.len());
    // One untimed prefill first, as llama-bench does: the first run reads the experts off disk (page cache cold),
    // which is load time, not prefill speed.
    if let Some(&n) = pp.first() { m.reset(); m.prefill(&prose(&tok, n)?); }
    for &n in pp {
        let ids = prose(&tok, n)?;
        let (mut p, mut d) = (Vec::new(), Vec::new());
        for _ in 0..reps {
            m.reset();
            let t = Instant::now();
            let logits = m.prefill(&ids);
            p.push(n as f64 / t.elapsed().as_secs_f64());
            let t = Instant::now();
            let k = decode_greedy_big(&mut |t| Ok(m.step(t)), logits, &eos, tg)?;
            d.push(k as f64 / t.elapsed().as_secs_f64());
        }
        let (prefill, decode_stat) = (Stat::of(&p), Stat::of(&d));
        println!("pp {n:6}: prefill {} tok/s | tg {tg}: decode {} tok/s", prefill.text(), decode_stat.text());
        results.push(BenchResult { pp: n, prefill, decode: decode_stat, bytes_per_token: 0, decode_median: 0.0 });
    }
    let expert = big_expert_stats(m.cfg.n_layer, m.cfg.n_expert);
    let backend = rusting_strata::deepseek::mat::dev_info().map_or("cpu", |i| i.0);
    let meta = BenchMeta {
        backend,
        backend_arg: engine.backend.as_deref(),
        device: if backend == "cpu" { &[] } else { &engine.device },
        model,
        ctx: engine.ctx,
        chunk: 1,
        kv: &engine.kv,
        mtp: 0,
        tg,
        reps,
    };
    write_bench_json(json_out, &meta, &results, expert.as_ref())
}

/// What a forward outside the main engine returned: most cannot fail, NemoChonk's can run out of room on the card.
trait Ran { type T; fn ran(self) -> anyhow::Result<Self::T>; }
impl Ran for Vec<f32> { type T = Self; fn ran(self) -> anyhow::Result<Self> { Ok(self) } }
impl Ran for usize { type T = Self; fn ran(self) -> anyhow::Result<Self> { Ok(self) } }
impl<T> Ran for anyhow::Result<T> { type T = T; fn ran(self) -> Self { self } }

/// `strata bench` for a token-by-token forward (GPU matvecs when enabled); `$decode` runs the greedy tokens and
/// returns their count (`step` after step by default).
macro_rules! bench_tokenwise {
    ($name:ident, $model:ty) => {
        bench_tokenwise!($name, $model, |m: &mut $model, logits: Vec<f32>, eos: &[u32], tg: usize| decode_greedy_big(&mut |t| m.step(t).ran(), logits, eos, tg), 0);
    };
    ($name:ident, $model:ty, $decode:expr, $mtp:expr) => {
fn $name(g: &Gguf, model: &Path, pp: &[usize], tg: usize, reps: usize, json_out: Option<PathBuf>, engine: &mut Engine) -> anyhow::Result<()> {
    rusting_strata::deepseek::chat::gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = <$model>::new(g)?;
    let eos = tok.eos_ids();
    let mut results = Vec::with_capacity(pp.len());
    // One untimed prefill first, as llama-bench does: the first run reads the experts off disk (page cache cold),
    // which is load time, not prefill speed.
    if let Some(&n) = pp.first() { m.reset(); m.prefill(&prose(&tok, n)?).ran()?; }
    for &n in pp {
        let ids = prose(&tok, n)?;
        let (mut p, mut d) = (Vec::new(), Vec::new());
        for _ in 0..reps {
            m.reset();
            let t = Instant::now();
            let logits = m.prefill(&ids).ran()?;
            p.push(n as f64 / t.elapsed().as_secs_f64());
            let t = Instant::now();
            let k = ($decode)(&mut m, logits, &eos, tg).ran()?;
            d.push(k as f64 / t.elapsed().as_secs_f64());
        }
        let (prefill, decode_stat) = (Stat::of(&p), Stat::of(&d));
        println!("pp {n:6}: prefill {} tok/s | tg {tg}: decode {} tok/s", prefill.text(), decode_stat.text());
        results.push(BenchResult { pp: n, prefill, decode: decode_stat, bytes_per_token: 0, decode_median: 0.0 });
    }
    let expert = big_expert_stats(m.cfg.n_layer, m.cfg.n_expert);
    let backend = rusting_strata::deepseek::mat::dev_info().map_or("cpu", |i| i.0);
    let meta = BenchMeta {
        backend,
        backend_arg: engine.backend.as_deref(),
        device: if backend == "cpu" { &[] } else { &engine.device },
        model,
        ctx: engine.ctx,
        chunk: 1,
        kv: &engine.kv,
        mtp: $mtp,
        tg,
        reps,
    };
    write_bench_json(json_out, &meta, &results, expert.as_ref())
}
    };
}
bench_tokenwise!(bench_hy4, rusting_strata::hy4::forward::Hy4Model);
bench_tokenwise!(bench_cascade, rusting_strata::cascade::Cascade);
bench_tokenwise!(bench_kolibri, rusting_strata::kolibri::forward::KolibriModel);
bench_tokenwise!(bench_nemochonk, rusting_strata::nemochonk::forward::NemoModel);
bench_tokenwise!(bench_gigachat4, rusting_strata::gigachat4::forward::GigaChat4Model, |m: &mut rusting_strata::gigachat4::forward::GigaChat4Model, logits: Vec<f32>, eos: &[u32], tg: usize| {
    let mut k = 0;
    m.drafts = (0, 0);
    rusting_strata::gigachat4::chat::greedy_run(m, &mut None, logits, eos, tg, |_| { k += 1; true });
    if m.drafts.0 > 0 { say!("MTP drafts accepted {}/{}", m.drafts.1, m.drafts.0); }
    k
}, rusting_strata::gigachat4::MTP.load(std::sync::atomic::Ordering::Relaxed) as usize);
bench_tokenwise!(bench_raon, rusting_strata::raon::forward::RaonModel);
bench_tokenwise!(bench_muse, rusting_strata::muse_glimmer::forward::MuseModel);

/// `strata bench` for Gemma 4, with the `gpu_defaults` of its generate and chat paths.
fn bench_gemma4(g: &Gguf, model: &Path, pp: &[usize], tg: usize, reps: usize, json_out: Option<PathBuf>, engine: &mut Engine) -> anyhow::Result<()> {
    // Use the engine's own defaults so the bench measures the same configuration as chat and generate.
    rusting_strata::gemma4::gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = rusting_strata::gemma4::forward::Gemma4Model::new(g)?;
    let eos = tok.eos_ids();
    let mut results = Vec::with_capacity(pp.len());
    // One untimed prefill first, as llama-bench does: the first run reads the experts off disk (page cache cold),
    // which is load time, not prefill speed.
    if let Some(&n) = pp.first() { m.reset(); m.prefill(&prose(&tok, n)?); }
    for &n in pp {
        let ids = prose(&tok, n)?;
        let (mut p, mut d) = (Vec::new(), Vec::new());
        for _ in 0..reps {
            m.reset();
            let t = Instant::now();
            let logits = m.prefill(&ids);
            p.push(n as f64 / t.elapsed().as_secs_f64());
            let t = Instant::now();
            let k = decode_greedy_big(&mut |t| Ok(m.step(t)), logits, &eos, tg)?;
            d.push(k as f64 / t.elapsed().as_secs_f64());
        }
        let (prefill, decode_stat) = (Stat::of(&p), Stat::of(&d));
        println!("pp {n:6}: prefill {} tok/s | tg {tg}: decode {} tok/s", prefill.text(), decode_stat.text());
        results.push(BenchResult { pp: n, prefill, decode: decode_stat, bytes_per_token: 0, decode_median: 0.0 });
    }
    let expert = big_expert_stats(m.cfg.n_layer, m.cfg.n_expert);
    let backend = rusting_strata::deepseek::mat::dev_info().map_or("cpu", |i| i.0);
    let meta = BenchMeta {
        backend,
        backend_arg: engine.backend.as_deref(),
        device: if backend == "cpu" { &[] } else { &engine.device },
        model,
        ctx: engine.ctx,
        // The chunk bench_sample applied through STRATA_G4_CHUNK, not the old token-at-a-time placeholder.
        chunk: gemma_bench_chunk(std::env::var("STRATA_G4_CHUNK").ok().as_deref()),
        kv: &engine.kv,
        mtp: 0,
        tg,
        reps,
    };
    write_bench_json(json_out, &meta, &results, expert.as_ref())
}

/// The Gemma 4 prefill chunk used by this process; 256 is the engine's default.
fn gemma_bench_chunk(v: Option<&str>) -> usize {
    v.and_then(|s| s.parse().ok()).unwrap_or(256)
}

/// `strata bench` for Inkling 2 (uses GPU argmax decode, plus `--draft-model` DSpark / `--spec-type` context lookup).
fn bench_inkling2(g: &Gguf, model: &Path, pp: &[usize], tg: usize, reps: usize, json_out: Option<PathBuf>, engine: &mut Engine) -> anyhow::Result<()> {
    // The same defaults `chat`, `generate` and `serve` set: without them the plain weights spread over both cards,
    // `Device::new` refuses the second one and the whole benchmark runs the host path (about a fifth of the speed).
    rusting_strata::inkling2::chat::gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let max_ctx = engine.ctx.max(pp.iter().copied().max().unwrap_or(0) + tg + 64);
    let opts = rusting_strata::inkling2::chat::Inkling2Opts {
        max_ctx,
        draft_model: engine.draft_model.clone(),
        ngram_cfg: engine.ngram_config()?,
        ..Default::default()
    };
    let mut m = opts.build_model(g, &tok)?;
    let eos = tok.eos_ids();
    let mut results = Vec::with_capacity(pp.len());
    // One untimed prefill first, as llama-bench does: the first run reads the experts off disk (page cache cold),
    // which is load time, not prefill speed.
    if let Some(&n) = pp.first() { m.reset(); m.prefill(&prose(&tok, n)?); }
    for &n in pp {
        let ids = prose(&tok, n)?;
        let (mut p, mut d) = (Vec::new(), Vec::new());
        for _ in 0..reps {
            m.reset();
            let t = Instant::now();
            let logits = m.prefill(&ids);
            p.push(n as f64 / t.elapsed().as_secs_f64());
            let t = Instant::now();
            let mut next = ops::argmax(&logits) as u32;
            let mut pending = std::collections::VecDeque::<u32>::new();
            let mut k = 0;
            for i in 0..tg {
                if eos.contains(&next) { break; }
                k += 1;
                if i + 1 < tg {
                    if let Some(t) = pending.pop_front() {
                        next = t;
                    } else if m.has_spec() {
                        let rem = tg - (i + 1);
                        pending.extend(m.spec_step_argmax(next, rem, &eos));
                        next = pending.pop_front().unwrap();
                    } else {
                        next = m.step_argmax(next);
                    }
                }
            }
            d.push(k as f64 / t.elapsed().as_secs_f64());
        }
        let (prefill, decode_stat) = (Stat::of(&p), Stat::of(&d));
        println!("pp {n:6}: prefill {} tok/s | tg {tg}: decode {} tok/s", prefill.text(), decode_stat.text());
        results.push(BenchResult { pp: n, prefill, decode: decode_stat, bytes_per_token: 0, decode_median: 0.0 });
    }
    if m.drafts.0 > 0 {
        say!("speculative drafts accepted {}/{} ({:.1}%)", m.drafts.1, m.drafts.0, 100.0 * m.drafts.1 as f64 / m.drafts.0 as f64);
    }
    // A layer whose experts are one slab on a card makes no expert-cache lookups, so its tensors count as resident here;
    // the hit rate is that of the cache alone (with every layer in slabs there is no lookup, and it says 100%).
    let expert = big_expert_stats(m.cfg.n_layer, m.cfg.n_expert).map(|mut e| {
        e.resident = (e.resident + 3 * m.slab_layers() * m.cfg.n_expert).min(e.total);
        e
    });
    let backend = rusting_strata::deepseek::mat::dev_info().map_or("cpu", |i| i.0);
    let meta = BenchMeta {
        backend,
        backend_arg: engine.backend.as_deref(),
        device: if backend == "cpu" { &[] } else { &engine.device },
        model,
        ctx: engine.ctx,
        chunk: 1,
        kv: &engine.kv,
        mtp: 0,
        tg,
        reps,
    };
    write_bench_json(json_out, &meta, &results, expert.as_ref())
}

/// `strata bench` for GLM-5.3-Flash (chunked reference forward, GPU matvecs when enabled).
fn bench_glm(g: &Gguf, model: &Path, pp: &[usize], tg: usize, reps: usize, json_out: Option<PathBuf>, engine: &mut Engine) -> anyhow::Result<()> {
    rusting_strata::glm::gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = rusting_strata::glm::forward::GlmModel::new(g)?;
    let eos = tok.eos_ids();
    let chunk = std::env::var("STRATA_GLM_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(512);
    let mut results = Vec::with_capacity(pp.len());
    // One untimed prefill first, as llama-bench does: the first run reads the experts off disk (page cache cold),
    // which is load time, not prefill speed.
    if let Some(&n) = pp.first() { m.reset(); m.prefill(&prose(&tok, n)?); }
    for &n in pp {
        let ids = prose(&tok, n)?;
        let (mut p, mut d) = (Vec::new(), Vec::new());
        for _ in 0..reps {
            m.reset();
            let t = Instant::now();
            let logits = m.prefill(&ids);
            p.push(n as f64 / t.elapsed().as_secs_f64());
            let t = Instant::now();
            let k = decode_greedy_big(&mut |t| Ok(m.step(t)), logits, &eos, tg)?;
            d.push(k as f64 / t.elapsed().as_secs_f64());
        }
        let (prefill, decode_stat) = (Stat::of(&p), Stat::of(&d));
        println!("pp {n:6}: prefill {} tok/s | tg {tg}: decode {} tok/s", prefill.text(), decode_stat.text());
        results.push(BenchResult { pp: n, prefill, decode: decode_stat, bytes_per_token: 0, decode_median: 0.0 });
    }
    let expert = big_expert_stats(m.cfg.n_layer.saturating_sub(m.cfg.n_dense), m.cfg.n_expert);
    let backend = rusting_strata::deepseek::mat::dev_info().map_or("cpu", |i| i.0);
    let meta = BenchMeta {
        backend,
        backend_arg: engine.backend.as_deref(),
        device: if backend == "cpu" { &[] } else { &engine.device },
        model,
        ctx: engine.ctx,
        chunk,
        kv: &engine.kv,
        mtp: 0,
        tg,
        reps,
    };
    write_bench_json(json_out, &meta, &results, expert.as_ref())
}

/// Settings shared by the v2 calibration workflow and its `spec` subcommand.
#[derive(Clone, Debug)]
struct CalibSettings {
    model: PathBuf,
    backend: Option<String>,
    device: Vec<usize>,
    vram_margin: Vec<String>,
    kv: String,
    /// More flags for every measurement ([`CalibSetup::args`]).
    extra: Vec<String>,
    /// (flag, path): an MTP head or a draft model used for every measurement.
    aux: Option<(&'static str, PathBuf)>,
    ctx: usize,
    samples: usize,
    reps: usize,
    warmup: usize,
    pp: Vec<usize>,
    tg: usize,
    chunk_values: Vec<usize>,
    /// The default chunk failed its baseline (a small card cannot hold its prefill buffer, and a `--chunk` given on
    /// the command line is not halved the way the default is): the smaller chunks cannot tie it and are searched.
    small_chunks: bool,
    tasks: Vec<String>,
    seed: u64,
    dry_run: bool,
    timeout: u64,
    minutes: u64,
    out: Option<PathBuf>,
    /// Only used by the `spec` subcommand.
    spec_types: Vec<String>,
    draft_max: Vec<usize>,
    ngram_n: Vec<usize>,
    mtp_values: Vec<usize>,
    /// CPU-thread counts the pass after the main search measures (empty: no pass). See [`thread_candidates`].
    threads_values: Vec<usize>,
}

impl CalibSettings {
    fn new(model: PathBuf) -> Self {
        Self {
            model, backend: None, device: vec![0], vram_margin: vec![], kv: "f16".into(), extra: vec![],
            aux: None, ctx: 4096, samples: 24, reps: 2, warmup: 0, pp: vec![128, 512, 2048], tg: 64,
            chunk_values: vec![256, 512, 1024, 2048, 4096], small_chunks: false, tasks: vec!["prose".into()],
            seed: 1, dry_run: false, timeout: 0, minutes: 30, out: None,
            spec_types: vec![], draft_max: vec![], ngram_n: vec![], mtp_values: vec![], threads_values: vec![],
        }
    }
}

fn calib_work_dir() -> anyhow::Result<PathBuf> {
    let d = rusting_strata::expert_cache::cache_dir().join("calibrate");
    std::fs::create_dir_all(&d)?;
    Ok(d)
}

static CALIB_SEQ: AtomicUsize = AtomicUsize::new(0);

/// Built-in calibrate texts: real files long enough that 2048 prompt tokens do not repeat. A short paragraph
/// repeated to length made n-gram and MTP drafts hit almost every time, so speculative decode looked faster than in
/// real chats. `coding` is real code: it repeats punctuation and identifiers, which changes both n-gram acceptance
/// and the prefill cost.
const CALIB_PROSE: &str = include_str!("../docs/USAGE.md");
const CALIB_CODE: &str = include_str!("calibrate.rs");

/// Resolve a task label to a prompt file.
fn calib_prompt(task: &str, dir: &Path) -> anyhow::Result<Option<PathBuf>> {
    match task {
        "prose" | "coding" => {
            let p = dir.join(format!("task-{task}.txt"));
            std::fs::write(&p, if task == "prose" { CALIB_PROSE } else { CALIB_CODE })?;
            Ok(Some(p))
        }
        t if t.starts_with("user:") => {
            let p = PathBuf::from(&t[5..]);
            anyhow::ensure!(p.is_file(), "task prompt file {} does not exist", p.display());
            Ok(Some(p))
        }
        other => anyhow::bail!("unknown task {other:?} (expected prose, coding or user:PATH)"),
    }
}

struct BenchSample {
    measurements: Vec<Measurement>,
    backend: String,
}

struct CappedOutput {
    status: std::process::ExitStatus,
    stdout: String,
    stderr: String,
}

/// Run a child with a time limit. Output goes to files rather than pipes: polling a piped child without draining
/// it can deadlock once the pipe fills, and a bench failure prints a stack trace and a usage block.
fn run_capped(mut c: Command, secs: u64, dir: &Path, id: usize) -> anyhow::Result<CappedOutput> {
    let out = dir.join(format!("calib-{id}-out.txt"));
    let err = dir.join(format!("calib-{id}-err.txt"));
    c.stdout(Stdio::from(std::fs::File::create(&out)?)).stderr(Stdio::from(std::fs::File::create(&err)?));
    let mut child = c.spawn()?;
    if secs > 0 {
        let deadline = Instant::now() + Duration::from_secs(secs);
        loop {
            if child.try_wait()?.is_some() { break; }
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait(); // reap the child before returning the error
                let _ = std::fs::remove_file(&out);
                let _ = std::fs::remove_file(&err);
                anyhow::bail!("sample timed out after {secs}s");
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
    let status = child.wait()?;
    let stdout = std::fs::read_to_string(&out).unwrap_or_default();
    let stderr = std::fs::read_to_string(&err).unwrap_or_default();
    let _ = std::fs::remove_file(&out);
    let _ = std::fs::remove_file(&err);
    Ok(CappedOutput { status, stdout, stderr })
}

/// Draft counts are in the main engine's bench JSON; the arch-specific benchners print them. Accept both.
fn parse_drafts(v: &serde_json::Value, stdout: &str) -> (usize, usize) {
    let made = v["drafts"]["made"].as_u64();
    let accepted = v["drafts"]["accepted"].as_u64();
    if let (Some(a), Some(b)) = (made, accepted) { return (a as usize, b as usize); }
    if let Some(pos) = stdout.find("drafts accepted ") {
        let rest = &stdout[pos + "drafts accepted ".len()..];
        if let Some(tok) = rest.split_whitespace().next() {
            let mut it = tok.split('/');
            if let (Some(a), Some(b)) = (it.next(), it.next()) {
                if let (Ok(accepted), Ok(made)) = (a.parse::<usize>(), b.parse::<usize>()) {
                    return (made, accepted);
                }
            }
        }
    }
    (0, 0)
}

/// Build the `bench` child-process argument vector for one calibration measurement sample.
fn bench_sample_args(s: &CalibSettings, knobs: &Knobs, pps: &[usize], reps: usize, json: &Path, prompt: Option<&Path>) -> Vec<std::ffi::OsString> {
    let chunk = knobs.i("chunk").unwrap_or(4096);
    let short = knobs.i("short").unwrap_or(32);
    // In a spec sweep the mtp knob holds an index into --mtp; in the main search it is the value itself.
    let mtp = if s.mtp_values.is_empty() { knobs.i("mtp").unwrap_or(0) }
              else { s.mtp_values[knobs.i("mtp").unwrap_or(0).min(s.mtp_values.len() - 1)] };
    let mut args: Vec<std::ffi::OsString> = vec![
        "bench".into(),
        "--model".into(), s.model.as_os_str().to_os_string(),
        "--gpu".into(),
        "--pp".into(), pps.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(",").into(),
        "--tg".into(), s.tg.to_string().into(),
        "--reps".into(), reps.to_string().into(),
        "--ctx".into(), s.ctx.to_string().into(),
        "--kv".into(), s.kv.clone().into(),
        "--chunk".into(), chunk.to_string().into(),
        "--mtp".into(), mtp.to_string().into(),
        "--short".into(), short.to_string().into(),
        "--device".into(), s.device.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",").into(),
        "--json-out".into(), json.as_os_str().to_os_string(),
    ];
    args.extend(s.extra.iter().map(std::ffi::OsString::from));
    if let Some(b) = &s.backend { args.extend(["--backend".into(), b.clone().into()]); }
    if let Some(t) = knobs.i("threads").filter(|&t| t > 0) { args.extend(["--threads".into(), t.to_string().into()]); }
    if let Some((flag, p)) = &s.aux { args.extend([(*flag).into(), p.as_os_str().to_os_string()]); }
    if let Some(p) = prompt { args.extend(["--prompt-file".into(), p.as_os_str().to_os_string()]); }
    if !s.vram_margin.is_empty() { args.extend(["--vram-margin".into(), s.vram_margin.join(",").into()]); }
    if !s.spec_types.is_empty() {
        let ti = knobs.i("spec_type").unwrap_or(0).min(s.spec_types.len() - 1);
        let di = knobs.i("draft_max").unwrap_or(0).min(s.draft_max.len() - 1);
        let ni = knobs.i("ngram_n").unwrap_or(0).min(s.ngram_n.len() - 1);
        args.extend([
            "--spec-type".into(), s.spec_types[ti].clone().into(),
            "--spec-draft-n-max".into(), s.draft_max[di].to_string().into(),
            "--spec-ngram-size-n".into(), s.ngram_n[ni].to_string().into(),
        ]);
    }
    args
}

/// Why a bench child failed, first line first: the sample line prints only that line, and the child's first line is
/// the device banner. Its own `error:` message when it printed one; otherwise how it ended (a kill by the system
/// prints nothing) and the last thing it said.
fn bench_failure(output: &str, status: &str) -> String {
    if let Some(i) = output.rfind("error: ") { return output[i + 7..].trim().to_string(); }
    format!("{status}, last output: {}", output.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("none"))
}

/// One measurement sample: run `bench` as a child process with the candidate knobs applied, then read its JSON.
/// Using the public bench command as the measurement channel is what makes calibration work with every architecture:
/// there is one code path that times a prompt and a decode, and calibration never duplicates it.
fn bench_sample(s: &CalibSettings, knobs: &Knobs, task: &str, pps: &[usize]) -> anyhow::Result<BenchSample> {
    let dir = calib_work_dir()?;
    let id = CALIB_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let json = dir.join(format!("bench-{}-{id}.json", std::process::id()));
    let prompt = calib_prompt(task, &dir)?;
    let exe = std::env::current_exe().context("finding this executable")?;
    let chunk = knobs.i("chunk").unwrap_or(4096);

    let build = |reps: usize| {
        let mut c = Command::new(&exe);
        c.env("STRATA_CALIB_CHILD", "1");
        c.args(bench_sample_args(s, knobs, pps, reps, &json, prompt.as_deref()));
        // The architectures outside the main engine read their chunk from the environment at prefill time.
        c.env("STRATA_DS_CHUNK", chunk.to_string());
        c.env("STRATA_GLM_CHUNK", chunk.to_string());
        c.env("STRATA_G4_CHUNK", chunk.to_string());
        c.env("STRATA_NEMO_CHUNK", chunk.to_string());
        match knobs.i("avx_vnni") {
            Some(0) => { c.env("STRATA_NO_AVXVNNI", "1"); }
            Some(_) => { c.env_remove("STRATA_NO_AVXVNNI"); }
            None => {}
        }
        c
    };
    let run = |reps, seq| -> anyhow::Result<CappedOutput> {
        let out = run_capped(build(reps), s.timeout, &dir, seq)?;
        if out.status.code() == Some(BENCH_GPU_LOST) {
            let _ = std::fs::remove_file(&json);
            let why = bench_failure(&format!("{}{}", out.stdout, out.stderr), &out.status.to_string());
            return Err(anyhow::Error::new(serve::GpuLost).context(format!("calibration stopped after device loss: {why}")));
        }
        Ok(out)
    };
    if s.warmup > 0 { run(1, id)?; }
    let out = run(s.reps, id + 1)?;
    if !out.status.success() {
        let _ = std::fs::remove_file(&json);
        anyhow::bail!("bench failed: {}", bench_failure(&format!("{}{}", out.stdout, out.stderr), &out.status.to_string()));
    }
    let text = std::fs::read_to_string(&json).with_context(|| format!("reading {}", json.display()))?;
    let v: serde_json::Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(e) => { let _ = std::fs::remove_file(&json); return Err(e.into()); }
    };
    if v["schema"] != "strata.bench.v1" {
        let _ = std::fs::remove_file(&json);
        anyhow::bail!("bench wrote an unexpected schema");
    }
    let rows = v["results"].as_array().context("bench JSON has no results")?;
    let (made, accepted) = parse_drafts(&v, &out.stdout);
    let mut ms = Vec::with_capacity(pps.len());
    for &pp in pps {
        let r = rows.iter().find(|r| r["pp"].as_u64() == Some(pp as u64))
            .with_context(|| format!("bench JSON has no pp {pp}"))?;
        let rate = |key: &str| -> anyhow::Result<f64> {
            r[key]["mean"].as_f64().with_context(|| format!("bench JSON pp {pp} has no {key}.mean"))
        };
        ms.push(Measurement {
            prefill_tok_s: rate("prefill_tok_s")?,
            decode_tok_s: rate("decode_tok_s")?,
            drafts_offered: made,
            drafts_accepted: accepted,
        });
    }
    let _ = std::fs::remove_file(&json);
    Ok(BenchSample { measurements: ms, backend: v["backend"].as_str().unwrap_or("cuda").to_string() })
}

/// Group workloads by task, keeping their order, so one sample can benchmark several prompt depths of a corpus in a
/// single child process while different corpora use different `--prompt-file`s.
fn workload_groups(ws: &[Workload]) -> Vec<(String, Vec<(usize, Workload)>)> {
    let mut out: Vec<(String, Vec<(usize, Workload)>)> = Vec::new();
    for (i, w) in ws.iter().enumerate() {
        if let Some(g) = out.iter_mut().find(|g| g.0 == w.task) { g.1.push((i, w.clone())); }
        else { out.push((w.task.clone(), vec![(i, w.clone())])); }
    }
    out
}

fn measure_fn<'a>(s: &'a CalibSettings, backend: &'a RefCell<String>) -> impl FnMut(&Knobs, &[Workload]) -> anyhow::Result<Vec<Measurement>> + 'a {
    move |knobs, ws| {
        let mut out: Vec<(usize, Measurement)> = Vec::with_capacity(ws.len());
        for (task, group) in workload_groups(ws) {
            let pps: Vec<usize> = group.iter().map(|(_, w)| w.pp).collect();
            let sample = bench_sample(s, knobs, &task, &pps)?;
            if backend.borrow().is_empty() {
                if sample.backend == "vulkan" && s.backend.as_deref().is_none_or(|b| b == "auto") {
                    say!("warning: calibrating Vulkan. For CUDA, run from the serve environment with --backend cuda.");
                }
                *backend.borrow_mut() = sample.backend.clone();
            } else {
                anyhow::ensure!(*backend.borrow() == sample.backend, "calibration backend changed from {} to {}", backend.borrow(), sample.backend);
            }
            for ((i, _), m) in group.into_iter().zip(sample.measurements) { out.push((i, m)); }
        }
        // Restore the caller's workload order: the JSON report indexes both arrays by the same position.
        out.sort_by_key(|(i, _)| *i);
        Ok(out.into_iter().map(|(_, m)| m).collect())
    }
}

/// A failed baseline (typically OOM at the default chunk) must not abort the run: the search can still find a
/// working point. Returning no baseline makes `search` use its neutral fallback for scoring.
fn baseline_samples(r: anyhow::Result<Vec<Measurement>>) -> anyhow::Result<(Vec<Measurement>, Option<String>)> {
    match r {
        Ok(v) => Ok((v, None)),
        Err(e) if serve::gpu_dead(&e) => Err(e),
        Err(e) => Ok((vec![], Some(format!("{e:#}").lines().next().unwrap_or("").to_string()))),
    }
}

/// Whether the model has a draft head: an MTP head in the file, a DFlash/EAGLE3 head, or an auxiliary draft.
fn model_has_mtp(g: &Gguf, aux: bool) -> bool {
    if aux { return true; }
    let arch = g.get("general.architecture").ok().and_then(|v| v.as_str()).unwrap_or("");
    let nextn = g.get(&format!("{arch}.nextn_predict_layers")).ok().and_then(|v| v.as_u64()).unwrap_or(0);
    nextn > 0 || g.meta.keys().any(|k| k.starts_with("dflash.") || k.starts_with("eagle3."))
}

/// An MTP head GGUF (`Gguf::is_mtp_head`) next to `model` that fits its architecture and width: `mtp-<model file
/// name>` first, else the only head in the folder. Several heads and none named for the model: none is taken.
fn find_mtp_head(model: &Path, g: &Gguf) -> Option<PathBuf> {
    let arch = g.get("general.architecture").ok()?.as_str()?;
    let key = |h: &Gguf, k: &str| h.get(&format!("{arch}.{k}")).ok().and_then(|v| v.as_u64());
    let fits = |h: &Gguf| h.is_mtp_head() && h.get("general.architecture").ok().and_then(|v| v.as_str()).is_none_or(|a| a == arch)
        && match (key(h, "embedding_length"), key(g, "embedding_length")) { (Some(a), Some(b)) => a == b, _ => true };
    let dir = model.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let mut found: Vec<PathBuf> = std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path())
        .filter(|p| p.file_name() != model.file_name() && p.extension().is_some_and(|x| x.eq_ignore_ascii_case("gguf")))
        .filter(|p| Gguf::head(p).is_ok_and(|h| fits(&h)))
        .collect();
    found.sort();
    pick_mtp_head(model, found)
}

/// `find_mtp_head`'s choice among the heads `found` next to `model`.
fn pick_mtp_head(model: &Path, mut found: Vec<PathBuf>) -> Option<PathBuf> {
    let want = format!("mtp-{}", model.file_name()?.to_str()?).to_lowercase();
    match found.iter().position(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.to_lowercase() == want)) {
        Some(i) => Some(found.swap_remove(i)),
        None if found.len() == 1 => found.pop(),
        None => None,
    }
}

/// The prefill chunk an own-forward model runs with: its own `STRATA_*_CHUNK` variable (a calibration sets it), else
/// the default its forward falls back to. `Engine::own_reserve` sizes the room that chunk's prompt scratch needs.
fn own_chunk(arch: &str) -> usize {
    own_chunk_with(arch, |k| std::env::var(k).ok().and_then(|v| v.parse().ok()))
}

fn own_chunk_with(arch: &str, var: impl Fn(&str) -> Option<usize>) -> usize {
    if arch == rusting_strata::cascade::ARCH { return 1; }
    let key = if arch == "glm5-next" { "STRATA_GLM_CHUNK" }
        else if arch == rusting_strata::nemochonk::ARCH { "STRATA_NEMO_CHUNK" }
        else if arch == "gemma4" { "STRATA_G4_CHUNK" }
        else { "STRATA_DS_CHUNK" };
    if let Some(n) = var(key) { return n; }
    // The default each own forward reads when the variable is unset (`forward.rs` of the architecture). Inkling 2's
    // GPU chunk is `device::pf_tokens()` (2048 on one device, 512 on two); its reserve is 0 here either way.
    if arch == "gemma4" || arch == rusting_strata::raon::ARCH || arch == rusting_strata::nemochonk::ARCH || arch == rusting_strata::muse_glimmer::ARCH { 256 }
    else if arch == "glm5-next" || arch == "deepseek41" { 512 }
    else if rusting_strata::inkling2::is_arch(arch) { 2048 }
    else { 1024 }  // Hy4, Kolibri, GigaChat 4
}

/// The chunk a user gets without a calibration file. `None`: the engine prefills one token at a time and reads no
/// chunk at all, so there is no chunk to search and none to write.
fn arch_default_chunk(arch: &str) -> Option<usize> {
    if arch == "gemma4" || arch == rusting_strata::nemochonk::ARCH || arch == rusting_strata::muse_glimmer::ARCH { Some(256) }
    else if arch == "glm5-next" { Some(512) }
    else if arch == rusting_strata::hy4::ARCH || arch == rusting_strata::kolibri::ARCH || arch == rusting_strata::gigachat4::ARCH { Some(1024) }
    else if rusting_strata::inkling2::is_arch(arch) { Some(256) }  // its GPU prefill clamps to 256
    else if arch == "deepseek41" || arch == rusting_strata::cascade::ARCH { None }
    else { Some(4096) }
}

/// The chunk values to search for `arch`, and one line per value dropped or added with the reason; `None` when the
/// engine reads no chunk.
fn chunk_candidates(arch: &str, s: &CalibSettings) -> Option<(Vec<f64>, Vec<String>)> {
    let d = arch_default_chunk(arch)?;
    let p = s.pp.iter().max().copied().unwrap_or(0);
    let mut dropped: Vec<(String, Vec<usize>)> = Vec::new();
    let mut added: Vec<String> = Vec::new();
    let mut drop = |c: usize, reason: String| match dropped.iter_mut().find(|(r, _)| *r == reason) {
        Some((_, values)) => if !values.contains(&c) { values.push(c) },
        None => dropped.push((reason, vec![c])),
    };
    let mut chunks: Vec<usize> = Vec::new();
    for &c in &s.chunk_values {
        if chunks.contains(&c) {
            // A repeated value would measure the same point twice.
            continue;
        }
        if c > s.ctx {
            // A chunk larger than the context cannot be used: drop it instead of spending samples on guaranteed failures.
            drop(c, format!("larger than --ctx {}", s.ctx));
        } else if rusting_strata::inkling2::is_arch(arch) && c > 256 {
            // Inkling 2 clamps its GPU chunk to 256: larger values measure the same point under another label.
            drop(c, "Inkling 2 clamps its GPU chunk to 256".to_string());
        } else {
            chunks.push(c);
        }
    }
    // The engine's own default must be in the space; otherwise the baseline would be a point nobody searches.
    if d <= s.ctx && !chunks.contains(&d) {
        chunks.push(d);
        added.push(format!("chunk {d} added: the engine default is the baseline"));
    }
    if d <= s.ctx {
        // A chunk splits only the prompts longer than it: below the default it is searched only when a workload is at
        // least the default long, above it only when one is longer. Otherwise it ties the default on every workload
        // and wins on decode noise, then slows the long prompts nobody measured (#143: 1024 won on pp512 alone).
        chunks.retain(|&c| {
            if c == d || c < d && s.small_chunks || p >= d && (c < d || p > d) { return true; }
            if c < d {
                drop(c, format!("no --pp is {d} or longer, so each ties the default {d} on every prompt"));
            } else {
                drop(c, format!("no --pp is longer than {d}, so each ties the default {d} on every prompt"));
            }
            false
        });
    }
    if chunks.is_empty() {
        let v = s.ctx.min(d);
        chunks.push(v);
        added.push(format!("chunk {v} added: no given value is left to search"));
    }
    chunks.sort_unstable();
    let mut notes: Vec<String> = dropped.into_iter()
        .map(|(reason, values)| format!("chunk {} dropped: {reason}", values.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",")))
        .collect();
    notes.extend(added);
    Some((chunks.into_iter().map(|c| c as f64).collect(), notes))
}

/// The CPU-thread counts worth measuring for the expert pool on a machine with `cores` physical cores, ascending; the
/// largest is the engine's own default. The pool spins while it waits for a layer's request, so each core it takes is
/// one the CUDA driver and the serving thread cannot use: on a 6-core machine with experts on the CPU, 3 to 5 threads
/// beat all 6 on decode. Fewer than 3 cores leave nothing to compare.
fn thread_candidates(cores: Option<usize>) -> Vec<usize> {
    let Some(p) = cores.filter(|&p| p >= 3) else { return vec![] };
    let mut v = vec![p, p - 1, p - 2, (p * 3).div_ceil(4), p.div_ceil(2)];
    v.retain(|&n| (2..=p).contains(&n));
    v.sort_unstable();
    v.dedup();
    v
}

/// The thread counts `calibrate` searches: none when the user pinned `--threads` (however it was spelled), else
/// [`thread_candidates`]. A pinned value goes to every measurement through `CalibSetup::args`; there is nothing to search.
fn threads_to_search(pinned: Option<usize>, cores: Option<usize>) -> Vec<usize> {
    if pinned.is_some() { vec![] } else { thread_candidates(cores) }
}

/// The `threads` of a calibration file: this run's winner, or none. A value an earlier run wrote must not outlive a
/// run that did not search it (pinned `--threads`, fewer than 3 cores, another engine): later runs would read it as
/// measured.
fn set_calibrated_threads(v: &mut serde_json::Value, knobs: &Knobs) {
    match knobs.i("threads") {
        Some(t) => v["threads"] = json!(t),
        None => { if let Some(o) = v.as_object_mut() { o.remove("threads"); } }
    }
}

/// The thread count the pass after the search picks: the best candidate other than `all` (every physical core, the
/// engine's own default), when its score beats that of `all` by [`calibrate::MIN_GAIN`]. Else none: all cores stay.
fn pick_threads(scores: &[(usize, f64)], all: usize) -> Option<usize> {
    let base = scores.iter().find(|(t, _)| *t == all).map(|(_, v)| *v).filter(|v| *v > 0.0)?;
    let (t, v) = scores.iter().filter(|(t, _)| *t != all).copied().max_by(|a, b| a.1.total_cmp(&b.1))?;
    (v > base * calibrate::MIN_GAIN).then_some(t)
}

/// The pass after the search: the winner's chunk, MTP count and short threshold held, each thread candidate is
/// measured once on the same workloads (all cores too, in the same conditions as the others). Not part of the search:
/// there the winner is taken as a whole combination, so a thread count riding on a chunk or MTP win would be noise,
/// and the extra knob would take samples from the three that matter. `candidates` ascend, the last is all cores.
fn thread_pass<F>(candidates: &[usize], winner: &Knobs, workloads: &[Workload], baseline: &[Measurement], measure: &mut F) -> anyhow::Result<Option<usize>>
where F: FnMut(&Knobs, &[Workload]) -> anyhow::Result<Vec<Measurement>> {
    let Some(&all) = candidates.last().filter(|_| candidates.len() > 1) else { return Ok(None) };
    let fallback = baseline.iter().find(|m| m.valid()).cloned().unwrap_or(Measurement { prefill_tok_s: 1.0, decode_tok_s: 1.0, ..Default::default() });
    let mut bases = baseline.to_vec();
    while bases.len() < workloads.len() { bases.push(fallback.clone()); }
    say!("threads: measuring {} with the winner's chunk, mtp and short", candidates.iter().rev().map(|t| t.to_string()).collect::<Vec<_>>().join(", "));
    let mut scores = Vec::new();
    for &t in candidates.iter().rev() {  // all cores first
        let mut k = winner.clone();
        k.set("threads", t as f64);
        let ms = match measure(&k, workloads) {
            Ok(ms) if ms.iter().any(|m| m.valid()) => ms,
            Err(e) if serve::gpu_dead(&e) => return Err(e),
            _ => { say!("threads {t}: no valid measurement"); continue }
        };
        let score = calibrate::aggregate_score(&ms, &bases, &Objective::balanced());
        say!("threads {t}: score {score:.3}");
        scores.push((t, score));
    }
    let picked = pick_threads(&scores, all);
    match picked {
        Some(t) => say!("threads: {t} beats all {all} cores by more than {:.0}%, writing it", (calibrate::MIN_GAIN - 1.0) * 100.0),
        None => say!("threads: no count beats all {all} cores by {:.0}%, leaving it unset", (calibrate::MIN_GAIN - 1.0) * 100.0),
    }
    Ok(picked)
}

/// After the search, measure AVX-VNNI on and off with the winner's other knobs held.
///
/// Skipped when the CPU cannot run the kernels, or when the user already set `STRATA_NO_AVXVNNI`.
/// Returns `Some(1)` for VNNI and `Some(0)` for AVX2. `None` means the pass did not run.
fn avx_vnni_pass<F>(winner: &Knobs, workloads: &[Workload], baseline: &[Measurement], measure: &mut F) -> anyhow::Result<Option<usize>>
where F: FnMut(&Knobs, &[Workload]) -> anyhow::Result<Vec<Measurement>> {
    if !rusting_strata::cpu_moe::avx_vnni_supported() {
        say!("avx_vnni: CPU has no AVX-VNNI K-quant path, skipping");
        return Ok(None);
    }
    if std::env::var_os("STRATA_NO_AVXVNNI").is_some() {
        say!("avx_vnni: STRATA_NO_AVXVNNI is set, leaving the override in place");
        return Ok(None);
    }
    let fallback = baseline.iter().find(|m| m.valid()).cloned().unwrap_or(Measurement { prefill_tok_s: 1.0, decode_tok_s: 1.0, ..Default::default() });
    let mut bases = baseline.to_vec();
    while bases.len() < workloads.len() { bases.push(fallback.clone()); }
    say!("avx_vnni: measuring on, off with the winner's chunk, mtp, short and threads");
    let mut scores = [0.0; 2];
    for on in [1usize, 0] {
        let mut k = winner.clone();
        k.set("avx_vnni", on as f64);
        let ms = match measure(&k, workloads) {
            Ok(ms) if ms.iter().any(|m| m.valid()) => ms,
            Err(e) if serve::gpu_dead(&e) => return Err(e),
            _ => { say!("avx_vnni {on}: no valid measurement"); continue }
        };
        let score = calibrate::aggregate_score(&ms, &bases, &Objective::balanced());
        say!("avx_vnni {on}: score {score:.3}");
        scores[on] = score;
    }
    let picked = pick_avx_vnni(scores[1], scores[0]);
    match picked {
        1 => say!("avx_vnni: keeping VNNI (AVX2 did not beat it by {:.0}%)", (calibrate::MIN_GAIN - 1.0) * 100.0),
        _ => say!("avx_vnni: AVX2 beats VNNI by more than {:.0}%, writing 0", (calibrate::MIN_GAIN - 1.0) * 100.0),
    }
    Ok(Some(picked))
}

/// The search space. Context and KV format are deliberately absent: they are memory choices the user makes, not
/// speed knobs to be silently changed by a calibration. An own-arch model only has its chunk (read from the
/// environment at prefill time); main-engine models also have MTP drafts and the short-prompt threshold.
fn build_space(arch: &str, s: &CalibSettings, has_mtp: bool) -> Vec<KnobSpec> {
    let own = rusting_strata::config::OWN_ARCHS.contains(&arch);
    let mut space = Vec::new();
    if let Some((chunks, _)) = chunk_candidates(arch, s) { space.push(KnobSpec::new("chunk", chunks, false)); }
    if !own {
        let mtp: Vec<f64> = if has_mtp { vec![0.0, 1.0, 2.0, 4.0] } else { vec![0.0] };
        // `short` skips chunked prefill for prompts shorter than the threshold. The old 16/32/64/128 candidates
        // never crossed a workload depth (128/512/2048), so every candidate measured the same timings. One
        // threshold just above each --pp depth flips exactly that depth into the short path; 32 is the default.
        // Depths past 4096 are left out: a 16K prompt on the short path runs token by token for minutes, and its
        // samples used up the time budget without ever winning (issue #168).
        let mut short: Vec<f64> = vec![32.0];
        short.extend(s.pp.iter().filter(|&&pp| pp <= 4096).map(|&pp| pp.saturating_add(1) as f64));
        short.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        short.dedup();
        debug_assert!(short.contains(&32.0));
        space.push(KnobSpec::new("mtp", mtp, false));
        space.push(KnobSpec::new("short", short, false));
    }
    space
}

/// Whether trial `t`'s MTP depth is backed by its measurement. Drafts only speed decode, so a depth must beat the
/// decode of every measured lower depth (0 included: the baseline) by `calibrate::MIN_GAIN`. Otherwise prefill
/// noise or a near tie picks a depth whose drafts do not pay for themselves (mtp 2 almost won with decode 9.7 tok/s
/// against 12.2 without drafts, on a higher prefill reading).
fn mtp_supported(t: &calibrate::Trial, trials: &[calibrate::Trial]) -> bool {
    let depth = |t: &calibrate::Trial| t.knobs.i("mtp").unwrap_or(0);
    let decode = |t: &calibrate::Trial| {
        let v: Vec<f64> = t.measurements.iter().filter(|m| m.valid()).map(|m| m.decode_tok_s).collect();
        (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
    };
    let d = depth(t);
    if d == 0 { return true; }
    let Some(own) = decode(t) else { return false };
    trials.iter().filter(|u| u.error.is_none() && u.workloads == t.workloads && depth(u) < d)
        .filter_map(decode).all(|lower| own >= calibrate::MIN_GAIN * lower)
}

/// The best full-matrix trial whose MTP depth its measurement backs; the search's own best when it is backed.
fn backed_best(result: &calibrate::SearchResult) -> Option<calibrate::Trial> {
    if mtp_supported(&result.best, &result.trials) { return None; }
    result.trials.iter().filter(|t| t.error.is_none() && t.workloads == result.best.workloads && mtp_supported(t, &result.trials))
        .max_by(|a, b| a.score.total_cmp(&b.score)).cloned()
}

/// A prompt plus its reply must fit the context the measurement will run at; the old calibrate checked this and the
/// diagnostic is much more useful than a run of failed samples ending in "no successful measurement".
fn check_workload_ctx(s: &CalibSettings) -> anyhow::Result<()> {
    for &pp in &s.pp {
        anyhow::ensure!(pp + s.tg <= s.ctx, "--pp {pp} + --tg {} exceeds --ctx {}; raise --ctx or shorten the workload", s.tg, s.ctx);
    }
    Ok(())
}

/// The baseline must be what a user runs today without a calibration file: the engine's own chunk (4096 for the
/// main engine, 256/512/1024 for Gemma 4/GLM/Hy4 and Kolibri, 256 for Inkling 2, none for DeepSeek), short 32, the physical
/// core count (left to the engine's own default), and no drafts. Not the first point of the search space.
fn baseline_knobs(space: &[KnobSpec], arch: &str) -> Knobs {
    let mut k = Knobs::default();
    let default_chunk = arch_default_chunk(arch).unwrap_or(4096) as f64;
    for s in space {
        let v = match s.name.as_str() {
            "chunk" => default_chunk,
            "short" => 32.0,
            "mtp" => 0.0,
            _ => s.values.first().copied().unwrap_or(0.0),
        };
        k.set(&s.name, if s.values.contains(&v) { v } else { s.values[0] });
    }
    k
}

/// The backend a run will look up: the one the bench child really opened, not the `--backend` request. Without a
/// request CUDA falls back to Vulkan on some machines; writing under "cuda" would make every run miss the file.
/// The request is only a fallback when nothing was measured.
fn calib_backend_name(s: &CalibSettings, measured: &RefCell<String>) -> String {
    let real = measured.borrow().clone();
    if real.is_empty() { s.backend.clone().unwrap_or_else(|| "cuda".into()) } else { real }
}

/// The physical device the search measured on, for the v1 `gpu` compatibility check.
fn calib_gpu_name(s: &CalibSettings, backend_name: &str) -> String {
    s.device.first().and_then(|&d| backend::open(Some(backend_name), d).ok())
        .map(|b| b.device().to_string()).unwrap_or_default()
}

fn write_report(s: &CalibSettings, result: &calibrate::SearchResult) -> anyhow::Result<()> {
    if let Some(out) = &s.out {
        std::fs::create_dir_all(out)?;
        let stem = s.model.file_stem().and_then(|x| x.to_str()).unwrap_or("model");
        let report = out.join(format!("strata-{stem}-calib-report.json"));
        std::fs::write(&report, serde_json::to_string_pretty(result)?)?;
        say!("full benchmark report: {}", report.display());
    }
    Ok(())
}

/// The v2 search does not measure a layer split, so a stale v1 `split` must not survive into the file it rewrites.
fn drop_split(v: &mut serde_json::Value) {
    if let Some(o) = v.as_object_mut() { o.remove("split"); }
}

/// An engine with no tunable knobs (DeepSeek reads no chunk) still gets a file: later runs stop warning and a later
/// `calibrate spec` has somewhere to put its result. Only identity and measured rates are recorded; a stale chunk
/// left by an older file of this name must not survive.
fn write_knobless_calibration(s: &CalibSettings, baseline: &[Measurement], workloads: &[Workload], arch: &str,
                              backend: &str, gpu: &str) -> anyhow::Result<PathBuf> {
    let path = calibration_path(&s.model, backend, &s.device);
    std::fs::create_dir_all(path.parent().unwrap())?;
    let mut v: serde_json::Value = std::fs::read(&path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    drop_split(&mut v);
    let first = baseline.iter().find(|m| m.valid()).cloned().unwrap_or_default();
    v["schema"] = json!(2);
    v["backend"] = json!(backend);
    v["arch"] = json!(arch);
    v["gpu"] = json!(gpu);
    if s.device.len() > 1 { v["devices"] = json!(s.device); }  // `gpu` names the first one only (#209)
    v["bytes"] = json!(std::fs::metadata(&s.model)?.len());
    v["measured"] = json!({
        "prefill_tok_s": round1(first.prefill_tok_s),
        "decode_tok_s": round1(first.decode_tok_s),
    });
    v["workloads"] = serde_json::to_value(workloads)?;
    if let Some(o) = v.as_object_mut() { for k in ["chunk", "mtp", "short", "threads", "avx_vnni", "best", "search"] { o.remove(k); } }
    std::fs::write(&path, serde_json::to_string_pretty(&v)?)?;
    Ok(path)
}

fn write_calibration(s: &CalibSettings, result: &calibrate::SearchResult, workloads: &[Workload], arch: &str, backend: &str, gpu: &str) -> anyhow::Result<PathBuf> {
    let path = calibration_path(&s.model, backend, &s.device);
    std::fs::create_dir_all(path.parent().unwrap())?;
    let mut v: serde_json::Value = std::fs::read(&path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    drop_split(&mut v);
    let best = &result.best;
    let first = best.measurements.first().cloned().unwrap_or_default();
    v["schema"] = json!(2);
    v["backend"] = json!(backend);
    v["arch"] = json!(arch);
    v["chunk"] = json!(best.knobs.i("chunk").unwrap_or(4096));
    v["mtp"] = json!(best.knobs.i("mtp").unwrap_or(0));
    v["short"] = json!(best.knobs.i("short").unwrap_or(32));
    set_calibrated_threads(&mut v, &best.knobs);  // read back by `serve`/`bench` as the default for --threads
    set_calibrated_avx_vnni(&mut v, &best.knobs);
    v["ctx"] = json!(s.ctx); // the context the measurement ran at; never a recommendation to apply later
    v["gpu"] = json!(gpu);
    if s.device.len() > 1 { v["devices"] = json!(s.device); }  // `gpu` names the first one only (#209)
    v["bytes"] = json!(std::fs::metadata(&s.model)?.len());
    v["measured"] = json!({
        "prefill_tok_s": round1(first.prefill_tok_s),
        "decode_tok_s": round1(first.decode_tok_s),
    });
    v["best"] = serde_json::to_value(&best.knobs)?;
    v["search"] = json!({
        "samples_used": result.samples_used,
        "score": round1(result.best.score * 1000.0) / 1000.0,
        "stop_reason": result.stop_reason,
        "elapsed_ms": result.elapsed_ms,
        "seed": result.seed,
    });
    v["workloads"] = serde_json::to_value(workloads)?;
    if let Some(a) = &s.aux { if let Some(name) = a.1.file_name() { v["aux"] = name.to_string_lossy().into(); } }
    std::fs::write(&path, serde_json::to_string_pretty(&v)?)?;
    write_report(s, result)?;
    Ok(path)
}

/// Pure merge used by a spec sweep: it must not replace the engine knobs measured by a previous run.
fn merge_spec_calibration(mut old: serde_json::Value, spec: &serde_json::Value, arch: &str, gpu: &str, bytes: u64) -> serde_json::Value {
    old["schema"] = json!(2);
    old["arch"] = json!(arch);
    old["gpu"] = json!(gpu);
    old["bytes"] = json!(bytes);
    old["spec"] = spec.clone();
    old
}

/// A spec sweep only adds its `spec` section: it must not replace the engine knobs measured by a previous run.
fn write_spec_calibration(s: &CalibSettings, result: &calibrate::SearchResult, arch: &str, backend: &str, gpu: &str, spec: &serde_json::Value) -> anyhow::Result<PathBuf> {
    let path = calibration_path(&s.model, backend, &s.device);
    std::fs::create_dir_all(path.parent().unwrap())?;
    let old: serde_json::Value = std::fs::read(&path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    let mut v = merge_spec_calibration(old, spec, arch, gpu, std::fs::metadata(&s.model)?.len());
    v["backend"] = json!(backend);
    v["spec_search"] = json!({"samples_used": result.samples_used,
                              "score": round1(result.best.score * 1000.0) / 1000.0,
                              "stop_reason": result.stop_reason, "seed": result.seed});
    std::fs::write(&path, serde_json::to_string_pretty(&v)?)?;
    write_report(s, result)?;
    Ok(path)
}

/// The universal calibration workflow. Every supported architecture goes through here; the measurement is delegated
/// to `bench`, so there is no arch-specific timing code to keep in sync.
fn calibration_rates(samples: &[Measurement]) -> (Option<f64>, Option<f64>, Option<(usize, usize)>) {
    let valid: Vec<_> = samples.iter().filter(|m| m.valid()).collect();
    if valid.is_empty() { return (None, None, None); }
    let count = valid.len() as f64;
    let (prefill, decode, offered, accepted) = valid.iter().fold((0.0, 0.0, 0usize, 0usize), |a, m| {
        (a.0 + m.prefill_tok_s, a.1 + m.decode_tok_s, a.2 + m.drafts_offered, a.3 + m.drafts_accepted)
    });
    (Some(prefill / count), Some(decode / count), (offered > 0).then_some((offered, accepted)))
}

fn calibrate_v2(s: &CalibSettings) -> anyhow::Result<()> {
    backend::check_devices(s.backend.as_deref(), &s.device)?;  // before the GGUF is read: a bad --device fails here
    check_workload_ctx(s)?;
    let g = Gguf::open(&s.model)?;
    let arch = g.get("general.architecture").ok().and_then(|v| v.as_str()).unwrap_or("unknown").to_string();
    // The head file next to a model without one is measured too, as `--mtp-model`, the way later runs find it.
    let with_head;
    let s = match (s.aux.is_none() && !model_has_mtp(&g, false)).then(|| find_mtp_head(&s.model, &g)).flatten() {
        Some(p) => { say!("MTP head: {}", p.display()); with_head = CalibSettings { aux: Some(("--mtp-model", p)), ..s.clone() }; &with_head }
        None => s,
    };
    let has_mtp = model_has_mtp(&g, s.aux.is_some());
    let mut space = build_space(&arch, s, has_mtp);
    let tasks: Vec<String> = if s.tasks.is_empty() { vec!["prose".into()] } else { s.tasks.clone() };
    let workloads: Vec<Workload> = tasks.iter().flat_map(|task| {
        s.pp.iter().map(move |&pp| Workload::new(pp, s.tg, task))
    }).collect();
    say!("calibrate {arch}: {} workloads, {}-sample budget, scoring prefill and decode equally", workloads.len(), s.samples);
    // Each sample is a `bench` run of its own on every device given; this process opens only the first, for its name.
    if s.device.len() > 1 { say!("  devices {}", s.device.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",")); }
    for w in &workloads { say!("  {}", w.label()); }
    say!("knobs: {}", space.iter().map(|k| format!("{}=[{}]", k.name, k.values.iter().map(|v| format!("{v:.0}")).collect::<Vec<_>>().join(","))).collect::<Vec<_>>().join("  "));
    if rusting_strata::cpu_moe::avx_vnni_supported() && std::env::var_os("STRATA_NO_AVXVNNI").is_none() {
        say!("avx_vnni=[0,1] after the search (0=AVX2, 1=VNNI); not part of the joint knob search");
    }
    if let Some((_, notes)) = chunk_candidates(&arch, s) { for n in notes { say!("  {n}"); } }
    say!("baseline (current defaults): {}", baseline_knobs(&space, &arch).label());
    if s.dry_run { say!("dry run: no measurements taken"); return Ok(()); }

    let _calibration_live = term::calibration_start(s.samples + 1);
    term::calibration_sample_start("baseline");

    let backend = RefCell::new(String::new());
    let mut measure = measure_fn(s, &backend);
    let base_knobs = baseline_knobs(&space, &arch);
    say!("baseline (current defaults): {}", base_knobs.label());
    let t0 = std::time::Instant::now();
    let (baseline, failed) = baseline_samples(measure(&base_knobs, &workloads))?;
    let (prefill_rate, decode_rate, draft_rates) = calibration_rates(&baseline);
    term::calibration_sample_done("baseline", prefill_rate, decode_rate, draft_rates);
    if let Some((p, d)) = prefill_rate.zip(decode_rate) {
        let draft = draft_rates.map_or_else(String::new, |(n, a)| format!(" · draft {:.1}%", a as f64 * 100.0 / n as f64));
        say!("baseline sample rates: prefill {p:.0} tok/s · decode {d:.1} tok/s{draft}");
    }
    let each = t0.elapsed().as_secs_f64();
    let limit = if s.minutes > 0 { format!(", stopping after {} min (--minutes)", s.minutes) } else { String::new() };
    say!("baseline took {each:.0} s; up to {} more samples of about that, {:.0} min{limit}", s.samples, each * s.samples as f64 / 60.0);
    if let Some(e) = &failed {
        say!("warning: baseline failed: {e}");
        let wider = build_space(&arch, &CalibSettings { small_chunks: true, ..s.clone() }, has_mtp);
        if wider.first().map(|k| &k.values) != space.first().map(|k| &k.values) {
            say!("the default chunk did not run, so the smaller chunks are searched too");
            space = wider;
        }
    }
    let backend_name = calib_backend_name(s, &backend);
    let gpu = calib_gpu_name(s, &backend_name);
    if space.is_empty() {
        let path = write_knobless_calibration(s, &baseline, &workloads, &arch, &backend_name, &gpu)?;
        say!("{arch}: this engine reads no chunk, MTP count or short threshold; nothing to tune");
        say!("written to {}", path.display());
        return Ok(());
    }
    let cfg = SearchConfig { samples: s.samples, coarse: (s.samples / 3).min(8), starts: 3, patience: 2, seed: s.seed,
                             deadline: (s.minutes > 0).then(|| std::time::Instant::now() + std::time::Duration::from_secs(s.minutes * 60)) };
    let mut result = calibrate::search(&space, &workloads, &cfg, &Objective::balanced(), &base_knobs, baseline, &mut measure)?;
    anyhow::ensure!(result.best.error.is_none(), "no successful measurement; calibration not written");
    if let Some(b) = backed_best(&result) {
        say!("{}: its decode does not beat fewer drafts, taking {} instead", result.best.knobs.label(), b.knobs.label());
        result.best = b;
    }
    // The baseline competes at score calibrate::MIN_GAIN, so this only happens when the baseline measurement itself failed. Never
    // write a setting that cannot be shown to beat the defaults.
    if result.best.score < 1.0 {
        say!("best score {:.3} is below today's defaults; keeping the defaults and not writing a calibration", result.best.score);
        return Ok(());
    }
    say!("best {}: score {:.3} vs baseline ({:.1} samples, {}, {:.1}s)", result.best.knobs.label(), result.best.score,
        result.samples_used, result.stop_reason, result.elapsed_ms as f64 / 1000.0);
    if !rusting_strata::config::OWN_ARCHS.contains(&arch.as_str()) {
        if let Some(t) = thread_pass(&s.threads_values, &result.best.knobs, &workloads, &result.baseline, &mut measure)? {
            result.best.knobs.set("threads", t as f64);
        }
        if let Some(on) = avx_vnni_pass(&result.best.knobs, &workloads, &result.baseline, &mut measure)? {
            result.best.knobs.set("avx_vnni", on as f64);
        }
    }
    let path = write_calibration(s, &result, &workloads, &arch, &backend_name, &gpu)?;
    println!("{}\nwritten to {}", serde_json::to_string_pretty(&serde_json::from_str::<serde_json::Value>(&std::fs::read_to_string(&path)?)?)?, path.display());
    // `--preset`: the tuned values go into it, where later runs read them as flags.
    if let Some((preset, _)) = PRESET.get() {
        let k = &result.best.knobs;
        let set: Vec<(&str, String)> = ["chunk", "mtp", "short", "threads"].into_iter().filter_map(|n| Some((n, k.i(n)?.to_string()))).collect();
        std::fs::write(preset, set_preset_keys(&std::fs::read_to_string(preset)?, &set))?;
        say!("written to {}: {}", preset.display(), set.iter().map(|(k, v)| format!("{k} = {v}")).collect::<Vec<_>>().join(", "));
    }
    Ok(())
}

/// Every spec knob is stored as an index into the flag's value list: the search only sees small contiguous ranges
/// and `bench_sample` can index the list directly.
fn spec_space(s: &CalibSettings) -> Vec<KnobSpec> {
    vec![
        KnobSpec::new("spec_type", (0..s.spec_types.len()).map(|i| i as f64), false),
        KnobSpec::new("draft_max", (0..s.draft_max.len()).map(|i| i as f64), false),
        KnobSpec::new("ngram_n", (0..s.ngram_n.len()).map(|i| i as f64), false),
        KnobSpec::new("mtp", (0..s.mtp_values.len()).map(|i| i as f64), false),
    ]
}

/// The baseline can only be the current defaults if those defaults are in the candidate lists.
fn ensure_spec_defaults(s: &mut CalibSettings) {
    if !s.spec_types.iter().any(|t| t == "none") { s.spec_types.push("none".into()); }
    if !s.draft_max.contains(&16) { s.draft_max.push(16); }
    if !s.ngram_n.contains(&12) { s.ngram_n.push(12); }
    if !s.mtp_values.contains(&0) { s.mtp_values.push(0); }
}

/// The spec settings a user gets without a calibration file, expressed as indices into the --lists.
fn spec_baseline(s: &CalibSettings) -> Knobs {
    let mut k = Knobs::default();
    k.set("spec_type", s.spec_types.iter().position(|t| t == "none").unwrap_or(0) as f64);
    k.set("draft_max", s.draft_max.iter().position(|&n| n == 16).unwrap_or(0) as f64);
    k.set("ngram_n", s.ngram_n.iter().position(|&n| n == 12).unwrap_or(0) as f64);
    k.set("mtp", s.mtp_values.iter().position(|&n| n == 0).unwrap_or(0) as f64);
    k
}

/// The `spec` subcommand: one task-specific sweep of speculative settings, written under `spec` in the calibration
/// file. It uses the same budgeted search, with each task as its own workload so acceptance can differ by corpus.
fn calibrate_spec(s: &CalibSettings) -> anyhow::Result<()> {
    backend::check_devices(s.backend.as_deref(), &s.device)?;
    check_workload_ctx(s)?;
    let g = Gguf::open(&s.model)?;
    let arch = g.get("general.architecture").ok().and_then(|v| v.as_str()).unwrap_or("unknown").to_string();
    let space = spec_space(s);
    let workloads: Vec<Workload> = s.tasks.iter().map(|t| Workload::new(s.pp[0], s.tg, t)).collect();
    say!("spec sweep {arch}: {} tasks x {} types x {} drafts x {} n-grams x {} mtp", workloads.len(), s.spec_types.len(), s.draft_max.len(), s.ngram_n.len(), s.mtp_values.len());
    if s.dry_run { say!("dry run: no measurements taken"); return Ok(()); }
    let _calibration_live = term::calibration_start(s.samples + 1);
    term::calibration_sample_start("baseline");
    let backend = RefCell::new(String::new());
    let mut measure = measure_fn(s, &backend);
    let base = spec_baseline(s);
    let (baseline, failed) = baseline_samples(measure(&base, &workloads))?;
    let (prefill_rate, decode_rate, draft_rates) = calibration_rates(&baseline);
    term::calibration_sample_done("baseline", prefill_rate, decode_rate, draft_rates);
    if let Some((p, d)) = prefill_rate.zip(decode_rate) {
        let draft = draft_rates.map_or_else(String::new, |(n, a)| format!(" · draft {:.1}%", a as f64 * 100.0 / n as f64));
        say!("baseline sample rates: prefill {p:.0} tok/s · decode {d:.1} tok/s{draft}");
    }
    if let Some(e) = &failed { say!("warning: baseline failed: {e}"); }
    say!("baseline (current defaults): {}", base.label());
    let cfg = SearchConfig { samples: s.samples, coarse: (s.samples / 3).min(8), starts: 3, patience: 2, seed: s.seed,
                             deadline: (s.minutes > 0).then(|| std::time::Instant::now() + std::time::Duration::from_secs(s.minutes * 60)) };
    let result = calibrate::search(&space, &workloads, &cfg, &Objective::balanced(), &base, baseline, &mut measure)?;
    anyhow::ensure!(result.best.error.is_none(), "no successful spec measurement; calibration not written");
    if result.best.score < 1.0 {
        say!("best spec score {:.3} is below today's defaults; keeping the defaults and not writing a spec section", result.best.score);
        return Ok(());
    }
    let idx = |name: &str, len: usize| result.best.knobs.i(name).unwrap_or(0).min(len.saturating_sub(1));
    let mut spec = serde_json::Map::new();
    for (i, w) in workloads.iter().enumerate() {
        let m = result.best.measurements.get(i).cloned().unwrap_or_default();
        let share = if m.drafts_offered > 0 { round1(10000.0 * m.drafts_accepted as f64 / m.drafts_offered as f64) / 100.0 } else { 0.0 };
        spec.insert(w.task.clone(), json!({
            "spec_type": s.spec_types[idx("spec_type", s.spec_types.len())],
            "draft_max": s.draft_max[idx("draft_max", s.draft_max.len())],
            "ngram_n": s.ngram_n[idx("ngram_n", s.ngram_n.len())],
            "mtp": s.mtp_values[idx("mtp", s.mtp_values.len())],
            "decode_tok_s": round1(m.decode_tok_s),
            "acceptance_pct": share,
        }));
    }
    let backend_name = calib_backend_name(s, &backend);
    let path = write_spec_calibration(s, &result, &arch, &backend_name, &calib_gpu_name(s, &backend_name), &serde_json::Value::Object(spec))?;
    say!("spec sweep written to {}", path.display());
    Ok(())
}

/// Build the v2 calibration settings for the chat page's calibrate button from `serve`'s current `Engine`.
fn serve_calib_settings(model: &Path, engine: &Engine, margins_mb: &[usize]) -> CalibSettings {
    let mut s = CalibSettings::new(model.to_path_buf());
    s.aux = engine.calib_aux();
    s.ctx = engine.ctx;
    s.kv = engine.kv.clone();
    s.extra = engine.calib_setup().args();
    s.backend = engine.backend.clone();
    s.device = engine.device.clone();
    s.vram_margin = margins_mb.iter().map(usize::to_string).collect();
    s.samples = 12;
    s.pp = vec![512];
    s
}

/// Calibrate triggered by the chat page's calibrate button, forwarding the server's active KV and setup options.
fn calibrate(model: &Path, engine: &Engine, margins_mb: &[usize]) -> anyhow::Result<()> {
    calibrate_v2(&serve_calib_settings(model, engine, margins_mb))
}



/// Keep the EOS only when decode stopped on it. A later draft may also contain
/// EOS after a length limit or a stop string, past text the caller saw.
fn reply_keep_len(fed: &[u32], out_len: usize, fed_eos: bool, ends_ws: impl Fn(&[u32]) -> anyhow::Result<bool>) -> anyhow::Result<usize> {
    if fed_eos { return Ok(out_len + 1); }
    let mut k = out_len.min(fed.len());
    while k > 0 && ends_ws(&fed[..k])? { k -= 1; }
    Ok(k)
}

/// Forced close-think string for `--thinking-budget`: bare `</think>` for templates without surrounding newlines
/// (Qwen4), or `</think>\n\n` / `\n</think>\n\n` for newline-delimited templates (Qwen3.6 / Xml).
fn think_close_str(close_nl: bool, tail: &str) -> &'static str {
    if !close_nl { "</think>" } else if tail.ends_with('\n') { "</think>\n\n" } else { "\n</think>\n\n" }
}

/// Decoding of up to `n` tokens after `logits`; `emit` gets each new complete piece of text and returns true to stop.
/// Natural `<think>` / `</think>` boundaries are tracked on every path regardless of the budget; the tracker lives
/// in the sampler so the next `accept`/`pick` sees a boundary crossed by an accepted token, even inside a speculative
/// batch (issue #58). When `think_cap` is `Some((start_open, budget, close_nl))` with `budget > 0`, a positive budget
/// additionally forces the template's close — `</think>\n\n` when `close_nl`, bare `</think>` for Qwen4 — once
/// `out.len() >= budget` while still inside a `<think>` block. The close must match the next turn's rendered history.
/// Returns the tokens and whether EOS or `emit` stopped it.
fn decode(r: &mut Runner, tok: &Tokenizer, mtp: bool, smp: &mut Sampler, mut logits: Vec<f32>, n: usize,
          think_cap: Option<(bool, usize, bool)>,
          emit: &mut dyn FnMut(&str) -> anyhow::Result<bool>) -> anyhow::Result<(Vec<u32>, bool)> {
    let eos = tok.eos_ids();
    // `ahead`: the next token when `spec_step` or `step_greedy` already picked it.
    // `start`: the first token whose text is not emitted yet (the text before it ends on a whole character).
    let (mut out, mut start, mut row, mut ahead, mut stopped) = (Vec::new(), 0, 0, None, false);
    // Set if this client's slot turned out to have no drafter: the rest of the reply then uses one-token steps.
    let mut plain = false;
    let mut fed_eos = false;
    let mut fed = Vec::new();  // the tokens the GPU model took, for `keep_reply`
    let (start_open, budget, close_nl) = think_cap.unwrap_or((false, 0, true));
    // Natural boundaries must be tracked with budget 0 (unlimited) too: only the forced close is budget-gated.
    // The sampler feeds the tracker from every token it accepts, so a boundary crossed inside a speculative batch
    // is visible to the very next pick; `decode` only catches up tokens a greedy speculative step did not note.
    smp.boundary = Some(ThinkBoundary::new(start_open).with_texts(tok.token_texts()));
    // A dynamic temperature follows the think/answer phase even without a budget. The phase the applied
    // temperature belongs to is tracked locally: `Sampler::note` syncs `smp.in_think` from the boundary tracker
    // on every picked/accepted token, so the sampler field cannot detect the transition it just caused (#186 F1).
    let base_temp = smp.temp;
    // Restore the request/base temperature even if any error path returns from the body.
    let result = (|| -> anyhow::Result<(Vec<u32>, bool)> {
    let mut phase = start_open;
    smp.temp = smp.phase_temp(phase, base_temp);
    // With a logit_bias or grammar every token is picked from the logits here: no speculation, no argmax on the GPU.
    let free = smp.limit.is_none();
    // A token's text out (once it ends on a whole character); true: stop. The think block is tracked by the
    // sampler's boundary tracker (`smp.boundary`), fed from every accepted token, so this only decodes and emits.
    macro_rules! out_text { () => {{
        let s = tok.decode(&out[start..])?;
        let mut stop = false;
        if !s.ends_with('\u{fffd}') {
            stop = emit(&s)?;
            start = out.len();
        }
        stop
    }} }
    'outer: while out.len() < n {
        if let Some(b) = &smp.boundary {
            // A phase change moves the temperature from the think value to the answer value (or back). The tracker
            // sees boundaries crossed by an accepted token inside a speculative batch, where the old tail-based
            // hook in `out_text!` could not; this is the single transition point for every decode path. Compare the
            // locally tracked applied phase, not `smp.in_think`: `note()` already copied the tracker's phase into
            // it on the pick that crossed the boundary, so comparing the two would never fire for temp > 0.
            if phase != b.in_think { phase = b.in_think; smp.temp = smp.phase_temp(phase, base_temp); }
            smp.in_think = b.in_think;
        }
        let next = match ahead.take() { Some(t) => t, None => smp.pick(&logits)? as u32 };
        if eos.contains(&next) { stopped = true; break; }
        let mut feed = false;
        // The first token goes out before the forward that feeds it (time to first token); each step below returns
        // it first. A stop on it leaves it unfed, so no reply is kept. Not for `--parallel`, which has its own order.
        let first = out.is_empty() && !matches!(r, Runner::Slot(_));
        if first {
            out.push(next);
            term::decoded(1);
            if out_text!() { stopped = true; break; }
        }
        // Near the token limit, whitespace after text may end the reply, and the next history trims it: save the
        // state before it, as the last `spec_step` may not reach back that far (`keep_reply`).
        // ponytail: a trailing run longer than 16 tokens still keeps the whole reply (the next turn misses).
        if let Runner::Gpu(g) = r && n - out.len() <= 16 && !fed.is_empty()
            && tok.decode(&[next]).is_ok_and(|s| !s.is_empty() && s.trim().is_empty())
            && !tok.decode(&fed[fed.len().saturating_sub(4)..])?.ends_with(char::is_whitespace) {
            g.mark_reply(fed.len(), row)?;
        }
        let toks = match r {
            Runner::Gpu(g) if free && mtp && g.ngram.is_some() && n - out.len() > g.k + 1 => {
                let (toks, nx, rw) = g.hybrid_spec_step(next, row, smp)?;
                (ahead, row) = (Some(nx), rw);
                toks
            }
            Runner::Gpu(g) if free && mtp => {
                // The first token is already in out. Every later step still needs room for next.
                let cap = if g.has_dflash() || g.has_ext_draft() { g.k } else { g.k.min(n - out.len() - usize::from(!first)) };
                // The last token, whitespace: the next history trims it, so the state kept for it stays before it.
                if cap == 0 && !g.has_dflash() && !g.has_ext_draft() && tok.decode(&[next]).is_ok_and(|s| !s.is_empty() && s.trim().is_empty()) {
                    if !first {
                        out.push(next);
                        term::decoded(1);
                        if emit(&tok.decode(&out[start..])?)? { stopped = true; }
                    }
                    break 'outer;
                }
                let k = std::mem::replace(&mut g.k, cap);
                let r = g.spec_step(next, row, smp);
                g.k = k;
                let (toks, nx, rw) = r?;
                (ahead, row) = (Some(nx), rw);
                toks
            }
            Runner::Gpu(g) if free && g.ngram.is_some() => {
                let (toks, nx) = g.ngram_spec_step(next, smp)?;
                ahead = Some(nx);
                toks
            }
            Runner::Slot(c) if free && c.spec() && !plain => {
                // Speculative decode under `--parallel` (MTP, or K4v with an ngram drafter): the model thread
                // drafts/verifies/rolls back with the slot's state and returns the accepted tokens (`next` plus
                // accepted drafts) and the MTP hidden row. The sampler travels with the job so its RNG and penalty
                // state advance exactly as the model thread sampled.
                match c.spec_step(next, smp.clone()) {
                    Ok((toks, nx, s2)) => { *smp = s2; ahead = Some(nx); toks }
                    // The drafter is gone (its slot cache was reclaimed): the check ran before any state change, so
                    // the same token can go through a plain step. The request thread's sampler was only cloned.
                    Err(e) if e.downcast_ref::<NoSpecDrafter>().is_some() => {
                        say!("warning: {e}; decoding one token at a time in this slot");
                        plain = true;
                        if smp.temp <= 0.0 { ahead = Some(c.step(next, false)?.0); vec![next] }
                        else { logits = c.step(next, true)?.1; vec![next] }
                    }
                    // A forward that failed after the slot moved is not retried: the slot's state is unknown.
                    Err(e) => return Err(e),
                }
            }
            // Greedy without MTP: the argmax on the GPU, so only the token id is copied back, not the logits.
            Runner::Gpu(g) if free && smp.temp <= 0.0 => { ahead = Some(g.step_greedy(next)?); vec![next] }
            // `--parallel`: a slot's step waits for the scheduler, which may prefill other prompts first, so the token
            // is emitted before it is fed (else every request's first token waits for all queued prefills).
            Runner::Slot(_) => { feed = true; vec![next] }
            _ => { logits = r.step(next)?; vec![next] }
        };
        fed.extend_from_slice(&toks);
        macro_rules! feed { () => { if std::mem::take(&mut feed) { match r {
            Runner::Slot(c) if free && smp.temp <= 0.0 => ahead = Some(c.step(next, false)?.0),
            _ => logits = r.step(next)?,
        } } } }
        for t in toks.into_iter().skip(first as usize) {
            if out.len() == n { break; }
            if eos.contains(&t) { fed_eos = true; stopped = true; break 'outer; }
            out.push(t);
            term::decoded(1);
            // Greedy speculative steps accept drafts without calling the sampler: catch their text up here so
            // natural boundaries are still tracked. With temp > 0 every token was already noted inside `spec_step`.
            if let Some(b) = smp.boundary.as_mut() {
                while b.fed < out.len() {
                    let id = out[b.fed] as usize;
                    b.observe(id);
                }
            }
            if out_text!() { stopped = true; if feed { r.step(next)?; } break 'outer; }
        }
        feed!();
        let (in_think, saw_close, tail_nl) = match &smp.boundary {
            Some(b) => (b.in_think, b.saw_close, b.tail.ends_with('\n')),
            None => (smp.in_think, false, false),
        };
        if budget > 0 && in_think && !saw_close && out.len() >= budget && out.len() < n {
            // Template-aware close (upstream c706b9f8): bare `</think>` for Qwen4, newline-delimited otherwise.
            // Feed the boundary tracker's tail (which covers speculative tokens), not a locally accumulated one.
            let close_str = think_close_str(close_nl, if tail_nl { "\n" } else { "" });
            let mut close_ids = tok.encode(close_str)?;
            close_ids.truncate(n - out.len());
            if !close_ids.is_empty() {
                // Forced, not picked: a grammar waiting for `</think>` has to see it. The blank lines after it are
                // not part of the answer the grammar describes (JSON starts at its "{").
                if let Some(c) = smp.limit.as_mut() { for &ct in &close_ids { if !c.waiting() { break; } c.accept(ct); } }
                ahead = None;
                match r {
                    Runner::Gpu(g) => { logits = g.force_tokens(&close_ids, &mut row)?; fed.extend_from_slice(&close_ids); }
                    Runner::Spark(_) | Runner::Cpu(..) | Runner::Slot(..) | Runner::Own(..) => {
                        for &ct in &close_ids { logits = r.step(ct)?; }
                    }
                    #[cfg(test)]
                    Runner::Scripted { .. } => { for &ct in &close_ids { logits = r.step(ct)?; } }
                }
                for ct in close_ids {
                    out.push(ct);
                    let s = tok.decode(&out[start..])?;
                    if !s.ends_with('\u{fffd}') {
                        if emit(&s)? { stopped = true; break 'outer; }
                        start = out.len();
                    }
                }
            }
            if let Some(b) = smp.boundary.as_mut() {
                b.forced_close();
                // The injected close tokens never went through the sampler; do not re-feed them as reply text.
                b.fed = out.len();
            }
            // The forced close ends the thinking phase even on paths with no tracker fed (the next loop iteration
            // also sees the transition, but the close text itself must already be sampled at answer temperature).
            // Keep the local phase in step so the loop below does not re-apply the switch.
            phase = false;
            smp.temp = smp.phase_temp(phase, base_temp);
        }
    }
    if let Runner::Gpu(g) = r && let Some(ng) = g.ngram.as_mut() {
        let _ = ng.save_dynamic();
    }
    if let Runner::Gpu(g) = r {
        let keep = reply_keep_len(&fed, out.len(), fed_eos, |s| Ok(tok.decode(s)?.ends_with(char::is_whitespace)))?;
        g.keep_reply(&fed, row, fed.len() - keep)?;
    }
    Ok((out, stopped))
    })();
    // Phase temperatures are scoped to this decode: a sampler reused for a continuation, tool-call round or retry
    // must start again from the request/server temperature, not the last phase temperature.
    smp.temp = base_temp;
    result
}

/// The answers `interface` asks for, as the arguments of the command to run: the model (a number from `models`, or
/// the last row and then a path to a file or to a folder to list), the mode, GPU or CPU, which GPUs (every one of the
/// `gpus` found by default), the context length and, for a server, the address. An empty answer takes the default in
/// brackets.
fn interface_args(input: &mut impl BufRead, mut models: Vec<(String, PathBuf, u64)>, gpus: usize) -> anyhow::Result<Vec<String>> {
    let on = term::out();
    let mut ask = |q: &str, default: &str| -> anyhow::Result<String> {
        if default.is_empty() { print!("{q}: "); } else { print!("{q} {}: ", term::paint(on, "2", &format!("[{default}]"))); }
        std::io::stdout().flush()?;
        let mut line = String::new();
        anyhow::ensure!(input.read_line(&mut line)? > 0, "no answer (end of input)");
        Ok(match line.trim() { "" => default.to_string(), a => a.to_string() })
    };
    let head = |s: &str| println!("\n{}", term::paint(on, "1", s));
    let row = |k: usize, name: &str, note: &str| println!("  {}  {name}{}", term::paint(on, "36", &format!("{k:2}")), if note.is_empty() { String::new() } else { format!("  {}", term::paint(on, "2", note)) });

    let model = loop {
        head("Model");
        let w = models.iter().map(|m| m.0.len()).max().unwrap_or(0);
        for (k, (name, _, bytes)) in models.iter().enumerate() { row(k + 1, &format!("{name:w$}"), &format!("{:5.1} GB", *bytes as f64 / 1e9)); }
        // The last row asks for a path; a path typed in place of a number is taken as well.
        let other = models.len() + 1;
        if !models.is_empty() { row(other, "another folder or .gguf file", ""); }
        let mut a = if models.is_empty() { String::new() } else { ask("number", "1")? };
        if let Ok(k) = a.parse::<usize>() {
            if k != other {
                match models.get(k.wrapping_sub(1)) { Some(m) => break m.1.clone(), None => println!("no model {k}") }
                continue;
            }
            a.clear();
        }
        if a.is_empty() { a = ask("path to a folder of .gguf files or to one file", "")?; }
        if a.is_empty() { continue; }
        // A path dragged into a Windows console arrives in quotes; a typed `~/` is not expanded by a shell here.
        let a = a.trim_matches(['"', '\'']);
        let p = match (a.strip_prefix("~/"), std::env::var_os("HOME")) { (Some(rest), Some(h)) => PathBuf::from(h).join(rest), _ => PathBuf::from(a) };
        if p.is_file() { break p; }
        if !p.is_dir() { println!("{a}: not a file or a folder"); continue; }
        models = serve::list_models(&p);
        if models.is_empty() { println!("{a}: no .gguf files"); }
    };

    head("Mode");
    for (k, m) in ["chat in this terminal", "chat page in the browser", "API server (OpenAI-compatible)", "speed test"].iter().enumerate() { row(k + 1, m, ""); }
    let mode = loop { match ask("number", "1")?.parse::<usize>() { Ok(k @ 1..=4) => break k, _ => println!("a number from 1 to 4") } };

    head("Settings");
    let gpu = !ask("run on the GPU (y/n)", "y")?.to_lowercase().starts_with('n');
    // Several GPUs split the layers (issue #153).
    let all = (0..gpus.max(1)).map(|d| d.to_string()).collect::<Vec<_>>().join(",");
    let devices = if !gpu { String::new() } else { loop {
        let a = ask("GPUs to use, by number (such as 0,1)", &all)?.replace(' ', "");
        if a.split(',').all(|d| d.parse::<usize>().is_ok()) { break a; }
        println!("GPU numbers separated by commas, such as 0,1");
    } };
    let ctx = loop {
        let a = ask("context length in tokens", "default")?;
        if a == "default" || a.parse::<usize>().is_ok_and(|n| n > 0) { break a; }
        println!("a number of tokens, such as 8192");
    };
    let addr = if matches!(mode, 2 | 3) { ask("address", "127.0.0.1:8080")? } else { String::new() };

    let mut args: Vec<String> = vec![["chat", "serve", "serve", "bench"][mode - 1].into(), "--model".into(), model.to_string_lossy().into()];
    if gpu { args.push("--gpu".into()); }
    if !devices.is_empty() && devices != "0" { args.extend(["--device".into(), devices]); }
    if ctx != "default" { args.extend(["--ctx".into(), ctx]); }
    if !addr.is_empty() { args.extend(["--addr".into(), addr]); }
    if mode == 2 { args.push("--open".into()); }
    Ok(args)
}

/// Tokens left for a reply: `n`, capped by the context after a `used`-token prompt.
fn room(e: &Engine, used: usize, n: usize) -> usize { n.min(e.ctx.saturating_sub(used)) }

/// The model's template family (tool calls, thinking), and the Jinja template that builds the prompt when
/// `--chat-template` / `--chat-template-file` or `--jinja` asks for one. Both file names are aliases.
fn template(g: &Gguf, e: &Engine) -> anyhow::Result<(Template, Option<Jinja>)> {
    let own = g.meta.get("tokenizer.chat_template").and_then(|v| v.as_str());
    let t = Template::detect(own);
    detail!("chat template: {t:?}");
    let file = e.chat_template.as_ref().or(e.chat_template_file.as_ref());
    let (name, src) = match (file, e.jinja || spark::is(g)) {
        (Some(f), _) => (f.display().to_string(), std::fs::read_to_string(f).with_context(|| format!("cannot read {}", f.display()))?),
        (None, true) => ("of the model".into(), own.context("the model has no chat template")?.to_string()),
        (None, false) => return Ok((t, None)),
    };
    let arch = g.meta.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("");
    anyhow::ensure!(!rusting_strata::config::OWN_ARCHS.contains(&arch), "--chat-template / --chat-template-file and --jinja work only with Qwen-family models");
    let token = |k: &str| g.meta.get(k).and_then(|v| v.as_u64())
        .and_then(|id| g.meta.get("tokenizer.ggml.tokens")?.as_arr()?.get(id as usize)?.as_str().map(str::to_string)).unwrap_or_default();
    let add_bos = g.meta.get("tokenizer.ggml.add_bos_token").and_then(|v| v.as_u64()) == Some(1);
    let j = Jinja::new(&name, src, &token("tokenizer.ggml.bos_token_id"), &token("tokenizer.ggml.eos_token_id"), add_bos)?;
    detail!("chat template {name}: Jinja");
    Ok((t, Some(j)))
}

/// The raw template (kept so `/apply-template` works even without `--jinja`) and its compiled renderer when `--jinja`
/// is on. `--chat-template-file` replaces the GGUF's `tokenizer.chat_template` and implies `--jinja`. A template
/// minijinja cannot compile is a load error only with the flag: the built-in path stays usable by default.
fn jinja_for(g: &Gguf, e: &Engine) -> anyhow::Result<(Option<Arc<JinjaTemplate>>, Option<Arc<String>>)> {
    let path = e.chat_template_file.as_ref().or(e.chat_template.as_ref());
    let file = match path {
        Some(p) => Some(std::fs::read_to_string(p).with_context(|| format!("chat template file {}", p.display()))?),
        None => None,
    };
    let from_file = file.is_some();
    let source = file.or_else(|| g.meta.get("tokenizer.chat_template").and_then(|v| v.as_str()).map(str::to_owned));
    let compiled = if e.jinja || from_file {
        match &source {
            Some(s) => {
                match (path, from_file) {
                    (Some(p), true) => say!("jinja template: on (file {})", p.display()),
                    _ => say!("jinja template: on"),
                }
                Some(Arc::new(JinjaTemplate::new(s).with_context(|| if from_file {
                    format!("chat template file {}", path.map_or_else(String::new, |p| p.display().to_string()))
                } else { "GGUF tokenizer.chat_template".into() })?))
            }
            None => { say!("jinja template: no tokenizer.chat_template in the GGUF; using the built-in renderer"); None }
        }
    } else { None };
    Ok((compiled, source.map(Arc::new)))
}

/// Longest shared prefix of two strings, cut at a character boundary. Used to find the part of a Jinja-rendered
/// prompt that an earlier request already prefilled: render with and without the generation prompt (and with only
/// the system messages) and compare the strings, rather than rendering message prefixes as the built-in renderer does.
fn common_prefix(a: &str, b: &str) -> String {
    let n = a.bytes().zip(b.bytes()).take_while(|(x, y)| x == y).count();
    let n = (0..=n).rev().find(|&i| a.is_char_boundary(i)).unwrap_or(0);
    a[..n].to_string()
}

/// The prompt, its system/tools block and the history prefix a request extends. The built-in path keeps its exact
/// rendering (including `render_open` for a continued assistant message); the Jinja path renders full prompts and
/// derives the reusable prefixes from the rendered strings.
fn render_chat(tpl: Template, jinja: Option<&Jinja>, fork_jinja: Option<&JinjaTemplate>,
    req: &serve::ChatRequest, think: bool, preserve: bool) -> anyhow::Result<(String, String, String, bool)> {
    let n_sys = req.messages.iter().take_while(|m| m.role == "system").count();
    // Upstream's `prompt_open`: the whole Jinja chat is rendered and cut at the last message's content, so a
    // thinking template closes its think block before a continued assistant reply (2496de63). With no Jinja this
    // is the fork's `render_open` path.
    let open = tpl.prompt_open(jinja, &req.messages, &req.tools, think, preserve)?;
    let is_open = open.is_some();
    let prompt = match open {
        Some(p) => p,
        None => tpl.prompt(jinja, &req.messages, &req.tools, think, preserve, true)?,
    };
    let n_hist = req.messages.len() - is_open as usize;
    // A template can refuse a shorter conversation; those two prefixes only find cached rows, so an empty
    // string is fine there.
    let system = tpl.prompt(jinja, &req.messages[..n_sys], &req.tools, think, preserve, false).unwrap_or_default();
    // The fork's prefix derivation stays the history prefix when its renderer is present: the rows it names are
    // a shared prefix of renders with and without the generation prompt, so `--jinja` prefix reuse keeps working.
    let history = if let Some(j) = fork_jinja {
        let full = j.render(&req.jinja_context(think, preserve, true)?).context("render chat prompt")?;
        let no_gen = j.render(&req.jinja_context(think, preserve, false)?).context("render chat prefix")?;
        common_prefix(&full, &no_gen)
    } else {
        tpl.prompt(jinja, &req.messages[..n_hist], &req.tools, think, preserve, false).unwrap_or_default()
    };
    Ok((prompt, system, history, is_open))
}

/// Render a request's prompt/system/history or answer `400 Bad Request` when a template refuses the conversation.
/// `bad` is the handler's response writer, so the client gets a JSON error instead of a dropped connection. The
/// same path covers the built-in renderer and both Jinja renderers (`--jinja` / `--chat-template{,-file}`).
fn render_chat_or_bad_request<F>(
    tpl: Template,
    jinja: Option<&Jinja>,
    fork_jinja: Option<&JinjaTemplate>,
    req: &serve::ChatRequest,
    think: bool,
    preserve: bool,
    mut bad: F,
) -> Option<(String, String, String, bool)>
where
    F: FnMut(&str, serde_json::Value) -> anyhow::Result<()>,
{
    match render_chat(tpl, jinja, fork_jinja, req, think, preserve) {
        Ok(rendered) => Some(rendered),
        Err(err) => {
            let _ = bad("400 Bad Request", json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}}));
            None
        }
    }
}

/// The `reasoning_effort` levels the loaded model honours, for `/v1/models`' meta and the page's think dropdown:
/// the first turns thinking off ("off" for Qwen4, whose template names its levels that way, "none" elsewhere,
/// which every model reads), the last its default or highest level. `names` is a Raon model's GGUF
/// `raon1.reasoning_effort.names` (its steering levels), `None` for every other model. Families outside the three
/// below reason at one level: "none" off, anything else their default.
fn effort_levels(arch: &str, tpl: Template, names: Option<&[String]>) -> Vec<String> {
    let lv = |v: &[&str]| v.iter().map(|&s| s.to_string()).collect::<Vec<_>>();
    match arch {
        spark::ARCH | spark::ARCH11 => lv(&["none"]),
        rusting_strata::raon::ARCH => match names {
            Some(n) => { let mut v = lv(&["none"]); for s in n { if !v.contains(s) { v.push(s.clone()); } } v }
            None => lv(&["none", "high"]),
        },
        rusting_strata::inkling2::ARCH | rusting_strata::inkling2::ARCH_RUNS => lv(&["none", "minimal", "low", "medium", "high", "xhigh"]),
        rusting_strata::kolibri::ARCH => lv(&["none", "low", "medium", "high"]),
        rusting_strata::nemochonk::ARCH => lv(&["low", "high", "max"]),
        rusting_strata::muse_glimmer::ARCH => lv(&["none", "low", "medium", "high", "xhigh"]),
        _ => match tpl { Template::Qwen4 { .. } => lv(&["off", "low", "high", "xhigh"]), _ => lv(&["none", "high"]) },
    }
}

/// Reply text without the thinking part (the template drops it from history too).
/// Streams one (reasoning, answer) pair as `reasoning_content` and `content` deltas.
fn send_split(w: &mut impl Write, chunk: &impl Fn(serde_json::Value, Option<&str>) -> serde_json::Value, (r, a): (String, String)) -> anyhow::Result<()> {
    if !r.is_empty() { write!(w, "data: {}\n\n", chunk(json!({"reasoning_content": r}), None))?; }
    if !a.is_empty() { write!(w, "data: {}\n\n", chunk(json!({"content": a}), None))?; }
    Ok(())
}

/// Finishes OpenAI text deltas. A parsed call keeps its markup held back, but the reasoning splitter
/// can still be holding text that appeared before it.
fn finish_openai_text(
    w: &mut impl Write,
    chunk: &impl Fn(serde_json::Value, Option<&str>) -> serde_json::Value,
    think: &mut Think,
    rest: Option<&str>,
) -> anyhow::Result<()> {
    if let Some(rest) = rest {
        send_split(w, chunk, think.feed(rest))?;
    }
    send_split(w, chunk, think.finish())
}

fn answer(s: &str) -> String { s.rsplit_once("</think>").map_or(s, |x| x.1).trim().to_string() }

/// A model `serve` has loaded.
struct Loaded<'a> {
    r: Runner<'a>, tok: &'a Tokenizer, tpl: Template,
    /// Upstream's Jinja renderer, selected by `--jinja` / `--chat-template` / `--chat-template-file`.
    jinja: Option<&'a Jinja>,
    /// The fork's renderer and raw source, kept for `POST /apply-template` and prefix derivation.
    jinja_template: Option<Arc<JinjaTemplate>>,
    jinja_source: Option<Arc<String>>,
    name: String, target: ModelTarget,
}

/// A model of `serve --router`, its file found (`resolve_model`).
struct Routed { alias: String, path: PathBuf, engine: Engine, ctx_given: bool, device_given: bool, forced: Vec<String> }

/// A router section selects both a file and its settings. The section index stays valid across
/// loads because the router is read once at startup. A bare path selects the first matching section.
#[derive(Clone, Debug)]
struct ModelTarget { path: PathBuf, section: Option<usize> }

impl ModelTarget {
    fn file(path: PathBuf) -> Self { Self { path, section: None } }
    fn routed(i: usize, r: &Routed) -> Self { Self { path: r.path.clone(), section: Some(i) } }
    fn by_alias(name: &str, routed: &[Routed]) -> Option<Self> {
        routed.iter().position(|r| r.alias == name).map(|i| Self::routed(i, &routed[i]))
    }
    fn by_path(path: PathBuf, routed: &[Routed]) -> Self {
        match routed.iter().enumerate().find(|(_, r)| same_file(&r.path, &path)) {
            Some((i, r)) => Self::routed(i, r),
            None => Self::file(path),
        }
    }
    fn route<'a>(&self, routed: &'a [Routed]) -> Option<&'a Routed> { self.section.map(|i| &routed[i]) }
    fn same(&self, other: &Self) -> bool {
        match (self.section, other.section) {
            (None, None) => same_file(&self.path, &other.path),
            (a, b) => a == b,
        }
    }
}

/// What `serve` keeps across model loads.
struct Serving {
    /// Complete requests, with their key's place when `--max-per-key` counts it (freed once answered).
    rx: std::sync::Mutex<std::sync::mpsc::Receiver<(TcpStream, anyhow::Result<serve::Request>, usize, Option<serve::Hold>)>>,
    waiting: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    /// Set by SIGTERM.
    stop: &'static std::sync::atomic::AtomicBool,
    addr: String,
    allowed_hosts: Vec<String>,
    keys: std::sync::Arc<std::sync::RwLock<serve::Keys>>,
    usage: Option<std::sync::Mutex<std::fs::File>>,
    max_tokens: usize,
    dir: PathBuf,
    /// The --model, offered beside the models folder.
    /// `--alias`.
    alias: Option<String>,
    model: Option<PathBuf>,
    /// GGUF files outside the models folder that `/api/load` was given as `path`, offered until the server stops.
    extra: std::sync::Arc<std::sync::Mutex<Vec<PathBuf>>>,
    /// `--router`: its models in file order (empty without it).
    routed: std::sync::Arc<Vec<Routed>>,
    /// `--router`: the command line and shared flags, for models without a section.
    base: Engine,
    /// The Hugging Face download running on its own thread, or the last one.
    dl: std::sync::Arc<std::sync::Mutex<hf::Progress>>,
    stats: std::sync::Arc<std::sync::Mutex<serve::Stats>>,
    /// Load options of the last /api/load (`Engine::with`), applied before the next model loads.
    opts: std::sync::Mutex<serde_json::Value>,
    /// `--auto-unload` (or the page's load option): the model is freed after this long without a chat request.
    idle: std::sync::Mutex<Option<Duration>>,
    /// `--slot-save-path`: directory of explicit slot state files; the endpoints answer 501 without it.
    slot_dir: Option<PathBuf>,
    /// Current default runtime state for loaded control vector (`POST /api/cvec` updates it).
    #[cfg(feature = "cvec")]
    cvec_on: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Last loaded control vector metadata (for `GET /api/cvec` and `/api/models` under `--parallel > 1`).
    #[cfg(feature = "cvec")]
    cvec_meta: std::sync::Mutex<Option<serde_json::Value>>,
    /// `--slot-archive-dir`: the automatic conversation archive; the archive routes answer 501 without it.
    archive: Option<ArchiveHandle>,
    /// Bounded asynchronous prompt-cache spill queue beside the archive; `None` without an archive.
    spill: Option<Arc<SpillQueue>>,
    /// `--slot-archive-on-shutdown`: checkpoint every resident slot on a graceful stop, with an admission-only
    /// deadline checked before each save; an admitted save (or the accepted-request drain before it) can overrun it.
    shutdown_checkpoint: Option<Duration>,
    /// `--slot-archive-gc-interval`: the periodic archive GC thread; `None` when the archive or the timer is off.
    /// Dropping it stops and joins the thread, so a graceful stop does not leave it running. Held only for its Drop.
    _gc: Option<GcTimer>,
    /// v1 async archive commits still writing their file or manifest. Automatic checkpoints are v2 segmented saves
    /// whose writer handle is joined by the checkpoint call itself, so this is normally empty; it is still drained
    /// when a serving loop ends (bounded: a wedged disk must not hold shutdown).
    pending: PendingSaves,
    /// The model `--auto-unload` freed (while another loads for a chat request: the model to go back to if that load
    /// fails), and its effective context limit; the next chat waits for the load and is answered once it has loaded.
    asleep: std::sync::Mutex<Option<(ModelTarget, usize)>>,
    parked: std::sync::Mutex<Option<Queued>>,
}

/// A complete request from the queue, with its key's place when `--max-per-key` counts it (freed once answered).
type Queued = (TcpStream, anyhow::Result<serve::Request>, usize, Option<serve::Hold>);

/// Why `Serving::serve` returned.
enum Next {
    /// POST /api/load asked for this model; its connection waits for the outcome.
    Load(ModelTarget, TcpStream),
    /// An authenticated POST /api/unload; the outer loop answers after `serve_model` drops the runner.
    Unload(TcpStream),
    /// `--auto-unload`: no chat request for that long. The caller frees the model.
    Idle,
    /// A chat request came for the model that `--auto-unload` freed, or named another model the server offers; it
    /// waits in `Serving::parked`.
    Wake(ModelTarget),
    /// The listener is gone, or SIGTERM came and the accepted requests are answered.
    Stop,
}

/// A flag that SIGTERM sets (instead of ending the process). Never set on Windows.
fn on_sigterm() -> &'static std::sync::atomic::AtomicBool {
    static STOP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    #[cfg(unix)]
    {
        extern "C" fn h(_: i32) { STOP.store(true, Relaxed); }
        unsafe extern "C" { fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize; }
        // SAFETY: the handler only stores to an atomic, which is async-signal-safe. 15 is SIGTERM on Linux and macOS.
        unsafe { signal(15, h); }
    }
    &STOP
}

impl Serving {
    /// Stop background archive work that must not overlap a shutdown checkpoint: spill admission is closed,
    /// queued spills are cancelled, the active spill writer is drained/cancelled and joined, and the periodic GC
    /// timer is stopped before the checkpoint deadline starts.
    fn stop_archive_background(&self) {
        if let Some(spill) = &self.spill { spill.stop_and_join(); }
        if let Some(gc) = &self._gc { gc.stop_and_join(); }
    }

    /// Answers requests until one asks for a model to be loaded, or until the model is to be freed or loaded again
    /// for `--auto-unload`.
    fn serve(&self, l: Option<&mut Loaded>, e: &Engine) -> Next {
        let next = self.serve_loop(l, e);
        // Every loop end (stop, idle, model switch) happens after the model thread and its request threads: join
        // the automatic archive commits, bounded so a wedged disk cannot hold a restart.
        drain_pending_saves(&self.pending);
        if matches!(next, Next::Stop) {
            // Single-slot shutdown: stop spill/GC before the caller starts the checkpoint deadline.
            self.stop_archive_background();
        } else if let Some(spill) = &self.spill {
            // Idle/unload/model switch: cancel queued spills and drain the active writer before the model drops.
            spill.drain_cancel();
        }
        next
    }

    /// On a graceful stop, save every non-empty resident slot once, most recently used first (docs §8). Called
    /// after the accepted requests drain and before the model is dropped. `recency` is the scheduler's last-freed
    /// tick per slot; the single-slot path passes an empty slice and the order is just the slot number.
    fn checkpoint_on_shutdown<S: ShutdownSlots, L: FnMut(String)>(
        &self, source: &mut S, recency: &[u64], conversations: &[Option<String>], log: L,
    ) {
        let (Some(timeout), Some(archive)) = (self.shutdown_checkpoint, &self.archive) else { return };
        // Nothing exits the process here: drain, checkpoint and summary run to completion. systemd's
        // `TimeoutStopSec` is the hard stop if a save wedges.
        checkpoint_slots_on_shutdown(archive, source, recency, conversations, timeout, log);
    }

    /// One serving loop; [`Serving::serve`] drains the background archive commits after it returns.
    fn serve_loop(&self, mut l: Option<&mut Loaded>, e: &Engine) -> Next {
        if l.is_some() { *self.asleep.lock().unwrap() = None; }
        if let Some(l) = l.as_deref_mut() && matches!(&l.r, Runner::Gpu(g) if g.slots() > 1) { return self.serve_slots(l, e); }
        let rx = self.rx.lock().unwrap();
        let mut last = Instant::now();
        loop {
            if let Some(l) = l.as_deref_mut() && let Runner::Gpu(g) = &mut l.r { g.poll_spill_completions(); }
            // The chat that asked for the freed model comes first.
            let parked = self.parked.lock().unwrap().take();
            let (c, q, i, hold) = match parked.map_or_else(|| rx.recv_timeout(Duration::from_millis(200)), Ok) {
                Ok(x) => x,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) if self.stopped() => { say!("stopped"); return Next::Stop }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) if l.is_some() && self.idle.lock().unwrap().is_some_and(|d| last.elapsed() >= d) => return Next::Idle,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return Next::Stop,
            };
            let chat = self.wants_model(&q);
            // The model the request names, else the one `--auto-unload` freed.
            if chat && let Some(p) = self.other(&q, l.as_deref().map(|l| &l.target)).or_else(|| {
                self.asleep.lock().unwrap().as_ref().filter(|_| l.is_none()).map(|(t, _)| t.clone())
            }) {
                *self.parked.lock().unwrap() = Some((c, q, i, hold));
                return Next::Wake(p);
            }
            let mut next = None;
            let res = handle(c, q, l.as_deref_mut(), e, self, i, &mut next);
            self.waiting.fetch_sub(1, Relaxed);
            if chat { last = Instant::now(); }
            if let Err(e) = res { say!("request {i}: {e:#}"); serve::exit_if_gpu_dead(&e); }
            if let Some(action) = next { return match action { Action::Load(p, w) => Next::Load(p, w), Action::Unload(w) => Next::Unload(w) }; }
        }
    }
    /// `--auto-unload` freed `model` (or its load failed after that). It stays in the stats and so in the model list,
    /// as a chat request loads it again.
    fn sleep(&self, model: ModelTarget, ctx: usize) {
        let mut st = self.stats.lock().unwrap();
        st.unload(None);
        (st.model, st.file, st.unloaded, st.ctx) = (Some(self.name(&model)), stem(&model.path), true, ctx);
        *self.asleep.lock().unwrap() = Some((model, ctx));
    }
    /// A request for the model that `handle` does not refuse for its Host, key or content type. Only these count as
    /// use for `--auto-unload` and load the freed model again: the page, the stats and the model list do not.
    fn wants_model(&self, q: &anyhow::Result<serve::Request>) -> bool {
        let Ok(r) = q else { return false };
        let keys = self.keys.read().unwrap();
        r.method == "POST" && r.json && matches!(r.path.split('?').next(), Some("/v1/chat/completions" | "/v1/messages" | "/v1/messages/count_tokens" | "/apply-template"))
            && (keys.any() || serve::host_ok(&r.host, &self.addr, &self.allowed_hosts)) && keys.who(&r.auth).is_some()
    }
    /// SIGTERM came and the requests accepted before it are answered: `serve` returns None, so the expert profile
    /// is saved and the server exits.
    fn stopped(&self) -> bool { self.stop.load(Relaxed) && self.waiting.load(Relaxed) == 0 }
    fn engine_for<'a>(&'a self, target: &ModelTarget, e: &'a Engine) -> &'a Engine {
        if self.routed.is_empty() { e } else { target.route(&self.routed).map_or(&self.base, |r| &r.engine) }
    }
    /// The model's name in the listing and replies.
    fn name(&self, target: &ModelTarget) -> String {
        target.route(&self.routed).map(|r| r.alias.clone()).or_else(|| self.alias.clone()).unwrap_or_else(|| stem(&target.path))
    }
    fn models(&self) -> Vec<(String, ModelTarget, u64)> { offered(&self.dir, self.model.as_ref(), &self.extra.lock().unwrap(), &self.routed) }
    /// The model a chat request names when it is not `loaded` and the server offers it (by file name, as
    /// `/v1/models` lists it, or by its name in the page's list): the server loads it for the request, as the page's
    /// model switch does. Only an admin key may (customer keys may not load models), and a name that no offered
    /// model has is answered by the loaded model.
    fn other(&self, q: &anyhow::Result<serve::Request>, loaded: Option<&ModelTarget>) -> Option<ModelTarget> {
        #[derive(serde::Deserialize)]
        struct Named { model: Option<String> }
        let Ok(r) = q else { return None };
        if !self.wants_model(q) || !self.keys.read().unwrap().who(&r.auth).is_some_and(|w| w.admin) { return None; }
        let want = serde_json::from_slice::<Named>(&r.body).ok()?.model?;
        Self::other_model(&want, loaded.map(|p| (p, self.name(p))), &self.routed, || self.models())
    }
    /// The model named `want` that is not `loaded` (the loaded model's file and name), else None. A `--router`
    /// section's name comes first, even before the loaded model's file name; `models`, the offered models, are only
    /// read when no section has the name and the loaded model does not either.
    fn other_model(want: &str, loaded: Option<(&ModelTarget, String)>, routed: &[Routed],
                   models: impl FnOnce() -> Vec<(String, ModelTarget, u64)>) -> Option<ModelTarget> {
        let not_loaded = |t: &ModelTarget| loaded.as_ref().is_none_or(|(l, _)| !t.same(l));
        if let Some(target) = ModelTarget::by_alias(want, routed) {
            return not_loaded(&target).then_some(target);
        }
        // Before the folders are read: most requests name the loaded model.
        // The file name with a split model's shard number still names it, as `/v1/models` listed it up to v1.5.1.
        let named = |p: &Path| want == stem(p) || p.file_stem().and_then(|n| n.to_str()) == Some(want);
        if loaded.as_ref().is_some_and(|(p, name)| want == name || named(&p.path)) { return None; }
        // ponytail: two files with one name in different folders: the first of the list is meant.
        models().into_iter().find(|(id, t, _)| named(&t.path) || want == id).map(|m| m.1).filter(not_loaded)
    }

    /// Adds a GGUF file from anywhere on this computer to the list (`/api/load` with `path`). Only the file's
    /// first four bytes are read, so the route tells a caller no more than whether a path is a GGUF file.
    fn add(&self, p: &Path) -> anyhow::Result<()> {
        gguf_file(p)?;
        let mut x = self.extra.lock().unwrap();
        if !x.iter().any(|q| same_file(q, p)) { x.push(p.to_path_buf()); }
        Ok(())
    }
}

/// The archive handle shared by the serving loop, the scheduler and the explicit routes.
type ArchiveHandle = std::sync::Arc<std::sync::Mutex<Archive>>;

/// `SegmentSink` wrapper for the automatic multi-slot checkpoint: the final acknowledgement wait is deferred to
/// `AsyncSegmentedSave::join`, where the scheduler can service other slots instead of idling. All payload/ownership
/// behaviour is the channel sink's; only the wait location changes. The single-slot, shutdown and explicit paths
/// keep the ordinary blocking sink (see [`checkpoint_slot`] and [`checkpoint_slot_sync`]).
struct DeferredFinishSink<'a> {
    inner: &'a mut ChannelSegmentSink,
}

impl SegmentSink for DeferredFinishSink<'_> {
    fn begin(&mut self, tokens: &[u32], owner: u64, fingerprint: u64, rope_offset: i32) -> anyhow::Result<()> {
        self.inner.begin(tokens, owner, fingerprint, rope_offset)
    }
    fn put(&mut self, parent: Option<&str>, tokens: &[u32], payload: &[u8]) -> anyhow::Result<String> {
        self.inner.put(parent, tokens, payload)
    }
    fn state(&mut self, tokens: &[u32], payload: &[u8]) -> anyhow::Result<()> {
        self.inner.state(tokens, payload)
    }
    fn finish(&mut self) -> anyhow::Result<()> {
        self.inner.finish_deferred()
    }
}

/// How the model thread spends the final commit acknowledgement when it has other decode slots to service.
/// Production uses [`CommitWaitPolicy::Cooperative`]; the other variants exist for the issue #53 A/B harness.
#[allow(dead_code)] // Park / Bounded / Spin are constructed by the ignored A/B harness under `cfg(test)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CommitWaitPolicy {
    /// Call the scheduler yield hook until the writer exits. In the scheduler path the hook blocks in a bounded
    /// `recv_timeout` while other slots have decode work, so this is not a busy-wait; callers with no other slot
    /// pass no hook at all and block in `join` instead. No `yield_now` (it added jitter to the decode gaps).
    Cooperative,
    /// As `Cooperative`, plus a short park between hooks; used by the A/B harness when a hook may have no work.
    Park(std::time::Duration),
    /// Service at most `n` yield hooks, then block in `join` (bounds the useful work done during one commit).
    Bounded(usize),
    /// Measurement-only reproduction of the first candidate (yield hook plus `yield_now`, a busy spin).
    Spin,
}

/// Join a deferred segmented commit, doing useful decode work in `between` while the writer commits.
///
/// The commit result is authoritative: a yield-hook error is logged and never returned as a save failure, because
/// that would run the v1 fallback after a v2 entry was already committed. This helper is only called when another
/// slot actually has decode work; otherwise the caller uses the blocking sink and a plain `join`.
fn join_deferred_commit<F>(
    writer: slot_archive::AsyncSegmentedSave,
    g: &mut GpuModel<'_>,
    between: &mut F,
    policy: CommitWaitPolicy,
) -> anyhow::Result<ArchiveEntry>
where F: FnMut(&mut GpuModel<'_>) -> anyhow::Result<()> {
    let mut yield_err = None;
    let mut polls = 0usize;
    while !writer.is_finished() {
        if let CommitWaitPolicy::Bounded(max) = policy {
            if polls >= max { break; }
        }
        if let Err(err) = between(g) {
            yield_err = Some(err);
            break;
        }
        polls += 1;
        match policy {
            CommitWaitPolicy::Spin => std::thread::yield_now(),
            CommitWaitPolicy::Park(d) => std::thread::sleep(d),
            _ => {}
        }
    }
    let entry = writer.join();
    if let Some(err) = &yield_err {
        say!("archive: scheduler yield hook failed during commit ({err:#}); kept the commit result");
    }
    match (entry, yield_err) {
        (Ok(e), _) => Ok(e),
        (Err(e), None) => Err(e),
        (Err(e), Some(y)) => Err(anyhow::anyhow!("commit failed: {e:#}; yield hook also failed: {y:#}")),
    }
}

/// Background archive commits started by the v1 async save path, shared by the serving loop, the scheduler and the
/// single-slot path (docs/SLOT-ARCHIVE-PHASE2.md §5.2). Automatic v2 checkpoints now use the async segmented writer
/// and join its handle in the checkpoint call, so this list is normally empty; the drain stays for the v1 async API
/// and its tests.
type PendingSaves = std::sync::Arc<std::sync::Mutex<Vec<std::thread::JoinHandle<()>>>>;

/// How long shutdown waits for in-flight automatic commits. The writer may still be copying a multi-GB file to a
/// slow disk; a restart must not hang on it, so the rest are logged and left to finish (or die) with the process.
const PENDING_SAVE_JOIN: Duration = Duration::from_secs(10);

/// Wait for the background commits taken by the v1 async save path, but never longer than `timeout`.
fn drain_pending_saves_within(pending: &PendingSaves, timeout: Duration) {
    let handles: Vec<_> = std::mem::take(&mut *pending.lock().unwrap_or_else(|p| p.into_inner()));
    let n = handles.len();
    if n == 0 { return; }
    let (tx, rx) = std::sync::mpsc::channel();
    // Join on a helper thread so a wedged disk cannot hold the serving loop: `recv_timeout` is the bound.
    std::thread::spawn(move || {
        for h in handles { let _ = h.join(); }
        let _ = tx.send(());
    });
    if rx.recv_timeout(timeout).is_err() {
        say!("archive: {n} background save(s) still writing at shutdown; not waiting further");
    }
}

/// [`drain_pending_saves_within`] with the server's bounded shutdown wait.
fn drain_pending_saves(pending: &PendingSaves) { drain_pending_saves_within(pending, PENDING_SAVE_JOIN); }

/// `--slot-archive-gc-interval`: a background loop that runs [`Archive::gc`] at the interval while the archive is
/// enabled. It takes the archive lock only for the GC call, never touches the model, and polls a stop flag between
/// short sleeps so a graceful stop does not wait for the next interval. Dropping the timer stops it and waits a
/// bounded time for a GC already running (a wedged disk must not hold shutdown).
struct GcTimer {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    handle: std::sync::Mutex<Option<std::thread::JoinHandle<()>>>,
}

/// How long shutdown waits for a periodic GC already running before leaving it to the process exit.
const GC_JOIN: Duration = Duration::from_secs(2);

impl GcTimer {
    fn start(archive: ArchiveHandle, interval: Duration) -> GcTimer {
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = stop.clone();
        let handle = std::thread::Builder::new().name("slot-archive-gc".into()).spawn(move || {
            let poll = Duration::from_millis(100).min(interval);
            loop {
                // Sleep the interval in poll-sized pieces, stopping early on shutdown.
                let mut left = interval;
                while !left.is_zero() && !flag.load(Relaxed) {
                    let d = left.min(poll);
                    std::thread::sleep(d);
                    left = left.saturating_sub(d);
                }
                if flag.load(Relaxed) { break; }
                let res = match archive.lock() {
                    Ok(mut a) => a.gc(),
                    Err(_) => Err(anyhow::anyhow!("slot archive lock poisoned")),
                };
                match res {
                    Ok(r) => say!("archive: periodic gc: {} evicted, {} expired, {} bytes freed", r.evicted, r.expired, r.freed_bytes),
                    Err(e) => say!("archive: periodic gc: {e:#}"),
                }
            }
        }).expect("spawn the slot-archive GC thread");
        GcTimer { stop, handle: std::sync::Mutex::new(Some(handle)) }
    }

    /// Stop the periodic GC and wait (bounded) for a running pass before a shutdown checkpoint starts.
    fn stop_and_join(&self) {
        self.stop.store(true, Relaxed);
        let Some(h) = self.handle.lock().unwrap_or_else(|p| p.into_inner()).take() else { return };
        let deadline = Instant::now() + GC_JOIN;
        while !h.is_finished() && Instant::now() < deadline { std::thread::sleep(Duration::from_millis(20)); }
        if h.is_finished() { let _ = h.join(); }
        else { say!("archive: periodic gc still running at shutdown; not waiting further"); }
    }
}

impl Drop for GcTimer {
    fn drop(&mut self) { self.stop_and_join(); }
}

/// Fixed internal bounds of the asynchronous prompt-cache spill queue: at most this many outstanding jobs
/// (reserved, queued, active or completed-unpolled) and this many payload bytes in total.
const SPILL_QUEUE_MAX_JOBS: usize = 4;
const SPILL_QUEUE_MAX_BYTES: usize = 4 << 30;

#[derive(Default)]
struct SpillQueueState {
    next_id: u64,
    /// Payload bytes held per outstanding job id (from reserve until poll/release).
    credits: BTreeMap<u64, usize>,
    used_bytes: usize,
    /// Reservations not yet submitted: job id -> reserved bytes.
    reservations: BTreeMap<u64, usize>,
    queue: std::collections::VecDeque<SpillJobEntry>,
    results: std::collections::VecDeque<SpillCompletion>,
    active_job: Option<u64>,
    stopped: bool,
}

struct SpillJobEntry {
    job_id: u64,
    job: ParkedSpillJob,
}

struct SpillQueueInner {
    archive: ArchiveHandle,
    max_jobs: usize,
    max_bytes: usize,
    state: std::sync::Mutex<SpillQueueState>,
    cv: std::sync::Condvar,
    cancel_active: std::sync::atomic::AtomicBool,
    /// Serializes a worker starting a spill writer against the shutdown/model-loop cutoff, so no writer is
    /// created after `stop`/`drain_cancel` sets the cutoff flag. Never taken by reserve/try_submit.
    start_gate: std::sync::Mutex<()>,
    #[cfg(test)]
    before_start: std::sync::Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    #[cfg(test)]
    after_start: std::sync::Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
}

/// Bounded asynchronous spill queue + single writer worker. Model/request threads only take its short state
/// mutex and never wait for disk or the archive writer; the worker owns the archive writer and host-only
/// serialization. Credits stay charged until the model thread polls the completion, so the queue and result list
/// are both bounded by `max_jobs`/`max_bytes`.
struct SpillQueue {
    inner: Arc<SpillQueueInner>,
    worker: std::sync::Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl SpillQueue {
    fn start(archive: ArchiveHandle) -> Arc<SpillQueue> {
        Self::start_with_limits(archive, SPILL_QUEUE_MAX_JOBS, SPILL_QUEUE_MAX_BYTES)
    }

    fn start_with_limits(archive: ArchiveHandle, max_jobs: usize, max_bytes: usize) -> Arc<SpillQueue> {
        let inner = Arc::new(SpillQueueInner {
            archive,
            max_jobs: max_jobs.max(1),
            max_bytes,
            state: std::sync::Mutex::new(SpillQueueState::default()),
            cv: std::sync::Condvar::new(),
            cancel_active: std::sync::atomic::AtomicBool::new(false),
            start_gate: std::sync::Mutex::new(()),
            #[cfg(test)]
            before_start: std::sync::Mutex::new(None),
            #[cfg(test)]
            after_start: std::sync::Mutex::new(None),
        });
        let worker_inner = Arc::clone(&inner);
        let handle = std::thread::Builder::new()
            .name("parked-spill".into())
            .spawn(move || spill_worker(worker_inner))
            .expect("spawn the parked-cache spill worker");
        Arc::new(SpillQueue { inner, worker: std::sync::Mutex::new(Some(handle)) })
    }

    #[cfg(test)]
    fn start_with_hooks(
        archive: ArchiveHandle, max_jobs: usize, max_bytes: usize,
        before_start: Option<Arc<dyn Fn() + Send + Sync>>,
        after_start: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Arc<SpillQueue> {
        let q = Self::start_with_limits(archive, max_jobs, max_bytes);
        *q.inner.before_start.lock().unwrap() = before_start;
        *q.inner.after_start.lock().unwrap() = after_start;
        q
    }

    fn join_worker(&self) {
        let Some(handle) = self.worker.lock().unwrap_or_else(|p| p.into_inner()).take() else { return };
        if handle.join().is_err() { say!("park spill: worker thread panicked"); }
    }

    fn stop_impl(&self) {
        let _gate = self.inner.start_gate.lock().unwrap_or_else(|p| p.into_inner());
        let mut st = self.inner.state.lock().unwrap_or_else(|p| p.into_inner());
        if !st.stopped {
            st.stopped = true;
            self.inner.cancel_active.store(true, Relaxed);
            spill_cancel_queued(&mut st, "spill cancelled at shutdown");
        }
        self.inner.cv.notify_all();
    }

    /// Permanently stop admission, cancel queued work, cancel/drain the active spill and join its writer.
    fn stop_and_join(&self) {
        self.stop_impl();
        self.join_worker();
    }

    /// Cancel queued jobs and the active spill, wait for the worker to finish cleanup, then release the completions
    /// so the queue can be reused by the next loaded model. Used when a serving loop ends without process stop.
    fn drain_cancel(&self) {
        {
            let _gate = self.inner.start_gate.lock().unwrap_or_else(|p| p.into_inner());
            let mut st = self.inner.state.lock().unwrap_or_else(|p| p.into_inner());
            spill_cancel_queued(&mut st, "spill cancelled at model loop end");
            self.inner.cancel_active.store(true, Relaxed);
            self.inner.cv.notify_all();
        }
        {
            let mut st = self.inner.state.lock().unwrap_or_else(|p| p.into_inner());
            while st.active_job.is_some() {
                st = self.inner.cv.wait(st).unwrap_or_else(|p| p.into_inner());
            }
            self.inner.cancel_active.store(false, Relaxed);
        }
        let _ = self.poll_completions();
    }

    #[cfg(test)]
    fn outstanding(&self) -> (usize, usize, usize, usize) {
        let st = self.inner.state.lock().unwrap_or_else(|p| p.into_inner());
        (st.credits.len(), st.used_bytes, st.queue.len(), st.results.len())
    }
}

impl Drop for SpillQueue {
    fn drop(&mut self) {
        self.stop_and_join();
    }
}

fn spill_cancel_queued(st: &mut SpillQueueState, reason: &str) {
    while let Some(entry) = st.queue.pop_front() {
        st.results.push_back(SpillCompletion {
            job_id: entry.job_id,
            handle: entry.job.handle(),
            ok: false,
            error: Some(reason.to_string()),
        });
    }
    let reservations: Vec<u64> = st.reservations.keys().copied().collect();
    for id in reservations {
        st.reservations.remove(&id);
        if let Some(bytes) = st.credits.remove(&id) {
            st.used_bytes = st.used_bytes.saturating_sub(bytes);
        }
    }
}

impl ParkedSpillSink for SpillQueue {
    fn accepting(&self) -> bool {
        let st = self.inner.state.lock().unwrap_or_else(|p| p.into_inner());
        !st.stopped
    }

    fn reserve(&self, bytes: usize) -> Option<u64> {
        let mut st = self.inner.state.lock().unwrap_or_else(|p| p.into_inner());
        if st.stopped || st.credits.len() >= self.inner.max_jobs
            || st.used_bytes.saturating_add(bytes) > self.inner.max_bytes
        {
            return None;
        }
        let id = st.next_id;
        st.next_id = st.next_id.wrapping_add(1);
        st.credits.insert(id, bytes);
        st.reservations.insert(id, bytes);
        st.used_bytes = st.used_bytes.saturating_add(bytes);
        Some(id)
    }

    fn release(&self, reservation: u64) {
        let mut st = self.inner.state.lock().unwrap_or_else(|p| p.into_inner());
        st.reservations.remove(&reservation);
        if let Some(bytes) = st.credits.remove(&reservation) {
            st.used_bytes = st.used_bytes.saturating_sub(bytes);
        }
    }

    fn try_submit(&self, job: ParkedSpillJob, reservation: u64) -> bool {
        let mut st = self.inner.state.lock().unwrap_or_else(|p| p.into_inner());
        let ok = !st.stopped && st.reservations.get(&reservation).copied() == Some(job.bytes());
        if !ok {
            st.reservations.remove(&reservation);
            if let Some(bytes) = st.credits.remove(&reservation) {
                st.used_bytes = st.used_bytes.saturating_sub(bytes);
            }
            return false;
        }
        st.reservations.remove(&reservation);
        st.queue.push_back(SpillJobEntry { job_id: reservation, job });
        self.inner.cv.notify_one();
        true
    }

    fn poll_completions(&self) -> Vec<SpillCompletion> {
        let mut st = self.inner.state.lock().unwrap_or_else(|p| p.into_inner());
        let results: Vec<_> = st.results.drain(..).collect();
        for c in &results {
            if let Some(bytes) = st.credits.remove(&c.job_id) {
                st.used_bytes = st.used_bytes.saturating_sub(bytes);
            }
        }
        results
    }

    fn lease_exact(&self, owner: u64, conversation: Option<&str>, tokens: &[u32], fingerprint: u64)
        -> Option<(ArchiveEntry, Lease)>
    {
        let mut a = match self.inner.archive.lock() { Ok(a) => a, Err(_) => { crate::say!("archive: exact preservation lookup: lock poisoned"); return None; } };
        match a.lookup_exact_leased_conv(owner, conversation, tokens, fingerprint) {
            Ok(hit) => hit,
            Err(e) => { a.note_failure(); crate::say!("archive: exact preservation lookup: {e:#}"); None }
        }
    }

    fn stop(&self) {
        self.stop_impl();
    }
}

fn spill_worker(inner: Arc<SpillQueueInner>) {
    loop {
        let entry = {
            let mut st = inner.state.lock().unwrap_or_else(|p| p.into_inner());
            loop {
                if let Some(entry) = st.queue.pop_front() {
                    st.active_job = Some(entry.job_id);
                    inner.cv.notify_all();
                    break Some(entry);
                }
                if st.stopped { break None; }
                st = inner.cv.wait(st).unwrap_or_else(|p| p.into_inner());
            }
        };
        let Some(entry) = entry else { break };
        #[cfg(test)]
        {
            let hook = inner.before_start.lock().unwrap().clone();
            if let Some(h) = hook { h(); }
        }
        // Hold `start_gate` across the cutoff check and writer creation: `stop`/`drain_cancel` acquire the same
        // gate before setting the cutoff flag, so a writer can never be started after the cutoff linearizes.
        let gate = inner.start_gate.lock().unwrap_or_else(|p| p.into_inner());
        let cancelled_before_start = inner.cancel_active.load(Relaxed)
            || inner.state.lock().unwrap_or_else(|p| p.into_inner()).stopped;
        let started = if cancelled_before_start {
            Err(anyhow::anyhow!("spill cancelled before start"))
        } else {
            start_spill_writer(&inner.archive, &entry.job)
        };
        drop(gate);
        #[cfg(test)]
        if started.is_ok() {
            let hook = inner.after_start.lock().unwrap().clone();
            if let Some(h) = hook { h(); }
        }
        let outcome = match started {
            Ok((sink, writer)) => finish_spill_writer(&entry.job, sink, writer, &inner.cancel_active),
            Err(e) => Err(e),
        };
        let completion = match outcome {
            Ok(()) => SpillCompletion { job_id: entry.job_id, handle: entry.job.handle(), ok: true, error: None },
            Err(e) => {
                let msg = format!("{e:#}");
                say!("park spill: state {} not archived: {msg}", entry.job.handle().map_or_else(|| "oversized".to_string(), |h| h.to_string()));
                SpillCompletion { job_id: entry.job_id, handle: entry.job.handle(), ok: false, error: Some(msg) }
            }
        };
        let stopped = {
            let mut st = inner.state.lock().unwrap_or_else(|p| p.into_inner());
            st.active_job = None;
            st.results.push_back(completion);
            inner.cv.notify_all();
            st.stopped
        };
        if stopped && inner.state.lock().unwrap_or_else(|p| p.into_inner()).queue.is_empty() {
            break;
        }
    }
}

fn start_spill_writer(archive: &ArchiveHandle, job: &ParkedSpillJob)
    -> anyhow::Result<(ChannelSegmentSink, slot_archive::AsyncSegmentedSave)>
{
    let bound = job.archive_upper_bound()?;
    slot_archive::start_async_segmented_spill_save(
        archive.clone(), job.owner(), job.conversation(), "spill",
        job.tokens(), job.fingerprint(), job.rope_offset(), bound,
    )
}

fn finish_spill_writer(job: &ParkedSpillJob, mut sink: ChannelSegmentSink,
                       writer: slot_archive::AsyncSegmentedSave,
                       cancel: &std::sync::atomic::AtomicBool) -> anyhow::Result<()> {
    let cancelled = || cancel.load(Relaxed);
    let written = write_parked_spill(job, &mut sink, &cancelled);
    drop(sink);
    let joined = writer.join();
    match (written, joined) {
        (Ok(()), Ok(entry)) => {
            say!("park spill: archived parked state {} n={} bytes={} format=2",
                job.handle().map_or_else(|| "oversized".to_string(), |h| h.to_string()), entry.n_tokens, entry.bytes);
            Ok(())
        }
        (Err(e), _) => Err(e),
        (Ok(()), Err(e)) => Err(e),
    }
}

/// Parse a `--slot-archive-ttl` duration into milliseconds. A plain number means seconds; `d`, `h`, `m` and `s`
/// are the units, and `0` disables the TTL. Fractions are refused rather than silently rounded.
fn parse_ttl(s: &str) -> anyhow::Result<u64> {
    let t = s.trim();
    anyhow::ensure!(!t.is_empty(), "empty duration: use a number with an optional d, h, m or s unit");
    let (digits, unit) = match t.find(|c: char| !c.is_ascii_digit()) {
        Some(i) => t.split_at(i),
        None => (t, ""),
    };
    anyhow::ensure!(!digits.is_empty(), "missing number in {t:?}: use a number with an optional d, h, m or s unit");
    let n: u64 = digits.parse().with_context(|| format!("{digits:?} is not a whole number of units"))?;
    let per_unit = match unit.to_ascii_lowercase().as_str() {
        "" | "s" => 1_000,
        "m" => 60_000,
        "h" => 3_600_000,
        "d" => 86_400_000,
        other => anyhow::bail!("unknown unit {other:?}: use d, h, m or s"),
    };
    n.checked_mul(per_unit).context("duration is too large")
}

/// One successful checkpoint's metadata, for the explicit `action=checkpoint` answer.
struct CheckpointInfo { id: String, n_saved: usize, n_written: u64, save_ms: f64 }

/// Whether a continuation is too short to archive under `--slot-archive-min-delta`. `longest` is the token count
/// of the longest archived prefix. An exact duplicate (`longest == n_tokens`) is never "small": it is touched by
/// `save_segmented` and never rewritten, even when `min_delta` is larger than zero.
fn below_min_delta(n_tokens: usize, longest: Option<usize>, min_delta: usize) -> bool {
    longest.is_some_and(|n| n < n_tokens && n_tokens - n < min_delta)
}

/// The no-op yield used by the blocking sink: no other slot is being serviced, so the model thread waits for the
/// commit in `finish()` and then joins a writer that has already exited. There is no spin in this path.
fn no_yield(_: &mut GpuModel<'_>) -> anyhow::Result<()> { Ok(()) }

/// Save the idle slot `slot` to the archive, if policy allows it. One place for the automatic divergence and
/// eviction triggers (docs/SLOT-ARCHIVE-PHASE2.md §5). `target` is the slot the caller is about to use: the model
/// cursor is left there, never on a victim. A failure is returned for the caller to log; it never fails a chat.
///
/// New entries are v2 format-2 segmented entries written by [`slot_archive::start_async_segmented_save`]: the model
/// thread only performs the GPU→host copies ([`GpuModel::save_segmented_to`]) while a writer thread owns the archive
/// mutex, the segment/state files and the manifest commit. Joining the writer here blocks the model thread until
/// that commit finishes (segment disk work still overlaps the copies), but no archive lock is held around a GPU copy.
/// The save writes the live state and does not change the slot's prompt-cache snapshot or its marker.
///
/// This is the no-scheduler form used by single-slot saves, shutdown and the sync route: the ordinary blocking sink
/// waits for the commit acknowledgement in `finish()`. Only scheduler callers with another slot to service pass a
/// yield hook ([`checkpoint_slot_yielding`]), and only those use the deferred sink.
fn checkpoint_slot(archive: &ArchiveHandle, g: &mut GpuModel, slot: usize, target: usize, reason: &str,
                   busy: bool, conversation: Option<&str>) -> anyhow::Result<Option<CheckpointInfo>> {
    checkpoint_slot_yielding::<fn(&mut GpuModel<'_>) -> anyhow::Result<()>>(
        archive, g, slot, target, reason, busy, false, conversation, None,
    )
}

/// [`checkpoint_slot`] with `force` (the shutdown checkpoint ignores `--slot-archive-min-delta`) and the optional
/// scheduler yield. `between` is `Some` only when another slot is decoding; then the commit acknowledgement is
/// deferred and the yield hook services that slot while the writer commits. Otherwise the blocking sink is used.
/// `--slot-archive-min-tokens` is still enforced by the archive's `begin_segmented`.
#[allow(clippy::too_many_arguments)]
fn checkpoint_slot_yielding<F>(archive: &ArchiveHandle, g: &mut GpuModel, slot: usize, target: usize, reason: &str,
                               busy: bool, force: bool, conversation: Option<&str>, between: Option<&mut F>)
    -> anyhow::Result<Option<CheckpointInfo>>
where F: FnMut(&mut GpuModel<'_>) -> anyhow::Result<()> {
    if busy || slot >= g.slots() { return Ok(None); }
    let tokens = g.slot_tokens(slot).to_vec();
    if tokens.is_empty() { return Ok(None); }
    // A partial state (mid-prefill/decode) or an image prompt (M-RoPE offset) is not a plain text prefix.
    if g.slot_pos(slot) != tokens.len() || g.slot_shifted(slot) { return Ok(None); }
    // The conversation's owner, not the request that triggered the eviction.
    let owner = g.slot_owner(slot);
    let fp = g.slot_fingerprint();
    // Only the cheap policy lookups take the archive lock; the writer thread takes it for the save itself.
    let (min_delta, longest) = {
        let a = match archive.lock() { Ok(a) => a, Err(_) => anyhow::bail!("slot archive lock poisoned") };
        if tokens.len() < a.config().min_tokens {
            return Ok(None);
        }
        // A continuation that grew less than `min_delta` past the longest archived prefix is not worth a new entry.
        // An exact duplicate is still touched (not rewritten) by the writer, so it bypasses this check.
        let longest = a.longest_prefix_conv(owner, conversation, &tokens, fp).map(|e| e.n_tokens);
        (a.config().min_delta, longest)
    };
    if !force && below_min_delta(tokens.len(), longest, min_delta) {
        if g.current_slot() != target { g.use_slot(target); }
        return Ok(None);
    }
    let exact = longest == Some(tokens.len());
    // The scope recorded for the slot is authoritative for the state we write; the writer persists it in the
    // entry id, the manifest row and the STRSTATE header so a scoped request can restore its own checkpoint.
    let (mut sink, writer) = match slot_archive::start_async_segmented_save_conv(
        archive.clone(), owner, conversation, reason,
    ) {
        Ok(x) => x,
        Err(e) => {
            if let Ok(mut a) = archive.lock() { a.note_failure(); }
            return Err(e);
        }
    };
    let t = Instant::now();
    // Drop the sink before joining: on an early error its Drop aborts the writer, which then ends its thread.
    // No scheduler (single slot / shutdown): the ordinary sink waits in `finish()` and `join` is only thread exit.
    // With a scheduler: defer the acknowledgement and service the other decoding slots until the writer commits.
    let entry = match between {
        None => {
            let saved = g.save_segmented_to(slot, owner, &mut sink, &mut no_yield);
            drop(sink);
            match saved {
                Ok(()) => writer.join(),
                Err(e) => {
                    // The sink only carries the writer error as text. Inspect the authoritative join result so a
                    // recoverable segment conflict is typed; every other outcome keeps the model-side cause.
                    Err(automatic_checkpoint_error(e, writer.join().err()))
                }
            }
        }
        Some(between) => {
            let saved = {
                let mut deferred = DeferredFinishSink { inner: &mut sink };
                g.save_segmented_to(slot, owner, &mut deferred, between)
            };
            drop(sink);
            match saved {
                Ok(()) => join_deferred_commit(writer, g, between, CommitWaitPolicy::Cooperative),
                Err(e) => Err(automatic_checkpoint_error(e, writer.join().err())),
            }
        }
    };
    if g.current_slot() != target { g.use_slot(target); }
    match entry {
        Ok(e) => {
            let save_ms = t.elapsed().as_secs_f64() * 1e3;
            // An exact duplicate is touched, not rewritten, so it wrote no bytes. A stale exact row, or an exact v1
            // row upgraded to v2, which the core repaired (rare) is the exception; its bytes are not counted here.
            let n_written = if exact { 0 } else { e.bytes };
            say!("archive: saved slot {slot} reason={reason} n={} bytes={n_written} ms={save_ms:.1} format=2", tokens.len());
            Ok(Some(CheckpointInfo { id: e.id, n_saved: tokens.len(), n_written, save_ms }))
        }
        Err(e) => route_v2_failure_to_v1(archive, slot, "save", e, || {
            // The v2 segment id is derived from the token prefix, not the KV bytes. Only a validated different
            // KV payload for an already-stored segment is recoverable: keep the checkpoint as a v1 snapshot.
            let result = checkpoint_slot_v1(archive, g, slot, target, tokens.len(), owner, fp, reason, conversation);
            if let Ok(Some(info)) = &result {
                say!("archive: saved slot {slot} reason={reason} n={} bytes={} ms={:.1} format=1 (fallback)",
                    info.n_saved, info.n_written, info.save_ms);
            }
            result
        }),
    }
}

/// Whether a v2 save error may be retried as a v1 full snapshot. Only a fully validated existing-segment payload
/// mismatch qualifies: capacity/quota, journal/commit, I/O, lease/lock and GPU/writer failures keep their original
/// error and are never retried.
fn allows_v1_fallback(err: &anyhow::Error) -> bool {
    rusting_strata::slot_segments::is_segment_conflict(err)
}

/// Shared tail of the automatic (`checkpoint_slot_yielding`) and explicit (`checkpoint_slot_sync`) checkpoint
/// paths. `fallback` is the v1 writer the caller supplies; it runs exactly once, and only for a typed segment
/// conflict. Every other failure keeps its original cause and a single failure count. Routing both entry points
/// through this seam makes the gate testable without a GPU.
fn route_v2_failure_to_v1<F>(
    archive: &ArchiveHandle,
    slot: usize,
    path_label: &str,
    err: anyhow::Error,
    fallback: F,
) -> anyhow::Result<Option<CheckpointInfo>>
where
    F: FnOnce() -> anyhow::Result<Option<CheckpointInfo>>,
{
    if let Ok(mut a) = archive.lock() { a.note_failure(); }
    if !allows_v1_fallback(&err) {
        return Err(err);
    }
    say!("archive: v2 {path_label} for slot {slot} hit a segment content conflict ({err:#}); falling back to a v1 snapshot");
    match fallback() {
        Ok(result) => Ok(result),
        Err(fb) => {
            if let Ok(mut a) = archive.lock() { a.note_failure(); }
            Err(anyhow::anyhow!("v2 {path_label} failed: {err:#}; v1 fallback failed: {fb:#}"))
        }
    }
}

/// Reconcile a model-side save failure with the writer's authoritative result. The sink only carries the writer's
/// error as text, so the typed conflict can be recovered from `join()` alone; on every other outcome the model-side
/// cause is returned unchanged.
fn automatic_checkpoint_error(
    model_err: anyhow::Error,
    writer_err: Option<anyhow::Error>,
) -> anyhow::Error {
    match writer_err {
        Some(we) if allows_v1_fallback(&we) => we,
        _ => model_err,
    }
}

/// A v1 full-snapshot checkpoint, used if the v2 segmented save fails (for example a segment-id collision after a
/// nondeterministic KV recomputation). Keeps the checkpoint instead of dropping it; v1 entries are still restorable.
fn checkpoint_slot_v1(archive: &ArchiveHandle, g: &mut GpuModel, slot: usize, target: usize,
                      _n_tokens: usize, owner: u64, fingerprint: u64, reason: &str, conversation: Option<&str>)
    -> anyhow::Result<Option<CheckpointInfo>> {
    let t = Instant::now();
    let (id, path) = {
        let mut a = match archive.lock() { Ok(a) => a, Err(_) => anyhow::bail!("slot archive lock poisoned") };
        match a.prepare_save_conv(owner, conversation, &g.slot_tokens(slot).to_vec(), fingerprint, reason) {
            Ok(slot_archive::SaveSlot::Existing(e)) => {
                a.touch(&e.id);
                if g.current_slot() != target { g.use_slot(target); }
                return Ok(Some(CheckpointInfo { id: e.id, n_saved: e.n_tokens, n_written: 0, save_ms: 0.0 }));
            }
            Ok(slot_archive::SaveSlot::New { id, path, .. }) => (id, path),
            Err(e) => { a.note_failure(); return Err(e); }
        }
    };
    let tokens = g.slot_tokens(slot).to_vec();
    let written = match g.save_slot_file_as(slot, &path, owner) {
        Ok(n) => n,
        Err(e) => {
            let _ = std::fs::remove_file(&path);
            if let Ok(mut a) = archive.lock() { a.note_failure(); }
            return Err(e);
        }
    };
    if g.current_slot() != target { g.use_slot(target); }
    let entry = {
        let mut a = match archive.lock() { Ok(a) => a, Err(_) => anyhow::bail!("slot archive lock poisoned") };
        match a.commit_save_conv(&id, &path, owner, conversation, &tokens, fingerprint, reason) {
            Ok(e) => e,
            Err(e) => {
                let _ = std::fs::remove_file(&path);
                a.note_failure();
                return Err(e);
            }
        }
    };
    Ok(Some(CheckpointInfo { id: entry.id, n_saved: tokens.len(), n_written: written, save_ms: t.elapsed().as_secs_f64() * 1e3 }))
}

/// The explicit `POST /slots/{id}?action=checkpoint` path: the v2 save stays synchronous (deterministic response),
/// with the archive lock held across the GPU copies and the manifest commit. Automatic triggers use
/// [`checkpoint_slot`] instead.
fn checkpoint_slot_sync(archive: &ArchiveHandle, g: &mut GpuModel, slot: usize, target: usize, reason: &str,
                        busy: bool, conversation: Option<&str>) -> anyhow::Result<Option<CheckpointInfo>> {
    if busy || slot >= g.slots() { return Ok(None); }
    let tokens = g.slot_tokens(slot).to_vec();
    if tokens.is_empty() { return Ok(None); }
    if g.slot_pos(slot) != tokens.len() || g.slot_shifted(slot) { return Ok(None); }
    let owner = g.slot_owner(slot);
    let fp = g.slot_fingerprint();
    let (min_tokens, min_delta, longest) = {
        let a = match archive.lock() { Ok(a) => a, Err(_) => anyhow::bail!("slot archive lock poisoned") };
        (a.config().min_tokens, a.config().min_delta, a.longest_prefix_conv(owner, conversation, &tokens, fp).map(|e| e.n_tokens))
    };
    if tokens.len() < min_tokens {
        return Ok(None);
    }
    if below_min_delta(tokens.len(), longest, min_delta) {
        if g.current_slot() != target { g.use_slot(target); }
        return Ok(None);
    }
    let exact = longest == Some(tokens.len());
    let t = Instant::now();
    let saved = match archive.lock() {
        Ok(mut a) => a.save_segmented_conv(g, slot, owner, conversation, reason),
        Err(_) => Err(anyhow::anyhow!("slot archive lock poisoned")),
    };
    if g.current_slot() != target { g.use_slot(target); }
    match saved {
        Ok(e) => {
            let save_ms = t.elapsed().as_secs_f64() * 1e3;
            let n_written = if exact { 0 } else { e.bytes };
            say!("archive: saved slot {slot} reason={reason} n={} bytes={n_written} ms={save_ms:.1} format=2 (explicit)", tokens.len());
            Ok(Some(CheckpointInfo { id: e.id, n_saved: tokens.len(), n_written, save_ms }))
        }
        Err(e) => route_v2_failure_to_v1(archive, slot, "explicit checkpoint", e, || {
            // The explicit path receives the archive error directly; the shared gate still requires a typed
            // segment payload mismatch before writing a v1 snapshot.
            let result = checkpoint_slot_v1(archive, g, slot, target, tokens.len(), owner, fp, reason, conversation);
            if let Ok(Some(info)) = &result {
                say!("archive: saved slot {slot} reason={reason} n={} bytes={} ms={:.1} format=1 (fallback)",
                    info.n_saved, info.n_written, info.save_ms);
            }
            result
        }),
    }
}

/// The shutdown checkpoint's slot order: most recently used first. `recency[slot]` is the scheduler's last-freed
/// tick (higher = more recent; the single-slot path has no ticks and passes an empty slice). Ties keep the lower
/// slot first, so the order is deterministic.
fn shutdown_checkpoint_order(n: usize, recency: &[u64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&s| (std::cmp::Reverse(recency.get(s).copied().unwrap_or(0)), s));
    order
}

/// Time left before a shutdown checkpoint's deadline, or `None` once it is spent. The deadline is checked between
/// synchronous slot saves; a save already running is not interrupted.
fn shutdown_budget(start: Instant, timeout: Duration) -> Option<Duration> {
    timeout.checked_sub(start.elapsed()).filter(|left| !left.is_zero())
}

/// What the deadline loop needs to know about one slot, independent of the GPU model. `None` means the slot is
/// empty and is neither saved nor logged; `ineligible` is a partial or image state, which cannot be checkpointed.
#[derive(Clone, Copy)]
struct ShutdownSlotInfo { tokens: usize, ineligible: bool }

/// Observable result of the shutdown deadline loop. `late_saves` records admitted saves that finished after the
/// deadline as `(slot, elapsed_since_start)`; it keeps the final summary from understating the stop time.
#[derive(Debug, Default, PartialEq, Eq)]
struct ShutdownOutcome {
    saved: usize,
    skipped: usize,
    failed: usize,
    bytes: u64,
    deadline_reached: bool,
    late_saves: Vec<(usize, Duration)>,
}

impl ShutdownOutcome {
    /// Record an admitted save that finished after the deadline, whatever its outcome. The `failed`/`saved` counters
    /// are owned by the caller, so a late failure stays a failure; it also consumed the admission budget.
    fn note_if_late<L: FnMut(String)>(&mut self, slot: usize, start: Instant, timeout: Duration, log: &mut L) {
        let elapsed = start.elapsed();
        if elapsed > timeout {
            let over = elapsed.saturating_sub(timeout).as_secs_f64() * 1e3;
            log(format!(
                "archive: shutdown checkpoint: slot {slot} save overran the {timeout:?} deadline by {over:.1} ms ({:.1} ms total)",
                elapsed.as_secs_f64() * 1e3,
            ));
            self.late_saves.push((slot, elapsed));
            self.deadline_reached = true;
        }
    }

    /// The final accounting line, separate from the loop so its exact wording is testable on the CPU. The deadline
    /// marker appears whenever the budget was exhausted, and a late save names its slot and how far it overran.
    fn summary_line(&self, timeout: Duration, ms: f64) -> String {
        let mut notes = Vec::new();
        if self.deadline_reached {
            notes.push("deadline reached".to_string());
        }
        // Slots are checkpointed in order, so the last late save is the one that finished latest.
        if let Some(&(slot, elapsed)) = self.late_saves.last() {
            let over = elapsed.saturating_sub(timeout).as_secs_f64() * 1e3;
            notes.push(format!(
                "slot {slot} save overran by {over:.1} ms ({:.1} ms elapsed)",
                elapsed.as_secs_f64() * 1e3,
            ));
        }
        let late = if notes.is_empty() { String::new() } else { format!(", {}", notes.join("; ")) };
        format!(
            "archive: shutdown checkpoint: saved {}, skipped {}, failed {}, {} bytes in {ms:.1} ms (deadline {timeout:?}{late})",
            self.saved, self.skipped, self.failed, self.bytes,
        )
    }
}

/// The production shutdown deadline loop, decoupled from `GpuModel` so its admission accounting and summary can be
/// exercised by the CPU tests below with a synthetic slow save. `info` supplies per-slot facts and `save` performs the
/// real checkpoint (on the GPU path it also joins the writer). The deadline is consulted only *before* a save: a save
/// already admitted is never cancelled.
fn run_shutdown_checkpoint<S, F, L>(order: &[usize], timeout: Duration, start: Instant,
                                    mut info: S, mut save: F, mut log: L) -> ShutdownOutcome
where
    S: FnMut(usize) -> Option<ShutdownSlotInfo>,
    F: FnMut(usize, usize) -> anyhow::Result<Option<CheckpointInfo>>,
    L: FnMut(String),
{
    let mut out = ShutdownOutcome::default();
    for &slot in order {
        let Some(ShutdownSlotInfo { tokens, ineligible }) = info(slot) else { continue };
        if ineligible {
            log(format!("archive: shutdown checkpoint: slot {slot} skipped ({tokens} tokens: partial or image state)"));
            out.skipped += 1;
            continue;
        }
        if shutdown_budget(start, timeout).is_none() {
            log(format!("archive: shutdown checkpoint: slot {slot} skipped ({tokens} tokens): deadline {timeout:?} reached"));
            out.skipped += 1;
            out.deadline_reached = true;
            continue;
        }
        match save(slot, tokens) {
            Ok(Some(cp)) => {
                out.saved += 1;
                out.bytes = out.bytes.saturating_add(cp.n_written);
                // Admission-only: the deadline is checked before the slot, never inside the save. A save admitted in
                // time can still finish after the deadline; name the slot and the overrun so the summary and the log
                // do not understate the stop time. No cancellation: the committed entry stays valid.
                out.note_if_late(slot, start, timeout, &mut log);
            }
            Ok(None) => {
                log(format!("archive: shutdown checkpoint: slot {slot} skipped ({tokens} tokens: below --slot-archive-min-tokens)"));
                out.skipped += 1;
            }
            Err(e) => {
                log(format!("archive: shutdown checkpoint: slot {slot}: {e:#}"));
                out.failed += 1;
                // A late failure also consumed the admission budget: report the overrun but leave `saved` alone.
                out.note_if_late(slot, start, timeout, &mut log);
            }
        }
    }
    out
}

/// The model-side inputs the shutdown checkpoint needs. The production implementation is `GpuModel`; the same
/// production method is driven by a synthetic source in the CPU tests, so the real drain → checkpoint → summary
/// sequence is covered without a GPU.
trait ShutdownSlots {
    fn slots(&self) -> usize;
    fn current(&self) -> usize;
    fn info(&self, slot: usize) -> Option<ShutdownSlotInfo>;
    fn conversation(&self, slot: usize, from: &[Option<String>]) -> Option<String>;
    fn save(&mut self, archive: &ArchiveHandle, slot: usize, target: usize,
            conversation: Option<&str>) -> anyhow::Result<Option<CheckpointInfo>>;
}

impl ShutdownSlots for GpuModel<'_> {
    fn slots(&self) -> usize { GpuModel::slots(self) }
    fn current(&self) -> usize { GpuModel::current_slot(self) }
    fn info(&self, slot: usize) -> Option<ShutdownSlotInfo> {
        let n = self.slot_tokens(slot).len();
        if n == 0 { return None; }
        Some(ShutdownSlotInfo { tokens: n, ineligible: self.slot_pos(slot) != n || self.slot_shifted(slot) })
    }
    fn conversation(&self, slot: usize, from: &[Option<String>]) -> Option<String> {
        match from.get(slot) {
            Some(c) => c.clone(),
            None => self.slot_conversation(slot).map(str::to_string),
        }
    }
    fn save(&mut self, archive: &ArchiveHandle, slot: usize, target: usize,
            conversation: Option<&str>) -> anyhow::Result<Option<CheckpointInfo>> {
        // Forced: a shutdown is the last chance for this conversation, so a small growth since the last entry is
        // still worth saving. `--slot-archive-min-tokens` remains the core's lower bound.
        checkpoint_slot_yielding::<fn(&mut GpuModel<'_>) -> anyhow::Result<()>>(
            archive, self, slot, target, "shutdown", false, true, conversation, None,
        )
    }
}

impl ShutdownSlots for Box<GpuModel<'_>> {
    fn slots(&self) -> usize { GpuModel::slots(self) }
    fn current(&self) -> usize { GpuModel::current_slot(self) }
    fn info(&self, slot: usize) -> Option<ShutdownSlotInfo> { ShutdownSlots::info(&**self, slot) }
    fn conversation(&self, slot: usize, from: &[Option<String>]) -> Option<String> {
        ShutdownSlots::conversation(&**self, slot, from)
    }
    fn save(&mut self, archive: &ArchiveHandle, slot: usize, target: usize,
            conversation: Option<&str>) -> anyhow::Result<Option<CheckpointInfo>> {
        ShutdownSlots::save(&mut **self, archive, slot, target, conversation)
    }
}

/// Checkpoint every non-empty resident slot on a graceful stop, most recently used first, until the admission
/// `timeout`. Each save uses the async segmented writer and joins it, so the model thread still waits for the commit
/// but the segment disk work overlaps the GPU copies. The deadline is checked before each slot and the rest are
/// logged and skipped; an already admitted save finishes and is never cancelled, even if it overruns. Failures are
/// logged and counted, never fatal. Returns `(saved, skipped, failed, bytes_written)` for the summary.
fn checkpoint_slots_on_shutdown<S: ShutdownSlots, L: FnMut(String)>(
    archive: &ArchiveHandle, source: &mut S, recency: &[u64],
    conversations: &[Option<String>], timeout: Duration, mut log: L,
) -> (usize, usize, usize, u64) {
    let start = Instant::now();
    let target = source.current();
    let order = shutdown_checkpoint_order(source.slots(), recency);
    // Resolve the per-slot facts before the loop: the save closure needs `&mut source`. A checkpoint only moves the
    // cursor back to `target`, so no other slot's tokens or scope changes while the loop runs.
    let infos: Vec<Option<ShutdownSlotInfo>> = (0..source.slots()).map(|slot| source.info(slot)).collect();
    let scopes: Vec<Option<String>> = (0..source.slots())
        .map(|slot| source.conversation(slot, conversations)).collect();
    let outcome = run_shutdown_checkpoint(
        &order, timeout, start,
        |slot| infos.get(slot).copied().flatten(),
        |slot, _tokens| source.save(archive, slot, target, scopes.get(slot).and_then(|c| c.as_deref())),
        &mut log,
    );
    let ms = start.elapsed().as_secs_f64() * 1e3;
    log(outcome.summary_line(timeout, ms));
    (outcome.saved, outcome.skipped, outcome.failed, outcome.bytes)
}

/// Look an exact archived prefix up, taking a lease that protects it from DELETE and GC. Errors and misses are
/// logged but never fail the request. The caller must keep the lease until the restore (or until it abandons the
/// lookup); dropping it early reopens the phase-1 "deleted between lookup and restore" race.
fn archive_lookup(archive: &ArchiveHandle, owner: u64, conversation: Option<&str>, ids: &[u32], keep: usize,
                  fingerprint: u64, ctx: usize) -> Option<(ArchiveEntry, Lease)> {
    let mut a = match archive.lock() { Ok(a) => a, Err(_) => return None };
    match a.lookup_leased_conv(owner, conversation, ids, keep, fingerprint, ctx) {
        Ok(hit) => hit,
        Err(e) => { a.note_failure(); say!("archive: lookup: {e:#}"); None }
    }
}

/// Exact full-boundary lookup for one slot's current saved state during an automatic archive restore, taking a
/// lease on a committed exact format-2 entry. Errors and misses are logged/treated as `None`, so the caller fails
/// closed, skips the restore and falls back to ordinary prefill. The request's longest-prefix lookup above is
/// unchanged.
fn archive_lookup_exact(archive: &ArchiveHandle, owner: u64, conversation: Option<&str>, tokens: &[u32],
                        fingerprint: u64) -> Option<(ArchiveEntry, Lease)> {
    let mut a = match archive.lock() { Ok(a) => a, Err(_) => return None };
    match a.lookup_exact_leased_conv(owner, conversation, tokens, fingerprint) {
        Ok(hit) => hit,
        Err(e) => { a.note_failure(); say!("archive: exact preservation lookup: {e:#}"); None }
    }
}

/// Take a matching image-source preservation record for a returning text request: a live lease on the exact
/// committed entry captured before the image reset (`Leased`), or an exact `lookup_exact_leased_conv` of the
/// handle-less L3 entry after its S5c spill committed (`Committed`). Pending or mismatched records return None
/// untouched; a failed exact lookup is a miss (fail closed).
#[allow(dead_code)] // kept for the single-slot tests; production paths pass the explicit control-vector flag
fn preserved_archive_hit(archive: &ArchiveHandle, g: &mut GpuModel, owner: u64, conversation: Option<&str>,
                         ids: &[u32], keep: usize) -> Option<(ArchiveEntry, Lease)> {
    let cvec = g.cvec_enabled();
    preserved_archive_hit_cvec(archive, g, owner, conversation, cvec, ids, keep)
}

/// [`preserved_archive_hit`] for an explicit control-vector setting.
fn preserved_archive_hit_cvec(archive: &ArchiveHandle, g: &mut GpuModel, owner: u64, conversation: Option<&str>,
                              cvec: bool, ids: &[u32], keep: usize) -> Option<(ArchiveEntry, Lease)> {
    match g.take_image_preservation_restore_cvec(owner, conversation, cvec, ids, keep)? {
        ImagePreservationRestore::Leased(entry, lease) => Some((entry, lease)),
        ImagePreservationRestore::Committed { tokens, fingerprint } =>
            archive_lookup_exact(archive, owner, conversation, &tokens, fingerprint),
    }
}

/// One caller-held L3 preservation proof: a live archive lease on a committed exact format-2 copy together with
/// the slot's saved scope and full token boundary it was matched against. Dropping it releases the lease.
struct LeasedBackup {
    lease: Lease,
    scope: Scope,
    tokens: Vec<u32>,
}

/// Caller-held preservation for one non-empty slot during an automatic archive restore: a pinned exact-scope L2
/// handle (preferred) or a live exact committed L3 lease. `ArchivePreservation::release` unpins L2 handles and
/// drops L3 leases on every exit path.
struct PreservedSlot {
    slot: usize,
    l2_pin: Option<usize>,
    l3: Option<LeasedBackup>,
}

struct ArchivePreservation {
    slots: Vec<PreservedSlot>,
    fingerprint: u64,
}

impl ArchivePreservation {
    fn l3_slots(&self) -> Vec<usize> {
        self.slots.iter().filter(|p| p.l3.is_some()).map(|p| p.slot).collect()
    }

    fn proofs(&self) -> Vec<SavedStateProof<'_>> {
        self.slots.iter().filter_map(|p| match (&p.l2_pin, &p.l3) {
            (Some(handle), _) => Some(SavedStateProof::L2 { slot: p.slot, handle: *handle }),
            (None, Some(l3)) => Some(SavedStateProof::L3 {
                slot: p.slot, lease: &l3.lease, scope: &l3.scope, tokens: &l3.tokens, fingerprint: self.fingerprint,
            }),
            _ => None,
        }).collect()
    }

    fn release(self, g: &mut GpuModel) {
        for p in self.slots {
            if let Some(h) = p.l2_pin { g.kv_unpin_saved(h); }
            // Dropping `p.l3` releases its archive lease after the restore/failure cleanup has finished.
        }
    }
}

/// Resolve fail-closed preservation for the restore target and every planned victim (deduplicated) before any
/// mutation of an automatic archive restore. Every non-empty slot must have a stable, non-empty, unshifted saved
/// boundary; an exact-scope L2 pin is preferred, and only when unavailable is an exact committed format-2 L3 copy
/// of the slot's full saved boundary leased. Shifted/windowed/unstable state or a missing exact backup returns an
/// error after releasing every already-acquired pin and lease (the caller skips the restore and falls back).
fn resolve_archive_preservation(archive: &ArchiveHandle, g: &mut GpuModel, slots: &[usize])
    -> anyhow::Result<ArchivePreservation>
{
    let fingerprint = g.slot_fingerprint();
    let mut preserved: Vec<PreservedSlot> = Vec::new();
    let fail = |preserved: &mut Vec<PreservedSlot>, g: &mut GpuModel, err: anyhow::Error| -> anyhow::Result<ArchivePreservation> {
        for p in preserved.drain(..) {
            if let Some(h) = p.l2_pin { g.kv_unpin_saved(h); }
        }
        Err(err)
    };
    for &slot in slots {
        if preserved.iter().any(|p| p.slot == slot) { continue; }
        if g.kv_slot_empty_for_reclaim(slot) { continue; }
        if !g.kv_slot_l3_backup_ready(slot) {
            return fail(&mut preserved, g, anyhow::anyhow!(
                "slot {slot} state is shifted, windowed or unstable and cannot be preserved by an exact L2/L3 copy"));
        }
        match g.kv_pin_saved_state(slot) {
            Ok(Some(handle)) => {
                preserved.push(PreservedSlot { slot, l2_pin: Some(handle), l3: None });
                continue;
            }
            Ok(None) => {}
            Err(e) => detail!("archive restore: pinning L2 state of slot {slot} failed ({e:#}); trying exact L3 backup"),
        }
        let tokens = g.slot_saved(slot).0.to_vec();
        let scope = g.slot_saved_scope(slot).clone();
        let Some((entry, lease)) = archive_lookup_exact(
            archive, scope.owner, scope.conversation.as_deref(), &tokens, fingerprint)
        else {
            return fail(&mut preserved, g, anyhow::anyhow!(
                "slot {slot} has no exact committed L3 backup for its full saved boundary"));
        };
        detail!("archive restore: slot {slot} preserved by exact L3 entry {} ({} tokens)", entry.id, entry.n_tokens);
        preserved.push(PreservedSlot {
            slot, l2_pin: None, l3: Some(LeasedBackup { lease, scope, tokens }),
        });
    }
    Ok(ArchivePreservation { slots: preserved, fingerprint })
}

/// Pure state of one planned unified victim for the S5b fail-closed predicate. Each boolean maps to one observed
/// protection or model fact; `idle_victim_ok` is the single conjunction used by automatic restore and admission.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct VictimState {
    /// The slot is the target of its own plan (never a victim).
    target: bool,
    /// Already admitted earlier in this scheduler batch.
    admitted: bool,
    /// Held by a request, prefilling, or pinned (restore target).
    held: bool,
    prefill: bool,
    pinned: bool,
    /// A queued decode step or speculative/verify/rollback job names the slot.
    queued: bool,
    /// Fresh `GpuModel::active` snapshot says the slot is held/protected.
    active: bool,
    /// The slot has its own pending KV request or overlaps another pending/quota claim.
    pending: bool,
    /// Published KV capacity is above the one-row floor.
    above_floor: bool,
    /// Published KV capacity matches every installed slot-capacity buffer.
    coherent: bool,
    /// A failed resize marked the slot invalid until reset.
    invalid: bool,
    /// The slot's state is shifted (image RoPE offset) or windowed: no exact unshifted preservation proof applies.
    shifted: bool,
    /// The slot holds no live history and no saved state (no L2 copy required).
    empty: bool,
    /// A confirmed/obtainable exact-scope L2 `ParkedPool` copy exists for a non-empty slot.
    l2_ready: bool,
    /// The caller holds a live lease on an exact committed format-2 L3 copy of this slot's full saved boundary.
    /// Only the automatic archive-restore path sets this; normal admission leaves it false (L2-only).
    l3_ready: bool,
}

/// Protections and model shape every unified victim must satisfy, independent of backup readiness.
fn idle_victim_protections_ok(x: &VictimState) -> bool {
    !x.target && !x.admitted && !x.held && !x.prefill && !x.pinned && !x.queued
        && !x.active && !x.pending && !x.shifted && x.above_floor && x.coherent && !x.invalid
}

/// The narrow S5b idle-victim predicate. Anything uncertain fails closed (returns false).
fn idle_victim_ok(x: &VictimState) -> bool {
    idle_victim_protections_ok(x) && (x.empty || x.l2_ready || x.l3_ready)
}

/// Scheduler/model protection and shape facts for slot `v`; backup readiness starts false and is filled by the
/// caller according to the admission path (normal L2-only vs automatic archive restore L3).
fn victim_base_state(s: &Sched, g: &GpuModel, admitted: &[(usize, Job)], v: usize, target: usize) -> VictimState {
    if v >= g.slots() || v >= s.held.len() {
        return VictimState { target: v == target, ..Default::default() };
    }
    VictimState {
        target: v == target,
        admitted: admitted.iter().any(|(x, _)| *x == v),
        held: s.held.get(v).copied().unwrap_or(true),
        prefill: s.prefill.get(v).copied().unwrap_or(true),
        pinned: s.pinned.get(v).copied().unwrap_or(true),
        queued: s.has_queued_work(v),
        active: g.kv_active().get(v).copied().unwrap_or(true),
        pending: g.kv_slot_pending_overlap(v, target),
        above_floor: g.kv_caps().get(v).copied().unwrap_or(0) > 1,
        coherent: g.kv_slot_capacity_coherent(v),
        invalid: g.kv_slot_invalid_flag(v),
        shifted: g.slot_shifted(v),
        empty: g.kv_slot_empty_for_reclaim(v),
        l2_ready: false,
        l3_ready: false,
    }
}

/// Build the predicate state for slot `v` of `plan` targeting `target` from the scheduler batch/protections and the
/// model's fresh active, request/quota-claim, capacity, coherence, validity and L2 snapshot facts. Normal admission
/// (and single-slot automatic restore) stays L2-only: `l3_ready` is never set here.
fn victim_state(s: &Sched, g: &mut GpuModel, admitted: &[(usize, Job)], v: usize, target: usize)
    -> VictimState
{
    let mut st = victim_base_state(s, g, admitted, v, target);
    st.l2_ready = if st.empty { true } else { g.kv_l2_snapshot_available(v) };
    st
}

fn victim_eligible(s: &Sched, g: &mut GpuModel, admitted: &[(usize, Job)], v: usize, target: usize) -> bool {
    idle_victim_ok(&victim_state(s, g, admitted, v, target))
}

/// Protections/shape-only precheck used before archive-restore preservation proofs are acquired: no state/backup
/// mutation, and every protected, shifted, queued, pending, invalid or floor-level victim still fails closed.
fn victim_protections_eligible(s: &Sched, g: &GpuModel, admitted: &[(usize, Job)], v: usize, target: usize) -> bool {
    idle_victim_protections_ok(&victim_base_state(s, g, admitted, v, target))
}

fn plan_restore_protections_blocked(s: &Sched, g: &mut GpuModel, admitted: &[(usize, Job)],
                                    plan: Option<&KvPlan>, target: usize) -> bool {
    g.set_active(&s.active());
    restore_blocked(plan.map(|p| p.victims.as_slice()), target,
        |v| victim_protections_eligible(s, g, admitted, v, target))
}

/// Full eligibility for the automatic archive-restore prefix/whole-prompt plans: like `victim_eligible` but an
/// exact L3 lease held for a planned slot (`l3_slots`) satisfies the non-empty backup requirement in place of an L2
/// copy. Protections and the shifted/windowed exclusion remain authoritative; normal admission never calls this.
fn restore_victim_eligible_l3(s: &Sched, g: &mut GpuModel, admitted: &[(usize, Job)], v: usize, target: usize,
                              l3_slots: &[usize]) -> bool {
    let mut st = victim_base_state(s, g, admitted, v, target);
    st.l2_ready = if st.empty { true } else { g.kv_l2_snapshot_available(v) };
    st.l3_ready = if st.empty { true } else { l3_slots.contains(&v) };
    idle_victim_ok(&st)
}

fn plan_restore_blocked_with_l3(s: &Sched, g: &mut GpuModel, admitted: &[(usize, Job)],
                                plan: Option<&KvPlan>, target: usize, l3_slots: &[usize]) -> bool {
    g.set_active(&s.active());
    restore_blocked(plan.map(|p| p.victims.as_slice()), target,
        |v| restore_victim_eligible_l3(s, g, admitted, v, target, l3_slots))
}

/// Single-slot automatic restore has no scheduler queue; only model protections, the shifted exclusion and the
/// backup rule apply to a victim. L3 readiness is added only by `single_restore_victim_eligible_l3` on the
/// archive-restore path; `single_restore_victim_eligible` stays L2-only.
fn single_restore_victim_state(g: &GpuModel, v: usize, target: usize) -> VictimState {
    if v >= g.slots() {
        return VictimState { target: v == target, ..Default::default() };
    }
    VictimState {
        target: v == target,
        active: g.kv_active().get(v).copied().unwrap_or(true),
        pending: g.kv_slot_pending_overlap(v, target),
        above_floor: g.kv_caps().get(v).copied().unwrap_or(0) > 1,
        coherent: g.kv_slot_capacity_coherent(v),
        invalid: g.kv_slot_invalid_flag(v),
        shifted: g.slot_shifted(v),
        empty: g.kv_slot_empty_for_reclaim(v),
        ..Default::default()
    }
}

fn single_restore_victim_protections_ok(g: &GpuModel, v: usize, target: usize) -> bool {
    idle_victim_protections_ok(&single_restore_victim_state(g, v, target))
}

fn single_restore_victim_eligible(g: &mut GpuModel, v: usize, target: usize) -> bool {
    if v >= g.slots() || v == target { return false; }
    let mut st = single_restore_victim_state(g, v, target);
    st.l2_ready = if st.empty { true } else { g.kv_l2_snapshot_available(v) };
    idle_victim_ok(&st)
}

fn single_restore_victim_eligible_l3(g: &mut GpuModel, v: usize, target: usize, l3_slots: &[usize]) -> bool {
    if v >= g.slots() || v == target { return false; }
    let mut st = single_restore_victim_state(g, v, target);
    st.l2_ready = if st.empty { true } else { g.kv_l2_snapshot_available(v) };
    st.l3_ready = if st.empty { true } else { l3_slots.contains(&v) };
    idle_victim_ok(&st)
}

/// Scheduler-side idle slot filter: not held/prefilling/pinned/admitted and no queued step/spec work.
fn sched_slot_idle(s: &Sched, admitted: &[(usize, Job)], i: usize) -> bool {
    i < s.held.len()
        && !s.held.get(i).copied().unwrap_or(true)
        && !s.prefill.get(i).copied().unwrap_or(true)
        && !s.pinned.get(i).copied().unwrap_or(false)
        && !admitted.iter().any(|(x, _)| *x == i)
        && !s.has_queued_work(i)
}

/// Scheduler-side candidates for S7 reasoning-variant retention: idle slots whose current saved state belongs to
/// the outgoing `variant` for `(owner, conversation)` and has not already been offered to L2. Pure over the
/// scheduler arrays so the narrow idle/protection rule is testable without a model.
fn outgoing_variant_slots(s: &Sched, admitted: &[(usize, Job)], owner: u64, conversation: Option<&str>,
                          outgoing: &'static str) -> Vec<usize> {
    (0..s.held.len())
        .filter(|&i| sched_slot_idle(s, admitted, i)
            && s.who.get(i).copied() == Some(owner)
            && s.conversation.get(i).map(|c| c.as_deref()) == Some(conversation)
            && s.variant.get(i).copied().flatten() == Some(outgoing)
            && s.variant_parked.get(i).copied().flatten() != Some(outgoing))
        .collect()
}

/// S7: on an incoming Qwen4 effort tag for `(owner, conversation)`, detect a real same-scope variant transition
/// and snapshot the outgoing variant's idle saved prefixes into the existing bounded L2 pool before any prefill
/// can replace them. Only scheduler-idle slots that match the scope are considered, and on unified KV the model's
/// S5b narrow idle/coherence/pending facts are checked too; held, prefilling, pinned, queued, admitted, active,
/// pending or invalid slots are never touched. `target` is the slot this request will use (the existing
/// same-slot divergence path preserves it). Best-effort: a failed/disabled pool leaves the request unchanged.
fn retain_outgoing_variant(s: &mut Sched, g: &mut GpuModel, admitted: &[(usize, Job)], target: usize,
                           owner: u64, conversation: Option<&str>, incoming: Option<&'static str>) {
    let Some(incoming) = incoming else { return };
    let key = (owner, conversation.map(str::to_string));
    let Some(&outgoing) = s.scope_variant.get(&key) else { return };
    if outgoing == incoming { return; }
    g.set_active(&s.active());
    let candidates: Vec<usize> = outgoing_variant_slots(s, admitted, owner, conversation, outgoing)
        .into_iter()
        .filter(|&i| {
            i != target
                && !g.kv_active().get(i).copied().unwrap_or(true)
                && g.slot_saved_scope(i).matches(owner, conversation)
                && !g.kv_slot_empty_for_reclaim(i)
                && (!g.kv_unified() || (
                    g.kv_slot_reclaim_shape_ok(i)
                    && !g.kv_slot_has_pending_request(i)
                    && !g.kv_slot_pending_overlap(i, usize::MAX)
                ))
        })
        .collect();
    for i in g.park_variant_prefixes(&candidates) {
        if let Some(p) = s.variant_parked.get_mut(i) { *p = Some(outgoing); }
    }
}

/// Drop scope-variant entries no tagged slot holds any more, keeping the map bounded by the slot count.
fn prune_scope_variants(s: &mut Sched) {
    let n = s.held.len();
    let held: Vec<(u64, Option<String>, bool)> = (0..n).map(|i| (
        s.who.get(i).copied().unwrap_or(0),
        s.conversation.get(i).cloned().flatten(),
        s.variant.get(i).copied().flatten().is_some(),
    )).collect();
    s.scope_variant.retain(|(o, c), _| held.iter().any(|(wo, wc, tagged)| *tagged && *wo == *o && *wc == *c));
}

/// Record the outcome of one admitted chat/image prefill in the slot variant tracker. The scope's last variant is
/// updated only after a successful tagged prefill, failed/untagged slots carry no variant, and scope entries no
/// tagged slot represents any more are pruned.
fn record_slot_variant(s: &mut Sched, slot: usize, owner: u64, conversation: Option<String>,
                       variant: Option<&'static str>, ok: bool) {
    if let Some(v) = s.variant.get_mut(slot) { *v = if ok { variant } else { None }; }
    if let Some(p) = s.variant_parked.get_mut(slot) { *p = None; }
    if ok && let Some(v) = variant {
        s.scope_variant.insert((owner, conversation), v);
    }
    prune_scope_variants(s);
}

/// Whether `rs` is an idle restore target (same full idle rule, not `!held` alone). `sl` is the request's fallback
/// admission slot whose own pending reservation is allowed only when `rs == sl`.
fn restore_target_ok(s: &Sched, g: &GpuModel, admitted: &[(usize, Job)], rs: usize, sl: usize) -> bool {
    rs < g.slots()
        && !s.held.get(rs).copied().unwrap_or(true)
        && !s.prefill.get(rs).copied().unwrap_or(true)
        && !s.pinned.get(rs).copied().unwrap_or(true)
        && !admitted.iter().any(|(x, _)| *x == rs)
        && !s.has_queued_work(rs)
        && !g.kv_active().get(rs).copied().unwrap_or(true)
        && g.kv_slot_usable_target(rs)
        && (rs == sl || !g.kv_slot_has_pending_request(rs))
        && !g.kv_slot_pending_overlap(rs, if rs == sl { sl } else { rs })
}

/// An automatic restore is allowed only when the exact KV plan is feasible and every victim other than the target
/// passes the fail-closed idle/saved eligibility predicate. An infeasible/missing plan is blocked too: never force
/// an eviction for a disk hit. A blocked hit leaves the slot untouched and falls back to ordinary prefill.
fn restore_blocked(plan: Option<&[usize]>, target: usize, mut eligible: impl FnMut(usize) -> bool) -> bool {
    match plan {
        None => true,
        Some(victims) => victims.iter().any(|&v| v != target && !eligible(v)),
    }
}

/// Fail-closed plan check for both automatic-restore plans: set the fresh active set, then verify every victim.
fn plan_restore_blocked(s: &Sched, g: &mut GpuModel, admitted: &[(usize, Job)], plan: Option<&KvPlan>,
                        target: usize) -> bool {
    g.set_active(&s.active());
    restore_blocked(plan.map(|p| p.victims.as_slice()), target,
        |v| victim_eligible(s, g, admitted, v, target))
}

/// The setup for a format-2 async restore: one validated plan is built under the short archive lock and shared with
/// the reader. Kept in one function so the plan-build count is observable to `archive_restore_tests`.
fn setup_async_segmented_restore(
    archive: &ArchiveHandle,
    entry: &ArchiveEntry,
    lease: Lease,
) -> anyhow::Result<(Arc<slot_archive::SegmentedRestorePlan>, slot_archive::ChannelSegmentSource,
                    slot_archive::AsyncSegmentedRestore)> {
    slot_archive::start_async_segmented_restore(archive.clone(), entry.clone(), Some(lease))
}

/// Restore `entry` into an idle slot. Format 2 entries build one immutable plan with
/// [`slot_archive::start_async_segmented_restore`] under a short archive lock, then a reader thread reads and
/// validates the segment/state payloads while the model thread performs the H2D copies and install
/// ([`GpuModel::restore_segmented_from`]); no archive lock is held across either. Format 1 entries keep the v1 async
/// reader. `lease` is the caller's [`Lease`]; it is moved into the v2 reader handle (or kept alive locally for v1),
/// so the entry cannot be deleted or GC'd until the restore returns. The outcome is recorded in the metrics; the
/// caller decides whether to fall back to the normal prefill.
fn archive_restore<F>(archive: &ArchiveHandle, g: &mut GpuModel, slot: usize, entry: &ArchiveEntry,
                      lease: Lease, between: &mut F) -> anyhow::Result<usize>
where F: FnMut(&mut GpuModel<'_>) -> anyhow::Result<()> {
    let t = Instant::now();
    match entry.format {
        2 => {
            let (plan, mut source, reader) = match setup_async_segmented_restore(archive, entry, lease) {
                Ok(x) => x,
                Err(e) => {
                    if let Ok(mut a) = archive.lock() { a.note_failure(); }
                    return Err(e);
                }
            };
            let restored = g.restore_segmented_from(
                slot, &plan.tokens, plan.owner, plan.conversation.as_deref(), plan.rope_offset, &mut source, between);
            // Drop the source before joining: on an early error it may still be holding the bounded channel and the
            // reader would otherwise wait for room to send the rest of the plan.
            drop(source);
            let joined = reader.join();
            let n = plan.tokens.len();
            match (restored, joined) {
                (Ok(()), Ok(())) => {
                    if let Ok(mut a) = archive.lock() { a.note_restore(); }
                    say!("archive: restored slot {slot} n={n} ms={:.1} format=2", t.elapsed().as_secs_f64() * 1e3);
                    Ok(n)
                }
                (Err(e), _) => {
                    if let Ok(mut a) = archive.lock() { a.note_failure(); }
                    Err(e)
                }
                (Ok(()), Err(e)) => {
                    if let Ok(mut a) = archive.lock() { a.note_failure(); }
                    Err(e)
                }
            }
        }
        1 => {
            // The lease stays alive (the name is deliberately not `_`) through the v1 read and install.
            let _lease = lease;
            let r = g.restore_slot_file_async(slot, &entry.file, false);
            let mut a = match archive.lock() { Ok(a) => a, Err(_) => anyhow::bail!("slot archive lock poisoned") };
            match r {
                Ok(_) => {
                    a.note_restore();
                    say!("archive: restored slot {slot} n={} ms={:.1}", entry.n_tokens, t.elapsed().as_secs_f64() * 1e3);
                    Ok(entry.n_tokens)
                }
                Err(e) => { a.note_failure(); Err(e) }
            }
        }
        other => {
            if let Ok(mut a) = archive.lock() { a.note_failure(); }
            Err(anyhow::anyhow!("slot archive: entry {} has unknown format {other}", entry.id))
        }
    }
}

/// Single-slot archive policy: restore a matching entry into slot 0 before the prefill, else checkpoint a slot whose
/// conversation the prompt diverges from. Everything is best-effort: a failure only logs and leaves the normal
/// prefill path in place (docs/SLOT-ARCHIVE.md §13).
fn archive_before_single(archive: &ArchiveHandle, g: &mut GpuModel, owner: u64, ids: &[u32], keep: usize,
                         conversation: Option<&str>) {
    let cvec = g.cvec_enabled();
    let hit = preserved_archive_hit_cvec(archive, g, owner, conversation, cvec, ids, keep).or_else(||
        archive_lookup(archive, owner, conversation, ids, keep, g.slot_fingerprint(), g.ctx()));
    // The bounded RAM pool is global; a parked prefix is RAM for the disk-hit comparison too (issue #189).
    let parked = g.best_parked_prefix_cvec(owner, conversation, cvec, ids, keep).map_or(0, |(n, _)| n);
    // The lease lives until the restore finishes (or the block is left without one). It cannot outlive this
    // function, and no queue wait happens while it is held.
    if let Some((hit, lease)) = hit {
        let (sv, _) = g.slot_saved(0);
        let own = |scope: &Scope| scope.matches(owner, conversation) && (!g.has_cvec() || scope.cvec == cvec);
        let saved = if own(g.slot_saved_scope(0)) && ids[..keep].starts_with(sv) { sv.len() } else { 0 };
        // The live sequence (prompt + reply) may be longer than the saved boundary and needs no restore at all.
        // A same-length archive entry adds nothing: the slot already holds that many tokens (tail rewind included).
        let live = if own(g.slot_live_scope(0)) { g.slot_live_match(0, ids, keep) } else { 0 };
        let full = g.slot_tokens(0).len();
        let full_cursor = own(g.slot_live_scope(0)) && !g.slot_shifted(0) && g.slot_pos(0) == full;
        // Score RAM by what prefill can actually reuse, never by the raw resident length: a full but divergent
        // history is only reusable up to `live` (which already enforces the rewind bounds). A matching parked
        // prefix is RAM as well, so a shorter disk hit is not worth restoring.
        let ram = slot_archive::resident_reusable_prefix(saved, live, full, full_cursor).max(parked);
        if slot_archive::disk_hit_beats_resident(ram, hit.n_tokens, keep) {
            // Fail-closed automatic-restore admission: an infeasible plan is blocked, and every non-target victim
            // must be a provably idle slot (empty, or non-empty with an exact-scope backup ready). Never force.
            let plan = g.kv_plan_exact(0, hit.n_tokens).ok();
            let blocked = if g.kv_unified() {
                restore_blocked(plan.as_ref().map(|p| p.victims.as_slice()), 0,
                    |v| single_restore_victim_protections_ok(g, v, 0))
            } else {
                restore_blocked(plan.as_ref().map(|p| p.victims.as_slice()), 0,
                    |v| single_restore_victim_eligible(g, v, 0))
            };
            if !blocked {
                let mut restoration: Option<ArchivePreservation> = None;
                let mut restore_ok = true;
                if g.kv_unified() {
                    // Resolve preservation for the target and every planned victim before any mutation: prefer
                    // pinning an exact-scope L2 handle; when unavailable, lease an exact committed format-2 L3 copy
                    // of the slot's full saved boundary. A shifted/windowed/unstable state or missing backup skips
                    // the restore and falls back to ordinary prefill.
                    let mut slots = vec![0usize];
                    if let Some(p) = plan.as_ref() {
                        for &v in &p.victims {
                            if v != 0 && !slots.contains(&v) { slots.push(v); }
                        }
                    }
                    match resolve_archive_preservation(archive, g, &slots) {
                        Ok(p) => {
                            let l3_slots = p.l3_slots();
                            let victims_blocked = plan.as_ref().is_some_and(|p| restore_blocked(
                                Some(p.victims.as_slice()), 0,
                                |v| single_restore_victim_eligible_l3(g, v, 0, &l3_slots)));
                            if victims_blocked {
                                say!("archive: restore into slot 0 skipped: the plan would reclaim a protected or unsaved slot");
                                p.release(g);
                                restore_ok = false;
                            } else {
                                restoration = Some(p);
                            }
                        }
                        Err(e) => {
                            say!("archive: restore into slot 0 skipped: {e:#}");
                            restore_ok = false;
                        }
                    }
                    if restore_ok && let Some(plan) = plan.as_ref() {
                        let applied = {
                            let p = restoration.as_ref().expect("preservation resolved before apply");
                            let proofs = p.proofs();
                            g.kv_apply_archive_restore_plan(0, plan, &proofs)
                        };
                        if let Err(e) = applied {
                            say!("archive: restore into slot 0 skipped: {e:#}");
                            restore_ok = false;
                        }
                    }
                    if restore_ok {
                        match archive_restore(archive, g, 0, &hit, lease, &mut no_yield) {
                            Ok(_) => {
                                if let Some(p) = restoration.take() { p.release(g); }
                                g.use_slot(0);
                                return;
                            }
                            Err(e) => say!("archive: restore into slot 0 (falling back to prefill): {e:#}"),
                        }
                    }
                    if let Some(p) = restoration.take() { p.release(g); }
                } else {
                    if !g.slot_tokens(0).is_empty() {
                        let slot_conv = g.slot_conversation(0).map(str::to_string);
                        if let Err(e) = checkpoint_slot(archive, g, 0, 0, "evict", false, slot_conv.as_deref()) {
                            say!("archive: checkpoint slot 0 before restore: {e:#}");
                        }
                    }
                    match archive_restore(archive, g, 0, &hit, lease, &mut no_yield) {
                        Ok(_) => { g.use_slot(0); return; }
                        Err(e) => say!("archive: restore into slot 0 (falling back to prefill): {e:#}"),
                    }
                }
            }
        }
        // A `lease` that was not moved into a restore is dropped here: nothing protects the entry any more.
    }
    // A diverging prompt parks the outgoing prefix in the bounded RAM pool (`cache_begin_unified`) under a unified
    // budget: no synchronous v2 write on the request path. Outside unified the blocking archive save is unchanged.
    let h = g.slot_tokens(0).to_vec();
    if !g.kv_unified() && !h.is_empty() && !(keep >= h.len() && ids[..keep].starts_with(&h)) {
        let slot_conv = g.slot_conversation(0).map(str::to_string);
        if let Err(e) = checkpoint_slot(archive, g, 0, 0, "divergence", false, slot_conv.as_deref()) {
            say!("archive: checkpoint slot 0 (divergence): {e:#}");
        }
    }
    // Under a unified budget the reclaim victims are parked into RAM by the scheduler (and preflighted by
    // `unpark_unified`), so no disk fallback happens when the pool is full or disabled. Outside unified keep the
    // existing checkpoint trigger. An infeasible plan drops nothing, so there is no victim to retain.
    if !g.kv_unified() && let Ok(plan) = g.kv_plan(0, ids.len()) {
        for v in plan.victims {
            if v != 0 && !g.slot_tokens(v).is_empty() {
                let slot_conv = g.slot_conversation(v).map(str::to_string);
                if let Err(e) = checkpoint_slot(archive, g, v, 0, "evict", false, slot_conv.as_deref()) {
                    say!("archive: checkpoint unified victim slot {v}: {e:#}");
                }
            }
        }
    }
}

/// The archive metrics shared by `/metrics` and `/api/stats`.
fn archive_metrics(s: &slot_archive::ArchiveStats, pinned_bytes: u64) -> Value {
    json!({"entries": s.entries, "bytes": s.bytes, "budget_bytes": s.budget_bytes, "hits": s.hits, "misses": s.misses,
        "restores": s.restores, "evictions": s.evictions, "expired": s.expired, "failures": s.failures,
        "pinned_bytes": pinned_bytes})
}

fn archive_prometheus(s: &slot_archive::ArchiveStats, pinned_bytes: u64, out: &mut String) {
    let mut m = |name: &str, kind: &str, help: &str, v: u64| {
        out.push_str(&format!("# HELP strata_{name} {help}\n# TYPE strata_{name} {kind}\nstrata_{name} {v}\n"));
    };
    m("slot_archive_entries", "gauge", "Conversations in the slot archive.", s.entries as u64);
    m("slot_archive_bytes", "gauge", "Logical bytes in the slot archive.", s.bytes);
    m("slot_archive_budget_bytes", "gauge", "Logical budget of the slot archive.", s.budget_bytes);
    m("slot_archive_pinned_bytes", "gauge", "Logical bytes held by pinned archive entries.", pinned_bytes);
    m("slot_archive_hits_total", "counter", "Archive lookups that matched a saved prefix.", s.hits);
    m("slot_archive_misses_total", "counter", "Archive lookups with no match.", s.misses);
    m("slot_archive_restores_total", "counter", "Successful restores from the archive.", s.restores);
    m("slot_archive_evictions_total", "counter", "Entries removed by the archive budget.", s.evictions);
    m("slot_archive_expired_total", "counter", "Entries removed by the archive TTL.", s.expired);
    m("slot_archive_failures_total", "counter", "Archive save/restore/lookup failures.", s.failures);
}

/// Outcome of an admin `action=pin|unpin` request, before it is turned into an HTTP status.
enum PinResult {
    Done,
    Missing,
    /// Pinning would exceed the policy's pin cap; the tuple is `(after, cap)` in bytes.
    OverCap { after: u64, cap: u64 },
    Failed(anyhow::Error),
}

/// An explicit slot-file operation requested by the admin HTTP routes.
enum SlotAction {
    Save { slot: usize, path: PathBuf, owner: u64 },
    Restore { slot: usize, path: PathBuf, force: bool },
    Erase { slot: usize },
    /// Write the slot to the conversation archive (no filename).
    Checkpoint { slot: usize },
}

/// Checks a path `/api/load` was given: a full path to a GGUF file. Only the first four bytes are read, so a caller
/// learns no more than whether a path is a GGUF file.
fn gguf_file(p: &Path) -> anyhow::Result<()> {
    anyhow::ensure!(p.is_absolute(), "{}: give the full path of the file", p.display());
    anyhow::ensure!(!p.is_dir(), "{} is a folder. Select the .gguf file inside it.", p.display());
    let mut magic = [0; 4];
    std::fs::File::open(p).and_then(|mut f| f.read_exact(&mut magic)).with_context(|| p.display().to_string())?;
    anyhow::ensure!(&magic == b"GGUF", "{}: not a GGUF file", p.display());
    Ok(())
}

/// What a request thread asks of the model's thread under `--parallel` (`Serving::serve_slots`).
enum Job {
    /// `prefill_cached` in a free slot; answers the logits, the tokens reused, the slot and when the prefill began.
    /// `gone` is set when the client leaves while the chat waits for a slot; the chat is then dropped.
    Chat { ids: Vec<u32>, sys: usize, keep: usize, owner: u64, conversation: Option<String>, effort: Option<&'static str>, #[cfg(feature = "cvec")] cvec: bool, gone: std::sync::Arc<std::sync::atomic::AtomicBool>, back: std::sync::mpsc::Sender<anyhow::Result<(Vec<f32>, usize, usize, Instant)>> },
    /// `prefill_image_with` in a free slot, answered as `Chat`.
    Image { p: vision::Prompt, embs: Vec<Vec<Vec<f32>>>, hashes: Vec<u64>, sys: usize, keep: usize, owner: u64, #[cfg(feature = "cvec")] cvec: bool, gone: std::sync::Arc<std::sync::atomic::AtomicBool>, back: std::sync::mpsc::Sender<anyhow::Result<(Vec<f32>, usize, usize, Instant)>> },
    /// One decode step in a slot the request holds; answers the greedy next token and the logits if `logits`.
    Step { slot: usize, token: u32, logits: bool, back: std::sync::mpsc::Sender<anyhow::Result<(u32, Vec<f32>)>> },
    /// One speculative decode step in a slot the request holds: with an MTP head `GpuModel::spec_step` drafts from
    /// `token` using hidden row `row`, verifies the draft on the model thread, rolls back a rejected suffix and returns
    /// the accepted tokens (starting with `token`), the next token to feed, the sampler carrying the RNG/penalty state
    /// and the hidden row the next step continues from; without one, `ngram_spec_step` drafts with the slot's ngram
    /// drafter (the returned row is 0). The sampler moves with the job because the model thread samples the verify; it
    /// comes back even when no draft was made.
    SpecStep { slot: usize, token: u32, row: usize, sampler: Sampler,
               back: std::sync::mpsc::Sender<anyhow::Result<(Vec<u32>, u32, Sampler, usize)>> },
    /// Speculative verification in a slot the request holds: run `tokens` in one forward and answer the logits of each
    /// position (an empty list when `logits` is false, though the model still verifies). Like `Step`, this advances the
    /// slot's position and history by `tokens.len()`; the request thread then samples/accepts and sends `Rollback` for
    /// any rejected suffix. Queued apart from `Step` so that it never shares a forward with normal decode.
    #[allow(dead_code)] // Wired into the request thread's K4v decode loop in the next milestone.
    Verify { slot: usize, tokens: Vec<u32>, logits: bool, back: std::sync::mpsc::Sender<anyhow::Result<Vec<Vec<f32>>>> },
    /// Drop the suffix of the last `Verify` in a slot: keep the `keep` tokens that began at position `start`, where
    /// `start` is the slot's position before that verify (`GpuModel::rollback`). The request holds the slot.
    #[allow(dead_code)] // Wired into the request thread's K4v decode loop in the next milestone.
    Rollback { slot: usize, start: usize, keep: usize, back: std::sync::mpsc::Sender<anyhow::Result<()>> },
    /// The request is done with its slot.
    Done(usize),
    /// Explicit slot save/restore/erase; answered with the JSON body of the HTTP route.
    SlotControl { action: SlotAction, back: std::sync::mpsc::Sender<anyhow::Result<Value>> },
    /// `POST /slots/{id}` (`slot_action`), refused while a request holds the slot.
    Slot { slot: usize, action: String, file: Option<(String, PathBuf)>, owner: u64, back: std::sync::mpsc::Sender<anyhow::Result<serde_json::Value>> },
    /// `POST /v1/vram` (`GpuModel::vram_reserve`), between two decode steps.
    Vram { reserve: Option<usize>, back: std::sync::mpsc::Sender<anyhow::Result<serde_json::Value>> },
}

/// The per-request runtime control-vector setting of a scheduler job (`false` without the feature).
#[cfg(feature = "cvec")]
fn job_cvec(j: &Job) -> bool {
    match j { Job::Chat { cvec, .. } | Job::Image { cvec, .. } => *cvec, _ => false }
}
#[cfg(not(feature = "cvec"))]
fn job_cvec(_: &Job) -> bool { false }

/// Save, restore or erase slot `id`'s cached prompt; answers as llama-server does.
fn slot_action(g: &mut GpuModel, id: usize, action: &str, file: Option<(String, PathBuf)>, _owner: u64) -> anyhow::Result<serde_json::Value> {
    let t = Instant::now();
    let ms = || t.elapsed().as_secs_f64() * 1e3;
    Ok(match (action, file) {
        ("save", Some((f, p))) => {
            // The fork's slot file stores the live state; `save_slot_file` reports the bytes written, and the
            // token count comes from the slot being saved (upstream's `save_slot` returned both).
            let n = g.slot_tokens(id).len();
            let bytes = g.save_slot_file(id, &p)?;
            say!("slot {id}: saved {n} tokens to {}", p.display());
            json!({"id_slot": id, "filename": f, "n_saved": n, "n_written": bytes, "timings": {"save_ms": ms()}})
        }
        ("restore", Some((f, p))) => {
            let n = g.restore_slot_file(id, &p, true)?;
            say!("slot {id}: restored {n} tokens from {}", p.display());
            json!({"id_slot": id, "filename": f, "n_restored": n, "n_read": std::fs::metadata(&p).map_or(0, |m| m.len()), "timings": {"restore_ms": ms()}})
        }
        _ => json!({"id_slot": id, "n_erased": g.erase_slot(id)?}),
    })
}

/// A request's handle on the model under `--parallel`; dropping it frees the slot.
/// `conn` is the request's connection, watched while the chat waits for a slot; `started` is when the model took
/// the chat, after that wait. `spec` enables speculative decode for this request's slot (MTP, or K4v with an ngram
/// `--spec-type`); `row` is the MTP hidden row the next `spec_step` continues from.
struct Client { tx: std::sync::mpsc::Sender<Job>, slot: Option<usize>, owner: u64, conversation: Option<String>, #[cfg(feature = "cvec")] cvec: bool, conn: Option<TcpStream>, started: Option<Instant>, spec: bool, row: usize }

impl Client {
    fn chat(&mut self, ids: &[u32], sys: usize, keep: usize, effort: Option<&'static str>) -> anyhow::Result<(Vec<f32>, usize)> {
        let ids = ids.to_vec();
        let conversation = self.conversation.clone();
        #[cfg(feature = "cvec")] let cvec = self.cvec;
        self.submit(|owner, gone, back| Job::Chat { ids, sys, keep, owner, conversation, effort, #[cfg(feature = "cvec")] cvec, gone, back })
    }
    fn chat_image(&mut self, p: &vision::Prompt, embs: &[Vec<Vec<f32>>], hashes: &[u64], sys: usize, keep: usize) -> anyhow::Result<(Vec<f32>, usize)> {
        let (p, embs, hashes) = (p.clone(), embs.to_vec(), hashes.to_vec());
        #[cfg(feature = "cvec")] let cvec = self.cvec;
        self.submit(|owner, gone, back| Job::Image { p, embs, hashes, sys, keep, owner, #[cfg(feature = "cvec")] cvec, gone, back })
    }

    /// Send one explicit slot operation to the model thread and wait for its JSON answer.
    fn control(&mut self, job: impl FnOnce(std::sync::mpsc::Sender<anyhow::Result<Value>>) -> Job) -> anyhow::Result<Value> {
        let (back, r) = std::sync::mpsc::channel();
        self.tx.send(job(back)).map_err(|_| anyhow::anyhow!("model gone"))?;
        r.recv()?
    }
    fn slot_save(&mut self, slot: usize, path: PathBuf, owner: u64) -> anyhow::Result<Value> {
        self.control(|back| Job::SlotControl { action: SlotAction::Save { slot, path, owner }, back })
    }
    fn slot_restore(&mut self, slot: usize, path: PathBuf, force: bool) -> anyhow::Result<Value> {
        self.control(|back| Job::SlotControl { action: SlotAction::Restore { slot, path, force }, back })
    }
    fn slot_erase(&mut self, slot: usize) -> anyhow::Result<Value> {
        self.control(|back| Job::SlotControl { action: SlotAction::Erase { slot }, back })
    }
    fn slot_checkpoint(&mut self, slot: usize) -> anyhow::Result<Value> {
        self.control(|back| Job::SlotControl { action: SlotAction::Checkpoint { slot }, back })
    }
    /// Send a prompt job and wait for its slot.
    fn submit(&mut self, job: impl FnOnce(u64, std::sync::Arc<std::sync::atomic::AtomicBool>, std::sync::mpsc::Sender<anyhow::Result<(Vec<f32>, usize, usize, Instant)>>) -> Job)
        -> anyhow::Result<(Vec<f32>, usize)> {
        if let Some(s) = self.slot.take() { let _ = self.tx.send(Job::Done(s)); }
        let (back, r) = std::sync::mpsc::channel();
        let gone = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        self.tx.send(job(self.owner, gone.clone(), back)).map_err(|_| anyhow::anyhow!("model gone"))?;
        let (logits, reused, s, started) = loop {
            match r.recv_timeout(Duration::from_millis(250)) {
                Ok(x) => break x?,
                // A client that left is flagged, and the wait goes on: the model drops the chat if it is still queued
                // (the channel closes), or sends its slot if the prefill already started, which `handle` then frees.
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => if !gone.load(Relaxed) && self.conn.as_ref().is_some_and(serve::gone) {
                    gone.store(true, Relaxed);
                },
                Err(_) if gone.load(Relaxed) => anyhow::bail!("client closed the connection"),
                Err(_) => anyhow::bail!("model gone"),
            }
        };
        (self.slot, self.started) = (Some(s), Some(started));
        // A new chat starts from the prefill's logits, so the MTP draft path begins at row 0.
        self.row = 0;
        Ok((logits, reused))
    }
    fn step(&mut self, token: u32, logits: bool) -> anyhow::Result<(u32, Vec<f32>)> {
        let slot = self.slot.context("step before chat")?;
        // A plain step does not run the MTP head, so its draft row is stale: the next spec step starts over.
        self.row = 0;
        let (back, r) = std::sync::mpsc::channel();
        self.tx.send(Job::Step { slot, token, logits, back }).map_err(|_| anyhow::anyhow!("model gone"))?;
        r.recv()?
    }
    /// Whether this request's slot does speculative decode (`Sched::run_spec`).
    fn spec(&self) -> bool { self.spec }
    /// Run one speculative decode step in this client's slot: the model thread drafts from `token` (MTP from hidden
    /// row `row`, or the slot's ngram drafter), verifies the draft, rolls back what the sampler rejects and answers the
    /// accepted tokens (starting with `token`), the next token to feed, the sampler with its updated RNG/penalty state
    /// and the hidden row to continue from (stored for the next call). The slot stays held for the whole call, so no
    /// `Step` for it runs in between. If the slot cannot draft (no MTP head and no ngram drafter) the error is
    /// [`NoSpecDrafter`], raised before any sequence state changes: `decode` falls back to one-token steps.
    fn spec_step(&mut self, token: u32, sampler: Sampler) -> anyhow::Result<(Vec<u32>, u32, Sampler)> {
        let slot = self.slot.context("spec step before chat")?;
        let (back, r) = std::sync::mpsc::channel();
        self.tx.send(Job::SpecStep { slot, token, row: self.row, sampler, back }).map_err(|_| anyhow::anyhow!("model gone"))?;
        let (toks, next, sampler, row) = r.recv()??;
        self.row = row;
        Ok((toks, next, sampler))
    }
    /// Run `tokens` through this client's slot in one verify forward (see `Job::Verify`); answers the logits of every
    /// position, or an empty list when `logits` is false. This **advances** the slot's position and history by
    /// `tokens.len()`; after sampling, the caller must `rollback` any rejected suffix before the next model job.
    /// `start` for that rollback is this slot's position before the call (the request thread's count of prompt plus
    /// accepted tokens fed so far).
    #[allow(dead_code)] // Wired into the request thread's K4v decode loop in the next milestone.
    fn verify(&mut self, tokens: &[u32], logits: bool) -> anyhow::Result<Vec<Vec<f32>>> {
        let slot = self.slot.context("verify before chat")?;
        let (back, r) = std::sync::mpsc::channel();
        self.tx.send(Job::Verify { slot, tokens: tokens.to_vec(), logits, back }).map_err(|_| anyhow::anyhow!("model gone"))?;
        r.recv()?
    }
    /// Keep only the first `keep` tokens of the verify that began at `start` in this client's slot (`keep >= 1`,
    /// `start + keep <=` the slot's current position). Call it after sampling when the rejected draft suffix is not the
    /// last accepted token; without it the slot's history/KV/recurrent state keeps the whole verify.
    #[allow(dead_code)] // Wired into the request thread's K4v decode loop in the next milestone.
    fn rollback(&mut self, start: usize, keep: usize) -> anyhow::Result<()> {
        let slot = self.slot.context("rollback before chat")?;
        let (back, r) = std::sync::mpsc::channel();
        self.tx.send(Job::Rollback { slot, start, keep, back }).map_err(|_| anyhow::anyhow!("model gone"))?;
        r.recv()?
    }
}

impl Drop for Client {
    fn drop(&mut self) { if let Some(s) = self.slot { let _ = self.tx.send(Job::Done(s)); } }
}

/// The slot has no ngram drafter, so a `Job::SpecStep` cannot run. `Sched::run_spec` checks this before it touches the
/// slot, so `decode` may safely retry the same token with a plain `Step`; the type lets it tell that case apart from a
/// forward that failed after the slot had already moved.
#[derive(Debug)]
struct NoSpecDrafter(usize);

impl std::fmt::Display for NoSpecDrafter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "slot {} has no speculative drafter (no MTP head, and its ngram drafter is gone: `--spec-type` is off or its cache was reclaimed)", self.0)
    }
}

impl std::error::Error for NoSpecDrafter {}

/// Whether a request on the `--parallel` slot path uses speculative decode: several slots and an MTP head
/// (`--mtp`) or an ngram `--spec-type`. MTP runs the serial `spec_step` path one slot at a time under the scheduler.
fn wants_parallel_spec(parallel: usize, spec_type: &str, mtp: usize) -> bool { parallel > 1 && (mtp > 0 || spec_type != "none") }

/// The model thread's view of the slots under `--parallel` (`Serving::serve_slots`).
#[derive(Default)]
struct Sched {
    /// Slots held by a request, and when each was last freed (the least recently used goes first).
    held: Vec<bool>,
    /// Slots whose prompt is being prefilled now (held while the prefill runs).
    prefill: Vec<bool>,
    freed: Vec<u64>,
    tick: u64,
    /// The key that holds each slot (`Client::owner`).
    who: Vec<u64>,
    /// The conversation that holds each slot (`Client::conversation`); `None` keeps the old token-only matching.
    conversation: Vec<Option<String>>,
    /// Chat jobs waiting for a free slot, and decode steps waiting for a forward (since the first came).
    chats: std::collections::VecDeque<Job>,
    steps: Vec<(usize, u32, bool, std::sync::mpsc::Sender<anyhow::Result<(u32, Vec<f32>)>>)>,
    /// Speculative `Job::Verify`/`Job::Rollback` jobs, in arrival order and apart from `steps`: `run` drains these
    /// one at a time, synchronously, before any batched forward, so a verify never interleaves with `step_rows`.
    spec: std::collections::VecDeque<Job>,
    since: Option<Instant>,
    /// `Job::Slot`/`Job::Vram`, run before the next prefill.
    slot_jobs: Vec<Job>,
    /// Explicit slot operations, deferred while their slot is held or prefilling.
    controls: std::collections::VecDeque<Control>,
    /// Restored slots that must not be reclaimed by `kv_grow_unified` while idle.
    pinned: Vec<bool>,
    /// Canonical Qwen4 reasoning-effort variant of each slot's successfully installed chat state (`None` after a
    /// failed prefill, an image prompt, erase or an explicit/archive restore).
    variant: Vec<Option<&'static str>>,
    /// The variant already snapshotted into L2 for each slot's current resident saved state (park once per state).
    variant_parked: Vec<Option<&'static str>>,
    /// Last variant successfully prefilled per `(owner, conversation)` scope, bounded to scopes a slot still holds.
    scope_variant: std::collections::HashMap<(u64, Option<String>), &'static str>,
    /// `--slot-archive-dir`: shared with the serving loop (None: the archive is off).
    archive: Option<ArchiveHandle>,
}

enum Control { Action(SlotAction, std::sync::mpsc::Sender<anyhow::Result<Value>>) }

/// Check a `Job::Verify` batch against the model's per-forward limit before the slot is touched.
fn check_verify(nt: usize, tmax: usize) -> anyhow::Result<()> {
    anyhow::ensure!((1..=tmax).contains(&nt), "verify: {nt} tokens (1 to {tmax})");
    Ok(())
}

/// Check a `Job::Rollback` against the slot's current position before it is touched: `keep` must be at least one token,
/// fit in one verify batch, and stay inside the history that ends at `pos`. `GpuModel::rollback` checks the same
/// bounds plus its recurrent snapshots; the scheduler checks them first so an invalid job changes nothing.
fn check_rollback(pos: usize, start: usize, keep: usize, tmax: usize) -> anyhow::Result<()> {
    anyhow::ensure!(keep >= 1, "rollback: keep 0 of verify at {start}");
    anyhow::ensure!(keep <= tmax, "rollback: keep {keep} of verify at {start} (at most {tmax} tokens per verify)");
    anyhow::ensure!(start.checked_add(keep).is_some_and(|end| end <= pos),
        "rollback: keep {keep} of verify at {start} (pos {pos})");
    Ok(())
}

impl Sched {
    /// How long a decode step waits for the other decoding slots' steps to share its forward.
    const GATHER: Duration = Duration::from_millis(2);

    fn decoding(&self) -> usize { self.held.iter().filter(|&&h| h).count() }

    /// Slots a request holds or is prefilling now; `GpuModel` may reclaim only from the others.
    fn active(&self) -> Vec<bool> {
        (0..self.held.len()).map(|i| self.held[i] || self.prefill[i] || self.pinned.get(i).copied().unwrap_or(false)).collect()
    }

    /// Whether any queued decode step or speculative job (`SpecStep`/`Verify`/`Rollback`) still targets `slot`.
    fn has_queued_work(&self, slot: usize) -> bool {
        self.steps.iter().any(|s| s.0 == slot)
            || self.spec.iter().any(|j| match j {
                Job::SpecStep { slot: s, .. } | Job::Verify { slot: s, .. } | Job::Rollback { slot: s, .. } => *s == slot,
                _ => false,
            })
    }

    /// The queued chat to start next: the one whose key holds the fewest slots, the oldest among those, so that one
    /// customer's burst of requests does not hold back the others'. With one key (or none) it is the oldest.
    fn next_chat(&self) -> Option<usize> {
        let holds = |o: u64| self.held.iter().zip(&self.who).filter(|&(&h, &w)| h && w == o).count();
        (0..self.chats.len()).min_by_key(|&j| (if let Job::Chat { owner, .. } | Job::Image { owner, .. } = &self.chats[j] { holds(*owner) } else { usize::MAX }, j))
    }

    /// How long to wait for jobs: until the steps of all decoding slots are in, at most `GATHER` after the first.
    fn wait(&self) -> Duration {
        match self.since {
            Some(t) if self.steps.len() < self.decoding() => Self::GATHER.saturating_sub(t.elapsed()),
            Some(_) => Duration::ZERO,
            None => Duration::from_millis(5),
        }
    }

    /// Take the jobs that come within `wait`.
    fn take(&mut self, jobs: &std::sync::mpsc::Receiver<Job>, wait: Duration, g: &GpuModel, stats: &std::sync::Mutex<serve::Stats>) {
        let mut got: Vec<Job> = jobs.recv_timeout(wait).into_iter().collect();
        got.extend(jobs.try_iter());
        if got.iter().any(|j| matches!(j, Job::Done(_))) { checkpoint_profiles(g); }
        for j in got {
            match j {
                Job::Done(s) => {
                    let mut st = stats.lock().unwrap();
                    if s < st.slot_list.len() { st.slot_list[s] = idle_slot(g, s); }
                    drop(st);
                    self.held[s] = false; self.tick += 1; self.freed[s] = self.tick;
                }
                Job::Step { slot, token, logits, back } => { self.since.get_or_insert_with(Instant::now); self.steps.push((slot, token, logits, back)); }
                j @ (Job::Verify { .. } | Job::Rollback { .. } | Job::SpecStep { .. }) => self.spec.push_back(j),
                Job::SlotControl { action, back } => self.controls.push_back(Control::Action(action, back)),
                j @ (Job::Slot { .. } | Job::Vram { .. }) => self.slot_jobs.push(j),
                c => self.chats.push_back(c),
            }
        }
    }

    fn ready(&self) -> bool { self.since.is_some_and(|t| self.steps.len() >= self.decoding() || t.elapsed() >= Self::GATHER) }

    /// Whether a verify/rollback is waiting (the serving loop runs the scheduler for it even with no steps queued).
    fn spec_pending(&self) -> bool { !self.spec.is_empty() }

    /// Run the queued verifies/rollbacks/spec-steps, one at a time and synchronously, before the next batched forward.
    /// A failure goes back to its requester only: the scheduler keeps serving the other slots and a later chat
    /// resets/reuses the failed slot as usual.
    ///
    /// The slot stays held by its request for the whole verify → sample → rollback sequence (`held[slot]`), so no chat
    /// can take it and a `Client` never has a `Step` and a `Verify` in flight at once. A queued step for the same slot
    /// would break that contract, so the job is rejected before the model runs instead of corrupting the position.
    ///
    /// `SpecStep` runs a whole K4v step (draft, verify, rollback, accept) for one slot, so the other slots wait for
    /// it: phase 1 trades batched decode throughput on busy servers for a single-slot mode that reuses the existing,
    /// tested path. `docs/PARALLEL-SPEC.md` §6 has the batched `verify_rows` follow-up.
    fn spec_jobs(&mut self, g: &mut GpuModel) {
        let n = self.held.len();
        while let Some(job) = self.spec.pop_front() {
            match job {
                Job::Verify { slot, tokens, logits, back } => {
                    let _ = back.send(self.run_verify(g, slot, &tokens, logits, n));
                }
                Job::Rollback { slot, start, keep, back } => {
                    let _ = back.send(self.run_rollback(g, slot, start, keep, n));
                }
                Job::SpecStep { slot, token, row, sampler, back } => {
                    let _ = back.send(self.run_spec(g, slot, token, row, sampler, n));
                }
                _ => unreachable!("only verify/rollback/spec-step jobs are queued here"),
            }
        }
    }

    fn run_verify(&self, g: &mut GpuModel, slot: usize, tokens: &[u32], logits: bool, n: usize)
        -> anyhow::Result<Vec<Vec<f32>>> {
        anyhow::ensure!(slot < n, "verify: invalid slot {slot}");
        anyhow::ensure!(self.held[slot], "verify: slot {slot} is not held by a request");
        anyhow::ensure!(!self.steps.iter().any(|s| s.0 == slot), "verify: slot {slot} has a queued decode step");
        check_verify(tokens.len(), g.tmax())?;
        g.use_slot(slot);
        let rows = g.verify(tokens)?;
        Ok(if logits { rows } else { vec![] })
    }

    fn run_rollback(&self, g: &mut GpuModel, slot: usize, start: usize, keep: usize, n: usize) -> anyhow::Result<()> {
        anyhow::ensure!(slot < n, "rollback: invalid slot {slot}");
        anyhow::ensure!(self.held[slot], "rollback: slot {slot} is not held by a request");
        anyhow::ensure!(!self.steps.iter().any(|s| s.0 == slot), "rollback: slot {slot} has a queued decode step");
        check_rollback(g.slot_pos(slot), start, keep, g.tmax())?;
        g.use_slot(slot);
        g.rollback(start, keep)
    }

    /// One speculative step for a held slot. With an MTP head, `GpuModel::spec_step` drafts from the slot's hidden
    /// row `row`, verifies `[token, drafts..]`, rolls back the rejected suffix and returns the accepted tokens, the
    /// next token and the row to continue from. Without one, `GpuModel::ngram_spec_step` drafts with the slot's own
    /// ngram drafter (the returned row stays 0). The passed sampler is moved in and returned with its RNG and penalty
    /// state advanced exactly as the model thread used it, so the request thread's token stream stays
    /// distribution-correct.
    ///
    /// Every check that can fail without changing sequence state runs first; the missing-drafter case is
    /// [`NoSpecDrafter`], which the request thread turns into the normal one-token path.
    fn run_spec(&self, g: &mut GpuModel, slot: usize, token: u32, row: usize, mut sampler: Sampler, n: usize)
        -> anyhow::Result<(Vec<u32>, u32, Sampler, usize)> {
        anyhow::ensure!(slot < n, "spec step: invalid slot {slot}");
        anyhow::ensure!(self.held[slot], "spec step: slot {slot} is not held by a request");
        anyhow::ensure!(!self.steps.iter().any(|s| s.0 == slot), "spec step: slot {slot} has a queued decode step");
        let mtp = g.mtp_active();
        if !mtp && !g.slot_ngram_any(slot) { return Err(anyhow::Error::new(NoSpecDrafter(slot))); }
        g.use_slot(slot);
        // A plain `Step` (a grammar/logit_bias reply, or the thinking-budget close tokens) advances the slot's history
        // without telling its drafter. Re-seat a drafter that fell behind so drafting keeps using the real context;
        // this only affects which drafts are proposed, never the accepted stream.
        let stale = g.ngram.as_ref().is_some_and(|ng| ng.history.as_slice() != g.slot_tokens(slot));
        if stale {
            let hist = g.slot_tokens(slot).to_vec();
            if let Some(ng) = g.ngram.as_mut() { ng.begin(&hist); }
        }
        if mtp {
            // With both `--mtp` and `--spec-type`, the hybrid path uses a strong ngram draft first and falls back to
            // the MTP head; MTP alone skips the ngram drafter.
            if g.ngram.is_some() {
                let (toks, next, rw) = g.hybrid_spec_step(token, row, &mut sampler)?;
                return Ok((toks, next, sampler, rw));
            }
            let (toks, next, rw) = g.spec_step(token, row, &mut sampler)?;
            return Ok((toks, next, sampler, rw));
        }
        let (toks, next) = g.ngram_spec_step(token, &mut sampler)?;
        Ok((toks, next, sampler, 0))
    }

    /// Run queued slot-file operations whose slot is idle; keep the others for the next loop. The model thread is
    /// blocked while a save/restore streams (an explicit admin action).
    fn controls(&mut self, g: &mut GpuModel) {
        if self.controls.is_empty() { return; }
        let mut deferred = std::collections::VecDeque::new();
        let ops: Vec<Control> = self.controls.drain(..).collect();
        for c in ops {
            match c {
                Control::Action(action, back) => {
                    let slot = match &action {
                        SlotAction::Save { slot, .. } | SlotAction::Restore { slot, .. } | SlotAction::Erase { slot }
                            | SlotAction::Checkpoint { slot } => *slot,
                    };
                    if slot >= self.held.len() {
                        let _ = back.send(Err(anyhow::anyhow!("Invalid slot ID")));
                        continue;
                    }
                    if self.held[slot] || self.prefill[slot] {
                        deferred.push_back(Control::Action(action, back));
                        continue;
                    }
                    let t = Instant::now();
                    let r = (|| -> anyhow::Result<Value> { match action {
                        SlotAction::Save { slot, path, owner } => {
                            let n = g.slot_tokens(slot).len();
                            g.owner = owner;
                            g.set_active(&self.active());
                            g.save_slot_file(slot, &path).map(|bytes| json!({
                                "id_slot": slot,
                                "filename": path.file_name().and_then(|s| s.to_str()).unwrap_or_default(),
                                "n_saved": n,
                                "n_written": bytes,
                                "timings": {"save_ms": t.elapsed().as_secs_f64() * 1e3},
                            }))
                        }
                        SlotAction::Restore { slot, path, force } => {
                            self.pinned[slot] = true;
                            g.set_active(&self.active());
                            match g.restore_slot_file(slot, &path, force) {
                                Ok(bytes) => {
                                    let n = g.slot_tokens(slot).len();
                                    // A v1 file carries only its owner: the restored state is unscoped.
                                    self.who[slot] = g.slot_owner(slot);
                                    self.conversation[slot] = g.slot_conversation(slot).map(str::to_string);
                                    // A restored file has no reasoning-variant tag; clear the slot's old tracking.
                                    if let Some(v) = self.variant.get_mut(slot) { *v = None; }
                                    if let Some(p) = self.variant_parked.get_mut(slot) { *p = None; }
                                    prune_scope_variants(self);
                                    Ok(json!({
                                        "id_slot": slot,
                                        "filename": path.file_name().and_then(|s| s.to_str()).unwrap_or_default(),
                                        "n_restored": n,
                                        "n_read": bytes,
                                        "timings": {"restore_ms": t.elapsed().as_secs_f64() * 1e3},
                                    }))
                                }
                                Err(e) => {
                                    self.pinned[slot] = false;
                                    g.set_active(&self.active());
                                    Err(e)
                                }
                            }
                        }
                        SlotAction::Erase { slot } => {
                            let n = g.erase_slot(slot)?;
                            self.pinned[slot] = false;
                            self.who[slot] = 0;
                            self.conversation[slot] = None;
                            if let Some(v) = self.variant.get_mut(slot) { *v = None; }
                            if let Some(p) = self.variant_parked.get_mut(slot) { *p = None; }
                            prune_scope_variants(self);
                            g.set_active(&self.active());
                            Ok(json!({"id_slot": slot, "n_erased": n}))
                        }
                        SlotAction::Checkpoint { slot } => {
                            let Some(archive) = &self.archive else {
                                anyhow::bail!("This server does not support the slot archive. Start it with `--slot-archive-dir`");
                            };
                            let pin = self.pinned[slot];
                            self.pinned[slot] = true;
                            g.set_active(&self.active());
                            let target = g.current_slot();
                            let busy = self.held.get(slot).copied().unwrap_or(false) || self.prefill.get(slot).copied().unwrap_or(false);
                            let conversation = g.slot_conversation(slot).map(str::to_string);
                            let r = checkpoint_slot_sync(archive, g, slot, target, "checkpoint", busy, conversation.as_deref());
                            self.pinned[slot] = pin;
                            g.set_active(&self.active());
                            match r? {
                                Some(cp) => Ok(json!({
                                    "id_slot": slot,
                                    "id": cp.id,
                                    "n_saved": cp.n_saved,
                                    "n_written": cp.n_written,
                                    "timings": {"save_ms": cp.save_ms},
                                })),
                                None => anyhow::bail!("slot {slot} has nothing to checkpoint (empty, partial, image or under --slot-archive-min-tokens)"),
                            }
                        }
                    } })();
                    let _ = back.send(r);
                }
            }
        }
        self.controls = deferred;
    }

    /// The one queued speculative job a copy yield may service. Only `SpecStep` is wired into the request threads
    /// today, so `Verify`/`Rollback` stay queued for the normal serving loop; a job is eligible only for a held slot
    /// other than the one being copied, with no ordinary step queued for that slot. This keeps the same per-slot
    /// order and the same protection as [`Self::run_spec`], without making a spec-only queue depend on `since`.
    fn yield_spec_at(&self, saving: usize) -> Option<usize> {
        let n = self.held.len();
        self.spec.iter().position(|j| match j {
            Job::SpecStep { slot, .. } => *slot < n && *slot != saving && self.held[*slot]
                && !self.steps.iter().any(|s| s.0 == *slot),
            _ => false,
        })
    }

    /// Remove that one job; a yield services at most one speculative job per call (never the whole queue).
    fn take_yield_spec(&mut self, saving: usize) -> Option<Job> {
        let at = self.yield_spec_at(saving)?;
        self.spec.remove(at)
    }

    /// Service one eligible speculative job, with the protected target kept active before the model runs. Returns
    /// whether a job ran, so a yield can stop after its single job while the copy continues.
    fn yield_spec(&mut self, g: &mut GpuModel, saving: usize) -> bool {
        let Some(Job::SpecStep { slot, token, row, sampler, back }) = self.take_yield_spec(saving) else { return false; };
        let n = self.held.len();
        g.set_active(&self.active());
        let _ = back.send(self.run_spec(g, slot, token, row, sampler, n));
        true
    }

    /// The archive copy hook (docs/SLOT-ARCHIVE-PHASE2.md §5.2/§6): while the model thread copies the `saving` slot
    /// for a save or restore, service only the decode work of the other held slots: ordinary steps when their
    /// existing gather readiness is met, plus at most one eligible `SpecStep` per hook. A spec-only queue now makes
    /// progress too; it no longer waits for an unrelated ordinary step to make `ready()` true. Nothing is admitted
    /// and no prefill runs, so the queue keeps waiting until the normal loop; the saving slot is pinned by the caller,
    /// so `active` also keeps `kv_grow_unified` from reclaiming it. If a step for the saving slot is somehow pending
    /// (it should be free), stop yielding and leave it for the normal loop rather than run a forward over it.
    fn yield_between(&mut self, jobs: &std::sync::mpsc::Receiver<Job>, g: &mut GpuModel,
                     stats: &std::sync::Mutex<serve::Stats>, saving: usize) -> anyhow::Result<()> {
        let end = Instant::now() + Self::GATHER;
        let mut spec_done = false;
        while self.decoding() > 0 && Instant::now() < end {
            if self.steps.iter().any(|s| s.0 == saving) { break; }
            let left = end.saturating_duration_since(Instant::now());
            self.take(jobs, self.wait().min(left), g, stats);
            if self.steps.iter().any(|s| s.0 == saving) { break; }
            // Speculative work first, as in `run`: a queued step for its slot excludes it. The ordinary forward
            // below uses the unchanged `ready()` predicate; a spec-only queue has `since == None` but still runs.
            if !spec_done { spec_done = self.yield_spec(g, saving); }
            if self.ready() { self.run_steps(g); }
        }
        Ok(())
    }

    /// One forward over the oldest steps (with more than `STEP_ROWS` slots decoding, each waits its turn), in slot order
    /// (fewer graphs to capture).
    fn run(&mut self, g: &mut GpuModel) {
        g.set_active(&self.active());
        // A verify advances its slot's position and history, so it runs alone, before the forward below; the queue is
        // drained one job at a time (never interleaved with `step_rows`).
        self.spec_jobs(g);
        self.run_steps(g);
    }

    /// The ordinary forward used by `run` and by the copy-yield hook. The latter services at most one speculative
    /// job itself, so it must not let `run` drain the whole speculative queue inside one copy callback.
    fn run_steps(&mut self, g: &mut GpuModel) {
        // A verify may have run inside the gather window: do not start the forward with only some decoding slots in.
        if !self.ready() { return; }

        // The batched forwards reject an MTP head (`step_rows`) and the draft head's state is single-sequence:
        // run each queued decode step on its own slot, serially, exactly as `step_rows` would answer it. This is also
        // the path for grammar/logit_bias/thinking-budget requests, which bypass `spec_step`.
        if g.mtp_active() {
            let cap = rusting_strata::gpu_model::STEP_ROWS;
            let batch: Vec<_> = self.steps.drain(..self.steps.len().min(cap)).collect();
            self.since = if self.steps.is_empty() { None } else { Some(Instant::now() - Self::GATHER) };
            for (sl, token, want, back) in batch {
                g.use_slot(sl);
                let _ = back.send(g.step(token).map(|l| (rusting_strata::ops::argmax(&l) as u32, if want { l } else { vec![] })));
            }
            return;
        }
        // ponytail: fixed row count from which the GEMM forward (`step_batch`) replaces the matvec one; `calibrate`
        // should measure it per model and machine. STRATA_BATCH_MIN overrides. With experts 16: below it the step of
        // `STEP_ROWS` rows, whose missed experts the CPU worker runs beside the GPU, was faster (Qwen3.6-35B-A3B, RTX 3060).
        // Dense 4: at 4 rows step_batch took 15.9 ms against step_rows' 17.0 (Qwen3-4B Q4_K_M) and 29.4 against 36.9
        // (BF16), and from 5 rows step_rows needs two forwards.
        let min = std::env::var("STRATA_BATCH_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(if g.is_moe() { 16 } else { 4 });
        let big = g.batch_cap() > 0 && self.steps.len() >= min;
        let cap = if big { g.batch_cap() } else { rusting_strata::gpu_model::step_rows_max() };
        let batch: Vec<_> = self.steps.drain(..self.steps.len().min(cap)).collect();
        self.since = if self.steps.is_empty() { None } else { Some(Instant::now() - Self::GATHER) };
        // Shifted image slots and architectures without batched decode use the single-slot forward. The scheduler
        // may still serve multiple requests, interleaving their independent slot states.
        let (lone, mut batch): (Vec<_>, Vec<_>) = batch.into_iter().partition(|b| g.serial_decode_only() || g.slot_shifted(b.0));
        for (sl, token, want, back) in lone {
            g.use_slot(sl);
            let _ = back.send(g.step(token).map(|l| (rusting_strata::ops::argmax(&l) as u32, if want { l } else { vec![] })));
        }
        // A slot whose KV cannot grow for its token (no VRAM left) fails alone, not the whole forward.
        batch.retain(|b| match g.kv_step(b.0) { Ok(()) => true, Err(err) => { let _ = b.3.send(Err(err)); false } });
        if batch.is_empty() { return; }
        batch.sort_by_key(|s| s.0);
        // The batched forwards read the current slot's RoPE offset: make an unshifted slot current.
        g.use_slot(batch[0].0);
        let big = big && batch.len() >= min;
        if !big && batch.len() > rusting_strata::gpu_model::step_rows_max() {
            self.steps.extend(batch.drain(rusting_strata::gpu_model::step_rows_max()..));
            self.since = Some(Instant::now() - Self::GATHER);
        }
        let rows: Vec<_> = batch.iter().map(|b| (b.0, b.1, b.2)).collect();
        match if big { g.step_batch(&rows) } else { g.step_rows(&rows) } {
            Ok(rows) => for (b, l) in batch.into_iter().zip(rows) { let _ = b.3.send(Ok(l)); },
            Err(err) => for b in batch { let _ = b.3.send(Err(serve::copy_err(&err))); },
        }
    }
}

/// Affinity-selected free slot for a scheduled image prompt: the free slot whose saved state the prompt's cache
/// keys extend the furthest, else the least recently used one.
fn pick_image_slot(s: &Sched, g: &GpuModel, owner: u64, keys: &[u32], keep: usize, cvec: bool) -> Option<usize> {
    (0..g.slots()).filter(|&i| !s.held.get(i).copied().unwrap_or(true)).max_by_key(|&i| {
        let (sv, o) = g.slot_saved(i);
        let cv_ok = !g.has_cvec() || g.slot_saved_cvec(i) == cvec;
        (if o == owner && cv_ok && keys[..keep].starts_with(sv) { sv.len() } else { 0 },
         std::cmp::Reverse(s.freed.get(i).copied().unwrap_or(0)))
    })
}

/// Release scheduler-idle image-shifted slots before a unified-KV admission plan. An idle image-shifted slot
/// cannot be a normal unified-admission victim (shifted state is excluded fail-closed) and its M-RoPE rows are
/// never reusable for text. Release such idle slots before planning so a returning context whose preserved prefix
/// is in L2/L3 does not fail the plan with a forbidden shifted victim (issue #234 F5); text admission releases
/// every idle shifted slot, while image admission leaves its affinity-selected target untouched (`skip`).
fn release_idle_image_shifted_slots(s: &Sched, g: &mut GpuModel, admitted: &[(usize, Job)], skip: Option<usize>,
                                    admission: &str) {
    if !g.kv_unified() { return; }
    for i in 0..g.slots() {
        if Some(i) == skip { continue; }
        if sched_slot_idle(s, admitted, i) && g.slot_rope_offset(i) != 0 {
            match g.reset_idle_image_slot(i) {
                Ok(true) => say!("unified KV: released idle image-shifted slot {i} before {admission}"),
                Ok(false) => {}
                Err(e) => say!("unified KV: releasing idle image-shifted slot {i}: {e:#}"),
            }
        }
    }
}

/// Admit a scheduled unified-KV image job on its affinity-selected target slot `sl`: release only other
/// scheduler-idle image-shifted slots first, leaving `sl` itself untouched, then plan the whole prompt with the
/// live active set. The caller preserves the image source and parks/applies the accepted plan.
fn admit_image_request(s: &Sched, g: &mut GpuModel, admitted: &[(usize, Job)], sl: usize, prompt_len: usize)
    -> anyhow::Result<KvPlan>
{
    g.set_active(&s.active());
    release_idle_image_shifted_slots(s, g, admitted, Some(sl), "image admission");
    g.kv_admit_request(sl, prompt_len)
}

/// Route one scheduler whole-prompt admission result for `job`: an accepted plan is returned, or the original
/// error is sent back through the job's reply channel and the job is rejected. The caller leaves the slot/job state
/// untouched on rejection. Pure enough to test on the CPU without a model.
fn scheduler_admission_result(job: &Job, result: anyhow::Result<KvPlan>) -> Result<KvPlan, ()> {
    match result {
        Ok(plan) => Ok(plan),
        Err(err) => {
            if let Job::Chat { back, .. } | Job::Image { back, .. } = job { let _ = back.send(Err(err)); }
            Err(())
        }
    }
}

/// Revalidate the admitted unified plan's victims with the narrow S5b idle predicate, then apply the whole-prompt
/// reservation once. The model saves and pins the exact-scope L2 handle of every non-empty victim before shrinking
/// it; any miss/failure clears the reservation/quota claim so no guard leaks and no victim is touched.
fn park_and_apply_admission(s: &mut Sched, g: &mut GpuModel, slot: usize, plan: &KvPlan,
                            admitted: &[(usize, Job)]) -> anyhow::Result<()> {
    g.set_active(&s.active());
    if restore_blocked(Some(plan.victims.as_slice()), slot,
        |v| victim_eligible(s, g, admitted, v, slot))
    {
        g.kv_clear_request(slot);
        anyhow::bail!("unified KV: slot {slot} plan names a victim that is not an eligible idle saved slot");
    }
    if let Err(e) = g.kv_apply_request(slot, true) {
        g.kv_clear_request(slot);
        return Err(e);
    }
    Ok(())
}

impl Serving {
    /// `serve` with several slots (`--parallel`): each request runs `handle` on its own thread and sends its model
    /// work here, where prefills run one at a time (the decoding slots run between its chunks) and the decode steps of
    /// up to `TMAX` slots share a forward.
    fn serve_slots(&self, l: &mut Loaded, e: &Engine) -> Next {
        use std::sync::mpsc::{TryRecvError, channel};
        let Loaded { r, tok, tpl, jinja, jinja_template, jinja_source, name, target } = l;
        let Runner::Gpu(g) = r else { unreachable!() };
        let (tx, jobs) = channel::<Job>();
        let (next, live) = (std::sync::Mutex::new(None), std::sync::atomic::AtomicUsize::new(0));
        // `--auto-unload`: when the last chat request ended, and whether the loop ended for it.
        let (last, mut idle, mut wake) = (std::sync::Mutex::new(Instant::now()), false, None);
        let rx = self.rx.lock().unwrap();
        let n = g.slots();
        // Speculative decode for the request threads: several slots with an MTP head (`--mtp`) or an ngram
        // `--spec-type`. The model thread owns the per-slot drafters and MTP head; each `Client` asks for
        // `Job::SpecStep` with the hidden row its last step returned.
        let spec = wants_parallel_spec(e.parallel, &e.spec_type, e.mtp());
        // The scheduler's last-used order and per-slot conversations, kept after the scope for the shutdown checkpoint.
        let mut recency = Vec::new();
        let mut conversations = Vec::new();
        std::thread::scope(|sc| {
            // Owned here, so that a panic drops the queued jobs' reply channels and the request threads end (the
            // scope then joins them and the panic goes on).
            let (jobs, mut s) = (jobs, Sched { held: vec![false; n], prefill: vec![false; n], freed: vec![0; n], who: vec![0; n],
                conversation: vec![None; n], pinned: vec![false; n], variant: vec![None; n], variant_parked: vec![None; n],
                archive: self.archive.clone(), ..Default::default() });
            let mut open = true;
            loop {
                g.poll_spill_completions();
                while open && wake.is_none() && next.lock().unwrap().is_none() {
                    let parked = self.parked.lock().unwrap().take();
                    match parked.map_or_else(|| rx.try_recv(), Ok) {
                        // A chat request names another model: it waits while the replies in progress end.
                        Ok(x) if let Some(p) = self.other(&x.1, Some(target)) => { *self.parked.lock().unwrap() = Some(x); wake = Some(p); }
                        Ok((c, q, i, hold)) => {
                            live.fetch_add(1, Relaxed);
                            let (tx, tok, tpl, jinja, jinja_template, jinja_source, name, target, next, live, last) =
                                (tx.clone(), &**tok, *tpl, *jinja, jinja_template.clone(), jinja_source.clone(), name.clone(), target.clone(), &next, &live, &last);
                            sc.spawn(move || {
                                let chat = self.wants_model(&q);
                                let mut l = Loaded { r: Runner::Slot(Client { tx, slot: None, owner: 0, conversation: None, #[cfg(feature = "cvec")] cvec: self.cvec_on.load(Relaxed), conn: None, started: None, spec, row: 0 }), tok, tpl, jinja, jinja_template, jinja_source, name, target };
                                let mut nx = None;
                                // A panic still gives back the counts below, so the model thread can switch models.
                                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| handle(c, q, Some(&mut l), e, self, i, &mut nx)))
                                    .unwrap_or_else(|_| Err(anyhow::anyhow!("panicked")));
                                drop((l, hold));
                                self.waiting.fetch_sub(1, Relaxed);
                                if let Err(e) = res { say!("request {i}: {e:#}"); serve::exit_if_gpu_dead(&e); }
                                if let Some(action) = nx { queue_action(next, action); }
                                if chat { *last.lock().unwrap() = Instant::now(); }
                                live.fetch_sub(1, Relaxed);
                            });
                        }
                        Err(TryRecvError::Empty) => break,
                        Err(TryRecvError::Disconnected) => open = false,
                    }
                }
                if open && self.stopped() { say!("stopped"); open = false; }
                // Once a load or unload is requested, stop dispatching queued requests and drain every worker before
                // returning the action to the model loop. This keeps the runner alive through active generations.
                if (!open || wake.is_some() || next.lock().unwrap().is_some()) && live.load(Relaxed) == 0 { break; }
                // A request that comes now stays in the queue and loads the model again.
                if live.load(Relaxed) == 0 && self.idle.lock().unwrap().is_some_and(|d| last.lock().unwrap().elapsed() >= d) { idle = true; break; }
                s.take(&jobs, s.wait(), g, &self.stats);
                s.controls(g);
                for j in std::mem::take(&mut s.slot_jobs) {
                    match j {
                        Job::Slot { slot, action, file, owner, back } => {
                            let busy = s.held.get(slot).copied().unwrap_or(false);
                            let result = if busy { Err(anyhow::anyhow!("slot {slot} is busy with a request")) } else { slot_action(g, slot, &action, file, owner) };
                            if !busy && slot < n { self.stats.lock().unwrap().slot_list[slot] = idle_slot(g, slot); }
                            let _ = back.send(result);
                        }
                        Job::Vram { reserve, back } => { let _ = back.send(g.vram_reserve(reserve)); }
                        _ => unreachable!("only slot and vram jobs are queued here"),
                    }
                }
                // Prefill between decode steps, in the free slot whose saved state the prompt extends the furthest, else
                // the least recently used one.
                s.chats.retain(|j| !matches!(j, Job::Chat { gone, .. } | Job::Image { gone, .. } if gone.load(Relaxed)));
                // Models with a batched forward prefill the queued prompts together, one free slot each. A unified
                // KV budget grows one slot at a time, so its prompts are prefilled one at a time (decode still batches).
                let lim = if g.kv_unified() { 1 } else { g.batch_cap().max(1) };
                let fits = { let ctx = g.ctx(); move |c: &Job| matches!(c, Job::Chat { ids, .. } if ids.len() <= ctx) };
                let mut adm: Vec<(usize, Job)> = vec![];
                // Archive writes already made in this batch (a victim is never saved twice).
                let mut saved: std::collections::HashSet<usize> = std::collections::HashSet::new();
                // An image prompt runs alone, in the free slot whose saved state its cache keys extend the furthest
                // (the keys `prefill_image_with` matches), else the least recently used one. Taking the least
                // recently used slot outright sent every turn of a conversation that holds an image to another slot
                // than the one with its state: with several slots each turn prefilled from a stale or foreign state.
                if let Some(j) = s.next_chat().filter(|&j| matches!(s.chats[j], Job::Image { .. })) {
                    let Job::Image { p, hashes, keep, owner, .. } = &s.chats[j] else { unreachable!() };
                    let cvec = job_cvec(&s.chats[j]);
                    let keep = if hashes.len() == p.images.len() { (*keep).min(p.ids.len() - 1) } else { 0 };
                    let keys = p.cache_keys(hashes);
                    let prompt_len = p.ids.len();
                    let pick = pick_image_slot(&s, g, *owner, &keys, keep, cvec);
                    if let Some(sl) = pick {
                        let job = s.chats.remove(j).unwrap();
                        match scheduler_admission_result(&job, admit_image_request(&s, g, &adm, sl, prompt_len)) {
                            Ok(plan) => {
                                // Capture the image slot's stable saved boundary before the admission plan can
                                // resize/reclaim it (issue #234). Idempotent with `prefill_image_body`.
                                if let Err(e) = g.preserve_image_source(sl) {
                                    detail!("image source: slot {sl} preservation failed: {e:#}");
                                }
                                match park_and_apply_admission(&mut s, g, sl, &plan, &adm) {
                                    Ok(()) => { s.pinned[sl] = false; adm.push((sl, job)); }
                                    Err(err) => { let _ = scheduler_admission_result(&job, Err(err)); }
                                }
                            }
                            Err(()) => {}
                        }
                    }
                }
                while adm.len() < lim && !matches!(adm.first(), Some((_, Job::Image { .. }))) {
                    // A returning chat matching a pending image-source S5c spill is deferred while the bounded
                    // worker commits it: leave it queued, keep serving the other slots, and never hold the archive
                    // lock while waiting. Other queued chats keep their usual oldest/fewest-held order.
                    let holds = |o: u64| s.held.iter().zip(&s.who).filter(|&(&h, &w)| h && w == o).count();
                    let Some(j) = (0..s.chats.len()).filter(|&i| match &s.chats[i] {
                        Job::Chat { ids, keep, owner, conversation, .. } =>
                            !g.image_preservation_pending_for_cvec(*owner, conversation.as_deref(), job_cvec(&s.chats[i]), ids, *keep),
                        _ => true,
                    }).min_by_key(|&i| (match &s.chats[i] {
                        Job::Chat { owner, .. } | Job::Image { owner, .. } => holds(*owner),
                        _ => usize::MAX,
                    }, i)) else { break };
                    if !adm.is_empty() && !(fits(&s.chats[j]) && fits(&adm[0].1)) { break; }
                    let Job::Chat { ids, keep, owner, conversation, .. } = &s.chats[j] else { break };
                    // Copy the scalars so the borrow of `s.chats` ends before the admission/archive hooks need `&mut s`.
                    let (owner, keep, conversation) = (*owner, *keep, conversation.clone());
                    let cvec = job_cvec(&s.chats[j]);
                    release_idle_image_shifted_slots(&s, g, &adm, None, "text admission");
                    // The bounded RAM pool is global, not attached to a slot: score its best exact prefix once for
                    // this request. When it beats the resident states, prefer an empty slot so the parked copy can be
                    // installed without discarding another conversation's state (issue #189).
                    let parked = g.best_parked_prefix_cvec(owner, conversation.as_deref(), cvec, ids, keep).map_or(0, |(n, _)| n);
                    // The free slot whose saved state the prompt extends the furthest, else the least recently used.
                    // A saved prefix is only reusable by the conversation that put it there (both `None` is the old
                    // behavior).
                    let Some(mut sl) = (0..n).filter(|&i| sched_slot_idle(&s, &adm, i)).max_by_key(|&i| {
                        let (sv, _) = g.slot_saved(i);
                        let own = |scope: &rusting_strata::gpu_model::Scope| scope.matches(owner, conversation.as_deref())
                            && (!g.has_cvec() || scope.cvec == cvec);
                        let saved = if own(g.slot_saved_scope(i)) && ids[..keep].starts_with(sv) { sv.len() } else { 0 };
                        // The live sequence (prompt + reply) can be longer than the saved boundary; reusing it keeps
                        // the slot's reply instead of prefilling it again (llama.cpp's slot cache does the same).
                        // A zero score still selects a free slot to reset for this request, but `cache_begin` will
                        // refuse to reuse any installed state, so it cannot be admitted for a foreign scope.
                        let live = if own(g.slot_live_scope(i)) { g.slot_live_match(i, ids, keep) } else { 0 };
                        let resident = saved.max(live);
                        (resident.max(parked), u8::from(parked > resident && g.slot_tokens(i).is_empty()),
                         std::cmp::Reverse(s.freed[i]))
                    }) else { break };
                    // Take the job out of the queue so admission/archive/parking can mutate the scheduler and the
                    // model while the job stays available for its reply; a rejected job is answered on `back`.
                    let job = s.chats.remove(j).unwrap();
                    let Job::Chat { ids, keep, owner, conversation, effort, .. } = &job else { unreachable!() };
                    let (owner, keep, effort) = (*owner, *keep, *effort);
                    // S7: on a real same-scope reasoning-effort transition, snapshot the outgoing variant's idle
                    // saved prefixes into L2 before this admission/prefill can replace or reclaim them.
                    retain_outgoing_variant(&mut s, g, &adm, sl, owner, conversation.as_deref(), effort);
                    // Unified KV: preflight the whole prompt on the selected slot before archive lookup/restore,
                    // victim parking, or adding the job to the admitted prefill set. The plan stays pending until
                    // the restore target is settled (or no restore is attempted).
                    let mut admission_plan: Option<KvPlan> = None;
                    if g.kv_unified() {
                        g.set_active(&s.active());
                        match scheduler_admission_result(&job, g.kv_admit_request(sl, ids.len())) {
                            Ok(plan) => admission_plan = Some(plan),
                            Err(()) => continue,
                        }
                    }
                    // An archived prefix longer than anything in RAM: restore it into a free slot (empty first,
                    // else LRU). A failed restore falls back to the normal slot and prefill.
                    if let Some(archive) = &self.archive {
                        let (sv, _) = g.slot_saved(sl);
                        let own = |scope: &rusting_strata::gpu_model::Scope| scope.matches(owner, conversation.as_deref())
                            && (!g.has_cvec() || scope.cvec == cvec);
                        let saved_n = if own(g.slot_saved_scope(sl)) && ids[..keep].starts_with(sv) { sv.len() } else { 0 };
                        let live = if own(g.slot_live_scope(sl)) { g.slot_live_match(sl, ids, keep) } else { 0 };
                        // An archive entry is worth a restore only if it is longer than what the slot can actually
                        // reuse for this conversation; a same-length live state may still be reusable after a tail
                        // rewind, so ties still prefer RAM. Score with the same rule as the single-slot path.
                        let full = g.slot_tokens(sl).len();
                        let full_cursor = own(g.slot_live_scope(sl)) && !g.slot_shifted(sl) && g.slot_pos(sl) == full;
                        // A matching parked prefix is RAM too: a disk hit shorter than it is not worth a restore.
                        let ram = slot_archive::resident_reusable_prefix(saved_n, live, full, full_cursor).max(parked);
                        // Prefer a matching image-source preservation record (a live exact L3 lease captured
                        // before an image reset, or an exact lookup after its S5c job committed) over the normal
                        // longest-prefix lookup; otherwise keep the existing lookup.
                        let preserved = preserved_archive_hit_cvec(archive, g, owner, conversation.as_deref(), cvec, ids, keep);
                        let lookup = if preserved.is_some() { preserved } else {
                            archive_lookup(archive, owner, conversation.as_deref(), ids, keep,
                                g.slot_fingerprint(), g.ctx())
                        };
                        // The lease protects the chosen hit only until this iteration has tried the restore. Every
                        // early exit below (RAM already longer, no free slot, blocked unified growth) leaves the
                        // block with the lease still unused and drops it before admission continues.
                        if let Some((hit, lease)) = lookup
                            && slot_archive::disk_hit_beats_resident(ram, hit.n_tokens, keep)
                            && let Some(rs) = (0..n).filter(|&i| sched_slot_idle(&s, &adm, i)
                                    && restore_target_ok(&s, g, &adm, i, sl))
                                .min_by_key(|&i| (if g.slot_tokens(i).is_empty() { 0u8 } else { 1 }, s.freed[i])) {
                            // Fail-closed automatic-restore admission for the prefix plan: under unified KV a
                            // non-empty victim needs a confirmed/obtainable exact-scope L2 copy, or (only on this
                            // archive-restore path) a live lease on a committed exact L3 copy of its saved boundary.
                            g.set_active(&s.active());
                            let plan = g.kv_plan_exact(rs, hit.n_tokens).ok();
                            let blocked = if g.kv_unified() {
                                plan_restore_protections_blocked(&s, g, &adm, plan.as_ref(), rs)
                            } else {
                                plan_restore_blocked(&s, g, &adm, plan.as_ref(), rs)
                            };
                            if !blocked {
                                let mut restore_plan: Option<KvPlan> = None;
                                let mut restore_ok = true;
                                let mut restoration: Option<ArchivePreservation> = None;
                                if g.kv_unified() {
                                    if rs == sl {
                                        restore_plan = admission_plan.clone();
                                    } else {
                                        // The restore target is another free slot: preflight the same whole prompt
                                        // for it before any restore mutation, keeping the admitted slot active (it
                                        // stays the fallback if the restore is skipped or fails).
                                        let mut active = s.active();
                                        active.resize(n, false);
                                        if sl < active.len() { active[sl] = true; }
                                        g.set_active(&active);
                                        match g.kv_admit_request(rs, ids.len()) {
                                            Ok(p) => restore_plan = Some(p),
                                            Err(e) => {
                                                say!("archive: restore into slot {rs} skipped: {e:#}");
                                                g.kv_clear_request(rs);
                                                restore_ok = false;
                                            }
                                        }
                                        g.set_active(&s.active());
                                    }
                                    if restore_ok && let Some(plan) = &restore_plan
                                        && plan_restore_protections_blocked(&s, g, &adm, Some(plan), rs) {
                                        // Keep the fail-closed policy for the full prompt's plan too: restoring into
                                        // another slot never reclaims a protected, unsaved or uncertain victim.
                                        say!("archive: restore into slot {rs} skipped: the whole-prompt plan would reclaim a protected or unsaved slot");
                                        if rs != sl { g.kv_clear_request(rs); }
                                        restore_ok = false;
                                    }
                                    if restore_ok {
                                        // Resolve preservation before any mutation for the selected restore target
                                        // and every victim in both the prefix and whole-prompt plans. Prefer pinning
                                        // an exact-scope L2 handle; if unavailable, lease an exact committed exact
                                        // format-2 L3 copy of the slot's full stable, unshifted saved boundary.
                                        let mut slots = vec![rs];
                                        for plan in [plan.as_ref(), restore_plan.as_ref()].into_iter().flatten() {
                                            for &v in &plan.victims {
                                                if v != rs && !slots.contains(&v) { slots.push(v); }
                                            }
                                        }
                                        match resolve_archive_preservation(archive, g, &slots) {
                                            Ok(p) => {
                                                let l3_slots = p.l3_slots();
                                                let prefix_blocked = plan_restore_blocked_with_l3(
                                                    &s, g, &adm, plan.as_ref(), rs, &l3_slots);
                                                let whole_blocked = restore_plan.as_ref().is_some_and(|rp| {
                                                    plan_restore_blocked_with_l3(&s, g, &adm, Some(rp), rs, &l3_slots)
                                                });
                                                if prefix_blocked || whole_blocked {
                                                    say!("archive: restore into slot {rs} skipped: the restore plan would reclaim a protected or unsaved slot");
                                                    p.release(g);
                                                    if rs != sl { g.kv_clear_request(rs); }
                                                    restore_ok = false;
                                                } else {
                                                    restoration = Some(p);
                                                }
                                            }
                                            Err(e) => {
                                                say!("archive: restore into slot {rs} skipped: {e:#}");
                                                if rs != sl { g.kv_clear_request(rs); }
                                                restore_ok = false;
                                            }
                                        }
                                    }
                                }
                                if restore_ok && g.kv_unified() {
                                    // Preserve proofs cover the target and every victim in both plans. Apply the
                                    // exact whole-prompt restore plan once; the model seam revalidates the plan,
                                    // every proof, victim idle/coherence/headroom/quota and shrink recovery before
                                    // any mutation.
                                    s.pinned[rs] = true;
                                    g.set_active(&s.active());
                                    if let Some(plan) = &restore_plan {
                                        let applied = {
                                            let p = restoration.as_ref().expect("preservation resolved before apply");
                                            let proofs = p.proofs();
                                            g.kv_apply_archive_restore_plan(rs, plan, &proofs)
                                        };
                                        if let Err(e) = applied {
                                            say!("archive: restore into slot {rs} skipped: {e:#}");
                                            g.kv_clear_request(rs);
                                            if let Some(p) = restoration.take() { p.release(g); }
                                            s.pinned[rs] = false;
                                            g.set_active(&s.active());
                                            if rs == sl {
                                                let _ = scheduler_admission_result(&job, Err(e));
                                                continue;
                                            }
                                            restore_ok = false;
                                        }
                                    } else {
                                        restore_ok = false;
                                    }
                                }
                                if restore_ok {
                                    if !g.kv_unified() {
                                        // The target's old conversation is lost by the restore: checkpoint it first.
                                        // The slot is pinned while the copy runs, so decodes of the other slots may
                                        // proceed but the saving slot is never reclaimed or stepped.
                                        s.pinned[rs] = true;
                                        g.set_active(&s.active());
                                        if !g.slot_tokens(rs).is_empty() {
                                            let busy = s.held[rs] || s.prefill[rs];
                                            let victim = g.slot_conversation(rs).map(str::to_string);
                                            let service = s.decoding() > 0;
                                            let mut hook = |g: &mut GpuModel<'_>| s.yield_between(&jobs, g, &self.stats, rs);
                                            if let Err(e) = checkpoint_slot_yielding(archive, g, rs, rs, "evict", busy, false,
                                                victim.as_deref(), if service { Some(&mut hook) } else { None }) {
                                                say!("archive: checkpoint slot {rs} before restore: {e:#}");
                                            }
                                            saved.insert(rs);
                                        }
                                    }
                                    g.set_active(&s.active());
                                    match archive_restore(archive, g, rs, &hit, lease,
                                        &mut |g| s.yield_between(&jobs, g, &self.stats, rs)) {
                                        Ok(_) => {
                                            if let Some(p) = restoration.take() { p.release(g); }
                                            if g.kv_unified() {
                                                if rs != sl { g.kv_clear_request(sl); }
                                                admission_plan = restore_plan;
                                            }
                                            // An archive entry has no reasoning-variant tag; the job's successful
                                            // prefill records its own variant for this slot below.
                                            if let Some(v) = s.variant.get_mut(rs) { *v = None; }
                                            if let Some(p) = s.variant_parked.get_mut(rs) { *p = None; }
                                            prune_scope_variants(&mut s);
                                            sl = rs;
                                        }
                                        Err(e) => {
                                            say!("archive: restore into slot {rs} (falling back to prefill): {e:#}");
                                            s.pinned[rs] = false;
                                            if g.kv_unified() && rs != sl {
                                                // This was not the admitted/fallback slot: release the short-lived
                                                // reservation and its capacity; the original slot stays admitted.
                                                g.kv_clear_request(rs);
                                                let cur = g.current_slot();
                                                g.use_slot(rs);
                                                if let Err(re) = g.reset() {
                                                    say!("archive: releasing restore target {rs}: {re:#}");
                                                }
                                                g.use_slot(cur);
                                            }
                                            // Release preservation only after the restore failure cleanup above.
                                            if let Some(p) = restoration.take() { p.release(g); }
                                            g.set_active(&s.active());
                                        }
                                    }
                                } else {
                                    // Restore skipped/failed before the copy: release temporary pins/leases and
                                    // reservation and continue with the ordinary prefill path on the admitted slot.
                                    if let Some(p) = restoration.take() { p.release(g); }
                                    if g.kv_unified() && rs != sl { g.kv_clear_request(rs); }
                                    s.pinned[rs] = false;
                                    g.set_active(&s.active());
                                }
                            }
                        }
                    }
                    // Unified KV: park the admitted plan's victims and apply the whole-prompt capacity once before
                    // the prefill begins (a restore target already applied it; this is then a no-op).
                    if g.kv_unified() {
                        if let Some(plan) = &admission_plan {
                            if let Err(err) = park_and_apply_admission(&mut s, g, sl, plan, &adm) {
                                g.kv_clear_request(sl);
                                let _ = scheduler_admission_result(&job, Err(err));
                                continue;
                            }
                        }
                        g.set_active(&s.active());
                    }
                    // Held while the rest are chosen, so that `next_chat` counts it against its key. A restored
                    // slot was pinned during the restore; once the request holds it, `held` protects it and the pin
                    // must be cleared or the slot could never be reclaimed again.
                    (s.held[sl], s.who[sl]) = (true, owner);
                    s.pinned[sl] = false;
                    adm.push((sl, job));
                }
                for (sl, _) in &adm { s.held[*sl] = false; }
                // Before the model grows or resets a slot: retain a diverging target and the reclaim victims.
                // Under `--kv-unified` the whole-prompt admission above already parked the exact plan's victims in
                // the bounded host-RAM L1 pool and applied its capacity once, so no 1-2 GB v2 checkpoint is written
                // synchronously on the request path (issue #189). A full/disabled pool is a cache miss, not a disk
                // fallback; explicit checkpoints and graceful-shutdown saves still write to disk. Outside a unified
                // budget the existing blocking archive path is unchanged.
                if !g.kv_unified() && let Some(archive) = &self.archive {
                    g.set_active(&s.active());
                    for (sl, job) in &adm {
                        let Job::Chat { ids, keep, .. } = job else { continue };
                        let h = g.slot_tokens(*sl);
                        if !h.is_empty() && !(*keep >= h.len() && ids[..*keep].starts_with(h)) && saved.insert(*sl) {
                            let pin = s.pinned[*sl];
                            s.pinned[*sl] = true;
                            g.set_active(&s.active());
                            let held_conv = g.slot_conversation(*sl).map(str::to_string);
                            let service = s.decoding() > 0;
                            let mut hook = |g: &mut GpuModel<'_>| s.yield_between(&jobs, g, &self.stats, *sl);
                            let r = checkpoint_slot_yielding(archive, g, *sl, *sl, "divergence", false, false,
                                held_conv.as_deref(), if service { Some(&mut hook) } else { None });
                            s.pinned[*sl] = pin;
                            g.set_active(&s.active());
                            if let Err(e) = r {
                                say!("archive: checkpoint slot {sl} (divergence): {e:#}");
                            }
                        }
                        // An infeasible plan drops nothing, so its victims (if any) must not be checkpointed.
                        let victims = g.kv_plan(*sl, ids.len()).map(|p| p.victims).unwrap_or_default();
                        for v in victims {
                            if v != *sl && !g.slot_tokens(v).is_empty() && saved.insert(v) {
                                let pin = s.pinned[v];
                                s.pinned[v] = true;
                                g.set_active(&s.active());
                                let victim = g.slot_conversation(v).map(str::to_string);
                                let service = s.decoding() > 0;
                                let mut hook = |g: &mut GpuModel<'_>| s.yield_between(&jobs, g, &self.stats, v);
                                let r = checkpoint_slot_yielding(archive, g, v, *sl, "evict", false, false,
                                    victim.as_deref(), if service { Some(&mut hook) } else { None });
                                s.pinned[v] = pin;
                                g.set_active(&s.active());
                                if let Err(e) = r {
                                    say!("archive: checkpoint unified victim slot {v}: {e:#}");
                                }
                            }
                        }
                    }
                }
                if !adm.is_empty() {
                    for (sl, _) in &adm { s.prefill[*sl] = true; }
                    g.set_active(&s.active());
                    {
                        let mut st = self.stats.lock().unwrap();
                        for (sl, job) in &adm {
                            let (owner, total) = match job {
                                Job::Chat { ids, owner, .. } => (*owner, ids.len()),
                                Job::Image { p, owner, .. } => (*owner, p.ids.len()),
                                _ => unreachable!(),
                            };
                            st.slot_list[*sl].begin(owner, total);
                        }
                    }
                    // Between two prefill forwards the decoding slots run for as long as the forward before took, so
                    // long prompts share the GPU with them evenly instead of stalling them.
                    // ponytail: an even share; weigh it (or cap the prompt's chunk) if first-token time matters more.
                    let (started, mut t0) = (Instant::now(), Instant::now());
                    let res: Vec<anyhow::Result<(Vec<f32>, usize)>> = {
                        let mut between = |g: &mut GpuModel| {
                            {
                                let mut st = self.stats.lock().unwrap();
                                for (sl, _) in &adm { st.slot_list[*sl].advance(g.slot_position(*sl)); }
                            }
                            let end = Instant::now() + t0.elapsed();
                            while s.decoding() > 0 && Instant::now() < end {
                                s.take(&jobs, s.wait().min(end.saturating_duration_since(Instant::now())), g, &self.stats);
                                if s.ready() || s.spec_pending() { s.run(g); }
                            }
                            t0 = Instant::now();
                            Ok(())
                        };
                        if adm.len() > 1 {
                            let prefill_res = (|| -> anyhow::Result<_> {
                                let mut list = Vec::with_capacity(adm.len());
                                for (sl, c) in &adm {
                                    let Job::Chat { ids, sys, keep, owner, conversation, .. } = c else { unreachable!() };
                                    #[cfg(feature = "cvec")]
                                    g.set_slot_cvec(*sl, job_cvec(c))?;
                                    list.push((*sl, *owner, conversation.as_deref(), &ids[..], *sys, *keep));
                                }
                                g.prefill_slots(&list, &mut between)
                            })();
                            match prefill_res {
                                Ok(v) => v.into_iter().map(|r| r.map_err(|e| serve::copy_err(&e))).collect(),
                                Err(e) => adm.iter().map(|_| Err(serve::copy_err(&e))).collect(),
                            }
                        } else {
                            match &adm[0] {
                                (sl, Job::Chat { ids, sys, keep, owner, conversation, .. }) => {
                                    g.use_slot(*sl);
                                    g.owner = *owner;
                                    g.conversation = conversation.clone();
                                    #[cfg(feature = "cvec")]
                                    let r = g.set_slot_cvec(*sl, job_cvec(&adm[0].1)).and_then(|()| g.prefill_cached_with(ids, *sys, *keep, &mut between));
                                    #[cfg(not(feature = "cvec"))]
                                    let r = g.prefill_cached_with(ids, *sys, *keep, &mut between);
                                    vec![r]
                                }
                                (sl, Job::Image { p, embs, hashes, sys, keep, owner, .. }) => {
                                    g.use_slot(*sl);
                                    g.owner = *owner;
                                    g.conversation = None;
                                    #[cfg(feature = "cvec")]
                                    let r = g.set_slot_cvec(*sl, job_cvec(&adm[0].1)).and_then(|()| g.prefill_image_cached_with(p, embs, hashes, *sys, *keep, &mut between));
                                    #[cfg(not(feature = "cvec"))]
                                    let r = g.prefill_image_cached_with(p, embs, hashes, *sys, *keep, &mut between);
                                    vec![r]
                                }
                                _ => unreachable!(),
                            }
                        }
                    };
                    for (sl, _) in &adm { s.prefill[*sl] = false; }
                    g.set_active(&s.active());
                    for ((sl, c), r) in adm.into_iter().zip(res) {
                        // The slot now holds this conversation's state (an image prompt has no conversation).
                        let conversation = match &c {
                            Job::Chat { conversation, .. } => conversation.clone(),
                            Job::Image { .. } => None,
                            _ => unreachable!(),
                        };
                        let variant = match &c {
                            Job::Chat { effort, .. } => *effort,
                            Job::Image { .. } => None,
                            _ => unreachable!(),
                        };
                        let (Job::Chat { owner, back, .. } | Job::Image { owner, back, .. }) = c else { unreachable!() };
                        let ok = r.is_ok();
                        (s.held[sl], s.who[sl], s.conversation[sl]) = (ok, owner, conversation.clone());
                        // S7: update the slot's variant and its scope's last admitted variant only on success.
                        record_slot_variant(&mut s, sl, owner, conversation, variant, ok);
                        // A client that left during the prefill takes no slot.
                        if back.send(r.map(|(l, u)| (l, u, sl, started))).is_err() && s.held[sl] {
                            s.held[sl] = false;
                            s.tick += 1;
                            s.freed[sl] = s.tick;
                        }
                        let snapshot = &mut self.stats.lock().unwrap().slot_list[sl];
                        if s.held[sl] { snapshot.advance(snapshot.n_prompt_tokens); }
                        else { *snapshot = idle_slot(g, sl); }
                    }
                    let mut st = self.stats.lock().unwrap();
                    gpu_model_stats(g, &mut st);
                    st.slot_held = s.held.clone();
                    st.slot_prefill = s.prefill.clone();
                    st.slot_pinned = s.pinned.clone();
                }
                if s.ready() || s.spec_pending() { s.run(g); }
            }
            recency = s.freed.clone();
            conversations = s.conversation.clone();
        });
        let next = match (next.into_inner().unwrap(), wake) {
            (Some(Action::Load(p, w)), _) => Next::Load(p, w),
            (Some(Action::Unload(w)), _) => Next::Unload(w),
            (None, Some(p)) => Next::Wake(p),
            (None, None) if idle => Next::Idle,
            _ => Next::Stop,
        };
        // A graceful stop: all request threads have ended, so stop spill/GC and apply spill outcomes before the
        // shutdown deadline starts, then checkpoint the resident slots in the scheduler's most-recently-used order.
        if matches!(&next, Next::Stop) {
            self.stop_archive_background();
            g.poll_spill_completions();
            self.checkpoint_on_shutdown(g, &recency, &conversations, |line| say!("{line}"));
        }
        next
    }
}

/// Resolve `--mtp-model` / `--draft-model` (`.gguf` file, HF `.safetensors` file, or directory containing either
/// `model.gguf`/`model-dflash-q8_0.gguf` or `model.safetensors` + `config.json`) and open it as a companion GGUF.
/// If `.gguf` is missing (or `STRATA_EAGLE3_RECONVERT` / `STRATA_DFLASH_RECONVERT` is set) and `.safetensors` +
/// `config.json` are present, converts natively in Rust.
fn open_mtp_gguf(path: Option<&Path>) -> anyhow::Result<Option<Gguf>> {
    let Some(p) = path else { return Ok(None) };
    let reconvert = std::env::var_os("STRATA_DFLASH_RECONVERT").is_some()
        || std::env::var_os("STRATA_EAGLE3_RECONVERT").is_some();
    let cfg_probe = if p.is_dir() {
        p.join("config.json")
    } else if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
        p.with_file_name("config.json")
    } else {
        PathBuf::new()
    };
    let is_dflash = cfg_probe.exists() && rusting_strata::gguf::is_dflash_config(&cfg_probe);
    let use_q8 = std::env::var_os("STRATA_DFLASH_Q8").is_some_and(|v| v != "0");
    let gguf_name = if is_dflash {
        if use_q8 { "model-dflash-q8_0.gguf" } else { "model-dflash-q4_0.gguf" }
    } else {
        "model.gguf"
    };
    let (mut gguf, st_cfg) = if p.is_dir() {
        (p.join(gguf_name), Some((p.join("model.safetensors"), p.join("config.json"))))
    } else if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
        let out = if is_dflash { p.with_file_name(gguf_name) } else { p.with_extension("gguf") };
        (out, Some((p.to_path_buf(), p.with_file_name("config.json"))))
    } else if p.extension().and_then(|e| e.to_str()) == Some("bin") {
        (p.with_file_name("model.gguf"), None)
    } else {
        (p.to_path_buf(), None)
    };
    if p.is_dir() && !gguf.exists() && !p.join("model.safetensors").exists() {
        // A directory with shards picks the first shard, not `…-00001-of-00004`'s neighbours: `found.sort()` puts
        // `…-00002-…` first once there are ten or more shards.
        if let Ok(rd) = std::fs::read_dir(p) {
            let mut found: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|f| f.extension().and_then(|e| e.to_str()) == Some("gguf"))
                .collect();
            found.sort();
            let sharded = |f: &PathBuf| f.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.contains("-of-"));
            match found.iter().position(sharded) {
                Some(i) => gguf = found.swap_remove(i),
                None => { if let Some(first) = found.into_iter().next() { gguf = first; } }
            }
        }
    }
    if let Some((st, cfg)) = st_cfg
        && (!gguf.exists() || reconvert)
        && st.exists()
        && cfg.exists()
    {
        if is_dflash {
            say!("note: native Rust DFlash conversion {} -> {}", st.display(), gguf.display());
            rusting_strata::gguf::convert_safetensors_dflash_to_gguf(&st, &cfg, &gguf, 40)?;
        } else {
            say!("note: native Rust EAGLE3 conversion {} -> {}", st.display(), gguf.display());
            rusting_strata::gguf::convert_safetensors_eagle3_to_gguf(&st, &cfg, &gguf, 48)?;
        }
    }
    anyhow::ensure!(
        gguf.exists(),
        "{}: not found (for PyTorch .bin EAGLE3 checkpoints, convert first via tools/convert_eagle3_to_gguf.py)",
        gguf.display()
    );
    Ok(Some(Gguf::open(&gguf)?))
}

/// Loads `model`, answers `w` (the /api/load request that asked for it) and serves until another model is asked
/// for or `--auto-unload` ends it. The model and its GPU memory are freed on return.
/// A model file's name without `.gguf`: its name in `/v1/models` and in the replies unless `--alias` gives one.
fn stem(p: &Path) -> String { model_name(p.file_name().and_then(|n| n.to_str()).unwrap_or("strata.gguf")) }

/// A model file's name as the server shows it: without `.gguf` and without the `-00001-of-0000N` of a split model's
/// first shard (issue #210).
fn model_name(file: &str) -> String {
    serve::shard(file).map_or(file.strip_suffix(".gguf").unwrap_or(file), |(stem, _)| stem).to_string()
}

/// The models the server offers: the models folder, the Hugging Face and llama.cpp caches, then `--model` and the
/// files `/api/load` was given by path, if they are elsewhere. The `--router` models come first, in file order, under
/// their aliases.
fn offered(dir: &Path, model: Option<&PathBuf>, extra: &[PathBuf], routed: &[Routed]) -> Vec<(String, ModelTarget, u64)> {
    let mut v = serve::list_models(dir);
    for m in serve::cached_models() { if !v.iter().any(|x| x.1 == m.1) { v.push(m); } }
    for p in model.into_iter().chain(extra) {
        if !v.iter().any(|x| same_file(&x.1, p)) { v.push((p.display().to_string(), p.clone(), std::fs::metadata(p).map_or(0, |m| m.len()))); }
    }
    // Hide folder/cache copies of routed files, but keep every section, including aliases of one file.
    v.retain(|(_, p, _)| !routed.iter().any(|r| same_file(p, &r.path)));
    routed.iter().enumerate().map(|(i, r)| {
        (r.alias.clone(), ModelTarget::routed(i, r), std::fs::metadata(&r.path).map_or(0, |m| m.len()))
    }).chain(v.into_iter().map(|(id, p, n)| (id, ModelTarget::file(p), n))).collect()
}

/// The file of a `--router` model: `model` as a path (relative to `base`, the router file's folder), else a Hugging
/// Face model, `owner/repo/file.gguf` or `owner/repo:TAG` (the one model file whose name holds TAG, in any case), from
/// the hub cache or the models folder `dir`, else downloaded into `dir` as the page's downloads are.
fn resolve_model(model: &str, base: &Path, dir: &Path) -> anyhow::Result<PathBuf> {
    let p = base.join(model);
    if p.is_file() { return Ok(p); }
    let (repo, file, tag) = match model.split_once(':') {
        Some((repo, tag)) => (repo, None, tag),
        None => match model.match_indices('/').nth(1) { Some((i, _)) => (&model[..i], Some(&model[i + 1..]), ""), None => (model, None, "") },
    };
    anyhow::ensure!(hf::valid_repo(repo) && (file.is_some_and(|f| f.ends_with(".gguf")) || !tag.is_empty()),
        "{model}: no such file ({}), and not a Hugging Face model (owner/repo/file.gguf or owner/repo:Q4_K_M)", p.display());
    let hub = serve::cached_models();
    let (prefix, owner) = (format!("hf/{repo}/"), repo.split('/').next().unwrap_or_default());
    let local = |f: &str| hub.iter().find(|m| m.0.strip_prefix(&prefix) == Some(f)).map(|m| m.1.clone())
        .or_else(|| { let n = hf::local_name(f)?; [dir.join(owner).join(n), dir.join(n)].into_iter().find(|p| p.is_file()) });
    let file = match file {
        Some(f) => f.to_string(),
        None => {
            let t = tag.to_ascii_lowercase();
            let has = |f: &str| f.rsplit('/').next().unwrap_or(f).to_ascii_lowercase().contains(&t);
            // Offline first: the repo's one file with the tag in the hub cache.
            let cached: Vec<&str> = hub.iter().filter_map(|m| m.0.strip_prefix(&prefix)).filter(|f| has(f)).collect();
            if let [f] = cached[..] { f.to_string() } else {
                let all = hf::list(repo)?;
                let hits: Vec<&str> = all.iter().map(|x| x.0.as_str()).filter(|f| has(f)).collect();
                match hits[..] {
                    [f] => f.to_string(),
                    [] => anyhow::bail!("{repo} has no model file with {tag:?} in its name: {}", all.iter().map(|x| x.0.as_str()).collect::<Vec<_>>().join(", ")),
                    _ => anyhow::bail!("{tag:?} is in several file names of {repo} ({}): give owner/repo/file.gguf", hits.join(", ")),
                }
            }
        }
    };
    if let Some(p) = local(&file) { return Ok(p); }
    say!("downloading {file} of {repo} into {}", dir.display());
    let progress = std::sync::Mutex::new(hf::Progress::default());
    std::thread::scope(|sc| {
        let h = sc.spawn(|| hf::download(repo, &file, dir, &progress));
        let mut last = Instant::now();
        while !h.is_finished() {
            std::thread::sleep(Duration::from_millis(200));
            if last.elapsed() >= Duration::from_secs(10) {
                last = Instant::now();
                let g = progress.lock().unwrap();
                say!("downloading {file}: {} of {} MiB", g.done >> 20, g.total >> 20);
            }
        }
        h.join().expect("download thread")
    })?;
    local(&file).with_context(|| format!("{repo} {file}: downloaded, but not in {}", dir.display()))
}

/// `default-model` of a `--router` file: the model of the section named `m`, else `m` as `resolve_model` finds it (a path
/// relative to `base`, the router file's folder, or a Hugging Face model, downloaded into `dir` if missing).
fn default_target(m: &str, routed: &[Routed], base: &Path, dir: &Path) -> anyhow::Result<ModelTarget> {
    match ModelTarget::by_alias(m, routed) {
        Some(target) => Ok(target),
        None => Ok(ModelTarget::by_path(resolve_model(m, base, dir)?, routed)),
    }
}

// Return the context the runner actually used. It can differ from the server's --ctx default.
fn serve_model(target: &ModelTarget, mut engine: Engine, s: &Serving, w: &mut Option<TcpStream>) -> anyhow::Result<(Next, usize)> {
    engine.notes.clear();
    let model = target.path.as_path();
    say!("loading {}", model.display());
    let name = s.name(target);
    {
        let mut st = s.stats.lock().unwrap();
        st.unload(Some(name.clone()));
        st.file = stem(model);
        st.ctx = engine.ctx;
        st.ram_cap = engine.ram_cap();
    }
    engine.own_calib(model);
    let g = engine.open_model_with_defer(model, rusting_strata::gguf::preload_defer_in_serve())?;
    engine.take_sampling(&g);
    engine.own_warn(&g);
    let arch = g.get("general.architecture")?.as_str().context("general.architecture")?;
    s.stats.lock().unwrap().ctx_train = g.meta.get(&format!("{arch}.context_length")).and_then(|v| v.as_u64());
    let tok = Tokenizer::from_gguf(&g)?;
    let (tpl, jinja) = template(&g, &engine)?;
    // `/api/load` can change `--device` and `--vram-margin` for this model; `ds_env` set what the server started with.
    engine.own_margin()?;
    engine.vision_gpu()?;
    engine.own_reserve(&g);
    // Declared before the model, so it is dropped after it.
    let _own = rusting_strata::config::OWN_ARCHS.contains(&arch).then(OwnState::new);
    #[cfg(feature = "cvec")]
    let _cvec_own = engine.install_own_cvec(arch)?;
    let (aux_g, m);
    let mut r = if _own.is_some() {
        let mmproj = engine.mmproj_for(model);
        Runner::Own(match arch {
            "gemma4" => rusting_strata::gemma4::serve(&g, &tok, &name, mmproj.as_deref())?,
            "glm5-next" => rusting_strata::glm::serve(&g, &tok, &name)?,
            "deepseek41" => { engine.ds_threads(); rusting_strata::deepseek::chat::serve_images(&g, &tok, &name, mmproj)? }
            rusting_strata::hy4::ARCH => rusting_strata::hy4::chat::serve(&g, &tok, &name)?,
            rusting_strata::cascade::ARCH => rusting_strata::cascade::chat::serve(&g, &tok, &name, engine.think_default)?,
            rusting_strata::kolibri::ARCH => rusting_strata::kolibri::chat::serve(&g, &tok, &name)?,
            rusting_strata::gigachat4::ARCH => rusting_strata::gigachat4::chat::serve(&g, &tok, &name)?,
            rusting_strata::raon::ARCH => rusting_strata::raon::chat::serve(&g, &tok, &name)?,
            rusting_strata::nemochonk::ARCH => rusting_strata::nemochonk::chat::serve(&g, &tok, &name, engine.sampler(), engine.seed, engine.thinking_budget, engine.think_default)?,
            rusting_strata::muse_glimmer::ARCH => rusting_strata::muse_glimmer::serve(&g, &tok, &name, mmproj, engine.draft_model.clone(), engine.think_default)?,
            _ => rusting_strata::inkling2::chat::serve(&g, &tok, &name, rusting_strata::inkling2::chat::Inkling2Opts {
                max_ctx: 0, sampler: engine.sampler(), seed: engine.seed, thinking_budget: engine.thinking_budget, think_default: engine.think_default,
                mmproj, draft_model: engine.draft_model.clone(), ngram_cfg: engine.ngram_config()? }, Some(s.stats.clone()))?,
        })
    } else {
        aux_g = open_mtp_gguf(engine.aux_model_path())?;
        m = engine.load_text_model(&g, aux_g.as_ref())?;
        engine.text_runner(&m, model)?
    };
    // Serving decodes one reply after a (usually cached) prompt: follow the reply's routing, not the prompt's.
    #[cfg(feature = "cvec")]
    {
        let meta = match &r {
            Runner::Gpu(g) => g.cvec_info(),
            Runner::Cpu(m, _) => m.cvec_info(),
            Runner::Own(_) => rusting_strata::cvec::active_info(),
            _ => None,
        };
        *s.cvec_meta.lock().unwrap() = meta;
    }
    if let Runner::Gpu(g) = &mut r {
        g.set_decode_only(true);
        let sink = s.spill.as_ref().map(|q| q.clone() as Arc<dyn ParkedSpillSink>);
        g.set_parked_spill_sink(sink);
    }
    #[cfg(feature = "cvec")]
    s.cvec_on.store(match &r {
        Runner::Gpu(g) => g.cvec_enabled(),
        Runner::Cpu(m, _) => m.cvec_enabled(),
        Runner::Own(_) => rusting_strata::cvec::active_info().is_some() && rusting_strata::cvec::active_enabled(),
        _ => false,
    }, Relaxed);
    if r.expert_bytes_per_token() > 0 {
        // Prefill fills the expert cache; eight decode steps then initialize the decode kernels and GPU state so the
        // first real reply is not the one paying that one-time cost.
        rusting_strata::serve::try_warm_up(&tok, |ids| {
            let ids = &ids[..ids.len().min(engine.ctx)];
            let warm = |r: &mut Runner| -> anyhow::Result<()> {
                r.prefill(ids)?;
                let t = *ids.last().unwrap_or(&0);
                for _ in 0..8.min(engine.ctx.saturating_sub(ids.len())) { r.step(t)?; }
                r.reset()
            };
            if let Err(e) = warm(&mut r) {
                if vram_short(&e) && !serve::gpu_dead(&e) && let Runner::Gpu(g) = &mut r
                    && g.shrink_for_warmup().context("out of memory during warm-up, resizing expert cache failed")? {
                    say!("warm-up ran out of memory, retrying once with fewer expert slots");
                    r.reset()?;
                    return warm(&mut r).context("model warm-up retry failed");
                }
                return Err(e.context("model warm-up failed"));
            }
            Ok(())
        })?;
    }
    // Start deferred page-cache preload now that GPU upload (and warm-up, unless STRATA_WARMUP=0) finished.
    g.start_deferred_preload();
    {
        let mut st = s.stats.lock().unwrap();
        st.loading = false;
        st.notes = engine.notes.clone();
        st.last_error = None;
        st.finish_request();
        (st.backend, st.device, st.ctx, st.slots) = match &r {
            Runner::Gpu(g) => (g.gpu.name().into(), g.parts().map(|p| p.gpu.device()).collect::<Vec<_>>().join(" + "), engine.ctx, g.slots()),
            Runner::Own(_) => { let d = rusting_strata::deepseek::mat::dev_stats(); (d.as_ref().map_or("cpu", |d| d.0).into(), d.map(|d| d.1).unwrap_or_default(), rusting_strata::ctx_limit(st.ctx_train.unwrap_or(0) as usize), 1) }
            _ => (r.backend_name().into(), String::new(), engine.ctx, 1),
        };
        st.own = matches!(r, Runner::Own(_));
        gpu_stats(&r, &mut st);
    }
    let (jinja_template, jinja_source) = jinja_for(&g, &engine)?;
    let mut l = Loaded { r, tok: &tok, tpl: if _own.is_some() { Template::Xml } else { tpl }, jinja: jinja.as_ref(), jinja_template, jinja_source,
        name: name.clone(), target: target.clone() };
    // The Raon GGUF's steering levels, with the default RaonConfig uses when it names none (src/raon/mod.rs:115).
    let raon_names: Option<Vec<String>> = (arch == rusting_strata::raon::ARCH && g.meta.contains_key("raon1.reasoning_effort.alpha")).then(|| {
        g.meta.get("raon1.reasoning_effort.names")
            .and_then(|v| v.as_arr())
            .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect::<Vec<_>>())
            .filter(|n| !n.is_empty())
            .unwrap_or_else(|| ["low".to_string(), "medium".to_string(), "high".to_string()].to_vec())
    });
    s.stats.lock().unwrap().efforts = effort_levels(arch, l.tpl, raon_names.as_deref());
    say!("loaded {}", l.name);
    if let Some(mut w) = w.take() {
        let b = json!({"loaded": l.name}).to_string();
        let _ = write!(w, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{b}", b.len(), cors = serve::cors(&w));
    }
    let next = s.serve(Some(&mut l), &engine);
    let (own_drafts, ctx) = {
        let mut st = s.stats.lock().unwrap();
        let ctx = st.ctx;
        let d = matches!(l.r, Runner::Own(_)).then(|| st.draft_kind.zip(st.drafts)).flatten();
        st.unload(None);
        (d, ctx)
    };
    #[cfg(feature = "cvec")]
    {
        *s.cvec_meta.lock().unwrap() = None;
        s.cvec_on.store(false, Relaxed);
    }
    // A graceful stop (SIGTERM/stopped): the accepted requests have drained, so checkpoint the resident slots before
    // the expert-profile save and the model drop. The `--parallel` path does this in `serve_slots`, where the
    // scheduler's recency order is still available. Stop spill/GC and apply pending spill outcomes before the
    // shutdown deadline starts.
    if matches!(&next, Next::Stop) && !matches!(&l.r, Runner::Gpu(g) if g.slots() > 1)
        && let Runner::Gpu(g) = &mut l.r {
        s.stop_archive_background();
        g.poll_spill_completions();
        s.checkpoint_on_shutdown(g, &[], &[], |line| say!("{line}"));
    }
    if let Some((kind, (proposed, accepted))) = own_drafts && proposed > 0 {
        say!("{kind} drafts accepted {accepted}/{proposed} ({:.1}%)", 100.0 * accepted as f64 / proposed as f64);
    }
    // A failed profile save must not stop the server between two models.
    if let Err(e) = l.r.finish() { say!("{e:#}"); }
    Ok((next, ctx))
}

/// The side panel's device memory, expert cache and MTP counts, and every slot's record for `GET /slots`.
fn checkpoint_profiles(g: &GpuModel) {
    for part in g.parts() {
        if let Some(cache) = &part.cache && let Err(e) = cache.save_profile() {
            say!("saving expert profile: {e:#}");
        }
    }
}

fn gpu_stats(r: &Runner, s: &mut serve::Stats) {
    match r {
        Runner::Gpu(g) => { gpu_model_stats(g, s); publish_slots(g, s); }
        Runner::Own(_) => s.vram = rusting_strata::deepseek::mat::dev_stats().and_then(|d| d.2),
        _ => {}
    }
}

/// What a model outside the main engine leaves in the process: the GPUs of `deepseek::mat` and the `STRATA_*`
/// defaults its architecture set. Dropping it frees the GPUs and puts the variables back, so the next model (of any
/// architecture) starts clean.
struct OwnState(Vec<(&'static str, Option<std::ffi::OsString>)>);

impl OwnState {
    /// Called before a model of its own forward opens the GPUs (`Engine::own_margin` has set its `--vram-margin`);
    /// remembers the environment to restore on drop.
    fn new() -> OwnState {
        OwnState(["STRATA_DS_GPU", "STRATA_DS_GPU_FRACTION", "STRATA_DS_GPU_EXPERTS", "STRATA_DS_NOEVICT", "STRATA_GLM_PREFETCH"].map(|k| (k, std::env::var_os(k))).into())
    }
}

impl Drop for OwnState {
    fn drop(&mut self) {
        // `dev_free` clears the margin too.
        rusting_strata::deepseek::mat::dev_free();
        for (k, v) in &self.0 {
            unsafe { match v { Some(v) => std::env::set_var(k, v), None => std::env::remove_var(k) } }
        }
    }
}

/// HTTP status for a failed `/slots/{id}` action. Only a unified restore that would evict non-empty slots is a
/// conflict (the typed [`rusting_strata::gpu_model::EvictionConflict`]); every other failure, including a slot file
/// whose path contains `evict`, is a bad request. Kept out of the route so the mapping is testable without a GPU.
fn slot_action_status(err: &anyhow::Error) -> &'static str {
    let evict = err.chain().any(|e| e.downcast_ref::<rusting_strata::gpu_model::EvictionConflict>().is_some());
    if evict { "409 Conflict" } else { "400 Bad Request" }
}

#[cfg(test)]
mod slot_action_status_tests {
    use super::slot_action_status;
    use anyhow::Context;
    use rusting_strata::gpu_model::EvictionConflict;

    #[test]
    fn a_genuine_eviction_conflict_is_409() {
        // The context `GpuModel::restore_slot_file` adds around an install failure.
        let err = anyhow::Error::new(EvictionConflict { victims: vec![1, 2] })
            .context("restoring /mnt/slots/slot-0.bin");
        assert!(format!("{err:#}").contains("evict"));
        assert_eq!(slot_action_status(&err), "409 Conflict");
    }

    #[test]
    fn a_slot_file_error_under_an_evict_path_is_400() {
        // The same context `GpuModel::restore_slot_file` adds; `read_header` produces the real bad-magic failure.
        let mut bad = std::io::Cursor::new(b"not a STRATASLOT file".to_vec());
        let err = rusting_strata::slot_file::read_header(&mut bad)
            .map(|_| ())
            .with_context(|| format!("validating {}", std::path::Path::new("/mnt/slots/evict/slot-evict.bin").display()))
            .unwrap_err();
        assert!(format!("{err:#}").contains("evict"), "the fixture must exercise the old substring: {err:#}");
        assert_eq!(slot_action_status(&err), "400 Bad Request");
    }
}

fn gpu_model_stats(g: &GpuModel, s: &mut serve::Stats) {
    // Over every device of a layer split (issue #205).
    s.vram = g.parts().try_fold((0, 0), |a, p| p.gpu.mem_info().ok().map(|(f, t)| (a.0 + (t - f) as u64, a.1 + t as u64)));
    s.experts = g.parts().any(|p| p.cache.is_some()).then(|| g.parts().fold((0, 0), |a, p| (a.0 + p.hits as u64, a.1 + p.misses as u64)));
    s.drafts = (g.drafts.0 > 0).then_some((g.drafts.0 as u64, g.drafts.1 as u64));
    s.draft_kind = (g.drafts.0 > 0).then(|| gpu_draft_kind(g));
    let pc = g.parked_cache_snapshot();
    s.parked_cache = Some(serve::ParkedCacheStats {
        entries: pc.entries, bytes: pc.bytes, capacity_bytes: pc.capacity_bytes,
        hits: pc.hits, misses: pc.misses,
        miss_scope_mismatch: pc.miss_reason(ParkedMissReason::ScopeMismatch),
        miss_divergence_position: pc.miss_reason(ParkedMissReason::DivergencePosition),
        miss_capacity: pc.miss_reason(ParkedMissReason::Capacity),
        miss_disabled: pc.miss_reason(ParkedMissReason::Disabled),
        evictions: pc.evictions, restores: pc.restores,
    });
}

/// One `/slots` record. `cap`/`live`/`pinned` are the slot's real KV capacity, live history and pin; `saved` is
/// upstream's reusable-prefix length (kept as `n_cache_tokens`/`n_ctx_processed` additively). Every producer of
/// `GET /slots` goes through here, so the fork values cannot drift back to saved/global fabrications.
fn slot_snapshot(i: usize, cap: usize, live: usize, saved: usize, owner: u64,
                 held: bool, prefill: bool, pinned: bool) -> serve::SlotSnapshot {
    serve::SlotSnapshot {
        id: i, n_ctx: cap, is_processing: held || prefill,
        n_prompt_tokens: 0, n_prompt_tokens_processed: 0,
        n_ctx_processed: saved, n_cache_tokens: saved,
        owner, search_start: 0, n_evaluated_tokens: 0, n_past: live, pinned,
    }
}

#[cfg(test)]
fn slot_record(i: usize, cap: usize, live: usize, saved: usize, owner: u64,
               held: bool, prefill: bool, pinned: bool) -> Value {
    serde_json::to_value(slot_snapshot(i, cap, live, saved, owner, held, prefill, pinned)).expect("slot snapshot serializes")
}

#[cfg(test)]
mod slots_field_tests {
    use super::*;

    /// The fork's documented `/slots` values must be real: a pinned, prefill-only slot with a live history shorter
    /// than its saved reusable prefix and a per-slot capacity below the global context. Upstream's fields stay.
    #[test]
    fn slots_record_reports_real_fork_fields() {
        let rec = slot_record(1, 349_525, 12, 7, 42, false, true, true);
        assert_eq!(rec["pinned"], true, "the slot is pinned");
        assert_eq!(rec["is_processing"], true, "prefill-only slots are busy");
        assert_eq!(rec["n_past"], 12, "the live history, not the saved prefix");
        assert_eq!(rec["n_ctx"], 349_525, "the slot's capacity, not the global ctx");
        assert_eq!(rec["n_cache_tokens"], 7, "upstream field stays additive");
        assert_eq!(rec["n_ctx_processed"], 7, "upstream field stays additive");
        assert_eq!(rec["owner"], 42);
        assert_eq!(rec["search_start"], 0);
        assert_eq!(rec["n_evaluated_tokens"], 0);
    }
}

fn idle_slot(g: &GpuModel, i: usize) -> serve::SlotSnapshot {
    let (saved, owner) = g.slot_saved(i);
    serve::SlotSnapshot { id: i, n_ctx: g.ctx(), is_processing: false, n_ctx_processed: saved.len(),
        n_prompt_tokens: 0, n_prompt_tokens_processed: 0,
        n_cache_tokens: saved.len(), owner, search_start: 0, n_evaluated_tokens: 0,
        n_past: g.slot_tokens(i).len(), pinned: false }
}

fn publish_slots(g: &GpuModel, s: &mut serve::Stats) {
    let ctx = g.ctx();
    s.slot_list = (0..g.slots()).map(|i| {
        let (saved, owner) = g.slot_saved(i);
        slot_snapshot(i, g.kv_caps().get(i).copied().unwrap_or(ctx), g.slot_tokens(i).len(), saved.len(), owner,
            s.slot_held.get(i).copied().unwrap_or(false), s.slot_prefill.get(i).copied().unwrap_or(false),
            s.slot_pinned.get(i).copied().unwrap_or(false))
    }).collect();
    // Resize the published scheduler flags when a model with a different slot count was loaded.
    let n = g.slots();
    s.slot_held.resize(n, false);
    s.slot_prefill.resize(n, false);
    s.slot_pinned.resize(n, false);
}

/// Default models folder: `$XDG_DATA_HOME`, `%LOCALAPPDATA%` on Windows, else `~/.local/share`.
/// The totals behind `rustingstrata stats`, next to the default models folder.
fn usage_file() -> PathBuf { models_dir_default().with_file_name("usage.json") }

fn models_dir_default() -> PathBuf {
    std::env::var_os("XDG_DATA_HOME").or_else(|| std::env::var_os("LOCALAPPDATA")).map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".local/share"))
        .join("rusting_strata").join("models")
}

fn open_browser(url: &str) {
    #[cfg(windows)]
    let r = std::process::Command::new("cmd").args(["/c", "start", "", url]).spawn();
    #[cfg(target_os = "macos")]
    let r = std::process::Command::new("open").arg(url).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let r = std::process::Command::new("xdg-open").arg(url).spawn();
    if let Err(e) = r { say!("could not open a browser ({e}); open {url}"); }
}

/// One Messages API stream event.
fn sse(w: &mut impl Write, v: serde_json::Value) -> anyhow::Result<()> { Ok(write!(w, "event: {}\ndata: {v}\n\n", v["type"].as_str().unwrap_or_default())?) }

/// A whole reply split into (reasoning, answer) at `</think>`, as a streamed reply is split piece by piece.
fn split_think(open: bool, text: &str) -> (String, String) {
    let mut th = Think::new(open);
    let (mut r, mut a) = th.feed(text);
    let (r2, a2) = th.finish();
    r += &r2;
    a += &a2;
    (r, a)
}

/// The content of a whole Messages API reply: the reasoning as a `thinking` block (its signature empty: a local model
/// has none to give), then the answer as a `text` block, then the tool calls.
fn anthropic_content(reasoning: &str, text: &str, uses: Vec<serde_json::Value>) -> Vec<serde_json::Value> {
    let thinking = (!reasoning.is_empty()).then(|| json!({"type": "thinking", "thinking": reasoning, "signature": ""}));
    let text = (!text.is_empty()).then(|| json!({"type": "text", "text": text}));
    thinking.into_iter().chain(text).chain(uses).collect()
}

/// A streamed Messages API reply: the reasoning as a `thinking` block, then the answer as a `text` block. Each block
/// starts with its first piece and stops before the next one starts; `next` is the index the next block (a tool
/// call) takes. A thinking block gets an empty `signature_delta` before it stops, as the API requires.
struct AnthStream { think: Think, open: Option<bool>, next: usize }

impl AnthStream {
    fn new(think_open: bool) -> AnthStream { AnthStream { think: Think::new(think_open), open: None, next: 0 } }
    /// Sends what is safe to send of `t` (a `</think>` split over two pieces waits for the second).
    fn feed(&mut self, w: &mut impl Write, t: &str) -> anyhow::Result<()> {
        let p = self.think.feed(t);
        self.send(w, p)
    }
    /// Sends `rest` and what the splitter still holds, then stops the open block.
    fn finish(&mut self, w: &mut impl Write, rest: &str) -> anyhow::Result<()> {
        self.feed(w, rest)?;
        let p = self.think.finish();
        self.send(w, p)?;
        self.close(w)
    }
    fn send(&mut self, w: &mut impl Write, (r, a): (String, String)) -> anyhow::Result<()> {
        self.piece(w, true, &r)?;
        self.piece(w, false, &a)
    }
    fn piece(&mut self, w: &mut impl Write, thinking: bool, t: &str) -> anyhow::Result<()> {
        if t.is_empty() { return Ok(()); }
        if self.open != Some(thinking) {
            self.close(w)?;
            // The same shape as a whole reply's block; the (empty) signature also comes as a `signature_delta` at the end.
            let block = if thinking { json!({"type": "thinking", "thinking": "", "signature": ""}) } else { json!({"type": "text", "text": ""}) };
            sse(w, json!({"type": "content_block_start", "index": self.next, "content_block": block}))?;
            self.open = Some(thinking);
        }
        let delta = if thinking { json!({"type": "thinking_delta", "thinking": t}) } else { json!({"type": "text_delta", "text": t}) };
        sse(w, json!({"type": "content_block_delta", "index": self.next, "delta": delta}))
    }
    fn close(&mut self, w: &mut impl Write) -> anyhow::Result<()> {
        let Some(thinking) = self.open.take() else { return Ok(()) };
        if thinking {
            sse(w, json!({"type": "content_block_delta", "index": self.next, "delta": {"type": "signature_delta", "signature": ""}}))?;
        }
        sse(w, json!({"type": "content_block_stop", "index": self.next}))?;
        self.next += 1;
        Ok(())
    }
}

fn format_done_line(key_name: &str, last: &serve::Last, experts: &str, drafts: &str) -> String {
    let decode_s = last.decode_ms / 1e3;
    let prefill_s = last.prefill_ms / 1e3;
    // Cached prompt tokens were not prefilled again, so they do not count toward the prefill speed.
    let new_prompt = last.prompt_tokens.saturating_sub(last.cached_tokens);
    let decode_tps = if decode_s > 0.0 { last.completion_tokens as f64 / decode_s } else { 0.0 };
    let prefill_tps = if prefill_s > 0.0 { new_prompt as f64 / prefill_s } else { 0.0 };
    format!(
        "done: key={key_name} model={} prompt={} tok ({} cached) -> {} tok in {decode_s:.2} s, \
        decode {decode_tps:.1} tok/s, prefill {prefill_tps:.1} tok/s{experts}{drafts}, finish={}",
        last.model, last.prompt_tokens, last.cached_tokens, last.completion_tokens, last.finish
    )
}

fn llama_timings(l: &serve::Last, drafts: Option<(usize, usize)>) -> serde_json::Value {
    serve::timings(l.prompt_tokens, l.cached_tokens, l.completion_tokens, l.prefill_ms, l.decode_ms, drafts)
}

/// The chat page, served by the connection threads of `strata serve`.
use rusting_strata::serve::PAGE;

/// The Messages API needs the main engine: for another model the request gets a 400, and true is returned.
fn anthropic_refused(w: &mut TcpStream, r: &Runner) -> bool {
    let own = matches!(r, Runner::Own(_));
    if own { serve::send(w, "400 Bad Request", "application/json", r#"{"error":{"message":"the Messages API is not available for this model; use /v1/chat/completions","type":"invalid_request_error"}}"#); }
    own
}

enum Action { Load(ModelTarget, TcpStream), Unload(TcpStream) }

/// A parallel request arrived after a model transition was already claimed. Keep the first action and give this
/// caller an explicit response instead of silently dropping its connection.
fn reject_pending_action(action: Action) {
    let mut w = match action { Action::Load(_, w) | Action::Unload(w) => w };
    let b = json!({"error": {"message": "another model load or unload is already pending", "type": "conflict"}}).to_string();
    let _ = write!(w, "HTTP/1.1 409 Conflict\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{b}", b.len(), cors = serve::cors(&w));
}

fn reserve_action<T>(pending: &mut Option<T>, action: T) -> Result<(), T> {
    if pending.is_none() { *pending = Some(action); Ok(()) } else { Err(action) }
}

fn queue_action(next: &std::sync::Mutex<Option<Action>>, action: Action) {
    let mut pending = next.lock().unwrap();
    if let Err(action) = reserve_action(&mut pending, action) { drop(pending); reject_pending_action(action); }
}

#[cfg(test)]
mod perplexity_tests {
    use super::ppl_chunk;

    #[test]
    fn a_chunk_starts_with_bos_only_when_the_vocabulary_asks_for_one() {
        assert_eq!(ppl_chunk(&[7, 8, 9], Some(1)), [1, 8, 9]);
        assert_eq!(ppl_chunk(&[1, 8, 9], Some(1)), [1, 8, 9]);
        assert_eq!(ppl_chunk(&[7, 8, 9], None), [7, 8, 9]);
    }
}

#[cfg(test)]
mod pending_action_tests {
    use super::reserve_action;

    #[test]
    fn a_second_model_action_does_not_replace_the_first() {
        let mut pending = None;
        assert_eq!(reserve_action(&mut pending, "first"), Ok(()));
        assert_eq!(reserve_action(&mut pending, "second"), Err("second"));
        assert_eq!(pending, Some("first"));
    }
}

fn send_unload_reply(mut w: TcpStream, model: Option<&str>) {
    let b = json!({"status": "ok", "success": true, "unloaded": true, "model": model}).to_string();
    let _ = write!(w, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{b}", b.len(), cors = serve::cors(&w));
}

fn handle(mut w: TcpStream, q: anyhow::Result<serve::Request>, mut l: Option<&mut Loaded>, e: &Engine, s: &Serving, i: usize,
    next: &mut Option<Action>) -> anyhow::Result<()> {
    // The response head of a streamed chat that waited in the queue may be out already: then a refusal is one
    // error line of the stream.
    let head_sent = q.as_ref().ok().and_then(|r| r.queued.as_ref()).is_some_and(|x| x.take());
    let send = |w: &mut TcpStream, status: &str, v: serde_json::Value| -> anyhow::Result<()> {
        let b = v.to_string();
        if head_sent { return Ok(write!(w, "data: {b}\n\n")?) }
        Ok(write!(w, "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{b}", b.len(), cors = serve::cors(w))?)
    };
    // A malformed request gets a 400 (best effort: the client may be gone) and is still logged.
    let serve::Request { method, path, host, auth, json, form, body, .. } = match q {
        Ok(q) => q,
        Err(err) => {
            let _ = send(&mut w, "400 Bad Request", json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}}));
            return Err(err);
        }
    };
    let created = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH)?.as_secs();
    // Browsers can reach a loopback server: the Host check stops DNS rebinding, and requiring a JSON content type
    // makes a cross-site POST need a CORS preflight, which is answered only with `--cors-origin`.
    // With a key the check is not needed (a rebinding page has no key) and would refuse a reverse proxy's Host.
    // Claude Code adds `?beta=true`.
    let route = path.split('?').next().unwrap_or_default();
    let keys = s.keys.read().unwrap().clone();
    if !keys.any() && !serve::host_ok(&host, &s.addr, &s.allowed_hosts) { return send(&mut w, "403 Forbidden", json!({"error": {"message": "bad Host header: name this host with --allowed-hosts, or set --api-key", "type": "forbidden"}})); }
    // Unsupported requests never reach a handler. Keep the JSON check on every mutation.
    if method == "POST" && route.starts_with("/v1/") && !matches!(route,
        "/v1/chat/completions" | "/v1/messages" | "/v1/messages/count_tokens" | "/v1/vram" | "/v1/models/unload") {
        if keys.who(&auth).is_none() {
            return send(&mut w, "401 Unauthorized", json!({"error":{"message":"missing or wrong API key","type":"invalid_api_key"}}));
        }
        return send(&mut w, "404 Not Found", json!({"error":{"type":"not_supported","message":"Supported POST routes include /v1/chat/completions, /v1/messages and /v1/messages/count_tokens"}}));
    }
    // `/api/unload` also takes a form post or an empty body (a chat server's slash command), but only with a key:
    // without one, any web page could send that request from the browser of the person who runs the server.
    if method == "POST" && !json && !(matches!(route, "/api/unload" | "/v1/models/unload" | "/models/unload") && keys.any() && (form || body.is_empty())) {
        return send(&mut w, "415 Unsupported Media Type", json!({"error": {"message": "Content-Type must be application/json", "type": "invalid_request_error"}}));
    }
    let Some(who) = keys.who(&auth) else { return send(&mut w, "401 Unauthorized", json!({"error": {"message": "missing or wrong API key", "type": "invalid_api_key"}})) };
    // Customer keys may not load models, download files or read the server's stats. `/slots` is read-only slot
    // state (busy, cached tokens, owner), so it is allowed here too.
    if !who.admin && !matches!(route, "/v1/chat/completions" | "/v1/messages" | "/v1/messages/count_tokens" | "/v1/models" | "/tokenize" | "/detokenize" | "/apply-template" | "/slots") {
        return send(&mut w, "403 Forbidden", json!({"error": {"message": "this key may use only /v1/chat/completions, /v1/messages (and count_tokens), /v1/models, /slots, /apply-template, /tokenize and /detokenize", "type": "permission_error"}}));
    }
    match (method.as_str(), route) {
        // `GET /slots`: the upstream llama-server route below answers it from the model-thread snapshot
        // (n_slots, owner and live progress); the fork's compatibility fields are added in the reply helper.
        // The conversation archive (docs/SLOT-ARCHIVE.md §12.2). Admin-only like the slot routes above, and the
        // archive routes answer before the generic `/slots/{id}` parser.
        ("GET", "/slots/archive") => {
            let Some(archive) = &s.archive else {
                return send(&mut w, "501 Not Implemented", json!({"error": {
                    "message": "This server does not have a slot archive. Start it with `--slot-archive-dir`",
                    "type": "not_supported"}}));
            };
            let query = path.split('?').nth(1).unwrap_or("");
            let limit = query.split('&').find_map(|kv| kv.strip_prefix("limit=")).and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
            let owner = query.split('&').find_map(|kv| kv.strip_prefix("owner=")).and_then(|v| v.parse::<u64>().ok());
            let fingerprint = query.split('&').find_map(|kv| kv.strip_prefix("fingerprint="))
                .and_then(|v| u64::from_str_radix(v, 16).ok());
            let (dir, budget, used, pinned_bytes, entries) = {
                let a = match archive.lock() { Ok(a) => a, Err(_) => return send(&mut w, "500 Internal Server Error", json!({"error": {"message": "slot archive lock poisoned", "type": "server_error"}})) };
                let st = a.stats();
                let mut entries = a.list(owner, 0);
                if let Some(fp) = fingerprint { entries.retain(|e| e.fingerprint == fp); }
                if limit > 0 { entries.truncate(limit); }
                // The restore path leases an entry for the whole async read/install; this is an approximate
                // "in flight" flag (it can also be set by the short lookup lease). Additive, so phase-1 clients
                // that do not know it are unaffected.
                let entries: Vec<_> = entries.into_iter().map(|e| { let leased = a.leases(&e.id); (e, leased) }).collect();
                (a.config().dir.display().to_string(), st.budget_bytes, st.bytes, a.pinned_bytes(), entries)
            };
            let entries: Vec<Value> = entries.into_iter().map(|(e, leased)| json!({
                "id": e.id,
                "owner": e.owner,
                "n_tokens": e.n_tokens,
                "bytes": e.bytes,
                "created_ms": e.created_ms,
                "last_used_ms": e.last_used_ms,
                "pinned": e.pinned,
                "restoring": leased > 0,
                "reason": e.reason,
                "fingerprint": format!("{:016x}", e.fingerprint),
                // Additive: 1 = a v1 `STRATASLOT` file, 2 = a segmented entry (state file + KV segments). The
                // segment ids and paths stay internal; operators only need to tell the two formats apart.
                "format": e.format,
            })).collect();
            send(&mut w, "200 OK", json!({"dir": dir, "budget_bytes": budget, "used_bytes": used, "pinned_bytes": pinned_bytes, "entries": entries}))
        }
        ("DELETE", r) if r.starts_with("/slots/archive/") => {
            let Some(archive) = &s.archive else {
                return send(&mut w, "501 Not Implemented", json!({"error": {
                    "message": "This server does not have a slot archive. Start it with `--slot-archive-dir`",
                    "type": "not_supported"}}));
            };
            let id = r.trim_start_matches("/slots/archive/");
            if id.is_empty() || id.contains('/') {
                return send(&mut w, "400 Bad Request", json!({"error": {"message": "Invalid archive entry id", "type": "invalid_request_error"}}));
            }
            let mut a = match archive.lock() { Ok(a) => a, Err(_) => return send(&mut w, "500 Internal Server Error", json!({"error": {"message": "slot archive lock poisoned", "type": "server_error"}})) };
            // A lease means a restore is reading the file: deleting it now would pull the file out from under that
            // restore, so answer a clear conflict instead of the core's lease error. The check and the delete share
            // the archive lock, so no new lease can slip in between them.
            let held = a.leases(id);
            if held > 0 {
                drop(a);
                return send(&mut w, "409 Conflict", json!({"error": {
                    "message": format!("archive entry {id} is leased by {held} in-flight restore(s); retry after it completes"),
                    "type": "conflict"}}));
            }
            let res = a.delete(id);
            drop(a);
            match res {
                Ok(freed) => send(&mut w, "200 OK", json!({"id": id, "deleted": true, "freed_bytes": freed})),
                Err(err) => send(&mut w, "404 Not Found", json!({"error": {"message": format!("{err:#}"), "type": "not_found"}})),
            }
        }
        ("POST", "/slots/archive/gc") => {
            let Some(archive) = &s.archive else {
                return send(&mut w, "501 Not Implemented", json!({"error": {
                    "message": "This server does not have a slot archive. Start it with `--slot-archive-dir`",
                    "type": "not_supported"}}));
            };
            let res = match archive.lock() { Ok(mut a) => a.gc(), Err(_) => Err(anyhow::anyhow!("slot archive lock poisoned")) };
            match res {
                Ok(r) => send(&mut w, "200 OK", json!({"evicted": r.evicted, "expired": r.expired, "freed_bytes": r.freed_bytes})),
                Err(err) => send(&mut w, "500 Internal Server Error", json!({"error": {"message": format!("{err:#}"), "type": "server_error"}})),
            }
        }
        // Admin pin/unpin of one archive entry: `POST /slots/archive/{id}?action=pin|unpin`. It must answer before
        // the generic `/slots/{id}` parser below, which would treat the entry id as a slot number. The body is
        // ignored (the existing POST content-type check still applies).
        ("POST", r) if r.starts_with("/slots/archive/") => {
            let Some(archive) = &s.archive else {
                return send(&mut w, "501 Not Implemented", json!({"error": {
                    "message": "This server does not have a slot archive. Start it with `--slot-archive-dir`",
                    "type": "not_supported"}}));
            };
            let id = r.trim_start_matches("/slots/archive/");
            if id.is_empty() || id.contains('/') {
                return send(&mut w, "400 Bad Request", json!({"error": {"message": "Invalid archive entry id", "type": "invalid_request_error"}}));
            }
            let query = path.split('?').nth(1).unwrap_or("");
            let pinned = match query.split('&').find_map(|kv| kv.strip_prefix("action=")).unwrap_or("") {
                "pin" => true,
                "unpin" => false,
                other => return send(&mut w, "400 Bad Request", json!({"error": {
                    "message": format!("Invalid archive action {other:?}: use action=pin or action=unpin"),
                    "type": "invalid_request_error"}})),
            };
            let res = match archive.lock() {
                Ok(mut a) => {
                    // `set_pinned` has no getter by id, and a missing id must be 404 rather than a pin-cap 409.
                    match a.list(None, 0).into_iter().find(|e| e.id == id) {
                        None => PinResult::Missing,
                        Some(entry) => {
                            // Mirror the core's documented cap rule so the HTTP answer is a conflict rather than
                            // a string-matched error. Already-pinned entries add no bytes.
                            let cap = a.policy().2;
                            let after = if pinned && !entry.pinned {
                                a.pinned_bytes().saturating_add(entry.bytes)
                            } else { a.pinned_bytes() };
                            if pinned && cap > 0 && after > cap {
                                PinResult::OverCap { after, cap }
                            } else {
                                match a.set_pinned(id, pinned) {
                                    Ok(()) => PinResult::Done,
                                    Err(err) => PinResult::Failed(err),
                                }
                            }
                        }
                    }
                }
                Err(_) => return send(&mut w, "500 Internal Server Error", json!({"error": {"message": "slot archive lock poisoned", "type": "server_error"}})),
            };
            match res {
                PinResult::Done => send(&mut w, "200 OK", json!({"id": id, "pinned": pinned})),
                PinResult::OverCap { after, cap } => send(&mut w, "409 Conflict", json!({"error": {
                    "message": format!("pinning {id} would use {after} pinned bytes, over the {cap}-byte pin cap"),
                    "type": "conflict"}})),
                PinResult::Failed(err) => send(&mut w, "500 Internal Server Error", json!({"error": {"message": format!("{err:#}"), "type": "server_error"}})),
                PinResult::Missing => send(&mut w, "404 Not Found", json!({"error": {"message": format!("no archive entry {id}"), "type": "not_found"}})),
            }
        }
        ("POST", r) if r.starts_with("/slots/") => {
            let query = path.split('?').nth(1).unwrap_or("");
            let action = query.split('&').find_map(|kv| kv.strip_prefix("action=")).unwrap_or("");
            // `action=checkpoint` writes to the conversation archive and takes no client filename, so it does not
            // need `--slot-save-path` (docs/SLOT-ARCHIVE.md §12.2).
            if action == "checkpoint" {
                let Some(id) = r.strip_prefix("/slots/").and_then(|x| x.parse::<usize>().ok()) else {
                    return send(&mut w, "400 Bad Request", json!({"error": {"message": "Invalid slot ID", "type": "invalid_request_error"}}));
                };
                let Some(archive) = s.archive.clone() else {
                    return send(&mut w, "501 Not Implemented", json!({"error": {
                        "message": "This server does not have a slot archive. Start it with `--slot-archive-dir`",
                        "type": "not_supported"}}));
                };
                let Some(l) = l.as_deref_mut() else {
                    return send(&mut w, "503 Service Unavailable", json!({"error": {"message": "no model loaded", "type": "server_error"}}));
                };
                let res = match &mut l.r {
                    Runner::Gpu(g) => {
                        if id >= g.slots() {
                            return send(&mut w, "400 Bad Request", json!({"error": {"message": "Invalid slot ID", "type": "invalid_request_error"}}));
                        }
                        let target = g.current_slot();
                        // Use the slot's recorded scope (#32), not the incoming request's: the state in this slot
                        // belongs to the conversation that put it there.
                        let slot_conv = g.slot_conversation(id).map(str::to_string);
                        checkpoint_slot_sync(&archive, g, id, target, "checkpoint", false, slot_conv.as_deref()).and_then(|cp| {
                            cp.map(|cp| json!({
                                "id_slot": id,
                                "id": cp.id,
                                "n_saved": cp.n_saved,
                                "n_written": cp.n_written,
                                "timings": {"save_ms": cp.save_ms},
                            })).ok_or_else(|| anyhow::anyhow!("slot {id} has nothing to checkpoint (empty, partial, image or under --slot-archive-min-tokens)"))
                        })
                    }
                    Runner::Slot(c) => { c.owner = who.id; c.slot_checkpoint(id) }
                    _ => Err(anyhow::anyhow!("slot actions need a GPU model")),
                };
                return match res {
                    Ok(v) => send(&mut w, "200 OK", v),
                    Err(err) => send(&mut w, "400 Bad Request", json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}})),
                };
            }
            let Some(dir) = s.slot_dir.as_deref() else {
                return send(&mut w, "501 Not Implemented", json!({"error": {
                    "message": "This server does not support slots action. Start it with `--slot-save-path`",
                    "type": "not_supported"}}));
            };
            let Some(id) = r.strip_prefix("/slots/").and_then(|x| x.parse::<usize>().ok()) else {
                return send(&mut w, "400 Bad Request", json!({"error": {"message": "Invalid slot ID", "type": "invalid_request_error"}}));
            };
            if !matches!(action, "save" | "restore" | "erase") {
                return send(&mut w, "400 Bad Request", json!({"error": {"message": "Invalid slots action", "type": "invalid_request_error"}}));
            }
            let force = query.split('&').any(|kv| kv == "force=1" || kv == "force=true");
            let file = if action == "erase" {
                PathBuf::new()
            } else {
                let Some(name) = serde_json::from_slice::<Value>(&body).ok().and_then(|v| v["filename"].as_str().map(str::to_owned)) else {
                    return send(&mut w, "400 Bad Request", json!({"error": {"message": "Invalid filename", "type": "invalid_request_error"}}));
                };
                if let Err(err) = rusting_strata::slot_file::validate_filename(&name) {
                    return send(&mut w, "400 Bad Request", json!({"error": {"message": format!("Invalid filename: {err:#}"), "type": "invalid_request_error"}}));
                }
                dir.join(name)
            };
            let Some(l) = l.as_deref_mut() else {
                return send(&mut w, "503 Service Unavailable", json!({"error": {"message": "no model loaded", "type": "server_error"}}));
            };
            let t = Instant::now();
            let res = match &mut l.r {
                Runner::Gpu(g) => {
                    // Validate before touching the model: `slot_tokens` indexes `self.seqs` and would panic on an
                    // out-of-range ID, and the request must not change `owner` when it is rejected. Same answer as
                    // the scheduled path (`controls`), so both serving paths return the same 400.
                    if id >= g.slots() {
                        return send(&mut w, "400 Bad Request", json!({"error": {"message": "Invalid slot ID", "type": "invalid_request_error"}}));
                    }
                    g.owner = who.id;
                    match action {
                        "save" => g.save_slot_file(id, &file).map(|bytes| {
                            let n = g.slot_tokens(id).len();
                            json!({
                                "id_slot": id,
                                "filename": file.file_name().and_then(|s| s.to_str()).unwrap_or_default(),
                                "n_saved": n,
                                "n_written": bytes,
                                "timings": {"save_ms": t.elapsed().as_secs_f64() * 1e3},
                            })
                        }),
                        "restore" => g.restore_slot_file(id, &file, force).map(|bytes| {
                            let n = g.slot_tokens(id).len();
                            json!({
                                "id_slot": id,
                                "filename": file.file_name().and_then(|s| s.to_str()).unwrap_or_default(),
                                "n_restored": n,
                                "n_read": bytes,
                                "timings": {"restore_ms": t.elapsed().as_secs_f64() * 1e3},
                            })
                        }),
                        "erase" => g.erase_slot(id).map(|n| json!({"id_slot": id, "n_erased": n})),
                        _ => unreachable!(),
                    }
                }
                Runner::Slot(c) => {
                    c.owner = who.id;
                    match action {
                        "save" => c.slot_save(id, file, who.id),
                        "restore" => c.slot_restore(id, file, force),
                        "erase" => c.slot_erase(id),
                        _ => unreachable!(),
                    }
                }
                _ => Err(anyhow::anyhow!("slot actions need a GPU model")),
            };
            match res {
                Ok(v) => send(&mut w, "200 OK", v),
                Err(err) => {
                    let msg = format!("{err:#}");
                    let status = slot_action_status(&err);
                    send(&mut w, status, json!({"error": {"message": msg, "type": "invalid_request_error"}}))
                }
            }
        }
        ("GET", "/api/models") => {
            // Keep the remembered model selected, and tell the page whether it is actually asleep.
            let asleep = s.asleep.lock().unwrap().clone();
            let efforts = s.stats.lock().unwrap().efforts.clone();
            let models: Vec<_> = s.models().into_iter().map(|(id, target, n)| {
                let p = &target.path;
                let unloaded = asleep.as_ref().is_some_and(|(a, _)| a.same(&target));
                let image = match e.aux.iter().find(|(k, _)| same_file(k, p)).and_then(|(_, a)| a.0.as_ref()) {
                    Some(m) => m.as_os_str() != "none",
                    None => s.engine_for(&target, e).mmproj_for(p).is_some(),
                };
                let engine = s.engine_for(&target, e);
                let calibrations: Vec<_> = ["cuda", "hip", "vulkan"].into_iter()
                    .filter(|b| engine.backend.as_deref().is_none_or(|selected| selected == *b))
                    .filter(|b| calibration_path(p, b, &engine.device).is_file()).collect();
                json!({"id": id, "bytes": n, "image": image, "calibrations": calibrations,
                    "loaded": l.as_ref().is_some_and(|l| l.target.same(&target)) || unloaded, "unloaded": unloaded})
            }).collect();
            // The values in effect: with a model loaded, `chunk` and `mtp` include its calibration.
            let dynamic_on = match l.as_ref().map(|l| &l.r) {
                Some(Runner::Gpu(g)) => g.pf_chunk_bounds().is_some(),
                Some(_) => false,
                None => e.chunk == Some(ChunkArg::Dynamic),
            };
            let shown_chunk = match l.as_ref().map(|l| &l.r) {
                Some(Runner::Gpu(g)) => Some(g.pf_chunk()),
                _ => e.chunk.map(|c| match c { ChunkArg::Fixed(n) => n, ChunkArg::Dynamic => auto_min_chunk(e.ctx) }),
            };
            let cvec_opt: Option<serde_json::Value> = {
                #[cfg(feature = "cvec")]
                {
                    l.as_ref().and_then(|l| match &l.r {
                        Runner::Gpu(g) => g.cvec_info(),
                        Runner::Cpu(m, _) => m.cvec_info(),
                        Runner::Slot(_) | Runner::Own(_) => s.cvec_meta.lock().unwrap().clone(),
                        Runner::Spark(_) => None,
                        #[cfg(test)]
                        Runner::Scripted { .. } => None,
                    }).map(|mut v| {
                        v["enabled"] = json!(s.cvec_on.load(Relaxed));
                        v
                    })
                }
                #[cfg(not(feature = "cvec"))]
                { None }
            };
            let options = json!({"ctx": e.ctx, "kv": e.kv, "cache_ram": e.cache_ram, "vram_margin": if e.margin_given() { json!(e.vram_margin.join(",")) } else { json!(null) }, "mtp": e.mtp, "chunk": shown_chunk, "chunk_dynamic": dynamic_on,
                "parallel": e.parallel, "device": e.device.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(","),
                "auto_unload": s.idle.lock().unwrap().map_or(0, |d| d.as_secs()),
                "gpu": e.gpu, "ctx_train": s.stats.lock().unwrap().ctx_train,
                // The loaded model's projector and n-gram table as the page chose them ("" for the default), and the
                // projector it uses.
                "mmproj": l.as_ref().and_then(|l| e.aux.get(&l.target.path)?.0.as_ref()).map_or(String::new(), |p| p.display().to_string()),
                "ple": l.as_ref().and_then(|l| e.aux.get(&l.target.path)?.1.as_ref()).map_or(String::new(), |p| p.display().to_string()),
                "ple_rows": e.ple_rows.as_deref().unwrap_or(""),
                "threads": e.threads.unwrap_or(0),
                "mmproj_used":l.as_ref().and_then(|l| e.mmproj_for(&l.target.path)).map(|p| p.display().to_string()),
                "cvec": cvec_opt,
                // false: a GPU model with no calibration file (the page offers to calibrate it).
                "calibrated": l.as_ref().filter(|l| e.gpu && !matches!(l.r, Runner::Own(_))).map(|l| calibration_path(&l.target.path, &s.stats.lock().unwrap().backend, &e.device).exists())});
            send(&mut w, "200 OK", json!({"dir": s.dir, "models": models, "options": options, "reasoning_effort": efforts}))
        }
        #[cfg(feature = "cvec")]
        ("GET", "/api/cvec") => {
            let info = l.as_ref().and_then(|l| match &l.r {
                Runner::Gpu(g) => g.cvec_info(),
                Runner::Cpu(m, _) => m.cvec_info(),
                Runner::Slot(_) | Runner::Own(_) => s.cvec_meta.lock().unwrap().clone(),
                Runner::Spark(_) => None,
                #[cfg(test)]
                Runner::Scripted { .. } => None,
            })
            .map(|mut v| {
                v["enabled"] = json!(s.cvec_on.load(Relaxed));
                v
            })
            .unwrap_or_else(|| json!({"loaded": false, "enabled": false}));
            send(&mut w, "200 OK", info)
        }
        #[cfg(feature = "cvec")]
        ("POST", "/api/cvec") => {
            let Some(l) = l else { return send(&mut w, "503 Service Unavailable", json!({"error": {"message": "no model loaded", "type": "server_error"}})) };
            let Some(mut meta) = (match &l.r {
                Runner::Gpu(g) => g.cvec_info(),
                Runner::Cpu(m, _) => m.cvec_info(),
                Runner::Slot(_) | Runner::Own(_) => s.cvec_meta.lock().unwrap().clone(),
                Runner::Spark(_) => None,
                #[cfg(test)]
                Runner::Scripted { .. } => None,
            }) else {
                return send(&mut w, "400 Bad Request", json!({"error": {"message": "no control vector loaded", "type": "invalid_request_error"}}));
            };
            let v: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
            let req_on = if let Some(b) = v["enabled"].as_bool() {
                Some(b)
            } else if v["toggle"].as_bool() == Some(true) {
                None
            } else {
                return send(&mut w, "400 Bad Request", json!({"error": {"message": "expected {\"enabled\": bool} or {\"toggle\": true}", "type": "invalid_request_error"}}));
            };
            let on = match &mut l.r {
                Runner::Gpu(g) => {
                    let on = req_on.unwrap_or_else(|| !s.cvec_on.load(Relaxed));
                    if let Err(err) = g.set_cvec_enabled(on) {
                        return send(&mut w, "500 Internal Server Error", json!({"error": {"message": format!("{err:#}"), "type": "server_error"}}));
                    }
                    s.cvec_on.store(on, Relaxed);
                    on
                }
                Runner::Cpu(m, _) => {
                    let on = req_on.unwrap_or_else(|| !s.cvec_on.load(Relaxed));
                    m.set_cvec_enabled(on);
                    s.cvec_on.store(on, Relaxed);
                    on
                }
                Runner::Own(_) => {
                    let on = req_on.unwrap_or_else(|| !s.cvec_on.load(Relaxed));
                    s.cvec_on.store(on, Relaxed);
                    rusting_strata::cvec::set_active_enabled(on);
                    on
                }
                Runner::Slot(_) => match req_on {
                    Some(b) => { s.cvec_on.store(b, Relaxed); b }
                    None => !s.cvec_on.fetch_xor(true, std::sync::atomic::Ordering::AcqRel),
                },
                Runner::Spark(_) => return send(&mut w, "400 Bad Request", json!({"error": {"message": "no control vector loaded", "type": "invalid_request_error"}})),
                #[cfg(test)]
                Runner::Scripted { .. } => return send(&mut w, "400 Bad Request", json!({"error": {"message": "no control vector loaded", "type": "invalid_request_error"}})),
            };
            meta["enabled"] = json!(on);
            if matches!(l.r, Runner::Slot(_)) {
                say!("control vector (default for new requests): {}", if on { "on" } else { "off" });
            } else {
                say!("control vector: {}", if on { "on" } else { "off" });
            }
            send(&mut w, "200 OK", meta)
        }
        // Answered once the model has loaded (or failed to).
        ("POST", "/api/load") => {
            let v = serde_json::from_slice::<serde_json::Value>(&body).unwrap_or_default();
            let id = v["model"].as_str().unwrap_or_default();
            // `--auto-unload` belongs to the server, not to a model: seconds, 0 for never.
            let idle = &v["options"]["auto_unload"];
            if !idle.is_null() && idle.as_u64().is_none() { return send(&mut w, "400 Bad Request", json!({"error": {"message": "auto_unload must be a whole number of seconds (0: never)", "type": "invalid_request_error"}})); }
            // `path` names a file outside the models folder; check it before adding so bad options do not register it.
            let path = v["path"].as_str().map(PathBuf::from);
            if let Some(p) = &path && let Err(err) = gguf_file(p) { return send(&mut w, "400 Bad Request", json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}})); }
            let target = match &path {
                Some(p) => Some(ModelTarget::by_path(p.clone(), &s.routed)),
                None => s.models().into_iter().find(|m| m.0 == id).map(|m| m.1),
            };
            let base_e = target.as_ref().map_or(e, |t| s.engine_for(t, e));
            if let Err(err) = base_e.with(&v["options"]).and_then(|mut e| e.set_aux(&v["options"], Path::new(""))) { return send(&mut w, "400 Bad Request", json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}})); }
            match target {
                Some(p) => {
                    if let Some(raw) = &path && p.section.is_none() && let Err(err) = s.add(raw) {
                        return send(&mut w, "400 Bad Request", json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}}));
                    }
                    // `calibrate: true` measures the model first; it travels with the options to the load loop.
                    let mut o = v["options"].clone();
                    if v["calibrate"] == true { if !o.is_object() { o = json!({}); } o["calibrate"] = true.into(); }
                    if let Some(n) = idle.as_u64() { *s.idle.lock().unwrap() = (n > 0).then(|| Duration::from_secs(n)); }
                    *s.opts.lock().unwrap() = o; *next = Some(Action::Load(p, w)); Ok(())
                }
                None => send(&mut w, "404 Not Found", json!({"error": {"message": format!("no model {id:?} in {}", s.dir.display()), "type": "not_found"}})),
            }
        }
        // The normal model thread owns the transition. Its caller answers only after the runner is dropped.
        // `/models/unload` and `/v1/models/unload` are llama-server's names; its `{"model": id}` body is taken and
        // the id ignored, since one model is loaded at a time.
        ("POST", "/api/unload" | "/v1/models/unload" | "/models/unload") => {
            let bad = || json!({"error": {"message": "model unload expects an empty JSON object or {\"model\": name}", "type": "invalid_request_error"}});
            if !form && !body.is_empty() {
                let Ok(v) = serde_json::from_slice::<serde_json::Value>(&body) else { return send(&mut w, "400 Bad Request", bad()) };
                if !v.as_object().is_some_and(|o| o.iter().all(|(k, v)| k == "model" && v.is_string())) {
                    return send(&mut w, "400 Bad Request", bad());
                }
            }
            *next = Some(Action::Unload(w));
            Ok(())
        }
        ("POST", "/api/hf/files") => {
            let repo = serde_json::from_slice::<serde_json::Value>(&body).ok().and_then(|v| v["repo"].as_str().map(String::from)).unwrap_or_default();
            match hf::list_for_web(&repo) {
                Ok(reply) => send(&mut w, "200 OK", reply),
                Err(err) => send(&mut w, "502 Bad Gateway", json!({"error": {"message": format!("{err:#}"), "type": "server_error"}})),
            }
        }
        // llama-server's slot files (`--slot-save-path`).
        ("POST", r) if r.starts_with("/slots/") => {
            let bad = |w: &mut TcpStream, m: String| send(w, "400 Bad Request", json!({"error": {"message": m, "type": "invalid_request_error"}}));
            let Some(dir) = &s.slot_dir else { return send(&mut w, "501 Not Implemented", json!({"error": {"message": "slot save and restore need --slot-save-path", "type": "not_supported_error"}})) };
            let Some(l) = l else { return send(&mut w, "503 Service Unavailable", json!({"error": {"message": "no model loaded", "type": "server_error"}})) };
            let Ok(id) = r["/slots/".len()..].parse::<usize>() else { return bad(&mut w, format!("bad slot id in {r}")) };
            let action = path.split_once('?').and_then(|(_, q)| q.split('&').find_map(|kv| kv.strip_prefix("action="))).unwrap_or_default().to_string();
            let file = match action.as_str() {
                "erase" => None,
                "save" | "restore" => {
                    let v = serde_json::from_slice::<serde_json::Value>(&body).unwrap_or_default();
                    let f = v["filename"].as_str().unwrap_or_default();
                    if !serve::plain_file_name(f) { return bad(&mut w, format!("bad filename {f:?}: a plain file name, no folders")); }
                    Some((f.to_string(), dir.join(f)))
                }
                a => return bad(&mut w, format!("action must be save, restore or erase, not {a:?}")),
            };
            let res = match &mut l.r {
                Runner::Gpu(g) => {
                    let r = slot_action(g, id, &action, file, who.id);
                    publish_slots(g, &mut s.stats.lock().unwrap());
                    r
                }
                Runner::Slot(c) => {
                    let (back, rx) = std::sync::mpsc::channel();
                    c.tx.send(Job::Slot { slot: id, action, file, owner: who.id, back }).map_err(|_| anyhow::anyhow!("model gone"))
                        .and_then(|_| rx.recv().map_err(|_| anyhow::anyhow!("model gone"))?)
                }
                _ => return send(&mut w, "501 Not Implemented", json!({"error": {"message": "slot save and restore are not available for this model", "type": "not_supported_error"}})),
            };
            match res { Ok(v) => send(&mut w, "200 OK", v), Err(err) => bad(&mut w, format!("{err:#}")) }
        }
        // Give expert-cache VRAM to another program, or take it back (`GpuModel::vram_reserve`).
        ("POST", "/v1/vram") => {
            let bad = |w: &mut TcpStream, m: String| send(w, "400 Bad Request", json!({"error": {"message": m, "type": "invalid_request_error"}}));
            let reserve = match serve::vram_reserve_request(&body) { Ok(r) => r, Err(e) => return bad(&mut w, format!("{e:#}")) };
            let Some(l) = l else { return send(&mut w, "503 Service Unavailable", json!({"error": {"message": "no model loaded", "type": "server_error"}})) };
            let res = match &mut l.r {
                Runner::Gpu(g) => g.vram_reserve(reserve),
                Runner::Slot(c) => {
                    let (back, rx) = std::sync::mpsc::channel();
                    c.tx.send(Job::Vram { reserve, back }).map_err(|_| anyhow::anyhow!("model gone"))
                        .and_then(|_| rx.recv().map_err(|_| anyhow::anyhow!("model gone"))?)
                }
                _ => return send(&mut w, "501 Not Implemented", json!({"error": {"message": "only the main engine's expert cache can be resized", "type": "not_supported_error"}})),
            };
            match res { Ok(v) => send(&mut w, "200 OK", v), Err(err) => bad(&mut w, format!("{err:#}")) }
        }
        ("GET", "/slots") => {
            let (status, body) = serve::inline_slots_reply(&s.stats.lock().unwrap(), Some(&who));
            send(&mut w, status, body)
        }
        ("GET", "/api/download") => send(&mut w, "200 OK", json!(*s.dl.lock().unwrap())),
        ("POST", "/api/download/cancel") => { s.dl.lock().unwrap().cancel = true; send(&mut w, "200 OK", json!(*s.dl.lock().unwrap())) }
        // Runs on its own thread so chats go on meanwhile; the page polls GET /api/download.
        ("POST", "/api/download") => {
            let v: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
            let (repo, file) = (v["repo"].as_str().unwrap_or_default().to_string(), v["file"].as_str().unwrap_or_default().to_string());
            let mut g = s.dl.lock().unwrap();
            if g.running { drop(g); return send(&mut w, "409 Conflict", json!({"error": {"message": "a download is already running", "type": "conflict"}})); }
            *g = hf::Progress { repo: repo.clone(), file: file.clone(), running: true, ..Default::default() };
            drop(g);
            let (dl, dir) = (s.dl.clone(), s.dir.clone());
            std::thread::spawn(move || {
                let r = hf::download(&repo, &file, &dir, &dl);
                if let Err(e) = &r { say!("download {repo} {file}: {e:#}"); } else { say!("downloaded {repo} {file}"); }
                let mut g = dl.lock().unwrap();
                (g.running, g.error) = (false, r.err().map(|e| format!("{e:#}")));
            });
            send(&mut w, "202 Accepted", json!(*s.dl.lock().unwrap()))
        }
        // llama-server's /apply-template: the same body as a chat request, rendered with the GGUF's own
        // tokenizer.chat_template. It works with or without --jinja, and customer keys may use it to check a
        // prompt before sending the chat request. `add_generation_prompt` may be set to false to see a prefix.
        ("POST", "/apply-template") => {
            let Some(l) = l else { return send(&mut w, "503 Service Unavailable", json!({"error": {"message": "no model loaded", "type": "server_error"}})) };
            let Some(src) = l.jinja_source.as_deref() else {
                return send(&mut w, "400 Bad Request", json!({"error": {"message": "the GGUF has no tokenizer.chat_template", "type": "invalid_request_error"}}));
            };
            let req = match serve::chat_request(&body) {
                Ok(q) => q,
                Err(err) => return send(&mut w, "400 Bad Request", json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}})),
            };
            let generate = serde_json::from_slice::<Value>(&body).ok()
                .and_then(|v| v["add_generation_prompt"].as_bool()).unwrap_or(true);
            let j = match l.jinja_template.as_deref() {
                Some(j) => j.clone(),
                None => match JinjaTemplate::new(src) {
                    Ok(j) => j,
                    Err(err) => return send(&mut w, "400 Bad Request", json!({"error": {"message": format!("compile GGUF chat template: {err:#}"), "type": "invalid_request_error"}})),
                },
            };
            match req.jinja_context(e.think_default, e.preserve_thinking, generate)
                .and_then(|ctx| j.render(&ctx).context("render GGUF chat template")) {
                Ok(prompt) => send(&mut w, "200 OK", json!({"prompt": prompt})),
                Err(err) => send(&mut w, "400 Bad Request", json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}})),
            }
        }
        // llama.cpp's tokenizer endpoints.
        ("POST", p @ ("/tokenize" | "/detokenize")) => {
            let Some(l) = l else { return send(&mut w, "503 Service Unavailable", json!({"error": {"message": "no model loaded", "type": "server_error"}})) };
            match if p == "/tokenize" { serve::tokenize(l.tok, &body) } else { serve::detokenize(l.tok, &body) } {
                Ok(v) => send(&mut w, "200 OK", v),
                Err(err) => send(&mut w, "400 Bad Request", json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}})),
            }
        }
        // The prompt's tokens as the model would see them, template and tools included.
        ("POST", "/v1/messages/count_tokens") => {
            let Some(l) = l else { return send(&mut w, "503 Service Unavailable", json!({"error": {"message": "no model loaded", "type": "server_error"}})) };
            // An image the server cannot use (no projector, a URL that is not an image) gets a 400 like a malformed body.
            let muse = matches!(l.r, Runner::Own(_)) && rusting_strata::gguf::Gguf::arch(&l.target.path).as_deref() == Some(rusting_strata::muse_glimmer::ARCH);
            if !muse && anthropic_refused(&mut w, &l.r) { return Ok(()); }
            let n = serve::messages_body(&body).and_then(|b| serve::chat_request(&b)).and_then(|mut req| {
                req.default_effort(e.reasoning_effort.as_deref());
                if muse {
                    let effort = rusting_strata::muse_glimmer::effort_for(Some(req.think.unwrap_or(e.think_default)), req.reasoning_effort.as_deref());
                    let prompt = rusting_strata::muse_glimmer::render(&req.messages, &req.tools, effort);
                    let images: Vec<String> = req.messages.iter().flat_map(|m| m.images.iter().cloned()).collect();
                    if images.is_empty() { return rusting_strata::muse_glimmer::count_prompt_tokens(l.tok, &prompt, &[]); }
                    let mmproj = e.mmproj_for(&l.target.path);
                    let mmproj = mmproj.as_deref().context("image input needs --mmproj")?;
                    let grids = media_grids(mmproj, &images, false)?.grids;
                    return rusting_strata::muse_glimmer::count_prompt_tokens(l.tok, &prompt, &grids);
                }
                let (tpl, think) = l.tpl.with_effort(req.reasoning_effort.as_deref(), req.think);
                let preserve = req.preserve_thinking.unwrap_or(e.preserve_thinking);
                let think = e.prepare_thinking(&mut req.messages, think);
                let (prompt, _, _, _) = render_chat(tpl, l.jinja, l.jinja_template.as_deref(), &req, think, preserve)?;
                let images: Vec<String> = req.messages.iter().flat_map(|m| m.images.iter().cloned()).collect();
                Ok(if images.is_empty() { l.tok.encode(&prompt)?.len() } else {
                    let mmproj = e.mmproj_for(&l.target.path);
                    let mmproj = mmproj.as_deref().context("image input needs --mmproj")?;
                    let media = media_grids(mmproj, &images, false)?;
                    let input = ImageInput { grids: media.grids, embeddings: vec![], hashes: media.hashes };
                    build_media_prompt(l.tok, &input, &media.stamps, &prompt)?.ids.len()
                })
            });
            match n {
                Ok(n) => send(&mut w, "200 OK", json!({"input_tokens": n})),
                Err(err) => {
                    let sent = send(&mut w, "400 Bad Request", json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}}));
                    // Encoding an image can run on the GPU: a lost device still ends the server, as in the serve loop.
                    serve::exit_if_gpu_dead(&err);
                    sent
                }
            }
        }
        // The Anthropic Messages API (Claude Code) is translated to a chat request, and the reply back.
        ("POST", p @ ("/v1/chat/completions" | "/v1/messages")) => {
            let anth = p == "/v1/messages";
            let Some(l) = l else { return send(&mut w, "503 Service Unavailable", json!({"error": {"message": "no model loaded", "type": "server_error"}})) };
            if anth && anthropic_refused(&mut w, &l.r) { return Ok(()); }
            let mut _live = term::Live::start();
            let (r, tok, tpl, jinja, name) = (&mut l.r, &l.tok, l.tpl, l.jinja, l.name.as_str());
            match r { Runner::Gpu(g) => g.owner = who.id, Runner::Slot(c) => (c.owner, c.conn) = (who.id, w.try_clone().ok()), _ => {} }
            let mut req = match if anth { serve::messages_body(&body) } else { Ok(body.clone()) }.and_then(|b| serve::chat_request(&b)) {
                Ok(q) => q,
                Err(err) => return send(&mut w, "400 Bad Request", json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}})),
            };
            req.default_effort(e.reasoning_effort.as_deref());
            // Qwen4 reads the effort level itself; "off" turns its thinking off.
            let (tpl, think) = tpl.with_effort(req.reasoning_effort.as_deref(), req.think);
            req.think = think;
            if e.force_sampling { req.drop_sampling(); }
            else if let Some(r) = l.target.route(&s.routed) { req.drop_sampling_of(&r.forced); }
            // The conversation id travels with this request's slot jobs; without one, slot reuse stays token-only
            // within the same owner.
            match r {
                Runner::Gpu(g) => g.conversation = req.conversation_id.clone(),
                Runner::Slot(c) => c.conversation = req.conversation_id.clone(),
                _ => {}
            }
            #[cfg(feature = "cvec")]
            match r {
                Runner::Gpu(g) if g.cvec_info().is_some() => {
                    let want = req.cvec.unwrap_or_else(|| s.cvec_on.load(Relaxed));
                    if let Err(err) = g.set_cvec_enabled(want) {
                        return send(&mut w, "500 Internal Server Error", json!({"error": {"message": format!("{err:#}"), "type": "server_error"}}));
                    }
                }
                Runner::Cpu(m, _) if m.cvec_info().is_some() => {
                    let want = req.cvec.unwrap_or_else(|| s.cvec_on.load(Relaxed));
                    m.set_cvec_enabled(want);
                }
                Runner::Slot(c) => {
                    c.cvec = req.cvec.unwrap_or_else(|| s.cvec_on.load(Relaxed));
                }
                _ => {}
            }
            let key_name = if who.name.is_empty() { "open" } else { who.name.as_str() };
            // The `done:` line of a chat request, and its line in the usage log.
            let log = |last: &serve::Last, experts: &str, drafts: &str| {
                // Cached prompt tokens were not prefilled again, so they do not count toward the prefill speed.
                term::server_sample(last.prompt_tokens.saturating_sub(last.cached_tokens), last.cached_tokens, last.prefill_ms / 1e3, last.completion_tokens, last.decode_ms / 1e3);
                say!("request {i}: {}", format_done_line(key_name, last, experts, drafts));
                if let Some(f) = &s.usage {
                    let mut v = json!(last);
                    v["key"] = who.name.clone().into();
                    // A failed write must not fail the reply; it is reported.
                    if let Err(err) = writeln!(f.lock().unwrap(), "{v}") { say!("usage log: {err}"); }
                }
                if let Err(err) = serve::Usage::add(&usage_file(), key_name, last) { say!("stats: {err:#}"); }
            };
            // A model outside the main engine answers the request itself (it fails before it writes).
            if let Runner::Own(chat) = r {
                req.head_sent = head_sent;
                if s.max_tokens < usize::MAX { req.max_tokens = Some(req.max_tokens.unwrap_or(s.max_tokens).min(s.max_tokens)); }
                say!("request {i}: {method} {p} key={key_name} model={name} messages={} stream={} tools={}", req.messages.len(), req.stream, req.tools.len());
                s.stats.lock().unwrap().busy += 1;
                let t = Instant::now();
                let res = chat(&mut w, &req);
                let total_ms = t.elapsed().as_secs_f64() * 1e3;
                let mut st = s.stats.lock().unwrap();
                st.busy -= 1;
                if res.as_ref().is_err_and(vram_short) { st.last_error = Some("out of memory"); }
                gpu_stats(r, &mut st);
                return match res {
                    Ok(d) => {
                        if let Some((kind, proposed, accepted)) = d.drafts {
                            st.add_drafts(kind, proposed as u64, accepted as u64);
                        }
                        let drafts = serve::format_drafts_suffix(d.drafts);
                        let last = serve::Last { at: created, model: name.into(), system_tokens: 0, cached_tokens: d.cached, prompt_tokens: d.prompt,
                            completion_tokens: d.completion, prefill_ms: d.prefill_s * 1e3, decode_ms: (total_ms - d.prefill_s * 1e3).max(0.0), finish: d.finish.into() };
                        log(&last, "", &drafts);
                        st.record(last);
                        Ok(())
                    }
                    Err(err) => {
                        say!("request: {err:#}");
                        let b = serve::error_reply(&w, head_sent || req.head_out.get(), &err);
                        Ok(w.write_all(b.as_bytes())?)
                    }
                };
            }
            if head_sent { return send(&mut w, "", json!({"error": {"message": "the model changed while this request waited; send it again", "type": "server_error"}})); }
            // Room is checked on the full prompt before any state changes.
            let preserve = req.preserve_thinking.unwrap_or(e.preserve_thinking);
            // The prompt, its system/tools block and the history prefix. `render_chat` uses upstream's
            // `prompt_open` (the whole Jinja chat cut at the last message) and the fork's prefix derivation,
            // so both `--chat-template` and `--chat-template-file` reuse cached rows.
            // An assistant message at the end is continued, not answered: the prompt stops inside it.
            let think = e.prepare_thinking(&mut req.messages, req.think);
            // The canonical Qwen4 variant line this request renders with (no tag for other templates); carried to
            // the parallel scheduler so a same-scope effort switch can retain the outgoing variant's saved prefix.
            let effort_tag = tpl.effort_tag(think);
            // A template can refuse a conversation (`raise_exception`) at request time: answer 400, never drop it.
            let rendered = render_chat_or_bad_request(tpl, jinja, l.jinja_template.as_deref(), &req, think, preserve,
                |status, body| send(&mut w, status, body));
            let Some((prompt, system, render_history, open)) = rendered else { return Ok(()) };
            let n_hist = req.messages.len() - open as usize;
            let images: Vec<String> = req.messages.iter().flat_map(|m| m.images.iter().cloned()).collect();
            // An image the server cannot use (no projector, a URL that is not an image) gets a 400, not a dropped connection.
            let mut hist_ids = Vec::new();
            let (image_input, vision_prompt, ids) = match (|| -> anyhow::Result<_> {
                if images.is_empty() {
                    // The history (for the tokens `chat` reuses) beside the prompt: each is ~30 ms at 64K tokens.
                    let (ids, h) = rayon::join(|| tok.encode(&prompt), || tok.encode(&render_history));
                    hist_ids = h?;
                    return Ok((None, None, ids?));
                }
                let mmproj = e.mmproj_for(&l.target.path);
                let mmproj = mmproj.as_deref().context("image input needs --mmproj")?;
                let media = media_grids(mmproj, &images, true)?;
                let grid_only = ImageInput { grids: media.grids.clone(), embeddings: vec![], hashes: media.hashes.clone() };
                let p = build_media_prompt(tok, &grid_only, &media.stamps, &prompt)?;
                // The history's rows are kept for the next turn, as `chat` keeps its tokens (#143).
                let history = render_history.clone();
                let n_img: usize = req.messages[..n_hist].iter().map(|m| m.images.len()).sum();
                let (first, first_stamps) = media.prefix(n_img);
                let keep = build_media_prompt(tok, &first, first_stamps, &history).ok()
                    .filter(|h| p.ids.starts_with(&h.ids)).map_or(0, |h| h.ids.len());
                // Skip encoding images whose token spans are already in the KV prefix cache.
                let cached_prefix = r.cached_image_prefix(&p.cache_keys(&media.hashes), keep);
                let needed: Vec<bool> = p.images.iter().map(|s| s.start + s.n_tokens() > cached_prefix).collect();
                let embeddings = encode_images_for(mmproj, &images, &media, &needed, |need, f| r.with_vram_room(need, f))?;
                let ids = p.ids.clone();
                Ok((Some(ImageInput { grids: media.grids, embeddings, hashes: media.hashes }), Some((p, keep)), ids))
            })() {
                Ok(x) => x,
                Err(err) => {
                    let sent = send(&mut w, "400 Bad Request", json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}}));
                    // Encoding an image can run on the GPU: a lost device still ends the server, as in the serve loop.
                    serve::exit_if_gpu_dead(&err);
                    return sent;
                }
            };
            // One line per chat request, and one when it finishes (see `log` above). The index matches the `request {i}:`
            // error lines, so a connection that fails can be paired with its request.
            say!("request {i}: {method} {p} key={key_name} model={name} prompt={} tok stream={} tools={}",
                ids.len(), req.stream, req.tools.len());
            // The request's own expert hit rate, from the cache counters before and after it.
            let hits = |r: &Runner| r.expert_summary().map(|s| (s.hits, s.misses));
            let h0 = hits(r);
            // The request's own draft acceptance, from the counters before and after it.
            let drafts_of = |r: &Runner| match r { Runner::Gpu(g) => Some((gpu_draft_kind(g), g.drafts)), _ => None };
            let d0 = drafts_of(r);
            let mut smp = e.sampler();
            smp.temp = req.temperature.unwrap_or(smp.temp);
            smp.think_temp = req.think_temperature.or(smp.think_temp);
            smp.answer_temp = req.answer_temperature.or(smp.answer_temp);
            smp.top_k = req.top_k.unwrap_or(smp.top_k);
            smp.top_p = req.top_p.unwrap_or(smp.top_p);
            smp.min_p = req.min_p.unwrap_or(smp.min_p);
            smp.presence = req.presence_penalty.unwrap_or(smp.presence);
            smp.frequency = req.frequency_penalty.unwrap_or(smp.frequency);
            smp.repeat = req.repeat_penalty.unwrap_or(smp.repeat);
            smp.last_n = req.penalty_last_n.unwrap_or(smp.last_n);
            smp.dry_mult = req.dry_multiplier.unwrap_or(smp.dry_mult);
            smp.dry_base = req.dry_base.unwrap_or(smp.dry_base);
            smp.dry_allowed = req.dry_allowed_length.unwrap_or(smp.dry_allowed);
            if smp.dry_mult > 0.0 { smp.dry_breakers = dry_breakers(tok, name); }
            smp.tool_tags = tok.token_id("<tool_call>").zip(tok.token_id("</tool_call>")).map(|(a, b)| (a as usize, b as usize));
            say!("sampling: temp={} think_temp={:?} answer_temp={:?} top_k={} top_p={} min_p={} presence={} frequency={} repeat={}/{} dry={}/{}/{}", smp.temp, smp.think_temp, smp.answer_temp, smp.top_k, smp.top_p, smp.min_p,
                smp.presence, smp.frequency, smp.repeat, smp.last_n, smp.dry_mult, smp.dry_base, smp.dry_allowed);
            if req.seed.is_some() { smp.rng = seed(req.seed); }
            smp.limit = match rusting_strata::grammar::Constraint::new(&req, tok) {
                Ok(c) => c,
                Err(err) => return send(&mut w, "400 Bad Request", json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}})),
            };
            let n = room(e, ids.len(), req.max_tokens.unwrap_or(usize::MAX).min(s.max_tokens));
            if n == 0 { return send(&mut w, "400 Bad Request", json!({"error": {"message": serve::too_long(ids.len(), e.ctx), "type": "invalid_request_error"}})); }
            // The message history the prompt extends (`Runner::chat` computes the same `keep`). The archive is a
            // single-slot path here: `--parallel` chats go through `Sched`, not `Runner::Gpu`.
            let chat_history = if vision_prompt.is_none() { render_history.clone() } else { String::new() };
            let chat_keep = if s.archive.is_some() && vision_prompt.is_none() {
                let h = tok.encode(&chat_history)?;
                if ids.starts_with(&h) { h.len() } else { 0 }
            } else { 0 };
            let sys_ids = tok.encode(&system)?;
            let n_system = sys_ids.len();
            // Single-slot path: whole-prompt unified admission before archive_before_single and before
            // `Runner::chat`/`chat_image`, so an infeasible prompt fails before cache/prefill mutation.
            let prompt_len = vision_prompt.as_ref().map_or(ids.len(), |(p, _)| p.ids.len());
            let mut admitted_slot = None;
            if let Runner::Gpu(g) = &mut *r && g.kv_unified() {
                let slot = g.current_slot();
                let admitted = (|| -> anyhow::Result<()> {
                    g.kv_admit_request(slot, prompt_len)?;
                    if vision_prompt.is_some() {
                        if let Err(e) = g.preserve_image_source(slot) {
                            detail!("image source: slot {slot} preservation failed: {e:#}");
                        }
                    }
                    g.kv_apply_request(slot, false)
                })();
                match admitted {
                    Ok(()) => admitted_slot = Some(slot),
                    Err(err) => {
                        g.kv_clear_request(slot);
                        say!("request {i}: {err:#}");
                        return send(&mut w, "500 Internal Server Error",
                            json!({"error": {"message": format!("{err:#}"), "type": "server_error"}}));
                    }
                }
            }
            if let Some(archive) = &s.archive && vision_prompt.is_none()
                && let Runner::Gpu(g) = &mut *r && g.slots() == 1 {
                archive_before_single(archive, g, who.id, &ids, chat_keep, req.conversation_id.as_deref());
            }
            let id = format!("chatcmpl-{i}");
            let chunk = |delta: serde_json::Value, finish: Option<&str>| json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": name,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]});
            // With tools, a stream holds back the text from a `<tool_call>` tag on until the reply is parsed.
            let tools = req.tool_calls && !req.tools.is_empty();
            let mut cached = 0;
            let mut k = 0;  // tokens decoded
            let mut hold = Hold::new(tools, req.stop);
            if tpl == Template::MiniCpm5 { hold = hold.tagged(tpl.call_tag()); }
            let mut streamed = Vec::new();  // the tool-call arguments a stream has sent
            // A prompt that ends in an open think block makes the reply start with reasoning, up to `</think>`.
            let think_open = prompt.trim_end().ends_with("<think>");
            let call_start = |text: &str| {
                if tpl == Template::MiniCpm5 && (think_open || text.trim_start().starts_with("<think>")) {
                    text.find("</think>").map(|end| end + "</think>".len())
                } else {
                    Some(0)
                }
            };
            if think_open && let (Some(c), Some(close)) = (smp.limit.as_mut(), tok.token_id("</think>")) { c.after_think(close); }
            let mut think = Think::new(think_open);
            let mut blocks = AnthStream::new(think_open);  // a Messages API stream's content blocks
            let (mut t0, mut t1) = (Instant::now(), Instant::now());
            // Under `--parallel` a request is busy (and its prefill timed) from when the model takes it, not while it
            // waits for a slot.
            let mut busy = false;
            let start = |busy: &mut bool| {
                let mut st = s.stats.lock().unwrap();
                if st.busy == 0 { st.live_tokens = 0; }
                st.busy += 1;
                *busy = true;
            };
            if !matches!(r, Runner::Slot(_)) { start(&mut busy); }
            // Whether the prompt reached the model: a client that left while it waited in the queue is not logged.
            let mut prefilled = false;
            let res = (|| -> anyhow::Result<(Vec<u32>, bool)> {
                let logits;
                if serve::gone(&w) { anyhow::bail!("client closed the connection"); }
                // The head goes out before the prompt runs, and comments follow it while the prompt runs (`serve::alive`).
                if req.stream { write!(w, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n{cors}\r\n", cors = serve::cors(&w))?; }
                let live_prompt_len = match &vision_prompt { Some((p, _)) => p.ids.len(), None => ids.len() };
                {
                    let mut st = s.stats.lock().unwrap();
                    st.start_prefill(live_prompt_len);
                    if matches!(r, Runner::Gpu(_)) { st.slot_list[0].begin(who.id, live_prompt_len); }
                }
                // Not for the Messages API (no such chunk there), nor `--parallel` (the counters are server-wide).
                let progress = req.stream && req.return_progress && !anth && !matches!(r, Runner::Slot(_));
                let run = || anyhow::Ok(match &vision_prompt {
                    Some((p, keep)) => {
                        // The history's rows are kept for the next turn, as `chat` keeps its tokens (#143).
                        // With --jinja the prompt comes from upstream's `Jinja` and this prefix from the fork's
                        // `JinjaTemplate`; reuse only happens when `ids.starts_with(h)` still holds, so a differing
                        // render simply degrades the cache hit instead of feeding wrong rows.
                        let input = image_input.as_ref().unwrap();
                        // The system prompt's length, when the prompt starts with it, for `prefill_image_body` to stash.
                        let n_sys = if !system.is_empty() && p.ids.starts_with(&sys_ids) { sys_ids.len() } else { 0 };
                        let (logits, reused) = r.chat_image(p, &input.embeddings, &input.hashes, n_sys, *keep, &mut _live)?;
                        (p.ids.clone(), logits, reused)
                    }
                    None => r.chat(ids.clone(), &hist_ids,
                                   if system.is_empty() { &[] } else { &sys_ids }, &mut _live, effort_tag)?,
                });
                let (chat_ids, chat_logits, chat_cached) = if progress {
                    let first = chunk(json!({"role": "assistant", "content": null}), None);
                    serve::alive_progress(&w, live_prompt_len, first, run)
                } else {
                    serve::alive(&w, req.stream, run)
                }?;
                (_, logits, cached) = (chat_ids, chat_logits, chat_cached);
                _live.prefill_cached(cached);
                if let Runner::Slot(c) = &*r && let Some(t) = c.started { t0 = t; start(&mut busy); }
                prefilled = true;
                t1 = Instant::now();
                {
                    let mut st = s.stats.lock().unwrap();
                    st.finish_prefill(live_prompt_len.saturating_sub(cached), (t1 - t0).as_secs_f64());
                    if matches!(r, Runner::Gpu(_)) { st.slot_list[0].advance(live_prompt_len); }
                }
                if serve::gone(&w) { anyhow::bail!("client closed the connection"); }
                if req.stream {
                    if anth {
                        sse(&mut w, json!({"type": "message_start", "message": {"id": format!("msg_{i}"), "type": "message", "role": "assistant", "model": name,
                            "content": [], "stop_reason": null, "stop_sequence": null,
                            "usage": {"input_tokens": ids.len() - cached, "cache_read_input_tokens": cached, "output_tokens": 0}}}))?;
                    } else {
                        write!(w, "data: {}\n\n", chunk(json!({"role": "assistant", "content": ""}), None))?;
                    }
                }
                let mut last_stream_activity = Instant::now();
                let think_cap = Some((think_open, req.thinking_budget.unwrap_or(e.thinking_budget), tpl.think_close_newlines()));
                decode(r, tok, e.mtp() > 0, &mut smp, logits, n, think_cap, &mut |t| {
                    s.stats.lock().unwrap().live_tokens += 1;
                    // A client that left stops the reply (a stream notices on the next write; held text writes nothing).
                    k += 1;
                    if k % 16 == 0 && serve::gone(&w) { anyhow::bail!("client closed the connection"); }
                    let t = hold.push(t);
                    if req.stream {
                        if !t.is_empty() {
                            if !anth { send_split(&mut w, &chunk, think.feed(&t))?; } else { blocks.feed(&mut w, &t)?; }
                            last_stream_activity = Instant::now();
                        } else if last_stream_activity.elapsed() >= Duration::from_secs(15) {
                            w.write_all(b": keep-alive\n\n")?;
                            last_stream_activity = Instant::now();
                        }
                        if tools && !anth && let Some(at) = call_start(&hold.text)
                            && at <= hold.text.len() - hold.rest().len() {
                            for d in call_deltas(&tpl.partial_calls(&hold.text[at..], &req.tools), &mut streamed) {
                                write!(w, "data: {}\n\n", chunk(json!({"tool_calls": [d]}), None))?;
                                last_stream_activity = Instant::now();
                            }
                        }
                    }
                    Ok(hold.stopped)
                })
            })();
            // Clear any whole-prompt reservation left by an early request/stream error before decode (the
            // prefill entry points clear it themselves on completion/error).
            if let (Some(slot), Runner::Gpu(g)) = (admitted_slot, &mut *r) { g.kv_clear_request(slot); }
            let draft_counts = match r { Runner::Gpu(g) => { checkpoint_profiles(g); Some(g.drafts) }, _ => None };
            term::server_quality(hits(r), draft_counts);
            {
                let mut st = s.stats.lock().unwrap();
                if busy { st.busy -= 1; }
                st.finish_request();
                if res.as_ref().is_err_and(vram_short) { st.last_error = Some("out of memory"); }
                gpu_stats(r, &mut st);
            }
            let experts = match (h0, hits(r)) {
                (Some((h0, m0)), Some((h1, m1))) if h1 + m1 > h0 + m0 => format!(", expert hit rate {:.1}%", 100.0 * (h1 - h0) as f64 / (h1 + m1 - h0 - m0) as f64),
                _ => String::new(),
            };
            let draft_counts = match (d0, drafts_of(r)) {
                (Some((_, before)), Some((kind, after))) => serve::draft_delta(kind, before, after),
                _ => None,
            };
            let drafts = serve::format_drafts_suffix(draft_counts);
            let decoded = t1.elapsed();
            let ms = |d: Duration| d.as_secs_f64() * 1e3;
            let mut last = serve::Last { at: created, model: name.into(), system_tokens: n_system, cached_tokens: cached,
                prompt_tokens: ids.len(), completion_tokens: k, prefill_ms: ms(t1 - t0), decode_ms: ms(decoded), finish: String::new() };
            // The next request starts from the saved history state or from scratch. A stream that already started is just cut off.
            let (out, stop) = match res {
                Ok(x) => x,
                Err(err) => {
                    // Logged with the tokens decoded so far, which a client that left may have received.
                    let gone = serve::gone(&w) || err.to_string() == "client closed the connection" || err.downcast_ref::<std::io::Error>().is_some_and(|e|
                        matches!(e.kind(), std::io::ErrorKind::ConnectionAborted | std::io::ErrorKind::ConnectionReset | std::io::ErrorKind::BrokenPipe | std::io::ErrorKind::NotConnected));
                    last.finish = if gone { "client_gone" } else { "error" }.into();
                    // A request that failed before its prefill ended measured no prefill speed (t1 is still t0).
                    if !prefilled { last.prefill_ms = 0.0; }
                    log(&last, &experts, &drafts);
                    if gone { serve::exit_if_gpu_dead(&err); return Ok(()); }
                    if !req.stream {
                        say!("request {i}: {err:#}");
                        let sent = send(&mut w, "500 Internal Server Error", json!({"error": {"message": format!("{err:#}"), "type": "server_error"}}));
                        serve::exit_if_gpu_dead(&err);
                        return sent;
                    }
                    // A stream that already started ends with an error event, so the client shows the message
                    // instead of a stream that just stops (as llama-server does).
                    if req.stream {
                        let msg = format!("{err:#}");
                        let _ = if anth { sse(&mut w, json!({"type": "error", "error": {"type": "api_error", "message": msg}})) }
                            else { write!(w, "data: {}\n\n", json!({"error": {"message": msg, "type": "server_error"}})).map_err(Into::into) };
                    }
                    return Err(err);
                }
            };
            // A malformed call goes out as plain text. A reply that broke off inside a later call (max_tokens, a stop
            // string) or that went on past its calls keeps the calls that finished, which a stream already sent, and
            // drops the rest. One cut by max_tokens still says "length". The pure seam also computes `called` and
            // the finish reason (`whole || stop`), so the response writer cannot disagree with its tests.
            let (finish, calls) = tool_outcome(&hold.text, &tpl, &req.tools, tools, stop);
            let called = finish == "tool_calls";
            // Text held back behind a call tag that was not itself sent as a tool delta. MiniCPM5 can put a
            // reasoning prefix in front of its calls: `rest_of` strips the part already streamed from the parsed
            // content. Other templates send no plain text once a call was parsed.
            let unsent_text = match &calls {
                Some((content, _)) if tpl == Template::MiniCpm5 => hold.rest_of(content),
                Some(_) => "",
                None => hold.rest(),
            };
            last.completion_tokens = out.len();
            last.finish = finish.into();
            let timings = llama_timings(&last, draft_counts.map(|(_, proposed, accepted)| (proposed, accepted)));
            log(&last, &experts, &drafts);
            s.stats.lock().unwrap().record(last);
            if anth {
                let sequence = if called { None } else { hold.stop_sequence() };
                let reason = if called { "tool_use" } else if sequence.is_some() { "stop_sequence" }
                    else if stop { "end_turn" } else { "max_tokens" };
                let usage = json!({"input_tokens": ids.len() - cached, "cache_read_input_tokens": cached, "cache_creation_input_tokens": 0, "output_tokens": out.len()});
                let uses: Vec<_> = calls.iter().flat_map(|c| &c.1).enumerate().map(|(k, (f, a))| json!({"type": "tool_use", "id": format!("toolu_{i}_{k}"),
                    "name": f, "input": serde_json::from_str::<serde_json::Value>(a).unwrap_or(json!({}))})).collect();
                if !req.stream {
                    let (reasoning, text) = split_think(think_open, calls.as_ref().map_or(&hold.text, |c| &c.0));
                    let content = anthropic_content(&reasoning, &text, uses);
                    return send(&mut w, "200 OK", json!({"id": format!("msg_{i}"), "type": "message", "role": "assistant", "model": name, "content": content,
                        "stop_reason": reason, "stop_sequence": sequence, "usage": usage, "timings": timings}));
                }
                blocks.finish(&mut w, unsent_text)?;
                for (k, u) in uses.iter().enumerate() {
                    let (index, input) = (blocks.next + k, u["input"].to_string());
                    let mut start = u.clone();
                    start["input"] = json!({});
                    sse(&mut w, json!({"type": "content_block_start", "index": index, "content_block": start}))?;
                    sse(&mut w, json!({"type": "content_block_delta", "index": index, "delta": {"type": "input_json_delta", "partial_json": input}}))?;
                    sse(&mut w, json!({"type": "content_block_stop", "index": index}))?;
                }
                sse(&mut w, json!({"type": "message_delta", "delta": {"stop_reason": reason, "stop_sequence": sequence}, "usage": {"output_tokens": out.len()}, "timings": timings}))?;
                return sse(&mut w, json!({"type": "message_stop"}));
            }
            // `finish` already comes from `tool_outcome` above (the same three-way reason upstream derives here).
            if req.stream && tpl == Template::MiniCpm5 && calls.is_some() {
                send_split(&mut w, &chunk, think.feed(unsent_text))?;
                send_split(&mut w, &chunk, think.finish())?;
            }
            let usage = json!({"prompt_tokens": ids.len(), "completion_tokens": out.len(), "total_tokens": ids.len() + out.len(),
                "prompt_tokens_details": {"cached_tokens": cached}});
            if req.stream {
                // If no call could be parsed, the held text still belongs in the reply.
                finish_openai_text(&mut w, &chunk, &mut think, calls.is_none().then(|| hold.rest()))?;
                if let Some(c) = &calls {
                    for d in call_deltas(&c.1, &mut streamed) {
                        write!(w, "data: {}\n\n", chunk(json!({"tool_calls": [d]}), None))?;
                    }
                }
                let mut last = chunk(json!({}), Some(finish));
                last["usage"] = usage;
                last["timings"] = timings;
                Ok(write!(w, "data: {last}\n\ndata: [DONE]\n\n")?)
            } else {
                let message = match &calls { Some(c) => openai_calls(c, think_open), None => {
                    let (r, a) = split_think(think_open, &hold.text);
                    if r.is_empty() { json!({"role": "assistant", "content": a}) } else { json!({"role": "assistant", "content": a, "reasoning_content": r}) }
                } };
                send(&mut w, "200 OK", json!({"id": id, "object": "chat.completion", "created": created, "model": name,
                    "choices": [{"index": 0, "message": message, "finish_reason": finish}], "usage": usage, "timings": timings}))
            }
        }
        _ => send(&mut w, "404 Not Found", json!({"error": {"message": format!("no route {method} {path}"), "type": "not_found"}})),
    }
}

#[test]
fn qwen4_tool_stream_flushes_pending_text() {
    let tpl = Template::Qwen4 { effort: None };
    let call = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
    let chunk = |delta, _: Option<&str>| delta;
    for (prefix, open, field) in [("<thin", false, "content"), ("</thin", true, "reasoning_content")] {
        let mut hold = Hold::new(true, vec![]).tagged(tpl.call_tag());
        let mut think = Think::new(open);
        let mut out = Vec::new();

        for piece in [prefix, &call[..4], &call[4..]] {
            let text = hold.push(piece);
            if !text.is_empty() {
                send_split(&mut out, &chunk, think.feed(text)).unwrap();
            }
        }
        let (content, calls) = tpl.parse_calls(&hold.text, &[]).unwrap();
        assert_eq!(content, prefix);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "get_weather");
        let arguments: serde_json::Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(arguments, json!({"city": "Paris"}));
        assert_eq!(hold.rest(), call);
        assert!(out.is_empty());

        finish_openai_text(&mut out, &chunk, &mut think, None).unwrap();
        let data = String::from_utf8(out).unwrap();
        let delta: serde_json::Value = serde_json::from_str(data.strip_prefix("data: ").unwrap()).unwrap();
        assert_eq!(delta[field], prefix);
    }
}

#[cfg(test)]
mod messages_api_tests {
    use super::*;

    /// The events a Messages API stream wrote, one line each.
    fn events(out: &[u8]) -> Vec<String> {
        String::from_utf8_lossy(out).split("\n\n").filter_map(|e| e.lines().find_map(|l| l.strip_prefix("data: "))).map(|d| {
            let e: serde_json::Value = serde_json::from_str(d).unwrap();
            let (i, d) = (&e["index"], &e["delta"]);
            match e["type"].as_str().unwrap() {
                "content_block_start" => format!("start {i} {}", e["content_block"]["type"].as_str().unwrap()),
                "content_block_stop" => format!("stop {i}"),
                _ => match d["type"].as_str().unwrap() {
                    "thinking_delta" => format!("{i} thinking {:?}", d["thinking"].as_str().unwrap()),
                    "text_delta" => format!("{i} text {:?}", d["text"].as_str().unwrap()),
                    t => format!("{i} {t} {:?}", d["signature"].as_str().unwrap_or("")),
                },
            }
        }).collect()
    }

    #[test]
    fn streamed_reasoning_is_a_thinking_block_before_the_text() {
        let (mut out, mut b) = (Vec::new(), AnthStream::new(true));
        for p in ["Let me", " think.\n</th", "ink>\n\nThe answer", " is 4."] { b.feed(&mut out, p).unwrap(); }
        b.finish(&mut out, "").unwrap();
        assert_eq!(events(&out), ["start 0 thinking", r#"0 thinking "Let me""#, r#"0 thinking " think.\n""#, r#"0 signature_delta """#,
            "stop 0", "start 1 text", r#"1 text "The answer""#, r#"1 text " is 4.""#, "stop 1"]);
        assert_eq!(b.next, 2);  // a tool call would be block 2
        // The thinking block starts with the same fields as a whole reply's: an empty signature included.
        let start: serde_json::Value = serde_json::from_str(String::from_utf8_lossy(&out).lines()
            .find_map(|l| l.strip_prefix("data: ")).unwrap()).unwrap();
        assert_eq!(start["content_block"], json!({"type": "thinking", "thinking": "", "signature": ""}));
    }

    #[test]
    fn streamed_reply_without_think_block_is_one_text_block() {
        let (mut out, mut b) = (Vec::new(), AnthStream::new(false));
        b.feed(&mut out, "Hi").unwrap();
        b.finish(&mut out, " there").unwrap();
        assert_eq!(events(&out), ["start 0 text", r#"0 text "Hi""#, r#"0 text " there""#, "stop 0"]);
        assert_eq!(b.next, 1);
    }

    #[test]
    fn reasoning_cut_off_by_max_tokens_still_stops_its_block() {
        let (mut out, mut b) = (Vec::new(), AnthStream::new(true));
        b.feed(&mut out, "still thinking").unwrap();
        b.finish(&mut out, "").unwrap();
        assert_eq!(events(&out), ["start 0 thinking", r#"0 thinking "still thinking""#, r#"0 signature_delta """#, "stop 0"]);
    }

    #[test]
    fn whole_reply_puts_reasoning_in_a_thinking_block() {
        let (r, a) = split_think(true, "Reasoning.\n</think>\n\n391");
        assert_eq!((r.as_str(), a.as_str()), ("Reasoning.", "391"));
        assert_eq!(split_think(false, "no think block"), (String::new(), "no think block".to_string()));
        let types = |c: Vec<serde_json::Value>| c.iter().map(|b| b["type"].as_str().unwrap().to_string()).collect::<Vec<_>>();
        assert_eq!(types(anthropic_content(&r, &a, vec![json!({"type": "tool_use"})])), ["thinking", "text", "tool_use"]);
        assert_eq!(types(anthropic_content("", "391", vec![])), ["text"]);
        assert_eq!(anthropic_content(&r, &a, vec![])[0], json!({"type": "thinking", "thinking": "Reasoning.", "signature": ""}));
    }
}

#[cfg(test)]
mod interface_tests {
    #[test]
    fn answers_become_the_arguments_of_the_command() {
        let models = vec![("a.gguf".to_string(), "/m/a.gguf".into(), 1), ("b.gguf".to_string(), "/m/b.gguf".into(), 2)];
        // Model 9 does not exist, row 3 asks for a path and /no/such is not one, and mode 7 does not exist: each is
        // asked again. Then model 2, API server, GPU, 8192, default address.
        // GPUs "x" are asked again; the default takes the one GPU.
        let args = super::interface_args(&mut &b"9\n3\n/no/such\n2\n7\n3\n\nx\n\nmany\n8192\n\n"[..], models.clone(), 1).unwrap();
        assert_eq!(args, ["serve", "--model", "/m/b.gguf", "--gpu", "--ctx", "8192", "--addr", "127.0.0.1:8080"]);
        // Two GPUs: both by default, or the one asked for.
        let args = super::interface_args(&mut &b"1\n4\n\n\n\n"[..], models.clone(), 2).unwrap();
        assert_eq!(args, ["bench", "--model", "/m/a.gguf", "--gpu", "--device", "0,1"]);
        let args = super::interface_args(&mut &b"1\n4\n\n1\n\n"[..], models.clone(), 2).unwrap();
        assert_eq!(args, ["bench", "--model", "/m/a.gguf", "--gpu", "--device", "1"]);
        // Every default, on the CPU: chat with the first model.
        let args = super::interface_args(&mut &b"\n\nn\n\n"[..], models.clone(), 2).unwrap();
        assert_eq!(args, ["chat", "--model", "/m/a.gguf"]);
        assert!(super::interface_args(&mut &b"1\n"[..], models, 1).is_err(), "the input ended before the last answer");
    }
}

#[cfg(test)]
mod name_tests {
    #[test]
    fn a_split_model_is_named_without_its_shard() {
        let n = |f| super::stem(std::path::Path::new(f));
        assert_eq!(n("/m/Big-Q4_K_M-00001-of-00002.gguf"), "Big-Q4_K_M");
        assert_eq!(n("/m/small.Q4.gguf"), "small.Q4");
    }
}

#[cfg(test)]
mod preset_tests {
    #[test]
    fn router_file_has_sections() {
        let (top, v) = super::parse_router("# x\nctx = 4096\n\n[\"fast one\"] # note\nmodel = \"a.gguf\"\n[big]\nmodel = 'b.gguf'\ndevice = [0, 1]\n").unwrap();
        let top: Vec<_> = top.into_iter().map(|(_, k, v)| (k, v.join(","))).collect();
        let v: Vec<_> = v.into_iter().map(|(_, name, l)| (name, l.into_iter().map(|(_, k, v)| (k, v.join(","))).collect::<Vec<_>>())).collect();
        let s = |x: &str| x.to_string();
        assert_eq!(top, [(s("ctx"), s("4096"))]);
        assert_eq!(v, [(s("fast one"), vec![(s("model"), s("a.gguf"))]),
            (s("big"), vec![(s("model"), s("b.gguf")), (s("device"), s("0,1"))])]);
        for bad in ["[a]\nctx\n", "[a]\n[a]\n", "[]\n", "[a\n", "[a] x\n"] { assert!(super::parse_router(bad).is_err(), "{bad}"); }
        // `=` in a header's name or comment does not make it a key line.
        let (_, v) = super::parse_router("[fast] # use temp=0.8\nmodel = \"a.gguf\"\n[\"a=b\"]\nmodel = \"b.gguf\"\n").unwrap();
        assert_eq!(v.iter().map(|x| (x.1.as_str(), x.2.len())).collect::<Vec<_>>(), [("fast", 1), ("a=b", 1)]);
    }
    #[test]
    fn router_sections_override_shared_flags_and_the_command_line_overrides_both() {
        let p = std::env::temp_dir().join(format!("strata-router-{}.toml", std::process::id()));
        std::fs::write(&p, "ctx = 4096\nkv = \"q8\"\naddr = \"127.0.0.1:9000\"\ngpu = true\nvram-margin = 1024\n\n[small]\nmodel = \"s.gguf\"\nctx = 16384\nkv = \"q4\"\ntemp = 0.3\nthink-temp = 0.9\nanswer-temp = 0.6\nple = \"t.gguf\"\n\n[big]\nmodel = \"b.gguf\"\ndevice = [0, 1]\n").unwrap();
        let f = p.to_str().unwrap();
        let args = |extra: &[&str]| ["rustingstrata", "serve", "--router", f].iter().chain(extra).map(std::ffi::OsString::from).collect::<Vec<_>>();
        let (out, r) = super::expand_router(args(&["--kv", "f16"])).unwrap();
        let out: Vec<_> = out.iter().map(|a| a.to_str().unwrap()).collect();
        assert_eq!(out, ["rustingstrata", "serve", "--ctx=4096", "--addr=127.0.0.1:9000", "--gpu", "--vram-margin=1024", "--router", f, "--kv", "f16"]);
        let rf = r.unwrap();
        assert_eq!(rf.path, p);
        let e = &rf.entries;
        let got: Vec<_> = e.iter().map(|e| (e.alias.as_str(), e.model.as_str(), e.engine.ctx, e.engine.kv.as_str(), e.engine.device.clone(), e.ctx_given)).collect();
        assert_eq!(got, [("small", "s.gguf", 16384, "f16", vec![0], true), ("big", "b.gguf", 4096, "f16", vec![0, 1], true)]);
        assert_eq!((e[0].engine.temp, e[1].engine.temp), (Some(0.3), None), "a section's sampling flag reaches its model only");
        assert_eq!((e[0].engine.ple.as_deref(), e[1].engine.ple.as_deref()), (Some(std::path::Path::new("t.gguf")), None), "a section's ple reaches its model only");
        assert_eq!((e[0].engine.think_temp, e[0].engine.answer_temp, e[1].engine.think_temp), (Some(0.9), Some(0.6), None), "a section's think-temp and answer-temp reach its model only");
        assert_eq!((e[0].forced.as_slice(), e[1].forced.as_slice()), (&["temp".to_string(), "think_temp".to_string(), "answer_temp".to_string()][..], &[][..]), "only the sampling flags the file sets are forced over a request's");
        let mut req = super::serve::chat_request(br#"{"messages":[{"role":"user","content":"hi"}],"temperature":1.0,"top_p":0.5,"think_temperature":1.0,"answer_temperature":1.0}"#).unwrap();
        req.drop_sampling_of(&e[0].forced);
        assert_eq!((req.temperature, req.top_p, req.think_temperature, req.answer_temperature), (None, Some(0.5), None, None), "a forced flag drops the request's value and no other");
        assert!(e.iter().all(|e| e.engine.gpu && e.engine.vram_margin == ["1024"]), "the server's flags above the sections reach every model");
        std::fs::write(&p, "default_model = \"small\"\nctx = 4096\n[small]\nmodel = \"s.gguf\"\n").unwrap();
        let (out, _) = super::expand_router(args(&[])).unwrap();
        let out: Vec<_> = out.iter().map(|a| a.to_str().unwrap()).collect();
        assert_eq!(out, ["rustingstrata", "serve", "--default-model=small", "--ctx=4096", "--router", f], "`default-model` is a flag of serve, forwarded as one");
        let (out, _) = super::expand_router(args(&["--default-model", "other"])).unwrap();
        let out: Vec<_> = out.iter().map(|a| a.to_str().unwrap()).collect();
        assert_eq!(out, ["rustingstrata", "serve", "--ctx=4096", "--router", f, "--default-model", "other"], "the command line's `--default-model` wins");
        assert!(<super::Cli as clap::Parser>::try_parse_from(["rustingstrata", "serve", "--default-model", "small"]).is_err(), "`--default-model` needs `--router`");
        for (text, msg) in [
            ("[a]\nmodel = \"a.gguf\"\naddr = \"x:1\"\n", "`addr` is a flag of the server"),
            ("[a]\nctx = 1\n", "needs `model"),
            ("model = \"a.gguf\"\n[a]\nmodel = \"a.gguf\"\n", "cannot go above the first [name]"),
            ("ple = \"t.gguf\"\n[a]\nmodel = \"a.gguf\"\n", "`ple` cannot go above the first [name]"),
            ("draft-model = \"d.gguf\"\n[a]\nmodel = \"a.gguf\"\n", "`draft-model` cannot go above the first [name]"),
            ("mtp-model = \"d.gguf\"\n[a]\nmodel = \"a.gguf\"\n", "`mtp-model` cannot go above the first [name]"),
            ("mmproj = \"none\"\n[a]\nmodel = \"a.gguf\"\n", "`mmproj` cannot go above the first [name]"),
            ("lora = \"l.gguf:1\"\n[a]\nmodel = \"a.gguf\"\n", "`lora` cannot go above the first [name]"),
            ("ctx = 1\n", "no [name] section"),
            ("preset = \"p.toml\"\n[a]\nmodel = \"a.gguf\"\n", "`preset` cannot go in a --router file"),
            ("[a]\nmodel = \"a.gguf\"\npreset = \"p.toml\"\n", "`preset` cannot go in a --router file"),
            ("[a]\nmodel = \"a.gguf\"\ndefault-model = \"a\"\n", "`default-model` is a flag of the server: put it above the first [name]"),
            ("default-model = \"a\"\ndefault-model = \"a\"\n[a]\nmodel = \"a.gguf\"\n", "--default-model"),
            ("default-model = [\"a\", \"b\"]\n[a]\nmodel = \"a.gguf\"\n", "--default-model"),
            ("[a]\nmodel = \"a.gguf\"\nctxx = 1\n", "`ctxx` is not a flag of serve"),
        ] {
            std::fs::write(&p, text).unwrap();
            let err = super::expand_router(args(&[])).err().expect(text);
            assert!(format!("{err:#}").contains(msg), "{text}: {err:#}");
        }
        for line in ["gpu = true", "backend = \"vulkan\"", "pin = true", "vram-margin = 512", "addr = \"x:1\""] {
            std::fs::write(&p, format!("[a]\nmodel = \"a.gguf\"\n{line}\n")).unwrap();
            let err = super::expand_router(args(&[])).err().expect(line);
            assert!(format!("{err:#}").contains("is a flag of the server: put it above the first [name]"), "{line}: {err:#}");
        }
        assert!(super::expand_router(args(&["--preset", "x.toml"])).is_err());
        assert!(<super::Cli as clap::Parser>::try_parse_from(["rustingstrata", "serve", "--router", f, "--model", "m.gguf"]).is_err());
        let _ = std::fs::remove_file(&p);
    }
    #[test]
    fn router_models_resolve_and_are_listed_by_alias() {
        let d = std::env::temp_dir().join(format!("strata-router-models-{}", std::process::id()));
        std::fs::create_dir_all(d.join("owner")).unwrap();
        for f in ["a.gguf", "b.gguf", "owner/x-Q4_K_M.gguf"] { std::fs::write(d.join(f), b"GGUF").unwrap(); }
        assert_eq!(super::resolve_model("a.gguf", &d, std::path::Path::new("/nonexistent")).unwrap(), d.join("a.gguf"));
        assert_eq!(super::resolve_model("owner/repo/x-Q4_K_M.gguf", std::path::Path::new(""), &d).unwrap(), d.join("owner/x-Q4_K_M.gguf"));
        let err = super::resolve_model("missing.gguf", &d, &d).unwrap_err();
        assert!(format!("{err:#}").contains("not a Hugging Face model"), "{err:#}");
        let Some(super::Cmd::Serve { engine, .. }) = <super::Cli as clap::Parser>::try_parse_from(["rustingstrata", "serve"]).unwrap().cmd else { panic!() };
        let routed = [super::Routed { alias: "fast".into(), path: d.join("a.gguf"), engine, ctx_given: false, device_given: false, forced: vec![] }];
        assert_eq!(super::default_target("fast", &routed, &d, &d).unwrap().path, d.join("a.gguf"));
        assert_eq!(super::default_target("b.gguf", &routed, &d, &d).unwrap().path, d.join("b.gguf"));
        let err = super::default_target("missing.gguf", &routed, &d, &d).unwrap_err();
        assert!(format!("{err:#}").contains("not a Hugging Face model"), "{err:#}");
        let ids: Vec<_> = super::offered(&d, None, &[], &routed).into_iter().filter(|m| m.1.path.starts_with(&d)).map(|m| m.0).collect();
        assert_eq!(ids, ["fast", "b.gguf", "owner/x-Q4_K_M.gguf"]);
        // A relative or dot-segment router path to the same file must still deduplicate against `--models-dir`.
        let sub = d.join("cfg");
        std::fs::create_dir_all(&sub).unwrap();
        let Some(super::Cmd::Serve { engine, .. }) = <super::Cli as clap::Parser>::try_parse_from(["rustingstrata", "serve"]).unwrap().cmd else { panic!() };
        let routed_dot = [super::Routed { alias: "fast".into(), path: sub.join("../a.gguf"), engine, ctx_given: false, device_given: false, forced: vec![] }];
        let ids_dot: Vec<_> = super::offered(&d, None, &[], &routed_dot).into_iter().filter(|m| m.1.path.starts_with(&d)).map(|m| m.0).collect();
        assert_eq!(ids_dot, ["fast", "b.gguf", "owner/x-Q4_K_M.gguf"]);
        assert!(super::same_file(&d.join("a.gguf"), &sub.join("../a.gguf")));
        let _ = std::fs::remove_dir_all(&d);
    }
    #[test]
    fn router_switches_presets_on_the_same_file() {
        let p = std::env::temp_dir().join(format!("strata-router-presets-{}.toml", std::process::id()));
        std::fs::write(&p, "[precise]\nmodel = 'a.gguf'\ntemp = 0\n[creative]\nmodel = 'a.gguf'\ntemp = 0.9\ntop-p = 0.8\n").unwrap();
        let (_, router) = super::expand_router(["rustingstrata", "serve", "--router", p.to_str().unwrap()].map(std::ffi::OsString::from).to_vec()).unwrap();
        std::fs::remove_file(&p).unwrap();
        let routed: Vec<_> = router.unwrap().entries.into_iter().map(|r| super::Routed {
            alias: r.alias, path: r.model.into(), engine: r.engine, ctx_given: r.ctx_given, device_given: r.device_given, forced: r.forced,
        }).collect();
        let dir = p.parent().unwrap();
        let first = super::ModelTarget::by_path("a.gguf".into(), &routed);
        let second = super::default_target("creative", &routed, dir, dir).unwrap();
        assert_eq!(first.path, second.path);
        assert!(!first.same(&second));
        let switch = |want, loaded: &super::ModelTarget| {
            let name = loaded.route(&routed).unwrap().alias.clone();
            super::Serving::other_model(want, Some((loaded, name)), &routed, || panic!("section lookup scanned the folders"))
        };
        let creative = switch("creative", &first).unwrap();
        assert!(creative.same(&second));
        let r = creative.route(&routed).unwrap();
        assert_eq!(r.engine.temp, Some(0.9));
        assert_eq!(r.forced, ["temp", "top_p"]);
        assert!(switch("creative", &creative).is_none(), "a parked chat must not switch again after the load");
        let precise = switch("precise", &creative).unwrap();
        assert!(precise.same(&first));
        let r = precise.route(&routed).unwrap();
        assert_eq!(r.engine.temp, Some(0.0));
        assert_eq!(r.forced, ["temp"]);
    }
    #[test]
    fn router_section_name_beats_even_the_loaded_filename() {
        let Some(super::Cmd::Serve { engine, .. }) = <super::Cli as clap::Parser>::try_parse_from(["rustingstrata", "serve"]).unwrap().cmd else { panic!() };
        let route = |alias: &str, file: &str| super::Routed {
            alias: alias.into(), path: file.into(), engine: engine.clone(), ctx_given: false, device_given: false, forced: vec![],
        };
        for (alias, file) in [("fast", "fast.gguf"), ("big-00001-of-00002", "big-00001-of-00002.gguf")] {
            let mut routed = [route("legacy", file), route(alias, "new.gguf")];
            for _ in 0..2 {
                let pick = |want, loaded: Option<&str>| {
                    let current = loaded.map(|name| super::ModelTarget::by_alias(name, &routed).unwrap());
                    super::Serving::other_model(want, current.as_ref().zip(loaded.map(String::from)), &routed,
                        || routed.iter().enumerate().map(|(i, r)| (r.alias.clone(), super::ModelTarget::routed(i, r), 0)).collect())
                        .map(|t| t.path)
                };
                assert_eq!(pick(alias, None), Some("new.gguf".into()));
                assert_eq!(pick(alias, Some("legacy")), Some("new.gguf".into()));
                assert_eq!(pick("legacy", Some(alias)), Some(file.into()));
                assert_eq!(pick(alias, Some(alias)), None);
                assert_eq!(pick("legacy", Some("legacy")), None);
                assert_eq!(pick("new", None), Some("new.gguf".into()));
                assert_eq!(pick("unknown", None), None);
                routed.reverse();
            }
        }
    }
    #[test]
    fn router_section_name_finds_the_loaded_file_by_another_path() {
        let d = std::env::temp_dir().join(format!("strata-router-other-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("cfg")).unwrap();
        std::fs::write(d.join("a.gguf"), b"GGUF").unwrap();
        let Some(super::Cmd::Serve { engine, .. }) = <super::Cli as clap::Parser>::try_parse_from(["rustingstrata", "serve"]).unwrap().cmd else { panic!() };
        let routed = [super::Routed { alias: "fast".into(), path: d.join("cfg/../a.gguf"), engine, ctx_given: false, device_given: false, forced: vec![] }];
        let other = super::ModelTarget::by_path(d.join("a.gguf"), &routed);
        assert!(super::Serving::other_model("fast", Some((&other, "fast".into())), &routed, Vec::new).is_none());
        let _ = std::fs::remove_dir_all(&d);
    }
    #[test]
    fn router_device_zero_marks_device_given_and_updates_ds_devices() {
        let p = std::env::temp_dir().join(format!("strata-router-dev0-{}.toml", std::process::id()));
        std::fs::write(&p, "device = [0, 1]\n[small]\nmodel = \"a.gguf\"\ndevice = 0\n[big]\nmodel = \"b.gguf\"\n").unwrap();
        let (_, r) = super::expand_router(["rustingstrata", "serve", "--router", p.to_str().unwrap()].map(std::ffi::OsString::from).to_vec()).unwrap();
        let e = &r.unwrap().entries;
        assert_eq!((&e[0].engine.device[..], e[0].device_given), (&[0][..], true));
        assert_eq!((&e[1].engine.device[..], e[1].device_given), (&[0, 1][..], true));
        // Without top-level `device`, only the section setting `device = 0` marks `device_given`.
        std::fs::write(&p, "[small]\nmodel = \"a.gguf\"\ndevice = 0\n[plain]\nmodel = \"b.gguf\"\n").unwrap();
        let (_, r) = super::expand_router(["rustingstrata", "serve", "--router", p.to_str().unwrap()].map(std::ffi::OsString::from).to_vec()).unwrap();
        let e = &r.unwrap().entries;
        assert_eq!((&e[0].engine.device[..], e[0].device_given), (&[0][..], true));
        assert_eq!((&e[1].engine.device[..], e[1].device_given), (&[0][..], false));
        // `ds_env_with(true)` must overwrite an inherited multi-GPU `STRATA_DS_DEVICES` with "0".
        let prev = std::env::var_os("STRATA_DS_DEVICES");
        unsafe { std::env::set_var("STRATA_DS_DEVICES", "0,1") };
        e[0].engine.ds_env_with(e[0].device_given).unwrap();
        let got = std::env::var("STRATA_DS_DEVICES").ok();
        match prev {
            Some(v) => unsafe { std::env::set_var("STRATA_DS_DEVICES", v) },
            None => unsafe { std::env::remove_var("STRATA_DS_DEVICES") },
        }
        assert_eq!(got.as_deref(), Some("0"));
        let _ = std::fs::remove_file(&p);
    }
    #[test]
    fn kv_overrides_lower_layer_k_and_v_in_router_and_preset() {
        let p = std::env::temp_dir().join(format!("strata-kv-override-{}.toml", std::process::id()));
        std::fs::write(&p, "k = \"q8\"\nv = \"q4\"\n[sym]\nmodel = \"a.gguf\"\nkv = \"f16\"\n[mix]\nmodel = \"b.gguf\"\nkv = \"f16\"\nv = \"q2\"\n[inherit]\nmodel = \"c.gguf\"\n").unwrap();
        let f = p.to_str().unwrap();
        let eff = |e: &super::Engine| super::effective_kv(&e.kv, e.k.as_deref(), e.v.as_deref()).unwrap();
        let (_, r) = super::expand_router(["rustingstrata", "serve", "--router", f].map(std::ffi::OsString::from).to_vec()).unwrap();
        let e = &r.unwrap().entries;
        assert_eq!(eff(&e[0].engine), ("f16".into(), "f16".into()), "section kv must override top-level k/v");
        assert_eq!(eff(&e[1].engine), ("f16".into(), "q2".into()), "section kv+v must override top-level k/v");
        assert_eq!(eff(&e[2].engine), ("q8".into(), "q4".into()), "section without kv keeps top-level k/v");
        // CLI `--kv` wins over both top-level and section `k`/`v`.
        let (out, r) = super::expand_router(["rustingstrata", "serve", "--router", f, "--kv", "f16"].map(std::ffi::OsString::from).to_vec()).unwrap();
        let m = super::cli_command().try_get_matches_from(&out).unwrap();
        let Some(super::Cmd::Serve { engine, .. }) = <super::Cli as clap::FromArgMatches>::from_arg_matches(&m).unwrap().cmd else { panic!() };
        assert_eq!(eff(&engine), ("f16".into(), "f16".into()), "CLI --kv must override router top-level k/v");
        assert_eq!(eff(&r.unwrap().entries[2].engine), ("f16".into(), "f16".into()), "CLI --kv must override router section k/v");
        // Top-level `kv` still combines with a section overriding only one half (`k`).
        std::fs::write(&p, "kv = \"q8\"\n[half]\nmodel = \"a.gguf\"\nk = \"f16\"\n").unwrap();
        let (_, r) = super::expand_router(["rustingstrata", "serve", "--router", f].map(std::ffi::OsString::from).to_vec()).unwrap();
        assert_eq!(eff(&r.unwrap().entries[0].engine), ("f16".into(), "q8".into()));
        // Same for `--preset`: CLI `--kv` replaces preset `k`/`v`.
        std::fs::write(&p, "k = \"q8\"\nv = \"q4\"\n").unwrap();
        let out = super::expand_preset(["rustingstrata", "serve", "--preset", f, "--kv", "f16"].map(std::ffi::OsString::from).to_vec()).unwrap();
        let m = super::cli_command().try_get_matches_from(&out).unwrap();
        let Some(super::Cmd::Serve { engine, .. }) = <super::Cli as clap::FromArgMatches>::from_arg_matches(&m).unwrap().cmd else { panic!() };
        assert_eq!(eff(&engine), ("f16".into(), "f16".into()), "CLI --kv must override preset k/v");
        let _ = std::fs::remove_file(&p);
    }
    #[test]
    fn parses_values() {
        let v = super::parse_preset("# x\nctx = 4096\nkv = \"q8\" # note\nmodel = 'C:\\m.gguf'\ndevice = [0, 1]\nx_y = true\n").unwrap();
        let v: Vec<_> = v.into_iter().map(|(_, k, v)| (k, v)).collect();
        assert_eq!(v, [("ctx", vec!["4096"]), ("kv", vec!["q8"]), ("model", vec!["C:\\m.gguf"]), ("device", vec!["0", "1"]), ("x_y", vec!["true"])]
            .map(|(k, v)| (k.to_string(), v.into_iter().map(String::from).collect::<Vec<_>>())));
        assert_eq!(super::preset_values(r#""a\"b""#).unwrap(), ["a\"b"]);
        for bad in ["ctx", "= 1", "ctx = ", "ctx = 1 2", "ctx = \"x", "d = [1, 2", "a b = 1"] { assert!(super::parse_preset(bad).is_err(), "{bad}"); }
    }
    #[test]
    fn command_line_wins_and_other_commands_keys_are_skipped() {
        let p = std::env::temp_dir().join(format!("strata-preset-{}.toml", std::process::id()));
        std::fs::write(&p, "ctx = 4096\nkv = \"q8\"\nfixed_experts = true\nllama_numerics = false\napi_key = \"x\"\n").unwrap();
        let args = ["rustingstrata", "chat", "--model", "m.gguf", "--preset", p.to_str().unwrap(), "--ctx", "8192"].map(std::ffi::OsString::from).to_vec();
        let out = super::expand_preset(args).unwrap();
        let out: Vec<_> = out.iter().map(|a| a.to_str().unwrap()).collect();
        assert_eq!(out, ["rustingstrata", "chat", "--kv=q8", "--fixed-experts", "--model", "m.gguf", "--preset", p.to_str().unwrap(), "--ctx", "8192"]);
        let m = super::cli_command().try_get_matches_from(&out).unwrap();
        let Some(super::Cmd::Chat { engine, .. }) = <super::Cli as clap::FromArgMatches>::from_arg_matches(&m).unwrap().cmd else { panic!() };
        assert_eq!((engine.ctx, engine.kv.as_str(), engine.fixed_experts), (8192, "q8", true));
        std::fs::write(&p, "ctxx = 1\n").unwrap();
        let err = super::expand_preset(["rustingstrata", "chat", "--preset", p.to_str().unwrap()].map(std::ffi::OsString::from).to_vec()).unwrap_err();
        assert!(format!("{err:#}").contains("`ctxx` is not a flag"), "{err:#}");
        // A preset does not name a router, for `serve` or for the commands that would skip the key.
        std::fs::write(&p, "router = \"r.toml\"\n").unwrap();
        for cmd in ["serve", "chat"] {
            let err = super::expand_preset(["rustingstrata", cmd, "--preset", p.to_str().unwrap()].map(std::ffi::OsString::from).to_vec()).unwrap_err();
            assert!(format!("{err:#}").contains("`router` cannot go in a preset"), "{cmd}: {err:#}");
        }
        let _ = std::fs::remove_file(&p);
    }
    #[test]
    fn calibration_replaces_keys_in_place() {
        let t = "# mine\nmodel = \"m.gguf\"\nchunk = 512 # old\n#mtp = 9\n";
        assert_eq!(super::set_preset_keys(t, &[("chunk", "2048".into()), ("mtp", "2".into())]),
            "# mine\nmodel = \"m.gguf\"\nchunk = 2048\n#mtp = 9\nmtp = 2\n");
    }
}

#[cfg(test)]
mod flag_tests {
    use super::{calibrated_split, pick_mtp_head, read_calibration, resolve_flags, vram_margins};
    use std::path::{Path, PathBuf};
    use clap::Parser;

    #[test]
    fn reasoning_effort_flag_takes_levels_and_inkling_numbers() {
        for ok in ["none", "off", "low", "high", "xhigh", "max", "0", "0.5", "0.99"] { assert_eq!(super::parse_effort(ok).as_deref(), Ok(ok)); }
        for bad in ["hgih", "", "1", "-0.1", "medium-ish"] { assert!(super::parse_effort(bad).is_err(), "{bad}"); }
        assert!(super::Cli::try_parse_from(["rustingstrata", "serve", "--reasoning-effort", "hgih"]).is_err());
        assert!(super::Cli::try_parse_from(["rustingstrata", "serve", "--reasoning-effort", "xhigh"]).is_ok());
    }

    /// Speculative decode on the `--parallel` path needs more than one slot and an MTP head (`--mtp`) or an ngram
    /// `--spec-type`; `none` (the default) with no MTP and a single slot keep the old paths (single-slot ngram lives in
    /// `Runner::Gpu::ngram`).
    #[test]
    fn parallel_spec_needs_several_slots_and_a_drafter() {
        assert!(!super::wants_parallel_spec(1, "ngram-map-k4v", 0));
        assert!(super::wants_parallel_spec(2, "ngram-map-k4v", 0));
        assert!(super::wants_parallel_spec(3, "ngram-map-k4v", 0));
        assert!(super::wants_parallel_spec(3, "ngram-simple", 0));
        assert!(!super::wants_parallel_spec(3, "none", 0));
        // MTP with several slots takes the same request-side path.
        assert!(super::wants_parallel_spec(3, "none", 2));
        assert!(super::wants_parallel_spec(2, "", 1));
        // A plain one-slot server with a drafter is not the `Client` path at all.
        assert!(!super::wants_parallel_spec(1, "none", 0));
        assert!(!super::wants_parallel_spec(1, "none", 2));
    }

    /// The missing-drafter error stays recognizable across the job channel so `decode` can fall back safely.
    #[test]
    fn no_spec_drafter_error_downcasts() {
        let e: anyhow::Error = anyhow::Error::new(super::NoSpecDrafter(2));
        assert!(e.downcast_ref::<super::NoSpecDrafter>().is_some());
        assert!(format!("{e}").contains("slot 2 has no speculative drafter"));
        let other = anyhow::anyhow!("decode failed");
        assert!(other.downcast_ref::<super::NoSpecDrafter>().is_none());
    }

    #[test]
    fn calibrated_split_needs_the_same_devices_in_the_same_order() {
        let v = serde_json::json!({"split": {"devices": [0, 1], "gpus": ["A", "B"], "layers": [12, 28]}});
        let names = |n: &[&str]| n.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(calibrated_split(&v, &[0, 1], &names(&["A", "B"])), Some(vec![12.0, 28.0]));
        assert_eq!(calibrated_split(&v, &[1, 0], &names(&["A", "B"])), None);
        assert_eq!(calibrated_split(&v, &[0, 1], &names(&["A", "C"])), None);
        assert_eq!(calibrated_split(&v, &[0], &names(&["A"])), None);
        assert_eq!(calibrated_split(&serde_json::json!({"chunk": 4096}), &[0, 1], &names(&["A", "B"])), None);
    }

    #[test]
    fn calibration_backend_mismatch_and_legacy() {
        let path = std::env::temp_dir().join(format!("strata-backend-{}.json", std::process::id()));
        std::fs::write(&path, r#"{"backend":"cuda","chunk":123}"#).unwrap();
        assert!(read_calibration(&path, &path, "vulkan", false).is_null());
        assert_eq!(read_calibration(&path, &path, "cuda", false)["chunk"], 123);
        std::fs::write(&path, r#"{"chunk":321}"#).unwrap();
        assert_eq!(read_calibration(&path, &path, "cuda", false)["chunk"], 321);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn calibration_from_another_gpu_is_refused() {
        let v = serde_json::json!({"chunk": 4096, "gpu": "NVIDIA GeForce RTX 5080"});
        assert!(super::calibration_fits(&v, "NVIDIA GeForce RTX 5080"));
        assert!(!super::calibration_fits(&v, "NVIDIA GeForce RTX 3060"));
        assert!(super::calibration_fits(&serde_json::json!({"chunk": 4096}), "NVIDIA GeForce RTX 3060"));  // older file
        assert!(super::calibration_fits(&v, ""));  // the driver gave no name
    }

    #[test]
    fn calibration_file_per_backend_and_device_set() {
        let name = |b, d: &[usize]| super::calibration_path(std::path::Path::new("/m/Q-8B.gguf"), b, d).file_name().unwrap().to_string_lossy().into_owned();
        assert_eq!(name("cuda", &[0]), "strata-Q-8B.json");
        assert_eq!(name("cuda", &[1]), "strata-Q-8B.json");
        assert_eq!(name("vulkan", &[0]), "strata-Q-8B-vulkan.json");
        assert_eq!(name("vulkan", &[0, 1]), "strata-Q-8B-vulkan-dev0-1.json");
        assert_eq!(name("cuda", &[1, 0]), "strata-Q-8B-dev1-0.json");
    }
    #[cfg(target_os = "linux")]
    use super::cpu_topology_groups;

    #[test]
    fn serve_takes_an_mcp_file() {
        use clap::Parser;
        let Some(super::Cmd::Serve { mcp, .. }) = super::Cli::try_parse_from(["rustingstrata", "serve", "--mcp", "/tmp/m.json"]).unwrap().cmd else { panic!() };
        assert_eq!(mcp, Some(std::path::PathBuf::from("/tmp/m.json")));
    }

    /// The floor and the reserves follow the flag: unset, the engine reads the 512 MB default and nothing else changes;
    /// `/api/load` and an explicit `0` both count as given.
    #[test]
    fn an_unset_vram_margin_stays_unset() {
        #[derive(clap::Parser)]
        struct T { #[command(flatten)] e: super::Engine }
        let e = <T as clap::Parser>::parse_from(["t"]).e;
        assert!(!e.margin_given());
        assert_eq!(e.margin_spec(), ["512"]);
        // A load that does not mention the margin leaves it unset; one that does, sets it.
        assert!(!e.with(&serde_json::json!({"ctx": 8192})).unwrap().margin_given());
        assert!(e.with(&serde_json::json!({"vram_margin": 0})).unwrap().margin_given());
        let given = <T as clap::Parser>::parse_from(["t", "--vram-margin", "0"]).e;
        assert!(given.margin_given());
        assert_eq!(given.margin_spec(), ["0"]);
    }

    #[test]
    fn jinja_is_off_by_default_and_parses() {
        use clap::Parser;
        let engine = |args: &[&str]| {
            let Some(super::Cmd::Serve { engine, .. }) = super::Cli::try_parse_from(args).unwrap().cmd else { panic!("serve expected") };
            engine
        };
        assert!(!engine(&["rustingstrata", "serve"]).jinja);
        assert!(engine(&["rustingstrata", "serve", "--jinja"]).jinja);
        let Some(super::Cmd::Chat { engine, .. }) = super::Cli::try_parse_from(["rustingstrata", "chat", "--model", "m.gguf", "--jinja"]).unwrap().cmd else { panic!("chat expected") };
        assert!(engine.jinja);
    }

    #[test]
    fn common_prefix_stops_at_a_character_boundary() {
        assert_eq!(super::common_prefix("abcé!", "abcé?"), "abcé");
        assert_eq!(super::common_prefix("abc", "xyz"), "");
    }

    #[test]
    fn load_options_apply_and_validate() {
        #[derive(clap::Parser)]
        struct T { #[command(flatten)] e: super::Engine }
        let e = <T as clap::Parser>::parse_from(["t"]).e;
        let n = e.with(&serde_json::json!({"ctx": 8192, "kv": "q8", "mtp": 2, "vram_margin": 256})).unwrap();
        assert_eq!((n.ctx, n.kv.as_str(), n.mtp, n.vram_margin, n.cache_ram), (8192, "q8", Some(2), vec!["256".to_string()], e.cache_ram));
        // The flag's per-device forms, as a string or a number (the default server has one device).
        for (v, want) in [(serde_json::json!("1024"), vec!["1024"]), (serde_json::json!("0: 768"), vec!["0: 768"]),
                          (serde_json::json!(0), vec!["0"])] {
            assert_eq!(e.with(&serde_json::json!({"vram_margin": v})).unwrap().vram_margin, want, "{v}");
        }
        assert_eq!(e.with(&serde_json::json!({"vram_margin": null})).unwrap().vram_margin, e.vram_margin);
        // A per-device margin is read against the `device` of the same body.
        let two = e.with(&serde_json::json!({"device": "0,1", "vram_margin": "0:512,1:256"})).unwrap();
        assert_eq!((&two.device[..], two.vram_margin), (&[0, 1][..], vec!["0:512".to_string(), "1:256".to_string()]));
        assert!(e.with(&serde_json::json!({"device": "0", "vram_margin": "512,256"})).is_err());
        assert_eq!(e.with(&serde_json::json!({"kv": "q4"})).unwrap().kv, "q4");
        assert_eq!(e.with(&serde_json::json!({"kv": "q2"})).unwrap().kv, "q2");
        assert_eq!(e.with(&serde_json::Value::Null).unwrap().ctx, e.ctx);
        let n = e.with(&serde_json::json!({"parallel": 3, "device": "1, 0"})).unwrap();
        assert_eq!((n.parallel, &n.device[..]), (3, &[1, 0][..]));
        let mut slots = n.clone();
        slots.mtp = Some(0);
        assert_eq!(slots.with(&serde_json::json!({"parallel": 1})).unwrap().mtp, None);
        assert_eq!(slots.with(&serde_json::json!({"parallel": 1, "mtp": 2})).unwrap().mtp, Some(2));
        assert_eq!(e.with(&serde_json::json!({"threads": 4})).unwrap().threads, Some(4));
        assert_eq!(e.with(&serde_json::json!({"threads": 4})).unwrap().with(&serde_json::json!({"threads": 0})).unwrap().threads, None);
        for bad in [serde_json::json!({"ctx": 8}), serde_json::json!({"ctx": "big"}), serde_json::json!({"kv": "q1"}), serde_json::json!({"mtp": -1}),
            serde_json::json!({"vram_margin": -1}), serde_json::json!({"vram_margin": 1 << 21}), serde_json::json!({"vram_margin": "big"}),
            serde_json::json!({"vram_margin": "x:512"}), serde_json::json!({"vram_margin": ""}), serde_json::json!({"vram_margin": true}),
            serde_json::json!({"parallel": 0}), serde_json::json!({"device": ""}), serde_json::json!({"device": "0,x"}), serde_json::json!({"device": 1}),
            serde_json::json!({"threads": 2000}), serde_json::json!({"threads": -2})] {
            assert!(e.with(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn device_change_validates_carried_vram_margin_and_split() {
        #[derive(clap::Parser)]
        struct T { #[command(flatten)] e: super::Engine }
        let e = <T as clap::Parser>::parse_from(["t"]).e;

        // Per-device positional margin (`512,256`) must be rejected when `/api/load` narrows `device` without updating `vram_margin`.
        let two = e.with(&serde_json::json!({"device": "0,1", "vram_margin": "512,256"})).unwrap();
        let err = two.with(&serde_json::json!({"device": "0"})).err().expect("mismatched carried margin must fail").to_string();
        assert!(err.contains("--vram-margin"), "expected --vram-margin mismatch error, got: {err}");

        // Indexed margin (`0:512,1:256`) must fail if a referenced GPU is dropped, and succeed if reordered (`1,0`).
        let indexed = e.with(&serde_json::json!({"device": "0,1", "vram_margin": "0:512,1:256"})).unwrap();
        assert!(indexed.with(&serde_json::json!({"device": "0"})).is_err());
        assert_eq!(indexed.with(&serde_json::json!({"device": "1,0"})).unwrap().device, vec![1, 0]);

        // A single uniform margin stays valid across any device count.
        let uniform = e.with(&serde_json::json!({"device": "0,1", "vram_margin": "512"})).unwrap();
        assert_eq!(uniform.with(&serde_json::json!({"device": "0"})).unwrap().device, vec![0]);

        // A carried `--split` with 2 shares must fail when `/api/load` widens `device` to 3 GPUs, and pass on 1 GPU.
        let split = <T as clap::Parser>::parse_from(["t", "--device", "0,1", "--split", "30,70"]).e;
        assert!(split.with(&serde_json::json!({"device": "0,1,2"})).is_err());
        assert_eq!(split.with(&serde_json::json!({"device": "0"})).unwrap().device, vec![0]);
    }

    #[test]
    fn projector_and_table_stay_with_their_model() {
        #[derive(clap::Parser)]
        struct T { #[command(flatten)] e: super::Engine }
        let mut e = <T as clap::Parser>::parse_from(["t"]).e;
        let dir = std::env::temp_dir().join(format!("strata-aux-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (gguf, other) = (dir.join("mmproj.gguf"), dir.join("notes.txt"));
        std::fs::write(&gguf, b"GGUF\x03\0\0\0").unwrap();
        std::fs::write(&other, b"hello").unwrap();
        let (a, b) = (dir.join("a.gguf"), dir.join("b.gguf"));
        let s = |p: &std::path::Path| p.display().to_string();
        let flag = dir.join("flag.gguf");
        e.ple = Some(flag.clone());
        assert_eq!(e.ple_for(&b), Some(flag.as_path()), "no page choice gives the flag");
        e.set_aux(&serde_json::json!({"mmproj": s(&gguf), "ple": s(&gguf)}), &a).unwrap();
        e.set_aux(&serde_json::json!({"mmproj": "none"}), &b).unwrap();
        assert_eq!((e.mmproj_for(&a), e.mmproj_for(&b)), (Some(gguf.clone()), None));
        assert_eq!(e.aux[&a].1.as_ref(), Some(&gguf));
        assert_eq!(e.ple_for(&a), Some(gguf.as_path()), "the page's choice wins");
        // Absent keeps, "" takes the default back, and an entry with nothing left goes.
        e.set_aux(&serde_json::json!({"ple": ""}), &a).unwrap();
        assert_eq!(e.ple_for(&a), Some(flag.as_path()), "back to the flag");
        assert_eq!(e.aux[&a], (Some(gguf.clone()), None));
        e.set_aux(&serde_json::json!({"mmproj": ""}), &a).unwrap();
        assert!(!e.aux.contains_key(&a));
        // Only a GGUF file by its full path; a bad value changes nothing.
        for bad in [serde_json::json!({"mmproj": s(&other)}), serde_json::json!({"mmproj": "mmproj.gguf"}), serde_json::json!({"ple": "none"}),
            serde_json::json!({"ple": s(&dir.join("missing.gguf"))}), serde_json::json!({"mmproj": s(&dir)}), serde_json::json!({"mmproj": 1})] {
            assert!(e.clone().set_aux(&bad, &b).is_err(), "{bad}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn ple_rows_takes_its_three_modes() {
        use super::PleRows;
        #[derive(clap::Parser)]
        struct T { #[command(flatten)] e: super::Engine }
        assert_eq!(<T as clap::Parser>::parse_from(["t"]).e.ple_rows(), None, "no flag: the environment decides");
        for (m, rows) in [("auto", PleRows::Auto), ("ram", PleRows::Ram), ("disk", PleRows::Disk)] {
            assert_eq!(<T as clap::Parser>::try_parse_from(["t", "--ple-rows", m]).unwrap().e.ple_rows(), Some(rows));
        }
        assert!(<T as clap::Parser>::try_parse_from(["t", "--ple-rows", "ssd"]).is_err());
    }

    #[test]
    fn load_options_set_and_clear_ple_rows() {
        #[derive(clap::Parser)]
        struct T { #[command(flatten)] e: super::Engine }
        let e = <T as clap::Parser>::parse_from(["t", "--ple-rows", "ram"]).e;
        assert_eq!(e.with(&serde_json::json!({})).unwrap().ple_rows.as_deref(), Some("ram"), "absent keeps the flag's");
        assert_eq!(e.with(&serde_json::json!({"ple_rows": "disk"})).unwrap().ple_rows.as_deref(), Some("disk"));
        assert_eq!(e.with(&serde_json::json!({"ple_rows": ""})).unwrap().ple_rows, None, "`serve` puts the server's own back");
        for bad in [serde_json::json!({"ple_rows": "ssd"}), serde_json::json!({"ple_rows": true})] { assert!(e.with(&bad).is_err(), "{bad}"); }
    }

    #[test]
    fn a_router_section_sets_ple_rows_for_its_model_only() {
        let p = std::env::temp_dir().join(format!("strata-router-ple-rows-{}.toml", std::process::id()));
        std::fs::write(&p, "ple-rows = \"ram\"\n\n[a]\nmodel = \"a.gguf\"\nple-rows = \"disk\"\n\n[b]\nmodel = \"b.gguf\"\n").unwrap();
        let args = ["rustingstrata", "serve", "--router", p.to_str().unwrap()].map(std::ffi::OsString::from).to_vec();
        let e = super::expand_router(args).unwrap().1.unwrap().entries;
        assert_eq!((e[0].engine.ple_rows.as_deref(), e[1].engine.ple_rows.as_deref()), (Some("disk"), Some("ram")),
            "a section's own, else the shared one");
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn load_margin_parses_the_flag_forms() {
        let spec = |v: serde_json::Value| super::load_margin(&v, &[0, 1]);
        let strs = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(spec(serde_json::json!(512)).unwrap(), Some(strs(&["512"])));
        assert_eq!(spec(serde_json::json!("512,256")).unwrap(), Some(strs(&["512", "256"])));
        assert_eq!(spec(serde_json::json!("0:512,1:256")).unwrap(), Some(strs(&["0:512", "1:256"])));
        assert_eq!(spec(serde_json::Value::Null).unwrap(), None);
        assert!(spec(serde_json::json!("512.5")).is_err());
        assert!(spec(serde_json::json!("512,big")).is_err());
        assert!(spec(serde_json::json!("512,256,128")).is_err(), "one value per device of the two");
        assert!(spec(serde_json::json!("0:512,0:256")).is_err());
        assert!(spec(serde_json::json!(",")).is_err());
        assert!(spec(serde_json::json!("512,,256")).is_err());
        assert!(spec(serde_json::json!("512,")).is_err());
        assert!(spec(serde_json::json!("")).is_err());
        assert_eq!(spec(serde_json::json!(" 512 , 256 ")).unwrap(), Some(strs(&["512", "256"])));
        assert!(spec(serde_json::json!([512, 256])).is_err());
        // Per-GPU indices are checked against the server's devices too.
        assert!(super::load_margin(&serde_json::json!("2:512"), &[0, 1]).is_err());
    }

    #[test]
    fn vram_margins_are_per_device() {
        let spec = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(vram_margins(&spec(&["512"]), &[0, 1]).unwrap(), [512, 512]);
        assert_eq!(vram_margins(&spec(&["512", "256"]), &[1, 0]).unwrap(), [512, 256]);
        assert_eq!(vram_margins(&spec(&["0:512", "1:256"]), &[1, 0]).unwrap(), [256, 512]);
        assert_eq!(vram_margins(&spec(&["0:512", "1:256"]), &[0, 1]).unwrap(), [512, 256]);
    }

    #[test]
    fn vram_margins_reject_bad_specs() {
        let spec = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        for bad in [&["512", "256"][..], &["0:512", "0:256"][..], &["0:512", "256"][..]] {
            let e = vram_margins(&spec(bad), &[0]).unwrap_err().to_string();
            assert!(e.starts_with("--vram-margin"), "{bad:?}: {e}");
        }
        assert!(vram_margins(&spec(&["2:512"]), &[0, 1]).unwrap_err().to_string().contains("not in --device"));
        assert!(vram_margins(&spec(&["x:512"]), &[0]).unwrap_err().to_string().contains("not a GPU index"));
    }

    /// SMT siblings share one `thread_siblings_list`: 4 logical CPUs, 2 physical cores.
    #[cfg(target_os = "linux")]
    #[test]
    fn physical_cores_count_distinct_sibling_groups() {
        let d = std::env::temp_dir().join(format!("strata_cpu_topology_{}", std::process::id()));
        for (cpu, siblings) in [(0, "0,2"), (2, "0,2"), (1, "1,3"), (3, "1,3")] {
            let p = d.join(format!("cpu{cpu}/topology"));
            std::fs::create_dir_all(&p).unwrap();
            std::fs::write(p.join("thread_siblings_list"), siblings).unwrap();
        }
        std::fs::create_dir_all(d.join("cpufreq")).unwrap();
        assert_eq!(cpu_topology_groups(&d), 2);
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// One `GetLogicalProcessorInformationEx` record per core, each as long as its size field says.
    #[test]
    fn info_records_follow_their_sizes() {
        let rec = |size: u32| { let mut r = vec![0u8; size as usize]; r[4..8].copy_from_slice(&size.to_ne_bytes()); r };
        let buf: Vec<u8> = [48, 48, 80, 48].into_iter().flat_map(rec).collect();
        assert_eq!(super::count_info_records(&buf), 4);
        assert_eq!(super::count_info_records(&buf[..100]), 2);  // the third header is cut off
        assert_eq!(super::count_info_records(&[]), 0);
        assert_eq!(super::count_info_records(&[0; 16]), 0);  // a zero size ends the walk
    }

    /// An MTP depth wins only when its decode beats every lower depth measured; a prefill swing cannot carry it.
    #[test]
    fn calibrate_keeps_mtp_depths_the_decode_backs() {
        use rusting_strata::calibrate::{Knobs, Measurement, SearchResult, Trial};
        let t = |mtp: f64, prefill: f64, decode: f64, score: f64| {
            let mut k = Knobs::default();
            k.set("chunk", 4096.0); k.set("mtp", mtp); k.set("short", 32.0);
            Trial { knobs: k, measurements: vec![Measurement { prefill_tok_s: prefill, decode_tok_s: decode, ..Default::default() }],
                    score, error: None, elapsed_ms: 0, workloads: 1 }
        };
        // The 1.5.1 run of the issue: baseline 181/12.2, mtp 2 at 236/9.7 scored above it on prefill alone.
        let base = t(0.0, 181.0, 12.2, 1.02);
        let trials = vec![base.clone(), t(1.0, 239.0, 8.5, 0.959), t(4.0, 236.0, 8.7, 0.963), t(2.0, 236.0, 9.7, 1.03)];
        let result = |best: &Trial| SearchResult { best: best.clone(), baseline: vec![], trials: trials.clone(), samples_used: 3,
                                                    stop_reason: "converged".into(), elapsed_ms: 0, seed: 1 };
        assert!(!super::mtp_supported(&trials[3], &trials));
        assert_eq!(super::backed_best(&result(&trials[3])).unwrap().knobs, base.knobs);
        // Depth 4 must also beat depth 1, not only the baseline.
        let mut more = trials.clone();
        more.push(t(1.0, 180.0, 20.0, 1.2));
        assert!(super::mtp_supported(&more[4], &more));
        assert!(!super::mtp_supported(&t(4.0, 180.0, 19.0, 1.3), &more));
        assert!(super::mtp_supported(&t(4.0, 180.0, 21.0, 1.3), &more));
        // A backed winner stays.
        assert!(super::backed_best(&result(&base)).is_none());
    }

    #[test]
    fn parallel_mtp_keep_their_drafts() {
        // `--parallel` with MTP now runs the serial speculative path in each slot.
        let (n, p, k) = resolve_flags(true, 4, 1, 1).unwrap();
        assert_eq!((p, k), (4, 1));
        assert!(n.is_empty());
        // No MTP head: MTP is still turned off, and the parallel slots are kept.
        let (n, p, k) = resolve_flags(true, 4, 2, 0).unwrap();
        assert_eq!((p, k), (4, 0));
        assert_eq!(n, ["--mtp 2: this model has no MTP head: decoding without drafts"]);
        // `--parallel 1` keeps the existing single-slot path.
        let (n, p, k) = resolve_flags(true, 1, 2, 1).unwrap();
        assert_eq!((p, k), (1, 2));
        assert!(n.is_empty());
    }

    #[test]
    fn mtp_without_a_head_runs_without_drafts() {
        let (n, _, k) = resolve_flags(true, 1, 3, 0).unwrap();
        assert_eq!(k, 0);
        assert_eq!(n, ["--mtp 3: this model has no MTP head: decoding without drafts"]);
        // A model with a head keeps its drafts.
        let (n, _, k) = resolve_flags(true, 1, 3, 1).unwrap();
        assert!(n.is_empty() && k == 3);
    }

    /// The head named for the model wins; else the only head is taken, and of several unnamed heads none.
    #[test]
    fn mtp_head_named_for_the_model_wins() {
        let m = Path::new("/m/Qwen-Q4_K_M.gguf");
        let p = |s: &[&str]| s.iter().map(PathBuf::from).collect::<Vec<_>>();
        assert_eq!(pick_mtp_head(m, p(&["/m/a-mtp.gguf", "/m/MTP-qwen-q4_k_m.gguf"])), Some("/m/MTP-qwen-q4_k_m.gguf".into()));
        assert_eq!(pick_mtp_head(m, p(&["/m/mtp-Q8_0.gguf"])), Some("/m/mtp-Q8_0.gguf".into()));
        assert_eq!(pick_mtp_head(m, p(&["/m/mtp-Q8_0.gguf", "/m/mtp-BF16.gguf"])), None);
        assert_eq!(pick_mtp_head(m, vec![]), None);
    }

    #[test]
    fn cpu_requires_the_gpu_for_both() {
        let (n, _, k) = resolve_flags(false, 2, 1, 1).unwrap();
        assert_eq!(k, 0);
        assert_eq!(n, ["--parallel 2: requires --gpu (the CPU answers one request at a time)",
                       "--mtp 1: requires --gpu: decoding without drafts"]);
        // No flags set (0 means unset) prints nothing.
        assert_eq!(resolve_flags(false, 0, 0, 0).unwrap(), (vec![], 1, 0));
    }

    #[test]
    fn parallel_range_is_rejected() {
        for n in [256, 1000] {
            let e = resolve_flags(true, n, 0, 0).unwrap_err().to_string();
            assert_eq!(e, format!("--parallel {n}: 1 to 255 slots"));
        }
        assert!(resolve_flags(true, 255, 0, 0).is_ok());
        assert_eq!(resolve_flags(true, 1, 0, 0).unwrap(), (vec![], 1, 0));
    }
}

#[cfg(test)]
mod template_error_tests {
    use super::{render_chat_or_bad_request, serve, Jinja, Template};
    use serde_json::Value;

    /// The template fixture raises for an unknown message role. `render_chat_or_bad_request` is the exact path
    /// `handle` uses, so a refused request must send a 400 JSON error instead of escaping as `Err` (which the
    /// serve loop only logs, leaving the client with a dropped connection).
    #[test]
    fn template_error_is_bad_request_not_a_dropped_connection() {
        let src = include_str!("../tests/fixtures/chat/base.jinja");
        let j = Jinja::new("base.jinja", src.into(), "<s>", "</s>", true).unwrap();
        let bad = serve::chat_request(br#"{"messages":[{"role":"user","content":"hi"},{"role":"tool","content":"x"}]}"#).unwrap();
        let (mut status, mut body) = (String::new(), Value::Null);
        let rendered = render_chat_or_bad_request(Template::Xml, Some(&j), None, &bad, false, false, |s, v| {
            status = s.to_string();
            body = v;
            Ok(())
        });
        assert!(rendered.is_none(), "a refused template must not continue the request");
        assert_eq!(status, "400 Bad Request");
        assert_eq!(body["error"]["type"], "invalid_request_error");
        let msg = body["error"]["message"].as_str().unwrap_or_default();
        assert!(msg.contains("unknown role tool") && msg.contains("base.jinja"), "{msg}");
        // A valid conversation takes the same path without sending an error.
        let good = serve::chat_request(br#"{"messages":[{"role":"user","content":"hi"}]}"#).unwrap();
        let mut called = false;
        let rendered = render_chat_or_bad_request(Template::Xml, Some(&j), None, &good, false, false, |_, _| {
            called = true;
            Ok(())
        });
        assert!(!called);
        assert!(rendered.unwrap_or_default().0.contains("User: hi"));
    }
}

#[cfg(test)]
mod timing_tests {
    use super::{llama_timings, serve::Last};

    #[test]
    fn timings_match_llama_server() {
        let last = Last { prompt_tokens: 100, cached_tokens: 40, completion_tokens: 20,
            prefill_ms: 60.0, decode_ms: 400.0, ..Default::default() };
        let t = llama_timings(&last, None);
        // llama-server counts the uncached prompt in prompt_n and the reused part in cache_n.
        assert_eq!(t["prompt_n"], 60);
        assert_eq!(t["cache_n"], 40);
        assert_eq!(t["prompt_ms"], 60.0);
        assert_eq!(t["prompt_per_second"], 1000.0);
        assert_eq!(t["prompt_per_token_ms"], 1.0);
        assert_eq!(t["predicted_n"], 20);
        assert_eq!(t["predicted_ms"], 400.0);
        assert_eq!(t["predicted_per_second"], 50.0);
        assert_eq!(t["predicted_per_token_ms"], 20.0);
        // No drafts proposed: the counters are absent, not zero.
        assert!(t.get("draft_n").is_none());
        assert!(t.get("draft_n_accepted").is_none());
    }

    #[test]
    fn timings_carry_draft_counts() {
        let last = Last { prompt_tokens: 100, cached_tokens: 0, completion_tokens: 20,
            prefill_ms: 60.0, decode_ms: 400.0, ..Default::default() };
        // The names and meanings are llama-server's: drafted tokens and accepted ones.
        let t = llama_timings(&last, Some((37, 27)));
        assert_eq!(t["draft_n"], 37);
        assert_eq!(t["draft_n_accepted"], 27);
    }
}

#[cfg(test)]
mod bench_tests {
    use super::{bench_record, round1, BenchMeta, BenchResult, Cli, ExpertStats, Stat};
    use clap::Parser;
    use serde_json::Value;
    use std::path::Path;

    #[test]
    fn cpu_inference_loader_selects_requested_numerics() {
        use super::{Cmd, Gguf, Model, State, ops};
        let Some(path) = std::env::var_os("STRATA_CPU_PARITY_MODEL") else { return };
        let g = Gguf::open(Path::new(&path)).unwrap();
        let reference = Model::load(&g).unwrap();
        let Some(Cmd::Bench { mut engine, .. }) = Cli::parse_from(["rustingstrata", "bench", "--model", "fixture"]).cmd else { unreachable!() };
        let model = engine.load_inference_model(&g, None).unwrap();
        let mut a = State::new(&reference.cfg);
        let mut b = State::new(&model.cfg);
        let mut token = 42;
        for _ in 0..4 {
            let want = reference.step(&mut a, token);
            let got = model.step(&mut b, token);
            assert_eq!(got, want, "CPU generation logits changed at step {}", b.pos);
            token = ops::argmax(&want) as u32;
        }
        engine.fast_cpu = true;
        let fast = engine.load_inference_model(&g, None).unwrap();
        let expected = Model::load_with_matvec(&g, None, &[], true).unwrap();
        assert_eq!(fast.step(&mut State::new(&fast.cfg), token), expected.step(&mut State::new(&expected.cfg), token));
    }

    fn meta() -> BenchMeta<'static> {
        BenchMeta {
            backend: "cpu",
            backend_arg: None,
            device: &[],
            model: Path::new("/mnt/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf"),
            ctx: 32896,
            chunk: 4096,
            kv: "f16",
            mtp: 0,
            tg: 128,
            reps: 3,
        }
    }

    fn result(pp: usize, prefill: Stat, decode: Stat) -> BenchResult {
        BenchResult { pp, prefill, decode, bytes_per_token: 0, decode_median: decode.mean }
    }

    fn parsed(record: &Value) -> Value {
        // One compact object plus a newline is what reaches the file: it must parse back unchanged.
        let mut line = serde_json::to_string(record).unwrap();
        line.push('\n');
        assert!(line.ends_with("}\n") && line.matches('\n').count() == 1);
        serde_json::from_slice::<Value>(line.as_bytes()).unwrap()
    }

    #[test]
    fn bench_record_schema_and_one_result_per_pp_in_order() {
        let st = |x: f64| Stat { mean: round1(x), min: round1(x), max: round1(x) };
        let results = [result(512, st(2135.7), st(129.5)), result(4096, st(1900.0), st(120.0)), result(32768, st(1500.0), st(80.0))];
        let v = parsed(&bench_record(&meta(), &results, None, 1_762_617_600));
        assert_eq!(v["schema"], "strata.bench.v1");
        assert_eq!(v["unix_time"], 1_762_617_600u64);
        assert_eq!(v["backend"], "cpu");
        assert!(v.get("backend_arg").is_none());
        assert_eq!(v["device"], serde_json::json!([]));
        assert_eq!(v["model"]["name"], "Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf");
        assert_eq!(v["model"]["path"], "/mnt/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf");
        assert_eq!((v["ctx"].as_u64(), v["chunk"].as_u64(), v["mtp"].as_u64()), (Some(32896), Some(4096), Some(0)));
        assert_eq!((v["tg"].as_u64(), v["reps"].as_u64()), (Some(128), Some(3)));
        let rs = v["results"].as_array().unwrap();
        assert_eq!(rs.iter().map(|r| r["pp"].as_u64().unwrap()).collect::<Vec<_>>(), [512, 4096, 32768]);
        assert_eq!(rs[0]["prefill_tok_s"]["mean"], 2135.7);
    }

    #[test]
    fn bench_record_rates_match_the_text_rendering() {
        let raw_p = [2144.9, 2129.6, 2132.6];
        let raw_d = [128.9, 129.8, 129.8];
        let (p, d) = (Stat::of(&raw_p), Stat::of(&raw_d));
        let text = format!("pp {:6}: prefill {} tok/s | tg {}: decode {} tok/s", 512, p.text(), 32, d.text());
        let v = parsed(&bench_record(&meta(), &[result(512, p, d)], None, 0));
        for (key, stat) in [("prefill_tok_s", p), ("decode_tok_s", d)] {
            let o = &v["results"][0][key];
            assert_eq!(o["mean"], stat.mean);
            assert_eq!(o["min"], stat.min);
            assert_eq!(o["max"], stat.max);
            // The same decimal strings the text line carries.
            assert!(text.contains(&format!("{:.1}", o["mean"].as_f64().unwrap())));
        }
        assert_eq!(format!("{:.1}", p.mean), "2135.7");
        assert_eq!(format!("{:.1}", p.min), "2129.6");
        assert_eq!(format!("{:.1}", p.max), "2144.9");
        assert!(text.starts_with("pp    512: prefill 2135.7 (2129.6-2144.9) tok/s | tg 32: decode 129.5 (128.9-129.8) tok/s"));
    }

    #[test]
    fn bench_record_omits_expert_without_a_cache() {
        let v = parsed(&bench_record(&meta(), &[result(512, Stat { mean: 1.0, min: 1.0, max: 1.0 }, Stat { mean: 2.0, min: 2.0, max: 2.0 })], None, 0));
        assert!(v.get("expert").is_none());
        assert!(v["results"][0].get("expert").is_none());
    }

    #[test]
    fn bench_record_expert_object_uses_the_printed_numbers() {
        let stats = ExpertStats {
            hits: 1024, misses: 0, swaps: 3, resident: 10240, total: 10240,
            bytes_per_token: 329_006_694, cached: true, all_fast: true,
        };
        let mut r = result(512, Stat { mean: 2135.7, min: 2129.6, max: 2144.9 }, Stat { mean: 129.5, min: 128.9, max: 129.8 });
        r.bytes_per_token = 329_006_694;
        r.decode_median = 129.7;
        let mut m = meta();
        m.backend = "vulkan";
        m.backend_arg = Some("vulkan");
        m.device = &[0];
        let v = parsed(&bench_record(&m, &[r], Some(&stats), 0));
        assert_eq!(v["backend"], "vulkan");
        assert_eq!(v["backend_arg"], "vulkan");
        assert_eq!(v["device"], serde_json::json!([0]));
        let e = &v["expert"];
        assert_eq!(e["hit_rate_pct"], 100.0);
        assert_eq!((e["misses"].as_u64(), e["swaps"].as_u64()), (Some(0), Some(3)));
        assert_eq!((e["resident"].as_u64(), e["total"].as_u64()), (Some(10240), Some(10240)));
        assert_eq!(e["bytes_per_token"], 329_006_694u64);
        assert_eq!(e["mb_per_token"], 313.8);
        let pe = &v["results"][0]["expert"];
        assert_eq!(pe["bytes_per_token"], 329_006_694u64);
        assert_eq!(pe["mb_per_token"], 313.8);
        assert_eq!(pe["gb_per_s"], round1(329_006_694.0 * 129.7 / 1e9));
        assert_eq!(pe["at_decode_tok_s"], 129.7);
    }

    /// A model outside the main engine leaves no `STRATA_*` default behind for the next model.
    #[test]
    fn own_state_restores_the_environment() {
        // Safety: no other test reads this variable.
        unsafe { std::env::remove_var("STRATA_GLM_PREFETCH") };
        let st = super::OwnState::new();
        unsafe { std::env::set_var("STRATA_GLM_PREFETCH", "2") };
        drop(st);
        assert!(std::env::var_os("STRATA_GLM_PREFETCH").is_none());
    }

    #[test]
    fn bench_record_rejects_json_out_dash() {
        let e = Cli::try_parse_from(["rustingstrata", "bench", "--model", "m.gguf", "--json-out", "-"]).err().unwrap();
        assert!(e.to_string().contains("stdout carries the text block"), "{e}");
        assert!(Cli::try_parse_from(["rustingstrata", "bench", "--model", "m.gguf", "--json-out", "/tmp/x.json"]).is_ok());
    }
}

#[cfg(test)]
mod calibrate_cli_tests {
    use super::*;

    #[test]
    fn a_failing_baseline_does_not_abort_the_search_setup() {
        let (ms, ok) = baseline_samples(Ok(vec![Measurement { prefill_tok_s: 10.0, decode_tok_s: 5.0, ..Default::default() }])).unwrap();
        assert!(ok.is_none());
        assert_eq!(ms.len(), 1);
        let (ms, failed) = baseline_samples(Err::<Vec<Measurement>, _>(anyhow::anyhow!("out of memory\nmore"))).unwrap();
        assert_eq!(failed.as_deref(), Some("out of memory"));
        assert!(ms.is_empty());
    }

    #[test]
    fn lost_device_stops_baseline_and_thread_search() {
        let lost = || anyhow::Error::new(serve::GpuLost).context("bench failed");
        assert!(baseline_samples(Err(lost())).is_err());
        let mut calls = 0;
        let result = thread_pass(&[2, 4], &Knobs::default(), &[], &[], &mut |_, _| {
            calls += 1;
            Err(lost())
        });
        assert!(result.is_err());
        assert_eq!(calls, 1);
    }

    #[test]
    fn a_failed_bench_reports_its_error_not_its_banner() {
        let out = "[23:37:48] cuda device 0: RTX, sm_86\n[23:37:49] error: out of memory\n";
        assert_eq!(bench_failure(out, "exit status: 1"), "out of memory");
        assert_eq!(bench_failure("[23:37:48] cuda device 0: RTX, sm_86\n\n", "signal: 9 (SIGKILL)"),
                   "signal: 9 (SIGKILL), last output: [23:37:48] cuda device 0: RTX, sm_86");
    }

    #[test]
    fn spec_defaults_are_added_when_the_lists_omit_them() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        s.spec_types = vec!["ngram-simple".into()];
        s.draft_max = vec![4, 8];
        s.ngram_n = vec![3, 6];
        s.mtp_values = vec![2, 0];
        ensure_spec_defaults(&mut s);
        assert!(s.spec_types.contains(&"none".to_string()));
        assert!(s.draft_max.contains(&16));
        assert!(s.ngram_n.contains(&12));
        let b = spec_baseline(&s);
        // The mtp knob is an index: index 1 is the value 0, not the value 1.
        assert_eq!(b.i("mtp"), Some(1));
        assert_eq!(s.mtp_values[b.i("mtp").unwrap()], 0);
    }

    #[test]
    fn the_calibration_file_is_named_like_the_reader_looks_for_it() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        let measured = RefCell::new(String::new());
        assert_eq!(calib_backend_name(&s, &measured), "cuda");
        // CUDA requested but Vulkan really opened: runs look for the Vulkan file, so that is where we write.
        *measured.borrow_mut() = "vulkan".into();
        assert_eq!(calib_backend_name(&s, &measured), "vulkan");
        s.backend = Some("cuda".into());
        assert_eq!(calib_backend_name(&s, &measured), "vulkan");
    }

    #[test]
    fn gemma_bench_reports_the_chunk_it_actually_used() {
        assert_eq!(gemma_bench_chunk(Some("512")), 512);
        assert_eq!(gemma_bench_chunk(Some("nonsense")), 256);
        assert_eq!(gemma_bench_chunk(None), 256);
    }

    #[test]
    fn a_new_calibration_clears_the_stale_v1_split() {
        let mut v = serde_json::json!({"chunk": 4096, "split": {"devices": [0, 1], "layers": [12, 28]}, "gpu": "RTX"});
        drop_split(&mut v);
        assert!(v.get("split").is_none());
        assert_eq!(v["chunk"], 4096);
        assert_eq!(v["gpu"], "RTX");
    }

    #[test]
    fn explicit_chunk_environment_variables_are_not_overwritten() {
        let all = chunk_env_updates(512, |_| false);
        assert_eq!(all.iter().map(|(k, _)| *k).collect::<Vec<_>>(),
                   vec!["STRATA_DS_CHUNK", "STRATA_GLM_CHUNK", "STRATA_G4_CHUNK", "STRATA_NEMO_CHUNK"]);
        assert!(all.iter().all(|(_, v)| v == "512"));
        let kept = chunk_env_updates(512, |k| k == "STRATA_DS_CHUNK");
        assert_eq!(kept.iter().map(|(k, _)| *k).collect::<Vec<_>>(),
                   vec!["STRATA_GLM_CHUNK", "STRATA_G4_CHUNK", "STRATA_NEMO_CHUNK"]);
        assert!(chunk_env_updates(512, |_| true).is_empty());
    }

    #[test]
    fn calibration_chunk_environment_is_restored_for_the_next_model() {
        const KEY: &str = "STRATA_TEST_CALIB_RESTORE";
        let original = std::env::var_os(KEY);
        unsafe { std::env::remove_var(KEY) }
        CALIB_ENV.lock().unwrap().push((KEY, original.clone()));
        unsafe { std::env::set_var(KEY, "256") }
        assert_eq!(std::env::var_os(KEY).as_deref(), Some(std::ffi::OsStr::new("256")));
        restore_calib_env();
        assert_eq!(std::env::var_os(KEY), original, "the next model must not inherit this chunk");
    }

    #[test]
    fn workloads_must_fit_the_context_being_measured() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        s.ctx = 2048; s.pp = vec![128, 4096]; s.tg = 16;
        let e = check_workload_ctx(&s).unwrap_err();
        assert!(e.to_string().contains("exceeds --ctx 2048"), "{e}");
        s.pp = vec![128, 512];
        assert!(check_workload_ctx(&s).is_ok());
    }

    #[test]
    fn cli_parses_the_v2_calibration_flags() {
        let cli = Cli::try_parse_from([
            "rustingstrata", "calibrate", "--model", "m.gguf", "--samples", "7", "--reps", "2",
            "--pp", "128,512", "--tg", "16", "--chunk-values", "1024,2048", "--task", "user:prompts.txt",
            "--seed", "9", "--dry-run",
        ]).unwrap();
        match cli.cmd.unwrap() {
            Cmd::Calibrate { samples, reps, pp, tg, chunk_values, task, seed, dry_run, sub, .. } => {
                assert_eq!((samples, reps, tg, seed), (7, 2, 16, 9));
                assert_eq!(pp, vec![128, 512]);
                assert_eq!(chunk_values, Some(vec![1024, 2048]));
                assert_eq!(task, vec!["user:prompts.txt"]);
                assert!(dry_run);
                assert!(sub.is_none());
            }
            _other => panic!("wrong command"),
        }
        assert!(Cli::try_parse_from(["rustingstrata", "calibrate", "--model", "m.gguf", "--chunk-values", "1024,0"]).is_err(), "chunk 0 is the server's own chunk, not a size");
    }

    #[test]
    fn calibrate_takes_the_setup_flags_of_the_runs_and_hands_them_to_bench() {
        let cli = Cli::try_parse_from([
            "rustingstrata", "calibrate", "--model", "m.gguf", "--kv", "turbo4-3", "--k", "q8", "--v", "f16", "--ple", "t.gguf",
            "--ple-rows", "disk", "--threads", "6", "--cache-ram", "0", "--arena", "--host-share", "4",
        ]).unwrap();
        let Some(Cmd::Calibrate { kv, setup, .. }) = cli.cmd else { panic!("wrong command") };
        assert_eq!(kv, "turbo4-3");
        assert_eq!(setup.ple, Some(PathBuf::from("t.gguf")));
        let args = setup.args();
        assert_eq!(args, ["--k", "q8", "--v", "f16", "--ple-rows", "disk", "--threads", "6", "--cache-ram", "0", "--host-share", "4", "--arena"]);
        // `bench` must take every one of them, with the flags calibrate always passes.
        let bench = ["rustingstrata", "bench", "--model", "m.gguf", "--kv", "turbo4-3"].into_iter().chain(args.iter().map(String::as_str));
        assert!(matches!(Cli::try_parse_from(bench).unwrap().cmd, Some(Cmd::Bench { .. })));
        let spec = Cli::try_parse_from(["rustingstrata", "calibrate", "spec", "--model", "m.gguf", "--v", "q4", "--ple", "t.gguf"]).unwrap();
        let Some(Cmd::Calibrate { sub: Some(CalibrateSub::Spec { setup, .. }), .. }) = spec.cmd else { panic!("wrong command") };
        assert_eq!(setup.args(), ["--v", "q4"]);
    }

    #[test]
    fn serve_calibrate_forwards_kv_setup_and_aux_flag() {
        let cli = Cli::try_parse_from([
            "rustingstrata", "serve", "--model", "m.gguf", "--gpu",
            "--ctx", "32768", "--kv", "turbo4-3", "--k", "q8", "--v", "f16", "--kv-host", "3", "--ple-rows", "disk",
            "--threads", "6", "--cache-ram", "0", "--ram-margin", "1024", "--max-ram", "8192",
            "--cpu-frac", "0.5", "--host-share", "4", "--arena", "--pin", "--prefill-cpu",
            "--backend", "vulkan", "--device", "1,0", "--split", "30,70", "--vram-margin", "0:512,1:256",
            "--mtp-model", "head.gguf",
        ]).unwrap();
        let Some(Cmd::Serve { engine, .. }) = cli.cmd else { panic!("wrong command") };
        let mb = vram_margins(&engine.vram_margin, &engine.device).unwrap();
        let s = serve_calib_settings(Path::new("m.gguf"), &engine, &mb);
        assert_eq!(s.ctx, 32768);
        assert_eq!(s.kv, "turbo4-3");
        assert_eq!(s.backend.as_deref(), Some("vulkan"));
        assert_eq!(s.device, vec![1, 0]);
        assert_eq!(s.vram_margin, vec!["256", "512"]);
        assert_eq!(s.aux, Some(("--mtp-model", PathBuf::from("head.gguf"))));
        assert_eq!(s.extra, [
            "--k", "q8", "--v", "f16", "--kv-host", "3", "--ple-rows", "disk", "--threads", "6", "--cache-ram", "0",
            "--ram-margin", "1024", "--max-ram", "8192", "--cpu-frac", "0.5", "--host-share", "4",
            "--arena", "--pin", "--prefill-cpu",
        ]);

        // Every forwarded flag must round-trip cleanly through `bench_sample_args` into `Cmd::Bench`.
        let mut bench_args = vec![std::ffi::OsString::from("rustingstrata")];
        bench_args.extend(bench_sample_args(&s, &Knobs::default(), &s.pp, s.reps, Path::new("out.json"), None));
        let Some(Cmd::Bench { engine: bench, .. }) = Cli::try_parse_from(&bench_args).unwrap().cmd else { panic!("wrong command") };
        assert_eq!(bench.ctx, 32768);
        assert_eq!(bench.kv, "turbo4-3");
        assert_eq!(bench.k.as_deref(), Some("q8"));
        assert_eq!(bench.v.as_deref(), Some("f16"));
        assert_eq!(bench.kv_host.as_deref(), Some("3"));
        assert_eq!(bench.ple_rows.as_deref(), Some("disk"));
        assert_eq!(bench.threads, Some(6));
        assert_eq!(bench.cache_ram, 0);
        assert_eq!(bench.ram_margin, 1024);
        assert_eq!(bench.max_ram, 8192);
        assert_eq!(bench.cpu_frac, Some(0.5));
        assert_eq!(bench.host_share, 4);
        assert!(bench.arena && bench.pin && bench.prefill_cpu);
        assert_eq!(bench.backend.as_deref(), Some("vulkan"));
        assert_eq!(bench.device, vec![1, 0]);
        // `calibrate` intentionally uses the free-VRAM split across `--device` and ignores `--split` (docs/CALIBRATION.md).
        assert_eq!(bench.split, None);
        assert_eq!(bench.vram_margin, vec!["256", "512"]);
        assert_eq!(bench.mtp_model, Some(PathBuf::from("head.gguf")));
        assert_eq!(bench.draft_model, None);

        // Web load options clear stale --k/--v when `kv` is changed and update `threads`/`cache_ram`.
        let updated = engine.with(&json!({"kv": "q4", "threads": 8, "cache_ram": 4096})).unwrap();
        let s2 = serve_calib_settings(Path::new("m.gguf"), &updated, &[256, 512]);
        assert_eq!(s2.kv, "q4");
        assert!(!s2.extra.iter().any(|a| a == "--k" || a == "--v" || a == "--cache-ram"));
        assert!(s2.extra.windows(2).any(|w| w == ["--threads", "8"]));

        // `--draft-model` maps to `--draft-model` (and takes precedence over `--mtp-model`), while defaults emit no extra flags.
        let cli_draft = Cli::try_parse_from([
            "rustingstrata", "serve", "--model", "m.gguf", "--gpu",
            "--mtp-model", "head.gguf", "--draft-model", "draft.gguf",
        ]).unwrap();
        let Some(Cmd::Serve { engine: e_draft, .. }) = cli_draft.cmd else { panic!("wrong command") };
        let s_draft = serve_calib_settings(Path::new("m.gguf"), &e_draft, &[512]);
        assert_eq!(s_draft.kv, "f16");
        assert_eq!(s_draft.aux, Some(("--draft-model", PathBuf::from("draft.gguf"))));
        assert!(s_draft.extra.is_empty());
    }

    #[test]
    fn bench_sample_args_maps_direct_and_indexed_knobs() {
        let parse = |args: Vec<std::ffi::OsString>| {
            let mut argv = vec![std::ffi::OsString::from("rustingstrata")];
            argv.extend(args);
            let Some(Cmd::Bench { engine, .. }) = Cli::try_parse_from(&argv).unwrap().cmd else { panic!("wrong command") };
            engine
        };

        // Main calibration: chunk, short, and mtp knobs are literal values (no --spec-* flags).
        let s = CalibSettings::new(PathBuf::from("m.gguf"));
        let mut main_knobs = Knobs::default();
        main_knobs.set("chunk", 1024.0);
        main_knobs.set("short", 513.0);
        main_knobs.set("mtp", 3.0);
        let main_args = bench_sample_args(&s, &main_knobs, &[512], 2, Path::new("out.json"), None);
        assert!(!main_args.iter().any(|a| a == "--spec-type"));
        let bench = parse(main_args);
        assert_eq!((bench.chunk, bench.short, bench.mtp), (Some(ChunkArg::Fixed(1024)), Some(513), Some(3)));
        assert_eq!("dynamic".parse::<ChunkArg>(), Ok(ChunkArg::Dynamic));
        assert_eq!("Dynamic".parse::<ChunkArg>(), Ok(ChunkArg::Dynamic));
        assert_eq!("2048".parse::<ChunkArg>(), Ok(ChunkArg::Fixed(2048)));
        assert!("fast".parse::<ChunkArg>().is_err());
        assert_eq!(bench.threads, None, "no threads knob, no --threads: the engine keeps its own default");
        main_knobs.set("threads", 4.0);
        let bench = parse(bench_sample_args(&s, &main_knobs, &[512], 2, Path::new("out.json"), None));
        assert_eq!(bench.threads, Some(4));

        // Spec sweep: mtp, spec_type, draft_max, and ngram_n are indices (distinct from values) and clamp at len - 1.
        let mut spec = CalibSettings::new(PathBuf::from("m.gguf"));
        spec.spec_types = vec!["none".into(), "ngram-simple".into(), "ngram-mod".into()];
        spec.draft_max = vec![4, 10, 16];
        spec.ngram_n = vec![3, 7, 12];
        spec.mtp_values = vec![0, 4, 2];
        let mut spec_knobs = Knobs::default();
        spec_knobs.set("mtp", 1.0);       // index 1 -> value 4 (not literal 1)
        spec_knobs.set("spec_type", 2.0); // index 2 -> "ngram-mod"
        spec_knobs.set("draft_max", 1.0); // index 1 -> value 10 (not literal 1)
        spec_knobs.set("ngram_n", 99.0);  // out-of-range -> clamps to last element 12
        let bench = parse(bench_sample_args(&spec, &spec_knobs, &[512], 2, Path::new("out.json"), None));
        assert_eq!(bench.mtp, Some(4));
        assert_eq!(bench.spec_type, "ngram-mod");
        assert_eq!(bench.spec_draft_n_max, 10);
        assert_eq!(bench.spec_ngram_size_n, 12);

        // Out-of-range mtp / spec_type / draft_max indices also clamp safely to the last entry.
        let mut clamped = Knobs::default();
        clamped.set("mtp", 99.0);
        clamped.set("spec_type", 99.0);
        clamped.set("draft_max", 99.0);
        clamped.set("ngram_n", 1.0);      // index 1 -> value 7
        let bench = parse(bench_sample_args(&spec, &clamped, &[512], 2, Path::new("out.json"), None));
        assert_eq!(bench.mtp, Some(2));
        assert_eq!(bench.spec_type, "ngram-mod");
        assert_eq!(bench.spec_draft_n_max, 16);
        assert_eq!(bench.spec_ngram_size_n, 7);
    }

    #[test]
    fn cli_parses_the_spec_subcommand() {
        let cli = Cli::try_parse_from([
            "rustingstrata", "calibrate", "spec", "--model", "m.gguf", "--tasks", "prose,coding",
            "--spec-types", "none,ngram-simple,ngram-mod", "--draft-max", "4,8", "--ngram-n", "3,6",
            "--samples", "5", "--dry-run",
        ]).unwrap();
        match cli.cmd.unwrap() {
            Cmd::Calibrate { sub: Some(CalibrateSub::Spec { model, tasks, spec_types, draft_max, ngram_n, samples, dry_run, .. }), .. } => {
                assert_eq!(model, PathBuf::from("m.gguf"));
                assert_eq!(tasks, vec!["prose", "coding"]);
                assert_eq!(spec_types, vec!["none", "ngram-simple", "ngram-mod"]);
                assert_eq!((draft_max, ngram_n, samples), (vec![4, 8], vec![3, 6], 5));
                assert!(dry_run);
            }
            _other => panic!("wrong command"),
        }
    }

    #[test]
    fn draft_counts_are_read_from_both_json_and_stdout() {
        let v = serde_json::json!({"drafts": {"made": 300, "accepted": 285}});
        assert_eq!(parse_drafts(&v, ""), (300, 285));
        // The arch-specific benchners print "accepted <accepted>/<made>".
        assert_eq!(parse_drafts(&serde_json::Value::Null, "speculative drafts accepted 285/300 (95.0%)"), (300, 285));
        assert_eq!(parse_drafts(&serde_json::Value::Null, "no drafts here"), (0, 0));
    }

    #[test]
    fn workload_groups_keep_task_and_depth_order() {
        let ws = vec![
            Workload::new(128, 16, "prose"), Workload::new(512, 16, "coding"),
            Workload::new(2048, 16, "prose"), Workload::new(96, 16, "coding"),
        ];
        let g = workload_groups(&ws);
        assert_eq!(g.iter().map(|x| x.0.as_str()).collect::<Vec<_>>(), vec!["prose", "coding"]);
        assert_eq!(g[0].1.iter().map(|(_, w)| w.pp).collect::<Vec<_>>(), vec![128, 2048]);
        assert_eq!(g[1].1.iter().map(|(_, w)| w.pp).collect::<Vec<_>>(), vec![512, 96]);
        assert_eq!(g[0].1[0].0, 0);
        assert_eq!(g[0].1[1].0, 2);
    }

    #[test]
    fn spec_space_stores_indices_not_actual_values() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        s.spec_types = vec!["none".into(), "ngram-simple".into(), "ngram-mod".into(), "ngram-cache".into()];
        s.draft_max = vec![4, 8, 16];
        s.ngram_n = vec![3, 6, 12];
        s.mtp_values = vec![0, 2];
        let space = spec_space(&s);
        assert_eq!(space[0].values, vec![0.0, 1.0, 2.0, 3.0]);
        assert_eq!(space[1].values, vec![0.0, 1.0, 2.0]);
        assert_eq!(space[2].values, vec![0.0, 1.0, 2.0]);
        assert_eq!(space[3].values, vec![0.0, 1.0]);
    }

    #[test]
    fn a_spec_sweep_preserves_the_engine_calibration() {
        let old = serde_json::json!({"chunk": 2048, "mtp": 2, "ctx": 8192, "short": 32, "threads": 6,
                                     "measured": {"prefill_tok_s": 100}, "best": {"chunk": 2048}});
        let spec = serde_json::json!({"prose": {"spec_type": "ngram-mod"}});
        let v = merge_spec_calibration(old, &spec, "inkling2_loop", "RTX", 1234);
        assert_eq!(v["chunk"], 2048);
        assert_eq!(v["mtp"], 2);
        assert_eq!(v["ctx"], 8192);
        assert_eq!(v["measured"]["prefill_tok_s"], 100);
        assert_eq!(v["spec"]["prose"]["spec_type"], "ngram-mod");
        assert_eq!(v["gpu"], "RTX");
        assert_eq!(v["bytes"], 1234);
    }

    #[test]
    fn thread_candidates_run_from_half_the_cores_to_all_of_them() {
        assert_eq!(thread_candidates(None), Vec::<usize>::new());
        assert_eq!(thread_candidates(Some(2)), Vec::<usize>::new());
        assert_eq!(thread_candidates(Some(3)), vec![2, 3]);
        assert_eq!(thread_candidates(Some(4)), vec![2, 3, 4]);
        assert_eq!(thread_candidates(Some(6)), vec![3, 4, 5, 6]);
        assert_eq!(thread_candidates(Some(8)), vec![4, 6, 7, 8]);
        assert_eq!(thread_candidates(Some(16)), vec![8, 12, 14, 15, 16]);
    }

    #[test]
    fn a_pinned_threads_flag_is_not_searched_in_either_spelling() {
        for flags in [vec!["--threads", "4"], vec!["--threads=4"]] {
            let argv = ["rustingstrata", "calibrate", "--model", "m.gguf"].into_iter().chain(flags);
            let Some(Cmd::Calibrate { setup, .. }) = Cli::try_parse_from(argv).unwrap().cmd else { panic!("wrong command") };
            assert_eq!(setup.args(), ["--threads", "4"]);
            assert!(threads_to_search(setup.threads, Some(6)).is_empty());
        }
        let Some(Cmd::Calibrate { setup, .. }) = Cli::try_parse_from(["rustingstrata", "calibrate", "--model", "m.gguf"]).unwrap().cmd
            else { panic!("wrong command") };
        assert_eq!(threads_to_search(setup.threads, Some(6)), vec![3, 4, 5, 6]);
    }

    #[test]
    fn a_calibration_file_keeps_threads_only_when_this_run_searched_it() {
        let mut v = json!({"chunk": 2048, "threads": 4});
        let mut k = Knobs::default();
        set_calibrated_threads(&mut v, &k);
        assert!(v.get("threads").is_none(), "an earlier run's threads must not survive a run that did not search it");
        assert_eq!(v["chunk"], 2048);
        k.set("threads", 5.0);
        set_calibrated_threads(&mut v, &k);
        assert_eq!(v["threads"], 5);
    }

    #[test]
    fn threads_are_not_a_knob_of_the_search() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        s.threads_values = vec![3, 4, 5, 6];
        let space = build_space("qwen35moe", &s, true);
        assert_eq!(space.iter().map(|k| k.name.as_str()).collect::<Vec<_>>(), ["chunk", "mtp", "short"]);
        assert_eq!(baseline_knobs(&space, "qwen35moe").i("threads"), None);
    }

    #[test]
    fn a_thread_count_is_picked_only_when_it_beats_all_cores_by_min_gain() {
        let all = 6;
        assert_eq!(pick_threads(&[(6, 1.00), (5, 1.01), (4, 1.015), (3, 0.9)], all), None, "inside the noise");
        assert_eq!(pick_threads(&[(6, 1.00), (5, 1.03), (4, 1.08), (3, 1.05)], all), Some(4));
        assert_eq!(pick_threads(&[(6, 1.00), (4, 1.0201)], all), Some(4));
        assert_eq!(pick_threads(&[(4, 1.5), (3, 1.4)], all), None, "all cores did not measure: nothing to compare with");
        assert_eq!(pick_threads(&[(6, 0.0), (4, 1.0)], all), None);
        assert_eq!(pick_threads(&[(6, 1.0)], all), None);
    }

    #[test]
    fn the_thread_pass_holds_the_winners_knobs_and_measures_all_cores_too() {
        let mut winner = Knobs::default();
        for (k, v) in [("chunk", 2048.0), ("mtp", 1.0), ("short", 32.0)] { winner.set(k, v); }
        let wl = vec![Workload::new(128, 16, "prose"), Workload::new(512, 16, "prose")];
        let base = vec![Measurement { prefill_tok_s: 100.0, decode_tok_s: 20.0, ..Default::default() }; 2];
        let seen = std::cell::RefCell::new(Vec::new());
        // Decode is 20 % faster with 4 threads than with the other counts; prefill does not depend on them.
        let mut measure = |k: &Knobs, w: &[Workload]| {
            seen.borrow_mut().push((k.i("threads"), k.i("chunk"), k.i("mtp"), k.i("short")));
            let d = if k.i("threads") == Some(4) { 24.0 } else { 20.0 };
            Ok(vec![Measurement { prefill_tok_s: 100.0, decode_tok_s: d, ..Default::default() }; w.len()])
        };
        assert_eq!(thread_pass(&[3, 4, 5, 6], &winner, &wl, &base, &mut measure).unwrap(), Some(4));
        assert_eq!(seen.borrow().iter().map(|s| s.0).collect::<Vec<_>>(), [Some(6), Some(5), Some(4), Some(3)], "all cores first");
        assert!(seen.borrow().iter().all(|s| (s.1, s.2, s.3) == (Some(2048), Some(1), Some(32))));
        // Nothing to compare below 2 candidates, and no gain: no value.
        assert_eq!(thread_pass(&[6], &winner, &wl, &base, &mut measure).unwrap(), None);
        let mut flat = |_: &Knobs, w: &[Workload]| Ok(vec![Measurement { prefill_tok_s: 100.0, decode_tok_s: 20.0, ..Default::default() }; w.len()]);
        assert_eq!(thread_pass(&[3, 4, 5, 6], &winner, &wl, &base, &mut flat).unwrap(), None);
    }

    #[test]
    fn avx_vnni_is_kept_unless_avx2_beats_it_by_min_gain() {
        assert_eq!(pick_avx_vnni(1.00, 1.00), 1);
        assert_eq!(pick_avx_vnni(1.00, 1.01), 1, "inside the noise");
        assert_eq!(pick_avx_vnni(1.03, 1.00), 1);
        assert_eq!(pick_avx_vnni(1.00, 1.0201), 0);
        assert_eq!(pick_avx_vnni(0.0, 1.0), 1, "a missing VNNI score keeps the default");
    }

    #[test]
    fn a_calibration_file_keeps_avx_vnni_only_when_this_run_searched_it() {
        let mut v = json!({"chunk": 2048, "avx_vnni": 0});
        let mut k = Knobs::default();
        set_calibrated_avx_vnni(&mut v, &k);
        assert!(v.get("avx_vnni").is_none(), "an earlier run's avx_vnni must not survive a run that did not search it");
        k.set("avx_vnni", 1.0);
        set_calibrated_avx_vnni(&mut v, &k);
        assert_eq!(v["avx_vnni"], 1);
    }

    #[test]
    fn avx_vnni_is_not_a_knob_of_the_joint_search() {
        let s = CalibSettings::new(PathBuf::from("m.gguf"));
        let space = build_space("qwen35moe", &s, true);
        assert!(!space.iter().any(|k| k.name == "avx_vnni"));
        assert_eq!(baseline_knobs(&space, "qwen35moe").i("avx_vnni"), None);
    }

    #[test]
    fn the_avx_vnni_pass_holds_the_winners_knobs_and_measures_on_then_off() {
        if !rusting_strata::cpu_moe::avx_vnni_supported() { return; }
        let mut winner = Knobs::default();
        for (k, v) in [("chunk", 2048.0), ("mtp", 0.0), ("short", 32.0), ("threads", 8.0)] { winner.set(k, v); }
        let wl = vec![Workload::new(128, 16, "prose")];
        let base = vec![Measurement { prefill_tok_s: 100.0, decode_tok_s: 20.0, ..Default::default() }];
        let seen = std::cell::RefCell::new(Vec::new());
        let mut measure = |k: &Knobs, w: &[Workload]| {
            seen.borrow_mut().push((k.i("avx_vnni"), k.i("chunk"), k.i("threads")));
            let d = if k.i("avx_vnni") == Some(0) { 24.0 } else { 20.0 };
            Ok(vec![Measurement { prefill_tok_s: 100.0, decode_tok_s: d, ..Default::default() }; w.len()])
        };
        assert_eq!(avx_vnni_pass(&winner, &wl, &base, &mut measure).unwrap(), Some(0));
        assert_eq!(seen.borrow().iter().map(|s| s.0).collect::<Vec<_>>(), [Some(1), Some(0)]);
        assert!(seen.borrow().iter().all(|s| (s.1, s.2) == (Some(2048), Some(8))));
    }

    #[test]
    fn knob_space_is_only_chunk_mtp_and_short() {
        let s = CalibSettings::new(PathBuf::from("m.gguf"));
        let main = build_space("qwen35moe", &s, true);
        let names: Vec<_> = main.iter().map(|k| k.name.as_str()).collect();
        assert_eq!(names, vec!["chunk", "mtp", "short"]);
        let base = baseline_knobs(&main, "qwen35moe");
        assert_eq!((base.i("chunk"), base.i("mtp"), base.i("short")), (Some(4096), Some(0), Some(32)));

        // No MTP head: don't spend samples on drafts that the engine cannot use.
        let no_head = build_space("qwen35moe", &s, false);
        assert_eq!(no_head[1].values, vec![0.0]);

        // Own-arch models have only the chunk knob.
        let own = build_space("inkling2_loop", &s, false);
        assert_eq!(own.iter().map(|k| k.name.as_str()).collect::<Vec<_>>(), vec!["chunk"]);
    }

    #[test]
    fn chunks_larger_than_the_context_are_dropped() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        s.ctx = 2048;
        let space = build_space("qwen35moe", &s, true);
        let chunks = &space[0].values;
        assert!(chunks.iter().all(|&c| c <= 2048.0), "{chunks:?}");
        assert!(!chunks.contains(&4096.0));
        assert!(!chunks.is_empty());
        s.ctx = 4096;
        assert!(build_space("qwen35moe", &s, true)[0].values.contains(&4096.0));
    }

    #[test]
    fn chunks_that_tie_the_default_on_every_workload_are_not_searched() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        (s.pp, s.ctx) = (vec![512], 8192);
        assert_eq!(build_space("qwen35moe", &s, true)[0].values, [4096.0], "pp512 cannot tell a chunk from the default 4096");
        (s.pp, s.chunk_values) = (vec![128, 4096], vec![1024, 2048, 4096, 8192]);
        assert_eq!(build_space("qwen35moe", &s, true)[0].values, [1024.0, 2048.0, 4096.0], "8192 splits no workload differently");
        s.pp = vec![6000];
        assert_eq!(build_space("qwen35moe", &s, true)[0].values, [1024.0, 2048.0, 4096.0, 8192.0]);
        (s.pp, s.small_chunks) = (vec![512], true);
        assert_eq!(build_space("qwen35moe", &s, true)[0].values, [1024.0, 2048.0, 4096.0], "a default that fails ties nothing");
    }

    #[test]
    fn dropped_and_added_chunks_say_why() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        (s.ctx, s.chunk_values) = (8192, vec![1024, 2048, 8192, 16384]);
        let (chunks, notes) = chunk_candidates("qwen35moe", &s).unwrap();
        assert_eq!(chunks, [4096.0]);
        assert_eq!(notes, [
            "chunk 16384 dropped: larger than --ctx 8192",
            "chunk 1024,2048 dropped: no --pp is 4096 or longer, so each ties the default 4096 on every prompt",
            "chunk 8192 dropped: no --pp is longer than 4096, so each ties the default 4096 on every prompt",
            "chunk 4096 added: the engine default is the baseline",
        ]);
        (s.pp, s.chunk_values) = (vec![4096], vec![1024, 1024, 16384, 16384]);
        let (chunks, notes) = chunk_candidates("qwen35moe", &s).unwrap();
        assert_eq!(chunks, [1024.0, 4096.0], "a repeated value is searched once");
        assert_eq!(notes, ["chunk 16384 dropped: larger than --ctx 8192", "chunk 4096 added: the engine default is the baseline"]);
        s.chunk_values = vec![256, 4096];
        s.pp = vec![4096];
        assert!(chunk_candidates("qwen35moe", &s).unwrap().1.is_empty());
        assert!(chunk_candidates("deepseek41", &s).is_none());
    }

    #[test]
    fn the_baseline_chunk_is_each_engines_own_default() {
        let s = CalibSettings::new(PathBuf::from("m.gguf"));
        for (arch, want) in [("gemma4", 256), ("glm5-next", 512), ("hy_v4_flash", 1024), ("kolibri1", 1024), ("gigachat4", 1024),
                             ("inkling2_loop", 256), ("inkling2", 256), ("nemochonk", 256), ("qwen35moe", 4096)] {
            let space = build_space(arch, &s, true);
            let base = baseline_knobs(&space, arch);
            assert_eq!(base.i("chunk"), Some(want), "{arch}");
            assert!(space[0].values.contains(&(want as f64)), "{arch} baseline must be searchable");
        }
        // DeepSeek prefills one token at a time: there is no chunk to search or write.
        assert!(build_space("deepseek41", &s, true).is_empty());
        assert_eq!(arch_default_chunk("deepseek41"), None);
    }

    #[test]
    fn inkling_chunks_larger_than_its_gpu_cap_are_not_searched() {
        let s = CalibSettings::new(PathBuf::from("m.gguf"));
        let space = build_space("inkling2_loop", &s, false);
        assert!(space[0].values.iter().all(|&c| c <= 256.0), "{:?}", space[0].values);
    }

    #[test]
    fn nemochonk_takes_the_chunk_option_of_every_command() {
        use rusting_strata::nemochonk::forward::Chunk;
        for cmd in [&["generate", "--prompt", "x"][..], &["serve"], &["bench"], &["score", "--input", "x"], &["chat"], &["perplexity", "--file", "x"]] {
            let chunk = |flags: &[&str]| {
                let argv = ["rustingstrata"].iter().chain(cmd).chain(&["--model", "m.gguf"]).chain(flags);
                let engine = match Cli::try_parse_from(argv).unwrap().cmd {
                    Some(Cmd::Generate { engine, .. } | Cmd::Serve { engine, .. } | Cmd::Bench { engine, .. } | Cmd::Score { engine, .. }
                        | Cmd::Chat { engine, .. } | Cmd::Perplexity { engine, .. }) => engine,
                    _ => panic!("wrong command"),
                };
                nemo_chunk(engine.chunk)
            };
            assert_eq!(chunk(&[]), Chunk::Unset, "{cmd:?}");
            assert_eq!(chunk(&["--chunk", "2048"]), Chunk::Fixed(2048), "{cmd:?}");
            assert_eq!(chunk(&["--chunk", "dynamic"]), Chunk::Dynamic(auto_max_chunk()), "{cmd:?}");
        }
    }

    #[test]
    fn a_calibrated_chunk_does_not_replace_nemochonks_option_or_fast_mode() {
        for (chunk, backend, fast, takes) in [(None, "vulkan", false, true), (None, "cuda", true, true), (None, "hip", true, true),
            (None, "vulkan", true, false), (Some(ChunkArg::Fixed(2048)), "vulkan", false, false), (Some(ChunkArg::Dynamic), "cuda", false, false)] {
            assert_eq!(nemo_takes_calibration(chunk, backend, fast), takes, "{chunk:?} {backend} fast {fast}");
        }
    }

    /// The prefill chunk each own forward really uses without a calibration file, and its own variable when one is
    /// set. Process-wide env, so the test drives `own_chunk_with` instead of setting the variables.
    #[test]
    fn own_chunk_follows_each_forward_default_and_its_variable() {
        let unset = |_: &str| None;
        assert_eq!(["gemma4", "glm5-next", "deepseek41", "hy_v4_flash", "kolibri1", "gigachat4", "raon1", "inkling2_loop", "nemochonk"]
            .map(|a| own_chunk_with(a, unset)), [256, 512, 512, 1024, 1024, 1024, 256, 2048, 256]);
        // The variable each architecture reads, and only that one.
        let (gemma, glm, ds) = (|k: &str| (k == "STRATA_G4_CHUNK").then_some(128),
                                |k: &str| (k == "STRATA_GLM_CHUNK").then_some(768),
                                |k: &str| (k == "STRATA_DS_CHUNK").then_some(2048));
        assert_eq!([own_chunk_with("gemma4", gemma), own_chunk_with("glm5-next", gemma), own_chunk_with("hy_v4_flash", gemma)], [128, 512, 1024]);
        assert_eq!([own_chunk_with("glm5-next", glm), own_chunk_with("gemma4", glm), own_chunk_with("kolibri1", glm)], [768, 256, 1024]);
        assert_eq!([own_chunk_with("hy_v4_flash", ds), own_chunk_with("gemma4", ds), own_chunk_with("glm5-next", ds)], [2048, 256, 512]);
    }

    /// Sampling flags take the ranges `serve` checks per request: out of them every reply would end in NaN logits.
    #[test]
    fn sampling_flags_are_range_checked() {
        use clap::Parser;
        let ok = |a: &str| Cli::try_parse_from(["rs", "generate", "--model", "m.gguf", "--prompt", "hi", a]).is_ok();
        assert!(ok("--repeat-penalty=1.1") && ok("--min-p=0.05") && ok("--presence-penalty=-1.5") && ok("--temp=0"));
        assert!(!ok("--repeat-penalty=0") && !ok("--min-p=5") && !ok("--top-p=0") && !ok("--temp=-1") && !ok("--temp=inf"));
    }

    /// The six sampling flags tell "not given" from a given value, so the GGUF's defaults can fill the gap; an
    /// explicit `--temp 0` is still greedy over a GGUF that sets a temperature.
    #[test]
    fn sampling_flags_keep_not_given_apart_from_zero() {
        use clap::Parser;
        let engine = |a: &[&str]| -> super::Engine {
            let mut args = vec!["rs", "chat", "--model", "m.gguf"];
            args.extend_from_slice(a);
            let Some(Cmd::Chat { engine, .. }) = Cli::try_parse_from(args).unwrap().cmd else { panic!("expected chat") };
            engine
        };
        let e = engine(&[]);
        assert_eq!((e.temp, e.top_k, e.top_p, e.min_p, e.repeat_penalty, e.penalty_last_n), (None, None, None, None, None, None));
        let e = engine(&["--temp", "0", "--top-k", "0", "--top-p", "1", "--min-p", "0", "--repeat-penalty", "1", "--penalty-last-n", "0"]);
        assert_eq!((e.temp, e.top_k, e.top_p, e.min_p, e.repeat_penalty, e.penalty_last_n), (Some(0.0), Some(0), Some(1.0), Some(0.0), Some(1.0), Some(0)));
    }

    #[test]
    fn short_candidates_cross_the_workload_depths() {
        let s = CalibSettings::new(PathBuf::from("m.gguf"));
        let space = build_space("qwen35moe", &s, true);
        let short = &space.last().unwrap().values;
        assert_eq!(short, &vec![32.0, 129.0, 513.0, 2049.0]);
        // Every threshold above its depth makes that workload take the short path; none is inert.
        for &pp in &s.pp { assert!(short.iter().any(|&t| t > pp as f64 && t <= (pp + 1) as f64)); }
        let mut deep = CalibSettings::new(PathBuf::from("m.gguf"));
        deep.pp = vec![512, 4096, 16384];
        assert_eq!(build_space("qwen35moe", &deep, true).last().unwrap().values, vec![32.0, 513.0, 4097.0]);
    }

    #[test]
    fn spec_baseline_uses_current_defaults_not_first_list_values() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        s.spec_types = vec!["ngram-simple".into(), "none".into()];
        s.draft_max = vec![4, 8, 16];
        s.ngram_n = vec![3, 6, 12];
        let b = spec_baseline(&s);
        assert_eq!((b.i("spec_type"), b.i("draft_max"), b.i("ngram_n"), b.i("mtp")),
                   (Some(1), Some(2), Some(2), Some(0)));
    }

    #[test]
    fn done_line_includes_per_request_draft_acceptance() {
        let last = serve::Last {
            at: 0,
            model: "Inkling-2-Mini".into(),
            system_tokens: 0,
            cached_tokens: 0,
            prompt_tokens: 185,
            completion_tokens: 318,
            prefill_ms: 204.06,
            decode_ms: 3750.0,
            finish: "stop".into(),
        };
        let plain = format_done_line("open", &last, "", "");
        assert!(!plain.contains("drafts accepted"), "{plain}");
        assert!(plain.ends_with(", finish=stop"), "{plain}");

        let suffix = serve::format_drafts_suffix(serve::draft_delta("speculative ngram", (10, 4), (130, 88)));
        let with_drafts = format_done_line("open", &last, "", &suffix);
        assert!(with_drafts.contains(", speculative ngram drafts accepted 84/120 (70.0%), finish=stop"), "{with_drafts}");
        assert_eq!(parse_drafts(&serde_json::Value::Null, &with_drafts), (120, 84));

        let mtp_suffix = serve::format_drafts_suffix(serve::draft_delta("MTP", (0, 0), (300, 210)));
        let with_both = format_done_line("open", &last, ", expert hit rate 92.5%", &mtp_suffix);
        assert!(with_both.contains(", expert hit rate 92.5%, MTP drafts accepted 210/300 (70.0%), finish=stop"), "{with_both}");
        assert_eq!(parse_drafts(&serde_json::Value::Null, &with_both), (300, 210));
    }
}

#[cfg(test)]
mod kv_type_tests {
    use super::effective_kv;

    fn pair(kv: &str, k: Option<&str>, v: Option<&str>) -> (String, String) {
        effective_kv(kv, k, v).unwrap()
    }

    #[test]
    fn symmetric_flag_and_overrides() {
        assert_eq!(pair("f16", None, None), ("f16".into(), "f16".into()));
        assert_eq!(pair("turbo4", None, None), ("turbo4".into(), "turbo4".into()));
        assert_eq!(pair("4", None, None), ("turbo4".into(), "turbo4".into()));
        assert_eq!(pair("3", None, None), ("turbo3".into(), "turbo3".into()));
        assert_eq!(pair("2", None, None), ("turbo2".into(), "turbo2".into()));
        assert_eq!(pair("4-3", None, None), ("turbo4".into(), "turbo3".into()));
        assert_eq!(pair("f16", Some("turbo4"), None), ("turbo4".into(), "f16".into()));
        assert_eq!(pair("f16", None, Some("q8")), ("f16".into(), "q8".into()));
    }

    #[test]
    fn turbo_aliases_expand_to_independent_types() {
        assert_eq!(pair("turbo4-3", None, None), ("turbo4".into(), "turbo3".into()));
        assert_eq!(pair("turbo4-2", None, None), ("turbo4".into(), "turbo2".into()));
        assert_eq!(pair("turbo3-2", None, None), ("turbo3".into(), "turbo2".into()));
    }

    #[test]
    fn arbitrary_kv_pairs_are_allowed() {
        assert_eq!(pair("f16", Some("f16"), Some("q4")), ("f16".into(), "q4".into()));
        assert_eq!(pair("f16", Some("q8"), Some("turbo4")), ("q8".into(), "turbo4".into()));
        assert_eq!(pair("f16", Some("turbo3"), Some("turbo2")), ("turbo3".into(), "turbo2".into()));
        assert_eq!(pair("f16", Some("turbo4"), Some("turbo3")), ("turbo4".into(), "turbo3".into()));
    }

    #[test]
    fn invalid_types_are_rejected() {
        assert!(effective_kv("f16", Some("bogus"), None).is_err());
        assert!(effective_kv("f16", None, Some("turbo9")).is_err());
    }
}

#[cfg(test)]
mod pending_save_tests {
    use super::{PendingSaves, drain_pending_saves_within};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    #[test]
    fn drain_joins_finished_saves() {
        let pending: PendingSaves = Default::default();
        let done = Arc::new(AtomicUsize::new(0));
        for _ in 0..3 {
            let done = done.clone();
            let h = std::thread::spawn(move || { done.fetch_add(1, Ordering::SeqCst); });
            pending.lock().unwrap().push(h);
        }
        drain_pending_saves_within(&pending, Duration::from_secs(5));
        assert_eq!(done.load(Ordering::SeqCst), 3);
        assert!(pending.lock().unwrap().is_empty());
    }

    #[test]
    fn drain_gives_up_after_the_timeout() {
        let pending: PendingSaves = Default::default();
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let h = std::thread::spawn(move || { let _ = rx.recv_timeout(Duration::from_secs(30)); });
        pending.lock().unwrap().push(h);
        let t = Instant::now();
        drain_pending_saves_within(&pending, Duration::from_millis(20));
        assert!(t.elapsed() < Duration::from_secs(2), "the bounded join waited {:?}", t.elapsed());
        // Release the worker so the helper thread that joined it can end too.
        let _ = tx.send(());
    }
}

#[cfg(test)]
mod archive_delta_tests {
    use super::below_min_delta;
    use super::{Cli, Cmd};
    use clap::Parser;

    fn default_min_delta() -> usize {
        let cli = Cli::try_parse_from(["rustingstrata", "serve"]).expect("the default flags parse");
        let Some(Cmd::Serve { host, .. }) = cli.cmd else { panic!("serve expected") };
        host.slot_archive_min_delta
    }

    #[test]
    fn exact_duplicates_are_never_below_min_delta() {
        // The default --slot-archive-min-delta is 16384: an exact duplicate (delta 0) is still touched, not skipped.
        assert!(!below_min_delta(4096, Some(4096), 1024));
        // No archived prefix at all: always worth a new entry (min_tokens is checked separately).
        assert!(!below_min_delta(4096, None, 1024));
        // A short continuation past an older prefix is skipped.
        assert!(below_min_delta(5000, Some(4096), 1024));
        // Exactly min_delta is enough, and min_delta 0 disables the heuristic.
        assert!(!below_min_delta(5120, Some(4096), 1024));
        assert!(!below_min_delta(4097, Some(4096), 0));
    }

    #[test]
    fn min_delta_default_boundary_is_exact() {
        let d = default_min_delta();
        assert_eq!(d, 16_384, "the CLI default must match the benchmarked incumbent");
        let longest = 8_192;
        // Growth strictly below the default is skipped; growth equal to it is accepted.
        assert!(below_min_delta(longest + d - 1, Some(longest), d));
        assert!(!below_min_delta(longest + d, Some(longest), d));
        // The two bypasses survive at the real default: no prefix and an exact duplicate.
        assert!(!below_min_delta(longest + 1, None, d));
        assert!(!below_min_delta(longest, Some(longest), d));
    }
}

#[cfg(test)]
mod checkpoint_fallback_tests {
    use super::{
        allows_v1_fallback, automatic_checkpoint_error, route_v2_failure_to_v1, ArchiveHandle,
        CheckpointInfo,
    };
    use rusting_strata::slot_archive::{self, Archive};
    use rusting_strata::slot_segments::{is_segment_conflict, SegmentConflictError};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(name: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            TempDir(std::env::temp_dir().join(format!(
                "strata-checkpoint-fallback-{name}-{}-{nanos}",
                std::process::id()
            )))
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn handle(dir: &Path) -> ArchiveHandle {
        let cfg = slot_archive::ArchiveConfig {
            dir: dir.to_path_buf(),
            budget_bytes: 1 << 30,
            min_tokens: 1,
            min_delta: 0,
            versions: 1,
        };
        Arc::new(std::sync::Mutex::new(Archive::open(cfg).unwrap()))
    }

    fn conflict() -> anyhow::Error {
        let e: anyhow::Error = SegmentConflictError { id: "0123456789abcdef".into() }.into();
        e.context("slot archive: put segment")
    }

    fn v1_info() -> anyhow::Result<Option<CheckpointInfo>> {
        Ok(Some(CheckpointInfo { id: "v1".into(), n_saved: 8, n_written: 64, save_ms: 1.0 }))
    }

    fn non_recoverable() -> Vec<(&'static str, anyhow::Error, &'static str)> {
        vec![
            ("budget", anyhow::anyhow!("slot archive: budget of 0 bytes exhausted").context("checkpoint"), "budget"),
            ("io", std::io::Error::new(std::io::ErrorKind::PermissionDenied, "read-only journal").into(), "read-only journal"),
            ("commit", anyhow::anyhow!("slot archive: syncing the archive journal: broken pipe"), "broken pipe"),
            ("lease", anyhow::anyhow!("slot archive: entry is leased; cannot replace it"), "leased"),
            ("model", anyhow::anyhow!("gpu copy failed on slot 1"), "gpu copy failed"),
            ("writer", anyhow::anyhow!("segmented archive writer thread panicked"), "panicked"),
        ]
    }

    /// Both real checkpoint entry points (`checkpoint_slot_yielding` automatic and `checkpoint_slot_sync` explicit)
    /// pass their v1 writer to `route_v2_failure_to_v1`. Drive that shared gate with a stubbed writer for each path:
    /// only the typed conflict calls it, every other error keeps its original cause and a single failure count.
    /// Deleting the `allows_v1_fallback` guard makes this test fail.
    #[test]
    fn only_segment_conflict_routes_to_v1_from_both_entry_points() {
        for label in ["save", "explicit checkpoint"] {
            let tmp = TempDir::new("fallback-gate");
            let archive = handle(tmp.path());
            let calls = Arc::new(AtomicUsize::new(0));
            let before = archive.lock().unwrap().stats().failures;

            // Typed conflict: the stubbed v1 writer runs exactly once and its result is returned.
            let c = Arc::clone(&calls);
            let info = route_v2_failure_to_v1(&archive, 1, label, conflict(), || {
                c.fetch_add(1, Ordering::SeqCst);
                v1_info()
            })
            .unwrap()
            .expect("the stub returns a v1 entry");
            assert_eq!(info.id, "v1");
            assert_eq!(c.load(Ordering::SeqCst), 1, "{label}: the v1 writer must run once");
            assert_eq!(archive.lock().unwrap().stats().failures, before + 1);

            // Every other failure: no v1 call, original context preserved, one failure counted.
            for (name, err, text) in non_recoverable() {
                assert!(!is_segment_conflict(&err), "{name} must not be typed as a conflict");
                let c = Arc::clone(&calls);
                let got = route_v2_failure_to_v1(&archive, 1, label, err, || {
                    c.fetch_add(1, Ordering::SeqCst);
                    v1_info()
                })
                .err()
                .expect("a non-recoverable v2 error must be returned");
                assert_eq!(c.load(Ordering::SeqCst), 1, "{label}: {name} must not call v1");
                assert!(format!("{got:#}").contains(text), "{label}: {name} lost its cause: {got:#}");
            }
            let expected = before + 1 + non_recoverable().len() as u64;
            assert_eq!(
                archive.lock().unwrap().stats().failures,
                expected,
                "{label}: one failure per rejected v2 error"
            );

            // A failed v1 fallback is a second failure and surfaces both causes.
            let c = Arc::clone(&calls);
            let err = route_v2_failure_to_v1(&archive, 1, label, conflict(), || {
                c.fetch_add(1, Ordering::SeqCst);
                Err(anyhow::anyhow!("v1 write failed"))
            })
            .err()
            .expect("a failed v1 fallback must be returned");
            assert_eq!(c.load(Ordering::SeqCst), 2);
            assert!(format!("{err:#}").contains("v1 write failed"));
            assert!(format!("{err:#}").contains(label));
            assert_eq!(
                archive.lock().unwrap().stats().failures,
                expected + 2,
                "{label}: the failed fallback adds one more failure"
            );

            // The sink's stringified wording alone is never a discriminator.
            let stringified = anyhow::anyhow!(
                "segment 0123456789abcdef already exists with different content; refusing to overwrite it"
            );
            assert!(!allows_v1_fallback(&stringified), "{label}: a stringified error must not route to v1");
        }
    }

    #[test]
    fn automatic_error_uses_the_authoritative_join_result() {
        // A healthy writer with a model-side failure keeps the model cause.
        let kept = automatic_checkpoint_error(anyhow::anyhow!("gpu copy failed on slot 1"), None);
        assert!(kept.to_string().contains("gpu copy failed"));
        // A non-conflict writer failure keeps the model cause too (the writer may just report our abort).
        let io_err: anyhow::Error =
            std::io::Error::new(std::io::ErrorKind::Other, "state rename failed").into();
        let kept = automatic_checkpoint_error(anyhow::anyhow!("sink: state rename failed"), Some(io_err));
        assert!(kept.to_string().contains("sink"), "the model-side cause must not be discarded");
        // The typed conflict comes from join(), not the sink's stringified copy.
        let routed = automatic_checkpoint_error(
            anyhow::anyhow!("sink: segment 0123456789abcdef already exists with different content"),
            Some(conflict()),
        );
        assert!(allows_v1_fallback(&routed), "the authoritative typed conflict must drive the fallback");
        assert!(routed.to_string().contains("put segment"), "the writer's context must survive");
    }
}

#[cfg(test)]
mod archive_ttl_tests {
    use super::parse_ttl;

    #[test]
    fn ttl_accepts_units_and_zero() {
        assert_eq!(parse_ttl("0").unwrap(), 0);
        assert_eq!(parse_ttl("0d").unwrap(), 0);
        assert_eq!(parse_ttl("30d").unwrap(), 30 * 86_400_000);
        assert_eq!(parse_ttl("12h").unwrap(), 12 * 3_600_000);
        assert_eq!(parse_ttl("15m").unwrap(), 15 * 60_000);
        assert_eq!(parse_ttl("45s").unwrap(), 45_000);
        // A bare number is seconds, and the unit is case-insensitive.
        assert_eq!(parse_ttl("90").unwrap(), 90_000);
        assert_eq!(parse_ttl("2D").unwrap(), 2 * 86_400_000);
    }

    #[test]
    fn ttl_rejects_bad_values() {
        for bad in ["", " ", "-1", "1.5h", "12x", "d", "30 d", "h30", "99999999999999999999d"] {
            assert!(parse_ttl(bad).is_err(), "{bad:?} should be refused");
        }
    }
}

#[cfg(test)]
mod archive_lifecycle_flag_tests {
    use super::{parse_ttl, Cmd, Cli};
    use clap::Parser;

    fn host(args: &[&str]) -> super::Hosting {
        let cli = Cli::try_parse_from(args).expect("the test flags parse");
        let Some(Cmd::Serve { host, .. }) = cli.cmd else { panic!("serve expected") };
        host
    }

    #[test]
    fn shutdown_and_gc_defaults() {
        let h = host(&["rustingstrata", "serve"]);
        assert!(!h.slot_archive_on_shutdown);
        assert_eq!(h.slot_archive_shutdown_timeout, "30s");
        assert_eq!(h.slot_archive_gc_interval, "5m");
        // The defaults use the same duration parser as --slot-archive-ttl.
        assert_eq!(parse_ttl(&h.slot_archive_shutdown_timeout).unwrap(), 30_000);
        assert_eq!(parse_ttl(&h.slot_archive_gc_interval).unwrap(), 300_000);
    }

    #[test]
    fn shutdown_and_gc_flags_are_accepted() {
        let h = host(&["rustingstrata", "serve", "--slot-archive-on-shutdown",
            "--slot-archive-shutdown-timeout", "90s", "--slot-archive-gc-interval", "0"]);
        assert!(h.slot_archive_on_shutdown);
        assert_eq!(parse_ttl(&h.slot_archive_shutdown_timeout).unwrap(), 90_000);
        // `0` is the documented way to turn the periodic timer off.
        assert_eq!(parse_ttl(&h.slot_archive_gc_interval).unwrap(), 0);
    }
}

#[cfg(test)]
mod archive_shutdown_tests {
    use super::*;
    use rusting_strata::slot_archive::IoDelay;
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    /// Write a real format-2 entry through the same archive I/O boundary the production writer uses. `IoDelay` is the
    /// existing test-only seam; production always opens with `IoDelay::ZERO`, so this adds no runtime cost.
    fn write_entry(handle: &ArchiveHandle, tokens: &[u32], owner: u64, conv: Option<&str>) -> ArchiveEntry {
        let mut a = handle.lock().unwrap();
        let mut save = a.begin_segmented_conv(
            tokens, owner, conv, 0x5151_0000_0000_0042, 0, "shutdown-deadline-test",
        ).unwrap();
        let mut parent = save.parent().map(str::to_string);
        for chunk in tokens.chunks(4) {
            let payload: Vec<u8> = chunk.iter().flat_map(|t| t.to_le_bytes()).collect();
            parent = Some(a.put_segment(&mut save, parent.as_deref(), chunk, &payload).unwrap());
        }
        a.put_state(&mut save, tokens, b"test-recurrent-payload").unwrap();
        a.finish_segmented(&mut save).unwrap()
    }

    /// A completed entry must build a complete restore plan: header, tokens, owner, scope, refs and chain all validate.
    fn assert_recoverable(handle: &ArchiveHandle, entry: &ArchiveEntry, tokens: &[u32], owner: u64, conv: Option<&str>) {
        assert_eq!(entry.format, 2);
        assert!(!entry.segments.is_empty(), "entry has no KV segments");
        let lease = handle.lock().unwrap().lease(&entry.id).unwrap();
        let (plan, source, reader) = setup_async_segmented_restore(handle, entry, lease).unwrap();
        assert_eq!(plan.tokens, tokens);
        assert_eq!(plan.owner, owner);
        assert_eq!(plan.conversation.as_deref(), conv);
        drop(source);
        reader.join().unwrap();
    }

    fn temp_files(dir: &Path) -> Vec<PathBuf> {
        fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
            for item in std::fs::read_dir(dir).unwrap() {
                let path = item.unwrap().path();
                if path.is_dir() { walk(&path, out); }
                else if path.file_name().and_then(|n| n.to_str())
                    .is_some_and(|n| n.contains(".tmp") || n.starts_with("manifest.json.tmp.")) {
                    out.push(path);
                }
            }
        }
        let mut out = Vec::new();
        walk(dir, &mut out);
        out
    }

    #[test]
    fn shutdown_final_slow_save_reports_overrun_and_recovers() {
        let dir = std::env::temp_dir().join(format!("strata-shutdown-deadline-final-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let config = ArchiveConfig {
            dir: dir.clone(), budget_bytes: 16 << 30, min_tokens: 1, min_delta: 0, versions: 1,
        };
        // The commit alone takes 120 ms against a 20 ms admission deadline: the save is admitted, then overruns.
        let archive: ArchiveHandle = Arc::new(Mutex::new(
            Archive::open_with_io_delay(config.clone(), IoDelay { commit_ms: 120, ..IoDelay::ZERO }).unwrap(),
        ));
        let tokens: Vec<u32> = (1..=64).collect();
        let timeout = Duration::from_millis(20);
        let start = Instant::now();
        let mut logs = Vec::new();
        let out = run_shutdown_checkpoint(
            &[0], timeout, start,
            |slot| (slot == 0).then_some(ShutdownSlotInfo { tokens: tokens.len(), ineligible: false }),
            |_, _| {
                let e = write_entry(&archive, &tokens, 7, Some("late"));
                Ok(Some(CheckpointInfo { id: e.id, n_saved: tokens.len(), n_written: e.bytes, save_ms: 0.0 }))
            },
            |line| logs.push(line),
        );
        let elapsed = start.elapsed();
        assert!(elapsed >= Duration::from_millis(120), "the admitted save was not actually slow: {elapsed:?}");
        assert_eq!((out.saved, out.skipped, out.failed), (1, 0, 0));
        assert!(out.bytes > 0);
        assert_eq!(out.late_saves.len(), 1, "the final overrun was not recorded: {out:?}");
        assert_eq!(out.late_saves[0].0, 0);
        assert!(out.late_saves[0].1 >= timeout);
        let summary = out.summary_line(timeout, elapsed.as_secs_f64() * 1e3);
        eprintln!("SHUTDOWN final-slow-save summary={summary}");
        assert!(summary.contains("slot 0 save overran"), "summary missed the overrun: {summary}");
        assert!(summary.contains("deadline reached"), "summary missed the deadline marker: {summary}");
        assert!(logs.iter().any(|l| l.contains("slot 0 save overran")), "no per-slot overrun line: {logs:?}");
        let (slot, late_elapsed) = out.late_saves[0];
        assert!(late_elapsed >= Duration::from_millis(120), "recorded late elapsed too short: {late_elapsed:?}");
        assert!(late_elapsed <= elapsed, "recorded late elapsed exceeds the shutdown: {late_elapsed:?} > {elapsed:?}");
        let expected_over = late_elapsed.saturating_sub(timeout).as_secs_f64() * 1e3;
        assert!(summary.contains(&format!("slot {slot} save overran by {expected_over:.1} ms")),
                "wrong overrun in summary: {summary}");
        let amount = format!("by {expected_over:.1} ms");
        assert!(logs.iter().any(|l| l.contains("slot 0 save overran") && l.contains(&amount)),
                "wrong overrun in the log: {logs:?}");
        assert!(temp_files(&dir).is_empty(), "the completed save leaked temp files");
        drop(archive);
        let reopened = Archive::open(config).unwrap();
        let entries = reopened.list(None, 0);
        assert_eq!(entries.len(), 1, "{entries:?}");
        let handle: ArchiveHandle = Arc::new(Mutex::new(reopened));
        assert_recoverable(&handle, &entries[0], &tokens, 7, Some("late"));
        drop(handle);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn shutdown_late_save_skips_later_slot_and_keeps_prior_checkpoint() {
        let dir = std::env::temp_dir().join(format!("strata-shutdown-deadline-skipped-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let config = ArchiveConfig {
            dir: dir.clone(), budget_bytes: 16 << 30, min_tokens: 1, min_delta: 0, versions: 1,
        };
        let archive: ArchiveHandle = Arc::new(Mutex::new(
            Archive::open_with_io_delay(config.clone(), IoDelay { commit_ms: 120, ..IoDelay::ZERO }).unwrap(),
        ));
        let late_tokens: Vec<u32> = (101..=164).collect();
        let prior_tokens: Vec<u32> = (201..=264).collect();
        // Slot 1 already has a checkpoint before shutdown; only slot 0 is admitted inside the deadline.
        let prior = write_entry(&archive, &prior_tokens, 8, Some("prior"));
        let timeout = Duration::from_millis(20);
        let start = Instant::now();
        let mut logs = Vec::new();
        let mut saved_slots = Vec::new();
        let out = run_shutdown_checkpoint(
            &[0, 1], timeout, start,
            |slot| Some(ShutdownSlotInfo {
                tokens: if slot == 0 { late_tokens.len() } else { prior_tokens.len() },
                ineligible: false,
            }),
            |slot, _| {
                saved_slots.push(slot);
                assert_eq!(slot, 0, "a slot past the deadline must not be saved");
                let e = write_entry(&archive, &late_tokens, 7, Some("late"));
                Ok(Some(CheckpointInfo { id: e.id, n_saved: late_tokens.len(), n_written: e.bytes, save_ms: 0.0 }))
            },
            |line| logs.push(line),
        );
        assert_eq!(saved_slots, vec![0]);
        assert_eq!((out.saved, out.skipped, out.failed), (1, 1, 0));
        assert!(out.deadline_reached, "the skipped slot must mark the deadline");
        assert_eq!(out.late_saves.len(), 1);
        assert!(logs.iter().any(|l| l.contains("slot 1 skipped") && l.contains("deadline 20ms reached")),
                "the later slot's skip was not logged: {logs:?}");
        assert!(logs.iter().any(|l| l.contains("slot 0 save overran")), "the overrun was not logged: {logs:?}");
        let elapsed = start.elapsed();
        let summary = out.summary_line(timeout, elapsed.as_secs_f64() * 1e3);
        eprintln!("SHUTDOWN late-save-then-skip summary={summary}");
        assert!(summary.contains("slot 0 save overran"), "summary missed the overrun: {summary}");
        let (slot, late_elapsed) = out.late_saves[0];
        assert!(late_elapsed >= Duration::from_millis(120), "recorded late elapsed too short: {late_elapsed:?}");
        assert!(late_elapsed <= elapsed, "recorded late elapsed exceeds the shutdown: {late_elapsed:?} > {elapsed:?}");
        let expected_over = late_elapsed.saturating_sub(timeout).as_secs_f64() * 1e3;
        assert!(summary.contains(&format!("slot {slot} save overran by {expected_over:.1} ms")),
                "wrong overrun in summary: {summary}");
        let amount = format!("by {expected_over:.1} ms");
        assert!(logs.iter().any(|l| l.contains("slot 0 save overran") && l.contains(&amount)),
                "wrong overrun in the log: {logs:?}");
        assert!(temp_files(&dir).is_empty(), "the completed save leaked temp files");
        drop(archive);
        let reopened = Archive::open(config).unwrap();
        let handle: ArchiveHandle = Arc::new(Mutex::new(reopened));
        let entries = handle.lock().unwrap().list(None, 0);
        assert_eq!(entries.len(), 2, "{entries:?}");
        let late = entries.iter().find(|e| e.conversation.as_deref() == Some("late")).unwrap().clone();
        let skipped = entries.iter().find(|e| e.conversation.as_deref() == Some("prior")).unwrap().clone();
        assert_eq!(skipped.id, prior.id, "the skipped slot lost its earlier checkpoint");
        assert_recoverable(&handle, &late, &late_tokens, 7, Some("late"));
        assert_recoverable(&handle, &skipped, &prior_tokens, 8, Some("prior"));
        drop(handle);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Synthetic slot source for the production shutdown method: one slot whose save commits a real entry with the
    /// archive's 120 ms injected commit delay. `ShutdownSlots` is the same trait `GpuModel` implements on SIGTERM.
    struct SlowSlots { tokens: usize, saves: usize }

    impl ShutdownSlots for SlowSlots {
        fn slots(&self) -> usize { 1 }
        fn current(&self) -> usize { 0 }
        fn info(&self, slot: usize) -> Option<ShutdownSlotInfo> {
            (slot == 0).then_some(ShutdownSlotInfo { tokens: self.tokens, ineligible: false })
        }
        fn conversation(&self, _slot: usize, _from: &[Option<String>]) -> Option<String> { Some("late".to_string()) }
        fn save(&mut self, archive: &ArchiveHandle, _slot: usize, _target: usize, _conv: Option<&str>)
                -> anyhow::Result<Option<CheckpointInfo>> {
            self.saves += 1;
            let tokens: Vec<u32> = (1..=self.tokens as u32).collect();
            let e = write_entry(archive, &tokens, 7, Some("late"));
            Ok(Some(CheckpointInfo { id: e.id, n_saved: tokens.len(), n_written: e.bytes, save_ms: 0.0 }))
        }
    }

    #[test]
    fn shutdown_path_completes_a_slow_admitted_save_and_prints_the_summary() {
        let dir = std::env::temp_dir().join(format!("strata-shutdown-path-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let config = ArchiveConfig {
            dir: dir.clone(), budget_bytes: 16 << 30, min_tokens: 1, min_delta: 0, versions: 1,
        };
        let archive: ArchiveHandle = Arc::new(Mutex::new(
            Archive::open_with_io_delay(config.clone(), IoDelay { commit_ms: 120, ..IoDelay::ZERO }).unwrap(),
        ));
        let (_, rx) = std::sync::mpsc::channel();
        let serving = Serving {
            rx: Mutex::new(rx), waiting: Arc::new(AtomicUsize::new(0)), stop: on_sigterm(),
            addr: String::new(), allowed_hosts: Vec::new(),
            keys: Arc::new(std::sync::RwLock::new(serve::Keys::default())),
            usage: None, max_tokens: usize::MAX, dir: dir.clone(), model: None, alias: None,
            extra: Default::default(), dl: Default::default(), stats: Default::default(),
            opts: Default::default(), idle: Default::default(), slot_dir: None,
            #[cfg(feature = "cvec")] cvec_on: Arc::new(std::sync::atomic::AtomicBool::new(false)), #[cfg(feature = "cvec")] cvec_meta: Default::default(),
            archive: Some(archive.clone()), spill: None, shutdown_checkpoint: Some(Duration::from_millis(20)), _gc: None,
            asleep: Default::default(), parked: Default::default(), pending: Default::default(), routed: Default::default(),
            base: {
                use clap::Parser;
                let Some(Cmd::Chat { engine, .. }) = Cli::try_parse_from(["rustingstrata", "chat", "--model", "m.gguf"]).unwrap().cmd else { panic!("chat expected") };
                engine
            },
        };
        let mut slots = SlowSlots { tokens: 64, saves: 0 };
        let mut logs = Vec::new();
        let start = Instant::now();
        // The exact method both SIGTERM paths call. No watchdog and no process exit remain in this path: if one were
        // restored, this test process would exit before reaching the assertions and cargo would report it.
        serving.checkpoint_on_shutdown(&mut slots, &[], &[], |line| logs.push(line));
        let elapsed = start.elapsed();
        assert_eq!(slots.saves, 1, "the admitted save did not run to completion");
        assert!(elapsed >= Duration::from_millis(120), "the save was cut short: {elapsed:?}");
        let summary = logs.last().expect("the production path printed no summary").clone();
        eprintln!("SHUTDOWN production-path summary={summary}");
        assert!(summary.contains("saved 1") && summary.contains("deadline reached")
                && summary.contains("slot 0 save overran"), "the summary was not produced: {summary}");
        assert!(logs.iter().any(|l| l.contains("slot 0 save overran")), "no per-slot overrun log: {logs:?}");
        assert!(temp_files(&dir).is_empty(), "the completed save leaked temp files");
        drop(serving);
        let reopened = Archive::open(config).unwrap();
        let entries = reopened.list(None, 0);
        assert_eq!(entries.len(), 1, "{entries:?}");
        let handle: ArchiveHandle = Arc::new(Mutex::new(reopened));
        let tokens: Vec<u32> = (1..=64).collect();
        assert_recoverable(&handle, &entries[0], &tokens, 7, Some("late"));
        drop(handle);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn shutdown_failed_late_save_reports_overrun_and_leaves_archive_recoverable() {
        let dir = std::env::temp_dir().join(format!("strata-shutdown-deadline-failed-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let config = ArchiveConfig {
            dir: dir.clone(), budget_bytes: 16 << 30, min_tokens: 1, min_delta: 0, versions: 1,
        };
        // The state write takes 120 ms inside the archive lock; finish() then fails because that state file is gone.
        let archive: ArchiveHandle = Arc::new(Mutex::new(
            Archive::open_with_io_delay(config.clone(), IoDelay { state_ms: 120, ..IoDelay::ZERO }).unwrap(),
        ));
        let prior_tokens: Vec<u32> = (301..=364).collect();
        let prior = write_entry(&archive, &prior_tokens, 8, Some("prior"));
        let failing_tokens: Vec<u32> = (401..=464).collect();
        let timeout = Duration::from_millis(20);
        let start = Instant::now();
        let mut logs = Vec::new();
        let mut saved_slots = Vec::new();
        let out = run_shutdown_checkpoint(
            &[0], timeout, start,
            |_| Some(ShutdownSlotInfo { tokens: failing_tokens.len(), ineligible: false }),
            |slot, _| {
                saved_slots.push(slot);
                let mut a = archive.lock().unwrap();
                let mut save = a.begin_segmented_conv(
                    &failing_tokens, 7, Some("failing"), 0x5151_0000_0000_0042, 0, "shutdown-deadline-test",
                ).unwrap();
                let mut parent = save.parent().map(str::to_string);
                for chunk in failing_tokens.chunks(4) {
                    let payload: Vec<u8> = chunk.iter().flat_map(|t| t.to_le_bytes()).collect();
                    parent = Some(a.put_segment(&mut save, parent.as_deref(), chunk, &payload).unwrap());
                }
                a.put_state(&mut save, &failing_tokens, b"test-recurrent-payload").unwrap();
                let id = save.id().to_string();
                std::fs::remove_file(dir.join(&id[..2]).join(format!("{id}.state"))).unwrap();
                Err(a.finish_segmented(&mut save).unwrap_err())
            },
            |line| logs.push(line),
        );
        let elapsed = start.elapsed();
        assert!(elapsed >= Duration::from_millis(120), "the admitted save was not actually slow: {elapsed:?}");
        assert_eq!(saved_slots, vec![0]);
        assert_eq!((out.saved, out.skipped, out.failed), (0, 0, 1), "the late failure must be counted as failed, not saved");
        assert!(out.deadline_reached, "a failed late save must still mark the deadline");
        assert_eq!(out.late_saves.len(), 1, "the failed save's overrun was not recorded: {out:?}");
        assert_eq!(out.late_saves[0].0, 0);
        assert!(out.late_saves[0].1 >= timeout);
        let summary = out.summary_line(timeout, elapsed.as_secs_f64() * 1e3);
        eprintln!("SHUTDOWN failed-late-save summary={summary}");
        assert!(summary.contains("failed 1"), "the failure is missing from the summary: {summary}");
        assert!(summary.contains("deadline reached") && summary.contains("slot 0 save overran"),
                "the failed overrun is missing from the summary: {summary}");
        assert!(logs.iter().any(|l| l.contains("slot 0:") && l.contains("No such file")),
                "the save error was not logged: {logs:?}");
        assert!(logs.iter().any(|l| l.contains("slot 0 save overran")), "the overrun was not logged: {logs:?}");
        // The reported milliseconds must equal elapsed - deadline, not just contain an overrun substring.
        let (slot, late_elapsed) = out.late_saves[0];
        assert!(late_elapsed >= Duration::from_millis(120), "recorded late elapsed too short: {late_elapsed:?}");
        assert!(late_elapsed <= elapsed, "recorded late elapsed exceeds the shutdown: {late_elapsed:?} > {elapsed:?}");
        let expected_over = late_elapsed.saturating_sub(timeout).as_secs_f64() * 1e3;
        let pinned = format!("slot {slot} save overran by {expected_over:.1} ms");
        let amount = format!("by {expected_over:.1} ms");
        assert!(summary.contains(&pinned), "wrong overrun in summary: {summary}");
        assert!(logs.iter().any(|l| l.contains("slot 0 save overran") && l.contains(&amount)),
                "wrong overrun in the log: {logs:?}");
        assert!(temp_files(&dir).is_empty(), "the aborted save leaked temp files");
        drop(archive);
        let reopened = Archive::open(config).unwrap();
        let handle: ArchiveHandle = Arc::new(Mutex::new(reopened));
        let entries = handle.lock().unwrap().list(None, 0);
        assert_eq!(entries.len(), 1, "the failed save published an entry: {entries:?}");
        assert_eq!(entries[0].id, prior.id);
        assert_recoverable(&handle, &entries[0], &prior_tokens, 8, Some("prior"));
        drop(handle);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn checkpoint_order_is_most_recently_used_first() {
        // Higher last-freed ticks are more recent; equal ticks keep the lower slot first.
        assert_eq!(shutdown_checkpoint_order(4, &[5, 9, 1, 9]), vec![1, 3, 0, 2]);
        // The single-slot path passes no ticks: slot order is the natural order.
        assert_eq!(shutdown_checkpoint_order(3, &[]), vec![0, 1, 2]);
        assert!(shutdown_checkpoint_order(0, &[]).is_empty());
    }

    #[test]
    fn deadline_is_spent_once_the_timeout_passes() {
        let now = Instant::now();
        assert!(shutdown_budget(now, Duration::from_secs(30)).is_some());
        assert!(shutdown_budget(now - Duration::from_secs(31), Duration::from_secs(30)).is_none());
        // Exactly at the deadline counts as spent: the next slot is skipped.
        assert!(shutdown_budget(now - Duration::from_millis(5), Duration::from_millis(5)).is_none());
    }
}

#[cfg(test)]
mod archive_restore_tests {
    use super::*;
    use rusting_strata::slot_archive::{self, Archive, ArchiveConfig};

    /// A format-2 async setup must validate exactly one plan, shared by the model bridge and the reader. On the
    /// two-call setup this counts 2; with one returned plan it counts 1.
    #[test]
    fn async_setup_builds_one_plan() {
        let dir = std::env::temp_dir().join(format!("strata-restore-plan-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut archive = Archive::open(ArchiveConfig {
            dir: dir.clone(),
            budget_bytes: 64 << 30,
            min_tokens: 1,
            min_delta: 0,
            versions: 1,
        })
        .unwrap();
        let tokens: Vec<u32> = (1..=16).collect();
        let owner = 7u64;
        let fingerprint = 0x5151_0000_0000_0042u64;
        let mut save = archive
            .begin_segmented_conv(&tokens, owner, Some("conv"), fingerprint, 0, "test")
            .unwrap();
        let mut parent = save.parent().map(str::to_string);
        for chunk in tokens.chunks(4) {
            let payload: Vec<u8> = chunk.iter().flat_map(|t| t.to_le_bytes()).collect();
            parent = Some(archive.put_segment(&mut save, parent.as_deref(), chunk, &payload).unwrap());
        }
        archive.put_state(&mut save, &tokens, b"test-recurrent-payload").unwrap();
        let entry = archive.finish_segmented(&mut save).unwrap();
        let archive: ArchiveHandle = Arc::new(std::sync::Mutex::new(archive));
        let lease = archive.lock().unwrap().lease(&entry.id).unwrap();

        slot_archive::reset_segmented_plan_build_count();
        let (plan, source, reader) = setup_async_segmented_restore(&archive, &entry, lease).unwrap();
        assert_eq!(
            slot_archive::segmented_plan_build_count(),
            1,
            "one validated plan must serve both the model bridge and the reader"
        );
        assert_eq!(plan.tokens, tokens);
        assert_eq!(plan.owner, owner);
        assert_eq!(plan.conversation.as_deref(), Some("conv"));
        drop(source);
        reader.join().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod archive_admission_tests {
    use super::*;
    use rusting_strata::slot_archive::{disk_hit_beats_resident, resident_reusable_prefix};
    use rusting_strata::backend::{Backend, Buf, GpuTensor};
    use rusting_strata::rope::RopeParams;
    use std::sync::atomic::Ordering;

    /// Minimal CPU-only backend for deterministic admission/restore regressions without a GPU. Buffers carry no
    /// payload; all kernel calls succeed and device reads return zeroed bytes, which is enough to exercise the
    /// token/capacity/archive/lease state machines.
    struct TestBackend { next_addr: std::sync::atomic::AtomicU64 }

    impl TestBackend {
        fn new() -> Box<dyn Backend> {
            Box::new(Self { next_addr: std::sync::atomic::AtomicU64::new(0x1000) })
        }
    }

    impl Backend for TestBackend {
        fn name(&self) -> &'static str { "stub" }
        fn device(&self) -> String { "stub".into() }
        fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> {
            let len = bytes.max(1);
            let addr = self.next_addr.fetch_add((len as u64).next_multiple_of(256), Ordering::Relaxed);
            Ok(Buf::new(addr, len, ()))
        }
        fn htod(&self, _src: &[u8], _dst: &Buf, _off: usize) -> anyhow::Result<()> { Ok(()) }
        fn dtoh(&self, _src: &Buf, _off: usize, dst: &mut [u8]) -> anyhow::Result<()> { dst.fill(0); Ok(()) }
        fn dtod(&self, src: &Buf, src_off: usize, dst: &Buf, dst_off: usize, bytes: usize) -> anyhow::Result<()> {
            anyhow::ensure!(bytes > 0, "dtod: zero bytes");
            anyhow::ensure!(src_off + bytes <= src.len() && dst_off + bytes <= dst.len(), "dtod: {bytes} bytes out of range");
            Ok(())
        }
        fn memset(&self, _dst: &Buf) -> anyhow::Result<()> { Ok(()) }
        fn mem_info(&self) -> anyhow::Result<(usize, usize)> { Ok((4 << 30, 8 << 30)) }
        fn growth_driver_free(&self) -> anyhow::Result<Option<usize>> { Ok(Some(4 << 30)) }
        fn sync(&self) -> anyhow::Result<()> { Ok(()) }
        fn graph(&self, _key: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
        fn host_mailbox(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)> {
            let mut v = vec![0u32; words.max(1)].into_boxed_slice();
            let ptr = v.as_mut_ptr();
            let addr = self.next_addr.fetch_add(((words.max(1) * 4) as u64).next_multiple_of(256), Ordering::Relaxed);
            Ok((Buf::new(addr, words.max(1) * 4, v), ptr))
        }
        fn kv_words(&self, n: usize, _hd: usize) -> usize { n }
        fn kv_rows(&self) -> bool { true }
        fn rms_norm_rope_qk_rows_with_params(&self, _q: u64, _qs: usize, _qw: u64, _qo: u64, _nh: usize, _k: u64, _kw: u64, _ko: u64, _nkv: usize, _hd: usize, _eps: f32, _nr: usize, _step: u64, _rope: &RopeParams, _v: u64, _kvt: u64, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn attn_rows(&self, _q: u64, _qg: u64, _out: u64, _part: u64, _step: u64, _nh: usize, _nkv: usize, _hd: usize, _scale: f32, _nt: usize, _sink: u64, _win: usize, _kvt: u64, _splits: usize) -> anyhow::Result<()> { Ok(()) }
        fn gemm(&self, _ty: GgmlType, _r: usize, _c: usize, _t: u64, _nt: usize, _x: u64, _xs: usize, _nx: usize, _xr: u64, _y: u64, _ys: usize, _act: i32) -> anyhow::Result<()> { Ok(()) }
        fn int8_gemm(&self, _ty: GgmlType) -> bool { false }
        fn gemm_dense(&self, _w: &GpuTensor, n: usize, _x: u64, _xs: usize, _y: u64, _ys: usize, _act: i32) -> anyhow::Result<()> {
            anyhow::ensure!(n > 0, "launch gemm_dense: zero rows");
            Ok(())
        }
        fn gemv(&self, _w: &GpuTensor, _x: u64, _y: u64) -> anyhow::Result<()> { Ok(()) }
        fn gemvn(&self, _w: &GpuTensor, _x: u64, _xs: usize, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn gemvq(&self, _w: &GpuTensor, _x: u64, _xs: usize, _xq: u64, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn moe_gemv(&self, _ty: GgmlType, _r: usize, _c: usize, _w: u64, _s: usize, _ids: u64, _k: usize, _x: u64, _xs: usize, _xg: usize, _y: u64, _pair: Option<(i64, i64)>, _xq: u64) -> anyhow::Result<()> { Ok(()) }
        fn dequant(&self, _w: &GpuTensor, _r: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
        fn quant_xq(&self, _x: u64, _xs: usize, _n: usize, _nt: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm(&self, _x: u64, _xs: usize, _w: u64, _out: u64, _os: usize, _n: usize, r: usize, _eps: f32) -> anyhow::Result<()> {
            anyhow::ensure!(r > 0, "launch rms_norm: zero rows");
            Ok(())
        }
        fn rms_norm_q(&self, _x: u64, _xs: usize, _w: u64, _out: u64, _os: usize, _n: usize, r: usize, _eps: f32, _xq: u64, _res: u64) -> anyhow::Result<()> {
            anyhow::ensure!(r > 0, "launch rms_norm: zero rows");
            Ok(())
        }
        fn hc_silu(&self, _x: u64, _sc: f32, n: usize) -> anyhow::Result<()> { anyhow::ensure!(n > 0, "launch hc_silu: zero elements"); Ok(()) }
        fn hc_mix(&self, _xn: u64, _g: u64, _out: u64, _n: usize, _hc: usize, nt: usize) -> anyhow::Result<()> { anyhow::ensure!(nt > 0, "launch hc_mix: zero rows"); Ok(()) }
        fn hc_write(&self, _r: u64, _out: u64, _inj: u64, _n: usize, _hc: usize, nt: usize, _clear: bool) -> anyhow::Result<()> { anyhow::ensure!(nt > 0, "launch hc_write: zero rows"); Ok(()) }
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
        fn attn_prefill_m(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _out: u64, _step: u64, _t: usize, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _qm: u64, _mw: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { Ok(()) }
        fn moe_combine_seq(&self, _x: u64, _ye: u64, _wts: u64, _inv: u64, _k: usize, _sh: u64, _sg: u64, _n: usize, _t: usize) -> anyhow::Result<()> { Ok(()) }
        fn norm_gate(&self, _o: u64, _w: u64, _z: u64, _n: usize, _h: usize, _eps: f32) -> anyhow::Result<()> { Ok(()) }
        fn kv_store(&self, _k: u64, _v: u64, _kc: u64, _vc: u64, _n: usize, _t: usize, _step: u64, _hd: usize) -> anyhow::Result<()> { Ok(()) }
        fn attn_decode_gq(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _out: u64, _part: u64, _step: u64, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _gq: i32, _nt: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { Ok(()) }
        fn router_topk(&self, _p: u64, _n: usize, _k: usize, _es: f32, _ids: u64, _wts: u64, _t: usize, _sig: bool) -> anyhow::Result<()> { Ok(()) }
        fn moe_route(&self, _p: u64, _n: usize, _k: usize, _es: f32, _tbl: u64, _ids: u64, _wts: u64, _sl: u64, _wh: u64, _h: u64, _mb: u64, _nh: usize, _ho: usize, _step: u64, _t: usize, _pid: u64, _sig: bool, _hid: u64, _hmin: i32) -> anyhow::Result<()> { Ok(()) }
        fn moe_combine(&self, _x: u64, _ye: u64, _w: u64, _k: usize, _sh: u64, _sg: u64, _mb: u64, _yo: usize, _step: u64, _sl: u64, _n: usize, _t: usize) -> anyhow::Result<()> { Ok(()) }
    }

    struct TempGguf(PathBuf);
    impl Drop for TempGguf {
        fn drop(&mut self) { let _ = std::fs::remove_file(&self.0); }
    }

    /// Tiny dense qwen3 GGUF (1 block, 64 wide, vocab 16) for CPU-only model-state regressions.
    fn write_tiny_qwen3_gguf(tag: &str) -> TempGguf {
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
            hdr.extend(0u32.to_le_bytes());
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
        let path = std::env::temp_dir().join(format!("strata_admission_{tag}_{}.gguf", std::process::id()));
        std::fs::write(&path, &gg).unwrap();
        TempGguf(path)
    }

    #[test]
    fn disk_hit_beats_longer_diverged_live_history() {
        // The resident history is 12 tokens and sits at its end, but the new prompt shares only 4 of them.
        // An exact 8-token disk prefix must beat that 4-token reusable prefix. The old full-length score (12)
        // suppressed the hit; both admission paths now use the same shared rule.
        let ram = resident_reusable_prefix(0, 4, 12, true);
        assert_eq!(ram, 4, "a divergent resident history only offers its matching prefix");
        assert!(disk_hit_beats_resident(ram, 8, 16));
        // The parallel path scores the same facts the same way before choosing a restore target.
        let ram_parallel = resident_reusable_prefix(0, 4, 12, true);
        assert!(disk_hit_beats_resident(ram_parallel, 8, 16));
    }

    #[test]
    fn disk_hit_wins_when_live_tail_is_not_rewindable() {
        // A recurrent/ring model can offer no live prefix when the tail cannot be rewound. The raw 12-token
        // history must not stand in for that zero-token match.
        let ram = resident_reusable_prefix(0, 0, 12, true);
        assert_eq!(ram, 0);
        assert!(disk_hit_beats_resident(ram, 8, 16));
    }

    #[test]
    fn equal_length_hit_keeps_ram() {
        // Ties prefer RAM, even when the resident history is longer than the matched live prefix.
        let ram = resident_reusable_prefix(0, 8, 12, true);
        assert_eq!(ram, 8);
        assert!(!disk_hit_beats_resident(ram, 8, 16));
        // A hit longer than `keep` is refused regardless of the resident score.
        assert!(!disk_hit_beats_resident(0, 9, 8));
    }

    fn idle_base() -> crate::VictimState {
        crate::VictimState {
            above_floor: true, coherent: true, empty: false, l2_ready: true, l3_ready: false, shifted: false,
            ..Default::default()
        }
    }

    #[test]
    fn idle_victim_predicate_table_is_fail_closed() {
        use crate::idle_victim_ok;
        let cases: Vec<(&str, crate::VictimState, bool)> = vec![
            ("safe saved idle non-empty victim", idle_base(), true),
            ("empty idle victim needs no L2 copy", crate::VictimState { empty: true, l2_ready: false, ..idle_base() }, true),
            ("target is never a victim", crate::VictimState { target: true, ..idle_base() }, false),
            ("admitted in this batch", crate::VictimState { admitted: true, ..idle_base() }, false),
            ("held slot", crate::VictimState { held: true, ..idle_base() }, false),
            ("prefilling slot", crate::VictimState { prefill: true, ..idle_base() }, false),
            ("pinned restore target", crate::VictimState { pinned: true, ..idle_base() }, false),
            ("queued step/spec work", crate::VictimState { queued: true, ..idle_base() }, false),
            ("model active/protected slot", crate::VictimState { active: true, ..idle_base() }, false),
            ("pending KV request/quota overlap", crate::VictimState { pending: true, ..idle_base() }, false),
            ("at the one-row floor", crate::VictimState { above_floor: false, ..idle_base() }, false),
            ("incoherent published buffers", crate::VictimState { coherent: false, ..idle_base() }, false),
            ("invalid after failed resize", crate::VictimState { invalid: true, ..idle_base() }, false),
            ("shifted or windowed state", crate::VictimState { shifted: true, ..idle_base() }, false),
            ("non-empty with L2 miss/spill only", crate::VictimState { l2_ready: false, l3_ready: false, ..idle_base() }, false),
            ("archive-restore exact L3 lease without L2", crate::VictimState { l2_ready: false, l3_ready: true, ..idle_base() }, true),
        ];
        for (name, state, want) in cases {
            assert_eq!(idle_victim_ok(&state), want, "case {name}: {state:?}");
        }
    }

    /// Only the automatic archive-restore path may satisfy a non-empty victim's backup requirement with an exact L3
    /// lease (`l3_ready` is set only there); normal admission stays L2-only, and active/held/pinned/queued/
    /// overlapping/shifted victims still fail closed even with an L3 proof.
    #[test]
    fn restore_l3_backup_is_archive_restore_only_and_protections_still_block() {
        use crate::{idle_victim_ok, restore_blocked};
        let l3 = crate::VictimState { l2_ready: false, l3_ready: true, ..idle_base() };
        assert!(idle_victim_ok(&l3), "an exact L3 proof may satisfy an idle non-empty archive-restore victim");
        assert!(!idle_victim_ok(&crate::VictimState { l3_ready: false, ..l3 }),
            "the normal L2-only admission path must reject the same L3-only state");
        let blocked_cases: Vec<(&str, crate::VictimState)> = vec![
            ("active", crate::VictimState { active: true, ..l3 }),
            ("held", crate::VictimState { held: true, ..l3 }),
            ("pinned", crate::VictimState { pinned: true, ..l3 }),
            ("queued", crate::VictimState { queued: true, ..l3 }),
            ("pending/overlapping claim", crate::VictimState { pending: true, ..l3 }),
            ("admitted", crate::VictimState { admitted: true, ..l3 }),
            ("prefilling", crate::VictimState { prefill: true, ..l3 }),
            ("target", crate::VictimState { target: true, ..l3 }),
            ("shifted/windowed", crate::VictimState { shifted: true, ..l3 }),
            ("one-row floor", crate::VictimState { above_floor: false, ..l3 }),
            ("incoherent", crate::VictimState { coherent: false, ..l3 }),
            ("invalid", crate::VictimState { invalid: true, ..l3 }),
        ];
        for (name, state) in &blocked_cases {
            assert!(!idle_victim_ok(state), "case {name} must still block with an L3 lease: {state:?}");
        }
        // The restore plan uses the same fail-closed `restore_blocked` gate over the L3-aware eligibility closure:
        // target slot 0 needs no victim proof, while any protected/unsaved victim blocks the whole plan.
        assert!(!restore_blocked(Some(&[0]), 0, |v| v == 0 && idle_victim_ok(&l3)),
            "the target is not a victim");
        assert!(!restore_blocked(Some(&[1]), 0, |v| v == 1 && idle_victim_ok(&l3)),
            "an idle L3-backed victim is allowed on the restore path");
        assert!(restore_blocked(Some(&[1]), 0, |v| v == 1 && idle_victim_ok(&crate::VictimState { active: true, ..l3 })),
            "an active protected victim still blocks the plan");
        for (name, state) in &blocked_cases {
            assert!(restore_blocked(Some(&[1]), 0, |_| idle_victim_ok(state)),
                "a protected or shifted L3-backed victim must block the restore plan: {name}");
        }
    }

    /// Wait on the bounded spill queue's condition variable until at least one completion result is available
    /// (used by the deterministic oversized `handle: None` S5c preservation test; no timed sleeps).
    fn wait_spill_result(q: &super::SpillQueue) {
        let deadline = Instant::now() + Duration::from_secs(20);
        let mut st = q.inner.state.lock().unwrap_or_else(|p| p.into_inner());
        while st.results.is_empty() {
            let left = deadline.saturating_duration_since(Instant::now());
            assert!(!left.is_zero(), "timed out waiting for the spill completion");
            let (next, _) = q.inner.cv.wait_timeout(st, left).unwrap_or_else(|p| p.into_inner());
            st = next;
        }
    }

    /// Issue #234 oversized L3 path: an over-cap image-source snapshot is submitted as a bounded S5c job with
    /// `handle: None` associated with only its exact `{Scope, tokens, fingerprint, rope=0}` metadata. Before the
    /// durable commit the exact lookup misses and no proof exists; after commit the bounded preservation record is
    /// committed, the first matching return admission leases the exact entry through `lookup_exact_leased_conv`,
    /// and the existing async restore + exact `kv_plan`/`kv_apply_archive_restore_plan` seam consumes that lease
    /// through the reader join and cleanup. A wrong completion id is ignored, and failure/cancel, queue-full and
    /// scope/prefix mismatches release metadata/lease and remain misses (fail closed). The existing archive checks
    /// cover foreign scope/fingerprint/token/non-zero-rope/corruption/uncommitted entries underneath the same
    /// exact lookup.
    #[test]
    fn image_source_preservation_oversized_s5c_commit_lease_restore_and_failures() {
        use rusting_strata::gpu_model::{GpuModel, ParkedSpillJob, ParkedSpillSink, SpillCompletion};
        use rusting_strata::slot_archive::{Archive, ArchiveConfig, RESERVE_BYTES};
        use std::sync::{Arc, Barrier, Mutex};
        use std::sync::atomic::{AtomicU64, Ordering as Ord};

        let path = write_tiny_qwen3_gguf("image_oversized_s5c");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let owner = 7u64;
        let a: Vec<u32> = (0..700).map(|i| 1 + ((i * 7 + 3) % 15) as u32).collect();
        let ka = 699usize;
        let dir = std::env::temp_dir().join(format!("strata-image-s5c-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let archive: ArchiveHandle = Arc::new(Mutex::new(Archive::open(ArchiveConfig {
            dir: dir.clone(), budget_bytes: RESERVE_BYTES + (32 << 20), min_tokens: 1, min_delta: 0, versions: 1,
        }).unwrap()));

        // --- Success path: paused worker proves nothing is committed or usable before the durable spill commit.
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let hook = {
            let (e, r) = (entered.clone(), release.clone());
            Arc::new(move || { e.wait(); r.wait(); }) as Arc<dyn Fn() + Send + Sync>
        };
        let q = super::SpillQueue::start_with_hooks(archive.clone(), 4, 1 << 20, Some(hook), None);
        let mut gm = GpuModel::load_slots_kv(&m, TestBackend::new(), 2048, 4, 0, 2, true).unwrap();
        gm.cache_ram = 1; // any snapshot is over-cap: the L2 path is unavailable
        gm.owner = owner;
        gm.conversation = None;
        gm.use_slot(0);
        gm.prefill_cached(&a, 0, ka).unwrap();
        let saved = gm.slot_saved(0).0.to_vec();
        let fp = gm.slot_fingerprint();
        assert_eq!(saved, a[..ka]);
        gm.set_parked_spill_sink(Some(q.clone() as Arc<dyn ParkedSpillSink>));
        assert_eq!(gm.preserve_image_source(0).unwrap(), true, "oversized state queues an S5c preservation job");
        assert_eq!(gm.parked_cache_snapshot().entries, 0, "nothing enters the L2 pool over cache_ram");
        entered.wait(); // worker popped the handle-less job and is paused before starting the writer
        assert_eq!(q.outstanding().0, 1, "one bounded queue credit is charged for the uncommitted job");
        assert_eq!(gm.image_preservation_count(), 1);
        assert!(gm.image_preservation_pending_for(owner, None, &a, ka), "matching return chat must be deferred");
        assert!(!gm.image_preservation_pending_for(owner + 1, None, &a, ka), "foreign owner is not a match");
        assert!(!gm.image_preservation_pending_for(owner, Some("conv"), &a, ka), "foreign conversation is not a match");
        assert!(gm.take_image_preservation_restore(owner, None, &a, ka).is_none(),
            "a pending job is never a preservation proof");
        assert!(archive.lock().unwrap().lookup_exact_leased_conv(owner, None, &saved, fp).unwrap().is_none(),
            "exact lookup must miss before the durable spill commit");
        // Simulate the image reset dropping the slot's saved boundary while the spill is still pending.
        gm.use_slot(0);
        gm.reset().unwrap();
        assert!(gm.slot_tokens(0).is_empty());

        release.wait(); // let the writer commit the exact format-2 spill entry
        wait_spill_result(&q);
        gm.poll_spill_completions();
        assert_eq!(q.outstanding(), (0, 0, 0, 0), "completion polling releases queue credit");
        assert_eq!(gm.image_preservation_count(), 1, "completion is associated with the exact bounded record");
        assert!(!gm.image_preservation_pending_for(owner, None, &a, ka));
        {
            let ar = archive.lock().unwrap();
            let entries = ar.list(None, 0);
            assert_eq!(entries.len(), 1, "one committed exact entry: {entries:?}");
            assert_eq!((entries[0].format, entries[0].n_tokens, entries[0].owner, entries[0].fingerprint),
                (2, ka, owner, fp));
            assert_eq!(entries[0].conversation, None);
            assert_eq!(ar.leases(&entries[0].id), 0, "no lease exists before the return admission");
        }
        // First matching return admission: exact lookup leases the committed entry; the record is consumed.
        let (entry, lease) = preserved_archive_hit(&archive, &mut gm, owner, None, &a, ka)
            .expect("committed preservation must lease the exact entry on the first matching admission");
        assert_eq!(gm.image_preservation_count(), 0, "matching admission consumes the bounded record");
        assert_eq!(entry.n_tokens, ka);
        assert_eq!(entry.owner, owner);
        assert_eq!(entry.fingerprint, fp);
        assert!(lease.is_live());
        assert_eq!(archive.lock().unwrap().leases(&entry.id), 1, "the lease protects the entry during restore");
        // Existing exact restore + exact plan seam; the lease stays live through reader join and cleanup.
        let plan = gm.kv_admit_request(0, entry.n_tokens).unwrap();
        assert_eq!(plan.victims.len(), 0);
        gm.kv_apply_archive_restore_plan(0, &plan, &[]).unwrap();
        let restored = archive_restore(&archive, &mut gm, 0, &entry, lease, &mut |_| Ok(()))
            .unwrap_or_else(|e| panic!("exact preservation restore failed: {e:#}"));
        assert_eq!(restored, ka);
        assert_eq!(archive.lock().unwrap().leases(&entry.id), 0, "restore joins the reader and releases the lease");
        assert_eq!(gm.slot_tokens(0), &saved[..]);
        assert!(!gm.kv_slot_invalid_flag(0));
        assert!(gm.kv_slot_capacity_coherent(0));
        let mut cont = a.clone();
        cont.extend_from_slice(&[1, 2, 3]);
        gm.use_slot(0);
        gm.owner = owner;
        gm.conversation = None;
        let (logits, reused) = gm.prefill_cached(&cont, 0, ka).unwrap();
        assert!(logits.iter().all(|x| x.is_finite()));
        assert_eq!(reused, ka, "the restored exact prefix is reused as cached tokens");
        assert!(!gm.kv_slot_has_pending_request(0), "completion clears the request reservation");
        if let Some(d) = gm.kv_quota_diagnostics() {
            assert_eq!(d["reserved_bytes"].as_u64(), Some(0));
            assert_eq!(d["inflight_bytes"].as_u64(), Some(0));
        }
        drop(gm);
        q.stop_and_join();

        // --- Failure/cancel/mismatch path with a controllable bounded sink (no disk writer needed).
        struct ControlledSink {
            next: AtomicU64,
            deny: std::sync::atomic::AtomicBool,
            jobs: Mutex<Vec<(u64, Option<usize>, usize)>>,
            reservations: Mutex<std::collections::BTreeMap<u64, usize>>,
            completions: Mutex<Vec<SpillCompletion>>,
        }
        impl ControlledSink {
            fn new() -> Arc<Self> {
                Arc::new(Self {
                    next: AtomicU64::new(0), deny: std::sync::atomic::AtomicBool::new(false),
                    jobs: Mutex::new(Vec::new()),
                    reservations: Mutex::new(std::collections::BTreeMap::new()),
                    completions: Mutex::new(Vec::new()),
                })
            }
            fn complete(&self, job_id: u64, ok: bool, error: Option<&str>) {
                self.completions.lock().unwrap().push(SpillCompletion {
                    job_id, handle: None, ok, error: error.map(str::to_string),
                });
            }
        }
        impl ParkedSpillSink for ControlledSink {
            fn accepting(&self) -> bool { true }
            fn reserve(&self, bytes: usize) -> Option<u64> {
                if self.deny.load(Ord::Relaxed) { return None; }
                let id = self.next.fetch_add(1, Ord::Relaxed) + 1;
                self.reservations.lock().unwrap().insert(id, bytes);
                Some(id)
            }
            fn release(&self, reservation: u64) { self.reservations.lock().unwrap().remove(&reservation); }
            fn try_submit(&self, job: ParkedSpillJob, reservation: u64) -> bool {
                if self.reservations.lock().unwrap().remove(&reservation).is_none() { return false; }
                self.jobs.lock().unwrap().push((reservation, job.handle(), job.bytes()));
                true
            }
            fn poll_completions(&self) -> Vec<SpillCompletion> {
                std::mem::take(&mut *self.completions.lock().unwrap())
            }
        }
        let sink = ControlledSink::new();
        let mut gm2 = GpuModel::load_slots_kv(&m, TestBackend::new(), 2048, 4, 0, 2, true).unwrap();
        gm2.cache_ram = 1;
        gm2.owner = owner;
        gm2.conversation = None;
        gm2.use_slot(0);
        gm2.prefill_cached(&a, 0, ka).unwrap();
        gm2.set_parked_spill_sink(Some(sink.clone() as Arc<dyn ParkedSpillSink>));
        assert!(gm2.preserve_image_source(0).unwrap());
        let (job_id, handle, _) = *sink.jobs.lock().unwrap().first().expect("oversized job submitted");
        assert_eq!(handle, None, "the over-cap S5c job carries no L1 handle");
        assert_eq!(gm2.image_preservation_count(), 1);
        // A mismatched completion id does not consume or alter the bounded record.
        sink.complete(job_id + 999, true, None);
        gm2.poll_spill_completions();
        assert_eq!(gm2.image_preservation_count(), 1);
        assert!(gm2.image_preservation_pending_for(owner, None, &a, ka));
        // The matching job fails or is cancelled: metadata is dropped and the state remains a miss.
        sink.complete(job_id, false, Some("spill cancelled at shutdown"));
        gm2.poll_spill_completions();
        assert_eq!(gm2.image_preservation_count(), 0, "failed/cancelled completion releases metadata");
        assert!(!gm2.image_preservation_pending_for(owner, None, &a, ka));
        assert!(gm2.take_image_preservation_restore(owner, None, &a, ka).is_none());
        assert!(sink.reservations.lock().unwrap().is_empty());
        assert!(archive.lock().unwrap().lookup_exact_leased_conv(owner, None, &saved, fp).unwrap().is_none()
            || archive.lock().unwrap().list(None, 0).len() == 1, "nothing new is claimed for the uncached model");
        // Queue-full before any copy: no record is invented and no credit stays charged.
        sink.deny.store(true, Ord::Relaxed);
        assert_eq!(gm2.preserve_image_source(0).unwrap(), false);
        assert_eq!(gm2.image_preservation_count(), 0);
        assert!(sink.reservations.lock().unwrap().is_empty());

        // --- Committed exact L3 lease captured before the image reset; mismatched queries leave it intact and the
        // matching transfer releases it; drop releases the rest (shutdown/supersession).
        let mut gm3 = GpuModel::load_slots_kv(&m, TestBackend::new(), 2048, 4, 0, 2, true).unwrap();
        gm3.cache_ram = 0; // no L2 copy: only the committed exact L3 entry can preserve the boundary
        gm3.owner = owner;
        gm3.conversation = None;
        gm3.use_slot(0);
        gm3.prefill_cached(&a, 0, ka).unwrap();
        gm3.set_parked_spill_sink(Some(q.clone() as Arc<dyn ParkedSpillSink>));
        assert_eq!(gm3.preserve_image_source(0).unwrap(), true, "committed exact L3 entry is leased before reset");
        assert_eq!(gm3.image_preservation_count(), 1);
        assert_eq!(archive.lock().unwrap().leases(&entry.id), 1, "the bounded record holds a live lease");
        let changed = {
            let mut t = a.clone();
            t[0] = 15;
            t
        };
        assert!(gm3.take_image_preservation_restore(owner + 1, None, &a, ka).is_none(), "foreign owner misses");
        assert!(gm3.take_image_preservation_restore(owner, Some("conv"), &a, ka).is_none(), "foreign conversation misses");
        assert!(gm3.take_image_preservation_restore(owner, None, &changed, ka).is_none(), "wrong token prefix misses");
        assert!(gm3.take_image_preservation_restore(owner, None, &a, ka - 1).is_none(), "short keep misses");
        assert_eq!(gm3.image_preservation_count(), 1, "mismatched queries leave the record intact");
        assert_eq!(archive.lock().unwrap().leases(&entry.id), 1, "mismatched queries leave the lease live");
        match gm3.take_image_preservation_restore(owner, None, &a, ka).expect("matching lease transfer") {
            ImagePreservationRestore::Leased(e, l) => {
                assert_eq!(e.id, entry.id);
                assert!(l.is_live());
            }
            _ => panic!("a pre-reset committed lease must transfer directly"),
        }
        assert_eq!(gm3.image_preservation_count(), 0);
        assert_eq!(archive.lock().unwrap().leases(&entry.id), 0, "transferring the lease out of the record releases it on drop");
        // A shifted (non-zero rope) boundary is never preserved, and an uncommitted spill reservation is not a hit.
        let mut gm4 = GpuModel::load_slots_kv(&m, TestBackend::new(), 2048, 4, 0, 2, true).unwrap();
        gm4.cache_ram = 0;
        gm4.owner = owner;
        gm4.conversation = None;
        gm4.use_slot(0);
        gm4.prefill_cached(&a, 0, ka).unwrap();
        gm4.rope_offset = 3;
        gm4.set_parked_spill_sink(Some(q.clone() as Arc<dyn ParkedSpillSink>));
        assert_eq!(gm4.preserve_image_source(0).unwrap(), false, "a shifted saved boundary is not preservable");
        assert_eq!(gm4.image_preservation_count(), 0);
        assert_eq!(archive.lock().unwrap().leases(&entry.id), 0);
        // Shutdown/drop releases any still-recorded lease.
        gm4.rope_offset = 0;
        assert!(gm4.preserve_image_source(0).unwrap());
        assert_eq!(archive.lock().unwrap().leases(&entry.id), 1);
        drop(gm4);
        assert_eq!(archive.lock().unwrap().leases(&entry.id), 0, "dropping the model releases the preserved lease");
        drop(gm3);
        drop(gm2);
        q.stop_and_join();
        drop(archive);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Deterministic two-context A→B→A regression matching the production symptom: same API-key owner, no
    /// `conversation_id`, two distinct long prefixes A and B, forced pool pressure (`cache_ram=0`, so only committed
    /// exact L3 copies remain) and forced unified slot pressure (A and B each exceed the base share; restoring A
    /// into the empty slot must grow it and reclaim non-empty idle B from the other slot). On base `5a718f3f` the
    /// L2-only S5b gate blocks the victim (no L2 copy exists) so A is never restored and `cached_tokens` is 0; with
    /// the fix B's committed exact L3 entry leases the victim while A's committed exact L3 prefix is restored, the
    /// continuation reports the exact restored prefix as cached, and B's saved state remains committed/restorable.
    #[test]
    fn two_context_unscoped_l3_backup_restores_aba_under_pressure() {
        use rusting_strata::slot_archive::Archive;
        let path = write_tiny_qwen3_gguf("aba_l3");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (ctx, owner) = (1024usize, 7u64);
        let a: Vec<u32> = (0..700).map(|i| 1 + ((i * 7 + 3) % 15) as u32).collect();
        let b: Vec<u32> = (0..700).map(|i| 1 + ((i * 5 + 9) % 15) as u32).collect();
        let (ka, kb) = (699usize, 699usize);
        assert_ne!(a[0], b[0]);
        let dir = std::env::temp_dir().join(format!("strata-aba-l3-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let archive: ArchiveHandle = Arc::new(std::sync::Mutex::new(Archive::open(ArchiveConfig {
            dir: dir.clone(), budget_bytes: 64 << 30, min_tokens: 1, min_delta: 0, versions: 1,
        }).unwrap()));
        // Commit each context's exact saved boundary as a real format-2 archive entry (the S5c spill state: the
        // resident slot was evicted from L1/L2, only the committed L3 copy remains).
        let commit_prefix = |tokens: &[u32]| -> ArchiveEntry {
            let mut src = GpuModel::load_slots_kv(&m, TestBackend::new(), ctx, 4, 0, 2, true).unwrap();
            src.owner = owner;
            src.conversation = None;
            src.use_slot(0);
            src.prefill(tokens).unwrap();
            archive.lock().unwrap().save_segmented_conv(&mut src, 0, owner, None, "spill").unwrap()
        };
        let a_entry = commit_prefix(&a[..ka]);
        let b_entry = commit_prefix(&b[..kb]);
        assert_ne!(a_entry.id, b_entry.id);

        let mut gm = GpuModel::load_slots_kv(&m, TestBackend::new(), ctx, 4, 0, 2, true).unwrap();
        gm.cache_ram = 0; // no L2 copy: exact committed L3 backups are the only preservation route
        gm.owner = owner;
        gm.conversation = None;

        // Turn A: slot 0 holds context A (saved boundary `a[..ka]`), growing past the base share.
        gm.use_slot(0);
        let (_, reused_a) = gm.prefill_cached(&a, 0, ka).unwrap();
        assert_eq!(reused_a, 0);
        assert_eq!(gm.slot_saved(0).0, &a[..ka]);
        // L1/pool eviction leaves A only in its committed L3 entry.
        gm.use_slot(0);
        gm.reset().unwrap();
        assert!(gm.slot_tokens(0).is_empty());

        // Turn B: forced unified slot pressure moves B into slot 1 and shrinks the empty slot 0 to its floor.
        gm.use_slot(1);
        let (_, reused_b) = gm.prefill_cached(&b, 0, kb).unwrap();
        assert_eq!(reused_b, 0);
        assert_eq!(gm.slot_saved(1).0, &b[..kb]);
        assert_eq!(gm.kv_caps()[1], 1023, "B must grow slot 1 past the base share: {:?}", gm.kv_caps());
        assert_eq!(gm.kv_caps()[0], 1, "the empty slot 0 must be reclaimed to its floor");

        // Turn A returns: the archive prefix is longer than any resident state; restoring into slot 0 needs growth
        // and must reclaim non-empty idle B from slot 1 using B's committed exact L3 entry (no L2 copy exists).
        archive_before_single(&archive, &mut gm, owner, &a, ka, None);
        assert_eq!(gm.kv_caps(), &[1023, 1], "A's restore must grow target 0 and reclaim victim 1");
        assert_eq!(gm.slot_tokens(0), &a[..ka], "A's exact L3 saved boundary must be restored");
        // Continuation reports the restored prefix as cached tokens and preserves A's history.
        gm.use_slot(0);
        gm.owner = owner;
        gm.conversation = None;
        let (logits, cached) = gm.prefill_cached(&a, 0, ka).unwrap();
        assert!(logits.iter().all(|x| x.is_finite()));
        assert_eq!(cached, ka, "returning to A must report its restored prefix as cached_tokens");
        assert_eq!(gm.slot_tokens(0), &a[..]);

        // No context's saved state was silently dropped: no preservation lease leaks, and B's exact committed L3
        // state is still present and restorable.
        let mut ar = archive.lock().unwrap();
        assert_eq!((ar.leases(&a_entry.id), ar.leases(&b_entry.id)), (0, 0), "no archive lease leaked");
        let (hit_b, lease_b) = ar
            .lookup_leased_conv(owner, None, &b[..kb], kb, gm.slot_fingerprint(), gm.ctx())
            .unwrap()
            .expect("B's exact committed L3 state must remain restorable");
        assert_eq!(hit_b.id, b_entry.id);
        drop(lease_b);
        assert_eq!(ar.leases(&b_entry.id), 0);
        drop(ar);
        drop(gm);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn restore_blocked_uses_fail_closed_eligibility_table() {
        assert!(restore_blocked(None, 0, |_| true), "an infeasible/missing plan is blocked");
        assert!(!restore_blocked(Some(&[]), 0, |_| true), "an empty plan needs no victim");
        assert!(!restore_blocked(Some(&[0]), 0, |_| false), "the target is never a victim");
        assert!(!restore_blocked(Some(&[1]), 0, |v| v == 1), "an eligible idle/saved victim is allowed");
        assert!(!restore_blocked(Some(&[0, 2]), 0, |v| v == 2), "target plus eligible victim is allowed");
        assert!(restore_blocked(Some(&[1]), 0, |_| false), "an ineligible victim blocks");
        assert!(restore_blocked(Some(&[1, 2]), 0, |v| v == 2), "one bad victim blocks the plan");
        // A blocked hit never restores, so the resident slot keeps its tokens and prefill proceeds unchanged.
        let ram = resident_reusable_prefix(0, 0, 12, true);
        assert!(disk_hit_beats_resident(ram, 8, 16));
        assert!(restore_blocked(Some(&[1]), 0, |_| false));
    }

    /// Issue #256: two same-owner, unscoped contexts A and B under unified KV. A's long text prefix grows its
    /// slot, then B's long image turn runs shifted and grown on another slot. Returning to A with an image prompt
    /// that extends A's exact cache-key prefix forces unified growth, so the baseline plan names the idle shifted
    /// B slot as a victim and `park_and_apply_admission` fails closed (shifted victims are never admissible).
    /// The scheduler fix releases that non-target idle shifted slot before planning, preserving B's image prefix
    /// in the bounded L2 pool; A stays the affinity-selected target and is not reset, and repeating B's image turn
    /// reuses the preserved prefix. Runs the production picker/admission/apply helpers on the CPU test backend.
    #[test]
    fn two_context_image_admission_releases_non_target_shifted_victim_aba_under_pressure() {
        let path = write_tiny_qwen3_gguf("image_victim_aba");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (ctx, owner) = (5000usize, 7u64);
        let mut gm = GpuModel::load_slots_kv(&m, TestBackend::new(), ctx, 4, 0, 3, true).unwrap();
        assert!(gm.kv_unified());
        gm.cache_ram = 64 << 20; // room for the bounded L2 copies of A and B
        gm.owner = owner;
        gm.conversation = None;

        // A's long unscoped text prefix grows slot 0 above the 1666 base share and reclaims only idle slot 1.
        let a: Vec<u32> = (0..1800).map(|i| 4 + ((i * 7 + 3) % 12) as u32).collect();
        let ka = a.len() - 1;
        gm.use_slot(0);
        let (_, ra) = gm.prefill_cached(&a, 0, ka).unwrap();
        assert_eq!(ra, 0);
        assert_eq!(gm.kv_caps(), &[2048, 1, 1666], "A text prefix must grow slot 0 and reclaim idle slot 1");
        assert_eq!(gm.slot_saved(0).0, &a[..ka]);

        // B is a long image context on slot 2: grown past the base share, image-shifted, with its image cache-key
        // prefix saved. The tiny CPU fixture has no MTP head, so the image state is parked headless in L2.
        let mut b_ids = vec![6u32; 1790];
        b_ids.extend([1, 2, 3]); // vision_start, image_pad, vision_end
        let b_p = vision::expand_images(&b_ids, 1, 3, 2, &[(2, 2)]).unwrap();
        assert!(b_p.ids.len() > 1666 && b_p.ids.len() <= 2048, "B prompt {} rows", b_p.ids.len());
        let b_embs = vec![vec![vec![0.1f32; 64]; b_p.images[0].n_tokens()]];
        let b_hashes = [0x256_Bu64];
        let b_keep = b_p.ids.len() - 1;
        let b_keys = b_p.cache_keys(&b_hashes);
        gm.use_slot(2);
        gm.owner = owner;
        gm.conversation = None;
        let (_, rb) = gm.prefill_image_cached_with(&b_p, &b_embs, &b_hashes, 0, b_keep, &mut |_| Ok(()))
            .unwrap_or_else(|e| panic!("B image context failed: {e:#}"));
        assert_eq!(rb, 0);
        assert_ne!(gm.slot_rope_offset(2), 0, "B's image prompt must leave slot 2 shifted");
        assert!(gm.slot_shifted(2));
        assert_eq!(gm.kv_caps(), &[2048, 1, 2048], "B must grow slot 2 beyond the base share without touching A");
        assert_eq!(gm.slot_saved(2).0, &b_keys[..b_keep]);

        // A returns with an image turn extending its exact saved text prefix: the full text prefix plus image and
        // tail rows, long enough to force slot 0 from 2048 to 3072 (which needs victim slot 2 under the budget).
        let mut a_img_ids = a.clone();
        a_img_ids.extend([1, 2, 3]);
        a_img_ids.extend(vec![5u32; 600]);
        let a_p = vision::expand_images(&a_img_ids, 1, 3, 2, &[(2, 2)]).unwrap();
        assert!(a_p.ids.len() > 2048 && a_p.ids.len() <= 3072, "A image prompt {} rows", a_p.ids.len());
        let a_embs = vec![vec![vec![0.1f32; 64]; a_p.images[0].n_tokens()]];
        let a_hashes = [0x257_Bu64];
        let a_keep = a_p.ids.len() - 1;
        let a_keys = a_p.cache_keys(&a_hashes);
        let mut sched = Sched {
            held: vec![false; 3], prefill: vec![false; 3], pinned: vec![false; 3],
            freed: vec![30, 20, 10], who: vec![owner; 3], conversation: vec![None; 3],
            variant: vec![None; 3], variant_parked: vec![None; 3],
            ..Default::default()
        };
        assert_eq!(pick_image_slot(&sched, &gm, owner, &a_keys, a_keep, gm.cvec_enabled()), Some(0),
            "A's slot must remain the affinity-selected target");

        // Baseline: without releasing the non-target shifted slot, the exact plan names B and fails closed.
        gm.use_slot(0);
        gm.owner = owner;
        gm.conversation = None;
        let baseline = gm.kv_admit_request(0, a_p.ids.len()).unwrap();
        assert_eq!((baseline.target, baseline.victims.as_slice()), (3072, &[2usize][..]),
            "baseline plan must grow A to 3072 and name shifted B");
        let baseline_err = park_and_apply_admission(&mut sched, &mut gm, 0, &baseline, &[])
            .expect_err("baseline plan must fail closed on the shifted victim");
        assert!(format!("{baseline_err:#}").contains("not an eligible idle saved slot"), "{baseline_err:#}");
        assert_eq!(gm.kv_caps(), &[2048, 1, 2048], "a rejected baseline plan must not mutate capacities");
        assert!(!gm.kv_slot_has_pending_request(0), "a rejected baseline plan must clear its reservation");

        // Production admission helper: releases only other idle shifted slots (B), plans without a victim, then
        // preserves/applies exactly as the scheduler branch does.
        let plan = admit_image_request(&sched, &mut gm, &[], 0, a_p.ids.len())
            .expect("A image admission must plan after releasing the non-target shifted slot");
        gm.preserve_image_source(0).unwrap();
        park_and_apply_admission(&mut sched, &mut gm, 0, &plan, &[])
            .expect("image admission must not fail closed at the shifted-victim check");
        assert!(plan.victims.is_empty(), "released shifted B must leave no victim: {plan:?}");
        assert_eq!(gm.kv_caps(), &[3072, 1, 1666],
            "A target grows to 3072; the released B slot returns to its base share");
        assert_eq!(gm.slot_tokens(0), &a[..], "the affinity-selected A target must not be reset");
        assert_eq!(gm.slot_saved(0).0, &a[..ka], "A's saved prefix stays resident after releasing B");
        assert!(gm.slot_tokens(2).is_empty() && gm.slot_rope_offset(2) == 0,
            "released B slot must be reset idle and unshifted");
        let (parked_b, _) = gm.best_parked_prefix(owner, None, &b_keys, b_keep)
            .expect("B's image prefix must be recoverable from the bounded L2 pool");
        assert_eq!(parked_b, b_keep);
        assert!(gm.parked_cache_snapshot().bytes <= gm.cache_ram as u64);

        // A's image turn runs on its untouched target slot and reuses its own prefix.
        gm.use_slot(0);
        gm.owner = owner;
        gm.conversation = None;
        let (a_logits, a_reused) = gm.prefill_image_cached_with(&a_p, &a_embs, &a_hashes, 0, a_keep, &mut |_| Ok(()))
            .unwrap_or_else(|e| panic!("A image turn failed: {e:#}"));
        assert!(a_logits.iter().all(|x| x.is_finite()));
        assert!(a_reused >= ka, "A image turn must reuse its prefix, got {a_reused}");
        assert_eq!(gm.slot_tokens(0), &a_p.ids[..]);
        assert_eq!(gm.slot_saved(0).0, &a_keys[..a_keep]);
        assert_ne!(gm.slot_rope_offset(0), 0);

        // Repeating B's image turn: the scheduler releases A's idle shifted slot, picks B's slot (LRU tie), and
        // B's image prefix is restored from L2 instead of re-prefilled.
        sched.freed = vec![30, 20, 10];
        let reopened = pick_image_slot(&sched, &gm, owner, &b_keys, b_keep, gm.cvec_enabled());
        assert_eq!(reopened, Some(2), "B's repeat must select the least recently used free slot");
        let plan_b = admit_image_request(&sched, &mut gm, &[], 2, b_p.ids.len())
            .expect("B repeat admission must plan after releasing A's shifted slot");
        gm.preserve_image_source(2).unwrap();
        park_and_apply_admission(&mut sched, &mut gm, 2, &plan_b, &[])
            .expect("B repeat admission must apply");
        assert!(plan_b.victims.is_empty(), "B repeat must not need a victim: {plan_b:?}");
        assert_eq!(gm.kv_caps(), &[1666, 1, 2048]);
        gm.use_slot(2);
        gm.owner = owner;
        gm.conversation = None;
        let (b_logits, b_reused) = gm.prefill_image_cached_with(&b_p, &b_embs, &b_hashes, 0, b_keep, &mut |_| Ok(()))
            .unwrap_or_else(|e| panic!("B repeated image turn failed: {e:#}"));
        assert!(b_logits.iter().all(|x| x.is_finite()));
        assert_eq!(b_reused, b_keep, "repeating B's image turn must reuse its bounded L2 image prefix");
        assert_eq!(gm.slot_tokens(2), &b_p.ids[..]);
        assert_eq!(gm.slot_saved(2).0, &b_keys[..b_keep]);
        assert_ne!(gm.slot_rope_offset(2), 0);

        for s in 0..3 {
            assert!(gm.kv_slot_capacity_coherent(s), "slot {s} capacity must stay coherent");
            assert!(!gm.kv_slot_invalid_flag(s), "slot {s} must stay valid");
            assert!(!gm.kv_slot_has_pending_request(s), "slot {s} must hold no leaked request reservation");
        }
        assert!(gm.parked_cache_snapshot().bytes <= gm.cache_ram as u64);
        if let Some(d) = gm.kv_quota_diagnostics() {
            assert_eq!(d["reserved_bytes"].as_u64(), Some(0), "leaked quota reservation: {d}");
            assert_eq!(d["inflight_bytes"].as_u64(), Some(0), "leaked quota transaction: {d}");
        }
    }

    /// Automatic restore into a non-empty unified target with no L2 copy requires and leases the target's exact
    /// committed L3 backup before overwrite; a shifted target state fails closed and leaves the slot/capacities
    /// untouched without leaking leases. Runs the real `archive_before_single` path on the CPU test backend.
    #[test]
    fn archive_restore_preserves_non_empty_target_from_exact_l3_or_skips_shifted() {
        use rusting_strata::slot_archive::Archive;
        let path = write_tiny_qwen3_gguf("target_l3");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let (ctx, owner) = (1024usize, 7u64);
        let a: Vec<u32> = (0..700).map(|i| 1 + ((i * 3 + 1) % 15) as u32).collect();
        let b: Vec<u32> = (0..700).map(|i| 1 + ((i * 11 + 7) % 15) as u32).collect();
        let (ka, kb) = (699usize, 699usize);
        let dir = std::env::temp_dir().join(format!("strata-target-l3-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let archive: ArchiveHandle = Arc::new(std::sync::Mutex::new(Archive::open(ArchiveConfig {
            dir: dir.clone(), budget_bytes: 64 << 30, min_tokens: 1, min_delta: 0, versions: 1,
        }).unwrap()));
        let commit_prefix = |tokens: &[u32]| -> ArchiveEntry {
            let mut src = GpuModel::load_slots_kv(&m, TestBackend::new(), ctx, 4, 0, 2, true).unwrap();
            src.owner = owner;
            src.conversation = None;
            src.use_slot(0);
            src.prefill(tokens).unwrap();
            archive.lock().unwrap().save_segmented_conv(&mut src, 0, owner, None, "spill").unwrap()
        };
        let a_entry = commit_prefix(&a[..ka]);
        let b_entry = commit_prefix(&b[..kb]);
        let mut gm = GpuModel::load_slots_kv(&m, TestBackend::new(), ctx, 4, 0, 2, true).unwrap();
        gm.cache_ram = 0; // no L2 copy: only the exact committed L3 backup can preserve the target
        gm.owner = owner;
        gm.conversation = None;
        gm.use_slot(0);
        gm.prefill_cached(&a, 0, ka).unwrap();
        assert_eq!(gm.slot_saved(0).0, &a[..ka]);
        let caps_before = gm.kv_caps().to_vec();

        // Incoming B restores over non-empty idle A in slot 0, preserving A through its exact L3 lease.
        archive_before_single(&archive, &mut gm, owner, &b, kb, None);
        assert_eq!(gm.slot_tokens(0), &b[..kb], "B must be restored over the preserved A target");
        assert_eq!(gm.kv_caps(), &caps_before[..]);
        {
            let ar = archive.lock().unwrap();
            assert_eq!((ar.leases(&a_entry.id), ar.leases(&b_entry.id)), (0, 0), "no lease leaked");
        }

        // A shifted (image-RoPE) target state is rejected before overwrite; slot and capacities stay untouched.
        gm.use_slot(0);
        gm.rope_offset = 3;
        let history_before = gm.slot_tokens(0).to_vec();
        let caps_before = gm.kv_caps().to_vec();
        archive_before_single(&archive, &mut gm, owner, &a, ka, None);
        assert_eq!(gm.slot_tokens(0), &history_before[..], "a shifted target must not be overwritten");
        assert_eq!(gm.kv_caps(), &caps_before[..], "a skipped shifted target must not mutate capacities");
        let ar = archive.lock().unwrap();
        assert_eq!((ar.leases(&a_entry.id), ar.leases(&b_entry.id)), (0, 0), "no lease leaked on the shifted skip");
        drop(ar);
        drop(gm);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Locked GPU regression for S5b: automatic restore into a unified target reclaims a **saved idle non-empty**
    /// victim only after its exact-scope L2 copy is pinned, restores the archived entry, reuses the restored prefix
    /// for a continuation with fresh-prefill parity, and leaves a protected (active) victim untouched with the lease
    /// dropped. Ignored by default; run under `strata-gpu-lock` with `STRATA_MODEL` and `STRATA_TEST_BACKENDS` set.
    #[test]
    #[ignore = "locked GPU regression: requires STRATA_MODEL and STRATA_TEST_BACKENDS"]
    fn automatic_restore_reclaims_saved_idle_victim() {
        let (Some(path), Some(backends)) = (
            std::env::var("STRATA_MODEL").ok().map(PathBuf::from).filter(|p| p.exists()),
            std::env::var("STRATA_TEST_BACKENDS").ok(),
        ) else {
            eprintln!("SKIP: automatic restore GPU regression needs STRATA_MODEL and STRATA_TEST_BACKENDS");
            return;
        };
        let backend_name = backends
            .split(',')
            .map(str::trim)
            .find(|s| !s.is_empty())
            .unwrap_or("cuda")
            .to_string();
        let gpu = match backend::open(Some(&backend_name), 0) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("SKIP: backend {backend_name} could not open: {e:#}");
                return;
            }
        };
        let gguf = match Gguf::open(&path) {
            Ok(g) => g,
            Err(e) => panic!("could not open {}: {e:#}", path.display()),
        };
        let m = Model::load(&gguf).unwrap();
        let tok = Tokenizer::from_gguf(&gguf).unwrap();
        let owner = 7u64;
        let conv = "s5b-gpu-auto";
        let mut b = tok.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(120)).unwrap();
        if b.len() < 1100 {
            b = tok.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(240)).unwrap();
        }
        assert!(b.len() > 1100, "prompt B is too short ({} tokens) to force unified growth", b.len());
        let b = b[..b.len().min(1800)].to_vec();
        let a_full = tok.encode(&"A quiet valley with rivers and mountains. ".repeat(40)).unwrap();
        assert!(a_full.len() > 16, "victim prompt A is too short");
        let a = a_full[..a_full.len().min(200)].to_vec();
        let tail = tok.encode(" Paris.").unwrap();
        assert!(b.len() + tail.len() <= 2048, "continuation does not fit ctx");

        let dir = std::env::temp_dir().join(format!("strata-s5b-gpu-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let config = ArchiveConfig {
            dir: dir.clone(), budget_bytes: 64 << 30, min_tokens: 1, min_delta: 0, versions: 1,
        };
        let archive: ArchiveHandle = Arc::new(std::sync::Mutex::new(Archive::open(config.clone()).unwrap()));
        let mut gm = GpuModel::load_slots_kv(&m, gpu, 2048, 64, 512 << 20, 2, true).unwrap();
        gm.adapt_every = 0;
        gm.cache_ram = 2 << 30;
        gm.owner = owner;
        gm.conversation = Some(conv.to_string());
        gm.use_slot(1);
        gm.prefill_cached(&b, 0, b.len() - 1).unwrap();
        let entry_id = checkpoint_slot_sync(&archive, &mut gm, 1, 1, "checkpoint", false, Some(conv))
            .unwrap().expect("checkpoint B").id;

        // The victim slot holds a different, non-empty saved conversation A.
        gm.use_slot(1);
        gm.reset().unwrap();
        gm.conversation = Some(conv.to_string());
        gm.prefill_cached(&a, 0, a.len() - 1).unwrap();
        let a_saved = gm.slot_saved(1).0.to_vec();
        assert!(!a_saved.is_empty() && !gm.slot_tokens(1).is_empty());

        // Negative: an active/protected victim blocks the automatic restore, with no mutation and no leaked lease.
        gm.set_active(&[false, true]);
        let caps_before = gm.kv_caps().to_vec();
        let history_before = gm.slot_tokens(1).to_vec();
        archive_before_single(&archive, &mut gm, owner, &b, b.len(), Some(conv));
        assert!(gm.slot_tokens(0).is_empty(), "a protected victim must block automatic restore");
        assert_eq!(gm.slot_tokens(1), &history_before[..], "the protected victim history must stay intact");
        assert_eq!(gm.kv_caps(), &caps_before[..], "a blocked restore must not change capacities");
        assert_eq!(archive.lock().unwrap().leases(&entry_id), 0, "a blocked restore drops the lease");

        // Positive: idle non-empty victim A is saved/pinned, shrunk, and archived B is restored into slot 0.
        gm.set_active(&[false, false]);
        archive_before_single(&archive, &mut gm, owner, &b, b.len(), Some(conv));
        assert_eq!(gm.slot_tokens(0), &b[..], "archived B must be restored into the target");
        assert!(gm.slot_tokens(1).is_empty(), "the saved idle victim must be reclaimed");
        assert_eq!(gm.kv_caps()[1], 1, "victim shrank to its one-row floor");
        assert!(gm.kv_caps()[0] >= b.len(), "target grew for the restored entry: {:?}", gm.kv_caps());
        assert_eq!(archive.lock().unwrap().leases(&entry_id), 0, "a completed restore releases the lease");

        // Continuation parity from the restored prefix against a fresh prefill of the same sequence.
        gm.set_active(&[false, false]);
        gm.use_slot(0);
        gm.owner = owner;
        gm.conversation = Some(conv.to_string());
        let mut cont = b.clone();
        cont.extend_from_slice(&tail);
        let (logits_restored, reused) = gm.prefill_cached(&cont, 0, b.len())
            .unwrap_or_else(|e| panic!("continuation from the restored prefix failed: {e:#}"));
        assert_eq!(reused, b.len(), "the restored prefix must be reused by the continuation");
        let mut want_greedy = Vec::new();
        let mut logits = logits_restored.clone();
        for _ in 0..4 {
            let t = ops::argmax(&logits) as u32;
            want_greedy.push(t);
            logits = gm.step(t).unwrap();
        }

        // The saved victim A is still usable from L2: reset the restored target to free capacity, then re-prefill A.
        gm.use_slot(0);
        gm.reset().unwrap();
        gm.set_active(&[false, false]);
        gm.use_slot(1);
        gm.owner = owner;
        gm.conversation = Some(conv.to_string());
        let (a_logits, a_reused) = gm.prefill_cached(&a, 0, a.len() - 1)
            .unwrap_or_else(|e| panic!("re-prefilling the reclaimed victim A failed: {e:#}"));
        assert!(a_logits.iter().all(|x| x.is_finite()));
        assert_eq!(a_reused, a_saved.len(), "the reclaimed victim's saved prefix must be reused from L2");

        drop(gm);
        let gpu2 = backend::open(Some(&backend_name), 0).unwrap();
        let mut oracle = GpuModel::load(&m, gpu2, 2048, 64, 512 << 20, 0).unwrap();
        oracle.adapt_every = 0;
        let logits_fresh = oracle.prefill(&cont).unwrap();
        let mut fresh_greedy = Vec::new();
        let mut l = logits_fresh.clone();
        for _ in 0..4 {
            let t = ops::argmax(&l) as u32;
            fresh_greedy.push(t);
            l = oracle.step(t).unwrap();
        }
        assert_eq!(want_greedy, fresh_greedy, "greedy continuation after automatic restore differs from fresh");
        let diff = logits_restored.iter().zip(&logits_fresh).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let range = logits_fresh.iter().copied().fold(f32::MIN, f32::max)
            - logits_fresh.iter().copied().fold(f32::MAX, f32::min);
        eprintln!("{backend_name} automatic restore continuation: max |dlogit| {diff} (range {range})");
        assert!(diff <= 0.02 * range, "{backend_name}: restored continuation logits differ by {diff} (range {range})");
        drop(oracle);
        drop(archive);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod scheduler_admission_tests {
    use super::{scheduler_admission_result, Job, KvPlan};
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    /// A rejected whole-prompt admission (Chat or Image) must answer the job's own reply channel with the original
    /// error rather than being swallowed by `.unwrap_or_default()`, leaving no accepted slot/plan behind.
    #[test]
    fn rejected_chat_and_image_jobs_receive_the_original_admission_error() {
        let (back, rx) = std::sync::mpsc::channel();
        let chat = Job::Chat {
            ids: vec![1, 2, 3], sys: 0, keep: 2, owner: 7, conversation: None, effort: None,
            #[cfg(feature = "cvec")] cvec: false,
            gone: Arc::new(AtomicBool::new(false)), back,
        };
        let res = scheduler_admission_result(&chat, Err(anyhow::anyhow!(
            "unified KV headroom exhausted: slot 0 needs 1 MiB for its 5120-token replacement")));
        assert!(res.is_err(), "an infeasible admission must reject the job");
        let err = rx.try_recv().expect("the job's reply channel must receive the admission error")
            .expect_err("the reply must be an error");
        assert!(format!("{err:#}").contains("headroom"), "the original error must pass through: {err:#}");

        let (back, rx) = std::sync::mpsc::channel();
        let image = Job::Image {
            p: rusting_strata::vision::Prompt::default(), embs: vec![], hashes: vec![], sys: 0, keep: 0,
            owner: 7, #[cfg(feature = "cvec")] cvec: false, gone: Arc::new(AtomicBool::new(false)), back,
        };
        let res = scheduler_admission_result(&image, Err(anyhow::anyhow!("unified KV budget exhausted: slot 1")));
        assert!(res.is_err());
        let err = rx.try_recv().expect("an image job must also receive the admission error")
            .expect_err("the reply must be an error");
        assert!(format!("{err:#}").contains("budget"), "{err:#}");
    }

    /// An accepted admission returns the exact plan to the scheduler without replying to the job.
    #[test]
    fn accepted_job_returns_the_plan_without_reply() {
        let (back, rx) = std::sync::mpsc::channel();
        let chat = Job::Chat {
            ids: vec![1, 2, 3], sys: 0, keep: 2, owner: 7, conversation: None, effort: None,
            #[cfg(feature = "cvec")] cvec: false,
            gone: Arc::new(AtomicBool::new(false)), back,
        };
        let plan = KvPlan { target: 5120, victims: vec![1] };
        let got = scheduler_admission_result(&chat, Ok(plan.clone())).expect("accepted plan");
        assert_eq!(got, plan);
        assert!(rx.try_recv().is_err(), "an accepted job must not receive an error reply");
    }
}

#[cfg(test)]
mod variant_retention_tests {
    use super::{outgoing_variant_slots, prune_scope_variants, record_slot_variant, Job, Sched};
    use std::sync::mpsc::channel;

    fn variant_sched() -> Sched {
        Sched {
            held: vec![false; 4], prefill: vec![false; 4], freed: vec![0; 4], who: vec![7, 7, 7, 8],
            conversation: vec![Some("c".into()), Some("c".into()), Some("c".into()), Some("c".into())],
            pinned: vec![false; 4],
            variant: vec![Some("high"), Some("high"), Some("low"), Some("high")],
            variant_parked: vec![None, Some("high"), None, None],
            ..Default::default()
        }
    }

    /// S7 retention considers only idle slots of the incoming owner/conversation whose current tracked state is the
    /// outgoing variant and has not already been parked once. Every S5b/scheduler protection excludes the slot.
    #[test]
    fn outgoing_variant_slots_only_idle_same_scope_unparked_slots() {
        let s = variant_sched();
        assert_eq!(outgoing_variant_slots(&s, &[], 7, Some("c"), "high"), vec![0]);
        assert!(outgoing_variant_slots(&s, &[], 7, None, "high").is_empty(), "conversation must match");
        assert!(outgoing_variant_slots(&s, &[], 9, Some("c"), "high").is_empty(), "owner must match");
        assert_eq!(outgoing_variant_slots(&s, &[], 8, Some("c"), "high"), vec![3], "scope match is per owner");
        assert_eq!(outgoing_variant_slots(&s, &[], 7, Some("c"), "low"), vec![2]);
        assert!(outgoing_variant_slots(&s, &[], 7, Some("c"), "off").is_empty(), "no slot holds off");

        // Already offered to L2 for this resident state: repeated turns in the same variant never re-park it.
        let mut s = variant_sched();
        s.variant_parked[0] = Some("high");
        assert!(outgoing_variant_slots(&s, &[], 7, Some("c"), "high").is_empty());
        // A parked tag for another state does not block retention of the current variant.
        s.variant_parked[0] = Some("low");
        assert_eq!(outgoing_variant_slots(&s, &[], 7, Some("c"), "high"), vec![0]);

        // Untagged/foreign slots are never candidates.
        let mut s = variant_sched();
        s.variant[0] = None;
        assert!(outgoing_variant_slots(&s, &[], 7, Some("c"), "high").is_empty());
        s.variant[2] = Some("high");
        s.conversation[2] = Some("other".into());
        assert!(outgoing_variant_slots(&s, &[], 7, Some("c"), "high").is_empty());
        assert_eq!(outgoing_variant_slots(&s, &[], 7, Some("other"), "high"), vec![2]);

        // Held, prefilling, pinned, queued, or already admitted slots are never displaced/parked.
        for clear in ["held", "prefill", "pinned", "queued", "admitted"] {
            let mut s = variant_sched();
            let admitted = [(0usize, Job::Done(0))];
            let (tx, _rx) = channel();
            match clear {
                "held" => s.held[0] = true,
                "prefill" => s.prefill[0] = true,
                "pinned" => s.pinned[0] = true,
                "queued" => s.steps.push((0, 1, false, tx)),
                "admitted" => {}
                _ => unreachable!(),
            }
            let adm: &[(usize, Job)] = if clear == "admitted" { &admitted } else { &[] };
            assert!(outgoing_variant_slots(&s, adm, 7, Some("c"), "high").is_empty(), "{clear} slot must be excluded");
        }
    }

    /// The scope's last variant changes only after a successful tagged prefill; failed slots carry no tag and map
    /// entries with no tagged slot are pruned, so the tracker stays bounded.
    #[test]
    fn variant_scope_tracks_last_successful_prefill_and_prunes() {
        let mut s = Sched {
            held: vec![false; 2], prefill: vec![false; 2], freed: vec![0; 2], who: vec![7, 7],
            conversation: vec![Some("c".into()), Some("c".into())], pinned: vec![false; 2],
            variant: vec![None; 2], variant_parked: vec![None; 2],
            ..Default::default()
        };
        record_slot_variant(&mut s, 0, 7, Some("c".into()), Some("high"), true);
        assert_eq!(s.variant[0], Some("high"));
        assert_eq!(s.scope_variant.get(&(7, Some("c".into()))), Some(&"high"));

        // A failed transition attempt leaves the slot untagged and the scope's last successful variant intact.
        record_slot_variant(&mut s, 1, 7, Some("c".into()), Some("low"), false);
        assert_eq!(s.variant[1], None);
        assert_eq!(s.scope_variant.get(&(7, Some("c".into()))), Some(&"high"));

        record_slot_variant(&mut s, 1, 7, Some("c".into()), Some("low"), true);
        assert_eq!(s.variant[1], Some("low"));
        assert_eq!(s.scope_variant.get(&(7, Some("c".into()))), Some(&"low"));

        // Erasing the last tagged slot for a scope prunes its entry.
        s.who[0] = 0; s.conversation[0] = None; s.variant[0] = None;
        s.who[1] = 0; s.conversation[1] = None; s.variant[1] = None;
        prune_scope_variants(&mut s);
        assert!(s.scope_variant.is_empty(), "entries without a tagged slot must be pruned");
    }
}

#[cfg(test)]
mod spec_job_tests {
    use super::*;
    use std::sync::mpsc::channel;

    /// Three slots: slot 0 is being copied (not held, pinned), slots 1 and 2 are held decoding slots. Jobs are
    /// queued in arrival order with a protected-slot job deliberately at the head.
    fn spec_only_queue(saving: usize) -> (Sched, Vec<std::sync::mpsc::Receiver<anyhow::Result<(Vec<u32>, u32, Sampler, usize)>>>) {
        let mut s = Sched {
            held: vec![false, true, true], prefill: vec![false; 3], freed: vec![0; 3],
            who: vec![0; 3], conversation: vec![None; 3], pinned: vec![true, false, false],
            ..Default::default()
        };
        let mut rxs = Vec::new();
        for slot in [saving, 2, 1] {
            let (back, rx) = channel();
            s.spec.push_back(Job::SpecStep { slot, token: 42, row: 0, sampler: Sampler::greedy(), back });
            rxs.push(rx);
        }
        (s, rxs)
    }

    /// A spec-only queue must not depend on an ordinary Step: `ready()` is still false with `since == None`, yet
    /// the copy-yield selection services one eligible job per call, skipping the protected slot at the queue head.
    #[test]
    fn spec_only_yield_services_one_eligible_step_per_hook() {
        let (mut s, _rx) = spec_only_queue(0);
        assert_eq!(s.since, None);
        assert!(!s.ready(), "ordinary readiness must stay false for a spec-only queue");
        assert_eq!(s.yield_spec_at(0), Some(1), "the protected slot's job at the head is skipped");

        let first = s.take_yield_spec(0).expect("one eligible spec step per yield");
        assert!(matches!(first, Job::SpecStep { slot: 2, .. }), "queue order among eligible slots");
        assert_eq!(s.yield_spec_at(0), Some(1), "the next yield picks the next eligible slot");
        let second = s.take_yield_spec(0).expect("the second yield's one job");
        assert!(matches!(second, Job::SpecStep { slot: 1, .. }));

        assert!(s.yield_spec_at(0).is_none() && s.take_yield_spec(0).is_none());
        assert_eq!(s.spec.len(), 1, "a yield never drains the queue");
        assert!(matches!(s.spec.front(), Some(Job::SpecStep { slot: 0, .. })), "copy-target job stays queued");
        assert_eq!((s.held, s.prefill, s.pinned), (vec![false, true, true], vec![false; 3], vec![true, false, false]));
        assert!(s.chats.is_empty(), "a copy yield admits no chat");
    }

    /// A mixed queue keeps ordinary readiness unchanged, excludes a slot with a queued Step from speculative work,
    /// and leaves the future-wiring Verify/Rollback variants queued for the normal loop.
    #[test]
    fn mixed_queue_keeps_ordinary_steps_and_verify_rollback_queued() {
        let (mut s, _rx) = spec_only_queue(0);
        s.spec.clear();
        let (step_back, _step_rx) = channel();
        s.since = Some(Instant::now() - Sched::GATHER);
        s.steps.push((1, 7, false, step_back));
        let (vb, _vr) = channel();
        s.spec.push_back(Job::Verify { slot: 2, tokens: vec![1, 2], logits: false, back: vb });
        let (rb, _rr) = channel();
        s.spec.push_back(Job::Rollback { slot: 2, start: 0, keep: 1, back: rb });
        let (sb, _sr) = channel();
        s.spec.push_back(Job::SpecStep { slot: 1, token: 9, row: 0, sampler: Sampler::greedy(), back: sb });
        let (sb2, _sr2) = channel();
        s.spec.push_back(Job::SpecStep { slot: 2, token: 10, row: 0, sampler: Sampler::greedy(), back: sb2 });

        assert!(s.ready(), "a Step still makes the ordinary forward ready");
        assert_eq!(s.yield_spec_at(0), Some(3), "slot 1 has a queued Step; slot 2 is the first eligible step");
        let job = s.take_yield_spec(0).expect("one spec job");
        assert!(matches!(job, Job::SpecStep { slot: 2, .. }));
        assert_eq!(s.spec.len(), 3);
        assert!(matches!(s.spec[0], Job::Verify { .. }) && matches!(s.spec[1], Job::Rollback { .. }));
        assert!(matches!(s.spec[2], Job::SpecStep { slot: 1, .. }));
        assert_eq!(s.steps.len(), 1, "spec selection does not consume the ordinary step");
    }

    /// With no eligible work the selection is empty on repeated calls, the queue and steps are untouched, and the
    /// copy hook's `wait()` remains a real timeout (the blocking `recv_timeout`, not a busy loop).
    #[test]
    fn no_eligible_spec_work_stays_queued_without_a_spin() {
        let (mut s, _rx) = spec_only_queue(0);
        s.spec.clear();
        for slot in [0usize, 9] { // the protected slot and an out-of-range slot are never eligible
            let (back, _rx) = channel();
            s.spec.push_back(Job::SpecStep { slot, token: 1, row: 0, sampler: Sampler::greedy(), back });
        }
        let (step_back, _step_rx) = channel();
        s.steps.push((2, 3, false, step_back)); // a queued Step excludes slot 2's spec job
        let (vb, _vr) = channel();
        s.spec.push_back(Job::Verify { slot: 1, tokens: vec![1], logits: false, back: vb });
        let (rb, _rr) = channel();
        s.spec.push_back(Job::Rollback { slot: 1, start: 0, keep: 1, back: rb });
        let n = s.spec.len();
        for _ in 0..4 {
            assert!(s.yield_spec_at(0).is_none());
            assert!(s.take_yield_spec(0).is_none());
        }
        assert_eq!(s.spec.len(), n);
        assert_eq!(s.steps.len(), 1);
        assert_eq!(s.wait(), Duration::from_millis(5));
    }

    #[test]
    fn a_verify_batch_fits_one_forward() {
        assert!(check_verify(1, 4).is_ok());
        assert!(check_verify(4, 4).is_ok());
        assert!(check_verify(0, 4).is_err(), "a verify needs at least one token");
        assert!(check_verify(5, 4).is_err(), "more tokens than the model verifies in one forward");
    }

    #[test]
    fn a_rollback_keeps_a_nonempty_prefix_inside_the_history() {
        // Three tokens were verified at position 10, so the slot is now at 13 (one batch is at most 4).
        assert!(check_rollback(13, 10, 1, 4).is_ok());
        assert!(check_rollback(13, 10, 3, 4).is_ok());
        assert!(check_rollback(13, 10, 0, 4).is_err(), "keep must be at least one token");
        assert!(check_rollback(13, 10, 4, 4).is_err(), "only three tokens were verified");
        assert!(check_rollback(13, 14, 1, 4).is_err(), "start is past the history");
        assert!(check_rollback(13, usize::MAX, 2, 4).is_err(), "an overflowing start is rejected");
    }
}

#[cfg(test)]
mod checkpoint_scope_tests {
    use super::*;

    /// Both checkpoint entry points must persist the caller's conversation scope in a v2 entry, so a scoped
    /// request can restore its own state and a rebuild can recover the scope from the state file. GPU-gated: it
    /// runs only with `STRATA_MODEL` and `STRATA_TEST_BACKENDS` set, inside a `strata-gpu-lock` window.
    #[test]
    fn checkpoint_paths_persist_conversation_scope() {
        let (Some(path), Some(backends)) = (
            std::env::var("STRATA_MODEL").ok().map(PathBuf::from).filter(|p| p.exists()),
            std::env::var("STRATA_TEST_BACKENDS").ok(),
        ) else {
            eprintln!("SKIP: checkpoint scope needs STRATA_MODEL and STRATA_TEST_BACKENDS");
            return;
        };
        let backend_name = backends
            .split(',')
            .map(str::trim)
            .find(|s| !s.is_empty())
            .unwrap_or("cuda")
            .to_string();
        let gpu = match backend::open(Some(&backend_name), 0) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("SKIP: backend {backend_name} could not open: {e:#}");
                return;
            }
        };
        let gguf = match Gguf::open(&path) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("SKIP: could not open {}: {e:#}", path.display());
                return;
            }
        };
        let m = Model::load(&gguf).unwrap();
        let tok = Tokenizer::from_gguf(&gguf).unwrap();
        let ids_a = tok.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(40)).unwrap();
        let ids_b = tok.encode(&"A completely different conversation about turbines. ".repeat(40)).unwrap();
        assert!(ids_a.len() > 100 && ids_b.len() > 100, "prompt fixtures are too short");

        let dir = std::env::temp_dir().join(format!("strata-checkpoint-scope-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let archive: ArchiveHandle = Arc::new(std::sync::Mutex::new(
            Archive::open(ArchiveConfig {
                dir: dir.clone(),
                budget_bytes: 64 << 30,
                min_tokens: 1,
                min_delta: 0,
                versions: 1,
            })
            .unwrap(),
        ));
        let mut g = GpuModel::load_slots(&m, gpu, 4096, 256, 512 << 20, 2).unwrap();
        g.adapt_every = 0;

        // Automatic checkpoint (checkpoint_slot_yielding) with scope "A".
        g.conversation = Some("A".to_string());
        g.use_slot(0);
        g.prefill(&ids_a).unwrap();
        let auto = checkpoint_slot_yielding::<fn(&mut GpuModel<'_>) -> anyhow::Result<()>>(
            &archive, &mut g, 0, 0, "auto", false, false, Some("A"), None,
        )
        .unwrap()
        .unwrap();

        // Explicit checkpoint (checkpoint_slot_sync) with scope "B" in the other slot.
        g.conversation = Some("B".to_string());
        g.use_slot(1);
        g.prefill(&ids_b).unwrap();
        let explicit = checkpoint_slot_sync(&archive, &mut g, 1, 0, "checkpoint", false, Some("B"))
            .unwrap()
            .unwrap();

        // Use the owner/fingerprint the entries actually recorded; the test is about scope, not owner plumbing.
        let owner: u64;
        let fingerprint: u64;
        {
            let a = archive.lock().unwrap();
            let entries = a.list(None, 0);
            assert_eq!(entries.len(), 2, "{entries:?}");
            let ea = entries.iter().find(|e| e.id == auto.id).unwrap();
            let eb = entries.iter().find(|e| e.id == explicit.id).unwrap();
            assert_eq!(ea.conversation.as_deref(), Some("A"));
            assert_eq!(eb.conversation.as_deref(), Some("B"));
            assert_eq!(ea.format, 2);
            assert_eq!(eb.format, 2);
            owner = ea.owner;
            fingerprint = ea.fingerprint;
            assert_eq!(eb.owner, owner);
            assert_eq!(eb.fingerprint, fingerprint);
            assert_eq!(
                ea.id,
                slot_archive::id_for_conv(
                    fingerprint, owner, ids_a.len(), slot_archive::prefix_hash(&ids_a), Some("A"),
                )
            );
            assert_eq!(
                eb.id,
                slot_archive::id_for_conv(
                    fingerprint, owner, ids_b.len(), slot_archive::prefix_hash(&ids_b), Some("B"),
                )
            );
        }
        // Both scopes find their own entry; a foreign scope and `None` find neither.
        {
            let mut a = archive.lock().unwrap();
            assert_eq!(
                a.lookup_leased_conv(owner, Some("A"), &ids_a, ids_a.len(), fingerprint, g.ctx())
                    .unwrap().unwrap().0.id,
                auto.id
            );
            assert_eq!(
                a.lookup_leased_conv(owner, Some("B"), &ids_b, ids_b.len(), fingerprint, g.ctx())
                    .unwrap().unwrap().0.id,
                explicit.id
            );
            assert!(a.lookup_leased_conv(owner, None, &ids_a, ids_a.len(), fingerprint, g.ctx())
                .unwrap().is_none());
        }
        drop(archive);
        // A rebuild after manifest loss recovers both scopes from the state headers.
        std::fs::remove_file(dir.join(slot_archive::MANIFEST)).unwrap();
        let rebuilt = Archive::open(ArchiveConfig {
            dir: dir.clone(),
            budget_bytes: 64 << 30,
            min_tokens: 1,
            min_delta: 0,
            versions: 1,
        })
        .unwrap();
        let entries = rebuilt.list(None, 0);
        assert_eq!(entries.len(), 2, "{entries:?}");
        for (id, scope) in [(&auto.id, "A"), (&explicit.id, "B")] {
            let e = entries.iter().find(|e| e.id == *id).unwrap();
            assert_eq!(e.conversation.as_deref(), Some(scope));
        }
        drop(rebuilt);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The single-slot graceful stop passes no scheduler scope list, so the shutdown checkpoint must fall back to
    /// the slot's recorded conversation (#32 accessor). Otherwise a scoped request misses its own checkpoint after
    /// restart. GPU-gated like [`checkpoint_paths_persist_conversation_scope`].
    #[test]
    fn shutdown_checkpoint_uses_the_recorded_conversation_scope() {
        let (Some(path), Some(backends)) = (
            std::env::var("STRATA_MODEL").ok().map(PathBuf::from).filter(|p| p.exists()),
            std::env::var("STRATA_TEST_BACKENDS").ok(),
        ) else {
            eprintln!("SKIP: shutdown checkpoint scope needs STRATA_MODEL and STRATA_TEST_BACKENDS");
            return;
        };
        let backend_name = backends
            .split(',')
            .map(str::trim)
            .find(|s| !s.is_empty())
            .unwrap_or("cuda")
            .to_string();
        let gpu = match backend::open(Some(&backend_name), 0) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("SKIP: backend {backend_name} could not open: {e:#}");
                return;
            }
        };
        let gguf = match Gguf::open(&path) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("SKIP: could not open {}: {e:#}", path.display());
                return;
            }
        };
        let m = Model::load(&gguf).unwrap();
        let tok = Tokenizer::from_gguf(&gguf).unwrap();
        let ids = tok.encode(&"Shutdown scope regression prompt. ".repeat(40)).unwrap();
        assert!(ids.len() > 100, "prompt fixture is too short");

        let dir = std::env::temp_dir().join(format!("strata-shutdown-scope-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let config = ArchiveConfig {
            dir: dir.clone(),
            budget_bytes: 64 << 30,
            min_tokens: 1,
            min_delta: 0,
            versions: 1,
        };
        let archive: ArchiveHandle = Arc::new(std::sync::Mutex::new(Archive::open(config.clone()).unwrap()));
        let mut g = GpuModel::load_slots(&m, gpu, 4096, 256, 512 << 20, 2).unwrap();
        g.adapt_every = 0;

        // Record the scope on the slot the way a real scoped request does, then stop with no scheduler list.
        g.conversation = Some("A".to_string());
        g.use_slot(0);
        g.prefill_cached(&ids, 0, ids.len() - 1).unwrap();
        assert_eq!(g.slot_conversation(0), Some("A"), "fixture did not record the slot scope");
        let (saved, skipped, failed, _) =
            checkpoint_slots_on_shutdown(&archive, &mut g, &[], &[], Duration::from_secs(30), |line| say!("{line}"));
        assert_eq!((saved, skipped, failed), (1, 0, 0), "shutdown checkpoint did not save the populated slot");

        let shutdown_id = {
            let a = archive.lock().unwrap();
            let entries = a.list(None, 0);
            assert_eq!(entries.len(), 1, "{entries:?}");
            let e = &entries[0];
            assert_eq!(
                e.conversation.as_deref(), Some("A"),
                "single-slot shutdown checkpoint lost the recorded scope"
            );
            assert_eq!(e.format, 2);
            assert_eq!(
                e.id,
                slot_archive::id_for_conv(
                    e.fingerprint, e.owner, ids.len(), slot_archive::prefix_hash(&ids), Some("A"),
                )
            );
            e.id.clone()
        };
        drop(archive);
        // A rebuild after manifest loss must recover the scope from the state header.
        std::fs::remove_file(dir.join(slot_archive::MANIFEST)).unwrap();
        let rebuilt = Archive::open(config).unwrap();
        let entries = rebuilt.list(None, 0);
        assert_eq!(entries.len(), 1, "{entries:?}");
        assert_eq!(entries[0].id, shutdown_id);
        assert_eq!(entries[0].conversation.as_deref(), Some("A"));
        drop(rebuilt);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Regression coverage for issue #58: natural reasoning boundaries must be tracked with an unlimited budget,
/// in ordinary decode as well as between the accept/pick calls of a speculative batch. All fixtures are fixed-logit,
/// fixed-seed and CPU-only (the scripted `Runner` never touches a model or the GPU).
#[cfg(test)]
mod reasoning_boundary_tests {
    use super::*;

    const ORCA: &str = "/mnt/models/orcarouter/OrcaSAQ-2-Cyber-27B-Uncensored-GGUF/OrcaSAQ-2-27B-Uncensored.gguf";

    fn tokenizer() -> Option<Tokenizer> {
        let p = std::env::var_os("STRATA_MODEL").map(std::path::PathBuf::from).unwrap_or_else(|| ORCA.into());
        if !p.exists() { eprintln!("SKIP: no GGUF at {}", p.display()); return None; }
        let g = Gguf::open(&p).unwrap();
        Some(Tokenizer::from_gguf(&g).unwrap())
    }

    fn sampler(start_in_think: bool) -> Sampler {
        Sampler { temp: 1.0, rng: 7, presence: 1.0, frequency: 0.5, last_n: 64, in_think: start_in_think, ..Sampler::greedy() }
    }

    /// With `thinking_budget = 0`, a prompt that ends in `<think>` must follow a natural `</think>` split across
    /// emitted pieces: the answer token is recorded with outside-thinking penalties instead of staying inside.
    #[test]
    fn unlimited_budget_follows_a_split_natural_close() {
        let Some(tok) = tokenizer() else { return };
        // "</th" (510, 337) + "ink>" (741, 29) = "</think>"; 32 = "A".
        let script = vec![510u32, 337, 741, 29, 32];
        let mut r = Runner::Scripted { tokens: script.clone(), at: 0 };
        let mut smp = sampler(true);
        let mut pieces = Vec::new();
        let (out, _) = decode(&mut r, &tok, false, &mut smp, forced_logits(&script, script[0]), script.len(),
            Some((true, 0, true)), &mut |s| { pieces.push(s.to_string()); Ok(false) }).unwrap();
        assert_eq!(out, script, "scripted decode changed the token stream");
        assert!(!smp.in_think, "budget 0 left the sampler inside the naturally closed thinking block");
        assert!(smp.hist.ends_with(&[32]), "answer token was not recorded with outside-thinking history: {:?}", smp.hist);
        assert!(!smp.hist.iter().any(|t| [510, 337, 741, 29].contains(t)), "structural close tokens entered penalty history");
        assert_eq!(pieces.concat(), "</think>A");

        // The answer token A (32) is now in `hist` with outside-thinking penalties, so presence + frequency
        // subtract 1.0 + 0.5 from its logit and the close competitor B (33) must win the greedy pick. Index the
        // logits by real token ids: on the stale base `hist` is still empty (no penalty) and A wins unchanged.
        smp.temp = 0.0; // argmax, no RNG: the outcome is fully deterministic
        let mut l = vec![-50.0f32; 34];
        l[32] = 2.0;
        l[33] = 1.9;
        let pick = smp.pick(&l).unwrap();
        assert_eq!(pick, 33, "answer token was sampled without the outside-thinking penalty: picked {pick}");
    }

    /// Reverse transition from an initially closed prompt: a model-written `<think>` and `</think>` split over
    /// pieces must keep the reasoning body out of the penalty history; the next answer token uses penalties.
    #[test]
    fn unlimited_budget_keeps_reasoning_out_of_history() {
        let Some(tok) = tokenizer() else { return };
        // "<th" (13314) + "ink>" (741, 29) = "<think>"; 1 = a body token; "</th" (510, 337) + "ink>" (741, 29).
        let script = vec![13314u32, 741, 29, 1, 510, 337, 741, 29, 32];
        let mut r = Runner::Scripted { tokens: script.clone(), at: 0 };
        let mut smp = sampler(false);
        decode(&mut r, &tok, false, &mut smp, forced_logits(&script, script[0]), script.len(),
            Some((false, 0, true)), &mut |_| Ok(false)).unwrap();
        assert!(!smp.in_think, "sampler stayed inside the closed block: {:?}", smp.hist);
        // The tokens that write `<think>` are recorded as before (the scan used to run after `note`); the body and
        // the closing marker must not be, and the answer uses the outside-thinking penalties.
        assert_eq!(smp.hist, [13314, 741, 29, 32], "reasoning body entered the penalty history: {:?}", smp.hist);
    }

    /// A picked `</think>` must move the applied temperature to `answer_temp` for the very next pick.
    /// Regression for #186 F1: `Sampler::note` syncs `smp.in_think` from the tracker on that very pick, so the
    /// merged hook (`smp.in_think != b.in_think`) never fires for temp > 0 and the answer stays sampled at the
    /// think temperature. The answer logits are near-flat at a huge `answer_temp`, so the pick is RNG-driven;
    /// at the think temperature it is the argmax (script token 32). A fixed seed makes the outcome deterministic.
    #[test]
    fn picked_close_switches_the_applied_phase_temperature() {
        let Some(tok) = tokenizer() else { return };
        // "</th" (510, 337) + "ink>" (741, 29) = "</think>"; 32 = "A".
        let script = vec![510u32, 337, 741, 29, 32];
        let mut r = Runner::Scripted { tokens: script.clone(), at: 0 };
        let mut smp = Sampler { temp: 0.01, rng: 7, think_temp: Some(0.01), answer_temp: Some(1000.0),
            ..Sampler::greedy() };
        let (out, _) = decode(&mut r, &tok, false, &mut smp, forced_logits(&script, script[0]), script.len(),
            Some((true, 0, true)), &mut |_| Ok(false)).unwrap();
        assert_eq!(&out[..4], &script[..4], "think phase did not follow the scripted close tokens: {out:?}");
        assert!(!smp.in_think, "the close was not picked");
        // At the think temperature the fifth pick is the argmax (script token 32). At `answer_temp = 1000` the
        // candidate weights are nearly equal, so the fixed RNG seed picks a different token. Against the pre-fix
        // hook `smp.temp` stays 0.01 and this assertion fails with `out.last() == Some(&32)`.
        assert_ne!(out.last(), Some(&32), "answer was sampled at the think temperature: {out:?}");
    }

    /// A positive budget still forces the close exactly once at the threshold and the next reply token uses
    /// outside-thinking penalties (regression guard: this behavior already worked before #58).
    #[test]
    fn positive_budget_forces_close_once() {
        let Some(tok) = tokenizer() else { return };
        let script = vec![1u32, 2, 3, 4, 32];
        let mut r = Runner::Scripted { tokens: script.clone(), at: 0 };
        let mut smp = sampler(true);
        let mut pieces = Vec::new();
        decode(&mut r, &tok, false, &mut smp, forced_logits(&script, script[0]), script.len() + 8,
            Some((true, 4, true)), &mut |s| {
                pieces.push(s.to_string());
                let text = pieces.concat();
                Ok(text.contains("</think>") && text.contains('A'))
            }).unwrap();
        let text = pieces.concat();
        assert_eq!(text.matches("</think>").count(), 1, "forced close was not injected exactly once: {text:?}");
        assert!(!smp.in_think, "forced close left the sampler inside thinking");
        assert_eq!(smp.hist, [32], "reply token did not use outside-thinking history: {:?}", smp.hist);
    }
}

#[cfg(test)]
mod pretty_cli_tests {
    use super::{Cli, Cmd};
    use clap::Parser;

    #[test]
    fn serve_defaults_to_timestamped_logs_and_pretty_is_opt_in() {
        let cli = Cli::try_parse_from(["rustingstrata", "serve"]).unwrap();
        let Some(Cmd::Serve { engine, .. }) = cli.cmd else { panic!("expected serve") };
        assert!(!engine.pretty);
        assert!(!engine.graph);

        assert!(Cli::try_parse_from(["rustingstrata", "serve", "--graph"]).is_err());
        assert!(Cli::try_parse_from(["rustingstrata", "serve", "--status-graph"]).is_err());
        assert!(Cli::try_parse_from(["rustingstrata", "serve", "--ugly"]).is_err());

        let cli = Cli::try_parse_from(["rustingstrata", "serve", "--pretty", "--graph"]).unwrap();
        let Some(Cmd::Serve { engine, host, .. }) = cli.cmd else { panic!("expected serve") };
        assert!(engine.pretty);
        assert!(engine.graph);
        assert_eq!(host.max_body, 8);

        let cli = Cli::try_parse_from(["rustingstrata", "serve", "--max-body", "64"]).unwrap();
        let Some(Cmd::Serve { host, .. }) = cli.cmd else { panic!("expected serve") };
        assert_eq!(host.max_body, 64);
    }

    #[test]
    fn calibrate_defaults_to_timestamped_logs_and_pretty_is_opt_in() {
        let cli = Cli::try_parse_from(["rustingstrata", "calibrate", "--model", "m.gguf"]).unwrap();
        let Some(Cmd::Calibrate { pretty, graph, .. }) = cli.cmd else { panic!("expected calibrate") };
        assert!(!pretty);
        assert!(!graph);

        assert!(Cli::try_parse_from(["rustingstrata", "calibrate", "--model", "m.gguf", "--graph"]).is_err());
        assert!(Cli::try_parse_from(["rustingstrata", "calibrate", "--model", "m.gguf", "--status-graph"]).is_err());
        assert!(Cli::try_parse_from(["rustingstrata", "calibrate", "--model", "m.gguf", "--ugly"]).is_err());

        let cli = Cli::try_parse_from([
            "rustingstrata", "calibrate", "--model", "m.gguf", "--pretty", "--graph",
        ]).unwrap();
        let Some(Cmd::Calibrate { pretty, graph, .. }) = cli.cmd else { panic!("expected calibrate") };
        assert!(pretty);
        assert!(graph);
    }
}

#[cfg(test)]
mod effort_levels_tests {
    use super::*;

    #[test]
    fn levels_by_family() {
        let e = |arch: &str, tpl: Template, names: Option<Vec<String>>| effort_levels(arch, tpl, names.as_deref());
        let names = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(e("qwen4", Template::Qwen4 { effort: None }, None), ["off", "low", "high", "xhigh"]);
        assert_eq!(e("qwen3", Template::Json { reasoning: false, hybrid: true }, None), ["none", "high"]);
        for arch in ["gemma4", "glm5-next", "deepseek41", "hy_v4_flash", "gigachat4"] {
            assert_eq!(e(arch, Template::Xml, None), ["none", "high"], "{}", arch);
        }
        for arch in ["inkling2_loop", "inkling2"] {
            assert_eq!(e(arch, Template::Xml, None), ["none", "minimal", "low", "medium", "high", "xhigh"], "{}", arch);
        }
        assert_eq!(e("kolibri1", Template::Xml, None), ["none", "low", "medium", "high"]);
        assert_eq!(e("nemochonk", Template::Xml, None), ["low", "high", "max"]);
        assert_eq!(e("raon1", Template::Xml, Some(names(&["low", "medium", "high"]))), ["none", "low", "medium", "high"]);
        assert_eq!(e("raon1", Template::Xml, Some(names(&["none", "brief", "none"]))), ["none", "brief"]);
        assert_eq!(e("raon1", Template::Xml, None), ["none", "high"]);
    }

    /// A video among the request's sources gets the ids `video_prompt` gives it, which follow mtmd: the text around the
    /// stamps is tokenized apart from them. Needs a tokenizer (`STRATA_QWEN4`).
    #[test]
    fn media_prompt_lays_a_video_out_like_video_prompt() {
        let Ok(path) = std::env::var("STRATA_QWEN4") else { eprintln!("skip: STRATA_QWEN4 unset"); return; };
        let g = rusting_strata::gguf::Gguf::open(Path::new(&path)).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();
        let stamps: Vec<String> = ["<0.3 seconds>", "<1.4 seconds>", "<2.6 seconds>"].map(String::from).into();
        let mark = rusting_strata::chat::IMAGE_MARK;
        for (before, after) in [("<|im_start|>user\n", "\nWhat happens?<|im_end|>\n<|im_start|>assistant\n"), ("Describe it. ", " Thanks."), ("", "")] {
            let want = vision::video::video_prompt(&tok, before, &stamps, after, &[(10, 8); 3]).unwrap();
            let input = ImageInput { grids: vec![(10, 8); 3], embeddings: vec![], hashes: vec![] };
            let got = build_media_prompt(&tok, &input, &[stamps.clone()], &format!("{before}{mark}{after}")).unwrap();
            assert_eq!(got.ids, want.ids, "{before:?} {after:?}");
        }
        // An image beside it keeps its single span, and the order of the marks is the order of the sources.
        let input = ImageInput { grids: vec![(4, 4), (10, 8), (10, 8), (10, 8)], embeddings: vec![], hashes: vec![] };
        let p = build_media_prompt(&tok, &input, &[vec![], stamps.clone()], &format!("a{mark}b{mark}c")).unwrap();
        assert_eq!(p.images.len(), 4);
        assert_eq!(p.images.iter().map(|s| s.n_tokens()).collect::<Vec<_>>(), [16, 80, 80, 80]);
    }

    #[test]
    fn image_cache_lru_keeps_multiple_contexts_and_evicts_oldest() {
        // Budget of 32 bytes = two 16-byte (4-f32) entries.
        let mut c = ImageCache::with_max_bytes(32);
        let make = |n: usize, v: f32| std::sync::Arc::new(vec![vec![v; n]]);
        c.insert(1, (2, 2), make(4, 1.0));
        c.insert(2, (3, 3), make(4, 2.0));
        // Accessing key 1 promotes it to MRU (and does not consume it).
        assert_eq!(c.get(1).unwrap().0, (2, 2));
        assert_eq!(c.get(1).unwrap().1[0][0], 1.0);
        // Inserting key 3 evicts the LRU entry (key 2), keeping key 1 and key 3.
        c.insert(3, (4, 4), make(4, 3.0));
        assert!(c.get(2).is_none());
        assert_eq!(c.get(1).unwrap().0, (2, 2));
        assert_eq!(c.get(3).unwrap().0, (4, 4));
        // An entry larger than the cache budget is skipped and does not evict existing entries.
        c.insert(4, (8, 8), make(16, 4.0));
        assert!(c.get(4).is_none());
        assert_eq!(c.get(1).unwrap().0, (2, 2));
        assert_eq!(c.get(3).unwrap().0, (4, 4));
    }

    #[test]
    fn default_mtp_caps_partially_offloaded_moe_only_when_unset() {
        assert_eq!(cap_default_mtp(7, false, false, true), 3);
        assert_eq!(cap_default_mtp(4, false, false, true), 3);
        assert_eq!(cap_default_mtp(2, false, false, true), 2);
        assert_eq!(cap_default_mtp(7, true, false, true), 7);
        assert_eq!(cap_default_mtp(7, false, true, true), 7);
        assert_eq!(cap_default_mtp(7, false, false, false), 7);
    }
}

#[cfg(test)]
mod prompt_cache_path_tests {
    use super::{Cli, Cmd, prompt_cache_path};
    use clap::Parser;
    use std::path::{Path, PathBuf};

    fn assert_hashed_stratapc(path: &Path, dir: &Path, prefix: &str) {
        assert_eq!(path.parent(), Some(dir));
        let name = path.file_name().unwrap().to_str().unwrap();
        let rest = name
            .strip_prefix(&format!("{prefix}-"))
            .and_then(|s| s.strip_suffix(".stratapc"))
            .unwrap_or_else(|| panic!("unexpected cache filename: {name}"));
        assert_eq!(rest.len(), 16, "expected 16-hex hash in {name}");
        assert!(rest.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()), "bad hash in {name}");
    }

    #[test]
    fn existing_directory_resolves_per_model_stratapc_files() {
        let dir = std::env::temp_dir().join(format!("strata_pc_cli_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let p1 = prompt_cache_path(&dir, Path::new("/models/Qwen3-8B-Q4_K_M.gguf"));
        assert_hashed_stratapc(&p1, &dir, "Qwen3-8B-Q4_K_M");
        assert_eq!(p1, prompt_cache_path(&dir, Path::new("/models/Qwen3-8B-Q4_K_M.gguf")));
        // Split-shard model strips -00001-of-00002 to match the server's model name.
        let p2 = prompt_cache_path(&dir, Path::new("/models/Qwen4-35B-A3B-Q6_K-00001-of-00002.gguf"));
        assert_hashed_stratapc(&p2, &dir, "Qwen4-35B-A3B-Q6_K");
        // Empty / dot stems fall back safely instead of writing dotfiles or parent traversals.
        let p3 = prompt_cache_path(&dir, Path::new("/models/.gguf"));
        assert_hashed_stratapc(&p3, &dir, "model");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn trailing_separator_selects_directory_mode_before_dir_exists() {
        let non_existent = PathBuf::from(format!("/tmp/strata-nonexistent-pc-{}/", std::process::id()));
        let resolved = prompt_cache_path(&non_existent, Path::new("/models/Gemma4-26B-Q6_K.gguf"));
        assert_hashed_stratapc(&resolved, &non_existent, "Gemma4-26B-Q6_K");
    }

    #[test]
    fn file_path_without_trailing_separator_stays_single_file() {
        let file = PathBuf::from(format!("/tmp/strata-single-pc-{}.stratapc", std::process::id()));
        assert_eq!(
            prompt_cache_path(&file, Path::new("/models/Qwen3-8B-Q4_K_M.gguf")),
            file
        );
        let no_ext = PathBuf::from(format!("/tmp/strata-single-pc-{}", std::process::id()));
        assert_eq!(
            prompt_cache_path(&no_ext, Path::new("/models/Qwen3-8B-Q4_K_M.gguf")),
            no_ext
        );
    }

    #[test]
    fn serve_cli_accepts_prompt_cache_directory() {
        let cli = Cli::try_parse_from(["rustingstrata", "serve", "--prompt-cache", "/var/cache/strata/"]).unwrap();
        let Some(Cmd::Serve { engine, .. }) = cli.cmd else { panic!("expected serve") };
        assert_eq!(engine.prompt_cache.as_deref(), Some(Path::new("/var/cache/strata/")));
    }

    #[test]
    fn directory_mode_disambiguates_same_stem_across_directories_and_sanitizes_names() {
        let dir = std::env::temp_dir().join(format!("strata_pc_disambig_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let dir_a = dir.join("q4");
        let dir_b = dir.join("q6");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();

        // Same stem in different directories must not collide (plain and split-shard).
        let a = prompt_cache_path(&dir, Path::new("/models/a/Qwen.gguf"));
        let b = prompt_cache_path(&dir, Path::new("/models/b/Qwen.gguf"));
        assert_ne!(a, b);
        assert!(a.file_name().unwrap().to_str().unwrap().starts_with("Qwen-"));
        assert!(a.file_name().unwrap().to_str().unwrap().ends_with(".stratapc"));

        let s1 = prompt_cache_path(&dir, Path::new("/models/q4/Qwen4-00001-of-00002.gguf"));
        let s2 = prompt_cache_path(&dir, Path::new("/models/q6/Qwen4-00001-of-00002.gguf"));
        assert_ne!(s1, s2);
        assert!(s1.file_name().unwrap().to_str().unwrap().starts_with("Qwen4-"));

        // Equivalent paths to the same existing file resolve to the same cache file.
        let real_model = dir_a.join("Qwen.gguf");
        std::fs::write(&real_model, b"").unwrap();
        let via_dotdot = dir_b.join("..").join("q4").join("Qwen.gguf");
        assert_eq!(prompt_cache_path(&dir, &real_model), prompt_cache_path(&dir, &via_dotdot));

        // Windows-invalid characters and long / multi-byte stems produce safe, bounded file names.
        let weird = prompt_cache_path(&dir, Path::new("/models/bad:name*with?chars<1>2|3\"4.gguf"));
        let weird_name = weird.file_name().unwrap().to_str().unwrap();
        assert!(!weird_name.chars().any(|c| c.is_control() || matches!(c, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*')));
        assert!(weird_name.ends_with(".stratapc"));

        let long_model = PathBuf::from(format!("/models/{}.gguf", "模型a".repeat(80)));
        let long_path = prompt_cache_path(&dir, &long_model);
        let long_name = long_path.file_name().unwrap().to_str().unwrap();
        assert!(long_name.len() + ".tmp".len() <= 200, "filename too long: {} bytes", long_name.len());
        assert!(long_name.ends_with(".stratapc"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}

// ---------------------------------------------------------------------------------------------------------
// Issue #53 measurement-only scheduler harness. Drives the real multi-slot scheduler (`Sched::yield_between`)
// while the automatic async save commits one slot, and reports the decode gaps observed by the other two slots.
// It is gated behind `#[ignore]`; production paths are untouched.
// ---------------------------------------------------------------------------------------------------------
#[cfg(test)]
mod archive_gap_profile_tests {
    use super::*;
    use rusting_strata::backend::Backend;
    use rusting_strata::slot_archive::{start_async_segmented_save, start_async_segmented_save_profiled, IoDelay, SaveProfile};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::{channel, Receiver, Sender};
    use std::sync::Mutex;

    fn percentile(values: &[f64], p: f64) -> f64 {
        if values.is_empty() { return 0.0; }
        let mut v = values.to_vec();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let idx = ((p * (v.len() - 1) as f64).round() as usize).min(v.len() - 1);
        v[idx]
    }

    fn pump(g: &mut GpuModel<'_>, s: &mut Sched, rx: &Receiver<Job>, until: Instant) {
        let stats = Mutex::new(serve::Stats::default());
        while Instant::now() < until {
            s.take(rx, s.wait(), g, &stats);
            s.run(g);
        }
    }

    /// One case in the paired scheduler matrix. `Blocking` is the pre-candidate production path (ordinary sink,
    /// `finish()` waits for the ack); `Deferred(policy)` is the candidate with the selected commit-wait policy.
    enum CaseMode { Control, Blocking, Deferred(CommitWaitPolicy) }

    #[allow(clippy::too_many_arguments)]
    fn run_case(
        g: &mut GpuModel<'_>, s: &mut Sched, root: &Path, label: &str, delay: IoDelay, mode: CaseMode,
    ) {
        let stats = Mutex::new(serve::Stats::default());
        let (tx, rx): (Sender<Job>, Receiver<Job>) = channel();
        let stop = Arc::new(AtomicBool::new(false));
        let steps: Arc<Mutex<Vec<(usize, Instant)>>> = Arc::new(Mutex::new(Vec::new()));
        let mut profile: Option<SaveProfile> = None;
        let mut total = Duration::ZERO;
        let mut cleanup: Option<PathBuf> = None;

        std::thread::scope(|sc| {
            for sl in [1usize, 2] {
                let tx = tx.clone();
                let stop = Arc::clone(&stop);
                let steps = Arc::clone(&steps);
                sc.spawn(move || {
                    let mut token = 1000u32 + sl as u32;
                    while !stop.load(Ordering::Relaxed) {
                        let (back, ack) = channel();
                        if tx.send(Job::Step { slot: sl, token, logits: false, back }).is_err() { break; }
                        if ack.recv_timeout(Duration::from_secs(10)).is_err() { break; }
                        steps.lock().unwrap_or_else(|e| e.into_inner()).push((sl, Instant::now()));
                        token = token.wrapping_add(1);
                    }
                });
            }

            // Let both decoding slots reach a steady cadence before the measured window.
            pump(g, s, &rx, Instant::now() + Duration::from_millis(300));

            if !matches!(mode, CaseMode::Control) {
                let dir = root.join(label);
                std::fs::create_dir_all(&dir).unwrap();
                let archive = Arc::new(std::sync::Mutex::new(
                    Archive::open_with_io_delay(ArchiveConfig {
                        dir: dir.clone(), budget_bytes: 16 << 30, min_tokens: 64, min_delta: 1, versions: 1,
                    }, delay).unwrap(),
                ));
                let owner = g.slot_owner(0);
                let t = Instant::now();
                let (mut sink, writer, pf) =
                    start_async_segmented_save_profiled(archive.clone(), owner, None, label).unwrap();
                let saved_err;
                let entry = match mode {
                    CaseMode::Control => unreachable!(),
                    CaseMode::Blocking => {
                        let saved = g.save_segmented_to(0, owner, &mut sink, &mut |gm| s.yield_between(&rx, gm, &stats, 0));
                        saved_err = saved.as_ref().err().map(|e| format!("{e:#}"));
                        drop(sink);
                        match saved {
                            Ok(()) => writer.join(),
                            Err(err) => { let _ = writer.join(); Err(err) }
                        }
                    }
                    CaseMode::Deferred(policy) => {
                        let saved = {
                            let mut deferred = DeferredFinishSink { inner: &mut sink };
                            g.save_segmented_to(0, owner, &mut deferred, &mut |gm| s.yield_between(&rx, gm, &stats, 0))
                        };
                        saved_err = saved.as_ref().err().map(|e| format!("{e:#}"));
                        drop(sink);
                        match saved {
                            Ok(()) => join_deferred_commit(writer, g, &mut |gm| s.yield_between(&rx, gm, &stats, 0), policy),
                            Err(err) => { let _ = writer.join(); Err(err) }
                        }
                    }
                };
                total = t.elapsed();
                profile = Some(pf.lock().unwrap_or_else(|e| e.into_inner()).clone());
                if let Some(msg) = saved_err { eprintln!("GAP case={label} SAVE_ERROR saved={msg}"); }
                if let Err(err) = &entry { eprintln!("GAP case={label} JOIN_ERROR {err:#}"); }
                // Each case writes a ~2.4 GB entry. Delete it after the decode threads stop and the scope ends:
                // removing it here would block the model thread and invent multi-second decode gaps.
                drop(archive);
                cleanup = Some(dir);
            } else {
                pump(g, s, &rx, Instant::now() + Duration::from_millis(1500));
            }

            stop.store(true, Ordering::Relaxed);
            pump(g, s, &rx, Instant::now() + Duration::from_millis(200));
        });
        if let Some(dir) = cleanup {
            let _ = std::fs::remove_dir_all(&dir);
            // Let the filesystem settle before the next case: a 2.4 GB delete can hold the model thread and
            // invent a decode gap in the following warm-up window.
            std::thread::sleep(Duration::from_millis(500));
        }

        let mut by_slot: BTreeMap<usize, Vec<Instant>> = BTreeMap::new();
        for (sl, t) in steps.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            by_slot.entry(*sl).or_default().push(*t);
        }
        let commit_at = profile.as_ref().and_then(|p| p.commit_sent_at);
        for (sl, mut ts) in by_slot {
            ts.sort();
            let gaps: Vec<f64> = ts.windows(2).map(|w| w[1].duration_since(w[0]).as_secs_f64() * 1e3).collect();
            let during = commit_at.map_or(0, |c| ts.iter().filter(|&&t| t >= c).count());
            eprintln!(
                "GAP case={label} slot={sl} steps={} gaps={} p50_ms={:.3} p95_ms={:.3} max_ms={:.3} steps_during_commit={during}",
                ts.len(), gaps.len(), percentile(&gaps, 0.5), percentile(&gaps, 0.95), percentile(&gaps, 1.0),
            );
        }
        match profile {
            Some(p) => eprintln!(
                "PROFILE case={label} total_ms={:.3} ack_ms={:.3} finish_hold_ms={:.3} seg_hold_ms={:.3} high_water={} ch_seg_full={} ch_seg_block_ms={:.3}",
                total.as_secs_f64() * 1e3, p.ack_wait_ns as f64 / 1e6, p.finish.hold_ns as f64 / 1e6,
                p.segment.hold_ns as f64 / 1e6, p.high_water, p.ch_segment.full_events,
                p.ch_segment.blocked_ns as f64 / 1e6,
            ),
            None => eprintln!("PROFILE case={label} control=1"),
        }
    }

    #[test]
    #[ignore]
    fn archive_commit_gap_profile() {
        let Some(path) = std::env::var_os("STRATA_MODEL")
            .map(PathBuf::from).filter(|p| p.exists()) else {
            eprintln!("SKIP: set STRATA_MODEL to the Ornith 19G GGUF"); return;
        };
        if !std::env::var("STRATA_TEST_BACKENDS").is_ok_and(|v| v.split(',').any(|n| n.trim() == "cuda")) {
            eprintln!("SKIP: STRATA_TEST_BACKENDS does not select cuda"); return;
        }
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        let gpu: Box<dyn Backend> = Box::new(rusting_strata::cuda::Gpu::new(0).unwrap());
        // #51: an MTP head makes SpecStep genuinely active, so the copy-yield hook services real speculative work.
        let mut gm = GpuModel::load_slots_kv_mtp(&m, gpu, 524288, 2048, 512 << 20, 2, 3, true).unwrap();
        eprintln!("MODEL {} slots={} mtp={}", path.display(), gm.slots(), gm.mtp_active());

        let n: usize = std::env::var("STRATA_BENCH_TOKENS")
            .ok().and_then(|s| s.parse().ok()).unwrap_or(220_075);
        let ids: Vec<u32> = (0..n).map(|i| (i.wrapping_mul(7919) % 32000) as u32 + 1).collect();
        gm.use_slot(0);
        gm.prefill(&ids).unwrap();
        for sl in [1usize, 2] {
            gm.use_slot(sl);
            gm.prefill(&[1000u32 + sl as u32; 64]).unwrap();
        }
        eprintln!("PREFILL saved_slot_tokens={}", gm.slot_tokens(0).len());

        // /mnt is the archive filesystem; /tmp is a 24 GB tmpfs too small for 220k-token archives.
        let root = PathBuf::from("/mnt/rustingstrata/bench-53-tmp")
            .join(format!("gap-profile-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let sched = || Sched {
            held: vec![false, true, true], prefill: vec![false; 3], freed: vec![0; 3],
            who: vec![0; 3], conversation: vec![None; 3], pinned: vec![true, false, false],
            ..Default::default()
        };
        let slow = IoDelay { segment_ms: 10, state_ms: 50, commit_ms: 50 };
        let policy = match std::env::var("STRATA_GAP_WAIT").as_deref() {
            Ok("spin") => CommitWaitPolicy::Spin,
            Ok("park") => CommitWaitPolicy::Park(Duration::from_micros(200)),
            Ok("bounded") => CommitWaitPolicy::Bounded(8),
            _ => CommitWaitPolicy::Cooperative,
        };
        eprintln!("POLICY wait={policy:?} tokens={n}");

        // No-checkpoint decode control first, then the paired/alternating baseline-vs-candidate matrix:
        // two warm-ups per policy and five measured pairs whose order alternates to cancel run-to-run drift.
        let mut s = sched();
        run_case(&mut gm, &mut s, &root, "control", IoDelay::ZERO, CaseMode::Control);
        drop(s);

        let reps: usize = std::env::var("STRATA_GAP_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
        let warmups: usize = std::env::var("STRATA_GAP_WARMUPS").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
        let conditions: &[(&str, IoDelay)] = match std::env::var("STRATA_GAP_CONDITIONS").as_deref() {
            Ok("real") => &[("real", IoDelay::ZERO)],
            Ok("slow") => &[("slow", slow)],
            _ => &[("real", IoDelay::ZERO), ("slow", slow)],
        };
        for &(cond, delay) in conditions {
            for i in 0..warmups {
                for (tag, mode) in [("base", CaseMode::Blocking), ("cand", CaseMode::Deferred(policy))] {
                    let mut s = sched();
                    run_case(&mut gm, &mut s, &root, &format!("warm-{cond}-{tag}-{i}"), delay, mode);
                    drop(s);
                }
            }
            for rep in 0..reps {
                let order: [( &str, CaseMode ); 2] = if rep % 2 == 0 {
                    [("base", CaseMode::Blocking), ("cand", CaseMode::Deferred(policy))]
                } else {
                    [("cand", CaseMode::Deferred(policy)), ("base", CaseMode::Blocking)]
                };
                for (tag, mode) in order {
                    let mut s = sched();
                    run_case(&mut gm, &mut s, &root, &format!("meas-{cond}-{tag}-r{rep}"), delay, mode);
                    drop(s);
                }
            }
        }

        drop(gm);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// #51 regression: a spec-only (then mixed) queue must make speculative progress on the other held slots while
    /// slot 0 is being copied for a save and a restore. The target's full `save_slot_to` snapshot must be identical
    /// across every scheduler hook, no chat may be admitted and no job for the copied slot may run. On the base the
    /// spec jobs stay queued (`ready()` needs an ordinary Step), so the progress assertions fail.
    ///
    /// The fixture uses per-slot ngram drafters instead of an MTP head: `SpecStep` is genuinely active (the queue
    /// exercises the same job and scheduler path), while the protected slot's v1 snapshot stays a stable oracle.
    #[test]
    #[ignore]
    fn spec_jobs_advance_during_save_and_restore_copies() {
        let Some(path) = std::env::var_os("STRATA_MODEL")
            .map(PathBuf::from).filter(|p| p.exists()) else {
            eprintln!("SKIP: set STRATA_MODEL to the Ornith 19G GGUF"); return;
        };
        if !std::env::var("STRATA_TEST_BACKENDS").is_ok_and(|v| v.split(',').any(|n| n.trim() == "cuda")) {
            eprintln!("SKIP: STRATA_TEST_BACKENDS does not select cuda"); return;
        }
        let gguf = Gguf::open(&path).unwrap();
        let m = Model::load(&gguf).unwrap();
        let tok = Tokenizer::from_gguf(&gguf).unwrap();
        let gpu: Box<dyn Backend> = Box::new(rusting_strata::cuda::Gpu::new(0).unwrap());
        let mut gm = GpuModel::load_slots_kv(&m, gpu, 32768, 2048, 512 << 20, 3, true).unwrap();
        gm.adapt_every = 0;
        use rusting_strata::ngram::{NgramConfig, NgramDrafter, SpecType};
        let cfg = || NgramConfig {
            types: vec![SpecType::NgramSimple], draft_max: 8, size_n: 4, size_m: 16,
            n_vocab: m.cfg.n_vocab, ..Default::default()
        };
        for sl in [1usize, 2] {
            gm.set_slot_ngram(sl, Some(NgramDrafter::new(cfg(), Some(&tok)).unwrap()));
        }
        assert!(!gm.mtp_active() && gm.slot_ngram_any(1) && gm.slot_ngram_any(2), "spec drafters were not installed");

        let ids0: Vec<u32> = (0..8192u32).map(|i| (i.wrapping_mul(7919) % 32000) + 1).collect();
        gm.use_slot(0);
        gm.prefill(&ids0).unwrap();
        for sl in [1usize, 2] {
            gm.use_slot(sl);
            gm.prefill(&[1000 + sl as u32; 64]).unwrap();
        }
        let (saved_tokens, saved_pos) = (gm.slot_tokens(0).to_vec(), gm.slot_pos(0));
        let len1 = gm.slot_tokens(1).len();
        let len2 = gm.slot_tokens(2).len();
        eprintln!("SPEC fixtures saved={} slots 1/2={len1}/{len2}", saved_tokens.len());

        let root = PathBuf::from("/mnt/rustingstrata/bench-51-tmp")
            .join(format!("spec-yield-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let archive: ArchiveHandle = Arc::new(std::sync::Mutex::new(
            Archive::open(ArchiveConfig {
                dir: root.clone(), budget_bytes: 16 << 30, min_tokens: 1, min_delta: 0, versions: 1,
            }).unwrap(),
        ));
        let owner = gm.slot_owner(0);
        let (tx, rx): (Sender<Job>, Receiver<Job>) = channel();
        let mut s = Sched {
            held: vec![false, true, true], prefill: vec![false; 3], freed: vec![0; 3],
            who: vec![0; 3], conversation: vec![None; 3], pinned: vec![true, false, false],
            ..Default::default()
        };

        let spec_job = |slot: usize, token: u32| {
            let (back, rx) = channel();
            (Job::SpecStep { slot, token, row: 0, sampler: Sampler::greedy(), back }, rx)
        };
        let snapshot = |g: &mut GpuModel<'_>| {
            let mut bytes = Vec::new();
            g.save_slot_to(0, &mut bytes).unwrap();
            (bytes, g.slot_tokens(0).to_vec(), g.slot_pos(0))
        };

        // Phase A: spec-only save. A protected-slot job sits at the head of the queue.
        let (p0, r0) = spec_job(0, 5);
        let (p2, r2) = spec_job(2, 1002);
        let (p1, r1) = spec_job(1, 1001);
        tx.send(p0).unwrap(); tx.send(p2).unwrap(); tx.send(p1).unwrap();
        let (cb, cr) = channel();
        tx.send(Job::Chat {
            ids: vec![11, 12, 13], sys: 0, keep: 0, owner: 99, conversation: None, effort: None,
            #[cfg(feature = "cvec")] cvec: false,
            gone: Arc::new(AtomicBool::new(false)), back: cb,
        }).unwrap();

        let stats = Mutex::new(serve::Stats::default());
        let mut hooks = 0;
        let mut unchanged = true;
        let mut spec_len = Vec::new();
        let mut hook = |g: &mut GpuModel<'_>| {
            hooks += 1;
            let before = snapshot(g);
            let r = s.yield_between(&rx, g, &stats, 0);
            let after = snapshot(g);
            unchanged &= before == after;
            spec_len.push(s.spec.len());
            r
        };
        let (mut sink, writer) = start_async_segmented_save(archive.clone(), owner, "spec-yield-save").unwrap();
        gm.save_segmented_to(0, owner, &mut sink, &mut hook).unwrap();
        drop(sink);
        writer.join().unwrap();
        eprintln!("SPEC save hooks={hooks} unchanged={unchanged} spec_len={spec_len:?}");
        assert!(hooks >= 2, "the copy did not yield enough times to measure ({hooks})");
        assert!(unchanged, "the scheduler changed the copied slot's snapshot during a save hook");
        assert_eq!(spec_len.first(), Some(&2), "the first hook buffers three jobs and services exactly one");
        assert!(spec_len.windows(2).all(|w| w[0] >= w[1]), "spec queue must not grow inside a hook");
        assert_eq!(s.spec.len(), 1, "only the protected slot's job is left queued");
        assert!(matches!(s.spec.front(), Some(Job::SpecStep { slot: 0, .. })));
        assert_eq!(s.chats.len(), 1, "the queued chat was buffered, never admitted");
        assert!(s.held == vec![false, true, true] && s.prefill == vec![false; 3] && s.pinned == vec![true, false, false],
            "scheduler slot state changed during the save");
        assert!(r0.try_recv().is_err(), "a job for the copied slot was serviced during the save");
        assert!(cr.try_recv().is_err(), "the chat was admitted during the save");
        for (r, want) in [(&r1, 1001u32), (&r2, 1002u32)] {
            let (toks, next, _sampler, row) = r.try_recv().expect("no speculative reply during the save copy").expect("spec step failed");
            assert_eq!(toks.first(), Some(&want), "spec step did not advance its slot's stream");
            assert!(!toks.is_empty() && row == 0, "spec step returned no accepted tokens or an unexpected row");
            eprintln!("SPEC save accepted={toks:?} next={next} row={row}");
        }
        assert!(gm.slot_tokens(1).len() > len1 && gm.slot_tokens(2).len() > len2, "no decode progress during save");
        assert_eq!(gm.slot_tokens(0), saved_tokens.as_slice(), "the copied slot's history changed during the save");

        // Phase B: restore into the copied slot with a mixed queue. The slot-1 spec job is excluded while its
        // ordinary Step is queued; slot 2's spec job still runs, and the Step is serviced by the ordinary forward.
        let hit = {
            let a = archive.lock().unwrap();
            let entries = a.list(None, 0);
            assert_eq!(entries.len(), 1, "{entries:?}");
            entries[0].clone()
        };
        let (q0, q0_rx) = spec_job(0, 6);
        let (q1, _q1_rx) = spec_job(1, 1003);
        let (q2, q2_rx) = spec_job(2, 1004);
        let (step_back, step_rx) = channel();
        tx.send(q0).unwrap(); tx.send(q1).unwrap(); tx.send(q2).unwrap();
        tx.send(Job::Step { slot: 1, token: 1005, logits: false, back: step_back }).unwrap();
        let lease = archive.lock().unwrap().lookup_leased_conv(
            owner, None, &ids0, ids0.len(), gm.slot_fingerprint(), gm.ctx(),
        ).unwrap().unwrap().1;

        let mut hooks2 = 0;
        let mut unchanged2 = true;
        let mut spec_len2 = Vec::new();
        let mut slot1_serviced_early = false;
        let mut hook2 = |g: &mut GpuModel<'_>| {
            hooks2 += 1;
            let before = snapshot(g);
            let r = s.yield_between(&rx, g, &stats, 0);
            let after = snapshot(g);
            unchanged2 &= before == after;
            spec_len2.push(s.spec.len());
            if hooks2 == 1 && !s.spec.iter().any(|j| matches!(j, Job::SpecStep { slot: 1, .. })) {
                slot1_serviced_early = true;
            }
            r
        };
        let n = archive_restore(&archive, &mut gm, 0, &hit, lease, &mut hook2).unwrap();
        eprintln!("SPEC restore hooks={hooks2} unchanged={unchanged2} spec_len={spec_len2:?}");
        assert_eq!(n, ids0.len(), "restore did not reinstall the archived tokens");
        assert!(hooks2 >= 2, "the restore did not yield enough times to measure ({hooks2})");
        assert!(unchanged2, "the scheduler changed the copied slot inside a restore hook");
        assert!(spec_len2.first().is_some_and(|&n| n >= 2), "mixed queue must service at most one spec job per hook");
        assert!(!slot1_serviced_early, "slot 1's spec job ran while its ordinary Step was still queued");
        assert!(q0_rx.try_recv().is_err(), "a job for the restore target was serviced");
        assert!(cr.try_recv().is_err(), "the chat was admitted during the restore");
        let (step_next, _) = step_rx.try_recv().expect("no ordinary step reply during restore").expect("step failed");
        eprintln!("SPEC restore service step next={step_next}");
        let (toks, _, _, _) = q2_rx.try_recv().expect("no speculative reply during the restore copy").expect("spec step failed");
        assert_eq!(toks.first(), Some(&1004));
        assert_eq!(gm.slot_tokens(0), ids0.as_slice(), "the final restore is not the archived conversation");
        assert_eq!(gm.slot_pos(0), saved_pos);

        drop(archive);
        drop(gm);
        let _ = std::fs::remove_dir_all(&root);
    }
}

#[cfg(test)]
mod dockerignore_tests {
    use std::path::{Component, Path, PathBuf};

    struct IgnoreRule {
        negated: bool,
        pattern: String,
    }

    fn parse_dockerignore(text: &str) -> Vec<IgnoreRule> {
        let mut rules = Vec::new();
        for raw in text.lines() {
            if raw.starts_with('#') {
                continue;
            }
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            let (negated, rest) = match trimmed.strip_prefix('!') {
                Some(r) => (true, r.trim()),
                None => (false, trimmed),
            };
            let normalized = rest
                .replace('\\', "/")
                .trim_start_matches("./")
                .trim_matches('/')
                .to_string();
            if !normalized.is_empty() {
                rules.push(IgnoreRule { negated, pattern: normalized });
            }
        }
        rules
    }

    fn glob_match_segment(pat: &[char], text: &[char]) -> bool {
        match (pat.first(), text.first()) {
            (None, None) => true,
            (Some('*'), _) => {
                glob_match_segment(&pat[1..], text)
                    || (!text.is_empty() && glob_match_segment(pat, &text[1..]))
            }
            (Some('?'), Some(_)) => glob_match_segment(&pat[1..], &text[1..]),
            (Some(p), Some(t)) if p == t => glob_match_segment(&pat[1..], &text[1..]),
            _ => false,
        }
    }

    fn glob_match_segments(pat: &[&str], path: &[&str]) -> bool {
        match (pat.first(), path.first()) {
            (None, None) => true,
            (Some(&"**"), _) => {
                glob_match_segments(&pat[1..], path)
                    || (!path.is_empty() && glob_match_segments(pat, &path[1..]))
            }
            (Some(&p), Some(&s)) => {
                let pc: Vec<char> = p.chars().collect();
                let sc: Vec<char> = s.chars().collect();
                glob_match_segment(&pc, &sc) && glob_match_segments(&pat[1..], &path[1..])
            }
            _ => false,
        }
    }

    fn rule_matches(pattern: &str, rel_path: &str) -> bool {
        let pat_segs: Vec<&str> = pattern.split('/').filter(|s| !s.is_empty() && *s != ".").collect();
        let path_segs: Vec<&str> = rel_path.split('/').filter(|s| !s.is_empty() && *s != ".").collect();
        glob_match_segments(&pat_segs, &path_segs)
    }

    /// Docker/Podman (`moby/patternmatcher`) rule evaluation: top-to-bottom, last matching rule wins,
    /// matching either the path itself or an ancestor directory prefix.
    fn is_dockerignored(rules: &[IgnoreRule], rel_path: &str) -> bool {
        let segs: Vec<&str> = rel_path.split('/').filter(|s| !s.is_empty()).collect();
        let mut ignored = false;
        for rule in rules {
            let mut matched = false;
            let mut prefix = String::new();
            for (i, seg) in segs.iter().enumerate() {
                if i > 0 {
                    prefix.push('/');
                }
                prefix.push_str(seg);
                if rule_matches(&rule.pattern, &prefix) {
                    matched = true;
                    break;
                }
            }
            if matched {
                ignored = !rule.negated;
            }
        }
        ignored
    }

    fn normalize_components(path: &Path) -> Option<Vec<String>> {
        let mut stack: Vec<String> = Vec::new();
        for comp in path.components() {
            match comp {
                Component::CurDir => {}
                Component::ParentDir => {
                    stack.pop()?;
                }
                Component::Normal(s) => stack.push(s.to_str()?.to_string()),
                Component::RootDir | Component::Prefix(_) => {
                    stack.clear();
                }
            }
        }
        Some(stack)
    }

    fn normalize_rel(root: &Path, path: &Path) -> Option<String> {
        let root_segs = normalize_components(root)?;
        let stack = normalize_components(path)?;
        if stack.len() <= root_segs.len() || stack[..root_segs.len()] != root_segs[..] {
            return None;
        }
        Some(stack[root_segs.len()..].join("/"))
    }

    fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else { return };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                collect_rs_files(&path, out);
            } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
                out.push(path);
            }
        }
    }

    fn extract_embedded_files(root: &Path) -> Vec<String> {
        const MACROS: [&str; 2] = ["include_str!", "include_bytes!"];
        let mut rs_files = Vec::new();
        collect_rs_files(&root.join("src"), &mut rs_files);
        let mut found = Vec::new();
        for file in rs_files {
            let text = std::fs::read_to_string(&file).unwrap();
            let dir = file.parent().unwrap();
            for line in text.lines() {
                if line.trim_start().starts_with("//") {
                    continue;
                }
                for mac in MACROS {
                    let mut rest = line;
                    while let Some(idx) = rest.find(mac) {
                        rest = &rest[idx + mac.len()..];
                        let after_ws = rest.trim_start();
                        let Some(after_lparen) = after_ws.strip_prefix('(') else { continue };
                        let Some(after_quote) = after_lparen.trim_start().strip_prefix('"') else {
                            continue;
                        };
                        let Some(end_quote) = after_quote.find('"') else { continue };
                        let rel = &after_quote[..end_quote];
                        if let Some(norm) = normalize_rel(root, &dir.join(rel)) {
                            found.push(norm);
                        }
                        rest = &after_quote[end_quote + 1..];
                    }
                }
            }
        }
        found.sort();
        found.dedup();
        found
    }

    #[test]
    fn dockerignore_matcher_respects_order_and_parent_directory_pruning() {
        let bare_dir = parse_dockerignore("docs\n!docs/USAGE.md\n");
        assert!(is_dockerignored(&bare_dir, "docs"), "bare 'docs' excludes the parent directory itself");

        let wrong_order = parse_dockerignore("!docs/USAGE.md\ndocs/*\n");
        assert!(is_dockerignored(&wrong_order, "docs/USAGE.md"), "later rule must win");

        let scoped = parse_dockerignore("# comment\n.git\ndocs/*\n!docs/USAGE.md\n");
        assert!(!is_dockerignored(&scoped, "docs"));
        assert!(!is_dockerignored(&scoped, "docs/USAGE.md"));
        assert!(is_dockerignored(&scoped, "docs/HOSTING.md"));
        assert!(is_dockerignored(&scoped, "docs/parity/cross-backend.json"));
        assert!(is_dockerignored(&scoped, ".git/HEAD"));
    }

    #[test]
    fn dockerignore_keeps_all_embedded_build_files_and_excludes_other_docs() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let ignore_path = root.join(".dockerignore");
        // Cargo.toml excludes .dockerignore from packaged crates, so skip only when absent.
        let Ok(ignore_text) = std::fs::read_to_string(&ignore_path) else {
            return;
        };
        let rules = parse_dockerignore(&ignore_text);
        let embedded = extract_embedded_files(root);
        assert!(embedded.iter().any(|p| p == "docs/USAGE.md"), "expected docs/USAGE.md in embedded files");
        assert!(embedded.iter().any(|p| p == "src/calibrate.rs"), "expected src/calibrate.rs in embedded files");
        assert!(embedded.iter().any(|p| p == "src/web/index.html"), "expected src/web/index.html in embedded files");

        for rel in &embedded {
            assert!(root.join(rel).is_file(), "embedded file {rel} missing on disk");
            // Ensure neither the file nor any ancestor directory is excluded (guards directory pruning too).
            let mut ancestor = String::new();
            for seg in rel.split('/') {
                if !ancestor.is_empty() {
                    ancestor.push('/');
                }
                ancestor.push_str(seg);
                assert!(
                    !is_dockerignored(&rules, &ancestor),
                    "embedded build input {rel:?} is excluded by .dockerignore at {ancestor:?}"
                );
            }
        }

        // Unrelated docs and build/VCS directories remain excluded from the Docker build context.
        assert!(is_dockerignored(&rules, "docs/HOSTING.md"));
        assert!(is_dockerignored(&rules, "docs/BENCHMARKS.md"));
        assert!(is_dockerignored(&rules, "docs/parity/cross-backend.json"));
        assert!(is_dockerignored(&rules, "target/release/rustingstrata"));
        assert!(is_dockerignored(&rules, ".git/HEAD"));
        assert!(is_dockerignored(&rules, ".github/workflows/ci.yml"));
        assert!(is_dockerignored(&rules, "examples/ds_run.rs"));
    }
}

#[cfg(test)]
mod reply_cache_tests {
    use super::{reply_keep_len, think_close_str};
    use rusting_strata::chat::Template;

    #[test]
    fn only_keep_eos_when_it_ended_the_reply() {
        let keep = |ids: &[u32], n, ended| reply_keep_len(ids, n, ended, |s| Ok(s.last() == Some(&88))).unwrap();
        assert_eq!(keep(&[1, 2, 99], 2, true), 3);
        assert_eq!(keep(&[1, 2, 3, 99, 4, 5], 3, true), 4);
        assert_eq!(keep(&[1, 2, 3, 4, 5], 3, false), 3);
        assert_eq!(keep(&[1, 2, 88, 88, 4], 4, false), 2);
        // EOS after a length limit, or just after a stop string, was never consumed.
        assert_eq!(keep(&[1, 2, 3, 4, 99], 3, false), 3);
        assert_eq!(keep(&[1, 2, 3, 99], 3, false), 3);
    }

    #[test]
    fn forced_close_matches_template() {
        // Template-aware thinking_budget close string.
        assert_eq!(think_close_str(false, "hello"), "</think>");
        assert_eq!(think_close_str(false, "hello\n"), "</think>");
        assert_eq!(think_close_str(true, "hello"), "\n</think>\n\n");
        assert_eq!(think_close_str(true, "hello\n"), "</think>\n\n");
        assert!(!Template::Qwen4 { effort: None }.think_close_newlines());
        assert!(Template::Xml.think_close_newlines());
    }
}

#[cfg(test)]
mod spill_queue_tests {
    use super::*;
    use rusting_strata::slot_archive::{Archive, ArchiveConfig, IoDelay, RESERVE_BYTES};

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(name: &str) -> Self {
            let nanos = SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
            let p = std::env::temp_dir().join(format!("strata-spillq-{name}-{}-{nanos}", std::process::id()));
            let _ = std::fs::remove_dir_all(&p);
            TempDir(p)
        }
        fn path(&self) -> &Path { &self.0 }
    }
    impl Drop for TempDir {
        fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
    }

    fn archive_handle(dir: &Path, io: IoDelay) -> ArchiveHandle {
        let cfg = ArchiveConfig {
            dir: dir.to_path_buf(), budget_bytes: RESERVE_BYTES + (32 << 20),
            min_tokens: 1, min_delta: 0, versions: 1,
        };
        Arc::new(std::sync::Mutex::new(Archive::open_with_io_delay(cfg, io).unwrap()))
    }

    fn job(tokens: Vec<u32>, fp: u64, handle: Option<usize>) -> ParkedSpillJob {
        ParkedSpillJob::synthetic(tokens, 7, Some("conv"), fp, handle,
            vec![vec![0x11u8; 8]], vec![2])
    }

    /// Wait on the queue's condition variable (not a sleep race) until `pred` holds on its state.
    fn wait_state<F: Fn(&SpillQueueState) -> bool>(q: &SpillQueue, pred: F) {
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut st = q.inner.state.lock().unwrap_or_else(|p| p.into_inner());
        while !pred(&st) {
            let left = deadline.saturating_duration_since(Instant::now());
            assert!(!left.is_zero(), "timed out waiting for spill queue state");
            let (next, timeout) = q.inner.cv.wait_timeout(st, left).unwrap_or_else(|p| p.into_inner());
            st = next;
            assert!(!timeout.timed_out(), "timed out waiting for spill queue state");
        }
    }

    /// Queue count and byte bounds reject without blocking; reservations release cleanly; a successful job
    /// commits through the existing archive writer and leaves the queue drained with no live task.
    #[test]
    fn spill_queue_count_and_byte_bounds_are_nonblocking_and_drain_on_success() {
        let tmp = TempDir::new("bounds");
        let archive = archive_handle(tmp.path(), IoDelay::ZERO);
        // Job count bound = 2.
        let q = SpillQueue::start_with_limits(archive.clone(), 2, 1 << 20);
        let id1 = q.reserve(24).expect("first reservation");
        let id2 = q.reserve(24).expect("second reservation");
        assert_eq!(q.reserve(24), None, "job count bound rejects immediately");
        q.release(id1);
        let id3 = q.reserve(24).expect("released credit is reusable");
        assert_eq!(q.outstanding(), (2, 48, 0, 0), "credits stay bounded through reservation");
        assert!(!q.try_submit(job(vec![9, 9, 9, 9, 9, 9, 9, 9], 0x2222, Some(2)), 999),
            "submitting without its reservation is rejected");
        q.release(id2);
        q.release(id3);
        assert_eq!(q.outstanding(), (0, 0, 0, 0));
        q.stop_and_join();

        // Byte bound = 40 with room for 4 jobs: two 24-byte jobs do not fit together.
        let q = SpillQueue::start_with_limits(archive.clone(), 4, 40);
        let r1 = q.reserve(24).expect("first 24 bytes");
        assert_eq!(q.reserve(24), None, "byte bound rejects immediately");
        q.release(r1);
        let r2 = q.reserve(24).expect("credit freed by release");
        let tokens: Vec<u32> = vec![10, 11, 12, 13, 14, 15, 16, 17];
        let fp = 0x5151_0000_0000_0042;
        assert!(q.try_submit(job(tokens.clone(), fp, Some(7)), r2), "submission is non-blocking");
        wait_state(&q, |st| st.results.len() == 1 && st.active_job.is_none());
        let results = q.poll_completions();
        assert_eq!(results.len(), 1);
        assert!(results[0].ok, "valid spill commits: {:?}", results[0].error);
        assert_eq!(results[0].handle, Some(7));
        assert_eq!(q.outstanding(), (0, 0, 0, 0), "credit released on poll");
        {
            let mut a = archive.lock().unwrap();
            assert!(a.lookup_leased_conv(7, Some("conv"), &tokens, tokens.len(), fp, 1024).unwrap().is_some());
            assert!(a.lookup_leased_conv(7, Some("other"), &tokens, tokens.len(), fp, 1024).unwrap().is_none());
        }
        assert!(q.inner.state.lock().unwrap().reservations.is_empty());
        q.stop_and_join();
        assert!(q.worker.lock().unwrap().is_none(), "worker joined");
    }

    /// Shutdown cutoff: queued jobs are cancelled and never start; the active writer is aborted/joined before stop
    /// returns; no new admission is accepted after the cutoff; successful completion and cancellation both leave
    /// the queue drained with no live writer. Barriers synchronize both races (no sleeps).
    #[test]
    fn spill_queue_stop_cancels_queued_and_leaves_no_live_writer() {
        use std::sync::Barrier;
        let tmp = TempDir::new("cutoff");
        let archive = archive_handle(tmp.path(), IoDelay::ZERO);
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let hook = {
            let (e, r) = (entered.clone(), release.clone());
            Arc::new(move || { e.wait(); r.wait(); }) as Arc<dyn Fn() + Send + Sync>
        };
        let q = SpillQueue::start_with_hooks(archive.clone(), 4, 1 << 20, None, Some(hook));
        let t1: Vec<u32> = vec![21, 22, 23, 24, 25, 26, 27, 28];
        let t2: Vec<u32> = vec![31, 32, 33, 34, 35, 36, 37, 38];
        let fp = 0x5151_0000_0000_0011;
        let r1 = q.reserve(job(t1.clone(), fp, Some(1)).bytes()).unwrap();
        assert!(q.try_submit(job(t1.clone(), fp, Some(1)), r1));
        entered.wait(); // job 1 has an active writer, paused before it starts serializing
        let r2 = q.reserve(job(t2.clone(), fp, Some(2)).bytes()).unwrap();
        assert!(q.try_submit(job(t2.clone(), fp, Some(2)), r2));
        assert_eq!(q.outstanding().2, 1, "second job queued while first is active");
        q.stop();
        assert!(!q.accepting());
        assert_eq!(q.reserve(8), None, "no admission after shutdown cutoff");
        {
            let st = q.inner.state.lock().unwrap();
            assert!(st.stopped);
            assert!(st.queue.is_empty(), "queued job cancelled at cutoff");
            let cancelled = st.results.iter().find(|c| c.handle == Some(2)).expect("queued job completion");
            assert!(!cancelled.ok && cancelled.error.as_deref().unwrap_or("").contains("cancelled"));
        }
        release.wait(); // let the active writer observe the cutoff and abort
        q.stop_and_join();
        assert!(q.worker.lock().unwrap().is_none(), "worker and writer joined before stop returned");
        assert_eq!(q.inner.state.lock().unwrap().active_job, None);
        let results = q.poll_completions();
        assert_eq!(results.len(), 2, "both jobs have outcomes: {results:?}");
        assert!(results.iter().all(|c| !c.ok), "canceled jobs never commit: {results:?}");
        assert_eq!(q.outstanding(), (0, 0, 0, 0), "queue drained after poll");
        let mut a = archive.lock().unwrap();
        assert!(a.lookup_leased_conv(7, Some("conv"), &t1, t1.len(), fp, 1024).unwrap().is_none(),
            "active writer aborted without a durable entry");
        assert!(a.lookup_leased_conv(7, Some("conv"), &t2, t2.len(), fp, 1024).unwrap().is_none(),
            "cancelled queued job left no durable entry");
        assert!(a.spill_reservations_len() == 0, "no spill reservation survives shutdown");
    }

    /// The production shutdown helper stops the spill queue and GC timer before the checkpoint deadline starts:
    /// admission is closed, a job paused before start never creates a writer, queued work is cancelled and GC is
    /// stopped/joined. The cutoff is barrier-synchronized (no sleeps).
    #[test]
    fn serving_stop_archive_background_stops_spill_and_gc_before_checkpoint() {
        use std::sync::Barrier;
        let tmp = TempDir::new("serving-stop");
        let archive = archive_handle(tmp.path(), IoDelay::ZERO);
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let hook = {
            let (e, r) = (entered.clone(), release.clone());
            Arc::new(move || { e.wait(); r.wait(); }) as Arc<dyn Fn() + Send + Sync>
        };
        let q = SpillQueue::start_with_hooks(archive.clone(), 4, 1 << 20, Some(hook), None);
        let fp = 0x5151_0000_0000_0022;
        let t1: Vec<u32> = vec![41, 42, 43, 44, 45, 46, 47, 48];
        let t2: Vec<u32> = vec![51, 52, 53, 54, 55, 56, 57, 58];
        let r1 = q.reserve(job(t1.clone(), fp, Some(1)).bytes()).unwrap();
        assert!(q.try_submit(job(t1.clone(), fp, Some(1)), r1));
        entered.wait(); // worker popped job 1 and is paused before the cutoff check/writer creation
        let r2 = q.reserve(job(t2.clone(), fp, Some(2)).bytes()).unwrap();
        assert!(q.try_submit(job(t2.clone(), fp, Some(2)), r2));
        assert_eq!(q.outstanding().2, 1, "second job queued behind the paused first");
        let serving = Serving {
            rx: std::sync::Mutex::new(std::sync::mpsc::channel().1),
            waiting: Arc::new(AtomicUsize::new(0)), stop: on_sigterm(),
            addr: String::new(), allowed_hosts: Vec::new(),
            keys: Arc::new(std::sync::RwLock::new(serve::Keys::default())),
            usage: None, max_tokens: usize::MAX, dir: tmp.path().to_path_buf(), model: None, alias: None,
            extra: Default::default(), dl: Default::default(), stats: Default::default(),
            opts: Default::default(), idle: Default::default(), slot_dir: None,
            #[cfg(feature = "cvec")] cvec_on: Arc::new(std::sync::atomic::AtomicBool::new(false)), #[cfg(feature = "cvec")] cvec_meta: Default::default(),
            archive: Some(archive.clone()), spill: Some(q.clone()), shutdown_checkpoint: Some(Duration::from_millis(50)),
            _gc: Some(GcTimer::start(archive.clone(), Duration::from_secs(3600))),
            asleep: Default::default(), parked: Default::default(), pending: Default::default(), routed: Default::default(),
            base: {
                use clap::Parser;
                let Some(Cmd::Chat { engine, .. }) = Cli::try_parse_from(["rustingstrata", "chat", "--model", "m.gguf"]).unwrap().cmd else { panic!("chat expected") };
                engine
            },
        };
        q.stop(); // the cutoff: neither job has created a writer yet
        assert!(!q.accepting(), "spill admission closed at cutoff");
        release.wait(); // unpause the worker; it must observe the cutoff instead of starting job 1
        let start = Instant::now();
        serving.stop_archive_background();
        assert!(start.elapsed() < Duration::from_secs(5), "background stop must finish promptly");
        assert!(q.worker.lock().unwrap().is_none(), "no live spill worker/writer after stop");
        assert!(serving._gc.as_ref().unwrap().handle.lock().unwrap().is_none(), "GC timer joined/stopped");
        let results = q.poll_completions();
        assert_eq!(results.len(), 2, "both jobs have cancelled outcomes: {results:?}");
        assert!(results.iter().all(|c| !c.ok), "no spill starts after the cutoff: {results:?}");
        assert_eq!(q.outstanding(), (0, 0, 0, 0));
        let mut a = archive.lock().unwrap();
        assert!(a.lookup_leased_conv(7, Some("conv"), &t1, t1.len(), fp, 1024).unwrap().is_none());
        assert!(a.lookup_leased_conv(7, Some("conv"), &t2, t2.len(), fp, 1024).unwrap().is_none());
        assert!(a.spill_reservations_len() == 0);
    }
}

#[cfg(test)]
mod tokenize_score_tests {
    use super::{Cli, Cmd};
    use clap::Parser;
    use std::path::PathBuf;

    #[test]
    fn tokenize_cli_parses_with_and_without_parse_special() {
        let cli = Cli::try_parse_from(["rs", "tokenize", "--model", "m.gguf", "--input", "hello"]).unwrap();
        match cli.cmd {
            Some(Cmd::Tokenize { model, input, parse_special }) => {
                assert_eq!(model, PathBuf::from("m.gguf"));
                assert_eq!(input, "hello");
                assert!(!parse_special);
            }
            _ => panic!("expected Tokenize"),
        }
        let cli = Cli::try_parse_from(["rs", "tokenize", "--model", "m.gguf", "--input", "-", "--parse-special"]).unwrap();
        match cli.cmd {
            Some(Cmd::Tokenize { model, input, parse_special }) => {
                assert_eq!(model, PathBuf::from("m.gguf"));
                assert_eq!(input, "-");
                assert!(parse_special);
            }
            _ => panic!("expected Tokenize"),
        }
    }

    #[test]
    fn score_cli_parses_optional_full_logits() {
        let cli = Cli::try_parse_from(["rs", "score", "--model", "m.gguf", "--input", "in.json"]).unwrap();
        match cli.cmd {
            Some(Cmd::Score { full_logits, .. }) => assert!(full_logits.is_none()),
            _ => panic!("expected Score"),
        }
        let cli = Cli::try_parse_from([
            "rs", "score", "--model", "m.gguf", "--input", "-", "--full-logits", "logits.bin",
        ]).unwrap();
        match cli.cmd {
            Some(Cmd::Score { full_logits, .. }) => assert_eq!(full_logits, Some(PathBuf::from("logits.bin"))),
            _ => panic!("expected Score"),
        }
    }
}
