# Rust API migration guide

This guide is for code that depends on RustingStrata as a **Rust library** (`git` dependency or the
`rusting_strata` crate), not for users of the `rustingstrata` command or HTTP server.

## Versioning policy

The version number follows upstream RustingStrata 1.6.x (currently **1.6.1**); the fork does not publish a
separate major version and does not promise that its library API matches upstream at the same number.
**The fork API is not SemVer-stable**: public names, signatures and fields may change within 1.6.x. Treat every
upgrade as a potential source break, read [`CHANGELOG.md`](../CHANGELOG.md), and pin the fork commit if you need
reproducible builds.

Reviewed revisions for this guide: fork `6594a6c6`, upstream 1.6.1 `f7375279` (merged at `b083199f`).
Upstream's older scalar API is described below as "before"; the fork API as "after".

## What is shimmed: scalar RoPE

The fork replaces upstream's scalar `base: f32` RoPE parameters with a `RopeParams` frequency plan
(`src/rope.rs`), which also carries linear and YaRN scaling. Rust cannot overload a method name for both
`f32` and `&RopeParams`, so:

- the upstream **scalar names are restored** on `Backend` as thin default wrappers (plain RoPE only);
- the fork's **parameterized methods keep their `&RopeParams` API** under `*_with_params` names.

Existing upstream-style calls therefore still compile and give the same plain RoPE:

```rust,ignore
// Before (upstream 1.6.x) — still valid on the fork.
g.rope_neox(x, stride, heads, per, n_rot, step, 10_000.0)?;

// After (fork, parameterized) — needed for linear/YaRN scaling.
use rusting_strata::rope::RopeParams;
let rope = RopeParams::yarn(10_000.0, n_rot, 4096, 2.0, 32.0, 1.0)?;
g.rope_neox_with_params(x, stride, heads, per, n_rot, step, &rope)?;
```

The same mapping applies to every RoPE entry point:

| Upstream scalar name (shimmed) | Parameterized fork method |
|---|---|
| `Backend::rope_neox(..., base: f32)` | `Backend::rope_neox_with_params(..., &RopeParams)` |
| `Backend::rope_pairs(..., base: f32, lo, hi)` | `Backend::rope_pairs_with_params(..., &RopeParams, lo, hi)` |
| `Backend::rope_mrope(..., base: f32, sections)` | `Backend::rope_mrope_with_params(..., &RopeParams, sections)` |
| `Backend::rms_norm_rope(..., base: f32)` | `Backend::rms_norm_rope_with_params(..., &RopeParams)` |
| `Backend::rms_norm_rope_kv(..., base, v, kc, vc)` | `Backend::rms_norm_rope_kv_with_params(..., &RopeParams, v, kc, vc)` |
| `Backend::rms_norm_rope_qk(..., base, v, kc, vc)` | `Backend::rms_norm_rope_qk_with_params(..., &RopeParams, v, kc, vc)` |
| `Backend::rms_norm_rope_qk_rows(..., base, v, kvt, nt)` | `Backend::rms_norm_rope_qk_rows_with_params(..., &RopeParams, v, kvt, nt)` |
| `backend::rope_mrope_segments(..., base: f32, sections)` | `backend::rope_mrope_segments_with_params(..., &RopeParams, sections)` |

Each shim builds `RopeParams::plain(base, n_rot)` and forwards to its `_with_params` counterpart. They are
default trait methods, so they do not change object safety and do not affect the engine's own hot path (internal
callers use the parameterized form). **A scalar shim cannot express scaled RoPE**: for linear/YaRN models, pass
the model's plan to the `_with_params` method. Do not add a second `rope_base` field to a config to "keep both":
it can drift from `rope.base`.

## Config

`ModelConfig::rope_base: f32` became `ModelConfig::rope: RopeParams`, so complete literals need updating:

```rust,ignore
// Before
let cfg = ModelConfig { rope_base: 10_000.0, /* ... */ };

// After
let cfg = ModelConfig { rope: RopeParams::plain(10_000.0, n_rot), /* ... */ };
```

`Eagle3Config` and `DFlashConfig` gained a `rope` field while keeping `rope_base`. `n_rot` is still present.
Other added public fields (`GpuModel::conversation`, `Scope`/`KvPlan`, the `slot_archive` types) likewise break
old complete struct literals; read the compiler's "missing field" errors and add the new fields explicitly.

## Chat structs

`Msg` gained `tool_call_id: Option<String>` and `Call` gained `id: Option<String>`. Old complete literals
fail; use the update syntax or the constructors:

```rust,ignore
use rusting_strata::chat::{Call, Json, Msg};

// Before
let m = Msg { role: "user".into(), content: "hi".into(), reasoning: None, calls: vec![], images: vec![] };
let c = Call { name: "f".into(), args: Json::Obj(vec![]) };

// After
let m = Msg { role: "user".into(), content: "hi".into(), ..Msg::default() };
let c = Call::new("f", Json::Obj(vec![]));                       // id: None
let c = Call::with_id("call_1", "f", Json::Obj(vec![]));         // explicit client ID
```

`Msg::new(role, content)` still works. `Call::new` leaves `id` as `None`, which is what the built-in renderer
expects when the client supplied no ID (it assigns `call_{i}` by position).

## Slot API

Upstream's `save_slot` / `restore_slot` names exist as **thin wrappers** over the fork's `*_file` methods. They keep
the upstream call shapes, not upstream's semantics: the fork saves the slot's complete live `STRATASLOT` v1 state
and never re-labels a state on restore. Read the difference column before using a wrapper in migrated code.

| Upstream name | Wrapper | Underlying fork method | Difference |
|---|---|---|---|
| `save_slot(s, path) -> Result<(usize, u64)>` (tokens, file size) | `save_slot(slot, path) -> Result<(usize, u64)>` | `save_slot_file(slot, path) -> Result<u64>` (bytes written) | The fork serializes the slot's **complete live state**, not only the cached prompt; the first result is the number of tokens in the live history, not upstream's cached-prompt token count. The owner is `GpuModel::owner`. |
| — | — | `save_slot_file_as(slot, path, owner) -> Result<u64>` | Explicit conversation owner written to the file header; the request owner is restored on success, error and unwind. |
| `restore_slot(s, path, owner) -> Result<usize>` (tokens) | `restore_slot(slot, path, owner) -> Result<usize>` | `restore_slot_file(slot, path, allow_evict) -> Result<u64>` (bytes consumed) | `owner` is ignored: the owner comes from the file header and a restored state is never re-labelled. The wrapper implies `allow_evict = true` and returns the number of live-history tokens restored, not upstream's cached-prompt count. |
| `erase_slot(s) -> Result<usize>` (cached prompt tokens) | `erase_slot(slot) -> Result<usize>` | `erase_slot(slot) -> Result<usize>` | Same name and shape, but the fork counts the **full live history** it clears. |

The fork also exposes `save_slot_file_async` / `save_slot_file_async_as`, `save_slot_to` / `restore_slot_from`
(stream forms) and their `_with` resumable variants. Ownership and result meanings are documented on the methods
in [`src/gpu_model/slot.rs`](../src/gpu_model/slot.rs) and in [`SLOT-SAVE.md`](SLOT-SAVE.md).

**Rust source compatibility and slot-file compatibility are separate questions.** The fork's `STRATASLOT` v1
stream is not upstream's cached-prompt state-file format; do not assume a file written by one can be read by the
other. No on-disk format changed in 1.6.1.

## `#[non_exhaustive]`

Deferred. Adding it to public structs would itself be a source break: it forbids external struct literals even
with `..Default`. It will be considered only after constructors/builders cover the affected types. Until then,
new public fields break complete literals, as described above.

## Checking a migration

`tests/api_migration.rs` is an external integration crate that type-checks the scalar RoPE shims, the
parameterized API, `Msg { ..Msg::default() }`, `Call::new`, and the documented slot calls (including both upstream
wrappers) without a GPU, model or service:

```bash
cargo test --locked --test api_migration --no-run
cargo doc --no-deps --locked
```

Use it as a template when adapting downstream code; extend it with your own call shapes before upgrading.
