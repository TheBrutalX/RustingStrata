# Changelog

The version number follows upstream RustingStrata 1.6.x (currently **1.6.1**). It does **not** identify the
fork's Rust library API. This fork's public API is **not SemVer-stable**: a release may change public names,
signatures or fields without a major-version bump. Check this file and
[the API migration guide](docs/API-MIGRATION.md) before updating a git or crate dependency.

## 1.6.1

Reviewed fork revision `6594a6c6`; upstream 1.6.1 `f7375279`, merged into the fork at `b083199f`.

### Added — compatibility surface

- Restored the upstream scalar RoPE names on the public `Backend` trait as thin default wrappers that build a
  plain [`RopeParams`](src/rope.rs) and forward to the parameterized methods: `rope_neox`, `rope_pairs`,
  `rope_mrope`, `rms_norm_rope`, `rms_norm_rope_kv`, `rms_norm_rope_qk`, `rms_norm_rope_qk_rows`. The free
  function `backend::rope_mrope_segments(..., base: f32, ...)` is restored too. The wrappers cover plain RoPE
  only; scaled (linear/YaRN) callers use the parameterized API.
- `Msg::default()` and `Call::new(name, args)` / `Call::with_id(id, name, args)`, so callers can update
  messages with struct-update syntax instead of listing every added field.
- `tests/api_migration.rs`, a compile-only external fixture for all of the above and for the documented slot
  calls. It needs no GPU, model or service.

### Changed — source breaks

- **RoPE is plan-based.** The scalar `base: f32` parameters were replaced by `&RopeParams`
  ([`src/rope.rs`](src/rope.rs)), and `ModelConfig::rope_base: f32` by `ModelConfig::rope: RopeParams`.
  The parameterized methods now live under `*_with_params` names so the upstream scalar names can be restored as
  wrappers. `RopeParams` also carries linear/YaRN scaling (`freq_scale`, `ext_factor`, `corr`, `freqs`).
  `Eagle3Config` and `DFlashConfig` gained a `rope` field alongside `rope_base`.
- **Slot API names, ownership, results and snapshot semantics.** The fork uses `save_slot_file`,
  `save_slot_file_as`, `restore_slot_file`, `restore_slot_file_async` and `erase_slot`. Upstream's
  `save_slot`/`restore_slot` are thin wrappers over the `*_file` methods, kept for source compatibility but with
  documented differences: the fork saves the full *live* state (`STRATASLOT` v1) instead of a cached prompt, the
  returned token count is the full live history, the owner comes from the file header on restore (or from
  `save_slot_file_as` on save) and the wrapper implies `allow_evict = true`, and `erase_slot` counts the full live
  history rather than a cached prompt. See [`docs/API-MIGRATION.md`](docs/API-MIGRATION.md#slot-api) and
  [`docs/SLOT-SAVE.md`](docs/SLOT-SAVE.md) for the mapping and the separate on-disk format.
- **Chat structs gained fields.** `Msg::tool_call_id: Option<String>` and `Call::id: Option<String>` are new;
  complete struct literals written against upstream no longer compile until they use `..Msg::default()` or the
  constructors above.
- **Other public additions break complete struct literals** of `ModelConfig`, `Eagle3Config` and
  `DFlashConfig` (new `rope` field), and expose new items such as `GpuModel::conversation`, `Scope`/`KvPlan`
  and the `slot_archive` types.
- `#[non_exhaustive]` is **deferred**: it is itself a source break (it forbids external struct literals,
  including with `..Default`) and will be decided deliberately, not as part of 1.6.1.

No model, GGUF, GPU kernel, service or on-disk slot-format change is part of this entry.
