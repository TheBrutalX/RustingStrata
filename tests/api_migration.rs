//! Compile-only downstream fixture for the documented Rust API migration path.
//!
//! This is an *external* integration crate: it can only use public items and never instantiates a
//! backend or a model, so it needs no GPU, no GGUF and no service. Every function below is
//! type-checked by `cargo test --test api_migration --no-run`.

use rusting_strata::backend::{Backend, rope_mrope_segments, rope_mrope_segments_with_params};
use rusting_strata::chat::{Call, Json, Msg};
use rusting_strata::gpu_model::GpuModel;
use rusting_strata::rope::RopeParams;
use std::path::Path;

/// Upstream scalar RoPE names are restored as `base: f32` shims (plain RoPE).
#[allow(dead_code)]
fn upstream_scalar_rope(g: &dyn Backend) -> anyhow::Result<()> {
    g.rope_neox(0, 64, 2, 1, 128, 0, 10_000.0)?;
    g.rope_pairs(0, 64, 2, 1, 128, 0, 10_000.0, 0, 64)?;
    g.rope_mrope(0, 64, 2, 1, 128, 0, 10_000.0, [32, 32, 32, 32])?;
    g.rms_norm_rope(0, 64, 0, 0, 128, 2, 1e-6, 1, 128, 0, 10_000.0)?;
    g.rms_norm_rope_kv(0, 64, 0, 0, 128, 2, 1e-6, 1, 128, 0, 10_000.0, 0, 0, 0)?;
    g.rms_norm_rope_qk(0, 64, 0, 0, 2, 1, 0, 0, 0, 2, 1, 128, 1e-6, 128, 0, 10_000.0, 0, 0, 0)?;
    g.rms_norm_rope_qk_rows(0, 64, 0, 0, 2, 0, 0, 0, 2, 128, 1e-6, 128, 0, 10_000.0, 0, 0, 1)?;
    let segs = [(0usize, 1usize, [true; 4])];
    rope_mrope_segments(g, 0, 64, 1, &segs, 0, 128, 10_000.0, [32, 32, 32, 32])?;
    Ok(())
}

/// The parameterized API keeps scaled (linear/YaRN) RoPE; the shims above cannot express it.
#[allow(dead_code)]
fn parameterized_rope(g: &dyn Backend) -> anyhow::Result<()> {
    let rope = RopeParams::plain(10_000.0, 128);
    g.rope_neox_with_params(0, 64, 2, 1, 128, 0, &rope)?;
    g.rope_pairs_with_params(0, 64, 2, 1, 128, 0, &rope, 0, 64)?;
    g.rope_mrope_with_params(0, 64, 2, 1, 128, 0, &rope, [32, 32, 32, 32])?;
    g.rms_norm_rope_with_params(0, 64, 0, 0, 128, 2, 1e-6, 1, 128, 0, &rope)?;
    g.rms_norm_rope_kv_with_params(0, 64, 0, 0, 128, 2, 1e-6, 1, 128, 0, &rope, 0, 0, 0)?;
    g.rms_norm_rope_qk_with_params(0, 64, 0, 0, 2, 1, 0, 0, 0, 2, 1, 128, 1e-6, 128, 0, &rope, 0, 0, 0)?;
    g.rms_norm_rope_qk_rows_with_params(0, 64, 0, 0, 2, 0, 0, 0, 2, 128, 1e-6, 128, 0, &rope, 0, 0, 1)?;
    let segs = [(0usize, 1usize, [true; 4])];
    rope_mrope_segments_with_params(g, 0, 64, 1, &segs, 0, 128, &rope, [32, 32, 32, 32])?;
    Ok(())
}

/// Fork slot names, owners and result types. The upstream `save_slot`/`restore_slot` names are thin
/// wrappers over the `*_file` methods; see `docs/API-MIGRATION.md` for the snapshot/owner/result differences.
#[allow(dead_code)]
fn slot_api(m: &mut GpuModel<'_>, slot: usize, path: &Path) -> anyhow::Result<()> {
    let _: u64 = m.save_slot_file(slot, path)?;
    let _: u64 = m.save_slot_file_as(slot, path, 42)?;
    let _: u64 = m.restore_slot_file(slot, path, false)?;
    let _: (usize, u64) = m.save_slot(slot, path)?;
    let _: usize = m.restore_slot(slot, path, 42)?;
    let _: usize = m.erase_slot(slot)?;
    Ok(())
}

#[test]
fn chat_struct_update_syntax_and_constructors() {
    let msg = Msg { role: "user".into(), content: "hi".into(), ..Msg::default() };
    assert_eq!(msg.role, "user");
    assert_eq!(msg.content, "hi");
    assert!(msg.tool_call_id.is_none());
    assert!(msg.calls.is_empty());

    let call = Call::new("get_weather", Json::Obj(vec![]));
    assert_eq!(call.name, "get_weather");
    assert!(call.id.is_none());
    let with_id = Call::with_id("call_1", "get_weather", Json::Obj(vec![]));
    assert_eq!(with_id.id.as_deref(), Some("call_1"));
}
