# CI and GPU validation

The fork uses `.github/workflows/ci.yml` as the merge gate. GitHub-hosted runners are CPU-only, so the
workflow runs the model-free suites; GPU/backend validation is a documented window on the V100.

## Triggers and jobs

`ci.yml` runs on every pull request, on pushes to `main`, and on demand (`workflow_dispatch`).

| Job | When it runs | What it runs |
|---|---|---|
| `classify` | Every trigger | Cheap policy decision, no compilation and one API call on pushes only. A PR requests full checks and no artifacts; a main-branch dispatch also requests artifacts; a push to `main` verifies the merged-PR association and compares the tree (below). |
| `build` | Only when `classify` requests checks | `cargo build --release --locked` on Ubuntu 22.04 and Windows (link/compile gate). Uploads binaries only for a main-branch dispatch. |
| `test` | Only when `classify` requests checks | `cargo test --locked --lib -- --skip cuda::tests::nvrtc`, then the binary, `ops`, `gguf`, `quant`, `serve`, `backend -- --nocapture` (including the CPU-only SPIR-V manifest check and its fixtures) and `jinja_integration` suites. |
| `spirv.yml` / `freshness` | PRs only, when shader sources, committed `.spv` files, the manifest, its checker/tests, `tests/backend.rs`, `tools/gen_spirv.sh` or the workflow change | Runs the manifest fixture tests and `spirv_is_fresh` on CPU only, with no `glslc` and no GPU. Blocking. The GLSL-table and shared-memory checks remain blocking in the full `backend` target in `ci.yml`. |

### Main-push classification

A push to `main` is expected to be the merge commit of a PR that was already tested on its head.
The decision lives in `tools/ci_merge_decision.sh`, called by `classify` with `contents: read`,
`pull-requests: read` and `GH_TOKEN` from `github.token`; PR and dispatch cases need no API call. For a push
the script:

1. Requires a `Merge pull request #N from ...` subject, two parents and a readable second parent.
2. Calls `GET /repos/$GITHUB_REPOSITORY/commits/$GITHUB_SHA/pulls` and requires at least one PR with
   `merged_at != null` **and** `merge_commit_sha == $GITHUB_SHA`. The subject is forgeable in a local merge, and
   the endpoint also returns PR-head commits, so both conditions are mandatory. A missing `gh`, a failed API
   call, an empty/malformed response or zero matches fails the job with a clear `::error::` message.
3. Only after that association is proven compares `HEAD^{tree}` with `HEAD^2^{tree}`:

- **Identical tree** (the common case): `build` and `test` are skipped; the PR run already tested those bytes.
- **Changed tree** (for example PR #106, merge `34866e37`, which added 72 lines and removed 11 in `tests/kernels.rs` while merging): `build` and `test` run on the final tree.
- **No merged-PR association**: `classify` fails, including a locally forged merge with a standard subject. This
  detects a direct push after it lands; the repository has no branch-protection rule, so it cannot prevent one
  (a ruleset is a separate decision).

No merge run uploads binaries. When a merge tree differs, only the build/test jobs rerun; nothing is published.

`tools/test_ci_merge_decision.sh` makes this regression permanent offline with a stub `gh`: it asserts that a
forged merge with an empty API result fails, that a PR whose `merge_commit_sha` differs from the pushed SHA fails,
that API errors/malformed responses fail, that a non-merge push fails, that identical/changed trees yield the
expected checks, and that PR/dispatch outputs are unchanged. Run it from the repository root.

### Skips are not passes

The `backend` target calls the helpers in `tests/common/mod.rs`: when a GPU device or `STRATA_MODEL` file is
unavailable, the affected cases print `SKIP: ...` and do not assert anything. The CPU-only assertions
(`shared_memory_matches_the_committed_spirv`, `shared_memory_refusal_names_kernel_spec_bytes_and_limit`,
`glsl_tables_are_fresh`, `spirv_is_fresh` and `spirv_manifest_fixtures`) do run on the GitHub runner and never
SKIP for a missing toolchain. **A `SKIP:` line is unavailable coverage, not a pass**: the PR body and the
reviewer must say what actually ran. The `gemm_speed` case is `#[ignore]` and stays out of CI. The blocking
command is `cargo test --locked --test backend -- --nocapture`.

### Artifacts

`build` uploads binaries only when CI is dispatched manually on `main`: the two artifacts are
`rustingstrata-linux-x86_64-<run number>` and `rustingstrata-windows-x86_64-<run number>.exe`, with
GitHub's default 90-day retention and `if-no-files-found: error`. Ordinary PR runs, main-push runs and
dispatches off `main` upload nothing. `release.yml` still attaches both binaries to draft releases on
`v*` tags.

The committed `.spv` predate every available `glslc`/shaderc toolchain and are not byte-reproducible;
regenerating with 2025.2 regresses `vulkan_type_matrix` (F32, IQ2_XS, IQ2_S, BF16, F8_E4M3 and TQ2_T fail
in addition to the known TQK6/TQK7 issue #29). The artifacts are therefore retained as committed and
`spirv_is_fresh` no longer compiles anything (issue #87). Instead, `src/vulkan/spv/manifest.json` records
the raw SHA-256 of every direct `*.comp` root and its full recursive literal-include closure, the SHA-256
of the matching committed `.spv`, and the hash of `tools/gen_spirv.sh` as generation-recipe metadata.
Check it with `python3 tools/spirv_manifest.py check`; no `glslc`, GPU or network access is needed. Root,
include, artifact, recipe and inventory drift all fail closed, as do missing/out-of-tree/dynamic includes;
`python3 tools/test_spirv_manifest.py` proves the positive and negative cases in temporary trees. A
manifest refresh is an explicit, reviewed change (`python3 tools/spirv_manifest.py update`) made beside the
source/artifact change it records: never an automatic CI step. This is a provenance contract, not a claim
that any current compiler reproduces the artifacts or that `spirv-val` proves source correspondence.
`spirv.yml` and the `backend` target in `ci.yml` both run the check as a blocking gate;
`glsl_tables_are_fresh` and `shared_memory_matches_the_committed_spirv` remain independent blocking
assertions.

If a fork PR shows no checks, Actions is not enabled for the fork (or the workflow is not on `main` yet).
Until that is fixed, the merge gate is the same local commands plus the independent reviewer; do not treat an
empty checks list as green.

## GPU/backend window (V100)

`strata-gpu-lock` only serializes GPU work; it does **not** stop the service. Use a script that stops the
service, runs the tests, and restarts it even on failure:

```bash
cat > /tmp/strata-gpu-window.sh <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
systemctl stop rustingstrata.service
trap 'systemctl start rustingstrata.service' EXIT
export PATH="$HOME/.cargo/bin:$PATH"
export STRATA_MODEL=/mnt/models/<expected-model>.gguf
export STRATA_TEST_BACKENDS=cuda
export STRATA_PREFILL_CUBLAS=1
cd /mnt/rustingstrata/main
cargo test --locked --test kernels cublas_prefill_gemm_matches_reference -- --ignored --nocapture
cargo test --locked --test kernels cublas_over_cap_falls_back -- --ignored --nocapture
cargo test --locked --test kernels q8_cache_invalidation_before_cublas_dispatch -- --ignored --nocapture
EOF
strata-gpu-lock bash /tmp/strata-gpu-window.sh
```

After the window:

```bash
systemctl is-active rustingstrata.service
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8006/health   # expect 200
```

Requirements:

- Name the expected model and backend in the PR (`STRATA_MODEL`, `STRATA_TEST_BACKENDS`). A test that prints
  `SKIP: cuda`, `SKIP: model file missing` or `SKIP: no Vulkan device` did not validate the change.
- Record the device (`nvidia-smi`), model path and every command/result in the PR body.
- The service must be active and `/health` 200 when the window ends; otherwise the window is not finished.

### Targeted commands

| Area | Command |
|---|---|
| cuBLASLt dispatch/precision | `cargo test --locked --test kernels cublas_prefill_gemm_matches_reference -- --ignored --nocapture` |
| cuBLASLt over-cap fallback | `cargo test --locked --test kernels cublas_over_cap_falls_back -- --ignored --nocapture` |
| q8 cache / mixed quant | `cargo test --locked --test kernels q8_cache_invalidation_before_cublas_dispatch -- --ignored --nocapture` |
| Slot/cache/model regressions | `cargo test --locked --test gpu_model <test-name> -- --nocapture` |
| Serving/slot HTTP | `cargo test --locked --test serve <test-name> -- --nocapture` |
| Vulkan type matrix | `STRATA_TEST_BACKENDS=vulkan cargo test --locked --test kernels vulkan_type_matrix -- --nocapture` (the test opens the Vulkan device directly) |
| SPIR-V freshness | `python3 tools/spirv_manifest.py check` and `python3 tools/test_spirv_manifest.py` (or `cargo test --locked --test backend spirv_is_fresh`); no `glslc` or GPU |

HIP/ROCm has no device on this host: record it as unavailable, do not run it, and do not claim coverage.

## Merge gate

1. CI green (`classify`, `build`, `test` and `spirv` when the shader paths changed) and an independent
   `review:pass` on the PR. A direct push that fails `classify` is not a merge.
2. For a change touching CUDA/HIP/Vulkan, the model, serving or the KV/slot paths: a completed GPU window with
   the expected model/backend, the commands and the results in the PR body.
3. Upstream merges go through fork `main` (the integration point); run the same tests before merging upstream
   into the fork, and keep `docs/CI.md` and the workflow in sync with the test names. The fork-only review
   checklist, linking convention and historical PR mapping are in [FORK-WORKFLOW.md](FORK-WORKFLOW.md).
