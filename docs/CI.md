# CI and GPU validation

The fork uses `.github/workflows/ci.yml` as the merge gate. GitHub-hosted runners are CPU-only, so the
workflow runs the model-free suites and the shader freshness checks; GPU/backend validation is a documented
window on the V100.

## Regular CI

| Job | What it runs |
|---|---|
| `build` | `cargo build --release --locked` on Ubuntu 22.04 and Windows (link/compile gate). |
| `test` | `cargo test --locked --lib -- --skip cuda::tests::nvrtc`, then the binary, `ops`, `gguf`, `quant`, `serve` and `jinja_integration` suites. |
| `spirv.yml` | Runs only when shader sources, committed `.spv` files, `tools/gen_spirv.sh` or the workflow change; installs `glslc` and runs `spirv_is_fresh` and `glsl_tables_are_fresh` from `tests/backend.rs`. |

The NVRTC tests compile the CUDA source and need the toolkit/device; they run in the GPU window below. Other
GPU/model tests skip themselves when `STRATA_MODEL` or a device is absent. **A `SKIP:` line is unavailable
coverage, not a pass**: the PR body and the reviewer must say what actually ran.

The SPIR-V check is byte-exact and therefore sensitive to the `glslc`/shaderc version. The workflow pins Ubuntu
22.04, the release baseline; a host with a newer toolchain (shaderc 2025.2-1 is known) can byte-differ on
committed files that were generated with the older one. Regenerate with the workflow's toolchain, or record the
toolchain drift explicitly on the PR instead of treating it as a pass.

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
| SPIR-V freshness | `cargo test --locked --test backend spirv_is_fresh` with `glslc` on `PATH` |

HIP/ROCm has no device on this host: record it as unavailable, do not run it, and do not claim coverage.

## Merge gate

1. CI green (`build`, `test`, and `spirv` when the shader paths changed) and an independent `review:pass` on the PR.
2. For a change touching CUDA/HIP/Vulkan, the model, serving or the KV/slot paths: a completed GPU window with
   the expected model/backend, the commands and the results in the PR body.
3. Upstream merges go through fork `main` (the integration point); run the same tests before merging upstream
   into the fork, and keep `docs/CI.md` and the workflow in sync with the test names.
