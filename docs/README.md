# Docs

Install, quick start and the headline numbers are in the [README](../README.md).

## Guides

- [USAGE.md](USAGE.md): every command and flag, the chat page, the server API, prompt caching, several GPUs.
- [COMPARE.md](COMPARE.md) shows matching RustingStrata and llama.cpp commands and how to check token agreement.
- [MODELS.md](MODELS.md): supported models and GGUF types, and the notes for each model.
- [HOSTING.md](HOSTING.md): running a server for other people (keys, TLS, systemd, usage log).
- [SLOT-SAVE.md](SLOT-SAVE.md): explicit per-slot save/restore, `STRATASLOT` v1 format and HTTP API.
- [SLOT-ARCHIVE.md](SLOT-ARCHIVE.md): automatic disk archive of conversation state, with prefix restore and a disk budget (design).
- [SLOT-ARCHIVE-PHASE2.md](SLOT-ARCHIVE-PHASE2.md): phase-2 analysis: async chunked staging, leases, shutdown, retention, manifest scale.
- [PARALLEL-SPEC.md](PARALLEL-SPEC.md): making MTP and K4v speculative decoding work with `--parallel > 1`.
- [FORK-WORKFLOW.md](FORK-WORKFLOW.md): fork `main` as the integration point, the historical `feat/prefill-gemm` branch, the fork-only review checklist and issue/PR linking.
- [API-MIGRATION.md](API-MIGRATION.md): Rust library API breaks, upstream scalar RoPE shims, slot API differences and the versioning policy (see also [../CHANGELOG.md](../CHANGELOG.md)).
- [CALIBRATION.md](CALIBRATION.md): `rustingstrata calibrate` and the file it writes.
- [VISION.md](VISION.md): image input.
- [LORA.md](LORA.md): LoRA and abliteration adapters.
- [SUPPORTED_GPUS.md](SUPPORTED_GPUS.md): every GPU tried so far.
- [AMD.md](AMD.md): known AMD issues and what to send in a report.
- [HIP.md](HIP.md): the HIP (ROCm) backend for AMD cards.
- [DEEPSEEK_L40S.md](DEEPSEEK_L40S.md): settings for DeepSeek-V4.1 on 2x L40S, not yet measured on that machine.

## Benchmark history

- [BENCHMARKS.md](BENCHMARKS.md): every model against llama.cpp, and other engines where measured.

Raw results of single runs:

- [baseline.md](baseline.md): llama.cpp baseline and `--n-cpu-moe` sweep on the RTX 3060.
- [m2-results.md](m2-results.md): GPU forward and parity.
- [m4-results.md](m4-results.md): chunked prefill.
- [m6-results.md](m6-results.md): v1.0 gate run against llama.cpp.
- [V100-results.md](V100-results.md): V100 parity and benchmarks, written by `tools/bench_v100.sh`.
- [datacenter-nvidia-results.md](datacenter-nvidia-results.md): A100, A30, L40S and H100 test runs and benchmarks.
- [qwen4-long-context-results.md](qwen4-long-context-results.md): community run, Qwen4-35B-A3B tool calls and code from
  64K to 512K context on an RTX 4070 Ti 12 GB.
