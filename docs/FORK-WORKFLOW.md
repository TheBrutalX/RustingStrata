# Fork integration and linking

This is the fork's integration record. It complements [CI.md](CI.md), which describes the
merge gate and the GPU/backend window; it does not repeat the agent workflow. Work is tracked
on the fork (`TheBrutalX/RustingStrata`), and GitHub is the shared record: the plan and evidence
live on the issue, the verdict and test results on the pull request.

## `main` is the integration point

- Fork `main` is the single integration/target branch. Work enters it through a pull request
  against `main` (one issue, one branch, one PR); it is never pushed to directly. Upstream syncs
  are the documented exception and may be issue-less on explicit request.
- Upstream alignment is a **sync into fork `main`**, not a separate active branch and not a pull
  request to `RustingStudio/RustingStrata` unless explicitly requested. Sync commits use
  `chore(upstream): sync upstream/main ...` and go through the same gate as any other PR: CI
  green plus an independent `review:pass` (see [CI.md](CI.md#merge-gate)).
- Build and release artifacts come from `main` (a manual `workflow_dispatch` on `main`, or a
  version tag); ordinary PR runs and merge pushes upload nothing.

### Historical `feat/prefill-gemm`

`feat/prefill-gemm` is a **historical branch, not an active integration branch**. It is kept
pushed at [`c9b25391`](https://github.com/TheBrutalX/RustingStrata/commit/c9b25391b7e07adcc98783ea41efa65fc893d6c6)
("merge: upstream main (17 commits, Dec 2)"), with no checked-out worktree, and is behind
`main`: later upstream syncs, fixes and tests landed only on `main`. At the reviewed revision
([`main` at `48c541cb`](https://github.com/TheBrutalX/RustingStrata/commit/48c541cb15cae330aadd3756243321265478ed99)),
the two branches had the same source tree (`8ceddeeb`) but diverging merge history, so
integrating the same upstream batch again on that branch would repeat the review work. Do not
use it as a merge target or re-run upstream syncs there. If work is ever resumed from it,
align it with `main` through an ancestry-preserving merge/fast-forward before adding new work;
new work goes to `main`.

## Fork-only review checklist

The CI mechanics are in [CI.md](CI.md). The fork-specific checks are:

- [ ] One issue, one branch (`type/<issue>-slug`), one PR targeting `main`; no out-of-scope commits.
- [ ] The issue carries the plan and evidence; the PR body says what actually ran — model,
      backend, device and commands for GPU work. A `SKIP:` line is unavailable coverage, not a pass.
- [ ] CI green (`classify`, `build`, `test`, and `spirv` when shader paths changed). If fork
      Actions are unavailable, the same local commands plus an independent reviewer are the gate;
      an empty checks list is not green.
- [ ] An independent `review:pass` for code changes. Documentation-only changes may skip the
      reviewer; a trivial, reversible metadata change is checked as an exact diff with no build.
- [ ] Tests/docs updated when behavior or flags change; no secrets, model weights, KV/slot data
      or installed binaries in the diff.
- [ ] Merge as a merge commit; the issue closes through `Closes #N` on the PR.
- [ ] Upstream syncs use the same gate and never publish to upstream without an explicit request.

## Issue/PR/commit linking

- Issue titles and commits: `type(scope): summary` in English, imperative, lowercase after the
  colon, no trailing period. Types: `feat`, `fix`, `perf`, `refactor`, `test`, `docs`, `ci`,
  `build`, `chore`; the scope is free.
- Branch: `type/<issue>-slug`. PR title = main commit; PR body contains `Closes #N`.
- `Closes #N` closes the issue when the PR merges. `Refs #N` in a commit body (or PR text) links
  an issue without closing it — use it when several commits belong to one issue, for example an
  upstream sync, or when a fix is part of a larger tracking issue.
- Every new PR should name its issue. The historical PRs below did not; their mapping is kept so
  regressions remain traceable.

### Historical PR → follow-up issue mapping

| PR | Change | Follow-up issue | Outcome |
|---|---|---|---|
| [#10](https://github.com/TheBrutalX/RustingStrata/pull/10) | Design only: `docs/SLOT-ARCHIVE.md`, the automatic budgeted conversation archive | [#11](https://github.com/TheBrutalX/RustingStrata/issues/11), phase-1 implementation | #11 merged in PR #12 (`edc0204`) |
| [#18](https://github.com/TheBrutalX/RustingStrata/pull/18) | `tests/archive_phase_bench.rs`, the ignored archive phase breakdown benchmark | [#19](https://github.com/TheBrutalX/RustingStrata/issues/19), archive final: async segmented save/restore | #19 merged in PR #20 (`84ddd27`); its 22.5k f16 measurements come from that benchmark |
| [#21](https://github.com/TheBrutalX/RustingStrata/pull/21) | v1 full-snapshot fallback on a KV segment-content collision (`3a0b0a9f`) | [#47](https://github.com/TheBrutalX/RustingStrata/issues/47), limit the fallback to recoverable v2 save errors | #47 is open; also related to #14 and #19 |

None of those three PR bodies had a `Closes #N`. Issue #62 lists #6, #8 and #27 as earlier
regression examples that motivated explicit cross-references; new work must link its issue.
