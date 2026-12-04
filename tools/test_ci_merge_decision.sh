#!/usr/bin/env bash
# Regression tests for tools/ci_merge_decision.sh, run entirely offline with a stub `gh`.
# Covers the forged-merge bypass (empty API result), a PR-head SHA mismatch, API errors,
# identical/changed merge trees, a non-merge push, and the PR / dispatch branches.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
decision="$root/tools/ci_merge_decision.sh"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/bin" "$tmp/bin-error" "$tmp/bin-malformed"

# A faithful stub: apply the classifier's --jq filter to a canned API response.
cat > "$tmp/bin/gh" <<'STUB'
#!/usr/bin/env bash
set -euo pipefail
args=("$@")
filter=""
for ((i = 0; i < ${#args[@]}; i++)); do
  if [ "${args[i]}" = "--jq" ]; then filter="${args[i+1]:-}"; fi
done
if [ -z "$filter" ]; then echo "stub gh: no --jq filter" >&2; exit 2; fi
jq -r "$filter" "$STUB_GH_JSON"
STUB
cat > "$tmp/bin-error/gh" <<'STUB'
#!/usr/bin/env bash
echo "stub gh: simulated API failure" >&2
exit 3
STUB
cat > "$tmp/bin-malformed/gh" <<'STUB'
#!/usr/bin/env bash
printf 'not json\n'
STUB
chmod +x "$tmp/bin/gh" "$tmp/bin-error/gh" "$tmp/bin-malformed/gh"

sha_ident="$(git -C "$root" rev-parse a5f09b81)"
sha_changed="$(git -C "$root" rev-parse 34866e37)"
sha_nonmerge="$(git -C "$root" rev-parse 75b70235)"
printf '[{"number":104,"merged_at":"2026-12-04T21:00:00Z","merge_commit_sha":"%s"}]\n' "$sha_ident" > "$tmp/pr-ident.json"
printf '[{"number":106,"merged_at":"2026-12-04T22:00:00Z","merge_commit_sha":"%s"}]\n' "$sha_changed" > "$tmp/pr-changed.json"
printf '[{"number":106,"merged_at":"2026-12-04T22:00:00Z","merge_commit_sha":"%s"}]\n' "$sha_nonmerge" > "$tmp/pr-mismatch.json"
printf '[]\n' > "$tmp/pr-empty.json"

# A locally forged merge with the canonical subject and two real parents, but no PR #998.
git init -q -b main "$tmp/forged"
git -C "$tmp/forged" config user.email test@example.invalid
git -C "$tmp/forged" config user.name Regression Test
echo base > "$tmp/forged/f"; git -C "$tmp/forged" add f; git -C "$tmp/forged" commit -qm base
git -C "$tmp/forged" checkout -qb side
echo side > "$tmp/forged/s"; git -C "$tmp/forged" add s; git -C "$tmp/forged" commit -qm side
git -C "$tmp/forged" checkout -q main
echo main > "$tmp/forged/m"; git -C "$tmp/forged" add m; git -C "$tmp/forged" commit -qm mainline
git -C "$tmp/forged" merge -q --no-ff -m "Merge pull request #998 from fake/branch" side
sha_forged="$(git -C "$tmp/forged" rev-parse HEAD)"

pass=0
fail=0
run_case() {
  local name="$1" cwd="$2" event="$3" ref="$4" sha="$5" json="$6" stub_bin="$7"
  local expected_rc="$8" expected_checks="$9" expected_artifacts="${10}" expected_log="${11:-}"
  local out="$tmp/out-$name" log="$tmp/log-$name" rc=0
  : > "$out"
  ( cd "$cwd" && PATH="$stub_bin:$PATH" STUB_GH_JSON="$json" GITHUB_OUTPUT="$out" \
      GITHUB_SHA="$sha" GITHUB_REPOSITORY="TheBrutalX/RustingStrata" \
      EVENT="$event" REF="$ref" GH_TOKEN="stub" bash "$decision" ) > "$log" 2>&1 || rc=$?

  if [ "$rc" -ne "$expected_rc" ]; then
    echo "FAIL $name: rc=$rc, expected $expected_rc"; cat "$log"; fail=$((fail + 1)); return
  fi
  local got_checks got_artifacts
  got_checks="$(sed -n 's/^checks=//p' "$out" | tail -1)"
  got_artifacts="$(sed -n 's/^artifacts=//p' "$out" | tail -1)"
  if [ "$got_checks" != "$expected_checks" ] || [ "$got_artifacts" != "$expected_artifacts" ]; then
    echo "FAIL $name: outputs checks='$got_checks' artifacts='$got_artifacts', expected '$expected_checks'/'$expected_artifacts'"; cat "$log"; fail=$((fail + 1)); return
  fi
  if [ -n "$expected_log" ] && ! grep -qF "$expected_log" "$log"; then
    echo "FAIL $name: log missing '$expected_log'"; cat "$log"; fail=$((fail + 1)); return
  fi
  echo "PASS $name (rc=$rc, checks='$got_checks', artifacts='$got_artifacts')"
  pass=$((pass + 1))
}

run_case pr "$root" pull_request refs/pull/109/merge "" "$tmp/pr-empty.json" "$tmp/bin" 0 true false ""
run_case dispatch-main "$root" workflow_dispatch refs/heads/main "" "$tmp/pr-empty.json" "$tmp/bin" 0 true true ""
run_case dispatch-branch "$root" workflow_dispatch refs/heads/other "" "$tmp/pr-empty.json" "$tmp/bin" 0 true false ""
run_case identical-merge "$root" push refs/heads/main "$sha_ident" "$tmp/pr-ident.json" "$tmp/bin" 0 false false "tree equals tested PR head"
run_case changed-merge "$root" push refs/heads/main "$sha_changed" "$tmp/pr-changed.json" "$tmp/bin" 0 true false "tree differs from PR head"
run_case forged-empty-api "$tmp/forged" push refs/heads/main "$sha_forged" "$tmp/pr-empty.json" "$tmp/bin" 1 "" "" "No merged PR associated"
run_case pr-head-sha-mismatch "$root" push refs/heads/main "$sha_ident" "$tmp/pr-mismatch.json" "$tmp/bin" 1 "" "" "No merged PR associated"
run_case api-error "$root" push refs/heads/main "$sha_ident" "$tmp/pr-ident.json" "$tmp/bin-error" 1 "" "" "association check failed"
run_case malformed-response "$root" push refs/heads/main "$sha_ident" "$tmp/pr-ident.json" "$tmp/bin-malformed" 1 "" "" "No merged PR associated"
run_case non-merge "$root" push refs/heads/main "$sha_nonmerge" "$tmp/pr-ident.json" "$tmp/bin" 1 "" "" "is not a merge of a pull request"

echo "ci_merge_decision regression: $pass passed, $fail failed"
echo "forged commit: $sha_forged (subject: $(git -C "$tmp/forged" log -1 --format=%s HEAD))"
[ "$fail" -eq 0 ]
