#!/usr/bin/env bash
# Decide what a ci.yml trigger needs. Called by the `classify` job for every trigger.
# Writes `checks` and `artifacts` to $GITHUB_OUTPUT when set (and echoes them as DECISION lines).
# Fail closed: an unknown event, missing input, API error/malformed response, a push that is not the
# merge commit of a merged PR, or an unreadable second parent all exit non-zero without emitting outputs.
set -euo pipefail

emit() {
  local key="$1" value="$2"
  if [ -n "${GITHUB_OUTPUT:-}" ]; then
    printf '%s=%s\n' "$key" "$value" >> "$GITHUB_OUTPUT"
  fi
  printf 'DECISION %s=%s\n' "$key" "$value"
}

event="${EVENT:-}"
ref="${REF:-}"

if [ "$event" = "pull_request" ]; then
  emit checks true
  emit artifacts false
  echo "PR run: full checks, no artifacts"
  exit 0
fi
if [ "$event" = "workflow_dispatch" ]; then
  emit checks true
  if [ "$ref" = "refs/heads/main" ]; then
    emit artifacts true
    echo "On-demand dispatch on main: full checks and two release artifacts"
  else
    emit artifacts false
    echo "On-demand dispatch off main: full checks, no artifacts"
  fi
  exit 0
fi
if [ "$event" != "push" ]; then
  echo "::error::Unknown event '$event'; failing closed." >&2
  exit 1
fi

sha="${GITHUB_SHA:-}"
repo="${GITHUB_REPOSITORY:-}"
if [ -z "$sha" ] || [ -z "$repo" ]; then
  echo "::error::Push classification needs GITHUB_SHA and GITHUB_REPOSITORY." >&2
  exit 1
fi

# Cheap local shape checks first, then the authoritative GitHub API association.
subject="$(git log -1 --format=%s "$sha")"
if ! printf '%s' "$subject" | grep -Eq '^Merge pull request #[0-9]+ from '; then
  echo "::error::Push to main is not a merge of a pull request ('$subject'). Direct pushes must go through a reviewed PR." >&2
  exit 1
fi
if [ "$(git rev-list --parents -n 1 "$sha" | awk '{print NF}')" -lt 3 ] || ! git cat-file -e "${sha}^2^{commit}" 2>/dev/null; then
  echo "::error::PR-merge subject but the second parent is unavailable; failing closed." >&2
  exit 1
fi

# The subject alone can be forged in a local merge. Require a PR that GitHub records as merged into THIS sha:
# the endpoint also returns the PR-head commit, so merge_commit_sha == GITHUB_SHA is essential.
if ! command -v gh >/dev/null 2>&1; then
  echo "::error::gh is unavailable; cannot verify the merged-PR association." >&2
  exit 1
fi
filter='[.[] | select(.merged_at != null and .merge_commit_sha == "'"$sha"'")] | length'
if ! count="$(gh api "repos/$repo/commits/$sha/pulls" --jq "$filter")"; then
  echo "::error::GitHub API association check failed for $sha; failing closed." >&2
  exit 1
fi
if ! printf '%s' "$count" | grep -Eq '^[0-9]+$' || [ "$count" -lt 1 ]; then
  echo "::error::No merged PR associated with $sha (API count '$count'); failing closed." >&2
  exit 1
fi
echo "Verified merged PR association for $sha ($count match(es))."

# Only after the association is proven does the tree comparison decide whether post-merge checks are needed.
tree="$(git rev-parse "${sha}^{tree}")"
pr_tree="$(git rev-parse "${sha}^2^{tree}")"
emit artifacts false
if [ "$tree" = "$pr_tree" ]; then
  emit checks false
  echo "Merge $(git rev-parse --short "$sha") tree equals tested PR head $(git rev-parse --short "${sha}^2"); skipping build/test."
else
  emit checks true
  echo "Merge $(git rev-parse --short "$sha") tree differs from PR head $(git rev-parse --short "${sha}^2"): $(git diff --shortstat "${sha}^2" "$sha"). Running full checks."
fi
