#!/usr/bin/env bash
set -Eeuo pipefail
source_revision=${1:?source revision required}
[[ $source_revision =~ ^[a-f0-9]{40}$ ]] || { echo "Invalid source revision." >&2; exit 64; }
git merge-base --is-ancestor "$source_revision" "$GITHUB_SHA" || {
  echo "Source is not in the approved release history." >&2; exit 1;
}
repo=TTD12Super/industrial-vision-anomaly-detection
run_id=$(gh api --method GET "repos/$repo/actions/workflows/release-images.yml/runs" \
  -f "head_sha=$source_revision" -f status=success -f event=workflow_dispatch -f per_page=100 |
  jq -r --arg sha "$source_revision" '[.workflow_runs[] | select(.head_sha == $sha and .head_branch == "release/inspectra-task3-1" and .conclusion == "success")][0].id // empty')
[[ $run_id =~ ^[0-9]+$ ]] || { echo "No successful protected release run for this revision." >&2; exit 1; }
gh api --method GET "repos/$repo/actions/runs/$run_id/jobs" -f per_page=100 |
  jq -e 'any(.jobs[]; .name == "Qualify then publish immutable image digests" and .conclusion == "success")' >/dev/null
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
gh run download "$run_id" --repo "$repo" --name "inspectra-release-pair-$source_revision" --dir "$scratch"
file="$scratch/inspectra-release-pair.json"
jq -e --arg sha "$source_revision" '
  .source_revision == $sha and
  (.backend | type == "string" and test("^sha256:[a-f0-9]{64}$")) and
  (.caddy | type == "string" and test("^sha256:[a-f0-9]{64}$"))
' "$file" >/dev/null
printf 'backend=%s\ncaddy=%s\n' "$(jq -r '.backend | sub("^sha256:"; "")' "$file")" \
  "$(jq -r '.caddy | sub("^sha256:"; "")' "$file")" >> "${GITHUB_OUTPUT:?}"
