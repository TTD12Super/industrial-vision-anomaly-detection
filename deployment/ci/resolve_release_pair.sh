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
recovery=false
if [[ -z "$run_id" && "$source_revision" == ad14b06d37cc694fac3c875e47d3459665edc6b0 ]]; then
  candidates=$(gh api --method GET "repos/$repo/actions/workflows/release-images.yml/runs" \
    -f branch=release/inspectra-task3-1 -f status=success -f event=workflow_dispatch -f per_page=100 |
    jq -r '.workflow_runs[] | select(.head_branch == "release/inspectra-task3-1" and
      .event == "workflow_dispatch" and .conclusion == "success") | [.id, .head_sha] | @tsv')
  while read -r id control_sha; do
    [[ "$id" =~ ^[0-9]+$ && "$control_sha" =~ ^[a-f0-9]{40}$ ]] || continue
    git merge-base --is-ancestor "$source_revision" "$control_sha" || continue
    git merge-base --is-ancestor "$control_sha" "$GITHUB_SHA" || continue
    if gh api "repos/$repo/actions/runs/$id/jobs" |
      jq -e 'any(.jobs[]; .name == "Recover immutable Release J image pair" and .conclusion == "success" and
        any(.steps[]; .name == "Upload qualified Release J pair" and .conclusion == "success"))' >/dev/null; then
      run_id=$id
      recovery=true
      break
    fi
  done <<<"$candidates"
fi
[[ $run_id =~ ^[0-9]+$ ]] || { echo "No successful protected release run for this revision." >&2; exit 1; }
if [[ "$recovery" == false ]]; then
  gh api --method GET "repos/$repo/actions/runs/$run_id/jobs" -f per_page=100 |
    jq -e 'any(.jobs[]; .name == "Qualify then publish immutable image digests" and .conclusion == "success")' >/dev/null
fi
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
gh run download "$run_id" --repo "$repo" --name "inspectra-release-pair-$source_revision" --dir "$scratch"
file="$scratch/inspectra-release-pair.json"
jq -e --arg sha "$source_revision" '
  .source_revision == $sha and
  (.backend | type == "string" and test("^sha256:[a-f0-9]{64}$")) and
  (.caddy | type == "string" and test("^sha256:[a-f0-9]{64}$"))
' "$file" >/dev/null
if [[ "$recovery" == true ]]; then
  jq -e '.qualification_run == 51118968113 and
    .backend == "sha256:01335c4ae0f2989f542ea83a2fa0a5c28570ff58132281d39f9c4b84629f1ef8"' "$file" >/dev/null
fi
printf 'backend=%s\ncaddy=%s\n' "$(jq -r '.backend | sub("^sha256:"; "")' "$file")" \
  "$(jq -r '.caddy | sub("^sha256:"; "")' "$file")" >> "${GITHUB_OUTPUT:?}"
