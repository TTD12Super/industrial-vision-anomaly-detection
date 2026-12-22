#!/usr/bin/env bash
set -euo pipefail

repo=TTD12Super/industrial-vision-anomaly-detection
branch=release/inspectra-task3-1
source=ad14b06d37cc694fac3c875e47d3459665edc6b0
original=51118968113
workflow_id=447987656
backend_digest=sha256:01335c4ae0f2989f542ea83a2fa0a5c28570ff58132281d39f9c4b84629f1ef8
backend_config=sha256:9fe2e9fa601fef90bb280a0d6a0eb532f3f0dcea29dae7523e9fb7b44b7d8ebf
original_caddy_config=sha256:dda68b360bda64e5f7604de28a77782e4ca7afe158bbe7f1827969ad9ab4a454
caddy="ghcr.io/ttd12super/inspectra-caddy:sha-$source"
evidence="$RUNNER_TEMP/release-j-caddy-evidence.json"
[[ "$GITHUB_REF" == "refs/heads/$branch" && "$GITHUB_EVENT_NAME" == workflow_dispatch ]]
git merge-base --is-ancestor "$source" "$GITHUB_SHA"

verify_original() {
  gh api "repos/$repo/actions/runs/$original/attempts/1" |
    jq -e --arg sha "$source" --arg branch "$branch" --argjson workflow "$workflow_id" '
      .head_sha == $sha and .head_branch == $branch and .event == "workflow_dispatch" and
      .workflow_id == $workflow and .conclusion == "failure"' >/dev/null
  gh api "repos/$repo/actions/runs/$original/attempts/1/jobs" |
    jq -e '
      any(.jobs[]; .id == 157859193208 and .name == "Frontend tests (read-only)" and .conclusion == "success") and
      any(.jobs[]; .id == 157859376479 and .name == "Qualify then publish immutable image digests" and .conclusion == "failure" and
        (.steps as $steps |
          (["Enforce source, architecture, runner, and disk preflight", "Reject any pre-existing source-commit image tags",
            "Render and verify production Compose boundary", "Build clean Backend runtime and test images",
            "Verify Backend runtime imports and writable paths", "Verify Backend image metadata and history security",
            "Run focused synthetic regression suites in test image", "Run standard-library deployment backup and Compose policy tests",
            "Validate Caddy configuration", "Verify Caddy image security metadata and contents"] |
           all(.[]; . as $name | any($steps[]; .name == $name and .conclusion == "success"))) and
          any($steps[]; .name == "Push qualified immutable tags and record registry digests" and .conclusion == "failure") and
          any($steps[]; .name == "Upload qualified release pair" and .conclusion == "skipped")))' >/dev/null
}

verify_backend() {
  [[ "$(python3 deployment/ci/read_release_j_manifest.py backend)" == "$backend_digest $backend_config" ]]
}

verify_prior_caddy() {
  local config=$1 entry run name control dir
  [[ "$config" == "$original_caddy_config" ]] && return 0
  local prefix="inspectra-release-j-caddy-checked-${config#sha256:}-"
  entry=$(gh api --method GET "repos/$repo/actions/artifacts" -f per_page=100 |
    jq -rc --arg prefix "$prefix" --arg branch "$branch" '
      [.artifacts[] | select(.expired == false and (.name | startswith($prefix)) and
                            .workflow_run.head_branch == $branch)][0] // empty')
  [[ -n "$entry" ]] || { echo "Existing Caddy tag lacks trusted qualification evidence." >&2; return 1; }
  run=$(jq -r '.workflow_run.id' <<<"$entry")
  name=$(jq -r '.name' <<<"$entry")
  [[ "$run" =~ ^[0-9]+$ && "$name" =~ ^inspectra-release-j-caddy-checked-[a-f0-9]{64}-[0-9]+$ ]]
  control=$(gh api "repos/$repo/actions/runs/$run" | jq -er --arg branch "$branch" --argjson workflow "$workflow_id" '
    select(.head_branch == $branch and .event == "workflow_dispatch" and
           .workflow_id == $workflow and .status == "completed") | .head_sha')
  [[ "$control" =~ ^[a-f0-9]{40}$ ]]
  git merge-base --is-ancestor "$control" "$GITHUB_SHA"
  gh api "repos/$repo/actions/runs/$run/jobs" |
    jq -e 'any(.jobs[]; .name == "Recover immutable Release J image pair" and
      any(.steps[]; .name == "Upload checked Caddy identity" and .conclusion == "success"))' >/dev/null
  dir=$(mktemp -d "$RUNNER_TEMP/caddy-evidence.XXXXXX")
  gh run download "$run" --repo "$repo" --name "$name" --dir "$dir"
  jq -e --arg source "$source" --arg config "$config" --argjson original "$original" '
    .source_revision == $source and .caddy_config == $config and .qualification_run == $original
  ' "$dir/release-j-caddy-evidence.json" >/dev/null
}

prepare() {
  local result status config source_tree builder
  verify_original
  verify_backend
  if result=$(python3 deployment/ci/read_release_j_manifest.py caddy); then
    read -r _ config <<<"$result"
    verify_prior_caddy "$config"
  else
    status=$?
    [[ "$status" == 3 ]] || return "$status"
    source_tree="$RUNNER_TEMP/release-j-qualified-source"
    git worktree add --detach "$source_tree" "$source"
    builder="inspectra-recover-j-$GITHUB_RUN_ID"
    docker buildx create --name "$builder" --driver docker-container --use
    printf '%s\n' "$builder" > "$RUNNER_TEMP/inspectra-recovery-builder"
    docker buildx inspect --bootstrap
    (
      cd "$source_tree"
      bash deployment/ci/run_build_with_disk_guard.sh caddy 4294967296 -- \
        docker buildx build --load --platform linux/amd64 --label "org.opencontainers.image.source=https://github.com/$repo" \
          --label "org.opencontainers.image.revision=$source" --tag "$caddy" -f deployment/Dockerfile.caddy .
    )
    bash deployment/ci/verify_caddy_image.sh validation "$caddy"
    bash deployment/ci/verify_caddy_image.sh metadata "$caddy" "$source"
    config=$(docker image inspect --format '{{.Id}}' "$caddy")
  fi
  [[ "$config" =~ ^sha256:[a-f0-9]{64}$ ]]
  jq -n --arg source "$source" --arg config "$config" --argjson original "$original" \
    '{source_revision:$source,caddy_config:$config,qualification_run:$original}' > "$evidence"
  printf 'config_hex=%s\n' "${config#sha256:}" >> "$GITHUB_OUTPUT"
}

publish() {
  local config result status attempt manifest actual
  verify_backend
  config=$(jq -er --arg source "$source" --argjson original "$original" '
    select(.source_revision == $source and .qualification_run == $original) | .caddy_config' "$evidence")
  [[ "$config" =~ ^sha256:[a-f0-9]{64}$ ]]
  # Every retry reconciles the source tag first. A matching manifest after a failed
  # push is accepted; an unexpected manifest or an unknown registry state stops.
  for attempt in 1 2 3 4; do
    if result=$(python3 deployment/ci/read_release_j_manifest.py caddy); then
      read -r manifest actual <<<"$result"
      [[ "$actual" == "$config" ]] || { echo "Caddy tag conflicts with the qualified image." >&2; return 1; }
      break
    else
      status=$?
      [[ "$status" == 3 ]] || return "$status"
    fi
    [[ "$attempt" != 4 ]] || { echo "Caddy tag is still missing after three attempts." >&2; return 1; }
    [[ "$(docker image inspect --format '{{.Id}}' "$caddy")" == "$config" ]]
    timeout -k 5s 120s docker push "$caddy" || echo "Push attempt $attempt failed; reconciling the registry tag."
    sleep "$((attempt * 3))"
  done
  [[ "$manifest" =~ ^sha256:[a-f0-9]{64}$ ]]
  verify_backend
  [[ "$(python3 deployment/ci/read_release_j_manifest.py caddy)" == "$manifest $config" ]]
  jq -n --arg source "$source" --arg backend "$backend_digest" --arg caddy "$manifest" \
    --argjson original "$original" \
    '{source_revision:$source,backend:$backend,caddy:$caddy,qualification_run:$original}' \
    > "$RUNNER_TEMP/inspectra-release-pair.json"
  printf 'Recovered Release J source %s\nBackend: %s\nCaddy: %s\n' "$source" "$backend_digest" "$manifest"
}

case ${1:-} in
  prepare) prepare ;;
  publish) publish ;;
  *) exit 64 ;;
esac
