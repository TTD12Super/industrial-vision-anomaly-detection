#!/usr/bin/env bash
set -euo pipefail
ref=${1:?expected fully-qualified GHCR reference}
set +e
output=$(docker manifest inspect "$ref" 2>&1)
status=$?
set -e
if (( status == 0 )); then
  echo "Refusing to overwrite existing GHCR manifest: $ref" >&2
  exit 1
fi
if grep -Eqi 'manifest unknown|name unknown|no such manifest' <<<"$output"; then
  echo "No existing manifest for source tag: $ref"
  exit 0
fi
echo "Cannot verify GHCR tag absence; publication refused." >&2
exit 2
