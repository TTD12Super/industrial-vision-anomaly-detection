#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "usage: $0 smoke|metadata IMAGE [EXPECTED_REVISION]" >&2
  exit 2
}

[[ $# -ge 2 && $# -le 3 ]] || usage
mode=$1
image=$2
expected_revision=${3:-}

case "$mode" in
  smoke)
    docker run --rm --network none --read-only --user 10001:10001 \
      --cap-drop ALL --security-opt no-new-privileges:true \
      --tmpfs /tmp:rw,size=2g,mode=1777,uid=10001,gid=10001 \
      --tmpfs /var/lib/inspectra/predictions:rw,size=32m,mode=0700,uid=10001,gid=10001 \
      --tmpfs /var/lib/inspectra/management:rw,size=32m,mode=0700,uid=10001,gid=10001 \
      --tmpfs /var/cache/inspectra/dinov2:rw,size=32m,mode=0700,uid=10001,gid=10001 \
      --tmpfs /var/tmp/inspectra:rw,size=32m,mode=0700,uid=10001,gid=10001 \
      --mount "type=bind,source=$PWD/deployment/ci,target=/ci,readonly" \
      --env PYTHONDONTWRITEBYTECODE=1 --env TMPDIR=/tmp \
      --env "INSPECTRA_CI_CLEAN_LEDGER=${INSPECTRA_CI_CLEAN_LEDGER:-0}" \
      --env TORCH_HOME=/tmp/torch --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
      --entrypoint python "$image" /ci/verify_backend_image.py
    ;;
  metadata)
    test "$(docker image inspect --format '{{.Os}}/{{.Architecture}}' "$image")" = linux/amd64
    test "$(docker image inspect --format '{{.Config.User}}' "$image")" = 10001:10001
    command=$(docker image inspect --format '{{json .Config.Entrypoint}} {{json .Config.Cmd}}' "$image")
    grep -q '"1"' <<<"$command"
    ! grep -q -- '--reload' <<<"$command"
    if [[ -n "$expected_revision" ]]; then
      test "$(docker image inspect --format '{{ index .Config.Labels "org.opencontainers.image.revision" }}' "$image")" = "$expected_revision"
    fi
    if docker history --no-trunc "$image" | grep -Eiq '(INSPECTRA_ADMIN_TOKEN|CF-Access-Client-Secret|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{20,}|BEGIN (RSA|OPENSSH|EC) PRIVATE KEY)'; then
      echo 'Credential-like material found in Backend image history.' >&2
      exit 1
    fi
    echo "Backend image metadata/security checks passed: $image"
    ;;
  *)
    usage
    ;;
esac
