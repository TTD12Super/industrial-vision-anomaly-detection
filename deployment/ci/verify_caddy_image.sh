#!/usr/bin/env bash
set -euo pipefail
mode=${1:?validation or metadata required}
caddy=${2:?Caddy image required}
docker_args=(--rm --network none --read-only --user 10001:10001
  --cap-drop ALL --security-opt no-new-privileges:true)
case "$mode" in
  validation)
    docker run "${docker_args[@]}" --tmpfs /tmp:rw,size=64m,mode=1777,uid=10001,gid=10001 \
      --env XDG_DATA_HOME=/tmp/caddy-data --env XDG_CONFIG_HOME=/tmp/caddy-config \
      --entrypoint caddy "$caddy" validate --config /etc/caddy/Caddyfile --adapter caddyfile
    ;;
  metadata)
    source=${3:?source revision required}
    test "$(docker image inspect --format '{{.Os}}/{{.Architecture}}' "$caddy")" = linux/amd64
    test "$(docker image inspect --format '{{.Config.User}}' "$caddy")" = 10001:10001
    test "$(docker image inspect --format '{{ index .Config.Labels "org.opencontainers.image.revision" }}' "$caddy")" = "$source"
    test "$(docker image inspect --format '{{json .Config.Entrypoint}} {{json .Config.Cmd}}' "$caddy" | grep -c caddy)" -ge 1
    docker run "${docker_args[@]}" --entrypoint sh "$caddy" -ec \
      'test -s /srv/index.html; test -d /srv/src; ! find /srv -type f \( -name "*.pem" -o -name "*.key" -o -name "*.sqlite" -o -name "*.db" -o -name "*.pt" -o -name "*.pth" \) -print -quit | grep -q .'
    history=$(docker history --no-trunc "$caddy")
    if grep -Eiq '(INSPECTRA_ADMIN_TOKEN|CF-Access-Client-Secret|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{20,}|BEGIN (RSA|OPENSSH|EC) PRIVATE KEY)' <<<"$history"; then
      echo 'Credential-like material found in Caddy image history.' >&2
      exit 1
    fi
    ;;
  *) exit 64 ;;
esac
