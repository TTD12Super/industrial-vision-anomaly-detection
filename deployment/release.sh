#!/usr/bin/env bash
# Linux host-side, digest-pinned Compose deploy/rollback. This script is not
# invoked by GitHub Actions and is not a live deployment automation hook.
set -Eeuo pipefail
umask 077

usage() {
  echo "Usage: sudo bash deployment/release.sh deploy BACKEND@sha256:... CADDY@sha256:... ENV_FILE STORAGE_ROOT STORAGE_UUID HTTPS_READINESS_URL ACCESS_CURL_CONFIG" >&2
  echo "   or: sudo bash deployment/release.sh rollback ENV_FILE STORAGE_ROOT STORAGE_UUID HTTPS_READINESS_URL ACCESS_CURL_CONFIG" >&2
  exit 64
}
[[ $# -ge 1 ]] || usage
action=$1; shift
case "$action" in
  deploy) [[ $# -eq 7 ]] || usage; requested_backend=$1; requested_caddy=$2; env_file=$3; storage_root=$4; storage_uuid=$5; readiness_url=$6; access_curl_config=$7 ;;
  rollback) [[ $# -eq 5 ]] || usage; requested_backend=; requested_caddy=; env_file=$1; storage_root=$2; storage_uuid=$3; readiness_url=$4; access_curl_config=$5 ;;
  *) usage ;;
esac

[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || { echo "Deployment runner must be Linux x86_64." >&2; exit 64; }
[[ ${EUID:-$(id -u)} -eq 0 ]] || { echo "Run as root so storage and Docker state checks are authoritative." >&2; exit 77; }
[[ -f "$env_file" && ! -L "$env_file" ]] || { echo "Protected Compose environment file is missing or redirected." >&2; exit 78; }
env_file=$(realpath -e -- "$env_file") || { echo "Protected Compose environment file cannot be resolved." >&2; exit 78; }
[[ -f "$access_curl_config" && ! -L "$access_curl_config" ]] || { echo "Access curl configuration is missing or redirected." >&2; exit 78; }
for file in "$env_file" "$access_curl_config"; do
  owner=$(stat -c '%u' -- "$file")
  mode=$(stat -c '%a' -- "$file")
  [[ $owner == 0 && $mode =~ ^[0-7]+$ ]] || { echo "Sensitive deployment file must be root-owned." >&2; exit 78; }
  (( (8#$mode & 0077) == 0 )) || { echo "Sensitive deployment file permissions must exclude group and other access." >&2; exit 78; }
done
while IFS= read -r line || [[ -n "$line" ]]; do
  [[ -z "$line" || "$line" == \#* || "$line" =~ ^[[:space:]]*header[[:space:]]*=[[:space:]]*\"(Cookie:[[:space:]]CF_Authorization=|CF-Access-Client-(Id|Secret):)[[:print:]]+\"[[:space:]]*$ ]] || {
    echo "Access curl config may contain only a Cloudflare Access session cookie or service-token headers." >&2; exit 78;
  }
done < "$access_curl_config"

compose_file=deployment/compose.yaml
mongo_network_overlay=deployment/compose.production.yaml
preflight=deployment/storage-preflight.sh
safe_stop_helper=deployment/systemd/inspectra_safe_stop.py
[[ -f "$compose_file" && -f "$mongo_network_overlay" && -f "$preflight" && -f "$safe_stop_helper" ]] || { echo "Run from the repository root with deployment files present." >&2; exit 78; }
compose() {
  docker compose --env-file "$env_file" -f "$compose_file" -f "$mongo_network_overlay" "$@"
}
python3 - "$readiness_url" <<'PY'
from urllib.parse import urlsplit
import sys
url = urlsplit(sys.argv[1])
if (url.scheme != "https" or not url.hostname or url.username or url.password
        or url.path not in ("", "/") or url.query or url.fragment):
    raise SystemExit("Readiness URL must be a fixed HTTPS origin without credentials, path, query, or fragment.")
PY
exec 9>/run/lock/inspectra-release.lock
flock -n 9 || { echo "Another deployment operation holds the release lock." >&2; exit 75; }

bash "$preflight" check "$storage_root" "$storage_uuid"
release_state="$storage_root/.inspectra-release-state"
[[ ! -L "$release_state" ]] || { echo "Refusing redirected release-state directory." >&2; exit 78; }
install -d -o root -g root -m 0700 -- "$release_state"
[[ $(stat -c '%u:%g:%a' "$release_state") == 0:0:700 ]] || { echo "Release state must be root-owned mode 0700." >&2; exit 78; }
state_file="$release_state/releases.json"
health_tmp=""
cleanup() { [[ -z "$health_tmp" ]] || rm -f "$health_tmp"; }
trap cleanup EXIT

validate_ref() {
  local component=$1 ref=$2
  [[ $ref =~ ^ghcr\.io/ttd12super/inspectra-${component}@sha256:[a-f0-9]{64}$ ]] || {
    echo "Refusing non-digest or unexpected $component image reference." >&2; return 1;
  }
}
read_pair() {
  python3 - "$state_file" "$1" <<'PY'
import json, re, sys
with open(sys.argv[1], encoding="utf-8") as stream: data = json.load(stream)
pair = data.get(sys.argv[2])
if not isinstance(pair, dict): raise SystemExit("Release checkpoint pair is missing")
for key, name in (("backend", "backend"), ("caddy", "caddy")):
    value = pair.get(key)
    if not isinstance(value, str) or not re.fullmatch(rf"ghcr\.io/ttd12super/inspectra-{name}@sha256:[a-f0-9]{{64}}", value):
        raise SystemExit("Invalid release checkpoint image reference")
    print(value)
PY
}
write_state() {
  python3 - "$release_state" "$1" "$2" "$3" "$4" <<'PY'
import json, os, sys, tempfile
root, backend, caddy, previous_backend, previous_caddy = sys.argv[1:]
if bool(previous_backend) != bool(previous_caddy):
    raise SystemExit("Previous release checkpoint must contain both images or neither")
data = {"current": {"backend": backend, "caddy": caddy},
        "previous": ({"backend": previous_backend, "caddy": previous_caddy}
                     if previous_backend else None)}
fd, name = tempfile.mkstemp(prefix=".release-", dir=root)
try:
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(data, stream, sort_keys=True); stream.write("\n")
        stream.flush(); os.fsync(stream.fileno())
    os.chmod(name, 0o600)
    os.replace(name, os.path.join(root, "releases.json"))
    dirfd = os.open(root, os.O_DIRECTORY)
    try: os.fsync(dirfd)
    finally: os.close(dirfd)
except BaseException:
    try: os.unlink(name)
    except FileNotFoundError: pass
    raise
PY
}

bootstrap=0
if [[ -e "$state_file" || -L "$state_file" ]]; then
  [[ -f "$state_file" && ! -L "$state_file" ]] || { echo "Release checkpoint is not a regular file." >&2; exit 78; }
  [[ $(stat -c '%u:%g:%a' "$state_file") == 0:0:600 ]] || { echo "Release checkpoint must be root-owned mode 0600." >&2; exit 78; }
  mapfile -t current_refs < <(read_pair current)
  [[ ${#current_refs[@]} -eq 2 ]] || { echo "No valid current release checkpoint." >&2; exit 78; }
  old_backend=${current_refs[0]}; old_caddy=${current_refs[1]}
else
  [[ "$action" == deploy ]] || { echo "Rollback requires an existing release checkpoint." >&2; exit 78; }
  bootstrap=1
  old_backend=""; old_caddy=""
fi
if [[ "$action" == deploy ]]; then
  validate_ref backend "$requested_backend"
  validate_ref caddy "$requested_caddy"
  new_backend=$requested_backend; new_caddy=$requested_caddy
else
  mapfile -t target_refs < <(read_pair previous)
  [[ ${#target_refs[@]} -eq 2 ]] || { echo "Invalid previous release checkpoint." >&2; exit 78; }
  new_backend=${target_refs[0]}; new_caddy=${target_refs[1]}
fi

validate_compose() {
  local backend=$1 caddy=$2 rendered
  rendered=$(INSPECTRA_RUNTIME_ENV_FILE="$env_file" INSPECTRA_BACKEND_IMAGE="$backend" INSPECTRA_CADDY_IMAGE="$caddy" \
    compose config --format json)
  printf '%s\n' "$rendered" | python3 deployment/ci/verify_compose_policy.py --require-private-mongodb
}
verify_mongo_network() {
  local actual
  actual=$(docker network inspect --format '{{.Name}}|{{.Driver}}|{{.Internal}}' inspectra-db-net) || {
    echo "Required existing MongoDB network inspectra-db-net is unavailable; refusing deployment." >&2
    return 1
  }
  [[ "$actual" == "inspectra-db-net|bridge|true" ]] || {
    echo "MongoDB network must be the existing internal bridge inspectra-db-net; refusing deployment." >&2
    return 1
  }
}
verify_mongo_network
validate_compose "$new_backend" "$new_caddy"
verify_pair_revision() {
  local backend=$1 caddy=$2 backend_revision caddy_revision
  backend_revision=$(docker image inspect --format '{{ index .Config.Labels "org.opencontainers.image.revision" }}' "$backend")
  caddy_revision=$(docker image inspect --format '{{ index .Config.Labels "org.opencontainers.image.revision" }}' "$caddy")
  [[ "$backend_revision" =~ ^[0-9a-f]{40}$ && "$caddy_revision" =~ ^[0-9a-f]{40}$ \
      && "$backend_revision" == "$caddy_revision" ]] || {
    echo "Backend and Caddy images do not form a complete same-source release pair; refusing activation." >&2
    return 1
  }
}
wait_health() {
  local backend=$1 caddy=$2 deadline=$((SECONDS + 300)) service id status all_healthy
  while (( SECONDS < deadline )); do
    all_healthy=1
    for service in backend caddy; do
      id=$(INSPECTRA_BACKEND_IMAGE="$backend" INSPECTRA_CADDY_IMAGE="$caddy" \
        INSPECTRA_RUNTIME_ENV_FILE="$env_file" compose ps -q "$service")
      if [[ -z "$id" ]]; then all_healthy=0; continue; fi
      status=$(docker inspect --format '{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}' "$id")
      if [[ "$status" != healthy ]]; then
        if [[ "$status" == unhealthy || "$status" == exited || "$status" == dead ]]; then return 1; fi
        all_healthy=0
      fi
    done
    if (( all_healthy )); then return 0; fi
    sleep 3
  done
  echo "Service liveness health checks did not become healthy before timeout." >&2
  return 1
}
wait_authenticated_readiness() {
  local url=${readiness_url%/}/api/health status attempt remaining request_timeout
  local deadline=$((SECONDS + 300))
  health_tmp=$(mktemp /run/inspectra-health.XXXXXX)
  chmod 0600 "$health_tmp"
  for ((attempt=0; attempt<60; attempt++)); do
    remaining=$((deadline - SECONDS))
    (( remaining > 0 )) || break
    request_timeout=12
    (( remaining < request_timeout )) && request_timeout=$remaining
    status=$(curl --config "$access_curl_config" --max-time "$request_timeout" --silent --show-error \
      --output "$health_tmp" --write-out '%{http_code}' "$url" 2>/dev/null || true)
    if [[ "$status" == 200 ]] && python3 - "$health_tmp" <<'PY'
import json, sys
try:
    with open(sys.argv[1], encoding="utf-8") as stream: data = json.load(stream)
    ai = data.get("ai") or {}
    ok = (data.get("status") == "ok" and data.get("database") == "connected"
          and ai.get("ready") is True and ai.get("deployment_authorized") is True
          and ai.get("integrity_verified") is True)
except Exception:
    ok = False
raise SystemExit(0 if ok else 1)
PY
    then
      rm -f "$health_tmp"; health_tmp=""
      return 0
    fi
    remaining=$((deadline - SECONDS))
    (( remaining > 0 )) || break
    (( remaining < 5 )) && sleep "$remaining" || sleep 5
  done
  rm -f "$health_tmp"; health_tmp=""
  echo "Authenticated application readiness did not pass; response body withheld." >&2
  return 1
}
apply_pair() {
  local backend=$1 caddy=$2
  if ! INSPECTRA_RUNTIME_ENV_FILE="$env_file" INSPECTRA_BACKEND_IMAGE="$backend" INSPECTRA_CADDY_IMAGE="$caddy" \
    timeout --signal=TERM --kill-after=20s 600s \
    docker compose --env-file "$env_file" -f "$compose_file" -f "$mongo_network_overlay" pull backend caddy; then
    echo "Image pull failed; this pair was not activated." >&2; return 1
  fi
  if ! docker image inspect "$backend" >/dev/null || ! docker image inspect "$caddy" >/dev/null; then
    echo "Required digest image is not present after pull; this pair was not activated." >&2; return 1
  fi
  if ! verify_pair_revision "$backend" "$caddy"; then
    echo "Source-revision validation failed; this pair was not activated." >&2; return 1
  fi
  if ! INSPECTRA_RUNTIME_ENV_FILE="$env_file" INSPECTRA_BACKEND_IMAGE="$backend" INSPECTRA_CADDY_IMAGE="$caddy" \
    timeout --signal=TERM --kill-after=20s 120s \
    docker compose --env-file "$env_file" -f "$compose_file" -f "$mongo_network_overlay" up --detach --no-build; then
    echo "Compose activation failed for this image pair." >&2; return 1
  fi
  if ! wait_health "$backend" "$caddy"; then
    echo "Service liveness verification failed." >&2; return 1
  fi
  if ! wait_authenticated_readiness; then
    echo "Authenticated application readiness failed." >&2; return 1
  fi
  return 0
}

# Close application admission only after holding the shared release/start lock.
# The host helper drains request, training, and evaluation leases and fails
# closed if persistent workload state cannot be established as idle.
if ! python3 "$safe_stop_helper" maintenance-begin; then
  echo "Release refused: Inspectra lifecycle work did not drain safely." >&2
  exit 75
fi

if apply_pair "$new_backend" "$new_caddy"; then
  if write_state "$new_backend" "$new_caddy" "$old_backend" "$old_caddy"; then
    if ! python3 "$safe_stop_helper" open-admission; then
      echo "Release is healthy but lifecycle admission remains closed; operator recovery is required." >&2
      exit 70
    fi
    if (( bootstrap )); then
      echo "Initial release recorded only after liveness and authenticated readiness passed; persistent storage was retained."
    else
      echo "Release accepted by liveness and authenticated readiness; persistent storage was retained."
    fi
    exit 0
  fi
  echo "Release state could not be recorded after readiness; attempting to restore the previously recorded image pair." >&2
  if (( bootstrap )); then
    echo "Initial deployment is healthy but has no release checkpoint; preserve state and initialize it only after operator review." >&2
    exit 70
  fi
  if apply_pair "$old_backend" "$old_caddy"; then
    if ! python3 "$safe_stop_helper" open-admission; then
      echo "Previous release was restored but lifecycle admission remains closed; operator recovery is required." >&2
      exit 70
    fi
    echo "Previous release restored after checkpoint-write failure; persistent storage was retained." >&2
    exit 1
  fi
  echo "Checkpoint write and automatic image rollback both failed. Preserve persistent state and investigate." >&2
  exit 70
fi

if (( bootstrap )); then
  echo "Initial deployment failed readiness; no release checkpoint was recorded and no prior pair exists for automatic rollback. Preserve state and investigate." >&2
  exit 1
fi

echo "New image pair failed health/readiness; restoring previous image digests." >&2
if apply_pair "$old_backend" "$old_caddy"; then
  if ! python3 "$safe_stop_helper" open-admission; then
    echo "Previous release is healthy but lifecycle admission remains closed; operator recovery is required." >&2
    exit 70
  fi
  echo "Previous release restored and authenticated readiness passed. Persistent storage was not altered." >&2
  exit 1
fi
echo "Automatic image rollback did not pass health/readiness. Preserve state and investigate; no storage restore was attempted." >&2
exit 70
