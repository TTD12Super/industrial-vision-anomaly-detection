#!/usr/bin/env bash
# Linux host-side, digest-pinned Compose deploy/rollback.
set -Eeuo pipefail
umask 077
SECONDS=0
preflight_deadline=1200
preflight_active=1
activation_uncertain=0

usage() {
  echo "Usage: sudo bash deployment/release.sh deploy BACKEND@sha256:... CADDY@sha256:... ENV_FILE STORAGE_ROOT STORAGE_UUID HTTPS_READINESS_URL ACCESS_CURL_CONFIG" >&2
  echo "   or: sudo bash deployment/release.sh rollback ENV_FILE STORAGE_ROOT STORAGE_UUID HTTPS_READINESS_URL ACCESS_CURL_CONFIG" >&2
  echo "   or: approved local recover-forward with the deploy arguments and exact approved source revision" >&2
  exit 64
}
[[ $# -ge 1 ]] || usage
action=$1; shift
case "$action" in
  deploy|recover-forward) [[ $# -eq 7 ]] || usage; requested_backend=$1; requested_caddy=$2; env_file=$3; storage_root=$4; storage_uuid=$5; readiness_url=$6; access_curl_config=$7 ;;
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
recovery_authority=/etc/inspectra/recovery-authority
compose_files=(-f "$compose_file" -f "$mongo_network_overlay")
if [[ "$action" == recover-forward || -e "$recovery_authority" || -L "$recovery_authority" ]]; then
  compose_files+=(-f deployment/compose.recovery.yaml)
fi
preflight=deployment/storage-preflight.sh
safe_stop_helper=deployment/systemd/inspectra_safe_stop.py
[[ -f "$compose_file" && -f "$mongo_network_overlay" && -f "$preflight" && -f "$safe_stop_helper" ]] || { echo "Run from the repository root with deployment files present." >&2; exit 78; }
bounded() {
  local limit=$1 grace=$2 remaining
  shift 2
  if (( preflight_active )); then
    remaining=$((preflight_deadline - SECONDS - grace))
    (( remaining > 0 )) || return 124
    (( limit <= remaining )) || limit=$remaining
  fi
  timeout --signal=TERM --kill-after="${grace}s" "${limit}s" "$@"
}
docker_check() { bounded 10 2 docker "$@"; }
compose() {
  bounded 15 2 docker compose --env-file "$env_file" "${compose_files[@]}" "$@"
}
bounded 15 2 python3 - "$readiness_url" <<'PY'
from urllib.parse import urlsplit
import sys
url = urlsplit(sys.argv[1])
if (url.scheme != "https" or not url.hostname or url.username or url.password
        or url.path not in ("", "/") or url.query or url.fragment):
    raise SystemExit("Readiness URL must be a fixed HTTPS origin without credentials, path, query, or fragment.")
PY
exec 9>/run/lock/inspectra-release.lock
flock -n 9 || { echo "Another deployment operation holds the release lock." >&2; exit 75; }
if [[ -e /etc/inspectra/clean-host.json || -L /etc/inspectra/clean-host.json ]]; then
  echo "Legacy deployment and recovery are unavailable on a dedicated clean host." >&2
  exit 78
fi

bounded 30 2 bash "$preflight" check "$storage_root" "$storage_uuid"
release_state="$storage_root/.inspectra-release-state"
[[ ! -L "$release_state" ]] || { echo "Refusing redirected release-state directory." >&2; exit 78; }
install -d -o root -g root -m 0700 -- "$release_state"
[[ $(stat -c '%u:%g:%a' "$release_state") == 0:0:700 ]] || { echo "Release state must be root-owned mode 0700." >&2; exit 78; }
state_file="$release_state/releases.json"
health_tmp=""
recovery_unit=""
cleanup() {
  if [[ -n "$recovery_unit" ]]; then
    timeout -k 3 15 systemctl stop "$recovery_unit" >/dev/null 2>&1 || true
  fi
  [[ -z "$health_tmp" ]] || rm -f "$health_tmp"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

validate_ref() {
  local component=$1 ref=$2
  [[ $ref =~ ^ghcr\.io/ttd12super/inspectra-${component}@sha256:[a-f0-9]{64}$ ]] || {
    echo "Refusing non-digest or unexpected $component image reference." >&2; return 1;
  }
}
read_pair() {
  bounded 15 2 python3 - "$state_file" "$1" <<'PY'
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
release_control() { bounded 30 5 python3 deployment/release_state.py "$@"; }
if [[ "$action" != recover-forward ]]; then
  # Keep the release lock across the ownership check and ordinary journal creation.
  bounded 10 2 python3 "$safe_stop_helper" require-ordinary-admission || exit 75
  release_control clear "$release_state" || exit 70
fi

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
if [[ "$action" == deploy || "$action" == recover-forward ]]; then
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
  local policy=(--require-private-mongodb)
  if [[ ${#compose_files[@]} -gt 4 ]]; then policy+=(--require-recovery-authority); fi
  rendered=$(INSPECTRA_RUNTIME_ENV_FILE="$env_file" INSPECTRA_BACKEND_IMAGE="$backend" INSPECTRA_CADDY_IMAGE="$caddy" \
    compose config --format json)
  printf '%s\n' "$rendered" | bounded 15 2 python3 deployment/ci/verify_compose_policy.py "${policy[@]}"
}
verify_mongo_network() {
  local actual
  actual=$(docker_check network inspect --format '{{.Name}}|{{.Driver}}|{{.Internal}}' inspectra-db-net) || {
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
  backend_revision=$(docker_check image inspect --format '{{ index .Config.Labels "org.opencontainers.image.revision" }}' "$backend") || return 1
  caddy_revision=$(docker_check image inspect --format '{{ index .Config.Labels "org.opencontainers.image.revision" }}' "$caddy") || return 1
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
        INSPECTRA_RUNTIME_ENV_FILE="$env_file" compose ps -q "$service") || return 1
      if [[ -z "$id" ]]; then all_healthy=0; continue; fi
      status=$(docker_check inspect --format '{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}' "$id") || return 1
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
    if [[ "$status" == 200 ]] && bounded 5 2 python3 - "$health_tmp" <<'PY'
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
prepare_pair() {
  local backend=$1 caddy=$2
  if ! INSPECTRA_RUNTIME_ENV_FILE="$env_file" INSPECTRA_BACKEND_IMAGE="$backend" INSPECTRA_CADDY_IMAGE="$caddy" \
    bounded 600 20 \
    docker compose --env-file "$env_file" "${compose_files[@]}" pull backend caddy; then
    echo "Image pull failed; this pair was not activated." >&2; return 1
  fi
  if ! docker_check image inspect "$backend" >/dev/null || ! docker_check image inspect "$caddy" >/dev/null; then
    echo "Required digest image is not present after pull; this pair was not activated." >&2; return 1
  fi
  if ! verify_pair_revision "$backend" "$caddy"; then
    echo "Source-revision validation failed; this pair was not activated." >&2; return 1
  fi
  if ! bounded 40 5 python3 "$safe_stop_helper" verify-image "$backend" "$env_file"; then
    echo "Backend lifecycle compatibility failed; this pair was not activated." >&2; return 1
  fi
  if [[ ${INSPECTRA_REQUIRE_MACHINE_READINESS:-0} == 1 ]]; then
    if ! bounded 45 5 docker run --rm --pull never --network none \
      --read-only --user 10001:10001 --cap-drop ALL --security-opt no-new-privileges:true \
      --env-file "$env_file" --entrypoint python "$backend" -c \
      'from backend.security.access import require_health_identity; from backend.config import get_settings; assert get_settings().access_readiness_service_ids'; then
      echo "Backend machine-readiness compatibility failed; this pair was not activated." >&2; return 1
    fi
  fi
}

verify_maintenance_runtime() {
  bounded 40 5 python3 "$safe_stop_helper" verify-maintenance-image "$1" "$env_file"
}

verify_running_pair() {
  local backend=$1 caddy=$2 service expected id actual
  for service in backend caddy; do
    if [[ $service == backend ]]; then expected=$backend; else expected=$caddy; fi
    id=$(INSPECTRA_RUNTIME_ENV_FILE="$env_file" INSPECTRA_BACKEND_IMAGE="$backend" INSPECTRA_CADDY_IMAGE="$caddy" compose ps -q "$service") || return 1
    [[ -n $id && $id != *$'\n'* ]] || return 1
    actual=$(docker_check inspect --format '{{.State.Running}}|{{.Config.Image}}' "$id") || return 1
    [[ $actual == "true|$expected" ]] || return 1
  done
}

apply_pair() {
  local backend=$1 caddy=$2 result listener
  if INSPECTRA_RUNTIME_ENV_FILE="$env_file" INSPECTRA_BACKEND_IMAGE="$backend" INSPECTRA_CADDY_IMAGE="$caddy" \
    bounded 120 20 \
    docker compose --env-file "$env_file" "${compose_files[@]}" up --detach --no-build --pull never; then
    :
  else
    result=$?
    if (( result == 124 || result == 137 )); then activation_uncertain=1; fi
    echo "Compose activation failed for this image pair." >&2; return 1
  fi
  if ! verify_running_pair "$backend" "$caddy"; then
    echo "Running image identity did not match the requested pair." >&2; return 1
  fi
  if ! wait_health "$backend" "$caddy"; then
    echo "Service liveness verification failed." >&2; return 1
  fi
  if [[ "$action" == recover-forward ]]; then
    listener=$(INSPECTRA_RUNTIME_ENV_FILE="$env_file" INSPECTRA_BACKEND_IMAGE="$backend" INSPECTRA_CADDY_IMAGE="$caddy" \
      compose port caddy 8080) || return 1
    [[ "$listener" =~ ^127[.]0[.]0[.]1:([0-9]+)$ ]] || return 1
    recovery_unit="inspectra-release-j-readiness-$$.service"
    if ! bounded 315 5 systemd-run --quiet --wait --pipe --collect --unit="$recovery_unit" \
        --service-type=exec --property=RuntimeMaxSec=300s --property=TimeoutStopSec=10s \
        --property=KillMode=control-group --property=UMask=0077 \
        /usr/bin/python3 "$(realpath deployment/recovery_readiness.py)" "$readiness_url" "$access_curl_config" "${BASH_REMATCH[1]}"; then
      echo "Cold recovery authenticated application readiness failed." >&2
      return 1
    fi
    recovery_unit=""
  elif ! wait_authenticated_readiness; then
    echo "Authenticated application readiness failed." >&2; return 1
  fi
  return 0
}

# A production release requires a compatible rollback pair.
(( ! bootstrap )) || { echo "Production deployment requires an existing checkpoint." >&2; exit 78; }
if [[ "$action" == recover-forward ]]; then
  [[ "$env_file" == /etc/inspectra/compose.env && "$access_curl_config" == /etc/inspectra/access-readiness.curl &&
     ${INSPECTRA_EXPECTED_IMAGE_REVISION:-} =~ ^[a-f0-9]{40}$ ]] || exit 78
  export INSPECTRA_REQUIRE_MACHINE_READINESS=1
fi
release_control window || { echo "Outside the safe deployment window." >&2; exit 75; }
prepare_pair "$new_backend" "$new_caddy" || exit 78
if [[ -n ${INSPECTRA_EXPECTED_IMAGE_REVISION:-} ]]; then
  revision=$(docker_check image inspect --format '{{ index .Config.Labels "org.opencontainers.image.revision" }}' "$new_backend")
  [[ $revision =~ ^[a-f0-9]{40}$ && $revision == "$INSPECTRA_EXPECTED_IMAGE_REVISION" ]] || {
    echo "Candidate source revision differs from approved release." >&2; exit 78;
  }
fi
if [[ "$action" == recover-forward ]]; then
  proof=$(bounded 60 5 python3 deployment/release_j_recovery.py "$storage_root" "$new_backend" "$new_caddy" \
    "$INSPECTRA_EXPECTED_IMAGE_REVISION" "$readiness_url") || exit 78
  mapfile -t recovery <<< "$proof"
  [[ ${#recovery[@]} -eq 4 ]] || exit 78
  forward_args=("$release_state" "${recovery[1]}" "${recovery[2]}" "$new_backend" "$new_caddy" "${recovery[0]}")
  release_control window || exit 75
  preflight_active=0
  release_control begin-forward "${forward_args[@]}" || exit 70
  if [[ ${recovery[3]} != committed ]] && ! bounded 90 5 docker run --rm --pull never --network none --read-only --user 10001:10001 \
      --cap-drop ALL --security-opt no-new-privileges:true \
      --mount "type=bind,source=$storage_root/state,target=/var/lib/inspectra" \
      --mount "type=bind,source=$recovery_authority,target=/run/inspectra-recovery-authority,readonly" \
      --env-file "$env_file" --env INSPECTRA_DEPLOYMENT_MODE=protected_cloud \
      --env INSPECTRA_TRAINING_MANAGEMENT_ROOT=/var/lib/inspectra/management \
      --env INSPECTRA_TRAINING_DINO_CACHE_DIR=/var/cache/inspectra/torch/hub \
      --entrypoint python "$new_backend" /app/scripts/prepare_production_recovery.py; then
    echo "Recovery preparation failed. Preserve journal and stop." >&2
    exit 70
  fi
  if [[ ${recovery[3]} != committed ]]; then
    if ! apply_pair "$new_backend" "$new_caddy" || ! verify_running_pair "$new_backend" "$new_caddy"; then
      echo "Forward activation is uncertain or failed. Keep admission closed and retain the journal." >&2
      exit 70
    fi
    bounded 25 3 docker exec --user 10001:10001 inspectra-task2-2-backend-1 \
      python /app/scripts/verify_maintenance_quiescence.py --storage-uuid "$storage_uuid" \
      --recovery-epoch "${recovery[0]}" || exit 70
  elif ! verify_running_pair "$new_backend" "$new_caddy"; then
    # Resume on a cold host. The durable commit already binds this exact pair.
    # Once reopened, replay may not restart a possibly busy application.
    bounded 10 2 python3 "$safe_stop_helper" require-forward-closed "${recovery[0]}" || exit 70
    apply_pair "$new_backend" "$new_caddy" && verify_running_pair "$new_backend" "$new_caddy" || exit 70
  fi
  release_control commit-forward "${forward_args[@]}" || exit 70
  bounded 60 5 python3 "$safe_stop_helper" open-forward-admission "${recovery[0]}" || exit 70
  echo "Forward recovery accepted. Historical state was retained."
  exit 0
fi
verify_running_pair "$old_backend" "$old_caddy" || { echo "Running pair differs from checkpoint." >&2; exit 70; }
if [[ $new_backend == "$old_backend" && $new_caddy == "$old_caddy" ]]; then
  wait_health "$old_backend" "$old_caddy" && wait_authenticated_readiness || exit 1
  echo "Current pair already accepted. Checkpoint history was preserved."
  exit 0
fi
prepare_pair "$old_backend" "$old_caddy" || { echo "Rollback pair is not lifecycle compatible." >&2; exit 78; }
# Both sides must be able to revalidate unresolved state. A legacy pair
# cannot act as a recovery target for the first maintenance-aware release.
verify_maintenance_runtime "$new_backend" || { echo "Requested pair cannot revalidate maintenance evidence." >&2; exit 78; }
verify_maintenance_runtime "$old_backend" || { echo "Current pair cannot provide a compatible rollback. Bootstrap is blocked before admission closure." >&2; exit 78; }
release_control window || { echo "Insufficient time remains for deployment and restoration." >&2; exit 75; }
(( SECONDS < preflight_deadline )) || { echo "Preflight exceeded its execution budget." >&2; exit 75; }
preflight_active=0
release_control begin "$release_state" "$old_backend" "$old_caddy" "$new_backend" "$new_caddy" || exit 70
if ! bounded 390 5 python3 "$safe_stop_helper" maintenance-begin; then
  echo "Admission drain failed. Transaction retained for operator reconciliation." >&2
  exit 75
fi
if apply_pair "$new_backend" "$new_caddy"; then
  if ! verify_running_pair "$new_backend" "$new_caddy"; then
    echo "Running pair changed during readiness. Preserve the transaction and reconcile running containers." >&2
    exit 70
  fi
  if ! release_control write "$release_state"; then
    echo "Checkpoint persistence is uncertain. Admission remains closed. Reconcile the transaction." >&2
    exit 70
  fi
  if ! bounded 60 5 python3 "$safe_stop_helper" open-admission; then
    echo "Checkpoint matches the healthy pair. Admission remains closed. Reconcile the transaction." >&2
    exit 70
  fi
  release_control finish "$release_state" || exit 70
  echo "Release accepted. Persistent storage was retained."
  exit 0
fi
if (( activation_uncertain )); then
  echo "Compose activation outcome is uncertain. Preserve the transaction and reconcile running containers before restoration." >&2
  exit 70
fi
echo "Candidate failed. Restoring the preverified compatible pair." >&2
if apply_pair "$old_backend" "$old_caddy" && bounded 60 5 python3 "$safe_stop_helper" open-admission; then
  release_control finish "$release_state" || exit 70
  echo "Previous pair restored and authenticated readiness passed." >&2
  exit 1
fi
echo "Restoration or admission reopening failed. Preserve the transaction and reconcile manually." >&2
exit 70
