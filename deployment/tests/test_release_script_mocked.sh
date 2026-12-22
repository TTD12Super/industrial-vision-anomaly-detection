#!/usr/bin/env bash
set -Eeuo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
scratch_base=${RUNNER_TEMP:-/tmp}
scratch_root=$(mktemp -d "$scratch_base/inspectra-release-mock.XXXXXX")
cleanup() {
  case "$(realpath -m -- "$scratch_root")" in
    "$(realpath -m -- "$scratch_base")"/inspectra-release-mock.*)
      sudo rm -rf -- "$scratch_root" ;;
    *) echo "Refusing cleanup outside task-owned scratch root." >&2; return 1 ;;
  esac
}
trap cleanup EXIT

readonly OLD_REV=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
readonly NEW_REV=bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
readonly OLD_BACKEND="ghcr.io/ttd12super/inspectra-backend@sha256:$(printf '1%.0s' {1..64})"
readonly OLD_CADDY="ghcr.io/ttd12super/inspectra-caddy@sha256:$(printf '2%.0s' {1..64})"
readonly NEW_BACKEND="ghcr.io/ttd12super/inspectra-backend@sha256:$(printf '3%.0s' {1..64})"
readonly NEW_CADDY="ghcr.io/ttd12super/inspectra-caddy@sha256:$(printf '4%.0s' {1..64})"

make_case() {
  local name=$1 with_checkpoint=$2
  CASE_ROOT="$scratch_root/$name"
  REPO="$CASE_ROOT/repo"
  MOCK_BIN="$CASE_ROOT/mock-bin"
  STORAGE="$CASE_ROOT/storage"
  STATE="$STORAGE/.inspectra-release-state"
  mkdir -p "$REPO/deployment/ci" "$MOCK_BIN" "$STORAGE/state" "$STORAGE/cache" "$STORAGE/tmp"
  cp "$repo_root/deployment/release.sh" "$REPO/deployment/release.sh"
  # Keep even the host lock and readiness scratch files inside this test case.
  python3 - "$REPO/deployment/release.sh" "$CASE_ROOT" <<'PY'
from pathlib import Path
import sys
script, root = Path(sys.argv[1]), sys.argv[2]
text = script.read_text(encoding="utf-8")
assert "/run/lock/inspectra-release.lock" in text and "/run/inspectra-health.XXXXXX" in text
text = text.replace("/run/lock/inspectra-release.lock", root + "/release.lock")
text = text.replace("/run/inspectra-health.XXXXXX", root + "/health.XXXXXX")
text = text.replace("/etc/inspectra/compose.env", root + "/compose.env")
text = text.replace("/etc/inspectra/access-readiness.curl", root + "/access.curl")
text = text.replace("/etc/inspectra/recovery-authority", root + "/recovery-authority")
script.write_text(text, encoding="utf-8")
PY
  cp "$repo_root/deployment/release_state.py" "$REPO/deployment/release_state.py"
  mkdir -p "$REPO/deployment/systemd" "$REPO/backend/services" "$STORAGE/state/management/lifecycle"
  cp "$repo_root/deployment/systemd/inspectra_safe_stop.py" "$REPO/deployment/systemd/inspectra_safe_stop.py"
  cp "$repo_root/backend/services/lifecycle_admission.py" "$REPO/backend/services/lifecycle_admission.py"
  sudo python3 -B - "$REPO" "$STORAGE" <<'PY'
from pathlib import Path
import runpy, sys
gate = runpy.run_path(str(Path(sys.argv[1]) / "backend/services/lifecycle_admission.py"))["LifecycleGate"]
gate(Path(sys.argv[2]) / "state/management/lifecycle").set_open(allow_missing=True)
PY
  printf '%s\n%s\n' "$OLD_BACKEND" "$OLD_CADDY" > "$CASE_ROOT/running"
  cp "$repo_root/deployment/ci/verify_compose_policy.py" "$REPO/deployment/ci/verify_compose_policy.py"
  cp "$repo_root/deployment/compose.production.yaml" "$REPO/deployment/compose.production.yaml"
  cp "$repo_root/deployment/compose.recovery.yaml" "$REPO/deployment/compose.recovery.yaml"
  : > "$REPO/deployment/compose.yaml"
  cat > "$REPO/deployment/storage-preflight.sh" <<'SH'
#!/bin/sh
exit 0
SH
  ENV_FILE="$CASE_ROOT/compose.env"
  ACCESS_FILE="$CASE_ROOT/access.curl"
  DOCKER_LOG="$CASE_ROOT/docker.log"
  CURL_COUNT="$CASE_ROOT/curl.count"
  OUTPUT="$CASE_ROOT/output.log"
  MOCK_CONFIG="$CASE_ROOT/compose.json"
  cat > "$MOCK_CONFIG" <<'JSON'
{"services":{"backend":{"init":true,"ports":[],"expose":["8000"],"command":["python","-m","uvicorn","backend.main:app","--workers","1"],"volumes":[{"target":"/opt/inspectra/artifacts/exact-knn","read_only":true},{"target":"/opt/inspectra/artifacts/raw-patchcore","read_only":true}],"networks":{"inspectra":{},"inspectra-db-net":{}}},"caddy":{"init":true,"read_only":true,"ports":[{"host_ip":"127.0.0.1","target":8080}],"depends_on":{"backend":{"condition":"service_healthy"}},"networks":{"inspectra":{}}}},"networks":{"inspectra-db-net":{"external":true,"name":"inspectra-db-net"}}}
JSON
  printf 'INSPECTRA_RUNTIME_ENV_FILE=%s\n' "$ENV_FILE" > "$ENV_FILE"
  printf 'header = "Cookie: CF_Authorization=synthetic-ci-only"\n' > "$ACCESS_FILE"
  printf 'synthetic persistent marker\n' > "$STORAGE/state/preserve.txt"
  sudo chown root:root "$ENV_FILE" "$ACCESS_FILE"
  sudo chmod 600 "$ENV_FILE" "$ACCESS_FILE"
  if [[ $with_checkpoint == yes ]]; then
    sudo install -d -o root -g root -m 0700 "$STATE"
    sudo python3 - "$STATE/releases.json" "$OLD_BACKEND" "$OLD_CADDY" <<'PY'
import json, os, sys
path, backend, caddy = sys.argv[1:]
previous = {"backend": backend, "caddy": caddy}
with open(path, "w", encoding="utf-8") as stream:
    json.dump({"current": previous, "previous": previous}, stream)
os.chmod(path, 0o600)
PY
  fi

  cat > "$MOCK_BIN/bash" <<'SH'
#!/bin/bash
if [[ ${1:-} == deployment/storage-preflight.sh ]]; then exit 0; fi
exec /bin/bash "$@"
SH
  cat > "$MOCK_BIN/sleep" <<'SH'
#!/bin/sh
exit 0
SH
  cat > "$MOCK_BIN/python3" <<'SH'
#!/bin/bash
if [[ ${1:-} == deployment/release_state.py && ${2:-} == window ]]; then exit 0; fi
if [[ ${1:-} == deployment/release_j_recovery.py && -n ${MOCK_FORWARD_EPOCH:-} ]]; then
  exec /usr/bin/python3 -B - "$2" "$3" "$4" <<'PY'
import os, runpy, sys
from pathlib import Path
state = Path(sys.argv[1]) / ".inspectra-release-state"
commands = runpy.run_path("deployment/release_state.py")
receipt = commands["read"](state / "forward-commit.json")
old = receipt["previous"]
epoch = os.environ["MOCK_FORWARD_EPOCH"]
phase = commands["forward_progress"](state, old, commands["pair"](sys.argv[2:]), epoch)
print(epoch, old["backend"], old["caddy"], phase, sep="\n")
PY
fi
if [[ ${1:-} == deployment/systemd/inspectra_safe_stop.py ]]; then
  if [[ ${2:-} == require-ordinary-admission || ( -n ${MOCK_FORWARD_EPOCH:-} &&
      ( ${2:-} == open-forward-admission || ${2:-} == maintenance-begin || ${2:-} == open-admission ) ) ]]; then
    exec /usr/bin/python3 -B - "$@" <<'PY'
import fcntl, importlib.util, os, sys
from pathlib import Path
from types import SimpleNamespace

case = Path(os.environ["MOCK_CASE"])
with (case / "release.lock").open() as release_lock:
    try:
        fcntl.flock(release_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        pass
    else:
        raise SystemExit("admission was checked without the release lock")
spec = importlib.util.spec_from_file_location("isolated_safe_stop", sys.argv[1])
safe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(safe)
safe.SOURCE_ROOT = case / "repo"
safe.STORAGE_ROOT = case / "storage"
safe.GATE_ROOT = safe.STORAGE_ROOT / "state/management/lifecycle"
safe._verify_running_backend_gate = lambda: None
safe._verify_checkpoint_lifecycle_image = lambda: None
safe._wait_active_idle = lambda *args, **kwargs: True
safe._training_state = lambda: ()
safe._require_durable_idle = lambda: None
safe._run = lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout='{"ok":true}')
raise SystemExit(safe.main(sys.argv[2:]))
PY
  fi
  case ${2:-} in
    verify-image) [[ ${MOCK_INCOMPATIBLE:-} != "$3" ]]; exit $? ;;
    verify-maintenance-image) [[ ${MOCK_LEGACY_BACKEND:-} != "$3" ]]; exit $? ;;
    maintenance-begin) [[ ${MOCK_DRAIN_FAIL:-0} != 1 ]] || exit 1; touch "$MOCK_CASE/gate-closed"; exit 0 ;;
    open-admission) [[ ${MOCK_OPEN_FAIL:-0} != 1 ]] || exit 1; rm -f "$MOCK_CASE/gate-closed"; exit 0 ;;
  esac
  exit 1
fi
exec /usr/bin/python3 "$@"
SH
  cat > "$MOCK_BIN/docker" <<'SH'
#!/bin/bash
printf '%s|%s|%s\n' "${INSPECTRA_BACKEND_IMAGE:-}" "${INSPECTRA_CADDY_IMAGE:-}" "$*" >> "$MOCK_DOCKER_LOG"
if [[ $1 == compose && $* == *"config --format json"* ]]; then
  if [[ $* == *"compose.recovery.yaml"* ]]; then
    /usr/bin/python3 -B - "$MOCK_CONFIG" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as stream:
    config = json.load(stream)
config["services"]["backend"]["volumes"].append({
    "type": "bind", "source": "/etc/inspectra/recovery-authority", "target": "/run/inspectra-recovery-authority",
    "read_only": True, "bind": {"create_host_path": False},
})
print(json.dumps(config))
PY
  else
    cat "$MOCK_CONFIG"
  fi
  exit 0
fi
if [[ $1 == run && $* == *"require_health_identity"* && -n ${MOCK_FORWARD_EPOCH:-} ]]; then exit 0; fi
if [[ $1 == network && $2 == inspect ]]; then echo "${MOCK_MONGO_NETWORK:-inspectra-db-net|bridge|true}"; exit 0; fi
if [[ $1 == compose && $* == *" pull backend caddy"* ]]; then
  [[ ${MOCK_PULL_FAIL_NEW:-0} != 1 || ${INSPECTRA_BACKEND_IMAGE:-} != "$MOCK_NEW_BACKEND" ]] || exit 31
  exit 0
fi
if [[ $1 == image && $2 == inspect ]]; then
  ref=${!#}
  [[ ${MOCK_INSPECT_FAIL_NEW:-0} != 1 || $ref != "$MOCK_NEW_BACKEND" ]] || exit 32
  if [[ $ref == "$MOCK_NEW_BACKEND" ]]; then
    printf '%s\n' "$MOCK_NEW_REV"
  elif [[ $ref == "$MOCK_NEW_CADDY" && ${MOCK_REVISION_MISMATCH:-0} == 1 ]]; then
    printf '%s\n' "cccccccccccccccccccccccccccccccccccccccc"
  elif [[ $ref == "$MOCK_NEW_CADDY" ]]; then
    printf '%s\n' "$MOCK_NEW_REV"
  else
    printf '%s\n' "$MOCK_OLD_REV"
  fi
  exit 0
fi
if [[ $1 == compose && $* == *" ps -q backend"* ]]; then echo mock-backend; exit 0; fi
if [[ $1 == compose && $* == *" ps -q caddy"* ]]; then echo mock-caddy; exit 0; fi
if [[ $1 == inspect ]]; then
  if [[ $3 == *Config.Image* ]]; then
    if [[ ${!#} == mock-backend ]]; then ref=$(sed -n '1p' "$MOCK_CASE/running"); else ref=$(sed -n '2p' "$MOCK_CASE/running"); fi
    printf 'true|%s\n' "$ref"
  else echo healthy; fi
  exit 0
fi
if [[ $1 == compose && $* == *" up --detach --no-build"* ]]; then
  if [[ ${INSPECTRA_BACKEND_IMAGE:-} == "$MOCK_NEW_BACKEND" && ${MOCK_ACTIVATE_TIMEOUT_NEW:-0} == 1 ]]; then exit 124; fi
  if [[ ${INSPECTRA_BACKEND_IMAGE:-} == "$MOCK_NEW_BACKEND" && ${MOCK_ACTIVATE_FAIL_NEW:-0} == 1 ]]; then exit 33; fi
  if [[ ${INSPECTRA_BACKEND_IMAGE:-} == "$MOCK_OLD_BACKEND" && ${MOCK_ACTIVATE_FAIL_OLD:-0} == 1 ]]; then exit 34; fi
  printf '%s\n%s\n' "$INSPECTRA_BACKEND_IMAGE" "$INSPECTRA_CADDY_IMAGE" > "$MOCK_CASE/running"
  exit 0
fi
echo "Unexpected mocked Docker invocation: $*" >&2
exit 90
SH
  cat > "$MOCK_BIN/curl" <<'SH'
#!/bin/bash
out=
while (($#)); do
  if [[ $1 == --output ]]; then out=$2; shift 2; else shift; fi
done
count=0
[[ ! -f $MOCK_CURL_COUNT ]] || count=$(cat "$MOCK_CURL_COUNT")
count=$((count + 1)); printf '%s\n' "$count" > "$MOCK_CURL_COUNT"
code=200
if [[ ${MOCK_READINESS_MODE:-success} == fail-all ]]; then code=503; fi
if [[ ${MOCK_READINESS_MODE:-success} == fail-first && $(sed -n '1p' "$MOCK_CASE/running") == "$MOCK_NEW_BACKEND" ]]; then code=503; fi
if [[ $code == 200 ]]; then
  printf '{"status":"ok","database":"connected","ai":{"ready":true,"deployment_authorized":true,"integrity_verified":true}}\n' > "$out"
else
  printf '{"status":"unavailable"}\n' > "$out"
fi
printf '%s' "$code"
SH
  chmod 755 "$MOCK_BIN/bash" "$MOCK_BIN/sleep" "$MOCK_BIN/docker" "$MOCK_BIN/curl" "$MOCK_BIN/python3"
  : > "$DOCKER_LOG"
  sudo chown root:root "$DOCKER_LOG"
  export CASE_ROOT REPO MOCK_BIN STORAGE STATE ENV_FILE ACCESS_FILE DOCKER_LOG CURL_COUNT OUTPUT MOCK_CONFIG
}

run_deploy() {
  local mode=$1 action=${2:-deploy} expected_revision=
  local refs=()
  if [[ "$action" != rollback ]]; then refs=("${TARGET_BACKEND:-$NEW_BACKEND}" "${TARGET_CADDY:-$NEW_CADDY}"); fi
  if [[ "$action" == recover-forward ]]; then expected_revision=$OLD_REV; fi
  set +e
  (cd "$REPO" && sudo env \
    "PATH=$MOCK_BIN:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    "MOCK_DOCKER_LOG=$DOCKER_LOG" "MOCK_CONFIG=$MOCK_CONFIG" "MOCK_CURL_COUNT=$CURL_COUNT" \
    "MOCK_NEW_BACKEND=$NEW_BACKEND" "MOCK_NEW_CADDY=$NEW_CADDY" "MOCK_OLD_BACKEND=$OLD_BACKEND" \
    "MOCK_OLD_CADDY=$OLD_CADDY" "MOCK_NEW_REV=$NEW_REV" "MOCK_OLD_REV=$OLD_REV" \
    "MOCK_READINESS_MODE=$mode" "MOCK_PULL_FAIL_NEW=${MOCK_PULL_FAIL_NEW:-0}" \
    "MOCK_CASE=$CASE_ROOT" "MOCK_INCOMPATIBLE=${MOCK_INCOMPATIBLE:-}" "MOCK_DRAIN_FAIL=${MOCK_DRAIN_FAIL:-0}" \
    "MOCK_FORWARD_EPOCH=${MOCK_FORWARD_EPOCH:-}" "INSPECTRA_EXPECTED_IMAGE_REVISION=$expected_revision" \
    "MOCK_LEGACY_BACKEND=${MOCK_LEGACY_BACKEND:-}" \
    "MOCK_OPEN_FAIL=${MOCK_OPEN_FAIL:-0}" \
    "MOCK_INSPECT_FAIL_NEW=${MOCK_INSPECT_FAIL_NEW:-0}" "MOCK_REVISION_MISMATCH=${MOCK_REVISION_MISMATCH:-0}" \
    "MOCK_ACTIVATE_FAIL_NEW=${MOCK_ACTIVATE_FAIL_NEW:-0}" "MOCK_ACTIVATE_FAIL_OLD=${MOCK_ACTIVATE_FAIL_OLD:-0}" \
    "MOCK_ACTIVATE_TIMEOUT_NEW=${MOCK_ACTIVATE_TIMEOUT_NEW:-0}" \
    "MOCK_MONGO_NETWORK=${MOCK_MONGO_NETWORK:-inspectra-db-net|bridge|true}" \
    /bin/bash "$REPO/deployment/release.sh" "$action" "${refs[@]}" \
    "$ENV_FILE" "$STORAGE" synthetic-uuid https://inspectra.example.test "$ACCESS_FILE") > "$OUTPUT" 2>&1
  RESULT=$?
  set -e
}

assert_no_candidate_activation() {
  python3 - "$DOCKER_LOG" "$NEW_BACKEND" <<'PY'
import sys
for line in open(sys.argv[1], encoding="utf-8"):
    if sys.argv[2] in line and "up --detach --no-build" in line:
        raise SystemExit("candidate pair reached Compose activation")
PY
}

assert_current() {
  local expected=$1 expected_previous=$2
  sudo python3 - "$STATE/releases.json" "$expected" "$expected_previous" <<'PY'
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
assert data["current"]["backend"] == sys.argv[2], data
if sys.argv[3] == "null": assert data["previous"] is None, data
else: assert data["previous"]["backend"] == sys.argv[3], data
PY
}

expect() { [[ $RESULT -eq $1 ]] || { cat "$OUTPUT"; echo "Expected exit $1, got $RESULT" >&2; exit 1; }; }

make_case wrong-mongo-network yes
MOCK_MONGO_NETWORK='inspectra-db-net|bridge|false'; export MOCK_MONGO_NETWORK
run_deploy success; expect 1; assert_no_candidate_activation
! grep -q ' pull backend caddy' "$DOCKER_LOG" || { echo "invalid MongoDB network was allowed to pull images" >&2; exit 1; }
unset MOCK_MONGO_NETWORK
echo "PASS: non-internal MongoDB network blocked image pull and activation"

make_case pull-failure yes
MOCK_PULL_FAIL_NEW=1; export MOCK_PULL_FAIL_NEW
run_deploy success; expect 78; assert_no_candidate_activation; assert_current "$OLD_BACKEND" "$OLD_BACKEND"
unset MOCK_PULL_FAIL_NEW
echo "PASS: failed candidate pull never activated; previous pair retained"

make_case inspect-failure yes
MOCK_INSPECT_FAIL_NEW=1; export MOCK_INSPECT_FAIL_NEW
run_deploy success; expect 78; assert_no_candidate_activation; assert_current "$OLD_BACKEND" "$OLD_BACKEND"
unset MOCK_INSPECT_FAIL_NEW
echo "PASS: candidate image inspection failure blocked activation"

make_case revision-mismatch yes
MOCK_REVISION_MISMATCH=1; export MOCK_REVISION_MISMATCH
run_deploy success; expect 78; assert_no_candidate_activation; assert_current "$OLD_BACKEND" "$OLD_BACKEND"
unset MOCK_REVISION_MISMATCH
echo "PASS: mismatched source revisions blocked activation"

make_case initial-readiness-failure no
run_deploy fail-all; expect 78
[[ ! -e "$STATE/releases.json" ]] || { echo "failed initial readiness wrote release state" >&2; exit 1; }
echo "PASS: initial deployment without a rollback checkpoint was refused"

make_case initial-success no
run_deploy success; expect 78
[[ ! -e "$STATE/releases.json" ]] || { echo "unapproved initial deployment wrote release state" >&2; exit 1; }
echo "PASS: initial deployment cannot invent a previous release"

make_case activation-failure yes
MOCK_ACTIVATE_FAIL_NEW=1; export MOCK_ACTIVATE_FAIL_NEW
run_deploy success; expect 1; assert_current "$OLD_BACKEND" "$OLD_BACKEND"
unset MOCK_ACTIVATE_FAIL_NEW
echo "PASS: activation failure invoked verified rollback"

make_case activation-timeout yes
MOCK_ACTIVATE_TIMEOUT_NEW=1; export MOCK_ACTIVATE_TIMEOUT_NEW
run_deploy success; expect 70; assert_current "$OLD_BACKEND" "$OLD_BACKEND"
sudo test -f "$STATE/transaction.json"
[[ -e "$CASE_ROOT/gate-closed" ]]
grep -q 'Compose activation outcome is uncertain' "$OUTPUT"
! grep -F "$OLD_BACKEND" "$DOCKER_LOG" | grep -q 'up --detach --no-build' || { echo "unexpected automatic restore after timeout" >&2; exit 1; }
unset MOCK_ACTIVATE_TIMEOUT_NEW
echo "PASS: uncertain activation retained the journal and closed admission"

make_case successful-upgrade yes
run_deploy success; expect 0; assert_current "$NEW_BACKEND" "$OLD_BACKEND"
sudo test ! -e "$STATE/transaction.json"
[[ ! -e "$CASE_ROOT/gate-closed" ]]
echo "PASS: verified upgrade recorded the previous pair and reopened admission"

make_case reopen-failure yes
MOCK_OPEN_FAIL=1; export MOCK_OPEN_FAIL
run_deploy success; expect 70; assert_current "$NEW_BACKEND" "$OLD_BACKEND"
sudo test -f "$STATE/transaction.json"
[[ -e "$CASE_ROOT/gate-closed" ]]
unset MOCK_OPEN_FAIL
echo "PASS: failed admission reopening retains the transaction"

make_case readiness-rollback yes
run_deploy fail-first; expect 1; assert_current "$OLD_BACKEND" "$OLD_BACKEND"
grep -Fxq 'synthetic persistent marker' "$STORAGE/state/preserve.txt"
echo "PASS: readiness failure rolled back and preserved persistent fixture"

make_case rollback-failure yes
MOCK_ACTIVATE_FAIL_OLD=1; export MOCK_ACTIVATE_FAIL_OLD
run_deploy fail-first; expect 70; assert_current "$OLD_BACKEND" "$OLD_BACKEND"
grep -q 'Restoration or admission reopening failed' "$OUTPUT"
unset MOCK_ACTIVATE_FAIL_OLD
echo "PASS: rollback failure remained visible and nonzero"

make_case incompatible-candidate yes
MOCK_INCOMPATIBLE=$NEW_BACKEND; export MOCK_INCOMPATIBLE
run_deploy success; expect 78; assert_no_candidate_activation
[[ ! -e "$CASE_ROOT/gate-closed" ]]
unset MOCK_INCOMPATIBLE
echo "PASS: incompatible candidate refused before admission closure"

make_case incompatible-rollback yes
MOCK_INCOMPATIBLE=$OLD_BACKEND; export MOCK_INCOMPATIBLE
run_deploy success; expect 78; assert_no_candidate_activation
[[ ! -e "$CASE_ROOT/gate-closed" ]]
unset MOCK_INCOMPATIBLE
echo "PASS: incompatible rollback refused before admission closure"

make_case release-g-to-i-blocked yes
MOCK_LEGACY_BACKEND=$OLD_BACKEND
run_deploy success; expect 78; assert_no_candidate_activation
grep -q 'Bootstrap is blocked before admission closure' "$OUTPUT"
assert_current "$OLD_BACKEND" "$OLD_BACKEND"
sudo test ! -e "$STATE/transaction.json"
[[ ! -e "$CASE_ROOT/gate-closed" ]]
unset MOCK_LEGACY_BACKEND
echo "PASS: legacy current pair cannot serve as the bootstrap rollback target"

make_case legacy-target-blocked yes
MOCK_LEGACY_BACKEND=$NEW_BACKEND
run_deploy success; expect 78; assert_no_candidate_activation
grep -q 'Requested pair cannot revalidate maintenance evidence' "$OUTPUT"
assert_current "$OLD_BACKEND" "$OLD_BACKEND"
sudo test ! -e "$STATE/transaction.json"
[[ ! -e "$CASE_ROOT/gate-closed" ]]
unset MOCK_LEGACY_BACKEND
echo "PASS: legacy target cannot replace a maintenance-aware pair"

make_case same-pair yes
TARGET_BACKEND=$OLD_BACKEND; TARGET_CADDY=$OLD_CADDY
run_deploy success; expect 0; assert_current "$OLD_BACKEND" "$OLD_BACKEND"
[[ ! -e "$CASE_ROOT/gate-closed" ]]
unset TARGET_BACKEND TARGET_CADDY
echo "PASS: same pair preserves checkpoint and admission"

make_case drain-refused yes
MOCK_DRAIN_FAIL=1; export MOCK_DRAIN_FAIL
run_deploy success; expect 75; assert_no_candidate_activation
sudo test -f "$STATE/transaction.json"
unset MOCK_DRAIN_FAIL
echo "PASS: failed drain preserves transaction without activation"

make_case forward-committed-before-reopen yes
MOCK_FORWARD_EPOCH=$(printf 'f%.0s' {1..64})
LEGACY_BACKEND="ghcr.io/ttd12super/inspectra-backend@sha256:$(printf '5%.0s' {1..64})"
LEGACY_CADDY="ghcr.io/ttd12super/inspectra-caddy@sha256:$(printf '6%.0s' {1..64})"
sudo python3 -B - "$REPO" "$STORAGE" "$LEGACY_BACKEND" "$LEGACY_CADDY" "$OLD_BACKEND" "$OLD_CADDY" "$MOCK_FORWARD_EPOCH" <<'PY'
from datetime import datetime, timedelta, timezone
from pathlib import Path
import runpy, sys

repo, storage = map(Path, sys.argv[1:3])
source_backend, source_caddy, current_backend, current_caddy, epoch = sys.argv[3:]
state = storage / ".inspectra-release-state"
gate = runpy.run_path(str(repo / "backend/services/lifecycle_admission.py"))["LifecycleGate"](
    storage / "state/management/lifecycle")
release = runpy.run_path(str(repo / "deployment/release_state.py"))
release["atomic_json"](state / "releases.json", {"current": release["pair"]([source_backend, source_caddy]),
                                                  "previous": None})
args = [str(state), source_backend, source_caddy, current_backend, current_caddy, epoch]
release["main"](["begin-forward", *args])
now = datetime.now(timezone.utc)
gate.begin_close("release-j-" + epoch, now, now + timedelta(hours=1), purpose="release_maintenance")
release["main"](["commit-forward", *args])
PY
gate="$STORAGE/state/management/lifecycle/state.json"
sudo sha256sum "$STATE/releases.json" "$STATE/forward-commit.json" "$gate" > "$CASE_ROOT/before"
for action in deploy rollback; do
  run_deploy success "$action"; expect 75
  grep -Fq 'another lifecycle request owns admission; ordinary release refused' "$OUTPUT"
  sudo test ! -e "$STATE/transaction.json"
  sudo sha256sum --status --check "$CASE_ROOT/before"
  [[ ! -s "$DOCKER_LOG" ]] || { echo "$action reached Docker before the ownership check" >&2; exit 1; }
done

printf 'header = "CF-Access-Client-Id: synthetic-ci-only"\nheader = "CF-Access-Client-Secret: synthetic-ci-only"\n' |
  sudo tee "$ACCESS_FILE" >/dev/null
TARGET_BACKEND=$OLD_BACKEND TARGET_CADDY=$OLD_CADDY run_deploy success recover-forward; expect 0
sudo test ! -e "$STATE/transaction.json"
sudo grep -Fq '"status":"OPEN"' "$gate"
sudo sed -n '1,2p' "$CASE_ROOT/before" | sudo sha256sum --status --check -
! grep -q 'up --detach --no-build' "$DOCKER_LOG"
run_deploy success; expect 0; assert_current "$NEW_BACKEND" "$OLD_BACKEND"
sudo test ! -e "$STATE/transaction.json"
sudo grep -Fq '"status":"OPEN"' "$gate"
echo "PASS: competing deploy and rollback preserved committed forward recovery; same-pair resume and ordinary maintenance succeeded"

echo "All isolated release-script scenarios passed."
