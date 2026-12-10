#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 4 || $3 != -- ]]; then
  echo "Usage: $0 LABEL MIN_FREE_BYTES -- COMMAND [ARG ...]" >&2
  exit 64
fi
label=$1
minimum_free=$2
shift 3
log_dir=${RUNNER_TEMP:-${TMPDIR:-/tmp}}
log_file="$log_dir/inspectra-${label}.log"
tail_pid=""
cleanup() {
  if [[ -n "$tail_pid" ]]; then
    kill -TERM "$tail_pid" 2>/dev/null || true
    wait "$tail_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT
free_bytes() { df -PB1 / | awk 'NR==2 {print $4}'; }
free=$(free_bytes)
if [[ ! $free =~ ^[0-9]+$ ]] || (( free < minimum_free )); then
  echo "Insufficient disk before $label: ${free:-unknown} bytes; need $minimum_free." >&2
  exit 75
fi
echo "Runner disk before $label: $free bytes free."
: >"$log_file"
"$@" >"$log_file" 2>&1 &
pid=$!
tail -n +1 -f "$log_file" &
tail_pid=$!
terminated=0
while kill -0 "$pid" 2>/dev/null; do
  sleep 2
  free=$(free_bytes)
  if [[ ! $free =~ ^[0-9]+$ ]] || (( free < minimum_free )); then
    echo "Disk floor reached during $label; terminating task-owned command." >&2
    kill -TERM "$pid" 2>/dev/null || true
    for _ in {1..10}; do
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.2
    done
    kill -KILL "$pid" 2>/dev/null || true
    terminated=1
    break
  fi
done
set +e
wait "$pid"
status=$?
set -e
if [[ -n "$tail_pid" ]]; then
  kill -TERM "$tail_pid" 2>/dev/null || true
  wait "$tail_pid" 2>/dev/null || true
  tail_pid=""
fi
echo "Runner disk after $label: $(free_bytes) bytes free. Exit: $status"
if (( terminated )); then exit 75; fi
exit "$status"
