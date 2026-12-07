#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd "$SCRIPT_DIR/.." && pwd)
SRC_PATH="$REPO_ROOT/src"
DEFAULT_ARTIFACT_DIR="$REPO_ROOT/artifacts/production/mvtec_ad_candidate_20261126T153603Z"
CHECK_ONLY=0
FULL_VERIFY=0

for arg in "$@"; do
    case "$arg" in
        --check-only) CHECK_ONLY=1 ;;
        --full-verify) FULL_VERIFY=1 ;;
        *) printf '%s\n' "Unknown option: $arg" >&2; exit 2 ;;
    esac
done

fail() { printf '%s\n' "Backend startup failed: $1" >&2; exit 1; }

env_is_set() { printenv "$1" >/dev/null 2>&1; }

load_safe_env() {
    file=$1
    [ -f "$file" ] || return 0
    line_number=0
    seen_keys=' '
    cr=$(printf '\r')
    while IFS= read -r line || [ -n "$line" ]; do
        line_number=$((line_number + 1))
        case "$line" in *"$cr") line=${line%"$cr"} ;; esac
        if [ "$line_number" -eq 1 ]; then bom=$(printf '\357\273\277'); case "$line" in "$bom"*) line=${line#"$bom"} ;; esac; fi
        trimmed=$(printf '%s' "$line" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
        case "$trimmed" in ''|'#'*) continue ;; esac
        case "$trimmed" in *=*) name=${trimmed%%=*}; value=${trimmed#*=} ;; *) fail ".env line $line_number is invalid; use KEY=value (shell commands are not supported)" ;; esac
        name=$(printf '%s' "$name" | sed 's/[[:space:]]*$//')
        case "$name" in
            APP_HOST|APP_PORT|CORS_ORIGINS|MAX_UPLOAD_SIZE_MB|BANK_DIR|INSPECTRA_EXACT_KNN_ARTIFACT_DIR|MVTEC_PIPELINE_ARTIFACT_DIR|INSPECTRA_LOCALIZATION_METHOD|PATCHCORE_LOCALIZATION_ARTIFACT_DIR|PREDICTIONS_DIR|MONGODB_URI|MONGODB_DATABASE|MONGODB_COLLECTION|MONGODB_TIMEOUT_MS|INSPECTRA_PYTHON|INSPECTRA_FRONTEND_HOST|INSPECTRA_FRONTEND_PORT|INSPECTRA_ADMIN_TOKEN|INSPECTRA_ADMIN_ACCESS_MODE|INSPECTRA_DEPLOYMENT_MODE|INSPECTRA_ACCESS_ISSUER|INSPECTRA_ACCESS_AUDIENCE|INSPECTRA_ACCESS_OPERATOR_EMAILS|INSPECTRA_ACCESS_ADMIN_EMAILS|INSPECTRA_ALLOWED_BROWSER_ORIGINS|INSPECTRA_MAX_CONCURRENT_INFERENCE|INSPECTRA_MAX_IMAGE_PIXELS|INSPECTRA_TRAINING_MANAGEMENT_ENABLED|INSPECTRA_TRAINING_MANAGEMENT_ROOT|INSPECTRA_TRAINING_DINO_CACHE_DIR|INSPECTRA_TRAINING_NAMESPACE|INSPECTRA_TRAINING_DISPATCH_POLL_MS|INSPECTRA_TRAINING_ACTIVATION_ALLOWLIST) ;;
            *) fail ".env line $line_number uses unsupported key '$name'" ;;
        esac
        case "$seen_keys" in *" $name "*) fail ".env key '$name' is declared more than once." ;; esac
        seen_keys="$seen_keys$name "
        if [ "$name" = INSPECTRA_EXACT_KNN_ARTIFACT_DIR ] && env_is_set MVTEC_PIPELINE_ARTIFACT_DIR; then continue; fi
        if [ "$name" = MVTEC_PIPELINE_ARTIFACT_DIR ] && env_is_set INSPECTRA_EXACT_KNN_ARTIFACT_DIR; then continue; fi
        if env_is_set "$name"; then continue; fi
        value=$(printf '%s' "$value" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
        first=$(printf '%s' "$value" | cut -c1)
        last=$(printf '%s' "$value" | rev | cut -c1)
        if [ "$first" = '"' ] && [ "$last" = '"' ] && [ "${#value}" -ge 2 ]; then
            value=${value#\"}; value=${value%\"}
        elif [ "$first" = "'" ] && [ "$last" = "'" ] && [ "${#value}" -ge 2 ]; then
            value=${value#\'}; value=${value%\'}
        elif [ "$first" = '"' ] || [ "$last" = '"' ] || [ "$first" = "'" ] || [ "$last" = "'" ]; then
            fail ".env line $line_number has unbalanced quotes"
        fi
        export "$name=$value"
    done < "$file"
}

if env_is_set INSPECTRA_ENV_FILE; then
    env_file=$INSPECTRA_ENV_FILE
    [ -n "$env_file" ] || fail 'INSPECTRA_ENV_FILE is explicitly set but empty.'
    explicit_env_file=1
else
    env_file="$REPO_ROOT/.env"
    explicit_env_file=0
fi
case "$env_file" in /*) ;; *) env_file="$REPO_ROOT/$env_file" ;; esac
if [ "$explicit_env_file" -eq 1 ] && [ ! -f "$env_file" ]; then fail 'The explicitly selected environment file is missing or unreadable.'; fi
load_safe_env "$env_file"

python_override=${INSPECTRA_PYTHON:-}
python_bin=
if [ -n "$python_override" ]; then
    python_bin=$(command -v "$python_override" 2>/dev/null || true)
    [ -n "$python_bin" ] || fail 'INSPECTRA_PYTHON does not resolve to an executable.'
    "$python_bin" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3,13) else 1)' 2>/dev/null || fail 'INSPECTRA_PYTHON must be Python 3.13 or newer.'
elif [ -n "${VIRTUAL_ENV:-}" ] && [ -x "$VIRTUAL_ENV/bin/python" ]; then
    python_bin="$VIRTUAL_ENV/bin/python"
elif [ -x "$REPO_ROOT/.venv/bin/python" ]; then
    python_bin="$REPO_ROOT/.venv/bin/python"
else
    for name in python3.13 python3 python; do
        candidate=$(command -v "$name" 2>/dev/null || true)
        [ -n "$candidate" ] || continue
        if "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3,13) else 1)' 2>/dev/null; then
            python_bin=$candidate
            break
        fi
    done
    [ -n "$python_bin" ] || fail 'Python 3.13+ was not found. Activate a compatible environment or set INSPECTRA_PYTHON.'
fi
"$python_bin" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3,13) else 1)' 2>/dev/null || fail 'Selected Python must be Python 3.13 or newer.'

PYTHONDONTWRITEBYTECODE=1
export PYTHONDONTWRITEBYTECODE
if [ -n "${PYTHONPATH:-}" ]; then PYTHONPATH="$SRC_PATH:$PYTHONPATH"; else PYTHONPATH=$SRC_PATH; fi
export PYTHONPATH
APP_HOST=${APP_HOST-localhost}
APP_PORT=${APP_PORT-8000}
case "$APP_HOST" in ''|*[![:space:]]*) ;; *) fail 'APP_HOST cannot be empty.' ;; esac
case "$APP_PORT" in ''|*[!0-9]*) fail 'APP_PORT must be an integer from 1 to 65535.' ;; esac
[ "$APP_PORT" -ge 1 ] 2>/dev/null && [ "$APP_PORT" -le 65535 ] 2>/dev/null || fail 'APP_PORT must be an integer from 1 to 65535.'
export APP_HOST APP_PORT

canonical_set=0; legacy_set=0
if env_is_set INSPECTRA_EXACT_KNN_ARTIFACT_DIR; then canonical_set=1; canonical_artifact=$INSPECTRA_EXACT_KNN_ARTIFACT_DIR; [ -n "$canonical_artifact" ] || fail 'INSPECTRA_EXACT_KNN_ARTIFACT_DIR is set but empty.'; fi
if env_is_set MVTEC_PIPELINE_ARTIFACT_DIR; then legacy_set=1; legacy_artifact=$MVTEC_PIPELINE_ARTIFACT_DIR; [ -n "$legacy_artifact" ] || fail 'MVTEC_PIPELINE_ARTIFACT_DIR is set but empty.'; fi
if [ "$canonical_set" -eq 1 ] && [ "$legacy_set" -eq 1 ] && [ "$canonical_artifact" != "$legacy_artifact" ]; then fail 'INSPECTRA_EXACT_KNN_ARTIFACT_DIR conflicts with MVTEC_PIPELINE_ARTIFACT_DIR.'; fi
if [ "$canonical_set" -eq 1 ]; then
    artifact_dir=$canonical_artifact
elif [ "$legacy_set" -eq 1 ]; then
    artifact_dir=$legacy_artifact
else
    artifact_dir=$DEFAULT_ARTIFACT_DIR
fi
case "$artifact_dir" in /*) ;; *) artifact_dir="$REPO_ROOT/$artifact_dir" ;; esac
artifact_dir=$(CDPATH= cd "$artifact_dir" 2>/dev/null && pwd) || fail "Configured artifact directory is missing: $artifact_dir. Set MVTEC_PIPELINE_ARTIFACT_DIR explicitly; no fallback is attempted."
INSPECTRA_EXACT_KNN_ARTIFACT_DIR=$artifact_dir
MVTEC_PIPELINE_ARTIFACT_DIR=$artifact_dir
export INSPECTRA_EXACT_KNN_ARTIFACT_DIR MVTEC_PIPELINE_ARTIFACT_DIR

if [ "${INSPECTRA_LOCALIZATION_METHOD+x}" = x ]; then
    [ -n "$INSPECTRA_LOCALIZATION_METHOD" ] || fail 'INSPECTRA_LOCALIZATION_METHOD is set but empty.'
    case "$INSPECTRA_LOCALIZATION_METHOD" in disabled|raw_patchcore) ;; *) fail 'INSPECTRA_LOCALIZATION_METHOD must be disabled or raw_patchcore.' ;; esac
else
    INSPECTRA_LOCALIZATION_METHOD=disabled
fi
export INSPECTRA_LOCALIZATION_METHOD
if [ "${PATCHCORE_LOCALIZATION_ARTIFACT_DIR+x}" = x ]; then
    [ -n "$PATCHCORE_LOCALIZATION_ARTIFACT_DIR" ] || fail 'PATCHCORE_LOCALIZATION_ARTIFACT_DIR is set but empty.'
else
    PATCHCORE_LOCALIZATION_ARTIFACT_DIR="$REPO_ROOT/artifacts/production/patchcore_localization"
fi
case "$PATCHCORE_LOCALIZATION_ARTIFACT_DIR" in /*) ;; *) PATCHCORE_LOCALIZATION_ARTIFACT_DIR="$REPO_ROOT/$PATCHCORE_LOCALIZATION_ARTIFACT_DIR" ;; esac
export PATCHCORE_LOCALIZATION_ARTIFACT_DIR

if [ "$FULL_VERIFY" -eq 1 ]; then mode=--full; else mode=--preflight; fi
cd "$REPO_ROOT"
"$python_bin" -m backend.config || fail 'Backend configuration validation failed.'
set +e
"$python_bin" "$REPO_ROOT/scripts/verify_production_artifacts.py" --artifact-dir "$artifact_dir" "$mode" --check-dinov2-cache
verify_code=$?
set -e
[ "$verify_code" -eq 0 ] || fail 'artifact/model-cache preflight failed; no fallback was attempted.'
python_version=$("$python_bin" -c 'import platform; print(platform.python_version())')
printf 'Backend startup configuration: Python %s; host=%s; port=%s; Exact-kNN artifact directory=%s; localization=%s\n' "$python_version" "$APP_HOST" "$APP_PORT" "$artifact_dir" "$INSPECTRA_LOCALIZATION_METHOD"
if [ "$INSPECTRA_LOCALIZATION_METHOD" = raw_patchcore ]; then printf '%s\n' 'Raw PatchCore readiness is independent from core readiness; an absent or invalid bundle leaves Exact-kNN usable and localization degraded.'; fi
if [ "$FULL_VERIFY" -eq 0 ]; then printf '%s\n' 'Artifact preflight checked manifest structure, listed file sizes and local model-cache presence; it did not hash the 2.63 GiB payload.'; fi
[ "$CHECK_ONLY" -eq 0 ] || exit 0
exec "$python_bin" -m uvicorn backend.main:app --host "$APP_HOST" --port "$APP_PORT"
