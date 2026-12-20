#!/usr/bin/env bash
set -euo pipefail
image=${1:?usage: run_focused_tests.sh TEST_IMAGE}
tests=(
  backend/tests/test_backend_config.py
  backend/tests/test_cloud_security.py
  backend/tests/test_health_contract.py
  backend/tests/test_detection.py
  backend/tests/test_history.py
  backend/tests/test_detection_request_limit.py
  backend/tests/test_image_size_safety.py
  backend/tests/test_runtime_safety.py
  backend/tests/test_task14_localization_api.py
  backend/tests/test_task27_runtime_api.py
  backend/tests/test_training_management_composition.py
  backend/tests/test_training_management_api.py
  backend/tests/test_lifecycle_admission_coordination.py
  backend/tests/test_lifecycle_admission_posix.py
  deployment/systemd/tests/test_training_safe_shutdown.py
  deployment/systemd/tests/test_inspectra_systemd.py
  tests/unit/test_portable_fs.py
  tests/unit/test_manifest_runtime.py
  tests/unit/data/test_dataset_import.py
  tests/unit/data/test_dataset_spec.py
  tests/unit/data/test_managed_validation.py
  tests/unit/training/test_training_pipeline.py
  tests/unit/training/test_training_orchestrator.py
  tests/unit/training/test_model_registry.py
  tests/unit/training/test_model_activation.py
  tests/unit/training/test_restart_safety.py
  tests/unit/training/test_training_jobs.py::test_queue_capacity_is_atomic_across_independent_processes
  tests/unit/training/test_training_worker.py::test_supervisor_interpreter_validation_preserves_configured_invocation_path
  tests/unit/training/test_training_worker.py::test_supervisor_preserves_venv_python_symlink_and_child_imports_venv_dependency
  tests/unit/training/test_training_worker.py::test_early_worker_import_failure_is_bounded_redacted_and_reaped
  tests/unit/training/test_training_worker.py::test_worker_diagnostics_drain_output_after_storage_cap
  tests/unit/training/test_training_worker.py::test_failed_worker_startup_records_exit_code_and_releases_namespace_lock
  tests/unit/training/test_training_worker.py::test_worker_startup_timeout_is_distinguished_and_reaped
  tests/unit/training/test_training_progress.py::test_bounded_logs_redact_secrets_and_absolute_paths
  tests/unit/production/test_artifacts_only.py
  tests/unit/production/test_exact_first.py
)
for test_path in "${tests[@]}"; do
  test_file=${test_path%%::*}
  [[ -f "$test_file" ]] || { echo "Required test module or node missing: $test_path" >&2; exit 2; }
done
docker run --rm --network none --read-only --user 10001:10001 \
  --cap-drop ALL --security-opt no-new-privileges:true \
  --tmpfs /tmp:rw,size=4g,mode=1777,uid=10001,gid=10001 \
  --mount "type=bind,source=$PWD/deployment/ci,target=/ci,readonly" \
  --mount "type=bind,source=$PWD/deployment,target=/app/deployment,readonly" \
  --env PYTHONDONTWRITEBYTECODE=1 --env TMPDIR=/tmp \
  --entrypoint python "$image" /ci/run_focused_tests.py "${tests[@]}"
