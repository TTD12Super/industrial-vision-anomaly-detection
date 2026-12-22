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
  tests/unit/training/test_training_jobs.py::test_refresh_missing_execution_evidence_is_typed_and_keeps_dispatch_blocked
  tests/unit/training/test_training_jobs.py::test_job_manager_terminalizes_only_verified_prelaunch_namespace_rejection
  tests/unit/training/test_training_jobs.py::test_job_manager_keeps_missing_prelaunch_evidence_unresolved_and_blocks_retry
  tests/unit/training/test_training_jobs.py::test_job_manager_uses_real_supervisor_namespace_rejection_evidence
  tests/unit/training/test_training_jobs.py::test_launch_exception_after_worker_record_does_not_create_second_launch
  tests/unit/training/test_training_jobs.py::test_submit_database_busy_leaves_no_job_and_succeeds_after_lock_release
  tests/unit/training/test_training_jobs.py::test_recover_keeps_legacy_missing_execution_unresolved_and_preserves_history
  tests/unit/training/test_training_jobs.py::test_recover_terminalizes_only_verified_identity_bound_prelaunch_rejection
  tests/unit/training/test_training_jobs.py::test_recover_keeps_unverified_or_conflicting_launch_intent_unresolved
  tests/unit/training/test_training_jobs.py::test_recover_keeps_inaccessible_execution_storage_unresolved
  tests/unit/training/test_training_jobs.py::test_untrusted_synthetic_quiescence_evidence_does_not_unblock_unresolved_job
  tests/unit/training/test_maintenance_quiescence.py
  tests/unit/training/test_namespace_handoff.py
  tests/unit/training/test_training_worker.py::test_orphaned_execution_can_be_explicitly_interrupted_without_losing_failure_evidence
  tests/unit/training/test_training_worker.py::test_orphaned_execution_with_live_owner_remains_unresolved
  tests/unit/training/test_training_worker.py::test_prepared_launch_phase_proves_subprocess_was_not_created
  tests/unit/training/test_training_worker.py::test_spawn_requested_crash_window_remains_unresolved
  tests/unit/training/test_training_worker.py::test_prepared_launch_with_conflicting_candidate_evidence_is_not_rejected_as_prelaunch
  tests/unit/training/test_training_worker.py::test_launch_namespace_rejection_persists_identity_bound_prelaunch_evidence
  tests/unit/training/test_training_worker.py::test_prelaunch_intent_missing_mismatch_and_pending_evidence_are_not_trusted
  tests/unit/training/test_training_worker.py::test_prelaunch_rejection_refuses_conflicting_candidate_root
  tests/unit/training/test_training_worker.py::test_prelaunch_rejection_accepts_explicitly_absent_candidate_root
  tests/unit/training/test_training_worker.py::test_prelaunch_rejection_refuses_candidate_lstat_errors
  tests/unit/training/test_training_worker.py::test_prelaunch_rejection_refuses_inaccessible_candidate_parent
  tests/unit/training/test_training_worker.py::test_supervisor_interpreter_validation_preserves_configured_invocation_path
  tests/unit/training/test_training_worker.py::test_supervisor_preserves_venv_python_symlink_and_child_imports_venv_dependency
  tests/unit/training/test_training_worker.py::test_early_worker_import_failure_is_bounded_redacted_and_reaped
  tests/unit/training/test_training_worker.py::test_worker_diagnostics_drain_output_after_storage_cap
  tests/unit/training/test_training_worker.py::test_worker_log_redacts_complete_authorization_and_quoted_values
  tests/unit/training/test_training_worker.py::test_worker_log_suppresses_paths_with_spaces
  tests/unit/training/test_training_worker.py::test_worker_log_malformed_utf8_is_safely_decoded
  tests/unit/training/test_training_worker.py::test_worker_log_suppresses_invalid_utf8_inside_secret_labels
  tests/unit/training/test_training_worker.py::test_worker_log_suppresses_ambiguous_carriage_return_record
  tests/unit/training/test_training_worker.py::test_worker_log_oversized_unterminated_record_is_suppressed
  tests/unit/training/test_training_worker.py::test_worker_log_redaction_handles_credential_at_read_boundary
  tests/unit/training/test_training_worker.py::test_worker_diagnostics_suppress_oversized_unterminated_secret_record
  tests/unit/training/test_training_worker.py::test_diagnostic_creation_failure_keeps_draining_real_subprocess
  tests/unit/training/test_training_worker.py::test_worker_state_records_sanitized_diagnostic_storage_failure
  tests/unit/training/test_training_worker.py::test_diagnostic_persistence_failures_keep_draining_subprocess
  tests/unit/training/test_training_worker.py::test_failed_worker_startup_records_exit_code_and_releases_namespace_lock
  tests/unit/training/test_training_worker.py::test_worker_startup_timeout_is_distinguished_and_reaped
  tests/unit/training/test_training_progress.py::test_bounded_logs_redact_secrets_and_absolute_paths
  tests/unit/training/test_training_progress.py::test_bounded_log_omits_invalid_utf8_secret_labels_at_api_boundary
  tests/unit/training/test_training_progress.py::test_bounded_log_invalid_utf8_does_not_hide_valid_neighboring_records
  tests/unit/training/test_training_progress.py::test_bounded_logs_redact_authorization_and_space_containing_paths
  tests/unit/training/test_training_progress.py::test_bounded_log_tail_omits_record_when_starting_inside_legacy_secret
  tests/unit/production/test_artifacts_only.py
  tests/unit/production/test_exact_first.py
)
for test_path in "${tests[@]}"; do
  test_file=${test_path%%::*}
  [[ -f "$test_file" ]] || { echo "Required test module or node missing: $test_path" >&2; exit 2; }
done
container="inspectra-focused-ci-${GITHUB_RUN_ID:-local}-${BASHPID}-${RANDOM}"
trap 'timeout 15s docker rm -f "$container" >/dev/null 2>&1 || true' EXIT
timeout --kill-after=15s 25m docker run --name "$container" --rm --network none --read-only --user 10001:10001 \
  --cap-drop ALL --security-opt no-new-privileges:true \
  --tmpfs /tmp:rw,size=4g,mode=1777,uid=10001,gid=10001 \
  --mount "type=bind,source=$PWD/deployment/ci,target=/ci,readonly" \
  --mount "type=bind,source=$PWD/deployment,target=/app/deployment,readonly" \
  --env PYTHONDONTWRITEBYTECODE=1 --env TMPDIR=/tmp \
  --entrypoint python "$image" /ci/run_focused_tests.py "${tests[@]}"
