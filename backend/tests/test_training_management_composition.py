from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

from backend.config import build_settings
from backend.services.active_runtime_service import ActiveRuntimeService
from backend.services.training_management_composition import compose_training_management
from backend.services.training_management_composition import LocalTrainingDispatcher


class _ObserverError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class _ObserverManager:
    def __init__(self):
        self.error = None

    def refresh(self, _context, _job_id):
        if self.error is not None:
            raise self.error


def _observer_item():
    return SimpleNamespace(job_id="a" * 32, attempts=({"worker_execution_id": "b" * 32},))


def test_observer_deduplicates_identical_missing_evidence_warning(caplog):
    manager = _ObserverManager()
    manager.error = _ObserverError("WORKER_EVIDENCE_UNAVAILABLE", "missing worker evidence")
    dispatcher = LocalTrainingDispatcher(manager, namespace="test", poll_seconds=1)

    dispatcher._observe_job(_observer_item())
    dispatcher._observe_job(_observer_item())

    warnings = [record for record in caplog.records if record.levelname == "WARNING"]
    assert len(warnings) == 1
    assert "job=" + "a" * 32 in warnings[0].message
    assert "execution=" + "b" * 32 in warnings[0].message
    assert "WORKER_EVIDENCE_UNAVAILABLE" in warnings[0].message


def test_observer_reports_changed_error_and_recovery(caplog):
    caplog.set_level(logging.INFO, logger="backend.services.training_management_composition")
    manager = _ObserverManager()
    dispatcher = LocalTrainingDispatcher(manager, namespace="test", poll_seconds=1)
    manager.error = _ObserverError("WORKER_EVIDENCE_UNAVAILABLE", "missing state")
    dispatcher._observe_job(_observer_item())
    manager.error = _ObserverError("PROCESS_OWNERSHIP_UNRESOLVED", "owner uncertain")
    dispatcher._observe_job(_observer_item())
    manager.error = None
    dispatcher._observe_job(_observer_item())

    warnings = [record for record in caplog.records if record.levelname == "WARNING"]
    recoveries = [record for record in caplog.records if record.levelname == "INFO"]
    assert len(warnings) == 2
    assert "WORKER_EVIDENCE_UNAVAILABLE" in warnings[0].message
    assert "PROCESS_OWNERSHIP_UNRESOLVED" in warnings[1].message
    assert len(recoveries) == 1 and "recovered" in recoveries[0].message


class _BaselineRuntime:
    categories = ("frozen_baseline",)

    def status(self):
        return {"ready": True, "deployment_authorized": True, "categories": list(self.categories)}

    def initialize(self):
        return True

    def infer(self, _image):
        return {"status": "completed", "category": "frozen_baseline", "decision": "GOOD"}

    def close(self):
        return None


def test_closed_gate_observes_active_job_before_certifying():
    events = []
    item = SimpleNamespace(job_id="a" * 32, attempts=(), state="RUNNING")
    gate = SimpleNamespace(state=lambda: {"status": "CLOSING"})
    manager = SimpleNamespace(
        list=lambda *args, **kwargs: [item],
        refresh=lambda *args: events.append("refresh"),
    )
    dispatcher = LocalTrainingDispatcher(manager, namespace="test", poll_seconds=0, lifecycle_gate=gate)
    dispatcher._lease = SimpleNamespace(__exit__=lambda *args: events.append("release"))
    dispatcher._stop.wait = lambda *args: dispatcher._stop.set()

    def certify(*args, **kwargs):
        events.append("certify")
        dispatcher._stop.set()

    manager.certify_maintenance_quiescence = certify
    dispatcher._run()
    assert events == ["refresh", "certify", "release"]


def test_opt_in_composition_uses_real_local_services_and_separate_storage(tmp_path: Path, monkeypatch):
    cache = tmp_path / "dino-cache"
    cache.mkdir()
    settings = build_settings({
        "INSPECTRA_TRAINING_MANAGEMENT_ENABLED": "true",
        "INSPECTRA_ADMIN_TOKEN": "test-only-token-value-that-is-not-published",
        "INSPECTRA_TRAINING_MANAGEMENT_ROOT": str(tmp_path / "management"),
        "INSPECTRA_TRAINING_DINO_CACHE_DIR": str(cache),
        "INSPECTRA_TRAINING_NAMESPACE": "composition-test",
        "MAX_UPLOAD_SIZE_MB": "10",
        "INSPECTRA_DATASET_IMPORT_MAX_ARCHIVE_MB": "1024",
        "INSPECTRA_DATASET_IMPORT_MAX_FILE_MB": "10",
        "INSPECTRA_DATASET_IMPORT_MAX_TOTAL_MB": "64",
    }, project_root=Path(__file__).resolve().parents[2])
    baseline = ActiveRuntimeService(_BaselineRuntime())
    monkeypatch.setattr("backend.dependencies.get_active_runtime_service", lambda: baseline)
    services, dispatcher = compose_training_management(settings)
    try:
        assert services.managed_root == tmp_path / "management" / "managed"
        assert services.upload_staging_root == tmp_path / "management" / "upload-staging"
        assert services.import_limits.max_input_bytes == 1024 * 1024 * 1024
        assert services.import_limits.max_single_file_bytes == 10 * 1024 * 1024
        assert services.import_limits.max_total_bytes == 64 * 1024 * 1024
        assert settings.max_upload_bytes == 10 * 1024 * 1024
        assert services.training_jobs.namespace == "composition-test"
        assert services.progress.manager is services.training_jobs
        assert services.registry.candidate_root == tmp_path / "management" / "workers"
        assert services.activation.status()["active"] is None
        assert services.active_runtime_service.categories == ["frozen_baseline"]
        assert dispatcher.manager is services.training_jobs
        roots = services.training_jobs.supervisor._validate_roots()
        assert roots[0] == tmp_path / "management" / "workers"
        assert roots[1] == tmp_path / "management" / "managed"
        assert not (tmp_path / "management" / "jobs.sqlite").is_relative_to(Path(__file__).resolve().parents[2])
    finally:
        services.evaluation_executor.close(wait=True)
        services.active_runtime_service.close()
