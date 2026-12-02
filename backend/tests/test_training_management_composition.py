from __future__ import annotations

from pathlib import Path

from backend.config import build_settings
from backend.services.active_runtime_service import ActiveRuntimeService
from backend.services.training_management_composition import compose_training_management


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
