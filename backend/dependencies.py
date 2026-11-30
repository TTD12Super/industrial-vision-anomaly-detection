"""FastAPI dependency wiring (singletons + overrides for tests)."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from .config import Settings, get_settings
from .services.detection_service import DetectionService
from .services.detector_service import DetectorService
from .storage.file_storage import FileStorage


@lru_cache(maxsize=1)
def get_detector_service() -> DetectorService:
    return DetectorService(bank_dir=get_settings().bank_dir)


@lru_cache(maxsize=1)
def get_storage() -> FileStorage:
    return FileStorage(root=get_settings().predictions_dir)


@lru_cache(maxsize=1)
def get_detection_repository() -> Any:
    """Shared history repository (raises ``DatabaseUnavailableError`` when down)."""
    from .database.mongodb import get_collection
    from .database.repository import DetectionRepository

    return DetectionRepository(get_collection())


def get_optional_repository() -> Any | None:
    """Repository or ``None`` when MongoDB is down (degraded artifact serving)."""
    from .database.mongodb import DatabaseUnavailableError

    try:
        return get_detection_repository()
    except DatabaseUnavailableError:
        return None


@lru_cache(maxsize=1)
def get_detection_service() -> DetectionService:
    return DetectionService(
        detectors=get_detector_service(),
        storage=get_storage(),
        repository=get_detection_repository(),
        pipeline=get_mvtec_pipeline_service(),
    )


@lru_cache(maxsize=1)
def get_mvtec_pipeline_service():
    from .services.mvtec_pipeline_service import MVTECPipelineService
    settings = get_settings()
    if settings.localization_method not in {"disabled", "raw_patchcore"}:
        raise ValueError(
            "INSPECTRA_LOCALIZATION_METHOD must be 'disabled' or 'raw_patchcore'."
        )
    localizer = None
    if settings.localization_method == "raw_patchcore":
        from .services.patchcore_localization_service import PatchCoreLocalizationService

        localizer = PatchCoreLocalizationService(settings.patchcore_localization_artifact_dir)
    return MVTECPipelineService(
        settings.mvtec_pipeline_artifact_dir,
        localization_service=localizer,
    )


def get_ai_status() -> dict[str, object]:
    pipeline = get_mvtec_pipeline_service()
    status = pipeline.status()
    method = get_settings().localization_method
    if method == "disabled":
        localization = {
            "method": "legacy_exact_knn",
            "status": "legacy",
            "ready": True,
        }
    else:
        internal = pipeline.localization_status()
        ready = internal.get("ready") is True
        localization = {
            "method": "raw_patchcore",
            "status": "ready" if ready else "not_ready",
            "ready": ready,
            "artifact_bundle_id": internal.get("artifact_manifest_sha256") if ready else None,
            "degradation_reason": None if ready else "patchcore_artifacts_unavailable",
        }
    return {
        **status,
        # Keep local filesystem paths and private exceptions out of health JSON.
        "message": "Core inference pipeline is ready."
        if status.get("ready") is True
        else "Core inference pipeline is not ready.",
        "localization": localization,
    }


def get_app_settings() -> Settings:
    return get_settings()


def get_database_status() -> str:
    """``'connected'`` or ``'disconnected'`` (never raises; for health checks)."""
    from .database.mongodb import check_connection

    return "connected" if check_connection() else "disconnected"
