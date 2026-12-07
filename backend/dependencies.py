"""FastAPI dependency wiring (singletons + overrides for tests)."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from .config import Settings, get_settings
from .services.detection_service import DetectionService
from .services.detector_service import DetectorService
from .services.active_runtime_service import ActiveRuntimeService
from .storage.file_storage import FileStorage

_active_runtime_override: ActiveRuntimeService | None = None


def set_active_runtime_override(service: ActiveRuntimeService | None) -> None:
    """Install an isolated lifespan-owned runtime selector for this process."""
    global _active_runtime_override
    _active_runtime_override = service
    get_active_runtime_service.cache_clear()
    get_detection_service.cache_clear()


@lru_cache(maxsize=1)
def get_detector_service() -> DetectorService:
    return DetectorService(bank_dir=get_settings().bank_dir)


@lru_cache(maxsize=1)
def get_storage() -> FileStorage:
    settings = get_settings()
    return FileStorage(root=settings.predictions_dir, max_image_pixels=settings.max_image_pixels)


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
        pipeline=get_active_runtime_service(),
    )


@lru_cache(maxsize=1)
def get_active_runtime_service() -> ActiveRuntimeService:
    """Return the single application-owned, strictly verified active runtime."""
    if _active_runtime_override is not None:
        return _active_runtime_override
    settings = get_settings()
    if settings.localization_method not in {"disabled", "raw_patchcore"}:
        raise ValueError(
            "INSPECTRA_LOCALIZATION_METHOD must be 'disabled' or 'raw_patchcore'."
        )
    from mvtec_system.runtime_artifacts import ManifestDrivenAIRuntime

    patchcore_root = (
        settings.patchcore_localization_artifact_dir
        if settings.localization_method == "raw_patchcore"
        else None
    )
    try:
        runtime = ManifestDrivenAIRuntime(
            settings.exact_knn_artifact_dir,
            patchcore_root,
        )
        return ActiveRuntimeService(runtime)
    except Exception as exc:
        # Keep the service process available for truthful degraded health; do
        # not fall back to another catalog or model on verification failure.
        return ActiveRuntimeService.unavailable(type(exc).__name__)


def get_mvtec_pipeline_service() -> ActiveRuntimeService:
    """Compatibility alias retained for internal callers during migration."""
    return get_active_runtime_service()


def _public_active_model_version(status: dict[str, object]) -> dict[str, str] | None:
    active = status.get("active_model_version")
    if not isinstance(active, dict):
        return None
    model_id = active.get("model_id")
    version_id = active.get("version_id")
    if not isinstance(model_id, str) or not model_id or not isinstance(version_id, str) or not version_id:
        return None
    return {"model_id": model_id, "version_id": version_id}


def get_ai_status() -> dict[str, object]:
    pipeline = get_active_runtime_service()
    status = pipeline.status()
    method = get_settings().localization_method
    internal = pipeline.localization_status()
    if method == "disabled":
        localization = {
            "method": "legacy_exact_knn",
            "status": "legacy",
            "ready": True,
            "configured": False,
            "pair_compatible": False,
        }
    else:
        ready = internal.get("ready") is True
        localization = {
            "method": "raw_patchcore",
            "status": "ready" if ready else "not_ready",
            "ready": ready,
            "artifact_bundle_id": internal.get("artifact_manifest_sha256") if ready else None,
            "degradation_reason": None if ready else "patchcore_artifacts_unavailable",
            "configured": internal.get("configured") is True,
            "pair_compatible": internal.get("pair_compatible") is True,
        }
    return {
        **status,
        # Keep local filesystem paths and private exceptions out of health JSON.
        "message": "Core inference pipeline is ready."
        if status.get("ready") is True
        else "Core inference pipeline is not ready.",
        "localization": localization,
        "integrity_verified": status.get("integrity_verified", False),
        "pair_compatible": status.get("pair_compatible", False),
        "deployment_authorized": status.get("deployment_authorized", False),
        "runtime_profile": status.get("runtime_profile"),
        "classifier_mode": status.get("classifier_mode"),
        "model_id": status.get("model_id"),
        "dataset_id": status.get("dataset_id"),
        "category_count": status.get("category_count", len(status.get("categories", []))),
        "active_model_version": _public_active_model_version(status),
    }


def get_app_settings() -> Settings:
    return get_settings()


def get_database_status() -> str:
    """``'connected'`` or ``'disconnected'`` (never raises; for health checks)."""
    from .database.mongodb import check_connection

    return "connected" if check_connection() else "disconnected"
