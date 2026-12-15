"""Health and readiness probe for database, mandatory AI, and localization."""

from fastapi import APIRouter, Depends, Response

from ..dependencies import get_ai_status, get_app_settings, get_database_status
from ..schemas.common import HealthResponse
from ..config import Settings
from ..security.access import require_health_identity

router = APIRouter(tags=["health"])


@router.get(
    "/api/health",
    response_model=HealthResponse,
    response_model_exclude_none=True,
    summary="Service health",
)
def get_health(
    response: Response,
    _identity=Depends(require_health_identity),
    database: str = Depends(get_database_status),
    ai: dict = Depends(get_ai_status),
    settings: Settings = Depends(get_app_settings),
) -> HealthResponse:
    core_healthy = database == "connected" and ai.get("ready") is True
    localization = ai.get("localization") or {}
    localization_degraded = (
        localization.get("method") == "raw_patchcore"
        and localization.get("ready") is not True
    )
    if not core_healthy:
        response.status_code = 503
        return HealthResponse(
            status="degraded",
            service="industrial-vision-anomaly-detection",
            database=database,
            ai=ai,
            upload_max_bytes=settings.max_upload_bytes,
            admin_access_mode=settings.training_admin_access_mode,
            management_enabled=settings.training_management_enabled,
            deployment_mode=settings.deployment_mode,
        )
    if localization_degraded:
        # Optional visualization readiness must not invalidate a correct core
        # classifier/Exact-kNN service. Represent degradation in JSON with 200.
        return HealthResponse(
            status="degraded",
            service="industrial-vision-anomaly-detection",
            database=database,
            ai=ai,
            upload_max_bytes=settings.max_upload_bytes,
            admin_access_mode=settings.training_admin_access_mode,
            management_enabled=settings.training_management_enabled,
            deployment_mode=settings.deployment_mode,
        )
    return HealthResponse(
        status="ok",
        service="industrial-vision-anomaly-detection",
        database=database,
        ai=ai,
        upload_max_bytes=settings.max_upload_bytes,
        admin_access_mode=settings.training_admin_access_mode,
        management_enabled=settings.training_management_enabled,
        deployment_mode=settings.deployment_mode,
    )
