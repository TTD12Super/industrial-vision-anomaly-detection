"""Health and readiness probe for database, mandatory AI, and localization."""

from fastapi import APIRouter, Depends, Response

from ..dependencies import get_ai_status, get_database_status
from ..schemas.common import HealthResponse

router = APIRouter(tags=["health"])


@router.get(
    "/api/health",
    response_model=HealthResponse,
    response_model_exclude_none=True,
    summary="Service health",
)
def get_health(
    response: Response,
    database: str = Depends(get_database_status),
    ai: dict = Depends(get_ai_status),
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
        )
    if localization_degraded:
        # Optional visualization readiness must not invalidate a correct core
        # classifier/Exact-kNN service. Represent degradation in JSON with 200.
        return HealthResponse(
            status="degraded",
            service="industrial-vision-anomaly-detection",
            database=database,
            ai=ai,
        )
    return HealthResponse(
        status="ok",
        service="industrial-vision-anomaly-detection",
        database=database,
        ai=ai,
    )
