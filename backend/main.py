"""FastAPI application: Industrial Vision Anomaly Detection API."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from starlette.exceptions import HTTPException as StarletteHTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .api import categories, detection, health, training_management
from .config import get_settings
from .database.mongodb import DatabaseUnavailableError
from .dependencies import get_active_runtime_service
from .middleware.dataset_import_request_limit import DatasetImportRequestLimitMiddleware
from .middleware.security_headers import SecurityHeadersMiddleware
from .middleware.detection_request_limit import DetectionRequestLimitMiddleware
from .middleware.protected_api_auth import ProtectedApiAuthMiddleware
from .middleware.lifecycle_admission import LifecycleAdmissionMiddleware
from .security.access import require_operator

logger = logging.getLogger("backend")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize the inspection runtime and optional isolated management plane."""
    settings = get_settings()
    management = None
    dispatcher = None
    if settings.training_management_enabled:
        from .services.training_management_composition import compose_training_management
        management, dispatcher = compose_training_management(settings)
        app.state.training_management = management
        app.state.training_management_readiness = {"configured": True, "ready": False,
                                                   "namespace": settings.training_namespace}
        from .dependencies import set_active_runtime_override
        set_active_runtime_override(management.active_runtime_service)
        dispatcher.start()
        app.state.training_management_readiness = {"configured": True, "ready": True,
                                                   "namespace": settings.training_namespace}
    else:
        app.state.training_management = None
        app.state.training_management_readiness = {"configured": False, "ready": False,
                                                   "reason": "disabled_by_configuration"}
    try:
        from .database.mongodb import connect
        from .database.repository import ensure_indexes

        client = connect(settings)
        ensure_indexes(client[settings.mongodb_database][settings.mongodb_collection])
        logger.info("Startup complete (database=connected).")
    except DatabaseUnavailableError:
        logger.warning("Startup complete in degraded mode (database unavailable).")
    pipeline = get_active_runtime_service()
    if not pipeline.initialize():
        logger.warning("AI pipeline is not ready: %s", pipeline.status()["message"])
    else:
        logger.info("AI pipeline initialized (%d categories).", len(pipeline.categories))
    logger.info(
        "Starting API (deployment_mode=%s, cors_origin_count=%d).",
        settings.deployment_mode,
        len(settings.cors_origins),
    )
    yield
    if dispatcher is not None:
        try:
            dispatcher.close(timeout_seconds=40.0)
        except Exception:
            logger.exception("Training dispatcher shutdown did not complete cleanly.")
    if management is not None and management.evaluation_executor is not None:
        try:
            management.evaluation_executor.close(wait=True)
        except Exception:
            logger.exception("Training evaluation executor shutdown failed.")
    if management is not None and management.active_runtime_service is not None:
        try:
            management.active_runtime_service.close()
        except Exception:
            logger.exception("Isolated model activation runtime cleanup failed.")
        from .dependencies import set_active_runtime_override
        set_active_runtime_override(None)
    try:
        from .database.mongodb import close_client

        close_client()
    except Exception:  # shutdown must not fail
        logger.exception("Error closing MongoDB client.")
    if management is None:
        try:
            get_active_runtime_service().close()
        except Exception:  # shutdown must not fail
            logger.exception("Error releasing inference resources.")


settings = get_settings()
app = FastAPI(
    title="Industrial Vision Anomaly Detection API",
    description=(
        "REST API for automatic MVTec product classification and anomaly detection "
        "using the unified `src/mvtec_system` pipeline."
    ),
    version="0.1.0",
    docs_url=None if settings.deployment_mode == "protected_cloud" else "/docs",
    redoc_url=None if settings.deployment_mode == "protected_cloud" else "/redoc",
    openapi_url=None if settings.deployment_mode == "protected_cloud" else "/openapi.json",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(
    DatasetImportRequestLimitMiddleware,
    max_request_bytes=settings.dataset_import_max_request_bytes,
)
app.add_middleware(DetectionRequestLimitMiddleware,
                   max_request_bytes=settings.max_upload_bytes + 1024 * 1024)
app.add_middleware(SecurityHeadersMiddleware, deployment_mode=settings.deployment_mode,
                   allowed_origins=settings.allowed_browser_origins)
# Added before auth so ProtectedApiAuthMiddleware remains the outer middleware:
# invalid remote credentials are rejected before lifecycle state is consulted.
if settings.deployment_mode == "protected_cloud":
    app.add_middleware(LifecycleAdmissionMiddleware,
                       root=os.environ.get("INSPECTRA_LIFECYCLE_ROOT",
                                           "/var/lib/inspectra/management/lifecycle"))
app.add_middleware(ProtectedApiAuthMiddleware, settings=settings)


@app.exception_handler(DatabaseUnavailableError)
async def database_unavailable_handler(request: Request, exc: DatabaseUnavailableError):
    return JSONResponse(status_code=503, content={"detail": "Database is unavailable."})


@app.exception_handler(StarletteHTTPException)
async def safe_http_error_handler(request: Request, exc: StarletteHTTPException):
    if request.scope.get("state", {}).get("inspectra_body_limit_exceeded"):
        return JSONResponse(status_code=413, content={"detail": "Multipart request exceeds configured dataset limits."},
                            headers=exc.headers)
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail}, headers=exc.headers)


app.include_router(health.router)
app.include_router(categories.router)
app.include_router(detection.router)
app.include_router(training_management.router)


@app.get("/", tags=["health"], summary="API root", dependencies=[Depends(require_operator)])
def read_root() -> dict[str, str]:
    return {"message": "Industrial Vision Anomaly Detection API. See /docs."}
