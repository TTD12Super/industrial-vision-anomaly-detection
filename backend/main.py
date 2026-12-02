"""FastAPI application: Industrial Vision Anomaly Detection API."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .api import categories, detection, health, training_management
from .config import get_settings
from .database.mongodb import DatabaseUnavailableError
from .dependencies import get_active_runtime_service
from .middleware.dataset_import_request_limit import DatasetImportRequestLimitMiddleware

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
        "Starting API (bank_dir=%s, predictions_dir=%s, cors=%s).",
        settings.bank_dir,
        settings.predictions_dir,
        settings.cors_origins,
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


app = FastAPI(
    title="Industrial Vision Anomaly Detection API",
    description=(
        "REST API for automatic MVTec product classification and anomaly detection "
        "using the unified `src/mvtec_system` pipeline."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

settings = get_settings()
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


@app.exception_handler(DatabaseUnavailableError)
async def database_unavailable_handler(request: Request, exc: DatabaseUnavailableError):
    return JSONResponse(status_code=503, content={"detail": "Database is unavailable."})


app.include_router(health.router)
app.include_router(categories.router)
app.include_router(detection.router)
app.include_router(training_management.router)


@app.get("/", tags=["health"], summary="API root")
def read_root() -> dict[str, str]:
    return {"message": "Industrial Vision Anomaly Detection API. See /docs."}
