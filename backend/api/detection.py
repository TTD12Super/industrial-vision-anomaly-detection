"""Detection endpoints: upload -> inference -> history -> artifacts."""

from __future__ import annotations

import logging
from functools import partial

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from ..config import Settings
from ..database.mongodb import DatabaseUnavailableError
from ..database.repository import serialize_detection
from ..dependencies import (
    get_app_settings,
    get_detection_repository,
    get_detection_service,
    get_optional_repository,
    get_storage,
)
from ..schemas.detection import (
    DeleteDetectionResponse,
    DetectionDetail,
    DetectionListResponse,
    DetectionResponse,
    DetectionSummary,
    UnknownDetectionResponse,
)
from ..services.detection_service import (
    DetectionService,
    PersistenceError,
    UploadTooLargeError,
)
from ..services.active_runtime_service import ActiveRuntimeUnavailable
from ..services.detector_service import BankNotAvailableError, ModelNotAvailableError
from ..services.mvtec_pipeline_service import PipelineNotReadyError
from ..storage.file_storage import FileStorage
from ..storage.file_storage import validate_prediction_id
from ..security.access import acquire_inference_slot, require_admin_identity, require_operator
from ..config import get_settings

try:
    from pymongo.errors import PyMongoError
except ImportError:  # pragma: no cover - fallback when driver is missing

    class PyMongoError(Exception):
        """Fallback so routes import without pymongo installed."""


logger = logging.getLogger(__name__)

router = APIRouter(tags=["detection"], dependencies=[Depends(require_operator)])

_MEDIA_TYPES = {"input": "image/png", "heatmap": "image/png", "overlay": "image/png"}


@router.post(
    "/api/detect",
    response_model=DetectionResponse | UnknownDetectionResponse,
    summary="Detect anomalies in an uploaded image",
    description=(
        "Multipart upload with `file` (JPEG/PNG/WEBP). The classifier identifies "
        "the category and Exact-kNN returns the calibrated GOOD/DEFECT decision, "
        "image score, and image threshold. Optional Raw PatchCore localization "
        "metadata and visualization URLs are present only when configured; "
        "localization never changes the Exact-kNN decision. `category` is optional "
        "for legacy clients."
    ),
)
async def detect_anomaly(
    category: str | None = Form(default=None, description="Deprecated category hint for legacy clients."),
    file: UploadFile = File(description="Image file (JPEG/PNG/WEBP, max 10 MB)."),
    service: DetectionService = Depends(get_detection_service),
    settings: Settings = Depends(get_app_settings),
) -> DetectionResponse | UnknownDetectionResponse:
    data = await file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds the configured limit.")
    try:
        slot = acquire_inference_slot(settings.max_concurrent_inference)
        try:
            result = await run_in_threadpool(partial(
                service.run_detection,
                category=(category or "").strip(), data=data, filename=file.filename,
                content_type=file.content_type, max_bytes=settings.max_upload_bytes,
            ))
        finally:
            slot.release()
    except UploadTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (BankNotAvailableError, ModelNotAvailableError, PersistenceError, ActiveRuntimeUnavailable) as exc:
        # Keep the long-standing safe availability wording without returning
        # exception details that may include machine-specific paths.
        message = (
            "Detection could not be saved; please retry."
            if isinstance(exc, PersistenceError)
            else "Feature bank or model not available."
        )
        raise HTTPException(status_code=503, detail=message) from exc
    except PipelineNotReadyError as exc:
        raise HTTPException(
            status_code=503, detail="production artifacts missing or incompatible."
        ) from exc
    except RuntimeError as exc:
        logger.exception("Detection failed (category=%s).", category)
        raise HTTPException(status_code=500, detail="Inference failed.") from exc
    if result.get("status") == "unknown_product_category":
        return UnknownDetectionResponse(**result)
    return DetectionResponse(**result)


@router.get(
    "/api/detections",
    response_model=DetectionListResponse,
    summary="List detection history (newest first)",
    description="Filters match stored records and may span model versions. Optional dataset_id and model_id filters distinguish provenance; legacy records without these fields remain in unfiltered history.",
)
def list_detections(
    page: int = Query(1, ge=1, description="Page number (1-based)."),
    page_size: int = Query(20, ge=1, le=100, description="Items per page (max 100)."),
    category: str | None = Query(None, max_length=128, description="Filter by stored category across active and historical models."),
    dataset_id: str | None = Query(None, max_length=256, description="Filter by recorded dataset identity."),
    model_id: str | None = Query(None, max_length=256, description="Filter by recorded model identity."),
    min_score: float | None = Query(None, description="Minimum anomaly score."),
    max_score: float | None = Query(None, description="Maximum anomaly score."),
    sort_order: str = Query("desc", description="'asc' or 'desc' by creation time."),
    repository=Depends(get_detection_repository),
) -> DetectionListResponse:
    if min_score is not None and max_score is not None and min_score > max_score:
        raise HTTPException(status_code=400, detail="min_score must be <= max_score.")
    if sort_order not in ("asc", "desc"):
        raise HTTPException(status_code=400, detail="sort_order must be 'asc' or 'desc'.")
    try:
        items, total = repository.list_detections(
            category=category,
            min_score=min_score,
            max_score=max_score,
            page=page,
            page_size=page_size,
            sort_order=sort_order,
            dataset_id=dataset_id,
            model_id=model_id,
        )
    except PyMongoError as exc:
        raise HTTPException(status_code=503, detail="Detection history is unavailable.") from exc
    return DetectionListResponse(
        items=[DetectionSummary(**serialize_detection(doc)) for doc in items],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get(
    "/api/detections/{prediction_id}",
    response_model=DetectionDetail,
    summary="Get one detection",
    responses={404: {"description": "Detection not found."}},
)
def get_detection(
    prediction_id: str,
    repository=Depends(get_detection_repository),
) -> DetectionDetail:
    try:
        document = repository.get_detection(prediction_id)
    except PyMongoError as exc:
        raise HTTPException(status_code=503, detail="Detection history is unavailable.") from exc
    serialized = serialize_detection(document)
    if serialized is None:
        raise HTTPException(status_code=404, detail="Detection not found.")
    return DetectionDetail(**serialized)


@router.delete(
    "/api/detections/{prediction_id}",
    response_model=DeleteDetectionResponse,
    summary="Delete a detection and its artifacts",
    responses={404: {"description": "Detection not found."}},
)
def delete_detection(
    prediction_id: str,
    authorization: str | None = Header(default=None),
    _identity=Depends(require_admin_identity),
    service: DetectionService = Depends(get_detection_service),
) -> DeleteDetectionResponse:
    settings = get_settings()
    if settings.deployment_mode == "protected_cloud":
        from .training_management import _admin
        _admin(authorization)
    try:
        deleted_id = service.delete_detection(prediction_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail="Detection not found.") from exc
    except PersistenceError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except PyMongoError as exc:
        raise HTTPException(status_code=503, detail="Detection history is unavailable.") from exc
    return DeleteDetectionResponse(
        message="Detection deleted successfully", prediction_id=deleted_id
    )


@router.get(
    "/api/detections/{prediction_id}/{kind}",
    summary="Download a stored detection artifact",
    description="`kind` is one of `input`, `heatmap`, `overlay`.",
    responses={404: {"description": "Prediction or artifact not found."}},
)
def get_artifact(
    prediction_id: str,
    kind: str,
    storage: FileStorage = Depends(get_storage),
    repository=Depends(get_optional_repository),
) -> FileResponse:
    try:
        validate_prediction_id(prediction_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Prediction or artifact not found.") from exc
    if kind not in _MEDIA_TYPES:
        raise HTTPException(status_code=404, detail="Prediction or artifact not found.")
    if repository is not None:
        try:
            if not repository.exists(prediction_id):
                raise HTTPException(status_code=404, detail="Prediction not found.")
        except HTTPException:
            raise
        except (PyMongoError, DatabaseUnavailableError) as exc:
            # Degraded mode (DB down): fall back to filesystem-only serving.
            logger.warning("History lookup failed for prediction artifact (%s); serving from disk.", type(exc).__name__)
    try:
        path = storage.get_file(prediction_id, kind)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail="Prediction or artifact not found.") from exc
    return FileResponse(
        path,
        media_type=_MEDIA_TYPES[kind],
        headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"},
    )
