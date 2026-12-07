"""Authenticated opt-in API for local managed training and model operations."""
from __future__ import annotations
from dataclasses import dataclass
import hmac, json, re, tempfile
from pathlib import Path
from typing import Any
from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Query, Request, UploadFile
from pydantic import BaseModel, Field
from backend.config import get_settings
from backend.security.access import require_admin_identity

router = APIRouter(prefix="/api/v3", tags=["training-management"], dependencies=[Depends(require_admin_identity)])
_ID = re.compile(r"^[0-9a-f]{32}$")
_COMPONENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._ -]{0,127}$")
_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}

@dataclass(frozen=True)
class TrainingManagementServices:
    managed_root: Path
    upload_staging_root: Path
    import_limits: Any
    validation_config: Any
    training_jobs: Any
    progress: Any
    registry: Any
    activation: Any | None = None
    evaluation_executor: Any | None = None
    active_runtime_service: Any | None = None

class TrainingSubmitBody(BaseModel):
    import_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    validation_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    idempotency_key: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$")

class ModelVersionBody(BaseModel):
    model_id: str = Field(min_length=1, max_length=64)
    version_id: str = Field(min_length=1, max_length=64)
    expected_active_model_id: str | None = None
    expected_active_version_id: str | None = None

class EvaluationRequestBody(ModelVersionBody):
    import_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    validation_id: str = Field(pattern=r"^[0-9a-f]{32}$")

class ModelRegistrationBody(BaseModel):
    model_id: str = Field(min_length=1, max_length=64)
    version_id: str = Field(min_length=1, max_length=64)
    candidate_reference: str = Field(min_length=1, max_length=512)
    job_id: str | None = None
    attempt_id: str | None = None

def _admin(authorization: str | None) -> str:
    configured = get_settings().training_admin_token
    scheme, _, token = (authorization or "").partition(" ")
    if not configured:
        raise HTTPException(503, "Training management authorization is not configured.")
    if scheme.lower() != "bearer" or not token or not hmac.compare_digest(token, configured):
        raise HTTPException(401, "Administrator authorization is required.", headers={"WWW-Authenticate": "Bearer"})
    return "configured-local-administrator"

def _services(request: Request) -> TrainingManagementServices:
    value = getattr(request.app.state, "training_management", None)
    if not isinstance(value, TrainingManagementServices):
        raise HTTPException(503, "Training management services are not configured.")
    return value

def _context(services: TrainingManagementServices):
    from mvtec_system.training_jobs import local_operator_context
    return local_operator_context("configured-local-administrator", services.training_jobs.namespace)

def _error(exc: Exception) -> HTTPException:
    code = str(getattr(exc, "code", "MANAGEMENT_OPERATION_FAILED"))
    message = str(getattr(exc, "message", "The management operation could not be completed."))
    status = 409 if code in {"QUEUE_FULL", "IDEMPOTENCY_CONFLICT", "ACTIVE_WORKER_LIMIT", "ATTEMPT_LIMIT"} else 400
    return HTTPException(status, {"code": code, "message": message})

def _relative_path(value: str) -> Path:
    if not isinstance(value, str) or not value or value.startswith("/") or "\\" in value or "\x00" in value:
        raise HTTPException(400, "Uploaded relative path is invalid.")
    parts = value.split("/")
    if any(part in {"", ".", ".."} or not _COMPONENT.fullmatch(part) or part.endswith((".", " ")) or ":" in part or part.split(".", 1)[0].upper() in _RESERVED for part in parts):
        raise HTTPException(400, "Uploaded relative path is invalid.")
    return Path(*parts)

async def _stream(upload: UploadFile, target: Path, *, limit: int, total: int, aggregate_limit: int) -> int:
    target.parent.mkdir(parents=True, exist_ok=True)
    size = 0
    with target.open("xb") as output:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > limit or total + size > aggregate_limit:
                raise HTTPException(413, "Upload exceeds configured dataset limits.")
            output.write(chunk)
    return size

@router.get("/management/status")
def management_status(request: Request, authorization: str | None = Header(default=None)):
    _admin(authorization)
    svc = _services(request)
    return {"configured": True, "namespace": svc.training_jobs.namespace,
            "activation": svc.activation.status() if svc.activation else None,
            "authentication": "server-configured bearer"}

@router.post("/datasets/import")
async def import_dataset_api(request: Request, source_type: str = Form(...), profile: str = Form(...),
                             files: list[UploadFile] = File(...), relative_paths: list[str] = Form(default=[]),
                             display_name: str | None = Form(default=None),
                             authorization: str | None = Header(default=None)):
    _admin(authorization)
    svc = _services(request)
    from mvtec_system.data.dataset_import import DatasetImportRequest, import_dataset
    limits = svc.import_limits
    if source_type not in {"folder", "zip"} or profile not in {"train_only_anomaly", "labeled_evaluation"}:
        raise HTTPException(400, "Source type or profile is unsupported.")
    if not files or len(files) > limits.max_files:
        raise HTTPException(413, "Upload file count exceeds configured limits.")
    if source_type == "zip" and (len(files) != 1 or relative_paths):
        raise HTTPException(400, "ZIP import requires one archive and no relative paths.")
    if source_type == "folder" and len(relative_paths) != len(files):
        raise HTTPException(400, "Folder import requires one relative path per file.")
    svc.upload_staging_root.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix="inspectra-upload-", dir=svc.upload_staging_root) as folder:
            temp = Path(folder)
            total = 0
            if source_type == "zip":
                source = temp / "received.zip"
                await _stream(files[0], source, limit=limits.max_input_bytes, total=0, aggregate_limit=limits.max_input_bytes)
            else:
                source = temp / "folder"
                source.mkdir()
                paths = [_relative_path(item) for item in relative_paths]
                keys = [item.as_posix().casefold() for item in paths]
                if len(set(keys)) != len(keys):
                    raise HTTPException(400, "Upload contains duplicate or case-colliding paths.")
                for upload, relative in zip(files, paths, strict=True):
                    total += await _stream(upload, source / relative, limit=limits.max_single_file_bytes,
                                           total=total, aggregate_limit=limits.max_total_bytes)
            result = import_dataset(DatasetImportRequest(source=source, source_type=source_type,
                managed_root=svc.managed_root, profile=profile, display_name=display_name, limits=limits))
            return result.to_dict()
    except HTTPException:
        raise
    except Exception as exc:
        raise _error(exc) from exc
    finally:
        for upload in files:
            await upload.close()

@router.get("/datasets/{import_id}")
def dataset_detail(request: Request, import_id: str, authorization: str | None = Header(default=None)):
    _admin(authorization)
    if not _ID.fullmatch(import_id):
        raise HTTPException(404, "Dataset import was not found.")
    root = _services(request).managed_root / "imports" / import_id
    try:
        if root.is_symlink() or not root.is_dir():
            raise OSError
        manifest = json.loads((root / "import_manifest.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise HTTPException(404, "Dataset import was not found.")
    validations = []
    receipt_root = root / "validation_receipts"
    if receipt_root.is_dir() and not receipt_root.is_symlink():
        for receipt_path in sorted(receipt_root.glob("*.json"), key=lambda item: item.name):
            if not _ID.fullmatch(receipt_path.stem) or receipt_path.is_symlink():
                continue
            try:
                receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
                validations.append({key: receipt.get(key) for key in ("validation_id", "status", "profile", "training_eligible", "evaluation_eligible", "dataset_spec_fingerprint")})
            except (OSError, UnicodeError, json.JSONDecodeError):
                continue
    return {"import_id": import_id, "status": manifest.get("import_status"), "profile": manifest.get("profile"),
            "content_fingerprint": manifest.get("import_content_fingerprint"),
            "file_count": manifest.get("file_count"), "validations": validations}

@router.post("/evaluations", status_code=202)
def request_evaluation(request: Request, body: EvaluationRequestBody,
                       authorization: str | None = Header(default=None)):
    _admin(authorization)
    services = _services(request)
    if services.evaluation_executor is None:
        raise HTTPException(503, "Bounded evaluation service is not configured.")
    try:
        from mvtec_system.data.managed_validation import verify_validation_current
        current = verify_validation_current(services.managed_root, body.import_id, body.validation_id,
                                           config=services.validation_config)
        if not current.current or not current.evaluation_eligible:
            raise HTTPException(409, "Evaluation requires a current validated labeled-evaluation dataset.")
        record = services.registry.get(body.model_id, body.version_id)
        if services.registry.verify_current(body.model_id, body.version_id).get("integrity_state") != "verified":
            raise HTTPException(409, "Registered model artifacts failed integrity verification.")
        candidate, _ = services.registry._resolve_candidate(record["candidate_reference"])
        import_root = services.managed_root / "imports" / body.import_id
        manifest = json.loads((import_root / "import_manifest.json").read_text(encoding="utf-8"))
        content_root = import_root / "content"
        selected = manifest.get("selected_relative_root")
        if selected not in (None, "."):
            content_root = content_root / _relative_path(selected)
        content_root = content_root.resolve(strict=True)
        if not content_root.is_relative_to((import_root / "content").resolve(strict=True)):
            raise HTTPException(400, "Managed evaluation root escaped imported content.")
        return services.evaluation_executor.submit(candidate, content_root)
    except HTTPException:
        raise
    except Exception as exc:
        raise _error(exc) from exc

@router.get("/evaluations/{evaluation_id}")
def get_evaluation(request: Request, evaluation_id: str, model_id: str, version_id: str,
                   authorization: str | None = Header(default=None)):
    _admin(authorization)
    services = _services(request)
    if services.evaluation_executor is None:
        raise HTTPException(503, "Bounded evaluation service is not configured.")
    try:
        result = services.evaluation_executor.get(evaluation_id)
        if result.get("status") == "completed":
            existing = services.registry.evaluations(model_id, version_id)
            if not any(item.get("evaluation_id") == evaluation_id for item in existing):
                services.registry.associate_evaluation(model_id, version_id, evaluation_id, result)
        return result
    except Exception as exc:
        raise _error(exc) from exc

@router.get("/datasets")
def list_datasets(request: Request, authorization: str | None = Header(default=None)):
    _admin(authorization)
    imports = _services(request).managed_root / "imports"
    items = []
    if imports.is_dir():
        for root in sorted(imports.iterdir(), key=lambda item: item.name):
            if not _ID.fullmatch(root.name) or root.is_symlink() or not root.is_dir():
                continue
            try:
                manifest = json.loads((root / "import_manifest.json").read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError):
                continue
            items.append({"import_id": root.name, "profile": manifest.get("profile"),
                          "content_fingerprint": manifest.get("content_fingerprint"),
                          "file_count": len(manifest.get("files", [])), "status": manifest.get("status")})
    return {"items": items}

@router.post("/datasets/{import_id}/validate")
def validate_dataset_api(request: Request, import_id: str, profile: str | None = None,
                         authorization: str | None = Header(default=None)):
    _admin(authorization)
    if not _ID.fullmatch(import_id):
        raise HTTPException(404, "Dataset import was not found.")
    svc = _services(request)
    from mvtec_system.data.managed_validation import ManagedDatasetValidationRequest, validate_managed_dataset
    try:
        result = validate_managed_dataset(ManagedDatasetValidationRequest(
            svc.managed_root, import_id, profile, limits=svc.validation_config.limits), config=svc.validation_config)
        if result.receipt is not None:
            return {**result.receipt.to_dict(), "state": result.state}
        return {
            "state": result.state,
            "import_id": result.import_id,
            "validation_id": result.validation_id,
            "error": result.error,
        }
    except Exception as exc:
        raise _error(exc) from exc

@router.post("/training/jobs")
def submit_job(request: Request, body: TrainingSubmitBody, authorization: str | None = Header(default=None)):
    _admin(authorization)
    svc = _services(request)
    from mvtec_system.training_jobs import TrainingJobRequest
    try:
        job = svc.training_jobs.submit(_context(svc), TrainingJobRequest(body.import_id, body.validation_id, body.idempotency_key))
        return job.to_dict() if callable(getattr(job, "to_dict", None)) else vars(job)
    except Exception as exc:
        raise _error(exc) from exc

@router.get("/training/jobs")
def list_jobs(request: Request, limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0),
              authorization: str | None = Header(default=None)):
    _admin(authorization)
    svc = _services(request)
    try:
        values = svc.training_jobs.list(_context(svc), limit=limit, offset=offset)
        return {"items": [item.to_dict() if callable(getattr(item, "to_dict", None)) else vars(item) for item in values]}
    except Exception as exc:
        raise _error(exc) from exc

@router.get("/training/jobs/{job_id}")
def get_job(request: Request, job_id: str, authorization: str | None = Header(default=None)):
    _admin(authorization)
    svc = _services(request)
    try:
        item = svc.training_jobs.get(_context(svc), job_id)
        return item.to_dict() if callable(getattr(item, "to_dict", None)) else vars(item)
    except Exception as exc:
        raise _error(exc) from exc

@router.get("/training/jobs/{job_id}/progress")
def get_progress(request: Request, job_id: str, attempt_id: str | None = None,
                 after_sequence: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=200),
                 authorization: str | None = Header(default=None)):
    _admin(authorization)
    svc = _services(request)
    try:
        item = svc.progress.get_progress(_context(svc), job_id, attempt_id=attempt_id,
                                         after_sequence=after_sequence, limit=limit)
        return item.to_dict() if callable(getattr(item, "to_dict", None)) else vars(item)
    except Exception as exc:
        raise _error(exc) from exc

@router.get("/training/jobs/{job_id}/logs")
def get_job_logs(request: Request, job_id: str, attempt_id: str | None = None,
                 maximum_bytes: int = Query(65536, ge=1, le=1048576),
                 authorization: str | None = Header(default=None)):
    _admin(authorization)
    svc = _services(request)
    try:
        return {"job_id": job_id, "attempt_id": attempt_id,
                "text": svc.progress.get_bounded_log(_context(svc), job_id, attempt_id=attempt_id,
                                                     maximum_bytes=maximum_bytes)}
    except Exception as exc:
        raise _error(exc) from exc

@router.post("/training/jobs/{job_id}/cancel")
def cancel_job(request: Request, job_id: str, authorization: str | None = Header(default=None)):
    _admin(authorization)
    svc = _services(request)
    try:
        item = svc.training_jobs.cancel(_context(svc), job_id)
        return item.to_dict() if callable(getattr(item, "to_dict", None)) else vars(item)
    except Exception as exc:
        raise _error(exc) from exc

@router.post("/training/jobs/{job_id}/retry")
def retry_job(request: Request, job_id: str, authorization: str | None = Header(default=None)):
    _admin(authorization)
    svc = _services(request)
    try:
        item = svc.training_jobs.retry(_context(svc), job_id)
        return item.to_dict() if callable(getattr(item, "to_dict", None)) else vars(item)
    except Exception as exc:
        raise _error(exc) from exc

@router.post("/training/jobs/{job_id}/reconcile")
def reconcile_job(request: Request, job_id: str, authorization: str | None = Header(default=None)):
    _admin(authorization)
    svc = _services(request)
    try:
        item = svc.training_jobs.reconcile_job(_context(svc), job_id)
        return item.to_dict() if callable(getattr(item, "to_dict", None)) else vars(item)
    except Exception as exc:
        raise _error(exc) from exc

@router.get("/models/versions")
def list_models(request: Request, model_id: str | None = None, limit: int = Query(50, ge=1, le=200),
                offset: int = Query(0, ge=0), authorization: str | None = Header(default=None)):
    _admin(authorization)
    try:
        return {"items": list(_services(request).registry.list_versions(model_id, limit=limit, offset=offset))}
    except Exception as exc:
        raise _error(exc) from exc

@router.post("/models/versions", status_code=201)
def register_model(request: Request, body: ModelRegistrationBody,
                   authorization: str | None = Header(default=None)):
    _admin(authorization)
    try:
        return _services(request).registry.register(body.model_id, body.version_id, body.candidate_reference,
            job_id=body.job_id, attempt_id=body.attempt_id)
    except Exception as exc:
        raise _error(exc) from exc

@router.get("/models/versions/{model_id}/{version_id}")
def model_detail(request: Request, model_id: str, version_id: str, authorization: str | None = Header(default=None)):
    _admin(authorization)
    try:
        registry = _services(request).registry
        return {**registry.get(model_id, version_id), "integrity": registry.verify_current(model_id, version_id),
                "evaluations": list(registry.evaluations(model_id, version_id))}
    except Exception as exc:
        raise _error(exc) from exc

@router.get("/models/active")
def active_model(request: Request, authorization: str | None = Header(default=None)):
    _admin(authorization)
    activation = _services(request).activation
    if activation is None:
        raise HTTPException(503, "Isolated model activation is not configured.")
    return activation.status()

@router.post("/models/activate")
def activate_model(request: Request, body: ModelVersionBody, authorization: str | None = Header(default=None)):
    _admin(authorization)
    activation = _services(request).activation
    if activation is None:
        raise HTTPException(503, "Isolated model activation is not configured.")
    from mvtec_system.model_activation import ActivationGrant
    try:
        return activation.activate(body.model_id, body.version_id,
            ActivationGrant("configured-local-administrator", "activate", body.model_id, body.version_id),
            expected_active=(body.expected_active_model_id, body.expected_active_version_id))
    except Exception as exc:
        raise _error(exc) from exc

@router.post("/models/rollback")
def rollback_model(request: Request, body: ModelVersionBody, authorization: str | None = Header(default=None)):
    _admin(authorization)
    activation = _services(request).activation
    if activation is None:
        raise HTTPException(503, "Isolated model activation is not configured.")
    from mvtec_system.model_activation import ActivationGrant
    try:
        return activation.rollback(ActivationGrant("configured-local-administrator", "rollback", body.model_id, body.version_id),
            expected_active=(body.expected_active_model_id, body.expected_active_version_id))
    except Exception as exc:
        raise _error(exc) from exc
