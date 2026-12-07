"""Managed import integrity verification and full DatasetSpec validation.

This is a local, synchronous Windows service. It does not load models, train,
run inference, or connect to an application database.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import errno
import json
import os
from pathlib import Path
import re
import time
import unicodedata
import uuid
from typing import Any, Iterator, Literal

from ..portable_fs import atomic_write_noreplace

from .dataset_import import (
    IMPORT_SCHEMA,
    DatasetImportError,
    DatasetImportLimits,
    _fingerprint_records,
    _inventory_files,
    _is_reparse_or_link,
    _path_chain_has_redirect,
    _safe_relpath,
)
from .dataset_spec import (
    DATASET_SPEC_SCHEMA,
    DATASET_VALIDATION_POLICY,
    DatasetProfile,
    DatasetSpec,
    DatasetValidationLimits,
    DatasetValidationResult as DatasetSpecValidationResult,
    validate_dataset,
)
from ..training import TrainingConfig, create_training_spec


VALIDATION_SCHEMA = "inspectra-managed-dataset-validation-v1"
VALIDATOR_VERSION = "1.0.0"
_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_MAX_RECEIPT_BYTES = 64 * 1024 * 1024


class ManagedValidationError(Exception):
    """Safe managed-validation failure with stable machine-readable code."""

    def __init__(self, code: str, message: str, *, state: str = "FAILED") -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.state = state

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message, "state": self.state}


@dataclass(frozen=True)
class ManagedDatasetValidationRequest:
    managed_root: Path
    import_id: str
    profile: DatasetProfile | None = None
    selected_relative_root: str | None = None
    limits: DatasetValidationLimits = DatasetValidationLimits()


@dataclass(frozen=True)
class DatasetValidationConfig:
    limits: DatasetValidationLimits = DatasetValidationLimits()
    supported_profiles: tuple[str, ...] = ("train_only_anomaly", "labeled_evaluation")
    validation_level: Literal["full"] = "full"

    def __post_init__(self) -> None:
        if self.validation_level != "full":
            raise ValueError("Managed dataset validation requires the full validation level.")
        if (not self.supported_profiles
                or len(set(self.supported_profiles)) != len(self.supported_profiles)
                or any(item not in {"train_only_anomaly", "labeled_evaluation"} for item in self.supported_profiles)):
            raise ValueError("Managed validation profiles must be a unique subset of the supported DatasetSpec profiles.")

    def policy_identity(self, profile: str) -> str:
        payload = {
            "policy_schema": DATASET_VALIDATION_POLICY,
            "validator_version": VALIDATOR_VERSION,
            "dataset_spec_schema": DATASET_SPEC_SCHEMA,
            "import_schema": IMPORT_SCHEMA,
            "profile": profile,
            "validation_level": self.validation_level,
            "limits": asdict(self.limits),
            "eligibility": {
                "validation_fraction": 0.30,
                "seed": 42,
                "split_policy": "DatasetSpec deterministic category-local train/good split",
                "classifier_mode_policy": "TrainingSpec classifier_mode_for_category_count",
            },
        }
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class DatasetValidationReceipt:
    validation_id: str
    import_id: str
    status: Literal["VALIDATED", "INVALID"]
    completed: bool
    schema_version: str
    validator_version: str
    validated_at_utc: str
    duration_seconds: float
    selected_relative_root: str
    profile: DatasetProfile
    import_manifest_sha256: str
    import_content_fingerprint: str
    import_fingerprint_scope: str
    dataset_spec_fingerprint: str | None
    dataset_spec_fingerprint_scope: str
    policy_identity: str
    category_count: int
    category_to_index: dict[str, int]
    category_counts: dict[str, dict[str, int]]
    normal_training_eligible: bool
    training_eligible: bool
    training_eligibility_status: str
    evaluation_eligible: bool
    evaluation_eligibility_status: str
    evaluation_eligibility_reasons: tuple[str, ...]
    classifier_mode: str | None
    metric_capabilities: tuple[str, ...]
    errors: tuple[dict[str, Any], ...]
    warnings: tuple[dict[str, Any], ...]
    ignored_entries: tuple[dict[str, str], ...]
    limits: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "validation_id": self.validation_id,
            "import_id": self.import_id,
            "status": self.status,
            "completion_state": "completed" if self.completed else "incomplete",
            "completed": self.completed,
            "validator_version": self.validator_version,
            "validated_at_utc": self.validated_at_utc,
            "duration_seconds": self.duration_seconds,
            "selected_relative_root": self.selected_relative_root,
            "profile": self.profile,
            "import_manifest_sha256": self.import_manifest_sha256,
            "import_content_fingerprint": self.import_content_fingerprint,
            "import_fingerprint_scope": self.import_fingerprint_scope,
            "dataset_spec_fingerprint": self.dataset_spec_fingerprint,
            "dataset_spec_fingerprint_scope": self.dataset_spec_fingerprint_scope,
            "policy_identity": self.policy_identity,
            "category_count": self.category_count,
            "category_to_index": self.category_to_index,
            "category_counts": self.category_counts,
            "normal_training_eligible": self.normal_training_eligible,
            "training_eligible": self.training_eligible,
            "training_eligibility_status": self.training_eligibility_status,
            "evaluation_eligible": self.evaluation_eligible,
            "evaluation_eligibility_status": self.evaluation_eligibility_status,
            "evaluation_eligibility_reasons": list(self.evaluation_eligibility_reasons),
            "classifier_mode": self.classifier_mode,
            "metric_capabilities": list(self.metric_capabilities),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "ignored_entries": list(self.ignored_entries),
            "limits": self.limits,
        }


@dataclass(frozen=True)
class DatasetValidationResult:
    state: Literal["VALIDATED", "INVALID", "STALE", "FAILED"]
    import_id: str
    validation_id: str | None
    receipt_path: Path | None
    receipt: DatasetValidationReceipt | None
    error: dict[str, str] | None


@dataclass(frozen=True)
class ValidationCurrentness:
    current: bool
    training_eligible: bool
    evaluation_eligible: bool
    classifier_mode: str | None
    profile: str | None
    category_to_index: dict[str, int]
    dataset_spec: DatasetSpec | None
    reason: dict[str, str] | None


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ManagedValidationError("DUPLICATE_JSON_KEY", "Receipt contains duplicate JSON keys.")
        result[key] = value
    return result


def _read_json(path: Path) -> tuple[dict[str, Any], bytes]:
    try:
        if not path.exists():
            raise ManagedValidationError("RECEIPT_NOT_FOUND", "Required validation/import receipt was not found.")
        if _is_reparse_or_link(path) or not path.is_file():
            raise ManagedValidationError("RECEIPT_UNSAFE", "Receipt must be a regular file.")
        if path.stat(follow_symlinks=False).st_size > _MAX_RECEIPT_BYTES:
            raise ManagedValidationError("RECEIPT_TOO_LARGE", "Receipt exceeds the supported size.")
        data = path.read_bytes()
        parsed = json.loads(data.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys)
    except ManagedValidationError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ManagedValidationError("MALFORMED_RECEIPT", "Receipt is missing, malformed, or unreadable.") from exc
    if not isinstance(parsed, dict):
        raise ManagedValidationError("MALFORMED_RECEIPT", "Receipt root must be a JSON object.")
    return parsed, data


def _canonical_managed_root(path: Path) -> Path:
    expanded = Path(path).expanduser()
    if _path_chain_has_redirect(expanded) or _is_reparse_or_link(expanded):
        raise ManagedValidationError("UNSAFE_MANAGED_ROOT", "Managed storage cannot contain links or reparse points.")
    try:
        return expanded.resolve(strict=True)
    except OSError as exc:
        raise ManagedValidationError("MANAGED_ROOT_UNAVAILABLE", "Managed storage root is unavailable.") from exc


def _resolve_import(managed_root: Path, import_id: str) -> tuple[Path, Path, Path]:
    if not isinstance(import_id, str) or not _ID_RE.fullmatch(import_id):
        raise ManagedValidationError("INVALID_IMPORT_ID", "Import ID must be a generated 32-character hexadecimal identifier.")
    root = _canonical_managed_root(managed_root)
    imports = root / "imports"
    import_root = imports / import_id
    if _path_chain_has_redirect(imports) or _is_reparse_or_link(imports):
        raise ManagedValidationError("UNSAFE_IMPORT_STORAGE", "Managed import storage is redirected.")
    if _path_chain_has_redirect(import_root) or _is_reparse_or_link(import_root):
        raise ManagedValidationError("UNSAFE_IMPORT", "Managed import contains a link or reparse point.")
    try:
        resolved_import = import_root.resolve(strict=True)
        resolved_import.relative_to(imports.resolve(strict=True))
    except (OSError, ValueError) as exc:
        raise ManagedValidationError("IMPORT_NOT_FOUND", "Completed managed import was not found.") from exc
    if not resolved_import.is_dir() or (resolved_import / ".inspectra-import-owner").exists():
        raise ManagedValidationError("IMPORT_INCOMPLETE", "Import is incomplete or still owned by an active staging operation.")
    content = resolved_import / "content"
    manifest = resolved_import / "import_manifest.json"
    if _is_reparse_or_link(content) or not content.is_dir():
        raise ManagedValidationError("IMPORT_INCOMPLETE", "Completed import content directory is missing or unsafe.")
    return resolved_import, content, manifest


def _validate_manifest(payload: dict[str, Any], import_id: str) -> tuple[DatasetImportLimits, list[dict[str, Any]], str, str | None]:
    if payload.get("schema_version") != IMPORT_SCHEMA:
        raise ManagedValidationError("UNSUPPORTED_IMPORT_SCHEMA", "Import receipt schema is unsupported.")
    if payload.get("import_id") != import_id:
        raise ManagedValidationError("IMPORT_ID_MISMATCH", "Import receipt identity does not match the requested import.")
    if payload.get("import_status") != "completed":
        raise ManagedValidationError("IMPORT_INCOMPLETE", "Import receipt does not record a completed import.")
    if payload.get("dataset_spec_schema") != DATASET_SPEC_SCHEMA:
        raise ManagedValidationError("UNSUPPORTED_DATASET_SPEC_SCHEMA", "Import receipt references an unsupported DatasetSpec schema.")
    try:
        raw_limits = payload["limits"]
        if not isinstance(raw_limits, dict):
            raise ValueError
        limits = DatasetImportLimits(**raw_limits)
        raw_files = payload["files"]
        if not isinstance(raw_files, list):
            raise ValueError
        records: list[dict[str, Any]] = []
        seen: set[str] = set()
        collision_keys: set[str] = set()
        for row in raw_files:
            if not isinstance(row, dict) or set(row) != {"relative_path", "size_bytes", "sha256"}:
                raise ValueError
            relative = row["relative_path"]
            size = row["size_bytes"]
            digest = row["sha256"]
            if not isinstance(relative, str) or not isinstance(size, int) or isinstance(size, bool) or size < 0:
                raise ValueError
            if not isinstance(digest, str) or not _SHA_RE.fullmatch(digest):
                raise ValueError
            _safe_relpath(relative, limits=limits)
            if relative in seen:
                raise ManagedValidationError("DUPLICATE_INVENTORY_PATH", "Import receipt contains duplicate inventory paths.")
            seen.add(relative)
            collision_key = unicodedata.normalize("NFC", relative).casefold()
            if collision_key in collision_keys:
                raise ManagedValidationError("COLLIDING_INVENTORY_PATH", "Import receipt contains case-colliding inventory paths.")
            collision_keys.add(collision_key)
            records.append({"relative_path": relative, "size_bytes": size, "sha256": digest})
        if records != sorted(records, key=lambda row: row["relative_path"]):
            raise ValueError
        total = sum(row["size_bytes"] for row in records)
        declared_count = payload.get("file_count")
        declared_total = payload.get("total_bytes")
        if (type(declared_count) is not int or type(declared_total) is not int
                or declared_count != len(records) or declared_total != total):
            raise ValueError
        fingerprint = payload.get("import_content_fingerprint")
        if not isinstance(fingerprint, str) or not _SHA_RE.fullmatch(fingerprint) or _fingerprint_records(records) != fingerprint:
            raise ValueError
        selected = payload.get("selected_relative_root")
        if selected is not None and (not isinstance(selected, str) or selected != "."):
            _safe_relpath(selected, limits=limits)
        profile = payload.get("profile")
        if profile not in {"train_only_anomaly", "labeled_evaluation"}:
            raise ValueError
        source_type = payload.get("source_type")
        if source_type not in {"folder", "zip"}:
            raise ValueError
        source_archive_sha = payload.get("source_archive_sha256")
        source_archive_size = payload.get("source_archive_size_bytes")
        if source_type == "zip":
            if (not isinstance(source_archive_sha, str) or not _SHA_RE.fullmatch(source_archive_sha)
                    or type(source_archive_size) is not int or source_archive_size < 0):
                raise ValueError
        elif source_archive_sha is not None or source_archive_size is not None:
            raise ValueError
    except ManagedValidationError:
        raise
    except (KeyError, TypeError, ValueError, DatasetImportError) as exc:
        raise ManagedValidationError("INVALID_IMPORT_RECEIPT", "Import receipt fields or inventory are invalid.") from exc
    return limits, records, fingerprint, selected


def _verify_import(managed_root: Path, import_id: str) -> dict[str, Any]:
    import_root, content_root, manifest_path = _resolve_import(managed_root, import_id)
    payload, raw_manifest = _read_json(manifest_path)
    limits, expected, fingerprint, selected = _validate_manifest(payload, import_id)
    try:
        actual, current_fingerprint, _ = _inventory_files(content_root, limits)
    except DatasetImportError as exc:
        state = "STALE" if exc.code in {"STAGED_CONTENT_CHANGED", "STAGED_CONTENT_MISMATCH"} else "FAILED"
        raise ManagedValidationError("IMPORT_CONTENT_UNSAFE", "Imported content could not be safely inventoried.", state=state) from exc
    if actual != expected or current_fingerprint != fingerprint:
        raise ManagedValidationError("IMPORT_CONTENT_STALE", "Managed content no longer matches its completed import receipt.", state="STALE")
    if selected is not None:
        selected_path = content_root if selected == "." else content_root.joinpath(*selected.split("/"))
        try:
            selected_resolved = selected_path.resolve(strict=True)
            selected_resolved.relative_to(content_root.resolve(strict=True))
        except (OSError, ValueError) as exc:
            raise ManagedValidationError("SELECTED_ROOT_INVALID", "Stored selected dataset root is unsafe or missing.", state="STALE") from exc
        if not selected_resolved.is_dir() or _path_chain_has_redirect(selected_path) or _is_reparse_or_link(selected_path):
            raise ManagedValidationError("SELECTED_ROOT_INVALID", "Stored selected dataset root is unsafe or missing.", state="STALE")
    return {
        "import_root": import_root,
        "content_root": content_root,
        "manifest": payload,
        "manifest_sha256": hashlib.sha256(raw_manifest).hexdigest(),
        "records": expected,
        "fingerprint": fingerprint,
        "selected_relative_root": selected,
        "limits": limits,
    }


def _atomic_write_exclusive(path: Path, data: bytes) -> None:
    if _path_chain_has_redirect(path.parent):
        raise ManagedValidationError("UNSAFE_RECEIPT_STORAGE", "Validation receipt storage is redirected.")
    path.parent.mkdir(parents=True, exist_ok=True)
    if _is_reparse_or_link(path.parent) or _path_chain_has_redirect(path.parent):
        raise ManagedValidationError("UNSAFE_RECEIPT_STORAGE", "Validation receipt storage is redirected.")
    if path.exists() or _is_reparse_or_link(path):
        raise ManagedValidationError("RECEIPT_COLLISION", "A validation record with this identity already exists.")
    try:
        atomic_write_noreplace(path, data)
        if path.read_bytes() != data:
            raise ManagedValidationError("RECEIPT_READBACK_FAILED", "Published validation record failed readback verification.")
    except ManagedValidationError:
        raise
    except FileExistsError as exc:
        raise ManagedValidationError("RECEIPT_COLLISION", "A validation record with this identity already exists.") from exc
    except OSError as exc:
        code = "CROSS_FILESYSTEM_PUBLICATION" if exc.errno == errno.EXDEV else "RECEIPT_PUBLICATION_FAILED"
        raise ManagedValidationError(code, "Validation record could not be atomically published.") from exc


def _validation_dir(import_root: Path, name: str, *, create: bool = False) -> Path:
    if name not in {"validation_attempts", "validation_receipts"}:
        raise ManagedValidationError("INVALID_VALIDATION_STORAGE", "Validation storage location is invalid.")
    path = import_root / name
    if _path_chain_has_redirect(path) or _is_reparse_or_link(path):
        raise ManagedValidationError("UNSAFE_RECEIPT_STORAGE", "Validation storage contains a link or reparse point.")
    try:
        path.resolve(strict=False).relative_to(import_root.resolve(strict=True))
        if create:
            path.mkdir(parents=True, exist_ok=True)
        if path.exists() and not path.is_dir():
            raise ManagedValidationError("UNSAFE_RECEIPT_STORAGE", "Validation storage is not a directory.")
        if _path_chain_has_redirect(path) or _is_reparse_or_link(path):
            raise ManagedValidationError("UNSAFE_RECEIPT_STORAGE", "Validation storage contains a link or reparse point.")
        return path
    except (OSError, ValueError) as exc:
        raise ManagedValidationError("UNSAFE_RECEIPT_STORAGE", "Validation storage escaped the managed import.") from exc


@contextmanager
def _validation_lock(import_root: Path) -> Iterator[None]:
    lock_path = import_root / ".validation.lock"
    if _is_reparse_or_link(lock_path):
        raise ManagedValidationError("UNSAFE_VALIDATION_LOCK", "Validation lock path is unsafe.")
    try:
        if os.name == "nt":
            import msvcrt
            handle = lock_path.open("a+b")
            if lock_path.stat().st_size == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                handle.close()
                raise ManagedValidationError("VALIDATION_IN_PROGRESS", "Another validation attempt holds this import lock.") from exc
        elif os.name == "posix":
            import fcntl
            flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(lock_path, flags, 0o600)
            handle = os.fdopen(fd, "r+b", buffering=0)
            if not os.path.isfile(lock_path) or _is_reparse_or_link(lock_path):
                handle.close()
                raise ManagedValidationError("UNSAFE_VALIDATION_LOCK", "Validation lock path is unsafe.")
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                handle.close()
                if exc.errno in {errno.EACCES, errno.EAGAIN}:
                    raise ManagedValidationError("VALIDATION_IN_PROGRESS", "Another validation attempt holds this import lock.") from exc
                raise
        else:
            raise ManagedValidationError("VALIDATION_LOCK_UNAVAILABLE", "Cross-process validation locking is unsupported on this platform.")
    except ManagedValidationError:
        raise
    except OSError as exc:
        raise ManagedValidationError("VALIDATION_LOCK_FAILED", "Could not establish a safe per-import validation lock.") from exc
    try:
        yield
    finally:
        try:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()


def _write_attempt(
    import_root: Path,
    validation_id: str,
    state: str,
    *,
    replace_existing: bool = False,
    **extra: Any,
) -> tuple[Path, str]:
    attempts = _validation_dir(import_root, "validation_attempts", create=True)
    path = attempts / f"{validation_id}.json"
    payload = {
        "schema_version": "inspectra-validation-attempt-v1",
        "validation_id": validation_id,
        "state": state,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        **extra,
    }
    data = (json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    if path.exists() and not replace_existing:
        raise ManagedValidationError("VALIDATION_ATTEMPT_COLLISION", "A validation attempt with this identity already exists.")
    if path.exists():
        # Attempt state is service-owned; replace through an adjacent temp file.
        temp = attempts / f".stage-{uuid.uuid4().hex}.tmp"
        try:
            with temp.open("xb") as handle:
                handle.write(data); handle.flush(); os.fsync(handle.fileno())
            os.replace(temp, path)
            if path.read_bytes() != data:
                raise ManagedValidationError("ATTEMPT_READBACK_FAILED", "Validation attempt state failed readback verification.")
        finally:
            try:
                if temp.exists() and not _is_reparse_or_link(temp):
                    temp.unlink()
            except OSError:
                pass
    else:
        _atomic_write_exclusive(path, data)
    return path, hashlib.sha256(data).hexdigest()


def _recover_interrupted_attempts(import_root: Path) -> None:
    attempts = _validation_dir(import_root, "validation_attempts")
    if not attempts.exists():
        return
    for path in sorted(attempts.glob("*.json")):
        try:
            payload, _ = _read_json(path)
        except ManagedValidationError:
            continue
        attempt_id = payload.get("validation_id")
        if (payload.get("state") == "VALIDATING" and isinstance(attempt_id, str)
                and _ID_RE.fullmatch(attempt_id) and path.stem == attempt_id):
            _write_attempt(import_root, attempt_id, "FAILED", replace_existing=True, reason={"code":"INTERRUPTED_VALIDATION","message":"Previous validation did not reach a completed receipt."})


def _dataset_root(content_root: Path, requested: str | None, stored: str | None, import_limits: DatasetImportLimits) -> tuple[Path, str]:
    relative = requested if requested is not None else stored
    if relative is None:
        raise ManagedValidationError("DATASET_ROOT_SELECTION_REQUIRED", "Import has no unique selected dataset root; provide a safe relative root.")
    if relative == ".":
        return content_root, "."
    try:
        parts = _safe_relpath(relative, limits=import_limits)
        candidate = content_root.joinpath(*parts)
        resolved = candidate.resolve(strict=True)
        resolved.relative_to(content_root.resolve(strict=True))
    except (OSError, ValueError, DatasetImportError) as exc:
        raise ManagedValidationError("SELECTED_ROOT_INVALID", "Selected dataset root must be an existing contained relative directory.") from exc
    if not resolved.is_dir() or _path_chain_has_redirect(candidate) or _is_reparse_or_link(candidate):
        raise ManagedValidationError("SELECTED_ROOT_INVALID", "Selected dataset root is not a safe regular directory.")
    return resolved, "/".join(parts)


def _classifier_mode(spec: DatasetSpec | None) -> str | None:
    if spec is None or not spec.training_eligible:
        return None
    try:
        # This validates the existing TrainingSpec contract only. It does not
        # call prepare_training or initialize any model.
        training = create_training_spec(spec, TrainingConfig(prepare_exact_knn=False))
    except (TypeError, ValueError, FileExistsError):
        return None
    return training.classifier_mode


def _receipt_from_result(
    validation_id: str,
    import_id: str,
    import_info: dict[str, Any],
    root_relative: str,
    profile: DatasetProfile,
    result: DatasetSpecValidationResult,
    config: DatasetValidationConfig,
    duration: float,
) -> DatasetValidationReceipt:
    spec = result.spec
    has_test = any(
        counts.get("test_good", 0) + counts.get("test_defect", 0) > 0
        for counts in result.category_counts.values()
    )
    has_good = sum(counts.get("test_good", 0) for counts in result.category_counts.values()) > 0
    has_defect = sum(counts.get("test_defect", 0) for counts in result.category_counts.values()) > 0
    evaluation_reasons = tuple(sorted({issue.code for issue in (*result.errors, *result.warnings)
                                      if issue.code in {
                                          "MISSING_TEST_DIRECTORY", "MISSING_GROUND_TRUTH_DIRECTORY",
                                          "MISSING_DEFECT_MASK", "ORPHAN_MASK", "EMPTY_TEST_INVENTORY",
                                          "GOOD_TEST_MISSING", "DEFECT_TEST_MISSING", "MASK_IMAGE_GEOMETRY_MISMATCH",
                                          "CORRUPT_IMAGE", "INVALID_MASK", "OPTIONAL_EVALUATION_INCOMPLETE",
                                      }}))
    if profile == "train_only_anomaly" and not has_test:
        evaluation_status = "not_requested"
    elif result.evaluation_eligible:
        evaluation_status = "eligible"
    elif any(issue.severity == "error" for issue in result.errors):
        evaluation_status = "invalid"
    elif not has_good or not has_defect:
        evaluation_status = "metrics_undefined"
    else:
        evaluation_status = "incomplete"
    if result.training_eligible:
        training_status = "eligible"
    elif any(issue.severity == "error" for issue in result.errors):
        training_status = "invalid_dataset"
    else:
        training_status = "insufficient_samples_or_policy"
    return DatasetValidationReceipt(
        validation_id=validation_id,
        import_id=import_id,
        status="VALIDATED" if result.valid else "INVALID",
        completed=True,
        schema_version=VALIDATION_SCHEMA,
        validator_version=VALIDATOR_VERSION,
        validated_at_utc=datetime.now(timezone.utc).isoformat(),
        duration_seconds=round(duration, 6),
        selected_relative_root=root_relative,
        profile=profile,
        import_manifest_sha256=import_info["manifest_sha256"],
        import_content_fingerprint=import_info["fingerprint"],
        import_fingerprint_scope=import_info["manifest"]["fingerprint_scope"],
        dataset_spec_fingerprint=result.content_fingerprint,
        dataset_spec_fingerprint_scope=result.fingerprint_scope,
        policy_identity=config.policy_identity(profile),
        category_count=result.category_count,
        category_to_index=result.category_to_index,
        category_counts=result.category_counts,
        normal_training_eligible=result.normal_training_eligible,
        training_eligible=result.training_eligible,
        training_eligibility_status=training_status,
        evaluation_eligible=result.evaluation_eligible,
        evaluation_eligibility_status=evaluation_status,
        evaluation_eligibility_reasons=evaluation_reasons,
        classifier_mode=_classifier_mode(spec),
        metric_capabilities=result.evaluation_capabilities,
        errors=tuple(issue.to_dict() for issue in result.errors),
        warnings=tuple(issue.to_dict() for issue in result.warnings),
        ignored_entries=tuple({"relative_path": path, "reason": reason} for path, reason in result.ignored_entries),
        limits=asdict(config.limits),
    )


def validate_managed_dataset(
    request: ManagedDatasetValidationRequest,
    *,
    config: DatasetValidationConfig | None = None,
) -> DatasetValidationResult:
    """Verify one completed import, run full DatasetSpec validation, and publish a receipt."""
    config = config or DatasetValidationConfig(limits=request.limits)
    if config.limits != request.limits:
        return DatasetValidationResult(
            "FAILED", request.import_id, None, None, None,
            {"code":"CONFIG_LIMIT_MISMATCH","message":"Request and service resource-limit policies must match.","state":"FAILED"},
        )
    validation_id = uuid.uuid4().hex
    started = time.perf_counter()
    attempt_path: Path | None = None
    import_root: Path | None = None
    try:
        # Resolve once before lock acquisition; integrity is independently checked under lock.
        import_root, _, _ = _resolve_import(request.managed_root, request.import_id)
        with _validation_lock(import_root):
            _validation_dir(import_root, "validation_receipts")
            _recover_interrupted_attempts(import_root)
            attempt_path, _ = _write_attempt(import_root, validation_id, "VALIDATING", started_at_utc=datetime.now(timezone.utc).isoformat())
            info = _verify_import(request.managed_root, request.import_id)
            manifest_profile = info["manifest"]["profile"]
            profile = request.profile or manifest_profile
            if profile not in config.supported_profiles:
                raise ManagedValidationError("UNSUPPORTED_PROFILE", "Requested dataset profile is not supported.")
            root, relative = _dataset_root(info["content_root"], request.selected_relative_root, info["selected_relative_root"], info["limits"])
            result = validate_dataset(
                root,
                profile=profile,
                validation_level="full",
                dataset_identifier=f"import-{request.import_id}",
                display_name=info["manifest"].get("display_name"),
                resource_limits=config.limits,
            )
            # Verify content once more after decode; reject changes during validation.
            after = _verify_import(request.managed_root, request.import_id)
            if (after["manifest_sha256"] != info["manifest_sha256"]
                    or after["fingerprint"] != info["fingerprint"]
                    or result.content_fingerprint is None):
                raise ManagedValidationError("IMPORT_CONTENT_STALE", "Managed import changed during full validation.", state="STALE")
            receipt = _receipt_from_result(validation_id, request.import_id, info, relative, profile, result, config, time.perf_counter() - started)
            receipt_dir = _validation_dir(import_root, "validation_receipts", create=True)
            receipt_path = receipt_dir / f"{validation_id}.json"
            encoded = (json.dumps(receipt.to_dict(), sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
            _atomic_write_exclusive(receipt_path, encoded)
            readback, readback_bytes = _read_json(receipt_path)
            if readback_bytes != encoded or readback.get("validation_id") != validation_id or readback.get("completed") is not True:
                raise ManagedValidationError("RECEIPT_READBACK_FAILED", "Completed receipt failed identity/readback validation.")
            receipt_hash = hashlib.sha256(encoded).hexdigest()
            _write_attempt(import_root, validation_id, receipt.status, replace_existing=True, receipt_path=f"validation_receipts/{validation_id}.json", receipt_sha256=receipt_hash, completed_at_utc=receipt.validated_at_utc)
            state = receipt.status
            return DatasetValidationResult(state, request.import_id, validation_id, receipt_path, receipt, None)
    except ManagedValidationError as exc:
        if attempt_path is not None and import_root is not None:
            try:
                _write_attempt(import_root, validation_id, exc.state, replace_existing=True, reason=exc.to_dict(), completed_at_utc=datetime.now(timezone.utc).isoformat())
            except ManagedValidationError:
                pass
        return DatasetValidationResult(exc.state, request.import_id, validation_id, None, None, exc.to_dict())
    except Exception as exc:
        error = {"code":"VALIDATION_EXECUTION_FAILED","message":f"Validation execution failed ({type(exc).__name__}).","state":"FAILED"}
        if attempt_path is not None and import_root is not None:
            try:
                _write_attempt(import_root, validation_id, "FAILED", replace_existing=True, reason=error, completed_at_utc=datetime.now(timezone.utc).isoformat())
            except Exception:
                pass
        return DatasetValidationResult("FAILED", request.import_id, validation_id, None, None, error)


def _load_attempt(import_root: Path, validation_id: str) -> dict[str, Any]:
    if not _ID_RE.fullmatch(validation_id):
        raise ManagedValidationError("INVALID_VALIDATION_ID", "Validation ID is invalid.", state="STALE")
    attempts = _validation_dir(import_root, "validation_attempts")
    payload, _ = _read_json(attempts / f"{validation_id}.json")
    if payload.get("validation_id") != validation_id:
        raise ManagedValidationError("ATTEMPT_ID_MISMATCH", "Validation attempt identity does not match.", state="STALE")
    return payload


def verify_validation_current(
    managed_root: Path,
    import_id: str,
    validation_id: str,
    *,
    config: DatasetValidationConfig | None = None,
) -> ValidationCurrentness:
    """Reverify receipt identity, import bytes, policy, and current DatasetSpec fingerprint."""
    config = config or DatasetValidationConfig()
    try:
        import_root, _, _ = _resolve_import(managed_root, import_id)
        receipt_dir = _validation_dir(import_root, "validation_receipts")
        receipt_path = receipt_dir / f"{validation_id}.json"
        receipt_payload, receipt_bytes = _read_json(receipt_path)
        if receipt_payload.get("schema_version") != VALIDATION_SCHEMA or receipt_payload.get("completed") is not True:
            raise ManagedValidationError("UNSUPPORTED_VALIDATION_RECEIPT", "Validation receipt is incomplete or unsupported.", state="STALE")
        if receipt_payload.get("import_id") != import_id or receipt_payload.get("validation_id") != validation_id:
            raise ManagedValidationError("VALIDATION_IDENTITY_MISMATCH", "Validation receipt identity does not match.", state="STALE")
        attempt = _load_attempt(import_root, validation_id)
        if attempt.get("state") != receipt_payload.get("status") or attempt.get("receipt_sha256") != hashlib.sha256(receipt_bytes).hexdigest():
            raise ManagedValidationError("VALIDATION_RECEIPT_MODIFIED", "Validation receipt does not match its completed attempt record.", state="STALE")
        if receipt_payload.get("status") != "VALIDATED":
            raise ManagedValidationError("VALIDATION_NOT_SUCCESSFUL", "Validation receipt does not authorize a valid DatasetSpec.", state="INVALID")
        info = _verify_import(managed_root, import_id)
        profile = receipt_payload.get("profile")
        if profile not in config.supported_profiles or receipt_payload.get("policy_identity") != config.policy_identity(profile):
            raise ManagedValidationError("VALIDATION_POLICY_STALE", "Validation policy or profile no longer matches the receipt.", state="STALE")
        if (receipt_payload.get("import_manifest_sha256") != info["manifest_sha256"]
                or receipt_payload.get("import_content_fingerprint") != info["fingerprint"]):
            raise ManagedValidationError("IMPORT_CONTENT_STALE", "Import receipt or content differs from validated identity.", state="STALE")
        relative = receipt_payload.get("selected_relative_root")
        root, canonical_relative = _dataset_root(info["content_root"], relative, None, info["limits"])
        if canonical_relative != relative:
            raise ManagedValidationError("SELECTED_ROOT_STALE", "Validated dataset root changed.", state="STALE")
        current = validate_dataset(
            root,
            profile=profile,
            validation_level="structural",
            dataset_identifier=f"import-{import_id}",
            display_name=info["manifest"].get("display_name"),
            resource_limits=config.limits,
        )
        if current.content_fingerprint != receipt_payload.get("dataset_spec_fingerprint") or not current.valid:
            raise ManagedValidationError("DATASET_SPEC_STALE", "Current DatasetSpec fingerprint or structure differs from validation.", state="STALE")
        # Later failed or abandoned attempts prevent silent reuse of an older success.
        completed_at = receipt_payload.get("validated_at_utc", "")
        attempts_dir = _validation_dir(import_root, "validation_attempts")
        for path in attempts_dir.glob("*.json"):
            other, _ = _read_json(path)
            if other.get("validation_id") == validation_id:
                continue
            if other.get("updated_at_utc", "") > completed_at and other.get("state") != "VALIDATED":
                raise ManagedValidationError("NEWER_REVALIDATION_NOT_SUCCESSFUL", "A later validation attempt did not complete successfully.", state="STALE")
        return ValidationCurrentness(
            True,
            current.training_eligible,
            # Structural revalidation intentionally does not decode image/mask geometry.
            # Once the import bytes and DatasetSpec fingerprint match, preserve the
            # capability established by the integrity-checked full-validation receipt.
            bool(
                profile == "labeled_evaluation"
                and receipt_payload.get("evaluation_eligible") is True
                and "pixel_localization_metrics" in receipt_payload.get("metric_capabilities", [])
            ),
            _classifier_mode(current.spec),
            profile,
            current.category_to_index,
            current.spec,
            None,
        )
    except ManagedValidationError as exc:
        return ValidationCurrentness(False, False, False, None, None, {}, None, exc.to_dict())


def require_current_training_dataset(
    managed_root: Path,
    import_id: str,
    validation_id: str,
    *,
    config: DatasetValidationConfig | None = None,
) -> ValidationCurrentness:
    """Task 3.3 gate: returns current identity only when validation is current and eligible."""
    current = verify_validation_current(managed_root, import_id, validation_id, config=config)
    if not current.current:
        return current
    if not current.training_eligible or current.dataset_spec is None:
        return ValidationCurrentness(False, False, current.evaluation_eligible, None, current.profile, current.category_to_index, None,
                                     {"code":"TRAINING_NOT_ELIGIBLE","message":"Current validated dataset does not satisfy the existing training split policy.","state":"INVALID"})
    return current
