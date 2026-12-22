"""Synchronous managed-dataset training orchestration for Inspectra.

This module composes the accepted DatasetSpec, training and generic artifact
builders. It is intentionally a local execution engine: it does not start a
worker, access MongoDB, authorize deployment, or activate a model.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from enum import StrEnum
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import traceback
import time
from typing import Any, Callable
import uuid

import torch

from .artifact_bundles import (
    ArtifactBundleError,
    build_exact_knn_bundle,
    build_generic_patchcore_bundle,
    verify_bundle_pair,
    verify_generic_bundle,
)
from .core.dinov2 import DINOv2Config, DINOv2Features, SharedDINOv2
from .data.dataset_spec import DatasetSpec
from .data.managed_validation import (
    DatasetValidationConfig,
    ManagedDatasetValidationRequest,
    ManagedValidationError,
    require_current_training_dataset,
)
from .training import TrainingConfig, TrainingResult, create_training_spec, prepare_training
from .portable_fs import atomic_rename_noreplace


class TrainingStage(StrEnum):
    REQUEST_VALIDATION = "request_validation"
    MANAGED_IMPORT_RESOLUTION = "managed_import_resolution"
    VALIDATION_GATE = "validation_currentness_and_eligibility"
    TRAINING_SPEC = "training_spec_construction"
    RESOURCE_PREFLIGHT = "resource_preflight"
    ENCODER_INITIALIZATION = "frozen_encoder_initialization"
    TRAINING_PREPARATION = "deterministic_training_preparation"
    EXACT_KNN_BUILD = "exact_knn_bundle_construction"
    PATCHCORE_BUILD = "raw_patchcore_bundle_construction"
    INDEPENDENT_VERIFICATION = "independent_bundle_verification"
    PAIR_COMPATIBILITY = "cross_bundle_compatibility"
    FINAL_CURRENTNESS = "final_input_currentness"
    CANDIDATE_PUBLICATION = "candidate_receipt_and_promotion"


@dataclass(frozen=True)
class TrainingResourcePolicy:
    """Per-execution resource bounds; not a host-wide reservation."""

    min_available_memory_bytes: int = 2 * 1024**3
    encoder_memory_reserve_bytes: int = 1536 * 1024**2
    memory_headroom_bytes: int = 1024 * 1024**2
    min_free_disk_bytes: int = 2 * 1024**3
    disk_headroom_bytes: int = 512 * 1024**2
    cpu_threads: int = 4

    def __post_init__(self) -> None:
        for name in (
            "min_available_memory_bytes", "encoder_memory_reserve_bytes",
            "memory_headroom_bytes", "min_free_disk_bytes", "disk_headroom_bytes",
            "cpu_threads",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer.")


@dataclass(frozen=True)
class TrainingRequest:
    """Training request references a managed import, never an arbitrary dataset path."""

    import_id: str
    validation_id: str
    training_config: TrainingConfig = TrainingConfig()
    display_label: str | None = None


@dataclass(frozen=True)
class OrchestrationConfig:
    managed_root: Path
    candidate_root: Path
    torch_hub_cache: Path
    protected_roots: tuple[Path, ...]
    resource_policy: TrainingResourcePolicy = TrainingResourcePolicy()
    validation_config: DatasetValidationConfig = DatasetValidationConfig()
    offline: bool = True


@dataclass(frozen=True)
class TrainingStageEvent:
    execution_id: str
    stage: TrainingStage
    status: str
    timestamp_utc: str
    elapsed_seconds: float | None = None
    processed_items: int | None = None
    total_items: int | None = None
    message: str | None = None
    failure_code: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "execution_id": self.execution_id,
            "stage": self.stage.value,
            "status": self.status,
            "timestamp_utc": self.timestamp_utc,
            "elapsed_seconds": self.elapsed_seconds,
            "processed_items": self.processed_items,
            "total_items": self.total_items,
            "message": self.message,
            "failure_code": self.failure_code,
        }


@dataclass(frozen=True)
class TrainingExecutionResult:
    execution_id: str
    status: str
    completion_state: str
    candidate_relative_path: str | None
    import_id: str
    validation_id: str
    dataset_spec_fingerprint: str | None
    classifier_mode: str | None
    category_to_index: dict[str, int]
    stage_events: tuple[dict[str, Any], ...]
    error: dict[str, str] | None = None
    warnings: tuple[dict[str, str], ...] = ()
    duration_seconds: float = 0.0
    artifact_manifest_sha256: dict[str, str] | None = None
    resource_measurements: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "inspectra-training-execution-result-v1",
            "execution_id": self.execution_id,
            "status": self.status,
            "completion_state": self.completion_state,
            "candidate_relative_path": self.candidate_relative_path,
            "import_id": self.import_id,
            "validation_id": self.validation_id,
            "dataset_spec_fingerprint": self.dataset_spec_fingerprint,
            "classifier_mode": self.classifier_mode,
            "category_to_index": self.category_to_index,
            "stage_events": list(self.stage_events),
            "error": self.error,
            "warnings": list(self.warnings),
            "duration_seconds": self.duration_seconds,
            "artifact_manifest_sha256": self.artifact_manifest_sha256,
            "resource_measurements": self.resource_measurements,
            "deployment_authorized": False,
        }


class TrainingOrchestrationError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message}


@dataclass(frozen=True)
class _ExecutionDependencies:
    encoder_factory: Callable[[DINOv2Config, Path], Any]
    prepare: Callable[..., TrainingResult]
    exact_builder: Callable[..., dict[str, Any]]
    patchcore_builder: Callable[..., dict[str, Any]]
    verifier: Callable[..., dict[str, Any]]
    pair_verifier: Callable[..., dict[str, Any]]
    currentness_gate: Callable[..., Any]


def _default_encoder_factory(config: DINOv2Config, cache: Path) -> SharedDINOv2:
    return SharedDINOv2(config=config, torch_hub_dir=cache, device="cpu", offline=True)


class _PatchCoreEncoderView:
    """320px/multilayer view over the already-loaded frozen 256px backbone."""

    def __init__(self, encoder: SharedDINOv2) -> None:
        self._encoder = encoder
        self.config = replace(encoder.config, image_size=(320, 320), feature_layers=(5, 8, 11))
        self.patch_size = encoder.patch_size
        self.padding = (10, 10)
        self.padded_size = (322, 322)
        self.patch_grid = (23, 23)
        self.patch_count = 529

    @property
    def backbone(self) -> Any:
        return self._encoder.backbone

    @torch.inference_mode()
    def forward(self, images: torch.Tensor) -> DINOv2Features:
        if tuple(images.shape[-2:]) != (320, 320):
            raise ValueError("Raw PatchCore encoder view requires 320x320 input.")
        return self._encoder.forward_intermediate_at_size(images, (5, 8, 11))


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_redirect(path: Path) -> bool:
    try:
        return path.is_symlink() or (hasattr(os.path, "isjunction") and os.path.isjunction(path))
    except OSError:
        return True


def _reject_redirected_path(path: Path) -> None:
    current = path.absolute()
    missing: list[Path] = []
    while not current.exists():
        missing.append(current)
        if current.parent == current:
            break
        current = current.parent
    if current.exists() and _is_redirect(current):
        raise TrainingOrchestrationError("UNSAFE_PATH_REDIRECTION", "Training storage path contains a link or junction.")
    for item in missing:
        if _is_redirect(item):
            raise TrainingOrchestrationError("UNSAFE_PATH_REDIRECTION", "Training storage path contains a link or junction.")


def _system_memory() -> dict[str, int]:
    if os.name != "nt":
        if not sys.platform.startswith("linux"):
            raise TrainingOrchestrationError("UNSUPPORTED_PLATFORM", "Training resource probing is supported only on Windows and Linux.")
        try:
            values = {}
            for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
                key, _, value = line.partition(":")
                if key in {"MemTotal", "MemAvailable"}:
                    values[key] = int(value.strip().split()[0]) * 1024
            total = values["MemTotal"]
            available = values["MemAvailable"]
            limit, current = _linux_cgroup_memory()
            if limit is not None:
                total = min(total, limit)
                if current is not None:
                    available = min(available, max(0, limit - current))
            if total <= 0:
                raise ValueError("nonpositive memory total")
            available = min(total, max(0, available))
            return {"total_physical_bytes": total, "available_physical_bytes": available,
                    "memory_load_percent": int((total - available) * 100 / total)}
        except (OSError, KeyError, ValueError, IndexError) as exc:
            raise TrainingOrchestrationError("RESOURCE_PROBE_FAILED", "Linux physical and cgroup memory status could not be read.") from exc

    import ctypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise TrainingOrchestrationError("RESOURCE_PROBE_FAILED", "Windows physical-memory status could not be read.")
    return {"total_physical_bytes": int(status.ullTotalPhys), "available_physical_bytes": int(status.ullAvailPhys), "memory_load_percent": int(status.dwMemoryLoad)}


def _linux_cgroup_memory() -> tuple[int | None, int | None]:
    """Return an effective Linux cgroup memory limit and current usage, if set."""
    if not sys.platform.startswith("linux"):
        return None, None
    cgroup = Path("/sys/fs/cgroup")
    relative = ""
    try:
        rows = Path("/proc/self/cgroup").read_text(encoding="ascii").splitlines()
        v2 = next((row.split("::", 1)[1] for row in rows if row.startswith("0::")), None)
        if v2 is not None:
            cgroup = cgroup / v2.lstrip("/")
            limit_path, current_path = cgroup / "memory.max", cgroup / "memory.current"
        else:
            row = next((row for row in rows if ":memory:" in row), None)
            if row is None:
                return None, None
            relative = row.rsplit(":", 1)[1].lstrip("/")
            cgroup = Path("/sys/fs/cgroup/memory") / relative
            limit_path, current_path = cgroup / "memory.limit_in_bytes", cgroup / "memory.usage_in_bytes"
        raw_limit = limit_path.read_text(encoding="ascii").strip()
        raw_current = current_path.read_text(encoding="ascii").strip()
        limit = None if raw_limit == "max" else int(raw_limit)
        current = int(raw_current)
        if limit is not None and limit >= 2**60:
            limit = None  # cgroup v1 uses a very large sentinel for unlimited.
        return limit, current
    except (OSError, ValueError):
        # A missing controller means the host memory reading remains the bound.
        return None, None


def _process_working_set() -> int | None:
    if os.name != "nt":
        if not sys.platform.startswith("linux"):
            return None
        try:
            for line in Path("/proc/self/status").read_text(encoding="ascii").splitlines():
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            return None
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        get_current_process = kernel32.GetCurrentProcess
        get_current_process.argtypes = []
        get_current_process.restype = wintypes.HANDLE
        get_process_memory_info = psapi.GetProcessMemoryInfo
        get_process_memory_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        get_process_memory_info.restype = wintypes.BOOL
        if not get_process_memory_info(get_current_process(), ctypes.byref(counters), counters.cb):
            return None
        return int(counters.WorkingSetSize)
    except (AttributeError, OSError, ImportError):
        return None


def _write_json_exclusive(path: Path, payload: Any) -> None:
    encoded = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())


class TrainingOrchestrator:
    """Run managed validation-gated training and publish verified candidates."""

    def __init__(self, config: OrchestrationConfig, *, dependencies: _ExecutionDependencies | None = None) -> None:
        self.config = config
        self._dependencies = dependencies or _ExecutionDependencies(
            encoder_factory=_default_encoder_factory,
            prepare=prepare_training,
            exact_builder=build_exact_knn_bundle,
            patchcore_builder=build_generic_patchcore_bundle,
            verifier=verify_generic_bundle,
            pair_verifier=verify_bundle_pair,
            currentness_gate=require_current_training_dataset,
        )
        self._encoder: Any | None = None
        self._encoder_identity: tuple[str, str] | None = None

    def _safe_roots(self) -> tuple[Path, Path, Path]:
        managed = Path(self.config.managed_root).expanduser().absolute()
        candidates = Path(self.config.candidate_root).expanduser().absolute()
        cache = Path(self.config.torch_hub_cache).expanduser().absolute()
        protected_roots = tuple(Path(p).expanduser().absolute() for p in self.config.protected_roots)
        for path in (managed, candidates, cache, *protected_roots):
            _reject_redirected_path(path)
        try:
            repo_root = Path(__file__).resolve().parents[2]
            candidate_resolved = candidates.resolve(strict=False)
            if candidate_resolved.is_relative_to(repo_root):
                raise TrainingOrchestrationError("OUTPUT_INSIDE_REPOSITORY", "Training candidates must be stored outside the Git worktree.")
        except OSError as exc:
            raise TrainingOrchestrationError("UNSAFE_OUTPUT_ROOT", "Candidate output root could not be safely resolved.") from exc
        for protected in self.config.protected_roots:
            protected_path = Path(protected).resolve(strict=True)
            if candidates.resolve(strict=False).is_relative_to(protected_path) or protected_path.is_relative_to(candidates.resolve(strict=False)):
                raise TrainingOrchestrationError("OUTPUT_OVERLAPS_PROTECTED_RESOURCE", "Candidate output root overlaps a protected resource.")
            managed_path = managed.resolve(strict=False)
            if managed_path.is_relative_to(protected_path) or protected_path.is_relative_to(managed_path):
                raise TrainingOrchestrationError("MANAGED_ROOT_OVERLAPS_PROTECTED_RESOURCE", "Managed imports must be stored outside protected resources.")
        try:
            if candidates.resolve(strict=False).is_relative_to(managed.resolve(strict=False)) or managed.resolve(strict=False).is_relative_to(candidates.resolve(strict=False)):
                raise TrainingOrchestrationError("OUTPUT_MANAGED_ROOT_OVERLAP", "Candidate and managed import roots must be disjoint.")
        except OSError as exc:
            raise TrainingOrchestrationError("UNSAFE_OUTPUT_ROOT", "Managed/candidate roots could not be safely resolved.") from exc
        return managed, candidates, cache

    def _gate(self, request: TrainingRequest, managed_root: Path) -> tuple[DatasetSpec, dict[str, Any]]:
        if len(request.import_id) != 32 or any(c not in "0123456789abcdef" for c in request.import_id):
            raise TrainingOrchestrationError("INVALID_IMPORT_ID", "A generated managed import identifier is required.")
        if len(request.validation_id) != 32 or any(c not in "0123456789abcdef" for c in request.validation_id):
            raise TrainingOrchestrationError("INVALID_VALIDATION_ID", "A completed managed validation identifier is required.")
        if request.training_config.output_dir is not None:
            raise TrainingOrchestrationError("UNSUPPORTED_TRAINING_CONFIGURATION", "Training output is controlled by the orchestrator.")
        if request.training_config.prepare_exact_knn is not True:
            raise TrainingOrchestrationError("UNSUPPORTED_TRAINING_CONFIGURATION", "A complete Exact-kNN and Raw PatchCore candidate is required.")
        if request.training_config.validation_fraction != 0.30 or request.training_config.seed != 42:
            raise TrainingOrchestrationError("VALIDATION_POLICY_INCOMPATIBLE", "Training split fraction and seed must match the current managed validation policy (0.30, 42).")
        if request.training_config.encoder_config.model_name != "dinov2_vitb14" or request.training_config.encoder_config.model_revision != "7764ea0f912e53c92e82eb78a2a1631e92725fc8" or tuple(request.training_config.encoder_config.image_size) != (256, 256) or request.training_config.encoder_config.feature_layers:
            raise TrainingOrchestrationError("UNSUPPORTED_TRAINING_CONFIGURATION", "Classifier/Exact-kNN training must use the frozen pinned 256px encoder profile.")
        current = self._dependencies.currentness_gate(managed_root, request.import_id, request.validation_id, config=self.config.validation_config)
        if not getattr(current, "current", False):
            reason = getattr(current, "reason", None) or {"code": "VALIDATION_NOT_CURRENT", "message": "Managed validation is not current."}
            raise TrainingOrchestrationError(reason.get("code", "VALIDATION_NOT_CURRENT"), reason.get("message", "Managed validation is not current."))
        spec = getattr(current, "dataset_spec", None)
        if not isinstance(spec, DatasetSpec) or not getattr(current, "training_eligible", False):
            raise TrainingOrchestrationError("TRAINING_NOT_ELIGIBLE", "Current managed DatasetSpec is not training-eligible.")
        if dict(current.category_to_index) != spec.category_to_index:
            raise TrainingOrchestrationError("VALIDATION_IDENTITY_MISMATCH", "Current category mapping differs from the verified DatasetSpec.")
        try:
            content_root = (managed_root / "imports" / request.import_id / "content").resolve(strict=True)
            dataset_root = spec.canonical_root.resolve(strict=True)
            dataset_root.relative_to(content_root)
        except (OSError, ValueError) as exc:
            raise TrainingOrchestrationError("MANAGED_IMPORT_INVALID", "Validated dataset root is not contained in the managed import.") from exc
        if dataset_root == content_root and not spec.categories:
            raise TrainingOrchestrationError("MANAGED_IMPORT_INVALID", "Validated managed dataset has no categories.")
        receipt_path = managed_root / "imports" / request.import_id / "validation_receipts" / f"{request.validation_id}.json"
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise TrainingOrchestrationError("VALIDATION_RECEIPT_MISSING", "Current managed validation receipt could not be read.") from exc
        expected_policy = self.config.validation_config.policy_identity(spec.profile)
        selected_relative = dataset_root.relative_to(content_root).as_posix() or "."
        if (
            receipt.get("schema_version") != "inspectra-managed-dataset-validation-v1"
            or receipt.get("completed") is not True
            or receipt.get("status") != "VALIDATED"
            or receipt.get("import_id") != request.import_id
            or receipt.get("validation_id") != request.validation_id
            or receipt.get("profile") != spec.profile
            or receipt.get("selected_relative_root") != selected_relative
            or receipt.get("policy_identity") != expected_policy
            or receipt.get("dataset_spec_fingerprint") != spec.content_fingerprint
            or receipt.get("category_to_index") != spec.category_to_index
            or receipt.get("category_count") != spec.category_count
            or receipt.get("training_eligible") is not True
        ):
            raise TrainingOrchestrationError("VALIDATION_RECEIPT_MISMATCH", "Validation receipt fields do not match current managed dataset identity or eligibility.")
        try:
            training_spec = create_training_spec(spec, request.training_config)
        except (TypeError, ValueError, FileExistsError) as exc:
            raise TrainingOrchestrationError("UNSUPPORTED_TRAINING_CONFIGURATION", str(exc)) from exc
        if training_spec.classifier_mode != getattr(current, "classifier_mode", None):
            raise TrainingOrchestrationError("CLASSIFIER_MODE_POLICY_MISMATCH", "Training classifier mode differs from current validation eligibility policy.")
        return spec, {
            "dataset_root": dataset_root,
            "content_root": content_root,
            "profile": spec.profile,
            "selected_relative_root": selected_relative,
            "dataset_spec_fingerprint": spec.content_fingerprint,
            "import_content_fingerprint": receipt.get("import_content_fingerprint"),
            "import_manifest_sha256": receipt.get("import_manifest_sha256"),
            "policy_identity": receipt.get("policy_identity"),
            "category_to_index": spec.category_to_index,
            "classifier_mode": training_spec.classifier_mode,
            "receipt": receipt,
        }

    def _resource_preflight(self, spec: DatasetSpec, roots: tuple[Path, Path, Path], training_config: TrainingConfig) -> dict[str, Any]:
        managed_root, candidate_root, _ = roots
        policy = self.config.resource_policy
        memory = _system_memory()
        candidate_root.mkdir(parents=True, exist_ok=True)
        disk = shutil.disk_usage(candidate_root)
        categories = spec.categories
        normal_count = sum(len(c.train_good) for c in categories)
        source_bytes = sum(item.size_bytes for c in categories for item in (*c.train_good, *c.test_good, *c.test_defects, *c.masks))
        max_category_count = max(len(c.train_good) for c in categories)
        exact_bank_estimate = normal_count * 361 * 768 * 4
        patchcore_category_estimate = max_category_count * 529 * 2304 * 4
        batch_estimate = training_config.batch_size * 3 * 320 * 320 * 4
        other_memory = exact_bank_estimate + patchcore_category_estimate + batch_estimate + 512 * 1024**2
        required_memory = max(policy.min_available_memory_bytes, policy.encoder_memory_reserve_bytes + other_memory + policy.memory_headroom_bytes)
        estimated_candidate_bytes = source_bytes * 2 + exact_bank_estimate + patchcore_category_estimate + 512 * 1024**2
        required_disk = max(policy.min_free_disk_bytes, estimated_candidate_bytes + policy.disk_headroom_bytes)
        if memory["available_physical_bytes"] < required_memory:
            raise TrainingOrchestrationError("INSUFFICIENT_MEMORY", "Available physical memory is below the conservative per-execution requirement.")
        if disk.free < required_disk:
            raise TrainingOrchestrationError("INSUFFICIENT_DISK", "Available candidate storage is below the conservative per-execution requirement.")
        return {
            "observed": {**memory, "candidate_root_free_bytes": int(disk.free), "process_working_set_bytes_before_encoder": _process_working_set()},
            "estimates": {"normal_source_count_upper_bound": normal_count, "source_bytes": source_bytes, "exact_knn_bank_bytes_upper_bound": exact_bank_estimate, "single_category_patchcore_feature_bytes_upper_bound": patchcore_category_estimate, "batch_input_bytes_upper_bound": batch_estimate, "other_working_memory_bytes": other_memory, "encoder_memory_reserve_bytes": policy.encoder_memory_reserve_bytes, "estimated_candidate_and_temporary_bytes": estimated_candidate_bytes, "required_available_memory_bytes": required_memory, "required_free_disk_bytes": required_disk},
            "policy": asdict(policy),
            "reservation_scope": "This preflight is per execution and does not reserve resources against other processes or concurrent executions.",
        }

    def _get_encoder(self, config: DINOv2Config, cache: Path) -> Any:
        identity = (config.model_name, config.model_revision)
        if self._encoder is not None:
            if self._encoder_identity != identity or getattr(self._encoder, "config", None) != config:
                raise TrainingOrchestrationError("ENCODER_CONFIGURATION_CONFLICT", "An orchestrator instance cannot reuse a backbone under a different classifier encoder configuration.")
            return self._encoder
        if self.config.offline:
            repository = cache / f"facebookresearch_dinov2_{config.model_revision}"
            checkpoint = cache / "checkpoints" / f"{config.model_name}_pretrain.pth"
            if not repository.is_dir() or not checkpoint.is_file() or _is_redirect(repository) or _is_redirect(checkpoint):
                raise TrainingOrchestrationError("MISSING_PINNED_ENCODER_CACHE", "Pinned DINOv2 repository/checkpoint cache is unavailable; offline mode forbids downloads.")
            expected_checkpoint_sha256 = "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73"
            if _sha256(checkpoint) != expected_checkpoint_sha256:
                raise TrainingOrchestrationError("PINNED_ENCODER_CHECKPOINT_MISMATCH", "Cached DINOv2 checkpoint differs from the verified pinned weights.")
        try:
            encoder = self._dependencies.encoder_factory(config, cache)
        except (OSError, RuntimeError, ValueError, AttributeError) as exc:
            raise TrainingOrchestrationError("ENCODER_INITIALIZATION_FAILED", f"Frozen DINOv2 initialization failed ({type(exc).__name__}).") from exc
        if getattr(encoder, "config", None) != config:
            raise TrainingOrchestrationError("ENCODER_CONFIGURATION_MISMATCH", "Loaded encoder configuration differs from the approved TrainingSpec.")
        backbone = getattr(encoder, "backbone", None)
        if backbone is None or any(parameter.requires_grad for parameter in backbone.parameters()):
            raise TrainingOrchestrationError("ENCODER_NOT_FROZEN", "Loaded encoder is not a frozen backbone.")
        self._encoder = encoder
        self._encoder_identity = identity
        return encoder

    @staticmethod
    def _emit(callback: Callable[[TrainingStageEvent], None] | None, execution_id: str, stage: TrainingStage, status: str, *, started: float | None = None, message: str | None = None, failure_code: str | None = None) -> tuple[dict[str, Any], str | None]:
        event = TrainingStageEvent(execution_id, stage, status, _utc(), None if started is None else time.perf_counter() - started, message=message, failure_code=failure_code)
        callback_error = None
        if callback is not None:
            try:
                callback(event)
            except Exception as exc:  # Future event consumers must not corrupt candidate state.
                callback_error = type(exc).__name__
        return event.to_dict(), callback_error

    def execute(
        self,
        request: TrainingRequest,
        *,
        event_callback: Callable[[TrainingStageEvent], None] | None = None,
        stop_requested: Callable[[], bool] | None = None,
        isolated_authority: dict[str, str] | None = None,
    ) -> TrainingExecutionResult:
        execution_id = uuid.uuid4().hex
        events: list[dict[str, Any]] = []
        warnings: list[dict[str, str]] = []
        stage_root: Path | None = None
        dataset_spec: DatasetSpec | None = None
        mode: str | None = None
        mapping: dict[str, int] = {}
        current_stage = TrainingStage.REQUEST_VALIDATION
        previous_threads: int | None = None
        execution_started = time.perf_counter()
        resource_report: dict[str, Any] | None = None
        artifact_manifest_sha256: dict[str, str] | None = None

        def event(stage: TrainingStage, status: str, *, started: float | None = None, message: str | None = None, failure_code: str | None = None) -> None:
            payload, callback_error = self._emit(event_callback, execution_id, stage, status, started=started, message=message, failure_code=failure_code)
            events.append(payload)
            if callback_error:
                warnings.append({"code": "STAGE_CALLBACK_FAILED", "message": f"Optional callback raised {callback_error}; orchestration continued."})
            # The optional stop token is intentionally checked only after completed
            # stages. Candidate publication is non-interruptible once it begins.
            if (status == "completed" and stage != TrainingStage.CANDIDATE_PUBLICATION
                    and stop_requested is not None and stop_requested()):
                raise TrainingOrchestrationError("STOP_REQUESTED", "Training stopped at a safe stage boundary.")

        try:
            current_stage = TrainingStage.REQUEST_VALIDATION
            started = time.perf_counter(); event(current_stage, "started")
            if not isinstance(request, TrainingRequest):
                raise TrainingOrchestrationError("INVALID_REQUEST", "A typed TrainingRequest is required.")
            if not isinstance(request.import_id, str) or len(request.import_id) != 32 or any(c not in "0123456789abcdef" for c in request.import_id):
                raise TrainingOrchestrationError("INVALID_IMPORT_ID", "A generated managed import identifier is required.")
            if not isinstance(request.validation_id, str) or len(request.validation_id) != 32 or any(c not in "0123456789abcdef" for c in request.validation_id):
                raise TrainingOrchestrationError("INVALID_VALIDATION_ID", "A completed managed validation identifier is required.")
            roots = self._safe_roots()
            managed_root, candidate_root, cache = roots
            event(current_stage, "completed", started=started)

            current_stage = TrainingStage.MANAGED_IMPORT_RESOLUTION
            started = time.perf_counter(); event(current_stage, "started")
            import_dir = managed_root / "imports" / request.import_id
            content_dir = import_dir / "content"
            if _is_redirect(import_dir) or _is_redirect(content_dir) or not import_dir.is_dir() or not content_dir.is_dir() or (import_dir / ".inspectra-import-owner").exists():
                raise TrainingOrchestrationError("MANAGED_IMPORT_NOT_FOUND", "Completed managed import is missing or unsafe.")
            event(current_stage, "completed", started=started)

            current_stage = TrainingStage.VALIDATION_GATE
            started = time.perf_counter(); event(current_stage, "started")
            dataset_spec, gate = self._gate(request, managed_root)
            mapping = dataset_spec.category_to_index
            mode = gate["classifier_mode"]
            event(current_stage, "completed", started=started, message="Current full-validation receipt and eligibility verified.")

            current_stage = TrainingStage.TRAINING_SPEC
            started = time.perf_counter(); event(current_stage, "started")
            try:
                training_spec = create_training_spec(dataset_spec, request.training_config)
            except (TypeError, ValueError, FileExistsError) as exc:
                raise TrainingOrchestrationError("UNSUPPORTED_TRAINING_CONFIGURATION", str(exc)) from exc
            if training_spec.classifier_mode != mode:
                raise TrainingOrchestrationError("CLASSIFIER_MODE_POLICY_MISMATCH", "Classifier mode differs from managed validation.")
            event(current_stage, "completed", started=started)

            current_stage = TrainingStage.RESOURCE_PREFLIGHT
            started = time.perf_counter(); event(current_stage, "started")
            resource_report = self._resource_preflight(dataset_spec, roots, request.training_config)
            event(current_stage, "completed", started=started)

            # Stage and final roots are created only after the mandatory managed gate.
            staging_root = candidate_root / ".staging"
            final_root = candidate_root / "candidates"
            staging_root.mkdir(parents=True, exist_ok=True)
            final_root.mkdir(parents=True, exist_ok=True)
            if _is_redirect(staging_root) or _is_redirect(final_root):
                raise TrainingOrchestrationError("UNSAFE_OUTPUT_ROOT", "Training staging or candidate directory is redirected.")
            stage_root = staging_root / execution_id
            final_candidate = final_root / execution_id
            if stage_root.exists() or final_candidate.exists():
                raise TrainingOrchestrationError("OUTPUT_COLLISION", "Generated execution output already exists.")
            stage_root.mkdir()
            if os.stat(stage_root).st_dev != os.stat(final_root).st_dev:
                raise TrainingOrchestrationError("CROSS_VOLUME_PROMOTION_UNSUPPORTED", "Staging and candidates must share a filesystem for atomic publication.")
            state = {"execution_id": execution_id, "status": "in_progress", "deployment_authorized": False, "started_at_utc": _utc(), "stage": None}
            _write_json_exclusive(stage_root / "execution_state.json", state)

            current_stage = TrainingStage.ENCODER_INITIALIZATION
            started = time.perf_counter(); event(current_stage, "started")
            previous_threads = torch.get_num_threads()
            torch.set_num_threads(self.config.resource_policy.cpu_threads)
            encoder = self._get_encoder(request.training_config.encoder_config, cache)
            resource_report["observed"]["process_working_set_bytes_after_encoder"] = _process_working_set()
            event(current_stage, "completed", started=started, message="Pinned frozen CPU backbone loaded once; reused across both model stages.")

            current_stage = TrainingStage.TRAINING_PREPARATION
            started = time.perf_counter(); event(current_stage, "started")
            training_output = stage_root / "training_preparation"
            run_config = replace(request.training_config, output_dir=training_output)
            try:
                training_result = self._dependencies.prepare(dataset_spec, run_config, encoder=encoder)
            except Exception as exc:
                # Keep actionable exception context only in this task-owned,
                # non-public staging directory. The result/event/API contract
                # remains deliberately sanitized.
                diagnostic = {
                    "schema_version": "inspectra-local-training-diagnostic-v1",
                    "stage": current_stage.value,
                    "exception_type": type(exc).__name__,
                    "exception_message": str(exc)[:2048],
                    "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-48_000:],
                    "public_api_exposure": False,
                }
                try:
                    _write_json_exclusive(stage_root / "training_preparation_diagnostic.json", diagnostic)
                except OSError as diagnostic_error:
                    warnings.append({
                        "code": "LOCAL_DIAGNOSTIC_WRITE_FAILED",
                        "message": f"Local preparation diagnostics could not be saved ({type(diagnostic_error).__name__}).",
                    })
                raise TrainingOrchestrationError("TRAINING_PREPARATION_FAILED", f"Training preparation failed ({type(exc).__name__}).") from exc
            if training_result.training_spec.classifier_mode != mode or training_result.output_dir != training_output:
                raise TrainingOrchestrationError("TRAINING_RESULT_MISMATCH", "Training preparation output does not match the validated request.")
            event(current_stage, "completed", started=started, message="Deterministic normal-only train/validation preparation and existing classifier/Exact-kNN preparation completed.")

            current_stage = TrainingStage.EXACT_KNN_BUILD
            started = time.perf_counter(); event(current_stage, "started")
            exact_dir = stage_root / "exact_knn"
            try:
                exact_build_receipt = self._dependencies.exact_builder(training_output, exact_dir, dataset_root=gate["dataset_root"])
            except Exception as exc:
                raise TrainingOrchestrationError("EXACT_KNN_BUILD_FAILED", f"Exact-kNN bundle construction failed ({type(exc).__name__}).") from exc
            event(current_stage, "completed", started=started)

            current_stage = TrainingStage.PATCHCORE_BUILD
            started = time.perf_counter(); event(current_stage, "started")
            patch_dir = stage_root / "raw_patchcore"
            patch_encoder = _PatchCoreEncoderView(encoder)
            if patch_encoder.backbone is not encoder.backbone:
                raise TrainingOrchestrationError("BACKBONE_SHARING_FAILED", "PatchCore view did not reuse the already-loaded frozen backbone.")
            try:
                patch_build_receipt = self._dependencies.patchcore_builder(training_output, gate["dataset_root"], patch_dir, encoder=patch_encoder)
            except Exception as exc:
                raise TrainingOrchestrationError("PATCHCORE_BUILD_FAILED", f"Raw PatchCore bundle construction failed ({type(exc).__name__}).") from exc
            event(current_stage, "completed", started=started)

            current_stage = TrainingStage.INDEPENDENT_VERIFICATION
            started = time.perf_counter(); event(current_stage, "started")
            try:
                exact_verified = self._dependencies.verifier(exact_dir, expected_type="exact_knn")
                patch_verified = self._dependencies.verifier(patch_dir, expected_type="patchcore")
            except Exception as exc:
                raise TrainingOrchestrationError("BUNDLE_VERIFICATION_FAILED", f"Independent bundle verification failed ({type(exc).__name__}).") from exc
            if exact_verified.get("verification_status") != "passed" or patch_verified.get("verification_status") != "passed":
                raise TrainingOrchestrationError("BUNDLE_VERIFICATION_FAILED", "An independent bundle verifier did not return passed status.")
            event(current_stage, "completed", started=started)

            current_stage = TrainingStage.PAIR_COMPATIBILITY
            started = time.perf_counter(); event(current_stage, "started")
            try:
                pair = self._dependencies.pair_verifier(exact_dir, patch_dir)
            except Exception as exc:
                raise TrainingOrchestrationError("BUNDLE_PAIR_INCOMPATIBLE", f"Cross-bundle compatibility check failed ({type(exc).__name__}).") from exc
            if pair.get("status") != "passed" or pair.get("deployment_authorized") is not False:
                raise TrainingOrchestrationError("BUNDLE_PAIR_INCOMPATIBLE", "Bundle pair is incompatible or has an invalid deployment-authorization state.")
            artifact_manifest_sha256 = {"exact_knn": exact_verified["manifest_sha256"], "raw_patchcore": patch_verified["manifest_sha256"]}
            event(current_stage, "completed", started=started)

            current_stage = TrainingStage.FINAL_CURRENTNESS
            started = time.perf_counter(); event(current_stage, "started")
            final_current = self._dependencies.currentness_gate(managed_root, request.import_id, request.validation_id, config=self.config.validation_config)
            if not getattr(final_current, "current", False) or not getattr(final_current, "training_eligible", False) or final_current.dataset_spec.content_fingerprint != gate["dataset_spec_fingerprint"] or final_current.category_to_index != mapping:
                raise TrainingOrchestrationError("STALE_INPUT", "Managed dataset identity or eligibility changed before candidate completion.")
            event(current_stage, "completed", started=started)

            classifier_parity = self._verify_classifier_serialization(training_result, training_output)
            split_records = [record.to_dict() for record in training_result.split_records]
            split_payload = json.dumps(split_records, sort_keys=True, separators=(",", ":")).encode("utf-8")
            (stage_root / "verification").mkdir()
            _write_json_exclusive(stage_root / "verification" / "exact_knn.json", exact_verified)
            _write_json_exclusive(stage_root / "verification" / "raw_patchcore.json", patch_verified)
            _write_json_exclusive(stage_root / "verification" / "pair_compatibility.json", pair)
            _write_json_exclusive(stage_root / "verification" / "classifier_serialization_parity.json", classifier_parity)
            _write_json_exclusive(stage_root / "resource_measurements.json", resource_report | {"final_process_working_set_bytes": _process_working_set(), "final_system_memory": _system_memory(), "measurement_note": "Process working-set readings are stage samples, not a continuous peak-RSS measurement."})
            provenance = {
                "schema_version": "inspectra-training-orchestration-provenance-v1",
                "execution_id": execution_id,
                "import_id": request.import_id,
                "validation_id": request.validation_id,
                "validation_policy_identity": gate["policy_identity"],
                "import_content_fingerprint": gate["import_content_fingerprint"],
                "import_manifest_sha256": gate["import_manifest_sha256"],
                "dataset_spec_fingerprint": gate["dataset_spec_fingerprint"],
                "dataset_profile": gate["profile"],
                "category_to_index": mapping,
                "classifier_mode": mode,
                "training_config": training_spec.to_dict(),
                "encoder": {"model_name": training_spec.encoder_config.model_name, "model_revision": training_spec.encoder_config.model_revision, "device": "cpu", "frozen": True},
                "normal_train_validation_membership": split_records,
                "split_fingerprint": hashlib.sha256(split_payload).hexdigest(),
                "heldout_test_images_or_masks_used_for_training_or_calibration": False,
                "exact_knn_manifest_sha256": exact_verified["manifest_sha256"],
                "raw_patchcore_manifest_sha256": patch_verified["manifest_sha256"],
                "pair_compatibility": pair,
                "stage_events": events,
                "deployment_authorized": False,
            }
            if isolated_authority is not None:
                authority_field = ("production_authority" if isolated_authority.get("purpose") == "production"
                                   else "isolated_authority")
                provenance[authority_field] = isolated_authority
            (stage_root / "provenance").mkdir()
            _write_json_exclusive(stage_root / "provenance" / "training_execution.json", provenance)
            candidate_receipt = {
                "schema_version": "inspectra-training-candidate-v1",
                "execution_id": execution_id,
                "status": "complete",
                "completed_at_utc": _utc(),
                "import_id": request.import_id,
                "validation_id": request.validation_id,
                "dataset_spec_fingerprint": gate["dataset_spec_fingerprint"],
                "import_content_fingerprint": gate["import_content_fingerprint"],
                "validation_policy_identity": gate["policy_identity"],
                "classifier_mode": mode,
                "category_to_index": mapping,
                "exact_knn": {"relative_path": "exact_knn", "manifest_sha256": exact_verified["manifest_sha256"]},
                "raw_patchcore": {"relative_path": "raw_patchcore", "manifest_sha256": patch_verified["manifest_sha256"]},
                "pair_compatibility": pair,
                "deployment_authorized": False,
                "training_result_schema": "inspectra-training-execution-result-v1",
            }
            current_stage = TrainingStage.CANDIDATE_PUBLICATION
            if isolated_authority is not None:
                candidate_receipt[authority_field] = isolated_authority
            _write_json_exclusive(stage_root / "candidate_receipt.json", candidate_receipt)
            state.update({"status": "complete", "completed_at_utc": _utc(), "stage": "candidate_receipt_written"})
            state_path = stage_root / "execution_state.json"
            state_path.unlink()
            _write_json_exclusive(state_path, state)

            started = time.perf_counter(); event(current_stage, "started")
            if previous_threads is not None and previous_threads != torch.get_num_threads():
                try:
                    torch.set_num_threads(previous_threads)
                except (RuntimeError, OSError) as exc:
                    warnings.append({"code": "THREAD_LIMIT_RESTORE_FAILED", "message": f"Could not restore the prior PyTorch thread limit ({type(exc).__name__})."})
            try:
                atomic_rename_noreplace(stage_root, final_candidate)
            except FileExistsError as exc:
                raise TrainingOrchestrationError("OUTPUT_COLLISION", "Final candidate destination already exists.") from exc
            except OSError as exc:
                raise TrainingOrchestrationError("CANDIDATE_PUBLICATION_FAILED", "Verified candidate could not be atomically published on this filesystem.") from exc
            stage_root = None
            event(current_stage, "completed", started=started, message="Both bundles and candidate receipt verified and promoted.")
            return TrainingExecutionResult(execution_id, "passed", "complete", final_candidate.relative_to(candidate_root).as_posix(), request.import_id, request.validation_id, gate["dataset_spec_fingerprint"], mode, mapping, tuple(events), warnings=tuple(warnings), duration_seconds=time.perf_counter() - execution_started, artifact_manifest_sha256=artifact_manifest_sha256, resource_measurements=resource_report)
        except TrainingOrchestrationError as exc:
            error = exc.to_dict()
        except (OSError, RuntimeError, ValueError, TypeError, ArtifactBundleError, ManagedValidationError) as exc:
            error = {"code": self._classify_failure(current_stage, exc), "message": f"{current_stage.value} failed ({type(exc).__name__})."}
        except Exception as exc:
            error = {"code": self._classify_failure(current_stage, exc), "message": f"{current_stage.value} failed ({type(exc).__name__})."}
        if previous_threads is not None:
            try:
                if previous_threads != torch.get_num_threads():
                    torch.set_num_threads(previous_threads)
            except (RuntimeError, OSError) as exc:
                warnings.append({"code": "THREAD_LIMIT_RESTORE_FAILED", "message": f"Could not restore the prior PyTorch thread limit ({type(exc).__name__})."})
        event(current_stage, "failed", failure_code=error["code"], message=error["message"])
        if stage_root is not None and stage_root.exists():
            try:
                failed = {"execution_id": execution_id, "status": "failed", "failed_at_utc": _utc(), "stage": current_stage.value, "failure": error, "deployment_authorized": False}
                candidate_receipt = stage_root / "candidate_receipt.json"
                if candidate_receipt.exists():
                    candidate_receipt.unlink()
                state_path = stage_root / "execution_state.json"
                if state_path.exists():
                    state_path.unlink()
                _write_json_exclusive(stage_root / "execution_failure.json", failed)
                _write_json_exclusive(stage_root / "execution_state.json", failed)
            except OSError:
                warnings.append({"code": "FAILURE_RECEIPT_WRITE_FAILED", "message": "Task-owned staging exists but its failure receipt could not be written."})
        safe_import_id = request.import_id if isinstance(request, TrainingRequest) and isinstance(request.import_id, str) else ""
        safe_validation_id = request.validation_id if isinstance(request, TrainingRequest) and isinstance(request.validation_id, str) else ""
        return TrainingExecutionResult(execution_id, "failed", "incomplete", None, safe_import_id, safe_validation_id, None if dataset_spec is None else dataset_spec.content_fingerprint, mode, mapping, tuple(events), error=error, warnings=tuple(warnings), duration_seconds=time.perf_counter() - execution_started, artifact_manifest_sha256=artifact_manifest_sha256, resource_measurements=resource_report)

    @staticmethod
    def _verify_classifier_serialization(training_result: TrainingResult, training_output: Path) -> dict[str, Any]:
        from .classification.classifier import predict_linear_classifier

        mode = training_result.training_spec.classifier_mode
        if mode == "single_category":
            policy = json.loads((training_output / "training_provenance.json").read_text(encoding="utf-8"))["routing_policy"]
            if training_result.classifier is not None or policy.get("automatic_routing_supported") is not False:
                raise TrainingOrchestrationError("SINGLE_CATEGORY_CONTRACT_FAILED", "Single-category training fabricated a classifier or automatic routing policy.")
            return {"mode": mode, "classifier_fit": False, "confidence": None, "trusted_assignment_required": True, "passed": True}
        payload = torch.load(training_output / "classifier" / "classifier.pt", map_location="cpu", weights_only=True)
        embedded = torch.load(training_output / "global_embeddings.pt", map_location="cpu", weights_only=True)
        validation = embedded["validation"]["embeddings"]
        if training_result.classifier is None:
            raise TrainingOrchestrationError("CLASSIFIER_SERIALIZATION_FAILED", "Fitted classifier is missing from the training result.")
        expected_logits, expected_probabilities = predict_linear_classifier(training_result.classifier, validation)
        actual_logits, actual_probabilities = predict_linear_classifier(payload, validation)
        if expected_probabilities.shape != actual_probabilities.shape or not torch.allclose(expected_probabilities, actual_probabilities, rtol=0.0, atol=1e-10) or not torch.allclose(expected_logits, actual_logits, rtol=0.0, atol=1e-10):
            raise TrainingOrchestrationError("CLASSIFIER_SERIALIZATION_FAILED", "Saved classifier changes validation logits or probabilities.")
        if actual_probabilities.shape[1] != len(training_result.training_spec.category_to_index):
            raise TrainingOrchestrationError("CLASSIFIER_SERIALIZATION_FAILED", "Probability output width differs from persisted category mapping.")
        return {"mode": mode, "classifier_fit": True, "validation_rows": int(validation.shape[0]), "probability_columns": int(actual_probabilities.shape[1]), "max_abs_logit_difference": float((expected_logits - actual_logits).abs().max().item()), "max_abs_probability_difference": float((expected_probabilities - actual_probabilities).abs().max().item()), "absolute_tolerance": 1e-10, "passed": True}

    @staticmethod
    def _classify_failure(stage: TrainingStage, exc: Exception) -> str:
        if stage == TrainingStage.ENCODER_INITIALIZATION:
            return "ENCODER_INITIALIZATION_FAILED"
        if stage == TrainingStage.TRAINING_PREPARATION:
            return "TRAINING_PREPARATION_FAILED"
        if stage == TrainingStage.EXACT_KNN_BUILD:
            return "EXACT_KNN_BUILD_FAILED"
        if stage == TrainingStage.PATCHCORE_BUILD:
            return "PATCHCORE_BUILD_FAILED"
        if stage == TrainingStage.INDEPENDENT_VERIFICATION:
            return "BUNDLE_VERIFICATION_FAILED"
        if stage == TrainingStage.PAIR_COMPATIBILITY:
            return "BUNDLE_PAIR_INCOMPATIBLE"
        if stage == TrainingStage.FINAL_CURRENTNESS:
            return "STALE_INPUT"
        if stage == TrainingStage.CANDIDATE_PUBLICATION:
            return "CANDIDATE_PUBLICATION_FAILED"
        if stage == TrainingStage.RESOURCE_PREFLIGHT:
            return "RESOURCE_PREFLIGHT_FAILED"
        return "ORCHESTRATION_FAILED"
