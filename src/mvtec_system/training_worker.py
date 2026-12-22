"""Windows-local isolated process supervision for managed Inspectra training.

The worker is deliberately a process-execution primitive, not a persistent job
queue. Serialized requests contain data only. Trusted storage paths are supplied
by the local supervisor through a separate private bootstrap record.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sqlite3
import stat
import subprocess
import sys
import threading
import time
from typing import Any
import uuid

from .artifact_bundles import verify_bundle_pair, verify_generic_bundle
from .classification.classifier import LinearClassifierConfig
from .core.dinov2 import DINOv2Config
from .data.managed_validation import DatasetValidationConfig
from .training import TrainingConfig
from .namespace_handoff import (
    child_qualification, legacy_mutation, managed_worker_ledger, qualification_grant,
    require_legacy_ledger, worker_mutation,
)
from .production_recovery import read_production_ticket
from .training_orchestrator import (
    OrchestrationConfig,
    TrainingOrchestrationError,
    TrainingRequest,
    TrainingResourcePolicy,
    TrainingStageEvent,
    TrainingOrchestrator,
    _system_memory,
    _write_json_exclusive,
)


REQUEST_SCHEMA = "inspectra-training-worker-request-v1"
BOOTSTRAP_SCHEMA = "inspectra-training-worker-bootstrap-v1"
STATE_SCHEMA = "inspectra-training-worker-state-v1"
RESULT_SCHEMA = "inspectra-training-worker-result-v1"
_ID_HEX = frozenset("0123456789abcdef")
_ACTIVE_STATES = {"STARTING", "RUNNING", "STOPPING", "UNRESOLVED"}
_WORKER_LOG_SECRET_LABEL_RE = re.compile(r"(?i)token|password|secret|api[_-]?key|authorization")
_WORKER_LOG_BEARER_RE = re.compile(r"(?i)\bBearer\s+[^\s,;]+")
_WORKER_LOG_PATH_RE = re.compile(r"(?i)(?<![\w])(?:[a-z]:[\\/]|\\\\|/(?!/))[^\r\n]*")
_MAX_WORKER_DIAGNOSTIC_RECORD_BYTES = 16 * 1024
_WORKER_DIAGNOSTIC_OMITTED = b"[diagnostic record omitted: unsafe or oversized]\n"
_WORKER_DIAGNOSTIC_TRUNCATED = b"\n[worker diagnostic output truncated]\n"


class WorkerError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _fingerprint(payload: Any) -> str:
    return hashlib.sha256(_canonical(payload)).hexdigest()


def _redact_worker_log_assignments(text: str) -> str:
    """Redact labeled assignments in bounded text without regex backtracking.

    This is best-effort protection, not arbitrary-secret detection; the child
    environment must remain controlled and must not carry production secrets.
    """
    output: list[str] = []
    for line in text.splitlines(keepends=True) or [text]:
        body = line[:-1] if line.endswith("\n") else line
        newline = "\n" if line.endswith("\n") else ""
        redacted = False
        for match in _WORKER_LOG_SECRET_LABEL_RE.finditer(body):
            end = match.end()
            while end < len(body) and (body[end].isalnum() or body[end] in "_-"):
                end += 1
            if end < len(body) and body[end] in "\"'":
                end += 1
            while end < len(body) and body[end] in " \t":
                end += 1
            if end >= len(body) or body[end] not in ":=":
                continue
            value = end + 1
            while value < len(body) and body[value] in " \t":
                value += 1
            output.append(body[:value] + "[REDACTED]" + newline)
            redacted = True
            break
        if not redacted:
            output.append(line)
    return "".join(output)


def _worker_log_line(raw: bytes, *, maximum_bytes: int = _MAX_WORKER_DIAGNOSTIC_RECORD_BYTES) -> bytes:
    """Sanitize one complete, bounded record; suppress ambiguous records whole."""
    if len(raw) > _MAX_WORKER_DIAGNOSTIC_RECORD_BYTES:
        return _WORKER_DIAGNOSTIC_OMITTED
    if raw.endswith(b"\r\n"):
        raw = raw[:-2] + b"\n"
    if b"\r" in raw:
        return _WORKER_DIAGNOSTIC_OMITTED
    # Reject the entire record if malformed bytes could split a credential label.
    # Replacement decoding before redaction could turn pass\\xffword into an
    # unrecognized key and accidentally persist its unredacted value.
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return _WORKER_DIAGNOSTIC_OMITTED
    text = _redact_worker_log_assignments(text)
    text = _WORKER_LOG_BEARER_RE.sub("Bearer [REDACTED]", text)
    text = _WORKER_LOG_PATH_RE.sub("[PATH]", text)
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) > maximum_bytes:
        return _WORKER_DIAGNOSTIC_OMITTED
    return encoded


def _open_worker_diagnostic(path: Path):
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags, 0o600)
    try:
        return os.fdopen(descriptor, "wb", closefd=True)
    except Exception:
        os.close(descriptor)
        raise


def _drain_worker_output(process: subprocess.Popen[Any], path: Path, maximum_bytes: int) -> None:
    """Drain output independently of storage, bounding records and persisted bytes."""
    pipe = process.stdout
    if pipe is None:
        return
    written = 0
    truncated = False
    pending = bytearray()
    discarding_record = False
    stream = None
    status = {"code": None}

    def mark_unavailable(code: str = "DIAGNOSTIC_STORAGE_UNAVAILABLE") -> None:
        if status["code"] is None:
            status["code"] = code

    def close_storage() -> None:
        nonlocal stream
        if stream is not None:
            try:
                stream.close()
            except OSError:
                mark_unavailable()
            stream = None

    def persist_record(raw_record: bytes) -> None:
        nonlocal written, truncated, stream
        safe = _worker_log_line(raw_record)
        remaining = maximum_bytes - written
        if len(safe) > remaining:
            truncated = True
        if stream is None or remaining <= 0:
            return
        try:
            chunk = safe[:remaining]
            stream.write(chunk)
            written += len(chunk)
        except OSError:
            mark_unavailable()
            close_storage()

    try:
        try:
            stream = _open_worker_diagnostic(path)
        except OSError:
            mark_unavailable()

        while True:
            chunk = pipe.read(4096)
            if not chunk:
                break
            position = 0
            while position < len(chunk):
                newline = chunk.find(b"\n", position)
                end = len(chunk) if newline < 0 else newline + 1
                part = chunk[position:end]
                if not discarding_record:
                    if len(pending) + len(part) > _MAX_WORKER_DIAGNOSTIC_RECORD_BYTES:
                        pending.clear()
                        discarding_record = True
                    else:
                        pending.extend(part)
                if newline >= 0:
                    if discarding_record:
                        persist_record(_WORKER_DIAGNOSTIC_OMITTED)
                    else:
                        persist_record(bytes(pending))
                    pending.clear()
                    discarding_record = False
                position = end

        if discarding_record:
            persist_record(_WORKER_DIAGNOSTIC_OMITTED)
        elif pending:
            persist_record(bytes(pending))

        if stream is not None:
            if truncated and written:
                try:
                    marker = _WORKER_DIAGNOSTIC_TRUNCATED[:maximum_bytes]
                    stream.seek(max(0, written - len(marker)))
                    stream.write(marker)
                except OSError:
                    mark_unavailable()
                    close_storage()
            if stream is not None:
                try:
                    stream.flush()
                    os.fsync(stream.fileno())
                except OSError:
                    mark_unavailable()
                    close_storage()
    except OSError:
        # A pipe read error is distinct from storage failure; no raw output is kept.
        mark_unavailable("DIAGNOSTIC_PIPE_UNAVAILABLE")
        close_storage()
    finally:
        close_storage()
        process._inspectra_diagnostic_status = status["code"]
        try:
            pipe.close()
        except OSError:
            pass


def _json_no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise WorkerError("DUPLICATE_JSON_KEY", "Worker request contains a duplicate JSON field.")
        result[key] = value
    return result


def _read_json(path: Path, *, maximum: int = 1024 * 1024) -> dict[str, Any]:
    if path.stat().st_size > maximum:
        raise WorkerError("WORKER_RECORD_TOO_LARGE", "Worker record exceeds its size limit.")
    try:
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_json_no_duplicate_keys, parse_constant=lambda _: (_ for _ in ()).throw(ValueError("non-finite JSON number")))
    except WorkerError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise WorkerError("INVALID_WORKER_RECORD", "Worker record is malformed or unreadable.") from exc
    if not isinstance(value, dict):
        raise WorkerError("INVALID_WORKER_RECORD", "Worker record must be a JSON object.")
    return value


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    data = (json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    with temporary.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _safe_id(value: str, label: str) -> None:
    if not isinstance(value, str) or len(value) != 32 or any(c not in _ID_HEX for c in value):
        raise WorkerError("INVALID_" + label.upper(), f"{label} must be a generated 32-character lowercase hexadecimal ID.")


def _training_config_dict(config: TrainingConfig) -> dict[str, Any]:
    return {
        "validation_fraction": config.validation_fraction,
        "seed": config.seed,
        "classifier_config": asdict(config.classifier_config),
        "encoder_config": {
            **asdict(config.encoder_config),
            "image_size": list(config.encoder_config.image_size),
            "mean": list(config.encoder_config.mean),
            "std": list(config.encoder_config.std),
            "feature_layers": list(config.encoder_config.feature_layers),
        },
        "batch_size": config.batch_size,
        "target_acceptance_rate": config.target_acceptance_rate,
        "max_bank_gib": config.max_bank_gib,
        "output_dir": None,
        "classifier_mode": config.classifier_mode,
        "prepare_exact_knn": config.prepare_exact_knn,
    }


def _training_config_from_dict(value: Any) -> TrainingConfig:
    expected = {"validation_fraction", "seed", "classifier_config", "encoder_config", "batch_size", "target_acceptance_rate", "max_bank_gib", "output_dir", "classifier_mode", "prepare_exact_knn"}
    if not isinstance(value, dict) or set(value) != expected:
        raise WorkerError("INVALID_TRAINING_CONFIG", "Serialized training configuration has missing or unexpected fields.")
    classifier = value["classifier_config"]
    encoder = value["encoder_config"]
    if not isinstance(classifier, dict) or set(classifier) != {x.name for x in fields(LinearClassifierConfig)}:
        raise WorkerError("INVALID_TRAINING_CONFIG", "Classifier configuration schema is invalid.")
    if not isinstance(encoder, dict) or set(encoder) != {x.name for x in fields(DINOv2Config)}:
        raise WorkerError("INVALID_TRAINING_CONFIG", "Encoder configuration schema is invalid.")
    if value["output_dir"] is not None:
        raise WorkerError("INVALID_TRAINING_CONFIG", "Worker requests cannot set a training output path.")
    if value["seed"] != 42 or type(value["seed"]) is not int or value["validation_fraction"] != 0.30:
        raise WorkerError("INVALID_TRAINING_CONFIG", "Worker split settings must match the managed validation contract.")
    if type(value["batch_size"]) is not int or not 1 <= value["batch_size"] <= 64:
        raise WorkerError("INVALID_TRAINING_CONFIG", "Batch size is outside the supported range.")
    for key in ("target_acceptance_rate", "max_bank_gib"):
        if type(value[key]) not in (int, float) or not 0 < float(value[key]) < 1024:
            raise WorkerError("INVALID_TRAINING_CONFIG", f"{key} is outside the supported range.")
    if type(value["prepare_exact_knn"]) is not bool or value["prepare_exact_knn"] is not True:
        raise WorkerError("INVALID_TRAINING_CONFIG", "A complete Exact-kNN and Raw PatchCore candidate is required.")
    try:
        classifier_obj = LinearClassifierConfig(**classifier)
        encoder_obj = DINOv2Config(
            **(encoder | {"image_size": tuple(encoder["image_size"]), "mean": tuple(encoder["mean"]), "std": tuple(encoder["std"]), "feature_layers": tuple(encoder["feature_layers"])})
        )
        result = TrainingConfig(
            validation_fraction=float(value["validation_fraction"]), seed=value["seed"],
            classifier_config=classifier_obj, encoder_config=encoder_obj,
            batch_size=value["batch_size"], target_acceptance_rate=float(value["target_acceptance_rate"]),
            max_bank_gib=float(value["max_bank_gib"]), output_dir=None,
            classifier_mode=value["classifier_mode"], prepare_exact_knn=True,
        )
    except (TypeError, ValueError, KeyError) as exc:
        raise WorkerError("INVALID_TRAINING_CONFIG", "Serialized training configuration values are invalid.") from exc
    if (type(classifier_obj.C) not in (int, float) or not math.isfinite(classifier_obj.C) or classifier_obj.C <= 0 or type(classifier_obj.max_iter) is not int
            or not 1 <= classifier_obj.max_iter <= 100000 or type(classifier_obj.random_state) is not int
            or classifier_obj.solver not in {"lbfgs", "liblinear", "newton-cg", "newton-cholesky", "sag", "saga"}):
        raise WorkerError("INVALID_TRAINING_CONFIG", "Classifier parameters are outside the supported typed contract.")
    if encoder_obj != DINOv2Config():
        raise WorkerError("INVALID_TRAINING_CONFIG", "Worker training must use the pinned default frozen DINOv2 profile.")
    return result


@dataclass(frozen=True)
class TrainingWorkerRequest:
    worker_execution_id: str
    import_id: str
    validation_id: str
    expected_import_content_fingerprint: str
    expected_import_manifest_sha256: str
    expected_dataset_spec_fingerprint: str
    expected_validation_policy_identity: str
    training_config: TrainingConfig
    trusted_authorization: str = "local_operator"
    schema_version: str = REQUEST_SCHEMA
    request_fingerprint: str = ""

    def payload_without_fingerprint(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "worker_execution_id": self.worker_execution_id,
            "import_id": self.import_id,
            "validation_id": self.validation_id,
            "expected_import_content_fingerprint": self.expected_import_content_fingerprint,
            "expected_import_manifest_sha256": self.expected_import_manifest_sha256,
            "expected_dataset_spec_fingerprint": self.expected_dataset_spec_fingerprint,
            "expected_validation_policy_identity": self.expected_validation_policy_identity,
            "training_config": _training_config_dict(self.training_config),
            "trusted_authorization": self.trusted_authorization,
            "deployment_authorized": False,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self.payload_without_fingerprint()
        payload["request_fingerprint"] = self.request_fingerprint or _fingerprint(payload)
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TrainingWorkerRequest":
        expected = {"schema_version", "worker_execution_id", "import_id", "validation_id", "expected_import_content_fingerprint", "expected_import_manifest_sha256", "expected_dataset_spec_fingerprint", "expected_validation_policy_identity", "training_config", "trusted_authorization", "deployment_authorized", "request_fingerprint"}
        if set(payload) != expected or payload.get("schema_version") != REQUEST_SCHEMA or payload.get("deployment_authorized") is not False:
            raise WorkerError("UNSUPPORTED_REQUEST_SCHEMA", "Worker request schema or deployment authorization field is invalid.")
        _safe_id(payload["worker_execution_id"], "worker execution ID")
        _safe_id(payload["import_id"], "import ID")
        _safe_id(payload["validation_id"], "validation ID")
        for name in ("expected_import_content_fingerprint", "expected_import_manifest_sha256", "expected_dataset_spec_fingerprint", "expected_validation_policy_identity"):
            item = payload[name]
            if not isinstance(item, str) or len(item) != 64 or any(c not in _ID_HEX for c in item):
                raise WorkerError("INVALID_REQUEST_IDENTITY", "Worker request contains an invalid input identity.")
        if payload["trusted_authorization"] != "local_operator":
            raise WorkerError("UNTRUSTED_AUTHORIZATION_CONTEXT", "Only the configured local operator context is accepted.")
        fingerprint = payload["request_fingerprint"]
        base = dict(payload); base.pop("request_fingerprint")
        if not isinstance(fingerprint, str) or fingerprint != _fingerprint(base):
            raise WorkerError("REQUEST_FINGERPRINT_MISMATCH", "Worker request fingerprint does not match its contents.")
        config = _training_config_from_dict(payload["training_config"])
        request = cls(
            payload["worker_execution_id"], payload["import_id"], payload["validation_id"],
            payload["expected_import_content_fingerprint"], payload["expected_import_manifest_sha256"],
            payload["expected_dataset_spec_fingerprint"], payload["expected_validation_policy_identity"],
            config, payload["trusted_authorization"], payload["schema_version"], fingerprint,
        )
        return request


@dataclass(frozen=True)
class WorkerSupervisorConfig:
    worker_root: Path
    managed_root: Path
    torch_hub_cache: Path
    protected_roots: tuple[Path, ...]
    python_executable: Path = Path(sys.executable)
    startup_timeout_seconds: float = 20.0
    execution_timeout_seconds: float = 3600.0
    shutdown_grace_seconds: float = 30.0
    monitor_interval_seconds: float = 0.25
    minimum_available_memory_bytes: int = 2 * 1024**3
    minimum_free_disk_bytes: int = 2 * 1024**3
    maximum_observed_working_set_bytes: int | None = None
    maximum_candidate_output_bytes: int = 4 * 1024**3
    maximum_event_bytes: int = 1024 * 1024
    maximum_diagnostic_bytes: int = 64 * 1024
    os_process_memory_limit_bytes: int | None = None
    cpu_threads: int = 2

    def __post_init__(self) -> None:
        for name in ("startup_timeout_seconds", "execution_timeout_seconds", "shutdown_grace_seconds", "monitor_interval_seconds"):
            value = getattr(self, name)
            if type(value) not in (int, float) or value <= 0:
                raise ValueError(f"{name} must be positive.")
        for name in ("minimum_available_memory_bytes", "minimum_free_disk_bytes", "maximum_candidate_output_bytes", "maximum_event_bytes", "maximum_diagnostic_bytes", "cpu_threads"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if self.maximum_observed_working_set_bytes is not None and (type(self.maximum_observed_working_set_bytes) is not int or self.maximum_observed_working_set_bytes <= 0):
            raise ValueError("maximum_observed_working_set_bytes must be positive or None.")
        if self.os_process_memory_limit_bytes is not None and (type(self.os_process_memory_limit_bytes) is not int or self.os_process_memory_limit_bytes <= 0):
            raise ValueError("os_process_memory_limit_bytes must be positive or None.")


@dataclass(frozen=True)
class WorkerExecutionReceipt:
    worker_execution_id: str
    state: str
    request_fingerprint: str
    started_at_utc: str
    updated_at_utc: str
    process_identity: dict[str, Any] | None
    latest_stage: str | None
    child_exit_code: int | None
    candidate: dict[str, Any] | None
    error: dict[str, str] | None
    resource_summary: dict[str, Any]
    result: dict[str, Any] | None = None


def _win_kernel():
    if os.name != "nt":
        raise WorkerError("UNSUPPORTED_PLATFORM", "The verified isolated worker backend is Windows-only.")
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.OpenMutexW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.OpenMutexW.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.ReleaseMutex.argtypes = [wintypes.HANDLE]
    kernel.ReleaseMutex.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    return ctypes, wintypes, kernel


def _mutex_name(namespace: Path) -> str:
    identity_text = str(namespace.resolve(strict=False))
    if os.name == "nt":
        identity_text = identity_text.casefold()
    identity = identity_text.encode("utf-8")
    digest = hashlib.sha256(identity).hexdigest()[:32]
    return "Local\\InspectraTrainingWorker-" + digest if os.name == "nt" else str(namespace / (".inspectra-training-" + digest + ".lock"))


class _NamespaceLock:
    """Kernel-backed cross-process namespace lock (named mutex or flock)."""
    def __init__(self, handle: Any, *, windows: bool) -> None:
        self.handle = handle
        self.windows = windows
        self.owned = False

    @classmethod
    def create(cls, name: str) -> "_NamespaceLock":
        if os.name == "nt":
            _, _, kernel = _win_kernel()
            handle = kernel.CreateMutexW(None, False, name)
            if not handle:
                raise WorkerError("WORKER_LOCK_FAILED", "Worker namespace mutex could not be created.")
            return cls(handle, windows=True)
        import fcntl
        flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(name, flags, 0o600)
        opened = os.fstat(fd)
        try:
            named = os.stat(name, follow_symlinks=False)
        except OSError:
            os.close(fd)
            raise
        if (not stat.S_ISREG(opened.st_mode) or not stat.S_ISREG(named.st_mode)
                or (opened.st_dev, opened.st_ino) != (named.st_dev, named.st_ino)):
            os.close(fd)
            raise WorkerError("UNSAFE_WORKER_STORAGE", "Worker namespace lock is not a regular file.")
        return cls(fd, windows=False)

    def acquire(self, timeout_seconds: float = 0) -> bool:
        if self.windows:
            _, _, kernel = _win_kernel()
            milliseconds = 0xFFFFFFFF if timeout_seconds < 0 else int(timeout_seconds * 1000)
            result = kernel.WaitForSingleObject(self.handle, milliseconds)
            self.owned = result in (0, 0x80)
            return self.owned
        import fcntl
        deadline = None if timeout_seconds < 0 else time.monotonic() + timeout_seconds
        while True:
            try:
                fcntl.flock(self.handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.owned = True
                return True
            except BlockingIOError:
                if deadline is not None and time.monotonic() >= deadline:
                    return False
                time.sleep(0.02)

    def release(self) -> bool:
        if not self.owned:
            return False
        if self.windows:
            _, _, kernel = _win_kernel()
            ok = bool(kernel.ReleaseMutex(self.handle))
        else:
            import fcntl
            fcntl.flock(self.handle, fcntl.LOCK_UN)
            ok = True
        self.owned = False
        return ok

    def close(self) -> None:
        if self.handle is None:
            return
        self.release()
        if self.windows:
            _, _, kernel = _win_kernel()
            kernel.CloseHandle(self.handle)
        else:
            os.close(self.handle)
        self.handle = None


class _PosixProcessGroup:
    """Identity-checked session termination; no unrelated PID is signalled."""
    memory_limit_enforced = False

    def __init__(self, process: subprocess.Popen[Any], identity: dict[str, Any]) -> None:
        self.process = process
        self.identity = identity

    def terminate(self, exit_code: int = 137) -> None:
        import signal
        pid = self.process.pid
        if _identity_is_alive(self.identity) is not True or os.getpgid(pid) != pid:
            raise WorkerError("PROCESS_OWNERSHIP_UNRESOLVED", "Worker session ownership could not be confirmed; no process was signalled.")
        os.killpg(pid, signal.SIGTERM)
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        # The session leader can exit on SIGTERM while one of its children
        # ignores it. The original process group remains allocated while any
        # member exists, so its PGID cannot be reused while it is still live.
        try:
            os.killpg(pid, 0)
        except ProcessLookupError:
            return
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired as exc:
            raise WorkerError("PROCESS_TERMINATION_TIMEOUT", "Owned worker session did not exit after SIGKILL.") from exc
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                os.killpg(pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.05)
        raise WorkerError("PROCESS_TERMINATION_TIMEOUT", "Owned worker session still has members after SIGKILL.")

    def close(self) -> None:
        return


class _WindowsJob:
    """Kill-on-close Job Object; assignment failure is fail-closed."""
    def __init__(self, memory_limit_bytes: int | None = None) -> None:
        ctypes, wintypes, kernel = _win_kernel()
        self._ctypes, self._wintypes, self._kernel = ctypes, wintypes, kernel
        kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        kernel.CreateJobObjectW.restype = wintypes.HANDLE
        kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel.SetInformationJobObject.restype = wintypes.BOOL
        kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        kernel.TerminateJobObject.restype = wintypes.BOOL
        self.handle = kernel.CreateJobObjectW(None, None)
        if not self.handle:
            raise WorkerError("JOB_OBJECT_CREATE_FAILED", "Windows Job Object creation failed.")

        class Basic(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong), ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t), ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD), ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]
        class Io(ctypes.Structure):
            _fields_ = [(name, ctypes.c_ulonglong) for name in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount", "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]
        class Extended(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", Basic), ("IoInfo", Io), ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]
        info = Extended()
        info.BasicLimitInformation.LimitFlags = 0x00002000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if memory_limit_bytes is not None:
            info.BasicLimitInformation.LimitFlags |= 0x00000100  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
            info.ProcessMemoryLimit = memory_limit_bytes
        if not kernel.SetInformationJobObject(self.handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
            error = ctypes.get_last_error(); self.close()
            raise WorkerError("JOB_OBJECT_CONFIGURE_FAILED", f"Windows Job Object configuration failed (Win32 {error}).")
        self.memory_limit_enforced = memory_limit_bytes is not None

    def assign(self, process_handle: Any) -> None:
        if not self._kernel.AssignProcessToJobObject(self.handle, process_handle):
            error = self._ctypes.get_last_error()
            raise WorkerError("JOB_OBJECT_ASSIGNMENT_FAILED", f"Worker could not be assigned to the owned Job Object (Win32 {error}); execution was not released to start.")

    def terminate(self, exit_code: int = 137) -> None:
        if self.handle and not self._kernel.TerminateJobObject(self.handle, exit_code):
            error = self._ctypes.get_last_error()
            raise WorkerError("JOB_OBJECT_TERMINATION_FAILED", f"Owned worker Job Object termination failed (Win32 {error}).")

    def close(self) -> None:
        if getattr(self, "handle", None):
            self._kernel.CloseHandle(self.handle)
            self.handle = None

    def __del__(self) -> None:
        self.close()


def _process_identity(process: subprocess.Popen[Any]) -> dict[str, Any]:
    if os.name != "nt":
        identity = _posix_process_identity(process.pid)
        if identity is None:
            raise WorkerError("PROCESS_IDENTITY_UNAVAILABLE", "Worker process creation identity could not be read.")
        return identity | {"worker_execution_id": None}
    ctypes, wintypes, kernel = _win_kernel()
    class FileTime(ctypes.Structure):
        _fields_ = [("low", wintypes.DWORD), ("high", wintypes.DWORD)]
    kernel.GetProcessTimes.argtypes = [wintypes.HANDLE, ctypes.POINTER(FileTime), ctypes.POINTER(FileTime), ctypes.POINTER(FileTime), ctypes.POINTER(FileTime)]
    kernel.GetProcessTimes.restype = wintypes.BOOL
    kernel.GetCurrentProcessId.argtypes = []
    kernel.GetCurrentProcessId.restype = wintypes.DWORD
    creation, exit_time, kernel_time, user_time = FileTime(), FileTime(), FileTime(), FileTime()
    if not kernel.GetProcessTimes(process._handle, ctypes.byref(creation), ctypes.byref(exit_time), ctypes.byref(kernel_time), ctypes.byref(user_time)):
        raise WorkerError("PROCESS_IDENTITY_UNAVAILABLE", "Worker process creation identity could not be read.")
    query = kernel.QueryFullProcessImageNameW
    query.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
    query.restype = wintypes.BOOL
    buffer = ctypes.create_unicode_buffer(32768); size = wintypes.DWORD(len(buffer))
    if not query(process._handle, 0, buffer, ctypes.byref(size)):
        raise WorkerError("PROCESS_IDENTITY_UNAVAILABLE", "Worker executable identity could not be read.")
    return {"pid": process.pid, "creation_filetime": (creation.high << 32) | creation.low, "executable": str(Path(buffer.value).resolve()), "worker_execution_id": None}


def _identity_is_alive(identity: dict[str, Any] | None) -> bool | None:
    """Return None when identity cannot be established; never trust PID alone."""
    if os.name != "nt":
        if not isinstance(identity, dict) or type(identity.get("pid")) is not int or type(identity.get("start_ticks")) is not int or not isinstance(identity.get("boot_id"), str):
            return None
        try:
            if Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip() != identity["boot_id"]:
                return False
            current = _posix_process_identity(identity["pid"])
            if current is None or current["start_ticks"] != identity["start_ticks"]:
                return False
            return True
        except PermissionError:
            return None
        except OSError:
            return None
    if not isinstance(identity, dict) or type(identity.get("pid")) is not int or type(identity.get("creation_filetime")) is not int:
        return None
    ctypes, wintypes, kernel = _win_kernel()
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    handle = kernel.OpenProcess(0x1000 | 0x00100000, False, identity["pid"])  # QUERY_LIMITED_INFORMATION | SYNCHRONIZE
    if not handle:
        error = ctypes.get_last_error()
        # ERROR_INVALID_PARAMETER means the PID no longer names a process.
        # Access denied is not proof of death: an elevated or protected process
        # may still be running, so ownership must remain unresolved.
        return False if error == 87 else None
    try:
        class FileTime(ctypes.Structure):
            _fields_ = [("low", wintypes.DWORD), ("high", wintypes.DWORD)]
        kernel.GetProcessTimes.argtypes = [wintypes.HANDLE, ctypes.POINTER(FileTime), ctypes.POINTER(FileTime), ctypes.POINTER(FileTime), ctypes.POINTER(FileTime)]
        kernel.GetProcessTimes.restype = wintypes.BOOL
        created, exited, kernel_time, user_time = FileTime(), FileTime(), FileTime(), FileTime()
        if not kernel.GetProcessTimes(handle, ctypes.byref(created), ctypes.byref(exited), ctypes.byref(kernel_time), ctypes.byref(user_time)):
            return None
        actual = (created.high << 32) | created.low
        if actual != identity["creation_filetime"]:
            return False  # PID was reused; it is not this worker.
        return kernel.WaitForSingleObject(handle, 0) == 0x102  # WAIT_TIMEOUT means still running.
    finally:
        kernel.CloseHandle(handle)


def _current_process_identity() -> dict[str, Any]:
    if os.name != "nt":
        identity = _posix_process_identity(os.getpid())
        if identity is None:
            raise WorkerError("SUPERVISOR_IDENTITY_UNAVAILABLE", "Supervisor process creation identity could not be read.")
        return identity
    ctypes, wintypes, kernel = _win_kernel()
    class FileTime(ctypes.Structure):
        _fields_ = [("low", wintypes.DWORD), ("high", wintypes.DWORD)]
    kernel.GetCurrentProcess.argtypes = []
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.GetProcessTimes.argtypes = [wintypes.HANDLE, ctypes.POINTER(FileTime), ctypes.POINTER(FileTime), ctypes.POINTER(FileTime), ctypes.POINTER(FileTime)]
    kernel.GetProcessTimes.restype = wintypes.BOOL
    created, exited, kernel_time, user_time = FileTime(), FileTime(), FileTime(), FileTime()
    current = kernel.GetCurrentProcess()
    if not kernel.GetProcessTimes(current, ctypes.byref(created), ctypes.byref(exited), ctypes.byref(kernel_time), ctypes.byref(user_time)):
        raise WorkerError("SUPERVISOR_IDENTITY_UNAVAILABLE", "Supervisor process creation identity could not be read.")
    return {"pid": os.getpid(), "creation_filetime": (created.high << 32) | created.low}


def _working_set(process_handle: Any) -> int | None:
    if os.name != "nt":
        try:
            status = Path(f"/proc/{int(process_handle)}/status").read_text(encoding="ascii")
            for line in status.splitlines():
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            return None
        return None
    try:
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        counter = Counters(); counter.cb = ctypes.sizeof(counter)
        psapi = ctypes.WinDLL("psapi", use_last_error=True); fn = psapi.GetProcessMemoryInfo
        fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]; fn.restype = wintypes.BOOL
        return int(counter.WorkingSetSize) if fn(process_handle, ctypes.byref(counter), counter.cb) else None
    except (AttributeError, OSError, ImportError):
        return None


def _posix_process_identity(pid: int) -> dict[str, Any] | None:
    """Linux process identity bound to boot, PID reuse, session and cgroup."""
    if os.name == "nt":
        return None
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="ascii")
        # comm is parenthesized and may itself contain spaces or parentheses.
        close = raw.rfind(")")
        fields_after_comm = raw[close + 2:].split()
        ppid = int(fields_after_comm[1])
        process_group = int(fields_after_comm[2])
        session = int(fields_after_comm[3])
        start_ticks = int(fields_after_comm[19])  # proc stat field 22
        executable = os.readlink(f"/proc/{pid}/exe")
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
        cgroups = tuple(sorted(Path(f"/proc/{pid}/cgroup").read_text(encoding="ascii").splitlines()))
        pid_namespace = os.stat(f"/proc/{pid}/ns/pid").st_ino
        if not cgroups or not boot_id or pid_namespace <= 0:
            return None
        return {"pid": pid, "start_ticks": start_ticks, "boot_id": boot_id,
                "ppid": ppid, "process_group": process_group, "session": session,
                "cgroups": cgroups, "pid_namespace": pid_namespace,
                "executable": executable}
    except (OSError, ValueError, IndexError):
        return None


def _tree_size_bounded(root: Path, limit: int) -> tuple[int, bool]:
    """Bounded, no-follow candidate-size sample; second value signals redirection."""
    if not root.exists():
        return 0, False
    total = 0
    stack = [root]
    visited = 0
    while stack:
        current = stack.pop()
        try:
            entries = list(os.scandir(current))
        except OSError:
            return total, True
        for entry in entries:
            visited += 1
            if visited > 200000:
                return limit + 1, True
            try:
                if entry.is_symlink():
                    return total, True
                if entry.is_dir(follow_symlinks=False):
                    stack.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=False):
                    total += entry.stat(follow_symlinks=False).st_size
            except OSError:
                return total, True
            if total > limit:
                return total, False
    return total, False


def _controlled_environment(repo: Path) -> dict[str, str]:
    allowed = ({"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "LOCALAPPDATA", "APPDATA", "COMSPEC", "PATHEXT", "PROCESSOR_ARCHITECTURE"}
               if os.name == "nt" else {"PATH", "HOME", "TMPDIR", "TMP", "TEMP", "LANG", "LC_ALL", "LC_CTYPE", "VIRTUAL_ENV", "LD_LIBRARY_PATH"})
    env = {k: v for k, v in os.environ.items() if k.upper() in allowed}
    env.update({"PYTHONPATH": os.pathsep.join((str(repo / "src"), str(repo))), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "GIT_TERMINAL_PROMPT": "0", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"})
    return env


def _write_event(path: Path, payload: dict[str, Any], max_bytes: int) -> bool:
    encoded = (json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if path.exists() and path.stat().st_size + len(encoded) > max_bytes:
            return False
        with path.open("ab") as stream:
            stream.write(encoded); stream.flush(); os.fsync(stream.fileno())
        return True
    except OSError:
        return False


def _worker_entry(request_path: Path, bootstrap_path: Path, start_path: Path) -> int:
    """Child-only entry; waits for parent ownership assignment before work."""
    execution_parent = request_path.absolute().resolve(strict=False).parent.parent
    ledger = managed_worker_ledger(execution_parent.parent) if execution_parent.name == "executions" else None
    authority = None
    if ledger is not None:
        try:
            bootstrap_authority = _read_json(bootstrap_path).get("isolated_authority")
            if bootstrap_authority is None:
                require_legacy_ledger(ledger)
            else:
                authority = child_qualification(ledger, execution_parent.parent, bootstrap_authority)
        except (OSError, ValueError, KeyError, AttributeError, sqlite3.Error, WorkerError):
            return 79
    bootstrap = _read_json(bootstrap_path)
    if authority is None and bootstrap.get("isolated_authority") is not None:
        return 79
    request_raw = _read_json(request_path)
    request = TrainingWorkerRequest.from_dict(request_raw)
    worker_id = request.worker_execution_id
    if (bootstrap.get("schema_version") != BOOTSTRAP_SCHEMA or bootstrap.get("worker_execution_id") != worker_id
            or bootstrap.get("request_fingerprint") != request.request_fingerprint):
        raise WorkerError("BOOTSTRAP_MISMATCH", "Trusted worker bootstrap identity does not match request.")
    execution_dir = Path(bootstrap["execution_dir"]).resolve(strict=True)
    if request_path.resolve(strict=True).parent != execution_dir or bootstrap_path.resolve(strict=True).parent != execution_dir:
        raise WorkerError("UNSAFE_WORKER_STORAGE", "Worker records are outside the owned execution directory.")
    deadline = time.monotonic() + float(bootstrap["startup_timeout_seconds"])
    while not start_path.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    if not start_path.exists():
        return 78
    start = _read_json(start_path)
    if start.get("worker_execution_id") != worker_id or start.get("request_fingerprint") != request.request_fingerprint:
        return 78
    mutex_name = bootstrap["mutex_name"]
    try:
        lock = _NamespaceLock.create(mutex_name)
    except (OSError, WorkerError):
        return 78
    event_path = execution_dir / "events.jsonl"
    sequence = 0
    def emit(event_type: str, **data: Any) -> bool:
        nonlocal sequence
        sequence += 1
        return _write_event(event_path, {"schema_version": "inspectra-training-worker-event-v1", "worker_execution_id": worker_id, "sequence": sequence, "event_type": event_type, "timestamp_utc": _utc(), **data}, int(bootstrap["maximum_event_bytes"]))
    try:
        emit("ready_for_lock")
        if not lock.acquire(float(bootstrap["startup_timeout_seconds"])):
            emit("lock_acquisition_failed")
            return 78
        if ledger is not None:
            try:
                if authority is None:
                    require_legacy_ledger(ledger)
                elif authority != child_qualification(ledger, execution_parent.parent, bootstrap_authority):
                    return 79
            except (OSError, ValueError, KeyError, sqlite3.Error):
                return 79
        emit("mutex_acquired")
        supervisor_identity = _read_json(execution_dir / "execution_state.json").get("supervisor_identity")
        if _identity_is_alive(supervisor_identity) is not True:
            emit("supervisor_ownership_lost")
            return 78
        emit("worker_started", child_pid=os.getpid(), request_fingerprint=request.request_fingerprint)
        candidate_root = Path(bootstrap["candidate_root"]).resolve(strict=False)
        managed_root = Path(bootstrap["managed_root"]).resolve(strict=True)
        cache = Path(bootstrap["torch_hub_cache"]).resolve(strict=True)
        protected = tuple(Path(p).resolve(strict=True) for p in bootstrap["protected_roots"])
        policy = TrainingResourcePolicy(
            min_available_memory_bytes=int(bootstrap["minimum_available_memory_bytes"]),
            min_free_disk_bytes=int(bootstrap["minimum_free_disk_bytes"]),
            cpu_threads=int(bootstrap["cpu_threads"]),
        )
        config = OrchestrationConfig(managed_root, candidate_root, cache, protected, resource_policy=policy, validation_config=DatasetValidationConfig(), offline=True)
        stop_path = execution_dir / "stop.request"
        orchestrator = TrainingOrchestrator(config)
        # Re-read currentness inside the child before any encoder initialization.
        # The orchestrator repeats this gate again immediately before preparation.
        _, gate = orchestrator._gate(TrainingRequest(request.import_id, request.validation_id, request.training_config), managed_root)
        if (gate["import_content_fingerprint"] != request.expected_import_content_fingerprint
                or gate["import_manifest_sha256"] != request.expected_import_manifest_sha256
                or gate["dataset_spec_fingerprint"] != request.expected_dataset_spec_fingerprint
                or gate["policy_identity"] != request.expected_validation_policy_identity):
            raise WorkerError("VALIDATION_IDENTITY_CHANGED", "Child currentness gate differs from the immutable submitted request.")
        def stage_callback(evt: TrainingStageEvent) -> None:
            emit("stage", orchestrator_execution_id=evt.execution_id, stage=evt.stage.value, status=evt.status, timestamp_utc=evt.timestamp_utc, elapsed_seconds=evt.elapsed_seconds, processed_items=evt.processed_items, total_items=evt.total_items, message=(evt.message or "")[:512], failure_code=evt.failure_code)
        def authority_is_current() -> bool:
            if authority is not None and authority.get("purpose") == "production":
                try:
                    child_qualification(ledger, execution_parent.parent, bootstrap_authority)
                except (ValueError, OSError, KeyError, sqlite3.Error):
                    return False
            return True
        def stop_requested() -> bool:
            return (stop_path.exists() or _identity_is_alive(supervisor_identity) is not True
                    or not authority_is_current())
        authority_options = {} if authority is None else {"isolated_authority": authority}
        result = orchestrator.execute(
            TrainingRequest(request.import_id, request.validation_id, request.training_config),
            event_callback=stage_callback, stop_requested=stop_requested, **authority_options,
        )
        # A completed candidate remains staged evidence if the fence was
        # withdrawn during publication. It cannot receive a success receipt.
        if not authority_is_current():
            return 79
        candidate = None
        if result.status == "passed" and result.candidate_relative_path:
            candidate = result.candidate_relative_path
        result_payload = {"schema_version": RESULT_SCHEMA, "worker_execution_id": worker_id, "request_fingerprint": request.request_fingerprint, "import_id": request.import_id, "validation_id": request.validation_id, "expected_import_content_fingerprint": request.expected_import_content_fingerprint, "expected_dataset_spec_fingerprint": request.expected_dataset_spec_fingerprint, "orchestrator_result": result.to_dict(), "candidate_relative_path": candidate, "written_at_utc": _utc()}
        _write_json_exclusive(execution_dir / "result.json", result_payload)
        emit("worker_result_written", orchestrator_execution_id=result.execution_id, orchestration_status=result.status, candidate_relative_path=candidate)
        return 0 if result.status == "passed" else 2
    finally:
        lock.close()


class WorkerSupervisor:
    """Own one Windows child process and return a handle before training ends."""
    def __init__(self, config: WorkerSupervisorConfig) -> None:
        self.config = config
        self._active: dict[str, TrainingWorkerHandle] = {}
        self._lock = threading.RLock()
        namespace = str(Path(config.worker_root).resolve(strict=False))
        if os.name == "nt": namespace = namespace.casefold()
        self._namespace_id = hashlib.sha256(namespace.encode()).hexdigest()[:24]

    @staticmethod
    def _validated_python_invocation(configured: Path) -> Path:
        invocation = Path(configured).expanduser().absolute()
        try:
            resolved = invocation.resolve(strict=True)
        except OSError as exc:
            raise WorkerError("INVALID_PYTHON_EXECUTABLE", "Configured worker interpreter is unavailable.") from exc
        name = resolved.name.casefold()
        valid_name = name in {"python.exe", "python"} if os.name == "nt" else (name == "python" or name.startswith("python3"))
        if not resolved.is_file() or not valid_name:
            raise WorkerError("INVALID_PYTHON_EXECUTABLE", "Configured worker interpreter is not a Python executable.")
        return invocation

    def _validate_roots(self) -> tuple[Path, Path, Path, Path, tuple[Path, ...]]:
        if os.name != "nt" and self.config.os_process_memory_limit_bytes is not None:
            raise WorkerError(
                "UNSUPPORTED_PROCESS_MEMORY_LIMIT",
                "OS-enforced per-process memory limits are unavailable for the POSIX worker backend.",
            )
        repo = Path(__file__).resolve().parents[2]
        worker = Path(self.config.worker_root).expanduser().absolute()
        managed = Path(self.config.managed_root).expanduser().absolute()
        cache = Path(self.config.torch_hub_cache).expanduser().absolute()
        # Validate the real executable target, but preserve the configured path
        # for invocation. A venv's bin/python is commonly a symlink: resolving it
        # before exec makes CPython choose base-prefix and lose venv packages.
        python = self._validated_python_invocation(Path(self.config.python_executable))
        protected = tuple(Path(x).expanduser().resolve(strict=True) for x in self.config.protected_roots)
        for root in (worker, managed, cache, *protected):
            current = root
            while not current.exists() and current.parent != current: current = current.parent
            if current.is_symlink() or (hasattr(os.path, "isjunction") and os.path.isjunction(current)):
                raise WorkerError("UNSAFE_STORAGE_REDIRECTION", "Worker storage path contains a symlink or junction.")
        resolved_worker = worker.resolve(strict=False)
        resolved_repo = repo.resolve()
        if resolved_worker.is_relative_to(resolved_repo) or resolved_repo.is_relative_to(resolved_worker):
            raise WorkerError("WORKER_STORAGE_IN_REPOSITORY", "Worker storage must be outside the Git worktree.")
        if managed.resolve(strict=True).is_relative_to(resolved_worker) or resolved_worker.is_relative_to(managed.resolve(strict=True)):
            raise WorkerError("WORKER_MANAGED_OVERLAP", "Worker and managed storage roots must be disjoint.")
        for protected_root in protected:
            if resolved_worker.is_relative_to(protected_root) or protected_root.is_relative_to(resolved_worker):
                raise WorkerError("WORKER_PROTECTED_OVERLAP", "Worker storage cannot overlap a protected root.")
        return worker, managed, cache, python, protected

    def _parent_gate(self, import_id: str, validation_id: str, training: TrainingConfig, managed: Path, candidate: Path, cache: Path, protected: tuple[Path, ...]) -> dict[str, Any]:
        local = TrainingOrchestrator(OrchestrationConfig(managed, candidate, cache, protected, resource_policy=TrainingResourcePolicy(cpu_threads=self.config.cpu_threads)))
        spec, gate = local._gate(TrainingRequest(import_id, validation_id, training), managed)
        if gate["dataset_spec_fingerprint"] != spec.content_fingerprint:
            raise WorkerError("PARENT_VALIDATION_IDENTITY_MISMATCH", "Parent validation identity is inconsistent.")
        return gate

    def _assert_namespace_reconciled(self, worker_root: Path) -> None:
        executions = worker_root / "executions"
        if not executions.exists():
            return
        unresolved: list[str] = []
        for directory in executions.iterdir():
            if not directory.is_dir():
                unresolved.append(directory.name)
                continue
            state_path = directory / "execution_state.json"
            if not state_path.is_file():
                # An execution directory without durable state cannot be
                # classified as abandoned staging or as a completed run.
                unresolved.append(directory.name)
                continue
            try:
                state = _read_json(state_path)
            except WorkerError:
                unresolved.append(directory.name)
                continue
            if state.get("namespace_id") != self._namespace_id or state.get("state") not in _ACTIVE_STATES:
                continue
            alive = _identity_is_alive(state.get("process_identity"))
            if alive is True:
                raise WorkerError("WORKER_BUSY", "A previous worker process is still alive in this namespace.")
            supervisor_alive = _identity_is_alive(state.get("supervisor_identity"))
            if supervisor_alive is True:
                raise WorkerError("WORKER_BUSY", "The prior supervisor is still reconciling its child process.")
            # Dead or unobservable processes do not authorize a retry. Preserve the
            # execution for explicit reconciliation rather than risk duplicate work.
            state["state"] = "UNRESOLVED"
            state["error"] = {"code": "ORPHAN_RECONCILIATION_REQUIRED", "message": "Prior worker process is no longer verifiably supervised; candidate and staging evidence require reconciliation."}
            state["updated_at_utc"] = _utc()
            _atomic_json(state_path, state)
            unresolved.append(directory.name)
        if unresolved:
            raise WorkerError("UNRESOLVED_PREVIOUS_EXECUTION", "An earlier worker execution is unresolved; no new worker was launched.")

    @worker_mutation
    def launch(self, import_id: str, validation_id: str, training_config: TrainingConfig | None = None, *, worker_execution_id: str | None = None, job_request_fingerprint: str | None = None) -> "TrainingWorkerHandle":
        training = training_config or TrainingConfig(batch_size=2)
        worker_root, managed, cache, python, protected = self._validate_roots()
        worker_root.mkdir(parents=True, exist_ok=True)
        if not worker_root.is_dir(): raise WorkerError("INVALID_WORKER_ROOT", "Worker storage root is not a directory.")
        memory = _system_memory()
        if memory["available_physical_bytes"] < self.config.minimum_available_memory_bytes:
            raise WorkerError("INSUFFICIENT_MEMORY", "Available physical memory is below the supervisor launch threshold.")
        candidate_parent = worker_root / "candidates"
        candidate_parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(candidate_parent).free < self.config.minimum_free_disk_bytes:
            raise WorkerError("INSUFFICIENT_DISK", "Free disk space is below the supervisor launch threshold.")
        worker_id = worker_execution_id or uuid.uuid4().hex
        _safe_id(worker_id, "worker execution ID")
        candidate = worker_root / "candidates" / worker_id
        gate = self._parent_gate(import_id, validation_id, training, managed, candidate, cache, protected)
        payload = {
            "schema_version": REQUEST_SCHEMA, "worker_execution_id": worker_id,
            "import_id": import_id, "validation_id": validation_id,
            "expected_import_content_fingerprint": gate["import_content_fingerprint"],
            "expected_import_manifest_sha256": gate["import_manifest_sha256"],
            "expected_dataset_spec_fingerprint": gate["dataset_spec_fingerprint"],
            "expected_validation_policy_identity": gate["policy_identity"],
            "training_config": _training_config_dict(training), "trusted_authorization": "local_operator", "deployment_authorized": False,
        }
        fingerprint = _fingerprint(payload)
        request = TrainingWorkerRequest.from_dict(payload | {"request_fingerprint": fingerprint})
        namespace_mutex = _mutex_name(worker_root)
        mutex = _NamespaceLock.create(namespace_mutex)
        acquired = mutex.acquire(0)
        if not acquired:
            mutex.close()
            raise WorkerError("WORKER_BUSY", "Another worker owns this trusted worker namespace.")
        try:
            intent_root = worker_root / "launch-intents"
            intent_root.mkdir(parents=True, exist_ok=True)
            if (intent_root.is_symlink() or (hasattr(os.path, "isjunction") and os.path.isjunction(intent_root))
                    or not intent_root.resolve(strict=True).is_relative_to(worker_root)):
                raise WorkerError("UNSAFE_WORKER_STORAGE", "Launch evidence storage is redirected.")
            intent_path = intent_root / f"{worker_id}.json"
            intent = {"schema": "inspectra-worker-launch-intent-v1", "worker_execution_id": worker_id,
                      "request_fingerprint": fingerprint, "namespace_id": self._namespace_id,
                      "job_request_fingerprint": job_request_fingerprint,
                      "phase": "NAMESPACE_CHECK_PENDING", "created_at_utc": _utc()}
            _write_json_exclusive(intent_path, intent)
            try:
                self._assert_namespace_reconciled(worker_root)
            except WorkerError as exc:
                intent.update({"phase": "NAMESPACE_REJECTED", "rejection_code": exc.code,
                               "updated_at_utc": _utc()})
                _atomic_json(intent_path, intent)
                raise
        except Exception:
            mutex.close()
            raise
        execution_dir = worker_root / "executions" / worker_id
        request_path = execution_dir / "request.json"
        bootstrap_path = execution_dir / "bootstrap.json"
        start_path = execution_dir / "start.json"
        state_path = execution_dir / "execution_state.json"
        job: _WindowsJob | _PosixProcessGroup | None = None
        process: subprocess.Popen[Any] | None = None
        state: dict[str, Any] | None = None
        try:
            # Keep every operation after mutex acquisition inside this cleanup
            # boundary. A disk or permission failure while preparing the child
            # must not strand the namespace lock in the supervisor process.
            execution_dir.mkdir(parents=True, exist_ok=False)
            _write_json_exclusive(request_path, request.to_dict())
            bootstrap = {
                "schema_version": BOOTSTRAP_SCHEMA, "worker_execution_id": worker_id, "request_fingerprint": fingerprint,
                "execution_dir": str(execution_dir.resolve()), "managed_root": str(managed.resolve(strict=True)),
                "candidate_root": str(candidate), "torch_hub_cache": str(cache.resolve(strict=True)),
                "protected_roots": [str(x) for x in protected], "mutex_name": namespace_mutex,
                "startup_timeout_seconds": self.config.startup_timeout_seconds,
                "minimum_available_memory_bytes": self.config.minimum_available_memory_bytes,
                "minimum_free_disk_bytes": self.config.minimum_free_disk_bytes, "maximum_event_bytes": self.config.maximum_event_bytes,
                "cpu_threads": self.config.cpu_threads,
            }
            grant = qualification_grant()
            if grant is not None:
                bootstrap["isolated_authority"] = grant["child"]
            _write_json_exclusive(bootstrap_path, bootstrap)
            state = {"schema_version": STATE_SCHEMA, "worker_execution_id": worker_id, "request_fingerprint": fingerprint, "namespace_id": self._namespace_id, "state": "STARTING", "launch_phase": "PREPARED", "started_at_utc": _utc(), "updated_at_utc": _utc(), "supervisor_identity": _current_process_identity(), "process_identity": None, "latest_stage": None, "child_exit_code": None, "candidate": None, "error": None, "resource_summary": {"samples": 0, "max_working_set_bytes_observed": None, "monitoring_enforced_memory_ceiling": self.config.maximum_observed_working_set_bytes is not None, "os_memory_limit_enforced": self.config.os_process_memory_limit_bytes is not None}}
            _atomic_json(state_path, state)
            if os.name == "nt":
                job = _WindowsJob(self.config.os_process_memory_limit_bytes)
            argv = [str(python), "-m", "mvtec_system.training_worker", "--request", str(request_path), "--bootstrap", str(bootstrap_path), "--start", str(start_path)]
            state["launch_phase"] = "SPAWN_REQUESTED"; state["updated_at_utc"] = _utc(); _atomic_json(state_path, state)
            process = self._spawn(
                argv, repo=Path(__file__).resolve().parents[2],
                env=_controlled_environment(Path(__file__).resolve().parents[2]),
                diagnostic_path=execution_dir / "worker.log",
                maximum_diagnostic_bytes=self.config.maximum_diagnostic_bytes,
            )
            identity = _process_identity(process) | {"worker_execution_id": worker_id}
            state["launch_phase"] = "SPAWNED"
            if os.name == "nt":
                assert isinstance(job, _WindowsJob)
                job.assign(process._handle)
            else:
                job = _PosixProcessGroup(process, identity)
            state["process_identity"] = identity; state["updated_at_utc"] = _utc(); _atomic_json(state_path, state)
            _atomic_json(start_path, {"worker_execution_id": worker_id, "request_fingerprint": fingerprint, "ownership_backend": "windows_job_object" if os.name == "nt" else "posix_session", "started_at_utc": _utc()})
            handle = TrainingWorkerHandle(self, request, execution_dir, candidate, process, job, mutex, identity)
            # Parent keeps the mutex until the child signals that it is waiting for it.
            startup_deadline = time.monotonic() + self.config.startup_timeout_seconds
            while time.monotonic() < startup_deadline:
                events = handle.read_events()
                if any(x.get("event_type") == "ready_for_lock" for x in events):
                    if not mutex.release(): raise WorkerError("WORKER_LOCK_RELEASE_FAILED", "Parent could not transfer the namespace lock to the child.")
                    acquired = False
                if any(x.get("event_type") == "worker_started" for x in events):
                    state["state"] = "RUNNING"; state["updated_at_utc"] = _utc(); _atomic_json(state_path, state)
                    with self._lock: self._active[worker_id] = handle
                    return handle
                if process.poll() is not None: break
                time.sleep(min(0.05, self.config.monitor_interval_seconds))
            assert job is not None
            exited_before_handshake = process.poll() is not None
            self._terminate_owned(handle=None, process=process, job=job)
            diagnostic_status = self._join_worker_diagnostics(process)
            failure_kind = "child_exited_before_handshake" if exited_before_handshake else "ownership_handshake_timeout"
            failure_message = (
                f"Worker exited before its ownership handshake (exit code {process.returncode})."
                if exited_before_handshake else
                "Worker did not complete its ownership handshake before the startup deadline."
            )
            state["startup_failure_kind"] = failure_kind
            if diagnostic_status is not None:
                state["diagnostic_status"] = diagnostic_status
            state["state"] = "FAILED"; state["child_exit_code"] = process.returncode; state["error"] = {"code": "STARTUP_HANDSHAKE_FAILED", "message": failure_message}; state["updated_at_utc"] = _utc(); _atomic_json(state_path, state)
            raise WorkerError("STARTUP_HANDSHAKE_FAILED", failure_message)
        except Exception as exc:
            if process is not None and process.poll() is None:
                try:
                    # Before a successful Job Object assignment the child is still
                    # waiting for its ownership/start record and has not trained.
                    process.terminate()
                    process.wait(timeout=5)
                except (OSError, subprocess.TimeoutExpired):
                    try:
                        process.kill()
                        process.wait(timeout=10)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
            diagnostic_status = None if process is None else self._join_worker_diagnostics(process)
            if state is not None and state_path.exists():
                try:
                    state["state"] = ("UNRESOLVED" if process is None and state.get("launch_phase") == "SPAWN_REQUESTED" else "FAILED")
                    state["child_exit_code"] = None if process is None else process.poll()
                    if diagnostic_status is not None:
                        state["diagnostic_status"] = diagnostic_status
                    error_code = ("LAUNCH_OUTCOME_UNRESOLVED" if state["state"] == "UNRESOLVED"
                                  else getattr(exc, "code", "WORKER_LAUNCH_FAILED"))
                    error_message = ("Subprocess creation crossed the durable launch boundary; process outcome requires reconciliation."
                                     if state["state"] == "UNRESOLVED"
                                     else getattr(exc, "message", "Worker process could not be safely launched.")[:512])
                    state["error"] = {"code": error_code, "message": error_message}
                    state["updated_at_utc"] = _utc(); _atomic_json(state_path, state)
                except OSError: pass
            mutex.close()
            if job is not None: job.close()
            raise

    @staticmethod
    def _join_worker_diagnostics(process: subprocess.Popen[Any]) -> str | None:
        thread = getattr(process, "_inspectra_diagnostic_thread", None)
        if thread is not None:
            thread.join(timeout=5)
            if thread.is_alive():
                return "DIAGNOSTIC_DRAIN_INCOMPLETE"
        return getattr(process, "_inspectra_diagnostic_status", None)

    def _spawn(self, argv: list[str], *, repo: Path, env: dict[str, str],
               diagnostic_path: Path | None = None, maximum_diagnostic_bytes: int | None = None) -> subprocess.Popen[Any]:
        kwargs: dict[str, Any] = {"cwd": str(repo), "env": env, "stdin": subprocess.DEVNULL,
                                  "stdout": subprocess.PIPE if diagnostic_path is not None else subprocess.DEVNULL,
                                  "stderr": subprocess.STDOUT if diagnostic_path is not None else subprocess.DEVNULL,
                                  "shell": False, "close_fds": True, "bufsize": 0}
        if os.name == "nt": kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else: kwargs["start_new_session"] = True
        if (grant := qualification_grant()) is not None:
            kwargs["pass_fds"] = (grant["child"]["fd"],)
            if grant["child"]["purpose"] == "production":
                kwargs["env"] = env | {"INSPECTRA_DEPLOYMENT_MODE": "protected_cloud"}
        process = subprocess.Popen(argv, **kwargs)
        if diagnostic_path is not None:
            maximum = 64 * 1024 if maximum_diagnostic_bytes is None else maximum_diagnostic_bytes
            if type(maximum) is not int or maximum <= 0:
                process.kill(); process.wait(timeout=5)
                raise WorkerError("INVALID_DIAGNOSTIC_BOUND", "Worker diagnostic byte bound is invalid.")
            thread = threading.Thread(target=_drain_worker_output, args=(process, diagnostic_path, maximum),
                                      name="inspectra-worker-diagnostics", daemon=True)
            process._inspectra_diagnostic_thread = thread
            thread.start()
        return process

    @staticmethod
    def _terminate_owned(handle: "TrainingWorkerHandle | None", process: subprocess.Popen[Any], job: _WindowsJob | _PosixProcessGroup) -> None:
        if process.poll() is None:
            job.terminate(137)
            try: process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)

    def inspect(self, worker_execution_id: str) -> WorkerExecutionReceipt:
        _safe_id(worker_execution_id, "worker execution ID")
        root = Path(self.config.worker_root).resolve(strict=True)
        directory = root / "executions" / worker_execution_id
        if directory.is_symlink() or (hasattr(os.path, "isjunction") and os.path.isjunction(directory)) or not directory.resolve(strict=True).is_relative_to(root):
            raise WorkerError("UNSAFE_WORKER_STORAGE", "Worker execution storage is redirected or escapes its namespace.")
        state = _read_json(directory / "execution_state.json")
        if state.get("worker_execution_id") != worker_execution_id or state.get("namespace_id") != self._namespace_id:
            raise WorkerError("EXECUTION_IDENTITY_MISMATCH", "Stored worker state does not belong to this namespace.")
        return self._receipt_from_state(directory, state)

    def verified_prelaunch_rejection(self, worker_execution_id: str, job_request_fingerprint: str) -> str | None:
        """Return a namespace rejection code only from locked, identity-bound evidence."""
        _safe_id(worker_execution_id, "worker execution ID")
        root = Path(self.config.worker_root).expanduser().resolve(strict=True)
        mutex = _NamespaceLock.create(_mutex_name(root))
        try:
            if not mutex.acquire(0):
                raise WorkerError("WORKER_BUSY", "Another supervisor or worker still owns this namespace.")
            intent_root = root / "launch-intents"
            if intent_root.is_symlink() or (hasattr(os.path, "isjunction") and os.path.isjunction(intent_root)):
                raise WorkerError("UNSAFE_WORKER_STORAGE", "Launch evidence storage is redirected.")
            if not intent_root.exists():
                return None
            if not intent_root.resolve(strict=True).is_relative_to(root):
                raise WorkerError("UNSAFE_WORKER_STORAGE", "Launch evidence storage escapes worker storage.")
            path = intent_root / f"{worker_execution_id}.json"
            if path.is_symlink() or (hasattr(os.path, "isjunction") and os.path.isjunction(path)):
                raise WorkerError("UNSAFE_WORKER_STORAGE", "Launch evidence is redirected.")
            if not path.is_file():
                return None
            record = _read_json(path)
            if (record.get("schema") != "inspectra-worker-launch-intent-v1"
                    or record.get("worker_execution_id") != worker_execution_id
                    or record.get("job_request_fingerprint") != job_request_fingerprint
                    or record.get("namespace_id") != self._namespace_id):
                raise WorkerError("LAUNCH_EVIDENCE_IDENTITY_MISMATCH", "Launch evidence does not match the immutable attempt identity.")
            if record.get("phase") != "NAMESPACE_REJECTED":
                return None
            executions = root / "executions" / worker_execution_id
            if executions.exists():
                raise WorkerError("LAUNCH_EVIDENCE_CONFLICT", "Rejected launch also has execution evidence.")
            candidate_parent = root / "candidates"
            candidate_root = candidate_parent / worker_execution_id
            try:
                if (candidate_parent.is_symlink() or candidate_root.is_symlink()
                        or (hasattr(os.path, "isjunction") and
                            (os.path.isjunction(candidate_parent) or os.path.isjunction(candidate_root)))):
                    raise WorkerError("UNSAFE_CANDIDATE_REFERENCE", "Candidate storage is redirected.")
                parent_metadata = candidate_parent.lstat()
                if not stat.S_ISDIR(parent_metadata.st_mode):
                    raise WorkerError("UNSAFE_CANDIDATE_REFERENCE", "Candidate parent is not a directory.")
                if not candidate_parent.resolve(strict=True).is_relative_to(root):
                    raise WorkerError("UNSAFE_CANDIDATE_REFERENCE", "Candidate parent escapes worker storage.")
            except WorkerError:
                raise
            except OSError as exc:
                raise WorkerError("CANDIDATE_EVIDENCE_UNAVAILABLE", "Candidate parent could not be safely inspected.") from exc
            try:
                candidate_root.lstat()
            except FileNotFoundError:
                pass
            except OSError as exc:
                raise WorkerError("CANDIDATE_EVIDENCE_UNAVAILABLE", "Candidate evidence could not be safely inspected.") from exc
            else:
                raise WorkerError("LAUNCH_EVIDENCE_CONFLICT", "Rejected launch has unavailable or conflicting candidate evidence.")
            code = record.get("rejection_code")
            return code if isinstance(code, str) and 0 < len(code) <= 96 else None
        finally:
            mutex.close()

    @worker_mutation
    def reconcile(self, worker_execution_id: str) -> WorkerExecutionReceipt:
        """Safely reconcile one stopped execution while holding its namespace lock.

        This is worker-level recovery only. It never retries training, deletes
        staging, grants deployment authorization, or invents a child exit code.
        """
        _safe_id(worker_execution_id, "worker execution ID")
        worker_root = Path(self.config.worker_root).expanduser().resolve(strict=True)
        executions = worker_root / "executions"
        if not executions.is_dir() or executions.is_symlink() or (hasattr(os.path, "isjunction") and os.path.isjunction(executions)):
            raise WorkerError("UNSAFE_WORKER_STORAGE", "Worker execution storage is missing or redirected.")
        directory = _execution_directory(worker_root, worker_execution_id)
        mutex = _NamespaceLock.create(_mutex_name(worker_root))
        try:
            if not mutex.acquire(0):
                raise WorkerError("WORKER_BUSY", "Another supervisor or worker still owns this namespace.")
            state_path = directory / "execution_state.json"
            request_path = directory / "request.json"
            if not state_path.is_file() or not request_path.is_file():
                raise WorkerError("EXECUTION_RECORD_MISSING", "Execution state or immutable request is missing; recovery remains unresolved.")
            for record_path in (state_path, request_path):
                if record_path.is_symlink() or (hasattr(os.path, "isjunction") and os.path.isjunction(record_path)):
                    raise WorkerError("UNSAFE_WORKER_STORAGE", "Execution records cannot be redirected outside worker storage.")
            state = _read_json(state_path)
            if state.get("schema_version") != STATE_SCHEMA or state.get("worker_execution_id") != worker_execution_id or state.get("namespace_id") != self._namespace_id:
                raise WorkerError("EXECUTION_IDENTITY_MISMATCH", "Stored worker state does not match this execution namespace.")
            request = TrainingWorkerRequest.from_dict(_read_json(request_path, maximum=4 * 1024 * 1024))
            if request.worker_execution_id != worker_execution_id or state.get("request_fingerprint") != request.request_fingerprint:
                raise WorkerError("REQUEST_STATE_MISMATCH", "Stored request and execution state do not agree.")
            child_alive = _identity_is_alive(state.get("process_identity"))
            supervisor_alive = _identity_is_alive(state.get("supervisor_identity"))
            owned_terminal = (
                qualification_grant() is not None
                and qualification_grant()["child"]["purpose"] == "production"
                and supervisor_alive is True and state["supervisor_identity"].get("pid") == os.getpid()
                and child_alive is False and state.get("state") == "SUCCEEDED"
                and state.get("child_exit_code") == 0
            )
            if child_alive is True or (supervisor_alive is True and not owned_terminal):
                raise WorkerError("WORKER_BUSY", "A recorded worker or supervisor process is still alive.")
            if (state.get("launch_phase") == "PREPARED"
                    and state.get("process_identity") is None
                    and child_alive is None
                    and supervisor_alive is False):
                result_path = directory / "result.json"
                candidate_root = worker_root / "candidates" / worker_execution_id
                if result_path.exists() or candidate_root.exists():
                    raise WorkerError("LAUNCH_EVIDENCE_CONFLICT", "Pre-launch evidence conflicts with result or candidate output.")
                state.update({"state": "FAILED", "candidate": None,
                              "error": {"code": "PROVEN_PRELAUNCH_REJECTION", "message": "Durable launch phase proves subprocess creation was not entered."},
                              "recovery_basis": "immutable_execution_identity_and_pre_spawn_phase",
                              "updated_at_utc": _utc()})
                _atomic_json(state_path, state)
                return self._receipt_from_state(directory, state)
            if child_alive is None or supervisor_alive is None:
                if state.get("state") != "UNRESOLVED":
                    state.update({"state": "UNRESOLVED", "error": {"code": "PROCESS_OWNERSHIP_UNRESOLVED", "message": "Worker or supervisor process identity could not be conclusively checked."}, "updated_at_utc": _utc()})
                    _atomic_json(state_path, state)
                return self._receipt_from_state(directory, state)

            old_state = state.get("state")
            if old_state not in _ACTIVE_STATES | {"SUCCEEDED", "FAILED", "TIMED_OUT", "INTERRUPTED"}:
                raise WorkerError("INVALID_EXECUTION_STATE", "Stored execution state is not a recognized worker state.")
            result_path = directory / "result.json"
            if result_path.is_symlink() or (hasattr(os.path, "isjunction") and os.path.isjunction(result_path)):
                raise WorkerError("UNSAFE_WORKER_STORAGE", "Worker result cannot be redirected outside worker storage.")
            try:
                result = _read_json(result_path, maximum=self.config.maximum_diagnostic_bytes * 16) if result_path.is_file() else None
            except WorkerError as exc:
                state.update({"state": "UNRESOLVED", "error": {"code": exc.code, "message": "Stored worker result could not be validated; evidence was retained."}, "updated_at_utc": _utc()})
                _atomic_json(state_path, state)
                raise
            if result is not None and (
                result.get("schema_version") != RESULT_SCHEMA
                or result.get("worker_execution_id") != worker_execution_id
                or result.get("request_fingerprint") != request.request_fingerprint
                or result.get("import_id") != request.import_id
                or result.get("validation_id") != request.validation_id
                or result.get("expected_import_content_fingerprint") != request.expected_import_content_fingerprint
                or result.get("expected_dataset_spec_fingerprint") != request.expected_dataset_spec_fingerprint
            ):
                state.update({"state": "UNRESOLVED", "error": {"code": "RESULT_IDENTITY_MISMATCH", "message": "Durable worker result does not match the immutable request."}, "updated_at_utc": _utc()})
                _atomic_json(state_path, state)
                return self._receipt_from_state(directory, state)

            candidate_root = worker_root / "candidates" / worker_execution_id
            try:
                candidate = _verify_candidate_for_request(request, candidate_root, result)
            except Exception as exc:
                # Verification libraries may raise their own typed exceptions
                # for checksum, schema, or payload failures. None may escape as
                # an implicit success or erase the candidate evidence.
                code = getattr(exc, "code", "CANDIDATE_EVIDENCE_INVALID")
                state.update({"state": "UNRESOLVED", "error": {"code": code, "message": "Candidate evidence failed validation; candidate files and prior references were retained."}, "updated_at_utc": _utc()})
                _atomic_json(state_path, state)
                return self._receipt_from_state(directory, state)
            orchestration = result.get("orchestrator_result") if result is not None else None
            orchestration_matches = isinstance(orchestration, dict) and (
                orchestration.get("status") == "passed"
                and orchestration.get("completion_state") == "complete"
                and orchestration.get("execution_id") == (candidate or {}).get("candidate_execution_id")
                and orchestration.get("import_id") == request.import_id
                and orchestration.get("validation_id") == request.validation_id
                and orchestration.get("dataset_spec_fingerprint") == request.expected_dataset_spec_fingerprint
            )
            if (old_state == "INTERRUPTED" and result is None and candidate is None
                    and isinstance(state.get("error"), dict)
                    and state["error"].get("code") == "OPERATOR_RECONCILED_INTERRUPTED"):
                return self._receipt_from_state(directory, state)
            if (candidate is not None and orchestration_matches and state.get("child_exit_code") == 0
                    and old_state in _ACTIVE_STATES | {"SUCCEEDED"}):
                stored_candidate = state.get("candidate")
                if stored_candidate is not None and not isinstance(stored_candidate, dict):
                    raise WorkerError("STATE_CANDIDATE_MISMATCH", "Stored candidate state is malformed.")
                if old_state == "SUCCEEDED" and stored_candidate is not None and (
                    stored_candidate.get("candidate_relative_path") != candidate.get("candidate_relative_path")
                    or stored_candidate.get("manifest_sha256") != candidate.get("manifest_sha256")
                ):
                    raise WorkerError("STATE_CANDIDATE_MISMATCH", "Successful state references a different candidate than the verified receipt.")
                if old_state != "SUCCEEDED":
                    state.update({"state": "SUCCEEDED", "candidate": candidate, "error": None, "recovered": True, "recovery_basis": "stopped_process_and_request_bound_candidate_receipt_with_independent_bundle_and_pair_verification", "historical_final_input_currentness": "verified_in_candidate_provenance", "current_input_identity_at_reconciliation": "not_rechecked; later use requires current validation", "updated_at_utc": _utc()})
                    # child_exit_code deliberately remains whatever was durably recorded;
                    # reconciliation does not infer or manufacture a zero exit code.
                    _atomic_json(state_path, state)
                return self._receipt_from_state(directory, state)

            if candidate is not None and orchestration_matches and type(state.get("child_exit_code")) is int and state.get("child_exit_code") != 0:
                state.update({"state": "FAILED", "candidate": None, "error": {"code": "CHILD_EXIT_STATUS_FAILED", "message": "A complete candidate receipt cannot override a failed child process exit status."}, "updated_at_utc": _utc()})
                _atomic_json(state_path, state)
                return self._receipt_from_state(directory, state)

            if old_state == "SUCCEEDED":
                state.update({"state": "UNRESOLVED", "candidate": None, "error": {"code": "SUCCESS_CANDIDATE_UNVERIFIED", "message": "A stored success claim lacks a request-bound, independently verified candidate."}, "updated_at_utc": _utc()})
                _atomic_json(state_path, state)
                return self._receipt_from_state(directory, state)

            if result is not None and isinstance(orchestration, dict) and orchestration.get("status") == "failed" and candidate is None:
                failure = orchestration.get("error")
                interrupted = isinstance(failure, dict) and failure.get("code") == "STOP_REQUESTED"
                terminal = "TIMED_OUT" if interrupted and state.get("stop_reason") == "execution_timeout" else ("INTERRUPTED" if interrupted else "FAILED")
                if old_state != terminal:
                    state.update({"state": terminal, "candidate": None, "error": failure or {"code": "CHILD_EXECUTION_FAILED", "message": "Worker reported a verified failed execution."}, "recovered": True, "recovery_basis": "request_bound_failed_or_cooperatively_interrupted_result_and_confirmed_process_exit", "updated_at_utc": _utc()})
                    _atomic_json(state_path, state)
                return self._receipt_from_state(directory, state)

            # A forced-stop marker is provisional: once both recorded process
            # identities are conclusively dead and the request-bound evidence
            # checks above find no result or completed candidate, downgrade it
            # to the explicit operator-reconciliation state. Keep all other
            # unresolved errors fail-closed for diagnosis.
            forced_stop_unresolved = (
                old_state == "UNRESOLVED"
                and isinstance(state.get("error"), dict)
                and state["error"].get("code") == "FORCED_TERMINATION_UNRESOLVED"
            )
            orphan_unresolved = (
                old_state == "UNRESOLVED"
                and isinstance(state.get("error"), dict)
                and state["error"].get("code") == "ORPHAN_RECONCILIATION_REQUIRED"
            )
            if old_state != "UNRESOLVED" or not state.get("error") or forced_stop_unresolved or orphan_unresolved:
                historical_error = state.get("historical_error")
                if orphan_unresolved and historical_error is None:
                    historical_error = state.get("error")
                state.update({"state": "UNRESOLVED", "candidate": None,
                              "historical_error": historical_error,
                              "error": {"code": "CANDIDATE_OR_RESULT_UNRESOLVED", "message": "Stopped execution lacks consistent result and candidate evidence; artifacts were retained."},
                              "updated_at_utc": _utc()})
                _atomic_json(state_path, state)
            return self._receipt_from_state(directory, state)
        finally:
            mutex.close()

    def resolve_interrupted(self, worker_execution_id: str) -> WorkerExecutionReceipt:
        """Explicitly close a stopped, result-less execution without claiming success.

        This operation is for an operator-requested reconciliation after the
        ordinary verifier has returned ``CANDIDATE_OR_RESULT_UNRESOLVED``.
        It requires both recorded owners to be conclusively dead, no result
        receipt, and no candidate completion receipt. Partial output is kept.
        """
        receipt = self.reconcile(worker_execution_id)
        if receipt.state != "UNRESOLVED" or not receipt.error or receipt.error.get("code") != "CANDIDATE_OR_RESULT_UNRESOLVED":
            raise WorkerError("INTERRUPTION_NOT_RESOLVABLE", "Execution does not meet the explicit interrupted-reconciliation contract.")
        worker_root = Path(self.config.worker_root).expanduser().resolve(strict=True)
        directory = _execution_directory(worker_root, worker_execution_id)
        mutex = _NamespaceLock.create(_mutex_name(worker_root))
        try:
            if not mutex.acquire(0):
                raise WorkerError("WORKER_BUSY", "Another supervisor or worker still owns this namespace.")
            state_path = directory / "execution_state.json"
            request_path = directory / "request.json"
            state = _read_json(state_path)
            request = TrainingWorkerRequest.from_dict(_read_json(request_path, maximum=4 * 1024 * 1024))
            if (request.worker_execution_id != worker_execution_id
                    or state.get("worker_execution_id") != worker_execution_id
                    or state.get("namespace_id") != self._namespace_id
                    or state.get("request_fingerprint") != request.request_fingerprint):
                raise WorkerError("REQUEST_STATE_MISMATCH", "Worker request and state are not consistently associated.")
            if _identity_is_alive(state.get("process_identity")) is not False or _identity_is_alive(state.get("supervisor_identity")) is not False:
                raise WorkerError("PROCESS_OWNERSHIP_UNRESOLVED", "Both worker and supervisor processes must be conclusively stopped.")
            result_path = directory / "result.json"
            if result_path.exists():
                raise WorkerError("RESULT_PRESENT", "An existing result must be verified normally; explicit interruption cannot override it.")
            candidate_root = worker_root / "candidates" / worker_execution_id
            candidates = candidate_root / "candidates"
            if (candidate_root.is_symlink() or candidates.is_symlink()
                    or (hasattr(os.path, "isjunction") and (os.path.isjunction(candidate_root) or os.path.isjunction(candidates)))):
                raise WorkerError("UNSAFE_CANDIDATE_REFERENCE", "Candidate output is redirected; explicit interruption is unsafe.")
            if candidate_root.exists() and not candidate_root.resolve(strict=True).is_relative_to((worker_root / "candidates").resolve(strict=True)):
                raise WorkerError("UNSAFE_CANDIDATE_REFERENCE", "Candidate output escapes its worker namespace.")
            if candidates.is_dir():
                for child in candidates.iterdir():
                    if child.is_symlink() or (hasattr(os.path, "isjunction") and os.path.isjunction(child)):
                        raise WorkerError("UNSAFE_CANDIDATE_REFERENCE", "Candidate output contains a redirection.")
                    if child.is_dir() and (child / "candidate_receipt.json").exists():
                        raise WorkerError("CANDIDATE_RECEIPT_PRESENT", "A candidate receipt requires normal independent verification.")
            state.update({"state": "INTERRUPTED", "candidate": None,
                          "error": {"code": "OPERATOR_RECONCILED_INTERRUPTED", "message": "Both recorded processes are stopped; no result or completed candidate receipt exists. Partial output was retained."},
                          "recovered": True,
                          "recovery_basis": "explicit_operator_reconciliation_after_confirmed_process_exit_without_result_or_candidate_receipt",
                          "updated_at_utc": _utc()})
            _atomic_json(state_path, state)
            return self._receipt_from_state(directory, state)
        finally:
            mutex.close()

    def _receipt_from_state(self, directory: Path, state: dict[str, Any]) -> WorkerExecutionReceipt:
        result = _read_json(directory / "result.json") if (directory / "result.json").exists() else None
        return WorkerExecutionReceipt(state["worker_execution_id"], state["state"], state["request_fingerprint"], state["started_at_utc"], state["updated_at_utc"], state.get("process_identity"), state.get("latest_stage"), state.get("child_exit_code"), state.get("candidate"), state.get("error"), state.get("resource_summary", {}), result)


def _verify_candidate_for_request(
    request: TrainingWorkerRequest,
    candidate_root: Path,
    result: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Independently verify a request-bound candidate without trusting state JSON."""
    rel = None
    if result is not None:
        if (
            result.get("schema_version") != RESULT_SCHEMA
            or result.get("worker_execution_id") != request.worker_execution_id
            or result.get("request_fingerprint") != request.request_fingerprint
            or result.get("import_id") != request.import_id
            or result.get("validation_id") != request.validation_id
            or result.get("expected_import_content_fingerprint") != request.expected_import_content_fingerprint
            or result.get("expected_dataset_spec_fingerprint") != request.expected_dataset_spec_fingerprint
        ):
            raise WorkerError("RESULT_IDENTITY_MISMATCH", "Worker result does not match the immutable request.")
        orchestration = result.get("orchestrator_result")
        if (
            not isinstance(orchestration, dict)
            or orchestration.get("status") != "passed"
            or orchestration.get("completion_state") != "complete"
            or orchestration.get("deployment_authorized") is not False
        ):
            return None
        rel = result.get("candidate_relative_path")
    else:
        candidates = candidate_root / "candidates"
        if candidates.is_dir():
            eligible = [p for p in candidates.iterdir() if p.is_dir() and (p / "candidate_receipt.json").is_file()]
            if len(eligible) == 1:
                rel = "candidates/" + eligible[0].name
            elif len(eligible) > 1:
                raise WorkerError("AMBIGUOUS_CANDIDATE_RECONCILIATION", "More than one candidate exists in this worker's isolated output root.")
    if not isinstance(rel, str):
        return None
    pp = PurePosixPath(rel)
    if pp.is_absolute() or ".." in pp.parts or len(pp.parts) != 2 or pp.parts[0] != "candidates":
        raise WorkerError("UNSAFE_CANDIDATE_REFERENCE", "Worker candidate path is invalid.")
    worker_root = candidate_root.parent.parent.resolve(strict=True)
    candidate_parent = candidate_root.parent
    if (
        candidate_parent.is_symlink()
        or candidate_root.is_symlink()
        or (hasattr(os.path, "isjunction") and (os.path.isjunction(candidate_parent) or os.path.isjunction(candidate_root)))
    ):
        raise WorkerError("UNSAFE_CANDIDATE_REFERENCE", "Candidate storage is redirected.")
    root = candidate_root.resolve(strict=True)
    if candidate_root.name != request.worker_execution_id or candidate_parent.name != "candidates" or not root.is_relative_to(worker_root):
        raise WorkerError("UNSAFE_CANDIDATE_REFERENCE", "Candidate root is outside this worker namespace.")
    raw_candidate = candidate_root / Path(*pp.parts)
    if raw_candidate.is_symlink() or (hasattr(os.path, "isjunction") and os.path.isjunction(raw_candidate)):
        raise WorkerError("UNSAFE_CANDIDATE_REFERENCE", "Candidate directory is redirected.")
    candidate = raw_candidate.resolve(strict=True)
    if not candidate.is_relative_to(root):
        raise WorkerError("UNSAFE_CANDIDATE_REFERENCE", "Candidate escaped its execution root.")
    receipt_path = candidate / "candidate_receipt.json"
    provenance_root = candidate / "provenance"
    provenance_path = provenance_root / "training_execution.json"
    exact = candidate / "exact_knn"
    patch = candidate / "raw_patchcore"
    redirected = (receipt_path, provenance_root, provenance_path, exact, patch)
    if any(p.is_symlink() or (hasattr(os.path, "isjunction") and os.path.isjunction(p)) for p in redirected):
        raise WorkerError("UNSAFE_CANDIDATE_REFERENCE", "Candidate evidence or bundle directory is redirected.")
    receipt = _read_json(receipt_path)
    provenance = _read_json(provenance_path, maximum=16 * 1024 * 1024)
    if (grant := qualification_grant()) is not None:
        expected_authority = {key: value for key, value in grant["child"].items() if key != "fd"}
        authority_field = "isolated_authority"
        alternate = "production_authority"
        if expected_authority["purpose"] == "production":
            authority_field, alternate = alternate, authority_field
            ticket = read_production_ticket(grant["database"], grant["worker_root"])
            if ticket["epoch"] != expected_authority["epoch"]:
                raise WorkerError("CANDIDATE_AUTHORITY_MISMATCH", "Production recovery authority changed.")
        if (provenance.get(authority_field) != expected_authority
                or receipt.get(authority_field) != expected_authority
                or alternate in provenance or alternate in receipt):
            raise WorkerError("CANDIDATE_AUTHORITY_MISMATCH", "Candidate provenance differs from the active handoff.")
    elif {"isolated_authority", "production_authority"}.intersection(provenance.keys() | receipt.keys()):
        raise WorkerError("CANDIDATE_AUTHORITY_MISMATCH", "Candidate requires its original execution authority.")
    expected_receipt = {
        "schema_version": "inspectra-training-candidate-v1",
        "execution_id": candidate.name,
        "status": "complete",
        "deployment_authorized": False,
        "import_id": request.import_id,
        "validation_id": request.validation_id,
        "dataset_spec_fingerprint": request.expected_dataset_spec_fingerprint,
        "import_content_fingerprint": request.expected_import_content_fingerprint,
    }
    if any(receipt.get(key) != value for key, value in expected_receipt.items()):
        raise WorkerError("CANDIDATE_RECEIPT_MISMATCH", "Candidate receipt does not match the worker request.")
    expected_provenance = {
        "execution_id": candidate.name,
        "import_id": request.import_id,
        "validation_id": request.validation_id,
        "dataset_spec_fingerprint": request.expected_dataset_spec_fingerprint,
        "import_content_fingerprint": request.expected_import_content_fingerprint,
        "import_manifest_sha256": request.expected_import_manifest_sha256,
        "validation_policy_identity": request.expected_validation_policy_identity,
        "deployment_authorized": False,
    }
    if any(provenance.get(key) != value for key, value in expected_provenance.items()):
        raise WorkerError("CANDIDATE_PROVENANCE_MISMATCH", "Candidate provenance does not match the worker request.")
    final_currentness = [
        event for event in provenance.get("stage_events", [])
        if isinstance(event, dict) and event.get("stage") == "final_input_currentness" and event.get("status") == "completed"
    ]
    if not final_currentness:
        raise WorkerError("CANDIDATE_CURRENTNESS_EVIDENCE_MISSING", "Candidate lacks completed final input-currentness evidence.")
    v1 = verify_generic_bundle(exact, expected_type="exact_knn")
    v2 = verify_generic_bundle(patch, expected_type="patchcore")
    pair = verify_bundle_pair(exact, patch)
    if v1.get("verification_status") != "passed" or v2.get("verification_status") != "passed" or pair.get("status") != "passed" or pair.get("deployment_authorized") is not False:
        raise WorkerError("CANDIDATE_INDEPENDENT_VERIFICATION_FAILED", "Candidate bundle verification or compatibility failed.")
    hashes = {"exact_knn": v1.get("manifest_sha256"), "raw_patchcore": v2.get("manifest_sha256")}
    if hashes != {
        "exact_knn": receipt.get("exact_knn", {}).get("manifest_sha256"),
        "raw_patchcore": receipt.get("raw_patchcore", {}).get("manifest_sha256"),
    }:
        raise WorkerError("CANDIDATE_MANIFEST_MISMATCH", "Verified bundle manifests differ from the candidate receipt.")
    return {"candidate_relative_path": rel, "candidate_execution_id": candidate.name, "manifest_sha256": hashes, "bundle_verification": {"exact_knn": v1, "raw_patchcore": v2, "pair": pair}, "deployment_authorized": False}


class TrainingWorkerHandle:
    def __init__(self, supervisor: WorkerSupervisor, request: TrainingWorkerRequest, execution_dir: Path, candidate_root: Path, process: subprocess.Popen[Any], job: _WindowsJob | _PosixProcessGroup, mutex: _NamespaceLock, identity: dict[str, Any]) -> None:
        self.supervisor = supervisor; self.request = request; self.execution_dir = execution_dir; self.candidate_root = candidate_root
        self.process = process; self.job = job; self.mutex = mutex; self.identity = identity
        self._last_sequence = 0; self._event_offset = 0; self._events: list[dict[str, Any]] = []
        self._resource_samples = 0; self._max_ws: int | None = None; self._start_monotonic = time.monotonic()
        self._lock = threading.RLock(); self._finished: WorkerExecutionReceipt | None = None
        self._stop_deadline: float | None = None
        self._state_path = execution_dir / "execution_state.json"

    @property
    def worker_execution_id(self) -> str: return self.request.worker_execution_id

    def read_events(self) -> list[dict[str, Any]]:
        path = self.execution_dir / "events.jsonl"
        if not path.exists(): return []
        size = path.stat().st_size
        if size > self.supervisor.config.maximum_event_bytes:
            self._set_error("EVENT_STREAM_LIMIT", "Structured worker event stream exceeded its configured byte bound.")
            return []
        with path.open("rb") as stream:
            stream.seek(self._event_offset); data = stream.read()
        complete = data.rfind(b"\n")
        if complete < 0: return []
        chunk = data[:complete + 1]; self._event_offset += len(chunk)
        parsed=[]
        for raw in chunk.splitlines():
            if not raw: continue
            try: event=json.loads(raw,object_pairs_hook=_json_no_duplicate_keys)
            except (json.JSONDecodeError, WorkerError):
                self._set_error("MALFORMED_EVENT", "Worker emitted a malformed structured event."); continue
            if event.get("worker_execution_id")!=self.worker_execution_id or event.get("sequence")!=self._last_sequence+1:
                self._set_error("EVENT_IDENTITY_OR_ORDER_INVALID", "Worker event identity or sequence was invalid."); continue
            self._last_sequence=event["sequence"]; parsed.append(event); self._events.append(event)
            if event.get("event_type")=="stage":
                self._update_state(latest_stage=event.get("stage"))
        return parsed

    def _state(self) -> dict[str, Any]: return _read_json(self._state_path)
    def _update_state(self, **updates: Any) -> None:
        state=self._state(); state.update(updates); state["updated_at_utc"]=_utc(); _atomic_json(self._state_path,state)
    def _set_error(self, code: str, message: str) -> None: self._update_state(error={"code":code,"message":message})

    @worker_mutation
    def poll(self) -> WorkerExecutionReceipt:
        with self._lock:
            if self._finished: return self._finished
            self.read_events()
            ws=_working_set(self.process._handle if os.name == "nt" else self.process.pid)
            self._resource_samples+=1
            if ws is not None: self._max_ws=max(self._max_ws or 0,ws)
            self._update_state(resource_summary={"samples":self._resource_samples,"latest_working_set_bytes":ws,"max_working_set_bytes_observed":self._max_ws,"measurement":"sampled process working set/RSS; not continuous peak memory","os_memory_limit_enforced":self.job.memory_limit_enforced})
            elapsed=time.monotonic()-self._start_monotonic
            stop_path=self.execution_dir/"stop.request"
            if self.process.poll() is None and elapsed >= self.supervisor.config.execution_timeout_seconds and not stop_path.exists():
                _atomic_json(stop_path,{"reason":"execution_timeout","requested_at_utc":_utc()}); self._update_state(state="STOPPING",stop_reason="execution_timeout")
            if self.process.poll() is None and self.supervisor.config.maximum_observed_working_set_bytes and self._max_ws and self._max_ws>self.supervisor.config.maximum_observed_working_set_bytes and not stop_path.exists():
                _atomic_json(stop_path,{"reason":"sampled_working_set_limit","requested_at_utc":_utc()}); self._update_state(state="STOPPING",stop_reason="sampled_working_set_limit")
            output_bytes, redirected = _tree_size_bounded(self.candidate_root, self.supervisor.config.maximum_candidate_output_bytes)
            if self.process.poll() is None and (redirected or output_bytes > self.supervisor.config.maximum_candidate_output_bytes) and not stop_path.exists():
                reason = "candidate_storage_redirection" if redirected else "candidate_output_limit"
                _atomic_json(stop_path,{"reason":reason,"requested_at_utc":_utc()}); self._update_state(state="STOPPING",stop_reason=reason)
            if self.process.poll() is None and stop_path.exists():
                if self._stop_deadline is None:
                    self._stop_deadline = time.monotonic() + self.supervisor.config.shutdown_grace_seconds
                if time.monotonic() >= self._stop_deadline:
                    try: self.job.terminate(137)
                    except WorkerError as exc: self._set_error(exc.code,exc.message)
                    try: self.process.wait(timeout=10)
                    except subprocess.TimeoutExpired: pass
                    if self.process.poll() is not None:
                        return self._finalize(self.process.returncode,forced=True)
            if self.process.poll() is None:
                return self.supervisor._receipt_from_state(self.execution_dir,self._state())
            return self._finalize(self.process.returncode)

    def wait(self, timeout: float | None = None) -> WorkerExecutionReceipt:
        deadline=None if timeout is None else time.monotonic()+timeout
        while True:
            result=self.poll()
            # UNRESOLVED blocks namespace reuse, but it is not an active
            # process state. Return it once poll() has observed process exit;
            # reconciliation remains an explicit follow-up operation.
            if result.state not in {"STARTING", "RUNNING", "STOPPING"}: return result
            if deadline is not None and time.monotonic()>=deadline: return result
            time.sleep(self.supervisor.config.monitor_interval_seconds)

    @worker_mutation
    def request_stop(self, grace_seconds: float | None = None) -> WorkerExecutionReceipt:
        grace=self.supervisor.config.shutdown_grace_seconds if grace_seconds is None else grace_seconds
        if type(grace) not in (int,float) or grace<0: raise ValueError("grace_seconds must be nonnegative")
        stop=self.execution_dir/"stop.request"
        if not stop.exists(): _atomic_json(stop,{"reason":"operator_stop_requested","requested_at_utc":_utc()})
        self._stop_deadline=time.monotonic()+float(grace)
        if self.process.poll() is None: self._update_state(state="STOPPING",stop_reason="operator_stop_requested")
        result=self.wait(float(grace))
        if result.state in _ACTIVE_STATES and self.process.poll() is None:
            try: self.job.terminate(137)
            except WorkerError as exc: self._set_error(exc.code,exc.message); return self.poll()
            try: self.process.wait(timeout=10)
            except subprocess.TimeoutExpired: pass
            return self._finalize(self.process.returncode,forced=True)
        return result

    def _finalize(self, exit_code: int | None, *, forced: bool=False) -> WorkerExecutionReceipt:
        if self._finished: return self._finished
        diagnostic_status = self.supervisor._join_worker_diagnostics(self.process)
        self.read_events(); state=self._state(); state["child_exit_code"]=exit_code; state["updated_at_utc"]=_utc()
        if diagnostic_status is not None:
            state["diagnostic_status"] = diagnostic_status
        result_path=self.execution_dir/"result.json"; result=None; candidate=None; error=state.get("error")
        if result_path.is_file():
            try: result=_read_json(result_path,maximum=self.supervisor.config.maximum_diagnostic_bytes*16)
            except WorkerError as exc: error={"code":exc.code,"message":exc.message}
        elif (self.execution_dir/"bootstrap_error.json").is_file():
            try:
                bootstrap_error=_read_json(self.execution_dir/"bootstrap_error.json",maximum=self.supervisor.config.maximum_diagnostic_bytes)
                if bootstrap_error.get("worker_execution_id")==self.worker_execution_id:
                    error=bootstrap_error.get("error")
            except WorkerError as exc:
                error={"code":exc.code,"message":exc.message}
        valid=False
        try: candidate=self._verify_candidate(result) if result is not None else self._verify_candidate(None)
        except WorkerError as exc: error={"code":exc.code,"message":exc.message}
        if valid := bool(candidate) and exit_code == 0 and not forced:
            state_name="SUCCEEDED"
        elif candidate is not None:
            candidate=None
            state_name="FAILED"
            error=error or {"code":"CHILD_EXIT_STATUS_FAILED","message":"A complete candidate receipt cannot override a failed or missing child process exit status."}
        elif forced:
            state_name="UNRESOLVED"
            error=error or {"code":"FORCED_TERMINATION_UNRESOLVED","message":"Worker was forcibly terminated; candidate state could not be proven complete."}
        elif state.get("stop_reason")=="execution_timeout":
            state_name="TIMED_OUT"; error=error or {"code":"EXECUTION_TIMEOUT","message":"Worker exceeded its configured execution timeout."}
        elif result and result.get("orchestrator_result",{}).get("error",{}).get("code")=="STOP_REQUESTED":
            state_name="INTERRUPTED"; error={"code":"COOPERATIVE_STOPPED","message":"Worker stopped at a verified safe stage boundary."}
        elif exit_code==0:
            state_name="FAILED"; error=error or {"code":"UNVERIFIED_ZERO_EXIT","message":"Worker exited zero without a verifiable successful result."}
        else:
            state_name="FAILED"
            child_error=(result or {}).get("orchestrator_result",{}).get("error")
            error=error or (child_error if isinstance(child_error,dict) else {"code":"CHILD_PROCESS_FAILED","message":"Worker process exited without verified success."})
        state.update({"state":state_name,"candidate":candidate,"error":error,"updated_at_utc":_utc()})
        _atomic_json(self._state_path,state)
        self.job.close()
        self.mutex.close()
        self._finished=self.supervisor._receipt_from_state(self.execution_dir,state)
        with self.supervisor._lock: self.supervisor._active.pop(self.worker_execution_id,None)
        return self._finished

    def _verify_candidate(self, result: dict[str, Any] | None) -> dict[str, Any] | None:
        return _verify_candidate_for_request(self.request, self.candidate_root, result)

def _execution_directory(worker_root: Path, worker_id: str) -> Path:
    _safe_id(worker_id, "worker execution ID")
    root=worker_root.expanduser().resolve(strict=True)
    directory=root/"executions"/worker_id
    if directory.is_symlink() or (hasattr(os.path,"isjunction") and os.path.isjunction(directory)):
        raise WorkerError("UNSAFE_WORKER_STORAGE","Execution directory is redirected.")
    resolved=directory.resolve(strict=True)
    if not resolved.is_relative_to(root): raise WorkerError("UNSAFE_WORKER_STORAGE","Execution directory escapes the trusted worker namespace.")
    return resolved


def inspect_worker(worker_root: Path, worker_id: str) -> dict[str, Any]:
    directory=_execution_directory(worker_root,worker_id)
    state=_read_json(directory/"execution_state.json")
    if state.get("worker_execution_id")!=worker_id or state.get("schema_version")!=STATE_SCHEMA:
        raise WorkerError("EXECUTION_IDENTITY_MISMATCH","Execution state does not match the requested identifier.")
    events=[]; path=directory/"events.jsonl"
    if path.is_file():
        if path.stat().st_size>8*1024*1024: raise WorkerError("EVENT_STREAM_LIMIT","Stored event stream exceeds the inspection limit.")
        expected=1
        for raw in path.read_text(encoding="utf-8").splitlines():
            event=json.loads(raw,object_pairs_hook=_json_no_duplicate_keys)
            if event.get("worker_execution_id")!=worker_id or event.get("sequence")!=expected:
                raise WorkerError("EVENT_IDENTITY_OR_ORDER_INVALID","Stored worker events are out of order or belong to another execution.")
            expected+=1; events.append(event)
    result=_read_json(directory/"result.json",maximum=1024*1024) if (directory/"result.json").is_file() else None
    identity=state.get("process_identity")
    alive=_identity_is_alive(identity) if identity else None
    response={"state":state,"events":events,"result":result,"process_alive":alive}
    if state.get("state")=="SUCCEEDED":
        supervisor_alive=_identity_is_alive(state.get("supervisor_identity"))
        if alive is not False or supervisor_alive is not False:
            raise WorkerError("SUCCESS_PROCESS_OWNERSHIP_UNVERIFIED","A durable success claim cannot be trusted while process ownership is alive or ambiguous.")
        request_path=directory/"request.json"
        if not request_path.is_file() or request_path.is_symlink():
            raise WorkerError("SUCCESS_REQUEST_MISSING","A durable success claim lacks its immutable request.")
        if result is None:
            raise WorkerError("SUCCESS_RESULT_MISSING","A durable success claim lacks the child result receipt.")
        request=TrainingWorkerRequest.from_dict(_read_json(request_path,maximum=4*1024*1024))
        candidate=_verify_candidate_for_request(request,directory.parent.parent/"candidates"/worker_id,result)
        stored=state.get("candidate")
        if candidate is None or not isinstance(stored,dict) or stored.get("candidate_relative_path")!=candidate.get("candidate_relative_path") or stored.get("manifest_sha256")!=candidate.get("manifest_sha256"):
            raise WorkerError("UNVERIFIED_SUCCESS_STATE","Stored success lacks matching request-bound candidate verification.")
        response["success_verified"]=True
        response["verified_candidate"]=candidate
    return response


@legacy_mutation(lambda worker_root, *args, **kwargs: managed_worker_ledger(worker_root))
def request_worker_stop(worker_root: Path, worker_id: str) -> dict[str, Any]:
    directory=_execution_directory(worker_root,worker_id)
    state=_read_json(directory/"execution_state.json")
    if state.get("worker_execution_id")!=worker_id or state.get("state") not in _ACTIVE_STATES:
        raise WorkerError("EXECUTION_NOT_ACTIVE","Only a verified active execution can receive a stop request.")
    identity=state.get("process_identity")
    alive=_identity_is_alive(identity)
    if alive is not True:
        raise WorkerError("PROCESS_OWNERSHIP_UNRESOLVED","Worker process identity is not confirmed alive; stop was not signaled.")
    path=directory/"stop.request"
    if not path.exists(): _atomic_json(path,{"reason":"operator_stop_requested","requested_at_utc":_utc(),"worker_execution_id":worker_id})
    state.update({"state":"STOPPING","stop_reason":"operator_stop_requested","updated_at_utc":_utc()}); _atomic_json(directory/"execution_state.json",state)
    return {"worker_execution_id":worker_id,"stop_requested":True,"semantics":"cooperative stage-boundary request; supervisor forces termination only after configured grace period"}


def run_worker_entry(argv: list[str] | None = None) -> int:
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument("--request",required=True); parser.add_argument("--bootstrap",required=True); parser.add_argument("--start",required=True)
    args=parser.parse_args(argv)
    try: return _worker_entry(Path(args.request),Path(args.bootstrap),Path(args.start))
    except WorkerError as exc:
        # A bounded, data-only failure receipt is written only inside the validated
        # execution directory, when its identity can be established.
        try:
            request=_read_json(Path(args.request)); wid=request.get("worker_execution_id")
            if isinstance(wid,str) and len(wid)==32:
                out=Path(args.request).parent/"bootstrap_error.json"
                _atomic_json(out,{"schema_version":RESULT_SCHEMA,"worker_execution_id":wid,"error":{"code":exc.code,"message":exc.message},"timestamp_utc":_utc()})
        except Exception: pass
        return 79


def _module_main() -> None:
    raise SystemExit(run_worker_entry())


if __name__ == "__main__":
    _module_main()
