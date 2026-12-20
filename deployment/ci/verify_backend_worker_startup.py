"""Exercise a controlled training worker handshake inside the production image."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time

from PIL import Image

from mvtec_system.data.dataset_import import DatasetImportLimits, DatasetImportRequest, import_dataset
from mvtec_system.data.managed_validation import (
    ManagedDatasetValidationRequest,
    validate_managed_dataset,
)
from mvtec_system.training import TrainingConfig
from mvtec_system.training_worker import (
    WorkerSupervisor,
    WorkerSupervisorConfig,
    _identity_is_alive,
    _NamespaceLock,
    _mutex_name,
    inspect_worker,
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


_SECRET_RE = re.compile(r"(?i)(token|password|secret|api[_-]?key|authorization)(\s*[:=]\s*)([^\s,;]+)")
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[^\s,;]+")
_PATH_RE = re.compile(r"(?<![\w])(?:[A-Za-z]:[\\/][^\s\"']+|\\\\[^\s\"']+|/(?:[^\s\"']*/)*[^\s\"']+)")


def _public_text(value: object, limit: int = 8192) -> str:
    text = str(value)
    text = _SECRET_RE.sub(r"\1\2[REDACTED]", text)
    text = _BEARER_RE.sub("Bearer [REDACTED]", text)
    text = _PATH_RE.sub("[PATH]", text)
    return text[:limit] + ("…[truncated]" if len(text) > limit else "")


def _stage_started(events: list[dict[str, object]]) -> bool:
    return any(event.get("event_type") == "stage"
               and event.get("stage") == "request_validation"
               and event.get("status") == "started" for event in events)


def _failure_diagnostics(handle, receipt, worker_root: Path, *, boundary_reached: bool | None = None,
                         stop_error: str | None = None) -> None:
    """Print bounded, sanitized lifecycle evidence for hosted smoke failures."""
    try:
        snapshot = inspect_worker(worker_root, handle.worker_execution_id)
        state = snapshot.get("state", {})
        stages = [
            {key: event.get(key) for key in ("stage", "status", "failure_code", "elapsed_seconds")
             if event.get(key) is not None}
            for event in snapshot.get("events", []) if event.get("event_type") == "stage"
        ][-24:]
    except Exception as exc:
        state = {}
        stages = [{"inspection_error": type(exc).__name__}]
    details = {
        "state": getattr(receipt, "state", None),
        "child_exit_code": getattr(receipt, "child_exit_code", None),
        "execution_error": getattr(receipt, "error", None),
        "stop_reason": state.get("stop_reason"),
        "latest_stage": getattr(receipt, "latest_stage", None),
        "stage_events": stages,
        "request_validation_started": boundary_reached,
        "request_stop_error": stop_error,
    }
    print("WORKER_SMOKE_FAILURE " + _public_text(json.dumps(details, sort_keys=True)))
    log = handle.execution_dir / "worker.log"
    if log.is_file():
        try:
            raw = log.read_bytes()[:8192].decode("utf-8", errors="replace")
            print("WORKER_SMOKE_DIAGNOSTICS " + _public_text(raw))
        except OSError as exc:
            print("WORKER_SMOKE_DIAGNOSTICS unavailable:" + type(exc).__name__)


def _wait_for_request_validation_start(handle, worker_root: Path, timeout: float) -> bool:
    """Synchronize cancellation with the first real orchestration stage."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            snapshot = inspect_worker(worker_root, handle.worker_execution_id)
        except Exception:
            return False
        if _stage_started(snapshot.get("events", [])):
            return True
        if handle.process.poll() is not None:
            return False
        time.sleep(0.05)
    return False


require(os.getuid() == 10001 and os.getgid() == 10001, "worker smoke must run as UID/GID 10001")
require(Path(sys.executable) == Path("/opt/venv/bin/python"), "unexpected worker interpreter invocation path")
require(sys.prefix != sys.base_prefix, "runtime interpreter is not using its virtual environment")

with tempfile.TemporaryDirectory(prefix="inspectra-worker-smoke-", dir="/tmp") as temporary:
    root = Path(temporary)
    source = root / "source" / "fixture-category" / "train" / "good"
    source.mkdir(parents=True)
    for index in range(8):
        Image.new("RGB", (24, 24), (30 + index, 70, 110)).save(source / f"sample-{index}.png")

    managed = root / "managed"
    managed.mkdir()
    imported = import_dataset(DatasetImportRequest(
        source=root / "source", source_type="folder", managed_root=managed,
        profile="train_only_anomaly", display_name="runtime-worker-smoke",
        limits=DatasetImportLimits(min_free_bytes=0),
    ))
    validation = validate_managed_dataset(ManagedDatasetValidationRequest(
        managed_root=managed, import_id=imported.import_id, profile="train_only_anomaly",
    ))
    require(validation.state == "VALIDATED" and validation.receipt is not None
            and validation.receipt.training_eligible,
            "synthetic worker dataset did not receive an eligible validation receipt")

    worker_root = root / "workers"
    cache = root / "cache"
    worker_root.mkdir()
    cache.mkdir()
    supervisor = WorkerSupervisor(WorkerSupervisorConfig(
        worker_root=worker_root, managed_root=managed, torch_hub_cache=cache,
        protected_roots=(), python_executable=Path(sys.executable),
        startup_timeout_seconds=45, execution_timeout_seconds=120,
        shutdown_grace_seconds=2, monitor_interval_seconds=0.05,
        minimum_available_memory_bytes=64 * 1024**2,
        minimum_free_disk_bytes=32 * 1024**2,
        maximum_diagnostic_bytes=32 * 1024,
    ))
    handle = supervisor.launch(
        imported.import_id, validation.validation_id, TrainingConfig(batch_size=2),
    )
    events = inspect_worker(worker_root, handle.worker_execution_id)["events"]
    started = [event for event in events if event.get("event_type") == "worker_started"]
    require(len(started) == 1, "worker did not complete exactly one ownership handshake")
    require(started[0].get("child_pid") == handle.identity.get("pid"),
            "handshake PID does not match the supervisor-owned process identity")
    require(_identity_is_alive(handle.identity) is True, "worker was not live after ownership handshake")

    # The ownership handshake precedes child-side currentness checks and
    # orchestrator initialization. Wait until the real first stage has started,
    # then request cancellation so the child sees it at a verified stage
    # boundary instead of spending the grace interval booting.
    reached_boundary = _wait_for_request_validation_start(
        handle, worker_root, timeout=supervisor.config.startup_timeout_seconds,
    )
    stop_error = None
    try:
        stopped = (handle.request_stop(grace_seconds=15) if handle.process.poll() is None
                   else handle.poll())
    except Exception as exc:
        stop_error = type(exc).__name__
        stopped = handle.poll()
    process_exited = handle.process.poll() is not None
    identity_stopped = _identity_is_alive(handle.identity) is False
    if (not reached_boundary or stopped.state != "INTERRUPTED"
            or not process_exited or not identity_stopped):
        _failure_diagnostics(handle, stopped, worker_root, boundary_reached=reached_boundary,
                             stop_error=stop_error)
        raise SystemExit("worker smoke failed to cooperatively stop at request_validation")
    if not handle.mutex.owned:
        ownership_probe = _NamespaceLock.create(_mutex_name(worker_root))
        try:
            if not ownership_probe.acquire(0):
                _failure_diagnostics(handle, stopped, worker_root)
                raise SystemExit("worker namespace lock remained owned after cooperative stop")
        finally:
            ownership_probe.close()
    else:
        _failure_diagnostics(handle, stopped, worker_root)
        raise SystemExit("worker namespace lock remained owned after cooperative stop")

    log = handle.execution_dir / "worker.log"
    require(log.is_file() and log.stat().st_size <= supervisor.config.maximum_diagnostic_bytes,
            "worker startup diagnostics are missing or exceed their byte bound")
    require(log.stat().st_uid == 10001 and (log.stat().st_mode & 0o077) == 0,
            "worker startup diagnostics have unsafe ownership or permissions")
    print("Production-image worker smoke passed: venv path, eligible fixture, owned handshake, "
          "bounded diagnostics, cooperative stop and lock release.")

print("Worker smoke temporary storage cleaned up.")
