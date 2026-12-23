"""Exercise a controlled training worker handshake inside the production image."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import signal
import shutil
import sys
import tempfile
import threading
import time
import uuid

from PIL import Image

from mvtec_system.data.dataset_import import DatasetImportLimits, DatasetImportRequest, import_dataset
from mvtec_system.data.managed_validation import (
    ManagedDatasetValidationRequest,
    validate_managed_dataset,
)
from mvtec_system.training import TrainingConfig
from mvtec_system.training_orchestrator import (
    OrchestrationConfig,
    TrainingOrchestrator,
    TrainingRequest,
    TrainingResourcePolicy,
)
from mvtec_system.training_worker import (
    WorkerSupervisor,
    WorkerSupervisorConfig,
    _identity_is_alive,
    _NamespaceLock,
    _mutex_name,
    inspect_worker,
    request_worker_stop,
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
        "stop_prearmed_before_child_resume": boundary_reached,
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


def _wait_until_stopped(process, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    stat_path = Path(f"/proc/{process.pid}/stat")
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return False
        try:
            stat_line = stat_path.read_text(encoding="ascii")
            state = stat_line[stat_line.rfind(")") + 2:].split(maxsplit=1)[0]
            if state in {"T", "t"}:
                return True
        except (OSError, IndexError):
            return False
        time.sleep(0.01)
    return False


def _launch_with_prearmed_stop(supervisor, worker_root: Path, worker_id: str, import_id: str,
                               validation_id: str, training_config: TrainingConfig):
    """Pause only the owned child until its cooperative stop token is durable."""
    real_spawn = supervisor._spawn
    resumed = threading.Event()
    prearmed = threading.Event()
    controller_error: list[str] = []
    start_path = worker_root / "executions" / worker_id / "start.json"

    def controlled_spawn(argv, *, repo, env, diagnostic_path, maximum_diagnostic_bytes):
        process = real_spawn(argv, repo=repo, env=env, diagnostic_path=diagnostic_path,
                             maximum_diagnostic_bytes=maximum_diagnostic_bytes)
        try:
            os.kill(process.pid, signal.SIGSTOP)
            if not _wait_until_stopped(process):
                raise RuntimeError("owned worker did not enter the bounded startup pause")
        except Exception:
            if process.poll() is None:
                os.kill(process.pid, signal.SIGCONT)
            raise

        def arm_stop_and_resume():
            try:
                deadline = time.monotonic() + supervisor.config.startup_timeout_seconds
                while not start_path.is_file() and time.monotonic() < deadline:
                    if process.poll() is not None:
                        raise RuntimeError("worker exited before the start record was written")
                    time.sleep(0.01)
                if not start_path.is_file():
                    raise TimeoutError("worker start record was not written before the startup deadline")
                request_worker_stop(worker_root, worker_id)
                prearmed.set()
            except Exception as exc:
                controller_error.append(type(exc).__name__)
            finally:
                if process.poll() is None:
                    try:
                        os.kill(process.pid, signal.SIGCONT)
                    except ProcessLookupError:
                        pass
                resumed.set()

        threading.Thread(target=arm_stop_and_resume, name="inspectra-smoke-stop-controller",
                         daemon=True).start()
        return process

    supervisor._spawn = controlled_spawn
    try:
        handle = supervisor.launch(import_id, validation_id, training_config,
                                   worker_execution_id=worker_id)
    finally:
        supervisor._spawn = real_spawn
    if not resumed.wait(timeout=5.0):
        raise TimeoutError("smoke stop controller did not resume the owned worker")
    return handle, prearmed.is_set(), controller_error[0] if controller_error else None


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
    if os.environ.get("INSPECTRA_CI_CLEAN_LEDGER") == "1":
        from mvtec_system.namespace_handoff import require_legacy_ledger
        from mvtec_system.training_jobs import TrainingJobRepository
        ledger = root / "jobs.sqlite"
        TrainingJobRepository(ledger)
        require_legacy_ledger(ledger)
        print("Worker fixture uses the fresh standard management ledger.")
    supervisor = WorkerSupervisor(WorkerSupervisorConfig(
        worker_root=worker_root, managed_root=managed, torch_hub_cache=cache,
        protected_roots=(), python_executable=Path(sys.executable),
        startup_timeout_seconds=45, execution_timeout_seconds=120,
        shutdown_grace_seconds=2, monitor_interval_seconds=0.05,
        minimum_available_memory_bytes=64 * 1024**2,
        minimum_free_disk_bytes=32 * 1024**2,
        maximum_diagnostic_bytes=32 * 1024,
    ))
    training_config = TrainingConfig(batch_size=2)
    worker_id = uuid.uuid4().hex
    candidate_root = worker_root / "candidates" / worker_id
    candidate_root.mkdir(parents=True)
    resource_policy = TrainingResourcePolicy(
        min_available_memory_bytes=supervisor.config.minimum_available_memory_bytes,
        min_free_disk_bytes=supervisor.config.minimum_free_disk_bytes,
        cpu_threads=supervisor.config.cpu_threads,
    )
    preflight_probe = TrainingOrchestrator(OrchestrationConfig(
        managed, candidate_root, cache, (), resource_policy=resource_policy, offline=True,
    ))
    spec, _ = preflight_probe._gate(
        TrainingRequest(imported.import_id, validation.validation_id, training_config), managed,
    )
    resource_report = preflight_probe._resource_preflight(
        spec, (managed, candidate_root, cache), training_config,
    )
    candidate_space = shutil.disk_usage(candidate_root)
    required_free_bytes = resource_report["estimates"]["required_free_disk_bytes"]
    print("WORKER_SMOKE_RESOURCE_PREFLIGHT " + json.dumps({
        "candidate_filesystem_total_bytes": candidate_space.total,
        "candidate_filesystem_free_bytes": candidate_space.free,
        "required_free_disk_bytes": required_free_bytes,
        "worker_minimum_free_disk_bytes": supervisor.config.minimum_free_disk_bytes,
        "orchestrator_minimum_free_disk_bytes": resource_policy.min_free_disk_bytes,
    }, sort_keys=True))
    require(candidate_space.free >= required_free_bytes,
            "candidate filesystem lost required free space after the real orchestrator preflight")

    handle, stop_prearmed, controller_error = _launch_with_prearmed_stop(
        supervisor, worker_root, worker_id, imported.import_id,
        validation.validation_id, training_config,
    )
    events = inspect_worker(worker_root, handle.worker_execution_id)["events"]
    started = [event for event in events if event.get("event_type") == "worker_started"]
    require(len(started) == 1, "worker did not complete exactly one ownership handshake")
    require(started[0].get("child_pid") == handle.identity.get("pid"),
            "handshake PID does not match the supervisor-owned process identity")
    require(_identity_is_alive(handle.identity) is True, "worker was not live after ownership handshake")

    stop_error = None
    try:
        stopped = (handle.request_stop(grace_seconds=15) if handle.process.poll() is None
                   else handle.poll())
    except Exception as exc:
        stop_error = type(exc).__name__
        stopped = handle.poll()
    process_exited = handle.process.poll() is not None
    identity_stopped = _identity_is_alive(handle.identity) is False
    child_result = stopped.result if isinstance(stopped.result, dict) else {}
    orchestrator_result = child_result.get("orchestrator_result", {})
    stage_events = orchestrator_result.get("stage_events", []) if isinstance(orchestrator_result, dict) else []
    completed_request_validation = any(
        event.get("stage") == "request_validation" and event.get("status") == "completed"
        for event in stage_events if isinstance(event, dict)
    )
    if (not stop_prearmed or controller_error or not completed_request_validation
            or stopped.state != "INTERRUPTED"
            or not process_exited or not identity_stopped):
        _failure_diagnostics(handle, stopped, worker_root, boundary_reached=stop_prearmed,
                             stop_error=stop_error or controller_error)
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
