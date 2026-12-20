"""Exercise a controlled training worker handshake inside the production image."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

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

    stopped = handle.request_stop(grace_seconds=15)
    require(handle.process.poll() is not None, "controlled worker did not stop")
    require(_identity_is_alive(handle.identity) is False, "worker process identity remains live after stop")
    require(stopped.state == "INTERRUPTED", "worker did not honor the cooperative stop request")
    require(not handle.mutex.owned, "worker namespace lock remained owned after stop")
    ownership_probe = _NamespaceLock.create(_mutex_name(worker_root))
    try:
        require(ownership_probe.acquire(0), "worker retained the namespace lock after stop")
    finally:
        ownership_probe.close()

    log = handle.execution_dir / "worker.log"
    require(log.is_file() and log.stat().st_size <= supervisor.config.maximum_diagnostic_bytes,
            "worker startup diagnostics are missing or exceed their byte bound")
    require(log.stat().st_uid == 10001 and (log.stat().st_mode & 0o077) == 0,
            "worker startup diagnostics have unsafe ownership or permissions")
    print("Production-image worker smoke passed: venv path, eligible fixture, owned handshake, "
          "bounded diagnostics, cooperative stop and lock release.")

print("Worker smoke temporary storage cleaned up.")
