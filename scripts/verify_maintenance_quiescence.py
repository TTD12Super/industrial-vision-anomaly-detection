"""Host-invoked read-only revalidation of unresolved training dispositions."""
from __future__ import annotations

import argparse
import json
import os
import sys

from backend.config import get_settings
from backend.services.lifecycle_admission import LifecycleGate
from mvtec_system.production_recovery import TICKET_NAME
from mvtec_system.training_jobs import (
    TrainingJobManager,
    TrainingJobPolicy,
    TrainingJobRepository,
)
from mvtec_system.training_worker import WorkerSupervisor, WorkerSupervisorConfig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--storage-uuid", required=True)
    parser.add_argument("--host-gate-fenced", action="store_true")
    args = parser.parse_args(argv)
    settings = get_settings()
    root = settings.training_management_root
    cache = settings.training_dino_cache_dir
    if root is None or cache is None or not args.storage_uuid:
        raise RuntimeError("protected persistent management configuration is unavailable")
    worker_root = root / "workers"
    recovered = settings.deployment_mode == "protected_cloud" and os.path.lexists(root.parent / TICKET_NAME)
    if recovered:
        worker_root /= settings.training_namespace
    supervisor = WorkerSupervisor(WorkerSupervisorConfig(
        worker_root=worker_root, managed_root=root / "managed", torch_hub_cache=cache,
        protected_roots=(), python_executable=__import__("pathlib").Path(
            settings.python_executable or sys.executable),
    ))
    repository = TrainingJobRepository(root / "jobs.sqlite", historical_only=True)
    gate = LifecycleGate(root / "lifecycle")
    manager = TrainingJobManager(
        repository, supervisor, policy=TrainingJobPolicy(),
        namespace=settings.training_namespace, lifecycle_gate=gate, production_recovery=recovered,
    )
    count = manager.verify_maintenance_quiescence(storage_uuid=args.storage_uuid,
                                                  host_gate_fenced=args.host_gate_fenced)
    print(json.dumps({"ok": True, "verified_unresolved": count}, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({"ok": False, "error_type": type(exc).__name__}, separators=(",", ":")),
              file=sys.stderr)
        raise SystemExit(1)
