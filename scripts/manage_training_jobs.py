"""Manage persistent local training jobs (trusted Windows operator only)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mvtec_system.training import TrainingConfig  # noqa: E402
from mvtec_system.training_jobs import (  # noqa: E402
    JobError,
    TrainingJobManager,
    TrainingJobPolicy,
    TrainingJobRepository,
    TrainingJobRequest,
    local_operator_context,
)
from mvtec_system.training_worker import WorkerSupervisor, WorkerSupervisorConfig  # noqa: E402


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True, help="Dedicated local SQLite job database outside the repository and datasets.")
    parser.add_argument("--worker-root", type=Path, required=True)
    parser.add_argument("--managed-root", type=Path, required=True)
    parser.add_argument("--torch-hub-cache", type=Path, required=True)
    parser.add_argument("--protected-root", type=Path, action="append", default=[])
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--namespace", default="default")
    parser.add_argument("--principal", default="local-operator", help="Trusted local CLI principal label; this is not remote authentication.")
    parser.add_argument("--max-queued", type=int, default=10)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--dispatch-wait-seconds", type=float, default=3600.0,
                        help="Bounded attached run-next lifetime; timeout requests cooperative stop and returns actual state.")
    commands = parser.add_subparsers(dest="operation", required=True)
    submit = commands.add_parser("submit")
    submit.add_argument("--import-id", required=True)
    submit.add_argument("--validation-id", required=True)
    submit.add_argument("--idempotency-key", required=True)
    submit.add_argument("--batch-size", type=int, default=2)
    listing = commands.add_parser("list")
    listing.add_argument("--limit", type=int, default=50)
    listing.add_argument("--offset", type=int, default=0)
    for name in ("status", "cancel", "retry"):
        command = commands.add_parser(name)
        command.add_argument("job_id")
    commands.add_parser("dispatch")
    commands.add_parser("reconcile")
    return parser


def _safe_database_path(database: Path, roots: tuple[Path, ...]) -> None:
    resolved = database.expanduser().absolute().resolve(strict=False)
    if database.exists() and (database.is_symlink() or not database.is_file()):
        raise JobError("UNSAFE_DATABASE_PATH", "Job database must be a regular local file.")
    for root in roots:
        resolved_root = root.expanduser().resolve(strict=False)
        if resolved.is_relative_to(resolved_root) or resolved_root.is_relative_to(resolved):
            raise JobError("UNSAFE_DATABASE_PATH", "Job database must be separate from repository, managed, worker and protected roots.")


def main(argv: list[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    try:
        protected = tuple(args.protected_root)
        config = WorkerSupervisorConfig(
            worker_root=args.worker_root,
            managed_root=args.managed_root,
            torch_hub_cache=args.torch_hub_cache,
            protected_roots=protected,
            python_executable=args.python,
        )
        supervisor = WorkerSupervisor(config)
        roots = (ROOT, args.managed_root, args.worker_root, *protected)
        _safe_database_path(args.database, roots)
        repository = TrainingJobRepository(args.database)
        manager = TrainingJobManager(repository, supervisor,
                                     policy=TrainingJobPolicy(maximum_queued_jobs=args.max_queued,
                                                              maximum_attempts=args.max_attempts),
                                     namespace=args.namespace)
        context = local_operator_context(args.principal, args.namespace)
        if args.operation == "submit":
            result = asdict(manager.submit(context, TrainingJobRequest(args.import_id, args.validation_id,
                                                                       args.idempotency_key,
                                                                       TrainingConfig(batch_size=args.batch_size))))
        elif args.operation == "list":
            result = [asdict(x) for x in manager.list(context, limit=args.limit, offset=args.offset)]
        elif args.operation == "status":
            result = asdict(manager.refresh(context, args.job_id))
        elif args.operation == "cancel":
            result = asdict(manager.cancel(context, args.job_id))
        elif args.operation == "retry":
            result = asdict(manager.retry(context, args.job_id))
        elif args.operation == "dispatch":
            if args.dispatch_wait_seconds <= 0:
                raise JobError("INVALID_DISPATCH_BOUND", "Dispatch wait bound must be positive.")
            item = manager.dispatch_next(context)
            if item is not None and item.attempts:
                worker_id = item.attempts[-1]["worker_execution_id"]
                handle = manager._handles.get(worker_id)
                if handle is not None:
                    receipt = handle.wait(timeout=args.dispatch_wait_seconds)
                    if receipt.state in {"STARTING", "RUNNING", "STOPPING"}:
                        handle.request_stop()
                        handle.wait(timeout=supervisor.config.shutdown_grace_seconds + 5.0)
                    item = manager.refresh(context, item.job_id)
            result = None if item is None else asdict(item)
        else:
            result = [asdict(x) for x in manager.reconcile_all(context)]
        print(json.dumps(result, sort_keys=True, default=str))
        return 0
    except (JobError, ValueError, OSError) as exc:
        payload = exc.to_dict() if isinstance(exc, JobError) else {"code": "INVALID_LOCAL_CONFIGURATION", "message": str(exc)}
        print(json.dumps({"error": payload}, sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
