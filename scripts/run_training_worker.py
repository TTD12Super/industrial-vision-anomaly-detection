"""Run or inspect a local Windows managed-training worker.

The run operation keeps this supervisor process attached until the child reaches
a verified terminal state. It does not provide detached execution.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))

from mvtec_system.training import TrainingConfig  # noqa: E402
from mvtec_system.training_worker import (  # noqa: E402
    WorkerError,
    WorkerSupervisor,
    WorkerSupervisorConfig,
    inspect_worker,
    request_worker_stop,
)


def parser() -> argparse.ArgumentParser:
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="operation",required=True)
    run=sub.add_parser("run",help="launch and supervise one worker until terminal")
    run.add_argument("--worker-root",type=Path,required=True)
    run.add_argument("--managed-root",type=Path,required=True)
    run.add_argument("--torch-hub-cache",type=Path,required=True)
    run.add_argument("--protected-root",type=Path,action="append",required=True)
    run.add_argument("--import-id",required=True); run.add_argument("--validation-id",required=True)
    run.add_argument("--python",type=Path,default=Path(sys.executable))
    run.add_argument("--startup-timeout",type=float,default=20.0)
    run.add_argument("--execution-timeout",type=float,default=3600.0)
    run.add_argument("--shutdown-grace",type=float,default=30.0)
    run.add_argument("--min-available-memory-gib",type=float,default=2.0)
    run.add_argument("--min-free-disk-gib",type=float,default=2.0)
    run.add_argument("--max-working-set-gib",type=float)
    run.add_argument("--max-output-gib",type=float,default=4.0)
    run.add_argument("--os-memory-limit-gib",type=float)
    run.add_argument("--cpu-threads",type=int,default=2)
    run.add_argument("--batch-size",type=int,default=2)
    run.add_argument("--poll-interval",type=float,default=0.25)
    for op in ("inspect","events","stop","wait","reconcile"):
        q=sub.add_parser(op); q.add_argument("--worker-root",type=Path,required=True); q.add_argument("--execution-id",required=True)
        if op=="wait": q.add_argument("--timeout",type=float)
    return p


def _gib(value: float | None) -> int | None:
    if value is None: return None
    if value<=0 or value>1024: raise ValueError("GiB limits must be greater than zero and no more than 1024.")
    return int(value*1024**3)


def main(argv: list[str] | None=None) -> int:
    args=parser().parse_args(argv)
    try:
        if args.operation=="run":
            config=WorkerSupervisorConfig(
                worker_root=args.worker_root,managed_root=args.managed_root,torch_hub_cache=args.torch_hub_cache,
                protected_roots=tuple(args.protected_root),python_executable=args.python,
                startup_timeout_seconds=args.startup_timeout,execution_timeout_seconds=args.execution_timeout,
                shutdown_grace_seconds=args.shutdown_grace,monitor_interval_seconds=args.poll_interval,
                minimum_available_memory_bytes=_gib(args.min_available_memory_gib),minimum_free_disk_bytes=_gib(args.min_free_disk_gib),
                maximum_observed_working_set_bytes=_gib(args.max_working_set_gib),maximum_candidate_output_bytes=_gib(args.max_output_gib),
                os_process_memory_limit_bytes=_gib(args.os_memory_limit_gib),cpu_threads=args.cpu_threads,
            )
            supervisor=WorkerSupervisor(config)
            handle=supervisor.launch(args.import_id,args.validation_id,TrainingConfig(batch_size=args.batch_size))
            print(json.dumps({"state":"RUNNING","worker_execution_id":handle.worker_execution_id,"parent_pid":__import__("os").getpid(),"child_pid":handle.identity["pid"],"parent_remains_attached":True},sort_keys=True),flush=True)
            receipt=handle.wait()
            print(json.dumps({"worker_execution_id":receipt.worker_execution_id,"state":receipt.state,"exit_code":receipt.child_exit_code,"candidate":receipt.candidate,"error":receipt.error,"resource_summary":receipt.resource_summary},sort_keys=True),flush=True)
            return 0 if receipt.state=="SUCCEEDED" else 2
        if args.operation=="stop":
            print(json.dumps(request_worker_stop(args.worker_root,args.execution_id),sort_keys=True)); return 0
        if args.operation=="reconcile":
            # Reconciliation consumes only the worker namespace. The remaining
            # config roots are inert placeholders because this operation never
            # launches training or resolves a user-supplied dataset path.
            supervisor=WorkerSupervisor(WorkerSupervisorConfig(
                worker_root=args.worker_root,managed_root=args.worker_root,
                torch_hub_cache=args.worker_root,protected_roots=(),
            ))
            receipt=supervisor.reconcile(args.execution_id)
            payload={"worker_execution_id":receipt.worker_execution_id,"state":receipt.state,"child_exit_code":receipt.child_exit_code,"candidate":receipt.candidate,"error":receipt.error,"result":receipt.result}
            print(json.dumps(payload,sort_keys=True))
            return 0 if receipt.state in {"SUCCEEDED","FAILED","INTERRUPTED","TIMED_OUT"} else 3
        if args.operation=="wait":
            deadline=None if args.timeout is None else time.monotonic()+args.timeout
            while True:
                info=inspect_worker(args.worker_root,args.execution_id); state=info["state"]
                if state.get("state") not in {"STARTING","RUNNING","STOPPING","UNRESOLVED"}:
                    print(json.dumps(info,sort_keys=True)); return 0
                if deadline is not None and time.monotonic()>=deadline:
                    print(json.dumps(info,sort_keys=True)); return 3
                time.sleep(0.25)
        info=inspect_worker(args.worker_root,args.execution_id)
        print(json.dumps(info["events"] if args.operation=="events" else info,sort_keys=True))
        return 0
    except (WorkerError,OSError,ValueError,TypeError) as exc:
        payload={"status":"failed","error_code":getattr(exc,"code","INVALID_WORKER_COMMAND"),"message":getattr(exc,"message",str(exc))[:512]}
        print(json.dumps(payload,sort_keys=True)); return 2


if __name__=="__main__":
    raise SystemExit(main())
