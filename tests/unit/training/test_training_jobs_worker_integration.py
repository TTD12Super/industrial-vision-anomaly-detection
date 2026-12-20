from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import hashlib

import pytest
from PIL import Image

from mvtec_system.data.dataset_import import DatasetImportRequest, import_dataset
from mvtec_system.data.managed_validation import ManagedDatasetValidationRequest, validate_managed_dataset
from mvtec_system.training import TrainingConfig
from mvtec_system.training_jobs import (
    JobState,
    TrainingJobManager,
    TrainingJobRepository,
    TrainingJobRequest,
    local_operator_context,
)
from mvtec_system.training_worker import WorkerSupervisor, WorkerSupervisorConfig
from mvtec_system.training_worker import _training_config_from_dict


@pytest.mark.skipif(os.name != "nt", reason="WorkerSupervisor reconciliation is Windows-specific")
def test_job_manager_recovers_accepted_promoted_candidate_without_training(tmp_path, monkeypatch):
    source_worker = os.environ.get("INSPECTRA_TASK34_ACCEPTED_WORKER_ROOT")
    source_managed = os.environ.get("INSPECTRA_TASK34_ACCEPTED_MANAGED_ROOT")
    if not source_worker or not source_managed:
        pytest.skip("accepted Task 3.4.1 recovery-copy roots were not configured for this evidence run")
    source_worker, source_managed = Path(source_worker), Path(source_managed)
    worker_id = "894797353330428598a92d509f2eaf7e"
    candidate_id = "6eaa6228b7004aca99bf7c923b98904a"
    old_execution = source_worker / "executions" / worker_id
    old_candidate = source_worker / "candidates" / worker_id / "candidates" / candidate_id
    assert old_execution.is_dir() and old_candidate.is_dir()
    request_payload = json.loads((old_execution / "request.json").read_text("utf-8"))

    managed = tmp_path / "managed"
    shutil.copytree(source_managed, managed)
    worker_root = tmp_path / "workers"
    execution = worker_root / "executions" / worker_id
    execution.mkdir(parents=True)
    for name in ("request.json", "result.json", "execution_state.json"):
        shutil.copy2(old_execution / name, execution / name)
    candidate_parent = worker_root / "candidates" / worker_id / "candidates"
    candidate_parent.mkdir(parents=True)
    shutil.copytree(old_candidate, candidate_parent / candidate_id)
    state_path = execution / "execution_state.json"
    state = json.loads(state_path.read_text("utf-8"))
    state["namespace_id"] = hashlib.sha256(str(worker_root.resolve()).casefold().encode()).hexdigest()[:24]
    state["state"] = "RUNNING"  # Reproduce crash after candidate promotion, before DB success persistence.
    state_path.write_text(json.dumps(state), encoding="utf-8")
    cache = tmp_path / "cache"
    cache.mkdir()
    supervisor = WorkerSupervisor(WorkerSupervisorConfig(
        worker_root=worker_root, managed_root=managed, torch_hub_cache=cache,
        protected_roots=(), python_executable=Path(sys.executable),
        minimum_available_memory_bytes=1, minimum_free_disk_bytes=1,
    ))
    manager = TrainingJobManager(TrainingJobRepository(tmp_path / "jobs.sqlite"), supervisor)
    context = local_operator_context("recovery-operator", "default")
    training = _training_config_from_dict(request_payload["training_config"])
    job = manager.submit(context, TrainingJobRequest(request_payload["import_id"], request_payload["validation_id"],
                                                     "copied-candidate-recovery", training))
    now = "2026-12-02T00:00:00+00:00"
    with manager.repository.transaction_scope() as db:
        db.execute("UPDATE jobs SET state='RUNNING' WHERE job_id=?", (job.job_id,))
        db.execute("INSERT INTO attempts(attempt_id,job_id,ordinal,state,worker_execution_id,request_fingerprint,launch_owner_json,created_at_utc,updated_at_utc) VALUES(?,?,?,?,?,?,?,?,?)",
                   ("9" * 32, job.job_id, 1, "RUNNING", worker_id, job.request_fingerprint, "{}", now, now))

    # Reconstruct the manager around the same durable database to exercise
    # restart recovery rather than reusing in-memory job handles.
    manager = TrainingJobManager(TrainingJobRepository(tmp_path / "jobs.sqlite"), supervisor)
    original_persist = manager._persist_receipt
    write_attempted = False
    def fail_terminal_persist(*args, **kwargs):
        nonlocal write_attempted
        if not write_attempted:
            write_attempted = True
            raise sqlite3.OperationalError("injected terminal persistence failure")
        return original_persist(*args, **kwargs)
    manager._persist_receipt = fail_terminal_persist
    with pytest.raises(sqlite3.OperationalError, match="injected terminal persistence failure"):
        manager.recover(context)
    snapshot_after_failure = manager.repository.snapshot()
    assert snapshot_after_failure["jobs"][0]["state"] == JobState.RUNNING
    assert len(snapshot_after_failure["attempts"]) == 1

    # A fresh repository/manager re-verifies the same durable worker receipt
    # and candidate; the failure did not retrain or duplicate publication.
    manager = TrainingJobManager(TrainingJobRepository(tmp_path / "jobs.sqlite"), supervisor)
    recovered = manager.recover(context)
    record = next(item for item in recovered if item.job_id == job.job_id)
    assert record.state == JobState.SUCCEEDED
    assert record.attempts[0]["candidate_integrity"] == "verified"
    assert record.attempts[0]["result"]["candidate"]["deployment_authorized"] is False
    assert record.attempts[0]["worker_execution_id"] == worker_id
    assert manager.repository.snapshot()["attempts"][0]["worker_execution_id"] == worker_id
    candidate_receipts = list((worker_root / "candidates" / worker_id).glob("**/candidate_receipt.json"))
    assert len(candidate_receipts) == 1
    again = manager.recover(context)
    assert next(item for item in again if item.job_id == job.job_id).state == JobState.SUCCEEDED
    assert len(manager.repository.snapshot()["attempts"]) == 1
    late_cancel = manager.cancel(context, job.job_id)
    assert late_cancel.state == JobState.SUCCEEDED
    assert len(manager.repository.snapshot()["attempts"]) == 1
    # The source candidate is copied into this disposable worker root. Mutate
    # that copy only, then confirm the historical job remains successful while
    # its current candidate-integrity indicator is invalidated.
    payload = candidate_parent / candidate_id / "raw_patchcore" / "categories" / "woven_panel" / "coreset.pt"
    original = payload.read_bytes()
    payload.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    after_mutation = manager.refresh(context, job.job_id)
    assert after_mutation.state == JobState.SUCCEEDED
    assert after_mutation.attempts[0]["candidate_integrity"] == "invalid_or_unavailable"


@pytest.mark.skipif(os.name != "nt", reason="WorkerSupervisor process and named-mutex integration is Windows-specific")
@pytest.mark.parametrize("mode", ["failure", "cooperative-cancel", "forced-stop"], ids=["controlled-failure", "running-cancellation", "job-level-forced-stop-reconcile-relaunch"])
def test_actual_job_manager_dispatches_protocol_child_and_records_terminal_state(tmp_path, monkeypatch, mode):
    source = tmp_path / "source"
    good = source / "unfamiliar_widget" / "train" / "good"
    good.mkdir(parents=True)
    for index in range(8):
        Image.new("RGB", (12, 12), (20 + index, 50, 90)).save(good / f"sample_{index}.png")
    managed_root = tmp_path / "managed"
    imported = import_dataset(DatasetImportRequest(source, "folder", managed_root, "train_only_anomaly"))
    validation = validate_managed_dataset(ManagedDatasetValidationRequest(managed_root, imported.import_id, "train_only_anomaly"))
    assert validation.state == "VALIDATED" and validation.validation_id

    worker_root = tmp_path / "workers"
    cache = tmp_path / "hub-cache"
    cache.mkdir()
    supervisor = WorkerSupervisor(WorkerSupervisorConfig(
        worker_root=worker_root, managed_root=managed_root, torch_hub_cache=cache,
        protected_roots=(), python_executable=Path(sys.executable), startup_timeout_seconds=20,
        execution_timeout_seconds=30, shutdown_grace_seconds=1, monitor_interval_seconds=0.05,
        minimum_available_memory_bytes=1, minimum_free_disk_bytes=1,
    ))
    child_code = r'''import json, os, sys, time
from pathlib import Path
from mvtec_system.training_worker import _read_json, _write_event, _win_kernel, RESULT_SCHEMA
request_path, bootstrap_path, start_path = map(Path, sys.argv[1:4])
bootstrap = _read_json(bootstrap_path); request = _read_json(request_path)
execution = Path(bootstrap["execution_dir"]); wid = request["worker_execution_id"]; seq = 0
mode = sys.argv[4]
def emit(kind):
    global seq
    seq += 1
    _write_event(execution / "events.jsonl", {"schema_version":"inspectra-training-worker-event-v1","worker_execution_id":wid,"sequence":seq,"event_type":kind,"timestamp_utc":"2026-12-02T00:00:00+00:00"}, int(bootstrap["maximum_event_bytes"]))
deadline = time.monotonic() + 20
while not start_path.exists() and time.monotonic() < deadline: time.sleep(.02)
assert start_path.exists()
_, _, kernel = _win_kernel(); mutex = kernel.OpenMutexW(0x00100001, False, bootstrap["mutex_name"]); assert mutex
emit("ready_for_lock")
wait = kernel.WaitForSingleObject(mutex, 10000); assert wait == 0
emit("mutex_acquired"); emit("worker_started")
if mode == "cancel":
    deadline = time.monotonic() + 10
    while not (execution / "stop.request").exists() and time.monotonic() < deadline: time.sleep(.02)
elif mode == "force":
    while True: time.sleep(.05)
code = "STOP_REQUESTED" if mode == "cancel" else "CONTROLLED_FAILURE"
payload = {"schema_version":RESULT_SCHEMA,"worker_execution_id":wid,"request_fingerprint":request["request_fingerprint"],"import_id":request["import_id"],"validation_id":request["validation_id"],"expected_import_content_fingerprint":request["expected_import_content_fingerprint"],"expected_dataset_spec_fingerprint":request["expected_dataset_spec_fingerprint"],"orchestrator_result":{"status":"failed","completion_state":"incomplete","execution_id":"f"*32,"import_id":request["import_id"],"validation_id":request["validation_id"],"dataset_spec_fingerprint":request["expected_dataset_spec_fingerprint"],"deployment_authorized":False,"error":{"code":code,"message":"Synthetic protocol-only child outcome."}},"candidate_relative_path":None}
(execution / "result.json").write_text(json.dumps(payload), encoding="utf-8")
kernel.ReleaseMutex(mutex); kernel.CloseHandle(mutex)
sys.exit(2)
'''

    launch_modes = []
    def spawn(_self, argv, *, repo, env, **_diagnostic_options):
        current_mode = "force" if mode == "forced-stop" and not launch_modes else ("cancel" if mode == "cooperative-cancel" else "failure")
        launch_modes.append(current_mode)
        return subprocess.Popen([str(sys.executable), "-c", child_code, argv[4], argv[6], argv[8],
                                 current_mode],
                                cwd=str(repo), env=env, stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                shell=False, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), close_fds=True)
    monkeypatch.setattr(supervisor, "_spawn", spawn.__get__(supervisor, WorkerSupervisor))

    manager = TrainingJobManager(TrainingJobRepository(tmp_path / "jobs.sqlite"), supervisor)
    context = local_operator_context("integration-operator", "default")
    submitted = manager.submit(context, TrainingJobRequest(imported.import_id, validation.validation_id,
                                                            "integration-case-1", TrainingConfig(batch_size=2)))
    assert submitted.state == JobState.QUEUED
    started = manager.dispatch_next(context)
    assert started.state in {JobState.RUNNING, JobState.FAILED}
    attempt = started.attempts[0]
    handle = manager._handles[attempt["worker_execution_id"]]
    if mode in {"cooperative-cancel", "forced-stop"}:
        manager.cancel(context, submitted.job_id)
    handle.wait(timeout=20)
    final = manager.refresh(context, submitted.job_id)
    if mode == "forced-stop":
        assert final.state == JobState.UNRESOLVED
        assert not (worker_root / "executions" / attempt["worker_execution_id"] / "result.json").exists()
        reconciled = manager.reconcile_job(context, submitted.job_id)
        # This test process is also the recorded supervisor owner. Reconciliation
        # must remain fail-closed until that owner exits; successor-process
        # recovery is covered by the dedicated crash integration below.
        assert reconciled.state == JobState.UNRESOLVED
        with pytest.raises(Exception):
            manager.retry(context, submitted.job_id)
        return
    assert final.state == (JobState.INTERRUPTED if mode == "cooperative-cancel" else JobState.FAILED)
    assert final.attempts[0]["worker_execution_id"] == attempt["worker_execution_id"]
    assert final.attempts[0]["result"]["worker_execution_id"] == attempt["worker_execution_id"]
    assert final.attempts[0]["error"]["code"] == ("COOPERATIVE_STOPPED" if mode == "cooperative-cancel" else "CONTROLLED_FAILURE")
    assert manager.repository.snapshot()["attempts"][0]["state"] == final.state
    assert not any(Path(worker_root / "candidates" / attempt["worker_execution_id"]).glob("**/candidate_receipt.json"))
    if mode == "failure":
        retried = manager.retry(context, submitted.job_id)
        assert retried.state == JobState.QUEUED and len(retried.attempts) == 1
        second = manager.dispatch_next(context)
        second_handle = manager._handles[second.attempts[-1]["worker_execution_id"]]
        second_handle.wait(timeout=20)
        terminal = manager.refresh(context, submitted.job_id)
        assert terminal.state == JobState.FAILED
        assert len(terminal.attempts) == 2
        assert terminal.attempts[0]["worker_execution_id"] != terminal.attempts[1]["worker_execution_id"]


@pytest.mark.skipif(os.name != "nt", reason="WorkerSupervisor process ownership is Windows-specific")
def test_manager_process_crash_recovers_terminal_worker_and_dispatches_next_job(tmp_path, monkeypatch):
    source = tmp_path / "crash-source"
    good = source / "recovery_widget" / "train" / "good"
    good.mkdir(parents=True)
    for index in range(8):
        Image.new("RGB", (12, 12), (25 + index, 60, 95)).save(good / f"sample_{index}.png")
    managed_root = tmp_path / "managed"
    imported = import_dataset(DatasetImportRequest(source, "folder", managed_root, "train_only_anomaly"))
    validation = validate_managed_dataset(ManagedDatasetValidationRequest(managed_root, imported.import_id, "train_only_anomaly"))
    assert validation.state == "VALIDATED"
    worker_root, cache = tmp_path / "workers", tmp_path / "cache"
    cache.mkdir()
    database, ready = tmp_path / "jobs.sqlite", tmp_path / "manager-ready.json"
    child_code = r'''import json, sys, time
from pathlib import Path
from mvtec_system.training_worker import _read_json, _write_event, _win_kernel, RESULT_SCHEMA
request_path, bootstrap_path, start_path = map(Path, sys.argv[1:4])
bootstrap = _read_json(bootstrap_path); request = _read_json(request_path)
execution = Path(bootstrap["execution_dir"]); wid = request["worker_execution_id"]
sequence = 0
def emit(kind):
    global sequence
    sequence += 1
    _write_event(execution / "events.jsonl", {"schema_version":"inspectra-training-worker-event-v1","worker_execution_id":wid,"sequence":sequence,"event_type":kind,"timestamp_utc":"2026-12-02T00:00:00+00:00"}, int(bootstrap["maximum_event_bytes"]))
deadline = time.monotonic() + 20
while not start_path.exists() and time.monotonic() < deadline: time.sleep(.02)
assert start_path.exists()
emit("ready_for_lock")
_, _, kernel = _win_kernel(); mutex = kernel.OpenMutexW(0x00100001, False, bootstrap["mutex_name"]); assert mutex
assert kernel.WaitForSingleObject(mutex, 10000) == 0
emit("mutex_acquired"); emit("worker_started")
payload = {"schema_version":RESULT_SCHEMA,"worker_execution_id":wid,"request_fingerprint":request["request_fingerprint"],"import_id":request["import_id"],"validation_id":request["validation_id"],"expected_import_content_fingerprint":request["expected_import_content_fingerprint"],"expected_dataset_spec_fingerprint":request["expected_dataset_spec_fingerprint"],"orchestrator_result":{"status":"failed","completion_state":"incomplete","execution_id":"f"*32,"import_id":request["import_id"],"validation_id":request["validation_id"],"dataset_spec_fingerprint":request["expected_dataset_spec_fingerprint"],"deployment_authorized":False,"error":{"code":"CONTROLLED_FAILURE","message":"Synthetic manager crash lifecycle fixture."}},"candidate_relative_path":None}
(execution / "result.json").write_text(json.dumps(payload), encoding="utf-8")
kernel.ReleaseMutex(mutex); kernel.CloseHandle(mutex); sys.exit(2)
'''
    manager_code = r'''import json, os, subprocess, sys, time
from pathlib import Path
from mvtec_system.training import TrainingConfig
from mvtec_system.training_jobs import TrainingJobManager, TrainingJobRepository, TrainingJobRequest, local_operator_context
from mvtec_system.training_worker import WorkerSupervisor, WorkerSupervisorConfig
worker_root, managed, cache, database, imported_id, validation_id, ready, child_code = sys.argv[1:]
supervisor = WorkerSupervisor(WorkerSupervisorConfig(worker_root=Path(worker_root), managed_root=Path(managed), torch_hub_cache=Path(cache), protected_roots=(), python_executable=Path(sys.executable), startup_timeout_seconds=20, execution_timeout_seconds=30, shutdown_grace_seconds=1, monitor_interval_seconds=.05, minimum_available_memory_bytes=1, minimum_free_disk_bytes=1))
def spawn(_self, argv, *, repo, env, **_diagnostic_options):
    return subprocess.Popen([sys.executable, "-c", child_code, argv[4], argv[6], argv[8]], cwd=str(repo), env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, shell=False, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), close_fds=True)
supervisor._spawn = spawn.__get__(supervisor, WorkerSupervisor)
manager = TrainingJobManager(TrainingJobRepository(Path(database)), supervisor)
context = local_operator_context("crash-operator", "default")
first = manager.submit(context, TrainingJobRequest(imported_id, validation_id, "crash-first", TrainingConfig(batch_size=2)))
second = manager.submit(context, TrainingJobRequest(imported_id, validation_id, "crash-second", TrainingConfig(batch_size=2)))
started = manager.dispatch_next(context)
handle = manager._handles[started.attempts[-1]["worker_execution_id"]]
receipt = handle.wait(timeout=20)
Path(ready).write_text(json.dumps({"first_job_id":first.job_id,"second_job_id":second.job_id,"worker_id":receipt.worker_execution_id,"worker_state":receipt.state}), encoding="utf-8")
while True: time.sleep(1)
'''
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(Path(__file__).resolve().parents[3] / "src"), str(Path(__file__).resolve().parents[3]))), PYTHONDONTWRITEBYTECODE="1")
    args = [sys.executable, "-c", manager_code, str(worker_root), str(managed_root), str(cache), str(database),
            imported.import_id, validation.validation_id, str(ready), child_code]
    manager_process = subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                        stderr=subprocess.DEVNULL, shell=False,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), close_fds=True)
    try:
        deadline = __import__("time").monotonic() + 35
        while not ready.exists() and manager_process.poll() is None and __import__("time").monotonic() < deadline:
            __import__("time").sleep(.05)
        assert ready.exists(), "disposable manager did not reach the post-worker/pre-job-refresh point"
        crash_record = json.loads(ready.read_text(encoding="utf-8"))
        assert crash_record["worker_state"] == "FAILED"
    finally:
        manager_process.terminate()
        manager_process.wait(timeout=10)

    supervisor = WorkerSupervisor(WorkerSupervisorConfig(
        worker_root=worker_root, managed_root=managed_root, torch_hub_cache=cache,
        protected_roots=(), python_executable=Path(sys.executable), startup_timeout_seconds=20,
        execution_timeout_seconds=30, shutdown_grace_seconds=1, monitor_interval_seconds=.05,
        minimum_available_memory_bytes=1, minimum_free_disk_bytes=1,
    ))
    manager = TrainingJobManager(TrainingJobRepository(database), supervisor)
    context = local_operator_context("crash-operator", "default")
    recovered = {record.job_id: record for record in manager.recover(context)}
    first = recovered[crash_record["first_job_id"]]
    assert first.state == JobState.FAILED
    assert first.attempts[0]["worker_execution_id"] == crash_record["worker_id"]
    second = manager.get(context, crash_record["second_job_id"])
    assert second.state == JobState.QUEUED
    # Safe namespace reuse after reconciliation; the second child is still a
    # protocol-only failure fixture and performs no model work.
    def spawn_again(_self, argv, *, repo, env, **_diagnostic_options):
        return subprocess.Popen([str(sys.executable), "-c", child_code, argv[4], argv[6], argv[8]],
                                cwd=str(repo), env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, shell=False,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), close_fds=True)
    monkeypatch.setattr(supervisor, "_spawn", spawn_again.__get__(supervisor, WorkerSupervisor))
    launched = manager.dispatch_next(context)
    assert launched.job_id == second.job_id
    final_handle = manager._handles[launched.attempts[-1]["worker_execution_id"]]
    final_handle.wait(timeout=20)
    final = manager.refresh(context, second.job_id)
    assert final.state == JobState.FAILED
    assert len(final.attempts) == 1


def test_actual_cli_submit_and_list_use_typed_managed_dataset(tmp_path):
    root = Path(__file__).resolve().parents[3]
    source = tmp_path / "cli-source"
    good = source / "api_sample" / "train" / "good"
    good.mkdir(parents=True)
    for index in range(8):
        Image.new("RGB", (12, 12), (30 + index, 70, 100)).save(good / f"{index}.png")
    managed = tmp_path / "cli-managed"
    imported = import_dataset(DatasetImportRequest(source, "folder", managed, "train_only_anomaly"))
    validation = validate_managed_dataset(ManagedDatasetValidationRequest(managed, imported.import_id, "train_only_anomaly"))
    assert validation.state == "VALIDATED" and validation.validation_id
    cache = tmp_path / "cli-cache"
    cache.mkdir()
    database = tmp_path / "cli-jobs.sqlite"
    common = ["--database", str(database), "--worker-root", str(tmp_path / "cli-workers"),
              "--managed-root", str(managed), "--torch-hub-cache", str(cache),
              "--python", sys.executable, "--namespace", "cli-test", "--principal", "cli-operator"]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(root / "src"), str(root))), PYTHONDONTWRITEBYTECODE="1")
    submit = subprocess.run([sys.executable, str(root / "scripts" / "manage_training_jobs.py"), *common,
                             "submit", "--import-id", imported.import_id, "--validation-id", validation.validation_id,
                             "--idempotency-key", "cli-submit-1"], env=env, capture_output=True, text=True,
                            timeout=45, shell=False)
    assert submit.returncode == 0, submit.stderr
    submitted = json.loads(submit.stdout)
    assert submitted["state"] == "QUEUED"
    listing = subprocess.run([sys.executable, str(root / "scripts" / "manage_training_jobs.py"), *common, "list"],
                             env=env, capture_output=True, text=True, timeout=30, shell=False)
    assert listing.returncode == 0, listing.stderr
    items = json.loads(listing.stdout)
    assert len(items) == 1 and items[0]["job_id"] == submitted["job_id"]

    cancel = subprocess.run([sys.executable, str(root / "scripts" / "manage_training_jobs.py"), *common,
                             "cancel", submitted["job_id"]], env=env, capture_output=True, text=True,
                            timeout=30, shell=False)
    assert cancel.returncode == 0, cancel.stderr
    assert json.loads(cancel.stdout)["state"] == "CANCELLED"
    repo = TrainingJobRepository(database)
    context = local_operator_context("cli-operator", "cli-test")
    assert TrainingJobManager(repo, object(), namespace="cli-test").get(context, submitted["job_id"]).state == "CANCELLED"

    retry = subprocess.run([sys.executable, str(root / "scripts" / "manage_training_jobs.py"), *common,
                             "retry", submitted["job_id"]], env=env, capture_output=True, text=True,
                            timeout=30, shell=False)
    assert retry.returncode == 0, retry.stderr
    assert json.loads(retry.stdout)["state"] == "QUEUED"
    assert TrainingJobManager(TrainingJobRepository(database), object(), namespace="cli-test").get(
        context, submitted["job_id"]).state == "QUEUED"

    reconcile = subprocess.run([sys.executable, str(root / "scripts" / "manage_training_jobs.py"), *common,
                                 "reconcile"], env=env, capture_output=True, text=True, timeout=30, shell=False)
    assert reconcile.returncode == 0, reconcile.stderr
    reconciled = json.loads(reconcile.stdout)
    assert len(reconciled) == 1 and reconciled[0]["job_id"] == submitted["job_id"]
    assert reconciled[0]["state"] == "QUEUED"
    assert TrainingJobManager(TrainingJobRepository(database), object(), namespace="cli-test").get(
        context, submitted["job_id"]).state == "QUEUED"
