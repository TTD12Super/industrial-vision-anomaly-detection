from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading

import pytest

from mvtec_system.training import TrainingConfig
from mvtec_system.training_jobs import (
    AuthorizationContext,
    JobError,
    JobState,
    TrainingJobManager,
    TrainingJobPolicy,
    TrainingJobRepository,
    TrainingJobRequest,
    local_operator_context,
)


def _context(principal="alice"):
    return local_operator_context(principal, "test-ns")


def _request(key="key-1", import_id="a" * 32, validation_id="b" * 32):
    return TrainingJobRequest(import_id, validation_id, key, TrainingConfig(batch_size=2))


@dataclass
class _Receipt:
    worker_execution_id: str
    state: str
    request_fingerprint: str = "f" * 64
    started_at_utc: str = "2026-12-02T00:00:00+00:00"
    updated_at_utc: str = "2026-12-02T00:00:01+00:00"
    process_identity: dict | None = None
    latest_stage: str | None = "request_validation"
    child_exit_code: int | None = None
    candidate: dict | None = None
    error: dict | None = None
    resource_summary: dict | None = None
    result: dict | None = None


class _Supervisor:
    class Config:
        worker_root = Path("D:/jobs/workers")

    config = Config()

    def __init__(self):
        self.receipts = {}
        self.launches = []
        self.stops = []

    def _validate_roots(self):
        return (Path("D:/jobs/workers"), Path("D:/jobs/managed"), Path("D:/jobs/cache"), Path("python.exe"), ())

    def _parent_gate(self, *_args):
        return {"import_content_fingerprint": "1" * 64, "import_manifest_sha256": "2" * 64,
                "dataset_spec_fingerprint": "3" * 64, "policy_identity": "4" * 64}

    def launch(self, import_id, validation_id, training, *, worker_execution_id, job_request_fingerprint=None):
        self.launches.append((import_id, validation_id, worker_execution_id))
        receipt = _Receipt(worker_execution_id, "RUNNING")
        self.receipts[worker_execution_id] = receipt
        return type("Handle", (), {"poll": lambda _self: receipt, "request_stop": lambda _self: self.stops.append(worker_execution_id)})()

    def inspect(self, worker_id):
        if worker_id not in self.receipts:
            from mvtec_system.training_worker import WorkerError
            raise WorkerError("EXECUTION_RECORD_MISSING", "missing")
        return self.receipts[worker_id]

    def reconcile(self, worker_id):
        return self.inspect(worker_id)


def _manager(tmp_path, *, maximum_queued_jobs=10, maximum_attempts=3, database=None, namespace="test-ns",
             busy_timeout_seconds=0.1):
    supervisor = _Supervisor()
    repo = TrainingJobRepository(database or (tmp_path / "jobs.sqlite"),
                                 busy_timeout_seconds=busy_timeout_seconds)
    manager = TrainingJobManager(repo, supervisor, namespace=namespace,
                                 policy=TrainingJobPolicy(maximum_queued_jobs=maximum_queued_jobs,
                                                          maximum_attempts=maximum_attempts))
    manager._validate_request = lambda request: (
        {"import_id": request.import_id, "validation_id": request.validation_id,
         "import_content_fingerprint": "1" * 64, "import_manifest_sha256": "2" * 64,
         "dataset_spec_fingerprint": "3" * 64, "validation_policy_identity": "4" * 64,
         "training_config": __import__("mvtec_system.training_worker", fromlist=["_training_config_dict"])._training_config_dict(request.training_config),
         "deployment_authorized": False},
        __import__("mvtec_system.training_jobs", fromlist=["_sha"])._sha({
            "import_id": request.import_id, "validation_id": request.validation_id,
            "import_content_fingerprint": "1" * 64, "import_manifest_sha256": "2" * 64,
            "dataset_spec_fingerprint": "3" * 64, "validation_policy_identity": "4" * 64,
            "training_config": __import__("mvtec_system.training_worker", fromlist=["_training_config_dict"])._training_config_dict(request.training_config),
            "deployment_authorized": False}),
    )
    return manager, repo, supervisor


def test_sqlite_schema_reopens_and_preserves_job_and_attempt_history(tmp_path):
    manager, repo, _supervisor = _manager(tmp_path)
    job = manager.submit(_context(), _request())
    reopened = TrainingJobRepository(repo.database)
    assert reopened.get_job_row(job.job_id)["state"] == "QUEUED"
    assert reopened.snapshot()["schema"] == "inspectra-training-jobs-v1"


def test_unsupported_schema_fails_closed_without_reset(tmp_path):
    path = tmp_path / "jobs.sqlite"
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE job_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    connection.execute("INSERT INTO job_meta VALUES('schema','future-v99')")
    connection.commit(); connection.close()
    with pytest.raises(JobError, match="unsupported"):
        TrainingJobRepository(path)
    assert sqlite3.connect(path).execute("SELECT value FROM job_meta WHERE key='schema'").fetchone()[0] == "future-v99"


def test_submission_idempotency_survives_manager_restart_and_conflict(tmp_path):
    manager, repo, _ = _manager(tmp_path)
    first = manager.submit(_context(), _request())
    restarted = TrainingJobManager(TrainingJobRepository(repo.database), manager.supervisor, namespace="test-ns")
    assert restarted.submit(_context(), _request()).job_id == first.job_id
    with pytest.raises(JobError) as error:
        restarted.submit(_context(), _request(import_id="c" * 32))
    assert error.value.code == "IDEMPOTENCY_CONFLICT"


def test_concurrent_identical_submissions_create_one_job(tmp_path):
    manager, repo, supervisor = _manager(tmp_path, busy_timeout_seconds=5.0)
    barrier = threading.Barrier(8)
    ids, failures = [], []
    def submit():
        try:
            barrier.wait()
            ids.append(manager.submit(_context(), _request()).job_id)
        except Exception as exc:  # captured for assertion in main thread
            failures.append(exc)
    threads = [threading.Thread(target=submit) for _ in range(8)]
    for thread in threads: thread.start()
    for thread in threads: thread.join(10)
    assert not failures
    assert len(set(ids)) == 1
    assert len(repo.snapshot()["jobs"]) == 1
    dispatched = manager.dispatch_next(_context())
    assert dispatched.job_id == ids[0]
    assert len(supervisor.launches) == 1


def test_concurrent_distinct_submissions_cannot_exceed_queue_capacity(tmp_path):
    manager, repo, _ = _manager(tmp_path, maximum_queued_jobs=3)
    barrier = threading.Barrier(7)
    accepted, rejected = [], []
    def submit(index):
        try:
            barrier.wait()
            accepted.append(manager.submit(_context(), _request(f"key-{index}", import_id=f"{index:032x}")))
        except JobError as exc:
            rejected.append(exc.code)
    threads = [threading.Thread(target=submit, args=(i,)) for i in range(7)]
    for thread in threads: thread.start()
    for thread in threads: thread.join(15)
    assert len(accepted) == 3
    assert rejected.count("QUEUE_FULL") == 4
    assert len(repo.snapshot()["jobs"]) == 3


def test_fifo_dispatch_claims_one_job_and_associates_preallocated_worker_id(tmp_path):
    manager, _repo, supervisor = _manager(tmp_path)
    first = manager.submit(_context(), _request("first"))
    second = manager.submit(_context(), _request("second", import_id="c" * 32))
    dispatched = manager.dispatch_next(_context())
    assert dispatched.job_id == first.job_id
    assert dispatched.state == JobState.RUNNING
    assert dispatched.attempts[0]["worker_execution_id"] == supervisor.launches[0][2]
    assert manager.get(_context(), second.job_id).state == JobState.QUEUED
    with pytest.raises(JobError) as error:
        manager.dispatch_next(_context())
    assert error.value.code == "ACTIVE_WORKER_LIMIT"


def test_queued_cancellation_is_atomic_and_never_launches(tmp_path):
    manager, _repo, supervisor = _manager(tmp_path)
    job = manager.submit(_context(), _request())
    cancelled = manager.cancel(_context(), job.job_id)
    assert cancelled.state == JobState.CANCELLED
    assert manager.dispatch_next(_context()) is None
    assert not supervisor.launches


def test_cross_principal_inspection_and_cancel_are_denied(tmp_path):
    manager, _repo, supervisor = _manager(tmp_path)
    job = manager.submit(_context("alice"), _request())
    with pytest.raises(JobError) as error:
        manager.get(_context("bob"), job.job_id)
    assert error.value.code == "FORBIDDEN"
    with pytest.raises(JobError) as error:
        manager.cancel(_context("bob"), job.job_id)
    assert error.value.code == "FORBIDDEN"
    running = manager.dispatch_next(_context("alice"))
    wid = running.attempts[0]["worker_execution_id"]
    supervisor.receipts[wid] = _Receipt(wid, "FAILED", error={"code": "CONTROLLED_FAILURE", "message": "controlled"})
    manager._persist_receipt(job.job_id, running.attempts[0]["attempt_id"], "FAILED", supervisor.receipts[wid])
    with pytest.raises(JobError) as error:
        manager.retry(_context("bob"), job.job_id)
    assert error.value.code == "FORBIDDEN"


def test_unissued_or_payload_forged_authorization_is_rejected(tmp_path):
    manager, _repo, _ = _manager(tmp_path)
    forged = AuthorizationContext("alice", "test-ns", frozenset({"submit", "admin"}), object())
    with pytest.raises(JobError) as error:
        manager.submit(forged, _request())
    assert error.value.code == "UNTRUSTED_AUTHORIZATION_CONTEXT"


def test_principal_listing_isolated(tmp_path):
    manager, _repo, _ = _manager(tmp_path)
    a = manager.submit(_context("alice"), _request("alice"))
    manager.submit(_context("bob"), _request("bob", import_id="c" * 32))
    assert [job.job_id for job in manager.list(_context("alice"))] == [a.job_id]


def test_running_cancel_records_request_and_calls_owned_handle(tmp_path):
    manager, _repo, supervisor = _manager(tmp_path)
    job = manager.submit(_context(), _request())
    running = manager.dispatch_next(_context())
    cancelled = manager.cancel(_context(), job.job_id)
    assert cancelled.state == JobState.CANCEL_REQUESTED
    assert supervisor.stops == [running.attempts[0]["worker_execution_id"]]


def test_retry_creates_a_new_attempt_after_resolved_failure(tmp_path, monkeypatch):
    import mvtec_system.training_jobs as module
    manager, _repo, supervisor = _manager(tmp_path)
    job = manager.submit(_context(), _request())
    running = manager.dispatch_next(_context())
    wid = running.attempts[0]["worker_execution_id"]
    supervisor.receipts[wid] = _Receipt(wid, "FAILED", error={"code": "CONTROLLED_FAILURE", "message": "controlled"})
    manager._persist_receipt(job.job_id, running.attempts[0]["attempt_id"], "FAILED", supervisor.receipts[wid])
    manager._handles.pop(wid, None)  # Simulate manager restart; recovery uses supervisor reconciliation.
    retried = manager.retry(_context(), job.job_id)
    assert retried.state == JobState.QUEUED
    assert len(retried.attempts) == 1
    next_run = manager.dispatch_next(_context())
    assert len(next_run.attempts) == 2
    assert next_run.attempts[0]["worker_execution_id"] != next_run.attempts[1]["worker_execution_id"]


def test_attempt_limit_rejects_retry(tmp_path):
    manager, _repo, supervisor = _manager(tmp_path, maximum_attempts=1)
    job = manager.submit(_context(), _request())
    running = manager.dispatch_next(_context())
    wid = running.attempts[0]["worker_execution_id"]
    supervisor.receipts[wid] = _Receipt(wid, "FAILED", error={"code": "CONTROLLED_FAILURE", "message": "controlled"})
    manager._persist_receipt(job.job_id, running.attempts[0]["attempt_id"], "FAILED", supervisor.receipts[wid])
    with pytest.raises(JobError) as error:
        manager.retry(_context(), job.job_id)
    assert error.value.code == "ATTEMPT_LIMIT"


def test_failed_launch_is_unresolved_and_not_automatically_relaunched(tmp_path):
    manager, repo, _ = _manager(tmp_path)
    manager.submit(_context(), _request())
    manager.supervisor.launch = lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("simulated launch boundary"))
    result = manager.dispatch_next(_context())
    assert result.state == JobState.UNRESOLVED
    assert len(result.attempts) == 1
    with pytest.raises(JobError):
        manager.dispatch_next(_context())
    assert len(repo.snapshot()["attempts"]) == 1


def test_unresolved_refresh_uses_reconciliation_and_stays_fail_closed(tmp_path, monkeypatch):
    from mvtec_system.training_worker import WorkerError
    manager, _repo, supervisor = _manager(tmp_path)
    job = manager.submit(_context(), _request())
    running = manager.dispatch_next(_context())
    attempt = running.attempts[0]
    manager._mark_unresolved(job.job_id, attempt["attempt_id"], "OWNERSHIP_UNRESOLVED", "Synthetic ambiguity.")
    inspected = []
    monkeypatch.setattr(supervisor, "inspect", lambda worker_id: inspected.append(worker_id) or supervisor.receipts[worker_id])
    monkeypatch.setattr(supervisor, "reconcile", lambda _worker_id: (_ for _ in ()).throw(
        WorkerError("PROCESS_OWNERSHIP_UNRESOLVED", "Synthetic ownership ambiguity.")))
    with pytest.raises(JobError) as error:
        manager.refresh(_context(), job.job_id)
    assert error.value.code == "PROCESS_OWNERSHIP_UNRESOLVED"
    assert manager.get(_context(), job.job_id).state == JobState.UNRESOLVED
    assert inspected == []


def test_refresh_missing_execution_evidence_is_typed_and_keeps_dispatch_blocked(tmp_path, monkeypatch):
    from mvtec_system.training_worker import WorkerError
    manager, repo, supervisor = _manager(tmp_path)
    job = manager.submit(_context(), _request())
    active = manager.dispatch_next(_context())
    attempt = active.attempts[0]
    manager._mark_unresolved(job.job_id, attempt["attempt_id"], "UNRESOLVED_PREVIOUS_EXECUTION", "Synthetic missing execution.")
    monkeypatch.setattr(supervisor, "reconcile", lambda _wid: (_ for _ in ()).throw(
        WorkerError("EXECUTION_RECORD_MISSING", "Synthetic missing evidence.")))

    with pytest.raises(JobError) as error:
        manager.refresh(_context(), job.job_id)

    assert error.value.code == "WORKER_EVIDENCE_UNAVAILABLE"
    assert attempt["worker_execution_id"] in error.value.message
    assert manager.get(_context(), job.job_id).state == JobState.UNRESOLVED
    with pytest.raises(JobError):
        manager.dispatch_next(_context())
    assert len(repo.snapshot()["attempts"]) == 1


def test_job_manager_terminalizes_only_verified_prelaunch_namespace_rejection(tmp_path, monkeypatch):
    from mvtec_system.training_worker import WorkerError
    manager, repo, supervisor = _manager(tmp_path)
    manager.submit(_context(), _request())
    supervisor.launch = lambda *_args, **_kwargs: (_ for _ in ()).throw(
        WorkerError("UNRESOLVED_PREVIOUS_EXECUTION", "Prior execution blocks namespace."))
    supervisor.inspect = lambda _wid: (_ for _ in ()).throw(WorkerError("EXECUTION_RECORD_MISSING", "missing"))
    monkeypatch.setattr(supervisor, "verified_prelaunch_rejection", lambda _wid, _fp: "UNRESOLVED_PREVIOUS_EXECUTION", raising=False)

    record = manager.dispatch_next(_context())

    assert record.state == JobState.FAILED
    assert record.error["code"] == "UNRESOLVED_PREVIOUS_EXECUTION"
    snapshot = repo.snapshot()
    assert snapshot["attempts"][0]["state"] == JobState.FAILED
    assert len(snapshot["attempts"]) == 1


def test_job_manager_keeps_missing_prelaunch_evidence_unresolved_and_blocks_retry(tmp_path, monkeypatch):
    from mvtec_system.training_worker import WorkerError
    manager, repo, supervisor = _manager(tmp_path)
    manager.submit(_context(), _request())
    supervisor.launch = lambda *_args, **_kwargs: (_ for _ in ()).throw(
        WorkerError("UNRESOLVED_PREVIOUS_EXECUTION", "Prior execution blocks namespace."))
    supervisor.inspect = lambda _wid: (_ for _ in ()).throw(WorkerError("EXECUTION_RECORD_MISSING", "missing"))
    monkeypatch.setattr(supervisor, "verified_prelaunch_rejection", lambda _wid, _fp: None, raising=False)

    record = manager.dispatch_next(_context())

    assert record.state == JobState.UNRESOLVED
    assert len(repo.snapshot()["attempts"]) == 1


def _missing_execution_recovery_fixture(tmp_path, monkeypatch, *, error_code="ORIGINAL_LAUNCH_FAILURE"):
    from mvtec_system import training_jobs as jobs_module
    from mvtec_system.training_worker import WorkerError

    manager, repo, supervisor = _manager(tmp_path)
    job = manager.submit(_context(), _request())
    started = manager.dispatch_next(_context())
    attempt = started.attempts[0]
    manager._mark_unresolved(job.job_id, attempt["attempt_id"], error_code, "preserved synthetic history")
    with repo.transaction_scope() as db:
        db.execute("UPDATE attempts SET launch_owner_json=? WHERE attempt_id=?",
                   (json.dumps({"pid": 99999999, "creation_filetime": 1}), attempt["attempt_id"]))
    worker_root = tmp_path / "workers"
    (worker_root / "executions").mkdir(parents=True)
    (worker_root / "candidates").mkdir()
    supervisor.config.worker_root = worker_root
    supervisor.reconcile = lambda _wid: (_ for _ in ()).throw(
        WorkerError("EXECUTION_RECORD_MISSING", "execution record is missing"))
    monkeypatch.setattr(jobs_module, "_identity_is_alive", lambda _owner: False)
    return manager, repo, supervisor, job.job_id, attempt


def test_recover_keeps_legacy_missing_execution_unresolved_and_preserves_history(tmp_path, monkeypatch):
    manager, repo, supervisor, job_id, attempt = _missing_execution_recovery_fixture(tmp_path, monkeypatch)
    supervisor.verified_prelaunch_rejection = lambda *_args: None

    manager.recover(_context())
    first = manager.get(_context(), job_id)
    first_updated = first.updated_at_utc
    manager.recover(_context())
    second = manager.get(_context(), job_id)

    assert first.state == second.state == JobState.UNRESOLVED
    assert second.updated_at_utc == first_updated
    assert first.error["code"] == second.error["code"] == "ORIGINAL_LAUNCH_FAILURE"
    assert second.attempts[0]["worker_execution_id"] == attempt["worker_execution_id"]
    assert second.attempts[0]["error"] == {"code": "ORIGINAL_LAUNCH_FAILURE", "message": "preserved synthetic history"}
    assert len(repo.snapshot()["attempts"]) == 1
    with pytest.raises(JobError):
        manager.retry(_context(), job_id)
    with pytest.raises(JobError):
        manager.dispatch_next(_context())
    assert len(repo.snapshot()["attempts"]) == 1


def test_recover_terminalizes_only_verified_identity_bound_prelaunch_rejection(tmp_path, monkeypatch):
    from mvtec_system.training_worker import WorkerSupervisor, WorkerSupervisorConfig

    manager, repo, _fake, job_id, attempt = _missing_execution_recovery_fixture(
        tmp_path, monkeypatch, error_code="UNRESOLVED_PREVIOUS_EXECUTION")
    worker_root = manager.supervisor.config.worker_root
    actual = WorkerSupervisor(WorkerSupervisorConfig(
        worker_root=worker_root, managed_root=tmp_path / "managed", torch_hub_cache=tmp_path / "cache",
        protected_roots=(), minimum_available_memory_bytes=1, minimum_free_disk_bytes=1,
    ))
    from mvtec_system.training_worker import WorkerError
    actual.reconcile = lambda _wid: (_ for _ in ()).throw(
        WorkerError("EXECUTION_RECORD_MISSING", "execution record is missing"))
    (worker_root / "launch-intents").mkdir()
    intent = {
        "schema": "inspectra-worker-launch-intent-v1",
        "worker_execution_id": attempt["worker_execution_id"],
        "request_fingerprint": attempt["request_fingerprint"],
        "job_request_fingerprint": attempt["request_fingerprint"],
        "namespace_id": actual._namespace_id,
        "phase": "NAMESPACE_REJECTED",
        "rejection_code": "UNRESOLVED_PREVIOUS_EXECUTION",
    }
    (worker_root / "launch-intents" / f"{attempt['worker_execution_id']}.json").write_text(
        json.dumps(intent), encoding="utf-8")
    assert actual.verified_prelaunch_rejection(
        attempt["worker_execution_id"], attempt["request_fingerprint"]) == "UNRESOLVED_PREVIOUS_EXECUTION"
    assert manager._execution_directory_confirmed_absent(attempt["worker_execution_id"])
    manager.supervisor = actual

    manager.recover(_context())

    record = manager.get(_context(), job_id)
    stored_attempt = repo.snapshot()["attempts"][0]
    assert record.state == stored_attempt["state"] == JobState.FAILED
    assert record.error["code"] == record.attempts[0]["error"]["code"] == "UNRESOLVED_PREVIOUS_EXECUTION"
    assert stored_attempt["worker_execution_id"] == attempt["worker_execution_id"]
    assert record.attempts[0]["request_fingerprint"] == attempt["request_fingerprint"]


@pytest.mark.parametrize("intent_kind", ["missing", "mismatched", "pending", "conflicting"])
def test_recover_keeps_unverified_or_conflicting_launch_intent_unresolved(tmp_path, monkeypatch, intent_kind):
    from mvtec_system.training_worker import WorkerSupervisor, WorkerSupervisorConfig

    manager, repo, _fake, job_id, attempt = _missing_execution_recovery_fixture(
        tmp_path, monkeypatch, error_code="UNRESOLVED_PREVIOUS_EXECUTION")
    worker_root = manager.supervisor.config.worker_root
    actual = WorkerSupervisor(WorkerSupervisorConfig(
        worker_root=worker_root, managed_root=tmp_path / "managed", torch_hub_cache=tmp_path / "cache",
        protected_roots=(), minimum_available_memory_bytes=1, minimum_free_disk_bytes=1,
    ))
    from mvtec_system.training_worker import WorkerError
    actual.reconcile = lambda _wid: (_ for _ in ()).throw(
        WorkerError("EXECUTION_RECORD_MISSING", "execution record is missing"))
    if intent_kind != "missing":
        (worker_root / "launch-intents").mkdir()
        phase = "SPAWN_REQUESTED" if intent_kind == "pending" else "NAMESPACE_REJECTED"
        intent = {
            "schema": "inspectra-worker-launch-intent-v1",
            "worker_execution_id": attempt["worker_execution_id"],
            "request_fingerprint": attempt["request_fingerprint"],
            "job_request_fingerprint": "0" * 64 if intent_kind == "mismatched" else attempt["request_fingerprint"],
            "namespace_id": actual._namespace_id,
            "phase": phase,
            "rejection_code": "UNRESOLVED_PREVIOUS_EXECUTION",
        }
        (worker_root / "launch-intents" / f"{attempt['worker_execution_id']}.json").write_text(
            json.dumps(intent), encoding="utf-8")
    if intent_kind == "conflicting":
        (worker_root / "executions" / attempt["worker_execution_id"]).mkdir()
    manager.supervisor = actual

    manager.recover(_context())

    record = manager.get(_context(), job_id)
    stored_attempt = repo.snapshot()["attempts"][0]
    assert record.state == stored_attempt["state"] == JobState.UNRESOLVED
    assert record.error["code"] == record.attempts[0]["error"]["code"] == "UNRESOLVED_PREVIOUS_EXECUTION"
    assert stored_attempt["worker_execution_id"] == attempt["worker_execution_id"]


@pytest.mark.parametrize("failure", [PermissionError("denied"), OSError("I/O error"), "redirected"])
def test_recover_keeps_inaccessible_execution_storage_unresolved(tmp_path, monkeypatch, failure):
    from mvtec_system import training_jobs as jobs_module
    manager, repo, supervisor, job_id, attempt = _missing_execution_recovery_fixture(tmp_path, monkeypatch)
    supervisor.verified_prelaunch_rejection = lambda *_args: "UNRESOLVED_PREVIOUS_EXECUTION"
    target = supervisor.config.worker_root / "executions"
    original_lstat = Path.lstat

    def failing_lstat(path):
        if path == target and failure != "redirected":
            raise failure
        return original_lstat(path)

    monkeypatch.setattr(Path, "lstat", failing_lstat)
    if failure == "redirected":
        monkeypatch.setattr(jobs_module.os.path, "isjunction", lambda path: Path(path) == target, raising=False)
    manager.recover(_context())
    record = manager.get(_context(), job_id)
    assert record.state == repo.snapshot()["attempts"][0]["state"] == JobState.UNRESOLVED
    assert record.error["code"] == "ORIGINAL_LAUNCH_FAILURE"
    assert repo.snapshot()["attempts"][0]["worker_execution_id"] == attempt["worker_execution_id"]


def test_untrusted_synthetic_quiescence_evidence_does_not_unblock_unresolved_job(tmp_path):
    from mvtec_system.maintenance_quiescence import (
        ProcessObservation, QuiescenceEvidenceError, capture_storage_identity, _seal_certificate,
    )

    manager, repo, _supervisor = _manager(tmp_path)
    job = manager.submit(_context(), _request())
    started = manager.dispatch_next(_context())
    attempt = started.attempts[0]
    manager._mark_unresolved(job.job_id, attempt["attempt_id"], "HISTORICAL_UNKNOWN", "preserved")
    root = tmp_path / "workers"
    (root / "executions").mkdir(parents=True)
    (root / "candidates").mkdir()
    storage = capture_storage_identity(root, attempt["worker_execution_id"], attempt["request_fingerprint"],
                                       "test-ebs-uuid")
    cert = _seal_certificate(
        job_id=job.job_id, attempt_id=attempt["attempt_id"],
        worker_execution_id=attempt["worker_execution_id"], namespace="test-ns",
        request_fingerprint=attempt["request_fingerprint"], storage_identity=storage,
        state_fingerprint=repo.quiescence_state_fingerprint(attempt["attempt_id"]),
        observation=ProcessObservation("boot-test", "2026-12-22T00:00:00Z", "c" * 64, True, ()),
        test_only=True,
    )

    with pytest.raises(QuiescenceEvidenceError):
        repo.store_quiescence_certificate(cert)

    record = manager.get(_context(), job.job_id)
    saved = repo.quiescence_certificate(attempt["attempt_id"])
    assert saved is None
    assert record.state == record.attempts[0]["state"] == JobState.UNRESOLVED
    assert record.error["code"] == "HISTORICAL_UNKNOWN"
    with pytest.raises(JobError):
        manager.retry(_context(), job.job_id)
    with pytest.raises(JobError):
        manager.dispatch_next(_context())
    assert len(repo.snapshot()["attempts"]) == 1


@pytest.mark.parametrize("candidate_conflict", [False, True])
def test_job_manager_uses_real_supervisor_namespace_rejection_evidence(tmp_path_factory, monkeypatch, candidate_conflict):
    from mvtec_system.training_worker import WorkerError, WorkerSupervisor, WorkerSupervisorConfig
    tmp_path = tmp_path_factory.mktemp("jr")
    manager, repo, _stub = _manager(tmp_path)
    worker_root = tmp_path / "workers"
    managed = tmp_path / "managed"
    cache = tmp_path / "cache"
    worker_root.mkdir()
    managed.mkdir()
    cache.mkdir()
    supervisor = WorkerSupervisor(WorkerSupervisorConfig(
        worker_root=worker_root, managed_root=managed, torch_hub_cache=cache,
        protected_roots=(), minimum_available_memory_bytes=1, minimum_free_disk_bytes=1,
    ))
    monkeypatch.setattr(supervisor, "_validate_roots",
                        lambda: (worker_root, managed, cache, Path(sys.executable), ()))
    monkeypatch.setattr(supervisor, "_parent_gate", lambda *_args: {
        "import_content_fingerprint": "1" * 64, "import_manifest_sha256": "2" * 64,
        "dataset_spec_fingerprint": "3" * 64, "policy_identity": "4" * 64,
    })
    monkeypatch.setattr(supervisor, "_assert_namespace_reconciled",
                        lambda _root: (_ for _ in ()).throw(WorkerError(
                            "UNRESOLVED_PREVIOUS_EXECUTION", "Prior execution blocks namespace.")))
    manager.supervisor = supervisor
    manager.submit(_context(), _request())
    original_inspect = supervisor.inspect

    def inspect(worker_id):
        if candidate_conflict:
            (worker_root / "candidates" / worker_id).mkdir(parents=True, exist_ok=True)
        return original_inspect(worker_id)

    monkeypatch.setattr(supervisor, "inspect", inspect)
    result = manager.dispatch_next(_context())

    snapshot = repo.snapshot()
    if candidate_conflict:
        assert result.state == JobState.UNRESOLVED
        assert snapshot["attempts"][0]["state"] == JobState.UNRESOLVED
    else:
        assert result.state == JobState.FAILED, result.error
        assert result.error["code"] == "UNRESOLVED_PREVIOUS_EXECUTION"
        assert snapshot["attempts"][0]["state"] == JobState.FAILED
    assert len(snapshot["attempts"]) == 1


def test_delayed_worker_receipt_cannot_regress_terminal_job_state(tmp_path):
    manager, repo, supervisor = _manager(tmp_path)
    job = manager.submit(_context(), _request())
    running = manager.dispatch_next(_context())
    attempt = running.attempts[0]
    failed = _Receipt(attempt["worker_execution_id"], "FAILED", error={"code": "CONTROLLED_FAILURE", "message": "controlled"})
    manager._persist_receipt(job.job_id, attempt["attempt_id"], JobState.FAILED.value, failed)
    stale = _Receipt(attempt["worker_execution_id"], "RUNNING")
    manager._persist_receipt(job.job_id, attempt["attempt_id"], JobState.RUNNING.value, stale)
    assert manager.get(_context(), job.job_id).state == JobState.FAILED
    assert repo.attempts_for(job.job_id)[0]["state"] == JobState.FAILED
    assert supervisor.launches


def test_terminal_refresh_reconciles_candidate_even_when_owned_handle_exists(tmp_path, monkeypatch):
    manager, _repo, supervisor = _manager(tmp_path)
    job = manager.submit(_context(), _request())
    running = manager.dispatch_next(_context())
    attempt = running.attempts[0]
    wid = attempt["worker_execution_id"]
    failed = _Receipt(wid, "FAILED", error={"code": "CONTROLLED_FAILURE", "message": "controlled"})
    supervisor.receipts[wid] = failed
    manager._persist_receipt(job.job_id, attempt["attempt_id"], JobState.FAILED.value, failed)
    handle = manager._handles[wid]
    monkeypatch.setattr(handle, "poll", lambda: pytest.fail("terminal refresh used a stale handle snapshot"))
    reconciled = []
    original = supervisor.reconcile
    monkeypatch.setattr(supervisor, "reconcile", lambda worker_id: reconciled.append(worker_id) or original(worker_id))
    assert manager.refresh(_context(), job.job_id).state == JobState.FAILED
    assert reconciled == [wid]


@pytest.mark.parametrize("case", ["worker_mismatch", "missing_candidate", "pair_incompatible", "deployment_authorized"],
                         ids=["foreign-worker", "missing-candidate", "pair-incompatible", "forged-deployment"])
def test_unverified_success_receipt_never_completes_job(tmp_path, case):
    manager, repo, _supervisor = _manager(tmp_path)
    job = manager.submit(_context(), _request())
    running = manager.dispatch_next(_context())
    attempt = running.attempts[0]
    wid = attempt["worker_execution_id"]
    receipt = _Receipt(wid, "SUCCEEDED")
    receipt.request_fingerprint = job.request_fingerprint
    receipt.result = {
        "worker_execution_id": "f" * 32 if case == "worker_mismatch" else wid,
        "request_fingerprint": job.request_fingerprint,
        "import_id": job.request["import_id"],
        "validation_id": job.request["validation_id"],
        "expected_import_content_fingerprint": job.request["import_content_fingerprint"],
        "expected_dataset_spec_fingerprint": job.request["dataset_spec_fingerprint"],
        "orchestrator_result": {
            "status": "passed", "completion_state": "complete", "execution_id": "e" * 32,
            "import_id": job.request["import_id"], "validation_id": job.request["validation_id"],
            "dataset_spec_fingerprint": job.request["dataset_spec_fingerprint"],
            "deployment_authorized": False,
        },
    }
    if case != "missing_candidate":
        receipt.candidate = {
            "candidate_execution_id": "e" * 32,
            "candidate_relative_path": "candidates/" + "e" * 32,
            "deployment_authorized": case == "deployment_authorized",
            "manifest_sha256": {"exact_knn": "1" * 64, "raw_patchcore": "2" * 64},
            "bundle_verification": {
                "exact_knn": {"verification_status": "passed"},
                "raw_patchcore": {"verification_status": "passed"},
                "pair": {"status": "failed" if case == "pair_incompatible" else "passed"},
            },
        }
    manager._persist_receipt(job.job_id, attempt["attempt_id"], JobState.SUCCEEDED.value, receipt)
    assert manager.get(_context(), job.job_id).state == JobState.UNRESOLVED
    assert repo.attempts_for(job.job_id)[0]["candidate_integrity"] != "verified"


def test_request_schema_rejects_bad_ids_and_keys_before_storage(tmp_path):
    manager, _repo, _ = _manager(tmp_path)
    with pytest.raises(JobError):
        manager.submit(_context(), _request("bad/key"))
    with pytest.raises(JobError):
        manager.submit(_context(), _request(import_id="../" + "a" * 28))


def test_explicit_job_reconciliation_resolves_stopped_no_result_and_allows_retry_dispatch(tmp_path):
    manager, _repo, supervisor = _manager(tmp_path)
    job = manager.submit(_context(), _request())
    running = manager.dispatch_next(_context())
    attempt = running.attempts[0]
    worker_id = attempt["worker_execution_id"]
    receipt = supervisor.receipts[worker_id]
    receipt.state = "UNRESOLVED"
    receipt.error = {"code": "CANDIDATE_OR_RESULT_UNRESOLVED", "message": "Synthetic confirmed-stop fixture."}
    manager._mark_unresolved(job.job_id, attempt["attempt_id"], "CANDIDATE_OR_RESULT_UNRESOLVED", "Synthetic fixture.")

    def resolve(_worker_id):
        receipt.state = "INTERRUPTED"
        receipt.error = {"code": "OPERATOR_RECONCILED_INTERRUPTED", "message": "No result or candidate receipt."}
        return receipt
    supervisor.resolve_interrupted = resolve

    reconciled = manager.reconcile_job(_context(), job.job_id)
    assert reconciled.state == JobState.INTERRUPTED
    retried = manager.retry(_context(), job.job_id)
    assert retried.state == JobState.QUEUED
    relaunched = manager.dispatch_next(_context())
    assert relaunched.state == JobState.RUNNING
    assert len(relaunched.attempts) == 2
    assert relaunched.attempts[0]["worker_execution_id"] != relaunched.attempts[1]["worker_execution_id"]


def test_terminal_cancellation_is_noop(tmp_path):
    manager, _repo, _ = _manager(tmp_path)
    job = manager.submit(_context(), _request())
    cancelled = manager.cancel(_context(), job.job_id)
    assert manager.cancel(_context(), job.job_id).state == cancelled.state == "CANCELLED"


def test_sqlite_transactions_rollback_and_foreign_keys_are_enforced(tmp_path):
    _manager_obj, repo, _ = _manager(tmp_path)
    with pytest.raises(RuntimeError):
        with repo.transaction_scope() as db:
            db.execute("INSERT INTO jobs(job_id,namespace,principal_id,idempotency_key,request_fingerprint,request_json,state,sequence,submitted_at_utc,updated_at_utc) VALUES('j','n','p','k','f','{}','QUEUED',1,'t','t')")
            raise RuntimeError("injected transaction failure")
    assert repo.snapshot()["jobs"] == []
    with pytest.raises(sqlite3.IntegrityError):
        with repo.transaction_scope() as db:
            db.execute("INSERT INTO attempts(attempt_id,job_id,ordinal,state,worker_execution_id,request_fingerprint,launch_owner_json,created_at_utc,updated_at_utc) VALUES('a','missing',1,'LAUNCHING','w','f','{}','t','t')")


def test_independent_managers_cannot_dispatch_same_queued_job(tmp_path):
    manager, repo, supervisor = _manager(tmp_path)
    other = TrainingJobManager(TrainingJobRepository(repo.database), supervisor,
                               namespace="test-ns", policy=manager.policy)
    other._validate_request = manager._validate_request
    manager.submit(_context(), _request())
    barrier = threading.Barrier(2)
    outcomes = []
    def run(instance):
        barrier.wait()
        try:
            outcomes.append(instance.dispatch_next(_context()).state)
        except JobError as exc:
            outcomes.append(exc.code)
    threads = [threading.Thread(target=run, args=(instance,)) for instance in (manager, other)]
    for thread in threads: thread.start()
    for thread in threads: thread.join(10)
    assert len(supervisor.launches) == 1
    assert len(repo.snapshot()["attempts"]) == 1
    assert "ACTIVE_WORKER_LIMIT" in outcomes


def test_stale_queued_job_fails_before_any_worker_launch(tmp_path):
    manager, _repo, supervisor = _manager(tmp_path)
    job = manager.submit(_context(), _request())
    valid = manager._validate_request
    manager._validate_request = lambda request: (valid(request)[0], "0" * 64)
    result = manager.dispatch_next(_context())
    assert result.job_id == job.job_id
    assert result.state == JobState.FAILED
    assert result.error["code"] == "STALE_JOB_INPUT"
    assert not supervisor.launches


def test_stale_validation_at_submission_is_rejected_before_storage(tmp_path):
    manager, repo, _supervisor = _manager(tmp_path)
    def stale(_request):
        raise JobError("VALIDATION_NOT_CURRENT", "Synthetic stale validation fixture.")
    manager._validate_request = stale
    with pytest.raises(JobError) as error:
        manager.submit(_context(), _request())
    assert error.value.code == "VALIDATION_NOT_CURRENT"
    assert repo.snapshot()["jobs"] == []


def test_retry_rejects_unresolved_worker_without_new_attempt(tmp_path):
    manager, repo, _supervisor = _manager(tmp_path)
    job = manager.submit(_context(), _request())
    running = manager.dispatch_next(_context())
    manager._mark_unresolved(job.job_id, running.attempts[0]["attempt_id"],
                             "PROCESS_OWNERSHIP_UNRESOLVED", "Synthetic unresolved ownership fixture.")
    with pytest.raises(JobError) as error:
        manager.retry(_context(), job.job_id)
    assert error.value.code == "JOB_NOT_RETRYABLE"
    assert len(repo.snapshot()["attempts"]) == 1


def test_retry_rejects_changed_dataset_identity_without_new_attempt(tmp_path):
    manager, repo, supervisor = _manager(tmp_path)
    job = manager.submit(_context(), _request())
    running = manager.dispatch_next(_context())
    wid = running.attempts[0]["worker_execution_id"]
    supervisor.receipts[wid] = _Receipt(wid, "FAILED", error={"code": "CONTROLLED_FAILURE", "message": "controlled"})
    manager._persist_receipt(job.job_id, running.attempts[0]["attempt_id"], "FAILED", supervisor.receipts[wid])
    manager._handles.pop(wid, None)
    manager._validate_request = lambda _request: ({}, "f" * 64)
    with pytest.raises(JobError) as error:
        manager.retry(_context(), job.job_id)
    assert error.value.code == "STALE_JOB_INPUT"
    assert len(repo.snapshot()["attempts"]) == 1


def test_cancel_dispatch_race_never_loses_job_or_creates_duplicate_worker(tmp_path):
    manager, _repo, supervisor = _manager(tmp_path)
    job = manager.submit(_context(), _request())
    barrier = threading.Barrier(2)
    result = {}
    def dispatch():
        barrier.wait()
        try: result["dispatch"] = manager.dispatch_next(_context())
        except JobError as exc: result["dispatch_error"] = exc.code
    def cancel():
        barrier.wait()
        try: result["cancel"] = manager.cancel(_context(), job.job_id)
        except JobError as exc: result["cancel_error"] = exc.code
    threads = [threading.Thread(target=dispatch), threading.Thread(target=cancel)]
    for thread in threads: thread.start()
    for thread in threads: thread.join(10)
    current = manager.get(_context(), job.job_id)
    assert len(supervisor.launches) <= 1
    assert len(current.attempts) == len(supervisor.launches)
    if current.state == JobState.CANCELLED:
        assert not supervisor.launches
    else:
        assert current.state in {JobState.CANCEL_REQUESTED, JobState.RUNNING}
        assert len(supervisor.launches) == 1
        assert supervisor.stops
        assert set(supervisor.stops) == {current.attempts[0]["worker_execution_id"]}


def test_launch_exception_after_worker_record_does_not_create_second_launch(tmp_path):
    manager, repo, supervisor = _manager(tmp_path)
    manager.submit(_context(), _request())
    original = supervisor.launch
    def launched_then_raised(import_id, validation_id, training, *, worker_execution_id, job_request_fingerprint):
        original(import_id, validation_id, training, worker_execution_id=worker_execution_id,
                 job_request_fingerprint=job_request_fingerprint)
        raise RuntimeError("simulated lost launch response")
    supervisor.launch = launched_then_raised
    record = manager.dispatch_next(_context())
    assert record.state == JobState.RUNNING
    assert len(record.attempts) == 1
    assert len(supervisor.launches) == 1
    assert len(repo.snapshot()["attempts"]) == 1


def test_database_busy_is_bounded_and_reported(tmp_path):
    _manager_obj, repo, _ = _manager(tmp_path)
    lock = sqlite3.connect(repo.database, timeout=0.1, isolation_level=None)
    lock.execute("BEGIN IMMEDIATE")
    try:
        with pytest.raises(JobError) as error:
            with repo.transaction_scope():
                pass
        assert error.value.code == "DATABASE_BUSY"
    finally:
        lock.rollback()
        lock.close()


def test_submit_database_busy_leaves_no_job_and_succeeds_after_lock_release(tmp_path):
    manager, repo, supervisor = _manager(tmp_path, busy_timeout_seconds=0.1)
    lock = sqlite3.connect(repo.database, timeout=0.1, isolation_level=None)
    lock.execute("BEGIN IMMEDIATE")
    begin_attempted = threading.Event()
    original_connect = repo._connect

    def connect_with_begin_observer(*, read_only=False):
        connection = original_connect(read_only=read_only)
        connection.set_trace_callback(
            lambda statement: begin_attempted.set()
            if statement.strip().upper() == "BEGIN IMMEDIATE" else None
        )
        return connection

    repo._connect = connect_with_begin_observer
    results, failures = [], []

    def submit():
        try:
            results.append(manager.submit(_context(), _request()))
        except Exception as exc:  # captured for assertion in main thread
            failures.append(exc)

    worker = threading.Thread(target=submit)
    try:
        worker.start()
        assert begin_attempted.wait(timeout=5)
        worker.join(timeout=2)
        assert not worker.is_alive()
        assert not results
        assert len(failures) == 1
        assert isinstance(failures[0], JobError)
        assert failures[0].code == "DATABASE_BUSY"
    finally:
        lock.rollback()
        lock.close()
        if worker.is_alive():
            worker.join(timeout=2)

    assert not worker.is_alive()
    assert repo.snapshot()["jobs"] == []
    assert not supervisor.launches

    accepted = manager.submit(_context(), _request())
    assert len(repo.snapshot()["jobs"]) == 1
    assert not supervisor.launches
    dispatched = manager.dispatch_next(_context())
    assert dispatched.job_id == accepted.job_id
    assert len(supervisor.launches) == 1


def test_actual_cli_lists_jobs_from_isolated_sqlite_database(tmp_path):
    root = Path(__file__).resolve().parents[3]
    database = tmp_path / "cli.sqlite"
    args = [sys.executable, str(root / "scripts" / "manage_training_jobs.py"),
            "--database", str(database), "--worker-root", str(tmp_path / "workers"),
            "--managed-root", str(tmp_path / "managed"), "--torch-hub-cache", str(tmp_path / "cache"),
            "list"]
    env = dict(os.environ,
               PYTHONPATH=__import__("os").pathsep.join((str(root / "src"), str(root))),
               PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run(args, env=env, capture_output=True, text=True, timeout=30, shell=False)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == []


def test_cli_rejects_nonpositive_dispatch_bound_before_worker_dispatch(tmp_path):
    root = Path(__file__).resolve().parents[3]
    workers = tmp_path / "workers"
    args = [sys.executable, str(root / "scripts" / "manage_training_jobs.py"),
            "--database", str(tmp_path / "bounded.sqlite"), "--worker-root", str(workers),
            "--managed-root", str(tmp_path / "managed"), "--torch-hub-cache", str(tmp_path / "cache"),
            "--dispatch-wait-seconds", "0", "dispatch"]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(root / "src"), str(root))),
               PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run(args, env=env, capture_output=True, text=True, timeout=30, shell=False)
    assert result.returncode == 2
    assert json.loads(result.stdout)["error"]["code"] == "INVALID_DISPATCH_BOUND"
    assert not workers.exists()


def _run_separate_job_processes(tmp_path, operation, *, count=2, max_queued=10, database=None):
    root = Path(__file__).resolve().parents[3]
    database = Path(database) if database is not None else tmp_path / f"{operation}.sqlite"
    ready = [tmp_path / f"ready-{i}" for i in range(count)]
    go = tmp_path / "go"
    code = r'''import json, os, sys, time
from pathlib import Path
from types import SimpleNamespace
from mvtec_system.training import TrainingConfig
from mvtec_system.training_jobs import TrainingJobManager, TrainingJobRepository, TrainingJobRequest, JobError, local_operator_context, _sha
from mvtec_system.training_worker import _training_config_dict
db, root, ready, go, idx, operation, maximum = sys.argv[1:]
class Handle:
    def __init__(self, worker_id):
        self.worker_id = worker_id
    def poll(self):
        return SimpleNamespace(worker_execution_id=self.worker_id,state='RUNNING',request_fingerprint='f'*64,started_at_utc='t',updated_at_utc='t',process_identity=None,latest_stage=None,child_exit_code=None,candidate=None,error=None,resource_summary={},result=None)
    def request_stop(self): return self.poll()
class Supervisor:
    config = SimpleNamespace(worker_root=Path(root))
    def _validate_roots(self): return (Path(root), Path(root).parent/'managed', Path(root).parent/'cache', Path(sys.executable), ())
    def _parent_gate(self, *_args): return {"import_content_fingerprint":"1"*64,"import_manifest_sha256":"2"*64,"dataset_spec_fingerprint":"3"*64,"policy_identity":"4"*64}
    def launch(self, import_id, validation_id, training, *, worker_execution_id):
        with (Path(root).parent/'launches.txt').open('a', encoding='utf-8') as f: f.write(worker_execution_id+'\n')
        return Handle(worker_execution_id)
sup = Supervisor(); repo = TrainingJobRepository(Path(db)); manager = TrainingJobManager(repo,sup,namespace='test-ns',policy=__import__('mvtec_system.training_jobs',fromlist=['TrainingJobPolicy']).TrainingJobPolicy(maximum_queued_jobs=int(maximum) if maximum.isdigit() else 10))
def validate(req):
    body={"import_id":req.import_id,"validation_id":req.validation_id,"import_content_fingerprint":"1"*64,"import_manifest_sha256":"2"*64,"dataset_spec_fingerprint":"3"*64,"validation_policy_identity":"4"*64,"training_config":_training_config_dict(req.training_config),"deployment_authorized":False}
    return body,_sha(body)
manager._validate_request=validate
ready_path=Path(ready); ready_path.write_text('ready',encoding='utf-8')
deadline=time.monotonic()+30
while not Path(go).exists() and time.monotonic()<deadline: time.sleep(.02)
ctx=local_operator_context('same-principal','test-ns')
if operation == 'submit':
    try:
        same = maximum == 'same'
        record=manager.submit(ctx,TrainingJobRequest('a'*32 if same or idx=='0' else 'b'*32,'c'*32,'same-key' if same else 'key-'+idx,TrainingConfig(batch_size=2)))
        print(json.dumps({'status':'accepted','job_id':record.job_id}))
    except JobError as exc: print(json.dumps({'status':exc.code}))
else:
    try:
        record=manager.dispatch_next(ctx)
        print(json.dumps({'status':'dispatched' if record else 'empty','job_id':None if record is None else record.job_id}))
    except JobError as exc: print(json.dumps({'status':exc.code}))
'''
    env = dict(__import__("os").environ,
               PYTHONPATH=os.pathsep.join((str(root / "src"), str(root))),
               PYTHONDONTWRITEBYTECODE="1")
    processes = [subprocess.Popen([sys.executable, "-c", code, str(database), str(tmp_path / "workers"),
                                   str(ready[index]), str(go), str(index), operation,
                                   "same" if operation == "submit" and max_queued == 10 else str(max_queued)],
                                  env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, shell=False)
                 for index in range(count)]
    deadline = __import__("time").monotonic() + 45
    while not all(path.exists() for path in ready) and __import__("time").monotonic() < deadline:
        __import__("time").sleep(0.05)
    assert all(path.exists() for path in ready), "separate job-service processes did not reach the synchronization barrier"
    go.write_text("go", encoding="utf-8")
    outputs = []
    for process in processes:
        stdout, stderr = process.communicate(timeout=45)
        assert process.returncode == 0, stderr
        outputs.append(json.loads(stdout.strip().splitlines()[-1]))
    return database, outputs


def test_idempotency_survives_concurrent_independent_processes(tmp_path):
    database, outputs = _run_separate_job_processes(tmp_path, "submit")
    assert {item["status"] for item in outputs} == {"accepted"}
    assert len({item["job_id"] for item in outputs}) == 1
    assert len(TrainingJobRepository(database).snapshot()["jobs"]) == 1


def test_queue_capacity_is_atomic_across_independent_processes(tmp_path):
    database, outputs = _run_separate_job_processes(tmp_path, "submit", max_queued=1)
    assert sorted(item["status"] for item in outputs) == ["QUEUE_FULL", "accepted"]
    assert len(TrainingJobRepository(database).snapshot()["jobs"]) == 1


def test_independent_processes_cannot_claim_duplicate_dispatch(tmp_path):
    database = tmp_path / "shared-dispatch.sqlite"
    manager, repo, _supervisor = _manager(tmp_path, database=database, namespace="test-ns")
    manager.submit(_context("same-principal"), _request("process-dispatch"))
    _database, outputs = _run_separate_job_processes(tmp_path, "dispatch", database=database)
    assert sorted(item["status"] for item in outputs) == ["ACTIVE_WORKER_LIMIT", "dispatched"]
    jobs = repo.snapshot()["jobs"]
    attempts = repo.snapshot()["attempts"]
    assert len(jobs) == len(attempts) == 1
    assert jobs[0]["state"] == "RUNNING"
    launch_lines = (tmp_path / "launches.txt").read_text(encoding="utf-8").splitlines()
    assert len(launch_lines) == len(set(launch_lines)) == 1
