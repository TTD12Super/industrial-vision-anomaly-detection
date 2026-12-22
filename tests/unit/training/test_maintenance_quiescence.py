from dataclasses import replace
import json
from pathlib import Path
import threading
import os
import subprocess
import sys

import pytest

from mvtec_system.maintenance_quiescence import (
    MaintenanceWriterLock,
    ProcessObservation,
    QuiescenceEvidenceError,
    capture_storage_identity,
    _seal_certificate,
    verify_certificate,
    create_certificate,
)


def _evidence(tmp_path, *, processes=(), complete=True):
    root = tmp_path / "workers"
    (root / "executions").mkdir(parents=True)
    (root / "candidates").mkdir()
    storage = capture_storage_identity(root, "a" * 32, "b" * 64, "test-ebs-uuid")
    observation = ProcessObservation("boot-1", "2026-12-22T00:00:00Z", "c" * 64, complete, tuple(processes))
    certificate = _seal_certificate(
        job_id="d" * 32, attempt_id="e" * 32, worker_execution_id="a" * 32,
        namespace="prod", request_fingerprint="b" * 64, storage_identity=storage,
        state_fingerprint="f" * 64, observation=observation, test_only=True,
    )
    return root, storage, observation, certificate


def _verify(certificate, storage, *, boot="boot-1", snapshot="c" * 64, **overrides):
    values = dict(job_id="d" * 32, attempt_id="e" * 32, worker_execution_id="a" * 32,
                  namespace="prod", request_fingerprint="b" * 64, storage_identity=storage,
                  state_fingerprint="f" * 64, current_boot_id=boot,
                  current_process_snapshot_sha256=snapshot)
    values.update(overrides)
    return verify_certificate(certificate, **values)


def test_valid_identity_bound_quiescence_evidence_verifies(tmp_path):
    _root, storage, _observation, cert = _evidence(tmp_path)
    assert _verify(cert, storage)


@pytest.mark.parametrize("processes,complete", [
    (({"pid": 41, "ppid": 1, "role": "worker"},), True),
    (({"pid": 42, "ppid": 41, "role": "descendant"},), True),
    ((), False),
])
def test_live_unknown_or_descendant_process_blocks_certificate(tmp_path, processes, complete):
    root = tmp_path / "workers"
    (root / "executions").mkdir(parents=True)
    (root / "candidates").mkdir()
    storage = capture_storage_identity(root, "a" * 32, "b" * 64, "test-ebs-uuid")
    observation = ProcessObservation("boot-1", "2026-12-22T00:00:00Z", "c" * 64, complete, processes)
    with pytest.raises(QuiescenceEvidenceError):
        _seal_certificate(job_id="d" * 32, attempt_id="e" * 32, worker_execution_id="a" * 32,
                           namespace="prod", request_fingerprint="b" * 64, storage_identity=storage,
                           state_fingerprint="f" * 64, observation=observation, test_only=True)


@pytest.mark.parametrize("field,value", [
    ("job_id", "0" * 32), ("attempt_id", "0" * 32), ("worker_execution_id", "0" * 32),
    ("namespace", "other"), ("request_fingerprint", "0" * 64),
    ("storage_identity", "0" * 64), ("state_fingerprint", "0" * 64),
])
def test_identity_mismatch_invalidates_certificate(tmp_path, field, value):
    _root, storage, _observation, cert = _evidence(tmp_path)
    assert not _verify(cert, storage, **{field: value})


def test_malformed_or_tampered_certificate_fails_closed(tmp_path):
    _root, storage, _observation, cert = _evidence(tmp_path)
    assert not _verify(None, storage)
    assert not _verify(replace(cert, certificate_sha256="0" * 64), storage)
    with pytest.raises(QuiescenceEvidenceError):
        _seal_certificate(job_id="bad", attempt_id="e" * 32, worker_execution_id="a" * 32,
                           namespace="prod", request_fingerprint="b" * 64, storage_identity=storage,
                           state_fingerprint="f" * 64,
                           observation=ProcessObservation("boot-1", "now", "c" * 64, True, ()),
                           test_only=True)


def test_restart_or_changed_process_snapshot_invalidates_certificate(tmp_path):
    _root, storage, _observation, cert = _evidence(tmp_path)
    assert not _verify(cert, storage, boot="boot-2")
    assert not _verify(cert, storage, snapshot="0" * 64)
    assert not _verify(cert, storage, state_fingerprint="0" * 64)


@pytest.mark.parametrize("leaf", ["candidate", "result", "mismatched-execution"])
def test_conflicting_execution_candidate_or_result_evidence_blocks_capture(tmp_path, leaf):
    root = tmp_path / "workers"
    (root / "executions").mkdir(parents=True)
    (root / "candidates").mkdir()
    execution = root / "executions" / ("a" * 32)
    if leaf == "candidate":
        (root / "candidates" / ("a" * 32)).mkdir()
    elif leaf == "mismatched-execution":
        execution.mkdir()
        (execution / "request.json").write_text(json.dumps({"worker_execution_id": "0" * 32,
            "request_fingerprint": "b" * 64}), encoding="utf-8")
        (execution / "execution_state.json").write_text(json.dumps({"worker_execution_id": "a" * 32,
            "request_fingerprint": "b" * 64}), encoding="utf-8")
    else:
        execution.mkdir()
        if leaf == "result":
            (execution / "result.json").write_text("{}", encoding="utf-8")
    with pytest.raises(QuiescenceEvidenceError):
        capture_storage_identity(root, "a" * 32, "b" * 64, "test-ebs-uuid")


def test_storage_redirect_or_inaccessible_parent_fails_closed(tmp_path):
    root = tmp_path / "workers"
    root.mkdir()
    (root / "executions").write_text("not a directory", encoding="utf-8")
    (root / "candidates").mkdir()
    with pytest.raises(QuiescenceEvidenceError):
        capture_storage_identity(root, "a" * 32, "b" * 64, "test-ebs-uuid")


@pytest.mark.parametrize("failure", [PermissionError("denied"), OSError("I/O error")])
def test_inaccessible_storage_parent_fails_closed(tmp_path, monkeypatch, failure):
    root = tmp_path / "workers"
    (root / "executions").mkdir(parents=True)
    (root / "candidates").mkdir()
    target = root / "executions"
    original_lstat = Path.lstat

    def failing_lstat(path):
        if path == target:
            raise failure
        return original_lstat(path)

    monkeypatch.setattr(Path, "lstat", failing_lstat)
    with pytest.raises(QuiescenceEvidenceError):
        capture_storage_identity(root, "a" * 32, "b" * 64, "test-ebs-uuid")


def test_redirected_storage_parent_fails_closed(tmp_path, monkeypatch):
    root = tmp_path / "workers"
    target = tmp_path / "redirect-target"
    target.mkdir()
    (root / "executions").mkdir(parents=True)
    (root / "candidates").mkdir()
    original_resolve = Path.resolve

    def redirected_resolve(path, *args, **kwargs):
        if path.name == "executions":
            return target
        return original_resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", redirected_resolve)
    with pytest.raises(QuiescenceEvidenceError):
        capture_storage_identity(root, "a" * 32, "b" * 64, "test-ebs-uuid")


def test_observer_writer_lock_excludes_other_process_with_bounded_timeout(tmp_path):
    path = tmp_path / "writer.lock"
    source = Path(__file__).resolve().parents[3] / "src/mvtec_system/maintenance_quiescence.py"
    code = (
        "import importlib.util,sys; from pathlib import Path; source=Path(r'" + str(source) + "'); "
        "spec=importlib.util.spec_from_file_location('quiescence_test_module',source); "
        "module=importlib.util.module_from_spec(spec); sys.modules[spec.name]=module; spec.loader.exec_module(module); "
        "lock=module.MaintenanceWriterLock(Path(r'" + str(path) + "')); "
        "\ntry:\n with lock.hold(timeout_seconds=0.25): print('acquired')\n"
        "except module.QuiescenceEvidenceError: print('blocked')"
    )
    lock = MaintenanceWriterLock(path)
    with lock.hold(exclusive=True):
        started = __import__("time").monotonic()
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                timeout=3, check=False)
        elapsed = __import__("time").monotonic() - started
        assert result.returncode == 0 and result.stdout.strip() == "blocked"
        assert 0.2 <= elapsed < 1.5
    released = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                              timeout=3, check=False)
    assert released.returncode == 0 and released.stdout.strip() == "acquired"


def test_census_rejects_process_in_worker_namespace_after_cgroup_change(monkeypatch):
    from mvtec_system import maintenance_quiescence as module
    boot_id = "boot-test"
    cgroups = ("0::/inspectra/backend",)
    current = {"pid": os.getpid(), "ppid": 1, "process_group": os.getpid(),
               "session": os.getpid(), "start_ticks": 10, "cgroups": cgroups,
               "pid_namespace": 42}
    supervisor = current | {"boot_id": boot_id, "executable": "/usr/bin/python"}
    moved_descendant = dict(current)
    moved_descendant.update(
        pid=os.getpid() + 100_000,
        ppid=os.getpid(), process_group=os.getpid() + 1, session=os.getpid() + 1,
        start_ticks=11, cgroups=("0::/inspectra/backend/child",),
    )
    monkeypatch.setattr(
        module, "_read_process_table",
        lambda: ({os.getpid(): current, moved_descendant["pid"]: moved_descendant}, boot_id),
    )
    worker = dict(supervisor)
    worker.update(pid=os.getpid() + 200_000, start_ticks=12)

    observation = module.collect_process_observation(
        worker_identity=worker, supervisor_identities=(supervisor,))
    assert observation.scope_complete
    assert observation.relevant_processes == (moved_descendant,)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="requires native Linux procfs")
def test_real_linux_census_rejects_descendant_in_different_session(tmp_path):
    from mvtec_system.training_worker import _posix_process_identity

    supervisor = _posix_process_identity(os.getpid())
    assert supervisor is not None
    child_code = (
        "import subprocess,sys; p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)'],"
        "start_new_session=True); print(p.pid,flush=True); sys.stdin.readline(); p.terminate(); p.wait(timeout=5)"
    )
    child = subprocess.Popen([sys.executable, "-c", child_code], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, text=True, close_fds=True)
    try:
        descendant_pid = int(child.stdout.readline())
        descendant_identity = _posix_process_identity(descendant_pid)
        assert descendant_identity is not None
        with pytest.raises(QuiescenceEvidenceError):
            create_certificate(
                job_id="d" * 32, attempt_id="e" * 32, worker_execution_id="a" * 32,
                namespace="prod", request_fingerprint="b" * 64, storage_identity="c" * 64,
                state_fingerprint="f" * 64, worker_identity=descendant_identity,
                supervisor_identities=(supervisor,),
            )
    finally:
        child.communicate(input="cleanup\n", timeout=8)


@pytest.mark.parametrize("state", ["RUNNING", "UNRESOLVED"])
def test_maintenance_refuses_work_in_unverified_namespace(tmp_path, state):
    from mvtec_system.training_jobs import TrainingJobManager, TrainingJobRepository

    repository = TrainingJobRepository(tmp_path / "jobs.sqlite")
    manager = TrainingJobManager(repository, object(), namespace="local")
    with repository.transaction_scope() as db:
        db.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                   ("job", "other", "owner", "key", "fingerprint", "{}", state, 1, "now", "now", None))
        with pytest.raises(QuiescenceEvidenceError, match="training"):
            manager._maintenance_rows(db)


def test_writer_lock_thread_contention_obeys_timeout(tmp_path):
    lock = MaintenanceWriterLock(tmp_path / "writer.lock")
    outcome = []

    def contender():
        try:
            with lock.hold(timeout_seconds=0.15):
                outcome.append("acquired")
        except QuiescenceEvidenceError:
            outcome.append("timed out")

    with lock.hold(exclusive=True):
        thread = threading.Thread(target=contender, daemon=True)
        thread.start()
        thread.join(timeout=2)
        assert not thread.is_alive()
        assert outcome == ["timed out"]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="requires POSIX shared flock")
def test_shared_writer_lock_allows_startup_stop_controller(tmp_path):
    lock = MaintenanceWriterLock(tmp_path / "writer.lock")
    requested = threading.Event()

    def stop_controller():
        with lock.hold(timeout_seconds=0.5):
            requested.set()

    with lock.hold():
        thread = threading.Thread(target=stop_controller, daemon=True)
        thread.start()
        thread.join(timeout=2)
        assert requested.is_set()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="requires native Linux procfs")
def test_real_linux_census_allows_confirmed_terminated_worker():
    from mvtec_system.training_worker import _posix_process_identity

    supervisor = _posix_process_identity(os.getpid())
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(.2)"], stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)
    worker = _posix_process_identity(child.pid)
    assert supervisor is not None and worker is not None
    child.wait(timeout=5)
    certificate = create_certificate(
        job_id="d" * 32, attempt_id="e" * 32, worker_execution_id="a" * 32,
        namespace="prod", request_fingerprint="b" * 64, storage_identity="c" * 64,
        state_fingerprint="f" * 64, worker_identity=worker,
        supervisor_identities=(supervisor,),
    )
    assert certificate.process_observation.scope_complete
    assert not certificate.process_observation.relevant_processes


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="requires native Linux procfs")
def test_real_linux_census_rejects_incomplete_proc_visibility(monkeypatch):
    from mvtec_system import maintenance_quiescence as module
    from mvtec_system.training_worker import _posix_process_identity

    supervisor = _posix_process_identity(os.getpid())
    assert supervisor is not None
    monkeypatch.setattr(module, "_proc_record", lambda _pid: (_ for _ in ()).throw(PermissionError("hidden")))
    worker = dict(supervisor)
    worker.update(pid=2_000_000_000, process_group=2_000_000_000, session=2_000_000_000, start_ticks=1)
    with pytest.raises(QuiescenceEvidenceError):
        module.collect_process_observation(worker_identity=worker, supervisor_identities=(supervisor,))


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="requires native Linux process and flock behavior")
def test_maintenance_certificate_allows_maintenance_but_keeps_job_unresolved(tmp_path):
    from mvtec_system.training_jobs import (
        JobError, JobState, TrainingJobManager, TrainingJobPolicy,
        TrainingJobRepository, local_operator_context,
    )
    from mvtec_system.training_worker import WorkerSupervisor, WorkerSupervisorConfig, _current_process_identity

    class ClosedGate:
        @staticmethod
        def state():
            return {"status": "CLOSING", "purpose": "release_maintenance"}

    worker_root, managed, cache = (tmp_path / "workers", tmp_path / "managed", tmp_path / "cache")
    for path in (worker_root / "executions", worker_root / "candidates", managed, cache):
        path.mkdir(parents=True, exist_ok=True)
    supervisor = WorkerSupervisor(WorkerSupervisorConfig(
        worker_root=worker_root, managed_root=managed, torch_hub_cache=cache,
        protected_roots=(), minimum_available_memory_bytes=1, minimum_free_disk_bytes=1,
    ))
    repo = TrainingJobRepository(tmp_path / "jobs.sqlite")
    manager = TrainingJobManager(repo, supervisor, policy=TrainingJobPolicy(),
                                 namespace="test-ns", lifecycle_gate=ClosedGate())
    context = local_operator_context("test-operator", "test-ns")
    job_id, attempt_id, worker_id, fingerprint = "d" * 32, "e" * 32, "a" * 32, "b" * 64
    owner = _current_process_identity()
    worker = dict(owner)
    worker.update(pid=2_000_000_000, start_ticks=1,
                  process_group=2_000_000_000, session=2_000_000_000)
    now = "2026-12-22T00:00:00+00:00"
    request_json = json.dumps({"import_id": "1" * 32, "validation_id": "2" * 32,
                               "training_config": {"batch_size": 2}})
    with repo.transaction_scope() as db:
        db.execute("INSERT INTO jobs VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                   (job_id, "test-ns", "test-operator", "job-key", fingerprint, request_json,
                    "UNRESOLVED", 1, now, now, json.dumps({"code": "ORPHAN_RECONCILIATION_REQUIRED"})))
        db.execute(
            "INSERT INTO attempts(attempt_id,job_id,ordinal,state,worker_execution_id,request_fingerprint,"
            "launch_owner_json,created_at_utc,updated_at_utc,error_json) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (attempt_id, job_id, 1, "UNRESOLVED", worker_id, fingerprint, json.dumps(owner), now, now,
             json.dumps({"code": "ORPHAN_RECONCILIATION_REQUIRED"})),
        )
    execution = worker_root / "executions" / worker_id
    execution.mkdir()
    (execution / "request.json").write_text(json.dumps({
        "worker_execution_id": worker_id, "request_fingerprint": fingerprint}), encoding="utf-8")
    (execution / "execution_state.json").write_text(json.dumps({
        "worker_execution_id": worker_id, "request_fingerprint": fingerprint,
        "namespace_id": supervisor._namespace_id, "supervisor_identity": owner,
        "process_identity": worker,
    }), encoding="utf-8")

    assert manager.certify_maintenance_quiescence(context, storage_uuid="test-ebs-uuid") == 1
    assert manager.verify_maintenance_quiescence(storage_uuid="test-ebs-uuid") == 1
    assert repo.get_job_row(job_id)["state"] == JobState.UNRESOLVED
    with pytest.raises(JobError):
        manager.retry(context, job_id)
    with pytest.raises(JobError):
        manager.dispatch_next(context)
