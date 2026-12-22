from contextlib import contextmanager, nullcontext
from dataclasses import replace
import json
import os
from pathlib import Path
import sqlite3
import sys
import time
from types import SimpleNamespace

import pytest

from mvtec_system.maintenance_quiescence import QuiescenceEvidenceError
from mvtec_system.namespace_handoff import (
    HANDOFF_SCHEMA,
    ISOLATED_SCHEMA,
    IsolatedNamespaceHandoff,
    RecoveryEvidence,
)
from mvtec_system.training_jobs import JobError, TrainingJobRepository


@pytest.fixture
def recovery(tmp_path):
    database = tmp_path / "jobs.sqlite"
    TrainingJobRepository(database)
    with sqlite3.connect(database) as db:
        db.execute("UPDATE job_meta SET value=? WHERE key='schema'", (ISOLATED_SCHEMA,))
        db.execute("INSERT INTO jobs VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                   ("job", "legacy", "owner", "key", "fingerprint", "{}", "UNRESOLVED", 1,
                    "created", "updated", '{"code":"HISTORICAL_UNKNOWN"}'))
        db.execute(
            "INSERT INTO attempts(attempt_id,job_id,ordinal,state,worker_execution_id,request_fingerprint,"
            "launch_owner_json,created_at_utc,updated_at_utc) VALUES(?,?,?,?,?,?,?,?,?)",
            ("attempt", "job", 1, "UNRESOLVED", "execution", "fingerprint", "{}", "created", "updated"),
        )
    workers = tmp_path / "workers"
    (workers / "legacy").mkdir(parents=True)
    (workers / "fresh").mkdir()
    evidence = RecoveryEvidence("test-only:isolated-volume", "legacy", "fresh", "a" * 64, "fence-1")

    @contextmanager
    def verifier():
        yield evidence

    return database, workers, evidence, verifier


def test_handoff_survives_restart_and_preserves_history(recovery):
    database, workers, _, verifier = recovery
    with sqlite3.connect(database) as db:
        original = [db.execute(f"SELECT * FROM {table}").fetchall() for table in ("jobs", "attempts")]
    IsolatedNamespaceHandoff(database, workers, verifier).handoff()
    restarted = IsolatedNamespaceHandoff(database, workers, verifier)
    with restarted.execution("fresh", workers / "fresh"):
        pass
    with pytest.raises(QuiescenceEvidenceError):
        restarted.handoff()
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT value FROM job_meta WHERE key='schema'").fetchone() == (HANDOFF_SCHEMA,)
        assert [db.execute(f"SELECT * FROM {table}").fetchall() for table in ("jobs", "attempts")] == original
    with pytest.raises(JobError, match="schema is unsupported"):
        TrainingJobRepository(database)


@pytest.mark.parametrize("namespace,root", [("legacy", "legacy"), ("fresh", "legacy"), ("legacy", "fresh")])
def test_authority_refuses_legacy_execution_and_candidate_root(recovery, namespace, root):
    database, workers, _, verifier = recovery
    handoff = IsolatedNamespaceHandoff(database, workers, verifier)
    handoff.handoff()
    with pytest.raises(QuiescenceEvidenceError):
        with handoff.execution(namespace, workers / root):
            pytest.fail("legacy operation acquired authority")


def test_missing_or_changed_fence_blocks_authority(recovery):
    database, workers, evidence, verifier = recovery
    with pytest.raises(QuiescenceEvidenceError, match="independent source fence"):
        IsolatedNamespaceHandoff(database, workers, None).handoff()
    IsolatedNamespaceHandoff(database, workers, verifier).handoff()

    @contextmanager
    def stale_verifier():
        yield replace(evidence, fence_epoch="another-fence")

    with pytest.raises(QuiescenceEvidenceError):
        with IsolatedNamespaceHandoff(database, workers, stale_verifier).execution("fresh", workers / "fresh"):
            pytest.fail("stale fence allowed execution")


def test_handoff_and_execution_exclude_competing_writers(recovery):
    database, workers, _, verifier = recovery
    first = IsolatedNamespaceHandoff(database, workers, verifier)
    second = IsolatedNamespaceHandoff(database, workers, verifier)
    with second.lock.hold(exclusive=True):
        with pytest.raises(QuiescenceEvidenceError, match="timed out"):
            first.handoff()
    first.handoff()
    with first.execution("fresh", workers / "fresh"):
        with pytest.raises(QuiescenceEvidenceError, match="timed out"):
            with second.execution("fresh", workers / "fresh"):
                pytest.fail("duplicate execution acquired authority")


def test_interrupted_handoff_rolls_back_both_authority_and_schema(recovery):
    database, workers, _, verifier = recovery
    with sqlite3.connect(database) as db:
        db.execute("""CREATE TRIGGER fail_cutover BEFORE UPDATE ON job_meta
                      BEGIN SELECT RAISE(ABORT, 'synthetic interruption'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="synthetic interruption"):
        IsolatedNamespaceHandoff(database, workers, verifier).handoff()
    with sqlite3.connect(database) as db:
        assert dict(db.execute("SELECT key,value FROM job_meta")) == {"schema": ISOLATED_SCHEMA}


def test_active_attempt_blocks_handoff_even_when_job_is_unresolved(recovery):
    database, workers, _, verifier = recovery
    with sqlite3.connect(database) as db:
        db.execute("UPDATE attempts SET state='RUNNING'")
    with pytest.raises(QuiescenceEvidenceError, match="active or conflicting"):
        IsolatedNamespaceHandoff(database, workers, verifier).handoff()


def test_open_application_clients_lose_mutation_access_but_history_remains_readable(recovery):
    from mvtec_system.model_registry import ModelRegistry
    from mvtec_system.training_jobs import TrainingJobManager, TrainingJobRequest, local_operator_context
    from mvtec_system.training_worker import WorkerSupervisor, WorkerSupervisorConfig
    from scripts.run_training_worker import main as worker_main

    database, workers, _, verifier = recovery
    with sqlite3.connect(database) as db:
        db.execute("UPDATE job_meta SET value='inspectra-training-jobs-v1' WHERE key='schema'")
    repo = TrainingJobRepository(database)
    config = WorkerSupervisorConfig(workers / "legacy", workers, workers, ())
    supervisor = WorkerSupervisor(config)
    manager = TrainingJobManager(repo, supervisor, namespace="legacy")
    context = local_operator_context("owner", "legacy")
    registry = ModelRegistry(database.parent / "registry.sqlite", workers / "legacy")
    manager._validate_request = lambda _request: ({}, "synthetic")
    with sqlite3.connect(database) as db:
        db.execute("UPDATE job_meta SET value=? WHERE key='schema'", (ISOLATED_SCHEMA,))
    IsolatedNamespaceHandoff(database, workers, verifier).handoff()

    for operation in (
        lambda: manager.submit(context, TrainingJobRequest("a" * 32, "b" * 32, "new")),
        lambda: manager.retry(context, "job"),
        lambda: manager.dispatch_next(context),
        lambda: manager.refresh(context, "job"),
        lambda: manager.reconcile_job(context, "job"),
    ):
        with pytest.raises(JobError, match="schema is unsupported"):
            operation()
    assert manager.get(context, "job").state == "UNRESOLVED"
    assert manager.list(context)[0].attempts[0]["state"] == "UNRESOLVED"
    history = TrainingJobRepository(database, historical_only=True)
    assert history.get_job_row("job")["error_json"] == '{"code":"HISTORICAL_UNKNOWN"}'
    with pytest.raises(QuiescenceEvidenceError, match="authority"):
        supervisor.launch("a" * 32, "b" * 32)
    with pytest.raises(QuiescenceEvidenceError, match="authority"):
        registry.register("model", "version", "candidate")
    assert worker_main([
        "run", "--worker-root", str(workers / "legacy"), "--managed-root", str(workers),
        "--torch-hub-cache", str(workers), "--protected-root", str(workers),
        "--import-id", "a" * 32, "--validation-id", "b" * 32,
    ]) == 2


def test_direct_worker_child_refuses_migrated_ledger_before_writing(recovery):
    from mvtec_system.training_worker import run_worker_entry

    database, workers, _, verifier = recovery
    execution = workers / "legacy" / "executions" / ("a" * 32)
    execution.mkdir(parents=True)
    request = execution / "request.json"
    request.write_text('{"worker_execution_id":"' + "a" * 32 + '"}', encoding="utf-8")
    IsolatedNamespaceHandoff(database, workers, verifier).handoff()
    assert run_worker_entry([
        "--request", str(request), "--bootstrap", str(execution / "bootstrap.json"),
        "--start", str(execution / "start.json"),
    ]) == 79
    assert list(execution.iterdir()) == [request]


def _install_child_test_encoder(barrier=None):
    """Substitute the encoder in the test process only; keep normal builders."""
    import torch
    from mvtec_system.core.dinov2 import SharedDINOv2
    from mvtec_system.training_orchestrator import TrainingOrchestrator

    class Backbone(torch.nn.Module):
        patch_embed = SimpleNamespace(patch_size=(14, 14))
        embed_dim = 768

        def forward_features(self, images):
            patch_height, patch_width = self.patch_embed.patch_size
            count = (images.shape[-2] // patch_height) * (images.shape[-1] // patch_width)
            base = torch.arange(self.embed_dim, device=images.device).float() / self.embed_dim
            spatial = torch.arange(count, device=images.device).float() / count
            means = images.mean(dim=(1, 2, 3))
            patches = torch.sin(base[None, None, :] + spatial[None, :, None] + means[:, None, None])
            return {"x_norm_patchtokens": patches, "x_norm_clstoken": patches.mean(dim=1)}

        def get_intermediate_layers(self, images, n, **kwargs):
            result = self.forward_features(images)
            return [(result["x_norm_patchtokens"] * (layer / 12),
                     result["x_norm_clstoken"]) for layer in n]

    def encoder(self, config, cache):
        if barrier is not None:
            root = Path(barrier)
            (root / "fixture-active").touch()
            deadline = time.monotonic() + 25
            while not (root / "fixture-release").is_file():
                if time.monotonic() >= deadline:
                    raise TimeoutError("test encoder barrier was not released")
                time.sleep(0.05)
        return SharedDINOv2(config=config, backbone=Backbone(), device="cpu")

    TrainingOrchestrator._get_encoder = encoder


def _synthetic_production_ticket(database, worker_root):
    """Fixture-only evidence. It never reaches the real root ticket reader."""
    from mvtec_system.production_recovery import SCHEMA, validate_ticket

    if (database.parent / "fixture-revoked").is_file():
        raise QuiescenceEvidenceError("qualification source fence withdrawn")
    return validate_ticket({
        "schema": SCHEMA, "issued_at": 10, "expires_at": 100, "boot_id": "test-boot",
        "source_instance": "i-11111111", "destination_instance": "i-22222222",
        "source_volume": "vol-11111111", "destination_volume": "vol-22222222",
        "source": "legacy", "destination": "fresh", "checkpoint_sha256": "a" * 64,
        "epoch": "b" * 64, "approval_sha256": "c" * 64,
        "database_identity": [database.stat().st_dev, database.stat().st_ino],
        "worker_identity": [worker_root.stat().st_dev, worker_root.stat().st_ino],
    }, database, worker_root, now=50, boot_id="test-boot")


def _install_synthetic_production_provider(reader):
    from mvtec_system import namespace_handoff, production_recovery, training_worker
    for module in (namespace_handoff, production_recovery, training_worker):
        module.read_production_ticket = reader


def test_production_ticket_rejects_stale_or_conflicting_evidence(recovery):
    from mvtec_system.production_recovery import read_production_ticket, validate_ticket

    database, workers, _, _ = recovery
    root = workers / "fresh"
    ticket = _synthetic_production_ticket(database, root)
    for change, now, boot in (({}, 101, "test-boot"), ({}, 50, "different-boot"),
                              ({"destination_volume": "vol-11111111"}, 50, "test-boot"),
                              ({"worker_identity": [0, 0]}, 50, "test-boot"),
                              ({"approval_sha256": "test-only"}, 50, "test-boot")):
        with pytest.raises(QuiescenceEvidenceError):
            validate_ticket(ticket | change, database, root, now=now, boot_id=boot)
    with pytest.raises(QuiescenceEvidenceError):
        read_production_ticket(database, root)


def test_production_ledger_accepts_renewed_boot_custody_only_for_the_original_volume_and_inodes(recovery, monkeypatch):
    from mvtec_system import namespace_handoff, production_recovery

    database, workers, _, _ = recovery
    root = workers / "fresh"
    ticket = _synthetic_production_ticket(database, root)
    for module in (namespace_handoff, production_recovery):
        monkeypatch.setattr(module, "read_production_ticket", _synthetic_production_ticket)
    with sqlite3.connect(database) as db:
        db.execute("UPDATE job_meta SET value='inspectra-training-jobs-v1' WHERE key='schema'")
    IsolatedNamespaceHandoff.handoff_production(database, root)
    renewed = ticket | {
        "boot_id": "new-boot", "database_identity": [42, ticket["database_identity"][1]],
        "worker_identity": [42, ticket["worker_identity"][1]], "approval_sha256": "f" * 64,
    }
    monkeypatch.setattr(namespace_handoff, "read_production_ticket", lambda *_: renewed)
    with sqlite3.connect(database) as db:
        payload = json.loads(db.execute("SELECT value FROM job_meta WHERE key='execution_authority'").fetchone()[0])
        namespace_handoff.check_production_ledger(db, database, root, payload)
        assert db.execute("SELECT state FROM jobs WHERE job_id='job'").fetchone() == ("UNRESOLVED",)
        renewed["worker_identity"][1] += 1
        with pytest.raises(QuiescenceEvidenceError, match="committed recovery epoch"):
            namespace_handoff.check_production_ledger(db, database, root, payload)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="requires Linux inherited flock and procfs")
@pytest.mark.parametrize("mode", ["isolated", "production-contract", "revoked"])
def test_authorized_destination_runs_worker_and_verifies_candidate(recovery, tmp_path, monkeypatch, mode):
    from PIL import Image
    from mvtec_system.data.dataset_import import DatasetImportLimits, DatasetImportRequest, import_dataset
    from mvtec_system.data.managed_validation import ManagedDatasetValidationRequest, validate_managed_dataset
    from mvtec_system.training_jobs import TrainingJobManager, TrainingJobRequest, local_operator_context
    from mvtec_system.namespace_handoff import application_writer_lock, production_execution
    from mvtec_system.training_worker import (
        TrainingWorkerRequest, WorkerError, WorkerSupervisor, WorkerSupervisorConfig,
        _verify_candidate_for_request,
    )

    database, workers, evidence, verifier = recovery
    production = mode != "isolated"
    handoff = IsolatedNamespaceHandoff(database, workers, verifier)
    destination = workers / "fresh"
    if production:
        from mvtec_system import namespace_handoff, production_recovery, training_worker
        for module in (namespace_handoff, production_recovery, training_worker):
            monkeypatch.setattr(module, "read_production_ticket", _synthetic_production_ticket)
        with sqlite3.connect(database) as db:
            db.execute("UPDATE job_meta SET value='inspectra-training-jobs-v1' WHERE key='schema'")
        IsolatedNamespaceHandoff.handoff_production(database, destination)
        # Replay the same journal-bound handoff after a simulated restart.
        IsolatedNamespaceHandoff.handoff_production(database, destination)
        monkeypatch.setenv("INSPECTRA_DEPLOYMENT_MODE", "protected_cloud")
        scope = lambda: production_execution(database, destination)
        epoch = _synthetic_production_ticket(database, destination)["epoch"]
        authority_field = "production_authority"
    else:
        handoff.handoff()
        scope = handoff.qualify_destination_for_test
        epoch = evidence.fence_epoch
        authority_field = "isolated_authority"
    with monkeypatch.context() as env:
        env.setenv("INSPECTRA_DEPLOYMENT_MODE", "protected_cloud")
        with pytest.raises(QuiescenceEvidenceError, match="unavailable"):
            with handoff.qualify_destination_for_test():
                pytest.fail("protected cloud acquired isolated test authority")
    source = tmp_path / "source" / "fixture-category" / "train" / "good"
    source.mkdir(parents=True)
    for index in range(8):
        Image.new("RGB", (24, 24), (30 + 12 * index, 70, 110)).save(source / f"{index}.png")
    managed, cache = tmp_path / "managed", tmp_path / "cache"
    managed.mkdir()
    cache.mkdir()
    profile = "train_only_anomaly"
    imported = import_dataset(DatasetImportRequest(
        source=tmp_path / "source", source_type="folder", managed_root=managed,
        profile=profile, limits=DatasetImportLimits(min_free_bytes=0),
    ))
    validated = validate_managed_dataset(ManagedDatasetValidationRequest(managed, imported.import_id, profile))
    assert validated.state == "VALIDATED" and validated.validation_id
    supervisor = WorkerSupervisor(WorkerSupervisorConfig(
        destination, managed, cache, (), python_executable=Path(sys.executable),
        startup_timeout_seconds=45, execution_timeout_seconds=180, shutdown_grace_seconds=5,
        minimum_available_memory_bytes=64 * 1024**2, minimum_free_disk_bytes=32 * 1024**2,
    ))
    spawn = supervisor._spawn
    children = []

    def fixture_spawn(argv, **kwargs):
        # Use the real worker entrypoint in a separate interpreter. Only its
        # encoder is substituted, and this fixture is absent from runtime images.
        code = (
            "import runpy; "
            f"fixture = runpy.run_path({str(Path(__file__).resolve())!r}); "
            f"fixture['_install_child_test_encoder']({str(tmp_path) if mode == 'revoked' else None!r}); "
            + ("fixture['_install_synthetic_production_provider'](fixture['_synthetic_production_ticket']); " if production else "")
            +
            "from mvtec_system.training_worker import run_worker_entry; "
            "raise SystemExit(run_worker_entry())"
        )
        child = spawn([argv[0], "-c", code, *argv[3:]], **kwargs)
        children.append(child)
        return child

    supervisor._spawn = fixture_spawn
    with scope():
        repository = TrainingJobRepository(database)
    with (nullcontext() if production else scope()):
        manager = TrainingJobManager(repository, supervisor, namespace="fresh", production_recovery=production)
        context = local_operator_context("owner", "fresh")
        with pytest.raises(JobError, match="different training namespace"):
            manager.reconcile_job(context, "job")
        job = manager.submit(context, TrainingJobRequest(imported.import_id, validated.validation_id, "qualification"))
        try:
            active = manager.dispatch_next(context)
            assert active.job_id == job.job_id and len(children) == 1
            with pytest.raises(JobError, match="active or unresolved"):
                manager.dispatch_next(context)
            if mode == "revoked":
                deadline = time.monotonic() + 25
                while not (tmp_path / "fixture-active").is_file() and children[0].poll() is None:
                    assert time.monotonic() < deadline, "worker did not reach revocation barrier"
                    time.sleep(0.05)
                assert (tmp_path / "fixture-active").is_file()
                (tmp_path / "fixture-revoked").touch()
                with pytest.raises(QuiescenceEvidenceError, match="withdrawn"):
                    manager.refresh(context, job.job_id)
                with pytest.raises(QuiescenceEvidenceError, match="exclusion timed out"):
                    with application_writer_lock(database).hold(exclusive=True, timeout_seconds=0.2):
                        pytest.fail("revocation freed an active child's writer lease")
                (tmp_path / "fixture-release").touch()
                assert children[0].wait(timeout=20) == 79
                assert not list(destination.glob("executions/*/result.json"))
                history = TrainingJobRepository(database, historical_only=True)
                assert history.get_job_row("job")["state"] == "UNRESOLVED"
                assert history.get_job_row(job.job_id)["state"] in {"STARTING", "RUNNING"}
                with application_writer_lock(database).hold(exclusive=True, timeout_seconds=1):
                    pass
                return
            record = active
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                record = manager.refresh(context, job.job_id)
                if record.state not in {"STARTING", "RUNNING", "CANCEL_REQUESTED"}:
                    break
                time.sleep(0.1)
            assert record.state == "SUCCEEDED", (record.error, record.attempts)
            assert children[0].returncode == 0
            assert record.attempts[0]["candidate_integrity"] == "verified"
            execution = record.attempts[0]["worker_execution_id"]
            execution_dir = destination / "executions" / execution
            candidate_root = destination / "candidates" / execution
            # The live supervisor already verified this result during job
            # finalization. Reconciliation would require its recorded owner
            # to exit, so exercise the same verifier directly for the tamper check.
            request = TrainingWorkerRequest.from_dict(
                json.loads((execution_dir / "request.json").read_text(encoding="utf-8"))
            )
            result = json.loads((execution_dir / "result.json").read_text(encoding="utf-8"))
            if production:
                with scope():
                    verified = _verify_candidate_for_request(request, candidate_root, result)
            else:
                verified = _verify_candidate_for_request(request, candidate_root, result)
            assert verified is not None and verified["bundle_verification"]["pair"]["status"] == "passed"
            receipts = list((candidate_root / "candidates").glob("*/candidate_receipt.json"))
            assert len(receipts) == 1
            receipt = json.loads(receipts[0].read_text(encoding="utf-8"))
            assert receipt[authority_field]["namespace"] == "fresh"
            assert receipt[authority_field]["epoch"] == epoch
            assert receipt["deployment_authorized"] is False
            from mvtec_system.model_registry import ModelRegistry, ModelRegistryError
            with pytest.raises(ModelRegistryError, match="qualification candidates|separate promotion"):
                ModelRegistry._load_candidate(receipts[0].parent)
            provenance = receipts[0].parent / "provenance" / "training_execution.json"
            changed = json.loads(provenance.read_text(encoding="utf-8"))
            changed[authority_field]["epoch"] = "different-epoch"
            provenance.write_text(json.dumps(changed), encoding="utf-8")
            with pytest.raises(WorkerError) as error:
                if production:
                    with scope():
                        _verify_candidate_for_request(request, candidate_root, result)
                else:
                    _verify_candidate_for_request(request, candidate_root, result)
            assert error.value.code == "CANDIDATE_AUTHORITY_MISMATCH"
        finally:
            if mode == "revoked":
                (tmp_path / "fixture-release").touch()
            for child in children:
                if child.poll() is None:
                    try:
                        if mode != "revoked":
                            manager.cancel(context, job.job_id)
                    finally:
                        try:
                            child.wait(timeout=10)
                        except __import__("subprocess").TimeoutExpired:
                            child.kill()
                            child.wait(timeout=5)
    assert TrainingJobRepository(database, historical_only=True).get_job_row("job")["state"] == "UNRESOLVED"
    if production:
        from mvtec_system import namespace_handoff
        def revoked(*args):
            raise QuiescenceEvidenceError("qualification source fence withdrawn")
        monkeypatch.setattr(namespace_handoff, "read_production_ticket", revoked)
        with pytest.raises(QuiescenceEvidenceError, match="withdrawn"):
            manager.dispatch_next(context)
