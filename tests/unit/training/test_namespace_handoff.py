from contextlib import contextmanager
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


def _install_child_test_encoder():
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

    TrainingOrchestrator._get_encoder = lambda self, config, cache: SharedDINOv2(
        config=config, backbone=Backbone(), device="cpu")


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="requires Linux inherited flock and procfs")
def test_authorized_destination_runs_worker_and_verifies_candidate(recovery, tmp_path, monkeypatch):
    from PIL import Image
    from mvtec_system.data.dataset_import import DatasetImportLimits, DatasetImportRequest, import_dataset
    from mvtec_system.data.managed_validation import ManagedDatasetValidationRequest, validate_managed_dataset
    from mvtec_system.training_jobs import TrainingJobManager, TrainingJobRequest, local_operator_context
    from mvtec_system.training_worker import (
        TrainingWorkerRequest, WorkerError, WorkerSupervisor, WorkerSupervisorConfig,
        _verify_candidate_for_request,
    )

    database, workers, evidence, verifier = recovery
    handoff = IsolatedNamespaceHandoff(database, workers, verifier)
    handoff.handoff()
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
    destination = workers / "fresh"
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
            f"runpy.run_path({str(Path(__file__).resolve())!r})['_install_child_test_encoder'](); "
            "from mvtec_system.training_worker import run_worker_entry; "
            "raise SystemExit(run_worker_entry())"
        )
        child = spawn([argv[0], "-c", code, *argv[3:]], **kwargs)
        children.append(child)
        return child

    supervisor._spawn = fixture_spawn
    with handoff.qualify_destination_for_test():
        manager = TrainingJobManager(TrainingJobRepository(database), supervisor, namespace="fresh")
        context = local_operator_context("owner", "fresh")
        with pytest.raises(JobError, match="different training namespace"):
            manager.reconcile_job(context, "job")
        job = manager.submit(context, TrainingJobRequest(imported.import_id, validated.validation_id, "qualification"))
        try:
            active = manager.dispatch_next(context)
            assert active.job_id == job.job_id and len(children) == 1
            with pytest.raises(JobError, match="active or unresolved"):
                manager.dispatch_next(context)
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
            verified = _verify_candidate_for_request(request, candidate_root, result)
            assert verified is not None and verified["bundle_verification"]["pair"]["status"] == "passed"
            receipts = list((candidate_root / "candidates").glob("*/candidate_receipt.json"))
            assert len(receipts) == 1
            receipt = json.loads(receipts[0].read_text(encoding="utf-8"))
            assert receipt["isolated_authority"]["namespace"] == "fresh"
            assert receipt["isolated_authority"]["epoch"] == evidence.fence_epoch
            assert receipt["deployment_authorized"] is False
            from mvtec_system.model_registry import ModelRegistry, ModelRegistryError
            with pytest.raises(ModelRegistryError, match="qualification candidates"):
                ModelRegistry._load_candidate(receipts[0].parent)
            provenance = receipts[0].parent / "provenance" / "training_execution.json"
            changed = json.loads(provenance.read_text(encoding="utf-8"))
            changed["isolated_authority"]["epoch"] = "different-epoch"
            provenance.write_text(json.dumps(changed), encoding="utf-8")
            with pytest.raises(WorkerError) as error:
                _verify_candidate_for_request(request, candidate_root, result)
            assert error.value.code == "CANDIDATE_AUTHORITY_MISMATCH"
        finally:
            for child in children:
                if child.poll() is None:
                    try:
                        manager.cancel(context, job.job_id)
                    finally:
                        child.wait(timeout=10)
    assert TrainingJobRepository(database, historical_only=True).get_job_row("job")["state"] == "UNRESOLVED"
