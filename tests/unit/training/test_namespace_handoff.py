from contextlib import contextmanager
from dataclasses import replace
import sqlite3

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
    evidence = RecoveryEvidence("isolated-volume", "legacy", "fresh", "a" * 64, "fence-1")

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
