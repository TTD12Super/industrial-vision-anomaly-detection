"""Offline execution authority for isolated recovery qualification.

The existing application does not open this schema. A production adapter must
independently establish the source fence and keep it in force across restart.
"""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import wraps
import json
from pathlib import Path
import re
import sqlite3
import stat
import threading
import weakref

from .maintenance_quiescence import MaintenanceWriterLock, QuiescenceEvidenceError


ISOLATED_SCHEMA = "inspectra-training-jobs-isolated-recovery-v1"
HANDOFF_SCHEMA = "inspectra-training-jobs-authority-v1"
_LEGACY_SCHEMA = "inspectra-training-jobs-v1"
_LOCKS = weakref.WeakValueDictionary()
_LOCKS_GUARD = threading.Lock()


def application_writer_lock(database: Path) -> MaintenanceWriterLock:
    path = Path(database).absolute().parent.resolve() / ".inspectra-maintenance-writers.lock"
    with _LOCKS_GUARD:
        lock = _LOCKS.get(path)
        if lock is None:
            lock = MaintenanceWriterLock(path)
            _LOCKS[path] = lock
        return lock


@contextmanager
def legacy_mutation_guard(database: Path):
    """Fence existing application clients on the standard management ledger."""
    with application_writer_lock(database).hold(timeout_seconds=1):
        require_legacy_ledger(database)
        yield


def require_legacy_ledger(database: Path) -> None:
    """Read the current ledger marker without taking the parent's writer lock."""
    try:
        IsolatedNamespaceHandoff._node(database, directory=False)
    except FileNotFoundError:
        # An absent leaf is allowed for standalone installations. An absent
        # or redirected parent is not evidence of a standalone installation.
        IsolatedNamespaceHandoff._node(database.parent, directory=True)
        return
    db = sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=1)
    try:
        schema = db.execute("SELECT value FROM job_meta WHERE key='schema'").fetchone()
    finally:
        db.close()
    if schema != (_LEGACY_SCHEMA,):
        raise QuiescenceEvidenceError("execution authority is unavailable to this application entrypoint")


def legacy_mutation(database_for):
    def decorate(method):
        @wraps(method)
        def guarded(*args, **kwargs):
            database = database_for(*args, **kwargs)
            if database is None:
                return method(*args, **kwargs)
            with legacy_mutation_guard(database):
                return method(*args, **kwargs)
        return guarded
    return decorate


def managed_worker_ledger(worker_root: Path) -> Path | None:
    root = Path(worker_root).absolute().resolve(strict=False)
    if root.name == "workers":
        return root.parent / "jobs.sqlite"
    if root.parent.name == "workers":
        return root.parent.parent / "jobs.sqlite"
    return None


@dataclass(frozen=True)
class RecoveryEvidence:
    """Identity of an independently verified, still-enforced recovery fence."""

    storage_id: str
    source: str
    destination: str
    checkpoint_sha256: str
    fence_epoch: str


class IsolatedNamespaceHandoff:
    """Qualification interface. The verifier must hold its fence until exit.

    The trusted verifier receives no operator-supplied evidence. Its context
    must independently attest writer exclusion and current quiescence. The
    verifier is entered before the writer lock and SQLite transaction.
    """

    def __init__(self, database: Path, worker_parent: Path, verified_fence):
        self.database = Path(database).absolute()
        self.worker_parent = Path(worker_parent).absolute()
        self.verified_fence = verified_fence
        self.lock = MaintenanceWriterLock(self.database.parent / ".inspectra-maintenance-writers.lock")

    @staticmethod
    def _node(path: Path, *, directory: bool) -> tuple[int, int]:
        info = path.lstat()
        check = stat.S_ISDIR if directory else stat.S_ISREG
        if not check(info.st_mode) or path.resolve(strict=True) != path:
            raise QuiescenceEvidenceError("handoff storage is redirected or invalid")
        return info.st_dev, info.st_ino

    @contextmanager
    def _transaction(self, *, exclusive: bool):
        if self.verified_fence is None:
            raise QuiescenceEvidenceError("an independent source fence is required")
        with self.verified_fence() as evidence, self.lock.hold(exclusive=exclusive, timeout_seconds=1):
            if (not isinstance(evidence, RecoveryEvidence)
                    or any(not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name)
                           for name in (evidence.source, evidence.destination))
                    or evidence.source == evidence.destination
                    or any(not isinstance(value, str) or not value or len(value) > 256
                           for value in (evidence.storage_id, evidence.fence_epoch))
                    or not isinstance(evidence.checkpoint_sha256, str)
                    or not re.fullmatch(r"[a-f0-9]{64}", evidence.checkpoint_sha256)):
                raise QuiescenceEvidenceError("recovery fence identity is incomplete")

            database_id = self._node(self.database, directory=False)
            parent_id = self._node(self.worker_parent, directory=True)
            source_root = self.worker_parent / evidence.source
            destination_root = self.worker_parent / evidence.destination
            source_id = self._node(source_root, directory=True)
            destination_id = self._node(destination_root, directory=True)
            if (source_id == destination_id
                    or len({identity[0] for identity in (database_id, parent_id, source_id, destination_id)}) != 1):
                raise QuiescenceEvidenceError("recovery storage must have distinct roots on one filesystem")
            payload = json.dumps({
                **asdict(evidence), "database": database_id, "worker_parent": parent_id,
                "source_root": source_id, "destination_root": destination_id,
            }, sort_keys=True)
            db = sqlite3.connect(self.database.as_uri() + "?mode=rw", uri=True, timeout=1)
            try:
                # The coordination lock pins authority across the operation.
                db.execute("BEGIN IMMEDIATE" if exclusive else "BEGIN")
                yield db, evidence, payload, destination_root
                db.commit()
            except BaseException:
                db.rollback()
                raise
            finally:
                db.close()

    def handoff(self) -> None:
        with self._transaction(exclusive=True) as (db, evidence, payload, destination_root):
            schema = db.execute("SELECT value FROM job_meta WHERE key='schema'").fetchone()
            if schema != (ISOLATED_SCHEMA,):
                raise QuiescenceEvidenceError("handoff requires a prepared isolated recovery database")
            if next(destination_root.iterdir(), None) is not None:
                raise QuiescenceEvidenceError("destination worker root is not empty")
            if db.execute(
                "SELECT 1 FROM jobs WHERE namespace<>? OR state IN ('STARTING','RUNNING','CANCEL_REQUESTED')",
                (evidence.source,),
            ).fetchone() or db.execute(
                "SELECT 1 FROM attempts WHERE state IN ('LAUNCHING','RUNNING','CANCEL_REQUESTED')"
            ).fetchone():
                raise QuiescenceEvidenceError("active or conflicting training state prevents handoff")
            db.execute("INSERT INTO job_meta(key,value) VALUES('execution_authority',?)", (payload,))
            db.execute("UPDATE job_meta SET value=? WHERE key='schema'", (HANDOFF_SCHEMA,))

    @contextmanager
    def execution(self, namespace: str, worker_root: Path):
        """Hold authority across a qualification operation and its cleanup."""
        with self._transaction(exclusive=True) as (db, evidence, payload, destination_root):
            rows = dict(db.execute("SELECT key,value FROM job_meta WHERE key IN ('schema','execution_authority')"))
            if (rows.get("schema") != HANDOFF_SCHEMA or rows.get("execution_authority") != payload
                    or namespace != evidence.destination or Path(worker_root).absolute() != destination_root):
                raise QuiescenceEvidenceError("execution authority is absent, stale or held by another namespace")
            yield
