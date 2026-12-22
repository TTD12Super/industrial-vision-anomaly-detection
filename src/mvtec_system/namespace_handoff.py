"""Namespace handoff and execution leases for protected and isolated recovery."""

from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import threading
import weakref

from .maintenance_quiescence import MaintenanceWriterLock, QuiescenceEvidenceError
from .production_recovery import production_fence, read_production_ticket


ISOLATED_SCHEMA = "inspectra-training-jobs-isolated-recovery-v1"
HANDOFF_SCHEMA = "inspectra-training-jobs-authority-v1"
_LEGACY_SCHEMA = "inspectra-training-jobs-v1"
_LOCKS = weakref.WeakValueDictionary()
_LOCKS_GUARD = threading.Lock()
_QUALIFICATION = threading.local()


def qualification_grant():
    return getattr(_QUALIFICATION, "grant", None)


def qualification_matches(database: Path, namespace: str | None = None, worker_root: Path | None = None) -> bool:
    grant = qualification_grant()
    return (grant is not None and database == grant["database"]
            and (namespace is None or namespace == grant["namespace"])
            and (worker_root is None or worker_root.resolve() == grant["worker_root"]))


def child_qualification(ledger: Path, worker_root: Path, requested: dict) -> dict:
    """Validate the inherited Linux writer lease and its durable identity."""
    production = requested.get("purpose") == "production"
    protected = os.environ.get("INSPECTRA_DEPLOYMENT_MODE") == "protected_cloud"
    if (os.name != "posix" or production != protected
            or requested.get("purpose") not in {"isolated-test", "production"}
            or type(requested.get("fd")) is not int):
        raise QuiescenceEvidenceError("child execution authority is unavailable")
    fd = requested["fd"]
    lock = ledger.parent / ".inspectra-maintenance-writers.lock"
    info = os.fstat(fd)
    if (IsolatedNamespaceHandoff._node(lock, directory=False) != (info.st_dev, info.st_ino)
            or not any("FLOCK" in line and ("READ" if production else "WRITE") in line
                       for line in Path(f"/proc/self/fdinfo/{fd}").read_text().splitlines())):
        raise QuiescenceEvidenceError("isolated child does not own the inherited lease")
    db = sqlite3.connect(ledger.as_uri() + "?mode=ro", uri=True, timeout=1)
    try:
        rows = dict(db.execute("SELECT key,value FROM job_meta WHERE key IN ('schema','execution_authority')"))
    finally:
        db.close()
    evidence = json.loads(rows["execution_authority"])
    if production:
        _check_production_payload(ledger, worker_root, evidence)
    elif not evidence["storage_id"].startswith("test-only:") or not ledger.is_relative_to(Path("/tmp")):
        raise QuiescenceEvidenceError("isolated child authority is unavailable")
    expected = {
        "purpose": "production" if production else "isolated-test", "namespace": evidence["destination"],
        "epoch": evidence["fence_epoch"], "checkpoint_sha256": evidence["checkpoint_sha256"], "fd": fd,
    }
    def same_node(path: Path, key: str, *, directory: bool) -> bool:
        current = IsolatedNamespaceHandoff._node(path, directory=directory)
        recorded = tuple(evidence[key])
        # Nitro device numbers may change across a reboot. The production
        # ticket independently matches the current device to the EBS ID.
        return current[1:] == recorded[1:] if production else current == recorded

    if (rows["schema"] != HANDOFF_SCHEMA or requested != expected
            or worker_root.name != expected["namespace"]
            or not same_node(worker_root, "destination_root", directory=True)
            or not same_node(ledger, "database", directory=False)):
        raise QuiescenceEvidenceError("isolated child authority differs from the committed handoff")
    return {key: value for key, value in expected.items() if key != "fd"}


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


def worker_mutation(method):
    @wraps(method)
    def guarded(self, *args, **kwargs):
        supervisor = getattr(self, "supervisor", self)
        root = Path(supervisor.config.worker_root)
        ledger = managed_worker_ledger(root)
        if qualification_grant() is not None:
            if ledger is None or not qualification_matches(ledger, worker_root=root):
                raise QuiescenceEvidenceError("worker root is outside the isolated execution authority")
            grant = qualification_grant()
            paths = (supervisor.config.managed_root,)
            if grant["child"]["purpose"] != "production":
                paths += (supervisor.config.torch_hub_cache,)
            for path in paths:
                if not Path(path).resolve(strict=True).is_relative_to(ledger.parent):
                    raise QuiescenceEvidenceError("isolated worker inputs must stay inside qualification storage")
            return method(self, *args, **kwargs)
        if ledger is None:
            return method(self, *args, **kwargs)
        with legacy_mutation_guard(ledger):
            return method(self, *args, **kwargs)
    return guarded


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


def _archived_history(db, destination: str) -> str:
    jobs = db.execute("SELECT * FROM jobs WHERE namespace<>? ORDER BY job_id", (destination,)).fetchall()
    attempts = db.execute(
        "SELECT a.* FROM attempts a JOIN jobs j ON j.job_id=a.job_id "
        "WHERE j.namespace<>? ORDER BY a.attempt_id", (destination,),
    ).fetchall()
    return hashlib.sha256(json.dumps([list(map(tuple, jobs)), list(map(tuple, attempts))],
                                     separators=(",", ":")).encode()).hexdigest()


def _check_production_payload(database: Path, root: Path, payload: dict) -> dict:
    ticket = read_production_ticket(database, root)
    if (payload.get("purpose") != "production"
            or payload.get("custody") != _durable_custody(ticket)
            or (payload["storage_id"], payload["source"], payload["destination"],
                payload["checkpoint_sha256"], payload["fence_epoch"])
            != (ticket["destination_volume"], ticket["source"], ticket["destination"],
                ticket["checkpoint_sha256"], ticket["epoch"])):
        raise QuiescenceEvidenceError("production authority conflicts with the committed recovery epoch")
    return ticket


def _durable_custody(ticket: dict) -> dict:
    facts = {key: ticket[key] for key in (
        "source_instance", "destination_instance", "source_volume", "destination_volume",
        "drain_evidence_sha256", "restart_fence_sha256", "custody_evidence_sha256",
    )}
    return facts | {"database_inode": ticket["database_identity"][1], "worker_inode": ticket["worker_identity"][1]}


def check_production_ledger(db, database: Path, root: Path, payload: dict) -> None:
    _check_production_payload(database, root, payload)
    if payload["archived_history"] != _archived_history(db, payload["destination"]):
        raise QuiescenceEvidenceError("archived training history changed after handoff")


@contextmanager
def production_execution(database: Path, root: Path):
    """Hold a shared lease that the worker can inherit across parent exit."""
    if os.environ.get("INSPECTRA_DEPLOYMENT_MODE") != "protected_cloud" or qualification_grant() is not None:
        raise QuiescenceEvidenceError("production authority requires protected-cloud execution")
    with application_writer_lock(database).hold(retain_inherited=True, timeout_seconds=1) as fd:
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=1)) as db:
            db.execute("BEGIN")
            rows = dict(db.execute("SELECT key,value FROM job_meta WHERE key IN ('schema','execution_authority')"))
            if rows.get("schema") != HANDOFF_SCHEMA or fd is None:
                raise QuiescenceEvidenceError("production handoff is not committed")
            payload = json.loads(rows["execution_authority"])
            check_production_ledger(db, database, root, payload)
        _QUALIFICATION.grant = {
            "database": database, "worker_root": root, "namespace": payload["destination"],
            "payload": rows["execution_authority"],
            "child": {"purpose": "production", "namespace": payload["destination"],
                      "epoch": payload["fence_epoch"], "checkpoint_sha256": payload["checkpoint_sha256"], "fd": fd},
        }
        try:
            yield
        finally:
            _QUALIFICATION.grant = None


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
    def _transaction(self, *, exclusive: bool, qualification: bool = False, production_handoff: bool = False):
        if self.verified_fence is None:
            raise QuiescenceEvidenceError("an independent source fence is required")
        lock = application_writer_lock(self.database) if qualification else self.lock
        with self.verified_fence() as evidence, lock.hold(
                exclusive=exclusive, timeout_seconds=1, retain_inherited=qualification) as fd:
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
            # Release G wrote directly under workers/. Preserve those files
            # in place and allocate only the destination a nested root.
            source_root = self.worker_parent if production_handoff else self.worker_parent / evidence.source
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
                db.execute("BEGIN IMMEDIATE" if exclusive and not qualification else "BEGIN")
                yield db, evidence, payload, destination_root, fd
                db.commit()
            except BaseException:
                db.rollback()
                raise
            finally:
                db.close()

    def handoff(self) -> None:
        self._handoff(production=False)

    @classmethod
    def handoff_production(cls, database: Path, root: Path) -> None:
        def provider():
            return production_fence(database, root)
        cls(database, root.parent, provider)._handoff(production=True)

    def _handoff(self, *, production: bool) -> None:
        with self._transaction(exclusive=True, production_handoff=production) as (db, evidence, payload, destination_root, _fd):
            schema = db.execute("SELECT value FROM job_meta WHERE key='schema'").fetchone()
            if production and schema == (HANDOFF_SCHEMA,):
                saved = json.loads(db.execute("SELECT value FROM job_meta WHERE key='execution_authority'").fetchone()[0])
                check_production_ledger(db, self.database, destination_root, saved)
                return
            if schema != (_LEGACY_SCHEMA if production else ISOLATED_SCHEMA,):
                raise QuiescenceEvidenceError("handoff requires the correct source ledger schema")
            if next(destination_root.iterdir(), None) is not None:
                raise QuiescenceEvidenceError("destination worker root is not empty")
            if db.execute(
                "SELECT 1 FROM jobs WHERE namespace<>? OR state IN ('STARTING','RUNNING','CANCEL_REQUESTED')",
                (evidence.source,),
            ).fetchone() or db.execute(
                "SELECT 1 FROM attempts WHERE state IN ('LAUNCHING','RUNNING','CANCEL_REQUESTED')"
            ).fetchone():
                raise QuiescenceEvidenceError("active or conflicting training state prevents handoff")
            if production:
                ticket = read_production_ticket(self.database, destination_root)
                record = json.loads(payload) | {
                    "purpose": "production", "archived_history": _archived_history(db, evidence.destination),
                    "custody": _durable_custody(ticket),
                }
                _check_production_payload(self.database, destination_root, record)
                payload = json.dumps(record, sort_keys=True)
            db.execute("INSERT INTO job_meta(key,value) VALUES('execution_authority',?)", (payload,))
            db.execute("UPDATE job_meta SET value=? WHERE key='schema'", (HANDOFF_SCHEMA,))

    @contextmanager
    def execution(self, namespace: str, worker_root: Path):
        """Hold authority across a qualification operation and its cleanup."""
        with self._transaction(exclusive=True) as (db, evidence, payload, destination_root, _fd):
            rows = dict(db.execute("SELECT key,value FROM job_meta WHERE key IN ('schema','execution_authority')"))
            if (rows.get("schema") != HANDOFF_SCHEMA or rows.get("execution_authority") != payload
                    or namespace != evidence.destination or Path(worker_root).absolute() != destination_root):
                raise QuiescenceEvidenceError("execution authority is absent, stale or held by another namespace")
            yield

    @contextmanager
    def qualify_destination_for_test(self):
        """Synchronous Linux qualification, deliberately unavailable in production."""
        if (os.name != "posix" or os.environ.get("INSPECTRA_DEPLOYMENT_MODE") == "protected_cloud"
                or qualification_grant() is not None):
            raise QuiescenceEvidenceError("isolated test execution is unavailable")
        with self._transaction(exclusive=True, qualification=True) as (db, evidence, payload, root, fd):
            rows = dict(db.execute("SELECT key,value FROM job_meta WHERE key IN ('schema','execution_authority')"))
            if (not evidence.storage_id.startswith("test-only:") or rows.get("schema") != HANDOFF_SCHEMA
                    or rows.get("execution_authority") != payload or fd is None
                    or managed_worker_ledger(root) != self.database
                    or not self.database.is_relative_to(Path("/tmp"))):
                raise QuiescenceEvidenceError("isolated qualification ledger is not authorized")
            db.commit()
            _QUALIFICATION.grant = {
                "database": self.database, "worker_root": root, "namespace": evidence.destination,
                "payload": payload,
                "child": {"purpose": "isolated-test", "namespace": evidence.destination,
                          "epoch": evidence.fence_epoch, "checkpoint_sha256": evidence.checkpoint_sha256, "fd": fd},
            }
            try:
                yield
            finally:
                _QUALIFICATION.grant = None
