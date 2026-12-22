"""Durable, single-host training-job coordination for the local worker service.

This layer stores requests and attempts in SQLite and delegates all model work,
process ownership, and candidate verification to the existing worker supervisor.
It is a trusted local-operator interface, not an authentication boundary for a
remote client or a multi-host scheduler.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import StrEnum
import hashlib
from functools import wraps
import json
import os
from pathlib import Path
import stat
import sqlite3
import threading
import uuid
from typing import Any

from .training import TrainingConfig
from .training_worker import (
    _NamespaceLock,
    _mutex_name,
    _read_json,
    TrainingWorkerHandle,
    WorkerError,
    WorkerExecutionReceipt,
    WorkerSupervisor,
    _current_process_identity,
    _identity_is_alive,
    _training_config_dict,
    request_worker_stop,
)
from .maintenance_quiescence import (
    QuiescenceCertificate,
    QuiescenceEvidenceError,
    capture_storage_identity,
    certificate_from_json,
    create_certificate,
    state_fingerprint,
    verify_certificate,
)
from .namespace_handoff import (
    HANDOFF_SCHEMA, ISOLATED_SCHEMA, application_writer_lock, check_production_ledger,
    production_execution, qualification_grant, qualification_matches,
)


JOB_SCHEMA_VERSION = 1
JOB_DB_SCHEMA = "inspectra-training-jobs-v1"
_AUTHORITY = object()
_SAFE_KEY_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._:-")


class JobError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message}


class JobState(StrEnum):
    QUEUED = "QUEUED"
    STARTING = "STARTING"
    RUNNING = "RUNNING"
    CANCEL_REQUESTED = "CANCEL_REQUESTED"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    TIMED_OUT = "TIMED_OUT"
    INTERRUPTED = "INTERRUPTED"
    UNRESOLVED = "UNRESOLVED"


class AttemptState(StrEnum):
    LAUNCHING = "LAUNCHING"
    RUNNING = "RUNNING"
    CANCEL_REQUESTED = "CANCEL_REQUESTED"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    TIMED_OUT = "TIMED_OUT"
    INTERRUPTED = "INTERRUPTED"
    UNRESOLVED = "UNRESOLVED"


_TERMINAL = {JobState.SUCCEEDED.value, JobState.FAILED.value, JobState.CANCELLED.value,
             JobState.TIMED_OUT.value, JobState.INTERRUPTED.value}
_WORKER_TO_JOB = {"STARTING": JobState.STARTING.value, "RUNNING": JobState.RUNNING.value,
                  "STOPPING": JobState.CANCEL_REQUESTED.value, "SUCCEEDED": JobState.SUCCEEDED.value,
                  "FAILED": JobState.FAILED.value, "TIMED_OUT": JobState.TIMED_OUT.value,
                  "INTERRUPTED": JobState.INTERRUPTED.value, "UNRESOLVED": JobState.UNRESOLVED.value}
_RETRYABLE_CODES = {
    "STARTUP_HANDSHAKE_FAILED", "CHILD_EXECUTION_FAILED", "CHILD_PROCESS_FAILED",
    "UNVERIFIED_ZERO_EXIT", "CONTROLLED_FAILURE", "EXECUTION_TIMEOUT", "COOPERATIVE_STOPPED",
    "OPERATOR_RECONCILED_INTERRUPTED",
}


@dataclass(frozen=True)
class AuthorizationContext:
    """Context minted by trusted local service composition, never a job payload."""

    principal_id: str
    namespace: str
    operations: frozenset[str]
    _issuer: object


def local_operator_context(principal_id: str = "local-operator", namespace: str = "default") -> AuthorizationContext:
    """Create the CLI's trusted local-operator context; not remote authentication."""
    return AuthorizationContext(principal_id, namespace,
                                frozenset({"submit", "inspect", "list", "cancel", "retry", "dispatch", "recover"}),
                                _AUTHORITY)


@dataclass(frozen=True)
class TrainingJobRequest:
    import_id: str
    validation_id: str
    idempotency_key: str
    training_config: TrainingConfig = TrainingConfig(batch_size=2)


@dataclass(frozen=True)
class TrainingJobPolicy:
    maximum_queued_jobs: int = 10
    maximum_active_workers: int = 1
    maximum_attempts: int = 3
    busy_timeout_seconds: float = 5.0

    def __post_init__(self) -> None:
        for name in ("maximum_queued_jobs", "maximum_active_workers", "maximum_attempts"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if self.maximum_active_workers != 1:
            raise ValueError("This local worker namespace supports exactly one active worker.")
        if type(self.busy_timeout_seconds) not in (int, float) or not 0 < self.busy_timeout_seconds <= 60:
            raise ValueError("busy_timeout_seconds must be in (0, 60].")


@dataclass(frozen=True)
class TrainingJobRecord:
    job_id: str
    namespace: str
    principal_id: str
    state: str
    idempotency_key: str
    request_fingerprint: str
    request: dict[str, Any]
    submitted_at_utc: str
    updated_at_utc: str
    error: dict[str, str] | None
    attempts: tuple[dict[str, Any], ...] = ()


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _json_object(value: str) -> dict[str, Any]:
    result = json.loads(value)
    if not isinstance(result, dict):
        raise JobError("DATABASE_RECORD_INVALID", "A persisted job record is not an object.")
    return result


def _writer_coordinated(method):
    """Hold observer/writer coordination across state and worker operations."""
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        if (self.production_recovery and qualification_grant() is None
                and method.__name__ not in {"get", "list"}):
            with production_execution(self.repository.database, Path(self.supervisor.config.worker_root)):
                return wrapped(self, *args, **kwargs)
        with self.repository.maintenance_lock.hold(
                exclusive=False, timeout_seconds=self.policy.busy_timeout_seconds):
            if method.__name__ not in {"get", "list"}:
                grant = qualification_grant()
                if grant is not None and not qualification_matches(
                        self.repository.database, self.namespace, Path(self.supervisor.config.worker_root)):
                    raise JobError("EXECUTION_AUTHORITY_REQUIRED", "Training namespace does not own execution authority.")
                with self.repository.transaction_scope():
                    pass
            return method(self, *args, **kwargs)
    return wrapped


class TrainingJobRepository:
    """Transactional SQLite store. Database and WAL must be local trusted storage."""

    def __init__(self, database: Path, *, busy_timeout_seconds: float = 5.0,
                 historical_only: bool = False) -> None:
        self.database = Path(database).expanduser().absolute()
        self.busy_timeout_seconds = busy_timeout_seconds
        self.historical_only = historical_only
        self.maintenance_lock = application_writer_lock(self.database)
        if historical_only or qualification_matches(self.database):
            with self.transaction_scope(historical_read=True):
                pass
        else:
            self.database.parent.mkdir(parents=True, exist_ok=True)
            with self.maintenance_lock.hold(exclusive=True, timeout_seconds=max(30.0, busy_timeout_seconds)):
                self._initialize()

    def _connect(self, *, read_only: bool = False) -> sqlite3.Connection:
        if self.historical_only and not read_only:
            raise JobError("EXECUTION_AUTHORITY_REQUIRED", "Historical training storage is read only.")
        target = self.database.as_uri() + "?mode=ro" if read_only else self.database
        connection = sqlite3.connect(target, uri=read_only, timeout=self.busy_timeout_seconds,
                                     isolation_level=None, check_same_thread=False)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute(f"PRAGMA busy_timeout={int(self.busy_timeout_seconds * 1000)}")
        connection.execute("PRAGMA synchronous=FULL")
        return connection

    def _check_schema(self, db: sqlite3.Connection, *, historical_read: bool = False) -> None:
        row = db.execute("SELECT value FROM job_meta WHERE key='schema'").fetchone()
        if row is not None and (row[0] == JOB_DB_SCHEMA
                                or historical_read and row[0] in {HANDOFF_SCHEMA, ISOLATED_SCHEMA}):
            return
        if row is not None and row[0] == HANDOFF_SCHEMA and qualification_matches(self.database):
            saved = db.execute("SELECT value FROM job_meta WHERE key='execution_authority'").fetchone()
            if saved is not None and saved[0] == qualification_grant()["payload"]:
                grant = qualification_grant()
                if grant["child"]["purpose"] == "production":
                    check_production_ledger(db, self.database, grant["worker_root"], json.loads(saved[0]))
                return
        raise JobError("UNSUPPORTED_DATABASE_SCHEMA", "Training job database schema is unsupported for this operation.")

    def _initialize(self) -> None:
        connection = self._connect()
        try:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("CREATE TABLE IF NOT EXISTS job_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            version = connection.execute("SELECT value FROM job_meta WHERE key='schema' ").fetchone()
            if version is not None and version[0] != JOB_DB_SCHEMA:
                raise JobError("UNSUPPORTED_DATABASE_SCHEMA", "Training job database schema is unsupported; no reset was performed.")
            connection.executescript(
                """CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    namespace TEXT NOT NULL,
                    principal_id TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    request_fingerprint TEXT NOT NULL,
                    request_json TEXT NOT NULL,
                    state TEXT NOT NULL,
                    sequence INTEGER NOT NULL,
                    submitted_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL,
                    error_json TEXT,
                    UNIQUE(namespace, principal_id, idempotency_key),
                    UNIQUE(namespace, sequence)
                );
                CREATE INDEX IF NOT EXISTS jobs_queue_order ON jobs(namespace, state, sequence, job_id);
                CREATE TABLE IF NOT EXISTS attempts (
                    attempt_id TEXT PRIMARY KEY,
                    job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE RESTRICT,
                    ordinal INTEGER NOT NULL,
                    state TEXT NOT NULL,
                    worker_execution_id TEXT NOT NULL UNIQUE,
                    request_fingerprint TEXT NOT NULL,
                    launch_owner_json TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL,
                    completed_at_utc TEXT,
                    result_json TEXT,
                    error_json TEXT,
                    candidate_integrity TEXT,
                    event_sequence INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(job_id, ordinal)
                );"""
            )
            connection.execute("INSERT OR IGNORE INTO job_meta(key,value) VALUES('schema',?)", (JOB_DB_SCHEMA,))
            connection.execute(
                "CREATE TABLE IF NOT EXISTS maintenance_quiescence ("
                "attempt_id TEXT PRIMARY KEY REFERENCES attempts(attempt_id) ON DELETE RESTRICT,"
                "job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE RESTRICT,"
                "worker_execution_id TEXT NOT NULL, request_fingerprint TEXT NOT NULL,"
                "certificate_json TEXT NOT NULL, certificate_sha256 TEXT NOT NULL,"
                "created_at_utc TEXT NOT NULL)"
            )
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def transaction_scope(self, *, historical_read: bool = False):
        return _Transaction(self, historical_read=historical_read)

    def get_job_row(self, job_id: str) -> sqlite3.Row | None:
        with self.transaction_scope(historical_read=True) as db:
            return db.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()

    def attempts_for(self, job_id: str) -> tuple[dict[str, Any], ...]:
        with self.transaction_scope(historical_read=True) as db:
            rows = db.execute("SELECT * FROM attempts WHERE job_id=? ORDER BY ordinal", (job_id,)).fetchall()
        return tuple(_attempt_dict(row) for row in rows)

    def store_quiescence_certificate(self, certificate: QuiescenceCertificate) -> None:
        """Persist separate evidence without changing job, attempt or artifacts.

        This table is intentionally not consulted by dispatch, startup recovery,
        lifecycle admission or safe-stop until a later reviewed integration.
        """
        if not isinstance(certificate, QuiescenceCertificate):
            raise QuiescenceEvidenceError("typed quiescence evidence is required")
        if certificate._authority is None:
            raise QuiescenceEvidenceError("persisted certificate lacks an internally collected process census")
        observation = certificate.process_observation
        if not verify_certificate(
            certificate, job_id=certificate.job_id, attempt_id=certificate.attempt_id,
            worker_execution_id=certificate.worker_execution_id, namespace=certificate.namespace,
            request_fingerprint=certificate.request_fingerprint,
            storage_identity=certificate.storage_identity, state_fingerprint=certificate.state_fingerprint,
            current_boot_id=observation.boot_id,
            current_process_snapshot_sha256=observation.snapshot_sha256,
        ):
            raise QuiescenceEvidenceError("certificate is malformed or internally inconsistent")
        payload = _canonical(certificate.payload() | {"certificate_sha256": certificate.certificate_sha256})
        now = _utc()
        with self.transaction_scope() as db:
            row = db.execute(
                "SELECT a.attempt_id,a.job_id,a.ordinal,a.state AS attempt_state,a.worker_execution_id,"
                "a.request_fingerprint,a.created_at_utc AS attempt_created_at_utc,"
                "a.updated_at_utc AS attempt_updated_at_utc,a.completed_at_utc,a.result_json,a.error_json AS attempt_error_json,"
                "a.candidate_integrity,a.event_sequence,j.state AS job_state,j.namespace,j.updated_at_utc AS job_updated_at_utc,"
                "j.error_json AS job_error_json "
                "FROM attempts a JOIN jobs j ON j.job_id=a.job_id "
                "WHERE a.attempt_id=? AND a.job_id=?", (certificate.attempt_id, certificate.job_id)).fetchone()
            if (row is None or row["job_state"] != JobState.UNRESOLVED.value
                    or row["attempt_state"] != AttemptState.UNRESOLVED.value
                    or row["worker_execution_id"] != certificate.worker_execution_id
                    or row["request_fingerprint"] != certificate.request_fingerprint
                    or row["namespace"] != certificate.namespace):
                raise QuiescenceEvidenceError("certificate identity or unresolved state does not match the database")
            persisted_state = {
                key: row[key] for key in (
                    "attempt_id", "job_id", "ordinal", "attempt_state", "worker_execution_id",
                    "request_fingerprint", "attempt_created_at_utc", "attempt_updated_at_utc",
                    "completed_at_utc", "result_json", "attempt_error_json", "candidate_integrity",
                    "event_sequence", "job_state", "namespace", "job_updated_at_utc", "job_error_json",
                )
            }
            if state_fingerprint(persisted_state) != certificate.state_fingerprint:
                raise QuiescenceEvidenceError("certificate state fingerprint does not match persisted records")
            prior = db.execute("SELECT certificate_json,certificate_sha256 FROM maintenance_quiescence WHERE attempt_id=?",
                               (certificate.attempt_id,)).fetchone()
            if prior is not None:
                if prior["certificate_json"] != payload or prior["certificate_sha256"] != certificate.certificate_sha256:
                    raise QuiescenceEvidenceError("conflicting certificate already exists")
                return
            db.execute(
                "INSERT INTO maintenance_quiescence(attempt_id,job_id,worker_execution_id,request_fingerprint,"
                "certificate_json,certificate_sha256,created_at_utc) VALUES(?,?,?,?,?,?,?)",
                (certificate.attempt_id, certificate.job_id, certificate.worker_execution_id,
                 certificate.request_fingerprint, payload, certificate.certificate_sha256, now))

    def quiescence_certificate(self, attempt_id: str) -> str | None:
        """Return the immutable serialized evidence; callers must revalidate freshness."""
        with self.transaction_scope() as db:
            row = db.execute("SELECT certificate_json FROM maintenance_quiescence WHERE attempt_id=?",
                             (attempt_id,)).fetchone()
        return None if row is None else str(row["certificate_json"])

    def quiescence_state_fingerprint(self, attempt_id: str) -> str:
        """Return the current state identity so stale certificates can be rejected."""
        with self.transaction_scope() as db:
            row = db.execute(
                "SELECT a.attempt_id,a.job_id,a.ordinal,a.state AS attempt_state,a.worker_execution_id,"
                "a.request_fingerprint,a.created_at_utc AS attempt_created_at_utc,"
                "a.updated_at_utc AS attempt_updated_at_utc,a.completed_at_utc,a.result_json,a.error_json AS attempt_error_json,"
                "a.candidate_integrity,a.event_sequence,j.state AS job_state,j.namespace,j.updated_at_utc AS job_updated_at_utc,"
                "j.error_json AS job_error_json FROM attempts a JOIN jobs j ON j.job_id=a.job_id "
                "WHERE a.attempt_id=?", (attempt_id,)).fetchone()
        if row is None:
            raise JobError("TRAINING_ATTEMPT_NOT_FOUND", "The training attempt does not exist.")
        return state_fingerprint(dict(row))

    def snapshot(self) -> dict[str, Any]:
        with self.transaction_scope() as db:
            jobs = db.execute("SELECT job_id,state,sequence FROM jobs ORDER BY sequence,job_id").fetchall()
            attempts = db.execute("SELECT attempt_id,job_id,ordinal,state,worker_execution_id FROM attempts ORDER BY created_at_utc,attempt_id").fetchall()
        return {"schema": JOB_DB_SCHEMA, "jobs": [dict(x) for x in jobs], "attempts": [dict(x) for x in attempts]}


class _Transaction:
    def __init__(self, repository: TrainingJobRepository, *, historical_read: bool = False) -> None:
        self.repository = repository
        self.historical_read = historical_read
        self.db: sqlite3.Connection | None = None
        self._guard = None

    def __enter__(self) -> sqlite3.Connection:
        try:
            guard = self.repository.maintenance_lock.hold(exclusive=False)
            guard.__enter__()
            self._guard = guard
            self.db = self.repository._connect(read_only=True) if self.historical_read else self.repository._connect()
            if self.historical_read:
                self.db.execute("PRAGMA query_only=ON")
            self.db.execute("BEGIN" if self.historical_read else "BEGIN IMMEDIATE")
            self.repository._check_schema(self.db, historical_read=self.historical_read)
            return self.db
        except sqlite3.OperationalError as exc:
            if self.db is not None:
                self.db.close()
            if self._guard is not None:
                self._guard.__exit__(type(exc), exc, exc.__traceback__)
            raise JobError("DATABASE_BUSY", "Training job storage is busy; retry the explicit operation.") from exc
        except BaseException as exc:
            if self.db is not None:
                self.db.close()
            if self._guard is not None:
                self._guard.__exit__(type(exc), exc, exc.__traceback__)
            raise

    def __exit__(self, kind, value, traceback) -> bool:
        assert self.db is not None
        try:
            self.db.rollback() if kind else self.db.commit()
        finally:
            self.db.close()
            if self._guard is not None:
                self._guard.__exit__(kind, value, traceback)
        if kind and isinstance(value, sqlite3.OperationalError):
            raise JobError("DATABASE_BUSY", "Training job storage operation could not complete.") from value
        return False


def _attempt_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {"attempt_id": row["attempt_id"], "ordinal": row["ordinal"], "state": row["state"],
            "worker_execution_id": row["worker_execution_id"], "request_fingerprint": row["request_fingerprint"],
            "created_at_utc": row["created_at_utc"], "updated_at_utc": row["updated_at_utc"],
            "completed_at_utc": row["completed_at_utc"],
            "result": None if row["result_json"] is None else _json_object(row["result_json"]),
            "error": None if row["error_json"] is None else _json_object(row["error_json"]),
            "candidate_integrity": row["candidate_integrity"],
            "event_sequence": row["event_sequence"]}


class TrainingJobManager:
    """Persistent queue and lifecycle coordination around a WorkerSupervisor."""

    def __init__(self, repository: TrainingJobRepository, supervisor: WorkerSupervisor,
                 *, policy: TrainingJobPolicy = TrainingJobPolicy(), namespace: str = "default",
                 lifecycle_gate: Any | None = None, production_recovery: bool = False) -> None:
        self.repository = repository
        self.supervisor = supervisor
        self.policy = policy
        self.namespace = namespace
        self.lifecycle_gate = lifecycle_gate
        self.production_recovery = production_recovery
        self._handles: dict[str, TrainingWorkerHandle] = {}
        self._lock = threading.RLock()

    @staticmethod
    def _maintenance_state_value(row: sqlite3.Row) -> dict[str, Any]:
        return {key: row[key] for key in (
            "attempt_id", "job_id", "ordinal", "attempt_state", "worker_execution_id",
            "request_fingerprint", "attempt_created_at_utc", "attempt_updated_at_utc",
            "completed_at_utc", "result_json", "attempt_error_json", "candidate_integrity",
            "event_sequence", "job_state", "namespace", "job_updated_at_utc", "job_error_json",
        )}

    def _require_maintenance_gate_closed(self) -> None:
        if self.lifecycle_gate is None:
            raise QuiescenceEvidenceError("host lifecycle gate is not configured")
        state = self.lifecycle_gate.state()
        if (state.get("status") != "CLOSING"
                or state.get("purpose") not in {"scheduled_shutdown", "release_maintenance"}):
            raise QuiescenceEvidenceError("maintenance evidence requires a closed host lifecycle gate")

    def _maintenance_attempt_evidence(self, row: sqlite3.Row, storage_uuid: str):
        worker_id = row["worker_execution_id"]
        worker_root = Path(self.supervisor.config.worker_root)
        storage_identity = capture_storage_identity(
            worker_root, worker_id, row["request_fingerprint"], storage_uuid)
        execution_dir = worker_root / "executions" / worker_id
        state = _read_json(execution_dir / "execution_state.json")
        if (state.get("worker_execution_id") != worker_id
                or state.get("request_fingerprint") != row["request_fingerprint"]
                or state.get("namespace_id") != self.supervisor._namespace_id):
            raise QuiescenceEvidenceError("worker state identity does not match the unresolved database attempt")
        try:
            owner = json.loads(row["launch_owner_json"])
        except (TypeError, json.JSONDecodeError) as exc:
            raise QuiescenceEvidenceError("persisted supervisor launch identity is malformed") from exc
        supervisor_identity = state.get("supervisor_identity")
        worker_identity = state.get("process_identity")
        if not isinstance(owner, dict) or not isinstance(supervisor_identity, dict) or not isinstance(worker_identity, dict):
            raise QuiescenceEvidenceError("worker or supervisor process identity is missing")
        identity_fields = ("pid", "start_ticks", "boot_id", "process_group", "session", "cgroups", "pid_namespace")
        if any(owner.get(key) != supervisor_identity.get(key) for key in identity_fields):
            raise QuiescenceEvidenceError("database and worker-state supervisor identities conflict")
        state_identity = state_fingerprint(self._maintenance_state_value(row))
        return worker_root, state, worker_identity, supervisor_identity, storage_identity, state_identity

    def _maintenance_rows(self, db: sqlite3.Connection) -> list[sqlite3.Row]:
        if self.production_recovery:
            saved = db.execute("SELECT value FROM job_meta WHERE key='execution_authority'").fetchone()
            if saved is None:
                raise QuiescenceEvidenceError("production authority is missing")
            payload = json.loads(saved[0])
            check_production_ledger(db, self.repository.database, Path(self.supervisor.config.worker_root), payload)
            if payload["destination"] != self.namespace:
                raise QuiescenceEvidenceError("maintenance namespace disagrees with production authority")
            if db.execute(
                "SELECT 1 FROM jobs WHERE state IN ('STARTING','RUNNING','CANCEL_REQUESTED') OR "
                "(namespace=? AND state='UNRESOLVED') UNION ALL "
                "SELECT 1 FROM attempts a JOIN jobs j ON j.job_id=a.job_id "
                "WHERE a.state IN ('LAUNCHING','RUNNING','CANCEL_REQUESTED') OR "
                "(j.namespace=? AND a.state='UNRESOLVED') LIMIT 1",
                (self.namespace, self.namespace),
            ).fetchone():
                raise QuiescenceEvidenceError("destination training is active or unresolved")
            return []
        active = db.execute(
            "SELECT COUNT(*) FROM jobs WHERE state IN (?,?,?)",
            (JobState.STARTING.value, JobState.RUNNING.value,
             JobState.CANCEL_REQUESTED.value),
        ).fetchone()[0]
        if active:
            raise QuiescenceEvidenceError("a non-unresolved training workload remains active")
        if db.execute(
            "SELECT 1 FROM attempts a LEFT JOIN jobs j ON j.job_id=a.job_id "
            "WHERE a.state IN ('LAUNCHING','RUNNING','CANCEL_REQUESTED') OR "
            "(a.state='UNRESOLVED' AND (j.job_id IS NULL OR j.namespace<>? OR j.state<>'UNRESOLVED')) "
            "UNION ALL SELECT 1 FROM jobs WHERE state='UNRESOLVED' AND namespace<>? LIMIT 1",
            (self.namespace, self.namespace),
        ).fetchone():
            raise QuiescenceEvidenceError("training evidence is active or outside the verified namespace")
        orphaned_jobs = db.execute(
            "SELECT COUNT(*) FROM jobs j WHERE j.namespace=? AND j.state=? AND NOT EXISTS ("
            "SELECT 1 FROM attempts a WHERE a.job_id=j.job_id AND a.state=?)",
            (self.namespace, JobState.UNRESOLVED.value, AttemptState.UNRESOLVED.value),
        ).fetchone()[0]
        if orphaned_jobs:
            raise QuiescenceEvidenceError("unresolved job has no matching unresolved attempt")
        return db.execute(
            "SELECT a.attempt_id,a.job_id,a.ordinal,a.state AS attempt_state,a.worker_execution_id,"
            "a.request_fingerprint,a.launch_owner_json,a.created_at_utc AS attempt_created_at_utc,"
            "a.updated_at_utc AS attempt_updated_at_utc,a.completed_at_utc,a.result_json,"
            "a.error_json AS attempt_error_json,a.candidate_integrity,a.event_sequence,"
            "j.state AS job_state,j.namespace,j.updated_at_utc AS job_updated_at_utc,j.error_json AS job_error_json "
            "FROM attempts a JOIN jobs j ON j.job_id=a.job_id "
            "WHERE j.namespace=? AND a.state=? ORDER BY j.sequence,j.job_id,a.ordinal",
            (self.namespace, AttemptState.UNRESOLVED.value),
        ).fetchall()

    def _maintenance_namespace_lock(self, timeout_seconds: float):
        name = _mutex_name(Path(self.supervisor.config.worker_root))
        lock = _NamespaceLock.create(name)
        if not lock.acquire(timeout_seconds):
            lock.close()
            raise QuiescenceEvidenceError("worker namespace lock is held or could not be acquired")
        return lock

    def certify_maintenance_quiescence(self, context: AuthorizationContext, *, storage_uuid: str) -> int:
        """Create missing evidence only while admission is closed and observers/writers are excluded."""
        self._authorize(context, "recover")
        if not isinstance(storage_uuid, str) or not storage_uuid:
            raise QuiescenceEvidenceError("persistent storage identity is required")
        self._require_maintenance_gate_closed()
        with self.repository.maintenance_lock.hold(exclusive=True, timeout_seconds=30.0):
            self._require_maintenance_gate_closed()
            lock = self._maintenance_namespace_lock(0.25)
            try:
                db = self.repository._connect()
                try:
                    db.execute("BEGIN IMMEDIATE")
                    if not self.production_recovery:
                        self.repository._check_schema(db)
                    rows = self._maintenance_rows(db)
                    for row in rows:
                        if row["job_state"] != JobState.UNRESOLVED.value or row["attempt_state"] != AttemptState.UNRESOLVED.value:
                            raise QuiescenceEvidenceError("job and attempt unresolved dispositions do not agree")
                        worker_root, _state, worker_identity, supervisor_identity, storage, state_id = \
                            self._maintenance_attempt_evidence(row, storage_uuid)
                        existing = db.execute(
                            "SELECT certificate_json,certificate_sha256 FROM maintenance_quiescence WHERE attempt_id=?",
                            (row["attempt_id"],)).fetchone()
                        if existing is not None:
                            certificate = certificate_from_json(str(existing["certificate_json"]))
                            observation_cert = create_certificate(
                                job_id=row["job_id"], attempt_id=row["attempt_id"],
                                worker_execution_id=row["worker_execution_id"], namespace=row["namespace"],
                                request_fingerprint=row["request_fingerprint"], storage_identity=storage,
                                state_fingerprint=state_id, worker_identity=worker_identity,
                                supervisor_identities=(supervisor_identity,),
                            )
                            if (existing["certificate_sha256"] != certificate.certificate_sha256
                                    or not verify_certificate(
                                        certificate, job_id=row["job_id"], attempt_id=row["attempt_id"],
                                        worker_execution_id=row["worker_execution_id"], namespace=row["namespace"],
                                        request_fingerprint=row["request_fingerprint"], storage_identity=storage,
                                        state_fingerprint=state_id,
                                        current_boot_id=observation_cert.process_observation.boot_id,
                                        current_process_snapshot_sha256=observation_cert.process_observation.snapshot_sha256)):
                                raise QuiescenceEvidenceError("existing maintenance certificate is stale or conflicting")
                            continue
                        certificate = create_certificate(
                            job_id=row["job_id"], attempt_id=row["attempt_id"],
                            worker_execution_id=row["worker_execution_id"], namespace=row["namespace"],
                            request_fingerprint=row["request_fingerprint"], storage_identity=storage,
                            state_fingerprint=state_id, worker_identity=worker_identity,
                            supervisor_identities=(supervisor_identity,),
                        )
                        payload = _canonical(certificate.payload() | {"certificate_sha256": certificate.certificate_sha256})
                        db.execute(
                            "INSERT INTO maintenance_quiescence(attempt_id,job_id,worker_execution_id,"
                            "request_fingerprint,certificate_json,certificate_sha256,created_at_utc) "
                            "VALUES(?,?,?,?,?,?,?)",
                            (row["attempt_id"], row["job_id"], row["worker_execution_id"],
                             row["request_fingerprint"], payload, certificate.certificate_sha256, _utc()),
                        )
                    db.commit()
                    return len(rows)
                except BaseException:
                    db.rollback()
                    raise
                finally:
                    db.close()
            finally:
                lock.close()

    def verify_maintenance_quiescence(self, *, storage_uuid: str,
                                      host_gate_fenced: bool = False) -> int:
        """Revalidate every unresolved certificate at the caller's maintenance boundary."""
        if not host_gate_fenced:
            self._require_maintenance_gate_closed()
        with self.repository.maintenance_lock.hold(exclusive=True, timeout_seconds=10.0):
            if not host_gate_fenced:
                self._require_maintenance_gate_closed()
            lock = self._maintenance_namespace_lock(0.1)
            try:
                db = self.repository._connect(read_only=True)
                try:
                    db.execute("BEGIN")
                    if not self.production_recovery:
                        self.repository._check_schema(db)
                    rows = self._maintenance_rows(db)
                    if self.production_recovery:
                        count = db.execute("SELECT COUNT(*) FROM jobs WHERE state='UNRESOLVED'").fetchone()[0]
                        db.commit()
                        return count
                    for row in rows:
                        if row["job_state"] != JobState.UNRESOLVED.value or row["attempt_state"] != AttemptState.UNRESOLVED.value:
                            raise QuiescenceEvidenceError("job and attempt unresolved dispositions do not agree")
                        _root, _state, worker_identity, supervisor_identity, storage, state_id = \
                            self._maintenance_attempt_evidence(row, storage_uuid)
                        saved = db.execute(
                            "SELECT certificate_json,certificate_sha256 FROM maintenance_quiescence WHERE attempt_id=?",
                            (row["attempt_id"],)).fetchone()
                        if saved is None:
                            raise QuiescenceEvidenceError("unresolved execution has no durable quiescence certificate")
                        certificate = certificate_from_json(str(saved["certificate_json"]))
                        observation = create_certificate(
                            job_id=row["job_id"], attempt_id=row["attempt_id"],
                            worker_execution_id=row["worker_execution_id"], namespace=row["namespace"],
                            request_fingerprint=row["request_fingerprint"], storage_identity=storage,
                            state_fingerprint=state_id, worker_identity=worker_identity,
                            supervisor_identities=(supervisor_identity,),
                        ).process_observation
                        if (saved["certificate_sha256"] != certificate.certificate_sha256
                                or not verify_certificate(
                                    certificate, job_id=row["job_id"], attempt_id=row["attempt_id"],
                                    worker_execution_id=row["worker_execution_id"], namespace=row["namespace"],
                                    request_fingerprint=row["request_fingerprint"], storage_identity=storage,
                                    state_fingerprint=state_id, current_boot_id=observation.boot_id,
                                    current_process_snapshot_sha256=observation.snapshot_sha256)):
                            raise QuiescenceEvidenceError("maintenance certificate is stale or inconsistent")
                    db.commit()
                    return len(rows)
                except BaseException:
                    db.rollback()
                    raise
                finally:
                    db.close()
            finally:
                lock.close()

    def _authorize(self, context: AuthorizationContext, operation: str, *, row: sqlite3.Row | None = None) -> None:
        if not isinstance(context, AuthorizationContext) or context._issuer is not _AUTHORITY:
            raise JobError("UNTRUSTED_AUTHORIZATION_CONTEXT", "A trusted service authorization context is required.")
        if context.namespace != self.namespace or operation not in context.operations:
            raise JobError("FORBIDDEN", "Authorization context does not permit this operation in the job namespace.")
        if row is not None and row["namespace"] != self.namespace:
            raise JobError("FORBIDDEN", "Job belongs to a different training namespace.")
        if row is not None and row["principal_id"] != context.principal_id and "admin" not in context.operations:
            raise JobError("FORBIDDEN", "Job is not accessible to this principal.")

    def _validate_request(self, request: TrainingJobRequest) -> tuple[dict[str, Any], str]:
        if not isinstance(request, TrainingJobRequest):
            raise JobError("INVALID_REQUEST", "A typed TrainingJobRequest is required.")
        if not _valid_id(request.import_id) or not _valid_id(request.validation_id):
            raise JobError("INVALID_REQUEST", "Import and validation identifiers must be generated hexadecimal IDs.")
        key = request.idempotency_key
        if not isinstance(key, str) or not 1 <= len(key) <= 128 or any(c not in _SAFE_KEY_CHARS for c in key):
            raise JobError("INVALID_IDEMPOTENCY_KEY", "Idempotency key must be 1–128 safe printable identifier characters.")
        try:
            worker_root, managed_root, cache, _python, protected = self.supervisor._validate_roots()
            gate = self.supervisor._parent_gate(request.import_id, request.validation_id, request.training_config,
                                                managed_root, worker_root / "candidates" / ("0" * 32), cache, protected)
        except (WorkerError, ValueError, OSError) as exc:
            raise JobError(getattr(exc, "code", "VALIDATION_FAILED"), "Managed import or validation is not current and training-eligible.") from exc
        body = {"import_id": request.import_id, "validation_id": request.validation_id,
                "import_content_fingerprint": gate["import_content_fingerprint"],
                "import_manifest_sha256": gate["import_manifest_sha256"],
                "dataset_spec_fingerprint": gate["dataset_spec_fingerprint"],
                "validation_policy_identity": gate["policy_identity"],
                "training_config": _training_config_dict(request.training_config),
                "deployment_authorized": False}
        return body, _sha(body)

    @_writer_coordinated
    def submit(self, context: AuthorizationContext, request: TrainingJobRequest) -> TrainingJobRecord:
        self._authorize(context, "submit")
        if (not isinstance(request, TrainingJobRequest) or not _valid_id(request.import_id)
                or not _valid_id(request.validation_id)):
            raise JobError("INVALID_REQUEST", "Import and validation identifiers must be generated hexadecimal IDs.")
        key = request.idempotency_key
        if not isinstance(key, str) or not 1 <= len(key) <= 128 or any(c not in _SAFE_KEY_CHARS for c in key):
            raise JobError("INVALID_IDEMPOTENCY_KEY", "Idempotency key must be 1–128 safe printable identifier characters.")
        body, fingerprint = self._validate_request(request)
        now = _utc()
        job_id = uuid.uuid4().hex
        try:
            with self.repository.transaction_scope() as db:
                existing = db.execute("SELECT * FROM jobs WHERE namespace=? AND principal_id=? AND idempotency_key=?",
                                      (self.namespace, context.principal_id, request.idempotency_key)).fetchone()
                if existing:
                    if existing["request_fingerprint"] != fingerprint:
                        raise JobError("IDEMPOTENCY_CONFLICT", "This idempotency key is already bound to a different canonical request.")
                    row = existing
                else:
                    queued = db.execute("SELECT COUNT(*) FROM jobs WHERE namespace=? AND state=?", (self.namespace, JobState.QUEUED.value)).fetchone()[0]
                    if queued >= self.policy.maximum_queued_jobs:
                        raise JobError("QUEUE_FULL", "The persistent training queue is at capacity.")
                    sequence = db.execute("SELECT COALESCE(MAX(sequence),0)+1 FROM jobs WHERE namespace=?", (self.namespace,)).fetchone()[0]
                    db.execute("INSERT INTO jobs VALUES(?,?,?,?,?,?,?,?,?,?,NULL)",
                               (job_id, self.namespace, context.principal_id, request.idempotency_key, fingerprint,
                                _canonical(body), JobState.QUEUED.value, sequence, now, now))
                    row = db.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        except sqlite3.IntegrityError as exc:
            raise JobError("IDEMPOTENCY_CONFLICT", "Concurrent submission conflicted with a durable uniqueness constraint.") from exc
        return self._record(row)

    @_writer_coordinated
    def get(self, context: AuthorizationContext, job_id: str) -> TrainingJobRecord:
        self._authorize(context, "inspect")
        row = self.repository.get_job_row(job_id)
        if row is None:
            raise JobError("JOB_NOT_FOUND", "Training job was not found.")
        self._authorize(context, "inspect", row=row)
        return self._record(row)

    @_writer_coordinated
    def list(self, context: AuthorizationContext, *, limit: int = 50, offset: int = 0) -> tuple[TrainingJobRecord, ...]:
        self._authorize(context, "list")
        if type(limit) is not int or not 1 <= limit <= 100 or type(offset) is not int or offset < 0:
            raise JobError("INVALID_PAGINATION", "List limit must be 1–100 and offset must be nonnegative.")
        with self.repository.transaction_scope(historical_read=True) as db:
            if "admin" in context.operations:
                rows = db.execute("SELECT * FROM jobs WHERE namespace=? ORDER BY sequence,job_id LIMIT ? OFFSET ?", (self.namespace, limit, offset)).fetchall()
            else:
                rows = db.execute("SELECT * FROM jobs WHERE namespace=? AND principal_id=? ORDER BY sequence,job_id LIMIT ? OFFSET ?", (self.namespace, context.principal_id, limit, offset)).fetchall()
        return tuple(self._record(row) for row in rows)

    def _record(self, row: sqlite3.Row) -> TrainingJobRecord:
        return TrainingJobRecord(row["job_id"], row["namespace"], row["principal_id"], row["state"],
                                 row["idempotency_key"], row["request_fingerprint"], _json_object(row["request_json"]),
                                 row["submitted_at_utc"], row["updated_at_utc"],
                                 None if row["error_json"] is None else _json_object(row["error_json"]),
                                 self.repository.attempts_for(row["job_id"]))

    @_writer_coordinated
    def dispatch_next(self, context: AuthorizationContext) -> TrainingJobRecord | None:
        self._authorize(context, "dispatch")
        now, worker_id, attempt_id = _utc(), uuid.uuid4().hex, uuid.uuid4().hex
        owner = _current_process_identity()
        with self.repository.transaction_scope() as db:
            active = db.execute("SELECT COUNT(*) FROM jobs WHERE namespace=? AND state IN (?,?,?,?)",
                                (self.namespace, JobState.STARTING.value, JobState.RUNNING.value,
                                 JobState.CANCEL_REQUESTED.value, JobState.UNRESOLVED.value)).fetchone()[0]
            if active >= self.policy.maximum_active_workers:
                raise JobError("ACTIVE_WORKER_LIMIT", "A prior execution is active or unresolved in this namespace.")
            row = db.execute("SELECT * FROM jobs WHERE namespace=? AND state=? ORDER BY sequence,job_id LIMIT 1",
                             (self.namespace, JobState.QUEUED.value)).fetchone()
            if row is None:
                return None
            request_body = _json_object(row["request_json"])
            attempt_ordinal = db.execute("SELECT COALESCE(MAX(ordinal),0)+1 FROM attempts WHERE job_id=?", (row["job_id"],)).fetchone()[0]
            if attempt_ordinal > self.policy.maximum_attempts:
                raise JobError("ATTEMPT_LIMIT", "The job has reached its configured attempt limit.")
            db.execute("UPDATE jobs SET state=?,updated_at_utc=? WHERE job_id=? AND state=?",
                       (JobState.STARTING.value, now, row["job_id"], JobState.QUEUED.value))
            db.execute("INSERT INTO attempts(attempt_id,job_id,ordinal,state,worker_execution_id,request_fingerprint,launch_owner_json,created_at_utc,updated_at_utc) VALUES(?,?,?,?,?,?,?,?,?)",
                       (attempt_id, row["job_id"], attempt_ordinal, AttemptState.LAUNCHING.value, worker_id,
                        row["request_fingerprint"], _canonical(owner), now, now))
            claimed = dict(row)
            claimed["state"] = JobState.STARTING.value
        # Re-run the same currentness gate at dispatch. The worker repeats it
        # immediately before execution; stale inputs never get substituted.
        try:
            training = _training_config_from_request(request_body["training_config"])
            _dispatch_body, dispatch_fingerprint = self._validate_request(
                TrainingJobRequest(request_body["import_id"], request_body["validation_id"], "dispatch-validation", training)
            )
            if dispatch_fingerprint != row["request_fingerprint"]:
                raise JobError("STALE_JOB_INPUT", "Managed dataset or validation identity changed while the job was queued.")
        except JobError as exc:
            self._mark_terminal_without_worker(row["job_id"], attempt_id, JobState.FAILED.value,
                                               exc.code, "Queued job failed its currentness or eligibility check before worker launch.")
            return self.get(context, row["job_id"])
        try:
            handle = self.supervisor.launch(request_body["import_id"], request_body["validation_id"], training,
                                            worker_execution_id=worker_id,
                                            job_request_fingerprint=row["request_fingerprint"])
            with self._lock:
                self._handles[worker_id] = handle
            current = self.repository.get_job_row(row["job_id"])
            if current is not None and current["state"] == JobState.CANCEL_REQUESTED.value:
                handle.request_stop()
            self._finish_attempt_binding(attempt_id, row["job_id"], handle.poll())
        except Exception as exc:
            self._record_launch_outcome(attempt_id, row["job_id"], worker_id, exc)
        return self.get(context, row["job_id"])

    def _finish_attempt_binding(self, attempt_id: str, job_id: str, receipt: WorkerExecutionReceipt) -> None:
        state = _WORKER_TO_JOB.get(receipt.state, JobState.UNRESOLVED.value)
        self._persist_receipt(job_id, attempt_id, state, receipt)

    def _record_launch_outcome(self, attempt_id: str, job_id: str, worker_id: str, exc: Exception) -> None:
        receipt: WorkerExecutionReceipt | None = None
        try:
            receipt = self.supervisor.inspect(worker_id)
        except Exception:
            pass
        if receipt is not None:
            self._finish_attempt_binding(attempt_id, job_id, receipt)
            return
        code = getattr(exc, "code", "LAUNCH_OUTCOME_UNRESOLVED")
        if code == "UNRESOLVED_PREVIOUS_EXECUTION":
            with self.repository.transaction_scope() as db:
                attempt = db.execute("SELECT request_fingerprint FROM attempts WHERE attempt_id=? AND job_id=?",
                                     (attempt_id, job_id)).fetchone()
            if attempt is not None:
                try:
                    rejection = self.supervisor.verified_prelaunch_rejection(worker_id, attempt["request_fingerprint"])
                except WorkerError:
                    rejection = None
                if rejection == code:
                    self._mark_terminal_without_worker(job_id, attempt_id, JobState.FAILED.value,
                                                       rejection, "Namespace reconciliation rejected launch before subprocess creation.")
                    return
        # A durable launch intent without a verifiable worker record is not
        # retried automatically; it blocks namespace reuse until reconciliation.
        now = _utc()
        with self.repository.transaction_scope() as db:
            db.execute("UPDATE attempts SET state=?,updated_at_utc=?,error_json=? WHERE attempt_id=?",
                       (JobState.UNRESOLVED.value, now, _canonical({"code": code, "message": "Worker launch outcome is ambiguous; explicit reconciliation is required."}), attempt_id))
            db.execute("UPDATE jobs SET state=?,updated_at_utc=?,error_json=? WHERE job_id=?",
                       (JobState.UNRESOLVED.value, now, _canonical({"code": code, "message": "Worker launch outcome is ambiguous; no duplicate launch was attempted."}), job_id))

    @_writer_coordinated
    def refresh(self, context: AuthorizationContext, job_id: str) -> TrainingJobRecord:
        record = self.get(context, job_id)
        if not record.attempts:
            return record
        attempt = record.attempts[-1]
        worker_id = attempt["worker_execution_id"]
        try:
            with self._lock:
                handle = self._handles.get(worker_id)
            if record.state in _TERMINAL or record.state == JobState.UNRESOLVED.value:
                receipt = self.supervisor.reconcile(worker_id)
            elif handle is not None:
                receipt = handle.poll()
            else:
                receipt = self.supervisor.inspect(worker_id)
                if receipt.state in _TERMINAL or receipt.state == "SUCCEEDED":
                    # WorkerSupervisor.inspect is a snapshot. Terminal claims
                    # require locked reconciliation and fresh artifact checks.
                    receipt = self.supervisor.reconcile(worker_id)
        except WorkerError as exc:
            if record.state == JobState.SUCCEEDED.value:
                self._set_candidate_integrity(job_id, attempt["attempt_id"], "invalid_or_unavailable")
                return self.get(context, job_id)
            if exc.code in {"EXECUTION_RECORD_MISSING", "UNSAFE_WORKER_STORAGE"}:
                safe_worker_id = worker_id if _valid_id(worker_id) else "invalid"
                raise JobError("WORKER_EVIDENCE_UNAVAILABLE",
                               f"Worker evidence unavailable for execution {safe_worker_id} ({exc.code}); job remains unchanged.") from exc
            raise JobError(exc.code, exc.message) from exc
        if record.state == JobState.SUCCEEDED.value and receipt.state != "SUCCEEDED":
            self._set_candidate_integrity(job_id, attempt["attempt_id"], "invalid_or_unavailable")
            return self.get(context, job_id)
        if receipt.state in {"STARTING", "RUNNING", "STOPPING"}:
            state = JobState.CANCEL_REQUESTED.value if record.state == JobState.CANCEL_REQUESTED.value else _WORKER_TO_JOB[receipt.state]
            self._persist_receipt(job_id, attempt["attempt_id"], state, receipt)
            return self.get(context, job_id)
        self._persist_receipt(job_id, attempt["attempt_id"], _WORKER_TO_JOB.get(receipt.state, JobState.UNRESOLVED.value), receipt)
        return self.get(context, job_id)

    def _persist_receipt(self, job_id: str, attempt_id: str, state: str, receipt: WorkerExecutionReceipt) -> None:
        # Success is accepted only from supervisor.inspect, which verifies the
        # request-bound candidate, bundle manifests and pair compatibility.
        with self.repository.transaction_scope() as db:
            association = db.execute("SELECT a.worker_execution_id,a.request_fingerprint,j.request_json,j.state AS job_state FROM attempts a JOIN jobs j ON j.job_id=a.job_id WHERE a.attempt_id=? AND a.job_id=?",
                                     (attempt_id, job_id)).fetchone()
        if association is None or association["worker_execution_id"] != receipt.worker_execution_id:
            state = JobState.UNRESOLVED.value
        else:
            request = _json_object(association["request_json"])
            result = receipt.result or {}
            if result and (result.get("worker_execution_id") != receipt.worker_execution_id
                           or result.get("import_id") != request["import_id"]
                           or result.get("validation_id") != request["validation_id"]
                           or result.get("expected_import_content_fingerprint") != request["import_content_fingerprint"]
                           or result.get("expected_dataset_spec_fingerprint") != request["dataset_spec_fingerprint"]
                           or result.get("request_fingerprint") != receipt.request_fingerprint):
                state = JobState.UNRESOLVED.value
            if association["job_state"] == JobState.CANCEL_REQUESTED.value and state in {JobState.STARTING.value, JobState.RUNNING.value}:
                state = JobState.CANCEL_REQUESTED.value
        candidate_integrity = "verified" if state == JobState.SUCCEEDED.value else None
        if state == JobState.SUCCEEDED.value:
            result = receipt.result or {}
            candidate = receipt.candidate or {}
            orchestration = result.get("orchestrator_result")
            verification = candidate.get("bundle_verification")
            pair_verification = verification.get("pair") if isinstance(verification, dict) else None
            if (candidate.get("deployment_authorized") is not False or not isinstance(verification, dict)
                    or not isinstance(pair_verification, dict) or pair_verification.get("status") != "passed"
                    or any(not isinstance(verification.get(name), dict) or verification[name].get("verification_status") != "passed"
                           for name in ("exact_knn", "raw_patchcore"))
                    or not isinstance(orchestration, dict) or orchestration.get("status") != "passed"
                    or orchestration.get("completion_state") != "complete"
                    or orchestration.get("deployment_authorized") is not False
                    or orchestration.get("execution_id") != candidate.get("candidate_execution_id")
                    or orchestration.get("import_id") != request.get("import_id")
                    or orchestration.get("validation_id") != request.get("validation_id")
                    or orchestration.get("dataset_spec_fingerprint") != request.get("dataset_spec_fingerprint")
                    or not isinstance(candidate.get("manifest_sha256"), dict)
                    or not candidate.get("candidate_relative_path")):
                state = JobState.UNRESOLVED.value
                candidate_integrity = "unresolved"
        now = _utc()
        event_sequence = 0
        with self._lock:
            handle = self._handles.get(receipt.worker_execution_id)
        if handle is not None:
            try:
                read_events = getattr(handle, "read_events", None)
                if callable(read_events):
                    read_events()
                    event_sequence = int(getattr(handle, "_last_sequence", 0))
            except (OSError, ValueError):
                event_sequence = 0
        with self.repository.transaction_scope() as db:
            current = db.execute("SELECT a.state AS attempt_state,j.state AS job_state FROM attempts a JOIN jobs j ON j.job_id=a.job_id WHERE a.attempt_id=? AND a.job_id=?",
                                 (attempt_id, job_id)).fetchone()
            if current is None:
                return
            # A delayed observer must not regress a terminal outcome. Recovery
            # may move UNRESOLVED only after the supervisor has reconciled it.
            if ((current["job_state"] in _TERMINAL and state != current["job_state"])
                    or (current["attempt_state"] in _TERMINAL and state != current["attempt_state"])):
                return
            if current["job_state"] == JobState.CANCEL_REQUESTED.value and state in {JobState.STARTING.value, JobState.RUNNING.value}:
                state = JobState.CANCEL_REQUESTED.value
            db.execute("UPDATE attempts SET state=?,updated_at_utc=?,completed_at_utc=?,result_json=?,error_json=?,candidate_integrity=?,event_sequence=MAX(event_sequence,?) WHERE attempt_id=?",
                       (state, now, now if state in _TERMINAL else None, _canonical(_receipt_public(receipt)),
                        None if receipt.error is None else _canonical(receipt.error), candidate_integrity, event_sequence, attempt_id))
            db.execute("UPDATE jobs SET state=?,updated_at_utc=?,error_json=? WHERE job_id=?",
                       (state, now, None if receipt.error is None else _canonical(receipt.error), job_id))

    def _set_candidate_integrity(self, job_id: str, attempt_id: str, integrity: str) -> None:
        with self.repository.transaction_scope() as db:
            db.execute("UPDATE attempts SET candidate_integrity=?,updated_at_utc=? WHERE attempt_id=? AND job_id=?",
                       (integrity, _utc(), attempt_id, job_id))

    @_writer_coordinated
    def cancel(self, context: AuthorizationContext, job_id: str) -> TrainingJobRecord:
        self._authorize(context, "cancel")
        row = self.repository.get_job_row(job_id)
        if row is None:
            raise JobError("JOB_NOT_FOUND", "Training job was not found.")
        self._authorize(context, "cancel", row=row)
        if row["state"] in _TERMINAL:
            return self._record(row)
        if row["state"] == JobState.QUEUED.value:
            now = _utc()
            retry_after_race = False
            with self.repository.transaction_scope() as db:
                changed = db.execute("UPDATE jobs SET state=?,updated_at_utc=? WHERE job_id=? AND state=?",
                                     (JobState.CANCELLED.value, now, job_id, JobState.QUEUED.value)).rowcount
                if changed == 0:
                    latest = db.execute("SELECT state FROM jobs WHERE job_id=?", (job_id,)).fetchone()
                    retry_after_race = latest is not None and latest["state"] != JobState.QUEUED.value
            if retry_after_race:
                return self.cancel(context, job_id)
            if changed == 0:
                raise JobError("CANCEL_DISPATCH_RACE", "Job changed during queued cancellation; inspect its current state.")
            return self.get(context, job_id)
        attempt = self._record(row).attempts[-1]
        now = _utc()
        with self.repository.transaction_scope() as db:
            db.execute("UPDATE jobs SET state=?,updated_at_utc=? WHERE job_id=? AND state IN (?,?,?)",
                       (JobState.CANCEL_REQUESTED.value, now, job_id, JobState.STARTING.value, JobState.RUNNING.value, JobState.UNRESOLVED.value))
            db.execute("UPDATE attempts SET state=?,updated_at_utc=? WHERE attempt_id=? AND state IN (?,?,?)",
                       (AttemptState.CANCEL_REQUESTED.value, now, attempt["attempt_id"], AttemptState.LAUNCHING.value, AttemptState.RUNNING.value, AttemptState.UNRESOLVED.value))
        with self._lock:
            handle = self._handles.get(attempt["worker_execution_id"])
        if handle is not None:
            try:
                handle.request_stop()
            except WorkerError as exc:
                self._mark_unresolved(job_id, attempt["attempt_id"], exc.code, "Cancellation ownership could not be confirmed; execution remains unresolved.")
        elif row["state"] != JobState.STARTING.value:
            try:
                request_worker_stop(Path(self.supervisor.config.worker_root), attempt["worker_execution_id"])
            except WorkerError as exc:
                self._mark_unresolved(job_id, attempt["attempt_id"], exc.code, "Cancellation ownership could not be confirmed; execution remains unresolved.")
        return self.get(context, job_id)

    @_writer_coordinated
    def retry(self, context: AuthorizationContext, job_id: str) -> TrainingJobRecord:
        self._authorize(context, "retry")
        row = self.repository.get_job_row(job_id)
        if row is None:
            raise JobError("JOB_NOT_FOUND", "Training job was not found.")
        self._authorize(context, "retry", row=row)
        if row["state"] not in {JobState.FAILED.value, JobState.TIMED_OUT.value, JobState.INTERRUPTED.value, JobState.CANCELLED.value}:
            raise JobError("JOB_NOT_RETRYABLE", "Only resolved unsuccessful terminal jobs may be retried explicitly.")
        error_payload = None if row["error_json"] is None else _json_object(row["error_json"])
        if row["state"] != JobState.CANCELLED.value and (not error_payload or error_payload.get("code") not in _RETRYABLE_CODES):
            raise JobError("JOB_FAILURE_NOT_RETRYABLE", "This failure category requires correction or operator review and is not eligible for retry.")
        attempts = self.repository.attempts_for(job_id)
        if len(attempts) >= self.policy.maximum_attempts:
            raise JobError("ATTEMPT_LIMIT", "Job has reached its configured attempt limit.")
        previous = attempts[-1] if attempts else None
        if previous is not None:
            with self._lock:
                handle = self._handles.get(previous["worker_execution_id"])
            try:
                worker = (self.supervisor.reconcile(previous["worker_execution_id"])
                          if row["state"] == JobState.INTERRUPTED.value or previous["state"] == AttemptState.INTERRUPTED.value
                          else handle.poll() if handle is not None
                          else self.supervisor.reconcile(previous["worker_execution_id"]))
            except WorkerError as exc:
                raise JobError("PREVIOUS_ATTEMPT_UNRESOLVED", "Previous worker must be safely reconciled before retry.") from exc
            if worker.state not in {"FAILED", "TIMED_OUT", "INTERRUPTED"}:
                raise JobError("PREVIOUS_ATTEMPT_UNRESOLVED", "Previous worker is not a resolved unsuccessful terminal execution.")
        request_body = _json_object(row["request_json"])
        training = _training_config_from_request(request_body["training_config"])
        _, current_fingerprint = self._validate_request(TrainingJobRequest(request_body["import_id"], request_body["validation_id"], "retry-validation", training))
        if current_fingerprint != row["request_fingerprint"]:
            raise JobError("STALE_JOB_INPUT", "Managed validation or normalized training request changed; submit a new job.")
        now = _utc()
        with self.repository.transaction_scope() as db:
            queued = db.execute("SELECT COUNT(*) FROM jobs WHERE namespace=? AND state=?", (self.namespace, JobState.QUEUED.value)).fetchone()[0]
            if queued >= self.policy.maximum_queued_jobs:
                raise JobError("QUEUE_FULL", "The persistent training queue is at capacity.")
            updated = db.execute("UPDATE jobs SET state=?,updated_at_utc=?,error_json=NULL WHERE job_id=? AND state=?",
                                 (JobState.QUEUED.value, now, job_id, row["state"])).rowcount
            if not updated:
                raise JobError("JOB_STATE_CONFLICT", "Job state changed during retry admission.")
        return self.get(context, job_id)

    @_writer_coordinated
    def recover(self, context: AuthorizationContext) -> tuple[TrainingJobRecord, ...]:
        self._authorize(context, "recover")
        with self.repository.transaction_scope() as db:
            if "admin" in context.operations:
                rows = db.execute("SELECT * FROM jobs WHERE namespace=? AND state IN (?,?,?,?) ORDER BY sequence,job_id",
                                  (self.namespace, JobState.STARTING.value, JobState.RUNNING.value,
                                   JobState.CANCEL_REQUESTED.value, JobState.UNRESOLVED.value)).fetchall()
            else:
                rows = db.execute("SELECT * FROM jobs WHERE namespace=? AND principal_id=? AND state IN (?,?,?,?) ORDER BY sequence,job_id",
                                  (self.namespace, context.principal_id, JobState.STARTING.value, JobState.RUNNING.value,
                                   JobState.CANCEL_REQUESTED.value, JobState.UNRESOLVED.value)).fetchall()
        records = tuple(self._record(row) for row in rows)
        for record in records:
            if record.state not in {JobState.STARTING.value, JobState.RUNNING.value, JobState.CANCEL_REQUESTED.value, JobState.UNRESOLVED.value} or not record.attempts:
                continue
            attempt = record.attempts[-1]
            wid = attempt["worker_execution_id"]
            try:
                receipt = self.supervisor.reconcile(wid)
            except (WorkerError, OSError) as exc:
                code = getattr(exc, "code", None)
                if isinstance(exc, OSError) or code in {"EXECUTION_RECORD_MISSING", "UNSAFE_WORKER_STORAGE"}:
                    # A missing execution directory is not launch evidence. Only
                    # the worker's locked, request-bound namespace-rejection
                    # intent can establish that subprocess creation was refused.
                    rejection = None
                    if (code == "EXECUTION_RECORD_MISSING"
                            and self._execution_directory_confirmed_absent(wid)):
                        try:
                            rejection = self.supervisor.verified_prelaunch_rejection(
                                wid, attempt["request_fingerprint"])
                        except (AttributeError, WorkerError, OSError, ValueError, TypeError):
                            rejection = None
                    attempt_error = attempt.get("error")
                    job_error = record.error
                    prior_codes = {
                        value.get("code") for value in (attempt_error, job_error)
                        if isinstance(value, dict) and value.get("code") is not None
                    }
                    if (rejection == "UNRESOLVED_PREVIOUS_EXECUTION"
                            and prior_codes.issubset({rejection})
                            and self._mark_verified_prelaunch_rejection(
                                record.job_id, attempt["attempt_id"], wid,
                                attempt["request_fingerprint"], rejection)):
                        continue
                    self._retain_missing_execution_unresolved(record.job_id, attempt["attempt_id"])
                continue
            self._persist_receipt(record.job_id, attempt["attempt_id"], _WORKER_TO_JOB.get(receipt.state, JobState.UNRESOLVED.value), receipt)
        return self.list(context, limit=100, offset=0)

    def _execution_directory_confirmed_absent(self, worker_execution_id: str) -> bool:
        """Return true only when the validated execution parent is accessible
        and lstat confirms that this exact execution directory is absent.

        Any missing parent, redirection, permission error, or other I/O failure
        is ambiguous and therefore cannot support pre-launch terminalization.
        """
        try:
            configured_root = Path(self.supervisor.config.worker_root).expanduser()
            root_metadata = configured_root.lstat()
            if (not stat.S_ISDIR(root_metadata.st_mode)
                    or stat.S_ISLNK(root_metadata.st_mode)
                    or (hasattr(os.path, "isjunction") and os.path.isjunction(configured_root))):
                return False
            root = configured_root.resolve(strict=True)
            executions = root / "executions"
            executions_metadata = executions.lstat()
            if (not stat.S_ISDIR(executions_metadata.st_mode)
                    or stat.S_ISLNK(executions_metadata.st_mode)
                    or (hasattr(os.path, "isjunction") and os.path.isjunction(executions))
                    or not executions.resolve(strict=True).is_relative_to(root)):
                return False
            execution = executions / worker_execution_id
            try:
                execution.lstat()
            except FileNotFoundError:
                return True
            except OSError:
                return False
            return False
        except OSError:
            return False

    def _retain_missing_execution_unresolved(self, job_id: str, attempt_id: str) -> None:
        """Keep ambiguous launch history unresolved without replacing errors."""
        now = _utc()
        fallback = _canonical({
            "code": "WORKER_EVIDENCE_UNAVAILABLE",
            "message": "Worker launch evidence is missing or ambiguous; the attempt remains unresolved.",
        })
        with self.repository.transaction_scope() as db:
            row = db.execute(
                "SELECT a.state AS attempt_state,a.error_json AS attempt_error,"
                "j.state AS job_state,j.error_json AS job_error "
                "FROM attempts a JOIN jobs j ON j.job_id=a.job_id "
                "WHERE a.attempt_id=? AND a.job_id=?", (attempt_id, job_id)).fetchone()
            if (row is None or row["job_state"] in _TERMINAL or row["attempt_state"] in _TERMINAL
                    or (row["job_state"] == JobState.UNRESOLVED.value
                        and row["attempt_state"] == AttemptState.UNRESOLVED.value)):
                return
            db.execute(
                "UPDATE attempts SET state=?,updated_at_utc=?,"
                "error_json=COALESCE(error_json,?) WHERE attempt_id=? AND job_id=?",
                (AttemptState.UNRESOLVED.value, now, fallback, attempt_id, job_id))
            db.execute(
                "UPDATE jobs SET state=?,updated_at_utc=?,error_json=COALESCE(error_json,?) "
                "WHERE job_id=?", (JobState.UNRESOLVED.value, now, fallback, job_id))

    def _mark_verified_prelaunch_rejection(
        self, job_id: str, attempt_id: str, worker_execution_id: str,
        request_fingerprint: str, rejection_code: str,
    ) -> bool:
        """Atomically record only an identity-matched, verified pre-launch refusal."""
        now = _utc()
        fallback = _canonical({
            "code": rejection_code,
            "message": "Namespace reconciliation rejected launch before subprocess creation.",
        })
        with self.repository.transaction_scope() as db:
            row = db.execute(
                "SELECT a.state AS attempt_state,a.worker_execution_id,a.request_fingerprint,"
                "a.error_json AS attempt_error,j.state AS job_state,j.error_json AS job_error "
                "FROM attempts a JOIN jobs j ON j.job_id=a.job_id "
                "WHERE a.attempt_id=? AND a.job_id=?", (attempt_id, job_id)).fetchone()
            if (row is None or row["worker_execution_id"] != worker_execution_id
                    or row["request_fingerprint"] != request_fingerprint):
                return False
            if row["attempt_state"] in _TERMINAL or row["job_state"] in _TERMINAL:
                attempt_code = (_json_object(row["attempt_error"]).get("code")
                                if row["attempt_error"] else None)
                job_code = (_json_object(row["job_error"]).get("code")
                            if row["job_error"] else None)
                return (row["attempt_state"] == AttemptState.FAILED.value
                        and row["job_state"] == JobState.FAILED.value
                        and attempt_code == rejection_code and job_code == rejection_code)
            allowed_job_states = {JobState.STARTING.value, JobState.UNRESOLVED.value}
            allowed_attempt_states = {AttemptState.LAUNCHING.value, AttemptState.UNRESOLVED.value}
            if row["job_state"] not in allowed_job_states or row["attempt_state"] not in allowed_attempt_states:
                return False
            for stored in (row["attempt_error"], row["job_error"]):
                if stored is not None and _json_object(stored).get("code") != rejection_code:
                    return False
            db.execute(
                "UPDATE attempts SET state=?,updated_at_utc=?,completed_at_utc=COALESCE(completed_at_utc,?),"
                "error_json=COALESCE(error_json,?) WHERE attempt_id=? AND job_id=?",
                (AttemptState.FAILED.value, now, now, fallback, attempt_id, job_id))
            db.execute(
                "UPDATE jobs SET state=?,updated_at_utc=?,error_json=COALESCE(error_json,?) WHERE job_id=?",
                (JobState.FAILED.value, now, fallback, job_id))
            return True

    @_writer_coordinated
    def reconcile_job(self, context: AuthorizationContext, job_id: str) -> TrainingJobRecord:
        """Explicitly reconcile one durable attempt; never auto-retry it."""
        self._authorize(context, "recover")
        record = self.get(context, job_id)
        if not record.attempts:
            return record
        attempt = record.attempts[-1]
        try:
            receipt = self.supervisor.reconcile(attempt["worker_execution_id"])
            if (receipt.state == "UNRESOLVED" and receipt.error
                    and receipt.error.get("code") == "CANDIDATE_OR_RESULT_UNRESOLVED"):
                receipt = self.supervisor.resolve_interrupted(attempt["worker_execution_id"])
        except WorkerError as exc:
            if exc.code in {"WORKER_BUSY", "PROCESS_OWNERSHIP_UNRESOLVED", "CANDIDATE_RECEIPT_PRESENT",
                            "RESULT_PRESENT", "UNSAFE_CANDIDATE_REFERENCE", "REQUEST_STATE_MISMATCH"}:
                return self.get(context, job_id)
            raise JobError(exc.code, exc.message) from exc
        self._persist_receipt(job_id, attempt["attempt_id"], _WORKER_TO_JOB.get(receipt.state, JobState.UNRESOLVED.value), receipt)
        return self.get(context, job_id)

    @_writer_coordinated
    def reconcile_all(self, context: AuthorizationContext) -> tuple[TrainingJobRecord, ...]:
        """Explicit CLI/operator reconciliation of active and unresolved jobs."""
        records = self.recover(context)
        for record in records:
            if record.state == JobState.UNRESOLVED.value:
                try:
                    self.reconcile_job(context, record.job_id)
                except JobError:
                    # Unresolved/ambiguous evidence remains available for
                    # diagnosis; this command never retries or deletes it.
                    continue
        return self.list(context, limit=100, offset=0)

    def _attempt_owner(self, attempt_id: str) -> str:
        with self.repository.transaction_scope() as db:
            row = db.execute("SELECT launch_owner_json FROM attempts WHERE attempt_id=?", (attempt_id,)).fetchone()
        if row is None:
            raise JobError("ATTEMPT_NOT_FOUND", "Attempt was not found.")
        return row[0]

    def _mark_unresolved(self, job_id: str, attempt_id: str, code: str, message: str) -> None:
        now, error = _utc(), _canonical({"code": code, "message": message})
        with self.repository.transaction_scope() as db:
            db.execute("UPDATE attempts SET state=?,updated_at_utc=?,error_json=? WHERE attempt_id=?", (JobState.UNRESOLVED.value, now, error, attempt_id))
            db.execute("UPDATE jobs SET state=?,updated_at_utc=?,error_json=? WHERE job_id=?", (JobState.UNRESOLVED.value, now, error, job_id))

    def _mark_terminal_without_worker(self, job_id: str, attempt_id: str, state: str, code: str, message: str) -> None:
        now, error = _utc(), _canonical({"code": code, "message": message})
        with self.repository.transaction_scope() as db:
            db.execute("UPDATE attempts SET state=?,updated_at_utc=?,completed_at_utc=?,error_json=? WHERE attempt_id=?",
                       (state, now, now, error, attempt_id))
            db.execute("UPDATE jobs SET state=?,updated_at_utc=?,error_json=? WHERE job_id=?",
                       (state, now, error, job_id))


def _valid_id(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 32 and all(c in "0123456789abcdef" for c in value)


def _training_config_from_request(value: dict[str, Any]) -> TrainingConfig:
    from .classification.classifier import LinearClassifierConfig
    from .core.dinov2 import DINOv2Config
    if not isinstance(value, dict):
        raise JobError("INVALID_REQUEST", "Persisted training configuration is invalid.")
    classifier = value["classifier_config"]
    encoder = value["encoder_config"]
    return TrainingConfig(validation_fraction=value["validation_fraction"], seed=value["seed"],
                         classifier_config=LinearClassifierConfig(**classifier),
                         encoder_config=DINOv2Config(**(encoder | {"image_size": tuple(encoder["image_size"]), "mean": tuple(encoder["mean"]), "std": tuple(encoder["std"]), "feature_layers": tuple(encoder["feature_layers"])})),
                         batch_size=value["batch_size"], target_acceptance_rate=value["target_acceptance_rate"],
                         max_bank_gib=value["max_bank_gib"], output_dir=None,
                         classifier_mode=value.get("classifier_mode"), prepare_exact_knn=value["prepare_exact_knn"])


def _receipt_public(receipt: WorkerExecutionReceipt) -> dict[str, Any]:
    result = receipt.result or {}
    return {"worker_execution_id": receipt.worker_execution_id, "state": receipt.state,
            "request_fingerprint": receipt.request_fingerprint, "latest_stage": receipt.latest_stage,
            "started_at_utc": receipt.started_at_utc, "updated_at_utc": receipt.updated_at_utc,
            "child_exit_code": receipt.child_exit_code, "candidate": receipt.candidate,
            "error": receipt.error, "result_schema": result.get("schema_version"),
            "event_sequence": None}
