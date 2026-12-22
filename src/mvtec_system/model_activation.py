"""Policy-bound, local model selection for isolated Upgrade 3 runtimes.

This service is not connected to the regular Inspectra production dependency
graph. A trusted host supplies the authorization callback and runtime factory.
Artifact manifests remain deployment-ineligible; the service's separate,
exact-version policy is the only source of activation permission.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Callable, Iterator

from .model_registry import ModelRegistry, ModelRegistryError
from .namespace_handoff import legacy_mutation


class ModelActivationError(ValueError):
    """Activation was denied or candidate preparation failed."""


@dataclass(frozen=True)
class ActivationGrant:
    principal_id: str
    operation: str
    model_id: str
    version_id: str


@dataclass(frozen=True)
class ActivationPolicy:
    """Trusted configuration binding exact registered versions to artifact hashes."""

    authorized_versions: dict[tuple[str, str], tuple[str, str]]
    administrator_principals: frozenset[str]
    require_evaluation: bool = True


class ModelActivationService:
    """Prepare-before-switch runtime selector with durable activation history."""

    def __init__(self, database: str | Path, registry: ModelRegistry, policy: ActivationPolicy,
                 runtime_factory: Callable[[Path, dict[str, Any]], Any],
                 *, baseline_factory: Callable[[], Any] | None = None) -> None:
        self.database = Path(database).expanduser().absolute().resolve(strict=False)
        self.registry = registry
        self.policy = policy
        self.runtime_factory = runtime_factory
        self.baseline_factory = baseline_factory
        if self.database == registry.database or self.database.is_relative_to(registry.candidate_root):
            raise ModelActivationError("activation database must be separate from candidate storage and registry database")
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._leases: dict[int, int] = {}
        self._retired: dict[int, Any] = {}
        self._runtime: Any | None = None
        self._active: dict[str, Any] | None = None
        self._initialize()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.database, timeout=5.0, isolation_level=None)
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA busy_timeout=5000")
            db.execute("PRAGMA foreign_keys=ON")
            yield db
        finally:
            db.close()
        return db

    def _initialize(self) -> None:
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=FULL")
            db.execute("CREATE TABLE IF NOT EXISTS activation_meta (singleton INTEGER PRIMARY KEY CHECK(singleton=1), schema_version INTEGER NOT NULL)")
            row = db.execute("SELECT schema_version FROM activation_meta WHERE singleton=1").fetchone()
            if row is None:
                db.execute("INSERT INTO activation_meta VALUES(1,1)")
            elif row[0] != 1:
                raise ModelActivationError("unsupported activation database schema")
            db.execute("""CREATE TABLE IF NOT EXISTS active_slot (
                singleton INTEGER PRIMARY KEY CHECK(singleton=1), model_id TEXT, version_id TEXT,
                exact_sha256 TEXT, patch_sha256 TEXT, changed_at_utc TEXT NOT NULL,
                CHECK((model_id IS NULL AND version_id IS NULL) OR (model_id IS NOT NULL AND version_id IS NOT NULL)))""")
            db.execute("""CREATE TABLE IF NOT EXISTS activation_history (
                sequence INTEGER PRIMARY KEY AUTOINCREMENT, operation TEXT NOT NULL,
                previous_model_id TEXT, previous_version_id TEXT, model_id TEXT,
                version_id TEXT, exact_sha256 TEXT, patch_sha256 TEXT,
                principal_id TEXT NOT NULL, created_at_utc TEXT NOT NULL)""")

    def _authorized(self, grant: ActivationGrant, operation: str, model_id: str | None = None,
                    version_id: str | None = None) -> None:
        if (not isinstance(grant, ActivationGrant) or grant.operation != operation
                or grant.principal_id not in self.policy.administrator_principals
                or (model_id is not None and grant.model_id != model_id)
                or (version_id is not None and grant.version_id != version_id)):
            raise ModelActivationError("trusted activation authorization is required")

    def _prepare(self, model_id: str, version_id: str) -> tuple[dict[str, Any], Any]:
        try:
            record = self.registry.get(model_id, version_id)
            integrity = self.registry.verify_current(model_id, version_id)
        except ModelRegistryError as exc:
            raise ModelActivationError("registered model version is unavailable") from exc
        binding = self.policy.authorized_versions.get((model_id, version_id))
        actual = (record["exact_knn_manifest_sha256"], record["raw_patchcore_manifest_sha256"])
        if binding is None or tuple(binding) != actual:
            raise ModelActivationError("registered version is not authorized by the exact-version activation policy")
        if integrity.get("integrity_state") != "verified" or record.get("deployment_authorized") is not False:
            raise ModelActivationError("registered candidate integrity is invalid or changed")
        if self.policy.require_evaluation and not self.registry.evaluations(model_id, version_id):
            raise ModelActivationError("required evaluation receipt is not associated with this version")
        root, relative = self.registry._resolve_candidate(record["candidate_reference"])
        if relative != record["candidate_reference"]:
            raise ModelActivationError("registered candidate reference is inconsistent")
        runtime = self.runtime_factory(root, record)
        status = runtime.status() if callable(getattr(runtime, "status", None)) else {}
        if status.get("ready") is not True:
            self._close(runtime)
            raise ModelActivationError("candidate runtime did not become ready")
        categories = set(getattr(runtime, "categories", ()))
        expected = set(record.get("metadata", {}).get("category_to_index", {}))
        if categories != expected:
            self._close(runtime)
            raise ModelActivationError("candidate runtime category inventory conflicts with registry metadata")
        return record, runtime

    @staticmethod
    def _close(runtime: Any) -> None:
        close = getattr(runtime, "close", None)
        if callable(close):
            close()

    @legacy_mutation(lambda self, *args, **kwargs: self.registry.database.parent / "jobs.sqlite")
    def activate(self, model_id: str, version_id: str, grant: ActivationGrant,
                 *, expected_active: tuple[str | None, str | None] | None) -> dict[str, Any]:
        self._authorized(grant, "activate", model_id, version_id)
        record, prepared = self._prepare(model_id, version_id)
        now = datetime.now(timezone.utc).isoformat()
        try:
            with self._lock, self._connect() as db:
                db.execute("BEGIN IMMEDIATE")
                prior = db.execute("SELECT model_id,version_id FROM active_slot WHERE singleton=1").fetchone()
                previous = (prior[0], prior[1]) if prior else (None, None)
                if tuple(expected_active) != previous:
                    raise ModelActivationError("active model changed during candidate preparation")
                if previous == (model_id, version_id):
                    db.execute("COMMIT")
                    self._close(prepared)
                    return {"status": "already_active", "model_id": model_id, "version_id": version_id}
                db.execute("INSERT OR REPLACE INTO active_slot VALUES(1,?,?,?,?,?)",
                           (model_id, version_id, record["exact_knn_manifest_sha256"],
                            record["raw_patchcore_manifest_sha256"], now))
                db.execute("INSERT INTO activation_history(operation,previous_model_id,previous_version_id,model_id,version_id,exact_sha256,patch_sha256,principal_id,created_at_utc) VALUES(?,?,?,?,?,?,?,?,?)",
                           ("activate", previous[0], previous[1], model_id, version_id,
                            record["exact_knn_manifest_sha256"], record["raw_patchcore_manifest_sha256"],
                            grant.principal_id, now))
                db.execute("COMMIT")
                old = self._runtime
                self._runtime = prepared
                self._active = {"model_id": model_id, "version_id": version_id,
                                "exact_knn_manifest_sha256": record["exact_knn_manifest_sha256"],
                                "raw_patchcore_manifest_sha256": record["raw_patchcore_manifest_sha256"]}
                self._retire(old)
        except Exception:
            if prepared is not self._runtime:
                self._close(prepared)
            raise
        return {"status": "activated", **self._active, "deployment_authorized": False,
                "activation_policy_authorized": True, "created_at_utc": now}

    def restore(self) -> dict[str, Any]:
        """Rehydrate the persisted selection only after rechecking policy and integrity."""
        with self._connect() as db:
            row = db.execute("SELECT model_id,version_id,exact_sha256,patch_sha256 FROM active_slot WHERE singleton=1").fetchone()
        if row is None or row[0] is None:
            return {"status": "baseline_or_unselected"}
        record, runtime = self._prepare(row[0], row[1])
        if (record["exact_knn_manifest_sha256"], record["raw_patchcore_manifest_sha256"]) != (row[2], row[3]):
            self._close(runtime)
            raise ModelActivationError("persisted activation identity changed")
        with self._lock:
            old, self._runtime = self._runtime, runtime
            self._active = {"model_id": row[0], "version_id": row[1], "exact_knn_manifest_sha256": row[2], "raw_patchcore_manifest_sha256": row[3]}
            self._retire(old)
        return {"status": "restored", **self._active}

    @legacy_mutation(lambda self, *args, **kwargs: self.registry.database.parent / "jobs.sqlite")
    def rollback(self, grant: ActivationGrant, *, expected_active: tuple[str | None, str | None] | None) -> dict[str, Any]:
        self._authorized(grant, "rollback")
        with self._connect() as db:
            row = db.execute("SELECT previous_model_id,previous_version_id FROM activation_history ORDER BY sequence DESC LIMIT 1").fetchone()
        if row is None:
            if self.baseline_factory is None:
                raise ModelActivationError("no verified rollback target exists")
            prepared = self.baseline_factory()
            status = prepared.status() if callable(getattr(prepared, "status", None)) else {}
            if status.get("ready") is not True:
                self._close(prepared)
                raise ModelActivationError("frozen baseline runtime did not become ready")
            model_id = version_id = None
            exact_sha = patch_sha = None
            record = None
        else:
            model_id, version_id = row[0], row[1]
            if model_id is None:
                if self.baseline_factory is None:
                    raise ModelActivationError("previous selection was baseline but no baseline runtime is configured")
                prepared = self.baseline_factory()
                model_id = version_id = None
                exact_sha = patch_sha = None
                record = None
            else:
                self._authorized(grant, "rollback", model_id, version_id)
                record, prepared = self._prepare(model_id, version_id)
                exact_sha, patch_sha = record["exact_knn_manifest_sha256"], record["raw_patchcore_manifest_sha256"]
        now = datetime.now(timezone.utc).isoformat()
        try:
            with self._lock, self._connect() as db:
                db.execute("BEGIN IMMEDIATE")
                current = db.execute("SELECT model_id,version_id FROM active_slot WHERE singleton=1").fetchone()
                current_key = (current[0], current[1]) if current else (None, None)
                if tuple(expected_active) != current_key:
                    raise ModelActivationError("active model changed during rollback preparation")
                db.execute("INSERT OR REPLACE INTO active_slot VALUES(1,?,?,?,?,?)",
                           (model_id, version_id, exact_sha, patch_sha, now))
                db.execute("INSERT INTO activation_history(operation,previous_model_id,previous_version_id,model_id,version_id,exact_sha256,patch_sha256,principal_id,created_at_utc) VALUES(?,?,?,?,?,?,?,?,?)",
                           ("rollback", current_key[0], current_key[1], model_id, version_id, exact_sha, patch_sha, grant.principal_id, now))
                db.execute("COMMIT")
                old, self._runtime = self._runtime, prepared
                self._active = None if model_id is None else {"model_id": model_id, "version_id": version_id,
                    "exact_knn_manifest_sha256": exact_sha, "raw_patchcore_manifest_sha256": patch_sha}
                self._retire(old)
        except Exception:
            if prepared is not self._runtime:
                self._close(prepared)
            raise
        return {"status": "rolled_back", "model_id": model_id, "version_id": version_id,
                "deployment_authorized": False, "created_at_utc": now}

    def _retire(self, runtime: Any | None) -> None:
        if runtime is None:
            return
        key = id(runtime)
        if self._leases.get(key, 0):
            self._retired[key] = runtime
        else:
            self._close(runtime)

    @contextmanager
    def runtime_lease(self) -> Iterator[tuple[Any | None, dict[str, Any] | None]]:
        with self._lock:
            runtime = self._runtime
            active = None if self._active is None else dict(self._active)
            key = id(runtime) if runtime is not None else 0
            if runtime is not None:
                self._leases[key] = self._leases.get(key, 0) + 1
        try:
            yield runtime, active
        finally:
            with self._lock:
                if runtime is not None:
                    self._leases[key] -= 1
                    if self._leases[key] == 0:
                        del self._leases[key]
                        retired = self._retired.pop(key, None)
                        if retired is not None:
                            self._close(retired)

    def status(self) -> dict[str, Any]:
        with self._connect() as db:
            row = db.execute("SELECT model_id,version_id,exact_sha256,patch_sha256 FROM active_slot WHERE singleton=1").fetchone()
        return {"ready": self._runtime is not None, "active": None if row is None or row[0] is None else {
            "model_id": row[0], "version_id": row[1], "exact_knn_manifest_sha256": row[2], "raw_patchcore_manifest_sha256": row[3]},
            "runtime_profile": "isolated_explicit_activation", "regular_application_modified": False}

    def close(self) -> None:
        with self._lock:
            runtime, self._runtime = self._runtime, None
            self._active = None
            self._retire(runtime)
