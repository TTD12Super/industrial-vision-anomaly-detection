"""Local immutable registry for independently verified training candidates.

Registration records are service metadata only. They never authorize activation.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Iterator

from .artifact_bundles import verify_bundle_pair, verify_generic_bundle
from .namespace_handoff import legacy_mutation


_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_CANDIDATE_SCHEMA = "inspectra-training-candidate-v1"


class ModelRegistryError(ValueError):
    """A candidate or registry operation failed closed."""


class ModelRegistry:
    """SQLite registry whose artifact references remain within a configured root."""

    def __init__(self, database: str | Path, candidate_root: str | Path, *, busy_timeout_ms: int = 5000) -> None:
        self.database = Path(database).expanduser().absolute().resolve(strict=False)
        self.candidate_root = Path(candidate_root).expanduser().resolve(strict=False)
        if type(busy_timeout_ms) is not int or not 1 <= busy_timeout_ms <= 30000:
            raise ValueError("busy_timeout_ms must be from 1 to 30000")
        if self.database == self.candidate_root or self.database.is_relative_to(self.candidate_root):
            raise ModelRegistryError("registry database must be outside candidate storage")
        if self.database.exists() and (self.database.is_symlink() or not self.database.is_file()):
            raise ModelRegistryError("registry database must be a regular file")
        self.busy_timeout_ms = busy_timeout_ms
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self.candidate_root.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database, timeout=self.busy_timeout_ms / 1000, isolation_level=None)
        try:
            connection.execute(f"PRAGMA busy_timeout={self.busy_timeout_ms}")
            connection.execute("PRAGMA foreign_keys=ON")
            connection.row_factory = sqlite3.Row
            yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=FULL")
            db.execute("""CREATE TABLE IF NOT EXISTS registry_meta(
                singleton INTEGER PRIMARY KEY CHECK(singleton=1), schema_version INTEGER NOT NULL)""")
            row = db.execute("SELECT schema_version FROM registry_meta WHERE singleton=1").fetchone()
            if row is None:
                db.execute("INSERT INTO registry_meta(singleton,schema_version) VALUES(1,1)")
            elif row[0] != 1:
                raise ModelRegistryError("unsupported model registry schema")
            db.execute("""CREATE TABLE IF NOT EXISTS model_versions(
                model_id TEXT NOT NULL, version_id TEXT NOT NULL, candidate_relative_path TEXT NOT NULL,
                candidate_execution_id TEXT NOT NULL, job_id TEXT, attempt_id TEXT, dataset_id TEXT NOT NULL,
                dataset_fingerprint TEXT NOT NULL, validation_id TEXT NOT NULL,
                exact_manifest_sha256 TEXT NOT NULL, patchcore_manifest_sha256 TEXT NOT NULL,
                candidate_receipt_sha256 TEXT NOT NULL, integrity_state TEXT NOT NULL,
                registration_status TEXT NOT NULL, deployment_authorized INTEGER NOT NULL CHECK(deployment_authorized=0),
                created_at_utc TEXT NOT NULL, metadata_json TEXT NOT NULL,
                PRIMARY KEY(model_id,version_id), UNIQUE(candidate_execution_id))""")
            db.execute("""CREATE TABLE IF NOT EXISTS evaluations(
                evaluation_id TEXT PRIMARY KEY, model_id TEXT NOT NULL, version_id TEXT NOT NULL,
                receipt_json TEXT NOT NULL, created_at_utc TEXT NOT NULL,
                FOREIGN KEY(model_id,version_id) REFERENCES model_versions(model_id,version_id))""")

    @staticmethod
    def _validate_identifier(value: str, label: str) -> str:
        if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
            raise ModelRegistryError(f"{label} must be a safe 1–64 character identifier")
        return value

    def _resolve_candidate(self, relative_path: str | Path) -> tuple[Path, str]:
        if not isinstance(relative_path, (str, Path)):
            raise ModelRegistryError("candidate reference must be repository-relative")
        raw = Path(relative_path)
        if raw.is_absolute() or any(part in {"", ".", ".."} for part in raw.parts):
            raise ModelRegistryError("candidate reference must be a safe relative path")
        if raw.drive or "\\" in str(relative_path):
            raise ModelRegistryError("candidate reference must use portable relative path components")
        try:
            candidate = (self.candidate_root / raw).resolve(strict=True)
            root = self.candidate_root.resolve(strict=True)
        except OSError as exc:
            raise ModelRegistryError("candidate is missing or unreadable") from exc
        if not candidate.is_relative_to(root) or not candidate.is_dir():
            raise ModelRegistryError("candidate reference escapes configured candidate storage")
        current = self.candidate_root
        for part in raw.parts:
            current = current / part
            if current.is_symlink() or (hasattr(Path, "is_junction") and current.is_junction()):
                raise ModelRegistryError("candidate path contains a symlink or junction")
        return candidate, raw.as_posix()

    @staticmethod
    def _load_candidate(candidate: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        receipt_path = candidate / "candidate_receipt.json"
        if receipt_path.is_symlink() or not receipt_path.is_file():
            raise ModelRegistryError("candidate receipt is missing or redirected")
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ModelRegistryError("candidate receipt is malformed") from exc
        if (not isinstance(receipt, dict) or receipt.get("schema_version") != _CANDIDATE_SCHEMA
                or receipt.get("status") != "complete" or receipt.get("deployment_authorized") is not False):
            raise ModelRegistryError("candidate receipt does not meet the verified non-deployment contract")
        if "isolated_authority" in receipt:
            raise ModelRegistryError("isolated qualification candidates cannot enter the model registry")
        if "production_authority" in receipt:
            raise ModelRegistryError("recovery candidates require separate promotion qualification")
        exact_rel = receipt.get("exact_knn", {}).get("relative_path") if isinstance(receipt.get("exact_knn"), dict) else None
        patch_rel = receipt.get("raw_patchcore", {}).get("relative_path") if isinstance(receipt.get("raw_patchcore"), dict) else None
        if exact_rel != "exact_knn" or patch_rel != "raw_patchcore":
            raise ModelRegistryError("candidate bundle references are unsupported")
        exact_root, patch_root = candidate / exact_rel, candidate / patch_rel
        exact = verify_generic_bundle(exact_root, expected_type="exact_knn")
        patch = verify_generic_bundle(patch_root, expected_type="patchcore")
        pair = verify_bundle_pair(exact_root, patch_root)
        if pair.get("status") != "passed" or pair.get("deployment_authorized") is not False:
            raise ModelRegistryError("candidate bundle pair is incompatible")
        if receipt.get("exact_knn", {}).get("manifest_sha256") != exact.get("manifest_sha256"):
            raise ModelRegistryError("candidate receipt Exact-kNN identity does not match the bundle")
        if receipt.get("raw_patchcore", {}).get("manifest_sha256") != patch.get("manifest_sha256"):
            raise ModelRegistryError("candidate receipt Raw PatchCore identity does not match the bundle")
        if receipt.get("pair_compatibility", {}).get("status") != "passed":
            raise ModelRegistryError("candidate receipt does not record successful pair compatibility")
        if not all(isinstance(receipt.get(key), str) and receipt.get(key) for key in
                   ("execution_id", "import_id", "validation_id", "dataset_spec_fingerprint")):
            raise ModelRegistryError("candidate receipt provenance is incomplete")
        return receipt, exact, patch

    @legacy_mutation(lambda self, *args, **kwargs: self.database.parent / "jobs.sqlite")
    def register(self, model_id: str, version_id: str, candidate_relative_path: str | Path, *,
                 job_id: str | None = None, attempt_id: str | None = None) -> dict[str, Any]:
        model_id = self._validate_identifier(model_id, "model_id")
        version_id = self._validate_identifier(version_id, "version_id")
        candidate, relative = self._resolve_candidate(candidate_relative_path)
        receipt, exact, patch = self._load_candidate(candidate)
        from .artifact_bundles import _sha256
        receipt_hash = _sha256(candidate / "candidate_receipt.json")
        now = datetime.now(timezone.utc).isoformat()
        metadata = {"classifier_mode": receipt.get("classifier_mode"),
                    "category_to_index": receipt.get("category_to_index"),
                    "pair_compatible": True, "deployment_authorized": False}
        values = (model_id, version_id, relative, receipt["execution_id"], job_id, attempt_id,
                  receipt["import_id"], receipt["dataset_spec_fingerprint"], receipt["validation_id"],
                  exact["manifest_sha256"], patch["manifest_sha256"], receipt_hash,
                  "verified", "registered", 0, now, json.dumps(metadata, sort_keys=True, separators=(",", ":")))
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                existing = db.execute("SELECT * FROM model_versions WHERE model_id=? AND version_id=?", (model_id, version_id)).fetchone()
                if existing is not None:
                    if (existing["candidate_relative_path"] == relative
                            and existing["candidate_execution_id"] == receipt["execution_id"]
                            and (job_id is None or existing["job_id"] == job_id)
                            and (attempt_id is None or existing["attempt_id"] == attempt_id)
                            and existing["exact_manifest_sha256"] == exact["manifest_sha256"]
                            and existing["patchcore_manifest_sha256"] == patch["manifest_sha256"]
                            and existing["candidate_receipt_sha256"] == receipt_hash):
                        db.execute("COMMIT")
                        return self._public(existing)
                    raise ModelRegistryError("model version is immutable and already registered to different content")
                try:
                    db.execute("""INSERT INTO model_versions VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", values)
                except sqlite3.IntegrityError as exc:
                    raise ModelRegistryError("candidate or model version is already registered") from exc
                db.execute("COMMIT")
            except Exception:
                db.execute("ROLLBACK")
                raise
        return self.get(model_id, version_id)

    @staticmethod
    def _public(row: sqlite3.Row) -> dict[str, Any]:
        return {"model_id": row["model_id"], "version_id": row["version_id"],
                "candidate_reference": row["candidate_relative_path"],
                "candidate_execution_id": row["candidate_execution_id"], "job_id": row["job_id"],
                "attempt_id": row["attempt_id"], "dataset_id": row["dataset_id"],
                "dataset_fingerprint": row["dataset_fingerprint"], "validation_id": row["validation_id"],
                "exact_knn_manifest_sha256": row["exact_manifest_sha256"],
                "raw_patchcore_manifest_sha256": row["patchcore_manifest_sha256"],
                "candidate_receipt_sha256": row["candidate_receipt_sha256"],
                "integrity_state": row["integrity_state"], "registration_status": row["registration_status"],
                "deployment_authorized": False, "created_at_utc": row["created_at_utc"],
                "metadata": json.loads(row["metadata_json"])}

    def get(self, model_id: str, version_id: str) -> dict[str, Any]:
        with self._connect() as db:
            row = db.execute("SELECT * FROM model_versions WHERE model_id=? AND version_id=?", (model_id, version_id)).fetchone()
        if row is None:
            raise ModelRegistryError("model version was not found")
        return self._public(row)

    def list_versions(self, model_id: str | None = None, *, limit: int = 100, offset: int = 0) -> tuple[dict[str, Any], ...]:
        if type(limit) is not int or not 1 <= limit <= 200 or type(offset) is not int or offset < 0:
            raise ModelRegistryError("invalid registry pagination")
        with self._connect() as db:
            if model_id is None:
                rows = db.execute("SELECT * FROM model_versions ORDER BY created_at_utc DESC,model_id,version_id LIMIT ? OFFSET ?", (limit, offset)).fetchall()
            else:
                rows = db.execute("SELECT * FROM model_versions WHERE model_id=? ORDER BY created_at_utc DESC,version_id LIMIT ? OFFSET ?", (model_id, limit, offset)).fetchall()
        return tuple(self._public(row) for row in rows)

    def verify_current(self, model_id: str, version_id: str) -> dict[str, Any]:
        record = self.get(model_id, version_id)
        valid = False
        try:
            candidate, _ = self._resolve_candidate(record["candidate_reference"])
            receipt, exact, patch = self._load_candidate(candidate)
            from .artifact_bundles import _sha256
            valid = (receipt["execution_id"] == record["candidate_execution_id"]
                     and exact["manifest_sha256"] == record["exact_knn_manifest_sha256"]
                     and patch["manifest_sha256"] == record["raw_patchcore_manifest_sha256"]
                     and _sha256(candidate / "candidate_receipt.json") == record["candidate_receipt_sha256"])
        except Exception:
            # Integrity refresh is a status query; malformed or missing files
            # produce an explicit invalid state without exposing local details.
            valid = False
        return {"model_id": model_id, "version_id": version_id,
                "integrity_state": "verified" if valid else "invalid_or_changed",
                "deployment_authorized": False}

    @legacy_mutation(lambda self, *args, **kwargs: self.database.parent / "jobs.sqlite")
    def associate_evaluation(self, model_id: str, version_id: str, evaluation_id: str,
                             receipt: dict[str, Any]) -> dict[str, Any]:
        self._validate_identifier(evaluation_id, "evaluation_id")
        if not isinstance(receipt, dict) or receipt.get("schema_version") != "inspectra-controlled-evaluation-v1" or receipt.get("status") != "completed":
            raise ModelRegistryError("evaluation receipt is not a completed supported evaluation")
        if receipt.get("candidate", {}).get("deployment_authorized") is not False:
            raise ModelRegistryError("evaluation receipt candidate authorization is invalid")
        if not isinstance(receipt.get("candidate"), dict) or not isinstance(receipt.get("dataset"), dict):
            raise ModelRegistryError("evaluation receipt identity does not match the registered model version")
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                row = db.execute("SELECT * FROM model_versions WHERE model_id=? AND version_id=?", (model_id, version_id)).fetchone()
                if row is None:
                    raise ModelRegistryError("model version was not found")
                if (receipt["candidate"].get("execution_id") != row["candidate_execution_id"]
                        or receipt["candidate"].get("exact_knn_manifest_sha256") != row["exact_manifest_sha256"]
                        or receipt["candidate"].get("raw_patchcore_manifest_sha256") != row["patchcore_manifest_sha256"]
                        or receipt["dataset"].get("content_fingerprint") != row["dataset_fingerprint"]):
                    raise ModelRegistryError("evaluation receipt candidate or dataset identity does not match the registered version")
                association = {"model_id": model_id, "version_id": version_id, "evaluation_receipt": receipt}
                payload = json.dumps(association, sort_keys=True, separators=(",", ":"), allow_nan=False)
                db.execute("INSERT INTO evaluations VALUES(?,?,?,?,?)", (evaluation_id, model_id, version_id, payload, datetime.now(timezone.utc).isoformat()))
                db.execute("COMMIT")
            except sqlite3.IntegrityError as exc:
                db.execute("ROLLBACK")
                raise ModelRegistryError("evaluation identity is already associated") from exc
            except Exception:
                db.execute("ROLLBACK")
                raise
        return {"evaluation_id": evaluation_id, "model_id": model_id, "version_id": version_id, "status": "associated"}

    def evaluations(self, model_id: str, version_id: str) -> tuple[dict[str, Any], ...]:
        with self._connect() as db:
            rows = db.execute("SELECT evaluation_id,receipt_json,created_at_utc FROM evaluations WHERE model_id=? AND version_id=? ORDER BY created_at_utc,evaluation_id", (model_id, version_id)).fetchall()
        return tuple({"evaluation_id": row[0], "receipt": json.loads(row[1]), "created_at_utc": row[2]} for row in rows)
