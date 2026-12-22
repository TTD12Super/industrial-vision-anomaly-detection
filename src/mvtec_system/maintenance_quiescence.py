"""Non-authoritative evidence records for maintenance quiescence.

This module deliberately does not change a training outcome or authorize host
maintenance. Task 6.4.6 must integrate writer exclusion, observer control and
safe-stop policy before a stored record can be used operationally. The required
serialization order is worker namespace lock, then SQLite BEGIN IMMEDIATE;
process and storage observations must be collected while both exclusions are
held. This module does not acquire those locks, so its certificates are
evidence records only and are not operationally authoritative.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import hashlib
import json
import os
from pathlib import Path
import re
import stat
from typing import Any

SCHEMA = "inspectra-maintenance-quiescence-v1"
_ID = re.compile(r"^[a-f0-9]{32}$")
_FP = re.compile(r"^[a-f0-9]{64}$")


class QuiescenceEvidenceError(ValueError):
    """Evidence is incomplete, stale, malformed or internally inconsistent."""


@dataclass(frozen=True)
class ProcessObservation:
    boot_id: str
    observed_at_utc: str
    snapshot_sha256: str
    scope_complete: bool
    relevant_processes: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class QuiescenceCertificate:
    schema: str
    job_id: str
    attempt_id: str
    worker_execution_id: str
    namespace: str
    request_fingerprint: str
    storage_identity: str
    state_fingerprint: str
    process_observation: ProcessObservation
    certificate_sha256: str

    def payload(self) -> dict[str, Any]:
        value = asdict(self)
        value.pop("certificate_sha256")
        return value


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def state_fingerprint(value: dict[str, Any]) -> str:
    """Fingerprint the persisted unresolved job/attempt snapshot used by a certificate."""
    if not isinstance(value, dict) or not value:
        raise QuiescenceEvidenceError("persisted state snapshot is required")
    return hashlib.sha256(_canonical(value)).hexdigest()


def create_certificate(*, job_id: str, attempt_id: str, worker_execution_id: str,
                       namespace: str, request_fingerprint: str, storage_identity: str,
                       state_fingerprint: str, observation: ProcessObservation) -> QuiescenceCertificate:
    """Seal a complete empty process observation to immutable execution identity."""
    if (not all(isinstance(item, str) and _ID.fullmatch(item)
                for item in (job_id, attempt_id, worker_execution_id))):
        raise QuiescenceEvidenceError("invalid job, attempt or execution identity")
    if (not isinstance(namespace, str) or not namespace or len(namespace) > 128
            or not isinstance(request_fingerprint, str) or not _FP.fullmatch(request_fingerprint)):
        raise QuiescenceEvidenceError("invalid namespace or request fingerprint")
    if (not isinstance(storage_identity, str) or not _FP.fullmatch(storage_identity)
            or not isinstance(state_fingerprint, str) or not _FP.fullmatch(state_fingerprint)):
        raise QuiescenceEvidenceError("invalid storage or state identity")
    if (not isinstance(observation, ProcessObservation) or observation.scope_complete is not True
            or not isinstance(observation.boot_id, str) or not observation.boot_id
            or not isinstance(observation.observed_at_utc, str) or not observation.observed_at_utc
            or not isinstance(observation.snapshot_sha256, str) or not _FP.fullmatch(observation.snapshot_sha256)
            or not isinstance(observation.relevant_processes, tuple)
            or observation.relevant_processes):
        raise QuiescenceEvidenceError("process observation is incomplete or reports relevant processes")
    body = {
        "schema": SCHEMA, "job_id": job_id, "attempt_id": attempt_id,
        "worker_execution_id": worker_execution_id, "namespace": namespace,
        "request_fingerprint": request_fingerprint, "storage_identity": storage_identity,
        "state_fingerprint": state_fingerprint, "process_observation": asdict(observation),
    }
    return QuiescenceCertificate(SCHEMA, job_id, attempt_id, worker_execution_id, namespace,
                                 request_fingerprint, storage_identity, state_fingerprint,
                                 observation, hashlib.sha256(_canonical(body)).hexdigest())


def verify_certificate(certificate: QuiescenceCertificate, *, job_id: str, attempt_id: str,
                       worker_execution_id: str, namespace: str, request_fingerprint: str,
                       storage_identity: str, state_fingerprint: str, current_boot_id: str,
                       current_process_snapshot_sha256: str) -> bool:
    """Verify identity and freshness; this is evidence validation, not an authz decision."""
    try:
        if not isinstance(certificate, QuiescenceCertificate) or certificate.schema != SCHEMA:
            return False
        if (not all(_ID.fullmatch(item) for item in
                    (certificate.job_id, certificate.attempt_id, certificate.worker_execution_id))
                or not _FP.fullmatch(certificate.request_fingerprint)
                or not _FP.fullmatch(certificate.storage_identity)
                or not _FP.fullmatch(certificate.state_fingerprint)
                or not _FP.fullmatch(certificate.certificate_sha256)
                or not isinstance(certificate.namespace, str) or not certificate.namespace
                or len(certificate.namespace) > 128):
            return False
        if (certificate.job_id != job_id or certificate.attempt_id != attempt_id
                or certificate.worker_execution_id != worker_execution_id
                or certificate.namespace != namespace or certificate.request_fingerprint != request_fingerprint
                or certificate.storage_identity != storage_identity or certificate.state_fingerprint != state_fingerprint):
            return False
        observation = certificate.process_observation
        if (not isinstance(observation, ProcessObservation)
                or observation.scope_complete is not True or observation.relevant_processes != ()
                or not observation.boot_id or observation.boot_id != current_boot_id
                or not observation.observed_at_utc
                or not _FP.fullmatch(observation.snapshot_sha256)
                or observation.snapshot_sha256 != current_process_snapshot_sha256):
            return False
        expected = hashlib.sha256(_canonical(certificate.payload())).hexdigest()
        return expected == certificate.certificate_sha256
    except (AttributeError, TypeError, ValueError, UnicodeError):
        return False


def capture_storage_identity(worker_root: Path, worker_execution_id: str, request_fingerprint: str,
                             storage_uuid: str) -> str:
    """Hash safe, accessible storage metadata; refuse links and conflicting outputs.

    Absence is accepted only for the exact execution/result/candidate leaf after
    their parent directories have been lstat-validated. The snapshot is not a
    maintenance authorization and must be repeated under integrated writer locks.
    """
    if (not isinstance(worker_execution_id, str) or not _ID.fullmatch(worker_execution_id)
            or not isinstance(request_fingerprint, str) or not _FP.fullmatch(request_fingerprint)
            or not isinstance(storage_uuid, str) or not storage_uuid):
        raise QuiescenceEvidenceError("invalid worker execution or request identity")
    root = Path(worker_root).expanduser()
    try:
        root_meta = root.lstat()
        if (not stat.S_ISDIR(root_meta.st_mode) or stat.S_ISLNK(root_meta.st_mode)
                or (hasattr(os.path, "isjunction") and os.path.isjunction(root))):
            raise QuiescenceEvidenceError("worker root is redirected or not a directory")
        root = root.resolve(strict=True)
        snapshots: list[dict[str, Any]] = []
        for name in ("executions", "candidates"):
            parent = root / name
            meta = parent.lstat()
            if (not stat.S_ISDIR(meta.st_mode) or stat.S_ISLNK(meta.st_mode)
                    or (hasattr(os.path, "isjunction") and os.path.isjunction(parent))
                    or not parent.resolve(strict=True).is_relative_to(root)):
                raise QuiescenceEvidenceError("worker evidence parent is redirected or invalid")
            snapshots.append({"path": name, "device": meta.st_dev, "inode": meta.st_ino,
                              "mode": meta.st_mode, "mtime_ns": meta.st_mtime_ns})
        execution = root / "executions" / worker_execution_id
        candidate = root / "candidates" / worker_execution_id
        for name, leaf in (("execution", execution), ("candidate", candidate)):
            try:
                meta = leaf.lstat()
            except FileNotFoundError:
                snapshots.append({"path": name, "absent": True})
                continue
            except OSError as exc:
                raise QuiescenceEvidenceError("worker evidence leaf is inaccessible") from exc
            if (stat.S_ISLNK(meta.st_mode)
                    or (hasattr(os.path, "isjunction") and os.path.isjunction(leaf))
                    or not stat.S_ISDIR(meta.st_mode)
                    or not leaf.resolve(strict=True).is_relative_to(root)):
                raise QuiescenceEvidenceError("worker evidence leaf is redirected or invalid")
            if name == "candidate":
                raise QuiescenceEvidenceError("candidate evidence exists and requires normal reconciliation")
            for record_name in ("request.json", "execution_state.json"):
                record_path = leaf / record_name
                record_meta = record_path.lstat()
                if (not stat.S_ISREG(record_meta.st_mode) or stat.S_ISLNK(record_meta.st_mode)
                        or (hasattr(os.path, "isjunction") and os.path.isjunction(record_path))):
                    raise QuiescenceEvidenceError("execution record is redirected or invalid")
                raw = record_path.read_bytes()
                try:
                    value = json.loads(raw)
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise QuiescenceEvidenceError("execution record is malformed") from exc
                if (not isinstance(value, dict)
                        or value.get("worker_execution_id") != worker_execution_id
                        or value.get("request_fingerprint") != request_fingerprint):
                    raise QuiescenceEvidenceError("execution record identity conflicts with the attempt")
                snapshots.append({"path": f"{name}/{record_name}", "sha256": hashlib.sha256(raw).hexdigest(),
                                  "device": record_meta.st_dev, "inode": record_meta.st_ino})
            result = leaf / "result.json"
            try:
                result_meta = result.lstat()
            except FileNotFoundError:
                snapshots.append({"path": "result", "absent": True})
            except OSError as exc:
                raise QuiescenceEvidenceError("result evidence is inaccessible") from exc
            else:
                if stat.S_ISLNK(result_meta.st_mode) or not stat.S_ISREG(result_meta.st_mode):
                    raise QuiescenceEvidenceError("result evidence is redirected or invalid")
                raise QuiescenceEvidenceError("result evidence exists and requires normal reconciliation")
            snapshots.append({"path": name, "device": meta.st_dev, "inode": meta.st_ino,
                              "mode": meta.st_mode, "mtime_ns": meta.st_mtime_ns})
        return hashlib.sha256(_canonical({"root": str(root), "storage_uuid": storage_uuid,
                                          "root_device": root_meta.st_dev,
                                          "root_inode": root_meta.st_ino, "paths": snapshots})).hexdigest()
    except QuiescenceEvidenceError:
        raise
    except OSError as exc:
        raise QuiescenceEvidenceError("worker evidence storage is inaccessible or ambiguous") from exc
