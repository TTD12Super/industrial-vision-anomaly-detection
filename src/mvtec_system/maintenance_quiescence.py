"""Non-authoritative evidence records for maintenance quiescence.

This module deliberately does not change a training outcome or authorize host
maintenance. Task 6.4.6 must integrate writer exclusion, observer control and
safe-stop policy before a stored record can be used operationally. The required
lock order is lifecycle closure, observer/writer exclusion, worker namespace
lock, then SQLite BEGIN IMMEDIATE. Process and storage observations are
collected while the latter exclusions are held. A certificate is revalidated
at the host maintenance boundary; it never resolves a training outcome.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, field
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import threading
import time
from datetime import datetime, timezone
from typing import Any

SCHEMA = "inspectra-maintenance-quiescence-v1"
_ID = re.compile(r"^[a-f0-9]{32}$")
_FP = re.compile(r"^[a-f0-9]{64}$")
_CENSUS_AUTHORITY = object()


class QuiescenceEvidenceError(ValueError):
    """Evidence is incomplete, stale, malformed or internally inconsistent."""


def _observation_payload(observation: "ProcessObservation") -> dict[str, Any]:
    return {
        "boot_id": observation.boot_id,
        "observed_at_utc": observation.observed_at_utc,
        "snapshot_sha256": observation.snapshot_sha256,
        "scope_complete": observation.scope_complete,
        "relevant_processes": observation.relevant_processes,
    }


class MaintenanceWriterLock:
    """Cross-process reader/writer exclusion for job observers and maintenance.

    Normal manager operations take a shared lock. Maintenance takes exclusive.
    Reentrancy is thread-local so nested repository transactions preserve the
    outer operation's lock. POSIX uses flock; Windows development serializes
    both modes with a byte-range lock.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._thread_lock = threading.RLock()
        self._local = threading.local()

    @contextmanager
    def hold(self, *, exclusive: bool = False, timeout_seconds: float = 30.0,
             retain_inherited: bool = False):
        if timeout_seconds <= 0:
            raise ValueError("maintenance lock timeout must be positive")
        with self._thread_lock:
            depth = getattr(self._local, "depth", 0)
            outer_exclusive = getattr(self._local, "exclusive", False)
            if depth and exclusive and not outer_exclusive:
                raise QuiescenceEvidenceError("cannot upgrade a shared observer lock")
            if depth:
                self._local.depth = depth + 1
                try:
                    yield
                finally:
                    self._local.depth -= 1
                return

            flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(self.path, flags, 0o660)
            try:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode):
                    raise QuiescenceEvidenceError("maintenance coordination lock is not a regular file")
                deadline = time.monotonic() + timeout_seconds
                while True:
                    try:
                        if os.name == "nt":
                            import msvcrt
                            if info.st_size == 0:
                                os.write(fd, b"\0")
                            os.lseek(fd, 0, os.SEEK_SET)
                            mode = msvcrt.LK_NBLCK
                            msvcrt.locking(fd, mode, 1)
                        else:
                            import fcntl
                            mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
                            fcntl.flock(fd, mode | fcntl.LOCK_NB)
                        break
                    except (BlockingIOError, OSError):
                        if time.monotonic() >= deadline:
                            raise QuiescenceEvidenceError("observer or writer exclusion timed out")
                        time.sleep(0.05)
                self._local.depth = 1
                self._local.exclusive = exclusive
                try:
                    yield fd
                finally:
                    self._local.depth = 0
                    self._local.exclusive = False
                    if os.name == "nt":
                        import msvcrt
                        os.lseek(fd, 0, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                    elif not retain_inherited:
                        import fcntl
                        fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)


@dataclass(frozen=True)
class ProcessObservation:
    boot_id: str
    observed_at_utc: str
    snapshot_sha256: str
    scope_complete: bool
    relevant_processes: tuple[dict[str, Any], ...]
    _authority: object | None = field(default=None, repr=False, compare=False)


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
    _authority: object | None = field(default=None, repr=False, compare=False)

    def payload(self) -> dict[str, Any]:
        value = asdict(self)
        value.pop("certificate_sha256")
        value.pop("_authority", None)
        value["process_observation"] = _observation_payload(self.process_observation)
        return value


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def state_fingerprint(value: dict[str, Any]) -> str:
    """Fingerprint the persisted unresolved job/attempt snapshot used by a certificate."""
    if not isinstance(value, dict) or not value:
        raise QuiescenceEvidenceError("persisted state snapshot is required")
    return hashlib.sha256(_canonical(value)).hexdigest()


def _seal_certificate(*, job_id: str, attempt_id: str, worker_execution_id: str,
                      namespace: str, request_fingerprint: str, storage_identity: str,
                      state_fingerprint: str, observation: ProcessObservation,
                      test_only: bool = False) -> QuiescenceCertificate:
    """Seal collected evidence. Synthetic observations are rejected by persistence."""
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
    authority = _CENSUS_AUTHORITY if observation._authority is _CENSUS_AUTHORITY else None
    if authority is None and not test_only:
        raise QuiescenceEvidenceError("only an internally collected Linux process census may issue evidence")
    body = {
        "schema": SCHEMA, "job_id": job_id, "attempt_id": attempt_id,
        "worker_execution_id": worker_execution_id, "namespace": namespace,
        "request_fingerprint": request_fingerprint, "storage_identity": storage_identity,
        "state_fingerprint": state_fingerprint, "process_observation": _observation_payload(observation),
    }
    return QuiescenceCertificate(SCHEMA, job_id, attempt_id, worker_execution_id, namespace,
                                 request_fingerprint, storage_identity, state_fingerprint,
                                 observation, hashlib.sha256(_canonical(body)).hexdigest(), authority)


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


def certificate_from_json(value: str) -> QuiescenceCertificate:
    """Parse the stable on-disk certificate format without granting authority."""
    try:
        payload = json.loads(value)
        observation = payload["process_observation"]
        certificate = QuiescenceCertificate(
            schema=payload["schema"], job_id=payload["job_id"], attempt_id=payload["attempt_id"],
            worker_execution_id=payload["worker_execution_id"], namespace=payload["namespace"],
            request_fingerprint=payload["request_fingerprint"], storage_identity=payload["storage_identity"],
            state_fingerprint=payload["state_fingerprint"],
            process_observation=ProcessObservation(
                boot_id=observation["boot_id"], observed_at_utc=observation["observed_at_utc"],
                snapshot_sha256=observation["snapshot_sha256"],
                scope_complete=observation["scope_complete"],
                relevant_processes=tuple(observation["relevant_processes"]),
            ),
            certificate_sha256=payload["certificate_sha256"],
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise QuiescenceEvidenceError("persisted quiescence certificate is malformed") from exc
    if not verify_certificate(
        certificate, job_id=certificate.job_id, attempt_id=certificate.attempt_id,
        worker_execution_id=certificate.worker_execution_id, namespace=certificate.namespace,
        request_fingerprint=certificate.request_fingerprint, storage_identity=certificate.storage_identity,
        state_fingerprint=certificate.state_fingerprint,
        current_boot_id=certificate.process_observation.boot_id,
        current_process_snapshot_sha256=certificate.process_observation.snapshot_sha256,
    ):
        raise QuiescenceEvidenceError("persisted quiescence certificate failed its digest or schema check")
    return certificate


def _proc_record(pid: int) -> dict[str, Any]:
    base = Path(f"/proc/{pid}")
    raw = (base / "stat").read_text(encoding="ascii")
    close = raw.rfind(")")
    fields_after_comm = raw[close + 2:].split()
    cgroups = tuple(sorted((base / "cgroup").read_text(encoding="ascii").splitlines()))
    pid_namespace = os.stat(base / "ns/pid").st_ino
    return {
        "pid": pid, "ppid": int(fields_after_comm[1]),
        "process_group": int(fields_after_comm[2]), "session": int(fields_after_comm[3]),
        "start_ticks": int(fields_after_comm[19]), "cgroups": cgroups,
        "pid_namespace": pid_namespace,
    }


def _read_process_table() -> tuple[dict[int, dict[str, Any]], str]:
    if not sys.platform.startswith("linux") or not os.path.ismount("/proc"):
        raise QuiescenceEvidenceError("complete Linux procfs is required for process ownership verification")
    try:
        mountinfo = Path("/proc/self/mountinfo").read_text(encoding="ascii")
        proc_mount = next(line for line in mountinfo.splitlines() if " /proc " in line and " - proc " in line)
    except (OSError, StopIteration, UnicodeError) as exc:
        raise QuiescenceEvidenceError("procfs mount identity cannot be verified") from exc
    mount_options = proc_mount.split(" - proc ", 1)[1].split()
    options = set(mount_options[1].split(",")) if len(mount_options) > 1 else set()
    hidepid = next((option for option in options if option.startswith("hidepid=")), "hidepid=0")
    if hidepid != "hidepid=0":
        raise QuiescenceEvidenceError("procfs hides process ownership required for a complete census")

    previous: dict[int, dict[str, Any]] | None = None
    for _attempt in range(3):
        current: dict[int, dict[str, Any]] = {}
        raced = False
        try:
            entries = tuple(Path("/proc").iterdir())
            for entry in entries:
                if not entry.name.isdecimal():
                    continue
                pid = int(entry.name)
                try:
                    current[pid] = _proc_record(pid)
                except FileNotFoundError:
                    raced = True
                except PermissionError as exc:
                    raise QuiescenceEvidenceError("procfs denied process ownership visibility") from exc
                except OSError as exc:
                    raise QuiescenceEvidenceError("procfs process ownership is ambiguous") from exc
        except OSError as exc:
            raise QuiescenceEvidenceError("procfs enumeration is unavailable") from exc
        if not raced and previous == current:
            try:
                boot_id = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
            except (OSError, UnicodeError) as exc:
                raise QuiescenceEvidenceError("Linux boot identity is unavailable") from exc
            if not boot_id:
                raise QuiescenceEvidenceError("Linux boot identity is empty")
            return current, boot_id
        previous = current
    raise QuiescenceEvidenceError("process census changed or raced during bounded observation")


def collect_process_observation(*, worker_identity: dict[str, Any],
                                supervisor_identities: tuple[dict[str, Any], ...]) -> ProcessObservation:
    """Collect a fail-closed Linux census for one worker execution.

    The worker must have recorded its PID start identity, process group, session,
    pid namespace and cgroup. The exclusive observer lock must already be held.
    Every other process in the worker's PID namespace is treated as relevant,
    even when it has moved into a child cgroup. Thus a detached descendant
    cannot be overlooked merely because its parent exited or its cgroup changed.
    """
    table, boot_id = _read_process_table()
    current_pid = os.getpid()
    current = table.get(current_pid)
    required = ("pid", "start_ticks", "boot_id", "process_group", "session", "cgroups", "pid_namespace")
    if current is None:
        raise QuiescenceEvidenceError("census issuer identity is unavailable")
    if (not isinstance(worker_identity, dict)
            or any(key not in worker_identity for key in required)
            or worker_identity.get("boot_id") != boot_id):
        raise QuiescenceEvidenceError("worker process identity is missing or belongs to another boot")
    numeric_fields = ("pid", "start_ticks", "process_group", "session", "pid_namespace")
    if any(type(worker_identity.get(key)) is not int or worker_identity[key] <= 0 for key in numeric_fields):
        raise QuiescenceEvidenceError("worker process identity contains invalid numeric fields")
    raw_worker_cgroups = worker_identity.get("cgroups")
    if (not isinstance(raw_worker_cgroups, (tuple, list)) or not raw_worker_cgroups
            or any(not isinstance(item, str) or not item or len(item) > 4096 for item in raw_worker_cgroups)):
        raise QuiescenceEvidenceError("worker cgroup identity is malformed")
    worker_cgroups = tuple(raw_worker_cgroups)
    if (worker_cgroups != current["cgroups"]
            or worker_identity["pid_namespace"] != current["pid_namespace"]):
        raise QuiescenceEvidenceError("worker container or cgroup boundary differs from the census issuer")
    if not worker_cgroups:
        raise QuiescenceEvidenceError("worker cgroup or container boundary is unknown")
    paused_supervisors: set[int] = set()
    for identity in supervisor_identities:
        if not isinstance(identity, dict) or any(key not in identity for key in required):
            raise QuiescenceEvidenceError("supervisor identity is incomplete")
        if (any(type(identity.get(key)) is not int or identity[key] <= 0 for key in numeric_fields)
                or not isinstance(identity.get("cgroups"), (tuple, list))
                or identity.get("boot_id") != boot_id
                or tuple(identity.get("cgroups", ())) != worker_cgroups
                or identity.get("pid_namespace") != worker_identity["pid_namespace"]):
            raise QuiescenceEvidenceError("supervisor and worker container boundaries conflict")
        pid = identity["pid"]
        record = table.get(pid)
        if record is not None and record["start_ticks"] == identity["start_ticks"]:
            if (record["pid_namespace"] != identity["pid_namespace"]
                    or record["cgroups"] != tuple(identity["cgroups"])):
                raise QuiescenceEvidenceError("supervisor identity changed across the process census")
            paused_supervisors.add(pid)

    worker_pid = worker_identity["pid"]
    exact_worker = table.get(worker_pid)
    relevant: list[dict[str, Any]] = []
    if exact_worker is not None and exact_worker["start_ticks"] == worker_identity["start_ticks"]:
        relevant.append(exact_worker)
    worker_group = worker_identity["process_group"]
    worker_session = worker_identity["session"]
    for pid, record in table.items():
        if pid in paused_supervisors or pid == current_pid:
            continue
        same_container = record["pid_namespace"] == worker_identity["pid_namespace"]
        same_worker_group = record["process_group"] == worker_group or record["session"] == worker_session
        if same_container or same_worker_group:
            if not any(item["pid"] == pid for item in relevant):
                relevant.append(record)
    relevant.sort(key=lambda item: item["pid"])
    observation_body = {
        "boot_id": boot_id,
        "worker_identity": {key: worker_identity[key] for key in required},
        "supervisor_pids": sorted(paused_supervisors),
        "relevant_processes": relevant,
    }
    return ProcessObservation(
        boot_id=boot_id, observed_at_utc=datetime.now(timezone.utc).isoformat(timespec="microseconds"),
        snapshot_sha256=hashlib.sha256(_canonical(observation_body)).hexdigest(),
        scope_complete=True, relevant_processes=tuple(relevant), _authority=_CENSUS_AUTHORITY,
    )


def create_certificate(*, job_id: str, attempt_id: str, worker_execution_id: str,
                       namespace: str, request_fingerprint: str, storage_identity: str,
                       state_fingerprint: str, worker_identity: dict[str, Any],
                       supervisor_identities: tuple[dict[str, Any], ...]) -> QuiescenceCertificate:
    """Issue only from a fresh internally collected Linux process census."""
    observation = collect_process_observation(
        worker_identity=worker_identity, supervisor_identities=supervisor_identities)
    return _seal_certificate(
        job_id=job_id, attempt_id=attempt_id, worker_execution_id=worker_execution_id,
        namespace=namespace, request_fingerprint=request_fingerprint,
        storage_identity=storage_identity, state_fingerprint=state_fingerprint,
        observation=observation,
    )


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
