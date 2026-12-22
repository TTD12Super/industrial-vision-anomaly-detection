"""Host-approved, boot-bound Release J recovery authority.

The trusted issuer is the recovery host's root operator. The operator must
verify the source fence independently of the Backend before installing the
ticket. The Backend cannot query AWS or attest remote EC2 custody.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import stat
import time

from .maintenance_quiescence import QuiescenceEvidenceError


TICKET_NAME = ".release-j-authority.json"
SCHEMA = "inspectra-production-recovery-v1"
MAX_LIFETIME = 24 * 60 * 60
DATABASE = Path("/var/lib/inspectra/management/jobs.sqlite")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_NAMESPACE = re.compile(r"[A-Za-z0-9_-]{1,64}")
_INSTANCE = re.compile(r"i-[0-9a-f]{8,17}")
_VOLUME = re.compile(r"vol-[0-9a-f]{8,17}")


def _node(path: Path, expected) -> list[int]:
    info = path.lstat()
    if path != path.resolve(strict=True) or not expected(info.st_mode):
        raise QuiescenceEvidenceError("production recovery storage is redirected or invalid")
    return [info.st_dev, info.st_ino]


def read_production_ticket(database: Path, worker_root: Path) -> dict:
    """Check trust, freshness and mounted storage at every admission boundary."""
    path = database.parent.parent / TICKET_NAME
    try:
        if os.name != "posix" or not hasattr(os, "O_NOFOLLOW") or database != DATABASE:
            raise QuiescenceEvidenceError("production recovery requires Linux host authority")
        _node(path.parent, stat.S_ISDIR)
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != 0 or info.st_nlink != 1
                    or stat.S_IMODE(info.st_mode) != 0o444 or info.st_size > 8192):
                raise QuiescenceEvidenceError("production recovery ticket must be a root-owned immutable input")
            payload = json.loads(stream.read(8193), object_pairs_hook=_unique)
        ticket = validate_ticket(payload, database, worker_root, now=int(time.time()),
                                 boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip())
        if Path("/sys/devices/virtual/dmi/id/board_asset_tag").read_text().strip() != ticket["destination_instance"]:
            raise QuiescenceEvidenceError("production authority belongs to another EC2 instance")
        device = ticket["database_identity"][0]
        block = Path(f"/sys/dev/block/{os.major(device)}:{os.minor(device)}").resolve(strict=True)
        serial_file = block / "device/serial"
        if (block / "partition").is_file():
            serial_file = block.parent / "device/serial"
        if serial_file.read_text().strip().replace("-", "") != ticket["destination_volume"].replace("-", ""):
            raise QuiescenceEvidenceError("production authority belongs to another EBS volume")
        return ticket
    except QuiescenceEvidenceError:
        raise
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise QuiescenceEvidenceError("production recovery ticket is unavailable or invalid") from exc


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise QuiescenceEvidenceError("production recovery ticket has duplicate fields")
        result[key] = value
    return result


def validate_ticket(ticket: dict, database: Path, worker_root: Path, *, now: int, boot_id: str) -> dict:
    required = {
        "schema", "issued_at", "expires_at", "boot_id", "source_instance", "destination_instance",
        "source_volume", "destination_volume", "source", "destination", "checkpoint_sha256", "epoch",
        "drain_evidence_sha256", "restart_fence_sha256", "custody_evidence_sha256",
        "database_identity", "worker_identity",
    }
    if not isinstance(ticket, dict) or set(ticket) != required or ticket["schema"] != SCHEMA:
        raise QuiescenceEvidenceError("production recovery ticket schema is invalid")
    if (not boot_id or ticket["boot_id"] != boot_id
            or any(type(ticket[key]) is not int for key in ("issued_at", "expires_at"))
            or not ticket["issued_at"] <= now < ticket["expires_at"]
            or ticket["expires_at"] - ticket["issued_at"] > MAX_LIFETIME):
        raise QuiescenceEvidenceError("production recovery ticket is stale or belongs to another boot")
    for key, pattern in {
        "source_instance": _INSTANCE, "destination_instance": _INSTANCE,
        "source_volume": _VOLUME, "destination_volume": _VOLUME,
        "source": _NAMESPACE, "destination": _NAMESPACE,
        **dict.fromkeys(("checkpoint_sha256", "epoch", "drain_evidence_sha256",
                        "restart_fence_sha256", "custody_evidence_sha256"), _DIGEST),
    }.items():
        value = ticket[key]
        if not isinstance(value, str) or not pattern.fullmatch(value):
            raise QuiescenceEvidenceError(f"production recovery ticket has invalid {key}")
    if (ticket["source_instance"] == ticket["destination_instance"]
            or ticket["source_volume"] == ticket["destination_volume"]
            or ticket["source"] == ticket["destination"]
            or worker_root != database.parent / "workers" / ticket["destination"]
            or ticket["database_identity"] != _node(database, stat.S_ISREG)
            or ticket["worker_identity"] != _node(worker_root, stat.S_ISDIR)
            or ticket["worker_identity"][0] != ticket["database_identity"][0]):
        raise QuiescenceEvidenceError("production recovery ticket conflicts with storage or namespace custody")
    return ticket


@contextmanager
def production_fence(database: Path, worker_root: Path):
    from .namespace_handoff import RecoveryEvidence

    ticket = read_production_ticket(database, worker_root)
    yield RecoveryEvidence(ticket["destination_volume"], ticket["source"], ticket["destination"],
                           ticket["checkpoint_sha256"], ticket["epoch"])
