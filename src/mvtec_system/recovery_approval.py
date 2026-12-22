"""Shared host and container contract for renewable recovery approval."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import stat

SCOPE_FIELDS = ("source_instance", "source_volume", "destination_instance", "destination_volume",
                "source", "destination", "epoch")
SOURCE_EVIDENCE = {
    "drain": ("inspection_drained", "training_drained", "legacy_processes_absent"),
    "restart-fence": ("source_stopped", "automatic_start_fenced", "source_start_denied"),
    "custody": ("source_volume_detached", "destination_single_attachment", "competing_writers_excluded"),
}
MAX_APPROVAL_AGE = 7200


def protected_dir(path: Path, mode: int) -> None:
    info = path.lstat()
    if (path.resolve(strict=True) != path or not stat.S_ISDIR(info.st_mode)
            or info.st_uid != 0 or stat.S_IMODE(info.st_mode) != mode):
        raise ValueError("recovery directory is untrusted")


def protected_bytes(path: Path, mode: int) -> bytes:
    if path.resolve(strict=True) != path:
        raise ValueError("recovery record is redirected")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != 0 or info.st_nlink != 1
                or stat.S_IMODE(info.st_mode) != mode or info.st_size > 65536):
            raise ValueError("recovery record permissions or size are invalid")
        data = stream.read(65537)
        if len(data) > 65536:
            raise ValueError("recovery record exceeds its size limit")
        return data


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def approval_digest(approval: dict) -> str:
    return digest((json.dumps(approval, sort_keys=True) + "\n").encode())


def parse(data: bytes):
    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError("duplicate recovery field")
            value[key] = item
        return value
    return json.loads(data, object_pairs_hook=unique)


def validate_approval(approval: dict, scope: dict, *, now: int, boot_id: str) -> None:
    names = (*SCOPE_FIELDS, "checkpoint_sha256", "boot_id")
    if (set(approval) != {*names, "review_id", "reviewed_at", "valid_until", "reports"}
            or any(approval[name] != scope[name] for name in names)
            or approval["boot_id"] != boot_id
            or not re.fullmatch(r"[a-f0-9]{64}", approval["review_id"])
            or type(approval["reviewed_at"]) is not int or type(approval["valid_until"]) is not int
            or not approval["reviewed_at"] <= now < approval["valid_until"]
            or approval["valid_until"] > approval["reviewed_at"] + MAX_APPROVAL_AGE):
        raise ValueError("recovery approval is stale or describes a different recovery")
    reports = approval["reports"]
    if set(reports) != set(SOURCE_EVIDENCE):
        raise ValueError("recovery approval is missing required observations")
    for value in reports.values():
        observed_at = value["observed_at"]
        if (set(value) != {"sha256", "observed_at"} or type(observed_at) is not int
                or not re.fullmatch(r"[a-f0-9]{64}", value["sha256"])
                or observed_at > approval["reviewed_at"]
                or approval["valid_until"] > observed_at + MAX_APPROVAL_AGE):
            raise ValueError("recovery observations are stale or invalid")


def assert_not_revoked(directory: Path) -> None:
    try:
        (directory / "revoked").lstat()
    except FileNotFoundError:
        pass
    else:
        raise ValueError("recovery authority was revoked")


def validate_renewal(previous: dict, approval: dict) -> None:
    if (any(previous[name] != approval[name] for name in (*SCOPE_FIELDS, "checkpoint_sha256"))
            or (previous != approval and (previous["reviewed_at"] >= approval["reviewed_at"]
                                         or previous["review_id"] == approval["review_id"]))):
        raise ValueError("recovery approval replays an older review or changes the recovery identity")


def verify_approval(directory: Path, *, now: int, boot_id: str) -> tuple[dict, dict]:
    protected_dir(directory, 0o755)
    assert_not_revoked(directory)
    envelope = parse(protected_bytes(directory / "authorization.json", 0o444))
    if set(envelope) != {"approval", "ticket"}:
        raise ValueError("recovery authority envelope is malformed")
    approval, ticket = envelope["approval"], envelope["ticket"]
    validate_approval(approval, ticket, now=now, boot_id=boot_id)
    if (ticket["approval_sha256"] != approval_digest(approval)
            or ticket["issued_at"] != approval["reviewed_at"]
            or ticket["expires_at"] != approval["valid_until"]):
        raise ValueError("recovery ticket does not match current approval")
    assert_not_revoked(directory)
    return ticket, approval
