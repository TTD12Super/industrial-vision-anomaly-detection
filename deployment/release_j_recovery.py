"""Read-only Nitro custody and independent helper approval preflight."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import time

if __package__:
    from . import inspectra_deploy
    from .release_state import pair
else:
    import inspectra_deploy
    from release_state import pair


EVIDENCE = Path("/etc/inspectra/recovery-evidence")
SCOPE_KEYS = ("source_instance", "source_volume", "destination_instance", "destination_volume")
SOURCE_EVIDENCE = {
    "drain": ("drain_evidence_sha256", ("inspection_drained", "training_drained", "legacy_processes_absent")),
    "restart-fence": ("restart_fence_sha256", ("source_stopped", "automatic_start_fenced", "source_start_denied")),
    "custody": ("custody_evidence_sha256", ("source_volume_detached", "destination_single_attachment",
                                          "competing_writers_excluded")),
}


def protected_bytes(path: Path, mode: int) -> bytes:
    if path.resolve(strict=True) != path:
        raise ValueError("recovery evidence is redirected")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != 0 or info.st_nlink != 1
                or stat.S_IMODE(info.st_mode) != mode or info.st_size > 65536):
            raise ValueError("recovery evidence permissions or size are invalid")
        return stream.read(65537)


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def command(*args: str) -> str:
    return subprocess.run(args, capture_output=True, text=True, timeout=8, check=True).stdout.strip()


def verify_source_evidence(ticket: dict) -> None:
    for name, (key, assertions) in SOURCE_EVIDENCE.items():
        report = protected_bytes(EVIDENCE / f"{name}.json", 0o600)
        if digest(report) != ticket[key]:
            raise ValueError("approved source evidence changed")
        scope = json.loads(report)
        if (any(scope.get(field) != ticket[field] for field in SCOPE_KEYS)
                or any(scope.get(assertion) is not True for assertion in assertions)):
            raise ValueError("source evidence describes a different or unfenced recovery")


def preflight(root: Path, backend: str, caddy: str, revision: str, readiness: str) -> tuple[str, dict]:
    if os.geteuid() != 0 or root != Path("/mnt/inspectra"):
        raise ValueError("recovery requires the approved root and mounted data path")
    evidence_root = EVIDENCE.lstat()
    if not stat.S_ISDIR(evidence_root.st_mode) or evidence_root.st_uid != 0 or stat.S_IMODE(evidence_root.st_mode) != 0o700:
        raise ValueError("recovery evidence directory is untrusted")
    candidate = pair([backend, caddy])
    inspectra_deploy.validate([revision, backend.rsplit(":", 1)[-1], caddy.rsplit(":", 1)[-1]])
    helper = Path(__file__).resolve().parent / "systemd/inspectra_safe_stop.py"
    approval = json.loads(protected_bytes(EVIDENCE / "helper-approval.json", 0o600))
    helper_hash = digest(helper.read_bytes())
    if (helper_hash != inspectra_deploy.QUALIFICATION_HELPER_SHA256
            or approval != {"source_revision": revision, "helper_sha256": helper_hash,
                            "readiness_origin": readiness}):
        raise ValueError("replacement helper has no independent approval for this revision")
    ticket = json.loads(protected_bytes(root / "state/.release-j-authority.json", 0o444))
    if (ticket["schema"] != "inspectra-production-recovery-v1"
            or ticket["destination_instance"] != Path("/sys/devices/virtual/dmi/id/board_asset_tag").read_text().strip()
            or ticket["boot_id"] != Path("/proc/sys/kernel/random/boot_id").read_text().strip()
            or not ticket["issued_at"] <= int(time.time()) < ticket["expires_at"]
            or ticket["expires_at"] - ticket["issued_at"] > 86400
            or not re.fullmatch(r"[a-f0-9]{64}", ticket["epoch"])):
        raise ValueError("destination identity, recovery epoch or ticket lifetime is invalid")
    device = command("/usr/bin/findmnt", "--mountpoint", str(root), "-nro", "SOURCE")
    serials = command("/usr/bin/lsblk", "-sno", "SERIAL", device).splitlines()
    if set(s.strip().replace("-", "") for s in serials if s.strip()) != {ticket["destination_volume"].replace("-", "")}:
        raise ValueError("mounted Nitro device is not the approved recovery volume")
    verify_source_evidence(ticket)
    original = protected_bytes(EVIDENCE / "source-checkpoint.json", 0o600)
    if digest(original) != ticket["checkpoint_sha256"]:
        raise ValueError("source checkpoint is not the approved recovery copy")
    checkpoint = json.loads(original)["current"]
    old = pair([checkpoint["backend"], checkpoint["caddy"]])
    journal = root / ".inspectra-release-state/transaction.json"
    if journal.exists() or journal.is_symlink():
        if json.loads(protected_bytes(journal, 0o600)) != {
            "previous": old, "candidate": candidate, "forward_epoch": ticket["epoch"],
        }:
            raise ValueError("a different or unresolved transaction owns recovery")
    elif digest(protected_bytes(root / ".inspectra-release-state/releases.json", 0o600)) != ticket["checkpoint_sha256"]:
        raise ValueError("destination checkpoint does not match the approved source copy")
    allowed = {"inspectra-task2-2-backend-1": candidate["backend"],
               "inspectra-task2-2-caddy-1": candidate["caddy"]}
    management = root / "state/management"
    for container in command("/usr/bin/docker", "ps", "-aq").splitlines():
        info, = json.loads(command("/usr/bin/docker", "inspect", container))
        name = info["Name"].lstrip("/")
        if name in allowed:
            if not journal.exists() or info["Config"]["Image"] != allowed[name]:
                raise ValueError("an unapproved app container exists in the recovery destination")
            continue
        if info["State"]["Running"]:
            for mount in info["Mounts"]:
                source = Path(mount["Source"]).resolve()
                if mount["RW"] and (source.is_relative_to(management) or management.is_relative_to(source)):
                    raise ValueError("an unrelated container can write recovery management storage")
    return ticket["epoch"], old


if __name__ == "__main__":
    try:
        epoch, old = preflight(Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
        print(epoch, old["backend"], old["caddy"], sep="\n")
    except Exception as exc:
        print(f"Forward recovery preflight refused ({type(exc).__name__}).", file=sys.stderr)
        raise SystemExit(78)
