"""Read-only Nitro custody and independent helper approval preflight."""
from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import time

if __package__:
    from . import inspectra_deploy
    from .release_state import atomic_json, forward_progress, pair
else:
    import inspectra_deploy
    from release_state import atomic_json, forward_progress, pair

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/mvtec_system"))
from recovery_approval import (SCOPE_FIELDS, SOURCE_EVIDENCE, approval_digest, assert_not_revoked, digest, parse,
                               protected_bytes, protected_dir, validate_approval, validate_renewal, verify_approval)


EVIDENCE = Path("/etc/inspectra/recovery-evidence")
AUTHORITY = Path("/etc/inspectra/recovery-authority")


def command(*args: str) -> str:
    return subprocess.run(args, capture_output=True, text=True, timeout=8, check=True).stdout.strip()


def verify_source_evidence(approval: dict) -> None:
    for name, assertions in SOURCE_EVIDENCE.items():
        report = protected_bytes(EVIDENCE / f"{name}.json", 0o600)
        entry = approval["reports"][name]
        if digest(report) != entry["sha256"]:
            raise ValueError("approved source evidence changed")
        scope = parse(report)
        if (any(scope.get(field) != approval[field] for field in (*SCOPE_FIELDS, "review_id", "boot_id"))
                or type(scope.get("observed_at")) is not int
                or scope["observed_at"] != entry["observed_at"]
                or any(scope.get(assertion) is not True for assertion in assertions)):
            raise ValueError("source evidence describes a different or unfenced recovery")


def boot_id() -> str:
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def check_host(root: Path, authority: dict) -> None:
    if os.geteuid() != 0 or root != Path("/mnt/inspectra"):
        raise ValueError("recovery requires the approved root and mounted data path")
    if authority["destination_instance"] != Path("/sys/devices/virtual/dmi/id/board_asset_tag").read_text().strip():
        raise ValueError("recovery authority belongs to another host")
    device = command("/usr/bin/findmnt", "--mountpoint", str(root), "-nro", "SOURCE")
    serials = command("/usr/bin/lsblk", "-sno", "SERIAL", device).splitlines()
    if set(s.strip().replace("-", "") for s in serials if s.strip()) != {authority["destination_volume"].replace("-", "")}:
        raise ValueError("mounted Nitro device is not the approved recovery volume")


def storage_ids(root: Path, scope: dict) -> dict:
    namespace = scope["destination"]
    if not isinstance(namespace, str) or not namespace or len(namespace) > 64 or not all(
            char in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for char in namespace):
        raise ValueError("destination namespace is invalid")
    database = root / "state/management/jobs.sqlite"
    worker = root / "state/management/workers" / namespace
    identities = {}
    for key, path, expected in (("database_identity", database, stat.S_ISREG),
                                ("worker_identity", worker, stat.S_ISDIR)):
        info = path.lstat()
        if path.resolve(strict=True) != path or not expected(info.st_mode) or info.st_dev != root.stat().st_dev:
            raise ValueError("recovery storage is redirected or off the mounted volume")
        identities[key] = [info.st_dev, info.st_ino]
    return identities


def issue(root: Path) -> None:
    protected_dir(EVIDENCE, 0o700)
    protected_dir(AUTHORITY, 0o755)
    assert_not_revoked(AUTHORITY)
    approval = parse(protected_bytes(EVIDENCE / "fence-approval.json", 0o600))
    scope = parse(protected_bytes(EVIDENCE / "scope.json", 0o600))
    scope |= {"boot_id": boot_id(),
              "checkpoint_sha256": digest(protected_bytes(EVIDENCE / "source-checkpoint.json", 0o600))}
    validate_approval(approval, scope, now=int(time.time()), boot_id=scope["boot_id"])
    check_host(root, scope)
    identities = storage_ids(root, scope)
    verify_source_evidence(approval)
    saved = AUTHORITY / "authorization.json"
    if os.path.lexists(saved):
        previous = parse(protected_bytes(saved, 0o444))["approval"]
        validate_renewal(previous, approval)
    assert_not_revoked(AUTHORITY)
    ticket = {name: scope[name] for name in (*SCOPE_FIELDS, "checkpoint_sha256", "boot_id")} | identities | {
        "schema": "inspectra-production-recovery-v1", "issued_at": approval["reviewed_at"],
        "expires_at": approval["valid_until"], "approval_sha256": approval_digest(approval),
    }
    atomic_json(saved, {"approval": approval, "ticket": ticket}, mode=0o444)


def preflight(root: Path, backend: str, caddy: str, revision: str, readiness: str) -> tuple[str, dict, str]:
    protected_dir(EVIDENCE, 0o700)
    candidate = pair([backend, caddy])
    inspectra_deploy.validate([revision, backend.rsplit(":", 1)[-1], caddy.rsplit(":", 1)[-1]])
    helper = Path(__file__).resolve().parent / "systemd/inspectra_safe_stop.py"
    approval = json.loads(protected_bytes(EVIDENCE / "helper-approval.json", 0o600))
    helper_hash = digest(helper.read_bytes())
    if (helper_hash != inspectra_deploy.QUALIFICATION_HELPER_SHA256
            or approval != {"source_revision": revision, "helper_sha256": helper_hash,
                            "readiness_origin": readiness}):
        raise ValueError("replacement helper has no independent approval for this revision")
    ticket, approval = verify_approval(AUTHORITY, now=int(time.time()), boot_id=boot_id())
    check_host(root, ticket)
    ids = storage_ids(root, ticket)
    if any(ticket[key] != identity for key, identity in ids.items()):
        raise ValueError("the mounted storage differs from the approved recovery")
    verify_source_evidence(approval)
    original = protected_bytes(EVIDENCE / "source-checkpoint.json", 0o600)
    if digest(original) != ticket["checkpoint_sha256"]:
        raise ValueError("source checkpoint is not the approved recovery copy")
    checkpoint = json.loads(original)["current"]
    old = pair([checkpoint["backend"], checkpoint["caddy"]])
    state = root / ".inspectra-release-state"
    progress = forward_progress(state, old, candidate, ticket["epoch"])
    if progress == "new" and digest(protected_bytes(state / "releases.json", 0o600)) != ticket["checkpoint_sha256"]:
        raise ValueError("destination checkpoint does not match the approved source copy")
    if progress != "committed":
        for unit in ("inspectra-app.service", "inspectra-cloudflared.service"):
            if command("/usr/bin/systemctl", "show", "--property=ActiveState", "--value", unit) not in {"inactive", "failed"}:
                raise ValueError("ordinary startup or connector is active on the recovery destination")
    allowed = {"inspectra-task2-2-backend-1": candidate["backend"],
               "inspectra-task2-2-caddy-1": candidate["caddy"]}
    exclusive = (root / "state", state, AUTHORITY, EVIDENCE)
    for container in command("/usr/bin/docker", "ps", "-aq").splitlines():
        info, = json.loads(command("/usr/bin/docker", "inspect", container))
        name = info["Name"].lstrip("/")
        if name in allowed:
            if progress == "new" or info["Config"]["Image"] != allowed[name]:
                raise ValueError("an unapproved app container exists in the recovery destination")
            continue
        if info["State"]["Running"]:
            for mount in info["Mounts"]:
                source = Path(mount["Source"]).resolve()
                if mount["RW"] and any(source.is_relative_to(path) or path.is_relative_to(source) for path in exclusive):
                    raise ValueError("an unrelated container can write recovery state or authority")
    return ticket["epoch"], old, progress


if __name__ == "__main__":
    try:
        if len(sys.argv) == 3 and sys.argv[1] == "issue":
            import fcntl

            with open("/run/lock/inspectra-release.lock", "a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                issue(Path(sys.argv[2]))
        else:
            epoch, old, progress = preflight(Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
            print(epoch, old["backend"], old["caddy"], progress, sep="\n")
    except Exception as exc:
        print(f"Forward recovery preflight refused ({type(exc).__name__}).", file=sys.stderr)
        raise SystemExit(78)
