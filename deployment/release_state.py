"""Durable release transaction markers. Called while holding the host release lock."""
from __future__ import annotations

from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from zoneinfo import ZoneInfo


def pair(values: list[str]) -> dict[str, str]:
    if len(values) != 2:
        raise ValueError("a complete image pair is required")
    for name, value in zip(("backend", "caddy"), values):
        if not re.fullmatch(rf"ghcr\.io/ttd12super/inspectra-{name}@sha256:[a-f0-9]{{64}}", value):
            raise ValueError("invalid image reference")
    return dict(zip(("backend", "caddy"), values))


def sync_dir(root: Path) -> None:
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json(path: Path, data: dict, *, mode: int = 0o600) -> None:
    fd, name = tempfile.mkstemp(prefix=".release-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            if mode != 0o600:
                os.fchmod(stream.fileno(), mode)
            json.dump(data, stream, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        sync_dir(path.parent)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def read(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError("release state is unavailable")
    return json.loads(path.read_text(encoding="utf-8"))


def forward_record(old: dict, candidate: dict, epoch: str) -> dict:
    if not re.fullmatch(r"[a-f0-9]{64}", epoch):
        raise ValueError("an approved recovery epoch is required")
    return {"previous": old, "candidate": candidate, "forward_epoch": epoch}


def forward_checkpoint(record: dict) -> dict:
    return {"current": record["candidate"], "previous": None}


def forward_progress(root: Path, old: dict, candidate: dict, epoch: str) -> str:
    tx = forward_record(old, candidate, epoch)
    checkpoint = read(root / "releases.json")
    journal, receipt = root / "transaction.json", root / "forward-commit.json"
    if os.path.lexists(journal) and read(journal) != tx:
        raise ValueError("a different transaction owns recovery")
    if os.path.lexists(receipt):
        if read(receipt) != tx or checkpoint != forward_checkpoint(tx):
            raise ValueError("forward commit conflicts with the approved recovery")
        return "committed"
    if os.path.lexists(journal):
        if checkpoint.get("current") != old and checkpoint != forward_checkpoint(tx):
            raise ValueError("staged checkpoint differs from the approved recovery")
        return "pending"
    if checkpoint.get("current") != old:
        raise ValueError("source checkpoint changed")
    return "new"


def forward_command(action: str, root: Path, args: list[str]) -> None:
    old, candidate = pair(args[:2]), pair(args[2:4])
    if len(args) != 5:
        raise ValueError("exact forward recovery arguments are required")
    epoch = args[4]
    record = forward_record(old, candidate, epoch)
    phase = forward_progress(root, old, candidate, epoch)
    journal = root / "transaction.json"
    if action == "begin-forward":
        if phase == "new":
            atomic_json(journal, record)
        else:
            sync_dir(root)
        return
    if phase == "new":
        raise ValueError("forward recovery has no journal")
    if phase == "pending":
        atomic_json(root / "releases.json", forward_checkpoint(record))
        atomic_json(root / "forward-commit.json", record)
    else:
        # Reconfirm fsync if the prior process died after replacing the receipt.
        sync_dir(root)
    if os.path.lexists(journal):
        journal.unlink()
    sync_dir(root)


def main(args: list[str]) -> None:
    action = args[0]
    if action == "window":
        now = datetime.now(ZoneInfo("Asia/Ho_Chi_Minh"))
        close = now.replace(hour=20, minute=0, second=0, microsecond=0)
        if now.hour < 8 or now + timedelta(seconds=2700) > close:
            raise ValueError("deployment requires 45 minutes remaining in the operating window")
        return
    root = Path(args[1])
    checkpoint, journal = root / "releases.json", root / "transaction.json"
    if action in {"begin-forward", "commit-forward"}:
        forward_command(action, root, args[2:])
        return
    if action == "clear":
        if journal.exists() or journal.is_symlink():
            raise ValueError("unresolved release transaction requires operator reconciliation")
    elif action == "begin":
        old, new = pair(args[2:4]), pair(args[4:6])
        tx = {"previous": old, "candidate": new}
        if read(checkpoint).get("current") != old or journal.exists() or journal.is_symlink():
            raise ValueError("release state changed or a transaction already exists")
        fd = os.open(journal, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(tx, stream, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        sync_dir(root)
    elif action == "write":
        tx = read(journal)
        if "forward_epoch" in tx:
            raise ValueError("release transaction mode conflicts with the write")
        next_state = {"current": tx["candidate"], "previous": tx["previous"]}
        if read(checkpoint).get("current") != tx["previous"]:
            raise ValueError("checkpoint changed during release")
        atomic_json(checkpoint, next_state)
        if read(checkpoint) != next_state:
            raise ValueError("checkpoint readback failed")
    elif action == "finish":
        tx = read(journal)
        if "forward_epoch" in tx or read(checkpoint).get("current") not in (tx["previous"], tx["candidate"]):
            raise ValueError("checkpoint does not match transaction")
        journal.unlink()
        sync_dir(root)
    else:
        raise ValueError("unknown release state action")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (IndexError, KeyError, TypeError, ValueError, OSError):
        print("Inspectra release state check failed. Preserve state and reconcile under the release lock.", file=sys.stderr)
        raise SystemExit(1)
