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


def atomic_json(path: Path, data: dict) -> None:
    fd, name = tempfile.mkstemp(prefix=".release-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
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
    if action == "clear":
        if journal.exists() or journal.is_symlink():
            raise ValueError("unresolved release transaction requires operator reconciliation")
    elif action in {"begin", "begin-forward"}:
        old, new = pair(args[2:4]), pair(args[4:6])
        if action == "begin-forward":
            if len(args) != 7 or not re.fullmatch(r"[a-f0-9]{64}", args[6]):
                raise ValueError("an approved recovery epoch is required")
            tx = {"previous": old, "candidate": new, "forward_epoch": args[6]}
            if journal.exists():
                if read(journal) != tx or read(checkpoint).get("current") not in (old, new):
                    raise ValueError("forward recovery journal conflicts with the approved pair")
                sync_dir(root)
                return
        else:
            tx = {"previous": old, "candidate": new}
        if read(checkpoint).get("current") != old or journal.exists() or journal.is_symlink():
            raise ValueError("release state changed or a transaction already exists")
        if action == "begin-forward":
            atomic_json(journal, tx)
            return
        fd = os.open(journal, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(tx, stream, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        sync_dir(root)
    elif action in {"write", "write-forward"}:
        tx = read(journal)
        forward = "forward_epoch" in tx
        if forward != (action == "write-forward"):
            raise ValueError("release transaction mode conflicts with the write")
        next_state = {"current": tx["candidate"], "previous": None if forward else tx["previous"]}
        if forward and read(checkpoint) == next_state:
            sync_dir(root)
            return
        if read(checkpoint).get("current") != tx["previous"]:
            raise ValueError("checkpoint changed during release")
        atomic_json(checkpoint, next_state)
        if read(checkpoint) != next_state:
            raise ValueError("checkpoint readback failed")
    elif action == "finish":
        tx = read(journal)
        allowed = (tx["candidate"],) if "forward_epoch" in tx else (tx["previous"], tx["candidate"])
        if read(checkpoint).get("current") not in allowed:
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
