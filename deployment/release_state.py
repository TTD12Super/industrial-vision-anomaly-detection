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
        if now.hour < 8 or now + timedelta(seconds=2100) > close:
            raise ValueError("deployment requires 35 minutes remaining in the operating window")
        return
    root = Path(args[1])
    checkpoint, journal = root / "releases.json", root / "transaction.json"
    if action == "clear":
        if journal.exists() or journal.is_symlink():
            raise ValueError("unresolved release transaction requires operator reconciliation")
    elif action == "begin":
        old, new = pair(args[2:4]), pair(args[4:6])
        if read(checkpoint).get("current") != old or journal.exists() or journal.is_symlink():
            raise ValueError("release state changed or a transaction already exists")
        fd = os.open(journal, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump({"previous": old, "candidate": new}, stream, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        sync_dir(root)
    elif action == "write":
        tx = read(journal)
        if read(checkpoint).get("current") != tx["previous"]:
            raise ValueError("checkpoint changed during release")
        atomic_json(checkpoint, {"current": tx["candidate"], "previous": tx["previous"]})
        if read(checkpoint) != {"current": tx["candidate"], "previous": tx["previous"]}:
            raise ValueError("checkpoint readback failed")
    elif action == "finish":
        tx = read(journal)
        if read(checkpoint).get("current") not in (tx["previous"], tx["candidate"]):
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
