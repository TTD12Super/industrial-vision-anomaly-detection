#!/usr/bin/env python3
"""Create, verify, and restore a quiesced Inspectra state archive.

This tool deliberately does not back up frozen model artifacts, DINOv2 caches,
temporary files, or MongoDB. Run it as UID/GID 10001 against the mounted state
directory after the API and all training workers have been stopped.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sqlite3
import stat
import tarfile
import tempfile
from typing import Any


FORMAT_VERSION = 1
VOLUME_MARKER = ".inspectra-storage-uuid"
SQLITE_HEADER = b"SQLite format 3\x00"
SIDECAR_SUFFIXES = ("-wal", "-shm", "-journal")
MIN_FREE_MARGIN = 64 * 1024 * 1024


class BackupError(RuntimeError):
    """The requested backup operation could not be completed safely."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_sqlite(path: Path) -> bool:
    with path.open("rb") as stream:
        return stream.read(len(SQLITE_HEADER)) == SQLITE_HEADER


def _sqlite_check(path: Path) -> None:
    uri = path.resolve().as_uri() + "?mode=ro"
    connection = sqlite3.connect(uri, uri=True, timeout=10.0)
    try:
        result = connection.execute("PRAGMA quick_check").fetchone()
        if result is None or result[0] != "ok":
            raise BackupError(f"SQLite integrity check failed for {path.name}.")
    finally:
        connection.close()


def _sqlite_snapshot(source: Path, destination: Path) -> None:
    source_uri = source.resolve().as_uri() + "?mode=ro"
    source_db = sqlite3.connect(source_uri, uri=True, timeout=10.0)
    target_db = sqlite3.connect(destination, timeout=10.0)
    try:
        source_db.backup(target_db, pages=256, sleep=0.05)
        result = target_db.execute("PRAGMA quick_check").fetchone()
        if result is None or result[0] != "ok":
            raise BackupError(f"SQLite snapshot integrity check failed for {source.name}.")
    finally:
        target_db.close()
        source_db.close()
    shutil.copystat(source, destination, follow_symlinks=False)


def _safe_relative(path: Path, root: Path) -> str:
    relative = path.relative_to(root).as_posix()
    parsed = PurePosixPath(relative)
    if parsed.is_absolute() or ".." in parsed.parts or "\\" in relative:
        raise BackupError("State tree contains an unsafe relative path.")
    return relative


def _walk_state(source: Path):
    for current, dirs, files in os.walk(source, topdown=True, followlinks=False):
        current_path = Path(current)
        dirs.sort()
        files.sort()
        for name in dirs:
            path = current_path / name
            if path.is_symlink():
                raise BackupError("Symlinks in persistent state are not supported by this backup tool.")
        for name in files:
            path = current_path / name
            if path.is_symlink() or not path.is_file():
                raise BackupError("Non-regular files in persistent state are not supported.")
            if name == VOLUME_MARKER or name.endswith(SIDECAR_SUFFIXES):
                continue
            yield path


def _state_size(source: Path) -> int:
    return sum(path.stat().st_size for path in _walk_state(source))


def _manifest_for(staged_state: Path, original_source: Path) -> dict[str, Any]:
    entries = []
    for path in sorted(staged_state.rglob("*")):
        if not path.is_file():
            continue
        relative = _safe_relative(path, staged_state)
        info = path.stat()
        entries.append({
            "path": relative,
            "size": info.st_size,
            "sha256": _sha256(path),
            "mode": stat.S_IMODE(info.st_mode),
        })
    return {
        "format_version": FORMAT_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_label": original_source.name,
        "files": entries,
    }


def backup_state(source: Path, archive: Path, *, confirm_quiesced: bool) -> dict[str, Any]:
    if not confirm_quiesced:
        raise BackupError("Backup requires --confirm-quiesced after API and training workers are stopped.")
    source = source.resolve(strict=True)
    archive = archive.resolve(strict=False)
    if not source.is_dir() or source.is_symlink():
        raise BackupError("State source must be an existing non-symlink directory.")
    if archive.exists():
        raise BackupError("Refusing to overwrite an existing backup archive.")
    if not archive.parent.is_dir():
        raise BackupError("Backup destination directory must already exist.")
    try:
        archive.relative_to(source)
    except ValueError:
        pass
    else:
        raise BackupError("Backup archive must be outside the state source tree.")

    source_bytes = _state_size(source)
    free_bytes = shutil.disk_usage(archive.parent).free
    if free_bytes < source_bytes * 2 + MIN_FREE_MARGIN:
        raise BackupError("Insufficient destination space for staging plus the archive; no backup was started.")

    with tempfile.TemporaryDirectory(prefix="inspectra-backup-", dir=archive.parent) as temporary:
        stage_root = Path(temporary)
        staged_state = stage_root / "state"
        staged_state.mkdir()
        for original in _walk_state(source):
            relative = _safe_relative(original, source)
            destination = staged_state / Path(relative)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if _is_sqlite(original):
                _sqlite_snapshot(original, destination)
            else:
                shutil.copy2(original, destination, follow_symlinks=False)
        manifest = _manifest_for(staged_state, source)
        manifest_path = stage_root / "backup-manifest.json"
        manifest_path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        created_archive = False
        try:
            output = tarfile.open(archive, mode="x:gz", compresslevel=6)
            created_archive = True
            with output:
                output.add(manifest_path, arcname="backup-manifest.json", recursive=False)
                for path in sorted(staged_state.rglob("*")):
                    if path.is_file():
                        output.add(path, arcname="state/" + _safe_relative(path, staged_state), recursive=False)
        except Exception:
            if created_archive:
                archive.unlink(missing_ok=True)
            raise

    verified = verify_archive(archive)
    return {"archive": str(archive), "files": verified["files"], "bytes": verified["bytes"],
            "sha256": _sha256(archive), "format_version": FORMAT_VERSION}


def _load_and_validate_manifest(tar: tarfile.TarFile) -> tuple[dict[str, Any], dict[str, tarfile.TarInfo]]:
    members: dict[str, tarfile.TarInfo] = {}
    for member in tar.getmembers():
        parsed = PurePosixPath(member.name)
        if parsed.is_absolute() or ".." in parsed.parts or "\\" in member.name:
            raise BackupError("Archive contains an unsafe member path.")
        if not member.isfile() or member.issym() or member.islnk():
            raise BackupError("Archive contains a non-regular member.")
        if member.name in members:
            raise BackupError("Archive contains duplicate member names.")
        members[member.name] = member
    manifest_info = members.get("backup-manifest.json")
    if manifest_info is None:
        raise BackupError("Backup manifest is missing.")
    stream = tar.extractfile(manifest_info)
    if stream is None:
        raise BackupError("Backup manifest cannot be read.")
    try:
        manifest = json.loads(stream.read().decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise BackupError("Backup manifest is invalid.") from exc
    if not isinstance(manifest, dict) or manifest.get("format_version") != FORMAT_VERSION:
        raise BackupError("Unsupported backup format version.")
    entries = manifest.get("files")
    if not isinstance(entries, list):
        raise BackupError("Backup file inventory is invalid.")
    expected_names = {"backup-manifest.json"}
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise BackupError("Backup file entry is invalid.")
        relative = PurePosixPath(entry["path"])
        if relative.is_absolute() or ".." in relative.parts or "\\" in entry["path"]:
            raise BackupError("Manifest contains an unsafe file path.")
        expected_names.add("state/" + relative.as_posix())
    if set(members) != expected_names:
        raise BackupError("Archive members do not match the manifest inventory.")
    return manifest, members


def verify_archive(archive: Path) -> dict[str, Any]:
    archive = archive.resolve(strict=True)
    with tarfile.open(archive, mode="r:gz") as source:
        manifest, members = _load_and_validate_manifest(source)
        total_bytes = 0
        for entry in manifest["files"]:
            member = members["state/" + entry["path"]]
            stream = source.extractfile(member)
            if stream is None:
                raise BackupError("A payload file cannot be read.")
            digest = hashlib.sha256()
            size = 0
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                size += len(block)
                digest.update(block)
            if size != entry.get("size") or digest.hexdigest() != entry.get("sha256"):
                raise BackupError(f"Backup integrity check failed for {entry['path']}.")
            total_bytes += size
    return {"archive": str(archive), "files": len(manifest["files"]), "bytes": total_bytes,
            "created_at_utc": manifest.get("created_at_utc"), "format_version": FORMAT_VERSION}


def restore_state(archive: Path, destination: Path) -> dict[str, Any]:
    archive = archive.resolve(strict=True)
    destination = destination.resolve(strict=False)
    if destination.exists():
        raise BackupError("Restore destination must not exist; refusing to overwrite state.")
    if not destination.parent.is_dir():
        raise BackupError("Restore parent directory must already exist.")
    if shutil.disk_usage(destination.parent).free < archive.stat().st_size + MIN_FREE_MARGIN:
        raise BackupError("Insufficient free space at restore destination.")

    with tarfile.open(archive, mode="r:gz") as source:
        manifest, members = _load_and_validate_manifest(source)
        total_bytes = sum(int(entry["size"]) for entry in manifest["files"])
        if shutil.disk_usage(destination.parent).free < total_bytes + MIN_FREE_MARGIN:
            raise BackupError("Insufficient space for expanded restore state.")
        with tempfile.TemporaryDirectory(prefix="inspectra-restore-", dir=destination.parent) as temporary:
            staged_state = Path(temporary) / "state"
            staged_state.mkdir()
            for entry in manifest["files"]:
                relative = PurePosixPath(entry["path"])
                output = staged_state.joinpath(*relative.parts)
                output.parent.mkdir(parents=True, exist_ok=True)
                member = members["state/" + entry["path"]]
                stream = source.extractfile(member)
                if stream is None:
                    raise BackupError("A payload file cannot be restored.")
                digest = hashlib.sha256()
                size = 0
                with output.open("xb") as target:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        target.write(block)
                        digest.update(block)
                        size += len(block)
                if size != entry["size"] or digest.hexdigest() != entry["sha256"]:
                    raise BackupError(f"Restored file did not verify: {entry['path']}.")
                os.chmod(output, int(entry.get("mode", 0o640)) & 0o777)
            for path in staged_state.rglob("*"):
                if path.is_file() and _is_sqlite(path):
                    _sqlite_check(path)
            os.replace(staged_state, destination)
    return {"destination": str(destination), "files": len(manifest["files"]), "bytes": total_bytes,
            "format_version": FORMAT_VERSION}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="operation", required=True)
    backup_parser = subparsers.add_parser("backup", help="create an offline state backup")
    backup_parser.add_argument("--source", type=Path, required=True)
    backup_parser.add_argument("--archive", type=Path, required=True)
    backup_parser.add_argument("--confirm-quiesced", action="store_true",
                               help="assert the API and every training worker are stopped")
    verify_parser = subparsers.add_parser("verify", help="verify a backup archive and every payload hash")
    verify_parser.add_argument("--archive", type=Path, required=True)
    restore_parser = subparsers.add_parser("restore", help="restore to a new, empty path")
    restore_parser.add_argument("--archive", type=Path, required=True)
    restore_parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.operation == "backup":
            result = backup_state(args.source, args.archive, confirm_quiesced=args.confirm_quiesced)
        elif args.operation == "verify":
            result = verify_archive(args.archive)
        else:
            result = restore_state(args.archive, args.destination)
    except (BackupError, OSError, sqlite3.Error, tarfile.TarError) as exc:
        parser.exit(2, f"Backup operation failed: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
