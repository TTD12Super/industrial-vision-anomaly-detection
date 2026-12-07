"""Bounded, local-only import of dataset folders and ZIP archives.

Imports are copied into an isolated staging directory, inventoried, and then
published as a single managed import directory. Import completion does not
imply DatasetSpec validation, training eligibility, or deployment readiness.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import errno
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import stat
import threading
import unicodedata
import uuid
import zipfile
from typing import Any, Literal

from .dataset_spec import (
    DATASET_SPEC_SCHEMA,
    DatasetProfile,
    _component_collision_key,
    _is_reparse_or_link,
    resolve_dataset_root,
    validate_category_name,
    validate_dataset,
)
from ..portable_fs import atomic_rename_noreplace

IMPORT_SCHEMA = "inspectra-dataset-import-v1"
_BLOCK = 1024 * 1024
_ALLOWED_COMPRESSION = {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}
_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


class DatasetImportError(Exception):
    """Safe, structured import failure; messages never include local roots."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message}


@dataclass(frozen=True)
class DatasetImportLimits:
    max_input_bytes: int = 20 * 1024**3
    max_entries: int = 100_000
    max_files: int = 80_000
    max_single_file_bytes: int = 8 * 1024**3
    max_total_bytes: int = 50 * 1024**3
    max_compression_ratio: float = 200.0
    max_path_length: int = 240
    max_directory_depth: int = 32
    min_free_bytes: int = 2 * 1024**3
    copy_chunk_bytes: int = _BLOCK

    def __post_init__(self) -> None:
        integer_fields = (
            "max_input_bytes", "max_entries", "max_files", "max_single_file_bytes",
            "max_total_bytes", "max_path_length", "max_directory_depth",
            "min_free_bytes", "copy_chunk_bytes",
        )
        for name in integer_fields:
            value = getattr(self, name)
            if type(value) is not int or value < (1 if name != "min_free_bytes" else 0):
                raise ValueError(f"{name} must be a valid positive integer.")
        if self.max_entries > 1_000_000 or self.max_files > 1_000_000:
            raise ValueError("Entry and file count limits cannot exceed one million.")
        if self.copy_chunk_bytes > 16 * 1024 * 1024:
            raise ValueError("copy_chunk_bytes cannot exceed 16 MiB.")
        if (isinstance(self.max_compression_ratio, bool)
                or not isinstance(self.max_compression_ratio, (int, float))
                or not math.isfinite(self.max_compression_ratio)
                or self.max_compression_ratio < 1):
            raise ValueError("max_compression_ratio must be at least 1.")


@dataclass(frozen=True)
class DatasetImportRequest:
    source: Path
    source_type: Literal["folder", "zip"]
    managed_root: Path
    profile: DatasetProfile
    display_name: str | None = None
    selected_relative_root: str | None = None
    limits: DatasetImportLimits = DatasetImportLimits()


@dataclass(frozen=True)
class DatasetImportFile:
    relative_path: str
    size_bytes: int
    sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {"relative_path": self.relative_path, "size_bytes": self.size_bytes, "sha256": self.sha256}


@dataclass(frozen=True)
class DatasetImportManifest:
    schema_version: str
    dataset_spec_schema: str
    import_id: str
    import_status: Literal["completed"]
    source_type: Literal["folder", "zip"]
    display_name: str
    profile: DatasetProfile
    created_at_utc: str
    selected_relative_root: str | None
    limits: DatasetImportLimits
    file_count: int
    total_bytes: int
    files: tuple[DatasetImportFile, ...]
    import_content_fingerprint: str
    fingerprint_scope: str
    source_archive_sha256: str | None
    source_archive_size_bytes: int | None
    root_discovery: dict[str, Any]
    full_content_validation: Literal["not_run"]
    training_eligibility: Literal["not_established"]
    evaluation_eligibility: Literal["not_established"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "dataset_spec_schema": self.dataset_spec_schema,
            "import_id": self.import_id,
            "import_status": self.import_status,
            "source_type": self.source_type,
            "display_name": self.display_name,
            "profile": self.profile,
            "created_at_utc": self.created_at_utc,
            "selected_relative_root": self.selected_relative_root,
            "limits": asdict(self.limits),
            "file_count": self.file_count,
            "total_bytes": self.total_bytes,
            "files": [row.to_dict() for row in self.files],
            "import_content_fingerprint": self.import_content_fingerprint,
            "fingerprint_scope": self.fingerprint_scope,
            "source_archive_sha256": self.source_archive_sha256,
            "source_archive_size_bytes": self.source_archive_size_bytes,
            "root_discovery": self.root_discovery,
            "full_content_validation": self.full_content_validation,
            "training_eligibility": self.training_eligibility,
            "evaluation_eligibility": self.evaluation_eligibility,
        }


@dataclass(frozen=True)
class DatasetImportResult:
    status: Literal["completed"]
    import_id: str
    import_root: Path
    dataset_root: Path | None
    manifest: DatasetImportManifest
    root_discovery: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "import_id": self.import_id,
            "import_location_relative_to_managed_root": f"imports/{self.import_id}",
            "dataset_root_relative_to_import": (
                "content" if self.dataset_root == self.import_root / "content" else
                f"content/{self.dataset_root.relative_to(self.import_root / 'content').as_posix()}"
                if self.dataset_root is not None else None
            ),
            "manifest": self.manifest.to_dict(),
            "root_discovery": self.root_discovery,
        }


def _safe_relpath(value: str, *, limits: DatasetImportLimits) -> tuple[str, ...]:
    if not isinstance(value, str) or not value or "\x00" in value or "\\" in value:
        raise DatasetImportError("UNSAFE_ARCHIVE_PATH", "Archive entry has an invalid path.")
    if len(value) > limits.max_path_length or value.startswith("/") or value.startswith("//"):
        raise DatasetImportError("UNSAFE_ARCHIVE_PATH", "Archive entry path is absolute or too long.")
    win = PureWindowsPath(value)
    if win.drive or win.is_absolute():
        raise DatasetImportError("UNSAFE_ARCHIVE_PATH", "Archive entry path is absolute or drive-qualified.")
    normalized = value[:-1] if value.endswith("/") else value
    parts = normalized.split("/")
    if not normalized or len(parts) > limits.max_directory_depth + 1:
        raise DatasetImportError("UNSAFE_ARCHIVE_PATH", "Archive entry path is empty or too deep.")
    for part in parts:
        if (part in {"", ".", ".."} or part.endswith((".", " ")) or ":" in part
                or any(ord(ch) < 32 or ord(ch) == 127 for ch in part)
                or any(ch in '<>"|?*' for ch in part)
                or unicodedata.normalize("NFC", part) != part
                or part.split(".", 1)[0].upper() in _RESERVED):
            raise DatasetImportError("UNSAFE_ARCHIVE_PATH", "Archive entry contains an unsafe path component.")
    return tuple(parts)


def _hash_stream(source: Any, target: Any | None = None, *, limit: int | None = None,
                 chunk_size: int = _BLOCK) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    while True:
        block = source.read(chunk_size)
        if not block:
            break
        total += len(block)
        if limit is not None and total > limit:
            raise DatasetImportError("RESOURCE_LIMIT_EXCEEDED", "Observed input exceeds the configured byte limit.")
        digest.update(block)
        if target is not None:
            target.write(block)
    return digest.hexdigest(), total


def _path_chain_has_redirect(path: Path) -> bool:
    absolute = Path(os.path.abspath(path))
    current = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        current = current / part
        if current.exists() or current.is_symlink():
            if _is_reparse_or_link(current):
                return True
    return False


def _inventory_files(content_root: Path, limits: DatasetImportLimits) -> tuple[list[dict[str, Any]], str, int]:
    records: list[dict[str, Any]] = []
    total = 0
    for path in sorted(content_root.rglob("*"), key=lambda p: p.relative_to(content_root).as_posix()):
        if _is_reparse_or_link(path):
            raise DatasetImportError("UNSAFE_FILESYSTEM_ENTRY", "Imported content contains a link or reparse point.")
        if path.is_dir():
            continue
        if not path.is_file():
            raise DatasetImportError("UNSAFE_FILESYSTEM_ENTRY", "Imported content contains a special filesystem entry.")
        relative = path.relative_to(content_root).as_posix()
        _safe_relpath(relative, limits=limits)
        size = path.stat(follow_symlinks=False).st_size
        if size > limits.max_single_file_bytes:
            raise DatasetImportError("RESOURCE_LIMIT_EXCEEDED", "A file exceeds the configured size limit.")
        total += size
        if total > limits.max_total_bytes or len(records) + 1 > limits.max_files:
            raise DatasetImportError("RESOURCE_LIMIT_EXCEEDED", "Imported content exceeds an aggregate limit.")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(_BLOCK), b""):
                digest.update(block)
        if path.stat(follow_symlinks=False).st_size != size:
            raise DatasetImportError("STAGED_CONTENT_CHANGED", "Staged content changed during verification.")
        records.append({"relative_path": relative, "size_bytes": size, "sha256": digest.hexdigest()})
    h = hashlib.sha256()
    for row in records:
        h.update(row["relative_path"].encode("utf-8"))
        h.update(b"\0")
        h.update(str(row["size_bytes"]).encode("ascii"))
        h.update(b"\0")
        h.update(row["sha256"].encode("ascii"))
        h.update(b"\n")
    return records, h.hexdigest(), total


def _scan_folder(source: Path, limits: DatasetImportLimits) -> list[tuple[str, Path, os.stat_result]]:
    records: list[tuple[str, Path, os.stat_result]] = []
    stack = [(source, 0)]
    seen_keys: set[str] = set()
    entries = 0
    while stack:
        directory, depth = stack.pop()
        if _is_reparse_or_link(directory):
            raise DatasetImportError("UNSAFE_FILESYSTEM_ENTRY", "Source contains a link or reparse point.")
        try:
            children = sorted(os.scandir(directory), key=lambda e: e.name)
        except OSError as exc:
            raise DatasetImportError("SOURCE_READ_FAILED", "Source directory could not be read.") from exc
        local_keys: set[str] = set()
        for entry in children:
            entries += 1
            if entries > limits.max_entries:
                raise DatasetImportError("RESOURCE_LIMIT_EXCEEDED", "Folder source exceeds the configured entry limit.")
            key = _component_collision_key(entry.name)
            if key in local_keys:
                raise DatasetImportError("UNSAFE_SOURCE_PATH", "Source contains case or Unicode-colliding names.")
            local_keys.add(key)
            if entry.name in {".", ".."}:
                raise DatasetImportError("UNSAFE_SOURCE_PATH", "Source contains an unsafe name.")
            rel = (Path(directory).relative_to(source) / entry.name).as_posix()
            _safe_relpath(rel, limits=limits)
            path = Path(entry.path)
            if _is_reparse_or_link(path):
                raise DatasetImportError("UNSAFE_FILESYSTEM_ENTRY", "Source contains a link or reparse point.")
            try:
                info = path.lstat()
                if stat.S_ISDIR(info.st_mode):
                    if depth + 1 > limits.max_directory_depth:
                        raise DatasetImportError("RESOURCE_LIMIT_EXCEEDED", "Folder source exceeds the configured depth limit.")
                    stack.append((path, depth + 1))
                elif stat.S_ISREG(info.st_mode):
                    if info.st_size > limits.max_single_file_bytes:
                        raise DatasetImportError("RESOURCE_LIMIT_EXCEEDED", "A source file exceeds the configured size limit.")
                    records.append((rel, path, info))
                else:
                    raise DatasetImportError("UNSAFE_FILESYSTEM_ENTRY", "Source contains a special filesystem entry.")
            except OSError as exc:
                raise DatasetImportError("SOURCE_READ_FAILED", "Source entry metadata could not be read.") from exc
    records.sort(key=lambda row: row[0])
    if len(records) > limits.max_files or sum(item[2].st_size for item in records) > limits.max_total_bytes:
        raise DatasetImportError("RESOURCE_LIMIT_EXCEEDED", "Folder source exceeds a file-count or total-byte limit.")
    return records


def _copy_folder(source: Path, content_root: Path, limits: DatasetImportLimits) -> tuple[list[dict[str, Any]], str, int]:
    before = _scan_folder(source, limits)
    expected_total = sum(item[2].st_size for item in before)
    if shutil.disk_usage(content_root).free < expected_total + limits.min_free_bytes:
        raise DatasetImportError("INSUFFICIENT_STORAGE", "Available storage is below the folder import requirement.")
    copied: list[dict[str, Any]] = []
    total = 0
    for relative, path, initial in before:
        destination = content_root.joinpath(*PureWindowsPath(relative).parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        count = 0
        try:
            if _path_chain_has_redirect(path) or _is_reparse_or_link(path):
                raise DatasetImportError("UNSAFE_FILESYSTEM_ENTRY", "Source path became redirected during import.")
            with path.open("rb") as src, destination.open("xb") as dst:
                while True:
                    block = src.read(limits.copy_chunk_bytes)
                    if not block:
                        break
                    count += len(block)
                    total += len(block)
                    if count > limits.max_single_file_bytes or total > limits.max_total_bytes:
                        raise DatasetImportError("RESOURCE_LIMIT_EXCEEDED", "Observed folder bytes exceed configured limits.")
                    digest.update(block)
                    dst.write(block)
            after = path.stat(follow_symlinks=False)
        except DatasetImportError:
            raise
        except OSError as exc:
            raise DatasetImportError("COPY_FAILED", "A source file could not be copied.") from exc
        identity_before = (initial.st_dev, initial.st_ino, initial.st_size, initial.st_mtime_ns)
        identity_after = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
        if identity_before != identity_after or count != initial.st_size:
            raise DatasetImportError("SOURCE_CHANGED_DURING_IMPORT", "A source file changed during import.")
        copied.append({"relative_path": relative, "size_bytes": count, "sha256": digest.hexdigest()})
    after_tree = _scan_folder(source, limits)
    if [(p, i.st_size, i.st_mtime_ns, i.st_ino) for p, _, i in before] != [(p, i.st_size, i.st_mtime_ns, i.st_ino) for p, _, i in after_tree]:
        raise DatasetImportError("SOURCE_CHANGED_DURING_IMPORT", "The source inventory changed during import.")
    for (relative, path, snapshot), copied_row in zip(after_tree, copied, strict=True):
        if _path_chain_has_redirect(path) or _is_reparse_or_link(path):
            raise DatasetImportError("UNSAFE_FILESYSTEM_ENTRY", "Source path became redirected during verification.")
        digest = hashlib.sha256()
        current_before = path.stat(follow_symlinks=False)
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(limits.copy_chunk_bytes), b""):
                digest.update(block)
        current_after = path.stat(follow_symlinks=False)
        identity = lambda value: (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)
        if identity(current_before) != identity(snapshot) or identity(current_after) != identity(snapshot):
            raise DatasetImportError("SOURCE_CHANGED_DURING_IMPORT", "A source file changed during post-copy verification.")
        if digest.hexdigest() != copied_row["sha256"] or copied_row["relative_path"] != relative:
            raise DatasetImportError("SOURCE_CHANGED_DURING_IMPORT", "A source file's content changed during import.")
    fingerprint = _fingerprint_records(copied)
    return copied, fingerprint, total


def _fingerprint_records(records: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for row in sorted(records, key=lambda item: item["relative_path"]):
        digest.update(row["relative_path"].encode("utf-8")); digest.update(b"\0")
        digest.update(str(row["size_bytes"]).encode("ascii")); digest.update(b"\0")
        digest.update(row["sha256"].encode("ascii")); digest.update(b"\n")
    return digest.hexdigest()


def _zip_plan(archive: zipfile.ZipFile, limits: DatasetImportLimits) -> list[tuple[zipfile.ZipInfo, str, bool]]:
    infos = archive.infolist()
    if len(infos) > limits.max_entries:
        raise DatasetImportError("RESOURCE_LIMIT_EXCEEDED", "ZIP archive exceeds the configured entry limit.")
    keys: set[str] = set()
    spellings: dict[str, str] = {}
    files: set[str] = set()
    dirs: set[str] = set()
    declared_total = 0
    file_count = 0
    result = []
    for info in infos:
        # ZipInfo.filename normalizes backslashes and truncates at NUL on read;
        # inspect the preserved original name so dangerous entries are rejected,
        # never silently normalized into an apparently safe destination.
        raw = getattr(info, "orig_filename", info.filename)
        is_dir = info.is_dir()
        parts = _safe_relpath(raw, limits=limits)
        if is_dir and len(parts) > limits.max_directory_depth:
            raise DatasetImportError("RESOURCE_LIMIT_EXCEEDED", "ZIP archive exceeds the configured directory-depth limit.")
        rel = "/".join(parts)
        key = unicodedata.normalize("NFC", rel).casefold()
        if key in keys:
            raise DatasetImportError("DUPLICATE_ARCHIVE_PATH", "ZIP archive contains duplicate or colliding paths.")
        keys.add(key)
        for idx in range(1, len(parts) + 1):
            original_prefix = "/".join(parts[:idx])
            prefix_key = unicodedata.normalize("NFC", original_prefix).casefold()
            previous = spellings.setdefault(prefix_key, original_prefix)
            if previous != original_prefix:
                raise DatasetImportError("DUPLICATE_ARCHIVE_PATH", "ZIP archive contains case or Unicode-colliding paths.")
        for idx in range(1, len(parts)):
            dirs.add("/".join(parts[:idx]).casefold())
        mode = (info.external_attr >> 16) & 0xFFFF
        kind = stat.S_IFMT(mode)
        if kind not in (0, stat.S_IFREG, stat.S_IFDIR):
            raise DatasetImportError("UNSUPPORTED_ARCHIVE_ENTRY", "ZIP contains a symbolic link or special entry.")
        if is_dir and kind == stat.S_IFREG or not is_dir and kind == stat.S_IFDIR:
            raise DatasetImportError("UNSUPPORTED_ARCHIVE_ENTRY", "ZIP entry type conflicts with its filename.")
        if info.flag_bits & 0x1:
            raise DatasetImportError("ENCRYPTED_ARCHIVE_ENTRY", "Encrypted ZIP entries are not supported.")
        if info.compress_type not in _ALLOWED_COMPRESSION:
            raise DatasetImportError("UNSUPPORTED_COMPRESSION", "ZIP compression method is not supported.")
        if info.file_size < 0 or info.compress_size < 0:
            raise DatasetImportError("INVALID_ARCHIVE", "ZIP entry declares an invalid size.")
        if not is_dir:
            file_count += 1
            declared_total += info.file_size
            ratio = info.file_size / max(info.compress_size, 1)
            if info.file_size > limits.max_single_file_bytes or ratio > limits.max_compression_ratio:
                raise DatasetImportError("RESOURCE_LIMIT_EXCEEDED", "ZIP entry exceeds a declared size or compression-ratio limit.")
            files.add(key)
        result.append((info, rel, is_dir))
    if file_count > limits.max_files or declared_total > limits.max_total_bytes:
        raise DatasetImportError("RESOURCE_LIMIT_EXCEEDED", "ZIP archive exceeds an aggregate declared limit.")
    if files & dirs:
        raise DatasetImportError("ARCHIVE_PATH_CONFLICT", "ZIP contains a file/directory path conflict.")
    return result


def _copy_zip(source: Path, content_root: Path, limits: DatasetImportLimits) -> tuple[list[dict[str, Any]], str, int, str]:
    try:
        archive_stat = source.stat(follow_symlinks=False)
        if archive_stat.st_size > limits.max_input_bytes:
            raise DatasetImportError("RESOURCE_LIMIT_EXCEEDED", "ZIP input exceeds the configured archive-size limit.")
        with source.open("rb") as handle:
            source_digest, observed = _hash_stream(handle, limit=limits.max_input_bytes)
        records = []
        total = 0
        with zipfile.ZipFile(source) as archive:
            plan = _zip_plan(archive, limits)
            declared_bytes = sum(info.file_size for info, _, is_dir in plan if not is_dir)
            if shutil.disk_usage(content_root).free < declared_bytes + limits.min_free_bytes:
                raise DatasetImportError("INSUFFICIENT_STORAGE", "Available storage is below the ZIP extraction requirement.")
            for info, relative, is_dir in plan:
                destination = content_root.joinpath(*relative.split("/"))
                if is_dir:
                    destination.mkdir(parents=True, exist_ok=True)
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256()
                size = 0
                try:
                    with archive.open(info, "r") as src, destination.open("xb") as dst:
                        while True:
                            block = src.read(limits.copy_chunk_bytes)
                            if not block:
                                break
                            size += len(block); total += len(block)
                            if size > limits.max_single_file_bytes or total > limits.max_total_bytes:
                                raise DatasetImportError("RESOURCE_LIMIT_EXCEEDED", "Observed ZIP extraction exceeds configured byte limits.")
                            if size > info.file_size:
                                raise DatasetImportError("ARCHIVE_SIZE_MISMATCH", "ZIP entry expanded beyond its declared size.")
                            digest.update(block); dst.write(block)
                except DatasetImportError:
                    raise
                except (OSError, EOFError, RuntimeError, zipfile.BadZipFile, zlib_error()) as exc:  # type: ignore[misc]
                    raise DatasetImportError("ARCHIVE_INTEGRITY_FAILED", "ZIP entry failed integrity or extraction checks.") from exc
                if size != info.file_size:
                    raise DatasetImportError("ARCHIVE_SIZE_MISMATCH", "ZIP entry size does not match its declaration.")
                records.append({"relative_path": relative, "size_bytes": size, "sha256": digest.hexdigest()})
        final_stat = source.stat(follow_symlinks=False)
        if (archive_stat.st_size, archive_stat.st_mtime_ns, archive_stat.st_ino) != (final_stat.st_size, final_stat.st_mtime_ns, final_stat.st_ino):
            raise DatasetImportError("SOURCE_CHANGED_DURING_IMPORT", "ZIP source changed during import.")
        with source.open("rb") as handle:
            final_digest, _ = _hash_stream(handle, limit=limits.max_input_bytes)
        if final_digest != source_digest:
            raise DatasetImportError("SOURCE_CHANGED_DURING_IMPORT", "ZIP content changed during import.")
        return records, _fingerprint_records(records), total, source_digest
    except DatasetImportError:
        raise
    except (OSError, zipfile.BadZipFile, EOFError, UnicodeError) as exc:
        raise DatasetImportError("INVALID_ARCHIVE", "ZIP archive is malformed, truncated, or unreadable.") from exc


def zlib_error() -> type[Exception]:
    import zlib
    return zlib.error


def _discover_root(content_root: Path, profile: DatasetProfile, selected: str | None,
                   limits: DatasetImportLimits) -> dict[str, Any]:
    if selected is not None:
        try:
            parts = () if selected == "." else _safe_relpath(selected, limits=limits)
            root = content_root.joinpath(*parts).resolve(strict=True)
            root.relative_to(content_root.resolve(strict=True))
        except (ValueError, OSError, DatasetImportError) as exc:
            return {"status": "invalid_selection", "selected_relative_root": None, "issue": "ROOT_SELECTION_INVALID"}
        if not root.is_dir() or _is_reparse_or_link(root):
            return {"status": "invalid_selection", "selected_relative_root": None, "issue": "ROOT_SELECTION_INVALID"}
        result = validate_dataset(root, profile=profile, validation_level="structural")
        return {"status": "found", "selected_relative_root": "/".join(parts) or ".", "structurally_compatible": result.valid,
                "validation": result.to_dict(include_spec=False)}
    try:
        direct = validate_dataset(content_root, profile=profile, validation_level="structural")
        if direct.valid:
            return {"status": "found", "selected_relative_root": ".", "structurally_compatible": True,
                    "validation": direct.to_dict(include_spec=False)}
        candidates = []
        for child in sorted(content_root.iterdir(), key=lambda p: p.name):
            if child.name.startswith(".") or _is_reparse_or_link(child) or not child.is_dir():
                continue
            result = validate_dataset(child, profile=profile, validation_level="structural")
            if result.valid:
                candidates.append((child.name, result))
        if len(candidates) == 1:
            name, result = candidates[0]
            return {"status": "found", "selected_relative_root": name, "structurally_compatible": True,
                    "validation": result.to_dict(include_spec=False)}
        if len(candidates) > 1:
            return {"status": "ambiguous", "candidates": [name for name, _ in candidates], "issue": "AMBIGUOUS_DATASET_ROOT"}
        return {"status": "not_found", "structurally_compatible": False, "issue": "DATASET_ROOT_NOT_DISCOVERED"}
    except (OSError, ValueError):
        return {"status": "not_found", "structurally_compatible": False, "issue": "DATASET_ROOT_NOT_DISCOVERED"}


def _verify_records(content_root: Path, records: list[dict[str, Any]], limits: DatasetImportLimits) -> None:
    actual, fingerprint, _ = _inventory_files(content_root, limits)
    if actual != sorted(records, key=lambda item: item["relative_path"]):
        raise DatasetImportError("STAGED_CONTENT_MISMATCH", "Staged files do not match the import inventory.")


def _write_json_exclusive(path: Path, payload: Any) -> None:
    data = (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    with path.open("xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _cleanup_stage(stage: Path, stage_parent: Path, marker: str) -> bool:
    try:
        if _is_reparse_or_link(stage) or stage.resolve(strict=True).parent != stage_parent.resolve(strict=True):
            return False
        sentinel = stage / ".inspectra-import-owner"
        if _is_reparse_or_link(sentinel) or sentinel.read_text(encoding="ascii") != marker:
            return False
        stage_root = stage.resolve(strict=True)
        for current, dirs, files in os.walk(stage_root, topdown=True, followlinks=False):
            for name in [*dirs, *files]:
                child = Path(current) / name
                if _is_reparse_or_link(child):
                    return False
                try:
                    child.resolve(strict=True).relative_to(stage_root)
                except (OSError, ValueError):
                    return False
        shutil.rmtree(stage)
        return True
    except OSError:
        return False


_IMPORT_LOCK = threading.Lock()


def import_dataset(request: DatasetImportRequest) -> DatasetImportResult:
    """Copy a local folder or ZIP into managed storage and emit a portable receipt."""
    if request.source_type not in {"folder", "zip"}:
        raise DatasetImportError("INVALID_REQUEST", "Exactly one supported source type is required.")
    if request.profile not in {"train_only_anomaly", "labeled_evaluation"}:
        raise DatasetImportError("INVALID_REQUEST", "Unsupported dataset profile.")
    display = request.display_name.strip() if request.display_name is not None else request.source.name
    if not display or len(display) > 128 or any(ord(ch) < 32 for ch in display):
        raise DatasetImportError("INVALID_DISPLAY_NAME", "Dataset display name must be 1-128 characters without controls.")
    source = Path(request.source).expanduser()
    managed = Path(request.managed_root).expanduser()
    if _path_chain_has_redirect(source) or _path_chain_has_redirect(managed):
        raise DatasetImportError("UNSAFE_FILESYSTEM_ENTRY", "Source or managed path contains a link or reparse point.")
    if _is_reparse_or_link(source) or not source.exists():
        raise DatasetImportError("INVALID_SOURCE", "Selected source does not exist or is a link.")
    if request.source_type == "folder" and not source.is_dir():
        raise DatasetImportError("INVALID_SOURCE", "Folder source must be a directory.")
    if request.source_type == "zip" and (not source.is_file() or _is_reparse_or_link(source)):
        raise DatasetImportError("INVALID_SOURCE", "ZIP source must be a regular file.")
    try:
        source = source.resolve(strict=True)
        managed = managed.resolve(strict=False)
        try:
            source.relative_to(managed)
            raise DatasetImportError("SOURCE_DESTINATION_OVERLAP", "Source cannot be inside managed storage.")
        except ValueError:
            pass
        if request.source_type == "folder":
            try:
                managed.relative_to(source)
                raise DatasetImportError("SOURCE_DESTINATION_OVERLAP", "Managed storage cannot be inside the source folder.")
            except ValueError:
                pass
        managed.mkdir(parents=True, exist_ok=True)
        managed = managed.resolve(strict=True)
        if _path_chain_has_redirect(managed) or _is_reparse_or_link(managed):
            raise DatasetImportError("INVALID_MANAGED_ROOT", "Managed storage root cannot be a link or reparse point.")
    except DatasetImportError:
        raise
    except OSError as exc:
        raise DatasetImportError("INVALID_MANAGED_ROOT", "Managed storage is unavailable.") from exc

    stage_parent = managed / ".staging"
    final_parent = managed / "imports"
    failure_parent = managed / "failures"
    try:
        free = shutil.disk_usage(managed).free
    except OSError as exc:
        raise DatasetImportError("STORAGE_CHECK_FAILED", "Available storage could not be checked.") from exc
    if free < request.limits.min_free_bytes:
        raise DatasetImportError("INSUFFICIENT_STORAGE", "Managed storage is below the configured free-space reserve.")
    for control_dir in (stage_parent, final_parent, failure_parent):
        if control_dir.exists() or control_dir.is_symlink():
            if _is_reparse_or_link(control_dir) or not control_dir.is_dir():
                raise DatasetImportError("INVALID_MANAGED_ROOT", "Managed storage contains an unsafe control directory.")
        else:
            try:
                control_dir.mkdir()
            except FileExistsError:
                # Another independent importer may have created this control
                # directory after our existence check. Accept only the same
                # safe directory shape; do not follow a racing link/reparse.
                if _is_reparse_or_link(control_dir) or not control_dir.is_dir():
                    raise DatasetImportError("INVALID_MANAGED_ROOT", "Managed storage contains an unsafe control directory.")
    if any(_is_reparse_or_link(path) for path in (stage_parent, final_parent, failure_parent)):
        raise DatasetImportError("INVALID_MANAGED_ROOT", "Managed storage contains a redirected control directory.")

    if request.source_type == "zip":
        if source.stat().st_size > request.limits.max_input_bytes:
            raise DatasetImportError("RESOURCE_LIMIT_EXCEEDED", "ZIP input exceeds the configured archive-size limit.")
    import_id = uuid.uuid4().hex
    marker = uuid.uuid4().hex
    stage = stage_parent / import_id
    final = final_parent / import_id
    try:
        stage.mkdir()
        with (stage / ".inspectra-import-owner").open("x", encoding="ascii") as owner_file:
            owner_file.write(marker)
        content_root = stage / "content"
        content_root.mkdir()
        if request.source_type == "folder":
            records, content_fingerprint, total = _copy_folder(source, content_root, request.limits)
            source_archive_sha = None
        else:
            records, content_fingerprint, total, source_archive_sha = _copy_zip(source, content_root, request.limits)
        records.sort(key=lambda row: row["relative_path"])
        _verify_records(content_root, records, request.limits)
        root_result = _discover_root(content_root, request.profile, request.selected_relative_root, request.limits)
        manifest = DatasetImportManifest(
            schema_version=IMPORT_SCHEMA,
            dataset_spec_schema=DATASET_SPEC_SCHEMA,
            import_id=import_id,
            import_status="completed",
            source_type=request.source_type,
            display_name=display,
            profile=request.profile,
            created_at_utc=datetime.now(timezone.utc).isoformat(),
            selected_relative_root=root_result.get("selected_relative_root"),
            limits=request.limits,
            file_count=len(records),
            total_bytes=total,
            files=tuple(DatasetImportFile(**row) for row in records),
            import_content_fingerprint=content_fingerprint,
            fingerprint_scope="SHA-256 over sorted content-relative path, size, and per-file SHA-256 records; excludes source location and directory-only entries.",
            source_archive_sha256=source_archive_sha,
            source_archive_size_bytes=source.stat().st_size if request.source_type == "zip" else None,
            root_discovery=root_result,
            full_content_validation="not_run",
            training_eligibility="not_established",
            evaluation_eligibility="not_established",
        )
        _write_json_exclusive(stage / "import_manifest.json", manifest.to_dict())
        with _IMPORT_LOCK:
            try:
                atomic_rename_noreplace(stage, final)
            except FileExistsError as exc:
                raise DatasetImportError("DESTINATION_CONFLICT", "Generated import destination already exists.") from exc
            except OSError as exc:
                code = "CROSS_FILESYSTEM_PUBLICATION" if exc.errno == errno.EXDEV else "ATOMIC_PROMOTION_UNAVAILABLE"
                raise DatasetImportError(code, "Staged import could not be atomically published on this filesystem.") from exc
        final_content = final / "content"
        _verify_records(final_content, records, request.limits)
        selected = root_result.get("selected_relative_root")
        dataset_root = final_content if selected == "." else (final_content / selected if selected else None)
        try:
            (final / ".inspectra-import-owner").unlink()
        except OSError:
            raise DatasetImportError("IMPORT_FINALIZATION_FAILED", "Import completed but its internal ownership marker could not be removed.")
        return DatasetImportResult("completed", import_id, final, dataset_root, manifest, root_result)
    except DatasetImportError as exc:
        _cleanup_stage(stage, stage_parent, marker)
        _cleanup_stage(final, final_parent, marker)
        try:
            _write_json_exclusive(failure_parent / f"{import_id}.json", {
                "schema_version": IMPORT_SCHEMA, "import_id": import_id, "status": "failed", "error": exc.to_dict(),
            })
        except OSError:
            pass
        raise
    except Exception as exc:
        _cleanup_stage(stage, stage_parent, marker)
        _cleanup_stage(final, final_parent, marker)
        failure = DatasetImportError("IMPORT_FAILED", "Import failed; no completed dataset was published.")
        try:
            _write_json_exclusive(failure_parent / f"{import_id}.json", {
                "schema_version": IMPORT_SCHEMA, "import_id": import_id, "status": "failed", "error": failure.to_dict(),
            })
        except OSError:
            pass
        raise failure from exc
