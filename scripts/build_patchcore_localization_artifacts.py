#!/usr/bin/env python3
"""Build an isolated, manifest-verified Raw PatchCore localization bundle.

This builder deliberately uses the repository's DINOv2/PatchCore code. It does
not train the product classifier, rebuild Exact-kNN banks, or read MVTec test
images or masks.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes
from contextlib import contextmanager
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterator
import uuid

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

EXPECTED_DINO_REVISION = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
EXPECTED_CATEGORY_COUNT = 15
SCHEMA_VERSION = "inspectra-raw-patchcore-localization-v1"


class BuildError(RuntimeError):
    """Raised for invalid input, unsafe output, or incompatible artifacts."""


def _system_memory() -> tuple[int, int]:
    """Return (total, available) physical RAM using only the standard library."""
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.wintypes.DWORD),
                ("dwMemoryLoad", ctypes.wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        state = MEMORYSTATUSEX()
        state.dwLength = ctypes.sizeof(state)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
            raise BuildError("could not query system memory availability")
        return int(state.ullTotalPhys), int(state.ullAvailPhys)
    page_size = os.sysconf("SC_PAGE_SIZE")
    total_pages = os.sysconf("SC_PHYS_PAGES")
    available_pages = os.sysconf("SC_AVPHYS_PAGES")
    return int(total_pages * page_size), int(available_pages * page_size)


def _process_memory() -> tuple[int | None, int | None]:
    """Return (current RSS, peak RSS) without requiring a third-party package."""
    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS_EX()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        get_current_process = kernel32.GetCurrentProcess
        get_current_process.restype = ctypes.wintypes.HANDLE
        get_memory_info = psapi.GetProcessMemoryInfo
        get_memory_info.argtypes = (
            ctypes.wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX),
            ctypes.wintypes.DWORD,
        )
        get_memory_info.restype = ctypes.wintypes.BOOL
        handle = get_current_process()
        if get_memory_info(handle, ctypes.byref(counters), counters.cb):
            return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize)
    try:
        import resource

        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if sys.platform != "darwin":
            peak *= 1024
        return None, peak
    except (ImportError, AttributeError, OSError):
        return None, None


@dataclass(frozen=True)
class BuildConfig:
    image_size: int = 320
    feature_layers: tuple[int, ...] = (5, 8, 11)
    neighborhood_size: int = 3
    coreset_ratio: float = 0.10
    coreset_max_points: int = 50_000
    seed: int = 42
    k: int = 1
    calibration_quantile: float = 0.99
    batch_size: int = 1
    device: str = "cpu"
    model_name: str = "dinov2_vitb14"
    model_revision: str = EXPECTED_DINO_REVISION
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    patch_size: int = 14

    def validate(self) -> None:
        if self.image_size < 1:
            raise BuildError("image_size must be a positive integer")
        if not self.feature_layers or tuple(sorted(set(self.feature_layers))) != self.feature_layers:
            raise BuildError("feature_layers must be sorted, unique, and non-empty")
        if any(layer < 1 or layer > 11 for layer in self.feature_layers):
            raise BuildError("feature_layers must be valid DINOv2 block indices")
        if self.neighborhood_size < 1 or self.neighborhood_size % 2 == 0:
            raise BuildError("neighborhood_size must be a positive odd number")
        if not 0.0 < self.coreset_ratio <= 1.0 or self.coreset_max_points < 1:
            raise BuildError("coreset settings are invalid")
        if self.seed < 0 or self.k != 1:
            raise BuildError("seed must be non-negative and reviewed PatchCore k must equal 1")
        if not 0.0 < self.calibration_quantile <= 1.0:
            raise BuildError("calibration_quantile must be in (0, 1]")
        if self.batch_size < 1 or self.device not in {"cpu", "cuda", "mps"}:
            raise BuildError("batch_size or device is invalid")
        if self.model_revision != EXPECTED_DINO_REVISION:
            raise BuildError("this artifact builder requires the reviewed pinned DINOv2 revision")
        if self.patch_size != 14 or len(self.mean) != 3 or len(self.std) != 3:
            raise BuildError("preprocessing/model patch configuration is incompatible")

    def as_json(self) -> dict[str, Any]:
        value = asdict(self)
        value["feature_layers"] = list(self.feature_layers)
        value["mean"] = list(self.mean)
        value["std"] = list(self.std)
        value.update(
            {
                "rgb_conversion": "PIL RGB",
                "resize": "Lanczos",
                "normalization": "ImageNet mean/std",
                "padding": "replicate bottom/right to patch-size multiple",
                "local_aggregation": "existing normalized 3x3 average neighborhood",
                "scoring": "exact Euclidean nearest neighbor, k=1",
                "map_interpolation": "existing bilinear interpolation then crop to image size",
                "heatmap_refiner": "none",
            }
        )
        return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise BuildError("could not record the source Git commit") from error
    return result.stdout.strip()


def _manifest_path_parts(raw: str) -> tuple[str, ...]:
    if not isinstance(raw, str) or not raw.strip():
        raise BuildError("split manifest contains an empty image path")
    normalized = raw.replace("\\", "/")
    return tuple(part for part in normalized.split("/") if part not in {"", "."})


def resolve_raw_image(raw_path: str, category: str, dataset_root: Path) -> Path:
    """Resolve a frozen 256px manifest record to its original raw train/good file.

    Only the category/train/good/file suffix is used for old machine-specific
    processed paths. The path text itself is never copied to the new bundle.
    """
    parts = _manifest_path_parts(raw_path)
    for index in range(max(0, len(parts) - 3)):
        if parts[index : index + 3] == (category, "train", "good") and index + 3 < len(parts):
            relative = PurePosixPath(*parts[index:])
            if ".." in relative.parts:
                raise BuildError("split path contains traversal components")
            candidate = (dataset_root / Path(*relative.parts)).resolve()
            root = dataset_root.resolve()
            if not candidate.is_relative_to(root):
                raise BuildError("resolved split path escapes the raw dataset root")
            if not candidate.is_file():
                raise BuildError(f"raw image referenced by the frozen split is missing ({category})")
            return candidate
    raise BuildError(f"split path cannot be resolved to a raw train/good image ({category})")


def load_split(
    split_csv: Path,
    dataset_root: Path,
    expected_categories_manifest: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Validate split membership and return portable, raw-image records."""
    if not split_csv.is_file() or not dataset_root.is_dir():
        raise BuildError("split manifest or raw MVTec dataset directory is missing")
    split_sha = sha256_file(split_csv)
    try:
        with split_csv.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames is None or not {"image_path", "category", "split"}.issubset(reader.fieldnames):
                raise BuildError("split manifest must contain image_path, category, and split columns")
            raw_records = list(reader)
    except (OSError, UnicodeError, csv.Error) as error:
        raise BuildError("split manifest could not be parsed") from error
    if not raw_records:
        raise BuildError("split manifest is empty")

    discovered = sorted(
        path.name
        for path in dataset_root.iterdir()
        if path.is_dir() and (path / "train" / "good").is_dir()
    )
    manifest_categories = sorted({record["category"].strip() for record in raw_records if record.get("category")})
    if manifest_categories != discovered:
        raise BuildError("split categories do not exactly match discovered raw train/good categories")
    if expected_categories_manifest is not None:
        try:
            candidate_manifest = json.loads(expected_categories_manifest.read_text(encoding="utf-8"))
            candidate_categories = sorted(candidate_manifest["category_mapping"])
        except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError) as error:
            raise BuildError("candidate category manifest is unreadable or malformed") from error
        if candidate_categories != manifest_categories:
            raise BuildError("discovered split categories do not match the frozen candidate")

    records: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    counts: dict[str, dict[str, int]] = {category: {"train": 0, "validation": 0} for category in manifest_categories}
    for row in raw_records:
        category = (row.get("category") or "").strip()
        split = (row.get("split") or "").strip()
        if category not in counts or split not in {"train", "validation"}:
            raise BuildError("split must contain only train/validation records for discovered categories")
        source = resolve_raw_image(row.get("image_path", ""), category, dataset_root)
        if source.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
            raise BuildError(f"unsupported raw image extension for category {category}")
        relative = source.relative_to(dataset_root.resolve()).as_posix()
        identity = (category, relative)
        if identity in seen:
            raise BuildError("split manifest contains duplicate image membership")
        seen.add(identity)
        counts[category][split] += 1
        records.append(
            {
                "category": category,
                "split": split,
                "relative_path": relative,
                "source_path": source,
            }
        )

    actual_train_good = {
        path.relative_to(dataset_root.resolve()).as_posix()
        for category in manifest_categories
        for path in sorted((dataset_root / category / "train" / "good").glob("*"))
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    }
    manifested = {record["relative_path"] for record in records}
    if manifested != actual_train_good:
        raise BuildError("frozen split does not partition exactly the raw official train/good inventory")
    if any(counts[category]["train"] == 0 or counts[category]["validation"] == 0 for category in manifest_categories):
        raise BuildError("each category requires non-empty train and validation partitions")

    membership_hashes = {}
    for split in ("train", "validation"):
        membership_hashes[split] = _canonical_sha256(
            sorted(f"{r['category']}\t{r['relative_path']}" for r in records if r["split"] == split)
        )
    membership_hashes["combined"] = _canonical_sha256(
        sorted(f"{r['split']}\t{r['category']}\t{r['relative_path']}" for r in records)
    )

    portable = sorted(
        ({"category": r["category"], "split": r["split"], "relative_path": r["relative_path"]} for r in records),
        key=lambda r: (r["category"], r["split"], r["relative_path"]),
    )
    split_info = {
        "split_manifest_sha256": split_sha,
        "split_membership_sha256": membership_hashes,
        "counts_by_category": counts,
        "record_count": len(records),
        "portable_records": portable,
        "categories": manifest_categories,
    }
    return records, split_info


def resource_estimate(records: list[dict[str, Any]], config: BuildConfig) -> dict[str, Any]:
    """Estimate descriptor, coreset, calibration, and temporary storage needs."""
    train_counts: dict[str, int] = {}
    validation_counts: dict[str, int] = {}
    for record in records:
        target = train_counts if record["split"] == "train" else validation_counts
        target[record["category"]] = target.get(record["category"], 0) + 1
    patch_grid_side = math.ceil(config.image_size / config.patch_size)
    patches_per_image = patch_grid_side * patch_grid_side
    feature_dim = len(config.feature_layers) * 768
    details = {}
    total_points = 0
    total_coreset_points = 0
    max_extract_bytes = 0
    max_candidate_bytes = 0
    for category, count in train_counts.items():
        point_count = count * patches_per_image
        target = min(point_count, max(1, round(point_count * config.coreset_ratio)), config.coreset_max_points)
        candidate_count = min(point_count, max(target * 4, 2_048))
        descriptor_bytes = point_count * feature_dim * 4
        candidate_bytes = candidate_count * feature_dim * 4
        details[category] = {
            "training_images": count,
            "validation_images": validation_counts.get(category, 0),
            "training_patch_descriptors": point_count,
            "estimated_descriptor_bytes": descriptor_bytes,
            "estimated_coreset_points": target,
            "estimated_candidate_bytes": candidate_bytes,
        }
        total_points += point_count
        total_coreset_points += target
        max_extract_bytes = max(max_extract_bytes, descriptor_bytes * 2)
        max_candidate_bytes = max(max_candidate_bytes, candidate_bytes)
    validation_pixels = max(validation_counts.values(), default=0) * config.image_size * config.image_size
    final_coreset_bytes = total_coreset_points * feature_dim * 4
    # Extraction holds descriptor chunks and their concatenated result at once.
    # Add candidate memory, 1 GiB for DINO/Python/runtime workspaces, then a
    # 256 MiB safety margin. The candidate is refused if current free RAM falls
    # below that source-grounded bound.
    peak_estimate = max_extract_bytes + max_candidate_bytes + (1 << 30)
    required_free = peak_estimate + (256 << 20)
    max_category_images = max((v["training_images"] + v["validation_images"] for v in details.values()), default=0)
    temp_bytes = max_category_images * config.image_size * config.image_size * 3
    return {
        "categories": details,
        "patch_grid": [patch_grid_side, patch_grid_side],
        "patches_per_image": patches_per_image,
        "feature_dimension": feature_dim,
        "total_training_patch_descriptors": total_points,
        "total_coreset_points_estimate": total_coreset_points,
        "final_coreset_storage_bytes_estimate": final_coreset_bytes,
        "largest_category_descriptor_extract_peak_bytes": max_extract_bytes,
        "largest_category_candidate_memory_bytes": max_candidate_bytes,
        "estimated_peak_rss_with_1_gib_runtime_allowance_bytes": peak_estimate,
        "minimum_free_ram_bytes_with_safety_margin": required_free,
        "largest_category_calibration_pixels": validation_pixels,
        "temporary_processed_images_upper_bound_bytes": temp_bytes,
        "temporary_root_storage_bytes_estimate": final_coreset_bytes + temp_bytes + (512 << 20),
    }


def _resource_preflight(estimate: dict[str, Any], artifact_dir: Path) -> dict[str, Any]:
    total_ram, available_ram = _system_memory()
    volume_path = artifact_dir.parent
    while not volume_path.exists() and volume_path != volume_path.parent:
        volume_path = volume_path.parent
    disk = shutil.disk_usage(volume_path)
    required_ram = int(estimate["minimum_free_ram_bytes_with_safety_margin"])
    required_disk = int(estimate["temporary_root_storage_bytes_estimate"])
    if available_ram < required_ram:
        raise BuildError(
            "insufficient available RAM for the reviewed configuration; no model was initialized"
        )
    if disk.free < required_disk:
        raise BuildError("insufficient output-volume space for the reviewed configuration")
    return {
        "total_ram_bytes": total_ram,
        "available_ram_bytes": available_ram,
        "required_free_ram_bytes": required_ram,
        "output_volume_free_bytes": disk.free,
        "estimated_storage_required_bytes": required_disk,
        "cpu_count": os.cpu_count(),
        "device": "cpu",
    }


def _source_inventory(records: list[dict[str, Any]]) -> tuple[list[dict[str, str]], str]:
    inventory: list[dict[str, str]] = []
    for record in records:
        inventory.append(
            {
                "relative_path": record["relative_path"],
                "split": record["split"],
                "category": record["category"],
                "sha256": sha256_file(record["source_path"]),
            }
        )
    inventory.sort(key=lambda row: (row["category"], row["split"], row["relative_path"]))
    digest = _canonical_sha256(inventory)
    return inventory, digest


@contextmanager
def _processed_paths(
    records: list[dict[str, Any]],
    dataset_root: Path,
    image_size: int,
    persistent_root: Path | None,
) -> Iterator[list[Path]]:
    """Use the existing PIL preprocessing implementation, never resize 256px inputs."""
    from mvtec_system.data.preprocessing import preprocess_image

    root_context: Any
    if persistent_root is None:
        root_context = tempfile.TemporaryDirectory(prefix="inspectra-patchcore-320-")
    else:
        root_context = None
    if root_context is not None:
        temp_path = Path(root_context.__enter__())
        destination_root = temp_path
    else:
        destination_root = persistent_root
        destination_root.mkdir(parents=True, exist_ok=True)
    try:
        paths = [
            preprocess_image(
                record["source_path"],
                dataset_root,
                destination_root,
                image_size=image_size,
                mask=False,
                overwrite=False,
            )
            for record in records
        ]
        # Validate cached outputs against the raw source transform so a stale or
        # incorrectly sized 256px cache cannot silently enter this build.
        for record, path in zip(records, paths):
            if persistent_root is None:
                continue
            with Image.open(record["source_path"]) as source:
                expected = source.convert("RGB").resize((image_size, image_size), Image.Resampling.LANCZOS)
                with Image.open(path) as processed:
                    processed.load()
                    actual = processed.convert("RGB")
                    if actual.size != (image_size, image_size) or not np.array_equal(
                        np.asarray(expected), np.asarray(actual)
                    ):
                        raise BuildError("existing processed image does not match raw Lanczos resize")
        yield paths
    finally:
        if root_context is not None:
            root_context.__exit__(None, None, None)


def audit_decoded_split_duplicates(
    records: list[dict[str, Any]], dataset_root: Path, image_size: int
) -> dict[str, Any]:
    """Hash only processed train/validation RGB pixels; never touches test files."""
    from mvtec_system.data.preprocessing import preprocess_image

    hashes: dict[str, tuple[str, str]] = {}
    cross_split: list[dict[str, str]] = []
    with tempfile.TemporaryDirectory(prefix="inspectra-patchcore-split-audit-") as temporary:
        root = Path(temporary)
        for record in records:
            processed = preprocess_image(
                record["source_path"], dataset_root, root, image_size=image_size, mask=False, overwrite=False
            )
            try:
                with Image.open(processed) as image:
                    image.load()
                    rgb = image.convert("RGB")
                    if rgb.size != (image_size, image_size):
                        raise BuildError("preprocessed train/validation image has unexpected geometry")
                    pixels = np.asarray(rgb, dtype=np.uint8)
                    digest = hashlib.sha256(
                        str(pixels.shape).encode("ascii") + b"\0" + pixels.tobytes(order="C")
                    ).hexdigest()
            except (OSError, ValueError) as error:
                raise BuildError("a train/validation image failed decoded-pixel audit") from error
            previous = hashes.get(digest)
            if previous is not None and previous[0] != record["split"]:
                cross_split.append(
                    {
                        "sha256": digest,
                        "first_split": previous[0],
                        "second_split": record["split"],
                    }
                )
            else:
                hashes[digest] = (record["split"], record["relative_path"])
    return {
        "method": "SHA-256 of decoded Lanczos-resized 320x320 RGB pixels",
        "images_checked": len(records),
        "test_images_decoded": 0,
        "cross_train_validation_duplicate_count": len(cross_split),
        "cross_train_validation_duplicates": cross_split,
    }


def _write_split_membership(path: Path, split_info: dict[str, Any], inventory: list[dict[str, str]]) -> None:
    source_hashes = {row["relative_path"]: row["sha256"] for row in inventory}
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("category", "split", "relative_path", "source_sha256"))
        writer.writeheader()
        for row in split_info["portable_records"]:
            writer.writerow({**row, "source_sha256": source_hashes[row["relative_path"]]})


def _artifact_records(root: Path, category_results: dict[str, Any]) -> dict[str, dict[str, Any]]:
    files: dict[str, dict[str, Any]] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name in {"manifest.json", "progress.json", "task1_2_report.md"}:
            continue
        if ".tmp-" in path.name or path.name.endswith(".partial"):
            continue
        relative = path.relative_to(root).as_posix()
        files[relative] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    return files


def _safe_artifact_path(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise BuildError("artifact manifest contains an invalid relative path")
    posix = PurePosixPath(relative)
    windows = PureWindowsPath(relative)
    if posix.is_absolute() or windows.is_absolute() or windows.drive or ".." in posix.parts or "." in posix.parts:
        raise BuildError("artifact manifest path escapes the bundle")
    candidate = (root / Path(*posix.parts)).resolve()
    resolved_root = root.resolve()
    if not candidate.is_relative_to(resolved_root) or candidate.is_symlink():
        raise BuildError("artifact manifest path escapes the bundle")
    return candidate


def verify_bundle(artifact_dir: Path, require_complete: bool = True) -> dict[str, Any]:
    """Verify hashes and load one category coreset at a time."""
    import torch

    root = artifact_dir.resolve()
    manifest_path = root / "manifest.json"
    if not root.is_dir() or not manifest_path.is_file():
        raise BuildError("artifact bundle or manifest is missing")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise BuildError("artifact manifest is invalid JSON") from error
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise BuildError("unsupported artifact manifest schema")
    if require_complete and manifest.get("build_status") != "complete":
        raise BuildError("artifact bundle is not marked complete")
    expected = manifest.get("artifact_files")
    if not isinstance(expected, dict) or not expected:
        raise BuildError("artifact manifest has no artifact file inventory")
    declared_paths = set(expected)
    actual_paths = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path.name not in {"manifest.json", "progress.json", "task1_2_report.md"}
    }
    if actual_paths != declared_paths:
        raise BuildError("artifact file inventory does not match the files present in the bundle")
    try:
        build_configuration = json.loads((root / "build_configuration.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise BuildError("artifact build configuration is missing or invalid") from error
    if _canonical_sha256(build_configuration) != manifest.get("configuration_sha256"):
        raise BuildError("build configuration identity does not match the artifact manifest")
    checked = 0
    total_bytes = 0
    for relative, metadata in sorted(expected.items()):
        path = _safe_artifact_path(root, relative)
        if not path.is_file() or path.stat().st_size != metadata.get("bytes"):
            raise BuildError("artifact file is missing or has a size mismatch")
        if sha256_file(path) != metadata.get("sha256"):
            raise BuildError("artifact file SHA-256 mismatch")
        checked += 1
        total_bytes += path.stat().st_size
    thresholds_path = root / "pixel_thresholds.json"
    thresholds = json.loads(thresholds_path.read_text(encoding="utf-8"))
    categories = manifest.get("categories")
    if not isinstance(categories, list) or len(categories) != len(set(categories)):
        raise BuildError("artifact manifest category inventory is invalid")
    threshold_categories = thresholds.get("categories", {})
    if sorted(threshold_categories) != sorted(categories):
        raise BuildError("PatchCore pixel thresholds do not cover every category")
    if thresholds.get("threshold_type") != "pixel_level" or thresholds.get("calibration_split") != "known_normal_validation":
        raise BuildError("PatchCore pixel calibration provenance is invalid")
    for category in categories:
        entry = manifest.get("category_results", {}).get(category, {})
        coreset_rel = entry.get("coreset_path")
        if not isinstance(coreset_rel, str):
            raise BuildError("category coreset reference is missing")
        coreset_path = _safe_artifact_path(root, coreset_rel)
        payload = torch.load(coreset_path, map_location="cpu", weights_only=True)
        tensor = payload.get("coreset") if isinstance(payload, dict) else None
        expected_dimension = int(manifest.get("feature_dimension", -1))
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 2 or tensor.shape[1] != expected_dimension:
            raise BuildError("category coreset tensor has incompatible geometry")
        if tensor.dtype != torch.float32 or not bool(torch.isfinite(tensor).all()):
            raise BuildError("category coreset tensor has invalid dtype or non-finite values")
        max_points = int(manifest.get("coreset", {}).get("max_points_per_category", 0))
        if tensor.shape[0] != entry.get("coreset_points") or tensor.shape[0] > max_points:
            raise BuildError("category coreset point count does not match metadata")
        if payload.get("category") != category:
            raise BuildError("category coreset metadata does not match its category")
        expected_detector_config = {
            "layers": build_configuration.get("feature_layers"),
            "neighborhood_size": build_configuration.get("neighborhood_size"),
            "coreset_ratio": build_configuration.get("coreset_ratio"),
            "coreset_max_points": build_configuration.get("coreset_max_points"),
            "reduced_dim": 100,
            "covariance_regularization": 0.01,
            "seed": build_configuration.get("seed"),
        }
        payload_config = payload.get("config")
        if not isinstance(payload_config, dict) or {
            key: (list(value) if isinstance(value, tuple) else value)
            for key, value in payload_config.items()
        } != expected_detector_config:
            raise BuildError("category coreset detector configuration differs from the bundle configuration")
        expected_grid = tuple(manifest.get("preprocessing", {}).get("patch_grid", ()))
        expected_size = tuple(manifest.get("preprocessing", {}).get("image_size", ()))
        geometry = (tuple(payload.get("patch_grid", ())), tuple(payload.get("image_size", ())))
        if geometry != (expected_grid, expected_size):
            raise BuildError("category coreset geometry is incompatible with the reviewed 320px run")
        metadata_path = _safe_artifact_path(root, entry.get("metadata_path", ""))
        category_threshold_path = _safe_artifact_path(root, entry.get("threshold_path", ""))
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        category_threshold = json.loads(category_threshold_path.read_text(encoding="utf-8"))
        if (
            metadata.get("status") != "complete"
            or metadata.get("coreset_points") != tensor.shape[0]
            or metadata.get("feature_dimension") != tensor.shape[1]
            or metadata.get("dtype") != "float32"
            or metadata.get("training_images") != entry.get("training_images")
            or metadata.get("validation_images") != entry.get("validation_images")
            or metadata.get("extracted_patch_count") != entry.get("extracted_patch_count")
            or tuple(metadata.get("patch_grid", ())) != expected_grid
            or tuple(metadata.get("image_size", ())) != expected_size
            or metadata.get("coreset_file_bytes") != coreset_path.stat().st_size
            or metadata.get("coreset_file_sha256") != sha256_file(coreset_path)
        ):
            raise BuildError("category metadata does not match the saved coreset tensor")
        threshold_value = threshold_categories[category].get("threshold")
        if not isinstance(threshold_value, (int, float)) or not math.isfinite(float(threshold_value)):
            raise BuildError("category pixel threshold is not finite")
        if (
            category_threshold.get("threshold_type") != "pixel_level"
            or category_threshold.get("calibration_split") != "known_normal_validation"
            or category_threshold.get("categories", {}).get(category) != threshold_categories[category]
            or metadata.get("pixel_threshold") != threshold_categories[category]
        ):
            raise BuildError("category calibration metadata does not match the bundle threshold")
        del tensor, payload
    return {
        "artifact_dir_name": root.name,
        "manifest_sha256": sha256_file(manifest_path),
        "declared_files": checked,
        "verified_files": checked,
        "verified_bytes": total_bytes,
        "categories_verified": len(categories),
        "verification_mode": "streamed_sha256_and_one_category_tensor_at_a_time",
    }


def _verify_category_checkpoint(root: Path, manifest: dict[str, Any], category: str) -> dict[str, Any]:
    entry = manifest.get("category_results", {}).get(category, {})
    for field in ("coreset_path", "metadata_path", "threshold_path"):
        relative = entry.get(field)
        if not relative:
            raise BuildError("pilot category checkpoint is incomplete")
        path = _safe_artifact_path(root, relative)
        if not path.is_file():
            raise BuildError("pilot category checkpoint file is missing")
        metadata = manifest.get("artifact_files", {}).get(relative)
        if not metadata or path.stat().st_size != metadata.get("bytes") or sha256_file(path) != metadata.get("sha256"):
            raise BuildError("pilot category checkpoint file failed integrity verification")
    import torch

    payload = torch.load(root / entry["coreset_path"], map_location="cpu", weights_only=True)
    tensor = payload.get("coreset")
    expected_dimension = int(manifest.get("feature_dimension", -1))
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.ndim != 2
        or tensor.shape[1] != expected_dimension
        or tensor.dtype != torch.float32
        or not bool(torch.isfinite(tensor).all())
    ):
        raise BuildError("pilot category coreset tensor is incompatible")
    return {
        "category": category,
        "coreset_points": int(tensor.shape[0]),
        "feature_dimension": int(tensor.shape[1]),
        "verified_category_files": 3,
    }


def _stage_detector(root: Path, category: str, detector: Any, expected_dimension: int) -> tuple[Path, Any]:
    category_root = root / "categories"
    category_root.mkdir(parents=True, exist_ok=True)
    # Staging beside the destination keeps the final directory rename on the
    # same volume, which Windows requires for atomic category checkpointing.
    temporary = Path(tempfile.mkdtemp(prefix=f".{category}.stage-", dir=category_root))
    try:
        detector.save(temporary)
        staged = type(detector)(config=detector.config, k=detector.k).load(temporary)
        staged.validate_artifacts()
        if staged.category != category or staged.coreset is None:
            raise BuildError("saved coreset did not reload with expected category metadata")
        if staged.coreset.ndim != 2 or staged.coreset.shape[1] != expected_dimension:
            raise BuildError("saved coreset has an unexpected feature dimension")
        torch = __import__("torch")
        if staged.coreset.dtype != torch.float32 or not bool(
            torch.isfinite(staged.coreset).all()
        ):
            raise BuildError("saved coreset contains invalid tensor values")
        return temporary, staged
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def _commit_category_directory(root: Path, category: str, temporary: Path, metadata: dict[str, Any], threshold_payload: dict[str, Any]) -> Path:
    core_path = temporary / "coreset.pt"
    metadata["coreset_file_bytes"] = core_path.stat().st_size
    metadata["coreset_file_sha256"] = sha256_file(core_path)
    (temporary / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_json(temporary / "pixel_threshold.json", threshold_payload)
    destination = root / "categories" / category
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise BuildError("category output already exists; refusing to overwrite it")
    os.replace(temporary, destination)
    return destination


def _load_runtime(config: BuildConfig, cache_dir: Path, artifact_root: Path) -> tuple[Any, Any, Any, Any]:
    import torch
    from mvtec_system.anomaly.detectors import PatchCoreDetector
    from mvtec_system.anomaly.multi_layer import MultiLayerConfig
    from mvtec_system.core.dinov2 import DINOv2Config, SharedDINOv2

    if config.device == "cuda" and not torch.cuda.is_available():
        raise BuildError("CUDA was requested but is unavailable")
    if config.device == "mps" and not getattr(torch.backends, "mps", None).is_available():
        raise BuildError("MPS was requested but is unavailable")
    dino_config = DINOv2Config(
        model_name=config.model_name,
        model_revision=config.model_revision,
        image_size=(config.image_size, config.image_size),
        mean=config.mean,
        std=config.std,
        l2_normalize_patches=True,
        feature_layers=config.feature_layers,
    )
    encoder = SharedDINOv2(
        dino_config,
        artifact_root=artifact_root,
        device=config.device,
        torch_hub_dir=cache_dir,
        offline=True,
    )
    expected_grid_side = math.ceil(config.image_size / config.patch_size)
    expected_padded_side = expected_grid_side * config.patch_size
    if tuple(encoder.patch_grid) != (expected_grid_side, expected_grid_side) or tuple(encoder.padded_size) != (expected_padded_side, expected_padded_side):
        raise BuildError("DINOv2 encoder geometry does not match the configured image size")
    if encoder.config.model_revision != EXPECTED_DINO_REVISION:
        raise BuildError("loaded DINOv2 revision does not match the pinned revision")
    patchcore_config = MultiLayerConfig(
        layers=config.feature_layers,
        neighborhood_size=config.neighborhood_size,
        coreset_ratio=config.coreset_ratio,
        coreset_max_points=config.coreset_max_points,
        seed=config.seed,
    )
    return torch, encoder, PatchCoreDetector, patchcore_config


def _pixel_scores(detector: Any, encoder: Any, records: list[dict[str, Any]], dataset_root: Path, config: BuildConfig) -> Any:
    import torch
    from mvtec_system.core.dinov2 import image_tensor

    score_chunks = []
    with _processed_paths(records, dataset_root, config.image_size, None) as paths:
        for start in range(0, len(paths), config.batch_size):
            images = torch.stack(
                [image_tensor(path, encoder.config) for path in paths[start : start + config.batch_size]]
            )
            features = encoder.forward(images)
            results = detector.predict_batch(features)
            for result in results:
                anomaly_map = np.asarray(result.anomaly_map, dtype=np.float32)
                expected_shape = (int(detector.image_size[0]), int(detector.image_size[1]))
                if anomaly_map.shape != expected_shape or not np.isfinite(anomaly_map).all():
                    raise BuildError("PatchCore produced an invalid validation map")
                score_chunks.append(torch.from_numpy(anomaly_map.reshape(-1).copy()))
            del images, features, results
    if not score_chunks:
        raise BuildError("no normal validation maps were produced")
    return torch.cat(score_chunks)


def _write_progress(root: Path, manifest: dict[str, Any]) -> None:
    manifest["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["artifact_files"] = _artifact_records(root, manifest.get("category_results", {}))
    _write_json(root / "manifest.json", manifest)
    _write_json(
        root / "progress.json",
        {
            "bundle_id": manifest["bundle_id"],
            "build_status": manifest["build_status"],
            "completed_categories": [
                category
                for category, result in manifest.get("category_results", {}).items()
                if result.get("status") == "complete"
            ],
            "updated_at_utc": manifest["updated_at_utc"],
        },
    )


def _validate_resume(root: Path, config_hash: str) -> dict[str, Any]:
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise BuildError("existing output has no builder manifest; refusing to reuse it")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("build_status") == "complete":
        raise BuildError("completed artifact bundles are immutable and cannot be overwritten")
    if manifest.get("configuration_sha256") != config_hash:
        raise BuildError("resume configuration identity differs from the incomplete bundle")
    for category, result in manifest.get("category_results", {}).items():
        if result.get("status") != "complete":
            continue
        for relative in (result.get("coreset_path"), result.get("metadata_path"), result.get("threshold_path")):
            if not relative:
                raise BuildError("completed category checkpoint is missing a file reference")
            path = _safe_artifact_path(root, relative)
            expected = manifest.get("artifact_files", {}).get(relative)
            if not path.is_file() or not expected or sha256_file(path) != expected.get("sha256"):
                raise BuildError("completed category checkpoint hash failed; refusing to resume")
    return manifest


def build(args: argparse.Namespace) -> dict[str, Any]:
    config = BuildConfig(
        image_size=args.image_size,
        feature_layers=tuple(args.feature_layers),
        neighborhood_size=args.neighborhood_size,
        coreset_ratio=args.coreset_ratio,
        coreset_max_points=args.coreset_max_points,
        seed=args.seed,
        k=args.k,
        calibration_quantile=args.calibration_quantile,
        batch_size=args.batch_size,
        device=args.device,
    )
    config.validate()
    dataset_root = args.dataset_root.resolve()
    split_records, split_info = load_split(args.split_manifest, dataset_root, args.candidate_manifest)
    if len(split_info["categories"]) != EXPECTED_CATEGORY_COUNT:
        raise BuildError("this frozen MVTec candidate requires the 15 supported categories")
    estimate = resource_estimate(split_records, config)
    preflight = _resource_preflight(estimate, args.artifact_dir)
    if args.artifact_dir.resolve().is_relative_to(dataset_root):
        raise BuildError("artifact output must be outside the raw dataset")
    if args.processed_root is not None:
        processed_root = args.processed_root.resolve()
        if processed_root.is_relative_to(dataset_root) or processed_root == args.artifact_dir.resolve():
            raise BuildError("processed cache must be separate from the raw dataset and artifact bundle")
    else:
        processed_root = None

    print(
        "preflight "
        + json.dumps(
            {
                "categories": len(split_info["categories"]),
                "train_images": sum(v["train"] for v in split_info["counts_by_category"].values()),
                "validation_images": sum(v["validation"] for v in split_info["counts_by_category"].values()),
                "largest_category": max(estimate["categories"], key=lambda c: estimate["categories"][c]["training_images"]),
                "largest_descriptor_peak_gib": estimate["largest_category_descriptor_extract_peak_bytes"] / (1 << 30),
                "estimated_coreset_storage_gib": estimate["final_coreset_storage_bytes_estimate"] / (1 << 30),
                "free_ram_gib": preflight["available_ram_bytes"] / (1 << 30),
                "free_output_disk_gib": preflight["output_volume_free_bytes"] / (1 << 30),
            },
            sort_keys=True,
        ),
        flush=True,
    )

    print("auditing train/validation decoded pixels only", flush=True)
    duplicate_audit = audit_decoded_split_duplicates(split_records, dataset_root, config.image_size)
    if duplicate_audit["cross_train_validation_duplicate_count"]:
        raise BuildError("decoded-pixel duplicates cross the frozen train/validation boundary")
    inventory, source_inventory_sha = _source_inventory(split_records)

    config_payload = config.as_json()
    config_payload["split_manifest_sha256"] = split_info["split_manifest_sha256"]
    config_payload["split_membership_sha256"] = split_info["split_membership_sha256"]
    config_payload["source_inventory_sha256"] = source_inventory_sha
    config_hash = _canonical_sha256(config_payload)
    output = args.artifact_dir.resolve()
    if output.exists():
        if not args.resume:
            raise BuildError("artifact output already exists; use a unique path or explicit --resume")
        manifest = _validate_resume(output, config_hash)
    else:
        if args.resume:
            raise BuildError("--resume requested but output directory does not exist")
        output.mkdir(parents=True, exist_ok=False)
        (output / "categories").mkdir()
        with (output / "split_membership.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=("category", "split", "relative_path", "source_sha256"))
            writer.writeheader()
            hashes = {row["relative_path"]: row["sha256"] for row in inventory}
            for row in split_info["portable_records"]:
                writer.writerow({**row, "source_sha256": hashes[row["relative_path"]]})
        _write_json(output / "build_configuration.json", config_payload)
        _write_json(output / "source_inventory.json", inventory)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "bundle_id": output.name,
            "build_status": "building",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_git_commit": _git_commit(),
            "model": {"name": config.model_name, "revision": config.model_revision},
            "preprocessing": {
                "rgb_conversion": "PIL RGB",
                "resize": "Lanczos",
                "image_size": [config.image_size, config.image_size],
                "normalization_mean": list(config.mean),
                "normalization_std": list(config.std),
                "padding": "replicate bottom/right to patch-size multiple",
                "patch_size": [14, 14],
                "patch_grid": [math.ceil(config.image_size / config.patch_size)] * 2,
                "patch_count": math.ceil(config.image_size / config.patch_size) ** 2,
            },
            "feature_layers": list(config.feature_layers),
            "feature_dimension_per_layer": 768,
            "feature_dimension": len(config.feature_layers) * 768,
            "coreset": {
                "ratio": config.coreset_ratio,
                "max_points_per_category": config.coreset_max_points,
                "seed": config.seed,
                "selection": "existing select_coreset; seeded candidate sampling and existing bounded-memory fallback",
            },
            "scoring": {"method": "exact Euclidean nearest-neighbor", "k": config.k},
            "calibration": {"method": "normal-only pixel-score quantile", "quantile": config.calibration_quantile, "split": "known_normal_validation"},
            "categories": split_info["categories"],
            "split_manifest_sha256": split_info["split_manifest_sha256"],
            "split_membership_sha256": split_info["split_membership_sha256"],
            "historical_benchmark_split_sha256": args.historical_split_sha256,
            "matches_historical_benchmark_split": bool(
                args.historical_split_sha256 and args.historical_split_sha256 == split_info["split_manifest_sha256"]
            ),
            "counts_by_category": split_info["counts_by_category"],
            "source_inventory_sha256": source_inventory_sha,
            "frozen_candidate_manifest_sha256": sha256_file(args.candidate_manifest),
            "configuration_sha256": config_hash,
            "decoded_duplicate_audit": duplicate_audit,
            "resource_estimate": estimate,
            "resource_preflight": preflight,
            "category_results": {},
            "artifact_files": {},
        }
        _write_json(output / "manifest.json", manifest)

    torch, encoder, PatchCoreDetector, patchcore_config = _load_runtime(config, args.torch_hub_cache.resolve(), output)
    torch.set_grad_enabled(False)
    torch.set_num_threads(max(1, min(os.cpu_count() or 1, 4)))
    from mvtec_system.anomaly.thresholds import calibrate_category_pixel_thresholds
    from mvtec_system.core.dinov2 import image_tensor

    train_by_category = {
        category: sorted((record for record in split_records if record["category"] == category and record["split"] == "train"), key=lambda r: r["relative_path"])
        for category in split_info["categories"]
    }
    val_by_category = {
        category: sorted((record for record in split_records if record["category"] == category and record["split"] == "validation"), key=lambda r: r["relative_path"])
        for category in split_info["categories"]
    }
    try:
        category_order = sorted(
            split_info["categories"], key=lambda category: (-len(train_by_category[category]), category)
        )
        category_limit = 1 if args.pilot_only else len(category_order)
        for category in category_order[:category_limit]:
            existing = manifest.get("category_results", {}).get(category, {})
            if existing.get("status") == "complete":
                print(f"resume verified category={category}", flush=True)
                continue
            started = time.perf_counter()
            detector = PatchCoreDetector(config=patchcore_config, k=config.k)
            with _processed_paths(train_by_category[category], dataset_root, config.image_size, processed_root) as train_paths:
                detector.fit(category, train_paths, encoder, batch_size=config.batch_size)
            patches_per_image = math.ceil(config.image_size / config.patch_size) ** 2
            feature_dim = len(config.feature_layers) * 768
            feature_count = len(train_by_category[category]) * patches_per_image
            expected_points = min(feature_count, max(1, round(feature_count * config.coreset_ratio)), config.coreset_max_points)
            training_membership_hash = _canonical_sha256(
                sorted(record["relative_path"] for record in train_by_category[category])
            )
            base_result = {
                "status": "building_calibration",
                "training_images": len(train_by_category[category]),
                "validation_images": len(val_by_category[category]),
                "extracted_patch_count": feature_count,
                "coreset_points": int(detector.coreset.shape[0]),
                "feature_dimension": int(detector.coreset.shape[1]),
                "dtype": str(detector.coreset.dtype).replace("torch.", ""),
                "patch_grid": list(detector.patch_grid),
                "padded_size": list(detector.padded_size),
                "image_size": list(detector.image_size),
                "training_membership_sha256": training_membership_hash,
                "coreset_path": f"categories/{category}/coreset.pt",
                "metadata_path": f"categories/{category}/metadata.json",
                "threshold_path": f"categories/{category}/pixel_threshold.json",
            }
            if int(detector.coreset.shape[0]) != expected_points or int(detector.coreset.shape[1]) != feature_dim:
                raise BuildError(f"coreset point selection diverged from the existing implementation ({category})")
            if detector.coreset.dtype != torch.float32 or not bool(torch.isfinite(detector.coreset).all()):
                raise BuildError(f"coreset tensor is invalid ({category})")
            temporary_category, staged_detector = _stage_detector(output, category, detector, feature_dim)
            del detector
            started_calibration = time.perf_counter()
            try:
                scores = _pixel_scores(staged_detector, encoder, val_by_category[category], dataset_root, config)
                calibration = calibrate_category_pixel_thresholds(
                    {category: scores}, target_acceptance_rate=config.calibration_quantile
                )
                threshold_entry = calibration["categories"][category]
                threshold_value = float(threshold_entry["threshold"])
                if not math.isfinite(threshold_value):
                    raise BuildError(f"pixel threshold is non-finite ({category})")
                threshold_payload = {
                    "artifact_version": "v1",
                    "threshold_type": "pixel_level",
                    "calibration_split": "known_normal_validation",
                    "target_acceptance_rate": config.calibration_quantile,
                    "categories": {category: threshold_entry},
                    "protocol": calibration["protocol"],
                }
                metadata = {
                    **base_result,
                    "status": "complete",
                    "pixel_threshold": threshold_entry,
                    "validation_pixel_count": int(scores.numel()),
                    "validation_score_sha256": hashlib.sha256(scores.numpy().tobytes()).hexdigest(),
                    "calibration_seconds": time.perf_counter() - started_calibration,
                }
                category_dir = _commit_category_directory(
                    output, category, temporary_category, metadata, threshold_payload
                )
            except Exception:
                shutil.rmtree(temporary_category, ignore_errors=True)
                raise
            elapsed = time.perf_counter() - started
            current_rss, peak_rss = _process_memory()
            result = {
                **base_result,
                "status": "complete",
                "coreset_file_bytes": (category_dir / "coreset.pt").stat().st_size,
                "coreset_file_sha256": sha256_file(category_dir / "coreset.pt"),
                "metadata_file_sha256": sha256_file(category_dir / "metadata.json"),
                "threshold_file_sha256": sha256_file(category_dir / "pixel_threshold.json"),
                "pixel_threshold": threshold_value,
                "validation_pixel_count": int(scores.numel()),
                "build_and_calibration_seconds": elapsed,
                "observed_process_rss_bytes": current_rss,
                "observed_peak_process_rss_bytes": peak_rss,
            }
            manifest.setdefault("category_results", {})[category] = result
            del scores, staged_detector
            if config.device == "cpu":
                import gc
                gc.collect()
            _write_progress(output, manifest)
            print(
                f"category complete={category} train={result['training_images']} val={result['validation_images']} "
                f"patches={result['extracted_patch_count']} coreset={result['coreset_points']} "
                f"threshold={result['pixel_threshold']:.8g} seconds={elapsed:.1f}",
                flush=True,
            )

        if args.pilot_only:
            pilot_category = category_order[0]
            sample = val_by_category[pilot_category][0]
            detector = PatchCoreDetector(config=patchcore_config, k=config.k).load(output / "categories" / pilot_category)
            started = time.perf_counter()
            with _processed_paths([sample], dataset_root, config.image_size, processed_root) as paths:
                images = torch.stack([image_tensor(paths[0], encoder.config)])
                features = encoder.forward(images)
                smoke = detector.predict_batch(features)[0]
                anomaly_map = np.asarray(smoke.anomaly_map, dtype=np.float32)
                del images, features
            if anomaly_map.shape != (config.image_size, config.image_size) or not np.isfinite(anomaly_map).all():
                raise BuildError(f"pilot validation smoke map is invalid ({pilot_category})")
            pilot = {
                "status": "passed",
                "category": pilot_category,
                "training_images": len(train_by_category[pilot_category]),
                "validation_images": len(val_by_category[pilot_category]),
                "map_shape": list(anomaly_map.shape),
                "map_finite": True,
                "inference_latency_seconds": time.perf_counter() - started,
                "process_rss_bytes": _process_memory()[0],
                "peak_process_rss_bytes": _process_memory()[1],
            }
            _write_json(output / "pilot_results.json", pilot)
            manifest["pilot_status"] = "passed"
            manifest["pilot_category"] = pilot_category
            manifest["build_status"] = "partial"
            _write_progress(output, manifest)
            verification = _verify_category_checkpoint(output, manifest, pilot_category)
            return {"manifest": manifest, "verification": verification, "smoke_results": {pilot_category: pilot}, "output": output}

        pixel_thresholds = {
            "artifact_version": "v1",
            "threshold_type": "pixel_level",
            "calibration_split": "known_normal_validation",
            "target_acceptance_rate": config.calibration_quantile,
            "categories": {
                category: manifest["category_results"][category]["pixel_threshold"]
                and json.loads((output / manifest["category_results"][category]["threshold_path"]).read_text(encoding="utf-8"))["categories"][category]
                for category in split_info["categories"]
            },
            "protocol": {
                "strategy": "normal_only_quantile",
                "score_aggregation": "all_pixels_in_normal_validation_maps",
                "test_labels_used": False,
                "decision_rule": "score >= threshold -> anomalous pixel; threshold does not set image GOOD/DEFECT",
            },
        }
        _write_json(output / "pixel_thresholds.json", pixel_thresholds)
        manifest["build_status"] = "smoke_testing"
        manifest["pixel_thresholds_path"] = "pixel_thresholds.json"
        _write_progress(output, manifest)
        verify_bundle(output, require_complete=False)

        smoke_results = {}
        for category in split_info["categories"]:
            sample = val_by_category[category][0]
            detector = PatchCoreDetector(config=patchcore_config, k=config.k).load(output / "categories" / category)
            detector.validate_artifacts()
            started = time.perf_counter()
            with _processed_paths([sample], dataset_root, config.image_size, processed_root) as paths:
                images = torch.stack([image_tensor(paths[0], encoder.config)])
                features = encoder.forward(images)
                result = detector.predict_batch(features)[0]
                anomaly_map = np.asarray(result.anomaly_map, dtype=np.float32)
                del images, features
            if anomaly_map.shape != (config.image_size, config.image_size) or not np.isfinite(anomaly_map).all():
                raise BuildError(f"validation smoke map is invalid ({category})")
            threshold = pixel_thresholds["categories"][category]["threshold"]
            if not math.isfinite(float(threshold)):
                raise BuildError(f"validation smoke threshold is invalid ({category})")
            smoke_results[category] = {
                "status": "passed",
                "sample_relative_path": sample["relative_path"],
                "map_shape": list(anomaly_map.shape),
                "map_finite": True,
                "pixel_threshold": float(threshold),
                "inference_latency_seconds": time.perf_counter() - started,
            }
            del detector, result, anomaly_map
            print(f"smoke passed={category} latency={smoke_results[category]['inference_latency_seconds']:.3f}s", flush=True)

        _write_json(output / "validation_smoke_results.json", smoke_results)
        manifest["validation_smoke_status"] = "passed"
        manifest["validation_smoke_results_path"] = "validation_smoke_results.json"
        manifest["build_status"] = "complete"
        manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        _write_progress(output, manifest)
        verification = verify_bundle(output, require_complete=True)
        _write_json(output / "integrity_verification.json", verification)
        manifest["artifact_files"] = _artifact_records(output, manifest.get("category_results", {}))
        manifest["artifact_files"]["integrity_verification.json"] = {
            "bytes": (output / "integrity_verification.json").stat().st_size,
            "sha256": sha256_file(output / "integrity_verification.json"),
        }
        _write_json(output / "manifest.json", manifest)
        final_verification = verify_bundle(output, require_complete=True)
        return {
            "manifest": manifest,
            "verification": final_verification,
            "smoke_results": smoke_results,
            "output": output,
        }
    except Exception as error:
        manifest["build_status"] = "partial"
        manifest["last_error_type"] = type(error).__name__
        manifest["last_error_summary"] = "Build stopped; inspect local terminal diagnostics before resume."
        try:
            _write_progress(output, manifest)
        except Exception:
            pass
        raise


def _parse_layers(value: str) -> tuple[int, ...]:
    try:
        return tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError("layers must be comma-separated integer block indices") from error


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--torch-hub-cache", type=Path, required=True)
    parser.add_argument("--processed-root", type=Path, default=None)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--feature-layers", type=_parse_layers, default=(5, 8, 11))
    parser.add_argument("--neighborhood-size", type=int, default=3)
    parser.add_argument("--coreset-ratio", type=float, default=0.10)
    parser.add_argument("--coreset-max-points", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--calibration-quantile", type=float, default=0.99)
    parser.add_argument("--historical-split-sha256", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pilot-only", action="store_true", help="build the largest training category and its validation smoke only")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    try:
        result = build(args)
    except (BuildError, OSError, ValueError, RuntimeError) as error:
        print(f"BLOCKED: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    summary = {
        "artifact_dir_name": result["output"].name,
        "bundle_status": result["manifest"]["build_status"],
        "categories": len(result["manifest"]["categories"]),
        "verified_files": result["verification"].get(
            "verified_files", result["verification"].get("verified_category_files", 0)
        ),
        "verified_bytes": result["verification"].get("verified_bytes"),
        "smoke_tests_passed": len(result["smoke_results"]),
        "manifest_sha256": result["verification"].get("manifest_sha256"),
    }
    print("COMPLETE " + json.dumps(summary, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
