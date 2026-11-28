#!/usr/bin/env python3
"""Read-only structural or SHA-256 verification for production artifacts.

This utility intentionally does not import torch, load tensor payloads, load
DINOv2, or run inference. A preflight checks metadata and file sizes only;
``--full`` streams every declared file through SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import sys
from typing import Any


FROZEN_CANDIDATE_NAME = "mvtec_ad_candidate_20261126T153603Z"
FROZEN_MANIFEST_SHA256 = "3ad11213e92beaef35ab7d384dc2edb9cea4eb18732ce9b9a9255bd907f5218d"
MODEL_REVISION = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
MODEL_NAME = "dinov2_vitb14"
CATEGORIES = (
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
    "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
)
ALLOWED_ROOT_FILES = {"artifact_manifest.json", "run_status.json"}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class VerificationError(ValueError):
    """A structural or integrity validation failed."""


def _safe_manifest_path(root: Path, raw_path: str) -> Path:
    if not isinstance(raw_path, str) or not raw_path:
        raise VerificationError("manifest contains an empty or non-string artifact path")
    posix = PurePosixPath(raw_path)
    windows = PureWindowsPath(raw_path)
    if posix.is_absolute() or windows.is_absolute() or windows.drive or ".." in posix.parts:
        raise VerificationError(f"manifest path is absolute or escapes the artifact root: {raw_path!r}")
    if "\\" in raw_path or raw_path in {".", ""}:
        raise VerificationError(f"manifest path must use a normalized relative POSIX path: {raw_path!r}")
    candidate = root.joinpath(*posix.parts)
    resolved_root = root.resolve()
    resolved_candidate = candidate.resolve(strict=False)
    if not resolved_candidate.is_relative_to(resolved_root):
        raise VerificationError(f"manifest path escapes the artifact root: {raw_path!r}")
    if candidate.is_symlink():
        raise VerificationError(f"symlinked artifact files are not accepted: {raw_path!r}")
    return candidate


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def torch_hub_cache_dir(environ: dict[str, str] | None = None, home: Path | None = None) -> Path:
    """Resolve torch.hub's default cache location without importing torch."""
    env = os.environ if environ is None else environ
    if env.get("TORCH_HOME"):
        torch_home = Path(env["TORCH_HOME"]).expanduser()
    else:
        cache_home = Path(env.get("XDG_CACHE_HOME", str((home or Path.home()) / ".cache"))).expanduser()
        torch_home = cache_home / "torch"
    return torch_home / "hub"


def check_dinov2_cache(cache_dir: Path) -> list[str]:
    expected = (
        cache_dir / f"facebookresearch_dinov2_{MODEL_REVISION}",
        cache_dir / "checkpoints" / f"{MODEL_NAME}_pretrain.pth",
    )
    return [str(path) for path in expected if not path.exists()]


def verify_artifact_dir(
    artifact_dir: str | Path,
    *,
    full: bool = False,
    expected_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    root = Path(artifact_dir).expanduser().resolve()
    if not root.is_dir():
        raise VerificationError(f"artifact directory does not exist: {root}")
    manifest_path = root / "artifact_manifest.json"
    if not manifest_path.is_file():
        raise VerificationError(f"required artifact manifest is missing: {manifest_path}")
    try:
        raw_manifest = manifest_path.read_bytes()
        manifest = json.loads(raw_manifest.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise VerificationError(f"artifact manifest is unreadable JSON: {exc}") from exc
    if not isinstance(manifest, dict):
        raise VerificationError("artifact manifest root must be a JSON object")
    if manifest.get("artifact_version") != "production-candidate-v1":
        raise VerificationError("unsupported artifact_version; expected production-candidate-v1")
    if manifest.get("status") != "complete":
        raise VerificationError("manifest status is not 'complete'")
    if manifest.get("serving_mode") != "classifier_router_plus_exact_knn":
        raise VerificationError("manifest serving_mode does not match the unified production pipeline")

    actual_manifest_hash = hashlib.sha256(raw_manifest).hexdigest()
    expected_hash = expected_manifest_sha256
    if expected_hash is None and root.name == FROZEN_CANDIDATE_NAME:
        expected_hash = FROZEN_MANIFEST_SHA256
    if expected_hash is not None:
        if not SHA256_RE.fullmatch(expected_hash):
            raise VerificationError("expected manifest SHA-256 must contain 64 lowercase hexadecimal characters")
        if actual_manifest_hash != expected_hash:
            raise VerificationError(
                f"manifest identity mismatch: expected {expected_hash}, got {actual_manifest_hash}"
            )

    encoder = manifest.get("encoder")
    if not isinstance(encoder, dict):
        raise VerificationError("manifest encoder metadata is missing or malformed")
    encoder_expectations = {
        "model_name": MODEL_NAME,
        "model_revision": MODEL_REVISION,
        "patch_feature_key": "x_norm_patchtokens",
        "global_feature_key": "x_norm_clstoken",
        "image_size": [256, 256],
    }
    mismatches = [key for key, value in encoder_expectations.items() if encoder.get(key) != value]
    if mismatches:
        raise VerificationError("encoder metadata mismatch: " + ", ".join(mismatches))

    mapping = manifest.get("category_mapping")
    if not isinstance(mapping, dict) or set(mapping) != set(CATEGORIES):
        raise VerificationError("manifest category_mapping must contain exactly the 15 supported MVTec categories")
    if sorted(mapping.values()) != list(range(len(CATEGORIES))):
        raise VerificationError("manifest category_mapping indexes must be unique and contiguous from zero")
    config = manifest.get("configuration")
    if not isinstance(config, dict) or config.get("feature_bank_categories") != list(CATEGORIES):
        raise VerificationError("manifest feature_bank_categories does not match the supported categories")

    entries = manifest.get("artifact_files")
    if not isinstance(entries, dict) or not entries:
        raise VerificationError("manifest artifact_files must be a non-empty object")
    if expected_hash is not None and len(entries) != 43:
        raise VerificationError(f"frozen candidate must declare exactly 43 files; found {len(entries)}")

    normalized: dict[str, tuple[Path, dict[str, Any]]] = {}
    for raw_path, metadata in entries.items():
        path = _safe_manifest_path(root, raw_path)
        key = PurePosixPath(raw_path).as_posix()
        if key in normalized or key in ALLOWED_ROOT_FILES:
            raise VerificationError(f"duplicate or reserved manifest path: {raw_path!r}")
        if not isinstance(metadata, dict):
            raise VerificationError(f"artifact metadata must be an object: {raw_path}")
        size = metadata.get("bytes")
        expected_sha = metadata.get("sha256")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise VerificationError(f"invalid byte count for artifact: {raw_path}")
        if not isinstance(expected_sha, str) or not SHA256_RE.fullmatch(expected_sha):
            raise VerificationError(f"invalid SHA-256 for artifact: {raw_path}")
        normalized[key] = (path, metadata)

    required = {
        "classifier/classifier.pt",
        "classifier/class_mapping.json",
        "embeddings/train_embeddings.pt",
        "calibration.json",
    }
    image_threshold = next(
        (name for name in (
            "thresholds/exact_first/image_thresholds.json",
            "thresholds/exact_knn/image_thresholds.json",
            "image_thresholds.json",
        ) if name in normalized),
        None,
    )
    if image_threshold is None:
        raise VerificationError("required image-level threshold JSON is missing from the manifest")
    required.add(image_threshold)
    for category in CATEGORIES:
        required.add(f"feature_banks/{category}/feature_bank.pt")
        required.add(f"feature_banks/{category}/bank_metadata.json")
    missing_required = sorted(required - normalized.keys())
    if missing_required:
        raise VerificationError("required serving artifacts missing from manifest: " + ", ".join(missing_required))
    for root_file in ALLOWED_ROOT_FILES:
        path = root / root_file
        if not path.is_file():
            raise VerificationError(f"required root-level artifact is missing: {root_file}")
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise VerificationError(f"root-level artifact escapes artifact directory: {root_file}")

    try:
        class_mapping = json.loads((root / "classifier/class_mapping.json").read_text(encoding="utf-8"))
        calibration = json.loads((root / "calibration.json").read_text(encoding="utf-8"))
        thresholds = json.loads((root / image_threshold).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise VerificationError(f"required serving metadata is unreadable JSON: {exc}") from exc
    if not isinstance(class_mapping, dict) or class_mapping.get("category_to_index") != mapping:
        raise VerificationError("classifier mapping does not match the manifest category_mapping")
    if not isinstance(calibration, dict) or calibration.get("class_mapping") != mapping:
        raise VerificationError("calibration class_mapping does not match the manifest")
    threshold_categories = thresholds.get("categories") if isinstance(thresholds, dict) else None
    if (
        not isinstance(threshold_categories, dict)
        or thresholds.get("threshold_type") != "image_level"
        or not set(CATEGORIES).issubset(threshold_categories)
    ):
        raise VerificationError("image threshold artifact is malformed or lacks supported categories")

    failures: list[str] = []
    verified = 0
    for relative, (path, metadata) in sorted(normalized.items()):
        if not path.is_file():
            failures.append(f"MISSING {relative}")
            continue
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            failures.append(f"PATH_ESCAPE {relative}")
            continue
        actual_size = path.stat().st_size
        if actual_size != metadata["bytes"]:
            failures.append(f"SIZE_MISMATCH {relative}: expected {metadata['bytes']}, got {actual_size}")
            continue
        if full:
            actual_sha = _sha256(path)
            if actual_sha != metadata["sha256"]:
                failures.append(f"SHA256_MISMATCH {relative}: expected {metadata['sha256']}, got {actual_sha}")
                continue
        verified += 1

    expected_files = set(normalized) | ALLOWED_ROOT_FILES
    actual_files = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
    }
    unexpected = sorted(actual_files - expected_files)
    missing_unlisted = sorted(expected_files - actual_files)
    failures.extend(f"UNEXPECTED {name}" for name in unexpected)
    failures.extend(f"MISSING {name}" for name in missing_unlisted)
    if failures:
        raise VerificationError("artifact verification failed:\n- " + "\n- ".join(failures))

    return {
        "artifact_dir": str(root),
        "manifest_sha256": actual_manifest_hash,
        "expected_manifest_sha256": expected_hash,
        "manifest_identity_verified": expected_hash is not None,
        "declared_files": len(normalized),
        "verified_files": verified,
        "verification_mode": "full_sha256" if full else "metadata_and_size_preflight",
        "total_bytes": sum(metadata["bytes"] for _, metadata in normalized.values()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", required=True, type=Path, help="explicit candidate directory")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--preflight", action="store_true", help="check structure, paths, sizes and manifest identity only")
    modes.add_argument("--full", action="store_true", help="stream SHA-256 over every declared artifact")
    parser.add_argument("--expected-manifest-sha256", help="expected manifest identity for a relocated/custom path")
    parser.add_argument("--check-dinov2-cache", action="store_true", help="check pinned local Torch Hub files without importing torch")
    args = parser.parse_args(argv)
    try:
        result = verify_artifact_dir(
            args.artifact_dir,
            full=args.full,
            expected_manifest_sha256=args.expected_manifest_sha256,
        )
        if args.check_dinov2_cache:
            missing = check_dinov2_cache(torch_hub_cache_dir())
            if missing:
                raise VerificationError(
                    "pinned DINOv2 local cache is incomplete (no download attempted): " + ", ".join(missing)
                )
            result["dinov2_cache"] = "pinned repository and checkpoint present"
        print(json.dumps(result, indent=2))
        if not args.full:
            print("NOTE: this was not cryptographic verification of artifact payloads; use --full explicitly.")
        return 0
    except VerificationError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
