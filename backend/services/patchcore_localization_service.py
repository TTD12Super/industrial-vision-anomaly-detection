"""Opt-in raw PatchCore localization over the frozen category artifact bundle."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
import hashlib
import json
import logging
from pathlib import Path
from pathlib import PurePosixPath, PureWindowsPath
import shutil
import tempfile
import threading
import time
from typing import Any

import numpy as np
from PIL import Image
import torch

from mvtec_system import DINOv2Config, SharedDINOv2, image_tensor
from mvtec_system.anomaly.detectors import PatchCoreDetector
from mvtec_system.anomaly.multi_layer import MultiLayerConfig
from mvtec_system.data.preprocessing import preprocess_image
from scripts.build_patchcore_localization_artifacts import (
    SCHEMA_VERSION,
    verify_bundle,
)

logger = logging.getLogger(__name__)

EXPECTED_PATCHCORE_MANIFEST_SHA256 = (
    "a943425d5b6cdeea2228f8a2f6dfe04544b0be337680050dc1c241992e8042f3"
)
EXPECTED_DINO_REVISION = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_artifact_path(root: Path, relative: str) -> Path:
    """Resolve a manifest path while rejecting traversal and symlink components."""

    if not isinstance(relative, str) or not relative.strip():
        raise ValueError("manifest artifact path is empty")
    posix = PurePosixPath(relative)
    windows = PureWindowsPath(relative)
    if (
        posix.is_absolute()
        or windows.is_absolute()
        or windows.drive
        or ".." in posix.parts
        or "." in posix.parts
    ):
        raise ValueError("manifest artifact path escapes the bundle")
    resolved_root = root.resolve()
    candidate = resolved_root.joinpath(*posix.parts)
    current = resolved_root
    for part in posix.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("manifest artifact path contains a symlink")
    resolved = candidate.resolve()
    if not resolved.is_relative_to(resolved_root):
        raise ValueError("manifest artifact path escapes the bundle")
    return resolved


@dataclass(frozen=True)
class LocalizationResult:
    """Task 1.4-ready internal localization record; not a public API schema."""

    method: str
    status: str
    anomaly_map: np.ndarray | None = None
    pixel_threshold: float | None = None
    duration_ms: float | None = None
    artifact_manifest_sha256: str | None = None
    error_type: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class PatchCoreLocalizationService:
    """Validate bundle metadata once and keep at most one category coreset hot."""

    def __init__(
        self,
        artifact_root: str | Path,
        *,
        expected_manifest_sha256: str | None = EXPECTED_PATCHCORE_MANIFEST_SHA256,
        max_cached_categories: int = 1,
        detector_factory=PatchCoreDetector,
        bundle_verifier=verify_bundle,
    ) -> None:
        if max_cached_categories != 1:
            raise ValueError("Raw PatchCore currently supports a one-category cache only.")
        self.artifact_root = Path(artifact_root).resolve()
        self.expected_manifest_sha256 = expected_manifest_sha256
        self.detector_factory = detector_factory
        self.bundle_verifier = bundle_verifier
        self._lock = threading.RLock()
        self._initialized = False
        self._ready = False
        self._error_type: str | None = None
        self._manifest: dict[str, Any] = {}
        self._build_config: dict[str, Any] = {}
        self._thresholds: dict[str, Any] = {}
        self._categories: tuple[str, ...] = ()
        self._cache: OrderedDict[str, PatchCoreDetector] = OrderedDict()

    @property
    def categories(self) -> tuple[str, ...]:
        return self._categories

    @property
    def manifest_sha256(self) -> str | None:
        return self._manifest.get("manifest_sha256")

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "ready": self._ready,
                "status": "ready" if self._ready else "not_ready",
                "categories": list(self._categories),
                "artifact_manifest_sha256": self.manifest_sha256,
                "cached_category": next(iter(self._cache), None),
                "error_type": self._error_type,
            }

    def initialize(self) -> bool:
        """Verify all declared bundle hashes and compatibility without retaining coresets."""

        with self._lock:
            if self._initialized:
                return self._ready
            self._initialized = True
            try:
                verification = self.bundle_verifier(self.artifact_root, require_complete=True)
                manifest_path = self.artifact_root / "manifest.json"
                manifest_bytes = manifest_path.read_bytes()
                manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
                if self.expected_manifest_sha256 and manifest_sha != self.expected_manifest_sha256:
                    raise ValueError("manifest identity does not match the approved bundle")
                manifest = json.loads(manifest_bytes)
                if manifest.get("schema_version") != SCHEMA_VERSION:
                    raise ValueError("unsupported PatchCore manifest schema")
                if manifest.get("build_status") != "complete":
                    raise ValueError("PatchCore artifact bundle is incomplete")
                if verification.get("manifest_sha256") != manifest_sha:
                    raise ValueError("verified manifest identity changed during validation")
                build_config = json.loads(
                    (self.artifact_root / "build_configuration.json").read_text(encoding="utf-8")
                )
                self._validate_configuration(manifest, build_config)
                categories = manifest.get("categories")
                if (
                    not isinstance(categories, list)
                    or not categories
                    or any(not isinstance(value, str) or not value for value in categories)
                    or len(set(categories)) != len(categories)
                ):
                    raise ValueError("manifest category inventory is invalid")
                thresholds_path = _safe_artifact_path(
                    self.artifact_root, manifest.get("pixel_thresholds_path", "")
                )
                thresholds = json.loads(thresholds_path.read_text(encoding="utf-8"))
                if (
                    thresholds.get("threshold_type") != "pixel_level"
                    or thresholds.get("calibration_split") != "known_normal_validation"
                    or set(thresholds.get("categories", {})) != set(categories)
                ):
                    raise ValueError("pixel threshold calibration is incompatible")
                for category in categories:
                    entry = manifest.get("category_results", {}).get(category)
                    if not isinstance(entry, dict):
                        raise ValueError("category metadata is missing")
                    for field in ("coreset_path", "metadata_path", "threshold_path"):
                        _safe_artifact_path(self.artifact_root, entry.get(field, ""))
                    threshold = thresholds["categories"][category].get("threshold")
                    if not isinstance(threshold, (int, float)) or not np.isfinite(float(threshold)):
                        raise ValueError("category pixel threshold is invalid")
                self._manifest = {**manifest, "manifest_sha256": manifest_sha}
                self._build_config = build_config
                self._thresholds = thresholds
                self._categories = tuple(categories)
                self._ready = True
                self._error_type = None
            except Exception as exc:
                self._ready = False
                self._error_type = type(exc).__name__
                logger.warning("PatchCore localization unavailable (%s).", self._error_type)
            return self._ready

    @staticmethod
    def _validate_configuration(manifest: dict[str, Any], config: dict[str, Any]) -> None:
        preprocessing = manifest.get("preprocessing", {})
        expected = {
            "model_name": "dinov2_vitb14",
            "model_revision": EXPECTED_DINO_REVISION,
            "image_size": 320,
            "patch_size": 14,
            "feature_layers": [5, 8, 11],
            "neighborhood_size": 3,
            "k": 1,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "normalization": "ImageNet mean/std",
            "resize": "Lanczos",
            "rgb_conversion": "PIL RGB",
            "padding": "replicate bottom/right to patch-size multiple",
            "local_aggregation": "existing normalized 3x3 average neighborhood",
            "scoring": "exact Euclidean nearest neighbor, k=1",
            "map_interpolation": "existing bilinear interpolation then crop to image size",
            "heatmap_refiner": "none",
        }
        if any(config.get(key) != value for key, value in expected.items()):
            raise ValueError("PatchCore build configuration differs from the reviewed recipe")
        if manifest.get("feature_dimension") != 2304:
            raise ValueError("PatchCore descriptor dimension is incompatible")
        if (
            preprocessing.get("image_size") != [320, 320]
            or preprocessing.get("patch_size") != [14, 14]
            or preprocessing.get("patch_grid") != [23, 23]
            or preprocessing.get("patch_count") != 529
            or preprocessing.get("normalization_mean") != expected["mean"]
            or preprocessing.get("normalization_std") != expected["std"]
            or preprocessing.get("resize") != "Lanczos"
            or preprocessing.get("rgb_conversion") != "PIL RGB"
            or preprocessing.get("padding") != expected["padding"]
        ):
            raise ValueError("PatchCore preprocessing geometry is incompatible")

    def _load_category(self, category: str) -> PatchCoreDetector:
        if category not in self._categories:
            raise KeyError("category is not present in the validated PatchCore bundle")
        cached = self._cache.get(category)
        if cached is not None:
            self._cache.move_to_end(category)
            return cached

        entry = self._manifest["category_results"][category]
        core_path = _safe_artifact_path(self.artifact_root, entry["coreset_path"])
        metadata_path = _safe_artifact_path(self.artifact_root, entry["metadata_path"])
        threshold_path = _safe_artifact_path(self.artifact_root, entry["threshold_path"])
        expected_files = self._manifest["artifact_files"]
        for path in (core_path, metadata_path, threshold_path):
            relative = path.relative_to(self.artifact_root.resolve()).as_posix()
            declared = expected_files.get(relative)
            if not declared or path.stat().st_size != declared.get("bytes"):
                raise ValueError("category artifact no longer matches its manifest")
            digest = _sha256_file(path)
            if digest != declared.get("sha256"):
                raise ValueError("category artifact integrity check failed")

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        category_threshold = json.loads(threshold_path.read_text(encoding="utf-8"))
        if (
            metadata.get("status") != "complete"
            or metadata.get("coreset_path") != entry["coreset_path"]
            or metadata.get("metadata_path") != entry["metadata_path"]
            or metadata.get("threshold_path") != entry["threshold_path"]
            or metadata.get("coreset_file_bytes") != entry.get("coreset_file_bytes")
            or metadata.get("coreset_file_sha256") != entry.get("coreset_file_sha256")
            or metadata.get("coreset_points") != entry.get("coreset_points")
            or metadata.get("feature_dimension") != entry.get("feature_dimension")
            or metadata.get("dtype") != entry.get("dtype")
            or metadata.get("patch_grid") != entry.get("patch_grid")
            or metadata.get("image_size") != entry.get("image_size")
            or metadata.get("padded_size") != entry.get("padded_size")
            or metadata.get("pixel_threshold") != self._thresholds["categories"][category]
        ):
            raise ValueError("category coreset metadata is incompatible")
        if category_threshold.get("categories", {}).get(category) != self._thresholds["categories"][category]:
            raise ValueError("category threshold metadata is incompatible")
        detector = self.detector_factory(
            MultiLayerConfig(
                layers=tuple(self._build_config["feature_layers"]),
                neighborhood_size=int(self._build_config["neighborhood_size"]),
                coreset_ratio=float(self._build_config["coreset_ratio"]),
                coreset_max_points=int(self._build_config["coreset_max_points"]),
                reduced_dim=100,
                covariance_regularization=0.01,
                seed=int(self._build_config["seed"]),
            ),
            k=1,
        )
        # Drop the previous category before materializing the next coreset.
        self._cache.clear()
        detector.load(core_path.parent)
        detector.validate_artifacts()
        if (
            detector.category != category
            or detector.coreset.dtype != torch.float32
            or tuple(detector.coreset.shape[1:]) != (2304,)
            or tuple(detector.patch_grid) != (23, 23)
            or tuple(detector.padded_size) != (322, 322)
            or tuple(detector.image_size) != (320, 320)
            or not bool(torch.isfinite(detector.coreset).all())
            or detector.config.layers != (5, 8, 11)
            or detector.config.neighborhood_size != 3
            or detector.k != 1
        ):
            raise ValueError("loaded category coreset tensor or geometry is incompatible")
        self._cache[category] = detector
        return detector

    def localize(
        self,
        image_path: str | Path,
        category: str,
        encoder: SharedDINOv2,
    ) -> LocalizationResult:
        """Run original-image 320px PatchCore without changing decision outputs."""

        started = time.perf_counter()
        with self._lock:
            if not self._ready and not self.initialize():
                return LocalizationResult("raw_patchcore", "unavailable", error_type=self._error_type)
            if category not in self._categories:
                return LocalizationResult("raw_patchcore", "unavailable", error_type="UnsupportedCategory")
            try:
                detector = self._load_category(category)
            except Exception as exc:
                error_type = type(exc).__name__
                logger.warning("PatchCore category unavailable (%s).", error_type)
                return LocalizationResult(
                    method="raw_patchcore",
                    status="unavailable",
                    artifact_manifest_sha256=self.manifest_sha256,
                    error_type=error_type,
                )
            try:
                with tempfile.TemporaryDirectory(prefix="inspectra-patchcore-infer-") as temporary:
                    root = Path(temporary)
                    raw_root = root / "raw"
                    raw_root.mkdir()
                    source_path = Path(image_path)
                    copied_source = raw_root / f"original{source_path.suffix or '.img'}"
                    shutil.copyfile(source_path, copied_source)
                    processed = preprocess_image(
                        copied_source,
                        raw_root,
                        root / "processed",
                        image_size=320,
                    )
                    config = DINOv2Config(
                        image_size=(320, 320),
                        mean=tuple(self._build_config["mean"]),
                        std=tuple(self._build_config["std"]),
                        feature_layers=tuple(self._build_config["feature_layers"]),
                    )
                    tensor = image_tensor(processed, config).unsqueeze(0)
                    features = encoder.forward_intermediate_at_size(
                        tensor, tuple(self._build_config["feature_layers"])
                    )
                    prediction = detector.predict(features)
                anomaly_map = np.asarray(prediction.anomaly_map)
                if (
                    anomaly_map.shape != (320, 320)
                    or anomaly_map.size == 0
                    or anomaly_map.dtype != np.float32
                    or not np.isfinite(anomaly_map).all()
                ):
                    raise ValueError("PatchCore produced an invalid localization map")
                threshold = float(self._thresholds["categories"][category]["threshold"])
                return LocalizationResult(
                    method="raw_patchcore",
                    status="success",
                    anomaly_map=anomaly_map,
                    pixel_threshold=threshold,
                    duration_ms=(time.perf_counter() - started) * 1000.0,
                    artifact_manifest_sha256=self.manifest_sha256,
                )
            except Exception as exc:
                error_type = type(exc).__name__
                logger.warning("PatchCore localization failed (%s).", error_type)
                return LocalizationResult(
                    method="raw_patchcore",
                    status="failed",
                    duration_ms=(time.perf_counter() - started) * 1000.0,
                    artifact_manifest_sha256=self.manifest_sha256,
                    error_type=error_type,
                )

    def close(self) -> None:
        """Release the active category coreset from memory."""

        with self._lock:
            self._cache.clear()
            self._ready = False
            self._initialized = False
