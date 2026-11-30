from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.build_patchcore_localization_artifacts import (  # noqa: E402
    BuildConfig,
    BuildError,
    _canonical_sha256,
    _safe_artifact_path,
    _validate_resume,
    load_split,
    resource_estimate,
    verify_bundle,
)


def _make_split_fixture(root: Path) -> tuple[Path, Path, Path]:
    dataset = root / "raw"
    image_dir = dataset / "widget" / "train" / "good"
    image_dir.mkdir(parents=True)
    for name in ("a.png", "b.png"):
        image = Image.new("RGB", (9, 7), color=(10, 30, 80 if name == "a.png" else 90))
        image.save(image_dir / name)
    split = root / "classification_split.csv"
    with split.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("image_path", "category", "split"))
        writer.writeheader()
        writer.writerow({"image_path": "/old/machine/mvtec_ad_processed/widget/train/good/a.png", "category": "widget", "split": "train"})
        writer.writerow({"image_path": "/old/machine/mvtec_ad_processed/widget/train/good/b.png", "category": "widget", "split": "validation"})
    candidate = root / "candidate_manifest.json"
    candidate.write_text(json.dumps({"category_mapping": {"widget": 0}}), encoding="utf-8")
    return dataset, split, candidate


def test_build_config_rejects_semantic_drift() -> None:
    BuildConfig().validate()
    with pytest.raises(BuildError):
        BuildConfig(neighborhood_size=2).validate()
    with pytest.raises(BuildError):
        BuildConfig(feature_layers=(8, 5)).validate()
    with pytest.raises(BuildError):
        BuildConfig(k=2).validate()


def test_split_manifest_resolves_processed_paths_to_raw_and_is_disjoint(tmp_path: Path) -> None:
    dataset, split_csv, candidate = _make_split_fixture(tmp_path)
    records, info = load_split(split_csv, dataset, candidate)
    assert len(records) == 2
    assert info["record_count"] == 2
    assert info["counts_by_category"] == {"widget": {"train": 1, "validation": 1}}
    assert info["split_membership_sha256"]["train"] != info["split_membership_sha256"]["validation"]
    assert all(record["source_path"].is_file() for record in records)


def test_split_manifest_rejects_duplicate_membership(tmp_path: Path) -> None:
    dataset, split_csv, candidate = _make_split_fixture(tmp_path)
    text = split_csv.read_text(encoding="utf-8")
    split_csv.write_text(text + "/old/machine/mvtec_ad_processed/widget/train/good/a.png,widget,validation\n", encoding="utf-8")
    with pytest.raises(BuildError, match="duplicate"):
        load_split(split_csv, dataset, candidate)


def test_split_manifest_rejects_missing_raw_image(tmp_path: Path) -> None:
    dataset, split_csv, candidate = _make_split_fixture(tmp_path)
    split_csv.write_text(
        "image_path,category,split\n/old/machine/mvtec_ad_processed/widget/train/good/missing.png,widget,train\n",
        encoding="utf-8",
    )
    with pytest.raises(BuildError):
        load_split(split_csv, dataset, candidate)


def test_resource_estimate_uses_split_counts_and_resolved_geometry(tmp_path: Path) -> None:
    dataset, split_csv, candidate = _make_split_fixture(tmp_path)
    records, _ = load_split(split_csv, dataset, candidate)
    estimate = resource_estimate(records, BuildConfig())
    assert estimate["patches_per_image"] == 529
    assert estimate["feature_dimension"] == 2304
    assert estimate["categories"]["widget"]["training_patch_descriptors"] == 529


def test_artifact_path_cannot_escape_bundle(tmp_path: Path) -> None:
    with pytest.raises(BuildError):
        _safe_artifact_path(tmp_path, "../outside.bin")
    with pytest.raises(BuildError):
        _safe_artifact_path(tmp_path, "C:/outside.bin")


def test_category_checkpoint_stages_on_artifact_volume(tmp_path: Path) -> None:
    class FakeDetector:
        config = object()
        k = 1

        def __init__(self, config=None, k=1):
            self.config = config
            self.k = k
            self.category = "widget"
            self.coreset = torch.ones((2, 3), dtype=torch.float32)

        def save(self, directory):
            torch.save({"coreset": self.coreset, "category": self.category}, Path(directory) / "coreset.pt")

        def load(self, directory):
            payload = torch.load(Path(directory) / "coreset.pt", weights_only=True)
            self.coreset = payload["coreset"]
            self.category = payload["category"]
            return self

        def validate_artifacts(self):
            assert self.coreset is not None

    from scripts.build_patchcore_localization_artifacts import _stage_detector

    temporary, staged = _stage_detector(tmp_path, "widget", FakeDetector(), 3)
    try:
        assert temporary.parent == tmp_path / "categories"
        assert staged.category == "widget"
    finally:
        shutil.rmtree(temporary)


def test_resume_requires_matching_configuration_and_preserves_completed_hashes(tmp_path: Path) -> None:
    root = tmp_path / "partial"
    root.mkdir()
    (root / "coreset.bin").write_bytes(b"checkpoint")
    digest = hashlib.sha256(b"checkpoint").hexdigest()
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "build_status": "partial",
                "configuration_sha256": "expected-config",
                "category_results": {
                    "widget": {
                        "status": "complete",
                        "coreset_path": "coreset.bin",
                        "metadata_path": "coreset.bin",
                        "threshold_path": "coreset.bin",
                    }
                },
                "artifact_files": {"coreset.bin": {"bytes": 10, "sha256": digest}},
            }
        ),
        encoding="utf-8",
    )
    assert _validate_resume(root, "expected-config")["build_status"] == "partial"
    with pytest.raises(BuildError, match="configuration"):
        _validate_resume(root, "different-config")
    (root / "coreset.bin").write_bytes(b"tampered")
    with pytest.raises(BuildError, match="hash"):
        _validate_resume(root, "expected-config")


def test_verifier_loads_one_synthetic_category_and_checks_manifest_hashes(tmp_path: Path) -> None:
    root = tmp_path / "bundle"
    category_dir = root / "categories" / "widget"
    category_dir.mkdir(parents=True)
    core = category_dir / "coreset.pt"
    torch.save(
        {
            "coreset": torch.ones((3, 3), dtype=torch.float32),
            "category": "widget",
            "config": {
                "layers": [1],
                "neighborhood_size": 3,
                "coreset_ratio": 0.1,
                "coreset_max_points": 50_000,
                "reduced_dim": 100,
                "covariance_regularization": 0.01,
                "seed": 42,
            },
            "patch_grid": (23, 23),
            "padded_size": (322, 322),
            "image_size": (320, 320),
        },
        core,
    )
    metadata = category_dir / "metadata.json"
    threshold_entry = {"threshold": 0.25, "quantile": 0.99}
    metadata.write_text(
        json.dumps(
            {
                "status": "complete",
                "coreset_points": 3,
                "feature_dimension": 3,
                "dtype": "float32",
                "training_images": 1,
                "validation_images": 1,
                "extracted_patch_count": 3,
                "patch_grid": [23, 23],
                "image_size": [320, 320],
                "coreset_file_bytes": core.stat().st_size,
                "coreset_file_sha256": hashlib.sha256(core.read_bytes()).hexdigest(),
                "pixel_threshold": threshold_entry,
            }
        ),
        encoding="utf-8",
    )
    category_threshold = category_dir / "pixel_threshold.json"
    category_threshold.write_text(
        json.dumps(
            {
                "threshold_type": "pixel_level",
                "calibration_split": "known_normal_validation",
                "categories": {"widget": threshold_entry},
            }
        ),
        encoding="utf-8",
    )
    configuration = {
        "feature_layers": [1],
        "neighborhood_size": 3,
        "coreset_ratio": 0.1,
        "coreset_max_points": 50_000,
        "seed": 42,
    }
    configuration_path = root / "build_configuration.json"
    configuration_path.write_text(json.dumps(configuration), encoding="utf-8")
    thresholds = root / "pixel_thresholds.json"
    thresholds.write_text(
        json.dumps(
            {
                "threshold_type": "pixel_level",
                "calibration_split": "known_normal_validation",
                "categories": {"widget": threshold_entry},
            }
        ),
        encoding="utf-8",
    )
    artifact_paths = [core, metadata, category_threshold, thresholds, configuration_path]
    artifact_files = {
        path.relative_to(root).as_posix(): {
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for path in artifact_paths
    }
    manifest = {
        "schema_version": "inspectra-raw-patchcore-localization-v1",
        "build_status": "complete",
        "categories": ["widget"],
        "feature_dimension": 3,
        "feature_layers": [1],
        "preprocessing": {"patch_grid": [23, 23], "image_size": [320, 320]},
        "coreset": {"max_points_per_category": 50_000},
        "configuration_sha256": _canonical_sha256(configuration),
        "category_results": {
            "widget": {
                "coreset_path": "categories/widget/coreset.pt",
                "metadata_path": "categories/widget/metadata.json",
                "threshold_path": "categories/widget/pixel_threshold.json",
                "coreset_points": 3,
                "training_images": 1,
                "validation_images": 1,
                "extracted_patch_count": 3,
            }
        },
        "artifact_files": artifact_files,
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    result = verify_bundle(root)
    assert result["categories_verified"] == 1
    assert result["verified_files"] == 5


def test_verifier_rejects_incomplete_bundle(tmp_path: Path) -> None:
    root = tmp_path / "incomplete"
    root.mkdir()
    (root / "manifest.json").write_text(
        json.dumps({"schema_version": "inspectra-raw-patchcore-localization-v1", "build_status": "partial"}),
        encoding="utf-8",
    )
    with pytest.raises(BuildError, match="not marked complete"):
        verify_bundle(root)
