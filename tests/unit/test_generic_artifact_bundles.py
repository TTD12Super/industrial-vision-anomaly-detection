from __future__ import annotations

import hashlib
import json
import shutil
import os
from pathlib import Path

import pytest
import torch
from PIL import Image
import numpy as np

from mvtec_system.artifact_bundles import (
    ArtifactBundleError,
    build_exact_knn_bundle,
    build_generic_patchcore_bundle,
    verify_generic_bundle,
    verify_bundle_pair,
    _external_float32_quantile,
)
from mvtec_system.core.dinov2 import DINOv2Config, DINOv2Features


def _fake_training_output(root: Path, count: int, dataset_root: Path | None = None, *, variant: int = 0, category_prefix: str = "widget", reverse_split: bool = False, encoder_revision: str = "fake") -> Path:
    dataset_root = dataset_root or root.parent / "dataset"
    dataset_root.mkdir(parents=True, exist_ok=True)
    categories = [f"{category_prefix}_{i:02d}" for i in range(count)]
    mapping = {name: index for index, name in enumerate(categories)}
    mode = "single_category" if count == 1 else "binary_logistic_regression" if count == 2 else "multiclass_logistic_regression"
    for category in categories:
        folder = root / "exact_knn" / category
        folder.mkdir(parents=True)
        torch.save({"features": torch.ones((2, 4), dtype=torch.float32), "metadata": {"category": category, "embedding_dimension": 4}}, folder / "feature_bank.pt")
    rows = []
    records_by_category = {}
    for category in categories:
        records_by_category[category] = []
        for split, suffix in (("train", "a"), ("validation", "b")):
            relative = f"{category}/train/good/{suffix}.png"
            path = dataset_root / Path(*relative.split("/"))
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (40, 35), ((20 + len(rows) + variant) % 255, 80, 140)).save(path)
            raw = path.read_bytes()
            actual_split = ("validation" if split == "train" else "train") if reverse_split else split
            record = {"relative_path": relative, "category": category, "split": actual_split, "size_bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
            rows.append(record)
            records_by_category[category].append(record)
    categories_thresholds = {c: {"threshold": 0.4} for c in categories}
    (root / "training_provenance.json").write_text(json.dumps({
        "schema_version": "inspectra-training-preparation-v1", "deployment_ready": False,
        "training_spec": {"dataset_identifier": "synthetic-dataset", "dataset_fingerprint": hashlib.sha256(f"data-{variant}".encode()).hexdigest(),
            "dataset_profile": "train_only_anomaly", "category_to_index": mapping, "classifier_mode": mode,
            "encoder": {"model_name": "fake-test-only", "model_revision": encoder_revision},
            "preprocessing": {"decision_and_classifier_profile": "synthetic fixture"}},
        "split_records": rows,
        "patchcore_input_contract": {"status": "validated_original_training_sources_available", "source_paths_are_relative": True, "categories": records_by_category},
        "stage_status": {"exact_knn_feature_banks": "executed_per_category_with_existing_exact_algorithm"},
        "image_thresholds": {"categories": categories_thresholds}, "pixel_thresholds": {"categories": categories_thresholds},
        "routing_policy": {"automatic_routing_supported": count != 1},
    }), encoding="utf-8")
    (root / "classification_split.csv").write_text("image_path,category,split\n", encoding="utf-8")
    for name in ("image_thresholds.json", "pixel_thresholds.json"):
        (root / name).write_text(json.dumps({"categories": categories_thresholds}), encoding="utf-8")
    if count > 1:
        (root / "classifier").mkdir()
        classifier = {"classifier_mode": mode, "representation_version": 2 if count == 2 else 1,
                      "weights": torch.zeros((1 if count == 2 else count, 4)),
                      "bias": torch.zeros((1 if count == 2 else count,)),
                      "classes": torch.arange(count, dtype=torch.int64), "class_count": count,
                      "coefficient_rows": 1 if count == 2 else count}
        torch.save(classifier, root / "classifier" / "classifier.pt")
        (root / "classifier" / "class_mapping.json").write_text(json.dumps({"category_to_index": mapping}), encoding="utf-8")
        (root / "classifier" / "classifier_training_config.json").write_text(json.dumps({"classifier_mode": mode, "class_order": list(range(count))}), encoding="utf-8")
        torch.save({"train": {}, "validation": {}}, root / "global_embeddings.pt")
        (root / "routing_calibration.json").write_text("{}", encoding="utf-8")
    return root


class _DeterministicFakeEncoder:
    patch_grid = (23, 23)
    padded_size = (322, 322)

    def __init__(self, revision: str = "fake") -> None:
        self.config = DINOv2Config(model_name="fake-test-only", model_revision=revision, image_size=(320, 320))

    def forward(self, images: torch.Tensor) -> DINOv2Features:
        values = torch.arange(768, dtype=torch.float32).view(1, 1, 768)
        spatial = torch.arange(529, dtype=torch.float32).view(1, 529, 1) / 1000
        mean = images.mean(dim=(1, 2, 3)).view(-1, 1, 1)
        base = torch.sin(values * 0.01 + spatial + mean)
        layers = {5: base, 8: base + 0.1, 11: base + 0.2}
        return DINOv2Features(torch.zeros((images.shape[0], 768)), layers[11], layers)


@pytest.mark.parametrize("count", [1, 2, 3, 15, 16])
def test_generic_exact_bundle_round_trip_dynamic_categories(tmp_path: Path, count: int) -> None:
    source = _fake_training_output(tmp_path / "training", count)
    bundle = tmp_path / f"bundle-{count}"
    built = build_exact_knn_bundle(source, bundle, synthetic_fixture=True)
    verified = verify_generic_bundle(bundle, expected_type="exact_knn")
    assert built["verification_status"] == verified["verification_status"] == "passed"
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert len(manifest["categories"]) == count
    assert manifest["deployment_eligible"] is False
    assert manifest["classifier_mode"] == ("single_category" if count == 1 else "binary_logistic_regression" if count == 2 else "multiclass_logistic_regression")


def test_generic_exact_bundle_rejects_payload_tampering(tmp_path: Path) -> None:
    source = _fake_training_output(tmp_path / "training", 3)
    bundle = tmp_path / "bundle"
    build_exact_knn_bundle(source, bundle, synthetic_fixture=True)
    bank = bundle / "exact_knn" / "widget_00" / "feature_bank.pt"
    bank.write_bytes(bank.read_bytes() + b"x")
    with pytest.raises(ArtifactBundleError, match="size or SHA-256"):
        verify_generic_bundle(bundle)


def test_generic_exact_bundle_refuses_existing_destination(tmp_path: Path) -> None:
    source = _fake_training_output(tmp_path / "training", 1)
    bundle = tmp_path / "bundle"
    build_exact_knn_bundle(source, bundle, synthetic_fixture=True)
    with pytest.raises(ArtifactBundleError, match="destination must be new"):
        build_exact_knn_bundle(source, bundle)


@pytest.mark.parametrize("count", [1, 2, 3, 15, 16])
def test_synthetic_exact_patchcore_pair_round_trip(tmp_path: Path, count: int) -> None:
    dataset = tmp_path / "source"
    training = _fake_training_output(tmp_path / "training", count, dataset)
    exact = tmp_path / "exact"
    patch = tmp_path / "patchcore"
    build_exact_knn_bundle(training, exact, dataset_root=dataset, synthetic_fixture=True)
    build_generic_patchcore_bundle(training, dataset, patch, encoder=_DeterministicFakeEncoder(), synthetic_fixture=True)
    pair = verify_bundle_pair(exact, patch)
    assert pair["status"] == "passed", pair
    assert pair["deployment_authorized"] is False


def test_source_currentness_rejects_changed_source(tmp_path: Path) -> None:
    dataset = tmp_path / "source"
    training = _fake_training_output(tmp_path / "training", 1, dataset)
    build_exact_knn_bundle(training, tmp_path / "exact", dataset_root=dataset, synthetic_fixture=True)
    target = dataset / "widget_00" / "train" / "good" / "a.png"
    target.write_bytes(target.read_bytes() + b"changed")
    with pytest.raises(ArtifactBundleError, match="changed"):
        build_exact_knn_bundle(training, tmp_path / "changed-exact", dataset_root=dataset, synthetic_fixture=True)


def _rewrite_manifest_identity(root: Path, mutate) -> None:
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.pop("manifest_identity", None)
    mutate(manifest)
    manifest["manifest_identity"] = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def test_individually_valid_bundles_reject_dataset_pair_mismatch(tmp_path: Path) -> None:
    dataset = tmp_path / "source"
    training = _fake_training_output(tmp_path / "training", 3, dataset)
    exact, patch = tmp_path / "exact", tmp_path / "patchcore"
    build_exact_knn_bundle(training, exact, dataset_root=dataset, synthetic_fixture=True)
    build_generic_patchcore_bundle(training, dataset, patch, encoder=_DeterministicFakeEncoder(), synthetic_fixture=True)
    _rewrite_manifest_identity(patch, lambda m: m["dataset"].update(identifier="different-dataset"))
    assert verify_generic_bundle(exact)["verification_status"] == "passed"
    assert verify_generic_bundle(patch)["verification_status"] == "passed"
    assert "dataset_identifier_mismatch" in verify_bundle_pair(exact, patch)["issues"]


def test_pair_verifier_rejects_source_mapping_split_and_encoder_mismatches(tmp_path: Path) -> None:
    data_a = tmp_path / "data-a"
    training_a = _fake_training_output(tmp_path / "training-a", 3, data_a)
    exact = tmp_path / "exact-a"
    build_exact_knn_bundle(training_a, exact, dataset_root=data_a, synthetic_fixture=True)
    cases = [
        ("source", {"variant": 1}, _DeterministicFakeEncoder(), "dataset_training_source_fingerprint_mismatch"),
        ("mapping", {"category_prefix": "custom"}, _DeterministicFakeEncoder(), "category_mapping_or_order_mismatch"),
        ("split", {"reverse_split": True}, _DeterministicFakeEncoder(), "split_membership_mismatch"),
        ("encoder", {"encoder_revision": "fake-revision-2"}, _DeterministicFakeEncoder("fake-revision-2"), "encoder_identity_mismatch"),
    ]
    for name, options, encoder, expected_issue in cases:
        dataset_b = tmp_path / f"data-{name}"
        training_b = _fake_training_output(tmp_path / f"training-{name}", 3, dataset_b, **options)
        patch = tmp_path / f"patch-{name}"
        build_generic_patchcore_bundle(training_b, dataset_b, patch, encoder=encoder, synthetic_fixture=True)
        assert verify_generic_bundle(patch)["verification_status"] == "passed"
        result = verify_bundle_pair(exact, patch)
        assert result["status"] == "failed" and expected_issue in result["issues"]


def test_invalid_bundle_paths_and_undeclared_payload_are_rejected(tmp_path: Path) -> None:
    source = _fake_training_output(tmp_path / "training", 3)
    bundle = tmp_path / "bundle"
    build_exact_knn_bundle(source, bundle, synthetic_fixture=True)
    _rewrite_manifest_identity(bundle, lambda m: m["files"].update({"../escape": {"size_bytes": 1, "sha256": "0" * 64}}))
    with pytest.raises(ArtifactBundleError, match="unsafe"):
        verify_generic_bundle(bundle)
    # Rebuild a clean package and ensure undeclared payloads fail closed.
    clean = tmp_path / "clean"
    build_exact_knn_bundle(source, clean, synthetic_fixture=True)
    (clean / "unexpected.bin").write_bytes(b"unexpected")
    with pytest.raises(ArtifactBundleError, match="inventory"):
        verify_generic_bundle(clean)


def test_patchcore_failed_build_keeps_incomplete_stage_unpublished(tmp_path: Path) -> None:
    dataset = tmp_path / "source"
    training = _fake_training_output(tmp_path / "training", 1, dataset)

    class FailingEncoder(_DeterministicFakeEncoder):
        def forward(self, images: torch.Tensor) -> DINOv2Features:
            raise RuntimeError("synthetic controlled failure")

    destination = tmp_path / "not-published"
    with pytest.raises(RuntimeError, match="controlled failure"):
        build_generic_patchcore_bundle(training, dataset, destination, encoder=FailingEncoder(), synthetic_fixture=True)
    assert not destination.exists()
    stages = list(tmp_path.glob(".not-published.stage-*"))
    assert len(stages) == 1
    assert json.loads((stages[0] / "build_state.json").read_text()) == {"status": "failed", "error_type": "RuntimeError"}


@pytest.mark.parametrize("unsafe_path", ["C:/outside.bin", "//server/share.bin", "\\\\server\\share.bin", "/outside.bin"])
def test_absolute_and_unc_manifest_paths_fail_closed(tmp_path: Path, unsafe_path: str) -> None:
    source = _fake_training_output(tmp_path / "training", 1)
    bundle = tmp_path / "bundle"
    build_exact_knn_bundle(source, bundle, synthetic_fixture=True)
    _rewrite_manifest_identity(bundle, lambda m: m["files"].update({unsafe_path: {"size_bytes": 0, "sha256": "0" * 64}}))
    with pytest.raises(ArtifactBundleError, match="unsafe"):
        verify_generic_bundle(bundle)


@pytest.mark.parametrize("redirect_kind", ["symlink", "junction"])
def test_redirected_bundle_path_metadata_is_rejected(tmp_path: Path, monkeypatch, redirect_kind: str) -> None:
    source = _fake_training_output(tmp_path / "training", 1)
    bundle = tmp_path / "bundle"
    build_exact_knn_bundle(source, bundle, synthetic_fixture=True)
    target = bundle / "exact_knn" / "widget_00"
    if redirect_kind == "symlink":
        original = Path.is_symlink
        monkeypatch.setattr(Path, "is_symlink", lambda self: True if self == target else original(self))
    else:
        monkeypatch.setattr(os.path, "isjunction", lambda candidate: Path(candidate) == target, raising=False)
    with pytest.raises(ArtifactBundleError, match="symlink|junction"):
        verify_generic_bundle(bundle)


def test_case_colliding_manifest_paths_are_rejected(tmp_path: Path) -> None:
    source = _fake_training_output(tmp_path / "training", 1)
    bundle = tmp_path / "bundle"
    build_exact_knn_bundle(source, bundle, synthetic_fixture=True)
    alias = "exact_KNN/widget_00/feature_bank.pt"
    _rewrite_manifest_identity(bundle, lambda m: m["files"].update({alias: m["files"]["exact_knn/widget_00/feature_bank.pt"]}))
    with pytest.raises(ArtifactBundleError, match="case-insensitive duplicate"):
        verify_generic_bundle(bundle)


def test_duplicate_json_keys_fail_closed(tmp_path: Path) -> None:
    source = _fake_training_output(tmp_path / "training", 1)
    bundle = tmp_path / "bundle"
    build_exact_knn_bundle(source, bundle, synthetic_fixture=True)
    manifest = (bundle / "manifest.json").read_text(encoding="utf-8")
    manifest = manifest.replace('"bundle_type": "exact_knn",', '"bundle_type": "exact_knn",\n  "bundle_type": "exact_knn",', 1)
    (bundle / "manifest.json").write_text(manifest, encoding="utf-8")
    with pytest.raises(ArtifactBundleError, match="duplicate JSON"):
        verify_generic_bundle(bundle)


def test_exact_bundle_rejects_unknown_schema_and_missing_bank(tmp_path: Path) -> None:
    source = _fake_training_output(tmp_path / "training", 1)
    unknown = tmp_path / "unknown"
    build_exact_knn_bundle(source, unknown, synthetic_fixture=True)
    _rewrite_manifest_identity(unknown, lambda m: m.update(schema_version="inspectra-exact-knn-generic-v99"))
    with pytest.raises(ArtifactBundleError, match="unsupported generic bundle schema"):
        verify_generic_bundle(unknown)
    missing = tmp_path / "missing"
    build_exact_knn_bundle(source, missing, synthetic_fixture=True)
    (missing / "exact_knn" / "widget_00" / "feature_bank.pt").unlink()
    with pytest.raises((ArtifactBundleError, OSError)):
        verify_generic_bundle(missing)


def test_patchcore_verifier_rejects_malformed_payloads_and_metadata(tmp_path: Path) -> None:
    dataset = tmp_path / "source"
    training = _fake_training_output(tmp_path / "training", 1, dataset)
    base = tmp_path / "base-patchcore"
    build_generic_patchcore_bundle(training, dataset, base, encoder=_DeterministicFakeEncoder(), synthetic_fixture=True)
    cases = ("nan", "wrong_dimension", "wrong_dtype", "missing_threshold", "unsafe_reference", "unknown_schema")
    for case in cases:
        bundle = tmp_path / f"case-{case}"
        shutil.copytree(base, bundle)
        coreset_rel = "categories/widget_00/coreset.pt"
        if case in {"nan", "wrong_dimension", "wrong_dtype"}:
            payload = torch.load(bundle / coreset_rel, map_location="cpu", weights_only=True)
            if case == "nan":
                payload["coreset"][0, 0] = float("nan")
            elif case == "wrong_dimension":
                payload["coreset"] = payload["coreset"][:, :-1]
            else:
                payload["coreset"] = payload["coreset"].to(torch.float64)
            torch.save(payload, bundle / coreset_rel)
            _rewrite_manifest_identity(bundle, lambda m: m["files"].update({coreset_rel: {"size_bytes": (bundle / coreset_rel).stat().st_size, "sha256": hashlib.sha256((bundle / coreset_rel).read_bytes()).hexdigest()}}))
        elif case == "missing_threshold":
            path = bundle / "pixel_thresholds.json"
            thresholds = json.loads(path.read_text())
            thresholds["categories"] = {}
            path.write_text(json.dumps(thresholds), encoding="utf-8")
            _rewrite_manifest_identity(bundle, lambda m: m["files"].update({"pixel_thresholds.json": {"size_bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}}))
        elif case == "unsafe_reference":
            _rewrite_manifest_identity(bundle, lambda m: m["category_results"]["widget_00"].update(coreset_path="../../escape.pt"))
        else:
            _rewrite_manifest_identity(bundle, lambda m: m.update(schema_version="inspectra-raw-patchcore-localization-v99"))
        with pytest.raises(ArtifactBundleError):
            verify_generic_bundle(bundle, expected_type="patchcore")


@pytest.mark.parametrize("values", [
    [-3.0, -3.0, -1.0, 0.0, 0.0, 8.0],
    [0.25, 0.25, 0.25, 0.25],
    [1.0, 2.0, 3.0, 4.0, 5.0],
])
def test_external_quantile_matches_torch_exact_linear_semantics(tmp_path: Path, values: list[float]) -> None:
    path = tmp_path / "scores.f32"
    data = np.asarray(values, dtype=np.float32)
    data.tofile(path)
    q = 0.83
    actual = _external_float32_quantile(path, len(values), q, chunk_elements=2)
    expected = torch.quantile(torch.from_numpy(data), q, interpolation="linear").item()
    assert actual["threshold"] == pytest.approx(expected, abs=1e-7)
    assert actual["sample_count"] == len(values)
