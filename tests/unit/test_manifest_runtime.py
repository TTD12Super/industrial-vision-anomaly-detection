from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from mvtec_system.artifact_bundles import build_exact_knn_bundle, build_generic_patchcore_bundle
from mvtec_system.core.dinov2 import DINOv2Config, DINOv2Features
from mvtec_system.runtime_artifacts import GenericBundleAIRuntime, ManifestDrivenAIRuntime, RuntimeArtifactError, load_runtime_artifact_context
from tests.unit.test_generic_artifact_bundles import _fake_training_output, _DeterministicFakeEncoder


class RuntimeFixtureEncoder:
    """Test-only encoder matching synthetic bundle feature geometry."""

    patch_grid = (19, 19)
    padded_size = (266, 266)

    def __init__(self, patch_value: float = 1.0):
        self.config = DINOv2Config(model_name="fake-test-only", model_revision="fake", image_size=(256, 256))
        self.patch_value = patch_value

    def forward(self, images: torch.Tensor) -> DINOv2Features:
        b = images.shape[0]
        global_embedding = torch.zeros((b, 4), dtype=torch.float32)
        patches = torch.full((b, 361, 4), self.patch_value, dtype=torch.float32)
        return DINOv2Features(global_embedding, patches)

    def forward_intermediate_at_size(self, images: torch.Tensor, layers: tuple[int, ...]) -> DINOv2Features:
        # Match the deterministic training fixture's 320px descriptor content.
        values = torch.arange(768, dtype=torch.float32).view(1, 1, 768)
        spatial = torch.arange(529, dtype=torch.float32).view(1, 529, 1) / 1000
        mean = images.mean(dim=(1, 2, 3)).view(-1, 1, 1)
        base = torch.sin(values * 0.01 + spatial + mean)
        result = {5: base, 8: base + 0.1, 11: base + 0.2}
        return DINOv2Features(torch.zeros((images.shape[0], 768)), result[11], result)


@pytest.fixture
def built_pair(tmp_path: Path):
    def build(count: int, routing_threshold: float = 0.0):
        dataset = tmp_path / f"dataset-{count}"
        training = _fake_training_output(tmp_path / f"training-{count}", count, dataset)
        for filename, kind in (("image_thresholds.json", "image_level"), ("pixel_thresholds.json", "pixel_level")):
            path = training / filename
            threshold_data = json.loads(path.read_text(encoding="utf-8"))
            threshold_data["threshold_type"] = kind
            path.write_text(json.dumps(threshold_data), encoding="utf-8")
        if count > 1:
            classifier_path = training / "classifier" / "classifier.pt"
            classifier = torch.load(classifier_path, map_location="cpu", weights_only=True)
            classifier["weights"].zero_()
            classifier["bias"].zero_()
            if count == 2:
                classifier["bias"][0] = 1.0
            else:
                classifier["bias"][-1] = 1.0
            torch.save(classifier, classifier_path)
            (training / "routing_calibration.json").write_text(
                json.dumps({"classification_confidence_threshold": routing_threshold}), encoding="utf-8"
            )
        exact, patch = tmp_path / f"exact-{count}", tmp_path / f"patch-{count}"
        encoder320 = _DeterministicFakeEncoder()
        build_exact_knn_bundle(training, exact, dataset_root=dataset, synthetic_fixture=True)
        build_generic_patchcore_bundle(training, dataset, patch, encoder=encoder320, synthetic_fixture=True)
        return dataset, exact, patch
    return build


@pytest.mark.parametrize("count", [1, 2, 3, 15, 16])
def test_generic_runtime_infers_from_dynamic_verified_category_inventory(tmp_path: Path, built_pair, count: int):
    dataset, exact, patch = built_pair(count)
    encoder = RuntimeFixtureEncoder()
    context = load_runtime_artifact_context(
        exact, patch, test_encoder=encoder, allow_synthetic_test_fixture=True
    )
    assert context.integrity_verified and context.pair_compatible and context.runtime_supported
    assert context.deployment_authorized is False
    assert len(context.categories) == count
    expected_mode = "single_category" if count == 1 else "binary_logistic_regression" if count == 2 else "multiclass_logistic_regression"
    assert context.classifier_mode == expected_mode
    assignment = type("TestTrustedAssignment", (), {"trusted": True, "category": context.categories[0]})()
    runtime = GenericBundleAIRuntime(
        exact, patch, encoder=encoder, test_only=True,
        trusted_context_provider=(lambda: assignment) if count == 1 else None,
    )
    sample = dataset / context.categories[0] / "train" / "good" / "a.png"
    result = runtime.infer(sample)
    assert result["status"] == "completed"
    assert result["decision_method"] == "exact_knn"
    assert result["decision"] == "GOOD"
    assert result["category"] == (context.categories[0] if count == 1 else context.categories[-1])
    assert result["confidence"] is None if count == 1 else result["confidence"] is not None
    assert result["localization_status"] == "not_run"
    assert runtime.status()["deployment_authorized"] is False
    runtime.close()
    assert runtime.ready is False


def test_generic_runtime_defect_gate_and_raw_patchcore_map(tmp_path: Path, built_pair):
    dataset, exact, patch = built_pair(3)
    runtime = GenericBundleAIRuntime(exact, patch, encoder=RuntimeFixtureEncoder(patch_value=0.0), test_only=True)
    original_config = runtime.encoder.config
    sample = dataset / "widget_02" / "train" / "good" / "a.png"
    result = runtime.infer(sample)
    assert result["decision"] == "DEFECT"
    assert result["decision_method"] == "exact_knn"
    assert result["localization_status"] == "success"
    assert result["localization_method"] == "raw_patchcore"
    assert result["raw_map"].shape == (320, 320)
    assert result["raw_map"].dtype == np.float32
    assert np.isfinite(result["raw_map"]).all()
    assert result["pixel_threshold"] is not None
    assert runtime.encoder.config is original_config
    runtime.close()


def test_generic_single_category_requires_injected_trusted_context(tmp_path: Path, built_pair):
    dataset, exact, patch = built_pair(1)
    runtime = GenericBundleAIRuntime(exact, patch, encoder=RuntimeFixtureEncoder(), test_only=True)
    result = runtime.infer(dataset / "widget_00" / "train" / "good" / "a.png")
    assert result["status"] == "unknown_product_category"
    assert result["confidence"] is None
    assert result["decision"] is None
    runtime.close()


def test_synthetic_artifacts_cannot_enter_regular_runtime(tmp_path: Path, built_pair):
    _, exact, patch = built_pair(3)
    with pytest.raises(RuntimeArtifactError, match="synthetic bundle requires isolated test-only"):
        load_runtime_artifact_context(exact, patch)
    with pytest.raises(RuntimeArtifactError, match="synthetic bundle requires isolated test-only"):
        GenericBundleAIRuntime(exact, patch, encoder=RuntimeFixtureEncoder(), test_only=False)


def test_optional_incompatible_localization_preserves_exact_runtime(tmp_path: Path, built_pair):
    dataset, exact, patch = built_pair(3)
    from tests.unit.test_generic_artifact_bundles import _rewrite_manifest_identity

    _rewrite_manifest_identity(patch, lambda m: m["dataset"].update(identifier="other-dataset"))
    runtime = GenericBundleAIRuntime(exact, patch, encoder=RuntimeFixtureEncoder(), test_only=True)
    assert runtime.ready
    assert not runtime.context.localization_ready
    result = runtime.infer(dataset / "widget_02" / "train" / "good" / "a.png")
    assert result["decision"] == "GOOD"
    assert result["localization_status"] == "not_run"
    runtime.close()


def test_unknown_bypasses_decision_bank_and_localization(tmp_path: Path, built_pair):
    dataset, exact, patch = built_pair(3, routing_threshold=0.9)
    runtime = GenericBundleAIRuntime(exact, patch, encoder=RuntimeFixtureEncoder(patch_value=0.0), test_only=True)
    result = runtime.infer(dataset / "widget_00" / "train" / "good" / "a.png")
    assert result["status"] == "unknown_product_category"
    assert result["decision"] is None
    assert result["localization_status"] == "not_run"
    assert runtime.status()["cached_bank_category"] is None
    assert runtime.status()["cached_patchcore_category"] is None
    runtime.close()


def test_missing_localization_sidecar_preserves_defect_decision(tmp_path: Path, built_pair):
    dataset, exact, _ = built_pair(3)
    runtime = GenericBundleAIRuntime(exact, encoder=RuntimeFixtureEncoder(patch_value=0.0), test_only=True)
    result = runtime.infer(dataset / "widget_02" / "train" / "good" / "a.png")
    assert result["decision"] == "DEFECT"
    assert result["localization_status"] == "unavailable"
    assert result["raw_map"] is None
    runtime.close()


def test_localization_exception_preserves_valid_defect_decision(tmp_path: Path, built_pair, monkeypatch):
    dataset, exact, patch = built_pair(3)
    runtime = GenericBundleAIRuntime(exact, patch, encoder=RuntimeFixtureEncoder(patch_value=0.0), test_only=True)
    monkeypatch.setattr(runtime, "_localize", lambda *_args: (_ for _ in ()).throw(RuntimeError("private test detail")))
    result = runtime.infer(dataset / "widget_02" / "train" / "good" / "a.png")
    assert result["decision"] == "DEFECT"
    assert result["localization_status"] == "failed"
    assert result["localization_error"] == "RuntimeError"
    runtime.close()


def test_bank_cache_is_single_category_and_revalidates_delayed_load(tmp_path: Path, built_pair):
    _, exact, patch = built_pair(3)
    runtime = GenericBundleAIRuntime(exact, patch, encoder=RuntimeFixtureEncoder(), test_only=True)
    first, second = runtime.categories[:2]
    runtime._load_bank(first)
    runtime._load_bank(second)
    assert runtime.status()["cached_bank_category"] == second
    rel = f"exact_knn/{first}/feature_bank.pt"
    bank_file = exact / Path(*rel.split("/"))
    bank_file.write_bytes(bank_file.read_bytes() + b"stale")
    with pytest.raises(RuntimeArtifactError, match="changed after initial verification"):
        runtime._load_bank(first)
    runtime.close()


def test_unsupported_generic_schema_fails_explicitly(tmp_path: Path, built_pair):
    _, exact, _ = built_pair(3)
    manifest_path = exact / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["schema_version"] = "unknown-v99"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeArtifactError, match="unsupported generic Exact-kNN schema"):
        load_runtime_artifact_context(exact, test_encoder=RuntimeFixtureEncoder(), allow_synthetic_test_fixture=True)


def test_manifest_dispatcher_exposes_generic_internal_inference_entrypoint(tmp_path: Path, built_pair):
    dataset, exact, patch = built_pair(3)
    runtime = ManifestDrivenAIRuntime(exact, patch, encoder=RuntimeFixtureEncoder(), test_only=True)
    assert runtime.status()["runtime_profile"] == "generic_test_only"
    result = runtime.infer(dataset / "widget_02" / "train" / "good" / "a.png")
    assert result["decision"] == "GOOD"
    assert runtime.categories == ("widget_00", "widget_01", "widget_02")
    runtime.close()


def test_localization_cache_switches_one_category_at_a_time(tmp_path: Path, built_pair):
    dataset, exact, patch = built_pair(3)
    runtime = GenericBundleAIRuntime(exact, patch, encoder=RuntimeFixtureEncoder(patch_value=0.0), test_only=True)
    first, second = runtime.categories[:2]
    image = dataset / first / "train" / "good" / "a.png"
    first_map = runtime._localize(image, first)
    assert np.isfinite(first_map).all()
    assert runtime.status()["cached_patchcore_category"] == first
    second_map = runtime._localize(image, second)
    assert np.isfinite(second_map).all()
    assert runtime.status()["cached_patchcore_category"] == second
    runtime.close()


def test_invalid_localization_map_fails_without_changing_decision(tmp_path: Path, built_pair, monkeypatch):
    dataset, exact, patch = built_pair(3)
    runtime = GenericBundleAIRuntime(exact, patch, encoder=RuntimeFixtureEncoder(patch_value=0.0), test_only=True)
    monkeypatch.setattr(runtime, "_localize", lambda *_args: np.full((320, 320), np.nan, dtype=np.float32))
    result = runtime.infer(dataset / "widget_02" / "train" / "good" / "a.png")
    assert result["decision"] == "DEFECT"
    assert result["localization_status"] == "failed"
    assert result["raw_map"] is None
    runtime.close()


def test_injected_test_encoder_must_match_synthetic_provenance(tmp_path: Path, built_pair):
    _, exact, patch = built_pair(3)
    wrong_encoder = RuntimeFixtureEncoder()
    wrong_encoder.config = DINOv2Config(model_name="different", model_revision="fake", image_size=(256, 256))
    with pytest.raises(RuntimeArtifactError, match="identity differs"):
        GenericBundleAIRuntime(exact, patch, encoder=wrong_encoder, test_only=True)
