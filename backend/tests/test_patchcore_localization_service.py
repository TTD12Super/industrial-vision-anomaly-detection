"""Focused Raw PatchCore adapter and opt-in orchestration contracts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image
import torch

from backend.services.mvtec_pipeline_service import MVTECPipelineService
from backend.services.patchcore_localization_service import (
    PatchCoreLocalizationService,
)


def valid_configuration() -> dict:
    return {
        "model_name": "dinov2_vitb14",
        "model_revision": "7764ea0f912e53c92e82eb78a2a1631e92725fc8",
        "image_size": 320,
        "patch_size": 14,
        "feature_layers": [5, 8, 11],
        "neighborhood_size": 3,
        "coreset_ratio": 0.1,
        "coreset_max_points": 50000,
        "seed": 42,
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


class FakeDetector:
    loads: list[str] = []
    prediction_map: np.ndarray | None = None
    invalid_geometry = False
    nonfinite = False
    bad_dimension = False
    load_error = False
    prediction_error = False

    def __init__(self, config=None, k=1):
        self.config = SimpleNamespace(layers=(5, 8, 11), neighborhood_size=3)
        self.k = k
        self.coreset = torch.ones((2, 2304), dtype=torch.float32)
        self.patch_grid = (23, 23)
        self.padded_size = (322, 322)
        self.image_size = (320, 320)
        self.category = None

    def load(self, directory):
        if self.load_error:
            raise FileNotFoundError("fixture core absent")
        self.category = Path(directory).name
        self.loads.append(self.category)
        if self.bad_dimension:
            self.coreset = torch.ones((2, 768), dtype=torch.float32)
        return self

    def validate_artifacts(self):
        if self.coreset.ndim != 2 or self.coreset.shape[1] != 2304:
            raise ValueError("invalid fake coreset")

    def predict(self, features):
        del features
        if self.prediction_error:
            raise RuntimeError("synthetic detector error")
        anomaly_map = self.prediction_map
        if anomaly_map is None:
            anomaly_map = np.zeros((319 if self.invalid_geometry else 320, 320), dtype=np.float32)
        if self.nonfinite:
            anomaly_map = np.full((320, 320), np.nan, dtype=np.float32)
        return SimpleNamespace(anomaly_map=anomaly_map)


class FakeEncoder:
    def __init__(self):
        self.input_shapes: list[tuple[int, ...]] = []

    def forward_intermediate_at_size(self, tensor, layers):
        self.input_shapes.append(tuple(tensor.shape))
        assert layers == (5, 8, 11)
        return object()


class PatchCoreServiceTests(unittest.TestCase):
    def setUp(self):
        FakeDetector.loads = []
        FakeDetector.prediction_map = None
        FakeDetector.invalid_geometry = False
        FakeDetector.nonfinite = False
        FakeDetector.bad_dimension = False
        FakeDetector.load_error = False
        FakeDetector.prediction_error = False
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name) / "bundle"
        self.root.mkdir()
        self.categories = ("alpha", "beta")
        self.configuration = valid_configuration()
        self._make_bundle()

    def tearDown(self):
        self.temporary.cleanup()

    def _make_bundle(self):
        if self.root.exists():
            shutil.rmtree(self.root)
        category_results = {}
        artifact_files = {}
        thresholds = {
            "threshold_type": "pixel_level",
            "calibration_split": "known_normal_validation",
            "categories": {},
        }
        for index, category in enumerate(self.categories):
            category_dir = self.root / "categories" / category
            category_dir.mkdir(parents=True)
            files = {
                f"categories/{category}/coreset.pt": b"coreset-" + category.encode(),
                f"categories/{category}/metadata.json": json.dumps(
                    {
                        "status": "complete",
                        "category": category,
                        "coreset_path": f"categories/{category}/coreset.pt",
                        "metadata_path": f"categories/{category}/metadata.json",
                        "threshold_path": f"categories/{category}/pixel_threshold.json",
                        "pixel_threshold": {
                            "threshold_type": "pixel_level",
                            "threshold": 0.4 + index,
                        },
                    }
                ).encode(),
                f"categories/{category}/pixel_threshold.json": json.dumps(
                    {"categories": {category: {"threshold_type": "pixel_level", "threshold": 0.4 + index}}}
                ).encode(),
            }
            for relative, content in files.items():
                path = self.root / relative
                path.write_bytes(content)
                artifact_files[relative] = {
                    "bytes": len(content),
                    "sha256": hashlib.sha256(content).hexdigest(),
                }
            threshold_record = {"threshold_type": "pixel_level", "threshold": 0.4 + index}
            thresholds["categories"][category] = threshold_record
            category_results[category] = {
                "coreset_path": f"categories/{category}/coreset.pt",
                "metadata_path": f"categories/{category}/metadata.json",
                "threshold_path": f"categories/{category}/pixel_threshold.json",
            }
        (self.root / "pixel_thresholds.json").write_text(json.dumps(thresholds), encoding="utf-8")
        preprocessing = {
            "image_size": [320, 320],
            "normalization_mean": self.configuration["mean"],
            "normalization_std": self.configuration["std"],
            "padding": self.configuration["padding"],
            "patch_count": 529,
            "patch_grid": [23, 23],
            "patch_size": [14, 14],
            "resize": "Lanczos",
            "rgb_conversion": "PIL RGB",
        }
        manifest = {
            "schema_version": "inspectra-raw-patchcore-localization-v1",
            "build_status": "complete",
            "categories": list(self.categories),
            "feature_dimension": 2304,
            "preprocessing": preprocessing,
            "pixel_thresholds_path": "pixel_thresholds.json",
            "category_results": category_results,
            "artifact_files": artifact_files,
        }
        (self.root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (self.root / "build_configuration.json").write_text(
            json.dumps(self.configuration), encoding="utf-8"
        )

    def make_service(self, **kwargs):
        def verifier(root, require_complete=True):
            del require_complete
            manifest = (root / "manifest.json").read_bytes()
            return {"manifest_sha256": hashlib.sha256(manifest).hexdigest()}

        return PatchCoreLocalizationService(
            self.root,
            expected_manifest_sha256=None,
            detector_factory=FakeDetector,
            bundle_verifier=verifier,
            **kwargs,
        )

    def test_compatible_bundle_is_ready_and_category_loading_is_lazy(self):
        service = self.make_service()
        self.assertTrue(service.initialize())
        self.assertEqual(service.categories, self.categories)
        self.assertEqual(FakeDetector.loads, [])
        result = service.localize(self._image(), "alpha", FakeEncoder())
        self.assertEqual(result.status, "success")
        self.assertEqual(FakeDetector.loads, ["alpha"])
        self.assertEqual(service.status()["cached_category"], "alpha")

    def test_category_cache_reuses_then_switches_and_releases_previous(self):
        service = self.make_service()
        encoder = FakeEncoder()
        service.localize(self._image(), "alpha", encoder)
        service.localize(self._image(), "alpha", encoder)
        self.assertEqual(FakeDetector.loads, ["alpha"])
        service.localize(self._image(), "beta", encoder)
        self.assertEqual(FakeDetector.loads, ["alpha", "beta"])
        self.assertEqual(list(service._cache), ["beta"])
        service.close()
        self.assertEqual(list(service._cache), [])

    def test_original_image_is_preprocessed_directly_to_320(self):
        service = self.make_service()
        image = self._image(size=(47, 31))
        encoder = FakeEncoder()
        result = service.localize(image, "alpha", encoder)
        self.assertEqual(result.status, "success")
        self.assertEqual(encoder.input_shapes, [(1, 3, 320, 320)])

    def test_missing_manifest_and_incompatible_revision_are_unavailable(self):
        (self.root / "manifest.json").unlink()
        missing = self.make_service()
        self.assertFalse(missing.initialize())
        self.assertEqual(missing.localize("missing.png", "alpha", FakeEncoder()).status, "unavailable")

        self._make_bundle()
        self.configuration["model_revision"] = "wrong-revision"
        (self.root / "build_configuration.json").write_text(
            json.dumps(self.configuration), encoding="utf-8"
        )
        invalid = self.make_service()
        self.assertFalse(invalid.initialize())

    def test_invalid_dimension_geometry_category_and_path_are_rejected(self):
        manifest = json.loads((self.root / "manifest.json").read_text())
        manifest["feature_dimension"] = 768
        (self.root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        invalid_dimension = self.make_service()
        self.assertFalse(invalid_dimension.initialize())

        self._make_bundle()
        manifest = json.loads((self.root / "manifest.json").read_text())
        manifest["preprocessing"]["patch_grid"] = [19, 19]
        (self.root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        invalid_geometry = self.make_service()
        self.assertFalse(invalid_geometry.initialize())

        self._make_bundle()
        manifest = json.loads((self.root / "manifest.json").read_text())
        manifest["category_results"]["alpha"]["coreset_path"] = "../outside.pt"
        (self.root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        invalid_path = self.make_service()
        self.assertFalse(invalid_path.initialize())

        self._make_bundle()
        service = self.make_service()
        service.initialize()
        self.assertEqual(service.localize(self._image(), "not-a-category", FakeEncoder()).status, "unavailable")

    def test_missing_or_corrupt_category_artifact_degrades_to_unavailable(self):
        service = self.make_service()
        self.assertTrue(service.initialize())
        core = self.root / "categories" / "alpha" / "coreset.pt"
        core.unlink()
        result = service.localize(self._image(), "alpha", FakeEncoder())
        self.assertEqual(result.status, "unavailable")
        self.assertIsNone(result.anomaly_map)

    def test_malformed_coreset_and_load_failure_do_not_create_usable_cache(self):
        service = self.make_service()
        self.assertTrue(service.initialize())
        FakeDetector.bad_dimension = True
        result = service.localize(self._image(), "alpha", FakeEncoder())
        self.assertEqual(result.status, "unavailable")
        self.assertEqual(list(service._cache), [])

        FakeDetector.bad_dimension = False
        FakeDetector.load_error = True
        self.assertEqual(service.localize(self._image(), "alpha", FakeEncoder()).status, "unavailable")

    def test_detector_exception_is_a_failed_localization(self):
        service = self.make_service()
        service.initialize()
        FakeDetector.prediction_error = True
        result = service.localize(self._image(), "alpha", FakeEncoder())
        self.assertEqual(result.status, "failed")
        self.assertIsNone(result.anomaly_map)
        self.assertEqual(result.error_type, "RuntimeError")

    def test_manifest_identity_is_pinned_when_requested(self):
        service = PatchCoreLocalizationService(
            self.root,
            expected_manifest_sha256="0" * 64,
            detector_factory=FakeDetector,
            bundle_verifier=lambda root, require_complete=True: {
                "manifest_sha256": hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
            },
        )
        self.assertFalse(service.initialize())

    def test_invalid_map_geometry_or_nonfinite_map_fails_closed(self):
        service = self.make_service()
        service.initialize()
        encoder = FakeEncoder()
        FakeDetector.invalid_geometry = True
        self.assertEqual(service.localize(self._image(), "alpha", encoder).status, "failed")
        FakeDetector.invalid_geometry = False
        FakeDetector.nonfinite = True
        result = service.localize(self._image(), "alpha", encoder)
        self.assertEqual(result.status, "failed")
        self.assertIsNone(result.anomaly_map)

    def test_localization_threshold_is_separate_and_manifest_bound(self):
        service = self.make_service()
        service.initialize()
        result = service.localize(self._image(), "alpha", FakeEncoder())
        self.assertEqual(result.status, "success")
        self.assertAlmostEqual(result.pixel_threshold, 0.4)
        self.assertEqual(result.artifact_manifest_sha256, service.manifest_sha256)
        self.assertEqual(result.anomaly_map.dtype, np.float32)

    def _image(self, size=(32, 24)) -> Path:
        path = Path(self.temporary.name) / "sample.png"
        Image.new("RGB", size, (90, 120, 150)).save(path)
        return path


class OptInPipelineIntegrationTests(unittest.TestCase):
    def _service(self, inference, localizer=None):
        service = MVTECPipelineService(
            artifact_dir="unused",
            localization_service=localizer,
            inference_fn=lambda *args, **kwargs: inference,
        )
        service._ready = True
        service._encoder = object()
        service._classifier = {}
        service._reference = {}
        service._mapping = {"bottle": 0}
        service._calibration = {}
        service._image_thresholds = {}
        return service

    def _inference(self, decision="DEFECT"):
        return {
            "rejected": False,
            "category": "bottle",
            "confidence": 0.91,
            "label": decision,
            "anomaly_score": 1.25,
            "threshold": 0.7,
            "anomaly_decision_source": "exact_knn",
            "anomaly_map": np.zeros((256, 256), dtype=np.float32),
        }

    def _image(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name) / "sample.png"
        Image.new("RGB", (32, 24), "white").save(path)
        return path

    def test_good_bypasses_localizer_and_preserves_exact_knn_outputs(self):
        localizer = Mock()
        localizer.localize.return_value = SimpleNamespace(status="success")
        service = self._service(self._inference("GOOD"), localizer)
        result = service.predict(self._image())
        localizer.localize.assert_not_called()
        self.assertEqual(result["decision"], "GOOD")
        self.assertEqual(result["anomaly_score"], 1.25)
        self.assertEqual(result["threshold"], 0.7)
        self.assertEqual(result["localization"]["status"], "not_run")
        self.assertIsNone(result["localization"]["anomaly_map"])

    def test_defect_calls_localizer_once_and_keeps_decision(self):
        localizer = Mock()
        localizer.localize.return_value = SimpleNamespace(
            status="success",
            method="raw_patchcore",
            anomaly_map=np.ones((320, 320), dtype=np.float32),
            pixel_threshold=0.4,
            duration_ms=10.0,
            artifact_manifest_sha256="bundle-sha",
            error_type=None,
            as_dict=lambda: {
                "method": "raw_patchcore",
                "status": "success",
                "anomaly_map": np.ones((320, 320), dtype=np.float32),
                "pixel_threshold": 0.4,
                "duration_ms": 10.0,
                "artifact_manifest_sha256": "bundle-sha",
                "error_type": None,
            },
        )
        service = self._service(self._inference("DEFECT"), localizer)
        result = service.predict(self._image())
        localizer.localize.assert_called_once()
        self.assertEqual(result["decision"], "DEFECT")
        self.assertEqual(result["anomaly_score"], 1.25)
        self.assertEqual(result["threshold"], 0.7)
        self.assertEqual(result["localization"]["method"], "raw_patchcore")
        self.assertEqual(result["localization"]["pixel_threshold"], 0.4)

    def test_localization_failure_does_not_change_exact_knn_decision(self):
        localizer = Mock()
        localizer.localize.return_value = SimpleNamespace(
            status="failed",
            as_dict=lambda: {
                "method": "raw_patchcore",
                "status": "failed",
                "anomaly_map": None,
                "pixel_threshold": None,
                "duration_ms": 4.0,
                "artifact_manifest_sha256": "bundle-sha",
                "error_type": "RuntimeError",
            },
        )
        result = self._service(self._inference("DEFECT"), localizer).predict(self._image())
        self.assertEqual(result["localization"]["status"], "failed")
        self.assertIsNone(result["localization"]["anomaly_map"])
        self.assertEqual((result["decision"], result["anomaly_score"], result["threshold"]), ("DEFECT", 1.25, 0.7))

    def test_unknown_bypasses_localizer_and_disabled_path_has_no_extension(self):
        rejected = {
            "rejected": True,
            "predicted_category": "bottle",
            "confidence": 0.2,
            "reason": "low confidence",
        }
        localizer = Mock()
        unknown = self._service(rejected, localizer).predict(self._image())
        localizer.localize.assert_not_called()
        self.assertEqual(unknown["localization"]["status"], "not_run")

        legacy = self._service(self._inference("GOOD")).predict(self._image())
        self.assertNotIn("localization", legacy)


if __name__ == "__main__":
    unittest.main()
