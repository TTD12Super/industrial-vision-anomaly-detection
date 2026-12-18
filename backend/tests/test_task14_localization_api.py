"""Task 1.4 opt-in API, visualization, and persistence contract tests."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from backend.database.repository import serialize_detection
from backend.services.detection_service import DetectionService
from backend.services.localization_visualization import render_patchcore_visualizations
from backend.services.mvtec_pipeline_service import MVTECPipelineService
from backend.storage.file_storage import FileStorage, new_prediction_id

from .helpers import BackendTestCase, make_png_bytes


MANIFEST = "a" * 64


def localized_result(status="success", anomaly_map=None, decision="DEFECT"):
    return {
        "method": "raw_patchcore",
        "status": status,
        "anomaly_map": anomaly_map,
        "pixel_threshold": 0.28 if status == "success" else None,
        "image_size": 320,
        "duration_ms": 12.5,
        "artifact_manifest_sha256": MANIFEST,
        "error_type": None if status in {"success", "not_run"} else "FileNotFoundError",
        "decision_method": "exact_knn",
        "exact_knn_score": 0.73,
        "exact_knn_threshold": 0.68,
        "decision": decision,
    }


def completed_result(localization, *, decision="DEFECT"):
    result = {
        "status": "completed",
        "category": "bottle",
        "classification_confidence": 0.97,
        "decision": decision,
        "decision_method": "exact_knn",
        "anomaly_score": 0.73 if decision == "DEFECT" else 0.12,
        "threshold": 0.68,
        "localization": localization,
    }
    if localization.get("status") == "success":
        result["localization"] = {**localization, "anomaly_map": localization["anomaly_map"]}
    return result


class FixedPipeline:
    def __init__(self, result):
        self.result = result

    def predict(self, _path):
        return dict(self.result)


class TestLocalizationPublicContract(BackendTestCase):
    def test_core_unavailable_errors_keep_safe_legacy_wording(self):
        from backend.services.mvtec_pipeline_service import PipelineNotReadyError

        class UnreadyPipeline:
            def predict(self, _path):
                raise PipelineNotReadyError("EVIDENCE_PRIVATE_ARTIFACT_PATH_MARKER missing")

        client, _, _ = self.make_client(pipeline=UnreadyPipeline())
        response = client.post(
            "/api/detect", files={"file": ("image.png", make_png_bytes(), "image/png")}
        )
        self.assertEqual(response.status_code, 503)
        self.assertIn("production artifacts missing", response.json()["detail"])
        self.assertNotIn("EVIDENCE_PRIVATE_ARTIFACT_PATH_MARKER", response.json()["detail"])

    def test_good_has_original_and_no_localization_artifacts(self):
        loc = localized_result("not_run", decision="GOOD")
        pipeline_result = completed_result(loc, decision="GOOD")
        pipeline_result["localization"] = {**loc, "decision": "GOOD", "anomaly_map": None}
        client, storage, _ = self.make_client(pipeline=FixedPipeline(pipeline_result))
        response = client.post("/api/detect", files={"file": ("good.png", make_png_bytes(), "image/png")})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["decision"], "GOOD")
        self.assertEqual(body["decision_method"], "exact_knn")
        self.assertEqual(body["localization"]["status"], "not_run")
        self.assertIsNone(body["result"]["heatmap_url"])
        self.assertIsNone(body["result"]["overlay_url"])
        directory = storage.prediction_dir(body["prediction_id"])
        self.assertTrue((directory / "input.png").is_file())
        self.assertFalse((directory / "heatmap.png").exists())
        self.assertFalse((directory / "overlay.png").exists())
        self.assertFalse((directory / "localization_map.npy").exists())
        self.assertEqual(client.get(body["result"]["input_url"]).status_code, 200)

    def test_defect_success_persists_raw_map_and_serves_same_map_visualizations(self):
        values = np.linspace(0, 1, 320 * 320, dtype=np.float32).reshape(320, 320)
        loc = localized_result("success", values)
        client, storage, _ = self.make_client(pipeline=FixedPipeline(completed_result(loc)))
        response = client.post("/api/detect", files={"file": ("defect.png", make_png_bytes(), "image/png")})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["decision"], "DEFECT")
        self.assertEqual(body["decision_method"], "exact_knn")
        self.assertEqual(body["anomaly_score"], 0.73)
        self.assertEqual(body["threshold"], 0.68)
        self.assertEqual(body["localization"]["method"], "raw_patchcore")
        self.assertEqual(body["localization"]["status"], "success")
        self.assertEqual(body["localization"]["pixel_threshold"], 0.28)
        self.assertEqual(body["localization"]["artifact_bundle_id"], MANIFEST)
        self.assertNotIn("anomaly_map", body["localization"])
        directory = storage.prediction_dir(body["prediction_id"])
        restored = np.load(directory / "localization_map.npy", allow_pickle=False)
        np.testing.assert_array_equal(restored, values)
        self.assertEqual(restored.dtype, np.float32)
        for field in ("heatmap_url", "overlay_url"):
            artifact = client.get(body["result"][field])
            self.assertEqual(artifact.status_code, 200)
            with Image.open(artifact.file if hasattr(artifact, "file") else directory / field.replace("_url", ".png")) as image:
                self.assertEqual(image.size, (320, 320))
        stored = self.repo.get_detection(body["prediction_id"])
        self.assertEqual(stored["decision_method"], "exact_knn")
        self.assertEqual(stored["localization"]["pixel_threshold"], 0.28)
        self.assertNotIn("anomaly_map", stored["localization"])
        history = client.get(f"/api/detections/{body['prediction_id']}")
        self.assertEqual(history.status_code, 200)
        self.assertEqual(history.json()["localization"]["status"], "success")
        self.assertEqual(serialize_detection({"created_at": None, "localization": {"method": "raw_patchcore", "status": "success", "anomaly_map": values}})["localization"], {"method": "raw_patchcore", "status": "success"})

    def test_unavailable_failed_and_invalid_map_preserve_decision_without_maps(self):
        cases = [
            (localized_result("unavailable"), "unavailable", "artifact_unavailable"),
            (localized_result("failed"), "failed", "inference_failed"),
            (localized_result("success", np.zeros((256, 256), dtype=np.float32)), "failed", "invalid_map"),
            (localized_result("success", np.full((320, 320), np.nan, dtype=np.float32)), "failed", "invalid_map"),
        ]
        for localization, expected_status, failure_code in cases:
            with self.subTest(status=expected_status, shape=getattr(localization.get("anomaly_map"), "shape", None)):
                client, storage, _ = self.make_client(pipeline=FixedPipeline(completed_result(localization)))
                response = client.post("/api/detect", files={"file": ("defect.png", make_png_bytes(), "image/png")})
                self.assertEqual(response.status_code, 200, response.text)
                body = response.json()
                self.assertEqual(body["decision"], "DEFECT")
                self.assertEqual(body["anomaly_score"], 0.73)
                self.assertEqual(body["threshold"], 0.68)
                self.assertEqual(body["localization"]["status"], expected_status)
                self.assertEqual(body["localization"]["failure_code"], failure_code)
                self.assertIsNone(body["result"]["heatmap_url"])
                self.assertIsNone(body["result"]["overlay_url"])
                folder = storage.prediction_dir(body["prediction_id"])
                self.assertTrue((folder / "input.png").is_file())
                self.assertFalse((folder / "heatmap.png").exists())
                self.assertFalse((folder / "overlay.png").exists())
                self.assertFalse((folder / "localization_map.npy").exists())
                self.assertTrue(self.repo.exists(body["prediction_id"]))

    def test_legacy_mode_keeps_defect_visualization_and_old_history_reads(self):
        legacy = {
            "status": "completed", "category": "bottle", "classification_confidence": 0.91,
            "decision": "DEFECT", "decision_method": "exact_knn", "anomaly_score": 0.8,
            "threshold": 0.5,
            "heatmap": np.zeros((256, 256, 3), dtype=np.uint8),
            "overlay": np.zeros((256, 256, 3), dtype=np.uint8),
        }
        client, _, _ = self.make_client(pipeline=FixedPipeline(legacy))
        response = client.post("/api/detect", files={"file": ("legacy.png", make_png_bytes(), "image/png")})
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.json()["localization"])
        self.assertEqual(response.json()["decision"], "DEFECT")
        self.assertTrue(response.json()["result"]["heatmap_url"])
        old = serialize_detection({
            "prediction_id": "old", "category": "bottle", "anomaly_score": 0.2,
            "processing_time_ms": 1, "created_at": "2020-01-01", "result": {"input_url": "/input"},
        })
        self.assertIsNone(old["localization"])
        self.assertIsNone(old["decision_method"])

    def test_good_decision_suppresses_unexpected_legacy_and_patchcore_visualizations(self):
        values = np.zeros((320, 320), dtype=np.float32)
        inference = completed_result(localized_result("success", values), decision="GOOD")
        inference["heatmap"] = np.zeros((320, 320, 3), dtype=np.uint8)
        inference["overlay"] = np.zeros((320, 320, 3), dtype=np.uint8)
        client, storage, _ = self.make_client(pipeline=FixedPipeline(inference))
        response = client.post("/api/detect", files={"file": ("good.png", make_png_bytes(), "image/png")})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["decision"], "GOOD")
        self.assertEqual(body["localization"]["status"], "not_run")
        self.assertIsNone(body["result"]["heatmap_url"])
        self.assertIsNone(body["result"]["overlay_url"])
        folder = storage.prediction_dir(body["prediction_id"])
        self.assertTrue((folder / "input.png").is_file())
        self.assertFalse((folder / "heatmap.png").exists())
        self.assertFalse((folder / "overlay.png").exists())
        self.assertFalse((folder / "localization_map.npy").exists())

    def test_unknown_is_not_persisted_and_reports_localization_not_run(self):
        unknown = {
            "status": "unknown_product_category", "predicted_category": "bottle",
            "classification_confidence": 0.2, "reason": "below route threshold",
            "localization": localized_result("not_run"),
        }
        client, storage, _ = self.make_client(pipeline=FixedPipeline(unknown))
        response = client.post("/api/detect", files={"file": ("unknown.png", make_png_bytes(), "image/png")})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["localization"]["status"], "not_run")
        self.assertEqual(self.repo.count_detections(), 0)
        self.assertEqual(list(storage.root.iterdir()), [])

    def test_visualization_write_failure_discards_partial_localizer_files_only(self):
        values = np.zeros((320, 320), dtype=np.float32)
        loc = localized_result("success", values)
        client, storage, _ = self.make_client(pipeline=FixedPipeline(completed_result(loc)))
        from backend.dependencies import get_detection_service
        from backend.main import app
        detection_service = app.dependency_overrides[get_detection_service]()
        original_save = detection_service.storage.save_rgb_array
        def fail_overlay(prediction_id, kind, array):
            if kind == "overlay":
                raise OSError("synthetic disk full")
            return original_save(prediction_id, kind, array)
        detection_service.storage.save_rgb_array = fail_overlay
        response = client.post("/api/detect", files={"file": ("defect.png", make_png_bytes(), "image/png")})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["decision"], "DEFECT")
        self.assertEqual(body["localization"]["status"], "failed")
        self.assertEqual(body["localization"]["failure_code"], "visualization_failed")
        self.assertIsNone(body["result"]["heatmap_url"])
        self.assertIsNone(body["result"]["overlay_url"])
        folder = storage.prediction_dir(body["prediction_id"])
        self.assertTrue((folder / "input.png").is_file())
        self.assertFalse((folder / "localization_map.npy").exists())
        self.assertFalse((folder / "heatmap.png").exists())
        self.assertFalse((folder / "overlay.png").exists())

    def test_optional_localization_degradation_keeps_core_health_http_200(self):
        from backend.dependencies import get_ai_status
        client, _, _ = self.make_client(db_status="connected")
        from backend.main import app
        app.dependency_overrides[get_ai_status] = lambda: {
            "status": "ready", "ready": True, "message": "core ready", "categories": ["bottle"],
            "localization": {
                "method": "raw_patchcore", "status": "not_ready", "ready": False,
                "degradation_reason": "patchcore_artifacts_unavailable",
            },
        }
        response = client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "degraded")
        self.assertTrue(response.json()["ai"]["ready"])
        self.assertFalse(response.json()["ai"]["localization"]["ready"])

    def test_health_keeps_503_for_core_or_database_unavailable(self):
        from backend.dependencies import get_ai_status, get_database_status
        from backend.main import app
        client, _, _ = self.make_client(db_status="connected")
        app.dependency_overrides[get_ai_status] = lambda: {
            "status": "not_ready", "ready": False, "message": "core unavailable", "categories": [],
            "localization": {"method": "raw_patchcore", "status": "not_ready", "ready": False},
        }
        self.assertEqual(client.get("/api/health").status_code, 503)
        app.dependency_overrides[get_ai_status] = lambda: {
            "status": "ready", "ready": True, "message": "core ready", "categories": [],
            "localization": {"method": "raw_patchcore", "status": "ready", "ready": True},
        }
        app.dependency_overrides[get_database_status] = lambda: "disconnected"
        self.assertEqual(client.get("/api/health").status_code, 503)

    def test_persistence_failure_removes_only_current_localization_artifacts(self):
        values = np.zeros((320, 320), dtype=np.float32)
        loc = localized_result("success", values)
        client, storage, _ = self.make_client(pipeline=FixedPipeline(completed_result(loc)))
        self.repo.create_detection = lambda _doc: (_ for _ in ()).throw(RuntimeError("synthetic DB failure"))
        response = client.post("/api/detect", files={"file": ("defect.png", make_png_bytes(), "image/png")})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(list(storage.root.iterdir()), [])


class TestPatchCoreVisualization(unittest.TestCase):
    def test_display_map_is_continuous_geometry_aligned_and_does_not_mutate_scores(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "source.png"
            Image.new("RGB", (91, 37), (20, 40, 60)).save(path)
            values = np.linspace(-2, 3, 320 * 320, dtype=np.float32).reshape(320, 320)
            before = values.copy()
            heatmap, overlay = render_patchcore_visualizations(values, path)
            self.assertEqual(heatmap.shape, (320, 320, 3))
            self.assertEqual(heatmap.dtype, np.uint8)
            self.assertEqual(overlay.shape, (320, 320, 3))
            self.assertEqual(overlay.dtype, np.uint8)
            np.testing.assert_array_equal(values, before)

    def test_map_storage_rejects_invalid_shape_and_writes_without_pickle(self):
        with tempfile.TemporaryDirectory() as temporary:
            storage = FileStorage(Path(temporary) / "predictions")
            prediction_id = new_prediction_id()
            with self.assertRaises(ValueError):
                storage.save_localization_map(prediction_id, np.zeros((256, 256), dtype=np.float32))
            values = np.ones((320, 320), dtype=np.float32)
            target = storage.save_localization_map(prediction_id, values)
            np.testing.assert_array_equal(np.load(target, allow_pickle=False), values)


class TestPipelineLocalizationOrchestration(unittest.TestCase):
    def _pipeline(self, decision, localizer, anomaly_map=None, localization_requested=False):
        from PIL import Image
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "sample.png"
            Image.new("RGB", (91, 37), (70, 80, 90)).save(source)
            inference = {
                "rejected": False, "category": "bottle", "confidence": 0.95,
                "label": decision, "anomaly_score": 0.73, "threshold": 0.68,
                "anomaly_decision_source": "exact_knn",
                "anomaly_map": anomaly_map if anomaly_map is not None else np.zeros((2, 2), dtype=np.float32),
            }
            service = MVTECPipelineService(
                artifact_dir=temporary, inference_fn=lambda *_args, **_kwargs: dict(inference),
                localization_service=localizer, localization_requested=localization_requested,
            )
            service._initialized = True
            service._ready = True
            service._encoder = object()
            output = service.predict(source)
            return output

    def test_good_skips_localization_and_has_no_legacy_map(self):
        class Localizer:
            calls = 0
            def localize(self, *_args): self.calls += 1; raise AssertionError("GOOD must bypass")
        localizer = Localizer()
        result = self._pipeline("GOOD", localizer)
        self.assertEqual(localizer.calls, 0)
        self.assertEqual(result["decision"], "GOOD")
        self.assertEqual(result["decision_method"], "exact_knn")
        self.assertEqual(result["localization"]["status"], "not_run")
        self.assertNotIn("heatmap", result)
        self.assertNotIn("overlay", result)

    def test_good_does_not_generate_legacy_visualization_when_localization_disabled(self):
        result = self._pipeline("GOOD", None)
        self.assertEqual(result["decision"], "GOOD")
        self.assertNotIn("heatmap", result)
        self.assertNotIn("overlay", result)

    def test_disabled_localization_keeps_legacy_map_only_for_defect_compatibility(self):
        result = self._pipeline("DEFECT", None, np.zeros((256, 256), dtype=np.float32))
        self.assertEqual(result["decision"], "DEFECT")
        self.assertIn("heatmap", result)
        self.assertIn("overlay", result)

    def test_requested_but_unavailable_raw_patchcore_never_falls_back_to_legacy_maps(self):
        result = self._pipeline("DEFECT", None, np.zeros((2, 2), dtype=np.float32), localization_requested=True)
        self.assertEqual(result["decision"], "DEFECT")
        self.assertEqual(result["decision_method"], "exact_knn")
        self.assertEqual(result["localization"]["method"], "raw_patchcore")
        self.assertEqual(result["localization"]["status"], "unavailable")
        self.assertNotIn("heatmap", result)
        self.assertNotIn("overlay", result)

    def test_frozen_runtime_keeps_raw_localization_requested_when_pair_is_incompatible(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from mvtec_system.runtime_artifacts import FrozenUpgrade1AIRuntime

        context = SimpleNamespace(
            integrity_verified=True, deployment_authorized=True,
            localization_ready=False, localization_reason="optional_localization_verification_failed",
        )
        captured = {}

        class Service:
            def initialize(self): return True
            def status(self): return {"ready": True}
            def localization_status(self): return {"ready": False}
            def close(self): pass

        def make_service(_root, *, localization_service=None, localization_requested=False):
            captured["service"] = localization_service
            captured["requested"] = localization_requested
            return Service()

        with tempfile.TemporaryDirectory() as exact_root:
            with patch("mvtec_system.runtime_artifacts._load_frozen_runtime_context", return_value=context), \
                    patch("backend.services.mvtec_pipeline_service.MVTECPipelineService", side_effect=make_service):
                FrozenUpgrade1AIRuntime(exact_root, "configured-patchcore-root")
        self.assertIsNone(captured["service"])
        self.assertTrue(captured["requested"])

    def test_defect_runs_localizer_once_and_keeps_exact_decision_values(self):
        from backend.services.patchcore_localization_service import LocalizationResult
        class Localizer:
            calls = 0
            def localize(self, _path, category, encoder):
                self.calls += 1
                self.category, self.encoder = category, encoder
                return LocalizationResult("raw_patchcore", "success", np.zeros((320, 320), dtype=np.float32), 0.28, 4.2, MANIFEST)
        localizer = Localizer()
        result = self._pipeline("DEFECT", localizer)
        self.assertEqual(localizer.calls, 1)
        self.assertEqual(localizer.category, "bottle")
        self.assertIsNotNone(localizer.encoder)
        self.assertEqual(result["decision"], "DEFECT")
        self.assertEqual(result["decision_method"], "exact_knn")
        self.assertEqual(result["anomaly_score"], 0.73)
        self.assertEqual(result["threshold"], 0.68)
        self.assertEqual(result["localization"]["status"], "success")
        self.assertFalse(np.shares_memory(result["localization"]["anomaly_map"], np.empty(0)))
        self.assertNotIn("heatmap", result)
        self.assertNotIn("overlay", result)
