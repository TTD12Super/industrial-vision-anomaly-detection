"""Detection API + storage tests.

Inference here is MOCKED (see helpers.MockDetector): these tests verify API
behavior, validation, schemas, and file storage — not real AI inference.
The missing-bank test uses the real DetectorService path resolution without
loading any model.
"""

import numpy as np
import os
import tempfile
import unittest
from pathlib import Path

from backend.services.detection_service import DetectionService
from backend.services.detector_service import DetectorService

from .helpers import BackendTestCase, make_png_bytes


class TestDetectValidation(BackendTestCase):
    def test_excessive_decoded_pixels_rejected_before_inference_and_saved_output(self):
        import io
        from PIL import Image
        buffer = io.BytesIO()
        Image.new("RGB", (101, 101), "red").save(buffer, format="PNG")
        client, storage, _ = self.make_client(max_image_pixels=10_000)
        response = client.post("/api/detect", files={"file": ("oversized.png", buffer.getvalue(), "image/png")})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"], "Invalid image data.")
        self.assertEqual(list(storage.root.iterdir()), [])

    def test_invalid_category_returns_400(self):
        client, _, _ = self.make_client()
        response = client.post(
            "/api/detect",
            data={"category": "phone"},
            files={"file": ("img.png", make_png_bytes(), "image/png")},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("Unsupported category", response.json()["detail"])

    def test_missing_file_returns_422(self):
        client, _, _ = self.make_client()
        response = client.post("/api/detect", data={"category": "bottle"})
        self.assertEqual(response.status_code, 422)

    def test_oversize_file_returns_413(self):
        client, _, _ = self.make_client(max_upload_size_mb=0)
        response = client.post(
            "/api/detect",
            data={"category": "bottle"},
            files={"file": ("img.png", make_png_bytes(), "image/png")},
        )
        self.assertEqual(response.status_code, 413)

    def test_unsupported_extension_returns_400(self):
        client, _, _ = self.make_client()
        response = client.post(
            "/api/detect",
            data={"category": "bottle"},
            files={"file": ("img.txt", b"not an image", "text/plain")},
        )
        self.assertEqual(response.status_code, 400)

    def test_undecodable_image_returns_400(self):
        client, _, _ = self.make_client()
        response = client.post(
            "/api/detect",
            data={"category": "bottle"},
            files={"file": ("img.png", b"\x00" * 100, "image/png")},
        )
        self.assertEqual(response.status_code, 400)

    def test_missing_bank_returns_503(self):
        # Real DetectorService against an empty bank dir: no model is loaded,
        # the request must fail with a clear "not available" error.
        import tempfile
        from pathlib import Path

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        real_detectors = DetectorService(bank_dir=Path(tmp.name) / "banks")
        client, _, _ = self.make_client(detector_service=real_detectors)
        response = client.post(
            "/api/detect",
            data={"category": "bottle"},
            files={"file": ("img.png", make_png_bytes(), "image/png")},
        )
        self.assertEqual(response.status_code, 503)
        self.assertIn("not available", response.json()["detail"])


class TestDetectSuccessMock(BackendTestCase):
    """MOCK inference: verifies the full API flow with a fake detector."""

    def test_detect_and_artifacts(self):
        client, storage, _ = self.make_client()
        response = client.post(
            "/api/detect",
            data={"category": "bottle"},
            files={"file": ("img.png", make_png_bytes(), "image/png")},
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["category"], "bottle")
        self.assertAlmostEqual(body["anomaly_score"], 0.42)
        self.assertNotIn("is_anomaly", body)
        prediction_id = body["prediction_id"]
        for key in ("input_url", "heatmap_url", "overlay_url"):
            self.assertTrue(body["result"][key].startswith(f"/api/detections/{prediction_id}/"))
            artifact = client.get(body["result"][key])
            self.assertEqual(artifact.status_code, 200)
            self.assertEqual(artifact.headers["content-type"], "image/png")
            self.assertEqual(artifact.headers["cache-control"], "private, no-store")
            self.assertEqual(artifact.headers["x-content-type-options"], "nosniff")
            self.assertEqual(artifact.content, storage.get_file(prediction_id, key.removesuffix("_url")).read_bytes())
        # Metadata persisted alongside artifacts.
        self.assertTrue((storage.prediction_dir(prediction_id) / "result.json").is_file())

    def test_unknown_prediction_returns_404(self):
        client, _, _ = self.make_client()
        self.assertEqual(client.get("/api/detections/" + "f" * 32 + "/heatmap").status_code, 404)
        self.assertEqual(
            client.get("/api/detections/does-not-exist/heatmap").status_code, 404
        )

    def test_unknown_kind_returns_404(self):
        client, _, _ = self.make_client()
        response = client.post(
            "/api/detect",
            data={"category": "bottle"},
            files={"file": ("img.png", make_png_bytes(), "image/png")},
        )
        prediction_id = response.json()["prediction_id"]
        self.assertEqual(
            client.get(f"/api/detections/{prediction_id}/nope").status_code, 404
        )


class TestNewPipelineApiContract(BackendTestCase):
    class Pipeline:
        def __init__(self, result):
            self.result = result

        def predict(self, _image_path):
            return dict(self.result)

    def test_auto_classified_result_is_saved_with_pipeline_metadata(self):
        pipeline = self.Pipeline({
            "status": "completed", "category": "bottle", "classification_confidence": 0.94,
            "decision": "GOOD", "anomaly_score": 0.12, "threshold": 0.3,
            "heatmap": np.zeros((256, 256, 3), dtype=np.uint8),
            "overlay": np.zeros((256, 256, 3), dtype=np.uint8),
        })
        client, _, _ = self.make_client(pipeline=pipeline)
        response = client.post("/api/detect", files={"file": ("img.png", make_png_bytes(), "image/png")})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["category"], "bottle")
        self.assertEqual(body["decision"], "GOOD")
        self.assertAlmostEqual(body["classification_confidence"], 0.94)
        self.assertTrue(self.repo.exists(body["prediction_id"]))
        stored = self.repo.get_detection(body["prediction_id"])
        self.assertEqual(stored["threshold"], 0.3)

    def test_unknown_category_returns_without_history_or_artifact_record(self):
        pipeline = self.Pipeline({
            "status": "unknown_product_category", "predicted_category": "bottle",
            "classification_confidence": 0.31, "reason": "below confidence threshold",
        })
        client, storage, _ = self.make_client(pipeline=pipeline)
        response = client.post("/api/detect", files={"file": ("img.png", make_png_bytes(), "image/png")})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["status"], "unknown_product_category")
        self.assertIsNone(response.json()["prediction_id"])
        self.assertEqual(self.repo.count_detections(), 0)
        self.assertEqual(list(storage.root.iterdir()), [])

    def test_inference_failure_returns_error_without_history_or_artifacts(self):
        class FailingPipeline:
            def predict(self, _image_path):
                raise RuntimeError("synthetic inference failure")

        client, storage, _ = self.make_client(pipeline=FailingPipeline())
        response = client.post("/api/detect", files={"file": ("img.png", make_png_bytes(), "image/png")})
        self.assertEqual(response.status_code, 500)
        self.assertEqual(self.repo.count_detections(), 0)
        self.assertEqual(list(storage.root.iterdir()), [])

    def test_unready_new_pipeline_returns_503_without_history(self):
        from backend.services.mvtec_pipeline_service import PipelineNotReadyError

        class UnreadyPipeline:
            def predict(self, _image_path):
                raise PipelineNotReadyError("production artifacts missing")

        client, storage, _ = self.make_client(pipeline=UnreadyPipeline())
        response = client.post("/api/detect", files={"file": ("img.png", make_png_bytes(), "image/png")})
        self.assertEqual(response.status_code, 503)
        self.assertIn("production artifacts missing", response.json()["detail"])
        self.assertEqual(self.repo.count_detections(), 0)
        self.assertEqual(list(storage.root.iterdir()), [])


class TestFileStorage(BackendTestCase):
    def test_save_and_retrieve(self):
        _, storage, _ = self.make_client()
        from backend.storage.file_storage import new_prediction_id, validate_prediction_id

        prediction_id = new_prediction_id()
        array = np.zeros((8, 8, 3), dtype=np.uint8)
        storage.save_rgb_array(prediction_id, "heatmap", array)
        self.assertTrue(storage.get_file(prediction_id, "heatmap").is_file())
        with self.assertRaises(FileNotFoundError):
            storage.get_file(prediction_id, "overlay")
        with self.assertRaises(FileNotFoundError):
            validate_prediction_id("../escape")
        with self.assertRaises(ValueError):
            storage.save_rgb_array(prediction_id, "input", array)

    def test_artifact_route_rejects_malformed_ids_without_echoing_path_data(self):
        client, _, _ = self.make_client()
        response = client.get("/api/detections/%2e%2e%2fsecret/input")
        self.assertEqual(response.status_code, 404)
        self.assertNotIn("secret", response.text)
        self.assertNotIn(str(Path.home()), response.text)

    @unittest.skipIf(os.name == "nt", "symlink escape verification requires native Linux filesystem semantics")
    def test_storage_rejects_symlinked_artifacts_and_prediction_directories(self):
        _, storage, temporary = self.make_client()
        from backend.storage.file_storage import new_prediction_id

        prediction_id = new_prediction_id()
        prediction_dir = storage.prediction_dir(prediction_id)
        prediction_dir.mkdir()
        outside = Path(temporary.name) / "outside.png"
        outside.write_bytes(b"private fixture")
        (prediction_dir / "input.png").symlink_to(outside)
        with self.assertRaises(FileNotFoundError):
            storage.get_file(prediction_id, "input")

        (prediction_dir / "input.png").unlink()
        prediction_dir.rmdir()
        other_id = new_prediction_id()
        other_prediction = storage.prediction_dir(other_id)
        other_prediction.mkdir()
        (other_prediction / "input.png").write_bytes(b"private fixture")
        prediction_dir.symlink_to(other_prediction, target_is_directory=True)
        with self.assertRaises(FileNotFoundError):
            storage.get_file(prediction_id, "input")
        prediction_dir.unlink()
        external_dir = Path(temporary.name) / "outside-prediction"
        external_dir.mkdir()
        (external_dir / "input.png").write_bytes(b"outside fixture")
        prediction_dir.symlink_to(external_dir, target_is_directory=True)
        with self.assertRaises(FileNotFoundError):
            storage.get_file(prediction_id, "input")


class TestDetectorServicePaths(BackendTestCase):
    def test_bank_path_uses_phase1_logic(self):
        import tempfile
        from pathlib import Path

        service = DetectorService(bank_dir=Path(tempfile.gettempdir()) / "banks")
        self.assertEqual(service.bank_path("bottle").name, "feature_bank.pt")
        self.assertFalse(service.is_bank_available("bottle"))
        with self.assertRaises(ValueError):
            service.bank_path("phone")
