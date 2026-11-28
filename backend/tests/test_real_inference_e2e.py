"""Real E2E through the unified MVTec pipeline (skips without local prerequisites).

When enabled, this test uses one processed test image and a uniquely named
throwaway MongoDB database. It never falls back to ``model/inference`` or
touches the regular application database.
"""

import os
import tempfile
import unittest
from pathlib import Path

from backend.tests.mongo_test_safety import (
    UnsafeMongoTestConfiguration,
    resolve_mongo_test_target,
)

try:
    TEST_MONGO_TARGET = resolve_mongo_test_target()
    TEST_MONGO_ERROR = ""
except UnsafeMongoTestConfiguration as exc:
    TEST_MONGO_TARGET = None
    TEST_MONGO_ERROR = str(exc)

ARTIFACT_ROOT = Path(os.environ.get(
    "MVTEC_PIPELINE_ARTIFACT_DIR", "artifacts/production/mvtec_ad"
))
REQUIRED_ARTIFACTS = (
    ARTIFACT_ROOT / "classifier" / "classifier.pt",
    ARTIFACT_ROOT / "classifier" / "class_mapping.json",
    ARTIFACT_ROOT / "embeddings" / "train_embeddings.pt",
    ARTIFACT_ROOT / "calibration.json",
)
REASONS = [f"new pipeline artifact missing: {path}" for path in REQUIRED_ARTIFACTS if not path.is_file()]
THRESHOLD_CANDIDATES = (
    ARTIFACT_ROOT / "thresholds" / "exact_first" / "image_thresholds.json",
    ARTIFACT_ROOT / "thresholds" / "exact_knn" / "image_thresholds.json",
    ARTIFACT_ROOT / "image_thresholds.json",
)
if not any(path.is_file() for path in THRESHOLD_CANDIDATES):
    REASONS.append("new pipeline image-level threshold artifact missing")
if not (ARTIFACT_ROOT / "feature_banks" / "bottle" / "feature_bank.pt").is_file():
    REASONS.append("new pipeline bottle feature bank missing")
if not (ARTIFACT_ROOT / "feature_banks" / "bottle" / "bank_metadata.json").is_file():
    REASONS.append("new pipeline bottle bank metadata missing")

if TEST_MONGO_TARGET is None:
    REASONS.append(TEST_MONGO_ERROR)

if not REASONS:
    try:
        import torch
        hub_root = Path(torch.hub.get_dir())
        revision = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
        if not (hub_root / f"facebookresearch_dinov2_{revision}").is_dir():
            REASONS.append("pinned DINOv2 repository missing from local Torch Hub cache")
        if not (hub_root / "checkpoints" / "dinov2_vitb14_pretrain.pth").is_file():
            REASONS.append("pinned DINOv2 checkpoint missing from local Torch Hub cache")
    except ImportError:
        REASONS.append("torch is not installed")

TEST_IMAGE: Path | None = None
if not REASONS:
    test_dir = Path("datasets/mvtec_ad_processed/bottle/test")
    candidates = sorted(
        path for path in test_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    ) if test_dir.is_dir() else []
    TEST_IMAGE = candidates[0] if candidates else None
    if TEST_IMAGE is None:
        REASONS.append(f"no processed bottle test image under {test_dir}")

MongoClient = None
if not REASONS:
    try:
        from pymongo import MongoClient

        probe = MongoClient(TEST_MONGO_TARGET.uri, serverSelectionTimeoutMS=1500)
        probe.admin.command("ping")
        probe.close()
    except Exception:
        MongoClient = None
        REASONS.append("explicit disposable MongoDB test target is unavailable")


@unittest.skipIf(bool(REASONS), "unified pipeline E2E prerequisites missing: " + "; ".join(REASONS))
class TestRealInferenceEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient

        from backend.dependencies import (
            get_detection_repository, get_detection_service, get_optional_repository, get_storage,
        )
        from backend.main import app
        from backend.services.detection_service import DetectionService
        from backend.services.detector_service import DetectorService
        from backend.services.mvtec_pipeline_service import MVTECPipelineService
        from backend.storage.file_storage import FileStorage
        from backend.database.repository import DetectionRepository

        cls.temporary = tempfile.TemporaryDirectory()
        cls.storage = FileStorage(Path(cls.temporary.name) / "predictions")
        cls.mongo = MongoClient(TEST_MONGO_TARGET.uri, serverSelectionTimeoutMS=5000)
        cls.database_name = TEST_MONGO_TARGET.database_name
        cls.collection = cls.mongo[cls.database_name]["detections"]
        cls.repository = DetectionRepository(cls.collection)
        cls.pipeline = MVTECPipelineService(ARTIFACT_ROOT)
        if not cls.pipeline.initialize():
            cls.temporary.cleanup()
            cls.mongo.drop_database(cls.database_name)
            cls.mongo.close()
            raise unittest.SkipTest("new MVTec pipeline failed local readiness validation: " + cls.pipeline.status()["message"])
        cls.service = DetectionService(
            detectors=DetectorService(bank_dir=Path(cls.temporary.name) / "unused-legacy-banks"),
            storage=cls.storage,
            repository=cls.repository,
            pipeline=cls.pipeline,
        )
        app.dependency_overrides[get_storage] = lambda: cls.storage
        app.dependency_overrides[get_detection_repository] = lambda: cls.repository
        app.dependency_overrides[get_optional_repository] = lambda: cls.repository
        app.dependency_overrides[get_detection_service] = lambda: cls.service
        cls.client = TestClient(app)
        cls.image_bytes = TEST_IMAGE.read_bytes()

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "client"):
            cls.client.close()
        if hasattr(cls, "mongo"):
            cls.mongo.drop_database(cls.database_name)
            cls.mongo.close()
        if hasattr(cls, "temporary"):
            cls.temporary.cleanup()
        from backend.main import app
        app.dependency_overrides.clear()

    def test_real_unified_pipeline_api_artifacts_and_history(self):
        response = self.client.post(
            "/api/detect", files={"file": ("real.png", self.image_bytes, "image/png")}
        )
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        for key in (
            "prediction_id", "category", "classification_confidence", "decision",
            "threshold", "anomaly_score", "processing_time_ms", "result",
        ):
            self.assertIn(key, body)
        self.assertGreater(body["processing_time_ms"], 0)
        prediction_id = body["prediction_id"]
        record = self.repository.get_detection(prediction_id)
        self.assertEqual(record["category"], body["category"])
        self.assertEqual(record["decision"], body["decision"])
        self.assertEqual(self.client.get("/api/detections").json()["total"], 1)
        self.assertEqual(self.client.get(f"/api/detections/{prediction_id}").status_code, 200)
        for kind in ("input", "heatmap", "overlay"):
            artifact = self.client.get(f"/api/detections/{prediction_id}/{kind}")
            self.assertEqual(artifact.status_code, 200)
            self.assertEqual(artifact.headers["content-type"], "image/png")


if __name__ == "__main__":
    unittest.main()
