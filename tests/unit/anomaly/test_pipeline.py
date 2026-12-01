"""Tests for the one-forward unified inference pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch

from mvtec_system import (
    DINOv2Config,
    DINOv2Features,
    calibrate_category_image_thresholds,
    calibrate_category_pixel_thresholds,
    infer_image,
)


class FakeEncoder:
    def __init__(self, accepted: bool = True) -> None:
        self.config = DINOv2Config()
        self.patch_grid = (1, 2)
        self.padded_size = (256, 256)
        self.calls = 0
        self.accepted = accepted

    def metadata(self):
        return {
            "model_name": self.config.model_name,
            "model_revision": self.config.model_revision,
            "patch_feature_key": self.config.patch_feature_key,
            "global_feature_key": self.config.global_feature_key,
            "image_size": list(self.config.image_size),
            "mean": list(self.config.mean),
            "std": list(self.config.std),
            "l2_normalize_patches": True,
            "padding": [0, 0],
            "patch_grid": list(self.patch_grid),
            "embedding_dimension": 2,
        }

    def forward(self, images):
        del images
        self.calls += 1
        global_embedding = torch.tensor([[5.0, 0.0]]) if self.accepted else torch.tensor([[0.0, 5.0]])
        patch_embeddings = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
        return DINOv2Features(global_embedding, patch_embeddings)


class PipelineTests(unittest.TestCase):
    @staticmethod
    def make_binary_classifier():
        # Equivalent one-logit form of the old two-logit [x, y] fixture:
        # softmax([x, y]) == softmax([0, y - x]).
        return {
            "weights": torch.tensor([[-1.0, 1.0]]),
            "bias": torch.zeros(1),
            "classifier_mode": "binary_logistic_regression",
            "representation_version": 2,
            "classes": torch.tensor([0, 1], dtype=torch.int64),
            "class_count": 2,
            "coefficient_rows": 1,
        }

    def make_artifacts(self, root: Path):
        encoder = FakeEncoder()
        bank_directory = root / "bottle"
        bank_directory.mkdir()
        metadata = {
            "category": "bottle",
            **encoder.metadata(),
            "feature_key": encoder.config.patch_feature_key,
            "l2_normalization": True,
        }
        torch.save(
            {"features": torch.tensor([[1.0, 0.0], [0.0, 1.0]]), "metadata": metadata},
            bank_directory / "feature_bank.pt",
        )
        (bank_directory / "bank_metadata.json").write_text(
            json.dumps(metadata), encoding="utf-8"
        )
        return encoder

    def make_common_inputs(self):
        classifier = self.make_binary_classifier()
        reference = {"embeddings": torch.tensor([[5.0, 0.0], [0.0, 5.0]])}
        mapping = {"bottle": 0, "cable": 1}
        calibration = {
            "confidence_threshold": 0.9,
            "nearest_global_distance_threshold": 1.0,
        }
        return classifier, reference, mapping, calibration

    def test_pipeline_forwards_encoder_once_and_returns_anomaly_result(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "input.png"
            Image.new("RGB", (256, 256), color=(255, 255, 255)).save(image_path)
            encoder = self.make_artifacts(root)
            image_thresholds = calibrate_category_image_thresholds({"bottle": [0.1, 0.2]}, 0.5)
            pixel_thresholds = calibrate_category_pixel_thresholds({"bottle": [0.1, 0.2]}, 0.5)
            result = infer_image(
                image_path,
                encoder,
                *self.make_common_inputs(),
                root,
                image_thresholds,
                pixel_thresholds,
            )

        self.assertEqual(encoder.calls, 1)
        self.assertEqual(result["status"], "known_product_category")
        self.assertEqual(result["category"], "bottle")
        self.assertEqual(result["bank_status"], "compatible")
        self.assertEqual(result["label"], "GOOD")
        self.assertEqual(result["anomaly_score"], 0.0)
        self.assertEqual(tuple(result["anomaly_map"].shape), (256, 256))
        self.assertEqual(result["binary_mask"].dtype, bool)

    def test_rejected_product_stops_before_bank_loading(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "input.png"
            Image.new("RGB", (256, 256), color=(255, 255, 255)).save(image_path)
            encoder = self.make_artifacts(root)
            encoder.accepted = False
            classifier, reference, mapping, calibration = self.make_common_inputs()
            calibration["classification_confidence_threshold"] = 0.99999
            result = infer_image(
                image_path,
                encoder,
                classifier,
                reference,
                mapping,
                calibration,
                root,
            )

        self.assertTrue(result["rejected"])
        self.assertEqual(result["status"], "unknown_product_category")
        self.assertIsNone(result["category"])
        self.assertIsNone(result["anomaly_score"])

    def test_anomaly_decision_schema_for_rejected_and_thresholded_inference(self) -> None:
        image_thresholds = calibrate_category_image_thresholds({"bottle": [0.1, 0.2]}, 0.5)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            accepted_root = root / "accepted"
            accepted_root.mkdir()
            accepted_image = accepted_root / "input.png"
            Image.new("RGB", (256, 256), color=(255, 255, 255)).save(accepted_image)
            accepted_encoder = self.make_artifacts(accepted_root)
            accepted = infer_image(
                accepted_image,
                accepted_encoder,
                *self.make_common_inputs(),
                accepted_root,
                image_thresholds,
            )

            rejected_root = root / "rejected"
            rejected_root.mkdir()
            rejected_image = rejected_root / "input.png"
            Image.new("RGB", (256, 256), color=(255, 255, 255)).save(rejected_image)
            rejected_encoder = self.make_artifacts(rejected_root)
            rejected_encoder.accepted = False
            classifier, reference, mapping, calibration = self.make_common_inputs()
            calibration["classification_confidence_threshold"] = 0.99999
            rejected = infer_image(
                rejected_image,
                rejected_encoder,
                classifier,
                reference,
                mapping,
                calibration,
                rejected_root,
                image_thresholds,
            )

        self.assertEqual(accepted["anomaly_decision"], "GOOD")
        self.assertFalse(accepted["anomaly_decision_is_defect"])
        self.assertEqual(accepted["anomaly_decision_source"], "exact_knn")
        self.assertEqual(accepted["anomaly_decision_status"], "available")
        self.assertEqual(accepted["decision"], accepted["anomaly_decision"])
        self.assertEqual(accepted["decision_source"], "exact_knn")

        self.assertTrue(rejected["rejected"])
        self.assertIsNone(rejected["category"])
        self.assertIsNone(rejected["anomaly_decision"])
        self.assertIsNone(rejected["anomaly_decision_is_defect"])
        self.assertIsNone(rejected["anomaly_decision_source"])
        self.assertEqual(rejected["anomaly_decision_status"], "not_run")
        self.assertIsNone(rejected["decision"])
        self.assertEqual(rejected["decision_status"], "not_run")

    def test_single_category_runs_anomaly_detection_without_classifier(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "input.png"
            Image.new("RGB", (256, 256), color=(255, 255, 255)).save(image_path)
            encoder = self.make_artifacts(root)
            result = infer_image(
                image_path,
                encoder,
                None,
                None,
                {"bottle": 0},
                {},
                root,
            )

        self.assertFalse(result["classification_enabled"])
        self.assertEqual(result["category"], "bottle")
        self.assertEqual(result["status"], "known_product_category")
        self.assertEqual(result["anomaly_score"], 0.0)

    def test_low_confidence_product_stops_before_knn(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "input.png"
            Image.new("RGB", (256, 256), color=(255, 255, 255)).save(image_path)
            encoder = self.make_artifacts(root)
            classifier = {
                "weights": torch.zeros(4, 2),
                "bias": torch.zeros(4),
            }
            reference = {"embeddings": torch.tensor([[5.0, 0.0], [0.0, 5.0]])}
            mapping = {"bottle": 0, "cable": 1, "capsule": 2, "carpet": 3}
            calibration = {
                "confidence_threshold": 0.0,
                "nearest_global_distance_threshold": 1.0,
            }
            with patch("mvtec_system.pipeline.nearest_neighbor_scores") as knn:
                with patch("mvtec_system.pipeline._load_inference_bank") as load_bank:
                    result = infer_image(
                        image_path,
                        encoder,
                        classifier,
                        reference,
                        mapping,
                        calibration,
                        root,
                    )
        self.assertTrue(result["rejected"])
        self.assertEqual(result["status"], "unknown_product_category")
        self.assertIsNone(result["category"])
        knn.assert_not_called()
        load_bank.assert_not_called()

    def test_global_distance_ood_keeps_category_and_runs_localization(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "input.png"
            Image.new("RGB", (256, 256), color=(255, 255, 255)).save(image_path)
            encoder = self.make_artifacts(root)
            classifier = self.make_binary_classifier()
            reference = {"embeddings": torch.tensor([[0.0, 0.0], [0.0, 0.0]])}
            mapping = {"bottle": 0, "cable": 1}
            calibration = {
                "classification_confidence_threshold": 0.5,
                "global_distance_defect_threshold": 1.0,
                "nearest_global_distance_threshold": 1.0,
            }
            result = infer_image(
                image_path,
                encoder,
                classifier,
                reference,
                mapping,
                calibration,
                root,
            )

        self.assertFalse(result["rejected"])
        self.assertEqual(result["category"], "bottle")
        self.assertTrue(result["global_distance_ood"])
        self.assertEqual(result["global_distance_threshold"], 1.0)
        self.assertEqual(result["anomaly_score"], 0.0)
        self.assertEqual(tuple(result["anomaly_map"].shape), (256, 256))


if __name__ == "__main__":
    unittest.main()
