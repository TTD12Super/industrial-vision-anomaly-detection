"""Tests for offline, train/good-only candidate artifact generation."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from mvtec_system.anomaly.feature_bank import FeatureBankResult
from mvtec_system.anomaly.knn import nearest_neighbor_scores
from mvtec_system.classification.router import resolve_category_bank
from mvtec_system.anomaly.thresholds import (
    calibrate_category_image_thresholds,
    calibrate_category_pixel_thresholds,
)
from mvtec_system.core.dinov2 import DINOv2Config, SharedDINOv2
from mvtec_system.production import pipeline
from backend.services.mvtec_pipeline_service import MVTECPipelineService


class ArtifactOnlyTests(unittest.TestCase):
    def test_sequential_category_thresholds_match_existing_calibration(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [
                {"category": category, "split": split, "image_path": f"{category}/{split}/good/{i}.png"}
                for category in ("alpha", "beta")
                for split in ("train", "validation")
                for i in range(2)
            ]
            train_paths = {
                category: [root / category / "train" / "good" / f"{i}.png" for i in range(2)]
                for category in ("alpha", "beta")
            }
            created: list[weakref.ReferenceType[torch.Tensor]] = []

            def make_bank(bank_root, category, paths, processed_root, encoder, **kwargs):
                del bank_root, paths, processed_root, encoder, kwargs
                if created:
                    self.assertIsNone(created[-1]())
                features = torch.tensor([[0.0], [1.0]], dtype=torch.float32)
                created.append(weakref.ref(features))
                bank_path = root / category / "feature_bank.pt"
                bank_path.parent.mkdir(parents=True, exist_ok=True)
                return FeatureBankResult(features, {"category": category}, False, bank_path)

            def score(path, encoder, bank, k):
                del encoder, bank, k
                base = 1.0 if "alpha" in str(path) else 3.0
                value = float(Path(path).stem) if Path(path).stem.isdigit() else 0.0
                return base + value, np.full((2, 2), base + value, dtype=np.float32)

            with (
                patch.object(pipeline, "load_or_build_feature_bank", side_effect=make_bank),
                patch.object(pipeline, "_score_with_bank", new=score),
            ):
                _, image_result, pixel_result = pipeline._artifact_only_thresholds(
                    rows,
                    root,
                    train_paths,
                    ["alpha", "beta"],
                    object(),
                    root / "banks",
                    pipeline.ProductionConfig(batch_size=1),
                )

            old_image = {
                category: [1.0, 2.0] if category == "alpha" else [3.0, 4.0]
                for category in ("alpha", "beta")
            }
            old_pixels = {
                category: [value] * 4 + [value + 1.0] * 4
                for category, value in (("alpha", 1.0), ("beta", 3.0))
            }
            self.assertEqual(
                image_result,
                calibrate_category_image_thresholds(old_image, 0.99),
            )
            self.assertEqual(
                pixel_result,
                calibrate_category_pixel_thresholds(old_pixels, 0.99),
            )
            self.assertEqual(len(created), 2)
            self.assertIsNone(created[-1]())

    def test_chunked_exact_knn_matches_full_distance_reference(self) -> None:
        torch.manual_seed(17)
        queries = torch.randn(19, 5)
        bank = torch.randn(73, 5)
        expected = torch.cdist(queries, bank).min(dim=1).values
        actual = nearest_neighbor_scores(
            queries, bank, k=1, query_chunk_size=4, bank_chunk_size=9
        )
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6, rtol=1e-6))

    def test_artifact_only_avoids_dataset_preprocessing_and_test_evaluation(self) -> None:
        categories = [f"category_{index:02d}" for index in range(15)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "datasets" / "mvtec_ad"
            processed = root / "datasets" / "mvtec_ad_processed"
            for category in categories:
                for split in ("train", "test", "ground_truth"):
                    (raw / category / split).mkdir(parents=True)
                    (processed / category / split).mkdir(parents=True)
                good = processed / category / "train" / "good"
                good.mkdir()
                for index in range(2):
                    (good / f"{index}.png").write_bytes(b"source image placeholder")

            output = root / "candidate"
            reports = root / "reports"
            mapping = {category: index for index, category in enumerate(categories)}
            encoder = SimpleNamespace(
                device=torch.device("cpu"),
                patch_grid=(19, 19),
                metadata=lambda: {
                    "model_name": "dinov2_vitb14",
                    "model_revision": DINOv2Config().model_revision,
                    "patch_feature_key": "x_norm_patchtokens",
                    "global_feature_key": "x_norm_clstoken",
                    "embedding_dimension": 768,
                    "patch_grid": [19, 19],
                    "image_size": [256, 256],
                },
            )

            def embeddings(rows, split, *args, **kwargs):
                del args, kwargs
                selected = [row for row in rows if row["split"] == split]
                return {
                    "embeddings": torch.zeros((len(selected), 768)),
                    "labels": torch.tensor([mapping[row["category"]] for row in selected]),
                    "image_paths": [row["image_path"] for row in selected],
                    "categories": [row["category"] for row in selected],
                    "split": split,
                }

            def save_embeddings(output_dir, *args):
                output_dir.mkdir(parents=True)
                (output_dir / "train_embeddings.pt").touch()
                (output_dir / "validation_embeddings.pt").touch()
                (output_dir / "class_mapping.json").touch()
                (output_dir / "embedding_metadata.json").touch()

            def save_classifier(output_dir, *args):
                output_dir.mkdir(parents=True)
                (output_dir / "classifier.pt").touch()
                (output_dir / "class_mapping.json").write_text("{}", encoding="utf-8")

            threshold = {
                "artifact_version": "v1",
                "threshold_type": "image_level",
                "calibration_split": "known_normal_validation",
                "target_acceptance_rate": 0.99,
                "categories": {category: {"threshold": 1.0} for category in categories},
            }
            pixel_threshold = {**threshold, "threshold_type": "pixel_level"}

            def fake_banks(rows, processed_root, train_paths, selected_categories, encoder, bank_root, config):
                del rows, processed_root, train_paths, encoder, config
                metadata_by_category = {}
                for category in selected_categories:
                    category_dir = bank_root / category
                    category_dir.mkdir(parents=True)
                    (category_dir / "feature_bank.pt").touch()
                    metadata = {"category": category}
                    (category_dir / "bank_metadata.json").write_text(
                        json.dumps(metadata), encoding="utf-8"
                    )
                    metadata_by_category[category] = metadata
                return metadata_by_category, threshold, pixel_threshold

            def fake_backend_load(service):
                service._mapping = dict(mapping)

            config = pipeline.ProductionConfig(
                dataset_root=raw,
                processed_root=processed,
                artifact_output_dir=output,
                report_root=reports,
                artifacts_only=True,
                torch_hub_dir=root / "torchhub",
                batch_size=1,
            )
            with (
                patch.object(pipeline, "SharedDINOv2", return_value=encoder),
                patch.object(pipeline, "build_global_embedding_artifact", side_effect=embeddings),
                patch.object(pipeline, "make_embedding_metadata", return_value={"class_mapping": mapping}),
                patch.object(pipeline, "save_embedding_artifacts", side_effect=save_embeddings),
                patch.object(pipeline, "fit_linear_classifier", return_value={"weights": torch.zeros(15, 768)}),
                patch.object(pipeline, "save_linear_classifier", side_effect=save_classifier),
                patch.object(pipeline, "calibrate_open_set_thresholds", return_value={"class_mapping": mapping}),
                patch.object(pipeline, "save_calibration", side_effect=lambda path, payload: Path(path).write_text("{}", encoding="utf-8")),
                patch.object(pipeline, "_artifact_only_thresholds", side_effect=fake_banks),
                patch.object(pipeline, "resolve_category_bank", return_value=SimpleNamespace(status="compatible", reason="ok")),
                patch.object(pipeline, "load_feature_bank", return_value=torch.empty(0, 0)),
                patch(
                    "backend.services.mvtec_pipeline_service.MVTECPipelineService._load_artifacts",
                    autospec=True,
                    side_effect=fake_backend_load,
                ),
                patch.object(pipeline, "prepare_mvtec_dataset", side_effect=AssertionError("preprocessing called")),
                patch.object(pipeline, "validate_raw_dataset", side_effect=AssertionError("raw validation called")),
                patch.object(pipeline, "discover_mvtec_test_images", side_effect=AssertionError("test discovery called")),
            ):
                result = pipeline._run_artifacts_only(config)

            provenance = json.loads((output / "artifact_manifest.json").read_text(encoding="utf-8"))
            split_rows = (output / "classification_split.csv").read_text(encoding="utf-8")
            self.assertEqual(result["status"], "complete")
            self.assertEqual(len(provenance["category_mapping"]), 15)
            self.assertTrue(provenance["train_validation_disjoint"])
            self.assertFalse(provenance["test_data_used"])
            self.assertFalse(provenance["ground_truth_masks_used"])
            self.assertIn("validation", split_rows)
            self.assertEqual(json.loads((output / "run_status.json").read_text())["status"], "complete")

    def test_existing_candidate_directory_is_never_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "dataset"
            raw.mkdir()
            output = root / "existing"
            output.mkdir()
            sentinel = output / "sentinel.txt"
            sentinel.write_text("keep", encoding="utf-8")
            config = pipeline.ProductionConfig(
                dataset_root=raw,
                artifact_output_dir=output,
                artifacts_only=True,
                torch_hub_dir=root / "hub",
            )
            with self.assertRaises(FileExistsError):
                pipeline._run_artifacts_only(config)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")

    def test_offline_encoder_uses_local_cache_and_never_requests_download(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            hub = Path(directory)
            config = DINOv2Config()
            (hub / f"facebookresearch_dinov2_{config.model_revision}").mkdir()
            checkpoint = hub / "checkpoints" / f"{config.model_name}_pretrain.pth"
            checkpoint.parent.mkdir()
            checkpoint.touch()
            encoder = SharedDINOv2.__new__(SharedDINOv2)
            encoder.config = config
            encoder.artifact_root = hub
            encoder.torch_hub_dir = hub
            encoder.offline = True

            with (
                patch("torch.hub.load", return_value="local-model") as load,
                patch("torch.hub.download_url_to_file") as download,
            ):
                self.assertEqual(encoder._load_backbone(), "local-model")
            self.assertEqual(load.call_args.kwargs["source"], "local")
            download.assert_not_called()

    def test_offline_encoder_fails_before_model_load_when_cache_missing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            encoder = SharedDINOv2.__new__(SharedDINOv2)
            encoder.config = DINOv2Config()
            encoder.artifact_root = Path(directory)
            encoder.torch_hub_dir = Path(directory)
            encoder.offline = True
            with patch("torch.hub.load") as load:
                with self.assertRaises(FileNotFoundError):
                    encoder._load_backbone()
            load.assert_not_called()

    def test_backend_loader_accepts_candidate_layout_and_bank_metadata(self) -> None:
        categories = [f"category_{index:02d}" for index in range(15)]
        mapping = {category: index for index, category in enumerate(categories)}
        encoder_metadata = {
            "model_name": "dinov2_vitb14",
            "model_revision": DINOv2Config().model_revision,
            "patch_feature_key": "x_norm_patchtokens",
            "image_size": [256, 256],
            "padding": [10, 10],
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "l2_normalize_patches": True,
            "embedding_dimension": 768,
            "patch_grid": [19, 19],
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            classifier_dir = root / "classifier"
            embeddings_dir = root / "embeddings"
            thresholds_dir = root / "thresholds" / "exact_first"
            bank_root = root / "feature_banks"
            classifier_dir.mkdir()
            embeddings_dir.mkdir()
            thresholds_dir.mkdir(parents=True)
            torch.save(
                {
                    "weights": torch.zeros(15, 4),
                    "bias": torch.zeros(15),
                    "classes": torch.arange(15),
                    "class_count": 15,
                },
                classifier_dir / "classifier.pt",
            )
            (classifier_dir / "class_mapping.json").write_text(
                json.dumps({"category_to_index": mapping}), encoding="utf-8"
            )
            torch.save(
                {
                    "embeddings": torch.zeros(15, 4),
                    "labels": torch.arange(15),
                    "split": "train",
                },
                embeddings_dir / "train_embeddings.pt",
            )
            (root / "calibration.json").write_text(
                json.dumps({"class_mapping": mapping}), encoding="utf-8"
            )
            (thresholds_dir / "image_thresholds.json").write_text(
                json.dumps({
                    "threshold_type": "image_level",
                    "categories": {category: {"threshold": 0.5} for category in categories},
                }),
                encoding="utf-8",
            )
            for category in categories:
                category_dir = bank_root / category
                category_dir.mkdir(parents=True)
                (category_dir / "feature_bank.pt").touch()
                (category_dir / "bank_metadata.json").write_text(
                    json.dumps({"category": category, **{
                        "model_name": encoder_metadata["model_name"],
                        "model_revision": encoder_metadata["model_revision"],
                        "feature_key": encoder_metadata["patch_feature_key"],
                        "image_size": encoder_metadata["image_size"],
                        "padding": encoder_metadata["padding"],
                        "mean": encoder_metadata["mean"],
                        "std": encoder_metadata["std"],
                        "l2_normalization": encoder_metadata["l2_normalize_patches"],
                        "embedding_dimension": encoder_metadata["embedding_dimension"],
                        "patch_grid": encoder_metadata["patch_grid"],
                    }}),
                    encoding="utf-8",
                )

            service = MVTECPipelineService(root)
            service._load_artifacts()
            self.assertEqual(service.categories, categories)
            for category in categories:
                resolution = resolve_category_bank(bank_root, category, encoder_metadata)
                self.assertEqual(resolution.status, "compatible")


if __name__ == "__main__":
    unittest.main()
