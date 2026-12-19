from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from PIL import Image
import torch

from mvtec_system.core.dinov2 import DINOv2Config, DINOv2Features
from mvtec_system.data.dataset_spec import validate_dataset
from mvtec_system.training import (
    TrainingConfig,
    classifier_mode_for_category_count,
    create_training_spec,
    prepare_training,
)


class FakeFrozenEncoder:
    def __init__(self, config: DINOv2Config):
        self.config = config
        self.patch_grid = (1, 1)
        self.padded_size = (256, 256)

    def forward(self, images: torch.Tensor) -> DINOv2Features:
        means = images.mean(dim=(2, 3))
        embedding = torch.cat((means, means[:, :1]), dim=1)
        return DINOv2Features(embedding, means[:, None, :2])

    def metadata(self):
        return {
            "model_name": self.config.model_name,
            "model_revision": self.config.model_revision,
            "patch_feature_key": self.config.patch_feature_key,
            "image_size": list(self.config.image_size),
            "padding": [0, 0],
            "mean": list(self.config.mean),
            "std": list(self.config.std),
            "l2_normalize_patches": self.config.l2_normalize_patches,
            "embedding_dimension": 2,
            "patch_grid": [1, 1],
        }


class TrainingPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def dataset(self, count: int, images_per_category: int = 4, *, labeled: bool = False):
        root = self.root / f"data_{count}_{images_per_category}"
        root.mkdir()
        for index in range(count):
            category = f"product_{index:02d}"
            good = root / category / "train" / "good"
            good.mkdir(parents=True)
            for image_id in range(images_per_category):
                color = ((index * 31 + image_id) % 255, (index * 17 + 40) % 255, (image_id * 53 + 20) % 255)
                Image.new("RGB", (12, 10), color).save(good / f"image_{image_id:02d}.png")
            if labeled:
                test_good = root / category / "test" / "good"
                test_defect = root / category / "test" / "scratch"
                masks = root / category / "ground_truth" / "scratch"
                test_good.mkdir(parents=True)
                test_defect.mkdir(parents=True)
                masks.mkdir(parents=True)
                Image.new("RGB", (12, 10), (20 + index, 30, 40)).save(test_good / "good.png")
                Image.new("RGB", (12, 10), (40 + index, 50, 60)).save(test_defect / "defect.png")
                Image.new("L", (12, 10), 255).save(masks / "defect_mask.png")
        result = validate_dataset(root, profile="labeled_evaluation" if labeled else "train_only_anomaly", validation_level="full")
        self.assertTrue(result.valid, result.to_dict())
        return result.spec

    def test_category_count_selects_mode_without_fixed_category_limit(self) -> None:
        expected = {1: "single_category", 2: "binary_logistic_regression", 3: "multiclass_logistic_regression", 15: "multiclass_logistic_regression", 16: "multiclass_logistic_regression"}
        for count, mode in expected.items():
            with self.subTest(count=count):
                self.assertEqual(classifier_mode_for_category_count(count), mode)
                spec = create_training_spec(self.dataset(count), TrainingConfig(prepare_exact_knn=False))
                self.assertEqual(spec.classifier_mode, mode)

    def test_single_category_preparation_has_no_fake_classifier_confidence(self) -> None:
        result = prepare_training(self.dataset(1), TrainingConfig(prepare_exact_knn=False))
        self.assertIsNone(result.classifier)
        self.assertIsNone(result.routing_calibration)
        self.assertEqual(result.stage_status["automatic_product_routing"], "unsupported_requires_trusted_context")
        self.assertFalse(result.provenance()["deployment_ready"])

    def test_single_category_can_prepare_exact_knn_without_classifier(self) -> None:
        config = TrainingConfig(prepare_exact_knn=True)
        result = prepare_training(self.dataset(1), config, encoder=FakeFrozenEncoder(config.encoder_config))
        self.assertIsNone(result.classifier)
        self.assertEqual(len(result.exact_knn_bank_metadata), 1)
        self.assertEqual(len(result.image_thresholds["categories"]), 1)

    def test_binary_and_multiclass_run_existing_embedding_and_classifier_stages(self) -> None:
        for count, mode in ((2, "binary_logistic_regression"), (3, "multiclass_logistic_regression")):
            with self.subTest(count=count):
                dataset = self.dataset(count)
                config = TrainingConfig(prepare_exact_knn=False)
                result = prepare_training(dataset, config, encoder=FakeFrozenEncoder(config.encoder_config))
                self.assertEqual(result.training_spec.classifier_mode, mode)
                self.assertEqual(result.classifier["class_count"], count)
                self.assertIsNotNone(result.classification_report)
                self.assertIsNotNone(result.routing_calibration)
                self.assertFalse(result.provenance()["deployment_ready"])

    def test_binary_training_accepts_full_validated_jpeg_image_fixtures(self) -> None:
        root = self.root / "binary_jpeg"
        colors = ((20, 30, 40), (50, 60, 70))
        for category_index, category in enumerate(("part_a", "part_b")):
            for image_index, color in enumerate(colors):
                path = root / category / "train" / "good" / f"normal_{image_index}.jpg"
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (19, 15), tuple((value + category_index * 20) % 255 for value in color)).save(path, format="JPEG")
        validation = validate_dataset(root, profile="train_only_anomaly", validation_level="full")
        self.assertTrue(validation.valid, [issue.to_dict() for issue in validation.errors])
        self.assertTrue(validation.training_eligible)
        self.assertEqual(validation.spec.current_production_classifier_eligible, False)
        config = TrainingConfig(prepare_exact_knn=False)
        first = prepare_training(validation.spec, config, encoder=FakeFrozenEncoder(config.encoder_config))
        second = prepare_training(validation.spec, config, encoder=FakeFrozenEncoder(config.encoder_config))
        self.assertEqual(first.training_spec.classifier_mode, "binary_logistic_regression")
        self.assertEqual(first.split_records, second.split_records)
        self.assertEqual(first.classifier["class_count"], 2)
        self.assertFalse(first.provenance()["deployment_ready"])

    def test_processed_training_paths_do_not_collide_for_same_stem_extensions(self) -> None:
        root = self.root / "same_stem_extensions"
        for category_index, category in enumerate(("part_a", "part_b")):
            leaf = root / category / "train" / "good"
            leaf.mkdir(parents=True)
            Image.new("RGB", (15, 13), (20 + category_index, 30, 40)).save(leaf / "example.jpg", format="JPEG")
            Image.new("RGB", (15, 13), (70 + category_index, 80, 90)).save(leaf / "example.png", format="PNG")
        validation = validate_dataset(root, profile="train_only_anomaly", validation_level="full")
        self.assertTrue(validation.valid, [issue.to_dict() for issue in validation.errors])
        output = self.root / "same_stem_output"
        config = TrainingConfig(prepare_exact_knn=False, output_dir=output)
        result = prepare_training(validation.spec, config, encoder=FakeFrozenEncoder(config.encoder_config))
        processed_root = output / "processed_train_validation"
        processed = sorted(processed_root.rglob("*.png"))
        relative_paths = [path.relative_to(processed_root).as_posix() for path in processed]
        self.assertEqual(len(processed), 4)
        self.assertEqual(len(set(path.casefold() for path in relative_paths)), 4)
        self.assertEqual(result.training_spec.classifier_mode, "binary_logistic_regression")

    def test_training_outputs_are_separate_from_test_and_patchcore_packaging(self) -> None:
        result = prepare_training(self.dataset(2), TrainingConfig(prepare_exact_knn=False), encoder=FakeFrozenEncoder(DINOv2Config()))
        self.assertEqual(result.evaluation_inventory["test_images_used"], False)
        self.assertEqual(result.stage_status["patchcore_artifact_build"], "deferred_to_task_2_5")
        self.assertFalse(result.provenance()["deployment_ready"])
        self.assertEqual(result.patchcore_input_contract["input_preprocessing"]["image_size"], [320, 320])
        self.assertEqual(result.patchcore_input_contract["source_split"], "train/good")
        self.assertTrue(result.patchcore_input_contract["source_paths_are_relative"])
        self.assertTrue(all(
            item["relative_path"].split("/")[1:3] == ["train", "good"]
            for category_rows in result.patchcore_input_contract["categories"].values()
            for item in category_rows
        ))

    def test_labeled_evaluation_metadata_is_retained_without_test_leakage(self) -> None:
        dataset = self.dataset(3, labeled=True)
        config = TrainingConfig(prepare_exact_knn=False)
        result = prepare_training(dataset, config, encoder=FakeFrozenEncoder(config.encoder_config))
        self.assertTrue(all(record.relative_path.split("/")[1:3] == ["train", "good"] for record in result.split_records))
        self.assertFalse(result.evaluation_inventory["test_images_used"])
        self.assertFalse(result.evaluation_inventory["masks_used"])
        self.assertEqual(result.evaluation_inventory["mask_association_count"], 3)

    def test_split_is_deterministic_and_stale_inventory_fails_before_use(self) -> None:
        dataset = self.dataset(2)
        config = TrainingConfig(prepare_exact_knn=False)
        first = prepare_training(dataset, config, encoder=FakeFrozenEncoder(config.encoder_config))
        second = prepare_training(dataset, config, encoder=FakeFrozenEncoder(config.encoder_config))
        self.assertEqual([row.to_dict() for row in first.split_records], [row.to_dict() for row in second.split_records])
        changed = dataset.canonical_root / Path(dataset.categories[0].train_good[0].relative_path)
        Image.new("RGB", (11, 10), (1, 2, 3)).save(changed)
        output = self.root / "must_not_be_created"
        stale_config = TrainingConfig(prepare_exact_knn=False, output_dir=output)
        with self.assertRaisesRegex(ValueError, "Stale DatasetSpec"):
            prepare_training(dataset, stale_config, encoder=FakeFrozenEncoder(stale_config.encoder_config))
        self.assertFalse(output.exists())

    def test_duplicate_content_crossing_split_and_partial_failure_cleanup(self) -> None:
        dataset = self.dataset(1, images_per_category=4)
        first = dataset.categories[0].train_good[0]
        duplicate = dataset.categories[0].train_good[1]
        source = dataset.canonical_root / Path(first.relative_path)
        dest = dataset.canonical_root / Path(duplicate.relative_path)
        dest.write_bytes(source.read_bytes())
        refreshed = validate_dataset(dataset.canonical_root, profile="train_only_anomaly", validation_level="full").spec
        config = TrainingConfig(prepare_exact_knn=False)
        # The duplicate pair may land on one side, but the full repeated group is guaranteed to span a split.
        for item in refreshed.categories[0].train_good[2:]:
            (refreshed.canonical_root / Path(item.relative_path)).write_bytes(source.read_bytes())
        refreshed = validate_dataset(refreshed.canonical_root, profile="train_only_anomaly", validation_level="full").spec
        with self.assertRaisesRegex(ValueError, "Exact duplicate"):
            prepare_training(refreshed, config)

        class FailingEncoder(FakeFrozenEncoder):
            def forward(self, images):
                raise RuntimeError("synthetic stage failure")

        dataset = self.dataset(2)
        output = self.root / "partial_output"
        failing_config = TrainingConfig(prepare_exact_knn=False, output_dir=output)
        with self.assertRaisesRegex(RuntimeError, "synthetic stage failure"):
            prepare_training(dataset, failing_config, encoder=FailingEncoder(failing_config.encoder_config))
        self.assertFalse(output.exists())

    def test_dynamic_category_banks_and_thresholds_use_existing_stages(self) -> None:
        dataset = self.dataset(2)
        config = TrainingConfig(prepare_exact_knn=True)
        result = prepare_training(dataset, config, encoder=FakeFrozenEncoder(config.encoder_config))
        self.assertEqual(set(result.exact_knn_bank_metadata), set(dataset.category_to_index))
        self.assertEqual(set(result.image_thresholds["categories"]), set(dataset.category_to_index))
        self.assertEqual(set(result.pixel_thresholds["categories"]), set(dataset.category_to_index))
        self.assertTrue(all(value["sampling"].startswith("none") for value in result.exact_knn_bank_metadata.values()))


if __name__ == "__main__":
    unittest.main()
