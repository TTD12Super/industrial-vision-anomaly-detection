from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from PIL import Image

from mvtec_system.data.dataset_spec import (
    _component_collision_key,
    mapping_from_category_inventory,
    resolve_dataset_root,
    validate_category_mapping,
    validate_dataset,
)


class DatasetSpecTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)

    def image(self, path: Path, color: tuple[int, int, int] | int, mode: str = "RGB") -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new(mode, (8, 6), color).save(path)

    def training_dataset(self, root: Path, categories: list[str], count: int = 2) -> Path:
        for category_index, category in enumerate(categories):
            for image_index in range(count):
                # Distinct contents avoid triggering the intentional duplicate warning.
                color = ((category_index * 17 + image_index * 31) % 255, image_index, category_index)
                self.image(root / category / "train" / "good" / f"{image_index:03}.png", color)
        return root

    def test_training_only_category_count_matrix_and_deterministic_mapping(self) -> None:
        for count in (1, 2, 3, 15, 16):
            with self.subTest(count=count):
                names = [f"component_{index:02}" for index in reversed(range(count))]
                result = validate_dataset(self.training_dataset(self.base / f"set_{count}", names), profile="train_only_anomaly")
                self.assertTrue(result.valid, [issue.code for issue in result.errors])
                self.assertEqual(result.category_count, count)
                self.assertEqual(list(result.category_to_index), sorted(names))
                self.assertEqual(result.current_production_classifier_eligible, count >= 3)
                self.assertEqual(result.training_eligible, count >= 1)

    def test_train_only_does_not_treat_optional_evaluation_as_training(self) -> None:
        root = self.training_dataset(self.base / "train_only", ["bearing"], count=2)
        self.image(root / "bearing" / "test" / "scratch" / "defect.png", (255, 0, 0))
        result = validate_dataset(root, profile="train_only_anomaly")
        self.assertTrue(result.valid)
        self.assertEqual(result.category_counts["bearing"]["train_good"], 2)
        self.assertEqual(result.category_counts["bearing"]["test_defect"], 1)
        self.assertFalse(result.evaluation_eligible)

    def test_malformed_optional_evaluation_does_not_block_training_profile(self) -> None:
        root = self.training_dataset(self.base / "optional_bad", ["bearing"], count=2)
        (root / "bearing" / "test").write_text("not a folder", encoding="utf-8")
        result = validate_dataset(root, profile="train_only_anomaly")
        self.assertTrue(result.valid)
        self.assertTrue(result.training_eligible)
        self.assertFalse(result.evaluation_eligible)
        self.assertIn("OPTIONAL_EVALUATION_STRUCTURE_INVALID", {issue.code for issue in result.warnings})

    def test_single_normal_sample_is_valid_but_not_training_eligible(self) -> None:
        root = self.training_dataset(self.base / "one_sample", ["widget"], count=1)
        result = validate_dataset(root, profile="train_only_anomaly")
        self.assertTrue(result.valid)
        self.assertTrue(result.normal_training_eligible)
        self.assertFalse(result.training_eligible)
        self.assertIn("INSUFFICIENT_NORMAL_SAMPLES", {issue.code for issue in result.warnings})

    def test_labeled_evaluation_pairs_exact_mask_names(self) -> None:
        root = self.training_dataset(self.base / "labeled", ["widget"], count=2)
        self.image(root / "widget" / "test" / "good" / "ok.png", (1, 2, 3))
        self.image(root / "widget" / "test" / "scratch" / "bad.png", (200, 2, 3))
        self.image(root / "widget" / "test" / "crack" / "worse.png", (200, 3, 3))
        self.image(root / "widget" / "ground_truth" / "scratch" / "bad_mask.png", 255, "L")
        self.image(root / "widget" / "ground_truth" / "crack" / "worse_mask.png", 255, "L")
        result = validate_dataset(root, profile="labeled_evaluation", validation_level="full")
        self.assertTrue(result.valid, [issue.to_dict() for issue in result.errors])
        self.assertTrue(result.evaluation_eligible)
        self.assertEqual(result.category_counts["widget"]["associated_masks"], 2)
        self.assertEqual(result.spec.categories[0].defect_subtypes, ("crack", "scratch"))

    def test_relocation_does_not_change_content_fingerprint(self) -> None:
        first = self.training_dataset(self.base / "one" / "renamed", ["gear"], 2)
        second = self.training_dataset(self.base / "two" / "renamed", ["gear"], 2)
        a = validate_dataset(first, profile="train_only_anomaly")
        b = validate_dataset(second, profile="train_only_anomaly")
        self.assertEqual(a.content_fingerprint, b.content_fingerprint)

    def test_invalid_root_and_empty_root_report_stable_codes(self) -> None:
        missing = validate_dataset(self.base / "missing", profile="train_only_anomaly")
        self.assertIn("DATASET_ROOT_NOT_FOUND", {issue.code for issue in missing.errors})
        empty_root = self.base / "empty"
        empty_root.mkdir()
        empty = validate_dataset(empty_root, profile="train_only_anomaly")
        self.assertIn("NO_VALID_CATEGORIES", {issue.code for issue in empty.errors})

    def test_missing_train_good_and_empty_training_inventory_fail(self) -> None:
        root = self.base / "bad"
        (root / "thing" / "train" / "other").mkdir(parents=True)
        result = validate_dataset(root, profile="train_only_anomaly")
        codes = {issue.code for issue in result.errors}
        self.assertIn("MISSING_TRAIN_GOOD", codes)
        self.assertIn("EMPTY_TRAIN_GOOD", codes)

    def test_corrupt_image_fails_full_validation(self) -> None:
        root = self.base / "corrupt"
        path = root / "thing" / "train" / "good" / "broken.png"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"not a png")
        result = validate_dataset(root, profile="train_only_anomaly", validation_level="full")
        self.assertIn("CORRUPT_IMAGE", {issue.code for issue in result.errors})

    def test_full_validation_accepts_real_single_frame_jpeg_files(self) -> None:
        root = self.base / "jpeg_full_validation"
        leaf = root / "widget" / "train" / "good"
        leaf.mkdir(parents=True)
        for index, color in enumerate(((20, 30, 40), (80, 90, 100))):
            Image.new("RGB", (17, 13), color).save(leaf / f"normal_{index}.jpg", format="JPEG")
        result = validate_dataset(root, profile="train_only_anomaly", validation_level="full")
        self.assertTrue(result.valid, [issue.to_dict() for issue in result.errors])
        self.assertTrue(result.training_eligible)
        self.assertEqual(result.category_counts["widget"]["train_good"], 2)

    def test_full_validation_still_rejects_multiframe_tiff(self) -> None:
        root = self.base / "multiframe_tiff"
        leaf = root / "widget" / "train" / "good"
        leaf.mkdir(parents=True)
        Image.new("RGB", (8, 6), (1, 2, 3)).save(
            leaf / "normal.tiff", save_all=True,
            append_images=[Image.new("RGB", (8, 6), (4, 5, 6))],
        )
        result = validate_dataset(root, profile="train_only_anomaly", validation_level="full")
        self.assertIn("CORRUPT_IMAGE", {issue.code for issue in result.errors})

    def test_unsupported_image_extension_is_rejected(self) -> None:
        root = self.base / "unsupported"
        leaf = root / "thing" / "train" / "good"
        leaf.mkdir(parents=True)
        (leaf / "sample.gif").write_bytes(b"GIF89a")
        result = validate_dataset(root, profile="train_only_anomaly")
        self.assertIn("UNSUPPORTED_IMAGE_FORMAT", {issue.code for issue in result.errors})

    def test_invalid_mask_name_and_nonbinary_mask_are_rejected(self) -> None:
        root = self.training_dataset(self.base / "invalid_mask", ["thing"], 2)
        self.image(root / "thing" / "test" / "good" / "normal.png", (1, 2, 3))
        self.image(root / "thing" / "test" / "scratch" / "bad.png", (200, 3, 4))
        self.image(root / "thing" / "ground_truth" / "scratch" / "bad.png", 127, "L")
        result = validate_dataset(root, profile="labeled_evaluation", validation_level="full")
        codes = {issue.code for issue in result.errors}
        self.assertIn("INVALID_MASK_NAME", codes)
        self.assertIn("MISSING_DEFECT_MASK", codes)

    def test_same_label_duplicate_warns_and_conflicting_label_duplicate_fails(self) -> None:
        same = self.training_dataset(self.base / "same_duplicate", ["thing"], 1)
        (same / "thing" / "train" / "good" / "copy.png").write_bytes((same / "thing" / "train" / "good" / "000.png").read_bytes())
        same_result = validate_dataset(same, profile="train_only_anomaly")
        self.assertIn("DUPLICATE_IMAGE_CONTENT_SAME_LABEL_SAME_SPLIT", {issue.code for issue in same_result.warnings})

        conflict = self.training_dataset(self.base / "conflicting_duplicate", ["alpha", "beta"], 1)
        beta = conflict / "beta" / "train" / "good" / "000.png"
        beta.write_bytes((conflict / "alpha" / "train" / "good" / "000.png").read_bytes())
        conflict_result = validate_dataset(conflict, profile="train_only_anomaly")
        self.assertIn("CONFLICTING_CATEGORY_OR_LABEL_DUPLICATE", {issue.code for issue in conflict_result.errors})

    def test_labeled_profile_requires_tests_and_masks(self) -> None:
        root = self.training_dataset(self.base / "incomplete", ["thing"], 2)
        (root / "thing" / "test").mkdir()
        (root / "thing" / "ground_truth").mkdir()
        result = validate_dataset(root, profile="labeled_evaluation")
        codes = {issue.code for issue in result.errors}
        self.assertIn("EMPTY_TEST_INVENTORY", codes)
        self.assertFalse(result.evaluation_eligible)

    def test_missing_and_orphan_masks_are_reported(self) -> None:
        root = self.training_dataset(self.base / "mask_errors", ["thing"], 2)
        self.image(root / "thing" / "test" / "good" / "normal.png", (1, 2, 3))
        self.image(root / "thing" / "test" / "scratch" / "bad.png", (200, 3, 4))
        self.image(root / "thing" / "ground_truth" / "scratch" / "orphan_mask.png", 255, "L")
        result = validate_dataset(root, profile="labeled_evaluation")
        codes = {issue.code for issue in result.errors}
        self.assertIn("MISSING_DEFECT_MASK", codes)
        self.assertIn("ORPHAN_MASK", codes)

    def test_full_validation_rejects_mask_geometry_mismatch(self) -> None:
        root = self.training_dataset(self.base / "geometry", ["thing"], 2)
        self.image(root / "thing" / "test" / "good" / "normal.png", (1, 2, 3))
        self.image(root / "thing" / "test" / "scratch" / "bad.png", (200, 3, 4))
        self.image(root / "thing" / "ground_truth" / "scratch" / "bad_mask.png", 255, "L")
        Image.new("L", (7, 6), 255).save(root / "thing" / "ground_truth" / "scratch" / "bad_mask.png")
        result = validate_dataset(root, profile="labeled_evaluation", validation_level="full")
        self.assertIn("MASK_IMAGE_GEOMETRY_MISMATCH", {issue.code for issue in result.errors})

    def test_category_mapping_rejects_duplicates_boolean_and_gaps(self) -> None:
        self.assertEqual(mapping_from_category_inventory(["z", "a"]), {"a": 0, "z": 1})
        for mapping in ({"a": 0, "b": 0}, {"a": 0, "b": 2}, {"a": True}, {"CON": 0}):
            with self.subTest(mapping=mapping), self.assertRaises(ValueError):
                validate_category_mapping(mapping)
        with self.assertRaises(ValueError):
            mapping_from_category_inventory(["a", "a"])

    def test_unsafe_category_and_casefold_collision_fail(self) -> None:
        unsafe = self.base / "unsafe"
        self.training_dataset(unsafe, ["safe"], 2)
        (unsafe / "CON").mkdir()
        bad = validate_dataset(unsafe, profile="train_only_anomaly")
        self.assertIn("UNSAFE_CATEGORY_NAME", {issue.code for issue in bad.errors})

        collision = self.base / "collision"
        self.training_dataset(collision, ["part"], 2)
        self.assertEqual(_component_collision_key("part"), _component_collision_key("PART"))
        try:
            (collision / "PART").mkdir()
        except FileExistsError:
            self.skipTest("Host filesystem prevents creating case-colliding directory names; key collision was verified.")
        collided = validate_dataset(collision, profile="train_only_anomaly")
        self.assertIn("PATH_NAME_COLLISION", {issue.code for issue in collided.errors})

    def test_cross_split_exact_duplicate_is_rejected(self) -> None:
        root = self.training_dataset(self.base / "duplicate", ["thing"], 2)
        source = root / "thing" / "train" / "good" / "000.png"
        target = root / "thing" / "test" / "good" / "copy.png"
        target.parent.mkdir(parents=True)
        target.write_bytes(source.read_bytes())
        result = validate_dataset(root, profile="train_only_anomaly")
        self.assertIn("CROSS_SPLIT_DUPLICATE", {issue.code for issue in result.errors})

    def test_explicit_root_and_ambiguous_container_resolution(self) -> None:
        one = self.training_dataset(self.base / "one_root", ["thing"], 2)
        self.assertEqual(resolve_dataset_root(dataset_root=one), one.resolve())
        container = self.base / "container"
        self.training_dataset(container / "a", ["thing"], 2)
        self.training_dataset(container / "b", ["other"], 2)
        with self.assertRaisesRegex(ValueError, "Multiple dataset directories"):
            resolve_dataset_root(datasets_root=container)

    def test_root_metadata_is_reported_and_unrecognized_root_file_fails(self) -> None:
        root = self.training_dataset(self.base / "root_entries", ["thing"], 2)
        (root / "README.md").write_text("dataset notes", encoding="utf-8")
        accepted = validate_dataset(root, profile="train_only_anomaly")
        self.assertTrue(accepted.valid)
        self.assertIn("IGNORED_ROOT_FILE", {issue.code for issue in accepted.warnings})
        (root / "unclassified.csv").write_text("unexpected", encoding="utf-8")
        rejected = validate_dataset(root, profile="train_only_anomaly")
        self.assertIn("UNEXPECTED_ROOT_FILE", {issue.code for issue in rejected.errors})

    def test_symlink_dataset_entry_rejected_when_host_allows_creation(self) -> None:
        root = self.training_dataset(self.base / "linked", ["thing"], 2)
        target = self.base / "outside"
        target.mkdir()
        try:
            (root / "thing" / "train" / "good" / "escape").symlink_to(target, target_is_directory=True)
        except (OSError, NotImplementedError) as error:
            self.skipTest(f"Host did not permit symlink fixture creation: {type(error).__name__}")
        result = validate_dataset(root, profile="train_only_anomaly")
        self.assertIn("PATH_LINK_NOT_ALLOWED", {issue.code for issue in result.errors})


if __name__ == "__main__":
    unittest.main()
