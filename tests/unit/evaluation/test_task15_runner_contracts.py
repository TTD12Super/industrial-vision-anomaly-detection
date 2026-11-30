import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.evaluate_inspectra_exact_first import (
    defect_metrics,
    identity_rows,
    local_metrics,
    save_json,
    save_map,
)


class TestTask15RunnerContracts(unittest.TestCase):
    def test_rejected_defect_is_unresolved_and_not_dropped(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = [
                {"relative_path": "bottle/test/good/0.png", "category": "bottle", "is_defect": False, "routing_outcome": "accepted", "decision": "GOOD", "status": "completed", "exact_score": .2},
                {"relative_path": "bottle/test/crack/1.png", "category": "bottle", "is_defect": True, "routing_outcome": "rejected", "decision": None, "status": "completed", "exact_score": None},
            ]
            result = defect_metrics(rows, ["bottle"], root)
            self.assertEqual(result["accepted_denominator"], 1)
            self.assertEqual(result["tn"], 1)
            self.assertEqual(result["unknown_or_error_defect"], 1)
            self.assertEqual(result["end_to_end_missed_defects"], 1)

    def test_missing_production_map_is_covered_as_absent_and_all_negative(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            good_path = root / "good.png"
            defect_path = root / "defect.png"
            mask_path = root / "mask.png"
            Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(good_path)
            Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(defect_path)
            Image.fromarray(np.full((4, 4), 255, dtype=np.uint8)).save(mask_path)
            rows = [
                {"category": "bottle", "is_defect": False, "_image_path": str(good_path), "_mask_path": None, "exact_map": None, "standalone_map": None, "production_map": None, "localization_eligible": False},
                {"category": "bottle", "is_defect": True, "_image_path": str(defect_path), "_mask_path": str(mask_path), "exact_map": None, "standalone_map": None, "production_map": None, "localization_eligible": False},
            ]
            result = local_metrics(rows, ["bottle"], root, {m: {"bottle": .5} for m in ("exact_knn", "standalone_patchcore", "production_exact_first")})
            production = result["production_exact_first"]
            self.assertEqual(production["map_coverage_count"], 0)
            self.assertEqual(production["thresholded_full_inventory"]["fp"], 0)
            self.assertEqual(production["thresholded_full_inventory"]["fn"], 320 * 320)
            self.assertEqual(production["continuous_no_map_metric_sentinel"], -1.0)

    def test_separate_pixel_thresholds_and_macro_category_aggregation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = root / "sample.png"
            mask = root / "mask.png"
            Image.fromarray(np.zeros((2, 2, 3), dtype=np.uint8)).save(image)
            Image.fromarray(np.array([[0, 255], [0, 255]], dtype=np.uint8)).save(mask)
            rows = []
            for i, cat in enumerate(("a", "b")):
                exact = save_map(root, "exact", i, np.array([[0, 1], [0, 1]], dtype=np.float32))
                patch = save_map(root, "patch", i, np.array([[.4, .6], [.4, .6]], dtype=np.float32))
                rows.append({"category": cat, "is_defect": True, "_image_path": str(image), "_mask_path": str(mask), "exact_map": exact, "standalone_map": patch, "production_map": patch, "localization_eligible": True})
            thresholds = {"exact_knn": {"a": .5, "b": .5}, "standalone_patchcore": {"a": .7, "b": .7}, "production_exact_first": {"a": .7, "b": .7}}
            result = local_metrics(rows, ["a", "b"], root, thresholds)
            self.assertEqual(result["exact_knn"]["thresholded_full_inventory"]["tp"], 2 * 320 * 160)
            self.assertEqual(result["standalone_patchcore"]["thresholded_full_inventory"]["tp"], 0)
            per_category = result["standalone_patchcore"]["per_category"]
            self.assertAlmostEqual(result["standalone_patchcore"]["full_inventory_macro_pixel_ap"], np.mean([x["pixel_ap_full_inventory"] for x in per_category]))
            self.assertIsNone(result["standalone_patchcore"]["micro_pixel_ap"])

    def test_resume_identity_rejects_changed_configuration(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            save_json(root / "run_identity.json", {"artifact": "a", "source": "b"})
            self.assertEqual(identity_rows(root, {"artifact": "a", "source": "b"}), [])
            with self.assertRaises(ValueError):
                identity_rows(root, {"artifact": "changed", "source": "b"})


if __name__ == "__main__":
    unittest.main()
