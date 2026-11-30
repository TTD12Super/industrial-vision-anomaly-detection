import unittest

import numpy as np

from mvtec_system.evaluation.inspectra_task15 import (
    binary_counts,
    binary_summary,
    confusion_with_unknown,
    expected_calibration_error,
    resize_mask,
    resize_score_map,
)


class TestTask15MetricHelpers(unittest.TestCase):
    def test_confusion_rows_are_truth_and_unknown_is_last(self):
        result = confusion_with_unknown(["a", "b", "a"], ["b", None, "a"], ["a", "b"])
        np.testing.assert_array_equal(result, [[1, 1, 0], [0, 0, 1], [0, 0, 0]])

    def test_binary_counts_and_rates(self):
        result = binary_counts(np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]))
        self.assertEqual(result, {"tn": 1, "fp": 1, "fn": 1, "tp": 1})
        summary = binary_summary(result)
        self.assertEqual(summary["accuracy"], 0.5)
        self.assertEqual(summary["sensitivity"], 0.5)
        self.assertEqual(summary["specificity"], 0.5)

    def test_mask_uses_nearest_and_score_map_is_continuous(self):
        mask = resize_mask(np.array([[0, 1], [1, 0]], dtype=np.uint8), (4, 4))
        self.assertEqual(int(mask.sum()), 8)
        score = resize_score_map(np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32), (4, 4))
        self.assertEqual(score.shape, (4, 4))
        self.assertTrue(np.isfinite(score).all())
        self.assertGreater(float(score[1, 1]), float(score[0, 0]))

    def test_empty_or_constant_truth_auc_is_left_to_callsite(self):
        self.assertIsNone(expected_calibration_error(np.array([]), np.array([])))
        self.assertAlmostEqual(expected_calibration_error(np.array([0.5, 1.0]), np.array([0, 1]), bins=2), 0.25)


if __name__ == "__main__":
    unittest.main()
