from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.compute_pooled_pixel_metrics import (
    exact_metrics,
    group_metrics,
    map_for,
    mask_for,
    ordered_keys,
    partitioned_metrics,
    metric_method,
    sha,
)


class TestPooledPixelMetrics(unittest.TestCase):
    def assert_sk_parity(self, scores, labels):
        scores = np.asarray(scores, dtype=np.float32)
        labels = np.asarray(labels, dtype=np.uint8)
        expected = {
            "micro_pixel_ap": float(average_precision_score(labels, scores)),
            "micro_pixel_auroc": float(roc_auc_score(labels, scores)),
        }
        for result in (
            exact_metrics(scores, labels),
            partitioned_metrics(scores, labels, prefix_bits=4, chunk_size=1),
            partitioned_metrics(scores, labels, prefix_bits=4, chunk_size=3),
            partitioned_metrics(scores, labels, prefix_bits=4, chunk_size=8),
        ):
            for key, value in expected.items():
                self.assertAlmostEqual(result[key], value, delta=1e-10)

    def test_unique_perfect_and_reversed_rankings(self):
        self.assert_sk_parity([0, 1, 2, 3], [0, 0, 1, 1])
        self.assert_sk_parity([3, 2, 1, 0], [0, 0, 0, 1])

    def test_repeated_ties_cross_chunks_and_radix_boundaries(self):
        scores = [0.0, 0.25, 0.5, 0.25, 0.5, 0.75, 0.25, 0.5, 0.75, 1.0, 0.25]
        labels = [0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0]
        self.assert_sk_parity(scores, labels)
        keys = ordered_keys(np.asarray(scores, dtype=np.float32))
        self.assertEqual(int(keys[1] >> np.uint32(28)), int(keys[3] >> np.uint32(28)))

    def test_signed_zero_and_negative_scores(self):
        self.assert_sk_parity([-2, -0.0, +0.0, 1, -1], [0, 1, 0, 1, 0])
        keys = ordered_keys(np.asarray([-0.0, +0.0], dtype=np.float32))
        self.assertEqual(int(keys[0]), int(keys[1]))

    def test_all_identical_score_ties(self):
        self.assert_sk_parity([1] * 11, [1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0])

    def test_imbalanced_and_production_sentinel_group(self):
        self.assert_sk_parity([-1, -1, -1, 0, 2], [1, 0, 0, 0, 1])

    def test_nonfinite_and_invalid_labels_rejected(self):
        with self.assertRaises(ValueError):
            exact_metrics(np.asarray([np.nan], dtype=np.float32), np.asarray([0]))
        with self.assertRaises(ValueError):
            exact_metrics(np.asarray([0], dtype=np.float32), np.asarray([2]))
        with self.assertRaises(ValueError):
            exact_metrics(np.asarray([[0]], dtype=np.float32), np.asarray([[0]]))

    def test_undefined_absent_binary_class_is_explicit(self):
        result = group_metrics(np.asarray([0], dtype=np.uint64), np.asarray([5], dtype=np.uint64))
        self.assertIsNone(result["micro_pixel_ap"])
        self.assertIsNone(result["micro_pixel_auroc"])
        self.assertEqual(result["undefined_reason"], "one binary class is absent")

    def test_uint64_counters_do_not_overflow_at_32_bit_boundary(self):
        large = 2**32 + 17
        result = group_metrics(np.asarray([large], dtype=np.uint64), np.asarray([large + 1], dtype=np.uint64))
        self.assertEqual(result["positive_pixels"], large)
        self.assertEqual(result["negative_pixels"], large + 1)
        self.assertAlmostEqual(result["micro_pixel_auroc"], 0.5)

    def test_wrong_saved_map_geometry_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "maps").mkdir()
            path = root / "maps" / "bad.npy"
            np.save(path, np.zeros((320, 320), dtype=np.float32), allow_pickle=False)
            import hashlib

            ref = {"path": "maps/bad.npy", "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            with self.assertRaisesRegex(ValueError, "256x256"):
                map_for(root, {"exact_map": ref}, "exact_map")

    def test_wrong_source_mask_geometry_is_rejected(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as td:
            mask_path = Path(td) / "mask.png"
            Image.fromarray(np.zeros((3, 3), dtype=np.uint8)).save(mask_path)
            row = {"_mask_path": str(mask_path), "is_defect": True, "relative_path": "fake", "image_geometry": [4, 3]}
            with self.assertRaisesRegex(ValueError, "mask/source geometry"):
                mask_for(row)

    def test_incompatible_checkpoint_is_rejected_before_input_access(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            method_dir = root / "exact_knn"
            method_dir.mkdir()
            (method_dir / "state.json").write_text('{"identity":{"old":true},"status":"counted"}')
            with self.assertRaisesRegex(ValueError, "incompatible metric checkpoint"):
                metric_method(Path(td) / "missing_inputs", [], "exact_knn", root, 1024, {"new": True}, True)

    def test_checkpoint_intermediate_hash_is_verified(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            method_dir = root / "exact_knn"
            method_dir.mkdir()
            data = method_dir / "partitioned.bin"
            data.write_bytes(b"corrupt")
            result = method_dir / "result.json"
            result.write_text("{}")
            import json

            state = {"identity": {"same": True}, "status": "complete", "result_sha256": sha(result), "partition_file_bytes": 100, "partition_file_sha256": "0" * 64}
            (method_dir / "state.json").write_text(json.dumps(state))
            with self.assertRaisesRegex(ValueError, "intermediate/result hash"):
                metric_method(Path(td) / "missing_inputs", [], "exact_knn", root, 1024, {"same": True}, True)


if __name__ == "__main__":
    unittest.main()
