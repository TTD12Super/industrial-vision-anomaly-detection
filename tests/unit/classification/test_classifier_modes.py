from __future__ import annotations

import copy
import math
import unittest
import tempfile
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
import torch

from mvtec_system.classification.classifier import (
    fit_linear_classifier,
    predict_linear_classifier,
    save_linear_classifier,
    LinearClassifierConfig,
)
from mvtec_system.classification.router import route_selected_category_inspection, routing_decision


class ClassifierModeTests(unittest.TestCase):
    def test_binary_matches_sklearn_probability_order_and_serialized_tensors(self) -> None:
        x = torch.tensor([[-2., 0.], [-1., 1.], [1., -1.], [2., 0.], [0., 2.], [0., -2.]])
        y = torch.tensor([0, 0, 1, 1, 1, 0], dtype=torch.int64)
        mapping = {"gear": 0, "widget": 1}
        clf = fit_linear_classifier({"embeddings": x, "labels": y}, mapping)
        logits, probabilities = predict_linear_classifier(clf, x)
        repeat_logits, repeat_probabilities = predict_linear_classifier(clf, x)
        reference = LogisticRegression(max_iter=2000, random_state=42, solver="lbfgs").fit(x.numpy(), y.numpy())
        native_expected = reference.predict_proba(x.numpy())
        reference64 = copy.deepcopy(reference)
        reference64.coef_ = np.asarray(reference.coef_, dtype=np.float64).copy()
        reference64.intercept_ = np.asarray(reference.intercept_, dtype=np.float64).copy()
        x64 = x.numpy().astype(np.float64)
        expected64 = reference64.predict_proba(x64)
        self.assertEqual(expected64.dtype, np.float64)
        self.assertEqual(clf["classifier_mode"], "binary_logistic_regression")
        self.assertEqual(clf["representation_version"], 2)
        self.assertEqual(clf["weights"].shape, (1, 2))
        self.assertEqual(clf["classes"].tolist(), reference.classes_.tolist())
        self.assertEqual(reference64.classes_.tolist(), reference.classes_.tolist())
        np.testing.assert_array_equal(clf["weights"].numpy(), reference64.coef_)
        np.testing.assert_array_equal(clf["bias"].numpy(), reference64.intercept_)
        np.testing.assert_array_equal(native_expected.argmax(1), expected64.argmax(1))
        np.testing.assert_allclose(probabilities.numpy(), expected64, rtol=1e-12, atol=1e-12)
        margins = np.abs(expected64[:, 1] - expected64[:, 0])
        for row, margin in enumerate(margins):
            if margin > 2e-12:
                np.testing.assert_array_equal(
                    np.argsort(probabilities[row].numpy()), np.argsort(expected64[row])
                )

        # For this finite fixture, bound sklearn's float32 two-term dot plus
        # intercept by gamma_(2d+1), then use sigmoid's derivative <= 1/4.
        # The 5u allowance covers the pinned float32 expit/complement rounding
        # observed on the locked Linux runtime; this is fixture-specific, not
        # a universal SciPy accuracy guarantee.
        if native_expected.dtype == np.float32:
            unit_roundoff = np.finfo(np.float32).eps / 2
            operation_count = 2 * x.shape[1] + 1
            gamma = operation_count * unit_roundoff / (1 - operation_count * unit_roundoff)
            scale = (
                np.abs(x64) @ np.abs(reference.coef_[0].astype(np.float64))
                + abs(float(reference.intercept_[0]))
            )
            compatibility_bound = 5 * unit_roundoff + 0.25 * gamma * scale
            native_delta = np.abs(expected64 - native_expected.astype(np.float64))
            self.assertTrue(
                np.all(native_delta < compatibility_bound[:, None]),
                f"float32 sklearn discrepancy exceeded fixture envelope: {native_delta.max()}",
            )
        else:
            self.assertEqual(native_expected.dtype, np.float64)

        with localcontext() as context:
            context.prec = 80
            coefficient = [Decimal.from_float(float(value)) for value in clf["weights"][0]]
            intercept = Decimal.from_float(float(clf["bias"][0]))
            decimal_reference = []
            for row in x.numpy():
                z = sum(
                    (Decimal.from_float(float(value)) * weight
                     for value, weight in zip(row, coefficient)), Decimal(0)
                ) + intercept
                positive = Decimal(1) / (Decimal(1) + (-z).exp())
                decimal_reference.append([float(Decimal(1) - positive), float(positive)])
        np.testing.assert_allclose(
            probabilities.numpy(), np.asarray(decimal_reference), rtol=1e-12, atol=1e-12
        )
        torch.testing.assert_close(repeat_logits, logits, rtol=0, atol=0)
        torch.testing.assert_close(repeat_probabilities, probabilities, rtol=0, atol=0)
        near_model = {
            **clf,
            "weights": torch.tensor([[1e-14, 0.0]], dtype=torch.float64),
            "bias": torch.zeros(1, dtype=torch.float64),
        }
        near_x = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
        _, near_probabilities = predict_linear_classifier(near_model, near_x)
        near_margin = abs(float(near_probabilities[0, 1] - near_probabilities[0, 0]))
        self.assertLessEqual(near_margin, 2e-12)
        self.assertGreater(float(near_probabilities[0, 1]), float(near_probabilities[0, 0]))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(torch.allclose(probabilities.sum(1), torch.ones(len(x), dtype=torch.float64)))
        row_logits, row_probabilities = predict_linear_classifier(clf, x[:1])
        torch.testing.assert_close(row_logits[0], logits[0])
        torch.testing.assert_close(row_probabilities[0], probabilities[0])
        with tempfile.TemporaryDirectory() as directory:
            save_linear_classifier(directory, clf, mapping, LinearClassifierConfig(), {"artifact_version": "v1"})
            loaded = torch.load(Path(directory) / "classifier.pt", map_location="cpu", weights_only=True)
            loaded_logits, loaded_probabilities = predict_linear_classifier(loaded, x)
        torch.testing.assert_close(loaded_logits, logits, rtol=0, atol=0)
        torch.testing.assert_close(loaded_probabilities, probabilities, rtol=0, atol=0)

    def test_actual_router_confidence_gate_nextafter_boundary(self) -> None:
        calibration = {"nearest_global_distance_threshold": 1.0}
        cases = (
            (math.nextafter(0.50, 0.0), "unknown_product_category", True),
            (0.50, "known_product_category", False),
            (math.nextafter(0.50, 1.0), "known_product_category", False),
        )
        for confidence, expected_status, rejected in cases:
            with self.subTest(confidence=confidence):
                decision = routing_decision("widget", confidence, 0.0, calibration)
                self.assertEqual(decision["status"], expected_status)
                self.assertEqual(decision["rejected"], rejected)

    def test_binary_stable_for_large_logits_and_rejects_ambiguous_legacy(self) -> None:
        model = {
            "classifier_mode": "binary_logistic_regression", "representation_version": 2,
            "weights": torch.tensor([[1.]], dtype=torch.float64), "bias": torch.zeros(1, dtype=torch.float64),
            "classes": torch.tensor([0, 1]), "class_count": 2, "coefficient_rows": 1,
        }
        _, probs = predict_linear_classifier(model, torch.tensor([[-1e4], [1e4]]))
        self.assertTrue(torch.isfinite(probs).all())
        self.assertEqual(probs.argmax(1).tolist(), [0, 1])
        with self.assertRaisesRegex(ValueError, "Ambiguous legacy"):
            predict_linear_classifier({"weights": torch.ones(1, 2), "bias": torch.zeros(1)}, torch.ones(1, 2))

    def test_binary_rejects_missing_class_bad_shapes_and_nonfinite_inputs(self) -> None:
        with self.assertRaisesRegex(ValueError, "Training labels"):
            fit_linear_classifier({"embeddings": torch.ones(3, 2), "labels": torch.zeros(3, dtype=torch.int64)}, {"gear": 0, "widget": 1})
        base = {
            "classifier_mode": "binary_logistic_regression", "representation_version": 2,
            "weights": torch.ones((1, 2), dtype=torch.float64), "bias": torch.zeros(1, dtype=torch.float64),
            "classes": torch.tensor([0, 1]), "class_count": 2, "coefficient_rows": 1,
        }
        with self.assertRaisesRegex(ValueError, "dimension"):
            predict_linear_classifier(base, torch.ones(2, 3))
        malformed = {**base, "bias": torch.zeros(2, dtype=torch.float64)}
        with self.assertRaisesRegex(ValueError, "shapes"):
            predict_linear_classifier(malformed, torch.ones(1, 2))
        with self.assertRaisesRegex(ValueError, "finite"):
            predict_linear_classifier(base, torch.tensor([[float("nan"), 0.0]]))

    def test_single_category_requires_explicit_matching_context_without_confidence(self) -> None:
        mapping = {"gear": 0}
        missing = route_selected_category_inspection(mapping)
        accepted = route_selected_category_inspection(mapping, "gear")
        mismatch = route_selected_category_inspection(mapping, "widget")
        self.assertEqual(missing.status, "trusted_context_required")
        self.assertEqual(accepted.status, "selected_category_assigned")
        self.assertIsNone(accepted.confidence)
        self.assertFalse(accepted.probability_available)
        self.assertEqual(mismatch.status, "trusted_context_mismatch")

    def test_single_category_is_not_fitted_and_labels_are_not_coerced(self) -> None:
        with self.assertRaisesRegex(ValueError, "Single-category"):
            fit_linear_classifier({"embeddings": torch.ones(2, 2), "labels": torch.zeros(2, dtype=torch.int64)}, {"gear": 0})
        with self.assertRaisesRegex(ValueError, "int64"):
            fit_linear_classifier({"embeddings": torch.ones(2, 2), "labels": torch.tensor([0., 1.])}, {"gear": 0, "widget": 1})

    def test_frozen_multiclass_reader_keeps_legacy_softmax_math(self) -> None:
        embeddings = torch.tensor([[1.0, 2.0], [-1.0, 0.5]])
        weights = torch.tensor([[0.5, 0.0], [0.0, 1.0], [-0.5, -1.0]])
        bias = torch.tensor([0.1, -0.2, 0.3])
        legacy = {"weights": weights, "bias": bias}
        logits, probabilities = predict_linear_classifier(legacy, embeddings)
        expected_logits = embeddings @ weights.T + bias
        torch.testing.assert_close(logits, expected_logits, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(probabilities, torch.softmax(expected_logits, dim=1), rtol=1e-6, atol=1e-7)
        self.assertEqual(probabilities.shape[1], 3)


if __name__ == "__main__":
    unittest.main()
