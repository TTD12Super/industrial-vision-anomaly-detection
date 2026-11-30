"""Pure metric helpers for the Task 1.5 frozen-artifact evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image
from sklearn.metrics import confusion_matrix, matthews_corrcoef


UNKNOWN = "UNKNOWN"


def confusion_with_unknown(
    truth: list[str], prediction: list[str | None], categories: list[str]
) -> np.ndarray:
    """Rows are truth and columns are prediction, with UNKNOWN last."""
    labels = [*categories, UNKNOWN]
    normalized = [value if value in categories else UNKNOWN for value in prediction]
    return confusion_matrix(truth, normalized, labels=labels)


def binary_counts(truth: np.ndarray, prediction: np.ndarray) -> dict[str, int]:
    truth = np.asarray(truth, dtype=bool).reshape(-1)
    prediction = np.asarray(prediction, dtype=bool).reshape(-1)
    if truth.shape != prediction.shape:
        raise ValueError("truth and prediction must have the same number of records")
    return {
        "tn": int(np.count_nonzero(~truth & ~prediction)),
        "fp": int(np.count_nonzero(~truth & prediction)),
        "fn": int(np.count_nonzero(truth & ~prediction)),
        "tp": int(np.count_nonzero(truth & prediction)),
    }


def binary_summary(counts: dict[str, int]) -> dict[str, Any]:
    tn, fp, fn, tp = (int(counts[key]) for key in ("tn", "fp", "fn", "tp"))
    div = lambda numerator, denominator: numerator / denominator if denominator else None
    sensitivity = div(tp, tp + fn)
    specificity = div(tn, tn + fp)
    precision = div(tp, tp + fp)
    recall = sensitivity
    f1 = div(2 * tp, 2 * tp + fp + fn)
    return {
        **counts,
        "accuracy": div(tp + tn, tp + tn + fp + fn),
        "balanced_accuracy": (
            (sensitivity + specificity) / 2
            if sensitivity is not None and specificity is not None
            else None
        ),
        "precision": precision,
        "recall": recall,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1": f1,
        "false_positive_rate": div(fp, fp + tn),
        "false_negative_rate": div(fn, fn + tp),
        "mcc": float(matthews_corrcoef([0] * (tn + fp) + [1] * (fn + tp), [0] * tn + [1] * fp + [0] * fn + [1] * tp)) if (tn + fp + fn + tp) else None,
        "support": tn + fp + fn + tp,
    }


def resize_mask(mask: np.ndarray, size: tuple[int, int] = (320, 320)) -> np.ndarray:
    """Resize a categorical mask with nearest-neighbor, preserving its labels."""
    array = np.asarray(mask)
    if array.ndim != 2 or array.size == 0:
        raise ValueError("mask must be a non-empty two-dimensional array")
    if not set(np.unique(array).tolist()).issubset({0, 1, 255}):
        raise ValueError("mask contains labels other than background/defect")
    image = Image.fromarray(np.where(array > 0, 255, 0).astype(np.uint8), mode="L")
    resized = image.resize((size[1], size[0]), Image.Resampling.NEAREST)
    return np.asarray(resized, dtype=np.uint8) > 0


def resize_score_map(score_map: np.ndarray, size: tuple[int, int] = (320, 320)) -> np.ndarray:
    """Resize a continuous score map bilinearly for common-geometry metrics."""
    array = np.asarray(score_map)
    if array.ndim != 2 or array.size == 0 or not np.isfinite(array).all():
        raise ValueError("score map must be finite, non-empty, and two-dimensional")
    image = Image.fromarray(array.astype(np.float32), mode="F")
    resized = image.resize((size[1], size[0]), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32)


def expected_calibration_error(
    confidence: np.ndarray, correct: np.ndarray, bins: int = 15
) -> float | None:
    confidence = np.asarray(confidence, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    if confidence.shape != correct.shape or confidence.size == 0 or bins < 1:
        return None
    if not np.isfinite(confidence).all() or np.any((confidence < 0) | (confidence > 1)):
        raise ValueError("confidence must be finite and in [0, 1]")
    indices = np.minimum((confidence * bins).astype(int), bins - 1)
    ece = 0.0
    for index in range(bins):
        selected = indices == index
        if np.any(selected):
            ece += selected.mean() * abs(float(confidence[selected].mean()) - float(correct[selected].mean()))
    return float(ece)
