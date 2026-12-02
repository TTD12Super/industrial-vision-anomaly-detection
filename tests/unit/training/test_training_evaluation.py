import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from mvtec_system.training_evaluation import (
    CandidateEvaluationError,
    EvaluationLimits,
    _metric_or_unavailable,
)


def test_metric_contract_matches_sklearn_for_ties_and_reports_threshold_counts():
    labels = np.asarray([0, 1, 0, 1, 1, 0], dtype=np.uint8)
    scores = np.asarray([0.0, 0.5, 0.5, 0.5, 1.0, -1.0], dtype=np.float32)
    predictions = np.asarray([0, 1, 1, 0, 1, 0], dtype=np.uint8)
    result = _metric_or_unavailable(labels, scores, predictions)
    assert result["sample_count"] == len(labels)
    assert result["ranking"]["auroc"] == pytest.approx(roc_auc_score(labels, scores), abs=1e-12)
    assert result["ranking"]["average_precision"] == pytest.approx(average_precision_score(labels, scores), abs=1e-12)
    assert result["thresholded"]["confusion_matrix"] == [[2, 1], [1, 2]]
    assert result["thresholded"]["dice"] == pytest.approx(2 / 3)
    assert result["thresholded"]["iou"] == pytest.approx(1 / 2)


def test_metric_contract_marks_single_class_undefined_and_empty_inputs_unavailable():
    result = _metric_or_unavailable([0, 0], [0.1, 0.2], [0, 0])
    assert result["ranking"]["status"] == "unavailable"
    assert result["thresholded"]["specificity"] == 1.0
    assert _metric_or_unavailable([], [], None)["status"] == "unavailable"


def test_metric_contract_rejects_nonfinite_and_bad_labels():
    with pytest.raises(CandidateEvaluationError):
        _metric_or_unavailable([0, 1], [0.2, np.nan])
    with pytest.raises(CandidateEvaluationError):
        _metric_or_unavailable([0, 2], [0.1, 0.9])


def test_evaluation_limits_are_explicit_and_bounded():
    assert EvaluationLimits().maximum_pixel_values == 3_000_000
    with pytest.raises(ValueError):
        EvaluationLimits(maximum_pixel_values=0)
