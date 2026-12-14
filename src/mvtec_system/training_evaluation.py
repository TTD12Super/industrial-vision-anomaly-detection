"""Integrity-gated evaluation for controlled, managed labeled datasets.

This evaluator is deliberately isolated from the regular application runtime.
It never authorizes or activates a candidate.
"""

from __future__ import annotations

from dataclasses import dataclass
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
import threading
import uuid
from typing import Any, Callable

import numpy as np
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .artifact_bundles import _sha256, verify_bundle_pair, verify_generic_bundle
from .data.dataset_spec import DatasetSpec, validate_dataset
from .evaluation.inspectra_task15 import resize_mask
from .runtime_artifacts import ManifestDrivenAIRuntime


class CandidateEvaluationError(ValueError):
    """Candidate or evaluation input cannot be safely evaluated."""


@dataclass(frozen=True)
class EvaluationLimits:
    maximum_samples: int = 256
    maximum_pixel_values: int = 3_000_000

    def __post_init__(self) -> None:
        if type(self.maximum_samples) is not int or self.maximum_samples < 1:
            raise ValueError("maximum_samples must be positive")
        if type(self.maximum_pixel_values) is not int or self.maximum_pixel_values < 320 * 320:
            raise ValueError("maximum_pixel_values must allow at least one 320px image")


def _read_json(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise CandidateEvaluationError("required evaluation provenance file is missing or redirected")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CandidateEvaluationError("evaluation provenance is malformed") from exc
    if not isinstance(value, dict):
        raise CandidateEvaluationError("evaluation provenance must be a JSON object")
    return value


def _candidate_identity(candidate: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    receipt = _read_json(candidate / "candidate_receipt.json")
    if (receipt.get("schema_version") != "inspectra-training-candidate-v1"
            or receipt.get("status") != "complete" or receipt.get("deployment_authorized") is not False):
        raise CandidateEvaluationError("candidate receipt is incomplete or authorizes deployment")
    exact_root, patch_root = candidate / "exact_knn", candidate / "raw_patchcore"
    exact = verify_generic_bundle(exact_root, expected_type="exact_knn")
    patch = verify_generic_bundle(patch_root, expected_type="patchcore")
    pair = verify_bundle_pair(exact_root, patch_root)
    if pair.get("status") != "passed" or pair.get("deployment_authorized") is not False:
        raise CandidateEvaluationError("candidate bundle pair is incompatible")
    if (receipt.get("exact_knn", {}).get("manifest_sha256") != exact["manifest_sha256"]
            or receipt.get("raw_patchcore", {}).get("manifest_sha256") != patch["manifest_sha256"]):
        raise CandidateEvaluationError("candidate receipt manifest identities do not match the verified bundles")
    provenance = _read_json(candidate / "provenance" / "training_execution.json")
    if (provenance.get("execution_id") != receipt.get("execution_id")
            or provenance.get("dataset_spec_fingerprint") != receipt.get("dataset_spec_fingerprint")
            or provenance.get("deployment_authorized") is not False
            or provenance.get("heldout_test_images_or_masks_used_for_training_or_calibration") is not False):
        raise CandidateEvaluationError("candidate training provenance does not match the receipt")
    return receipt, exact, patch, provenance


def _eval_samples(spec: DatasetSpec) -> list[tuple[str, str, str | None]]:
    masks = {item.image_path: item.mask_path for category in spec.categories for item in category.mask_associations}
    rows: list[tuple[str, str, str | None]] = []
    for category in spec.categories:
        rows.extend((item.relative_path, category.name, None) for item in category.test_good)
        rows.extend((item.relative_path, category.name, masks.get(item.relative_path)) for item in category.test_defects)
    return sorted(rows)


def _metric_or_unavailable(labels, scores, predictions=None) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=np.uint8).reshape(-1)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if labels.size == 0 or labels.shape != scores.shape:
        return {"status": "unavailable", "reason": "empty or mismatched labels and scores"}
    if not np.isfinite(scores).all() or not np.isin(labels, (0, 1)).all():
        raise CandidateEvaluationError("metric inputs contain invalid labels or non-finite scores")
    if np.unique(labels).size != 2:
        ranking = {"status": "unavailable", "reason": "ranking metrics require both binary classes"}
    else:
        ranking = {
            "status": "available",
            "auroc": float(roc_auc_score(labels, scores)),
            "average_precision": float(average_precision_score(labels, scores)),
        }
    result: dict[str, Any] = {"sample_count": int(labels.size), "ranking": ranking}
    if predictions is not None:
        predicted = np.asarray(predictions, dtype=np.uint8).reshape(-1)
        if predicted.shape != labels.shape or not np.isin(predicted, (0, 1)).all():
            raise CandidateEvaluationError("threshold predictions are invalid")
        tn = int(np.count_nonzero((labels == 0) & (predicted == 0)))
        fp = int(np.count_nonzero((labels == 0) & (predicted == 1)))
        fn = int(np.count_nonzero((labels == 1) & (predicted == 0)))
        tp = int(np.count_nonzero((labels == 1) & (predicted == 1)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        specificity = tn / (tn + fp) if tn + fp else 0.0
        result["thresholded"] = {
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "precision": float(precision), "recall": float(recall),
            "f1": float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0,
            "specificity": float(specificity),
            "accuracy": float((tp + tn) / labels.size),
            "balanced_accuracy": float((recall + specificity) / 2) if np.unique(labels).size == 2 else None,
            "confusion_matrix": [[tn, fp], [fn, tp]],
            "dice": float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else None,
            "iou": float(tp / (tp + fp + fn)) if tp + fp + fn else None,
        }
    return result


class CandidateEvaluator:
    """Evaluate a verified candidate on a bounded labeled controlled dataset."""

    def __init__(self, encoder_factory: Callable[[dict[str, Any]], Any], *,
                 limits: EvaluationLimits | None = None,
                 protected_roots: tuple[str | Path, ...] = (),
                 evaluation_root: str | Path) -> None:
        self.encoder_factory = encoder_factory
        self.limits = limits or EvaluationLimits()
        self.protected_roots = tuple(Path(root).resolve(strict=False) for root in protected_roots)
        self.evaluation_root = Path(evaluation_root).resolve(strict=False)

    def evaluate(self, candidate_root: str | Path, dataset_root: str | Path, *,
                 evaluation_id: str, output_path: str | Path) -> dict[str, Any]:
        candidate = Path(candidate_root).resolve(strict=True)
        dataset = Path(dataset_root).resolve(strict=True)
        output_file = Path(output_path).expanduser().resolve(strict=False)
        if output_file == self.evaluation_root or not output_file.is_relative_to(self.evaluation_root):
            raise CandidateEvaluationError("evaluation output must remain under the configured evaluation root")
        if any(output_file == root or output_file.is_relative_to(root) or root.is_relative_to(output_file)
               for root in self.protected_roots):
            raise CandidateEvaluationError("evaluation output intersects a protected resource")
        if any(dataset == root or dataset.is_relative_to(root) or root.is_relative_to(dataset)
               for root in self.protected_roots):
            raise CandidateEvaluationError("protected datasets are not eligible for this evaluation service")
        if output_file == dataset or output_file.is_relative_to(dataset) or output_file == candidate or output_file.is_relative_to(candidate):
            raise CandidateEvaluationError("evaluation output must be separate from candidate and dataset inputs")
        if not isinstance(evaluation_id, str) or not evaluation_id or len(evaluation_id) > 96:
            raise CandidateEvaluationError("evaluation_id is invalid")
        receipt, exact, patch, provenance = _candidate_identity(candidate)
        spec_result = validate_dataset(dataset, profile="labeled_evaluation", validation_level="full",
                                dataset_identifier=f"import-{receipt.get('import_id', '')}",
                                display_name="controlled labeled evaluation")
        if spec_result.status != "valid" or not isinstance(spec_result.spec, DatasetSpec):
            raise CandidateEvaluationError("labeled evaluation dataset failed full validation")
        spec = spec_result.spec
        if spec.profile != "labeled_evaluation" or not spec.evaluation_eligible:
            raise CandidateEvaluationError("dataset is not eligible for labeled evaluation")
        if spec.category_to_index != receipt.get("category_to_index"):
            raise CandidateEvaluationError("evaluation category mapping differs from the candidate")
        rows = _eval_samples(spec)
        if not rows:
            raise CandidateEvaluationError("labeled evaluation dataset has no test images")
        pixel_values = len(rows) * 320 * 320
        if len(rows) > self.limits.maximum_samples or pixel_values > self.limits.maximum_pixel_values:
            raise CandidateEvaluationError("evaluation exceeds the configured bounded sample or pixel budget")

        membership = provenance.get("normal_train_validation_membership")
        if not isinstance(membership, list):
            raise CandidateEvaluationError("candidate training split provenance is missing")
        training_hashes = {row.get("sha256") for row in membership if isinstance(row, dict)}
        evaluation_hashes = {file.sha256 for category in spec.categories
                             for file in (*category.test_good, *category.test_defects)}
        if None in training_hashes or training_hashes & evaluation_hashes:
            raise CandidateEvaluationError("evaluation images overlap or conflict with recorded training membership")
        exact_manifest = _read_json(candidate / "exact_knn" / "manifest.json")
        patch_manifest = _read_json(candidate / "raw_patchcore" / "manifest.json")
        if spec.content_fingerprint != exact_manifest.get("dataset", {}).get("content_fingerprint"):
            raise CandidateEvaluationError("evaluation dataset identity differs from candidate training provenance")
        if exact_manifest.get("dataset", {}).get("identifier") != spec.dataset_identifier:
            raise CandidateEvaluationError("evaluation dataset identifier differs from candidate provenance")
        all_training_membership = exact_manifest.get("split_membership")
        patch_membership = patch_manifest.get("split_membership")
        if not isinstance(all_training_membership, list) or not isinstance(patch_membership, list):
            raise CandidateEvaluationError("candidate bundle split membership is incomplete")
        for records in (all_training_membership, patch_membership):
            for record in records:
                if not isinstance(record, dict) or not isinstance(record.get("sha256"), str):
                    raise CandidateEvaluationError("candidate split membership record is malformed")
                training_hashes.add(record["sha256"])
        evaluation_hashes.update(file.sha256 for category in spec.categories for file in category.masks)
        if training_hashes & evaluation_hashes:
            raise CandidateEvaluationError("evaluation images or masks overlap candidate training/calibration membership")

        current_category: list[str | None] = [None]
        trusted_context_provider = None
        if exact_manifest.get("classifier_mode") == "single_category":
            from types import SimpleNamespace
            trusted_context_provider = lambda: SimpleNamespace(trusted=True, category=current_category[0])
        encoder = self.encoder_factory(exact)
        runtime = ManifestDrivenAIRuntime(candidate / "exact_knn", candidate / "raw_patchcore",
                                          encoder=encoder, evaluation_only=True,
                                          trusted_context_provider=trusted_context_provider)
        if runtime.status().get("deployment_authorized") is not False:
            runtime.close()
            raise CandidateEvaluationError("evaluation runtime unexpectedly has deployment authorization")
        truth_category: list[str] = []
        predicted_category: list[str | None] = []
        image_labels: list[int] = []
        image_scores: list[float] = []
        image_predictions: list[int] = []
        pixel_truth: list[np.ndarray] = []
        standalone_scores: list[np.ndarray] = []
        production_scores: list[np.ndarray] = []
        standalone_pixel_predictions: list[np.ndarray] = []
        production_pixel_predictions: list[np.ndarray] = []
        prediction_rows: list[dict[str, Any]] = []
        inference_seconds: list[float] = []
        standalone_coverage = production_coverage = 0
        missing_production = 0
        pixel_thresholds = runtime.delegate.pixel_thresholds.get("categories", {})
        try:
            for relative, category, mask_relative in rows:
                current_category[0] = category
                image_path = dataset / Path(*relative.split("/"))
                started = time.perf_counter()
                result = runtime.infer(image_path)
                inference_seconds.append(time.perf_counter() - started)
                decision = result.get("decision")
                if decision not in {"GOOD", "DEFECT", None}:
                    raise CandidateEvaluationError("candidate runtime returned an invalid decision")
                is_defect = any(relative == item.relative_path for c in spec.categories for item in c.test_defects)
                label = int(is_defect)
                score_value = result.get("exact_knn_score")
                score = None if score_value is None else float(score_value)
                if score is not None and not np.isfinite(score):
                    raise CandidateEvaluationError("candidate runtime returned a non-finite image score")
                prediction = None if decision is None else int(decision == "DEFECT")
                pred_category = result.get("predicted_category") or result.get("assigned_category")
                truth_category.append(category)
                predicted_category.append(pred_category)
                image_labels.append(label)
                if score is not None and prediction is not None:
                    image_scores.append(score)
                    image_predictions.append(prediction)
                mask = np.zeros((320, 320), dtype=np.uint8)
                if mask_relative is not None:
                    mask_path = dataset / Path(*mask_relative.split("/"))
                    with Image.open(mask_path) as source_mask:
                        mask = resize_mask(np.asarray(source_mask.convert("L"), dtype=np.uint8), (320, 320))
                pixel_truth.append((mask > 0).reshape(-1))
                category_threshold = pixel_thresholds.get(category, {}).get("threshold")
                if not isinstance(category_threshold, (int, float)) or not np.isfinite(category_threshold):
                    raise CandidateEvaluationError("persisted category pixel threshold is missing or invalid")
                standalone = runtime.delegate._localize(image_path, category)
                standalone = np.asarray(standalone)
                if standalone.shape != (320, 320) or standalone.dtype != np.float32 or not np.isfinite(standalone).all():
                    raise CandidateEvaluationError("standalone Raw PatchCore map violates the 320px float32 contract")
                standalone_coverage += 1
                standalone_scores.append(standalone.reshape(-1))
                standalone_pixel_predictions.append((standalone >= float(category_threshold)).reshape(-1))
                raw_map = result.get("raw_map") if decision == "DEFECT" else None
                if raw_map is None:
                    missing_production += 1
                    production_scores.append(np.full(320 * 320, -1.0, dtype=np.float32))
                    production_pixel_predictions.append(np.zeros(320 * 320, dtype=bool))
                else:
                    raw_map = np.asarray(raw_map)
                    if raw_map.shape != (320, 320) or raw_map.dtype != np.float32 or not np.isfinite(raw_map).all():
                        raise CandidateEvaluationError("production Raw PatchCore map violates the 320px float32 contract")
                    production_coverage += 1
                    actual_threshold = float(result.get("pixel_threshold"))
                    production_scores.append(raw_map.reshape(-1))
                    production_pixel_predictions.append((raw_map >= actual_threshold).reshape(-1))
                prediction_rows.append({"relative_path": relative, "category": category,
                                        "predicted_category": pred_category, "category_confidence": result.get("confidence"),
                                        "decision": decision, "decision_method": result.get("decision_method"),
                                        "image_score": score, "image_threshold": result.get("image_threshold"),
                                        "pixel_threshold": result.get("pixel_threshold"),
                                        "localization_status": result.get("localization_status"),
                                        "true_label": "DEFECT" if label else "GOOD",
                                        "runtime_inference_seconds": inference_seconds[-1]})
        finally:
            runtime.close()

        y_image = np.asarray(image_labels, dtype=np.int64)
        eligible_rows = np.asarray([row["image_score"] is not None for row in prediction_rows], dtype=bool)
        detection = _metric_or_unavailable(y_image[eligible_rows], np.asarray(image_scores, dtype=np.float64),
                                           np.asarray(image_predictions, dtype=np.int64))
        detection["scope"] = "samples with a valid Exact-kNN decision after category routing"
        detection["eligible_sample_count"] = int(eligible_rows.sum())
        detection["excluded_unknown_count"] = int((~eligible_rows).sum())
        class_indices = [spec.category_to_index[name] for name in truth_category]
        pred_indices = [spec.category_to_index.get(name, -1) if name is not None else -1 for name in predicted_category]
        class_report = {"sample_count": len(truth_category), "unknown_count": int(sum(x < 0 for x in pred_indices)),
                        "confusion_matrix": confusion_matrix(class_indices, pred_indices,
                            labels=list(range(spec.category_count)) + [-1]).tolist(),
                        "accuracy": (None if spec.category_count == 1 else float(accuracy_score(class_indices, pred_indices))),
                        "status": "not_applicable_single_category" if spec.category_count == 1 else "available"}
        truth_pixels = np.concatenate(pixel_truth)
        standalone = np.concatenate(standalone_scores)
        production = np.concatenate(production_scores)
        ptruth = truth_pixels.astype(np.uint8)
        standalone_prediction = np.concatenate(standalone_pixel_predictions).astype(np.uint8)
        production_prediction = np.concatenate(production_pixel_predictions).astype(np.uint8)
        standalone_metrics = _metric_or_unavailable(ptruth, standalone, standalone_prediction)
        production_metrics = _metric_or_unavailable(ptruth, production, production_prediction)
        conditional_mask = np.concatenate([
            np.full(320 * 320, row.get("localization_status") == "success", dtype=bool)
            for row in prediction_rows
        ])
        conditional_production_metrics = _metric_or_unavailable(
            ptruth[conditional_mask], production[conditional_mask], production_prediction[conditional_mask]
        )
        per_category: dict[str, Any] = {}
        for category_name in spec.category_to_index:
            selected_images = [i for i, row in enumerate(prediction_rows) if row["category"] == category_name]
            selected_pixels = np.concatenate([
                np.arange(i * 320 * 320, (i + 1) * 320 * 320, dtype=np.int64)
                for i in selected_images
            ]) if selected_images else np.zeros(0, dtype=np.int64)
            category_eligible = [i for i in selected_images if prediction_rows[i]["image_score"] is not None]
            per_category[category_name] = {
                "sample_count": len(selected_images),
                "detection": _metric_or_unavailable(
                    y_image[category_eligible],
                    np.asarray([prediction_rows[i]["image_score"] for i in category_eligible], dtype=np.float64),
                    np.asarray([prediction_rows[i]["decision"] == "DEFECT" for i in category_eligible], dtype=np.uint8),
                ),
                "standalone_localization": _metric_or_unavailable(
                    ptruth[selected_pixels], standalone[selected_pixels], standalone_prediction[selected_pixels]
                ),
                "production_localization_full_inventory": _metric_or_unavailable(
                    ptruth[selected_pixels], production[selected_pixels], production_prediction[selected_pixels]
                ),
            }
        output_payload = {
            "schema_version": "inspectra-controlled-evaluation-v1", "evaluation_id": evaluation_id,
            "status": "completed", "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "candidate": {"execution_id": receipt["execution_id"],
                          "exact_knn_manifest_sha256": exact["manifest_sha256"],
                          "raw_patchcore_manifest_sha256": patch["manifest_sha256"],
                          "deployment_authorized": False},
            "dataset": {"identifier": spec.dataset_identifier, "content_fingerprint": spec.content_fingerprint,
                        "profile": spec.profile, "category_to_index": spec.category_to_index,
                        "sample_count": len(rows), "good_count": int(np.sum(y_image == 0)),
                        "defect_count": int(np.sum(y_image == 1)), "evaluation_scope": "controlled labeled dataset"},
            "integrity": {"candidate_receipt_sha256": _sha256(candidate / "candidate_receipt.json"),
                          "pair_compatible": True, "train_test_content_overlap": False},
            "timing": {"sample_count": len(inference_seconds),
                       "per_image_runtime_inference_seconds": inference_seconds,
                       "median_seconds": float(np.median(inference_seconds)) if inference_seconds else None,
                       "maximum_seconds": float(max(inference_seconds)) if inference_seconds else None,
                       "scope": "in-process candidate runtime call; excludes HTTP, external startup, and standalone oracle map generation"},
            "metrics": {"classification": class_report, "detection": detection,
                        "per_category": per_category,
                        "standalone_oracle_category_localization": {"coverage": standalone_coverage,
                            "metrics": standalone_metrics},
                        "production_gated_localization": {"coverage": production_coverage,
                            "missing_map_count": missing_production, "metrics": production_metrics,
                            "conditional_success_only": {"pixel_count": int(conditional_mask.sum()),
                                                         "metrics": conditional_production_metrics},
                            "bypass_counts": {"good_decision": sum(row["decision"] == "GOOD" for row in prediction_rows),
                                              "unknown_decision": sum(row["decision"] is None for row in prediction_rows),
                                              "localization_unavailable_or_failed": sum(row["decision"] == "DEFECT" and row.get("localization_status") in {"unavailable", "failed"} for row in prediction_rows)}}},
            "predictions": prediction_rows,
            "limitations": ["Controlled MVTec-derived evaluation is not an independent industrial benchmark.",
                            "Raw PatchCore heatmap values are anomaly scores, not calibrated defect probabilities.",
                            "Standalone localization uses the true category; production localization uses the actual routed result.",
                            "Production missing maps use a metric-only -1.0 sentinel and are not emitted as maps."],
        }
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with output_file.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(output_payload, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
        return output_payload


class BoundedEvaluationExecutor:
    """Single-worker bounded evaluator for request-driven controlled evaluation.

    Queue state is process-local. It is deliberately not a durable job system;
    training jobs use the persistent manager. Deployments that need evaluation
    restart recovery should persist these receipts and add a managed queue.
    """

    def __init__(self, evaluator: CandidateEvaluator, *, maximum_pending: int = 2,
                 lifecycle_gate: Any | None = None) -> None:
        if type(maximum_pending) is not int or not 1 <= maximum_pending <= 16:
            raise ValueError("maximum_pending must be between 1 and 16")
        self.evaluator = evaluator
        self.lifecycle_gate = lifecycle_gate
        self.maximum_pending = maximum_pending
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inspectra-evaluation")
        self._lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(maximum_pending)
        self._futures: dict[str, Future] = {}

    def submit(self, candidate_root: str | Path, dataset_root: str | Path) -> dict[str, Any]:
        lease = self.lifecycle_gate.admit() if self.lifecycle_gate is not None else None
        if lease is not None:
            lease.__enter__()
        if not self._slots.acquire(blocking=False):
            if lease is not None:
                lease.__exit__(None, None, None)
            raise CandidateEvaluationError("evaluation queue is full")
        evaluation_id = uuid.uuid4().hex
        output = self.evaluator.evaluation_root / f"{evaluation_id}.json"
        try:
            future = self._executor.submit(self.evaluator.evaluate, candidate_root, dataset_root,
                                           evaluation_id=evaluation_id, output_path=output)
        except Exception:
            self._slots.release()
            if lease is not None:
                lease.__exit__(None, None, None)
            raise
        with self._lock:
            self._futures[evaluation_id] = future
        def completed(_future: Future) -> None:
            self._slots.release()
            if lease is not None:
                lease.__exit__(None, None, None)
        future.add_done_callback(completed)
        return {"evaluation_id": evaluation_id, "status": "queued"}

    def get(self, evaluation_id: str) -> dict[str, Any]:
        if not isinstance(evaluation_id, str) or not re.fullmatch(r"[0-9a-f]{32}", evaluation_id):
            raise CandidateEvaluationError("evaluation identifier is invalid")
        with self._lock:
            future = self._futures.get(evaluation_id)
        if future is None:
            root = self.evaluator.evaluation_root.resolve(strict=True)
            receipt_path = root / f"{evaluation_id}.json"
            if (receipt_path.is_symlink()
                    or (hasattr(Path, "is_junction") and receipt_path.is_junction())
                    or not receipt_path.is_file()
                    or not receipt_path.resolve(strict=True).is_relative_to(root)):
                raise CandidateEvaluationError("evaluation identifier is unavailable")
            receipt = _read_json(receipt_path)
            if (receipt.get("schema_version") != "inspectra-controlled-evaluation-v1"
                    or receipt.get("evaluation_id") != evaluation_id
                    or receipt.get("status") != "completed"
                    or not isinstance(receipt.get("candidate"), dict)
                    or receipt["candidate"].get("deployment_authorized") is not False):
                raise CandidateEvaluationError("persisted evaluation receipt is incompatible")
            return receipt
        if not future.done():
            return {"evaluation_id": evaluation_id, "status": "running" if future.running() else "queued"}
        try:
            result = future.result()
        except Exception as exc:
            return {"evaluation_id": evaluation_id, "status": "failed", "error_code": type(exc).__name__}
        return result

    def close(self, *, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait, cancel_futures=False)
