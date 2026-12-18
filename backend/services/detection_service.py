"""Detection orchestration: upload -> Phase 1 inference -> artifacts + MongoDB.

Route handlers stay thin; all business logic lives here. Raises:
* ``ValueError`` for client errors (bad category/image) -> HTTP 400
* ``BankNotAvailableError`` / ``ModelNotAvailableError`` -> HTTP 503
* ``RuntimeError`` for inference failures -> HTTP 500
* ``PersistenceError`` when MongoDB persistence fails -> HTTP 503

MongoDB insert happens only after inference + artifact generation succeed.
On insert failure the artifact directory is cleaned up so no orphan files
(and no fake database record) remain.
"""

from __future__ import annotations

import logging
import math
import re
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .detector_service import BankNotAvailableError, DetectorService
from .active_runtime_service import ActiveRuntimeUnavailable
from .mvtec_pipeline_service import PipelineNotReadyError
from ..storage.file_storage import FileStorage, new_prediction_id
from .localization_visualization import render_patchcore_visualizations

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}


class UploadTooLargeError(ValueError):
    """Uploaded file exceeds the configured limit (-> HTTP 413)."""


class PersistenceError(RuntimeError):
    """Detection metadata could not be persisted (-> HTTP 503)."""


class InvalidLocalizationMapError(ValueError):
    """Optional localization output violated the declared map contract."""


def validate_upload(filename: str | None, content_type: str | None, size_bytes: int, max_bytes: int) -> str:
    """Validate an upload, returning the normalized extension (``.png`` ...)."""
    if size_bytes <= 0:
        raise ValueError("Uploaded file is empty.")
    if size_bytes > max_bytes:
        raise UploadTooLargeError(
            f"Uploaded file exceeds the {max_bytes // (1024 * 1024)} MB limit."
        )
    suffix = Path(filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
        )
    if content_type and content_type.split(";")[0].strip().lower() not in ALLOWED_CONTENT_TYPES:
        raise ValueError("Unsupported content type.")
    return suffix


class DetectionService:
    """Runs detections with injected detector service, storage, and repository."""

    def __init__(
        self,
        detectors: DetectorService,
        storage: FileStorage,
        repository: Any | None = None,
        pipeline: Any | None = None,
    ) -> None:
        self.detectors = detectors
        self.storage = storage
        self.repository = repository
        self.pipeline = pipeline

    def run_detection(
        self,
        category: str | None,
        data: bytes,
        filename: str | None,
        content_type: str | None,
        max_bytes: int,
    ) -> dict:
        started = time.perf_counter()
        suffix = validate_upload(filename, content_type, len(data), max_bytes)
        if self.pipeline is not None:
            status_fn = getattr(self.pipeline, "status", None)
            if callable(status_fn) and status_fn().get("ready") is not True:
                raise ActiveRuntimeUnavailable("active inference runtime is not ready")
        if self.pipeline is None:
            supported = getattr(self.detectors, "available_categories", lambda: ())()
        else:
            supported = getattr(self.pipeline, "categories", None)
        if category:
            if supported is not None and category not in supported:
                raise ValueError("Unsupported category for the selected inference service.")

        prediction_id = new_prediction_id()
        tmp_path: Path | None = None
        completed = False
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(data)
                tmp_path = Path(tmp.name)
            # Validates the bytes are a decodable image before inference.
            try:
                input_path = self.storage.save_upload(prediction_id, tmp_path)
            except Exception as exc:
                raise ValueError("Invalid image data.") from exc

            try:
                if self.pipeline is not None:
                    inference = self.pipeline.predict(input_path)
                    if inference.get("status") == "unknown_product_category":
                        unknown = {
                            **inference,
                            "processing_time_ms": int((time.perf_counter() - started) * 1000),
                        }
                        if isinstance(inference.get("localization"), dict):
                            unknown["localization"] = self._public_localization(inference["localization"])
                        return unknown
                    resolved_category = str(inference["category"])
                    if category and category != resolved_category:
                        raise ValueError(
                            f"Classifier identified {resolved_category}; supplied category does not match."
                        )
                else:
                    detector = self.detectors.get_detector(category or "")
                    inference = detector.predict(str(input_path))
                    resolved_category = category or ""
            except (BankNotAvailableError, PipelineNotReadyError, ActiveRuntimeUnavailable):
                raise
            except (ValueError, FileNotFoundError) as exc:
                raise ValueError("Invalid image data.") from exc
            except (ImportError, RuntimeError) as exc:
                raise RuntimeError(f"Inference failed: {exc}.") from exc
            except Exception as exc:  # never leak tracebacks to clients
                logger.exception("Inference failed for prediction %s.", prediction_id)
                raise RuntimeError("Inference failed.") from exc

            image_decision = inference.get("decision", inference.get("label"))
            is_good = isinstance(image_decision, str) and image_decision.upper() == "GOOD"
            localization_public = None
            localization_map = None
            localization = inference.get("localization")
            if isinstance(localization, dict):
                # The final image-level decision owns visualization policy. A
                # GOOD result cannot persist even an accidental or stale map.
                if is_good:
                    localization = {**localization, "status": "not_run", "anomaly_map": None}
                localization_public = self._public_localization(localization)
                if localization_public["status"] == "success":
                    failure_code = "invalid_map"
                    try:
                        localization_map = np.asarray(localization.get("anomaly_map"))
                        if (
                            localization_public["method"] != "raw_patchcore"
                            or localization_map.dtype != np.float32
                            or localization_map.shape != (320, 320)
                            or not localization_map.size
                            or not np.isfinite(localization_map).all()
                            or localization_public["pixel_threshold"] is None
                            or not re.fullmatch(
                                r"[0-9a-f]{64}",
                                localization_public["artifact_bundle_id"] or "",
                            )
                        ):
                            raise InvalidLocalizationMapError("invalid localization contract")
                        failure_code = "visualization_failed"
                        heatmap, overlay = render_patchcore_visualizations(
                            localization_map, input_path
                        )
                        self.storage.save_localization_map(prediction_id, localization_map)
                        self.storage.save_rgb_array(prediction_id, "heatmap", heatmap)
                        self.storage.save_rgb_array(prediction_id, "overlay", overlay)
                    except Exception as exc:
                        # Only this request's optional localization products are
                        # discarded; its already valid Exact-kNN decision remains.
                        prediction_dir = self.storage.prediction_dir(prediction_id)
                        for name in ("localization_map.npy", "heatmap.png", "overlay.png"):
                            (prediction_dir / name).unlink(missing_ok=True)
                        localization_map = None
                        localization_public = self._failed_localization(
                            localization_public,
                            "invalid_map" if isinstance(exc, InvalidLocalizationMapError) else failure_code,
                        )
                        logger.warning(
                            "Localization visualization failed for %s (%s).",
                            prediction_id,
                            type(exc).__name__,
                        )
            elif not is_good and "heatmap" in inference and "overlay" in inference:
                # Legacy-disabled mode retains the existing Exact-kNN map.
                self.storage.save_rgb_array(prediction_id, "heatmap", inference["heatmap"])
                self.storage.save_rgb_array(prediction_id, "overlay", inference["overlay"])
            processing_ms = int((time.perf_counter() - started) * 1000)
            result_urls = {
                "input_url": f"/api/detections/{prediction_id}/input",
                "heatmap_url": (
                    f"/api/detections/{prediction_id}/heatmap"
                    if not is_good and (localization_public is None or localization_public["status"] == "success")
                    else None
                ),
                "overlay_url": (
                    f"/api/detections/{prediction_id}/overlay"
                    if not is_good and (localization_public is None or localization_public["status"] == "success")
                    else None
                ),
            }
            pipeline_metadata = self._pipeline_metadata(inference)
            if localization_public is not None:
                pipeline_metadata["localization"] = localization_public
            self.storage.save_metadata(
                prediction_id,
                {
                    "prediction_id": prediction_id,
                    "category": resolved_category,
                    "anomaly_score": float(inference["anomaly_score"]),
                    "processing_time_ms": processing_ms,
                    **pipeline_metadata,
                },
            )
            self._persist_metadata(
                prediction_id=prediction_id,
                category=resolved_category,
                anomaly_score=float(inference["anomaly_score"]),
                processing_ms=processing_ms,
                result_urls=result_urls,
                input_path=input_path,
                extra_fields=pipeline_metadata,
            )
            logger.info(
                "Detection %s category=%s score=%.4f took=%dms.",
                prediction_id,
                resolved_category,
                float(inference["anomaly_score"]),
                processing_ms,
            )
            response = {
                "prediction_id": prediction_id,
                "category": resolved_category,
                "anomaly_score": float(inference["anomaly_score"]),
                "processing_time_ms": processing_ms,
                "result": result_urls,
                **pipeline_metadata,
            }
            if self.pipeline is not None:
                response["status"] = "completed"
            completed = True
            return response
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            if not completed:
                shutil.rmtree(self.storage.prediction_dir(prediction_id), ignore_errors=True)

    @staticmethod
    def _pipeline_metadata(inference: dict[str, Any]) -> dict[str, Any]:
        fields = (
            "classification_confidence", "decision", "threshold", "decision_method",
            "predicted_category", "assigned_category", "category_source",
        )
        metadata = {field: inference[field] for field in fields if field in inference}
        provenance = inference.get("provenance")
        if isinstance(provenance, dict):
            allowed = (
                "dataset_id", "dataset_fingerprint", "dataset_fingerprint_scope",
                "model_id", "classifier_mode", "category_source",
                "decision_manifest_sha256", "localization_manifest_sha256",
                "configured_localization_manifest_sha256", "localization_pair_compatible",
            )
            metadata.update({key: provenance[key] for key in allowed if key in provenance})
        return metadata

    @staticmethod
    def _public_localization(value: dict[str, Any]) -> dict[str, Any]:
        """Remove the internal NumPy map and constrain public diagnostics."""
        method = value.get("method")
        status = value.get("status")
        if method != "raw_patchcore" or status not in {
            "not_run", "success", "unavailable", "failed"
        }:
            return {
                "method": "raw_patchcore",
                "status": "failed",
                "failure_code": "invalid_localization_contract",
                "image_size": 320,
            }
        threshold = value.get("pixel_threshold")
        if not isinstance(threshold, (int, float)) or not math.isfinite(float(threshold)):
            threshold = None
        duration = value.get("duration_ms")
        if not isinstance(duration, (int, float)) or not math.isfinite(float(duration)) or duration < 0:
            duration = None
        bundle_id = value.get("artifact_manifest_sha256")
        if not isinstance(bundle_id, str) or not re.fullmatch(r"[0-9a-f]{64}", bundle_id):
            bundle_id = None
        output = {
            "method": "raw_patchcore",
            "status": status,
            "pixel_threshold": float(threshold) if threshold is not None else None,
            "image_size": 320,
            "duration_ms": float(duration) if duration is not None else None,
            "artifact_bundle_id": bundle_id,
        }
        error_type = value.get("error_type")
        if status in {"failed", "unavailable"}:
            output["failure_code"] = (
                "artifact_unavailable" if status == "unavailable" else
                "localization_failed"
            )
            if isinstance(error_type, str) and error_type in {
                "FileNotFoundError", "ValueError", "KeyError", "RuntimeError", "ImportError"
            }:
                output["failure_code"] = (
                    "artifact_unavailable" if status == "unavailable" else "inference_failed"
                )
        return output

    @staticmethod
    def _failed_localization(value: dict[str, Any], failure_code: str) -> dict[str, Any]:
        return {
            "method": "raw_patchcore",
            "status": "failed",
            "pixel_threshold": None,
            "image_size": 320,
            "duration_ms": value.get("duration_ms"),
            "artifact_bundle_id": value.get("artifact_bundle_id"),
            "failure_code": failure_code,
        }

    def _persist_metadata(
        self,
        *,
        prediction_id: str,
        category: str,
        anomaly_score: float,
        processing_ms: int,
        result_urls: dict[str, str],
        input_path: Path,
        extra_fields: dict[str, Any] | None = None,
    ) -> None:
        """Insert the detection document; cleanup artifacts on failure."""
        if self.repository is None:
            logger.warning(
                "No repository configured; skipping MongoDB persistence for %s.",
                prediction_id,
            )
            return
        prediction_dir = self.storage.prediction_dir(prediction_id)
        document = {
            "prediction_id": prediction_id,
            "category": category,
            "anomaly_score": anomaly_score,
            "processing_time_ms": processing_ms,
            "created_at": datetime.now(timezone.utc),
            "result": result_urls,
            "artifacts": {
                "input_path": str(prediction_dir / "input.png"),
                "heatmap_path": str(prediction_dir / "heatmap.png"),
                "overlay_path": str(prediction_dir / "overlay.png"),
                "result_json_path": str(prediction_dir / "result.json"),
            },
            **(extra_fields or {}),
        }
        try:
            self.repository.create_detection(document)
        except Exception as exc:
            logger.exception("MongoDB insert failed for %s; cleaning up.", prediction_id)
            shutil.rmtree(prediction_dir, ignore_errors=True)
            raise PersistenceError(
                "Detection could not be saved; please retry."
            ) from exc

    def delete_detection(self, prediction_id: str) -> str:
        """Delete history record + artifacts; raises ``LookupError`` (-> 404)."""
        if self.repository is None:
            raise PersistenceError("Detection history is unavailable.")
        document = self.repository.get_detection(prediction_id)
        if document is None:
            raise LookupError(f"Detection not found: {prediction_id}.")
        self.repository.delete_detection(prediction_id)
        try:
            shutil.rmtree(self.storage.prediction_dir(prediction_id), ignore_errors=True)
        except (OSError, ValueError) as exc:
            logger.warning("Artifact cleanup failed for %s: %s.", prediction_id, exc)
        logger.info("Deleted detection %s.", prediction_id)
        return prediction_id
