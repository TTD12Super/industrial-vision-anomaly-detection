"""Serving adapter for the trained ``src/mvtec_system`` inference pipeline."""

from __future__ import annotations

from collections import OrderedDict
import json
import logging
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch

from mvtec_system import DINOv2Config, SharedDINOv2, infer_image
from mvtec_system.anomaly.pipeline import _load_inference_bank
from mvtec_system.classification.router import resolve_category_bank
from mvtec_system.data.preprocessing import preprocess_image

logger = logging.getLogger(__name__)


class PipelineNotReadyError(RuntimeError):
    """The new pipeline has not loaded compatible production artifacts."""


class PipelineInferenceError(RuntimeError):
    """The pipeline failed after accepting a valid uploaded image."""


class MVTECPipelineService:
    """Load shared model/artifacts once and serialize safe per-image inference."""

    def __init__(
        self,
        artifact_dir: str | Path = "artifacts/production/mvtec_ad",
        device: str | None = None,
        encoder_factory=None,
        inference_fn=None,
        localization_service=None,
        localization_requested: bool = False,
    ) -> None:
        self.artifact_dir = Path(artifact_dir)
        self.device = device
        self.encoder_factory = encoder_factory or SharedDINOv2
        self.inference_fn = inference_fn or infer_image
        self.localization_service = localization_service
        self.localization_requested = localization_requested or localization_service is not None
        self._lock = threading.RLock()
        self._initialized = False
        self._ready = False
        self._error: str | None = None
        self._encoder = None
        self._classifier: dict[str, Any] | None = None
        self._reference: dict[str, Any] | None = None
        self._mapping: dict[str, int] = {}
        self._calibration: dict[str, Any] = {}
        self._image_thresholds: dict[str, Any] = {}
        self._bank_cache: OrderedDict[str, torch.Tensor] = OrderedDict()

    @property
    def categories(self) -> list[str]:
        return list(self._mapping)

    def status(self) -> dict[str, Any]:
        return {
            "status": "ready" if self._ready else "not_ready",
            "ready": self._ready,
            "message": "New MVTec inference pipeline is ready." if self._ready else (
                self._error or "New MVTec inference pipeline has not been initialized."
            ),
            "categories": self.categories,
        }

    def initialize(self) -> bool:
        """Load validated artifacts and the pinned, locally cached DINOv2 once."""

        with self._lock:
            if self._initialized:
                return self._ready
            self._initialized = True
            try:
                self._load_artifacts()
                hub_dir = Path(torch.hub.get_dir()).resolve()
                revision = DINOv2Config().model_revision
                cached_repo = hub_dir / f"facebookresearch_dinov2_{revision}"
                cached_weights = hub_dir / "checkpoints" / "dinov2_vitb14_pretrain.pth"
                if not cached_repo.is_dir() or not cached_weights.is_file():
                    raise FileNotFoundError(
                        "Pinned DINOv2 repository and checkpoint are not both available in the local Torch Hub cache."
                    )
                self._encoder = self.encoder_factory(
                    DINOv2Config(),
                    artifact_root=self.artifact_dir,
                    device=self.device,
                    torch_hub_dir=hub_dir,
                    offline=True,
                )
                if self._encoder.metadata().get("model_revision") != revision:
                    raise ValueError("Loaded DINOv2 revision does not match the pinned revision.")
                for category in self.categories:
                    bank = resolve_category_bank(
                        self.artifact_dir / "feature_banks",
                        category,
                        self._encoder.metadata(),
                    )
                    if bank.status != "compatible":
                        raise ValueError(f"{category} feature bank is {bank.status}: {bank.reason}.")
                self._ready = True
                self._error = None
                if self.localization_service is not None:
                    # Localization readiness is independent; it must never gate Exact-kNN.
                    self.localization_service.initialize()
                logger.info("New MVTec inference pipeline initialized (%d categories).", len(self._mapping))
            except Exception as exc:
                self._ready = False
                self._error = f"{type(exc).__name__}: {exc}"
                logger.error("New MVTec inference pipeline is not ready: %s", self._error)
            return self._ready

    def localization_status(self) -> dict[str, Any]:
        """Internal readiness view reserved for the Task 1.4 API migration."""

        if self.localization_service is None and not self.localization_requested:
            return {"enabled": False, "status": "disabled", "ready": False}
        if self.localization_service is None:
            return {"enabled": True, "status": "not_ready", "ready": False}
        return {"enabled": True, **self.localization_service.status()}

    def close(self) -> None:
        """Release optional localization memory resources during app shutdown."""
        if self.localization_service is not None:
            self.localization_service.close()

    def _load_artifacts(self) -> None:
        classifier_dir = self.artifact_dir / "classifier"
        embeddings_dir = self.artifact_dir / "embeddings"
        required = {
            "classifier": classifier_dir / "classifier.pt",
            "class mapping": classifier_dir / "class_mapping.json",
            "training embeddings": embeddings_dir / "train_embeddings.pt",
            "calibration": self.artifact_dir / "calibration.json",
        }
        missing = [name for name, path in required.items() if not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing required pipeline artifacts: " + ", ".join(missing))

        mapping_record = self._read_json(required["class mapping"])
        mapping = mapping_record.get("category_to_index")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("class_mapping.json must contain a non-empty category_to_index mapping.")
        mapping = {str(category): int(index) for category, index in mapping.items()}
        if sorted(mapping.values()) != list(range(len(mapping))):
            raise ValueError("Class mapping indexes must be unique and contiguous from zero.")

        classifier = torch.load(required["classifier"], map_location="cpu", weights_only=True)
        reference = torch.load(required["training embeddings"], map_location="cpu", weights_only=True)
        calibration = self._read_json(required["calibration"])
        if not isinstance(classifier, dict) or not isinstance(reference, dict):
            raise ValueError("Classifier and training embedding artifacts must be dictionaries.")
        weights = classifier.get("weights")
        bias = classifier.get("bias")
        classes = classifier.get("classes")
        embeddings = reference.get("embeddings")
        labels = reference.get("labels")
        if not isinstance(weights, torch.Tensor) or weights.ndim != 2:
            raise ValueError("Classifier artifact has invalid weights.")
        if not isinstance(bias, torch.Tensor) or bias.ndim != 1 or bias.shape[0] != weights.shape[0]:
            raise ValueError("Classifier artifact has invalid bias.")
        if not isinstance(classes, torch.Tensor) or classes.ndim != 1:
            raise ValueError("Classifier artifact has invalid class labels.")
        if not isinstance(embeddings, torch.Tensor) or embeddings.ndim != 2 or embeddings.shape[1] != weights.shape[1]:
            raise ValueError("Training reference embeddings do not match classifier weights.")
        if not isinstance(labels, torch.Tensor) or labels.shape[0] != embeddings.shape[0]:
            raise ValueError("Training reference labels do not match embeddings.")
        if weights.shape[0] != len(mapping) or classifier.get("class_count") != len(mapping):
            raise ValueError("Classifier output classes do not match the class mapping.")
        if classes.tolist() != list(range(len(mapping))):
            raise ValueError("Classifier class labels do not match the class mapping.")
        if set(labels.tolist()) != set(mapping.values()):
            raise ValueError("Training reference labels do not match the class mapping.")
        if reference.get("split") not in (None, "train"):
            raise ValueError("The routing reference artifact must use the train split.")
        if not all(torch.isfinite(tensor).all().item() for tensor in (weights, bias, embeddings)):
            raise ValueError("Classifier or training embeddings contain non-finite values.")
        if calibration.get("class_mapping") != mapping:
            raise ValueError("Classification calibration does not match the class mapping.")

        threshold_candidates = (
            self.artifact_dir / "thresholds" / "exact_first" / "image_thresholds.json",
            self.artifact_dir / "thresholds" / "exact_knn" / "image_thresholds.json",
            self.artifact_dir / "image_thresholds.json",
        )
        threshold_path = next((path for path in threshold_candidates if path.is_file()), None)
        if threshold_path is None:
            raise FileNotFoundError("A calibrated image_thresholds.json artifact is required.")
        thresholds = self._read_json(threshold_path)
        if thresholds.get("threshold_type") != "image_level":
            raise ValueError("Image threshold artifact is not marked image_level.")
        threshold_categories = thresholds.get("categories")
        if not isinstance(threshold_categories, dict) or not set(mapping).issubset(threshold_categories):
            raise ValueError("Image thresholds are missing one or more classifier categories.")
        feature_bank_root = self.artifact_dir / "feature_banks"
        if not feature_bank_root.is_dir():
            raise FileNotFoundError("New pipeline feature_banks directory is missing.")

        self._classifier = classifier
        self._reference = reference
        self._mapping = dict(sorted(mapping.items(), key=lambda item: item[1]))
        self._calibration = calibration
        self._image_thresholds = thresholds

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Expected a JSON object in {path.name}.")
        return data

    def _load_bank(self, path: str | Path, category: str, dimension: int) -> torch.Tensor:
        key = str(Path(path).resolve())
        cached = self._bank_cache.get(key)
        if cached is not None:
            self._bank_cache.move_to_end(key)
            return cached
        bank = _load_inference_bank(path, category, dimension)
        self._bank_cache[key] = bank
        while len(self._bank_cache) > 1:
            self._bank_cache.popitem(last=False)
        return bank

    def predict(self, image_path: str | Path) -> dict[str, Any]:
        """Classify and score one upload with the frozen unified pipeline."""

        with self._lock:
            if not self._ready and not self.initialize():
                raise PipelineNotReadyError(self._error or "New MVTec pipeline is not ready.")
            with tempfile.TemporaryDirectory(prefix="inspectra-mvtec-") as temporary:
                root = Path(temporary)
                source = root / "source.png"
                shutil.copyfile(image_path, source)
                processed = preprocess_image(source, root, root / "processed")
                try:
                    inference = self.inference_fn(
                        processed,
                        self._encoder,
                        self._classifier,
                        self._reference,
                        self._mapping,
                        self._calibration,
                        self.artifact_dir / "feature_banks",
                        image_thresholds=self._image_thresholds,
                        bank_loader=self._load_bank,
                    )
                except Exception as exc:
                    raise PipelineInferenceError("Unified MVTec inference failed.") from exc
            if inference.get("rejected"):
                rejected = {
                    "status": "unknown_product_category",
                    "predicted_category": inference.get("predicted_category"),
                    "classification_confidence": inference.get("confidence"),
                    "reason": inference.get("reason"),
                    "processing_time_ms": 0,
                }
                if self.localization_service is not None:
                    rejected["localization"] = self._localization_record(
                        None, inference, "not_run"
                    )
                return rejected
            if inference.get("anomaly_score") is None or inference.get("label") not in {"GOOD", "DEFECT"}:
                raise PipelineNotReadyError(
                    inference.get("reason") or "Pipeline did not produce a score and calibrated decision."
                )
            anomaly_map = np.asarray(inference.get("anomaly_map"), dtype=np.float32)
            if anomaly_map.ndim != 2 or anomaly_map.size == 0 or not np.isfinite(anomaly_map).all():
                raise RuntimeError("Pipeline returned an invalid anomaly map.")
            result = {
                "status": "completed",
                "category": inference["category"],
                "classification_confidence": float(inference["confidence"]),
                "decision": inference["label"],
                "decision_method": inference.get("anomaly_decision_source") or "exact_knn",
                "anomaly_score": float(inference["anomaly_score"]),
                "threshold": float(inference["threshold"]),
            }
            if self.localization_service is not None:
                localization = None
                if inference["label"] == "DEFECT":
                    try:
                        localization = self.localization_service.localize(
                            image_path, inference["category"], self._encoder
                        )
                        localization_status = localization.status
                    except Exception as exc:
                        # The calibrated Exact-kNN result is already valid. A
                        # localization failure must never replace that decision.
                        from .patchcore_localization_service import LocalizationResult

                        localization = LocalizationResult(
                            method="raw_patchcore",
                            status="failed",
                            error_type=type(exc).__name__,
                        )
                        localization_status = "failed"
                else:
                    localization_status = "not_run"
                result["localization"] = self._localization_record(
                    localization, inference, localization_status
                )
            elif self.localization_requested:
                # Raw PatchCore was configured but could not be initialized or
                # paired with this Exact-kNN profile. Never emit legacy maps as
                # a substitute; preserve the Exact-kNN decision as degraded.
                localization_status = "not_run" if inference["label"] == "GOOD" else "unavailable"
                result["localization"] = self._localization_record(
                    None, inference, localization_status
                )
            elif inference["label"] == "DEFECT":
                # Legacy maps are retained only for defect results when the
                # optional Raw PatchCore adapter is disabled. GOOD results
                # never generate visualization products.
                with Image.open(image_path) as source_image:
                    source_image.load()
                    original = source_image.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
                low, high = float(anomaly_map.min()), float(anomaly_map.max())
                normalized = np.zeros_like(anomaly_map) if high <= low else (anomaly_map - low) / (high - low)
                import matplotlib

                heatmap = (matplotlib.colormaps["inferno"](normalized)[..., :3] * 255).astype(np.uint8)
                overlay = Image.blend(original, Image.fromarray(heatmap, "RGB"), alpha=0.45)
                result["heatmap"] = heatmap
                result["overlay"] = np.asarray(overlay, dtype=np.uint8)
            return result

    @staticmethod
    def _localization_record(localization, inference: dict[str, Any], status: str) -> dict[str, Any]:
        record = localization.as_dict() if localization is not None else {
            "method": "raw_patchcore",
            "status": status,
            "anomaly_map": None,
            "pixel_threshold": None,
            "image_size": 320,
            "duration_ms": None,
            "artifact_manifest_sha256": None,
            "error_type": None,
        }
        record.update(
            {
                "category": inference.get("category") or inference.get("predicted_category"),
                "classification_confidence": inference.get("confidence"),
                "routing_outcome": "rejected" if inference.get("rejected") else "accepted",
                "decision_method": inference.get("anomaly_decision_source") or "exact_knn",
                "exact_knn_score": inference.get("anomaly_score"),
                "exact_knn_threshold": inference.get("threshold"),
                "decision": inference.get("label"),
            }
        )
        return record
