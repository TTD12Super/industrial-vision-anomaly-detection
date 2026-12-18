"""Manifest-validated runtime boundary for frozen and generic Inspectra bundles.

Generic bundle loading is deliberately test-only until an external trusted
deployment policy explicitly authorizes a verified bundle identity. The
regular application does not import this module or select generic models.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any

import torch

from .artifact_bundles import (
    EXACT_SCHEMA,
    PATCHCORE_SCHEMA,
    verify_bundle_pair,
    verify_generic_bundle,
)
from .classification.classifier import predict_linear_classifier
from .classification.router import route_selected_category_inspection, routing_decision
from .core.dinov2 import DINOv2Config, image_tensor
from .data.preprocessing import preprocess_image

FROZEN_EXACT_SHA256 = "3ad11213e92beaef35ab7d384dc2edb9cea4eb18732ce9b9a9255bd907f5218d"
FROZEN_PATCHCORE_SHA256 = "a943425d5b6cdeea2228f8a2f6dfe04544b0be337680050dc1c241992e8042f3"
FROZEN_DINO_REVISION = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"


class RuntimeArtifactError(ValueError):
    """Artifact or runtime policy validation failed closed."""


@dataclass(frozen=True)
class RuntimeArtifactContext:
    schema: str
    localization_schema: str | None
    bundle_identity: str
    categories: tuple[str, ...]
    category_mapping: dict[str, int]
    classifier_mode: str
    classifier_representation: str | None
    encoder_identity: dict[str, Any]
    encoder_provenance: str
    dataset_identity: dict[str, Any]
    decision_preprocessing: dict[str, Any]
    localization_preprocessing: dict[str, Any] | None
    feature_dimension: int
    feature_bank_references: dict[str, str]
    coreset_references: dict[str, str]
    image_threshold_reference: str
    pixel_threshold_reference: str | None
    verification_receipt: dict[str, Any]
    integrity_verified: bool
    pair_compatible: bool
    runtime_supported: bool
    deployment_authorized: bool
    localization_ready: bool
    localization_reason: str | None


def _manifest(root: Path) -> dict[str, Any]:
    try:
        value = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeArtifactError("bundle manifest is missing or malformed") from exc
    if not isinstance(value, dict):
        raise RuntimeArtifactError("bundle manifest root must be an object")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_generic_pair(
    exact_root: str | Path,
    patchcore_root: str | Path | None,
    *,
    test_encoder: Any | None,
    allow_synthetic_test_fixture: bool,
    trusted_activation: bool = False,
) -> tuple[RuntimeArtifactContext, dict[str, Any], dict[str, Any] | None]:
    exact = Path(exact_root).resolve(strict=True)
    em = _manifest(exact)
    if em.get("schema_version") != EXACT_SCHEMA:
        raise RuntimeArtifactError("unsupported generic Exact-kNN schema")
    try:
        exact_receipt = verify_generic_bundle(exact, expected_type="exact_knn")
    except Exception as exc:
        raise RuntimeArtifactError("generic Exact-kNN artifact verification failed") from exc
    synthetic = em.get("is_synthetic_fixture") is True
    if type(trusted_activation) is not bool or (trusted_activation and synthetic):
        raise RuntimeArtifactError("trusted activation is available only for real-provenance verified bundles")
    if synthetic and (not allow_synthetic_test_fixture or test_encoder is None):
        raise RuntimeArtifactError("synthetic bundle requires isolated test-only construction and an injected encoder")
    if not synthetic and allow_synthetic_test_fixture:
        raise RuntimeArtifactError("test fixture mode cannot be used to authorize a production-provenance bundle")

    pm: dict[str, Any] | None = None
    patch_receipt = None
    patch_root: Path | None = None
    localization_reason = "not_configured"
    pair_compatible = False
    if patchcore_root is not None:
        try:
            patch_root = Path(patchcore_root).resolve(strict=True)
            pm = _manifest(patch_root)
            if pm.get("schema_version") != PATCHCORE_SCHEMA:
                raise RuntimeArtifactError("unsupported generic Raw PatchCore schema")
            pair_receipt = verify_bundle_pair(exact, patch_root)
            if pair_receipt.get("status") != "passed":
                raise RuntimeArtifactError("generic artifact pair is incompatible")
        except Exception as exc:
            # Localization is an optional sidecar; never poison a valid core.
            patch_root, pm = None, None
            localization_reason = "optional_localization_unavailable:" + type(exc).__name__
        else:
            patch_receipt = pair_receipt
            pair_compatible = True
            localization_reason = None

    if not synthetic:
        # This flag is supplied only by ModelActivationService after its exact
        # model/version and both manifest hashes have passed the trusted policy.
        # It does not alter the bundle's deployment_authorized field.
        deployment_authorized = False
        if test_encoder is not None and not trusted_activation:
            raise RuntimeArtifactError("real-provenance runtime requires exact-version activation policy")
    else:
        deployment_authorized = False
        cfg = getattr(test_encoder, "config", None)
        if (getattr(cfg, "model_name", None), getattr(cfg, "model_revision", None)) != (
            em.get("encoder", {}).get("model_name"), em.get("encoder", {}).get("model_revision")
        ):
            raise RuntimeArtifactError("injected synthetic encoder identity differs from the bundle provenance")
        if tuple(getattr(cfg, "image_size", ())) != (256, 256) or not callable(getattr(test_encoder, "forward", None)):
            raise RuntimeArtifactError("injected synthetic encoder must expose the 256px decision interface")
        if pair_compatible and not callable(getattr(test_encoder, "forward_intermediate_at_size", None)):
            raise RuntimeArtifactError("paired localization runtime requires the shared intermediate-feature interface")

    categories = tuple(em["categories"])
    mapping = dict(em["category_mapping"])
    mode = em["classifier_mode"]
    encoder = dict(em.get("encoder", {}))
    dataset = dict(em.get("dataset", {}))
    context = RuntimeArtifactContext(
        schema=EXACT_SCHEMA,
        localization_schema=PATCHCORE_SCHEMA if pair_compatible else None,
        bundle_identity=exact_receipt["manifest_sha256"],
        categories=categories,
        category_mapping=mapping,
        classifier_mode=mode,
        classifier_representation=(f"logistic_regression_v{em.get('classifier_serialization_version')}" if mode != "single_category" else None),
        encoder_identity=encoder,
        encoder_provenance=str(em.get("encoder_provenance", "unknown")),
        dataset_identity=dataset,
        decision_preprocessing=dict(em.get("decision_profile", {})),
        localization_preprocessing=dict(pm.get("localization_profile", {})) if pair_compatible and pm else None,
        feature_dimension=_generic_feature_dimension(exact, categories[0]),
        feature_bank_references={category: f"exact_knn/{category}/feature_bank.pt" for category in categories},
        coreset_references={category: pm["category_results"][category]["coreset_path"] for category in categories} if pair_compatible and pm else {},
        image_threshold_reference="image_thresholds.json",
        pixel_threshold_reference=pm.get("threshold_file") if pair_compatible and pm else None,
        verification_receipt={"exact_knn": exact_receipt, "pair": patch_receipt},
        integrity_verified=True,
        pair_compatible=pair_compatible,
        runtime_supported=mode in {"single_category", "binary_logistic_regression", "multiclass_logistic_regression"},
        deployment_authorized=deployment_authorized,
        localization_ready=pair_compatible,
        localization_reason=localization_reason,
    )
    if not context.runtime_supported:
        raise RuntimeArtifactError("classifier mode is not supported by this runtime")
    if synthetic and test_encoder is None:
        raise RuntimeArtifactError("synthetic fixture cannot be loaded by a regular model encoder")
    return context, {"exact_root": exact, "patchcore_root": patch_root, "exact_manifest": em,
                     "patchcore_manifest": pm, "exact_receipt": exact_receipt,
                     "patchcore_receipt": patch_receipt, "encoder": test_encoder}, pm


def _generic_feature_dimension(root: Path, category: str) -> int:
    from .artifact_bundles import _relative_file
    rel = f"exact_knn/{category}/feature_bank.pt"
    payload = torch.load(_relative_file(root, rel), map_location="cpu", weights_only=True)
    features = payload.get("features") if isinstance(payload, dict) else None
    if not isinstance(features, torch.Tensor) or features.ndim != 2:
        raise RuntimeArtifactError("verified feature-bank dimension is unavailable")
    return int(features.shape[1])


def load_runtime_artifact_context(
    exact_root: str | Path,
    patchcore_root: str | Path | None = None,
    *,
    test_encoder: Any | None = None,
    allow_synthetic_test_fixture: bool = False,
) -> RuntimeArtifactContext:
    """Verify generic schemas and return a typed non-deployment context.

    Frozen named profiles continue to load through the existing frozen
    verifiers and application service. This generic function refuses to
    reinterpret a frozen or unknown manifest as a generic artifact.
    """
    exact = Path(exact_root).resolve(strict=True)
    if (exact / "artifact_manifest.json").is_file():
        return _load_frozen_runtime_context(exact, patchcore_root)
    context, _, _ = _load_generic_pair(
        exact_root, patchcore_root, test_encoder=test_encoder,
        allow_synthetic_test_fixture=allow_synthetic_test_fixture,
    )
    return context


def _load_frozen_runtime_context(exact: Path, patchcore_root: str | Path | None) -> RuntimeArtifactContext:
    """Dispatch the named Upgrade 1 candidate through its strict verifiers."""
    from scripts.verify_production_artifacts import verify_artifact_dir

    try:
        receipt = verify_artifact_dir(exact, full=True, expected_manifest_sha256=FROZEN_EXACT_SHA256)
    except Exception as exc:
        raise RuntimeArtifactError("named frozen Exact-kNN candidate verification failed") from exc
    if receipt.get("manifest_sha256") != FROZEN_EXACT_SHA256 or receipt.get("verified_files") != 43:
        raise RuntimeArtifactError("frozen Exact-kNN identity is not the approved named candidate")
    try:
        raw = json.loads((exact / "artifact_manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeArtifactError("frozen Exact-kNN manifest is unreadable") from exc
    mapping = raw.get("category_mapping")
    categories = tuple(name for name, _ in sorted(mapping.items(), key=lambda item: item[1]))
    patch_manifest = None
    patch_ok = False
    localization_reason = "optional_localization_not_configured"
    if patchcore_root is not None:
        from scripts.build_patchcore_localization_artifacts import verify_bundle
        try:
            # Localization is an optional sidecar: missing paths and all
            # verification errors degrade localization without invalidating
            # the already verified Exact-kNN runtime.
            patch = Path(patchcore_root).resolve(strict=True)
            patch_receipt = verify_bundle(patch, require_complete=True)
            patch_manifest = _manifest(patch)
        except Exception:
            localization_reason = "optional_localization_verification_failed"
        else:
            patch_categories = tuple(patch_manifest.get("categories", ()))
            patch_hash = patch_receipt.get("manifest_sha256")
            # Authorization is bound to the reviewed manifest digest and
            # verified contents/profile, never to the outer mount directory
            # name (which differs in production Compose).
            if (patch_hash == FROZEN_PATCHCORE_SHA256
                    and patch_categories == categories):
                patch_ok = True
                localization_reason = None
            else:
                localization_reason = "optional_localization_profile_not_approved"
    return RuntimeArtifactContext(
        schema="production-candidate-v1",
        localization_schema="inspectra-raw-patchcore-localization-v1" if patch_ok else None,
        bundle_identity=FROZEN_EXACT_SHA256,
        categories=categories,
        category_mapping=dict(mapping),
        classifier_mode="legacy_multiclass_logistic_regression",
        classifier_representation="frozen_upgrade1_multiclass",
        encoder_identity=dict(raw.get("encoder", {})),
        encoder_provenance="approved_frozen_dinov2",
        dataset_identity={"identity": "named_frozen_upgrade1_candidate", "historical_source_provenance": "as recorded in manifest"},
        decision_preprocessing={"image_size": raw.get("encoder", {}).get("image_size"), "method": "frozen_exact_knn"},
        localization_preprocessing=dict(patch_manifest.get("preprocessing", {})) if patch_ok and patch_manifest else None,
        feature_dimension=int(raw.get("encoder", {}).get("embedding_dimension", 0)),
        feature_bank_references={category: f"feature_banks/{category}/feature_bank.pt" for category in categories},
        coreset_references={category: str(patch_manifest.get("category_results", {}).get(category, {}).get("coreset_path")) for category in categories} if patch_ok and patch_manifest else {},
        image_threshold_reference="thresholds/exact_first/image_thresholds.json",
        pixel_threshold_reference="pixel_thresholds.json" if patch_ok else None,
        verification_receipt={"exact_knn": receipt, "patchcore": patch_receipt if patch_ok else None},
        integrity_verified=True,
        pair_compatible=patch_ok,
        runtime_supported=True,
        deployment_authorized=True,
        localization_ready=patch_ok,
        localization_reason=localization_reason,
    )


class GenericBundleAIRuntime:
    """Isolated generic runtime using verified bundle data and injected encoder.

    This class is intentionally not wired to FastAPI or application settings.
    Synthetic test bundles require explicit test-only construction and an
    injected deterministic encoder; generic production deployment is denied.
    """

    def __init__(self, exact_root: str | Path, patchcore_root: str | Path | None = None,
                 *, encoder: Any, test_only: bool = False, trusted_context_provider: Any | None = None,
                 max_cached_categories: int = 1, evaluation_only: bool = False,
                 trusted_activation: bool = False):
        if max_cached_categories != 1:
            raise ValueError("runtime supports a one-category cache only")
        if type(evaluation_only) is not bool or type(trusted_activation) is not bool or (evaluation_only and test_only) or (trusted_activation and (test_only or evaluation_only)):
            raise ValueError("evaluation and exact-version activation are separate runtime modes")
        self.context, loaded, _ = _load_generic_pair(
            exact_root, patchcore_root, test_encoder=encoder if (test_only or trusted_activation) else None,
            allow_synthetic_test_fixture=test_only,
            trusted_activation=trusted_activation,
        )
        if not self.context.deployment_authorized and not (test_only or evaluation_only or trusted_activation):
            raise RuntimeArtifactError("generic artifacts are not authorized for the regular production runtime")
        self.exact_root: Path = loaded["exact_root"]
        self.patchcore_root: Path | None = loaded["patchcore_root"]
        self.manifest: dict[str, Any] = loaded["exact_manifest"]
        self.patch_manifest: dict[str, Any] | None = loaded["patchcore_manifest"]
        self.encoder = encoder
        self.test_only = test_only
        self.evaluation_only = evaluation_only
        self.trusted_activation = trusted_activation
        self.trusted_context_provider = trusted_context_provider
        self._bank_category: str | None = None
        self._bank: torch.Tensor | None = None
        self._patch_category: str | None = None
        self._patch_detector: Any | None = None
        self._closed = False
        self._load_static_classifier_state()

    def _load_static_classifier_state(self) -> None:
        from .artifact_bundles import _relative_file, _json
        root = self.exact_root
        calibration_file = root / "routing_calibration.json"
        self.calibration = _json(self._verified_static_file("routing_calibration.json")) if calibration_file.is_file() else {}
        self.image_thresholds = _json(self._verified_static_file("image_thresholds.json"))
        self.pixel_thresholds = _json(self._verified_static_file("pixel_thresholds.json"))
        if self.image_thresholds.get("threshold_type") != "image_level":
            raise RuntimeArtifactError("Exact-kNN image thresholds must be marked image_level")
        if self.pixel_thresholds.get("threshold_type") != "pixel_level":
            raise RuntimeArtifactError("Exact-kNN pixel thresholds must be marked pixel_level")
        mode = self.context.classifier_mode
        if mode == "single_category":
            self.classifier = None
            self.reference = None
        else:
            self.classifier = torch.load(self._verified_static_file("classifier/classifier.pt"), map_location="cpu", weights_only=True)
            self.reference = torch.load(self._verified_static_file("global_embeddings.pt"), map_location="cpu", weights_only=True)
            if not isinstance(self.classifier, dict):
                raise RuntimeArtifactError("classifier payload is malformed")
            weights, bias = self.classifier.get("weights"), self.classifier.get("bias")
            if not isinstance(weights, torch.Tensor) or weights.ndim != 2 or not isinstance(bias, torch.Tensor):
                raise RuntimeArtifactError("classifier tensor contract is invalid")
            if mode == "binary_logistic_regression" and (self.classifier.get("representation_version") != 2 or weights.shape[0] != 1):
                raise RuntimeArtifactError("binary classifier representation v2 is required")
            if weights.shape[1] <= 0 or not torch.isfinite(weights).all() or not torch.isfinite(bias).all():
                raise RuntimeArtifactError("classifier weights are invalid")
            if not isinstance(self.reference, dict):
                raise RuntimeArtifactError("classifier reference payload is malformed")
            if isinstance(self.reference.get("train"), dict) and "embeddings" in self.reference["train"]:
                self.reference = self.reference["train"]
            if not isinstance(self.reference.get("embeddings"), torch.Tensor):
                self.reference = None
        revision = self.context.encoder_identity.get("model_revision")
        if not self.test_only and revision != FROZEN_DINO_REVISION:
            raise RuntimeArtifactError("runtime encoder revision is incompatible with the verified manifest")

    def _verified_static_file(self, relative: str) -> Path:
        from .artifact_bundles import _relative_file, _sha256
        path = _relative_file(self.exact_root, relative)
        declared = self.manifest.get("files", {}).get(relative)
        if not declared or path.stat().st_size != declared.get("size_bytes") or _sha256(path) != declared.get("sha256"):
            raise RuntimeArtifactError("static runtime artifact changed after initial verification")
        return path

    @property
    def ready(self) -> bool:
        return not self._closed and self.context.integrity_verified and self.context.runtime_supported

    @property
    def categories(self) -> tuple[str, ...]:
        return self.context.categories

    def status(self) -> dict[str, Any]:
        return {"integrity_verified": self.context.integrity_verified,
                "pair_compatible": self.context.pair_compatible,
                "runtime_supported": self.context.runtime_supported,
                "deployment_authorized": self.context.deployment_authorized,
                "ready": self.ready, "categories": list(self.categories),
                "localization_ready": self.context.localization_ready,
                "localization_reason": self.context.localization_reason,
                "evaluation_only": self.evaluation_only,
                "trusted_activation": self.trusted_activation,
                "cached_bank_category": self._bank_category,
                "cached_patchcore_category": self._patch_category}

    def _load_bank(self, category: str) -> torch.Tensor:
        if category not in self.context.category_mapping:
            raise RuntimeArtifactError("category is not in the verified category mapping")
        if self._bank_category == category and self._bank is not None:
            return self._bank
        from .artifact_bundles import _relative_file, _sha256
        self._bank = None
        self._bank_category = None
        rel = f"exact_knn/{category}/feature_bank.pt"
        path = _relative_file(self.exact_root, rel)
        declared = self.manifest["files"].get(rel)
        if not declared or path.stat().st_size != declared["size_bytes"] or _sha256(path) != declared["sha256"]:
            raise RuntimeArtifactError("category feature bank changed after initial verification")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        bank = payload.get("features") if isinstance(payload, dict) else None
        if not isinstance(bank, torch.Tensor) or bank.dtype != torch.float32 or bank.ndim != 2 or bank.shape[0] == 0 or not torch.isfinite(bank).all():
            raise RuntimeArtifactError("category feature bank is malformed")
        self._bank_category, self._bank = category, bank
        return bank

    def infer(self, image_path: str | Path) -> dict[str, Any]:
        if not self.ready:
            raise RuntimeArtifactError("runtime is not ready")
        image_size = tuple(self.context.decision_preprocessing.get("image_size", (256, 256)))
        config = DINOv2Config(image_size=image_size)
        images = self._preprocess_original(image_path, image_size, config)
        features = self.encoder.forward(images)
        mode = self.context.classifier_mode
        if mode == "single_category":
            assignment = self.trusted_context_provider() if self.trusted_context_provider is not None else None
            if assignment is None or getattr(assignment, "trusted", False) is not True:
                return {"status": "unknown_product_category", "category": None, "assigned_category": None,
                        "confidence": None, "routing_outcome": "trusted_context_required", "decision": None,
                        "decision_method": "exact_knn", "localization_status": "not_run"}
            assigned = getattr(assignment, "category", None)
            route = route_selected_category_inspection(self.context.category_mapping, assigned)
            if route.status != "selected_category_assigned":
                return {"status": "unknown_product_category", "category": None, "assigned_category": None,
                        "confidence": None, "routing_outcome": route.status, "decision": None,
                        "decision_method": "exact_knn", "localization_status": "not_run"}
            category, confidence = route.assigned_category, None
        else:
            logits, probs = predict_linear_classifier(self.classifier, features.global_embedding)
            idx = int(logits.argmax(dim=1).item())
            inverse = {i: c for c, i in self.context.category_mapping.items()}
            category = inverse.get(idx)
            confidence = float(probs.max(dim=1).values.item())
            if category is None:
                raise RuntimeArtifactError("classifier returned an unmapped class index")
            route_data = routing_decision(category, confidence, 0.0, self.calibration)
            if route_data["rejected"]:
                return {"status": "unknown_product_category", "category": None,
                        "predicted_category": category, "confidence": confidence,
                        "routing_outcome": "rejected", "rejection_reason": route_data["reason"],
                        "decision": None, "decision_method": "exact_knn", "localization_status": "not_run"}
        bank = self._load_bank(category)
        patches = features.patch_embeddings.reshape(-1, features.patch_embeddings.shape[-1])
        if patches.shape[1] != bank.shape[1]:
            raise RuntimeArtifactError("query and category bank feature dimensions differ")
        from .anomaly.knn import nearest_neighbor_scores
        from .anomaly.maps import make_anomaly_maps
        from .anomaly.thresholds import image_scores_from_patch_scores, classify_image_score
        patch_scores = nearest_neighbor_scores(patches, bank, k=1).reshape(1, -1)
        score = float(image_scores_from_patch_scores(patch_scores)[0].item())
        threshold_result = classify_image_score(category, score, self.image_thresholds)
        decision = threshold_result["label"]
        result: dict[str, Any] = {"status": "completed", "category": category,
            "predicted_category": category if mode != "single_category" else None,
            "assigned_category": category if mode == "single_category" else None,
            "category_selection_source": "trusted_context" if mode == "single_category" else "classifier",
            "confidence": confidence, "routing_outcome": "accepted", "decision": decision,
            "decision_method": "exact_knn", "exact_knn_score": score,
            "image_threshold": float(threshold_result["threshold"]),
            "artifact_manifest_identity": self.context.bundle_identity,
            "localization_method": "raw_patchcore", "localization_status": "not_run",
            "pixel_threshold": None, "raw_map": None}
        if decision != "DEFECT":
            return result
        if not self.context.localization_ready or self.patchcore_root is None or self.patch_manifest is None:
            result["localization_status"] = "unavailable"
            return result
        try:
            anomaly_map = self._localize(image_path, category)
            if anomaly_map.shape != (320, 320) or anomaly_map.size == 0 or anomaly_map.dtype.name != "float32" or not bool(torch.isfinite(torch.from_numpy(anomaly_map)).all()):
                raise RuntimeArtifactError("PatchCore output map is invalid")
            from .artifact_bundles import _json
            threshold_table = _json(self._verified_patchcore_file(self.patch_manifest["threshold_file"]))
            result.update(localization_status="success", raw_map=anomaly_map,
                          pixel_threshold=float(threshold_table["categories"][category]["threshold"]))
        except Exception as exc:
            result.update(localization_status="failed", localization_error=type(exc).__name__)
        return result

    def _localize(self, image_path: str | Path, category: str):
        from .artifact_bundles import _relative_file, _sha256
        from .anomaly.detectors import PatchCoreDetector
        from .anomaly.multi_layer import MultiLayerConfig
        if self._patch_category != category or self._patch_detector is None:
            entry = self.patch_manifest["category_results"].get(category)
            if not isinstance(entry, dict):
                raise RuntimeArtifactError("PatchCore category is unavailable")
            rel = entry["coreset_path"]
            path = _relative_file(self.patchcore_root, rel)
            declared = self.patch_manifest["files"].get(rel)
            if not declared or path.stat().st_size != declared["size_bytes"] or _sha256(path) != declared["sha256"]:
                raise RuntimeArtifactError("PatchCore coreset changed after initial verification")
            self._patch_detector = None
            self._patch_category = None
            detector = PatchCoreDetector(config=MultiLayerConfig(layers=(5, 8, 11), neighborhood_size=3), k=1)
            detector.load(path.parent)
            detector.validate_artifacts()
            if (detector.category != category or detector.coreset.dtype != torch.float32
                    or detector.coreset.ndim != 2 or detector.coreset.shape[0] == 0
                    or detector.coreset.shape[1] != 2304 or not bool(torch.isfinite(detector.coreset).all())
                    or detector.patch_grid != (23, 23) or detector.padded_size != (322, 322)
                    or detector.image_size != (320, 320) or detector.k != 1
                    or tuple(detector.config.layers) != (5, 8, 11)
                    or detector.config.neighborhood_size != 3):
                raise RuntimeArtifactError("loaded PatchCore tensors or geometry are incompatible")
            self._patch_detector = detector
            self._patch_category = category
        config = DINOv2Config(image_size=(320, 320), feature_layers=(5, 8, 11))
        image = self._preprocess_original(image_path, (320, 320), config)
        features = self.encoder.forward_intermediate_at_size(image, (5, 8, 11))
        result = self._patch_detector.predict(features)
        import numpy as np
        return np.asarray(result.anomaly_map, dtype=np.float32)

    @staticmethod
    def _preprocess_original(image_path: str | Path, size: tuple[int, int], config: DINOv2Config) -> torch.Tensor:
        """Independently resize the original image for the requested runtime path."""
        source_path = Path(image_path).resolve(strict=True)
        with tempfile.TemporaryDirectory(prefix="inspectra-runtime-input-") as temporary:
            root = Path(temporary)
            raw_root, processed_root = root / "raw", root / "processed"
            raw_root.mkdir()
            source = raw_root / ("source" + (source_path.suffix or ".img"))
            shutil.copyfile(source_path, source)
            processed = preprocess_image(source, raw_root, processed_root, image_size=size)
            return image_tensor(processed, config).unsqueeze(0)

    def _verified_patchcore_file(self, relative: str) -> Path:
        from .artifact_bundles import _relative_file, _sha256
        if self.patchcore_root is None or self.patch_manifest is None:
            raise RuntimeArtifactError("Raw PatchCore bundle is unavailable")
        path = _relative_file(self.patchcore_root, relative)
        declared = self.patch_manifest.get("files", {}).get(relative)
        if not declared or path.stat().st_size != declared.get("size_bytes") or _sha256(path) != declared.get("sha256"):
            raise RuntimeArtifactError("PatchCore artifact changed after initial verification")
        return path

    def close(self) -> None:
        self._bank = None
        self._bank_category = None
        self._patch_detector = None
        self._patch_category = None
        self._closed = True


class FrozenUpgrade1AIRuntime:
    """Strict named-profile adapter over the published Upgrade 1 service."""

    def __init__(self, exact_root: str | Path, patchcore_root: str | Path | None = None,
                 *, service_factory: Any | None = None):
        self.context = _load_frozen_runtime_context(Path(exact_root).resolve(strict=True), patchcore_root)
        if not self.context.integrity_verified or not self.context.deployment_authorized:
            raise RuntimeArtifactError("named frozen Upgrade 1 profile is not authorized")
        localizer = None
        if self.context.localization_ready and patchcore_root is not None:
            from backend.services.patchcore_localization_service import PatchCoreLocalizationService
            localizer = PatchCoreLocalizationService(
                patchcore_root, expected_manifest_sha256=FROZEN_PATCHCORE_SHA256
            )
        service_kwargs = {"localization_service": localizer}
        if service_factory is None:
            from backend.services.mvtec_pipeline_service import MVTECPipelineService
            service_factory = MVTECPipelineService
            service_kwargs["localization_requested"] = patchcore_root is not None
        self.service = service_factory(exact_root, **service_kwargs)
        if not self.service.initialize():
            self.service.close()
            raise RuntimeArtifactError("named frozen Upgrade 1 runtime failed initialization")

    @property
    def categories(self) -> tuple[str, ...]:
        return self.context.categories

    def status(self) -> dict[str, Any]:
        localization = self.service.localization_status()
        localization_ready = localization.get("ready") is True
        return {"ready": self.service.status().get("ready") is True,
                "deployment_authorized": True,
                "runtime_profile": self.context.schema,
                "categories": list(self.categories),
                "localization_ready": localization_ready,
                "localization_reason": None if localization_ready else "optional_localization_not_ready"}

    def infer(self, image_path: str | Path) -> dict[str, Any]:
        if self.service.status().get("ready") is not True:
            raise RuntimeArtifactError("frozen runtime is not ready")
        return self.service.predict(image_path)

    def close(self) -> None:
        self.service.close()


class ManifestDrivenAIRuntime:
    """Explicit schema dispatcher exposing the common internal inference API.

    This adapter is not wired into regular application configuration. Frozen
    Upgrade 1 remains the only production-authorized profile; generic artifacts
    require explicit isolated test construction until later deployment policy.
    """

    def __init__(self, exact_root: str | Path, patchcore_root: str | Path | None = None,
                 *, encoder: Any | None = None, test_only: bool = False,
                 trusted_context_provider: Any | None = None, evaluation_only: bool = False,
                 trusted_activation: bool = False):
        root = Path(exact_root).resolve(strict=True)
        if (root / "artifact_manifest.json").is_file():
            if test_only or encoder is not None:
                raise RuntimeArtifactError("generic activation encoder options are not accepted for frozen artifacts")
            self.delegate = FrozenUpgrade1AIRuntime(root, patchcore_root)
            self.profile = "frozen_upgrade1"
        else:
            if encoder is None:
                raise RuntimeArtifactError("generic runtime requires an injected verified encoder")
            self.delegate = GenericBundleAIRuntime(
                root, patchcore_root, encoder=encoder, test_only=test_only,
                trusted_context_provider=trusted_context_provider,
                evaluation_only=evaluation_only, trusted_activation=trusted_activation,
            )
            self.profile = ("generic_test_only" if test_only else "generic_evaluation_only" if evaluation_only
                            else "generic_exact_version_activation" if trusted_activation else "generic_unapproved")

    @property
    def categories(self) -> tuple[str, ...]:
        return self.delegate.categories

    def status(self) -> dict[str, Any]:
        return {**self.delegate.status(), "runtime_profile": self.profile}

    def infer(self, image_path: str | Path) -> dict[str, Any]:
        return self.delegate.infer(image_path)

    def close(self) -> None:
        self.delegate.close()
