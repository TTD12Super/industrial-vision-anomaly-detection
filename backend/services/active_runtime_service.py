"""Application-owned adapter over the verified Inspectra AI runtime."""

from __future__ import annotations

from pathlib import Path
from typing import Any


class ActiveRuntimeUnavailable(RuntimeError):
    """The configured model is not ready or is not authorized for the app."""


class ActiveRuntimeService:
    """Expose one validated runtime contract to API and persistence code.

    Production construction accepts only a deployment-authorized runtime.
    Isolated tests may inject an otherwise unauthorized runtime explicitly via
    ``allow_test_runtime``; ordinary settings cannot enable that path.
    """

    def __init__(self, runtime: Any, *, allow_test_runtime: bool = False) -> None:
        self.runtime = runtime
        self._allow_test_runtime = allow_test_runtime
        self._context = self._runtime_context(runtime)

    @classmethod
    def unavailable(cls, failure_code: str = "runtime_unavailable") -> "ActiveRuntimeService":
        instance = cls.__new__(cls)
        instance.runtime = None
        instance._allow_test_runtime = False
        instance._context = None
        instance._failure_code = failure_code
        return instance

    @staticmethod
    def _runtime_context(runtime: Any) -> Any | None:
        delegate = getattr(runtime, "delegate", runtime)
        return getattr(delegate, "context", None)

    def _current_context(self) -> Any | None:
        """Resolve activation-selected provenance dynamically when a proxy is used."""
        if self.runtime is None:
            return None
        context = getattr(self.runtime, "context", None)
        if context is not None:
            return context
        return self._context

    @property
    def categories(self) -> list[str]:
        context = self._current_context()
        if context is not None:
            return list(context.categories)
        return list(getattr(self.runtime, "categories", ()))

    def status(self) -> dict[str, Any]:
        if self.runtime is None:
            return {
                "status": "not_ready", "ready": False,
                "deployment_authorized": False, "integrity_verified": False,
                "pair_compatible": False, "runtime_supported": False,
                "categories": [], "category_count": 0,
                "failure_code": getattr(self, "_failure_code", "runtime_unavailable"),
            }
        try:
            status = dict(self.runtime.status())
        except Exception:
            status = {"ready": False}
        authorized = status.get("deployment_authorized") is True
        ready = status.get("ready") is True and (authorized or self._allow_test_runtime)
        context = self._current_context()
        if context is not None:
            localization_reason = context.localization_reason
            localization_configured = bool(context.localization_schema) or localization_reason not in {
                None, "not_configured", "optional_localization_not_configured",
            }
            status.update(
                integrity_verified=context.integrity_verified,
                pair_compatible=context.pair_compatible,
                runtime_supported=context.runtime_supported,
                deployment_authorized=context.deployment_authorized,
                classifier_mode=context.classifier_mode,
                model_id=context.bundle_identity,
                dataset_id=self._dataset_id(context),
                category_count=len(context.categories),
                categories=list(context.categories),
                localization_configured=localization_configured,
            )
            if not context.deployment_authorized and self._allow_test_runtime:
                ready = status.get("ready") is True
        status["ready"] = ready
        status["status"] = "ready" if ready else "not_ready"
        return status

    @staticmethod
    def _dataset_id(context: Any) -> str | None:
        identity = getattr(context, "dataset_identity", {})
        value = identity.get("dataset_id") or identity.get("dataset_identifier") or identity.get("identifier") or identity.get("id")
        return value if isinstance(value, str) and value else None

    def initialize(self) -> bool:
        initialize = getattr(self.runtime, "initialize", None)
        if callable(initialize):
            initialize()
        return self.status().get("ready") is True

    def close(self) -> None:
        if self.runtime is None:
            return
        close = getattr(self.runtime, "close", None)
        if callable(close):
            close()

    def localization_status(self) -> dict[str, Any]:
        status = self.status()
        context = self._current_context()
        configured = bool(status.get("localization_configured", context and context.localization_schema))
        return {
            "enabled": configured,
            "ready": status.get("localization_ready") is True,
            "status": "ready" if status.get("localization_ready") is True else "not_ready",
            "artifact_manifest_sha256": self._localization_manifest_id(context),
            "configured": configured,
            "pair_compatible": bool(context and context.pair_compatible),
            "reason": status.get("localization_reason"),
        }

    @staticmethod
    def _localization_manifest_id(context: Any | None) -> str | None:
        if context is None:
            return None
        receipt = context.verification_receipt or {}
        for key in ("patchcore", "patchcore_bundle", "pair"):
            value = receipt.get(key)
            if isinstance(value, dict):
                digest = value.get("manifest_sha256")
                if not isinstance(digest, str):
                    digest = value.get("patchcore_manifest_sha256")
                if isinstance(digest, str) and len(digest) == 64:
                    return digest
        return None

    def predict(self, image_path: str | Path) -> dict[str, Any]:
        status = self.status()
        if not status.get("ready"):
            raise ActiveRuntimeUnavailable("active inference runtime is unavailable")
        infer = getattr(self.runtime, "infer", None)
        try:
            if callable(infer):
                result = infer(image_path)
            else:
                predict = getattr(self.runtime, "predict", None)
                if not callable(predict):
                    raise ActiveRuntimeUnavailable("active inference interface is unavailable")
                result = predict(image_path)
        except ActiveRuntimeUnavailable:
            raise
        except Exception as exc:
            # Runtime internals may contain private paths or implementation
            # details. Keep diagnostics in logs and the HTTP error generic.
            raise ActiveRuntimeUnavailable("active inference failed") from exc
        if not isinstance(result, dict):
            raise ActiveRuntimeUnavailable("active inference returned an invalid result")
        normalized = self._normalize_result(result)
        normalized["provenance"] = self.provenance(normalized)
        return normalized

    def provenance(self, inference: dict[str, Any]) -> dict[str, Any]:
        context = self._current_context()
        if context is None:
            provenance = getattr(self.runtime, "provenance", None)
            return provenance(inference) if callable(provenance) else {}
        dataset = context.dataset_identity or {}
        fingerprint = dataset.get("content_fingerprint") or dataset.get("dataset_fingerprint")
        scope = dataset.get("fingerprint_scope") or dataset.get("content_fingerprint_scope")
        if not isinstance(fingerprint, str):
            fingerprint = None
        if not isinstance(scope, str):
            scope = None
        localization = inference.get("localization")
        localization_used = (
            localization.get("artifact_bundle_id") or localization.get("artifact_manifest_sha256")
            if isinstance(localization, dict) and localization.get("status") == "success"
            else None
        )
        return {
            "dataset_id": self._dataset_id(context),
            "dataset_fingerprint": fingerprint,
            "dataset_fingerprint_scope": scope,
            "model_id": context.bundle_identity,
            "classifier_mode": context.classifier_mode,
            "category_source": inference.get("category_source") or (
                "classifier" if context.classifier_mode != "single_category" else None
            ),
            "decision_manifest_sha256": context.bundle_identity,
            "localization_manifest_sha256": localization_used,
            "configured_localization_manifest_sha256": self._localization_manifest_id(context),
            "localization_pair_compatible": context.pair_compatible,
        }

    def _normalize_result(self, result: dict[str, Any]) -> dict[str, Any]:
        """Adapt Task 2.6 generic outputs while preserving frozen legacy output."""
        if not any(key in result for key in (
            "exact_knn_score", "raw_map", "routing_outcome", "localization_status",
            "category_selection_source",
        )):
            return result
        if result.get("status") == "unknown_product_category":
            return {
                "status": "unknown_product_category",
                "predicted_category": result.get("predicted_category"),
                "assigned_category": result.get("assigned_category"),
                "classification_confidence": result.get("confidence"),
                "category_source": result.get("category_selection_source"),
                "reason": result.get("rejection_reason") or result.get("routing_outcome") or "category_rejected",
                "decision_method": "exact_knn",
            }
        localizer = {
            "method": "raw_patchcore",
            "status": result.get("localization_status", "not_run"),
            "anomaly_map": result.get("raw_map"),
            "pixel_threshold": result.get("pixel_threshold"),
            "image_size": 320,
            "artifact_manifest_sha256": (
                self._localization_manifest_id(self._current_context())
                if result.get("localization_status") == "success" else None
            ),
        }
        return {
            "status": "completed",
            "category": result.get("category"),
            "predicted_category": result.get("predicted_category"),
            "assigned_category": result.get("assigned_category"),
            "classification_confidence": result.get("confidence"),
            "category_source": result.get("category_selection_source"),
            "decision": result.get("decision"),
            "decision_method": result.get("decision_method"),
            "anomaly_score": result.get("exact_knn_score"),
            "threshold": result.get("image_threshold"),
            "localization": localizer,
        }
