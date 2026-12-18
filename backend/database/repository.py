"""Detection history repository over the ``detections`` collection.

Only metadata/paths/URLs are stored — never image binaries (no GridFS).
Routes and services must use this class; no MongoDB queries elsewhere.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)

ASCENDING = 1
DESCENDING = -1

INDEXES = [
    ("prediction_id", ASCENDING, {"unique": True}),
    ("created_at", DESCENDING, {}),
    ("category", ASCENDING, {}),
    ("anomaly_score", ASCENDING, {}),
    ("dataset_id", ASCENDING, {}),
    ("model_id", ASCENDING, {}),
]

PUBLIC_FIELDS = (
    "prediction_id",
    "category",
    "anomaly_score",
    "processing_time_ms",
    "classification_confidence",
    "decision",
    "decision_method",
    "threshold",
    "localization",
    "predicted_category",
    "assigned_category",
    "category_source",
    "dataset_id",
    "dataset_fingerprint",
    "dataset_fingerprint_scope",
    "model_id",
    "classifier_mode",
    "decision_manifest_sha256",
    "localization_manifest_sha256",
    "configured_localization_manifest_sha256",
    "localization_pair_compatible",
    "created_at",
    "result",
)


def ensure_indexes(collection: Any) -> None:
    """Create history indexes (idempotent; safe to call at startup)."""
    for field, direction, options in INDEXES:
        collection.create_index([(field, direction)], **options)
    logger.info("Ensured %d indexes on the detections collection.", len(INDEXES))


def serialize_detection(document: dict[str, Any] | None) -> dict[str, Any] | None:
    """Convert a Mongo document to the public API shape (no ``_id``/paths)."""
    if document is None:
        return None
    created = document.get("created_at")
    if isinstance(created, datetime):
        created_at = created.isoformat().replace("+00:00", "Z")
    else:
        created_at = str(created)
    localization = document.get("localization")
    if isinstance(localization, dict):
        localization = {
            key: localization[key]
            for key in (
                "method", "status", "pixel_threshold", "image_size",
                "duration_ms", "artifact_bundle_id", "failure_code",
            )
            if key in localization
        }
    else:
        localization = None
    return {
        "prediction_id": document.get("prediction_id"),
        "category": document.get("category"),
        "anomaly_score": document.get("anomaly_score"),
        "processing_time_ms": document.get("processing_time_ms"),
        "classification_confidence": document.get("classification_confidence"),
        "decision": document.get("decision"),
        "decision_method": document.get("decision_method"),
        "threshold": document.get("threshold"),
        "localization": localization,
        "created_at": created_at,
        "result": document.get("result") or {},
        **{
            key: document[key]
            for key in (
                "predicted_category", "assigned_category", "category_source",
                "dataset_id", "dataset_fingerprint", "dataset_fingerprint_scope",
                "model_id", "classifier_mode", "decision_manifest_sha256",
                "localization_manifest_sha256", "configured_localization_manifest_sha256",
                "localization_pair_compatible",
            )
            if key in document and isinstance(document[key], (str, bool))
        },
    }


class DetectionRepository:
    """CRUD + filtered, sorted, paginated history queries."""

    def __init__(self, collection: Any) -> None:
        self.collection = collection

    def create_detection(self, document: dict[str, Any]) -> dict[str, Any]:
        result = self.collection.insert_one(dict(document))
        logger.info("Saved detection %s.", document.get("prediction_id"))
        stored = self.collection.find_one({"_id": result.inserted_id})
        return stored if stored is not None else dict(document)

    def get_detection(self, prediction_id: str) -> dict[str, Any] | None:
        return self.collection.find_one({"prediction_id": prediction_id})

    def exists(self, prediction_id: str) -> bool:
        return self.collection.find_one({"prediction_id": prediction_id}) is not None

    def _build_filter(
        self,
        category: str | None,
        min_score: float | None,
        max_score: float | None,
        dataset_id: str | None = None,
        model_id: str | None = None,
    ) -> dict[str, Any]:
        query: dict[str, Any] = {}
        if category is not None and category.strip():
            # Anchor the case-insensitive match so filters retain exact category
            # semantics. Escape user text to prevent regex metacharacters from
            # changing the Mongo query.
            query["category"] = {"$regex": f"^{re.escape(category.strip())}$", "$options": "i"}
        if dataset_id is not None:
            query["dataset_id"] = dataset_id
        if model_id is not None:
            query["model_id"] = model_id
        if min_score is not None or max_score is not None:
            score_range: dict[str, Any] = {}
            if min_score is not None:
                score_range["$gte"] = min_score
            if max_score is not None:
                score_range["$lte"] = max_score
            query["anomaly_score"] = score_range
        return query

    def count_detections(
        self,
        category: str | None = None,
        min_score: float | None = None,
        max_score: float | None = None,
        dataset_id: str | None = None,
        model_id: str | None = None,
    ) -> int:
        return self.collection.count_documents(
            self._build_filter(category, min_score, max_score, dataset_id, model_id)
        )

    def list_detections(
        self,
        category: str | None = None,
        min_score: float | None = None,
        max_score: float | None = None,
        page: int = 1,
        page_size: int = 20,
        sort_order: str = "desc",
        dataset_id: str | None = None,
        model_id: str | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """Newest-first page plus total count (``skip``/``limit`` in MongoDB)."""
        if page < 1:
            raise ValueError("page must be >= 1.")
        if page_size < 1:
            raise ValueError("page_size must be >= 1.")
        direction = DESCENDING if sort_order == "desc" else ASCENDING
        query = self._build_filter(category, min_score, max_score, dataset_id, model_id)
        total = self.collection.count_documents(query)
        cursor = (
            self.collection.find(query)
            .sort([("created_at", direction)])
            .skip((page - 1) * page_size)
            .limit(page_size)
        )
        return list(cursor), total

    def delete_detection(self, prediction_id: str) -> bool:
        result = self.collection.delete_one({"prediction_id": prediction_id})
        if result.deleted_count:
            logger.info("Deleted detection %s.", prediction_id)
        return bool(result.deleted_count)
