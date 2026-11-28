"""Public schemas for automatic classification and anomaly detection.

New-pipeline detections include the calibrated decision and classifier
confidence. Legacy history records remain readable with those fields absent.
Internal MongoDB IDs and filesystem paths are never exposed.
"""

from typing import Literal

from pydantic import BaseModel, Field


class DetectionLinks(BaseModel):
    input_url: str = Field(description="URL of the stored input image (PNG).")
    heatmap_url: str = Field(description="URL of the anomaly heatmap (PNG).")
    overlay_url: str = Field(description="URL of the heatmap overlay (PNG).")


class DetectionResponse(BaseModel):
    status: Literal["completed"] = "completed"
    prediction_id: str = Field(description="Unique ID of this detection.")
    category: str = Field(description="Category identified by the classifier.")
    classification_confidence: float | None = None
    decision: Literal["GOOD", "DEFECT"] | None = None
    threshold: float | None = None
    anomaly_score: float = Field(
        description="Continuous anomaly score (max patch distance). Higher = more anomalous."
    )
    processing_time_ms: int = Field(description="End-to-end request processing time.")
    result: DetectionLinks


class UnknownDetectionResponse(BaseModel):
    status: Literal["unknown_product_category"]
    prediction_id: None = None
    predicted_category: str | None = None
    classification_confidence: float | None = None
    reason: str
    processing_time_ms: int


class DetectionSummary(BaseModel):
    prediction_id: str
    category: str
    anomaly_score: float
    processing_time_ms: int
    classification_confidence: float | None = None
    decision: Literal["GOOD", "DEFECT"] | None = None
    threshold: float | None = None
    created_at: str = Field(description="ISO-8601 creation timestamp (UTC).")
    result: DetectionLinks


class DetectionDetail(DetectionSummary):
    """Detail view (same public fields as the summary; paths stay internal)."""


class DetectionListResponse(BaseModel):
    items: list[DetectionSummary]
    total: int = Field(description="Total matching detections.")
    page: int
    page_size: int


class DeleteDetectionResponse(BaseModel):
    message: str
    prediction_id: str
