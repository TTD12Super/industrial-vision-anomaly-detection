"""Common (non-detection) response schemas."""

from typing import Literal

from pydantic import BaseModel, Field


class LocalizationHealth(BaseModel):
    method: Literal["legacy_exact_knn", "raw_patchcore"]
    status: Literal["legacy", "disabled", "ready", "not_ready"]
    ready: bool
    artifact_bundle_id: str | None = None
    degradation_reason: str | None = None
    configured: bool | None = None
    pair_compatible: bool | None = None


class AIHealth(BaseModel):
    status: str
    ready: bool
    message: str
    categories: list[str] = Field(default_factory=list)
    localization: LocalizationHealth | None = None
    integrity_verified: bool | None = None
    pair_compatible: bool | None = None
    deployment_authorized: bool | None = None
    runtime_profile: str | None = None
    classifier_mode: str | None = None
    model_id: str | None = None
    dataset_id: str | None = None
    category_count: int | None = None
    active_model_version: dict[str, str] | None = None


class HealthResponse(BaseModel):
    status: str
    service: str
    database: str
    ai: AIHealth
    upload_max_bytes: int | None = None
    admin_access_mode: str = "local"
    management_enabled: bool = False
    deployment_mode: str = "trusted_local"


class CategoriesResponse(BaseModel):
    categories: list[str]
