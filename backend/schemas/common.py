"""Common (non-detection) response schemas."""

from pydantic import BaseModel, Field


class AIHealth(BaseModel):
    status: str
    ready: bool
    message: str
    categories: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    service: str
    database: str
    ai: AIHealth


class CategoriesResponse(BaseModel):
    categories: list[str]
