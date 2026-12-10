"""Model-independent explanation and fusion explanation contracts."""
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class ExplanationStatus(StrEnum):
    AVAILABLE = "AVAILABLE"
    PARTIAL = "PARTIAL"
    NOT_AVAILABLE = "NOT_AVAILABLE"
    MODEL_NOT_CONFIGURED = "MODEL_NOT_CONFIGURED"
    ERROR = "ERROR"


class ExplanationItem(BaseModel):
    id: str
    name: str
    category: str | None = None
    severity: str | None = None
    evidence: list[str] = Field(default_factory=list)
    source: str
    explanation_type: str
    feature_value: str | float | int | bool | None = None
    contribution: float | None = None
    contribution_scale: str | None = None
    rule_points: int | None = Field(default=None, ge=0, le=100)
    recommendation: str | None = None
    scope: str | None = None
    timestamp_seconds: float | None = Field(default=None, ge=0)


class ExplanationBundle(BaseModel):
    status: ExplanationStatus = ExplanationStatus.NOT_AVAILABLE
    method: str | None = None
    items: list[ExplanationItem] = Field(default_factory=list)
    message: str | None = None
    limitations: list[str] = Field(default_factory=list)
