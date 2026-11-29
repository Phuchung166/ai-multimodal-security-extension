"""Model-independent explanation and fusion explanation contracts."""
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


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


class BranchSummary(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    branch: str
    status: str
    classification: str | None = None
    score: float | None = Field(default=None, ge=0, le=100)
    score_type: str | None = None
    confidence: float | None = Field(default=None, ge=0, le=100)
    model_version: str | None = None
    explanation_status: ExplanationStatus = ExplanationStatus.NOT_AVAILABLE
    explanation_count: int = 0
    limitations: list[str] = Field(default_factory=list)


class CombinedIndicator(BaseModel):
    id: str
    branch: str
    name: str
    category: str | None = None
    severity: str | None = None
    source: str
    explanation_type: str
    evidence: list[str] = Field(default_factory=list)
    rule_points: int | None = Field(default=None, ge=0, le=100)
    recommendation: str | None = None


class FusionExplanation(BaseModel):
    status: ExplanationStatus = ExplanationStatus.NOT_AVAILABLE
    method: str = "EVIDENCE_AGGREGATION_ONLY"
    branches: dict[str, BranchSummary] = Field(default_factory=dict)
    combined_indicators: list[CombinedIndicator] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)


class OverallAssessment(BaseModel):
    status: str
    summary: str
    classification: str | None = None
    score: float | None = Field(default=None, ge=0, le=100)
    score_type: str | None = None
    calibrated: bool = False
    recommendations: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class BranchScore(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    branch: str
    score: float = Field(ge=0, le=100)
    score_type: str
    classification: str | None = None
    confidence: float | None = Field(default=None, ge=0, le=100)
    model_version: str | None = None


class FusionStrategyResult(BaseModel):
    score: float = Field(ge=0, le=100)
    score_type: str
    risk_level: str | None = None
    strategy: str
    validation_status: str
    validation_dataset: str | None = None
    calibration_method: str | None = None
    explanation: list[ExplanationItem] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
