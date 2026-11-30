"""Stable, model-agnostic result contracts shared by pipelines and fusion."""
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class PipelineStatus(StrEnum):
    COMPLETED = "COMPLETED"
    NO_DATA = "NO_DATA"
    MODEL_NOT_CONFIGURED = "MODEL_NOT_CONFIGURED"
    MODEL_ERROR = "MODEL_ERROR"
    PROCESSING = "PROCESSING"
    PARTIAL = "PARTIAL"
    MOCK = "MOCK"
    CANCELLED = "CANCELLED"


class ScoreType(StrEnum):
    MODEL_SCORE_UNCALIBRATED = "MODEL_SCORE_UNCALIBRATED"
    CALIBRATED_RISK_SCORE = "CALIBRATED_RISK_SCORE"
    CALIBRATED_PROBABILITY = "CALIBRATED_PROBABILITY"
    MOCK = "MOCK"
    HEURISTIC_POINTS = "HEURISTIC_POINTS"


class ModelInfo(BaseModel):
    configured: bool = False
    loaded: bool = False
    version: str = "not-configured"
    error: str | None = None
    model_details: list[dict[str, Any]] = Field(default_factory=list)


class ModelPrediction(BaseModel):
    """One model's output inside a configured multi-model branch."""

    model_name: str
    status: PipelineStatus
    classification: str | None = None
    score: float | None = Field(default=None, ge=0, le=100)
    score_type: ScoreType | None = None
    confidence: float | None = Field(default=None, ge=0, le=100)
    model_version: str = ""
    processing_time_ms: float | None = None
    error: str | None = None


class NormalizedPrediction(BaseModel):
    status: PipelineStatus
    classification: str | None = None
    score: float | None = Field(default=None, ge=0, le=100)
    score_type: ScoreType | None = None
    confidence: float | None = Field(default=None, ge=0, le=100)
    processing_time_ms: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    explanation: list[dict[str, Any]] = Field(default_factory=list)
    explanation_method: str | None = None


class FusionBranch(BaseModel):
    status: PipelineStatus
    result: NormalizedPrediction | None = None
    error: str | None = None

