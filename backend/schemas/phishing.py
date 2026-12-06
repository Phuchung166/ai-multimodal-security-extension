"""
Pydantic schemas for the Phishing module
"""
import json
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from typing import Optional
from schemas.model import ModelPrediction, PipelineStatus, ScoreType
from schemas.explanations import ExplanationBundle, FusionExplanation, CombinedIndicator, OverallAssessment


# ── Request ─────────────────────────────────────────────────
class PhishingRequest(BaseModel):
    url: str = Field(min_length=1, max_length=4096)
    # Optional, transient URL used by the supplied model. The pipeline returns
    # only the origin and never stores this value.
    model_url: Optional[str] = Field(default=None, max_length=4096)
    content: str = Field(default="", max_length=20000)
    html_snapshot: str = Field(default="", max_length=1_000_000)
    dom: dict = Field(default_factory=dict)

    @field_validator("dom")
    @classmethod
    def bound_dom_payload(cls, value: dict) -> dict:
        if len(json.dumps(value, ensure_ascii=False, default=str).encode("utf-8")) > 60_000:
            raise ValueError("DOM feature payload exceeds the 60 KB limit.")
        return value


# ── Response ────────────────────────────────────────────────
class XAIFactor(BaseModel):
    name: str
    weight: float
    direction: str


class XAIResult(BaseModel):
    factors: list[XAIFactor]


class PhishingRiskIndicator(BaseModel):
    id: str
    category: str
    title: str
    description: str
    source: str
    severity: str
    points: int = Field(ge=0, le=100)
    evidence: list[str] = Field(default_factory=list)
    recommendation: str


class HeuristicAssessment(BaseModel):
    status: str = "HEURISTIC_ONLY"
    score: float = Field(ge=0, le=100)
    risk_level: str
    is_probability: bool = False
    provisional: bool = True
    method: str
    calculation: str = "min(100, sum of rule-indicator group points)"
    thresholds: dict[str, int]
    disclaimer: str
    recommendations: list[str] = Field(default_factory=list)
    public_url_feed_status: str = "NOT_CONFIGURED"
    public_url_feed_updated_at_utc: Optional[str] = None
    public_url_feed_match: bool = False
    public_url_feed_entries: int = Field(default=0, ge=0)


class PhishingSignal(BaseModel):
    id: str
    name: str
    desc: str
    severity: Optional[str] = None  # supplied by the adapter, when available
    score: float                # 0.0 – 1.0


class URLAnalysis(BaseModel):
    domain: str
    scanned_url: Optional[str] = None  # origin only; path, query, fragment and user-info are removed
    registered_domain: Optional[str] = None
    subdomains: str = ""
    tld: str = ""
    has_https: bool
    registered_days: Optional[int] = None
    redirect_count: Optional[int] = None
    is_ip_address: bool = False
    suspicious_tld: Optional[bool] = None
    url_length: int = 0
    domain_length: int = 0
    path_length: int = 0
    path_depth: int = 0
    query_parameter_count: int = 0
    dot_count: int = 0
    hyphen_count: int = 0
    special_character_count: int = 0
    digit_ratio: float = 0.0
    has_at_symbol: bool = False
    has_url_credentials: bool = False
    subdomain_count: int = 0
    is_shortener: bool = False
    has_unicode_or_punycode: bool = False
    contains_punycode: bool = False
    brand_match: dict = Field(default_factory=dict)
    meta_refresh_count: int = 0
    meta_refresh_target_domains: list[str] = Field(default_factory=list)


class PhishingResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    success: bool
    status: PipelineStatus = PipelineStatus.COMPLETED
    classification: Optional[str] = None
    confidence: Optional[float] = Field(default=None, ge=0, le=100)
    overall_score: Optional[float] = Field(default=None, ge=0, le=100)        # null when no model result exists
    model_prediction_score: Optional[float] = Field(default=None, ge=0, le=100)
    score_type: Optional[ScoreType] = None
    calibrated_risk_score: Optional[float] = Field(default=None, ge=0, le=100)
    final_risk_assessment: Optional[dict] = None
    url_score: Optional[float] = Field(default=None, ge=0, le=100)
    content_score: Optional[float] = Field(default=None, ge=0, le=100)
    behavior_score: Optional[float] = Field(default=None, ge=0, le=100)
    processing_time_ms: Optional[float] = None
    content_analysis: dict = Field(default_factory=dict)
    behavior_analysis: dict = Field(default_factory=dict)
    rule_indicators: list[PhishingRiskIndicator] = Field(default_factory=list)
    heuristic_analysis: Optional[HeuristicAssessment] = None
    model_explanation: ExplanationBundle = Field(default_factory=ExplanationBundle)
    model_predictions: list[ModelPrediction] = Field(default_factory=list)
    rule_explanation: ExplanationBundle = Field(default_factory=ExplanationBundle)
    signals_count: int
    signals: list[PhishingSignal]
    url_analysis: URLAnalysis
    xai: XAIResult
    model_version: str
    error: Optional[str] = None

    @model_validator(mode="after")
    def prevent_non_model_scores(self):
        if self.status != PipelineStatus.COMPLETED and any((
            self.overall_score is not None, self.model_prediction_score is not None,
            self.confidence is not None,
        )):
            raise ValueError("Phishing model scores require a COMPLETED model result.")
        return self


# ── Fusion ──────────────────────────────────────────────────
class FusionRequest(BaseModel):
    url: str = Field(min_length=1, max_length=4096)
    model_url: Optional[str] = Field(default=None, max_length=4096)
    media: list[dict] = Field(default_factory=list, max_length=10)
    detector_model: Optional[str] = Field(default=None, min_length=1, max_length=120)
    content: str = Field(default="", max_length=20000)
    html_snapshot: str = Field(default="", max_length=1_000_000)
    dom: dict = Field(default_factory=dict)


class FusionResponse(BaseModel):
    success: bool
    status: PipelineStatus = PipelineStatus.COMPLETED
    assessment_status: str = "UNAVAILABLE"
    fusion_score_available: bool = False
    fusion_strategy: str = "disabled"
    fusion_validation_status: str = "NOT_CONFIGURED"
    fusion_validation_dataset: Optional[str] = None
    fusion_calibration_method: Optional[str] = None
    score_type: Optional[ScoreType] = None
    combined_score: Optional[float] = Field(default=None, ge=0, le=100)
    deepfake_score: Optional[float] = Field(default=None, ge=0, le=100)
    phishing_score: Optional[float] = Field(default=None, ge=0, le=100)
    risk_level: Optional[str] = None  # absent unless both valid model outputs are fused
    overall_assessment: Optional[OverallAssessment] = None
    combined_indicators: list[CombinedIndicator] = Field(default_factory=list)
    missing_branches: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    explanation: FusionExplanation = Field(default_factory=FusionExplanation)
    recommendation: str
    deepfake: dict = Field(default_factory=dict)
    phishing: dict = Field(default_factory=dict)
    branches: dict = Field(default_factory=dict)
    media_relation: dict = Field(default_factory=dict)
    multimodal_fusion: dict = Field(default_factory=dict)
    processing_time_ms: Optional[float] = None

    @model_validator(mode="after")
    def enforce_validation_gated_fusion_score(self):
        calibrated_types = (ScoreType.CALIBRATED_RISK_SCORE, ScoreType.CALIBRATED_PROBABILITY)
        if self.fusion_score_available:
            if (self.status != PipelineStatus.COMPLETED or self.fusion_validation_status != "VALIDATED"
                    or self.score_type not in calibrated_types or self.combined_score is None
                    or not self.fusion_validation_dataset or not self.fusion_calibration_method
                    or self.overall_assessment is None or not self.overall_assessment.calibrated):
                raise ValueError("A fusion score requires completed branches and explicit validated calibration metadata.")
        elif any((self.combined_score is not None, self.risk_level is not None, self.score_type is not None,
                  self.overall_assessment is not None and self.overall_assessment.score is not None)):
            raise ValueError("An unavailable fusion score must not include a combined score or risk level.")
        return self
