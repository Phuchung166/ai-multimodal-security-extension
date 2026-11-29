"""Evidence aggregation plus an opt-in, validation-gated fusion strategy."""
from __future__ import annotations

import math
from typing import Any

from schemas.explanations import (
    BranchScore, BranchSummary, CombinedIndicator, ExplanationStatus,
    FusionExplanation, FusionStrategyResult, OverallAssessment,
)
from schemas.model import FusionBranch, PipelineStatus, ScoreType
from schemas.phishing import FusionResponse
from services.explanation_aggregation import normalize_model_explanation
from services.fusion_strategies import load_fusion_strategy

_ACCEPTED_BRANCH_SCORE_TYPES = {
    ScoreType.MODEL_SCORE_UNCALIBRATED,
    ScoreType.CALIBRATED_RISK_SCORE,
    ScoreType.CALIBRATED_PROBABILITY,
}
_CALIBRATED_FUSION_SCORE_TYPES = {
    ScoreType.CALIBRATED_RISK_SCORE,
    ScoreType.CALIBRATED_PROBABILITY,
}


def _branch_response(branch: FusionBranch) -> dict[str, Any]:
    response = (branch.result.metadata or {}).get("response", {}) if branch.result else {}
    return response if isinstance(response, dict) else {}


def _valid_model_result(branch: FusionBranch) -> bool:
    result = branch.result
    return bool(
        branch.status == PipelineStatus.COMPLETED
        and result is not None
        and result.status == PipelineStatus.COMPLETED
        and result.score is not None
        and result.score_type in _ACCEPTED_BRANCH_SCORE_TYPES
    )


def _explanation_items(response: dict[str, Any], field: str) -> list[dict[str, Any]]:
    bundle = response.get(field, {})
    if not isinstance(bundle, dict) or not isinstance(bundle.get("items"), list):
        return []
    return [item for item in bundle["items"] if isinstance(item, dict)]


class FusionEngine:
    def __init__(self, strategy=None, strategy_name: str = "disabled", configuration_error: str | None = None):
        self.strategy = strategy
        self.strategy_name = strategy_name or "disabled"
        self.configuration_error = configuration_error

    @classmethod
    def from_settings(cls) -> "FusionEngine":
        from config import get_settings
        name, strategy, error = load_fusion_strategy(get_settings().fusion_strategy)
        return cls(strategy=strategy, strategy_name=name, configuration_error=error)

    def _run_strategy(self, deepfake: FusionBranch, phishing: FusionBranch) -> tuple[FusionStrategyResult | None, str]:
        if self.configuration_error:
            return None, "STRATEGY_ERROR"
        if self.strategy is None:
            return None, "NOT_CONFIGURED"
        try:
            df, ph = deepfake.result, phishing.result
            df_score = BranchScore(
                branch="deepfake", score=df.score, score_type=df.score_type.value,
                classification=df.classification, confidence=df.confidence,
                model_version=(df.metadata or {}).get("model_version"),
            )
            ph_score = BranchScore(
                branch="phishing", score=ph.score, score_type=ph.score_type.value,
                classification=ph.classification, confidence=ph.confidence,
                model_version=(ph.metadata or {}).get("model_version"),
            )
            raw_result = self.strategy.combine(df_score, ph_score)
            result = raw_result if isinstance(raw_result, FusionStrategyResult) else FusionStrategyResult.model_validate(raw_result)
        except Exception:
            return None, "STRATEGY_ERROR"
        valid = (
            result.validation_status.upper() == "VALIDATED"
            and bool(result.validation_dataset and result.validation_dataset.strip())
            and bool(result.calibration_method and result.calibration_method.strip())
            and result.score_type in _CALIBRATED_FUSION_SCORE_TYPES
            and result.strategy == self.strategy_name
            and math.isfinite(result.score)
        )
        return (result, "VALIDATED") if valid else (None, "UNVALIDATED")

    def combine(self, deepfake: FusionBranch, phishing: FusionBranch) -> FusionResponse:
        branches = {"deepfake": deepfake, "phishing": phishing}
        usable = {name: branch for name, branch in branches.items() if _valid_model_result(branch)}
        missing = [name for name, branch in branches.items() if name not in usable]

        operational_status = self._operational_status(deepfake, phishing, usable)
        combined_result = None
        validation_status = "NOT_EVALUATED" if self.strategy else "NOT_CONFIGURED"
        if len(usable) == 2:
            combined_result, validation_status = self._run_strategy(deepfake, phishing)

        score_available = combined_result is not None
        if score_available:
            assessment_status = "VALIDATED"
            assessment_summary = "A validated fusion strategy produced a calibrated overall assessment."
        elif len(usable) == 2 and validation_status == "UNVALIDATED":
            assessment_status = "UNVALIDATED"
            assessment_summary = "Both models returned results, but the configured fusion strategy has not passed validation and calibration requirements."
        elif len(usable) == 2 and validation_status == "STRATEGY_ERROR":
            assessment_status = "UNAVAILABLE"
            assessment_summary = "Both model results are available, but the configured fusion strategy could not run."
        elif len(usable) == 2:
            assessment_status = "UNVALIDATED"
            assessment_summary = "Both model results are available, but no validated fusion strategy is configured."
        elif operational_status == PipelineStatus.PROCESSING:
            assessment_status = "PROCESSING"
            assessment_summary = "One or more branches are still processing. No overall score is available yet."
        elif usable:
            assessment_status = "PARTIAL"
            assessment_summary = "Only one valid model branch is available; no overall risk score was calculated."
        elif operational_status == PipelineStatus.NO_DATA:
            assessment_status = "NO_DATA"
            assessment_summary = "No usable input was available for a fusion assessment."
        elif operational_status == PipelineStatus.CANCELLED:
            assessment_status = "CANCELLED"
            assessment_summary = "The scan was cancelled before a fusion assessment could be completed."
        elif operational_status == PipelineStatus.MODEL_NOT_CONFIGURED:
            assessment_status = "MODEL_NOT_CONFIGURED"
            assessment_summary = "The model branches are not configured. No overall risk assessment was made."
        elif operational_status == PipelineStatus.MOCK:
            assessment_status = "MOCK"
            assessment_summary = "Mock adapter output is for integration checks and cannot produce an overall risk assessment."
        else:
            assessment_status = "ERROR"
            assessment_summary = "No valid model output is available because a branch failed."

        indicator_items: list[CombinedIndicator] = []
        branch_summaries: dict[str, BranchSummary] = {}
        recommendations: list[str] = []
        for name, branch in branches.items():
            response = _branch_response(branch)
            model_bundle = response.get("explanation", {}) if name == "deepfake" else response.get("model_explanation", {})
            rule_bundle = response.get("rule_explanation", {}) if name == "phishing" else {}
            model_items = _explanation_items(response, "explanation" if name == "deepfake" else "model_explanation")
            rule_items = _explanation_items(response, "rule_explanation") if name == "phishing" else []
            normalized_model_bundle = normalize_model_explanation(
                model_items, branch.status, f"{name.upper()}_MODEL",
                model_bundle.get("method") if isinstance(model_bundle, dict) else None,
            )
            normalized_rule_bundle = normalize_model_explanation(
                rule_items, PipelineStatus.COMPLETED if rule_items else branch.status,
                f"{name.upper()}_RULE", rule_bundle.get("method") if isinstance(rule_bundle, dict) else None,
            ) if rule_items else None
            usable_explanations = [*normalized_model_bundle.items]
            if normalized_rule_bundle:
                usable_explanations.extend(normalized_rule_bundle.items)
            for item in usable_explanations:
                indicator_items.append(CombinedIndicator(
                    id=item.id, branch=name, name=item.name, category=item.category,
                    severity=item.severity, source=item.source,
                    explanation_type=item.explanation_type, evidence=item.evidence,
                    rule_points=item.rule_points, recommendation=item.recommendation,
                ))
                if item.recommendation:
                    recommendations.append(item.recommendation)

            prediction = branch.result
            score_is_valid = name in usable
            score = prediction.score if score_is_valid and prediction else None
            score_type = prediction.score_type.value if score_is_valid and prediction and prediction.score_type else None
            branch_explanation_status = normalized_model_bundle.status.value
            if rule_items and branch_explanation_status == "NOT_AVAILABLE":
                branch_explanation_status = "PARTIAL"
            branch_summaries[name] = BranchSummary(
                branch=name, status=branch.status.value,
                classification=prediction.classification if score_is_valid and prediction else response.get("classification"),
                score=score, score_type=score_type,
                confidence=prediction.confidence if score_is_valid and prediction else None,
                model_version=((prediction.metadata or {}).get("model_version") if prediction else None)
                              or response.get("model_version"),
                explanation_status=branch_explanation_status,
                explanation_count=len(usable_explanations),
                limitations=[response["error"]] if response.get("error") else [],
            )
            if name == "phishing":
                heuristic = response.get("heuristic_analysis", {})
                if isinstance(heuristic, dict):
                    recommendations.extend(value for value in heuristic.get("recommendations", []) if isinstance(value, str))

        strategy_items = []
        if combined_result:
            strategy_bundle = normalize_model_explanation(
                [item.model_dump(mode="json") for item in combined_result.explanation],
                PipelineStatus.COMPLETED, "FUSION_STRATEGY", combined_result.strategy,
            )
            strategy_items = [CombinedIndicator(
                id=item.id, branch="fusion", name=item.name, category=item.category,
                severity=item.severity, source=item.source,
                explanation_type=item.explanation_type, evidence=item.evidence,
                rule_points=item.rule_points, recommendation=item.recommendation,
            ) for item in strategy_bundle.items]
            indicator_items.extend(strategy_items)
            recommendations.extend(combined_result.recommendations)

        if score_available and combined_result and combined_result.risk_level:
            overall_status = "COMPLETED"
            overall_summary = assessment_summary
        else:
            overall_status = assessment_status
            overall_summary = assessment_summary
        if not recommendations:
            recommendations.append("Review the available branch findings; no overall safety conclusion is available.")
        recommendations = list(dict.fromkeys(recommendations))[:20]
        missing_information = []
        for name in missing:
            missing_information.append(f"{name} branch status: {branches[name].status.value}.")
        if len(usable) == 2 and not score_available:
            missing_information.append(
                "A fusion score requires a configured strategy validated on a named dataset with an explicit calibration method."
            )
        if self.configuration_error:
            missing_information.append(self.configuration_error)
        elif not self.strategy:
            missing_information.append("No fusion strategy is configured; branch results remain separate.")

        if indicator_items or score_available:
            fusion_explanation_status = ExplanationStatus.AVAILABLE
        elif all(branch.status == PipelineStatus.MODEL_NOT_CONFIGURED for branch in branches.values()):
            fusion_explanation_status = ExplanationStatus.MODEL_NOT_CONFIGURED
        elif any(branch.status == PipelineStatus.MODEL_ERROR for branch in branches.values()):
            fusion_explanation_status = ExplanationStatus.ERROR
        elif usable or missing:
            fusion_explanation_status = ExplanationStatus.PARTIAL
        else:
            fusion_explanation_status = ExplanationStatus.NOT_AVAILABLE
        explanation = FusionExplanation(
            status=fusion_explanation_status,
            method=(f"Validated strategy: {self.strategy_name}" if score_available else "EVIDENCE_AGGREGATION_ONLY"),
            branches=branch_summaries, combined_indicators=indicator_items[:100],
            missing_information=missing_information,
            limitations=([] if score_available else ["Branch scores use their own model scales and have not been fused into a calibrated overall score."]),
            recommendations=recommendations,
        )
        recommendation = assessment_summary
        return FusionResponse(
            success=operational_status in (PipelineStatus.COMPLETED, PipelineStatus.PARTIAL),
            status=operational_status,
            assessment_status=assessment_status,
            fusion_score_available=score_available,
            fusion_strategy=combined_result.strategy if score_available else self.strategy_name,
            fusion_validation_status=validation_status,
            fusion_validation_dataset=combined_result.validation_dataset if score_available else None,
            fusion_calibration_method=combined_result.calibration_method if score_available else None,
            score_type=ScoreType(combined_result.score_type) if score_available else None,
            combined_score=combined_result.score if score_available else None,
            deepfake_score=branch_summaries["deepfake"].score,
            phishing_score=branch_summaries["phishing"].score,
            risk_level=combined_result.risk_level if score_available else None,
            overall_assessment=OverallAssessment(
                status=overall_status, summary=overall_summary,
                classification=combined_result.risk_level if score_available else None,
                score=combined_result.score if score_available else None,
                score_type=combined_result.score_type if score_available else None,
                calibrated=score_available, recommendations=recommendations,
                limitations=explanation.limitations,
            ),
            combined_indicators=indicator_items[:100], missing_branches=missing,
            recommendations=recommendations, explanation=explanation,
            recommendation=recommendation,
            deepfake=deepfake.model_dump(mode="json"), phishing=phishing.model_dump(mode="json"),
            branches={name: branch.status.value for name, branch in branches.items()},
        )

    @staticmethod
    def _operational_status(deepfake: FusionBranch, phishing: FusionBranch, usable: dict) -> PipelineStatus:
        statuses = (deepfake.status, phishing.status)
        if PipelineStatus.PROCESSING in statuses:
            return PipelineStatus.PROCESSING
        if len(usable) == 2:
            return PipelineStatus.COMPLETED
        if usable:
            return PipelineStatus.PARTIAL
        if PipelineStatus.PARTIAL in statuses or PipelineStatus.COMPLETED in statuses:
            return PipelineStatus.PARTIAL
        if all(status == PipelineStatus.NO_DATA for status in statuses):
            return PipelineStatus.NO_DATA
        if PipelineStatus.CANCELLED in statuses:
            return PipelineStatus.CANCELLED
        if PipelineStatus.MODEL_ERROR in statuses:
            return PipelineStatus.MODEL_ERROR
        if PipelineStatus.MOCK in statuses:
            return PipelineStatus.MOCK
        if PipelineStatus.MODEL_NOT_CONFIGURED in statuses:
            return PipelineStatus.MODEL_NOT_CONFIGURED
        if PipelineStatus.NO_DATA in statuses:
            return PipelineStatus.NO_DATA
        return PipelineStatus.MODEL_NOT_CONFIGURED


fusion_engine = FusionEngine.from_settings()
