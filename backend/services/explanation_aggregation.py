"""Normalize only adapter-supplied XAI and evidence-backed rule explanations."""
from __future__ import annotations

import math
import re
from typing import Any
from urllib.parse import urlsplit

from schemas.explanations import ExplanationBundle, ExplanationItem, ExplanationStatus
from schemas.model import PipelineStatus

_MAX_TEXT = 300
_EMAIL_OR_LONG_SECRET = re.compile(r"(?:[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|(?<!\d)\d{7,}(?!\d)|(?:token|password|otp|secret)\s*[:=]\s*\S+)", re.I)
_URL = re.compile(r"https?://[^\s<>\"']+", re.I)


def _safe_text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = " ".join(value.split())[:_MAX_TEXT]
    if not text or _EMAIL_OR_LONG_SECRET.search(text):
        return None
    def origin_only(match: re.Match) -> str:
        try:
            parts = urlsplit(match.group(0))
            return f"{parts.scheme}://{parts.netloc}/" if parts.netloc else "[URL omitted]"
        except ValueError:
            return "[URL omitted]"
    text = _URL.sub(origin_only, text)
    return text


def _safe_feature_value(value: Any) -> str | float | int | bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value if abs(value) <= 1_000_000 else None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return _safe_text(value)


def _finite_number(value: Any) -> float | None:
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError, OverflowError):
        return None


def normalize_model_explanation(
    entries: Any,
    pipeline_status: PipelineStatus,
    source: str,
    method: str | None = None,
    scope: str | None = None,
) -> ExplanationBundle:
    if pipeline_status == PipelineStatus.MODEL_NOT_CONFIGURED:
        return ExplanationBundle(status=ExplanationStatus.MODEL_NOT_CONFIGURED,
                                 message="Model explanation is unavailable because the model is not configured.")
    if pipeline_status == PipelineStatus.MODEL_ERROR:
        return ExplanationBundle(status=ExplanationStatus.ERROR,
                                 message="Model explanation is unavailable because inference failed.")
    if pipeline_status != PipelineStatus.COMPLETED:
        return ExplanationBundle(status=ExplanationStatus.NOT_AVAILABLE,
                                 message="No completed model prediction is available for explanation.")
    if not isinstance(entries, list) or not entries:
        return ExplanationBundle(status=ExplanationStatus.NOT_AVAILABLE,
                                 message="The model returned no explanation evidence.")

    explanations: list[ExplanationItem] = []
    invalid_count = 0
    resolved_method = _safe_text(method)
    for index, item in enumerate(entries):
        if not isinstance(item, dict):
            invalid_count += 1
            continue
        name = _safe_text(item.get("name") or item.get("title"))
        raw_evidence = item.get("evidence")
        if isinstance(raw_evidence, str):
            evidence_values = [raw_evidence]
        elif isinstance(raw_evidence, list):
            evidence_values = raw_evidence
        else:
            evidence_values = []
        # A model explanation may itself be an evidence statement. No evidence
        # is inferred from score/classification alone.
        if not evidence_values:
            evidence_values = [item.get("message") or item.get("description")]
        evidence = [text for raw in evidence_values if (text := _safe_text(raw))]
        if not name or not evidence:
            invalid_count += 1
            continue

        contribution = _finite_number(item.get("contribution", item.get("weight")))
        direction = item.get("direction")
        if contribution is not None and direction == "negative":
            contribution = -abs(contribution)
        elif contribution is not None and direction == "positive":
            contribution = abs(contribution)
        feature_value = _safe_feature_value(item.get("feature_value", item.get("value")))
        item_method = _safe_text(item.get("method"))
        resolved_method = resolved_method or item_method
        timestamp = _finite_number(item.get("timestamp_seconds"))
        rule_points = item.get("rule_points")
        if not isinstance(rule_points, int) or isinstance(rule_points, bool) or not 0 <= rule_points <= 100:
            rule_points = None
        explanations.append(ExplanationItem(
            id=_safe_text(str(item.get("id") or item.get("code") or "")) or f"{source.lower()}_{index}",
            name=name,
            category=_safe_text(item.get("category")),
            severity=item.get("severity") if item.get("severity") in ("critical", "high", "medium", "low", "info") else None,
            evidence=evidence[:8], source=source,
            explanation_type=_safe_text(item.get("explanation_type") or item.get("type")) or "model_explanation",
            feature_value=feature_value,
            contribution=contribution,
            contribution_scale=_safe_text(item.get("contribution_scale")),
            rule_points=rule_points,
            recommendation=_safe_text(item.get("recommendation")),
            scope=_safe_text(scope),
            timestamp_seconds=timestamp if timestamp is not None and timestamp >= 0 else None,
        ))
    if not explanations:
        return ExplanationBundle(status=ExplanationStatus.NOT_AVAILABLE,
                                 message="The model returned no usable evidence-backed explanations.")
    return ExplanationBundle(
        status=ExplanationStatus.PARTIAL if invalid_count else ExplanationStatus.AVAILABLE,
        method=resolved_method, items=explanations,
        message="Some adapter explanation entries were omitted because they lacked safe, usable evidence." if invalid_count else None,
    )


def rule_indicators_to_explanation(indicators: list[Any]) -> ExplanationBundle:
    items = [ExplanationItem(
        id=item.id, name=item.title, category=item.category, severity=item.severity,
        evidence=list(item.evidence), source=f"PHISHING_RULE:{item.source}",
        explanation_type="heuristic_rule", rule_points=item.points,
        recommendation=item.recommendation,
    ) for item in indicators]
    return ExplanationBundle(
        status=ExplanationStatus.AVAILABLE if items else ExplanationStatus.NOT_AVAILABLE,
        method="Transparent provisional rule indicators" if items else None,
        items=items,
        message=None if items else "No configured heuristic rule matched the observed metadata.",
        limitations=["Rule indicators are heuristic evidence, not a model prediction or probability."],
    )


def aggregate_explanations(bundles: list[ExplanationBundle]) -> ExplanationBundle:
    items = [item for bundle in bundles for item in bundle.items]
    available = [bundle for bundle in bundles if bundle.items]
    failures = [bundle for bundle in bundles if bundle.status in (ExplanationStatus.ERROR, ExplanationStatus.MODEL_NOT_CONFIGURED)]
    if items and (failures or len(available) < len(bundles)):
        status = ExplanationStatus.PARTIAL
    elif items:
        status = ExplanationStatus.AVAILABLE
    elif failures and all(bundle.status == ExplanationStatus.MODEL_NOT_CONFIGURED for bundle in failures):
        status = ExplanationStatus.MODEL_NOT_CONFIGURED
    elif failures and any(bundle.status == ExplanationStatus.ERROR for bundle in failures):
        status = ExplanationStatus.ERROR
    else:
        status = ExplanationStatus.NOT_AVAILABLE
    methods = list(dict.fromkeys(bundle.method for bundle in available if bundle.method))
    limitations = list(dict.fromkeys(limit for bundle in bundles for limit in bundle.limitations))
    return ExplanationBundle(
        status=status, method="; ".join(methods) if methods else None,
        items=items[:100], limitations=limitations,
        message="Some branch explanations are unavailable." if status == ExplanationStatus.PARTIAL else None,
    )
