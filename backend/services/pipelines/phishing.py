"""Browser payload validation and model-neutral phishing feature extraction."""
from __future__ import annotations

import ipaddress
import re
import time
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

from schemas.model import NormalizedPrediction, PipelineStatus
from schemas.model import ScoreType
from schemas.explanations import ExplanationBundle, ExplanationStatus
from schemas.phishing import (
    PhishingRequest, PhishingResponse, PhishingSignal, URLAnalysis,
    XAIResult, XAIFactor,
)
from services.model_adapters.registry import get_phishing_adapter
from services.pipelines.phishing_features import extract_phishing_features
from services.pipelines.phishing_heuristics import score_phishing_rules
from services.explanation_aggregation import normalize_model_explanation, rule_indicators_to_explanation

MAX_URL_LENGTH = 4096
MAX_PAGE_TEXT = 20_000
MAX_FORMS = 100
MAX_LINKS = 500


def _clamp_int(value, maximum: int, default: int = 0) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        parsed = default
    return max(0, min(maximum, parsed))


def _idna_host(host: str) -> str:
    try:
        ip = ipaddress.ip_address(host)
        return ip.compressed.lower()
    except ValueError:
        try:
            ascii_host = host.encode("idna").decode("ascii").lower().rstrip(".")
        except UnicodeError as error:
            raise ValueError("URL domain is invalid.") from error
        labels = ascii_host.split(".")
        if (not ascii_host or len(ascii_host) > 253 or
                any(not label or len(label) > 63 or label.startswith("-") or label.endswith("-") or
                    not re.fullmatch(r"[a-z0-9-]+", label) for label in labels)):
            raise ValueError("URL domain is invalid.")
        if len(labels) == 4 and all(label.isdigit() for label in labels):
            raise ValueError("IPv4 address is invalid.")
        return ascii_host


def _origin(parts, host: str) -> str:
    try:
        port = parts.port
    except ValueError as error:
        raise ValueError("URL port is invalid.") from error
    is_ipv6 = ":" in host
    authority_host = f"[{host}]" if is_ipv6 else host
    default_port = (parts.scheme.lower() == "http" and port == 80) or (parts.scheme.lower() == "https" and port == 443)
    authority = authority_host + (f":{port}" if port and not default_port else "")
    return urlunsplit((parts.scheme.lower(), authority, "/", "", ""))


def _safe_target(raw: str, base_origin: str) -> tuple[str, str]:
    """Return a credential-free origin and ASCII host; never retain action paths/query values."""
    try:
        parts = urlsplit(urljoin(base_origin, str(raw)[:MAX_URL_LENGTH]))
        raw_host = parts.hostname or ""
        host = _idna_host(raw_host) if raw_host else ""
        if parts.scheme.lower() not in ("http", "https") or not host:
            return "", ""
        return _origin(parts, host), host
    except (ValueError, UnicodeError):
        return "", ""


def _provided_metric(metrics: dict, name: str, fallback: int, maximum: int) -> int:
    return _clamp_int(metrics.get(name, fallback), maximum, fallback)


def _model_url(request: PhishingRequest, raw_url: str, expected_host: str) -> str:
    """Keep model-relevant URL structure while removing credentials and secrets."""
    candidate = str(request.model_url or raw_url).strip()
    parts = urlsplit(candidate if "://" in candidate else f"https://{candidate}")
    host = _idna_host(parts.hostname or "")
    if parts.scheme.lower() not in ("http", "https") or host != expected_host:
        raise ValueError("model_url must use HTTP(S) and match the scanned page host.")
    try:
        port = parts.port
    except ValueError as error:
        raise ValueError("model_url port is invalid.") from error
    authority_host = f"[{host}]" if ":" in host else host
    default_port = (parts.scheme.lower() == "http" and port == 80) or (parts.scheme.lower() == "https" and port == 443)
    authority = authority_host + (f":{port}" if port and not default_port else "")
    sensitive = re.compile(r"(?:token|session|auth|pass|email|phone|otp|secret|api.?key|access.?key|user.?id|verification|code)", re.I)
    query = [(key, "[redacted]" if sensitive.search(key) else value)
             for key, value in parse_qsl(parts.query, keep_blank_values=True, max_num_fields=256)]
    return urlunsplit((parts.scheme.lower(), authority, parts.path or "/", urlencode(query, doseq=True), ""))


def prepare_phishing_input(request: PhishingRequest) -> dict:
    """Validate and reduce browser input; query/path/user-info values never reach adapters."""
    raw_url = request.url.strip()
    if not raw_url or len(raw_url) > MAX_URL_LENGTH:
        raise ValueError(f"URL must contain 1 to {MAX_URL_LENGTH} characters.")
    if any(ord(char) < 32 for char in raw_url):
        raise ValueError("URL contains control characters.")
    parts = urlsplit(raw_url if "://" in raw_url else f"https://{raw_url}")
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        raise ValueError("URL must be a valid HTTP or HTTPS address.")
    try:
        original_host = parts.hostname
        host = _idna_host(original_host)
        parts.port  # validation only; malformed ports raise ValueError
    except (UnicodeError, ValueError) as error:
        raise ValueError("URL domain or port is invalid.") from error
    safe_url = _origin(parts, host)
    dom = request.dom if isinstance(request.dom, dict) else {}
    page_metrics = dom.get("page_url_metrics", {})
    page_metrics = page_metrics if isinstance(page_metrics, dict) else {}

    # Query keys and values are deliberately discarded. Only their count is kept.
    raw_query_count = len([part for part in parts.query.split("&") if part])
    query_count = _provided_metric(page_metrics, "query_parameter_count", raw_query_count, 256)
    raw_path = parts.path or "/"
    path_depth = len([segment for segment in raw_path.split("/") if segment])
    path_length = len(parts.path)
    url_length = len(raw_url)
    special_count = sum(not (char.isalnum() or char in ".-:/?&=#%") for char in raw_url)
    try:
        ipaddress.ip_address(host)
        is_ip_address = True
    except ValueError:
        is_ip_address = False

    title = re.sub(r"\s+", " ", str(dom.get("title", ""))).strip()[:500]
    content = re.sub(r"\s+", " ", str(request.content or "")).strip()[:MAX_PAGE_TEXT]
    visible_text = re.sub(r"\s+", " ", str(dom.get("page_text", ""))).strip()[:MAX_PAGE_TEXT]
    forms = dom.get("forms", [])
    links = dom.get("links", [])
    normalized_forms = []
    for form in forms[:MAX_FORMS] if isinstance(forms, list) else []:
        if not isinstance(form, dict):
            continue
        action, action_host = _safe_target(str(form.get("action", "")), safe_url)
        normalized_forms.append({
            "action_origin": action,
            "action_host": action_host,
            "same_origin": bool(action_host and action_host == host),
            "has_password": bool(form.get("has_password")),
            "has_email": bool(form.get("has_email")),
            "has_payment_field": bool(form.get("has_payment_field")),
            "has_sensitive_field": bool(form.get("has_sensitive_field")),
            "has_hidden": bool(form.get("has_hidden")),
            "input_count": _clamp_int(form.get("inputs", 0), 100),
        })
    normalized_links = []
    for link in links[:MAX_LINKS] if isinstance(links, list) else []:
        if not isinstance(link, dict):
            continue
        _, link_host = _safe_target(str(link.get("href", "")), safe_url)
        query_keys = link.get("query_keys", [])
        normalized_links.append({
            "host": link_host,
            "path_length": _clamp_int(link.get("path_length", 0), 4096),
            "path_depth": _clamp_int(link.get("path_depth", 0), 128),
            "query_key_count": _clamp_int(link.get("query_parameter_count", len(query_keys) if isinstance(query_keys, list) else 0), 20),
            "text": str(link.get("text", ""))[:120],
            "rel": str(link.get("rel", ""))[:80],
            "target": str(link.get("target", ""))[:40],
            "same_origin": bool(link_host and link_host == host),
        })

    refresh_targets = []
    for target in dom.get("meta_refresh_targets", [])[:10] if isinstance(dom.get("meta_refresh_targets", []), list) else []:
        _, target_host = _safe_target(str(target), safe_url)
        if target_host:
            refresh_targets.append(target_host)

    features = {
        "url_length": _provided_metric(page_metrics, "url_length", url_length, MAX_URL_LENGTH),
        "original_url_length": _provided_metric(page_metrics, "url_length", url_length, MAX_URL_LENGTH),
        "domain_length": len(host),
        "path_length": _provided_metric(page_metrics, "path_length", path_length, MAX_URL_LENGTH),
        "path_depth": _provided_metric(page_metrics, "path_depth", path_depth, 128),
        "query_parameter_count": query_count,
        "special_character_count": _provided_metric(page_metrics, "special_character_count", special_count, MAX_URL_LENGTH),
        "is_ip_address": is_ip_address,
        "has_at_symbol": "@" in parts.netloc,
        "has_url_credentials": parts.username is not None or parts.password is not None,
    }
    external_forms = sum(1 for form in normalized_forms if form["action_host"] and form["action_host"] != host)
    external_links = _clamp_int(dom.get("external_links", sum(1 for link in normalized_links if link["host"] and link["host"] != host)), MAX_LINKS)
    page_query_metric = page_metrics.get("query_parameter_count")
    if page_query_metric is not None:
        features["query_parameter_count"] = _clamp_int(page_query_metric, 256)

    model_url = _model_url(request, raw_url, host)
    return {
        "url": safe_url,
        "safe_url": safe_url,
        "model_url": model_url,
        "domain": host,
        "unicode_domain": original_host,
        "scheme": parts.scheme.lower(),
        "has_https": parts.scheme.lower() == "https",
        "url_features": features,
        "content_features": {
            "title": title,
            "visible_text": visible_text,
            "content_text": content,
            "text_length": len(visible_text or content),
            "forms": normalized_forms,
            "links": normalized_links,
            "form_count": len(normalized_forms),
            "password_form_count": sum(form["has_password"] for form in normalized_forms),
            "external_link_count": external_links,
            "script_count": _clamp_int(dom.get("scripts_count", 0), 10_000),
            "iframe_count": _clamp_int(dom.get("iframes_count", 0), 1_000),
            "has_favicon": bool(dom.get("has_favicon", False)),
        },
        "behavior_features": {
            # Actual navigation/redirect observations are not currently supplied.
            "redirect_count": None,
            "popup_count": None,
            "external_form_count": min(MAX_FORMS, external_forms),
            "new_window_link_count": min(MAX_LINKS, sum(1 for link in normalized_links if link["target"].casefold() == "_blank")),
            "meta_refresh_count": _clamp_int(dom.get("meta_refresh_count", 0), 50),
            "meta_refresh_target_domains": sorted(set(refresh_targets))[:10],
        },
    }


def _model_explanations(bundle: ExplanationBundle) -> tuple[list[PhishingSignal], list[XAIFactor]]:
    """Expose only adapter-supplied contribution values as legacy signal strengths."""
    signals: list[PhishingSignal] = []
    factors: list[XAIFactor] = []
    for item in bundle.items:
        contribution = item.contribution
        if contribution is None or abs(contribution) > 1:
            continue
        direction = "negative" if contribution < 0 else "positive"
        severity = item.severity if item.severity in ("critical", "high", "medium", "low") else None
        signals.append(PhishingSignal(
            id=item.id, name=item.name, desc=" ".join(item.evidence)[:500],
            severity=severity, score=abs(contribution),
        ))
        factors.append(XAIFactor(name=item.name, weight=abs(contribution), direction=direction))
    return signals, factors


async def analyze_phishing_pipeline(request: PhishingRequest) -> PhishingResponse:
    started = time.perf_counter()
    prepared = prepare_phishing_input(request)
    features = extract_phishing_features(prepared)
    from config import get_settings
    settings = get_settings()
    rule_indicators, heuristic = score_phishing_rules(features, settings)

    try:
        adapter = get_phishing_adapter()
        # Private inference context is consumed by the configured adapter and
        # is not copied into the API response or the heuristic feature groups.
        features["_runtime_context"] = {
            "url": prepared["model_url"],
            "html": request.html_snapshot or None,
        }
        prediction = adapter.predict(features)
    except Exception as error:
        prediction = NormalizedPrediction(
            status=PipelineStatus.MODEL_ERROR,
            metadata={"model": {"error": str(error)[:240]}},
            explanation=[{"code": "ADAPTER_ERROR", "message": str(error)[:240]}],
        )
    status = prediction.status
    has_model_result = status == PipelineStatus.COMPLETED
    model_score = prediction.score if has_model_result else None
    classification = prediction.classification if status in (PipelineStatus.COMPLETED, PipelineStatus.MOCK) else None
    model_explanation = normalize_model_explanation(
        prediction.explanation, status, "PHISHING_MODEL", prediction.explanation_method,
    )
    rule_explanation = rule_indicators_to_explanation(rule_indicators)
    signals, factors = _model_explanations(model_explanation)
    url = features["url_features"]
    content = features["content_features"]
    behavior = features["behavior_features"]
    metadata = prediction.metadata if isinstance(prediction.metadata, dict) else {}
    model_meta = metadata.get("model", {}) if isinstance(metadata.get("model", {}), dict) else {}
    model_version = metadata.get("model_version", model_meta.get("version", ""))
    error = None
    if status == PipelineStatus.MODEL_NOT_CONFIGURED:
        error = model_meta.get("error") or "Phishing model is not configured."
    elif status == PipelineStatus.MODEL_ERROR:
        error = model_meta.get("error") or "Phishing inference failed."
    if status == PipelineStatus.PARTIAL:
        model_rows = metadata.get("model_predictions", [])
        if isinstance(model_rows, list):
            completed_count = sum(1 for item in model_rows if isinstance(item, dict)
                                  and item.get("status") == PipelineStatus.COMPLETED.value
                                  and item.get("score") is not None)
            error = f"{completed_count}/{len(model_rows)} configured models returned results; no ensemble score is available."

    return PhishingResponse(
        success=status in (PipelineStatus.COMPLETED, PipelineStatus.MOCK),
        status=status,
        classification=classification,
        confidence=prediction.confidence if has_model_result else None,
        overall_score=model_score,
        model_prediction_score=model_score,
        score_type=(prediction.score_type or ScoreType.MODEL_SCORE_UNCALIBRATED) if has_model_result else ScoreType.MOCK if status == PipelineStatus.MOCK else None,
        calibrated_risk_score=None,
        final_risk_assessment=None,
        url_score=metadata.get("url_score") if has_model_result else None,
        content_score=metadata.get("content_score") if has_model_result else None,
        behavior_score=metadata.get("behavior_score") if has_model_result else None,
        signals_count=len(signals),
        signals=signals,
        url_analysis=URLAnalysis(
            domain=features["domain"], scanned_url=features["url"],
            registered_domain=url["registered_domain"], subdomains=url["subdomains"], tld=url["tld"],
            has_https=url["has_https"], is_ip_address=url["is_ip_address"],
            suspicious_tld=metadata.get("url_analysis", {}).get("suspicious_tld") if isinstance(metadata.get("url_analysis", {}), dict) else None,
            registered_days=metadata.get("registered_days"), redirect_count=behavior["redirect_count"],
            url_length=url["url_length"], domain_length=url["domain_length"],
            path_length=url["path_length"], path_depth=url["path_depth"],
            query_parameter_count=url["query_parameter_count"], dot_count=url["dot_count"],
            hyphen_count=url["hyphen_count"], special_character_count=url["special_character_count"],
            digit_ratio=url["digit_ratio"], has_at_symbol=url["has_at_symbol"],
            has_url_credentials=url["has_url_credentials"], subdomain_count=url["subdomain_count"],
            is_shortener=url["is_shortener"], has_unicode_or_punycode=url["has_unicode_or_punycode"],
            contains_punycode=url["contains_punycode"], brand_match=url["brand_match"],
            meta_refresh_count=behavior["meta_refresh_count"],
            meta_refresh_target_domains=behavior["meta_refresh_target_domains"],
        ),
        content_analysis={
            "title": content["title"], "text_length": content["text_length"],
            "form_count": content["form_count"], "password_form_count": content["password_form_count"],
            "external_link_count": content["external_link_count"], "script_count": content["script_count"],
            "iframe_count": content["iframe_count"], "has_favicon": content["has_favicon"],
            "keyword_categories": content["keyword_categories"],
            "brand_mentions": content["brand_mentions"], "external_link_domains": behavior["external_link_domains"],
        },
        behavior_analysis=behavior,
        rule_indicators=rule_indicators,
        heuristic_analysis=heuristic,
        model_explanation=model_explanation,
        model_predictions=metadata.get("model_predictions", []) if isinstance(metadata.get("model_predictions", []), list) else [],
        rule_explanation=rule_explanation,
        xai=XAIResult(factors=factors),
        model_version=model_version,
        processing_time_ms=round((time.perf_counter() - started) * 1000, 1),
        error=error,
    )
