"""Transparent provisional rule indicators, separate from model scores."""
from __future__ import annotations

from schemas.phishing import HeuristicAssessment, PhishingRiskIndicator
from services.pipelines.phishing_features import BRAND_DOMAINS


DEFAULT_RULE_POINTS = {
    "url_long": 7, "url_very_long": 12, "long_domain": 8, "high_digit_ratio": 8,
    "many_hyphens": 5, "special_characters": 8, "many_query_parameters": 5,
    "ip_address": 15, "at_symbol": 18,
    "many_subdomains": 10, "shortener": 7, "http_only": 3,
    "unicode_domain": 5, "typosquatting": 22, "homograph": 28,
    "brand_in_subdomain": 18, "brand_in_domain_label": 15,
    "keyword_login": 5, "keyword_verification": 7,
    "keyword_otp": 12, "keyword_banking_payment": 6, "keyword_urgency": 7,
    "keyword_prize": 8, "password_form": 6, "external_form": 10,
    "external_sensitive_form": 18,
    "external_password_form": 25, "cross_domain_refresh": 10,
    "brand_form_mismatch": 8,
}

_DISCLAIMER = (
    "Heuristic-only, provisional rule score. It is not an AI model prediction, "
    "not a calibrated probability, and a low score does not establish that a site is safe."
)


def _indicator(code: str, category: str, title: str, description: str, source: str,
               evidence: list[str], points: int, recommendation: str, severity: str) -> PhishingRiskIndicator:
    return PhishingRiskIndicator(
        id=code, category=category, title=title, description=description,
        source=source, evidence=evidence[:8], points=points,
        recommendation=recommendation, severity=severity,
    )


def score_phishing_rules(features: dict, settings) -> tuple[list[PhishingRiskIndicator], HeuristicAssessment]:
    points = {**DEFAULT_RULE_POINTS, **getattr(settings, "phishing_rule_points", {})}
    url = features["url_features"]
    content = features["content_features"]
    behavior = features["behavior_features"]
    indicators: list[PhishingRiskIndicator] = []

    url_evidence: list[str] = []
    url_points = 0
    if url["url_length"] >= 180:
        url_points += points["url_very_long"]
        url_evidence.append(f"URL length is {url['url_length']} characters (180+ rule threshold).")
    elif url["url_length"] >= 100:
        url_points += points["url_long"]
        url_evidence.append(f"URL length is {url['url_length']} characters (100+ rule threshold).")
    if url["domain_length"] >= 50:
        url_points += points["long_domain"]
        url_evidence.append(f"Hostname length is {url['domain_length']} characters (50+ rule threshold).")
    if url["domain_length"] >= 12 and url["digit_ratio"] >= 0.35:
        url_points += points["high_digit_ratio"]
        url_evidence.append(f"Hostname digit ratio is {url['digit_ratio']:.1%} (35%+ rule threshold).")
    if url["hyphen_count"] >= 4:
        url_points += points["many_hyphens"]
        url_evidence.append(f"URL contains {url['hyphen_count']} hyphens (4+ rule threshold).")
    if url["special_character_count"] >= 3:
        url_points += points["special_characters"]
        url_evidence.append(f"URL contains {url['special_character_count']} unusual characters (3+ rule threshold).")
    if url["query_parameter_count"] >= 8:
        url_points += points["many_query_parameters"]
        url_evidence.append(f"URL shape contains {url['query_parameter_count']} query parameters (8+ rule threshold).")
    if url["is_ip_address"]:
        url_points += points["ip_address"]
        url_evidence.append("The hostname is an IP address rather than a registered domain.")
    if url["has_at_symbol"] or url["has_url_credentials"]:
        url_points += points["at_symbol"]
        url_evidence.append("The URL authority contained an @ marker or user-info field.")
    if url["subdomain_count"] >= 3:
        url_points += points["many_subdomains"]
        url_evidence.append(f"Hostname contains {url['subdomain_count']} subdomains.")
    if url["is_shortener"]:
        url_points += points["shortener"]
        url_evidence.append("The registered domain matches a known URL-shortener reference.")
    if not url["has_https"]:
        url_points += points["http_only"]
        url_evidence.append("The submitted page uses HTTP rather than HTTPS.")
    if url["has_unicode_or_punycode"]:
        url_points += points["unicode_domain"]
        url_evidence.append("The hostname contains Unicode or punycode labels.")
    url_points = min(30, url_points)
    if url_evidence:
        indicators.append(_indicator(
            "URL_STRUCTURE", "url_structure", "URL structure needs review",
            "One or more URL structure rules matched. These characteristics can also occur on legitimate sites.",
            "URL", url_evidence, url_points,
            "Check the hostname carefully and open the organization’s known official site directly.",
            "high" if url_points >= 18 else "low",
        ))

    brand = url["brand_match"]
    match_type = brand.get("match_type")
    if match_type:
        brand_name = brand.get("brand") or "a referenced brand"
        rule_key = {"typosquatting": "typosquatting", "homograph": "homograph",
                    "brand_in_subdomain": "brand_in_subdomain",
                    "brand_in_domain_label": "brand_in_domain_label"}[match_type]
        descriptions = {
            "typosquatting": "The registrable domain is a close edit-distance match to a local brand-domain reference.",
            "homograph": "The hostname contains a Unicode confusable or punycode form matching a referenced brand label.",
            "brand_in_subdomain": "A referenced brand label appears in a subdomain while the registrable domain differs.",
            "brand_in_domain_label": "The registrable domain contains a referenced brand label plus additional characters.",
        }
        indicators.append(_indicator(
            "BRAND_" + match_type.upper(), "brand_impersonation", "Possible brand-domain impersonation",
            descriptions[match_type], "URL", [f"Reference label: {brand_name}.", f"Match type: {match_type}."],
            points[rule_key], "Navigate using the brand’s verified domain or a saved bookmark; do not enter credentials here.", "high",
        ))

    categories = content["keyword_categories"]
    content_evidence = []
    content_points = 0
    keyword_rules = (
        ("login", "keyword_login", "Login wording", 5),
        ("account_verification", "keyword_verification", "Account verification wording", 7),
        ("otp", "keyword_otp", "OTP or verification-code wording", 12),
        ("banking_payment", "keyword_banking_payment", "Banking or payment wording", 6),
        ("urgency_threat", "keyword_urgency", "Urgency or account-threat wording", 7),
        ("prize_reward", "keyword_prize", "Prize or reward wording", 8),
    )
    for category, rule_key, label, default_points in keyword_rules:
        matches = categories.get(category, {}).get("matches", [])
        if matches:
            content_points += points.get(rule_key, default_points)
            content_evidence.append(f"{label}: {', '.join(matches[:4])}.")
    content_points = min(30, content_points)
    if content_evidence:
        indicators.append(_indicator(
            "CONTENT_LURE", "content_lure", "Potentially sensitive request wording",
            "Matched visible-text terms can occur in legitimate instructions; this rule only records their presence.",
            "CONTENT", content_evidence, content_points,
            "Verify requests through a known official channel, especially before sharing an OTP or payment details.",
            "high" if content_points >= 18 else "low",
        ))

    password_forms = int(behavior.get("password_form_count", 0))
    external_forms = int(behavior.get("external_form_count", 0))
    external_password_forms = int(behavior.get("external_password_form_count", 0))
    external_sensitive_forms = int(behavior.get("external_sensitive_form_count", 0))
    form_points = 0
    form_evidence = []
    if external_password_forms:
        form_points = points["external_password_form"]
        form_evidence.append(f"{external_password_forms} password form(s) have a cross-domain action.")
    elif external_sensitive_forms:
        form_points = points["external_sensitive_form"]
        form_evidence.append(f"{external_sensitive_forms} form(s) with email, telephone or payment-type fields have a cross-domain action.")
    elif external_forms:
        form_points = points["external_form"]
        form_evidence.append(f"{external_forms} form action(s) point to a different hostname.")
    elif password_forms:
        form_points = points["password_form"]
        form_evidence.append(f"{password_forms} password form(s) observed; the form action was not shown to be cross-domain.")
    if form_evidence:
        indicators.append(_indicator(
            "FORM_COLLECTION", "credential_collection", "Credential form metadata",
            "The browser supplied form-type and action-host metadata only; no entered values were read.",
            "BEHAVIOR", form_evidence, form_points,
            "Only enter credentials on the organization’s verified domain.", "high" if form_points >= 20 else "low",
        ))

    refresh_count = int(behavior.get("meta_refresh_count", 0))
    refresh_targets = behavior.get("meta_refresh_target_domains", [])
    if refresh_count and any(target != features["url_features"]["registered_domain"] for target in refresh_targets):
        indicators.append(_indicator(
            "CROSS_DOMAIN_REFRESH", "redirect_behavior", "Cross-domain meta refresh observed",
            "The page declared a meta-refresh destination on a different registrable domain. No redirect was followed by the backend.",
            "BEHAVIOR", [f"Observed meta-refresh count: {refresh_count}.", f"Destination domains: {', '.join(refresh_targets[:4])}."],
            points["cross_domain_refresh"], "Inspect the destination domain before continuing.", "high",
        ))

    brand_mentions = set(behavior.get("brand_mentions", []))
    if brand_mentions and (password_forms or external_forms):
        mention = sorted(brand_mentions)[0]
        canonical = BRAND_DOMAINS.get(mention)
        current = features["url_features"]["registered_domain"]
        if canonical and current != canonical:
            indicators.append(_indicator(
                "BRAND_FORM_MISMATCH", "brand_content_mismatch", "Brand mention on a different domain",
                "Visible text mentions a referenced brand while form metadata indicates a credential or data-collection form.",
                "CONTENT+BEHAVIOR", [f"Brand reference: {mention}.", f"Page registrable domain: {current}."],
                points["brand_form_mismatch"], "Confirm the page through the brand’s official website before submitting information.", "high",
            ))

    total = min(100, sum(item.points for item in indicators))
    medium = int(getattr(settings, "phishing_risk_medium", 20))
    high = int(getattr(settings, "phishing_risk_high", 40))
    critical = int(getattr(settings, "phishing_risk_critical", 70))
    risk_level = "CRITICAL" if total >= critical else "HIGH" if total >= high else "MEDIUM" if total >= medium else "LOW"
    recommendations = list(dict.fromkeys(item.recommendation for item in indicators))
    if not recommendations:
        recommendations = ["No configured rule matched the available metadata. This is not a safety verdict; continue using normal caution."]
    assessment = HeuristicAssessment(
        status="HEURISTIC_ONLY", score=total, risk_level=risk_level, is_probability=False,
        provisional=True, method="Transparent rule groups with configurable points and thresholds",
        calculation="min(100, sum of distinct rule-indicator group points; URL structure and content groups are capped)",
        thresholds={"medium": medium, "high": high, "critical": critical},
        disclaimer=_DISCLAIMER, recommendations=recommendations,
    )
    return indicators, assessment
