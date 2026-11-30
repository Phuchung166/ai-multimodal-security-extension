"""Model-independent phishing feature extraction.

This module never opens a submitted URL. URL-derived fields are reduced to
metadata before they are passed to a model adapter or returned to the client.
"""
from __future__ import annotations

import json
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from urllib.parse import urlsplit

import tldextract

from config import get_settings
from services.pipelines.public_phishing_feed import lookup_public_url


_EXTRACT = tldextract.TLDExtract(suffix_list_urls=())  # bundled PSL only; no network refresh
_SHORTENERS = {
    "bit.ly", "t.co", "tinyurl.com", "goo.gl", "ow.ly", "is.gd", "buff.ly",
    "rebrand.ly", "cutt.ly", "shorturl.at", "tiny.cc", "lnkd.in", "rb.gy",
}
_CONFUSABLES = str.maketrans({
    # A deliberately small, documented skeleton map. This is a heuristic, not
    # a complete Unicode confusables database.
    "а": "a", "ɑ": "a", "α": "a", "с": "c", "ϲ": "c", "е": "e",
    "ε": "e", "ё": "e", "і": "i", "ι": "i", "ӏ": "l", "ⅼ": "l",
    "о": "o", "ο": "o", "р": "p", "ρ": "p", "ѕ": "s", "т": "t",
    "τ": "t", "х": "x", "χ": "x", "у": "y", "ν": "v", "ԁ": "d",
    "ԛ": "q", "ԝ": "w", "м": "m", "κ": "k", "Ь": "b", "ь": "b",
})
_BRAND_REFERENCE_PATH = Path(__file__).resolve().parents[3] / "modulePhishing" / "brand_domains.json"


def _registered_parts(host: str) -> tuple[str, str, str]:
    extracted = _EXTRACT(host)
    registered = (getattr(extracted, "top_domain_under_public_suffix", None)
                  or getattr(extracted, "registered_domain", None) or host)
    return extracted.domain.casefold(), extracted.suffix.casefold(), registered.casefold()


def _load_brand_reference() -> dict[str, str]:
    try:
        if _BRAND_REFERENCE_PATH.stat().st_size > 20_000:
            return {}
        with _BRAND_REFERENCE_PATH.open("r", encoding="utf-8") as file:
            raw = json.load(file)
        if not isinstance(raw, dict):
            return {}
        return {
            str(brand).casefold(): str(domain).casefold()
            for brand, domain in raw.items()
            if isinstance(brand, str) and not brand.startswith("_") and isinstance(domain, str)
        }
    except (OSError, ValueError, TypeError):
        return {}


BRAND_DOMAINS = _load_brand_reference()
_BRAND_LABELS = {
    brand: (brand if len(brand) >= 3 else _registered_parts(domain)[0])
    for brand, domain in BRAND_DOMAINS.items()
} if BRAND_DOMAINS else {}


def _skeleton(label: str) -> str:
    return unicodedata.normalize("NFKC", label).casefold().translate(_CONFUSABLES)


def _decode_idna_label(label: str) -> str:
    if label.casefold().startswith("xn--"):
        try:
            return label.encode("ascii").decode("idna")
        except UnicodeError:
            return label
    return label


def _brand_match(host: str, unicode_host: str, registered_domain: str) -> dict:
    extracted_host_labels = [label for label in host.split(".") if label]
    unicode_labels = [_decode_idna_label(label) for label in unicode_host.rstrip(".").split(".") if label]
    registrable_label, _, _ = _registered_parts(registered_domain)
    unicode_registrable_label = _decode_idna_label(registrable_label)
    candidate = {
        "brand": None,
        "match_type": None,
        "similarity": None,
        "reference_available": bool(BRAND_DOMAINS),
    }
    for brand, canonical_domain in BRAND_DOMAINS.items():
        brand_label = _BRAND_LABELS.get(brand, brand)
        canonical_host = canonical_domain.removeprefix("www.")
        # A known brand embedded in a subdomain while the registrable domain
        # belongs to another owner is useful evidence, but not proof.
        if registered_domain != canonical_host and any(
            label == brand_label or label == canonical_host for label in extracted_host_labels[:-2]
        ):
            return {**candidate, "brand": brand, "match_type": "brand_in_subdomain", "similarity": 1.0}

        if registered_domain == canonical_host:
            continue
        if len(brand_label) >= 5 and brand_label in registrable_label and registrable_label != brand_label:
            return {**candidate, "brand": brand, "match_type": "brand_in_domain_label", "similarity": round(SequenceMatcher(None, registrable_label, brand_label).ratio(), 3)}
        if any(_skeleton(label) == _skeleton(brand_label) and label.casefold() != brand_label
               for label in unicode_labels):
            return {**candidate, "brand": brand, "match_type": "homograph", "similarity": 1.0}
        if _skeleton(unicode_registrable_label) == _skeleton(brand_label) and unicode_registrable_label.casefold() != brand_label:
            return {**candidate, "brand": brand, "match_type": "homograph", "similarity": 1.0}

        # Report only close, plausible typo candidates. Very short labels and
        # generic substring matches are intentionally excluded.
        if len(brand_label) >= 5 and len(registrable_label) >= 5:
            similarity = SequenceMatcher(None, registrable_label, brand_label).ratio()
            max_distance = 1 if len(brand_label) < 8 else 2
            if similarity >= 0.78 and _edit_distance_at_most(registrable_label, brand_label, max_distance):
                return {**candidate, "brand": brand, "match_type": "typosquatting", "similarity": round(similarity, 3)}
    return candidate


def _edit_distance_at_most(left: str, right: str, limit: int) -> bool:
    if abs(len(left) - len(right)) > limit:
        return False
    previous = list(range(len(right) + 1))
    for row, char_left in enumerate(left, 1):
        current = [row]
        for column, char_right in enumerate(right, 1):
            current.append(min(
                current[column - 1] + 1,
                previous[column] + 1,
                previous[column - 1] + (char_left != char_right),
            ))
        if min(current) > limit:
            return False
        previous = current
    return previous[-1] <= limit


def extract_phishing_features(prepared: dict) -> dict:
    """Return stable URL/content/behavior feature groups without raw URL secrets."""
    url = urlsplit(prepared["url"])
    host = prepared["domain"]
    unicode_host = prepared.get("unicode_domain", host)
    _, suffix, registered_domain = _registered_parts(host)
    path = url.path or "/"
    raw_url_length = int(prepared["url_features"].get("original_url_length", len(prepared["url"])))
    path_length = int(prepared["url_features"].get("path_length", len(path)))
    path_depth = int(prepared["url_features"].get("path_depth", len([part for part in path.split("/") if part])))
    query_count = int(prepared["url_features"].get("query_parameter_count", 0))
    host_is_ip = prepared["url_features"].get("is_ip_address", False)
    ascii_labels = host.split(".")
    digit_count = sum(char.isdigit() for char in host)
    unusual_char_count = sum(not (char.isalnum() or char in ".-") for char in prepared.get("unicode_domain", host))
    unicode_or_punycode = any(ord(char) > 127 for char in unicode_host) or any(
        label.startswith("xn--") for label in ascii_labels
    )
    brand = _brand_match(host, unicode_host, registered_domain)
    url_features = {
        "url_length": max(0, min(4096, raw_url_length)),
        "domain_length": len(host),
        "registered_domain": registered_domain,
        "subdomain_count": max(0, len(host.split(".")) - len(registered_domain.split("."))),
        "subdomains": host[:-(len(registered_domain) + 1)] if host.endswith("." + registered_domain) else "",
        "tld": suffix,
        "path_length": max(0, min(4096, path_length)),
        "path_depth": max(0, min(128, path_depth)),
        "query_parameter_count": max(0, min(256, query_count)),
        "dot_count": host.count(".") + path.count("."),
        "hyphen_count": host.count("-") + path.count("-"),
        "special_character_count": max(0, min(4096, unusual_char_count + prepared["url_features"].get("special_character_count", 0))),
        "digit_ratio": round(digit_count / max(1, len(host)), 4),
        "is_ip_address": host_is_ip,
        "has_https": prepared["has_https"],
        "has_at_symbol": prepared["url_features"].get("has_at_symbol", False),
        "has_url_credentials": prepared["url_features"].get("has_url_credentials", False),
        "is_shortener": registered_domain in _SHORTENERS,
        "has_unicode_or_punycode": unicode_or_punycode,
        "contains_punycode": any(label.startswith("xn--") for label in ascii_labels),
        "brand_match": brand,
    }
    public_url_feed = lookup_public_url(
        prepared.get("model_url") or prepared.get("url", ""),
        get_settings(),
    )

    content = prepared["content_features"]
    title = content["title"]
    visible_text = content["visible_text"] or content["content_text"]
    text = f"{title} {visible_text}".casefold()
    keyword_terms = {
        "login": ("login", "log in", "sign in", "account login", "password", "passcode", "mật khẩu", "mat khau", "đăng nhập", "dang nhap"),
        "account_verification": ("verify your account", "verify account", "verify your identity", "confirm your account", "confirm identity", "xác minh tài khoản", "xac minh tai khoan", "xác minh danh tính", "xác thực tài khoản"),
        "otp": ("otp", "one-time password", "one time password", "verification code", "mã otp", "ma otp", "mã xác minh", "ma xac minh"),
        "banking_payment": ("bank", "banking", "payment", "transaction", "credit card", "debit card", "ngân hàng", "ngan hang", "thanh toán", "thanh toan", "giao dịch", "giao dich"),
        "urgency_threat": ("urgent", "immediately", "act now", "account suspended", "will be locked", "limited time", "khẩn cấp", "khan cap", "ngay lập tức", "ngay lap tuc", "bị khóa", "bi khoa"),
        "prize_reward": ("you won", "claim your prize", "prize", "reward", "giveaway", "nhận thưởng", "nhan thuong", "trúng thưởng", "trung thuong", "quà tặng", "qua tang"),
    }
    keyword_matches = {
        category: sorted({term for term in terms if term in text})
        for category, terms in keyword_terms.items()
    }

    link_hosts = sorted({link["host"] for link in content["links"] if link.get("host")})[:30]
    mentioned_brands = [brand_name for brand_name in BRAND_DOMAINS if brand_name in text]
    page_registered_domain = registered_domain
    external_hosts = [link_host for link_host in link_hosts if _registered_parts(link_host)[2] != page_registered_domain]
    behavior = prepared["behavior_features"]
    external_form_count = min(100, sum(
        1 for form in content["forms"]
        if form.get("action_host") and _registered_parts(form["action_host"])[2] != page_registered_domain
    ))
    external_password_form_count = min(100, sum(
        1 for form in content["forms"]
        if form.get("has_password") and form.get("action_host")
        and _registered_parts(form["action_host"])[2] != page_registered_domain
    ))
    external_sensitive_form_count = min(100, sum(
        1 for form in content["forms"]
        if form.get("has_sensitive_field") and form.get("action_host")
        and _registered_parts(form["action_host"])[2] != page_registered_domain
    ))
    refresh_domains = sorted({
        _registered_parts(target)[2] for target in behavior.get("meta_refresh_target_domains", []) if target
    })[:10]
    behavior_features = {
        **behavior,
        "external_link_count": content["external_link_count"],
        "external_link_domains": external_hosts[:10],
        "external_form_count": external_form_count,
        "external_password_form_count": external_password_form_count,
        "external_sensitive_form_count": external_sensitive_form_count,
        "password_form_count": content["password_form_count"],
        "sensitive_field_form_count": sum(bool(form.get("has_sensitive_field")) for form in content["forms"]),
        "meta_refresh_count": min(50, int(behavior.get("meta_refresh_count", 0))),
        "meta_refresh_target_domains": refresh_domains,
        "brand_mentions": mentioned_brands[:10],
    }
    return {
        "feature_schema_version": "phishing_features_v1",
        "url": prepared["safe_url"],
        "domain": host,
        "url_features": url_features,
        "public_url_feed": public_url_feed,
        "content_features": {
            "title": title,
            "text_length": content["text_length"],
            "form_count": content["form_count"],
            "password_form_count": content["password_form_count"],
            "external_link_count": content["external_link_count"],
            "script_count": content["script_count"],
            "iframe_count": content["iframe_count"],
            "has_favicon": content["has_favicon"],
            "keyword_categories": {key: {"count": len(value), "matches": value} for key, value in keyword_matches.items()},
            "brand_mentions": mentioned_brands[:10],
            "forms": content["forms"],
            "links": content["links"],
            # Text is transient adapter input only; omitted from API output and
            # never saved by this pipeline.
            "visible_text": visible_text,
        },
        "behavior_features": behavior_features,
    }
