"""Transparent provisional rule indicators, separate from model scores."""
from __future__ import annotations

from schemas.phishing import HeuristicAssessment, PhishingRiskIndicator
from services.pipelines.phishing_features import BRAND_DOMAINS


DEFAULT_RULE_POINTS = {
    "public_url_feed_match": 100,
    "url_long": 2, "url_very_long": 5, "long_domain": 2, "high_digit_ratio": 3,
    "many_hyphens": 2, "special_characters": 2, "many_query_parameters": 2,
    "ip_address": 8, "at_symbol": 10,
    "many_subdomains": 3, "shortener": 2, "http_only": 1,
    "unicode_domain": 3, "typosquatting": 22, "homograph": 28,
    "brand_in_subdomain": 18, "brand_in_domain_label": 15,
    "keyword_login": 1, "keyword_verification": 2,
    "keyword_otp": 3, "keyword_banking_payment": 2, "keyword_urgency": 2,
    "keyword_prize": 2, "password_form": 2, "external_form": 5,
    "external_sensitive_form": 12,
    "external_password_form": 20, "cross_domain_refresh": 5,
    "brand_form_mismatch": 8,
}

_DISCLAIMER = (
    "Đây là mức cảnh báo sơ bộ dựa trên các dấu hiệu quy tắc, không phải dự đoán của mô hình AI "
    "hay xác suất lừa đảo; điểm thấp không đồng nghĩa trang web chắc chắn an toàn."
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
    public_feed = features.get("public_url_feed", {})
    feed_status = str(public_feed.get("status", "NOT_CONFIGURED"))
    feed_updated_at = public_feed.get("updated_at_utc")

    if public_feed.get("match"):
        indicators.append(_indicator(
            "PUBLIC_FEED_EXACT_URL", "known_phishing_url", "URL khớp danh sách lừa đảo công khai",
            "URL khớp chính xác theo tên miền, đường dẫn và tham số với một mục trong OpenPhish Community Feed còn hạn.",
            "OPENPHISH_COMMUNITY", [
                "Đối chiếu chính xác tên miền/đường dẫn/tham số; bỏ qua giao thức và fragment, không suy đoán theo tên miền gần giống.",
                f"Dữ liệu đối chiếu cập nhật lúc {feed_updated_at or 'không rõ'} UTC.",
            ], points["public_url_feed_match"],
            "Không nhập mật khẩu, mã OTP hoặc thông tin thanh toán. Hãy mở trang chính thức bằng dấu trang đã lưu.",
            "critical",
        ))

    url_evidence: list[str] = []
    url_points = 0
    if url["url_length"] >= 180:
        url_points += points["url_very_long"]
        url_evidence.append(f"Địa chỉ web rất dài: {url['url_length']} ký tự (ngưỡng ≥ 180).")
    elif url["url_length"] >= 100:
        url_points += points["url_long"]
        url_evidence.append(f"Địa chỉ web dài {url['url_length']} ký tự (ngưỡng ≥ 100).")
    if url["domain_length"] >= 50:
        url_points += points["long_domain"]
        url_evidence.append(f"Tên miền dài {url['domain_length']} ký tự (ngưỡng ≥ 50).")
    if url["domain_length"] >= 12 and url["digit_ratio"] >= 0.35:
        url_points += points["high_digit_ratio"]
        url_evidence.append(f"Tỷ lệ chữ số trong tên miền cao: {url['digit_ratio']:.1%} (ngưỡng ≥ 35%).")
    if url["hyphen_count"] >= 4:
        url_points += points["many_hyphens"]
        url_evidence.append(f"Địa chỉ chứa nhiều dấu gạch nối: {url['hyphen_count']} dấu (ngưỡng ≥ 4).")
    if url["special_character_count"] >= 3:
        url_points += points["special_characters"]
        url_evidence.append(f"Địa chỉ chứa {url['special_character_count']} ký tự đặc biệt bất thường (ngưỡng ≥ 3).")
    if url["query_parameter_count"] >= 8:
        url_points += points["many_query_parameters"]
        url_evidence.append(f"Địa chỉ có nhiều tham số truy vấn: {url['query_parameter_count']} tham số (ngưỡng ≥ 8).")
    if url["is_ip_address"]:
        url_points += points["ip_address"]
        url_evidence.append("Trang dùng trực tiếp địa chỉ IP thay vì tên miền thông thường.")
    if url["has_at_symbol"] or url["has_url_credentials"]:
        url_points += points["at_symbol"]
        url_evidence.append("Địa chỉ có chứa ký tự '@' hoặc thông tin đăng nhập nhúng trong URL.")
    if url["subdomain_count"] >= 3:
        url_points += points["many_subdomains"]
        url_evidence.append(f"Tên miền có {url['subdomain_count']} cấp tên miền phụ.")
    if url["is_shortener"]:
        url_points += points["shortener"]
        url_evidence.append("Tên miền thuộc dịch vụ rút gọn liên kết, có thể che giấu đích đến thật.")
    if not url["has_https"]:
        url_points += points["http_only"]
        url_evidence.append("Trang dùng giao thức HTTP chưa mã hóa thay vì HTTPS.")
    if url["has_unicode_or_punycode"]:
        url_points += points["unicode_domain"]
        url_evidence.append("Tên miền chứa ký tự Unicode hoặc mã hóa Punycode (cần kiểm tra ký tự giả mạo).")
    url_points = min(15, url_points)
    if url_evidence:
        indicators.append(_indicator(
            "URL_STRUCTURE", "url_structure", "Cấu trúc địa chỉ web cần lưu ý",
            "Địa chỉ web có một số đặc điểm cấu trúc thường gặp ở liên kết đáng ngờ (cũng có thể xuất hiện ở trang hợp lệ).",
            "URL", url_evidence, url_points,
            "Kiểm tra kỹ tên miền chính xác và ưu tiên tự gõ hoặc mở trang từ dấu trang chính thức.",
            "high" if url_points >= 18 else "low",
        ))

    brand = url["brand_match"]
    match_type = brand.get("match_type")
    if match_type:
        brand_name = brand.get("brand") or "một thương hiệu quen thuộc"
        rule_key = {"typosquatting": "typosquatting", "homograph": "homograph",
                    "brand_in_subdomain": "brand_in_subdomain",
                    "brand_in_domain_label": "brand_in_domain_label"}[match_type]
        descriptions = {
            "typosquatting": "Tên miền rất giống tên miền thương hiệu chính thức (sai lệch một vài ký tự).",
            "homograph": "Tên miền dùng ký tự Unicode/Punycode dễ gây nhầm lẫn về mặt thị giác với tên thương hiệu.",
            "brand_in_subdomain": "Tên thương hiệu xuất hiện ở phần tên miền phụ trong khi tên miền gốc lại thuộc bên khác.",
            "brand_in_domain_label": "Tên miền gốc chứa tên thương hiệu kèm thêm các ký tự khác.",
        }
        indicators.append(_indicator(
            "BRAND_" + match_type.upper(), "brand_impersonation", "Nghi vấn mạo danh tên miền thương hiệu",
            descriptions[match_type], "URL", [f"Thương hiệu đối chiếu: {brand_name}.", f"Kiểu trùng khớp: {match_type}."],
            points[rule_key], "Hãy truy cập qua tên miền chính thức đã xác minh của thương hiệu; không nhập mật khẩu tại đây.", "high",
        ))

    categories = content["keyword_categories"]
    content_evidence = []
    content_points = 0
    keyword_rules = (
        ("login", "keyword_login", "Từ ngữ đăng nhập", 5),
        ("account_verification", "keyword_verification", "Yêu cầu xác minh tài khoản", 7),
        ("otp", "keyword_otp", "Yêu cầu mã OTP / xác thực", 12),
        ("banking_payment", "keyword_banking_payment", "Nội dung ngân hàng / thanh toán", 6),
        ("urgency_threat", "keyword_urgency", "Ngôn từ khẩn cấp / đe dọa", 7),
        ("prize_reward", "keyword_prize", "Thông báo trúng thưởng / quà tặng", 8),
    )
    for category, rule_key, label, default_points in keyword_rules:
        matches = categories.get(category, {}).get("matches", [])
        if matches:
            content_points += points.get(rule_key, default_points)
            content_evidence.append(f"{label}: {', '.join(matches[:4])}.")
    content_points = min(12, content_points)
    if content_evidence:
        indicators.append(_indicator(
            "CONTENT_LURE", "content_lure", "Nội dung có từ ngữ nhạy cảm hoặc thúc giục",
            "Trang chứa các cụm từ thường xuất hiện trong thông báo đăng nhập, xác minh hoặc thúc giục hành động.",
            "CONTENT", content_evidence, content_points,
            "Xác nhận lại yêu cầu qua kênh chính thức trước khi cung cấp mã OTP hoặc thông tin thanh toán.",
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
        form_evidence.append(f"Có {external_password_forms} biểu mẫu mật khẩu gửi dữ liệu sang tên miền khác.")
    elif external_sensitive_forms:
        form_points = points["external_sensitive_form"]
        form_evidence.append(f"Có {external_sensitive_forms} biểu mẫu (email/SĐT/thẻ) gửi dữ liệu sang tên miền khác.")
    elif external_forms:
        form_points = points["external_form"]
        form_evidence.append(f"Có {external_forms} biểu mẫu gửi dữ liệu tới một tên miền khác với trang hiện tại.")
    elif password_forms:
        form_points = points["password_form"]
        form_evidence.append(f"Trang có {password_forms} biểu mẫu nhập mật khẩu (gửi về cùng tên miền).")
    if form_evidence:
        indicators.append(_indicator(
            "FORM_COLLECTION", "credential_collection", "Biểu mẫu thu thập thông tin đăng nhập",
            "Chỉ kiểm tra cấu trúc và đích gửi của biểu mẫu; tiện ích không đọc dữ liệu bạn gõ vào.",
            "BEHAVIOR", form_evidence, form_points,
            "Chỉ nhập mật khẩu hoặc thông tin nhạy cảm trên đúng tên miền chính thức của dịch vụ.", "high" if form_points >= 20 else "low",
        ))

    refresh_count = int(behavior.get("meta_refresh_count", 0))
    refresh_targets = behavior.get("meta_refresh_target_domains", [])
    if refresh_count and any(target != features["url_features"]["registered_domain"] for target in refresh_targets):
        indicators.append(_indicator(
            "CROSS_DOMAIN_REFRESH", "redirect_behavior", "Khai báo chuyển hướng sang tên miền khác",
            "Trang có thẻ meta-refresh trỏ sang tên miền khác (máy chủ không tự động truy cập đích chuyển hướng).",
            "BEHAVIOR", [f"Số thẻ chuyển hướng: {refresh_count}.", f"Tên miền đích: {', '.join(refresh_targets[:4])}."],
            points["cross_domain_refresh"], "Kiểm tra kỹ tên miền đích trước khi tiếp tục thao tác.", "high",
        ))

    brand_mentions = set(behavior.get("brand_mentions", []))
    if brand_mentions and (password_forms or external_forms):
        mention = sorted(brand_mentions)[0]
        canonical = BRAND_DOMAINS.get(mention)
        current = features["url_features"]["registered_domain"]
        if canonical and current != canonical:
            indicators.append(_indicator(
                "BRAND_FORM_MISMATCH", "brand_content_mismatch", "Nhắc tới thương hiệu nhưng thu thập dữ liệu trên tên miền lạ",
                "Nội dung trang nhắc tới một thương hiệu quen thuộc trong khi có biểu mẫu thu thập dữ liệu trên tên miền khác.",
                "CONTENT+BEHAVIOR", [f"Thương hiệu được nhắc: {mention}.", f"Tên miền hiện tại: {current}."],
                points["brand_form_mismatch"], "Kiểm tra lại qua trang web chính thức của thương hiệu trước khi gửi thông tin.", "high",
            ))

    total = min(100, sum(item.points for item in indicators))
    medium = int(getattr(settings, "phishing_risk_medium", 20))
    high = int(getattr(settings, "phishing_risk_high", 40))
    critical = int(getattr(settings, "phishing_risk_critical", 70))
    risk_level = "CRITICAL" if total >= critical else "HIGH" if total >= high else "MEDIUM" if total >= medium else "LOW"
    recommendations = list(dict.fromkeys(item.recommendation for item in indicators))
    if not recommendations:
        recommendations = ["Chưa phát hiện dấu hiệu vi phạm quy tắc cơ bản từ dữ liệu thu thập được. Vẫn nên giữ thói quen kiểm tra kỹ tên miền trước khi đăng nhập."]
    assessment = HeuristicAssessment(
        status="HEURISTIC_ONLY", score=total, risk_level=risk_level, is_probability=False,
        provisional=True,
        method="Tổng hợp nhóm dấu hiệu quy tắc (giảm trọng số tín hiệu yếu) và đối chiếu chính xác feed OpenPhish cục bộ",
        calculation="min(100, tổng điểm các nhóm dấu hiệu; cấu trúc URL tối đa 15 điểm, từ khóa nội dung tối đa 12 điểm, khớp feed công khai nhận 100 điểm)",
        thresholds={"medium": medium, "high": high, "critical": critical},
        disclaimer=_DISCLAIMER, recommendations=recommendations,
        public_url_feed_status=feed_status,
        public_url_feed_updated_at_utc=feed_updated_at,
        public_url_feed_match=bool(public_feed.get("match")),
        public_url_feed_entries=int(public_feed.get("entry_count", 0) or 0),
    )
    return indicators, assessment
