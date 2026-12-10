"""DOM relation evidence graph and rule-based Deepfake–Phishing fusion."""
from __future__ import annotations

import re

from config import get_settings

_SENSITIVE_ACTION = re.compile(
    r"\b(log\s*in|sign\s*in|verify|verification|password|passcode|otp|wallet|"
    r"payment|pay|transfer|claim|withdraw|bank|account|login|confirm|unlock)\b|"
    r"đăng nhập|xác minh|mật khẩu|mã otp|mã xác thực|ví điện tử|thanh toán|"
    r"chuyển tiền|nhận thưởng|rút tiền|tài khoản|xác nhận|mở khóa",
    re.IGNORECASE,
)
_ATTACHED_CONTEXT = {"FIGCAPTION", "ALT"}
_GENERIC_ALT_TOKENS = {
    "img", "image", "photo", "picture", "pic", "avatar", "icon",
    "logo", "banner", "thumb", "thumbnail", "untitled", "none",
    "ảnh", "hình", "hình ảnh", "biểu tượng",
}


def _has_meaningful_context(context_source: str, context_text: str) -> bool:
    """Reject empty or generic placeholder alt attributes from escalating strength."""
    cleaned = " ".join(str(context_text or "").split()).strip()
    alnum = re.sub(r"[\W_]+", "", cleaned, flags=re.UNICODE)
    if len(alnum) < 3:
        return False
    if context_source == "ALT" and cleaned.casefold() in _GENERIC_ALT_TOKENS:
        return False
    return True


def _relation_strength(dom_relation: str, context_source: str, context_text: str = "") -> str:
    """Return an ordinal structural level, never a probability or semantic claim."""
    if dom_relation == "DIRECT_IMAGE_ACTION":
        return "STRONG"
    if dom_relation == "SAME_SEMANTIC_CONTAINER":
        if context_source in _ATTACHED_CONTEXT and _has_meaningful_context(context_source, context_text):
            return "STRONG"
        return "MODERATE"
    if dom_relation == "SAME_PARENT":
        return "WEAK"
    return "NONE"


def _build_evidence_graph(media_id: str, relation: dict, deepfake_flag: bool,
                          page_flag: bool, sensitive_action: bool) -> dict:
    """Expose the structural evidence path used by the decision rule."""
    dom_relation = str(relation.get("dom_relation") or "NONE")
    context_source = str(relation.get("context_source") or "NONE")
    nodes = [
        {"id": f"page:{media_id}", "type": "webpage", "phishing_flag": bool(page_flag)},
        {"id": f"image:{media_id}", "type": "image", "deepfake_flag": bool(deepfake_flag)},
        {"id": f"context:{media_id}", "type": "near_image_context", "source": context_source},
        {"id": f"action:{media_id}", "type": "dom_action", "sensitive_flag": bool(sensitive_action)},
    ]
    edges = [{"source": f"page:{media_id}", "target": f"action:{media_id}",
              "type": "PAGE_CONTAINS_SENSITIVE_ACTION",
              "evidence": "CTA_KEYWORD_RULE" if sensitive_action else "NOT_SENSITIVE"}]
    if context_source != "NONE":
        edges.append({"source": f"image:{media_id}", "target": f"context:{media_id}",
                      "type": "IMAGE_CONTEXT", "evidence": context_source})
    if dom_relation != "NONE":
        edges.append({"source": f"image:{media_id}", "target": f"action:{media_id}",
                      "type": "DOM_RELATION", "evidence": dom_relation})
    if dom_relation == "SAME_SEMANTIC_CONTAINER" and context_source != "NONE":
        edges.append({"source": f"context:{media_id}", "target": f"action:{media_id}",
                      "type": "SHARED_SEMANTIC_CONTAINER", "evidence": str(relation.get("dom_container_type") or "unknown")})
    return {"nodes": nodes, "edges": edges}


def fuse_multimodal_evidence(phishing_response: dict, deepfake_response: dict,
                             media_relation: dict) -> dict:
    """Fuse branch flags with typed DOM evidence; output categorical decisions only."""
    page_class = str(phishing_response.get("classification") or "").upper()
    heuristic = phishing_response.get("heuristic_analysis") or {}
    risk_level = str(heuristic.get("risk_level") or "").upper()
    page_flag = (
        page_class in {"PHISHING", "MALICIOUS", "SUSPICIOUS", "SCAM", "FRAUD"}
        or bool(heuristic.get("public_url_feed_match"))
        or risk_level in {"HIGH", "CRITICAL"}
    )
    threshold = float(get_settings().deepfake_threshold) * 100.0
    media_results = {
        str(item.get("id")): item for item in deepfake_response.get("items", [])
        if isinstance(item, dict)
    }
    completed_media_count = sum(item.get("status") == "COMPLETED" for item in media_results.values())
    relations = {str(item.get("media_id")): item for item in media_relation.get("findings", [])}
    media_evidence = []

    for media_id, result in media_results.items():
        if result.get("status") != "COMPLETED":
            continue
        label = str(result.get("classification") or "").upper()
        score = result.get("deepfake_score")
        is_fake = label in {"DEEPFAKE", "FAKE", "MANIPULATED", "AI_GENERATED"}
        if score is not None:
            try:
                is_fake = is_fake or float(score) >= threshold
            except (TypeError, ValueError):
                pass

        relation = relations.get(media_id, {})
        action = str(relation.get("action_text") or "")
        dom_link = str(relation.get("dom_relation") or "NONE")
        context_source = str(relation.get("context_source") or "NONE")
        relation_strength = _relation_strength(dom_link, context_source, str(relation.get("context_text") or ""))
        sensitive_action = bool(_SENSITIVE_ACTION.search(action))
        graph = _build_evidence_graph(media_id, relation, is_fake, page_flag, sensitive_action)

        if is_fake and page_flag and sensitive_action and relation_strength == "STRONG":
            decision = "STRUCTURAL_CONVERGENCE"
        elif is_fake and page_flag and sensitive_action and relation_strength in {"MODERATE", "WEAK"}:
            decision = "REVIEW_RELATIONAL_SUPPORT"
        elif is_fake and page_flag:
            decision = "BRANCH_CONVERGENCE_NO_LINKED_ACTION"
        else:
            decision = "NO_JOINT_SUPPORT"

        media_evidence.append({
            "media_id": media_id,
            "deepfake_classification": label or None,
            "deepfake_score": score,
            "deepfake_flag": bool(is_fake),
            "page_phishing_flag": bool(page_flag),
            "dom_link": dom_link,
            "dom_container_type": relation.get("dom_container_type"),
            "context_source": context_source,
            "context_text": relation.get("context_text", ""),
            "action_text": action,
            "sensitive_action_flag": sensitive_action,
            "relation_strength": relation_strength,
            "relation_strength_type": "ORDINAL_DOM_EVIDENCE_NOT_CONFIDENCE",
            "evidence_graph": graph,
            "decision": decision,
        })

    decisions = {row["decision"] for row in media_evidence}
    if "STRUCTURAL_CONVERGENCE" in decisions:
        level = "STRUCTURAL_CONVERGENCE"
    elif "REVIEW_RELATIONAL_SUPPORT" in decisions:
        level = "REVIEW_RELATIONAL_SUPPORT"
    elif "BRANCH_CONVERGENCE_NO_LINKED_ACTION" in decisions:
        level = "BRANCH_CONVERGENCE"
    elif page_flag or any(row["deepfake_flag"] for row in media_evidence):
        level = "SINGLE_MODALITY_SIGNAL"
    else:
        level = "NO_CONVERGING_EVIDENCE"

    return {
        "method": "DOM_RELATION_EVIDENCE_GRAPH_RULES_V1",
        "score_type": "CATEGORICAL_STRUCTURAL_EVIDENCE_NOT_PROBABILITY",
        "calibrated": False,
        "decision": level,
        "components": {
            "phishing_classification": page_class or None,
            "phishing_status": phishing_response.get("status"),
            "phishing_heuristic_risk": risk_level or None,
            "public_url_feed_match": bool(heuristic.get("public_url_feed_match")),
            "page_phishing_flag": bool(page_flag),
            "media_results_count": len(media_results),
            "media_completed_count": completed_media_count,
            "relation_method": media_relation.get("method", "DOM_RELATION_EVIDENCE_GRAPH_RULES_V1"),
        },
        "media_evidence": media_evidence,
        "rule": "Kết hợp cờ Deepfake và Phishing với đường bằng chứng DOM có mức mạnh/vừa/yếu. Mức mạnh cần liên kết ảnh–hành động trực tiếp hoặc cùng khối ngữ nghĩa có caption/alt; mức vừa/yếu chỉ trả về xem xét, không khẳng định quan hệ ngữ nghĩa.",
        "limitation": "Các mức quan hệ phản ánh cấu trúc DOM và nguồn ngữ cảnh, không xác minh nội dung caption, danh tính người trong ảnh hoặc quan hệ nhân quả. Không tạo xác suất fusion.",
    }


async def inspect_media_relations(media: list[dict], deepfake_response: dict) -> dict:
    """Extract per-image DOM edges; no image-text model is required or loaded."""
    completed = {
        str(item.get("id")): item for item in deepfake_response.get("items", [])
        if isinstance(item, dict) and item.get("status") == "COMPLETED"
    }
    findings = []
    for item in media[:10]:
        identity = str(item.get("id", ""))
        context = str(item.get("context_text") or "").strip()[:240]
        action = str(item.get("action_text") or "").strip()[:400]
        dom_relation = str(item.get("dom_relation") or "").strip().upper()
        if dom_relation not in {"DIRECT_IMAGE_ACTION", "SAME_SEMANTIC_CONTAINER", "SAME_PARENT", "NONE"}:
            dom_relation = "SAME_SEMANTIC_CONTAINER" if item.get("same_action_container") and action else "NONE"
        if not action and dom_relation != "DIRECT_IMAGE_ACTION":
            dom_relation = "NONE"
        context_source = str(item.get("context_source") or "NONE").strip().upper()
        if context_source not in {"FIGCAPTION", "ALT", "NEARBY_TEXT", "NONE"}:
            context_source = "NONE"
        strength = _relation_strength(dom_relation, context_source, context)
        edges = []
        if context:
            edges.append({"source": f"image:{identity}", "target": f"context:{identity}",
                          "type": "IMAGE_CONTEXT", "evidence": context_source})
        if dom_relation != "NONE":
            edges.append({"source": f"image:{identity}", "target": f"action:{identity}",
                          "type": "DOM_RELATION", "evidence": dom_relation})
        if dom_relation == "SAME_SEMANTIC_CONTAINER":
            edges.append({"source": f"context:{identity}", "target": f"action:{identity}",
                          "type": "SHARED_SEMANTIC_CONTAINER",
                          "evidence": str(item.get("dom_container_type") or "unknown")})
        findings.append({
            "media_id": identity,
            "context_text": context,
            "context_source": context_source,
            "action_text": action,
            "dom_relation": dom_relation,
            "dom_container_type": str(item.get("dom_container_type") or "unknown"),
            "direct_action_link": bool(item.get("direct_action_link")),
            "relation_strength": strength,
            "relation_strength_type": "ORDINAL_DOM_EVIDENCE_NOT_CONFIDENCE",
            "deepfake_result_available": identity in completed,
            "evidence_graph": {"nodes": [
                {"id": f"image:{identity}", "type": "image"},
                {"id": f"context:{identity}", "type": "near_image_context", "source": context_source},
                {"id": f"action:{identity}", "type": "dom_action"},
            ], "edges": edges},
        })
    return {
        "method": "DOM_RELATION_EVIDENCE_GRAPH_RULES_V1",
        "model": None,
        "score_type": None,
        "findings": findings,
        "limitation": "DOM proximity and attached captions are structural cues; they do not establish semantic endorsement.",
    }
