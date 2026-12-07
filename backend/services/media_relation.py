"""SigLIP2 plus DOM cues and rule-based multimodal evidence fusion."""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path
import re
from threading import Lock

import numpy as np

from config import get_settings
from services.deepfake_service import download_image

logger = logging.getLogger(__name__)
_model = None
_tokenizer = None
_model_path = None
_lock = Lock()
_SENSITIVE_ACTION = re.compile(
    r"\b(log\s*in|sign\s*in|verify|verification|password|passcode|otp|wallet|"
    r"payment|pay|transfer|claim|withdraw|bank|account|login|confirm|unlock)\b|"
    r"đăng nhập|xác minh|mật khẩu|mã otp|mã xác thực|ví điện tử|thanh toán|"
    r"chuyển tiền|nhận thưởng|rút tiền|tài khoản|xác nhận|mở khóa",
    re.IGNORECASE,
)


def _siglip_logit(image: np.ndarray, caption: str, path: Path) -> float:
    global _model, _tokenizer, _model_path
    with _lock:
        if _model_path != path:
            import keras_hub
            import sentencepiece

            _model = keras_hub.models.SigLIPBackbone.from_preset(str(path))
            _tokenizer = sentencepiece.SentencePieceProcessor(
                model_file=str(path / "assets" / "tokenizer" / "vocabulary.spm"),
            )
            _model_path = path
        from PIL import Image
        import re

        text = caption.lower()
        text = re.sub(r"!|\"|#|\$|%|&|\\|'|\(|\)|\*|\+|,|-|\.|/|:|;|<|=|>|\?|@|\[|\]|\^|_|`|\{|\||}|~", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        end_id = int(_tokenizer.piece_to_id("</s>"))
        token_ids = _tokenizer.encode(text, out_type=int)[:63] + [end_id]
        token_ids = token_ids + [end_id] * (64 - len(token_ids))
        resized = Image.fromarray(image.astype(np.uint8)).resize((224, 224), Image.Resampling.BICUBIC)
        pixels = np.asarray(resized, dtype=np.float32) * (2.0 / 255.0) - 1.0
        output = _model({
            "images": pixels[None, ...],
            "token_ids": np.asarray([token_ids], dtype=np.int32),
        }, training=False)
        return float(np.asarray(output["vision_logits"])[0, 0])


def fuse_multimodal_evidence(phishing_response: dict, deepfake_response: dict,
                             media_relation: dict) -> dict:
    """Apply an explicit, non-probabilistic rule fusion across page, image, text and DOM."""
    page_class = str(phishing_response.get("classification") or "").upper()
    heuristic = phishing_response.get("heuristic_analysis") or {}
    risk_level = str(heuristic.get("risk_level") or "").upper()
    page_flag = (
        page_class in {"PHISHING", "MALICIOUS", "SUSPICIOUS", "SCAM", "FRAUD"}
        or bool(heuristic.get("public_url_feed_match"))
        or risk_level in {"HIGH", "CRITICAL"}
    )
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
                is_fake = is_fake or float(score) >= float(get_settings().deepfake_threshold) * 100
            except (TypeError, ValueError):
                pass
        relation = relations.get(media_id, {})
        action = str(relation.get("action_text") or "")
        linked = relation.get("dom_relation") == "SAME_CONTAINER"
        sensitive_action = bool(_SENSITIVE_ACTION.search(action))
        logit = relation.get("alignment_logit")
        semantic_match = bool(float(logit) > 0) if logit is not None else None
        if is_fake and page_flag and linked and sensitive_action and semantic_match is True:
            decision = "MULTIMODAL_CONVERGENCE"
        elif is_fake and page_flag and linked and sensitive_action and semantic_match is False:
            decision = "CAPTION_MISMATCH"
        elif is_fake and page_flag and linked and sensitive_action:
            decision = "STRUCTURAL_CONVERGENCE_SIGLIP_UNAVAILABLE"
        elif is_fake and page_flag:
            decision = "BRANCH_CONVERGENCE_NO_LINKED_ACTION"
        else:
            decision = "NO_JOINT_SUPPORT"
        media_evidence.append({
            "media_id": media_id,
            "deepfake_classification": label or None,
            "deepfake_score": score,
            "deepfake_flag": bool(is_fake),
            "dom_link": relation.get("dom_relation", "NOT_AVAILABLE"),
            "action_text": action,
            "sensitive_action_flag": sensitive_action,
            "image_text_logit": logit,
            "image_text_match": semantic_match,
            "decision": decision,
        })
    if any(row["decision"] == "MULTIMODAL_CONVERGENCE" for row in media_evidence):
        level = "MULTIMODAL_CONVERGENCE"
    elif any(row["decision"] == "STRUCTURAL_CONVERGENCE_SIGLIP_UNAVAILABLE" for row in media_evidence):
        level = "STRUCTURAL_CONVERGENCE"
    elif any(row["decision"] == "CAPTION_MISMATCH" for row in media_evidence):
        level = "PARTIAL_CONVERGENCE_CAPTION_MISMATCH"
    elif any(row["decision"] == "BRANCH_CONVERGENCE_NO_LINKED_ACTION" for row in media_evidence):
        level = "BRANCH_CONVERGENCE"
    elif page_flag or any(row["deepfake_flag"] for row in media_evidence):
        level = "SINGLE_MODALITY_SIGNAL"
    else:
        level = "NO_CONVERGING_EVIDENCE"
    return {
        "method": "RULE_BASED_MULTIMODAL_EVIDENCE_FUSION",
        "score_type": "CATEGORICAL_HEURISTIC_NOT_PROBABILITY",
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
            "method_for_image_text": media_relation.get("method", "DOM_HEURISTIC"),
        },
        "media_evidence": media_evidence,
        "rule": "Chỉ hội tụ đa phương thức khi trang có tín hiệu phishing, ảnh có tín hiệu deepfake, ảnh cùng khối DOM với hành động nhạy cảm và logit SigLIP2 ảnh–chú thích > 0. Khi thiếu logit, chỉ trả hội tụ cấu trúc.",
        "limitation": "Các luật và logit ảnh–chữ chưa được hiệu chuẩn trên tập trang–media ghép cặp; đây là mức hội tụ bằng chứng, không phải xác suất hay kết luận nhân quả.",
    }


async def inspect_media_relations(media: list[dict], deepfake_response: dict) -> dict:
    """Run optional SigLIP2 for descriptive captions; keep DOM evidence independently."""
    settings = get_settings()
    preset = settings.siglip2_model_dir
    enabled = preset.is_dir() and (preset / "config.json").is_file() and (preset / "model.weights.h5").is_file()
    completed = {
        str(item.get("id")): item for item in deepfake_response.get("items", [])
        if isinstance(item, dict) and item.get("status") == "COMPLETED"
    }
    findings = []
    model_calls = 0
    for item in media[:10]:
        identity = str(item.get("id", ""))
        context = str(item.get("context_text") or "").strip()[:240]
        action = str(item.get("action_text") or "").strip()[:120]
        linked = bool(item.get("same_action_container")) and bool(action)
        finding = {
            "media_id": identity,
            "context_text": context,
            "action_text": action,
            "dom_relation": "SAME_CONTAINER" if linked else "NO_ACTION_LINK",
            "alignment_status": "NOT_RUN",
            "alignment_logit": None,
        }
        if enabled and context and identity in completed and model_calls >= 2:
            finding["alignment_status"] = "SKIPPED_LIMIT"
        elif enabled and context and identity in completed:
            model_calls += 1
            image = await download_image(str(item.get("src") or ""))
            if image is None:
                finding["alignment_status"] = "IMAGE_UNAVAILABLE"
            else:
                try:
                    logit = await asyncio.to_thread(_siglip_logit, image, context, preset)
                    if np.isfinite(logit):
                        finding["alignment_logit"] = round(logit, 4)
                        finding["alignment_status"] = "AVAILABLE"
                    else:
                        finding["alignment_status"] = "MODEL_ERROR"
                except Exception:
                    logger.exception("SigLIP2 image-text alignment failed")
                    finding["alignment_status"] = "MODEL_ERROR"
        findings.append(finding)
    return {
        "method": "SIGLIP2_PLUS_DOM" if enabled else "DOM_HEURISTIC",
        "model": "siglip2_base_patch16_224" if enabled else None,
        "score_type": "UNVALIDATED_IMAGE_TEXT_LOGIT" if enabled else None,
        "findings": findings,
        "limitation": "Caption similarity and DOM proximity do not establish that a manipulated image supports a phishing action.",
    }
