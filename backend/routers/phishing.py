"""
DeepGuard AI — Phishing Router
POST /api/v1/phishing/analyze
"""
import logging
from fastapi import APIRouter, HTTPException

from schemas.phishing import PhishingRequest, PhishingResponse
from services.phishing_service import analyze_phishing

router = APIRouter(prefix="/api/v1/phishing", tags=["phishing"])
logger = logging.getLogger(__name__)


@router.post("/analyze", response_model=PhishingResponse)
async def analyze(request: PhishingRequest) -> PhishingResponse:
    """
    Phân tích URL + nội dung trang web để phát hiện Phishing/Scam.

    - **url**: URL trang web
    - **content**: Nội dung text (từ content script, max 2000 ký tự)
    - **dom**: DOM features (forms, external links, suspicious keywords...)
    """
    # URLs may contain session tokens, identifiers or other private query data.
    logger.info("[Phishing] Analysis request received")
    try:
        return await analyze_phishing(request)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except Exception as e:
        logger.error(f"[Phishing] Unexpected error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Phishing analysis failed: {str(e)}")
