"""
Deepfake API router
POST /api/v1/deepfake/analyze
"""
import logging
from fastapi import APIRouter, Header, HTTPException
from config import get_settings

from schemas.deepfake import DeepfakeRequest, DeepfakeResponse, ScanSessionRequest, VideoAnalysisRequest
from services.deepfake_service import analyze_deepfake, analyze_video_frames
from services.model_adapters.registry import get_configured_deepfake_detector_names
from services.scan_session_service import ScanSessionError, claim_request, finish_session, release_request, start_session

router = APIRouter(prefix="/api/v1/deepfake", tags=["deepfake"])
logger = logging.getLogger(__name__)


@router.post("/session")
async def create_scan_session(request: ScanSessionRequest) -> dict:
    try:
        return {"session_id": await start_session(request.mode)}
    except ScanSessionError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error


@router.delete("/session/{session_id}")
async def close_scan_session(session_id: str) -> dict:
    await finish_session(session_id)
    return {"ok": True}


@router.post("/analyze", response_model=DeepfakeResponse)
async def analyze(request: DeepfakeRequest, session_id: str | None = Header(default=None, alias="X-Scan-Session-ID")) -> DeepfakeResponse:
    """
    Phân tích hình ảnh/video trên trang web để phát hiện Deepfake.

    - **url**: URL trang web đang xét
    - **media**: Danh sách media items thu thập từ content script
    """
    kinds = {item.type for item in request.media}
    if (request.detector_model is not None
            and request.detector_model not in get_configured_deepfake_detector_names()):
        raise HTTPException(status_code=422, detail="The requested Deepfake detector is not configured.")
    max_items = min(10, get_settings().max_media_per_request)
    if len(request.media) > max_items:
        raise HTTPException(status_code=422, detail=f"Mỗi phiên quét ảnh chỉ hỗ trợ tối đa {max_items} ảnh.")
    if len(kinds) > 1:
        raise HTTPException(status_code=422, detail="Không thể quét ảnh và video trong cùng một phiên.")
    if any(item.type != "image" for item in request.media):
        raise HTTPException(
            status_code=422,
            detail="Backend hiện chỉ hỗ trợ phân tích ảnh; video/iframe chưa có pipeline trích xuất frame.",
        )
    claimed = False
    try:
        if session_id:
            await claim_request(session_id, "image", [item.id for item in request.media], max_items)
            claimed = True
        logger.info(f"[Deepfake] Analyzing {len(request.media)} media items from {request.url[:60]}")
        return await analyze_deepfake(request)
    except ScanSessionError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error
    except Exception as e:
        logger.error(f"[Deepfake] Unexpected error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Deepfake analysis failed: {str(e)}")
    finally:
        if claimed:
            await release_request(session_id)


@router.post("/video/analyze", response_model=DeepfakeResponse)
async def analyze_video(request: VideoAnalysisRequest) -> DeepfakeResponse:
    if (request.detector_model is not None
            and request.detector_model not in get_configured_deepfake_detector_names()):
        raise HTTPException(status_code=422, detail="The requested Deepfake detector is not configured.")
    if len(request.frames) > min(10, get_settings().max_media_per_request):
        raise HTTPException(status_code=422, detail="Số frame gửi lên vượt giới hạn cấu hình của máy chủ.")
    if request.segment_end_seconds - request.segment_start_seconds > 120:
        raise HTTPException(status_code=422, detail="Đoạn video được chọn không được vượt quá 120 giây.")
    if request.segment_end_seconds > request.duration_seconds:
        raise HTTPException(status_code=422, detail="Đoạn video được chọn vượt quá thời lượng video.")
    claimed = False
    try:
        await claim_request(request.session_id, "video", [request.id], min(10, get_settings().max_media_per_request))
        claimed = True
        return await analyze_video_frames(request)
    except ScanSessionError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    finally:
        if claimed:
            await release_request(request.session_id)
