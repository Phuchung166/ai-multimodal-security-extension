"""Full Security Scan orchestration and model-agnostic fusion API."""
import asyncio
import logging
import time

from fastapi import APIRouter, HTTPException

from schemas.deepfake import DeepfakeRequest, MediaItem
from schemas.model import FusionBranch, NormalizedPrediction, PipelineStatus
from schemas.phishing import FusionRequest, FusionResponse, PhishingRequest
from services.deepfake_service import analyze_deepfake
from services.fusion_engine import fusion_engine
from services.media_relation import fuse_multimodal_evidence, inspect_media_relations
from services.model_adapters.registry import get_configured_deepfake_detector_names
from services.phishing_service import analyze_phishing

router = APIRouter(prefix="/api/v1/fusion", tags=["fusion"])
logger = logging.getLogger(__name__)


def _normalized_branch(response, branch_name: str) -> FusionBranch:
    explanation = []
    if branch_name == "phishing":
        explanation = [signal.model_dump() for signal in response.signals]
    response_summary = response.model_dump(mode="json")
    if branch_name == "deepfake":
        response_summary["items"] = [{**item, "src": item.get("id", "image")}
                                     for item in response_summary.get("items", [])]
    return FusionBranch(
        status=response.status,
        result=NormalizedPrediction(
            status=response.status,
            classification=response.classification,
            score=response.overall_score,
            score_type=response.score_type,
            confidence=response.confidence,
            processing_time_ms=response.processing_time_ms,
            metadata={"model_version": response.model_version, "response": response_summary},
            explanation=explanation,
            explanation_method=(response.model_explanation.method if branch_name == "phishing" else response.explanation.method),
        ),
        error=response.error,
    )


@router.post("/analyze", response_model=FusionResponse)
async def analyze(request: FusionRequest) -> FusionResponse:
    """Collect two already-normalized pipeline outputs and fuse only valid results."""
    if len(request.media) > 10:
        raise HTTPException(status_code=422, detail="A full scan accepts at most 10 images.")
    if (request.detector_model is not None
            and request.detector_model not in get_configured_deepfake_detector_names()):
        raise HTTPException(status_code=422, detail="The requested Deepfake detector is not configured.")
    if any(media.get("type", "image") != "image" for media in request.media):
        raise HTTPException(status_code=422, detail="Full scan currently accepts images; scan video through the video pipeline.")
    try:
        media = [MediaItem(id=str(item.get("id", f"media_{i}")), src=str(item.get("src", "")), type="image")
                 for i, item in enumerate(request.media)]
        df_request = DeepfakeRequest(url=request.url, media=media,
                                     detector_model=request.detector_model)
        ph_request = PhishingRequest(url=request.url, model_url=request.model_url,
                                     content=request.content, html_snapshot=request.html_snapshot, dom=request.dom)
        started = time.perf_counter()
        results = await asyncio.gather(
            analyze_deepfake(df_request), analyze_phishing(ph_request), return_exceptions=True
        )
        branches = []
        for name, result in zip(("deepfake", "phishing"), results):
            if isinstance(result, asyncio.CancelledError):
                branches.append(FusionBranch(status=PipelineStatus.CANCELLED, error="Branch was cancelled."))
            elif isinstance(result, BaseException):
                logger.warning("[Fusion] %s branch failed: %s", name, result, exc_info=result)
                branches.append(FusionBranch(status=PipelineStatus.MODEL_ERROR, error=str(result)[:240]))
            else:
                branches.append(_normalized_branch(result, name))
        fused = fusion_engine.combine(branches[0], branches[1])
        deepfake_output = results[0].model_dump(mode="json") if not isinstance(results[0], BaseException) else {}
        fused.media_relation = await inspect_media_relations(request.media, deepfake_output)
        phishing_output = results[1].model_dump(mode="json") if not isinstance(results[1], BaseException) else {}
        fused.multimodal_fusion = fuse_multimodal_evidence(
            phishing_output, deepfake_output, fused.media_relation,
        )
        fused.processing_time_ms = round((time.perf_counter() - started) * 1000, 1)
        return fused
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except HTTPException:
        raise
    except Exception as error:
        logger.exception("[Fusion] Request failed")
        raise HTTPException(status_code=500, detail="Full scan orchestration failed.") from error
