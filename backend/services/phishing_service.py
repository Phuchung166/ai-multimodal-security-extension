"""Compatibility entry point for the model-independent phishing pipeline."""
from schemas.phishing import PhishingRequest, PhishingResponse
from services.pipelines.phishing import analyze_phishing_pipeline


async def analyze_phishing(request: PhishingRequest) -> PhishingResponse:
    return await analyze_phishing_pipeline(request)
