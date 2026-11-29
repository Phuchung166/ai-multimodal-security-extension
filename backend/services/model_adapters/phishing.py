"""Placeholder Phishing adapter until the supplied best model is integrated."""
from config import get_settings
from schemas.model import ModelInfo, NormalizedPrediction, PipelineStatus, ScoreType


class PhishingAdapter:
    def __init__(self) -> None:
        self.settings = get_settings()

    def load_model(self) -> ModelInfo:
        if self.settings.mock_adapters:
            return ModelInfo(configured=True, loaded=True, version="phishing-mock-v1 [MOCK]")
        return ModelInfo(error=f"Phishing model is not configured (expected under {self.settings.phishing_model_dir}).")

    def validate_model(self) -> ModelInfo:
        return self.load_model()

    def get_model_info(self) -> ModelInfo:
        return self.validate_model()

    def preprocess(self, features: dict) -> dict:
        """Model-specific tokenization/vectorization belongs in a replacement adapter."""
        return features

    def postprocess(self, raw_output) -> NormalizedPrediction:
        """Convert a model-specific output to the shared score/classification contract."""
        score = float(raw_output["score"])
        threshold = float(raw_output.get("threshold", 50))
        return NormalizedPrediction(
            status=PipelineStatus.COMPLETED,
            classification="PHISHING" if score >= threshold else "LEGITIMATE",
            score=round(score, 1), score_type=ScoreType.MODEL_SCORE_UNCALIBRATED,
            confidence=raw_output.get("confidence"),
            metadata={"model_version": self.settings.phishing_model_version},
            explanation=raw_output.get("explanation", []),
        )

    def predict(self, features: dict) -> NormalizedPrediction:
        info = self.get_model_info()
        if not info.loaded:
            return NormalizedPrediction(status=PipelineStatus.MODEL_NOT_CONFIGURED,
                                        metadata={"model": info.model_dump(), "features_available": sorted(features)})
        if self.settings.mock_adapters:
            return NormalizedPrediction(status=PipelineStatus.MOCK, classification="MOCK", score=50.0,
                                        score_type=ScoreType.MOCK,
                                        metadata={"model_version": info.version, "mock": True})
        try:
            raw_output = self._predict_model(self.preprocess(features))
            return self.postprocess(raw_output)
        except Exception as error:
            return NormalizedPrediction(status=PipelineStatus.MODEL_ERROR,
                                        metadata={"model_version": self.settings.phishing_model_version},
                                        explanation=[{"code": "INFERENCE_ERROR", "message": str(error)[:240]}])

    def _predict_model(self, prepared_input):
        raise RuntimeError("No Phishing model adapter is configured.")
