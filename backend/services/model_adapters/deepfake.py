"""Default Deepfake adapter for the legacy Keras loader.

Replace or configure this adapter when the best model is supplied. Face crop,
resize, model loading and output interpretation stay inside this module.
"""
from typing import Any

from config import get_settings
from schemas.model import ModelInfo, NormalizedPrediction, PipelineStatus, ScoreType


class DeepfakeAdapter:
    def __init__(self) -> None:
        self.settings = get_settings()
        self._model = None
        self._error: str | None = None

    def load_model(self) -> ModelInfo:
        if self.settings.mock_adapters:
            return ModelInfo(configured=True, loaded=True, version="deepfake-mock-v1 [MOCK]")
        weights = self.settings.deepfake_weights_path
        if not weights or not weights.is_file():
            self._error = f"Deepfake model weights are not configured (expected under {self.settings.deepfake_model_dir})."
            return ModelInfo(error=self._error)
        try:
            from services import model_loader
            self._model = model_loader.load_model(weights, self.settings.active_model)
        except Exception as error:
            self._error = f"Deepfake model load failed: {str(error)[:200]}"
        if self._model is None:
            self._error = self._error or "Weights could not be loaded by the configured adapter."
            return ModelInfo(configured=True, error=self._error, version=self.settings.deepfake_model_version)
        return ModelInfo(configured=True, loaded=True, version=self.settings.deepfake_model_version)

    def validate_model(self) -> ModelInfo:
        return self.load_model()

    def get_model_info(self) -> ModelInfo:
        if self.settings.mock_adapters:
            return ModelInfo(configured=True, loaded=True, version="deepfake-mock-v1 [MOCK]")
        if self._model is not None:
            return ModelInfo(configured=True, loaded=True, version=self.settings.deepfake_model_version)
        return self.load_model()

    def preprocess(self, image: Any) -> tuple[Any, bool]:
        import cv2
        import numpy as np
        from services.face_detector import detect_and_crop_face
        face, detected = detect_and_crop_face(image, crop_size=self.settings.crop_size)
        resized = cv2.resize(face, (self.settings.model_input_size, self.settings.model_input_size))
        return np.expand_dims(resized.astype(np.float32), axis=0), bool(detected)

    def postprocess(self, raw_output: Any) -> NormalizedPrediction:
        score = float(raw_output[0][0]) * 100
        version = self.settings.deepfake_model_version
        return NormalizedPrediction(
            status=PipelineStatus.COMPLETED,
            classification="DEEPFAKE" if score >= self.settings.deepfake_threshold * 100 else "AUTHENTIC",
            score=round(score, 1), score_type=ScoreType.MODEL_SCORE_UNCALIBRATED,
            metadata={"model_version": version},
        )

    def predict(self, image: Any) -> NormalizedPrediction:
        info = self.get_model_info()
        if not info.loaded:
            state = PipelineStatus.MODEL_ERROR if info.configured and info.error else PipelineStatus.MODEL_NOT_CONFIGURED
            return NormalizedPrediction(status=state,
                                        metadata={"model": info.model_dump()})
        if self.settings.mock_adapters:
            return NormalizedPrediction(status=PipelineStatus.MOCK, classification="MOCK", score=50.0,
                                        score_type=ScoreType.MOCK,
                                        metadata={"model_version": info.version, "mock": True})
        try:
            model_input, face_detected = self.preprocess(image)
            result = self.postprocess(self._model.predict(model_input, verbose=0))
            result.metadata["face_detected"] = face_detected
            return result
        except Exception as error:
            return NormalizedPrediction(status=PipelineStatus.MODEL_ERROR,
                                        metadata={"model_version": info.version},
                                        explanation=[{"code": "INFERENCE_ERROR", "message": str(error)[:240]}])
