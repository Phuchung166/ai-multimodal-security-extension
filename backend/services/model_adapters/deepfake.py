"""Deepfake adapter for the selected Xception + DCT model version."""
from __future__ import annotations

import base64
import io
import time
from typing import Any

import numpy as np

from config import get_settings
from schemas.model import ModelInfo, NormalizedPrediction, PipelineStatus, ScoreType


class DeepfakeAdapter:
    def __init__(self, model_name: str | None = None, model_version: str | None = None) -> None:
        self.settings = get_settings()
        self.model_name = (model_name or self.settings.active_model).strip()
        self.model_version_override = model_version
        self._session = None
        self._onnx_input: str | None = None
        self._onnx_output: str | None = None
        self._gradcam_model = None
        self._gradcam_error: str | None = None
        self._error: str | None = None

    @property
    def _version(self) -> str:
        configured = self.settings.deepfake_model_version
        if not configured or configured == "deepfake-unconfigured":
            configured = (
                "xception-frequency-v2-deepfakefusion-399k-seed42-onnx"
                if self.model_name == "xception_frequency_v2_deepfakefusion"
                else "xception-frequency-v2-seed42-onnx"
            )
        return self.model_version_override or configured

    def _weights_path(self):
        return self.settings.weights_path_for_model(self.model_name)

    def _onnx_path(self):
        return self.settings.onnx_model_path_for_model(self.model_name)

    def load_model(self) -> ModelInfo:
        if self.settings.mock_adapters:
            return ModelInfo(configured=True, loaded=True, version="deepfake-mock-v1 [MOCK]")
        onnx_path = self._onnx_path()
        weights = self._weights_path()
        if not onnx_path or not onnx_path.is_file():
            self._error = (
                "ONNX inference artifact is missing; export the selected checkpoint to "
                f"{self.settings.deepfake_model_dir / 'weights'}."
            )
            return ModelInfo(configured=bool(weights), error=self._error, version=self._version)
        try:
            import onnxruntime as ort

            self._session = ort.InferenceSession(
                str(onnx_path), providers=["CPUExecutionProvider"]
            )
            inputs = self._session.get_inputs()
            outputs = self._session.get_outputs()
            if len(inputs) != 1 or len(outputs) != 1:
                raise ValueError("Expected one image input and one fused-score output.")
            if list(inputs[0].shape) != [1, 380, 380, 3]:
                raise ValueError(f"Unexpected ONNX input shape: {inputs[0].shape}")
            self._onnx_input = inputs[0].name
            self._onnx_output = outputs[0].name
            self._error = None
        except Exception as error:
            self._session = None
            self._error = f"Xception+DCT ONNX model could not be loaded: {str(error)[:220]}"
        if self._session is None:
            return ModelInfo(configured=True, error=self._error, version=self._version)
        return self._model_info()

    def _model_info(self) -> ModelInfo:
        providers = self._session.get_providers() if self._session is not None else []
        return ModelInfo(
            configured=True,
            loaded=True,
            version=self._version,
            model_details=[{
                "runtime": "ONNX Runtime",
                "providers": providers,
                "artifact": str(self._onnx_path()),
                "input_shape": [1, 380, 380, 3],
                "score_output": self._onnx_output,
            }],
        )

    def validate_model(self) -> ModelInfo:
        return self.get_model_info()

    def get_model_info(self) -> ModelInfo:
        if self.settings.mock_adapters:
            return ModelInfo(configured=True, loaded=True, version="deepfake-mock-v1 [MOCK]")
        if self._session is not None:
            return self._model_info()
        return self.load_model()

    def _load_gradcam_model(self):
        if self._gradcam_model is not None:
            return self._gradcam_model
        weights = self._weights_path()
        if not weights or not weights.is_file():
            self._gradcam_error = "Source H5 checkpoint is not present; Grad-CAM is unavailable."
            return None
        try:
            from moduleDeepfake.frequency_model import build_selected_model
            self._gradcam_model = build_selected_model(str(weights))
            self._gradcam_error = None
        except Exception as error:
            self._gradcam_error = str(error)[:220]
        return self._gradcam_model

    @staticmethod
    def _gradcam(model, model_input: np.ndarray) -> str | None:
        """Make a fused-output Grad-CAM overlay and return a JPEG data URL.

        Multi-branch graphs return several activation maps followed by a
        pre-sigmoid target logit. Their maps are combined using their positive
        Grad-CAM mass so the overlay reflects all supplied branches.
        """
        try:
            import cv2
            import tensorflow as tf
            with tf.GradientTape() as tape:
                outputs = model._gradcam_model(model_input, training=False)
                if isinstance(outputs, (tuple, list)) and len(outputs) >= 4:
                    activations = list(outputs[:-1])
                    objective = tf.reduce_sum(tf.cast(outputs[-1], tf.float32))
                else:
                    activations = [outputs[0]]
                    objective = tf.reduce_sum(tf.cast(outputs[1][:, 0], tf.float32))
            gradients = tape.gradient(objective, activations)
            if not isinstance(gradients, (tuple, list)):
                gradients = [gradients]

            branch_maps: list[tuple[np.ndarray, float]] = []
            for activation, gradient in zip(activations, gradients):
                if gradient is None:
                    continue
                channel_weights = tf.reduce_mean(gradient, axis=(1, 2), keepdims=True)
                cam = tf.nn.relu(tf.reduce_sum(activation * channel_weights, axis=-1))[0]
                cam = np.asarray(cam.numpy(), dtype=np.float32)
                mass = float(cam.sum())
                if np.isfinite(mass) and mass > 1e-12:
                    branch_maps.append((cam, mass))
            if not branch_maps:
                return None

            total_mass = sum(mass for _, mass in branch_maps)
            heatmap = np.zeros((380, 380), dtype=np.float32)
            for cam, mass in branch_maps:
                cam = cam / max(mass, 1e-12)
                resized = cv2.resize(cam, (380, 380), interpolation=cv2.INTER_LINEAR)
                heatmap += (mass / total_mass) * resized

            positive = heatmap[heatmap > 0]
            if positive.size == 0:
                return None
            lower = float(np.percentile(positive, 5))
            upper = float(np.percentile(positive, 99))
            if upper <= lower:
                upper = float(positive.max())
            if upper <= 0:
                return None
            heatmap = np.clip((heatmap - lower) / max(upper - lower, 1e-12), 0.0, 1.0)
            color = cv2.applyColorMap(np.uint8(heatmap * 255), cv2.COLORMAP_JET)
            rgb = np.uint8(np.clip(model_input[0], 0, 255))
            base = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).astype(np.float32)
            alpha = (0.48 * heatmap[..., np.newaxis]).astype(np.float32)
            overlay = np.clip(base * (1.0 - alpha) + color.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
            ok, encoded = cv2.imencode(".jpg", overlay, [cv2.IMWRITE_JPEG_QUALITY, 78])
            if not ok:
                return None
            return "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")
        except Exception:
            return None

    def predict(self, image: Any) -> NormalizedPrediction:
        started = time.perf_counter()
        info = self.get_model_info()
        if not info.loaded:
            state = PipelineStatus.MODEL_ERROR if info.configured and info.error else PipelineStatus.MODEL_NOT_CONFIGURED
            return NormalizedPrediction(status=state, metadata={"model": info.model_dump(), "model_version": info.version})
        if self.settings.mock_adapters:
            return NormalizedPrediction(status=PipelineStatus.MOCK, classification="MOCK", score=50.0,
                                        score_type=ScoreType.MOCK,
                                        metadata={"model_version": info.version, "mock": True})
        try:
            import cv2
            from services.face_detector import detect_and_crop_faces
            faces = detect_and_crop_faces(image, crop_size=380)
            if not faces:
                return NormalizedPrediction(
                    status=PipelineStatus.NO_DATA,
                    metadata={"model_version": info.version, "face_detected": False,
                              "no_data_reason": "RetinaFace did not find a usable face."},
                    processing_time_ms=round((time.perf_counter() - started) * 1000, 1),
                )
            threshold = float(self.settings.deepfake_threshold) * 100.0
            gradcam_model = self._load_gradcam_model()
            face_rows = []
            raw_face_scores = []
            onnx_inference_ms = 0.0
            gradcam_ms = 0.0
            for index, (face, bbox) in enumerate(faces, start=1):
                batch = np.expand_dims(face.astype(np.float32), axis=0)
                inference_started = time.perf_counter()
                outputs = self._session.run(
                    [self._onnx_output], {self._onnx_input: batch}
                )[0]
                onnx_inference_ms += (time.perf_counter() - inference_started) * 1000
                face_score = float(np.asarray(outputs).reshape(-1)[0]) * 100.0
                raw_face_scores.append(face_score)
                gradcam_started = time.perf_counter()
                overlay = self._gradcam(gradcam_model, batch) if gradcam_model is not None else None
                gradcam_ms += (time.perf_counter() - gradcam_started) * 1000
                face_rows.append({
                    "face_index": index,
                    "face_bbox": list(bbox),
                    "deepfake_score": round(face_score, 1),
                    "classification": "DEEPFAKE" if face_score >= threshold else "AUTHENTIC",
                    "artifacts": [overlay] if overlay else [],
                    "grad_cam_available": bool(overlay),
                })

            # One manipulated face is sufficient to flag the image. Keep all
            # per-face scores so the user can see which face drove the result.
            representative = face_rows[int(np.argmax(raw_face_scores))]
            score = representative["deepfake_score"]
            overlay = representative["artifacts"][0] if representative["artifacts"] else None
            onnx_inference_ms = round(onnx_inference_ms, 2)
            gradcam_ms = round(gradcam_ms, 2)
            evidence = [{
                "name": "Grad-CAM trên crop khuôn mặt",
                "evidence": [f"Đã chấm {len(face_rows)} khuôn mặt riêng. Điểm ảnh là điểm cao nhất trong các khuôn mặt; bản đồ nhiệt chỉ cho biết vùng ảnh hưởng tương đối, không phải bằng chứng nhân quả."],
                "method": "Grad-CAM",
                "contribution_scale": "visualization_only",
            }]
            return NormalizedPrediction(
                status=PipelineStatus.COMPLETED,
                classification="DEEPFAKE" if score >= threshold else "AUTHENTIC",
                score=round(score, 1), score_type=ScoreType.MODEL_SCORE_UNCALIBRATED,
                processing_time_ms=round((time.perf_counter() - started) * 1000, 1),
                metadata={
                    "model_version": info.version,
                    "inference_runtime": "ONNX Runtime",
                    "onnx_providers": self._session.get_providers(),
                    "onnx_inference_ms": onnx_inference_ms,
                    "grad_cam_ms": gradcam_ms,
                    "grad_cam_status": "AVAILABLE" if overlay else "UNAVAILABLE",
                    "grad_cam_error": self._gradcam_error if not overlay else None,
                    "face_detected": True,
                    "face_bbox": representative["face_bbox"],
                    "face_count": len(face_rows),
                    "face_findings": face_rows,
                    "artifacts": [overlay] if overlay else [],
                    "grad_cam_available": bool(overlay),
                    "threshold": self.settings.deepfake_threshold,
                    "threshold_status": "PROVISIONAL_UNCALIBRATED",
                },
                explanation=evidence if overlay else [],
                explanation_method="Grad-CAM on the fused Xception+DCT output" if overlay else None,
            )
        except Exception as error:
            return NormalizedPrediction(
                status=PipelineStatus.MODEL_ERROR,
                processing_time_ms=round((time.perf_counter() - started) * 1000, 1),
                metadata={"model_version": info.version},
                explanation=[{"code": "INFERENCE_ERROR", "message": str(error)[:240]}],
            )
