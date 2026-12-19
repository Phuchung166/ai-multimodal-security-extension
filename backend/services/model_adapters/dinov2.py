"""Runtime adapter for the selected DINOv2 ViT-B/14 + block-DCT checkpoint."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from schemas.model import ModelInfo, NormalizedPrediction, PipelineStatus, ScoreType
from services.model_adapters.deepfake import DeepfakeAdapter


class Dinov2Adapter(DeepfakeAdapter):
    """Run the saved Kaggle Keras graph on RetinaFace crops and expose frequency-map Grad-CAM."""

    def __init__(self, model_version: str | None = None) -> None:
        super().__init__(model_name="dinov2_frequency", model_version=model_version)
        self._keras_model = None
        self._dinov2_gradcam_model = None
        self._dinov2_load_error: str | None = None
        self._dinov2_provenance: dict[str, Any] = {}

    def _checkpoint_path(self) -> Path:
        return Path(self.settings.dinov2_checkpoint_path).expanduser().resolve()

    def _threshold_details(self) -> dict[str, Any]:
        threshold = float(self.settings.deepfake_threshold)
        selected = self._dinov2_provenance.get("binary_threshold_youden_validation_rows")
        if selected is not None and np.isclose(threshold, float(selected), rtol=0.0, atol=1e-9):
            source = "Youden J on validation rows (checkpoint metadata)"
            status = "SELECTED_ON_VALIDATION"
        else:
            source = "DEEPFAKE_THRESHOLD runtime configuration"
            status = "CONFIGURATION_OVERRIDE"
        return {"threshold": threshold, "threshold_source": source, "threshold_status": status}

    def load_model(self) -> ModelInfo:
        if self.settings.mock_adapters:
            return ModelInfo(configured=True, loaded=True, version=f"{self._version} [MOCK]")
        checkpoint = self._checkpoint_path()
        if not checkpoint.is_file():
            self._dinov2_load_error = f"DINOv2 Keras checkpoint is missing: {checkpoint}"
            return ModelInfo(configured=False, loaded=False, version=self._version, error=self._dinov2_load_error)
        try:
            from moduleDeepfake.dinov2_model import load_dinov2_checkpoint

            model, gradcam_model, provenance, gradcam_error = load_dinov2_checkpoint(checkpoint)
            self._keras_model = model
            self._dinov2_gradcam_model = gradcam_model
            # The legacy Grad-CAM helper accepts the full model and reads this
            # attribute to obtain the activation/output pair.
            self._keras_model._gradcam_model = gradcam_model
            self._dinov2_provenance = provenance
            self._dinov2_load_error = None
            detail = {
                "runtime": "TensorFlow/Keras + KerasHub",
                "architecture": "DINOv2 ViT-B/14 + block-DCT(8,16)",
                "artifact": str(checkpoint),
                "input_shape": [None, 380, 380, 3],
                "output_name": "fused",
                "checkpoint_sha256": provenance.get("verified_sha256") or provenance.get("checkpoint_sha256"),
                "selected_run": provenance.get("selected_run"),
                "validation_roc_auc": provenance.get("validation_roc_auc"),
                **self._threshold_details(),
                "gradcam": "DINOv2 patches 16x16 + DCT-8 12x12 + DCT-16 6x6" if gradcam_model is not None else "unavailable",
                "gradcam_error": gradcam_error,
            }
            return ModelInfo(configured=True, loaded=True, version=self._version, model_details=[detail])
        except Exception as error:
            self._keras_model = None
            self._dinov2_gradcam_model = None
            self._dinov2_load_error = f"DINOv2 checkpoint could not be loaded: {str(error)[:220]}"
            return ModelInfo(configured=True, loaded=False, version=self._version, error=self._dinov2_load_error)

    def get_model_info(self) -> ModelInfo:
        if self.settings.mock_adapters:
            return ModelInfo(configured=True, loaded=True, version=f"{self._version} [MOCK]")
        if self._keras_model is not None:
            checkpoint = self._checkpoint_path()
            detail = {
                "runtime": "TensorFlow/Keras + KerasHub",
                "architecture": "DINOv2 ViT-B/14 + block-DCT(8,16)",
                "artifact": str(checkpoint),
                "input_shape": [None, 380, 380, 3],
                "output_name": "fused",
                "checkpoint_sha256": self._dinov2_provenance.get("verified_sha256")
                                    or self._dinov2_provenance.get("checkpoint_sha256"),
                "selected_run": self._dinov2_provenance.get("selected_run"),
                "validation_roc_auc": self._dinov2_provenance.get("validation_roc_auc"),
                **self._threshold_details(),
                "gradcam": "DINOv2 patches 16x16 + DCT-8 12x12 + DCT-16 6x6" if self._dinov2_gradcam_model is not None else "unavailable",
            }
            return ModelInfo(configured=True, loaded=True, version=self._version, model_details=[detail])
        return self.load_model()

    def validate_model(self) -> ModelInfo:
        return self.get_model_info()

    @staticmethod
    def _probability(output: Any) -> float:
        if not isinstance(output, dict) or "fused" not in output:
            raise ValueError("DINOv2 model did not return the required 'fused' output.")
        value = output["fused"]
        if hasattr(value, "numpy"):
            value = value.numpy()
        probability = float(np.asarray(value, dtype=np.float32).reshape(-1)[0])
        if not np.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError("DINOv2 returned a non-finite probability outside [0, 1].")
        return probability

    def predict(self, image: Any) -> NormalizedPrediction:
        started = time.perf_counter()
        info = self.get_model_info()
        if not info.loaded:
            status = PipelineStatus.MODEL_ERROR if info.configured and info.error else PipelineStatus.MODEL_NOT_CONFIGURED
            return NormalizedPrediction(
                status=status,
                metadata={"model": info.model_dump(), "model_version": info.version},
            )
        if self.settings.mock_adapters:
            return NormalizedPrediction(
                status=PipelineStatus.MOCK, classification="MOCK", score=50.0,
                score_type=ScoreType.MOCK, metadata={"model_version": info.version, "mock": True},
            )

        try:
            from services.face_detector import detect_and_crop_faces

            faces = detect_and_crop_faces(image, crop_size=380)
            if not faces:
                return NormalizedPrediction(
                    status=PipelineStatus.NO_DATA,
                    metadata={"model_version": info.version, "face_detected": False,
                              "no_data_reason": "Không phát hiện được khuôn mặt rõ nét để phân tích."},
                    processing_time_ms=round((time.perf_counter() - started) * 1000, 1),
                )

            threshold_info = self._threshold_details()
            threshold_pct = threshold_info["threshold"] * 100.0
            face_rows: list[dict[str, Any]] = []
            scores: list[float] = []
            inference_ms = 0.0
            gradcam_ms = 0.0
            for index, (face, bbox) in enumerate(faces, start=1):
                batch = np.expand_dims(face.astype(np.float32), axis=0)
                inference_started = time.perf_counter()
                output = self._keras_model(batch, training=False)
                probability = self._probability(output)
                inference_ms += (time.perf_counter() - inference_started) * 1000.0
                score = probability * 100.0
                scores.append(score)

                gradcam_started = time.perf_counter()
                overlay = self._gradcam(self._keras_model, batch) if self._dinov2_gradcam_model is not None else None
                gradcam_ms += (time.perf_counter() - gradcam_started) * 1000.0
                face_rows.append({
                    "face_index": index,
                    "face_bbox": list(bbox),
                    "deepfake_score": round(score, 1),
                    "classification": "DEEPFAKE" if score >= threshold_pct else "AUTHENTIC",
                    "artifacts": [overlay] if overlay else [],
                    "grad_cam_available": bool(overlay),
                })

            representative = face_rows[int(np.argmax(scores))]
            score = representative["deepfake_score"]
            is_flagged = score >= threshold_pct
            face_summary = (
                f"Đã phát hiện và chấm điểm 1 khuôn mặt (điểm phân tích {score:.1f}/100)."
                if len(face_rows) == 1 else
                f"Đã chấm {len(face_rows)} khuôn mặt riêng; khuôn mặt số {representative['face_index']} "
                f"có điểm cao nhất ({score:.1f}/100) và quyết định nhãn của ảnh."
            )
            verdict = (
                f"Điểm DINOv2 vượt ngưỡng ứng dụng hiện tại ({threshold_pct:.1f}/100)."
                if is_flagged else
                f"Điểm DINOv2 nằm dưới ngưỡng ứng dụng hiện tại ({threshold_pct:.1f}/100)."
            )
            overlay = representative["artifacts"][0] if representative["artifacts"] else None
            evidence = [face_summary, verdict]
            if overlay:
                evidence.append("Grad-CAM đa nhánh kết hợp patch không gian DINOv2 với đặc trưng DCT-8 và DCT-16 theo đầu ra hợp nhất.")
            return NormalizedPrediction(
                status=PipelineStatus.COMPLETED,
                classification="DEEPFAKE" if is_flagged else "AUTHENTIC",
                score=round(score, 1),
                score_type=ScoreType.MODEL_SCORE_UNCALIBRATED,
                processing_time_ms=round((time.perf_counter() - started) * 1000, 1),
                metadata={
                    "model_version": info.version,
                    "inference_runtime": "TensorFlow/Keras + KerasHub",
                    "inference_ms": round(inference_ms, 2),
                    "grad_cam_ms": round(gradcam_ms, 2),
                    "grad_cam_status": "AVAILABLE" if overlay else "UNAVAILABLE",
                    "face_detected": True,
                    "face_bbox": representative["face_bbox"],
                    "face_count": len(face_rows),
                    "face_findings": face_rows,
                    "artifacts": [overlay] if overlay else [],
                    "grad_cam_available": bool(overlay),
                    **threshold_info,
                    "checkpoint_sha256": self._dinov2_provenance.get("verified_sha256")
                                         or self._dinov2_provenance.get("checkpoint_sha256"),
                },
                explanation=[{
                    "name": "DINOv2 + block-DCT" + (" + Grad-CAM" if overlay else ""),
                    "evidence": evidence,
                    "severity": "high" if is_flagged else "low",
                    "method": "Grad-CAM đa nhánh trên DINOv2 + block-DCT(8,16)" if overlay
                              else "DINOv2 ViT-B/14 + block-DCT(8,16)",
                    "contribution_scale": "visualization_only" if overlay else None,
                }],
                explanation_method="Grad-CAM đa nhánh trên patch DINOv2, DCT-8 và DCT-16 theo logit hợp nhất trước sigmoid.",
            )
        except Exception as error:
            return NormalizedPrediction(
                status=PipelineStatus.MODEL_ERROR,
                processing_time_ms=round((time.perf_counter() - started) * 1000, 1),
                metadata={"model_version": info.version},
                explanation=[{"code": "INFERENCE_ERROR", "message": str(error)[:240]}],
            )
