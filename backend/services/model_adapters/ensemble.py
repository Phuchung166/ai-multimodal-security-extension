"""Run several compatible model adapters inside one modality branch.

Scores from multiple models are averaged only when every configured model
returns a compatible completed score. The resulting score remains explicitly
uncalibrated; cross-branch fusion still requires a separately validated
strategy.
"""
from __future__ import annotations

from collections import Counter
from statistics import mean
from time import perf_counter
from typing import Any

from schemas.model import ModelInfo, ModelPrediction, NormalizedPrediction, PipelineStatus, ScoreType


class ModelEnsembleAdapter:
    def __init__(self, branch: str, members: list[tuple[str, Any]]) -> None:
        if not members:
            raise ValueError("A model ensemble needs at least one configured adapter.")
        names = [name for name, _ in members]
        if len(set(names)) != len(names):
            raise ValueError(f"{branch} model names must be unique.")
        self.branch = branch
        self.members = members

    @property
    def version(self) -> str:
        return "ensemble[" + ", ".join(name for name, _ in self.members) + "]"

    def _member_info(self, name: str, adapter: Any) -> ModelInfo:
        try:
            info = adapter.get_model_info()
            if isinstance(info, ModelInfo):
                return info
            return ModelInfo.model_validate(info)
        except Exception as error:
            return ModelInfo(configured=True, loaded=False, version=name, error=str(error)[:240])

    def load_model(self) -> ModelInfo:
        details: list[dict[str, Any]] = []
        for name, adapter in self.members:
            try:
                info = adapter.load_model()
                if not isinstance(info, ModelInfo):
                    info = ModelInfo.model_validate(info)
            except Exception as error:
                info = ModelInfo(configured=True, loaded=False, version=name, error=str(error)[:240])
            details.append({"model_name": name, **info.model_dump(mode="json")})
        loaded = bool(details) and all(item["loaded"] for item in details)
        configured = any(item["configured"] for item in details)
        errors = [f"{item['model_name']}: {item['error']}" for item in details if item.get("error")]
        return ModelInfo(
            configured=configured,
            loaded=loaded,
            version=self.version,
            error="; ".join(errors) or None,
            model_details=details,
        )

    def validate_model(self) -> ModelInfo:
        return self.load_model()

    def get_model_info(self) -> ModelInfo:
        details = [{"model_name": name, **self._member_info(name, adapter).model_dump(mode="json")}
                   for name, adapter in self.members]
        loaded = bool(details) and all(item["loaded"] for item in details)
        configured = any(item["configured"] for item in details)
        errors = [f"{item['model_name']}: {item['error']}" for item in details if item.get("error")]
        return ModelInfo(configured=configured, loaded=loaded, version=self.version,
                         error="; ".join(errors) or None, model_details=details)

    @staticmethod
    def _error_for(result: NormalizedPrediction) -> str | None:
        metadata = result.metadata if isinstance(result.metadata, dict) else {}
        model = metadata.get("model")
        if isinstance(model, dict) and model.get("error"):
            return str(model["error"])[:240]
        for item in result.explanation:
            if isinstance(item, dict) and item.get("message"):
                return str(item["message"])[:240]
        if result.status not in (PipelineStatus.COMPLETED, PipelineStatus.MOCK):
            return result.status.value
        return None

    def predict(self, model_input: Any) -> NormalizedPrediction:
        started = perf_counter()
        predictions: list[tuple[str, NormalizedPrediction]] = []
        for name, adapter in self.members:
            try:
                result = adapter.predict(model_input)
                if not isinstance(result, NormalizedPrediction):
                    result = NormalizedPrediction.model_validate(result)
            except Exception as error:
                result = NormalizedPrediction(
                    status=PipelineStatus.MODEL_ERROR,
                    metadata={"model_version": name},
                    explanation=[{"code": "MODEL_ADAPTER_ERROR", "message": str(error)[:240]}],
                )
            predictions.append((name, result))

        output_rows = []
        explanations: list[dict[str, Any]] = []
        for name, prediction in predictions:
            metadata = prediction.metadata if isinstance(prediction.metadata, dict) else {}
            row = ModelPrediction(
                model_name=name,
                status=prediction.status,
                classification=prediction.classification,
                score=prediction.score,
                score_type=prediction.score_type,
                confidence=prediction.confidence,
                model_version=str(metadata.get("model_version") or name),
                processing_time_ms=prediction.processing_time_ms,
                error=self._error_for(prediction),
            )
            output_rows.append(row.model_dump(mode="json"))
            for item in prediction.explanation:
                if isinstance(item, dict):
                    explanations.append({**item, "model_name": name})

        completed = [(name, item) for name, item in predictions
                     if item.status == PipelineStatus.COMPLETED and item.score is not None]
        all_mock = all(item.status == PipelineStatus.MOCK for _, item in predictions)
        common_types = {item.score_type or ScoreType.MODEL_SCORE_UNCALIBRATED for _, item in completed}
        all_compatible = len(completed) == len(predictions) and len(common_types) == 1
        metadata = {
            "model_version": self.version,
            "model_predictions": output_rows,
            "ensemble": {
                "method": "arithmetic_mean",
                "validation_status": "UNVALIDATED",
                "model_count": len(self.members),
                "score_available": all_compatible,
            },
        }
        if self.branch == "deepfake":
            member_metadata = [item.metadata for _, item in predictions if isinstance(item.metadata, dict)]
            detected = [metadata.get("face_detected") for metadata in member_metadata
                        if "face_detected" in metadata]
            if detected:
                metadata["face_detected"] = any(bool(value) for value in detected)
            face_metadata = next((item for item in member_metadata if item.get("face_findings")), None)
            if face_metadata:
                metadata["face_findings"] = face_metadata["face_findings"]
                metadata["face_count"] = face_metadata.get("face_count", len(face_metadata["face_findings"]))
                metadata["face_bbox"] = face_metadata.get("face_bbox")
                metadata["artifacts"] = face_metadata.get("artifacts", [])
                metadata["grad_cam_available"] = face_metadata.get("grad_cam_available", False)

        if all_mock:
            return NormalizedPrediction(
                status=PipelineStatus.MOCK, score_type=ScoreType.MOCK,
                metadata={**metadata, "mock": True}, explanation=explanations,
                processing_time_ms=round((perf_counter() - started) * 1000, 1),
            )

        if all_compatible:
            scores = [item.score for _, item in completed if item.score is not None]
            labels = [item.classification for _, item in completed if item.classification]
            votes = Counter(labels)
            classification = None
            if votes:
                top_count = max(votes.values())
                winners = [label for label, count in votes.items() if count == top_count]
                classification = winners[0] if len(winners) == 1 else None
            return NormalizedPrediction(
                status=PipelineStatus.COMPLETED,
                classification=classification,
                score=round(mean(scores), 1),
                score_type=ScoreType.MODEL_SCORE_UNCALIBRATED,
                metadata=metadata,
                explanation=explanations,
                processing_time_ms=round((perf_counter() - started) * 1000, 1),
            )

        statuses = {item.status for _, item in predictions}
        if any(item.status == PipelineStatus.COMPLETED for _, item in predictions):
            status = PipelineStatus.PARTIAL
        elif statuses == {PipelineStatus.MODEL_NOT_CONFIGURED}:
            status = PipelineStatus.MODEL_NOT_CONFIGURED
        elif statuses == {PipelineStatus.NO_DATA}:
            status = PipelineStatus.NO_DATA
        elif statuses == {PipelineStatus.CANCELLED}:
            status = PipelineStatus.CANCELLED
        elif PipelineStatus.PROCESSING in statuses:
            status = PipelineStatus.PROCESSING
        elif PipelineStatus.MOCK in statuses and not any(s == PipelineStatus.MODEL_ERROR for s in statuses):
            status = PipelineStatus.MOCK
        else:
            status = PipelineStatus.MODEL_ERROR
        return NormalizedPrediction(
            status=status,
            metadata=metadata,
            explanation=explanations,
            processing_time_ms=round((perf_counter() - started) * 1000, 1),
        )
