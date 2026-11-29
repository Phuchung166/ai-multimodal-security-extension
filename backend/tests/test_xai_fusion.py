"""XAI normalization and validation-gated multimodal fusion tests."""
import unittest
from unittest.mock import AsyncMock, patch

from schemas.explanations import FusionStrategyResult
from schemas.model import FusionBranch, NormalizedPrediction, PipelineStatus, ScoreType
from services.explanation_aggregation import normalize_model_explanation, rule_indicators_to_explanation
from services.fusion_engine import FusionEngine
from services.pipelines.phishing import _model_explanations
from services.pipelines.phishing_heuristics import score_phishing_rules
from services.pipelines.phishing_features import extract_phishing_features
from services.pipelines.phishing import prepare_phishing_input
from schemas.phishing import PhishingRequest


def branch(status, score=None, score_type=None, response=None):
    result = None
    if status in (PipelineStatus.COMPLETED, PipelineStatus.MOCK):
        result = NormalizedPrediction(
            status=status, score=score, score_type=score_type,
            metadata={"response": response or {}},
        )
    return FusionBranch(status=status, result=result)


class ValidatedStrategy:
    name = "validated_test"

    def combine(self, deepfake, phishing):
        return FusionStrategyResult(
            score=63.5,
            score_type=ScoreType.CALIBRATED_RISK_SCORE,
            risk_level="warning",
            strategy=self.name,
            validation_status="VALIDATED",
            validation_dataset="held-out-test-v1",
            calibration_method="isotonic calibration",
        )


class UnvalidatedStrategy:
    name = "unvalidated_test"

    def combine(self, deepfake, phishing):
        return FusionStrategyResult(
            score=12,
            score_type=ScoreType.CALIBRATED_RISK_SCORE,
            strategy=self.name,
            validation_status="PENDING",
            validation_dataset=None,
            calibration_method=None,
        )


class ExplanationNormalizationTests(unittest.TestCase):
    def test_model_missing_and_empty_explanations_are_explicit(self):
        missing = normalize_model_explanation([], PipelineStatus.MODEL_NOT_CONFIGURED, "TEST")
        empty = normalize_model_explanation([], PipelineStatus.COMPLETED, "TEST")
        self.assertEqual(missing.status, "MODEL_NOT_CONFIGURED")
        self.assertEqual(empty.status, "NOT_AVAILABLE")
        self.assertEqual(empty.items, [])

    def test_only_safe_adapter_supplied_evidence_is_normalized(self):
        bundle = normalize_model_explanation([
            {"name": "face texture", "evidence": ["Texture attribution: https://example.test/private?q=secret"]},
            {"name": "private field", "evidence": ["Contact user@example.test"]},
            {"name": "contribution without evidence", "contribution": 0.9},
        ], PipelineStatus.COMPLETED, "DEEPFAKE_MODEL")
        self.assertEqual(bundle.status, "PARTIAL")
        self.assertEqual(len(bundle.items), 1)
        self.assertIn("https://example.test/", bundle.items[0].evidence[0])
        self.assertNotIn("private", bundle.items[0].evidence[0])
        self.assertIsNone(bundle.items[0].contribution)

    def test_phishing_rule_explanations_stay_separate_from_model_xai(self):
        features = extract_phishing_features(prepare_phishing_input(
            PhishingRequest(url="http://192.0.2.4/verify")
        ))
        indicators, _ = score_phishing_rules(features, type("S", (), {
            "phishing_risk_medium": 20, "phishing_risk_high": 40, "phishing_risk_critical": 70,
            "phishing_rule_points": {"ip_address": 15, "keyword_verification": 7},
        })())
        rule_bundle = rule_indicators_to_explanation(indicators)
        model_bundle = normalize_model_explanation([], PipelineStatus.MODEL_NOT_CONFIGURED, "PHISHING_MODEL")
        self.assertEqual(rule_bundle.status, "AVAILABLE")
        self.assertTrue(all(item.explanation_type == "heuristic_rule" for item in rule_bundle.items))
        self.assertEqual(model_bundle.status, "MODEL_NOT_CONFIGURED")

    def test_phishing_does_not_invent_default_contributions(self):
        from services.explanation_aggregation import ExplanationBundle, ExplanationItem, ExplanationStatus
        bundle = ExplanationBundle(status=ExplanationStatus.AVAILABLE, items=[
            ExplanationItem(id="x", name="feature", source="PHISHING_MODEL",
                            explanation_type="feature", evidence=["adapter evidence"]),
        ])
        signals, factors = _model_explanations(bundle)
        self.assertEqual(signals, [])
        self.assertEqual(factors, [])


class DeepfakeXaiPipelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_mock_video_frames_keep_timestamps_without_exposing_mock_scores(self):
        import numpy as np
        from schemas.deepfake import VideoAnalysisRequest, VideoFrameRequest
        from services.deepfake_service import analyze_video_frames

        class MockAdapter:
            def predict(self, image):
                return NormalizedPrediction(
                    status=PipelineStatus.MOCK, classification="MOCK", score=91,
                    score_type=ScoreType.MOCK, metadata={"mock": True},
                )

        request = VideoAnalysisRequest(
            url="https://video.example/", id="video-1", src="https://video.example/media",
            session_id="a" * 16, duration_seconds=10, segment_start_seconds=1,
            segment_end_seconds=9,
            frames=[VideoFrameRequest(timestamp_seconds=value, data_url="data:image/png;base64," + "A" * 40)
                    for value in (1.5, 4.0, 8.5)],
        )
        with patch("services.deepfake_service.download_image", new=AsyncMock(return_value=np.zeros((4, 4, 3)))), \
             patch("services.deepfake_service.get_deepfake_adapter", return_value=MockAdapter()):
            result = await analyze_video_frames(request)
        self.assertEqual(result.status, PipelineStatus.MOCK)
        self.assertIsNone(result.overall_score)
        self.assertEqual(result.items[0].frame_findings[1].timestamp_seconds, 4.0)
        self.assertTrue(all(frame.score is None for frame in result.items[0].frame_findings))
        self.assertEqual(result.explanation.status, "NOT_AVAILABLE")


class FusionEngineTests(unittest.TestCase):
    def setUp(self):
        self.deepfake = branch(PipelineStatus.COMPLETED, 84, ScoreType.MODEL_SCORE_UNCALIBRATED, {
            "status": "COMPLETED", "score_type": "MODEL_SCORE_UNCALIBRATED",
            "explanation": {"status": "NOT_AVAILABLE", "items": []},
        })
        self.phishing = branch(PipelineStatus.COMPLETED, 15, ScoreType.MODEL_SCORE_UNCALIBRATED, {
            "status": "COMPLETED", "score_type": "MODEL_SCORE_UNCALIBRATED",
            "overall_score": 15,
            "model_explanation": {"status": "NOT_AVAILABLE", "items": []},
            "rule_explanation": {"status": "AVAILABLE", "items": [{
                "id": "heuristic", "name": "External form", "source": "PHISHING_RULE:dom",
                "explanation_type": "heuristic_rule", "evidence": ["Form action points to another host"],
                "rule_points": 20,
            }]},
            "heuristic_analysis": {"score": 99, "recommendations": []},
        })

    def test_two_model_scores_are_not_averaged_by_default(self):
        result = FusionEngine().combine(self.deepfake, self.phishing)
        self.assertEqual(result.status, PipelineStatus.COMPLETED)
        self.assertEqual(result.assessment_status, "UNVALIDATED")
        self.assertFalse(result.fusion_score_available)
        self.assertIsNone(result.combined_score)
        self.assertIsNone(result.risk_level)
        self.assertEqual(result.deepfake_score, 84)
        self.assertEqual(result.phishing_score, 15)
        self.assertEqual(result.combined_indicators[0].rule_points, 20)
        self.assertIsNone(result.overall_assessment.score)

    def test_validated_strategy_is_required_and_can_produce_score(self):
        result = FusionEngine(ValidatedStrategy(), "validated_test").combine(self.deepfake, self.phishing)
        self.assertTrue(result.fusion_score_available)
        self.assertEqual(result.fusion_validation_status, "VALIDATED")
        self.assertEqual(result.score_type, ScoreType.CALIBRATED_RISK_SCORE)
        self.assertEqual(result.combined_score, 63.5)
        self.assertEqual(result.fusion_validation_dataset, "held-out-test-v1")
        self.assertEqual(result.fusion_calibration_method, "isotonic calibration")

    def test_incomplete_strategy_validation_is_rejected(self):
        result = FusionEngine(UnvalidatedStrategy(), "unvalidated_test").combine(self.deepfake, self.phishing)
        self.assertFalse(result.fusion_score_available)
        self.assertEqual(result.fusion_validation_status, "UNVALIDATED")
        self.assertIsNone(result.combined_score)

    def test_missing_branch_is_partial_and_does_not_become_zero(self):
        missing = branch(PipelineStatus.MODEL_NOT_CONFIGURED)
        result = FusionEngine().combine(self.deepfake, missing)
        self.assertEqual(result.status, PipelineStatus.PARTIAL)
        self.assertEqual(result.missing_branches, ["phishing"])
        self.assertIsNone(result.phishing_score)
        self.assertIsNone(result.combined_score)
        self.assertEqual(result.deepfake_score, 84)

    def test_branch_statuses_are_preserved_without_synthetic_scores(self):
        cases = [
            ((PipelineStatus.NO_DATA, PipelineStatus.NO_DATA), PipelineStatus.NO_DATA),
            ((PipelineStatus.MODEL_NOT_CONFIGURED, PipelineStatus.MODEL_NOT_CONFIGURED), PipelineStatus.MODEL_NOT_CONFIGURED),
            ((PipelineStatus.MODEL_ERROR, PipelineStatus.NO_DATA), PipelineStatus.MODEL_ERROR),
            ((PipelineStatus.PROCESSING, PipelineStatus.MODEL_NOT_CONFIGURED), PipelineStatus.PROCESSING),
            ((PipelineStatus.CANCELLED, PipelineStatus.MODEL_NOT_CONFIGURED), PipelineStatus.CANCELLED),
            ((PipelineStatus.MOCK, PipelineStatus.MODEL_NOT_CONFIGURED), PipelineStatus.MOCK),
        ]
        for statuses, expected in cases:
            with self.subTest(statuses=statuses):
                result = FusionEngine().combine(branch(statuses[0]), branch(statuses[1]))
                self.assertEqual(result.status, expected)
                self.assertIsNone(result.combined_score)
                self.assertFalse(result.fusion_score_available)

    def test_mock_score_type_is_not_a_fusable_model_score(self):
        mock = branch(PipelineStatus.MOCK, 99, ScoreType.MOCK, {"status": "MOCK"})
        result = FusionEngine(ValidatedStrategy(), "validated_test").combine(mock, self.phishing)
        self.assertEqual(result.status, PipelineStatus.PARTIAL)
        self.assertIsNone(result.deepfake_score)
        self.assertIsNone(result.combined_score)


class FusionApiIntegrationTests(unittest.TestCase):
    def test_api_returns_branch_and_validation_contract_without_a_score(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from unittest.mock import patch
        from routers.fusion import router

        app = FastAPI()
        app.include_router(router)
        missing_adapter = type("MissingAdapter", (), {
            "predict": lambda self, features: NormalizedPrediction(status=PipelineStatus.MODEL_NOT_CONFIGURED)
        })()
        with patch("services.pipelines.phishing.get_phishing_adapter", return_value=missing_adapter):
            response = TestClient(app).post(
                "/api/v1/fusion/analyze", json={"url": "https://example.test/", "media": []}
            )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertFalse(payload["fusion_score_available"])
        self.assertIsNone(payload["combined_score"])
        self.assertEqual(payload["fusion_strategy"], "disabled")
        self.assertIn("assessment_status", payload)
        self.assertIn("missing_branches", payload)


if __name__ == "__main__":
    unittest.main()
