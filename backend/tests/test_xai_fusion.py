"""XAI normalization and branch-status orchestration tests."""
import unittest
from unittest.mock import AsyncMock, patch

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
        self.deepfake = branch(PipelineStatus.COMPLETED, 84, ScoreType.MODEL_SCORE_UNCALIBRATED)
        self.phishing = branch(PipelineStatus.COMPLETED, 15, ScoreType.MODEL_SCORE_UNCALIBRATED)

    def test_completed_branches_remain_separate(self):
        result = FusionEngine().combine(self.deepfake, self.phishing)
        self.assertEqual(result.status, PipelineStatus.COMPLETED)
        self.assertEqual(result.branches, {"deepfake": "COMPLETED", "phishing": "COMPLETED"})
        self.assertEqual(result.deepfake["result"]["score"], 84)
        self.assertEqual(result.phishing["result"]["score"], 15)
        self.assertNotIn("combined_score", result.model_dump())
        self.assertNotIn("risk_level", result.model_dump())

    def test_missing_branch_is_partial_and_stays_missing(self):
        missing = branch(PipelineStatus.MODEL_NOT_CONFIGURED)
        result = FusionEngine().combine(self.deepfake, missing)
        self.assertEqual(result.status, PipelineStatus.PARTIAL)
        self.assertEqual(result.deepfake["status"], "COMPLETED")
        self.assertEqual(result.phishing["status"], "MODEL_NOT_CONFIGURED")
        self.assertIsNone(result.phishing["result"])
        self.assertNotIn("combined_score", result.model_dump())

    def test_operational_statuses_are_preserved(self):
        cases = [
            ((PipelineStatus.NO_DATA, PipelineStatus.NO_DATA), PipelineStatus.NO_DATA),
            ((PipelineStatus.MODEL_NOT_CONFIGURED, PipelineStatus.MODEL_NOT_CONFIGURED),
             PipelineStatus.MODEL_NOT_CONFIGURED),
            ((PipelineStatus.MODEL_ERROR, PipelineStatus.NO_DATA), PipelineStatus.MODEL_ERROR),
            ((PipelineStatus.PROCESSING, PipelineStatus.MODEL_NOT_CONFIGURED), PipelineStatus.PROCESSING),
            ((PipelineStatus.CANCELLED, PipelineStatus.MODEL_NOT_CONFIGURED), PipelineStatus.CANCELLED),
            ((PipelineStatus.MOCK, PipelineStatus.MODEL_NOT_CONFIGURED), PipelineStatus.MOCK),
        ]
        for statuses, expected in cases:
            with self.subTest(statuses=statuses):
                result = FusionEngine().combine(branch(statuses[0]), branch(statuses[1]))
                self.assertEqual(result.status, expected)
                self.assertNotIn("combined_score", result.model_dump())


class MediaRelationGuardTests(unittest.TestCase):
    def test_generic_placeholder_alt_does_not_escalate_to_strong_structural_convergence(self):
        import asyncio
        from services.media_relation import fuse_multimodal_evidence, inspect_media_relations

        phishing = {"classification": "PHISHING", "status": "COMPLETED", "heuristic_analysis": {}}
        deepfake = {"items": [{"id": "img_0", "status": "COMPLETED", "classification": "DEEPFAKE", "deepfake_score": 92.0}]}
        generic_media = [{
            "id": "img_0", "dom_relation": "SAME_SEMANTIC_CONTAINER",
            "context_source": "ALT", "context_text": "image",
            "action_text": "Đăng nhập ngay", "dom_container_type": "figure",
        }]
        rel_generic = asyncio.run(inspect_media_relations(generic_media, deepfake))
        fused_generic = fuse_multimodal_evidence(phishing, deepfake, rel_generic)
        self.assertEqual(fused_generic["media_evidence"][0]["relation_strength"], "MODERATE")
        self.assertEqual(fused_generic["decision"], "REVIEW_RELATIONAL_SUPPORT")

        meaningful_media = [{**generic_media[0], "context_text": "Ảnh đại diện xác thực tài khoản"}]
        rel_meaningful = asyncio.run(inspect_media_relations(meaningful_media, deepfake))
        fused_meaningful = fuse_multimodal_evidence(phishing, deepfake, rel_meaningful)
        self.assertEqual(fused_meaningful["media_evidence"][0]["relation_strength"], "STRONG")
        self.assertEqual(fused_meaningful["decision"], "STRUCTURAL_CONVERGENCE")


if __name__ == "__main__":
    unittest.main()
