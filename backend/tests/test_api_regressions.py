"""API-level regression tests using lightweight adapters and local image data."""
from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, patch

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from routers.deepfake import router as deepfake_router
from routers.fusion import router as fusion_router
from routers.phishing import router as phishing_router
from schemas.model import ModelInfo, NormalizedPrediction, PipelineStatus, ScoreType


class StaticAdapter:
    def __init__(self, prediction: NormalizedPrediction):
        self.prediction = prediction

    def predict(self, _input):
        return self.prediction


def make_api_client() -> TestClient:
    app = FastAPI()
    app.include_router(deepfake_router)
    app.include_router(phishing_router)
    app.include_router(fusion_router)
    return TestClient(app)


class DeepfakeApiRegressionTests(unittest.TestCase):
    def setUp(self):
        self.client = make_api_client()

    def test_completed_prediction_is_returned_with_uncalibrated_score_type(self):
        prediction = NormalizedPrediction(
            status=PipelineStatus.COMPLETED,
            classification="DEEPFAKE",
            score=93.5,
            score_type=ScoreType.MODEL_SCORE_UNCALIBRATED,
            processing_time_ms=4.2,
            metadata={
                "model_version": "test-xception-onnx",
                "face_detected": True,
                "face_bbox": [10, 12, 40, 42],
                "face_count": 2,
                "face_findings": [
                    {"face_index": 1, "face_bbox": [10, 12, 40, 42], "deepfake_score": 22.0,
                     "classification": "AUTHENTIC"},
                    {"face_index": 2, "face_bbox": [50, 20, 90, 60], "deepfake_score": 93.5,
                     "classification": "DEEPFAKE"},
                ],
            },
        )
        with patch("services.deepfake_service.download_image", new=AsyncMock(
            return_value=np.zeros((48, 48, 3), dtype=np.uint8)
        )), patch("services.deepfake_service.get_deepfake_adapter", return_value=StaticAdapter(prediction)):
            response = self.client.post("/api/v1/deepfake/analyze", json={
                "url": "https://page.example.test/",
                "media": [{"id": "photo-1", "src": "https://cdn.example.test/face.jpg", "type": "image"}],
            })

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "COMPLETED")
        self.assertEqual(body["classification"], "DEEPFAKE")
        self.assertEqual(body["overall_score"], 93.5)
        self.assertEqual(body["score_type"], "MODEL_SCORE_UNCALIBRATED")
        self.assertTrue(body["items"][0]["face_detected"])
        self.assertEqual(body["items"][0]["face_count"], 2)
        self.assertEqual(len(body["items"][0]["face_findings"]), 2)
        self.assertEqual(body["items"][0]["face_findings"][1]["deepfake_score"], 93.5)

    def test_no_face_result_does_not_turn_into_authentic_prediction(self):
        prediction = NormalizedPrediction(
            status=PipelineStatus.NO_DATA,
            metadata={"model_version": "test-xception-onnx", "face_detected": False,
                      "no_data_reason": "No face found."},
        )
        with patch("services.deepfake_service.download_image", new=AsyncMock(
            return_value=np.zeros((48, 48, 3), dtype=np.uint8)
        )), patch("services.deepfake_service.get_deepfake_adapter", return_value=StaticAdapter(prediction)):
            response = self.client.post("/api/v1/deepfake/analyze", json={
                "url": "https://page.example.test/",
                "media": [{"id": "photo-1", "src": "https://cdn.example.test/no-face.jpg", "type": "image"}],
            })

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "NO_DATA")
        self.assertIsNone(body["overall_score"])
        self.assertIsNone(body["classification"])
        self.assertFalse(body["items"][0]["face_detected"])

    def test_image_endpoint_rejects_video_payload(self):
        response = self.client.post("/api/v1/deepfake/analyze", json={
            "url": "https://page.example.test/",
            "media": [{"id": "video-1", "src": "https://cdn.example.test/clip.mp4", "type": "video"}],
        })
        self.assertEqual(response.status_code, 422)

    def test_request_cannot_exceed_ten_media_items(self):
        response = self.client.post("/api/v1/deepfake/analyze", json={
            "url": "https://page.example.test/",
            "media": [{"id": f"photo-{i}", "src": f"https://cdn.example.test/{i}.jpg", "type": "image"}
                      for i in range(11)],
        })
        self.assertEqual(response.status_code, 422)


class PhishingApiRegressionTests(unittest.TestCase):
    def setUp(self):
        self.client = make_api_client()

    def test_model_prediction_keeps_calibration_type_and_removes_url_secret(self):
        adapter = StaticAdapter(NormalizedPrediction(
            status=PipelineStatus.COMPLETED,
            classification="PHISHING",
            score=84.0,
            score_type=ScoreType.CALIBRATED_PROBABILITY,
            metadata={"model_version": "test-phishing", "threshold": 0.72,
                      "route": "url_fallback", "probability_scope": "source_cohort"},
            explanation=[{"id": "test-signal", "name": "URL pattern",
                          "evidence": ["Test adapter evidence."], "contribution": 0.4}],
        ))
        with patch("services.pipelines.phishing.get_phishing_adapter", return_value=adapter):
            response = self.client.post("/api/v1/phishing/analyze", json={
                "url": "https://login.example.test/path?token=DO_NOT_ECHO",
                "content": "Please verify your account.",
            })

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "COMPLETED")
        self.assertEqual(body["classification"], "PHISHING")
        self.assertEqual(body["overall_score"], 84.0)
        self.assertEqual(body["score_type"], "CALIBRATED_PROBABILITY")
        self.assertEqual(body["url_analysis"]["scanned_url"], "https://login.example.test/")
        self.assertNotIn("DO_NOT_ECHO", response.text)

    def test_invalid_scheme_is_rejected_before_model_inference(self):
        with patch("services.pipelines.phishing.get_phishing_adapter") as get_adapter:
            response = self.client.post("/api/v1/phishing/analyze", json={"url": "javascript:alert(1)"})
        self.assertEqual(response.status_code, 422)
        get_adapter.assert_not_called()


class HealthEndpointRegressionTests(unittest.TestCase):
    def test_health_returns_per_module_readiness(self):
        from main import health

        app = FastAPI()
        app.add_api_route("/health", health, methods=["GET"])
        ready = StaticAdapter(NormalizedPrediction(status=PipelineStatus.COMPLETED))
        ready.get_model_info = lambda: ModelInfo(configured=True, loaded=True, version="test-model")
        with patch("services.model_adapters.registry.get_deepfake_adapter", return_value=ready), \
             patch("services.model_adapters.registry.get_phishing_adapter", return_value=ready):
            response = TestClient(app).get("/health")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["modules"]["deepfake"]["loaded"])
        self.assertTrue(body["modules"]["phishing"]["loaded"])


if __name__ == "__main__":
    unittest.main()
