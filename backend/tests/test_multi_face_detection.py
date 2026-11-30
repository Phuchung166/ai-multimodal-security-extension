"""Regression coverage for independent per-face Deepfake inference."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from schemas.model import ModelInfo, PipelineStatus, ScoreType
from services.model_adapters.deepfake import DeepfakeAdapter


class SequencedOnnxSession:
    def __init__(self, scores):
        self.scores = iter(scores)
        self.calls = 0

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, _outputs, _feeds):
        self.calls += 1
        return [np.asarray([[next(self.scores)]], dtype=np.float32)]


class MultiFacePredictionTests(unittest.TestCase):
    def test_all_detected_faces_are_scored_and_highest_face_controls_image_label(self):
        settings = SimpleNamespace(
            mock_adapters=False,
            deepfake_threshold=0.5,
            active_model="xception_frequency_v2",
            deepfake_model_version="test-multi-face",
            weights_path_for_model=lambda _name: Path("unused.h5"),
        )
        adapter = DeepfakeAdapter()
        adapter.settings = settings
        adapter._session = SequencedOnnxSession([0.18, 0.87])
        adapter._onnx_input = "image"
        adapter._onnx_output = "score"
        adapter._load_gradcam_model = lambda: None

        faces = [
            (np.zeros((380, 380, 3), dtype=np.uint8), (10, 20, 110, 120)),
            (np.ones((380, 380, 3), dtype=np.uint8), (130, 30, 230, 130)),
        ]
        with patch.object(adapter, "get_model_info", return_value=ModelInfo(
            configured=True, loaded=True, version="test-multi-face"
        )), patch("services.face_detector.detect_and_crop_faces", return_value=faces):
            result = adapter.predict(np.zeros((300, 300, 3), dtype=np.uint8))

        self.assertEqual(result.status, PipelineStatus.COMPLETED, result.model_dump())
        self.assertEqual(result.score_type, ScoreType.MODEL_SCORE_UNCALIBRATED)
        self.assertEqual(result.score, 87.0)
        self.assertEqual(result.classification, "DEEPFAKE")
        self.assertEqual(adapter._session.calls, 2)
        self.assertEqual(result.metadata["face_count"], 2)
        self.assertEqual(result.metadata["face_bbox"], [130, 30, 230, 130])
        self.assertEqual([row["face_index"] for row in result.metadata["face_findings"]], [1, 2])


if __name__ == "__main__":
    unittest.main()
