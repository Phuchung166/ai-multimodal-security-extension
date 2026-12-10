"""DINOv2 adapter contract tests that do not require loading the large checkpoint."""
from __future__ import annotations

from pathlib import Path
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from schemas.model import ModelInfo, PipelineStatus, ScoreType
from services.model_adapters.dinov2 import Dinov2Adapter


class FakeDinoModel:
    def __init__(self, scores):
        self.scores = iter(scores)
        self.calls = 0

    def __call__(self, batch, training=False):
        self.calls += 1
        return {"fused": np.asarray([[next(self.scores)]], dtype=np.float32)}


class DINOv2AdapterTests(unittest.TestCase):
    def test_missing_checkpoint_is_reported_as_not_configured(self):
        adapter = Dinov2Adapter()
        adapter.settings = SimpleNamespace(
            mock_adapters=False,
            deepfake_model_version="dino-fixture",
            dinov2_checkpoint_path=Path("missing_dinov2_fixture.keras"),
        )
        result = adapter.load_model()
        self.assertFalse(result.loaded)
        self.assertFalse(result.configured)
        self.assertIn("checkpoint is missing", result.error)

    def test_dino_model_scores_each_face_and_uses_highest_score(self):
        adapter = Dinov2Adapter()
        adapter.settings = SimpleNamespace(
            mock_adapters=False,
            deepfake_threshold=0.5,
            deepfake_model_version="dino-fixture",
            dinov2_checkpoint_path=Path("unused.keras"),
        )
        adapter._keras_model = FakeDinoModel([0.18, 0.87])
        adapter._dinov2_gradcam_model = None
        faces = [
            (np.zeros((380, 380, 3), dtype=np.uint8), (10, 20, 110, 120)),
            (np.ones((380, 380, 3), dtype=np.uint8), (130, 30, 230, 130)),
        ]
        fake_detector = ModuleType("services.face_detector")
        fake_detector.detect_and_crop_faces = lambda *_args, **_kwargs: faces
        with patch.object(adapter, "get_model_info", return_value=ModelInfo(
            configured=True, loaded=True, version="dino-fixture"
        )), patch.dict("sys.modules", {"services.face_detector": fake_detector}):
            result = adapter.predict(np.zeros((300, 300, 3), dtype=np.uint8))

        self.assertEqual(result.status, PipelineStatus.COMPLETED, result.model_dump())
        self.assertEqual(result.score_type, ScoreType.MODEL_SCORE_UNCALIBRATED)
        self.assertEqual(result.score, 87.0)
        self.assertEqual(result.classification, "DEEPFAKE")
        self.assertEqual(adapter._keras_model.calls, 2)
        self.assertEqual(result.metadata["face_count"], 2)
        self.assertEqual(result.metadata["face_bbox"], [130, 30, 230, 130])
        self.assertFalse(result.metadata["grad_cam_available"])


if __name__ == "__main__":
    unittest.main()
