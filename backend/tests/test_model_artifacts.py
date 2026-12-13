"""Smoke tests for the actual ONNX and Phishing artifacts shipped with this workspace.

These checks establish that artifacts load and obey their runtime contracts. They
do not measure classification accuracy or validate the model decision threshold.
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

from schemas.model import PipelineStatus, ScoreType
from services.model_adapters.phishing import PhishingAdapter


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


class DeepfakeOnnxArtifactTests(unittest.TestCase):
    def test_selected_onnx_loads_and_runs_expected_tensor_contract(self):
        import onnxruntime as ort

        model_path = REPOSITORY_ROOT / "moduleDeepfake" / "weights" / "xception_frequency_v2_selected.onnx"
        self.assertTrue(model_path.is_file(), f"Required local ONNX artifact is missing: {model_path}")

        session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.assertEqual(session.get_providers()[0], "CPUExecutionProvider")
        model_input = session.get_inputs()[0]
        self.assertEqual(model_input.shape, [1, 380, 380, 3])
        model_output = session.get_outputs()[0]
        output = session.run(
            [model_output.name],
            {model_input.name: np.zeros((1, 380, 380, 3), dtype=np.float32)},
        )[0]

        self.assertEqual(output.shape, (1, 1))
        self.assertTrue(np.isfinite(output).all())
        self.assertTrue(np.all((output >= 0.0) & (output <= 1.0)))


class PhishingBundleArtifactTests(unittest.TestCase):
    def test_packaged_bundle_loads_and_returns_calibrated_scores_on_both_routes(self):
        adapter = PhishingAdapter()
        info = adapter.load_model()
        self.assertTrue(info.loaded, info.error)

        html_page = """<!doctype html><html><head><title>Example Domain</title></head>
        <body><h1>Example Domain</h1><p>This domain is for illustrative examples.</p></body></html>"""
        predictions = [
            adapter.predict({"_runtime_context": {"url": "https://example.org/", "html": html_page}}),
            adapter.predict({"_runtime_context": {"url": "https://example.org/", "html": None}}),
        ]
        self.assertEqual([item.status for item in predictions], [PipelineStatus.COMPLETED] * 2)
        self.assertEqual([item.score_type for item in predictions], [ScoreType.CALIBRATED_PROBABILITY] * 2)
        self.assertEqual(predictions[0].metadata["route"], "tfidf_full_vn_6x")
        self.assertEqual(predictions[1].metadata["route"], "url_fallback")
        for prediction in predictions:
            self.assertIsNotNone(prediction.score)
            self.assertTrue(math.isfinite(prediction.score))
            self.assertGreaterEqual(prediction.score, 0.0)
            self.assertLessEqual(prediction.score, 100.0)


class Dinov2CheckpointArtifactTests(unittest.TestCase):
    def test_selected_dinov2_checkpoint_loads_infers_and_generates_gradcam(self):
        import os
        import tempfile

        os.environ.setdefault("KERAS_HOME", str(Path(tempfile.gettempdir()) / "keras_test_home"))
        if str(REPOSITORY_ROOT) not in sys.path:
            sys.path.insert(0, str(REPOSITORY_ROOT))
        from services.model_adapters.dinov2 import Dinov2Adapter

        adapter = Dinov2Adapter()
        info = adapter.load_model()
        self.assertTrue(info.loaded, info.error)
        self.assertEqual(info.model_details[0].get("gradcam"), "DCT-8 feature map 12x12")

        sample = np.full((1, 380, 380, 3), 128.0, dtype=np.float32)
        output = adapter._keras_model(sample, training=False)
        probability = adapter._probability(output)
        self.assertTrue(math.isfinite(probability))
        self.assertGreaterEqual(probability, 0.0)
        self.assertLessEqual(probability, 1.0)

        overlay = adapter._gradcam(adapter._keras_model, sample)
        self.assertIsNotNone(overlay)
        self.assertTrue(overlay.startswith("data:image/"))


if __name__ == "__main__":
    unittest.main()
