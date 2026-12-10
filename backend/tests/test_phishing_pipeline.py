"""Focused tests for model-independent Phishing extraction and status handling."""
import asyncio
import socket
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from config import get_settings
from schemas.model import FusionBranch, NormalizedPrediction, PipelineStatus
from schemas.phishing import PhishingRequest
from services.fusion_engine import FusionEngine
from services.pipelines.phishing import analyze_phishing_pipeline, prepare_phishing_input
from services.pipelines.phishing_features import extract_phishing_features
from services.pipelines.phishing_heuristics import score_phishing_rules
from routers.phishing import router as phishing_router


def extract(url: str, content: str = "", dom: dict | None = None) -> dict:
    request = PhishingRequest(url=url, content=content, dom=dom or {})
    return extract_phishing_features(prepare_phishing_input(request))


class MissingModelAdapter:
    def predict(self, features):
        return NormalizedPrediction(status=PipelineStatus.MODEL_NOT_CONFIGURED)


class BrokenModelAdapter:
    def predict(self, features):
        raise RuntimeError("adapter unavailable")


class CompletedModelAdapter:
    def predict(self, features):
        return NormalizedPrediction(status=PipelineStatus.COMPLETED, classification="PHISHING", score=86.0)


class MockModelAdapter:
    def predict(self, features):
        return NormalizedPrediction(status=PipelineStatus.MOCK, classification="MOCK", score=50.0)


class PhishingFeatureTests(unittest.TestCase):
    def test_regular_url_features(self):
        features = extract("https://www.example.com/catalog/item")
        self.assertEqual(features["url_features"]["registered_domain"], "example.com")
        self.assertEqual(features["url_features"]["subdomain_count"], 1)
        self.assertTrue(features["url_features"]["has_https"])
        self.assertEqual(features["url_features"]["path_depth"], 2)

    def test_ip_long_and_many_subdomains(self):
        ip_features = extract("http://192.0.2.4/login")
        self.assertTrue(ip_features["url_features"]["is_ip_address"])
        long_features = extract("https://example.com/" + "x" * 220)
        self.assertGreaterEqual(long_features["url_features"]["url_length"], 180)
        nested = extract("https://one.two.three.four.example.com/")
        self.assertGreaterEqual(nested["url_features"]["subdomain_count"], 4)

    def test_shortener_and_brand_lookalikes(self):
        short = extract("https://bit.ly/abc")
        self.assertTrue(short["url_features"]["is_shortener"])
        typo = extract("https://paypa1.com/")
        self.assertEqual(typo["url_features"]["brand_match"]["match_type"], "typosquatting")
        compound = extract("https://paypal-login.com/")
        self.assertEqual(compound["url_features"]["brand_match"]["match_type"], "brand_in_domain_label")
        unicode_host = extract("https://раypal.com/")  # first two characters are Cyrillic
        self.assertEqual(unicode_host["url_features"]["brand_match"]["match_type"], "homograph")

    def test_domain_length_and_query_shape_rules(self):
        long_domain = extract("https://" + "a" * 45 + ".example.com/")
        many_queries = extract("https://example.com/?" + "&".join(f"k{i}=v" for i in range(8)))
        long_indicators, _ = score_phishing_rules(long_domain, get_settings())
        query_indicators, _ = score_phishing_rules(many_queries, get_settings())
        self.assertIn("Hostname length", long_indicators[0].evidence[0])
        self.assertTrue(any("query parameters" in item for item in query_indicators[0].evidence))

    def test_content_categories_and_ordinary_keyword(self):
        lure = extract(
            "https://accounts.example.net/",
            "Urgent: verify your account. Enter OTP now and claim your prize with a bank payment.",
        )
        categories = lure["content_features"]["keyword_categories"]
        self.assertTrue(categories["account_verification"]["matches"])
        self.assertTrue(categories["otp"]["matches"])
        self.assertTrue(categories["banking_payment"]["matches"])
        self.assertTrue(categories["prize_reward"]["matches"])
        normal = extract("https://example.org/", "Bank offices publish ordinary opening hours.")
        indicators, assessment = score_phishing_rules(normal, get_settings())
        self.assertEqual(len(indicators), 1)
        self.assertEqual(assessment.risk_level, "LOW")

    def test_rule_points_and_risk_thresholds_are_configurable(self):
        features = extract("http://192.0.2.1/")
        settings = SimpleNamespace(
            phishing_risk_medium=3, phishing_risk_high=5, phishing_risk_critical=7,
            phishing_rule_points={"ip_address": 7},
        )
        indicators, assessment = score_phishing_rules(features, settings)
        self.assertEqual(assessment.score, sum(item.points for item in indicators))
        self.assertEqual(assessment.risk_level, "CRITICAL")
        self.assertEqual(assessment.thresholds["critical"], 7)

    def test_forms_metadata_never_contains_entered_values(self):
        features = extract("https://portal.example/", dom={
            "forms": [{"action": "https://collect.example/post?token=FORM_SECRET", "has_password": True,
                       "has_email": True, "has_sensitive_field": True, "inputs": 3}],
        })
        serialized = repr(features)
        self.assertNotIn("FORM_SECRET", serialized)
        self.assertEqual(features["behavior_features"]["external_form_count"], 1)
        self.assertEqual(features["content_features"]["forms"][0]["action_origin"], "https://collect.example/")

    def test_url_query_and_user_info_are_removed_from_adapter_input(self):
        prepared = prepare_phishing_input(PhishingRequest(
            url="https://user:URL_SECRET@example.com/private/path?token=QUERY_SECRET&next=x",
        ))
        features = extract_phishing_features(prepared)
        serialized = repr(features) + repr(prepared)
        self.assertNotIn("URL_SECRET", serialized)
        self.assertNotIn("QUERY_SECRET", serialized)
        self.assertEqual(features["url"], "https://example.com/")
        self.assertEqual(features["url_features"]["query_parameter_count"], 2)
        self.assertTrue(features["url_features"]["has_url_credentials"])

    def test_empty_and_bounded_inputs(self):
        features = extract("https://example.com/")
        self.assertEqual(features["content_features"]["text_length"], 0)
        with self.assertRaises(ValueError):
            prepare_phishing_input(PhishingRequest(url="javascript:alert(1)"))
        with self.assertRaises(ValueError):
            PhishingRequest(url="https://example.com", content="x" * 20_001)


class PhishingPipelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_missing_model_keeps_scores_null_and_exposes_heuristic(self):
        with patch("services.pipelines.phishing.get_phishing_adapter", return_value=MissingModelAdapter()):
            result = await analyze_phishing_pipeline(PhishingRequest(
                url="https://example.com/", content="Please verify your account and enter OTP."
            ))
        self.assertEqual(result.status, PipelineStatus.MODEL_NOT_CONFIGURED)
        self.assertIsNone(result.classification)
        self.assertIsNone(result.overall_score)
        self.assertIsNotNone(result.heuristic_analysis)
        self.assertFalse(result.heuristic_analysis.is_probability)
        self.assertGreater(result.heuristic_analysis.score, 0)

    async def test_adapter_error_preserves_heuristic_but_no_model_score(self):
        with patch("services.pipelines.phishing.get_phishing_adapter", return_value=BrokenModelAdapter()):
            result = await analyze_phishing_pipeline(PhishingRequest(url="https://example.com/"))
        self.assertEqual(result.status, PipelineStatus.MODEL_ERROR)
        self.assertIsNone(result.overall_score)
        self.assertIsNone(result.url_score)
        self.assertEqual(result.signals, [])
        self.assertEqual(result.xai.factors, [])
        self.assertIsNotNone(result.heuristic_analysis)
        self.assertIn("adapter unavailable", result.error)

    async def test_model_and_heuristic_scores_stay_separate(self):
        with patch("services.pipelines.phishing.get_phishing_adapter", return_value=CompletedModelAdapter()):
            result = await analyze_phishing_pipeline(PhishingRequest(
                url="https://example.com/", content="Please verify your account and enter OTP."
            ))
        self.assertEqual(result.status, PipelineStatus.COMPLETED)
        self.assertEqual(result.overall_score, 86.0)  # backward-compatible model score alias
        self.assertEqual(result.model_prediction_score, 86.0)
        self.assertIsNone(result.calibrated_risk_score)
        self.assertIsNone(result.final_risk_assessment)
        self.assertNotEqual(result.heuristic_analysis.score, result.model_prediction_score)

    async def test_explicit_mock_does_not_appear_as_a_model_score(self):
        with patch("services.pipelines.phishing.get_phishing_adapter", return_value=MockModelAdapter()):
            result = await analyze_phishing_pipeline(PhishingRequest(url="https://example.com/"))
        self.assertEqual(result.status, PipelineStatus.MOCK)
        self.assertEqual(result.classification, "MOCK")
        self.assertIsNone(result.overall_score)
        self.assertIsNone(result.model_prediction_score)
        self.assertIsNotNone(result.heuristic_analysis)

    async def test_fusion_ignores_heuristic_only_branch(self):
        phishing = FusionBranch(
            status=PipelineStatus.MODEL_NOT_CONFIGURED,
            result=NormalizedPrediction(status=PipelineStatus.MODEL_NOT_CONFIGURED, score=None,
                                        metadata={"heuristic_score": 99}),
        )
        deepfake = FusionBranch(status=PipelineStatus.MODEL_NOT_CONFIGURED,
                                 result=NormalizedPrediction(status=PipelineStatus.MODEL_NOT_CONFIGURED))
        fused = FusionEngine().combine(deepfake, phishing)
        self.assertEqual(fused.status, PipelineStatus.MODEL_NOT_CONFIGURED)
        self.assertEqual(fused.deepfake["status"], "MODEL_NOT_CONFIGURED")
        self.assertEqual(fused.phishing["status"], "MODEL_NOT_CONFIGURED")
        self.assertNotIn("combined_score", fused.model_dump())


class PhishingApiIntegrationTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(phishing_router)
        self.client = TestClient(app)

    def test_endpoint_returns_features_without_model_verdict_or_url_secrets(self):
        with patch("services.pipelines.phishing.get_phishing_adapter", return_value=MissingModelAdapter()), \
             patch.object(socket, "create_connection", side_effect=AssertionError("backend must not fetch URLs")):
            response = self.client.post("/api/v1/phishing/analyze", json={
                "url": "https://example.com/path?token=API_SECRET",
                "content": "Sign in to verify your account.",
            })
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["status"], "MODEL_NOT_CONFIGURED")
        self.assertIsNone(payload["overall_score"])
        self.assertIsNone(payload["model_prediction_score"])
        self.assertIsNone(payload["calibrated_risk_score"])
        self.assertIsNone(payload["final_risk_assessment"])
        self.assertEqual(payload["heuristic_analysis"]["status"], "HEURISTIC_ONLY")
        self.assertNotIn("API_SECRET", response.text)
        self.assertEqual(payload["url_analysis"]["scanned_url"], "https://example.com/")

    def test_endpoint_rejects_non_http_schemes(self):
        response = self.client.post("/api/v1/phishing/analyze", json={"url": "javascript:alert(1)"})
        self.assertEqual(response.status_code, 422)


class FakeLinearBundleModel:
    """Minimal pickleable stand-in matching the bundle's Classical logit/contribution interface."""

    def __init__(self, logit_value: float, tag: str) -> None:
        self.logit_value = float(logit_value)
        self.tag = tag

    def logits(self, records):
        return [self.logit_value for _ in records]

    def contributions(self, records, top: int = 8):
        return {
            "method": "exact linear raw-logit contributions",
            "features": [{"feature": f"word:{self.tag}", "contribution": self.logit_value}],
        }


class DualTfidfAdapterTests(unittest.TestCase):
    def _build_temp_bundle(self, root_dir: str, *, include_vn: bool, vn_logit: float = 4.0, std_logit: float = -4.0) -> "Path":
        import hashlib
        import json
        import shutil
        from pathlib import Path
        import joblib

        repo_bundle = Path(__file__).resolve().parents[2] / "modulePhishing" / "bundle"
        bundle = Path(root_dir) / "bundle"
        models_dir = bundle / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("common.py", "classical.py", "dataset_extract.py", "preprocess.json"):
            shutil.copy2(repo_bundle / fname, bundle / fname)

        joblib.dump(FakeLinearBundleModel(std_logit, "std"), models_dir / "tfidf_full.joblib")
        joblib.dump(FakeLinearBundleModel(-3.0, "url"), models_dir / "tfidf_url.joblib")
        if include_vn:
            joblib.dump(FakeLinearBundleModel(vn_logit, "vn6x"), models_dir / "tfidf_full_vn_6x.joblib")

        unit_cal = {"calibrator": {"a": 1.0, "b": 0.0, "method": "positive-slope Platt"}, "threshold": 0.85}
        runtime = {
            "dataset_id": "test-cohort",
            "data_config": json.loads((repo_bundle / "runtime.json").read_text(encoding="utf-8"))["data_config"],
            "winner": {"kind": "classical", "path": "models/tfidf_full.joblib"},
            "winner_name": "tfidf_full",
            "winner_calibration": unit_cal,
            "fallback": {"kind": "classical", "path": "models/tfidf_url.joblib"},
            "fallback_calibration": unit_cal,
            "classifier_options": {
                "tfidf_full": {"kind": "classical", "path": "models/tfidf_full.joblib"},
                "tfidf_full_vn_6x": {"kind": "classical", "path": "models/tfidf_full_vn_6x.joblib"},
            },
            "models": {
                "tfidf_full": unit_cal,
                "tfidf_full_vn_6x": unit_cal,
                "tfidf_url": unit_cal,
            },
        }
        (bundle / "runtime.json").write_text(json.dumps(runtime), encoding="utf-8")

        files = {}
        for p in bundle.rglob("*"):
            if p.is_file():
                rel = p.relative_to(bundle).as_posix()
                files[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
        (bundle / "manifest.json").write_text(json.dumps({"files": files}), encoding="utf-8")
        return Path(root_dir)

    def test_dual_tfidf_runs_both_models_when_present_and_falls_back_without_html(self):
        import tempfile
        from schemas.model import ScoreType
        from services.model_adapters.phishing import PhishingAdapter

        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = self._build_temp_bundle(tmpdir, include_vn=True, std_logit=-3.0, vn_logit=4.0)
            with patch("services.model_adapters.phishing.get_settings", return_value=SimpleNamespace(
                phishing_model_dir=model_dir, phishing_classifier=None,
                phishing_dual_tfidf=True, phishing_model_version="phishing-unconfigured", mock_adapters=False,
            )):
                adapter = PhishingAdapter()
                info = adapter.load_model()
                self.assertTrue(info.loaded, info.error)
                self.assertIn("dual_tfidf", info.version)

                html = "<html><body><h1>Xac minh tai khoan</h1><p>Nhap ma OTP ngay.</p></body></html>"
                dual_pred = adapter.predict({"_runtime_context": {"url": "https://vn-bank.example/", "html": html}})
                self.assertEqual(dual_pred.status, PipelineStatus.COMPLETED)
                self.assertEqual(dual_pred.classification, "PHISHING")
                self.assertEqual(dual_pred.score_type, ScoreType.MODEL_SCORE_UNCALIBRATED)
                rows = dual_pred.metadata["model_predictions"]
                self.assertEqual([r["model_name"] for r in rows], ["tfidf_full", "tfidf_full_vn_6x"])
                self.assertEqual(rows[0]["classification"], "LEGITIMATE")
                self.assertEqual(rows[1]["classification"], "PHISHING")
                self.assertEqual(rows[1]["score_type"], ScoreType.CALIBRATED_PROBABILITY.value)

                url_pred = adapter.predict({"_runtime_context": {"url": "https://vn-bank.example/", "html": None}})
                self.assertEqual(url_pred.metadata["route"], "url_fallback")
                self.assertEqual(url_pred.score_type, ScoreType.CALIBRATED_PROBABILITY)

    def test_dual_tfidf_reports_missing_vn_model_cleanly_without_breaking_single_route(self):
        import tempfile
        from schemas.model import ScoreType
        from services.model_adapters.phishing import PhishingAdapter

        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = self._build_temp_bundle(tmpdir, include_vn=False, std_logit=-3.0)
            with patch("services.model_adapters.phishing.get_settings", return_value=SimpleNamespace(
                phishing_model_dir=model_dir, phishing_classifier=None,
                phishing_dual_tfidf=True, phishing_model_version="phishing-unconfigured", mock_adapters=False,
            )):
                adapter = PhishingAdapter()
                info = adapter.load_model()
                self.assertTrue(info.loaded, info.error)
                html = "<html><body><h1>Hello</h1><p>Example page.</p></body></html>"
                pred = adapter.predict({"_runtime_context": {"url": "https://example.org/", "html": html}})
                self.assertEqual(pred.score_type, ScoreType.CALIBRATED_PROBABILITY)
                self.assertEqual(pred.metadata["route"], "tfidf_full")
                self.assertEqual(pred.metadata["dual_tfidf"]["missing_optional_models"], ["tfidf_full_vn_6x"])


if __name__ == "__main__":
    unittest.main()
