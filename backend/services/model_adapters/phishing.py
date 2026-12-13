"""Adapter for the supplied calibrated TF-IDF URL + page model."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from config import get_settings
from schemas.model import ModelInfo, NormalizedPrediction, PipelineStatus, ScoreType

PRIMARY_MODEL = "tfidf_full_vn_6x"
FALLBACK_MODEL = "tfidf_url"


class PhishingAdapter:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.bundle_dir = Path(self.settings.phishing_model_dir) / "bundle"
        self._models: dict[str, object] = {}
        self._runtime: dict = {}
        self._parser = None
        self._error: str | None = None

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _load_classical_class(self):
        """Load the bundle's own modules under their original pickle names."""
        bundle = self.bundle_dir.resolve()
        common_path = bundle / "common.py"
        classical_path = bundle / "classical.py"
        for name, path in (("common", common_path), ("classical", classical_path)):
            existing = sys.modules.get(name)
            if existing is not None and Path(getattr(existing, "__file__", "")).resolve() == path:
                continue
            if existing is not None:
                del sys.modules[name]
            spec = importlib.util.spec_from_file_location(name, path)
            if spec is None or spec.loader is None:
                raise RuntimeError(f"Cannot import the supplied phishing module: {path.name}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        parser_spec = importlib.util.spec_from_file_location("phishing_supplied_dataset_extract", bundle / "dataset_extract.py")
        if parser_spec is None or parser_spec.loader is None:
            raise RuntimeError("Cannot import the supplied phishing HTML parser.")
        parser = importlib.util.module_from_spec(parser_spec)
        parser_spec.loader.exec_module(parser)
        self._parser = parser

    def _load_verified_joblib(self, manifest: dict, spec: dict, label: str):
        """Verify bundle path containment and SHA-256 before deserializing joblib."""
        if spec.get("kind") != "classical":
            raise RuntimeError(f"Unexpected {label} model kind: {spec.get('kind')!r}")
        relative = Path(spec["path"])
        path = (self.bundle_dir / relative).resolve()
        if not path.is_relative_to(self.bundle_dir.resolve()):
            raise RuntimeError("Invalid model path in the phishing runtime metadata.")
        expected = manifest["files"].get(relative.as_posix())
        if not expected or self._sha256(path) != expected:
            raise RuntimeError(f"Phishing model checksum mismatch: {relative.as_posix()}")
        import joblib
        return joblib.load(path)

    def load_model(self) -> ModelInfo:
        if self.settings.mock_adapters:
            return ModelInfo(configured=True, loaded=True, version="phishing-mock-v1 [MOCK]")
        try:
            manifest = json.loads((self.bundle_dir / "manifest.json").read_text(encoding="utf-8"))
            self._runtime = json.loads((self.bundle_dir / "runtime.json").read_text(encoding="utf-8"))
            primary_spec = self._runtime["winner"]
            fallback_spec = self._runtime["fallback"]
            if (
                self._runtime.get("winner_name") != PRIMARY_MODEL
                or Path(primary_spec["path"]).stem != PRIMARY_MODEL
                or Path(fallback_spec["path"]).stem != FALLBACK_MODEL
            ):
                raise RuntimeError(f"Expected {PRIMARY_MODEL} and {FALLBACK_MODEL} in the phishing bundle.")
            self._load_classical_class()
            self._models = {
                "winner": self._load_verified_joblib(manifest, primary_spec, PRIMARY_MODEL),
                "fallback": self._load_verified_joblib(manifest, fallback_spec, FALLBACK_MODEL),
            }
            self._error = None
        except Exception as error:
            self._models.clear()
            self._error = f"Phishing model load failed: {str(error)[:220]}"
        if not self._models:
            return ModelInfo(configured=(self.bundle_dir / "runtime.json").is_file(),
                             error=self._error, version=self._version())
        return ModelInfo(configured=True, loaded=True, version=self._version())

    def _version(self) -> str:
        if self.settings.phishing_model_version != "phishing-unconfigured":
            return self.settings.phishing_model_version
        return f"{PRIMARY_MODEL}-source-calibrated"

    def validate_model(self) -> ModelInfo:
        return self.get_model_info()

    def get_model_info(self) -> ModelInfo:
        if self.settings.mock_adapters:
            return ModelInfo(configured=True, loaded=True, version="phishing-mock-v1 [MOCK]")
        if "winner" in self._models and "fallback" in self._models:
            return ModelInfo(configured=True, loaded=True, version=self._version())
        return self.load_model()

    def _record(self, url: str, html: str | None) -> tuple[dict, str, dict]:
        self._parser.parse_url(url)
        if not html or not html.strip():
            record = {
                "url": url, "text": "", "priority_text": "", "numeric": {},
                "url_numeric": self._parser.url_features(url), "dom_available": False,
            }
            return record, "fallback", self._runtime["fallback_calibration"]
        try:
            record = self._parser.extract_expanded(url, html, self._runtime["data_config"])
        except ValueError as error:
            if "HTML" not in str(error):
                raise
            record = {
                "url": url, "text": "", "priority_text": "", "numeric": {},
                "url_numeric": self._parser.url_features(url), "dom_available": False,
            }
            return record, "fallback", self._runtime["fallback_calibration"]
        return record, "winner", self._runtime["winner_calibration"]

    @staticmethod
    def _feature_name(feature: str) -> str:
        kind, _, value = feature.partition(":")
        labels = {"url": "URL", "word": "Văn bản trang", "char": "Mẫu ký tự", "dom": "Cấu trúc DOM"}
        value = " ".join(value.split())[:80]
        return f"{labels.get(kind, 'Đặc trưng')} · {value or feature[:80]}"

    def _predict_single(self, model: object, calibration: dict, model_name: str, record: dict) -> tuple[float, float, str, list[dict], str]:
        """Run one classical TF-IDF model, Platt calibration, and raw-logit contributions."""
        logit = float(np.asarray(model.logits([record]), dtype=np.float64).reshape(-1)[0])
        calibrator = calibration["calibrator"]
        z = float(calibrator["a"]) * logit + float(calibrator["b"])
        probability = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, z))))
        threshold = float(calibration["threshold"])
        classification = "PHISHING" if probability >= threshold else "LEGITIMATE"
        contributions = model.contributions([record], top=8)
        method = contributions.get("method", "exact linear raw-logit contributions")
        explanations = []
        for index, item in enumerate(contributions.get("features", [])):
            value = float(item.get("contribution", 0.0))
            feature_name = self._feature_name(str(item.get("feature", "")))
            explanations.append({
                "id": f"phishing_linear_{model_name}_{index}",
                "name": feature_name,
                "model_name": model_name,
                "evidence": [f"Đặc trưng này đóng góp {value:+.3f} vào logit thô của mô hình {model_name}."],
                "contribution": value,
                "contribution_scale": "raw_logit",
                "method": method,
            })
        return probability, threshold, classification, explanations, method

    def predict(self, features: dict) -> NormalizedPrediction:
        started = time.perf_counter()
        info = self.get_model_info()
        if not info.loaded:
            return NormalizedPrediction(status=PipelineStatus.MODEL_NOT_CONFIGURED,
                                        metadata={"model": info.model_dump(), "model_version": info.version})
        if self.settings.mock_adapters:
            return NormalizedPrediction(status=PipelineStatus.MOCK, classification="MOCK", score=50.0,
                                        score_type=ScoreType.MOCK,
                                        metadata={"model_version": info.version, "mock": True})
        try:
            context = features.get("_runtime_context", {})
            url, html = str(context.get("url") or features.get("safe_url") or ""), context.get("html")
            record, route, calibration = self._record(url, html)
            record["y"] = 0

            is_fallback = route == "fallback"
            model_name = FALLBACK_MODEL if is_fallback else PRIMARY_MODEL
            probability, threshold, classification, explanations, method = self._predict_single(
                self._models[route], calibration, model_name, record
            )
            return NormalizedPrediction(
                status=PipelineStatus.COMPLETED,
                classification=classification,
                score=round(probability * 100.0, 2),
                score_type=ScoreType.CALIBRATED_PROBABILITY,
                processing_time_ms=round((time.perf_counter() - started) * 1000, 1),
                explanation=explanations,
                explanation_method=method,
                metadata={
                    "model_version": info.version,
                    "model_kind": model_name,
                    "threshold": threshold,
                    "route": "url_fallback" if is_fallback else model_name,
                    "html_status": "missing_or_unusable_html" if is_fallback else "html_available",
                    "probability_scope": "calibrated_to_source_cohort_not_real_traffic_prevalence",
                    "dataset_id": self._runtime.get("dataset_id"),
                },
            )
        except Exception as error:
            return NormalizedPrediction(status=PipelineStatus.MODEL_ERROR,
                                        processing_time_ms=round((time.perf_counter() - started) * 1000, 1),
                                        metadata={"model_version": info.version},
                                        explanation=[{"code": "INFERENCE_ERROR", "message": str(error)[:240]}])
