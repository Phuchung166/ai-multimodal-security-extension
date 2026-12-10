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
from schemas.model import ModelInfo, ModelPrediction, NormalizedPrediction, PipelineStatus, ScoreType

DEFAULT_DUAL_TFIDF_CANDIDATES = ("tfidf_full", "tfidf_full_vn_6x")


class PhishingAdapter:
    def __init__(self, classifier: str | None = None, dual_tfidf: bool | None = None) -> None:
        self.settings = get_settings()
        self.bundle_dir = Path(self.settings.phishing_model_dir) / "bundle"
        self.classifier = classifier if classifier is not None else self.settings.phishing_classifier
        self.dual_tfidf = self.settings.phishing_dual_tfidf if dual_tfidf is None else bool(dual_tfidf)
        self._models: dict[str, object] = {}
        self._companion_models: dict[str, tuple[object, dict]] = {}
        self._missing_companions: list[str] = []
        self._primary_name: str = self.classifier or "tfidf_full"
        self._primary_spec: dict = {}
        self._primary_calibration: dict = {}
        self._runtime: dict = {}
        self._preprocess: dict = {}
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

    def _resolve_model_entry(self, name: str) -> tuple[dict, dict]:
        """Resolve a classical classifier's runtime spec and calibration metadata."""
        winner_name = self._runtime.get("winner_name", "tfidf_full")
        fallback_name = "tfidf_url"
        models_meta = self._runtime.get("models") or {}
        options = self._runtime.get("classifier_options") or {}
        if name == winner_name and self.classifier is None:
            spec = dict(self._runtime["winner"])
            calibration = dict(self._runtime["winner_calibration"])
            return spec, calibration
        if name == fallback_name:
            spec = dict(self._runtime["fallback"])
            calibration = dict(self._runtime["fallback_calibration"])
            return spec, calibration

        spec = dict(options.get(name) or {})
        if not spec and name == winner_name:
            spec = dict(self._runtime["winner"])
        elif not spec and name in models_meta:
            spec = {"kind": "classical", "path": f"models/{name}.joblib"}
        if not spec:
            raise RuntimeError(f"Unknown phishing classifier {name!r} in runtime.json.")

        calibration = dict(
            models_meta.get(name)
            or (self._runtime["winner_calibration"] if name == winner_name else {})
        )
        if "calibrator" not in calibration or "threshold" not in calibration:
            raise RuntimeError(f"Missing calibration metadata for phishing classifier {name!r}.")
        return spec, calibration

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

    def _load_companions(self, manifest: dict) -> None:
        """Load optional paired classical TF-IDF classifiers (e.g. standard + vn_6x)."""
        self._companion_models.clear()
        self._missing_companions.clear()
        if not self.dual_tfidf or self.classifier is not None:
            return
        candidates: list[str] = list(DEFAULT_DUAL_TFIDF_CANDIDATES)
        for option_name, spec in (self._runtime.get("classifier_options") or {}).items():
            if (
                isinstance(spec, dict)
                and spec.get("kind") == "classical"
                and option_name not in candidates
            ):
                candidates.append(option_name)

        models_meta = self._runtime.get("models") or {}
        options = self._runtime.get("classifier_options") or {}
        for name in candidates:
            if name == self._primary_name:
                continue
            declared = name in options or name in models_meta
            spec = dict(options.get(name) or {"kind": "classical", "path": f"models/{name}.joblib"})
            if spec.get("kind") != "classical":
                continue
            relative = Path(spec["path"])
            candidate_path = (self.bundle_dir / relative).resolve()
            if not declared or not candidate_path.is_file():
                self._missing_companions.append(name)
                continue
            try:
                _, calibration = self._resolve_model_entry(name)
            except RuntimeError:
                self._missing_companions.append(name)
                continue
            model = self._load_verified_joblib(manifest, spec, f"companion:{name}")
            self._companion_models[name] = (model, calibration)

    def load_model(self) -> ModelInfo:
        if self.settings.mock_adapters:
            return ModelInfo(configured=True, loaded=True, version="phishing-mock-v1 [MOCK]")
        try:
            manifest = json.loads((self.bundle_dir / "manifest.json").read_text(encoding="utf-8"))
            self._runtime = json.loads((self.bundle_dir / "runtime.json").read_text(encoding="utf-8"))
            self._preprocess = json.loads((self.bundle_dir / "preprocess.json").read_text(encoding="utf-8"))
            self._load_classical_class()
            primary_name = self.classifier or self._runtime.get("winner_name", "tfidf_full")
            primary_spec, primary_calibration = self._resolve_model_entry(primary_name)
            fallback_spec, fallback_calibration = self._resolve_model_entry("tfidf_url")
            self._models["winner"] = self._load_verified_joblib(manifest, primary_spec, primary_name)
            self._models["fallback"] = self._load_verified_joblib(manifest, fallback_spec, "fallback")
            self._primary_name = primary_name
            self._primary_spec = primary_spec
            self._primary_calibration = primary_calibration
            self._load_companions(manifest)
            self._error = None
        except Exception as error:
            self._models.clear()
            self._companion_models.clear()
            self._missing_companions.clear()
            self._error = f"Phishing model load failed: {str(error)[:220]}"
        if not self._models:
            return ModelInfo(configured=(self.bundle_dir / "runtime.json").is_file(),
                             error=self._error, version=self._version())
        return ModelInfo(configured=True, loaded=True, version=self._version())

    def _version(self) -> str:
        if self.settings.phishing_model_version != "phishing-unconfigured":
            return self.settings.phishing_model_version
        active = [self._primary_name, *self._companion_models.keys()] if self._models else [self._primary_name]
        if len(active) > 1:
            return f"dual_tfidf[{'+'.join(active)}]-source-calibrated"
        name = active[0] if active else (self._runtime.get("winner_name", "tfidf_full") if self._runtime else "tfidf_full")
        return f"{name}-source-calibrated"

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
        return record, "winner", self._primary_calibration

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

            if route == "fallback":
                probability, threshold, classification, explanations, method = self._predict_single(
                    self._models["fallback"], calibration, "tfidf_url", record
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
                        "model_kind": self._runtime["fallback"].get("path", "").rsplit("/", 1)[-1].removesuffix(".joblib"),
                        "threshold": threshold,
                        "route": "url_fallback",
                        "html_status": "missing_or_unusable_html",
                        "probability_scope": "calibrated_to_source_cohort_not_real_traffic_prevalence",
                        "dataset_id": self._runtime.get("dataset_id"),
                    },
                )

            models_to_run: list[tuple[str, object, dict]] = [
                (self._primary_name, self._models["winner"], calibration),
                *[(name, pair[0], pair[1]) for name, pair in self._companion_models.items()],
            ]
            per_model_outputs: list[dict] = []
            best_probability = -1.0
            best_explanations: list[dict] = []
            best_method = "exact linear raw-logit contributions"

            for model_name, model_obj, model_calibration in models_to_run:
                t_model = time.perf_counter()
                prob, threshold, classification, explanations, method = self._predict_single(
                    model_obj, model_calibration, model_name, record
                )
                elapsed_ms = round((time.perf_counter() - t_model) * 1000, 1)
                per_model_outputs.append({
                    "name": model_name,
                    "probability": prob,
                    "score": round(prob * 100.0, 2),
                    "threshold": threshold,
                    "classification": classification,
                    "explanations": explanations,
                    "method": method,
                    "processing_time_ms": elapsed_ms,
                })
                if prob > best_probability:
                    best_probability = prob
                    best_explanations = explanations
                    best_method = method

            if len(per_model_outputs) == 1:
                only = per_model_outputs[0]
                return NormalizedPrediction(
                    status=PipelineStatus.COMPLETED,
                    classification=only["classification"],
                    score=only["score"],
                    score_type=ScoreType.CALIBRATED_PROBABILITY,
                    processing_time_ms=round((time.perf_counter() - started) * 1000, 1),
                    explanation=only["explanations"],
                    explanation_method=only["method"],
                    metadata={
                        "model_version": info.version,
                        "model_kind": self._primary_spec.get("path", "").rsplit("/", 1)[-1].removesuffix(".joblib"),
                        "threshold": only["threshold"],
                        "route": only["name"],
                        "html_status": "html_available",
                        "dual_tfidf": {
                            "enabled": self.dual_tfidf,
                            "active_models": [only["name"]],
                            "missing_optional_models": self._missing_companions,
                        },
                        "probability_scope": "calibrated_to_source_cohort_not_real_traffic_prevalence",
                        "dataset_id": self._runtime.get("dataset_id"),
                    },
                )

            model_predictions = [
                ModelPrediction(
                    model_name=item["name"],
                    status=PipelineStatus.COMPLETED,
                    classification=item["classification"],
                    score=item["score"],
                    score_type=ScoreType.CALIBRATED_PROBABILITY,
                    model_version=f"{item['name']}-source-calibrated",
                    processing_time_ms=item["processing_time_ms"],
                ).model_dump(mode="json")
                for item in per_model_outputs
            ]
            flagged_models = [item["name"] for item in per_model_outputs if item["classification"] == "PHISHING"]
            final_class = "PHISHING" if flagged_models else "LEGITIMATE"
            active_names = [item["name"] for item in per_model_outputs]
            return NormalizedPrediction(
                status=PipelineStatus.COMPLETED,
                classification=final_class,
                score=round(max(item["score"] for item in per_model_outputs), 2),
                score_type=ScoreType.MODEL_SCORE_UNCALIBRATED,
                processing_time_ms=round((time.perf_counter() - started) * 1000, 1),
                explanation=best_explanations,
                explanation_method=best_method,
                metadata={
                    "model_version": info.version,
                    "model_kind": "dual_tfidf",
                    "route": f"dual_tfidf[{', '.join(active_names)}]",
                    "html_status": "html_available",
                    "model_predictions": model_predictions,
                    "dual_tfidf": {
                        "enabled": True,
                        "active_models": active_names,
                        "flagged_models": flagged_models,
                        "aggregation": "calibrated_threshold_or_max_score",
                        "thresholds": {item["name"]: item["threshold"] for item in per_model_outputs},
                        "missing_optional_models": self._missing_companions,
                    },
                    "probability_scope": "individual_models_calibrated_to_source_cohort_aggregate_uncalibrated",
                    "dataset_id": self._runtime.get("dataset_id"),
                },
            )
        except Exception as error:
            return NormalizedPrediction(status=PipelineStatus.MODEL_ERROR,
                                        processing_time_ms=round((time.perf_counter() - started) * 1000, 1),
                                        metadata={"model_version": info.version},
                                        explanation=[{"code": "INFERENCE_ERROR", "message": str(error)[:240]}])
