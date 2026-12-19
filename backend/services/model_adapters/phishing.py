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

    _NUMERIC_FEATURE_LABELS = {
        "url_length": "Độ dài địa chỉ web",
        "host_length": "Độ dài tên miền",
        "path_length": "Độ dài đường dẫn trang",
        "query_length": "Độ dài tham số trên địa chỉ",
        "dots": "Số dấu chấm trong địa chỉ",
        "hyphens": "Số dấu gạch nối trong địa chỉ",
        "digit_ratio": "Tỷ lệ chữ số trong địa chỉ",
        "has_userinfo": "Ký tự @ trong địa chỉ web",
        "host_is_ip": "Dùng địa chỉ IP thay tên miền",
        "is_https": "Kết nối bảo mật HTTPS",
        "dom_nodes": "Số lượng phần tử bố cục trên trang",
        "forms": "Số lượng biểu mẫu nhập liệu",
        "inputs": "Số lượng ô nhập dữ liệu",
        "password_inputs": "Số lượng ô nhập mật khẩu",
        "iframes": "Số lượng khung nhúng (iframe)",
        "scripts": "Số lượng mã JavaScript",
        "links": "Số lượng liên kết trên trang",
        "external_link_ratio": "Tỷ lệ liên kết sang tên miền khác",
        "external_form_ratio": "Tỷ lệ biểu mẫu gửi ra tên miền khác",
        "text_length": "Độ dài nội dung văn bản",
        "has_text": "Nội dung văn bản hiển thị",
    }
    _LOG1P_COUNT_FEATURES = {"dom_nodes", "forms", "inputs", "password_inputs", "iframes", "scripts", "links", "text_length"}
    _RATIO_FEATURES = {"digit_ratio", "external_link_ratio", "external_form_ratio"}

    @classmethod
    def _feature_name(cls, feature: str) -> str:
        if feature in cls._NUMERIC_FEATURE_LABELS:
            return cls._NUMERIC_FEATURE_LABELS[feature]
        kind, _, value = feature.partition(":")
        labels = {"url": "Từ khóa trong địa chỉ web", "word": "Từ khóa trên trang", "char": "Mẫu ký tự trong địa chỉ"}
        value = " ".join(value.split())[:80]
        return f"{labels.get(kind, 'Đặc trưng')} · {value or feature[:80]}"

    @classmethod
    def _feature_value_and_evidence(cls, feature: str, record: dict) -> tuple[float | int | None, str]:
        numeric = {**(record.get("url_numeric") or {}), **(record.get("numeric") or {})}
        if feature in numeric:
            raw = float(numeric[feature])
            if feature in cls._LOG1P_COUNT_FEATURES:
                actual = max(0, int(round(math.expm1(raw))))
            elif feature in cls._RATIO_FEATURES:
                actual = max(0, min(100, int(round(raw * 100))))
            else:
                actual = int(round(raw))
            descriptions = {
                "scripts": f"Trang có {actual} mã JavaScript. Các đoạn mã này điều khiển tương tác và hành vi xử lý trên trang.",
                "external_link_ratio": f"{actual}% liên kết trên trang dẫn sang tên miền khác. Các liên kết này có thể đưa người dùng đến những website khác.",
                "links": f"Trang có {actual} liên kết. Số lượng liên kết phản ánh cấu trúc điều hướng của website.",
                "dom_nodes": f"Trang có khoảng {actual} phần tử bố cục. Mức độ chi tiết của giao diện giúp phân biệt trang dựng sơ sài hay hoàn chỉnh.",
                "forms": f"Trang có {actual} biểu mẫu nhập liệu. Biểu mẫu thường được dùng để đăng nhập hoặc thu thập thông tin.",
                "inputs": f"Trang có {actual} ô nhập dữ liệu để người dùng điền thông tin.",
                "password_inputs": f"Trang có {actual} ô nhập mật khẩu. Bạn nên kiểm tra kỹ tên miền trước khi nhập mật khẩu.",
                "iframes": f"Trang có {actual} khung nhúng (iframe). Khung nhúng có thể tải nội dung từ một website khác vào trang hiện tại.",
                "external_form_ratio": f"{actual}% biểu mẫu gửi dữ liệu sang tên miền khác. Thông tin bạn nhập có thể được chuyển tới máy chủ bên ngoài.",
                "text_length": f"Trang hiển thị khoảng {actual} ký tự văn bản. Trang có quá ít nội dung chữ thường thiếu thông tin xác thực.",
                "has_text": "Trang có nội dung văn bản hiển thị rõ ràng." if actual else "Trang hầu như không có nội dung văn bản hiển thị.",
                "url_length": f"Địa chỉ web dài {actual} ký tự. Đường dẫn quá dài đôi khi được dùng để che giấu tên miền chính.",
                "host_length": f"Tên miền dài {actual} ký tự. Tên miền dài bất thường có thể chứa thêm từ ngữ gây nhầm lẫn.",
                "path_length": f"Phần đường dẫn sau tên miền dài {actual} ký tự.",
                "query_length": f"Phần tham số trên địa chỉ dài {actual} ký tự.",
                "dots": f"Địa chỉ web chứa {actual} dấu chấm. Nhiều dấu chấm thường xuất hiện khi chèn nhiều tên miền phụ.",
                "hyphens": f"Địa chỉ web chứa {actual} dấu gạch nối (-). Kẻ xấu hay dùng dấu gạch nối để ghép tên thương hiệu.",
                "digit_ratio": f"Chữ số chiếm {actual}% độ dài địa chỉ web. Nhiều chữ số ngẫu nhiên thường gặp ở các đường dẫn tạo tự động.",
                "has_userinfo": "Địa chỉ web có chứa ký tự @ dễ gây nhầm lẫn về tên miền đích." if actual else "Địa chỉ web không chứa ký tự @ bất thường.",
                "host_is_ip": "Trang web dùng trực tiếp địa chỉ IP thay vì tên miền thông thường." if actual else "Trang web sử dụng tên miền thông thường thay vì địa chỉ IP.",
                "is_https": "Trang sử dụng kết nối mã hóa HTTPS." if actual else "Trang sử dụng kết nối HTTP chưa được mã hóa.",
            }
            return actual, descriptions.get(feature, f"Giá trị quan sát được: {actual}.")

        kind, _, value = feature.partition(":")
        token = " ".join(value.split())[:80]
        if kind == "url":
            return None, f"Địa chỉ web chứa cụm “{token}”. Thành phần đường dẫn này là tín hiệu mô hình dùng để đánh giá độ tin cậy."
        if kind == "word":
            return None, f"Trang web có xuất hiện từ/cụm “{token}”. Ngôn từ hiển thị phản ánh mục đích của trang."
        if kind == "char":
            return None, f"Địa chỉ web chứa chuỗi ký tự “{token}” mà mô hình học được khi phân biệt trang thật và trang giả mạo."
        return None, "Đặc trưng cấu trúc được mô hình ghi nhận trong quá trình phân tích trang."

    def _predict_single(self, model: object, calibration: dict, model_name: str, record: dict) -> tuple[float, float, str, list[dict], str]:
        """Run one classical TF-IDF model, Platt calibration, and raw-logit contributions."""
        logit = float(np.asarray(model.logits([record]), dtype=np.float64).reshape(-1)[0])
        calibrator = calibration["calibrator"]
        z = float(calibrator["a"]) * logit + float(calibrator["b"])
        probability = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, z))))
        threshold = float(calibration["threshold"])
        classification = "PHISHING" if probability >= threshold else "LEGITIMATE"
        contributions = model.contributions([record], top=20)
        method = contributions.get("method", "exact linear raw-logit contributions")
        raw_features = list(contributions.get("features", []))

        def _token_of(feat_str: str) -> tuple[str, str]:
            kind, _, val = feat_str.partition(":")
            return kind, " ".join(val.split())[:80]

        selected_features: list[dict] = []
        seen_names: set[str] = set()
        seen_tokens: list[tuple[str, str]] = []
        for item in raw_features:
            raw_feature = str(item.get("feature", ""))
            feature_name = self._feature_name(raw_feature)
            if feature_name in seen_names:
                continue
            kind, tok = _token_of(raw_feature)
            if kind in {"url", "char"} and tok:
                clean_tok = tok.strip("./")
                # Bỏ các mảnh ký tự cắt vụn vô nghĩa (vd: om/, vn/, tp)
                if len(clean_tok) < 3 or (tok.endswith("/") and not tok.startswith(".") and len(clean_tok) < 4):
                    continue
                is_sub = any(
                    k == kind and (tok in prev_tok or prev_tok in tok)
                    for k, prev_tok in seen_tokens
                )
                if is_sub:
                    continue
                seen_tokens.append((kind, tok))
            seen_names.add(feature_name)
            selected_features.append(item)
            if len(selected_features) >= 8:
                break

        explanations = []
        for index, item in enumerate(selected_features):
            value = float(item.get("contribution", 0.0))
            raw_feature = str(item.get("feature", ""))
            feature_name = self._feature_name(raw_feature)
            feature_value, evidence_text = self._feature_value_and_evidence(raw_feature, record)
            explanations.append({
                "id": f"phishing_linear_{model_name}_{index}",
                "name": feature_name,
                "model_name": model_name,
                "feature_value": feature_value,
                "evidence": [evidence_text],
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
