"""
DeepGuard AI — Backend Configuration
Đọc từ file .env hoặc biến môi trường
"""
from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path
from functools import lru_cache


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        protected_namespaces=(),
    )

    # ── Chế độ ──────────────────────────────────────────────
    demo_mode: bool = False

    # ── Model ───────────────────────────────────────────────
    model_weights_dir: Path = Path("./models/weights")
    active_model: str = "xception"          # Used only by the existing legacy Deepfake adapter
    deepfake_threshold: float = 0.5
    deepfake_model_dir: Path = Path(__file__).resolve().parent.parent / "moduleDeepfake"
    phishing_model_dir: Path = Path(__file__).resolve().parent.parent / "modulePhishing"
    deepfake_model_version: str = "deepfake-unconfigured"
    phishing_model_version: str = "phishing-unconfigured"
    deepfake_adapter: str = "services.model_adapters.deepfake:DeepfakeAdapter"
    phishing_adapter: str = "services.model_adapters.phishing:PhishingAdapter"
    mock_adapters: bool = False
    # A fusion strategy is opt-in and must return validation/calibration metadata.
    # Leave disabled until a strategy has been validated against held-out data.
    fusion_strategy: str = "disabled"

    # Provisional, transparent Phishing heuristics. These are independent from
    # model scores and must be calibrated against a validation dataset later.
    phishing_risk_medium: int = 20
    phishing_risk_high: int = 40
    phishing_risk_critical: int = 70
    phishing_rule_points: dict[str, int] = {
        "url_long": 7, "url_very_long": 12, "long_domain": 8, "high_digit_ratio": 8,
        "many_hyphens": 5, "special_characters": 8, "many_query_parameters": 5,
        "ip_address": 15, "at_symbol": 18,
        "many_subdomains": 10, "shortener": 7, "http_only": 3, "unicode_domain": 5,
        "typosquatting": 22, "homograph": 28, "brand_in_subdomain": 18, "brand_in_domain_label": 15,
        "keyword_login": 5, "keyword_verification": 7, "keyword_otp": 12,
        "keyword_banking_payment": 6, "keyword_urgency": 7, "keyword_prize": 8,
        "password_form": 6, "external_form": 10, "external_sensitive_form": 18,
        "external_password_form": 25,
        "cross_domain_refresh": 10, "brand_form_mismatch": 8,
    }

    # ── Server ──────────────────────────────────────────────
    host: str = "0.0.0.0"
    port: int = 8000
    allowed_origins: str = "*"

    # ── Giới hạn ────────────────────────────────────────────
    max_media_per_request: int = 10
    max_image_size_mb: int = 10
    request_timeout_seconds: int = 30

    # ── Backbone sizes (phải khớp với notebook) ─────────────
    backbone_sizes: dict = {
        "xception": 299,
        "resnet50": 224,
        "efficientnet_b4": 380,
        "mobilenetv3_large": 224,
    }

    # ── Crop size gốc của face crops trong notebook ──────────
    crop_size: int = 380

    @model_validator(mode="after")
    def resolve_module_directories(self):
        for name in ("deepfake_model_dir", "phishing_model_dir"):
            value = getattr(self, name)
            if value.is_absolute():
                continue
            candidates = (Path.cwd() / value, Path(__file__).resolve().parent / value,
                          Path(__file__).resolve().parent.parent / value)
            resolved = next((candidate.resolve() for candidate in candidates if candidate.is_dir()), candidates[1].resolve())
            setattr(self, name, resolved)
        return self

    @model_validator(mode="after")
    def validate_phishing_heuristic_config(self):
        thresholds = (self.phishing_risk_medium, self.phishing_risk_high, self.phishing_risk_critical)
        if any(value < 1 or value > 100 for value in thresholds) or tuple(sorted(thresholds)) != thresholds:
            raise ValueError("Phishing risk thresholds must be ordered and within 1..100.")
        if any(not isinstance(value, int) or value < 0 or value > 100 for value in self.phishing_rule_points.values()):
            raise ValueError("Phishing rule points must be integers within 0..100.")
        return self

    @property
    def weights_path(self) -> Path | None:
        """Tìm file weights của active model."""
        candidates = [
            self.deepfake_model_dir / "weights" / f"{self.active_model}_selected.weights.h5",
            self.deepfake_model_dir / "weights" / f"{self.active_model}.weights.h5",
            self.model_weights_dir / f"{self.active_model}_selected.weights.h5",
            self.model_weights_dir / f"{self.active_model}.weights.h5",
        ]
        for path in candidates:
            if path.is_file():
                return path
        return None

    @property
    def deepfake_weights_path(self) -> Path | None:
        return self.weights_path

    @property
    def model_input_size(self) -> int:
        return self.backbone_sizes.get(self.active_model, 299)

    @property
    def cors_origins(self) -> list[str]:
        if self.allowed_origins == "*":
            return ["*"]
        return [o.strip() for o in self.allowed_origins.split(",")]


@lru_cache
def get_settings() -> Settings:
    return Settings()
