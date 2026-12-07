"""Lazy adapter registry. API and pipelines resolve adapters without knowing model names."""
from functools import lru_cache
from importlib import import_module
import sys
from pathlib import Path


def _load(path: str, options: dict | None = None):
    from config import get_settings
    settings = get_settings()
    for model_dir in (settings.deepfake_model_dir, settings.phishing_model_dir):
        parent = str(Path(model_dir).resolve().parent)
        if parent not in sys.path:
            sys.path.append(parent)
    module_name, class_name = path.rsplit(":", 1)
    adapter_class = getattr(import_module(module_name), class_name)
    return adapter_class(**(options or {}))


def _branch_adapter(branch: str, specifications: list[dict], fallback: str):
    if not specifications:
        return _load(fallback)

    from services.model_adapters.ensemble import ModelEnsembleAdapter

    members = []
    for index, specification in enumerate(specifications, start=1):
        if not isinstance(specification, dict):
            raise ValueError(f"{branch.upper()}_MODELS entries must be JSON objects.")
        adapter_path = specification.get("adapter")
        if not isinstance(adapter_path, str) or ":" not in adapter_path:
            raise ValueError(f"{branch.upper()}_MODELS entry {index} needs an adapter='module:Class' value.")
        name = str(specification.get("name") or f"{branch}_model_{index}").strip()
        if not name:
            raise ValueError(f"{branch.upper()}_MODELS entry {index} has an empty name.")
        options = specification.get("options", {})
        if not isinstance(options, dict):
            raise ValueError(f"{branch.upper()}_MODELS entry {name!r} options must be a JSON object.")
        members.append((name, _load(adapter_path, options)))
    return ModelEnsembleAdapter(branch, members)


@lru_cache(maxsize=1)
def _get_deepfake_branch_adapter():
    from config import get_settings
    settings = get_settings()
    return _branch_adapter("deepfake", settings.deepfake_models, settings.deepfake_adapter)


@lru_cache(maxsize=16)
def get_deepfake_adapter(detector_name: str | None = None):
    """Resolve the configured Deepfake branch or one named detector."""
    from config import get_settings
    settings = get_settings()
    branch = _get_deepfake_branch_adapter()
    if detector_name is None:
        return branch

    if not settings.deepfake_models:
        if detector_name == settings.active_model:
            return branch
        raise ValueError(f"Unknown Deepfake detector: {detector_name}")

    for name, adapter in getattr(branch, "members", []):
        if name == detector_name:
            return adapter
    raise ValueError(f"Unknown Deepfake detector: {detector_name}")


def get_configured_deepfake_detector_names() -> list[str]:
    from config import get_settings
    settings = get_settings()
    if not settings.deepfake_models:
        return [settings.active_model]
    return [str(item.get("name") or f"deepfake_model_{index}").strip()
            for index, item in enumerate(settings.deepfake_models, start=1)
            if isinstance(item, dict)]


@lru_cache(maxsize=1)
def get_phishing_adapter():
    from config import get_settings
    settings = get_settings()
    return _branch_adapter("phishing", settings.phishing_models, settings.phishing_adapter)


def reset_adapters() -> None:
    get_deepfake_adapter.cache_clear()
    _get_deepfake_branch_adapter.cache_clear()
    get_phishing_adapter.cache_clear()
