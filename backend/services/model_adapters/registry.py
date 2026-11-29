"""Lazy adapter registry. API and pipelines resolve adapters without knowing model names."""
from functools import lru_cache
from importlib import import_module
import sys
from pathlib import Path


def _load(path: str):
    from config import get_settings
    settings = get_settings()
    for model_dir in (settings.deepfake_model_dir, settings.phishing_model_dir):
        parent = str(Path(model_dir).resolve().parent)
        if parent not in sys.path:
            sys.path.append(parent)
    module_name, class_name = path.rsplit(":", 1)
    return getattr(import_module(module_name), class_name)


@lru_cache(maxsize=1)
def get_deepfake_adapter():
    from config import get_settings
    settings = get_settings()
    return _load(settings.deepfake_adapter)()


@lru_cache(maxsize=1)
def get_phishing_adapter():
    from config import get_settings
    settings = get_settings()
    return _load(settings.phishing_adapter)()


def reset_adapters() -> None:
    get_deepfake_adapter.cache_clear()
    get_phishing_adapter.cache_clear()
