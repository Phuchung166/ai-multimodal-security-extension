"""Opt-in plugin contract for a validated multimodal fusion strategy.

Configure ``FUSION_STRATEGY=package.module:StrategyClass``. The strategy must
implement ``combine(deepfake: BranchScore, phishing: BranchScore)`` and return
``FusionStrategyResult`` with explicit validation and calibration metadata.
"""
from __future__ import annotations

from importlib import import_module
from typing import Protocol

from schemas.explanations import BranchScore, FusionStrategyResult


class FusionStrategy(Protocol):
    name: str

    def combine(self, deepfake: BranchScore, phishing: BranchScore) -> FusionStrategyResult:
        """Return a calibrated risk output validated on held-out data."""


def load_fusion_strategy(specification: str) -> tuple[str, FusionStrategy | None, str | None]:
    configured = (specification or "disabled").strip()
    if not configured or configured.casefold() == "disabled":
        return "disabled", None, None
    module_name, separator, class_name = configured.partition(":")
    if not separator or not module_name or not class_name:
        return configured, None, "FUSION_STRATEGY must be disabled or use module.path:StrategyClass."
    try:
        strategy_class = getattr(import_module(module_name), class_name)
        strategy = strategy_class()
        if not callable(getattr(strategy, "combine", None)):
            raise TypeError("Configured fusion strategy has no combine method.")
        return str(getattr(strategy, "name", class_name)), strategy, None
    except Exception as error:
        return configured, None, f"Could not load the configured fusion strategy: {str(error)[:200]}"
