from __future__ import annotations

from ..config import Settings
from .base import VisionLanguageModel


def create_vlm(settings: Settings) -> VisionLanguageModel:
    from .openrouter import OpenRouterVLM

    return OpenRouterVLM(settings)


__all__ = ["VisionLanguageModel", "create_vlm"]
