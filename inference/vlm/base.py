from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from PIL import Image

from .rag.models import RetrievedCase
from ..submission import AnomalyLabel


class VisionLanguageModel(Protocol):
    def analyze(
        self,
        image: Image.Image,
        label: AnomalyLabel,
        references: Sequence[RetrievedCase],
    ) -> str:
        """Analyze one cropped anomaly using retrieved official references."""
