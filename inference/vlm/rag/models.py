from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ...submission import AnomalyLabel, Modality, Point


@dataclass(frozen=True)
class KnowledgeCase:
    case_id: str
    modality: Modality
    label: AnomalyLabel
    image_path: Path
    points: tuple[Point, ...]
    reason: str


@dataclass(frozen=True)
class RetrievedCase:
    case: KnowledgeCase
    similarity: float

