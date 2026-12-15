from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image

from ...submission import AnomalyLabel, Modality
from ...run_state import file_digest
from .embedder import ImageEmbedder
from .models import KnowledgeCase, RetrievedCase


INDEX_NAMES: dict[tuple[Modality, AnomalyLabel], str] = {
    ("EO", "crack"): "eo_crack",
    ("IR", "hotspot"): "ir_hotspot",
}


class KnowledgeBase:
    def __init__(
        self,
        directory: Path,
        source_root: Path,
        modality: Modality,
        label: AnomalyLabel,
        embedder: ImageEmbedder,
    ) -> None:
        manifest_path = directory / "manifest.json"
        embeddings_path = directory / "embeddings.pt"
        if not manifest_path.is_file() or not embeddings_path.is_file():
            raise FileNotFoundError(
                f"RAG 知識庫不完整：{directory}。"
                "請先執行 python -m inference.vlm.rag.build。"
            )

        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if payload.get("version") != 2:
            raise ValueError(f"RAG 索引需重建為 DINOv2 版本：{manifest_path}")
        if payload.get("modality") != modality or payload.get("label") != label:
            raise ValueError(f"RAG manifest 類型不符：{manifest_path}")
        if payload.get("embedding_model") != embedder.model_id:
            raise ValueError(
                f"RAG embedding 模型不符：{payload.get('embedding_model')!r}，"
                f"目前為 {embedder.model_id!r}。"
            )
        if payload.get("preprocessing") != embedder.preprocessing(modality):
            raise ValueError(f"RAG 前處理不符，請重建索引：{manifest_path}")
        if payload.get("embeddings_sha256") != file_digest(embeddings_path):
            raise ValueError(f"RAG 向量與 manifest 不匹配：{embeddings_path}")

        cases: list[KnowledgeCase] = []
        for raw in payload.get("cases", []):
            reason = str(raw.get("reason", "")).strip()
            points = tuple((float(x), float(y)) for x, y in raw.get("points", []))
            if not reason or len(points) < 3:
                raise ValueError(f"RAG 案例內容無效：{manifest_path}")
            cases.append(
                KnowledgeCase(
                    case_id=str(raw["case_id"]),
                    modality=modality,
                    label=label,
                    image_path=source_root / str(raw["image_path"]),
                    points=points,
                    reason=reason,
                )
            )

        embeddings = torch.load(embeddings_path, map_location="cpu", weights_only=True)
        if not isinstance(embeddings, torch.Tensor) or embeddings.ndim != 2:
            raise ValueError(f"RAG embeddings 格式無效：{embeddings_path}")
        if len(cases) != embeddings.shape[0] or not cases or not torch.isfinite(embeddings).all():
            raise ValueError(f"RAG 案例數與向量數不一致：{directory}")
        self.cases = tuple(cases)
        self.embeddings = embeddings.float()
        self.embedder = embedder
        self.modality = modality

    def retrieve(self, image: Image.Image, top_k: int,
                 exclude_source_ids: set[str] | None = None) -> list[RetrievedCase]:
        if top_k < 1:
            raise ValueError("top_k 必須是正整數。")
        eligible = [i for i, case in enumerate(self.cases)
                    if case.image_path.stem not in (exclude_source_ids or set())]
        if not eligible:
            return []
        query = self.embedder.embed([image], modality=self.modality)[0]
        scores = self.embeddings @ query
        count = min(top_k, len(eligible))
        values, indexes = torch.topk(scores[eligible], k=count)
        return [
            RetrievedCase(case=self.cases[eligible[int(index)]], similarity=float(value))
            for value, index in zip(values.tolist(), indexes.tolist())
        ]


class RagRepository:
    """Routes EO/crack and IR/hotspot to separate knowledge bases."""

    def __init__(
        self,
        root: Path,
        source_root: Path,
        embedder: ImageEmbedder,
    ) -> None:
        self._bases = {
            key: KnowledgeBase(root / name, source_root, *key, embedder)
            for key, name in INDEX_NAMES.items()
        }

    def retrieve(
        self,
        modality: Modality,
        label: AnomalyLabel,
        image: Image.Image,
        top_k: int,
        exclude_source_ids: set[str] | None = None,
    ) -> list[RetrievedCase]:
        key = (modality, label)
        knowledge_base = self._bases.get(key)
        if knowledge_base is None:
            raise ValueError(f"不支援的 RAG 路由：{modality}/{label}")
        return knowledge_base.retrieve(image, top_k, exclude_source_ids)

