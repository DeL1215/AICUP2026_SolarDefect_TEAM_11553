from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from inference.vlm.rag.repository import KnowledgeBase, RagRepository
from inference.run_state import file_digest


class FakeEmbedder:
    model_id = "fake/test"

    @staticmethod
    def preprocessing(modality):
        return {"modality": modality, "size": 224}

    def embed(self, images: list[Image.Image], batch_size=32, *, modality="EO") -> torch.Tensor:
        del images
        return torch.tensor([[1.0, 0.0]])


def write_index(
    root: Path,
    name: str,
    modality: str,
    label: str,
) -> None:
    directory = root / name
    directory.mkdir(parents=True)
    manifest = {
        "version": 2,
        "modality": modality,
        "label": label,
        "embedding_model": FakeEmbedder.model_id,
        "preprocessing": FakeEmbedder.preprocessing(modality),
        "cases": [
            {
                "case_id": f"{name}_first",
                "image_path": "first.jpg",
                "points": [[0, 0], [10, 0], [10, 10]],
                "reason": "第一個原因",
            },
            {
                "case_id": f"{name}_second",
                "image_path": "second.jpg",
                "points": [[0, 0], [10, 0], [10, 10]],
                "reason": "第二個原因",
            },
        ],
    }
    torch.save(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), directory / "embeddings.pt")
    manifest["embeddings_sha256"] = file_digest(directory / "embeddings.pt")
    (directory / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False),
        encoding="utf-8",
    )


def test_knowledge_base_returns_ranked_cases(tmp_path: Path) -> None:
    write_index(tmp_path, "eo_crack", "EO", "crack")
    knowledge_base = KnowledgeBase(
        tmp_path / "eo_crack",
        tmp_path,
        "EO",
        "crack",
        FakeEmbedder(),
    )

    hits = knowledge_base.retrieve(Image.new("RGB", (8, 8)), top_k=2)

    assert [hit.case.case_id for hit in hits] == ["eo_crack_first", "eo_crack_second"]
    assert hits[0].similarity == pytest.approx(1.0)


def test_repository_keeps_modalities_separate(tmp_path: Path) -> None:
    write_index(tmp_path, "eo_crack", "EO", "crack")
    write_index(tmp_path, "ir_hotspot", "IR", "hotspot")
    repository = RagRepository(tmp_path, tmp_path, FakeEmbedder())
    image = Image.new("RGB", (8, 8))

    assert repository.retrieve("EO", "crack", image, 1)[0].case.modality == "EO"
    assert repository.retrieve("IR", "hotspot", image, 1)[0].case.modality == "IR"
    with pytest.raises(ValueError, match="不支援的 RAG 路由"):
        repository.retrieve("EO", "hotspot", image, 1)


def test_validation_sources_are_excluded_before_ranking(tmp_path):
    write_index(tmp_path, "eo_crack", "EO", "crack")
    write_index(tmp_path, "ir_hotspot", "IR", "hotspot")
    repository = RagRepository(tmp_path, tmp_path, FakeEmbedder())
    image = Image.new("RGB", (8, 8))
    hits = repository.retrieve("EO", "crack", image, 3, exclude_source_ids={"first"})
    assert [hit.case.image_path.stem for hit in hits] == ["second"]
    assert repository.retrieve("IR", "hotspot", image, 3, exclude_source_ids={"first", "second"}) == []
    assert len(repository.retrieve("EO", "crack", image, 3)) == 2


def test_dino_preprocessing_preserves_edges_and_aligns_ir_grayscale():
    from inference.vlm.rag.embedder import ImageEmbedder
    image = Image.new("RGB", (400, 100), (80, 80, 80))
    image.paste((255, 0, 0), (0, 0, 20, 100))
    image.paste((0, 0, 255), (380, 0, 400, 100))
    features = ImageEmbedder.prepare(image, "EO")
    mean = torch.tensor([.485, .456, .406])[:, None, None]
    std = torch.tensor([.229, .224, .225])[:, None, None]
    pixels = features * std + mean
    assert features.shape == (3, 224, 224)
    assert pixels[0, 112, 2] > .9 and pixels[2, 112, 221] > .9
    gray = ImageEmbedder.prepare(Image.new("RGB", (224, 224), (100, 100, 100)), "IR")
    color = ImageEmbedder.prepare(Image.new("RGB", (224, 224), (200, 80, 20)), "IR")
    gray_pixels, color_pixels = gray * std + mean, color * std + mean
    assert float(gray_pixels.mean()) == pytest.approx(100 / 255)
    assert torch.allclose(color_pixels[0], color_pixels[1])
    assert torch.allclose(color_pixels[1], color_pixels[2])


@pytest.mark.parametrize("field,value", [("embedding_model", "old/resnet18"),
                                         ("preprocessing", {"size": 999}),
                                         ("embeddings_sha256", "wrong")])
def test_index_rejects_mixed_model_preprocessing_or_vector_file(tmp_path, field, value):
    write_index(tmp_path, "ir_hotspot", "IR", "hotspot")
    path = tmp_path / "ir_hotspot/manifest.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload[field] = value
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        KnowledgeBase(path.parent, tmp_path, "IR", "hotspot", FakeEmbedder())


def test_index_replacement_restores_previous_pair_on_install_error(tmp_path, monkeypatch):
    from inference.vlm.rag.build import build_index
    output = tmp_path / "indexes"
    write_index(output, "eo_crack", "EO", "crack")
    previous = {name: (output / "eo_crack" / name).read_bytes() for name in ("manifest.json", "embeddings.pt")}
    source = tmp_path / "source"
    (source / "EO/image").mkdir(parents=True)
    (source / "EO/label").mkdir()
    Image.new("RGB", (30, 30), "red").save(source / "EO/image/sample.jpg")
    (source / "EO/label/sample.json").write_text(json.dumps({"shapes": [
        {"label": "crack", "reason": "fixture", "points": [[1, 1], [20, 1], [20, 20]]}]}), encoding="utf-8")
    original_rename = Path.rename
    def fail_install(path, target):
        if path.name == "index":
            raise OSError("fixture installation failure")
        return original_rename(path, target)
    monkeypatch.setattr(Path, "rename", fail_install)
    with pytest.raises(OSError, match="installation failure"):
        build_index(source, output, "EO", "crack", FakeEmbedder(), 1)
    assert {name: (output / "eo_crack" / name).read_bytes() for name in previous} == previous
    assert sorted(path.name for path in output.iterdir()) == ["eo_crack"]
