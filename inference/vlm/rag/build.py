from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image

from ...submission import AnomalyLabel, Modality, Point
from ...run_state import file_digest
from ..image_utils import crop_points
from .embedder import ImageEmbedder
from .repository import INDEX_NAMES


@dataclass(frozen=True)
class SourceCase:
    case_id: str
    image_path: Path
    relative_image_path: Path
    points: tuple[Point, ...]
    reason: str


def collect_cases(
    source_root: Path,
    modality: Modality,
    label: AnomalyLabel,
) -> list[SourceCase]:
    image_dir = source_root / modality / "image"
    label_dir = source_root / modality / "label"
    if not image_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError(f"找不到官方 {modality} 圖片或標註目錄：{source_root}")

    cases: list[SourceCase] = []
    for label_path in sorted(label_dir.glob("*.json")):
        image_path = image_dir / f"{label_path.stem}.jpg"
        if not image_path.is_file():
            raise FileNotFoundError(f"標註缺少對應圖片：{label_path}")
        payload = json.loads(label_path.read_text(encoding="utf-8"))
        matching_index = 0
        for shape in payload.get("shapes", []):
            if shape.get("label") != label:
                continue
            matching_index += 1
            reason = str(shape.get("reason") or "").strip()
            points = tuple((float(x), float(y)) for x, y in shape.get("points", []))
            if not reason:
                raise ValueError(f"官方異常標註缺少 reason：{label_path}")
            if len(points) < 3:
                raise ValueError(f"官方異常標註少於三點：{label_path}")
            cases.append(
                SourceCase(
                    case_id=f"{modality.lower()}_{label_path.stem}_{matching_index:02d}",
                    image_path=image_path,
                    relative_image_path=image_path.relative_to(source_root),
                    points=points,
                    reason=reason,
                )
            )
    if not cases:
        raise ValueError(f"官方資料沒有任何 {modality}/{label} 案例。")
    return cases


def build_index(
    source_root: Path,
    output_root: Path,
    modality: Modality,
    label: AnomalyLabel,
    embedder: ImageEmbedder,
    batch_size: int,
) -> int:
    cases = collect_cases(source_root, modality, label)
    crops: list[Image.Image] = []
    for case in cases:
        with Image.open(case.image_path) as source:
            crops.append(crop_points(source.convert("RGB"), case.points))
    embeddings = embedder.embed(crops, batch_size=batch_size, modality=modality)

    directory = output_root / INDEX_NAMES[(modality, label)]
    if embeddings.ndim != 2 or len(embeddings) != len(cases) or not torch.isfinite(embeddings).all():
        raise ValueError("Invalid retrieval embeddings; existing index retained")
    manifest = {
        "version": 2,
        "modality": modality,
        "label": label,
        "embedding_model": embedder.model_id,
        "preprocessing": embedder.preprocessing(modality),
        "cases": [
            {
                "case_id": case.case_id,
                "image_path": case.relative_image_path.as_posix(),
                "points": case.points,
                "reason": case.reason,
            }
            for case in cases
        ],
    }
    output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".rag-build-", dir=output_root) as temporary:
        stage = Path(temporary) / "index"
        stage.mkdir()
        torch.save(embeddings, stage / "embeddings.pt")
        manifest["embeddings_sha256"] = file_digest(stage / "embeddings.pt")
        (stage / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        previous = Path(temporary) / "previous"
        if directory.exists():
            directory.rename(previous)
        try:
            stage.rename(directory)
        except BaseException:
            if previous.exists():
                previous.rename(directory)
            raise
    return len(cases)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="建立 EO 與 IR 的官方異常影像知識庫")
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path("aicup_data/9_16_train_set/train"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("inference/vlm/knowledge_bases"),
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    embedder = ImageEmbedder(args.device)
    for (modality, label) in INDEX_NAMES:
        count = build_index(
            args.source_root,
            args.output_root,
            modality,
            label,
            embedder,
            args.batch_size,
        )
        print(f"已建立 {modality}/{label} 知識庫：{count} 個案例")


if __name__ == "__main__":
    main()

