from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from ..config import Settings
from . import create_vlm
from .rag import ImageEmbedder, RagRepository


def main() -> None:
    parser = argparse.ArgumentParser(description="單張異常裁切圖 RAG＋VLM 分析")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--label", choices=("crack", "hotspot"), required=True)
    args = parser.parse_args()

    if not args.image.is_file():
        raise FileNotFoundError(args.image)
    settings = Settings.from_env()
    vlm = create_vlm(settings)
    rag = RagRepository(
        settings.rag_root,
        settings.rag_source_root,
        ImageEmbedder(settings.rag_device),
    )
    modality = "EO" if args.label == "crack" else "IR"
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    references = rag.retrieve(modality, args.label, image, settings.rag_top_k)
    print(vlm.analyze(image, args.label, references))


if __name__ == "__main__":
    main()
