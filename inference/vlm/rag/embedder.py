from __future__ import annotations

from collections.abc import Sequence

import torch
from PIL import Image, ImageOps
from torch.nn import functional as F
from torchvision.transforms.functional import normalize, pil_to_tensor

from ...detectors.ir_input import grayscale_hotspot_source
from ...submission import Modality


class ImageEmbedder:
    """Frozen DINOv2 CLS features with complete, modality-aligned crops."""

    revision = "85a24602099d397264d5b30461ad7f3bfd726ca1"
    model_id = f"facebookresearch/dinov2@{revision}/dinov2_vitb14"

    @staticmethod
    def preprocessing(modality: Modality) -> dict:
        if modality not in {"EO", "IR"}:
            raise ValueError(f"Unsupported retrieval modality: {modality}")
        return {"size": 224, "resize": "bicubic_letterbox", "fill": [124, 116, 104],
                "color": "gray80_native_gray_unchanged" if modality == "IR" else "rgb",
                "mean": [.485, .456, .406], "std": [.229, .224, .225],
                "feature": "l2_normalized_cls"}

    @classmethod
    def prepare(cls, image: Image.Image, modality: Modality) -> torch.Tensor:
        policy = cls.preprocessing(modality)
        image = grayscale_hotspot_source(image, .8) if modality == "IR" else image.convert("RGB")
        resized = ImageOps.contain(image, (224, 224), Image.Resampling.BICUBIC)
        canvas = Image.new("RGB", (224, 224), tuple(policy["fill"]))
        canvas.paste(resized, ((224 - resized.width) // 2, (224 - resized.height) // 2))
        return normalize(pil_to_tensor(canvas).float() / 255., policy["mean"], policy["std"])

    def __init__(self, device: str = "cpu") -> None:
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        model = torch.hub.load(f"facebookresearch/dinov2:{self.revision}", "dinov2_vitb14",
                               trust_repo=True, skip_validation=True)
        self.model = model.eval().requires_grad_(False).to(self.device)

    @torch.inference_mode()
    def embed(
        self,
        images: Sequence[Image.Image],
        batch_size: int = 32,
        *,
        modality: Modality = "EO",
    ) -> torch.Tensor:
        if not images:
            raise ValueError("至少需要一張圖片才能建立向量。")
        if batch_size < 1:
            raise ValueError("batch_size 必須是正整數。")

        batches: list[torch.Tensor] = []
        for start in range(0, len(images), batch_size):
            batch = torch.stack(
                [self.prepare(image, modality) for image in images[start : start + batch_size]]
            ).to(self.device)
            features = self.model(batch)
            batches.append(F.normalize(features, dim=1).cpu())
        return torch.cat(batches, dim=0)

