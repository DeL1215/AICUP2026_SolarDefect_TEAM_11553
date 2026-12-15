"""Official training labels: load EO/IR samples, group near-duplicate frames, and split Train/Val."""
from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Iterable

from PIL import Image

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
ALLOWED_LABELS = {
    "EO": {"solar_panel", "crack"},
    "IR": {"solar_panel", "hotspot"},
}


@dataclass(frozen=True)
class Shape:
    label: str
    points: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class Sample:
    sample_id: str
    modality: str
    image_path: Path
    label_path: Path
    width: int
    height: int
    shapes: tuple[Shape, ...]

    def count(self, label: str) -> int:
        return sum(shape.label == label for shape in self.shapes)


class UnionFind:
    def __init__(self, values: Iterable[str]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def _find_files(directory: Path, suffixes: tuple[str, ...]) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"找不到資料夾：{directory}")
    found: dict[str, Path] = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in suffixes:
            if path.stem in found:
                raise ValueError(f"重複的檔名 stem：{path.stem}")
            found[path.stem] = path
    return found


def _polygon_area(points: tuple[tuple[float, float], ...]) -> float:
    return abs(
        sum(
            x1 * y2 - x2 * y1
            for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1])
        )
    ) / 2.0


def _load_sample(sample_id: str, modality: str, image_path: Path, label_path: Path) -> Sample:
    try:
        with Image.open(image_path) as image:
            image.verify()
        with Image.open(image_path) as image:
            width, height = image.size
            mode = image.mode
            orientation = int(image.getexif().get(274, 1))
    except Exception as exc:
        raise ValueError(f"無法讀取圖片 {image_path}: {exc}") from exc

    if mode != "RGB" and not (modality == "IR" and mode in {"L", "I", "I;16"}):
        raise ValueError(f"圖片必須是 RGB（IR 可為灰階）：{image_path}（目前為 {mode}）")
    if orientation != 1:
        raise ValueError(f"圖片 EXIF 方向不是 1，需先同步修正圖片與標註：{image_path}")

    try:
        payload = json.loads(label_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"無法讀取 JSON {label_path}: {exc}") from exc

    if payload.get("imageWidth") != width or payload.get("imageHeight") != height:
        raise ValueError(
            f"圖片尺寸與 JSON 不符：{sample_id} {modality}，"
            f"image={width}x{height}，json={payload.get('imageWidth')}x{payload.get('imageHeight')}"
        )

    image_path_in_json = payload.get("imagePath")
    if image_path_in_json and Path(str(image_path_in_json).replace("\\", "/")).name != image_path.name:
        raise ValueError(f"JSON imagePath 與圖片不符：{label_path}")

    shapes: list[Shape] = []
    for index, raw_shape in enumerate(payload.get("shapes", [])):
        label = raw_shape.get("label")
        if label not in ALLOWED_LABELS[modality]:
            raise ValueError(f"不支援的類別 {label!r}：{label_path} shape[{index}]")
        if raw_shape.get("shape_type") != "polygon":
            raise ValueError(f"shape_type 必須是 polygon：{label_path} shape[{index}]")
        raw_points = raw_shape.get("points", [])
        if len(raw_points) < 3:
            raise ValueError(f"polygon 少於 3 點：{label_path} shape[{index}]")

        points: list[tuple[float, float]] = []
        for raw_point in raw_points:
            if not isinstance(raw_point, list) or len(raw_point) != 2:
                raise ValueError(f"polygon 點格式錯誤：{label_path} shape[{index}]")
            x, y = float(raw_point[0]), float(raw_point[1])
            if not math.isfinite(x) or not math.isfinite(y):
                raise ValueError(f"polygon 座標必須為有限數值：{label_path} shape[{index}]")
            epsilon = 1e-6
            if not (-epsilon <= x <= width + epsilon and -epsilon <= y <= height + epsilon):
                raise ValueError(
                    f"polygon 座標超出圖片：{label_path} shape[{index}] ({x}, {y})"
                )
            points.append((min(max(x, 0.0), float(width)), min(max(y, 0.0), float(height))))
        point_tuple = tuple(points)
        if _polygon_area(point_tuple) <= 0.0:
            raise ValueError(f"polygon 面積為 0：{label_path} shape[{index}]")
        shapes.append(Shape(label=label, points=point_tuple))

    return Sample(
        sample_id=sample_id,
        modality=modality,
        image_path=image_path,
        label_path=label_path,
        width=width,
        height=height,
        shapes=tuple(shapes),
    )


def load_samples(source_root: Path) -> dict[str, dict[str, Sample]]:
    samples: dict[str, dict[str, Sample]] = {}
    id_sets: dict[str, set[str]] = {}
    for modality in ("EO", "IR"):
        modality_root = source_root / modality
        images = _find_files(modality_root / "image", IMAGE_SUFFIXES)
        labels = _find_files(modality_root / "label", (".json",))
        if images.keys() != labels.keys():
            missing_labels = sorted(images.keys() - labels.keys())
            missing_images = sorted(labels.keys() - images.keys())
            raise ValueError(
                f"{modality} 圖片與 JSON 不一一對應；"
                f"缺 JSON={missing_labels[:10]}，缺圖片={missing_images[:10]}"
            )
        samples[modality] = {
            sample_id: _load_sample(sample_id, modality, images[sample_id], labels[sample_id])
            for sample_id in sorted(images)
        }
        id_sets[modality] = set(images)

    if id_sets["EO"] != id_sets["IR"]:
        raise ValueError("EO 與 IR 的檔名編號不一致，無法建立共用 split")
    if not id_sets["EO"]:
        raise ValueError("資料集沒有任何圖片")
    return samples


@cache
def _difference_hash(path: Path) -> int:
    with Image.open(path) as image:
        pixels = image.convert("L").resize((9, 8)).tobytes()
    value = 0
    for row in range(8):
        offset = row * 9
        for column in range(8):
            if pixels[offset + column] > pixels[offset + column + 1]:
                value |= 1 << (row * 8 + column)
    return value


def build_visual_groups(
    samples: dict[str, dict[str, Sample]],
    max_hamming_distance: int,
) -> tuple[dict[str, str], list[tuple[str, int, str, str]]]:
    """Group near-duplicate frames so they cannot cross train/validation splits."""
    if not 0 <= max_hamming_distance <= 64:
        raise ValueError("max_hamming_distance 必須介於 0 與 64")

    sample_ids = sorted(samples["EO"])
    union_find = UnionFind(sample_ids)
    candidates: list[tuple[str, int, str, str]] = []
    hashes: dict[str, dict[str, int]] = {"EO": {}, "IR": {}}
    for modality in ("EO", "IR"):
        for sample_id in sample_ids:
            hash_value = _difference_hash(samples[modality][sample_id].image_path)
            hashes[modality][sample_id] = hash_value

    for left_index, left_id in enumerate(sample_ids):
        for right_id in sample_ids[left_index + 1 :]:
            is_near_duplicate = False
            for modality in ("EO", "IR"):
                distance = (
                    hashes[modality][left_id] ^ hashes[modality][right_id]
                ).bit_count()
                if distance <= max_hamming_distance:
                    candidates.append((modality, distance, left_id, right_id))
                    is_near_duplicate = True
            if is_near_duplicate:
                union_find.union(left_id, right_id)

    groups: dict[str, list[str]] = defaultdict(list)
    for sample_id in sample_ids:
        groups[union_find.find(sample_id)].append(sample_id)
    ordered_groups = sorted(groups.values(), key=lambda ids: ids[0])
    id_to_group = {
        sample_id: f"group_{index:04d}"
        for index, ids in enumerate(ordered_groups, start=1)
        for sample_id in ids
    }
    return id_to_group, candidates


def _minimum_cross_split_distance(
    samples: dict[str, dict[str, Sample]], split: dict[str, str]
) -> dict[str, int]:
    train_ids = [sample_id for sample_id, subset in split.items() if subset == "train"]
    val_ids = [sample_id for sample_id, subset in split.items() if subset == "val"]
    result: dict[str, int] = {}
    for modality in ("EO", "IR"):
        train_hashes = [
            _difference_hash(samples[modality][sample_id].image_path)
            for sample_id in train_ids
        ]
        val_hashes = [
            _difference_hash(samples[modality][sample_id].image_path)
            for sample_id in val_ids
        ]
        result[modality] = min(
            (train_hash ^ val_hash).bit_count()
            for train_hash in train_hashes
            for val_hash in val_hashes
        )
    return result


def _hotspot_scale(sample: Sample) -> str:
    """Classify an IR image by its smallest hotspot's relative polygon area."""
    relative_areas = [
        _polygon_area(shape.points) / (sample.width * sample.height)
        for shape in sample.shapes
        if shape.label == "hotspot"
    ]
    if not relative_areas:
        return "none"

    smallest = min(relative_areas)
    if smallest < 0.001:
        return "tiny"
    if smallest < 0.005:
        return "small"
    if smallest < 0.01:
        return "medium"
    if smallest < 0.05:
        return "large"
    return "very_large"


def _stratum(samples: dict[str, dict[str, Sample]], sample_id: str) -> tuple[int, str]:
    return (
        int(samples["EO"][sample_id].count("crack") > 0),
        _hotspot_scale(samples["IR"][sample_id]),
    )


def create_split(
    samples: dict[str, dict[str, Sample]],
    id_to_group: dict[str, str],
    train_ratio: float,
    seed: int,
) -> dict[str, str]:
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio 必須介於 0 與 1 之間")

    grouped: dict[str, list[str]] = defaultdict(list)
    for sample_id, group_id in id_to_group.items():
        grouped[group_id].append(sample_id)

    total_by_stratum = Counter(_stratum(samples, sample_id) for sample_id in id_to_group)
    val_ratio = 1.0 - train_ratio
    target_by_stratum = {
        key: round(count * val_ratio) for key, count in total_by_stratum.items()
    }
    target_total = round(len(id_to_group) * val_ratio)
    rng = random.Random(seed)
    remaining = list(grouped.items())
    rng.shuffle(remaining)
    current = Counter()
    val_groups: set[str] = set()

    while remaining and sum(current.values()) < target_total:
        best_index = 0
        best_score: float | None = None
        for index, (_, ids) in enumerate(remaining):
            proposed = current.copy()
            proposed.update(_stratum(samples, sample_id) for sample_id in ids)
            proposed_total = sum(proposed.values())
            stratum_error = sum(
                abs(proposed[key] - target) / max(1, target)
                for key, target in target_by_stratum.items()
            )
            total_error = abs(proposed_total - target_total) / max(1, target_total)
            overshoot = max(0, proposed_total - target_total) / max(1, target_total)
            score = stratum_error + total_error + 2.0 * overshoot
            if best_score is None or score < best_score:
                best_index = index
                best_score = score
        group_id, ids = remaining.pop(best_index)
        val_groups.add(group_id)
        current.update(_stratum(samples, sample_id) for sample_id in ids)

    split = {
        sample_id: "val" if group_id in val_groups else "train"
        for sample_id, group_id in id_to_group.items()
    }
    if set(split.values()) != {"train", "val"}:
        raise RuntimeError("切分結果缺少 train 或 val")
    return split


def _write_dataset_yaml(
    path: Path, dataset_root: Path, labels: tuple[str, ...],
    train: str = "images/train", val: str = "images/val",
) -> None:
    import yaml

    payload = {
        "path": str(dataset_root.resolve()),
        "train": train,
        "val": val,
        "names": {class_id: label for class_id, label in enumerate(labels)},
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")


