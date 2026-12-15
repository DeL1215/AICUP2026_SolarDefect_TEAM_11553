from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import torch
from PIL import Image

os.environ.setdefault(
    "YOLO_CONFIG_DIR",
    str((Path(".runtime") / "ultralytics").resolve()),
)

from ..config import Settings
from ..submission import Detection, Label


Modality = Literal["EO", "IR"]


@dataclass(frozen=True)
class CascadeSpec:
    name: str
    modality: Modality
    panel_weights: Path
    anomaly_weights: Path
    anomaly_label: Label
    panel_imgsz: int
    anomaly_imgsz: int
    panel_conf: float
    anomaly_conf: float
    output_geometry: str = "mask"


@dataclass(frozen=True)
class CropRegion:
    image: Image.Image
    left: int
    top: int


@dataclass(frozen=True)
class AnomalyCandidate:
    panel_index: int
    score: float
    detection: Detection


class YoloSegmentationDetector:
    """EO: panels on the full image, then Crack segmentation inside each panel crop.

    IR Hotspot is handled by the classifier detectors in hotspot.py; this base class only
    provides the shared IR panel model and helpers for them.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.specs = (
            CascadeSpec(
                "eo",
                "EO",
                settings.yolo_eo_panel_weights,
                settings.yolo_eo_crack_weights,
                "crack",
                settings.yolo_eo_panel_imgsz,
                640,
                settings.yolo_eo_panel_conf,
                settings.yolo_eo_crack_conf,
                settings.yolo_eo_crack_output_geometry,
            ),
            CascadeSpec(
                "ir",
                "IR",
                settings.yolo_ir_panel_weights,
                settings.yolo_ir_hotspot_weights,
                "hotspot",
                settings.yolo_ir_panel_imgsz,
                384,
                settings.yolo_ir_panel_conf,
                settings.yolo_ir_hotspot_conf,
                "panel",
            ),
        )
        self._models: dict[Path, Any] = {}
        for spec in self.specs:
            self._require_single_class(
                self._load_model(spec.panel_weights),
                f"{spec.name}_panel",
            )
            self._require_single_class(
                self._load_model(spec.anomaly_weights),
                f"{spec.name}_{spec.anomaly_label}",
            )
    @property
    def model_description(self) -> str:
        return "; ".join(
            f"{spec.name}=panel:{spec.panel_weights}, "
            f"{spec.anomaly_label}:{spec.anomaly_weights}"
            for spec in self.specs
        )

    def detect(self, image_path: Path, modality: Modality) -> list[Detection]:
        if modality != "EO":
            raise NotImplementedError("IR detection requires a Hotspot classifier detector")
        spec = next(item for item in self.specs if item.modality == modality)
        panels = self._detect_panels(image_path, spec)
        if not panels:
            return []
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        crops = [
            _crop_polygon(image, panel.points, self.settings.anomaly_crop_padding)
            for panel in panels
        ]
        anomaly_model = self._models[spec.anomaly_weights.resolve()]
        candidates: list[AnomalyCandidate] = []
        batch_size = 4
        batch_start = 0
        while batch_start < len(crops):
            batch_crops = crops[batch_start:batch_start + batch_size]
            try:
                results = anomaly_model.predict(
                    source=[crop.image for crop in batch_crops],
                    conf=spec.anomaly_conf,
                    iou=self.settings.yolo_iou,
                    imgsz=spec.anomaly_imgsz,
                    device=self.settings.yolo_device,
                    verbose=False,
                )
            except torch.cuda.OutOfMemoryError:
                if len(batch_crops) == 1:
                    raise
                batch_size = max(1, min(batch_size, len(batch_crops)) // 2)
                del batch_crops
                torch.cuda.empty_cache()
                continue
            if len(results) != len(batch_crops):
                raise RuntimeError(
                    f"{spec.name} 裁切推論數量錯誤：{len(results)} != {len(batch_crops)}"
                )

            for offset, (result, crop) in enumerate(zip(results, batch_crops)):
                if result.boxes is None or result.masks is None or len(result.boxes) == 0:
                    continue
                scores = result.boxes.conf.cpu().tolist()
                best_index = None
                points = []
                for index in sorted(range(len(scores)), key=scores.__getitem__, reverse=True):
                    candidate_points = _polygon_from_mask(
                        result.masks.data[index],
                        result.masks.orig_shape,
                    )
                    candidate_points = _map_polygon_to_source(
                        candidate_points, crop.left, crop.top
                    )
                    if len(candidate_points) >= 3:
                        best_index = index
                        points = candidate_points
                        break
                if best_index is None:
                    continue
                if spec.output_geometry == "panel":
                    points = [[float(x), float(y)] for x, y in panels[batch_start + offset].points]
                candidates.append(
                    AnomalyCandidate(
                        panel_index=batch_start + offset,
                        score=float(scores[best_index]),
                        detection=Detection(label=spec.anomaly_label, points=points),
                    )
                )
            batch_start += len(batch_crops)
            del results, batch_crops

        # Adjacent padded crops can see the same anomaly. Only deduplicate within
        # this modality's anomaly class; panels must coexist with their defects.
        selected_ids = {id(detection) for detection in _deduplicate_detections(
            [(candidate.score, candidate.detection) for candidate in candidates],
            self.settings.yolo_iou,
        )}
        return [
            *panels,
            *(candidate.detection for candidate in candidates if id(candidate.detection) in selected_ids),
        ]

    def _detect_panels(
        self,
        image_path: Path | Image.Image,
        spec: CascadeSpec,
    ) -> list[Detection]:
        return predict_panels(
            self._models[spec.panel_weights.resolve()],
            image_path,
            imgsz=spec.panel_imgsz,
            conf=spec.panel_conf,
            iou=self.settings.yolo_iou,
            device=self.settings.yolo_device,
        )

    def _load_model(self, path: Path) -> Any:
        resolved = path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"找不到模型權重：{resolved}")
        if (resolved.parent.parent/'INVALIDATED.json').exists():
            raise ValueError('Invalidated model weights cannot be loaded')
        if resolved not in self._models:
            from ultralytics import YOLO

            self._models[resolved] = YOLO(str(resolved))
        return self._models[resolved]

    @staticmethod
    def _require_single_class(model: Any, name: str) -> None:
        if len(model.names) != 1:
            raise ValueError(f"{name} 必須是單類別 segmentation 模型：{model.names}")


def predict_panels(
    model: Any,
    source: Path | Image.Image,
    *,
    imgsz: int,
    conf: float,
    iou: float,
    device: str,
) -> list[Detection]:
    result = model.predict(
        source=source if isinstance(source, Image.Image) else str(source),
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        device=device,
        verbose=False,
    )[0]
    if result.boxes is None or result.masks is None:
        return []
    if len(result.boxes) != len(result.masks.data):
        raise RuntimeError(
            f"panel boxes/masks 數量不一致：{len(result.boxes)} != {len(result.masks.data)}"
        )
    candidates: list[tuple[float, Detection]] = []
    scores = result.boxes.conf.cpu().tolist()
    for mask, score in zip(result.masks.data, scores):
        points = _polygon_from_mask(mask, result.masks.orig_shape)
        if len(points) >= 3:
            candidates.append((float(score), Detection(label="solar_panel", points=points)))
    selected=_deduplicate_detections(candidates, iou)
    return selected


def _crop_polygon(
    image: Image.Image,
    points: list[tuple[float, float]],
    padding_ratio: float,
) -> CropRegion:
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    width = max(xs) - min(xs)
    height = max(ys) - min(ys)
    padding_x = max(2.0, width * padding_ratio)
    padding_y = max(2.0, height * padding_ratio)
    left = max(0, math.floor(min(xs) - padding_x))
    top = max(0, math.floor(min(ys) - padding_y))
    right = min(image.width, math.ceil(max(xs) + padding_x))
    bottom = min(image.height, math.ceil(max(ys) + padding_y))
    if right <= left or bottom <= top:
        raise ValueError("面板 polygon 無法建立有效裁切範圍")
    return CropRegion(image.crop((left, top, right, bottom)), left, top)


def _map_polygon_to_source(
    points: list[list[float]],
    left: int,
    top: int,
) -> list[list[float]]:
    mapped = [[float(x) + left, float(y) + top] for x, y in points]
    return _limit_polygon(mapped)


def _limit_polygon(points: list[list[float]], limit: int = 100) -> list[list[float]]:
    cleaned = _remove_consecutive_duplicates(points)
    if len(cleaned) < 3:
        return []

    if len(cleaned) > limit:
        contour = np.asarray(cleaned, dtype=np.float32).reshape(-1, 1, 2)
        xs = contour[:, 0, 0]
        ys = contour[:, 0, 1]
        diagonal = math.hypot(float(xs.max() - xs.min()), float(ys.max() - ys.min()))
        low = 0.0
        high = max(diagonal, 1.0)
        best: list[list[float]] | None = None
        for _ in range(32):
            epsilon = (low + high) / 2.0
            approximated = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
            candidate = _remove_consecutive_duplicates(approximated.tolist())
            if len(candidate) <= limit:
                high = epsilon
                if _is_simple_polygon(candidate):
                    best = candidate
            else:
                low = epsilon
        if best is None:
            return []
        cleaned = best

    for digits in (2, 4, 6):
        rounded = [[round(float(x), digits), round(float(y), digits)] for x, y in cleaned]
        rounded = _remove_consecutive_duplicates(rounded)
        if _is_simple_polygon(rounded):
            return rounded
    return cleaned if _is_simple_polygon(cleaned) else []


def _polygon_from_mask(
    mask: Any,
    original_shape: tuple[int, int],
    limit: int = 100,
) -> list[list[float]]:
    """Extract one valid exterior ring without joining disconnected mask islands."""
    binary = mask.byte().cpu().numpy() if hasattr(mask, "cpu") else np.asarray(mask)
    binary = np.ascontiguousarray(binary.astype(np.uint8))
    if binary.ndim != 2 or not binary.any():
        return []

    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=4,
    )
    if component_count <= 1:
        return []
    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    component = np.ascontiguousarray((labels == largest_label).astype(np.uint8))
    # Contouring pixel centers can backtrack around a one-pixel bridge. A 2x
    # nearest-neighbor expansion preserves the raster topology while giving the
    # exterior boundary distinct sides, so the resulting ring remains simple.
    contour_mask = np.repeat(np.repeat(component, 2, axis=0), 2, axis=1)
    contours = cv2.findContours(
        contour_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )[0]
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
    if len(contour) < 3:
        return []

    from ultralytics.utils import ops

    scaled = ops.scale_coords(
        contour_mask.shape,
        contour,
        original_shape,
        normalize=False,
    )
    height, width = original_shape
    scaled[:, 0] = np.clip(scaled[:, 0], 0.0, float(width))
    scaled[:, 1] = np.clip(scaled[:, 1], 0.0, float(height))
    return _limit_polygon(scaled.tolist(), limit)


def _remove_consecutive_duplicates(points: list[list[float]]) -> list[list[float]]:
    cleaned: list[list[float]] = []
    for x, y in points:
        point = [float(x), float(y)]
        if not cleaned or point != cleaned[-1]:
            cleaned.append(point)
    if len(cleaned) > 1 and cleaned[0] == cleaned[-1]:
        cleaned.pop()
    return cleaned


def _is_simple_polygon(points: list[list[float]]) -> bool:
    if len(points) < 3 or len({(x, y) for x, y in points}) != len(points):
        return False
    if _polygon_area(points) <= 1e-9:
        return False

    edge_count = len(points)
    for left_index in range(edge_count):
        left_start = points[left_index]
        left_end = points[(left_index + 1) % edge_count]
        for right_index in range(left_index + 1, edge_count):
            if right_index == left_index + 1:
                continue
            if left_index == 0 and right_index == edge_count - 1:
                continue
            right_start = points[right_index]
            right_end = points[(right_index + 1) % edge_count]
            if _segments_intersect(left_start, left_end, right_start, right_end):
                return False
    return True


def _polygon_area(points: list[list[float]]) -> float:
    return abs(
        sum(
            points[index][0] * points[(index + 1) % len(points)][1]
            - points[(index + 1) % len(points)][0] * points[index][1]
            for index in range(len(points))
        )
    ) / 2.0


def _segments_intersect(
    left_start: list[float],
    left_end: list[float],
    right_start: list[float],
    right_end: list[float],
) -> bool:
    def orientation(a: list[float], b: list[float], c: list[float]) -> int:
        cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (
            c[0] - a[0]
        )
        if abs(cross) <= 1e-9:
            return 0
        return 1 if cross > 0 else -1

    def on_segment(a: list[float], b: list[float], point: list[float]) -> bool:
        return (
            min(a[0], b[0]) - 1e-9 <= point[0] <= max(a[0], b[0]) + 1e-9
            and min(a[1], b[1]) - 1e-9
            <= point[1]
            <= max(a[1], b[1]) + 1e-9
        )

    first = orientation(left_start, left_end, right_start)
    second = orientation(left_start, left_end, right_end)
    third = orientation(right_start, right_end, left_start)
    fourth = orientation(right_start, right_end, left_end)
    if first * second < 0 and third * fourth < 0:
        return True
    return (
        (first == 0 and on_segment(left_start, left_end, right_start))
        or (second == 0 and on_segment(left_start, left_end, right_end))
        or (third == 0 and on_segment(right_start, right_end, left_start))
        or (fourth == 0 and on_segment(right_start, right_end, left_end))
    )


def _deduplicate_detections(
    candidates: list[tuple[float, Detection]],
    iou_threshold: float,
) -> list[Detection]:
    selected: list[Detection] = []
    for _, detection in sorted(candidates, key=lambda item: item[0], reverse=True):
        if all(
            _polygon_iou(detection.points, existing.points) < iou_threshold
            for existing in selected
        ):
            selected.append(detection)
    return selected


def _polygon_iou(
    left: list[tuple[float, float]],
    right: list[tuple[float, float]],
) -> float:
    intersection, left_area, right_area = _polygon_overlap_counts(left, right)
    union = left_area + right_area - intersection
    return intersection / union if union else 0.0


def _polygon_overlap_counts(left, right) -> tuple[int, int, int]:
    left_box = _polygon_bounds(left)
    right_box = _polygon_bounds(right)
    intersection_left = max(left_box[0], right_box[0])
    intersection_top = max(left_box[1], right_box[1])
    intersection_right = min(left_box[2], right_box[2])
    intersection_bottom = min(left_box[3], right_box[3])
    if intersection_right <= intersection_left or intersection_bottom <= intersection_top:
        return 0, 0, 0

    origin_x = math.floor(min(left_box[0], right_box[0]))
    origin_y = math.floor(min(left_box[1], right_box[1]))
    width = math.ceil(max(left_box[2], right_box[2])) - origin_x + 2
    height = math.ceil(max(left_box[3], right_box[3])) - origin_y + 2
    masks: list[np.ndarray] = []
    for points in (left, right):
        shifted = np.rint(
            np.asarray(points, dtype=np.float32) - np.asarray([origin_x, origin_y])
        ).astype(np.int32)
        raster = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(raster, [shifted], 1)
        masks.append(raster)
    intersection = int(np.logical_and(masks[0], masks[1]).sum())
    return intersection, int(masks[0].sum()), int(masks[1].sum())


def _polygon_bounds(
    points: list[tuple[float, float]],
) -> tuple[float, float, float, float]:
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return min(xs), min(ys), max(xs), max(ys)
