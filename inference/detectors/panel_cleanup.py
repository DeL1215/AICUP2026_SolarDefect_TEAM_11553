"""Panel post-processing applied after full-image panel segmentation (EO and IR)."""
from __future__ import annotations

import cv2
import numpy as np

from ..submission import Detection
from .yolo import _polygon_overlap_counts

POLICY = {"containment": .95, "inner_max_area_ratio": .8,
          "fragment_filter": {"maximum_short_side_model_px": 12,
                              "maximum_aspect_ratio": {"EO": 2.5, "IR": 4.0}, "maximum_rectangularity": .8,
                              "image_edge_margin": 2}}

IR_PANEL_PREPROCESSING = {"method": "grayscale", "color_brightness": .8, "native_gray": "unchanged"}


def remove_fragments(panels: list[Detection], image_size: tuple[int, int], imgsz: int,
                     modality: str) -> list[Detection]:
    """Reject tiny masks with abnormal proportions or shape, preserving panels clipped by the image edge."""
    policy = POLICY["fragment_filter"]
    width, height = image_size
    scale = imgsz / max(image_size)
    margin = policy["image_edge_margin"]
    kept = []
    for panel in panels:
        points = np.asarray(panel.points, dtype=np.float32)
        short, long = sorted(cv2.minAreaRect(points)[1])
        clipped = (points.min(0) <= margin).any() or (points.max(0) >= [width-1-margin, height-1-margin]).any()
        if short <= 0 or clipped:
            kept.append(panel)
            continue
        small = short * scale < policy["maximum_short_side_model_px"]
        disproportionate = long / short > policy["maximum_aspect_ratio"][modality]
        irregular = cv2.contourArea(points) / (short * long) < policy["maximum_rectangularity"]
        if not (small and (disproportionate or irregular)):
            kept.append(panel)
    return panels if len(kept) == len(panels) else kept


def remove_contained(panels: list[Detection]) -> list[Detection]:
    """Keep the outer panel when a substantially smaller mask is almost inside it."""
    areas = [cv2.contourArea(np.asarray(panel.points, dtype=np.float32)) for panel in panels]
    kept = []
    for index in sorted(range(len(panels)), key=lambda i: areas[i], reverse=True):
        contained = False
        for outer in kept:
            if areas[index] > areas[outer] * POLICY["inner_max_area_ratio"]:
                continue
            intersection, area, _ = _polygon_overlap_counts(panels[index].points, panels[outer].points)
            if area and intersection / area >= POLICY["containment"]:
                contained = True
                break
        if not contained:
            kept.append(index)
    if len(kept) == len(panels):
        return panels
    selected = set(kept)
    return [panel for i, panel in enumerate(panels) if i in selected]
