from __future__ import annotations

import base64
from io import BytesIO

from PIL import Image

from ..submission import Detection, Point


def to_data_url(image: Image.Image) -> str:
    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=95)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def crop_detection(
    image: Image.Image,
    detection: Detection,
    padding: int = 16,
) -> Image.Image:
    return crop_points(image, detection.points, padding)


def crop_points(
    image: Image.Image,
    points: list[Point] | tuple[Point, ...],
    padding: int = 16,
) -> Image.Image:
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    left = max(0, int(min(xs)) - padding)
    top = max(0, int(min(ys)) - padding)
    right = min(image.width, int(max(xs)) + padding + 1)
    bottom = min(image.height, int(max(ys)) + padding + 1)
    if right <= left or bottom <= top:
        raise ValueError("偵測座標無法形成有效裁切區域。")
    return image.crop((left, top, right, bottom))
