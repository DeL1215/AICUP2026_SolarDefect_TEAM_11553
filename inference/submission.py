"""Prediction schemas, progress files, submission output and validation."""
from __future__ import annotations

import json
import math
from contextlib import redirect_stdout
from dataclasses import dataclass
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


MAX_BYTES = 50 * 1024 * 1024
MAX_OBJECTS_PER_IMAGE = 500
MAX_TOTAL_OBJECTS = 400_000
PROJECT_ROOT = Path(__file__).resolve().parents[1]


Modality = Literal["EO", "IR"]
AnomalyLabel = Literal["crack", "hotspot"]
Label = Literal["solar_panel", "crack", "hotspot"]
Point = tuple[float, float]


class Detection(BaseModel):
    label: Label
    points: list[Point]
    reason: str | None = Field(default=None, max_length=500)

    @field_validator("points", mode="before")
    @classmethod
    def validate_points(cls, points: object) -> object:
        if not isinstance(points, list):
            raise ValueError("points 必須是座標陣列。")
        if not 2 <= len(points) <= 100:
            raise ValueError("points 必須包含 2～100 個座標。")

        for point in points:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise ValueError("每個座標必須是 [x, y]。")
            for coordinate in point:
                if isinstance(coordinate, bool) or not isinstance(
                    coordinate, (int, float)
                ):
                    raise ValueError("座標必須是數值。")
                if not math.isfinite(coordinate):
                    raise ValueError("座標不可為 NaN 或 Infinity。")
                if abs(coordinate) > 1_000_000:
                    raise ValueError("座標超出官方允許範圍。")
        return points


class ReasonOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str = Field(min_length=1, max_length=500)

    @field_validator("reason")
    @classmethod
    def validate_reason(cls, reason: str) -> str:
        stripped = reason.strip()
        if not stripped:
            raise ValueError("reason 不可為空白。")
        return stripped


@dataclass(frozen=True)
class TestImage:
    key: str
    path: Path
    modality: Modality


def discover_test_images(
    test_root: Path,
    limit_per_modality: int | None = None,
    modality: Literal["both", "IR", "EO"] = "both",
) -> list[TestImage]:
    images: list[TestImage] = []
    modalities = ("EO", "IR") if modality == "both" else (modality,)
    for modality in modalities:
        image_dir = test_root / "test" / modality / "image"
        if not image_dir.is_dir():
            raise FileNotFoundError(f"找不到測試圖片目錄：{image_dir}")
        paths = sorted(image_dir.glob("*.jpg"))
        if not paths:
            raise ValueError(f"No test images for {modality}: {image_dir}")
        if limit_per_modality is not None:
            paths = paths[:limit_per_modality]
        images.extend(
            TestImage(
                key=path.relative_to(test_root).as_posix(),
                path=path,
                modality=modality,
            )
            for path in paths
        )
    return images


def validate_payload(submission: dict[str, list[Detection]], require_reasons: bool = True) -> str:
    if not submission:
        raise ValueError("Empty submission")
    total = sum(len(items) for items in submission.values())
    if total > MAX_TOTAL_OBJECTS:
        raise ValueError("輸出超過官方 400,000 個物件的上限。")
    for key, items in submission.items():
        if len(items) > MAX_OBJECTS_PER_IMAGE:
            raise ValueError(f"{key} 超過每張圖片 500 個物件的上限。")
        for index, item in enumerate(items, start=1):
            _validate_detection(key, index, item)
            if require_reasons and item.label in {"crack", "hotspot"} and not (
                isinstance(item.reason, str) and item.reason.strip()
            ):
                raise ValueError(
                    f"{key} 第 {index} 個 {item.label} 缺少非空白 reason。"
                )

    payload = {
        key: [item.model_dump(exclude_none=True) for item in items]
        for key, items in submission.items()
    }
    content = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ) + "\n"
    if len(content.encode("utf-8")) > MAX_BYTES:
        raise ValueError("輸出超過官方 50 MB 上限。")

    return content


def write_submission(path: Path, submission: dict[str, list[Detection]]) -> None:
    content = validate_payload(submission)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(content, encoding="utf-8")
    temporary_path.replace(path)


def progress_path_for(output_path: Path) -> Path:
    return output_path.with_suffix(".progress.jsonl")


def load_progress(
    path: Path,
    valid_test_ids: set[str],
) -> dict[str, list[Detection]]:
    if not path.is_file():
        return {}

    submission: dict[str, list[Detection]] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                key = record["key"]
                raw_detections = record["detections"]
                if key not in valid_test_ids:
                    raise ValueError(f"未知測試影像 key：{key!r}")
                if not isinstance(raw_detections, list):
                    raise ValueError("detections 必須是陣列")
                submission[key] = [
                    Detection.model_validate(item) for item in raw_detections
                ]
                for index, detection in enumerate(submission[key], start=1):
                    _validate_detection(key, index, detection)
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(f"斷點檔第 {line_number} 行損壞：{path}") from exc
    return submission


def append_progress(
    path: Path,
    key: str,
    detections: list[Detection],
) -> None:
    for index, detection in enumerate(detections, start=1):
        _validate_detection(key, index, detection)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "key": key,
        "detections": [item.model_dump(exclude_none=True) for item in detections],
    }
    line = json.dumps(record, ensure_ascii=False, allow_nan=False)
    with path.open("a", encoding="utf-8", buffering=1) as handle:
        handle.write(line + "\n")


def _validate_detection(key: str, index: int, detection: Detection) -> None:
    if "/EO/" in key and detection.label == "hotspot":
        raise ValueError(f"{key} 第 {index} 筆不可輸出 hotspot")
    if "/IR/" in key and detection.label == "crack":
        raise ValueError(f"{key} 第 {index} 筆不可輸出 crack")
    if len(detection.points) < 3:
        return

    from .detectors.yolo import _is_simple_polygon

    points = [[float(x), float(y)] for x, y in detection.points]
    if not _is_simple_polygon(points):
        raise ValueError(f"{key} 第 {index} 筆 polygon 含重複點、自交或零面積")


OFFICIAL_CHECKER = PROJECT_ROOT / "aicup_data" / "author-kit_1012" / "make_submission.py"


def validate_with_official_checker(
    submission_path: Path,
    test_ids: list[str],
    checker_path: Path = OFFICIAL_CHECKER,
) -> None:
    """Run the organizer's make_submission.run_check; any non-zero exit code rejects the file."""
    if not checker_path.is_file():
        raise FileNotFoundError(f"找不到官方驗證器：{checker_path}")
    module_spec = spec_from_file_location("aicup_official_submission_checker", checker_path)
    if module_spec is None or module_spec.loader is None:
        raise RuntimeError(f"無法載入官方驗證器：{checker_path}")
    checker = module_from_spec(module_spec)
    module_spec.loader.exec_module(checker)
    run_check = getattr(checker, "run_check", None)
    if not callable(run_check):
        raise RuntimeError(f"官方驗證器缺少 run_check()：{checker_path}")
    output = StringIO()
    with redirect_stdout(output):
        code = run_check(str(submission_path), test_ids)
    if code != 0:
        raise ValueError(f"官方 JSON 格式驗證失敗（結束碼 {code}）：\n{output.getvalue()}")
