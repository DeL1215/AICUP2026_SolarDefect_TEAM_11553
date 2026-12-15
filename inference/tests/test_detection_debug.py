from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from inference import pipeline
from inference.submission import Detection
from inference.submission import TestImage as SubmissionImage


def test_gray_comparison_render_is_optional_and_preserves_detections(monkeypatch):
    from PIL import ImageOps
    image = Image.new('RGB', (64, 40), (200, 40, 10))
    detection = Detection(label='solar_panel', points=[(10., 10.), (30., 10.), (30., 30.), (10., 30.)])
    original_points = list(detection.points)
    saved = []
    monkeypatch.setattr(pipeline.Image, 'open', lambda path: image.copy())
    monkeypatch.setattr(Path, 'mkdir', lambda *args, **kwargs: None)
    monkeypatch.setattr(Image.Image, 'save', lambda rendered, *args, **kwargs: saved.append(rendered.copy()))
    pipeline._write_debug_image(Path('unused'), [detection], Path('unused.png'), gray_compare=True)
    result = saved[-1]
    assert result.size == (128, 64)
    assert result.getpixel((1, 25)) == (200, 40, 10)
    assert result.getpixel((65, 25)) == ImageOps.grayscale(image).convert('RGB').getpixel((1, 1))
    assert result.getpixel((10, 34)) == result.getpixel((74, 34)) == (34, 197, 94)
    assert result.getpixel((12, 36)) == (200, 40, 10)  # Two-pixel outline leaves interior intact.
    assert detection.points == original_points
    pipeline._write_debug_image(Path('unused'), [detection], Path('unused.png'))
    assert saved[-1].size == image.size
    image = Image.new('RGB', (64, 40), (150, 150, 150))
    hotspot = Detection(label='hotspot', points=[(10., 10.), (30., 10.), (30., 30.), (10., 30.)])
    pipeline._write_debug_image(Path('unused'), [hotspot], Path('unused.png'), gray_compare=True, gray_color_brightness=.8)
    assert saved[-1].size == image.size
    assert saved[-1].getpixel((10, 10)) == saved[-1].getpixel((11, 11)) == (192, 38, 255)
    assert saved[-1].getpixel((12, 12)) == (150, 150, 150)
    monkeypatch.setattr('sys.argv', ['run_pipeline.py', '--debug-gray-compare', '--stage', 'detect', '--save-crack-debug'])
    args = pipeline.parse_args()
    assert args.debug_gray_compare and args.save_crack_debug


def test_debug_hides_only_owning_panel_without_changing_detection_payload(monkeypatch):
    image = Image.new('RGB', (64, 40), (200, 40, 10))
    detections = [
        Detection(label='solar_panel', points=[(4,4),(30,4),(30,30),(4,30)]),
        Detection(label='solar_panel', points=[(34,4),(60,4),(60,30),(34,30)]),
        Detection(label='hotspot', points=[(10,10),(24,10),(24,24),(10,24)]),
    ]
    before = [item.model_dump() for item in detections]
    saved = []
    monkeypatch.setattr(pipeline.Image, 'open', lambda path: image.copy())
    monkeypatch.setattr(Path, 'mkdir', lambda *args, **kwargs: None)
    monkeypatch.setattr(Image.Image, 'save', lambda rendered, *args, **kwargs: saved.append(rendered.copy()))
    pipeline._write_debug_image(Path('unused'), detections, Path('unused.png'), gray_compare=True, gray_color_brightness=.8)
    rendered = saved[0]
    assert rendered.getpixel((4,28)) == (200,40,10)  # Owning green panel hidden.
    for offset in (0,64):
        assert rendered.getpixel((34+offset,28)) == (34,197,94)  # Neighbor stays green.
        assert rendered.getpixel((10+offset,34)) == (192,38,255)
        assert rendered.getpixel((11+offset,35)) == (192,38,255)
    assert [item.model_dump() for item in detections] == before


def test_debug_detection_does_not_initialize_text_services_and_is_not_submission(tmp_path, monkeypatch):
    image = tmp_path / "test_001.jpg"
    Image.new("RGB", (16, 16), "white").save(image)
    item = SubmissionImage(key="test/EO/image/test_001.jpg", path=image, modality="EO")
    monkeypatch.setattr(pipeline, "discover_test_images", lambda *_args: [item])

    class Detector:
        model_description = "stub"

        def __init__(self, settings):
            pass

        def detect(self, path, modality):
            return [Detection(label="crack", points=[(1, 1), (10, 1), (10, 10)])]

    def forbidden(*args, **kwargs):
        raise AssertionError("debug detection must not initialize text services")

    monkeypatch.setattr(pipeline, "detector_factory_for", lambda _s, _d=(Detector): (_d, {}))
    monkeypatch.setattr(pipeline, "create_vlm", forbidden)
    monkeypatch.setattr(pipeline, "RagRepository", forbidden)
    monkeypatch.setattr(pipeline, "ImageEmbedder", forbidden)
    checked = []
    from inference.submission import validate_with_official_checker

    checker = pipeline.OFFICIAL_CHECKER

    def validate(path, ids, checker_path):
        assert checker_path == checker
        checked.append(path)
        validate_with_official_checker(path, ids, checker_path)

    monkeypatch.setattr(pipeline, "validate_with_official_checker", validate)
    settings = SimpleNamespace(reason_source="detection_only")
    out = tmp_path / "debug_detection_case"
    pipeline.build_predictions(tmp_path, out, settings, None, checker, 0)
    payload = json.loads((out / "detection_debug.json").read_text(encoding="utf-8"))
    assert payload[item.key][0]["reason"] == "偵錯模式：未產生原因，請勿提交。"
    assert checked and json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))["settings"]["reason_source"] == "detection_only"
    assert not (out / "submission.json").exists()
    assert (out / "detections.progress.jsonl").is_file()
    with pytest.raises(ValueError, match="debug_detection_"):
        pipeline.build_predictions(tmp_path, tmp_path / "submission_accidental", settings, None, tmp_path / "checker.py", 0)
    with pytest.raises(ValueError, match="changed"):
        pipeline.build_predictions(tmp_path, out, SimpleNamespace(reason_source="vlm"), None, tmp_path / "checker.py", 0)


def test_hotspot_debug_saves_ir_frames_and_skips_empty_frames(tmp_path, monkeypatch):
    items = []
    for key, modality, name in [
        ("test/IR/image/ir_a.jpg", "IR", "ir_a.jpg"),
        ("test/EO/image/eo.jpg", "EO", "eo.jpg"),
        ("test/IR/image/ir_b.jpg", "IR", "ir_b.jpg"),
    ]:
        path = tmp_path / name
        Image.new("RGB", (64, 64), (200, 40, 10) if name == "ir_a.jpg" else "white").save(path)
        items.append(SubmissionImage(key=key, path=path, modality=modality))
    monkeypatch.setattr(pipeline, "discover_test_images", lambda *_args: items)

    class Detector:
        model_description = "stub"

        def __init__(self, settings):
            pass

        def detect(self, path, modality):
            if path.name == "ir_a.jpg":
                return [
                    Detection(label="solar_panel", points=[(2, 2), (50, 2), (50, 50)]),
                    Detection(label="hotspot", points=[(10, 10), (14, 10), (14, 14)]),
                    Detection(label="hotspot", points=[(30, 30), (35, 30), (35, 35)]),
                ]
            if path.name == "ir_b.jpg":
                return [Detection(label="hotspot", points=[(20, 20), (24, 20), (24, 24)])]
            return []

    monkeypatch.setattr(pipeline, "detector_factory_for", lambda _s, _d=(Detector): (_d, {}))
    monkeypatch.setattr(pipeline, "create_vlm", lambda *_args: None)
    monkeypatch.setattr(pipeline, "RagRepository", lambda *_args: None)
    monkeypatch.setattr(pipeline, "ImageEmbedder", lambda *_args: None)
    monkeypatch.setattr(pipeline, "validate_with_official_checker", lambda *_args: None)
    out = tmp_path / "debug_detection_hotspots"
    pipeline.build_predictions(
        tmp_path, out, SimpleNamespace(reason_source="detection_only"), None,
        tmp_path / "checker.py", 0, save_hotspot_debug=True, debug_gray_compare=True,
    )
    debug = out / "debug" / "hotspots"
    full = debug / "full"
    crops = debug / "crops"
    metadata = debug / "metadata"
    assert (full / "0001_IR_ir_a.jpg.jpg").exists()
    assert (full / "0003_IR_ir_b.jpg.jpg").exists()
    with Image.open(full / "0001_IR_ir_a.jpg.jpg") as rendered:
        assert rendered.size == (128, 88)
    with Image.open(full / "0003_IR_ir_b.jpg.jpg") as rendered:
        assert rendered.size == (64, 64)
    assert (crops / "0001_IR_ir_a_hotspot_01.jpg").exists()
    assert (crops / "0001_IR_ir_a_hotspot_02.jpg").exists()
    assert (crops / "0003_IR_ir_b_hotspot_01.jpg").exists()
    records = json.loads((metadata / "0001_IR_ir_a.jpg.json").read_text(encoding="utf-8"))
    assert [record["test_image_key"] for record in records] == [items[0].key] * 2
    assert [record["points"] for record in records] == [
        [[10.0, 10.0], [14.0, 10.0], [14.0, 14.0]],
        [[30.0, 30.0], [35.0, 30.0], [35.0, 35.0]],
    ]
    assert len(list(full.glob("*.jpg"))) == 2
    assert len(list(crops.glob("*.jpg"))) == 3
    assert len(list(metadata.glob("*.json"))) == 2


def test_hotspot_debug_flag_off_writes_no_hotspot_artifacts(tmp_path, monkeypatch):
    image = tmp_path / "ir.jpg"
    Image.new("RGB", (32, 32), "white").save(image)
    item = SubmissionImage(key="test/IR/image/ir.jpg", path=image, modality="IR")
    monkeypatch.setattr(pipeline, "discover_test_images", lambda *_args: [item])

    class Detector:
        model_description = "stub"

        def __init__(self, settings):
            pass

        def detect(self, path, modality):
            return [Detection(label="hotspot", points=[(10, 10), (14, 10), (14, 14)])]

    monkeypatch.setattr(pipeline, "detector_factory_for", lambda _s, _d=(Detector): (_d, {}))
    monkeypatch.setattr(pipeline, "create_vlm", lambda *_args: None)
    monkeypatch.setattr(pipeline, "RagRepository", lambda *_args: None)
    monkeypatch.setattr(pipeline, "ImageEmbedder", lambda *_args: None)
    monkeypatch.setattr(pipeline, "validate_with_official_checker", lambda *_args: None)
    out = tmp_path / "debug_detection_flag_off"
    pipeline.build_predictions(
        tmp_path, out, SimpleNamespace(reason_source="detection_only"), None,
        tmp_path / "checker.py", 0,
    )
    assert not (out / "debug" / "hotspots").exists()

