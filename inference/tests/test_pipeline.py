from __future__ import annotations

from datetime import datetime
from pathlib import Path
import json

import pytest
from PIL import Image
from pydantic import ValidationError

from inference.config import Settings
from inference.detectors.yolo import (
    _deduplicate_detections,
    _is_simple_polygon,
    _limit_polygon,
    _map_polygon_to_source,
    _polygon_from_mask,
)
from inference.pipeline import (
    _write_debug_image,
    build_predictions,
    next_output_directory,
    parse_args,
)
from inference.submission import Detection, ReasonOutput
from inference.submission import (
    append_progress,
    load_progress,
    progress_path_for,
    validate_with_official_checker,
    write_submission,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_map_polygon_to_source_restores_crop_offset() -> None:
    points = _map_polygon_to_source([[1.25, 2.5], [5.0, 2.5], [5.0, 8.0]], 100, 50)

    assert points == [[101.25, 52.5], [105.0, 52.5], [105.0, 58.0]]


def test_polygon_from_mask_keeps_largest_four_connected_component() -> None:
    import numpy as np

    mask = np.zeros((24, 24), dtype=np.uint8)
    mask[2:12, 2:12] = 1
    mask[12:16, 12:16] = 1  # Only diagonally touches the larger component.

    points = _polygon_from_mask(mask, (24, 24))

    assert len(points) >= 4
    assert _is_simple_polygon(points)
    assert max(point[0] for point in points) <= 11.5
    assert max(point[1] for point in points) <= 11.5


def test_limit_polygon_preserves_validity_under_vertex_limit() -> None:
    import math

    points = [
        [100.0 + 80.0 * math.cos(index * math.tau / 360),
         100.0 + 80.0 * math.sin(index * math.tau / 360)]
        for index in range(360)
    ]

    limited = _limit_polygon(points)

    assert 3 <= len(limited) <= 100
    assert _is_simple_polygon(limited)


def test_deduplicate_detections_keeps_highest_scored_overlap() -> None:
    high = Detection(
        label="solar_panel",
        points=[(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)],
    )
    duplicate = Detection(
        label="solar_panel",
        points=[(1.0, 1.0), (21.0, 1.0), (21.0, 21.0), (1.0, 21.0)],
    )
    separate = Detection(
        label="solar_panel",
        points=[(30.0, 0.0), (50.0, 0.0), (50.0, 20.0), (30.0, 20.0)],
    )

    selected = _deduplicate_detections(
        [(0.4, duplicate), (0.9, high), (0.8, separate)],
        iou_threshold=0.7,
    )

    assert selected == [high, separate]


def test_next_output_directory_uses_timestamp(tmp_path) -> None:
    now = datetime(2026, 10, 8, 12, 34, 56)

    result = next_output_directory(tmp_path, now)

    assert result == tmp_path / "submission_20261008_123456"


def test_next_output_directory_does_not_overwrite_existing_directory(tmp_path) -> None:
    now = datetime(2026, 10, 8, 12, 34, 56)
    (tmp_path / "submission_20261008_123456").mkdir()

    result = next_output_directory(tmp_path, now)

    assert result == tmp_path / "submission_20261008_123456_02"


def test_parse_args_defaults_debug_every_to_50(monkeypatch) -> None:
    monkeypatch.setattr("inference.pipeline.load_dotenv", lambda: None)
    monkeypatch.delenv("DEBUG_EVERY", raising=False)
    monkeypatch.setattr("sys.argv", ["run_pipeline.py"])

    assert parse_args().debug_every == 50


def test_parse_args_reads_debug_every_from_env(monkeypatch) -> None:
    monkeypatch.setenv("DEBUG_EVERY", "7")
    monkeypatch.setattr("sys.argv", ["run_pipeline.py"])

    assert parse_args().debug_every == 7


def test_parse_args_cli_debug_every_overrides_env(monkeypatch) -> None:
    monkeypatch.setenv("DEBUG_EVERY", "invalid")
    monkeypatch.setattr("sys.argv", ["run_pipeline.py", "--debug-every", "3"])

    assert parse_args().debug_every == 3


def test_main_rejects_negative_debug_every(monkeypatch) -> None:
    from inference.pipeline import main

    monkeypatch.setenv("DEBUG_EVERY", "-1")
    monkeypatch.setattr("sys.argv", ["run_pipeline.py"])

    with pytest.raises(ValueError, match="--debug-every 不可小於 0"):
        main()


def test_write_debug_image_creates_parent_and_draws_detection_types(tmp_path) -> None:
    source = tmp_path / "source.png"
    output = tmp_path / "run" / "debug" / "0001_EO_source.png"
    Image.new("RGB", (20, 20), "white").save(source)

    _write_debug_image(
        source,
        [
            Detection(
                label="solar_panel",
                points=[(1.0, 1.0), (18.0, 1.0), (18.0, 18.0), (1.0, 18.0)],
            ),
            Detection(
                label="crack",
                points=[(3.0, 5.0), (7.0, 5.0), (7.0, 9.0)],
            ),
            Detection(
                label="hotspot",
                points=[(11.0, 5.0), (15.0, 5.0), (15.0, 9.0)],
            ),
        ],
        output,
    )

    assert output.is_file()
    with Image.open(output) as image:
        assert image.size == (20, 20)
        # Anomalies are drawn purple; the panel that owns them is not outlined.
        assert image.getpixel((1, 10)) == (255, 255, 255)
        assert image.getpixel((3, 7)) == (192, 38, 255)
        assert image.getpixel((11, 7)) == (192, 38, 255)


def test_write_submission_creates_prediction_directory_atomically(tmp_path) -> None:
    output = tmp_path / "predictions" / "submission.json"
    submission = {
        "test/EO/image/test_001.jpg": [
            Detection(
                label="solar_panel",
                points=[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)],
            )
        ]
    }

    write_submission(output, submission)

    assert output.is_file()
    assert not output.with_suffix(".json.tmp").exists()
    assert '"solar_panel"' in output.read_text(encoding="utf-8")


def test_write_submission_requires_reason_for_anomaly(tmp_path) -> None:
    output = tmp_path / "submission.json"
    submission = {
        "test/EO/image/test_001.jpg": [
            Detection(
                label="crack",
                points=[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)],
            )
        ]
    }

    with pytest.raises(ValueError, match="缺少非空白 reason"):
        write_submission(output, submission)


def test_write_submission_rejects_self_intersection(tmp_path) -> None:
    output = tmp_path / "submission.json"
    submission = {
        "test/EO/image/test_001.jpg": [
            Detection(
                label="solar_panel",
                points=[(0.0, 0.0), (10.0, 10.0), (0.0, 10.0), (10.0, 0.0)],
            )
        ]
    }

    with pytest.raises(ValueError, match="polygon"):
        write_submission(output, submission)


def test_write_submission_rejects_wrong_modality_label(tmp_path) -> None:
    output = tmp_path / "submission.json"
    submission = {
        "test/IR/image/test_001.jpg": [
            Detection(
                label="crack",
                points=[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)],
                reason="裂損",
            )
        ]
    }

    with pytest.raises(ValueError, match="不可輸出 crack"):
        write_submission(output, submission)


def test_reason_output_rejects_whitespace() -> None:
    with pytest.raises(ValidationError):
        ReasonOutput(reason="   ")


def test_generated_submission_passes_official_checker(tmp_path, capsys) -> None:
    output = tmp_path / "submission.json"
    key = "test/IR/image/test_001.jpg"
    write_submission(
        output,
        {
            key: [
                Detection(
                    label="hotspot",
                    points=[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)],
                    reason="局部異常發熱。",
                )
            ]
        },
    )

    validate_with_official_checker(
        output,
        [key],
        PROJECT_ROOT / "aicup_data" / "author-kit_1012" / "make_submission.py",
    )
    assert capsys.readouterr().out == ""


def test_progress_round_trip(tmp_path) -> None:
    output = tmp_path / "submission_fixed.json"
    progress = progress_path_for(output)
    key = "test/EO/image/test_001.jpg"
    detections = [
        Detection(
            label="crack",
            points=[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)],
            reason="外力造成裂損。",
        )
    ]

    append_progress(progress, key, detections)
    restored = load_progress(progress, {key})

    assert progress == tmp_path / "submission_fixed.progress.jsonl"
    assert restored == {key: detections}


def _mock_pipeline_inputs(monkeypatch, tmp_path):
    import inference.pipeline as pipeline

    test_root = tmp_path / "test"
    keys = []
    for modality in ("EO", "IR"):
        image_dir = test_root / "test" / modality / "image"
        image_dir.mkdir(parents=True)
        for name in ("a.jpg", "b.jpg"):
            path = image_dir / name
            Image.new("RGB", (4, 4), "white").save(path)
            keys.append(path.relative_to(test_root).as_posix())

    class Detector:
        model_description = "mock"

        def detect(self, path, modality):
            return []

    monkeypatch.setattr(pipeline, "detector_factory_for", lambda _s, _d=(lambda settings: Detector()): (_d, {}))
    monkeypatch.setattr(pipeline, "create_vlm", lambda settings: object())
    monkeypatch.setattr(pipeline, "RagRepository", lambda *args: object())
    monkeypatch.setattr(pipeline, "ImageEmbedder", lambda device: object())
    settings = type("SettingsStub", (), {
        "rag_root": tmp_path / "rag",
        "rag_source_root": tmp_path / "rag-source",
        "rag_device": "cpu",
        "rag_top_k": 3,
        "reason_source": "vlm",
    })()
    return pipeline, test_root, keys, settings


def test_limited_pipeline_validates_selected_ids_and_commits_complete_output(monkeypatch, tmp_path):
    pipeline, test_root, keys, settings = _mock_pipeline_inputs(monkeypatch, tmp_path)
    checked = []
    monkeypatch.setattr(pipeline, "validate_with_official_checker", lambda path, ids, checker: checked.append((path, ids)))
    output_dir = tmp_path / "out"

    pipeline.build_predictions(test_root, output_dir, settings, 1, tmp_path / "checker.py", 0)

    output = output_dir / "partial_submission.json"
    assert output.is_file()
    assert len(json.loads(output.read_text(encoding="utf-8"))) == 2
    assert checked[0][1] == [keys[0], keys[2]]
    assert not output.with_suffix(".progress.jsonl").exists()
    assert not output_dir.joinpath("partial_submission.validation.json").exists()


def test_limited_pipeline_failure_keeps_progress_without_committing_partial_output(monkeypatch, tmp_path):
    pipeline, test_root, _, settings = _mock_pipeline_inputs(monkeypatch, tmp_path)
    monkeypatch.setattr(pipeline, "validate_with_official_checker", lambda *args: (_ for _ in ()).throw(ValueError("invalid")))
    output_dir = tmp_path / "out"

    with pytest.raises(ValueError, match="invalid"):
        pipeline.build_predictions(test_root, output_dir, settings, 1, tmp_path / "checker.py", 0)

    assert not (output_dir / "partial_submission.json").exists()
    assert (output_dir / "detections.progress.jsonl").is_file()
    assert (output_dir / "partial_submission.validation.json").is_file()


def test_limited_pipeline_resumes_after_detection_failure(monkeypatch, tmp_path):
    pipeline, test_root, keys, settings = _mock_pipeline_inputs(monkeypatch, tmp_path)
    failure_key = keys[2]
    calls = []

    class Detector:
        model_description = "mock"

        def detect(self, path, modality):
            key = path.relative_to(test_root).as_posix()
            calls.append(key)
            if key == failure_key and calls.count(key) == 1:
                raise RuntimeError("mock detect failure")
            return []

    monkeypatch.setattr(pipeline, "detector_factory_for", lambda _s, _d=(lambda settings: Detector()): (_d, {}))
    checked = []
    monkeypatch.setattr(
        pipeline,
        "validate_with_official_checker",
        lambda path, ids, checker: checked.append(ids),
    )
    output_dir = tmp_path / "resume"
    progress_path = output_dir / "detections.progress.jsonl"

    with pytest.raises(RuntimeError, match="mock detect failure"):
        pipeline.build_predictions(test_root, output_dir, settings, 1, tmp_path / "checker.py", 0)

    first_run_progress = load_progress(progress_path, set(keys))
    assert set(first_run_progress) == {keys[0]}
    assert not (output_dir / "partial_submission.json").exists()

    pipeline.build_predictions(test_root, output_dir, settings, 1, tmp_path / "checker.py", 0)

    assert calls.count(keys[0]) == 1
    assert set(json.loads((output_dir / "partial_submission.json").read_text(encoding="utf-8"))) == {keys[0], keys[2]}
    assert checked == [[keys[0], keys[2]]]
    assert progress_path.exists()


def test_pipeline_opens_images_for_vlm_only_when_anomalies_exist(monkeypatch, tmp_path):
    pipeline, test_root, _, settings = _mock_pipeline_inputs(monkeypatch, tmp_path)
    anomaly = Detection(
        label="crack",
        points=[(0.0, 0.0), (3.0, 0.0), (3.0, 3.0)],
    )

    class Detector:
        model_description = "mock"

        def detect(self, path, modality):
            return [anomaly] if path.name == "a.jpg" and modality == "EO" else []

    class Rag:
        def retrieve(self, *args):
            return []

    class Vlm:
        def analyze(self, *args):
            return "裂損。"

    monkeypatch.setattr(pipeline, "detector_factory_for", lambda _s, _d=(lambda settings: Detector()): (_d, {}))
    monkeypatch.setattr(pipeline, "create_vlm", lambda settings: Vlm())
    monkeypatch.setattr(pipeline, "RagRepository", lambda *args: Rag())
    original_open = pipeline.Image.open
    opened = []

    def counted_open(path, *args, **kwargs):
        opened.append(Path(path))
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(pipeline.Image, "open", counted_open)
    monkeypatch.setattr(pipeline, "validate_with_official_checker", lambda *args: None)

    pipeline.build_predictions(test_root, tmp_path / "out", settings, 1, tmp_path / "checker.py", 0)

    assert opened == [test_root / "test" / "EO" / "image" / "a.jpg"]
    assert anomaly.reason == "裂損。"


def test_full_pipeline_validates_all_test_ids(monkeypatch, tmp_path):
    pipeline, test_root, keys, settings = _mock_pipeline_inputs(monkeypatch, tmp_path)
    checked = []
    monkeypatch.setattr(
        pipeline,
        "validate_with_official_checker",
        lambda path, ids, checker: checked.append(ids),
    )

    pipeline.build_predictions(test_root, tmp_path / "full", settings, None, tmp_path / "checker.py", 0)

    assert checked == [keys]



def test_single_modality_pipeline_uses_named_output_and_only_selected_ids(monkeypatch, tmp_path):
    pipeline, test_root, keys, settings = _mock_pipeline_inputs(monkeypatch, tmp_path)
    checked = []
    calls = []
    
    class RecordingDetector:
        model_description = "mock"

        def detect(self, path, modality):
            calls.append(modality)
            return []

    monkeypatch.setattr(pipeline, "detector_factory_for", lambda _s, _d=(lambda settings: RecordingDetector()): (_d, {}))
    monkeypatch.setattr(pipeline, "validate_with_official_checker", lambda path, ids, checker: checked.append((path, ids)))
    output_dir = tmp_path / "ir-only"
    pipeline.build_predictions(test_root, output_dir, settings, None, tmp_path / "checker.py", 0, modality="IR")
    output = output_dir / "submission_IR.json"
    assert set(json.loads(output.read_text(encoding="utf-8"))) == set(keys[2:])
    assert set(calls) == {"IR"}
    assert checked[0][1] == keys[2:]
    assert checked[0][0].name == "submission_IR.validation.json"


def test_discover_selected_modality_does_not_require_other_directory(tmp_path):
    from inference.submission import discover_test_images
    image_dir = tmp_path / "test" / "IR" / "image"
    image_dir.mkdir(parents=True)
    Image.new("RGB", (2, 2)).save(image_dir / "one.jpg")
    assert [image.modality for image in discover_test_images(tmp_path, modality="IR")] == ["IR"]


def test_next_output_directory_collision_keeps_modality(tmp_path):
    from datetime import datetime
    pipeline = __import__("inference.pipeline", fromlist=["next_output_directory"])
    now = datetime(2026, 1, 2, 3, 4, 5)
    first = pipeline.next_output_directory(tmp_path, now, modality="IR")
    first.mkdir()
    second = pipeline.next_output_directory(tmp_path, now, modality="IR")
    assert first.name == "submission_IR_20260102_030405"
    assert second.name == "submission_IR_20260102_030405_02"


def test_both_output_directory_name_stays_unchanged(tmp_path):
    from datetime import datetime
    from inference.pipeline import next_output_directory
    assert next_output_directory(tmp_path, datetime(2026, 1, 2, 3, 4, 5)).name == "submission_20260102_030405"


def test_pipeline_rejects_bad_direct_modality_before_detector(monkeypatch, tmp_path):
    import inference.pipeline as pipeline

    monkeypatch.setattr(pipeline, "detector_factory_for", lambda _s, _d=(lambda *_: (_ for _ in ()).throw(AssertionError("detector initialized"))): (_d, {}))
    settings = type("SettingsStub", (), {"reason_source": "vlm"})()
    with pytest.raises(ValueError, match="modality must be"):
        pipeline.build_predictions(tmp_path, tmp_path / "out", settings, None, tmp_path / "checker.py", 0, modality="bad")


def test_completed_submission_rejects_limited_rerun_without_changes(monkeypatch, tmp_path):
    pipeline, test_root, _, settings = _mock_pipeline_inputs(monkeypatch, tmp_path)
    monkeypatch.setattr(pipeline, "validate_with_official_checker", lambda *args: None)
    output_dir = tmp_path / "completed"
    pipeline.build_predictions(test_root, output_dir, settings, None, tmp_path / "checker.py", 0)
    submission_path = output_dir / "submission.json"
    original = submission_path.read_bytes()

    with pytest.raises(ValueError, match="--output-dir"):
        pipeline.build_predictions(test_root, output_dir, settings, 1, tmp_path / "checker.py", 0)

    assert submission_path.read_bytes() == original


def test_unmarked_directory_with_submission_name_is_rejected_untouched(monkeypatch, tmp_path):
    pipeline, test_root, _, settings = _mock_pipeline_inputs(monkeypatch, tmp_path)
    output_dir = tmp_path / "legacy"
    output_dir.mkdir()
    old_submission = output_dir / "submission_IR.json"
    old_submission.write_text("old data", encoding="utf-8")
    before = {path.name: path.read_bytes() for path in output_dir.iterdir()}

    with pytest.raises(ValueError, match="--output-dir"):
        pipeline.build_predictions(test_root, output_dir, settings, 1, tmp_path / "checker.py", 0, modality="IR")

    assert {path.name: path.read_bytes() for path in output_dir.iterdir()} == before


def test_legacy_both_progress_is_rejected_without_manifest(monkeypatch, tmp_path):
    pipeline, test_root, keys, settings = _mock_pipeline_inputs(monkeypatch, tmp_path)
    output_dir = tmp_path / "legacy-progress"
    output_dir.mkdir()
    append_progress(output_dir / "submission.progress.jsonl", keys[0], [])
    before = {path.name: path.read_bytes() for path in output_dir.iterdir()}
    with pytest.raises(ValueError, match="Unversioned"):
        pipeline.build_predictions(test_root, output_dir, settings, None, tmp_path / "checker.py", 0)
    assert {path.name: path.read_bytes() for path in output_dir.iterdir()} == before


def test_detect_then_reason_reuses_detections_and_creates_no_vlm_for_empty_results(monkeypatch, tmp_path):
    pipeline, root, _, settings = _mock_pipeline_inputs(monkeypatch, tmp_path)
    output = tmp_path / "stages"
    monkeypatch.setattr(pipeline, "create_vlm", lambda *_: pytest.fail("unnecessary paid stage"))
    monkeypatch.setattr(pipeline, "validate_with_official_checker", lambda *_: None)
    pipeline.build_predictions(root, output, settings, None, tmp_path / "checker.py", 0, stage="detect")
    assert not (output / "submission.json").exists()
    monkeypatch.setattr(pipeline, "detector_factory_for", lambda _s, _d=(lambda *_: pytest.fail("detections repeated")): (_d, {}))
    pipeline.build_predictions(root, output, settings, None, tmp_path / "checker.py", 0, stage="reason")
    assert (output / "submission.json").is_file()


@pytest.mark.parametrize("changed", ["input", "settings", "weights", "prompt", "embedding"])
def test_resume_rejects_changed_inputs_before_models(monkeypatch, tmp_path, changed):
    pipeline, root, _, settings = _mock_pipeline_inputs(monkeypatch, tmp_path)
    settings.yolo_ir_hotspot_weights = tmp_path / "model.pt"
    settings.prompt_root = tmp_path / "prompts"
    settings.prompt_root.mkdir()
    prompt = settings.prompt_root / "hotspot.txt"
    prompt.write_text("first", encoding="utf-8")
    settings.rag_root.mkdir()
    embeddings = settings.rag_root / "embeddings.pt"
    embeddings.write_bytes(b"first")
    settings.yolo_ir_hotspot_weights.write_bytes(b"first")
    output = tmp_path / "stages"
    pipeline.build_predictions(root, output, settings, None, tmp_path / "checker.py", 0, stage="detect")
    if changed == "input":
        Image.new("RGB", (4, 4), "black").save(root / "test/EO/image/a.jpg")
    elif changed == "settings":
        settings.rag_top_k = 2
    else:
        path = {"weights": settings.yolo_ir_hotspot_weights, "prompt": prompt, "embedding": embeddings}[changed]
        path.write_bytes(b"second")
    before = {path.name: path.read_bytes() for path in output.iterdir()}
    monkeypatch.setattr(pipeline, "detector_factory_for", lambda _s, _d=(lambda *_: pytest.fail("model initialized")): (_d, {}))
    with pytest.raises(ValueError, match="changed"):
        pipeline.build_predictions(root, output, settings, None, tmp_path / "checker.py", 0, stage="reason")
    assert {path.name: path.read_bytes() for path in output.iterdir()} == before


def test_each_successful_reason_survives_later_failure(monkeypatch, tmp_path):
    pipeline, root, _, settings = _mock_pipeline_inputs(monkeypatch, tmp_path)
    calls = []
    class Detector:
        model_description = "mock"
        def detect(self, path, modality):
            return [Detection(label="crack", points=[(i, 0), (i + 1, 0), (i + 1, 1)])
                    for i in (0, 2)] if modality == "EO" and path.name == "a.jpg" else []
    class Vlm:
        def analyze(self, *args):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("second call failed")
            return "外力造成裂損。"
    class Rag:
        def retrieve(self, *args):
            return []
    monkeypatch.setattr(pipeline, "detector_factory_for", lambda _s, _d=(lambda *_: Detector()): (_d, {}))
    monkeypatch.setattr(pipeline, "create_vlm", lambda *_: Vlm())
    monkeypatch.setattr(pipeline, "RagRepository", lambda *_: Rag())
    monkeypatch.setattr(pipeline, "validate_with_official_checker", lambda *_: None)
    output = tmp_path / "resume"
    with pytest.raises(RuntimeError, match="second call"):
        pipeline.build_predictions(root, output, settings, None, tmp_path / "checker.py", 0)
    assert len((output / "reasons.progress.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    pipeline.build_predictions(root, output, settings, None, tmp_path / "checker.py", 0)
    assert len(calls) == 3  # the first successful request was not paid for twice


def test_object_budget_checked_before_vlm(monkeypatch, tmp_path):
    pipeline, root, _, settings = _mock_pipeline_inputs(monkeypatch, tmp_path)
    class Detector:
        model_description = "mock"
        def detect(self, *args):
            return [Detection(label="solar_panel", points=[(0, 0), (1, 1)])] * 501
    monkeypatch.setattr(pipeline, "detector_factory_for", lambda _s, _d=(lambda *_: Detector()): (_d, {}))
    monkeypatch.setattr(pipeline, "create_vlm", lambda *_: pytest.fail("paid before preflight"))
    with pytest.raises(ValueError, match="500"):
        pipeline.build_predictions(root, tmp_path / "out", settings, None, tmp_path / "checker.py", 0)


def test_empty_modality_is_rejected_before_models(monkeypatch, tmp_path):
    pipeline, root, _, settings = _mock_pipeline_inputs(monkeypatch, tmp_path)
    for path in (root / "test/IR/image").glob("*.jpg"):
        path.rename(path.with_suffix(".ignored"))
    monkeypatch.setattr(pipeline, "detector_factory_for", lambda _s, _d=(lambda *_: pytest.fail("model initialized")): (_d, {}))
    with pytest.raises(ValueError, match="No test images"):
        pipeline.build_predictions(root, tmp_path / "out", settings, None, tmp_path / "checker.py", 0)
