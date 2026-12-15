from pathlib import Path
from types import SimpleNamespace

import pytest

from inference.detectors import yolo
from inference.submission import Detection


def _panel_rectangle(left, top, right, bottom):
    return Detection(label="solar_panel", points=[(left, top), (right, top), (right, bottom), (left, bottom)])


def test_panel_containment_uses_masks_and_never_subtracts_partial_overlap():
    from inference.detectors.panel_cleanup import remove_contained
    _remove_contained = lambda panels: (lambda kept: (kept, len(panels) - len(kept)))(remove_contained(panels))

    outer = _panel_rectangle(0, 0, 100, 100)
    middle = _panel_rectangle(10, 10, 90, 90)
    inner = _panel_rectangle(20, 20, 40, 40)
    selected, removed = _remove_contained([inner, middle, outer])
    assert selected == [outer] and removed == 2
    triangle = Detection(label="solar_panel", points=[(0,0),(40,0),(0,40)])
    outside_triangle = _panel_rectangle(28, 28, 35, 35)
    selected, removed = _remove_contained([triangle, outside_triangle])
    assert selected == [triangle, outside_triangle] and removed == 0
    neighbor = _panel_rectangle(95, 20, 120, 60)
    before = [p.model_dump() for p in [outer, neighbor]]
    selected, removed = _remove_contained([outer, neighbor])
    assert removed == 0 and [p.model_dump() for p in selected] == before


def test_panel_cleanup_preserves_notched_geometry_without_regularization():
    from inference.detectors.panel_cleanup import remove_contained, remove_fragments

    panel = Detection(label="solar_panel", points=[(10,10),(110,10),(110,110),(10,110),
                                                  (10,75),(20,75),(20,45),(10,45)])
    original = panel.model_dump()
    selected = remove_contained(remove_fragments([panel], (200, 200), 200, "EO"))
    assert [item.model_dump() for item in selected] == [original]


def test_fragment_filter_requires_small_size_and_abnormal_ratio_or_shape():
    import cv2
    import numpy as np
    from inference.detectors.panel_cleanup import remove_fragments
    _remove_fragments = lambda panels, *a: (lambda kept: (kept, len(panels) - len(kept)))(remove_fragments(panels, *a))

    fragment = Detection(label="solar_panel", points=[(20,20),(30,20),(20,80)])
    regular_sliver = _panel_rectangle(20,20,30,80)
    square = _panel_rectangle(20,20,26,26)
    small_panel = _panel_rectangle(20,20,30,36)
    ordinary_triangle = Detection(label="solar_panel", points=[(20,20),(26,20),(20,28)])
    large = fragment.model_copy(update={"points": [(x*3,y*3) for x,y in fragment.points]})
    clipped = fragment.model_copy(update={"points": [(x-20,y) for x,y in fragment.points]})
    rotated = fragment.model_copy(update={"points": cv2.transform(
        np.asarray([fragment.points],dtype=np.float32),cv2.getRotationMatrix2D((50,50),35,1))[0].tolist()})
    panels = [fragment, regular_sliver, square, small_panel, ordinary_triangle, large, clipped, rotated]
    result, removed = _remove_fragments(panels, (400,400), 400, "EO")
    assert removed == 4
    assert result == [square, small_panel, large, clipped]
    scaled = [p.model_copy(update={"points": [(x*2,y*2) for x,y in p.points]}) for p in panels]
    result, removed = _remove_fragments(scaled, (800,800), 400, "EO")
    assert removed == 4 and len(result) == 4


def test_fragment_filter_uses_separate_eo_ir_ratio_limits():
    from inference.detectors.panel_cleanup import remove_fragments
    _remove_fragments = lambda panels, *a: (lambda kept: (kept, len(panels) - len(kept)))(remove_fragments(panels, *a))

    slender = [_panel_rectangle(20,20,30,55)]
    assert _remove_fragments(slender, (400,400), 400, "EO")[1] == 1
    assert _remove_fragments(slender, (400,400), 400, "IR")[1] == 0


def test_eo_panel_imgsz_env_controls_detector_spec(monkeypatch):
    from inference.config import Settings

    monkeypatch.setattr("inference.config.load_dotenv", lambda: None)
    monkeypatch.setenv("YOLO_EO_PANEL_WEIGHTS", "panel.pt")
    monkeypatch.setenv("YOLO_IR_PANEL_WEIGHTS", "ir_panel.pt")
    monkeypatch.setenv("YOLO_EO_CRACK_WEIGHTS", "crack.pt")
    monkeypatch.setenv("YOLO_IR_HOTSPOT_WEIGHTS", "hotspot.pt")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    monkeypatch.delenv("YOLO_EO_PANEL_IMGSZ", raising=False)
    monkeypatch.setenv("YOLO_IR_PANEL_IMGSZ", "640")
    settings = Settings.from_env()
    detector = yolo.YoloSegmentationDetector.__new__(yolo.YoloSegmentationDetector)
    detector.settings = settings
    detector._load_model = lambda _: object()
    detector._require_single_class = lambda *args: None
    detector.__init__(settings)
    assert detector.specs[0].panel_imgsz == 1024

    monkeypatch.setenv("YOLO_EO_PANEL_IMGSZ", "1280")
    settings = Settings.from_env()
    detector = yolo.YoloSegmentationDetector.__new__(yolo.YoloSegmentationDetector)
    detector._load_model = lambda _: object()
    detector._require_single_class = lambda *args: None
    detector.__init__(settings)
    assert detector.specs[0].panel_imgsz == 1280
    assert detector.specs[1].panel_imgsz == 640

    monkeypatch.setenv("YOLO_EO_PANEL_IMGSZ", "0")
    with pytest.raises(ValueError):
        Settings.from_env()


def test_detection_stage_settings_do_not_require_api_key(monkeypatch):
    from inference.config import Settings
    monkeypatch.setattr("inference.config.load_dotenv", lambda: None)
    for key in ("YOLO_EO_PANEL_WEIGHTS", "YOLO_IR_PANEL_WEIGHTS", "YOLO_EO_CRACK_WEIGHTS", "YOLO_IR_HOTSPOT_RUN_DIR"):
        monkeypatch.setenv(key, "weights.pt")
    monkeypatch.setattr("inference.config.with_hotspot_run", lambda settings, run: settings)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    settings = Settings.from_env(require_api_key=False)
    assert settings.api_key == ""
    assert settings.reason_source == "vlm"
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        Settings.from_env()


def test_cascade_deduplicates_anomalies_without_removing_panels(setup_detect, monkeypatch):
    detector, _ = setup_detect
    monkeypatch.setattr(yolo, "_map_polygon_to_source", lambda points, *_: points)
    detections = detector.detect(Path("eo.jpg"), "EO")
    assert len([d for d in detections if d.label == "solar_panel"]) == 9
    assert len([d for d in detections if d.label == "crack"]) == 1


def test_invalid_output_geometry_is_rejected(monkeypatch):
    from inference.config import Settings

    for name in ("YOLO_EO_PANEL_WEIGHTS", "YOLO_IR_PANEL_WEIGHTS", "YOLO_EO_CRACK_WEIGHTS", "YOLO_IR_HOTSPOT_RUN_DIR"):
        monkeypatch.setenv(name, "weights.pt")
    monkeypatch.setattr("inference.config.with_hotspot_run", lambda settings, run: settings)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    monkeypatch.setenv("YOLO_EO_CRACK_OUTPUT_GEOMETRY", "guess")
    with pytest.raises(ValueError, match="YOLO_EO_CRACK_OUTPUT_GEOMETRY"):
        Settings.from_env()


class FakeBoxes:
    def __init__(self, score):
        self.conf = SimpleNamespace(cpu=lambda: SimpleNamespace(tolist=lambda: [score]))

    def __len__(self):
        return 1


class FakePanelModel:
    def __init__(self):
        self.sources = []

    def predict(self, *, source, **kwargs):
        self.sources.append(source)
        return [SimpleNamespace(boxes=None, masks=None)]


class FakeModel:
    def __init__(self, mismatch_at=None, oom_sizes=()):
        self.calls = []
        self.mismatch_at = mismatch_at
        self.oom_sizes = list(oom_sizes)

    def predict(self, *, source, **kwargs):
        self.calls.append(source)
        if self.oom_sizes and len(source) == self.oom_sizes[0]:
            self.oom_sizes.pop(0)
            raise yolo.torch.cuda.OutOfMemoryError("mock CUDA OOM")
        count = len(source)
        if self.mismatch_at == len(self.calls):
            count -= 1
        return [
            SimpleNamespace(
                boxes=FakeBoxes(float(getattr(crop, "index", 0)) / 10),
                masks=SimpleNamespace(data=[object()], orig_shape=(1, 1)),
            )
            for crop in source[:count]
        ]


@pytest.fixture
def setup_detect(monkeypatch):
    detector = object.__new__(yolo.YoloSegmentationDetector)
    spec = yolo.CascadeSpec("eo", "EO", Path("panel"), Path("anomaly"), "crack", 1, 1, 0.1, 0.1)
    detector.specs = (spec,)
    detector.settings = SimpleNamespace(
        anomaly_crop_padding=0.1,
        yolo_iou=0.5,
        yolo_device="cpu",
    )
    detector._detect_panels = lambda *_: [
        Detection(
            label="solar_panel",
            points=[(float(i), 0.0), (float(i + 1), 0.0), (float(i), 1.0)],
        )
        for i in range(9)
    ]
    model = FakeModel()
    detector._models = {Path("anomaly").resolve(): model}

    class FakeCrop:
        def __init__(self, index):
            self.index = index

    class ImageContext:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def convert(self, mode):
            return self

    monkeypatch.setattr(yolo.Image, "open", lambda path: ImageContext())
    monkeypatch.setattr(
        yolo,
        "_crop_polygon",
        lambda image, points, padding: yolo.CropRegion(
            FakeCrop(int(points[0][0])), int(points[0][0]), 0
        ),
    )
    monkeypatch.setattr(yolo, "_polygon_from_mask", lambda *_: [[1.0, 1.0], [2.0, 1.0], [1.0, 2.0]])
    monkeypatch.setattr(
        yolo,
        "_map_polygon_to_source",
        lambda points, left, top: [[x + left, yy + top] for x, yy in points],
    )
    monkeypatch.setattr(yolo.torch.cuda, "empty_cache", lambda: None)
    return detector, model


def test_eo_keeps_path_and_rgb_pixels(setup_detect, monkeypatch):
    detector, _ = setup_detect
    source_image = yolo.Image.new("RGB", (2, 2), (240, 30, 90))
    monkeypatch.setattr(yolo.Image, "open", lambda path: source_image)
    paths = []
    panel = Detection(label="solar_panel", points=[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)])
    detector._detect_panels = lambda source, _spec: (paths.append(source) or [panel])
    crop_pixels = []

    class FakeCrop:
        index = 0

    monkeypatch.setattr(
        yolo,
        "_crop_polygon",
        lambda image, points, padding: (crop_pixels.append(image.getpixel((0, 0))) or yolo.CropRegion(FakeCrop(), 0, 0)),
    )
    detector.detect(Path("eo.jpg"), "EO")

    assert paths == [Path("eo.jpg")]
    assert crop_pixels == [(240, 30, 90)]


def test_detect_panels_passes_pil_and_path_sources_appropriately(setup_detect):
    detector, _ = setup_detect
    del detector._detect_panels
    spec = detector.specs[0]
    model = FakePanelModel()
    detector._models[spec.panel_weights.resolve()] = model
    ir_image = yolo.Image.new("RGB", (2, 2))

    assert detector._detect_panels(ir_image, spec) == []
    assert model.sources == [ir_image]

    assert detector._detect_panels(Path("eo.jpg"), spec) == []
    assert model.sources == [ir_image, "eo.jpg"]


def test_predict_panels_is_public_and_uses_mocked_model(monkeypatch):
    class Model:
        def predict(self, **kwargs):
            assert kwargs["source"] == "image.jpg"
            assert kwargs["device"] == "cpu"
            return [SimpleNamespace(
                boxes=FakeBoxes(0.9),
                masks=SimpleNamespace(data=[object()], orig_shape=(16, 16)),
            )]

    monkeypatch.setattr(yolo, "_polygon_from_mask", lambda *_: [[0, 0], [4, 0], [0, 4]])
    panels = yolo.predict_panels(Model(), Path("image.jpg"), imgsz=32, conf=0.2, iou=0.5, device="cpu")
    assert panels == [Detection(label="solar_panel", points=[[0, 0], [4, 0], [0, 4]])]


def test_panel_geometry_reuses_panel_and_mask_geometry_maps_local_mask(setup_detect):
    detector, _ = setup_detect
    panel = Detection(label="solar_panel", points=[(10.0, 10.0), (30.0, 10.0), (10.0, 30.0)])
    detector._detect_panels = lambda *_: [panel]
    detector._models[Path("anomaly").resolve()] = FakeModel()

    detector.specs = (yolo.CascadeSpec("eo", "EO", Path("panel"), Path("anomaly"), "crack", 1, 1, 0.1, 0.1, "mask"),)
    local = detector.detect(Path("image.jpg"), "EO")
    assert local[0] is panel
    assert local[1].label == "crack"
    assert local[1].points[0] == (11.0, 1.0)

    detector.specs = (yolo.CascadeSpec("eo", "EO", Path("panel"), Path("anomaly"), "crack", 1, 1, 0.1, 0.1, "panel"),)
    full = detector.detect(Path("image.jpg"), "EO")
    assert full[0] is panel
    assert full[1].points == panel.points


def test_detect_keeps_anomaly_for_each_panel_in_order(setup_detect):
    detector, model = setup_detect
    detector._detect_panels = lambda *_: [
        Detection(
            label="solar_panel",
            points=[(float(i), 0.0), (float(i + 1), 0.0), (float(i), 1.0)],
        )
        for i in range(3)
    ]
    detections = detector.detect(Path("image.jpg"), "EO")

    assert [len(call) for call in model.calls] == [3]
    assert len(detections) == 6
    assert [d.label for d in detections] == ["solar_panel"] * 3 + ["crack"] * 3
    assert [d.points[0][0] for d in detections] == [0, 1, 2, 1, 2, 3]


@pytest.mark.parametrize("modality", ["EO"])
@pytest.mark.parametrize("invalid_top, expected", [(True, "crack"), (False, "solar_panel")])
def test_detect_tries_lower_score_when_top_mask_invalid(setup_detect, monkeypatch, modality, invalid_top, expected):
    detector, model = setup_detect
    base = detector.specs[0]
    label = "hotspot" if modality == "IR" else "crack"
    if expected == "crack" and modality == "IR":
        expected = "hotspot"
    detector.specs = (yolo.CascadeSpec(modality.lower(), modality, base.panel_weights, base.anomaly_weights, label, 1, 1, 0.1, 0.1),)
    detector._detect_panels = lambda *_: [Detection(label="solar_panel", points=[(0, 0), (3, 0), (0, 3)])]
    if modality == "IR":
        monkeypatch.setattr(yolo.Image, "open", lambda path: yolo.Image.new("RGB", (2, 2)))
    class MultiBoxes:
        conf = SimpleNamespace(cpu=lambda: SimpleNamespace(tolist=lambda: [0.9, 0.7]))

        def __len__(self):
            return 2

    model.predict = lambda **kwargs: [SimpleNamespace(boxes=MultiBoxes(), masks=SimpleNamespace(data=[0, 1], orig_shape=(1, 1)))]
    polygons = {0: [], 1: [[1, 1], [2, 1], [1, 2]]}
    if not invalid_top:
        polygons[1] = []
    monkeypatch.setattr(yolo, "_polygon_from_mask", lambda mask, shape: polygons[mask])
    detections = detector.detect(Path("image.jpg"), modality)
    assert detections[0].label == "solar_panel"
    assert len(detections) == (2 if expected != "solar_panel" else 1)
    if expected != "solar_panel":
        assert detections[1].label == expected


def test_detect_raises_on_incomplete_batch(setup_detect):
    detector, model = setup_detect
    model.mismatch_at = 2

    with pytest.raises(RuntimeError):
        detector.detect(Path("image.jpg"), "EO")


def test_oom_halves_batch_and_continues_at_smaller_size(setup_detect):
    detector, model = setup_detect
    model.oom_sizes = [4, 2]

    detections = detector.detect(Path("image.jpg"), "EO")

    assert [len(call) for call in model.calls] == [4, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    assert len(detections) == 18
    assert [d.label for d in detections] == ["solar_panel"] * 9 + ["crack"] * 9


def test_single_crop_oom_is_propagated(setup_detect):
    detector, model = setup_detect
    detector._detect_panels = lambda *_: [
        Detection(label="solar_panel", points=[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)])
    ]
    model.oom_sizes = [1]

    with pytest.raises(yolo.torch.cuda.OutOfMemoryError, match="mock CUDA OOM"):
        detector.detect(Path("image.jpg"), "EO")
    assert [len(call) for call in model.calls] == [1]


def test_inference_env_rejects_stale_model_but_preserves_credentials(monkeypatch, tmp_path):
    from inference.config import validate_inference_env
    config = tmp_path / ".env"
    config.write_text("YOLO_IR_HOTSPOT_CONF=0.9433784484863281\nOPENROUTER_API_KEY=file-key\n", encoding="utf-8")
    monkeypatch.setenv("YOLO_IR_HOTSPOT_CONF", "0.6720133423805237")
    monkeypatch.setenv("OPENROUTER_API_KEY", "process-key")
    with pytest.raises(ValueError, match="YOLO_IR_HOTSPOT_CONF") as error:
        validate_inference_env(config)
    assert "key" not in str(error.value)
    monkeypatch.setenv("YOLO_IR_HOTSPOT_CONF", "0.9433784484863281")
    validate_inference_env(config)

