import json
from pathlib import Path
from unittest.mock import patch
import pytest
from PIL import Image
import training.official_data as prepare_dataset_module
from training.official_data import Sample, _write_dataset_yaml, build_visual_groups


def _sample(sample_id: str, modality: str) -> Sample:
    return Sample(
        sample_id=sample_id,
        modality=modality,
        image_path=Path(f"{modality}_{sample_id}.jpg"),
        label_path=Path(f"{modality}_{sample_id}.json"),
        width=1,
        height=1,
        shapes=(),
    )



def test_load_sample_rejects_non_finite_polygon_coordinates(tmp_path) -> None:
    image_path = tmp_path / "sample.jpg"
    label_path = tmp_path / "sample.json"
    Image.new("RGB", (10, 10)).save(image_path)
    label_path.write_text(
        json.dumps({
            "imageWidth": 10,
            "imageHeight": 10,
            "shapes": [{
                "label": "crack",
                "shape_type": "polygon",
                "points": [[1, 1], [2, 1], [float("nan"), 2]],
            }],
        }),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="有限數值"):
        prepare_dataset_module._load_sample("sample", "EO", image_path, label_path)



def test_near_duplicates_stay_in_one_visual_group() -> None:
    samples = {
        modality: {
            sample_id: _sample(sample_id, modality)
            for sample_id in ("a", "b", "c")
        }
        for modality in ("EO", "IR")
    }
    hashes = {
        Path("EO_a.jpg"): 0b0000,
        Path("EO_b.jpg"): 0b0011,
        Path("EO_c.jpg"): 0b1111,
        Path("IR_a.jpg"): 0b0000,
        Path("IR_b.jpg"): 0b1111,
        Path("IR_c.jpg"): 0b1100,
    }

    with patch("training.official_data._difference_hash", side_effect=hashes.__getitem__):
        groups, pairs = build_visual_groups(samples, max_hamming_distance=2)

    assert groups["a"] == groups["b"] == groups["c"]
    assert ("EO", 2, "a", "b") in pairs
    assert ("IR", 2, "b", "c") in pairs



def test_visual_group_threshold_is_validated() -> None:
    with pytest.raises(ValueError, match="0 與 64"):
        build_visual_groups({"EO": {}, "IR": {}}, max_hamming_distance=65)



def test_dataset_yaml_has_one_anomaly_class(tmp_path) -> None:
    yaml_path = tmp_path / "dataset.yaml"

    _write_dataset_yaml(yaml_path, tmp_path / "eo_crack", ("crack",))

    content = yaml_path.read_text(encoding="utf-8")
    assert "  0: crack\n" in content
