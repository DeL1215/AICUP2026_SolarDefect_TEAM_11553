import json
from pathlib import Path

import pytest
from PIL import Image
from unittest.mock import patch

import training.official_data as dataset_helpers

from training.panel.build_base import prepare_panel_dataset


def _write_frame(root: Path, modality: str, sample_id: str, offset: int) -> bytes:
	image_dir = root / modality / "image"
	label_dir = root / modality / "label"
	image_dir.mkdir(parents=True, exist_ok=True)
	label_dir.mkdir(parents=True, exist_ok=True)
	image_path = image_dir / f"{sample_id}.png"
	image = Image.new("RGB", (32, 24), "black")
	for x in range(offset, offset + 4):
		for y in range(5, 9):
			image.putpixel((x, y), (255, 255, 255))
	image.save(image_path)
	payload = {
		"imagePath": image_path.name,
		"imageWidth": 32,
		"imageHeight": 24,
		"shapes": [
			{"label": "solar_panel", "shape_type": "polygon", "points": [[2, 3], [12, 3], [12, 13]]},
			{"label": "crack" if modality == "EO" else "hotspot", "shape_type": "polygon", "points": [[14, 4], [24, 4], [24, 14]]},
		],
	}
	(root / modality / "label" / f"{sample_id}.json").write_text(json.dumps(payload), encoding="utf-8")
	return image_path.read_bytes()


def test_difference_hash_uses_resized_grayscale_pixels(tmp_path: Path) -> None:
    image_path = tmp_path / "hash.png"
    image = Image.new("L", (9, 8))
    for y in range(8):
        for x in range(9):
            image.putpixel((x, y), 255 if x < 4 else 0)
    image.save(image_path)

    expected = sum(1 << (row * 8 + column) for row in range(8) for column in range(8) if column == 3)
    assert dataset_helpers._difference_hash(image_path) == expected


def test_builds_paired_full_frame_dataset_and_remaps_classes(tmp_path: Path) -> None:
	source, output = tmp_path / "source", tmp_path / "panel_datasets"
	original = {}
	for index in range(8):
		sample_id = f"frame_{index}"
		for modality in ("EO", "IR"):
			original[(modality, sample_id)] = _write_frame(source, modality, sample_id, index * 4)

	def distinct_hash(path: Path) -> int:
		return int(path.stem.rsplit("_", 1)[1]) + (64 if "IR" in path.parts else 0)

	with patch.object(dataset_helpers, "_difference_hash", side_effect=distinct_hash):
		prepare_panel_dataset(source, output, train_ratio=0.75, seed=9, max_hamming_distance=0)

	manifest = (output / "split_manifest.csv").read_text(encoding="utf-8-sig")
	assert manifest.count("\n") == 9
	for modality, dataset in (("EO", "eo_panel"), ("IR", "ir_panel")):
		for sample_id in (f"frame_{index}" for index in range(8)):
			split = "train" if f"{sample_id},train," in manifest else "val"
			image = output / dataset / "images" / split / f"{sample_id}.png"
			label = output / dataset / "labels" / split / f"{sample_id}.txt"
			assert image.read_bytes() == original[(modality, sample_id)]
			rows = label.read_text(encoding="utf-8").splitlines()
			assert len(rows) == 2
			assert all(row.startswith("0 ") for row in rows)
			assert rows[0] == "0 0.06250000 0.12500000 0.37500000 0.12500000 0.37500000 0.54166667"
	assert "0: solar_panel" in (output / "eo_panel" / "dataset.yaml").read_text(encoding="utf-8")
	with pytest.raises(FileExistsError):
		prepare_panel_dataset(source, output)
