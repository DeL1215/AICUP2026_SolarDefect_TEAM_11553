"""Official labels -> YOLO Panel datasets (training/datasets/panel_datasets), split by near-duplicate groups.

Also reads those YOLO polygon labels for build_eo / build_ir.
"""
from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np

from training.official_data import (
    _minimum_cross_split_distance,
    _write_dataset_yaml,
    build_visual_groups,
    create_split,
    load_samples,
)
from training.common import DATASETS, SOURCE_ROOT as DEFAULT_SOURCE_ROOT

DEFAULT_OUTPUT_ROOT = DATASETS / "panel_datasets"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _polygons(label: Path) -> list[np.ndarray]:
    result = []
    for line_no, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split()
        if len(fields) < 7 or (len(fields) - 1) % 2 or fields[0] != "0":
            raise ValueError(f"Invalid segmentation label {label}:{line_no}")
        values = np.asarray([float(value) for value in fields[1:]], dtype=np.float64)
        if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError(f"Invalid normalized coordinates {label}:{line_no}")
        result.append(values.reshape(-1, 2))
    return result


def _write_panel_datasets(samples, split, id_to_group, candidates, output_root: Path) -> None:
    for modality, dataset_name in (("EO", "eo_panel"), ("IR", "ir_panel")):
        dataset_root = output_root / dataset_name
        for subset in ("train", "val"):
            (dataset_root / "images" / subset).mkdir(parents=True)
            (dataset_root / "labels" / subset).mkdir(parents=True)
        _write_dataset_yaml(dataset_root / "dataset.yaml", dataset_root, ("solar_panel",))
        for sample_id, sample in samples[modality].items():
            subset = split[sample_id]
            shutil.copyfile(sample.image_path, dataset_root / "images" / subset / sample.image_path.name)
            lines = []
            for shape in sample.shapes:
                coordinates = " ".join(
                    f"{x / sample.width:.8f} {y / sample.height:.8f}"
                    for x, y in shape.points
                )
                lines.append(f"0 {coordinates}")
            (dataset_root / "labels" / subset / f"{sample_id}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
            )

    with (output_root / "split_manifest.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(("sample_id", "split", "visual_group"))
        for sample_id in sorted(split):
            writer.writerow((sample_id, split[sample_id], id_to_group[sample_id]))
    with (output_root / "visual_duplicate_candidates.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(("modality", "hamming_distance", "visual_group", "left_id", "right_id"))
        for modality, distance, left_id, right_id in candidates:
            writer.writerow((modality, distance, id_to_group[left_id], left_id, right_id))


def prepare_panel_dataset(
    source_root: Path = DEFAULT_SOURCE_ROOT,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    train_ratio: float = 0.8,
    seed: int = 42,
    max_hamming_distance: int = 2,
    validate_only: bool = False,
) -> None:
    source_root, output_root = source_root.resolve(), output_root.resolve()
    if source_root == output_root or source_root in output_root.parents or output_root in source_root.parents:
        raise ValueError("source and output roots cannot overlap")
    if not validate_only and output_root.exists():
        raise FileExistsError(f"output already exists: {output_root}")
    samples = load_samples(source_root)
    folded_ids = [sample_id.casefold() for sample_id in samples["EO"]]
    if len(folded_ids) != len(set(folded_ids)):
        raise ValueError("sample IDs collide when case is ignored")
    id_to_group, candidates = build_visual_groups(samples, max_hamming_distance)
    split = create_split(samples, id_to_group, train_ratio, seed)
    distances = _minimum_cross_split_distance(samples, split)
    if any(distance <= max_hamming_distance for distance in distances.values()):
        raise RuntimeError("near-duplicate images cross train/val split")
    print(f"Paired frames: {len(split)}; visual groups: {len(set(id_to_group.values()))}; duplicate candidates: {len(candidates)}")
    for subset in ("train", "val"):
        ids = [sample_id for sample_id, value in split.items() if value == subset]
        print(f"{subset}: {len(ids)} paired frames; EO polygons: {sum(len(samples['EO'][item].shapes) for item in ids)}; IR polygons: {sum(len(samples['IR'][item].shapes) for item in ids)}")
    print("Pure-negative full frames: none fabricated; source includes no explicit negative-frame additions.")
    if validate_only:
        print("Validation only; no files written.")
        return
    output_root.mkdir(parents=True, exist_ok=False)
    try:
        _write_panel_datasets(samples, split, id_to_group, candidates, output_root)
    except Exception:
        if output_root.exists():
            shutil.rmtree(output_root)
        raise
    print(f"Panel datasets created: {output_root}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build full-image EO/IR solar-panel segmentation datasets.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-hamming-distance", type=int, default=2)
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prepare_panel_dataset(args.source, args.output, args.train_ratio, args.seed, args.max_hamming_distance, args.validate_only)


if __name__ == "__main__":
    main()
