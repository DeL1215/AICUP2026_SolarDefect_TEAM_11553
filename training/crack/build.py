"""EO Crack dataset (training/datasets/datasets_gt_jitter_20261013): one crop per official board.

python -m training.crack.build [--output <dir>]

Restored from the builder that produced the deployed Crack data on 2026-10-13 (Git dcc5725:training/prepare_dataset.py),
keeping only the EO Crack part. Split: official_data near-duplicate groups (seed 42, 80/20, dHash <= 2).
Crop = board polygon bounds + 10% padding (at least 2 px), RGB JPEG q95.
Train: every crack board plus one fixed-seed jitter crop (scale 0.95-1.05, shift +-5% of the box; the virtual
polygon only moves the window, labels stay official); normal boards that show no crack, sampled 3x the crack crops.
Val: every board, no jitter. Partially visible neighbour cracks are clipped into the label; a crop whose target crack
is cut off is dropped.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from training.common import DATASETS, SOURCE_ROOT
from training.official_data import (
    Sample, Shape, _hotspot_scale, _minimum_cross_split_distance, _write_dataset_yaml, build_visual_groups,
    create_split, load_samples,
)

OUTPUT = DATASETS / 'datasets_gt_jitter_20261013'
SEED, TRAIN_RATIO, MAX_HAMMING, NORMAL_RATIO, PADDING = 42, 0.8, 2, 3.0, 0.10


def crop_bounds(shape: Shape, width: int, height: int, padding_ratio: float) -> tuple[int, int, int, int]:
    xs = [p[0] for p in shape.points]
    ys = [p[1] for p in shape.points]
    padding_x = max(2.0, (max(xs) - min(xs)) * padding_ratio)
    padding_y = max(2.0, (max(ys) - min(ys)) * padding_ratio)
    left, top = max(0, math.floor(min(xs) - padding_x)), max(0, math.floor(min(ys) - padding_y))
    right, bottom = min(width, math.ceil(max(xs) + padding_x)), min(height, math.ceil(max(ys) + padding_y))
    if right <= left or bottom <= top:
        raise ValueError('polygon 無法建立有效裁切範圍')
    return left, top, right, bottom


def yolo_line(shape: Shape, bounds: tuple[int, int, int, int]) -> str:
    left, top, right, bottom = bounds
    coordinates = []
    for x, y in shape.points:
        coordinates += [f'{min(max((x - left) / (right - left), 0.0), 1.0):.8f}',
                        f'{min(max((y - top) / (bottom - top), 0.0), 1.0):.8f}']
    return '0 ' + ' '.join(coordinates)


def overlaps(shape: Shape, bounds: tuple[int, int, int, int]) -> bool:
    left, top, right, bottom = bounds
    xs, ys = [x for x, _ in shape.points], [y for _, y in shape.points]
    if max(xs) <= left or min(xs) >= right or max(ys) <= top or min(ys) >= bottom:
        return False
    mask = Image.new('1', (right - left, bottom - top))
    ImageDraw.Draw(mask).polygon([(x - left, y - top) for x, y in shape.points], fill=1)
    return mask.getbbox() is not None


def clip_contours(shape: Shape, bounds: tuple[int, int, int, int]):
    """Visible part of a polygon inside the crop; None if a piece is degenerate."""
    left, top, right, bottom = bounds
    mask = np.zeros((bottom - top, right - left), dtype=np.uint8)
    cv2.fillPoly(mask, [np.rint([(x - left, y - top) for x, y in shape.points]).astype(np.int32)], 1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for contour in contours:
        if len(contour) < 3 or abs(cv2.contourArea(contour)) < 1.0:
            return None
        polygons.append([(float(p[0][0] + left), float(p[0][1] + top)) for p in contour])
    return polygons


def board_records(samples: dict[str, Sample], sample_ids: list[str]) -> list[tuple[Sample, int, Shape]]:
    """Crack boards first, then normal boards whose crop shows no crack."""
    cracks, normals = [], []
    for sample_id in sorted(sample_ids):
        sample = samples[sample_id]
        for index, shape in enumerate(sample.shapes):
            (cracks if shape.label == 'crack' else normals if shape.label == 'solar_panel' else []).append((sample, index, shape))
    normals = [r for r in normals if not any(
        crack_sample.sample_id == r[0].sample_id
        and overlaps(crack, crop_bounds(r[2], r[0].width, r[0].height, PADDING))
        for crack_sample, _, crack in cracks)]
    records = sorted(cracks + normals, key=lambda r: (r[0].sample_id, r[1]))
    return sorted(records, key=lambda r: (r[2].label == 'solar_panel', r[0].sample_id, r[1]))


def write_crops(samples: dict[str, Sample], split: dict[str, str], root: Path) -> list[list]:
    manifest = []
    for subset in ('train', 'val'):
        (root / 'images' / subset).mkdir(parents=True)
        (root / 'labels' / subset).mkdir(parents=True)
        records = board_records(samples, [s for s, part in split.items() if part == subset])
        crack_crops, selected_normals = 0, None
        for sample, index, shape in records:
            if shape.label == 'solar_panel' and subset == 'train':
                if selected_normals is None:  # all crack crops are written before the first normal
                    candidates = [r for r in records if r[2].label == 'solar_panel']
                    limit = min(len(candidates), math.ceil(crack_crops * NORMAL_RATIO))
                    selected_normals = {(r[0].sample_id, r[1]) for r in random.Random(SEED).sample(candidates, limit)}
                if (sample.sample_id, index) not in selected_normals:
                    continue
            variants = [('original', shape, crop_bounds(shape, sample.width, sample.height, PADDING))]
            if subset == 'train' and shape.label == 'crack':
                rng = random.Random(f'{SEED}:eo_crack:{sample.sample_id}:{index}')
                xs, ys = zip(*shape.points)
                cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
                scale = rng.uniform(0.95, 1.05)
                dx = rng.uniform(-0.05, 0.05) * (max(xs) - min(xs))
                dy = rng.uniform(-0.05, 0.05) * (max(ys) - min(ys))
                jitter = Shape(shape.label, tuple((cx + (x - cx) * scale + dx, cy + (y - cy) * scale + dy) for x, y in shape.points))
                variants.append(('jitter', jitter, crop_bounds(jitter, sample.width, sample.height, PADDING)))
            for variant, target, bounds in variants:
                if variant == 'jitter' and not all(bounds[0] <= x <= bounds[2] and bounds[1] <= y <= bounds[3] for x, y in target.points):
                    continue
                labels, invalid = [], False
                for other in sample.shapes:
                    if other.label != 'crack' or not overlaps(other, bounds):
                        continue
                    contained = all(bounds[0] <= x <= bounds[2] and bounds[1] <= y <= bounds[3] for x, y in other.points)
                    if other is shape and not contained:
                        invalid = True
                        break
                    if contained:
                        labels.append(other)
                        continue
                    contours = clip_contours(other, bounds)
                    if not contours:
                        invalid = True
                        break
                    labels.extend(Shape(other.label, tuple(c)) for c in contours)
                if invalid or (shape.label == 'crack') != bool(labels):
                    continue
                stem = f'{sample.sample_id}_{index:03d}' + ('_jitter' if variant == 'jitter' else '')
                image, label = root / 'images' / subset / f'{stem}.jpg', root / 'labels' / subset / f'{stem}.txt'
                with Image.open(sample.image_path) as source:
                    source.convert('RGB').crop(bounds).save(image, format='JPEG', quality=95, subsampling=0)
                lines = [yolo_line(item, bounds) for item in labels]
                label.write_text('\n'.join(lines) + ('\n' if lines else ''), encoding='utf-8')
                manifest.append(['eo_crack', subset, sample.sample_id, index, shape.label, *bounds, variant,
                                 image.relative_to(root.parent).as_posix(), label.relative_to(root.parent).as_posix()])
                crack_crops += shape.label == 'crack'
    return manifest


def write_csv(path: Path, header: list[str], rows) -> None:
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def build(output: Path = OUTPUT, source: Path = SOURCE_ROOT) -> None:
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f'輸出已存在：{output}')
    samples = load_samples(source.resolve())
    groups, candidates = build_visual_groups(samples, MAX_HAMMING)
    split = create_split(samples, groups, TRAIN_RATIO, SEED)
    if any(d <= MAX_HAMMING for d in _minimum_cross_split_distance(samples, split).values()):
        raise RuntimeError('近重複影像仍跨越 train/val，資料切分無效')
    try:
        root = output / 'eo_crack'
        manifest = write_crops(samples['EO'], split, root)
        _write_dataset_yaml(root / 'dataset.yaml', root, ('crack',))
        write_csv(output / 'crop_manifest.csv', ['dataset', 'split', 'sample_id', 'shape_index', 'label', 'left', 'top',
                                                 'right', 'bottom', 'origin', 'image_path', 'label_path'], manifest)
        write_csv(output / 'split_manifest.csv', ['sample_id', 'split', 'visual_group', 'eo_crack_instances',
                                                  'ir_hotspot_instances', 'ir_hotspot_scale'],
                  [[s, split[s], groups[s], samples['EO'][s].count('crack'), samples['IR'][s].count('hotspot'),
                    _hotspot_scale(samples['IR'][s])] for s in sorted(split)])
        write_csv(output / 'visual_duplicate_candidates.csv', ['modality', 'hamming_distance', 'visual_group', 'left_id', 'right_id'],
                  [[m, d, groups[a], a, b] for m, d, a, b in candidates])
    except BaseException:
        shutil.rmtree(output, ignore_errors=True)
        raise
    print(f'EO Crack dataset: {output} ({len(manifest)} crops)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    build(parser.parse_args().output)
