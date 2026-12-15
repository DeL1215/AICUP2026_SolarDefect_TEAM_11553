"""Keep original EO Train/Val and add bounded, complete-panel close-up views to Train."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from training.common import DATASETS
from training.panel.build_base import DEFAULT_OUTPUT_ROOT as DEFAULT_PANEL_DATASET_ROOT, IMAGE_SUFFIXES, _polygons

SCHEME = "eo_panel_large_finetune_v1"
RECIPE = {"imgsz": 1280, "maximum_extra_fraction": .25, "minimum_native_short_side": 120,
          "target_short_side": [200, 400], "maximum_upsample": 2,
          "maximum_views_per_source": 1, "maximum_views_per_group": 4, "seed": 42}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def crop_labels(polygons, width, height, window):
    """Clip visible instances once each; reject disconnected or degenerate fragments."""
    left, top, crop_w, crop_h = window
    labels = []
    for polygon in polygons:
        mask = np.zeros((crop_h, crop_w), np.uint8)
        points = np.rint(polygon * [width, height] - [left, top]).astype(np.int32)
        cv2.fillPoly(mask, [points], 1)
        if not mask.any():
            continue
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) != 1 or len(contours[0]) < 3 or cv2.contourArea(contours[0]) <= 0:
            return None
        coords = contours[0].reshape(-1, 2) / [crop_w, crop_h]
        labels.append("0 " + " ".join(f"{v:.8f}" for v in coords.reshape(-1)))
    return labels or None


def build(source: Path, output: Path, dry_run: bool = False) -> dict:
    source, output = source.resolve(), output.resolve()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Source and output must not overlap")
    with (source / "split_manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        split_rows = list(csv.DictReader(stream))
    split = {r["sample_id"]: r for r in split_rows}
    if len(split) != len(split_rows):
        raise ValueError("Duplicate source IDs in split manifest")
    groups = {}
    for row in split_rows:
        if row["split"] not in {"train", "val"}:
            raise ValueError("Only Train/Val sources are supported")
        previous = groups.setdefault(row["visual_group"], row["split"])
        if previous != row["split"]:
            raise ValueError("A source group crosses Train/Val")
    inventory, candidates, instances = [], [], Counter()
    rng = np.random.default_rng(RECIPE["seed"])
    for partition in ("train", "val"):
        directory = source / "eo_panel"
        images = sorted(p for p in (directory / "images" / partition).iterdir()
                        if p.suffix.lower() in IMAGE_SUFFIXES)
        expected = {sid for sid, row in split.items() if row["split"] == partition}
        if len(images) != len(expected) or {p.stem for p in images} != expected:
            raise ValueError(f"{partition}: images differ from fixed split")
        labels_dir = directory / "labels" / partition
        if {p.stem for p in labels_dir.glob("*.txt")} != expected:
            raise ValueError(f"{partition}: labels differ from fixed split")
        for image in images:
            label = labels_dir / f"{image.stem}.txt"
            polygons = _polygons(label)
            instances[partition] += len(polygons)
            with Image.open(image) as opened:
                width, height = opened.size
            for path in (image, label):
                inventory.append({"path": path.relative_to(source).as_posix(), "sha256": digest(path)})
            if partition != "train":
                continue
            eligible = []
            for index, polygon in enumerate(polygons):
                xy = polygon * [width, height]
                short = min(cv2.minAreaRect(xy.astype(np.float32))[1])
                if short < RECIPE["minimum_native_short_side"]:
                    continue
                target = rng.uniform(*RECIPE["target_short_side"])
                side = math.ceil(max(RECIPE["imgsz"] / RECIPE["maximum_upsample"],
                                     short * RECIPE["imgsz"] / target, np.ptp(xy, axis=0).max() * 1.2))
                crop_w, crop_h = min(side, width), min(side, height)
                actual = short * RECIPE["imgsz"] / max(crop_w, crop_h)
                if not 200 <= actual <= 400 or max(width, height) / max(crop_w, crop_h) < 1.25:
                    continue
                center = (xy.min(0) + xy.max(0)) / 2
                left = int(np.clip(round(center[0] - crop_w/2), 0, width - crop_w))
                top = int(np.clip(round(center[1] - crop_h/2), 0, height - crop_h))
                if (xy.min(0) < [left+2, top+2]).any() or (xy.max(0) > [left+crop_w-2, top+crop_h-2]).any():
                    continue
                eligible.append((short, index, [left, top, crop_w, crop_h], actual))
            for _, index, window, actual in sorted(eligible, reverse=True):
                rows = crop_labels(polygons, width, height, window)
                if rows:
                    candidates.append({"source": image.stem, "visual_group": split[image.stem]["visual_group"],
                                       "image": image.relative_to(source).as_posix(), "target_index": index,
                                       "window": window, "target_model_short_side": actual, "labels": rows})
                    break
    rng.shuffle(candidates)
    train_count = sum(r["split"] == "train" for r in split_rows)
    limit = int(train_count * RECIPE["maximum_extra_fraction"])
    selected, group_counts = [], Counter()
    for candidate in candidates:
        if len(selected) >= limit:
            break
        group = candidate["visual_group"]
        if group_counts[group] < RECIPE["maximum_views_per_group"]:
            selected.append(candidate)
            group_counts[group] += 1
    if not selected:
        raise ValueError("No eligible complete-panel close-ups; inspect source resolution and labels")
    names = [f"{r['source']}__large" for r in selected]
    if set(names) & split.keys():
        raise ValueError("Generated names collide with original source IDs")
    report = {"scheme": SCHEME, "source": str(source), "recipe": RECIPE, "builder_sha256": digest(Path(__file__)),
              "split_manifest_sha256": digest(source / "split_manifest.csv"), "source_inventory": inventory,
              "original_train": train_count, "original_val": len(split_rows)-train_count,
              "original_instances": dict(instances), "extra_instances": sum(len(r["labels"]) for r in selected),
              "eligible_sources": len(candidates), "extra_train": len(selected),
              "extra_exposure_fraction": len(selected)/(train_count+len(selected)), "views": selected}
    if dry_run:
        return report
    output.mkdir(parents=True, exist_ok=False)
    try:
        shutil.copytree(source / "eo_panel", output / "eo_panel",
                        ignore=shutil.ignore_patterns("*.cache", "*.npy"))
        shutil.copy2(source / "split_manifest.csv", output / "split_manifest.csv")
        if (digest(output / "split_manifest.csv") != report["split_manifest_sha256"]
                or any(digest(output / r["path"]) != r["sha256"] for r in inventory)):
            raise ValueError("Original dataset changed during the build")
        for name, view in zip(names, selected):
            left, top, crop_w, crop_h = view["window"]
            with Image.open(source / view["image"]) as image:
                image.convert("RGB").crop((left, top, left+crop_w, top+crop_h)).save(
                    output / "eo_panel/images/train" / f"{name}.png")
            (output / "eo_panel/labels/train" / f"{name}.txt").write_text(
                "\n".join(view["labels"])+"\n", encoding="utf-8")
        (output / "eo_panel/dataset.yaml").write_text(
            f"path: {(output/'eo_panel').as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: solar_panel\n", encoding="utf-8")
        report["output_inventory"] = [
            {"path": p.relative_to(output).as_posix(), "sha256": digest(p)}
            for p in sorted((output / "eo_panel").rglob("*")) if p.is_file()]
        (output / "generation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    except Exception:
        if output.is_dir() and not output.is_symlink() and output.resolve() == output:
            shutil.rmtree(output)
        raise
    return report


def validate(root: Path) -> dict:
    report = json.loads((root / "generation_report.json").read_text(encoding="utf-8"))
    if report.get("scheme") != SCHEME or report.get("recipe") != RECIPE:
        raise ValueError("Unexpected EO large-panel dataset recipe")
    if digest(root / "split_manifest.csv") != report["split_manifest_sha256"]:
        raise ValueError("EO fine-tuning split changed")
    expected = {r["path"] for r in report["output_inventory"]}
    actual = {p.relative_to(root).as_posix() for p in (root / "eo_panel").rglob("*")
              if p.is_file() and p.suffix not in {".cache", ".npy"}}
    if actual != expected or any(digest(root / r["path"]) != r["sha256"] for r in report["output_inventory"]):
        raise ValueError("EO fine-tuning images, labels or YAML changed")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_PANEL_DATASET_ROOT)
    parser.add_argument("--output-root", type=Path, default=DATASETS / "eo_panel_large_finetune")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    report = build(args.source_root, args.output_root, args.dry_run)
    print(json.dumps({k: report[k] for k in ("original_train", "original_val", "eligible_sources", "extra_train", "extra_exposure_fraction")}, indent=2))


if __name__ == "__main__":
    main()
