"""Shared YOLO segmentation trainer (official Ultralytics) for EO Crack and EO Panel.

Entries: python -m training.crack.train / python -m training.panel.train_eo
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from training.common import DATASETS, RUNS_ROOT as DEFAULT_RUNS_ROOT, SEG_WEIGHTS as DEFAULT_WEIGHTS, TAIPEI, Tee, next_run_name

NO_AUGMENTATION: dict[str, float] = {
    "hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0, "degrees": 0.0, "translate": 0.0, "scale": 0.0,
    "shear": 0.0, "perspective": 0.0, "flipud": 0.0, "fliplr": 0.0, "bgr": 0.0, "mosaic": 0.0,
    "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0, "erasing": 0.0,
}
EO_AUGMENTATION = {**NO_AUGMENTATION, "hsv_h": 0.005, "hsv_s": 0.10, "hsv_v": 0.10, "degrees": 3.0,
                   "translate": 0.04, "scale": 0.12, "fliplr": 0.5, "mosaic": 0.10}


@dataclass(frozen=True)
class TrainingSpec:
    name: str
    modality: str
    anomaly_label: str
    imgsz: int
    augmentation: dict[str, float]
    dataset_root: Path
    mask_ratio: int = 4
    panel: bool = False


TRAINING_SPECS: dict[str, TrainingSpec] = {
    "eo_crack": TrainingSpec("eo_crack", "EO", "crack", 640, EO_AUGMENTATION,
                             DATASETS / "datasets_gt_jitter_20261013"),
    "eo_panel": TrainingSpec("eo_panel", "EO", "solar_panel", 1280, EO_AUGMENTATION,
                             DATASETS / "eo_panel_large_finetune", mask_ratio=2, panel=True),
}


def get_augmentation(spec: TrainingSpec, profile: str) -> dict[str, float]:
    if profile == "large-panel" and spec.name == "eo_panel":
        return {**spec.augmentation, "mosaic": 0.0}
    if profile == "baseline":
        return dict(NO_AUGMENTATION)
    if profile == "augmented":
        return dict(spec.augmentation)
    raise ValueError(f"未知的訓練 profile：{profile}")


def _require_file(path: Path, description: str) -> Path:
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"找不到{description}：{resolved}")
    return resolved


def _parse_batch(value: str) -> int | float:
    number = float(value)
    return int(number) if number.is_integer() else number


def _parse_positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("必須是正整數") from error
    if number < 1:
        raise argparse.ArgumentTypeError("必須是正整數")
    return number


def _parse_warmup_bias_lr(value: str) -> float:
    try:
        number = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("warmup_bias_lr 必須是有限且大於等於 0 的數") from error
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("warmup_bias_lr 必須是有限且大於等於 0 的數")
    return number


def _parse_momentum(value: str) -> float:
    try:
        number = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("momentum 必須是有限數且介於 [0, 1)") from error
    if not math.isfinite(number) or not 0 <= number < 1:
        raise argparse.ArgumentTypeError("momentum 必須是有限數且介於 [0, 1)")
    return number


def _parse_cache(value: str) -> str | bool:
    normalized = value.strip().lower()
    if normalized in {"false", "none", "off", "0"}:
        return False
    if normalized in {"true", "ram", "1"}:
        return "ram"
    if normalized == "disk":
        return "disk"
    raise argparse.ArgumentTypeError("cache 必須是 false、ram 或 disk")


def _build_parser(spec: TrainingSpec) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=f"訓練裁切後的 {spec.anomaly_label} segmentation")
    profiles = ("baseline", "augmented", "large-panel") if spec.name == "eo_panel" else ("baseline", "augmented")
    parser.add_argument("--profile", choices=profiles, default="augmented")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--batch", type=_parse_batch, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache", type=_parse_cache, default=False)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dataset-root", type=Path, default=spec.dataset_root)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--finetune", action="store_true")
    parser.add_argument("--resume", type=Path, help="Resume an existing EO large-panel checkpoint with optimizer state")
    parser.add_argument("--optimizer", choices=("SGD", "AdamW", "MuSGD"))
    parser.add_argument("--lr0", type=float)
    parser.add_argument("--nbs", type=_parse_positive_int)
    parser.add_argument("--momentum", type=_parse_momentum)
    parser.add_argument("--warmup-bias-lr", type=_parse_warmup_bias_lr)
    parser.add_argument("--runs-root", type=Path)
    return parser


def _training_arguments(
    spec: TrainingSpec,
    args: argparse.Namespace,
    data_yaml: Path,
    run_name: str,
) -> dict[str, Any]:
    return {
        "data": str(data_yaml),
        "epochs": args.epochs,
        "patience": args.patience,
        "batch": args.batch,
        "imgsz": spec.imgsz,
        "mask_ratio": spec.mask_ratio,
        "device": args.device,
        "workers": args.workers,
        "project": str((args.runs_root or DEFAULT_RUNS_ROOT).resolve()),
        "name": run_name,
        "exist_ok": True,
        "pretrained": True,
        "optimizer": args.optimizer or "auto",
        "seed": args.seed,
        "deterministic": True,
        "single_cls": True,
        "cos_lr": True,
        "close_mosaic": 10 if args.profile == "augmented" and spec.augmentation["mosaic"] > 0 else 0,
        "amp": not args.no_amp,
        "cache": args.cache,
        "fraction": args.fraction,
        "val": True,
        "plots": True,
        "overlap_mask": True,
        **get_augmentation(spec, args.profile),
        **({"lr0": args.lr0} if args.lr0 is not None else {}),
        **({"nbs": args.nbs} if args.nbs is not None else {}),
        **({"momentum": args.momentum} if args.momentum is not None else {}),
        **({"warmup_bias_lr": args.warmup_bias_lr} if args.warmup_bias_lr is not None else {}),
    }


def _save_panel_threshold(model, run_dir, manifest, dataset_root):
    from training.panel.build_eo import validate
    best = Path(model.trainer.best).resolve()
    validate(dataset_root)
    metrics = model.trainer.validator.metrics.seg
    import numpy as np
    curves = [np.asarray(getattr(metrics, name)) for name in ("px", "p_curve", "r_curve", "f1_curve")]
    px, precision, recall, f1 = curves
    if (px.ndim != 1 or not len(px) or precision.shape != (1, len(px))
            or recall.shape != precision.shape or f1.shape != precision.shape
            or not all(np.isfinite(value).all() for value in curves) or f1.max() <= 0):
        raise RuntimeError("Best-checkpoint Val has no usable mask confidence curve; no threshold guessed")
    index = int(f1[0].argmax())
    threshold = {"confidence": float(px[index]), "precision": float(precision[0, index]),
                 "recall": float(recall[0, index]), "f1": float(f1[0, index]),
                 "weights_sha256": hashlib.sha256(best.read_bytes()).hexdigest(),
                 "method": "Ultralytics best-checkpoint Val mask IoU0.5 F1 confidence curve maximum",
                 "curve_points": len(px), "interpolated_curve": True,
                 "validation_scope": "original fixed full-image Val; no formal tiling/postprocessing",
                 "dataset_report_sha256": manifest["dataset_report_sha256"]}
    (run_dir / "best_threshold.json").write_text(json.dumps(threshold, indent=2)+"\n", encoding="utf-8")
    manifest.update(actual_batch=model.trainer.batch_size,
                    actual_optimizer=type(model.trainer.optimizer).__name__,
                    best_weights_sha256=threshold["weights_sha256"])
    (run_dir / "train_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")



def _resume_panel(model_name, args):
    """Resume the same EO run, including optimizer, EMA and early-stopping history."""
    if model_name != "eo_panel" or args.batch != 1:
        raise ValueError("EO memory recovery requires eo_panel --batch 1")
    checkpoint = _require_file(args.resume, "續訓checkpoint")
    run_dir = checkpoint.parent.parent
    manifest_path = run_dir / "train_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    from training.panel.build_eo import validate
    dataset_root = Path(manifest["arguments"]["data"]).parent.parent
    validate(dataset_root)
    if hashlib.sha256((dataset_root / "generation_report.json").read_bytes()).hexdigest() != manifest.get("dataset_report_sha256"):
        raise ValueError("EO resume dataset report changed")
    from ultralytics import YOLO
    model = YOLO(str(checkpoint))
    saved = model.ckpt
    saved_args = saved.get("train_args", {})
    if (saved.get("optimizer") is None or saved.get("epoch", -1) < 0
            or any(saved_args.get(k) != v for k, v in {"epochs": 150, "patience": 30, "nbs": 64,
                   "imgsz": 1280, "optimizer": "AdamW", "lr0": 1e-4}.items())):
        raise ValueError("Incomplete optimizer checkpoint or unexpected EO fine-tuning recipe")
    best = YOLO(str(run_dir / "weights/best.pt"))
    best_epoch = best.ckpt["epoch"] + 1
    del best
    recovery = {"checkpoint": str(checkpoint), "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                "completed_epochs": saved["epoch"] + 1, "batch": 1, "nbs": 64, "workers": args.workers,
                "cuda_memory_fraction": .9, "best_epoch": best_epoch,
                "trainer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "started_at": datetime.now(TAIPEI).isoformat()}
    if args.dry_run:
        print(json.dumps(recovery, indent=2))
        return 0
    import torch
    import os
    if torch.cuda.is_available() and args.device != "cpu":
        torch.cuda.set_per_process_memory_fraction(.9, int(args.device))
    manifest.setdefault("resume_history", []).append(recovery)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    counter = {"batch": 0}

    def status(trainer, phase="training", result="running"):
        record = {"model": "eo_panel", "status": result, "phase": phase, "pid": os.getpid(),
                  "epoch": getattr(trainer, "epoch", saved["epoch"] + 1) + 1,
                  "epochs": 150, "batch": counter["batch"],
                  "actual_batch": trainer.batch_size, "effective_batch": trainer.batch_size * trainer.accumulate,
                  "best_epoch": trainer.stopper.best_epoch, "updated_at": datetime.now(TAIPEI).isoformat(),
                  "cuda_peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0}
        temporary = run_dir / "status.json.tmp"
        temporary.write_text(json.dumps(record, indent=2)+"\n", encoding="utf-8")
        temporary.replace(run_dir / "status.json")

    def start(trainer):
        if trainer.batch_size != 1 or trainer.args.nbs != 64:
            raise RuntimeError("Resume did not preserve batch1/effective batch64")
        trainer.stopper.best_epoch = best_epoch
        trainer.stopper.best_fitness = saved["best_fitness"]
        status(trainer)

    def epoch_start(trainer):
        counter["batch"] = 0
        status(trainer)

    def batch_end(trainer):
        counter["batch"] += 1
        if counter["batch"] == 1 or counter["batch"] % 100 == 0:
            status(trainer)

    model.add_callback("on_train_start", start)
    model.add_callback("on_train_epoch_start", epoch_start)
    model.add_callback("on_train_batch_end", batch_end)
    with (run_dir / "train.log").open("a", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            model.train(resume=True, batch=1, workers=args.workers, device=args.device, save_dir=str(run_dir))
            _save_panel_threshold(model, run_dir, manifest, dataset_root)
            status(model.trainer, "ready_for_review", "complete")
    return 0


def train(model_name: str, argv: list[str] | None = None,
          callbacks: dict[str, list[Callable]] | None = None) -> int:
    spec = TRAINING_SPECS[model_name]
    args = _build_parser(spec).parse_args(argv)
    if args.resume is not None:
        return _resume_panel(model_name, args)
    if args.profile == "large-panel":
        if not args.finetune:
            raise ValueError("large-panel requires --finetune with existing EO Panel weights")
        args.runs_root = args.runs_root or DEFAULT_RUNS_ROOT
        args.optimizer = args.optimizer or "AdamW"
        args.lr0 = 1e-4 if args.lr0 is None else args.lr0
        args.nbs = 64 if args.nbs is None else args.nbs
        args.momentum = .9 if args.momentum is None else args.momentum
        args.warmup_bias_lr = 0.0 if args.warmup_bias_lr is None else args.warmup_bias_lr
    if args.finetune:
        if args.weights.resolve() == DEFAULT_WEIGHTS.resolve():
            raise ValueError("--finetune requires explicit non-base --weights")
        if args.runs_root is None:
            args.runs_root = DEFAULT_RUNS_ROOT.parent / "finetuning"
    else:
        args.runs_root = args.runs_root or DEFAULT_RUNS_ROOT
    if args.lr0 is not None and (not math.isfinite(args.lr0) or args.lr0 <= 0 or args.optimizer is None):
        raise ValueError("--lr0 must be positive and requires explicit --optimizer")
    if args.momentum is not None and args.optimizer is None:
        raise ValueError("--momentum requires explicit --optimizer")
    if args.epochs < 1 or args.patience < 0 or args.workers < 0:
        raise ValueError("epochs 必須大於 0；patience 與 workers 不可小於 0")
    if not 0.0 < args.fraction <= 1.0:
        raise ValueError("fraction 必須大於 0 且小於等於 1")

    selected_yaml = args.dataset_root / spec.name / "dataset.yaml"
    data_yaml = _require_file(selected_yaml, "資料集 dataset.yaml")
    if spec.panel:
        import yaml

        config = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
        names = config.get("names")
        valid_names = names == ["solar_panel"] or names == {0: "solar_panel"} or names == {"0": "solar_panel"}
        if not valid_names:
            raise ValueError(f"面板 dataset.yaml 必須設定 names: {{0: solar_panel}} 或 [solar_panel]：{data_yaml}")
        dataset_path = Path(config.get("path", data_yaml.parent))
        if not dataset_path.is_absolute():
            dataset_path = data_yaml.parent / dataset_path
        for split in ("train", "val"):
            value = config.get(split)
            image_dir = dataset_path / value if value else dataset_path / ""
            label_dir = image_dir.parent.parent / "labels" / image_dir.name
            if not value or not image_dir.is_dir() or not label_dir.is_dir():
                raise FileNotFoundError(f"面板資料缺少 {split} images/labels：{image_dir}、{label_dir}")
    weights = _require_file(args.weights, "初始 segmentation 權重")
    dataset_report = None
    if args.profile == "large-panel":
        from training.panel.build_eo import validate
        dataset_report = validate(args.dataset_root)
    run_name = next_run_name(args.runs_root, spec.name)
    run_dir = args.runs_root.resolve() / run_name
    training_args = _training_arguments(spec, args, data_yaml, run_name)
    summary = {
        "model": spec.name,
        "modality": spec.modality,
        "label": spec.anomaly_label,
        "weights": str(weights),
        "dataset": str(data_yaml),
        "output": str(run_dir),
    }
    if args.dry_run:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print(json.dumps(training_args, ensure_ascii=False, indent=2, default=str))
        print("Dry-run 完成，未建立輸出、未訓練、未覆寫正式權重。")
        return 0

    args.runs_root.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest = {"summary": summary, "arguments": training_args,
                "initial_weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
                "dataset_yaml_sha256": hashlib.sha256(data_yaml.read_bytes()).hexdigest(),
                "trainer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if dataset_report is not None:
        manifest.update(dataset_recipe=dataset_report["recipe"],
                        dataset_builder_sha256=dataset_report["builder_sha256"],
                                                dataset_report_sha256=hashlib.sha256((args.dataset_root / "generation_report.json").read_bytes()).hexdigest(),
                        checkpoint_selection="official Box+Mask AP; best.pt",
                        validation_limit="The same fixed Val is used for model and confidence selection; not a blind test")
    (run_dir / "train_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    log_path = run_dir / "train.log"
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            from ultralytics import YOLO

            model = YOLO(str(weights))
            for event, functions in (callbacks or {}).items():
                for function in functions:
                    model.add_callback(event, function)
            model.train(**training_args)
            best = Path(model.trainer.best).resolve()
            if not best.is_file():
                raise RuntimeError(f"訓練結束但找不到 best.pt：{best}")
            if dataset_report is not None:
                _save_panel_threshold(model, run_dir, manifest, args.dataset_root)
            run_weights_dir = run_dir.resolve() / "weights"
            last = run_weights_dir / "last.pt"
            if best != last and best.parent == run_weights_dir and last.is_file():
                last.unlink(missing_ok=True)
            print(f"訓練完成：{best}")
    return 0

