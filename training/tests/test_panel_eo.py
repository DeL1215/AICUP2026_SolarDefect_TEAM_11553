import csv
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from training.panel.build_eo import build, crop_labels, validate
from training.yolo_seg import train


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "source"
    rows = []
    for index in range(5):
        partition = "train" if index < 4 else "val"
        sid = f"sample_{index}"
        rows.append({"sample_id": sid, "split": partition, "visual_group": sid})
        images, labels = root / f"eo_panel/images/{partition}", root / f"eo_panel/labels/{partition}"
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (1600,900), (50,60,70)).save(images / f"{sid}.png")
        (labels / f"{sid}.txt").write_text("0 .25 .25 .375 .25 .375 .625 .25 .625\n", encoding="utf-8")
    with (root / "split_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("sample_id", "split", "visual_group"))
        writer.writeheader()
        writer.writerows(rows)
    (root / "eo_panel/dataset.yaml").write_text("names: [solar_panel]\n", encoding="utf-8")
    return root


def test_build_keeps_fixed_val_and_single_instance_provenance(source, tmp_path):
    output = tmp_path / "dataset"
    before = hashlib.sha256((source / "eo_panel/labels/val/sample_4.txt").read_bytes()).hexdigest()
    plan = build(source, output, dry_run=True)
    assert not output.exists() and plan["extra_train"] == 1
    report = build(source, output)
    assert report["views"] == plan["views"] and report["extra_exposure_fraction"] == .2
    assert report["views"][0]["source"] != "sample_4"
    assert len(report["views"][0]["labels"]) == 1
    assert 200 <= report["views"][0]["target_model_short_side"] <= 400
    assert hashlib.sha256((output / "eo_panel/labels/val/sample_4.txt").read_bytes()).hexdigest() == before
    assert len(list((output / "eo_panel/images/train").glob("*.png"))) == 5
    validate(output)
    (output / "eo_panel/labels/train/sample_0.txt").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        validate(output)
    with pytest.raises(FileExistsError):
        build(source, output)


def test_crop_labels_preserves_neighbors_and_rejects_disconnected_fragments():
    target = np.asarray([[.2,.2],[.6,.2],[.6,.6],[.2,.6]])
    neighbor = np.asarray([[.7,.3],[.9,.3],[.9,.8],[.7,.8]])
    assert len(crop_labels([target,neighbor],100,100,[10,10,70,70])) == 2
    u_shape = np.asarray([[.1,.1],[.9,.1],[.9,.9],[.7,.9],
                          [.7,.3],[.3,.3],[.3,.9],[.1,.9]])
    assert crop_labels([u_shape],100,100,[0,50,100,40]) is None


def test_build_rejects_cross_split_groups(source, tmp_path):
    path = source / "split_manifest.csv"
    path.write_text(path.read_text(encoding="utf-8").replace("sample_4,val,sample_4", "sample_4,val,sample_0"), encoding="utf-8")
    with pytest.raises(ValueError, match="crosses"):
        build(source, tmp_path / "output", dry_run=True)
    assert not (tmp_path / "output").exists()


def test_failed_copy_preserves_source_and_removes_owned_partial_output(source, tmp_path, monkeypatch):
    from training.panel import build_eo as builder

    output = tmp_path / "output"
    original = (source / "eo_panel/labels/train/sample_0.txt").read_bytes()
    copy = builder.shutil.copy2

    def changed_copy(src, dst, **kwargs):
        result = copy(src, dst, **kwargs)
        if Path(src).name == "split_manifest.csv":
            (output / "eo_panel/labels/train/sample_0.txt").write_text("changed", encoding="utf-8")
        return result

    monkeypatch.setattr(builder.shutil, "copy2", changed_copy)
    with pytest.raises(ValueError, match="changed during"):
        build(source, output)
    assert not output.exists()
    assert (source / "eo_panel/labels/train/sample_0.txt").read_bytes() == original


def test_large_panel_training_records_recipe_and_best_mask_threshold(source, tmp_path, monkeypatch):
    output = tmp_path / "dataset"
    build(source, output)
    weights = tmp_path / "initial.pt"
    weights.write_bytes(b"existing EO checkpoint fixture")
    runs = tmp_path / "runs"

    class Model:
        def __init__(self, path):
            assert Path(path) == weights

        def train(self, **kwargs):
            assert kwargs["optimizer"] == "AdamW" and kwargs["lr0"] == 1e-4
            assert kwargs["imgsz"] == 1280 and kwargs["mask_ratio"] == 2
            assert kwargs["mosaic"] == 0 and kwargs["degrees"] == 3
            assert kwargs["nbs"] == 64 and kwargs["warmup_bias_lr"] == 0
            run = runs / kwargs["name"]
            (run / "weights").mkdir()
            best = run / "weights/best.pt"
            best.write_bytes(b"best checkpoint fixture")
            metrics = SimpleNamespace(px=np.asarray([.1,.2,.3]), p_curve=np.asarray([[.2,.9,.8]]),
                                      r_curve=np.asarray([[.2,.9,.2]]), f1_curve=np.asarray([[.2,.9,.32]]))
            self.trainer = SimpleNamespace(best=best, batch_size=2, optimizer=object(),
                                           validator=SimpleNamespace(metrics=SimpleNamespace(seg=metrics)))

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=Model))
    assert train("eo_panel", ["--profile","large-panel","--finetune","--weights",str(weights),
                              "--dataset-root",str(output),"--runs-root",str(runs),"--batch","2"]) == 0
    run = next(runs.iterdir())
    threshold = json.loads((run / "best_threshold.json").read_text(encoding="utf-8"))
    assert threshold["confidence"] == .2 and threshold["interpolated_curve"]
    assert threshold["weights_sha256"] == hashlib.sha256((run / "weights/best.pt").read_bytes()).hexdigest()


def test_resume_keeps_checkpoint_optimizer_recipe_and_early_stopping(source, tmp_path, monkeypatch):
    import torch
    from training import yolo_seg as train_common

    output = tmp_path / "dataset"
    build(source, output)
    run = tmp_path / "existing_run"
    (run / "weights").mkdir(parents=True)
    last, best = run / "weights/last.pt", run / "weights/best.pt"
    last.write_bytes(b"resume fixture")
    best.write_bytes(b"best fixture")
    manifest = {"arguments": {"data": str(output / "eo_panel/dataset.yaml")},
                "dataset_report_sha256": hashlib.sha256((output / "generation_report.json").read_bytes()).hexdigest()}
    (run / "train_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    saved = {"epoch": 52, "optimizer": {"state": "preserved"}, "best_fitness": 1.7,
             "train_args": {"epochs": 150, "patience": 30, "nbs": 64, "imgsz": 1280,
                            "optimizer": "AdamW", "lr0": 1e-4}}

    class Model:
        def __init__(self, path):
            self.ckpt = saved if Path(path) == last else {"epoch": 32}
            self.callbacks = {}

        def add_callback(self, event, function):
            self.callbacks[event] = function

        def train(self, **kwargs):
            assert kwargs == {"resume": True, "batch": 1, "workers": 8, "device": "cpu", "save_dir": str(run)}
            assert self.ckpt["optimizer"] == {"state": "preserved"}
            self.trainer = SimpleNamespace(batch_size=1, accumulate=64,
                                           args=SimpleNamespace(nbs=64), stopper=SimpleNamespace(best_epoch=0,best_fitness=0))
            self.callbacks["on_train_start"](self.trainer)
            assert self.trainer.stopper.best_epoch == 33 and self.trainer.stopper.best_fitness == 1.7
            self.trainer.epoch = 53
            self.callbacks["on_train_epoch_start"](self.trainer)
            self.callbacks["on_train_batch_end"](self.trainer)
            assert "on_val_start" not in self.callbacks

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=Model))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(train_common, "_save_panel_threshold", lambda *args: None)
    assert train("eo_panel", ["--resume", str(last), "--batch", "1", "--workers", "8", "--device", "cpu"]) == 0
    current = json.loads((run / "status.json").read_text(encoding="utf-8"))
    assert current["status"] == "complete" and current["epoch"] == 54 and current["effective_batch"] == 64
    assert json.loads((run / "train_manifest.json").read_text(encoding="utf-8"))["resume_history"][0]["completed_epochs"] == 53
