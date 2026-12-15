import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from training.official_data import _write_dataset_yaml
from training.yolo_seg import DEFAULT_RUNS_ROOT, TRAINING_SPECS, _build_parser, _training_arguments, train


def test_mask_ratio_is_specified_for_each_model_and_profile(tmp_path: Path) -> None:
    expected = {"eo_panel": 2, "eo_crack": 4}
    for name, spec in TRAINING_SPECS.items():
        args = _build_parser(spec).parse_args([])
        for profile in ("baseline", "augmented"):
            args.profile = profile
            training_args = _training_arguments(spec, args, tmp_path / "dataset.yaml", "run")
            assert training_args["mask_ratio"] == expected[name]
            assert training_args["optimizer"] == "auto"


def test_explicit_optimizer_parameters_and_dry_run(tmp_path: Path, capsys) -> None:
    spec = TRAINING_SPECS["eo_crack"]
    defaults = _training_arguments(spec, _build_parser(spec).parse_args([]), tmp_path / "dataset.yaml", "run")
    assert not {"lr0", "nbs", "momentum", "warmup_bias_lr"} & defaults.keys()

    dataset = tmp_path / "eo_crack"
    dataset.mkdir()
    (dataset / "dataset.yaml").touch()
    weights = tmp_path / "initial.pt"
    weights.touch()
    assert train("eo_crack", [
        "--dry-run", "--dataset-root", str(tmp_path), "--weights", str(weights),
        "--optimizer", "MuSGD", "--lr0", "0.01", "--momentum", "0.9", "--nbs", "64",
        "--batch", "32", "--warmup-bias-lr", "0.0", "--runs-root", str(tmp_path / "runs"),
    ]) == 0
    output = capsys.readouterr().out
    _, index = json.JSONDecoder().raw_decode(output)
    kwargs, _ = json.JSONDecoder().raw_decode(output[index:].lstrip())
    assert {key: kwargs[key] for key in ("optimizer", "lr0", "momentum", "nbs", "batch", "warmup_bias_lr")} == {
        "optimizer": "MuSGD", "lr0": 0.01, "momentum": 0.9, "nbs": 64, "batch": 32,
        "warmup_bias_lr": 0.0,
    }
    assert not (tmp_path / "runs").exists()


def test_explicit_optimizer_parameter_validation() -> None:
    parser = _build_parser(TRAINING_SPECS["eo_crack"])
    for value in ("0", "-1", "1.5"):
        with pytest.raises(SystemExit):
            parser.parse_args(["--nbs", value])
    for value in ("nan", "inf", "-inf", "-0.1", "1", "1.1"):
        with pytest.raises(SystemExit):
            parser.parse_args(["--momentum", value])
    for value in ("-0.1", "nan", "inf", "-inf"):
        with pytest.raises(SystemExit):
            parser.parse_args(["--warmup-bias-lr", value])
    with pytest.raises(ValueError, match="explicit --optimizer"):
        train("eo_crack", ["--momentum", "0.9"])


def test_all_models_use_run_local_weights_without_production_root() -> None:
    for spec in TRAINING_SPECS.values():
        args = _build_parser(spec).parse_args([])
        assert args.dataset_root == spec.dataset_root
        assert args.runs_root is None
        assert not hasattr(args, "production_root")
        assert "--production-root" not in _build_parser(spec).format_help()


def test_panel_dry_run_respects_dataset_and_runs_roots(tmp_path: Path, capsys) -> None:
    dataset = tmp_path / "panel" / "eo_panel"
    for subset in ("train", "val"):
        (dataset / "images" / subset).mkdir(parents=True)
        (dataset / "labels" / subset).mkdir(parents=True)
    _write_dataset_yaml(dataset / "dataset.yaml", dataset, ("solar_panel",))
    weights = tmp_path / "initial.pt"
    weights.touch()

    result = train("eo_panel", [
        "--dry-run", "--dataset-root", str(dataset.parent), "--weights", str(weights),
        "--runs-root", str(tmp_path / "runs"),
    ])

    assert result == 0
    output = capsys.readouterr().out
    summary, _ = json.JSONDecoder().raw_decode(output)
    assert summary["dataset"] == str(dataset / "dataset.yaml")
    assert summary["output"].startswith(str(tmp_path / "runs"))
    assert not (tmp_path / "runs").exists()


def test_mock_training_saves_run_best_without_touching_production(monkeypatch, tmp_path: Path) -> None:
    dataset = tmp_path / "eo_crack"
    dataset.mkdir()
    (dataset / "dataset.yaml").touch()
    weights = tmp_path / "initial.pt"
    weights.touch()
    production = tmp_path / "eo_crack.pt"
    production.write_text("keep", encoding="utf-8")
    runs = tmp_path / "runs"
    best = runs / "eo_crack_test" / "weights" / "best.pt"
    last = best.with_name("last.pt")

    class FakeYOLO:
        def __init__(self, _weights: str) -> None:
            self.trainer = SimpleNamespace(best=best)

        def train(self, **kwargs) -> None:
            best.parent.mkdir(parents=True)
            best.write_text("trained", encoding="utf-8")
            last.write_text("latest", encoding="utf-8")

    import ultralytics
    monkeypatch.setattr(ultralytics, "YOLO", FakeYOLO)
    monkeypatch.setattr("training.yolo_seg.next_run_name", lambda *_args: "eo_crack_test")

    assert train("eo_crack", [
        "--dataset-root", str(tmp_path), "--weights", str(weights), "--runs-root", str(runs),
    ]) == 0
    assert best.is_file()
    assert not last.exists()
    assert production.read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize("name", list(TRAINING_SPECS))
def test_finetune_arguments_and_path_for_each_model(name: str, tmp_path: Path, capsys) -> None:
    weights = tmp_path / "best.pt"
    weights.touch()
    dataset = tmp_path / "datasets" / name
    if TRAINING_SPECS[name].panel:
        for subset in ("train", "val"):
            (dataset / "images" / subset).mkdir(parents=True)
            (dataset / "labels" / subset).mkdir(parents=True)
        _write_dataset_yaml(dataset / "dataset.yaml", dataset, ("solar_panel",))
    else:
        dataset.mkdir(parents=True)
        (dataset / "dataset.yaml").touch()
    result = train(name, ["--dry-run", "--finetune", "--weights", str(weights), "--dataset-root", str(dataset.parent), "--optimizer", "AdamW", "--lr0", "0.0001", "--runs-root", str(tmp_path / "runs")])
    assert result == 0
    output = capsys.readouterr().out
    summary, _ = json.JSONDecoder().raw_decode(output)
    assert summary["output"].startswith(str(tmp_path / "runs"))
    training_args, _ = json.JSONDecoder().raw_decode(output[output.index("\n{") + 1:])
    assert training_args["optimizer"] == "AdamW"
    assert training_args["lr0"] == 0.0001
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("name", TRAINING_SPECS)
def test_finetune_default_path_and_invalid_overrides(name: str, tmp_path: Path, capsys) -> None:
    weights = tmp_path / "best.pt"
    weights.touch()
    dataset = tmp_path / "datasets" / name
    if TRAINING_SPECS[name].panel:
        for subset in ("train", "val"):
            (dataset / "images" / subset).mkdir(parents=True)
            (dataset / "labels" / subset).mkdir(parents=True)
        _write_dataset_yaml(dataset / "dataset.yaml", dataset, ("solar_panel",))
    else:
        dataset.mkdir(parents=True)
        (dataset / "dataset.yaml").touch()
    base_args = ["--dry-run", "--dataset-root", str(dataset.parent)]
    assert train(name, [*base_args, "--finetune", "--weights", str(weights)]) == 0
    summary, _ = json.JSONDecoder().raw_decode(capsys.readouterr().out)
    assert summary["output"].startswith(str(DEFAULT_RUNS_ROOT.parent / "finetuning"))
    assert not (DEFAULT_RUNS_ROOT.parent / "finetuning").exists()
    with pytest.raises(ValueError, match="non-base"):
        train(name, [*base_args, "--finetune"])
    with pytest.raises(ValueError, match="requires explicit --optimizer"):
        train(name, [*base_args, "--weights", str(weights), "--lr0", "0.001"])
    for lr0 in ("0", "nan", "inf", "-inf"):
        with pytest.raises(ValueError, match="positive"):
            train(name, [*base_args, "--weights", str(weights), "--optimizer", "SGD", f"--lr0={lr0}"])


def test_panel_requires_matching_yaml_class(tmp_path: Path) -> None:
    dataset = tmp_path / "panel" / "eo_panel"
    dataset.mkdir(parents=True)
    (dataset / "dataset.yaml").write_text(
        "train: images/train\nval: images/val\nnames:\n  0: crack\n", encoding="utf-8"
    )
    weights = tmp_path / "initial.pt"
    weights.touch()
    with pytest.raises(ValueError, match="solar_panel"):
        train("eo_panel", ["--dry-run", "--dataset-root", str(dataset.parent), "--weights", str(weights)])
