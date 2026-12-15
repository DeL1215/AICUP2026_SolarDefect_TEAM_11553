from __future__ import annotations

import sys
from datetime import datetime

import pytest

from inference.config import Settings
from inference.pipeline import next_output_directory, parse_args


def _required_yolo_env(monkeypatch) -> None:
    for name in (
        "YOLO_EO_PANEL_WEIGHTS",
        "YOLO_IR_PANEL_WEIGHTS",
        "YOLO_EO_CRACK_WEIGHTS",
        "YOLO_IR_HOTSPOT_WEIGHTS",
    ):
        monkeypatch.setenv(name, "weights.pt")


def test_settings_defaults_to_vlm(monkeypatch) -> None:
    import inference.config as config

    monkeypatch.setattr(config, "load_dotenv", lambda: None)
    _required_yolo_env(monkeypatch)
    monkeypatch.delenv("REASON_SOURCE", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

    settings = Settings.from_env()
    assert settings.reason_source == "vlm"
    assert settings.api_key == "test-key"


def test_debug_detection_needs_no_api_key(monkeypatch) -> None:
    import inference.config as config

    monkeypatch.setattr(config, "load_dotenv", lambda: None)
    _required_yolo_env(monkeypatch)
    monkeypatch.delenv("REASON_SOURCE", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    settings = Settings.from_env(debug_detection_only=True)
    assert settings.reason_source == "detection_only"
    assert settings.api_key == ""


def test_settings_rejects_legacy_nearest_case_env(monkeypatch) -> None:
    import inference.config as config

    monkeypatch.setattr(config, "load_dotenv", lambda: None)
    monkeypatch.setenv("REASON_SOURCE", "nearest_case")

    with pytest.raises(ValueError, match="--debug-detection-only"):
        Settings.from_env()


def test_cli_debug_flag_and_separate_output_directory(monkeypatch, tmp_path) -> None:
    import inference.pipeline as pipeline

    monkeypatch.setattr(pipeline, "load_dotenv", lambda: None)
    monkeypatch.setattr(sys, "argv", ["run_pipeline.py"])
    assert parse_args().debug_detection_only is False
    monkeypatch.setattr(sys, "argv", ["run_pipeline.py", "--debug-detection-only"])
    assert parse_args().debug_detection_only is True
    now = datetime(2026, 10, 15, 11, 12, 13)
    assert next_output_directory(tmp_path, now).name == "submission_20261015_111213"
    assert next_output_directory(tmp_path, now, True).name == "debug_detection_20261015_111213"
