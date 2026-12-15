import csv
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

from inference import pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKER_PATH = PROJECT_ROOT / "aicup_data" / "author-kit_1012" / "make_submission.py"


def test_pipeline_validator_default_is_absolute_checker_path(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["pipeline"])
    assert pipeline.parse_args().official_validator == CHECKER_PATH
