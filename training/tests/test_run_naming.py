from datetime import datetime, timedelta, timezone
from pathlib import Path

from training.common import next_run_name


def test_run_name_uses_taipei_clock(tmp_path: Path) -> None:
    clock = datetime(2026, 1, 2, 0, 3, 4, tzinfo=timezone(timedelta(hours=8)))
    assert next_run_name(tmp_path, "eo_panel", clock) == "eo_panel_20260102_000304_local"


def test_run_name_collision_adds_sequence(tmp_path: Path) -> None:
    clock = datetime(2026, 1, 2, 0, 3, 4, tzinfo=timezone(timedelta(hours=8)))
    (tmp_path / "eo_panel_20260102_000304_local").mkdir()
    (tmp_path / "eo_panel_20260102_000304_local_01").mkdir()
    assert next_run_name(tmp_path, "eo_panel", clock) == "eo_panel_20260102_000304_local_02"


def test_run_name_converts_utc_clock_to_taipei(tmp_path: Path) -> None:
    utc = datetime(2026, 1, 1, 16, 3, 4, tzinfo=timezone.utc)
    assert next_run_name(tmp_path, "eo_panel", utc) == "eo_panel_20260102_000304_local"
