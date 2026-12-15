"""Shared training paths and helpers: run naming, log tee, SHA-256 and atomic JSON records."""
import hashlib
import json
import re
import time
from datetime import datetime, timedelta, timezone
from importlib.metadata import version  # noqa: F401  (recorded in train manifests)
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / 'aicup_data/9_16_train_set/train'
DATASETS = PROJECT_ROOT / 'training/datasets'
RUNS_ROOT = PROJECT_ROOT / 'outputs/training'
SEG_WEIGHTS = PROJECT_ROOT / 'weights/base_models/yolo26l-seg.pt'
TAIPEI = timezone(timedelta(hours=8))


class Tee:
    """Write to the terminal and a log file at the same time."""

    def __init__(self, terminal, log):
        self.terminal, self.log = terminal, log

    def write(self, value):
        self.terminal.write(value)
        self.log.write(value)
        self.log.flush()
        return len(value)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def isatty(self):
        return self.terminal.isatty()

    def fileno(self):
        return self.terminal.fileno()

    @property
    def encoding(self):
        return self.terminal.encoding


def next_run_name(runs_root, model_name, now=None):
    """<model>_<YYYYmmdd_HHMMSS>_local, with a _NN suffix if that name already exists."""
    timestamp = (now or datetime.now(TAIPEI)).astimezone(TAIPEI).strftime('%Y%m%d_%H%M%S')
    base = f'{model_name}_{timestamp}_local'
    pattern = re.compile(rf'^{re.escape(base)}(?:_(\d+))?$')
    used = [int(m.group(1) or 0) for p in Path(runs_root).iterdir()
            if p.is_dir() and (m := pattern.fullmatch(p.name))] if Path(runs_root).is_dir() else []
    return f'{base}_{max(used) + 1:02d}' if used else base


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, value):
    """Atomic JSON write (Windows scanners can briefly block the replace)."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + '\n', encoding='utf-8')
    for attempt in range(6):
        try:
            temporary.replace(path)
            return
        except PermissionError as error:
            if getattr(error, 'winerror', None) not in {5, 32, 33} or attempt == 5:
                raise
            time.sleep(0.1 * 2 ** attempt)
