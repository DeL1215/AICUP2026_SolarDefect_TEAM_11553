"""Inference settings from the project .env, and binding of the selected IR Hotspot run.

The IR Hotspot route is the frame-relative ("peer") classifier (training/hotspot_peer/train.py),
bound through the run in YOLO_IR_HOTSPOT_RUN_DIR.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, replace
from pathlib import Path

from dotenv import dotenv_values, load_dotenv


def validate_inference_env(path: Path | None = None) -> None:
    """Reject stale shell model settings instead of silently shadowing the project file."""
    path = path or Path(__file__).resolve().parents[1] / ".env"
    conflicts = []
    for key, configured in dotenv_values(path).items():
        if not (key.startswith("YOLO_") or key == "ANOMALY_CROP_PADDING") or configured is None:
            continue
        inherited = os.environ.get(key)
        if inherited is None:
            continue
        if key.endswith(("_WEIGHTS", "_RUN_DIR")):
            matches = Path(inherited).resolve() == Path(configured).resolve()
        else:
            matches = inherited.strip() == configured.strip()
        if not matches:
            conflicts.append(key)
    if conflicts:
        raise ValueError("Process environment conflicts with project .env: " + ", ".join(sorted(conflicts))
                         + "; clear the stale variables or open a fresh terminal before inference")


@dataclass(frozen=True)
class Settings:
    yolo_eo_panel_weights: Path
    yolo_eo_panel_imgsz: int
    yolo_ir_panel_weights: Path
    yolo_eo_crack_weights: Path
    yolo_ir_hotspot_weights: Path
    yolo_device: str
    yolo_iou: float
    yolo_eo_panel_conf: float
    yolo_ir_panel_conf: float
    yolo_eo_crack_conf: float
    yolo_ir_hotspot_conf: float
    yolo_eo_crack_output_geometry: str
    anomaly_crop_padding: float
    api_key: str
    reason_source: str
    openrouter_model: str
    base_url: str
    app_title: str
    http_referer: str
    prompt_root: Path
    rag_root: Path
    rag_source_root: Path
    rag_top_k: int
    rag_device: str
    yolo_ir_panel_imgsz: int = 640
    # Set by with_hotspot_run from the bound run; never read from .env.
    yolo_ir_hotspot_color_brightness: float = 1.0
    yolo_ir_hotspot_peer: bool = False

    @classmethod
    def from_env(cls, debug_detection_only: bool = False, require_api_key: bool = True) -> "Settings":
        load_dotenv()
        configured_source = os.getenv("REASON_SOURCE", "").strip()
        if configured_source not in {"", "vlm"}:
            raise ValueError("REASON_SOURCE 只接受 vlm；偵錯請使用 --debug-detection-only。")
        reason_source = "detection_only" if debug_detection_only else "vlm"
        run_dir = Path(_required_env("YOLO_IR_HOTSPOT_RUN_DIR"))
        settings = cls(
            yolo_eo_panel_weights=Path(_required_env("YOLO_EO_PANEL_WEIGHTS")),
            yolo_eo_panel_imgsz=_positive_int_env("YOLO_EO_PANEL_IMGSZ", 1024),
            yolo_ir_panel_weights=Path(_required_env("YOLO_IR_PANEL_WEIGHTS")),
            yolo_eo_crack_weights=Path(_required_env("YOLO_EO_CRACK_WEIGHTS")),
            yolo_ir_hotspot_weights=run_dir / "weights" / "best.pt",
            yolo_device=os.getenv("YOLO_DEVICE", "0").strip(),
            yolo_iou=_unit_float_env("YOLO_IOU", 0.70),
            yolo_eo_panel_conf=_unit_float_env("YOLO_EO_PANEL_CONF", 0.30),
            yolo_ir_panel_conf=_unit_float_env("YOLO_IR_PANEL_CONF", 0.25),
            yolo_eo_crack_conf=_unit_float_env("YOLO_EO_CRACK_CONF", 0.50),
            yolo_ir_hotspot_conf=0.5,
            yolo_eo_crack_output_geometry=_geometry_env("YOLO_EO_CRACK_OUTPUT_GEOMETRY"),
            anomaly_crop_padding=_unit_float_env("ANOMALY_CROP_PADDING", 0.10),
            api_key=(
                os.getenv("OPENROUTER_API_KEY", "").strip()
                if reason_source == "detection_only" or not require_api_key
                else _required_env("OPENROUTER_API_KEY")
            ),
            reason_source=reason_source,
            openrouter_model=os.getenv("OPENROUTER_MODEL", "qwen/qwen3.5-35b-a3b").strip(),
            base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").strip(),
            app_title=os.getenv("OPENROUTER_APP_TITLE", "AICUP Solar Panel").strip(),
            http_referer=os.getenv("OPENROUTER_HTTP_REFERER", "").strip(),
            prompt_root=Path(os.getenv("PROMPT_ROOT", "inference/vlm/prompts")),
            rag_root=Path(os.getenv("RAG_ROOT", "inference/vlm/knowledge_bases")),
            rag_source_root=Path(os.getenv("RAG_SOURCE_ROOT", "aicup_data/9_16_train_set/train")),
            rag_top_k=_positive_int_env("RAG_TOP_K", 3),
            rag_device=os.getenv("RAG_DEVICE", "cpu").strip(),
            yolo_ir_panel_imgsz=_positive_int_env("YOLO_IR_PANEL_IMGSZ", 640),
        )
        return with_hotspot_run(settings, run_dir)


def with_hotspot_run(settings: Settings, run_dir: Path) -> Settings:
    """Bind the run's weights, input policy and calibrated threshold (verified by SHA-256)."""
    run_dir = run_dir.resolve()
    if (run_dir / "INVALIDATED.json").exists():
        raise ValueError("Invalidated Hotspot run cannot be used for inference")
    manifest_path = run_dir / "train_manifest.json"
    # A peer ensemble run has ensemble.json (member weights + SHA-256) instead of weights/best.pt.
    weights = run_dir / "ensemble.json" if (run_dir / "ensemble.json").is_file() else run_dir / "weights" / "best.pt"
    for path in (manifest_path, weights):
        if not path.is_file():
            raise FileNotFoundError(f"Incomplete Hotspot run: {path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    weights_sha = hashlib.sha256(weights.read_bytes()).hexdigest()

    if str(manifest.get("policy", {}).get("scheme", "")).startswith("ir_hotspot_peer_relative"):
        from .detectors import peer_input

        threshold = json.loads((run_dir / "best_threshold.json").read_text(encoding="utf-8"))
        if threshold.get("multiview"):
            raise ValueError("Retired multi-view Hotspot run. Use the source snapshot for that experiment.")
        score = threshold["threshold"]
        if (threshold["policy"] != json.loads(json.dumps(peer_input.POLICY))
                or manifest["policy"] != threshold["policy"]
                or threshold["weights_sha256"] != weights_sha or not 0 <= score <= 1):
            raise ValueError("Peer Hotspot run: input policy, weights or threshold do not match")
        return replace(settings, yolo_ir_hotspot_weights=weights, yolo_ir_hotspot_conf=score,
                       yolo_ir_hotspot_peer=True)

    raise ValueError(f"Unsupported Hotspot run (only peer classifiers): {run_dir}")


def _geometry_env(name: str) -> str:
    value = os.getenv(name, "mask").strip().lower()
    if value not in {"mask", "panel"}:
        raise ValueError(f"{name} 必須是 mask 或 panel")
    return value


def _required_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"缺少必要環境變數：{name}")
    return value


def _unit_float_env(name: str, default: float) -> float:
    value = float(os.getenv(name, str(default)))
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} 必須介於 0 與 1")
    return value


def _positive_int_env(name: str, default: int) -> int:
    value = int(os.getenv(name, str(default)))
    if value < 1:
        raise ValueError(f"{name} 必須是正整數")
    return value
