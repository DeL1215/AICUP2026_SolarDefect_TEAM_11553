"""Formal inference: IR/EO panels, EO Crack, IR Hotspot classifier, then reasons and submission.

Stages: detect (detections.progress.jsonl; with --empty-reasons also a submission with empty
reasons), reason (VLM reasons for a completed detection run), all (both).
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import cast

from dotenv import load_dotenv
from PIL import Image, ImageDraw

from .config import Settings, validate_inference_env, with_hotspot_run
from .detectors.ir_input import grayscale_hotspot_source, is_native_gray
from .detectors.panel_cleanup import IR_PANEL_PREPROCESSING, POLICY as PANEL_CLEANUP, remove_contained, remove_fragments
from .detectors import peer_input
from .run_state import bind_run, file_digest, load_reasons, reason_key, save_reason
from .submission import (
    OFFICIAL_CHECKER,
    AnomalyLabel,
    Detection,
    append_progress,
    discover_test_images,
    load_progress,
    progress_path_for,
    validate_payload,
    validate_with_official_checker,
    write_submission,
)
from .vlm import create_vlm
from .vlm.image_utils import crop_detection
from .vlm.rag import ImageEmbedder, RagRepository


def detector_factory_for(settings: Settings):
    """Return (detector class, hotspot provenance) for the bound Hotspot run."""
    from .detectors.hotspot import hotspot_run_dir

    run = hotspot_run_dir(settings.yolo_ir_hotspot_weights)
    if settings.yolo_ir_hotspot_peer:
        from .detectors.hotspot import PeerHotspotDetector

        meta = json.loads((run / "best_threshold.json").read_text(encoding="utf-8"))
        context = {"hotspot_peer": {
            "run": str(run), "policy": meta["policy"], "threshold": meta["threshold"], "weight": meta["weight"],
            "peer_center": meta["peer_center"], "weights_sha256": meta["weights_sha256"],
            "threshold_sha256": file_digest(run / "best_threshold.json"),
            "manifest_sha256": file_digest(run / "train_manifest.json"),
            **({"color_route": meta["color"]} if meta.get("color") else {}),
        }}
        base = PeerHotspotDetector
    else:
        raise ValueError("No Hotspot classifier is bound; set YOLO_IR_HOTSPOT_RUN_DIR")

    class PanelDetector(base):
        def _detect_panels(self, source, spec):
            full = super()._detect_panels(source, spec)
            if isinstance(source, Image.Image):
                size = source.size
            else:
                with Image.open(source) as image:
                    size = image.size
            return remove_contained(remove_fragments(full, size, spec.panel_imgsz, spec.modality))

    context["ir_panel_preprocessing"] = IR_PANEL_PREPROCESSING
    context["panel_cleanup"] = PANEL_CLEANUP
    return PanelDetector, context


def build_predictions(
    test_root: Path,
    output_dir: Path,
    settings: Settings,
    limit_per_modality: int | None,
    official_validator: Path,
    debug_every: int,
    save_hotspot_debug: bool = False,
    modality: str = "both",
    stage: str = "all",
    debug_gray_compare: bool = False,
    save_crack_debug: bool = False,
    empty_reasons: bool = False,
) -> None:
    if modality not in {"both", "IR", "EO"}:
        raise ValueError("modality must be one of: both, IR, EO")
    if stage not in {"all", "detect", "reason"}:
        raise ValueError("stage must be all, detect or reason")
    if limit_per_modality is not None and limit_per_modality < 1:
        raise ValueError("limit_per_modality must be positive")
    detector_class, run_context = detector_factory_for(settings)
    hotspot_gray_gain = 1.0  # debug rendering of IR inputs
    debug_mode = settings.reason_source == "detection_only"
    if debug_mode and not output_dir.name.startswith("debug_detection_"):
        raise ValueError("Debug directory must start with debug_detection_")
    partial_run = modality != "both" or limit_per_modality is not None
    suffix = "" if modality == "both" else f"_{modality}"
    prefix = "detection_debug" if debug_mode else ("partial_submission" if limit_per_modality is not None else "submission")
    submission_path = output_dir / (prefix + suffix + ".json")
    if submission_path.exists() or (output_dir / "submission.json").exists():
        raise ValueError("Completed output; use a new --output-dir")
    images = discover_test_images(test_root, limit_per_modality, modality)
    test_ids = [image.key for image in images]
    bind_run(output_dir, settings, images, modality, limit_per_modality, official_validator, set(),
             run_context=run_context)
    detection_path = output_dir / "detections.progress.jsonl"
    progress_path = progress_path_for(submission_path)
    detections_by_image = load_progress(detection_path, set(test_ids))
    if stage == "reason" and set(detections_by_image) != set(test_ids):
        raise ValueError("Detection stage incomplete; run --stage detect or --stage all first")
    missing = [image for image in images if image.key not in detections_by_image]
    if missing:
        detector = detector_class(settings)
        print(f"YOLO: {detector.model_description}")
        for index, image in enumerate(images, 1):
            if image.key in detections_by_image:
                continue
            detections = detector.detect(image.path, image.modality)
            if save_hotspot_debug:
                _write_anomaly_debug(
                    image, detections, output_dir / "debug" / "hotspots", index,
                    gray_compare=debug_gray_compare,
                    gray_color_brightness=hotspot_gray_gain,
                    crop_factory=getattr(detector, "anomaly_debug_crop", None),
                )
            if save_crack_debug:
                _write_anomaly_debug(image, detections, output_dir / "debug" / "cracks", index, label="crack")
            if debug_every > 0 and (index == 1 or index % debug_every == 0):
                _write_debug_image(image.path, detections, output_dir / "debug" / f"{index:04d}_{image.modality}_{image.path.name}",
                                   gray_compare=debug_gray_compare and image.modality == "IR",
                                   gray_color_brightness=hotspot_gray_gain)
            append_progress(detection_path, image.key, detections)
            detections_by_image[image.key] = detections
            print(f"Detection [{index}/{len(images)}]: {image.key}, {len(detections)} objects")
        del detector
    # Check geometry, per-image/total counts and a lower size bound before any paid request.
    validate_payload(detections_by_image, require_reasons=False)
    if stage == "detect":
        if not empty_reasons:
            print(f"Detection stage complete: {detection_path}; no submission produced")
            return
        if partial_run or debug_mode or set(detections_by_image) != set(test_ids):
            raise ValueError("--empty-reasons needs full both-modality detection coverage")
        submission = {key: [Detection(label=d.label, points=d.points,
                                      reason="" if d.label in {"crack", "hotspot"} else None)
                            for d in detections_by_image[key]] for key in test_ids}
        validation_path = submission_path.with_suffix(".validation.json")
        validation_path.write_text(validate_payload(submission, require_reasons=False), encoding="utf-8")
        validate_with_official_checker(validation_path, test_ids, official_validator)
        validation_path.replace(submission_path)
        coverage = {"partial": False, "detection_debug": False, "selected_images": len(test_ids),
                    "modality": modality, "reasons": "empty strings; detect stage only, no VLM",
                    "format_valid": True, "evaluation_score_verified": False}
        (output_dir / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n", encoding="utf-8")
        print(f"Output: {submission_path} (empty reasons, no VLM); official format check passed")
        return
    submission = load_progress(progress_path, set(test_ids))
    reasons_path = output_dir / "reasons.progress.jsonl"
    reasons = load_reasons(reasons_path)
    vlm = rag = None
    for image in images:
        if image.key in submission:
            continue
        detections = detections_by_image[image.key]
        anomalies = [(i, detection) for i, detection in enumerate(detections)
                     if detection.label in {"crack", "hotspot"}]
        if debug_mode:
            for _, detection in anomalies:
                detection.reason = "偵錯模式：未產生原因，請勿提交。"
        elif anomalies:
            with Image.open(image.path) as source:
                # IR: ironbow color is inverted to its palette index (as for Hotspot), so the target looks like
                # the gray Train references and retrieval compares temperature, not palette brightness.
                rgb = (Image.fromarray(peer_input.to_gray(source)).convert("RGB") if image.modality == "IR"
                       else source.convert("RGB"))
                for index, detection in anomalies:
                    key = reason_key(image.key, index, detection)
                    if key not in reasons:
                        if vlm is None:
                            vlm = create_vlm(settings)
                            if callable(getattr(vlm, "set_trace_path", None)):
                                vlm.set_trace_path(output_dir / "vlm_requests.jsonl")
                            rag = RagRepository(settings.rag_root, settings.rag_source_root,
                                                ImageEmbedder(settings.rag_device))
                        label = cast(AnomalyLabel, detection.label)
                        crop = crop_detection(rgb, detection)
                        references = rag.retrieve(image.modality, label, crop, settings.rag_top_k)
                        if callable(getattr(vlm, "set_trace_context", None)):
                            vlm.set_trace_context(image.key, index, key)
                        reasons[key] = save_reason(reasons_path, key, vlm.analyze(crop, label, references))
                    detection.reason = reasons[key]
        submission[image.key] = detections
        append_progress(progress_path, image.key, detections)
    if set(submission) != set(test_ids):
        raise ValueError("Submission image coverage is incomplete")
    validation_path = submission_path.with_suffix(".validation.json")
    write_submission(validation_path, submission)
    validate_with_official_checker(validation_path, test_ids, official_validator)
    validation_path.replace(submission_path)
    coverage = {"partial": partial_run, "detection_debug": debug_mode,
                "selected_images": len(test_ids), "modality": modality,
                "limit_per_modality": limit_per_modality,
                "format_valid": True, "evaluation_score_verified": False}
    (output_dir / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n", encoding="utf-8")
    print(f"Output: {submission_path}")
    print("PARTIAL/DEBUG: do not submit directly" if partial_run or debug_mode else "Full selected input coverage; official format check passed")
    progress_path.unlink(missing_ok=True)


def _write_anomaly_debug(
    test_image, detections: list[Detection], output_dir: Path, index: int,
    gray_compare: bool = False, gray_color_brightness: float = 1.0,
    *, label: str = "hotspot", crop_factory=None,
) -> None:
    if test_image.modality != ("IR" if label == "hotspot" else "EO"):
        return
    anomalies = [detection for detection in detections if detection.label == label]
    if not anomalies:
        return
    stem = f"{index:04d}_{test_image.modality}_{test_image.path.name}"
    full_dir = output_dir / "full"
    crops_dir = output_dir / "crops"
    metadata_dir = output_dir / "metadata"
    full_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    _write_debug_image(test_image.path, detections, full_dir / f"{stem}.jpg",
                       gray_compare=gray_compare, gray_color_brightness=gray_color_brightness)
    records = []
    with Image.open(test_image.path) as source:
        image = source.convert("RGB")
        for anomaly_index, detection in enumerate(anomalies, start=1):
            stem_crop = f"{index:04d}_{test_image.modality}_{test_image.path.stem}_{label}_{anomaly_index:02d}"
            # Original pixels of the anomaly (with context), always saved for visual review.
            crop_detection(image, detection).save(crops_dir / f"{stem_crop}.jpg", quality=95)
            record = {"test_image_key": test_image.key, f"{label}_index": anomaly_index,
                      "points": detection.points, "original_crop": f"{stem_crop}.jpg"}
            if crop_factory:  # the exact classifier input, when the detector can render it
                crop_factory(image, detection).save(crops_dir / f"{stem_crop}_input.png")
                record["model_input"] = f"{stem_crop}_input.png"
            records.append(record)
    (metadata_dir / f"{stem}.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_debug_image(
    image_path: Path,
    detections: list[Detection],
    output_path: Path,
    gray_compare: bool = False,
    gray_color_brightness: float = 1.0,
    gray_only: bool = False,
) -> None:
    colors = {
        "solar_panel": "#22c55e",
        "crack": "#c026ff",
        "hotspot": "#c026ff",
    }
    # Rendering only: keep both labels in the payload, but avoid drawing the
    # green outline of the panel that owns a purple anomaly on top of it.
    from .detectors.yolo import _polygon_overlap_counts
    panels = [(index, item) for index, item in enumerate(detections) if item.label == "solar_panel"]
    hidden_panels = set()
    for anomaly in (item for item in detections if item.label in {"crack", "hotspot"}):
        owner, best_coverage = None, 0.0
        for index, panel in panels:
            intersection, area, _ = _polygon_overlap_counts(anomaly.points, panel.points)
            coverage = intersection / area if area else 0.0
            if coverage > best_coverage:
                owner, best_coverage = index, coverage
        if owner is not None and best_coverage >= .5:
            hidden_panels.add(owner)
    detections = [item for index, item in enumerate(detections) if index not in hidden_panels]
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    if gray_only:
        image = grayscale_hotspot_source(image, gray_color_brightness)
    elif gray_compare and not is_native_gray(image):
        gray = grayscale_hotspot_source(image, gray_color_brightness)
        comparison = Image.new("RGB", (image.width * 2, image.height + 24), "white")
        title = ImageDraw.Draw(comparison)
        title.text((8, 5), "Original RGB", fill="black")
        title.text((image.width + 8, 5), f"Hotspot grayscale | color brightness x{gray_color_brightness:.2f}", fill="black")
        comparison.paste(image, (0, 24)); comparison.paste(gray, (image.width, 24))
        # Draw matching colored overlays on both views, after conversion to gray.
        image = comparison
        from copy import deepcopy
        rendered = []
        width = gray.width
        for offset in (0, width):
            for detection in detections:
                shifted = deepcopy(detection)
                shifted.points = [(x + offset, y + 24) for x, y in detection.points]
                rendered.append(shifted)
        detections = rendered
    draw = ImageDraw.Draw(image)
    for detection in detections:
        if detection.label == "solar_panel":
            draw.line(
                detection.points + [detection.points[0]],
                fill=colors[detection.label],
                width=2,
                joint="curve",
            )
        else:
            xs = [point[0] for point in detection.points]
            ys = [point[1] for point in detection.points]
            draw.rectangle(
                (min(xs), min(ys), max(xs), max(ys)),
                outline=colors[detection.label],
                width=2,
            )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, quality=90)


def next_output_directory(
    output_root: Path, now: datetime | None = None, debug_detection_only: bool = False, modality: str = "both"
) -> Path:
    timestamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
    prefix = "debug_detection" if debug_detection_only else "submission"
    candidate = output_root / f"{prefix}_{modality}_{timestamp}" if modality != "both" else output_root / f"{prefix}_{timestamp}"
    sequence = 2
    while candidate.exists():
        candidate = output_root / (f"{prefix}_{modality}_{timestamp}_{sequence:02d}" if modality != "both" else f"{prefix}_{timestamp}_{sequence:02d}")
        sequence += 1
    return candidate


def parse_args() -> argparse.Namespace:
    load_dotenv()
    parser = argparse.ArgumentParser(description="太陽能板正式推論（Panel／Crack／Hotspot＋RAG／VLM 原因）")
    parser.add_argument("--test-root", type=Path, default=Path("aicup_data/9_30_test_set"))
    parser.add_argument("--output-dir", type=Path, help="指定本次輸出資料夾；資料夾內會建立 submission.json 與 debug/。")
    parser.add_argument("--output-root", type=Path, default=Path("outputs/predictions"),
                        help="未指定 --output-dir 時建立時間戳資料夾的位置。")
    parser.add_argument("--stage", choices=("all", "detect", "reason"), default="all")
    parser.add_argument("--empty-reasons", action="store_true",
                        help="與 --stage detect 一起使用：全量偵測後直接輸出 reason 為空字串的 submission.json，不呼叫 VLM")
    parser.add_argument("--hotspot-run", type=Path,
                        help="改用指定的 Hotspot 分類 Run（遮罩分類或 peer），覆寫 .env 的 YOLO_IR_HOTSPOT_RUN_DIR")
    parser.add_argument("--modality", choices=("both", "IR", "EO"), default="both")
    parser.add_argument("--limit-per-modality", type=int, default=0, help="每種影像最多處理幾張；預設 0 表示正式全量推論。")
    parser.add_argument("--official-validator", type=Path, default=OFFICIAL_CHECKER)
    parser.add_argument("--debug-every", type=int, default=os.getenv("DEBUG_EVERY", "50"),
                        help="每隔幾張保存一張偵錯圖；0 表示不保存。")
    parser.add_argument("--save-hotspot-debug", action="store_true", help="保存 IR hotspot 標註圖、crop 與座標 sidecar")
    parser.add_argument("--save-crack-debug", action="store_true", help="保存 EO crack 整圖、crop 及座標至 debug/cracks")
    parser.add_argument("--debug-gray-compare", action="store_true", help="IR 彩圖 debug 左右對照原彩／轉灰")
    parser.add_argument("--debug-detection-only", action="store_true", help="只做偵測；不呼叫 VLM／RAG，產物不可提交。")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    limit = None if args.limit_per_modality == 0 else args.limit_per_modality
    if limit is not None and limit < 1:
        raise ValueError("--limit-per-modality 必須是 0 或正整數。")
    if args.debug_every < 0:
        raise ValueError("--debug-every 不可小於 0。")
    if args.empty_reasons and args.stage != "detect":
        raise ValueError("--empty-reasons requires --stage detect")
    output_dir = args.output_dir or next_output_directory(
        args.output_root, debug_detection_only=args.debug_detection_only, modality=args.modality
    )
    validate_inference_env()
    settings = Settings.from_env(debug_detection_only=args.debug_detection_only, require_api_key=args.stage != "detect")
    if args.hotspot_run is not None:
        settings = with_hotspot_run(settings, args.hotspot_run)
    print(f"Effective Hotspot (peer): {settings.yolo_ir_hotspot_weights}; conf={settings.yolo_ir_hotspot_conf}; "
          f"EO panel imgsz={settings.yolo_eo_panel_imgsz}; IR panel imgsz={settings.yolo_ir_panel_imgsz}; stage={args.stage}")
    build_predictions(
        test_root=args.test_root,
        output_dir=output_dir,
        settings=settings,
        limit_per_modality=limit,
        official_validator=args.official_validator,
        debug_every=args.debug_every,
        save_hotspot_debug=args.save_hotspot_debug,
        modality=args.modality,
        stage=args.stage,
        debug_gray_compare=args.debug_gray_compare,
        save_crack_debug=args.save_crack_debug,
        empty_reasons=args.empty_reasons,
    )
