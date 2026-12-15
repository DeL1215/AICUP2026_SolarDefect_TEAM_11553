"""Bind resumable inference artifacts to inputs, code, models and configuration."""
from __future__ import annotations

import hashlib
import json
from dataclasses import fields
from pathlib import Path

from .config import Settings


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inventory(path: Path) -> dict:
    if path.is_file():
        return {"path": str(path.resolve()), "sha256": file_digest(path)}
    if path.is_dir():
        return {str(p.relative_to(path)): file_digest(p) for p in sorted(path.rglob("*"))
                if p.is_file() and p.suffix in {".json", ".jsonl", ".npy", ".pt", ".txt", ".md"}}
    return {"path": str(path.resolve()), "missing": True}


def bind_run(output_dir: Path, settings: Settings, images: list, modality: str,
             limit: int | None, checker: Path, excluded_sources: set[str], run_context: dict | None = None) -> None:
    config = {}
    artifacts = {}
    for field in fields(Settings):
        # Credentials and attribution headers never enter persisted metadata.
        if field.name in {"api_key", "http_referer", "app_title"} or not hasattr(settings, field.name):
            continue
        value = getattr(settings, field.name)
        config[field.name] = str(value.resolve()) if isinstance(value, Path) else value
        if isinstance(value, Path) and field.name != "rag_source_root":
            artifacts[field.name] = _inventory(value)
    root = Path(__file__).parent
    code = {p.relative_to(root).as_posix(): file_digest(p) for p in sorted(root.rglob("*.py"))
            if "tests" not in p.parts}
    # RAG source image edits must invalidate the saved reasons too.
    rag_source = getattr(settings, "rag_source_root", None)
    rag_root = getattr(settings, "rag_root", None)
    if rag_source is not None and rag_root is not None and Path(rag_root).is_dir():
        paths = set()
        for index in Path(rag_root).glob("*/manifest.json"):
            for case in json.loads(index.read_text(encoding="utf-8")).get("cases", []):
                paths.add(Path(rag_source) / case["image_path"])
        artifacts["rag_source_images"] = {str(p.resolve()): _inventory(p) for p in sorted(paths)}
    manifest = {"version": 1, "modality": modality, "limit_per_modality": limit,
                "settings": config, "artifacts": artifacts, "code": code,
                "checker": _inventory(checker), "excluded_rag_sources": sorted(excluded_sources),
                "images": [{"key": im.key, "sha256": file_digest(im.path)} for im in images]}
    if run_context is not None:
        manifest["execution_context"] = run_context
    path = output_dir / "run_manifest.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Run inputs/configuration/models/code changed; use a new --output-dir")
        return
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Unversioned output cannot be resumed; use a new --output-dir")
    output_dir.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def reason_key(image_key: str, index: int, detection) -> str:
    payload = [image_key, index, detection.label, detection.points]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def load_reasons(path: Path) -> dict[str, str]:
    from .submission import ReasonOutput
    result = {}
    if path.is_file():
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                result[row["key"]] = ReasonOutput(reason=row["reason"]).reason
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"Invalid reason checkpoint line {number}: {path}") from error
    return result


def save_reason(path: Path, key: str, reason: str) -> str:
    from .submission import ReasonOutput
    reason = ReasonOutput(reason=reason).reason
    with path.open("a", encoding="utf-8", buffering=1) as stream:
        stream.write(json.dumps({"key": key, "reason": reason}, ensure_ascii=False) + "\n")
        stream.flush()
    return reason
