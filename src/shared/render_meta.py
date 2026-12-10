"""Render facts for a compilation, stored in render_meta.json beside it and in its MP4 comment tag."""
import json
import math
import os
import subprocess
from pathlib import Path

SIDECAR_NAME = "render_meta.json"
CONTAINER_TAG = "comment"


def container_tags(payload: dict) -> dict[str, str]:
    """MP4 metadata tags that carry `payload` inside the file, so any copy keeps it."""
    return {CONTAINER_TAG: json.dumps(payload, sort_keys=True)}


def write_sidecar(directory: str | Path, payload: dict) -> Path:
    meta_path = Path(directory) / SIDECAR_NAME
    tmp_path = meta_path.parent / f".{meta_path.name}.{os.getpid()}.tmp"
    try:
        tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp_path, meta_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return meta_path


def _read_sidecar(video_path: Path) -> dict | None:
    try:
        payload = json.loads((video_path.parent / SIDECAR_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _read_container(video_path: Path) -> dict | None:
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", f"format_tags={CONTAINER_TAG}",
        "-of", "json", str(video_path),
    ]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15.0,
        )
        tags = json.loads(result.stdout).get("format", {}).get("tags", {})
        payload = json.loads(tags.get(CONTAINER_TAG, ""))
    except (OSError, subprocess.SubprocessError, ValueError, AttributeError):
        return None
    return payload if isinstance(payload, dict) else None


def _intro_duration(payload: dict | None) -> float | None:
    raw = payload.get("intro_duration") if payload else None
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) and val >= 0.0 else None


def read_intro_duration(video_path: str | Path) -> float | None:
    """Song #0 intro pre-roll from render_meta.json beside the video, else from its MP4 tag; None when neither has it."""
    vpath = Path(video_path).expanduser()
    found = _intro_duration(_read_sidecar(vpath))
    if found is None:
        found = _intro_duration(_read_container(vpath))
    return found
