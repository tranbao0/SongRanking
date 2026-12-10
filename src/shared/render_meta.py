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


def _seconds(raw) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) and val >= 0.0 else None


def _intro_duration(payload: dict) -> float | None:
    return _seconds(payload.get("intro_duration"))


def _song_starts(payload: dict) -> dict[int, float] | None:
    raw = payload.get("song_starts")
    if not isinstance(raw, dict) or not raw:
        return None
    starts = {}
    for rank, start in raw.items():
        seconds = _seconds(start)
        if not (isinstance(rank, str) and rank.isascii() and rank.isdigit()) or seconds is None:
            return None
        starts[int(rank)] = seconds
    return starts


def _read_field(video_path: str | Path, parse):
    """`parse(payload)` from render_meta.json beside the video, else from its MP4 tag; None when neither has it."""
    vpath = Path(video_path).expanduser()
    for read in (_read_sidecar, _read_container):
        payload = read(vpath)
        found = parse(payload) if payload else None
        if found is not None:
            return found
    return None


def song_starts_field(ranks, starts) -> dict[str, float]:
    """The `song_starts` payload value: each rank's start second in the compilation."""
    return {str(rank): round(float(start), 4) for rank, start in zip(ranks, starts)}


def read_intro_duration(video_path: str | Path) -> float | None:
    """Song #0 intro pre-roll the render recorded for the video; None when no source has it."""
    return _read_field(video_path, _intro_duration)


def read_song_starts(video_path: str | Path) -> dict[int, float] | None:
    """Start second of each rank in the video, as the render measured it; None when no source has it."""
    return _read_field(video_path, _song_starts)
