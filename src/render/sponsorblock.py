"""
Fail-open SponsorBlock client for excluding non-music segments from music videos.

Queries SponsorBlock's `music_offtopic` category so clip selection avoids
narrative intros, mid-video acting interludes, and end credits.
"""

from __future__ import annotations

import math
import re
from urllib.parse import parse_qs, urlparse

import requests

from shared import shutdown


ENABLED = True
API_URL = "https://sponsor.ajay.app/api/skipSegments"
DEFAULT_TIMEOUT = 4.0

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_YOUTU_BE_HOSTS = frozenset(("youtu.be", "www.youtu.be"))
_YOUTUBE_HOSTS = frozenset((
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtube-nocookie.com",
    "www.youtube-nocookie.com",
))


def is_enabled() -> bool:
    return bool(ENABLED)


def extract_video_id(url: str) -> str | None:
    """Return the 11-character YouTube video ID from a supported URL, or None."""
    if not isinstance(url, str):
        return None
    text = url.strip()
    if not text:
        return None

    try:
        parsed = urlparse(text)
    except ValueError:
        return None

    if parsed.scheme.lower() not in ("http", "https"):
        return None

    host = (parsed.hostname or "").lower()
    path_parts = [part for part in parsed.path.split("/") if part]

    candidate = None
    if host in _YOUTU_BE_HOSTS:
        if path_parts:
            candidate = path_parts[0]
    elif host in _YOUTUBE_HOSTS:
        if path_parts == ["watch"]:
            values = parse_qs(parsed.query, keep_blank_values=False).get("v")
            if values:
                candidate = values[0]
        elif len(path_parts) == 2 and path_parts[0] in ("shorts", "embed"):
            candidate = path_parts[1]

    if candidate and _VIDEO_ID_RE.fullmatch(candidate):
        return candidate
    return None


def fetch_offtopic_segments(
    url: str,
    duration: float | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> list[tuple[float, float]]:
    """Fetch merged `music_offtopic` intervals for `url`, failing open to `[]`."""
    if not ENABLED or shutdown.requested():
        return []

    vid = extract_video_id(url)
    if vid is None:
        return []

    try:
        response = requests.get(
            API_URL,
            params={"videoID": vid, "category": "music_offtopic"},
            timeout=timeout,
        )
    except requests.RequestException:
        return []

    if response.status_code != 200:
        return []

    try:
        payload = response.json()
    except ValueError:
        return []

    if not isinstance(payload, list):
        return []

    max_duration: float | None = None
    if duration is not None:
        try:
            dur_val = float(duration)
            if math.isfinite(dur_val) and dur_val > 0:
                max_duration = dur_val
        except (TypeError, ValueError):
            max_duration = None

    intervals: list[tuple[float, float]] = []
    for entry in payload:
        if not isinstance(entry, dict):
            continue
        seg = entry.get("segment")
        if not isinstance(seg, (list, tuple)) or len(seg) != 2:
            continue
        raw_start, raw_end = seg
        if isinstance(raw_start, bool) or isinstance(raw_end, bool):
            continue
        try:
            start = float(raw_start)
            end = float(raw_end)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(start) and math.isfinite(end)):
            continue
        start = max(0.0, start)
        if max_duration is not None:
            end = min(max_duration, end)
        if end > start:
            intervals.append((start, end))

    if not intervals:
        return []

    intervals.sort()
    merged: list[tuple[float, float]] = [intervals[0]]
    for start, end in intervals[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            if end > prev_end:
                merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))
    return merged
