"""
Detection of solid black letterbox (top/bottom) and pillarbox (left/right)
bars baked into MV frames, for one still image or a whole clip, and the
picture box a clip shows in a 16:9 video window.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
from typing import Sequence

import numpy as np
from PIL import Image

_CLIP_SAMPLE_FPS = 2
_CLIP_SAMPLE_MAX_WIDTH = 1280
# Letterbox and pillarbox bars are centred, so a dark band on one edge only,
# or two bands of clearly different sizes, is picture content.
_MAX_BAR_IMBALANCE = 0.02
# A logo or caption sits inside its bar, so a black band at least this share
# of the frame lies between it and the picture. A drawn frame or a dark
# scene leaves only stray black lines there.
_MIN_BAND_AFTER_MARK = 0.02


def row_is_black_bar(row_values: Sequence[int]) -> bool:
    if not row_values:
        return False
    mean_val = sum(row_values) / len(row_values)
    if mean_val > 14.0:
        return False
    sorted_vals = sorted(row_values)
    p95 = sorted_vals[int(0.95 * (len(sorted_vals) - 1))]
    return p95 <= 24


def _row_is_mostly_dark(row_values: Sequence[int]) -> bool:
    return bool(row_values) and sorted(row_values)[len(row_values) // 2] <= 24


def _edge_bar_depth(lines: Sequence[Sequence[int]], min_band: int | None = None) -> int:
    """
    Number of `lines`, counted from the first, that form a black bar. With
    `min_band`, the bar also runs through mostly dark lines (a logo or
    caption printed inside it) when a black band of at least `min_band`
    lines follows them, and ends at the last black line before the picture.
    """
    depth = 0
    black_run = 0
    after_mark = False
    for index, line in enumerate(lines):
        if row_is_black_bar(line):
            black_run += 1
            if not after_mark or black_run >= min_band:
                depth = index + 1
                after_mark = False
        elif min_band is not None and _row_is_mostly_dark(line):
            black_run = 0
            after_mark = True
        else:
            break
    return depth


def _bar_depths(lines: Sequence[Sequence[int]]) -> tuple[int, int]:
    """
    Depths of the black bars at the start and the end of `lines`. Each bar
    has a plain depth and a depth through a logo or caption, scanned within
    its own half. With a plain bar of at least 4 lines on either edge, as
    `bar_crop_box` trims, the deepest pair whose bars match, as the centred
    bars of a letterbox or pillarbox do, and that leaves at least half of
    `lines` as picture wins. Otherwise the plain depths stay.
    """
    size = len(lines)
    tolerance = max(2, round(size * _MAX_BAR_IMBALANCE))
    min_band = max(2, round(size * _MIN_BAND_AFTER_MARK))
    start = _edge_bar_depth(lines)
    end = _edge_bar_depth(lines[start:][::-1])
    if max(start, end) < 4:
        return start, end
    starts = {start, _edge_bar_depth(lines[:size // 2], min_band)}
    ends = {end, _edge_bar_depth(lines[::-1][:size // 2], min_band)}
    pairs = [(a, b) for a in starts for b in ends if abs(a - b) <= tolerance and a + b <= size // 2]
    return max(pairs, key=sum, default=(start, end))


def bar_crop_box(img: Image.Image) -> tuple[int, int, int, int]:
    """Return the `(x0, y0, x1, y1)` box inside `img` excluding solid black letterbox/pillarbox bars."""
    w, h = img.size
    if w < 16 or h < 16:
        return (0, 0, w, h)

    sample_w = min(w, 320)
    gray_rows = img.convert("L").resize((sample_w, h), Image.Resampling.BILINEAR)
    raw_rows = gray_rows.tobytes()

    rows = [raw_rows[y * sample_w : (y + 1) * sample_w] for y in range(h)]
    top, bottom_depth = _bar_depths(rows)
    bottom = h - 1 - bottom_depth

    bar_top = top if top >= 4 else 0
    bar_bottom = (h - 1 - bottom) if (h - 1 - bottom) >= 4 else 0
    y0 = bar_top + (2 if bar_top > 0 else 0)
    y1 = h - bar_bottom - (2 if bar_bottom > 0 else 0)
    if y1 - y0 < int(h * 0.45):
        y0, y1 = 0, h

    cropped_v = img.crop((0, y0, w, y1)) if (y0 > 0 or y1 < h) else img
    cw, ch = cropped_v.size

    sample_h = min(ch, 180)
    # Transpose lets us scan columns with the exact same contiguous row check.
    gray_cols = (
        cropped_v.convert("L")
        .resize((cw, sample_h), Image.Resampling.BILINEAR)
        .transpose(Image.Transpose.TRANSPOSE)
    )
    raw_cols = gray_cols.tobytes()

    cols = [raw_cols[x * sample_h : (x + 1) * sample_h] for x in range(cw)]
    left, right_depth = _bar_depths(cols)
    right = cw - 1 - right_depth

    bar_left = left if left >= 4 else 0
    bar_right = (cw - 1 - right) if (cw - 1 - right) >= 4 else 0
    x0 = bar_left + (2 if bar_left > 0 else 0)
    x1 = cw - bar_right - (2 if bar_right > 0 else 0)
    if x1 - x0 < int(cw * 0.50):
        x0, x1 = 0, cw

    return (x0, y0, x1, y1)


def _balanced_span(lo: int, hi: int, size: int) -> tuple[int, int]:
    if (lo > 0) != (hi < size) or abs(lo - (size - hi)) > max(2, round(size * _MAX_BAR_IMBALANCE)):
        return 0, size
    return lo, hi


def _display_size(path: str) -> tuple[int, int] | None:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height:stream_side_data=rotation", "-of", "json", path],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    try:
        stream = json.loads(result.stdout)["streams"][0]
        width, height = int(stream["width"]), int(stream["height"])
    except (ValueError, KeyError, IndexError, TypeError):
        return None
    rotation = next((side.get("rotation") for side in stream.get("side_data_list", []) if side.get("rotation")), 0)
    return (height, width) if int(rotation) % 180 else (width, height)


def _brightest_composite(path: str, width: int, height: int) -> np.ndarray | None:
    """Per-pixel maximum luma over frames sampled across the whole clip, at a reduced size."""
    frame_bytes = width * height
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", path,
         "-vf", f"fps={_CLIP_SAMPLE_FPS},scale={width}:{height}:flags=area,format=gray",
         "-f", "rawvideo", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    composite = None
    with proc.stdout:
        while len(chunk := proc.stdout.read(frame_bytes)) == frame_bytes:
            frame = np.frombuffer(chunk, dtype=np.uint8)
            composite = frame.copy() if composite is None else np.maximum(composite, frame)
    if proc.wait() != 0 or composite is None:
        return None
    return composite.reshape(height, width)


def _detect_picture_box(path: str) -> tuple[int, int, int, int] | None:
    size = _display_size(path)
    if size is None:
        return None
    src_w, src_h = size
    sample_w = min(src_w, _CLIP_SAMPLE_MAX_WIDTH) & ~1
    sample_h = max(2, round(src_h * sample_w / src_w) & ~1)
    composite = _brightest_composite(path, sample_w, sample_h)
    if composite is None:
        return None
    x0, y0, x1, y1 = bar_crop_box(Image.fromarray(composite, mode="L"))
    x0, x1 = _balanced_span(x0, x1, sample_w)
    y0, y1 = _balanced_span(y0, y1, sample_h)
    if (x0, y0, x1, y1) == (0, 0, sample_w, sample_h):
        return (0, 0, src_w, src_h)
    # Map back to source pixels rounding inward, on even coordinates for 4:2:0 video.
    left = _even_up(-(-x0 * src_w // sample_w))
    top = _even_up(-(-y0 * src_h // sample_h))
    right = x1 * src_w // sample_w
    bottom = y1 * src_h // sample_h
    return (left, top, (right - left) & ~1, (bottom - top) & ~1)


def _even_up(value: int) -> int:
    return value + (value & 1)


_box_cache: dict[tuple[str, int, int], tuple[int, int, int, int] | None] = {}
_box_cache_lock = threading.Lock()


def clip_picture_box(path: str) -> tuple[int, int, int, int] | None:
    """
    `(x, y, w, h)` of the picture in the clip at `path`, in source pixels:
    the area inside its baked-in black bars, or the whole frame when it has
    none. None when the clip cannot be read. Bars are trimmed only in
    balanced pairs, so a box at `(0, 0)` is always the whole frame. Bars are
    found on the brightest composite of frames sampled across the whole clip,
    so dark fades and dark scenes never widen them.
    """
    try:
        st = os.stat(path)
    except OSError:
        return None
    key = (os.path.abspath(path), st.st_size, st.st_mtime_ns)
    with _box_cache_lock:
        if key in _box_cache:
            return _box_cache[key]
    box = _detect_picture_box(path)
    with _box_cache_lock:
        _box_cache[key] = box
    return box
