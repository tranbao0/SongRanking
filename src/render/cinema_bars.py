"""
Detection of letterbox (top/bottom) and pillarbox (left/right) bars baked
into MV frames, for one still image or a whole clip, and the picture box a
clip shows in a 16:9 video window. Bars are solid black, or a letterbox
matte of one other solid colour above and below the picture.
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
# A matte darker than this is left to the black bar rule, so dark scenes
# keep its handling.
_MAX_BLACK_LUMA = 24


class PictureBox(tuple):
    """
    `(x, y, w, h)` of a clip's picture. `black_bars` is False when the
    trimmed bars are a matte of another colour, which black padding does not
    reproduce.
    """

    black_bars: bool

    def __new__(cls, box, black_bars=True):
        obj = super().__new__(cls, box)
        obj.black_bars = black_bars
        return obj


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


def _line_rows(img: Image.Image, sample_w: int) -> list[bytes]:
    w, h = img.size
    raw = img.convert("L").resize((sample_w, h), Image.Resampling.BILINEAR).tobytes()
    return [raw[y * sample_w : (y + 1) * sample_w] for y in range(h)]


def _line_cols(img: Image.Image, sample_h: int) -> list[bytes]:
    # Transpose lets us scan columns with the exact same contiguous row check.
    w, h = img.size
    raw = (
        img.convert("L")
        .resize((w, sample_h), Image.Resampling.BILINEAR)
        .transpose(Image.Transpose.TRANSPOSE)
        .tobytes()
    )
    return [raw[x * sample_h : (x + 1) * sample_h] for x in range(w)]


def _matte_depths(brightest: Sequence[bytes], darkest: Sequence[bytes]) -> tuple[int, int]:
    """
    Depths of a letterbox matte of one solid colour above and below the
    picture, or `(0, 0)`. `brightest` and `darkest` hold the rows of the
    per-pixel maximum and minimum luma over the sampled frames, the same
    frame for a still. A matte row stays near the colour of the top row in
    every pixel and every frame. Both mattes must match in depth, the row
    after each must differ from the matte across most of its width, as a
    picture edge does and a plain backdrop in the picture does not, and the
    matte colour must not run down either side of the picture, as a drawn
    frame does.
    """
    size = len(brightest)
    hi = np.frombuffer(b"".join(brightest), dtype=np.uint8).reshape(size, -1).astype(np.int16)
    lo = np.frombuffer(b"".join(darkest), dtype=np.uint8).reshape(size, -1).astype(np.int16)
    color = int(np.median(hi[0]))
    if color <= _MAX_BLACK_LUMA:
        return 0, 0
    deviation = np.maximum(hi - color, color - lo).clip(0, 255).astype(np.uint8)
    lines = [line.tobytes() for line in deviation]
    start, end = _bar_depths(lines)
    tolerance = max(2, round(size * _MAX_BAR_IMBALANCE))
    if min(start, end) < 4 or abs(start - end) > tolerance or start + end > size // 2:
        return 0, 0
    for edge_lines, depth in ((lines, start), (lines[::-1], end)):
        if all(_row_is_mostly_dark(line) for line in edge_lines[depth:depth + 3]):
            return 0, 0
    picture = deviation[start:size - end]
    if _row_is_mostly_dark(picture[:, 0].tobytes()) or _row_is_mostly_dark(picture[:, -1].tobytes()):
        return 0, 0
    return start, end


def _trimmed_span(lines, dark_lines, size: int, min_share: float) -> tuple[int, int, bool]:
    """
    `(lo, hi, black)`: the span of `lines` left after trimming black bars,
    or a colour matte when there are none and `dark_lines` is given, with a
    2 line inset past each bar. The whole span when less than `min_share`
    would remain.
    """
    start, end_depth = _bar_depths(lines)
    end = size - 1 - end_depth
    bar_start = start if start >= 4 else 0
    bar_end = (size - 1 - end) if (size - 1 - end) >= 4 else 0
    black = True
    if not bar_start and not bar_end and dark_lines is not None:
        bar_start, bar_end = _matte_depths(lines, dark_lines)
        black = not bar_start
    lo = bar_start + (2 if bar_start > 0 else 0)
    hi = size - bar_end - (2 if bar_end > 0 else 0)
    if hi - lo < int(size * min_share):
        return 0, size, True
    return lo, hi, black


def _bar_box(brightest: Image.Image, darkest: Image.Image) -> tuple[tuple[int, int, int, int], bool]:
    """
    `((x0, y0, x1, y1), black)`: the box inside the frame excluding its
    letterbox and pillarbox bars, and whether every trimmed bar is black.
    Only black bars are trimmed from the sides, so the picture keeps its
    full width.
    """
    w, h = brightest.size
    if w < 16 or h < 16:
        return (0, 0, w, h), True

    still = darkest is brightest
    sample_w = min(w, 320)
    rows = _line_rows(brightest, sample_w)
    y0, y1, black_v = _trimmed_span(rows, rows if still else _line_rows(darkest, sample_w), h, 0.45)

    cropped_v = brightest.crop((0, y0, w, y1)) if (y0 > 0 or y1 < h) else brightest
    cw, ch = cropped_v.size
    x0, x1, _ = _trimmed_span(_line_cols(cropped_v, min(ch, 180)), None, cw, 0.50)

    return (x0, y0, x1, y1), black_v


def bar_crop_box(img: Image.Image) -> tuple[int, int, int, int]:
    """Return the `(x0, y0, x1, y1)` box inside `img` excluding its letterbox/pillarbox bars."""
    return _bar_box(img, img)[0]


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


def _composites(path: str, width: int, height: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Per-pixel maximum and minimum luma over frames sampled across the whole clip, at a reduced size."""
    frame_bytes = width * height
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", path,
         "-vf", f"fps={_CLIP_SAMPLE_FPS},scale={width}:{height}:flags=area,format=gray",
         "-f", "rawvideo", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    brightest = darkest = None
    with proc.stdout:
        while len(chunk := proc.stdout.read(frame_bytes)) == frame_bytes:
            frame = np.frombuffer(chunk, dtype=np.uint8)
            if brightest is None:
                brightest, darkest = frame.copy(), frame.copy()
            else:
                np.maximum(brightest, frame, out=brightest)
                np.minimum(darkest, frame, out=darkest)
    if proc.wait() != 0 or brightest is None:
        return None
    return brightest.reshape(height, width), darkest.reshape(height, width)


def _detect_picture_box(path: str) -> PictureBox | None:
    size = _display_size(path)
    if size is None:
        return None
    src_w, src_h = size
    sample_w = min(src_w, _CLIP_SAMPLE_MAX_WIDTH) & ~1
    sample_h = max(2, round(src_h * sample_w / src_w) & ~1)
    composites = _composites(path, sample_w, sample_h)
    if composites is None:
        return None
    (x0, y0, x1, y1), black = _bar_box(*(Image.fromarray(c, mode="L") for c in composites))
    x0, x1 = _balanced_span(x0, x1, sample_w)
    y0, y1 = _balanced_span(y0, y1, sample_h)
    if (x0, y0, x1, y1) == (0, 0, sample_w, sample_h):
        return PictureBox((0, 0, src_w, src_h))
    # Map back to source pixels rounding inward, on even coordinates for 4:2:0 video.
    left = _even_up(-(-x0 * src_w // sample_w))
    top = _even_up(-(-y0 * src_h // sample_h))
    right = x1 * src_w // sample_w
    bottom = y1 * src_h // sample_h
    return PictureBox((left, top, (right - left) & ~1, (bottom - top) & ~1), black)


def _even_up(value: int) -> int:
    return value + (value & 1)


_box_cache: dict[tuple[str, int, int], PictureBox | None] = {}
_box_cache_lock = threading.Lock()


def clip_picture_box(path: str) -> PictureBox | None:
    """
    `(x, y, w, h)` of the picture in the clip at `path`, in source pixels:
    the area inside its baked-in bars, or the whole frame when it has none.
    None when the clip cannot be read. Bars are trimmed only in balanced
    pairs, so a box at `(0, 0)` is always the whole frame. Black bars are
    found on the brightest composite of frames sampled across the whole clip,
    so dark fades and dark scenes never widen them. A matte of another colour
    must also hold its colour on the darkest composite, so flashes and bright
    scenes never widen it.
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
