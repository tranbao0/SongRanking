"""
Automated 1280 x 720 YouTube thumbnail generator for 16:9 SongRanking charts.

Renders the Broadcast Cobalt Slab + 3-MV Triptych design: a 4x supersampled
Royal Cobalt left slab with gold left spine, cyan diagonal edge, micro-dot
grid, stacked bold typography, and a 3-panel right MV triptych automatically
populated from the chart's top songs after cinema-bar trimming.
"""

from __future__ import annotations

import csv
import io
import math
import os
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import requests
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageStat

from render import encoding
from render.overlay import _resolve_font_path
from shared import config
from shared.text_norm import normalize_text
from shared.youtube_api import extract_video_id

THUMB_WIDTH = 1280
THUMB_HEIGHT = 720
MAX_THUMBNAIL_BYTES = 2 * 1024 * 1024
DEFAULT_JPEG_QUALITY = 94
SUPERSAMPLE = 4

SLAB_TOP_X = 520.0
SLAB_BOTTOM_X = 455.0
CYAN_EDGE_WIDTH = 8.0
GOLD_SPINE_WIDTH = 12
MICRO_DOT_STEP = 24
TRIPTYCH_LEFT = 460
TRIPTYCH_DIVIDER_WIDTH = 4
TEXT_LEFT_X = 48
TEXT_RIGHT_CLEARANCE = 28

COBALT_GROUND = (19, 36, 94)
COBALT_MID = (27, 49, 122)
COBALT_BEZEL = (40, 70, 166)
BROADCAST_CYAN = (0, 229, 255)
GOLD = (255, 199, 46)
MINT = (110, 231, 183)
WHITE = (255, 255, 255)
SUBTITLE_LIGHT = (232, 236, 246)
DARK_INK = (8, 9, 18)

SHADOW_RGBA = (8, 9, 18, 215)
SUBTITLE_SHADOW_RGBA = (8, 9, 18, 175)
MICRO_DOT_RGBA = (255, 255, 255, 42)
DIVIDER_SHEEN_RGBA = (255, 255, 255, 68)

DEFAULT_FONT_PATH = "C:/Windows/Fonts/malgunbd.ttf"

_MONTH_ABBR = (
    "JAN", "FEB", "MAR", "APR", "MAY", "JUN",
    "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
)
_MONTH_FULL = (
    "JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE",
    "JULY", "AUGUST", "SEPTEMBER", "OCTOBER", "NOVEMBER", "DECEMBER",
)

_FRAME_SAMPLE_FRACTIONS_5 = (0.18, 0.34, 0.50, 0.66, 0.82)
_FRAME_SAMPLE_FRACTIONS_3 = (0.25, 0.50, 0.75)

_LAPLACIAN_KERNEL = ImageFilter.Kernel(
    size=(3, 3),
    kernel=(0, -1, 0, -1, 4, -1, 0, -1, 0),
    scale=1,
    offset=128,
)


@dataclass(frozen=True)
class ThumbnailCopy:
    kicker: str
    title_lines: tuple[str, str, str]
    date_label: str
    subtitle: str


def slab_right_x(y: float) -> float:
    """Return the x coordinate of the diagonal cobalt slab edge at vertical position y."""
    clamped_y = max(0.0, min(float(THUMB_HEIGHT), float(y)))
    return SLAB_TOP_X + (SLAB_BOTTOM_X - SLAB_TOP_X) * (clamped_y / float(THUMB_HEIGHT))


def max_text_width_at(y_bottom: float, *, left_x: int = TEXT_LEFT_X, clearance: int = TEXT_RIGHT_CLEARANCE) -> int:
    """Return the widest text ink span allowed at y_bottom without touching the cyan edge."""
    inner_cyan_x = slab_right_x(y_bottom) - (CYAN_EDGE_WIDTH / 2.0)
    return max(40, int(math.floor(inner_cyan_x - clearance - left_x)))


def _load_font(size: int, font_path: str = DEFAULT_FONT_PATH) -> ImageFont.FreeTypeFont:
    resolved = _resolve_font_path(font_path)
    return ImageFont.truetype(resolved, max(8, int(round(size))))


def _ink_box(draw: ImageDraw.ImageDraw, font: ImageFont.FreeTypeFont, text: str) -> tuple[int, int, int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])


def _ink_width(draw: ImageDraw.ImageDraw, font: ImageFont.FreeTypeFont, text: str) -> int:
    x0, _, x1, _ = _ink_box(draw, font, text)
    return max(0, x1 - x0)


def _fit_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_width: int,
    start_size: int,
    min_size: int,
    *,
    font_path: str = DEFAULT_FONT_PATH,
) -> tuple[ImageFont.FreeTypeFont, str, int]:
    cleaned = normalize_text(text).strip()
    if not cleaned:
        return _load_font(start_size, font_path), "", start_size

    floor = max(8, int(min_size))
    size = max(floor, int(start_size))
    while size > floor:
        font = _load_font(size, font_path)
        if _ink_width(draw, font, cleaned) <= max_width:
            return font, cleaned, size
        size -= 1

    font = _load_font(floor, font_path)
    if _ink_width(draw, font, cleaned) <= max_width:
        return font, cleaned, floor

    trimmed = cleaned
    while len(trimmed) > 1 and _ink_width(draw, font, trimmed + "...") > max_width:
        trimmed = trimmed[:-1].rstrip()
    return font, (trimmed + "...") if trimmed else "...", floor


def _parse_date(value) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not value:
        return None
    raw = str(value).strip()[:10].replace(".", "-")
    try:
        return date.fromisoformat(raw)
    except ValueError:
        return None


def _parse_int(value) -> int:
    if value is None or isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value
    text = str(value).strip().replace(",", "")
    if not text:
        return 0
    try:
        return int(float(text))
    except ValueError:
        return 0


def _row_views(row: Mapping) -> int:
    meta = row.get("_meta")
    if isinstance(meta, Mapping) and meta.get("views") is not None:
        return _parse_int(meta.get("views"))
    for key in ("views", "last_views"):
        val = _parse_int(row.get(key))
        if val > 0:
            return val
    return 0


def _row_rank(row: Mapping, fallback_index: int) -> int:
    raw = str(row.get("rank") or "").strip()
    if raw.isascii() and raw.isdigit():
        return int(raw)
    return 10_000_000 + fallback_index


def _row_release_date(row: Mapping) -> date | None:
    meta = row.get("_meta")
    if isinstance(meta, Mapping) and meta.get("release_date"):
        parsed = _parse_date(meta.get("release_date"))
        if parsed is not None:
            return parsed
    return _parse_date(row.get("release_date"))


def _active_rows(rows: Sequence[Mapping]) -> list[Mapping]:
    if not rows:
        return []
    ranked_rows = [
        r for r in rows
        if str(r.get("rank") or "").strip().isascii()
        and str(r.get("rank") or "").strip().isdigit()
    ]
    return ranked_rows if ranked_rows else list(rows)


def load_chart_rows(csv_path: str | Path) -> list[dict]:
    """Load active chart rows from a SongRanking CSV file."""
    path = Path(csv_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Chart CSV not found: {path}")
    if not path.is_file():
        raise ValueError(f"Chart CSV path is not a regular file: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [dict(r) for r in _active_rows(rows)]


def _format_date_range(start_d: date, end_d: date) -> str:
    if start_d > end_d:
        start_d, end_d = end_d, start_d
    if start_d == end_d:
        return f"{_MONTH_ABBR[start_d.month - 1]} {start_d.day}"
    if start_d.year == end_d.year and start_d.month == end_d.month:
        return f"{_MONTH_ABBR[start_d.month - 1]} {start_d.day} - {end_d.day}"
    return (
        f"{_MONTH_ABBR[start_d.month - 1]} {start_d.day} - "
        f"{_MONTH_ABBR[end_d.month - 1]} {end_d.day}"
    )


def _format_month_year(ref_date: date) -> str:
    return f"{_MONTH_FULL[ref_date.month - 1]} {ref_date.year}"


def resolve_chart_copy(
    chart_name: str | None,
    rows: Sequence[Mapping],
    *,
    kicker: str | None = None,
    title_lines: Sequence[str] | None = None,
    date_label: str | None = None,
    subtitle: str | None = None,
    reference_date: date | None = None,
) -> ThumbnailCopy:
    """Resolve preset typography and date labels for a chart, applying any overrides."""
    active = _active_rows(rows)
    count = len(active)
    release_dates = [d for r in active if (d := _row_release_date(r)) is not None]
    ref_day = reference_date or date.today()
    name = (chart_name or "").strip().lower()

    if name == "kpop_new_week":
        default_kicker = "WEEKLY CHART"
        default_lines = ("NEW", "K-POP", "SONGS")
        if release_dates:
            default_date = _format_date_range(min(release_dates), max(release_dates))
        else:
            default_date = _format_date_range(ref_day - timedelta(days=6), ref_day)
        noun = "OFFICIAL RELEASE" if count == 1 else "OFFICIAL RELEASES"
        default_subtitle = f"{count} {noun}" if count > 0 else "OFFICIAL RELEASES"
    elif name == "kpop_alltime":
        default_kicker = "ALL-TIME CHART"
        top_n = count if 0 < count < 200 else 200
        default_lines = (f"TOP {top_n}", "K-POP", "SONGS")
        default_date = _format_month_year(ref_day)
        default_subtitle = "MOST VIEWED ALL-TIME"
    elif name == "kpop_top_year":
        default_kicker = "YEARLY CHART"
        default_lines = ("TOP 100", "THIS", "YEAR")
        default_date = _format_month_year(ref_day)
        default_subtitle = "LAST 365 DAYS"
    elif name == "kpop_weekly_gainers":
        default_kicker = "TRENDING CHART"
        default_lines = ("WEEKLY", "TOP", "GAINERS")
        default_date = _format_date_range(ref_day - timedelta(days=6), ref_day)
        default_subtitle = f"{count} FASTEST RISING" if count > 0 else "FASTEST RISING"
    elif name == "jpop_alltime":
        default_kicker = "ALL-TIME CHART"
        top_n = count if 0 < count < 100 else 100
        default_lines = (f"TOP {top_n}", "J-POP", "SONGS")
        default_date = _format_month_year(ref_day)
        default_subtitle = "MOST VIEWED ALL-TIME"
    elif name in ("kpop_newest", "jpop_newest"):
        genre_label = "J-POP" if name.startswith("jpop") else "K-POP"
        default_kicker = "NEW RELEASES"
        default_lines = ("NEW", genre_label, "SONGS")
        if release_dates:
            default_date = _format_date_range(min(release_dates), max(release_dates))
        else:
            default_date = _format_month_year(ref_day)
        noun = "OFFICIAL RELEASE" if count == 1 else "OFFICIAL RELEASES"
        default_subtitle = f"{count} {noun}" if count > 0 else "OFFICIAL RELEASES"
    else:
        tokens = [
            t.upper().replace("KPOP", "K-POP").replace("JPOP", "J-POP")
            for t in name.split("_")
            if t
        ]
        if len(tokens) >= 3:
            default_lines = (tokens[0], tokens[1], " ".join(tokens[2:]))
        elif len(tokens) == 2:
            default_lines = ("TOP", tokens[0], tokens[1])
        elif len(tokens) == 1:
            default_lines = ("TOP", tokens[0], "SONGS")
        else:
            default_lines = ("TOP", "MUSIC", "SONGS")
        default_kicker = "MUSIC CHART"
        default_date = _format_month_year(ref_day)
        noun = "FEATURED SONG" if count == 1 else "FEATURED SONGS"
        default_subtitle = f"{count} {noun}" if count > 0 else "FEATURED SONGS"

    if title_lines is not None:
        raw_lines = [str(line).strip() for line in title_lines]
        while len(raw_lines) < 3:
            raw_lines.append("")
        resolved_lines = (raw_lines[0], raw_lines[1], raw_lines[2])
    else:
        resolved_lines = default_lines

    return ThumbnailCopy(
        kicker=(kicker if kicker is not None else default_kicker).strip(),
        title_lines=resolved_lines,
        date_label=(date_label if date_label is not None else default_date).strip(),
        subtitle=(subtitle if subtitle is not None else default_subtitle).strip(),
    )


def select_triptych_songs(rows: Sequence[Mapping], limit: int = 3) -> list[dict]:
    """
    Order active rows by highest profile (views descending, then chart rank
    ascending) and deduplicate by YouTube video ID.
    """
    active = _active_rows(rows)
    indexed = list(enumerate(active))
    indexed.sort(key=lambda item: (-_row_views(item[1]), _row_rank(item[1], item[0])))

    selected: list[dict] = []
    seen_ids: set[str] = set()
    for _, row in indexed:
        url = str(row.get("url") or "").strip()
        video_id = extract_video_id(url) if url else str(row.get("video_id") or "").strip()
        if not video_id or video_id in seen_ids:
            continue
        seen_ids.add(video_id)
        item = dict(row)
        item["_video_id"] = video_id
        selected.append(item)
        if limit > 0 and len(selected) >= limit:
            break
    return selected


def _row_is_black_bar(row_values: Sequence[int]) -> bool:
    if not row_values:
        return False
    mean_val = sum(row_values) / len(row_values)
    if mean_val > 14.0:
        return False
    sorted_vals = sorted(row_values)
    p95 = sorted_vals[int(0.95 * (len(sorted_vals) - 1))]
    return p95 <= 24


def trim_cinema_bars(img: Image.Image) -> Image.Image:
    """
    Detect and trim solid black letterbox (top/bottom) and pillarbox
    (left/right) bars while keeping dark non-letterbox scenes intact.
    """
    w, h = img.size
    if w < 16 or h < 16:
        return img

    sample_w = min(w, 320)
    gray_rows = img.convert("L").resize((sample_w, h), Image.Resampling.BILINEAR)
    raw_rows = gray_rows.tobytes()

    top = 0
    while top < h:
        offset = top * sample_w
        if not _row_is_black_bar(raw_rows[offset : offset + sample_w]):
            break
        top += 1

    bottom = h - 1
    while bottom > top:
        offset = bottom * sample_w
        if not _row_is_black_bar(raw_rows[offset : offset + sample_w]):
            break
        bottom -= 1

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

    left = 0
    while left < cw:
        offset = left * sample_h
        if not _row_is_black_bar(raw_cols[offset : offset + sample_h]):
            break
        left += 1

    right = cw - 1
    while right > left:
        offset = right * sample_h
        if not _row_is_black_bar(raw_cols[offset : offset + sample_h]):
            break
        right -= 1

    bar_left = left if left >= 4 else 0
    bar_right = (cw - 1 - right) if (cw - 1 - right) >= 4 else 0
    x0 = bar_left + (2 if bar_left > 0 else 0)
    x1 = cw - bar_right - (2 if bar_right > 0 else 0)
    if x1 - x0 < int(cw * 0.50):
        x0, x1 = 0, cw

    if x0 > 0 or x1 < cw:
        return cropped_v.crop((x0, 0, x1, ch))
    return cropped_v


def score_frame(img: Image.Image) -> float:
    """
    Score a candidate MV frame for thumbnail quality: prefers sharp, well-lit,
    vivid frames and heavily penalizes dark/black fade frames or blown-out flashes.
    """
    trimmed = trim_cinema_bars(img).convert("RGB")
    thumb_w = min(trimmed.width, 320)
    thumb_h = max(1, int(round(trimmed.height * (thumb_w / max(1, trimmed.width)))))
    small = trimmed.resize((thumb_w, thumb_h), Image.Resampling.BILINEAR)
    gray = small.convert("L")

    stat = ImageStat.Stat(gray)
    mean_luma = stat.mean[0]
    std_luma = stat.stddev[0]

    pixels = gray.tobytes()
    total_px = max(1, len(pixels))
    dark_ratio = sum(1 for p in pixels if p < 18) / total_px

    if mean_luma < 14.0 or dark_ratio > 0.85:
        return -1000.0 + mean_luma

    edges = gray.filter(_LAPLACIAN_KERNEL)
    sharpness = ImageStat.Stat(edges).stddev[0]

    hsv_sat = ImageStat.Stat(small.convert("HSV").getchannel("S")).mean[0]

    # Exposure comfort curve peaks between luma 65 and 185 and drops at extremes.
    if mean_luma < 55.0:
        exposure_penalty = (55.0 - mean_luma) * 2.5
    elif mean_luma > 210.0:
        exposure_penalty = (mean_luma - 210.0) * 3.0
    else:
        exposure_penalty = 0.0

    dark_penalty = max(0.0, dark_ratio - 0.35) * 180.0
    return (
        sharpness * 2.4
        + min(std_luma, 80.0) * 1.1
        + hsv_sat * 0.25
        - exposure_penalty
        - dark_penalty
    )


def _sample_timestamps(duration: float) -> tuple[float, ...]:
    if duration <= 0.5:
        return (0.0,)
    fracs = _FRAME_SAMPLE_FRACTIONS_3 if duration < 4.0 else _FRAME_SAMPLE_FRACTIONS_5
    return tuple(round(max(0.0, min(duration - 0.1, duration * f)), 3) for f in fracs)


def extract_best_frame(clip_path: str | Path) -> Image.Image | None:
    """Sample 3-5 frames from a local MP4 clip via ffmpeg and return the sharpest well-lit frame."""
    path_str = str(clip_path)
    if not os.path.isfile(path_str):
        return None

    duration = encoding._cached_duration(path_str)
    if duration is None or duration <= 0:
        duration = 15.0
    timestamps = _sample_timestamps(duration)

    best_img: Image.Image | None = None
    best_score = float("-inf")

    with tempfile.TemporaryDirectory(prefix="sr_thumb_") as tmp_dir:
        for idx, ts in enumerate(timestamps):
            frame_path = os.path.join(tmp_dir, f"frame_{idx}.png")
            cmd = [
                "ffmpeg", "-v", "error", "-y",
                "-ss", f"{ts:.3f}",
                "-i", path_str,
                "-frames:v", "1",
                frame_path,
            ]
            try:
                result = subprocess.run(
                    cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20,
                )
            except (OSError, subprocess.SubprocessError):
                continue
            if result.returncode != 0 or not os.path.isfile(frame_path):
                continue
            try:
                with Image.open(frame_path) as loaded:
                    frame = loaded.convert("RGB")
            except OSError:
                continue
            score = score_frame(frame)
            if score > best_score:
                best_score = score
                best_img = frame

    return best_img


def find_local_clip(
    url: str,
    video_id: str | None = None,
    clip_paths: Mapping[str, str] | None = None,
) -> str | None:
    """Locate a local raw MP4 clip for a song via explicit paths, cached_clip, or raw candidates."""
    vid = video_id or (extract_video_id(url) if url else "")
    if clip_paths:
        for key in (vid, url):
            if key and key in clip_paths and os.path.isfile(clip_paths[key]):
                return clip_paths[key]

    if url:
        cached = encoding.cached_clip(url)
        if cached and os.path.isfile(cached):
            return cached

    if vid:
        for candidate in encoding.list_raw_candidates(vid):
            if os.path.isfile(candidate):
                return candidate
    return None


def fetch_youtube_thumbnail(video_id: str, *, timeout: float = 10.0) -> Image.Image | None:
    """Fetch maxresdefault.jpg or hqdefault.jpg from YouTube for a video ID."""
    if not video_id:
        return None
    for variant in ("maxresdefault.jpg", "hqdefault.jpg"):
        url = f"https://i.ytimg.com/vi/{video_id}/{variant}"
        try:
            response = requests.get(url, timeout=timeout)
        except requests.RequestException:
            continue
        if response.status_code != 200 or not response.content:
            continue
        try:
            with Image.open(io.BytesIO(response.content)) as loaded:
                img = loaded.convert("RGB")
        except OSError:
            continue
        # YouTube serves a 120x90 grey placeholder when a thumbnail variant does not exist.
        if img.width <= 120 and img.height <= 90:
            continue
        return img
    return None


def collect_panel_images(
    rows: Sequence[Mapping],
    *,
    max_panels: int = 3,
    clip_paths: Mapping[str, str] | None = None,
    allow_remote: bool = True,
) -> list[Image.Image]:
    """
    Gather up to `max_panels` MV images from the chart's top songs, preferring
    local cached raw clips before optional YouTube thumbnail fallback.
    """
    candidates = select_triptych_songs(rows, limit=0)
    panels: list[Image.Image] = []
    for song in candidates:
        if len(panels) >= max_panels:
            break
        url = str(song.get("url") or "").strip()
        video_id = song["_video_id"]
        frame: Image.Image | None = None

        local_clip = find_local_clip(url, video_id=video_id, clip_paths=clip_paths)
        if local_clip:
            frame = extract_best_frame(local_clip)

        if frame is None and allow_remote:
            frame = fetch_youtube_thumbnail(video_id)

        if frame is not None:
            panels.append(frame)
    return panels


def _detect_subject_focus_x(img: Image.Image, target_w_frac: float = 0.24) -> float:
    """
    Detect the horizontal focal center (0..1) of an MV frame over the upper 70%
    where faces and subjects sit.

    Combines local luminance gradient sharpness, an in-focus YCbCr human
    skin-tone mask (Cb in [77, 127], Cr in [133, 173]), and a mild center prior,
    then smooths with a 1D box window matching the target vertical strip width.
    """
    sample_w, sample_h = 160, 90
    rgb = img.convert("RGB").resize((sample_w, sample_h), Image.Resampling.BILINEAR)
    ycbcr = np.asarray(rgb.convert("YCbCr"), dtype=np.float32)

    y_start = int(round(sample_h * 0.06))
    y_end = int(round(sample_h * 0.70))
    y_chan = ycbcr[y_start:y_end, :, 0]
    cb_chan = ycbcr[y_start:y_end, :, 1]
    cr_chan = ycbcr[y_start:y_end, :, 2]

    # Local luminance gradient magnitude (in-focus features vs blurry bokeh).
    gx = np.abs(np.diff(y_chan, axis=1, prepend=y_chan[:, :1]))
    gy = np.abs(np.diff(y_chan, axis=0, prepend=y_chan[:1, :]))
    grad = np.hypot(gx, gy)
    grad_clean = np.clip(grad - 6.0, 0.0, 38.0)

    # 7x7 separable local sharpness map separates crisp facial regions from smooth bokeh.
    k = 7
    pad = k // 2
    g_pad = np.pad(grad_clean, ((pad, pad), (pad, pad)), mode="edge")
    cs_v = np.cumsum(np.pad(g_pad, ((1, 0), (0, 0))), axis=0)
    v_blur = (cs_v[k:, :] - cs_v[:-k, :]) / float(k)
    cs_h = np.cumsum(np.pad(v_blur, ((0, 0), (1, 0))), axis=1)
    local_sharp = (cs_h[:, k:] - cs_h[:, :-k]) / float(k)

    # YCbCr skin-tone mask gated by local sharpness and smooth skin interior.
    skin_mask = (
        (y_chan >= 48.0) & (y_chan <= 235.0)
        & (cb_chan >= 77.0) & (cb_chan <= 127.0)
        & (cr_chan >= 133.0) & (cr_chan <= 173.0)
    ).astype(np.float32)
    smooth_skin = skin_mask * np.clip(1.0 - (grad / 45.0), 0.15, 1.0)
    in_focus_skin = smooth_skin * np.clip(local_sharp / 7.0, 0.0, 1.5)

    # Slight vertical preference for portrait face band over top banners/ceiling lights.
    vy = np.linspace(0.0, 1.0, y_chan.shape[0], dtype=np.float32)[:, None]
    v_weight = 0.65 + 0.35 * np.exp(-(((vy - 0.50) / 0.38) ** 2))

    edge_col = (grad_clean * v_weight).mean(axis=0)
    skin_col = (in_focus_skin * v_weight).mean(axis=0)

    edge_max = float(edge_col.max())
    skin_max = float(skin_col.max())
    if edge_max <= 1e-6 and skin_max <= 1e-6:
        return 0.5

    e_norm = edge_col / (edge_max + 1e-6)
    s_norm = skin_col / (skin_max + 1e-6)
    has_skin = float(in_focus_skin.mean()) > 0.012
    raw_profile = (0.42 * e_norm + 0.58 * s_norm) if has_skin else e_norm

    u = (np.arange(sample_w, dtype=np.float32) + 0.5) / float(sample_w)
    prior = 0.45 + 0.55 * np.exp(-(((u - 0.5) / 0.36) ** 2))
    profile = raw_profile * prior

    win_w = max(12, min(sample_w - 2, int(round(sample_w * max(0.20, min(0.65, target_w_frac))))))
    # Subtle center-weighted box kernel integrates the full strip width while centering
    # narrow subjects cleanly instead of picking the leftmost index of a flat plateau.
    kernel = (0.75 + 0.25 * np.hanning(win_w)).astype(np.float32)
    kernel /= float(kernel.sum())
    smoothed = np.convolve(profile, kernel, mode="valid")
    peak = float(smoothed.max())
    avg = float(smoothed.mean())
    if peak <= 1e-6 or (avg > 0.0 and peak < avg * 1.04):
        return 0.5

    peak_indices = np.flatnonzero(smoothed >= peak - 1e-5)
    best_start = float(peak_indices.mean())
    center_u = (best_start + (win_w / 2.0)) / float(sample_w)
    return float(np.clip(center_u, 0.16, 0.84))


def cover_crop_panel(
    img: Image.Image,
    target_w: int,
    target_h: int,
    *,
    subject_dst_x: float | None = None,
    focus_x: float | None = None,
    focus_y: float = 0.35,
) -> Image.Image:
    """
    Trim cinema black bars and cover-crop `img` to `(target_w, target_h)`.

    When `focus_x` is None, detects the sharpest subject/face band via
    `_detect_subject_focus_x` so off-center idols stay framed inside the strip.
    When `subject_dst_x` is provided, places that focal center at `subject_dst_x`
    inside the output panel (keeping panel 1 subjects clear of the diagonal slab).
    """
    cleaned = trim_cinema_bars(img).convert("RGB")
    src_w, src_h = cleaned.size
    scale = max(target_w / max(1, src_w), target_h / max(1, src_h))
    scaled_w = max(target_w, int(round(src_w * scale)))
    scaled_h = max(target_h, int(round(src_h * scale)))
    resized = cleaned.resize((scaled_w, scaled_h), Image.Resampling.LANCZOS)

    window_frac = min(0.65, target_w / max(1.0, float(scaled_w)))
    resolved_focus_x = (
        max(0.0, min(1.0, float(focus_x)))
        if focus_x is not None
        else _detect_subject_focus_x(cleaned, target_w_frac=window_frac)
    )

    dst_cx = (target_w / 2.0) if subject_dst_x is None else float(subject_dst_x)
    crop_x = int(round((scaled_w * resolved_focus_x) - dst_cx))
    crop_x = max(0, min(scaled_w - target_w, crop_x))

    crop_y = int(round((scaled_h - target_h) * max(0.0, min(1.0, focus_y))))
    crop_y = max(0, min(scaled_h - target_h, crop_y))

    return resized.crop((crop_x, crop_y, crop_x + target_w, crop_y + target_h))


def _render_geometric_fallback(width: int, height: int) -> Image.Image:
    """Render a flat Royal Cobalt geometric right backdrop when zero MV images exist."""
    ss = SUPERSAMPLE
    w, h = width * ss, height * ss
    layer = Image.new("RGBA", (w, h), (*COBALT_MID, 255))
    draw = ImageDraw.Draw(layer)

    # Subtle 24 px micro-dot grid matching the broadcast slab.
    dot_r = int(round(1.4 * ss))
    step = MICRO_DOT_STEP * ss
    for y in range(step, h, step):
        for x in range(step, w, step):
            draw.ellipse((x - dot_r, y - dot_r, x + dot_r, y + dot_r), fill=(255, 255, 255, 28))

    # Flat concentric broadcast orbital echoes in the Channel Art palette.
    cx = int(round(width * 0.56 * ss))
    cy = int(round(height * 0.50 * ss))
    rings = (
        (170, 5, (*COBALT_BEZEL, 255), 0, 360),
        (240, 8, (*BROADCAST_CYAN, 220), 210, 335),
        (240, 8, (*BROADCAST_CYAN, 220), 35, 145),
        (315, 4, (*WHITE, 120), 165, 310),
        (315, 4, (*WHITE, 120), 345, 115),
        (390, 3, (*COBALT_BEZEL, 200), 0, 360),
    )
    for radius, stroke, color, start_deg, end_deg in rings:
        r = radius * ss
        bbox = (cx - r, cy - r, cx + r, cy + r)
        draw.arc(bbox, start=start_deg, end=end_deg, fill=color, width=stroke * ss)

    # Flat core emblem disc with mitered mint chevron.
    core_r = 96 * ss
    draw.ellipse((cx - core_r, cy - core_r, cx + core_r, cy + core_r), fill=(*COBALT_GROUND, 255))
    inner_r = 82 * ss
    draw.ellipse(
        (cx - inner_r, cy - inner_r, cx + inner_r, cy + inner_r),
        outline=(*COBALT_BEZEL, 255),
        width=4 * ss,
    )
    chev_w = 46 * ss
    chev_h = 30 * ss
    chev_t = 14 * ss
    top_y = cy - chev_h // 2
    chevron = [
        (cx, top_y),
        (cx + chev_w, top_y + chev_h),
        (cx + chev_w - chev_t, top_y + chev_h + chev_t),
        (cx, top_y + chev_t + 2 * ss),
        (cx - chev_w + chev_t, top_y + chev_h + chev_t),
        (cx - chev_w, top_y + chev_h),
    ]
    draw.polygon(chevron, fill=(*MINT, 255))

    return layer.resize((width, height), Image.Resampling.BOX).convert("RGB")


def _compose_triptych(canvas: Image.Image, panel_images: Sequence[Image.Image]) -> None:
    """Paste 0, 1, 2, or 3 cropped MV panels onto the right side of the 1280 x 720 canvas."""
    right_w = THUMB_WIDTH - TRIPTYCH_LEFT
    n = min(3, len(panel_images))
    if n == 0:
        fallback = _render_geometric_fallback(right_w + 12, THUMB_HEIGHT)
        canvas.paste(fallback, (TRIPTYCH_LEFT - 12, 0))
        return

    # Extend panel 1 slightly under the bottom of the diagonal slab so zero seam can show.
    bleed_left = 8
    span_x0 = TRIPTYCH_LEFT
    span_w = THUMB_WIDTH - span_x0

    if n == 1:
        splits = [(span_x0 - bleed_left, THUMB_WIDTH)]
        divider_xs: tuple[int, ...] = ()
    elif n == 2:
        mid = span_x0 + span_w // 2
        splits = [(span_x0 - bleed_left, mid), (mid, THUMB_WIDTH)]
        divider_xs = (mid,)
    else:
        w1 = span_w // 3
        w2 = (2 * span_w) // 3
        d1 = span_x0 + w1
        d2 = span_x0 + w2
        splits = [(span_x0 - bleed_left, d1), (d1, d2), (d2, THUMB_WIDTH)]
        divider_xs = (d1, d2)

    # At eye height (y = 0.28 * 720 ~ 202), the angled cobalt slab covers up to
    # x ~ 506, placing Panel 1's visible center near ~59% across its raw strip.
    face_y = THUMB_HEIGHT * 0.28
    visible_left_panel1 = slab_right_x(face_y) + (CYAN_EDGE_WIDTH / 2.0)

    for idx, ((x0, x1), raw_img) in enumerate(zip(splits, panel_images[:n])):
        panel_w = x1 - x0
        if idx == 0:
            vis_center = (visible_left_panel1 + x1) / 2.0
            subject_dst_x = max(panel_w * 0.58, vis_center - x0)
        else:
            subject_dst_x = panel_w / 2.0
        cropped = cover_crop_panel(
            raw_img,
            panel_w,
            THUMB_HEIGHT,
            subject_dst_x=subject_dst_x,
            focus_y=0.35,
        )
        canvas.paste(cropped, (x0, 0))

    if divider_xs:
        overlay = Image.new("RGBA", (THUMB_WIDTH, THUMB_HEIGHT), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        half = TRIPTYCH_DIVIDER_WIDTH // 2
        for dx in divider_xs:
            left_edge = dx - half
            right_edge = left_edge + TRIPTYCH_DIVIDER_WIDTH
            draw.rectangle((left_edge, 0, right_edge - 1, THUMB_HEIGHT - 1), fill=(*DARK_INK, 255))
            # Crisp 1 px white inner sheen flanking each vertical divider.
            draw.line((left_edge - 1, 0, left_edge - 1, THUMB_HEIGHT - 1), fill=DIVIDER_SHEEN_RGBA, width=1)
            draw.line((right_edge, 0, right_edge, THUMB_HEIGHT - 1), fill=DIVIDER_SHEEN_RGBA, width=1)
        composited = Image.alpha_composite(canvas.convert("RGBA"), overlay)
        canvas.paste(composited.convert("RGB"), (0, 0))


def _render_slab_overlay() -> Image.Image:
    """
    Render the left Royal Cobalt broadcast slab, 12 px gold left spine,
    24 px micro-dot grid, and 8 px cyan diagonal edge at 4x supersampling
    and BOX-downscale to 1280 x 720 for smooth anti-aliased edges.
    """
    ss = SUPERSAMPLE
    w, h = THUMB_WIDTH * ss, THUMB_HEIGHT * ss
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    top_x = SLAB_TOP_X * ss
    bot_x = SLAB_BOTTOM_X * ss
    slab_poly = [(0, 0), (top_x, 0), (bot_x, h), (0, h)]
    draw.polygon(slab_poly, fill=(*COBALT_GROUND, 255))

    # Micro-dot grid clipped strictly inside the cobalt slab interior.
    dot_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dot_draw = ImageDraw.Draw(dot_layer)
    step = MICRO_DOT_STEP * ss
    dot_r = int(round(1.35 * ss))
    max_dot_x = int(math.ceil(top_x))
    for y in range(step, h, step):
        edge_x = slab_right_x(y / ss) * ss - (CYAN_EDGE_WIDTH * ss)
        for x in range(step, max_dot_x, step):
            if x <= (GOLD_SPINE_WIDTH + 6) * ss:
                continue
            if x >= edge_x:
                break
            dot_draw.ellipse((x - dot_r, y - dot_r, x + dot_r, y + dot_r), fill=MICRO_DOT_RGBA)
    layer = Image.alpha_composite(layer, dot_layer)
    draw = ImageDraw.Draw(layer)

    # 12 px flat gold left spine.
    draw.rectangle((0, 0, GOLD_SPINE_WIDTH * ss - 1, h - 1), fill=(*GOLD, 255))

    # 8 px Broadcast Cyan diagonal strip along (SLAB_TOP_X, 0) -> (SLAB_BOTTOM_X, 720).
    dx = bot_x - top_x
    dy = float(h)
    length = math.hypot(dx, dy)
    nx = dy / length
    ny = -dx / length
    half_w = (CYAN_EDGE_WIDTH * ss) / 2.0
    # Extend ends past y=0 and y=h so top and bottom edges clip flush.
    ux = dx / length
    uy = dy / length
    pad = 24.0 * ss
    p0x, p0y = top_x - ux * pad, -uy * pad
    p1x, p1y = bot_x + ux * pad, h + uy * pad
    cyan_poly = [
        (p0x - nx * half_w, p0y - ny * half_w),
        (p0x + nx * half_w, p0y + ny * half_w),
        (p1x + nx * half_w, p1y + ny * half_w),
        (p1x - nx * half_w, p1y - ny * half_w),
    ]
    draw.polygon(cyan_poly, fill=(*BROADCAST_CYAN, 255))

    return layer.resize((THUMB_WIDTH, THUMB_HEIGHT), Image.Resampling.BOX)


def _draw_shadowed_text(
    draw: ImageDraw.ImageDraw,
    pos: tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int, int],
    shadow_offset: tuple[int, int] = (0, 4),
    shadow_fill: tuple[int, int, int, int] = SHADOW_RGBA,
) -> None:
    if not text:
        return
    x, y = pos
    ox, oy = shadow_offset
    draw.text((x + ox, y + oy), text, font=font, fill=shadow_fill)
    draw.text((x, y), text, font=font, fill=fill)


def _draw_slab_typography(
    canvas: Image.Image,
    copy: ThumbnailCopy,
    *,
    font_path: str = DEFAULT_FONT_PATH,
) -> dict[str, tuple[int, int, int, int]]:
    """
    Draw kicker, cyan rule, 3-line stacked title, flat gold date badge, and count
    subtitle on `canvas`. Returns drawn ink bounding boxes for verification/tests.
    """
    text_layer = Image.new("RGBA", (THUMB_WIDTH, THUMB_HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(text_layer)
    boxes: dict[str, tuple[int, int, int, int]] = {}

    # 1. Mint category kicker + crisp cyan rule.
    kicker_y = 66
    kicker_max_w = max_text_width_at(104)
    kicker_font, kicker_text, _ = _fit_text(
        draw, copy.kicker, kicker_max_w, start_size=26, min_size=16, font_path=font_path,
    )
    if kicker_text:
        bx0, by0, bx1, by1 = _ink_box(draw, kicker_font, kicker_text)
        draw_x = TEXT_LEFT_X - bx0
        draw_y = kicker_y - by0
        _draw_shadowed_text(
            draw, (draw_x, draw_y), kicker_text, kicker_font, (*MINT, 255),
            shadow_offset=(0, 2), shadow_fill=SUBTITLE_SHADOW_RGBA,
        )
        boxes["kicker"] = (TEXT_LEFT_X, kicker_y, TEXT_LEFT_X + (bx1 - bx0), kicker_y + (by1 - by0))

    rule_y = 112
    rule_w = min(124, max_text_width_at(rule_y + 4))
    draw.rectangle((TEXT_LEFT_X, rule_y, TEXT_LEFT_X + rule_w - 1, rule_y + 3), fill=(*BROADCAST_CYAN, 255))
    boxes["rule"] = (TEXT_LEFT_X, rule_y, TEXT_LEFT_X + rule_w, rule_y + 4)

    # 2. Huge 3-line stacked title (White / Broadcast Cyan / White).
    line_slots_y = (160, 276, 392)
    line_colors = ((*WHITE, 255), (*BROADCAST_CYAN, 255), (*WHITE, 255))
    line_max_ws = [max_text_width_at(slot_y + 92) for slot_y in line_slots_y]

    # Pick a uniform size when all 3 lines fit comfortably (>= 68 px); shrink only
    # extreme outlier lines individually below that floor so normal presets stay balanced.
    non_empty = [(i, normalize_text(t).strip()) for i, t in enumerate(copy.title_lines) if normalize_text(t).strip()]
    uniform_size = 104
    for i, text in non_empty:
        _, _, fitted_sz = _fit_text(
            draw, text, line_max_ws[i], start_size=104, min_size=68, font_path=font_path,
        )
        uniform_size = min(uniform_size, fitted_sz)

    for idx, (slot_y, color) in enumerate(zip(line_slots_y, line_colors)):
        raw_line = copy.title_lines[idx] if idx < len(copy.title_lines) else ""
        if not normalize_text(raw_line).strip():
            continue
        font, text, _ = _fit_text(
            draw, raw_line, line_max_ws[idx], start_size=uniform_size, min_size=34, font_path=font_path,
        )
        bx0, by0, bx1, by1 = _ink_box(draw, font, text)
        ink_h = by1 - by0
        # Vertically anchor within each ~88 px title slot so shrunken lines stay balanced.
        target_top = slot_y + max(0, (86 - ink_h) // 2)
        draw_x = TEXT_LEFT_X - bx0
        draw_y = target_top - by0
        _draw_shadowed_text(
            draw, (draw_x, draw_y), text, font, color,
            shadow_offset=(0, 5), shadow_fill=SHADOW_RGBA,
        )
        boxes[f"title_{idx}"] = (
            TEXT_LEFT_X,
            target_top,
            TEXT_LEFT_X + (bx1 - bx0),
            target_top + ink_h,
        )

    # 3. Flat gold date badge (#FFC72E + #080912 bold text).
    badge_y0 = 526
    badge_h = 60
    badge_y1 = badge_y0 + badge_h
    badge_max_w = max_text_width_at(badge_y1)
    badge_pad_x = 22
    date_font, date_text, _ = _fit_text(
        draw, copy.date_label, max(40, badge_max_w - 2 * badge_pad_x),
        start_size=31, min_size=16, font_path=font_path,
    )
    if date_text:
        dbx0, dby0, dbx1, dby1 = _ink_box(draw, date_font, date_text)
        ink_w = dbx1 - dbx0
        ink_h = dby1 - dby0
        badge_w = min(badge_max_w, max(min(336, badge_max_w), ink_w + 2 * badge_pad_x))
        draw.rectangle(
            (TEXT_LEFT_X, badge_y0, TEXT_LEFT_X + badge_w - 1, badge_y1 - 1),
            fill=(*GOLD, 255),
        )
        text_x = TEXT_LEFT_X + badge_pad_x - dbx0
        text_y = badge_y0 + (badge_h - ink_h) // 2 - dby0
        draw.text((text_x, text_y), date_text, font=date_font, fill=(*DARK_INK, 255))
        boxes["date_badge"] = (TEXT_LEFT_X, badge_y0, TEXT_LEFT_X + badge_w, badge_y1)

    # 4. Clean count subtitle underneath the date badge.
    sub_y = 616
    sub_max_w = max_text_width_at(sub_y + 34)
    sub_font, sub_text, _ = _fit_text(
        draw, copy.subtitle, sub_max_w, start_size=26, min_size=15, font_path=font_path,
    )
    if sub_text:
        sbx0, sby0, sbx1, sby1 = _ink_box(draw, sub_font, sub_text)
        draw_x = TEXT_LEFT_X - sbx0
        draw_y = sub_y - sby0
        _draw_shadowed_text(
            draw, (draw_x, draw_y), sub_text, sub_font, (*SUBTITLE_LIGHT, 255),
            shadow_offset=(0, 2), shadow_fill=SUBTITLE_SHADOW_RGBA,
        )
        boxes["subtitle"] = (TEXT_LEFT_X, sub_y, TEXT_LEFT_X + (sbx1 - sbx0), sub_y + (sby1 - sby0))

    composited = Image.alpha_composite(canvas.convert("RGBA"), text_layer)
    canvas.paste(composited.convert("RGB"), (0, 0))
    return boxes


def render_thumbnail_image(
    copy: ThumbnailCopy,
    panel_images: Sequence[Image.Image] = (),
    *,
    font_path: str = DEFAULT_FONT_PATH,
) -> tuple[Image.Image, dict[str, tuple[int, int, int, int]]]:
    """Compose a 1280 x 720 RGB thumbnail image and return `(image, layout_boxes)`."""
    canvas = Image.new("RGB", (THUMB_WIDTH, THUMB_HEIGHT), COBALT_GROUND)
    _compose_triptych(canvas, panel_images)
    slab = _render_slab_overlay()
    canvas = Image.alpha_composite(canvas.convert("RGBA"), slab).convert("RGB")
    boxes = _draw_slab_typography(canvas, copy, font_path=font_path)
    return canvas, boxes


def encode_thumbnail_jpeg(
    img: Image.Image,
    *,
    quality: int = DEFAULT_JPEG_QUALITY,
    max_bytes: int = MAX_THUMBNAIL_BYTES,
) -> bytes:
    """Encode an RGB image as JPEG guaranteed to stay within `max_bytes`."""
    rgb = img.convert("RGB")
    q = max(20, min(98, int(quality)))
    while True:
        buf = io.BytesIO()
        save_kwargs = {"format": "JPEG", "quality": q, "optimize": True, "progressive": True}
        if q <= 82:
            save_kwargs["subsampling"] = 2
        rgb.save(buf, **save_kwargs)
        payload = buf.getvalue()
        if len(payload) <= max_bytes or q <= 20:
            return payload
        q = max(20, q - 4)


def save_thumbnail_jpeg(
    img: Image.Image,
    output_path: str | Path,
    *,
    quality: int = DEFAULT_JPEG_QUALITY,
    max_bytes: int = MAX_THUMBNAIL_BYTES,
) -> Path:
    """Atomically write a JPEG thumbnail <= `max_bytes` to `output_path`."""
    dest = Path(output_path).expanduser()
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = encode_thumbnail_jpeg(img, quality=quality, max_bytes=max_bytes)
    tmp_path = dest.parent / f".{dest.name}.{os.getpid()}.tmp"
    try:
        tmp_path.write_bytes(payload)
        os.replace(tmp_path, dest)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return dest


def generate_chart_thumbnail(
    rows: Sequence[Mapping],
    output_path: str | Path,
    *,
    chart_name: str | None = None,
    panel_images: Sequence[Image.Image] | None = None,
    clip_paths: Mapping[str, str] | None = None,
    allow_remote: bool = True,
    kicker: str | None = None,
    title_lines: Sequence[str] | None = None,
    date_label: str | None = None,
    subtitle: str | None = None,
    reference_date: date | None = None,
    font_path: str = DEFAULT_FONT_PATH,
    quality: int = DEFAULT_JPEG_QUALITY,
) -> Path:
    """End-to-end thumbnail generator from chart rows to a saved 1280 x 720 JPEG."""
    copy = resolve_chart_copy(
        chart_name,
        rows,
        kicker=kicker,
        title_lines=title_lines,
        date_label=date_label,
        subtitle=subtitle,
        reference_date=reference_date,
    )
    images = (
        list(panel_images)
        if panel_images is not None
        else collect_panel_images(
            rows,
            max_panels=3,
            clip_paths=clip_paths,
            allow_remote=allow_remote,
        )
    )
    img, _ = render_thumbnail_image(copy, images, font_path=font_path)
    return save_thumbnail_jpeg(img, output_path, quality=quality)


def generate_chart_thumbnail_from_csv(
    csv_path: str | Path,
    output_path: str | Path,
    *,
    chart_name: str | None = None,
    allow_remote: bool = True,
    kicker: str | None = None,
    title_lines: Sequence[str] | None = None,
    date_label: str | None = None,
    subtitle: str | None = None,
    reference_date: date | None = None,
    font_path: str = DEFAULT_FONT_PATH,
    quality: int = DEFAULT_JPEG_QUALITY,
) -> Path:
    """Load rows from `csv_path` and generate a 1280 x 720 JPEG thumbnail."""
    rows = load_chart_rows(csv_path)
    return generate_chart_thumbnail(
        rows,
        output_path,
        chart_name=chart_name,
        allow_remote=allow_remote,
        kicker=kicker,
        title_lines=title_lines,
        date_label=date_label,
        subtitle=subtitle,
        reference_date=reference_date,
        font_path=font_path,
        quality=quality,
    )
