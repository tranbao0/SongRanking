"""
Automated 1280 x 720 YouTube thumbnail generator for 16:9 SongRanking charts.

The default obsidian_plum_slab layout (old name cobalt_slab) renders the
K-Total single hero design: a 4x supersampled Velvet Plum left slab with a
Seoul Rose left spine, a Signal Gold diagonal cut, a faint micro-dot grid, and
stacked Barlow Condensed + Pretendard typography paired with one full-height
hero panel on the right sourced from the chart's #1 highest-profile song, or
the next song with a single focused face or a clear face (cached local chorus
clip frame first, official YouTube thumbnail fallback, cinema-bar
auto-trimmed).

A chart with `thumbnail_layout: multi_face` gets four edge-to-edge 320 px
portrait columns of four distinct acts instead, split by thin Stage Obsidian
gaps, over a solid Stage Obsidian bottom band holding a short headline and the
date pill, or each column's year on charts that span several years (see
render_multi_face_image).

Every face comes from assets/fonts (Barlow Condensed Black for headlines and
numerals, Pretendard for labels, dates and Hangul), so Windows and WSL renders
match and no system font is needed.
"""

from __future__ import annotations

import csv
import io
import math
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageStat

import charts
from render import encoding, face_detect
from render.cinema_bars import bar_crop_box
from render.overlay import _draw_at_origin, _font_cmap, _parse_release_date, _text_bbox, ellipsize_to_fit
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
DIAGONAL_CUT_WIDTH = 6.0
SPINE_WIDTH = 12
MICRO_DOT_STEP = 24
HERO_PANEL_LEFT = 455
TEXT_LEFT_X = 48
TEXT_RIGHT_CLEARANCE = 28

# K-Total palette (Seoul Chart Editorial). Signal Gold is for numbers only
# (TOP N counts, rank numerals, years on chapter cards stay Warm Paper).
STAGE_OBSIDIAN = (12, 10, 18)
VELVET_PLUM = (24, 17, 36)
HAIRLINE = (42, 33, 62)
WARM_PAPER = (244, 241, 234)
MUTED_NEUTRAL = (176, 170, 184)
SEOUL_ROSE = (255, 46, 122)
SIGNAL_GOLD = (255, 199, 46)

# Older palette names. Only the intro and outro cards still use them; they go
# once those cards move to the K-Total palette.
COBALT_GROUND = (19, 36, 94)
COBALT_MID = (27, 49, 122)
COBALT_BEZEL = (40, 70, 166)
BROADCAST_CYAN = (0, 229, 255)
GOLD = (255, 199, 46)
MINT = (110, 231, 183)
WHITE = (255, 255, 255)
SUBTITLE_LIGHT = (232, 236, 246)
DARK_INK = (8, 9, 18)

SHADOW_RGBA = (*STAGE_OBSIDIAN, 215)
SUBTITLE_SHADOW_RGBA = (*STAGE_OBSIDIAN, 175)
MICRO_DOT_RGBA = (*WARM_PAPER, 22)

# Bundled faces. A caller's font_path never replaces them: the style's
# font_bold still names a system face, and the brand needs these exact ones.
DISPLAY_FONT_PATH = str(config.FONTS_DIR / "BarlowCondensed-Black.ttf")
UI_FONT_PATH = str(config.FONTS_DIR / "Pretendard-ExtraBold.otf")
UI_BOLD_FONT_PATH = str(config.FONTS_DIR / "Pretendard-Bold.otf")
UI_SEMIBOLD_FONT_PATH = str(config.FONTS_DIR / "Pretendard-SemiBold.otf")
_BRAND_FONT_PATHS = frozenset((DISPLAY_FONT_PATH, UI_FONT_PATH, UI_BOLD_FONT_PATH, UI_SEMIBOLD_FONT_PATH))
DEFAULT_FONT_PATH = UI_FONT_PATH
_TOP_N_RE = re.compile(r"^TOP\s+\d", re.IGNORECASE)

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_GEN_ACT_NAME_RE = re.compile(
    r"(?:^|_)(?P<gen>[1-9](?:st|nd|rd|th)_gen)_(?P<cat>girl_group|boy_group)_acts(?:_top(?P<top>\d+))?(?:_|$)"
)
_GEN_TOKEN_RE = re.compile(r"^([1-9](?:st|nd|rd|th))_gen$")
_MULTI_YEAR_NAME_RE = re.compile(r"(?:^|_)top(?P<top>\d+)_by_year_(?P<first>\d{4})_(?P<last>\d{4})(?:_|$)")
_GROUP_CATEGORY_WORDS = {"girl_group": "GIRL", "boy_group": "BOY"}
_YOUTUBE_THUMB_VARIANTS = ("maxresdefault.jpg", "sddefault.jpg", "hqdefault.jpg")

_MONTH_ABBR = (
    "JAN", "FEB", "MAR", "APR", "MAY", "JUN",
    "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
)
_MONTH_FULL = (
    "JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE",
    "JULY", "AUGUST", "SEPTEMBER", "OCTOBER", "NOVEMBER", "DECEMBER",
)

_FRAME_SAMPLE_FRACTIONS_7 = (0.12, 0.24, 0.36, 0.50, 0.64, 0.76, 0.88)
_FRAME_SAMPLE_FRACTIONS_3 = (0.25, 0.50, 0.75)
_DENSE_PAIR_TARGET_LONG = 48
_DENSE_PAIR_TARGET_SHORT = 6
_SHARP_EVAL_MAX_WIDTH = 1024
_EXTRACT_MAX_WIDTH = 1280
_HERO_FOCUS_WINDOW_FRAC = 0.50
HERO_FOCUS_Y = 0.35

HERO_FACE_MIN_SCORE = 0.80
HERO_FACE_MIN_HEIGHT_PX = 100
HERO_FACE_MIN_EYE_SPAN = 0.30
HERO_FACE_EDGE_MARGIN_PX = 8
HERO_FACE_SCAN_SONGS = 5
TIMESTAMP_ZONE = (1120, 650)

HERO_RIVAL_MIN_SCORE = 0.70
HERO_RIVAL_IGNORED_RATIO = 0.30
HERO_RIVAL_COMPETING_RATIO = 0.60
HERO_RIVAL_SHARP_FRACTION = 0.60
HERO_PORTRAIT_HEIGHT_PX = (200.0, 460.0)
HERO_FOCUS_FACE_HEIGHT_PX = 128.0
HERO_FACE_MIN_SHARPNESS = 22.0
HERO_FACE_FULL_SHARPNESS = 45.0
HERO_FOCUS_RATIO_MIN = 1.0
HERO_FOCUS_RATIO_FULL = 4.0
HERO_PORTRAIT_WEIGHT = 400.0
HERO_FRAME_SCORE_WEIGHT = 0.25
_PORTRAIT_INFO_KEY = "songranking_hero_portrait"

# A clean hero: a single focused face of at least this portrait quality, with no overlay text.
HERO_CLEAN_MIN_QUALITY = 0.55
# Overlay text (captions, lyrics, speech bubbles, corner logos) is found on the hero panel
# at half scale: bright glyphs that a white top-hat filter isolates, grouped into lines.
HERO_TEXT_SCALE = 0.5
HERO_TEXT_KERNEL = 13
HERO_TEXT_CONTRAST = 60.0
HERO_TEXT_MIN_LUMA = 190.0
HERO_TEXT_MAX_CHROMA = 40.0
HERO_TEXT_MAX_STD = 18.0
HERO_TEXT_GLYPH_HEIGHT = (4, 45)
HERO_TEXT_LINE_GLYPHS = 3
HERO_TEXT_MIN_GLYPHS = 5
_OVERLAY_INFO_KEY = "songranking_hero_overlay"


DEFAULT_TITLE_MIN_SIZE = 68
MULTI_YEAR_TITLE_MIN_SIZE = 56


@dataclass(frozen=True)
class ThumbnailCopy:
    kicker: str
    title_lines: tuple[str, str, str]
    date_label: str
    subtitle: str
    title_min_size: int = DEFAULT_TITLE_MIN_SIZE


def slab_right_x(y: float) -> float:
    """Return the x coordinate of the diagonal slab edge at vertical position y."""
    clamped_y = max(0.0, min(float(THUMB_HEIGHT), float(y)))
    return SLAB_TOP_X + (SLAB_BOTTOM_X - SLAB_TOP_X) * (clamped_y / float(THUMB_HEIGHT))


def max_text_width_at(y_bottom: float) -> int:
    """Return the widest text ink span allowed at y_bottom without touching the diagonal cut."""
    inner_cut_x = slab_right_x(y_bottom) - (DIAGONAL_CUT_WIDTH / 2.0)
    return max(40, int(math.floor(inner_cut_x - TEXT_RIGHT_CLEARANCE - TEXT_LEFT_X)))


def brand_font_path(font_path: str | None = None) -> str:
    """The bundled face to draw with: `font_path` when it is a bundled face, else Pretendard ExtraBold."""
    return font_path if font_path in _BRAND_FONT_PATHS else UI_FONT_PATH


def display_font_path(text: str) -> str:
    """Barlow Condensed Black when it has every glyph of `text`, else Pretendard ExtraBold (Hangul, accents)."""
    cmap = _font_cmap(DISPLAY_FONT_PATH)
    cleaned = normalize_text(str(text or ""))
    if cmap is not None and all(ch.isspace() or ord(ch) in cmap for ch in cleaned):
        return DISPLAY_FONT_PATH
    return UI_FONT_PATH


def title_line_color(text: str) -> tuple[int, int, int]:
    """Signal Gold for a TOP N count line, Warm Paper for every other title line."""
    return SIGNAL_GOLD if _TOP_N_RE.match(normalize_text(str(text or "")).strip()) else WARM_PAPER


def _load_font(size: int, font_path: str = DEFAULT_FONT_PATH) -> ImageFont.FreeTypeFont:
    return _cached_font(brand_font_path(font_path), max(8, int(round(size))))


@lru_cache(maxsize=512)
def _cached_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def draw_stacked_bar_k(
    draw: ImageDraw.ImageDraw,
    left: float,
    top: float,
    height: float,
    *,
    alpha: float = 1.0,
    stem_rgb: tuple[int, int, int] = WARM_PAPER,
) -> tuple[float, float, float, float]:
    """
    Draw the flat Stacked-Bar K emblem with its top-left corner at `(left, top)`:
    a Warm Paper stem and lower diagonal leg, three stepped bars forming the
    upper-right arm (top bar Seoul Rose with a small Signal Gold cap). Draw it
    on a supersampled layer for smooth edges. Returns the emblem box.
    """
    if alpha <= 0.01 or height <= 0:
        return (left, top, left, top)
    a = int(round(255 * min(1.0, alpha)))
    h = float(height)

    def box(x0: float, y0: float, x1: float, y1: float) -> list[float]:
        return [left + x0 * h, top + y0 * h, left + x1 * h - 1, top + y1 * h - 1]

    bar_x = 0.3136
    long_w = 0.4614
    low_w = 0.2818
    paper = (*stem_rgb, a)
    draw.rectangle(box(0.0, 0.0, 0.25, 1.0), fill=paper)
    draw.rectangle(box(bar_x, 0.0, bar_x + long_w, 0.157), fill=(*SEOUL_ROSE, a))
    draw.rectangle(box(0.8409, 0.0, 0.9773, 0.157), fill=(*SIGNAL_GOLD, a))
    draw.rectangle(box(bar_x, 0.2159, bar_x + long_w, 0.3705), fill=paper)
    draw.rectangle(box(bar_x, 0.4318, bar_x + low_w, 0.5864), fill=paper)
    draw.polygon(
        [
            (left + bar_x * h, top + 0.4318 * h),
            (left + (bar_x + low_w) * h, top + 0.4318 * h),
            (left + 0.9773 * h, top + h),
            (left + 0.7045 * h, top + h),
        ],
        fill=paper,
    )
    return (left, top, left + 0.9773 * h, top + h)


def _ink_box(draw: ImageDraw.ImageDraw, font: ImageFont.FreeTypeFont, text: str) -> tuple[int, int, int, int]:
    return _text_bbox(draw, font, text)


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

    return font, ellipsize_to_fit(cleaned, lambda s: _ink_width(draw, font, s) <= max_width, "..."), floor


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
        parsed = _parse_release_date(meta.get("release_date"))
        if parsed is not None:
            return parsed
    return _parse_release_date(row.get("release_date"))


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


def _parse_generation_act_chart(name: str, definition: Mapping) -> tuple[str, str, int | None] | None:
    entity = str(definition.get("entity") or "").strip().lower()
    if entity == "song" or definition.get("release_year") or definition.get("published_within_days"):
        return None
    match = _GEN_ACT_NAME_RE.search(name)
    if entity != "act" and match is None:
        return None
    raw_gen = str(definition.get("generation") or (match.group("gen") if match else "")).strip().lower()
    raw_cat = str(definition.get("act_category") or (match.group("cat") if match else "")).strip().lower()
    gen_match = _GEN_TOKEN_RE.match(raw_gen)
    cat_word = _GROUP_CATEGORY_WORDS.get(raw_cat)
    if not gen_match or not cat_word:
        return None
    raw_limit = definition.get("limit")
    if isinstance(raw_limit, int) and not isinstance(raw_limit, bool) and raw_limit > 0:
        limit = raw_limit
    elif match and match.group("top"):
        limit = int(match.group("top")) or None
    else:
        limit = None
    return f"{gen_match.group(1).upper()} GEN", cat_word, limit


def _parse_multi_year_chart(name: str, definition: Mapping) -> tuple[str, int, int, int] | None:
    raw_years = definition.get("release_years")
    first_year = last_year = None
    if isinstance(raw_years, (list, tuple)) and len(raw_years) == 2:
        try:
            first_year, last_year = int(raw_years[0]), int(raw_years[1])
        except (TypeError, ValueError):
            first_year = last_year = None
    match = _MULTI_YEAR_NAME_RE.search(name)
    if first_year is None or last_year is None:
        if match is None:
            return None
        first_year, last_year = int(match.group("first")), int(match.group("last"))
    if first_year > last_year:
        return None
    raw_limit = definition.get("limit")
    if isinstance(raw_limit, int) and not isinstance(raw_limit, bool) and raw_limit > 0:
        limit = raw_limit
    elif match is not None:
        limit = max(1, int(match.group("top")))
    else:
        limit = 10
    genre = str(definition.get("genre") or "").strip().lower()
    genre_label = "J-POP" if (genre == "jpop" or name.startswith("jpop")) else "K-POP"
    return genre_label, limit, first_year, last_year


def resolve_chart_copy(
    chart_name: str | None,
    rows: Sequence[Mapping],
    *,
    kicker: str | None = None,
    title_lines: Sequence[str] | None = None,
    date_label: str | None = None,
    subtitle: str | None = None,
    reference_date: date | str | None = None,
    allow_incomplete_date: bool = False,
) -> ThumbnailCopy:
    """Resolve preset typography and date labels for a chart, applying any overrides."""
    active = _active_rows(rows)
    count = len(active)
    release_dates = [d for r in active if (d := _row_release_date(r)) is not None]
    name = (chart_name or "").strip().lower()
    definition = charts.load_definition(name, allow_unknown=True)
    ref_day = charts.resolve_chart_target_date(
        definition, reference_date, allow_incomplete_date=allow_incomplete_date,
    ) or charts.parse_target_date()

    default_title_min_size = DEFAULT_TITLE_MIN_SIZE
    if name == "kpop_new_week":
        default_kicker = "WEEKLY CHART"
        default_lines = ("NEW", "K-POP", "SONGS")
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
        top_n = count if 0 < count < 100 else 100
        default_lines = (f"TOP {top_n}", "THIS", "YEAR")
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
    elif (multi_year := _parse_multi_year_chart(name, definition)) is not None:
        genre_label, limit, first_year, last_year = multi_year
        default_kicker = ""
        default_lines = (f"TOP {limit}", f"{genre_label} SONGS", "EVERY YEAR")
        default_date = f"{first_year} - {last_year}"
        total_songs = count if count > 0 else (last_year - first_year + 1) * limit
        noun = "SONG" if total_songs == 1 else "SONGS"
        default_subtitle = f"{total_songs} {noun}"
        default_title_min_size = MULTI_YEAR_TITLE_MIN_SIZE
    elif (gen_act := _parse_generation_act_chart(name, definition)) is not None:
        gen_label, cat_word, limit = gen_act
        top_n = (count if 0 < count < limit else limit) if limit else count
        default_kicker = f"ALL-TIME TOP {top_n}" if top_n > 0 else "ALL-TIME CHART"
        default_lines = (gen_label, cat_word, "GROUPS")
        default_date = _format_month_year(ref_day)
        noun = "GROUP" if count == 1 else "GROUPS"
        default_subtitle = f"{count} {noun}" if count > 0 else "GROUPS"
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

    if definition.get("thumbnail_kicker") is not None:
        default_kicker = definition["thumbnail_kicker"]
    if definition.get("thumbnail_title") is not None:
        title_lines = definition["thumbnail_title"] if title_lines is None else title_lines
    if definition.get("thumbnail_subtitle") is not None:
        default_subtitle = definition["thumbnail_subtitle"]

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
        title_min_size=default_title_min_size,
    )


def _row_video_id(row: Mapping) -> str:
    url = str(row.get("url") or "").strip()
    return (extract_video_id(url) if url else str(row.get("video_id") or "").strip()) or ""


def select_hero_songs(rows: Sequence[Mapping], limit: int = 0) -> list[dict]:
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
        video_id = _row_video_id(row)
        if not video_id or video_id in seen_ids:
            continue
        seen_ids.add(video_id)
        item = dict(row)
        item["_video_id"] = video_id
        selected.append(item)
        if limit > 0 and len(selected) >= limit:
            break
    return selected


def select_hero_song(rows: Sequence[Mapping]) -> dict | None:
    """Return the chart's #1 highest-profile song, or None if no valid video exists."""
    candidates = select_hero_songs(rows, limit=1)
    return candidates[0] if candidates else None


TOP_HERO_REASON = "#1"
NEW_TOP_HERO_REASON = "new #1"
RECORDED_HERO_REASON = "recorded hero"
FRESH_HERO_REASON = "newest in Top 25"
FRESH_HERO_RANKS = 25
MOVER_HERO_REASONS = (("highest_increase", "highest increase"), ("highest_jump", "highest jump"))
ENTRY_HERO_REASONS = {"new_entry": "new entry", "re_entry": "re-entry"}


@dataclass(frozen=True)
class HeroChoice:
    song: dict
    reason: str
    image: Image.Image


def dynamic_hero_candidates(
    rows: Sequence[Mapping],
    *,
    prior_hero: str = "",
    current_hero: str = "",
) -> list[tuple[dict, str]]:
    """
    Order thumbnail hero candidates, with reasons, for a chart whose #1 rarely changes.

    The song recorded as this episode's hero (`current_hero`) comes first, then
    a new #1, the highest increase, the highest jump, new entries and
    re-entries by rank, the rest of the Top 25 from newest release, and #1.
    The previous episode's hero (`prior_hero`) moves to the end unless it is a
    new #1. Both heroes are video IDs.
    """
    indexed = sorted(enumerate(_active_rows(rows)), key=lambda item: _row_rank(item[1], item[0]))
    ranked: list[dict] = []
    seen: set[str] = set()
    for _, row in indexed:
        video_id = _row_video_id(row)
        if video_id and video_id not in seen:
            seen.add(video_id)
            ranked.append({**row, "_video_id": video_id})
    if not ranked:
        return []

    top = ranked[0]
    candidates = [(row, RECORDED_HERO_REASON) for row in ranked if current_hero and row["_video_id"] == current_hero]
    has_prior_chart = any(str(row.get("last_rank") or "").strip() for row in ranked)
    if has_prior_chart and str(top.get("last_rank") or "").strip() != "1":
        candidates.append((top, NEW_TOP_HERO_REASON))
    for entry_type, reason in MOVER_HERO_REASONS:
        candidates += [(row, reason) for row in ranked if row.get("_entry_type") == entry_type]
    candidates += [
        (row, ENTRY_HERO_REASONS[row["_entry_type"]])
        for row in ranked if row.get("_entry_type") in ENTRY_HERO_REASONS
    ]
    fresh = sorted(
        (row for row in ranked[1:] if _row_rank(row, 0) <= FRESH_HERO_RANKS),
        key=lambda row: -(_row_release_date(row) or date.min).toordinal(),
    )
    candidates += [(row, FRESH_HERO_REASON) for row in fresh]
    candidates.append((top, TOP_HERO_REASON))

    unique: list[tuple[dict, str]] = []
    chosen: set[str] = set()
    for row, reason in candidates:
        if row["_video_id"] not in chosen:
            chosen.add(row["_video_id"])
            unique.append((row, reason))
    repeats = [c for c in unique if c[0]["_video_id"] == prior_hero and c[1] != NEW_TOP_HERO_REASON]
    return [c for c in unique if c not in repeats] + repeats


def _hero_image(
    song: Mapping,
    *,
    clip_paths: Mapping[str, str] | None,
    allow_remote: bool,
    panel: bool = False,
) -> Image.Image | None:
    """
    Resolve one song's hero MV image: the best frame from its cached local
    chorus clip first, else the official YouTube thumbnail when
    `allow_remote` is True. With `panel`, the clip frame is the best one for
    a multi_face column.
    """
    url = str(song.get("url") or "").strip()
    video_id = song["_video_id"]
    try:
        local_clip = find_local_clip(url, video_id=video_id, clip_paths=clip_paths)
        if local_clip:
            frame = extract_best_frame(local_clip, panel=True) if panel else extract_best_frame(local_clip)
            if frame is not None:
                return frame
    except (OSError, subprocess.SubprocessError):
        pass

    if allow_remote:
        return fetch_youtube_thumbnail(video_id)
    return None


CHART_HERO_REASON = "chart setting"


def _hero_overrides(
    chart_name: str | None,
    hero_video_id: str | None,
    hero_exclude: Sequence[str] | None,
) -> tuple[str, frozenset[str]]:
    """
    Resolve the fixed hero and the skipped videos. Explicit arguments beat
    the chart's thumbnail_hero_video_id and thumbnail_hero_exclude, which
    beat the auto pick. An argument left as None takes the chart setting,
    and `hero_video_id` "" means no fixed hero. An explicit fixed hero drops
    the chart's exclude list, and an explicit exclude list drops the chart's
    fixed hero when it names it.
    """
    fixed = hero_video_id
    if fixed is not None and fixed != "":
        fixed = charts.validate_hero_video_id(fixed, "Thumbnail hero")
    excluded = None
    if hero_exclude is not None:
        excluded = frozenset(charts.validate_hero_exclude(hero_exclude, "Thumbnail hero exclude list"))
        if fixed and fixed in excluded:
            raise ValueError(f"Thumbnail hero {fixed} is also in the hero exclude list")
    if (fixed is None or excluded is None) and (chart_name or "").strip():
        definition = charts.load_definition(chart_name.strip().lower(), allow_unknown=True)
        if excluded is None:
            excluded = frozenset() if fixed else frozenset(definition.get("thumbnail_hero_exclude") or ())
        if fixed is None:
            chart_fixed = definition.get("thumbnail_hero_video_id") or ""
            fixed = "" if chart_fixed in excluded else chart_fixed
    return fixed or "", excluded or frozenset()


def resolve_hero(
    rows: Sequence[Mapping],
    *,
    dynamic: bool = False,
    prior_hero: str = "",
    current_hero: str = "",
    clip_paths: Mapping[str, str] | None = None,
    allow_remote: bool = True,
    chart_name: str | None = None,
    hero_video_id: str | None = None,
    hero_exclude: Sequence[str] | None = None,
) -> HeroChoice | None:
    """
    Pick the thumbnail hero song and its MV image, and log the choice.

    `hero_video_id` fixes the hero to that video, which must be a song of the
    chart with an image, and `hero_exclude` lists videos that are never the
    hero. Each one left as None comes from the `chart_name` chart's
    thumbnail_hero_video_id or thumbnail_hero_exclude.

    Otherwise candidates come in dynamic_hero_candidates order with
    `dynamic`, else by views with the #1 highest-profile song first. Of the
    first HERO_FACE_SCAN_SONGS candidates, the hero is the first whose image
    shows a clean portrait: a single focused face of at least
    HERO_CLEAN_MIN_QUALITY with no overlay text (see hero_portrait and
    hero_has_overlay_text). Else it is the first with a single focused face,
    else the first with a clear face. When none shows a face, the hero is the
    first candidate with an image in `dynamic` order, or the #1 song without
    `dynamic`. Without a face detector, only that last rule applies. Returns
    None when no such image exists.
    """
    fixed, excluded = _hero_overrides(chart_name, hero_video_id, hero_exclude)
    if fixed:
        song = next((s for s in select_hero_songs(rows) if s["_video_id"] == fixed), None)
        if song is None:
            raise ValueError(f"Thumbnail hero {fixed} is not a song of this chart")
        image = _hero_image(song, clip_paths=clip_paths, allow_remote=allow_remote)
        if image is None:
            raise ValueError(f"Thumbnail hero {fixed} has no clip or thumbnail image")
        hero = HeroChoice(song, CHART_HERO_REASON, image)
        print(f"Thumbnail hero: #{song.get('rank')} {song.get('title')} - {song.get('artist')} ({hero.reason})")
        return hero

    if dynamic:
        candidates = dynamic_hero_candidates(rows, prior_hero=prior_hero, current_hero=current_hero)
    else:
        candidates = [
            (song, TOP_HERO_REASON if place == 1 else f"#{place} by views")
            for place, song in enumerate(select_hero_songs(rows), start=1)
        ]
    candidates = [c for c in candidates if c[0]["_video_id"] not in excluded]
    use_faces = face_detect.available()
    clean: HeroChoice | None = None
    single: HeroChoice | None = None
    clear: HeroChoice | None = None
    default: HeroChoice | None = None
    for index, (song, reason) in enumerate(candidates):
        scanning = use_faces and index < HERO_FACE_SCAN_SONGS
        if not scanning and (default is not None or (not dynamic and index > 0)):
            break
        image = _hero_image(song, clip_paths=clip_paths, allow_remote=allow_remote)
        if image is None:
            continue
        if default is None and (dynamic or index == 0):
            default = HeroChoice(song, reason, image)
        if not scanning:
            continue
        portrait = hero_portrait(image)
        if _is_clean_portrait(image, portrait):
            clean = HeroChoice(song, reason if index == 0 else f"{reason}, first with a single focused face", image)
            break
        if portrait is not None and portrait.single and single is None:
            single = HeroChoice(
                song, reason if index == 0 else f"{reason}, first with a single focused face, none clean", image,
            )
        if portrait is not None and clear is None:
            clear = HeroChoice(song, reason if index == 0 else f"{reason}, first with a clear face", image)
    hero = clean or single or clear or default
    if hero is not None:
        song = hero.song
        print(f"Thumbnail hero: #{song.get('rank')} {song.get('title')} - {song.get('artist')} ({hero.reason})")
    return hero


def trim_cinema_bars(img: Image.Image) -> Image.Image:
    """
    Detect and trim black letterbox (top/bottom) and pillarbox (left/right)
    bars, or a solid colour letterbox matte, while keeping dark
    non-letterbox scenes intact.
    """
    w, h = img.size
    x0, y0, x1, y1 = bar_crop_box(img)
    if x0 > 0 or y0 > 0 or x1 < w or y1 < h:
        return img.crop((x0, y0, x1, y1))
    return img


@dataclass(frozen=True)
class _SubjectSalience:
    sample_w: int
    edge_col: np.ndarray
    skin_col: np.ndarray
    skin_mean: float
    center_luma: float
    center_dark_ratio: float


def _compute_subject_salience(img: Image.Image) -> _SubjectSalience:
    """
    Compute horizontal edge and in-focus YCbCr/RGB skin-tone salience profiles
    over the upper 70% portrait band where faces and subjects sit.
    """
    sample_w, sample_h = 160, 90
    rgb_img = img.convert("RGB").resize((sample_w, sample_h), Image.Resampling.BILINEAR)
    rgb = np.asarray(rgb_img, dtype=np.float32)
    ycbcr = np.asarray(rgb_img.convert("YCbCr"), dtype=np.float32)

    y_start = int(round(sample_h * 0.06))
    y_end = int(round(sample_h * 0.70))
    r_chan = rgb[y_start:y_end, :, 0]
    g_chan = rgb[y_start:y_end, :, 1]
    b_chan = rgb[y_start:y_end, :, 2]
    y_chan = ycbcr[y_start:y_end, :, 0]
    cb_chan = ycbcr[y_start:y_end, :, 1]
    cr_chan = ycbcr[y_start:y_end, :, 2]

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

    # Combined YCbCr + RGB skin gate excludes crimson/magenta lighting and skies.
    skin_mask = (
        (y_chan >= 48.0) & (y_chan <= 235.0)
        & (cb_chan >= 77.0) & (cb_chan <= 127.0)
        & (cr_chan >= 133.0) & (cr_chan <= 173.0)
        & (r_chan >= 60.0) & (r_chan > g_chan)
        & (g_chan >= r_chan * 0.50)
        & (r_chan >= b_chan + 8.0)
        & (g_chan >= b_chan - 10.0)
    ).astype(np.float32)
    smooth_skin = skin_mask * np.clip(1.0 - (grad / 45.0), 0.15, 1.0)
    in_focus_skin = smooth_skin * np.clip(local_sharp / 7.0, 0.0, 1.5)

    # Slight vertical preference for portrait face band over top banners/ceiling lights.
    vy = np.linspace(0.0, 1.0, y_chan.shape[0], dtype=np.float32)[:, None]
    v_weight = 0.65 + 0.35 * np.exp(-(((vy - 0.50) / 0.38) ** 2))

    edge_col = (grad_clean * v_weight).mean(axis=0)
    skin_col = (in_focus_skin * v_weight).mean(axis=0)
    center_x0 = int(round(sample_w * 0.25))
    center_x1 = int(round(sample_w * 0.75))
    center_band = y_chan[:, center_x0:center_x1]
    center_luma = float(center_band.mean())
    center_dark_ratio = float((center_band < 18.0).mean())
    return _SubjectSalience(
        sample_w=sample_w,
        edge_col=edge_col,
        skin_col=skin_col,
        skin_mean=float(in_focus_skin.mean()),
        center_luma=center_luma,
        center_dark_ratio=center_dark_ratio,
    )


def _focus_x_from_salience(salience: _SubjectSalience, target_w_frac: float = 0.64) -> float:
    edge_col = salience.edge_col
    skin_col = salience.skin_col
    sample_w = salience.sample_w

    edge_max = float(edge_col.max())
    skin_max = float(skin_col.max())
    if edge_max <= 1e-6 and skin_max <= 1e-6:
        return 0.5

    e_norm = edge_col / (edge_max + 1e-6)
    s_norm = skin_col / (skin_max + 1e-6)
    has_skin = salience.skin_mean > 0.012
    raw_profile = (0.42 * e_norm + 0.58 * s_norm) if has_skin else e_norm

    u = (np.arange(sample_w, dtype=np.float32) + 0.5) / float(sample_w)
    prior = 0.45 + 0.55 * np.exp(-(((u - 0.5) / 0.36) ** 2))
    profile = raw_profile * prior

    win_w = max(12, min(sample_w - 2, int(round(sample_w * max(0.20, min(0.65, target_w_frac))))))
    # Center-weighted box kernel integrates the target width and centers narrow peaks.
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


def _top_fraction_rms(values: np.ndarray, fraction: float = 0.02) -> float:
    """Return the RMS of the top `fraction` strongest squared values in `values`."""
    sq = (values * values).ravel()
    if sq.size == 0:
        return 0.0
    k = max(16, int(round(sq.size * fraction)))
    if k >= sq.size:
        return float(np.sqrt(np.mean(sq)))
    top = np.partition(sq, sq.size - k)[-k:]
    return float(np.sqrt(np.mean(top)))


def _directional_region_sharpness(gray_region: np.ndarray) -> float:
    """
    Measure upper-tail (top 2%) directional RMS edge energy across horizontal,
    vertical, and diagonal axes on a near-HD luminance region. Focusing on the
    strongest edge pixels evaluates crisp facial detail (eyes, hair, eyelashes)
    without penalizing smooth skin or shallow depth-of-field bokeh, while the
    weakest-axis term catches directional motion blur at any angle.
    """
    if gray_region.shape[0] < 6 or gray_region.shape[1] < 6:
        return 0.0
    center = gray_region[1:-1, 1:-1]
    d2x = 2.0 * center - gray_region[1:-1, :-2] - gray_region[1:-1, 2:]
    d2y = 2.0 * center - gray_region[:-2, 1:-1] - gray_region[2:, 1:-1]
    d2d1 = (2.0 * center - gray_region[:-2, :-2] - gray_region[2:, 2:]) * 0.707
    d2d2 = (2.0 * center - gray_region[:-2, 2:] - gray_region[2:, :-2]) * 0.707

    rms_x = _top_fraction_rms(d2x)
    rms_y = _top_fraction_rms(d2y)
    rms_d1 = _top_fraction_rms(d2d1)
    rms_d2 = _top_fraction_rms(d2d2)

    min_axis = min(rms_x, rms_y, rms_d1, rms_d2)
    ortho_geom = math.sqrt(max(0.0, rms_x * rms_y))
    max_ortho = max(rms_x, rms_y, 1e-6)
    aniso_factor = min(1.0, (min(rms_x, rms_y) / max_ortho) / 0.35)
    return (0.80 * min_axis + 0.20 * ortho_geom) * aniso_factor


def _measure_hd_sharpness(trimmed: Image.Image, focus_x: float) -> tuple[float, float]:
    """
    Compute `(full_sharp, subject_sharp)` at near-HD resolution (up to 1024 px
    wide), evaluating both the entire trimmed frame and the upper/center
    subject crop around `focus_x`.
    """
    eval_w = min(trimmed.width, _SHARP_EVAL_MAX_WIDTH)
    eval_h = max(8, int(round(trimmed.height * (eval_w / max(1, trimmed.width)))))
    hd_gray = (
        trimmed.convert("L")
        if (trimmed.width == eval_w and trimmed.height == eval_h)
        else trimmed.convert("L").resize((eval_w, eval_h), Image.Resampling.BILINEAR)
    )
    arr = np.asarray(hd_gray, dtype=np.float32)

    full_sharp = _directional_region_sharpness(arr)

    y0 = int(round(eval_h * 0.06))
    y1 = max(y0 + 8, int(round(eval_h * 0.74)))
    cx = int(round(eval_w * max(0.16, min(0.84, focus_x))))
    half_w = max(16, int(round(eval_w * 0.22)))
    x0 = max(0, min(eval_w - 2 * half_w, cx - half_w))
    x1 = min(eval_w, x0 + 2 * half_w)
    subject_sharp = _directional_region_sharpness(arr[y0:y1, x0:x1])
    return full_sharp, subject_sharp


def _measure_interframe_motion(
    cur_trimmed: Image.Image,
    nbr_trimmed: Image.Image,
    focus_x: float,
) -> tuple[float, float]:
    """
    Compare adjacent trimmed frames and return `(motion_stability, motion_penalty)`.

    `motion_stability` is in `[0.0, 1.0]` (1.0 for steady holds, 0.0 for camera
    whips or scene cuts); `motion_penalty` penalizes high-motion frames and cuts.
    """
    w = min(cur_trimmed.width, 320)
    h = max(8, int(round(cur_trimmed.height * (w / max(1, cur_trimmed.width)))))
    cur_g = np.asarray(cur_trimmed.convert("L").resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)
    nbr_g = np.asarray(nbr_trimmed.convert("L").resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)
    diff = np.abs(cur_g - nbr_g)

    mean_diff = float(diff.mean())
    p90_diff = float(np.percentile(diff, 90))

    y0 = int(round(h * 0.06))
    y1 = max(y0 + 4, int(round(h * 0.74)))
    cx = int(round(w * max(0.16, min(0.84, focus_x))))
    half_w = max(12, int(round(w * 0.22)))
    x0 = max(0, min(w - 2 * half_w, cx - half_w))
    x1 = min(w, x0 + 2 * half_w)
    subj_diff = diff[y0:y1, x0:x1]
    subj_mean_diff = float(subj_diff.mean())
    subj_p90_diff = float(np.percentile(subj_diff, 90))

    motion_index = max(subj_mean_diff, mean_diff * 0.85) + 0.30 * max(subj_p90_diff, p90_diff * 0.85)
    is_cut = (mean_diff > 26.0 and p90_diff > 55.0) or (subj_mean_diff > 28.0) or (subj_p90_diff > 65.0)
    if is_cut:
        return 0.0, 220.0 + motion_index * 2.0

    motion_stability = float(np.clip(1.0 - max(0.0, motion_index - 8.0) / 26.0, 0.0, 1.0))
    motion_penalty = max(0.0, motion_index - 8.0) * 4.2
    return motion_stability, motion_penalty


def _resolve_hero_focus_x(
    trimmed: Image.Image,
    salience: _SubjectSalience | None = None,
) -> float:
    """
    Resolve the horizontal hero focal center (0..1) shared by frame scoring
    and hero panel cropping.
    """
    resolved_salience = salience if salience is not None else _compute_subject_salience(trimmed)
    return _focus_x_from_salience(resolved_salience, target_w_frac=_HERO_FOCUS_WINDOW_FRAC)


def _hero_panel_geometry() -> tuple[int, int, float]:
    """Return `(x0, panel_w, subject_dst_x)` for the visible right hero panel."""
    # Extend 3 px left under the diagonal slab edge so no seam appears at the bottom corner.
    x0 = HERO_PANEL_LEFT - 3
    panel_w = THUMB_WIDTH - x0
    visible_left = slab_right_x(THUMB_HEIGHT * 0.5) + (DIAGONAL_CUT_WIDTH / 2.0)
    visible_center_x = (visible_left + THUMB_WIDTH) / 2.0
    subject_dst_x = visible_center_x - x0
    return x0, panel_w, subject_dst_x


def _hero_panel_clamp_error(src_w: int, src_h: int, focus_x: float) -> float:
    """
    Return the horizontal pixel distance between the visible right hero panel
    center and where `focus_x` lands after `cover_crop_panel` clamps to source bounds.
    """
    _, panel_w, subject_dst_x = _hero_panel_geometry()
    scale = max(panel_w / max(1, src_w), THUMB_HEIGHT / max(1, src_h))
    scaled_w = max(panel_w, int(round(src_w * scale)))
    ideal_crop_x = (scaled_w * focus_x) - subject_dst_x
    clamped_crop_x = max(0.0, min(float(scaled_w - panel_w), ideal_crop_x))
    actual_dst_x = (scaled_w * focus_x) - clamped_crop_x
    return abs(actual_dst_x - subject_dst_x)


def score_frame(img: Image.Image, *, neighbor_img: Image.Image | None = None) -> float:
    """
    Score a candidate MV frame for thumbnail quality: prefers tack-sharp,
    well-lit, steady frames with an in-focus centered subject and penalizes
    dark fades, blown-out flashes, motion blur, camera whips, scene cuts,
    and edge-pinned subjects that clamp off-center in the hero panel.
    """
    crop_box = bar_crop_box(img)
    x0, y0, x1, y1 = crop_box
    trimmed = (
        img.crop(crop_box).convert("RGB")
        if (x0 > 0 or y0 > 0 or x1 < img.width or y1 < img.height)
        else img.convert("RGB")
    )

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

    hsv_sat = ImageStat.Stat(small.convert("HSV").getchannel("S")).mean[0]

    salience = _compute_subject_salience(trimmed)
    focus_x = _resolve_hero_focus_x(trimmed, salience=salience)

    full_sharp, subject_sharp = _measure_hd_sharpness(trimmed, focus_x)

    motion_stability = 1.0
    motion_penalty = 0.0
    if neighbor_img is not None:
        aligned_nbr = (
            neighbor_img
            if neighbor_img.size == img.size
            else neighbor_img.resize(img.size, Image.Resampling.BILINEAR)
        )
        nbr_trimmed = (
            aligned_nbr.crop(crop_box).convert("RGB")
            if (x0 > 0 or y0 > 0 or x1 < img.width or y1 < img.height)
            else aligned_nbr.convert("RGB")
        )
        motion_stability, motion_penalty = _measure_interframe_motion(trimmed, nbr_trimmed, focus_x)

    # Exposure comfort curve uses center portrait brightness for low-key studio shots.
    effective_luma = max(mean_luma, salience.center_luma * 0.85)
    if effective_luma < 55.0:
        exposure_penalty = (55.0 - effective_luma) * 2.5
    elif mean_luma > 210.0:
        exposure_penalty = (mean_luma - 210.0) * 3.0
    else:
        exposure_penalty = 0.0

    effective_dark_ratio = min(dark_ratio, salience.center_dark_ratio)
    dark_penalty = max(0.0, effective_dark_ratio - 0.45) * 180.0

    u = (np.arange(salience.sample_w, dtype=np.float32) + 0.5) / float(salience.sample_w)
    center_w = np.exp(-(((u - 0.5) / 0.26) ** 2))
    center_w_sum = float(center_w.sum())

    center_skin = float((salience.skin_col * center_w).sum() / max(1e-6, center_w_sum))
    center_edge = float((salience.edge_col * center_w).sum() / max(1e-6, center_w_sum))

    inner_mask = (u >= 0.24) & (u <= 0.76)
    outer_mask = (u < 0.18) | (u > 0.82)
    inner_edge = float(salience.edge_col[inner_mask].mean())
    outer_edge = float(salience.edge_col[outer_mask].mean())
    outer_skin = float(salience.skin_col[outer_mask].mean())

    # Favor localized centered faces over uniform background tones spilling across the frame.
    localized_skin = max(0.0, center_skin - 0.60 * outer_skin)
    effective_center_skin = 0.75 * localized_skin + 0.25 * center_skin

    subject_presence_bonus = min(effective_center_skin, 0.24) * 280.0
    center_detail_bonus = min(center_edge, 14.0) * 2.0

    focus_center_score = max(0.0, 1.0 - ((abs(focus_x - 0.5) / 0.32) ** 2))
    subject_strength = min(1.0, (effective_center_skin / 0.05) + (inner_edge / 6.0))
    center_composition_bonus = 22.0 * focus_center_score * subject_strength

    # Gate subject bonuses by near-HD subject sharpness and inter-frame stability
    # so motion-blurred close-ups never outrank tack-sharp frames.
    sharpness_gate = float(np.clip((subject_sharp - 9.0) / 7.0, 0.0, 1.0))
    subject_gate = sharpness_gate * motion_stability
    softness_penalty = max(0.0, 12.5 - subject_sharp) * 7.5

    # Penalize frames whose subject sits too near a source edge to center cleanly
    # after cover_crop_panel clamps to the trimmed frame bounds.
    clamp_error_px = _hero_panel_clamp_error(trimmed.width, trimmed.height, focus_x)
    clamp_offset_penalty = max(0.0, clamp_error_px - 20.0) * 0.85

    edge_only_penalty = (
        min(40.0, (outer_edge - inner_edge) * 4.0)
        if outer_edge > (inner_edge * 1.5 + 0.8)
        else 0.0
    )

    return (
        min(subject_sharp, 24.0) * 4.6
        + min(full_sharp, 18.0) * 1.2
        + min(std_luma, 80.0) * 0.85
        + hsv_sat * 0.20
        + (subject_presence_bonus + center_composition_bonus) * subject_gate
        + center_detail_bonus * sharpness_gate
        - exposure_penalty
        - dark_penalty
        - softness_penalty
        - motion_penalty
        - clamp_offset_penalty
        - edge_only_penalty
    )


def _sample_timestamps(duration: float) -> tuple[float, ...]:
    if duration <= 0.5:
        return (0.0,)
    fracs = _FRAME_SAMPLE_FRACTIONS_3 if duration < 4.0 else _FRAME_SAMPLE_FRACTIONS_7
    return tuple(round(max(0.0, min(duration - 0.1, duration * f)), 3) for f in fracs)


def _probe_clip_video_info(path_str: str) -> tuple[float, int | None, float] | None:
    """
    Return `(duration_sec, nb_frames_or_none, fps)` for the primary video
    stream via a single bounded ffprobe call, or None when probing times out.
    """
    duration: float | None = None
    nb_frames: int | None = None
    fps = 30.0
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=r_frame_rate,nb_frames,duration:format=duration",
        "-of", "default=noprint_wrappers=1",
        path_str,
    ]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=8.0,
        )
    except subprocess.TimeoutExpired:
        return None
    except (OSError, subprocess.SubprocessError):
        return 15.0, None, 30.0

    if result.returncode == 0:
        for line in result.stdout.splitlines():
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if not val or val == "N/A":
                continue
            if key == "nb_frames":
                try:
                    parsed = int(val)
                    if parsed > 0:
                        nb_frames = parsed
                except ValueError:
                    pass
            elif key == "r_frame_rate":
                try:
                    if "/" in val:
                        num, den = val.split("/", 1)
                        den_f = float(den)
                        if den_f > 0:
                            parsed_fps = float(num) / den_f
                            if 1.0 <= parsed_fps <= 240.0:
                                fps = parsed_fps
                    else:
                        parsed_fps = float(val)
                        if 1.0 <= parsed_fps <= 240.0:
                            fps = parsed_fps
                except ValueError:
                    pass
            elif key == "duration" and (duration is None or duration <= 0):
                try:
                    parsed_dur = float(val)
                    if parsed_dur > 0:
                        duration = parsed_dur
                except ValueError:
                    pass

    if duration is None or duration <= 0:
        duration = 15.0
    return float(duration), nb_frames, float(fps)


def _extract_single_pass_pairs(
    path_str: str,
    tmp_dir: str,
    duration: float,
    nb_frames: int | None,
    fps: float,
) -> tuple[list[tuple[str, str | None]], bool]:
    """
    Extract evenly spaced adjacent frame pairs `(frame_n, frame_n+1)` across
    the interior `[10%..90%]` of a clip in a single ffmpeg pass, downscaling
    4K sources to at most 1280 px wide.

    Returns `(pairs, failed)` where `failed` is True when ffmpeg errored,
    timed out, or was unavailable.
    """
    if duration <= 0.5:
        return [], False

    start_s = duration * 0.10
    span_s = max(0.25, duration * 0.80)
    est_total = nb_frames if (nb_frames and nb_frames > 0) else int(round(duration * fps))
    est_interior = max(4, int(round(est_total * 0.80)))
    target_pairs = _DENSE_PAIR_TARGET_SHORT if duration < 4.0 else _DENSE_PAIR_TARGET_LONG
    step = max(2, int(round(est_interior / max(1, target_pairs))))

    vf = (
        f"select=lte(mod(n\\,{step})\\,1),"
        f"scale=min({_EXTRACT_MAX_WIDTH}\\,iw):-2:flags=lanczos"
    )
    out_pattern = os.path.join(tmp_dir, "pair_%04d.jpg")
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-ss", f"{start_s:.3f}",
        "-t", f"{span_s:.3f}",
        "-i", path_str,
        "-vf", vf,
        "-vsync", "vfr",
        "-q:v", "2",
        out_pattern,
    ]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45,
        )
    except (OSError, subprocess.SubprocessError):
        return [], True
    if result.returncode != 0:
        return [], True

    files = sorted(
        os.path.join(tmp_dir, name)
        for name in os.listdir(tmp_dir)
        if name.startswith("pair_") and name.endswith(".jpg")
    )
    if not files:
        return [], False

    pairs: list[tuple[str, str | None]] = []
    idx = 0
    while idx + 1 < len(files):
        pairs.append((files[idx], files[idx + 1]))
        idx += 2
    if not pairs and len(files) == 1:
        pairs.append((files[0], None))
    return pairs, False


def _hero_frame_key(score: float, portrait: HeroPortrait | None, overlay: bool = False) -> tuple[int, int, float]:
    """
    Rank a sampled frame: a single focused face first, then any clear face,
    then no face. Inside each face rank a frame without overlay text comes
    first. Faces rank mainly by portrait quality, with score_frame (exposure,
    steadiness) as a smaller term; frames without a face rank by score_frame
    alone.
    """
    if portrait is None:
        return 0, 0, score
    return (2 if portrait.single else 1), (0 if overlay else 1), (
        HERO_PORTRAIT_WEIGHT * portrait.quality + HERO_FRAME_SCORE_WEIGHT * score
    )


def extract_best_frame(clip_path: str | Path, *, panel: bool = False) -> Image.Image | None:
    """
    Sample evenly spaced adjacent frame pairs from a local MP4 clip in a single
    ffmpeg pass and return the best frame by _hero_frame_key: a single
    dominant face in focus beats a crowded clear face, which beats a frame
    with no clear face (see hero_portrait), and a face frame without overlay
    text beats one with it (see hero_has_overlay_text). Without a face detector the
    sharpest, steadiest centered-subject frame by score_frame wins.

    With `panel`, frames rank by _panel_frame_key for a multi_face column
    instead (see panel_portrait).
    """
    path_str = str(clip_path)
    if not os.path.isfile(path_str):
        return None

    probe_info = _probe_clip_video_info(path_str)
    if probe_info is None:
        return None
    duration, nb_frames, fps = probe_info

    with tempfile.TemporaryDirectory(prefix="sr_thumb_") as tmp_dir:
        pairs, failed = _extract_single_pass_pairs(path_str, tmp_dir, duration, nb_frames, fps)
        if failed:
            return None

        scored: list[tuple[float, str]] = []
        for cur_path, nbr_path in pairs:
            try:
                with Image.open(cur_path) as loaded:
                    frame = loaded.convert("RGB")
            except OSError:
                continue
            neighbor: Image.Image | None = None
            if nbr_path:
                try:
                    with Image.open(nbr_path) as loaded_nbr:
                        neighbor = loaded_nbr.convert("RGB")
                except OSError:
                    neighbor = None
            scored.append((score_frame(frame, neighbor_img=neighbor), cur_path))

        # A stable sort keeps the earliest frame first among equal scores.
        ranked = sorted(scored, key=lambda item: -item[0])
        if ranked:
            if not face_detect.available():
                return _load_rgb(ranked[0][1])
            best_frame, best_key = None, None
            for score, path in ranked:
                frame = _load_rgb(path)
                if panel:
                    key = _panel_frame_key(score, panel_portrait(frame))
                    if best_key is None or key > best_key:
                        best_frame, best_key = frame, key
                    continue
                portrait = hero_portrait(frame)
                frame.info[_PORTRAIT_INFO_KEY] = portrait
                overlay = portrait is not None and hero_has_overlay_text(frame, portrait)
                key = _hero_frame_key(score, portrait, overlay)
                if best_key is None or key > best_key:
                    best_frame, best_key = frame, key
            return best_frame

        # Single-frame fallback for ultra-short clips where select yields zero frames.
        mid_ts = 0.0 if duration <= 0.5 else round(duration * 0.5, 3)
        frame_path = os.path.join(tmp_dir, "frame_single.jpg")
        cmd = [
            "ffmpeg", "-v", "error", "-y",
            "-ss", f"{mid_ts:.3f}",
            "-i", path_str,
            "-frames:v", "1",
            "-vf", f"scale=min({_EXTRACT_MAX_WIDTH}\\,iw):-2:flags=lanczos",
            "-q:v", "2",
            frame_path,
        ]
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if result.returncode != 0 or not os.path.isfile(frame_path):
            return None
        try:
            with Image.open(frame_path) as loaded:
                return loaded.convert("RGB")
        except OSError:
            return None


def _load_rgb(path: str) -> Image.Image:
    with Image.open(path) as loaded:
        return loaded.convert("RGB")


def find_local_clip(
    url: str,
    video_id: str | None = None,
    clip_paths: Mapping[str, str] | None = None,
) -> str | None:
    """Locate a local raw MP4 clip for a song via explicit paths or raw cache candidates."""
    vid = video_id or (extract_video_id(url) if url else "")
    if clip_paths:
        for key in (vid, url):
            if key and key in clip_paths and os.path.isfile(clip_paths[key]):
                return clip_paths[key]

    if vid:
        try:
            candidates = encoding.list_raw_candidates(vid)
        except (OSError, subprocess.SubprocessError):
            return None
        for candidate in candidates:
            if os.path.isfile(candidate):
                return candidate
    return None


def fetch_youtube_thumbnail(video_id: str, *, timeout: float = 10.0) -> Image.Image | None:
    """
    Fetch the official YouTube hero thumbnail for `video_id`, trying
    `maxresdefault.jpg` first and falling back to `sddefault.jpg` and
    `hqdefault.jpg`.
    """
    if not video_id or not _VIDEO_ID_RE.match(video_id):
        return None
    for variant in _YOUTUBE_THUMB_VARIANTS:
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


def collect_hero_image(
    rows: Sequence[Mapping],
    *,
    clip_paths: Mapping[str, str] | None = None,
    allow_remote: bool = True,
    chart_name: str | None = None,
    hero_video_id: str | None = None,
    hero_exclude: Sequence[str] | None = None,
) -> Image.Image | None:
    """
    Resolve the single hero MV image: the chart's fixed hero, else the #1
    highest-profile song's or the next song by views whose image shows a
    clean portrait, a single focused face or a clear face (see resolve_hero).

    Each song's image is the best frame of its cached local chorus clip via
    ffmpeg, else the official YouTube thumbnail (`maxresdefault.jpg` /
    `sddefault.jpg` / `hqdefault.jpg`) when `allow_remote` is True. Returns None
    when no song qualifies.
    """
    hero = resolve_hero(
        rows, clip_paths=clip_paths, allow_remote=allow_remote,
        chart_name=chart_name, hero_video_id=hero_video_id, hero_exclude=hero_exclude,
    )
    return hero.image if hero else None


def _detect_subject_focus_x(img: Image.Image, target_w_frac: float = 0.64) -> float:
    """
    Detect the horizontal focal center (0..1) of an MV frame over the upper 70%
    where faces and subjects sit.

    Combines local luminance gradient sharpness, an in-focus YCbCr human
    skin-tone mask (Cb in [77, 127], Cr in [133, 173]), and a mild center prior,
    then smooths with a center-weighted window matching the target panel width.
    """
    return _focus_x_from_salience(_compute_subject_salience(img), target_w_frac=target_w_frac)


def cover_crop_panel(
    img: Image.Image,
    target_w: int,
    target_h: int,
    *,
    subject_dst_x: float | None = None,
    focus_y: float = 0.35,
) -> Image.Image:
    """
    Trim cinema black bars and cover-crop `img` to `(target_w, target_h)`.

    Detects the sharpest subject/face band via `_resolve_hero_focus_x`. When `subject_dst_x` is provided, places that
    focal center at `subject_dst_x` inside the panel so subjects stay centered
    in the visible right area clear of the angled slab edge.
    """
    cleaned = trim_cinema_bars(img).convert("RGB")
    scaled_w, scaled_h, crop_x, crop_y = _cover_crop_geometry(
        cleaned, target_w, target_h, subject_dst_x=subject_dst_x, focus_y=focus_y,
    )
    resized = cleaned.resize((scaled_w, scaled_h), Image.Resampling.LANCZOS)
    return resized.crop((crop_x, crop_y, crop_x + target_w, crop_y + target_h))


def _cover_crop_geometry(
    cleaned: Image.Image,
    target_w: int,
    target_h: int,
    *,
    subject_dst_x: float | None,
    focus_y: float,
) -> tuple[int, int, int, int]:
    """Return `(scaled_w, scaled_h, crop_x, crop_y)` of cover_crop_panel for a bar-trimmed image."""
    src_w, src_h = cleaned.size
    scale = max(target_w / max(1, src_w), target_h / max(1, src_h))
    scaled_w = max(target_w, int(round(src_w * scale)))
    scaled_h = max(target_h, int(round(src_h * scale)))

    resolved_focus_x = _resolve_hero_focus_x(cleaned)

    dst_cx = (target_w / 2.0) if subject_dst_x is None else float(subject_dst_x)
    crop_x = int(round((scaled_w * resolved_focus_x) - dst_cx))
    crop_x = max(0, min(scaled_w - target_w, crop_x))

    crop_y = int(round((scaled_h - target_h) * max(0.0, min(1.0, focus_y))))
    crop_y = max(0, min(scaled_h - target_h, crop_y))
    return scaled_w, scaled_h, crop_x, crop_y


def _is_clear_face(face: face_detect.Face) -> bool:
    """True for a confident front or three-quarter face with both eyes inside its box."""
    if face.score < HERO_FACE_MIN_SCORE:
        return False
    x0, y0, x1, y1 = face.box
    width = max(1e-6, x1 - x0)
    (rx, ry), (lx, ly), (nx, _ny) = face.landmarks[:3]
    if not all(x0 <= x <= x1 and y0 <= y <= y1 for x, y in ((rx, ry), (lx, ly))):
        return False
    if abs(lx - rx) / width < HERO_FACE_MIN_EYE_SPAN:
        return False
    # In profile the nose tip leaves the span between the eyes.
    tolerance = 0.10 * width
    return min(rx, lx) - tolerance <= nx <= max(rx, lx) + tolerance


def _face_clear_of_layout(box: tuple[float, float, float, float]) -> bool:
    """True when a thumbnail-space face box sits whole in the visible hero area."""
    x0, y0, x1, y1 = box
    margin = HERO_FACE_EDGE_MARGIN_PX
    if y0 < 0 or y1 > THUMB_HEIGHT or x1 > THUMB_WIDTH - margin:
        return False
    # The slab edge leans left going down, so its widest point over the face is at the face top.
    if x0 < slab_right_x(y0) + DIAGONAL_CUT_WIDTH / 2.0 + margin:
        return False
    zone_x, zone_y = TIMESTAMP_ZONE
    return not (x1 > zone_x and y1 > zone_y)


@dataclass(frozen=True)
class HeroPortrait:
    """
    The main face of a hero frame, in 1280 x 720 thumbnail pixels.

    `single` is True for one dominant face in focus: no rival face that is
    at least HERO_RIVAL_COMPETING_RATIO of its height, in focus, or cut off
    by an edge; a face sharpness of at least HERO_FACE_MIN_SHARPNESS; and a
    face at least as sharp as the background (HERO_FOCUS_RATIO_MIN).
    `quality` (0..1) grows with dominance, portrait scale, face-vs-background
    focus and face sharpness.
    """

    box: tuple[float, float, float, float]
    single: bool
    quality: float
    face_sharpness: float
    focus_ratio: float
    rival_ratio: float


def _face_visible(box: tuple[float, float, float, float]) -> bool:
    """True when any part of a thumbnail-space face box shows in the hero area."""
    x0, y0, x1, y1 = box
    if y1 <= 0 or y0 >= THUMB_HEIGHT or x0 >= THUMB_WIDTH:
        return False
    return x1 > slab_right_x(min(max(y1, 0.0), float(THUMB_HEIGHT)))


def _laplacian(gray: np.ndarray) -> np.ndarray:
    lap = np.zeros_like(gray)
    lap[1:-1, 1:-1] = (
        4.0 * gray[1:-1, 1:-1] - gray[:-2, 1:-1] - gray[2:, 1:-1] - gray[1:-1, :-2] - gray[1:-1, 2:]
    )
    return lap


def _focus_scale(source_face_h: float) -> float:
    """
    The scale on the source image at which a frame's focus is measured: the
    main face at most HERO_FOCUS_FACE_HEIGHT_PX tall, so close-ups and small
    faces compare. Every region of one frame is measured at this one scale.
    """
    return min(1.0, HERO_FOCUS_FACE_HEIGHT_PX / max(1.0, source_face_h))


def _face_sharpness(gray: Image.Image, source_box: tuple[float, float, float, float], scale: float) -> float:
    """
    Top 10% Laplacian RMS on the inner part (eyes to mouth) of a face at
    source `source_box` in `gray`, with `gray` scaled by `scale` (_focus_scale).
    """
    x0, y0, x1, y1 = source_box
    bw, bh = x1 - x0, y1 - y0
    region = (
        max(0, int(round(x0 + 0.15 * bw))), max(0, int(round(y0 + 0.20 * bh))),
        min(gray.width, int(round(x1 - 0.15 * bw))), min(gray.height, int(round(y0 + 0.75 * bh))),
    )
    if region[2] - region[0] < 4 or region[3] - region[1] < 4:
        return 0.0
    crop = gray.crop(region)
    size = (max(4, int(round(crop.width * scale))), max(4, int(round(crop.height * scale))))
    values = np.asarray(crop.resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
    return _top_fraction_rms(_laplacian(values)[1:-1, 1:-1], 0.10)


def _background_sharpness(
    gray: Image.Image,
    geometry: tuple[int, int, int, int],
    box: tuple[float, float, float, float],
    scale: float,
) -> float | None:
    """
    Top 10% Laplacian RMS on the background of the visible hero panel: the
    panel right of the slab minus the face at thumbnail `box` and the body
    column below it, with `gray` scaled by `scale` (_focus_scale).
    Returns None when too little background shows.
    """
    scaled_w, scaled_h, crop_x, crop_y = geometry
    panel_x0, panel_w, _ = _hero_panel_geometry()
    fx0, fy0, fx1, fy1 = box
    face_w, face_h = fx1 - fx0, fy1 - fy0
    # Thumbnail pixels to measured pixels.
    k = scale * gray.height / scaled_h
    scaled = gray.resize(
        (max(1, int(round(gray.width * scale))), max(1, int(round(gray.height * scale)))),
        Image.Resampling.BILINEAR,
    )
    left, top = int(round(crop_x * k)), int(round(crop_y * k))
    panel = scaled.crop((left, top, left + max(1, int(round(panel_w * k))), top + max(1, int(round(THUMB_HEIGHT * k)))))
    lap = _laplacian(np.asarray(panel, dtype=np.float32))
    h, w = lap.shape
    rows = (np.arange(h, dtype=np.float32) + 0.5) / k
    cols = (np.arange(w, dtype=np.float32) + 0.5) / k + panel_x0
    slab_edge = SLAB_TOP_X + (SLAB_BOTTOM_X - SLAB_TOP_X) * (rows / THUMB_HEIGHT) + DIAGONAL_CUT_WIDTH / 2.0
    keep = cols[None, :] > slab_edge[:, None]
    keep[[0, -1], :] = False
    keep[:, [0, -1]] = False
    subject = (
        (cols[None, :] >= fx0 - 0.6 * face_w) & (cols[None, :] <= fx1 + 0.6 * face_w)
        & (rows[:, None] >= fy0 - 0.5 * face_h)
    )
    background = lap[keep & ~subject]
    if background.size < 200:
        return None
    return _top_fraction_rms(background, 0.10)


def _portrait_scale(face_h: float) -> float:
    low, high = HERO_PORTRAIT_HEIGHT_PX
    if face_h < low:
        return max(0.0, (face_h - HERO_FACE_MIN_HEIGHT_PX) / (low - HERO_FACE_MIN_HEIGHT_PX))
    if face_h > high:
        return max(0.5, 1.0 - (face_h - high) / 400.0)
    return 1.0


def hero_portrait(img: Image.Image) -> HeroPortrait | None:
    """
    Return the portrait of the tallest clear face that `img` shows in the
    hero panel, or None when it shows none or no detector is available.

    A clear face is a confident front or three-quarter face at least
    HERO_FACE_MIN_HEIGHT_PX tall in the thumbnail that sits whole in the
    visible hero area: below the top edge, right of the slab edge, and clear
    of the bottom-right timestamp zone. Every other confident face that shows
    in the hero area is a rival of the clear face.

    A frame from extract_best_frame carries its portrait, so its faces are
    detected once.
    """
    if _PORTRAIT_INFO_KEY in img.info:
        return img.info[_PORTRAIT_INFO_KEY]
    cleaned = trim_cinema_bars(img).convert("RGB")
    faces = face_detect.detect_faces(cleaned)
    if not faces:
        return None
    x0, panel_w, subject_dst_x = _hero_panel_geometry()
    geometry = _cover_crop_geometry(
        cleaned, panel_w, THUMB_HEIGHT, subject_dst_x=subject_dst_x, focus_y=HERO_FOCUS_Y,
    )
    scaled_w, scaled_h, crop_x, crop_y = geometry
    sx = scaled_w / cleaned.width
    sy = scaled_h / cleaned.height
    mapped = []
    for face in faces:
        fx0, fy0, fx1, fy1 = face.box
        mapped.append((face, (fx0 * sx - crop_x + x0, fy0 * sy - crop_y, fx1 * sx - crop_x + x0, fy1 * sy - crop_y)))

    best = None
    for index, (face, box) in enumerate(mapped):
        if box[3] - box[1] < HERO_FACE_MIN_HEIGHT_PX or not _is_clear_face(face):
            continue
        if not _face_clear_of_layout(box):
            continue
        if best is None or (box[3] - box[1]) > (mapped[best][1][3] - mapped[best][1][1]):
            best = index
    if best is None:
        return None

    face, box = mapped[best]
    face_h = box[3] - box[1]
    rivals = [
        (rival_face, rival) for index, (rival_face, rival) in enumerate(mapped)
        if index != best and rival_face.score >= HERO_RIVAL_MIN_SCORE and _face_visible(rival)
        and (rival[3] - rival[1]) / face_h >= HERO_RIVAL_IGNORED_RATIO
    ]
    gray = cleaned.convert("L")
    scale = _focus_scale(face.box[3] - face.box[1])
    face_sharp = _face_sharpness(gray, face.box, scale)
    background_sharp = _background_sharpness(gray, geometry, box, scale)
    focus_ratio = 1.0 if background_sharp is None else face_sharp / max(1.0, background_sharp)
    rival_sharp = [_face_sharpness(gray, rival_face.box, scale) for rival_face, _ in rivals]
    rivals = [rival for _, rival in rivals]

    # A rival competes when it is nearly as tall, as sharp, or cut off by an edge;
    # a smaller soft face behind the main face stays single but costs dominance by its size.
    competing = False
    rival_ratio = 0.0
    for rival, sharp in zip(rivals, rival_sharp):
        ratio = (rival[3] - rival[1]) / face_h
        if (ratio >= HERO_RIVAL_COMPETING_RATIO or sharp >= HERO_RIVAL_SHARP_FRACTION * face_sharp
                or not _face_clear_of_layout(rival)):
            competing = True
        rival_ratio = max(rival_ratio, ratio)

    dominance = 0.0 if competing else 1.0 - rival_ratio / HERO_RIVAL_COMPETING_RATIO
    focus = min(1.0, max(0.0, math.log(max(focus_ratio, 1e-6)) / math.log(HERO_FOCUS_RATIO_FULL)))
    sharpness = min(1.0, max(0.0, (face_sharp - HERO_FACE_MIN_SHARPNESS)
                             / (HERO_FACE_FULL_SHARPNESS - HERO_FACE_MIN_SHARPNESS)))
    quality = 0.35 * dominance + 0.25 * _portrait_scale(face_h) + 0.25 * focus + 0.15 * sharpness
    single = (
        not competing
        and face_sharp >= HERO_FACE_MIN_SHARPNESS
        and focus_ratio >= HERO_FOCUS_RATIO_MIN
    )
    return HeroPortrait(box, single, quality, face_sharp, focus_ratio, rival_ratio)


def hero_face_box(img: Image.Image) -> tuple[float, float, float, float] | None:
    """Return the thumbnail box of hero_portrait's face, or None."""
    portrait = hero_portrait(img)
    return portrait.box if portrait else None


def _window_filter(values: np.ndarray, size: int, reduce) -> np.ndarray:
    """Square `size` x `size` min or max filter (`reduce` is np.min or np.max), edges padded."""
    pad = size // 2
    padded = np.pad(values, pad, mode="edge")
    rows = reduce(np.lib.stride_tricks.sliding_window_view(padded, size, axis=1), axis=-1)
    return reduce(np.lib.stride_tricks.sliding_window_view(rows, size, axis=0), axis=-1)


def _mask_components(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Bounding boxes `(x0, y0, x1, y1)` of the 8-connected components of `mask`."""
    parent: list[int] = []

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    runs: list[tuple[int, int, int, int]] = []
    previous: list[tuple[int, int, int]] = []
    for y in range(mask.shape[0]):
        row = mask[y]
        if not row.any():
            previous = []
            continue
        edges = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
        current = []
        j = 0
        for start, end in zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()):
            label = len(parent)
            parent.append(label)
            # Runs touch across rows when they overlap or meet at a corner.
            while j < len(previous) and previous[j][1] < start:
                j += 1
            k = j
            while k < len(previous) and previous[k][0] <= end:
                a, b = root(previous[k][2]), root(label)
                if a != b:
                    parent[b] = a
                k += 1
            current.append((start, end, label))
            runs.append((y, start, end, label))
        previous = current
    boxes: dict[int, list[int]] = {}
    for y, start, end, label in runs:
        box = boxes.setdefault(root(label), [start, y, end, y + 1])
        box[0], box[1] = min(box[0], start), min(box[1], y)
        box[2], box[3] = max(box[2], end), y + 1
    return [tuple(box) for box in boxes.values()]


def _text_glyph_count(rgb: np.ndarray, visible: np.ndarray) -> int:
    """
    Count the glyphs of overlay text lines in `rgb` (an H x W x 3 array) where
    `visible` is True.

    A glyph is a bright, flat, near-neutral component that stands out from its
    surroundings (white top-hat). A text line is at least HERO_TEXT_LINE_GLYPHS
    glyphs of similar height, side by side on one horizontal baseline or
    top line, so lettering on tilted or curved surfaces in the scene rarely
    forms one.
    """
    rgb = rgb.astype(np.float32)
    gray = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    chroma = rgb.max(axis=2) - rgb.min(axis=2)
    size = HERO_TEXT_KERNEL
    opened = _window_filter(_window_filter(gray, size, np.min), size, np.max)
    mask = (gray - opened > HERO_TEXT_CONTRAST) & (gray > HERO_TEXT_MIN_LUMA) & visible

    low, high = HERO_TEXT_GLYPH_HEIGHT
    glyphs = []
    for x0, y0, x1, y1 in _mask_components(mask):
        w, h = x1 - x0, y1 - y0
        if not low <= h <= high or w > 2 * h:
            continue
        inside = mask[y0:y1, x0:x1]
        count = int(inside.sum())
        if count < 8 or not 0.12 <= count / (w * h) <= 0.9:
            continue
        if float(np.median(chroma[y0:y1, x0:x1][inside])) > HERO_TEXT_MAX_CHROMA:
            continue
        if float(np.std(gray[y0:y1, x0:x1][inside])) > HERO_TEXT_MAX_STD:
            continue
        glyphs.append((x0, y0, x1, y1))
    glyphs.sort()

    parent = list(range(len(glyphs)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(glyphs):
        ha = a[3] - a[1]
        for j in range(i + 1, len(glyphs)):
            b = glyphs[j]
            hb = b[3] - b[1]
            tall = max(ha, hb)
            gap = b[0] - a[2]
            if gap > 3 * tall:
                break
            if not -0.3 * tall <= gap <= 1.2 * tall or tall / min(ha, hb) > 1.6:
                continue
            if abs(b[3] - a[3]) > 0.15 * tall and abs(b[1] - a[1]) > 0.15 * tall:
                continue
            parent[root(j)] = root(i)

    lines: dict[int, list[tuple[int, int, int, int]]] = {}
    for i, glyph in enumerate(glyphs):
        lines.setdefault(root(i), []).append(glyph)
    total = 0
    for line in lines.values():
        if len(line) < HERO_TEXT_LINE_GLYPHS:
            continue
        height = float(np.median([g[3] - g[1] for g in line]))
        bottom = float(np.median([g[3] for g in line]))
        top = float(np.median([g[1] for g in line]))
        aligned = [g for g in line if abs(g[3] - bottom) <= 0.2 * height or abs(g[1] - top) <= 0.2 * height]
        wide = sum(1 for g in aligned if g[2] - g[0] >= 0.4 * (g[3] - g[1]))
        if len(aligned) >= HERO_TEXT_LINE_GLYPHS and wide >= 2:
            total += len(aligned)
    return total


def hero_overlay_glyphs(img: Image.Image, portrait: HeroPortrait | None = None) -> int:
    """
    Count the overlay text glyphs (captions, lyrics, speech bubbles, logos)
    that `img` shows in the visible hero panel, outside the face of
    `portrait` (by default hero_portrait's). See _text_glyph_count.

    A frame from extract_best_frame carries its count, so it is measured once.
    """
    if _OVERLAY_INFO_KEY in img.info:
        return img.info[_OVERLAY_INFO_KEY]
    if portrait is None and face_detect.available():
        portrait = hero_portrait(img)
    x0, panel_w, subject_dst_x = _hero_panel_geometry()
    panel = cover_crop_panel(img, panel_w, THUMB_HEIGHT, subject_dst_x=subject_dst_x, focus_y=HERO_FOCUS_Y)
    scale = HERO_TEXT_SCALE
    small = panel.resize(
        (max(1, int(round(panel_w * scale))), max(1, int(round(THUMB_HEIGHT * scale)))),
        Image.Resampling.BILINEAR,
    )
    h, w = small.height, small.width
    rows = (np.arange(h, dtype=np.float32) + 0.5) / scale
    cols = (np.arange(w, dtype=np.float32) + 0.5) / scale + x0
    slab_edge = SLAB_TOP_X + (SLAB_BOTTOM_X - SLAB_TOP_X) * (rows / THUMB_HEIGHT) + DIAGONAL_CUT_WIDTH / 2.0
    visible = cols[None, :] > slab_edge[:, None]
    if portrait is not None:
        fx0, fy0, fx1, fy1 = portrait.box
        visible &= ~(
            (cols[None, :] >= fx0) & (cols[None, :] <= fx1) & (rows[:, None] >= fy0) & (rows[:, None] <= fy1)
        )
    count = _text_glyph_count(np.asarray(small), visible)
    img.info[_OVERLAY_INFO_KEY] = count
    return count


def hero_has_overlay_text(img: Image.Image, portrait: HeroPortrait | None = None) -> bool:
    """True when `img` shows at least HERO_TEXT_MIN_GLYPHS overlay text glyphs (see hero_overlay_glyphs)."""
    return hero_overlay_glyphs(img, portrait) >= HERO_TEXT_MIN_GLYPHS


def _is_clean_portrait(img: Image.Image, portrait: HeroPortrait | None) -> bool:
    """True for a single focused face of HERO_CLEAN_MIN_QUALITY or better without overlay text."""
    return (
        portrait is not None
        and portrait.single
        and portrait.quality >= HERO_CLEAN_MIN_QUALITY
        and not hero_has_overlay_text(img, portrait)
    )


def _render_geometric_fallback(width: int, height: int) -> Image.Image:
    """Render a flat Stage Obsidian right backdrop with a large Stacked-Bar K when no hero MV image exists."""
    ss = SUPERSAMPLE
    w, h = width * ss, height * ss
    layer = Image.new("RGBA", (w, h), (*STAGE_OBSIDIAN, 255))

    # Dots go on their own layer so their low alpha blends instead of replacing the ground.
    dot_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dot_draw = ImageDraw.Draw(dot_layer)
    dot_r = int(round(1.4 * ss))
    step = MICRO_DOT_STEP * ss
    for y in range(step, h, step):
        for x in range(step, w, step):
            dot_draw.ellipse((x - dot_r, y - dot_r, x + dot_r, y + dot_r), fill=MICRO_DOT_RGBA)
    layer = Image.alpha_composite(layer, dot_layer)
    draw = ImageDraw.Draw(layer)

    k_h = height * 0.40 * ss
    k_w = k_h * 0.9773
    cx = width * 0.56 * ss
    cy = height * 0.50 * ss
    draw_stacked_bar_k(draw, cx - k_w / 2.0, cy - k_h / 2.0, k_h)

    return layer.resize((width, height), Image.Resampling.BOX).convert("RGB")


def _compose_hero_panel(canvas: Image.Image, hero_image: Image.Image | None) -> None:
    """Paste the single full-height hero MV panel onto the right side (`x = 455..1280`)."""
    x0, panel_w, subject_dst_x = _hero_panel_geometry()

    if hero_image is None:
        fallback = _render_geometric_fallback(panel_w, THUMB_HEIGHT)
        canvas.paste(fallback, (x0, 0))
        return

    cropped = cover_crop_panel(
        hero_image,
        panel_w,
        THUMB_HEIGHT,
        subject_dst_x=subject_dst_x,
        focus_y=HERO_FOCUS_Y,
    )
    canvas.paste(cropped, (x0, 0))


def _render_slab_overlay() -> Image.Image:
    """
    Render the left Velvet Plum slab, 12 px Seoul Rose left spine, faint
    24 px micro-dot grid, and 6 px Signal Gold diagonal cut at 4x
    supersampling and BOX-downscale to 1280 x 720 for smooth edges.
    """
    ss = SUPERSAMPLE
    w, h = THUMB_WIDTH * ss, THUMB_HEIGHT * ss
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    top_x = SLAB_TOP_X * ss
    bot_x = SLAB_BOTTOM_X * ss
    slab_poly = [(0, 0), (top_x, 0), (bot_x, h), (0, h)]
    draw.polygon(slab_poly, fill=(*VELVET_PLUM, 255))

    dot_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dot_draw = ImageDraw.Draw(dot_layer)
    step = MICRO_DOT_STEP * ss
    dot_r = int(round(1.35 * ss))
    max_dot_x = int(math.ceil(top_x))
    for y in range(step, h, step):
        edge_x = slab_right_x(y / ss) * ss - (DIAGONAL_CUT_WIDTH * ss)
        for x in range(step, max_dot_x, step):
            if x <= (SPINE_WIDTH + 6) * ss:
                continue
            if x >= edge_x:
                break
            dot_draw.ellipse((x - dot_r, y - dot_r, x + dot_r, y + dot_r), fill=MICRO_DOT_RGBA)
    layer = Image.alpha_composite(layer, dot_layer)
    draw = ImageDraw.Draw(layer)

    draw.rectangle((0, 0, SPINE_WIDTH * ss - 1, h - 1), fill=(*SEOUL_ROSE, 255))

    dx = bot_x - top_x
    dy = float(h)
    length = math.hypot(dx, dy)
    nx = dy / length
    ny = -dx / length
    half_w = (DIAGONAL_CUT_WIDTH * ss) / 2.0
    ux = dx / length
    uy = dy / length
    pad = 24.0 * ss
    p0x, p0y = top_x - ux * pad, -uy * pad
    p1x, p1y = bot_x + ux * pad, h + uy * pad
    cut_poly = [
        (p0x - nx * half_w, p0y - ny * half_w),
        (p0x + nx * half_w, p0y + ny * half_w),
        (p1x + nx * half_w, p1y + ny * half_w),
        (p1x - nx * half_w, p1y - ny * half_w),
    ]
    draw.polygon(cut_poly, fill=(*SIGNAL_GOLD, 255))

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
    _draw_at_origin(draw, x + ox, y + oy, text, font, shadow_fill)
    _draw_at_origin(draw, x, y, text, font, fill)


def _draw_slab_typography(
    canvas: Image.Image,
    copy: ThumbnailCopy,
    *,
    font_path: str = DEFAULT_FONT_PATH,
    title_min_size: int | None = None,
) -> dict[str, tuple[int, int, int, int]]:
    """
    Draw the kicker, Seoul Rose rule, 3-line stacked title (TOP N lines in
    Signal Gold), flat Seoul Rose date badge, and count subtitle on `canvas`,
    always in the bundled faces. Returns drawn ink bounding boxes for layout checks.
    """
    text_layer = Image.new("RGBA", (THUMB_WIDTH, THUMB_HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(text_layer)
    boxes: dict[str, tuple[int, int, int, int]] = {}

    kicker_y = 66
    kicker_max_w = max_text_width_at(104)
    kicker_font, kicker_text, _ = _fit_text(
        draw, copy.kicker, kicker_max_w, start_size=26, min_size=16, font_path=UI_FONT_PATH,
    )
    if kicker_text:
        bx0, by0, bx1, by1 = _ink_box(draw, kicker_font, kicker_text)
        draw_x = TEXT_LEFT_X - bx0
        draw_y = kicker_y - by0
        _draw_shadowed_text(
            draw, (draw_x, draw_y), kicker_text, kicker_font, (*MUTED_NEUTRAL, 255),
            shadow_offset=(0, 2), shadow_fill=SUBTITLE_SHADOW_RGBA,
        )
        boxes["kicker"] = (TEXT_LEFT_X, kicker_y, TEXT_LEFT_X + (bx1 - bx0), kicker_y + (by1 - by0))

    rule_y = 112
    rule_w = min(124, max_text_width_at(rule_y + 4))
    draw.rectangle((TEXT_LEFT_X, rule_y, TEXT_LEFT_X + rule_w - 1, rule_y + 3), fill=(*SEOUL_ROSE, 255))
    boxes["rule"] = (TEXT_LEFT_X, rule_y, TEXT_LEFT_X + rule_w, rule_y + 4)

    line_slots_y = (160, 276, 392)
    line_max_ws = [max_text_width_at(slot_y + 92) for slot_y in line_slots_y]

    non_empty = [
        (i, normalize_text(t).strip())
        for i, t in enumerate(copy.title_lines)
        if normalize_text(t).strip()
    ]
    effective_title_min = copy.title_min_size if title_min_size is None else int(title_min_size)
    # Barlow Condensed caps stand about 0.72 of the size, so 120 fills the 86 px slot.
    uniform_size = 120
    for i, text in non_empty:
        _, _, fitted_sz = _fit_text(
            draw, text, line_max_ws[i], start_size=120, min_size=effective_title_min,
            font_path=display_font_path(text),
        )
        uniform_size = min(uniform_size, fitted_sz)

    for idx, slot_y in enumerate(line_slots_y):
        raw_line = copy.title_lines[idx] if idx < len(copy.title_lines) else ""
        if not normalize_text(raw_line).strip():
            continue
        color = (*title_line_color(raw_line), 255)
        font, text, _ = _fit_text(
            draw, raw_line, line_max_ws[idx], start_size=uniform_size, min_size=34,
            font_path=display_font_path(raw_line),
        )
        bx0, by0, bx1, by1 = _ink_box(draw, font, text)
        ink_h = by1 - by0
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

    badge_y0 = 526
    badge_h = 60
    badge_y1 = badge_y0 + badge_h
    badge_max_w = max_text_width_at(badge_y1)
    badge_pad_x = 22
    date_font, date_text, _ = _fit_text(
        draw, copy.date_label, max(40, badge_max_w - 2 * badge_pad_x),
        start_size=31, min_size=16, font_path=UI_FONT_PATH,
    )
    if date_text:
        dbx0, dby0, dbx1, dby1 = _ink_box(draw, date_font, date_text)
        ink_w = dbx1 - dbx0
        ink_h = dby1 - dby0
        badge_w = min(badge_max_w, max(min(336, badge_max_w), ink_w + 2 * badge_pad_x))
        draw.rectangle(
            (TEXT_LEFT_X, badge_y0, TEXT_LEFT_X + badge_w - 1, badge_y1 - 1),
            fill=(*SEOUL_ROSE, 255),
        )
        text_x = TEXT_LEFT_X + (badge_w - ink_w) // 2 - dbx0
        text_y = badge_y0 + (badge_h - ink_h) // 2 - dby0
        _draw_at_origin(draw, text_x, text_y, date_text, date_font, (*STAGE_OBSIDIAN, 255))
        boxes["date_badge"] = (TEXT_LEFT_X, badge_y0, TEXT_LEFT_X + badge_w, badge_y1)

    sub_y = 616
    sub_max_w = max_text_width_at(sub_y + 34)
    sub_font, sub_text, _ = _fit_text(
        draw, copy.subtitle, sub_max_w, start_size=26, min_size=15, font_path=UI_SEMIBOLD_FONT_PATH,
    )
    if sub_text:
        sbx0, sby0, sbx1, sby1 = _ink_box(draw, sub_font, sub_text)
        draw_x = TEXT_LEFT_X - sbx0
        draw_y = sub_y - sby0
        _draw_shadowed_text(
            draw, (draw_x, draw_y), sub_text, sub_font, (*MUTED_NEUTRAL, 255),
            shadow_offset=(0, 2), shadow_fill=SUBTITLE_SHADOW_RGBA,
        )
        boxes["subtitle"] = (TEXT_LEFT_X, sub_y, TEXT_LEFT_X + (sbx1 - sbx0), sub_y + (sby1 - sby0))

    composited = Image.alpha_composite(canvas.convert("RGBA"), text_layer)
    canvas.paste(composited.convert("RGB"), (0, 0))
    return boxes


def render_thumbnail_image(
    copy: ThumbnailCopy,
    hero_image: Image.Image | None = None,
    *,
    font_path: str = DEFAULT_FONT_PATH,
    title_min_size: int | None = None,
) -> tuple[Image.Image, dict[str, tuple[int, int, int, int]]]:
    """Compose a 1280 x 720 RGB thumbnail image and return `(image, layout_boxes)`."""
    canvas = Image.new("RGB", (THUMB_WIDTH, THUMB_HEIGHT), VELVET_PLUM)
    _compose_hero_panel(canvas, hero_image)
    slab = _render_slab_overlay()
    canvas = Image.alpha_composite(canvas.convert("RGBA"), slab).convert("RGB")
    boxes = _draw_slab_typography(canvas, copy, font_path=font_path, title_min_size=title_min_size)
    return canvas, boxes


# ---------------------------------------------------------------------------
# multi_face layout: four distinct acts in edge-to-edge portrait columns.
# ---------------------------------------------------------------------------

MULTI_FACE_LAYOUT = "multi_face"
OBSIDIAN_PLUM_SLAB_LAYOUT = "obsidian_plum_slab"
# The old name of the single hero layout.
COBALT_SLAB_LAYOUT = OBSIDIAN_PLUM_SLAB_LAYOUT
MULTI_FACE_PANELS = 4
PANEL_WIDTH = THUMB_WIDTH // MULTI_FACE_PANELS
# Plain Stage Obsidian gaps between the columns.
DIVIDER_WIDTH = 6
# Faces sit centered in the upper-middle of each column, clear of the scrim.
PANEL_FACE_Y = 0.34
PANEL_FACE_TARGET_HEIGHT_PX = 170.0
PANEL_FACE_FULL_HEIGHT_PX = (150.0, 300.0)
PANEL_MAX_ZOOM = 1.6
PANEL_FACE_EDGE_MARGIN_PX = 6
PANEL_MIN_LUMA = 55.0
PANEL_CLEAN_MIN_QUALITY = 0.5
PANEL_SONGS_PER_ACT = 2
PANEL_SCAN_ACTS = 10
ERA_SCAN_ACTS = 6
# Faces must end above this line to count as a column portrait.
SCRIM_TOP_Y = int(round(THUMB_HEIGHT * 0.74))
# The bottom band: clear at MULTI_FACE_SCRIM_TOP_Y, easing into solid Stage
# Obsidian at MULTI_FACE_BAND_TOP_Y and solid from there to the bottom edge.
MULTI_FACE_SCRIM_TOP_Y = 390
MULTI_FACE_BAND_TOP_Y = 470
MULTI_FACE_SCRIM_BODY_Y = MULTI_FACE_BAND_TOP_Y
# Seoul Rose accent rule over the band top, with a Hairline running on to the right margin.
MULTI_FACE_RULE_Y = MULTI_FACE_BAND_TOP_Y - 12
MULTI_FACE_RULE_HEIGHT = 4
MULTI_FACE_RULE_X = (48, 290)
MULTI_FACE_HAIRLINE_RIGHT_X = 1232
# Vertical Seoul Rose spine beside the headline rows.
MULTI_FACE_SPINE_X = 48
MULTI_FACE_SPINE_WIDTH = 8
# The YouTube duration badge at its largest relative size (the 168 x 94
# compact card), scaled to 1280 x 720. TIMESTAMP_ZONE is the slab's smaller
# full-size zone. No multi_face text row reaching below the zone's top edge
# may cross its left edge.
MULTI_FACE_BADGE_ZONE = (930, 552, 1250, 696)
MULTI_FACE_BADGE_CLEARANCE = 12
# Headline: up to two left-aligned rows ending at MULTI_FACE_TEXT_BOTTOM_Y.
MULTI_FACE_TEXT_LEFT_X = 80
MULTI_FACE_TEXT_BOTTOM_Y = 672
MULTI_FACE_HEADLINE_SIZE = (56, 112)
MULTI_FACE_HEADLINE_GAP = 0.30
# Year labels: one row centered per column, ending above the badge zone.
MULTI_FACE_YEAR_BOTTOM_Y = MULTI_FACE_BADGE_ZONE[1] - 8
MULTI_FACE_YEAR_SIZE = (40, 80)
MULTI_FACE_YEAR_SIDE_MARGIN = 26
# Date pill beside the headline: Seoul Rose fill, Stage Obsidian ink.
MULTI_FACE_PILL_HEIGHT = 46
MULTI_FACE_PILL_FONT_SIZE = (16, 26)
MULTI_FACE_PILL_PAD_X = 20
MULTI_FACE_PILL_GAP = 22
_PANEL_INFO_KEY = "songranking_panel_portrait"

_ACT_SPLIT_RE = re.compile(
    r"\s*(?:,|&|\+|\s(?:x|X|×|feat\.?|ft\.?|featuring|with|and|vs\.?)\s)\s*"
)
_ACT_PAREN_RE = re.compile(r"\((?:feat|ft|with|prod)[^)]*\)", re.IGNORECASE)


def resolve_thumbnail_layout(chart_name: str | None, layout: str | None = None) -> str:
    """
    Return the thumbnail layout: `layout` when given, else the chart's
    thumbnail_layout, else obsidian_plum_slab. The old name cobalt_slab gives
    obsidian_plum_slab. Raises ValueError for an unknown layout.
    """
    if layout is not None:
        return charts.validate_thumbnail_layout(layout, "Thumbnail layout")
    name = (chart_name or "").strip().lower()
    if not name:
        return OBSIDIAN_PLUM_SLAB_LAYOUT
    definition = charts.load_definition(name, allow_unknown=True)
    value = definition.get("thumbnail_layout")
    if not value:
        return OBSIDIAN_PLUM_SLAB_LAYOUT
    return charts.validate_thumbnail_layout(value, f"Chart {name!r} thumbnail_layout")


def _credited_act_keys(artist: str) -> list[str]:
    text = _ACT_PAREN_RE.sub(" ", normalize_text(str(artist or "")))
    keys = []
    for part in _ACT_SPLIT_RE.split(text):
        key = "".join(ch for ch in part.casefold() if ch.isalnum())
        if key and key not in keys:
            keys.append(key)
    return keys


def act_keys(artist: str) -> frozenset[str]:
    """
    Compact keys of the acts an artist credit names: "ROSÉ & Bruno Mars"
    gives {"rosé", "brunomars"}, "(G)I-DLE" gives {"gidle"}.
    """
    return frozenset(_credited_act_keys(artist))


def acts_overlap(left: frozenset[str], right: frozenset[str]) -> bool:
    """
    True when two credits share an act. A key that starts another key of at
    least 3 characters counts as the same act, so a unit ("EXO-K", "NCT U")
    matches its group.
    """
    for a in left:
        for b in right:
            if a == b:
                return True
            short, long_ = (a, b) if len(a) <= len(b) else (b, a)
            if len(short) >= 3 and long_.startswith(short):
                return True
    return False


@dataclass(frozen=True)
class PanelPortrait:
    """
    The main face of a multi_face column, in 320 x 720 column pixels, and the
    column crop of the bar-trimmed frame that puts it there.
    """

    box: tuple[float, float, float, float]
    geometry: tuple[int, int, int, int]
    single: bool
    quality: float
    glyphs: int
    luma: float

    @property
    def clean(self) -> bool:
        return (
            self.single
            and self.quality >= PANEL_CLEAN_MIN_QUALITY
            and self.glyphs < HERO_TEXT_MIN_GLYPHS
            and self.luma >= PANEL_MIN_LUMA
        )

    @property
    def tier(self) -> int:
        """3 for a clean portrait, 2 for a single focused face, 1 for a clear face."""
        if self.clean:
            return 3
        return 2 if self.single else 1


def _panel_crop_geometry(
    src_w: int,
    src_h: int,
    face_box: tuple[float, float, float, float] | None = None,
    focus_x: float = 0.5,
    *,
    lower: bool = True,
) -> tuple[int, int, int, int]:
    """
    Return `(scaled_w, scaled_h, crop_x, crop_y)` of a 320 x 720 column crop.
    A face is centered across the column with its center at PANEL_FACE_Y,
    zooming past a cover fit (up to PANEL_MAX_ZOOM) when the face sits too
    low or too small, or with `lower` too high; without a face the column
    centers on `focus_x`.
    """
    cover = max(PANEL_WIDTH / max(1, src_w), THUMB_HEIGHT / max(1, src_h))
    scale = cover
    target_y = PANEL_FACE_Y * THUMB_HEIGHT
    if face_box is not None:
        fx0, fy0, fx1, fy1 = face_box
        cx, cy = (fx0 + fx1) / 2.0, (fy0 + fy1) / 2.0
        if src_h - cy > 1.0:
            scale = max(scale, (THUMB_HEIGHT - target_y) / (src_h - cy))
        if lower and cy > 1.0:
            scale = max(scale, target_y / cy)
        scale = max(scale, PANEL_FACE_TARGET_HEIGHT_PX / max(1.0, fy1 - fy0))
        scale = min(scale, cover * PANEL_MAX_ZOOM)
    else:
        cx, cy = focus_x * src_w, PANEL_FACE_Y * src_h
    scaled_w = max(PANEL_WIDTH, int(round(src_w * scale)))
    scaled_h = max(THUMB_HEIGHT, int(round(src_h * scale)))
    sx, sy = scaled_w / max(1, src_w), scaled_h / max(1, src_h)
    crop_x = max(0, min(scaled_w - PANEL_WIDTH, int(round(cx * sx - PANEL_WIDTH / 2.0))))
    crop_y = max(0, min(scaled_h - THUMB_HEIGHT, int(round(cy * sy - target_y))))
    return scaled_w, scaled_h, crop_x, crop_y


def _map_to_panel(
    box: tuple[float, float, float, float],
    src_size: tuple[int, int],
    geometry: tuple[int, int, int, int],
) -> tuple[float, float, float, float]:
    scaled_w, scaled_h, crop_x, crop_y = geometry
    sx, sy = scaled_w / max(1, src_size[0]), scaled_h / max(1, src_size[1])
    x0, y0, x1, y1 = box
    return x0 * sx - crop_x, y0 * sy - crop_y, x1 * sx - crop_x, y1 * sy - crop_y


def _face_fits_panel(box: tuple[float, float, float, float]) -> bool:
    """True when a column-space face box sits whole in the column above the scrim."""
    x0, y0, x1, y1 = box
    margin = PANEL_FACE_EDGE_MARGIN_PX
    return x0 >= margin and x1 <= PANEL_WIDTH - margin and y0 >= 0 and y1 <= SCRIM_TOP_Y


def _panel_scale_score(face_h: float) -> float:
    low, high = PANEL_FACE_FULL_HEIGHT_PX
    if face_h < low:
        return max(0.0, (face_h - HERO_FACE_MIN_HEIGHT_PX) / (low - HERO_FACE_MIN_HEIGHT_PX))
    if face_h > high:
        return max(0.5, 1.0 - (face_h - high) / 300.0)
    return 1.0


def _crop_panel(cleaned: Image.Image, geometry: tuple[int, int, int, int]) -> Image.Image:
    scaled_w, scaled_h, crop_x, crop_y = geometry
    resized = cleaned.resize((scaled_w, scaled_h), Image.Resampling.LANCZOS)
    return resized.crop((crop_x, crop_y, crop_x + PANEL_WIDTH, crop_y + THUMB_HEIGHT))


def panel_portrait(img: Image.Image) -> PanelPortrait | None:
    """
    Return the portrait of the tallest clear face of `img` that fits a
    multi_face column, or None when it shows none or no detector is available.

    The face must be at least HERO_FACE_MIN_HEIGHT_PX tall in the column, sit
    whole inside it and above the bottom scrim. Another confident face that
    shows in the column is a rival: one nearly as tall, as sharp, or cut off
    by the column edge makes the portrait crowded (not single). Overlay text
    glyphs (captions, lyrics, speech bubbles, logos) and the column's mean
    luma above the scrim are measured on the column crop.

    A frame keeps its portrait, so its faces are detected once.
    """
    if _PANEL_INFO_KEY in img.info:
        return img.info[_PANEL_INFO_KEY]
    cleaned = trim_cinema_bars(img).convert("RGB")
    faces = face_detect.detect_faces(cleaned)
    result = None
    if faces:
        src_size = cleaned.size
        chosen = None
        for face in sorted(faces, key=lambda f: -(f.box[3] - f.box[1])):
            if not _is_clear_face(face):
                continue
            # Lowering a high face zooms in, so fall back to no lowering when the face then outgrows the column.
            for lower in (True, False):
                geometry = _panel_crop_geometry(*src_size, face.box, lower=lower)
                box = _map_to_panel(face.box, src_size, geometry)
                if box[3] - box[1] >= HERO_FACE_MIN_HEIGHT_PX and _face_fits_panel(box):
                    chosen = (face, geometry, box)
                    break
            if chosen is not None:
                break
        if chosen is not None:
            face, geometry, box = chosen
            face_h = box[3] - box[1]
            gray = cleaned.convert("L")
            scale = _focus_scale(face.box[3] - face.box[1])
            face_sharp = _face_sharpness(gray, face.box, scale)
            competing = False
            rival_ratio = 0.0
            for other in faces:
                if other is face or other.score < HERO_RIVAL_MIN_SCORE:
                    continue
                rival = _map_to_panel(other.box, src_size, geometry)
                if rival[2] <= 0 or rival[0] >= PANEL_WIDTH or rival[3] <= 0 or rival[1] >= THUMB_HEIGHT:
                    continue
                ratio = (rival[3] - rival[1]) / face_h
                if ratio < HERO_RIVAL_IGNORED_RATIO:
                    continue
                sharp = _face_sharpness(gray, other.box, scale)
                if (ratio >= HERO_RIVAL_COMPETING_RATIO or sharp >= HERO_RIVAL_SHARP_FRACTION * face_sharp
                        or not _face_fits_panel(rival)):
                    competing = True
                rival_ratio = max(rival_ratio, ratio)
            dominance = 0.0 if competing else 1.0 - rival_ratio / HERO_RIVAL_COMPETING_RATIO
            sharpness = min(1.0, max(0.0, (face_sharp - HERO_FACE_MIN_SHARPNESS)
                                     / (HERO_FACE_FULL_SHARPNESS - HERO_FACE_MIN_SHARPNESS)))
            centre_y = (box[1] + box[3]) / 2.0 / THUMB_HEIGHT
            placement = max(0.0, 1.0 - abs(centre_y - PANEL_FACE_Y) / 0.2)
            quality = (0.35 * dominance + 0.25 * _panel_scale_score(face_h) + 0.25 * sharpness
                       + 0.15 * placement)
            single = not competing and face_sharp >= HERO_FACE_MIN_SHARPNESS

            column = _crop_panel(cleaned, geometry)
            luma = float(ImageStat.Stat(column.crop((0, 0, PANEL_WIDTH, SCRIM_TOP_Y)).convert("L")).mean[0])
            text_scale = HERO_TEXT_SCALE
            small = column.resize(
                (max(1, int(round(PANEL_WIDTH * text_scale))), max(1, int(round(THUMB_HEIGHT * text_scale)))),
                Image.Resampling.BILINEAR,
            )
            rows = (np.arange(small.height, dtype=np.float32) + 0.5) / text_scale
            cols = (np.arange(small.width, dtype=np.float32) + 0.5) / text_scale
            fx0, fy0, fx1, fy1 = box
            visible = ~(
                (cols[None, :] >= fx0) & (cols[None, :] <= fx1) & (rows[:, None] >= fy0) & (rows[:, None] <= fy1)
            )
            glyphs = _text_glyph_count(np.asarray(small), visible)
            result = PanelPortrait(box, geometry, single, quality, glyphs, luma)
    img.info[_PANEL_INFO_KEY] = result
    return result


def _panel_frame_key(score: float, portrait: PanelPortrait | None) -> tuple[int, float]:
    """Rank a sampled frame for a column: by portrait tier, then quality, with score_frame as a smaller term."""
    if portrait is None:
        return 0, score
    return portrait.tier, HERO_PORTRAIT_WEIGHT * portrait.quality + HERO_FRAME_SCORE_WEIGHT * score


def render_panel(img: Image.Image) -> Image.Image:
    """Crop `img` to a 320 x 720 column around panel_portrait's face, else its subject band."""
    cleaned = trim_cinema_bars(img).convert("RGB")
    portrait = panel_portrait(img) if face_detect.available() else None
    if portrait is not None:
        geometry = portrait.geometry
    else:
        geometry = _panel_crop_geometry(
            cleaned.width, cleaned.height, focus_x=_detect_subject_focus_x(cleaned, PANEL_WIDTH / THUMB_WIDTH),
        )
    return _crop_panel(cleaned, geometry)


@dataclass(frozen=True)
class FacePanel:
    song: dict
    image: Image.Image
    tier: int
    quality: float = 0.0
    year: int | None = None


def _row_year(row: Mapping) -> int | None:
    value = _parse_int(row.get("chart_year"))
    return value if value > 0 else None


def _ranked_songs(rows: Sequence[Mapping]) -> list[dict]:
    """Active rows in chart order, one per video, each with its `_video_id`."""
    indexed = sorted(enumerate(_active_rows(rows)), key=lambda item: _row_rank(item[1], item[0]))
    songs: list[dict] = []
    seen: set[str] = set()
    for _, row in indexed:
        video_id = _row_video_id(row)
        if video_id and video_id not in seen:
            seen.add(video_id)
            songs.append({**row, "_video_id": video_id})
    return songs


def _act_groups(songs: Sequence[dict]) -> list[list[dict]]:
    """
    Group songs by their first credited act in first-appearance order, with
    single-act credits first inside each group.
    """
    groups: dict[str, list[dict]] = {}
    for song in songs:
        credited = _credited_act_keys(song.get("artist") or "")
        groups.setdefault(credited[0] if credited else song["_video_id"], []).append(song)
    return [sorted(group, key=lambda s: len(s["_act_keys"]) > 1) for group in groups.values()]


def _evaluate_song(
    song: dict, *, clip_paths: Mapping[str, str] | None, allow_remote: bool,
) -> FacePanel | None:
    image = _hero_image(song, clip_paths=clip_paths, allow_remote=allow_remote, panel=True)
    if image is None:
        return None
    portrait = panel_portrait(image)
    return FacePanel(
        song, image, portrait.tier if portrait else 0, portrait.quality if portrait else 0.0, _row_year(song),
    )


def _best_of_act(
    group: Sequence[dict],
    chosen_keys: list[frozenset[str]],
    *,
    clip_paths: Mapping[str, str] | None,
    allow_remote: bool,
    cache: dict[str, FacePanel | None],
) -> FacePanel | None:
    """Best panel among an act's first PANEL_SONGS_PER_ACT songs that share no act with the chosen panels."""
    best: FacePanel | None = None
    tried = 0
    for song in group:
        if any(acts_overlap(song["_act_keys"], keys) for keys in chosen_keys):
            continue
        if tried >= PANEL_SONGS_PER_ACT:
            break
        tried += 1
        vid = song["_video_id"]
        if vid not in cache:
            cache[vid] = _evaluate_song(song, clip_paths=clip_paths, allow_remote=allow_remote)
        panel = cache[vid]
        if panel is None:
            continue
        if best is None or (panel.tier, panel.quality) > (best.tier, best.quality):
            best = panel
        if best.tier == 3:
            break
    return best


def _pick_from_groups(
    groups: Sequence[Sequence[dict]],
    chosen: list[FacePanel],
    wanted: int,
    scan_acts: int,
    *,
    clip_paths: Mapping[str, str] | None,
    allow_remote: bool,
    cache: dict[str, FacePanel | None],
) -> list[FacePanel]:
    """
    Pick up to `wanted` panels of acts not yet chosen: the first acts in
    group order with a clean portrait among the first `scan_acts` acts, then
    the best remaining scanned acts by tier, then later acts in order. A
    panel always shows a clear face; an image without one never fills a
    column.
    """
    picked: list[FacePanel] = []
    runners: list[FacePanel] = []
    keys = [p.song["_act_keys"] for p in chosen]

    def taken(panel: FacePanel) -> bool:
        return any(acts_overlap(panel.song["_act_keys"], k) for k in keys)

    scanned = 0
    remaining = list(groups)
    while remaining and len(picked) < wanted and scanned < scan_acts:
        group = remaining.pop(0)
        best = _best_of_act(group, keys, clip_paths=clip_paths, allow_remote=allow_remote, cache=cache)
        scanned += 1
        if best is None:
            continue
        if best.tier == 3:
            picked.append(best)
            keys.append(best.song["_act_keys"])
        elif best.tier > 0:
            runners.append(best)
    for panel in sorted(runners, key=lambda p: -p.tier):
        if len(picked) >= wanted:
            break
        if not taken(panel):
            picked.append(panel)
            keys.append(panel.song["_act_keys"])
    while remaining and len(picked) < wanted:
        group = remaining.pop(0)
        best = _best_of_act(group, keys, clip_paths=clip_paths, allow_remote=allow_remote, cache=cache)
        if best is not None and best.tier > 0:
            picked.append(best)
            keys.append(best.song["_act_keys"])
    return picked


def _era_anchors(years: Sequence[int], count: int) -> list[int]:
    ordered = sorted(set(years))
    if len(ordered) <= count:
        return ordered
    return [ordered[round(i * (len(ordered) - 1) / (count - 1))] for i in range(count)]


def select_face_panels(
    rows: Sequence[Mapping],
    *,
    clip_paths: Mapping[str, str] | None = None,
    allow_remote: bool = True,
    chart_name: str | None = None,
    hero_video_id: str | None = None,
    hero_exclude: Sequence[str] | None = None,
    count: int = MULTI_FACE_PANELS,
) -> list[FacePanel]:
    """
    Pick up to `count` panels of distinct acts for a multi_face thumbnail.

    Songs credited to an act already shown never get a second panel (see
    acts_overlap). Acts come in chart order; each act offers its first
    PANEL_SONGS_PER_ACT songs, single-act credits first, and its panel is
    the one whose image shows the best column portrait (see panel_portrait).
    The first acts with a clean portrait win; when fewer than `count` show
    one, the next acts by portrait tier, then by chart order, fill in. Acts
    without a clear face never get a panel, so fewer than `count` panels
    come back when too few acts show one.

    On a chart that spans several years (rows with chart_year), the panels
    spread over the years: each takes the act nearest one of `count` evenly
    spaced anchor years, and panels come in year order with their year.
    Otherwise they come in chart order.

    `hero_video_id` puts that song in a panel and `hero_exclude` skips
    videos, each defaulting to the chart's thumbnail_hero_video_id and
    thumbnail_hero_exclude as in resolve_hero.
    """
    fixed, excluded = _hero_overrides(chart_name, hero_video_id, hero_exclude)
    songs = [s for s in _ranked_songs(rows) if s["_video_id"] not in excluded or s["_video_id"] == fixed]
    for song in songs:
        song["_act_keys"] = act_keys(song.get("artist") or "")
    order = {s["_video_id"]: i for i, s in enumerate(songs)}
    cache: dict[str, FacePanel | None] = {}
    chosen: list[FacePanel] = []
    if fixed:
        song = next((s for s in songs if s["_video_id"] == fixed), None)
        if song is None:
            raise ValueError(f"Thumbnail hero {fixed} is not a song of this chart")
        panel = _evaluate_song(song, clip_paths=clip_paths, allow_remote=allow_remote)
        if panel is None:
            raise ValueError(f"Thumbnail hero {fixed} has no clip or thumbnail image")
        chosen.append(panel)
    songs = [s for s in songs if not any(acts_overlap(s["_act_keys"], p.song["_act_keys"]) for p in chosen)]

    years = [y for s in songs if (y := _row_year(s)) is not None]
    era = len(set(years)) >= 2
    if era:
        anchors = _era_anchors(years + [p.year for p in chosen if p.year is not None], count)
        taken_slots = {
            min(range(len(anchors)), key=lambda i: (abs(anchors[i] - p.year), i))
            for p in chosen if p.year is not None
        }
        for slot, anchor in enumerate(anchors):
            if slot in taken_slots or len(chosen) >= count:
                continue
            members = [
                s for s in songs
                if (y := _row_year(s)) is not None
                and min(range(len(anchors)), key=lambda i: (abs(anchors[i] - y), i)) == slot
            ]
            members.sort(key=lambda s: (
                abs(_row_year(s) - anchor), _row_year(s), _parse_int(s.get("year_rank")) or order[s["_video_id"]],
            ))
            chosen += _pick_from_groups(
                _act_groups(members), chosen, 1, ERA_SCAN_ACTS,
                clip_paths=clip_paths, allow_remote=allow_remote, cache=cache,
            )
    if len(chosen) < count:
        chosen += _pick_from_groups(
            _act_groups(songs), chosen, count - len(chosen), PANEL_SCAN_ACTS,
            clip_paths=clip_paths, allow_remote=allow_remote, cache=cache,
        )
    if era:
        chosen.sort(key=lambda p: (p.year if p.year is not None else 10_000, order.get(p.song["_video_id"], 0)))
    else:
        chosen.sort(key=lambda p: order.get(p.song["_video_id"], 0))
    for panel in chosen:
        song = panel.song
        print(f"Thumbnail panel: #{song.get('rank')} {song.get('title')} - {song.get('artist')}"
              f"{f' ({panel.year})' if era and panel.year else ''}, portrait tier {panel.tier}")
    return chosen[:count]


def multi_face_headline(
    chart_name: str | None,
    copy: ThumbnailCopy,
    *,
    title_lines: Sequence[str] | None = None,
    kicker: str | None = None,
) -> tuple[str, ...]:
    """
    The multi_face headline lines: the title lines given or set by the chart,
    else the kicker given or set by the chart, else the chart's own title lines.
    """
    definition = charts.load_definition((chart_name or "").strip().lower(), allow_unknown=True)
    if title_lines is not None or definition.get("thumbnail_title") is not None:
        lines = copy.title_lines
    elif kicker is not None or definition.get("thumbnail_kicker") is not None:
        lines = (copy.kicker,)
    else:
        lines = copy.title_lines
    return tuple(text for line in lines if (text := normalize_text(str(line)).strip()))


def _render_scrim() -> Image.Image:
    """
    Bottom Stage Obsidian band: clear at MULTI_FACE_SCRIM_TOP_Y, easing in
    to solid at MULTI_FACE_BAND_TOP_Y, and solid from there to the bottom edge.
    """
    top, body = MULTI_FACE_SCRIM_TOP_Y, MULTI_FACE_BAND_TOP_Y
    y = np.arange(top, THUMB_HEIGHT, dtype=np.float32)
    t = np.clip((y - top) / float(body - top), 0.0, 1.0)
    eased = 255.0 * t * t * (3.0 - 2.0 * t)
    alpha = np.clip(np.round(eased), 0, 255).astype(np.uint8)
    layer = np.zeros((THUMB_HEIGHT, THUMB_WIDTH, 4), dtype=np.uint8)
    layer[top:, :, 0] = STAGE_OBSIDIAN[0]
    layer[top:, :, 1] = STAGE_OBSIDIAN[1]
    layer[top:, :, 2] = STAGE_OBSIDIAN[2]
    layer[top:, :, 3] = alpha[:, None]
    return Image.fromarray(layer, "RGBA")


def _divider_xs() -> list[int]:
    """Left x of each 6 px gap, centered on the boundaries between columns."""
    return [i * PANEL_WIDTH - DIVIDER_WIDTH // 2 for i in range(1, MULTI_FACE_PANELS)]


def _fit_font(
    draw: ImageDraw.ImageDraw, text: str, max_width: int, start_size: int, min_size: int, font_path: str,
) -> tuple[ImageFont.FreeTypeFont, int] | None:
    for size in range(start_size, min_size - 1, -1):
        font = _load_font(size, font_path)
        if _ink_width(draw, font, text) <= max_width:
            return font, size
    return None


def _row_max_width(left_x: float, bottom_y: float) -> float:
    """Widest row (1x px) that can start at `left_x` and end at `bottom_y` without crossing the badge zone."""
    zone_x, zone_y = MULTI_FACE_BADGE_ZONE[0], MULTI_FACE_BADGE_ZONE[1]
    right = THUMB_WIDTH - left_x if bottom_y <= zone_y else zone_x - MULTI_FACE_BADGE_CLEARANCE
    return right - left_x


def _draw_multi_face_text(
    canvas: Image.Image,
    headline: Sequence[str],
    year_labels: Sequence[int | None] | None,
    *,
    font_path: str,
    date_label: str | None = None,
) -> dict[str, tuple[int, int, int, int]]:
    """
    Draw the headline or, with `year_labels`, each column's year, at 4x
    supersampling with a soft drop shadow and no outline.

    The headline is one row, or two when it has more than one line (the rest
    joined), in Barlow Condensed (Pretendard when Barlow lacks a glyph): a
    TOP N line in Signal Gold, others in Warm Paper. It sits left-aligned at
    MULTI_FACE_TEXT_LEFT_X, ends at MULTI_FACE_TEXT_BOTTOM_Y, stays clear of
    MULTI_FACE_BADGE_ZONE, and has a Seoul Rose spine on its left. A
    `date_label` adds the date pill beside the first row (see
    _place_date_pill). Years sit centered in their columns on one row ending
    at MULTI_FACE_YEAR_BOTTOM_Y, above the badge zone.
    """
    ss = SUPERSAMPLE
    w, h = THUMB_WIDTH * ss, THUMB_HEIGHT * ss
    text_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    shadow_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(text_layer)
    shadow = ImageDraw.Draw(shadow_layer)
    boxes: dict[str, tuple[int, int, int, int]] = {}
    shadow_dy = 4 * ss

    # Each row: (box key, text, color, anchor x, centered, font size, ink bottom y, max width), all at 4x.
    rows: list[tuple[str, str, tuple[int, int, int], float, bool, int, float, float]] = []
    if year_labels is not None:
        max_w = (PANEL_WIDTH - 2 * MULTI_FACE_YEAR_SIDE_MARGIN) * ss
        labels = [(i, str(y)) for i, y in enumerate(year_labels) if y]
        low, size = MULTI_FACE_YEAR_SIZE[0] * ss, MULTI_FACE_YEAR_SIZE[1] * ss
        for _, text in labels:
            fitted = _fit_font(draw, text, max_w, size, low, display_font_path(text))
            size = fitted[1] if fitted else low
        for i, text in labels:
            rows.append((f"year_{i}", text, WARM_PAPER, (i + 0.5) * PANEL_WIDTH * ss, True, size,
                         MULTI_FACE_YEAR_BOTTOM_Y * ss, max_w))
    elif headline:
        # Gold is for a TOP N count row only; one row holds category words too, so it stays Warm Paper.
        if len(headline) > 1:
            texts = [headline[0], " ".join(headline[1:])]
            lines = [(text, title_line_color(text)) for text in texts]
        else:
            lines = [(headline[0], WARM_PAPER)]
        left = MULTI_FACE_TEXT_LEFT_X * ss
        bottom = MULTI_FACE_TEXT_BOTTOM_Y * ss
        max_w = _row_max_width(MULTI_FACE_TEXT_LEFT_X, MULTI_FACE_TEXT_BOTTOM_Y) * ss
        low, size = MULTI_FACE_HEADLINE_SIZE[0] * ss, MULTI_FACE_HEADLINE_SIZE[1] * ss
        for text, _ in lines:
            fitted = _fit_font(draw, text, max_w, size, low, display_font_path(text))
            size = fitted[1] if fitted else low
        heights = []
        for text, _ in lines:
            bx = _ink_box(draw, _load_font(size, display_font_path(text)), text)
            heights.append(bx[3] - bx[1])
        gap = MULTI_FACE_HEADLINE_GAP * max(heights)
        row_bottom = bottom
        for index in range(len(lines) - 1, -1, -1):
            text, color = lines[index]
            key = "headline" if len(lines) == 1 else f"headline_{index}"
            rows.append((key, text, color, left, False, size, row_bottom, max_w))
            row_bottom -= heights[index] + gap

    for key, text, color, anchor_x, centered, size, row_bottom, max_w in rows:
        font = _load_font(size, display_font_path(text))
        if _ink_width(draw, font, text) > max_w:
            text = ellipsize_to_fit(text, lambda s: _ink_width(draw, font, s) <= max_w, "...")
        bx0, by0, bx1, by1 = _ink_box(draw, font, text)
        origin_x = anchor_x - (bx1 - bx0) / 2.0 - bx0 if centered else anchor_x - bx0
        origin_y = row_bottom - by1
        _draw_at_origin(shadow, origin_x, origin_y + shadow_dy, text, font, SHADOW_RGBA)
        _draw_at_origin(draw, origin_x, origin_y, text, font, (*color, 255))
        boxes[key] = (
            int(math.floor((origin_x + bx0) / ss)), int(math.floor((origin_y + by0) / ss)),
            int(math.ceil((origin_x + bx1) / ss)), int(math.ceil((origin_y + by1) / ss)),
        )
    if "headline_0" in boxes:
        parts = [boxes[k] for k in boxes if k.startswith("headline_")]
        boxes["headline"] = (min(b[0] for b in parts), min(b[1] for b in parts),
                             max(b[2] for b in parts), max(b[3] for b in parts))

    if "headline" in boxes:
        _, top_y, _, bottom_y = boxes["headline"]
        spine = (MULTI_FACE_SPINE_X, top_y, MULTI_FACE_SPINE_X + MULTI_FACE_SPINE_WIDTH, bottom_y)
        draw.rectangle(
            (spine[0] * ss, spine[1] * ss, spine[2] * ss - 1, spine[3] * ss - 1), fill=(*SEOUL_ROSE, 255),
        )
        boxes["spine"] = spine
        row_keys = ["headline_0", "headline_1"] if "headline_0" in boxes else ["headline"]
        pill = _place_date_pill(draw, date_label, [boxes[k] for k in row_keys])
        if pill is not None:
            boxes["date_pill"] = pill

    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(4 * ss))
    combined = Image.alpha_composite(shadow_layer, text_layer)
    combined = combined.resize((THUMB_WIDTH, THUMB_HEIGHT), Image.Resampling.BOX)
    composited = Image.alpha_composite(canvas.convert("RGBA"), combined)
    canvas.paste(composited.convert("RGB"), (0, 0))
    return boxes


def _place_date_pill(
    draw: ImageDraw.ImageDraw,
    date_label: str | None,
    row_boxes: Sequence[tuple[int, int, int, int]],
) -> tuple[int, int, int, int] | None:
    """
    Draw the Seoul Rose date pill (Stage Obsidian Pretendard ink) on the 4x
    `draw` layer, top-aligned beside the first headline row, else beside the
    last, wherever it ends left of the badge zone (or of the right margin
    while it ends above the zone). Returns its 1x box, or None when it fits
    beside no row.
    """
    text = normalize_text(str(date_label or "")).strip().upper()
    if not text or not row_boxes:
        return None
    ss = SUPERSAMPLE
    zone_x, zone_y = MULTI_FACE_BADGE_ZONE[0], MULTI_FACE_BADGE_ZONE[1]
    font = _load_font(MULTI_FACE_PILL_FONT_SIZE[1] * ss, UI_FONT_PATH)
    bx0, by0, bx1, by1 = _ink_box(draw, font, text)
    pill_w = int(math.ceil((bx1 - bx0) / ss)) + 2 * MULTI_FACE_PILL_PAD_X
    pill_h = MULTI_FACE_PILL_HEIGHT
    candidates = [row_boxes[0]] + ([row_boxes[-1]] if len(row_boxes) > 1 else [])
    for row in candidates:
        x0 = row[2] + MULTI_FACE_PILL_GAP
        y0 = row[1]
        x1, y1 = x0 + pill_w, y0 + pill_h
        limit = zone_x - MULTI_FACE_BADGE_CLEARANCE if y1 > zone_y else THUMB_WIDTH - 48
        if x1 > limit or y1 > THUMB_HEIGHT:
            continue
        draw.rectangle((x0 * ss, y0 * ss, x1 * ss - 1, y1 * ss - 1), fill=(*SEOUL_ROSE, 255))
        origin_x = x0 * ss + (pill_w * ss - (bx1 - bx0)) / 2.0 - bx0
        origin_y = y0 * ss + (pill_h * ss - (by1 - by0)) / 2.0 - by0
        _draw_at_origin(draw, origin_x, origin_y, text, font, (*STAGE_OBSIDIAN, 255))
        return (x0, y0, x1, y1)
    return None


def render_multi_face_image(
    panel_images: Sequence[Image.Image],
    headline: Sequence[str] = (),
    *,
    year_labels: Sequence[int | None] | None = None,
    date_label: str | None = None,
    font_path: str = DEFAULT_FONT_PATH,
) -> tuple[Image.Image, dict[str, tuple[int, int, int, int]]]:
    """
    Compose the 1280 x 720 multi_face thumbnail from four MV images and
    return `(image, layout_boxes)`.

    Each image fills one edge-to-edge 320 px column (see render_panel), 6 px
    Stage Obsidian gaps split the columns, and a bottom band (easing in from
    MULTI_FACE_SCRIM_TOP_Y, solid from MULTI_FACE_BAND_TOP_Y) under a Seoul
    Rose accent rule holds the headline and the `date_label` pill, or the
    column years when `year_labels` is given (no pill then).
    """
    if len(panel_images) != MULTI_FACE_PANELS:
        raise ValueError(f"multi_face needs {MULTI_FACE_PANELS} panel images, got {len(panel_images)}")
    canvas = Image.new("RGB", (THUMB_WIDTH, THUMB_HEIGHT), STAGE_OBSIDIAN)
    boxes: dict[str, tuple[int, int, int, int]] = {}
    for index, image in enumerate(panel_images):
        x0 = index * PANEL_WIDTH
        canvas.paste(render_panel(image), (x0, 0))
        boxes[f"panel_{index}"] = (x0, 0, x0 + PANEL_WIDTH, THUMB_HEIGHT)

    draw = ImageDraw.Draw(canvas)
    for index, x in enumerate(_divider_xs(), start=1):
        draw.rectangle((x, 0, x + DIVIDER_WIDTH - 1, THUMB_HEIGHT - 1), fill=STAGE_OBSIDIAN)
        boxes[f"divider_{index}"] = (x, 0, x + DIVIDER_WIDTH, THUMB_HEIGHT)

    canvas = Image.alpha_composite(canvas.convert("RGBA"), _render_scrim()).convert("RGB")
    boxes["scrim"] = (0, MULTI_FACE_SCRIM_TOP_Y, THUMB_WIDTH, THUMB_HEIGHT)
    boxes["band"] = (0, MULTI_FACE_BAND_TOP_Y, THUMB_WIDTH, THUMB_HEIGHT)

    draw = ImageDraw.Draw(canvas)
    rule_x0, rule_x1 = MULTI_FACE_RULE_X
    rule_y0, rule_y1 = MULTI_FACE_RULE_Y, MULTI_FACE_RULE_Y + MULTI_FACE_RULE_HEIGHT
    hair_y0 = rule_y0 + (MULTI_FACE_RULE_HEIGHT - 2) // 2
    draw.rectangle((rule_x1, hair_y0, MULTI_FACE_HAIRLINE_RIGHT_X - 1, hair_y0 + 1), fill=HAIRLINE)
    draw.rectangle((rule_x0, rule_y0, rule_x1 - 1, rule_y1 - 1), fill=SEOUL_ROSE)
    boxes["rule"] = (rule_x0, rule_y0, rule_x1, rule_y1)
    boxes["hairline"] = (rule_x1, hair_y0, MULTI_FACE_HAIRLINE_RIGHT_X, hair_y0 + 2)

    boxes.update(_draw_multi_face_text(
        canvas, headline, year_labels, font_path=font_path,
        date_label=None if year_labels is not None else date_label,
    ))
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


def _render_multi_face_for_chart(
    rows: Sequence[Mapping],
    copy: ThumbnailCopy,
    *,
    chart_name: str | None,
    clip_paths: Mapping[str, str] | None,
    allow_remote: bool,
    title_lines: Sequence[str] | None,
    kicker: str | None,
    font_path: str,
    hero_video_id: str | None,
    hero_exclude: Sequence[str] | None,
) -> Image.Image | None:
    """Render a chart's multi_face thumbnail, or return None (with a notice) when it cannot have four panels."""
    if not face_detect.available():
        print("Notice: multi_face thumbnail needs the face detector, so it uses the obsidian_plum_slab layout.")
        return None
    panels = select_face_panels(
        rows, clip_paths=clip_paths, allow_remote=allow_remote, chart_name=chart_name,
        hero_video_id=hero_video_id, hero_exclude=hero_exclude,
    )
    if len(panels) < MULTI_FACE_PANELS:
        print(f"Notice: multi_face thumbnail found {len(panels)} of {MULTI_FACE_PANELS} distinct acts "
              "with an image, so it uses the obsidian_plum_slab layout.")
        return None
    era = len({y for row in _active_rows(rows) if (y := _row_year(row)) is not None}) >= 2
    year_labels = [panel.year for panel in panels] if era else None
    headline = () if era else multi_face_headline(chart_name, copy, title_lines=title_lines, kicker=kicker)
    image, _ = render_multi_face_image(
        [panel.image for panel in panels], headline, year_labels=year_labels,
        date_label=copy.date_label, font_path=font_path,
    )
    return image


def generate_chart_thumbnail(
    rows: Sequence[Mapping],
    output_path: str | Path,
    *,
    chart_name: str | None = None,
    hero_image: Image.Image | None = None,
    clip_paths: Mapping[str, str] | None = None,
    allow_remote: bool = True,
    kicker: str | None = None,
    title_lines: Sequence[str] | None = None,
    date_label: str | None = None,
    subtitle: str | None = None,
    reference_date: date | str | None = None,
    allow_incomplete_date: bool = False,
    font_path: str = DEFAULT_FONT_PATH,
    quality: int = DEFAULT_JPEG_QUALITY,
    hero_video_id: str | None = None,
    hero_exclude: Sequence[str] | None = None,
    layout: str | None = None,
) -> Path:
    """
    End-to-end thumbnail generator from chart rows to a saved 1280 x 720 JPEG.

    The layout is `layout` when given, else the chart's thumbnail_layout
    (see resolve_thumbnail_layout). An obsidian_plum_slab thumbnail shows
    `hero_image`, else the hero from collect_hero_image. A multi_face
    thumbnail picks its own four panels (see select_face_panels) and falls
    back to obsidian_plum_slab, with a notice, when no face detector is available
    or fewer than four distinct acts have an image.
    """
    copy = resolve_chart_copy(
        chart_name,
        rows,
        kicker=kicker,
        title_lines=title_lines,
        date_label=date_label,
        subtitle=subtitle,
        reference_date=reference_date,
        allow_incomplete_date=allow_incomplete_date,
    )
    if resolve_thumbnail_layout(chart_name, layout) == MULTI_FACE_LAYOUT:
        multi = _render_multi_face_for_chart(
            rows, copy, chart_name=chart_name, clip_paths=clip_paths, allow_remote=allow_remote,
            title_lines=title_lines, kicker=kicker, font_path=font_path,
            hero_video_id=hero_video_id, hero_exclude=hero_exclude,
        )
        if multi is not None:
            return save_thumbnail_jpeg(multi, output_path, quality=quality)
    image = (
        hero_image
        if hero_image is not None
        else collect_hero_image(
            rows,
            clip_paths=clip_paths,
            allow_remote=allow_remote,
            chart_name=chart_name,
            hero_video_id=hero_video_id,
            hero_exclude=hero_exclude,
        )
    )
    rendered, _ = render_thumbnail_image(copy, image, font_path=font_path)
    return save_thumbnail_jpeg(rendered, output_path, quality=quality)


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
    reference_date: date | str | None = None,
    allow_incomplete_date: bool = False,
    font_path: str = DEFAULT_FONT_PATH,
    quality: int = DEFAULT_JPEG_QUALITY,
    thumbnail_hero: str = "top",
    hero_video_id: str | None = None,
    hero_exclude: Sequence[str] | None = None,
    layout: str | None = None,
) -> Path:
    """
    Load rows from `csv_path` and generate a 1280 x 720 JPEG thumbnail. With
    `thumbnail_hero` dynamic, the hero is the song the CSV records as its
    episode's thumbnail hero when it has one. `hero_video_id` and
    `hero_exclude` work as in resolve_hero, and `layout` as in
    generate_chart_thumbnail.
    """
    rows = load_chart_rows(csv_path)
    recorded = next(
        (_row_video_id(row) for row in rows if str(row.get("thumbnail_hero") or "").strip()), "",
    )
    hero = resolve_hero(
        rows, dynamic=True, current_hero=recorded, allow_remote=allow_remote,
        chart_name=chart_name, hero_video_id=hero_video_id, hero_exclude=hero_exclude,
    ) if thumbnail_hero == "dynamic" and resolve_thumbnail_layout(chart_name, layout) != MULTI_FACE_LAYOUT else None
    return generate_chart_thumbnail(
        rows,
        output_path,
        chart_name=chart_name,
        hero_image=hero.image if hero else None,
        allow_remote=allow_remote,
        kicker=kicker,
        title_lines=title_lines,
        date_label=date_label,
        subtitle=subtitle,
        reference_date=reference_date,
        allow_incomplete_date=allow_incomplete_date,
        font_path=font_path,
        quality=quality,
        hero_video_id=hero_video_id,
        hero_exclude=hero_exclude,
        layout=layout,
    )
