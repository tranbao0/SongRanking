"""
Automated 1280 x 720 YouTube thumbnail generator for 16:9 SongRanking charts.

Renders the Broadcast Cobalt Slab + Single Hero MV design: a 4x supersampled
Royal Cobalt left slab with gold left spine, cyan diagonal edge, micro-dot
grid, and stacked bold typography paired with one full-height hero panel on the
right sourced from the chart's #1 highest-profile song, or the next song with a
single focused face or a clear face (cached local chorus clip frame first,
official YouTube thumbnail fallback, cinema-bar auto-trimmed).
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
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont, ImageStat

import charts
from render import encoding, face_detect
from render.cinema_bars import bar_crop_box
from render.overlay import _draw_at_origin, _parse_release_date, _resolve_font_path, _text_bbox, ellipsize_to_fit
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
HERO_PANEL_LEFT = 455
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

DEFAULT_FONT_PATH = "C:/Windows/Fonts/malgunbd.ttf"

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
    """Return the x coordinate of the diagonal cobalt slab edge at vertical position y."""
    clamped_y = max(0.0, min(float(THUMB_HEIGHT), float(y)))
    return SLAB_TOP_X + (SLAB_BOTTOM_X - SLAB_TOP_X) * (clamped_y / float(THUMB_HEIGHT))


def max_text_width_at(y_bottom: float) -> int:
    """Return the widest text ink span allowed at y_bottom without touching the cyan edge."""
    inner_cyan_x = slab_right_x(y_bottom) - (CYAN_EDGE_WIDTH / 2.0)
    return max(40, int(math.floor(inner_cyan_x - TEXT_RIGHT_CLEARANCE - TEXT_LEFT_X)))


def _load_font(size: int, font_path: str = DEFAULT_FONT_PATH) -> ImageFont.FreeTypeFont:
    resolved = _resolve_font_path(font_path)
    return ImageFont.truetype(resolved, max(8, int(round(size))))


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
) -> Image.Image | None:
    """
    Resolve one song's hero MV image: the best frame from its cached local
    chorus clip first, else the official YouTube thumbnail when
    `allow_remote` is True.
    """
    url = str(song.get("url") or "").strip()
    video_id = song["_video_id"]
    try:
        local_clip = find_local_clip(url, video_id=video_id, clip_paths=clip_paths)
        if local_clip:
            frame = extract_best_frame(local_clip)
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
    visible_left = slab_right_x(THUMB_HEIGHT * 0.5) + (CYAN_EDGE_WIDTH / 2.0)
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


def extract_best_frame(clip_path: str | Path) -> Image.Image | None:
    """
    Sample evenly spaced adjacent frame pairs from a local MP4 clip in a single
    ffmpeg pass and return the best frame by _hero_frame_key: a single
    dominant face in focus beats a crowded clear face, which beats a frame
    with no clear face (see hero_portrait), and a face frame without overlay
    text beats one with it (see hero_has_overlay_text). Without a face detector the
    sharpest, steadiest centered-subject frame by score_frame wins.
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
    in the visible right area clear of the angled cobalt slab edge.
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
    if x0 < slab_right_x(y0) + CYAN_EDGE_WIDTH / 2.0 + margin:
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
    slab_edge = SLAB_TOP_X + (SLAB_BOTTOM_X - SLAB_TOP_X) * (rows / THUMB_HEIGHT) + CYAN_EDGE_WIDTH / 2.0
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
    slab_edge = SLAB_TOP_X + (SLAB_BOTTOM_X - SLAB_TOP_X) * (rows / THUMB_HEIGHT) + CYAN_EDGE_WIDTH / 2.0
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
    """Render a flat Royal Cobalt geometric right backdrop when no hero MV image exists."""
    ss = SUPERSAMPLE
    w, h = width * ss, height * ss
    layer = Image.new("RGBA", (w, h), (*COBALT_MID, 255))
    draw = ImageDraw.Draw(layer)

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

    draw.rectangle((0, 0, GOLD_SPINE_WIDTH * ss - 1, h - 1), fill=(*GOLD, 255))

    dx = bot_x - top_x
    dy = float(h)
    length = math.hypot(dx, dy)
    nx = dy / length
    ny = -dx / length
    half_w = (CYAN_EDGE_WIDTH * ss) / 2.0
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
    Draw kicker, cyan rule, 3-line stacked title, flat gold date badge, and count
    subtitle on `canvas`. Returns drawn ink bounding boxes for layout checks.
    """
    text_layer = Image.new("RGBA", (THUMB_WIDTH, THUMB_HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(text_layer)
    boxes: dict[str, tuple[int, int, int, int]] = {}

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

    line_slots_y = (160, 276, 392)
    line_colors = ((*WHITE, 255), (*BROADCAST_CYAN, 255), (*WHITE, 255))
    line_max_ws = [max_text_width_at(slot_y + 92) for slot_y in line_slots_y]

    non_empty = [
        (i, normalize_text(t).strip())
        for i, t in enumerate(copy.title_lines)
        if normalize_text(t).strip()
    ]
    effective_title_min = copy.title_min_size if title_min_size is None else int(title_min_size)
    uniform_size = 104
    for i, text in non_empty:
        _, _, fitted_sz = _fit_text(
            draw, text, line_max_ws[i], start_size=104, min_size=effective_title_min, font_path=font_path,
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
        text_x = TEXT_LEFT_X + (badge_w - ink_w) // 2 - dbx0
        text_y = badge_y0 + (badge_h - ink_h) // 2 - dby0
        _draw_at_origin(draw, text_x, text_y, date_text, date_font, (*DARK_INK, 255))
        boxes["date_badge"] = (TEXT_LEFT_X, badge_y0, TEXT_LEFT_X + badge_w, badge_y1)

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
    hero_image: Image.Image | None = None,
    *,
    font_path: str = DEFAULT_FONT_PATH,
    title_min_size: int | None = None,
) -> tuple[Image.Image, dict[str, tuple[int, int, int, int]]]:
    """Compose a 1280 x 720 RGB thumbnail image and return `(image, layout_boxes)`."""
    canvas = Image.new("RGB", (THUMB_WIDTH, THUMB_HEIGHT), COBALT_GROUND)
    _compose_hero_panel(canvas, hero_image)
    slab = _render_slab_overlay()
    canvas = Image.alpha_composite(canvas.convert("RGBA"), slab).convert("RGB")
    boxes = _draw_slab_typography(canvas, copy, font_path=font_path, title_min_size=title_min_size)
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
) -> Path:
    """
    End-to-end thumbnail generator from chart rows to a saved 1280 x 720 JPEG.
    Without `hero_image`, the hero comes from collect_hero_image.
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
) -> Path:
    """
    Load rows from `csv_path` and generate a 1280 x 720 JPEG thumbnail. With
    `thumbnail_hero` dynamic, the hero is the song the CSV records as its
    episode's thumbnail hero when it has one. `hero_video_id` and
    `hero_exclude` work as in resolve_hero.
    """
    rows = load_chart_rows(csv_path)
    recorded = next(
        (_row_video_id(row) for row in rows if str(row.get("thumbnail_hero") or "").strip()), "",
    )
    hero = resolve_hero(
        rows, dynamic=True, current_hero=recorded, allow_remote=allow_remote,
        chart_name=chart_name, hero_video_id=hero_video_id, hero_exclude=hero_exclude,
    ) if thumbnail_hero == "dynamic" else None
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
    )
