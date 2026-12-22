import array
import json
import math
import os
import re
import struct
import subprocess
import sys
import unicodedata
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont


if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared import config, mv_filter
from shared.dates import today_kst
from shared.text_norm import format_act_display_name, normalize_text


def load_style(path=config.STYLE_FILE):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


_MONTH_ABBR = (
    "JAN", "FEB", "MAR", "APR", "MAY", "JUN",
    "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
)


def is_vertical_stack(style) -> bool:
    """Return True when `style` selects the 9:16 vertical stack layout."""
    return bool(style and style.get("layout", "landscape") == "vertical_stack")


def _parse_release_date(value) -> date | None:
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


def format_header_date(release_dates=None, fallback_date: date | None = None, *, with_year=False) -> str:
    """
    Format the latest valid date from `release_dates` (a single date/string or
    an iterable of them) as uppercase `MON D` (e.g. `DEC 5`), or `MON D, YYYY`
    with `with_year`, falling back to `fallback_date` or the KST date today.
    """
    candidates = []
    if isinstance(release_dates, (str, date, datetime)):
        parsed = _parse_release_date(release_dates)
        if parsed is not None:
            candidates.append(parsed)
    elif release_dates is not None:
        for item in release_dates:
            parsed = _parse_release_date(item)
            if parsed is not None:
                candidates.append(parsed)
    chosen = max(candidates) if candidates else (fallback_date or today_kst())
    label = f"{_MONTH_ABBR[chosen.month - 1]} {chosen.day}"
    return f"{label}, {chosen.year}" if with_year else label


def format_header_month_year(reference_date=None) -> str:
    """Format `reference_date` (or KST today) as uppercase `MON YYYY` (e.g. `DEC 2026`)."""
    chosen = _parse_release_date(reference_date) or today_kst()
    return f"{_MONTH_ABBR[chosen.month - 1]} {chosen.year}"


def _shadow_cfg(style):
    cfg = style.get("shadow")
    if cfg is not None:
        color = _rgb(cfg.get("color", [0, 0, 0]))
        alpha = cfg.get("alpha", 195)
        offset = cfg.get("offset", [0, 3])
        return offset, (*color, alpha)
    r_cfg = style.get("rank", {})
    color = _rgb(r_cfg.get("shadow_color", [0, 0, 0]))
    alpha = r_cfg.get("shadow_alpha", 195)
    offset = r_cfg.get("shadow_offset", [0, 3])
    return offset, (*color, alpha)


def _accent_rgb(style, section_cfg=None):
    for candidate in (
        section_cfg.get("spine_color") if section_cfg else None,
        style.get("bar", {}).get("spine_color"),
        style.get("header", {}).get("spine_color"),
        style.get("header", {}).get("date_color"),
        style.get("rank", {}).get("color"),
    ):
        if candidate is not None:
            return _rgb(candidate)
    return (255, 199, 46)


# Han and kana runs carry no spaces, so a line may break between any two of their characters.
_UNSPACED_SCRIPT = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff66-\uff9f]")
_CUT_TAIL_CATEGORIES = frozenset({"Po", "Pd", "Ps", "Pi", "Pc"})


def _strip_cut_tail(text):
    end = len(text)
    while end and (text[end - 1].isspace() or unicodedata.category(text[end - 1]) in _CUT_TAIL_CATEGORIES):
        end -= 1
    return text[:end]


_OPEN_BRACKETS = "([（【「"
_CLOSE_BRACKETS = ")]）】」"


def _drop_unclosed_bracket(head):
    """
    Cut `head` back to just before its outermost bracket left open, so a cut
    never ends inside a parenthetical. A head that opens with that bracket
    stays as it is.
    """
    opened = []
    for i, ch in enumerate(head):
        if ch in _OPEN_BRACKETS:
            opened.append(i)
        elif ch in _CLOSE_BRACKETS and opened:
            opened.pop()
    if not opened:
        return head
    return _strip_cut_tail(head[:opened[0]]) or head


def ellipsize_to_fit(text, fits, ellipsis="…"):
    """
    Return the longest head of `text` that `fits` with `ellipsis` appended.
    The cut lands on a space or inside a Han or kana run, and trailing spaces
    and punctuation are dropped before the ellipsis. A cut inside brackets
    falls back to before the open bracket. When no such cut fits, the first
    word is cut by character.
    """
    for head in _ellipsis_heads(text, ellipsis):
        if fits(head):
            return head
    return ellipsis


def _ellipsis_heads(text, ellipsis="…"):
    """
    Every cut of `text` that ellipsize_to_fit tries, longest first: word and
    Han or kana breaks, then any character. Each ends with `ellipsis`.
    """
    breaks = [
        i for i in range(len(text) - 1, 0, -1)
        if text[i].isspace() or _UNSPACED_SCRIPT.match(text[i - 1]) or _UNSPACED_SCRIPT.match(text[i])
    ]
    for cuts in (breaks, range(len(text) - 1, 0, -1)):
        for i in cuts:
            head = _drop_unclosed_bracket(_strip_cut_tail(text[:i]))
            if head:
                yield head + ellipsis


def _fit_line_text(draw, font_path, text, max_width, start_size, min_size):
    """
    Shrink `text` from `start_size` down to `min_size` so its ink width stays
    within `max_width`, truncating with an ellipsis only if `min_size` still
    overflows.
    """
    normalized = normalize_text(text)
    if not normalized:
        return _font(font_path, int(round(start_size))), ""
    size = int(round(start_size))
    floor = max(8, int(round(min_size)))
    while size > floor:
        font = _font(font_path, size)
        if _text_w(draw, font, normalized) <= max_width:
            return font, normalized
        size -= 1
    font = _font(font_path, floor)
    if _text_w(draw, font, normalized) <= max_width:
        return font, normalized
    return font, ellipsize_to_fit(normalized, lambda s: _text_w(draw, font, s) <= max_width)


_FALLBACK_FONTS = (
    # Bold Hangul faces, in preference order. First existing face wins.
    "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    # macOS ships a Korean font at a stable path.
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
)

# Bold faces tried in order for each codepoint absent from the primary font's
# cmap: Latin faces for Latin-1 Supplement and Latin Extended-A, then CJK faces
# for Hanja, kanji, and kana. WSL reaches the Windows faces through /mnt/c.
_GLYPH_FALLBACK_FONTS = (
    # The bundled face first, so a glyph it has looks the same on every machine.
    (str(config.BUNDLED_FONT_BOLD), None),
    ("C:/Windows/Fonts/segoeuib.ttf", None),
    ("C:/Windows/Fonts/arialbd.ttf", None),
    ("/usr/share/fonts/truetype/ubuntu/UbuntuSans[wdth,wght].ttf", "SemiBold"),
    ("/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf", None),
    ("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", None),
    ("/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf", None),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", None),
    ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", None),
    ("/Library/Fonts/Arial Bold.ttf", None),
    ("C:/Windows/Fonts/malgunbd.ttf", None),
    ("/mnt/c/Windows/Fonts/malgunbd.ttf", None),
    ("C:/Windows/Fonts/YuGothB.ttc", None),
    ("/mnt/c/Windows/Fonts/YuGothB.ttc", None),
    ("C:/Windows/Fonts/msyhbd.ttc", None),
    ("/mnt/c/Windows/Fonts/msyhbd.ttc", None),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", None),
)


@lru_cache(maxsize=None)
def _resolve_font_path(path):
    """
    Prefer the configured face (a relative path is read from the repo root
    first, so a bundled face loads the same from any working folder), then an
    installed bold Hangul face, then the bundled bold Hangul face. Cache the
    result for each configured path.
    """
    if path and not os.path.isabs(path):
        bundled_face = config.REPO_ROOT / path
        if bundled_face.is_file():
            return str(bundled_face)
    if os.path.exists(path):
        return path
    for candidate in _FALLBACK_FONTS:
        if os.path.exists(candidate):
            return candidate
    bundled = config.BUNDLED_FONT_BOLD
    return str(bundled) if os.path.exists(bundled) else path


@lru_cache(maxsize=None)
def _font(path, size):
    return ImageFont.truetype(_resolve_font_path(path), size)


@lru_cache(maxsize=None)
def _font_cmap(path, face_index=0):
    """Return the set of Unicode codepoints mapped to non-zero glyphs in a TTF/TTC file."""
    if not path or not isinstance(path, (str, bytes, os.PathLike)):
        return None
    try:
        with open(path, "rb") as handle:
            data = handle.read()
    except OSError:
        return None
    if len(data) < 12:
        return None
    if data[:4] == b"ttcf":
        num_fonts = struct.unpack(">I", data[8:12])[0]
        if face_index < 0 or face_index >= num_fonts:
            return None
        offset = struct.unpack(">I", data[12 + face_index * 4:16 + face_index * 4])[0]
    else:
        offset = 0
    if offset + 12 > len(data):
        return None
    num_tables = struct.unpack(">H", data[offset + 4:offset + 6])[0]
    cmap_off = None
    for i in range(num_tables):
        rec = offset + 12 + i * 16
        if rec + 16 > len(data):
            break
        if data[rec:rec + 4] == b"cmap":
            cmap_off = struct.unpack(">I", data[rec + 8:rec + 12])[0]
            break
    if cmap_off is None or cmap_off + 4 > len(data):
        return None
    num_sub = struct.unpack(">H", data[cmap_off + 2:cmap_off + 4])[0]
    codepoints = set()
    for i in range(num_sub):
        rec = cmap_off + 4 + i * 8
        if rec + 8 > len(data):
            break
        pid, _, sub_off = struct.unpack(">HHI", data[rec:rec + 8])
        if pid not in (0, 3):
            continue
        p = cmap_off + sub_off
        if p + 2 > len(data):
            continue
        fmt = struct.unpack(">H", data[p:p + 2])[0]
        if fmt == 4 and p + 14 <= len(data):
            seg_count = struct.unpack(">H", data[p + 6:p + 8])[0] // 2
            end_off = p + 14
            start_off = end_off + 2 * seg_count + 2
            delta_off = start_off + 2 * seg_count
            ro_off = delta_off + 2 * seg_count
            if ro_off + 2 * seg_count > len(data):
                continue
            end_codes = struct.unpack(f">{seg_count}H", data[end_off:end_off + 2 * seg_count])
            start_codes = struct.unpack(f">{seg_count}H", data[start_off:start_off + 2 * seg_count])
            id_deltas = struct.unpack(f">{seg_count}h", data[delta_off:delta_off + 2 * seg_count])
            id_ros = struct.unpack(f">{seg_count}H", data[ro_off:ro_off + 2 * seg_count])
            for idx in range(seg_count):
                sc, ec, delta, ro = start_codes[idx], end_codes[idx], id_deltas[idx], id_ros[idx]
                if sc == 0xFFFF:
                    continue
                for cp in range(sc, ec + 1):
                    if ro == 0:
                        gid = (cp + delta) & 0xFFFF
                    else:
                        gpos = ro_off + idx * 2 + ro + (cp - sc) * 2
                        if gpos + 2 > len(data):
                            continue
                        gid = struct.unpack(">H", data[gpos:gpos + 2])[0]
                        if gid != 0:
                            gid = (gid + delta) & 0xFFFF
                    if gid != 0:
                        codepoints.add(cp)
        elif fmt == 12 and p + 16 <= len(data):
            n_groups = struct.unpack(">I", data[p + 12:p + 16])[0]
            for g in range(n_groups):
                gp = p + 16 + g * 12
                if gp + 12 > len(data):
                    break
                sc, ec, sg = struct.unpack(">III", data[gp:gp + 12])
                for cp in range(sc, ec + 1):
                    if sg + (cp - sc) != 0:
                        codepoints.add(cp)
    return frozenset(codepoints)


def _load_variation_font(path, size, variation, layout_engine=None):
    kwargs = {"layout_engine": layout_engine} if layout_engine is not None else {}
    font = ImageFont.truetype(path, max(1, int(round(size))), **kwargs)
    if variation:
        for name in (variation, "Bold"):
            try:
                font.set_variation_by_name(name)
                break
            except (OSError, ValueError):
                continue
    return font


@lru_cache(maxsize=None)
def _installed_glyph_fallbacks():
    return tuple((path, variation) for path, variation in _GLYPH_FALLBACK_FONTS if os.path.exists(path))


@lru_cache(maxsize=None)
def _cap_height_ratio(primary_path, primary_index, fallback_path, variation):
    ref_size = 100
    primary = ImageFont.truetype(primary_path, ref_size, index=primary_index)
    fallback = _load_variation_font(fallback_path, ref_size, variation)
    dummy = ImageDraw.Draw(Image.new("L", (1, 1), 0))
    pb = dummy.textbbox((0, 0), "H", font=primary, anchor="ls")
    fb = dummy.textbbox((0, 0), "H", font=fallback, anchor="ls")
    p_h = pb[3] - pb[1]
    f_h = fb[3] - fb[1]
    if p_h > 0 and f_h > 0:
        return p_h / f_h
    return 1.0


@lru_cache(maxsize=None)
def _cached_fallback_font(primary_path, primary_index, primary_size, layout_engine, fb_path, variation):
    ratio = _cap_height_ratio(primary_path, primary_index, fb_path, variation)
    matched_size = max(1, int(round(primary_size * ratio)))
    return _load_variation_font(fb_path, matched_size, variation, layout_engine=layout_engine)


def _fallback_font_for(font, codepoint):
    """Return the first installed fallback face that maps `codepoint`, sized to match `font`."""
    path = getattr(font, "path", None)
    size = getattr(font, "size", None)
    if not path or not size:
        return None
    for fb_path, variation in _installed_glyph_fallbacks():
        if fb_path == str(path):
            continue
        fb_cmap = _font_cmap(fb_path)
        if fb_cmap is not None and codepoint in fb_cmap:
            return _cached_fallback_font(
                str(path), int(getattr(font, "index", 0)), float(size),
                getattr(font, "layout_engine", None), fb_path, variation,
            )
    return None


_reported_missing_glyphs = set()


def _report_missing_glyphs(text, missing):
    """Print each codepoint no installed font has once per process, with the first text it appeared in."""
    new = [ch for ch in missing if ch not in _reported_missing_glyphs]
    if not new:
        return
    _reported_missing_glyphs.update(new)
    codes = ", ".join(f"{ch} U+{ord(ch):04X}" for ch in new)
    print(f"[font] No installed font has {codes}: blank in {text!r}", file=sys.stderr)


# Barlow Condensed Black's '#' has pinched crossbars that read like '//' at mobile size;
# substitute bundled Pretendard ExtraBold scaled to Barlow's cap height.
_FONT_GLYPH_OVERRIDES = {
    "barlowcondensed-black.ttf": {
        ord("#"): str(config.ASSETS_DIR / "fonts" / "Pretendard-ExtraBold.otf"),
    },
}


def _override_font_for(font, codepoint):
    path = getattr(font, "path", None)
    size = getattr(font, "size", None)
    if not path or not size:
        return None
    overrides = _FONT_GLYPH_OVERRIDES.get(os.path.basename(str(path)).lower())
    if not overrides or codepoint not in overrides:
        return None
    fb_path = overrides[codepoint]
    if not os.path.exists(fb_path):
        return None
    return _cached_fallback_font(
        str(path), int(getattr(font, "index", 0)), float(size),
        getattr(font, "layout_engine", None), fb_path, None,
    )


def _split_font_runs(text, font):
    """Split `text` into contiguous runs, each drawn with `font` or the fallback face that has its glyphs."""
    if not text:
        return []
    path = getattr(font, "path", None)
    index = getattr(font, "index", 0)
    cmap = _font_cmap(str(path), int(index)) if path else None
    overrides = _FONT_GLYPH_OVERRIDES.get(os.path.basename(str(path)).lower()) if path else None
    has_override = bool(overrides and any(ord(ch) in overrides for ch in text))
    if not has_override and (cmap is None or all(ord(ch) in cmap for ch in text)):
        return [(text, font)]
    runs = []
    missing = []
    cur_font = None
    buf = []
    for ch in text:
        cp = ord(ch)
        chosen = _override_font_for(font, cp) if has_override else None
        if chosen is None:
            chosen = font if (cmap is None or cp in cmap) else _fallback_font_for(font, cp)
        if chosen is None:
            chosen = font
            if not ch.isspace() and ch not in missing:
                missing.append(ch)
        if chosen is not cur_font:
            if buf:
                runs.append(("".join(buf), cur_font))
                buf = []
            cur_font = chosen
        buf.append(ch)
    if buf:
        runs.append(("".join(buf), cur_font))
    if missing:
        _report_missing_glyphs(text, "".join(missing))
    return runs


def _rail_colors(section_cfg):
    """Top and bottom rail colors of a bar or header section."""
    top = section_cfg.get("rail_color", [244, 241, 234])
    return top, section_cfg.get("rail_bottom_color", top)


def _rank_font_path(style):
    """The face for the big rank numerals, or `font_bold` when the style names none."""
    return style.get("font_rank") or style["font_bold"]


def _rgb(c):
    return tuple(c[:3])


def _rgba(c, alpha=255):
    return (*c[:3], alpha)


def _text_bbox(draw, font, text):
    """Ink bounding box `(l, t, r, b)` for `text` drawn at `(0, 0)` with fallback runs."""
    # Normalize text before layout so decomposed marks, styled compatibility
    # letters, and invisible selectors resolve to glyphs supported by the font.
    text = normalize_text(text)
    if not text:
        return 0, 0, 0, 0
    runs = _split_font_runs(text, font)
    if len(runs) == 1 and runs[0][1] is font:
        l, t, r, b = draw.textbbox((0, 0), text, font=font)
        return int(l), int(t), int(r), int(b)
    baseline_y = font.getmetrics()[0]
    cursor_x = 0.0
    min_l = min_t = None
    max_r = max_b = None
    for run_text, run_font in runs:
        rl, rt, rr, rb = draw.textbbox((cursor_x, baseline_y), run_text, font=run_font, anchor="ls")
        if rr > rl or rb > rt:
            min_l = rl if min_l is None else min(min_l, rl)
            min_t = rt if min_t is None else min(min_t, rt)
            max_r = rr if max_r is None else max(max_r, rr)
            max_b = rb if max_b is None else max(max_b, rb)
        cursor_x += draw.textlength(run_text, font=run_font)
    if min_l is None:
        return 0, 0, int(round(cursor_x)), 0
    return int(math.floor(min_l)), int(math.floor(min_t)), int(math.ceil(max_r)), int(math.ceil(max_b))


def _draw_at_origin(draw, x, y, text, font, fill):
    """Draw `text` at Pillow's default `(x, y)` origin using baseline-aligned fallback runs."""
    text = normalize_text(text)
    if not text:
        return
    runs = _split_font_runs(text, font)
    if len(runs) == 1 and runs[0][1] is font:
        draw.text((x, y), text, font=font, fill=fill)
        return
    baseline_y = y + font.getmetrics()[0]
    cursor_x = float(x)
    for run_text, run_font in runs:
        draw.text((cursor_x, baseline_y), run_text, font=run_font, fill=fill, anchor="ls")
        cursor_x += draw.textlength(run_text, font=run_font)


def _measure(draw, font, text):
    """Ink bounding box offsets/size for `text` as if drawn at (0, 0)."""
    l, t, r, b = _text_bbox(draw, font, text)
    return l, t, r - l, b - t


def _draw_text(draw, x, y, text, font, fill):
    """Draw `text` so its ink top-left lands exactly at (x, y). Returns (w, h)."""
    text = normalize_text(text)
    l, t, w, h = _measure(draw, font, text)
    _draw_at_origin(draw, x - l, y - t, text, font, fill)
    return w, h


def _text_w(draw, font, text):
    return _measure(draw, font, text)[2]


def _cap_center_y(draw, font, center_y, ref_text="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"):
    """Return draw y (for top-left text drawing) centering fixed cap-height ink on `center_y`."""
    _, ref_t, _, ref_h = _measure(draw, font, ref_text)
    return center_y - ref_h / 2.0 - ref_t


def _draw_fixed_centered_text(draw, x, center_y, text, font, fill, *, ref_text="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"):
    """Draw `text` with left ink at `x` and vertical position locked to `font`'s cap center."""
    text = normalize_text(text)
    l, _, w, _ = _measure(draw, font, text)
    y = _cap_center_y(draw, font, center_y, ref_text=ref_text)
    _draw_at_origin(draw, x - l, y, text, font, fill)
    return w


def _fixed_rank_panel_metrics(draw, font_path, r_cfg, rc_cfg, d_cfg, rank_font_path=None):
    """Return fixed horizontal metrics for the ranked bar left scoreboard grid."""
    rank_font = _font(rank_font_path or font_path, r_cfg["fontsize"])
    max_rank_w = max(_text_w(draw, rank_font, f"{dig * 3}") for dig in "0123456789")
    max_rc_w = max(
        58,
        *(
            _render_rank_change_mark(font_path, rc_cfg, "up", f"{dig * 2}", scale=1).width
            for dig in "0123456789"
        ),
    )
    return max_rank_w, max_rc_w


def _fixed_stat_value_width(draw, font, key):
    """Return fixed tabular value column width for bounded Row 2 stats so labels never jump."""
    if key == "released":
        return max(_text_w(draw, font, f"{d * 4}.{d * 2}.{d * 2}") for d in "0123456789")
    if key == "debut":
        return max(draw.textlength(f"{d * 4}", font=font) for d in "0123456789")
    if key == "songs":
        return max(draw.textlength(f"{d * 3}", font=font) for d in "0123456789")
    if key in ("peak", "months"):
        return max(_text_w(draw, font, f"{d * 3}") for d in "0123456789")
    return 0


def _baseline_advance(draw, font, text):
    """Return horizontal advance of `text` drawn with `_draw_baseline`."""
    text = normalize_text(text)
    if not text:
        return 0.0
    runs = _split_font_runs(text, font)
    if len(runs) == 1 and runs[0][1] is font:
        return float(draw.textlength(text, font=font))
    return float(sum(draw.textlength(run_text, font=run_font) for run_text, run_font in runs))


def _baseline_right_extent(draw, font, text):
    """Return rightmost horizontal extent of `text` drawn with `anchor="ls"`."""
    text = normalize_text(text)
    if not text:
        return 0.0
    runs = _split_font_runs(text, font)
    if len(runs) == 1 and runs[0][1] is font:
        adv = draw.textlength(text, font=font)
        ink_r = draw.textbbox((0, 0), text, font=font, anchor="ls")[2]
        return max(float(adv), float(ink_r))
    cursor_x = 0.0
    max_r = 0.0
    for run_text, run_font in runs:
        ink_r = draw.textbbox((cursor_x, 0), run_text, font=run_font, anchor="ls")[2]
        cursor_x += draw.textlength(run_text, font=run_font)
        max_r = max(max_r, cursor_x, float(ink_r))
    return max_r


def _fixed_stat_row_layout(draw, font_path, st_cfg, stat_items, max_width, *, ranked=True):
    """
    Return fixed `(fontsize, group_gap, value_gap)` for landscape Row 2 so
    tabular stat columns and worst-case views + delta fit within `max_width`
    consistently across songs.
    """
    base_fs = int(st_cfg["fontsize"])
    base_gg = float(st_cfg["group_gap"])
    base_vg = float(st_cfg["value_gap"])
    min_fs = max(14, int(round(base_fs * 0.55)))

    def _ref_row_width(fs, gg, vg):
        font = _font(font_path, fs)
        total = 0.0
        for idx, item in enumerate(stat_items):
            key = item["key"]
            total += _baseline_advance(draw, font, item["label"]) + vg
            if key == "views" and ranked:
                total += max(
                    _baseline_right_extent(draw, font, f"{d},{d * 3},{d * 3},{d * 3} (+{d * 3},{d * 3},{d * 3})")
                    for d in "0123456789"
                )
            else:
                total += _fixed_stat_value_width(draw, font, key)
            if idx < len(stat_items) - 1:
                total += gg
        return total

    min_gg = min(base_gg, max(16.0, base_gg * 0.6))
    for gg_step in range(int(round(base_gg)), int(round(min_gg)) - 1, -2):
        gg = float(gg_step)
        if _ref_row_width(base_fs, gg, base_vg) <= max_width:
            return base_fs, gg, base_vg

    for fs in range(base_fs - 1, min_fs - 1, -1):
        scale = fs / base_fs
        gg = min_gg * scale
        vg = base_vg * scale
        if _ref_row_width(fs, gg, vg) <= max_width:
            return fs, gg, vg
    scale = min_fs / base_fs
    return min_fs, min_gg * scale, base_vg * scale


def _draw_baseline(draw, x, baseline_y, text, font, fill):
    """
    Draw `text` with its left edge at x and its baseline at baseline_y, then
    return its advance width. Used for runs of mixed-size text that need to
    read as one line (title + "by" + artist) - centering each piece on its
    own ink bbox instead would drift them apart, since bbox height depends
    on the specific string (a bare-caps title has no descender; "by" does),
    so same-sized text ends up sitting at visibly different heights.
    """
    text = normalize_text(text)
    if not text:
        return 0.0
    runs = _split_font_runs(text, font)
    if len(runs) == 1 and runs[0][1] is font:
        draw.text((x, baseline_y), text, font=font, fill=fill, anchor="ls")
        return draw.textlength(text, font=font)
    cursor_x = float(x)
    for run_text, run_font in runs:
        draw.text((cursor_x, baseline_y), run_text, font=run_font, fill=fill, anchor="ls")
        cursor_x += draw.textlength(run_text, font=run_font)
    return cursor_x - float(x)


def _valpha_ramp(width, height, max_alpha):
    """
    A width x height 8-bit mask ramping 0 -> max_alpha top to bottom, each
    row a single flat value. Built one pixel wide and stretched with NEAREST
    (exact replication, no resampling, since only the width changes), rather
    than materialising a width*height Python list to putdata() - at 1920px
    wide that list alone costs ~45ms per overlay for an identical result.
    """
    column = Image.new("L", (1, max(height, 1)))
    column.putdata([int(max_alpha * (y / max(height - 1, 1))) for y in range(height)])
    return column.resize((max(width, 1), max(height, 1)), Image.NEAREST)


def _halpha_ramp(width, height, max_alpha, min_alpha):
    """
    A width x height 8-bit mask ramping max_alpha -> min_alpha left to
    right, each column a single flat value - the horizontal counterpart to
    _valpha_ramp, built one pixel tall and stretched with NEAREST for the
    same reason (only the height changes, so no resampling needed).
    """
    row = Image.new("L", (max(width, 1), 1))
    row.putdata([
        int(max_alpha + (min_alpha - max_alpha) * (x / max(width - 1, 1)))
        for x in range(width)
    ])
    return row.resize((max(width, 1), max(height, 1)), Image.NEAREST)


def _char_fonts(text, font):
    runs = _split_font_runs(text, font)
    return [(ch, run_font) for run_text, run_font in runs for ch in run_text]


def _measure_tracked(draw, font, text, tracking=0):
    text = normalize_text(text)
    _, _, w, h = _measure(draw, font, text)
    if tracking == 0 or len(text) <= 1:
        return w, h
    char_fonts = _char_fonts(text, font)
    advances = [draw.textlength(ch, font=ch_font) for ch, ch_font in char_fonts]
    l_first = _measure(draw, font, text[0])[0]
    l_last, _, w_last, _ = _measure(draw, font, text[-1])
    total_w = sum(advances[:-1]) + tracking * (len(text) - 1) + l_last + w_last - l_first
    return total_w, h


def _draw_tracked_centered(draw, cx, y, text, font, fill, tracking=0):
    text = normalize_text(text)
    if tracking == 0 or len(text) <= 1:
        l, t, w, h = _measure(draw, font, text)
        _draw_at_origin(draw, cx - w / 2 - l, y - t, text, font, fill)
        return w, h
    _, t_all, _, h_all = _measure(draw, font, text)
    char_fonts = _char_fonts(text, font)
    advances = [draw.textlength(ch, font=ch_font) for ch, ch_font in char_fonts]
    l_first = _measure(draw, font, text[0])[0]
    l_last, _, w_last, _ = _measure(draw, font, text[-1])
    total_w = sum(advances[:-1]) + tracking * (len(text) - 1) + l_last + w_last - l_first
    x_cursor = cx - total_w / 2 - l_first
    ty = y - t_all
    all_primary = all(ch_font is font for _, ch_font in char_fonts)
    baseline_y = ty + font.getmetrics()[0]
    for (ch, ch_font), adv in zip(char_fonts, advances):
        if all_primary:
            draw.text((x_cursor, ty), ch, font=font, fill=fill)
        else:
            draw.text((x_cursor, baseline_y), ch, font=ch_font, fill=fill, anchor="ls")
        x_cursor += adv + tracking
    return total_w, h_all


def _fit_tracked_font(draw, font_path, text, max_width, start_size, min_size, tracking=0):
    size = int(round(start_size))
    min_size = int(round(min_size))
    while size > min_size:
        font = _font(font_path, size)
        if _measure_tracked(draw, font, text, tracking=tracking)[0] <= max_width:
            return font
        size -= 2
    return _font(font_path, min_size)


def _mix_rgb(c1, c2, t):
    return tuple(int(round(a + (b - a) * t)) for a, b in zip(c1, c2))


def _circle_ring_mask(size, cx, cy, r_out, r_in):
    outer = Image.new("L", size, 0)
    ImageDraw.Draw(outer).ellipse([cx - r_out, cy - r_out, cx + r_out, cy + r_out], fill=255)
    inner = Image.new("L", size, 0)
    ImageDraw.Draw(inner).ellipse([cx - r_in, cy - r_in, cx + r_in, cy + r_in], fill=255)
    return ImageChops.subtract(outer, inner)


def _arc_band_pts(cx, cy, r_out, r_in, start_deg, end_deg):
    steps = max(24, int(abs(end_deg - start_deg) * 1.5))
    pts = []
    for i in range(steps + 1):
        a = math.radians(start_deg + (end_deg - start_deg) * (i / steps))
        pts.append((cx + r_out * math.cos(a), cy + r_out * math.sin(a)))
    for i in range(steps, -1, -1):
        a = math.radians(start_deg + (end_deg - start_deg) * (i / steps))
        pts.append((cx + r_in * math.cos(a), cy + r_in * math.sin(a)))
    return pts


def _draw_arc_band(img, cx, cy, r_out, r_in, start_deg, end_deg, fill_rgba):
    pts = _arc_band_pts(cx, cy, r_out, r_in, start_deg, end_deg)
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).polygon(pts, fill=fill_rgba)
    img.alpha_composite(layer, (0, 0))


def _parse_rank_change(rank_change):
    """Map a rank-change label to a mark; anything without an up or down arrow is the flat steady bar."""
    head = (rank_change or "")[:1]
    if head == "↑":
        return "up", rank_change[1:].strip()
    if head == "↓":
        return "down", rank_change[1:].strip()
    return "same", ""


def _render_rank_change_mark(font_path, rc_cfg, direction, amount, scale=4):
    """Draw the stacked unboxed rank-change chevron and amount (or steady bar) with 4x supersampling."""
    color_key = {"up": "color_up", "down": "color_down", "same": "color_same"}[direction]
    color_rgb = _rgb(rc_cfg[color_key])

    if direction == "same":
        w, h = 28, 6
        box_w, box_h = w + 8, h + 12
        hi = Image.new("RGBA", (box_w * scale, box_h * scale), (0, 0, 0, 0))
        d = ImageDraw.Draw(hi)
        x0 = 4 * scale
        y0 = ((box_h - h) // 2) * scale
        d.rectangle([x0, y0 + 2 * scale, x0 + w * scale, y0 + (h + 2) * scale], fill=(0, 0, 0, 170))
        d.rectangle([x0, y0, x0 + w * scale, y0 + h * scale], fill=(*color_rgb, 255))
        return hi.resize((box_w, box_h), Image.Resampling.BOX)

    fsize = int(rc_cfg.get("fontsize", 35)) + 3
    cw_c, ch_c, thick = 26.0, 14.0, 5.2
    gap_y = 9
    l = t = nw = nh = 0
    f_hi = None
    if amount:
        amount = normalize_text(amount)
        f_hi = _font(font_path, fsize * scale)
        tmp = Image.new("RGBA", (1, 1))
        l, t, nw, nh = _measure(ImageDraw.Draw(tmp), f_hi, amount)

    pad = 6 * scale
    box_w = max(int(cw_c * scale), nw) + 2 * pad
    box_h = int(ch_c * scale) + (int(gap_y * scale) + nh if amount else 0) + 2 * pad + 3 * scale
    hi = Image.new("RGBA", (box_w, box_h), (0, 0, 0, 0))
    d = ImageDraw.Draw(hi)
    cx = box_w / 2.0

    def _draw_chev(top_y, pointing_up, fill):
        hw = (cw_c / 2.0) * scale
        hh = ch_c * scale
        tk = thick * scale
        if pointing_up:
            pts = [
                (cx, top_y),
                (cx + hw, top_y + hh),
                (cx + hw - tk, top_y + hh),
                (cx, top_y + tk * 1.15),
                (cx - hw + tk, top_y + hh),
                (cx - hw, top_y + hh),
            ]
        else:
            pts = [
                (cx, top_y + hh),
                (cx + hw, top_y),
                (cx + hw - tk, top_y),
                (cx, top_y + hh - tk * 1.15),
                (cx - hw + tk, top_y),
                (cx - hw, top_y),
            ]
        d.polygon(pts, fill=fill)

    so = 3 * scale
    if direction == "up":
        chev_y = pad
        _draw_chev(chev_y + so, True, (0, 0, 0, 185))
        _draw_chev(chev_y, True, (*color_rgb, 255))
        if amount:
            num_y = pad + int((ch_c + gap_y) * scale)
            nx = cx - nw / 2.0 - l
            _draw_at_origin(d, nx, num_y - t + so, amount, f_hi, (0, 0, 0, 195))
            _draw_at_origin(d, nx, num_y - t, amount, f_hi, (*color_rgb, 255))
    else:
        if amount:
            num_y = pad
            chev_y = pad + nh + int(gap_y * scale)
            nx = cx - nw / 2.0 - l
            _draw_at_origin(d, nx, num_y - t + so, amount, f_hi, (0, 0, 0, 195))
            _draw_at_origin(d, nx, num_y - t, amount, f_hi, (*color_rgb, 255))
        else:
            chev_y = pad
        _draw_chev(chev_y + so, False, (0, 0, 0, 185))
        _draw_chev(chev_y, False, (*color_rgb, 255))

    return hi.resize((max(1, round(box_w / scale)), max(1, round(box_h / scale))), Image.Resampling.BOX)


def _ease_out_quad(t):
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 2


def _ease_in_quad(t):
    t = max(0.0, min(1.0, t))
    return t ** 2


def _ease_out_cubic(t):
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def _ease_in_cubic(t):
    t = max(0.0, min(1.0, t))
    return t ** 3


def _ease_out_back(t, s=0.95):
    t = max(0.0, min(1.0, t))
    u = t - 1.0
    return 1.0 + (s + 1.0) * (u ** 3) + s * (u ** 2)


def _apply_shadow_in_box(layer_rgba, offset=(0, 3), blur=5, alpha_scale=0.30):
    """Composite a subtle grounding drop shadow inside the layer's own bounds."""
    sh_alpha = layer_rgba.split()[3].point(lambda a: int(a * alpha_scale))
    shadow = Image.new("RGBA", layer_rgba.size, (0, 0, 0, 0))
    sh_patch = Image.new("RGBA", layer_rgba.size, (0, 0, 0, 255))
    sh_patch.putalpha(sh_alpha)
    shadow.paste(sh_patch, offset)
    shadow = shadow.filter(ImageFilter.GaussianBlur(blur))
    shadow.alpha_composite(layer_rgba, (0, 0))
    return shadow


def _draw_badge_arcs(hi, cx, cy, u, color_rgb, ring_rgb, ring_alpha, *,
                     spin_cw=0.0, spin_ccw=0.0, arc_scale=1.0, arc_alpha=1.0,
                     arc_span_mult=1.0, beat=0.0):
    """Draw the two detached floating orbital arc rings on non-colliding concentric tracks."""
    if arc_alpha <= 0.01:
        return
    a_w = int(round(ring_alpha * arc_alpha))
    a_c = int(round(255 * arc_alpha))
    # Outer orbits expand farther than the bouncing core disc on beats and
    # volume swells for layered flat-graphic parallax.
    pulse_w = 13.0 * beat
    pulse_c = 8.0 * beat

    # Orbital rings occupy disjoint tracks on a fresh transparent buffer, so
    # they draw directly onto hi.
    draw = ImageDraw.Draw(hi)
    ro_w = (105.5 * arc_scale + pulse_w) * u
    ri_w = (99.0 * arc_scale + pulse_w) * u
    span_w = (88.0 + 7.5 * beat) * arc_span_mult
    for base_ang in (190.0, 10.0):
        s0 = base_ang + spin_cw
        draw.polygon(_arc_band_pts(cx, cy, ro_w, ri_w, s0, s0 + span_w), fill=(*ring_rgb, a_w))
        if arc_span_mult > 0.5:
            draw.polygon(
                _arc_band_pts(cx, cy, ro_w, ri_w, s0 + span_w + 7.0, s0 + span_w + 13.0),
                fill=(*ring_rgb, int(a_w * 0.78)),
            )

    ro_c = (96.2 * arc_scale + pulse_c) * u
    ri_c = (92.0 * arc_scale + pulse_c) * u
    span_c = 70.0 * arc_span_mult
    for base_ang in (298.0, 118.0):
        s0 = base_ang + spin_ccw
        draw.polygon(_arc_band_pts(cx, cy, ro_c, ri_c, s0, s0 + span_c), fill=(*color_rgb, a_c))
        if arc_span_mult > 0.5:
            draw.polygon(
                _arc_band_pts(cx, cy, ro_c, ri_c, s0 - 11.0, s0 - 6.0),
                fill=(*color_rgb, int(a_c * 0.85)),
            )


def _draw_badge_core(hi, cx, cy, u, font_path, bg_cfg, bt_cfg, *,
                     core_scale=1.0, content_scale=1.0, core_alpha=1.0, inner_alpha=1.0,
                     text1_alpha=1.0, text2_alpha=1.0, text1_dy=0.0, text2_dy=0.0):
    """Draw the two-tone flat core disc, framing bars, and two-tier typography."""
    sz = hi.size
    color_rgb = _rgb(bt_cfg["color"])
    deep_rgb = _mix_rgb(color_rgb, (10, 12, 22), 0.30)
    ring_rgb = _rgb(bg_cfg["ring_color"])
    text_rgb = _rgb(bg_cfg["text_color"])

    if core_scale > 0.02 and core_alpha > 0.01:
        core_layer = Image.new("RGBA", sz, (0, 0, 0, 0))
        cd = ImageDraw.Draw(core_layer)
        r_bezel = 88.0 * core_scale * u
        r_core = 81.5 * core_scale * u
        ca = int(round(255 * core_alpha))
        cd.ellipse([cx - r_bezel, cy - r_bezel, cx + r_bezel, cy + r_bezel], fill=(*deep_rgb, ca))
        cd.ellipse([cx - r_core, cy - r_core, cx + r_core, cy + r_core], fill=(*color_rgb, ca))

        sep = _circle_ring_mask(sz, cx, cy, r_core + 1.8 * core_scale * u, r_core)
        sep_layer = Image.new("RGBA", sz, (*ring_rgb, 255))
        sep_layer.putalpha(ImageChops.multiply(sep, Image.new("L", sz, int(round(220 * core_alpha)))))
        core_layer.alpha_composite(sep_layer, (0, 0))
        hi.alpha_composite(core_layer, (0, 0))

    uc = u * content_scale
    if inner_alpha > 0.01:
        span_in = 96.0 * inner_alpha
        ia = int(round(135 * inner_alpha))
        _draw_arc_band(hi, cx, cy, 72.0 * uc, 70.2 * uc, 270.0 - span_in / 2, 270.0 + span_in / 2, (*ring_rgb, ia))
        _draw_arc_band(hi, cx, cy, 72.0 * uc, 70.2 * uc, 90.0 - span_in / 2, 90.0 + span_in / 2, (*ring_rgb, ia))
        bar_hw = 12.0 * inner_alpha * uc
        bd = ImageDraw.Draw(hi)
        bd.rectangle([cx - bar_hw, cy - 56 * uc, cx + bar_hw, cy - 53 * uc], fill=(*ring_rgb, int(225 * inner_alpha)))
        bd.rectangle([cx - bar_hw, cy + 53 * uc, cx + bar_hw, cy + 56 * uc], fill=(*ring_rgb, int(170 * inner_alpha)))

    if text1_alpha <= 0.01 and text2_alpha <= 0.01:
        return

    l1 = bt_cfg["line1"]
    l2 = bt_cfg["line2"]
    tr1 = (2.5 if len(l1) <= 2 else 3.5) * uc
    tr2 = 1.0 * uc
    td = ImageDraw.Draw(hi)
    f1 = _fit_tracked_font(
        td, font_path, l1, 112 * uc,
        bg_cfg["kicker_fontsize"] * uc, bg_cfg["kicker_min_fontsize"] * uc, tracking=tr1,
    )
    f2 = _fit_tracked_font(
        td, font_path, l2, 124 * uc,
        bg_cfg["fontsize"] * uc, bg_cfg["min_fontsize"] * uc, tracking=tr2,
    )
    _, h1 = _measure_tracked(td, f1, l1, tracking=tr1)
    _, h2 = _measure_tracked(td, f2, l2, tracking=tr2)
    gap = bg_cfg["line_gap"] * uc
    total_h = h1 + gap + h2
    y1 = cy - total_h / 2 - 1 * uc
    y2 = y1 + h1 + gap

    if text1_alpha > 0.01:
        t1_layer = Image.new("RGBA", sz, (0, 0, 0, 0))
        _draw_tracked_centered(
            ImageDraw.Draw(t1_layer), cx, y1 + text1_dy * uc, l1, f1,
            (*text_rgb, int(round(235 * text1_alpha))), tracking=tr1,
        )
        hi.alpha_composite(t1_layer, (0, 0))
    if text2_alpha > 0.01:
        t2_layer = Image.new("RGBA", sz, (0, 0, 0, 0))
        _draw_tracked_centered(
            ImageDraw.Draw(t2_layer), cx, y2 + text2_dy * uc, l2, f2,
            (*text_rgb, int(round(255 * text2_alpha))), tracking=tr2,
        )
        hi.alpha_composite(t2_layer, (0, 0))


def _badge_box_size(bg_cfg):
    return max(64, int(round(306 * (bg_cfg["diameter"] / 206.0))))


def badge_geometry(style):
    """Return (box_size, bx, by) for placing the detached badge box on the canvas."""
    cw = style.get("canvas", {}).get("width", 1920)
    ch = style.get("canvas", {}).get("height", 1080)
    bar = style["bar"]
    bg = style["badge"]
    bar_bottom = ch - bar.get("bottom_margin", 0)
    bar_top = bar_bottom - bar["solid_height"]
    center_y = (bar_top + bar_bottom) / 2 + bg.get("center_y_offset", 0)
    center_x = cw - bg["margin_right"] - bg["diameter"] // 2
    box = _badge_box_size(bg)
    return box, int(round(center_x - box / 2)), int(round(center_y - box / 2))


def _render_badge(font_path, bg_cfg, bt_cfg, scale=4):
    """Draw the settled flat circular dual-arc badge with 4x supersampling."""
    box = _badge_box_size(bg_cfg)
    sz = (box * scale, box * scale)
    hi = Image.new("RGBA", sz, (0, 0, 0, 0))
    cx = cy = (box * scale) / 2
    u = (bg_cfg["diameter"] / 206.0) * scale

    _draw_badge_arcs(
        hi, cx, cy, u, _rgb(bt_cfg["color"]), _rgb(bg_cfg["ring_color"]), bg_cfg["ring_alpha"],
    )
    _draw_badge_core(hi, cx, cy, u, font_path, bg_cfg, bt_cfg)

    down = hi.resize((box, box), Image.Resampling.BOX)
    return _apply_shadow_in_box(down, offset=(0, 3), blur=5, alpha_scale=0.30)


def extract_beat_envelope(raw_clip, start, duration, fps=30):
    """
    Estimate the clip's tempo (BPM), beat phase, and 4-beat downbeat from
    two-band onset flux (low kick band + mid percussion band) and return a
    per-frame beat-and-volume pulse envelope in [0.0, 1.45] locked to the
    song's rhythm.
    """
    n_frames = max(1, int(round(duration * fps)))
    sample_rate = 8000
    hop_hz = 100
    hop = sample_rate // hop_hz
    af = (
        f"[0:a]aresample={sample_rate},pan=mono|c0=0.5*c0+0.5*c1,asplit=2[lo][mid];"
        "[lo]lowpass=f=170[l];[mid]highpass=f=220,lowpass=f=3200[m];"
        "[l][m]amerge=inputs=2[aout]"
    )
    cmd = [
        "ffmpeg", "-v", "error",
        "-ss", f"{start:.6f}", "-t", f"{duration:.6f}",
        "-i", raw_clip,
        "-filter_complex", af, "-map", "[aout]",
        "-f", "s16le", "-ac", "2", "-ar", str(sample_rate),
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, check=False)
    if res.returncode != 0:
        stderr = res.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Beat extract failed (ffmpeg exit {res.returncode}): {stderr[-400:]}"
        )

    pcm = res.stdout[: len(res.stdout) - (len(res.stdout) % 4)]
    samples = array.array("h")
    samples.frombytes(pcm)

    n_hops = (len(samples) // 2) // hop
    if n_hops < 4:
        return [0.0] * n_frames

    # Two-band log-compressed RMS at 10 ms resolution preserves drum transients
    # even inside loud sustained choruses.
    lo_log = []
    mid_log = []
    tot_rms = []
    for k in range(n_hops):
        base = k * hop * 2
        sl = sm = 0.0
        for j in range(0, hop * 2, 2):
            vl = samples[base + j]
            vm = samples[base + j + 1]
            sl += vl * vl
            sm += vm * vm
        lo_log.append(math.log1p(math.sqrt(sl / hop) / 400.0))
        mid_log.append(math.log1p(math.sqrt(sm / hop) / 400.0))
        tot_rms.append(math.sqrt((sl + sm) / hop))

    sorted_rms = sorted(tot_rms)
    p85 = sorted_rms[int(0.85 * (len(sorted_rms) - 1))]
    # Quiet floor keeps silent clips calm without amplifying noise.
    if p85 < 400.0:
        return [0.0] * n_frames

    flux = [0.0] * n_hops
    for k in range(1, n_hops):
        flux[k] = 1.35 * max(0.0, lo_log[k] - lo_log[k - 1]) + 0.85 * max(0.0, mid_log[k] - mid_log[k - 1])

    win = 15
    nov = [0.0] * n_hops
    for k in range(n_hops):
        lo_i = max(0, k - win)
        hi_i = min(n_hops, k + win + 1)
        mean_v = sum(flux[lo_i:hi_i]) / (hi_i - lo_i)
        nov[k] = max(0.0, flux[k] - mean_v * 0.85)

    kern = (0.15, 0.22, 0.26, 0.22, 0.15)
    smooth = [0.0] * n_hops
    for k in range(n_hops):
        acc = 0.0
        for d_i, w_i in enumerate(kern, -2):
            idx = k + d_i
            if 0 <= idx < n_hops:
                acc += nov[idx] * w_i
        smooth[k] = acc

    # 4-beat bar comb autocorrelation over 75-175 BPM (lags 34-80 hops).
    min_lag, max_lag = 34, 80
    beat_hits = [0.0] * n_frames
    ac = {}
    for lag in range(min_lag, min(n_hops, max_lag * 4 + 2)):
        cnt = n_hops - lag
        ac[lag] = sum(nov[k] * nov[k + lag] for k in range(cnt)) / cnt

    best_lag = 48
    best_score = -1.0
    for lag in range(min_lag, min(max_lag + 1, n_hops)):
        bpm = 60.0 * hop_hz / lag
        prior = math.exp(-0.5 * (math.log2(bpm / 128.0) / 0.65) ** 2)
        score = (
            0.40 * ac.get(lag, 0.0)
            + 0.30 * ac.get(lag * 2, 0.0)
            + 0.10 * ac.get(lag * 3, 0.0)
            + 0.20 * ac.get(lag * 4, 0.0)
        ) * prior
        if score > best_score:
            best_score = score
            best_lag = lag

    # Parabolic sub-hop refinement around best_lag.
    ym = ac.get(best_lag - 1, ac.get(best_lag, 0.0))
    y0 = ac.get(best_lag, 0.0)
    yp = ac.get(best_lag + 1, y0)
    denom = ym - 2.0 * y0 + yp
    delta = max(-0.5, min(0.5, 0.5 * (ym - yp) / denom)) if abs(denom) > 1e-12 else 0.0
    period_hops = best_lag + delta

    # Sweep phase phi to align the beat grid to the song's onset peaks.
    best_phi = 0.0
    best_p_score = -1.0
    for pi in range(max(1, int(round(period_hops * 2)))):
        phi = pi * 0.5
        sc = 0.0
        t_h = phi
        while t_h < n_hops:
            idx = int(round(t_h))
            if idx < n_hops:
                sc += smooth[idx]
            t_h += period_hops
        if sc > best_p_score:
            best_p_score = sc
            best_phi = phi

    # Collect locked beat grid (snapping +-30 ms to strong local peaks) and
    # identify the 4-beat downbeat phase (Beat 1) by strongest bass impact.
    p90 = sorted_rms[int(0.90 * (len(sorted_rms) - 1))]
    grid_beats = []
    t_h = best_phi
    while t_h < n_hops:
        center = min(n_hops - 1, int(round(t_h)))
        lo_i = max(0, center - 3)
        hi_i = min(n_hops - 1, center + 3)
        pk = max(range(lo_i, hi_i + 1), key=lambda idx: smooth[idx])
        hit_s = (pk / hop_hz) if smooth[pk] > smooth[center] * 1.15 else (t_h / hop_hz)

        r_lo = max(0, pk - 12)
        r_hi = min(n_hops, pk + 13)
        local_rms = sum(tot_rms[r_lo:r_hi]) / max(1, r_hi - r_lo)
        # Measure peak low-band level in a +-30 ms window around the beat so
        # Beat 1 scoring is insensitive to single-hop peak jitter.
        lo_peak = max(lo_log[max(0, pk - 3) : min(n_hops, pk + 4)])
        is_interior = (4 <= pk <= n_hops - 5)
        grid_beats.append((hit_s, local_rms, lo_peak, is_interior))
        t_h += period_hops

    phase_sums = [0.0, 0.0, 0.0, 0.0]
    phase_counts = [0, 0, 0, 0]
    for b_idx, (_, l_rms, lo_peak, is_interior) in enumerate(grid_beats):
        if not is_interior:
            continue
        m = b_idx % 4
        phase_sums[m] += lo_peak * 2.0 + (l_rms / max(p90, 1.0))
        phase_counts[m] += 1
    phase_scores = [phase_sums[m] / max(1, phase_counts[m]) for m in range(4)]
    downbeat_phase = max(range(4), key=lambda m: phase_scores[m])

    for b_idx, (hit_s, local_rms, _, _) in enumerate(grid_beats):
        if local_rms > p85 * 0.10:
            vol_factor = 0.25 + 0.75 * min(1.15, local_rms / max(p90, 1.0))
            accent = 1.38 if (b_idx % 4 == downbeat_phase) else 0.76
            amp = min(1.45, vol_factor * accent)
            fi = int(round(hit_s * fps))
            if 0 <= fi < n_frames:
                beat_hits[fi] = max(beat_hits[fi], amp)
    period_frames = max(4.0, (period_hops / hop_hz) * fps)

    # Continuous smoothed volume curve so loud chorus swells lift the floating
    # rings while quiet verses stay calm.
    vol_env = []
    v_smooth = 0.0
    for fi in range(n_frames):
        h_idx = min(n_hops - 1, int(round((fi / fps) * hop_hz)))
        v_lo = max(0, h_idx - 3)
        v_hi = min(n_hops, h_idx + 4)
        v_rms = sum(tot_rms[v_lo:v_hi]) / max(1, v_hi - v_lo)
        v_norm = min(1.15, v_rms / max(p90, 1.0)) ** 1.4
        v_smooth = 0.55 * v_smooth + 0.45 * v_norm
        vol_env.append(v_smooth)

    # Tempo-scaled crisp decay combined with the volume floor.
    decay = 0.14 ** (1.0 / max(2.0, period_frames * 0.52))
    env = []
    level = 0.0
    for fi, hit in enumerate(beat_hits):
        level = max(hit, level * decay)
        env.append(min(1.45, level + vol_env[fi] * 0.22))
    return env


def _build_badge_core_cache(style, entry_type, scale=4):
    """
    Pre-render the flat badge core tightly cropped around its disc (with extra
    transparent margin for exact subpixel scaling) at `scale`x and hold a
    per-bounce-level cache of downsampled RGBA sprites for hold frames.
    """
    bg_cfg = style["badge"]
    bt_cfg = style["badge_types"][entry_type]
    u = bg_cfg["diameter"] / 206.0
    r_disc = 88.5 * u
    r_src = int(math.ceil(92.0 * u))
    sz = r_src * 2 * scale
    core_hi = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    _draw_badge_core(core_hi, sz / 2.0, sz / 2.0, u * scale, style["font_bold"], bg_cfg, bt_cfg)
    return {"img": core_hi, "scale": scale, "r_disc": r_disc, "levels": {}}


def _get_cached_core_sprite(core_cache, box, beat):
    """Return a cached (sprite, offset) pair for the core disc bounced by `beat`."""
    q_beat = round(beat, 2)
    levels = core_cache["levels"]
    hit = levels.get(q_beat)
    if hit is not None:
        return hit
    core_hi = core_cache["img"]
    scale = core_cache["scale"]
    r_disc = core_cache["r_disc"]
    core_bounce = 1.0 + 0.068 * q_beat
    dst_w = min(box, int(math.ceil(r_disc * 2.0 * core_bounce)))
    if dst_w % 2 != box % 2:
        dst_w = min(box, dst_w + 1)
    c_hi = core_hi.width / 2.0
    half_src = (dst_w / (2.0 * core_bounce)) * scale
    crop_box = (c_hi - half_src, c_hi - half_src, c_hi + half_src, c_hi + half_src)
    sprite = core_hi.resize((dst_w, dst_w), Image.Resampling.BOX, box=crop_box)
    entry = (sprite, (box - dst_w) // 2)
    levels[q_beat] = entry
    return entry


def render_badge_frame(style, entry_type, t_local, duration, *, beat=0.0,
                       cached_core=None, scale=4):
    """
    Render one RGBA frame of the detached animated badge at local time t_local.
    Formation -> dual counter-rotating hold (with core + ring music bounce) -> eased exit.
    """
    bg_cfg = style["badge"]
    bt_cfg = style["badge_types"][entry_type]
    box = _badge_box_size(bg_cfg)

    form_dur = min(1.05, duration * 0.35)
    exit_dur = min(0.60, duration * 0.25)
    in_hold = form_dur <= t_local <= (duration - exit_dur)
    in_exit = t_local > (duration - exit_dur)

    color_rgb = _rgb(bt_cfg["color"])
    ring_rgb = _rgb(bg_cfg["ring_color"])
    ring_alpha = bg_cfg["ring_alpha"]

    if in_hold and cached_core is not None:
        # Fast hold path: render rotating outer orbital rings at 2x and paste
        # the memoized 4x-supersampled bounced core sprite centered in the box.
        arc_scale_s = 2
        sz = (box * arc_scale_s, box * arc_scale_s)
        hi = Image.new("RGBA", sz, (0, 0, 0, 0))
        cx = cy = (box * arc_scale_s) / 2
        u = (bg_cfg["diameter"] / 206.0) * arc_scale_s
        _draw_badge_arcs(
            hi, cx, cy, u, color_rgb, ring_rgb, ring_alpha,
            spin_cw=t_local * 24.0, spin_ccw=-t_local * 18.0,
            beat=beat,
        )
        frame = hi.resize((box, box), Image.Resampling.BOX)
        core_sprite, off = _get_cached_core_sprite(cached_core, box, beat)
        frame.alpha_composite(core_sprite, (off, off))
        return _apply_shadow_in_box(frame, offset=(0, 3), blur=5, alpha_scale=0.32)

    if in_exit:
        pe = (t_local - (duration - exit_dur)) / max(exit_dur, 1e-6)
        e_in = _ease_in_cubic(pe)
        core_scale = 1.0 - 0.22 * e_in
        content_scale = core_scale
        core_alpha = 1.0 - e_in
        arc_scale = 1.0 + 0.24 * e_in
        arc_alpha = 1.0 - e_in
        arc_span_mult = 1.0 - 0.55 * e_in
        inner_alpha = max(0.0, 1.0 - pe * 1.6)
        text1_alpha = max(0.0, 1.0 - pe * 1.8)
        text2_alpha = max(0.0, 1.0 - pe * 1.5)
        text1_dy = -6.0 * e_in
        text2_dy = 6.0 * e_in
        extra_cw = 38.0 * e_in
        extra_ccw = -32.0 * e_in
        active_beat = 0.0
    elif in_hold:
        core_bounce = 1.0 + 0.068 * beat
        core_scale = content_scale = core_bounce
        core_alpha = arc_scale = arc_alpha = arc_span_mult = 1.0
        inner_alpha = text1_alpha = text2_alpha = 1.0
        text1_dy = text2_dy = extra_cw = extra_ccw = 0.0
        active_beat = beat
    else:
        f_scale = form_dur / 1.05
        p_arc = min(1.0, t_local / max(0.74 * f_scale, 1e-6))
        e_arc = _ease_out_cubic(p_arc)
        arc_scale = 1.28 - 0.28 * e_arc
        arc_alpha = min(1.0, p_arc * 2.2)
        arc_span_mult = 0.22 + 0.78 * e_arc
        extra_cw = -62.0 * (1.0 - e_arc)
        extra_ccw = 52.0 * (1.0 - e_arc)

        p_core = max(0.0, min(1.0, (t_local - 0.14 * f_scale) / max(0.52 * f_scale, 1e-6)))
        core_base = _ease_out_back(p_core, s=0.95) if p_core > 0 else 0.0
        core_alpha = min(1.0, p_core * 2.8)

        p_inner = max(0.0, min(1.0, (t_local - 0.36 * f_scale) / max(0.46 * f_scale, 1e-6)))
        inner_alpha = _ease_out_cubic(p_inner)

        p_t1 = max(0.0, min(1.0, (t_local - 0.42 * f_scale) / max(0.42 * f_scale, 1e-6)))
        e_t1 = _ease_out_cubic(p_t1)
        text1_alpha = e_t1
        text1_dy = 10.0 * (1.0 - e_t1)

        p_t2 = max(0.0, min(1.0, (t_local - 0.54 * f_scale) / max(0.46 * f_scale, 1e-6)))
        e_t2 = _ease_out_cubic(p_t2)
        text2_alpha = e_t2
        text2_dy = 12.0 * (1.0 - e_t2)
        active_beat = beat * e_arc
        bounce_blend = 1.0 + 0.068 * active_beat * e_t2
        core_scale = core_base * bounce_blend
        content_scale = bounce_blend

    sz = (box * scale, box * scale)
    hi = Image.new("RGBA", sz, (0, 0, 0, 0))
    cx = cy = (box * scale) / 2
    u = (bg_cfg["diameter"] / 206.0) * scale

    _draw_badge_arcs(
        hi, cx, cy, u, color_rgb, ring_rgb, ring_alpha,
        spin_cw=t_local * 24.0 + extra_cw,
        spin_ccw=-t_local * 18.0 + extra_ccw,
        arc_scale=arc_scale, arc_alpha=arc_alpha, arc_span_mult=arc_span_mult,
        beat=active_beat,
    )
    _draw_badge_core(
        hi, cx, cy, u, style["font_bold"], bg_cfg, bt_cfg,
        core_scale=core_scale, content_scale=content_scale,
        core_alpha=core_alpha, inner_alpha=inner_alpha,
        text1_alpha=text1_alpha, text2_alpha=text2_alpha,
        text1_dy=text1_dy, text2_dy=text2_dy,
    )
    down = hi.resize((box, box), Image.Resampling.BOX)
    return _apply_shadow_in_box(down, offset=(0, 3), blur=5, alpha_scale=0.32)


def pipe_frames(cmd, frames):
    """
    Run ffmpeg `cmd` reading raw frames from stdin and return
    (exit code, stderr text). A closed pipe ends the feed so the caller reports
    ffmpeg's own error.
    """
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        for frame in frames:
            data = frame.tobytes()
            try:
                proc.stdin.write(data)
            except (BrokenPipeError, OSError):
                break
        try:
            proc.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        stderr_text = proc.stderr.read().decode("utf-8", errors="replace")
        proc.stderr.close()
        return proc.wait(), stderr_text
    except BaseException:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        if proc.stderr and not proc.stderr.closed:
            proc.stderr.close()
        raise


def _encode_qtrle(frames, width, height, fps, out_path):
    """Encode RGBA frames as lossless QuickTime Animation (qtrle) at `out_path`."""
    return pipe_frames(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{width}x{height}", "-pix_fmt", "rgba", "-r", str(fps),
            "-i", "-",
            "-c:v", "qtrle",
            str(out_path),
        ],
        frames,
    )


def render_badge_animation(style, entry_type, duration, fps, out_path, beat_envelope=None):
    """
    Encode the detached animated badge as a compact lossless RGBA QuickTime
    Animation (qtrle) video at `out_path`.
    """
    bg_cfg = style["badge"]
    box = _badge_box_size(bg_cfg)
    n_frames = max(1, int(round(duration * fps)))
    env = beat_envelope if beat_envelope is not None else [0.0] * n_frames

    cached_core = _build_badge_core_cache(style, entry_type, scale=4)

    frames = (
        render_badge_frame(
            style, entry_type, fi / fps, duration,
            beat=env[fi] if fi < len(env) else 0.0, cached_core=cached_core, scale=2,
        )
        for fi in range(n_frames)
    )
    rc, stderr = _encode_qtrle(frames, box, box, fps, out_path)
    if rc != 0:
        raise RuntimeError(f"Badge animation encode failed (ffmpeg exit {rc}): {stderr[-400:]}")
    return out_path


def _scale_layer_alpha(layer_rgba, factor):
    if factor >= 0.999:
        return layer_rgba
    out = layer_rgba.copy()
    out.putalpha(out.split()[3].point(lambda a: int(a * factor)))
    return out


def _soft_sweep_mask(width, height, x_start, x_edge, feather=56):
    """Horizontal mask that is opaque from x_start to x_edge with a soft feathered front."""
    row = Image.new("L", (max(width, 1), 1))
    vals = []
    f_start = x_edge - feather
    for x in range(width):
        if x < x_start:
            vals.append(0)
        elif x <= f_start:
            vals.append(255)
        elif x < x_edge:
            vals.append(int(255 * (x_edge - x) / max(feather, 1)))
        else:
            vals.append(0)
    row.putdata(vals)
    return row.resize((max(width, 1), max(height, 1)), Image.NEAREST)


def _draw_divider_on(layer_rgba, div_x, y_top, y_bot, d_cfg):
    """Draw the vertical divider with top and bottom end ticks."""
    draw = ImageDraw.Draw(layer_rgba)
    x = int(round(div_x))
    w = max(1, int(d_cfg["width"]))
    top = int(round(y_top))
    bot = int(round(y_bot))
    draw.rectangle([x, top, x + w - 1, bot], fill=_rgba(d_cfg["color"], d_cfg["alpha"]))
    tick_alpha = d_cfg.get("tick_alpha", 0)
    if tick_alpha > 0:
        tick_rgba = _rgba(d_cfg["color"], tick_alpha)
        draw.rectangle([x - 3, top, x + w + 2, top + 1], fill=tick_rgba)
        draw.rectangle([x - 3, bot - 1, x + w + 2, bot], fill=tick_rgba)


def _bar_backdrop(cw, band_h, top_fade_h, solid_h, bottom_fade_h, bar_color, bar_alpha, min_alpha):
    """Bar band with a vertical fade above and below the solid body, all fading left to right."""
    backdrop = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
    if top_fade_h > 0:
        fade_img = Image.new("RGBA", (cw, top_fade_h), (*bar_color, 0))
        fade_img.putalpha(ImageChops.multiply(
            _valpha_ramp(cw, top_fade_h, 255), _halpha_ramp(cw, top_fade_h, bar_alpha, min_alpha),
        ))
        backdrop.paste(fade_img, (0, 0), fade_img)

    solid_img = Image.new("RGBA", (cw, solid_h), (*bar_color, 0))
    solid_img.putalpha(_halpha_ramp(cw, solid_h, bar_alpha, min_alpha))
    backdrop.paste(solid_img, (0, top_fade_h), solid_img)

    if bottom_fade_h > 0:
        fade_img = Image.new("RGBA", (cw, bottom_fade_h), (*bar_color, 0))
        fade_img.putalpha(ImageChops.multiply(
            _valpha_ramp(cw, bottom_fade_h, 255).transpose(Image.FLIP_TOP_BOTTOM),
            _halpha_ramp(cw, bottom_fade_h, bar_alpha, min_alpha),
        ))
        backdrop.paste(fade_img, (0, top_fade_h + solid_h), fade_img)
    return backdrop


def _draw_fading_rails(layer, x, top_y, bottom_y, width, top_alpha, bottom_alpha,
                       top_color=(244, 241, 234), bottom_color=None):
    """Composite 2 px rails at `top_y` and `bottom_y` that fade out to the right."""
    if width <= 0:
        return
    if bottom_color is None:
        bottom_color = top_color
    for alpha, y, color in ((top_alpha, top_y, top_color), (bottom_alpha, bottom_y, bottom_color)):
        if alpha > 0:
            rail = Image.new("RGBA", (width, 2), (*_rgb(color), 0))
            rail.putalpha(_halpha_ramp(width, 2, alpha, 0))
            layer.alpha_composite(rail, (x, y))


def rank_ladder_applies(style, entry_count) -> bool:
    """
    True when a ranked 9:16 Short in `style` shows the rank ladder for a
    lineup of `entry_count` songs: the style has a `rank_ladder` block and the
    lineup fits its slots (`max_entries`, 10 by default).
    """
    cfg = (style or {}).get("rank_ladder")
    if not is_vertical_stack(style) or not isinstance(cfg, dict) or cfg.get("enabled", True) is False:
        return False
    n = int(entry_count or 0)
    return 1 <= n <= int(cfg.get("max_entries", 10))


def rank_ladder_slot_rect(cfg, rank):
    """
    `(x0, y0, x1, y1)` of the ladder pill for `rank`: ranks 1..rows fill the
    left column top to bottom, the next `rows` ranks fill the right column.
    """
    rows = max(1, int(cfg.get("rows", 5)))
    row_h = int(cfg.get("row_height", 36))
    row_gap = int(cfg.get("row_gap", 4))
    col_gap = int(cfg.get("column_gap", 12))
    x = int(cfg.get("x", 84))
    width = int(cfg.get("width", 912))
    col_w = (width - col_gap) // 2
    col, row = divmod(int(rank) - 1, rows)
    x0 = x + col * (col_w + col_gap)
    y0 = int(cfg.get("y", 362)) + row * (row_h + row_gap)
    return x0, y0, x0 + col_w, y0 + row_h


def rank_ladder_states(entries, active_rank, *, pre_revealed_ranks=None, hook_only=False):
    """
    Map each ladder rank to `unrevealed`, `active`, or `revealed`. `entries`
    lists `(rank, artist, title)` in play order; songs played before the
    active one are revealed. With `hook_only`, only `active_rank` is active and
    every other slot stays unrevealed (used during the opening #2 hook).
    `pre_revealed_ranks` keeps already-teased ranks revealed during the main
    countdown.
    """
    ranks = [int(entry[0]) for entry in entries]
    active = int(active_rank) if active_rank is not None else None
    if hook_only:
        return {
            rank: ("active" if rank == active else "unrevealed")
            for rank in ranks
        }
    pre = {int(r) for r in (pre_revealed_ranks or ())}
    pos = ranks.index(active) if active in ranks else -1
    out = {}
    for i, rank in enumerate(ranks):
        if i == pos:
            out[rank] = "active"
        elif i < pos or rank in pre:
            out[rank] = "revealed"
        else:
            out[rank] = "unrevealed"
    return out


_TRAILING_PARENTHETICAL = re.compile(r"\s*[(（][^()（）]*[)）]\s*$")


def _ladder_title_variants(title):
    """
    `title`, then `title` with its trailing parenthetical subtitles (such as
    a Korean title after the English one) dropped one at a time, never
    leaving it empty.
    """
    variants = [title]
    while True:
        shorter = _TRAILING_PARENTHETICAL.sub("", variants[-1]).strip()
        if not shorter or shorter == variants[-1]:
            return variants
        variants.append(shorter)


def _fit_ladder_text(draw, font_path, texts, max_width, start_size, min_size):
    """
    Fit the first of `texts` that fits whole at `start_size`; otherwise shrink
    the last (shortest) one and truncate it only as a last resort.
    """
    font = _font(font_path, int(round(start_size)))
    for text in texts:
        normalized = normalize_text(text)
        if normalized and _text_w(draw, font, normalized) <= max_width:
            return font, normalized
    return _fit_line_text(draw, font_path, texts[-1], max_width, start_size, min_size)


# Spaced name separators in a song credit. Unspaced ones belong to a name
# (HUNTR/X, SUPER JUNIOR-D&E, &TEAM).
_CREDIT_SEPARATOR = re.compile(r",\s+|\s+(?:&|x|X|×)\s+")
# Single acts whose name holds a spaced separator.
_CREDIT_SINGLE_ACTS = ("tomorrow x together",)


def _credit_names(credit):
    """
    Split `credit` into (name, separator before the next name) pairs at
    spaced separators outside brackets. A credit that is one act stays whole.
    """
    folded = credit.casefold()
    acts = [(i, i + len(act)) for act in _CREDIT_SINGLE_ACTS for i in range(len(folded)) if folded.startswith(act, i)]
    names = []
    start = 0
    for m in _CREDIT_SEPARATOR.finditer(credit):
        head = credit[:m.start()]
        depth = sum(head.count(c) for c in _OPEN_BRACKETS) - sum(head.count(c) for c in _CLOSE_BRACKETS)
        if depth > 0 or any(a < m.end() and m.start() < b for a, b in acts):
            continue
        names.append((credit[start:m.start()], m.group()))
        start = m.end()
    names.append((credit[start:], ""))
    if any(not name.strip() for name, _ in names):
        return [(credit, "")]
    return names


def _drop_trailing_bracket(name):
    """
    `name` without its trailing bracketed part, nested brackets included,
    such as a repeated native name: "Kim Sung Kyu (김성규)" -> "Kim Sung Kyu".
    Returns `name` when it has none, or when nothing would be left.
    """
    text = name.rstrip()
    if not text or text[-1] not in _CLOSE_BRACKETS:
        return name
    depth = 0
    for i in range(len(text) - 1, -1, -1):
        if text[i] in _CLOSE_BRACKETS:
            depth += 1
        elif text[i] in _OPEN_BRACKETS:
            depth -= 1
            if depth == 0:
                return text[:i].rstrip() or name
    return name


def _bare_name(name):
    """`name` with every trailing bracketed part dropped."""
    while True:
        shorter = _drop_trailing_bracket(name)
        if shorter == name:
            return name
        name = shorter


def _fit_credit_beside_title(credit, title, fits, ellipsis="…", cut_title=None):
    """
    Fit one `credit + title` row at the smallest size, where the full credit
    and title overflow. `fits(credit, title)` measures one row. In order:
    1. The whole `title` beside the credit shortened at name boundaries: the
       credit drops trailing bracketed parts (such as a repeated native
       name), then every name drops its own, then trailing names fold into
       "+N", or into an ellipsis when "+N" is too wide, one name at a time.
    2. `cut_title` (default `title`) cut beside the credit form that keeps the
       most of it. A tie keeps the fuller credit, so the credit is only
       shortened when that shows more of the title.
    3. When no such cut keeps a readable start of the title, the credit is
       cut inside a name instead, keeping at least 8 characters (or its whole
       first word): the whole title beside the longest such cut, else the
       cut that keeps the most of the cut title. When that is still not
       readable, any of these that shows some title wins, and only a row
       that would show no title cuts the credit shorter.
    The returned row always fits and always shows some of the title. Returns
    (credit, title), or None when not even an ellipsis and a title start fit.
    """
    cut_title = title if cut_title is None else cut_title
    forms = [credit]
    shorter = credit
    while True:
        shorter = _drop_trailing_bracket(shorter)
        if shorter in forms:
            break
        forms.append(shorter)
    names = [(_bare_name(name), sep) for name, sep in _credit_names(credit)]
    bare = "".join(name + sep for name, sep in names)
    forms.append(bare)
    for keep in range(len(names) - 1, 0, -1):
        head = "".join(name + sep for name, sep in names[:keep - 1]) + names[keep - 1][0]
        forms += [f"{head} +{len(names) - keep}", head + ellipsis]
    forms = list(dict.fromkeys(forms))
    for form in forms:
        if fits(form, title):
            return form, title

    def cut_beside(form):
        shown = ellipsize_to_fit(cut_title, lambda s: fits(form, s), ellipsis)
        if shown == ellipsis or not fits(form, shown):
            return None, 0
        return shown, len(shown) - (len(ellipsis) if shown != cut_title else 0)

    words = cut_title.split()
    readable = min(len(words[0]) if words else len(cut_title), 4)
    best = None
    for form in forms:
        shown, kept = cut_beside(form)
        if shown and (best is None or kept > best[2]):
            best = (form, shown, kept)
    if best and best[2] >= readable:
        return best[0], best[1]
    heads = list(dict.fromkeys(_ellipsis_heads(bare, ellipsis)))
    # A cut credit keeps at least 8 characters, or its whole first word when
    # that is longer and more words follow, while that can still show a title.
    stem = bare.split()
    floor = min(len(bare), max(8, len(stem[0]) if len(stem) > 1 else 0))
    kept_heads = [head for head in heads if len(head) - len(ellipsis) >= floor]
    for head in kept_heads:
        if fits(head, title):
            return head, title
    cut = None
    for head in kept_heads:
        shown, kept = cut_beside(head)
        if shown and (cut is None or kept > cut[2]):
            cut = (head, shown, kept)
    if cut and cut[2] >= readable:
        return cut[0], cut[1]
    for option in (best, cut):
        if option:
            return option[0], option[1]
    for head in heads + [ellipsis]:
        if fits(head, title):
            return head, title
    for head in heads + [ellipsis]:
        shown, kept = cut_beside(head)
        if shown and (best is None or kept > best[2]):
            best = (head, shown, kept)
    return (best[0], best[1]) if best else None


def _fit_ladder_song(draw, font_path, artist, sep, title, max_width, start_size, min_size):
    """
    Fit an `artist + sep + title` ladder row as _fit_ladder_text does, but
    when it overflows at `min_size` share the row out with
    _fit_credit_beside_title, so the title is never lost to the credit.
    """
    titles = _ladder_title_variants(title)
    texts = [f"{artist}{sep}{t}" if artist else t for t in titles]
    font, shown = _fit_ladder_text(draw, font_path, texts, max_width, start_size, min_size)
    if not artist or shown in (normalize_text(t) for t in texts):
        return font, shown
    n_sep = normalize_text(sep)
    fit = _fit_credit_beside_title(
        normalize_text(artist), normalize_text(titles[-1]),
        lambda c, t: _text_w(draw, font, f"{c}{n_sep}{t}") <= max_width)
    if fit is None:
        return font, shown
    return font, f"{fit[0]}{n_sep}{fit[1]}"


def draw_rank_ladder(
    img, style, entries, active_rank, scale=4, *,
    teaser_rank=None, teaser_text=None, pre_revealed_ranks=None, hook_only=False,
):
    """
    Draw the open-loop rank ladder of a ranked 9:16 Short onto `img`: one dark
    pill per rank, the playing song outlined, earlier songs named, and later
    ranks held back behind a placeholder. When `teaser_rank` is set and that
    slot is still unrevealed, it displays `teaser_text` (default `???`) in
    Signal Gold (and takes the active Seoul Rose highlight when `active_rank`
    is None). Does nothing when the style or the lineup size has no ladder
    (see rank_ladder_applies).
    """
    entries = [tuple(entry) for entry in (entries or ())]
    if not rank_ladder_applies(style, len(entries)):
        return img
    cfg = style["rank_ladder"]
    fb = style["font_bold"]
    rows = max(1, int(cfg.get("rows", 5)))
    max_rank = 2 * rows
    states = rank_ladder_states(
        entries, active_rank,
        pre_revealed_ranks=pre_revealed_ranks,
        hook_only=hook_only,
    )
    teaser_r = int(teaser_rank) if teaser_rank is not None else None
    by_rank = {int(rank): (artist, title) for rank, artist, title in entries if 1 <= int(rank) <= max_rank}
    if not by_rank:
        return img

    radius = int(cfg.get("radius", 10))
    fill = _rgba(cfg.get("fill", [24, 17, 36]), int(round(float(cfg.get("fill_alpha", 0.78)) * 255)))
    border = _rgba(cfg.get("border_color", [244, 241, 234]), int(cfg.get("border_alpha", 56)))
    border_w = max(0, int(cfg.get("border_width", 1)))
    active_border = _rgba(cfg.get("active_border_color", [255, 46, 122]))
    active_border_w = max(1, int(cfg.get("active_border_width", 2)))

    # Pills are drawn supersampled so the rounded corners stay smooth.
    x_min = min(rank_ladder_slot_rect(cfg, r)[0] for r in by_rank)
    y_min = min(rank_ladder_slot_rect(cfg, r)[1] for r in by_rank)
    x_max = max(rank_ladder_slot_rect(cfg, r)[2] for r in by_rank)
    y_max = max(rank_ladder_slot_rect(cfg, r)[3] for r in by_rank)
    pills = Image.new("RGBA", ((x_max - x_min) * scale, (y_max - y_min) * scale), (0, 0, 0, 0))
    pill_draw = ImageDraw.Draw(pills)
    for rank in sorted(by_rank):
        x0, y0, x1, y1 = rank_ladder_slot_rect(cfg, rank)
        box = [(x0 - x_min) * scale, (y0 - y_min) * scale, (x1 - x_min) * scale - 1, (y1 - y_min) * scale - 1]
        active = (states.get(rank) == "active") or (active_rank is None and teaser_r == rank)
        bw = active_border_w if active else border_w
        outline = active_border if active else border
        if bw > 0 and outline[3] > 0:
            pill_draw.rounded_rectangle(box, radius=radius * scale, fill=outline)
            inset = bw * scale
            inner = [box[0] + inset, box[1] + inset, box[2] - inset, box[3] - inset]
            # The fill replaces the inside of the outline, so the hairline stays crisp.
            pill_draw.rounded_rectangle(inner, radius=max(0, (radius - bw) * scale), fill=fill)
        else:
            pill_draw.rounded_rectangle(box, radius=radius * scale, fill=fill)
    pills = pills.resize((x_max - x_min, y_max - y_min), Image.LANCZOS)
    img.alpha_composite(pills, (x_min, y_min))

    draw = ImageDraw.Draw(img)
    rank_font = _font(fb, int(cfg.get("rank_fontsize", 22)))
    # One rank cell width for every slot, so names line up from #1 to #10.
    rank_cell_w = max(_text_w(draw, rank_font, f"#{d}{d}") for d in "0123456789")
    pad_l = int(cfg.get("pad_left", 16))
    pad_r = int(cfg.get("pad_right", 16))
    rank_gap = int(cfg.get("rank_gap", 14))
    text_size = int(cfg.get("text_fontsize", 22))
    text_min = int(cfg.get("text_min_fontsize", 20))
    sep = str(cfg.get("separator", " - "))
    placeholder = str(cfg.get("placeholder", "---"))
    teaser_placeholder = str(teaser_text or "???")
    revealed_text = str(cfg.get("revealed_text", "artist")).strip().lower()
    for rank in sorted(by_rank):
        artist, title = by_rank[rank]
        artist = normalize_text(artist or "").strip()
        title = normalize_text(title or "").strip()
        state = states.get(rank, "unrevealed")
        x0, y0, x1, y1 = rank_ladder_slot_rect(cfg, rank)
        cy = (y0 + y1) / 2.0
        if teaser_r == rank and state == "unrevealed":
            rank_color = cfg.get("unrevealed_rank_color", [255, 199, 46])
            text_color = (
                cfg.get("active_text_color", [244, 241, 234])
                if active_rank is None
                else cfg.get("unrevealed_rank_color", [255, 199, 46])
            )
            show_song = False
            text = teaser_placeholder
        elif state == "active":
            rank_color = cfg.get("active_rank_color", [255, 46, 122])
            text_color = cfg.get("active_text_color", [244, 241, 234])
            show_song = bool(title)
            text = f"{artist}{sep}{title}" if (show_song and artist) else (title if show_song else artist)
        elif state == "revealed":
            rank_color = cfg.get("revealed_rank_color", [244, 241, 234])
            text_color = cfg.get("revealed_text_color", [176, 170, 184])
            show_song = bool(title) and (revealed_text == "artist_song" or not artist)
            text = f"{artist}{sep}{title}" if (show_song and artist) else (title if show_song else artist)
        else:
            rank_color = cfg.get("unrevealed_rank_color", [255, 199, 46])
            text_color = cfg.get("placeholder_color", [120, 128, 150])
            show_song = False
            text = placeholder
        rx = x0 + pad_l
        _draw_fixed_centered_text(draw, rx, cy, f"#{rank}", rank_font, _rgba(rank_color))
        tx = rx + rank_cell_w + rank_gap
        max_w = max(1, x1 - pad_r - tx)
        if not text:
            continue
        if show_song:
            # The lower bar keeps the full title and credit, so the ladder may
            # drop a trailing subtitle, then shorten the credit, before it cuts the title.
            font, shown = _fit_ladder_song(draw, fb, artist, sep, title, max_w, text_size, text_min)
        else:
            font, shown = _fit_ladder_text(draw, fb, [text], max_w, text_size, text_min)
        if shown:
            _draw_fixed_centered_text(draw, tx, cy, shown, font, _rgba(text_color))
    return img


def build_frame_overlay_image(style, *, header_title=None, header_date=None,
                              item_index=None, total_items=None,
                              header_subtitle=None, source_crop=None,
                              include_borders=True, include_header=True, rank_ladder=None):
    """
    Render the static vertical-stack frame overlay: crisp 2 px top/bottom MV
    hairline borders plus the full-width top broadcast header strip (title,
    divider, gold accent or date, and optional right-aligned counter or date).
    The borders frame the clip picture box `source_crop` just outside its
    edges (see vertical_picture_rect). Composited over every frame of both song segments
    and transitions so the header and frame borders stay steady across song
    boundaries. `include_borders` and `include_header` select the parts drawn.
    `rank_ladder` (`{"entries": [(rank, artist, title), ...], "active_rank": r}`,
    entries in play order) draws the rank ladder with the header.
    """
    cw = style.get("canvas", {}).get("width", 1080)
    ch = style.get("canvas", {}).get("height", 1920)
    fb = style["font_bold"]
    img = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))

    vf = style.get("video_frame", {})
    px, py, pw, ph = vertical_picture_rect(style, source_crop)
    bw = int(vf.get("border_width", 2))
    border_alpha = int(vf.get("border_alpha", 145))
    if include_borders and bw > 0 and border_alpha > 0:
        border_rgba = (*_rgb(vf.get("border_color", [244, 241, 234])), border_alpha)
        left, right = max(0, px - bw), min(cw, px + pw + bw)
        line = Image.new("RGBA", (right - left, bw), border_rgba)
        if py - bw >= 0:
            img.alpha_composite(line, (left, py - bw))
        if py + ph + bw <= ch:
            img.alpha_composite(line, (left, py + ph))
        side = Image.new("RGBA", (bw, ph), border_rgba)
        if px - bw >= 0:
            img.alpha_composite(side, (px - bw, py))
        if px + pw + bw <= cw:
            img.alpha_composite(side, (px + pw, py))

    if include_header and rank_ladder:
        draw_rank_ladder(
            img, style, rank_ladder.get("entries"), rank_ladder.get("active_rank"),
            teaser_rank=rank_ladder.get("teaser_rank"),
            teaser_text=rank_ladder.get("teaser_text"),
            pre_revealed_ranks=rank_ladder.get("pre_revealed_ranks"),
            hook_only=bool(rank_ladder.get("hook_only")),
        )

    header = style.get("header")
    title_str = normalize_text(header_title or "").strip()
    date_str = normalize_text(header_date or "").strip()
    right_slot = str((header or {}).get("right_slot", "counter")).strip().lower()
    if right_slot == "date":
        if header_subtitle is not None:
            left_accent_str = normalize_text(header_subtitle).strip()
        elif total_items is not None and int(total_items) > 0:
            left_accent_str = f"TOP {int(total_items)}"
        else:
            left_accent_str = ""
        right_str = date_str
    else:
        left_accent_str = normalize_text(header_subtitle).strip() if header_subtitle is not None else date_str
        if item_index is not None and total_items is not None and int(total_items) > 0:
            right_str = f"{int(item_index)} / {int(total_items)}"
        else:
            right_str = ""
    if not include_header or not header or (not title_str and not left_accent_str and not right_str):
        return img

    hy = int(header.get("y", 402))
    hh = int(header.get("height", 86))
    h_color = _rgb(header.get("bar_color", [12, 10, 18]))
    h_alpha = header.get("opacity", 0.90) * 255
    h_min_alpha = h_alpha * header.get("opacity_right", 0.40)
    spine_x = max(0, int(header.get("spine_x", 0)))
    spine_w = max(0, int(header.get("spine_width", 0)))
    spine_alpha = int(header.get("spine_alpha", 245))
    spine_rgb = _accent_rgb(style, header)

    strip = Image.new("RGBA", (cw, hh), (0, 0, 0, 0))
    if header.get("opacity", 0.90) > 0:
        bg = Image.new("RGBA", (cw, hh), (*h_color, 0))
        bg.putalpha(_halpha_ramp(cw, hh, h_alpha, h_min_alpha))
        strip.alpha_composite(bg, (0, 0))

        rail_x = spine_x + spine_w
        _draw_fading_rails(
            strip, rail_x, 0, max(0, hh - 2), cw - rail_x,
            int(header.get("rail_top_alpha", 160)), int(header.get("rail_bottom_alpha", 160)),
            *_rail_colors(header),
        )

        if spine_w > 0 and spine_alpha > 0 and spine_x < cw:
            actual_spine_w = min(spine_w, cw - spine_x)
            spine = Image.new("RGBA", (actual_spine_w, hh), (*spine_rgb, spine_alpha))
            strip.alpha_composite(spine, (spine_x, 0))

    margin_left = int(header.get("margin_left", 84))
    margin_right = int(header.get("margin_right", margin_left))
    shadow_off, text_shadow_rgba = _shadow_cfg(style)
    right_x = cw - margin_right - max(0, shadow_off[0])
    max_content_w = max(1, right_x - margin_left)

    d_cfg = style.get("divider", {"gap": 24, "width": 2, "color": [244, 241, 234], "alpha": 120})
    d_gap = int(d_cfg.get("gap", 24))
    d_w = int(d_cfg.get("width", 2))

    tmp_draw = ImageDraw.Draw(strip)
    sh_layer = Image.new("RGBA", (cw, hh), (0, 0, 0, 0))
    sh_draw = ImageDraw.Draw(sh_layer)
    fg_layer = Image.new("RGBA", (cw, hh), (0, 0, 0, 0))
    fg_draw = ImageDraw.Draw(fg_layer)

    if str(header.get("layout", "single")).strip().lower() == "display":
        # Two-tier K-Total editorial display header: subtle tracked eyebrow row
        # (MOST VIEWED ... DEC 2026) above a huge Barlow Condensed Black display
        # headline (TOP 10 | K-POP SONGS OF 2022) readable in 0.15s while scrolling.
        kicker_str = normalize_text(header.get("kicker", "")).strip().upper()
        kicker_size = int(header.get("kicker_fontsize", 20))
        kicker_tracking = int(header.get("kicker_tracking", 2))
        kicker_color = _rgba(header.get("kicker_color", [176, 170, 184]))
        eyebrow_cy = max(14.0, round(hh * 0.21))
        main_cy = round(hh * 0.65)

        if kicker_str:
            k_font = _font(fb, kicker_size)
            kx = float(margin_left)
            for idx_ch, ch_glyph in enumerate(kicker_str):
                if ch_glyph == " ":
                    kx += tmp_draw.textlength(" ", font=k_font) + kicker_tracking
                    continue
                _draw_fixed_centered_text(
                    sh_draw, kx + shadow_off[0], eyebrow_cy + shadow_off[1],
                    ch_glyph, k_font, text_shadow_rgba,
                )
                gw = _draw_fixed_centered_text(
                    fg_draw, kx, eyebrow_cy, ch_glyph, k_font, kicker_color,
                )
                kx += gw + (kicker_tracking if idx_ch < len(kicker_str) - 1 else 0)

        if right_str:
            right_font = _font(fb, int(header.get("counter_fontsize", kicker_size)))
            right_w = _text_w(tmp_draw, right_font, right_str)
            rx = right_x - right_w
            right_color = _rgba(header.get("counter_color", [176, 170, 184]))
            right_ref = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789" if right_slot == "date" else "0123456789/"
            _draw_fixed_centered_text(
                sh_draw, rx + shadow_off[0], eyebrow_cy + shadow_off[1],
                right_str, right_font, text_shadow_rgba, ref_text=right_ref,
            )
            _draw_fixed_centered_text(
                fg_draw, rx, eyebrow_cy, right_str, right_font, right_color, ref_text=right_ref,
            )

        disp_font_path = _rank_font_path(style)
        lead_str = left_accent_str.upper()
        main_title = title_str.upper()
        disp_start = int(header.get("fontsize", 62))
        disp_min = int(header.get("min_fontsize", 36))
        disp_div_w = max(2, int(header.get("divider_width", 3)))
        disp_div_gap = int(header.get("divider_gap", 18))

        def _display_row_width(sz, title_candidate):
            df = _font(disp_font_path, sz)
            w = 0
            if lead_str:
                w += _text_w(tmp_draw, df, lead_str)
            if lead_str and title_candidate:
                w += 2 * disp_div_gap + disp_div_w
            if title_candidate:
                w += _text_w(tmp_draw, df, title_candidate)
            return df, w

        disp_font = _font(disp_font_path, disp_start)
        display_main = main_title
        for sz in range(disp_start, disp_min - 1, -2):
            cand_font, total_w = _display_row_width(sz, main_title)
            disp_font = cand_font
            if total_w <= max_content_w:
                break
        else:
            lead_reserve = (_text_w(tmp_draw, disp_font, lead_str) + 2 * disp_div_gap + disp_div_w) if lead_str else 0
            title_room = max(1, max_content_w - lead_reserve)
            display_main = ellipsize_to_fit(main_title, lambda s: _text_w(tmp_draw, disp_font, s) <= title_room)

        cursor_x = float(margin_left)
        if lead_str:
            lw = _draw_fixed_centered_text(
                sh_draw, cursor_x + shadow_off[0], main_cy + shadow_off[1],
                lead_str, disp_font, text_shadow_rgba,
            )
            _draw_fixed_centered_text(
                fg_draw, cursor_x, main_cy, lead_str, disp_font,
                _rgba(header.get("date_color", [255, 199, 46])),
            )
            cursor_x += lw
        if lead_str and display_main:
            div_x = int(round(cursor_x + disp_div_gap))
            div_h = max(20, int(round(disp_font.size * 0.68)))
            div_y = int(round(main_cy - div_h / 2.0))
            div_layer = Image.new(
                "RGBA", (disp_div_w, div_h),
                _rgba(d_cfg.get("color", [255, 46, 122]), int(header.get("divider_alpha", 215))),
            )
            fg_layer.alpha_composite(div_layer, (div_x, div_y))
            cursor_x = div_x + disp_div_w + disp_div_gap
        if display_main:
            _draw_fixed_centered_text(
                sh_draw, cursor_x + shadow_off[0], main_cy + shadow_off[1],
                display_main, disp_font, text_shadow_rgba,
            )
            _draw_fixed_centered_text(
                fg_draw, cursor_x, main_cy, display_main, disp_font,
                _rgba(header.get("color", [244, 241, 234])),
            )

        strip.alpha_composite(sh_layer, (0, 0))
        strip.alpha_composite(fg_layer, (0, 0))
        img.alpha_composite(strip, (0, hy))
        return img

    right_font = _font(fb, int(header.get("counter_fontsize", 30)))
    right_w = _text_w(tmp_draw, right_font, right_str) if right_str else 0
    if right_str:
        if right_slot != "date" and total_items is not None and int(total_items) > 0:
            total_n = int(total_items)
            n_digits = max(len(str(total_n)), len(str(int(item_index))))
            # Reserve the widest possible counter for this total so title fit,
            # divider, and date stay 0-px invariant across 1 / N .. N / N.
            max_right_w = max(
                right_w,
                *(
                    _text_w(tmp_draw, right_font, f"{digit * n_digits} / {total_n}")
                    for digit in "0123456789"
                ),
            )
        else:
            max_right_w = right_w
        right_reserve = max_right_w + 24
    else:
        right_reserve = 0
    left_content_w = max(1, max_content_w - right_reserve)

    accent_font = _font(fb, int(header.get("date_fontsize", 32)))
    accent_w = _text_w(tmp_draw, accent_font, left_accent_str) if left_accent_str else 0

    reserved = (2 * d_gap + d_w + accent_w) if (title_str and left_accent_str) else 0
    title_max_w = max(1, left_content_w - reserved)
    title_font, display_title = _fit_line_text(
        tmp_draw, fb, title_str, title_max_w,
        int(header.get("fontsize", 34)),
        int(header.get("min_fontsize", 20)),
    )

    cy = hh / 2.0
    cursor_x = float(margin_left)
    if display_title:
        tw = _draw_fixed_centered_text(
            sh_draw, cursor_x + shadow_off[0], cy + shadow_off[1],
            display_title, title_font, text_shadow_rgba,
        )
        _draw_fixed_centered_text(
            fg_draw, cursor_x, cy, display_title, title_font,
            _rgba(header.get("color", [244, 241, 234])),
        )
        cursor_x += tw

    if left_accent_str:
        if display_title:
            div_x = int(round(cursor_x + d_gap))
            div_h = max(12, int(round(hh * 0.50)))
            div_y = int(round(cy - div_h / 2.0))
            div_layer = Image.new(
                "RGBA", (max(1, d_w), div_h),
                _rgba(d_cfg.get("color", [244, 241, 234]), int(d_cfg.get("alpha", 120))),
            )
            fg_layer.alpha_composite(div_layer, (div_x, div_y))
            cursor_x = div_x + d_w + d_gap
        _draw_fixed_centered_text(
            sh_draw, cursor_x + shadow_off[0], cy + shadow_off[1],
            left_accent_str, accent_font, text_shadow_rgba,
        )
        _draw_fixed_centered_text(
            fg_draw, cursor_x, cy, left_accent_str, accent_font,
            _rgba(header.get("date_color", [255, 199, 46])),
        )

    if right_str:
        rx = right_x - right_w
        right_color = _rgba(header.get("counter_color", [176, 170, 184]))
        right_ref = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789" if right_slot == "date" else "0123456789/"
        _draw_fixed_centered_text(
            sh_draw, rx + shadow_off[0], cy + shadow_off[1],
            right_str, right_font, text_shadow_rgba,
            ref_text=right_ref,
        )
        _draw_fixed_centered_text(
            fg_draw, rx, cy, right_str, right_font, right_color,
            ref_text=right_ref,
        )

    strip.alpha_composite(sh_layer, (0, 0))
    strip.alpha_composite(fg_layer, (0, 0))
    img.alpha_composite(strip, (0, hy))
    return img


def _build_vertical_bar_layers(style, *, title, artist, release_date,
                               item_index=None, total_items=None):
    """
    Build the lower-third bar layers for `vertical_stack` (9:16 Shorts) layouts
    using the same backdrop+spine / content split as landscape mode so the
    horizontal side-swipe gold blade animation settles pixel-identically.
    """
    fb = style["font_bold"]
    cw = style.get("canvas", {}).get("width", 1080)
    ch = style.get("canvas", {}).get("height", 1920)

    bar = style["bar"]
    bar_top = int(bar["y"])
    solid_h = int(bar["solid_height"])
    fade_h = int(bar.get("fade_height", 24))
    bar_bottom = bar_top + solid_h
    top_fade_h = min(fade_h, bar_top)
    bottom_fade_h = min(fade_h, max(0, ch - bar_bottom))
    band_top = bar_top - top_fade_h
    band_h = top_fade_h + solid_h + bottom_fade_h

    bar_top_l = top_fade_h
    bar_bottom_l = top_fade_h + solid_h
    bar_color = _rgb(bar["color"])
    bar_alpha = bar["opacity"] * 255
    min_alpha = bar_alpha * bar.get("opacity_right", 1.0)
    spine_x = max(0, int(bar.get("spine_x", 0)))
    spine_w = max(0, int(bar.get("spine_width", 0)))
    spine_rgb = _accent_rgb(style, bar)

    backdrop = _bar_backdrop(cw, band_h, top_fade_h, solid_h, bottom_fade_h, bar_color, bar_alpha, min_alpha)

    if bar["opacity"] > 0:
        rail_x = spine_x + spine_w
        _draw_fading_rails(
            backdrop, rail_x, bar_top_l, bar_bottom_l - 2, cw - rail_x,
            int(bar.get("rail_top_alpha", 0)), int(bar.get("rail_bottom_alpha", 0)),
            *_rail_colors(bar),
        )

    spine_layer = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
    if spine_w > 0 and bar["opacity"] > 0 and spine_x < cw:
        spine_alpha = int(bar.get("spine_alpha", 245))
        actual_spine_w = min(spine_w, cw - spine_x)
        spine_patch = Image.new("RGBA", (actual_spine_w, solid_h), (*spine_rgb, spine_alpha))
        spine_layer.alpha_composite(spine_patch, (spine_x, bar_top_l))

    shadow_off, text_shadow_rgba = _shadow_cfg(style)
    left_x = int(bar.get("margin_left", 84))
    right_safe_pad = int(bar.get("right_safe_pad", bar.get("margin_right", 225)))
    right_x = cw - right_safe_pad - max(0, shadow_off[0])
    max_w = max(1, right_x - left_x)

    t_cfg = style["title"]
    m_cfg = style.get("meta", {})
    tmp_draw = ImageDraw.Draw(backdrop)

    nom_title_size = int(t_cfg.get("fontsize", 54))
    nom_artist_size = int(t_cfg.get("artist_fontsize", 34))
    title_font, display_title = _fit_line_text(
        tmp_draw, fb, title, max_w, nom_title_size, int(t_cfg.get("min_fontsize", 28)),
    )
    artist_display = format_act_display_name(artist)
    artist_raw = f"by {artist_display}" if artist_display else ""
    artist_font, display_artist = _fit_line_text(
        tmp_draw, fb, artist_raw, max_w, nom_artist_size, int(t_cfg.get("artist_min_fontsize", 22)),
    )

    meta_size = int(m_cfg.get("fontsize", 28))
    counter_text = (
        f"{int(item_index)} / {int(total_items)}"
        if (
            not style.get("header")
            and item_index is not None
            and total_items is not None
            and int(total_items) > 0
        )
        else ""
    )
    meta_font = _font(fb, meta_size)
    counter_w, counter_h = _measure(tmp_draw, meta_font, counter_text)[2:] if counter_text else (0, 0)
    released_raw = f"RELEASED: {normalize_text(str(release_date))}"
    released_max_w = max(1, max_w - (counter_w + 16 if counter_text else 0))
    released_font, display_released = _fit_line_text(
        tmp_draw, fb, released_raw, released_max_w, meta_size, max(14, meta_size - 10),
    )

    nom_title_font = _font(fb, nom_title_size)
    nom_artist_font = _font(fb, nom_artist_size)
    nom_meta_font = _font(fb, meta_size)

    # Lock vertical row slots to nominal font metrics so shrinking a long title
    # or changing Hangul/Latin glyphs never shifts row baselines between clips.
    h1_slot = sum(nom_title_font.getmetrics())
    h2_slot = sum(nom_artist_font.getmetrics())
    h3_slot = sum(nom_meta_font.getmetrics())
    gap12 = 4
    gap23 = 8
    total_h = h1_slot + gap12 + h2_slot + gap23 + h3_slot
    top_slot_y = bar_top_l + max(6.0, (solid_h - total_h) / 2.0)

    row1_center_y = top_slot_y + h1_slot / 2.0
    row2_center_y = top_slot_y + h1_slot + gap12 + h2_slot / 2.0
    row3_center_y = top_slot_y + h1_slot + gap12 + h2_slot + gap23 + h3_slot / 2.0

    sh_layer = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
    sh_draw = ImageDraw.Draw(sh_layer)
    fg_layer = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
    fg_draw = ImageDraw.Draw(fg_layer)

    if display_title:
        r1_base = row1_center_y + (title_font.getmetrics()[0] - title_font.getmetrics()[1]) / 2.0
        _draw_baseline(sh_draw, left_x + shadow_off[0], r1_base + shadow_off[1],
                       display_title, title_font, text_shadow_rgba)
        _draw_baseline(fg_draw, left_x, r1_base, display_title, title_font,
                       _rgba(t_cfg.get("color", [244, 241, 234])))

    if display_artist:
        r2_base = row2_center_y + (artist_font.getmetrics()[0] - artist_font.getmetrics()[1]) / 2.0
        _draw_baseline(sh_draw, left_x + shadow_off[0], r2_base + shadow_off[1],
                       display_artist, artist_font, text_shadow_rgba)
        _draw_baseline(fg_draw, left_x, r2_base, display_artist, artist_font,
                       _rgba(t_cfg.get("artist_color", [176, 170, 184])))

    r3_base = row3_center_y + (released_font.getmetrics()[0] - released_font.getmetrics()[1]) / 2.0
    date_color = _rgba(m_cfg.get("date_color", [255, 199, 46]))
    _draw_baseline(sh_draw, left_x + shadow_off[0], r3_base + shadow_off[1],
                   display_released, released_font, text_shadow_rgba)
    _draw_baseline(fg_draw, left_x, r3_base, display_released, released_font, date_color)

    if counter_text:
        counter_x = right_x - counter_w
        c_base = row3_center_y + (meta_font.getmetrics()[0] - meta_font.getmetrics()[1]) / 2.0
        counter_color = _rgba(m_cfg.get("counter_color", [176, 170, 184]))
        _draw_baseline(sh_draw, counter_x + shadow_off[0], c_base + shadow_off[1],
                       counter_text, meta_font, text_shadow_rgba)
        _draw_baseline(fg_draw, counter_x, c_base, counter_text, meta_font, counter_color)

    base_plane = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
    base_plane.alpha_composite(backdrop, (0, 0))
    base_plane.alpha_composite(spine_layer, (0, 0))

    content_plane = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
    content_plane.alpha_composite(sh_layer, (0, 0))
    content_plane.alpha_composite(fg_layer, (0, 0))

    return {
        "cw": cw,
        "ch": ch,
        "band_top": band_top,
        "band_h": band_h,
        "bar_top_l": bar_top_l,
        "bar_bottom_l": bar_bottom_l,
        "spine_x": spine_x,
        "spine_w": spine_w,
        "rank_center_y": (bar_top + bar_bottom) / 2.0,
        "r_cfg": {"color": list(spine_rgb)},
        "bar_cfg": bar,
        "base_plane": base_plane,
        "content_plane": content_plane,
    }


def _fit_title_with_artist(draw, font_path, title, artist, sep, max_width,
                           title_start, title_min, artist_start, artist_min,
                           drop_subtitles=False):
    """
    Fit `title + sep + artist` inside `max_width` by scaling both fonts down
    together first. With `drop_subtitles`, a title that does not fit even at
    the floor size next tries itself without its trailing parenthetical
    subtitles. At the floor size a long credit is shortened next to the whole
    title (see _fit_credit_beside_title), and the title is cut with an
    ellipsis only as a last resort. Returns the fonts, title, separator and
    the credit to draw.
    """
    norm_title = normalize_text(title).strip()
    norm_artist = format_act_display_name(artist)
    norm_sep = normalize_text(sep) if norm_artist else ""

    def _run_extent(t_str, t_font, a_font, a_str=norm_artist):
        w = 0.0
        if t_str:
            w += _baseline_advance(draw, t_font, t_str)
        if a_str:
            w += _baseline_advance(draw, a_font, norm_sep)
            w += _baseline_right_extent(draw, a_font, a_str)
        elif t_str:
            w = _baseline_right_extent(draw, t_font, t_str)
        return w

    ratio = artist_start / max(1.0, float(title_start))
    t_floor = max(10, int(round(title_min)))
    a_floor = max(10, int(round(artist_min)))
    candidates = _ladder_title_variants(norm_title) if drop_subtitles else [norm_title]
    for candidate in candidates:
        t_size = int(round(title_start))
        while t_size >= t_floor:
            a_size = max(a_floor, int(round(t_size * ratio)))
            tf = _font(font_path, t_size)
            af = _font(font_path, a_size)
            if _run_extent(candidate, tf, af) <= max_width:
                return tf, af, candidate, norm_sep, norm_artist
            t_size -= 1

    tf = _font(font_path, t_floor)
    af = _font(font_path, a_floor)
    if norm_artist:
        # Share the row out so the title is never lost to a long credit.
        fit = _fit_credit_beside_title(
            norm_artist, candidates[-1], lambda a, t: _run_extent(t, tf, af, a) <= max_width,
            cut_title=norm_title)
        if fit is not None:
            return tf, af, fit[1], norm_sep, fit[0]
    display_title = ellipsize_to_fit(norm_title, lambda s: _run_extent(s, tf, af) <= max_width)
    return tf, af, display_title, norm_sep, norm_artist


def _build_vertical_hook_bar_layers(
    style, *, eyebrow_title, eyebrow_artist, headline_segments, subheadline_segments,
):
    """
    Build the bold editorial display lower-third bar layers for the opening
    #2 upset hook inside the exact `style["bar"]` safe zone (`y=1240..1466`,
    `x=84..855`). Uses `Barlow Condensed Black` display typography (2.5x larger
    than Row 2 body copy) with a crisp Seoul Rose left accent bar so the hook
    reads instantaneously while scrolling and feels distinct from the regular
    countdown rank bar.
    """
    fb = style["font_bold"]
    f_disp = _rank_font_path(style)
    cw = style.get("canvas", {}).get("width", 1080)
    ch = style.get("canvas", {}).get("height", 1920)

    bar = style["bar"]
    bar_top = int(bar["y"])
    solid_h = int(bar["solid_height"])
    fade_h = int(bar.get("fade_height", 24))
    bar_bottom = bar_top + solid_h
    top_fade_h = min(fade_h, bar_top)
    bottom_fade_h = min(fade_h, max(0, ch - bar_bottom))
    band_top = bar_top - top_fade_h
    band_h = top_fade_h + solid_h + bottom_fade_h

    bar_top_l = top_fade_h
    bar_bottom_l = top_fade_h + solid_h
    bar_color = _rgb(bar["color"])
    bar_alpha = bar["opacity"] * 255
    min_alpha = bar_alpha * bar.get("opacity_right", 1.0)
    spine_x = max(0, int(bar.get("spine_x", 0)))
    spine_w = max(0, int(bar.get("spine_width", 0)))
    spine_rgb = _accent_rgb(style, bar)

    backdrop = _bar_backdrop(cw, band_h, top_fade_h, solid_h, bottom_fade_h, bar_color, bar_alpha, min_alpha)
    if bar["opacity"] > 0:
        rail_x = spine_x + spine_w
        _draw_fading_rails(
            backdrop, rail_x, bar_top_l, bar_bottom_l - 2, cw - rail_x,
            int(bar.get("rail_top_alpha", 0)), int(bar.get("rail_bottom_alpha", 0)),
            *_rail_colors(bar),
        )

    spine_layer = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
    if spine_w > 0 and bar["opacity"] > 0 and spine_x < cw:
        spine_alpha = int(bar.get("spine_alpha", 245))
        actual_spine_w = min(spine_w, cw - spine_x)
        spine_patch = Image.new("RGBA", (actual_spine_w, solid_h), (*spine_rgb, spine_alpha))
        spine_layer.alpha_composite(spine_patch, (spine_x, bar_top_l))

    shadow_off, text_shadow_rgba = _shadow_cfg(style)
    left_x = int(bar.get("margin_left", 84))
    right_safe_pad = int(bar.get("right_safe_pad", 225))
    right_x = cw - right_safe_pad - max(0, shadow_off[0])

    # Crisp Seoul Rose left editorial accent rule framing the hook display stack.
    accent_w = 8
    accent_gap = 22
    text_x = float(left_x + accent_w + accent_gap)
    avail_w = max(1.0, right_x - text_x)

    t_cfg = style.get("title", {})
    h_cfg = style.get("hook_teaser", {})
    eyebrow_fs = int(h_cfg.get("eyebrow_fontsize", 26))
    headline_fs = int(h_cfg.get("headline_fontsize", 84))
    sub_fs = int(h_cfg.get("subheadline_fontsize", 54))

    tmp_draw = ImageDraw.Draw(backdrop)

    # Eyebrow: "<TITLE>  by <ARTIST>" (clean single line, uppercase-friendly).
    eb_title = normalize_text(eyebrow_title or "").strip()
    eb_artist = format_act_display_name(eyebrow_artist or "")
    eb_sep = "  by " if (eb_title and eb_artist) else ""
    eb_font_t, eb_font_a, eb_t_shown, eb_sep_shown, eb_a_shown = _fit_title_with_artist(
        tmp_draw, fb, eb_title, eb_artist, eb_sep or "  by ",
        avail_w, eyebrow_fs, 18, max(16, eyebrow_fs - 2), 16,
    )

    def _fit_segments(font_path, segs, start_sz, min_sz):
        norm = [(normalize_text(t), col) for t, col in (segs or ()) if t]
        if not norm:
            return _font(font_path, start_sz), []
        sz = start_sz
        while sz > min_sz:
            f = _font(font_path, sz)
            w = sum(_baseline_advance(tmp_draw, f, t) for t, _ in norm[:-1])
            w += _baseline_right_extent(tmp_draw, f, norm[-1][0])
            if w <= avail_w:
                break
            sz -= 2
        return _font(font_path, sz), norm

    head_font, head_segs = _fit_segments(f_disp, headline_segments, headline_fs, 40)
    sub_font, sub_segs = _fit_segments(f_disp, subheadline_segments, sub_fs, 28)

    # Compute exact ink heights so the 3-tier display stack centers cleanly in 226px.
    _, _, _, eb_h = _measure(tmp_draw, eb_font_t, "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    _, _, _, head_h = _measure(tmp_draw, head_font, "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789#")
    _, _, _, sub_h = _measure(tmp_draw, sub_font, "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789#?")
    gap_eb = 14 if (eb_t_shown or eb_a_shown) else 0
    gap_sub = 12 if sub_segs else 0
    total_h = (eb_h if (eb_t_shown or eb_a_shown) else 0) + gap_eb + head_h + gap_sub + (sub_h if sub_segs else 0)
    top_y = bar_top_l + max(14.0, (solid_h - total_h) / 2.0)

    sh_layer = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
    sh_draw = ImageDraw.Draw(sh_layer)
    fg_layer = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
    fg_draw = ImageDraw.Draw(fg_layer)

    # Left Seoul Rose accent bar aligned to the display stack height.
    acc_y0 = int(round(top_y - 2))
    acc_y1 = int(round(top_y + total_h + 2))
    fg_draw.rectangle([left_x, acc_y0, left_x + accent_w - 1, acc_y1], fill=(*spine_rgb, 255))

    cur_y = top_y
    if eb_t_shown or eb_a_shown:
        eb_cy = cur_y + eb_h / 2.0
        _, ref_t, _, ref_h = _measure(tmp_draw, eb_font_t, "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
        eb_base = eb_cy - ref_h / 2.0 - ref_t + eb_font_t.getmetrics()[0]
        cx = text_x
        if eb_t_shown:
            _draw_baseline(sh_draw, cx + shadow_off[0], eb_base + shadow_off[1], eb_t_shown, eb_font_t, text_shadow_rgba)
            cx += _draw_baseline(fg_draw, cx, eb_base, eb_t_shown, eb_font_t, _rgba(t_cfg.get("color", [244, 241, 234])))
        if eb_a_shown:
            _draw_baseline(sh_draw, cx + shadow_off[0], eb_base + shadow_off[1], eb_sep_shown, eb_font_a, text_shadow_rgba)
            cx += _draw_baseline(fg_draw, cx, eb_base, eb_sep_shown, eb_font_a, _rgba(t_cfg.get("separator_color", [176, 170, 184])))
            _draw_baseline(sh_draw, cx + shadow_off[0], eb_base + shadow_off[1], eb_a_shown, eb_font_a, text_shadow_rgba)
            _draw_baseline(fg_draw, cx, eb_base, eb_a_shown, eb_font_a, _rgba(t_cfg.get("artist_color", [176, 170, 184])))
        cur_y += eb_h + gap_eb

    def _draw_display_row(segs, font, row_y, row_h):
        if not segs:
            return
        row_cy = row_y + row_h / 2.0
        _, ref_t, _, ref_h = _measure(tmp_draw, font, "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789#?")
        base_y = row_cy - ref_h / 2.0 - ref_t + font.getmetrics()[0]
        rx = text_x
        for seg_t, seg_col in segs:
            _draw_baseline(sh_draw, rx + shadow_off[0], base_y + shadow_off[1], seg_t, font, text_shadow_rgba)
            rx += _draw_baseline(fg_draw, rx, base_y, seg_t, font, _rgba(seg_col))

    _draw_display_row(head_segs, head_font, cur_y, head_h)
    cur_y += head_h + gap_sub
    _draw_display_row(sub_segs, sub_font, cur_y, sub_h)

    base_plane = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
    base_plane.alpha_composite(backdrop, (0, 0))
    base_plane.alpha_composite(spine_layer, (0, 0))

    content_plane = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
    content_plane.alpha_composite(sh_layer, (0, 0))
    content_plane.alpha_composite(fg_layer, (0, 0))

    return {
        "cw": cw,
        "ch": ch,
        "band_top": band_top,
        "band_h": band_h,
        "bar_top_l": bar_top_l,
        "bar_bottom_l": bar_bottom_l,
        "spine_x": spine_x,
        "spine_w": spine_w,
        "rank_center_y": bar_top_l + solid_h / 2.0 + band_top,
        "r_cfg": style.get("rank", {"color": [255, 199, 46]}),
        "bar_cfg": bar,
        "base_plane": base_plane,
        "content_plane": content_plane,
    }


def build_hero_hook_frame_overlay(
    style, *, header_title=None, header_date=None, header_subtitle=None, total_items=None,
):
    """
    Static 1080x1920 frame overlay for the hero-crop #2 opening hook:
    smooth Stage Obsidian bottom vignette scrim blending the 1080x1000 hero
    MV cleanly into solid #0C0A12 ground below, topped by the anchored K-Total
    display header (`y=274..390`, no rank ladder, no 16:9 borders).
    """
    cw = int(style.get("canvas", {}).get("width", 1080))
    ch = int(style.get("canvas", {}).get("height", 1920))
    h_cfg = style.get("hook_teaser", {})
    bar_rgb = _rgb(style.get("bar", {}).get("color", [12, 10, 18]))
    fade_start = max(0, int(h_cfg.get("scrim_fade_start", 920)))
    solid_y = max(fade_start + 1, int(h_cfg.get("scrim_solid_y", 1340)))

    img = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    fade_h = min(ch, solid_y) - fade_start
    if fade_h > 0:
        ramp = Image.new("L", (1, fade_h), 0)
        vals = []
        denom = float(max(1, fade_h - 1))
        for i in range(fade_h):
            p = i / denom
            # Smooth ease-in-out curve so the idol's face stays clean while the lower text pops.
            a = p * p * (3.0 - 2.0 * p)
            vals.append(int(round(255 * a)))
        ramp.putdata(vals)
        fade_band = Image.new("RGBA", (cw, fade_h), (*bar_rgb, 255))
        fade_band.putalpha(ramp.resize((cw, fade_h), Image.Resampling.NEAREST))
        img.alpha_composite(fade_band, (0, fade_start))
    if solid_y < ch:
        solid_band = Image.new("RGBA", (cw, ch - solid_y), (*bar_rgb, 255))
        img.alpha_composite(solid_band, (0, solid_y))

    hdr = build_frame_overlay_image(
        style,
        header_title=header_title,
        header_date=header_date,
        total_items=total_items,
        header_subtitle=header_subtitle,
        include_borders=False,
        include_header=True,
        rank_ladder=None,
    )
    img.alpha_composite(hdr, (0, 0))
    return img


def _build_vertical_hero_hook_layers(
    style, *, eyebrow_segments, headline_segments, subheadline_segments,
):
    """
    Build the editorial hero-crop hook text layers (`x=84..855`, bottom <= 1456):
    Seoul Rose left accent spine + Pretendard eyebrow (`BTS  #2 with 3.85B views`)
    + giant Barlow Condensed Black song title (`DYNAMITE`) + punchline (`WASN'T #1`).
    `base_plane` is transparent (the Obsidian photo scrim sits on the frame overlay),
    so `render_bar_animation_from_layers(mode='exit')` swipes only the typography and
    accent spine cleanly off the hero photo before crossfading into #10.
    """
    fb = style["font_bold"]
    f_disp = _rank_font_path(style)
    cw = int(style.get("canvas", {}).get("width", 1080))
    ch = int(style.get("canvas", {}).get("height", 1920))
    bar = style["bar"]
    h_cfg = style.get("hook_teaser", {})
    spine_rgb = _accent_rgb(style, bar)
    shadow_off, text_shadow_rgba = _shadow_cfg(style)

    left_x = int(bar.get("margin_left", 84))
    right_safe_pad = int(bar.get("right_safe_pad", 225))
    right_x = cw - right_safe_pad - max(0, shadow_off[0])
    accent_w = 8
    accent_gap = 20
    text_x = float(left_x + accent_w + accent_gap)
    avail_w = max(1.0, right_x - text_x)

    band_top = max(0, int(h_cfg.get("scrim_fade_start", 920)))
    stack_bottom_canvas = min(1480, int(h_cfg.get("stack_bottom", 1456)))
    band_h = max(120, min(ch - band_top, stack_bottom_canvas - band_top + 24))

    tmp_img = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
    tmp_draw = ImageDraw.Draw(tmp_img)

    def _fit_segs(font_path, segs, start_sz, min_sz):
        norm = [(normalize_text(t), col) for t, col in (segs or ()) if t]
        if not norm:
            return _font(font_path, start_sz), []
        sz = start_sz
        while sz > min_sz:
            f = _font(font_path, sz)
            w = sum(_baseline_advance(tmp_draw, f, t) for t, _ in norm[:-1])
            w += _baseline_right_extent(tmp_draw, f, norm[-1][0])
            if w <= avail_w:
                break
            sz -= 2
        f = _font(font_path, sz)
        # Ellipsize last segment only if it still overflows at min_sz.
        prefix_w = sum(_baseline_advance(tmp_draw, f, t) for t, _ in norm[:-1])
        last_t, last_col = norm[-1]
        if prefix_w + _baseline_right_extent(tmp_draw, f, last_t) > avail_w:
            room = max(20.0, avail_w - prefix_w)
            last_t = ellipsize_to_fit(last_t, lambda s: _baseline_right_extent(tmp_draw, f, s) <= room)
            norm = [*norm[:-1], (last_t, last_col)]
        return f, norm

    eb_fs = int(h_cfg.get("eyebrow_fontsize", 28))
    head_fs = int(h_cfg.get("headline_fontsize", 148))
    head_min = int(h_cfg.get("headline_min_fontsize", 68))
    sub_fs = int(h_cfg.get("subheadline_fontsize", 136))

    eb_font, eb_segs = _fit_segs(fb, eyebrow_segments, eb_fs, 18)
    head_font, head_segs = _fit_segs(f_disp, headline_segments, head_fs, head_min)
    sub_font, sub_segs = _fit_segs(f_disp, subheadline_segments, min(sub_fs, head_font.size), 54)

    _, _, _, eb_h = _measure(tmp_draw, eb_font, "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789#")
    _, _, _, head_h = _measure(tmp_draw, head_font, "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    _, _, _, sub_h = _measure(tmp_draw, sub_font, "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789#")
    gap_eb = 18 if eb_segs else 0
    gap_sub = 12 if sub_segs else 0
    total_h = (eb_h if eb_segs else 0) + gap_eb + head_h + gap_sub + (sub_h if sub_segs else 0)
    stack_bot_l = float(stack_bottom_canvas - band_top)
    top_y = max(8.0, stack_bot_l - total_h)

    sh_layer = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
    sh_draw = ImageDraw.Draw(sh_layer)
    fg_layer = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
    fg_draw = ImageDraw.Draw(fg_layer)

    acc_y0 = int(round(top_y - 2))
    acc_y1 = int(round(top_y + total_h + 2))
    fg_draw.rectangle([left_x, acc_y0, left_x + accent_w - 1, acc_y1], fill=(*spine_rgb, 255))

    def _draw_segs_row(segs, font, row_y, row_h, ref="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789#"):
        if not segs:
            return
        row_cy = row_y + row_h / 2.0
        _, ref_t, _, ref_h = _measure(tmp_draw, font, ref)
        base_y = row_cy - ref_h / 2.0 - ref_t + font.getmetrics()[0]
        rx = text_x
        for seg_t, seg_col in segs:
            _draw_baseline(sh_draw, rx + shadow_off[0], base_y + shadow_off[1], seg_t, font, text_shadow_rgba)
            rx += _draw_baseline(fg_draw, rx, base_y, seg_t, font, _rgba(seg_col))

    cur_y = top_y
    if eb_segs:
        _draw_segs_row(eb_segs, eb_font, cur_y, eb_h)
        cur_y += eb_h + gap_eb
    _draw_segs_row(head_segs, head_font, cur_y, head_h, ref="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    cur_y += head_h + gap_sub
    _draw_segs_row(sub_segs, sub_font, cur_y, sub_h)

    base_plane = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
    content_plane = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
    content_plane.alpha_composite(sh_layer, (0, 0))
    content_plane.alpha_composite(fg_layer, (0, 0))

    return {
        "cw": cw,
        "ch": ch,
        "band_top": band_top,
        "band_h": band_h,
        "bar_top_l": int(round(top_y)),
        "bar_bottom_l": int(round(top_y + total_h)),
        "spine_x": 0,
        "spine_w": 0,
        "rank_center_y": top_y + total_h / 2.0 + band_top,
        "r_cfg": style.get("rank", {"color": [255, 199, 46]}),
        "bar_cfg": bar,
        "base_plane": base_plane,
        "content_plane": content_plane,
    }


def _build_vertical_ranked_bar_layers(
    style, *, rank, title, artist, views, view_sources=None, views_label=None, row2_segments=None,
):
    """
    Build the lower-third bar layers for ranked `vertical_stack` (9:16 Shorts):
    period-free gold rank cell at x >= 84, full-height ticked vertical divider,
    and right content block inside x <= 855 holding Row 1 (Title by ARTIST),
    Row 2 (views label and count), and Row 3 (View Sources bar + inline color-keyed percentages).
    A row's own `views_label` replaces the style's Row 2 label.
    """
    fb = style["font_bold"]
    cw = style.get("canvas", {}).get("width", 1080)
    ch = style.get("canvas", {}).get("height", 1920)

    bar = style["bar"]
    bar_top = int(bar["y"])
    solid_h = int(bar["solid_height"])
    fade_h = int(bar.get("fade_height", 24))
    bar_bottom = bar_top + solid_h
    top_fade_h = min(fade_h, bar_top)
    bottom_fade_h = min(fade_h, max(0, ch - bar_bottom))
    band_top = bar_top - top_fade_h
    band_h = top_fade_h + solid_h + bottom_fade_h

    bar_top_l = top_fade_h
    bar_bottom_l = top_fade_h + solid_h
    bar_color = _rgb(bar["color"])
    bar_alpha = bar["opacity"] * 255
    min_alpha = bar_alpha * bar.get("opacity_right", 1.0)
    spine_x = max(0, int(bar.get("spine_x", 0)))
    spine_w = max(0, int(bar.get("spine_width", 0)))
    spine_rgb = _accent_rgb(style, bar)

    backdrop = _bar_backdrop(cw, band_h, top_fade_h, solid_h, bottom_fade_h, bar_color, bar_alpha, min_alpha)
    if bar["opacity"] > 0:
        rail_x = spine_x + spine_w
        _draw_fading_rails(
            backdrop, rail_x, bar_top_l, bar_bottom_l - 2, cw - rail_x,
            int(bar.get("rail_top_alpha", 0)), int(bar.get("rail_bottom_alpha", 0)),
            *_rail_colors(bar),
        )

    spine_layer = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
    if spine_w > 0 and bar["opacity"] > 0 and spine_x < cw:
        spine_alpha = int(bar.get("spine_alpha", 245))
        actual_spine_w = min(spine_w, cw - spine_x)
        spine_patch = Image.new("RGBA", (actual_spine_w, solid_h), (*spine_rgb, spine_alpha))
        spine_layer.alpha_composite(spine_patch, (spine_x, bar_top_l))

    shadow_off, text_shadow_rgba = _shadow_cfg(style)
    left_x = int(bar.get("margin_left", 84))
    right_safe_pad = int(bar.get("right_safe_pad", 225))
    right_x = cw - right_safe_pad - max(0, shadow_off[0])

    r_cfg = style.get("rank", {"fontsize": 70, "color": [255, 199, 46]})
    d_cfg = style.get("divider", {"gap_left": 20, "gap_right": 22, "width": 2, "color": [244, 241, 234], "alpha": 96, "tick_alpha": 145})
    t_cfg = style["title"]
    v_cfg = style.get("views", {"label": "VIEWS:", "fontsize": 32, "min_fontsize": 22, "value_gap": 10, "label_color": [176, 170, 184], "value_color": [255, 199, 46]})
    vs_cfg = style.get("view_sources", {})

    tmp_draw = ImageDraw.Draw(backdrop)
    rank_font = _font(_rank_font_path(style), int(r_cfg.get("fontsize", 70)))
    rank_text = normalize_text(rank).strip() if isinstance(rank, str) else f"{int(rank)}"
    rank_digits = max(2, len(rank_text))
    max_rank_w = max(_text_w(tmp_draw, rank_font, d * rank_digits) for d in "0123456789")
    rank_w = _text_w(tmp_draw, rank_font, rank_text)

    d_w = int(d_cfg.get("width", 2))
    div_gap_left = int(d_cfg.get("gap_left", d_cfg.get("gap", 20)))
    div_gap_right = int(d_cfg.get("gap_right", d_cfg.get("gap", 22)))
    div_x = int(round(left_x + max_rank_w + div_gap_left))
    text_x = float(div_x + d_w + div_gap_right)
    avail_w = max(1.0, right_x - text_x)

    rank_center_y = bar_top_l + solid_h / 2.0
    div_top = bar_top_l + 22
    div_bot = bar_bottom_l - 22

    # Row 1: Song title + "  by  " + ARTIST.
    title_font, artist_font, display_title, sep_text, artist_text = _fit_title_with_artist(
        tmp_draw, fb, title, artist,
        t_cfg.get("separator", "  by  "),
        avail_w,
        int(t_cfg.get("fontsize", 44)),
        int(t_cfg.get("min_fontsize", 24)),
        int(t_cfg.get("artist_fontsize", 28)),
        int(t_cfg.get("artist_min_fontsize", 18)),
    )

    # Row 2: either colored custom callout segments (e.g. `ONLY #2 - WHO BEAT IT?`)
    # or `<label> <views>`.
    norm_row2_segs = [
        (normalize_text(seg_text), seg_color)
        for seg_text, seg_color in (row2_segments or ())
        if seg_text
    ]
    v_gap = int(v_cfg.get("value_gap", 10))
    v_size = int(v_cfg.get("fontsize", 32))
    v_floor = int(v_cfg.get("min_fontsize", 22))
    if norm_row2_segs:
        while v_size > v_floor:
            vf = _font(fb, v_size)
            row2_w = sum(_baseline_advance(tmp_draw, vf, seg_t) for seg_t, _ in norm_row2_segs[:-1])
            row2_w += _baseline_right_extent(tmp_draw, vf, norm_row2_segs[-1][0])
            if row2_w <= avail_w:
                break
            v_size -= 1
        views_font = _font(fb, v_size)
    else:
        views_label = normalize_text(views_label or v_cfg.get("label", "VIEWS:")).strip()
        views_value = f"{int(views):,}"
        while v_size > v_floor:
            vf = _font(fb, v_size)
            row2_w = _baseline_advance(tmp_draw, vf, views_label) + v_gap + _baseline_right_extent(tmp_draw, vf, views_value)
            if row2_w <= avail_w:
                break
            v_size -= 1
        views_font = _font(fb, v_size)

    parsed_sources = mv_filter.parse_view_sources(view_sources)

    # Lock Row 1 / Row 2 / Row 3 vertical rhythm across ranks 10..1.
    nom_title_font = _font(fb, int(t_cfg.get("fontsize", 44)))
    nom_views_font = _font(fb, int(v_cfg.get("fontsize", 32)))
    h1_slot = sum(nom_title_font.getmetrics())
    h2_slot = sum(nom_views_font.getmetrics())
    bar_h = int(vs_cfg.get("bar_height", 10))
    bar_legend_gap = int(vs_cfg.get("bar_legend_gap", 12))
    nom_leg_h = sum(_font(fb, int(vs_cfg.get("value_fontsize", 21))).getmetrics())
    row3_h = (bar_h + bar_legend_gap + nom_leg_h) if parsed_sources else 0
    gap12 = 10
    gap23 = 18 if parsed_sources else 0
    total_h = h1_slot + gap12 + h2_slot + gap23 + row3_h
    top_y = bar_top_l + max(10.0, (solid_h - total_h) / 2.0)

    row1_center_y = top_y + h1_slot / 2.0
    row2_center_y = top_y + h1_slot + gap12 + h2_slot / 2.0
    row3_bar_y0 = int(round(top_y + h1_slot + gap12 + h2_slot + gap23))
    row3_leg_cy = row3_bar_y0 + bar_h + bar_legend_gap + nom_leg_h / 2.0

    sh_layer = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
    sh_draw = ImageDraw.Draw(sh_layer)
    fg_layer = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
    fg_draw = ImageDraw.Draw(fg_layer)

    # Left period-free gold rank cell.
    rank_x = left_x + (max_rank_w - rank_w) / 2.0
    _draw_fixed_centered_text(
        sh_draw, rank_x + shadow_off[0], rank_center_y + shadow_off[1],
        rank_text, rank_font, text_shadow_rgba, ref_text="0",
    )
    _draw_fixed_centered_text(
        fg_draw, rank_x, rank_center_y,
        rank_text, rank_font, _rgba(r_cfg.get("color", [255, 199, 46])), ref_text="0",
    )

    # Row 1: Title + by + ARTIST.
    r1_base = row1_center_y + (title_font.getmetrics()[0] - title_font.getmetrics()[1]) / 2.0
    cx = text_x
    if display_title:
        _draw_baseline(sh_draw, cx + shadow_off[0], r1_base + shadow_off[1], display_title, title_font, text_shadow_rgba)
        cx += _draw_baseline(fg_draw, cx, r1_base, display_title, title_font, _rgba(t_cfg.get("color", [244, 241, 234])))
    if artist_text:
        _draw_baseline(sh_draw, cx + shadow_off[0], r1_base + shadow_off[1], sep_text, artist_font, text_shadow_rgba)
        cx += _draw_baseline(fg_draw, cx, r1_base, sep_text, artist_font, _rgba(t_cfg.get("separator_color", [176, 170, 184])))
        _draw_baseline(sh_draw, cx + shadow_off[0], r1_base + shadow_off[1], artist_text, artist_font, text_shadow_rgba)
        _draw_baseline(fg_draw, cx, r1_base, artist_text, artist_font, _rgba(t_cfg.get("artist_color", [176, 170, 184])))

    # Row 2: callout segments or <label> <views>.
    r2_base = row2_center_y + (views_font.getmetrics()[0] - views_font.getmetrics()[1]) / 2.0
    if norm_row2_segs:
        rx = text_x
        for seg_text, seg_color in norm_row2_segs:
            _draw_baseline(sh_draw, rx + shadow_off[0], r2_base + shadow_off[1], seg_text, views_font, text_shadow_rgba)
            rx += _draw_baseline(fg_draw, rx, r2_base, seg_text, views_font, _rgba(seg_color))
    else:
        _draw_baseline(sh_draw, text_x + shadow_off[0], r2_base + shadow_off[1], views_label, views_font, text_shadow_rgba)
        lbl_w = _draw_baseline(fg_draw, text_x, r2_base, views_label, views_font, _rgba(v_cfg.get("label_color", [176, 170, 184])))
        vx = text_x + lbl_w + v_gap
        _draw_baseline(sh_draw, vx + shadow_off[0], r2_base + shadow_off[1], views_value, views_font, text_shadow_rgba)
        _draw_baseline(fg_draw, vx, r2_base, views_value, views_font, _rgba(v_cfg.get("value_color", [255, 199, 46])))

    # Row 3: Full-width segmented View Sources proportion bar + inline color-keyed percentages.
    vs_bar_bbox = None
    if parsed_sources and vs_cfg.get("colors"):
        src_colors = vs_cfg["colors"]
        bar_w = int(math.floor(avail_w))
        bar_gap = int(vs_cfg.get("bar_gap", 2))
        min_slice_w = int(vs_cfg.get("min_slice_width", 6))
        seg_widths = _allocate_bar_segment_widths(
            [pct for _, pct in parsed_sources], bar_w, bar_gap, min_slice_w,
        )
        bar_x0 = int(round(text_x))
        bar_y0 = row3_bar_y0
        bar_y1 = bar_y0 + bar_h - 1
        bx_cur = bar_x0
        for (bucket, _), seg_w in zip(parsed_sources, seg_widths):
            col_rgb = _rgb(src_colors[bucket])
            sh_draw.rectangle(
                [bx_cur + shadow_off[0], bar_y0 + shadow_off[1], bx_cur + seg_w - 1 + shadow_off[0], bar_y1 + shadow_off[1]],
                fill=(0, 0, 0, 150),
            )
            fg_draw.rectangle([bx_cur, bar_y0, bx_cur + seg_w - 1, bar_y1], fill=(*col_rgb, 255))
            bx_cur += seg_w + bar_gap
        vs_bar_bbox = (bar_x0, bar_y0, bar_x0 + bar_w, bar_y1 + 1)

        swatch_sz = int(vs_cfg.get("swatch_size", 8))
        swatch_gap = int(vs_cfg.get("swatch_gap", 6))
        label_gap = int(vs_cfg.get("label_gap", 5))
        item_gap = int(vs_cfg.get("item_gap", 18))
        min_item_gap = int(vs_cfg.get("min_item_gap", 10))
        lbl_size = int(vs_cfg.get("label_fontsize", 20))
        val_size = int(vs_cfg.get("value_fontsize", 21))
        min_fsize = int(vs_cfg.get("min_fontsize", 14))

        def _legend_width(it_gap, l_sz, v_sz):
            fl = _font(fb, l_sz)
            fv = _font(fb, v_sz)
            w_tot = 0.0
            for idx, (bucket, pct) in enumerate(parsed_sources):
                w_tot += swatch_sz + swatch_gap + _text_w(tmp_draw, fl, bucket) + label_gap + _text_w(tmp_draw, fv, f"{pct}%")
                if idx < len(parsed_sources) - 1:
                    w_tot += it_gap
            return w_tot

        while item_gap > min_item_gap and _legend_width(item_gap, lbl_size, val_size) > avail_w:
            item_gap -= 2
        while lbl_size > min_fsize and _legend_width(item_gap, lbl_size, val_size) > avail_w:
            lbl_size -= 1
            val_size = max(min_fsize, val_size - 1)

        f_src_lbl = _font(fb, lbl_size)
        f_src_val = _font(fb, val_size)
        neutral_rgba = _rgba(vs_cfg.get("label_color", [176, 170, 184]))
        lx = float(bar_x0)
        sw_y0 = int(round(row3_leg_cy - swatch_sz / 2.0))
        sw_y1 = sw_y0 + swatch_sz - 1
        for bucket, pct in parsed_sources:
            col_rgb = _rgb(src_colors[bucket])
            sx = int(round(lx))
            sh_draw.rectangle(
                [sx + shadow_off[0], sw_y0 + shadow_off[1], sx + swatch_sz - 1 + shadow_off[0], sw_y1 + shadow_off[1]],
                fill=(0, 0, 0, 165),
            )
            fg_draw.rectangle([sx, sw_y0, sx + swatch_sz - 1, sw_y1], fill=(*col_rgb, 255))
            lx += swatch_sz + swatch_gap

            _draw_fixed_centered_text(
                sh_draw, lx + shadow_off[0], row3_leg_cy + shadow_off[1],
                bucket, f_src_lbl, text_shadow_rgba,
            )
            lw = _draw_fixed_centered_text(fg_draw, lx, row3_leg_cy, bucket, f_src_lbl, neutral_rgba)
            lx += lw + label_gap

            pct_txt = f"{pct}%"
            _draw_fixed_centered_text(
                sh_draw, lx + shadow_off[0], row3_leg_cy + shadow_off[1],
                pct_txt, f_src_val, text_shadow_rgba, ref_text="0123456789%",
            )
            pw = _draw_fixed_centered_text(
                fg_draw, lx, row3_leg_cy, pct_txt, f_src_val, (*col_rgb, 255), ref_text="0123456789%",
            )
            lx += pw + item_gap

    base_plane = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
    base_plane.alpha_composite(backdrop, (0, 0))
    base_plane.alpha_composite(spine_layer, (0, 0))

    content_plane = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
    _draw_divider_on(content_plane, div_x, div_top, div_bot, d_cfg)
    content_plane.alpha_composite(sh_layer, (0, 0))
    content_plane.alpha_composite(fg_layer, (0, 0))

    return {
        "cw": cw,
        "ch": ch,
        "band_top": band_top,
        "band_h": band_h,
        "bar_top_l": bar_top_l,
        "bar_bottom_l": bar_bottom_l,
        "spine_x": spine_x,
        "spine_w": spine_w,
        "divider_x": div_x,
        "view_sources_bar_bbox": vs_bar_bbox,
        "rank_center_y": (bar_top + bar_bottom) / 2.0,
        "r_cfg": {"color": list(spine_rgb)},
        "bar_cfg": bar,
        "base_plane": base_plane,
        "content_plane": content_plane,
    }


def _allocate_bar_segment_widths(
    percentages: list[int | str], total_width: int, gap: int, min_width: int,
) -> list[int]:
    """Allocate integer pixel widths for non-zero View Sources bar segments."""
    n = len(percentages)
    if n == 0 or total_width <= 0:
        return []
    usable = max(n, total_width - gap * (n - 1))
    floor_w = min(min_width, max(1, usable // n))
    numeric = [0 if pct == mv_filter.VIEW_SOURCE_SUB_ONE else int(pct) for pct in percentages]
    raw = [floor_w if pct <= 0 else max(floor_w, int(round(usable * (pct / 100.0)))) for pct in numeric]
    diff = usable - sum(raw)
    if diff != 0:
        # Adjust widest >= 1% segments first so <1% buckets keep their subtle sliver width.
        adjustable = [i for i, pct in enumerate(numeric) if pct > 0] or list(range(n))
        order = sorted(adjustable, key=lambda i: (-raw[i], i))
        step = 1 if diff > 0 else -1
        rem = abs(diff)
        # Segments at the floor width always fit the track, so a shrink finds a wider segment until it fits.
        while rem > 0 and (movable := [i for i in order if step > 0 or raw[i] > floor_w]):
            for pos in movable[:rem]:
                raw[pos] += step
            rem -= len(movable[:rem])
    return raw


_YEAR_TAG_BG_RGBA = (24, 17, 36, 255)
_YEAR_TAG_SPINE_RGBA = (255, 46, 122, 255)
_YEAR_TAG_FRAME_RGBA = (42, 33, 62, 255)
_YEAR_TAG_TEXT_RGBA = (244, 241, 234, 255)


def _draw_year_tag(layer_rgba, tag_box, year_text, year_font, shadow_off, text_shadow_rgba):
    """Draw the flat Velvet Plum year tag with a Seoul Rose spine and a hairline frame inside `tag_box`."""
    x0, y0, x1, y1 = tag_box
    gold_w = 6
    border = 2
    sh_ox, sh_oy = int(shadow_off[0]), int(shadow_off[1])

    sh_layer = Image.new("RGBA", layer_rgba.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh_layer).rectangle(
        [x0 + sh_ox, y0 + sh_oy, x1 - 1 + sh_ox, y1 - 1 + sh_oy],
        fill=(0, 0, 0, 155),
    )
    layer_rgba.alpha_composite(sh_layer, (0, 0))

    plate = Image.new("RGBA", layer_rgba.size, (0, 0, 0, 0))
    pd = ImageDraw.Draw(plate)
    pd.rectangle([x0, y0, x1 - 1, y1 - 1], fill=_YEAR_TAG_BG_RGBA)
    # Crisp 2 px hairline framing on top, right, and bottom edges.
    pd.rectangle([x0 + gold_w, y0, x1 - 1, y0 + border - 1], fill=_YEAR_TAG_FRAME_RGBA)
    pd.rectangle([x0 + gold_w, y1 - border, x1 - 1, y1 - 1], fill=_YEAR_TAG_FRAME_RGBA)
    pd.rectangle([x1 - border, y0, x1 - 1, y1 - 1], fill=_YEAR_TAG_FRAME_RGBA)
    # Flat Seoul Rose left spine echoing the main bar spine.
    pd.rectangle([x0, y0, x0 + gold_w - 1, y1 - 1], fill=_YEAR_TAG_SPINE_RGBA)
    layer_rgba.alpha_composite(plate, (0, 0))

    inner_x0 = x0 + gold_w
    inner_x1 = x1 - border
    inner_cx = (inner_x0 + inner_x1) / 2.0
    inner_cy = (y0 + y1) / 2.0

    tmp_draw = ImageDraw.Draw(layer_rgba)
    text_w = _measure(tmp_draw, year_font, year_text)[2]
    tx = inner_cx - text_w / 2.0
    txt_sh = Image.new("RGBA", layer_rgba.size, (0, 0, 0, 0))
    _draw_fixed_centered_text(
        ImageDraw.Draw(txt_sh), tx + sh_ox, inner_cy + max(2, sh_oy - 1),
        year_text, year_font, text_shadow_rgba, ref_text="0",
    )
    layer_rgba.alpha_composite(txt_sh, (0, 0))
    _draw_fixed_centered_text(
        ImageDraw.Draw(layer_rgba), tx, inner_cy,
        year_text, year_font, _YEAR_TAG_TEXT_RGBA, ref_text="0",
    )


def _build_bar_layers(style, *, rank, title, artist, peak, release_date, months_on_chart,
                      views, views_gained=None, rank_change="", ranked=True,
                      item_index=None, total_items=None, view_sources=None, act=None,
                      views_label=None, chart_year=None):
    """
    Pre-render the bar into a backdrop+spine plane (`base_plane`) and a
    text+rank+divider plane (`content_plane`) plus geometry metadata so static
    holds and horizontal side-swipe transitions share pixel-identical layout.
    """
    if is_vertical_stack(style):
        if ranked:
            return _build_vertical_ranked_bar_layers(
                style,
                rank=rank,
                title=title,
                artist=artist,
                views=views,
                view_sources=view_sources,
                views_label=views_label,
            )
        return _build_vertical_bar_layers(
            style,
            title=title,
            artist=artist,
            release_date=release_date,
            item_index=item_index,
            total_items=total_items,
        )
    fb = style["font_bold"]
    cw = style.get("canvas", {}).get("width", 1920)
    ch = style.get("canvas", {}).get("height", 1080)

    year_tag_text = normalize_text(str(chart_year)).strip() if chart_year is not None else ""
    has_year_tag = bool(year_tag_text)
    show_scoreboard = ranked or has_year_tag

    bar = style["bar"]
    solid_h = bar["solid_height"] if show_scoreboard else bar.get("unranked_solid_height", bar["solid_height"])
    fade_h = bar["fade_height"]
    bottom_margin = bar.get("bottom_margin", 0)
    bar_bottom = ch - bottom_margin
    bar_top = bar_bottom - solid_h
    fade_top = bar_top - fade_h
    bottom_fade_h = min(fade_h, bottom_margin)
    band_top = fade_top
    band_h = (bar_bottom + bottom_fade_h) - band_top

    bar_top_l = bar_top - band_top
    bar_bottom_l = bar_bottom - band_top
    bar_color = _rgb(bar["color"])
    bar_alpha = bar["opacity"] * 255
    min_alpha = bar_alpha * bar.get("opacity_right", 1.0)

    # ── Backdrop layer (bar gradient fades + subtle rank panel + fading rails) ──
    backdrop = _bar_backdrop(cw, band_h, fade_h, solid_h, bottom_fade_h, bar_color, bar_alpha, min_alpha)

    left_x = bar["margin_left"]
    right_x = cw - bar["margin_right"]
    content_top = bar_top_l + bar["padding_top"]
    content_bottom = bar_bottom_l - bar["padding_bottom"]

    tmp_draw = ImageDraw.Draw(backdrop)
    r = style["rank"]
    d = style["divider"]
    t = style["title"]
    shadow_off = r["shadow_offset"]
    text_shadow_rgba = (*_rgb(r["shadow_color"]), r["shadow_alpha"])
    vs_cfg = style.get("view_sources", {})
    spine_w = bar.get("spine_width", 0)

    rank_font = None
    rank_text = ""
    rank_w = 0
    max_rank_w = 0
    move_col_w = 0
    rank_col_x0 = 0
    move_col_x0 = 0
    div1_x = None
    div2_x = None
    year_font = None
    year_tag_w = 0
    year_tag_h = 50
    year_tag_box_local = None
    if has_year_tag:
        rank_font = _font(_rank_font_path(style), r["fontsize"])
        rank_text = f"{rank}"
        rank_w = _measure(tmp_draw, rank_font, rank_text)[2]
        year_font = _font(fb, 36)
        max_year_w = max(_text_w(tmp_draw, year_font, d * 4) for d in "0123456789")
        actual_year_w = _text_w(tmp_draw, year_font, year_tag_text)
        year_tag_w = max(138, max(max_year_w, actual_year_w) + 40)
        max_rank_w = max(year_tag_w, max(_text_w(tmp_draw, rank_font, d * 2) for d in "0123456789"))

        d_w = int(d["width"])
        pad_rank = 28
        gap_after_div2 = 28
        rank_col_x0 = spine_w + pad_rank
        div2_x = rank_col_x0 + max_rank_w + pad_rank
        text_x = div2_x + d_w + gap_after_div2

        badge_clearance = int(vs_cfg.get("badge_clearance", 36))
        if "badge" in style:
            _, badge_x, _ = badge_geometry(style)
            max_right_x = min(right_x, badge_x - badge_clearance)
        else:
            max_right_x = right_x - t.get("max_width_reserve", 0)
        max_right_x -= max(0, shadow_off[0])
        max_title_w = max(1, max_right_x - text_x)
    elif ranked:
        rank_font = _font(_rank_font_path(style), r["fontsize"])
        rank_text = f"{rank}"
        rank_w = _measure(tmp_draw, rank_font, rank_text)[2]
        rc = style["rank_change"]
        max_rank_w, move_col_w = _fixed_rank_panel_metrics(tmp_draw, fb, r, rc, d, _rank_font_path(style))
        rc_dir, rc_amount = _parse_rank_change(rank_change)
        rc_img = _render_rank_change_mark(fb, rc, rc_dir, rc_amount)

        d_w = int(d["width"])
        pad_rank = 28
        pad_move = 20
        gap_after_div2 = 28
        rank_col_x0 = spine_w + pad_rank
        div1_x = rank_col_x0 + max_rank_w + pad_rank
        move_col_x0 = div1_x + d_w + pad_move
        div2_x = move_col_x0 + move_col_w + pad_move
        text_x = div2_x + d_w + gap_after_div2

        # Enforce one shared badge-clearance right boundary across all three info rows.
        badge_clearance = int(vs_cfg.get("badge_clearance", 36))
        if "badge" in style:
            _, badge_x, _ = badge_geometry(style)
            max_right_x = min(right_x, badge_x - badge_clearance)
        else:
            max_right_x = right_x - t.get("max_width_reserve", 0)
        max_right_x -= max(0, shadow_off[0])
        max_title_w = max(1, max_right_x - text_x)
    else:
        text_x = left_x
        max_right_x = right_x - max(0, shadow_off[0])
        max_title_w = max(1, max_right_x - text_x)

    title_font = _font(fb, t["fontsize"])
    artist_font = _font(fb, t["artist_fontsize"])
    row1_title_font = title_font
    row1_artist_font = artist_font
    if act is not None:
        row1_primary = format_act_display_name(act.get("name"))
        row1_sep = t.get("featured_prefix", "  FEATURING ")
        raw_featured = normalize_text(act.get("featured_title") or "")
        if raw_featured:
            sep_adv = _baseline_advance(tmp_draw, artist_font, row1_sep)
            min_feat_w = _baseline_right_extent(tmp_draw, artist_font, '"…"')
            primary_limit = max(1.0, max_title_w - sep_adv - min_feat_w)
            if _baseline_advance(tmp_draw, title_font, row1_primary) > primary_limit:
                row1_primary = ellipsize_to_fit(
                    row1_primary, lambda s: _baseline_advance(tmp_draw, title_font, s) <= primary_limit)
            primary_adv = _baseline_advance(tmp_draw, title_font, row1_primary)
            feat_budget = max(0.0, max_title_w - primary_adv - sep_adv)
            row1_secondary = f'"{raw_featured}"'
            if _baseline_right_extent(tmp_draw, artist_font, row1_secondary) > feat_budget:
                trimmed_feat = ellipsize_to_fit(
                    raw_featured, lambda s: _baseline_right_extent(tmp_draw, artist_font, f'"{s}"') <= feat_budget)
                row1_secondary = f'"{trimmed_feat}"'
        else:
            row1_sep = ""
            row1_secondary = ""
            if _baseline_right_extent(tmp_draw, title_font, row1_primary) > max_title_w:
                row1_primary = ellipsize_to_fit(
                    row1_primary, lambda s: _baseline_right_extent(tmp_draw, title_font, s) <= max_title_w)
    else:
        row1_sep = t["separator"]
        row1_secondary = format_act_display_name(artist)
        fixed_w = _text_w(tmp_draw, artist_font, row1_sep) + _text_w(tmp_draw, artist_font, row1_secondary)

        row1_primary = normalize_text(title)
        if _text_w(tmp_draw, title_font, row1_primary) + fixed_w > max_title_w:
            # Shrink title and artist together, then drop a trailing subtitle,
            # and cut only as a last resort. Row slots stay on the nominal font.
            row1_title_font, row1_artist_font, row1_primary, _, row1_secondary = _fit_title_with_artist(
                tmp_draw, fb, row1_primary, row1_secondary, row1_sep, max_title_w,
                t["fontsize"], t.get("min_fontsize", 44),
                t["artist_fontsize"], t.get("artist_min_fontsize", 28),
                drop_subtitles=True,
            )

    st = style["stats"]
    parsed_sources = mv_filter.parse_view_sources(view_sources) if show_scoreboard else []

    values = {
        "released": release_date,
        "peak":     peak,
        "months":   months_on_chart,
        "views":    f"{int(views):,}",
    }
    if act is not None:
        debut_year = act.get("debut_year")
        values["debut"] = str(debut_year) if debut_year is not None and str(debut_year).strip() else "-"
        songs_count = act.get("songs")
        values["songs"] = f"{int(songs_count):,}" if songs_count is not None else "-"
    if has_year_tag:
        stat_items = [item for item in st["items"] if item["key"] in ("released", "views")]
    elif ranked:
        stat_items = st["items"]
    else:
        stat_items = [item for item in st["items"] if item["key"] == "released"]
    row_views_label = normalize_text(views_label).strip() if show_scoreboard and views_label else ""
    if row_views_label:
        stat_items = [{**item, "label": row_views_label} if item["key"] == "views" else item for item in stat_items]
    avail_row_w = max(1.0, max_right_x - text_x)
    stats_fs, stats_group_gap, stats_value_gap = _fixed_stat_row_layout(
        tmp_draw, fb, st, stat_items, avail_row_w, ranked=show_scoreboard,
    )
    label_font = _font(fb, stats_fs)
    value_font = _font(fb, stats_fs)
    delta_font = _font(fb, stats_fs)

    title_h = sum(title_font.getmetrics())
    value_h = sum(value_font.getmetrics())
    if show_scoreboard and solid_h >= 220:
        row1_y = bar_top_l + 22
        row1_baseline = row1_y + title_font.getmetrics()[0]
        row2_y = bar_top_l + 100
        row2_baseline = row2_y + value_font.getmetrics()[0]
        row3_cy = bar_top_l + 198
        rank_center_y = bar_top_l + 155.0 if has_year_tag else (bar_top_l + solid_h / 2.0)
        div1_top, div1_bot = rank_center_y - 50, rank_center_y + 50
        div2_top, div2_bot = bar_top_l + 24, bar_bottom_l - 24
    else:
        block_h = title_h + style["row_gap"] + value_h
        row1_y = content_top + max(0, (content_bottom - content_top - block_h) / 2)
        row1_baseline = row1_y + title_font.getmetrics()[0]
        row2_y = row1_y + title_h + style["row_gap"]
        row2_baseline = row2_y + value_font.getmetrics()[0]
        block_bottom = row2_y + value_h
        row3_cy = None
        rank_center_y = bar_top_l + solid_h / 2.0 if show_scoreboard else (row1_y + block_bottom) / 2.0
        half_short = min(50.0, max(12.0, (solid_h - 16) / 2.0))
        div1_top, div1_bot = rank_center_y - half_short, rank_center_y + half_short
        div2_top, div2_bot = row1_y, block_bottom

    # Composite subtle rank panel and fading top/bottom rails onto backdrop.
    if bar["opacity"] > 0:
        acc = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
        ad = ImageDraw.Draw(acc)
        panel_alpha = bar.get("rank_panel_alpha", 0)
        if show_scoreboard and panel_alpha > 0:
            panel_rgb = _rgb(bar.get("rank_panel_color", [24, 17, 36]))
            ad.rectangle([spine_w, bar_top_l, int(div2_x), bar_bottom_l], fill=(*panel_rgb, panel_alpha))
        _draw_fading_rails(
            acc, spine_w, bar_top_l, bar_bottom_l - 2, cw - spine_w,
            bar.get("rail_top_alpha", 0), bar.get("rail_bottom_alpha", 0),
            *_rail_colors(bar),
        )
        backdrop.alpha_composite(acc, (0, 0))

    # ── Spine layer (accent left edge anchor) ───────────────────────────────
    spine_layer = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
    if spine_w > 0 and bar["opacity"] > 0:
        spine_alpha = bar.get("spine_alpha", 245)
        ImageDraw.Draw(spine_layer).rectangle(
            [0, bar_top_l, spine_w, bar_bottom_l],
            fill=(*_rgb(bar.get("spine_color", r["color"])), spine_alpha),
        )

    # ── Rank + year tag / movement chevron layer ────────────────────────────
    rank_layer = None
    if has_year_tag:
        rank_layer = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
        cell_cx = rank_col_x0 + max_rank_w / 2.0
        tag_x0 = int(round(cell_cx - year_tag_w / 2.0))
        tag_y0 = int(round(bar_top_l + 50))
        year_tag_box_local = (tag_x0, tag_y0, tag_x0 + year_tag_w, tag_y0 + year_tag_h)
        _draw_year_tag(
            rank_layer, year_tag_box_local, year_tag_text, year_font, shadow_off, text_shadow_rgba,
        )
        sh_layer = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
        rank_x = rank_col_x0 + (max_rank_w - rank_w) / 2.0
        _draw_fixed_centered_text(
            ImageDraw.Draw(sh_layer), rank_x + shadow_off[0], rank_center_y + shadow_off[1],
            rank_text, rank_font, text_shadow_rgba, ref_text="0",
        )
        rank_layer.alpha_composite(sh_layer, (0, 0))
        _draw_fixed_centered_text(
            ImageDraw.Draw(rank_layer), rank_x, rank_center_y,
            rank_text, rank_font, _rgba(r["color"]), ref_text="0",
        )
    elif ranked:
        rank_layer = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
        sh_layer = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
        rank_x = rank_col_x0 + (max_rank_w - rank_w) / 2.0
        _draw_fixed_centered_text(
            ImageDraw.Draw(sh_layer), rank_x + shadow_off[0], rank_center_y + shadow_off[1],
            rank_text, rank_font, text_shadow_rgba, ref_text="0",
        )
        rank_layer.alpha_composite(sh_layer, (0, 0))
        _draw_fixed_centered_text(
            ImageDraw.Draw(rank_layer), rank_x, rank_center_y,
            rank_text, rank_font, _rgba(r["color"]), ref_text="0",
        )
        lane_left = div1_x + int(d["width"])
        lane_w = div2_x - lane_left
        if rc_img.width <= move_col_w:
            rc_x = int(round(move_col_x0 + (move_col_w - rc_img.width) / 2.0))
        else:
            rc_x = int(round(lane_left + max(2.0, (lane_w - rc_img.width) / 2.0)))
            rc_x = min(rc_x, int(round(div2_x - 2 - rc_img.width)))
        rc_y = int(round(rank_center_y - rc_img.height / 2.0))
        rank_layer.alpha_composite(rc_img, (rc_x, rc_y))

    # ── Row 1 layer: title + "by" + artist (or act name + FEATURING) ────────
    row1_layer = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
    r1_sh = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
    r1_sh_draw = ImageDraw.Draw(r1_sh)
    tw_sh = _draw_baseline(r1_sh_draw, text_x + shadow_off[0], row1_baseline + shadow_off[1], row1_primary, row1_title_font, text_shadow_rgba)
    sw_sh = _draw_baseline(r1_sh_draw, text_x + tw_sh + shadow_off[0], row1_baseline + shadow_off[1], row1_sep, row1_artist_font, text_shadow_rgba) if row1_sep else 0.0
    if row1_secondary:
        _draw_baseline(r1_sh_draw, text_x + tw_sh + sw_sh + shadow_off[0], row1_baseline + shadow_off[1], row1_secondary, row1_artist_font, text_shadow_rgba)
    row1_layer.alpha_composite(r1_sh, (0, 0))

    r1_draw = ImageDraw.Draw(row1_layer)
    tw = _draw_baseline(r1_draw, text_x, row1_baseline, row1_primary, row1_title_font, _rgba(t["color"]))
    sep_x = text_x + tw
    sw = _draw_baseline(r1_draw, sep_x, row1_baseline, row1_sep, row1_artist_font, _rgba(t["separator_color"])) if row1_sep else 0.0
    if row1_secondary:
        _draw_baseline(r1_draw, sep_x + sw, row1_baseline, row1_secondary, row1_artist_font, _rgba(t["artist_color"]))

    # ── Row 2 layer: stats ──────────────────────────────────────────────────
    row2_layer = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
    r2_sh = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
    r2_sh_draw = ImageDraw.Draw(r2_sh)
    r2_fg = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
    r2_draw = ImageDraw.Draw(r2_fg)
    cx = float(text_x)
    for item in stat_items:
        key = item["key"]
        value_text = str(values[key])
        _draw_baseline(r2_sh_draw, cx + shadow_off[0], row2_baseline + shadow_off[1], item["label"], label_font, text_shadow_rgba)
        lw = _draw_baseline(r2_draw, cx, row2_baseline, item["label"], label_font, _rgba(st["label_color"]))
        cx += lw + stats_value_gap

        _draw_baseline(r2_sh_draw, cx + shadow_off[0], row2_baseline + shadow_off[1], value_text, value_font, text_shadow_rgba)
        vw = _draw_baseline(r2_draw, cx, row2_baseline, value_text, value_font, _rgba(item["value_color"]))
        col_w = max(vw, _fixed_stat_value_width(r2_draw, value_font, key)) if show_scoreboard else vw
        cx += col_w

        if ranked and not has_year_tag and key == "views" and views_gained is not None:
            sign = "+" if views_gained >= 0 else ""
            delta_text = f" ({sign}{views_gained:,})"
            delta_color = st["delta_color_up"] if views_gained >= 0 else st["delta_color_down"]
            _draw_baseline(r2_sh_draw, cx + shadow_off[0], row2_baseline + shadow_off[1], delta_text, delta_font, text_shadow_rgba)
            dw = _draw_baseline(r2_draw, cx, row2_baseline, delta_text, delta_font, _rgba(delta_color))
            cx += dw
        cx += stats_group_gap
    row2_layer.alpha_composite(r2_sh, (0, 0))
    row2_layer.alpha_composite(r2_fg, (0, 0))

    # ── Row 3 layer: View Sources segmented bar and inline legend ───────────
    row3_layer = None
    if show_scoreboard and parsed_sources and row3_cy is not None:
        row3_layer = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))

        src_colors = vs_cfg["colors"]
        bar_w = int(vs_cfg.get("bar_width", 400))
        min_bar_w = int(vs_cfg.get("min_bar_width", 180))
        bar_h = int(vs_cfg.get("bar_height", 10))
        bar_gap = int(vs_cfg.get("bar_gap", 2))
        min_slice_w = int(vs_cfg.get("min_slice_width", 4))
        legend_gap = int(vs_cfg.get("legend_gap", 30))
        item_gap = int(vs_cfg.get("item_gap", 26))
        swatch_sz = int(vs_cfg.get("swatch_size", 9))
        swatch_gap = int(vs_cfg.get("swatch_gap", 8))
        label_gap = int(vs_cfg.get("label_gap", 6))
        lbl_size = int(vs_cfg.get("label_fontsize", 26))
        val_size = int(vs_cfg.get("value_fontsize", 28))
        min_fsize = int(vs_cfg.get("min_fontsize", 18))

        def _row3_width(bw, lg_gap, it_gap, l_sz, v_sz):
            fl = _font(fb, l_sz)
            fv = _font(fb, v_sz)
            w_tot = float(bw + lg_gap)
            for idx, (bucket, pct) in enumerate(parsed_sources):
                w_tot += swatch_sz + swatch_gap + _text_w(tmp_draw, fl, bucket) + label_gap + _text_w(tmp_draw, fv, f"{pct}%")
                if idx < len(parsed_sources) - 1:
                    w_tot += it_gap
            return w_tot

        while bar_w > min_bar_w and _row3_width(bar_w, legend_gap, item_gap, lbl_size, val_size) > avail_row_w:
            bar_w = max(min_bar_w, bar_w - 20)
        while item_gap > 14 and _row3_width(bar_w, legend_gap, item_gap, lbl_size, val_size) > avail_row_w:
            item_gap -= 2
            legend_gap = max(18, legend_gap - 2)
        while lbl_size > min_fsize and _row3_width(bar_w, legend_gap, item_gap, lbl_size, val_size) > avail_row_w:
            lbl_size -= 1
            val_size = max(min_fsize, val_size - 1)

        f_src_lbl = _font(fb, lbl_size)
        f_src_val = _font(fb, val_size)

        r3_sh = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
        r3_sh_draw = ImageDraw.Draw(r3_sh)
        r3_fg = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
        r3_draw = ImageDraw.Draw(r3_fg)

        seg_widths = _allocate_bar_segment_widths(
            [pct for _, pct in parsed_sources], bar_w, bar_gap, min_slice_w,
        )
        bar_y0 = int(round(row3_cy - bar_h / 2.0))
        bar_y1 = bar_y0 + bar_h - 1
        bx_cur = int(round(text_x))
        for (bucket, _), seg_w in zip(parsed_sources, seg_widths):
            col_rgb = _rgb(src_colors[bucket])
            r3_sh_draw.rectangle(
                [bx_cur + shadow_off[0], bar_y0 + shadow_off[1], bx_cur + seg_w - 1 + shadow_off[0], bar_y1 + shadow_off[1]],
                fill=(0, 0, 0, 150),
            )
            r3_draw.rectangle([bx_cur, bar_y0, bx_cur + seg_w - 1, bar_y1], fill=(*col_rgb, 255))
            bx_cur += seg_w + bar_gap

        lx = float(int(round(text_x)) + bar_w + legend_gap)
        sw_y0 = int(round(row3_cy - swatch_sz / 2.0))
        sw_y1 = sw_y0 + swatch_sz - 1
        neutral_rgba = _rgba(st["label_color"])
        for bucket, pct in parsed_sources:
            col_rgb = _rgb(src_colors[bucket])
            sx = int(round(lx))
            r3_sh_draw.rectangle(
                [sx + shadow_off[0], sw_y0 + shadow_off[1], sx + swatch_sz - 1 + shadow_off[0], sw_y1 + shadow_off[1]],
                fill=(0, 0, 0, 165),
            )
            r3_draw.rectangle([sx, sw_y0, sx + swatch_sz - 1, sw_y1], fill=(*col_rgb, 255))
            lx += swatch_sz + swatch_gap

            _draw_fixed_centered_text(
                r3_sh_draw, lx + shadow_off[0], row3_cy + shadow_off[1],
                bucket, f_src_lbl, text_shadow_rgba,
            )
            lw = _draw_fixed_centered_text(r3_draw, lx, row3_cy, bucket, f_src_lbl, neutral_rgba)
            lx += lw + label_gap

            pct_txt = f"{pct}%"
            _draw_fixed_centered_text(
                r3_sh_draw, lx + shadow_off[0], row3_cy + shadow_off[1],
                pct_txt, f_src_val, text_shadow_rgba, ref_text="0123456789%",
            )
            pw = _draw_fixed_centered_text(
                r3_draw, lx, row3_cy, pct_txt, f_src_val, (*col_rgb, 255), ref_text="0123456789%",
            )
            lx += pw + item_gap

        row3_layer.alpha_composite(r3_sh, (0, 0))
        row3_layer.alpha_composite(r3_fg, (0, 0))

    base_plane = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
    base_plane.alpha_composite(backdrop, (0, 0))
    base_plane.alpha_composite(spine_layer, (0, 0))

    content_plane = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
    if show_scoreboard:
        if div1_x is not None:
            _draw_divider_on(content_plane, div1_x, div1_top, div1_bot, d)
        _draw_divider_on(content_plane, div2_x, div2_top, div2_bot, d)
        content_plane.alpha_composite(rank_layer, (0, 0))
    content_plane.alpha_composite(row1_layer, (0, 0))
    content_plane.alpha_composite(row2_layer, (0, 0))
    if row3_layer is not None:
        content_plane.alpha_composite(row3_layer, (0, 0))

    year_tag_bbox = (
        (
            year_tag_box_local[0],
            year_tag_box_local[1] + band_top,
            year_tag_box_local[2],
            year_tag_box_local[3] + band_top,
        )
        if year_tag_box_local is not None
        else None
    )

    return {
        "cw": cw,
        "ch": ch,
        "band_top": band_top,
        "band_h": band_h,
        "bar_top_l": bar_top_l,
        "bar_bottom_l": bar_bottom_l,
        "spine_x": 0,
        "spine_w": spine_w,
        "rank_center_y": rank_center_y + band_top,
        "r_cfg": r,
        "bar_cfg": bar,
        "base_plane": base_plane,
        "content_plane": content_plane,
        "movement_lane": (div1_x + int(d["width"]), div2_x) if (ranked and div1_x is not None) else None,
        "year_tag_bbox": year_tag_bbox,
        "outer_divider_x": div2_x,
        "text_x": text_x,
        "max_right_x": max_right_x,
    }


def _render_bar_transition_frame(layers, t_norm, mode="enter"):
    """
    Render one strip-sized (cw x band_h) RGBA frame of the horizontal
    side-swipe bar entrance or exit animation.
    """
    cw = layers["cw"]
    band_h = layers["band_h"]
    bar_top_l = layers["bar_top_l"]
    bar_bottom_l = layers["bar_bottom_l"]
    spine_right = layers.get("spine_x", 0) + layers["spine_w"]
    base_plane = layers["base_plane"]
    content_plane = layers["content_plane"]

    # Settled boundary frames match the static hold PNG pixel-for-pixel.
    if (mode == "enter" and t_norm >= 0.999) or (mode == "exit" and t_norm <= 0.001):
        out = base_plane.copy()
        out.alpha_composite(content_plane, (0, 0))
        return out
    if (mode == "enter" and t_norm <= 0.001) or (mode == "exit" and t_norm >= 0.999):
        return Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))

    frame = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))

    if mode == "enter":
        p = _ease_out_quad(t_norm)
        x_front = int(round((cw + 48) * p))
        content_dx = int(round(-38 * (1.0 - p)))
        content_alpha = min(1.0, p * 1.35)
        blade_fade = min(1.0, t_norm / 0.08) * min(1.0, (1.0 - t_norm) / 0.20)
        trail_dir = -1
    else:
        p = 1.0 - _ease_in_quad(t_norm)
        x_front = int(round((cw + 48) * p))
        content_dx = int(round(-26 * (1.0 - p)))
        content_alpha = min(1.0, p * 1.45)
        blade_fade = min(1.0, t_norm / 0.14) * min(1.0, (1.0 - t_norm) / 0.12)
        trail_dir = 1

    # 1. Reveal bar backdrop + gold spine behind the eased horizontal wipe front.
    if x_front > 0:
        base_mask = _soft_sweep_mask(cw, band_h, 0, x_front, feather=34)
        base_vis = base_plane.copy()
        base_vis.putalpha(ImageChops.multiply(base_vis.split()[3], base_mask))
        frame.alpha_composite(base_vis, (0, 0))

    # 2. Text, rank, and divider ride the same horizontal swipe with trailing
    #    momentum, clipped cleanly behind the leading wipe blade and right of the spine.
    content_front = max(0, x_front - 18)
    if content_front > spine_right and content_alpha > 0.01:
        shifted = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
        c_scaled = _scale_layer_alpha(content_plane, content_alpha)
        if content_dx == 0:
            shifted = c_scaled
        else:
            dest_x = max(spine_right, spine_right + content_dx)
            src_x = dest_x - content_dx
            shifted.alpha_composite(c_scaled.crop((src_x, 0, cw, band_h)), (dest_x, 0))
        c_mask = _soft_sweep_mask(cw, band_h, spine_right, content_front, feather=38)
        shifted.putalpha(ImageChops.multiply(shifted.split()[3], c_mask))
        frame.alpha_composite(shifted, (0, 0))

    # 3. Crisp flat accent leading wipe blade + subtle trailing slipstream, in the spine color.
    if blade_fade > 0.02 and 0 <= x_front < cw + 36 and layers["bar_cfg"]["opacity"] > 0:
        gold_rgb = _rgb(layers["bar_cfg"].get("spine_color", layers["r_cfg"]["color"]))
        blade_w = 6
        trail_w = 52
        bx0 = max(0, x_front - blade_w)
        bx1 = min(cw, x_front)
        blade_layer = Image.new("RGBA", (cw, band_h), (0, 0, 0, 0))
        bd = ImageDraw.Draw(blade_layer)
        # Trailing flat slipstream behind the blade.
        t_max_a = int(round(92 * blade_fade))
        if trail_dir < 0:
            tx0 = max(0, bx0 - trail_w)
            tx1 = bx0
            if tx1 > tx0:
                slip = Image.new("RGBA", (tx1 - tx0, bar_bottom_l - bar_top_l), (*gold_rgb, 0))
                slip.putalpha(_halpha_ramp(tx1 - tx0, bar_bottom_l - bar_top_l, 0, t_max_a))
                blade_layer.alpha_composite(slip, (tx0, bar_top_l))
        else:
            tx0 = bx1
            tx1 = min(cw, bx1 + trail_w)
            if tx1 > tx0:
                slip = Image.new("RGBA", (tx1 - tx0, bar_bottom_l - bar_top_l), (*gold_rgb, 0))
                slip.putalpha(_halpha_ramp(tx1 - tx0, bar_bottom_l - bar_top_l, t_max_a, 0))
                blade_layer.alpha_composite(slip, (tx0, bar_top_l))
        # Razor-sharp leading blade.
        if bx1 > bx0:
            bd.rectangle(
                [bx0, bar_top_l, bx1, bar_bottom_l],
                fill=(*gold_rgb, int(round(240 * blade_fade))),
            )
        frame.alpha_composite(blade_layer, (0, 0))

    return frame


def render_bar_animation_from_layers(layers, *, mode="enter", duration=0.7, fps=30, out_path):
    """
    Encode the choreographed bar entrance or exit strip (cw x band_h) for
    pre-built `layers` as a compact lossless RGBA QuickTime Animation (qtrle)
    video at `out_path`. Returns `(out_path, band_top)`.
    """
    cw, band_h = layers["cw"], layers["band_h"]
    n_frames = max(1, int(round(duration * fps)))

    frames = (
        _render_bar_transition_frame(layers, fi / max(n_frames - 1, 1) if n_frames > 1 else 1.0, mode=mode)
        for fi in range(n_frames)
    )
    rc, stderr = _encode_qtrle(frames, cw, band_h, fps, out_path)
    if rc != 0:
        raise RuntimeError(f"Bar {mode} animation encode failed (ffmpeg exit {rc}): {stderr[-400:]}")
    return out_path, layers["band_top"]


def render_bar_animation(style, *, rank, title, artist, peak, release_date, months_on_chart,
                         views, views_gained=None, rank_change="",
                         mode="enter", duration=0.7, fps=30, out_path, ranked=True,
                         item_index=None, total_items=None, view_sources=None, act=None,
                         views_label=None, chart_year=None):
    """
    Encode the choreographed bar entrance or exit strip (cw x band_h) as a
    compact lossless RGBA QuickTime Animation (qtrle) video at `out_path`.
    Returns (out_path, band_top).
    """
    layers = _build_bar_layers(
        style, rank=rank, title=title, artist=artist, peak=peak,
        release_date=release_date, months_on_chart=months_on_chart,
        views=views, views_gained=views_gained, rank_change=rank_change,
        ranked=ranked, item_index=item_index, total_items=total_items,
        view_sources=view_sources, act=act, views_label=views_label,
        chart_year=chart_year,
    )
    return render_bar_animation_from_layers(
        layers, mode=mode, duration=duration, fps=fps, out_path=out_path,
    )


def build_overlay_image(style, *, rank, title, artist, peak, release_date, months_on_chart,
                         views, entry_type="", views_gained=None, rank_change="",
                         include_badge=True, ranked=True,
                         item_index=None, total_items=None,
                         header_title=None, header_date=None, header_subtitle=None,
                         include_frame=True, view_sources=None, act=None,
                         views_label=None, chart_year=None, rank_ladder=None):
    """
    Render the full overlay as an RGBA PNG-ready image, sized to the style's
    canvas. `rank_ladder` passes through to build_frame_overlay_image. Uses the shared bar layer builder so the static hold matches the
    choreographed entrance and exit animations pixel-for-pixel.
    """
    layers = _build_bar_layers(
        style, rank=rank, title=title, artist=artist, peak=peak,
        release_date=release_date, months_on_chart=months_on_chart,
        views=views, views_gained=views_gained, rank_change=rank_change,
        ranked=ranked, item_index=item_index, total_items=total_items,
        view_sources=view_sources, act=act, views_label=views_label,
        chart_year=chart_year,
    )
    cw, ch = layers["cw"], layers["ch"]
    band_top = layers["band_top"]

    strip = layers["base_plane"].copy()
    strip.alpha_composite(layers["content_plane"], (0, 0))

    img = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    if is_vertical_stack(style) and include_frame:
        if header_date is None:
            if (style.get("header") or {}).get("date_format") == "month_year":
                resolved_date = format_header_month_year()
            else:
                resolved_date = format_header_date(release_date)
        else:
            resolved_date = header_date
        frame_img = build_frame_overlay_image(
            style, header_title=header_title, header_date=resolved_date,
            header_subtitle=header_subtitle,
            item_index=item_index, total_items=total_items,
            rank_ladder=rank_ladder,
        )
        img.alpha_composite(frame_img, (0, 0))
    img.alpha_composite(strip, (0, band_top))

    has_year_tag = bool(chart_year is not None and normalize_text(str(chart_year)).strip())
    badge_types = style.get("badge_types", {})
    if not is_vertical_stack(style) and ranked and not has_year_tag and include_badge and entry_type and entry_type in badge_types:
        bg = style["badge"]
        bt = badge_types[entry_type]
        badge_layer = _render_badge(style["font_bold"], bg, bt)
        center_x = cw - bg["margin_right"] - bg["diameter"] // 2
        center_y = layers["rank_center_y"] + bg["center_y_offset"]
        bx = int(round(center_x - badge_layer.width / 2))
        by = int(round(center_y - badge_layer.height / 2))
        img.alpha_composite(badge_layer, (bx, by))

    return img


def _crop_prefix(source_crop):
    if source_crop is None or source_crop[:2] == (0, 0):
        return ""
    x, y, w, h = source_crop
    return f"crop={w}:{h}:{x}:{y},"


_BACKDROP_BLUR_SIGMA = 36.0
_BACKDROP_TINT_RGB = (12, 10, 18)
_BACKDROP_TINT_ALPHA = 0.67


def _fit_chain(w, h, pad_color):
    return f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color={pad_color}"


def picture_rect(source_crop, w, h):
    """
    `(x, y, pw, ph)` of the picture box `source_crop` fitted whole inside a
    w x h window and centred, with even sizes and offsets. The picture keeps
    its aspect and every column; the window shows around it.
    """
    _, _, bw, bh = source_crop
    if bw * h >= bh * w:
        pw, ph = w, min(h, max(2, round(w * bh / bw / 2) * 2))
    else:
        pw, ph = min(w, max(2, round(h * bw / bh / 2) * 2)), h
    return ((w - pw) // 4 * 2, (h - ph) // 4 * 2, pw, ph)


def landscape_source_crop(source_crop, cw, ch):
    """
    The part of `source_crop` the black-padded landscape window uses. The
    whole frame, and a box inside black bars that spans the whole source
    width and is at least as wide as the window, fit at the same scale and
    place as the whole frame, so they need no crop. A matte of another
    colour is always cropped, since the black padding does not replace it.
    """
    if source_crop is None:
        return None
    x, y, w, h = source_crop
    black_bars = getattr(source_crop, "black_bars", True)
    return None if x == 0 and (y == 0 or (black_bars and w * ch >= h * cw)) else source_crop


def vertical_picture_rect(style, source_crop=None):
    """
    `(x, y, w, h)` of the picture on the vertical stack canvas: the whole
    `video_frame` when the picture box is unknown.
    """
    vf = style.get("video_frame", {})
    vf_y = int(vf.get("y", 530))
    vf_h = int(vf.get("height", 608))
    cw = int(style.get("canvas", {}).get("width", 1080))
    if source_crop is None:
        return 0, vf_y, cw, vf_h
    x, y, pw, ph = picture_rect(source_crop, cw, vf_h)
    return x, vf_y + y, pw, ph


def _backdrop_chain(cw, ch, blur_sigma, tint_rgb, tint_alpha):
    """Filter chain that center-crops a clip to fill cw x ch, blurs it, and darkens it with a flat tint."""
    tint_hex = f"0x{tint_rgb[0]:02x}{tint_rgb[1]:02x}{tint_rgb[2]:02x}"
    if blur_sigma > 0 and cw >= 540 and ch >= 960 and blur_sigma >= 12:
        # Quarter-resolution Gaussian blur followed by bicubic upscale matches
        # full-resolution blur closely at heavy radii while cutting CPU cost.
        bw = max(2, (cw // 4) & ~1)
        bh = max(2, (ch // 4) & ~1)
        chain = (
            f"scale={bw}:{bh}:force_original_aspect_ratio=increase,crop={bw}:{bh},"
            f"gblur=sigma={blur_sigma / 4.0:.2f},scale={cw}:{ch}:flags=bicubic"
        )
    else:
        blur_step = f",gblur=sigma={blur_sigma:g}" if blur_sigma > 0 else ""
        chain = f"scale={cw}:{ch}:force_original_aspect_ratio=increase,crop={cw}:{ch}{blur_step}"
    if tint_alpha > 0:
        chain += f",drawbox=x=0:y=0:w=iw:h=ih:color={tint_hex}@{tint_alpha:.3g}:t=fill"
    return chain + ",setsar=1"


def _landscape_fit(in_pad, source_crop, cw, ch, fps, prefix, narrow_backdrop=False):
    """
    Filters from `in_pad` that fit a clip to the cw x ch landscape canvas at
    `fps`. Without `narrow_backdrop`, the picture fits with black bars. With
    it, the picture is first cropped out of any bars in the file; a
    picture narrower than the canvas then sits whole and centred over a
    blurred, darkened copy of itself, and any other picture fills the canvas
    width. The text ends open, ready for more filters.
    """
    if not narrow_backdrop or source_crop is None:
        return f"{in_pad}{_crop_prefix(landscape_source_crop(source_crop, cw, ch))}{_fit_chain(cw, ch, 'black')},fps={fps}"
    if source_crop[2] * ch >= source_crop[3] * cw:
        return f"{in_pad}{_crop_prefix(source_crop)}{_fit_chain(cw, ch, 'black')},fps={fps}"
    px, py, pw, ph = picture_rect(source_crop, cw, ch)
    backdrop = _backdrop_chain(cw, ch, _BACKDROP_BLUR_SIGMA, _BACKDROP_TINT_RGB, _BACKDROP_TINT_ALPHA)
    return (
        # The frame rate is set before the split: with it after the overlay,
        # the piece came out one frame short.
        f"{in_pad}{_crop_prefix(source_crop)}fps={fps},split[{prefix}_bgsrc][{prefix}_fgsrc];"
        f"[{prefix}_bgsrc]{backdrop}[{prefix}_bg];"
        f"[{prefix}_fgsrc]scale={pw}:{ph},setsar=1[{prefix}_fg];"
        f"[{prefix}_bg][{prefix}_fg]overlay=x={px}:y={py}:format=auto"
    )


def _vertical_stack_base_parts(
    in_idx, out_tag, style, cw, ch, fps, total_frames=None, prefix="v", source_crop=None,
    intro_src_tag=None, start_frame=0,
):
    """
    Build the FFmpeg filter steps that compose one input clip into a 9:16
    vertical stack: center-cropped blurred darkened ambient backdrop with the
    video inside `video_frame`. `source_crop` (see cinema_bars.clip_picture_box)
    trims the clip's baked-in bars before both the backdrop and the
    video, and the picture sits whole at `picture_rect` inside `video_frame`
    with the backdrop around it. Nothing pads the picture with a flat colour.
    `intro_src_tag` also outputs the trimmed source frames under that tag.
    """
    vf = style.get("video_frame", {})
    vf_y = int(vf.get("y", 530))
    vf_h = int(vf.get("height", 608))
    blur_sigma = float(vf.get("blur_sigma", _BACKDROP_BLUR_SIGMA))
    tint_rgb = _rgb(vf.get("backdrop_tint_color", _BACKDROP_TINT_RGB))
    tint_alpha = float(vf.get("backdrop_tint_alpha", _BACKDROP_TINT_ALPHA))

    src_filters = [f"{_crop_prefix(source_crop)}fps={fps}"]
    sf = max(0, int(start_frame or 0))
    if total_frames is not None:
        end_frame = sf + int(total_frames)
        trim_spec = f"trim=start_frame={sf}:end_frame={end_frame}" if sf > 0 else f"trim=end_frame={end_frame}"
        src_filters.extend([
            trim_spec,
            f"settb=1/{fps}",
            "setpts=PTS-STARTPTS",
        ])
    elif sf > 0:
        src_filters.extend([
            f"trim=start_frame={sf}",
            f"settb=1/{fps}",
            "setpts=PTS-STARTPTS",
        ])
    src_filters.append("setsar=1")
    bg_src = f"{prefix}_bgsrc"
    fg_src = f"{prefix}_fgsrc"
    bg_tag = f"{prefix}_bg"
    fg_tag = f"{prefix}_fg"

    bg_chain = _backdrop_chain(cw, ch, blur_sigma, tint_rgb, tint_alpha)

    if source_crop is None:
        fg_chain = f"scale={cw}:{vf_h}:force_original_aspect_ratio=decrease"
        fg_x, fg_y = "(W-w)/2", f"{vf_y}+({vf_h}-h)/2"
    else:
        px, py, pw, ph = picture_rect(source_crop, cw, vf_h)
        fg_chain, fg_x, fg_y = f"scale={pw}:{ph}", px, vf_y + py

    split = f"split=3[{bg_src}][{fg_src}][{intro_src_tag}]" if intro_src_tag else f"split=2[{bg_src}][{fg_src}]"
    return [
        f"[{in_idx}:v]{','.join(src_filters)},{split}",
        f"[{bg_src}]{bg_chain}[{bg_tag}]",
        f"[{fg_src}]{fg_chain},setsar=1[{fg_tag}]",
        f"[{bg_tag}][{fg_tag}]overlay=x={fg_x}:y={fg_y}:format=auto,format=yuv420p[{out_tag}]",
    ]


def build_song_filter_complex(
    cw, ch, fps, total_frames, bar_y,
    in_start_frame, in_end_frame, out_start_frame, out_end_frame,
    badge_pos=None, badge_start_frame=0, badge_end_frame=None,
    style=None, has_frame_overlay=False,
    has_intro_overlay=False, intro_frames=0, video_fade_in_duration=0.0, video_scale=None,
    source_crop=None, narrow_backdrop=False, start_frame=0,
):
    """
    One-pass video graph for a full song segment.

    Keeps `[0:v]` as one unbroken video stream capped at `total_frames`, locked
    to timebase `1/fps` so every overlay offset and active window uses exact
    whole frame numbers:
      input 1 = static hold bar PNG  [in_end_frame, out_start_frame)
      input 2 = bar entrance clip    [in_start_frame, in_end_frame)
      input 3 = bar exit clip        [out_start_frame, out_end_frame)
                (an empty window holds the bar to the last frame)
      input 4 = optional badge clip  [badge_start_frame, badge_end_frame)
      next    = optional static frame overlay PNG (vertical_stack header + borders)
      next    = optional cold-open intro RGBA clip [0, intro_frames)

    On a vertical stack, the intro clip is the Shorts intro chrome (see
    render.shorts_intro): the frame overlay then holds only the picture
    hairlines, a blurred full-frame copy of `[0:v]` crossfades into the layout
    on top of it, and the chrome sits above that, its last frame held.

    `video_scale` replaces the landscape CPU scale and letterbox of `[0:v]`
    with a chain that outputs CPU frames of exactly cw x ch (a GPU scale).
    `source_crop` `(x, y, w, h)` trims baked-in black bars from `[0:v]`.
    `narrow_backdrop` fills the sides of a landscape picture narrower than
    the canvas with its own blur (see _landscape_fit).
    """
    next_idx = 4
    badge_idx = None
    if badge_pos is not None:
        badge_idx = next_idx
        next_idx += 1
    frame_idx = None
    if has_frame_overlay:
        frame_idx = next_idx
        next_idx += 1
    intro_idx = next_idx if has_intro_overlay else None

    if is_vertical_stack(style):
        framed_tag = "vframed" if intro_idx is not None else "v0"
        base_tag = "vbase" if frame_idx is not None else framed_tag
        parts = _vertical_stack_base_parts(
            0, base_tag, style, cw, ch, fps, total_frames=total_frames, prefix="s",
            source_crop=source_crop, intro_src_tag="s_introsrc" if intro_idx is not None else None,
            start_frame=start_frame,
        )
        if frame_idx is not None:
            parts.append(f"[vbase][{frame_idx}:v]overlay=x=0:y=0:eof_action=repeat:format=auto[{framed_tag}]")
        if intro_idx is not None:
            parts.extend(_shorts_intro_parts(framed_tag, intro_idx, "v0", cw, ch, fps))
    else:
        fade_step = (
            f",fade=t=in:st=0:d={float(video_fade_in_duration):.3f}"
            if video_fade_in_duration and float(video_fade_in_duration) > 0.0
            else ""
        )
        base_tag = "vbase" if intro_idx is not None else "v0"
        fitted = f"[0:v]{video_scale},fps={fps}" if video_scale else _landscape_fit("[0:v]", source_crop, cw, ch, fps, "s", narrow_backdrop)
        sf = max(0, int(start_frame or 0))
        trim_spec = f"trim=start_frame={sf}:end_frame={sf + int(total_frames)}" if sf > 0 else f"trim=end_frame={int(total_frames)}"
        parts = [
            (
                f"{fitted},"
                f"{trim_spec},"
                f"settb=1/{fps},setpts=PTS-STARTPTS,setsar=1{fade_step}[{base_tag}]"
            ),
        ]
        if intro_idx is not None:
            parts.append(f"[{intro_idx}:v]fps={fps},settb=1/{fps},setpts=PTS-STARTPTS[introov]")
            intro_enable = (
                f":enable='between(n,0,{max(0, int(intro_frames) - 1)})'"
                if intro_frames and int(intro_frames) > 0
                else ""
            )
            parts.append(f"[vbase][introov]overlay=x=0:y=0{intro_enable}:eof_action=pass:format=auto[v0]")

    parts.extend([
        f"[1:v]fps={fps},settb=1/{fps},setpts=PTS-STARTPTS[ovhold]",
        f"[2:v]fps={fps},settb=1/{fps},setpts=PTS-STARTPTS+{in_start_frame}[barin]",
        f"[3:v]fps={fps},settb=1/{fps},setpts=PTS-STARTPTS+{out_start_frame}[barout]",
    ])
    # PTS-shifted finite bar_in/bar_out/badge clips gate themselves cleanly via
    # eof_action=pass across FFmpeg 6.x and 8.x (FFmpeg 6.1 offsets timeline
    # `n` on delayed secondary inputs when `enable='between(n,...)'` is set).
    if in_end_frame > in_start_frame:
        parts.append(f"[v0][barin]overlay=x=0:y={bar_y}:eof_action=pass:format=auto[v1]")
    else:
        # An empty entrance window shows the static bar from in_end_frame with no entrance.
        parts.extend(["[v0]null[v1]", "[barin]nullsink"])
    has_exit = out_end_frame > out_start_frame
    # With no exit the hold runs to the last frame; repeat keeps it there if the
    # looped hold PNG ends a frame early.
    hold_eof = "pass" if has_exit else "repeat"
    parts.append(
        f"[v1][ovhold]overlay=x=0:y=0:"
        f"enable='between(n,{in_end_frame},{out_start_frame - 1})':"
        f"eof_action={hold_eof}:format=auto[v2]"
    )
    bar_final_tag = "vbar" if badge_pos is not None else "vout"
    if has_exit:
        parts.append(
            f"[v2][barout]overlay=x=0:y={bar_y}:"
            f"eof_action=pass:format=auto[{bar_final_tag}]"
        )
    else:
        # An empty exit window keeps the static bar through the last frame.
        parts.extend([f"[v2]null[{bar_final_tag}]", "[barout]nullsink"])
    if badge_pos is not None:
        bx, by = badge_pos
        parts.append(f"[{badge_idx}:v]fps={fps},settb=1/{fps},setpts=PTS-STARTPTS+{badge_start_frame}[bdg]")
        parts.append(f"[vbar][bdg]overlay=x={bx}:y={by}:eof_action=pass:format=auto[vout]")
    return ";\n".join(parts)


def _shorts_intro_parts(in_tag, intro_idx, out_tag, cw, ch, fps):
    """Blur-to-sharp focus pull and intro chrome over the composed Shorts frames `in_tag`."""
    from render import shorts_intro

    n_blur = shorts_intro.blur_frames(fps)
    blur_chain = _backdrop_chain(
        cw, ch, shorts_intro.BLUR_SIGMA, shorts_intro.SCRIM_RGB, shorts_intro.SCRIM_ALPHA / 255.0,
    )
    # A uniform gray mask per frame carries the eased blur weight into the alpha plane.
    return [
        f"[s_introsrc]trim=end_frame={n_blur},{blur_chain},format=yuva420p[s_introblur]",
        (
            f"color=c=black:s=16x16:r={fps},format=gray,trim=end_frame={n_blur},"
            f"settb=1/{fps},setpts=PTS-STARTPTS,"
            f"geq=lum='{shorts_intro.blur_weight_expr()}',scale={cw}:{ch}[s_intromask]"
        ),
        "[s_introblur][s_intromask]alphamerge[s_introalpha]",
        f"[{in_tag}][s_introalpha]overlay=x=0:y=0:eof_action=pass:format=auto[s_introbg]",
        f"[{intro_idx}:v]fps={fps},settb=1/{fps},setpts=PTS-STARTPTS[introov]",
        f"[s_introbg][introov]overlay=x=0:y=0:eof_action=repeat:format=auto[{out_tag}]",
    ]


def build_transition_filter_complex(
    cw, ch, video_transition, duration, fps=30,
    style=None, has_frame_overlay=False, has_dual_frame_overlay=False, source_crops=(None, None),
    narrow_backdrop=False, start_frame_a=0,
):
    """
    Video-only clip-to-clip crossfade between two adjacent clips' bare footage.
    Each clip wipes its own overlay off during encode_song, so both sides are
    plain video here. In `vertical_stack` mode, `xfade` runs strictly on the
    video streams `[bgA][bgB]`, and either a single frame overlay or a linear
    RGBA crossfade of clip A and clip B frame overlays sits on top so shared
    header chrome and MV borders remain stationary across any video transition
    while the top-header counter crossfades cleanly in place.

    Inputs: 0 = clip A (decoded from 0; trimmed to `start_frame_a..+n_frames`),
            1 = clip B (decoded from 0; trimmed to `0..n_frames`),
            2 = optional static frame overlay PNG (or clip A frame overlay),
            3 = optional clip B frame overlay PNG when `has_dual_frame_overlay` is True.
    `source_crops` holds each clip's baked-in black bar crop and
    `narrow_backdrop` sets the landscape side fill (see build_song_filter_complex).
    """
    crop_a, crop_b = source_crops
    n_frames = max(1, round(duration * fps))
    sf_a = max(0, int(start_frame_a or 0))
    if is_vertical_stack(style):
        parts = [
            *_vertical_stack_base_parts(
                0, "bgA", style, cw, ch, fps,
                start_frame=sf_a, total_frames=n_frames, prefix="a", source_crop=crop_a,
            ),
            *_vertical_stack_base_parts(
                1, "bgB", style, cw, ch, fps,
                start_frame=0, total_frames=n_frames, prefix="b", source_crop=crop_b,
            ),
        ]
        if has_dual_frame_overlay:
            denom = max(float(duration), 1e-6)
            parts.extend([
                (
                    f"[bgA][bgB]xfade=transition={video_transition}:duration={duration}:offset=0,"
                    f"trim=end_frame={n_frames},settb=1/{fps},setpts=PTS-STARTPTS[vtrans]"
                ),
                (
                    f"[2:v]format=gbrap,loop=loop=-1:size=1:start=0,"
                    f"fps={fps},trim=end_frame={n_frames},settb=1/{fps},setpts=PTS-STARTPTS[fA]"
                ),
                (
                    f"[3:v]format=gbrap,loop=loop=-1:size=1:start=0,"
                    f"fps={fps},trim=end_frame={n_frames},settb=1/{fps},setpts=PTS-STARTPTS[fB]"
                ),
                (
                    f"[fA][fB]blend=all_expr='A+(B-A)*min(1,T/{denom:g})':shortest=1,"
                    f"format=rgba[ftrans]"
                ),
                "[vtrans][ftrans]overlay=x=0:y=0:eof_action=repeat:format=auto[vout]",
            ])
            return ";\n".join(parts)
        xf_tag = "xf" if has_frame_overlay else "vout"
        parts.append(
            f"[bgA][bgB]xfade=transition={video_transition}:duration={duration}:offset=0,"
            f"trim=end_frame={n_frames},settb=1/{fps},setpts=PTS-STARTPTS[{xf_tag}]"
        )
        if has_frame_overlay:
            parts.append("[xf][2:v]overlay=x=0:y=0:eof_action=repeat:format=auto[vout]")
        return ";\n".join(parts)

    def _bg(idx, tag, source_crop, sf):
        # Match frame rate, timebase, and exact frame bounds before xfade so
        # AV1 and H264 clips with differing timebases blend with zero rewind.
        trim_spec = f"trim=start_frame={sf}:end_frame={sf + n_frames}" if sf > 0 else f"trim=end_frame={n_frames}"
        return (
            f"{_landscape_fit(f'[{idx}:v]', source_crop, cw, ch, fps, tag, narrow_backdrop)},"
            f"{trim_spec},settb=1/{fps},setpts=PTS-STARTPTS,setsar=1[{tag}]"
        )

    return (
        f"{_bg(0, 'bgA', crop_a, sf_a)};"
        f"{_bg(1, 'bgB', crop_b, 0)};"
        # xfade (offset=0) keeps emitting clip B's remaining frames past
        # `duration`; trim caps the transition piece to the target length.
        f"[bgA][bgB]xfade=transition={video_transition}:duration={duration}:offset=0,"
        f"trim=end_frame={n_frames},settb=1/{fps},setpts=PTS-STARTPTS[vout]"
    )


if __name__ == "__main__":
    style = load_style()
    img = build_overlay_image(
        style,
        rank=6, title="설탕 허니 아이스티", artist="BABYMONSTER",
        peak=6, release_date="2023.06.08", months_on_chart=8, views=109_584_467,
        entry_type="new_entry", views_gained=1_234_567, rank_change="\u2014",
    )
    canvas = Image.new("RGB", img.size, (30, 30, 30))
    canvas.paste(img, (0, 0), img)
    preview_path = config.TEMPLATES_DIR / "_preview.png"
    canvas.save(preview_path)
    print(f"Saved {preview_path}")
