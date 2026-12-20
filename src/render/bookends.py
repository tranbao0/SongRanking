"""
Long-form 16:9 Cold-Open Pre-Chorus Intro and YouTube End-Screen Outro
bookends renderer.

Provides:
- Procedural 4x-supersampled flat vector Orbital K Seal: the Stacked-Bar K
  on an Obsidian core, ringed by counter-rotating Warm Paper and Seoul Rose
  orbital arcs.
- Cold-Open Pre-Chorus Intro transparent RGBA overlay animation synced to
  Song #1's chorus/beat drop and driven by `resolve_chart_copy()`.
- 15.0 s YouTube End-Screen Outro clip with two symmetric 16:9 card brackets,
  centered Subscribe Orbital K Seal clear of YouTube's bottom 10% controls,
  and cached ROSÉ - Gone (Official Instrumental) audio with offline fallback.

Colors and faces follow the K-Total palette: Stage Obsidian and Velvet Plum
grounds, Seoul Rose spines and rules, Signal Gold for numbers only, Warm Paper
titles in Barlow Condensed Black, and Pretendard labels.
"""

from __future__ import annotations

from functools import lru_cache
import json
import math
import os
import re
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from render import encoding, overlay
from render.thumbnail import (
    DEFAULT_FONT_PATH,
    HAIRLINE,
    MUTED_NEUTRAL,
    SEOUL_ROSE,
    SHADOW_RGBA,
    SIGNAL_GOLD,
    STAGE_OBSIDIAN,
    SUBTITLE_SHADOW_RGBA,
    ThumbnailCopy,
    UI_SEMIBOLD_FONT_PATH,
    VELVET_PLUM,
    WARM_PAPER,
    _ink_box as _layout_ink_box,
    _load_font,
    display_font_path,
    draw_stacked_bar_k,
    title_line_color,
)
from shared import config
from shared.text_norm import normalize_text

RECESSED_BAND_RGB = VELVET_PLUM
CARD_INTERIOR_RGB = VELVET_PLUM
OUTRO_DIVIDER_RGBA = (*SEOUL_ROSE, 165)

DEFAULT_INTRO_DURATION = 6.0
DEFAULT_MIN_PRE_ROLL = 4.5
DEFAULT_BEAT_SNAP_WINDOW = 0.45
DEFAULT_VIDEO_FADE_IN = 0.50
DEFAULT_AUDIO_FADE_IN = 0.85
DEFAULT_INTRO_SLAB_ALPHA_LEFT = 0.78
DEFAULT_INTRO_SLAB_ALPHA_RIGHT = 0.52
DEFAULT_INTRO_SLAB_DOT_ALPHA = 26

DEFAULT_YEAR_CARD_DURATION = 2.50
DEFAULT_YEAR_CARD_ENTER_DURATION = 0.45
DEFAULT_YEAR_CARD_HOLD_DURATION = 1.60
DEFAULT_YEAR_CARD_EXIT_DURATION = 0.45
DEFAULT_YEAR_CARD_KICKER = "TOP 10"

DEFAULT_OUTRO_DURATION = 15.0
DEFAULT_OUTRO_TRANSITION_DURATION = 1.0
DEFAULT_OUTRO_VIDEO_FADE_OUT = 1.0
DEFAULT_OUTRO_AUDIO_FADE_OUT = 1.6
DEFAULT_OUTRO_AUDIO_CACHE_PATH = "assets/clips/audio/rose_gone_inst.m4a"
DEFAULT_OUTRO_AUDIO_URL = "https://www.youtube.com/watch?v=Ri8WF0yGjp8"
DEFAULT_OUTRO_AUDIO_START = 0.0
DEFAULT_CHANNEL_NAME = "K-TOTAL"
# Names the channel used before K-Total. A style that still sets one gets the
# current name, so old templates never put the old name on screen.
_LEGACY_CHANNEL_NAMES = frozenset({"K-POP SONGS RANKINGS"})
DEFAULT_OUTRO_RIGHT_LABEL = "THANKS FOR WATCHING"
DEFAULT_CARD_LEFT_LABEL = "WATCH NEXT"
DEFAULT_CARD_RIGHT_LABEL = "MORE CHARTS"
DEFAULT_SUBSCRIBE_LABEL = "SUBSCRIBE"

_AUDIO_SAMPLE_RATE = 48000
_OUTRO_DOWNLOAD_WINDOW_S = 25.0
_AUDIO_DOWNLOAD_TIMEOUT_S = 60

_SLAB_TOP_FRAC = 0.439
_SLAB_BOTTOM_FRAC = 0.380
_SPINE_WIDTH_FRAC = 0.0094
_DIAGONAL_EDGE_REF_PX = 12.0


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def is_bookends_enabled(style: dict | None, *, override: bool | None = None) -> bool:
    """Return True when landscape intro/outro bookends should run for `style`."""
    if overlay.is_vertical_stack(style):
        return False
    if override is not None:
        return bool(override)
    if not isinstance(style, dict):
        return False
    cfg = style.get("bookends")
    return bool(isinstance(cfg, dict) and cfg.get("enabled", False))


def get_bookends_config(style: dict | None) -> dict:
    """Return normalized bookends timing and audio config with defaults."""
    raw = (style.get("bookends") if isinstance(style, dict) else None) or {}
    return {
        "enabled": bool(raw.get("enabled", False)),
        "intro_duration": float(raw.get("intro_duration", DEFAULT_INTRO_DURATION)),
        "min_pre_roll": float(raw.get("min_pre_roll", DEFAULT_MIN_PRE_ROLL)),
        "beat_snap_window": float(raw.get("beat_snap_window", DEFAULT_BEAT_SNAP_WINDOW)),
        "video_fade_in": float(raw.get("video_fade_in", DEFAULT_VIDEO_FADE_IN)),
        "audio_fade_in": float(raw.get("audio_fade_in", DEFAULT_AUDIO_FADE_IN)),
        "intro_slab_alpha_left": _clamp01(
            DEFAULT_INTRO_SLAB_ALPHA_LEFT
            if raw.get("intro_slab_alpha_left") is None
            else raw.get("intro_slab_alpha_left")
        ),
        "intro_slab_alpha_right": _clamp01(
            DEFAULT_INTRO_SLAB_ALPHA_RIGHT
            if raw.get("intro_slab_alpha_right") is None
            else raw.get("intro_slab_alpha_right")
        ),
        "outro_duration": float(raw.get("outro_duration", DEFAULT_OUTRO_DURATION)),
        "outro_transition_duration": float(
            raw.get("outro_transition_duration", DEFAULT_OUTRO_TRANSITION_DURATION)
        ),
        "outro_video_fade_out": float(
            raw.get("outro_video_fade_out", DEFAULT_OUTRO_VIDEO_FADE_OUT)
        ),
        "outro_audio_fade_out": float(
            raw.get("outro_audio_fade_out", DEFAULT_OUTRO_AUDIO_FADE_OUT)
        ),
        "outro_audio_cache_path": str(
            raw.get("outro_audio_cache_path") or DEFAULT_OUTRO_AUDIO_CACHE_PATH
        ),
        "outro_audio_url": str(
            raw.get("outro_audio_url") if raw.get("outro_audio_url") is not None else DEFAULT_OUTRO_AUDIO_URL
        ).strip(),
        "outro_audio_start": float(raw.get("outro_audio_start", DEFAULT_OUTRO_AUDIO_START)),
        "channel_name": _resolve_channel_name(raw.get("channel_name")),
    }


def _resolve_channel_name(value) -> str:
    name = str(value or "").strip()
    if not name or normalize_text(name).upper() in _LEGACY_CHANNEL_NAMES:
        return DEFAULT_CHANNEL_NAME
    return name


def _measured_ink_box(
    draw: ImageDraw.ImageDraw,
    font: ImageFont.FreeTypeFont,
    text: str,
) -> tuple[int, int, int, int]:
    """
    Measure the rasterized ink bounding box `(l, t, r, b)` for `text` drawn at `(0, 0)`.

    Reads the rendered glyph mask so alignment compensates leading and trailing
    side bearings across every font and size.
    """
    cleaned = normalize_text(text)
    if not cleaned:
        return (0, 0, 0, 0)
    runs = overlay._split_font_runs(cleaned, font)
    if len(runs) == 1 and runs[0][1] is font and hasattr(font, "getmask2"):
        mask, (ox, oy) = font.getmask2(cleaned)
        mbb = mask.getbbox()
        if mbb is None:
            return (0, 0, 0, 0)
        return (int(ox + mbb[0]), int(oy + mbb[1]), int(ox + mbb[2]), int(oy + mbb[3]))

    # Multi-run fallback text renders into a tight scratch mask matching `_draw_at_origin`.
    l, t, r, b = overlay._text_bbox(draw, font, cleaned)
    pad = max(16, int(getattr(font, "size", 32)) // 2)
    w = max(1, (r - l) + pad * 2)
    h = max(1, (b - t) + pad * 2)
    origin_x = pad - l
    origin_y = pad - t
    scratch = Image.new("L", (w, h), 0)
    overlay._draw_at_origin(ImageDraw.Draw(scratch), origin_x, origin_y, cleaned, font, 255)
    mbb = scratch.getbbox()
    if mbb is None:
        return (0, 0, 0, 0)
    return (
        int(mbb[0] - origin_x),
        int(mbb[1] - origin_y),
        int(mbb[2] - origin_x),
        int(mbb[3] - origin_y),
    )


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

    floor = max(8, int(round(min_size)))
    size = max(floor, int(round(start_size)))
    while size > floor:
        font = _load_font(size, font_path)
        x0, _, x1, _ = _layout_ink_box(draw, font, cleaned)
        if (x1 - x0) <= max_width:
            return font, cleaned, size
        size -= 1

    font = _load_font(floor, font_path)
    x0, _, x1, _ = _layout_ink_box(draw, font, cleaned)
    if (x1 - x0) <= max_width:
        return font, cleaned, floor

    def fits(candidate):
        x0, _, x1, _ = _layout_ink_box(draw, font, candidate)
        return (x1 - x0) <= max_width

    return font, overlay.ellipsize_to_fit(cleaned, fits, "..."), floor


def _draw_shadowed_text(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int, int],
    *,
    shadow_offset: tuple[int, int] = (0, 4),
    shadow_fill: tuple[int, int, int, int] = SHADOW_RGBA,
    ref_top: int | None = None,
) -> tuple[int, int, int, int]:
    cleaned = normalize_text(text)
    if not cleaned:
        return (x, y, x, y)
    bx0, by0, bx1, by1 = _measured_ink_box(draw, font, cleaned)
    dx = x - bx0
    dy = y - (by0 if ref_top is None else ref_top)
    ox, oy = shadow_offset
    overlay._draw_at_origin(draw, dx + ox, dy + oy, cleaned, font, shadow_fill)
    overlay._draw_at_origin(draw, dx, dy, cleaned, font, fill)
    return (x, dy + by0, x + (bx1 - bx0), dy + by1)


def _draw_wordmark(
    img: Image.Image,
    x: int,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont,
    *,
    shadow_offset: tuple[int, int] = (0, 2),
    shadow_fill: tuple[int, int, int, int] = SUBTITLE_SHADOW_RGBA,
) -> tuple[int, int, int, int]:
    """
    Draw the channel wordmark with its ink top-left at `(x, y)`: Warm Paper
    letters with every hyphen in Seoul Rose (K-TOTAL). Returns the ink box.
    """
    cleaned = normalize_text(text)
    if not cleaned:
        return (x, y, x, y)
    draw = ImageDraw.Draw(img)
    bx0, by0, bx1, by1 = _measured_ink_box(draw, font, cleaned)
    dx = x - bx0
    dy = y - by0
    ox, oy = shadow_offset
    overlay._draw_at_origin(draw, dx + ox, dy + oy, cleaned, font, shadow_fill)

    # Each hyphen and each letter run is its own draw at its place in the
    # full-word layout (kerning included), so the Seoul Rose covers only the
    # hyphen's own ink and never a neighbour's overhang, such as the Barlow K foot.
    glyphs = Image.new("RGBA", img.size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(glyphs)
    if "-" in cleaned and hasattr(font, "getlength"):
        segments = [(m.start(), m.group(0)) for m in re.finditer(r"-+|[^-]+", cleaned)]
        letters = []
        for start, seg in segments:
            origin = dx + font.getlength(cleaned[: start + 1]) - font.getlength(cleaned[start])
            if seg[0] == "-":
                overlay._draw_at_origin(gd, origin, dy, seg, font, (*SEOUL_ROSE, 255))
            else:
                letters.append((origin, seg))
        paper = Image.new("RGBA", img.size, (0, 0, 0, 0))
        pd = ImageDraw.Draw(paper)
        for origin, seg in letters:
            overlay._draw_at_origin(pd, origin, dy, seg, font, (*WARM_PAPER, 255))
        glyphs.alpha_composite(paper)
    else:
        overlay._draw_at_origin(gd, dx, dy, cleaned, font, (*WARM_PAPER, 255))
    img.alpha_composite(glyphs)
    return (x, dy + by0, x + (bx1 - bx0), dy + by1)


def _scale_layer_alpha(img: Image.Image, alpha_mult: float) -> Image.Image:
    if alpha_mult >= 0.999:
        return img
    if alpha_mult <= 0.001:
        return Image.new("RGBA", img.size, (0, 0, 0, 0))
    out = img.copy()
    a = out.split()[3].point(lambda v: int(round(v * alpha_mult)))
    out.putalpha(a)
    return out


def _draw_micro_dot_grid(
    img: Image.Image,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    spacing: int,
    dot_rgba: tuple[int, int, int, int],
    dot_size: int = 2,
) -> None:
    w = max(0, x1 - x0)
    h = max(0, y1 - y0)
    if w == 0 or h == 0 or spacing <= 0:
        return
    grid = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(grid)
    offset = spacing // 2
    ds = max(1, int(dot_size))
    for gy in range(offset, h, spacing):
        for gx in range(offset, w, spacing):
            draw.rectangle([gx, gy, gx + ds - 1, gy + ds - 1], fill=dot_rgba)
    img.alpha_composite(grid, (x0, y0))


def _draw_k_emblem(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    u: float,
    *,
    alpha: float = 1.0,
) -> None:
    """
    Draw the Stacked-Bar K emblem (the channel avatar mark) centered on the
    seal core, 64u tall on normalized unit `u` (radius = 100*u).
    """
    if alpha <= 0.01:
        return
    height = 64.0 * u
    draw_stacked_bar_k(draw, cx - 31.0 * u, cy - 32.0 * u, height, alpha=alpha)


def _draw_k_seal_arcs(
    hi: Image.Image,
    cx: float,
    cy: float,
    u: float,
    *,
    spin_cw: float = 0.0,
    spin_ccw: float = 0.0,
    arc_scale: float = 1.0,
    arc_alpha: float = 1.0,
    arc_span_mult: float = 1.0,
) -> None:
    """Draw the disjoint outer Warm Paper and inner Seoul Rose counter-rotating orbital arcs."""
    if arc_alpha <= 0.01:
        return
    draw = ImageDraw.Draw(hi)
    a_w = int(round(235 * arc_alpha))
    a_c = int(round(255 * arc_alpha))

    # Outer Warm Paper track (clockwise).
    ro_w = 99.0 * arc_scale * u
    ri_w = 93.2 * arc_scale * u
    span_w = 122.0 * arc_span_mult
    for base_ang in (202.0, 22.0):
        s0 = base_ang + spin_cw
        draw.polygon(
            overlay._arc_band_pts(cx, cy, ro_w, ri_w, s0, s0 + span_w),
            fill=(*WARM_PAPER, a_w),
        )
        if arc_span_mult > 0.55:
            draw.polygon(
                overlay._arc_band_pts(cx, cy, ro_w, ri_w, s0 + span_w + 9.0, s0 + span_w + 18.0),
                fill=(*WARM_PAPER, int(round(a_w * 0.80))),
            )

    # Inner Seoul Rose track (counter-clockwise).
    ro_c = 87.5 * arc_scale * u
    ri_c = 82.8 * arc_scale * u
    span_c = 104.0 * arc_span_mult
    for base_ang in (288.0, 108.0):
        s0 = base_ang + spin_ccw
        draw.polygon(
            overlay._arc_band_pts(cx, cy, ro_c, ri_c, s0, s0 + span_c),
            fill=(*SEOUL_ROSE, a_c),
        )
        if arc_span_mult > 0.55:
            draw.polygon(
                overlay._arc_band_pts(cx, cy, ro_c, ri_c, s0 - 15.0, s0 - 7.0),
                fill=(*SEOUL_ROSE, int(round(a_c * 0.85))),
            )


def _draw_k_seal_core_layer(
    size_px: int,
    diameter: int,
    *,
    scale: int = 4,
    core_scale: float = 1.0,
    core_alpha: float = 1.0,
    glyph_alpha: float = 1.0,
) -> Image.Image:
    sz = (size_px * scale, size_px * scale)
    hi = Image.new("RGBA", sz, (0, 0, 0, 0))
    cx = cy = (size_px * scale) / 2.0
    u = (diameter / 200.0) * scale

    if core_scale > 0.02 and core_alpha > 0.01:
        draw = ImageDraw.Draw(hi)
        r_bezel = 74.0 * core_scale * u
        r_core = 65.5 * core_scale * u
        ca = int(round(255 * core_alpha))
        draw.ellipse([cx - r_bezel, cy - r_bezel, cx + r_bezel, cy + r_bezel], fill=(*HAIRLINE, ca))
        draw.ellipse([cx - r_core, cy - r_core, cx + r_core, cy + r_core], fill=(*STAGE_OBSIDIAN, ca))

    if glyph_alpha > 0.01 and core_scale > 0.10:
        glyph_layer = Image.new("RGBA", sz, (0, 0, 0, 0))
        _draw_k_emblem(ImageDraw.Draw(glyph_layer), cx, cy, u * core_scale, alpha=glyph_alpha)
        hi.alpha_composite(glyph_layer, (0, 0))

    return hi


def build_k_seal_core_cache(diameter: int, box_size: int, *, scale: int = 4) -> Image.Image:
    """Pre-render the 4x-supersampled settled core disc + K emblem for fast hold frames."""
    hi = _draw_k_seal_core_layer(box_size, diameter, scale=scale)
    return hi.resize((box_size, box_size), Image.Resampling.BOX)


def render_k_seal_frame(
    t: float,
    *,
    diameter: int = 160,
    box_size: int | None = None,
    scale: int = 4,
    form_progress: float = 1.0,
    exit_progress: float = 0.0,
    cached_core: Image.Image | None = None,
) -> Image.Image:
    """
    Render one 4x-supersampled (`BOX` downscaled) RGBA frame of the Kinetic
    Orbital K Seal at time `t` seconds.

    `form_progress` in [0, 1] drives entrance formation; `exit_progress` in
    [0, 1] drives dissolve/expansion exit.
    """
    resolved_box = box_size if box_size is not None else max(32, int(round(diameter * 1.24)))
    if resolved_box % 2 != 0:
        resolved_box += 1

    base_cw = t * 22.0
    base_ccw = -t * 17.0

    pf = _clamp01(form_progress)
    pe = _clamp01(exit_progress)

    if pe >= 0.999 or pf <= 0.001:
        return Image.new("RGBA", (resolved_box, resolved_box), (0, 0, 0, 0))

    in_hold = (pf >= 0.999) and (pe <= 0.001)

    if in_hold and cached_core is not None and cached_core.size == (resolved_box, resolved_box):
        sz = (resolved_box * scale, resolved_box * scale)
        hi_arcs = Image.new("RGBA", sz, (0, 0, 0, 0))
        cx = cy = (resolved_box * scale) / 2.0
        u = (diameter / 200.0) * scale
        _draw_k_seal_arcs(hi_arcs, cx, cy, u, spin_cw=base_cw, spin_ccw=base_ccw)
        frame = hi_arcs.resize((resolved_box, resolved_box), Image.Resampling.BOX)
        frame.alpha_composite(cached_core, (0, 0))
        return overlay._apply_shadow_in_box(frame, offset=(0, 3), blur=4, alpha_scale=0.30)

    if pe > 0.001:
        e_in = overlay._ease_in_cubic(pe)
        arc_scale = 1.0 + 0.22 * e_in
        arc_alpha = 1.0 - e_in
        arc_span_mult = 1.0 - 0.50 * e_in
        extra_cw = 36.0 * e_in
        extra_ccw = -30.0 * e_in
        core_scale = 1.0 - 0.20 * e_in
        core_alpha = 1.0 - e_in
        glyph_alpha = max(0.0, 1.0 - pe * 1.45)
    elif pf < 0.999:
        p_arc = _clamp01(pf / 0.85)
        e_arc = overlay._ease_out_cubic(p_arc)
        arc_scale = 1.24 - 0.24 * e_arc
        arc_alpha = min(1.0, p_arc * 2.2)
        arc_span_mult = 0.24 + 0.76 * e_arc
        extra_cw = -56.0 * (1.0 - e_arc)
        extra_ccw = 46.0 * (1.0 - e_arc)

        p_core = _clamp01((pf - 0.12) / 0.62)
        core_scale = overlay._ease_out_back(p_core, s=0.95) if p_core > 0 else 0.0
        core_alpha = min(1.0, p_core * 2.6)

        p_glyph = _clamp01((pf - 0.34) / 0.56)
        glyph_alpha = overlay._ease_out_cubic(p_glyph)
    else:
        arc_scale = arc_alpha = arc_span_mult = 1.0
        extra_cw = extra_ccw = 0.0
        core_scale = core_alpha = glyph_alpha = 1.0

    sz = (resolved_box * scale, resolved_box * scale)
    hi = Image.new("RGBA", sz, (0, 0, 0, 0))
    cx = cy = (resolved_box * scale) / 2.0
    u = (diameter / 200.0) * scale

    _draw_k_seal_arcs(
        hi, cx, cy, u,
        spin_cw=base_cw + extra_cw,
        spin_ccw=base_ccw + extra_ccw,
        arc_scale=arc_scale,
        arc_alpha=arc_alpha,
        arc_span_mult=arc_span_mult,
    )
    core_hi = _draw_k_seal_core_layer(
        resolved_box, diameter,
        scale=scale,
        core_scale=core_scale,
        core_alpha=core_alpha,
        glyph_alpha=glyph_alpha,
    )
    hi.alpha_composite(core_hi, (0, 0))

    down = hi.resize((resolved_box, resolved_box), Image.Resampling.BOX)
    return overlay._apply_shadow_in_box(down, offset=(0, 3), blur=4, alpha_scale=0.30)


def _intro_slab_edge_x(y: float, cw: int, ch: int) -> float:
    frac = _clamp01(y / max(float(ch), 1.0))
    top_x = _SLAB_TOP_FRAC * cw
    bot_x = _SLAB_BOTTOM_FRAC * cw
    return top_x + (bot_x - top_x) * frac


def _render_intro_slab_layer(
    cw: int,
    ch: int,
    *,
    supersample: int = 4,
    alpha_left: float = DEFAULT_INTRO_SLAB_ALPHA_LEFT,
    alpha_right: float = DEFAULT_INTRO_SLAB_ALPHA_RIGHT,
) -> tuple[Image.Image, int]:
    """
    Render the left angled Velvet Plum slab, micro-dot grid, Seoul Rose left
    spine, and Signal Gold diagonal edge at 4x supersampling over the left slab
    span. The plum fill fades horizontally from `alpha_left` to `alpha_right`
    while the spine and diagonal edge stay opaque.
    Returns `(slab_rgba_patch, slab_patch_width)`.
    """
    s = ch / 1080.0
    spine_w = max(4, int(round(_SPINE_WIDTH_FRAC * cw)))
    edge_w = max(3.0, _DIAGONAL_EDGE_REF_PX * s)
    top_x = _SLAB_TOP_FRAC * cw
    bot_x = _SLAB_BOTTOM_FRAC * cw
    patch_w = min(cw, int(math.ceil(top_x + edge_w + 24)))

    a_left = _clamp01(alpha_left)
    a_right = _clamp01(alpha_right)

    ss = max(1, int(supersample))
    w_hi = patch_w * ss
    h_hi = ch * ss

    top_x_hi = top_x * ss
    bot_x_hi = bot_x * ss
    mask = Image.new("L", (w_hi, h_hi), 0)
    ImageDraw.Draw(mask).polygon(
        [(0, 0), (top_x_hi, 0), (bot_x_hi, h_hi), (0, h_hi)],
        fill=255,
    )
    mask_arr = np.array(mask, dtype=np.float32)
    mask_arr *= (1.0 / 255.0)

    ys = np.arange(h_hi, dtype=np.float32)[:, None]
    edge_x = top_x_hi + (bot_x_hi - top_x_hi) * (ys / max(float(h_hi), 1.0))
    xs = np.arange(w_hi, dtype=np.float32)[None, :]
    frac_x = np.clip(xs / np.maximum(edge_x, 1.0), 0.0, 1.0)
    alpha_ramp = (a_left + (a_right - a_left) * frac_x) * 255.0
    alpha_arr = np.clip(np.round(mask_arr * alpha_ramp), 0, 255).astype(np.uint8)

    slab_arr = np.empty((h_hi, w_hi, 4), dtype=np.uint8)
    slab_arr[:, :, 0] = VELVET_PLUM[0]
    slab_arr[:, :, 1] = VELVET_PLUM[1]
    slab_arr[:, :, 2] = VELVET_PLUM[2]
    slab_arr[:, :, 3] = alpha_arr
    layer = Image.fromarray(slab_arr, mode="RGBA")

    dot_layer = Image.new("RGBA", (w_hi, h_hi), (0, 0, 0, 0))
    dot_draw = ImageDraw.Draw(dot_layer)
    step = max(8, int(round(36.0 * s))) * ss
    dot_r = max(1, int(round(1.9 * s * ss)))
    min_dot_x = (spine_w + max(6, int(round(10 * s)))) * ss
    dot_alpha = int(round(DEFAULT_INTRO_SLAB_DOT_ALPHA * max(a_left, a_right)))
    if dot_alpha > 0:
        for y in range(step, h_hi, step):
            edge_x_hi = _intro_slab_edge_x(y / ss, cw, ch) * ss - (edge_w * ss)
            for x in range(step, int(math.ceil(top_x_hi)), step):
                if x <= min_dot_x:
                    continue
                if x >= edge_x_hi:
                    break
                dot_draw.ellipse(
                    (x - dot_r, y - dot_r, x + dot_r, y + dot_r),
                    fill=(*WARM_PAPER, dot_alpha),
                )
        layer.alpha_composite(dot_layer, (0, 0))
    draw = ImageDraw.Draw(layer)

    draw.rectangle((0, 0, spine_w * ss - 1, h_hi - 1), fill=(*SEOUL_ROSE, 255))

    # Diagonal Signal Gold edge polygon.
    dx = bot_x_hi - top_x_hi
    dy = float(h_hi)
    length = math.hypot(dx, dy)
    nx = dy / length
    ny = -dx / length
    ux = dx / length
    uy = dy / length
    half_w = (edge_w * ss) / 2.0
    pad = 24.0 * ss
    p0x, p0y = top_x_hi - ux * pad, -uy * pad
    p1x, p1y = bot_x_hi + ux * pad, h_hi + uy * pad
    edge_poly = [
        (p0x - nx * half_w, p0y - ny * half_w),
        (p0x + nx * half_w, p0y + ny * half_w),
        (p1x + nx * half_w, p1y + ny * half_w),
        (p1x - nx * half_w, p1y - ny * half_w),
    ]
    draw.polygon(edge_poly, fill=(*SIGNAL_GOLD, 255))

    patch = layer.resize((patch_w, ch), Image.Resampling.BOX)
    return patch, patch_w


def build_intro_layers(
    copy_obj: ThumbnailCopy,
    *,
    cw: int = 1920,
    ch: int = 1080,
    font_path: str = DEFAULT_FONT_PATH,
    channel_name: str = DEFAULT_CHANNEL_NAME,
    slab_alpha_left: float = DEFAULT_INTRO_SLAB_ALPHA_LEFT,
    slab_alpha_right: float = DEFAULT_INTRO_SLAB_ALPHA_RIGHT,
) -> dict:
    """
    Pre-build static RGBA sublayers for the Cold-Open Pre-Chorus Intro
    at `(cw, ch)` so frame animation only composites cached layers and the
    spinning Orbital K Seal.
    """
    s = ch / 1080.0
    edge_w = max(3.0, _DIAGONAL_EDGE_REF_PX * s)
    left_x = int(round(0.044 * cw))
    right_clearance = max(16, int(round(36 * s)))

    def _max_w(y_bottom: float, x_start: int = left_x) -> int:
        inner_edge = _intro_slab_edge_x(y_bottom, cw, ch) - (edge_w * 0.6)
        return max(40, int(math.floor(inner_edge - right_clearance - x_start)))

    slab_patch, slab_w = _render_intro_slab_layer(
        cw,
        ch,
        supersample=4,
        alpha_left=slab_alpha_left,
        alpha_right=slab_alpha_right,
    )

    # Top-left Orbital K Seal placement inside the angled plum slab.
    seal_diameter = max(48, int(round(0.145 * ch)))
    seal_box = int(round(seal_diameter * 1.24))
    if seal_box % 2 != 0:
        seal_box += 1
    seal_cx = int(round(0.106 * cw))
    seal_cy = int(round(0.146 * ch))
    seal_core_cache = build_k_seal_core_cache(seal_diameter, seal_box, scale=4)

    # Header text layer right of the Orbital K Seal: kicker + Seoul Rose rule + K-TOTAL wordmark.
    header_x = int(round(0.172 * cw))
    header_layer = Image.new("RGBA", (slab_w, ch), (0, 0, 0, 0))
    hd = ImageDraw.Draw(header_layer)
    kicker_y = int(round(0.102 * ch))
    kicker_max_w = _max_w(kicker_y + 42 * s, x_start=header_x)
    kicker_font, kicker_text, _ = _fit_text(
        hd, copy_obj.kicker, kicker_max_w, start_size=int(round(34 * s)), min_size=int(round(18 * s)),
        font_path=font_path,
    )
    sh_off_sm = (0, max(1, int(round(2 * s))))
    if kicker_text:
        _draw_shadowed_text(
            hd, header_x, kicker_y, kicker_text, kicker_font, (*MUTED_NEUTRAL, 255),
            shadow_offset=sh_off_sm, shadow_fill=SUBTITLE_SHADOW_RGBA,
        )

    rule_y = int(round(0.146 * ch))
    rule_h = max(3, int(round(5 * s)))
    rule_w = min(int(round(138 * s)), _max_w(rule_y + rule_h, x_start=header_x))
    hd.rectangle([header_x, rule_y, header_x + rule_w - 1, rule_y + rule_h - 1], fill=(*SEOUL_ROSE, 255))

    ch_y = int(round(0.168 * ch))
    ch_max_w = _max_w(ch_y + 44 * s, x_start=header_x)
    ch_font, ch_text, _ = _fit_text(
        hd, channel_name, ch_max_w, start_size=int(round(42 * s)), min_size=int(round(24 * s)),
        font_path=display_font_path(channel_name),
    )
    if ch_text:
        _draw_wordmark(
            header_layer, header_x, ch_y, ch_text, ch_font,
            shadow_offset=sh_off_sm, shadow_fill=SUBTITLE_SHADOW_RGBA,
        )

    # 3-line stacked title layers.
    title_slots_y = (
        int(round(0.278 * ch)),
        int(round(0.396 * ch)),
        int(round(0.514 * ch)),
    )
    # Barlow titles: a TOP N count line in Signal Gold, every other line in Warm Paper.
    title_max_ws = [_max_w(slot_y + 112 * s) for slot_y in title_slots_y]
    tmp_draw = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    uniform_size = int(round(124 * s))
    for i, raw_line in enumerate(copy_obj.title_lines[:3]):
        cleaned = normalize_text(raw_line).strip()
        if not cleaned:
            continue
        _, _, fitted = _fit_text(
            tmp_draw, cleaned, title_max_ws[i],
            start_size=int(round(124 * s)), min_size=int(round(68 * s)),
            font_path=display_font_path(cleaned),
        )
        uniform_size = min(uniform_size, fitted)

    sh_off_lg = (0, max(2, int(round(5 * s))))
    title_layers: list[Image.Image] = []
    for idx, slot_y in enumerate(title_slots_y):
        layer = Image.new("RGBA", (slab_w, ch), (0, 0, 0, 0))
        raw_line = copy_obj.title_lines[idx] if idx < len(copy_obj.title_lines) else ""
        if normalize_text(raw_line).strip():
            color = (*title_line_color(raw_line), 255)
            td = ImageDraw.Draw(layer)
            font, text, _ = _fit_text(
                td, raw_line, title_max_ws[idx],
                start_size=uniform_size, min_size=int(round(36 * s)),
                font_path=display_font_path(raw_line),
            )
            _, by0, _, by1 = _measured_ink_box(td, font, text)
            ink_h = by1 - by0
            slot_h = int(round(98 * s))
            target_y = slot_y + max(0, (slot_h - ink_h) // 2)
            _draw_shadowed_text(
                td, left_x, target_y, text, font, color,
                shadow_offset=sh_off_lg, shadow_fill=SHADOW_RGBA,
            )
        title_layers.append(layer)

    # Seoul Rose date strip layer with Obsidian ink.
    date_layer = Image.new("RGBA", (slab_w, ch), (0, 0, 0, 0))
    dd = ImageDraw.Draw(date_layer)
    badge_y0 = int(round(0.680 * ch))
    badge_h = max(24, int(round(0.082 * ch)))
    badge_y1 = badge_y0 + badge_h
    badge_max_w = _max_w(badge_y1)
    badge_pad_x = max(12, int(round(28 * s)))
    date_font, date_text, _ = _fit_text(
        dd, copy_obj.date_label, max(40, badge_max_w - 2 * badge_pad_x),
        start_size=int(round(40 * s)), min_size=int(round(18 * s)),
        font_path=font_path,
    )
    if date_text:
        dbx0, dby0, dbx1, dby1 = _measured_ink_box(dd, date_font, date_text)
        ink_w = dbx1 - dbx0
        ink_h = dby1 - dby0
        min_badge_w = min(badge_max_w, int(round(0.225 * cw)))
        badge_w = min(badge_max_w, max(min_badge_w, ink_w + 2 * badge_pad_x))
        dd.rectangle([left_x, badge_y0, left_x + badge_w - 1, badge_y1 - 1], fill=(*SEOUL_ROSE, 255))
        tx = left_x + (badge_w - ink_w) // 2 - dbx0
        ty = badge_y0 + (badge_h - ink_h) // 2 - dby0
        overlay._draw_at_origin(dd, tx, ty, date_text, date_font, (*STAGE_OBSIDIAN, 255))

    # Count subtitle layer.
    subtitle_layer = Image.new("RGBA", (slab_w, ch), (0, 0, 0, 0))
    sd = ImageDraw.Draw(subtitle_layer)
    sub_y = int(round(0.805 * ch))
    sub_max_w = _max_w(sub_y + 38 * s)
    sub_font, sub_text, _ = _fit_text(
        sd, copy_obj.subtitle, sub_max_w,
        start_size=int(round(32 * s)), min_size=int(round(16 * s)),
        font_path=UI_SEMIBOLD_FONT_PATH,
    )
    if sub_text:
        _draw_shadowed_text(
            sd, left_x, sub_y, sub_text, sub_font, (*MUTED_NEUTRAL, 255),
            shadow_offset=sh_off_sm, shadow_fill=SUBTITLE_SHADOW_RGBA,
        )

    # Pre-composited settled patch for ultra-fast hold frames.
    hold_patch = slab_patch.copy()
    hold_patch.alpha_composite(header_layer, (0, 0))
    for tl in title_layers:
        hold_patch.alpha_composite(tl, (0, 0))
    hold_patch.alpha_composite(date_layer, (0, 0))
    hold_patch.alpha_composite(subtitle_layer, (0, 0))

    return {
        "cw": cw,
        "ch": ch,
        "scale": s,
        "slab_w": slab_w,
        "slab_patch": slab_patch,
        "header_layer": header_layer,
        "title_layers": title_layers,
        "date_layer": date_layer,
        "subtitle_layer": subtitle_layer,
        "hold_patch": hold_patch,
        "seal_diameter": seal_diameter,
        "seal_box": seal_box,
        "seal_cx": seal_cx,
        "seal_cy": seal_cy,
        "seal_core_cache": seal_core_cache,
    }


def _composite_shifted_patch(
    canvas: Image.Image,
    patch: Image.Image,
    dx: int,
    alpha_mult: float = 1.0,
) -> None:
    if alpha_mult <= 0.001:
        return
    pw, ph = patch.size
    if dx >= canvas.width or dx + pw <= 0:
        return
    src_x0 = max(0, -dx)
    src_x1 = min(pw, canvas.width - dx)
    if src_x1 <= src_x0:
        return
    cropped = patch.crop((src_x0, 0, src_x1, ph))
    if alpha_mult < 0.999:
        cropped = _scale_layer_alpha(cropped, alpha_mult)
    canvas.alpha_composite(cropped, (max(0, dx), 0))


def render_intro_frame(
    layers: dict,
    t: float,
    duration: float = DEFAULT_INTRO_DURATION,
    *,
    seal_scale: int = 4,
) -> Image.Image:
    """
    Render one transparent RGBA `(cw, ch)` frame of the Cold-Open Pre-Chorus
    Intro overlay at timestamp `t` in `[0, duration]`.
    """
    cw = layers["cw"]
    ch = layers["ch"]
    s = layers["scale"]
    slab_w = layers["slab_w"]

    frame = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    if t >= duration - 1e-6 or duration <= 0:
        return frame

    enter_end = min(0.85, duration * 0.35)
    exit_dur = min(0.55, duration * 0.28)
    exit_start = max(enter_end, duration - exit_dur)
    slide_px = max(14, int(round(42 * s)))

    cascade_layers = [
        layers["header_layer"],
        *layers["title_layers"],
        layers["date_layer"],
        layers["subtitle_layer"],
    ]

    if t < enter_end:
        f_scale = enter_end / 0.85
        p_slab = _clamp01(t / max(0.50 * f_scale, 1e-6))
        e_slab = overlay._ease_out_cubic(p_slab)
        slab_dx = -int(round(slab_w * (1.0 - e_slab)))
        _composite_shifted_patch(frame, layers["slab_patch"], slab_dx, alpha_mult=1.0)

        p_seal = _clamp01((t - 0.15 * f_scale) / max(0.60 * f_scale, 1e-6))
        if p_seal > 0.001:
            seal_img = render_k_seal_frame(
                t,
                diameter=layers["seal_diameter"],
                box_size=layers["seal_box"],
                scale=seal_scale,
                form_progress=p_seal,
            )
            sx = layers["seal_cx"] - seal_img.width // 2 + int(round(slab_dx * 0.15))
            sy = layers["seal_cy"] - seal_img.height // 2
            _composite_shifted_patch(
                frame,
                _embed_sprite(seal_img, slab_w, ch, sx, sy),
                0,
                alpha_mult=1.0,
            )

        stagger = 0.068 * f_scale
        item_dur = 0.30 * f_scale
        base_start = 0.20 * f_scale
        for idx, item_layer in enumerate(cascade_layers):
            t0 = base_start + idx * stagger
            p_item = _clamp01((t - t0) / max(item_dur, 1e-6))
            if p_item <= 0.001:
                continue
            e_item = overlay._ease_out_cubic(p_item)
            dx = -int(round(slide_px * (1.0 - e_item))) + int(round(slab_dx * 0.25))
            _composite_shifted_patch(frame, item_layer, dx, alpha_mult=e_item)
        return frame

    if t < exit_start:
        # Fast living hold: pre-composited slab + text + spinning Orbital K Seal.
        frame.alpha_composite(layers["hold_patch"], (0, 0))
        seal_img = render_k_seal_frame(
            t,
            diameter=layers["seal_diameter"],
            box_size=layers["seal_box"],
            scale=seal_scale,
            cached_core=layers["seal_core_cache"],
        )
        sx = layers["seal_cx"] - seal_img.width // 2
        sy = layers["seal_cy"] - seal_img.height // 2
        frame.alpha_composite(seal_img, (sx, sy))
        return frame

    # Choreographed reverse exit finishing at alpha 0 on exact beat-drop frame.
    pe = _clamp01((t - exit_start) / max(exit_dur, 1e-6))
    p_slab = _clamp01((pe - 0.12) / 0.88)
    e_slab = overlay._ease_in_cubic(p_slab)
    slab_dx = -int(round((slab_w + 16) * e_slab))
    slab_alpha = 1.0 - _clamp01((pe - 0.82) / 0.18)
    _composite_shifted_patch(frame, layers["slab_patch"], slab_dx, alpha_mult=slab_alpha)

    p_seal_exit = _clamp01(pe / 0.72)
    if p_seal_exit < 0.999:
        seal_img = render_k_seal_frame(
            t,
            diameter=layers["seal_diameter"],
            box_size=layers["seal_box"],
            scale=seal_scale,
            exit_progress=p_seal_exit,
        )
        sx = layers["seal_cx"] - seal_img.width // 2 + slab_dx
        sy = layers["seal_cy"] - seal_img.height // 2
        if sx + seal_img.width > 0:
            _composite_shifted_patch(
                frame,
                _embed_sprite(seal_img, slab_w, ch, layers["seal_cx"] - seal_img.width // 2, sy),
                slab_dx,
                alpha_mult=1.0,
            )

    n_items = len(cascade_layers)
    for rev_idx, item_layer in enumerate(reversed(cascade_layers)):
        item_start = (rev_idx / max(n_items, 1)) * 0.24
        p_item = _clamp01((pe - item_start) / 0.48)
        if p_item >= 0.999:
            continue
        e_item = overlay._ease_in_cubic(p_item)
        dx = slab_dx - int(round(slide_px * 0.7 * e_item))
        _composite_shifted_patch(frame, item_layer, dx, alpha_mult=(1.0 - e_item))

    return frame


def _embed_sprite(
    sprite: Image.Image,
    width: int,
    height: int,
    x: int,
    y: int,
) -> Image.Image:
    buf = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    if x + sprite.width <= 0 or x >= width or y + sprite.height <= 0 or y >= height:
        return buf
    sx0 = max(0, -x)
    sy0 = max(0, -y)
    sx1 = min(sprite.width, width - x)
    sy1 = min(sprite.height, height - y)
    if sx1 > sx0 and sy1 > sy0:
        buf.alpha_composite(sprite.crop((sx0, sy0, sx1, sy1)), (max(0, x), max(0, y)))
    return buf


def render_intro_animation(
    copy_obj: ThumbnailCopy,
    out_path: str | Path,
    *,
    cw: int = 1920,
    ch: int = 1080,
    fps: int = 30,
    duration: float = DEFAULT_INTRO_DURATION,
    font_path: str = DEFAULT_FONT_PATH,
    channel_name: str = DEFAULT_CHANNEL_NAME,
    slab_alpha_left: float = DEFAULT_INTRO_SLAB_ALPHA_LEFT,
    slab_alpha_right: float = DEFAULT_INTRO_SLAB_ALPHA_RIGHT,
) -> tuple[Path, int]:
    """
    Encode the Cold-Open Pre-Chorus Intro transparent RGBA overlay animation
    as a QuickTime Animation (`qtrle`) `.mov` file and return `(path, n_frames)`.
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_frames = max(1, int(round(float(duration) * fps)))
    eff_duration = n_frames / float(fps)

    layers = build_intro_layers(
        copy_obj,
        cw=cw,
        ch=ch,
        font_path=font_path,
        channel_name=channel_name,
        slab_alpha_left=slab_alpha_left,
        slab_alpha_right=slab_alpha_right,
    )

    staged = out.parent / f".{out.name}.{os.getpid()}.tmp.mov"
    staged.unlink(missing_ok=True)
    # Final frame hits exact `eff_duration` so alpha reaches 0 right on the beat drop.
    frames = (
        render_intro_frame(
            layers,
            eff_duration if (n_frames > 1 and fi == n_frames - 1) else (fi / float(fps)),
            duration=eff_duration,
            seal_scale=4,
        )
        for fi in range(n_frames)
    )
    try:
        rc, stderr_text = overlay._encode_qtrle(frames, cw, ch, fps, staged)
        if rc != 0 or not staged.is_file() or staged.stat().st_size <= 0:
            raise RuntimeError(
                f"Intro animation encode failed (ffmpeg exit {rc}): {stderr_text[-400:]}"
            )
        os.replace(staged, out)
    finally:
        staged.unlink(missing_ok=True)

    return out, n_frames


def build_year_card_layers(
    year: int | str,
    *,
    cw: int = 1920,
    ch: int = 1080,
    kicker: str = DEFAULT_YEAR_CARD_KICKER,
    font_path: str = DEFAULT_FONT_PATH,
    slab_alpha_left: float = DEFAULT_INTRO_SLAB_ALPHA_LEFT,
    slab_alpha_right: float = DEFAULT_INTRO_SLAB_ALPHA_RIGHT,
) -> dict:
    """
    Pre-build static RGBA sublayers for a 16:9 Year Chapter Card overlay at
    `(cw, ch)`: translucent angled Velvet Plum slab with Seoul Rose left spine,
    Signal Gold diagonal edge, micro-dot grid, kicker (Signal Gold for a TOP N
    count), Seoul Rose accent rule, and Warm Paper Barlow year.
    """
    year_text = normalize_text(str(year)).strip()
    if not year_text:
        raise ValueError("year must be non-empty")
    kicker_clean = normalize_text(str(kicker or "")).strip()
    year_font_path = display_font_path(year_text)

    s = ch / 1080.0
    edge_w = max(3.0, _DIAGONAL_EDGE_REF_PX * s)
    left_x = int(round(0.044 * cw))
    right_clearance = max(16, int(round(36 * s)))

    def _max_w(y_bottom: float, x_start: int = left_x) -> int:
        inner_edge = _intro_slab_edge_x(y_bottom, cw, ch) - (edge_w * 0.6)
        return max(40, int(math.floor(inner_edge - right_clearance - x_start)))

    slab_patch, slab_w = _render_intro_slab_layer(
        cw,
        ch,
        supersample=4,
        alpha_left=slab_alpha_left,
        alpha_right=slab_alpha_right,
    )

    tmp_draw = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    # Fit the year size against all four-digit strings so every year shares the exact same scale.
    year_max_w = _max_w(0.62 * ch)
    year_start = int(round(248 * s))
    year_min = int(round(96 * s))
    year_size = year_start
    ref_candidates = [year_text]
    if len(year_text) == 4 and year_text.isdigit():
        ref_candidates.extend(f"{d * 4}" for d in "0123456789")
    for sample in ref_candidates:
        _, _, fitted = _fit_text(
            tmp_draw, sample, year_max_w,
            start_size=year_start, min_size=year_min, font_path=year_font_path,
        )
        year_size = min(year_size, fitted)
    year_font = _load_font(year_size, year_font_path)
    if _layout_ink_box(tmp_draw, year_font, year_text)[2] - _layout_ink_box(tmp_draw, year_font, year_text)[0] > year_max_w:
        year_font, year_text, year_size = _fit_text(
            tmp_draw, year_text, year_max_w,
            start_size=year_size, min_size=max(24, int(round(48 * s))), font_path=year_font_path,
        )

    kicker_max_w = _max_w(0.42 * ch)
    kicker_font, kicker_text, _ = _fit_text(
        tmp_draw, kicker_clean, kicker_max_w,
        start_size=int(round(52 * s)), min_size=int(round(22 * s)), font_path=font_path,
    )

    ref_year_box = _measured_ink_box(tmp_draw, year_font, "0000" if year_text.isdigit() else year_text)
    year_ref_h = max(1, ref_year_box[3] - ref_year_box[1])
    kicker_ref_box = _measured_ink_box(tmp_draw, kicker_font, kicker_text or "TOP 10")
    kicker_ref_h = max(1, kicker_ref_box[3] - kicker_ref_box[1])

    rule_h = max(3, int(round(5 * s)))
    gap_kr = max(10, int(round(20 * s)))
    gap_ry = max(16, int(round(32 * s)))
    has_kicker = bool(kicker_text)
    lockup_h = (kicker_ref_h + gap_kr + rule_h + gap_ry if has_kicker else 0) + year_ref_h
    lockup_top = int(round(0.47 * ch - lockup_h / 2.0))

    kicker_layer = Image.new("RGBA", (slab_w, ch), (0, 0, 0, 0))
    kd = ImageDraw.Draw(kicker_layer)
    boxes: dict[str, tuple[int, int, int, int]] = {}
    sh_off_sm = (0, max(2, int(round(3 * s))))
    if has_kicker:
        kicker_y = lockup_top
        boxes["kicker"] = _draw_shadowed_text(
            kd, left_x, kicker_y, kicker_text, kicker_font, (*title_line_color(kicker_text), 255),
            shadow_offset=sh_off_sm, shadow_fill=SHADOW_RGBA,
        )
        rule_y = kicker_y + kicker_ref_h + gap_kr
        rule_w = min(int(round(144 * s)), _max_w(rule_y + rule_h))
        kd.rectangle(
            [left_x, rule_y, left_x + rule_w - 1, rule_y + rule_h - 1],
            fill=(*SEOUL_ROSE, 255),
        )
        boxes["rule"] = (left_x, rule_y, left_x + rule_w, rule_y + rule_h)
        year_y = rule_y + rule_h + gap_ry
    else:
        year_y = lockup_top

    year_layer = Image.new("RGBA", (slab_w, ch), (0, 0, 0, 0))
    yd = ImageDraw.Draw(year_layer)
    sh_off_lg = (0, max(3, int(round(6 * s))))
    # Anchor vertically to the fixed digit reference box so baselines never drift between years.
    boxes["year"] = _draw_shadowed_text(
        yd, left_x, year_y, year_text, year_font, (*WARM_PAPER, 255),
        shadow_offset=sh_off_lg, shadow_fill=SHADOW_RGBA,
        ref_top=ref_year_box[1],
    )

    hold_patch = slab_patch.copy()
    hold_patch.alpha_composite(kicker_layer, (0, 0))
    hold_patch.alpha_composite(year_layer, (0, 0))

    return {
        "year": year_text,
        "kicker": kicker_text,
        "cw": cw,
        "ch": ch,
        "scale": s,
        "slab_w": slab_w,
        "slab_patch": slab_patch,
        "kicker_layer": kicker_layer,
        "year_layer": year_layer,
        "hold_patch": hold_patch,
        "boxes": boxes,
    }


@lru_cache(maxsize=32)
def _cached_year_card_layers(
    year: str,
    cw: int,
    ch: int,
    kicker: str,
    font_path: str,
    slab_alpha_left: float,
    slab_alpha_right: float,
) -> dict:
    return build_year_card_layers(
        year,
        cw=cw,
        ch=ch,
        kicker=kicker,
        font_path=font_path,
        slab_alpha_left=slab_alpha_left,
        slab_alpha_right=slab_alpha_right,
    )


def render_year_card_frame(
    layers: dict,
    t: float,
    *,
    duration: float = DEFAULT_YEAR_CARD_DURATION,
    enter_duration: float = DEFAULT_YEAR_CARD_ENTER_DURATION,
    exit_duration: float = DEFAULT_YEAR_CARD_EXIT_DURATION,
) -> Image.Image:
    """
    Render one transparent RGBA `(cw, ch)` frame of a Year Chapter Card overlay
    at timestamp `t` in `[0, duration]` (default 0.45 s in, 1.60 s hold, 0.45 s out).
    """
    cw = layers["cw"]
    ch = layers["ch"]
    s = layers["scale"]
    slab_w = layers["slab_w"]

    frame = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    if duration <= 0.0 or t < 0.0 or t >= duration - 1e-6:
        return frame

    enter_end = min(max(0.0, float(enter_duration)), duration * 0.5)
    exit_dur = min(max(0.0, float(exit_duration)), max(0.0, duration - enter_end))
    exit_start = max(enter_end, duration - exit_dur)
    slide_px = max(14, int(round(40 * s)))
    items = (layers["kicker_layer"], layers["year_layer"])

    if enter_end > 1e-6 and t < enter_end:
        f_scale = enter_end / DEFAULT_YEAR_CARD_ENTER_DURATION
        p_slab = _clamp01(t / max(0.30 * f_scale, 1e-6))
        e_slab = overlay._ease_out_cubic(p_slab)
        slab_dx = -int(round(slab_w * (1.0 - e_slab)))
        _composite_shifted_patch(frame, layers["slab_patch"], slab_dx, alpha_mult=1.0)

        starts = (0.10 * f_scale, 0.16 * f_scale)
        item_dur = 0.29 * f_scale
        for item_layer, t0 in zip(items, starts):
            p_item = _clamp01((t - t0) / max(item_dur, 1e-6))
            if p_item <= 0.001:
                continue
            e_item = overlay._ease_out_cubic(p_item)
            dx = -int(round(slide_px * (1.0 - e_item))) + int(round(slab_dx * 0.25))
            _composite_shifted_patch(frame, item_layer, dx, alpha_mult=e_item)
        return frame

    if t < exit_start:
        frame.alpha_composite(layers["hold_patch"], (0, 0))
        return frame

    pe = _clamp01((t - exit_start) / max(exit_dur, 1e-6))
    p_slab = _clamp01((pe - 0.12) / 0.88)
    e_slab = overlay._ease_in_cubic(p_slab)
    slab_dx = -int(round((slab_w + 16) * e_slab))
    slab_alpha = 1.0 - _clamp01((pe - 0.82) / 0.18)
    _composite_shifted_patch(frame, layers["slab_patch"], slab_dx, alpha_mult=slab_alpha)

    exit_starts = (0.00, 0.10)
    for item_layer, item_start in zip(reversed(items), exit_starts):
        p_item = _clamp01((pe - item_start) / 0.56)
        if p_item >= 0.999:
            continue
        e_item = overlay._ease_in_cubic(p_item)
        dx = slab_dx - int(round(slide_px * 0.7 * e_item))
        _composite_shifted_patch(frame, item_layer, dx, alpha_mult=(1.0 - e_item))
    return frame


def render_year_card_overlay(
    year: int | str,
    frame_size: tuple[int, int],
    t: float,
    *,
    duration: float = DEFAULT_YEAR_CARD_DURATION,
    enter_duration: float = DEFAULT_YEAR_CARD_ENTER_DURATION,
    exit_duration: float = DEFAULT_YEAR_CARD_EXIT_DURATION,
    kicker: str = DEFAULT_YEAR_CARD_KICKER,
    font_path: str = DEFAULT_FONT_PATH,
    slab_alpha_left: float = DEFAULT_INTRO_SLAB_ALPHA_LEFT,
    slab_alpha_right: float = DEFAULT_INTRO_SLAB_ALPHA_RIGHT,
) -> Image.Image:
    """
    Render one transparent RGBA Year Chapter Card overlay frame for `year` at
    `frame_size = (cw, ch)` and timestamp `t`. Cached static layers keep repeated
    calls fast without mutating any external files or clip caches.
    """
    cw, ch = int(frame_size[0]), int(frame_size[1])
    layers = _cached_year_card_layers(
        normalize_text(str(year)).strip(),
        cw,
        ch,
        normalize_text(str(kicker or "")).strip(),
        str(font_path),
        float(_clamp01(slab_alpha_left)),
        float(_clamp01(slab_alpha_right)),
    )
    return render_year_card_frame(
        layers,
        t,
        duration=duration,
        enter_duration=enter_duration,
        exit_duration=exit_duration,
    )


def render_year_card_animation(
    year: int | str,
    out_path: str | Path,
    *,
    cw: int = 1920,
    ch: int = 1080,
    fps: int = 30,
    duration: float = DEFAULT_YEAR_CARD_DURATION,
    enter_duration: float = DEFAULT_YEAR_CARD_ENTER_DURATION,
    exit_duration: float = DEFAULT_YEAR_CARD_EXIT_DURATION,
    kicker: str = DEFAULT_YEAR_CARD_KICKER,
    font_path: str = DEFAULT_FONT_PATH,
    slab_alpha_left: float = DEFAULT_INTRO_SLAB_ALPHA_LEFT,
    slab_alpha_right: float = DEFAULT_INTRO_SLAB_ALPHA_RIGHT,
) -> tuple[Path, int]:
    """
    Encode the Year Chapter Card transparent RGBA overlay animation as a
    QuickTime Animation (`qtrle`) `.mov` file and return `(path, n_frames)`.
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_frames = max(1, int(round(float(duration) * fps)))
    eff_duration = n_frames / float(fps)

    layers = build_year_card_layers(
        year,
        cw=cw,
        ch=ch,
        kicker=kicker,
        font_path=font_path,
        slab_alpha_left=slab_alpha_left,
        slab_alpha_right=slab_alpha_right,
    )

    staged = out.parent / f".{out.name}.{os.getpid()}.tmp.mov"
    staged.unlink(missing_ok=True)
    frames = (
        render_year_card_frame(
            layers,
            eff_duration if (n_frames > 1 and fi == n_frames - 1) else (fi / float(fps)),
            duration=eff_duration,
            enter_duration=enter_duration,
            exit_duration=exit_duration,
        )
        for fi in range(n_frames)
    )
    try:
        rc, stderr_text = overlay._encode_qtrle(frames, cw, ch, fps, staged)
        if rc != 0 or not staged.is_file() or staged.stat().st_size <= 0:
            raise RuntimeError(
                f"Year card animation encode failed (ffmpeg exit {rc}): {stderr_text[-400:]}"
            )
        os.replace(staged, out)
    finally:
        staged.unlink(missing_ok=True)

    return out, n_frames


def snap_intro_to_beat_drop(
    raw_clip: str | Path,
    target_pre_roll: float,
    *,
    window_s: float = DEFAULT_BEAT_SNAP_WINDOW,
    fps: int = 30,
    min_pre_roll: float | None = None,
    max_pre_roll: float | None = None,
) -> float:
    """
    Refine `target_pre_roll` within `+-window_s` to align with the strongest
    local audio onset/energy jump (chorus beat drop), quantized to an exact
    frame boundary. Falls back to the frame-quantized `target_pre_roll` on
    flat/silent audio or probe errors.
    """
    def _quantize(sec: float) -> float:
        return round(max(0.0, sec) * fps) / float(fps)

    target = float(target_pre_roll)
    if target <= 0.0 or window_s <= 0.0:
        return _quantize(target)

    lo_bound = max(0.0, target - window_s)
    hi_bound = target + window_s
    if min_pre_roll is not None:
        lo_bound = max(lo_bound, float(min_pre_roll))
    if max_pre_roll is not None:
        hi_bound = min(hi_bound, float(max_pre_roll))
    if hi_bound <= lo_bound:
        return _quantize(target)

    pad_s = 1.0
    extract_start = max(0.0, lo_bound - pad_s)
    extract_dur = (hi_bound + pad_s) - extract_start

    sr = 8000
    hop_hz = 100
    hop = sr // hop_hz
    cmd = [
        "ffmpeg", "-v", "error",
        "-ss", f"{extract_start:.6f}", "-t", f"{extract_dur:.6f}",
        "-i", str(raw_clip),
        "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "pipe:1",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=20, check=False)
    except (OSError, subprocess.SubprocessError):
        return _quantize(target)
    if res.returncode != 0 or len(res.stdout) < hop * 8:
        return _quantize(target)

    pcm_len = len(res.stdout) - (len(res.stdout) % 2)
    samples = np.frombuffer(res.stdout[:pcm_len], dtype="<i2").astype(np.float64) / 32768.0
    n_hops = len(samples) // hop
    if n_hops < 20:
        return _quantize(target)

    frames_mat = samples[: n_hops * hop].reshape(n_hops, hop)
    rms = np.sqrt(np.mean(frames_mat * frames_mat, axis=1))
    if float(np.percentile(rms, 90)) < 0.015:
        return _quantize(target)

    log_rms = np.log1p(rms * 32.0)
    flux = np.zeros(n_hops, dtype=np.float64)
    flux[1:] = np.maximum(0.0, log_rms[1:] - log_rms[:-1])

    # Search integer frames inside [lo_bound, hi_bound] for the strongest drop jump.
    first_frame = int(math.ceil(lo_bound * fps))
    last_frame = int(math.floor(hi_bound * fps))
    if last_frame < first_frame:
        return _quantize(target)

    step_win = int(round(0.32 * hop_hz))
    best_t = _quantize(target)
    best_score = 0.0
    target_score = 0.0

    for fi in range(first_frame, last_frame + 1):
        cand_t = fi / float(fps)
        h_idx = int(round((cand_t - extract_start) * hop_hz))
        if h_idx < 4 or h_idx >= n_hops - 4:
            continue

        pre_lo = max(0, h_idx - step_win)
        post_hi = min(n_hops, h_idx + step_win)
        pre_energy = float(np.mean(log_rms[pre_lo:h_idx])) if h_idx > pre_lo else 0.0
        post_energy = float(np.mean(log_rms[h_idx:post_hi])) if post_hi > h_idx else 0.0
        energy_jump = max(0.0, post_energy - pre_energy)

        local_flux = float(np.max(flux[max(0, h_idx - 2) : min(n_hops, h_idx + 3)]))
        prior = math.exp(-0.5 * ((cand_t - target) / max(window_s * 0.95, 0.1)) ** 2)
        score = (1.6 * energy_jump + 0.9 * local_flux) * (0.65 + 0.35 * prior)

        if abs(cand_t - target) <= (0.6 / fps):
            target_score = max(target_score, score)
        if score > best_score:
            best_score = score
            best_t = cand_t

    # Only move off the nominal target when there is a meaningful beat/drop jump.
    if best_score < 0.28 or best_score <= target_score * 1.12:
        return _quantize(target)
    return _quantize(best_t)


def _draw_corner_brackets(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    *,
    arm_len: int,
    thickness: int,
    color_rgba: tuple[int, int, int, int],
    progress: float = 1.0,
) -> None:
    """Draw 4 flat L-shaped corner brackets around `box = (x0, y0, x1, y1)`."""
    p = _clamp01(progress)
    if p <= 0.01:
        return
    x0, y0, x1, y1 = box
    arm = max(2, int(round(arm_len * p)))
    th = max(2, int(thickness))

    # Top-left
    draw.rectangle([x0, y0, x0 + arm - 1, y0 + th - 1], fill=color_rgba)
    draw.rectangle([x0, y0, x0 + th - 1, y0 + arm - 1], fill=color_rgba)
    # Top-right
    draw.rectangle([x1 - arm, y0, x1 - 1, y0 + th - 1], fill=color_rgba)
    draw.rectangle([x1 - th, y0, x1 - 1, y0 + arm - 1], fill=color_rgba)
    # Bottom-left
    draw.rectangle([x0, y1 - th, x0 + arm - 1, y1 - 1], fill=color_rgba)
    draw.rectangle([x0, y1 - arm, x0 + th - 1, y1 - 1], fill=color_rgba)
    # Bottom-right
    draw.rectangle([x1 - arm, y1 - th, x1 - 1, y1 - 1], fill=color_rgba)
    draw.rectangle([x1 - th, y1 - arm, x1 - 1, y1 - 1], fill=color_rgba)


def build_outro_layers(
    *,
    cw: int = 1920,
    ch: int = 1080,
    font_path: str = DEFAULT_FONT_PATH,
    channel_name: str = DEFAULT_CHANNEL_NAME,
    right_label: str = DEFAULT_OUTRO_RIGHT_LABEL,
    subscribe_label: str = DEFAULT_SUBSCRIBE_LABEL,
) -> dict:
    """
    Pre-build static layers and exact layout geometry for the YouTube
    End-Screen Outro scaled proportionally to `(cw, ch)`.
    """
    s = ch / 1080.0
    spine_w = max(4, int(round(0.0104 * cw)))
    rail_x0 = int(round(0.044 * cw))
    rail_x1 = int(round(0.956 * cw))
    rail_h = max(2, int(round(3.0 * s)))
    top_rail_y = int(round(0.050 * ch))
    bottom_rail_y = int(round(0.888 * ch))

    band_y0 = int(round(0.578 * ch))
    band_y1 = int(round(0.880 * ch))

    # Two symmetric exact 16:9 End Screen video card boxes.
    card_h = int(round(0.365 * ch))
    card_w = int(round(card_h * 16.0 / 9.0))
    gap = int(round(0.066 * cw))
    cx = cw // 2
    card_y0 = int(round(0.180 * ch))
    card_y1 = card_y0 + card_h
    left_x0 = cx - gap // 2 - card_w
    right_x0 = cx + gap // 2
    left_card = (left_x0, card_y0, left_x0 + card_w, card_y1)
    right_card = (right_x0, card_y0, right_x0 + card_w, card_y1)

    # Static background ground (Stage Obsidian + micro-dot grid + Velvet Plum lower band + rails + header).
    bg = Image.new("RGBA", (cw, ch), (*STAGE_OBSIDIAN, 255))
    dot_step = max(12, int(round(36 * s)))
    dot_sz = max(1, int(round(2.5 * s)))
    _draw_micro_dot_grid(bg, spine_w, 0, cw, ch, spacing=dot_step, dot_rgba=(*WARM_PAPER, 30), dot_size=dot_sz)

    recess = Image.new("RGBA", (cw - spine_w, band_y1 - band_y0), (*RECESSED_BAND_RGB, 255))
    _draw_micro_dot_grid(
        recess, 0, 0, recess.width, recess.height,
        spacing=dot_step, dot_rgba=(*WARM_PAPER, 22), dot_size=dot_sz,
    )
    bg.alpha_composite(recess, (spine_w, band_y0))

    draw = ImageDraw.Draw(bg)
    draw.rectangle([0, 0, spine_w - 1, ch - 1], fill=(*SEOUL_ROSE, 255))
    draw.rectangle([rail_x0, top_rail_y, rail_x1 - 1, top_rail_y + rail_h - 1], fill=(*HAIRLINE, 255))
    draw.rectangle([rail_x0, bottom_rail_y, rail_x1 - 1, bottom_rail_y + rail_h - 1], fill=(*HAIRLINE, 255))

    div_h = max(1, int(round(2 * s)))
    draw.rectangle([rail_x0, band_y0, rail_x1 - 1, band_y0 + div_h - 1], fill=OUTRO_DIVIDER_RGBA)

    # Header below the top rail: K-TOTAL wordmark left, label right.
    hdr_y = int(round(0.088 * ch))
    hdr_font = _load_font(int(round(28 * s)), font_path)
    mark_font = _load_font(int(round(28 * s)), display_font_path(channel_name))
    sh_off = (0, max(1, int(round(2 * s))))
    _draw_wordmark(
        bg, int(round(0.052 * cw)), hdr_y, channel_name, mark_font,
        shadow_offset=sh_off, shadow_fill=SUBTITLE_SHADOW_RGBA,
    )
    rx0, _, rx1, _ = _measured_ink_box(draw, hdr_font, right_label)
    right_w = rx1 - rx0
    _draw_shadowed_text(
        draw, int(round(0.948 * cw)) - right_w, hdr_y, right_label, hdr_font, (*MUTED_NEUTRAL, 255),
        shadow_offset=sh_off, shadow_fill=SUBTITLE_SHADOW_RGBA,
    )

    # Centered Subscribe Orbital K Seal placement + SUBSCRIBE label above bottom rail.
    seal_diameter = max(64, int(round(0.192 * ch)))
    seal_box = int(round(seal_diameter * 1.24))
    if seal_box % 2 != 0:
        seal_box += 1
    seal_cx = cw // 2
    seal_cy = int(round(0.706 * ch))
    seal_core_cache = build_k_seal_core_cache(seal_diameter, seal_box, scale=4)

    sub_font = _load_font(int(round(24 * s)), font_path)
    sbx0, sby0, sbx1, sby1 = _measured_ink_box(draw, sub_font, subscribe_label)
    sub_w = sbx1 - sbx0
    sub_h = sby1 - sby0
    sub_y = min(bottom_rail_y - sub_h - max(10, int(round(18 * s))), int(round(0.828 * ch)))
    sub_box = _draw_shadowed_text(
        draw, cx - sub_w // 2, sub_y, subscribe_label, sub_font, (*WARM_PAPER, 255),
        shadow_offset=sh_off, shadow_fill=SUBTITLE_SHADOW_RGBA,
    )

    # Card labels + dark interiors layer (animated in during entrance).
    card_labels_layer = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    cld = ImageDraw.Draw(card_labels_layer)
    lbl_font = _load_font(int(round(24 * s)), font_path)
    tick_w = max(3, int(round(7 * s)))
    tick_h = max(12, int(round(26 * s)))
    tick_gap = max(6, int(round(12 * s)))
    for card_box, label_text in ((left_card, DEFAULT_CARD_LEFT_LABEL), (right_card, DEFAULT_CARD_RIGHT_LABEL)):
        cx0, cy0, _, _ = card_box
        lbl_y = cy0 - tick_h - max(6, int(round(12 * s)))
        cld.rectangle([cx0, lbl_y, cx0 + tick_w - 1, lbl_y + tick_h - 1], fill=(*SEOUL_ROSE, 255))
        _, lby0, _, lby1 = _measured_ink_box(cld, lbl_font, label_text)
        lh = lby1 - lby0
        _draw_shadowed_text(
            cld, cx0 + tick_w + tick_gap, lbl_y + max(0, (tick_h - lh) // 2),
            label_text, lbl_font, (*WARM_PAPER, 245),
            shadow_offset=sh_off, shadow_fill=SUBTITLE_SHADOW_RGBA,
        )

    cards_fill_layer = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    cfd = ImageDraw.Draw(cards_fill_layer)
    border_w = max(1, int(round(2 * s)))
    for card_box in (left_card, right_card):
        cfd.rectangle(card_box, fill=(*CARD_INTERIOR_RGB, 255), outline=(*HAIRLINE, 255), width=border_w)

    bracket_arm = max(12, int(round(0.022 * cw)))
    bracket_th = max(3, int(round(0.0042 * cw)))

    # Pre-built hold base (ground + cards + labels + full corner brackets, minus spinning seal).
    hold_base = bg.copy()
    hold_base.alpha_composite(cards_fill_layer, (0, 0))
    hold_base.alpha_composite(card_labels_layer, (0, 0))
    hbd = ImageDraw.Draw(hold_base)
    _draw_corner_brackets(
        hbd, left_card, arm_len=bracket_arm, thickness=bracket_th, color_rgba=(*SEOUL_ROSE, 255),
    )
    _draw_corner_brackets(
        hbd, right_card, arm_len=bracket_arm, thickness=bracket_th, color_rgba=(*WARM_PAPER, 255),
    )

    return {
        "cw": cw,
        "ch": ch,
        "scale": s,
        "bg": bg,
        "cards_fill_layer": cards_fill_layer,
        "card_labels_layer": card_labels_layer,
        "hold_base": hold_base,
        "left_card": left_card,
        "right_card": right_card,
        "bracket_arm": bracket_arm,
        "bracket_th": bracket_th,
        "top_rail_y": top_rail_y,
        "bottom_rail_y": bottom_rail_y,
        "subscribe_label_bottom": sub_box[3],
        "seal_diameter": seal_diameter,
        "seal_box": seal_box,
        "seal_cx": seal_cx,
        "seal_cy": seal_cy,
        "seal_core_cache": seal_core_cache,
    }


def render_outro_frame(
    layers: dict,
    t: float,
    duration: float = DEFAULT_OUTRO_DURATION,
    *,
    fade_out_duration: float = DEFAULT_OUTRO_VIDEO_FADE_OUT,
    seal_scale: int = 4,
) -> Image.Image:
    """Render one RGB `(cw, ch)` frame of the YouTube End-Screen Outro at `t`."""
    cw = layers["cw"]
    ch = layers["ch"]

    fade_dur = min(max(0.0, float(fade_out_duration)), duration * 0.45)
    fade_start = max(0.0, duration - fade_dur)
    fade_alpha = 1.0
    if fade_dur > 0.0 and t > fade_start:
        pf = _clamp01((t - fade_start) / fade_dur)
        smooth_pf = pf * pf * (3.0 - 2.0 * pf)
        fade_alpha = 1.0 - smooth_pf
    if fade_alpha <= 0.002:
        return Image.new("RGB", (cw, ch), (0, 0, 0))

    cards_start = 0.35
    cards_end = min(1.25, duration * 0.45)
    seal_start = 0.25
    seal_end = min(0.95, duration * 0.40)

    in_hold = (t >= max(cards_end, seal_end))
    if in_hold:
        frame = layers["hold_base"].copy()
        seal_img = render_k_seal_frame(
            t,
            diameter=layers["seal_diameter"],
            box_size=layers["seal_box"],
            scale=seal_scale,
            cached_core=layers["seal_core_cache"],
        )
        frame.alpha_composite(
            seal_img,
            (layers["seal_cx"] - seal_img.width // 2, layers["seal_cy"] - seal_img.height // 2),
        )
    else:
        frame = layers["bg"].copy()
        p_cards = _clamp01((t - cards_start) / max(cards_end - cards_start, 1e-6))
        if p_cards > 0.001:
            e_cards = overlay._ease_out_cubic(p_cards)
            frame.alpha_composite(_scale_layer_alpha(layers["cards_fill_layer"], e_cards), (0, 0))
            p_lbl = _clamp01((p_cards - 0.15) / 0.85)
            if p_lbl > 0.001:
                frame.alpha_composite(
                    _scale_layer_alpha(layers["card_labels_layer"], overlay._ease_out_cubic(p_lbl)),
                    (0, 0),
                )
            br_layer = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
            bd = ImageDraw.Draw(br_layer)
            a_br = int(round(255 * min(1.0, p_cards * 1.4)))
            _draw_corner_brackets(
                bd, layers["left_card"],
                arm_len=layers["bracket_arm"], thickness=layers["bracket_th"],
                color_rgba=(*SEOUL_ROSE, a_br), progress=e_cards,
            )
            _draw_corner_brackets(
                bd, layers["right_card"],
                arm_len=layers["bracket_arm"], thickness=layers["bracket_th"],
                color_rgba=(*WARM_PAPER, a_br), progress=e_cards,
            )
            frame.alpha_composite(br_layer, (0, 0))

        p_seal = _clamp01((t - seal_start) / max(seal_end - seal_start, 1e-6))
        if p_seal > 0.001:
            seal_img = render_k_seal_frame(
                t,
                diameter=layers["seal_diameter"],
                box_size=layers["seal_box"],
                scale=seal_scale,
                form_progress=p_seal,
            )
            frame.alpha_composite(
                seal_img,
                (layers["seal_cx"] - seal_img.width // 2, layers["seal_cy"] - seal_img.height // 2),
            )

    rgb = frame.convert("RGB")
    if fade_alpha < 0.998:
        black = Image.new("RGB", (cw, ch), (0, 0, 0))
        rgb = Image.blend(black, rgb, fade_alpha)
    return rgb


def synthesize_outro_chime_wav(
    out_wav: str | Path,
    duration: float = DEFAULT_OUTRO_DURATION,
    *,
    fade_out: float = DEFAULT_OUTRO_AUDIO_FADE_OUT,
    sample_rate: int = _AUDIO_SAMPLE_RATE,
) -> Path:
    """
    Generate a warm 48 kHz 16-bit stereo WAV holding a calm sustained ambient
    chord progression (A3-E4-B4 -> F#3-C#4-A4) normalized around -16 dBFS RMS
    with a smooth fade-out for offline/test outro rendering.
    """
    out_path = Path(out_wav)
    n_samples = max(1, int(round(duration * sample_rate)))
    t = np.arange(n_samples, dtype=np.float64) / float(sample_rate)

    def _pad_chord(freqs: tuple[float, ...], onset: float, hold_s: float, gain: float) -> np.ndarray:
        local = t - onset
        active = local >= 0.0
        sig = np.zeros(n_samples, dtype=np.float64)
        lt = local[active]
        attack = 1.0 - np.exp(-lt / 0.14)
        decay = np.exp(-np.maximum(0.0, lt - hold_s * 0.25) / max(hold_s * 0.75, 0.8))
        env = attack * decay
        acc = np.zeros_like(lt)
        for freq in freqs:
            w = 2.0 * math.pi * freq * lt
            acc += 0.58 * np.sin(w) + 0.18 * np.sin(2.0 * w) * np.exp(-lt / 2.2) + 0.10 * np.sin(0.5 * w)
        sig[active] = gain * env * (acc / max(len(freqs), 1))
        return sig

    step = max(2.0, duration / 3.0)
    c1 = _pad_chord((220.00, 329.63, 493.88), 0.0, step * 1.4, 1.00)
    c2 = _pad_chord((185.00, 277.18, 440.00), step, step * 1.4, 0.96)
    c3 = _pad_chord((164.81, 246.94, 392.00), step * 2.0, step * 1.4, 0.94)

    shift = int(round(0.004 * sample_rate))
    left = c1 + c2 + c3
    right = np.roll(c1, shift) * 0.97 + np.roll(c2, -shift) * 1.03 + np.roll(c3, shift) * 0.98
    right[:shift] = left[:shift]
    right[-shift:] = left[-shift:]

    fo = max(0.2, min(float(fade_out), duration * 0.45))
    fade_start = max(0.0, duration - fo)
    fade_mask = np.ones(n_samples, dtype=np.float64)
    in_fade = t >= fade_start
    if np.any(in_fade):
        u = np.clip((t[in_fade] - fade_start) / max(fo, 1e-6), 0.0, 1.0)
        fade_mask[in_fade] = 0.5 * (1.0 + np.cos(math.pi * u))

    stereo = np.stack([left * fade_mask, right * fade_mask], axis=1)
    rms = float(np.sqrt(np.mean(stereo * stereo)))
    if rms > 1e-9:
        target_rms = 10.0 ** (-16.0 / 20.0)
        scale = target_rms / rms
        peak = float(np.max(np.abs(stereo)))
        if peak * scale > 0.85:
            scale = 0.85 / peak
        stereo *= scale

    pcm = np.clip(np.round(stereo * 32767.0), -32768, 32767).astype("<i2")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return out_path


def _resolve_repo_path(path_value: str | Path) -> Path:
    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path
    return config.REPO_ROOT / path


def _audio_cache_meta_path(cache_path: Path) -> Path:
    return cache_path.with_name(f"{cache_path.name}.meta.json")


def _write_audio_cache_meta(cache_path: Path, audio_url: str, audio_start: float) -> None:
    meta_path = _audio_cache_meta_path(cache_path)
    tmp_meta = meta_path.parent / f".{meta_path.name}.{os.getpid()}.tmp"
    payload = json.dumps(
        {"audio_url": audio_url, "audio_start": round(float(audio_start), 4)},
        sort_keys=True,
    )
    try:
        tmp_meta.write_text(payload, encoding="utf-8")
        os.replace(tmp_meta, meta_path)
    finally:
        tmp_meta.unlink(missing_ok=True)


def _audio_cache_matches(cache_path: Path, audio_url: str, audio_start: float) -> bool:
    meta_path = _audio_cache_meta_path(cache_path)
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if not isinstance(meta, dict):
            return False
        try:
            cached_start = float(meta.get("audio_start", 0.0))
        except (TypeError, ValueError):
            return False
        return (
            meta.get("audio_url") == audio_url
            and abs(cached_start - float(audio_start)) < 1e-3
        )
    return (
        audio_url == DEFAULT_OUTRO_AUDIO_URL
        and abs(float(audio_start) - DEFAULT_OUTRO_AUDIO_START) < 1e-3
    )


def _download_outro_audio_section(
    cache_path: Path,
    audio_url: str,
    *,
    audio_start: float = DEFAULT_OUTRO_AUDIO_START,
    timeout: int = _AUDIO_DOWNLOAD_TIMEOUT_S,
) -> Path | None:
    """Download and cache a 25 s outro audio section once via guest-first yt-dlp + ffmpeg."""
    start_s = max(0.0, float(audio_start))
    end_s = start_s + _OUTRO_DOWNLOAD_WINDOW_S

    def _on_error(kind: str, err: Exception | None) -> None:
        if kind == "failed":
            print(f"  [outro] Outro audio download failed ({err}); using synthesized chord.")
        else:
            print("  [outro] Outro audio download unavailable; using synthesized chord.")

    result = encoding.download_audio_m4a(
        cache_path,
        audio_url,
        section=(start_s, end_s),
        tmp_prefix="outro_audio_",
        sample_rate=_AUDIO_SAMPLE_RATE,
        timeout=timeout,
        faststart=False,
        on_error=_on_error,
    )
    if result is not None:
        _write_audio_cache_meta(cache_path, audio_url, start_s)
    return result


def _prepare_outro_audio_wav(
    audio_path: Path,
    out_wav: Path,
    *,
    duration: float,
    audio_start: float = DEFAULT_OUTRO_AUDIO_START,
    fade_out: float = DEFAULT_OUTRO_AUDIO_FADE_OUT,
) -> bool:
    """Trim, normalize (-16 LUFS), and fade out cached outro audio into 48 kHz stereo WAV."""
    dur = max(0.5, float(duration))
    start_s = max(0.0, float(audio_start))
    fo = max(0.0, min(float(fade_out), dur * 0.45))
    fade_out_start = max(0.0, dur - fo)

    filters = [
        f"atrim=start={start_s:.3f}",
        "asetpts=PTS-STARTPTS",
        f"apad=whole_dur={dur:.3f}",
        f"atrim=0:{dur:.3f}",
        f"aresample={_AUDIO_SAMPLE_RATE}",
        f"aformat=sample_fmts=fltp:sample_rates={_AUDIO_SAMPLE_RATE}:channel_layouts=stereo",
        "loudnorm=I=-16:TP=-1.5:LRA=11",
    ]
    if fo > 0.0:
        filters.append(f"afade=t=out:st={fade_out_start:.3f}:d={fo:.3f}:curve=qsin")

    try:
        res = subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y",
                "-i", str(audio_path),
                "-vn",
                "-af", ",".join(filters),
                "-c:a", "pcm_s16le",
                "-ar", str(_AUDIO_SAMPLE_RATE),
                "-ac", "2",
                str(out_wav),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False

    return res.returncode == 0 and out_wav.is_file() and out_wav.stat().st_size > 44


def _resolve_outro_audio(
    bookends_cfg: dict,
    *,
    outro_audio_path: str | Path | None = None,
    offline: bool = False,
) -> tuple[Path | None, bool]:
    """Return `(audio_path, is_presliced_cache)` for outro background audio."""
    if outro_audio_path is not None:
        explicit = _resolve_repo_path(outro_audio_path)
        return (explicit if explicit.is_file() and explicit.stat().st_size > 0 else None), False

    cache_path = _resolve_repo_path(bookends_cfg["outro_audio_cache_path"])
    audio_url = bookends_cfg["outro_audio_url"]
    audio_start = float(bookends_cfg["outro_audio_start"])

    has_cache = cache_path.is_file() and cache_path.stat().st_size > 0
    if has_cache:
        if offline or not audio_url or _audio_cache_matches(cache_path, audio_url, audio_start):
            return cache_path, True

    if not offline and audio_url:
        downloaded = _download_outro_audio_section(
            cache_path,
            audio_url,
            audio_start=audio_start,
        )
        if downloaded is not None:
            return downloaded, True
    return (cache_path, True) if has_cache else (None, False)


def render_outro_clip(
    style: dict,
    output_path: str | Path,
    *,
    duration: float | None = None,
    codec: str | None = None,
    offline: bool = False,
    outro_audio_path: str | Path | None = None,
) -> Path:
    """
    Render the 15.0 s YouTube End-Screen Outro MP4 (`cw x ch`, `fps`, H.264 +
    48 kHz stereo AAC) atomically to `output_path` with HW-encoder CPU fallback.
    """
    cfg = get_bookends_config(style)
    effective_duration = float(cfg["outro_duration"] if duration is None else duration)
    if effective_duration <= 0:
        raise ValueError(f"duration must be positive: {effective_duration!r}")

    canvas = style.get("canvas", {})
    cw = int(canvas.get("width", 1920))
    ch = int(canvas.get("height", 1080))
    fps = int(canvas.get("fps", 30))
    n_frames = max(1, int(round(effective_duration * fps)))
    fade_out_v = float(cfg["outro_video_fade_out"])
    fade_out_a = float(cfg["outro_audio_fade_out"])
    font_path = style.get("font_bold") or DEFAULT_FONT_PATH

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    layers = build_outro_layers(
        cw=cw,
        ch=ch,
        font_path=font_path,
        channel_name=cfg["channel_name"],
    )

    with tempfile.TemporaryDirectory(prefix="longform_outro_") as tmp_dir:
        wav_path = Path(tmp_dir) / "outro_audio.wav"
        audio_source, is_presliced = _resolve_outro_audio(
            cfg,
            outro_audio_path=outro_audio_path,
            offline=offline,
        )
        prepared_cached = False
        if audio_source is not None:
            effective_audio_start = 0.0 if is_presliced else float(cfg["outro_audio_start"])
            prepared_cached = _prepare_outro_audio_wav(
                audio_source,
                wav_path,
                duration=effective_duration,
                audio_start=effective_audio_start,
                fade_out=fade_out_a,
            )
        if not prepared_cached:
            synthesize_outro_chime_wav(
                wav_path,
                duration=effective_duration,
                fade_out=fade_out_a,
                sample_rate=_AUDIO_SAMPLE_RATE,
            )

        staged_out = out.parent / f".{out.name}.{os.getpid()}.tmp.mp4"
        video_args = encoding._encode_args(codec)

        def _stream_encode(enc_args: list[str]) -> tuple[int, str]:
            staged_out.unlink(missing_ok=True)
            cmd = [
                "ffmpeg", "-v", "error", "-y",
                "-f", "rawvideo", "-vcodec", "rawvideo",
                "-s", f"{cw}x{ch}", "-pix_fmt", "rgb24", "-r", str(fps),
                "-i", "-",
                "-i", str(wav_path),
                "-map", "0:v:0", "-map", "1:a:0",
                *enc_args,
                "-pix_fmt", "yuv420p",
                "-r", str(fps), "-fps_mode", "cfr",
                "-c:a", "aac", "-ar", str(_AUDIO_SAMPLE_RATE), "-ac", "2", "-b:a", "128k",
                "-movflags", "+faststart",
                "-shortest",
                str(staged_out),
            ]
            frames = (
                render_outro_frame(
                    layers,
                    fi / float(fps),
                    duration=effective_duration,
                    fade_out_duration=fade_out_v,
                    seal_scale=4,
                )
                for fi in range(n_frames)
            )
            return overlay.pipe_frames(cmd, frames)

        try:
            rc, stderr_text = _stream_encode(video_args)
            if rc != 0 and codec:
                rc, stderr_text = _stream_encode(encoding._CPU_ENCODE_ARGS)
            if rc != 0 or not staged_out.is_file() or staged_out.stat().st_size <= 0:
                raise RuntimeError(
                    f"Outro encode failed (ffmpeg exit {rc}): {stderr_text[-400:]}"
                )
            os.replace(staged_out, out)
        finally:
            staged_out.unlink(missing_ok=True)

    return out


def trim_outro_body_video(
    outro_mp4: str | Path,
    out_seg_path: str | Path,
    *,
    head_trim: float,
    fps: int = 30,
    codec: str | None = None,
) -> Path:
    """
    Produce the video-only body segment of `outro_mp4` starting at `head_trim`
    seconds so `encode_transition` handles `[0, head_trim]` cleanly without
    duplicating frames during `concatenate_clips`.
    """
    out = Path(out_seg_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    staged = out.parent / f".{out.name}.{os.getpid()}.tmp.mp4"

    def _build_cmd(use_codec, src, dest):
        video_args = encoding._encode_args(use_codec)
        return [
            "ffmpeg", "-v", "error", "-y",
            "-ss", f"{max(0.0, float(head_trim)):.6f}",
            "-i", str(src),
            "-an",
            *video_args,
            "-pix_fmt", "yuv420p",
            "-r", str(fps), "-fps_mode", "cfr",
            str(dest),
        ]

    try:
        encoding._run_ffmpeg(_build_cmd, codec, (str(outro_mp4), str(staged)), "OUTRO_BODY")
        os.replace(staged, out)
    finally:
        staged.unlink(missing_ok=True)
    return out
