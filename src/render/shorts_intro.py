"""
Cold-open intro for 9:16 Shorts.

The first clip opens on a full-frame blurred, darkened copy of itself with a
centered title: a gold top line (`TOP N` on ranked Shorts, the release date on
daily Shorts) over white hero lines. The title holds, then fades while the blur
pulls focus into the normal Shorts layout, the slim header fades in, and the
clip's lower-third bar sweeps in.

The video graph (see overlay.build_song_filter_complex) composites, bottom up:
the normal backdrop and picture, the picture hairlines, the blurred intro
backdrop weighted by `blur_weight`, and the RGBA chrome animation from
`render_chrome_animation` (header, title, and the fade from black). The chrome
animation's last frame is the header at full opacity, held for the rest of the
clip.

A style whose `cold_open` block sets `intro` to false skips all of this: Clip 1
opens on its chorus with the header and lower-third bar already showing, and
the block's fades replace the default edge fades (see opens_with_intro). With
no video fade-out, the last clip also holds its bar to the final frame so the
Short loops back to Clip 1 with no bare gap (see loops_hard).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from PIL import Image, ImageDraw

from render import overlay
from shared.text_norm import normalize_text

INTRO_DURATION = 2.85
PRE_ROLL = 2.6
AUDIO_FADE_IN = 0.35
# YouTube Shorts run up to 3 minutes. The cap only bounds the lead-in; a
# Short keeps the runtime its lineup and clip length give it.
MAX_SHORT_RUNTIME = 179.0

BLUR_SIGMA = 34.0
SCRIM_RGB = (12, 10, 18)
SCRIM_ALPHA = 162

BLACK_FADE = (0.00, 0.20)
TOP_SETTLE = (0.02, 0.22)
HERO_SETTLE = (0.04, 0.25)
TEXT_FADE = (1.85, 2.55)
FOCUS_PULL = (1.85, 2.80)
HEADER_FADE = (2.40, 2.85)
BAR_ENTER = 2.65

SETTLE_SCALE = 0.965
FADE_SCALE = 1.015
TOP_LIFT = 10
HERO_LIFT = 12

TOP_RGB = (255, 199, 46)
HERO_RGB = (244, 241, 234)
SHADOW_OFFSET = (0, 4)
SHADOW_RGBA = (0, 0, 0, 195)
TOP_SIZE = 44
TOP_TRACKING = 5
HERO_SIZES = range(94, 83, -2)
HERO_MIN_SIZE = 24
HERO_MAX_WIDTH = 840
SAFE_MARGIN = 84
BLOCK_CENTER_Y = 911
TOP_GAP = 38
HERO_PITCH = (0.875, 29.75)


@dataclass(frozen=True)
class IntroCopy:
    """Gold top line and white hero text. `hero` is one title to wrap, or explicit lines."""
    top: str
    hero: tuple[str, ...] = ()
    explicit_lines: bool = False


def intro_copy(*, ranked, total_items=None, intro_date=None, header_title=None,
               header_subtitle=None, intro_title=None) -> IntroCopy:
    """
    Build the intro text from the Short's header settings. The top line is the
    header's gold accent: the subtitle or `TOP N` on ranked Shorts, the date
    with its year on unranked ones. `intro_title` (a string to wrap, or a list
    of lines) replaces the header title. The hero text never repeats the top line.
    """
    subtitle = normalize_text(header_subtitle or "").strip()
    if ranked:
        top = subtitle or (f"TOP {int(total_items)}" if total_items else "")
    else:
        top = intro_date or ""
    top = normalize_text(top).strip().upper()
    if isinstance(intro_title, (list, tuple)):
        lines = tuple(normalize_text(str(line)).strip() for line in intro_title)
        return IntroCopy(top, tuple(line for line in lines if line), explicit_lines=True)
    if intro_title:
        parts = [intro_title]
    else:
        parts = [header_title or ""]
        if subtitle and subtitle.upper() != top:
            parts.append(subtitle)
    words = normalize_text(" ".join(parts)).split()
    if top:
        top_words = top.split()
        n = len(top_words)
        if [w.upper() for w in words[:n]] == top_words:
            words = words[n:]
        if [w.upper() for w in words[-n:]] == top_words:
            words = words[:-n]
    hero = " ".join(words)
    return IntroCopy(top, (hero,) if hero else ())


def opens_with_intro(style) -> bool:
    """
    True when a 9:16 Short in `style` opens with this cold-open intro. False
    when its `cold_open` block sets `intro` to false: Clip 1 then starts on its
    chorus with no lead-in, blur, or black fade, and its bar shows from frame 0.
    """
    cold_open = (style or {}).get("cold_open") or {}
    return bool(cold_open.get("intro", True))


def loops_hard(style) -> bool:
    """
    True when a 9:16 Short in `style` loops with a hard cut: its `cold_open`
    block drops the intro and sets `video_fade_out` to 0, so the last clip's
    bar holds to its final frame and meets Clip 1's bar at the loop seam.
    """
    cold_open = (style or {}).get("cold_open") or {}
    return (
        not opens_with_intro(style)
        and "video_fade_out" in cold_open
        and float(cold_open["video_fade_out"]) == 0.0
    )


def pre_roll_budget(song_count, clip_duration, transition_duration,
                    *, max_runtime=MAX_SHORT_RUNTIME) -> float:
    """Lead-in seconds Clip 1 may gain before its chorus while the Short stays under `max_runtime`."""
    n = max(1, int(song_count))
    runtime = n * float(clip_duration) - (n - 1) * float(transition_duration)
    return max(0.0, min(PRE_ROLL, max_runtime - runtime))


def _progress(t, window):
    start, end = window
    return max(0.0, min(1.0, (t - start) / (end - start)))


def ease_in_out_cubic(p):
    p = max(0.0, min(1.0, p))
    return 4.0 * p ** 3 if p < 0.5 else 1.0 - (2.0 - 2.0 * p) ** 3 / 2.0


def black_alpha(t):
    """Opacity of the black layer the intro fades in from."""
    return 1.0 - overlay._ease_out_quad(_progress(t, BLACK_FADE))


def blur_weight(t):
    """Weight of the full-frame blurred backdrop over the normal Shorts layout."""
    return 1.0 - ease_in_out_cubic(_progress(t, FOCUS_PULL))


def header_alpha(t):
    return overlay._ease_out_cubic(_progress(t, HEADER_FADE))


def text_state(t, settle):
    """`(alpha, scale, dy)` of one title sprite at time `t` for its `settle` window and lift."""
    window, lift = settle
    if t < TEXT_FADE[0]:
        e = overlay._ease_out_cubic(_progress(t, window))
        return e, SETTLE_SCALE + (1.0 - SETTLE_SCALE) * e, lift * (1.0 - e)
    e = ease_in_out_cubic(_progress(t, TEXT_FADE))
    return 1.0 - e, 1.0 + (FADE_SCALE - 1.0) * e, 0.0


def blur_frames(fps):
    """Frames of the clip that show any of the blurred backdrop."""
    return math.ceil(FOCUS_PULL[1] * fps - 1e-9)


def chrome_frames(fps):
    """Frames of the chrome animation; the last one shows the header at full opacity."""
    return math.ceil(HEADER_FADE[1] * fps - 1e-9) + 1


def bar_enter_frame(fps):
    return round(BAR_ENTER * fps)


def blur_weight_expr():
    """FFmpeg expression of `blur_weight` at frame time T, scaled to 0..255."""
    start, end = FOCUS_PULL
    return (
        f"st(0,clip((T-{start})/{end - start:g},0,1));"
        "255*(1-if(lt(ld(0),0.5),4*pow(ld(0),3),1-pow(2-2*ld(0),3)/2))"
    )


def ink_box(font, text, tracking=0):
    """
    Pixel ink box `(l, t, r, b)` of `text` drawn by `_draw_tracked_centered`
    centered on x = 0 with its layout top at y = 0. Font metrics include side
    bearings, so centering and fitting use the drawn pixels.
    """
    width = 2 * (font.size * (len(text) + 2) + 4 * abs(tracking) * len(text))
    height = 3 * font.size
    image = Image.new("L", (width, height), 0)
    overlay._draw_tracked_centered(ImageDraw.Draw(image), width // 2, font.size, text, font, 255, tracking)
    box = image.getbbox()
    if box is None:
        return 0, 0, 0, 0
    l, t, r, b = box
    return l - width // 2, t - font.size, r - width // 2, b - font.size


def ink_width(font, text, tracking=0):
    l, _, r, _ = ink_box(font, text, tracking)
    return r - l


def _balanced_lines(font, words, n_lines):
    """Split `words` into `n_lines` lines with the narrowest widest line."""
    best = None
    for cuts in combinations(range(1, len(words)), n_lines - 1):
        bounds = (0, *cuts, len(words))
        lines = [" ".join(words[a:b]) for a, b in zip(bounds, bounds[1:])]
        width = max(ink_width(font, line) for line in lines)
        if best is None or width < best[0]:
            best = (width, lines)
    return best


def fit_hero(font_path, copy: IntroCopy, max_width=HERO_MAX_WIDTH):
    """
    Return `(font, lines)` for the hero text. A title wraps at word boundaries
    into 2 balanced lines (3 when 2 do not fit at the smallest default size),
    and the size steps down until the widest line fits `max_width`.
    """
    if not copy.hero:
        return None, []
    if copy.explicit_lines:
        candidates = [(None, list(copy.hero))]
    else:
        words = copy.hero[0].split()
        counts = [n for n in (2, 3) if n <= len(words)] or [1]
        candidates = [(n, words) for n in counts]

    def _attempt(size, n, words):
        font = overlay._font(font_path, size)
        if n is None:
            lines = words
            width = max(ink_width(font, line) for line in lines)
        else:
            width, lines = _balanced_lines(font, words, n)
        return font, lines, width

    for n, words in candidates:
        for size in HERO_SIZES:
            font, lines, width = _attempt(size, n, words)
            if width <= max_width:
                return font, lines
    n, words = candidates[-1]
    for size in range(min(HERO_SIZES) - 2, HERO_MIN_SIZE - 1, -2):
        font, lines, width = _attempt(size, n, words)
        if width <= max_width:
            return font, lines
    return font, lines


@dataclass
class _Sprite:
    image: Image.Image
    x: int
    y: int


@dataclass
class IntroLayout:
    """Native-size title sprites and the header layer of one intro."""
    cw: int
    ch: int
    top: _Sprite | None
    hero: _Sprite | None
    header: _Sprite | None
    hero_lines: list[str]
    hero_size: int | None


def hero_pitch(size):
    """
    Baseline-to-baseline distance of hero lines at font `size`: 105 px at
    86 px and 112 px at 94 px, so the gap between lines stays near 43 px.
    """
    scale, offset = HERO_PITCH
    return round(scale * size + offset)


def _cap_height(font):
    _, t, _, b = ink_box(font, "H")
    return b - t


def _fit_top_font(font_path, text, max_width):
    for size in range(TOP_SIZE, 19, -2):
        font = overlay._font(font_path, size)
        if ink_width(font, text, TOP_TRACKING) <= max_width:
            return font
    return font


def _line_sprite(cw, ch, lines, tops):
    """
    Crop the shadowed lines `[(text, font, rgb, tracking)]` into one sprite.
    Each line's ink is centered on `cw / 2` with its ink top at its entry in `tops`.
    """
    layer = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    shadow = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    shadow_draw = ImageDraw.Draw(shadow)
    sx, sy = SHADOW_OFFSET
    for (text, font, rgb, tracking), top in zip(lines, tops):
        l, t, r, _ = ink_box(font, text, tracking)
        x = cw // 2 - round((l + r) / 2)
        y = top - t
        overlay._draw_tracked_centered(shadow_draw, x + sx, y + sy, text, font, SHADOW_RGBA, tracking)
        overlay._draw_tracked_centered(draw, x, y, text, font, (*rgb, 255), tracking)
    shadow.alpha_composite(layer)
    box = shadow.getbbox()
    if box is None:
        return None
    return _Sprite(shadow.crop(box), box[0], box[1])


def build_intro_layout(copy: IntroCopy, *, cw, ch, font_path, header_layer=None) -> IntroLayout:
    """
    Lay out the gold top line and the hero lines as one block centered on
    `BLOCK_CENTER_Y`, each line's ink centered on the canvas center line.
    `header_layer` is the full-canvas header image the intro fades in.
    """
    max_width = min(HERO_MAX_WIDTH, cw - 2 * SAFE_MARGIN)
    top_font = _fit_top_font(font_path, copy.top, max_width) if copy.top else None
    hero_font, hero_lines = fit_hero(font_path, copy, max_width=max_width)

    top_cap = _cap_height(top_font) if top_font else 0
    hero_cap = _cap_height(hero_font) if hero_font else 0
    pitch = hero_pitch(hero_font.size) if hero_font else 0
    gap = TOP_GAP if top_font and hero_lines else 0
    height = top_cap + gap + (max(0, len(hero_lines) - 1) * pitch + hero_cap if hero_lines else 0)
    y = round(BLOCK_CENTER_Y - height / 2)

    top_sprite = None
    if top_font:
        top_sprite = _line_sprite(cw, ch, [(copy.top, top_font, TOP_RGB, TOP_TRACKING)], [y])
        y += top_cap + gap
    hero_sprite = None
    if hero_lines:
        hero_sprite = _line_sprite(
            cw, ch,
            [(line, hero_font, HERO_RGB, 0) for line in hero_lines],
            [y + i * pitch for i in range(len(hero_lines))],
        )

    header = None
    if header_layer is not None:
        box = header_layer.getbbox()
        if box is not None:
            header = _Sprite(header_layer.crop(box), box[0], box[1])
    return IntroLayout(
        cw, ch, top_sprite, hero_sprite, header, hero_lines,
        hero_font.size if hero_font else None,
    )


def _place(frame, sprite, alpha, scale, dy, center):
    if sprite is None or alpha <= 0.001:
        return
    image, x, y = sprite.image, sprite.x, sprite.y
    if scale != 1.0 or dy != 0.0:
        w, h = image.size
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        cx = center[0] + (x + w / 2 - center[0]) * scale
        cy = center[1] + (y + h / 2 - center[1]) * scale + dy
        image = image.resize((nw, nh), Image.Resampling.BICUBIC)
        x, y = round(cx - nw / 2), round(cy - nh / 2)
    frame.alpha_composite(overlay._scale_layer_alpha(image, alpha), (x, y))


def render_chrome_frame(layout: IntroLayout, t):
    """RGBA chrome at time `t`: header, title sprites, then the black fade-in on top."""
    frame = Image.new("RGBA", (layout.cw, layout.ch), (0, 0, 0, 0))
    if layout.header is not None:
        _place(frame, layout.header, header_alpha(t), 1.0, 0.0, None)
    center = (layout.cw / 2, BLOCK_CENTER_Y)
    _place(frame, layout.top, *text_state(t, (TOP_SETTLE, TOP_LIFT)), center)
    _place(frame, layout.hero, *text_state(t, (HERO_SETTLE, HERO_LIFT)), center)
    black = black_alpha(t)
    if black > 0.0:
        frame.alpha_composite(Image.new("RGBA", frame.size, (0, 0, 0, round(255 * black))))
    return frame


def render_chrome_animation(layout: IntroLayout, out_path, fps) -> int:
    """Encode the chrome as a lossless RGBA qtrle `.mov` at `out_path` and return its frame count."""
    out = Path(out_path)
    staged = out.parent / f".{out.name}.{os.getpid()}.tmp.mov"
    n_frames = chrome_frames(fps)
    frames = (render_chrome_frame(layout, i / float(fps)) for i in range(n_frames))
    try:
        rc, stderr_text = overlay._encode_qtrle(frames, layout.cw, layout.ch, fps, staged)
        if rc != 0 or not staged.is_file():
            raise RuntimeError(f"Shorts intro encode failed (ffmpeg exit {rc}): {stderr_text[-400:]}")
        os.replace(staged, out)
    finally:
        staged.unlink(missing_ok=True)
    return n_frames
