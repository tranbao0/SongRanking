"""
Cobalt Orbital Seal zero-release daily Short renderer (1080 x 1920, 30 fps).

Produces a calm broadcast slate when a target-date Shorts chart has zero
qualifying official MV or live-clip releases on the target calendar day.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
import wave
from datetime import date
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from render import encoding, overlay
from shared import config, shutdown, ytdlp_throttle

OUTER_GROUND_RGB = (11, 19, 48)
STAGE_GROUND_RGB = (19, 36, 94)
CORE_RGB         = (27, 49, 122)
BEZEL_RGB        = (40, 70, 166)
CYAN_RGB         = (0, 229, 255)
WHITE_RGB        = (255, 255, 255)

DEFAULT_DURATION = 7.5
DEFAULT_HEADER_TITLE = "NEW K-POP TODAY"
DEFAULT_BAR_TITLE = "No New MVs Today"
DEFAULT_BAR_SUBTITLE = "Did I miss a song? Comment below!"
DEFAULT_BAR_META = "0 OFFICIAL RELEASES"
DEFAULT_AUDIO_CACHE_PATH = "assets/clips/audio/zero_release_bg.m4a"
DEFAULT_AUDIO_URL = "https://www.youtube.com/watch?v=Ri8WF0yGjp8"
DEFAULT_AUDIO_START = 0.0
DEFAULT_AUDIO_FADE_IN = 0.35
DEFAULT_AUDIO_FADE_OUT = 1.0
_AUDIO_SAMPLE_RATE = 48000
_AUDIO_DOWNLOAD_WINDOW_S = 15.0
_AUDIO_DOWNLOAD_TIMEOUT_S = 60

SEAL_DIAMETER = 360
SEAL_BOX_SIZE = 432


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _smoothstep(t: float) -> float:
    t = _clamp01(t)
    return t * t * (3.0 - 2.0 * t)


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
    """Composite a subtle flat micro-dot grid inside the given rectangle."""
    w = max(0, x1 - x0)
    h = max(0, y1 - y0)
    if w == 0 or h == 0 or spacing <= 0:
        return
    grid = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(grid)
    offset = spacing // 2
    for gy in range(offset, h, spacing):
        for gx in range(offset, w, spacing):
            draw.rectangle([gx, gy, gx + dot_size - 1, gy + dot_size - 1], fill=dot_rgba)
    img.alpha_composite(grid, (x0, y0))


def _draw_rounded_segment(
    draw: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    width: float,
    fill_rgba: tuple[int, int, int, int],
) -> None:
    """Draw a flat capsule segment with circular end caps."""
    x0, y0 = p0
    x1, y1 = p1
    dx = x1 - x0
    dy = y1 - y0
    length = math.hypot(dx, dy)
    r = width / 2.0
    if length < 1e-6:
        draw.ellipse([x0 - r, y0 - r, x0 + r, y0 + r], fill=fill_rgba)
        return
    nx = -dy / length * r
    ny = dx / length * r
    draw.polygon(
        [(x0 + nx, y0 + ny), (x1 + nx, y1 + ny), (x1 - nx, y1 - ny), (x0 - nx, y0 - ny)],
        fill=fill_rgba,
    )
    draw.ellipse([x0 - r, y0 - r, x0 + r, y0 + r], fill=fill_rgba)
    draw.ellipse([x1 - r, y1 - r, x1 + r, y1 + r], fill=fill_rgba)


def _draw_mouth_arc(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    half_w: float,
    arch_h: float,
    stroke_w: float,
    fill_rgba: tuple[int, int, int, int],
) -> None:
    """Draw a smooth downturned frown arc with rounded caps."""
    steps = 36
    r = stroke_w / 2.0
    pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        u = -1.0 + 2.0 * (i / steps)
        px = cx + u * half_w
        # Smooth upward arch in the middle turning down at both ends.
        py = cy + arch_h * (u * u)
        pts.append((px, py))

    upper: list[tuple[float, float]] = []
    lower: list[tuple[float, float]] = []
    for i, (px, py) in enumerate(pts):
        x_prev, y_prev = pts[max(0, i - 1)]
        x_next, y_next = pts[min(steps, i + 1)]
        tx = x_next - x_prev
        ty = y_next - y_prev
        tlen = math.hypot(tx, ty) or 1.0
        nx = -ty / tlen * r
        ny = tx / tlen * r
        upper.append((px + nx, py + ny))
        lower.append((px - nx, py - ny))

    draw.polygon(upper + list(reversed(lower)), fill=fill_rgba)
    for ex, ey in (pts[0], pts[-1]):
        draw.ellipse([ex - r, ey - r, ex + r, ey + r], fill=fill_rgba)


def _teardrop_polygon(
    tip_x: float,
    tip_y: float,
    width: float,
    height: float,
) -> list[tuple[float, float]]:
    """Return a clean flat geometric teardrop polygon with a pointed top tip."""
    rx = width / 2.0
    bulb_r = rx
    bulb_cy = tip_y + max(bulb_r * 1.15, height - bulb_r)
    pts: list[tuple[float, float]] = [(tip_x, tip_y)]
    # Smooth right flank from tip to equator of the circular bulb.
    flank_steps = 12
    for i in range(1, flank_steps):
        t = i / flank_steps
        ang = t * (math.pi / 2.0)
        px = tip_x + rx * (math.sin(ang) ** 1.35)
        py = tip_y + (bulb_cy - tip_y) * t
        pts.append((px, py))
    # Lower semicircular bulb from right (0 rad) to left (pi rad).
    bulb_steps = 20
    for i in range(bulb_steps + 1):
        a = math.pi * (i / bulb_steps)
        pts.append((tip_x + bulb_r * math.cos(a), bulb_cy + bulb_r * math.sin(a)))
    # Smooth left flank back to the pointed tip.
    for i in range(flank_steps - 1, 0, -1):
        t = i / flank_steps
        ang = t * (math.pi / 2.0)
        px = tip_x - rx * (math.sin(ang) ** 1.35)
        py = tip_y + (bulb_cy - tip_y) * t
        pts.append((px, py))
    return pts


def _blink_eye_open(t: float, duration: float) -> float:
    """Return vertical eye-open factor in [0.15, 1.0] for natural slow blinks."""
    windows = [(1.85, 2.18)]
    if duration >= 7.0:
        windows.append((5.35, 5.68))
    openness = 1.0
    for t0, t1 in windows:
        if t < t0 or t > t1:
            continue
        span = t1 - t0
        p = (t - t0) / span
        if p < 0.36:
            # Faster eased close.
            c = overlay._ease_in_quad(p / 0.36)
            val = 1.0 - 0.85 * c
        elif p < 0.52:
            val = 0.15
        else:
            # Gentler eased open.
            o = overlay._ease_out_cubic((p - 0.52) / 0.48)
            val = 0.15 + 0.85 * o
        openness = min(openness, val)
    return openness


def _tear_state(t: float, duration: float) -> tuple[float, float, float, float, float]:
    """
    Return `(alpha, dy, scale_x, scale_y, grow)` for the animated cyan teardrop.
    Runs two complete form-detach-fall cycles across the hold window.
    """
    if duration >= 7.0:
        cycles = ((1.35, 3.45), (4.20, 6.30))
    else:
        hold_end = max(2.8, duration - 0.70)
        mid = 1.35 + (hold_end - 1.35) * 0.50
        cycles = ((1.35, mid - 0.15), (mid + 0.10, hold_end))

    for t0, t1 in cycles:
        if t < t0 or t > t1:
            continue
        p = (t - t0) / max(t1 - t0, 1e-6)
        form_end = 0.38
        if p < form_end:
            f = overlay._ease_out_cubic(p / form_end)
            # Gentle gravity tug right before detaching.
            tug = _smoothstep((p / form_end - 0.65) / 0.35)
            return (
                min(1.0, f * 1.25),
                2.5 * tug,
                0.35 + 0.65 * f,
                0.35 + 0.65 * f + 0.08 * tug,
                f,
            )
        fall_p = (p - form_end) / (1.0 - form_end)
        fall_e = overlay._ease_in_quad(fall_p)
        alpha = 1.0 if fall_p < 0.65 else max(0.0, 1.0 - _smoothstep((fall_p - 0.65) / 0.35))
        return (
            alpha,
            2.5 + 76.0 * fall_e,
            1.0 - 0.12 * fall_e,
            1.08 + 0.12 * fall_e,
            1.0,
        )
    return 0.0, 0.0, 1.0, 1.0, 0.0


def render_seal_frame(
    t: float,
    duration: float = DEFAULT_DURATION,
    *,
    diameter: int = SEAL_DIAMETER,
    box_size: int = SEAL_BOX_SIZE,
    scale: int = 4,
) -> Image.Image:
    """
    Render one 4x-supersampled (`BOX` downscaled) RGBA frame of the flat vector
    Cobalt Orbital Seal Sad Face at timestamp `t` in `[0, duration]`.
    """
    enter_dur = min(0.70, duration * 0.20)
    exit_dur = min(0.55, duration * 0.18)
    exit_start = max(enter_dur, duration - exit_dur)

    base_cw = t * 14.0
    base_ccw = -t * 11.0

    sigh_dy = 0.0
    brow_sigh = 0.0
    if t > enter_dur and t < exit_start:
        sigh_phase = (t - enter_dur) / 3.2
        sigh_wave = 0.5 * (1.0 - math.cos(2.0 * math.pi * sigh_phase))
        sigh_dy = 6.0 * sigh_wave
        brow_sigh = 1.6 * sigh_wave

    if t < enter_dur:
        p_arc = _clamp01(t / max(0.62 * (enter_dur / 0.70), 1e-6))
        e_arc = overlay._ease_out_cubic(p_arc)
        arc_scale = 1.22 - 0.22 * e_arc
        arc_alpha = min(1.0, p_arc * 2.1)
        arc_span_mult = 0.25 + 0.75 * e_arc
        extra_cw = -46.0 * (1.0 - e_arc)
        extra_ccw = 38.0 * (1.0 - e_arc)

        p_core = _clamp01((t - 0.10) / max(0.46 * (enter_dur / 0.70), 1e-6))
        core_scale = overlay._ease_out_back(p_core, s=0.95) if p_core > 0 else 0.0
        core_alpha = min(1.0, p_core * 2.5)

        p_face = _clamp01((t - 0.24) / max(0.44 * (enter_dur / 0.70), 1e-6))
        e_face = overlay._ease_out_cubic(p_face)
        face_alpha = e_face
        face_dy = 9.0 * (1.0 - e_face)
        tear_mult = 0.0
    elif t > exit_start:
        pe = _clamp01((t - exit_start) / max(exit_dur, 1e-6))
        e_in = overlay._ease_in_cubic(pe)
        arc_scale = 1.0 + 0.18 * e_in
        arc_alpha = 1.0 - e_in
        arc_span_mult = 1.0 - 0.45 * e_in
        extra_cw = 30.0 * e_in
        extra_ccw = -26.0 * e_in

        core_scale = 1.0 - 0.16 * e_in
        core_alpha = 1.0 - e_in
        face_alpha = max(0.0, 1.0 - _smoothstep(pe * 1.35))
        face_dy = sigh_dy + 6.0 * e_in
        tear_mult = face_alpha
    else:
        arc_scale = 1.0
        arc_alpha = 1.0
        arc_span_mult = 1.0
        extra_cw = 0.0
        extra_ccw = 0.0
        core_scale = 1.0
        core_alpha = 1.0
        face_alpha = 1.0
        face_dy = sigh_dy
        tear_mult = 1.0

    sz = (box_size * scale, box_size * scale)
    hi = Image.new("RGBA", sz, (0, 0, 0, 0))
    cx = (box_size * scale) / 2.0
    cy = (box_size * scale) / 2.0
    # Normalized unit where radius 180 corresponds to `diameter / 2`.
    u = (diameter / 360.0) * scale

    draw = ImageDraw.Draw(hi)

    if arc_alpha > 0.01:
        a_w = int(round(230 * arc_alpha))
        a_c = int(round(255 * arc_alpha))
        spin_cw = base_cw + extra_cw
        spin_ccw = base_ccw + extra_ccw

        ro_w = 178.0 * arc_scale * u
        ri_w = 169.0 * arc_scale * u
        span_w = 126.0 * arc_span_mult
        for base_ang in (198.0, 18.0):
            s0 = base_ang + spin_cw
            draw.polygon(
                overlay._arc_band_pts(cx, cy, ro_w, ri_w, s0, s0 + span_w),
                fill=(*WHITE_RGB, a_w),
            )
            if arc_span_mult > 0.55:
                draw.polygon(
                    overlay._arc_band_pts(cx, cy, ro_w, ri_w, s0 + span_w + 8.0, s0 + span_w + 15.0),
                    fill=(*WHITE_RGB, int(round(a_w * 0.78))),
                )

        ro_c = 158.0 * arc_scale * u
        ri_c = 151.0 * arc_scale * u
        span_c = 108.0 * arc_span_mult
        for base_ang in (286.0, 106.0):
            s0 = base_ang + spin_ccw
            draw.polygon(
                overlay._arc_band_pts(cx, cy, ro_c, ri_c, s0, s0 + span_c),
                fill=(*CYAN_RGB, a_c),
            )
            if arc_span_mult > 0.55:
                draw.polygon(
                    overlay._arc_band_pts(cx, cy, ro_c, ri_c, s0 - 13.0, s0 - 7.0),
                    fill=(*CYAN_RGB, int(round(a_c * 0.85))),
                )

    if core_scale > 0.02 and core_alpha > 0.01:
        core_layer = Image.new("RGBA", sz, (0, 0, 0, 0))
        cd = ImageDraw.Draw(core_layer)
        r_bezel = 136.0 * core_scale * u
        r_core = 127.0 * core_scale * u
        ca = int(round(255 * core_alpha))
        cd.ellipse([cx - r_bezel, cy - r_bezel, cx + r_bezel, cy + r_bezel], fill=(*BEZEL_RGB, ca))
        cd.ellipse([cx - r_core, cy - r_core, cx + r_core, cy + r_core], fill=(*CORE_RGB, ca))
        hi.alpha_composite(core_layer, (0, 0))

    if face_alpha > 0.01 and core_scale > 0.10:
        face_layer = Image.new("RGBA", sz, (0, 0, 0, 0))
        fd = ImageDraw.Draw(face_layer)
        uf = u * core_scale
        fcy = cy + face_dy * uf
        fa = int(round(255 * face_alpha))

        eye_open = _blink_eye_open(t, duration)
        eye_rx = 9.5 * (1.0 + 0.12 * (1.0 - eye_open)) * uf
        eye_ry = 11.5 * eye_open * uf
        eye_y = fcy - 14.0 * uf
        for sign in (-1.0, 1.0):
            ex = cx + sign * 45.0 * uf
            fd.ellipse([ex - eye_rx, eye_y - eye_ry, ex + eye_rx, eye_y + eye_ry], fill=(*WHITE_RGB, fa))

        brow_w = 7.5 * uf
        by_outer = fcy - (36.0 - brow_sigh) * uf
        by_inner = fcy - (49.0 - brow_sigh * 0.6) * uf
        _draw_rounded_segment(
            fd,
            (cx - 64.0 * uf, by_outer),
            (cx - 29.0 * uf, by_inner),
            brow_w,
            (*CYAN_RGB, fa),
        )
        _draw_rounded_segment(
            fd,
            (cx + 29.0 * uf, by_inner),
            (cx + 64.0 * uf, by_outer),
            brow_w,
            (*CYAN_RGB, fa),
        )

        _draw_mouth_arc(
            fd,
            cx,
            fcy + 20.0 * uf,
            half_w=38.0 * uf,
            arch_h=17.0 * uf,
            stroke_w=8.0 * uf,
            fill_rgba=(*WHITE_RGB, fa),
        )

        tear_alpha, tear_dy, tear_sx, tear_sy, _ = _tear_state(t, duration)
        eff_tear_alpha = tear_alpha * tear_mult * face_alpha
        if eff_tear_alpha > 0.01:
            t_pts = _teardrop_polygon(
                tip_x=cx + 53.0 * uf,
                tip_y=fcy + (2.0 + tear_dy) * uf,
                width=16.5 * tear_sx * uf,
                height=25.5 * tear_sy * uf,
            )
            fd.polygon(t_pts, fill=(*CYAN_RGB, int(round(255 * eff_tear_alpha))))

        hi.alpha_composite(face_layer, (0, 0))

    down = hi.resize((box_size, box_size), Image.Resampling.BOX)
    return overlay._apply_shadow_in_box(down, offset=(0, 4), blur=5, alpha_scale=0.28)


def build_base_canvas(
    style: dict,
    *,
    target_date: date | str | None = None,
    header_title: str | None = None,
    header_date: str | None = None,
) -> Image.Image:
    """
    Build the static 1080 x 1920 RGBA ground (outer #0B1330 + 24 px dots,
    center 1080 x 608 Royal Cobalt #13245E stage + 22 px dots, crisp 2 px
    hairline borders, and the locked top broadcast header with `0 / 0`).
    """
    cw = int(style.get("canvas", {}).get("width", 1080))
    ch = int(style.get("canvas", {}).get("height", 1920))
    vf = style.get("video_frame", {})
    vf_y = int(vf.get("y", 530))
    vf_h = int(vf.get("height", 608))

    canvas = Image.new("RGBA", (cw, ch), (*OUTER_GROUND_RGB, 255))
    _draw_micro_dot_grid(canvas, 0, 0, cw, ch, spacing=24, dot_rgba=(255, 255, 255, 22), dot_size=2)

    stage = Image.new("RGBA", (cw, vf_h), (*STAGE_GROUND_RGB, 255))
    _draw_micro_dot_grid(stage, 0, 0, cw, vf_h, spacing=22, dot_rgba=(255, 255, 255, 26), dot_size=2)
    canvas.alpha_composite(stage, (0, vf_y))

    resolved_title = DEFAULT_HEADER_TITLE if header_title is None else header_title
    if header_date is None:
        resolved_date = overlay.format_header_date(target_date)
    else:
        resolved_date = header_date

    frame_overlay = overlay.build_frame_overlay_image(
        style,
        header_title=resolved_title,
        header_date=resolved_date,
        item_index=0,
        total_items=0,
    )
    canvas.alpha_composite(frame_overlay, (0, 0))
    return canvas


def build_zero_release_bar_layers(
    style: dict,
    *,
    bar_title: str = DEFAULT_BAR_TITLE,
    bar_subtitle: str = DEFAULT_BAR_SUBTITLE,
    bar_meta: str = DEFAULT_BAR_META,
) -> dict:
    """Build the 3-row lower broadcast bar layers using the shared Shorts bar engine."""
    return overlay._build_vertical_bar_layers(
        style,
        title=bar_title,
        artist="",
        release_date="",
        subtitle=bar_subtitle,
        meta_text=bar_meta,
        title_fontsize=50,
        subtitle_fontsize=30,
    )


def render_slate_frame(
    base_canvas: Image.Image,
    bar_layers: dict,
    style: dict,
    t: float,
    duration: float = DEFAULT_DURATION,
    *,
    seal_scale: int = 4,
) -> Image.Image:
    """Composite one full RGB frame of the zero-release Short at timestamp `t`."""
    cw = int(style.get("canvas", {}).get("width", 1080))
    vf = style.get("video_frame", {})
    vf_y = int(vf.get("y", 530))
    vf_h = int(vf.get("height", 608))

    trans = style.get("transition", {})
    bar_in_dur = float(trans.get("overlay_duration", 0.85))
    bar_out_dur = float(trans.get("overlay_exit_duration", 0.55))
    bar_in_start = 0.20
    bar_in_end = bar_in_start + bar_in_dur
    bar_out_end = max(bar_in_end + 0.1, duration - 0.15)
    bar_out_start = max(bar_in_end, bar_out_end - bar_out_dur)

    frame = base_canvas.copy()

    seal_img = render_seal_frame(t, duration, scale=seal_scale)
    seal_cx = cw // 2
    seal_cy = vf_y + vf_h // 2
    frame.alpha_composite(seal_img, (seal_cx - seal_img.width // 2, seal_cy - seal_img.height // 2))

    band_top = bar_layers["band_top"]
    if bar_in_start <= t < bar_in_end:
        t_norm = (t - bar_in_start) / max(bar_in_dur, 1e-6)
        bar_strip = overlay._render_bar_transition_frame(bar_layers, t_norm, mode="enter")
        frame.alpha_composite(bar_strip, (0, band_top))
    elif bar_in_end <= t < bar_out_start:
        bar_strip = overlay._render_bar_transition_frame(bar_layers, 1.0, mode="enter")
        frame.alpha_composite(bar_strip, (0, band_top))
    elif bar_out_start <= t <= bar_out_end:
        t_norm = (t - bar_out_start) / max(bar_out_dur, 1e-6)
        bar_strip = overlay._render_bar_transition_frame(bar_layers, t_norm, mode="exit")
        frame.alpha_composite(bar_strip, (0, band_top))

    return frame.convert("RGB")


def synthesize_chime_wav(
    out_wav: str | Path,
    duration: float = DEFAULT_DURATION,
    sample_rate: int = _AUDIO_SAMPLE_RATE,
) -> Path:
    """
    Generate a clean 48 kHz 16-bit stereo WAV holding a warm 2-note descending
    electric-piano/sine+triangle chime (E4 -> C4) normalized around -16 dBFS RMS.
    """
    out_path = Path(out_wav)
    n_samples = max(1, int(round(duration * sample_rate)))
    t = np.arange(n_samples, dtype=np.float64) / float(sample_rate)

    def _triangle(phase: np.ndarray) -> np.ndarray:
        return (2.0 / math.pi) * np.arcsin(np.sin(phase))

    def _note(freq: float, onset: float, decay_s: float, gain: float) -> np.ndarray:
        local = t - onset
        active = local >= 0.0
        sig = np.zeros(n_samples, dtype=np.float64)
        lt = local[active]
        attack = 1.0 - np.exp(-lt / 0.018)
        env = attack * np.exp(-lt / decay_s)
        w = 2.0 * math.pi * freq * lt
        tone = (
            0.62 * np.sin(w)
            + 0.18 * _triangle(w)
            + 0.14 * np.sin(2.0 * w) * np.exp(-lt / (decay_s * 0.55))
            + 0.14 * np.sin(0.5 * w)
        )
        sig[active] = gain * env * tone
        return sig

    # Soft descending sigh synced to the lower broadcast bar settling.
    note1_t = min(0.85, duration * 0.16)
    note2_t = min(note1_t + 0.70, duration * 0.34)
    decay = max(1.4, min(2.4, (duration - note2_t) * 0.45))

    n1 = _note(329.63, note1_t, decay, 1.00)  # E4
    n2 = _note(261.63, note2_t, decay * 1.15, 0.92)  # C4

    # Subtle stereo width by offsetting right-channel phase slightly (~3 ms).
    shift = int(round(0.003 * sample_rate))
    left = n1 + n2
    right = np.roll(n1, shift) * 0.96 + np.roll(n2, -shift) * 1.04
    right[:shift] = left[:shift]
    right[-shift:] = left[-shift:]

    fade_end = max(note2_t + 0.5, duration - 0.30)
    fade_start = max(note2_t + 0.1, fade_end - 0.90)
    fade_mask = np.ones(n_samples, dtype=np.float64)
    in_fade = (t >= fade_start) & (t < fade_end)
    if np.any(in_fade):
        u = (t[in_fade] - fade_start) / max(fade_end - fade_start, 1e-6)
        fade_mask[in_fade] = 0.5 * (1.0 + np.cos(math.pi * u))
    fade_mask[t >= fade_end] = 0.0

    stereo = np.stack([left * fade_mask, right * fade_mask], axis=1)

    # Normalize to ~-16 dBFS RMS over the audible body while keeping peaks safe.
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
    # Reuse a pre-existing cache file without metadata when config matches the default track.
    return (
        audio_url == DEFAULT_AUDIO_URL
        and abs(float(audio_start) - DEFAULT_AUDIO_START) < 1e-3
    )


def _download_background_audio_section(
    cache_path: Path,
    audio_url: str,
    *,
    audio_start: float = DEFAULT_AUDIO_START,
    clip_window: float = _AUDIO_DOWNLOAD_WINDOW_S,
    timeout: int = _AUDIO_DOWNLOAD_TIMEOUT_S,
) -> Path | None:
    """Download and cache a short audio section once via guest-first yt-dlp + ffmpeg."""
    start_s = max(0.0, float(audio_start))
    end_s = start_s + max(float(clip_window), 10.0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="zero_slate_audio_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        out_tmpl = str(tmp_root / "dl.%(ext)s")

        def _clear_tmp() -> None:
            for item in tmp_root.iterdir():
                if item.is_file():
                    item.unlink(missing_ok=True)

        def _downloaded_files() -> list[Path]:
            return [
                p for p in sorted(tmp_root.iterdir())
                if p.is_file() and p.stat().st_size > 0 and not p.name.endswith(".part")
            ]

        def _attempt(extra_args: list[str]) -> subprocess.CompletedProcess:
            _clear_tmp()
            res = ytdlp_throttle.run_attempt(
                *extra_args,
                "--no-playlist",
                "--no-warnings",
                "--format", "bestaudio/best",
                "--download-sections", f"*{start_s:.2f}-{end_s:.2f}",
                "-o", out_tmpl,
                audio_url,
            )
            if res.returncode == 0 and not _downloaded_files():
                return subprocess.CompletedProcess(
                    res.args, 1, res.stdout, res.stderr or "yt-dlp produced no audio file",
                )
            return res

        try:
            res, err_kind = ytdlp_throttle.run_with_fallback(_attempt)
        except (OSError, subprocess.SubprocessError) as err:
            print(f"  [empty-slate] Background audio download failed ({err}); using synthesized chime.")
            return None
        if err_kind is ytdlp_throttle.YtdlpErrorKind.INTERRUPTED or shutdown.requested():
            return None
        if res.returncode != 0:
            print("  [empty-slate] Background audio download unavailable; using synthesized chime.")
            return None

        downloaded = _downloaded_files()
        if not downloaded:
            return None

        tmp_cache = cache_path.parent / f".{cache_path.name}.{os.getpid()}.tmp.m4a"
        try:
            ff = subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-y",
                    "-i", str(downloaded[0]),
                    "-vn",
                    "-t", f"{end_s - start_s:.3f}",
                    "-c:a", "aac", "-ar", str(_AUDIO_SAMPLE_RATE), "-ac", "2", "-b:a", "160k",
                    str(tmp_cache),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
            )
            if ff.returncode != 0 or not tmp_cache.is_file() or tmp_cache.stat().st_size <= 0:
                tmp_cache.unlink(missing_ok=True)
                return None
            os.replace(tmp_cache, cache_path)
            _write_audio_cache_meta(cache_path, audio_url, start_s)
            return cache_path
        except (OSError, subprocess.SubprocessError):
            tmp_cache.unlink(missing_ok=True)
            return None


def _prepare_cached_audio_wav(
    audio_path: Path,
    out_wav: Path,
    *,
    duration: float,
    audio_start: float = DEFAULT_AUDIO_START,
    fade_in: float = DEFAULT_AUDIO_FADE_IN,
    fade_out: float = DEFAULT_AUDIO_FADE_OUT,
) -> bool:
    """Trim, normalize (-16 LUFS), and fade a cached audio clip into a 48 kHz stereo WAV."""
    dur = max(0.5, float(duration))
    start_s = max(0.0, float(audio_start))
    fi = max(0.0, min(float(fade_in), dur * 0.4))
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
    if fi > 0.0:
        filters.append(f"afade=t=in:st=0:d={fi:.3f}")
    if fo > 0.0:
        filters.append(f"afade=t=out:st={fade_out_start:.3f}:d={fo:.3f}")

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


def _resolve_background_audio(
    style: dict,
    *,
    background_audio_path: str | Path | None = None,
    offline: bool = False,
) -> tuple[Path | None, bool]:
    """Return `(audio_path, is_presliced_cache)` for empty-slate background audio."""
    empty_cfg = style.get("empty_slate") or {}
    if background_audio_path is not None:
        explicit = _resolve_repo_path(background_audio_path)
        return (explicit if explicit.is_file() and explicit.stat().st_size > 0 else None), False

    cache_ref = empty_cfg.get("audio_cache_path") or DEFAULT_AUDIO_CACHE_PATH
    cache_path = _resolve_repo_path(cache_ref)
    raw_url = empty_cfg.get("audio_url")
    audio_url = raw_url.strip() if isinstance(raw_url, str) and raw_url.strip() else ""
    audio_start = float(empty_cfg.get("audio_start", DEFAULT_AUDIO_START))

    has_cache = cache_path.is_file() and cache_path.stat().st_size > 0
    if has_cache:
        if offline or not audio_url or _audio_cache_matches(cache_path, audio_url, audio_start):
            return cache_path, True

    if not offline and audio_url:
        downloaded = _download_background_audio_section(
            cache_path,
            audio_url,
            audio_start=audio_start,
        )
        return downloaded, True
    return (cache_path, True) if has_cache else (None, False)


def render_zero_release_short(
    style: dict,
    output_path: str | Path,
    *,
    target_date: date | str | None = None,
    header_title: str | None = None,
    header_date: str | None = None,
    duration: float | None = None,
    codec: str | None = None,
    offline: bool = False,
    background_audio_path: str | Path | None = None,
    bar_title: str = DEFAULT_BAR_TITLE,
    bar_subtitle: str = DEFAULT_BAR_SUBTITLE,
    bar_meta: str = DEFAULT_BAR_META,
) -> Path:
    """
    Render the Cobalt Orbital Seal zero-release daily Short MP4 (1080 x 1920,
    30 fps, H.264 + 48 kHz stereo AAC) to `output_path` and clean up all
    temporary files automatically.
    """
    empty_cfg = style.get("empty_slate") or {}
    effective_duration = float(
        empty_cfg.get("duration", DEFAULT_DURATION) if duration is None else duration
    )
    if effective_duration <= 0:
        raise ValueError(f"duration must be positive: {effective_duration!r}")

    cw = int(style.get("canvas", {}).get("width", 1080))
    ch = int(style.get("canvas", {}).get("height", 1920))
    fps = int(style.get("canvas", {}).get("fps", 30))
    n_frames = max(1, int(round(effective_duration * fps)))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    base_canvas = build_base_canvas(
        style,
        target_date=target_date,
        header_title=header_title,
        header_date=header_date,
    )
    bar_layers = build_zero_release_bar_layers(
        style,
        bar_title=bar_title,
        bar_subtitle=bar_subtitle,
        bar_meta=bar_meta,
    )

    with tempfile.TemporaryDirectory(prefix="zero_release_short_") as tmp_dir:
        wav_path = Path(tmp_dir) / "audio.wav"
        audio_source, is_presliced = _resolve_background_audio(
            style,
            background_audio_path=background_audio_path,
            offline=offline,
        )
        prepared_cached = False
        if audio_source is not None:
            effective_audio_start = (
                0.0 if is_presliced else float(empty_cfg.get("audio_start", DEFAULT_AUDIO_START))
            )
            prepared_cached = _prepare_cached_audio_wav(
                audio_source,
                wav_path,
                duration=effective_duration,
                audio_start=effective_audio_start,
                fade_in=float(empty_cfg.get("audio_fade_in", DEFAULT_AUDIO_FADE_IN)),
                fade_out=float(empty_cfg.get("audio_fade_out", DEFAULT_AUDIO_FADE_OUT)),
            )
        if not prepared_cached:
            synthesize_chime_wav(wav_path, duration=effective_duration, sample_rate=_AUDIO_SAMPLE_RATE)

        # Stage through a sibling temp file so failed encodes never overwrite or leave a 0-byte final MP4.
        staged_out = out.parent / f".{out.name}.{os.getpid()}.tmp.mp4"
        video_args = encoding._HW_ENCODE_ARGS.get(codec, encoding._CPU_ENCODE_ARGS)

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
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            try:
                try:
                    for fi in range(n_frames):
                        t_sec = fi / float(fps)
                        frame_rgb = render_slate_frame(
                            base_canvas, bar_layers, style, t_sec, effective_duration, seal_scale=4,
                        )
                        proc.stdin.write(frame_rgb.tobytes())
                except (BrokenPipeError, OSError):
                    pass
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

        try:
            rc, stderr_text = _stream_encode(video_args)
            if rc != 0 and codec:
                rc, stderr_text = _stream_encode(encoding._CPU_ENCODE_ARGS)
            if rc != 0 or not staged_out.is_file() or staged_out.stat().st_size <= 0:
                raise RuntimeError(
                    f"Zero-release Short encode failed (ffmpeg exit {rc}): {stderr_text[-400:]}"
                )
            os.replace(staged_out, out)
        finally:
            staged_out.unlink(missing_ok=True)

    return out
