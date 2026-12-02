import json
import math
import os
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont


if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared import config


def load_style(path=config.STYLE_FILE):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


_FALLBACK_FONTS = (
    # Bold Hangul faces, in preference order. First existing face wins.
    "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    # macOS ships a Korean font at a stable path.
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
)


@lru_cache(maxsize=None)
def _resolve_font_path(path):
    """
    Prefer the configured face, then an installed bold Hangul face, then the
    bundled bold Hangul face. Cache the result for each configured path.
    """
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


def _rgb(c):
    return tuple(c[:3])


def _rgba(c, alpha=255):
    return (*c[:3], alpha)


def _measure(draw, font, text):
    """Ink bounding box offsets/size for `text` as if drawn at (0, 0)."""
    # NFC first: some sources (e.g. copy-pasted artist names) hand us
    # decomposed Unicode - a base letter plus a combining accent as two
    # codepoints. Pillow's default (non-raqm) layout draws those as two
    # separate glyphs instead of composing them, so a combining accent
    # with no precomposed glyph in the font renders as a tofu box.
    text = unicodedata.normalize("NFC", text)
    l, t, r, b = draw.textbbox((0, 0), text, font=font)
    return l, t, r - l, b - t


def _draw_text(draw, x, y, text, font, fill):
    """Draw `text` so its ink top-left lands exactly at (x, y). Returns (w, h)."""
    text = unicodedata.normalize("NFC", text)
    l, t, w, h = _measure(draw, font, text)
    draw.text((x - l, y - t), text, font=font, fill=fill)
    return w, h


def _text_w(draw, font, text):
    return _measure(draw, font, text)[2]


def _draw_baseline(draw, x, baseline_y, text, font, fill):
    """
    Draw `text` with its left edge at x and its baseline at baseline_y, then
    return its advance width. Used for runs of mixed-size text that need to
    read as one line (title + "by" + artist) - centering each piece on its
    own ink bbox instead would drift them apart, since bbox height depends
    on the specific string (a bare-caps title has no descender; "by" does),
    so same-sized text ends up sitting at visibly different heights.
    """
    text = unicodedata.normalize("NFC", text)
    draw.text((x, baseline_y), text, font=font, fill=fill, anchor="ls")
    return draw.textlength(text, font=font)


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


def _measure_tracked(draw, font, text, tracking=0):
    text = unicodedata.normalize("NFC", text)
    _, _, w, h = _measure(draw, font, text)
    if tracking == 0 or len(text) <= 1:
        return w, h
    advances = [draw.textlength(ch, font=font) for ch in text]
    l_first = _measure(draw, font, text[0])[0]
    l_last, _, w_last, _ = _measure(draw, font, text[-1])
    total_w = sum(advances[:-1]) + tracking * (len(text) - 1) + l_last + w_last - l_first
    return total_w, h


def _draw_tracked_centered(draw, cx, y, text, font, fill, tracking=0):
    text = unicodedata.normalize("NFC", text)
    if tracking == 0 or len(text) <= 1:
        l, t, w, h = _measure(draw, font, text)
        draw.text((cx - w / 2 - l, y - t), text, font=font, fill=fill)
        return w, h
    _, t_all, _, h_all = _measure(draw, font, text)
    advances = [draw.textlength(ch, font=font) for ch in text]
    l_first = _measure(draw, font, text[0])[0]
    l_last, _, w_last, _ = _measure(draw, font, text[-1])
    total_w = sum(advances[:-1]) + tracking * (len(text) - 1) + l_last + w_last - l_first
    x_cursor = cx - total_w / 2 - l_first
    ty = y - t_all
    for ch, adv in zip(text, advances):
        draw.text((x_cursor, ty), ch, font=font, fill=fill)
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


def _add_drop_shadow(layer_rgba, offset=(0, 3), blur=6, alpha_scale=0.30):
    pad = blur * 2 + max(abs(offset[0]), abs(offset[1])) + 4
    w, h = layer_rgba.size
    out = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
    sh_alpha = layer_rgba.split()[3].point(lambda a: int(a * alpha_scale))
    shadow = Image.new("RGBA", out.size, (0, 0, 0, 0))
    sh_patch = Image.new("RGBA", (w, h), (0, 0, 0, 255))
    sh_patch.putalpha(sh_alpha)
    shadow.paste(sh_patch, (pad + offset[0], pad + offset[1]))
    shadow = shadow.filter(ImageFilter.GaussianBlur(blur))
    out.alpha_composite(shadow, (0, 0))
    out.alpha_composite(layer_rgba, (pad, pad))
    return out, pad


def _circle_ring_mask(size, cx, cy, r_out, r_in):
    outer = Image.new("L", size, 0)
    ImageDraw.Draw(outer).ellipse([cx - r_out, cy - r_out, cx + r_out, cy + r_out], fill=255)
    inner = Image.new("L", size, 0)
    ImageDraw.Draw(inner).ellipse([cx - r_in, cy - r_in, cx + r_in, cy + r_in], fill=255)
    return ImageChops.subtract(outer, inner)


def _draw_arc_band(img, cx, cy, r_out, r_in, start_deg, end_deg, fill_rgba):
    steps = max(24, int(abs(end_deg - start_deg) * 1.5))
    pts = []
    for i in range(steps + 1):
        a = math.radians(start_deg + (end_deg - start_deg) * (i / steps))
        pts.append((cx + r_out * math.cos(a), cy + r_out * math.sin(a)))
    for i in range(steps, -1, -1):
        a = math.radians(start_deg + (end_deg - start_deg) * (i / steps))
        pts.append((cx + r_in * math.cos(a), cy + r_in * math.sin(a)))
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).polygon(pts, fill=fill_rgba)
    img.alpha_composite(layer, (0, 0))


def _parse_rank_change(rank_change):
    head = rank_change[0]
    if head == "↑":
        return "up", rank_change[1:].strip()
    if head == "↓":
        return "down", rank_change[1:].strip()
    return "same", ""


def _render_rank_change_mark(font_path, rc_cfg, direction, amount, scale=4):
    """Draw the unboxed rank-change chevron and amount (or steady bar) with 4x supersampling."""
    color_key = {"up": "color_up", "down": "color_down", "same": "color_same"}[direction]
    color_rgb = _rgb(rc_cfg[color_key])

    if direction == "same":
        w, h = 26, 12
        hi = Image.new("RGBA", (w * scale, h * scale), (0, 0, 0, 0))
        d = ImageDraw.Draw(hi)
        bh = 4 * scale
        cy = (h * scale) // 2
        d.rectangle([2 * scale, cy - bh // 2 + 2 * scale, (w - 2) * scale, cy + bh // 2 + 2 * scale],
                    fill=(0, 0, 0, 120))
        d.rectangle([2 * scale, cy - bh // 2, (w - 2) * scale, cy + bh // 2],
                    fill=(*color_rgb, 240))
        return hi.resize((w, h), Image.Resampling.BOX)

    iw, ih, gap = 22 * scale, 15 * scale, 9 * scale
    pad = 6 * scale
    l = t = nw = nh = 0
    font = None
    if amount:
        font = _font(font_path, rc_cfg["fontsize"] * scale)
        tmp = Image.new("RGBA", (1, 1))
        l, t, nw, nh = _measure(ImageDraw.Draw(tmp), font, amount)

    total_w = pad + iw + (gap + nw if amount else 0) + pad
    total_h = max(nh, ih) + 2 * pad
    hi = Image.new("RGBA", (total_w, total_h), (0, 0, 0, 0))
    d = ImageDraw.Draw(hi)

    cy = total_h / 2
    ix0 = pad
    iy0 = cy - ih / 2
    st = 5.2 * scale
    cx_i = ix0 + iw / 2
    if direction == "up":
        pts = [
            (ix0, iy0 + ih), (cx_i, iy0), (ix0 + iw, iy0 + ih),
            (ix0 + iw - st * 1.15, iy0 + ih), (cx_i, iy0 + st * 1.38), (ix0 + st * 1.15, iy0 + ih),
        ]
    else:
        pts = [
            (ix0, iy0), (cx_i, iy0 + ih), (ix0 + iw, iy0),
            (ix0 + iw - st * 1.15, iy0), (cx_i, iy0 + ih - st * 1.38), (ix0 + st * 1.15, iy0),
        ]
    d.polygon([(x, y + 2 * scale) for x, y in pts], fill=(0, 0, 0, 130))
    d.polygon(pts, fill=(*color_rgb, 255))

    if amount:
        nx = ix0 + iw + gap - l
        ny = cy - nh / 2 - t
        d.text((nx, ny + 2 * scale), amount, font=font, fill=(0, 0, 0, 130))
        d.text((nx, ny), amount, font=font, fill=(*color_rgb, 255))

    return hi.resize((max(1, round(total_w / scale)), max(1, round(total_h / scale))), Image.Resampling.BOX)


def _render_badge(font_path, bg_cfg, bt_cfg, scale=4):
    """Draw the flat circular arc badge with 4x supersampling and a grounding shadow."""
    dia = bg_cfg["diameter"]
    w_out = dia + 8
    sz = (w_out * scale, w_out * scale)
    hi = Image.new("RGBA", sz, (0, 0, 0, 0))
    cx = cy = (w_out * scale) / 2
    u = (dia / 206.0) * scale

    color_rgb = _rgb(bt_cfg["color"])
    deep_rgb = _mix_rgb(color_rgb, (10, 12, 22), 0.30)
    ring_rgb = _rgb(bg_cfg["ring_color"])
    ring_alpha = bg_cfg["ring_alpha"]
    text_rgb = _rgb(bg_cfg["text_color"])

    # Outer opposing white orbital arcs and thinner color counter-arcs.
    _draw_arc_band(hi, cx, cy, 102 * u, 95.5 * u, 188, 286, (*ring_rgb, ring_alpha))
    _draw_arc_band(hi, cx, cy, 102 * u, 95.5 * u, 8, 106, (*ring_rgb, ring_alpha))
    _draw_arc_band(hi, cx, cy, 100.5 * u, 96.8 * u, 300, 354, (*color_rgb, 255))
    _draw_arc_band(hi, cx, cy, 100.5 * u, 96.8 * u, 120, 174, (*color_rgb, 255))

    # Two-tone flat disc: deeper outer bezel and bright signature core.
    d = ImageDraw.Draw(hi)
    r_bezel = 90.5 * u
    r_core = 84 * u
    d.ellipse([cx - r_bezel, cy - r_bezel, cx + r_bezel, cy + r_bezel], fill=(*deep_rgb, 255))
    d.ellipse([cx - r_core, cy - r_core, cx + r_core, cy + r_core], fill=(*color_rgb, 255))

    # Crisp separator hairline, interior top/bottom arcs, and framing bars.
    sep = _circle_ring_mask(sz, cx, cy, r_core + 1.8 * u, r_core)
    sep_layer = Image.new("RGBA", sz, (*ring_rgb, 255))
    sep_layer.putalpha(ImageChops.multiply(sep, Image.new("L", sz, 215)))
    hi.alpha_composite(sep_layer, (0, 0))

    _draw_arc_band(hi, cx, cy, 74 * u, 72.2 * u, 220, 320, (*ring_rgb, 130))
    _draw_arc_band(hi, cx, cy, 74 * u, 72.2 * u, 40, 140, (*ring_rgb, 130))

    d = ImageDraw.Draw(hi)
    d.rectangle([cx - 12 * u, cy - 58 * u, cx + 12 * u, cy - 55 * u], fill=(*ring_rgb, 220))
    d.rectangle([cx - 12 * u, cy + 55 * u, cx + 12 * u, cy + 58 * u], fill=(*ring_rgb, 165))

    l1 = bt_cfg["line1"]
    l2 = bt_cfg["line2"]
    tr1 = (2.5 if len(l1) <= 2 else 3.5) * u
    tr2 = 1.0 * u
    f1 = _fit_tracked_font(
        d, font_path, l1, 122 * u,
        bg_cfg["kicker_fontsize"] * u, bg_cfg["kicker_min_fontsize"] * u, tracking=tr1,
    )
    f2 = _fit_tracked_font(
        d, font_path, l2, 136 * u,
        bg_cfg["fontsize"] * u, bg_cfg["min_fontsize"] * u, tracking=tr2,
    )
    _, h1 = _measure_tracked(d, f1, l1, tracking=tr1)
    _, h2 = _measure_tracked(d, f2, l2, tracking=tr2)
    gap = bg_cfg["line_gap"] * u
    total_h = h1 + gap + h2
    y1 = cy - total_h / 2 - 1 * u
    y2 = y1 + h1 + gap

    _draw_tracked_centered(d, cx, y1, l1, f1, (*text_rgb, 235), tracking=tr1)
    _draw_tracked_centered(d, cx, y2, l2, f2, (*text_rgb, 255), tracking=tr2)

    down = hi.resize((w_out, w_out), Image.Resampling.BOX)
    return _add_drop_shadow(down, offset=(0, 3), blur=6, alpha_scale=0.30)


def build_overlay_image(style, *, rank, title, artist, peak, release_date, months_on_chart,
                         views, entry_type="", views_gained=None, rank_change=""):
    """
    Render the full bottom-bar overlay as an RGBA PNG-ready image, sized to the
    style's canvas. ffmpeg composites this over the video with a plain `overlay`
    filter - Pillow does the actual drawing (Hangul via Malgun Gothic, or a
    fallback Hangul font when that path is missing) since drawtext/drawbox
    can't do soft-edged gradients cleanly.

    The bar sits `bottom_margin` px above the frame's bottom edge so it isn't
    covered by YouTube's timeline/scrubber overlay during playback. The only
    gradients in the design are the bar's own fade-to-solid top edge and its
    mirrored solid-to-fade bottom edge; every other element (rank, badge,
    stats) is flat-colored per the style config.
    """
    fb = style["font_bold"]
    cw = style.get("canvas", {}).get("width", 1920)
    ch = style.get("canvas", {}).get("height", 1080)

    bar = style["bar"]
    solid_h = bar["solid_height"]
    fade_h  = bar["fade_height"]
    bottom_margin = bar.get("bottom_margin", 0)
    bar_bottom = ch - bottom_margin
    bar_top = bar_bottom - solid_h
    fade_top = bar_top - fade_h
    bar_color = _rgb(bar["color"])
    bar_alpha = bar["opacity"] * 255
    # The whole bar - fades and solid alike - also dims left to right, down
    # to this floor at the right edge, so it reads as one long horizontal
    # blur rather than a uniform-opacity rectangle with only its top/bottom
    # edges soft.
    min_alpha = bar_alpha * bar.get("opacity_right", 1.0)

    img = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # ── Gradient fades above and below the solid bar ────────────────────────
    # Everything else (rank, stats, badge) is drawn with flat fills per the
    # style constraints. Each region's alpha is the product of its vertical
    # fraction ramp (0->1 for the top fade, flat 1 for the solid strip, 1->0
    # for the bottom fade) and the shared horizontal ramp - ImageChops.
    # multiply does that per-pixel product directly on the 8-bit masks.
    h_fade_top = _halpha_ramp(cw, fade_h, bar_alpha, min_alpha)
    v_fade_top = _valpha_ramp(cw, fade_h, 255)
    fade_img = Image.new("RGBA", (cw, fade_h), (*bar_color, 0))
    fade_img.putalpha(ImageChops.multiply(v_fade_top, h_fade_top))
    img.paste(fade_img, (0, fade_top), fade_img)

    solid_img = Image.new("RGBA", (cw, solid_h), (*bar_color, 0))
    solid_img.putalpha(_halpha_ramp(cw, solid_h, bar_alpha, min_alpha))
    img.paste(solid_img, (0, bar_top), solid_img)

    # The bottom fade is capped to bottom_margin (rather than reusing fade_h
    # like the top fade does) so it always finishes dissolving to fully
    # transparent right at the canvas edge. Since the canvas ends bottom_
    # margin px below the bar, a fade taller than that gets hard-clipped
    # mid-gradient - visible as a sharp cutoff line that reads as a floating
    # box instead of the bar bleeding into the footage below it.
    bottom_fade_h = min(fade_h, bottom_margin)
    if bottom_fade_h > 0:
        h_fade_bottom = _halpha_ramp(cw, bottom_fade_h, bar_alpha, min_alpha)
        v_fade_bottom = _valpha_ramp(cw, bottom_fade_h, 255).transpose(Image.FLIP_TOP_BOTTOM)
        bottom_fade_img = Image.new("RGBA", (cw, bottom_fade_h), (*bar_color, 0))
        bottom_fade_img.putalpha(ImageChops.multiply(v_fade_bottom, h_fade_bottom))
        img.paste(bottom_fade_img, (0, bar_bottom), bottom_fade_img)

    left_x  = bar["margin_left"]
    right_x = cw - bar["margin_right"]
    content_top    = bar_top + bar["padding_top"]
    content_bottom = bar_bottom - bar["padding_bottom"]

    # ── Horizontal layout: rank width fixes where the divider/title start ──
    r = style["rank"]
    rank_font = _font(fb, r["fontsize"])
    rank_text = f"{rank}."
    rank_w, rank_h = _measure(draw, rank_font, rank_text)[2:]

    next_x = left_x + rank_w
    rc_img = None
    if rank_change:
        rc = style["rank_change"]
        rc_dir, rc_amount = _parse_rank_change(rank_change)
        rc_img = _render_rank_change_mark(fb, rc, rc_dir, rc_amount)
        next_x += rc["chip_gap"] + rc_img.width

    d = style["divider"]
    div_x = next_x + d["gap"]

    t = style["title"]
    text_x = div_x + d["gap"]
    max_title_w = right_x - text_x - t["max_width_reserve"]

    title_font  = _font(fb, t["fontsize"])
    # "by" always renders in the artist's own font/size, never the title's -
    # it's part of the same visual unit as the artist name, not the title.
    artist_font = _font(fb, t["artist_fontsize"])

    # The separator and artist are fixed for the whole loop, so they're
    # measured once instead of re-measured on every character dropped.
    artist_text = artist.upper()
    fixed_w = _text_w(draw, artist_font, t["separator"]) + _text_w(draw, artist_font, artist_text)

    display_title = title
    full_w = _text_w(draw, title_font, display_title) + fixed_w
    while full_w > max_title_w and len(display_title) > 3:
        display_title = display_title[:-1]
        full_w = _text_w(draw, title_font, display_title + "…") + fixed_w
    if display_title != title:
        display_title += "…"

    st = style["stats"]
    label_font = _font(fb, st["fontsize"])
    value_font = _font(fb, st["fontsize"])
    delta_font = _font(fb, st["fontsize"])

    # ── Vertical layout: title row, then stats row, then rank spans both ───
    # Row height comes from the font's fixed ascent+descent, not the specific
    # string's ink bbox - titles with descenders (e.g. "Soda Pop") would
    # otherwise measure taller than ones without, throwing off row spacing
    # inconsistently from clip to clip.
    title_h = sum(title_font.getmetrics())
    value_h = sum(value_font.getmetrics())

    # Centered in the padded content area rather than pinned to content_top:
    # the block's actual height (from fixed font metrics) is smaller than
    # the space padding_top/padding_bottom leave for it, so anchoring to the
    # top leaves all that slack below row 2 (title hugging the bar's top
    # edge with an empty gap under the stats row).
    block_h = title_h + style["row_gap"] + value_h
    row1_y = content_top + max(0, (content_bottom - content_top - block_h) / 2)
    row1_baseline = row1_y + title_font.getmetrics()[0]
    row2_y = row1_y + title_h + style["row_gap"]
    row2_center_y = row2_y + value_h / 2
    block_bottom = row2_y + value_h

    rank_center_y = (row1_y + block_bottom) / 2
    rank_y = rank_center_y - rank_h / 2
    rank_y = max(content_top, min(rank_y, content_bottom - rank_h))
    rank_center_y = rank_y + rank_h / 2

    # ── Rank number, rank change, and divider ──────────────────────────────
    # Composite translucent shadow and divider so they blend over the bar
    # without replacing its alpha channel.
    translucent_layer = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    tl_draw = ImageDraw.Draw(translucent_layer)
    shadow_off = r["shadow_offset"]
    _draw_text(tl_draw, left_x + shadow_off[0], rank_y + shadow_off[1], rank_text, rank_font,
               (*_rgb(r["shadow_color"]), r["shadow_alpha"]))
    tl_draw.line([(div_x, row1_y), (div_x, block_bottom)],
                 fill=_rgba(d["color"], d["alpha"]), width=d["width"])
    img.alpha_composite(translucent_layer, (0, 0))

    draw = ImageDraw.Draw(img)
    _draw_text(draw, left_x, rank_y, rank_text, rank_font, _rgba(r["color"]))

    if rc_img is not None:
        rc = style["rank_change"]
        rc_x = int(round(left_x + rank_w + rc["chip_gap"]))
        rc_y = int(round(rank_center_y - rc_img.height / 2))
        img.alpha_composite(rc_img, (rc_x, rc_y))
        draw = ImageDraw.Draw(img)

    # ── Row 1: title, then "by" + artist sharing one baseline ──────────────
    # All three pieces sit on row1_baseline rather than each being centered
    # on its own ink bbox, so "by ARTIST" (smaller) reads as part of the
    # same text line as the title instead of floating at a slightly
    # different height. "by" always uses artist_font (same size as the
    # artist name), never the title's font.
    tw = _draw_baseline(draw, text_x, row1_baseline, display_title, title_font, _rgba(t["color"]))
    sep_x = text_x + tw
    sw = _draw_baseline(draw, sep_x, row1_baseline, t["separator"], artist_font, _rgba(t["separator_color"]))
    _draw_baseline(draw, sep_x + sw, row1_baseline, artist_text, artist_font, _rgba(t["artist_color"]))

    # ── Row 2: stats as plain label + value groups (no dots, no sub-boxes) ─
    values = {
        "released": release_date,
        "peak":     peak,
        "months":   months_on_chart,
        "views":    f"{int(views):,}",
    }
    cx = text_x
    for item in st["items"]:
        key = item["key"]
        value_text = str(values[key])

        lh = _measure(draw, label_font, item["label"])[3]
        lw, _ = _draw_text(draw, cx, row2_center_y - lh / 2, item["label"], label_font, _rgba(st["label_color"]))
        cx += lw + st["value_gap"]

        vh = _measure(draw, value_font, value_text)[3]
        vw, _ = _draw_text(draw, cx, row2_center_y - vh / 2, value_text, value_font, _rgba(item["value_color"]))
        cx += vw

        if key == "views" and views_gained is not None:
            sign = "+" if views_gained >= 0 else ""
            delta_text = f" ({sign}{views_gained:,})"
            up = views_gained >= 0
            delta_color = st["delta_color_up"] if up else st["delta_color_down"]
            dh = _measure(draw, delta_font, delta_text)[3]
            dw, _ = _draw_text(draw, cx, row2_center_y - dh / 2, delta_text, delta_font, _rgba(delta_color))
            cx += dw

        cx += st["group_gap"]

    # ── Entry badge: flat circular arc seal, bottom-right ──────────────────
    badge_types = style.get("badge_types", {})
    if entry_type and entry_type in badge_types:
        bg = style["badge"]
        bt = badge_types[entry_type]
        badge_layer, badge_pad = _render_badge(fb, bg, bt)
        visible_w = badge_layer.width - 2 * badge_pad
        visible_h = badge_layer.height - 2 * badge_pad
        center_x = cw - bg["margin_right"] - bg["diameter"] // 2
        center_y = rank_center_y + bg["center_y_offset"]
        bx = int(round(center_x - visible_w / 2 - badge_pad))
        by = int(round(center_y - visible_h / 2 - badge_pad))
        img.alpha_composite(badge_layer, (bx, by))

    return img


def build_song_filter_complex(cw, ch, fps, overlay_enter, overlay_exit, overlay_duration,
                              lead_bare, trail_bare, total_duration):
    """
    One-pass video graph for a full song segment. Scale/pad/fps once, build a
    bare copy and an overlaid copy from that same stream, trim the timeline
    pieces from those copies, wipe overlay on/off with xfade, then concat.

    Keeping this in one graph means the 24->30 retiming never restarts at an
    overlay wipe, so the video stays in step with the audio track across
    the wipes.

    Inputs: 0 = raw clip already trimmed to this segment's window, 1 = the
    overlay PNG looped for `total_duration`. Video only - the final assembly
    builds the audio track (see concatenate_clips).

    Relative timeline inside the trimmed input:
        [0, lead_bare)                          bare (edge clips only)
        [lead_bare, lead_bare+od)               wipe bare -> overlay
        [lead_bare+od, total-trail-od)          static overlay
        [total-trail-od, total-trail)           wipe overlay -> bare
        [total-trail, total)                    bare (edge clips only)
    """
    od = overlay_duration
    in_start = lead_bare
    in_end = lead_bare + od
    out_start = total_duration - trail_bare - od
    out_end = out_start + od

    # How many consumers each master stream needs (always the wipe/static
    # pieces; lead/trail only when this is an edge clip).
    bare_n = 2 + (1 if lead_bare else 0) + (1 if trail_bare else 0)
    ov_n = 3

    parts = [
        (
            f"[0:v]scale={cw}:{ch}:force_original_aspect_ratio=decrease,"
            f"pad={cw}:{ch}:(ow-iw)/2:(oh-ih)/2:color=black,"
            f"fps={fps},setsar=1,split=2[bare0][base]"
        ),
        # -loop'd image inputs default to 25fps - force match so xfade and
        # concat see identical frame pacing on every branch.
        f"[1:v]fps={fps}[ovsrc]",
        f"[base][ovsrc]overlay=0:0:format=auto[ov0]",
        f"[bare0]split={bare_n}" + "".join(f"[b{i}]" for i in range(bare_n)),
        f"[ov0]split={ov_n}" + "".join(f"[o{i}]" for i in range(ov_n)),
    ]

    bi = oi = 0  # next unused split pad on bare / overlay
    segments = []

    def _take_bare():
        nonlocal bi
        tag = f"b{bi}"
        bi += 1
        return tag

    def _take_ov():
        nonlocal oi
        tag = f"o{oi}"
        oi += 1
        return tag

    def _trim(src, start, end, dst):
        parts.append(f"[{src}]trim=start={start}:end={end},setpts=PTS-STARTPTS[{dst}]")

    if lead_bare:
        src = _take_bare()
        _trim(src, 0, lead_bare, "vlead")
        segments.append("[vlead]")

    bare_in = _take_bare()
    ov_in = _take_ov()
    _trim(bare_in, in_start, in_end, "bare_in")
    _trim(ov_in, in_start, in_end, "ov_in")
    # Cap xfade output to `od` - same reason as build_transition_filter_
    # complex: xfade can emit a few extra frames past duration=.
    parts.append(
        f"[bare_in][ov_in]xfade=transition={overlay_enter}:duration={od}:offset=0,"
        f"trim=duration={od},setpts=PTS-STARTPTS[vin]"
    )
    segments.append("[vin]")

    ov_static = _take_ov()
    _trim(ov_static, in_end, out_start, "vstatic")
    segments.append("[vstatic]")

    ov_out = _take_ov()
    bare_out = _take_bare()
    _trim(ov_out, out_start, out_end, "ov_out")
    _trim(bare_out, out_start, out_end, "bare_out")
    parts.append(
        f"[ov_out][bare_out]xfade=transition={overlay_exit}:duration={od}:offset=0,"
        f"trim=duration={od},setpts=PTS-STARTPTS[vwipeout]"
    )
    segments.append("[vwipeout]")

    if trail_bare:
        src = _take_bare()
        _trim(src, out_end, total_duration, "vtrail")
        segments.append("[vtrail]")

    parts.append(f"{''.join(segments)}concat=n={len(segments)}:v=1:a=0[vout]")
    return ";\n".join(parts)


def build_transition_filter_complex(cw, ch, video_transition, duration, fps=30):
    """
    Video-only clip-to-clip crossfade between two adjacent clips' bare footage.
    Each clip wipes its own overlay off during encode_song, so both sides are
    plain video here.

    Inputs: 0 = clip A (its last `duration`s), 1 = clip B (its first `duration`s).
    """
    def _bg(idx, tag):
        # Match frame rate before xfade so clips with different source frame
        # rates blend evenly.
        return (
            f"[{idx}:v]scale={cw}:{ch}:force_original_aspect_ratio=decrease,"
            f"pad={cw}:{ch}:(ow-iw)/2:(oh-ih)/2:color=black,fps={fps}[{tag}]"
        )

    return (
        f"{_bg(0, 'bgA')};"
        f"{_bg(1, 'bgB')};"
        # xfade (offset=0) keeps emitting clip B's remaining frames past
        # `duration`; trim caps the transition piece to the target length.
        f"[bgA][bgB]xfade=transition={video_transition}:duration={duration}:offset=0,"
        f"trim=duration={duration},setpts=PTS-STARTPTS[vout]"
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
