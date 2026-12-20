"""
Guards the overlay bar's fade, which builds a 1px vertical alpha ramp and
stretches it across the canvas width with NEAREST.

This is a rendered artifact, so the bar is checked for pixel-exact
equality against a simple reference implementation - a fade that is off by
one alpha step per row would be invisible in a diff but is still a
rendering change.
"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from . import context  # noqa: F401  (puts src/ on sys.path)

from PIL import Image

from render import overlay
from shared import config


def _reference_fade(cw, fade_h, bar_color, bar_alpha):
    """Simple reference implementation, kept as an oracle. Do not optimise."""
    col = Image.new("RGB", (1, max(fade_h, 1)))
    px = col.load()
    for y in range(fade_h):
        t = y / max(fade_h - 1, 1)
        px[0, y] = tuple(int(bar_color[i] + (bar_color[i] - bar_color[i]) * t) for i in range(3))
    fade_img = col.resize((max(cw, 1), max(fade_h, 1))).convert("RGBA")

    fade_alpha = Image.new("L", (cw, fade_h))
    fade_alpha.putdata(
        [int(bar_alpha * (y / max(fade_h - 1, 1))) for y in range(fade_h) for _ in range(cw)]
    )
    fade_img.putalpha(fade_alpha)
    return fade_img


def _new_fade(cw, fade_h, bar_color, bar_alpha):
    fade_img = Image.new("RGBA", (cw, fade_h), (*bar_color, 0))
    fade_img.putalpha(overlay._valpha_ramp(cw, fade_h, bar_alpha))
    return fade_img


class FadeRampTest(unittest.TestCase):
    def test_pixel_identical_to_reference(self):
        # Includes the real style.json geometry plus edge sizes: a 1px-tall
        # strip exercises the max(height-1, 1) divide-by-zero guard.
        for cw, fade_h in ((1920, 90), (1080, 40), (640, 1), (1, 5)):
            with self.subTest(cw=cw, fade_h=fade_h):
                self.assertEqual(
                    _new_fade(cw, fade_h, (8, 9, 18), 0.93 * 255).tobytes(),
                    _reference_fade(cw, fade_h, (8, 9, 18), 0.93 * 255).tobytes(),
                )

    def test_ramp_is_flat_across_each_row(self):
        """A vertical fade must not pick up any horizontal variation."""
        ramp = overlay._valpha_ramp(300, 20, 255)
        for y in range(20):
            row = {ramp.getpixel((x, y)) for x in range(300)}
            self.assertEqual(len(row), 1, f"row {y} varies horizontally: {row}")

    def test_ramp_runs_transparent_to_max_alpha(self):
        ramp = overlay._valpha_ramp(10, 50, 255)
        self.assertEqual(ramp.getpixel((0, 0)), 0)
        self.assertEqual(ramp.getpixel((0, 49)), 255)


class BuildOverlayImageTest(unittest.TestCase):
    """End-to-end smoke test over the real style, including title truncation."""

    def setUp(self):
        self.style = overlay.load_style()

    def _render(self, **kwargs):
        params = dict(
            rank=6, title="Supernova", artist="aespa", peak=6,
            release_date="2024.05.13", months_on_chart=8, views=109_584_467,
            entry_type="new_entry", views_gained=1_234_567, rank_change="\u2014",
        )
        params.update(kwargs)
        return overlay.build_overlay_image(self.style, **params)

    def test_renders_at_canvas_size(self):
        img = self._render()
        self.assertEqual(img.size, (self.style["canvas"]["width"], self.style["canvas"]["height"]))
        self.assertEqual(img.mode, "RGBA")

    def test_long_title_is_truncated_with_an_ellipsis(self):
        img = self._render(title="A" * 400)
        self.assertEqual(img.size, (self.style["canvas"]["width"], self.style["canvas"]["height"]))

    def test_renders_hangul_and_missing_optional_fields(self):
        """Hangul is the reason Pillow draws this instead of ffmpeg drawtext."""
        img = self._render(title="설탕 허니 아이스티", artist="BABYMONSTER",
                           entry_type="", views_gained=None, rank_change="")
        self.assertEqual(img.mode, "RGBA")

    def test_truncation_is_deterministic(self):
        self.assertEqual(
            self._render(title="B" * 200).tobytes(),
            self._render(title="B" * 200).tobytes(),
        )

    def test_styled_unicode_and_invisible_chars_render_pixel_identically_to_plain_text(self):
        plain = self._render(title="My Santa", artist="Hyolyn")
        styled = self._render(title="𝑴𝒚 𝑺𝒂𝒏𝒕𝒂\ufe0f\u200b", artist="𝑯𝒚𝒐𝒍𝒚𝒏")
        self.assertEqual(styled.tobytes(), plain.tobytes())

    def test_line_breaks_in_title_and_artist_render_as_single_spaces(self):
        plain = self._render(title="Beautiful Criminals (아름다운 범죄)", artist="STi 360 (Live)")
        for title, artist in (
            ("Beautiful Criminals\n(아름다운 범죄)", "STi\r360\r\n (Live)"),
            ("Beautiful Criminals\r(아름다운 범죄)", "STi \n\r 360 (Live)"),
            ("Beautiful Criminals\r\n(아름다운 범죄)", "STi 360\x85(Live)"),
        ):
            with self.subTest(title=title, artist=artist):
                self.assertEqual(self._render(title=title, artist=artist).tobytes(), plain.tobytes())

    def test_basic_layout_renders_styled_and_variation_selector_text_without_tofu(self):
        from PIL import ImageDraw, ImageFont

        font_path = overlay._resolve_font_path(self.style["font_bold"])
        font = ImageFont.truetype(font_path, 40, layout_engine=ImageFont.Layout.BASIC)

        def draw_text(text):
            img = Image.new("RGBA", (420, 90), (0, 0, 0, 0))
            overlay._draw_text(ImageDraw.Draw(img), 10, 10, text, font, (255, 255, 255, 255))
            return img.tobytes()

        self.assertEqual(draw_text("𝑴𝒚 𝑺𝒂𝒏𝒕𝒂"), draw_text("My Santa"))
        self.assertEqual(draw_text("PRESS START♥\ufe0e\u200b\ufeff"), draw_text("PRESS START♥"))
        self.assertEqual(draw_text("Music\u3000Video\xa0"), draw_text("Music Video "))


class BarTypographyAndToneTest(unittest.TestCase):
    """Verify bar text uses font_bold (rank numerals font_rank), the muted tone, and rank-change accent colors."""

    NEUTRAL_TONE = [176, 170, 184]

    def setUp(self):
        self.style = overlay.load_style()

    def test_style_has_no_regular_font_and_uses_unified_neutral_tone(self):
        self.assertNotIn("font_regular", self.style)
        self.assertIn("font_bold", self.style)
        self.assertEqual(self.style["rank_change"]["color_same"], self.NEUTRAL_TONE)
        self.assertEqual(self.style["title"]["separator_color"], self.NEUTRAL_TONE)
        self.assertEqual(self.style["title"]["artist_color"], self.NEUTRAL_TONE)
        self.assertEqual(self.style["stats"]["label_color"], self.NEUTRAL_TONE)
        items_by_key = {item["key"]: item for item in self.style["stats"]["items"]}
        self.assertEqual(items_by_key["released"]["value_color"], self.NEUTRAL_TONE)

    def test_every_drawn_text_uses_bold_face(self):
        font_paths = []
        real_font = overlay._font

        def record_font(path, size):
            font_paths.append((path, size))
            return real_font(path, size)

        with mock.patch("render.overlay._font", side_effect=record_font):
            overlay.build_overlay_image(
                self.style,
                rank=1, title="Supernova", artist="aespa", peak=1,
                release_date="2024.05.13", months_on_chart=8, views=109_584_467,
                entry_type="new_entry", views_gained=1_234_567, rank_change="↑3",
            )

        self.assertGreater(len(font_paths), 0)
        self.assertEqual({path for path, _ in font_paths}, {self.style["font_bold"], self.style["font_rank"]})
        # The rank face is loaded only at the rank numeral size.
        self.assertEqual({size for path, size in font_paths if path == self.style["font_rank"]},
                         {self.style["rank"]["fontsize"]})

    def test_neutral_and_rank_change_fills_in_draw_calls(self):
        from PIL import ImageDraw

        def capture_draws(rank_change):
            calls = []
            real_text = ImageDraw.ImageDraw.text

            def record_text(draw_self, xy, text, *args, **kwargs):
                calls.append((text, kwargs.get("fill")))
                return real_text(draw_self, xy, text, *args, **kwargs)

            with mock.patch.object(ImageDraw.ImageDraw, "text", record_text):
                overlay.build_overlay_image(
                    self.style,
                    rank=20, title="Supernova", artist="aespa", peak=1,
                    release_date="2024.05.13", months_on_chart=8, views=109_584_467,
                    entry_type="highest_jump", views_gained=1_234_567,
                    rank_change=rank_change,
                )
            return dict(calls)

        neutral_rgba = (*self.NEUTRAL_TONE, 255)
        same_fills = capture_draws("\u2014")
        for text in (
            self.style["title"]["separator"],
            "AESPA",
            "RELEASED:",
            "2024.05.13",
            "PEAK:",
            "MONTHS ON CHARTS:",
            "VIEWS:",
        ):
            with self.subTest(text=text):
                self.assertEqual(same_fills[text], neutral_rgba)
        self.assertNotIn("(\u2014)", same_fills)

        up_fills = capture_draws("↑3")
        self.assertEqual(up_fills["3"], (*self.style["rank_change"]["color_up"], 255))
        self.assertNotIn("(↑3)", up_fills)

        down_fills = capture_draws("↓12")
        self.assertEqual(down_fills["12"], (*self.style["rank_change"]["color_down"], 255))
        self.assertNotIn("(↓12)", down_fills)


class RankChangeMarkAndDividerTest(unittest.TestCase):
    """Verify unboxed chevron marks and alpha-safe divider and shadow compositing."""

    def setUp(self):
        self.style = overlay.load_style()

    def _bar_layers(self, style, rank_change, **kwargs):
        params = dict(
            rank=200, title="Step Back", artist="GOT the beat", peak=1,
            release_date="2022.01.03", months_on_chart=48, views=109_584_467,
            views_gained=None, rank_change=rank_change,
        )
        params.update(kwargs)
        return overlay._build_bar_layers(style, **params)

    def test_ranked_bar_without_arrow_draws_the_steady_mark(self):
        import copy

        style = copy.deepcopy(self.style)
        style["bar"]["opacity"] = 0.0
        steady = self._bar_layers(style, "\u2014")
        lane_x0, lane_x1 = steady["movement_lane"]
        lane_y = steady["rank_center_y"] - steady["band_top"]
        lane_box = (lane_x0, 0, lane_x1, steady["band_h"])
        steady_lane = steady["content_plane"].crop(lane_box)

        neutral = tuple(style["rank_change"]["color_same"])
        row = [steady["content_plane"].getpixel((x, lane_y)) for x in range(lane_x0, lane_x1)]
        self.assertTrue(any(px[3] > 200 and all(abs(a - b) <= 1 for a, b in zip(px[:3], neutral)) for px in row))

        for label in ("", None, "NEW", "\u2013"):
            with self.subTest(rank_change=label):
                layers = self._bar_layers(style, label)
                self.assertEqual(layers["movement_lane"], steady["movement_lane"])
                self.assertEqual(layers["content_plane"].crop(lane_box).tobytes(), steady_lane.tobytes())
                self.assertEqual(layers["content_plane"].tobytes(), steady["content_plane"].tobytes())

        for label in ("\u21913", "\u219312"):
            with self.subTest(rank_change=label):
                moved = self._bar_layers(style, label)
                self.assertNotEqual(moved["content_plane"].crop(lane_box).tobytes(), steady_lane.tobytes())

        empty_img = overlay.build_overlay_image(
            self.style, rank=200, title="Step Back", artist="GOT the beat", peak=1,
            release_date="2022.01.03", months_on_chart=48, views=109_584_467,
            entry_type="", views_gained=None, rank_change="",
        )
        steady_img = overlay.build_overlay_image(
            self.style, rank=200, title="Step Back", artist="GOT the beat", peak=1,
            release_date="2022.01.03", months_on_chart=48, views=109_584_467,
            entry_type="", views_gained=None, rank_change="\u2014",
        )
        self.assertEqual(empty_img.tobytes(), steady_img.tobytes())

    def test_unranked_bar_ignores_rank_change(self):
        renders = {
            label: self._bar_layers(self.style, label, ranked=False)
            for label in ("", "\u2014", "\u21913")
        }
        self.assertIsNone(renders[""]["movement_lane"])
        planes = {layers["content_plane"].tobytes() for layers in renders.values()}
        self.assertEqual(len(planes), 1)

    def test_divider_and_rank_shadow_do_not_lower_bar_alpha(self):
        img = overlay.build_overlay_image(
            self.style,
            rank=1, title="Supernova", artist="aespa", peak=1,
            release_date="2024.05.13", months_on_chart=8, views=109_584_467,
            entry_type="", views_gained=None, rank_change="↑12",
        )
        bar = self.style["bar"]
        ch = self.style["canvas"]["height"]
        bar_bottom = ch - bar["bottom_margin"]
        bar_top = bar_bottom - bar["solid_height"]
        mid_y = (bar_top + bar_bottom) // 2

        # Every pixel across the rank, chevron, and divider zone must stay at
        # least as opaque as the solid bar itself (no alpha-overwrite slit).
        alphas = [img.getpixel((x, mid_y))[3] for x in range(bar["margin_left"], 420)]
        self.assertGreater(min(alphas), 160)


class BadgeSmoothingTest(unittest.TestCase):
    """Verify the flat circular arc badge has smooth edges, flat colors, and renders all types."""

    def test_badge_outer_edge_has_intermediate_alpha_steps_and_flat_core(self):
        import copy

        style = copy.deepcopy(overlay.load_style())
        style["bar"]["opacity"] = 0.0
        img = overlay.build_overlay_image(
            style,
            rank=1, title="Supernova", artist="aespa", peak=1,
            release_date="2024.05.13", months_on_chart=8, views=109_584_467,
            entry_type="new_entry", views_gained=1_234_567, rank_change="↑3",
        )

        box, bx, by = overlay.badge_geometry(style)
        cw = style["canvas"]["width"]
        ch = style["canvas"]["height"]
        self.assertGreaterEqual(bx, 0)
        self.assertGreaterEqual(by, 0)
        self.assertLessEqual(bx + box, cw)
        self.assertLessEqual(by + box, ch)

        crop = img.crop((bx, by, bx + box, by + box))
        alphas = set(crop.getchannel("A").tobytes())
        mid_alphas = [a for a in alphas if 0 < a < 255]
        self.assertGreaterEqual(len(mid_alphas), 30)

        # Sample two interior points inside the flat core away from text and bars
        # to confirm uniform flat signature color (no gradient shading).
        core_rgb = tuple(style["badge_types"]["new_entry"]["color"])
        bg = style["badge"]
        center_x = cw - bg["margin_right"] - bg["diameter"] // 2
        bar = style["bar"]
        bar_bottom = ch - bar["bottom_margin"]
        bar_top = bar_bottom - bar["solid_height"]
        center_y = (bar_top + bar_bottom) // 2
        left_sample = img.getpixel((center_x - 70, center_y))
        right_sample = img.getpixel((center_x + 70, center_y))
        self.assertEqual(left_sample, (*core_rgb, 255))
        self.assertEqual(right_sample, (*core_rgb, 255))

    def test_include_badge_false_omits_badge_from_bar_image(self):
        import copy

        style = copy.deepcopy(overlay.load_style())
        style["bar"]["opacity"] = 0.0
        img = overlay.build_overlay_image(
            style,
            rank=1, title="Supernova", artist="aespa", peak=1,
            release_date="2024.05.13", months_on_chart=8, views=109_584_467,
            entry_type="highest_jump", views_gained=1_234_567, rank_change="↑3",
            include_badge=False,
        )
        box, bx, by = overlay.badge_geometry(style)
        crop = img.crop((bx, by, bx + box, by + box))
        self.assertIsNone(crop.getbbox())

    def test_ranked_row2_stats_stay_clear_of_badge_box_across_large_counts(self):
        import copy

        style = copy.deepcopy(overlay.load_style())
        style["bar"]["opacity"] = 0.0
        box, bx, by = overlay.badge_geometry(style)
        cases = [
            dict(rank=1, title="GANGNAM STYLE", artist="PSY", peak=1, months_on_chart=173,
                 views=5_900_000_000, views_gained=12_345_678),
            dict(rank=200, title="A" * 200, artist="BABYMONSTER", peak=200, months_on_chart=200,
                 views=99_999_999_999, views_gained=99_999_999),
        ]
        for case in cases:
            with self.subTest(views=case["views"], views_gained=case["views_gained"]):
                img_without = overlay.build_overlay_image(
                    style, release_date="2024.05.13", entry_type="highest_jump",
                    rank_change="↑3", include_badge=False, **case,
                )
                img_with = overlay.build_overlay_image(
                    style, release_date="2024.05.13", entry_type="highest_jump",
                    rank_change="↑3", include_badge=True, **case,
                )
                self.assertIsNone(img_without.crop((bx, by, bx + box, by + box)).getbbox())
                self.assertIsNotNone(img_with.crop((bx, by, bx + box, by + box)).getbbox())

    def test_bar_left_spine_and_top_rail_render_cleanly(self):
        style = overlay.load_style()
        img = overlay.build_overlay_image(
            style,
            rank=1, title="Supernova", artist="aespa", peak=1,
            release_date="2024.05.13", months_on_chart=8, views=109_584_467,
            entry_type="", views_gained=None, rank_change="↑3",
        )
        bar = style["bar"]
        bar_bottom = style["canvas"]["height"] - bar["bottom_margin"]
        bar_top = bar_bottom - bar["solid_height"]
        mid_y = (bar_top + bar_bottom) // 2
        spine_px = img.getpixel((3, mid_y))
        # Left spine shows the Seoul Rose accent cleanly over the dark bar.
        self.assertGreater(spine_px[0], 220)
        self.assertLess(spine_px[1], 80)
        self.assertTrue(90 < spine_px[2] < 160)
        # Top rail starts flush right of the spine and brightens the top edge.
        rail_px = img.getpixel((bar["spine_width"] + 20, bar_top))
        below_px = img.getpixel((bar["spine_width"] + 20, bar_top + 10))
        self.assertGreater(rail_px[0], below_px[0])

    def test_detached_badge_animation_rotates_and_bounces_core_and_rings(self):
        style = overlay.load_style()
        f_form = overlay.render_badge_frame(style, "highest_jump", 0.18, 6.0, scale=2)
        f_hold_a = overlay.render_badge_frame(style, "highest_jump", 2.0, 6.0, beat=0.0, scale=2)
        f_hold_b = overlay.render_badge_frame(style, "highest_jump", 3.0, 6.0, beat=0.0, scale=2)
        f_beat = overlay.render_badge_frame(style, "highest_jump", 2.0, 6.0, beat=1.35, scale=2)
        f_exit = overlay.render_badge_frame(style, "highest_jump", 5.90, 6.0, scale=2)

        self.assertNotEqual(f_form.tobytes(), f_hold_a.tobytes())
        self.assertNotEqual(f_hold_a.tobytes(), f_hold_b.tobytes())
        self.assertNotEqual(f_hold_a.tobytes(), f_beat.tobytes())
        self.assertNotEqual(f_hold_a.tobytes(), f_exit.tobytes())

        # Beat pulse pushes outer ring pixels farther from center and bounces
        # the core disc outward while keeping its flat signature fill intact.
        self.assertGreater(f_beat.getbbox()[2], f_hold_a.getbbox()[2])
        cx = f_hold_a.width // 2
        cy = f_hold_a.height // 2
        core_rgb = tuple(style["badge_types"]["highest_jump"]["color"])
        self.assertEqual(f_beat.getpixel((cx - 72, cy)), (*core_rgb, 255))
        # Just outside the resting core bezel (r_bezel=88*u), the bounced core
        # expands into the gap while staying clear of the inner orbital ring.
        u = style["badge"]["diameter"] / 206.0
        bezel_edge_x = cx + int(round(90.5 * u))
        self.assertNotEqual(f_hold_a.getpixel((bezel_edge_x, cy)), f_beat.getpixel((bezel_edge_x, cy)))
        self.assertGreater(f_beat.getpixel((bezel_edge_x, cy))[3], 200)

        # Verify the cached-core fast hold path also bounces the core cleanly
        # and matches the uncached bounding box and core geometry across beats.
        core_cache = overlay._build_badge_core_cache(style, "highest_jump", scale=4)
        for bt in (0.0, 0.25, 0.6, 1.0, 1.45):
            u_frame_2x = overlay.render_badge_frame(style, "highest_jump", 2.0, 6.0, beat=bt, scale=2)
            u_frame_4x = overlay.render_badge_frame(style, "highest_jump", 2.0, 6.0, beat=bt, scale=4)
            c_frame = overlay.render_badge_frame(style, "highest_jump", 2.0, 6.0, beat=bt, cached_core=core_cache, scale=2)
            self.assertEqual(c_frame.getbbox(), u_frame_2x.getbbox(), f"bbox mismatch at beat={bt}")
            # Measure subpixel core bezel radius along the horizontal midline
            # (inside the gap before the inner color orbital arc) to pin cached
            # core scale to the uncached reference within anti-aliasing tolerance.
            scan_end = cx + int(round((91.0 + 7.0 * bt) * u))
            r_u = sum(u_frame_4x.getpixel((x, cy))[3] for x in range(cx, scan_end)) / 255.0
            r_c = sum(c_frame.getpixel((x, cy))[3] for x in range(cx, scan_end)) / 255.0
            self.assertLessEqual(
                abs(r_c - r_u), 0.30,
                f"cached core radius drifted at beat={bt}: cached={r_c:.2f}, uncached={r_u:.2f}",
            )
            # Check pixel difference across the core disc interior + bezel edge.
            core_span = int(round(90.0 * u * (1.0 + 0.068 * bt))) + 2
            u_core = u_frame_4x.crop((cx - core_span, cy - core_span, cx + core_span, cy + core_span)).tobytes()
            c_core = c_frame.crop((cx - core_span, cy - core_span, cx + core_span, cy + core_span)).tobytes()
            mad = sum(abs(a - b) for a, b in zip(u_core, c_core)) / len(u_core)
            self.assertLess(mad, 1.5, f"cached core pixel MAD too high at beat={bt}: {mad:.2f}")

        # Verify formation-to-hold handover at beat=0.0 keeps core radius steady.
        f_pre = overlay.render_badge_frame(style, "highest_jump", 1.05 - 1.0 / 30.0, 6.0, beat=0.0, scale=4)
        f_hold0 = overlay.render_badge_frame(style, "highest_jump", 1.05, 6.0, beat=0.0, cached_core=core_cache, scale=2)
        scan0 = cx + int(round(91.0 * u))
        r_pre = sum(f_pre.getpixel((x, cy))[3] for x in range(cx, scan0)) / 255.0
        r_hold0 = sum(f_hold0.getpixel((x, cy))[3] for x in range(cx, scan0)) / 255.0
        self.assertLessEqual(
            abs(r_hold0 - r_pre), 0.30,
            f"formation-to-hold handover core radius jump: pre={r_pre:.2f}, hold={r_hold0:.2f}",
        )

        c_rest = overlay.render_badge_frame(style, "highest_jump", 2.0, 6.0, beat=0.0, cached_core=core_cache, scale=2)
        c_beat = overlay.render_badge_frame(style, "highest_jump", 2.0, 6.0, beat=1.35, cached_core=core_cache, scale=2)
        self.assertEqual(c_beat.getpixel((cx - 72, cy)), (*core_rgb, 255))
        self.assertNotEqual(c_rest.getpixel((bezel_edge_x, cy)), c_beat.getpixel((bezel_edge_x, cy)))
        self.assertGreater(c_beat.getpixel((bezel_edge_x, cy))[3], 200)

    def test_extract_beat_envelope_locks_to_song_bpm(self):
        import array
        import math
        import tempfile
        import wave

        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "bpm120.wav"
            sr = 48000
            dur = 4.0
            samples = array.array("h")
            # 4s clip at 120 BPM (beat every 0.5s from 0.25s) over a steady synth pad.
            for i in range(int(sr * dur)):
                t = i / sr
                phase = (t - 0.25) % 0.5
                kick = math.exp(-phase * 35.0) * math.sin(2 * math.pi * 75 * t) if t >= 0.25 else 0.0
                pad = 0.20 * math.sin(2 * math.pi * 110 * t)
                val = int(max(-32767, min(32767, 26000 * (kick + pad))))
                samples.append(val)
            with wave.open(str(wav), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(samples.tobytes())
            env = overlay.extract_beat_envelope(str(wav), 0.0, dur, fps=30)
            self.assertEqual(len(env), 120)
            # Every 120 BPM beat (at 0.25, 0.75, 1.25, ..., 3.75s) triggers a strong pulse.
            for beat_t in (0.25, 0.75, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75):
                fi = int(round(beat_t * 30))
                self.assertGreater(max(env[max(0, fi - 1) : min(120, fi + 3)]), 0.65, f"missed beat at {beat_t}s")

    def test_extract_beat_envelope_accents_downbeats_and_reacts_to_volume(self):
        import array
        import math
        import tempfile
        import wave

        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "downbeat_vol.wav"
            sr = 48000
            dur = 6.0
            samples = array.array("h")
            # 6s @ 120 BPM (beat every 0.5s): first 2s quiet verse, last 4s loud
            # chorus with accented Beat 1 downbeats (0, 2.0, 4.0s).
            for i in range(int(sr * dur)):
                t = i / sr
                beat_num = int(t / 0.5)
                phase = t - beat_num * 0.5
                loud = 1.0 if t >= 2.0 else 0.28
                is_downbeat = (beat_num % 4 == 0)
                kick_amp = (1.0 if is_downbeat else 0.55) * loud
                kick = kick_amp * math.exp(-phase * 32.0) * math.sin(2 * math.pi * 72 * t)
                pad = 0.22 * loud * math.sin(2 * math.pi * 110 * t)
                val = int(max(-32767, min(32767, 26000 * (kick + pad))))
                samples.append(val)
            with wave.open(str(wav), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(samples.tobytes())

            env = overlay.extract_beat_envelope(str(wav), 0.0, dur, fps=30)
            self.assertEqual(len(env), 180)
            quiet_avg = sum(env[10:55]) / 45
            loud_avg = sum(env[70:170]) / 100
            self.assertGreater(loud_avg, quiet_avg * 1.8)
            # Downbeats at 2.0s (f=60) and 4.0s (f=120) jump above offbeats at 2.5s (f=75) and 4.5s (f=135).
            db_peak = max(max(env[59:63]), max(env[119:123]))
            off_peak = max(max(env[74:78]), max(env[134:138]))
            self.assertGreater(db_peak, off_peak * 1.25)

    def test_extract_beat_envelope_finds_mild_downbeat_on_uneven_bar_window(self):
        import array
        import math
        import random
        import tempfile
        import wave

        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "uneven_downbeat.wav"
            sr = 48000
            dur = 15.0
            offset = 1.0  # Starts on beat 3 (off the downbeat), 30 beats total (8, 8, 7, 7 per phase).
            rng = random.Random(1)
            samples = array.array("h")
            for i in range(int(sr * dur)):
                t = i / sr + offset
                bn = int(t / 0.5)
                ph = t - bn * 0.5
                kick_amp = 1.0 if (bn % 4 == 0) else 0.85
                kick = kick_amp * math.exp(-ph * 30.0) * math.sin(2 * math.pi * 60 * t)
                snare = (0.5 * math.exp(-ph * 25.0) * (rng.random() * 2.0 - 1.0)) if (bn % 2 == 1) else 0.0
                pad = 0.15 * math.sin(2 * math.pi * 220 * t)
                samples.append(int(max(-32767, min(32767, 20000 * (kick + snare + pad)))))
            with wave.open(str(wav), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(samples.tobytes())

            env = overlay.extract_beat_envelope(str(wav), 0.0, dur, fps=30)
            self.assertEqual(len(env), 450)
            by_pos = {0: [], 1: [], 2: [], 3: []}
            t = math.ceil(offset / 0.5) * 0.5
            while t - offset < dur - 0.1:
                fi = int(round((t - offset) * 30))
                by_pos[int(round(t / 0.5)) % 4].append(max(env[max(0, fi - 1) : fi + 3]))
                t += 0.5
            means = {k: sum(v) / len(v) for k, v in by_pos.items()}
            self.assertEqual(max(means, key=means.get), 0, f"expected beat 1 downbeat to lead, got {means}")
            other_max = max(means[1], means[2], means[3])
            self.assertGreater(means[0], other_max * 1.25, f"downbeat accent too weak: {means}")

    def test_bar_entrance_end_matches_static_overlay_pixels(self):
        style = overlay.load_style()
        kwargs = dict(
            rank=1, title="Supernova", artist="aespa", peak=1,
            release_date="2024.05.13", months_on_chart=8, views=109_584_467,
            views_gained=1_234_567, rank_change="↑3",
        )
        layers = overlay._build_bar_layers(style, **kwargs)
        f_start = overlay._render_bar_transition_frame(layers, 0.05, mode="enter")
        f_mid = overlay._render_bar_transition_frame(layers, 0.45, mode="enter")
        f_end = overlay._render_bar_transition_frame(layers, 1.0, mode="enter")
        f_exit_start = overlay._render_bar_transition_frame(layers, 0.0, mode="exit")
        f_exit_mid = overlay._render_bar_transition_frame(layers, 0.5, mode="exit")
        self.assertNotEqual(f_start.tobytes(), f_mid.tobytes())
        self.assertNotEqual(f_mid.tobytes(), f_end.tobytes())
        self.assertNotEqual(f_end.tobytes(), f_exit_mid.tobytes())

        static_img = overlay.build_overlay_image(style, entry_type="", include_badge=False, **kwargs)
        band_top = layers["band_top"]
        band_h = layers["band_h"]
        static_strip = static_img.crop((0, band_top, layers["cw"], band_top + band_h))
        self.assertEqual(f_end.tobytes(), static_strip.tobytes())
        self.assertEqual(f_exit_start.tobytes(), static_strip.tobytes())

    def test_unranked_overlay_omits_rank_stats_and_badge(self):
        from PIL import ImageDraw

        style = overlay.load_style()
        drawn_texts = []
        real_text = ImageDraw.ImageDraw.text

        def record_text(draw_self, xy, text, *args, **kwargs):
            drawn_texts.append(text)
            return real_text(draw_self, xy, text, *args, **kwargs)

        kwargs = dict(
            rank=1, title="Supernova", artist="aespa", peak=1,
            release_date="2026.11.24", months_on_chart=1, views=14_820_510,
            views_gained=500_000, rank_change="↑3", ranked=False,
        )
        with mock.patch.object(ImageDraw.ImageDraw, "text", record_text):
            img = overlay.build_overlay_image(style, entry_type="new_entry", **kwargs)

        self.assertIn("Supernova", drawn_texts)
        self.assertIn("AESPA", drawn_texts)
        self.assertIn("RELEASED:", drawn_texts)
        self.assertNotIn("VIEWS:", drawn_texts)
        self.assertNotIn("1.", drawn_texts)
        self.assertNotIn("PEAK:", drawn_texts)
        self.assertNotIn("MONTHS ON CHARTS:", drawn_texts)
        self.assertFalse(any("(+500,000)" in t for t in drawn_texts))

        # No badge pixels drawn in the badge zone, and side-swipe settles cleanly.
        box, bx, by = overlay.badge_geometry(style)
        # Check above the bar inside the badge box where the outer rings would extend.
        bar = style["bar"]
        bar_top = style["canvas"]["height"] - bar["bottom_margin"] - bar["solid_height"] - bar["fade_height"]
        above_bar_badge = img.crop((bx, by, bx + box, bar_top))
        self.assertIsNone(above_bar_badge.getbbox())

        layers = overlay._build_bar_layers(style, **kwargs)
        f_end = overlay._render_bar_transition_frame(layers, 1.0, mode="enter")
        static_strip = img.crop((0, layers["band_top"], layers["cw"], layers["band_top"] + layers["band_h"]))
        self.assertEqual(f_end.tobytes(), static_strip.tobytes())

    def test_all_badge_types_render_cleanly(self):
        style = overlay.load_style()
        for entry_type in style["badge_types"]:
            with self.subTest(entry_type=entry_type):
                img = overlay.build_overlay_image(
                    style,
                    rank=2, title="Kill This Love", artist="BLACKPINK", peak=1,
                    release_date="2019.04.04", months_on_chart=91, views=2_000_000_000,
                    entry_type=entry_type, views_gained=5_000_000, rank_change="↓4",
                )
                self.assertEqual(img.mode, "RGBA")


class ResolveFontPathTest(unittest.TestCase):
    def setUp(self):
        overlay._resolve_font_path.cache_clear()
        overlay._font.cache_clear()

    def tearDown(self):
        overlay._resolve_font_path.cache_clear()
        overlay._font.cache_clear()

    def test_uses_configured_path_when_it_exists(self):
        configured = "C:/Windows/Fonts/malgunbd.ttf"
        with mock.patch("render.overlay.os.path.exists", return_value=True):
            self.assertEqual(overlay._resolve_font_path(configured), configured)

    def test_falls_back_to_first_installed_bold_hangul_font(self):
        configured = "C:/Windows/Fonts/malgunbd.ttf"
        nanum_bold = overlay._FALLBACK_FONTS[0]

        def exists(path):
            return path == nanum_bold

        with mock.patch("render.overlay.os.path.exists", side_effect=exists):
            self.assertEqual(overlay._resolve_font_path(configured), nanum_bold)

    def test_bundled_bold_face_renders_hangul_without_system_fonts(self):
        fonts = context._SRC.parent / "assets" / "fonts"
        with mock.patch("render.overlay.os.path.exists",
                        side_effect=lambda path: Path(path).parent == fonts and Path(path).is_file()):
            path = "C:/Windows/Fonts/malgunbd.ttf"
            self.assertEqual(Path(overlay._resolve_font_path(path)),
                             fonts / "NanumGothic-Bold.ttf")
            font = overlay._font(path, 32)
            self.assertIsNotNone(font.getmask("한").getbbox())
            self.assertNotEqual(bytes(font.getmask("한")), bytes(font.getmask("글")))

    def test_returns_original_path_when_no_fallback_is_installed(self):
        configured = "C:/Windows/Fonts/malgunbd.ttf"
        with mock.patch("render.overlay.os.path.exists", return_value=False):
            self.assertEqual(overlay._resolve_font_path(configured), configured)


class GenActsBarOverlayTest(unittest.TestCase):
    """Verify the generation act bar layout, 0-px Row 2 stability, and Row 1 truncation."""

    STYLE_PATH = context._SRC.parent / "assets" / "templates" / "style_gen_acts.json"
    YEARLY_STYLE_PATH = context._SRC.parent / "assets" / "templates" / "style_acts.json"
    NEUTRAL_TONE = [176, 170, 184]

    def _capture_fg_draws(self, fn):
        from PIL import ImageDraw

        calls = []
        real_text = ImageDraw.ImageDraw.text

        def record_text(draw_self, xy, text, *args, **kwargs):
            fill = kwargs.get("fill")
            if fill and fill[3] == 255:
                calls.append((text, xy[0], fill))
            return real_text(draw_self, xy, text, *args, **kwargs)

        with mock.patch.object(ImageDraw.ImageDraw, "text", record_text):
            result = fn()
        return result, calls

    def test_style_gen_acts_template_matches_locked_bar_and_keeps_style_acts_absent(self):
        self.assertTrue(self.STYLE_PATH.is_file())
        self.assertFalse(self.YEARLY_STYLE_PATH.exists())
        base = overlay.load_style()
        style = overlay.load_style(self.STYLE_PATH)
        self.assertNotIn("font_regular", style)
        for section in ("canvas", "bar", "rank", "rank_change", "divider", "view_sources", "badge"):
            self.assertEqual(style[section], base[section])
        self.assertEqual(
            [(it["key"], it["label"]) for it in style["stats"]["items"]],
            [("debut", "DEBUT:"), ("songs", "SONGS:"), ("peak", "PEAK:"),
             ("months", "MONTHS ON CHARTS:"), ("views", "VIEWS:")],
        )

    def test_act_row1_and_row2_keys_respect_style_items(self):
        style = overlay.load_style(self.STYLE_PATH)
        act = {"name": "aespa", "featured_title": "Supernova", "debut_year": 2020, "songs": 42}
        _, calls = self._capture_fg_draws(lambda: overlay.build_overlay_image(
            style, rank=1, title="Supernova", artist="aespa", peak=1,
            release_date="2024.05.13", months_on_chart=1, views=5_420_183_912,
            entry_type="", views_gained=None, rank_change="", act=act,
        ))
        fills = {text: fill for text, _, fill in calls}
        neutral = (*self.NEUTRAL_TONE, 255)
        self.assertEqual(fills["AESPA"], (*style["title"]["color"], 255))
        self.assertNotIn("aespa", fills)
        for tok in ("  FEATURING ", '"Supernova"', "DEBUT:", "2020", "SONGS:", "42"):
            self.assertEqual(fills[tok], neutral)
        self.assertNotIn(style["title"]["separator"], fills)

        # Missing debut_year draws "-", empty featured_title omits FEATURING,
        # and standard song style omits debut/songs keys.
        _, no_feat = self._capture_fg_draws(lambda: overlay.build_overlay_image(
            style, rank=20, title="", artist="IVE", peak=20, release_date="",
            months_on_chart=1, views=900_000_000, entry_type="", views_gained=None,
            rank_change="", act={"name": "IVE", "featured_title": "", "debut_year": None, "songs": 18},
        ))
        no_feat_texts = {text for text, _, _ in no_feat}
        self.assertIn("-", no_feat_texts)
        self.assertNotIn("  FEATURING ", no_feat_texts)

        _, song_calls = self._capture_fg_draws(lambda: overlay.build_overlay_image(
            overlay.load_style(), rank=1, title="Supernova", artist="aespa", peak=1,
            release_date="2024.05.13", months_on_chart=1, views=5_420_183_912,
            entry_type="", views_gained=None, rank_change="", act=act,
        ))
        song_texts = {text for text, _, _ in song_calls}
        self.assertIn("RELEASED:", song_texts)
        self.assertNotIn("DEBUT:", song_texts)
        self.assertNotIn("SONGS:", song_texts)

    def test_row2_stat_x_positions_have_zero_shift_across_ranks_and_act_names(self):
        style = overlay.load_style(self.STYLE_PATH)
        _, badge_x, _ = overlay.badge_geometry(style)
        safe_x = badge_x - int(style["view_sources"]["badge_clearance"])
        names = [
            "IVE", "aespa", "NewJeans", "LE SSERAFIM", "ITZY",
            "(G)I-DLE", "TOMORROW X TOGETHER", "Stray Kids", "STAYC", "NMIXX",
            "EVERGLOW", "Kep1er", "IZ*ONE", "fromis_9", "LOONA",
            "VIVIZ", "Billlie", "PURPLE KISS", "LIGHTSUM", "CLASS:y",
        ]
        labels = ("DEBUT:", "SONGS:", "PEAK:", "MONTHS ON CHARTS:", "VIEWS:")
        ref_lbl_xs = ref_val_xs = ref_base = None
        for rank, name in enumerate(names, start=1):
            debut = None if rank == 20 else 2018 + (rank % 5)
            songs_n = 7 if rank == 20 else (148 if rank == 7 else rank * 4)
            views = 28_500_000_000 if rank == 7 else 120_000_000 * (21 - rank)
            act = {"name": name, "featured_title": f"Song {rank}", "debut_year": debut, "songs": songs_n}
            layers, calls = self._capture_fg_draws(lambda r=rank, n=name, v=views, a=act: overlay._build_bar_layers(
                style, rank=r, title=a["featured_title"], artist=n, peak=r,
                release_date="", months_on_chart=1, views=v, views_gained=None,
                rank_change="", ranked=True, act=a,
            ))
            lbl_xs = {t: x for t, x, _ in calls if t in labels}
            val_xs = {calls[i][0]: calls[i + 1][1] for i in range(len(calls) - 1) if calls[i][0] in labels}
            self.assertEqual(set(lbl_xs.keys()), set(labels))
            if ref_lbl_xs is None:
                ref_lbl_xs, ref_val_xs, ref_base = lbl_xs, val_xs, layers["base_plane"].tobytes()
            else:
                self.assertEqual(lbl_xs, ref_lbl_xs, f"label x shifted at rank {rank} ({name})")
                self.assertEqual(val_xs, ref_val_xs, f"value x shifted at rank {rank} ({name})")
                self.assertEqual(layers["base_plane"].tobytes(), ref_base)
            self.assertIsNone(layers["content_plane"].crop((safe_x, 0, layers["cw"], layers["band_h"])).getbbox())

    def test_featured_title_truncates_with_ellipsis_strictly_inside_safe_boundary(self):
        style = overlay.load_style(self.STYLE_PATH)
        _, badge_x, _ = overlay.badge_geometry(style)
        safe_x = badge_x - int(style["view_sources"]["badge_clearance"])
        cases = [
            ("IVE", "I AM (Special Extended Concert Broadcast Remix Edition With Very Long Subtitle For Truncation)"),
            ("TOMORROW X TOGETHER", "0X1=LOVESONG (I Know I Love You) feat. Seori (Official Extended Version)"),
            ("TOMORROW X TOGETHER", "어느날 머리에서 뿔이 자랐다 (CROWN) - Special Extended Performance Edition"),
            ("LE SSERAFIM", "Déjà Vu Étoile " + "A" * 160),
        ]
        for name, long_song in cases:
            with self.subTest(name=name, long_song=long_song[:28]):
                act = {"name": name, "featured_title": long_song, "debut_year": 2019, "songs": 64}
                layers, calls = self._capture_fg_draws(lambda n=name, s=long_song, a=act: overlay._build_bar_layers(
                    style, rank=1, title=s, artist=n, peak=1, release_date="",
                    months_on_chart=1, views=12_345_678_901, views_gained=98_765_432,
                    rank_change="", ranked=True, act=a,
                ))
                texts = [t for t, _, _ in calls]
                feat = "".join(texts[texts.index("  FEATURING ") + 1:texts.index("DEBUT:")])
                self.assertTrue(feat.startswith('"') and feat.endswith('…"') and not feat.endswith('.…"'), feat)
                self.assertIsNone(layers["content_plane"].crop((safe_x, 0, layers["cw"], layers["band_h"])).getbbox())

    def test_act_bar_debut_view_sources_animation_and_static_parity(self):
        style = overlay.load_style(self.STYLE_PATH)
        act = {"name": "aespa", "featured_title": "Supernova", "debut_year": 2020, "songs": 46}
        kwargs = dict(
            rank=1, title="Supernova", artist="aespa", peak=1, release_date="2024.05.13",
            months_on_chart=1, views=4_812_345_678, views_gained=None, rank_change="",
            view_sources=[("MV", 52), ("AUDIO", 47), ("LIVE", "<1")], act=act,
        )
        layers = overlay._build_bar_layers(style, **kwargs)
        f_end = overlay._render_bar_transition_frame(layers, 1.0, mode="enter")
        static_img = overlay.build_overlay_image(style, entry_type="", include_badge=False, **kwargs)
        self.assertEqual(
            f_end.tobytes(),
            static_img.crop((0, layers["band_top"], layers["cw"], layers["band_top"] + layers["band_h"])).tobytes(),
        )
        lane_x0, lane_x1 = layers["movement_lane"]
        self.assertIsNotNone(layers["content_plane"].crop((lane_x0, 0, lane_x1, layers["band_h"])).getbbox())
        with mock.patch("render.overlay._encode_qtrle", return_value=(0, "")) as enc_mock:
            out_path, band_top = overlay.render_bar_animation(
                style, mode="enter", duration=0.1, fps=10, out_path="/tmp/test_act.mov", **kwargs,
            )
            self.assertEqual((out_path, band_top, enc_mock.call_count), ("/tmp/test_act.mov", layers["band_top"], 1))

    def test_act_row1_displays_all_caps_names_and_keeps_featured_song_casing(self):
        style = overlay.load_style(self.STYLE_PATH)
        _, badge_x, _ = overlay.badge_geometry(style)
        safe_x = badge_x - int(style["view_sources"]["badge_clearance"])
        cases = (
            ("aespa", "AESPA", "Supernova"),
            ("Itzy", "ITZY", "Wannabe"),
            ("Le Sserafim", "LE SSERAFIM", "Antifragile"),
            ("Stray Kids", "STRAY KIDS", "God's Menu"),
            ("Tomorrow X Together", "TOMORROW X TOGETHER", "Sugar Rush Ride"),
            ("Iz*One", "IZ*ONE", "La Vie en Rose"),
        )
        for raw_name, expected_name, song_title in cases:
            with self.subTest(act=raw_name):
                act = {"name": raw_name, "featured_title": song_title, "debut_year": 2019, "songs": 42}
                layers, calls = self._capture_fg_draws(
                    lambda n=raw_name, s=song_title, a=act: overlay._build_bar_layers(
                        style, rank=1, title=s, artist=n, peak=1, release_date="",
                        months_on_chart=1, views=5_420_183_912, views_gained=None,
                        rank_change="", ranked=True, act=a,
                    )
                )
                drawn = [text for text, _, _ in calls]
                self.assertIn(expected_name, drawn)
                self.assertIn(f'"{song_title}"', drawn)
                self.assertNotIn(raw_name, drawn)
                self.assertIsNone(
                    layers["content_plane"].crop((safe_x, 0, layers["cw"], layers["band_h"])).getbbox()
                )


if __name__ == "__main__":
    unittest.main()


class LandscapeRowViewsLabelTest(unittest.TestCase):
    """A row's views_label replaces the Row 2 views label on ranked landscape bars, static and animated."""

    TEMPLATES = context._SRC.parent / "assets" / "templates"
    CASES = (
        ("style.json", None),
        ("style_gen_acts.json", {"name": "aespa", "featured_title": "Supernova", "debut_year": 2020, "songs": 42}),
    )

    def _kwargs(self, act):
        return dict(
            rank=2, title="Supernova", artist="aespa", peak=1,
            release_date="2024.05.13", months_on_chart=8, views=2_075_887_260,
            views_gained=None, rank_change="", ranked=True, act=act,
        )

    def _drawn_texts(self, fn):
        drawn = []
        real_draw = overlay._draw_baseline

        def _capture(draw, x, y, text, *args, **kw):
            drawn.append(text)
            return real_draw(draw, x, y, text, *args, **kw)

        with mock.patch.object(overlay, "_draw_baseline", side_effect=_capture):
            fn()
        return drawn

    def _animation_frames(self, style, mode, **kwargs):
        captured = []

        def _fake_encode(frames, width, height, fps, out_path):
            captured.extend(frame.tobytes() for frame in frames)
            return 0, ""

        with mock.patch.object(overlay, "_encode_qtrle", side_effect=_fake_encode):
            overlay.render_bar_animation(style, mode=mode, duration=0.1, fps=30, out_path="unused.mov", **kwargs)
        return captured

    def test_static_overlay_draws_the_row_views_label(self):
        for name, act in self.CASES:
            with self.subTest(template=name):
                style = overlay.load_style(self.TEMPLATES / name)
                kwargs = self._kwargs(act)
                plain = self._drawn_texts(lambda: overlay.build_overlay_image(style, entry_type="", **kwargs))
                labeled = self._drawn_texts(lambda: overlay.build_overlay_image(
                    style, entry_type="", views_label="AUDIO VIEWS:", **kwargs,
                ))
                self.assertIn("VIEWS:", plain)
                self.assertNotIn("AUDIO VIEWS:", plain)
                self.assertIn("AUDIO VIEWS:", labeled)
                self.assertNotIn("VIEWS:", labeled)
                self.assertIn("2,075,887,260", labeled)

                # Other stat labels keep the style's text.
                self.assertEqual(
                    [t for t in plain if t.endswith(":") and t != "VIEWS:"],
                    [t for t in labeled if t.endswith(":") and t != "AUDIO VIEWS:"],
                )

    def test_unset_views_label_renders_byte_identical(self):
        for name, act in self.CASES:
            with self.subTest(template=name):
                style = overlay.load_style(self.TEMPLATES / name)
                kwargs = self._kwargs(act)
                plain = overlay.build_overlay_image(style, entry_type="", **kwargs).tobytes()
                for unset in (None, "", "   "):
                    self.assertEqual(
                        overlay.build_overlay_image(style, entry_type="", views_label=unset, **kwargs).tobytes(),
                        plain,
                    )
                self.assertEqual(
                    self._animation_frames(style, "enter", views_label=None, **kwargs),
                    self._animation_frames(style, "enter", **kwargs),
                )

    def test_enter_and_exit_animation_draw_the_row_views_label(self):
        for name, act in self.CASES:
            with self.subTest(template=name):
                style = overlay.load_style(self.TEMPLATES / name)
                kwargs = self._kwargs(act)
                bar_only = overlay.build_overlay_image(
                    style, entry_type="", include_frame=False, include_badge=False,
                    views_label="PERF VIEWS:", **kwargs,
                )
                layers = overlay._build_bar_layers(style, views_label="PERF VIEWS:", **kwargs)
                static_strip = bar_only.crop(
                    (0, layers["band_top"], layers["cw"], layers["band_top"] + layers["band_h"]),
                ).tobytes()
                enter = self._animation_frames(style, "enter", views_label="PERF VIEWS:", **kwargs)
                exit_ = self._animation_frames(style, "exit", views_label="PERF VIEWS:", **kwargs)
                self.assertEqual(enter[-1], static_strip)
                self.assertEqual(exit_[0], static_strip)
                self.assertNotEqual(enter[-1], self._animation_frames(style, "enter", **kwargs)[-1])


class BundledFontsTest(unittest.TestCase):
    """Every overlay style loads its faces from assets/fonts, so Windows and WSL draw the same text."""

    STYLE_FILES = ("style.json", "style_gen_acts.json", "style_shorts.json", "style_shorts_ranked.json")

    def test_every_style_font_resolves_to_a_bundled_file(self):
        fonts_dir = config.FONTS_DIR.resolve()
        for name in self.STYLE_FILES:
            style = overlay.load_style(config.TEMPLATES_DIR / name)
            for key in ("font_bold", "font_rank"):
                if key not in style:
                    continue
                with self.subTest(style=name, key=key):
                    resolved = Path(overlay._resolve_font_path(style[key])).resolve()
                    self.assertEqual(resolved.parent, fonts_dir)
                    self.assertTrue(resolved.is_file())
            self.assertEqual(Path(style["font_bold"]).name, "Pretendard-Bold.otf")

    def test_bundled_faces_load_the_same_from_any_working_folder(self):
        style = overlay.load_style(config.TEMPLATES_DIR / "style_shorts_ranked.json")
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            overlay._resolve_font_path.cache_clear()
            try:
                path = overlay._resolve_font_path(style["font_rank"])
            finally:
                os.chdir(cwd)
                overlay._resolve_font_path.cache_clear()
        self.assertEqual(Path(path), config.REPO_ROOT / "assets" / "fonts" / "BarlowCondensed-Black.ttf")

    def test_hangul_and_latin_draw_in_pretendard_without_fallback(self):
        style = overlay.load_style()
        font = overlay._font(style["font_bold"], 44)
        for text in ("사랑은 늘 도망가 (Love Always Runs Away)", "조영 (Cho Young) - 비가오고, 샤랄라 치마를 입고", "ROSÉ & Beyoncé"):
            with self.subTest(text=text):
                runs = overlay._split_font_runs(text, font)
                self.assertEqual(len(runs), 1)
                self.assertIs(runs[0][1], font)

    def test_rank_numerals_use_the_rank_face(self):
        style = overlay.load_style()
        self.assertEqual(Path(style["font_rank"]).name, "BarlowCondensed-Black.ttf")
        self.assertEqual(overlay._rank_font_path(style), style["font_rank"])
        fallback = {k: v for k, v in style.items() if k != "font_rank"}
        self.assertEqual(overlay._rank_font_path(fallback), style["font_bold"])
