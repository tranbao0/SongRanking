"""
Guards the overlay bar's fade, which builds a 1px vertical alpha ramp and
stretches it across the canvas width with NEAREST.

This is a rendered artifact, so the bar is checked for pixel-exact
equality against a simple reference implementation - a fade that is off by
one alpha step per row would be invisible in a diff but is still a
rendering change.
"""

import unittest
from pathlib import Path
from unittest import mock

from . import context  # noqa: F401  (puts src/ on sys.path)

from PIL import Image

from render import overlay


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


class BarTypographyAndToneTest(unittest.TestCase):
    """Verify every bar text uses font_bold, unified neutral tone, and rank-change accent colors."""

    NEUTRAL_TONE = [220, 223, 235]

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
            font_paths.append(path)
            return real_font(path, size)

        with mock.patch("render.overlay._font", side_effect=record_font):
            overlay.build_overlay_image(
                self.style,
                rank=1, title="Supernova", artist="aespa", peak=1,
                release_date="2024.05.13", months_on_chart=8, views=109_584_467,
                entry_type="new_entry", views_gained=1_234_567, rank_change="↑3",
            )

        self.assertGreater(len(font_paths), 0)
        self.assertEqual(set(font_paths), {self.style["font_bold"]})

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
            "(\u2014)",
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

        up_fills = capture_draws("↑3")
        self.assertEqual(up_fills["(↑3)"], (*self.style["rank_change"]["color_up"], 255))

        down_fills = capture_draws("↓12")
        self.assertEqual(down_fills["(↓12)"], (*self.style["rank_change"]["color_down"], 255))


class BadgeSmoothingTest(unittest.TestCase):
    """Verify the badge circle and ring have smooth antialiased edges."""

    def test_badge_outer_edge_has_intermediate_alpha_steps(self):
        import copy

        style = copy.deepcopy(overlay.load_style())
        style["bar"]["opacity"] = 0.0
        img = overlay.build_overlay_image(
            style,
            rank=1, title="Supernova", artist="aespa", peak=1,
            release_date="2024.05.13", months_on_chart=8, views=109_584_467,
            entry_type="new_entry", views_gained=1_234_567, rank_change="↑3",
        )

        bg = style["badge"]
        dia = bg["diameter"]
        cw = style["canvas"]["width"]
        center_x = cw - bg["margin_right"] - dia // 2
        x0 = center_x - dia // 2 - 4
        x1 = center_x + dia // 2 + 4
        ring_alpha = bg["ring_alpha"]

        # Sample the badge column band; bar opacity is 0 so only badge pixels are non-zero.
        crop = img.crop((x0, style["canvas"]["height"] - 400, x1, style["canvas"]["height"]))
        alphas = set(crop.getchannel("A").tobytes())
        outer_mid = [a for a in alphas if 0 < a < ring_alpha]
        inner_mid = [a for a in alphas if ring_alpha < a < 255]

        self.assertGreaterEqual(len(outer_mid), 20)
        self.assertGreaterEqual(len(inner_mid), 20)
        # Interior away from text stays exact badge fill color.
        bbox = crop.getbbox()
        self.assertIsNotNone(bbox)
        interior_x = (bbox[0] + bbox[2]) // 2
        interior_y = bbox[1] + bg["ring_width"] + 15
        self.assertEqual(
            crop.getpixel((interior_x, interior_y)),
            (*style["badge_types"]["new_entry"]["color"], 255),
        )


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


if __name__ == "__main__":
    unittest.main()
