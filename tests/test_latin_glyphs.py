import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import context
from render import bookends, overlay, thumbnail, zero_release_short
from shared import config

_TEST_CONTEXT = context


def _latin1_and_ext_a_codepoints() -> list[int]:
    latin1 = [cp for cp in range(0x00A1, 0x0100) if cp != 0x00AD]
    latin_ext_a = list(range(0x0100, 0x0180))
    return latin1 + latin_ext_a


def _bright_ink_pixels(img: Image.Image) -> int:
    rgba = np.asarray(img.convert("RGBA"))
    rgb_max = rgba[:, :, :3].max(axis=2)
    alpha = rgba[:, :, 3]
    return int(((rgb_max >= 180) & (alpha >= 180)).sum())


def _render_word_mask(font, text: str, width: int = 500, height: int = 120) -> np.ndarray:
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    overlay._draw_baseline(draw, 20, 88, text, font, (255, 255, 255, 255))
    return np.asarray(img)[:, :, 3]


def _single_glyph_ink(font, ch: str) -> int:
    img = Image.new("RGBA", (120, 120), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    overlay._draw_text(draw, 10, 10, ch, font, (255, 255, 255, 255))
    return int((np.asarray(img)[:, :, 3] > 0).sum())


class LatinAccentGlyphRenderingTest(unittest.TestCase):
    def setUp(self):
        self.linux_font_path = str(config.BUNDLED_FONT_BOLD)
        self.landscape_style = overlay.load_style()
        self.landscape_style["font_bold"] = self.linux_font_path
        self.shorts_style = overlay.load_style(config.TEMPLATES_DIR / "style_shorts.json")
        self.shorts_style["font_bold"] = self.linux_font_path

    def test_rose_and_deja_vu_accents_render_distinct_ink_on_linux_fallback_font(self):
        font = overlay._font(self.linux_font_path, 58)

        for accented, stripped, plain in (
            ("ROSÉ", "ROS", "ROSE"),
            ("Déjà Vu", "Dj Vu", "Deja Vu"),
        ):
            with self.subTest(text=accented):
                accented_alpha = _render_word_mask(font, accented)
                stripped_alpha = _render_word_mask(font, stripped)
                plain_alpha = _render_word_mask(font, plain)

                extra_ink = int((accented_alpha > 128).sum()) - int((stripped_alpha > 128).sum())
                self.assertGreater(
                    extra_ink,
                    250,
                    f"{accented!r} produced only {extra_ink} extra ink pixels over {stripped!r}",
                )
                self.assertGreater(
                    int((accented_alpha != plain_alpha).sum()),
                    20,
                    f"{accented!r} did not preserve diacritic ink distinct from {plain!r}",
                )

        for ch in ("É", "é", "à"):
            with self.subTest(char=ch):
                ink = _single_glyph_ink(font, ch)
                self.assertGreater(ink, 100, f"Glyph {ch!r} produced only {ink} ink pixels")

    def test_rose_baseline_and_bold_weight_match_adjacent_ascii(self):
        font = overlay._font(self.linux_font_path, 58)

        ros_alpha = _render_word_mask(font, "ROS")
        rose_accent_alpha = _render_word_mask(font, "ROSÉ")
        e_plain_alpha = _render_word_mask(font, "E")
        e_accent_alpha = _render_word_mask(font, "É")

        ros_ys = np.where(ros_alpha > 128)[0]
        rose_diff = (rose_accent_alpha > 128) & ~(ros_alpha > 128)
        accent_ys = np.where(rose_diff)[0]
        self.assertGreater(accent_ys.size, 100, "É glyph in ROSÉ has no ink")

        ros_baseline_bottom = int(ros_ys.max())
        accent_baseline_bottom = int(accent_ys.max())
        self.assertLessEqual(
            abs(accent_baseline_bottom - ros_baseline_bottom),
            2,
            f"É baseline bottom ({accent_baseline_bottom}) drifted from ROS ({ros_baseline_bottom})",
        )

        # Diacritic sits above cap top of plain E.
        e_top = int(np.where(e_plain_alpha > 128)[0].min())
        accent_top = int(accent_ys.min())
        self.assertLess(accent_top, e_top - 4, "Acute accent on É did not extend above cap height")

        # Bold stroke density stays comparable to primary font E.
        e_ink = int((e_plain_alpha > 128).sum())
        accent_ink = int((e_accent_alpha > 128).sum())
        ratio = accent_ink / max(e_ink, 1)
        self.assertGreaterEqual(ratio, 0.85, f"É ink too thin relative to E ({accent_ink}/{e_ink})")
        self.assertLessEqual(ratio, 1.85, f"É ink too heavy relative to E ({accent_ink}/{e_ink})")

    def test_landscape_overlay_renders_accented_title_and_artist(self):
        accented = overlay.build_overlay_image(
            self.landscape_style,
            rank=1,
            title="Déjà Vu",
            artist="ROSÉ",
            peak=1,
            release_date="2024.12.06",
            months_on_chart=3,
            views=123_456_789,
            include_badge=False,
        )
        stripped = overlay.build_overlay_image(
            self.landscape_style,
            rank=1,
            title="Dj Vu",
            artist="ROS",
            peak=1,
            release_date="2024.12.06",
            months_on_chart=3,
            views=123_456_789,
            include_badge=False,
        )
        extra_ink = _bright_ink_pixels(accented) - _bright_ink_pixels(stripped)
        self.assertGreater(
            extra_ink,
            500,
            f"Landscape overlay accented ink delta too low: {extra_ink}",
        )

    def test_shorts_overlay_renders_accented_title_and_artist(self):
        accented = overlay.build_overlay_image(
            self.shorts_style,
            rank=1,
            title="Déjà Vu",
            artist="ROSÉ",
            peak=1,
            release_date="2024.12.06",
            months_on_chart=1,
            views=50_000,
            ranked=False,
            item_index=1,
            total_items=3,
            header_title="NEW K-POP TODAY",
            header_date="DEC 6",
        )
        stripped = overlay.build_overlay_image(
            self.shorts_style,
            rank=1,
            title="Dj Vu",
            artist="ROS",
            peak=1,
            release_date="2024.12.06",
            months_on_chart=1,
            views=50_000,
            ranked=False,
            item_index=1,
            total_items=3,
            header_title="NEW K-POP TODAY",
            header_date="DEC 6",
        )
        extra_ink = _bright_ink_pixels(accented) - _bright_ink_pixels(stripped)
        self.assertGreater(
            extra_ink,
            500,
            f"Shorts overlay accented ink delta too low: {extra_ink}",
        )

    def test_zero_release_short_bar_renders_accented_text(self):
        accented = zero_release_short.build_zero_release_bar_layers(
            self.shorts_style,
            bar_title="ROSÉ - Déjà Vu",
            bar_subtitle="Café Special",
            bar_meta="0 OFFICIAL RELEASES",
        )["content_plane"]
        stripped = zero_release_short.build_zero_release_bar_layers(
            self.shorts_style,
            bar_title="ROS - Dj Vu",
            bar_subtitle="Caf Special",
            bar_meta="0 OFFICIAL RELEASES",
        )["content_plane"]
        extra_ink = _bright_ink_pixels(accented) - _bright_ink_pixels(stripped)
        self.assertGreater(
            extra_ink,
            500,
            f"Zero-release Short bar accented ink delta too low: {extra_ink}",
        )

    def test_thumbnail_renders_accented_copy(self):
        hero = Image.new("RGB", (1280, 720), (30, 40, 70))
        accented_copy = thumbnail.ThumbnailCopy(
            kicker="CAFÉ CHART",
            title_lines=("ROSÉ", "DÉJÀ", "SONGS"),
            date_label="DEC 6",
            subtitle="10 RÉLEASES",
        )
        stripped_copy = thumbnail.ThumbnailCopy(
            kicker="CAF CHART",
            title_lines=("ROS", "DJ", "SONGS"),
            date_label="DEC 6",
            subtitle="10 RLEASES",
        )
        accented_img, _ = thumbnail.render_thumbnail_image(
            accented_copy, hero, font_path=self.linux_font_path,
        )
        stripped_img, _ = thumbnail.render_thumbnail_image(
            stripped_copy, hero, font_path=self.linux_font_path,
        )
        extra_ink = _bright_ink_pixels(accented_img) - _bright_ink_pixels(stripped_img)
        self.assertGreater(
            extra_ink,
            1000,
            f"Thumbnail accented ink delta too low: {extra_ink}",
        )

    def test_bookends_intro_and_outro_render_accented_copy(self):
        accented_copy = thumbnail.ThumbnailCopy(
            kicker="CAFÉ CHART",
            title_lines=("ROSÉ", "DÉJÀ", "SONGS"),
            date_label="DEC 6",
            subtitle="10 RÉLEASES",
        )
        stripped_copy = thumbnail.ThumbnailCopy(
            kicker="CAF CHART",
            title_lines=("ROS", "DJ", "SONGS"),
            date_label="DEC 6",
            subtitle="10 RLEASES",
        )
        acc_intro = bookends.build_intro_layers(
            accented_copy, cw=640, ch=360, font_path=self.linux_font_path,
        )["hold_patch"]
        str_intro = bookends.build_intro_layers(
            stripped_copy, cw=640, ch=360, font_path=self.linux_font_path,
        )["hold_patch"]
        intro_delta = _bright_ink_pixels(acc_intro) - _bright_ink_pixels(str_intro)
        self.assertGreater(
            intro_delta,
            250,
            f"Bookends intro accented ink delta too low: {intro_delta}",
        )

        acc_outro = bookends.build_outro_layers(
            cw=1280,
            ch=720,
            channel_name="ROSÉ RANKINGS",
            right_label="DÉJÀ VU",
            subscribe_label="CAFÉ",
            font_path=self.linux_font_path,
        )["hold_base"]
        str_outro = bookends.build_outro_layers(
            cw=1280,
            ch=720,
            channel_name="ROS RANKINGS",
            right_label="DJ VU",
            subscribe_label="CAF",
            font_path=self.linux_font_path,
        )["hold_base"]
        outro_delta = _bright_ink_pixels(acc_outro) - _bright_ink_pixels(str_outro)
        self.assertGreater(
            outro_delta,
            150,
            f"Bookends outro accented ink delta too low: {outro_delta}",
        )

    def test_all_chart_fonts_cover_latin1_supplement_and_latin_extended_a(self):
        style_landscape = overlay.load_style()
        style_shorts = overlay.load_style(config.TEMPLATES_DIR / "style_shorts.json")
        configured_fonts = {
            style_landscape["font_bold"],
            style_shorts["font_bold"],
            bookends.DEFAULT_FONT_PATH,
            thumbnail.DEFAULT_FONT_PATH,
            str(config.BUNDLED_FONT_BOLD),
        }
        wsl_malgun = Path("/mnt/c/Windows/Fonts/malgunbd.ttf")
        if wsl_malgun.is_file():
            configured_fonts.add(str(wsl_malgun))

        codepoints = _latin1_and_ext_a_codepoints()
        for configured in sorted(configured_fonts):
            font = overlay._font(configured, 32)
            missing = []
            for cp in codepoints:
                ch = chr(cp)
                if _single_glyph_ink(font, ch) == 0:
                    missing.append(f"U+{cp:04X} ({ch})")
            self.assertEqual(
                missing,
                [],
                f"Font {configured!r} missing {len(missing)} Latin-1/Extended-A glyphs: {missing[:10]}",
            )

    def test_ascii_and_hangul_render_pixel_identical_to_direct_primary_font(self):
        font = overlay._font(self.linux_font_path, 44)
        for text in ("Supernova", "BABYMONSTER", "설탕 허니 아이스티", "109,584,467 (+1,234,567)"):
            with self.subTest(text=text):
                direct = Image.new("RGBA", (700, 100), (0, 0, 0, 0))
                d_direct = ImageDraw.Draw(direct)
                l, t, _, _ = d_direct.textbbox((0, 0), text, font=font)
                d_direct.text((20 - l, 20 - t), text, font=font, fill=(255, 255, 255, 255))

                via_helper = Image.new("RGBA", (700, 100), (0, 0, 0, 0))
                overlay._draw_text(
                    ImageDraw.Draw(via_helper), 20, 20, text, font, (255, 255, 255, 255),
                )
                self.assertEqual(via_helper.tobytes(), direct.tobytes())

                direct_bl = Image.new("RGBA", (700, 100), (0, 0, 0, 0))
                ImageDraw.Draw(direct_bl).text(
                    (20, 70), text, font=font, fill=(255, 255, 255, 255), anchor="ls",
                )
                via_bl = Image.new("RGBA", (700, 100), (0, 0, 0, 0))
                overlay._draw_baseline(
                    ImageDraw.Draw(via_bl), 20, 70, text, font, (255, 255, 255, 255),
                )
                self.assertEqual(via_bl.tobytes(), direct_bl.tobytes())


if __name__ == "__main__":
    unittest.main()
