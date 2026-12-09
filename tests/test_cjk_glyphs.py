import contextlib
import io
import unittest

import numpy as np
from PIL import Image, ImageDraw

from . import context
from render import overlay
from shared import config

_TEST_CONTEXT = context

_CJK_FACE_INSTALLED = overlay._fallback_font_for(overlay._font(str(config.BUNDLED_FONT_BOLD), 58), ord("神")) is not None


def _glyph_ink(font, ch: str) -> int:
    img = Image.new("RGBA", (140, 140), (0, 0, 0, 0))
    overlay._draw_text(ImageDraw.Draw(img), 10, 10, ch, font, (255, 255, 255, 255))
    return int((np.asarray(img)[:, :, 3] > 128).sum())


def _line_alpha(font, text: str) -> np.ndarray:
    img = Image.new("RGBA", (900, 120), (0, 0, 0, 0))
    overlay._draw_baseline(ImageDraw.Draw(img), 20, 88, text, font, (255, 255, 255, 255))
    return np.asarray(img)[:, :, 3]


def _bright_ink_pixels(img: Image.Image) -> int:
    rgba = np.asarray(img.convert("RGBA"))
    return int(((rgba[:, :, :3].max(axis=2) >= 180) & (rgba[:, :, 3] >= 180)).sum())


class CjkGlyphFallbackTest(unittest.TestCase):
    def setUp(self):
        self.font = overlay._font(str(config.BUNDLED_FONT_BOLD), 58)
        overlay._reported_missing_glyphs.clear()

    def test_hanja_missing_from_bundled_font_draws_ink_or_is_reported(self):
        text = "Coverage 神樂威"
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            inks = {ch: _glyph_ink(self.font, ch) for ch in "神樂威"}
            _line_alpha(self.font, text)
        for ch, ink in inks.items():
            with self.subTest(char=ch):
                self.assertTrue(
                    ink > 300 or ch in err.getvalue(),
                    f"{ch!r} drew {ink} ink pixels and no missing-glyph report",
                )

    def test_glyph_no_installed_font_covers_is_reported(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            _line_alpha(self.font, "Guard A\u0378B")
            for end in range(len("Guard A\u0378B extra words"), 7, -1):
                _line_alpha(self.font, "Guard A\u0378B extra words"[:end] + "\u2026")
        lines = [line for line in err.getvalue().splitlines() if "U+0378" in line]
        self.assertEqual(len(lines), 1, err.getvalue())

    @unittest.skipUnless(_CJK_FACE_INSTALLED, "no installed fallback face maps CJK ideographs")
    def test_hanja_draw_bold_ink_beside_primary_font_hangul_and_latin(self):
        for ch in "神樂威":
            with self.subTest(char=ch):
                self.assertGreater(_glyph_ink(self.font, ch), 300)

        runs = overlay._split_font_runs("God's Menu (神메뉴)", self.font)
        primary_text = "".join(t for t, f in runs if f is self.font)
        self.assertEqual(primary_text, "God's Menu (메뉴)")

        prefix = _line_alpha(self.font, "God's Menu (")
        full = _line_alpha(self.font, "God's Menu (神메뉴)")
        prefix_right = int(np.where(prefix.max(axis=0) > 0)[0].max())
        np.testing.assert_array_equal(full[:, : prefix_right + 1], prefix[:, : prefix_right + 1])

        hangul = _line_alpha(self.font, "메")
        hanja = _line_alpha(self.font, "神")
        h_rows = np.where(hangul.max(axis=1) > 128)[0]
        c_rows = np.where(hanja.max(axis=1) > 128)[0]
        self.assertLessEqual(abs(int(c_rows.max()) - int(h_rows.max())), 6)
        self.assertLessEqual(abs(int(c_rows.min()) - int(h_rows.min())), 6)

    @unittest.skipUnless(_CJK_FACE_INSTALLED, "no installed fallback face maps CJK ideographs")
    def test_shorts_ranked_overlay_draws_hanja_in_title(self):
        style = overlay.load_style(config.TEMPLATES_DIR / "style_shorts_ranked.json")
        style["font_bold"] = str(config.BUNDLED_FONT_BOLD)

        def render(title):
            return overlay.build_overlay_image(
                style, rank=1, title=title, artist="Stray Kids", peak=1,
                release_date="2020.06.17", months_on_chart=1, views=600_000_000,
                header_title="4TH GEN BOY GROUPS", header_date="DEC 2026",
            )

        extra_ink = _bright_ink_pixels(render("God's Menu (神메뉴)")) - _bright_ink_pixels(render("God's Menu (메뉴)"))
        self.assertGreater(extra_ink, 300)


if __name__ == "__main__":
    unittest.main()
