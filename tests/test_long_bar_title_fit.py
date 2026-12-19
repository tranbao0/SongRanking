"""
The 16:9 lower bar shrinks a long `title by ARTIST` row before it drops a
trailing subtitle, and cuts the title only as a last resort, while rows that
already fit keep their nominal sizes and every row keeps its baseline.
Artist names drop a repeated Hangul, kana or Han name in brackets.
"""

import copy
import unittest
from unittest import mock

from . import context

from PIL import Image, ImageDraw

from render import overlay
from shared.text_norm import format_act_display_name

# Rows #33 and #45 of the Christmas Top 50 (2026-12-19), cut in the first render.
WENDY_TITLE = "Have Yourself A Merry Little Christmas"
WENDY_ARTIST = "WENDY X Moon Jung Jae X Nile Lee"
JSH_TITLE = "My Christmas Wish (십이월 이십오일의 고백)"
JSH_ARTIST = "Jung Seung Hwan (정승환)"


def _draw():
    return ImageDraw.Draw(Image.new("RGBA", (8, 8)))


def _row1_extent(draw, title_font, artist_font, title, sep, artist):
    return (overlay._baseline_advance(draw, title_font, title)
            + overlay._baseline_advance(draw, artist_font, sep)
            + overlay._baseline_right_extent(draw, artist_font, artist))


class TitleArtistCascadeTest(unittest.TestCase):
    def setUp(self):
        self.draw = _draw()
        self.style = overlay.load_style()
        self.fb = self.style["font_bold"]
        self.sep = self.style["title"]["separator"]

    def _full_width(self, title, artist, size=58, artist_size=36):
        return _row1_extent(self.draw, overlay._font(self.fb, size), overlay._font(self.fb, artist_size),
                            title, self.sep, format_act_display_name(artist))

    def _fit(self, title, artist, max_w, **kw):
        return overlay._fit_title_with_artist(
            self.draw, self.fb, title, artist, self.sep, max_w, 58, 44, 36, 28, drop_subtitles=True, **kw)

    def test_slightly_long_rows_shrink_and_stay_whole(self):
        # The first render ran 4.3% (#33) and 2.4% (#45) past the row.
        for title, artist, over in ((WENDY_TITLE, WENDY_ARTIST, 1.043), (JSH_TITLE, JSH_ARTIST, 1.024)):
            with self.subTest(title=title):
                max_w = self._full_width(title, artist) / over
                tf, af, shown, sep, art = self._fit(title, artist, max_w)
                self.assertEqual(shown, title)
                self.assertNotIn("…", shown)
                self.assertLess(tf.size, 58)
                self.assertGreaterEqual(tf.size, 44)
                self.assertGreaterEqual(af.size, 28)
                self.assertLessEqual(_row1_extent(self.draw, tf, af, shown, sep, art), max_w)

    def test_subtitle_drops_before_any_cut(self):
        max_w = self._full_width("My Christmas Wish", JSH_ARTIST, 44, 28) + 2
        tf, af, shown, sep, art = self._fit(JSH_TITLE, JSH_ARTIST, max_w)
        self.assertEqual(shown, "My Christmas Wish")
        self.assertLessEqual(_row1_extent(self.draw, tf, af, shown, sep, art), max_w)

    def test_last_resort_cut_keeps_brackets_balanced(self):
        max_w = self._full_width("My Christmas", JSH_ARTIST, 44, 28)
        tf, af, shown, _, _ = self._fit(JSH_TITLE, JSH_ARTIST, max_w)
        self.assertTrue(shown.endswith("…"), shown)
        self.assertNotIn("(", shown)
        self.assertEqual((tf.size, af.size), (44, 28))

    def test_shorts_bars_keep_their_old_cut_without_the_option(self):
        max_w = self._full_width("My Christmas Wish", JSH_ARTIST, 44, 28) + 2
        _, _, shown, _, _ = overlay._fit_title_with_artist(
            self.draw, self.fb, JSH_TITLE, JSH_ARTIST, self.sep, max_w, 58, 44, 36, 28)
        self.assertTrue(shown.endswith("…"), shown)


class LandscapeRowOneTest(unittest.TestCase):
    def _row1(self, title, artist, style=None):
        style = style or overlay.load_style()
        drawn = []
        real = overlay._draw_baseline

        def record(draw, x, y, text, font, *args, **kwargs):
            drawn.append((text, font.size, y))
            return real(draw, x, y, text, font, *args, **kwargs)

        with mock.patch.object(overlay, "_draw_baseline", record):
            overlay._build_bar_layers(
                style, rank=33, title=title, artist=artist, peak=33, release_date="2016.12.23",
                months_on_chart=1, views=2_610_896, views_gained=None, rank_change="", ranked=True,
            )
        sep = style["title"]["separator"]
        # Row 1 is drawn twice (shadow, then text) as title, separator, artist.
        i = next(n for n, d in enumerate(drawn) if d[0] == sep)
        return drawn[i - 1], drawn[i], drawn[i + 1]

    def _tight_style(self, title, artist, over):
        """The landscape style with its row `over` times too narrow for `title by artist`."""
        style = copy.deepcopy(overlay.load_style())
        t = style["title"]
        need = _row1_extent(_draw(), overlay._font(style["font_bold"], t["fontsize"]),
                            overlay._font(style["font_bold"], t["artist_fontsize"]),
                            title, t["separator"], format_act_display_name(artist))
        captured = {}
        real = overlay._fit_title_with_artist

        def spy(*args, **kwargs):
            captured["max_w"] = args[5]
            return real(*args, **kwargs)

        with mock.patch.object(overlay, "_fit_title_with_artist", spy):
            self._row1(title * 3, artist, style)
        vs = style.setdefault("view_sources", {})
        vs["badge_clearance"] = int(vs.get("badge_clearance", 36)) + int(captured["max_w"] - need / over)
        return style

    def test_christmas_rows_shrink_whole_with_a_steady_baseline(self):
        nominal = self._row1("Snow Candy (눈사탕)", "Starship Planet")
        for title, artist, over in ((WENDY_TITLE, WENDY_ARTIST, 1.043), (JSH_TITLE, JSH_ARTIST, 1.024)):
            with self.subTest(title=title):
                style = self._tight_style(title, artist, over)
                (shown, t_size, y), (_, a_size, _), (art, _, _) = self._row1(title, artist, style)
                self.assertEqual(shown, title)
                self.assertTrue(44 <= t_size < 58, t_size)
                self.assertGreaterEqual(a_size, 28)
                self.assertNotIn("(", art)
                self.assertEqual(y, nominal[0][2])

    def test_rows_that_fit_keep_nominal_sizes(self):
        (shown, t_size, _), (_, a_size, _), _ = self._row1("Snow Candy (눈사탕)", "Starship Planet")
        self.assertEqual((shown, t_size, a_size), ("Snow Candy (눈사탕)", 58, 36))


class ArtistNativeDuplicateTest(unittest.TestCase):
    def test_bracketed_native_duplicates_drop(self):
        cases = (
            (JSH_ARTIST, "JUNG SEUNG HWAN"),
            ("BTS (방탄소년단)", "BTS"),
            ("BEGRITZ(비그릿츠)", "BEGRITZ"),
            ("Donghyun (동현) (KickFlip)", "DONGHYUN (KICKFLIP)"),
            ("SUNGTAE(POSTMEN)(성태(포스트맨))", "SUNGTAE(POSTMEN)"),
            ("gitae (순순희 (기태)), Baek Yeseul (백예슬)", "GITAE, BAEK YESEUL"),
        )
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(format_act_display_name(raw), expected)

    def test_meaningful_brackets_stay(self):
        cases = (
            ("(G)I-DLE", "(G)I-DLE"),
            ("f(x)", "F(X)"),
            ("YongHoon (ONEWE)", "YONGHOON (ONEWE)"),
            ("김나영 (Kim Na Young)", "김나영 (KIM NA YOUNG)"),
            ("Artist (2)", "ARTIST (2)"),
            (WENDY_ARTIST, "WENDY X MOON JUNG JAE X NILE LEE"),
        )
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(format_act_display_name(raw), expected)


if __name__ == "__main__":
    unittest.main()
