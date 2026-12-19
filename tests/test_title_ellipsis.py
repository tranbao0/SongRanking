"""
Every text fitter that ends a line with an ellipsis cuts at a word boundary,
drops trailing spaces and punctuation before the ellipsis, and still fits
unspaced CJK text and single over-long words by character.
"""

import unicodedata
import unittest
from unittest import mock

from . import context

from PIL import Image, ImageDraw

from render import bookends, overlay, thumbnail

AKMU_TITLE = "How can I love the heartbreak, you're the one I love"
KDA_TITLE = "POP/STARS (ft. Madison Beer, (G)I-DLE, Jaira Burns)"
LATIN_TITLES = (AKMU_TITLE, KDA_TITLE)
CUT_TAIL_CATEGORIES = {"Po", "Pd", "Ps", "Pi", "Pc"}


def _open_brackets(text):
    """How many brackets `text` leaves open."""
    depth = 0
    for ch in text:
        if ch in "([（":
            depth += 1
        elif ch in ")]）" and depth:
            depth -= 1
    return depth


def _draw():
    return ImageDraw.Draw(Image.new("RGBA", (8, 8)))


class WordBoundaryEllipsisTest(unittest.TestCase):
    STYLE_PATH = context._SRC.parent / "assets" / "templates" / "style_gen_acts.json"

    def assert_clean_cut(self, original, shown, ellipsis="…"):
        if shown == original:
            return
        self.assertTrue(shown.endswith(ellipsis), shown)
        kept = shown[: -len(ellipsis)]
        if not kept:
            return
        self.assertTrue(original.startswith(kept), (original, shown))
        if not kept.startswith(("(", "[")):
            self.assertEqual(_open_brackets(kept), 0, f"open bracket left before the ellipsis: {shown!r}")
        last = kept[-1]
        self.assertFalse(last.isspace() or unicodedata.category(last) in CUT_TAIL_CATEGORIES, shown)
        if original[len(kept)].isalnum() and original[len(kept) - 1].isalnum():
            # A cut inside a word is allowed only when not even the first word fits.
            self.assertNotIn(" ", kept, f"mid-word cut: {shown!r}")

    def widths(self, measure, text, ellipsis="…"):
        """Widths from the narrowest that holds one character plus the ellipsis up to the full text."""
        return range(int(measure(text[0] + ellipsis)) + 1, int(measure(text)) + 1, 5)

    def test_line_text_fit_cuts_long_titles_on_word_boundaries(self):
        draw = _draw()
        fb = overlay.load_style()["font_bold"]
        font = overlay._font(fb, 20)
        for title in LATIN_TITLES:
            for w in self.widths(lambda s: overlay._text_w(draw, font, s), title):
                with self.subTest(title=title, width=w):
                    got_font, shown = overlay._fit_line_text(draw, fb, title, w, 20, 20)
                    self.assert_clean_cut(title, shown)
                    self.assertLessEqual(overlay._text_w(draw, got_font, shown), w)

    def test_title_with_artist_fit_cuts_on_word_boundaries_and_strips_punctuation(self):
        draw = _draw()
        fb = overlay.load_style()["font_bold"]
        seen = set()
        for title, artist in ((AKMU_TITLE, "AKMU"), (KDA_TITLE, "K/DA")):
            tf, af = overlay._font(fb, 24), overlay._font(fb, 18)

            def extent(t, a=artist):
                return (overlay._baseline_advance(draw, tf, t) + overlay._baseline_advance(draw, af, "  by ")
                        + overlay._baseline_right_extent(draw, af, a))

            for w in self.widths(extent, title):
                with self.subTest(title=title, width=w):
                    tf_out, af_out, shown, sep, art = overlay._fit_title_with_artist(
                        draw, fb, title, artist, "  by ", w, 24, 24, 18, 18)
                    self.assert_clean_cut(title, shown)
                    # A credit too wide to leave any title is cut instead.
                    self.assertLessEqual(extent(shown, art), w)
                    seen.add(shown)
        self.assertIn("How can I love the heartbreak…", seen)
        # A cut inside the featured credit falls back to before its open bracket.
        self.assertIn("POP/STARS…", seen)
        self.assertFalse([s for s in seen if "(ft" in s], seen)

    def test_cjk_and_single_overlong_word_still_fit_by_character(self):
        draw = _draw()
        fb = overlay.load_style()["font_bold"]
        font = overlay._font(fb, 20)
        cases = (
            "残酷な天使のテーゼ魂のルフラン残酷な天使のテーゼ魂のルフラン",
            "너의의미너의의미너의의미너의의미너의의미너의의미",
            "A" * 200,
        )
        for text in cases:
            with self.subTest(text=text[:12]):
                _, shown = overlay._fit_line_text(draw, fb, text, 200, 20, 20)
                self.assertTrue(shown.endswith("…"))
                self.assertGreater(len(shown), 3)
                self.assertTrue(text.startswith(shown[:-1]))
                self.assertLessEqual(overlay._text_w(draw, font, shown), 200)

    def test_unspaced_cjk_run_after_a_word_keeps_part_of_the_run(self):
        draw = _draw()
        fb = overlay.load_style()["font_bold"]
        text = "Love 残酷な天使のテーゼ魂のルフラン残酷な天使のテーゼ"
        _, shown = overlay._fit_line_text(draw, fb, text, 220, 20, 20)
        self.assertTrue(shown.endswith("…"))
        self.assertTrue(text.startswith(shown[:-1]))
        self.assertGreater(len(shown[:-1]), len("Love "))

    def test_landscape_song_row_cuts_title_on_word_boundary(self):
        style = overlay.load_style()
        title = AKMU_TITLE + ", and the special extended remastered concert edition of it"
        drawn = []
        real = overlay._draw_baseline

        def record(draw, x, y, text, *args, **kwargs):
            drawn.append(text)
            return real(draw, x, y, text, *args, **kwargs)

        with mock.patch.object(overlay, "_draw_baseline", record):
            overlay._build_bar_layers(
                style, rank=7, title=title, artist="AKMU", peak=1, release_date="2019.09.25",
                months_on_chart=3, views=182_900_000, views_gained=None, rank_change="", ranked=True,
            )
        shown = [t for t in drawn if t.startswith("How can")]
        self.assertTrue(shown and shown[0].endswith("…"), drawn)
        self.assert_clean_cut(title, shown[0])

    def test_act_bar_featured_title_cuts_on_word_boundary(self):
        style = overlay.load_style(self.STYLE_PATH)
        long_song = "I AM (Special Extended Concert Broadcast Remix Edition With Very Long Subtitle For Truncation)"
        act = {"name": "IVE", "featured_title": long_song, "debut_year": 2021, "songs": 64}
        drawn = []
        real = overlay._draw_baseline

        def record(draw, x, y, text, *args, **kwargs):
            drawn.append(text)
            return real(draw, x, y, text, *args, **kwargs)

        with mock.patch.object(overlay, "_draw_baseline", record):
            overlay._build_bar_layers(
                style, rank=1, title=long_song, artist="IVE", peak=1, release_date="",
                months_on_chart=1, views=12_345_678_901, views_gained=98_765_432,
                rank_change="", ranked=True, act=act,
            )
        feat = [t for t in drawn if t.startswith('"I AM')]
        self.assertTrue(feat and feat[0].endswith('…"'), drawn)
        self.assert_clean_cut(long_song, feat[0][1:-1])

    def test_thumbnail_and_bookend_fitters_cut_on_word_boundaries(self):
        draw = _draw()
        for fitter in (thumbnail._fit_text, bookends._fit_text):
            font = thumbnail._load_font(30)
            for title in LATIN_TITLES:
                for w in self.widths(lambda s: thumbnail._ink_width(draw, font, s), title, "..."):
                    with self.subTest(fitter=fitter.__module__, title=title, width=w):
                        got_font, shown, _ = fitter(draw, title, w, 30, 30)
                        self.assert_clean_cut(title, shown, "...")
                        self.assertLessEqual(thumbnail._ink_width(draw, got_font, shown), w)


if __name__ == "__main__":
    unittest.main()


class BracketSafeEllipsisTest(unittest.TestCase):
    """A cut never ends inside a parenthetical, so no open bracket sits before the ellipsis."""

    TITLES = (
        "Everyday Christmas (매일 크리스마스)",
        "Miracles in December (12월의 기적)",
        KDA_TITLE,
        "Love wins all (Remastered Edition) [Live]",
    )

    def test_every_cut_closes_or_drops_its_brackets(self):
        for ellipsis in ("…", "..."):
            for title in self.TITLES:
                for limit in range(2, len(title) + 1):
                    with self.subTest(title=title, limit=limit, ellipsis=ellipsis):
                        shown = overlay.ellipsize_to_fit(title, lambda s: len(s) <= limit, ellipsis)
                        self.assertLessEqual(len(shown), max(limit, len(ellipsis)))
                        kept = shown[: -len(ellipsis)] if shown.endswith(ellipsis) else shown
                        self.assertTrue(title.startswith(kept), shown)
                        self.assertEqual(_open_brackets(kept), 0, shown)

    def test_cut_inside_a_parenthetical_lands_before_it(self):
        fits = lambda s: len(s) <= len("Everyday Christmas (매일…")
        self.assertEqual(overlay.ellipsize_to_fit("Everyday Christmas (매일 크리스마스)", fits), "Everyday Christmas…")
        # A closed parenthetical before the cut stays.
        fits = lambda s: len(s) <= len("Love wins all (Remastered Edition) [Li…")
        self.assertEqual(
            overlay.ellipsize_to_fit("Love wins all (Remastered Edition) [Live]", fits),
            "Love wins all (Remastered Edition)…",
        )

    def test_a_title_that_opens_with_a_bracket_still_keeps_some_text(self):
        shown = overlay.ellipsize_to_fit("(Untitled, 2014) Remix", lambda s: len(s) <= 6)
        self.assertNotEqual(shown, "…")
        self.assertTrue(shown.startswith("("), shown)
