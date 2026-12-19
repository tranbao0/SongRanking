"""
A long artist credit never pushes the song title out of a row: the credit
drops repeated names in brackets and folds trailing names into "+N" (or an
ellipsis) before the title is cut, in the Shorts rank ladder, the Shorts bar
and the 16:9 bar. Rows that already fit are drawn as before.
"""

import copy
import unittest
from unittest import mock

from . import context

from PIL import Image, ImageDraw

from render import overlay
from shared import config
from shared.text_norm import format_act_display_name

# Row #1 of the 2023 Top 10 Short (2026-12-19): the ladder showed only the credit.
GIRLS_TITLE = "One Of The Girls"
GIRLS_ARTIST = "The Weeknd, JENNIE, Lily-Rose Depp"


def _draw():
    return ImageDraw.Draw(Image.new("RGBA", (8, 8)))


def _chars(limit):
    """A row measure that counts characters, so the cases do not depend on a font."""
    return lambda credit, title: len(credit) + 3 + len(title) <= limit


class CreditNamesTest(unittest.TestCase):
    def test_splits_at_spaced_separators(self):
        names = overlay._credit_names
        self.assertEqual(names(GIRLS_ARTIST), [("The Weeknd", ", "), ("JENNIE", ", "), ("Lily-Rose Depp", "")])
        self.assertEqual(names("LE SSERAFIM x ILLIT x KATSEYE"),
                         [("LE SSERAFIM", " x "), ("ILLIT", " x "), ("KATSEYE", "")])
        self.assertEqual(names("WENDY X MOON JUNG JAE"), [("WENDY", " X "), ("MOON JUNG JAE", "")])
        self.assertEqual(names("ROSÉ & Bruno Mars"), [("ROSÉ", " & "), ("Bruno Mars", "")])

    def test_one_act_stays_whole(self):
        for credit in ("HUNTR/X", "SUPER JUNIOR-D&E", "K/DA", "(G)I-DLE", "Tomorrow X Together",
                       "TOMORROW X TOGETHER", "Choi Chunghyeon (최충현 (화곡동 청개구리))"):
            with self.subTest(credit=credit):
                self.assertEqual(overlay._credit_names(credit), [(credit, "")])

    def test_a_one_act_name_inside_a_longer_credit_stays_whole(self):
        self.assertEqual(overlay._credit_names("Tomorrow X Together, Anitta"),
                         [("Tomorrow X Together", ", "), ("Anitta", "")])
        self.assertEqual(overlay._credit_names("TOMORROW X TOGETHER & Jonas Brothers"),
                         [("TOMORROW X TOGETHER", " & "), ("Jonas Brothers", "")])

    def test_never_splits_inside_brackets(self):
        self.assertEqual(overlay._credit_names("gitae (순순희, 기태), Baek Yeseul"),
                         [("gitae (순순희, 기태)", ", "), ("Baek Yeseul", "")])
        self.assertEqual(overlay._credit_names("SANTOS BRAVOS x &TEAM"),
                         [("SANTOS BRAVOS", " x "), ("&TEAM", "")])


class CreditBesideTitleTest(unittest.TestCase):
    def fit(self, credit, title, limit):
        return overlay._fit_credit_beside_title(credit, title, _chars(limit))

    def test_trailing_names_fold_into_a_count_first(self):
        self.assertEqual(self.fit(GIRLS_ARTIST, GIRLS_TITLE, 40), ("The Weeknd, JENNIE +1", GIRLS_TITLE))
        self.assertEqual(self.fit(GIRLS_ARTIST, GIRLS_TITLE, 32), ("The Weeknd +2", GIRLS_TITLE))

    def test_an_ellipsis_keeps_a_name_when_the_count_is_too_wide(self):
        # "The Weeknd, JENNIE +1" is one character too wide; JENNIE stays.
        self.assertEqual(self.fit(GIRLS_ARTIST, GIRLS_TITLE, 39), ("The Weeknd, JENNIE…", GIRLS_TITLE))

    def test_bracketed_repeats_drop_before_any_name(self):
        self.assertEqual(self.fit("Kim Ji Woong (김지웅) (ZEROBASEONE)", "NOISE", 28),
                         ("Kim Ji Woong (김지웅)", "NOISE"))
        self.assertEqual(self.fit("Kim Ji Woong (김지웅) (ZEROBASEONE)", "NOISE", 20), ("Kim Ji Woong", "NOISE"))
        self.assertEqual(self.fit("YEJAN (Gavy NJ)(예잔 (가비엔제이))", "HOME", 25), ("YEJAN (Gavy NJ)", "HOME"))
        self.assertEqual(self.fit("gitae (순순희 (기태)), Baek Yeseul (백예슬)", "White Snow", 32),
                         ("gitae, Baek Yeseul", "White Snow"))

    def test_a_one_name_credit_keeps_its_name_and_cuts_the_title(self):
        self.assertEqual(self.fit("LE SSERAFIM", "Eve, Psyche & The Bluebeard's wife", 30),
                         ("LE SSERAFIM", "Eve, Psyche…"))
        self.assertEqual(self.fit("Tomorrow X Together", "Sugar Rush Ride", 30),
                         ("Tomorrow X Together", "Sugar…"))

    def test_a_one_word_title_is_cut_beside_the_whole_credit(self):
        # The row must not end at the credit, "KPop Demon Hunters Cast…".
        self.assertEqual(self.fit("KPop Demon Hunters Cast", "Congratulations", 36),
                         ("KPop Demon Hunters Cast", "Congratul…"))

    def test_the_credit_is_cut_when_no_title_would_show(self):
        # The title must not shrink to just "…", and the row must stay inside its width.
        self.assertEqual(self.fit("The Tonight Show Starring Jimmy Fallon, BTS", "Butter", 40),
                         ("The Tonight Show Starring…", "Butter"))
        self.assertEqual(self.fit("The Tonight Show Starring Jimmy Fallon", "Butter", 40),
                         ("The Tonight Show Starring…", "Butter"))

    def test_brackets_stay_when_dropping_them_shows_no_more_title(self):
        # "(CHO YOUNG)" stays when dropping it would not show any more of the title.
        title = "비가오고, 샤랄라 치마를 입고 (Bigaogo, Syaralla Chimareul Ipgo)"
        self.assertEqual(self.fit("조영 (CHO YOUNG)", title, 37), ("조영 (CHO YOUNG)", "비가오고, 샤랄라 치마를 입고…"))
        # A shorter credit that does show more of the title still wins.
        self.assertEqual(self.fit("조영 (CHO YOUNG)", title, 30), ("조영", "비가오고, 샤랄라 치마를 입고…"))

    def test_a_credit_wider_than_the_row_still_leaves_the_title(self):
        credit, title = self.fit("HUNTR/X", "Golden", 8)
        self.assertLessEqual(len(credit) + 3 + len(title), 8)
        self.assertTrue(title.startswith("G"), title)
        credit, title = self.fit("SUPERCALIFRAGILISTICEXPIALIDOCIOUS", "Golden", 20)
        self.assertEqual(title, "Golden")
        self.assertTrue(credit.startswith("SUPERCALIF") and credit.endswith("…"), credit)

    def test_every_row_fits_and_shows_the_title(self):
        credits = (GIRLS_ARTIST, "LE SSERAFIM", "Kim Ji Woong (김지웅) (ZEROBASEONE)", "HUNTR/X",
                   "WENDY X Moon Jung Jae X Nile Lee", "The Tonight Show Starring Jimmy Fallon, BTS",
                   "조영 (CHO YOUNG)", "Crayon Pop, K-MUCH, Bob Girls, Zan Zan")
        titles = (GIRLS_TITLE, "Butter", "Congratulations", "Have Yourself A Merry Little Christmas",
                  "비가오고, 샤랄라 치마를 입고 (Bigaogo, Syaralla Chimareul Ipgo)", "APT.")
        for credit in credits:
            for title in titles:
                for limit in range(9, len(credit) + len(title) + 3):
                    with self.subTest(credit=credit, title=title, limit=limit):
                        out = self.fit(credit, title, limit)
                        self.assertIsNotNone(out)
                        self.assertLessEqual(len(out[0]) + 3 + len(out[1]), limit)
                        self.assertNotEqual(out[1], "…")
                        self.assertTrue(title.startswith(out[1].rstrip("…")), out)
                        if limit >= 17:
                            # Room for 8 credit characters and a readable title: the credit never collapses.
                            stem = out[0].rstrip("…")
                            self.assertGreaterEqual(len(stem), min(len(credit.split()[0]), 8), out)

    def test_a_cut_credit_keeps_its_first_characters(self):
        credit, title = self.fit("The Tonight Show Starring Jimmy Fallon", "Have Yourself A Merry Little Christmas", 40)
        self.assertEqual(credit, "The Tonight…")
        self.assertTrue(title.startswith("Have Yourself"), title)
        credit, title = self.fit("SUPERCALIFRAGILISTICEXPIALIDOCIOUS", "Have Yourself A Merry Little Christmas", 30)
        self.assertEqual(credit, "SUPERCALIF…")
        self.assertEqual(title, "Have Yourself A…")

    def test_a_one_name_credit_loses_its_brackets_before_the_title_is_cut(self):
        credit, title = self.fit("SHINCHON BLUES(신촌 블루스)", "Standing on the street", 30)
        self.assertEqual(credit, "SHINCHON BLUES")
        self.assertEqual(title, "Standing on…")

    def test_a_title_too_long_for_any_credit_is_cut_beside_the_first_name(self):
        credit, title = self.fit("WENDY X Moon Jung Jae X Nile Lee", "Have Yourself A Merry Little Christmas", 30)
        self.assertEqual(credit, "WENDY +2")
        self.assertTrue(title.endswith("…"), title)
        self.assertTrue("Have Yourself A Merry Little Christmas".startswith(title[:-1]), title)


class LadderCreditTest(unittest.TestCase):
    def setUp(self):
        self.style = overlay.load_style(config.TEMPLATES_DIR / "style_shorts_ranked.json")
        self.cfg = self.style["rank_ladder"]

    def _rows(self, entries, active_rank, style=None):
        drawn = []
        real = overlay._draw_fixed_centered_text

        def spy(draw, x, cy, text, font, color, **kwargs):
            drawn.append((text, font.size))
            return real(draw, x, cy, text, font, color, **kwargs)

        with mock.patch.object(overlay, "_draw_fixed_centered_text", spy):
            overlay.draw_rank_ladder(Image.new("RGBA", (1080, 1920)), style or self.style, entries, active_rank)
        return [row for row in drawn if not row[0].startswith("#")]

    def _max_w(self, rank=1):
        draw = _draw()
        rank_font = overlay._font(self.style["font_bold"], int(self.cfg["rank_fontsize"]))
        cell = max(overlay._text_w(draw, rank_font, f"#{d}{d}") for d in "0123456789")
        x0, _, x1, _ = overlay.rank_ladder_slot_rect(self.cfg, rank)
        return x1 - self.cfg["pad_right"] - (x0 + self.cfg["pad_left"] + cell + self.cfg["rank_gap"])

    def test_2023_number_one_shows_its_title(self):
        entries = tuple((rank, GIRLS_ARTIST if rank == 1 else f"Artist {rank}", GIRLS_TITLE if rank == 1 else f"Song {rank}")
                        for rank in range(10, 0, -1))
        rows = self._rows(entries, active_rank=1)
        text, size = rows[0]
        self.assertTrue(text.endswith(" - " + GIRLS_TITLE), text)
        self.assertTrue(text.startswith("The Weeknd"), text)
        self.assertNotEqual(text, f"{GIRLS_ARTIST} - {GIRLS_TITLE}")
        self.assertEqual(size, self.cfg["text_min_fontsize"])
        font = overlay._font(self.style["font_bold"], size)
        self.assertLessEqual(overlay._text_w(_draw(), font, text), self._max_w())

    def test_rows_that_fit_are_unchanged(self):
        size = self.cfg["text_fontsize"]
        entries = ((2, "JISOO", "FLOWER (꽃)"), (1, "ROSÉ & Bruno Mars", "APT."))
        self.assertEqual(self._rows(entries, active_rank=1),
                         [("ROSÉ & Bruno Mars - APT.", size), ("JISOO - FLOWER (꽃)", size)])

    def _check_row(self, artist, title):
        text, size = self._rows(((1, artist, title),), active_rank=1)[0]
        font = overlay._font(self.style["font_bold"], size)
        self.assertLessEqual(overlay._text_w(_draw(), font, text), self._max_w(), text)
        self.assertIn(" - ", text)
        return text

    def test_a_long_credit_is_cut_so_the_title_shows(self):
        # These must stay inside the pill and show more of the title than "…".
        text = self._check_row("The Tonight Show Starring Jimmy Fallon, BTS", "Butter")
        self.assertTrue(text.startswith("The Tonight Show") and text.endswith("… - Butter"), text)
        text = self._check_row("KPop Demon Hunters Official Soundtrack (OST)", "Golden")
        self.assertTrue(text.startswith("KPop Demon Hunters") and text.endswith("… - Golden"), text)
        text = self._check_row("The Tonight Show Starring Jimmy Fallon", "Butter")
        self.assertTrue(text.endswith("… - Butter"), text)

    def test_a_long_credit_and_a_long_title_share_the_row(self):
        for artist in ("The Tonight Show Starring Jimmy Fallon", "KPop Demon Hunters Official Soundtrack (OST)"):
            for title in ("Have Yourself A Merry Little Christmas",
                          "Eve, Psyche & The Bluebeard's wife (이브, 프시케 그리고 푸른 수염의 아내)"):
                with self.subTest(artist=artist, title=title):
                    text = self._check_row(artist, title)
                    credit, shown = text.split(" - ", 1)
                    self.assertTrue(credit.endswith("…") and artist.startswith(credit[:-1]), text)
                    self.assertGreaterEqual(len(credit) - 1, 8, text)
                    self.assertTrue(title.startswith(shown.rstrip("…")) and len(shown) > 4, text)

    def test_a_one_word_title_is_not_dropped(self):
        # These must show the title, not only the credit, when there is room for it.
        text = self._check_row("KPop Demon Hunters Cast", "Congratulations")
        self.assertTrue(text.startswith("KPop Demon Hunters Cast - Congrat"), text)
        text = self._check_row("Recording Academy / GRAMMYs", "Dynamite")
        self.assertTrue(text.startswith("Recording Academy / GRAMMYs - Dyn"), text)

    def test_brackets_stay_when_the_title_is_cut_anyway(self):
        # These keep their brackets when dropping them would not show any more of the title.
        text = self._check_row("Jukjae (적재)", "All I Want Is Christmas (with SAM KIM (샘킴))")
        self.assertTrue(text.startswith("Jukjae (적재) - All I Want"), text)
        text = self._check_row("Verbal Jint (버벌진트)", "PINKBLACK (feat. 도은 (YOUNG POSSE))")
        self.assertTrue(text.startswith("Verbal Jint (버벌진트) - PINKBLACK"), text)

    def test_a_one_name_credit_keeps_its_old_cut(self):
        title = "Eve, Psyche & The Bluebeard's wife (이브, 프시케 그리고 푸른 수염의 아내)"
        text, _ = self._rows(((1, "LE SSERAFIM", title),), active_rank=1)[0]
        draw = _draw()
        font = overlay._font(self.style["font_bold"], self.cfg["text_min_fontsize"])
        whole = "LE SSERAFIM - Eve, Psyche & The Bluebeard's wife"
        if overlay._text_w(draw, font, whole) > self._max_w():
            self.assertTrue(text.startswith("LE SSERAFIM - Eve"), text)
            self.assertTrue(text.endswith("…"), text)


class BarCreditTest(unittest.TestCase):
    def setUp(self):
        self.draw = _draw()

    def _extent(self, tf, af, title, sep, artist):
        return (overlay._baseline_advance(self.draw, tf, title)
                + overlay._baseline_advance(self.draw, af, sep)
                + overlay._baseline_right_extent(self.draw, af, artist))

    def test_shorts_bar_keeps_the_title_and_folds_the_credit(self):
        style = overlay.load_style(config.TEMPLATES_DIR / "style_shorts_ranked.json")
        fb = style["font_bold"]
        sep = style["title"]["separator"]
        title = "Have Yourself A Merry Little Christmas"
        artist = "WENDY X Moon Jung Jae X Nile Lee"
        floor_t, floor_a = overlay._font(fb, 24), overlay._font(fb, 18)
        max_w = self._extent(floor_t, floor_a, title, sep, "WENDY X MOON JUNG JAE…") - 1
        tf, af, shown, out_sep, credit = overlay._fit_title_with_artist(
            self.draw, fb, title, artist, sep, max_w, 44, 24, 28, 18)
        self.assertEqual(shown, title)
        self.assertEqual(credit, "WENDY +2")
        self.assertLessEqual(self._extent(tf, af, shown, out_sep, credit), max_w)

    def test_shorts_bar_keeps_brackets_when_the_title_is_cut_anyway(self):
        # "(CHO YOUNG)" and "(WANDERUS)" stay when dropping them would not show any more of the title.
        style = overlay.load_style(config.TEMPLATES_DIR / "style_shorts_ranked.json")
        fb = style["font_bold"]
        sep = style["title"]["separator"]
        floor_t, floor_a = overlay._font(fb, 24), overlay._font(fb, 18)
        for artist, title in (("조영 (Cho Young)", "비가오고, 샤랄라 치마를 입고 (Bigaogo, Syaralla Chimareul Ipgo)"),
                              ("밴더러스 (Wanderus)", "사랑은 위험하고 이별은 아름답다 (Sarangeun Wiheomhago Ibyeoreun Areumdapda)")):
            with self.subTest(artist=artist):
                credit = format_act_display_name(artist)
                cut = overlay.normalize_text(title).split(" (")[0]
                max_w = self._extent(floor_t, floor_a, cut + "…", sep, credit) + 2
                tf, af, shown, out_sep, out_credit = overlay._fit_title_with_artist(
                    self.draw, fb, title, artist, sep, max_w, 44, 24, 28, 18)
                self.assertEqual(out_credit, credit)
                self.assertEqual(shown, cut + "…")
                self.assertLessEqual(self._extent(tf, af, shown, out_sep, out_credit), max_w)

    def test_shorts_bar_cuts_a_credit_that_leaves_no_title(self):
        style = overlay.load_style(config.TEMPLATES_DIR / "style_shorts_ranked.json")
        fb = style["font_bold"]
        sep = style["title"]["separator"]
        artist = "The Tonight Show Starring Jimmy Fallon"
        floor_t, floor_a = overlay._font(fb, 24), overlay._font(fb, 18)
        max_w = self._extent(floor_t, floor_a, "", sep, format_act_display_name(artist))
        tf, af, shown, out_sep, credit = overlay._fit_title_with_artist(
            self.draw, fb, "Butter", artist, sep, max_w, 44, 24, 28, 18)
        self.assertEqual(shown, "Butter")
        self.assertTrue(credit.endswith("…"), credit)
        self.assertLessEqual(self._extent(tf, af, shown, out_sep, credit), max_w)

    def test_landscape_bar_draws_the_folded_credit(self):
        style = copy.deepcopy(overlay.load_style())
        title = "One Of The Girls (With JENNIE & Lily Rose Depp) (Extended Holiday Version)"
        artist = ", ".join([GIRLS_ARTIST, "Mike Dean", "Sage Skofield", "Sam Levinson", "Ramsey", "Abel Tesfaye",
                            "Max Martin", "Oscar Holter", "Metro Boomin", "Swedish House Mafia"])
        drawn = []
        real = overlay._draw_baseline

        def record(draw, x, y, text, font, *args, **kwargs):
            drawn.append(text)
            return real(draw, x, y, text, font, *args, **kwargs)

        with mock.patch.object(overlay, "_draw_baseline", record):
            overlay._build_bar_layers(
                style, rank=1, title=title, artist=artist, peak=1, release_date="2023.11.10",
                months_on_chart=1, views=1_346_459_189, views_gained=None, rank_change="", ranked=True,
            )
        sep = style["title"]["separator"]
        i = drawn.index(sep)
        shown, credit = drawn[i - 1], drawn[i + 1]
        self.assertFalse(shown.endswith("…"), shown)
        self.assertTrue(title.startswith(shown), shown)
        self.assertNotEqual(credit, format_act_display_name(artist))
        self.assertTrue(credit.startswith("THE WEEKND"), credit)


if __name__ == "__main__":
    unittest.main()
