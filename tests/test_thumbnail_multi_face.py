import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image, ImageChops

from . import context  # noqa: F401
import charts
from render import face_detect, thumbnail
from shared import youtube_upload

COLORS = [(200, 40, 40), (40, 160, 60), (40, 70, 200), (200, 170, 40), (150, 60, 170), (40, 170, 170),
          (230, 120, 30), (120, 120, 120), (90, 40, 20), (20, 90, 40)]
MULTI_FACE_CHARTS = {
    "kpop_boy_group_top50", "kpop_girl_group_top50", "kpop_3rd_gen_top50",
    "kpop_boy_group_top100", "kpop_girl_group_top100", "kpop_3rd_gen_top100", "kpop_4th_gen_top100",
    "kpop_christmas_top50",
}


def _row(rank, artist, vid_char, **extra):
    vid = vid_char if len(vid_char) == 11 else vid_char * 11
    return {"rank": str(rank), "title": f"Song {rank}", "artist": artist,
            "url": f"https://www.youtube.com/watch?v={vid}", **extra}


def _portrait(tier):
    if tier == 0:
        return None
    single = tier >= 2
    quality = 0.9 if tier == 3 else 0.3
    return thumbnail.PanelPortrait((100, 150, 220, 330), (320, 720, 0, 0), single, quality, 0, 120.0)


def _face(x0, y0, x1, y1, score=0.95):
    w = x1 - x0
    eye_y = y0 + 0.4 * (y1 - y0)
    return face_detect.Face(
        box=(x0, y0, x1, y1), score=score,
        landmarks=((x0 + 0.3 * w, eye_y), (x0 + 0.7 * w, eye_y), (x0 + 0.5 * w, y0 + 0.6 * (y1 - y0)),
                   (x0 + 0.35 * w, y0 + 0.8 * (y1 - y0)), (x0 + 0.65 * w, y0 + 0.8 * (y1 - y0))),
    )


class LayoutConfigTest(unittest.TestCase):
    def test_every_chart_defaults_to_cobalt_slab_except_the_multi_face_charts(self):
        import yaml

        names = [entry["name"] for entry in yaml.safe_load(charts.CHARTS_FILE.read_text(encoding="utf-8"))]
        for name in names:
            with self.subTest(name=name):
                expected = "multi_face" if name in MULTI_FACE_CHARTS else "cobalt_slab"
                self.assertEqual(charts.load_definition(name)["thumbnail_layout"], expected)

    def test_boy_group_top50_uses_multi_face_with_a_short_headline(self):
        definition = charts.load_definition("kpop_boy_group_top50")
        self.assertEqual(definition["thumbnail_layout"], "multi_face")
        self.assertEqual(definition["thumbnail_title"], ["TOP 50", "BOY GROUPS"])
        self.assertEqual(definition["thumbnail_hero"], "top")
        self.assertEqual(definition["act_category"], "boy_group")
        self.assertEqual(definition["limit"], 50)
        copy = thumbnail.resolve_chart_copy("kpop_boy_group_top50", [])
        self.assertEqual(thumbnail.multi_face_headline("kpop_boy_group_top50", copy), ("TOP 50", "BOY GROUPS"))
        # The intro card reads the same copy, so its kicker must not repeat the title.
        self.assertNotIn("TOP 50", copy.kicker)

    def test_new_top50_charts_use_multi_face_with_a_short_headline(self):
        for name, category, generation, headline, exclude in (
            (
                "kpop_girl_group_top50", "girl_group", None, ("TOP 50", "GIRL GROUPS"),
                ["yebNIHKAC4A", "8y-ViyUk7Dk", "QGsevnbItdU", "6uYK78T3r1A"],
            ),
            ("kpop_3rd_gen_top50", None, "3rd_gen", ("TOP 50", "3RD GEN"), None),
        ):
            with self.subTest(name=name):
                definition = charts.load_definition(name)
                self.assertEqual(definition["thumbnail_layout"], "multi_face")
                self.assertEqual(definition["thumbnail_hero"], "top")
                self.assertEqual(definition.get("act_category"), category)
                self.assertEqual(definition.get("generation"), generation)
                self.assertEqual(definition.get("thumbnail_hero_exclude"), exclude)
                self.assertEqual((definition["limit"], definition["style"]), (50, "style.json"))
                self.assertEqual(definition["playlist"], "K-Pop Song Rankings")
                copy = thumbnail.resolve_chart_copy(name, [])
                self.assertEqual(thumbnail.multi_face_headline(name, copy), headline)
                self.assertNotIn("TOP 50", copy.kicker)

    def test_top100_charts_use_multi_face_with_a_top100_headline(self):
        for name, category, generation, headline, exclude in (
            (
                "kpop_boy_group_top100", "boy_group", None, ("TOP 100", "BOY GROUPS"),
                ["983bBbJx0Mk", "cWppAbqm9I8"],
            ),
            (
                "kpop_girl_group_top100", "girl_group", None, ("TOP 100", "GIRL GROUPS"),
                ["yebNIHKAC4A", "8y-ViyUk7Dk", "QGsevnbItdU", "6uYK78T3r1A"],
            ),
            ("kpop_3rd_gen_top100", None, "3rd_gen", ("TOP 100", "3RD GEN"), None),
            ("kpop_4th_gen_top100", None, "4th_gen", ("TOP 100", "4TH GEN"), None),
        ):
            with self.subTest(name=name):
                definition = charts.load_definition(name)
                self.assertEqual(definition["thumbnail_layout"], "multi_face")
                self.assertEqual(definition["thumbnail_hero"], "top")
                self.assertEqual(definition.get("act_category"), category)
                self.assertEqual(definition.get("generation"), generation)
                self.assertEqual(definition.get("thumbnail_hero_exclude"), exclude)
                self.assertEqual((definition["limit"], definition["style"]), (100, "style.json"))
                self.assertEqual(definition["clip_duration"], 15.0)
                self.assertTrue(definition["ranked"])
                self.assertEqual(definition["playlist"], "K-Pop Song Rankings")
                copy = thumbnail.resolve_chart_copy(name, [])
                self.assertEqual(thumbnail.multi_face_headline(name, copy), headline)
                self.assertEqual(copy.kicker, "ALL-TIME K-POP")
                self.assertNotIn("TOP", copy.kicker)

    def _load(self, extra):
        text = "- name: probe\n  genre: kpop\n  metric: cumulative\n  limit: 10\n" + extra
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "charts.yaml"
            path.write_text(text, encoding="utf-8")
            with mock.patch.object(charts, "CHARTS_FILE", path):
                return charts.load_definition("probe")

    def test_unknown_layouts_fail_validation_naming_the_chart(self):
        for bad in ("'grid'", "''", "1", "[multi_face]", "Multi_Face"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "'probe' thumbnail_layout"):
                self._load(f"  thumbnail_layout: {bad}\n")

    def test_multi_face_needs_top_hero_and_defaults_to_it(self):
        self.assertEqual(self._load("  thumbnail_layout: multi_face\n")["thumbnail_hero"], "top")
        self.assertEqual(self._load("  thumbnail_layout: cobalt_slab\n")["thumbnail_hero"], "dynamic")
        with self.assertRaisesRegex(ValueError, "needs the cobalt_slab"):
            self._load("  thumbnail_layout: multi_face\n  thumbnail_hero: dynamic\n")

    def test_layout_argument_beats_the_chart_and_is_validated(self):
        self.assertEqual(thumbnail.resolve_thumbnail_layout("kpop_boy_group_top50"), "multi_face")
        self.assertEqual(thumbnail.resolve_thumbnail_layout("kpop_boy_group_top50", "cobalt_slab"), "cobalt_slab")
        self.assertEqual(thumbnail.resolve_thumbnail_layout("kpop_alltime"), "cobalt_slab")
        self.assertEqual(thumbnail.resolve_thumbnail_layout(None), "cobalt_slab")
        with self.assertRaisesRegex(ValueError, "Thumbnail layout"):
            thumbnail.resolve_thumbnail_layout("kpop_alltime", "grid")


class ActKeysTest(unittest.TestCase):
    def test_credits_split_into_acts_and_units_match_their_group(self):
        self.assertEqual(thumbnail.act_keys("ROSÉ & Bruno Mars"), {"rosé", "brunomars"})
        self.assertEqual(thumbnail.act_keys("(G)I-DLE"), {"gidle"})
        self.assertEqual(thumbnail.act_keys("Coldplay X BTS"), {"coldplay", "bts"})
        self.assertEqual(thumbnail.act_keys("HUNTR/X"), {"huntrx"})
        self.assertEqual(thumbnail.act_keys("Charlie Puth (feat. Jung Kook)"), {"charlieputh"})
        overlap = thumbnail.acts_overlap
        self.assertTrue(overlap(thumbnail.act_keys("EXO-K"), thumbnail.act_keys("EXO")))
        self.assertTrue(overlap(thumbnail.act_keys("NCT U"), thumbnail.act_keys("NCT")))
        self.assertTrue(overlap(thumbnail.act_keys("Coldplay X BTS"), thumbnail.act_keys("BTS")))
        self.assertFalse(overlap(thumbnail.act_keys("BTS"), thumbnail.act_keys("BIGBANG")))
        self.assertFalse(overlap(thumbnail.act_keys("IVE"), thumbnail.act_keys("ITZY")))


class PanelSelectionTest(unittest.TestCase):
    def _select(self, rows, tiers, **kwargs):
        """`tiers` maps a video id, or its first character, to its portrait tier; None means no image."""
        def image(song, **_):
            vid = song["_video_id"]
            tier = tiers.get(vid, tiers.get(vid[0], 3))
            if tier is None:
                return None
            img = Image.new("RGB", (64, 36), (0, 0, 0))
            img.info["tier"] = tier
            return img

        with mock.patch.object(thumbnail, "_hero_image", side_effect=image) as hero_mock, \
             mock.patch.object(thumbnail, "panel_portrait", side_effect=lambda img: _portrait(img.info["tier"])), \
             mock.patch.object(face_detect, "available", return_value=True):
            panels = thumbnail.select_face_panels(rows, allow_remote=False, **kwargs)
        return panels, hero_mock

    def test_four_distinct_acts_in_chart_order_skipping_repeat_acts(self):
        rows = [_row(1, "BTS", "a"), _row(2, "BTS", "b"), _row(3, "BIGBANG", "c"), _row(4, "Coldplay X BTS", "d"),
                _row(5, "EXO", "e"), _row(6, "EXO-K", "f"), _row(7, "Stray Kids", "g"), _row(8, "iKON", "h")]
        panels, _ = self._select(rows, {})
        self.assertEqual([p.song["artist"] for p in panels], ["BTS", "BIGBANG", "EXO", "Stray Kids"])

    def test_acts_without_a_clean_face_give_way_to_the_next_act(self):
        rows = [_row(1, "BTS", "a"), _row(2, "BTS", "b"), _row(3, "BIGBANG", "c"), _row(4, "EXO", "e"),
                _row(5, "Stray Kids", "g"), _row(6, "iKON", "h"), _row(7, "GOT7", "i")]
        # BTS: no face in either song; BIGBANG: no image at all.
        panels, _ = self._select(rows, {"a": 0, "b": 0, "c": None})
        self.assertEqual([p.song["artist"] for p in panels], ["EXO", "Stray Kids", "iKON", "GOT7"])
        self.assertTrue(all(p.tier == 3 for p in panels))

    def test_weaker_faces_fill_in_when_too_few_acts_are_clean(self):
        rows = [_row(1, "BTS", "a"), _row(2, "BIGBANG", "c"), _row(3, "EXO", "e"), _row(4, "Stray Kids", "g"),
                _row(5, "iKON", "h")]
        panels, _ = self._select(rows, {"a": 1, "c": 2, "e": 3, "g": 0, "h": 3})
        # Clean EXO and iKON first, then the single face (BIGBANG) beats the crowded face (BTS).
        self.assertEqual([p.song["artist"] for p in panels], ["BTS", "BIGBANG", "EXO", "iKON"])
        panels, _ = self._select(rows[:3], {})
        self.assertEqual(len(panels), 3)

    def test_faceless_images_never_fill_a_column(self):
        rows = [_row(i + 1, f"Act{i}", chr(ord("a") + i)) for i in range(12)]
        # The first ten acts show no clear face; the eleventh and twelfth do.
        panels, _ = self._select(rows, {chr(ord("a") + i): 0 for i in range(10)})
        self.assertEqual([p.song["artist"] for p in panels], ["Act10", "Act11"])
        self.assertTrue(all(p.tier > 0 for p in panels))

    def test_an_act_offers_at_most_two_songs(self):
        rows = [_row(1, "BTS", "a"), _row(2, "BTS", "b"), _row(3, "BTS", "c"), _row(4, "EXO", "e"),
                _row(5, "iKON", "h"), _row(6, "GOT7", "i"), _row(7, "WINNER", "j")]
        panels, hero_mock = self._select(rows, {"a": 0, "b": 0, "c": 3})
        tried = [call.args[0]["_video_id"][0] for call in hero_mock.call_args_list]
        self.assertNotIn("c", tried)
        self.assertEqual([p.song["artist"] for p in panels], ["EXO", "iKON", "GOT7", "WINNER"])

    def test_excluded_videos_are_skipped_and_a_fixed_hero_gets_a_panel(self):
        rows = [_row(1, "BTS", "a"), _row(2, "BIGBANG", "c"), _row(3, "EXO", "e"), _row(4, "Stray Kids", "g"),
                _row(5, "iKON", "h"), _row(6, "GOT7", "i")]
        panels, _ = self._select(rows, {}, hero_exclude=["c" * 11], hero_video_id="i" * 11)
        self.assertEqual([p.song["artist"] for p in panels], ["BTS", "EXO", "Stray Kids", "GOT7"])

    def test_multi_year_charts_spread_panels_over_eras_with_years(self):
        rows = []
        rank = 1
        acts = iter(f"Act{n}" for n in range(200))
        for year in range(2006, 2027):
            for year_rank in (1, 2):
                rows.append(_row(rank, next(acts), f"y{rank:010d}", chart_year=str(year), year_rank=str(year_rank)))
                rank += 1
        # The 2013 anchor's acts show no face, so the panel moves to the nearest year that does.
        no_face = {r["url"][-11:] for r in rows if r["chart_year"] == "2013"}
        panels, _ = self._select(rows, {c: 0 for c in no_face})
        self.assertEqual([p.year for p in panels], [2006, 2012, 2019, 2026])
        self.assertEqual(len({p.song["artist"] for p in panels}), 4)

    def test_multi_year_charts_never_repeat_an_act_across_eras(self):
        rows = [
            _row(1, "BIGBANG", "a", chart_year="2006", year_rank="1"),
            _row(2, "BIGBANG", "b", chart_year="2012", year_rank="1"),
            _row(3, "PSY", "c", chart_year="2012", year_rank="2"),
            _row(4, "BTS", "d", chart_year="2019", year_rank="1"),
            _row(5, "BTS", "e", chart_year="2026", year_rank="1"),
            _row(6, "ILLIT", "f", chart_year="2026", year_rank="2"),
        ]
        panels, _ = self._select(rows, {})
        self.assertEqual([(p.year, p.song["artist"]) for p in panels],
                         [(2006, "BIGBANG"), (2012, "PSY"), (2019, "BTS"), (2026, "ILLIT")])


class PanelPortraitTest(unittest.TestCase):
    def test_a_low_face_is_lifted_into_the_upper_middle_of_the_column(self):
        img = Image.new("RGB", (1280, 720), (150, 130, 120))
        with mock.patch.object(face_detect, "detect_faces", return_value=[_face(700, 330, 840, 470)]):
            portrait = thumbnail.panel_portrait(img)
        self.assertIsNotNone(portrait)
        x0, y0, x1, y1 = portrait.box
        self.assertAlmostEqual((x0 + x1) / 2, thumbnail.PANEL_WIDTH / 2, delta=2)
        self.assertAlmostEqual((y0 + y1) / 2, thumbnail.PANEL_FACE_Y * 720, delta=3)
        self.assertLessEqual(y1, thumbnail.SCRIM_TOP_Y)

    def test_a_face_too_low_to_lift_stays_whole_above_the_scrim(self):
        img = Image.new("RGB", (1280, 720), (150, 130, 120))
        with mock.patch.object(face_detect, "detect_faces", return_value=[_face(700, 380, 840, 520)]):
            portrait = thumbnail.panel_portrait(img)
        self.assertIsNotNone(portrait)
        x0, y0, x1, y1 = portrait.box
        self.assertTrue(0 <= x0 and x1 <= thumbnail.PANEL_WIDTH and y0 >= 0 and y1 <= thumbnail.SCRIM_TOP_Y)
        # The zoom cap stops the lift, so the face sits lower than the target but inside the column.
        self.assertGreater((y0 + y1) / 2, thumbnail.PANEL_FACE_Y * 720)
        self.assertLess((y0 + y1) / 2, 0.6 * 720)

    def test_a_face_wider_than_the_column_is_not_a_portrait(self):
        img = Image.new("RGB", (1280, 720), (150, 130, 120))
        with mock.patch.object(face_detect, "detect_faces", return_value=[_face(300, 40, 760, 640)]):
            self.assertIsNone(thumbnail.panel_portrait(img))


class MultiFaceRenderTest(unittest.TestCase):
    def _render(self, **kwargs):
        images = [Image.new("RGB", (1280, 720), color) for color in COLORS[:4]]
        with mock.patch.object(face_detect, "available", return_value=False):
            return thumbnail.render_multi_face_image(images, **kwargs)

    def _assert_clear_of_badge(self, boxes):
        zone_x0, zone_y0, _, _ = thumbnail.MULTI_FACE_BADGE_ZONE
        keys = [k for k in boxes if k.startswith(("headline", "year_"))]
        self.assertTrue(keys)
        for key in keys:
            x0, y0, x1, y1 = boxes[key]
            self.assertLessEqual(y1, thumbnail.MULTI_FACE_TEXT_BOTTOM_Y + 1, key)
            if y1 > zone_y0:
                self.assertLessEqual(x1, zone_x0 - thumbnail.MULTI_FACE_BADGE_CLEARANCE + 1, key)

    def _badge_zone_diff(self, **kwargs):
        """Largest pixel change text makes inside the badge zone, on white columns."""
        images = [Image.new("RGB", (1280, 720), (255, 255, 255))] * 4
        with mock.patch.object(face_detect, "available", return_value=False):
            bare, _ = thumbnail.render_multi_face_image(images)
            text, _ = thumbnail.render_multi_face_image(images, **kwargs)
        x0, y0, x1, y1 = thumbnail.MULTI_FACE_BADGE_ZONE
        diff = ImageChops.difference(bare.crop((x0, y0, x1, y1)), text.crop((x0, y0, x1, y1)))
        return max(high for _, high in diff.getextrema())

    def test_four_columns_dividers_and_scrim_geometry(self):
        img, boxes = self._render()
        self.assertEqual(img.size, (1280, 720))
        for i in range(4):
            self.assertEqual(boxes[f"panel_{i}"], (i * 320, 0, i * 320 + 320, 720))
            self.assertEqual(img.getpixel((i * 320 + 160, 200)), COLORS[i])
        for i, x in enumerate((318, 638, 958), start=1):
            self.assertEqual(boxes[f"divider_{i}"], (x, 0, x + 4, 720))
            for dx in range(4):
                self.assertEqual(img.getpixel((x + dx, 100)), thumbnail.GOLD)
            self.assertNotEqual(img.getpixel((x - 2, 100)), thumbnail.GOLD)
            self.assertNotEqual(img.getpixel((x + 5, 100)), thumbnail.GOLD)
        top = thumbnail.MULTI_FACE_SCRIM_TOP_Y
        self.assertEqual(boxes["scrim"], (0, top, 1280, 720))
        # Above the scrim the column is untouched; the scrim darkens toward the bottom edge.
        self.assertEqual(img.getpixel((40, top - 1)), COLORS[0])
        body = sum(img.getpixel((40, thumbnail.MULTI_FACE_SCRIM_BODY_Y)))
        self.assertLess(body, 0.3 * sum(COLORS[0]))
        self.assertLess(sum(img.getpixel((40, 718))), 60)

    def test_the_scrim_lies_over_the_dividers(self):
        img, _ = self._render()
        top = thumbnail.MULTI_FACE_SCRIM_TOP_Y
        self.assertLess(top, 400)
        for x in (318, 638, 958):
            # Full Gold above the scrim, fading into the dark ink behind the text rows.
            self.assertEqual(img.getpixel((x + 1, top - 1)), thumbnail.GOLD)
            for y in (thumbnail.MULTI_FACE_SCRIM_BODY_Y, 560, 700):
                self.assertLess(sum(img.getpixel((x + 1, y))), 0.25 * sum(thumbnail.GOLD), (x, y))
            self.assertGreater(sum(img.getpixel((x + 1, 400))), sum(img.getpixel((x + 1, 560))))

    def test_headline_stacks_two_left_aligned_rows_clear_of_the_badge(self):
        img, boxes = self._render(headline=("TOP 50", "BOY GROUPS"))
        top, low = boxes["headline_0"], boxes["headline_1"]
        self.assertEqual(boxes["headline"], (top[0], top[1], max(top[2], low[2]), low[3]))
        self.assertLess(top[3], low[1])
        for x0, y0, x1, y1 in (top, low):
            self.assertAlmostEqual(x0, thumbnail.MULTI_FACE_TEXT_LEFT_X, delta=4)
            self.assertGreaterEqual(y0, thumbnail.MULTI_FACE_SCRIM_TOP_Y)
            # Tall enough to read on a phone feed card.
            self.assertGreaterEqual(y1 - y0, 80)
        self.assertAlmostEqual(low[3], thumbnail.MULTI_FACE_TEXT_BOTTOM_Y, delta=1)
        self._assert_clear_of_badge(boxes)
        self.assertEqual(self._badge_zone_diff(headline=("TOP 50", "BOY GROUPS")), 0)
        self.assertNotIn("year_0", boxes)
        # Gold on the first line, white on the rest.
        gold = [img.getpixel((x, y)) for x in range(top[0], top[2]) for y in range(top[1], top[3], 2)]
        self.assertTrue(any(p[0] > 230 and 170 < p[1] < 220 and p[2] < 90 for p in gold))
        white = [img.getpixel((x, y)) for x in range(low[0], low[2]) for y in range(low[1], low[3], 2)]
        self.assertTrue(any(min(p) > 240 for p in white))

    def test_a_top100_headline_stays_clear_of_the_badge(self):
        for headline in (("TOP 100", "BOY GROUPS"), ("TOP 100", "GIRL GROUPS"), ("TOP 100", "3RD GEN"),
                         ("TOP 100", "4TH GEN")):
            with self.subTest(headline=headline):
                _, boxes = self._render(headline=headline)
                top, low = boxes["headline_0"], boxes["headline_1"]
                self.assertLess(top[3], low[1])
                self.assertAlmostEqual(top[0], thumbnail.MULTI_FACE_TEXT_LEFT_X, delta=4)
                self._assert_clear_of_badge(boxes)
                self.assertEqual(self._badge_zone_diff(headline=headline), 0)

    def test_a_one_line_headline_is_one_white_row(self):
        img, boxes = self._render(headline=("ALL-TIME K-POP",))
        self.assertNotIn("headline_0", boxes)
        x0, y0, x1, y1 = boxes["headline"]
        self.assertAlmostEqual(x0, thumbnail.MULTI_FACE_TEXT_LEFT_X, delta=4)
        self.assertAlmostEqual(y1, thumbnail.MULTI_FACE_TEXT_BOTTOM_Y, delta=1)
        white = [img.getpixel((x, y)) for x in range(x0, x1) for y in range(y0, y1, 2)]
        self.assertTrue(any(min(p) > 240 for p in white))
        self._assert_clear_of_badge(boxes)

    def test_long_headlines_shrink_or_shorten_but_never_reach_the_badge(self):
        for headline in (("TOP 100 MOST VIEWED", "BOY GROUP SONGS EVER"),
                         ("TOP 15", "GIRL GROUPS", "OF ALL TIME AND EVER AND EVER AND EVER"),
                         ("THE MOST VIEWED K-POP SONGS OF EVERY SINGLE YEAR SINCE 2006",)):
            with self.subTest(headline=headline):
                _, boxes = self._render(headline=headline)
                self._assert_clear_of_badge(boxes)
                self.assertEqual(self._badge_zone_diff(headline=headline), 0)

    def test_year_labels_share_one_row_above_the_badge(self):
        img, boxes = self._render(year_labels=[2006, 2012, 2019, 2026])
        self.assertNotIn("headline", boxes)
        bottoms = set()
        for i in range(4):
            x0, y0, x1, y1 = boxes[f"year_{i}"]
            self.assertAlmostEqual((x0 + x1) / 2, i * 320 + 160, delta=4)
            self.assertGreater(x0, i * 320)
            self.assertLess(x1, i * 320 + 320)
            self.assertGreaterEqual(y0, thumbnail.MULTI_FACE_SCRIM_TOP_Y)
            self.assertLessEqual(y1, thumbnail.MULTI_FACE_BADGE_ZONE[1] - 6)
            bottoms.add(y1)
        self.assertLessEqual(max(bottoms) - min(bottoms), 1)
        self._assert_clear_of_badge(boxes)
        self.assertLessEqual(self._badge_zone_diff(year_labels=[2006, 2012, 2019, 2026]), 8)

    def test_the_slab_timestamp_zone_and_panel_face_limit_stay_put(self):
        # multi_face text uses its own badge zone and scrim; the slab and panel picks keep theirs.
        self.assertEqual(thumbnail.TIMESTAMP_ZONE, (1120, 650))
        self.assertEqual(thumbnail.SCRIM_TOP_Y, 533)

    def test_needs_exactly_four_images(self):
        with self.assertRaises(ValueError):
            thumbnail.render_multi_face_image([Image.new("RGB", (10, 10))] * 3)


class MultiFaceDispatchTest(unittest.TestCase):
    ROWS = [_row(1, "BTS", "a"), _row(2, "BIGBANG", "c"), _row(3, "EXO", "e"), _row(4, "Stray Kids", "g")]

    def _panels(self, n):
        return [thumbnail.FacePanel(row, Image.new("RGB", (1280, 720), COLORS[i]), 3)
                for i, row in enumerate(self.ROWS[:n])]

    def test_multi_face_chart_renders_a_1280x720_upload_ready_jpeg(self):
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(face_detect, "available", return_value=True), \
             mock.patch.object(thumbnail, "select_face_panels", return_value=self._panels(4)), \
             mock.patch.object(thumbnail, "panel_portrait", return_value=None), \
             mock.patch.object(thumbnail, "collect_hero_image", side_effect=AssertionError("no single hero")), \
             mock.patch.object(thumbnail, "render_thumbnail_image", side_effect=AssertionError("no slab")):
            out = thumbnail.generate_chart_thumbnail(self.ROWS, Path(tmp) / "thumbnail.jpg",
                                                     chart_name="kpop_boy_group_top50", allow_remote=False)
            with Image.open(out) as saved:
                self.assertEqual((saved.format, saved.size), ("JPEG", (1280, 720)))
            path, mimetype, _ = youtube_upload.validate_thumbnail_file(out)
            self.assertEqual(mimetype, "image/jpeg")

    def test_multi_face_falls_back_to_the_slab_without_four_acts_or_a_detector(self):
        for available, panels in ((True, self._panels(3)), (False, self._panels(4))):
            with self.subTest(available=available), tempfile.TemporaryDirectory() as tmp, \
                 mock.patch.object(face_detect, "available", return_value=available), \
                 mock.patch.object(thumbnail, "select_face_panels", return_value=panels), \
                 mock.patch.object(thumbnail, "collect_hero_image", return_value=None) as hero_mock, \
                 mock.patch.object(thumbnail, "render_multi_face_image",
                                   side_effect=AssertionError("no multi_face")):
                out = thumbnail.generate_chart_thumbnail(self.ROWS, Path(tmp) / "t.jpg",
                                                         chart_name="kpop_boy_group_top50", allow_remote=False)
                self.assertTrue(out.exists())
                hero_mock.assert_called_once()

    def test_cobalt_charts_never_pick_panels(self):
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(thumbnail, "select_face_panels", side_effect=AssertionError("no panels")), \
             mock.patch.object(thumbnail, "collect_hero_image", return_value=None):
            for name, layout in (("kpop_alltime", None), ("kpop_boy_group_top50", "cobalt_slab")):
                out = thumbnail.generate_chart_thumbnail(self.ROWS, Path(tmp) / f"{name}.jpg", chart_name=name,
                                                         allow_remote=False, layout=layout)
                self.assertTrue(out.exists())

    def test_cobalt_output_matches_the_slab_renderer(self):
        hero = Image.new("RGB", (1280, 720), (210, 110, 70))
        copy = thumbnail.resolve_chart_copy("kpop_alltime", self.ROWS)
        expected, _ = thumbnail.render_thumbnail_image(copy, hero)
        captured = {}

        def save(img, path, **_):
            captured["img"] = img
            return Path(path)

        with mock.patch.object(thumbnail, "save_thumbnail_jpeg", side_effect=save):
            thumbnail.generate_chart_thumbnail(self.ROWS, "unused.jpg", chart_name="kpop_alltime", hero_image=hero)
        self.assertEqual(captured["img"].tobytes(), expected.tobytes())

    def test_csv_path_skips_the_dynamic_hero_on_multi_face(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "c.csv"
            csv_path.write_text("rank,title,artist,url\n1,S,BTS,https://www.youtube.com/watch?v=aaaaaaaaaaa\n",
                                encoding="utf-8")
            with mock.patch.object(thumbnail, "resolve_hero", side_effect=AssertionError("no dynamic hero")), \
                 mock.patch.object(thumbnail, "generate_chart_thumbnail", return_value=Path("x")) as gen:
                thumbnail.generate_chart_thumbnail_from_csv(csv_path, Path(tmp) / "t.jpg", chart_name="kpop_alltime",
                                                            thumbnail_hero="dynamic", layout="multi_face")
            self.assertEqual(gen.call_args.kwargs["layout"], "multi_face")


if __name__ == "__main__":
    unittest.main()
