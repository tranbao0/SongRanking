"""
Tests for the reusable ranked 9:16 YouTube Shorts layout (style_shorts_ranked.json):
pixel geometry, 84 px symmetric margins, no left spine, x <= 855 content safe zone,
period-free rank cell stability, View Sources Row 3 with <1%, header divider, and
encoding/transition wiring.
"""

import copy
import os
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

from PIL import Image, ImageChops

from . import context
from render import encoding, overlay, shorts_intro
from shared import config

_ = context


def _is_gold(px):
    return px[0] > 180 and px[1] > 130 and px[2] < 90 and px[3] > 50


class RankedShortsStyleAndOverlayTest(unittest.TestCase):
    def setUp(self):
        self.style_path = config.TEMPLATES_DIR / "style_shorts_ranked.json"
        self.style = overlay.load_style(self.style_path)

    def test_ranked_shorts_template_geometry_and_margins(self):
        self.assertEqual(self.style["layout"], "vertical_stack")
        self.assertEqual(self.style["canvas"], {"width": 1080, "height": 1920, "fps": 30})
        self.assertEqual(self.style["video_frame"]["y"], 600)
        self.assertEqual(self.style["video_frame"]["height"], 608)
        self.assertEqual(self.style["header"]["layout"], "display")
        self.assertEqual(self.style["header"]["y"], 274)
        self.assertEqual(self.style["header"]["height"], 116)
        self.assertEqual(self.style["header"]["spine_x"], 0)
        self.assertEqual(self.style["header"]["spine_width"], 0)
        self.assertEqual(self.style["header"]["margin_left"], 84)
        self.assertEqual(self.style["header"]["margin_right"], 84)
        self.assertEqual(self.style["header"]["right_slot"], "date")
        self.assertEqual(self.style["header"]["date_format"], "month_year")
        self.assertEqual(self.style["bar"]["y"], 1240)
        self.assertEqual(self.style["bar"]["solid_height"], 226)
        self.assertEqual(self.style["bar"]["spine_x"], 0)
        self.assertEqual(self.style["bar"]["spine_width"], 0)
        self.assertEqual(self.style["bar"]["margin_left"], 84)
        self.assertEqual(self.style["bar"]["right_safe_pad"], 225)
        self.assertLessEqual(
            self.style["bar"]["y"] + self.style["bar"]["solid_height"] + self.style["bar"]["fade_height"],
            1500,
        )

    def test_format_header_month_year(self):
        self.assertEqual(overlay.format_header_month_year(date(2026, 12, 8)), "DEC 2026")
        self.assertEqual(overlay.format_header_month_year("2026-01-05"), "JAN 2026")

    def test_ranked_header_margins_divider_and_no_spine(self):
        img = overlay.build_frame_overlay_image(
            self.style,
            header_title="4TH GEN GIRL GROUPS",
            header_subtitle="TOP 10",
            header_date="DEC 2026",
            item_index=1,
            total_items=10,
        )
        hdr_y = self.style["header"]["y"]
        hdr_h = self.style["header"]["height"]
        hdr_mid_y = hdr_y + hdr_h // 2

        for y in (hdr_y + 4, hdr_mid_y, hdr_y + hdr_h - 4):
            gold_xs = [x for x in range(84) if _is_gold(img.getpixel((x, y)))]
            self.assertEqual(gold_xs, [], f"Unexpected header gold spine at y={y}: {gold_xs}")

        # Full-bleed dark translucent backdrop and hairline rails start at x=0.
        self.assertGreater(img.getpixel((0, hdr_mid_y))[3], 150)
        self.assertGreater(img.getpixel((0, hdr_y))[0], img.getpixel((0, hdr_mid_y))[0] + 40)
        self.assertGreater(img.getpixel((0, hdr_y + hdr_h - 1))[0], img.getpixel((0, hdr_mid_y))[0] + 40)

        # Isolate header text and divider inside symmetric 84 px horizontal margins (84..996).
        text_only = copy.deepcopy(self.style)
        text_only["header"]["opacity"] = 0.0
        text_only["video_frame"]["border_alpha"] = 0
        hdr_text = overlay.build_frame_overlay_image(
            text_only,
            header_title="4TH GEN GIRL GROUPS",
            header_subtitle="TOP 10",
            header_date="DEC 2026",
        )
        bbox = hdr_text.getbbox()
        self.assertIsNotNone(bbox)
        self.assertGreaterEqual(bbox[0], 84)
        self.assertLessEqual(bbox[0], 92)
        self.assertLessEqual(bbox[2], 996)
        self.assertGreaterEqual(bbox[2], 960)

        # Gold TOP 10 display lead sits on the left; right-aligned DEC 2026 sits in the eyebrow row.
        gold_pixels = [
            x for y in range(hdr_y, hdr_y + hdr_h) for x in range(84, 996)
            if _is_gold(hdr_text.getpixel((x, y)))
        ]
        self.assertTrue(gold_pixels, "Expected gold TOP 10 accent in ranked display header")
        self.assertGreaterEqual(min(gold_pixels), 84)
        self.assertLess(max(gold_pixels), 320)

        # Vertical Seoul Rose divider separates TOP 10 and the display title cleanly.
        lead_only = overlay.build_frame_overlay_image(
            text_only, header_title="", header_subtitle="TOP 10", header_date="",
        )
        lead_right = max(
            x for y in range(hdr_y + 36, hdr_y + hdr_h) for x in range(84, 996)
            if _is_gold(lead_only.getpixel((x, y)))
        )
        divider_crop = hdr_text.crop((lead_right + 4, hdr_y + 40, lead_right + 36, hdr_y + hdr_h - 10))
        self.assertIsNotNone(divider_crop.getbbox(), "Missing header vertical divider between TOP 10 and title")

    def test_ranked_bar_pixel_bounds_no_spine_rank_stability_and_view_sources(self):
        sources_6 = "PERF:51,AUDIO:39,MV:5,DANCE:4,LIVE:1,LYRIC:<1"
        sources_5 = "MV:49,PERF:22,AUDIO:17,DANCE:12,LIVE:<1"

        cases = [
            (10, "Super Shy", "NewJeans", 682_894_959, sources_5),
            (7, "POP/STARS (ft. Madison Beer, (G)I-DLE, Jaira Burns)", "K/DA", 744_929_531, "MV:91,LIVE:9"),
            (2, "OMG", "NewJeans", 967_206_805, sources_6),
            (1, "WANNABE", "ITZY", 1_257_963_881, sources_5),
        ]
        div_xs = set()
        for rank, title, artist, views, vs in cases:
            with self.subTest(rank=rank, title=title[:24]):
                layers = overlay._build_bar_layers(
                    self.style,
                    rank=rank, title=title, artist=artist, peak=rank,
                    release_date="2020.03.09", months_on_chart=1, views=views,
                    ranked=True, view_sources=vs,
                )
                base_plane = layers["base_plane"]
                content = layers["content_plane"]

                # Zero gold spine pixels in lower-bar base.
                gold_in_base = [i for i, px in enumerate(base_plane.get_flattened_data()) if _is_gold(px)]
                self.assertEqual(gold_in_base, [], "Ranked Short base_plane must not contain a gold spine")

                # Full-bleed white hairline rails at x=0.
                bar_top_l = layers["bar_top_l"]
                bar_mid_l = bar_top_l + self.style["bar"]["solid_height"] // 2
                self.assertGreater(base_plane.getpixel((0, bar_top_l))[0], base_plane.getpixel((0, bar_mid_l))[0] + 40)

                # All bar content stays inside x in [84, 855].
                bbox = content.getbbox()
                self.assertIsNotNone(bbox)
                self.assertGreaterEqual(bbox[0], 84, f"Rank {rank} content crossed x=84: {bbox}")
                self.assertLessEqual(bbox[2], 855, f"Rank {rank} content crossed x=855: {bbox}")

                # Gold rank cell appears left of divider at x >= 84.
                rank_gold = [
                    x for y in range(content.height) for x in range(84, 220)
                    if _is_gold(content.getpixel((x, y)))
                ]
                self.assertTrue(rank_gold, f"Missing gold rank digits for rank {rank}")
                self.assertGreaterEqual(min(rank_gold), 84)
                div_xs.add(layers["divider_x"])

                # View Sources proportion bar renders cyan/mint/gold/coral/lavender segments.
                self.assertIsNotNone(layers.get("view_sources_bar_bbox"))
                vs_box = layers["view_sources_bar_bbox"]
                self.assertGreaterEqual(vs_box[0], layers["divider_x"] + 16)
                self.assertLessEqual(vs_box[2], 855)

        # Divider position stays 0-px invariant between 2-digit rank 10 and 1-digit rank 1.
        self.assertEqual(len(div_xs), 1, f"Divider shifted across ranks: {div_xs}")

        # Full overlay stays clear of the YouTube bottom caption zone (y >= 1500).
        full = overlay.build_overlay_image(
            self.style,
            rank=1, title="WANNABE", artist="ITZY", peak=1,
            release_date="2020.03.09", months_on_chart=1, views=1_257_963_881,
            ranked=True, header_title="4TH GEN GIRL GROUPS", header_subtitle="TOP 10",
            header_date="DEC 2026", view_sources=sources_5,
        )
        self.assertEqual(full.size, (1080, 1920))
        self.assertIsNone(full.crop((0, 1500, 1080, 1920)).getbbox())

    def test_view_sources_bar_ends_at_its_track_end_when_a_one_percent_bucket_meets_its_floor(self):
        gold = tuple(self.style["view_sources"]["colors"]["PERF"])
        for vs in ("PERF:99,AUDIO:1,DANCE:<1", "PERF:99,AUDIO:1", "PERF:96,AUDIO:4,DANCE:<1,LIVE:<1"):
            with self.subTest(view_sources=vs):
                layers = overlay._build_bar_layers(
                    self.style,
                    rank=8, title="Your Idol", artist="SAJA BOYS", peak=8,
                    release_date="2025.06.20", months_on_chart=1, views=487_490_566,
                    ranked=True, view_sources=vs,
                )
                x0, y0, x1, _ = layers["view_sources_bar_bbox"]
                content = layers["content_plane"]
                row = [content.getpixel((x, y0 + 2)) for x in range(content.width)]
                drawn = [x for x, px in enumerate(row) if px[3] == 255]
                self.assertEqual(row[x0][:3], gold)
                self.assertEqual((min(drawn), max(drawn) + 1), (x0, x1))
                self.assertLessEqual(content.getbbox()[2], 855)

    def test_ranked_bar_swipe_end_matches_static_hold_pixel_identically(self):
        kwargs = dict(
            rank=10, title="Super Shy", artist="NewJeans", peak=10,
            release_date="2023.07.07", months_on_chart=1, views=682_894_959,
            ranked=True, view_sources="AUDIO:46,MV:45,DANCE:6,LIVE:3,LYRIC:<1",
        )
        layers = overlay._build_bar_layers(self.style, **kwargs)
        f_enter_end = overlay._render_bar_transition_frame(layers, 1.0, mode="enter")
        f_exit_start = overlay._render_bar_transition_frame(layers, 0.0, mode="exit")
        bar_only = overlay.build_overlay_image(self.style, include_frame=False, **kwargs)
        static_strip = bar_only.crop((0, layers["band_top"], layers["cw"], layers["band_top"] + layers["band_h"]))
        self.assertEqual(f_enter_end.tobytes(), static_strip.tobytes())
        self.assertEqual(f_exit_start.tobytes(), static_strip.tobytes())

    def test_row_views_label_replaces_only_the_row2_label(self):
        kwargs = dict(
            rank=6, title="Time of Our Life", artist="DAY6", peak=6,
            release_date="2019.07.15", months_on_chart=1, views=195_291_594,
            ranked=True, view_sources="AUDIO:81,MV:19",
        )
        drawn = []
        real_draw = overlay._draw_baseline

        def _capture(draw, x, y, text, *args, **kw):
            drawn.append(text)
            return real_draw(draw, x, y, text, *args, **kw)

        with mock.patch.object(overlay, "_draw_baseline", side_effect=_capture):
            plain = overlay._build_bar_layers(self.style, **kwargs)
            plain_texts = list(drawn)
            drawn.clear()
            labeled = overlay._build_bar_layers(self.style, views_label="AUDIO VIEWS:", **kwargs)
        self.assertIn("VIEWS:", plain_texts)
        self.assertNotIn("AUDIO VIEWS:", plain_texts)
        self.assertIn("AUDIO VIEWS:", drawn)
        self.assertNotIn("VIEWS:", drawn)
        self.assertIn("195,291,594", drawn)

        self.assertEqual(
            overlay._build_bar_layers(self.style, views_label=None, **kwargs)["content_plane"].tobytes(),
            plain["content_plane"].tobytes(),
        )
        # Only Row 2 changes: Row 1 above it and Row 3 below it keep every pixel.
        diff = ImageChops.difference(plain["content_plane"], labeled["content_plane"]).getbbox()
        self.assertIsNotNone(diff)
        row3_top = labeled["view_sources_bar_bbox"][1]
        self.assertLess(diff[3], row3_top)
        title_font = overlay._font(self.style["font_bold"], self.style["title"]["fontsize"])
        self.assertGreater(diff[1], labeled["bar_top_l"] + sum(title_font.getmetrics()))

        widest = overlay._build_bar_layers(
            self.style, views_label="PERF VIEWS:", **{**kwargs, "views": 2_075_887_260},
        )
        self.assertLessEqual(widest["content_plane"].getbbox()[2], 855)

    def test_encode_song_and_transition_pass_view_sources_and_header_subtitle_on_ranked_shorts(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_clip = os.path.join(tmp, "raw.mp4")
            Path(raw_clip).write_bytes(b"fake")
            out_trans = os.path.join(tmp, "trans.mp4")
            captured_overlay = {}
            captured_anim = {}
            captured_frame = []

            def _fake_overlay(*args, **kwargs):
                captured_overlay.update(kwargs)
                return Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))

            def _fake_frame(*args, **kwargs):
                captured_frame.append(kwargs)
                return Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))

            def _fake_anim(*args, **kwargs):
                captured_anim.update(kwargs)
                return kwargs["out_path"], 1162

            with mock.patch.object(encoding, "build_overlay_image", side_effect=_fake_overlay), \
                 mock.patch.object(encoding, "build_frame_overlay_image", side_effect=_fake_frame), \
                 mock.patch.object(encoding, "render_bar_animation", side_effect=_fake_anim), \
                 mock.patch.object(encoding, "_effective_clip_duration", return_value=6.0), \
                 mock.patch.object(encoding, "_run_ffmpeg", return_value=None):
                encoding.encode_song(
                    self.style, raw_clip,
                    rank=1, title="WANNABE", artist="ITZY", peak=1, entry_type="",
                    views=1_257_963_881, release_date="2020.03.09", months_on_chart=1,
                    clips_dir=tmp, ranked=True, max_duration=6.0,
                    item_index=10, total_items=10,
                    header_title="4TH GEN GIRL GROUPS", header_subtitle="TOP 10",
                    header_date="DEC 2026",
                    view_sources="MV:49,PERF:22,AUDIO:17,DANCE:12,LIVE:<1",
                )
                self.assertEqual(captured_overlay.get("view_sources"), "MV:49,PERF:22,AUDIO:17,DANCE:12,LIVE:<1")
                self.assertEqual(captured_anim.get("view_sources"), "MV:49,PERF:22,AUDIO:17,DANCE:12,LIVE:<1")
                self.assertEqual(captured_frame[-1].get("header_subtitle"), "TOP 10")
                self.assertNotIn("views_label", captured_overlay)
                self.assertNotIn("views_label", captured_anim)

                captured_overlay.clear()
                captured_anim.clear()
                encoding.encode_song(
                    self.style, raw_clip,
                    rank=1, title="How You Like That", artist="BLACKPINK", peak=1, entry_type="",
                    views=2_075_887_260, release_date="2020.06.26", months_on_chart=1,
                    clips_dir=tmp, ranked=True, max_duration=6.0,
                    item_index=10, total_items=10, header_date="DEC 2026",
                    view_sources="PERF:52,MV:36,AUDIO:8,LIVE:4", views_label="PERF VIEWS:",
                )
                self.assertEqual(captured_overlay.get("views_label"), "PERF VIEWS:")
                self.assertEqual(captured_anim.get("views_label"), "PERF VIEWS:")

                captured_frame.clear()
                encoding.encode_transition(
                    raw_clip, raw_clip, 1080, 1920, 30, out_trans,
                    style=self.style, header_title="4TH GEN GIRL GROUPS",
                    header_subtitle="TOP 10", header_date="DEC 2026",
                    item_index_a=1, item_index_b=2, total_items=10,
                )
                # Static ranked header uses a single frame overlay (no dual counter crossfade).
                self.assertEqual(len(captured_frame), 1)
                self.assertEqual(captured_frame[0].get("header_subtitle"), "TOP 10")


_LADDER_ENTRIES = tuple(
    (rank, f"Artist {rank}", f"Song {rank}") for rank in range(10, 0, -1)
)


_CHRISTMAS_LINEUP = (
    (1, "Stray Kids", "Christmas EveL"),
    (2, "EXO", "Miracles in December (12월의 기적)"),
    (3, "TWICE", "Merry & Happy"),
    (4, "TWICE", "The Best Thing I Ever Did (올해 제일 잘한 일)"),
    (5, "GOT7", "Confession Song (고백송)"),
    (6, "Red Velvet X aespa", "Beautiful Christmas"),
    (7, "Girls' Generation-TTS", "Dear Santa"),
    (8, "NCT DREAM", "Candle Light (사랑한단 뜻이야)"),
    (9, "Davichi", "Everyday Christmas (매일 크리스마스)"),
    (10, "TAEYEON", "This Christmas"),
)


def _is_rose(px):
    return px[0] > 230 and px[1] < 80 and 90 < px[2] < 160 and px[3] > 50


class RankLadderTest(unittest.TestCase):
    """The open-loop rank ladder between the header and the MV of ranked 9:16 Shorts."""

    def setUp(self):
        self.style = overlay.load_style(config.TEMPLATES_DIR / "style_shorts_ranked.json")
        self.cfg = self.style["rank_ladder"]

    def _frame(self, style=None, entries=_LADDER_ENTRIES, active_rank=10, **kwargs):
        return overlay.build_frame_overlay_image(
            style or self.style, header_title="FEMALE SOLOISTS", header_subtitle="TOP 10",
            header_date="DEC 2026",
            rank_ladder={"entries": entries, "active_rank": active_rank}, **kwargs,
        )

    def test_slots_fill_two_columns_between_the_header_and_the_mv(self):
        rects = {rank: overlay.rank_ladder_slot_rect(self.cfg, rank) for rank in range(1, 11)}
        for rank, (x0, y0, x1, y1) in rects.items():
            self.assertGreaterEqual(x0, 84)
            self.assertLessEqual(x1, 996)
            self.assertGreaterEqual(y0, 400)
            self.assertLessEqual(y1, 586)
            self.assertEqual(y1 - y0, 34)
        header = self.style["header"]
        self.assertGreaterEqual(rects[1][1], header["y"] + header["height"] + 10)
        self.assertLessEqual(rects[5][3] + 14, self.style["video_frame"]["y"])
        # Ranks 1..5 run down the left column, 6..10 down the right.
        self.assertEqual(rects[1][:2], (84, 400))
        self.assertEqual(rects[5][3], 586)
        self.assertEqual(rects[6][1], 400)
        self.assertEqual(rects[6][2], 996)
        for rank in (2, 3, 4, 5, 7, 8, 9, 10):
            self.assertEqual(rects[rank][1] - rects[rank - 1][3], 4)
            self.assertEqual(rects[rank][0], rects[rank - 1][0])
        self.assertLess(rects[1][2], rects[6][0])

    def test_only_ranked_short_styles_with_ten_or_fewer_songs_get_a_ladder(self):
        self.assertTrue(overlay.rank_ladder_applies(self.style, 10))
        self.assertTrue(overlay.rank_ladder_applies(self.style, 3))
        self.assertFalse(overlay.rank_ladder_applies(self.style, 11))
        self.assertFalse(overlay.rank_ladder_applies(self.style, 0))
        for name in ("style_shorts.json", "style.json", "style_gen_acts.json"):
            with self.subTest(style=name):
                other = overlay.load_style(config.TEMPLATES_DIR / name)
                self.assertFalse(overlay.rank_ladder_applies(other, 10))
        off = copy.deepcopy(self.style)
        off["rank_ladder"]["enabled"] = False
        self.assertFalse(overlay.rank_ladder_applies(off, 10))

    def test_states_follow_play_order(self):
        states = overlay.rank_ladder_states(_LADDER_ENTRIES, 5)
        self.assertEqual({r for r, s in states.items() if s == "revealed"}, {10, 9, 8, 7, 6})
        self.assertEqual([r for r, s in states.items() if s == "active"], [5])
        self.assertEqual({r for r, s in states.items() if s == "unrevealed"}, {4, 3, 2, 1})
        forward = tuple(reversed(_LADDER_ENTRIES))
        states = overlay.rank_ladder_states(forward, 3)
        self.assertEqual({r for r, s in states.items() if s == "revealed"}, {1, 2})
        self.assertEqual(set(overlay.rank_ladder_states(_LADDER_ENTRIES, None).values()), {"unrevealed"})
        # Chart CSVs hand ranks over as text.
        text_entries = tuple((str(r), a, t) for r, a, t in _LADDER_ENTRIES)
        self.assertEqual(overlay.rank_ladder_states(text_entries, "5"), overlay.rank_ladder_states(_LADDER_ENTRIES, 5))
        self.assertEqual(
            self._frame(entries=text_entries, active_rank="5").tobytes(),
            self._frame(active_rank=5).tobytes(),
        )

    def test_ladder_ink_stays_in_its_box_and_leaves_the_rest_of_the_frame_unchanged(self):
        plain = overlay.build_frame_overlay_image(
            self.style, header_title="FEMALE SOLOISTS", header_subtitle="TOP 10", header_date="DEC 2026",
        )
        for active in (10, 5, 1):
            with self.subTest(active=active):
                img = self._frame(active_rank=active)
                self.assertEqual(ImageChops.difference(img, plain).getbbox(), (84, 400, 996, 586))
        # Without the ladder the space above the header and between the header and the MV stays empty.
        header = self.style["header"]
        self.assertIsNone(plain.crop((0, 0, 1080, header["y"])).getbbox())
        self.assertIsNone(plain.crop((0, header["y"] + header["height"], 1080, self.style["video_frame"]["y"] - 2)).getbbox())

    def test_frame_zero_shows_gold_ranks_and_the_active_outline(self):
        img = self._frame(active_rank=10)
        for rank in range(1, 10):
            x0, y0, x1, y1 = overlay.rank_ladder_slot_rect(self.cfg, rank)
            gold = [x for y in range(y0, y1) for x in range(x0, x0 + 70) if _is_gold(img.getpixel((x, y)))]
            self.assertTrue(gold, f"rank {rank} number is not gold before it plays")
        x0, y0, x1, y1 = overlay.rank_ladder_slot_rect(self.cfg, 10)
        self.assertTrue(_is_rose(img.getpixel(((x0 + x1) // 2, y0))))
        self.assertTrue(_is_rose(img.getpixel(((x0 + x1) // 2, y1 - 1))))
        x0, y0, x1, y1 = overlay.rank_ladder_slot_rect(self.cfg, 9)
        self.assertFalse(_is_rose(img.getpixel(((x0 + x1) // 2, y0))))

    def test_revealed_ranks_turn_warm_paper_and_later_ranks_stay_gold(self):
        img = self._frame(active_rank=1)
        for rank in range(2, 11):
            x0, y0, x1, y1 = overlay.rank_ladder_slot_rect(self.cfg, rank)
            gold = [x for y in range(y0, y1) for x in range(x0, x0 + 70) if _is_gold(img.getpixel((x, y)))]
            white = [
                x for y in range(y0, y1) for x in range(x0, x0 + 70)
                if min(img.getpixel((x, y))[:3]) > 225 and img.getpixel((x, y))[3] > 200
            ]
            self.assertEqual(gold, [], f"revealed rank {rank} is still gold")
            self.assertTrue(white, f"revealed rank {rank} is not white")

    def test_names_start_at_one_x_in_every_row_and_long_names_never_leave_the_pill(self):
        probe = copy.deepcopy(self.style)
        probe["rank_ladder"]["placeholder"] = "---"
        probe["rank_ladder"]["placeholder_color"] = [0, 255, 0]
        probe["rank_ladder"]["active_text_color"] = [0, 255, 0]
        long_entries = list(_LADDER_ENTRIES)
        long_entries[5] = (5, "아이유 IU with a Very Long Featured Guest Credit", "Love wins all (Remastered Edition)")
        img = self._frame(probe, entries=tuple(long_entries), active_rank=5)
        pad_r = self.cfg["pad_right"]

        def green_xs(rank):
            x0, y0, x1, y1 = overlay.rank_ladder_slot_rect(self.cfg, rank)
            return [
                x for y in range(y0, y1) for x in range(x0, x1)
                if (lambda p: p[1] > 150 and p[0] < 100 and p[2] < 100)(img.getpixel((x, y)))
            ]

        lefts = {rank: min(green_xs(rank)) for rank in (1, 2, 3, 4)}
        self.assertEqual(len(set(lefts.values())), 1, lefts)
        x0, _, x1, _ = overlay.rank_ladder_slot_rect(self.cfg, 5)
        active = green_xs(5)
        # Ink edges of different glyphs land within a pixel of the shared text x.
        self.assertLessEqual(abs(min(active) - lefts[1]), 1)
        self.assertLessEqual(max(active), x1 - pad_r)

    def test_revealed_rows_show_artist_and_song_by_default_and_stay_inside_each_pill(self):
        self.assertEqual(self.cfg["revealed_text"], "artist_song")
        probe = copy.deepcopy(self.style)
        probe["rank_ladder"]["revealed_text_color"] = [0, 255, 0]
        artist_probe = copy.deepcopy(self.style)
        artist_probe["rank_ladder"]["revealed_text"] = "artist"
        long_entries = tuple(
            (r, f"Artist With A Long Name {r}", f"A Very Long Song Title Number {r}") for r in range(10, 0, -1)
        )
        img = self._frame(probe, entries=long_entries, active_rank=1)
        self.assertNotEqual(
            self._frame(entries=long_entries, active_rank=1).tobytes(),
            self._frame(artist_probe, entries=long_entries, active_rank=1).tobytes(),
        )
        # Same artist on several rows still reads as different songs.
        same_artist = tuple((r, "BABYMONSTER", f"Song {r}") for r in range(10, 0, -1))
        a, b = (overlay.rank_ladder_slot_rect(self.cfg, rank) for rank in (2, 3))
        name = lambda img, r: img.crop((r[0] + 80, r[1], r[2], r[3])).tobytes()
        shown = self._frame(entries=same_artist, active_rank=1)
        self.assertNotEqual(name(shown, a), name(shown, b))
        artist_only = self._frame(artist_probe, entries=same_artist, active_rank=1)
        self.assertEqual(name(artist_only, a), name(artist_only, b))
        self.assertNotEqual(img.tobytes(), artist_only.tobytes())
        for rank in range(2, 11):
            x0, y0, x1, y1 = overlay.rank_ladder_slot_rect(self.cfg, rank)
            xs = [
                x for y in range(y0, y1) for x in range(x0, x1)
                if (lambda p: p[1] > 150 and p[0] < 100 and p[2] < 100)(img.getpixel((x, y)))
            ]
            self.assertTrue(xs)
            self.assertLessEqual(max(xs), x1 - self.cfg["pad_right"])

    def _shown_rows(self, entries, active_rank):
        """The ladder text drawn for each row, with its font size, in rank order."""
        drawn = []
        real = overlay._draw_fixed_centered_text

        def spy(draw, x, cy, text, font, color, **kwargs):
            drawn.append((text, font.size))
            return real(draw, x, cy, text, font, color, **kwargs)

        with mock.patch.object(overlay, "_draw_fixed_centered_text", spy):
            overlay.draw_rank_ladder(Image.new("RGBA", (1080, 1920)), self.style, entries, active_rank)
        return [row for row in drawn if not row[0].startswith("#")]

    def test_long_bilingual_titles_drop_their_subtitle_before_any_cut(self):
        entries = tuple(sorted(_CHRISTMAS_LINEUP, key=lambda e: -e[0]))
        rows = self._shown_rows(entries, active_rank=1)
        self.assertEqual(len(rows), 10)
        for text, _ in rows:
            self.assertFalse(text.endswith(("…", "...")), rows)
            self.assertNotIn("(", text.replace("(고백송)", ""), rows)
        shown = [text for text, _ in rows]
        self.assertIn("EXO - Miracles in December", shown)
        self.assertIn("Red Velvet X aespa - Beautiful Christmas", shown)
        self.assertIn("Davichi - Everyday Christmas", shown)
        # A bilingual title that fits whole keeps its Korean title.
        self.assertEqual(self._shown_rows(((5, "GOT7", "Confession Song (고백송)"),), 5)[0][0],
                         "GOT7 - Confession Song (고백송)")

    def test_titles_that_fit_whole_keep_their_full_size(self):
        size = self.cfg["text_fontsize"]
        self.assertEqual(self._shown_rows(_LADDER_ENTRIES, active_rank=1),
                         [(f"Artist {rank} - Song {rank}", size) for rank in range(1, 11)])

    def test_ladder_title_variants_drop_trailing_parentheticals_one_at_a_time(self):
        variants = overlay._ladder_title_variants
        self.assertEqual(variants("Candle Light (사랑한단 뜻이야)"), ["Candle Light (사랑한단 뜻이야)", "Candle Light"])
        self.assertEqual(variants("Song (Korean) (Remix)"), ["Song (Korean) (Remix)", "Song (Korean)", "Song"])
        self.assertEqual(variants("Merry & Happy"), ["Merry & Happy"])
        self.assertEqual(variants("(G)I-DLE Song"), ["(G)I-DLE Song"])
        # A title that is only a parenthetical is kept.
        self.assertEqual(variants("(Untitled)"), ["(Untitled)"])

    def test_ladder_text_has_no_em_dash(self):
        cfg_text = (config.TEMPLATES_DIR / "style_shorts_ranked.json").read_text(encoding="utf-8")
        self.assertNotIn("\u2014", cfg_text)
        self.assertNotIn("\u2014", self.cfg["placeholder"] + self.cfg["separator"])

    def test_styles_without_a_ladder_ignore_ladder_input(self):
        for name in ("style_shorts.json",):
            other = overlay.load_style(config.TEMPLATES_DIR / name)
            plain = overlay.build_frame_overlay_image(
                other, header_title="FEMALE SOLOISTS", header_subtitle="TOP 10", header_date="DEC 2026",
            )
            with_ladder = self._frame(other, active_rank=5)
            self.assertIsNone(ImageChops.difference(plain, with_ladder.convert(plain.mode)).getbbox())
        # Eleven songs do not fit the ladder.
        eleven = ((11, "Artist 11", "Song 11"), *_LADDER_ENTRIES)
        plain = overlay.build_frame_overlay_image(
            self.style, header_title="FEMALE SOLOISTS", header_subtitle="TOP 10", header_date="DEC 2026",
        )
        self.assertIsNone(ImageChops.difference(plain, self._frame(entries=eleven, active_rank=5)).getbbox())

    def test_encode_song_and_transition_hand_the_ladder_state_to_the_frame_overlay(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_clip = os.path.join(tmp, "raw.mp4")
            Path(raw_clip).write_bytes(b"fake")
            frames = []

            def _fake_frame(*args, **kwargs):
                frames.append(kwargs)
                return Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))

            blank = lambda *a, **kw: Image.new("RGBA", (8, 8), (0, 0, 0, 0))
            with mock.patch.object(encoding, "build_overlay_image", side_effect=blank), \
                 mock.patch.object(encoding, "build_frame_overlay_image", side_effect=_fake_frame), \
                 mock.patch.object(encoding, "render_bar_animation", side_effect=lambda *a, **kw: (kw["out_path"], 1162)), \
                 mock.patch.object(encoding, "_effective_clip_duration", return_value=6.0), \
                 mock.patch.object(encoding, "_run_ffmpeg", return_value=None):
                encoding.encode_song(
                    self.style, raw_clip, rank=5, title="Song 5", artist="Artist 5", peak=5, entry_type="",
                    views=1, release_date="2026.01.01", months_on_chart=1, clips_dir=tmp,
                    head_trim=0.4, tail_trim=0.4, max_duration=6.0,
                    item_index=6, total_items=10, header_date="DEC 2026",
                    rank_ladder=_LADDER_ENTRIES,
                )
                self.assertEqual(frames[-1]["rank_ladder"], {"entries": _LADDER_ENTRIES, "active_rank": 5})

                frames.clear()
                encoding.encode_transition(
                    raw_clip, raw_clip, 1080, 1920, 30, os.path.join(tmp, "trans.mp4"),
                    style=self.style, header_date="DEC 2026",
                    item_index_a=6, item_index_b=7, total_items=10,
                    rank_ladder=_LADDER_ENTRIES, ladder_ranks=(5, 4),
                )
                # The ladder crossfades from rank 5 active to rank 4 active.
                self.assertEqual([f["rank_ladder"]["active_rank"] for f in frames], [5, 4])

                frames.clear()
                encoding.encode_song(
                    self.style, raw_clip, rank=5, title="Song 5", artist="Artist 5", peak=5, entry_type="",
                    views=1, release_date="2026.01.01", months_on_chart=1, clips_dir=tmp,
                    head_trim=0.4, tail_trim=0.4, max_duration=6.0,
                    item_index=6, total_items=10, header_date="DEC 2026",
                )
                self.assertNotIn("rank_ladder", frames[-1])


class LoopSeamBarHoldTest(unittest.TestCase):
    """The last clip of a hard-loop Short holds its bar to the final frame; other clips still exit."""

    def _timeline(self, style_file, head_trim, tail_trim):
        style = overlay.load_style(config.TEMPLATES_DIR / style_file)
        with tempfile.TemporaryDirectory() as tmp:
            raw_clip = os.path.join(tmp, "raw.mp4")
            Path(raw_clip).write_bytes(b"fake")
            blank = lambda *a, **kw: Image.new("RGBA", (8, 8), (0, 0, 0, 0))
            with mock.patch.object(encoding, "build_overlay_image", side_effect=blank), \
                 mock.patch.object(encoding, "build_frame_overlay_image", side_effect=blank), \
                 mock.patch.object(encoding, "render_bar_animation", side_effect=lambda *a, **kw: (kw["out_path"], 1162)), \
                 mock.patch.object(encoding, "_effective_clip_duration", return_value=6.0), \
                 mock.patch.object(encoding, "_run_ffmpeg", return_value=None) as run_ffmpeg:
                encoding.encode_song(
                    style, raw_clip, rank=1, title="Song", artist="Artist", peak=1, entry_type="",
                    views=1, release_date="2026.01.01", months_on_chart=1, clips_dir=tmp,
                    head_trim=head_trim, tail_trim=tail_trim, max_duration=6.0,
                    item_index=10, total_items=10, header_date="DEC 2026",
                )
        args = run_ffmpeg.call_args.args[2]
        # (total_frames, in_start, in_end, out_start, out_end)
        return style, (args[9], args[11], args[12], args[13], args[14])

    def _expected_exit(self, style, total, tail_trim):
        fps = style["canvas"]["fps"]
        tr = style["transition"]
        trail = 0 if tail_trim else round(tr["duration"] * fps)
        out_end = total - trail
        return out_end - max(1, round(tr["overlay_exit_duration"] * fps)), out_end

    def test_only_the_ranked_hard_loop_style_loops_hard(self):
        self.assertTrue(shorts_intro.loops_hard(overlay.load_style(config.TEMPLATES_DIR / "style_shorts_ranked.json")))
        for name in ("style_shorts.json", "style.json"):
            self.assertFalse(shorts_intro.loops_hard(overlay.load_style(config.TEMPLATES_DIR / name)))
        self.assertFalse(shorts_intro.loops_hard({"cold_open": {"intro": False}}))
        self.assertFalse(shorts_intro.loops_hard({"cold_open": {"intro": True, "video_fade_out": 0.0}}))

    def test_final_clip_of_a_hard_loop_short_keeps_its_bar_through_the_last_frame(self):
        _, (total, in_start, in_end, out_start, out_end) = self._timeline("style_shorts_ranked.json", 0.4, 0.0)
        self.assertEqual(total, 168)
        self.assertEqual((in_start, in_end), (0, 15))
        self.assertEqual((out_start, out_end), (total, total))

        fg = overlay.build_song_filter_complex(
            1080, 1920, 30, total, 1162, in_start, in_end, out_start, out_end,
            style={"layout": "vertical_stack", "canvas": {"width": 1080, "height": 1920}, "video_frame": {}},
        )
        self.assertIn(f"enable='between(n,15,{total - 1})':eof_action=repeat:format=auto[v2]", fg)
        self.assertIn("[v2]null[vout]", fg)
        self.assertIn("[barout]nullsink", fg)
        self.assertNotIn("[v2][barout]overlay", fg)

    def test_earlier_hard_loop_clips_still_exit_normally(self):
        style, (total, _, _, out_start, out_end) = self._timeline("style_shorts_ranked.json", 0.4, 0.4)
        self.assertEqual(total, 168 - 12)
        self.assertEqual((out_start, out_end), self._expected_exit(style, total, 0.4))
        self.assertEqual((out_start, out_end), (146, 156))
        # The opening clip only skips its entrance.
        style, (total, in_start, in_end, out_start, out_end) = self._timeline("style_shorts_ranked.json", 0.0, 0.4)
        self.assertEqual((in_start, in_end), (0, 0))
        self.assertEqual((out_start, out_end), self._expected_exit(style, total, 0.4))

        fg = overlay.build_song_filter_complex(1920, 1080, 30, 156, 813, 0, 22, 141, 156)
        self.assertIn("enable='between(n,22,140)':eof_action=pass:format=auto[v2]", fg)
        self.assertIn("[v2][barout]overlay=x=0:y=813:eof_action=pass:format=auto[vout]", fg)
        self.assertNotIn("nullsink", fg)

    def test_final_clips_of_other_styles_keep_their_exit_and_bare_tail(self):
        for name in ("style_shorts.json", "style.json"):
            with self.subTest(style=name):
                style, (total, _, _, out_start, out_end) = self._timeline(name, 0.4, 0.0)
                self.assertEqual((out_start, out_end), self._expected_exit(style, total, 0.0))
                self.assertLess(out_end, total)


if __name__ == "__main__":
    unittest.main()
