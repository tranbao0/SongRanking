"""
Tests for the 2006-2026 Top 10 by year 16:9 visuals:
- Year Chapter Card overlay renderer and timing/geometry guarantees.
- Persistent year tag and retrospective Row 2 in the 16:9 lower-third bar.
- 16:9 multi-year marathon thumbnail copy, layout, and JPEG ceiling.
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

from . import context
from render import bookends, overlay, thumbnail
from shared import config

_TEST_CONTEXT = context


class YearChapterCardTest(unittest.TestCase):
    def test_timing_phases_enter_hold_exit_and_transparent_boundaries(self):
        cw, ch = 1280, 720
        layers = bookends.build_year_card_layers(2012, cw=cw, ch=ch)

        f_neg = bookends.render_year_card_frame(layers, -0.05)
        f_enter_early = bookends.render_year_card_frame(layers, 0.12)
        f_enter_late = bookends.render_year_card_frame(layers, 0.32)
        f_hold_start = bookends.render_year_card_frame(layers, 0.45)
        f_hold_mid = bookends.render_year_card_frame(layers, 1.25)
        f_hold_end = bookends.render_year_card_frame(layers, 2.04)
        f_exit_mid = bookends.render_year_card_frame(layers, 2.28)
        f_end = bookends.render_year_card_frame(layers, 2.50)

        self.assertEqual(int(np.array(f_neg)[:, :, 3].max()), 0)
        self.assertEqual(int(np.array(f_end)[:, :, 3].max()), 0)

        a_early = float(np.array(f_enter_early)[:, :, 3].mean())
        a_late = float(np.array(f_enter_late)[:, :, 3].mean())
        a_hold = float(np.array(f_hold_mid)[:, :, 3].mean())
        a_exit = float(np.array(f_exit_mid)[:, :, 3].mean())
        self.assertLess(a_early, a_late)
        self.assertLess(a_late, a_hold)
        self.assertLess(a_exit, a_hold)

        # Static 1.60 s hold is pixel-identical across [0.45, 2.05).
        self.assertEqual(f_hold_start.tobytes(), f_hold_mid.tobytes())
        self.assertEqual(f_hold_mid.tobytes(), f_hold_end.tobytes())

        # Right side of the frame stays completely transparent so MV footage shows unobstructed.
        hold_arr = np.array(f_hold_mid)
        self.assertEqual(int(hold_arr[:, 640:, 3].max()), 0)

    def test_slab_language_palette_translucency_and_margins(self):
        cw, ch = 1920, 1080
        layers = bookends.build_year_card_layers(2006, cw=cw, ch=ch)
        frame = bookends.render_year_card_frame(layers, 1.25)
        arr = np.array(frame)
        alpha = arr[:, :, 3]

        # Gold left spine is opaque flat #FFC72E.
        spine_px = arr[ch // 2, 4]
        self.assertEqual(tuple(int(v) for v in spine_px), (255, 199, 46, 255))

        # Diagonal Broadcast Cyan edge is opaque #00E5FF along the slant.
        for sample_y in (180, 540, 900):
            cx = int(round(bookends._intro_slab_edge_x(sample_y, cw, ch)))
            r, g, b, a = (int(v) for v in arr[sample_y, cx])
            self.assertEqual(a, 255)
            self.assertLess(r, 35)
            self.assertGreater(g, 200)
            self.assertGreater(b, 220)

        # Translucent Royal Cobalt fill fades from ~78% on left to ~52% near diagonal edge.
        row_y = int(round(0.92 * ch))
        left_a = float(np.median(alpha[row_y - 4:row_y + 4, 40:90]))
        right_a = float(np.median(alpha[row_y - 4:row_y + 4, 620:670]))
        self.assertGreater(left_a, 180.0)
        self.assertLess(left_a, 215.0)
        self.assertGreater(right_a, 125.0)
        self.assertLess(right_a, 165.0)
        self.assertGreater(left_a - right_a, 35.0)

        # Measured text boxes stay strictly between the gold spine and the cyan diagonal edge.
        boxes = layers["boxes"]
        self.assertEqual(set(boxes.keys()), {"kicker", "rule", "year"})
        spine_w = max(4, int(round(bookends._SPINE_WIDTH_FRAC * cw)))
        for key, (x0, y0, x1, y1) in boxes.items():
            inner_cyan = bookends._intro_slab_edge_x(y1, cw, ch) - (bookends._CYAN_EDGE_REF_PX * 0.6)
            self.assertGreaterEqual(x0, spine_w + 40, key)
            self.assertLessEqual(x1, inner_cyan - 28, key)
            self.assertGreater(y0, int(0.15 * ch), key)
            self.assertLess(y1, int(0.85 * ch), key)

        # Kicker ink is Gold and year ink is Pure White at full opacity.
        kx0, ky0, kx1, ky1 = boxes["kicker"]
        kpatch = arr[ky0:ky1, kx0:kx1]
        gold_ink = (kpatch[:, :, 3] == 255) & (kpatch[:, :, 0] > 240) & (kpatch[:, :, 1] > 185) & (kpatch[:, :, 2] < 70)
        self.assertGreater(int(gold_ink.sum()), 200)

        yx0, yy0, yx1, yy1 = boxes["year"]
        ypatch = arr[yy0:yy1, yx0:yx1]
        white_ink = (ypatch[:, :, 3] == 255) & (ypatch[:, :, 0] > 245) & (ypatch[:, :, 1] > 245) & (ypatch[:, :, 2] > 245)
        self.assertGreater(int(white_ink.sum()), 5000)

    def test_years_2006_to_2026_keep_identical_slab_and_vertical_alignment(self):
        cw, ch = 1280, 720
        l2006 = bookends.build_year_card_layers(2006, cw=cw, ch=ch)
        l2012 = bookends.build_year_card_layers(2012, cw=cw, ch=ch)
        l2026 = bookends.build_year_card_layers(2026, cw=cw, ch=ch)

        self.assertEqual(l2006["slab_patch"].tobytes(), l2012["slab_patch"].tobytes())
        self.assertEqual(l2006["slab_patch"].tobytes(), l2026["slab_patch"].tobytes())
        self.assertEqual(l2006["boxes"]["kicker"], l2026["boxes"]["kicker"])
        self.assertEqual(l2006["boxes"]["rule"], l2026["boxes"]["rule"])
        self.assertEqual(l2006["boxes"]["year"][0], l2026["boxes"]["year"][0])
        self.assertLessEqual(abs(l2006["boxes"]["year"][1] - l2026["boxes"]["year"][1]), 1)

    def test_overlay_helper_is_pure_and_matches_layer_renderer(self):
        cw, ch = 1280, 720
        direct = bookends.render_year_card_overlay(2012, (cw, ch), 1.25)
        built = bookends.render_year_card_frame(bookends.build_year_card_layers(2012, cw=cw, ch=ch), 1.25)
        self.assertEqual(direct.size, (cw, ch))
        self.assertEqual(direct.mode, "RGBA")
        self.assertEqual(direct.tobytes(), built.tobytes())

        # Compositing onto a clip frame never mutates the caller's source image.
        src = Image.new("RGB", (cw, ch), (40, 80, 120))
        src_bytes = src.tobytes()
        comp = Image.alpha_composite(src.convert("RGBA"), direct)
        self.assertEqual(src.tobytes(), src_bytes)
        self.assertEqual(comp.size, (cw, ch))

    def test_rejects_empty_year(self):
        with self.assertRaises(ValueError):
            bookends.build_year_card_layers("   ")


class YearTagLowerThirdBarTest(unittest.TestCase):
    def setUp(self):
        self.style = overlay.load_style(config.TEMPLATES_DIR / "style.json")

    def test_year_tag_geometry_framing_and_zero_shift_invariance(self):
        cases = [
            (
                "2006", 10, "This Love", "BIGBANG", "2006.08.28", 4_470_000,
                "MV:78,AUDIO:21,LIVE:<1",
            ),
            (
                "2012", 1, "GANGNAM STYLE (강남스타일)", "PSY", "2012.07.15", 6_550_990_000,
                "MV:89,LIVE:6,AUDIO:4,PERF:1",
            ),
            (
                "2026", 1,
                "It's Me (Extended Retrospective Remix With Very Long Korean Subtitle 긴 한국어 부제)",
                "ILLIT", "2026.04.30", 543_670_000,
                "MV:54,PERF:22,AUDIO:16,DANCE:6,LIVE:2",
            ),
        ]
        rendered = [
            overlay._build_bar_layers(
                self.style,
                rank=rank,
                title=title,
                artist=artist,
                peak=rank,
                release_date=rel,
                months_on_chart=1,
                views=views,
                views_gained=999_999,
                rank_change="↑5",
                ranked=False,
                view_sources=vs,
                chart_year=yr,
            )
            for (yr, rank, title, artist, rel, views, vs) in cases
        ]

        ref = rendered[0]
        ref_base = np.array(ref["base_plane"])
        bar_cfg = self.style["bar"]
        ch = self.style["canvas"]["height"]
        expected_bar_top = ch - bar_cfg["bottom_margin"] - bar_cfg["solid_height"]
        self.assertEqual(ref["band_top"], expected_bar_top - bar_cfg["fade_height"])
        self.assertEqual(ref["bar_bottom_l"] - ref["bar_top_l"], bar_cfg["solid_height"])
        self.assertIsNone(ref["movement_lane"])
        self.assertIsNotNone(ref["year_tag_bbox"])

        # Year tag aligns horizontally with the fixed rank cell and uses flat gold + cyan + cobalt framing.
        tx0, ty0, tx1, ty1 = ref["year_tag_bbox"]
        self.assertGreater(tx0, bar_cfg["spine_width"] + 10)
        self.assertLess(tx1, ref["outer_divider_x"] - 10)
        self.assertGreater(ty0, expected_bar_top + 20)
        self.assertLess(ty1, ref["rank_center_y"] - 20)

        local_y0 = ty0 - ref["band_top"]
        local_y1 = ty1 - ref["band_top"]
        c_arr = np.array(ref["content_plane"])
        # Left accent bar is flat Gold (#FFC72E).
        gold_px = c_arr[(local_y0 + local_y1) // 2, tx0 + 2]
        self.assertEqual(tuple(int(v) for v in gold_px), (255, 199, 46, 255))
        # Top and right framing rails are flat Broadcast Cyan (#00E5FF).
        cyan_top = c_arr[local_y0, (tx0 + tx1) // 2]
        cyan_right = c_arr[(local_y0 + local_y1) // 2, tx1 - 1]
        self.assertEqual(tuple(int(v) for v in cyan_top[:3]), (0, 229, 255))
        self.assertEqual(tuple(int(v) for v in cyan_right[:3]), (0, 229, 255))
        # Interior plate is flat Royal Cobalt (#13245E).
        cobalt_px = c_arr[local_y0 + 5, tx0 + 10]
        self.assertEqual(tuple(int(v) for v in cobalt_px[:3]), (19, 36, 94))

        # Zero-pixel shift invariance across all three songs.
        views_starts = []
        views_ys = []
        for item in rendered:
            self.assertTrue(np.array_equal(np.array(item["base_plane"]), ref_base))
            self.assertEqual(item["year_tag_bbox"], ref["year_tag_bbox"])
            self.assertEqual(item["rank_center_y"], ref["rank_center_y"])
            self.assertEqual(item["outer_divider_x"], ref["outer_divider_x"])
            self.assertEqual(item["text_x"], ref["text_x"])
            self.assertEqual(item["max_right_x"], ref["max_right_x"])

            # All content stays strictly left of max_right_x.
            arr = np.array(item["content_plane"])
            self.assertEqual(int(arr[:, item["max_right_x"] + 8:, 3].max()), 0)

            # Row 2 gold VIEWS digits start at the exact same tabular x and y baseline.
            r_ch, g_ch, b_ch, a_ch = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2], arr[:, :, 3]
            gold_views = (a_ch > 200) & (r_ch > 240) & (g_ch > 200) & (b_ch < 30)
            gold_views[:, : item["text_x"] + 300] = False
            gold_views[item["bar_top_l"] + 160:, :] = False
            ys, xs = np.where(gold_views)
            self.assertGreater(len(xs), 20)
            views_starts.append(int(xs.min()))
            views_ys.append(int(ys.min()))

            # Row 3 View Sources cyan bar is present below Row 2.
            row3_band = arr[item["bar_top_l"] + 170: item["bar_bottom_l"], item["text_x"]: item["max_right_x"]]
            cyan_vs = (row3_band[:, :, 3] == 255) & (row3_band[:, :, 0] < 20) & (row3_band[:, :, 1] > 210) & (row3_band[:, :, 2] > 235)
            self.assertGreater(int(cyan_vs.sum()), 100)

        self.assertLessEqual(max(views_starts) - min(views_starts), 4)
        self.assertLessEqual(max(views_ys) - min(views_ys), 1)

    def test_retrospective_row2_omits_peak_months_delta_movement_and_badge(self):
        drawn_texts = []
        real_text = ImageDraw.ImageDraw.text

        def record_text(draw_self, xy, text, *args, **kwargs):
            drawn_texts.append(text)
            return real_text(draw_self, xy, text, *args, **kwargs)

        with mock.patch.object(ImageDraw.ImageDraw, "text", record_text):
            img = overlay.build_overlay_image(
                self.style,
                rank=1,
                title="GANGNAM STYLE (강남스타일)",
                artist="PSY",
                peak=1,
                release_date="2012.07.15",
                months_on_chart=173,
                views=6_550_990_000,
                entry_type="highest_increase",
                views_gained=12_345_678,
                rank_change="↑4",
                ranked=False,
                view_sources="MV:89,AUDIO:11",
                chart_year=2012,
            )

        joined = " ".join(drawn_texts)
        self.assertIn("2012", drawn_texts)
        self.assertIn("RELEASED:", drawn_texts)
        self.assertIn("2012.07.15", drawn_texts)
        self.assertIn("VIEWS:", drawn_texts)
        self.assertIn("6,550,990,000", drawn_texts)
        self.assertNotIn("PEAK:", joined)
        self.assertNotIn("MONTHS ON CHARTS:", joined)
        self.assertNotIn("12,345,678", joined)
        self.assertNotIn("HIGHEST", joined)
        self.assertNotIn("INCREASE", joined)

        # Badge zone on the right contains no circular badge seal.
        _, bx, by = overlay.badge_geometry(self.style)
        arr = np.array(img)
        above_bar = arr[max(0, by): self.style["canvas"]["height"] - self.style["bar"]["bottom_margin"] - self.style["bar"]["solid_height"] - self.style["bar"]["fade_height"] - 4, bx:]
        self.assertEqual(int(above_bar[:, :, 3].max()), 0)

    def test_other_charts_bars_stay_pixel_identical_without_chart_year(self):
        for label, kwargs in (
            (
                "ranked_alltime",
                dict(
                    rank=26, title="Blood Sweat & Tears (피 땀 눈물)", artist="BTS",
                    peak=15, release_date="2016.10.10", months_on_chart=122,
                    views=1_236_210_000, entry_type="highest_jump", views_gained=2_345_678,
                    rank_change="↑3", ranked=True, view_sources="MV:71,AUDIO:20,PERF:9",
                ),
            ),
            (
                "unranked_weekly",
                dict(
                    rank=1, title="Supernova", artist="aespa",
                    peak="", release_date="2024.05.13", months_on_chart="",
                    views=0, entry_type="", views_gained=None,
                    rank_change="", ranked=False,
                ),
            ),
        ):
            with self.subTest(label=label):
                default_img = overlay.build_overlay_image(self.style, **kwargs)
                none_img = overlay.build_overlay_image(self.style, **kwargs, chart_year=None)
                empty_img = overlay.build_overlay_image(self.style, **kwargs, chart_year="")
                self.assertEqual(default_img.tobytes(), none_img.tobytes())
                self.assertEqual(default_img.tobytes(), empty_img.tobytes())

    def test_transition_frames_settle_pixel_identically_to_static_hold_with_year_tag(self):
        layers = overlay._build_bar_layers(
            self.style,
            rank=10,
            title="This Love",
            artist="BIGBANG",
            peak="",
            release_date="2006.08.28",
            months_on_chart="",
            views=4_470_000,
            ranked=False,
            view_sources="MV:78,AUDIO:22",
            chart_year=2006,
        )
        hold = layers["base_plane"].copy()
        hold.alpha_composite(layers["content_plane"], (0, 0))
        enter_end = overlay._render_bar_transition_frame(layers, 1.0, mode="enter")
        exit_start = overlay._render_bar_transition_frame(layers, 0.0, mode="exit")
        self.assertEqual(enter_end.tobytes(), hold.tobytes())
        self.assertEqual(exit_start.tobytes(), hold.tobytes())


class MarathonThumbnailTest(unittest.TestCase):
    def test_resolve_chart_copy_for_2006_2026_marathon_and_general_multi_year(self):
        rows_210 = [
            {"rank": str(i + 1), "url": f"https://youtu.be/vid{i:08d}", "last_views": str(10_000 - i)}
            for i in range(210)
        ]
        copy_obj = thumbnail.resolve_chart_copy("kpop_top10_by_year_2006_2026", rows_210)
        self.assertEqual(copy_obj.kicker, "ALL-TIME CHART")
        self.assertEqual(copy_obj.title_lines, ("TOP 10", "K-POP SONGS", "EVERY YEAR"))
        self.assertEqual(copy_obj.date_label, "2006 - 2026")
        self.assertEqual(copy_obj.subtitle, "210 SONGS")
        self.assertNotIn("\u2014", copy_obj.date_label)

        # Empty rows fall back to the full year-range * limit song count.
        empty_copy = thumbnail.resolve_chart_copy("kpop_top10_by_year_2006_2026", [])
        self.assertEqual(empty_copy.subtitle, "210 SONGS")
        self.assertEqual(empty_copy.date_label, "2006 - 2026")

        # General release_years chart definitions inherit the same layout copy rules.
        custom_def = {"name": "jpop_yearly_comp", "genre": "jpop", "release_years": (2010, 2020), "limit": 5}
        with mock.patch.object(thumbnail.charts, "load_definition", return_value=custom_def):
            jpop_copy = thumbnail.resolve_chart_copy("jpop_yearly_comp", [])
        self.assertEqual(
            jpop_copy,
            thumbnail.ThumbnailCopy("ALL-TIME CHART", ("TOP 5", "J-POP SONGS", "EVERY YEAR"), "2010 - 2020", "55 SONGS"),
        )

    def test_rendered_marathon_thumbnail_dimensions_margins_uniform_titles_and_size_cap(self):
        rows_210 = [{"rank": str(i + 1), "url": f"https://youtu.be/vid{i:08d}"} for i in range(210)]
        copy_obj = thumbnail.resolve_chart_copy("kpop_top10_by_year_2006_2026", rows_210)
        hero = Image.new("RGB", (1280, 720), (195, 95, 70))

        img, boxes = thumbnail.render_thumbnail_image(copy_obj, hero)
        self.assertEqual(img.size, (1280, 720))

        # Every slab element stays cleanly between the gold left spine and cyan diagonal edge.
        for key in ("kicker", "rule", "title_0", "title_1", "title_2", "date_badge", "subtitle"):
            self.assertIn(key, boxes)
            x0, y0, x1, y1 = boxes[key]
            inner_cyan_x = thumbnail.slab_right_x(y1) - (thumbnail.CYAN_EDGE_WIDTH / 2.0)
            self.assertGreaterEqual(x0, thumbnail.GOLD_SPINE_WIDTH + 20, key)
            self.assertLessEqual(x1, inner_cyan_x - 20, key)

        # All three title lines share uniform cap height (allowing normal round-glyph overshoot).
        heights = [boxes[f"title_{i}"][3] - boxes[f"title_{i}"][1] for i in range(3)]
        self.assertLessEqual(max(heights) - min(heights), 4, f"Uneven title heights: {heights}")

        # Gold date strip text sits dead-centered inside its flat gold box.
        arr = np.array(img)
        gx0, gy0, gx1, gy1 = boxes["date_badge"]
        patch = arr[gy0:gy1, gx0:gx1]
        dark_ink = (patch[:, :, 0] < 60) & (patch[:, :, 1] < 60) & (patch[:, :, 2] < 80)
        dys, dxs = np.where(dark_ink)
        self.assertGreater(len(dxs), 50)
        self.assertLessEqual(abs((int(dxs.min()) + int(dxs.max())) / 2.0 - (gx1 - gx0) / 2.0), 2.5)
        self.assertLessEqual(abs((int(dys.min()) + int(dys.max())) / 2.0 - (gy1 - gy0) / 2.0), 2.5)

        # Single hero panel right of the diagonal cyan edge displays the hero footage cleanly.
        for sx in (680, 920, 1140):
            r, g, b = img.getpixel((sx, 360))
            self.assertGreater(r, 175)

        # Encoded JPEG stays well under the 2 MB YouTube ceiling.
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "thumb.jpg"
            thumbnail.save_thumbnail_jpeg(img, out)
            size_bytes = out.stat().st_size
            self.assertGreater(size_bytes, 10_000)
            self.assertLessEqual(size_bytes, thumbnail.MAX_THUMBNAIL_BYTES)


if __name__ == "__main__":
    unittest.main()
