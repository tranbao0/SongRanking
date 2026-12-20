"""
Tests for the 2006-2026 Top 10 by year 16:9 visuals:
- Year Chapter Card overlay renderer and timing/geometry guarantees.
- Persistent year tag and retrospective Row 2 in the 16:9 lower-third bar.
- 16:9 multi-year marathon thumbnail copy, layout, and JPEG ceiling.
"""

import hashlib
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

from . import context
from render import bookends, overlay, thumbnail
from shared import config

_TEST_CONTEXT = context

_BASELINE_BAR_SHA256 = {
    "style_gen_acts|enter|0.1": "2007be944c7e6bbe5ff0fe360cbc318d2cd02a850bfccba4d8f7e0f5bba4db49",
    "style_gen_acts|enter|0.5": "ef0fae700e1a88ca193292f6407d3531b8c41864b8e5d6de34d5ba2c7936e3cd",
    "style_gen_acts|enter|0.9": "8ed280fea8aa987b6bfa87f6ed4aaa8c8e49da6ec7e742b693481a123d8ef10c",
    "style_gen_acts|exit|0.1": "45bd057e28075aaa9bd86d0f79a996f5b39a40f206ee918823a9e6b9498f1923",
    "style_gen_acts|exit|0.5": "aab0ac2cb094d4ca59e5928feaefa030642c6d77bb2c1055d4a0b083cc48d18c",
    "style_gen_acts|exit|0.9": "f290289ba0e859645d7c437b80969759fe30744058f6282d8b9721b6d8a46947",
    "style_gen_acts|static": "c9b1b6168cedff49054b979f383e3cd2b1a8447f009ab9ec64f49894fc8b85fa",
    "style_ranked|enter|0.1": "1e52e63ee5da19f4ea5a2a9d8fe3d554ffee4d94e55f13a49735d9e674cc9a9c",
    "style_ranked|enter|0.5": "e248436cdfa940a309bd882b1ead9051462c2a4658428693617afeaf03d1151d",
    "style_ranked|enter|0.9": "fd04b8ab5989dd28b47a4e66abac7d9a695c44d50d7ecfd0ef7cce0376abb384",
    "style_ranked|exit|0.1": "d829dd07735e1ed63c4b0bb54191f94122deff440bec73f2533b6838ad9f56af",
    "style_ranked|exit|0.5": "568f1aeadf7c8cb6b8beea1ab86a56624afa52595d15f3f7829a423a39a6a3b3",
    "style_ranked|exit|0.9": "baae6eade8ae0e515a0db2f2477021b5e3d7c97eaf8e52f68593e1447abcabf8",
    "style_ranked|static": "421bb07458f6f82e68b346ddbd799df735abdf586a54713c3c7dfca957038544",
    "style_shorts_ranked|enter|0.1": "ff238c49bd7d211d487713d8840b1d826902a3bbbda76f07421ddd7c1217ecf4",
    "style_shorts_ranked|enter|0.5": "7eb0324f7542ec7bbf91826ed83d5d9450035928d216709c99d09035dcd06741",
    "style_shorts_ranked|enter|0.9": "f573c950728c4b600cf91eac7f2aea0c51366a72720165c697c88f59c5cd6540",
    "style_shorts_ranked|exit|0.1": "f573c950728c4b600cf91eac7f2aea0c51366a72720165c697c88f59c5cd6540",
    "style_shorts_ranked|exit|0.5": "5d2b97741fb905104a9f44381d3f0a5e3b099b87ea198327b644e4260768ede4",
    "style_shorts_ranked|exit|0.9": "f334dbab4e77b57d413b5a3315eff67d121e013068f49ff81f1a651dbc4df5dd",
    "style_shorts_ranked|static": "21b157a992e00c5132db1a0fa675d7e13e9c7c14a75da03cb4085e5145798fdc",
    "style_shorts|enter|0.1": "19db1300484e9d621cfb19fdf31dd4bf4ceb47db609e1dfee4fcdce04c6fa970",
    "style_shorts|enter|0.5": "9278099125ed5fa275a9936db0ae33467c637edf58dfd82ab6fff1bbd643cd5f",
    "style_shorts|enter|0.9": "55ad44411a99284578b8340069a2b7a5895e22551453e5388203083c5388ccff",
    "style_shorts|exit|0.1": "55ad44411a99284578b8340069a2b7a5895e22551453e5388203083c5388ccff",
    "style_shorts|exit|0.5": "cd960b65b99709ef94d91dec0e79601cd38d97782e13b7d48b13869b46b6a8ac",
    "style_shorts|exit|0.9": "ccd67b48daaa7fec0266d57aca0c718a30180d9979e4fdd8e6ac85ad89987f9d",
    "style_shorts|static": "da8625d1ffd6f981662db2429e3f8f42ed1d8c06818c986d4e77098734ed8d65",
    "style_unranked|enter|0.1": "26a92066b8eb2caa2f979cb8bf00ef8812c21bb3582f1ac764099a20f0c0319d",
    "style_unranked|enter|0.5": "98eb7993fbd58b4e512142a2dd22d2ff3ec1ec4b3fd13dd1204e26996e3db259",
    "style_unranked|enter|0.9": "f4eabc2027e05c9fe8097d29aa83d3489d8c57bd61c883ad9722b52d577ae76f",
    "style_unranked|exit|0.1": "be1c9c46d444d73975502cf33791c0efa602b5ef399fc3cbd704c9934783d192",
    "style_unranked|exit|0.5": "543d381a2e109f8fa8251303c9063704b090b5f583f277b3c097961fe6e87cb5",
    "style_unranked|exit|0.9": "da729f0a210f5f9f9d0e0a91232617a0b028f96cc29c0546798f783ff2ab1100",
    "style_unranked|static": "5604295fa7c28dcbe6fc4d59e825c9cea7a019bb8a6b04591dfbc294f2fa6895",
}

_BASELINE_THUMBNAIL_SHA256 = {
    ("kpop_4th_gen_boy_group_top10", 37): "56cb40eac2c3e0337e32e4ce0cf532617ef2ae6d9f36b9d346a06e92cd6c9111",
    ("kpop_4th_gen_girl_group_top10", 37): "4e34d9210e1b9c1b49467f1f64ce79a0af848cbec4d146bdf47329482a23fe84",
    ("kpop_4th_gen_boy_group_top_song_each", 37): "486d9c46b0a9434359c9c8d7375c3bdfed894ffc070222d0024c5609e5b0d029",
    ("kpop_4th_gen_girl_group_top_song_each", 37): "e75627c3e3060f1a986038453c5d2cecc433cf918f2e11e7199f50b885a13cec",
    ("kpop_girl_group_acts_of_year", 37): "a217dcef8f7f52c9a23acb629f19510664e43570b3536806c7579bb137960b16",
    ("kpop_girl_group_songs_of_year", 37): "d0ab41cd031383414dd3671b2f086ac23ad3877f998121a0189ceed8233a0a0b",
    ("kpop_top_200_all_time", 200): "60dc1745248bc9d5685581a205ddd5db1885c8765623fed48e245e4f5839d624",
    ("kpop_alltime", 200): "cfc619d5342451509499883b863d2ac63376bb98d661bcc07ab33cfc3d55c175",
    ("kpop_new_week", 37): "a06eef9a001172f5a423ee35a6916c2aa4c4b569fb998e50f68818deee52d79a",
}


def _image_sha256(img: Image.Image) -> str:
    return hashlib.sha256(img.tobytes()).hexdigest()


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

        self.assertEqual(f_hold_start.tobytes(), f_hold_mid.tobytes())
        self.assertEqual(f_hold_mid.tobytes(), f_hold_end.tobytes())

        hold_arr = np.array(f_hold_mid)
        self.assertEqual(int(hold_arr[:, 640:, 3].max()), 0)

    def test_slab_language_palette_translucency_and_margins(self):
        cw, ch = 1920, 1080
        layers = bookends.build_year_card_layers(2006, cw=cw, ch=ch)
        frame = bookends.render_year_card_frame(layers, 1.25)
        arr = np.array(frame)
        alpha = arr[:, :, 3]

        spine_px = arr[ch // 2, 4]
        self.assertEqual(tuple(int(v) for v in spine_px), (255, 46, 122, 255))

        # Signal Gold diagonal edge.
        for sample_y in (180, 540, 900):
            cx = int(round(bookends._intro_slab_edge_x(sample_y, cw, ch)))
            r, g, b, a = (int(v) for v in arr[sample_y, cx])
            self.assertEqual(a, 255)
            self.assertGreater(r, 240)
            self.assertGreater(g, 180)
            self.assertLess(g, 215)
            self.assertLess(b, 80)

        row_y = int(round(0.92 * ch))
        left_a = float(np.median(alpha[row_y - 4:row_y + 4, 40:90]))
        right_a = float(np.median(alpha[row_y - 4:row_y + 4, 620:670]))
        self.assertGreater(left_a, 180.0)
        self.assertLess(left_a, 215.0)
        self.assertGreater(right_a, 125.0)
        self.assertLess(right_a, 165.0)
        self.assertGreater(left_a - right_a, 35.0)

        boxes = layers["boxes"]
        self.assertEqual(set(boxes.keys()), {"kicker", "rule", "year"})
        spine_w = max(4, int(round(bookends._SPINE_WIDTH_FRAC * cw)))
        for key, (x0, y0, x1, y1) in boxes.items():
            inner_edge = bookends._intro_slab_edge_x(y1, cw, ch) - (bookends._DIAGONAL_EDGE_REF_PX * 0.6)
            self.assertGreaterEqual(x0, spine_w + 40, key)
            self.assertLessEqual(x1, inner_edge - 28, key)
            self.assertGreater(y0, int(0.15 * ch), key)
            self.assertLess(y1, int(0.85 * ch), key)

        kx0, ky0, kx1, ky1 = boxes["kicker"]
        kpatch = arr[ky0:ky1, kx0:kx1]
        gold_ink = (kpatch[:, :, 3] == 255) & (kpatch[:, :, 0] > 240) & (kpatch[:, :, 1] > 185) & (kpatch[:, :, 2] < 70)
        self.assertGreater(int(gold_ink.sum()), 200)

        yx0, yy0, yx1, yy1 = boxes["year"]
        ypatch = arr[yy0:yy1, yx0:yx1]
        paper_ink = (ypatch[:, :, 3] == 255) & (ypatch[:, :, 0] > 238) & (ypatch[:, :, 1] > 235) & (ypatch[:, :, 2] > 228)
        self.assertGreater(int(paper_ink.sum()), 5000)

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

        src = Image.new("RGB", (cw, ch), (40, 80, 120))
        src_bytes = src.tobytes()
        comp = Image.alpha_composite(src.convert("RGBA"), direct)
        self.assertEqual(src.tobytes(), src_bytes)
        self.assertEqual(comp.size, (cw, ch))

    def test_rejects_empty_year(self):
        with self.assertRaises(ValueError):
            bookends.build_year_card_layers("   ")

    @staticmethod
    def _ink_left_x(layer: Image.Image, mask: np.ndarray | None = None) -> int:
        arr = np.array(layer)
        sel = (arr[:, :, 3] > 0) if mask is None else mask
        xs = np.where(sel)[1]
        if len(xs) == 0:
            raise AssertionError("Expected non-empty ink pixels")
        return int(xs.min())

    def test_year_card_ink_left_edges_align_across_years_and_digit_shapes(self):
        fonts: list[str] = []
        for candidate in (bookends.DEFAULT_FONT_PATH, str(config.BUNDLED_FONT_BOLD)):
            resolved = overlay._resolve_font_path(candidate)
            if resolved not in fonts:
                fonts.append(resolved)

        years = list(range(2006, 2027)) + [1999, 1000, 4444, 7777]
        for font_path in fonts:
            for yr in years:
                with self.subTest(font=Path(font_path).name, size="1280x720", year=yr):
                    layers = bookends.build_year_card_layers(yr, cw=1280, ch=720, font_path=font_path)
                    kl = np.array(layers["kicker_layer"])
                    yl = np.array(layers["year_layer"])
                    kicker_mask = (kl[:, :, 3] > 64) & (kl[:, :, 0] > 200) & (kl[:, :, 1] > 150) & (kl[:, :, 2] < 100)
                    rule_mask = (kl[:, :, 3] > 64) & (kl[:, :, 0] > 200) & (kl[:, :, 1] < 120) & (kl[:, :, 2] > 80)
                    year_mask = (yl[:, :, 3] > 64) & (yl[:, :, 0] > 200) & (yl[:, :, 1] > 200) & (yl[:, :, 2] > 200)

                    kx0 = self._ink_left_x(layers["kicker_layer"], kicker_mask)
                    rx0 = self._ink_left_x(layers["kicker_layer"], rule_mask)
                    yx0 = self._ink_left_x(layers["year_layer"], year_mask)
                    k_any = self._ink_left_x(layers["kicker_layer"])
                    y_any = self._ink_left_x(layers["year_layer"])

                    self.assertLessEqual(abs(yx0 - kx0), 1)
                    self.assertLessEqual(abs(yx0 - rx0), 1)
                    self.assertLessEqual(abs(kx0 - rx0), 1)
                    self.assertLessEqual(abs(y_any - k_any), 1)

            for yr in (2012, 2020, 1999):
                with self.subTest(font=Path(font_path).name, size="2560x1440", year=yr):
                    layers = bookends.build_year_card_layers(yr, cw=2560, ch=1440, font_path=font_path)
                    kl = np.array(layers["kicker_layer"])
                    yl = np.array(layers["year_layer"])
                    kicker_mask = (kl[:, :, 3] > 64) & (kl[:, :, 0] > 200) & (kl[:, :, 1] > 150) & (kl[:, :, 2] < 100)
                    rule_mask = (kl[:, :, 3] > 64) & (kl[:, :, 0] > 200) & (kl[:, :, 1] < 120) & (kl[:, :, 2] > 80)
                    year_mask = (yl[:, :, 3] > 64) & (yl[:, :, 0] > 200) & (yl[:, :, 1] > 200) & (yl[:, :, 2] > 200)

                    kx0 = self._ink_left_x(layers["kicker_layer"], kicker_mask)
                    rx0 = self._ink_left_x(layers["kicker_layer"], rule_mask)
                    yx0 = self._ink_left_x(layers["year_layer"], year_mask)
                    self.assertLessEqual(abs(yx0 - kx0), 1)
                    self.assertLessEqual(abs(yx0 - rx0), 1)

    def test_cold_open_intro_slab_text_and_strip_share_measured_left_ink_edge(self):
        fonts: list[str] = []
        for candidate in (bookends.DEFAULT_FONT_PATH, str(config.BUNDLED_FONT_BOLD)):
            resolved = overlay._resolve_font_path(candidate)
            if resolved not in fonts:
                fonts.append(resolved)

        marathon_copy = thumbnail.resolve_chart_copy("kpop_top10_by_year_2006_2026", [])
        alltime_copy = thumbnail.resolve_chart_copy(
            "kpop_top_200_all_time",
            [{"rank": str(i + 1), "url": f"https://youtu.be/vid{i:08d}"} for i in range(200)],
            reference_date=date(2026, 12, 11),
            allow_incomplete_date=True,
        )
        accented_copy = thumbnail.ThumbnailCopy(
            kicker="ÉLITE CHART",
            title_lines=("ÉVÉNEMENT", "ROSÉ", "100 SONGS"),
            date_label="2006 - 2026",
            subtitle="210 SONGS",
        )

        for font_path in fonts:
            for label, copy_obj, has_kicker in (
                ("marathon", marathon_copy, False),
                ("alltime", alltime_copy, True),
                ("accented", accented_copy, True),
            ):
                with self.subTest(font=Path(font_path).name, case=label):
                    layers = bookends.build_intro_layers(copy_obj, cw=2560, ch=1440, font_path=font_path)
                    date_arr = np.array(layers["date_layer"])
                    strip_x0 = self._ink_left_x(layers["date_layer"], date_arr[:, :, 3] > 64)

                    left_edges = [strip_x0]
                    for tl in layers["title_layers"]:
                        arr = np.array(tl)
                        ink = (arr[:, :, 3] > 64) & (
                            (arr[:, :, 0] > 150) | (arr[:, :, 1] > 150) | (arr[:, :, 2] > 150)
                        )
                        left_edges.append(self._ink_left_x(tl, ink))

                    sub_arr = np.array(layers["subtitle_layer"])
                    sub_ink = (sub_arr[:, :, 3] > 64) & (sub_arr[:, :, 0] > 150)
                    left_edges.append(self._ink_left_x(layers["subtitle_layer"], sub_ink))

                    self.assertLessEqual(
                        max(left_edges) - min(left_edges),
                        1,
                        f"Intro slab left edges drifted: {left_edges}",
                    )

                    hl = np.array(layers["header_layer"])
                    h_rose = (hl[:, :, 3] > 64) & (hl[:, :, 0] > 200) & (hl[:, :, 1] < 120)
                    h_paper = (hl[:, :, 3] > 64) & (hl[:, :, 0] > 215) & (hl[:, :, 1] > 215)
                    header_edges = [
                        self._ink_left_x(layers["header_layer"], h_rose),
                        self._ink_left_x(layers["header_layer"], h_paper),
                    ]
                    if has_kicker:
                        h_muted = (
                            (hl[:, :, 3] > 64)
                            & (hl[:, :, 0] > 150)
                            & (hl[:, :, 0] < 200)
                            & (hl[:, :, 1] > 145)
                            & (hl[:, :, 2] > 160)
                        )
                        header_edges.append(self._ink_left_x(layers["header_layer"], h_muted))
                    self.assertLessEqual(
                        max(header_edges) - min(header_edges),
                        1,
                        f"Intro header left edges drifted: {header_edges}",
                    )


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

        tx0, ty0, tx1, ty1 = ref["year_tag_bbox"]
        self.assertGreater(tx0, bar_cfg["spine_width"] + 10)
        self.assertLess(tx1, ref["outer_divider_x"] - 10)
        self.assertGreater(ty0, expected_bar_top + 20)
        self.assertLess(ty1, ref["rank_center_y"] - 20)

        local_y0 = ty0 - ref["band_top"]
        local_y1 = ty1 - ref["band_top"]
        c_arr = np.array(ref["content_plane"])
        spine_px = c_arr[(local_y0 + local_y1) // 2, tx0 + 2]
        self.assertEqual(tuple(int(v) for v in spine_px), (255, 46, 122, 255))
        frame_top = c_arr[local_y0, (tx0 + tx1) // 2]
        frame_right = c_arr[(local_y0 + local_y1) // 2, tx1 - 1]
        self.assertEqual(tuple(int(v) for v in frame_top[:3]), (42, 33, 62))
        self.assertEqual(tuple(int(v) for v in frame_right[:3]), (42, 33, 62))
        plum_px = c_arr[local_y0 + 5, tx0 + 10]
        self.assertEqual(tuple(int(v) for v in plum_px[:3]), (24, 17, 36))

        views_starts = []
        views_ys = []
        for item in rendered:
            self.assertTrue(np.array_equal(np.array(item["base_plane"]), ref_base))
            self.assertEqual(item["year_tag_bbox"], ref["year_tag_bbox"])
            self.assertEqual(item["rank_center_y"], ref["rank_center_y"])
            self.assertEqual(item["outer_divider_x"], ref["outer_divider_x"])
            self.assertEqual(item["text_x"], ref["text_x"])
            self.assertEqual(item["max_right_x"], ref["max_right_x"])

            arr = np.array(item["content_plane"])
            self.assertEqual(int(arr[:, item["max_right_x"] + 8:, 3].max()), 0)

            r_ch, g_ch, b_ch, a_ch = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2], arr[:, :, 3]
            gold_views = (a_ch > 200) & (r_ch > 240) & (g_ch > 180) & (b_ch < 70)
            gold_views[:, : item["text_x"] + 300] = False
            gold_views[item["bar_top_l"] + 160:, :] = False
            ys, xs = np.where(gold_views)
            self.assertGreater(len(xs), 20)
            views_starts.append(int(xs.min()))
            views_ys.append(int(ys.min()))

            row3_band = arr[item["bar_top_l"] + 170: item["bar_bottom_l"], item["text_x"]: item["max_right_x"]]
            mv_vs = (row3_band[:, :, 3] == 255) & (row3_band[:, :, 0] < 70) & (row3_band[:, :, 1] > 210) & (row3_band[:, :, 2] > 235)
            self.assertGreater(int(mv_vs.sum()), 100)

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

        _, bx, by = overlay.badge_geometry(self.style)
        arr = np.array(img)
        above_bar = arr[max(0, by): self.style["canvas"]["height"] - self.style["bar"]["bottom_margin"] - self.style["bar"]["solid_height"] - self.style["bar"]["fade_height"] - 4, bx:]
        self.assertEqual(int(above_bar[:, :, 3].max()), 0)

    def test_other_charts_bars_match_baseline_hashes_across_all_styles(self):
        # Pin the bundled bold font so baseline hashes stay identical across OS font setups.
        font_path = str(config.BUNDLED_FONT_BOLD)

        def load_pinned(filename: str) -> dict:
            st = overlay.load_style(config.TEMPLATES_DIR / filename)
            st["font_bold"] = font_path
            st["font_regular"] = font_path
            return st

        cases = (
            (
                "style_ranked",
                "style.json",
                dict(
                    rank=26, title="Blood Sweat & Tears (피 땀 눈물)", artist="BTS",
                    peak=15, release_date="2016.10.10", months_on_chart=122,
                    views=1_236_210_000, views_gained=2_345_678,
                    rank_change="↑3", ranked=True, view_sources="MV:71,AUDIO:20,PERF:9",
                ),
                dict(entry_type="highest_jump"),
            ),
            (
                "style_unranked",
                "style.json",
                dict(
                    rank=1, title="Supernova", artist="aespa",
                    peak="", release_date="2024.05.13", months_on_chart="",
                    views=0, views_gained=None,
                    rank_change="", ranked=False,
                ),
                dict(entry_type=""),
            ),
            (
                "style_gen_acts",
                "style_gen_acts.json",
                dict(
                    rank=3, title="Supernova", artist="aespa",
                    peak=3, release_date="2024.05.13", months_on_chart=18,
                    views=4_210_500_000, views_gained=12_345_000,
                    rank_change="↑1", ranked=True, view_sources="MV:64,AUDIO:24,PERF:12",
                    act={"name": "aespa", "featured_title": "Supernova", "debut_year": 2020, "songs": 42},
                ),
                dict(entry_type=""),
            ),
            (
                "style_shorts",
                "style_shorts.json",
                dict(
                    rank=1, title="Supernova", artist="aespa",
                    peak="", release_date="2024.05.13", months_on_chart="",
                    views=0, views_gained=None, rank_change="", ranked=False,
                    item_index=1, total_items=6,
                ),
                dict(header_title="NEW K-POP TODAY", header_date="DEC 11, 2026"),
            ),
            (
                "style_shorts_ranked",
                "style_shorts_ranked.json",
                dict(
                    rank=1, title="Supernova", artist="aespa",
                    peak=1, release_date="2024.05.13", months_on_chart=12,
                    views=512_340_000, views_gained=1_234_567, rank_change="", ranked=True,
                    view_sources="MV:72,AUDIO:20,PERF:8",
                ),
                dict(header_title="4TH GEN GIRL GROUPS", header_subtitle="TOP 10", header_date="DECEMBER 2026"),
            ),
        )

        for label, style_file, layer_kw, static_extra in cases:
            st = load_pinned(style_file)
            with self.subTest(case=f"{label}|static"):
                static_img = overlay.build_overlay_image(st, **layer_kw, **static_extra)
                self.assertEqual(_image_sha256(static_img), _BASELINE_BAR_SHA256[f"{label}|static"])
                empty_year_img = overlay.build_overlay_image(st, **layer_kw, **static_extra, chart_year="")
                self.assertEqual(empty_year_img.tobytes(), static_img.tobytes())

            layers = overlay._build_bar_layers(st, **layer_kw)
            for mode in ("enter", "exit"):
                for t in (0.1, 0.5, 0.9):
                    key = f"{label}|{mode}|{t}"
                    with self.subTest(case=key):
                        frame = overlay._render_bar_transition_frame(layers, t, mode=mode)
                        self.assertEqual(_image_sha256(frame), _BASELINE_BAR_SHA256[key])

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
        self.assertEqual(copy_obj.kicker, "")
        self.assertEqual(copy_obj.title_lines, ("TOP 10", "K-POP SONGS", "EVERY YEAR"))
        self.assertEqual(copy_obj.date_label, "2006 - 2026")
        self.assertEqual(copy_obj.subtitle, "210 SONGS")
        self.assertEqual(copy_obj.title_min_size, thumbnail.MULTI_YEAR_TITLE_MIN_SIZE)
        self.assertNotIn("\u2014", copy_obj.date_label)

        empty_copy = thumbnail.resolve_chart_copy("kpop_top10_by_year_2006_2026", [])
        self.assertEqual(empty_copy.kicker, "")
        self.assertEqual(empty_copy.subtitle, "210 SONGS")
        self.assertEqual(empty_copy.date_label, "2006 - 2026")

        custom_def = {"name": "jpop_yearly_comp", "genre": "jpop", "release_years": (2010, 2020), "limit": 5}
        with mock.patch.object(thumbnail.charts, "load_definition", return_value=custom_def):
            jpop_copy = thumbnail.resolve_chart_copy("jpop_yearly_comp", [])
        self.assertEqual(
            jpop_copy,
            thumbnail.ThumbnailCopy(
                "",
                ("TOP 5", "J-POP SONGS", "EVERY YEAR"),
                "2010 - 2020",
                "55 SONGS",
                title_min_size=thumbnail.MULTI_YEAR_TITLE_MIN_SIZE,
            ),
        )

    def test_existing_chart_thumbnails_match_baseline_hashes(self):
        font_path = str(config.BUNDLED_FONT_BOLD)
        hero = Image.new("RGB", (1280, 720), (140, 110, 95))
        ref_date = date(2026, 12, 11)

        for (chart_name, n_rows), expected_sha in _BASELINE_THUMBNAIL_SHA256.items():
            rows = [
                {
                    "rank": str(i + 1),
                    "url": f"https://youtu.be/vid{i:08d}",
                    "release_date": "2026.12.10",
                    "last_views": str(10_000_000 - i * 1000),
                }
                for i in range(n_rows)
            ]
            with self.subTest(chart=chart_name, rows=n_rows):
                copy_obj = thumbnail.resolve_chart_copy(
                    chart_name, rows, reference_date=ref_date, allow_incomplete_date=True,
                )
                self.assertEqual(copy_obj.title_min_size, thumbnail.DEFAULT_TITLE_MIN_SIZE)
                img, _ = thumbnail.render_thumbnail_image(copy_obj, hero, font_path=font_path)
                self.assertEqual(_image_sha256(img), expected_sha)

    def test_rendered_marathon_thumbnail_dimensions_margins_uniform_titles_and_size_cap(self):
        rows_210 = [{"rank": str(i + 1), "url": f"https://youtu.be/vid{i:08d}"} for i in range(210)]
        copy_obj = thumbnail.resolve_chart_copy("kpop_top10_by_year_2006_2026", rows_210)
        hero = Image.new("RGB", (1280, 720), (195, 95, 70))

        img, boxes = thumbnail.render_thumbnail_image(copy_obj, hero)
        self.assertEqual(img.size, (1280, 720))
        self.assertNotIn("kicker", boxes)

        for key in ("rule", "title_0", "title_1", "title_2", "date_badge", "subtitle"):
            self.assertIn(key, boxes)
            x0, y0, x1, y1 = boxes[key]
            inner_cut_x = thumbnail.slab_right_x(y1) - (thumbnail.DIAGONAL_CUT_WIDTH / 2.0)
            self.assertGreaterEqual(x0, thumbnail.SPINE_WIDTH + 20, key)
            self.assertLessEqual(x1, inner_cut_x - 20, key)

        heights = [boxes[f"title_{i}"][3] - boxes[f"title_{i}"][1] for i in range(3)]
        self.assertLessEqual(max(heights) - min(heights), 4, f"Uneven title heights: {heights}")

        arr = np.array(img)
        gx0, gy0, gx1, gy1 = boxes["date_badge"]
        patch = arr[gy0:gy1, gx0:gx1]
        dark_ink = (patch[:, :, 0] < 60) & (patch[:, :, 1] < 60) & (patch[:, :, 2] < 80)
        dys, dxs = np.where(dark_ink)
        self.assertGreater(len(dxs), 50)
        self.assertLessEqual(abs((int(dxs.min()) + int(dxs.max())) / 2.0 - (gx1 - gx0) / 2.0), 2.5)
        self.assertLessEqual(abs((int(dys.min()) + int(dys.max())) / 2.0 - (gy1 - gy0) / 2.0), 2.5)

        for sx in (680, 920, 1140):
            r, g, b = img.getpixel((sx, 360))
            self.assertGreater(r, 175)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "thumb.jpg"
            thumbnail.save_thumbnail_jpeg(img, out)
            size_bytes = out.stat().st_size
            self.assertGreater(size_bytes, 10_000)
            self.assertLessEqual(size_bytes, thumbnail.MAX_THUMBNAIL_BYTES)


if __name__ == "__main__":
    unittest.main()
