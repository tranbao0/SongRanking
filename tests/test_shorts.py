"""Tests for vertical 9:16 YouTube Shorts rendering and kpop_released_today chart."""

import contextlib
import copy
import csv
import io
import os
import shutil
import subprocess
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

from PIL import Image, ImageChops

from .context import add_channel, add_snapshot, add_video, make_db
from tests.test_audio_seams import _count_video_frames, _decode_mono_pcm, _find_level_dips
from tests.test_song_section import _tone_segment, _write_mp4_from_samples

import charts
from registry import db
from render import encoding, overlay, pipeline, shorts_intro
from shared import config


_HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


class StyleShortsTemplateTest(unittest.TestCase):
    def setUp(self):
        self.style_path = config.TEMPLATES_DIR / "style_shorts.json"
        self.style = overlay.load_style(self.style_path)

    def test_shorts_template_sets_canvas_and_overlay_geometry(self):
        self.assertEqual(self.style["layout"], "vertical_stack")
        self.assertEqual(self.style["font_bold"], "assets/fonts/Pretendard-Bold.otf")
        self.assertNotIn("font_regular", self.style)
        self.assertEqual(self.style["canvas"], {"width": 1080, "height": 1920, "fps": 30})
        self.assertEqual(self.style["video_frame"]["y"], 530)
        self.assertEqual(self.style["video_frame"]["height"], 608)
        self.assertEqual(self.style["video_frame"]["blur_sigma"], 36)
        self.assertEqual(self.style["video_frame"]["border_width"], 2)
        self.assertEqual(self.style["video_frame"]["border_alpha"], 145)
        self.assertEqual(self.style["header"]["y"], 402)
        self.assertGreaterEqual(self.style["header"]["y"], 395)
        self.assertLessEqual(self.style["header"]["y"] + self.style["header"]["height"], 495)
        self.assertEqual(self.style["header"]["height"], 86)
        self.assertEqual(self.style["header"]["spine_x"], 0)
        self.assertEqual(self.style["header"]["spine_width"], 0)
        self.assertEqual(self.style["header"]["margin_left"], 84)
        self.assertEqual(self.style["header"]["margin_right"], 84)
        self.assertEqual(self.style["header"]["counter_fontsize"], 30)
        self.assertEqual(self.style["header"]["counter_color"], [176, 170, 184])
        self.assertEqual(self.style["bar"]["y"], 1186)
        self.assertEqual(self.style["bar"]["solid_height"], 178)
        self.assertEqual(self.style["bar"]["spine_x"], 0)
        self.assertEqual(self.style["bar"]["spine_width"], 0)
        self.assertEqual(self.style["bar"]["margin_left"], 84)
        self.assertEqual(self.style["bar"]["right_safe_pad"], 225)
        self.assertEqual(self.style["transition"]["duration"], 0.4)
        self.assertEqual(self.style["transition"]["overlay_duration"], 0.85)
        self.assertEqual(self.style["transition"]["overlay_exit_duration"], 0.55)

        self.assertTrue(overlay.is_vertical_stack(self.style))
        self.assertFalse(overlay.is_vertical_stack(overlay.load_style()))


class VerticalStackOverlayTest(unittest.TestCase):
    def setUp(self):
        self.style = overlay.load_style(config.TEMPLATES_DIR / "style_shorts.json")

    def test_format_header_date_uses_latest_release_or_fallback(self):
        self.assertEqual(
            overlay.format_header_date(["2026.12.01", "2026.12.05", "2026.11.30"]),
            "DEC 5",
        )
        self.assertEqual(overlay.format_header_date("2026-01-09"), "JAN 9")
        self.assertEqual(
            overlay.format_header_date(["not-a-date"], fallback_date=date(2026, 10, 14)),
            "OCT 14",
        )
        self.assertEqual(
            overlay.format_header_date(["2026.12.01", "2026.12.09"], with_year=True),
            "DEC 9, 2026",
        )

    def test_overlay_dimensions_frame_borders_and_header(self):
        img = overlay.build_overlay_image(
            self.style,
            rank=1, title="My Santa", artist="Hyolyn", peak=1,
            release_date="2026.12.05", months_on_chart=1, views=500_000,
            ranked=False, item_index=1, total_items=6,
            header_title="NEW K-POP TODAY", header_date="DEC 5",
        )
        self.assertEqual(img.size, (1080, 1920))
        self.assertEqual(img.mode, "RGBA")

        # Top and bottom 2 px MV hairline borders sit at y=528..529 and y=1138..1139.
        self.assertEqual(img.getpixel((540, 527))[3], 0)
        self.assertEqual(img.getpixel((540, 528)), (244, 241, 234, 145))
        self.assertEqual(img.getpixel((540, 529)), (244, 241, 234, 145))
        self.assertEqual(img.getpixel((540, 530))[3], 0)
        self.assertEqual(img.getpixel((540, 1138)), (244, 241, 234, 145))
        self.assertEqual(img.getpixel((540, 1139)), (244, 241, 234, 145))
        self.assertEqual(img.getpixel((540, 1140))[3], 0)

        # Dark translucent backdrop and top hairline rails run full-bleed from x=0 with no gold spine.
        hdr_y = self.style["header"]["y"]
        hdr_mid_y = hdr_y + self.style["header"]["height"] // 2
        bar_y = self.style["bar"]["y"]
        bar_mid_y = bar_y + self.style["bar"]["solid_height"] // 2
        for x in range(10):
            for px in (img.getpixel((x, hdr_mid_y)), img.getpixel((x, bar_mid_y))):
                self.assertLess(px[0], 40, f"Unexpected non-dark pixel at x={x}: {px}")
                self.assertGreater(px[3], 150, f"Expected dark translucent bar at x={x}: {px}")

        # Top hairline rails start at x=0 on both header and lower bar.
        self.assertGreater(img.getpixel((0, hdr_y))[0], img.getpixel((0, hdr_mid_y))[0] + 40)
        self.assertGreater(img.getpixel((0, bar_y))[0], img.getpixel((0, bar_mid_y))[0] + 40)

        # Bottom YouTube Shorts caption zone stays completely clear.
        caption_zone = img.crop((0, 1620, 1080, 1920))
        self.assertIsNone(caption_zone.getbbox())

    def test_long_english_and_korean_titles_stay_strictly_inside_safe_zone(self):
        safe_x_limit = self.style["canvas"]["width"] - self.style["bar"]["right_safe_pad"]
        self.assertEqual(safe_x_limit, 855)

        cases = [
            (
                "This Is An Extremely Long English Song Title With Featured Artists And Remix Subtitle",
                "Extremely Long K-Pop Artist Collective Featuring Guest Vocalists",
            ),
            (
                "오늘 밤 우리 함께 춤을 추며 별빛 아래 영원히 노래해 (Special Winter Edition Ver.)",
                "대한민국 대표 아이돌 그룹 및 스페셜 피처링 아티스트",
            ),
            (
                "Supercalifragilisticexpialidocious" * 4,
                "ARTISTNAMEWITHOUTSPACES" * 3,
            ),
        ]
        for title, artist in cases:
            with self.subTest(title=title[:24]):
                layers = overlay._build_bar_layers(
                    self.style,
                    rank=1, title=title, artist=artist, peak=1,
                    release_date="2026.12.05", months_on_chart=1, views=100,
                    ranked=False, item_index=6, total_items=6,
                )
                content = layers["content_plane"]
                # Every pixel past x=855 (right Shorts button rail) must be transparent.
                intrusion = content.crop((safe_x_limit + 1, 0, content.width, content.height))
                self.assertIsNone(
                    intrusion.getbbox(),
                    f"Text intruded past x={safe_x_limit}: bbox={intrusion.getbbox()}",
                )

        # Long header title shrinks/truncates cleanly without colliding with the top-header counter.
        text_only_style = copy.deepcopy(self.style)
        text_only_style["header"]["opacity"] = 0.0
        text_only_style["video_frame"]["border_alpha"] = 0
        long_hdr = "NEW K-POP RELEASES SPECIAL EXTENDED BROADCAST SHOWCASE EDITION TODAY"
        hdr_left_only = overlay.build_frame_overlay_image(
            text_only_style, header_title=long_hdr, header_date="DEC 12",
            item_index=12, total_items=12,
        )
        hdr_counter_only = overlay.build_frame_overlay_image(
            text_only_style, header_title="", header_date="",
            item_index=12, total_items=12,
        )
        counter_box = hdr_counter_only.getbbox()
        self.assertIsNotNone(counter_box)
        self.assertLessEqual(counter_box[2], 996)
        left_strip = ImageChops.difference(hdr_left_only, hdr_counter_only)
        left_box = left_strip.getbbox()
        self.assertIsNotNone(left_box)
        self.assertGreaterEqual(left_box[0], 84)
        self.assertLessEqual(left_box[0], 92)
        self.assertLessEqual(left_box[2], counter_box[0] - 20)

    def test_styled_unicode_normalizes_identically_in_vertical_stack(self):
        plain = overlay.build_overlay_image(
            self.style,
            rank=1, title="My Santa", artist="Hyolyn", peak=1,
            release_date="2026.12.05", months_on_chart=1, views=100,
            ranked=False, item_index=1, total_items=6,
            header_title="NEW K-POP TODAY", header_date="DEC 5",
        )
        styled = overlay.build_overlay_image(
            self.style,
            rank=1, title="𝑴𝒚 𝑺𝒂𝒏𝒕𝒂\ufe0f\u200b", artist="𝑯𝒚𝒐𝒍𝒚𝒏", peak=1,
            release_date="2026.12.05", months_on_chart=1, views=100,
            ranked=False, item_index=1, total_items=6,
            header_title="𝑵𝑬𝑾 𝑲-𝑷𝑶𝑷 𝑻𝑶𝑫𝑨𝒀", header_date="DEC 5",
        )
        self.assertEqual(styled.tobytes(), plain.tobytes())

    def test_bar_swipe_end_matches_static_bar_hold_pixel_identically(self):
        kwargs = dict(
            rank=1, title="My Santa", artist="Hyolyn", peak=1,
            release_date="2026.12.05", months_on_chart=1, views=100,
            ranked=False, item_index=2, total_items=6,
        )
        layers = overlay._build_bar_layers(self.style, **kwargs)
        f_enter_end = overlay._render_bar_transition_frame(layers, 1.0, mode="enter")
        f_exit_start = overlay._render_bar_transition_frame(layers, 0.0, mode="exit")
        bar_only = overlay.build_overlay_image(self.style, include_frame=False, **kwargs)

        # Header and MV border area is empty when include_frame=False (no double-alpha in encode_song).
        self.assertIsNone(bar_only.crop((0, 0, 1080, layers["band_top"])).getbbox())

        static_strip = bar_only.crop((0, layers["band_top"], layers["cw"], layers["band_top"] + layers["band_h"]))
        self.assertEqual(f_enter_end.tobytes(), static_strip.tobytes())
        self.assertEqual(f_exit_start.tobytes(), static_strip.tobytes())

        # Mid-swipe frames keep sliding text smoothly revealed with spine disabled.
        self.assertEqual(layers["spine_w"], 0)
        no_bg_layers = dict(layers)
        no_bg_layers["base_plane"] = Image.new("RGBA", layers["base_plane"].size, (0, 0, 0, 0))
        no_bg_layers["bar_cfg"] = dict(layers["bar_cfg"], opacity=0.0)
        for mode in ("enter", "exit"):
            for t_norm in (0.15, 0.35, 0.65):
                mid = overlay._render_bar_transition_frame(no_bg_layers, t_norm, mode=mode)
                self.assertIsNotNone(
                    mid.getbbox(),
                    f"Mid-swipe frame lost text content at mode={mode}, t_norm={t_norm}",
                )
                self.assertIsNone(
                    mid.crop((0, 0, 40, mid.height)).getbbox(),
                    f"Sliding text intruded near left edge at mode={mode}, t_norm={t_norm}",
                )

        # Verify render_bar_animation final frame matches static hold pixel-identically.
        if _HAS_FFMPEG:
            with tempfile.TemporaryDirectory() as tmp:
                mov_path = os.path.join(tmp, "bar_enter.mov")
                out_png = os.path.join(tmp, "last_frame.png")
                _, band_top = overlay.render_bar_animation(
                    self.style, mode="enter", duration=0.3, fps=10, out_path=mov_path, **kwargs,
                )
                self.assertEqual(band_top, layers["band_top"])
                subprocess.run([
                    "ffmpeg", "-v", "error", "-y", "-sseof", "-0.15", "-i", mov_path,
                    "-update", "1", "-frames:v", "1", "-pix_fmt", "rgba", out_png,
                ], check=True)
                rendered_final = Image.open(out_png).convert("RGBA")
                self.assertEqual(rendered_final.tobytes(), static_strip.tobytes())

    def test_no_spine_symmetric_margins_and_top_header_counter(self):
        img = overlay.build_overlay_image(
            self.style,
            rank=1, title="Neol (널)", artist="LEE SO-RA (이소라)", peak=1,
            release_date="2026.12.04", months_on_chart=1, views=500_000,
            ranked=False, item_index=2, total_items=6,
            header_title="NEW K-POP TODAY", header_date="DEC 4",
        )

        def _is_gold(px):
            return px[0] > 180 and px[1] > 130 and px[2] < 90 and px[3] > 50

        hdr_y = self.style["header"]["y"]
        hdr_h = self.style["header"]["height"]
        hdr_mid_y = hdr_y + hdr_h // 2
        bar_y = self.style["bar"]["y"]
        bar_h = self.style["bar"]["solid_height"]
        bar_mid_y = bar_y + bar_h // 2

        with self.subTest("no gold spine on header or lower bar left edge"):
            for y in (hdr_y + 4, hdr_mid_y, hdr_y + hdr_h - 4):
                gold_xs = [x for x in range(84) if _is_gold(img.getpixel((x, y)))]
                self.assertEqual(gold_xs, [], f"Unexpected header gold spine at y={y}: {gold_xs}")
            for y in (bar_y + 4, bar_mid_y, bar_y + bar_h - 4):
                gold_xs = [x for x in range(84) if _is_gold(img.getpixel((x, y)))]
                self.assertEqual(gold_xs, [], f"Unexpected bar gold spine at y={y}: {gold_xs}")

        # Hairline rails and dark translucent backdrop run full-bleed from x=0.
        with self.subTest("full-bleed rails at x=0 and dark translucent backdrop"):
            self.assertGreater(img.getpixel((0, hdr_y))[0], img.getpixel((0, hdr_mid_y))[0] + 40)
            self.assertGreater(img.getpixel((0, hdr_y + hdr_h - 1))[0], img.getpixel((0, hdr_mid_y))[0] + 40)
            self.assertGreater(img.getpixel((0, bar_y))[0], img.getpixel((0, bar_mid_y))[0] + 40)
            self.assertGreater(img.getpixel((0, bar_y + bar_h - 1))[0], img.getpixel((0, bar_mid_y))[0] + 40)
            self.assertGreater(img.getpixel((0, hdr_mid_y))[3], 150)
            self.assertGreater(img.getpixel((0, bar_mid_y))[3], 150)

        # Isolate header text pixels with opacity=0 and no MV borders.
        with self.subTest("top header text bounds, pill clearance, and counter"):
            self.assertGreaterEqual(hdr_y, 395)
            self.assertLessEqual(hdr_y + hdr_h, 495)
            text_only_style = copy.deepcopy(self.style)
            text_only_style["header"]["opacity"] = 0.0
            text_only_style["video_frame"]["border_alpha"] = 0
            hdr_with_counter = overlay.build_frame_overlay_image(
                text_only_style,
                header_title="NEW K-POP TODAY", header_date="DEC 4",
                item_index=2, total_items=6,
            )
            hdr_without_counter = overlay.build_frame_overlay_image(
                text_only_style,
                header_title="NEW K-POP TODAY", header_date="DEC 4",
            )
            hdr_bbox = hdr_with_counter.getbbox()
            self.assertIsNotNone(hdr_bbox)
            self.assertGreaterEqual(hdr_bbox[0], 84)
            self.assertLessEqual(hdr_bbox[0], 92)
            self.assertLessEqual(hdr_bbox[2], 996)
            self.assertGreaterEqual(hdr_bbox[1], 395)
            self.assertLessEqual(hdr_bbox[3], 495)

            # Header counter appears right-aligned inside margin_right=84.
            counter_diff = ImageChops.difference(hdr_with_counter, hdr_without_counter)
            counter_bbox = counter_diff.getbbox()
            self.assertIsNotNone(counter_bbox, "Counter missing from top header")
            self.assertGreater(counter_bbox[0], 850)
            self.assertLessEqual(counter_bbox[2], 996)
            self.assertGreaterEqual(counter_bbox[1], 395)
            self.assertLessEqual(counter_bbox[3], 495)

        # Lower-bar text aligns at margin_left=84, stays x <= 855, and omits the counter.
        with self.subTest("lower bar safe zone and no counter"):
            bar_with_counter = overlay._build_bar_layers(
                self.style,
                rank=1, title="Neol (널)", artist="LEE SO-RA (이소라)", peak=1,
                release_date="2026.12.04", months_on_chart=1, views=500_000,
                ranked=False, item_index=2, total_items=6,
            )["content_plane"]
            bar_without_counter = overlay._build_bar_layers(
                self.style,
                rank=1, title="Neol (널)", artist="LEE SO-RA (이소라)", peak=1,
                release_date="2026.12.04", months_on_chart=1, views=500_000,
                ranked=False, item_index=None, total_items=None,
            )["content_plane"]
            bar_bbox = bar_with_counter.getbbox()
            self.assertIsNotNone(bar_bbox)
            self.assertGreaterEqual(bar_bbox[0], 84)
            self.assertLessEqual(bar_bbox[0], 92)
            self.assertLessEqual(bar_bbox[2], 855)
            self.assertEqual(
                bar_with_counter.tobytes(),
                bar_without_counter.tobytes(),
                "Lower bar must not render the i / N counter",
            )

        # Vertical defaults disable the spine and enforce 84 px symmetric margins when keys are omitted.
        with self.subTest("fallback defaults match no spine and 84 px margins"):
            minimal = copy.deepcopy(self.style)
            for key in ("spine_x", "spine_width", "margin_left", "margin_right"):
                minimal["header"].pop(key, None)
            for key in ("spine_x", "spine_width", "margin_left", "right_safe_pad"):
                minimal["bar"].pop(key, None)
            minimal["header"]["opacity"] = 0.0
            minimal["video_frame"]["border_alpha"] = 0
            hdr_fb = overlay.build_frame_overlay_image(
                minimal, header_title="NEW K-POP TODAY", header_date="DEC 4",
                item_index=2, total_items=6,
            )
            bar_fb = overlay._build_bar_layers(
                minimal, rank=1, title="Neol (널)", artist="LEE SO-RA (이소라)", peak=1,
                release_date="2026.12.04", months_on_chart=1, views=500_000,
                ranked=False, item_index=2, total_items=6,
            )
            self.assertEqual(bar_fb["spine_x"], 0)
            self.assertEqual(bar_fb["spine_w"], 0)
            self.assertGreaterEqual(hdr_fb.getbbox()[0], 84)
            self.assertLessEqual(hdr_fb.getbbox()[2], 996)
            self.assertGreaterEqual(bar_fb["content_plane"].getbbox()[0], 84)
            self.assertLessEqual(bar_fb["content_plane"].getbbox()[2], 855)

    def test_transition_filter_complex_uses_dual_frame_overlays_for_counter_crossfade(self):
        dual_fg = overlay.build_transition_filter_complex(
            1080, 1920, "slideleft", 0.4, 30,
            style=self.style, has_frame_overlay=True, has_dual_frame_overlay=True,
        )
        # xfade runs strictly on video clips; frame overlays crossfade in RGBA on top.
        self.assertIn("[bgA][bgB]xfade=transition=slideleft:duration=0.4:offset=0", dual_fg)
        self.assertIn("[fA][fB]blend=all_expr='A+(B-A)*min(1,T/0.4)':shortest=1,format=rgba[ftrans]", dual_fg)
        self.assertIn("[vtrans][ftrans]overlay=x=0:y=0:eof_action=repeat:format=auto[vout]", dual_fg)

        single_fg = overlay.build_transition_filter_complex(
            1080, 1920, "fade", 0.4, 30,
            style=self.style, has_frame_overlay=True, has_dual_frame_overlay=False,
        )
        self.assertIn("[bgA][bgB]xfade=transition=fade:duration=0.4:offset=0", single_fg)
        self.assertIn("[xf][2:v]overlay=x=0:y=0:eof_action=repeat:format=auto[vout]", single_fg)

    def test_headerless_vertical_style_falls_back_to_lower_bar_counter(self):
        # A vertical template without a header section renders i / N on the lower bar,
        # while a template with a header keeps the counter exclusively in the top header.
        headerless = copy.deepcopy(self.style)
        headerless.pop("header", None)

        common = dict(
            rank=1, title="Neol (널)", artist="LEE SO-RA (이소라)", peak=1,
            release_date="2026.12.04", months_on_chart=1, views=500_000,
            ranked=False,
        )
        hl_with = overlay._build_bar_layers(
            headerless, item_index=2, total_items=6, **common,
        )["content_plane"]
        hl_without = overlay._build_bar_layers(
            headerless, item_index=None, total_items=None, **common,
        )["content_plane"]
        diff_box = ImageChops.difference(hl_with, hl_without).getbbox()
        self.assertIsNotNone(diff_box, "Headerless vertical template must render lower-bar counter")
        self.assertGreater(diff_box[0], 650)
        self.assertLessEqual(diff_box[2], 855)

        hdr_with = overlay._build_bar_layers(
            self.style, item_index=2, total_items=6, **common,
        )["content_plane"]
        hdr_without = overlay._build_bar_layers(
            self.style, item_index=None, total_items=None, **common,
        )["content_plane"]
        self.assertEqual(hdr_with.tobytes(), hdr_without.tobytes())

    def test_long_header_title_has_zero_shift_across_multi_digit_counters(self):
        text_only = copy.deepcopy(self.style)
        text_only["header"]["opacity"] = 0.0
        text_only["video_frame"]["border_alpha"] = 0
        long_title = "NEW K-POP RELEASES SPECIAL EXTENDED BROADCAST SHOWCASE EDITION TODAY"

        # Find the counter's left edge at widest counter 12 / 12 so we can slice strictly the left header block.
        counter_only = overlay.build_frame_overlay_image(
            text_only, header_title="", header_date="", item_index=12, total_items=12,
        )
        counter_left_x = counter_only.getbbox()[0]

        def _gold_date_bbox(im):
            hy = text_only["header"]["y"]
            hh = text_only["header"]["height"]
            xs, ys = [], []
            for y in range(hy, hy + hh):
                for x in range(counter_left_x - 4):
                    r, g, b, a = im.getpixel((x, y))
                    if r > 220 and g > 170 and b < 70 and a > 200:
                        xs.append(x)
                        ys.append(y)
            return (min(xs), min(ys), max(xs), max(ys)) if xs else None

        rendered = {
            idx: overlay.build_frame_overlay_image(
                text_only, header_title=long_title, header_date="DEC 4",
                item_index=idx, total_items=12,
            )
            for idx in (1, 9, 10, 11, 12)
        }
        hy = text_only["header"]["y"]
        hh = text_only["header"]["height"]
        ref_left = rendered[12].crop((0, hy, counter_left_x - 4, hy + hh))
        ref_date_bbox = _gold_date_bbox(rendered[12])
        self.assertIsNotNone(ref_date_bbox)
        for idx in (1, 9, 10, 11):
            with self.subTest(item_index=idx):
                left_crop = rendered[idx].crop((0, hy, counter_left_x - 4, hy + hh))
                self.assertEqual(
                    _gold_date_bbox(rendered[idx]),
                    ref_date_bbox,
                    f"Header date shifted on {idx} / 12 vs 12 / 12",
                )
                self.assertEqual(
                    left_crop.tobytes(),
                    ref_left.tobytes(),
                    f"Header title/divider/date shifted on {idx} / 12 vs 12 / 12",
                )

    def test_shorts_bar_base_has_no_gold_and_landscape_keeps_spine(self):
        def _is_gold(px):
            return px[0] > 180 and px[1] > 130 and px[2] < 90 and px[3] > 50

        with self.subTest("zero gold pixels across the Shorts lower-bar base"):
            base_plane = overlay._build_bar_layers(
                self.style,
                rank=2, title="Misty", artist="Junggigo", peak=2,
                release_date="2026.12.08", months_on_chart=1, views=32_487,
                ranked=False, item_index=2, total_items=6,
            )["base_plane"]
            gold = [i for i, px in enumerate(base_plane.getdata()) if _is_gold(px)]
            self.assertEqual(gold, [], f"Unexpected gold pixels in lower bar base: {gold[:8]}")

        with self.subTest("landscape 16:9 broadcast bar keeps its gold left spine"):
            land_style = overlay.load_style()
            self.assertEqual(land_style["bar"]["spine_width"], 7)
            land_layers = overlay._build_bar_layers(
                land_style,
                rank=1, title="Misty", artist="Junggigo", peak=1,
                release_date="2026.12.08", months_on_chart=1, views=32_487,
                ranked=True,
            )
            land_mid_y = land_layers["bar_top_l"] + land_style["bar"]["solid_height"] // 2
            spine_px = land_layers["base_plane"].getpixel((3, land_mid_y))
            self.assertTrue(all(abs(a - b) <= 10 for a, b in zip(spine_px[:3], land_style["bar"]["spine_color"])))

    def test_shorts_text_pixels_inside_symmetric_84px_safe_zone(self):
        text_only_style = copy.deepcopy(self.style)
        text_only_style["header"]["opacity"] = 0.0
        text_only_style["video_frame"]["border_alpha"] = 0

        cases = [
            ("Pastel (파스텔)", "Lee Mu Jin (이무진)", "NEW K-POP TODAY", "DEC 8", 1, 6),
            (
                "This Is An Extremely Long English Song Title With Featured Artists And Remix Subtitle",
                "Extremely Long K-Pop Artist Collective Featuring Guest Vocalists",
                "NEW K-POP RELEASES SPECIAL EXTENDED BROADCAST SHOWCASE EDITION TODAY",
                "DEC 12",
                12,
                12,
            ),
        ]
        for title, artist, hdr_title, hdr_date, idx, total in cases:
            with self.subTest(title=title[:20], idx=idx):
                hdr_bbox = overlay.build_frame_overlay_image(
                    text_only_style,
                    header_title=hdr_title, header_date=hdr_date,
                    item_index=idx, total_items=total,
                ).getbbox()
                self.assertIsNotNone(hdr_bbox)
                self.assertGreaterEqual(hdr_bbox[0], 84, f"Header text crossed x=84: {hdr_bbox}")
                self.assertLessEqual(hdr_bbox[2], 996, f"Header text crossed x=996: {hdr_bbox}")

                bar_bbox = overlay._build_bar_layers(
                    self.style,
                    rank=idx, title=title, artist=artist, peak=idx,
                    release_date="2026.12.08", months_on_chart=1, views=10_000,
                    ranked=False, item_index=idx, total_items=total,
                )["content_plane"].getbbox()
                self.assertIsNotNone(bar_bbox)
                self.assertGreaterEqual(bar_bbox[0], 84, f"Lower bar text crossed x=84: {bar_bbox}")
                self.assertLessEqual(bar_bbox[2], 855, f"Lower bar text crossed x=855 (right_safe_pad=225): {bar_bbox}")

class KpopReleasedTodayConfigTest(unittest.TestCase):
    def test_chart_definition_has_expected_shorts_settings(self):
        defn = charts.load_definition("kpop_released_today")
        self.assertEqual(defn["genre"], "kpop")
        self.assertEqual(defn["metric"], "cumulative")
        self.assertIsNone(defn["window_days"])
        self.assertIs(defn["target_date_only"], True)
        self.assertFalse(defn.get("latest_release_date_only", False))
        self.assertIs(defn["ranked"], False)
        self.assertEqual(defn["required_video_kinds"], ["mv", "live_clip"])
        self.assertEqual(defn["limit"], 6)
        self.assertEqual(defn["style"], "style_shorts.json")
        self.assertEqual(defn["clip_duration"], 9.0)
        self.assertEqual(defn["header_title"], "NEW K-POP TODAY")
        self.assertEqual(defn["playback_order"], "forward")

        # Existing charts default to reverse (countdown) playback order.
        self.assertEqual(charts.load_definition("kpop_alltime")["playback_order"], "reverse")

    def test_invalid_playback_order_raises_value_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_yaml = Path(tmp) / "charts.yaml"
            bad_yaml.write_text(
                "- name: bad_order\n"
                "  genre: kpop\n"
                "  metric: cumulative\n"
                "  window_days: null\n"
                "  limit: 5\n"
                "  playback_order: sideways\n",
                encoding="utf-8",
            )
            with mock.patch.object(charts, "CHARTS_FILE", bad_yaml):
                with self.assertRaisesRegex(ValueError, "playback_order"):
                    charts.load_definition("bad_order")

    def test_resolve_style_path_handles_relative_absolute_and_default(self):
        self.assertEqual(
            charts.resolve_style_path("style_shorts.json"),
            config.TEMPLATES_DIR / "style_shorts.json",
        )
        abs_path = Path("/tmp/custom_style.json")
        self.assertEqual(charts.resolve_style_path(str(abs_path)), abs_path)
        self.assertEqual(charts.resolve_style_path(None), config.STYLE_FILE)

    def test_resolve_style_path_accepts_a_path_from_the_repo_root(self):
        template = config.TEMPLATES_DIR / "style_shorts.json"
        self.assertEqual(
            charts.resolve_style_path(template.relative_to(Path.cwd())).resolve(),
            template,
        )
        self.assertEqual(charts.resolve_style_path(template), template)

    def test_latest_release_date_uses_the_earliest_upload_in_each_eligible_group(self):
        conn = make_db(keep_open=True)
        self.addCleanup(conn.really_close)
        today = date.today()
        yesterday = today - timedelta(days=1)
        add_channel(conn, "UC_k", genre="kpop")
        videos = [
            ("previous001", "Previous Official MV", yesterday - timedelta(days=1), 1, 9_000),
            ("reupload001", "Previous Official MV", yesterday, 1, 8_000),
            ("current0001", "Current Official MV", yesterday, 2, 1_000),
            ("audio000001", "Newer Official Audio", today, 3, 20_000),
        ]
        for video_id, title, day, song_id, views in videos:
            add_video(conn, video_id, "UC_k", title=title,
                      published_at=f"{day.isoformat()}T14:00:00Z", song_id=song_id)
            add_snapshot(conn, video_id, today.isoformat(), views)
        conn.commit()

        with mock.patch.object(db, "get_connection", return_value=conn), \
             mock.patch.object(charts.snapshot, "take_snapshot") as refresh:
            results = charts.compute_chart("kpop_released_today", today=today)

        self.assertEqual([r["id"] for r in results], ["current0001"])
        self.assertEqual(results[0]["release_date"], yesterday.strftime("%Y.%m.%d"))
        self.assertEqual(set(refresh.call_args.kwargs["video_ids"]), {"current0001"})

    def test_compute_chart_kpop_released_today_selects_highest_viewed_official_releases(self):
        conn = make_db(keep_open=True)
        self.addCleanup(conn.really_close)
        today = date.today()
        today_iso = today.isoformat()
        yesterday_iso = (today - timedelta(days=1)).isoformat()
        add_channel(conn, "UC_k", genre="kpop", display_name="K-Pop Channel")

        add_video(conn, "indie000001", "UC_k", title="Indie Track MV",
                  published_at=f"{yesterday_iso}T14:00:00Z", song_id=1)
        add_video(conn, "major000001", "UC_k", title="Major Comeback Official MV",
                  published_at=f"{yesterday_iso}T09:00:00Z", song_id=2)
        add_video(conn, "live0000001", "UC_k", title="Vocalist Live Clip",
                  published_at=f"{(today - timedelta(days=2)).isoformat()}T12:00:00Z", song_id=3)
        add_video(conn, "audio000001", "UC_k", title="Audio Only (Official Audio)",
                  published_at=f"{yesterday_iso}T10:00:00Z", song_id=4)
        add_video(conn, "oldhit00001", "UC_k", title="Three Days Old MV",
                  published_at=f"{(today - timedelta(days=3)).isoformat()}T10:00:00Z", song_id=5)

        add_snapshot(conn, "indie000001", today_iso, 15_000)
        add_snapshot(conn, "major000001", today_iso, 4_200_000)
        add_snapshot(conn, "live0000001", today_iso, 850_000)
        add_snapshot(conn, "audio000001", today_iso, 9_000_000)
        add_snapshot(conn, "oldhit00001", today_iso, 12_000_000)
        conn.commit()

        with mock.patch.object(db, "get_connection", return_value=conn), \
             mock.patch.object(charts.snapshot, "take_snapshot"):
            results = charts.compute_chart("kpop_released_today", today=today)

        self.assertEqual(
            [r["id"] for r in results],
            ["major000001", "indie000001"],
        )


@unittest.skipUnless(_HAS_FFMPEG, "ffmpeg and ffprobe are required for Shorts cache/E2E tests")
class ShortsPipelineAndE2ETest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.raw_dir = self.root / "raw"
        self.raw_dir.mkdir()
        self.clips_dir = self.root / "clips"
        self.clips_dir.mkdir()
        self.charts_dir = self.root / "charts"
        self.charts_dir.mkdir()

    def test_shorts_chart_trims_raw_clips_and_sets_counters_and_header(self):
        cached_id = "cach1234567"
        fresh_id = "frsh1234567"
        cached_raw = _write_mp4_from_samples(
            _tone_segment(15.0, -10.0),
            str(self.raw_dir / f"{cached_id}_1440p.mp4"),
        )
        self.addCleanup(encoding._forget_duration, cached_raw)

        with mock.patch.object(encoding, "RAW_CACHE_DIR", str(self.raw_dir)):
            encoding.write_raw_window(cached_raw, "60.00", "75.00")

        csv_path = self.charts_dir / "kpop_released_today.csv"
        fieldnames = [
            "rank", "title", "artist", "url", "peak", "is_new_entry",
            "start", "end", "years_on_chart", "release_date",
            "last_views", "last_rank", "views_baseline", "views_baseline_at",
        ]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow({
                "rank": "1", "title": "Latest Hit", "artist": "Artist One",
                "url": f"https://www.youtube.com/watch?v={fresh_id}",
                "peak": "", "is_new_entry": "false",
                "start": "00:01:00", "end": "00:01:15",
                "years_on_chart": "1", "release_date": "2026.12.04",
                "last_views": "100000", "last_rank": "",
                "views_baseline": "", "views_baseline_at": "",
            })
            writer.writerow({
                "rank": "2", "title": "Cached Hit", "artist": "Artist Two",
                "url": f"https://www.youtube.com/watch?v={cached_id}",
                "peak": "", "is_new_entry": "false",
                "start": "00:01:00", "end": "00:01:15",
                "years_on_chart": "1", "release_date": "2026.12.03",
                "last_views": "50000", "last_rank": "",
                "views_baseline": "", "views_baseline_at": "",
            })

        download_calls = []
        encode_calls = []
        transition_calls = []
        concat_order = []
        ensure_calls = []
        pick_calls = []
        saved_rows = []

        def fake_pick(url, clip_duration=15.0, extra_excluded=()):
            pick_calls.append((url, clip_duration))
            return (42.0, 42.0 + clip_duration)

        def fake_download(rank, url, start, end, min_height=None):
            download_calls.append((rank, url, start, end, min_height))
            fresh_raw = _write_mp4_from_samples(
                _tone_segment(15.0, -10.0),
                str(self.raw_dir / f"{fresh_id}_1440p.mp4"),
            )
            self.addCleanup(encoding._forget_duration, fresh_raw)
            return fresh_raw

        def fake_ensure(rank, url, start, end, raw_clip, min_height=None):
            ensure_calls.append((rank, start, end, min_height))
            return raw_clip

        def fake_encode(style, raw_clip, **kwargs):
            encode_calls.append((style, raw_clip, kwargs))
            return f"seg_{kwargs['rank']}.mp4"

        def fake_transition(*args, **kwargs):
            transition_calls.append((args, kwargs))
            return "trans.mp4"

        def fake_concat(pieces, **kwargs):
            concat_order.extend(p.video_path for p in pieces)

        def fake_save(songs, *args, **kwargs):
            saved_rows.extend(dict(s) for s in songs)

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(config, "CHARTS_DIR", self.charts_dir))
            stack.enter_context(mock.patch.object(encoding, "RAW_CACHE_DIR", str(self.raw_dir)))
            stack.enter_context(mock.patch.object(pipeline, "CLIPS_DIR", str(self.clips_dir)))
            stack.enter_context(mock.patch.object(pipeline, "_select_backend", return_value=(lambda urls: {}, lambda *a, **k: [])))
            stack.enter_context(mock.patch.object(pipeline, "detect_render_backend", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "ensure_raw_quality", side_effect=fake_ensure))
            stack.enter_context(mock.patch.object(pipeline, "pick_clip", side_effect=fake_pick))
            stack.enter_context(mock.patch.object(pipeline, "download_song", side_effect=fake_download))
            stack.enter_context(mock.patch.object(pipeline, "encode_song", side_effect=fake_encode))
            stack.enter_context(mock.patch.object(pipeline, "encode_transition", side_effect=fake_transition))
            stack.enter_context(mock.patch.object(pipeline, "concatenate_clips", side_effect=fake_concat))
            stack.enter_context(mock.patch.object(pipeline, "save_run_state", side_effect=fake_save))
            stack.enter_context(mock.patch.object(encoding, "download_extended_clip", side_effect=RuntimeError("no lead-in")))
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.run_pipeline(
                    csv_file=str(csv_path),
                    offline=True,
                    download_workers=1,
                    encode_workers=1,
                )

        # Cached 15s clip is reused without downloading; its shared 15s .window sidecar stays intact.
        self.assertEqual(len(download_calls), 1)
        self.assertEqual(download_calls[0][1], f"https://www.youtube.com/watch?v={fresh_id}")
        self.assertEqual(download_calls[0][2], "42.00")
        self.assertEqual(download_calls[0][3], "57.00")
        self.assertEqual(download_calls[0][4], encoding.MIN_RAW_HEIGHT)
        self.assertEqual(pick_calls, [(f"https://www.youtube.com/watch?v={fresh_id}", 15.0)])

        self.assertEqual(ensure_calls, [("2", "60.00", "75.00", encoding.MIN_RAW_HEIGHT)])
        with mock.patch.object(encoding, "RAW_CACHE_DIR", str(self.raw_dir)):
            self.assertEqual(encoding.read_raw_window(cached_raw), ("60.00", "75.00"))

        by_title = {r["title"]: r for r in saved_rows}
        self.assertEqual((by_title["Cached Hit"]["start"], by_title["Cached Hit"]["end"]), ("60.00", "69.00"))
        self.assertEqual((by_title["Latest Hit"]["start"], by_title["Latest Hit"]["end"]), ("42.00", "51.00"))

        # playback_order=forward: highest-profile rank 1 opens at 1/2, followed by rank 2 at 2/2.
        self.assertEqual(concat_order, ["seg_1.mp4", "seg_2.mp4"])
        by_enc_title = {kw["title"]: (style, kw) for style, _, kw in encode_calls}
        self.assertEqual(by_enc_title["Latest Hit"][0]["layout"], "vertical_stack")
        self.assertEqual(by_enc_title["Latest Hit"][1]["item_index"], 1)
        self.assertEqual(by_enc_title["Latest Hit"][1]["total_items"], 2)
        self.assertEqual(by_enc_title["Cached Hit"][1]["item_index"], 2)
        self.assertEqual(by_enc_title["Cached Hit"][1]["total_items"], 2)
        # Header date derives from latest song release date (2026.12.04 -> DEC 4), not today's date.
        for _, kw in by_enc_title.values():
            self.assertEqual(kw["max_duration"], 9.0)
            self.assertEqual(kw["header_title"], "NEW K-POP TODAY")
            self.assertEqual(kw["header_date"], "DEC 4")
        # Only Clip 1 opens with the cold-open intro; offline it keeps the cached chorus window.
        self.assertEqual(
            by_enc_title["Latest Hit"][1]["shorts_intro"],
            shorts_intro.IntroCopy("DEC 4, 2026", ("NEW K-POP TODAY",)),
        )
        self.assertNotIn("shorts_intro", by_enc_title["Cached Hit"][1])

        self.assertEqual(len(transition_calls), 1)
        t_kw = transition_calls[0][1]
        self.assertEqual(t_kw["max_duration"], 9.0)
        self.assertEqual(t_kw["header_title"], "NEW K-POP TODAY")
        self.assertEqual(t_kw["header_date"], "DEC 4")
        self.assertEqual(t_kw["style"]["layout"], "vertical_stack")
        self.assertEqual(t_kw["item_index_a"], 1)
        self.assertEqual(t_kw["item_index_b"], 2)
        self.assertEqual(t_kw["total_items"], 2)

    def test_shorts_and_landscape_reuse_the_same_raw_clips(self):
        samples = {
            "fresh000001": None,
            "legacy00001": _tone_segment(20.0, -10.0),
            "pause000001": (
                _tone_segment(8.0, -10.0)
                + _tone_segment(1.0, -65.0)
                + _tone_segment(6.0, -10.0)
            ),
        }
        paths = {key: str(self.raw_dir / f"{key}_64p.mp4") for key in samples}
        csv_path = self.root / "songs.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["rank", "title", "artist", "url", "last_views", "release_date"])
            for rank, key in enumerate(samples, 1):
                writer.writerow([rank, key, "Artist", f"https://youtu.be/{key}", 100, "2026.12.05"])

        def download(rank, url, start, end, min_height):
            key = url.rsplit("/", 1)[-1]
            path = _write_mp4_from_samples(
                _tone_segment(float(end) - float(start), -10.0), paths[key],
            )
            encoding.write_raw_window(path, start, end)
            return path

        def download_section(url, dest, window_start, window_end, extra_args, **_kwargs):
            _write_mp4_from_samples(
                _tone_segment(float(window_end) - float(window_start), -10.0), dest,
            )
            return subprocess.CompletedProcess([], 0, "", "")

        def assert_encodes(clip_duration):
            # Clip 1 (rank 3) plays over its pre-chorus lead-in, a run-folder
            # download from before its shared raw clip's start to that start
            # plus the clip length.
            encoded = {c.args[1]: c.kwargs["max_duration"] for c in encode.call_args_list}
            lead_in = os.path.join(self.clips_dir, "songs", "intro_raw_rank3.mp4")
            self.assertEqual(set(encoded), {paths["fresh000001"], paths["legacy00001"], lead_in})
            self.assertEqual(encoded[paths["fresh000001"]], clip_duration)
            self.assertEqual(encoded[paths["legacy00001"]], clip_duration)
            self.assertGreater(encoded[lead_in], clip_duration)
            url, _dest, window_start, window_end, _args = section.call_args.args
            self.assertEqual(url, "https://youtu.be/pause000001")
            self.assertLess(float(window_start), 60.0)
            self.assertEqual(window_end, f"{60.0 + clip_duration:.2f}")

        def shared_cache_removals():
            raw_root = os.path.realpath(self.raw_dir)
            return [
                c.args[0] for c in remove.call_args_list
                if os.path.commonpath([raw_root, os.path.realpath(c.args[0])]) == raw_root
            ]

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(encoding, "RAW_CACHE_DIR", str(self.raw_dir)))
            stack.enter_context(mock.patch.object(encoding, "probe_height", return_value=64))
            stack.enter_context(mock.patch.object(pipeline, "CLIPS_DIR", str(self.clips_dir)))
            stack.enter_context(mock.patch.object(pipeline, "_select_backend", return_value=(lambda urls: {}, None)))
            stack.enter_context(mock.patch.object(pipeline, "detect_render_backend", return_value=None))
            stack.enter_context(mock.patch.object(encoding, "_quality_is_known", return_value=True))
            stack.enter_context(mock.patch.object(pipeline, "pick_clip", side_effect=lambda url, clip_duration=15: (42, 42 + clip_duration)))
            fetch = stack.enter_context(mock.patch.object(pipeline, "download_song", side_effect=download))
            encode = stack.enter_context(mock.patch.object(pipeline, "encode_song", side_effect=lambda style, raw, **kw: raw))
            stack.enter_context(mock.patch.object(pipeline, "encode_transition", return_value="transition.mp4"))
            stack.enter_context(mock.patch.object(pipeline, "concatenate_clips"))
            section = stack.enter_context(mock.patch.object(encoding, "_download_section", side_effect=download_section))
            remove = stack.enter_context(mock.patch.object(encoding, "_remove_raw_variant", wraps=encoding._remove_raw_variant))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))

            for key in ("legacy00001", "pause000001"):
                _write_mp4_from_samples(samples[key], paths[key])
                encoding.write_raw_window(paths[key], "60.00", "80.00" if key == "legacy00001" else "75.00")
                self.addCleanup(encoding._forget_duration, paths[key])
            self.addCleanup(encoding._forget_duration, paths["fresh000001"])
            self.assertTrue(pipeline.song_section.is_valid_song_clip(paths["pause000001"], duration=15))
            self.assertFalse(pipeline.song_section.is_valid_song_clip(paths["pause000001"], duration=9))

            options = dict(csv_file=str(csv_path), offline=True, download_workers=1, encode_workers=1)
            pipeline.run_pipeline(**options, style_path="style_shorts.json", clip_duration=9)
            with self.subTest("Shorts leave shared cache intact"):
                self.assertEqual(fetch.call_count, 1)
                self.assertEqual(fetch.call_args.kwargs["end"], "57.00")
                self.assertEqual(encoding.read_raw_window(paths["fresh000001"]), ("42.00", "57.00"))
                self.assertEqual(encoding.read_raw_window(paths["legacy00001"]), ("60.00", "80.00"))
                self.assertEqual(encoding.read_raw_window(paths["pause000001"]), ("60.00", "75.00"))
                self.assertTrue(section.called)
                self.assertTrue(remove.called)
                self.assertEqual(shared_cache_removals(), [])
                for path in paths.values():
                    self.assertTrue(os.path.isfile(path))
                assert_encodes(9)

            encode.reset_mock()
            pipeline.run_pipeline(**options)
            with self.subTest("Landscape reuses all raw clips"):
                self.assertEqual(fetch.call_count, 1)
                self.assertEqual(shared_cache_removals(), [])
                for path in paths.values():
                    self.assertTrue(os.path.isfile(path))
                self.assertEqual(encoding.read_raw_window(paths["fresh000001"]), ("42.00", "57.00"))
                self.assertEqual(encoding.read_raw_window(paths["legacy00001"]), ("60.00", "80.00"))
                self.assertEqual(encoding.read_raw_window(paths["pause000001"]), ("60.00", "75.00"))
                assert_encodes(15)

    def test_vertical_stack_repairs_counters_when_song_fails(self):
        csv_path = self.charts_dir / "kpop_released_today.csv"
        fieldnames = [
            "rank", "title", "artist", "url", "peak", "is_new_entry",
            "start", "end", "years_on_chart", "release_date",
            "last_views", "last_rank", "views_baseline", "views_baseline_at",
        ]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for rank in (1, 2, 3):
                writer.writerow({
                    "rank": str(rank), "title": f"Song {rank}", "artist": f"Artist {rank}",
                    "url": f"https://www.youtube.com/watch?v=vid0000000{rank}",
                    "peak": "", "is_new_entry": "false",
                    "start": "60.00", "end": "69.00",
                    "years_on_chart": "1", "release_date": "2026.12.05",
                    "last_views": "10000", "last_rank": "",
                    "views_baseline": "", "views_baseline_at": "",
                })

        final_counters = {}
        final_intros = {}
        transition_counters = []

        def fake_download(rank, url, start, end, min_height=None):
            if str(rank) == "2":
                raise RuntimeError("Private video")
            return f"raw_{rank}.mp4"

        def fake_encode(style, raw_clip, **kwargs):
            final_counters[str(kwargs["rank"])] = (kwargs["item_index"], kwargs["total_items"])
            final_intros[str(kwargs["rank"])] = kwargs.get("shorts_intro")
            return f"seg_{kwargs['rank']}.mp4"

        def fake_transition(*args, **kwargs):
            transition_counters.append((
                kwargs.get("item_index_a"),
                kwargs.get("item_index_b"),
                kwargs.get("total_items"),
            ))
            return "trans.mp4"

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(config, "CHARTS_DIR", self.charts_dir))
            stack.enter_context(mock.patch.object(pipeline, "CLIPS_DIR", str(self.clips_dir)))
            stack.enter_context(mock.patch.object(pipeline, "_select_backend", return_value=(lambda urls: {}, lambda *a, **k: [])))
            stack.enter_context(mock.patch.object(pipeline, "detect_render_backend", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "cached_clip", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "pick_clip", return_value=(60.0, 75.0)))
            stack.enter_context(mock.patch.object(pipeline, "download_song", side_effect=fake_download))
            stack.enter_context(mock.patch.object(pipeline, "encode_song", side_effect=fake_encode))
            stack.enter_context(mock.patch.object(pipeline, "encode_transition", side_effect=fake_transition))
            stack.enter_context(mock.patch.object(pipeline, "concatenate_clips"))
            stack.enter_context(mock.patch.object(pipeline, "save_run_state"))
            stack.enter_context(mock.patch.object(encoding, "download_extended_clip", side_effect=RuntimeError("no lead-in")))
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.run_pipeline(
                    csv_file=str(csv_path),
                    offline=True,
                    download_workers=1,
                    encode_workers=1,
                )

        # Forward playback order is rank 1 then rank 3; surviving counters re-number to 1/2 and 2/2.
        self.assertEqual(final_counters, {"1": (1, 2), "3": (2, 2)})
        self.assertEqual(transition_counters, [(1, 2, 2)])
        # Counter repairs keep the cold-open intro on Clip 1 only.
        self.assertIsNotNone(final_intros["1"])
        self.assertIsNone(final_intros["3"])

    def _run_short_chart(self, chart_csv, ranks):
        csv_path = self.charts_dir / chart_csv
        fieldnames = [
            "rank", "title", "artist", "url", "peak", "is_new_entry",
            "start", "end", "years_on_chart", "release_date",
            "last_views", "last_rank", "views_baseline", "views_baseline_at",
        ]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for rank in ranks:
                writer.writerow({
                    "rank": str(rank), "title": f"Song {rank}", "artist": f"Artist {rank}",
                    "url": f"https://www.youtube.com/watch?v=vid0000000{rank}",
                    "peak": "", "is_new_entry": "false",
                    "start": "60.00", "end": "69.00",
                    "years_on_chart": "1", "release_date": "2026.12.05",
                    "last_views": str(100000 - rank), "last_rank": "",
                    "views_baseline": "", "views_baseline_at": "",
                })
        encodes, transitions = {}, []

        def fake_encode(style, raw_clip, **kwargs):
            encodes[kwargs["rank"]] = kwargs
            return f"seg_{kwargs['rank']}.mp4"

        def fake_transition(*args, **kwargs):
            transitions.append(kwargs)
            return "trans.mp4"

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(config, "CHARTS_DIR", self.charts_dir))
            stack.enter_context(mock.patch.object(pipeline, "CLIPS_DIR", str(self.clips_dir)))
            stack.enter_context(mock.patch.object(pipeline, "_select_backend", return_value=(lambda urls: {}, lambda *a, **k: [])))
            stack.enter_context(mock.patch.object(pipeline, "detect_render_backend", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "cached_clip", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "pick_clip", return_value=(60.0, 75.0)))
            stack.enter_context(mock.patch.object(pipeline, "download_song", side_effect=lambda rank, *a, **k: f"raw_{rank}.mp4"))
            stack.enter_context(mock.patch.object(pipeline, "encode_song", side_effect=fake_encode))
            stack.enter_context(mock.patch.object(pipeline, "encode_transition", side_effect=fake_transition))
            stack.enter_context(mock.patch.object(pipeline, "concatenate_clips"))
            stack.enter_context(mock.patch.object(pipeline, "save_run_state"))
            stack.enter_context(mock.patch.object(encoding, "download_extended_clip", side_effect=RuntimeError("no lead-in")))
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.run_pipeline(
                    csv_file=str(csv_path),
                    offline=True,
                    download_workers=1,
                    encode_workers=1,
                )
        return encodes, transitions

    def test_ranked_short_passes_the_play_order_rank_ladder_to_every_piece(self):
        encodes, transitions = self._run_short_chart("kpop_female_solo_top10_short.csv", (1, 2, 3))
        ladder = ((3, "Artist 3", "Song 3"), (2, "Artist 2", "Song 2"), (1, "Artist 1", "Song 1"))
        self.assertEqual(set(encodes), {"1", "2", "3"})
        for kwargs in encodes.values():
            self.assertEqual(kwargs["rank_ladder"], ladder)
        self.assertEqual(
            sorted((t["ladder_ranks"], t["rank_ladder"]) for t in transitions),
            [(("2", "1"), ladder), (("3", "2"), ladder)],
        )

    def test_unranked_daily_short_gets_no_rank_ladder(self):
        encodes, transitions = self._run_short_chart("kpop_released_today.csv", (1, 2))
        self.assertEqual(set(encodes), {"1", "2"})
        for kwargs in (*encodes.values(), *transitions):
            self.assertNotIn("rank_ladder", kwargs)
            self.assertNotIn("ladder_ranks", kwargs)

    def test_real_ffmpeg_vertical_shorts_compilation_is_9x16_steady_and_sample_aligned(self):
        base_style = copy.deepcopy(overlay.load_style(config.TEMPLATES_DIR / "style_shorts.json"))
        # Half-scale 540x960 exercises the exact vertical_stack FFmpeg graph quickly.
        scale = 0.5
        cw, ch, fps = 540, 960, 30
        style = copy.deepcopy(base_style)
        style["canvas"] = {"width": cw, "height": ch, "fps": fps}
        style["video_frame"]["y"] = int(base_style["video_frame"]["y"] * scale)
        style["video_frame"]["height"] = int(base_style["video_frame"]["height"] * scale)
        style["video_frame"]["blur_sigma"] = 12
        style["header"]["y"] = int(base_style["header"]["y"] * scale)
        style["header"]["height"] = int(base_style["header"]["height"] * scale)
        style["header"]["spine_x"] = int(base_style["header"]["spine_x"] * scale)
        style["header"]["spine_width"] = (
            0 if base_style["header"]["spine_width"] == 0
            else max(2, int(base_style["header"]["spine_width"] * scale))
        )
        style["header"]["margin_left"] = int(base_style["header"]["margin_left"] * scale)
        style["header"]["margin_right"] = int(base_style["header"]["margin_right"] * scale)
        style["header"]["fontsize"] = 18
        style["header"]["date_fontsize"] = 16
        style["header"]["counter_fontsize"] = 15
        style["bar"]["y"] = int(base_style["bar"]["y"] * scale)
        style["bar"]["solid_height"] = int(base_style["bar"]["solid_height"] * scale)
        style["bar"]["fade_height"] = int(base_style["bar"]["fade_height"] * scale)
        style["bar"]["spine_x"] = int(base_style["bar"]["spine_x"] * scale)
        style["bar"]["spine_width"] = (
            0 if base_style["bar"]["spine_width"] == 0
            else max(2, int(base_style["bar"]["spine_width"] * scale))
        )
        style["bar"]["margin_left"] = int(base_style["bar"]["margin_left"] * scale)
        style["bar"]["right_safe_pad"] = int(base_style["bar"]["right_safe_pad"] * scale)
        style["title"]["fontsize"] = 26
        style["title"]["min_fontsize"] = 14
        style["title"]["artist_fontsize"] = 18
        style["title"]["artist_min_fontsize"] = 12
        style["meta"]["fontsize"] = 14
        trans_dur = style["transition"]["duration"]

        with tempfile.TemporaryDirectory() as work:
            raws = []
            # Clip 0 is a 15s cached clip; Clip 1 is a fresh 9s clip. Both cap to 9.0s.
            for idx, (dur, seed) in enumerate(((15.0, 101), (9.0, 202))):
                raw_path = os.path.join(work, f"raw_{idx}.mp4")
                subprocess.run([
                    "ffmpeg", "-v", "error", "-y",
                    "-f", "lavfi", "-i", f"testsrc2=size=640x360:rate=30:duration={dur}",
                    "-f", "lavfi", "-i", f"anoisesrc=color=white:amplitude=0.3:seed={seed}:sample_rate=44100:duration={dur}",
                    "-af", "aformat=channel_layouts=stereo",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "128k", "-shortest", raw_path,
                ], check=True)
                self.addCleanup(encoding._forget_duration, raw_path)
                raws.append(raw_path)

            seg0 = encoding.encode_song(
                style, raws[0], rank=2, title="My Santa", artist="Hyolyn",
                peak=2, entry_type="", views=100, release_date="2026.12.05",
                months_on_chart=1, codec=None, head_trim=0.0, tail_trim=trans_dur,
                clips_dir=work, ranked=False, max_duration=9.0,
                item_index=1, total_items=2, header_title="NEW K-POP TODAY", header_date="DEC 5",
            )
            seg1 = encoding.encode_song(
                style, raws[1], rank=1, title="Second Song", artist="Artist B",
                peak=1, entry_type="", views=200, release_date="2026.12.05",
                months_on_chart=1, codec=None, head_trim=trans_dur, tail_trim=0.0,
                clips_dir=work, ranked=False, max_duration=9.0,
                item_index=2, total_items=2, header_title="NEW K-POP TODAY", header_date="DEC 5",
            )
            trans = os.path.join(work, "t01.mp4")
            encoding.encode_transition(
                raws[0], raws[1], cw, ch, fps, trans,
                codec=None, video_transition="fade", duration=trans_dur, max_duration=9.0,
                style=style, header_title="NEW K-POP TODAY", header_date="DEC 5",
                item_index_a=1, item_index_b=2, total_items=2,
            )
            final = os.path.join(work, "final_shorts.mp4")
            encoding.concatenate_clips(
                [
                    encoding.SongPiece(seg0, raws[0], 0.0, trans_dur, transition_after=trans),
                    encoding.SongPiece(seg1, raws[1], trans_dur, 0.0, transition_after=None),
                ],
                output_path=final, codec=None, cw=cw, ch=ch, fps=fps,
            )

            # Confirm exact 9:16 dimensions, exact frame count, steady header in transition, and aligned audio.
            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "v:0",
                 "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", final],
                capture_output=True, text=True, check=True,
            )
            self.assertEqual(probe.stdout.strip(), f"{cw}x{ch}")

            expected_frames = round((18.0 - trans_dur) * fps)
            frames = _count_video_frames(final)
            self.assertEqual(frames, expected_frames)

            # Sample early, mid, and late transition frames to confirm the full-bleed
            # header rail and title stay intact with zero gold spine while the counter crossfades 1 / 2 -> 2 / 2.
            hdr_y = style["header"]["y"]
            hdr_mid_y = hdr_y + style["header"]["height"] // 2
            title_box = (
                style["header"]["margin_left"],
                hdr_y + 8,
                style["header"]["margin_left"] + 160,
                hdr_y + style["header"]["height"] - 8,
            )
            counter_box = (
                cw - style["header"]["margin_right"] - 50,
                hdr_y + 8,
                cw - style["header"]["margin_right"] + 2,
                hdr_y + style["header"]["height"] - 8,
            )
            trans_samples = {}
            for label, ts in (("early", "0.00"), ("mid", "0.20"), ("late", "0.35")):
                sample_png = os.path.join(work, f"{label}_trans.png")
                subprocess.run([
                    "ffmpeg", "-v", "error", "-y", "-ss", ts, "-i", trans,
                    "-frames:v", "1", sample_png,
                ], check=True)
                sample_img = Image.open(sample_png)
                px = sample_img.getpixel((1, hdr_mid_y))
                self.assertFalse(px[0] > 180 and px[1] > 130 and px[2] < 90, f"{label} unexpected gold spine {px}")
                rail_px = sample_img.getpixel((1, hdr_y))
                self.assertGreater(rail_px[0], px[0] + 30, f"{label} header top rail missing at x=1: {rail_px} vs {px}")
                title_crop = sample_img.crop(title_box).convert("L")
                counter_crop = sample_img.crop(counter_box).convert("L")
                self.assertGreater(max(title_crop.tobytes()), 180)
                self.assertGreater(max(counter_crop.tobytes()), 150)
                trans_samples[label] = (title_crop, counter_crop)

            # Top-header counter changes from 1 / 2 to 2 / 2 while the steady title stays intact.
            counter_delta = ImageChops.difference(
                trans_samples["early"][1], trans_samples["late"][1],
            ).tobytes()
            self.assertGreater(max(counter_delta), 80)
            title_delta = ImageChops.difference(
                trans_samples["early"][0], trans_samples["late"][0],
            ).tobytes()
            self.assertLess(sum(title_delta) / len(title_delta), 15.0)

            # Confirm bar entrance and bar exit both play at their scheduled frame windows without any gold spine.
            bar_y = style["bar"]["y"]
            bar_mid_y = bar_y + style["bar"]["solid_height"] // 2
            bar_text_box = (
                style["bar"]["margin_left"],
                bar_y + 8,
                style["bar"]["margin_left"] + 160,
                bar_y + style["bar"]["solid_height"] - 8,
            )
            for label, ts, expect_bar in (
                ("lead_bare", "0.10", False),
                ("mid_enter", "0.60", True),
                ("mid_exit",  "8.20", True),
            ):
                frame_png = os.path.join(work, f"seg0_{label}.png")
                subprocess.run([
                    "ffmpeg", "-v", "error", "-y", "-ss", ts, "-i", seg0,
                    "-frames:v", "1", frame_png,
                ], check=True)
                frame_img = Image.open(frame_png)
                sp = frame_img.getpixel((1, bar_mid_y))
                self.assertFalse(sp[0] > 180 and sp[1] > 130 and sp[2] < 90, f"{label} unexpected gold spine {sp}")
                rail_px = frame_img.getpixel((1, bar_y))
                rail_visible = rail_px[0] > sp[0] + 30
                text_peak = max(frame_img.crop(bar_text_box).convert("L").tobytes())
                self.assertEqual(rail_visible, expect_bar, f"{label} at t={ts}s rail={rail_px} mid={sp}")
                if expect_bar:
                    self.assertGreater(text_peak, 160, f"{label} at t={ts}s missing bar text")

            sr, samples = _decode_mono_pcm(final, os.path.join(work, "final.wav"))
            expected_samples = frames * (sr // fps)
            self.assertGreaterEqual(len(samples), expected_samples)
            self.assertLessEqual(len(samples), expected_samples + 2048)
            self.assertEqual(_find_level_dips(samples, sr), [])

    def test_slideleft_transition_keeps_steady_header_stationary_while_counter_crossfades(self):
        style = copy.deepcopy(overlay.load_style(config.TEMPLATES_DIR / "style_shorts.json"))
        cw = style["canvas"]["width"]
        ch = style["canvas"]["height"]
        fps = style["canvas"]["fps"]
        trans_dur = style["transition"]["duration"]

        with tempfile.TemporaryDirectory() as work:
            raws = []
            for idx, color in enumerate(("0x204080", "0x804020")):
                raw_path = os.path.join(work, f"raw_{idx}.mp4")
                subprocess.run([
                    "ffmpeg", "-v", "error", "-y",
                    "-f", "lavfi", "-i", f"color=c={color}:s=640x360:r=30:d=1.0",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    raw_path,
                ], check=True)
                self.addCleanup(encoding._forget_duration, raw_path)
                raws.append(raw_path)

            trans = os.path.join(work, "trans_slideleft.mp4")
            encoding.encode_transition(
                raws[0], raws[1], cw, ch, fps, trans,
                codec=None, video_transition="slideleft", duration=trans_dur,
                style=style, header_title="NEW K-POP TODAY", header_date="DEC 4",
                item_index_a=1, item_index_b=2, total_items=2,
            )

            hdr_y = style["header"]["y"]
            hdr_h = style["header"]["height"]
            hdr_mid_y = hdr_y + hdr_h // 2
            hdr_ml = style["header"]["margin_left"]
            hdr_mr = style["header"]["margin_right"]
            title_box = (hdr_ml, hdr_y + 12, hdr_ml + 348, hdr_y + hdr_h - 12)
            counter_box = (cw - hdr_mr - 110, hdr_y + 12, cw - hdr_mr + 2, hdr_y + hdr_h - 12)

            samples = {}
            for label, ts in (("early", "0.00"), ("mid", "0.20"), ("late", "0.35")):
                out_png = os.path.join(work, f"{label}.png")
                subprocess.run([
                    "ffmpeg", "-v", "error", "-y", "-ss", ts, "-i", trans,
                    "-frames:v", "1", out_png,
                ], check=True)
                im = Image.open(out_png)
                for sx in (0, 2, 5, 6):
                    px = im.getpixel((sx, hdr_mid_y))
                    self.assertFalse(px[0] > 180 and px[1] > 130 and px[2] < 90, f"{label} unexpected gold spine at x={sx}: {px}")
                rail_px = im.getpixel((2, hdr_y))
                mid_px = im.getpixel((2, hdr_mid_y))
                self.assertGreater(rail_px[0], mid_px[0] + 40, f"{label} full-bleed header rail missing at x=2: {rail_px} vs {mid_px}")
                title_crop = im.crop(title_box).convert("L")
                counter_crop = im.crop(counter_box).convert("L")
                self.assertGreater(max(title_crop.tobytes()), 200)
                self.assertGreater(max(counter_crop.tobytes()), 160)
                samples[label] = (title_crop, counter_crop)

            # Steady header title stays stationary across early -> mid -> late (no slide).
            for pair_label, other in (("early-mid", "mid"), ("early-late", "late")):
                t_diff = ImageChops.difference(samples["early"][0], samples[other][0]).tobytes()
                self.assertLess(
                    sum(t_diff) / len(t_diff), 12.0,
                    f"Header title shifted during slideleft ({pair_label})",
                )
            # Top-header counter crossfades cleanly from 1 / 2 to 2 / 2.
            c_diff = ImageChops.difference(samples["early"][1], samples["late"][1]).tobytes()
            self.assertGreater(max(c_diff), 100)


if __name__ == "__main__":
    unittest.main()
