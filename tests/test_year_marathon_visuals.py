"""
Tests for the 2006-2026 Top 10 by year 16:9 visuals:
- Year Chapter Card overlay renderer and timing/geometry guarantees.
- Persistent year tag and retrospective Row 2 in the 16:9 lower-third bar.
- 16:9 multi-year marathon thumbnail copy, layout, and JPEG ceiling.
"""

import unittest

import numpy as np
from PIL import Image

from . import context
from render import bookends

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


if __name__ == "__main__":
    unittest.main()
