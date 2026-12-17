"""
Every overlay element of a 9:16 Short stays clear of the YouTube Shorts app
chrome, measured on rendered overlay pixels rather than read off the style.

Safe zones, in 1080x1920 video pixels, from phone screenshots of the Shorts
player: the top toolbar ends near y=251 and YouTube's own top safe line is
y=270; the channel name, title, and scrubber start near y=1713 and the
Android bottom safe line is y=1536; the side crop takes about 55 px a side;
the right action rail covers x > 899 from about y=1059 down.
"""

import copy
import unittest

from . import context
from render import overlay
from shared import config

_ = context

SAFE_TOP = 270
SAFE_BOTTOM = 1500
SAFE_LEFT = 84
SAFE_RIGHT = 996
RAIL_TOP = 1000
RAIL_PAD = 225

SHORT_STYLES = ("style_shorts_ranked.json", "style_shorts.json")

LONG_HEADER = "4TH GEN GIRL GROUPS AND A VERY LONG CHART NAME"
LONG_LADDER = tuple(
    (rank, f"Artist With A Very Long Name {rank}", f"A Very Long Song Title Number {rank}")
    for rank in range(10, 0, -1)
)
WORST_BARS = (
    dict(rank=10, title="POP/STARS (ft. Madison Beer, (G)I-DLE, Jaira Burns)", artist="K/DA",
         views=744_929_531, view_sources="PERF:51,AUDIO:39,MV:5,DANCE:4,LIVE:1,LYRIC:<1"),
    dict(rank=1, title="How You Like That", artist="BLACKPINK", views=2_075_887_260,
         view_sources="PERF:52,MV:36,AUDIO:8,LIVE:4", views_label="PERF VIEWS:"),
    dict(rank=7, title="A Very Long Song Title That Has To Shrink Or Ellipsize",
         artist="An Artist With A Very Long Featured Guest Credit", views=9_999_999_999,
         view_sources="MV:20,PERF:20,AUDIO:20,DANCE:20,LIVE:10,LYRIC:10"),
)


def _alpha_rows(img):
    """`(top, bottom)` of the rows holding any non-transparent pixel, or None."""
    bbox = img.getbbox()
    return None if bbox is None else (bbox[1], bbox[3])


class ShortsSafeZoneTest(unittest.TestCase):
    def _styles(self):
        for name in SHORT_STYLES:
            style = overlay.load_style(config.TEMPLATES_DIR / name)
            self.assertTrue(overlay.is_vertical_stack(style), name)
            yield name, style

    def _assert_inside(self, label, box, *, right_limit=SAFE_RIGHT):
        x0, y0, x1, y1 = box
        self.assertGreaterEqual(y0, SAFE_TOP, f"{label} top {y0} is under the top toolbar: {box}")
        self.assertLessEqual(y1, SAFE_BOTTOM, f"{label} bottom {y1} is under the bottom chrome: {box}")
        self.assertGreaterEqual(x0, SAFE_LEFT, f"{label} left {x0} is in the side crop: {box}")
        self.assertLessEqual(x1, right_limit, f"{label} right {x1} is in the side crop or rail: {box}")
        if y1 > RAIL_TOP:
            self.assertLessEqual(x1, 1080 - RAIL_PAD, f"{label} reaches the action rail: {box}")

    def _header_boxes(self, style, ladder):
        """`(strip_rows, ink_box)` of the header (and ladder) as drawn on a frame overlay."""
        kwargs = dict(
            header_title=LONG_HEADER, header_subtitle="TOP SONG EACH", header_date="DEC 2026",
            item_index=10, total_items=10, include_borders=False,
            rank_ladder={"entries": LONG_LADDER, "active_rank": 5} if ladder else None,
        )
        full = overlay.build_frame_overlay_image(style, **kwargs)
        ink_style = copy.deepcopy(style)
        ink_style["header"]["opacity"] = 0.0
        ink = overlay.build_frame_overlay_image(ink_style, **kwargs)
        return _alpha_rows(full), ink.getbbox()

    def test_header_and_rank_ladder_stay_inside_the_safe_zones(self):
        for name, style in self._styles():
            with self.subTest(style=name):
                ladder = overlay.rank_ladder_applies(style, len(LONG_LADDER))
                rows, ink = self._header_boxes(style, ladder)
                self.assertIsNotNone(rows)
                # The translucent strip runs edge to edge by design; its rows must clear the chrome.
                self._assert_inside(f"{name} header and ladder rows", (SAFE_LEFT, rows[0], SAFE_RIGHT, rows[1]))
                self._assert_inside(f"{name} header and ladder ink", ink)
                header = style["header"]
                self.assertEqual(rows[0], header["y"])

    def test_rank_ladder_pills_stay_inside_the_safe_zones(self):
        style = overlay.load_style(config.TEMPLATES_DIR / "style_shorts_ranked.json")
        cfg = style["rank_ladder"]
        self.assertTrue(overlay.rank_ladder_applies(style, 10))
        for rank in range(1, 11):
            self._assert_inside(f"ladder pill {rank}", overlay.rank_ladder_slot_rect(cfg, rank))
        frame = overlay.build_frame_overlay_image(
            style, include_borders=False, include_header=True, header_title="X",
            rank_ladder={"entries": LONG_LADDER, "active_rank": 1},
        )
        header = style["header"]
        ladder_only = frame.crop((0, header["y"] + header["height"], 1080, 1920))
        x0, y0, x1, y1 = ladder_only.getbbox()
        self._assert_inside("ladder pixels", (x0, y0 + header["y"] + header["height"], x1, y1 + header["y"] + header["height"]))

    def test_lower_third_bar_stays_inside_the_safe_zones(self):
        for name, style in self._styles():
            ranked = name == "style_shorts_ranked.json"
            self.assertGreaterEqual(int(style["bar"]["right_safe_pad"]), RAIL_PAD, name)
            for case in WORST_BARS:
                with self.subTest(style=name, rank=case["rank"]):
                    case = dict(case)
                    if not ranked:
                        case.pop("view_sources")
                        case.pop("views_label", None)
                    common = dict(peak=case["rank"], release_date="2020.03.09", months_on_chart=1, ranked=ranked)
                    full = overlay.build_overlay_image(style, include_frame=False, **common, **case)
                    rows = _alpha_rows(full)
                    self.assertIsNotNone(rows)
                    self._assert_inside(f"{name} bar band", (SAFE_LEFT, rows[0], SAFE_LEFT + 1, rows[1]))
                    layers = overlay._build_bar_layers(style, **common, **case)
                    x0, y0, x1, y1 = layers["content_plane"].getbbox()
                    band_top = layers["band_top"]
                    self._assert_inside(f"{name} bar content", (x0, y0 + band_top, x1, y1 + band_top))

    def test_stack_order_keeps_every_element_apart(self):
        for name, style in self._styles():
            with self.subTest(style=name):
                header = style["header"]
                vf = style["video_frame"]
                bar = style["bar"]
                bw = int(vf.get("border_width", 2))
                header_bottom = header["y"] + header["height"]
                mv_top = vf["y"] - bw
                if overlay.rank_ladder_applies(style, 10):
                    cfg = style["rank_ladder"]
                    pills = [overlay.rank_ladder_slot_rect(cfg, rank) for rank in range(1, 11)]
                    self.assertLess(header_bottom, min(p[1] for p in pills))
                    self.assertLess(max(p[3] for p in pills), mv_top)
                else:
                    self.assertLess(header_bottom, mv_top)
                bar_band_top = bar["y"] - int(bar.get("fade_height", 24))
                self.assertLess(vf["y"] + vf["height"] + bw, bar_band_top)


if __name__ == "__main__":
    unittest.main()
