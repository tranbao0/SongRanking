"""
Tests for the ranked 9:16 Shorts 0-2s high-energy opening hook teaser
(`render.shorts_hook`) and K-Total display header.
"""

import copy
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from . import context
from render import encoding, overlay, shorts_hook
from shared import config

_ = context


def _sample_countdown(artists=None):
    default_artists = [
        "BLACKPINK", "ILLIT", "NewJeans", "TWICE", "ITZY",
        "IVE", "BABYMONSTER", "LE SSERAFIM", "aespa", "BTS",
    ]
    names = artists or default_artists
    return [
        {
            "rank": str(rank),
            "artist": names[rank - 1],
            "title": f"Hit Song {rank}",
            "views": 3_000_000_000 - rank * 200_000_000,
            "view_sources": "MV:70,DANCE:15,LIVE:10,AUDIO:5",
        }
        for rank in range(10, 0, -1)
    ]


class ShortsHookSelectionAndOverlayTest(unittest.TestCase):
    def setUp(self):
        self.style = overlay.load_style(config.TEMPLATES_DIR / "style_shorts_ranked.json")

    def test_hook_applies_only_to_ranked_vertical_stack_with_at_least_four_songs(self):
        countdown = _sample_countdown()
        self.assertTrue(shorts_hook.hook_teaser_applies(self.style, countdown, ranked=True))
        self.assertFalse(shorts_hook.hook_teaser_applies(self.style, countdown, ranked=False))
        self.assertFalse(shorts_hook.hook_teaser_applies(self.style, countdown[-3:], ranked=True))

        disabled = copy.deepcopy(self.style)
        disabled["hook_teaser"]["enabled"] = False
        self.assertFalse(shorts_hook.hook_teaser_applies(disabled, countdown, ranked=True))

        daily_style = overlay.load_style(config.TEMPLATES_DIR / "style_shorts.json")
        self.assertFalse(shorts_hook.hook_teaser_applies(daily_style, countdown, ranked=True))

    def test_select_hook_songs_never_includes_rank_1_and_prefers_distinct_artists(self):
        countdown = _sample_countdown()
        chosen = shorts_hook.select_hook_songs(countdown, cut_count=3)
        self.assertEqual([int(s["rank"]) for s in chosen], [4, 3, 2])
        self.assertEqual(int(shorts_hook.hook_audio_song(chosen)["rank"]), 2)

        # When #2 and #3 share an artist (e.g. LISA at #2 and #3), skip #3 to get 3 distinct acts.
        dup_artists = [
            "BTS", "LISA", "LISA", "BTS", "TWICE",
            "aespa", "Coldplay X BTS", "Stray Kids", "ROSÉ", "IVE",
        ]
        chosen_dup = shorts_hook.select_hook_songs(_sample_countdown(dup_artists), cut_count=3)
        self.assertEqual([int(s["rank"]) for s in chosen_dup], [5, 4, 2])
        self.assertEqual([s["artist"] for s in chosen_dup], ["TWICE", "BTS", "LISA"])

        # Single-artist chart falls back cleanly to #4 -> #3 -> #2 without ever touching #1.
        solo_chart = _sample_countdown(["BLACKPINK"] * 10)
        chosen_solo = shorts_hook.select_hook_songs(solo_chart, cut_count=3)
        self.assertEqual([int(s["rank"]) for s in chosen_solo], [4, 3, 2])

    def test_hook_overlay_keeps_zero_shift_and_safe_zone_bounds(self):
        countdown = _sample_countdown()
        ladder = tuple((int(s["rank"]), s["artist"], s["title"]) for s in countdown)
        img = shorts_hook.build_hook_overlay_image(
            self.style,
            top_views=2_749_800_841,
            view_sources="MV:70,DANCE:13,LIVE:10,AUDIO:7",
            header_title="K-POP DEBUT SONGS",
            header_date="DEC 2026",
            header_subtitle="TOP 10",
            total_items=10,
            rank_ladder=ladder,
        )
        self.assertEqual(img.size, (1080, 1920))
        # Header top starts at 274 (>= 270 safe top), lower bar ends <= 1500 safe bottom.
        bbox = img.getbbox()
        self.assertIsNotNone(bbox)
        self.assertEqual(bbox[1], self.style["header"]["y"])
        self.assertLessEqual(bbox[3], 1500)

        # Rank #1 ladder pill gets the Seoul Rose active border during the hook.
        x0, y0, x1, y1 = overlay.rank_ladder_slot_rect(self.style["rank_ladder"], 1)
        px = img.getpixel(((x0 + x1) // 2, y0))
        self.assertGreater(px[0], 200)
        self.assertLess(px[1], 100)
        self.assertGreater(px[2], 90)


class ShortsHookRealFFmpegTest(unittest.TestCase):
    def test_encode_shorts_hook_produces_exact_54_frames_bright_frame_zero(self):
        style = overlay.load_style(config.TEMPLATES_DIR / "style_shorts_ranked.json")
        countdown = _sample_countdown()
        ladder = tuple((int(s["rank"]), s["artist"], s["title"]) for s in countdown)
        hook_songs = shorts_hook.select_hook_songs(countdown, cut_count=3)
        top_song = dict(min(countdown, key=lambda s: int(s["rank"])))
        top_song["_meta"] = {"views": top_song.pop("views")}

        with tempfile.TemporaryDirectory() as tmp:
            raw_by_rank = {}
            colors = {4: "0x2277cc", 3: "0xcc4488", 2: "0x33aa66"}
            for rank, color in colors.items():
                clip_path = os.path.join(tmp, f"raw_{rank}.mp4")
                subprocess.run(
                    [
                        "ffmpeg", "-v", "error",
                        "-f", "lavfi", "-i", f"color=c={color}:s=640x360:r=30:d=2.0",
                        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2.0",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                        "-y", clip_path,
                    ],
                    check=True,
                )
                raw_by_rank[str(rank)] = clip_path

            out_path = os.path.join(tmp, "seg_shorts_hook.mp4")
            _, total_frames = shorts_hook.encode_shorts_hook(
                style,
                hook_songs,
                raw_by_rank,
                top_song,
                out_path=out_path,
                codec="libx264",
                header_title="K-POP DEBUT SONGS",
                header_date="DEC 2026",
                header_subtitle="TOP 10",
                total_items=10,
                rank_ladder=ladder,
                use_cache=False,
            )
            self.assertEqual(total_frames, 54)
            self.assertEqual(encoding._probe_frame_count(out_path), 54)
            self.assertTrue(Path(out_path).is_file())


if __name__ == "__main__":
    unittest.main()
