"""
Tests for the coherent single-song #2 upset opening hook (`render.shorts_hook`)
and K-Total ranked Shorts display header + open-loop ladder states.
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
        "BLACKPINK", "BTS", "BLACKPINK", "BLACKPINK", "ITZY",
        "BTS", "BLACKPINK", "Stray Kids", "BTS", "TWICE",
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

    def test_select_hook_song_picks_rank_2_and_never_rank_1(self):
        countdown = _sample_countdown()
        chosen = shorts_hook.select_hook_song(countdown, style=self.style)
        self.assertIsNotNone(chosen)
        self.assertEqual(int(chosen["rank"]), 2)
        self.assertEqual(chosen["artist"], "BTS")

    def test_rank_ladder_states_for_hook_and_pre_revealed_countdown(self):
        countdown = _sample_countdown()
        ladder = tuple((int(s["rank"]), s["artist"], s["title"]) for s in countdown)

        hook_states = overlay.rank_ladder_states(ladder, 2, hook_only=True)
        self.assertEqual(hook_states[2], "active")
        for r in (1, 3, 4, 5, 6, 7, 8, 9, 10):
            self.assertEqual(hook_states[r], "unrevealed")

        r10_states = overlay.rank_ladder_states(ladder, 10, pre_revealed_ranks=(2,))
        self.assertEqual(r10_states[10], "active")
        self.assertEqual(r10_states[2], "revealed")
        self.assertEqual(r10_states[1], "unrevealed")
        self.assertEqual(r10_states[9], "unrevealed")

        r1_states = overlay.rank_ladder_states(ladder, 1, pre_revealed_ranks=(2,))
        self.assertEqual(r1_states[1], "active")
        self.assertEqual(r1_states[2], "revealed")

    def test_hook_overlay_keeps_zero_shift_safe_bounds_and_hides_ladder_in_hero_crop(self):
        countdown = _sample_countdown()
        ladder = tuple((int(s["rank"]), s["artist"], s["title"]) for s in countdown)
        hook_song = shorts_hook.select_hook_song(countdown, style=self.style)
        self.assertTrue(shorts_hook.uses_hero_crop(self.style))
        img = shorts_hook.build_hook_overlay_image(
            self.style,
            hook_song,
            header_title="K-POP SONGS OF 2020",
            header_date="DEC 2026",
            header_subtitle="TOP 10",
            total_items=10,
            rank_ladder=ladder,
        )
        self.assertEqual(img.size, (1080, 1920))
        bbox = img.getbbox()
        self.assertIsNotNone(bbox)
        self.assertEqual(bbox[1], self.style["header"]["y"])

        # Rank ladder stays hidden during hero-crop hook (transparent at ladder row #2).
        x0, y0, x1, y1 = overlay.rank_ladder_slot_rect(self.style["rank_ladder"], 2)
        self.assertEqual(img.getpixel(((x0 + x1) // 2, y0))[3], 0)

        # Hero headline + Seoul Rose spine stay strictly inside safe bounds (x in [84, 855], y <= 1480).
        layers = shorts_hook.build_hook_bar_layers(self.style, hook_song)
        cbox = layers["content_plane"].getbbox()
        self.assertIsNotNone(cbox)
        self.assertGreaterEqual(cbox[0], 84)
        self.assertLessEqual(cbox[2], 855)
        self.assertLessEqual(layers["band_top"] + cbox[3], 1480)

        # Compact view formatting and song-naming headline.
        self.assertEqual(shorts_hook.format_compact_views(3_850_474_035), "3.85B")
        self.assertEqual(shorts_hook.format_compact_views(792_400_000), "792M")
        self.assertEqual(shorts_hook.hook_song_headline_segments(self.style, hook_song)[0][0], "HIT SONG 2")

    def test_barlow_condensed_black_substitutes_pretendard_extrabold_for_pound_sign(self):
        barlow = overlay._font(str(config.ASSETS_DIR / "fonts" / "BarlowCondensed-Black.ttf"), 74)
        runs = overlay._split_font_runs("THIS WAS ONLY #2", barlow)
        self.assertEqual([text for text, _ in runs], ["THIS WAS ONLY ", "#", "2"])
        self.assertTrue(str(runs[1][1].path).endswith("Pretendard-ExtraBold.otf"))
        self.assertTrue(str(runs[2][1].path).endswith("BarlowCondensed-Black.ttf"))


class ShortsHookRealFFmpegTest(unittest.TestCase):
    def test_encode_shorts_hook_and_extract_second_segment(self):
        style = overlay.load_style(config.TEMPLATES_DIR / "style_shorts_ranked.json")
        countdown = _sample_countdown()
        ladder = tuple((int(s["rank"]), s["artist"], s["title"]) for s in countdown)
        hook_song = shorts_hook.select_hook_song(countdown, style=style)

        with tempfile.TemporaryDirectory() as tmp:
            raw_path = os.path.join(tmp, "raw_2.mp4")
            subprocess.run(
                [
                    "ffmpeg", "-v", "error",
                    "-f", "lavfi", "-i", "color=c=0x33aa66:s=640x360:r=30:d=12.0",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=12.0",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    "-y", raw_path,
                ],
                check=True,
            )

            out_path = os.path.join(tmp, "seg_shorts_hook.mp4")
            _, total_frames = shorts_hook.encode_shorts_hook(
                style,
                hook_song,
                raw_path,
                out_path=out_path,
                codec="libx264",
                header_title="K-POP SONGS OF 2020",
                header_date="DEC 2026",
                header_subtitle="TOP 10",
                total_items=10,
                rank_ladder=ladder,
                use_cache=False,
            )
            # 3.6s total - 0.4s transition = 3.2s solo body = 96 frames at 30fps.
            self.assertEqual(total_frames, 96)
            self.assertEqual(encoding._probe_frame_count(out_path), 96)
            self.assertTrue(Path(out_path).is_file())

            second_path = os.path.join(tmp, "raw_2_countdown.mp4")
            extracted = shorts_hook.extract_countdown_segment(
                raw_path, second_path, hook_total_dur=3.6, clip_duration=4.5,
            )
            self.assertEqual(extracted, second_path)
            self.assertTrue(Path(second_path).is_file())
            self.assertGreaterEqual(encoding._effective_clip_duration(second_path), 4.5)

    def test_encode_loop_transition_dissolves_last_clip_into_hook_frame_zero(self):
        style = overlay.load_style(config.TEMPLATES_DIR / "style_shorts_ranked.json")
        with tempfile.TemporaryDirectory() as tmp:
            hook_raw = os.path.join(tmp, "hook_raw.mp4")
            last_raw = os.path.join(tmp, "last_raw.mp4")
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "color=c=red:s=640x360:r=30:d=4.0",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=4.0:sample_rate=48000",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", hook_raw,
                ],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "color=c=blue:s=640x360:r=30:d=4.0",
                    "-f", "lavfi", "-i", "sine=frequency=660:duration=4.0:sample_rate=48000",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", last_raw,
                ],
                check=True,
            )
            hook_song = {"rank": 2, "title": "Dynamite", "artist": "BTS", "views": 3_850_000_000}
            hook_mp4 = os.path.join(tmp, "seg_shorts_hook.mp4")
            _, hook_frames = shorts_hook.encode_shorts_hook(
                style, hook_song, hook_raw,
                out_path=hook_mp4, codec="libx264",
                header_title="K-POP SONGS OF 2020", header_date="DEC 2026",
                face_cx=0.5,
            )
            self.assertEqual(hook_frames, 96)

            ladder = [(r, f"Act {r}", f"Song {r}") for r in range(10, 0, -1)]
            loop_mp4 = os.path.join(tmp, "trans_shorts_loop.mp4")
            shorts_hook.encode_loop_transition(
                style, last_raw, hook_mp4,
                out_path=loop_mp4, codec="libx264",
                duration=0.4, last_max_dur=4.0,
                header_title="K-POP SONGS OF 2020", header_date="DEC 2026",
                rank_ladder=ladder, last_rank=1,
            )
            self.assertEqual(encoding._probe_frame_count(loop_mp4), 12)
            # Trailing loop transition extends the final song's audio slice to match video duration.
            pieces = [
                encoding.SongPiece(video_path=hook_mp4, raw_clip=hook_raw, head_trim=0.0, tail_trim=0.4, transition_after=None),
                encoding.SongPiece(video_path=last_raw, raw_clip=last_raw, head_trim=0.0, tail_trim=0.4, loop_transition=loop_mp4),
            ]
            seg_f, trans_f = encoding.assembly_frame_counts(pieces)
            self.assertEqual(trans_f, [0, 12])
            plan = encoding._compute_audio_slice_plan(pieces, seg_f, trans_f, 30)
            self.assertEqual(plan[2][-1], round(12 * encoding._AUDIO_SAMPLE_RATE / 30))


if __name__ == "__main__":
    unittest.main()
