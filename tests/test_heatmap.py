import unittest
from contextlib import ExitStack
from unittest import mock

from . import context
from render import heatmap


class HeatmapTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.ydl = stack.enter_context(mock.patch.object(heatmap.yt_dlp, "YoutubeDL"))
        stack.enter_context(mock.patch("shared.ytdlp_throttle.throttle"))
        stack.enter_context(mock.patch("shared.ytdlp_throttle.note_success"))
        stack.enter_context(mock.patch("shared.ytdlp_throttle.note_rate_limit"))
        self.config = stack.enter_context(mock.patch.object(heatmap, "config"))
        self.config.ytdlp_download_attempt_timeout.return_value = 45
        self.config.ytdlp_pot_base_url.return_value = "http://localhost:4417"
        self.config.ytdlp_cookies_file.return_value = r"C:\Downloads\cookies.txt"
        self.extract = self.ydl.return_value.__enter__.return_value.extract_info

    def test_missing_heatmap_needs_one_watch_page_attempt(self):
        self.extract.return_value = {"duration": 200}
        self.assertEqual(heatmap._fetch_heatmap("video"), (None, 200))
        self.ydl.assert_called_once()
        opts = self.ydl.call_args.args[0]
        self.assertEqual(opts["socket_timeout"], 30)
        self.assertTrue(opts["ignore_no_formats_error"])
        self.assertEqual(opts["js_runtimes"], {"deno": {"path": None}, "node": {"path": None}})
        self.assertEqual(opts["extractor_args"]["youtube"]["player_client"], ["web"])
        self.assertIn("js", opts["extractor_args"]["youtube"]["player_skip"])
        self.assertEqual(opts["extractor_args"]["youtube"]["skip"], ["dash", "hls"])
        self.assertEqual(opts["extractor_args"]["youtubepot-bgutilhttp"], {
            "base_url": ["http://localhost:4417"],
        })
        self.assertNotIn("remote_components", opts)

    def test_bot_warning_retries_with_cookies(self):
        replay = [{"start_time": 20, "end_time": 23, "value": 0.9}]

        def extract(url, download):
            opts = self.ydl.call_args.args[0]
            if "cookiefile" not in opts:
                opts["logger"].warning("Video unavailable. Sign in to confirm you're not a bot.")
                return {}
            return {"heatmap": replay, "duration": 200}

        self.extract.side_effect = extract
        self.assertEqual(heatmap._fetch_heatmap("video"), (replay, 200))
        self.assertEqual(self.ydl.call_count, 2)
        self.assertEqual(self.ydl.call_args.args[0]["cookiefile"], r"C:\Downloads\cookies.txt")

    def test_rate_limit_backs_off_without_retrying(self):
        self.extract.side_effect = heatmap.yt_dlp.utils.DownloadError("HTTP Error 429")
        self.assertEqual(heatmap._fetch_heatmap("video"), (None, None))
        self.ydl.assert_called_once()
        heatmap.ytdlp_throttle.note_rate_limit.assert_called_once()

    def test_clip_duration_is_15_seconds(self):
        self.assertEqual(heatmap.CLIP_DURATION, 15.0)

    def test_fetch_watch_metadata_returns_chapters_alongside_heatmap(self):
        chapters = [
            {"start_time": 0.0, "end_time": 45.0, "title": "Prologue"},
            {"start_time": 45.0, "end_time": 180.0, "title": "Main Song"},
            {"start_time": 180.0, "end_time": 210.0, "title": "Credits"},
        ]
        replay = [{"start_time": 80.0, "end_time": 85.0, "value": 0.95}]
        self.extract.return_value = {"heatmap": replay, "duration": 210, "chapters": chapters}

        hm, dur, ch = heatmap._fetch_watch_metadata("video")
        self.assertEqual(hm, replay)
        self.assertEqual(dur, 210)
        self.assertEqual(ch, chapters)

    def test_fetch_probe_audio_uses_throttled_hls_low_bitrate_fallback(self):
        import os
        import subprocess
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            probe_file = os.path.join(tmpdir, "probe.m4a")

            def fake_attempt(*args):
                with open(probe_file, "wb") as f:
                    f.write(b"fake-audio")
                return subprocess.CompletedProcess(list(args), 0, "", "")

            with mock.patch.object(heatmap.ytdlp_throttle, "run_attempt", side_effect=fake_attempt) as run_attempt:
                out = heatmap._fetch_probe_audio("https://www.youtube.com/watch?v=abc12345678", tmpdir)

            self.assertEqual(out, probe_file)
            run_attempt.assert_called_once()
            args = run_attempt.call_args.args
            self.assertIn("-f", args)
            self.assertEqual(args[args.index("-f") + 1], "ba[abr<=96]/wa/ba")
            self.assertIn("-S", args)
            self.assertEqual(args[args.index("-S") + 1], "proto:m3u8,abr:64")
            self.assertIn("--no-playlist", args)

    def test_pick_clip_with_probe_audio_rejects_movie_intro_and_outro_heatmap_spike(self):
        import array
        import os
        import shutil
        import tempfile
        from tests.test_song_section import _dialogue_segment, _tone_segment, _write_mp4_from_samples

        if shutil.which("ffmpeg") is None:
            self.skipTest("ffmpeg is required")

        with tempfile.TemporaryDirectory() as tmpdir:
            samples = array.array("h")
            samples.extend(_dialogue_segment(70.0))
            samples.extend(_tone_segment(50.0, -10.0))
            samples.extend(_tone_segment(30.0, -25.0))
            probe_path = _write_mp4_from_samples(samples, os.path.join(tmpdir, "track.mp4"))

            # Fake heatmap spikes inside usable_end (40s movie intro, 120s quiet outro)
            # and in the tail (135s) must all be rejected in favor of 70-120s chorus.
            fake_heatmap = [
                {"start_time": 40.0, "end_time": 44.0, "value": 0.95},
                {"start_time": 120.0, "end_time": 124.0, "value": 0.98},
                {"start_time": 135.0, "end_time": 138.0, "value": 1.0},
            ]
            self.extract.return_value = {"heatmap": fake_heatmap, "duration": 150.0, "chapters": []}

            with mock.patch.object(heatmap, "_fetch_probe_audio", return_value=probe_path):
                start, end = heatmap.pick_clip("https://www.youtube.com/watch?v=test1234567")

            self.assertAlmostEqual(end - start, 15.0, places=2)
            self.assertGreaterEqual(start, 70.0)
            self.assertLessEqual(end, 120.0)

            # Same track with no heatmap at all must still skip the 60s movie intro.
            self.extract.return_value = {"heatmap": None, "duration": 150.0, "chapters": []}
            with mock.patch.object(heatmap, "_fetch_probe_audio", return_value=probe_path):
                start2, end2 = heatmap.pick_clip("https://www.youtube.com/watch?v=test1234567")

            self.assertAlmostEqual(end2 - start2, 15.0, places=2)
            self.assertGreaterEqual(start2, 70.0)
            self.assertLessEqual(end2, 120.0)

    def test_pick_clip_fallback_without_probe_audio_enforces_tail_guard_and_chapters(self):
        chapters = [
            {"start_time": 0.0, "end_time": 50.0, "title": "Opening Story"},
            {"start_time": 50.0, "end_time": 170.0, "title": "Song"},
            {"start_time": 170.0, "end_time": 200.0, "title": "Ending Credits"},
        ]
        # Hot spike in Ending Credits (182s) and secondary spike inside Song (90s).
        fake_heatmap = [
            {"start_time": 90.0, "end_time": 95.0, "value": 0.85},
            {"start_time": 182.0, "end_time": 188.0, "value": 1.0},
        ]
        self.extract.return_value = {"heatmap": fake_heatmap, "duration": 200.0, "chapters": chapters}

        with mock.patch.object(heatmap, "_fetch_probe_audio", return_value=None):
            start, end = heatmap.pick_clip("https://www.youtube.com/watch?v=test1234567")

        self.assertAlmostEqual(end - start, 15.0, places=2)
        self.assertGreaterEqual(start, 50.0)
        self.assertLessEqual(end, 170.0)
        self.assertAlmostEqual(start, 89.0, places=2)

    def test_pick_clip_fallback_clamps_default_start_on_short_video(self):
        self.extract.return_value = {"heatmap": None, "duration": 40.0, "chapters": None}
        with mock.patch.object(heatmap, "_fetch_probe_audio", return_value=None):
            start, end = heatmap.pick_clip("https://www.youtube.com/watch?v=short123456")

        self.assertAlmostEqual(end - start, 15.0, places=2)
        self.assertGreaterEqual(start, heatmap.MIN_SECTION_START)
        self.assertLessEqual(end, 25.0)

    def test_pick_clip_widens_past_tail_guard_when_only_passing_song_is_near_end(self):
        import array
        import os
        import shutil
        import tempfile
        from tests.test_song_section import _dialogue_segment, _tone_segment, _write_mp4_from_samples

        if shutil.which("ffmpeg") is None:
            self.skipTest("ffmpeg is required")

        # 105s track: 0-80s dialogue, 80-85s quiet gap, 85-100s continuous song, 100-105s quiet.
        # Tail guard usable_end = 90s excludes 85-100s, so pick_clip must widen to full duration.
        with tempfile.TemporaryDirectory() as tmpdir:
            samples = array.array("h")
            samples.extend(_dialogue_segment(80.0))
            samples.extend(_tone_segment(5.0, -38.0))
            samples.extend(_tone_segment(15.0, -10.0))
            samples.extend(_tone_segment(5.0, -38.0))
            probe_path = _write_mp4_from_samples(samples, os.path.join(tmpdir, "late_song.mp4"))

            self.extract.return_value = {"heatmap": None, "duration": 105.0, "chapters": []}
            with mock.patch.object(heatmap, "_fetch_probe_audio", return_value=probe_path):
                start, end = heatmap.pick_clip("https://www.youtube.com/watch?v=late1234567")

            self.assertAlmostEqual(end - start, 15.0, places=2)
            self.assertGreaterEqual(start, 84.0)
            self.assertLessEqual(end, 101.0)

    def test_pick_clip_never_selects_explicitly_excluded_skit_chapter(self):
        import array
        import os
        import shutil
        import tempfile
        from tests.test_song_section import _dialogue_segment, _tone_segment, _write_mp4_from_samples

        if shutil.which("ffmpeg") is None:
            self.skipTest("ffmpeg is required")

        # 105s track: 0-70s sparse dialogue, 70-95s loud backing music inside a Skit chapter,
        # 95-105s quiet ending. Non-excluded windows exist, so Skit must never be chosen.
        with tempfile.TemporaryDirectory() as tmpdir:
            samples = array.array("h")
            samples.extend(_dialogue_segment(70.0))
            samples.extend(_tone_segment(25.0, -10.0))
            samples.extend(_tone_segment(10.0, -35.0))
            probe_path = _write_mp4_from_samples(samples, os.path.join(tmpdir, "skit_track.mp4"))

            chapters = [
                {"start_time": 0.0, "end_time": 70.0, "title": "Song"},
                {"start_time": 70.0, "end_time": 95.0, "title": "Skit"},
                {"start_time": 95.0, "end_time": 105.0, "title": "End"},
            ]
            self.extract.return_value = {"heatmap": None, "duration": 105.0, "chapters": chapters}
            with mock.patch.object(heatmap, "_fetch_probe_audio", return_value=probe_path):
                start, end = heatmap.pick_clip("https://www.youtube.com/watch?v=skit1234567")

            self.assertAlmostEqual(end - start, 15.0, places=2)
            overlaps_skit = start < 95.0 and end > 70.0
            self.assertFalse(overlaps_skit, f"picked window ({start}, {end}) overlapped excluded Skit chapter")

    def test_pick_clip_extra_excluded_skips_failed_window(self):
        import array
        import os
        import shutil
        import tempfile
        from tests.test_song_section import _dialogue_segment, _tone_segment, _write_mp4_from_samples

        if shutil.which("ffmpeg") is None:
            self.skipTest("ffmpeg is required")

        with tempfile.TemporaryDirectory() as tmpdir:
            samples = array.array("h")
            samples.extend(_dialogue_segment(70.0))
            samples.extend(_tone_segment(50.0, -10.0))
            samples.extend(_tone_segment(30.0, -25.0))
            probe_path = _write_mp4_from_samples(samples, os.path.join(tmpdir, "retry_track.mp4"))

            self.extract.return_value = {"heatmap": None, "duration": 150.0, "chapters": []}
            with mock.patch.object(heatmap, "_fetch_probe_audio", return_value=probe_path):
                start, end = heatmap.pick_clip(
                    "https://www.youtube.com/watch?v=rtry1234567",
                    extra_excluded=[(70.0, 100.0)],
                )

            self.assertAlmostEqual(end - start, 15.0, places=2)
            self.assertGreaterEqual(start, 100.0)
            self.assertLessEqual(end, 120.0)

    def test_pick_clip_fallback_finds_fractional_gap_between_excluded_chapters(self):
        chapters = [
            {"start_time": 0.0, "end_time": 40.2, "title": "Prologue"},
            {"start_time": 40.2, "end_time": 55.2, "title": "Main Song"},
            {"start_time": 55.2, "end_time": 105.0, "title": "Credits"},
        ]
        self.extract.return_value = {"heatmap": None, "duration": 105.0, "chapters": chapters}
        with mock.patch.object(heatmap, "_fetch_probe_audio", return_value=None):
            start, end = heatmap.pick_clip("https://www.youtube.com/watch?v=frac1234567")

        self.assertAlmostEqual(start, 40.2, places=2)
        self.assertAlmostEqual(end, 55.2, places=2)

    def test_pick_fallback_without_duration_steps_past_excluded_interval(self):
        start, end = heatmap._pick_fallback(
            heatmap=None,
            clip_duration=15.0,
            default_start=60.0,
            min_start=15.0,
            usable_end=None,
            full_end=None,
            excluded=[(60.0, 75.0)],
        )
        self.assertAlmostEqual(start, 75.0, places=2)
        self.assertAlmostEqual(end, 90.0, places=2)

        start2, end2 = heatmap._pick_fallback(
            heatmap=None,
            clip_duration=15.0,
            default_start=60.0,
            min_start=15.0,
            usable_end=None,
            full_end=None,
            excluded=[(60.0, 75.0), (75.0, 90.0)],
        )
        self.assertAlmostEqual(start2, 90.0, places=2)
        self.assertAlmostEqual(end2, 105.0, places=2)

    def test_pick_clip_merges_sponsorblock_offtopic_exclusions_with_and_without_probe(self):
        import array
        import os
        import shutil
        import tempfile
        from tests.test_song_section import _tone_segment, _write_mp4_from_samples

        if shutil.which("ffmpeg") is None:
            self.skipTest("ffmpeg is required")

        url = "https://www.youtube.com/watch?v=sb012345678"
        with tempfile.TemporaryDirectory() as tmpdir:
            samples = array.array("h")
            samples.extend(_tone_segment(120.0, -10.0))
            samples.extend(_tone_segment(30.0, -25.0))
            probe_path = _write_mp4_from_samples(samples, os.path.join(tmpdir, "sb_track.mp4"))

            fake_heatmap = [
                {"start_time": 30.0, "end_time": 34.0, "value": 1.0},
                {"start_time": 80.0, "end_time": 84.0, "value": 0.90},
            ]
            self.extract.return_value = {"heatmap": fake_heatmap, "duration": 150.0, "chapters": []}

            with (
                mock.patch.object(heatmap, "_fetch_probe_audio", return_value=probe_path),
                mock.patch.object(
                    heatmap.sponsorblock,
                    "fetch_offtopic_segments",
                    return_value=[(0.0, 65.0)],
                ) as sb_mock,
            ):
                start, end = heatmap.pick_clip(url)

            sb_mock.assert_called_once_with(url, duration=150.0)
            self.assertAlmostEqual(end - start, 15.0, places=2)
            self.assertGreaterEqual(start, 65.0)
            self.assertLessEqual(end, 120.0)

        # Probe-less fallback must also skip a mid-MV SponsorBlock interlude.
        fallback_heatmap = [
            {"start_time": 90.0, "end_time": 95.0, "value": 1.0},
            {"start_time": 125.0, "end_time": 130.0, "value": 0.88},
        ]
        self.extract.return_value = {"heatmap": fallback_heatmap, "duration": 200.0, "chapters": []}
        with (
            mock.patch.object(heatmap, "_fetch_probe_audio", return_value=None),
            mock.patch.object(
                heatmap.sponsorblock,
                "fetch_offtopic_segments",
                return_value=[(80.0, 115.0)],
            ) as sb_mock,
        ):
            fb_start, fb_end = heatmap.pick_clip(url)

        sb_mock.assert_called_once_with(url, duration=200.0)
        self.assertAlmostEqual(fb_start, 124.0, places=2)
        self.assertAlmostEqual(fb_end, 139.0, places=2)

    def test_expanded_heat_alignment_offsets_step_past_3s_intro_transition(self):
        import array
        from render import song_section
        from tests.test_song_section import _tone_segment

        self.assertEqual(heatmap._HEAT_ALIGNMENT_OFFSETS, (-1.0, 0.0, 1.0, 2.0, 3.0, 4.0))

        # 0..43s quiet intro breath/SFX, 43..62s chorus (-12 dB), 62..85s louder section (-10 dB).
        samples = array.array("h")
        samples.extend(_tone_segment(43.0, -40.0, sample_rate=song_section.SAMPLE_RATE))
        samples.extend(_tone_segment(19.0, -12.0, sample_rate=song_section.SAMPLE_RATE))
        samples.extend(_tone_segment(23.0, -10.0, sample_rate=song_section.SAMPLE_RATE))
        samples.extend(_tone_segment(15.0, -40.0, sample_rate=song_section.SAMPLE_RATE))
        profile = song_section.analyze_samples(samples)

        fake_heatmap = [{"start_time": 40.0, "end_time": 44.0, "value": 1.0}]
        picked = heatmap._pick_from_audio(
            profile,
            fake_heatmap,
            clip_duration=15.0,
            min_start=3.0,
            usable_end=85.0,
            full_end=100.0,
            excluded=(),
        )

        self.assertIsNotNone(picked)
        start, end = picked
        self.assertAlmostEqual(end - start, 15.0, places=2)
        self.assertGreaterEqual(start, 43.0)
        self.assertLessEqual(start, 44.0)

    def test_pick_from_audio_tier2_relaxes_vocal_floor_while_rejecting_movie_sfx(self):
        import array
        from render import audio_classifier, song_section
        from tests.test_song_section import _tone_segment, _uniform_semantic_profile

        # 0..25s clean low-vocal music (-12 dB) with a hot marker at 10s,
        # 25..42s clean low-vocal music (-10 dB), 42..75s louder movie/SFX (-8 dB)
        # with the highest hot marker at 50s, 75..90s quiet outro.
        samples = array.array("h")
        samples.extend(_tone_segment(25.0, -12.0, sample_rate=song_section.SAMPLE_RATE))
        samples.extend(_tone_segment(17.0, -10.0, sample_rate=song_section.SAMPLE_RATE))
        samples.extend(_tone_segment(33.0, -8.0, sample_rate=song_section.SAMPLE_RATE))
        samples.extend(_tone_segment(15.0, -38.0, sample_rate=song_section.SAMPLE_RATE))

        n_frames = audio_classifier.complete_frame_count(len(samples))
        sfx_start_frame = int(round(42.0 / audio_classifier.FRAME_HOP_S))
        overrides = {
            f: {"music": 0.20, "vocal": 0.001, "speech": 0.65, "sfx": 0.70}
            for f in range(sfx_start_frame, n_frames)
        }
        sem = _uniform_semantic_profile(
            90.0,
            music=0.92,
            vocal=0.002,
            speech=0.01,
            sfx=0.01,
            overrides=overrides,
            track_vocal_p90=0.045,
        )
        profile = song_section.analyze_samples(samples, semantic=sem)

        fake_heatmap = [
            {"start_time": 10.0, "end_time": 14.0, "value": 0.90},
            {"start_time": 50.0, "end_time": 54.0, "value": 1.00},
        ]
        picked = heatmap._pick_from_audio(
            profile,
            fake_heatmap,
            clip_duration=15.0,
            min_start=3.0,
            usable_end=75.0,
            full_end=90.0,
            excluded=(),
        )

        self.assertIsNotNone(picked)
        start, end = picked
        self.assertAlmostEqual(end - start, 15.0, places=2)
        self.assertGreaterEqual(start, 9.0)
        self.assertLessEqual(start, 14.0)
        self.assertLessEqual(end, 42.0)

        picked_no_hm = heatmap._pick_from_audio(
            profile,
            None,
            clip_duration=15.0,
            min_start=3.0,
            usable_end=75.0,
            full_end=90.0,
            excluded=(),
        )
        self.assertIsNotNone(picked_no_hm)
        start2, end2 = picked_no_hm
        self.assertGreaterEqual(start2, 3.0)
        self.assertLessEqual(end2, 42.0)
