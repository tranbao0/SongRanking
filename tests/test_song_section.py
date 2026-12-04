import array
import math
import os
import shutil
import subprocess
import tempfile
import unittest
import wave

from . import context  # noqa: F401
from render import song_section


_HAS_FFMPEG = shutil.which("ffmpeg") is not None


def _tone_segment(duration_s, rms_db, sample_rate=8000, freqs=(220.0, 330.0, 440.0)):
    """Generate a harmonic tone segment with the target RMS level in dBFS."""
    n = int(round(duration_s * sample_rate))
    target_rms = 10.0 ** (rms_db / 20.0)
    raw = [
        sum(math.sin(2.0 * math.pi * f * i / sample_rate) for f in freqs)
        for i in range(n)
    ]
    cur_rms = math.sqrt(sum(v * v for v in raw) / max(n, 1)) or 1.0
    scale = (target_rms / cur_rms) * 32767.0
    out = array.array("h")
    for v in raw:
        clamped = max(-32767, min(32767, int(round(v * scale))))
        out.append(clamped)
    return out


def _dialogue_segment(duration_s, sample_rate=8000):
    """Sparse speech-like bursts separated by quiet ambient pauses."""
    out = array.array("h")
    elapsed = 0.0
    while elapsed < duration_s:
        burst = min(0.45, duration_s - elapsed)
        out.extend(_tone_segment(burst, -18.0, sample_rate=sample_rate, freqs=(180.0, 360.0)))
        elapsed += burst
        if elapsed >= duration_s:
            break
        pause = min(1.8, duration_s - elapsed)
        out.extend(_tone_segment(pause, -42.0, sample_rate=sample_rate, freqs=(90.0,)))
        elapsed += pause
    return out


def _write_mp4_from_samples(samples, out_path, sample_rate=8000):
    wav_path = f"{out_path}.wav"
    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())
    dur = len(samples) / sample_rate
    try:
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y",
                "-f", "lavfi", "-i", f"color=c=black:s=64x64:r=10:d={dur:.2f}",
                "-i", wav_path,
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "96k", "-shortest", out_path,
            ],
            check=True,
        )
    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)
    return out_path


@unittest.skipUnless(_HAS_FFMPEG, "ffmpeg is required for song_section audio tests")
class SongSectionAnalyzerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.work = cls._tmpdir.name

        # Full track: 0-70s sparse movie intro, 70-120s continuous chorus, 120-150s quiet outro.
        track_samples = array.array("h")
        track_samples.extend(_dialogue_segment(70.0))
        track_samples.extend(_tone_segment(50.0, -10.0))
        track_samples.extend(_tone_segment(30.0, -25.0))
        cls.full_track_mp4 = _write_mp4_from_samples(
            track_samples, os.path.join(cls.work, "full_track.mp4"),
        )

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()

    def test_full_track_rejects_movie_intro_and_quiet_outro_and_picks_chorus(self):
        profile = song_section.analyze_audio(self.full_track_mp4)
        self.assertIsNotNone(profile)
        self.assertGreater(profile.duration, 145.0)

        intro_eval = song_section.score_song_window(profile, 60.0, clip_duration=15.0)
        self.assertFalse(intro_eval.passed, f"expected movie intro to fail: {intro_eval}")

        outro_eval = song_section.score_song_window(profile, 130.0, clip_duration=15.0)
        self.assertFalse(outro_eval.passed, f"expected quiet outro to fail: {outro_eval}")

        chorus_eval = song_section.score_song_window(profile, 80.0, clip_duration=15.0)
        self.assertTrue(chorus_eval.passed, f"expected chorus to pass: {chorus_eval}")

        picked = song_section.pick_best_song_window(
            profile, clip_duration=15.0, min_start=3.0, max_end=135.0,
        )
        self.assertIsNotNone(picked)
        start, end = picked
        self.assertAlmostEqual(end - start, 15.0, places=2)
        self.assertGreaterEqual(start, 70.0)
        self.assertLessEqual(end, 120.0)

    def test_standalone_rejects_mid_clip_song_ending(self):
        samples = array.array("h")
        samples.extend(_tone_segment(10.0, -12.5))
        samples.extend(_tone_segment(10.0, -33.0))
        clip = _write_mp4_from_samples(samples, os.path.join(self.work, "mid_ending.mp4"))

        self.assertFalse(song_section.is_valid_song_clip(clip, duration=15.0))
        ev = song_section.evaluate_song_clip(clip, duration=15.0)
        self.assertIsNotNone(ev)
        self.assertFalse(ev.passed)
        self.assertTrue(ev.reasons)

    def test_standalone_rejects_tail_skit_drop_in_final_second(self):
        samples = array.array("h")
        samples.extend(_tone_segment(13.5, -8.0))
        samples.extend(_tone_segment(6.5, -41.0))
        clip = _write_mp4_from_samples(samples, os.path.join(self.work, "tail_drop.mp4"))

        self.assertFalse(song_section.is_valid_song_clip(clip, duration=15.0))

    def test_standalone_rejects_quiet_outro_and_end_credits(self):
        outro = array.array("h")
        outro.extend(_tone_segment(1.0, -10.5))
        outro.extend(_tone_segment(19.0, -25.0))
        outro_clip = _write_mp4_from_samples(outro, os.path.join(self.work, "quiet_outro.mp4"))
        self.assertFalse(song_section.is_valid_song_clip(outro_clip, duration=15.0))

        credits_audio = _tone_segment(20.0, -22.0)
        credits_clip = _write_mp4_from_samples(credits_audio, os.path.join(self.work, "credits.mp4"))
        self.assertFalse(song_section.is_valid_song_clip(credits_clip, duration=15.0))

    def test_standalone_rejects_sparse_movie_dialogue_clip(self):
        dialogue = _dialogue_segment(20.0)
        clip = _write_mp4_from_samples(dialogue, os.path.join(self.work, "dialogue.mp4"))
        self.assertFalse(song_section.is_valid_song_clip(clip, duration=15.0))

    def test_standalone_accepts_gentle_continuous_ballad(self):
        # Smooth ballad fluctuating between -14 dBFS and -20 dBFS across 20s.
        levels = [-20.0, -18.5, -14.0, -17.5, -16.0, -19.5, -14.5, -13.5, -15.5, -15.0,
                  -14.0, -16.0, -18.5, -19.0, -15.5, -15.0, -14.5, -14.0, -16.0, -14.5]
        samples = array.array("h")
        for lvl in levels:
            samples.extend(_tone_segment(1.0, lvl))
        clip = _write_mp4_from_samples(samples, os.path.join(self.work, "ballad.mp4"))

        ev = song_section.evaluate_song_clip(clip, duration=15.0)
        self.assertIsNotNone(ev)
        self.assertTrue(ev.passed, f"gentle ballad should pass: {ev}")
        self.assertTrue(song_section.is_valid_song_clip(clip, duration=15.0))

    def test_pick_best_song_window_respects_excluded_ranges(self):
        profile = song_section.analyze_audio(self.full_track_mp4)
        # Exclude 70..100s; picker must land inside 100..120s.
        picked = song_section.pick_best_song_window(
            profile, clip_duration=15.0, min_start=3.0, max_end=135.0,
            excluded_ranges=[(70.0, 100.0)],
        )
        self.assertIsNotNone(picked)
        start, end = picked
        self.assertGreaterEqual(start, 100.0)
        self.assertLessEqual(end, 120.0)

    def test_standalone_rejects_truncated_trailing_audio_inside_15s_video(self):
        # 15.0s video container whose audio stream stops at 13.8s (1.2s trailing gap).
        wav_path = os.path.join(self.work, "trunc_138.wav")
        out_path = os.path.join(self.work, "trunc_15s_video.mp4")
        samples = _tone_segment(13.8, -10.0)
        with wave.open(wav_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(8000)
            wf.writeframes(samples.tobytes())
        try:
            subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-y",
                    "-f", "lavfi", "-i", "color=c=black:s=64x64:r=10:d=15.0",
                    "-i", wav_path,
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "96k", out_path,
                ],
                check=True,
            )
        finally:
            if os.path.exists(wav_path):
                os.remove(wav_path)

        ev = song_section.evaluate_song_clip(out_path, duration=15.0)
        self.assertIsNotNone(ev)
        self.assertFalse(ev.passed, f"truncated 13.8s/15.0s audio must fail: {ev}")
        self.assertFalse(song_section.is_valid_song_clip(out_path, duration=15.0))

    def test_quiet_ballad_selected_from_full_track_also_passes_standalone_check(self):
        # Full track whose continuous song body sits at -20.0 dBFS.
        track_samples = array.array("h")
        track_samples.extend(_dialogue_segment(50.0))
        track_samples.extend(_tone_segment(45.0, -20.0))
        track_samples.extend(_tone_segment(30.0, -36.0))
        track_mp4 = _write_mp4_from_samples(
            track_samples, os.path.join(self.work, "quiet_ballad_track.mp4"),
        )

        profile = song_section.analyze_audio(track_mp4)
        self.assertIsNotNone(profile)
        picked = song_section.pick_best_song_window(
            profile, clip_duration=15.0, min_start=3.0, max_end=110.0, require_pass=True,
        )
        self.assertIsNotNone(picked)
        start, end = picked
        self.assertGreaterEqual(start, 50.0)
        self.assertLessEqual(end, 95.0)
        self.assertTrue(song_section.score_song_window(profile, start, clip_duration=15.0).passed)

        # Standalone clip cut from that exact -20.0 dBFS ballad must also pass.
        clip_mp4 = _write_mp4_from_samples(
            _tone_segment(20.0, -20.0),
            os.path.join(self.work, "quiet_ballad_clip.mp4"),
        )
        ev = song_section.evaluate_song_clip(clip_mp4, duration=15.0)
        self.assertIsNotNone(ev)
        self.assertTrue(ev.passed, f"selected -20 dBFS ballad must pass standalone check: {ev}")
        self.assertTrue(song_section.is_valid_song_clip(clip_mp4, duration=15.0))

    def test_require_pass_returns_none_when_no_window_passes_in_bounds(self):
        profile = song_section.analyze_audio(self.full_track_mp4)
        # 0..70s is dialogue only; require_pass=True must return None.
        self.assertIsNone(
            song_section.pick_best_song_window(
                profile, clip_duration=15.0, min_start=3.0, max_end=70.0, require_pass=True,
            )
        )

    def test_standalone_rejects_delayed_audio_start_offset(self):
        # 15.0s video whose audio stream begins at container t=+1.072s.
        wav_path = os.path.join(self.work, "offset_src.wav")
        out_path = os.path.join(self.work, "delayed_start_15s.mp4")
        samples = _tone_segment(15.0, -10.0)
        with wave.open(wav_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(8000)
            wf.writeframes(samples.tobytes())
        try:
            subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-y",
                    "-f", "lavfi", "-i", "color=c=black:s=64x64:r=10:d=15.0",
                    "-itsoffset", "1.072", "-i", wav_path,
                    "-t", "15.0",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "96k", out_path,
                ],
                check=True,
            )
        finally:
            if os.path.exists(wav_path):
                os.remove(wav_path)

        ev = song_section.evaluate_song_clip(out_path, duration=15.0)
        self.assertIsNotNone(ev)
        self.assertFalse(ev.passed, f"delayed audio start (+1.072s) must fail: {ev}")
        self.assertFalse(song_section.is_valid_song_clip(out_path, duration=15.0))

    def test_pick_best_song_window_finds_fractional_gap_between_excluded_chapters(self):
        # 105s track: Prologue 0-40.2s, continuous song 40.2-55.2s, Credits 55.2-105s.
        samples = array.array("h")
        samples.extend(_dialogue_segment(40.2))
        samples.extend(_tone_segment(15.0, -10.0))
        samples.extend(_tone_segment(49.8, -25.0))
        profile = song_section.analyze_samples(samples)

        picked = song_section.pick_best_song_window(
            profile,
            clip_duration=15.0,
            min_start=3.0,
            max_end=90.0,
            excluded_ranges=[(0.0, 40.2), (55.2, 105.0)],
            require_pass=True,
        )
        self.assertIsNotNone(picked)
        start, end = picked
        self.assertAlmostEqual(start, 40.2, places=2)
        self.assertAlmostEqual(end, 55.2, places=2)

    def test_standalone_rejects_short_truncated_clip(self):
        short_clip = _write_mp4_from_samples(
            _tone_segment(6.0, -10.0),
            os.path.join(self.work, "short_6s.mp4"),
        )
        ev = song_section.evaluate_song_clip(short_clip, duration=15.0)
        self.assertIsNotNone(ev)
        self.assertFalse(ev.passed, f"6.0s clip must fail 15.0s validation: {ev}")
        self.assertIn("short_clip", ev.reasons)
        self.assertFalse(song_section.is_valid_song_clip(short_clip, duration=15.0))

    def test_standalone_rejects_14_7s_clip_as_short_clip(self):
        short_clip = _write_mp4_from_samples(
            _tone_segment(14.7, -10.0),
            os.path.join(self.work, "short_14_7s.mp4"),
        )
        ev = song_section.evaluate_song_clip(short_clip, duration=15.0)
        self.assertIsNotNone(ev)
        self.assertFalse(ev.passed, f"14.7s clip must fail 15.0s validation: {ev}")
        self.assertIn("short_clip", ev.reasons)

    def test_standalone_rejects_15s_container_with_14_2s_audio_as_short_clip(self):
        wav_path = os.path.join(self.work, "trunc_142.wav")
        out_path = os.path.join(self.work, "trunc_142_in_15s.mp4")
        samples = _tone_segment(14.2, -10.0)
        with wave.open(wav_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(8000)
            wf.writeframes(samples.tobytes())
        try:
            subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-y",
                    "-f", "lavfi", "-i", "color=c=black:s=64x64:r=10:d=15.0",
                    "-i", wav_path,
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "96k", out_path,
                ],
                check=True,
            )
        finally:
            if os.path.exists(wav_path):
                os.remove(wav_path)

        ev = song_section.evaluate_song_clip(out_path, duration=15.0)
        self.assertIsNotNone(ev)
        self.assertFalse(ev.passed, f"14.2s audio in 15.0s container must fail: {ev}")
        self.assertIn("short_clip", ev.reasons)


if __name__ == "__main__":
    unittest.main()
