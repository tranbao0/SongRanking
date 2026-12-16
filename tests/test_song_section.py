import array
import math
import os
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock
import wave

from . import context  # noqa: F401
from render import audio_classifier, song_section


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
        samples.extend(_dialogue_segment(40.2, sample_rate=song_section.SAMPLE_RATE))
        samples.extend(_tone_segment(15.0, -10.0, sample_rate=song_section.SAMPLE_RATE))
        samples.extend(_tone_segment(49.8, -25.0, sample_rate=song_section.SAMPLE_RATE))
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


def _uniform_semantic_profile(
    duration_s: float,
    *,
    music: float = 0.92,
    vocal: float = 0.03,
    speech: float = 0.01,
    sfx: float = 0.01,
    score_instr: float = 0.05,
    overrides: dict[int, dict[str, float]] | None = None,
    track_vocal_p90: float | None = None,
) -> audio_classifier.YamnetProfile:
    n = audio_classifier.complete_frame_count(int(round(duration_s * audio_classifier.SAMPLE_RATE)))
    m_vals = [music] * n
    v_vals = [vocal] * n
    sp_vals = [speech] * n
    sf_vals = [sfx] * n
    sc_vals = [score_instr] * n
    if overrides:
        for idx, patch in overrides.items():
            if 0 <= idx < n:
                if "music" in patch:
                    m_vals[idx] = patch["music"]
                if "vocal" in patch:
                    v_vals[idx] = patch["vocal"]
                if "speech" in patch:
                    sp_vals[idx] = patch["speech"]
                if "sfx" in patch:
                    sf_vals[idx] = patch["sfx"]
                if "score_instr" in patch:
                    sc_vals[idx] = patch["score_instr"]
    if track_vocal_p90 is None:
        music_vocals = [v_vals[i] for i in range(n) if m_vals[i] >= 0.45]
        pool = music_vocals if len(music_vocals) >= 5 else v_vals
        ordered = sorted(pool)
        if not ordered:
            p90 = 0.0
        else:
            pos = (len(ordered) - 1) * 0.90
            lo = int(math.floor(pos))
            hi = int(math.ceil(pos))
            p90 = ordered[lo] if lo == hi else ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)
    else:
        p90 = track_vocal_p90
    return audio_classifier.YamnetProfile(
        duration=duration_s,
        music=tuple(m_vals),
        vocal=tuple(v_vals),
        speech=tuple(sp_vals),
        sfx=tuple(sf_vals),
        score_instr=tuple(sc_vals),
        track_vocal_p90=p90,
    )


@unittest.skipUnless(_HAS_FFMPEG, "ffmpeg is required for song_section semantic tests")
class SongSectionSemanticGateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.work = cls._tmpdir.name
        cls.loud_clip_mp4 = _write_mp4_from_samples(
            _tone_segment(15.5, -10.0),
            os.path.join(cls.work, "loud_15s.mp4"),
        )

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()

    def test_standalone_rejects_loud_non_song_clips_and_passes_clean_controls(self):
        # Loud -10 dB audio clears every RMS check; semantic gating must catch non-song failures.
        failing_cases = {
            "siren_explosion_intro": _uniform_semantic_profile(
                15.0,
                music=0.90,
                vocal=0.02,
                overrides={f: {"music": 0.16, "sfx": 0.72} for f in range(2, 7)},
            ),
            "car_crash_sfx": _uniform_semantic_profile(
                15.0,
                music=0.90,
                vocal=0.02,
                overrides={f: {"music": 0.25, "sfx": 0.65} for f in range(18, 28)},
            ),
            "black_screen_crowd": _uniform_semantic_profile(
                15.0,
                music=0.88,
                vocal=0.04,
                overrides={f: {"music": 0.02, "speech": 0.58} for f in range(6, 10)},
            ),
            "dialogue_scene": _uniform_semantic_profile(
                15.0,
                music=0.85,
                vocal=0.04,
                overrides={f: {"music": 0.11, "speech": 0.76} for f in range(5, 10)},
            ),
        }
        passing_controls = {
            "rap_control": _uniform_semantic_profile(
                15.0, music=0.96, vocal=0.008, speech=0.04, sfx=0.01,
            ),
            "ballad_control": _uniform_semantic_profile(
                15.0, music=0.84, vocal=0.035, speech=0.01, sfx=0.01, score_instr=0.45,
            ),
            "edm_control": _uniform_semantic_profile(
                15.0, music=0.96, vocal=0.004, speech=0.01, sfx=0.01,
            ),
        }

        with mock.patch.object(audio_classifier, "ENABLED", True):
            for name, sem_profile in failing_cases.items():
                with self.subTest(failing=name):
                    with mock.patch.object(audio_classifier, "analyze_pcm", return_value=sem_profile):
                        ev = song_section.evaluate_song_clip(self.loud_clip_mp4, duration=15.0)
                        self.assertIsNotNone(ev)
                        self.assertFalse(ev.passed, f"{name} must fail semantic gate: {ev}")
                        self.assertTrue(
                            any(r.startswith("sem_") for r in ev.reasons),
                            f"expected sem_* reason for {name}, got {ev.reasons}",
                        )
                        self.assertFalse(
                            song_section.is_valid_song_clip(self.loud_clip_mp4, duration=15.0)
                        )

            for name, sem_profile in passing_controls.items():
                with self.subTest(passing=name):
                    with mock.patch.object(audio_classifier, "analyze_pcm", return_value=sem_profile):
                        ev = song_section.evaluate_song_clip(self.loud_clip_mp4, duration=15.0)
                        self.assertIsNotNone(ev)
                        self.assertTrue(ev.passed, f"{name} should pass: {ev}")
                        self.assertTrue(
                            song_section.is_valid_song_clip(self.loud_clip_mp4, duration=15.0)
                        )

    def test_full_track_rejects_loud_non_vocal_scores_and_picks_sung_chorus(self):
        scenarios = (
            ("organ_interlude", 0.001, 0.030, 0.72),
            ("western_score_intro", 0.003, 0.058, 0.68),
            ("dance_break", 0.002, 0.040, 0.50),
        )
        # 90s uniformly loud -10 dB audio: 0..45s non-vocal section, 45..90s sung chorus.
        samples = _tone_segment(90.0, -10.0, sample_rate=song_section.SAMPLE_RATE)
        n_frames = audio_classifier.complete_frame_count(len(samples))
        split_frame = int(round(45.0 / audio_classifier.FRAME_HOP_S))

        for name, low_voc, chorus_voc, score_instr in scenarios:
            with self.subTest(name=name):
                overrides = {
                    f: {"vocal": low_voc, "score_instr": score_instr}
                    for f in range(split_frame)
                }
                sem = _uniform_semantic_profile(
                    90.0,
                    music=0.90,
                    vocal=chorus_voc,
                    speech=0.01,
                    sfx=0.01,
                    score_instr=0.05,
                    overrides=overrides,
                )
                self.assertEqual(len(sem.music), n_frames)
                profile = song_section.analyze_samples(samples, semantic=sem)

                non_vocal_ev = song_section.score_song_window(profile, 10.0, clip_duration=15.0)
                self.assertFalse(non_vocal_ev.passed, f"{name} should fail vocal floor: {non_vocal_ev}")
                self.assertTrue(
                    any(r.startswith("non_vocal_score(") for r in non_vocal_ev.reasons),
                    non_vocal_ev.reasons,
                )

                chorus_ev = song_section.score_song_window(profile, 55.0, clip_duration=15.0)
                self.assertTrue(chorus_ev.passed, f"chorus should pass: {chorus_ev}")

                picked = song_section.pick_best_song_window(
                    profile, clip_duration=15.0, min_start=3.0, max_end=88.0,
                )
                self.assertIsNotNone(picked)
                start, end = picked
                self.assertGreaterEqual(start, 44.0)
                self.assertLessEqual(end, 88.0)

    def test_pick_best_song_window_relaxes_vocal_floor_before_movie_sfx(self):
        # 0..15s clean low-vocal instrumental (-12 dB), 15..30s louder vocal + dialogue (-10 dB).
        # Frames 30..32 sit past [0..15s] (frames 0..29) so every start >= 1.0s fails sem_speech_dom,
        # while [15..30s] scores strictly higher overall than [0..15s].
        samples = array.array("h")
        samples.extend(_tone_segment(15.0, -12.0, sample_rate=song_section.SAMPLE_RATE))
        samples.extend(_tone_segment(15.0, -10.0, sample_rate=song_section.SAMPLE_RATE))

        n_frames = audio_classifier.complete_frame_count(len(samples))
        overrides = {
            f: {"vocal": 0.06, "score_instr": 0.05}
            for f in range(30, n_frames)
        }
        for f in (30, 31, 32):
            overrides[f] = {
                "music": 0.45,
                "vocal": 0.06,
                "speech": 0.80,
                "sfx": 0.01,
                "score_instr": 0.05,
            }
        sem = _uniform_semantic_profile(
            30.0,
            music=0.92,
            vocal=0.002,
            speech=0.01,
            sfx=0.01,
            score_instr=0.50,
            overrides=overrides,
            track_vocal_p90=0.040,
        )
        profile = song_section.analyze_samples(samples, semantic=sem)

        clean_ev = song_section.score_song_window(profile, 0.0, clip_duration=15.0)
        dialogue_ev = song_section.score_song_window(profile, 15.0, clip_duration=15.0)
        self.assertFalse(clean_ev.passed)
        self.assertTrue(any(r.startswith("non_vocal_score(") for r in clean_ev.reasons))
        self.assertFalse(dialogue_ev.passed)
        self.assertTrue(any(r.startswith("sem_speech_dom(") for r in dialogue_ev.reasons))
        self.assertGreater(dialogue_ev.score, clean_ev.score)

        # Tier 1 fails everywhere, so Tier 2 relaxes only the vocal floor and picks (0.0, 15.0).
        self.assertIsNone(
            song_section.pick_best_song_window(
                profile, clip_duration=15.0, min_start=0.0, max_end=30.0, require_pass=True,
            )
        )
        picked = song_section.pick_best_song_window(
            profile, clip_duration=15.0, min_start=0.0, max_end=30.0, require_pass=False,
        )
        self.assertEqual(picked, (0.0, 15.0))

    def test_single_pass_16khz_decode_and_unpadded_pcm_for_classifier(self):
        self.assertEqual(song_section.SAMPLE_RATE, 16000)
        clean_sem = _uniform_semantic_profile(15.0, music=0.92, vocal=0.04)

        with mock.patch.object(audio_classifier, "ENABLED", True):
            with (
                mock.patch.object(
                    song_section, "decode_audio_pcm", wraps=song_section.decode_audio_pcm
                ) as spy_decode,
                mock.patch.object(
                    audio_classifier, "analyze_pcm", return_value=clean_sem
                ) as spy_analyze,
            ):
                profile = song_section.analyze_audio(self.loud_clip_mp4, max_duration=15.0)
                self.assertIsNotNone(profile)
                self.assertEqual(profile.semantic, clean_sem)
                self.assertEqual(spy_decode.call_count, 1)
                self.assertEqual(spy_analyze.call_count, 1)
                pcm_arg = spy_analyze.call_args.args[0]
                self.assertEqual(spy_analyze.call_args.kwargs.get("sample_rate"), 16000)
                self.assertGreater(len(pcm_arg), 14 * 16000)

        # Truncated 13.8s audio inside a 15.0s video container: classifier receives unpadded PCM.
        wav_path = os.path.join(self.work, "sem_trunc_138.wav")
        trunc_mp4 = os.path.join(self.work, "sem_trunc_15s.mp4")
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
                    "-c:a", "aac", "-b:a", "96k", trunc_mp4,
                ],
                check=True,
            )
        finally:
            if os.path.exists(wav_path):
                os.remove(wav_path)

        seen_lengths = []

        def record_pcm(pcm, sample_rate=16000):
            seen_lengths.append((len(pcm), sample_rate))
            return _uniform_semantic_profile(len(pcm) / sample_rate, music=0.92, vocal=0.04)

        with mock.patch.object(audio_classifier, "ENABLED", True):
            with (
                mock.patch.object(
                    song_section, "decode_audio_pcm", wraps=song_section.decode_audio_pcm
                ) as spy_decode,
                mock.patch.object(audio_classifier, "analyze_pcm", side_effect=record_pcm),
            ):
                ev = song_section.evaluate_song_clip(trunc_mp4, duration=15.0)
                self.assertIsNotNone(ev)
                self.assertFalse(ev.passed)
                self.assertEqual(spy_decode.call_count, 1)
                self.assertEqual(len(seen_lengths), 1)
                pcm_len, rate = seen_lengths[0]
                self.assertEqual(rate, 16000)
                self.assertLess(pcm_len, int(14.5 * 16000))

    def test_classifier_runtime_error_propagates(self):
        with mock.patch.object(audio_classifier, "ENABLED", True):
            with mock.patch.object(
                audio_classifier,
                "analyze_pcm",
                side_effect=RuntimeError("model download failed"),
            ):
                with self.assertRaises(RuntimeError):
                    song_section.analyze_audio(self.loud_clip_mp4, max_duration=15.0)
                with self.assertRaises(RuntimeError):
                    song_section.evaluate_song_clip(self.loud_clip_mp4, duration=15.0)


if __name__ == "__main__":
    unittest.main()


_YAMNET_MODEL = os.path.expanduser("~/.cache/SongRanking/models/yamnet.onnx")
_PLUCK = (
    "exp(-6*mod(t,0.5))*(sin(2*PI*220*t)+0.6*sin(2*PI*277.2*t)+0.5*sin(2*PI*329.6*t)"
    "+0.3*sin(2*PI*440*t)+0.2*sin(2*PI*660*t))"
)
_KICK = "1.2*exp(-25*mod(t,0.5))*sin(2*PI*(60+90*exp(-30*mod(t,0.5)))*t)"
_BASS = "0.5*sin(2*PI*(if(lt(mod(t,4),2),110,98))*t)"
_BAND = f"{_PLUCK}+{_KICK}+{_BASS}"


@unittest.skipUnless(_HAS_FFMPEG and os.path.isfile(_YAMNET_MODEL), "ffmpeg and the YAMNet model are required")
class LeveledClipGateTest(unittest.TestCase):
    """Full gate with the real classifier on quiet music and non-music controls."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.scratch = os.path.join(self.dir, "scratch")
        os.mkdir(self.scratch)
        for patcher in (
            mock.patch.object(audio_classifier, "ENABLED", True),
            mock.patch.object(audio_classifier.config, "yamnet_model_path", return_value=audio_classifier.Path(_YAMNET_MODEL)),
            mock.patch.object(tempfile, "tempdir", self.scratch),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        audio_classifier.reset_session()
        self.addCleanup(audio_classifier.reset_session)

    def _clip(self, name, expr=_BAND, *, lufs=None, gain_db=0.0, duration=15.0, extra_af=""):
        """Render `expr` to an AAC mp4 at `lufs` integrated loudness, or scaled by `gain_db`."""
        path = os.path.join(self.dir, f"{name}.mp4")
        level = f"loudnorm=I={lufs}:TP=-1:LRA=20,aresample=48000" if lufs is not None else f"volume={gain_db}dB"
        af = ",".join(f for f in (level, extra_af) if f)
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"aevalsrc='{expr}':s=48000:d={duration}",
             "-af", af, "-ac", "2", "-c:a", "aac", "-b:a", "256k", path],
            check=True,
        )
        return path

    def _leveled_samples(self, path):
        """Evaluate `path` and return the loudness of each leveled sample the gate judged."""
        measured = []
        real = song_section._evaluate_clip

        def spy(sample_path, duration):
            if sample_path != path:
                measured.append(song_section.loudness.measure(sample_path, "anull"))
            return real(sample_path, duration)

        with mock.patch.object(song_section, "_evaluate_clip", side_effect=spy):
            evaluation = song_section.evaluate_song_clip(path, duration=15.0)
        return evaluation, measured

    def _assert_rejected(self, path):
        evaluation, _ = self._leveled_samples(path)
        self.assertIsNotNone(evaluation)
        self.assertFalse(evaluation.passed, evaluation.reasons)
        self.assertEqual(os.listdir(self.scratch), [])
        return evaluation

    def test_quiet_music_passes_after_mix_leveling_and_source_stays_unchanged(self):
        path = self._clip("quiet", lufs=-26)
        with open(path, "rb") as f:
            before = f.read()
        raw, music_checked = song_section._evaluate_clip(path, 15.0)
        self.assertTrue(music_checked)
        self.assertFalse(raw.passed)
        self.assertEqual(song_section._clip_gate_reasons(raw.metrics, absolute=False), [])
        self.assertIn("quiet_p80", raw.reasons[0])

        evaluation, measured = self._leveled_samples(path)

        self.assertTrue(evaluation.passed, evaluation.reasons)
        self.assertEqual(len(measured), 1)
        self.assertAlmostEqual(measured[0].integrated, song_section.loudness.TARGET_LUFS, delta=0.5)
        self.assertLessEqual(measured[0].true_peak, song_section.loudness.TRUE_PEAK_DBTP + 0.1)
        with open(path, "rb") as f:
            self.assertEqual(f.read(), before)
        self.assertEqual(os.listdir(self.scratch), [])

    def test_quiet_music_with_high_peaks_runs_the_limiter_and_holds_the_ceiling(self):
        path = self._clip("peaky", expr=f"{_BAND}+6*exp(-200*mod(t,2))*sin(2*PI*1000*t)", gain_db=-19)
        chain = song_section.loudness.slice_chain(0, 15 * song_section.loudness.MIX_SAMPLE_RATE)
        filters = song_section.loudness.leveling_filters(song_section.loudness.measure(path, chain))
        self.assertTrue(any(f.startswith("alimiter") for f in filters), filters)

        evaluation, measured = self._leveled_samples(path)

        self.assertTrue(evaluation.passed, evaluation.reasons)
        self.assertLessEqual(measured[0].true_peak, song_section.loudness.TRUE_PEAK_DBTP + 0.1)
        self.assertAlmostEqual(measured[0].integrated, song_section.loudness.TARGET_LUFS, delta=1.0)

    def test_normalized_music_passes_without_a_leveled_sample(self):
        evaluation, measured = self._leveled_samples(self._clip("normal", lufs=-14))
        self.assertTrue(evaluation.passed, evaluation.reasons)
        self.assertEqual(measured, [])

    def test_silence_and_near_silence_are_rejected(self):
        self._assert_rejected(self._clip("silence", expr="0"))
        self._assert_rejected(self._clip("near_silence", expr="0.02*(random(0)-0.5)", gain_db=-30))

    def test_steady_noise_and_hum_are_rejected(self):
        for name, expr, gain in (("white", "random(0)-0.5", -6), ("hum", "0.3*sin(2*PI*60*t)", -20)):
            evaluation = self._assert_rejected(self._clip(name, expr=expr, gain_db=gain))
            self.assertTrue(any(r.startswith("sem_") or r.startswith("low_active") for r in evaluation.reasons), evaluation.reasons)

    def test_speech_like_bursts_are_rejected(self):
        path = os.path.join(self.dir, "dialogue.mp4")
        _write_mp4_from_samples(_dialogue_segment(15.0), path)
        self._assert_rejected(path)

    def test_short_quiet_music_is_rejected(self):
        evaluation = self._assert_rejected(self._clip("short", lufs=-26, duration=8.0))
        self.assertIn("short_clip", evaluation.reasons)

    def test_quiet_music_with_a_gap_is_rejected(self):
        gap = "volume=enable='between(t,6,7.6)':volume=0"
        evaluation = self._assert_rejected(self._clip("gap", lufs=-26, extra_af=gap))
        self.assertTrue(any(r.startswith("drop_gap") for r in evaluation.reasons), evaluation.reasons)

    def test_quiet_music_with_a_relative_tail_drop_is_rejected(self):
        drop = "volume=enable='gte(t,12)':volume=-16dB"
        evaluation = self._assert_rejected(self._clip("tail_drop", lufs=-26, extra_af=drop))
        self.assertTrue(any(r.startswith("tail3_drop") for r in evaluation.reasons), evaluation.reasons)

    def test_quiet_music_without_the_classifier_is_not_leveled(self):
        path = self._clip("no_classifier", lufs=-26)
        with mock.patch.object(audio_classifier, "ENABLED", False):
            evaluation, measured = self._leveled_samples(path)
        self.assertFalse(evaluation.passed)
        self.assertEqual(measured, [])

    def test_unmeasured_loudness_keeps_the_rejection(self):
        path = self._clip("unmeasured", lufs=-26)
        with mock.patch.object(song_section.loudness, "measure", return_value=None):
            evaluation, measured = self._leveled_samples(path)
        self.assertFalse(evaluation.passed)
        self.assertEqual(measured, [])

    def test_interrupted_leveling_removes_its_sample(self):
        path = self._clip("interrupted", lufs=-26)
        real_run = subprocess.run

        def interrupt(cmd, *args, **kwargs):
            if cmd[-1].endswith("leveled.wav"):
                real_run(cmd, *args, **kwargs)
                raise KeyboardInterrupt
            return real_run(cmd, *args, **kwargs)

        with mock.patch.object(song_section.subprocess, "run", side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                song_section.evaluate_song_clip(path, duration=15.0)
        self.assertEqual(os.listdir(self.scratch), [])
