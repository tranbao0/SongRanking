"""
Offline unit and FFmpeg tests for Studio-Audio Pairing.

Covers low-fidelity upload detection, chart sibling audio_url resolution,
chart_state forwarding, 8 kHz cross-correlation alignment against noisy
room-reverb clips, weak-confidence chorus fallback, FFmpeg muxing with
video stream preservation and SNR verification, offline fail-soft behavior,
pipeline integration, and cache cleanup safety.
"""

from __future__ import annotations

import array
import contextlib
import csv
import io
import json
import math
import os
import random
import shutil
import subprocess
import tempfile
import unittest
import wave
from datetime import date
from pathlib import Path
from unittest import mock

import numpy as np

from . import context
from .context import add_channel, add_snapshot, add_video, make_db

import charts
from registry import db
from render import chart_state, encoding, pipeline
from shared import cache_cleanup, mv_filter, ytdlp_throttle

_HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _write_wav_from_float(samples: np.ndarray, wav_path: Path, sample_rate: int = 16000) -> Path:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return wav_path


def _encode_m4a_from_float(samples: np.ndarray, out_path: Path, sample_rate: int = 16000) -> Path:
    wav_path = out_path.with_suffix(".wav")
    _write_wav_from_float(samples, wav_path, sample_rate=sample_rate)
    try:
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y",
                "-i", str(wav_path),
                "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "160k",
                str(out_path),
            ],
            check=True,
        )
    finally:
        wav_path.unlink(missing_ok=True)
    return out_path


def _encode_mp4_from_float(
    samples: np.ndarray,
    out_path: Path,
    sample_rate: int = 16000,
    width: int = 64,
    height: int = 64,
    fps: int = 10,
) -> Path:
    duration_s = len(samples) / float(sample_rate)
    wav_path = out_path.with_suffix(".wav")
    _write_wav_from_float(samples, wav_path, sample_rate=sample_rate)
    try:
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y",
                "-f", "lavfi", "-i", f"testsrc=size={width}x{height}:rate={fps}:duration={duration_s:.3f}",
                "-i", str(wav_path),
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "128k",
                "-shortest",
                str(out_path),
            ],
            check=True,
        )
    finally:
        wav_path.unlink(missing_ok=True)
    return out_path


def _synthesize_structured_track(duration_s: float = 45.0, sample_rate: int = 16000, seed: int = 42) -> np.ndarray:
    """Build a deterministic musical track with unique rhythmic accents and harmonic phrases."""
    rng = random.Random(seed)
    n_samples = int(round(duration_s * sample_rate))
    signal = np.zeros(n_samples, dtype=np.float64)
    t_all = np.arange(n_samples, dtype=np.float64) / sample_rate

    # Non-repeating sequence of rhythmic note hits across bass, vocal-mid, and treble bands.
    cursor = 0.0
    step_idx = 0
    while cursor < duration_s:
        step_dur = rng.choice([0.18, 0.24, 0.31, 0.42, 0.55])
        start_i = int(round(cursor * sample_rate))
        end_i = min(n_samples, int(round((cursor + step_dur) * sample_rate)))
        if end_i <= start_i:
            break
        local_t = np.arange(end_i - start_i, dtype=np.float64) / sample_rate
        attack = np.minimum(1.0, local_t / 0.012)
        decay = np.exp(-local_t / rng.uniform(0.08, 0.30))
        env = attack * decay

        f_bass = rng.choice([98.0, 110.0, 130.8, 146.8, 164.8, 196.0])
        f_mid = rng.choice([330.0, 392.0, 440.0, 523.3, 587.3, 659.3, 784.0])
        f_hi = rng.choice([1046.5, 1318.5, 1568.0, 1760.0, 2093.0])

        amp = rng.uniform(0.18, 0.55) if (step_idx % 5 != 0) else rng.uniform(0.04, 0.10)
        phrase = (
            0.45 * np.sin(2.0 * math.pi * f_bass * local_t)
            + 0.35 * np.sin(2.0 * math.pi * f_mid * local_t)
            + 0.20 * np.sin(2.0 * math.pi * f_hi * local_t)
        )
        signal[start_i:end_i] += amp * env * phrase
        cursor += step_dur
        step_idx += 1

    # Add a gentle continuous pad so the track passes continuous-music energy checks.
    signal += 0.06 * np.sin(2.0 * math.pi * 220.0 * t_all)
    peak = float(np.max(np.abs(signal))) or 1.0
    return (signal / peak) * 0.75


def _simulate_room_reverb_and_noise(clean_slice: np.ndarray, sample_rate: int = 16000, seed: int = 99) -> np.ndarray:
    """Apply multi-tap room reflections, EQ coloration, and broadband room/crowd noise."""
    out = clean_slice.astype(np.float64) * 0.55
    taps = [(0.032, 0.32), (0.068, 0.24), (0.115, 0.16), (0.175, 0.10), (0.240, 0.06)]
    for delay_s, gain in taps:
        shift = int(round(delay_s * sample_rate))
        if 0 < shift < len(out):
            out[shift:] += gain * clean_slice[:-shift]

    # Simple first-order high-pass tilt to mimic a room microphone.
    tilted = np.empty_like(out)
    tilted[0] = out[0]
    tilted[1:] = out[1:] - 0.55 * out[:-1]

    rng = np.random.default_rng(seed)
    signal_rms = float(np.sqrt(np.mean(tilted ** 2))) or 1e-3
    # Add room noise at roughly 4 dB SNR.
    noise_rms = signal_rms / (10.0 ** (4.0 / 20.0))
    noise = rng.normal(0.0, noise_rms, size=len(tilted))
    mixed = tilted + noise
    peak = float(np.max(np.abs(mixed))) or 1.0
    return (mixed / peak) * 0.70


def _decode_mono_float(path: Path, sample_rate: int = 16000) -> np.ndarray:
    res = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", str(path),
            "-vn", "-ac", "1", "-ar", str(sample_rate),
            "-f", "s16le", "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    usable = len(res.stdout) - (len(res.stdout) % 2)
    pcm = array.array("h")
    pcm.frombytes(res.stdout[:usable])
    return np.asarray(pcm, dtype=np.float64) / 32768.0


def _probe_streams(path: Path) -> dict:
    res = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration:stream=codec_type,codec_name,width,height,sample_rate,channels,nb_frames,duration",
            "-of", "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(res.stdout)


class NeedsStudioAudioTest(unittest.TestCase):
    def test_detects_low_fidelity_practice_choreo_and_concert_uploads(self):
        positives = [
            "BLACKPINK - 'Don't Know What To Do' DANCE PRACTICE VIDEO (MOVING VER.)",
            "BLACKPINK - Don't Know What To Do (MOVING VER.)",
            "BLACKPINK - Forever Young (MOVING VER.)",
            "BTS (방탄소년단) '고민보다 Go (Go Go)' Dance Practice (Halloween ver.)",
            "BTS - Go Go (Halloween ver.)",
            "TWICE - CRY FOR ME (Choreography - 2)",
            "BLACKPINK - Typa Girl (Live at Coachella 2023)",
            "BLACKPINK - Kiss and Make Up (ARENA TOUR)",
            "IVE - LOVE DIVE (Live at Tokyo Dome)",
            "NewJeans 'OMG' Dance Practice",
            "SEVENTEEN 'Super' Choreography Video",
        ]
        for title in positives:
            with self.subTest(title=title):
                self.assertTrue(mv_filter.needs_studio_audio(title))

        self.assertTrue(mv_filter.needs_studio_audio("Untitled", video_kind="dance_practice"))
        self.assertTrue(mv_filter.needs_studio_audio("Untitled", video_kind="stage"))

    def test_never_triggers_on_official_mv_performance_audio_lyric_or_studio_live(self):
        negatives = [
            "BLACKPINK - 'Pink Venom' M/V",
            "BTS (방탄소년단) 'Dynamite' Official MV",
            "BLACKPINK - 'How You Like That' DANCE PERFORMANCE VIDEO",
            "aespa 'Supernova' Performance Video",
            "BLACKPINK - 'Kiss and Make Up' (Lyric Video)",
            "BLACKPINK - 'Typa Girl' (Official Audio)",
            "LE SSERAFIM 'ANTIFRAGILE' Visualizer",
            "IU 'Love wins all' Live Clip",
            "TAEYEON 'To. X' (Live Studio Session)",
            "DAY6 'Welcome to the Show' (Live in Studio)",
            "Artist - 'Halloween' Official MV",
        ]
        for title in negatives:
            with self.subTest(title=title):
                self.assertFalse(mv_filter.needs_studio_audio(title))

        for kind in ("mv", "performance", "audio", "lyric", "visualizer", "live_clip"):
            with self.subTest(kind=kind):
                self.assertFalse(mv_filter.needs_studio_audio("Dance Practice (ARENA TOUR)", video_kind=kind))


class ComputeChartStudioAudioSiblingTest(unittest.TestCase):
    def setUp(self):
        self.conn = make_db(keep_open=True)
        self.addCleanup(self.conn.really_close)
        self.today = date.today().isoformat()
        patcher = mock.patch.object(db, "get_connection", return_value=self.conn)
        patcher.start()
        self.addCleanup(patcher.stop)
        add_channel(self.conn, "UC_bp", genre="kpop", display_name="BLACKPINK")

    def _define(self, **overrides):
        definition = {
            "name": "t", "genre": "kpop", "metric": "cumulative",
            "window_days": None, "limit": 10,
        }
        definition.update(overrides)
        return mock.patch.object(charts, "_load_definition", return_value=definition)

    def test_compute_chart_attaches_sibling_audio_url_for_coachella_and_arena_tour(self):
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (1, 'UC_bp', 'Typa Girl', '2026-01-01')"
        )
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (2, 'UC_bp', 'Kiss and Make Up', '2026-01-01')"
        )
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (3, 'UC_bp', 'Pink Venom', '2026-01-01')"
        )
        # Song 1: Coachella live clip + Official Audio sibling.
        add_video(self.conn, "coachella01", "UC_bp", title="BLACKPINK - Typa Girl (Live at Coachella 2023)", song_id=1)
        add_video(self.conn, "UhxW9Njqqu0", "UC_bp", title="BLACKPINK - Typa Girl (Official Audio)", song_id=1)
        add_snapshot(self.conn, "coachella01", self.today, 50_000_000)
        add_snapshot(self.conn, "UhxW9Njqqu0", self.today, 90_000_000)

        # Song 2: Arena Tour clip + Official Audio sibling + lower-viewed Lyric Video sibling.
        add_video(self.conn, "arenatour01", "UC_bp", title="BLACKPINK - Kiss and Make Up (ARENA TOUR)", song_id=2)
        add_video(self.conn, "AX3Bsiq-13k", "UC_bp", title="BLACKPINK - Kiss and Make Up (Official Audio)", song_id=2)
        add_video(self.conn, "lyriclow001", "UC_bp", title="BLACKPINK - Kiss and Make Up (Lyric Video)", song_id=2)
        add_snapshot(self.conn, "arenatour01", self.today, 60_000_000)
        add_snapshot(self.conn, "AX3Bsiq-13k", self.today, 120_000_000)
        add_snapshot(self.conn, "lyriclow001", self.today, 15_000_000)

        # Song 3: Official MV + Official Audio -> must NOT attach audio_url.
        add_video(self.conn, "pinkvenom01", "UC_bp", title="BLACKPINK - 'Pink Venom' M/V", song_id=3)
        add_video(self.conn, "pinkaudio01", "UC_bp", title="BLACKPINK - Pink Venom (Official Audio)", song_id=3)
        add_snapshot(self.conn, "pinkvenom01", self.today, 800_000_000)
        add_snapshot(self.conn, "pinkaudio01", self.today, 50_000_000)
        self.conn.commit()

        with self._define():
            results = charts.compute_chart("t")

        by_id = {r["id"]: r for r in results}
        # Moving visual URLs are preserved while audio_url points to the studio sibling.
        self.assertEqual(by_id["coachella01"]["url"], "https://www.youtube.com/watch?v=coachella01")
        self.assertEqual(by_id["coachella01"]["audio_url"], "https://www.youtube.com/watch?v=UhxW9Njqqu0")

        self.assertEqual(by_id["arenatour01"]["url"], "https://www.youtube.com/watch?v=arenatour01")
        self.assertEqual(by_id["arenatour01"]["audio_url"], "https://www.youtube.com/watch?v=AX3Bsiq-13k")

        self.assertEqual(by_id["pinkvenom01"]["url"], "https://www.youtube.com/watch?v=pinkvenom01")
        self.assertNotIn("audio_url", by_id["pinkvenom01"])

    def test_compute_chart_falls_back_to_mv_sibling_when_no_audio_or_lyric_exists(self):
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (10, 'UC_bp', 'Forever Young', '2026-01-01')"
        )
        add_video(self.conn, "moving00001", "UC_bp", title="BLACKPINK - Forever Young (MOVING VER.)", song_id=10)
        add_video(self.conn, "perf0000001", "UC_bp", title="BLACKPINK - Forever Young (Performance Video)", song_id=10)
        add_snapshot(self.conn, "moving00001", self.today, 200_000_000)
        add_snapshot(self.conn, "perf0000001", self.today, 50_000_000)
        self.conn.commit()

        with self._define():
            results = charts.compute_chart("t")

        self.assertEqual(results[0]["url"], "https://www.youtube.com/watch?v=moving00001")
        self.assertEqual(results[0]["audio_url"], "https://www.youtube.com/watch?v=perf0000001")

    def test_songs_from_search_and_save_run_state_forward_optional_audio_url(self):
        results = [
            {
                "id": "arenatour01",
                "title": "BLACKPINK - Kiss and Make Up (ARENA TOUR)",
                "uploader": "BLACKPINK",
                "views": 180_000_000,
                "release_year": 2018,
                "release_date": "2018.10.19",
                "years_on_chart": 9,
                "months_on_chart": 96,
                "url": "https://www.youtube.com/watch?v=arenatour01",
                "audio_url": "https://www.youtube.com/watch?v=AX3Bsiq-13k",
            },
            {
                "id": "pinkvenom01",
                "title": "BLACKPINK - 'Pink Venom' M/V",
                "uploader": "BLACKPINK",
                "views": 800_000_000,
                "release_year": 2022,
                "release_date": "2022.08.19",
                "years_on_chart": 5,
                "months_on_chart": 50,
                "url": "https://www.youtube.com/watch?v=pinkvenom01",
            },
        ]
        songs = chart_state.songs_from_search(results, history={})
        self.assertEqual(songs[0]["audio_url"], "https://www.youtube.com/watch?v=AX3Bsiq-13k")
        self.assertEqual(songs[0]["_raw_title"], "BLACKPINK - Kiss and Make Up (ARENA TOUR)")
        self.assertFalse(songs[1].get("audio_url"))

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "chart.csv"
            songs[0]["rank"] = "1"
            songs[1]["rank"] = "2"
            chart_state.save_run_state(songs, csv_path)
            history = chart_state.load_history(csv_path)
            self.assertEqual(
                history["https://www.youtube.com/watch?v=arenatour01"]["audio_url"],
                "https://www.youtube.com/watch?v=AX3Bsiq-13k",
            )


@unittest.skipUnless(_HAS_FFMPEG, "ffmpeg and ffprobe are required for studio audio DSP tests")
class AlignAndMuxStudioAudioTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_align_studio_audio_recovers_exact_offset_under_reverb_and_noise(self):
        from render import studio_audio

        sr = 16000
        master = _synthesize_structured_track(duration_s=45.0, sample_rate=sr, seed=42)
        true_offset_s = 17.40
        clip_dur_s = 15.0
        start_i = int(round(true_offset_s * sr))
        end_i = start_i + int(round(clip_dur_s * sr))
        corrupted = _simulate_room_reverb_and_noise(master[start_i:end_i], sample_rate=sr, seed=99)

        studio_m4a = _encode_m4a_from_float(master, self.root / "studio_master.m4a", sample_rate=sr)
        visual_mp4 = _encode_mp4_from_float(corrupted, self.root / "visual_noisy.mp4", sample_rate=sr)

        result = studio_audio.align_studio_audio(visual_mp4, studio_m4a)
        self.assertTrue(result.aligned, f"Expected strong alignment, got {result}")
        self.assertEqual(result.method, "correlation")
        self.assertLessEqual(
            abs(result.offset_s - true_offset_s),
            0.15,
            f"Expected offset within 0.15s of {true_offset_s}, got {result.offset_s} ({result})",
        )

    def test_align_studio_audio_falls_back_to_chorus_when_uncorrelated(self):
        from render import studio_audio

        sr = 16000
        # Studio track with quiet intro (0..18s), loud chorus (18..38s), quiet outro (38..45s).
        n_total = int(45.0 * sr)
        t = np.arange(n_total, dtype=np.float64) / sr
        master = np.zeros(n_total, dtype=np.float64)
        master[: int(18.0 * sr)] = 0.02 * np.sin(2.0 * math.pi * 220.0 * t[: int(18.0 * sr)])
        chorus_t = t[int(18.0 * sr) : int(38.0 * sr)]
        master[int(18.0 * sr) : int(38.0 * sr)] = (
            0.40 * np.sin(2.0 * math.pi * 440.0 * chorus_t)
            + 0.25 * np.sin(2.0 * math.pi * 660.0 * chorus_t)
        )
        master[int(38.0 * sr) :] = 0.02 * np.sin(2.0 * math.pi * 220.0 * t[int(38.0 * sr) :])

        # Crowd noise / live talking unrelated to the studio master.
        rng = np.random.default_rng(7)
        crowd = rng.normal(0.0, 0.20, size=int(15.0 * sr))

        studio_m4a = _encode_m4a_from_float(master, self.root / "studio_chorus.m4a", sample_rate=sr)
        visual_mp4 = _encode_mp4_from_float(crowd, self.root / "visual_crowd.mp4", sample_rate=sr)

        result = studio_audio.align_studio_audio(visual_mp4, studio_m4a)
        self.assertFalse(result.aligned, f"Expected weak confidence fallback, got {result}")
        self.assertEqual(result.method, "chorus_fallback")
        self.assertGreaterEqual(result.offset_s, 17.0)
        self.assertLessEqual(result.offset_s, 24.0)

    def test_mux_studio_audio_preserves_video_stream_and_improves_audio_snr(self):
        from render import studio_audio

        sr = 16000
        dur_s = 10.0
        t_master = np.arange(int(30.0 * sr), dtype=np.float64) / sr
        # Clean studio master: crisp 440 Hz + 880 Hz harmonic tone.
        master = 0.45 * np.sin(2.0 * math.pi * 440.0 * t_master) + 0.20 * np.sin(2.0 * math.pi * 880.0 * t_master)

        # Visual clip with very noisy audio (mostly broadband static hiss + weak 440 Hz).
        rng = np.random.default_rng(123)
        t_clip = np.arange(int(dur_s * sr), dtype=np.float64) / sr
        noisy = 0.04 * np.sin(2.0 * math.pi * 440.0 * t_clip) + rng.normal(0.0, 0.35, size=len(t_clip))
        noisy = np.clip(noisy, -0.9, 0.9)

        studio_m4a = _encode_m4a_from_float(master, self.root / "clean_studio.m4a", sample_rate=sr)
        visual_mp4 = _encode_mp4_from_float(noisy, self.root / "noisy_visual.mp4", sample_rate=sr, width=80, height=64, fps=10)
        out_mp4 = self.root / "muxed_studio.mp4"

        studio_audio.mux_studio_audio(
            visual_mp4,
            studio_m4a,
            out_mp4,
            offset_s=5.0,
            aligned=True,
        )

        self.assertTrue(out_mp4.is_file())
        orig_probe = _probe_streams(visual_mp4)
        out_probe = _probe_streams(out_mp4)

        orig_v = [s for s in orig_probe["streams"] if s["codec_type"] == "video"][0]
        out_v = [s for s in out_probe["streams"] if s["codec_type"] == "video"][0]
        out_a = [s for s in out_probe["streams"] if s["codec_type"] == "audio"][0]

        self.assertEqual(out_v["codec_name"], orig_v["codec_name"])
        self.assertEqual(out_v["width"], orig_v["width"])
        self.assertEqual(out_v["height"], orig_v["height"])
        self.assertEqual(out_v.get("nb_frames"), orig_v.get("nb_frames"))
        self.assertEqual(out_a["codec_name"], "aac")
        self.assertEqual(int(out_a["channels"]), 2)
        self.assertGreaterEqual(float(out_a["duration"]), dur_s * 0.95)

        # Measure tonal SNR around 440 Hz + 880 Hz in noisy input vs studio-muxed output.
        def _tonal_snr_db(path: Path) -> float:
            samples = _decode_mono_float(path, sample_rate=sr)
            # Trim 0.5s edges to ignore codec priming / fade edges.
            mid = samples[int(0.5 * sr) : int((dur_s - 0.5) * sr)]
            spec = np.abs(np.fft.rfft(mid * np.hanning(len(mid)))) ** 2
            freqs = np.fft.rfftfreq(len(mid), d=1.0 / sr)
            sig_mask = (np.abs(freqs - 440.0) <= 15.0) | (np.abs(freqs - 880.0) <= 15.0)
            sig_power = float(np.sum(spec[sig_mask]))
            noise_power = float(np.sum(spec[~sig_mask])) + 1e-12
            return 10.0 * math.log10(sig_power / noise_power)

        noisy_snr = _tonal_snr_db(visual_mp4)
        muxed_snr = _tonal_snr_db(out_mp4)
        self.assertLess(noisy_snr, -5.0)
        self.assertGreater(muxed_snr, 15.0)
        self.assertGreater(muxed_snr - noisy_snr, 20.0)

        # Also verify chorus-fallback fade mode produces a valid muxed MP4.
        out_fade_mp4 = self.root / "muxed_chorus_fade.mp4"
        studio_audio.mux_studio_audio(
            visual_mp4,
            studio_m4a,
            out_fade_mp4,
            offset_s=5.0,
            aligned=False,
        )
        self.assertTrue(out_fade_mp4.is_file())
        fade_samples = _decode_mono_float(out_fade_mp4, sample_rate=sr)
        head_rms = float(np.sqrt(np.mean(fade_samples[: int(0.05 * sr)] ** 2)))
        body_rms = float(np.sqrt(np.mean(fade_samples[int(2.0 * sr) : int(4.0 * sr)] ** 2)))
        self.assertGreater(body_rms, head_rms * 3.0)


class StudioAudioFailSoftAndCleanupTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_offline_and_download_failure_fail_soft_without_network(self):
        from render import studio_audio

        context.clear_network_leaks()
        audio_dir = self.root / "audio"
        audio_dir.mkdir()
        visual_clip = self.root / "visual.mp4"
        visual_clip.write_bytes(b"fake-video")
        out_clip = self.root / "studio_raw_rank1.mp4"

        song = {
            "rank": "1",
            "title": "Go Go",
            "_raw_title": "BTS - Go Go (Halloween ver.)",
            "artist": "BTS",
            "url": "https://www.youtube.com/watch?v=Fl54gG0B8I0",
        }

        # Offline with no cached studio audio: must skip search/download and return original clip.
        res_path = studio_audio.pair_clip_with_studio_audio(
            song,
            visual_clip,
            out_clip,
            offline=True,
            cache_dir=audio_dir,
        )
        self.assertEqual(str(res_path), str(visual_clip))
        self.assertFalse(out_clip.exists())
        self.assertEqual(context.NETWORK_LEAKS, [])

        # Online download failure: must fail soft and return original clip.
        song_with_url = {**song, "audio_url": "https://www.youtube.com/watch?v=studio12345"}
        failed_proc = subprocess.CompletedProcess([], 1, "", "network error")
        with mock.patch.object(
            ytdlp_throttle,
            "run_with_fallback",
            return_value=(failed_proc, ytdlp_throttle.YtdlpErrorKind.BOT_OR_CLIENT),
        ):
            res_path = studio_audio.pair_clip_with_studio_audio(
                song_with_url,
                visual_clip,
                out_clip,
                offline=False,
                cache_dir=audio_dir,
            )
        self.assertEqual(str(res_path), str(visual_clip))
        self.assertFalse(out_clip.exists())

    def test_search_fallback_prefers_topic_and_official_audio_over_remix_or_live(self):
        from render import studio_audio

        audio_dir = self.root / "audio"
        audio_dir.mkdir()
        song = {
            "title": "Go Go",
            "_raw_title": "BTS - Go Go (Halloween ver.)",
            "artist": "BTS",
            "url": "https://www.youtube.com/watch?v=Fl54gG0B8I0",
        }
        fake_entries = [
            {
                "id": "live1111111",
                "title": "BTS - Go Go (Live at Wembley Stadium)",
                "uploader": "SomeChannel",
                "description": "Live concert",
                "duration": 235,
            },
            {
                "id": "remix222222",
                "title": "BTS - Go Go (Sped Up Remix Audio)",
                "uploader": "RemixHub",
                "description": "",
                "duration": 190,
            },
            {
                "id": "topic333333",
                "title": "Go Go",
                "uploader": "BTS - Topic",
                "channel": "BTS - Topic",
                "description": "Provided to YouTube by BIGHIT MUSIC\n\nGo Go · BTS",
                "duration": 235,
            },
        ]
        stdout = "\n".join(json.dumps(e) for e in fake_entries)
        ok_proc = subprocess.CompletedProcess([], 0, stdout, "")

        with mock.patch.object(ytdlp_throttle, "run_with_fallback", return_value=(ok_proc, None)):
            url = studio_audio.resolve_studio_audio_url(song, offline=False, cache_dir=audio_dir)

        self.assertEqual(url, "https://www.youtube.com/watch?v=topic333333")
        # Subsequent offline lookup reuses the saved map once studio audio is cached.
        (audio_dir / "studio_topic333333.m4a").write_bytes(b"cached-audio")
        offline_url = studio_audio.resolve_studio_audio_url(song, offline=True, cache_dir=audio_dir)
        self.assertEqual(offline_url, "https://www.youtube.com/watch?v=topic333333")

    def test_cache_cleanup_cleans_studio_intermediates_and_preserves_protected_audio(self):
        clips_dir = self.root / "clips"
        raw_dir = clips_dir / "raw"
        audio_dir = clips_dir / "audio"
        run_dir = clips_dir / "kpop_alltime"
        data_dir = self.root / "data"
        charts_dir = data_dir / "charts"
        for d in (raw_dir, audio_dir, run_dir, charts_dir):
            d.mkdir(parents=True)

        # Protected audio assets that must NEVER be deleted.
        zero_bg = audio_dir / "zero_release_bg.m4a"
        zero_meta = audio_dir / "zero_release_bg.m4a.meta.json"
        rose_bg = audio_dir / "rose_gone_inst.m4a"
        rose_meta = audio_dir / "rose_gone_inst.m4a.meta.json"
        studio_cached = audio_dir / "studio_UhxW9Njqqu0.m4a"
        studio_map = audio_dir / "studio_map_Fl54gG0B8I0.json"

        # Temporary studio audio staging/render intermediates that MUST be cleaned.
        audio_tmp = audio_dir / ".studio_UhxW9Njqqu0.m4a.1234.tmp.m4a"
        audio_part = audio_dir / "studio_AX3Bsiq-13k.m4a.part"
        run_studio_raw = run_dir / "studio_raw_rank120.mp4"
        run_studio_intro = run_dir / "studio_intro_raw_rank1.mp4"
        final_mp4 = run_dir / "final_compilation.mp4"

        for p in (
            zero_bg, zero_meta, rose_bg, rose_meta, studio_cached, studio_map,
            audio_tmp, audio_part, run_studio_raw, run_studio_intro, final_mp4,
        ):
            p.write_bytes(b"data")

        plan = cache_cleanup.plan_cleanup(
            clips_dir=clips_dir,
            raw_cache_dir=raw_dir,
            data_dir=data_dir,
            charts_dir=charts_dir,
            songs_csv=data_dir / "songs.csv",
            temp_dirs=[],
            staging_grace_seconds=0.0,
        )
        scheduled = {item.path for item in plan.deletion_items}

        self.assertIn(audio_tmp, scheduled)
        self.assertIn(audio_part, scheduled)
        self.assertIn(run_studio_raw, scheduled)
        self.assertIn(run_studio_intro, scheduled)

        for protected in (zero_bg, zero_meta, rose_bg, rose_meta, studio_cached, studio_map, final_mp4):
            self.assertNotIn(protected, scheduled)

    @unittest.skipUnless(_HAS_FFMPEG, "ffmpeg is required for pipeline studio pairing test")
    def test_pipeline_pairs_cached_studio_audio_offline_and_cleans_intermediate(self):
        sr = 16000
        clips_dir = self.root / "clips"
        raw_dir = clips_dir / "raw"
        audio_dir = clips_dir / "audio"
        raw_dir.mkdir(parents=True)
        audio_dir.mkdir(parents=True)

        master = _synthesize_structured_track(duration_s=30.0, sample_rate=sr, seed=11)
        corrupted = _simulate_room_reverb_and_noise(master[int(5.0 * sr) : int(20.0 * sr)], sample_rate=sr, seed=22)

        vid = "dance000001"
        studio_id = "stud0000001"
        raw_clip = _encode_mp4_from_float(corrupted, raw_dir / f"{vid}_64p.mp4", sample_rate=sr)
        _encode_m4a_from_float(master, audio_dir / f"studio_{studio_id}.m4a", sample_rate=sr)
        self.addCleanup(encoding._forget_duration, str(raw_clip))

        with mock.patch.object(encoding, "RAW_CACHE_DIR", str(raw_dir)):
            encoding.write_raw_window(str(raw_clip), "5.00", "20.00")

        csv_path = self.root / "songs.csv"
        fieldnames = [
            *chart_state.FIELDNAMES,
            "audio_url",
        ]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow({
                "rank": "1",
                "title": "BLACKPINK - Forever Young (MOVING VER.)",
                "artist": "BLACKPINK",
                "url": f"https://www.youtube.com/watch?v={vid}",
                "peak": "1",
                "is_new_entry": "false",
                "start": "5.00",
                "end": "20.00",
                "years_on_chart": "5",
                "release_date": "2018.06.15",
                "last_views": "1000000",
                "last_rank": "1",
                "views_baseline": "",
                "views_baseline_at": "",
                "audio_url": f"https://www.youtube.com/watch?v={studio_id}",
            })

        concat_pieces = []

        def fake_encode(style, clip_path, **kwargs):
            seg = Path(kwargs["clips_dir"]) / f"seg_{kwargs['rank']}.mp4"
            seg.write_bytes(b"seg")
            return str(seg)

        def fake_concat(pieces, output_path, **kwargs):
            concat_pieces.extend(pieces)
            Path(output_path).write_bytes(b"final-compilation")

        from render import studio_audio

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(encoding, "RAW_CACHE_DIR", str(raw_dir)))
            stack.enter_context(mock.patch.object(pipeline, "CLIPS_DIR", str(clips_dir)))
            stack.enter_context(mock.patch.object(studio_audio, "AUDIO_CACHE_DIR", audio_dir))
            stack.enter_context(mock.patch.object(pipeline, "_select_backend", return_value=(lambda urls: {}, lambda *a, **k: [])))
            stack.enter_context(mock.patch.object(pipeline, "load_style", return_value={
                "canvas": {"width": 1920, "height": 1080, "fps": 30},
                "transition": {"duration": 1.0},
            }))
            stack.enter_context(mock.patch.object(pipeline, "detect_hw_encoder", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "ensure_raw_quality", side_effect=lambda r, u, s, e, p, **kw: p))
            stack.enter_context(mock.patch.object(pipeline, "encode_song", side_effect=fake_encode))
            stack.enter_context(mock.patch.object(pipeline, "concatenate_clips", side_effect=fake_concat))
            stack.enter_context(mock.patch.object(pipeline, "save_run_state"))
            stack.enter_context(mock.patch.object(pipeline, "_clip_failure_reason", return_value=None))
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.run_pipeline(
                    csv_file=str(csv_path),
                    offline=True,
                    download_workers=1,
                    encode_workers=1,
                    bookends=False,
                )

        self.assertEqual(len(concat_pieces), 1)
        paired_path = Path(concat_pieces[0].raw_clip)
        self.assertEqual(paired_path.name, "studio_raw_rank1.mp4")
        # Intermediate studio_raw_rank1.mp4 is cleaned up once final_compilation.mp4 succeeds.
        self.assertFalse(paired_path.exists())
        # Raw visual cache and studio audio cache remain intact.
        self.assertTrue(raw_clip.is_file())
        self.assertTrue((audio_dir / f"studio_{studio_id}.m4a").is_file())


if __name__ == "__main__":
    unittest.main()
