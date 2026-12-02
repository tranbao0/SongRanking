"""
End-to-end checks for continuous compilation audio across joins.

Runs encode_song, encode_transition, and concatenate_clips through ffmpeg on
short synthetic clips with mixed frame rates and sample rates, then decodes
the final audio to verify there are no level dropouts at joins, that audio
length matches video frames, and that non-zero raw audio start times stay
aligned to container time 0.
"""

import copy
import math
import os
import shutil
import struct
import subprocess
import tempfile
import unittest
import wave

from . import context  # noqa: F401  (puts src/ on sys.path)

from render import encoding
from render.overlay import load_style


_HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _count_video_frames(path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
         "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", path],
        capture_output=True, text=True, check=True,
    )
    return int(result.stdout.strip().splitlines()[0])


def _audio_stream_count(path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a",
         "-show_entries", "stream=index", "-of", "csv=p=0", path],
        capture_output=True, text=True, check=True,
    )
    return len([line for line in result.stdout.splitlines() if line.strip()])


def _decode_mono_pcm(mp4_path, wav_path):
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", mp4_path,
         "-vn", "-ac", "1", "-c:a", "pcm_s16le", wav_path],
        check=True,
    )
    with wave.open(wav_path) as w:
        sr = w.getframerate()
        nsamp = w.getnframes()
        samples = struct.unpack(f"<{nsamp}h", w.readframes(nsamp))
    return sr, samples


def _find_level_dips(samples, sample_rate):
    win = sample_rate // 1000
    rms = [
        math.sqrt(sum(v * v for v in samples[k:k + win]) / win)
        for k in range(0, len(samples) - win, win)
    ]
    median = sorted(rms)[len(rms) // 2]
    # Ignore the first and last 50 ms of the film (final encoder edges).
    return [
        (k, r, median)
        for k, r in enumerate(rms)
        if 50 <= k < len(rms) - 50 and r < 0.35 * median
    ]


@unittest.skipUnless(_HAS_FFMPEG, "ffmpeg and ffprobe are required for audio seam tests")
class ContinuousAudioSeamTest(unittest.TestCase):
    CW = 320
    CH = 180
    FPS = 30

    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.work = cls._tmpdir.name
        cls.style = copy.deepcopy(load_style())
        cls.style["canvas"] = {"width": cls.CW, "height": cls.CH, "fps": cls.FPS}
        cls.trans_dur = cls.style["transition"]["duration"]

        # Three raw clips with mixed source frame rates and audio sample rates.
        specs = [
            ("a", "24000/1001", 44100, 330),
            ("b", "25", 48000, 440),
            ("c", "30", 44100, 550),
        ]
        cls.raws = []
        for name, fps, sr, seed in specs:
            raw_path = os.path.join(cls.work, f"raw_{name}.mp4")
            subprocess.run([
                "ffmpeg", "-v", "error", "-y",
                "-f", "lavfi", "-i", f"testsrc2=size={cls.CW}x{cls.CH}:rate={fps}:duration=4",
                "-f", "lavfi", "-i", f"anoisesrc=color=white:amplitude=0.3:seed={seed}:sample_rate={sr}:duration=4",
                "-af", "aformat=channel_layouts=stereo",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k", "-shortest", raw_path,
            ], check=True)
            cls.raws.append(raw_path)

        n = len(cls.raws)
        cls.segs = []
        cls.trims = []
        for i, raw in enumerate(cls.raws):
            head_trim = 0.0 if i == 0 else cls.trans_dur
            tail_trim = 0.0 if i == n - 1 else cls.trans_dur
            cls.trims.append((head_trim, tail_trim))
            seg = encoding.encode_song(
                cls.style, raw, rank=n - i, title=f"song{i}", artist="artist",
                peak=1, entry_type="", views=1, release_date="2020.01.01",
                months_on_chart=1, codec=None,
                head_trim=head_trim, tail_trim=tail_trim, clips_dir=cls.work,
            )
            cls.segs.append(seg)

        cls.transitions = []
        for i in range(n - 1):
            tp = os.path.join(cls.work, f"trans_{i}.mp4")
            encoding.encode_transition(
                cls.raws[i], cls.raws[i + 1], cls.CW, cls.CH, cls.FPS, tp,
                codec=None, video_transition="fade", duration=cls.trans_dur,
            )
            cls.transitions.append(tp)

    @classmethod
    def tearDownClass(cls):
        for path in getattr(cls, "raws", []):
            encoding._forget_duration(path)
        cls._tmpdir.cleanup()

    def _assert_clean_compilation(self, final_path, label):
        frames = _count_video_frames(final_path)
        sr, samples = _decode_mono_pcm(final_path, f"{final_path}.wav")
        spf = sr // self.FPS
        expected = frames * spf
        self.assertGreaterEqual(
            len(samples), expected,
            f"{label}: decoded samples ({len(samples)}) shorter than video ({expected})",
        )
        self.assertLessEqual(
            len(samples), expected + 2048,
            f"{label}: decoded samples ({len(samples)}) exceed video ({expected}) by more than 2048",
        )
        dips = _find_level_dips(samples, sr)
        self.assertEqual(dips, [], f"{label}: level dips found: {dips[:5]}")

    def test_piece_files_carry_video_only(self):
        for piece in (*self.segs, *self.transitions):
            self.assertEqual(_audio_stream_count(piece), 0, f"expected video-only piece: {piece}")

    def test_compilation_with_transitions_has_no_audio_seams(self):
        songs = [
            encoding.SongPiece(
                video_path=self.segs[i],
                raw_clip=self.raws[i],
                head_trim=self.trims[i][0],
                tail_trim=self.trims[i][1],
                transition_after=self.transitions[i] if i < len(self.transitions) else None,
            )
            for i in range(len(self.raws))
        ]
        final = os.path.join(self.work, "final_transitions.mp4")
        encoding.concatenate_clips(songs, output_path=final, codec=None, cw=self.CW, ch=self.CH, fps=self.FPS)
        self._assert_clean_compilation(final, "with_transitions")

    def test_compilation_with_missing_transition_has_no_audio_seams(self):
        songs = [
            encoding.SongPiece(
                video_path=self.segs[i],
                raw_clip=self.raws[i],
                head_trim=self.trims[i][0],
                tail_trim=self.trims[i][1],
                transition_after=self.transitions[i] if i == 1 else None,
            )
            for i in range(len(self.raws))
        ]
        final = os.path.join(self.work, "final_hard_cut.mp4")
        encoding.concatenate_clips(songs, output_path=final, codec=None, cw=self.CW, ch=self.CH, fps=self.FPS)
        self._assert_clean_compilation(final, "hard_cut")

    def test_nonzero_raw_audio_start_time_stays_aligned_to_container_zero(self):
        # Raw clip whose audio stream starts at +0.25s with a 1 kHz burst at
        # source 0.50s..1.00s (container time 0.75s..1.25s).
        base_wav = os.path.join(self.work, "burst.wav")
        raw_offset = os.path.join(self.work, "raw_offset.mp4")
        subprocess.run([
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "sine=frequency=1000:sample_rate=44100:duration=4",
            "-af", "aformat=channel_layouts=stereo,volume='between(t,0.5,1.0)':eval=frame",
            "-c:a", "pcm_s16le", base_wav,
        ], check=True)
        subprocess.run([
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", f"testsrc2=size={self.CW}x{self.CH}:rate=30:duration=4",
            "-itsoffset", "0.25", "-i", base_wav,
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", raw_offset,
        ], check=True)
        self.addCleanup(encoding._forget_duration, raw_offset)

        seg = encoding.encode_song(
            self.style, raw_offset, rank=99, title="offset", artist="artist",
            peak=1, entry_type="", views=1, release_date="2020.01.01",
            months_on_chart=1, codec=None, head_trim=0.0, tail_trim=0.0, clips_dir=self.work,
        )
        final = os.path.join(self.work, "final_offset.mp4")
        encoding.concatenate_clips(
            [encoding.SongPiece(seg, raw_offset, 0.0, 0.0)],
            output_path=final, codec=None, cw=self.CW, ch=self.CH, fps=self.FPS,
        )
        sr, samples = _decode_mono_pcm(final, f"{final}.wav")
        loud = [idx for idx, val in enumerate(samples) if abs(val) > 1000]
        self.assertTrue(loud, "expected 1 kHz burst in assembled audio")
        burst_start_s = loud[0] / sr
        self.assertGreater(burst_start_s, 0.70, f"audio started too early ({burst_start_s:.4f}s)")
        self.assertLess(burst_start_s, 0.82, f"audio started too late ({burst_start_s:.4f}s)")

    def test_non_integer_trim_window_caps_output_at_exact_rounded_frames(self):
        # 20.02s at 24000/1001 fps with 0.37/1.13 trims yields 555.63 frames at
        # 30 fps (rounded to 556); uncapped fps conversion emits 557.
        raw = os.path.join(self.work, "raw_2002.mp4")
        subprocess.run([
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", f"color=c=black:s={self.CW}x{self.CH}:r=24000/1001:d=20.02",
            "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo:d=20.02",
            "-shortest",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", raw,
        ], check=True)
        self.addCleanup(encoding._forget_duration, raw)

        head_trim, tail_trim = 0.37, 1.13
        full_dur = encoding._cached_duration(raw)
        expected_frames = round((full_dur - head_trim - tail_trim) * self.FPS)
        seg = encoding.encode_song(
            self.style, raw, rank=77, title="nonint", artist="artist",
            peak=1, entry_type="", views=1, release_date="2020.01.01",
            months_on_chart=1, codec=None, head_trim=head_trim, tail_trim=tail_trim,
            clips_dir=self.work,
        )
        probe = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                "-show_entries", "stream=nb_read_packets", "-of", "default=nw=1:nk=1", seg,
            ],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(int(probe.stdout.strip()), expected_frames)


if __name__ == "__main__":
    unittest.main()
