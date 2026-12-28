"""
End-to-end checks for continuous compilation audio across joins.

Runs encode_song, encode_transition, and concatenate_clips through ffmpeg on
short synthetic clips with mixed frame rates and sample rates, then decodes
the final audio to verify there are no level dropouts at joins, that audio
length matches video frames, and that non-zero raw audio start times stay
aligned to container time 0.
"""

import contextlib
import copy
import csv
import io
import math
import os
import shutil
import struct
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

from PIL import Image, ImageChops

from . import context  # noqa: F401  (puts src/ on sys.path)

from render import encoding, pipeline
from render.overlay import load_style
from shared import config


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


def _frame_luma(mp4_path, frame_idx, out_png):
    subprocess.run([
        "ffmpeg", "-v", "error", "-y", "-i", mp4_path,
        "-vf", f"select=eq(n\\,{frame_idx})", "-vsync", "0", "-frames:v", "1", out_png,
    ], check=True)
    luma_bytes = Image.open(out_png).convert("L").tobytes()
    return sum(luma_bytes) / len(luma_bytes)


def _scaled_shorts_style():
    style = copy.deepcopy(load_style(config.TEMPLATES_DIR / "style_shorts.json"))
    style["canvas"] = {"width": 270, "height": 480, "fps": 30}
    for section, keys in (
        ("video_frame", ("y", "height")),
        ("header", ("y", "height", "spine_x", "spine_width", "margin_left", "margin_right")),
        ("bar", ("y", "solid_height", "fade_height", "spine_x", "spine_width", "margin_left", "right_safe_pad")),
    ):
        for k in keys:
            val = style[section][k]
            style[section][k] = 0 if val == 0 else max(2, int(val * 0.25))
    style["video_frame"]["blur_sigma"] = 6
    style["header"].update(fontsize=12, date_fontsize=11, counter_fontsize=10)
    style["title"].update(fontsize=14, min_fontsize=10, artist_fontsize=11, artist_min_fontsize=9)
    style["meta"]["fontsize"] = 10
    return style


def _frame_rgb(mp4_path, frame_idx, out_png):
    subprocess.run([
        "ffmpeg", "-v", "error", "-y", "-i", mp4_path,
        "-vf", f"select=eq(n\\,{frame_idx})", "-vsync", "0", "-frames:v", "1", out_png,
    ], check=True)
    return Image.open(out_png).convert("RGB")


def _scaled_ranked_shorts_style():
    style = copy.deepcopy(load_style(config.TEMPLATES_DIR / "style_shorts_ranked.json"))
    style["canvas"] = {"width": 270, "height": 480, "fps": 30}
    for section, keys in (
        ("video_frame", ("y", "height")),
        ("header", ("y", "height", "spine_x", "spine_width", "margin_left", "margin_right")),
        ("bar", ("y", "solid_height", "fade_height", "spine_x", "spine_width", "margin_left", "right_safe_pad")),
    ):
        for k in keys:
            val = style[section][k]
            style[section][k] = 0 if val == 0 else max(2, int(val * 0.25))
    style["video_frame"]["blur_sigma"] = 6
    style["header"].update(fontsize=12, min_fontsize=8, date_fontsize=11, counter_fontsize=10)
    style["rank"]["fontsize"] = 18
    style["title"].update(fontsize=12, min_fontsize=8, artist_fontsize=9, artist_min_fontsize=7)
    style["views"].update(fontsize=9, min_fontsize=7)
    return style


class _OfflineRenderMixin:
    def _run_offline_render(self, style, song_count, clip_dur, *, bookends=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        raw_dir, clips_dir = root / "raw", root / "clips"
        raw_dir.mkdir()
        clips_dir.mkdir()
        csv_path = root / "fade_test.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["rank", "title", "artist", "url", "start", "end", "last_views", "release_date"])
            for idx in range(song_count):
                vid = f"fadevid000{idx + 1}"
                raw_path = raw_dir / f"{vid}_360p.mp4"
                subprocess.run([
                    "ffmpeg", "-v", "error", "-y",
                    "-f", "lavfi", "-i", f"color=c=0xd8e4f0:s=320x180:r=30:d={clip_dur}",
                    "-f", "lavfi", "-i", f"anoisesrc=color=white:amplitude=0.3:seed={10 + idx}:sample_rate=44100:duration={clip_dur}",
                    "-af", "aformat=channel_layouts=stereo",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "128k", "-shortest", str(raw_path),
                ], check=True)
                self.addCleanup(encoding._forget_duration, str(raw_path))
                with mock.patch.object(encoding, "RAW_CACHE_DIR", str(raw_dir)):
                    encoding.write_raw_window(str(raw_path), "0.00", f"{clip_dur:.2f}")
                writer.writerow([
                    idx + 1, f"Song {idx + 1}", f"Artist {idx + 1}",
                    f"https://www.youtube.com/watch?v={vid}", "0.00", f"{clip_dur:.2f}",
                    100_000 * (song_count - idx), "2026.12.05",
                ])

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(encoding, "RAW_CACHE_DIR", str(raw_dir)))
            stack.enter_context(mock.patch.object(pipeline, "CLIPS_DIR", str(clips_dir)))
            stack.enter_context(mock.patch.object(pipeline, "_select_backend", return_value=(lambda urls: {}, lambda *a, **k: [])))
            stack.enter_context(mock.patch.object(pipeline, "load_style", return_value=style))
            stack.enter_context(mock.patch.object(pipeline, "detect_render_backend", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "ensure_raw_quality", side_effect=lambda r, u, s, e, p, **kw: p))
            stack.enter_context(mock.patch.object(pipeline, "_clip_failure_reason", return_value=None))
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.run_pipeline(
                    csv_file=str(csv_path), offline=True, clip_duration=clip_dur,
                    bookends=bookends, download_workers=1, encode_workers=1,
                )
        return root, str(clips_dir / "fade_test" / "final_compilation.mp4")


@unittest.skipUnless(_HAS_FFMPEG, "ffmpeg and ffprobe are required for fade E2E tests")
class StartEndFadeE2ETest(_OfflineRenderMixin, unittest.TestCase):
    def _assert_smooth_edges(self, root, final_mp4, expected_frames):
        frames = _count_video_frames(final_mp4)
        self.assertEqual(frames, expected_frames)
        first_luma = _frame_luma(final_mp4, 0, str(root / "first.png"))
        mid_luma = _frame_luma(final_mp4, frames // 2, str(root / "mid.png"))
        last_luma = _frame_luma(final_mp4, frames - 1, str(root / "last.png"))
        self.assertLess(first_luma, 5.0, f"first frame not near black: luma={first_luma:.2f}")
        self.assertLess(last_luma, 5.0, f"last frame not near black: luma={last_luma:.2f}")
        self.assertGreater(mid_luma, 45.0, f"mid frame unexpectedly dark: luma={mid_luma:.2f}")

        sr, samples = _decode_mono_pcm(final_mp4, str(root / "decoded.wav"))
        w50 = int(0.050 * sr)
        rms = lambda sl: math.sqrt(sum(v * v for v in sl) / max(1, len(sl)))
        start_rms = rms(samples[:w50])
        mid_rms = rms(samples[len(samples) // 2 - w50 : len(samples) // 2 + w50])
        end_rms = rms(samples[-w50:])
        self.assertGreater(mid_rms, 2000.0)
        self.assertLess(start_rms, 0.20 * mid_rms)
        self.assertLess(end_rms, 0.20 * mid_rms)
        self.assertEqual(_find_level_dips(samples[int(0.6 * sr) : -int(0.85 * sr)], sr), [])

    def test_one_song_short_fades_video_and_audio_at_both_ends(self):
        root, final_mp4 = self._run_offline_render(_scaled_shorts_style(), song_count=1, clip_dur=4.0)
        self._assert_smooth_edges(root, final_mp4, expected_frames=120)

    def test_two_song_short_fades_video_and_audio_at_both_ends(self):
        style = _scaled_shorts_style()
        root, final_mp4 = self._run_offline_render(style, song_count=2, clip_dur=4.0)
        self._assert_smooth_edges(root, final_mp4, expected_frames=round((8.0 - style["transition"]["duration"]) * 30))

    def test_no_bookends_landscape_fades_video_and_audio_at_both_ends(self):
        style = copy.deepcopy(load_style())
        style["canvas"] = {"width": 320, "height": 180, "fps": 30}
        root, final_mp4 = self._run_offline_render(style, song_count=1, clip_dur=5.0, bookends=False)
        self._assert_smooth_edges(root, final_mp4, expected_frames=150)


@unittest.skipUnless(_HAS_FFMPEG, "ffmpeg and ffprobe are required for fade E2E tests")
class RankedShortsHardEdgesE2ETest(_OfflineRenderMixin, unittest.TestCase):
    """Ranked Shorts open bright on Clip 1 with header and bar showing, and cut hard at the end."""

    def test_two_song_ranked_short_opens_and_ends_on_bright_full_frames(self):
        style = _scaled_ranked_shorts_style()
        self.assertFalse(style["cold_open"]["intro"])
        root, final_mp4 = self._run_offline_render(style, song_count=2, clip_dur=4.0)
        frames = _count_video_frames(final_mp4)
        # No lead-in: two 4.0 s clips joined by one crossfade.
        self.assertEqual(frames, round((8.0 - style["transition"]["duration"]) * 30))

        first = _frame_rgb(final_mp4, 0, str(root / "first.png"))
        # Frame 45 (1.5 s) sits in Clip 1's static bar hold, past any entrance.
        hold = _frame_rgb(final_mp4, 45, str(root / "hold.png"))
        last = _frame_rgb(final_mp4, frames - 1, str(root / "last.png"))
        lum = lambda im: sum(im.convert("L").tobytes()) / (im.width * im.height)
        self.assertGreater(lum(hold), 45.0)
        self.assertGreater(lum(first), 0.97 * lum(hold), f"frame 0 is darker than the hold: {lum(first):.2f}")
        self.assertGreater(lum(last), 0.85 * lum(hold), f"last frame faded: {lum(last):.2f}")
        # Frame 0 already shows the header, crisp picture, and lower-third bar of the hold.
        diff = ImageChops.difference(first.convert("L"), hold.convert("L"))
        mean_diff = sum(diff.tobytes()) / (diff.width * diff.height)
        self.assertLess(mean_diff, 1.5, f"frame 0 differs from the bar hold: {mean_diff:.2f}")
        bar_y, bar_h = style["bar"]["y"], style["bar"]["solid_height"]
        bar_box = (0, bar_y, first.width, bar_y + bar_h)
        bar_diff = diff.crop(bar_box)
        self.assertLess(sum(bar_diff.tobytes()) / (bar_diff.width * bar_diff.height), 1.5)

        # The closing clip holds its bar to the last frame, so the loop seam back to
        # frame 0 never shows a bare picture. Frame `frames - 45` is in its hold.
        mean_bar_diff = lambda a, b: (
            lambda d: sum(d.tobytes()) / (d.width * d.height)
        )(ImageChops.difference(a.convert("L"), b.convert("L")).crop(bar_box))
        last_hold = _frame_rgb(final_mp4, frames - 45, str(root / "last_hold.png"))
        self.assertLess(mean_bar_diff(last, last_hold), 1.5, "the last frame lost its bar")
        # Clip 1's exit still runs: by its last frame before the crossfade the bar is gone.
        clip1_end = round(4.0 * 30) - round(style["transition"]["duration"] * 30) - 1
        clip1_bare = _frame_rgb(final_mp4, clip1_end, str(root / "clip1_end.png"))
        self.assertGreater(mean_bar_diff(clip1_bare, hold), 5.0, "Clip 1 kept its bar into the crossfade")

        sr, samples = _decode_mono_pcm(final_mp4, str(root / "decoded.wav"))
        w50 = int(0.050 * sr)
        fade_out_w = int(style["cold_open"]["audio_fade_out"] * sr)
        rms = lambda sl: math.sqrt(sum(v * v for v in sl) / max(1, len(sl)))
        mid_rms = rms(samples[len(samples) // 2 - w50 : len(samples) // 2 + w50])
        self.assertGreater(mid_rms, 2000.0)
        # A 0.05 s click guard at the start, full level right after it, and full
        # level right before the configured audio_fade_out tail.
        self.assertGreater(rms(samples[:w50]), 0.30 * mid_rms)
        self.assertGreater(rms(samples[w50 : 2 * w50]), 0.80 * mid_rms)
        self.assertGreater(rms(samples[-fade_out_w - w50 : -fade_out_w]), 0.80 * mid_rms)
        self.assertLess(rms(samples[-w50:]), 0.30 * mid_rms)
        self.assertLess(rms(samples[-int(0.005 * sr):]), 0.50 * mid_rms)


if __name__ == "__main__":
    unittest.main()
