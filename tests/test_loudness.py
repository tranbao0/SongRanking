"""
Per-clip loudness leveling in the final audio mix.

Builds synthetic raw clips (a loud tone, a quiet tone, a quiet tone with
full-scale bursts, and silence), assembles them with concatenate_clips
through real ffmpeg, and checks each song's window of the finished file
against the EBU R128 target and the true-peak ceiling.
"""

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from . import context  # noqa: F401  (puts src/ on sys.path)

from render import encoding, loudness


_HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
_FPS = 30
_SR = 48000
_CLIP_S = 6.0


def _ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True, capture_output=True)


def _tone_clip(path, expr, seconds=_CLIP_S):
    _ffmpeg(
        "-f", "lavfi", "-i", f"aevalsrc={expr}|{expr}:s={_SR}:d={seconds}",
        "-c:a", "aac", "-b:a", "192k", path,
    )


def _video_piece(path, frames):
    _ffmpeg(
        "-f", "lavfi", "-i", f"color=c=gray:s=64x36:r={_FPS}",
        "-frames:v", str(frames), "-c:v", "libx264", "-pix_fmt", "yuv420p", path,
    )


def _r128(path, start=None, end=None):
    """Integrated loudness (LUFS) and true peak (dBTP) of `path`, or of [start, end) seconds."""
    chain = "ebur128=peak=true:framelog=quiet"
    if start is not None:
        chain = f"atrim={start}:{end},asetpts=PTS-STARTPTS,{chain}"
    err = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-vn", "-af", chain, "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    ).stderr
    summary = err[err.rindex("Summary:"):]
    integrated = float(re.search(r"I:\s*(-?[\d.]+) LUFS", summary).group(1))
    peak = re.search(r"Peak:\s*(-?[\d.]+|-inf) dBFS", summary).group(1)
    return integrated, float(peak)


@unittest.skipUnless(_HAS_FFMPEG, "ffmpeg/ffprobe not available")
class ConcatenateLevelsClipsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = tempfile.mkdtemp(prefix="loudness_test_")
        cls.loud = os.path.join(cls.work, "loud.m4a")
        cls.quiet = os.path.join(cls.work, "quiet.m4a")
        cls.spiky = os.path.join(cls.work, "spiky.m4a")
        cls.silent = os.path.join(cls.work, "silent.m4a")
        # About -0.5 LUFS: hotter than any master, true peak near 0 dBFS.
        _tone_clip(cls.loud, "0.95*sin(2*PI*997*t)")
        # About -31 LUFS.
        _tone_clip(cls.quiet, "0.03*sin(2*PI*440*t)")
        # About -26 LUFS with 1 ms bursts at -6 dBFS every second: plain gain to
        # -14 LUFS would push the bursts about 7 dB over the ceiling.
        _tone_clip(cls.spiky, "0.05*sin(2*PI*440*t)+if(lt(mod(t\\,1)\\,0.001)\\,0.5*sin(2*PI*1000*t)\\,0)")
        _tone_clip(cls.silent, "0")
        cls.seg_frames = int(_CLIP_S * _FPS)
        cls.seg = os.path.join(cls.work, "seg.mp4")
        _video_piece(cls.seg, cls.seg_frames)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.work, ignore_errors=True)

    def _assemble(self, raws, name):
        songs = [encoding.SongPiece(self.seg, raw, 0.0, 0.0) for raw in raws]
        out = os.path.join(self.work, name)
        encoding.concatenate_clips(songs, output_path=out, cw=64, ch=36, fps=_FPS)
        return out

    def _assert_on_target(self, integrated, peak, label):
        self.assertAlmostEqual(integrated, loudness.TARGET_LUFS, delta=1.0, msg=f"{label}: {integrated} LUFS")
        self.assertLessEqual(peak, loudness.TRUE_PEAK_DBTP, f"{label}: {peak} dBTP")

    def test_loud_bursty_and_quiet_clips_end_at_the_target(self):
        out = self._assemble([self.loud, self.spiky, self.quiet], "loud_spiky_quiet.mp4")
        for index, label in enumerate(("loud", "spiky", "quiet")):
            start = index * _CLIP_S
            # Skip the 5 ms crossfade at the join.
            integrated, peak = _r128(out, start + 0.1, start + _CLIP_S - 0.1)
            self.assertAlmostEqual(integrated, loudness.TARGET_LUFS, delta=1.0, msg=f"{label}: {integrated} LUFS")
            # The final AAC encode can lift a limited peak past the ceiling;
            # the next test checks the limiter on the mix before encoding.
            if label != "spiky":
                self.assertLessEqual(peak, loudness.TRUE_PEAK_DBTP, f"{label}: {peak} dBTP")

    def test_limiter_holds_the_true_peak_ceiling_in_the_mix(self):
        song = encoding.SongPiece(self.seg, self.spiky, 0.0, 0.0)
        plan = encoding._compute_audio_slice_plan([song], [self.seg_frames], [0], _FPS)
        chain = encoding._audio_slice_chain([song], plan, 0)
        filters = loudness.leveling_filters(loudness.measure(self.spiky, chain))
        self.assertIn("alimiter", ",".join(filters))
        mix = os.path.join(self.work, "spiky_mix.wav")
        _ffmpeg("-i", self.spiky, "-af", ",".join([chain, *filters]), "-c:a", "pcm_f32le", mix)
        integrated, peak = _r128(mix)
        self._assert_on_target(integrated, peak, "spiky mix")

    def test_silent_clip_gets_no_gain(self):
        self.assertEqual(loudness.leveling_filters(loudness.measure(self.silent, "anull")), [])
        out = self._assemble([self.silent], "silent.mp4")
        integrated, _ = _r128(out)
        self.assertLessEqual(integrated, -70.0)

    def test_measurement_runs_once_per_clip_window(self):
        loudness._measured.clear()
        real_run = subprocess.run
        with mock.patch.object(loudness.subprocess, "run", side_effect=real_run) as run:
            first = loudness.measure(self.loud, "atrim=0:3")
            second = loudness.measure(self.loud, "atrim=0:3")
            loudness.measure(self.loud, "atrim=3:6")
        self.assertEqual(first, second)
        self.assertEqual(run.call_count, 2)


class LevelingFiltersTest(unittest.TestCase):
    def test_plain_gain_when_the_peak_stays_under_the_ceiling(self):
        self.assertEqual(
            loudness.leveling_filters(loudness.Loudness(integrated=-6.5, true_peak=1.5)),
            ["volume=-7.50dB"],
        )

    def test_limiter_only_when_the_gain_pushes_the_peak_over_the_ceiling(self):
        chain = loudness.leveling_filters(loudness.Loudness(integrated=-20.0, true_peak=-3.0))
        self.assertEqual(chain[0], "volume=6.00dB")
        self.assertIn("alimiter=", chain[2])
        self.assertIn("level=false", chain[2])
        self.assertIn("latency=true", chain[2])
        self.assertEqual(chain[1], "aresample=192000")
        self.assertTrue(chain[-1].startswith("aresample=48000"))

    def test_unmeasured_or_silent_clip_keeps_its_level(self):
        self.assertEqual(loudness.leveling_filters(None), [])
        self.assertEqual(loudness.leveling_filters(loudness.Loudness(integrated=-70.0, true_peak=-200.0)), [])

    def test_missing_file_measures_as_none(self):
        self.assertIsNone(loudness.measure("/no/such/raw.mp4", "anull"))


class SliceGraphLevelingTest(unittest.TestCase):
    def _songs(self, outro_level=True):
        return [
            encoding.SongPiece("seg0.mp4", "raw0.mp4", 0.0, 0.6, transition_after="t01.mp4"),
            encoding.SongPiece("seg1.mp4", "outro.mp4", 0.6, 0.0, level_audio=outro_level),
        ]

    def test_gain_sits_before_the_fades(self):
        songs = self._songs()
        plan = encoding._compute_audio_slice_plan(songs, [162, 144], [18, 0], 30)
        graph = ";\n".join(encoding._build_audio_slice_filters(
            songs, plan, 0, 2, 0, 0.5, fade_out_duration=0.75,
            levels=[["volume=-7.50dB"], []],
        ))
        self.assertIn("asetpts=PTS-STARTPTS,volume=-7.50dB,afade=t=in:", graph)
        self.assertEqual(graph.count("volume="), 1)

    def test_concatenate_skips_pieces_that_opt_out(self):
        songs = self._songs(outro_level=False)
        measured = []

        def fake_measure(path, decode_chain):
            measured.append(path)
            return loudness.Loudness(integrated=-8.0, true_peak=0.0)

        scripts = []

        def run_ffmpeg(build_cmd, codec, args, label):
            cmd = build_cmd(codec, *args)
            with open(cmd[cmd.index("-filter_complex_script") + 1], encoding="utf-8") as handle:
                scripts.append(handle.read())
            if cmd[-1].endswith(".wav"):
                open(cmd[-1], "wb").close()

        with tempfile.TemporaryDirectory() as tmpdir, \
             mock.patch.object(loudness, "measure", side_effect=fake_measure), \
             mock.patch.object(encoding, "_probe_frame_count", return_value=90), \
             mock.patch.object(encoding, "_run_ffmpeg", side_effect=run_ffmpeg):
            encoding.concatenate_clips(songs, output_path=f"{tmpdir}/final.mp4", cw=64, ch=36, fps=30)

        self.assertEqual(measured, ["raw0.mp4"])
        self.assertEqual(scripts[0].count("volume=-6.00dB"), 1)


if __name__ == "__main__":
    unittest.main()
