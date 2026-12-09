"""
Per-clip loudness leveling in the final audio mix.

Builds synthetic raw clips (a loud tone, a quiet tone, a quiet tone with
full-scale bursts, a hot chord with kicks, and silence), assembles them with
concatenate_clips through real ffmpeg, and checks each song's window of the
finished file against the EBU R128 target and the true-peak ceiling.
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
        # About -13 LUFS with kicks near 0 dBTP: the limiter holds the mix at
        # -1 dBTP, and a lossy encode can lift that peak past the ceiling.
        cls.hot = os.path.join(cls.work, "hot.m4a")
        _tone_clip(
            cls.hot,
            "0.12*(2*gt(sin(2*PI*220*t)\\,0)-1)+0.08*(2*gt(sin(2*PI*331*t)\\,0)-1)"
            "+if(lt(mod(t\\,0.5)\\,0.08)\\,0.9*sin(2*PI*60*t)*exp(-mod(t\\,0.5)*30)\\,0)",
        )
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
            self._assert_on_target(integrated, peak, label)

    def test_encoded_file_holds_the_ceiling_when_aac_lifts_a_limited_peak(self):
        out = self._assemble([self.quiet, self.hot, self.loud], "quiet_hot_loud.mp4")
        _, file_peak = _r128(out)
        self.assertLessEqual(file_peak, loudness.TRUE_PEAK_DBTP)
        integrated, _ = _r128(out, _CLIP_S + 0.1, 2 * _CLIP_S - 0.1)
        self.assertAlmostEqual(integrated, loudness.TARGET_LUFS, delta=0.3, msg=f"hot: {integrated} LUFS")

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

        scripts = self._concatenate(songs, fake_measure, frame_peaks=[None])

        self.assertEqual(measured, ["raw0.mp4"])
        self.assertEqual(scripts[0].count("volume=-6.00dB"), 1)

    def _concatenate(self, songs, fake_measure, frame_peaks):
        """Run concatenate_clips with ffmpeg mocked; returns each audio and final filter script."""
        scripts = []

        def run_ffmpeg(build_cmd, codec, args, label):
            cmd = build_cmd(codec, *args)
            with open(cmd[cmd.index("-filter_complex_script") + 1], encoding="utf-8") as handle:
                scripts.append(handle.read())
            if cmd[-1].endswith(".wav"):
                open(cmd[-1], "wb").close()

        with tempfile.TemporaryDirectory() as tmpdir, \
             mock.patch.object(loudness, "measure", side_effect=fake_measure), \
             mock.patch.object(loudness, "frame_true_peaks", side_effect=frame_peaks), \
             mock.patch.object(encoding, "_probe_frame_count", return_value=90), \
             mock.patch.object(encoding, "_run_ffmpeg", side_effect=run_ffmpeg):
            encoding.concatenate_clips(songs, output_path=f"{tmpdir}/final.mp4", cw=64, ch=36, fps=30)
        return scripts

    def test_encoded_overshoot_lowers_that_songs_ceiling_and_mixes_again(self):
        # With 90-frame pieces, song 0 spans 0-6 s of the mix and the outro 3-9 s.
        songs = self._songs(outro_level=False)

        def fake_measure(path, decode_chain):
            return loudness.Loudness(integrated=-8.0, true_peak=4.5)

        scripts = self._concatenate(songs, fake_measure, frame_peaks=[
            [(0.5, 0.6, -0.45), (7.0, 7.1, -0.3)],
            [(0.5, 0.6, -2.5)],
        ])

        first_mix, second_mix, final = scripts
        self.assertNotIn("alimiter", first_mix)
        # Mixed peak -1.5 - 0.55 overshoot - 0.25 margin = -2.3 dBTP.
        self.assertEqual(second_mix.count("alimiter"), 1)
        self.assertIn(f"volume=-6.00dB,aresample=192000,alimiter=limit={10 ** (-2.3 / 20):.6f}:", second_mix)
        self.assertEqual(second_mix.split(";\n")[1], first_mix.split(";\n")[1])
        self.assertNotIn("alimiter", final)

    def test_mix_stops_after_the_pass_limit(self):
        songs = [encoding.SongPiece("seg0.mp4", "raw0.mp4", 0.0, 0.0)]

        def fake_measure(path, decode_chain):
            return loudness.Loudness(integrated=-8.0, true_peak=0.0)

        always_over = [[(0.5, 0.6, 0.0)]] * encoding._TRUE_PEAK_PASSES
        scripts = self._concatenate(songs, fake_measure, frame_peaks=always_over)
        self.assertEqual(len(scripts), encoding._TRUE_PEAK_PASSES + 1)


if __name__ == "__main__":
    unittest.main()
