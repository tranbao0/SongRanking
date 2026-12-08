"""
Guards render backend selection: the runtime probe, the per-clip fallback
chain, GPU filter graph eligibility, and encode worker sizing.

Probes run through a fake runner, so no test here needs a GPU.
"""

import subprocess
import unittest
from unittest import mock

from . import context  # noqa: F401  (puts src/ on sys.path)

from render import encoding


_GB = 1024 ** 3


def _fake_runner(working, psnr_min="45.0"):
    """Runner that succeeds only for commands that use one of `working`."""
    calls = []

    def run(cmd, *args, **kwargs):
        calls.append(cmd)
        text = " ".join(map(str, cmd))
        if "psnr" in text:
            return subprocess.CompletedProcess(cmd, 0, "", f"PSNR y:46 average:46 min:{psnr_min} max:48\n")
        uses_hw = any(name in text for name in (
            "h264_nvenc", "h264_qsv", "h264_amf", "h264_videotoolbox", "cuda", "qsv",
        ))
        ok = not uses_hw or any(name in text for name in working)
        return subprocess.CompletedProcess(cmd, 0 if ok else 1, "", "" if ok else "no device")

    run.calls = calls
    return run


class DetectRenderBackendTest(unittest.TestCase):
    def setUp(self):
        # The probe clip is made to fit the probe canvas; the fake runner never writes it.
        patcher = mock.patch.object(encoding, "_fits_canvas", return_value=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_prefers_gpu_filters_when_they_work(self):
        runner = _fake_runner({"cuda", "h264_nvenc"})
        self.assertEqual(encoding.detect_render_backend(runner=runner), "cuda")

    def test_picks_next_gpu_backend_when_first_fails(self):
        runner = _fake_runner({"qsv", "h264_qsv"})
        self.assertEqual(encoding.detect_render_backend(runner=runner), "qsv")

    def test_uses_hardware_encoder_with_cpu_filters_when_gpu_filters_fail(self):
        runner = _fake_runner({"h264_amf"})
        self.assertEqual(encoding.detect_render_backend(runner=runner), "h264_amf")

    def test_falls_back_to_cpu_when_every_backend_fails(self):
        runner = _fake_runner(set())
        self.assertIsNone(encoding.detect_render_backend(runner=runner))

    def test_rejects_gpu_filters_whose_pixels_drift_from_cpu_filters(self):
        runner = _fake_runner({"cuda", "h264_nvenc"}, psnr_min="18.5")
        self.assertEqual(encoding.detect_render_backend(runner=runner), "h264_nvenc")

    def test_cpu_choice_runs_no_probe(self):
        runner = _fake_runner({"cuda", "h264_nvenc"})
        self.assertIsNone(encoding.detect_render_backend("cpu", runner=runner))
        self.assertEqual(runner.calls, [])

    def test_named_choice_probes_only_that_backend(self):
        runner = _fake_runner({"cuda", "h264_nvenc"})
        self.assertEqual(encoding.detect_render_backend("h264_nvenc", runner=runner), "h264_nvenc")
        self.assertFalse(any("cuda" in " ".join(cmd) for cmd in runner.calls))

    def test_named_choice_that_fails_falls_back_to_cpu(self):
        runner = _fake_runner(set())
        self.assertIsNone(encoding.detect_render_backend("cuda", runner=runner))

    def test_unknown_choice_is_an_error(self):
        with self.assertRaises(ValueError):
            encoding.detect_render_backend("h264_magic", runner=_fake_runner(set()))


class PerClipFallbackTest(unittest.TestCase):
    def _run(self, failing):
        built = []

        def build(codec, out):
            built.append(codec)
            return ["ffmpeg", str(codec), out]

        def run(cmd, *args, **kwargs):
            return subprocess.CompletedProcess(cmd, 1 if cmd[1] in failing else 0, "", "boom")

        with mock.patch.object(encoding.subprocess, "run", side_effect=run):
            used = encoding._run_ffmpeg(build, "cuda", ("out.mp4",), "TEST")
        return used, built

    def test_gpu_filter_failure_retries_on_cpu_filters_with_same_encoder(self):
        used, built = self._run({"cuda"})
        self.assertEqual(used, "h264_nvenc")
        self.assertEqual(built, ["cuda", "h264_nvenc"])

    def test_hardware_encoder_failure_retries_on_cpu(self):
        used, built = self._run({"cuda", "h264_nvenc"})
        self.assertIsNone(used)
        self.assertEqual(built, ["cuda", "h264_nvenc", None])

    def test_attempt_with_unchanged_command_is_skipped(self):
        calls = []

        def build(codec, out):
            return ["ffmpeg", "same", out]

        def run(cmd, *args, **kwargs):
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 1, "", "boom")

        with mock.patch.object(encoding.subprocess, "run", side_effect=run):
            with self.assertRaises(RuntimeError):
                encoding._run_ffmpeg(build, "cuda", ("out.mp4",), "TEST")
        self.assertEqual(len(calls), 1)

    def test_transition_with_failing_nvenc_runs_ffmpeg_once_before_cpu(self):
        calls = []

        def run(cmd, *args, **kwargs):
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 1 if "h264_nvenc" in cmd else 0, "", "boom")

        with mock.patch.object(encoding, "_cached_duration", return_value=15.0), \
                mock.patch.object(encoding.subprocess, "run", side_effect=run):
            used = encoding._run_ffmpeg(
                encoding._build_transition_cmd, "cuda",
                ("raw_a.mp4", "raw_b.mp4", 1920, 1080, 30, "fade", 0.6, "trans.mp4"), "TEST")
        self.assertIsNone(used)
        self.assertEqual(len(calls), 2)
        self.assertIn("h264_nvenc", calls[0])
        self.assertIn("libx264", calls[1])

    def test_cpu_failure_raises(self):
        with self.assertRaises(RuntimeError):
            self._run({"cuda", "h264_nvenc", "None"})


class EncodeWorkersTest(unittest.TestCase):
    def test_cpu_workers_scale_with_cores(self):
        self.assertEqual(encoding.resolve_encode_workers(None, None, cpu_count=16, available_memory=_GB * 64), 3)
        self.assertEqual(encoding.resolve_encode_workers(None, None, cpu_count=8, available_memory=_GB * 64), 2)
        self.assertEqual(encoding.resolve_encode_workers(None, None, cpu_count=2, available_memory=_GB * 64), 1)

    def test_cpu_workers_stay_within_available_memory(self):
        self.assertEqual(encoding.resolve_encode_workers(None, None, cpu_count=16, available_memory=9 * _GB), 2)
        self.assertEqual(encoding.resolve_encode_workers(None, None, cpu_count=16, available_memory=12 * _GB), 3)
        self.assertEqual(encoding.resolve_encode_workers(None, None, cpu_count=16, available_memory=1 * _GB), 1)

    def test_hardware_workers_ignore_available_memory(self):
        self.assertEqual(encoding.resolve_encode_workers(None, "cuda", cpu_count=64, available_memory=_GB), 3)

    def test_hardware_workers_stay_within_session_limit(self):
        self.assertEqual(encoding.resolve_encode_workers(None, "cuda", cpu_count=64), 3)
        self.assertEqual(encoding.resolve_encode_workers(None, "h264_qsv", cpu_count=4), 2)
        self.assertEqual(encoding.resolve_encode_workers(None, "h264_nvenc", cpu_count=1), 1)

    def test_explicit_worker_count_wins(self):
        self.assertEqual(encoding.resolve_encode_workers(7, "cuda", cpu_count=2), 7)
        self.assertEqual(encoding.resolve_encode_workers(1, None, cpu_count=64), 1)


class GpuSongGraphTest(unittest.TestCase):
    ARGS = dict(
        raw_clip="raw.mp4", overlay_png="hold.png", bar_in_mov="in.mov", bar_out_mov="out.mov",
        cw=2560, ch=1440, fps=30, trim_start=1.0, trim_duration=20.0, total_frames=600, bar_y=1052,
        in_start_frame=18, in_end_frame=58, out_start_frame=557, out_end_frame=583, out_path="seg.mp4",
    )

    def _cmd(self, codec, fits=True, **extra):
        with mock.patch.object(encoding, "_fits_canvas", return_value=fits):
            return encoding._build_song_video_cmd(codec, **{**self.ARGS, **extra})

    @staticmethod
    def _graph(cmd):
        return cmd[cmd.index("-filter_complex") + 1]

    def test_landscape_segment_decodes_and_scales_on_gpu_with_cpu_overlays(self):
        extra = dict(badge_mov="badge.mov", badge_pos=(2132, 1012), badge_start_frame=37)
        gpu, cpu = self._cmd("cuda", **extra), self._cmd(None, **extra)
        self.assertEqual(gpu[gpu.index("-hwaccel") + 1], "cuda")
        self.assertIn("h264_nvenc", gpu)
        gpu_head = "scale_cuda=w=2560:h=1440:interp_algo=bicubic:format=yuv420p,hwdownload,format=yuv420p"
        cpu_head = ("scale=2560:1440:force_original_aspect_ratio=decrease,"
                    "pad=2560:1440:(ow-iw)/2:(oh-ih)/2:color=black")
        self.assertEqual(self._graph(gpu).replace(gpu_head, cpu_head), self._graph(cpu))

    def test_segment_with_fades_keeps_gpu_decode_and_cpu_fades(self):
        cmd = self._cmd("cuda", video_fade_in_duration=0.5, video_fade_out_duration=1.0)
        self.assertIn("-hwaccel", cmd)
        self.assertIn("fade=t=in", self._graph(cmd))
        self.assertIn("fade=t=out", self._graph(cmd))

    def test_source_that_needs_letterbox_uses_cpu_filters(self):
        cmd = self._cmd("cuda", fits=False)
        self.assertNotIn("-hwaccel", cmd)
        self.assertIn("pad=2560:1440", self._graph(cmd))
        self.assertIn("h264_nvenc", cmd)

    def test_vertical_segment_uses_cpu_filters(self):
        cmd = self._cmd("cuda", style={"layout": "vertical_stack"})
        self.assertNotIn("-hwaccel", cmd)
        self.assertIn("h264_nvenc", cmd)

    def test_cpu_graph_is_unchanged_for_hardware_encoder_only(self):
        gpu_off = self._cmd("h264_nvenc")
        cpu = self._cmd(None)
        self.assertEqual(gpu_off[:gpu_off.index("-map")], cpu[:cpu.index("-map")])

    def test_segment_cache_keys_differ_by_filter_backend(self):
        inputs = {"style": {}, "raw_clip": __file__, "intro_mov": None, "rank": 1}
        with mock.patch.object(encoding.segment_cache, "piece_key", side_effect=lambda k, p, f, s: repr(p)):
            gpu = encoding._piece_key("song", inputs, "cuda", ("raw_clip", "intro_mov"))
            enc = encoding._piece_key("song", inputs, "h264_nvenc", ("raw_clip", "intro_mov"))
        self.assertNotEqual(gpu, enc)


if __name__ == "__main__":
    unittest.main()
