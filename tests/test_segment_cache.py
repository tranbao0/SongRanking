"""Repeat renders reuse encoded song and transition pieces only when every input matches."""

import contextlib
import copy
import io
import os
import shutil
import subprocess
import tempfile
import time
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

from . import context  # noqa: F401  (puts src/ on sys.path)

import run
from render import encoding, segment_cache
from render.overlay import load_style
from shared import cache_cleanup, config

_REAL_RUN_FFMPEG = encoding._run_ffmpeg
_HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _framemd5(path) -> str:
    return subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v", "-map", "0:a", "-f", "framemd5", "-"],
        capture_output=True, text=True, check=True,
    ).stdout


@unittest.skipUnless(_HAS_FFMPEG, "ffmpeg and ffprobe are required for segment cache tests")
class SegmentCacheRenderTest(unittest.TestCase):
    CW, CH, FPS = 320, 180, 30

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        root = Path(cls._tmp.name)
        cls.raws = []
        for idx, color in enumerate(("0x336699", "0x994433", "0x2e6b4f")):
            raw = root / f"raw_{idx}.mp4"
            subprocess.run([
                "ffmpeg", "-v", "error", "-y",
                "-f", "lavfi", "-i", f"testsrc2=size={cls.CW}x{cls.CH}:rate=30:duration=4",
                "-f", "lavfi", "-i", f"sine=frequency={330 + 110 * idx}:sample_rate=48000:duration=4",
                "-vf", f"drawbox=c={color}@0.5:t=fill",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ac", "2", "-shortest", str(raw),
            ], check=True)
            cls.raws.append(str(raw))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cache_root = root / "cache"
        self.enterContext(mock.patch.dict(os.environ, {"SONGRANKING_CACHE_DIR": str(self.cache_root)}))
        self.work = root / "work"
        self.style = copy.deepcopy(load_style())
        self.style["canvas"] = {"width": self.CW, "height": self.CH, "fps": self.FPS}
        self.titles = ["First Song", "Second Song", "Third Song"]
        self.views = [1000, 2000, 3000]
        self.ranks = [3, 2, 1]
        self.labels = []
        self.fonts = root / "fonts"
        self.fonts.mkdir()
        shutil.copy(config.BUNDLED_FONT_BOLD, self.fonts / config.BUNDLED_FONT_BOLD.name)
        self.enterContext(mock.patch.object(config, "FONTS_DIR", self.fonts))
        self.enterContext(mock.patch.object(encoding, "_run_ffmpeg", side_effect=self._counting_run))

    def _counting_run(self, build_cmd, codec, args, error_label):
        self.labels.append(error_label.split("[")[0])
        return _REAL_RUN_FFMPEG(build_cmd, codec, args, error_label)

    def _encoded(self, kind):
        return self.labels.count(kind)

    def _render(self, name, *, head_trim=None, codec=None):
        """Encode every piece and assemble the compilation the way the pipeline does."""
        self.labels.clear()
        out_dir = self.work / name
        out_dir.mkdir(parents=True)
        trans = self.style["transition"]["duration"]
        n = len(self.raws)
        pieces = []
        for i, raw in enumerate(self.raws):
            h = (0.0 if i == 0 else trans) if head_trim is None or i != 1 else head_trim
            t = 0.0 if i == n - 1 else trans
            seg = encoding.encode_song(
                self.style, raw, rank=self.ranks[i], title=self.titles[i], artist="Artist",
                peak=1, entry_type="", views=self.views[i], release_date="2020.01.01",
                months_on_chart=1, codec=codec, head_trim=h, tail_trim=t,
                clips_dir=str(out_dir), use_cache=True,
            )
            after = None
            if i < n - 1:
                after = encoding.encode_transition(
                    raw, self.raws[i + 1], self.CW, self.CH, self.FPS,
                    str(out_dir / f"trans_{i}.mp4"), codec=codec, duration=trans, use_cache=True,
                )
            pieces.append(encoding.SongPiece(seg, raw, h, t, after))
        final = out_dir / "final.mp4"
        with contextlib.redirect_stdout(io.StringIO()):
            encoding.concatenate_clips(pieces, str(final), cw=self.CW, ch=self.CH, fps=self.FPS)
        self.labels = [label for label in self.labels if label in ("OVERLAY", "TRANSITION")]
        return final

    def test_repeat_render_encodes_nothing_and_output_is_identical(self):
        cold = self._render("cold")
        self.assertEqual((self._encoded("OVERLAY"), self._encoded("TRANSITION")), (3, 2))
        warm = self._render("warm")
        self.assertEqual(self.labels, [])
        self.assertEqual(_framemd5(warm), _framemd5(cold))

    def test_changed_song_title_views_or_rank_reencodes_only_that_song(self):
        self._render("cold")
        for name, values, value in (
            ("title", self.titles, "Second Song (Edited)"),
            ("views", self.views, 2001),
            ("rank", self.ranks, 7),
        ):
            with self.subTest(change=name):
                values[1] = value
                self._render(name)
                self.assertEqual((self._encoded("OVERLAY"), self._encoded("TRANSITION")), (1, 0))

    def test_style_font_encoder_window_and_ffmpeg_changes_miss_the_cache(self):
        self._render("cold")
        font = self.fonts / config.BUNDLED_FONT_BOLD.name

        def change_style():
            self.style["title"]["fontsize"] += 1

        def change_font():
            font.write_bytes(font.read_bytes() + b"\0")

        def change_encoder():
            args = [*encoding._CPU_ENCODE_ARGS[:-4], "-crf", "23", "-bf", "0"]
            self.enterContext(mock.patch.object(encoding, "_CPU_ENCODE_ARGS", args))

        def change_ffmpeg():
            self.enterContext(mock.patch.object(segment_cache, "_ffmpeg_version", return_value=b"ffmpeg version 99"))
            segment_cache.environment_digest.cache_clear()

        self.addCleanup(segment_cache.environment_digest.cache_clear)
        for name, apply_change in (
            ("style", change_style), ("font", change_font),
            ("encoder", change_encoder), ("ffmpeg", change_ffmpeg),
        ):
            with self.subTest(change=name):
                apply_change()
                self._render(name)
                self.assertEqual(self._encoded("OVERLAY"), 3)

        with self.subTest(change="clip window"):
            self._render("window_base")
            self._render("window", head_trim=self.style["transition"]["duration"] + 0.5)
            self.assertEqual(self._encoded("OVERLAY"), 1)

    def test_damaged_or_partial_entry_is_discarded_and_reencoded(self):
        cold = self._render("cold")
        entries = sorted(config.segment_cache_dir().glob("*.mp4"))
        self.assertEqual(len(entries), 5)
        entries[0].write_bytes(entries[0].read_bytes()[:1000])
        entries[1].write_bytes(b"\0" * entries[1].stat().st_size)
        (config.segment_cache_dir() / f"{entries[2].stem}.sha256").unlink()
        repaired = self._render("repaired")
        self.assertEqual(len(self.labels), 3)
        self.assertEqual(_framemd5(repaired), _framemd5(cold))
        self._render("warm")
        self.assertEqual(self.labels, [])

    def test_cpu_fallback_is_stored_under_the_cpu_profile(self):
        broken = {"h264_broken": ["-c:v", "h264_not_an_encoder"]}
        with mock.patch.dict(encoding._HW_ENCODE_ARGS, broken):
            self._render("gpu_requested", codec="h264_broken")
            self._render("gpu_again", codec="h264_broken")
            self.assertEqual(self._encoded("OVERLAY"), 3)
        self._render("cpu")
        self.assertEqual(self.labels, [])


class SegmentCacheCleanupTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.clips_dir = self.root / "clips"
        self.raw_dir = self.clips_dir / "raw"
        self.raw_dir.mkdir(parents=True)
        self.seg_dir = self.root / "segments"
        self.seg_dir.mkdir()

    def _plan(self, unused_days=30):
        return cache_cleanup.plan_cleanup(
            clips_dir=self.clips_dir, raw_cache_dir=self.raw_dir, data_dir=self.root / "data",
            charts_dir=self.root / "charts", songs_csv=self.root / "songs.csv", temp_dirs=[],
            segment_cache_dir=self.seg_dir, unused_days=unused_days, today=date(2026, 12, 5),
        )

    def test_unused_entries_and_stale_writes_are_swept_and_recent_entries_kept(self):
        now = time.time()
        old, fresh = now - 31 * 86400, now - 86400
        files = {}
        for name, ts in (
            ("a" * 64 + ".mp4", old), ("a" * 64 + ".sha256", now),
            ("b" * 64 + ".mp4", fresh), ("b" * 64 + ".sha256", old),
            ("c" * 64 + ".x1.tmp", now - 7200), ("d" * 64 + ".x2.tmp", now),
        ):
            path = self.seg_dir / name
            path.write_bytes(b"x" * 10)
            os.utime(path, (ts, ts))
            files[name] = path
        raw = self.raw_dir / "keepraw0001_1080p.mp4"
        raw.write_bytes(b"r")

        plan = self._plan()
        self.assertEqual(
            {item.path.name for item in plan.unused_segments},
            {"a" * 64 + ".mp4", "a" * 64 + ".sha256"},
        )
        self.assertIn(files["c" * 64 + ".x1.tmp"], {item.path for item in plan.intermediates})
        result = cache_cleanup.apply_cleanup(plan, dry_run=False, raw_cache_dir=self.raw_dir)
        self.assertEqual(result["failed"], [])
        self.assertEqual(
            sorted(p.name for p in self.seg_dir.iterdir()),
            sorted(["b" * 64 + ".mp4", "b" * 64 + ".sha256", "d" * 64 + ".x2.tmp"]),
        )
        self.assertTrue(raw.exists())
        self.assertIn("unused_segments", cache_cleanup.format_plan_report(plan))


class SegmentCacheFlagTest(unittest.TestCase):
    def test_render_commands_enable_the_cache_and_the_flag_disables_it(self):
        for extra, expected in (([], True), (["--no-segment-cache"], False)):
            with self.subTest(extra=extra), \
                 mock.patch("sys.argv", ["run.py", "csv", "--file", "chart.csv", *extra]), \
                 mock.patch.object(run, "ensure_yt_dlp_up_to_date"), \
                 mock.patch.object(run, "run_pipeline") as run_pipeline:
                run.main()
            self.assertEqual(run_pipeline.call_args.kwargs.get("segment_cache", True), expected)


if __name__ == "__main__":
    unittest.main()
