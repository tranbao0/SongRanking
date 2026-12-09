"""
Guards baked-in letterbox and pillarbox trimming on encoded clips: picture
box detection across a whole raw clip, the crop and fill steps in the song
and transition filter graphs, and the CPU scale path for cropped clips.
"""

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from . import context  # noqa: F401  (puts src/ on sys.path)

from render import cinema_bars, encoding
from render.overlay import build_song_filter_complex, build_transition_filter_complex
from .test_audio_seams import _HAS_FFMPEG


def _make_clip(path, source, duration=3.0):
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", source,
         "-t", str(duration), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )
    return str(path)


def _first_frame_rows(path, width, height):
    """Mean luma of each row of `path`'s first frame."""
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "1",
         "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        capture_output=True, check=True,
    ).stdout
    return [sum(raw[y * width:(y + 1) * width]) / width for y in range(height)]


LETTERBOX = "testsrc2=s=320x136:r=10:d=3,pad=320:180:0:22:color=black"


@unittest.skipUnless(_HAS_FFMPEG, "ffmpeg not available")
class ClipBarCropTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def _crop(self, name, source):
        return cinema_bars.clip_picture_box(_make_clip(self.dir / name, source))

    def test_letterboxed_clip_crops_to_the_picture(self):
        x, y, w, h = self._crop("letterbox.mp4", LETTERBOX)
        self.assertEqual((x, w), (0, 320))
        self.assertGreaterEqual(y, 22)
        self.assertLessEqual(y + h, 158)
        self.assertGreaterEqual(h, 128)
        self.assertTrue(all(v % 2 == 0 for v in (x, y, w, h)))

    def test_pillarboxed_clip_crops_the_sides(self):
        x, y, w, h = self._crop("pillar.mp4", "testsrc2=s=240x180:r=10:d=3,pad=320:180:40:0:color=black")
        self.assertEqual((y, h), (0, 180))
        self.assertGreaterEqual(x, 40)
        self.assertLessEqual(x + w, 280)
        self.assertGreaterEqual(w, 232)

    def test_full_frame_clip_is_not_cropped(self):
        self.assertIsNone(self._crop("full.mp4", "testsrc2=s=320x180:r=10:d=3"))

    def test_dark_fade_in_start_does_not_crop_a_full_frame_clip(self):
        source = "testsrc2=s=320x180:r=10:d=3,fade=t=in:st=0.5:d=1.5"
        self.assertIsNone(self._crop("fade_full.mp4", source))

    def test_dark_fade_in_start_keeps_the_letterbox_crop(self):
        x, y, w, h = self._crop("fade_letterbox.mp4", f"{LETTERBOX},fade=t=in:st=0.5:d=1.5")
        self.assertEqual((x, w), (0, 320))
        self.assertGreaterEqual(y, 22)
        self.assertLessEqual(y + h, 158)

    def test_dark_band_on_one_edge_only_is_not_cropped(self):
        source = "testsrc2=s=320x150:r=10:d=3,pad=320:180:0:30:color=black"
        self.assertIsNone(self._crop("top_band.mp4", source))

    def test_thin_dark_strip_on_one_edge_is_not_cropped(self):
        source = "testsrc2=s=320x176:r=10:d=3,pad=320:180:0:4:color=black"
        self.assertIsNone(self._crop("top_strip.mp4", source))

    def test_source_wider_than_16_9_covers_the_window_with_its_whole_frame(self):
        self.assertEqual(self._crop("wide.mp4", "testsrc2=s=320x136:r=10:d=3"), (0, 0, 320, 136))

    def test_missing_clip_is_not_cropped(self):
        self.assertIsNone(cinema_bars.clip_picture_box(str(self.dir / "missing.mp4")))

    def test_letterboxed_transition_fills_the_canvas(self):
        clip_a = _make_clip(self.dir / "a.mp4", LETTERBOX)
        clip_b = _make_clip(self.dir / "b.mp4", LETTERBOX)
        out = self.dir / "trans.mp4"
        cmd = encoding._build_transition_cmd(None, clip_a, clip_b, 320, 180, 10, "fade", 0.5, str(out))
        subprocess.run(cmd, capture_output=True, check=True)
        rows = _first_frame_rows(out, 320, 180)
        self.assertGreater(min(rows[:4] + rows[-4:]), 40)


CROP_816 = (0, 132, 1920, 816)
COVER_1080 = "crop=1920:816:0:132,scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080"
FIT_1080 = "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=black"
SONG_FRAMES = dict(
    cw=1920, ch=1080, fps=30, total_frames=180, bar_y=900,
    in_start_frame=0, in_end_frame=21, out_start_frame=150, out_end_frame=171,
)
VERTICAL = {"layout": "vertical_stack", "video_frame": {"y": 530, "height": 608}}


class CropGraphTest(unittest.TestCase):
    def test_letterbox_crop_covers_the_landscape_canvas(self):
        graph = build_song_filter_complex(**SONG_FRAMES, source_crop=CROP_816)
        self.assertTrue(graph.startswith(f"[0:v]{COVER_1080},fps=30,"))

    def test_pillarbox_crop_fits_the_landscape_canvas(self):
        graph = build_song_filter_complex(**SONG_FRAMES, source_crop=(240, 0, 1440, 1080))
        self.assertTrue(graph.startswith(f"[0:v]crop=1440:1080:240:0,{FIT_1080},fps=30,"))

    def test_uncropped_landscape_graph_keeps_the_fit_chain(self):
        graph = build_song_filter_complex(**SONG_FRAMES)
        self.assertTrue(graph.startswith(f"[0:v]{FIT_1080},fps=30,"))
        self.assertEqual(graph, build_song_filter_complex(**SONG_FRAMES, source_crop=None))

    def test_vertical_stack_crops_before_the_backdrop_split_and_covers_the_window(self):
        frames = {**SONG_FRAMES, "cw": 1080, "ch": 1920}
        graph = build_song_filter_complex(**frames, style=VERTICAL, source_crop=CROP_816)
        self.assertIn("[0:v]crop=1920:816:0:132,fps=30,", graph)
        self.assertIn(
            "[s_fgsrc]scale=1080:608:force_original_aspect_ratio=increase,crop=1080:608,setsar=1[s_fg]", graph,
        )
        plain = build_song_filter_complex(**frames, style=VERTICAL)
        self.assertNotIn("crop=1920", plain)
        self.assertIn("[s_fgsrc]scale=1080:608:force_original_aspect_ratio=decrease,pad=1080:608", plain)

    def test_transition_crops_each_side_with_its_own_box(self):
        graph = build_transition_filter_complex(
            1920, 1080, "fade", 0.5, 30, source_crops=(CROP_816, None),
        )
        self.assertIn(f"[0:v]{COVER_1080},fps=30[bgA]", graph)
        self.assertIn(f"[1:v]{FIT_1080},fps=30[bgB]", graph)
        vertical = build_transition_filter_complex(
            1080, 1920, "fade", 0.5, 30, style=VERTICAL, source_crops=(None, CROP_816),
        )
        self.assertIn("[1:v]crop=1920:816:0:132,fps=30,", vertical)
        self.assertNotIn("[0:v]crop", vertical)


class CroppedClipCmdTest(unittest.TestCase):
    ARGS = dict(
        raw_clip="raw.mp4", overlay_png="hold.png", bar_in_mov="in.mov", bar_out_mov="out.mov",
        cw=1920, ch=1080, fps=30, trim_start=1.0, trim_duration=6.0, total_frames=180, bar_y=900,
        in_start_frame=0, in_end_frame=21, out_start_frame=150, out_end_frame=171, out_path="seg.mp4",
    )

    def _cmd(self, crop):
        with mock.patch.object(encoding, "_fits_canvas", return_value=True), \
                mock.patch.object(cinema_bars, "clip_picture_box", return_value=crop):
            return encoding._build_song_video_cmd("cuda", **self.ARGS)

    def test_cropped_clip_scales_on_the_cpu(self):
        cmd = self._cmd(CROP_816)
        self.assertNotIn("-hwaccel", cmd)
        self.assertTrue(cmd[cmd.index("-filter_complex") + 1].startswith(f"[0:v]{COVER_1080},"))

    def test_full_frame_clip_keeps_the_gpu_scale(self):
        self.assertIn("-hwaccel", self._cmd(None))

    def test_transition_cmd_passes_each_clip_crop(self):
        crops = {"a.mp4": CROP_816, "b.mp4": None}
        with mock.patch.object(encoding, "_cached_duration", return_value=15.0), \
                mock.patch.object(cinema_bars, "clip_picture_box", side_effect=crops.get):
            cmd = encoding._build_transition_cmd(None, "a.mp4", "b.mp4", 1920, 1080, 30, "fade", 0.5, "t.mp4")
        graph = cmd[cmd.index("-filter_complex") + 1]
        self.assertIn(f"[0:v]{COVER_1080},fps=30[bgA]", graph)
        self.assertIn(f"[1:v]{FIT_1080},fps=30[bgB]", graph)


if __name__ == "__main__":
    unittest.main()
