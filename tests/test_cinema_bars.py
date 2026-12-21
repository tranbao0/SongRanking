"""
Guards baked-in letterbox and pillarbox trimming on encoded clips: picture
box detection across a whole raw clip, the crop and fit steps in the song
and transition filter graphs (every picture column kept, no flat colour pad
on Shorts), the Shorts frame borders that hug the picture, and the CPU scale
path for cropped clips.
"""

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from . import context  # noqa: F401  (puts src/ on sys.path)

from render import cinema_bars, encoding, overlay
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
# A 2.9:1 picture in a white matte, like WayV "Love Talk".
WHITE_MATTE = "testsrc2=s=320x110:r=10:d=3,pad=320:180:0:35:color=0xFDFDFD"
# A white matte with a gray logo in the top right corner and a clean band
# below it, like EXO "CALL ME BABY".
LOGO_MATTE = (
    "testsrc2=s=320x136:r=10:d=3,pad=320:180:0:22:color=white,"
    "drawbox=x=280:y=4:w=32:h=10:color=0x505050:t=fill"
)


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

    def test_logo_inside_the_top_bar_keeps_the_letterbox_crop(self):
        source = f"{LETTERBOX},drawbox=x=260:y=6:w=40:h=9:color=white:t=fill"
        x, y, w, h = self._crop("logo_letterbox.mp4", source)
        self.assertEqual((x, w), (0, 320))
        self.assertGreaterEqual(y, 22)
        self.assertLessEqual(y + h, 158)
        self.assertGreaterEqual(h, 128)

    def test_caption_inside_the_bottom_bar_keeps_the_letterbox_crop(self):
        source = f"{LETTERBOX},drawbox=x=60:y=166:w=150:h=7:color=white:t=fill"
        x, y, w, h = self._crop("caption_letterbox.mp4", source)
        self.assertGreaterEqual(y, 22)
        self.assertLessEqual(y + h, 158)
        self.assertGreaterEqual(h, 128)

    def test_logo_inside_a_side_bar_keeps_the_pillarbox_crop(self):
        source = "testsrc2=s=240x180:r=10:d=3,pad=320:180:40:0:color=black,drawbox=x=8:y=150:w=24:h=20:color=white:t=fill"
        x, y, w, h = self._crop("logo_pillar.mp4", source)
        self.assertEqual((y, h), (0, 180))
        self.assertGreaterEqual(x, 40)
        self.assertLessEqual(x + w, 280)
        self.assertGreaterEqual(w, 232)

    def test_full_frame_clip_gets_its_whole_frame_as_the_box(self):
        self.assertEqual(self._crop("full.mp4", "testsrc2=s=320x180:r=10:d=3"), (0, 0, 320, 180))

    def test_narrow_full_frame_clip_gets_its_whole_frame_as_the_box(self):
        self.assertEqual(self._crop("narrow.mp4", "testsrc2=s=240x180:r=10:d=3"), (0, 0, 240, 180))

    def test_dark_fade_in_start_does_not_crop_a_full_frame_clip(self):
        source = "testsrc2=s=320x180:r=10:d=3,fade=t=in:st=0.5:d=1.5"
        self.assertEqual(self._crop("fade_full.mp4", source), (0, 0, 320, 180))

    def test_dark_fade_in_start_keeps_the_letterbox_crop(self):
        x, y, w, h = self._crop("fade_letterbox.mp4", f"{LETTERBOX},fade=t=in:st=0.5:d=1.5")
        self.assertEqual((x, w), (0, 320))
        self.assertGreaterEqual(y, 22)
        self.assertLessEqual(y + h, 158)

    def test_dark_band_on_one_edge_only_is_not_cropped(self):
        source = "testsrc2=s=320x150:r=10:d=3,pad=320:180:0:30:color=black"
        self.assertEqual(self._crop("top_band.mp4", source), (0, 0, 320, 180))

    def test_thin_dark_strip_on_one_edge_is_not_cropped(self):
        source = "testsrc2=s=320x176:r=10:d=3,pad=320:180:0:4:color=black"
        self.assertEqual(self._crop("top_strip.mp4", source), (0, 0, 320, 180))

    def test_source_wider_than_16_9_gets_its_whole_frame_as_the_box(self):
        self.assertEqual(self._crop("wide.mp4", "testsrc2=s=320x136:r=10:d=3"), (0, 0, 320, 136))

    def _assert_matte_crop(self, box, top, bottom):
        x, y, w, h = box
        self.assertEqual((x, w), (0, 320))
        self.assertGreaterEqual(y, top)
        self.assertLessEqual(y + h, bottom)
        self.assertGreaterEqual(h, bottom - top - 8)
        self.assertFalse(box.black_bars)

    def test_white_matte_crops_to_the_picture(self):
        self._assert_matte_crop(self._crop("white_matte.mp4", WHITE_MATTE), 35, 145)

    def test_logo_inside_a_white_matte_keeps_the_matte_crop(self):
        self._assert_matte_crop(self._crop("logo_matte.mp4", LOGO_MATTE), 22, 158)

    def test_gray_matte_crops_to_the_picture(self):
        source = "testsrc2=s=320x136:r=10:d=3,pad=320:180:0:22:color=0x6E6E6E"
        self._assert_matte_crop(self._crop("gray_matte.mp4", source), 22, 158)

    def test_white_flash_keeps_the_matte_crop(self):
        source = f"{WHITE_MATTE},fade=t=in:st=0.5:d=1.5:color=white"
        self._assert_matte_crop(self._crop("flash_matte.mp4", source), 35, 145)

    def test_white_bands_for_under_a_second_are_not_cropped(self):
        source = (
            "testsrc2=s=320x180:r=10:d=3,"
            "drawbox=x=0:y=0:w=iw:h=35:color=white:t=fill:enable='lt(t,1)',"
            "drawbox=x=0:y=145:w=iw:h=35:color=white:t=fill:enable='lt(t,1)'"
        )
        self.assertEqual(self._crop("brief_white.mp4", source), (0, 0, 320, 180))

    def test_black_letterbox_box_reports_black_bars(self):
        self.assertTrue(self._crop("letterbox.mp4", LETTERBOX).black_bars)

    def test_bright_sky_over_dark_ground_is_not_cropped(self):
        source = (
            "testsrc2=s=320x100:r=10:d=3,pad=320:180:0:40:color=0xE6E6E6,"
            "drawbox=x=0:y=140:w=iw:h=40:color=0x141414:t=fill"
        )
        self.assertEqual(self._crop("sky_ground.mp4", source), (0, 0, 320, 180))

    def test_white_backdrop_around_a_subject_is_not_cropped(self):
        source = (
            "color=c=white:s=320x180:r=10:d=3,"
            "drawbox=x='40+t*40':y=40:w=80:h=100:color=0x303030:t=fill"
        )
        self.assertEqual(self._crop("white_studio.mp4", source), (0, 0, 320, 180))

    def test_bright_4_3_clip_gets_its_whole_frame_as_the_box(self):
        source = "testsrc2=s=240x140:r=10:d=3,pad=240:180:0:20:color=0xF0F0F0,drawbox=x=0:y=150:w=iw:h=30:color=0x202020:t=fill"
        self.assertEqual(self._crop("bright_4_3.mp4", source), (0, 0, 240, 180))

    def test_white_matte_never_shows_in_the_landscape_frame(self):
        clip = _make_clip(self.dir / "matte.mp4", WHITE_MATTE)
        out = self.dir / "matte_trans.mp4"
        cmd = encoding._build_transition_cmd(None, clip, clip, 320, 180, 10, "fade", 0.5, str(out))
        subprocess.run(cmd, capture_output=True, check=True)
        rows = _first_frame_rows(out, 320, 180)
        self.assertLess(max(rows[:30] + rows[-30:]), 12)
        self.assertGreater(min(rows[40:140]), 40)

    def test_missing_clip_is_not_cropped(self):
        self.assertIsNone(cinema_bars.clip_picture_box(str(self.dir / "missing.mp4")))

    def test_letterboxed_transition_keeps_the_landscape_frame_intact(self):
        clip_a = _make_clip(self.dir / "a.mp4", LETTERBOX)
        clip_b = _make_clip(self.dir / "b.mp4", LETTERBOX)
        out = self.dir / "trans.mp4"
        cmd = encoding._build_transition_cmd(None, clip_a, clip_b, 320, 180, 10, "fade", 0.5, str(out))
        subprocess.run(cmd, capture_output=True, check=True)
        rows = _first_frame_rows(out, 320, 180)
        self.assertLess(max(rows[:20] + rows[-20:]), 12)
        self.assertGreater(min(rows[24:156]), 40)


def _ramp(width, height):
    """A picture that runs from dark gray on the left to light gray on the right."""
    return Image.linear_gradient("L").rotate(90).resize((width, height)).point(lambda v: 40 + v * 160 // 255)


class StillBarCropTest(unittest.TestCase):
    def _frame(self, top_bar, bottom_bar, height=180, width=320):
        img = Image.new("L", (width, height), 0)
        img.paste(128, (0, top_bar, width, height - bottom_bar))
        return img

    def _matte_frame(self, matte, top=35, bottom=35, height=180, width=320):
        img = Image.new("L", (width, height), matte)
        picture = _ramp(width, height - top - bottom)
        img.paste(picture, (0, top))
        return img

    def test_white_matte_is_trimmed_from_a_still(self):
        self.assertEqual(cinema_bars.bar_crop_box(self._matte_frame(253)), (0, 37, 320, 143))

    def test_gray_matte_is_trimmed_from_a_still(self):
        self.assertEqual(cinema_bars.bar_crop_box(self._matte_frame(110)), (0, 37, 320, 143))

    def test_logo_inside_a_white_matte_is_trimmed_with_the_matte(self):
        img = self._matte_frame(255, top=22, bottom=22)
        img.paste(80, (280, 4, 312, 14))
        self.assertEqual(cinema_bars.bar_crop_box(img), (0, 24, 320, 156))

    def test_unequal_white_bands_are_not_trimmed_from_a_still(self):
        self.assertEqual(cinema_bars.bar_crop_box(self._matte_frame(253, top=35, bottom=15)), (0, 0, 320, 180))

    def test_white_backdrop_around_a_subject_is_not_trimmed_from_a_still(self):
        img = Image.new("L", (320, 180), 255)
        img.paste(_ramp(100, 120), (110, 30))
        self.assertEqual(cinema_bars.bar_crop_box(img), (0, 0, 320, 180))

    def test_bright_sky_over_dark_ground_is_not_trimmed_from_a_still(self):
        img = self._matte_frame(235, top=40, bottom=0)
        img.paste(20, (0, 140, 320, 180))
        self.assertEqual(cinema_bars.bar_crop_box(img), (0, 0, 320, 180))

    def test_logo_inside_a_bar_is_trimmed_with_the_bar(self):
        img = self._frame(22, 22)
        img.paste(255, (260, 6, 300, 15))
        x0, y0, x1, y1 = cinema_bars.bar_crop_box(img)
        self.assertGreaterEqual(y0, 22)
        self.assertLessEqual(y1, 158)
        self.assertEqual((x0, x1), (0, 320))

    def test_dark_picture_edge_with_a_bright_patch_is_not_trimmed(self):
        img = self._frame(0, 0)
        img.paste(20, (0, 0, 320, 30))
        img.paste(255, (150, 10, 170, 20))
        self.assertEqual(cinema_bars.bar_crop_box(img), (0, 0, 320, 180))

    def test_mark_with_only_a_thin_black_gap_before_the_picture_ends_the_bar(self):
        img = self._frame(16, 16)
        img.paste(255, (40, 10, 80, 14))
        self.assertEqual(cinema_bars.bar_crop_box(img)[1], 12)

    def test_mark_that_leaves_the_bars_unequal_ends_the_bar(self):
        img = self._frame(30, 20)
        img.paste(255, (40, 10, 80, 16))
        self.assertEqual(cinema_bars.bar_crop_box(img)[1], 12)

    def _hd_frame(self, picture=128):
        img = self._frame(92, 92, height=720, width=1280)
        img.paste(picture, (0, 92, 1280, 628))
        if picture < 128:
            img.paste(200, (500, 92, 780, 628))
        return img

    def test_marks_in_both_bars_at_the_same_depth_are_trimmed_with_the_bars(self):
        img = self._hd_frame()
        img.paste(255, (1100, 30, 1200, 60))
        img.paste(255, (300, 660, 900, 690))
        self.assertEqual(cinema_bars.bar_crop_box(img), (0, 94, 1280, 626))

    def test_marks_in_both_bars_at_close_depths_are_trimmed_with_the_bars(self):
        img = self._hd_frame()
        img.paste(255, (1100, 30, 1200, 60))
        img.paste(255, (300, 650, 900, 680))
        self.assertEqual(cinema_bars.bar_crop_box(img), (0, 94, 1280, 626))

    def test_caption_in_the_bottom_bar_of_a_dark_scene_is_trimmed_with_the_bar(self):
        img = self._hd_frame(picture=20)
        img.paste(255, (300, 660, 900, 690))
        self.assertEqual(cinema_bars.bar_crop_box(img), (0, 94, 1280, 626))

    def test_logo_in_the_top_bar_of_a_dark_scene_is_trimmed_with_the_bar(self):
        img = self._hd_frame(picture=20)
        img.paste(255, (1100, 30, 1200, 60))
        self.assertEqual(cinema_bars.bar_crop_box(img), (0, 94, 1280, 626))

    def test_full_frame_dark_scene_with_black_bands_is_not_trimmed(self):
        for edge_lines in (0, 3):
            img = Image.new("L", (1280, 720), 20)
            img.paste(200, (500, 0, 780, 720))
            img.paste(0, (0, 100, 1280, 130))
            img.paste(0, (0, 590, 1280, 620))
            img.paste(0, (0, 0, 1280, edge_lines))
            with self.subTest(edge_lines=edge_lines):
                self.assertEqual(cinema_bars.bar_crop_box(img), (0, 0, 1280, 720))

    def test_dark_picture_rows_next_to_a_bar_stay_in_the_picture(self):
        img = self._frame(22, 22)
        img.paste(20, (0, 22, 320, 40))
        img.paste(255, (150, 28, 170, 36))
        self.assertEqual(cinema_bars.bar_crop_box(img)[1], 24)


# A 2.75:1 picture letterboxed in a 16:9 file, with bright marker columns on its
# left and right edges and a mid-gray body.
MARKED_WIDE = (
    "color=c=0x808080:s=640x232:r=10:d=3,"
    "drawbox=x=0:y=0:w=8:h=ih:color=white:t=fill,"
    "drawbox=x=iw-8:y=0:w=8:h=ih:color=white:t=fill,"
    "pad=640:360:0:64:color=black"
)
SHORTS = {
    "layout": "vertical_stack",
    "canvas": {"width": 1080, "height": 1920},
    "video_frame": {"y": 530, "height": 608},
    "font_bold": "",
}


def _first_frame_gray(path, width, height):
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "1",
         "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        capture_output=True, check=True,
    ).stdout
    return [raw[y * width:(y + 1) * width] for y in range(height)]


@unittest.skipUnless(_HAS_FFMPEG, "ffmpeg not available")
class UltraWideNoSideCropTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.clip = _make_clip(self.dir / "wide.mp4", MARKED_WIDE)
        self.box = cinema_bars.clip_picture_box(self.clip)

    def test_shorts_keeps_every_column_with_hugging_hairlines_and_no_black_rows(self):
        frame_png = str(self.dir / "frame.png")
        overlay.build_frame_overlay_image(SHORTS, source_crop=self.box).save(frame_png)
        out = self.dir / "shorts.mp4"
        cmd = encoding._build_transition_cmd(
            None, self.clip, self.clip, 1080, 1920, 10, "fade", 0.5, str(out),
            style=SHORTS, frame_overlay_png=frame_png,
        )
        subprocess.run(cmd, capture_output=True, check=True)
        rows = _first_frame_gray(out, 1080, 1920)
        _, top, _, height = overlay.vertical_picture_rect(SHORTS, self.box)
        self.assertGreater(top, 530)
        self.assertLess(top + height, 530 + 608)

        for y in range(top + 4, top + height - 4, 8):
            row = rows[y]
            self.assertGreater(min(row[:8]), 200, f"left marker lost on row {y}")
            self.assertGreater(min(row[-8:]), 200, f"right marker lost on row {y}")
            self.assertLess(abs(row[540] - 128), 16, f"picture body missing on row {y}")

        for y in (top - 2, top - 1, top + height, top + height + 1):
            self.assertGreater(sum(rows[y]) / 1080, 140, f"hairline missing on row {y}")
        for y in (top - 6, top + height + 5):
            self.assertLess(sum(rows[y]) / 1080, 100, f"backdrop expected on row {y}")

        means = [sum(r) / 1080 for r in rows[530:530 + 608]]
        self.assertGreater(min(means), 12)

    def test_landscape_keeps_the_original_frame(self):
        out = self.dir / "landscape.mp4"
        cmd = encoding._build_transition_cmd(None, self.clip, self.clip, 640, 360, 10, "fade", 0.5, str(out))
        subprocess.run(cmd, capture_output=True, check=True)
        rows = _first_frame_gray(out, 640, 360)
        for y in range(70, 290, 10):
            self.assertGreater(min(rows[y][:6]), 200)
            self.assertGreater(min(rows[y][-6:]), 200)
        self.assertLess(max(sum(rows[y]) / 640 for y in range(0, 60)), 12)
        self.assertLess(max(sum(rows[y]) / 640 for y in range(300, 360)), 12)


def _marked_full_frame(width, height):
    """A bar-free picture with a light gray body and 8 px white markers on all four edges."""
    return (
        f"color=c=0x909090:s={width}x{height}:r=10:d=3,"
        "drawbox=x=0:y=0:w=8:h=ih:color=white:t=fill,"
        "drawbox=x=iw-8:y=0:w=8:h=ih:color=white:t=fill,"
        "drawbox=x=0:y=0:w=iw:h=8:color=white:t=fill,"
        "drawbox=x=0:y=ih-8:w=iw:h=8:color=white:t=fill"
    )


@unittest.skipUnless(_HAS_FFMPEG, "ffmpeg not available")
class NarrowPictureBackdropTest(unittest.TestCase):
    """
    A bar-free picture narrower than the 16:9 Shorts window: the whole picture
    fills the window height, the blurred backdrop shows at its sides (never a
    flat tint), and the 2 px hairlines frame the picture on all four edges.
    """

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def _render(self, width, height):
        clip = _make_clip(self.dir / f"{width}x{height}.mp4", _marked_full_frame(width, height))
        box = cinema_bars.clip_picture_box(clip)
        frame_png = str(self.dir / "frame.png")
        overlay.build_frame_overlay_image(SHORTS, source_crop=box).save(frame_png)
        out = self.dir / "shorts.mp4"
        cmd = encoding._build_transition_cmd(
            None, clip, clip, 1080, 1920, 10, "fade", 0.5, str(out),
            style=SHORTS, frame_overlay_png=frame_png,
        )
        subprocess.run(cmd, capture_output=True, check=True)
        return box, _first_frame_gray(out, 1080, 1920)

    def _assert_backdrop_sides(self, width, height, rect):
        box, rows = self._render(width, height)
        self.assertEqual(box, (0, 0, width, height))
        x, top, w, h = overlay.vertical_picture_rect(SHORTS, box)
        self.assertEqual((x, top, w, h), rect)

        for y in range(top + 20, top + h - 20, 8):
            row = rows[y]
            self.assertGreater(min(row[x + 1:x + 7]), 200, f"left marker lost on row {y}")
            self.assertGreater(min(row[x + w - 7:x + w - 1]), 200, f"right marker lost on row {y}")
            self.assertLess(abs(row[540] - 0x90), 16, f"picture body missing on row {y}")
            sides = row[:x - 2] + row[x + w + 2:]
            self.assertGreater(min(sides), 30, f"flat tint band beside the picture on row {y}")
            for col in (x - 2, x - 1, x + w, x + w + 1):
                self.assertGreater(row[col], 140, f"side hairline missing at column {col} on row {y}")
        for y in (top + 2, top + 6, top + h - 7, top + h - 3):
            self.assertGreater(min(rows[y][x + 12:x + w - 12]), 200, f"edge marker lost on row {y}")

        for y in (top - 2, top - 1, top + h, top + h + 1):
            self.assertGreater(min(rows[y][x:x + w]), 140, f"hairline missing on row {y}")
            self.assertLess(max(rows[y][:x - 4] + rows[y][x + w + 4:]), 100, f"hairline past the picture on row {y}")

    def test_4_3_picture_shows_the_backdrop_at_its_sides(self):
        self._assert_backdrop_sides(480, 360, (134, 530, 810, 608))

    def test_3_2_picture_shows_the_backdrop_at_its_sides(self):
        self._assert_backdrop_sides(540, 360, (84, 530, 912, 608))

    def test_16_9_picture_output_matches_the_padded_fit(self):
        clip = _make_clip(self.dir / "full.mp4", "testsrc2=s=640x360:r=10:d=3")
        box = cinema_bars.clip_picture_box(clip)
        graph = build_transition_filter_complex(1080, 1920, "fade", 0.5, 10, style=SHORTS, source_crops=(box, box))
        padded = graph
        for p in ("a", "b"):
            padded = padded.replace(
                f"[{p}_fgsrc]scale=1080:608,",
                f"[{p}_fgsrc]scale=1080:608:force_original_aspect_ratio=decrease,"
                "pad=1080:608:(ow-iw)/2:(oh-ih)/2:color=0x080912,",
            )
        self.assertNotEqual(graph, padded)

        def _md5(filter_graph):
            return subprocess.run(
                ["ffmpeg", "-v", "error", "-t", "1", "-i", clip, "-t", "1", "-i", clip,
                 "-filter_complex", filter_graph, "-map", "[vout]", "-f", "framemd5", "-"],
                capture_output=True, text=True, check=True,
            ).stdout.splitlines()[-3:]

        self.assertEqual(_md5(graph), _md5(padded))


CROP_816 = (0, 132, 1920, 816)
PILLAR = (240, 0, 1440, 1080)
FIT_1080 = "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=black"
SONG_FRAMES = dict(
    cw=1920, ch=1080, fps=30, total_frames=180, bar_y=900,
    in_start_frame=0, in_end_frame=21, out_start_frame=150, out_end_frame=171,
)
VERTICAL = {"layout": "vertical_stack", "video_frame": {"y": 530, "height": 608}}
VERTICAL_FRAMES = {**SONG_FRAMES, "cw": 1080, "ch": 1920}


class PictureRectTest(unittest.TestCase):
    def test_wide_picture_keeps_the_full_window_width(self):
        self.assertEqual(overlay.picture_rect((0, 0, 2750, 1000), 1080, 608), (0, 108, 1080, 392))

    def test_narrow_picture_keeps_the_full_window_height(self):
        self.assertEqual(overlay.picture_rect(PILLAR, 1080, 608), (134, 0, 810, 608))

    def test_16_9_picture_fills_the_window(self):
        self.assertEqual(overlay.picture_rect((0, 0, 1920, 1080), 1080, 608), (0, 0, 1080, 608))

    def test_every_aspect_sits_whole_and_centred_in_the_window(self):
        cases = {
            (1080, 1080): (236, 0, 608, 608),
            (2880, 2160): (134, 0, 810, 608),
            (3240, 2160): (84, 0, 912, 608),
            (3840, 2160): (0, 0, 1080, 608),
            (1920, 1088): (4, 0, 1072, 608),
            (2750, 1000): (0, 108, 1080, 392),
        }
        for (w, h), rect in cases.items():
            x, y, pw, ph = overlay.picture_rect((0, 0, w, h), 1080, 608)
            self.assertEqual((x, y, pw, ph), rect, (w, h))
            self.assertLessEqual(abs((1080 - pw) - 2 * x), 2, (w, h))
            self.assertLessEqual(abs((608 - ph) - 2 * y), 2, (w, h))

    def test_landscape_needs_no_crop_for_a_full_width_wide_box(self):
        self.assertIsNone(overlay.landscape_source_crop(CROP_816, 1920, 1080))
        self.assertIsNone(overlay.landscape_source_crop((0, 0, 3840, 1608), 1920, 1080))
        self.assertEqual(overlay.landscape_source_crop(PILLAR, 1920, 1080), PILLAR)
        windowbox = (160, 204, 1600, 672)
        self.assertEqual(overlay.landscape_source_crop(windowbox, 1920, 1080), windowbox)

    def test_landscape_crops_a_full_width_box_inside_a_colour_matte(self):
        matte = cinema_bars.PictureBox(CROP_816, black_bars=False)
        self.assertEqual(overlay.landscape_source_crop(matte, 1920, 1080), CROP_816)
        whole = cinema_bars.PictureBox((0, 0, 1920, 1080), black_bars=False)
        self.assertIsNone(overlay.landscape_source_crop(whole, 1920, 1080))

    def test_landscape_needs_no_crop_for_a_whole_frame_box(self):
        for box in ((0, 0, 2880, 2160), (0, 0, 3240, 2160), (0, 0, 1920, 1080), (0, 0, 1080, 1080)):
            self.assertIsNone(overlay.landscape_source_crop(box, 1920, 1080), box)


class CropGraphTest(unittest.TestCase):
    def test_letterbox_and_native_wide_landscape_graphs_match_the_full_frame_graph(self):
        plain = build_song_filter_complex(**SONG_FRAMES)
        self.assertTrue(plain.startswith(f"[0:v]{FIT_1080},fps=30,"))
        self.assertEqual(plain, build_song_filter_complex(**SONG_FRAMES, source_crop=CROP_816))
        self.assertEqual(plain, build_song_filter_complex(**SONG_FRAMES, source_crop=(0, 0, 3840, 1608)))

    def test_no_graph_cover_crops_the_picture(self):
        graphs = [
            build_song_filter_complex(**SONG_FRAMES, source_crop=crop) for crop in (CROP_816, PILLAR)
        ] + [
            build_song_filter_complex(**VERTICAL_FRAMES, style=VERTICAL, source_crop=crop)
            for crop in (CROP_816, PILLAR)
        ] + [
            build_transition_filter_complex(1920, 1080, "fade", 0.5, 30, source_crops=(CROP_816, PILLAR)),
            build_transition_filter_complex(
                1080, 1920, "fade", 0.5, 30, style=VERTICAL, source_crops=(CROP_816, PILLAR),
            ),
        ]
        for graph in graphs:
            covers = [part.strip() for part in graph.split(";") if "increase" in part]
            self.assertTrue(all(part.split("]")[0].endswith("_bgsrc") for part in covers), covers)

    def test_pillarbox_crop_fits_the_landscape_canvas(self):
        graph = build_song_filter_complex(**SONG_FRAMES, source_crop=PILLAR)
        self.assertTrue(graph.startswith(f"[0:v]crop=1440:1080:240:0,{FIT_1080},fps=30,"))

    def test_narrow_whole_frame_landscape_graphs_match_the_unknown_box_graphs(self):
        for box in ((0, 0, 2880, 2160), (0, 0, 3240, 2160)):
            self.assertEqual(
                build_song_filter_complex(**SONG_FRAMES, source_crop=box),
                build_song_filter_complex(**SONG_FRAMES),
            )
            self.assertEqual(
                build_transition_filter_complex(1920, 1080, "fade", 0.5, 30, source_crops=(box, box)),
                build_transition_filter_complex(1920, 1080, "fade", 0.5, 30),
            )

    def test_whole_frame_16_9_vertical_graph_fills_the_window_without_a_crop(self):
        graph = build_song_filter_complex(**VERTICAL_FRAMES, style=VERTICAL, source_crop=(0, 0, 1920, 1080))
        self.assertIn("[0:v]fps=30,", graph)
        self.assertIn("[s_fgsrc]scale=1080:608,setsar=1[s_fg]", graph)
        self.assertIn("[s_bg][s_fg]overlay=x=0:y=530:format=auto", graph)

    def test_whole_frame_4_3_vertical_graph_shows_the_backdrop_at_its_sides(self):
        graph = build_song_filter_complex(**VERTICAL_FRAMES, style=VERTICAL, source_crop=(0, 0, 2880, 2160))
        self.assertIn("[0:v]fps=30,", graph)
        self.assertIn("[s_fgsrc]scale=810:608,setsar=1[s_fg]", graph)
        self.assertIn("[s_bg][s_fg]overlay=x=134:y=530:format=auto", graph)

    def test_no_vertical_graph_pads_the_picture_with_a_flat_colour(self):
        crops = (None, (0, 0, 1920, 1080), (0, 0, 2880, 2160), (0, 0, 1080, 1080), CROP_816, PILLAR)
        graphs = [
            build_song_filter_complex(**VERTICAL_FRAMES, style=VERTICAL, source_crop=crop) for crop in crops
        ] + [
            build_transition_filter_complex(1080, 1920, "fade", 0.5, 30, style=VERTICAL, source_crops=(a, b))
            for a in crops for b in crops
        ]
        for graph in graphs:
            self.assertNotIn("pad=", graph)

    def test_unknown_box_vertical_graph_centres_the_fitted_picture(self):
        graph = build_song_filter_complex(**VERTICAL_FRAMES, style=VERTICAL)
        self.assertIn("[s_fgsrc]scale=1080:608:force_original_aspect_ratio=decrease,setsar=1[s_fg]", graph)
        self.assertIn("[s_bg][s_fg]overlay=x=(W-w)/2:y=530+(608-h)/2:format=auto", graph)

    def test_vertical_stack_keeps_the_full_width_of_a_wide_picture(self):
        graph = build_song_filter_complex(**VERTICAL_FRAMES, style=VERTICAL, source_crop=CROP_816)
        self.assertIn("[0:v]crop=1920:816:0:132,fps=30,", graph)
        self.assertIn("[s_fgsrc]scale=1080:460,setsar=1[s_fg]", graph)
        self.assertIn("[s_bg][s_fg]overlay=x=0:y=604:format=auto", graph)

    def test_vertical_stack_shows_the_backdrop_beside_a_narrow_picture(self):
        graph = build_song_filter_complex(**VERTICAL_FRAMES, style=VERTICAL, source_crop=PILLAR)
        self.assertIn("[s_fgsrc]scale=810:608,setsar=1[s_fg]", graph)
        self.assertIn("[s_bg][s_fg]overlay=x=134:y=530:format=auto", graph)

    def test_transition_crops_each_side_with_its_own_box(self):
        graph = build_transition_filter_complex(
            1920, 1080, "fade", 0.5, 30, source_crops=(PILLAR, CROP_816),
        )
        self.assertIn(
            f"[0:v]crop=1440:1080:240:0,{FIT_1080},fps=30,trim=end_frame=15,settb=1/30,setpts=PTS-STARTPTS,setsar=1[bgA]",
            graph,
        )
        self.assertIn(
            f"[1:v]{FIT_1080},fps=30,trim=end_frame=15,settb=1/30,setpts=PTS-STARTPTS,setsar=1[bgB]",
            graph,
        )
        vertical = build_transition_filter_complex(
            1080, 1920, "fade", 0.5, 30, style=VERTICAL, source_crops=(None, CROP_816),
        )
        self.assertIn("[1:v]crop=1920:816:0:132,fps=30,", vertical)
        self.assertIn("[b_bg][b_fg]overlay=x=0:y=604:", vertical)
        self.assertNotIn("[0:v]crop", vertical)


class FrameBorderTest(unittest.TestCase):
    def _alpha_rows(self, crop):
        img = overlay.build_frame_overlay_image(SHORTS, source_crop=crop)
        alpha = img.getchannel("A")
        return [y for y in range(img.height) if alpha.getpixel((540, y)) > 0]

    def test_full_frame_borders_frame_the_video_window(self):
        self.assertEqual(self._alpha_rows(None), [528, 529, 1138, 1139])
        self.assertEqual(self._alpha_rows((0, 0, 1920, 1080)), [528, 529, 1138, 1139])

    def test_full_frame_borders_are_unchanged(self):
        before = overlay.build_frame_overlay_image(SHORTS, source_crop=None)
        self.assertEqual(before.tobytes(), overlay.build_frame_overlay_image(SHORTS, source_crop=(0, 0, 1920, 1080)).tobytes())
        self.assertEqual(before.getchannel("A").getbbox(), (0, 528, 1080, 1140))

    def test_borders_hug_a_wide_picture(self):
        self.assertEqual(overlay.vertical_picture_rect(SHORTS, CROP_816), (0, 604, 1080, 460))
        self.assertEqual(self._alpha_rows(CROP_816), [602, 603, 1064, 1065])

    def test_borders_frame_all_four_edges_of_a_narrow_picture(self):
        box = (0, 0, 2880, 2160)
        self.assertEqual(overlay.vertical_picture_rect(SHORTS, box), (134, 530, 810, 608))
        alpha = overlay.build_frame_overlay_image(SHORTS, source_crop=box).getchannel("A")
        self.assertEqual(self._alpha_rows(box), [528, 529, 1138, 1139])
        self.assertEqual([x for x in range(1080) if alpha.getpixel((x, 800)) > 0], [132, 133, 944, 945])
        self.assertEqual([x for x in range(1080) if alpha.getpixel((x, 528)) > 0], list(range(132, 946)))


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

    def test_pillarbox_cropped_clip_scales_on_the_cpu(self):
        cmd = self._cmd(PILLAR)
        self.assertNotIn("-hwaccel", cmd)
        self.assertTrue(cmd[cmd.index("-filter_complex") + 1].startswith("[0:v]crop=1440:1080:240:0,"))

    def test_colour_matte_cropped_clip_scales_on_the_cpu(self):
        cmd = self._cmd(cinema_bars.PictureBox(CROP_816, black_bars=False))
        self.assertNotIn("-hwaccel", cmd)
        self.assertTrue(cmd[cmd.index("-filter_complex") + 1].startswith("[0:v]crop=1920:816:0:132,"))

    def test_full_frame_and_letterbox_clips_keep_the_gpu_scale(self):
        self.assertIn("-hwaccel", self._cmd(None))
        self.assertEqual(self._cmd(CROP_816), self._cmd(None))
        for box in ((0, 0, 1920, 1080), (0, 0, 2880, 2160), (0, 0, 3240, 2160)):
            self.assertEqual(self._cmd(box), self._cmd(None), box)

    def test_transition_cmd_passes_each_clip_crop(self):
        crops = {"a.mp4": PILLAR, "b.mp4": None}
        with mock.patch.object(encoding, "_cached_duration", return_value=15.0), \
                mock.patch.object(cinema_bars, "clip_picture_box", side_effect=crops.get):
            cmd = encoding._build_transition_cmd(None, "a.mp4", "b.mp4", 1920, 1080, 30, "fade", 0.5, "t.mp4")
        self.assertNotIn("-ss", cmd)
        graph = cmd[cmd.index("-filter_complex") + 1]
        self.assertIn(
            f"[0:v]crop=1440:1080:240:0,{FIT_1080},fps=30,trim=start_frame=435:end_frame=450,settb=1/30,setpts=PTS-STARTPTS,setsar=1[bgA]",
            graph,
        )
        self.assertIn(
            f"[1:v]{FIT_1080},fps=30,trim=end_frame=15,settb=1/30,setpts=PTS-STARTPTS,setsar=1[bgB]",
            graph,
        )


class TransitionFrameOverlayTest(unittest.TestCase):
    def _frames(self, crops, index_a=3, index_b=3):
        made = []

        def _fake_frame(style, **kwargs):
            made.append(kwargs)
            return mock.Mock()

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(encoding, "build_frame_overlay_image", side_effect=_fake_frame), \
                mock.patch.object(cinema_bars, "clip_picture_box", side_effect=crops.get), \
                mock.patch.object(encoding, "_run_ffmpeg", return_value=None):
            encoding.encode_transition(
                "a.mp4", "b.mp4", 1080, 1920, 30, f"{tmp}/t.mp4", style=SHORTS,
                item_index_a=index_a, item_index_b=index_b, total_items=5,
            )
        return made

    def test_clips_with_different_picture_rows_crossfade_their_borders(self):
        made = self._frames({"a.mp4": CROP_816, "b.mp4": None})
        self.assertEqual([m["source_crop"] for m in made], [CROP_816, None])
        self.assertEqual([m["item_index"] for m in made], [3, 3])

    def test_clips_with_the_same_picture_rect_share_one_frame_overlay(self):
        made = self._frames({"a.mp4": (0, 0, 1920, 1080), "b.mp4": (0, 0, 3840, 2160)})
        self.assertEqual(len(made), 1)

    def test_clips_with_the_same_rows_but_different_columns_crossfade_their_borders(self):
        made = self._frames({"a.mp4": (0, 0, 2880, 2160), "b.mp4": (0, 0, 1920, 1080)})
        self.assertEqual([m["source_crop"] for m in made], [(0, 0, 2880, 2160), (0, 0, 1920, 1080)])


if __name__ == "__main__":
    unittest.main()
