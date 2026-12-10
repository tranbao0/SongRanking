import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from . import context  # noqa: F401  (puts src/ on sys.path)

from render import bookends, encoding, overlay
from shared import config, render_meta, youtube_upload

_HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _make_piece(directory: Path, name: str, width: int, height: int, seed: int) -> encoding.SongPiece:
    raw = directory / f"raw_{name}.mp4"
    seg = directory / f"seg_{name}.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s={width}x{height}:r=30:d=1",
        "-f", "lavfi", "-i", f"anoisesrc=seed={seed}:r=48000:d=1",
        "-c:v", "libx264", "-c:a", "aac", str(raw),
    ], check=True)
    subprocess.run([
        "ffmpeg", "-v", "error", "-i", str(raw), "-an", "-frames:v", "30", "-c:v", "libx264", str(seg),
    ], check=True)
    return encoding.SongPiece(str(seg), str(raw), 0.0, 0.0)


def _write_tracklist(path: Path) -> Path:
    path.write_text(
        "rank,title,artist,url,start,end\n"
        "1,Song One,Artist A,https://youtu.be/aaaaaaaaaaa,30.00,45.00\n"
        "2,Song Two,Artist B,https://youtu.be/bbbbbbbbbbb,40.00,55.00\n"
        "3,Song Three,Artist C,https://youtu.be/ccccccccccc,50.00,65.00\n",
        encoding="utf-8",
    )
    return path


def _dry_run_description(video: Path, csv_path: Path, chart_name: str) -> str:
    result = youtube_upload.upload_video(
        video,
        title="Chart Upload",
        tracklist_csv=csv_path,
        chart_name=chart_name,
        target_date="2026-12-01",
        dry_run=True,
    )
    return result["body"]["snippet"]["description"]


@unittest.skipUnless(_HAS_FFMPEG, "ffmpeg required to write and read MP4 tags")
class CopiedCompilationChaptersTest(unittest.TestCase):
    """A copy of a compilation with no render_meta.json beside it gets the same chapters as the render folder file."""

    def _assert_copy_matches(self, chart_name: str, width: int, height: int, intro: float, expected: list[str]):
        with tempfile.TemporaryDirectory() as render_tmp, tempfile.TemporaryDirectory() as copy_tmp:
            render_dir = Path(render_tmp)
            payload = {
                "bookends_enabled": width > height,
                "intro_duration": intro,
                "intro_overlay_duration": intro,
                "outro_duration": 0.0,
                "first_song_rank": 1,
            }
            final = render_dir / "final_compilation.mp4"
            songs = [_make_piece(render_dir, str(i), width, height, i) for i in range(2)]
            encoding.concatenate_clips(
                songs, output_path=str(final), cw=width, ch=height, fps=30,
                metadata=render_meta.container_tags(payload),
            )
            render_meta.write_sidecar(render_dir, payload)
            copied = Path(copy_tmp) / f"{chart_name}-20261201.mp4"
            shutil.copyfile(final, copied)
            csv_path = _write_tracklist(Path(copy_tmp) / "tracklist.csv")

            self.assertEqual(render_meta.read_intro_duration(copied), intro)
            in_tree = _dry_run_description(final, csv_path, chart_name)
            from_copy = _dry_run_description(copied, csv_path, chart_name)
            self.assertEqual(from_copy, in_tree)
            chapter_times = [line.split(" ", 1)[0] for line in in_tree.splitlines() if line[:1].isdigit()]
            self.assertEqual(chapter_times, expected)

    def test_shorts_blur_fade_intro(self):
        # 9 s clips with a 0.4 s crossfade; Clip 1 also plays the 2.6 s lead-in.
        self._assert_copy_matches("kpop_released_today", 54, 96, 2.6, ["0:00", "0:11", "0:19"])

    def test_landscape_cold_open_intro(self):
        # 15 s clips with a 0.6 s crossfade, reverse order; the last-ranked song plays the 5.8 s cold open.
        self._assert_copy_matches("kpop_new_week", 96, 54, 5.8, ["0:00", "0:20", "0:34"])

    def test_copy_without_any_intro_source_fails_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plain = root / "plain.mp4"
            subprocess.run([
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=54x96:r=30:d=1",
                "-c:v", "libx264", str(plain),
            ], check=True)
            csv_path = _write_tracklist(root / "tracklist.csv")
            for chart_name in ("kpop_released_today", "kpop_new_week"):
                with self.subTest(chart=chart_name), self.assertRaisesRegex(ValueError, "Cannot place chapters"):
                    _dry_run_description(plain, csv_path, chart_name)


class StyleIntroMirrorTest(unittest.TestCase):
    def test_upload_intro_rule_matches_render_rule_for_every_template(self):
        templates = sorted(config.TEMPLATES_DIR.glob("*.json"))
        self.assertTrue(templates)
        for path in templates:
            style = json.loads(path.read_text(encoding="utf-8"))
            with self.subTest(template=path.name):
                self.assertEqual(
                    youtube_upload._style_has_intro(path),
                    overlay.is_vertical_stack(style) or bookends.is_bookends_enabled(style),
                )


if __name__ == "__main__":
    unittest.main()
