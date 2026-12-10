import contextlib
import copy
import csv
import io
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from . import context  # noqa: F401  (puts src/ on sys.path)

from render import bookends, encoding, overlay, pipeline
from shared import config, render_meta, youtube_upload
from tests.test_audio_seams import _scaled_shorts_style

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


_SONG_COLORS = ((230, 30, 30), (30, 200, 40), (40, 60, 230))


def _color_clip(path: Path, color: tuple[int, int, int], duration: float, width: int, height: int) -> str:
    hex_color = "0x{:02x}{:02x}{:02x}".format(*color)
    subprocess.run([
        "ffmpeg", "-v", "error", "-y",
        "-f", "lavfi", "-i", f"color=c={hex_color}:s={width}x{height}:r=30:d={duration:.3f}",
        "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={duration:.3f}",
        "-af", "aformat=channel_layouts=stereo",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest", str(path),
    ], check=True)
    return str(path)


def _sampled_colors(video: Path, x: int, y: int) -> list[tuple[int, int, int]]:
    """Mean colour of a 4x4 patch at (x, y) in every frame."""
    out = subprocess.run([
        "ffmpeg", "-v", "error", "-i", str(video),
        "-vf", f"crop=4:4:{x}:{y},scale=1:1:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ], check=True, capture_output=True).stdout
    return [tuple(out[i:i + 3]) for i in range(0, len(out) - 2, 3)]


def _measured_song_starts(video: Path, x: int, y: int, fps: int, colors, transition: float) -> list[float]:
    """
    Seconds where each song's crossfade begins in the rendered file. Once the
    previous song's colour holds for 3 frames, the first of 3 frames in a row
    closer to the next song's colour is the crossfade midpoint. Runs of 3
    frames skip the intro overlay and its one-frame flashes.
    """
    def dist(a, b):
        return sum((p - q) ** 2 for p, q in zip(a, b))

    frames = _sampled_colors(video, x, y)
    starts = [0.0]
    frame = 0
    for prev, nxt in zip(colors, colors[1:]):
        while not all(dist(c, prev) < 3000 for c in frames[frame:frame + 3]):
            frame += 1
        while not all(dist(c, nxt) < dist(c, prev) for c in frames[frame:frame + 3]):
            frame += 1
        starts.append(frame / fps - transition / 2)
    return starts


@unittest.skipUnless(_HAS_FFMPEG, "ffmpeg required to render and read the compilation")
class RenderedSongStartsTest(unittest.TestCase):
    """Chapters from render_meta land where each song starts in the rendered file, with a Clip 1 lead-in."""

    def _render(self, style, *, clip_dur, raw_size, bookends_on):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        raw_dir, clips_dir = root / "raw", root / "clips"
        raw_dir.mkdir()
        clips_dir.mkdir()
        colors_by_url = {}
        csv_path = root / "one_off_chart.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["rank", "title", "artist", "url", "start", "end", "last_views", "release_date"])
            for idx, color in enumerate(_SONG_COLORS):
                vid = f"chapvid000{idx + 1}"
                url = f"https://www.youtube.com/watch?v={vid}"
                colors_by_url[url] = color
                raw = _color_clip(raw_dir / f"{vid}_360p.mp4", color, clip_dur, *raw_size)
                self.addCleanup(encoding._forget_duration, raw)
                with mock.patch.object(encoding, "RAW_CACHE_DIR", str(raw_dir)):
                    encoding.write_raw_window(raw, "20.00", f"{20 + clip_dur:.2f}")
                writer.writerow([
                    idx + 1, f"Song {idx + 1}", f"Artist {idx + 1}", url, "20.00", f"{20 + clip_dur:.2f}",
                    100_000 * (3 - idx), "2026.12.05",
                ])

        lead_ins = []

        def fake_extended(rank, url, start, end, out_path, min_height=None):
            lead_ins.append(float(end) - float(start))
            return _color_clip(Path(out_path), colors_by_url[url], float(end) - float(start), *raw_size)

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(encoding, "RAW_CACHE_DIR", str(raw_dir)))
            stack.enter_context(mock.patch.object(pipeline, "CLIPS_DIR", str(clips_dir)))
            stack.enter_context(mock.patch.object(pipeline, "_select_backend", return_value=(lambda urls: {}, lambda *a, **k: [])))
            stack.enter_context(mock.patch.object(pipeline, "load_style", return_value=style))
            stack.enter_context(mock.patch.object(pipeline, "detect_render_backend", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "ensure_raw_quality", side_effect=lambda r, u, s, e, p, **kw: p))
            stack.enter_context(mock.patch.object(pipeline, "_clip_failure_reason", return_value=None))
            stack.enter_context(mock.patch.object(encoding, "download_extended_clip", side_effect=fake_extended))
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.run_pipeline(
                    csv_file=str(csv_path), offline=True, clip_duration=clip_dur, bookends=bookends_on,
                    download_workers=1, encode_workers=1,
                )
        self.assertEqual(len(lead_ins), 1)
        run_dir = clips_dir / csv_path.stem
        return root, csv_path, run_dir / "final_compilation.mp4"

    def _assert_chapters_match_render(self, style, *, clip_dur, raw_size, bookends_on, sample_xy):
        root, csv_path, final = self._render(style, clip_dur=clip_dur, raw_size=raw_size, bookends_on=bookends_on)
        meta = json.loads((final.parent / render_meta.SIDECAR_NAME).read_text(encoding="utf-8"))
        self.assertGreater(meta["intro_duration"], 1.0)

        fps = style["canvas"]["fps"]
        transition = style["transition"]["duration"]
        # Playback counts down from rank 3 to rank 1.
        colors = list(reversed(_SONG_COLORS))
        measured = _measured_song_starts(final, *sample_xy, fps, colors, transition)
        recorded = render_meta.read_song_starts(final)
        self.assertEqual(sorted(recorded), [1, 2, 3])
        for rank, seconds in zip((3, 2, 1), measured):
            self.assertAlmostEqual(recorded[rank], seconds, delta=2.0 / fps)

        copied = root / "copy" / "one_off_chart-20261210.mp4"
        copied.parent.mkdir()
        shutil.copyfile(final, copied)
        expected = [f"{youtube_upload.format_chapter_timestamp(t)} {rank}." for t, rank in zip(measured, (3, 2, 1))]
        for video in (final, copied):
            with self.subTest(video=video.parent.name):
                self.assertEqual(render_meta.read_song_starts(video), recorded)
                lines = youtube_upload.build_tracklist_lines(csv_path, video_path=video)
                self.assertEqual([line.split(" Artist")[0] for line, _ in lines], expected)

    def test_shorts_chapters_follow_the_rendered_lead_in(self):
        style = _scaled_shorts_style()
        top, height = style["video_frame"]["y"], style["video_frame"]["height"]
        self._assert_chapters_match_render(
            style, clip_dur=3.0, raw_size=(320, 180), bookends_on=None,
            sample_xy=(style["canvas"]["width"] // 2, top + height // 2),
        )

    def test_landscape_chapters_follow_the_rendered_cold_open(self):
        style = copy.deepcopy(overlay.load_style(config.TEMPLATES_DIR / "style.json"))
        style["canvas"] = {"width": 320, "height": 180, "fps": 30}
        style["bookends"]["outro_duration"] = 3.0
        style["bookends"]["outro_audio_cache_path"] = str(Path(tempfile.gettempdir()) / "missing_outro_audio.m4a")
        self._assert_chapters_match_render(
            style, clip_dur=4.0, raw_size=(320, 180), bookends_on=True, sample_xy=(150, 30),
        )

    def test_song_that_failed_to_render_gets_no_chapter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "final_compilation.mp4"
            video.write_bytes(b"0" * 64)
            render_meta.write_sidecar(root, {"intro_duration": 2.6, "song_starts": {"3": 0.0, "1": 8.2}})
            csv_path = _write_tracklist(root / "tracklist.csv")
            lines = youtube_upload.build_tracklist_lines(csv_path, video_path=video)
            self.assertEqual(
                [line for line, _ in lines],
                ["0:00 3. Artist C - Song Three", "0:08 1. Artist A - Song One"],
            )

    def test_uploader_rejects_a_csv_without_a_rendered_rank(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "final_compilation.mp4"
            video.write_bytes(b"0" * 64)
            render_meta.write_sidecar(root, {"intro_duration": 2.6, "song_starts": {"4": 0.0, "1": 8.2}})
            csv_path = _write_tracklist(root / "tracklist.csv")
            with self.assertRaisesRegex(ValueError, r"ranks \[4\] that are not active"):
                youtube_upload.build_tracklist_lines(csv_path, video_path=video)

    def test_one_off_csv_without_recorded_starts_fails_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "final_compilation.mp4"
            video.write_bytes(b"0" * 64)
            render_meta.write_sidecar(root, {"intro_duration": 2.6})
            csv_path = _write_tracklist(root / "tracklist.csv")
            with self.assertRaisesRegex(ValueError, "clip length and crossfade are unknown"):
                youtube_upload.build_tracklist_lines(csv_path, video_path=video)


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
