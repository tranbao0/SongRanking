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

from PIL import Image

from render import bookends, encoding, overlay, pipeline, thumbnail
from shared import config, render_meta, youtube_upload
from tests.test_render_meta import _color_clip, _measured_song_starts, _sampled_colors

_HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None

_YEARS = (2006, 2007, 2008)
_COLORS = ((230, 30, 30), (30, 200, 40), (40, 60, 230), (230, 220, 30), (220, 40, 220), (30, 210, 220))
_CLIP_DUR = 4.0
_CHORUS_AT = 20.0


def _style():
    style = copy.deepcopy(overlay.load_style(config.TEMPLATES_DIR / "style.json"))
    style["canvas"] = {"width": 320, "height": 180, "fps": 30}
    style["bookends"]["outro_duration"] = 3.0
    style["bookends"]["outro_audio_cache_path"] = str(Path(tempfile.gettempdir()) / "missing_outro_audio.m4a")
    return style


@unittest.skipUnless(_HAS_FFMPEG, "ffmpeg required to render and read the compilation")
class YearCardRenderTest(unittest.TestCase):
    """Two songs a year for three years, rendered like the 2006-2026 chart."""

    def _render(self, *, fail_rank=None, prior=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        raw_dir, clips_dir = root / "raw", root / "clips"
        raw_dir.mkdir()
        clips_dir.mkdir()
        colors_by_url = {}
        csv_path = root / "kpop_top10_by_year_2006_2026.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow([
                "rank", "title", "artist", "url", "start", "end", "last_views", "release_date",
                "chart_year", "year_rank",
            ])
            rank = 0
            for year in reversed(_YEARS):
                for year_rank in (1, 2):
                    rank += 1
                    vid = f"yearvid000{rank}"
                    url = f"https://www.youtube.com/watch?v={vid}"
                    colors_by_url[url] = _COLORS[rank - 1]
                    raw = _color_clip(raw_dir / f"{vid}_360p.mp4", _COLORS[rank - 1], _CLIP_DUR, 320, 180)
                    self.addCleanup(encoding._forget_duration, raw)
                    end = f"{_CHORUS_AT + _CLIP_DUR:.2f}"
                    with mock.patch.object(encoding, "RAW_CACHE_DIR", str(raw_dir)):
                        encoding.write_raw_window(raw, f"{_CHORUS_AT:.2f}", end)
                    writer.writerow([
                        rank, f"Song {year}-{year_rank}", "Artist", url, f"{_CHORUS_AT:.2f}", end,
                        1_000_000 - rank, f"{year}.03.01", year, year_rank,
                    ])

        self.lead_ins = {}
        self.card_years = []
        self.encodes = {}
        self.thumbnail_copies = []

        def fake_extended(rank, url, start, end, out_path, min_height=None):
            self.lead_ins[int(rank)] = (float(start), float(end))
            return _color_clip(Path(out_path), colors_by_url[url], float(end) - float(start), 320, 180)

        real_card = bookends.render_year_card_animation
        real_encode = pipeline.encode_song
        failed_once = []

        real_thumbnail_image = thumbnail.render_thumbnail_image

        def thumbnail_image(copy, *args, **kwargs):
            self.thumbnail_copies.append(copy)
            return real_thumbnail_image(copy, *args, **kwargs)

        self.transitions = []
        real_transition = pipeline.encode_transition

        def transition(*args, **kwargs):
            self.transitions.append(kwargs)
            return real_transition(*args, **kwargs)

        def card(year, *args, **kwargs):
            self.card_years.append(str(year))
            return real_card(year, *args, **kwargs)

        def encode(style, raw_clip, **kwargs):
            rank = int(kwargs["rank"])
            if rank == fail_rank and not failed_once:
                failed_once.append(rank)
                raise RuntimeError("encode failed")
            self.encodes[rank] = dict(kwargs, raw_clip=raw_clip)
            return real_encode(style, raw_clip, **kwargs)

        self.csv_path, self.out_dir = csv_path, clips_dir / csv_path.stem
        if prior:
            self.out_dir.mkdir()
            for name in ("final_compilation.mp4", render_meta.SIDECAR_NAME, "thumbnail.jpg"):
                (self.out_dir / name).write_bytes(f"prior {name}".encode())
        style = _style()
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(encoding, "RAW_CACHE_DIR", str(raw_dir)))
            stack.enter_context(mock.patch.object(pipeline, "CLIPS_DIR", str(clips_dir)))
            stack.enter_context(mock.patch.object(pipeline, "_select_backend", return_value=(lambda urls: {}, lambda *a, **k: [])))
            stack.enter_context(mock.patch.object(pipeline, "load_style", return_value=style))
            stack.enter_context(mock.patch.object(pipeline, "detect_render_backend", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "ensure_raw_quality", side_effect=lambda r, u, s, e, p, **kw: p))
            stack.enter_context(mock.patch.object(pipeline, "_clip_failure_reason", return_value=None))
            stack.enter_context(mock.patch.object(encoding, "download_extended_clip", side_effect=fake_extended))
            stack.enter_context(mock.patch.object(bookends, "render_year_card_animation", side_effect=card))
            stack.enter_context(mock.patch.object(pipeline, "encode_song", side_effect=encode))
            stack.enter_context(mock.patch.object(pipeline, "encode_transition", side_effect=transition))
            stack.enter_context(mock.patch.object(thumbnail, "render_thumbnail_image", side_effect=thumbnail_image))
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.run_pipeline(
                    csv_file=str(csv_path), offline=True, clip_duration=_CLIP_DUR, bookends=True,
                    download_workers=1, encode_workers=1,
                )
        return style, csv_path, clips_dir / csv_path.stem / "final_compilation.mp4"

    def _assert_chapters_on_song_starts(self, style, csv_path, final, chapter_ranks):
        fps = style["canvas"]["fps"]
        surviving = [rank for rank in range(6, 0, -1) if rank in self.encodes]
        measured = _measured_song_starts(
            final, 250, 30, fps, [_COLORS[rank - 1] for rank in surviving], style["transition"]["duration"],
        )
        recorded = render_meta.read_song_starts(final)
        self.assertEqual(sorted(recorded), sorted(surviving))
        for rank, seconds in zip(surviving, measured):
            self.assertAlmostEqual(recorded[rank], seconds, delta=2.0 / fps)
        lines = youtube_upload.build_tracklist_lines(csv_path, video_path=final)
        self.assertEqual(
            [line for line, _ in lines],
            [
                f"{youtube_upload.format_chapter_timestamp(recorded[rank])} {year}"
                for rank, year in zip(chapter_ranks, _YEARS)
            ],
        )
        return recorded

    def test_year_cards_open_each_later_year_and_chapters_match_the_file(self):
        style, csv_path, final = self._render()
        fps = style["canvas"]["fps"]
        transition = style["transition"]["duration"]
        card_frames = round(bookends.DEFAULT_YEAR_CARD_DURATION * fps)
        lead = (round(transition * fps) + card_frames) / fps

        self.assertEqual(self.card_years, ["2007", "2008"])
        self.assertEqual(sorted(self.lead_ins), [2, 4, 6])
        for rank in (2, 4):
            start, end = self.lead_ins[rank]
            self.assertAlmostEqual(_CHORUS_AT - start, lead, places=6)
            self.assertAlmostEqual(end, _CHORUS_AT + _CLIP_DUR, places=6)
            opener = self.encodes[rank]
            self.assertTrue(opener["intro_mov"].endswith(f"intro_year_rank{rank}.mov"))
            self.assertEqual(opener["intro_frames"], card_frames)
            self.assertAlmostEqual(opener["max_duration"], _CLIP_DUR + lead, places=6)
        self.assertTrue(self.encodes[6]["intro_mov"].endswith("intro_rank6.mov"))
        for rank in (1, 3, 5):
            self.assertNotIn("intro_mov", self.encodes[rank])
            self.assertEqual(self.encodes[rank]["max_duration"], _CLIP_DUR)
        for rank, encoded in self.encodes.items():
            self.assertEqual(encoded["chart_year"], str(_YEARS[(6 - rank) // 2]))
            self.assertEqual(encoded["year_rank"], str(2 - rank % 2))
            self.assertIs(encoded["narrow_backdrop"], True)
        # Five song crossfades and the crossfade into the outro.
        self.assertEqual(len(self.transitions), 6)
        for encoded in self.transitions:
            self.assertIs(encoded["narrow_backdrop"], True)

        recorded = self._assert_chapters_on_song_starts(style, csv_path, final, (6, 4, 2))
        # Each year opener runs its lead-in longer than the plain song after it.
        plain_gap = recorded[2] - recorded[3]
        for opener, after in ((4, 3), (2, 1)):
            self.assertAlmostEqual(recorded[after] - recorded[opener] - plain_gap, lead, delta=1.0 / fps)

        # The render saves the multi-year thumbnail beside the video, and the upload attaches it.
        self.assertEqual(len(self.thumbnail_copies), 1)
        copy = self.thumbnail_copies[0]
        self.assertEqual(copy.title_lines, ("TOP 10", "K-POP SONGS", "EVERY YEAR"))
        self.assertEqual(copy.date_label, "2006 - 2026")
        saved = final.parent / "thumbnail.jpg"
        with Image.open(saved) as image:
            self.assertEqual(image.size, (1280, 720))
        preview = youtube_upload.upload_video(final, title="Top 10", tracklist_csv=csv_path, dry_run=True)
        self.assertEqual(preview["thumbnail_path"], str(saved))

    def test_year_opener_encode_failure_stops_and_keeps_prior_outputs(self):
        for prior in (False, True):
            with self.subTest(prior=prior):
                with mock.patch.object(pipeline, "save_run_state") as save:
                    with self.assertRaises(RuntimeError) as raised:
                        self._render(fail_rank=4, prior=prior)
                save.assert_not_called()
                self.assertRegex(str(raised.exception), r"rank 4 \(\d{4} #\d\) Song \d{4}-\d by Artist: encode failed")
                outputs = {"final_compilation.mp4", render_meta.SIDECAR_NAME, "thumbnail.jpg"}
                present = {p.name for p in self.out_dir.iterdir()} & outputs if self.out_dir.exists() else set()
                self.assertEqual(present, outputs if prior else set())
                for name in present:
                    self.assertEqual((self.out_dir / name).read_bytes(), f"prior {name}".encode())


@unittest.skipUnless(_HAS_FFMPEG, "ffmpeg required to encode and read clips")
class NarrowClipBackdropTest(unittest.TestCase):
    """
    With narrow_backdrop, a 4:3 clip, alone or inside a 16:9 file with black
    side bars, fills the 16:9 canvas sides with its blur, and a 16:9 picture
    inside a 4:3 file with black bars fills the canvas width. Each piece keeps
    the frame count of the black-bar fit. Without the option the sides stay black.
    """

    def _clips(self, root):
        yellow = (230, 220, 30)
        narrow = _color_clip(root / "narrow_4x3.mp4", yellow, 4.5, 240, 180)
        wide = _color_clip(root / "wide_16x9.mp4", yellow, 4.5, 320, 180)
        pillared, letterboxed = root / "pillared_16x9.mp4", root / "letterboxed_4x3.mp4"
        for source, out, pad in ((narrow, pillared, "320:180:40:0"), (wide, letterboxed, "320:240:0:30")):
            subprocess.run([
                "ffmpeg", "-v", "error", "-y", "-i", source, "-vf", f"pad={pad}:black",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "copy", str(out),
            ], check=True)
        for clip in (narrow, str(pillared), str(letterboxed), wide):
            self.addCleanup(encoding._forget_duration, clip)
        return yellow, (narrow, str(pillared)), str(letterboxed), wide

    def _assert_sides(self, video, yellow, expected_frames, sides):
        # Row 120 is below the info bar, so both points show the footage.
        side, middle = _sampled_colors(video, 4, 120), _sampled_colors(video, 158, 120)
        self.assertEqual(len(side), expected_frames)
        for left, centre in zip(side, middle):
            if sides == "blur":
                self.assertGreater(sum(left), 120)
                self.assertLess(sum(left), sum(yellow) // 2)
            elif sides == "picture":
                self.assertLess(max(abs(c - y) for c, y in zip(left, yellow)), 24)
            else:
                self.assertLess(sum(left), 30)
            self.assertLess(max(abs(c - y) for c, y in zip(centre, yellow)), 24)

    def test_segment_and_transition_fill_the_sides(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        yellow, narrow_clips, letterboxed, wide = self._clips(root)
        style = _style()
        cases = [(clip, "blur") for clip in narrow_clips] + [(letterboxed, "picture")]
        for clip, sides in cases:
            for option in (False, True):
                with self.subTest(clip=Path(clip).name, narrow_backdrop=option):
                    out_dir = root / f"{Path(clip).stem}_{option}"
                    out_dir.mkdir()
                    seg = encoding.encode_song(
                        style, clip, rank=1, title=Path(clip).stem, artist="Artist", peak=1, entry_type="",
                        views=1000, release_date="2006.03.01", months_on_chart="", ranked=False,
                        head_trim=0.6, tail_trim=0.6, clips_dir=str(out_dir), narrow_backdrop=option,
                    )
                    self._assert_sides(seg, yellow, 99, sides if option else "black")
        plain = encoding.encode_transition(wide, wide, 320, 180, 30, str(root / "plain.mp4"), duration=0.6)
        for pair, sides in ((narrow_clips, "blur"), ((letterboxed, letterboxed), "picture")):
            for option in (False, True):
                with self.subTest(transition=Path(pair[0]).name, narrow_backdrop=option):
                    trans = encoding.encode_transition(
                        *pair, 320, 180, 30, str(root / f"trans_{Path(pair[0]).stem}_{option}.mp4"),
                        duration=0.6, narrow_backdrop=option,
                    )
                    self._assert_sides(trans, yellow, encoding._probe_frame_count(plain), sides if option else "black")


class LandscapeGraphPinTest(unittest.TestCase):
    """Without narrow_backdrop the landscape graphs match the black-bar fit of every other chart."""

    def test_song_graph(self):
        self.assertEqual(
            overlay.build_song_filter_complex(1920, 1080, 30, 300, 800, 10, 28, 260, 278),
            "[0:v]scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=black,"
            "fps=30,trim=end_frame=300,settb=1/30,setpts=PTS-STARTPTS,setsar=1[v0];\n"
            "[1:v]fps=30,settb=1/30,setpts=PTS-STARTPTS[ovhold];\n"
            "[2:v]fps=30,settb=1/30,setpts=PTS-STARTPTS+10[barin];\n"
            "[3:v]fps=30,settb=1/30,setpts=PTS-STARTPTS+260[barout];\n"
            "[v0][barin]overlay=x=0:y=800:eof_action=pass:format=auto[v1];\n"
            "[v1][ovhold]overlay=x=0:y=0:enable='between(n,28,259)':eof_action=pass:format=auto[v2];\n"
            "[v2][barout]overlay=x=0:y=800:eof_action=pass:format=auto[vout]",
        )

    def test_narrow_song_graph_with_intro(self):
        self.assertEqual(
            overlay.build_song_filter_complex(
                1920, 1080, 30, 300, 800, 10, 28, 260, 278, has_intro_overlay=True, intro_frames=75,
                video_fade_in_duration=0.5, source_crop=(240, 0, 1440, 1080),
            ),
            "[0:v]crop=1440:1080:240:0,scale=1920:1080:force_original_aspect_ratio=decrease,"
            "pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=black,fps=30,trim=end_frame=300,settb=1/30,"
            "setpts=PTS-STARTPTS,setsar=1,fade=t=in:st=0:d=0.500[vbase];\n"
            "[4:v]fps=30,settb=1/30,setpts=PTS-STARTPTS[introov];\n"
            "[vbase][introov]overlay=x=0:y=0:enable='between(n,0,74)':eof_action=pass:format=auto[v0];\n"
            "[1:v]fps=30,settb=1/30,setpts=PTS-STARTPTS[ovhold];\n"
            "[2:v]fps=30,settb=1/30,setpts=PTS-STARTPTS+10[barin];\n"
            "[3:v]fps=30,settb=1/30,setpts=PTS-STARTPTS+260[barout];\n"
            "[v0][barin]overlay=x=0:y=800:eof_action=pass:format=auto[v1];\n"
            "[v1][ovhold]overlay=x=0:y=0:enable='between(n,28,259)':eof_action=pass:format=auto[v2];\n"
            "[v2][barout]overlay=x=0:y=800:eof_action=pass:format=auto[vout]",
        )

    def test_transition_graph(self):
        self.assertEqual(
            overlay.build_transition_filter_complex(
                1920, 1080, "fade", 0.6, 30, source_crops=((0, 140, 1920, 800), (240, 0, 1440, 1080)),
            ),
            "[0:v]scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=black,"
            "fps=30,trim=end_frame=18,settb=1/30,setpts=PTS-STARTPTS,setsar=1[bgA];"
            "[1:v]crop=1440:1080:240:0,scale=1920:1080:force_original_aspect_ratio=decrease,"
            "pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=black,"
            "fps=30,trim=end_frame=18,settb=1/30,setpts=PTS-STARTPTS,setsar=1[bgB];"
            "[bgA][bgB]xfade=transition=fade:duration=0.6:offset=0,"
            "trim=end_frame=18,settb=1/30,setpts=PTS-STARTPTS[vout]",
        )


if __name__ == "__main__":
    unittest.main()
