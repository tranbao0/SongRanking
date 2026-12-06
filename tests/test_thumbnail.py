import contextlib
import csv
import io
import json
import os
import shutil
import subprocess
import tempfile
import types
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

from PIL import Image, ImageDraw

from . import context  # noqa: F401
import run
from render import encoding, pipeline, thumbnail
from shared import youtube_upload

_HAS_FFMPEG = shutil.which("ffmpeg") is not None


def _make_pattern_image(w: int, h: int, bg: tuple[int, int, int], accent: tuple[int, int, int]) -> Image.Image:
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)
    for x in range(0, w, 32):
        draw.line((x, 0, x, h), fill=accent, width=4)
    for y in range(0, h, 32):
        draw.line((0, y, w, y), fill=accent, width=4)
    draw.ellipse((w // 4, h // 4, (3 * w) // 4, (3 * h) // 4), fill=accent)
    return img


def _make_http_error(status: int, reason: str = "Forbidden", content: bytes = b"{}"):
    from googleapiclient.errors import HttpError

    resp = types.SimpleNamespace(status=status, reason=reason)
    return HttpError(resp, content)


class _FakeStream:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class _FakeMediaFileUpload:
    instances = []

    def __init__(self, filename, mimetype=None, chunksize=None, resumable=False):
        self.filename = filename
        self.mimetype = mimetype
        self.chunksize = chunksize
        self.resumable = resumable
        self._stream = _FakeStream()
        self.__class__.instances.append(self)

    def stream(self):
        return self._stream


class ThumbnailPresetsAndSelectionTest(unittest.TestCase):
    def test_chart_presets_kpop_new_week_alltime_top_year_and_gainers(self):
        ref = date(2026, 12, 5)
        week_rows = [
            {"rank": "1", "url": "https://youtu.be/aaaaaaaaaaa", "release_date": "2026.12.04", "last_views": "1000"},
            {"rank": "2", "url": "https://youtu.be/bbbbbbbbbbb", "release_date": "2026.11.28", "last_views": "5000"},
            {"rank": "3", "url": "https://youtu.be/ccccccccccc", "release_date": "2026.12.01", "last_views": "2000"},
        ]
        c_week = thumbnail.resolve_chart_copy("kpop_new_week", week_rows, reference_date=ref)
        self.assertEqual(c_week.kicker, "WEEKLY CHART")
        self.assertEqual(c_week.title_lines, ("NEW", "K-POP", "SONGS"))
        self.assertEqual(c_week.date_label, "NOV 28 - DEC 4")
        self.assertEqual(c_week.subtitle, "3 OFFICIAL RELEASES")

        # kpop_alltime uses actual len(rows) when < 200, and TOP 200 when >= 200.
        c_all_small = thumbnail.resolve_chart_copy("kpop_alltime", week_rows, reference_date=ref)
        self.assertEqual(c_all_small.kicker, "ALL-TIME CHART")
        self.assertEqual(c_all_small.title_lines, ("TOP 3", "K-POP", "SONGS"))
        self.assertEqual(c_all_small.date_label, "DECEMBER 2026")
        self.assertEqual(c_all_small.subtitle, "MOST VIEWED ALL-TIME")

        big_rows = [
            {"rank": str(i + 1), "url": f"https://youtu.be/vid{i:08d}", "last_views": str(10000 - i)}
            for i in range(205)
        ]
        c_all_200 = thumbnail.resolve_chart_copy("kpop_alltime", big_rows, reference_date=ref)
        self.assertEqual(c_all_200.title_lines, ("TOP 200", "K-POP", "SONGS"))

        c_year = thumbnail.resolve_chart_copy("kpop_top_year", week_rows, reference_date=ref)
        self.assertEqual(c_year.kicker, "YEARLY CHART")
        self.assertEqual(c_year.title_lines, ("TOP 100", "THIS", "YEAR"))
        self.assertEqual(c_year.date_label, "DECEMBER 2026")
        self.assertEqual(c_year.subtitle, "LAST 365 DAYS")

        c_gain = thumbnail.resolve_chart_copy("kpop_weekly_gainers", week_rows, reference_date=ref)
        self.assertEqual(c_gain.kicker, "TRENDING CHART")
        self.assertEqual(c_gain.title_lines, ("WEEKLY", "TOP", "GAINERS"))
        self.assertEqual(c_gain.date_label, "NOV 29 - DEC 5")
        self.assertEqual(c_gain.subtitle, "3 FASTEST RISING")

        # Generic fallback for other 16:9 chart names.
        c_other = thumbnail.resolve_chart_copy("global_pop_hits", week_rows, reference_date=ref)
        self.assertEqual(c_other.kicker, "MUSIC CHART")
        self.assertEqual(c_other.title_lines, ("GLOBAL", "POP", "HITS"))
        self.assertEqual(c_other.date_label, "DECEMBER 2026")
        self.assertEqual(c_other.subtitle, "3 FEATURED SONGS")

    def test_select_triptych_songs_sorts_by_views_and_deduplicates_video_id(self):
        rows = [
            {"rank": "1", "url": "https://www.youtube.com/watch?v=id111111111", "last_views": "15000"},
            {"rank": "2", "url": "https://www.youtube.com/watch?v=id222222222", "last_views": "9500000"},
            {"rank": "3", "url": "https://youtu.be/id222222222", "last_views": "9400000"},
            {"rank": "4", "url": "https://www.youtube.com/watch?v=id333333333", "last_views": "4200000"},
            {"rank": "5", "url": "https://www.youtube.com/watch?v=id444444444", "last_views": "800000"},
            {"rank": "", "url": "https://www.youtube.com/watch?v=inactive999", "last_views": "999999999"},
        ]
        chosen = thumbnail.select_triptych_songs(rows, limit=3)
        self.assertEqual(
            [s["_video_id"] for s in chosen],
            ["id222222222", "id333333333", "id444444444"],
        )


class ThumbnailImageProcessingTest(unittest.TestCase):
    def test_trim_cinema_bars_removes_letterbox_and_pillarbox(self):
        img = Image.new("RGB", (1280, 720), (0, 0, 0))
        inner = _make_pattern_image(1280, 520, (180, 90, 60), (240, 210, 120))
        img.paste(inner, (0, 100))

        trimmed = thumbnail.trim_cinema_bars(img)
        self.assertEqual(trimmed.width, 1280)
        self.assertLessEqual(trimmed.height, 520)
        self.assertGreaterEqual(trimmed.height, 512)

        # Pillarboxed 4:3 inside 16:9.
        pillar = Image.new("RGB", (1280, 720), (0, 0, 0))
        center = _make_pattern_image(960, 720, (50, 140, 200), (230, 230, 240))
        pillar.paste(center, (160, 0))
        trimmed_p = thumbnail.trim_cinema_bars(pillar)
        self.assertLessEqual(trimmed_p.width, 960)
        self.assertGreaterEqual(trimmed_p.width, 952)
        self.assertEqual(trimmed_p.height, 720)

        # All-black frame must not collapse.
        black = Image.new("RGB", (640, 360), (0, 0, 0))
        kept = thumbnail.trim_cinema_bars(black)
        self.assertEqual(kept.size, (640, 360))

    def test_detect_subject_focus_x_tracks_left_and_right_subjects_and_panel1_clears_diagonal(self):
        def _portrait_at(cx_frac: float) -> Image.Image:
            # Smooth dark bokeh background with a sharp skin-toned portrait subject at cx_frac.
            img = Image.new("RGB", (640, 360), (24, 28, 42))
            draw = ImageDraw.Draw(img)
            cx = int(round(640 * cx_frac))
            cy = 140
            # Warm human skin-tone oval + crisp dark eye/brow/mouth contrast features.
            draw.ellipse((cx - 48, cy - 60, cx + 48, cy + 60), fill=(215, 165, 138))
            draw.ellipse((cx - 24, cy - 18, cx - 8, cy - 6), fill=(35, 25, 22))
            draw.ellipse((cx + 8, cy - 18, cx + 24, cy - 6), fill=(35, 25, 22))
            draw.rectangle((cx - 18, cy + 18, cx + 18, cy + 28), fill=(150, 65, 65))
            return img

        left_fx = thumbnail._detect_subject_focus_x(_portrait_at(0.26), target_w_frac=0.22)
        right_fx = thumbnail._detect_subject_focus_x(_portrait_at(0.74), target_w_frac=0.22)
        flat_fx = thumbnail._detect_subject_focus_x(Image.new("RGB", (640, 360), (90, 95, 110)))

        self.assertLess(left_fx, 0.38)
        self.assertGreater(right_fx, 0.62)
        self.assertAlmostEqual(flat_fx, 0.50, delta=0.02)

        # Panel 1 should bias its subject center clear of the angled cyan diagonal edge (~x=619, >58% of strip).
        marker_img = Image.new("RGB", (1280, 720), (20, 30, 50))
        draw = ImageDraw.Draw(marker_img)
        # Bright magenta vertical subject stripe with crisp skin-tone portrait right at x=0.50.
        draw.ellipse((640 - 40, 200 - 40, 640 + 40, 200 + 40), fill=(225, 175, 145))
        draw.rectangle((632, 160, 648, 240), fill=(255, 0, 255))

        copy = thumbnail.resolve_chart_copy("kpop_new_week", [{"rank": "1", "release_date": "2026.12.01"}])
        rendered, _ = thumbnail.render_thumbnail_image(copy, [marker_img, marker_img, marker_img])

        # Locate where the magenta subject marker landed inside Panel 1 (x in 505..731, y=200).
        diag_right = int(round(thumbnail.slab_right_x(200) + thumbnail.CYAN_EDGE_WIDTH / 2.0))
        magenta_xs = [
            x for x in range(diag_right + 2, 730)
            if rendered.getpixel((x, 200))[0] > 200
            and rendered.getpixel((x, 200))[1] < 60
            and rendered.getpixel((x, 200))[2] > 200
        ]
        self.assertTrue(magenta_xs, "expected Panel 1 subject marker to be visible right of diagonal edge")
        subject_center_x = sum(magenta_xs) / len(magenta_xs)
        # Raw Panel 1 midpoint is (452 + 733) / 2 = 592.5; visible center is ~619 (> 605).
        self.assertGreater(subject_center_x, 605.0)
        self.assertLess(subject_center_x, 635.0)

    def test_score_frame_prefers_sharp_lit_frame_over_black_or_flat(self):
        black = Image.new("RGB", (640, 360), (4, 4, 4))
        flat_mid = Image.new("RGB", (640, 360), (120, 120, 120))
        sharp = _make_pattern_image(640, 360, (90, 60, 140), (240, 200, 90))

        s_black = thumbnail.score_frame(black)
        s_flat = thumbnail.score_frame(flat_mid)
        s_sharp = thumbnail.score_frame(sharp)
        self.assertGreater(s_sharp, s_flat)
        self.assertGreater(s_flat, s_black)

    @unittest.skipUnless(_HAS_FFMPEG, "ffmpeg is required for frame extraction test")
    def test_extract_best_frame_skips_black_fades_and_picks_bright_middle(self):
        with tempfile.TemporaryDirectory() as tmp:
            clip_path = Path(tmp) / "sample.mp4"
            # 1s black -> 2s colorful smptebars -> 1s black.
            subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-y",
                    "-f", "lavfi", "-i", "color=c=black:s=320x180:d=1:r=10",
                    "-f", "lavfi", "-i", "smptebars=s=320x180:d=2:r=10",
                    "-f", "lavfi", "-i", "color=c=black:s=320x180:d=1:r=10",
                    "-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]",
                    "-map", "[v]", "-c:v", "libx264", "-preset", "ultrafast",
                    "-pix_fmt", "yuv420p", str(clip_path),
                ],
                check=True,
            )
            frame = thumbnail.extract_best_frame(clip_path)
            self.assertIsNotNone(frame)
            mean_luma = sum(frame.convert("L").tobytes()) / (frame.width * frame.height)
            self.assertGreater(mean_luma, 50.0)


class ThumbnailRenderAndLayoutTest(unittest.TestCase):
    def test_render_dimensions_jpeg_size_and_panel_fallbacks(self):
        copy = thumbnail.resolve_chart_copy(
            "kpop_new_week",
            [
                {"rank": "1", "release_date": "2026.11.28"},
                {"rank": "2", "release_date": "2026.12.04"},
            ],
            reference_date=date(2026, 12, 5),
        )
        p1 = _make_pattern_image(1280, 720, (200, 80, 60), (250, 210, 120))
        p2 = _make_pattern_image(1280, 720, (60, 160, 200), (235, 245, 255))
        p3 = _make_pattern_image(1280, 720, (90, 180, 110), (245, 230, 140))

        with tempfile.TemporaryDirectory() as tmp:
            for count, panels in ((0, []), (1, [p1]), (2, [p1, p2]), (3, [p1, p2, p3])):
                img, boxes = thumbnail.render_thumbnail_image(copy, panels)
                self.assertEqual(img.size, (1280, 720))
                self.assertIn("title_0", boxes)
                self.assertIn("date_badge", boxes)

                out = Path(tmp) / f"thumb_{count}.jpg"
                thumbnail.save_thumbnail_jpeg(img, out)
                size_bytes = out.stat().st_size
                self.assertGreater(size_bytes, 10_000)
                self.assertLessEqual(size_bytes, thumbnail.MAX_THUMBNAIL_BYTES)
                with Image.open(out) as reopened:
                    self.assertEqual(reopened.format, "JPEG")
                    self.assertEqual(reopened.size, (1280, 720))

                # 3-panel triptych has dark vertical dividers near x=733 and x=1006.
                if count == 3:
                    for div_x in (733, 1006):
                        px = img.getpixel((div_x, 360))
                        self.assertLess(max(px), 25, f"expected dark divider at x={div_x}, got {px}")
                elif count == 2:
                    px = img.getpixel((870, 360))
                    self.assertLess(max(px), 25)
                elif count == 1:
                    # No divider at x=733 when only 1 panel fills the right side.
                    px = img.getpixel((733, 360))
                    self.assertGreater(max(px), 40)

    def test_long_text_auto_shrinks_strictly_left_of_cyan_diagonal_edge(self):
        long_copy = thumbnail.ThumbnailCopy(
            kicker="EXTRAORDINARILY LONG WEEKLY BROADCAST CHART KICKER LABEL",
            title_lines=(
                "SUPERLONGHEADLINEWORDONE",
                "K-POP INTERNATIONAL SPECIAL",
                "COMPILATION ARCHIVE EDITION",
            ),
            date_label="NOVEMBER 28 - DECEMBER 4, 2026 SPECIAL",
            subtitle="999 OFFICIAL MUSIC VIDEO RELEASES THIS WEEK",
        )
        panel = _make_pattern_image(1280, 720, (190, 90, 70), (245, 225, 160))
        img, boxes = thumbnail.render_thumbnail_image(long_copy, [panel, panel, panel])

        for key, (x0, y0, x1, y1) in boxes.items():
            inner_cyan_x = thumbnail.slab_right_x(y1) - (thumbnail.CYAN_EDGE_WIDTH / 2.0)
            self.assertGreaterEqual(x0, thumbnail.GOLD_SPINE_WIDTH + 20, key)
            self.assertLessEqual(
                x1,
                inner_cyan_x - 16,
                f"{key} box right edge {x1} intruded too close to diagonal cyan edge {inner_cyan_x:.1f}",
            )

        # Spot-check that the cyan diagonal strip remains clean Broadcast Cyan.
        for sample_y in (120, 360, 600):
            cx = int(round(thumbnail.slab_right_x(sample_y)))
            r, g, b = img.getpixel((cx, sample_y))
            self.assertLess(r, 40)
            self.assertGreater(g, 190)
            self.assertGreater(b, 210)

    def test_encode_thumbnail_jpeg_respects_size_ceiling(self):
        # High-frequency noise image forces JPEG compression to step down when max_bytes is tight.
        noisy = Image.effect_noise((1280, 720), 100).convert("RGB")
        payload = thumbnail.encode_thumbnail_jpeg(noisy, quality=94, max_bytes=350_000)
        self.assertLessEqual(len(payload), 350_000)


class ThumbnailPipelineAndCliTest(unittest.TestCase):
    def test_cli_thumbnail_subcommand_generates_jpeg_without_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_path = tmp_path / "kpop_alltime.csv"
            out_path = tmp_path / "out_thumb.jpg"
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=["rank", "title", "artist", "url", "release_date", "last_views"],
                )
                writer.writeheader()
                writer.writerow({
                    "rank": "1",
                    "title": "Song A",
                    "artist": "Artist A",
                    "url": "https://www.youtube.com/watch?v=vidAAAAAAAA",
                    "release_date": "2026.12.01",
                    "last_views": "5000000",
                })

            stdout = io.StringIO()
            with mock.patch("sys.argv", [
                "run.py", "thumbnail",
                "--chart", "kpop_alltime",
                "--csv", str(csv_path),
                "--output", str(out_path),
                "--no-remote",
            ]), mock.patch.object(
                run, "ensure_yt_dlp_up_to_date",
                side_effect=AssertionError("thumbnail command should skip yt-dlp check"),
            ), mock.patch.object(
                thumbnail, "fetch_youtube_thumbnail",
                side_effect=AssertionError("--no-remote should skip remote fetch"),
            ), mock.patch.object(
                encoding, "RAW_CACHE_DIR", str(tmp_path / "empty_raw"),
            ), contextlib.redirect_stdout(stdout):
                run.main()

            self.assertTrue(out_path.is_file())
            self.assertLessEqual(out_path.stat().st_size, thumbnail.MAX_THUMBNAIL_BYTES)
            with Image.open(out_path) as img:
                self.assertEqual(img.size, (1280, 720))
            self.assertIn("Thumbnail saved ->", stdout.getvalue())

    def test_pipeline_generates_thumbnail_for_landscape_and_skips_vertical_stack(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clips_dir = root / "clips"
            raw_dir = root / "raw"
            clips_dir.mkdir()
            raw_dir.mkdir()
            csv_path = root / "songs.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "rank", "title", "artist", "url", "peak", "is_new_entry",
                        "start", "end", "years_on_chart", "release_date",
                        "last_views", "last_rank", "views_baseline", "views_baseline_at",
                    ],
                )
                writer.writeheader()
                writer.writerow({
                    "rank": "1",
                    "title": "Song 1",
                    "artist": "Artist 1",
                    "url": "https://www.youtube.com/watch?v=abc12345678",
                    "peak": "1",
                    "is_new_entry": "false",
                    "start": "00:01:00",
                    "end": "00:01:15",
                    "years_on_chart": "1",
                    "release_date": "2026.12.01",
                    "last_views": "100000",
                    "last_rank": "1",
                    "views_baseline": "100000",
                    "views_baseline_at": "2026-12-01",
                })

            def _run_with_style(style_dict, thumb_side_effect=None):
                out_buf = io.StringIO()
                with contextlib.ExitStack() as stack:
                    stack.enter_context(mock.patch.object(encoding, "RAW_CACHE_DIR", str(raw_dir)))
                    stack.enter_context(mock.patch.object(pipeline, "CLIPS_DIR", str(clips_dir)))
                    stack.enter_context(mock.patch.object(pipeline, "_select_backend", return_value=(lambda urls: {}, lambda *a, **k: [])))
                    stack.enter_context(mock.patch.object(pipeline, "load_style", return_value=style_dict))
                    stack.enter_context(mock.patch.object(pipeline, "detect_hw_encoder", return_value=None))
                    stack.enter_context(mock.patch.object(pipeline, "cached_clip", return_value=None))
                    stack.enter_context(mock.patch.object(pipeline, "pick_clip", return_value=(60.0, 75.0)))
                    stack.enter_context(mock.patch.object(pipeline, "download_song", return_value="fake_raw.mp4"))
                    stack.enter_context(mock.patch.object(pipeline, "_clip_failure_reason", return_value=None))
                    stack.enter_context(mock.patch.object(pipeline, "encode_song", return_value="seg_1.mp4"))
                    stack.enter_context(mock.patch.object(pipeline, "concatenate_clips"))
                    stack.enter_context(mock.patch.object(pipeline, "save_run_state"))
                    if thumb_side_effect is not None:
                        stack.enter_context(mock.patch.object(thumbnail, "generate_chart_thumbnail", side_effect=thumb_side_effect))
                    with contextlib.redirect_stdout(out_buf):
                        pipeline.run_pipeline(
                            csv_file=str(csv_path),
                            offline=True,
                            download_workers=1,
                            encode_workers=1,
                        )
                return out_buf.getvalue()

            thumb_file = clips_dir / "songs" / "thumbnail.jpg"

            # 1. Landscape layout generates thumbnail.jpg.
            _run_with_style({
                "canvas": {"width": 1920, "height": 1080, "fps": 30},
                "transition": {"duration": 1.0},
            })
            self.assertTrue(thumb_file.is_file())
            thumb_file.unlink()

            # 2. Vertical stack (Shorts) skips thumbnail.jpg.
            _run_with_style({
                "layout": "vertical_stack",
                "canvas": {"width": 1080, "height": 1920, "fps": 30},
                "transition": {"duration": 0.6},
            })
            self.assertFalse(thumb_file.exists())

            # 3. Thumbnail failure logs warning without breaking pipeline completion.
            output = _run_with_style(
                {
                    "canvas": {"width": 1920, "height": 1080, "fps": 30},
                    "transition": {"duration": 1.0},
                },
                thumb_side_effect=RuntimeError("simulated disk error"),
            )
            self.assertIn("WARNING - Thumbnail generation failed: simulated disk error", output)


class UploadThumbnailIntegrationTest(unittest.TestCase):
    def _make_files(self, tmp_dir: Path) -> tuple[Path, Path]:
        video = tmp_dir / "video.mp4"
        video.write_bytes(b"0" * 512)
        thumb = tmp_dir / "thumb.jpg"
        Image.new("RGB", (64, 36), (19, 36, 94)).save(thumb, format="JPEG")
        return video, thumb

    def test_validate_thumbnail_file_rejects_bad_format_and_oversize(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing = root / "nope.jpg"
            with self.assertRaises(FileNotFoundError):
                youtube_upload.validate_thumbnail_file(missing)

            bad_ext = root / "thumb.gif"
            bad_ext.write_bytes(b"GIF89a")
            with self.assertRaises(ValueError):
                youtube_upload.validate_thumbnail_file(bad_ext)

            empty = root / "empty.png"
            empty.write_bytes(b"")
            with self.assertRaises(ValueError):
                youtube_upload.validate_thumbnail_file(empty)

            huge = root / "huge.jpg"
            huge.write_bytes(b"x" * (youtube_upload.MAX_THUMBNAIL_BYTES + 1))
            with self.assertRaises(ValueError):
                youtube_upload.validate_thumbnail_file(huge)

    def test_upload_dry_run_includes_thumbnail_metadata_and_cli_passes_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            video, thumb = self._make_files(Path(tmp))
            result = youtube_upload.upload_video(
                video,
                title="Test Chart",
                thumbnail_path=thumb,
                dry_run=True,
            )
            self.assertTrue(result["dry_run"])
            self.assertEqual(result["thumbnail_path"], str(thumb))
            self.assertEqual(result["thumbnail_bytes"], thumb.stat().st_size)

            # Verify CLI `--thumbnail` flag wires through cleanly.
            stdout = io.StringIO()
            with mock.patch("sys.argv", [
                "run.py", "upload", str(video),
                "--title", "Test Chart",
                "--thumbnail", str(thumb),
                "--dry-run",
            ]), contextlib.redirect_stdout(stdout):
                run.main()
            payload = json.loads(stdout.getvalue())
            self.assertEqual(payload["thumbnail_path"], str(thumb))
            self.assertEqual(payload["thumbnail_bytes"], thumb.stat().st_size)

    def test_upload_calls_thumbnails_set_and_handles_403_non_fatally(self):
        with tempfile.TemporaryDirectory() as tmp:
            video, thumb = self._make_files(Path(tmp))

            def _make_service(thumb_exc=None):
                insert_req = mock.MagicMock()
                insert_req.next_chunk.return_value = (None, {"id": "vidOK123456"})
                thumb_req = mock.MagicMock()
                if thumb_exc is not None:
                    thumb_req.execute.side_effect = thumb_exc
                else:
                    thumb_req.execute.return_value = {"items": []}

                service = mock.MagicMock()
                service.videos.return_value.insert.return_value = insert_req
                service.thumbnails.return_value.set.return_value = thumb_req
                return service, thumb_req

            # Success case.
            _FakeMediaFileUpload.instances.clear()
            svc_ok, thumb_req_ok = _make_service()
            with mock.patch("googleapiclient.http.MediaFileUpload", _FakeMediaFileUpload), \
                 contextlib.redirect_stdout(io.StringIO()):
                res_ok = youtube_upload.upload_video(
                    video,
                    title="Success Chart",
                    thumbnail_path=thumb,
                    youtube_service=svc_ok,
                )
            self.assertEqual(res_ok["video_id"], "vidOK123456")
            self.assertEqual(res_ok["url"], "https://youtu.be/vidOK123456")
            self.assertTrue(res_ok["thumbnail_set"])
            svc_ok.thumbnails.return_value.set.assert_called_once()
            call_kwargs = svc_ok.thumbnails.return_value.set.call_args.kwargs
            self.assertEqual(call_kwargs["videoId"], "vidOK123456")
            self.assertEqual(call_kwargs["media_body"].mimetype, "image/jpeg")
            self.assertTrue(call_kwargs["media_body"].stream().closed)
            thumb_req_ok.execute.assert_called_once()

            # HTTP 403 case: non-fatal warning, video_id/url still returned.
            _FakeMediaFileUpload.instances.clear()
            svc_403, _ = _make_service(thumb_exc=_make_http_error(403, "Forbidden"))
            stderr_buf = io.StringIO()
            with mock.patch("googleapiclient.http.MediaFileUpload", _FakeMediaFileUpload), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 contextlib.redirect_stderr(stderr_buf):
                res_403 = youtube_upload.upload_video(
                    video,
                    title="Unverified Channel Chart",
                    thumbnail_path=thumb,
                    youtube_service=svc_403,
                )
            self.assertEqual(res_403["video_id"], "vidOK123456")
            self.assertEqual(res_403["url"], "https://youtu.be/vidOK123456")
            self.assertFalse(res_403["thumbnail_set"])
            self.assertIn("403", stderr_buf.getvalue())
            self.assertTrue(any("403" in n for n in res_403["notices"]))

            # Non-403 HttpError (e.g. 500) still raises.
            svc_500, _ = _make_service(thumb_exc=_make_http_error(500, "Server Error"))
            with mock.patch("googleapiclient.http.MediaFileUpload", _FakeMediaFileUpload), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(Exception):
                    youtube_upload.upload_video(
                        video,
                        title="Error Chart",
                        thumbnail_path=thumb,
                        youtube_service=svc_500,
                    )


if __name__ == "__main__":
    unittest.main()
