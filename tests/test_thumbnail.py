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

from PIL import Image, ImageDraw, ImageFilter
import numpy as np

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


def _jpeg_bytes(w: int, h: int, color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="JPEG")
    return buf.getvalue()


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
        self.assertEqual(c_week.date_label, "NOV 29 - DEC 5")
        self.assertEqual(c_week.subtitle, "3 OFFICIAL RELEASES")

        # Edge-day gaps (0 rows on 2026.12.05) still show the full 7-day calendar window.
        gapped_rows = [
            {"rank": "1", "url": "https://youtu.be/aaaaaaaaaaa", "release_date": "2026.12.04", "last_views": "1000"},
            {"rank": "2", "url": "https://youtu.be/ccccccccccc", "release_date": "2026.11.30", "last_views": "2000"},
        ]
        c_gapped = thumbnail.resolve_chart_copy("kpop_new_week", gapped_rows, reference_date=ref)
        self.assertEqual(c_gapped.date_label, "NOV 29 - DEC 5")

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
        self.assertEqual(c_year.title_lines, ("TOP 3", "THIS", "YEAR"))
        self.assertEqual(c_year.date_label, "DECEMBER 2026")
        self.assertEqual(c_year.subtitle, "LAST 365 DAYS")

        c_year_100 = thumbnail.resolve_chart_copy("kpop_top_year", big_rows[:105], reference_date=ref)
        self.assertEqual(c_year_100.title_lines, ("TOP 100", "THIS", "YEAR"))

        c_gain = thumbnail.resolve_chart_copy("kpop_weekly_gainers", week_rows, reference_date=ref)
        self.assertEqual(c_gain.kicker, "TRENDING CHART")
        self.assertEqual(c_gain.title_lines, ("WEEKLY", "TOP", "GAINERS"))
        self.assertEqual(c_gain.date_label, "NOV 29 - DEC 5")
        self.assertEqual(c_gain.subtitle, "3 FASTEST RISING")

        c_other = thumbnail.resolve_chart_copy("global_pop_hits", week_rows, reference_date=ref)
        self.assertEqual(c_other.kicker, "MUSIC CHART")
        self.assertEqual(c_other.title_lines, ("GLOBAL", "POP", "HITS"))
        self.assertEqual(c_other.date_label, "DECEMBER 2026")
        self.assertEqual(c_other.subtitle, "3 FEATURED SONGS")

    def test_generation_act_chart_copy_and_song_chart_isolation(self):
        ref = date(2026, 12, 8)
        rows_20 = [{"rank": str(i + 1), "url": f"https://youtu.be/act{i:08d}"} for i in range(20)]
        for gen_slug, gen_label in (("3rd_gen", "3RD GEN"), ("4th_gen", "4TH GEN"), ("5th_gen", "5TH GEN")):
            for cat_slug, cat_word in (("girl_group", "GIRL"), ("boy_group", "BOY")):
                chart_name = f"kpop_{gen_slug}_{cat_slug}_acts_top20"
                with self.subTest(chart=chart_name):
                    got = thumbnail.resolve_chart_copy(chart_name, rows_20, reference_date=ref)
                    self.assertEqual(got.kicker, "ALL-TIME TOP 20")
                    self.assertEqual(got.title_lines, (gen_label, cat_word, "GROUPS"))
                    self.assertEqual(got.date_label, "DECEMBER 2026")
                    self.assertEqual(got.subtitle, "20 GROUPS")

        short = thumbnail.resolve_chart_copy("kpop_5th_gen_boy_group_acts_top20", rows_20[:14], reference_date=ref)
        self.assertEqual((short.kicker, short.subtitle), ("ALL-TIME TOP 14", "14 GROUPS"))
        single = thumbnail.resolve_chart_copy("kpop_3rd_gen_girl_group_acts_top20", rows_20[:1], reference_date=ref)
        self.assertEqual((single.kicker, single.subtitle), ("ALL-TIME TOP 1", "1 GROUP"))
        empty = thumbnail.resolve_chart_copy("kpop_4th_gen_girl_group_acts_top20", [], reference_date=ref)
        self.assertEqual((empty.kicker, empty.subtitle), ("ALL-TIME TOP 20", "GROUPS"))

        act_def = {"name": "custom_act_chart", "entity": "act", "generation": "4th_gen", "act_category": "boy_group", "limit": 20}
        with mock.patch.object(thumbnail.charts, "load_definition", return_value=act_def):
            from_def = thumbnail.resolve_chart_copy("custom_act_chart", rows_20, reference_date=ref)
        self.assertEqual(from_def, thumbnail.ThumbnailCopy("ALL-TIME TOP 20", ("4TH GEN", "BOY", "GROUPS"), "DECEMBER 2026", "20 GROUPS"))

        song_gen = thumbnail.resolve_chart_copy("kpop_4th_gen_girl_group_top10", rows_20[:10], reference_date=ref)
        self.assertEqual(song_gen.subtitle, "10 FEATURED SONGS")
        song_all = thumbnail.resolve_chart_copy("kpop_alltime", rows_20, reference_date=ref)
        self.assertEqual(song_all.title_lines, ("TOP 20", "K-POP", "SONGS"))
        self.assertEqual(song_all.subtitle, "MOST VIEWED ALL-TIME")

    def test_select_hero_song_picks_highest_profile_and_deduplicates_video_id(self):
        rows = [
            {"rank": "1", "url": "https://www.youtube.com/watch?v=id111111111", "last_views": "15000"},
            {"rank": "2", "url": "https://www.youtube.com/watch?v=id222222222", "last_views": "9500000"},
            {"rank": "3", "url": "https://youtu.be/id222222222", "last_views": "9400000"},
            {"rank": "4", "url": "https://www.youtube.com/watch?v=id333333333", "last_views": "4200000"},
            {"rank": "", "url": "https://www.youtube.com/watch?v=inactive999", "last_views": "999999999"},
        ]
        hero = thumbnail.select_hero_song(rows)
        self.assertIsNotNone(hero)
        self.assertEqual(hero["_video_id"], "id222222222")

        ordered = thumbnail.select_hero_songs(rows)
        self.assertEqual(
            [s["_video_id"] for s in ordered],
            ["id222222222", "id333333333", "id111111111"],
        )

        # Without views, rank 1 wins cleanly.
        ranked_no_views = [
            {"rank": "2", "url": "https://www.youtube.com/watch?v=rank2222222"},
            {"rank": "1", "url": "https://www.youtube.com/watch?v=rank1111111"},
        ]
        self.assertEqual(thumbnail.select_hero_song(ranked_no_views)["_video_id"], "rank1111111")


class ChartCopyFieldsTest(unittest.TestCase):
    REF = date(2026, 12, 10)

    def _write_charts(self, tmp: str, entry: str) -> Path:
        path = Path(tmp) / "charts.yaml"
        path.write_text(f"- {entry}\n", encoding="utf-8")
        return path

    def test_girl_group_top_song_each_reads_its_own_copy_on_thumbnail_and_intro(self):
        from render import bookends

        rows = [{"rank": str(i)} for i in range(1, 16)]
        expected = thumbnail.ThumbnailCopy(
            "ALL-TIME TOP 15", ("K-POP", "GIRL", "GROUPS"), "DECEMBER 2026", "TOP SONG EACH",
        )
        for count in (15, 0):
            with self.subTest(count=count):
                got = thumbnail.resolve_chart_copy(
                    "kpop_girl_group_top_song_each_15", rows[:count], reference_date=self.REF,
                )
                self.assertEqual(got, expected)
        copy_obj = thumbnail.resolve_chart_copy("kpop_girl_group_top_song_each_15", rows, reference_date=self.REF)
        thumb_img, _ = thumbnail.render_thumbnail_image(copy_obj)
        self.assertEqual(thumb_img.size, (1280, 720))
        layers = bookends.build_intro_layers(copy_obj, cw=1280, ch=720)
        self.assertGreater(int(np.array(layers["subtitle_layer"])[:, :, 3].max()), 0)

    def test_chart_copy_fields_rank_after_arguments_and_before_presets(self):
        rows = [{"rank": str(i)} for i in range(1, 4)]
        definition = {
            "name": "kpop_alltime",
            "thumbnail_kicker": "YAML KICKER",
            "thumbnail_title": ["ONE", "TWO"],
            "thumbnail_subtitle": "YAML SUBTITLE",
        }
        with mock.patch.object(thumbnail.charts, "load_definition", return_value=definition):
            from_yaml = thumbnail.resolve_chart_copy("kpop_alltime", rows, reference_date=self.REF)
            from_args = thumbnail.resolve_chart_copy(
                "kpop_alltime", rows, reference_date=self.REF,
                kicker="ARG KICKER", title_lines=["A", "B", "C"], subtitle="ARG SUBTITLE",
            )
        self.assertEqual(
            from_yaml,
            thumbnail.ThumbnailCopy("YAML KICKER", ("ONE", "TWO", ""), "DECEMBER 2026", "YAML SUBTITLE"),
        )
        self.assertEqual(
            from_args,
            thumbnail.ThumbnailCopy("ARG KICKER", ("A", "B", "C"), "DECEMBER 2026", "ARG SUBTITLE"),
        )

        title_only = {"name": "kpop_alltime", "thumbnail_title": ["SOLO"]}
        with mock.patch.object(thumbnail.charts, "load_definition", return_value=title_only):
            partial = thumbnail.resolve_chart_copy("kpop_alltime", rows, reference_date=self.REF)
        self.assertEqual(
            partial,
            thumbnail.ThumbnailCopy("ALL-TIME CHART", ("SOLO", "", ""), "DECEMBER 2026", "MOST VIEWED ALL-TIME"),
        )

    def test_charts_without_copy_fields_keep_their_copy(self):
        rows = [{"rank": str(i)} for i in range(1, 16)]
        cases = {
            "kpop_alltime": ("ALL-TIME CHART", ("TOP 15", "K-POP", "SONGS"), "MOST VIEWED ALL-TIME"),
            "kpop_4th_gen_girl_group_top10": ("MUSIC CHART", ("K-POP", "4TH", "GEN GIRL GROUP TOP10"), "15 FEATURED SONGS"),
            "kpop_2026_top10_short": ("MUSIC CHART", ("K-POP", "2026", "TOP10 SHORT"), "15 FEATURED SONGS"),
            "kpop_4th_gen_boy_group_acts_top20": ("ALL-TIME TOP 15", ("4TH GEN", "BOY", "GROUPS"), "15 GROUPS"),
        }
        for name, (kicker, lines, subtitle) in cases.items():
            with self.subTest(chart=name):
                self.assertEqual(
                    thumbnail.resolve_chart_copy(name, rows, reference_date=self.REF),
                    thumbnail.ThumbnailCopy(kicker, lines, "DECEMBER 2026", subtitle),
                )

    def test_chart_copy_fields_reject_wrong_shapes(self):
        charts = thumbnail.charts
        bad = {
            "kicker_number": "{name: bad, genre: kpop, metric: cumulative, window_days: null, limit: 10, thumbnail_kicker: 15}",
            "subtitle_list": "{name: bad, genre: kpop, metric: cumulative, window_days: null, limit: 10, thumbnail_subtitle: [A]}",
            "title_string": "{name: bad, genre: kpop, metric: cumulative, window_days: null, limit: 10, thumbnail_title: K-POP}",
            "title_empty_list": "{name: bad, genre: kpop, metric: cumulative, window_days: null, limit: 10, thumbnail_title: []}",
            "title_four_lines": "{name: bad, genre: kpop, metric: cumulative, window_days: null, limit: 10, thumbnail_title: [A, B, C, D]}",
            "title_blank_line": "{name: bad, genre: kpop, metric: cumulative, window_days: null, limit: 10, thumbnail_title: [A, '  ']}",
            "title_number_line": "{name: bad, genre: kpop, metric: cumulative, window_days: null, limit: 10, thumbnail_title: [A, 15]}",
        }
        with tempfile.TemporaryDirectory() as tmp:
            for label, entry in bad.items():
                with self.subTest(case=label):
                    path = self._write_charts(tmp, entry)
                    with mock.patch.object(charts, "CHARTS_FILE", path), self.assertRaises(ValueError):
                        charts.load_definition("bad")
            path = self._write_charts(
                tmp,
                "{name: good, genre: kpop, metric: cumulative, window_days: null, limit: 10, "
                "thumbnail_kicker: '', thumbnail_title: [ONE], thumbnail_subtitle: SUB}",
            )
            with mock.patch.object(charts, "CHARTS_FILE", path):
                good = charts.load_definition("good")
        self.assertEqual(
            (good["thumbnail_kicker"], good["thumbnail_title"], good["thumbnail_subtitle"]),
            ("", ["ONE"], "SUB"),
        )


class ThumbnailSourcePriorityTest(unittest.TestCase):
    def test_fetch_youtube_thumbnail_tries_maxres_then_sddefault_then_hqdefault(self):
        calls = []

        def fake_get(url, timeout=10.0):
            calls.append(url)
            if url.endswith("maxresdefault.jpg"):
                return types.SimpleNamespace(status_code=404, content=b"")
            if url.endswith("sddefault.jpg"):
                # Simulate YouTube 120x90 grey placeholder -> must skip.
                return types.SimpleNamespace(status_code=200, content=_jpeg_bytes(120, 90, (128, 128, 128)))
            return types.SimpleNamespace(status_code=200, content=_jpeg_bytes(480, 360, (210, 80, 60)))

        with mock.patch.object(thumbnail.requests, "get", side_effect=fake_get):
            img = thumbnail.fetch_youtube_thumbnail("abc12345678")

        self.assertIsNotNone(img)
        self.assertEqual(img.size, (480, 360))
        self.assertEqual(
            calls,
            [
                "https://i.ytimg.com/vi/abc12345678/maxresdefault.jpg",
                "https://i.ytimg.com/vi/abc12345678/sddefault.jpg",
                "https://i.ytimg.com/vi/abc12345678/hqdefault.jpg",
            ],
        )

        # Non-11-char IDs are rejected without hitting the network.
        with mock.patch.object(thumbnail.requests, "get", side_effect=AssertionError("should not fetch")):
            self.assertIsNone(thumbnail.fetch_youtube_thumbnail("short"))

    def test_collect_hero_image_prefers_local_chorus_clip_first_then_youtube_fallback(self):
        rows = [
            {"rank": "1", "url": "https://www.youtube.com/watch?v=hero1234567", "last_views": "8000000"},
        ]
        remote_img = Image.new("RGB", (1280, 720), (220, 40, 40))
        local_img = Image.new("RGB", (1280, 720), (40, 220, 80))

        # 1. Local chorus clip wins over official YouTube thumbnail even when allow_remote=True,
        # without calling fetch_youtube_thumbnail.
        with mock.patch.object(thumbnail, "find_local_clip", return_value="local.mp4") as find_mock, \
             mock.patch.object(thumbnail, "extract_best_frame", return_value=local_img) as extract_mock, \
             mock.patch.object(thumbnail, "fetch_youtube_thumbnail", side_effect=AssertionError("remote thumbnail should not be fetched")):
            chosen = thumbnail.collect_hero_image(rows, allow_remote=True)
        self.assertIs(chosen, local_img)
        find_mock.assert_called_once()
        extract_mock.assert_called_once_with("local.mp4")

        # 2. Falls back to official YouTube thumbnail when #1 has no local clip and allow_remote=True.
        with mock.patch.object(thumbnail, "find_local_clip", return_value=None) as find_mock, \
             mock.patch.object(thumbnail, "extract_best_frame", side_effect=AssertionError("no local clip to extract")), \
             mock.patch.object(thumbnail, "fetch_youtube_thumbnail", return_value=remote_img) as fetch_mock:
            chosen_fb = thumbnail.collect_hero_image(rows, allow_remote=True)
        self.assertIs(chosen_fb, remote_img)
        find_mock.assert_called_once()
        fetch_mock.assert_called_once_with("hero1234567")

        # 3. Falls back to official YouTube thumbnail when local frame extraction returns None.
        with mock.patch.object(thumbnail, "find_local_clip", return_value="broken.mp4") as find_mock, \
             mock.patch.object(thumbnail, "extract_best_frame", return_value=None) as extract_mock, \
             mock.patch.object(thumbnail, "fetch_youtube_thumbnail", return_value=remote_img) as fetch_mock:
            chosen_extract_fb = thumbnail.collect_hero_image(rows, allow_remote=True)
        self.assertIs(chosen_extract_fb, remote_img)
        find_mock.assert_called_once()
        extract_mock.assert_called_once_with("broken.mp4")
        fetch_mock.assert_called_once_with("hero1234567")

        # 4. Respects allow_remote=False (--no-remote): uses local clip if present, None if missing.
        with mock.patch.object(thumbnail, "find_local_clip", return_value="local.mp4"), \
             mock.patch.object(thumbnail, "extract_best_frame", return_value=local_img), \
             mock.patch.object(thumbnail, "fetch_youtube_thumbnail", side_effect=AssertionError("remote disabled")):
            chosen_offline = thumbnail.collect_hero_image(rows, allow_remote=False)
        self.assertIs(chosen_offline, local_img)

        with mock.patch.object(thumbnail, "find_local_clip", return_value=None), \
             mock.patch.object(thumbnail, "fetch_youtube_thumbnail", side_effect=AssertionError("remote disabled")):
            chosen_offline_none = thumbnail.collect_hero_image(rows, allow_remote=False)
        self.assertIsNone(chosen_offline_none)

        # 5. Returns None when #1 has neither local clip nor remote thumbnail and no song below it shows a clear face.
        multi_rows = [
            {"rank": "1", "url": "https://www.youtube.com/watch?v=hero1234567", "last_views": "8000000"},
            {"rank": "2", "url": "https://www.youtube.com/watch?v=second22222", "last_views": "5000000"},
            {"rank": "3", "url": "https://www.youtube.com/watch?v=third333333", "last_views": "2000000"},
        ]

        def fetch_only_runner_up(video_id):
            return remote_img if video_id != "hero1234567" else None

        def find_only_runner_up(url, video_id=None, clip_paths=None):
            return "runner_up.mp4" if video_id != "hero1234567" else None

        with mock.patch.object(thumbnail, "find_local_clip", side_effect=find_only_runner_up) as find_mock, \
             mock.patch.object(thumbnail, "extract_best_frame", return_value=local_img), \
             mock.patch.object(thumbnail, "fetch_youtube_thumbnail", side_effect=fetch_only_runner_up) as fetch_mock, \
             mock.patch.object(thumbnail, "hero_face_box", return_value=None):
            chosen_none = thumbnail.collect_hero_image(multi_rows, allow_remote=True)
        self.assertIsNone(chosen_none)
        self.assertEqual(find_mock.call_count, 3)
        fetch_mock.assert_called_once_with("hero1234567")

    def test_collect_hero_image_falls_back_to_youtube_when_ffprobe_missing_or_extract_errors(self):
        rows = [
            {"rank": "1", "url": "https://www.youtube.com/watch?v=hero1234567", "last_views": "8000000"},
        ]
        remote_img = Image.new("RGB", (1280, 720), (220, 40, 40))

        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp)
            cached = raw_dir / "hero1234567_1080p.mp4"
            cached.write_bytes(b"fake-mp4-data")

            # Missing ffprobe and ffmpeg must not crash; falls back cleanly to #1 YouTube thumbnail.
            def raise_missing_binary(cmd, *args, **kwargs):
                raise FileNotFoundError(cmd[0])

            with mock.patch.object(encoding, "RAW_CACHE_DIR", str(raw_dir)), \
                 mock.patch.object(encoding, "_duration_cache", {}), \
                 mock.patch.object(encoding.subprocess, "run", side_effect=raise_missing_binary), \
                 mock.patch.object(thumbnail.subprocess, "run", side_effect=raise_missing_binary), \
                 mock.patch.object(thumbnail, "fetch_youtube_thumbnail", return_value=remote_img) as fetch_mock:
                chosen = thumbnail.collect_hero_image(rows, allow_remote=True)
            self.assertIs(chosen, remote_img)
            fetch_mock.assert_called_once_with("hero1234567")

            # When ffprobe is missing but ffmpeg works, local clip extraction still succeeds.
            frame_rgb = Image.new("RGB", (640, 360), (90, 140, 200))

            def ffprobe_missing_ffmpeg_ok(cmd, *args, **kwargs):
                if cmd[0] == "ffprobe":
                    raise FileNotFoundError("ffprobe")
                out_pat = cmd[-1]
                for idx in (1, 2):
                    frame_rgb.save(out_pat % idx, format="JPEG")
                return types.SimpleNamespace(returncode=0, stdout="", stderr="")

            with mock.patch.object(encoding, "RAW_CACHE_DIR", str(raw_dir)), \
                 mock.patch.object(encoding, "_duration_cache", {}), \
                 mock.patch.object(encoding.subprocess, "run", side_effect=ffprobe_missing_ffmpeg_ok), \
                 mock.patch.object(thumbnail.subprocess, "run", side_effect=ffprobe_missing_ffmpeg_ok), \
                 mock.patch.object(thumbnail, "fetch_youtube_thumbnail", side_effect=AssertionError("local clip should win")):
                chosen_local = thumbnail.collect_hero_image(rows, allow_remote=True)
            self.assertIsNotNone(chosen_local)
            self.assertEqual(chosen_local.size, (640, 360))

    def test_find_local_clip_rejects_nonstandard_filenames_and_ffprobe_timeout_falls_back(self):
        rows = [
            {"rank": "1", "url": "https://www.youtube.com/watch?v=hero1234567", "last_views": "8000000"},
        ]
        remote_img = Image.new("RGB", (1280, 720), (220, 40, 40))

        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp)
            # Non-standard cache names must be ignored by find_local_clip.
            (raw_dir / "hero1234567_weird.mp4").write_bytes(b"not-a-valid-cache-name")
            (raw_dir / "hero1234567.download.tmp.mp4").write_bytes(b"staging")

            with mock.patch.object(encoding, "RAW_CACHE_DIR", str(raw_dir)), \
                 mock.patch.object(encoding, "cached_clip", side_effect=AssertionError("must not call unbounded cached_clip")):
                found_bad = thumbnail.find_local_clip(rows[0]["url"], video_id="hero1234567")
            self.assertIsNone(found_bad)

            # A hanging/timing-out ffprobe must be bounded, skip ffmpeg, and fall back to #1 YouTube thumbnail.
            (raw_dir / "hero1234567_1080p.mp4").write_bytes(b"fake-mp4-data")
            seen_timeouts = []

            def hang_ffprobe(cmd, *args, **kwargs):
                if cmd[0] == "ffprobe":
                    seen_timeouts.append(kwargs.get("timeout"))
                    raise subprocess.TimeoutExpired(cmd, timeout=kwargs.get("timeout") or 8.0)
                raise AssertionError("ffmpeg must not run after ffprobe timeout")

            with mock.patch.object(encoding, "RAW_CACHE_DIR", str(raw_dir)), \
                 mock.patch.object(encoding, "cached_clip", side_effect=AssertionError("must not call unbounded cached_clip")), \
                 mock.patch.object(encoding, "_cached_duration", side_effect=AssertionError("must not call unbounded _cached_duration")), \
                 mock.patch.object(thumbnail.subprocess, "run", side_effect=hang_ffprobe), \
                 mock.patch.object(thumbnail, "fetch_youtube_thumbnail", return_value=remote_img) as fetch_mock:
                chosen = thumbnail.collect_hero_image(rows, allow_remote=True)
            self.assertIs(chosen, remote_img)
            fetch_mock.assert_called_once_with("hero1234567")
            self.assertEqual(len(seen_timeouts), 1)
            self.assertIsNotNone(seen_timeouts[0])
            self.assertLessEqual(seen_timeouts[0], 10.0)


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

    def test_detect_subject_focus_x_and_hero_panel_centering_right_of_diagonal(self):
        def _portrait_at(cx_frac: float) -> Image.Image:
            img = Image.new("RGB", (640, 360), (24, 28, 42))
            draw = ImageDraw.Draw(img)
            cx = int(round(640 * cx_frac))
            cy = 140
            draw.ellipse((cx - 48, cy - 60, cx + 48, cy + 60), fill=(215, 165, 138))
            draw.ellipse((cx - 24, cy - 18, cx - 8, cy - 6), fill=(35, 25, 22))
            draw.ellipse((cx + 8, cy - 18, cx + 24, cy - 6), fill=(35, 25, 22))
            draw.rectangle((cx - 18, cy + 18, cx + 18, cy + 28), fill=(150, 65, 65))
            return img

        left_fx = thumbnail._detect_subject_focus_x(_portrait_at(0.26), target_w_frac=0.35)
        right_fx = thumbnail._detect_subject_focus_x(_portrait_at(0.74), target_w_frac=0.35)
        flat_fx = thumbnail._detect_subject_focus_x(Image.new("RGB", (640, 360), (90, 95, 110)))

        self.assertLess(left_fx, 0.38)
        self.assertGreater(right_fx, 0.62)
        self.assertAlmostEqual(flat_fx, 0.50, delta=0.02)

        # Single right hero panel centers subject around x ~ 893, clear of diagonal edge & timestamp corner.
        marker_img = Image.new("RGB", (1280, 720), (20, 30, 50))
        draw = ImageDraw.Draw(marker_img)
        draw.ellipse((640 - 40, 200 - 40, 640 + 40, 200 + 40), fill=(225, 175, 145))
        draw.rectangle((632, 160, 648, 240), fill=(255, 0, 255))

        copy = thumbnail.resolve_chart_copy("kpop_new_week", [{"rank": "1", "release_date": "2026.12.01"}])
        rendered, _ = thumbnail.render_thumbnail_image(copy, marker_img)

        diag_right = int(round(thumbnail.slab_right_x(200) + thumbnail.DIAGONAL_CUT_WIDTH / 2.0))
        magenta_xs = [
            x for x in range(diag_right + 2, 1280)
            if rendered.getpixel((x, 200))[0] > 200
            and rendered.getpixel((x, 200))[1] < 60
            and rendered.getpixel((x, 200))[2] > 200
        ]
        self.assertTrue(magenta_xs, "expected hero subject marker to be visible right of diagonal edge")
        subject_center_x = sum(magenta_xs) / len(magenta_xs)
        self.assertGreater(subject_center_x, 860.0)
        self.assertLess(subject_center_x, 925.0)

    def test_score_frame_prefers_sharp_lit_frame_over_black_or_flat(self):
        black = Image.new("RGB", (640, 360), (4, 4, 4))
        flat_mid = Image.new("RGB", (640, 360), (120, 120, 120))
        sharp = _make_pattern_image(640, 360, (90, 60, 140), (240, 200, 90))

        s_black = thumbnail.score_frame(black)
        s_flat = thumbnail.score_frame(flat_mid)
        s_sharp = thumbnail.score_frame(sharp)
        self.assertGreater(s_sharp, s_flat)
        self.assertGreater(s_flat, s_black)

    def test_score_frame_prefers_sharp_centered_subject_over_dark_blurry_or_edge_only(self):
        def _portrait(cx: int, bg=(42, 52, 84)) -> Image.Image:
            img = Image.new("RGB", (640, 360), bg)
            draw = ImageDraw.Draw(img)
            cy = 148
            # Hair/shoulders silhouette + well-lit facial features.
            draw.ellipse((cx - 72, cy - 78, cx + 72, cy + 120), fill=(32, 24, 38))
            draw.ellipse((cx - 52, cy - 64, cx + 52, cy + 62), fill=(220, 172, 146))
            draw.ellipse((cx - 26, cy - 16, cx - 10, cy - 4), fill=(32, 22, 20))
            draw.ellipse((cx + 10, cy - 16, cx + 26, cy - 4), fill=(32, 22, 20))
            draw.rectangle((cx - 18, cy + 20, cx + 18, cy + 30), fill=(176, 72, 78))
            draw.rectangle((cx - 64, cy + 66, cx + 64, 359), fill=(215, 72, 118))
            return img

        centered = _portrait(320)
        blurry = centered.filter(ImageFilter.GaussianBlur(radius=7))
        dark = _portrait(320, bg=(8, 10, 14)).point(lambda p: int(p * 0.22))

        # Identical subject detail pushed to the extreme far edge while center is empty.
        edge_only = Image.new("RGB", (640, 360), (42, 52, 84))
        edge_draw = ImageDraw.Draw(edge_only)
        for y in range(20, 340, 24):
            edge_draw.rectangle((8, y, 52, y + 12), fill=(220, 172, 146))
            edge_draw.rectangle((588, y, 632, y + 12), fill=(220, 172, 146))

        # Off-center portrait pushed to the far left edge.
        edge_portrait = _portrait(56)

        # Crimson sky/backdrop with bright streaks and no human skin subject.
        crimson_scene = Image.new("RGB", (640, 360), (140, 28, 42))
        crimson_draw = ImageDraw.Draw(crimson_scene)
        for x in range(40, 600, 60):
            crimson_draw.line((x, 20, x + 30, 320), fill=(215, 72, 88), width=6)

        s_centered = thumbnail.score_frame(centered)
        s_blurry = thumbnail.score_frame(blurry)
        s_dark = thumbnail.score_frame(dark)
        s_edge = thumbnail.score_frame(edge_only)
        s_edge_portrait = thumbnail.score_frame(edge_portrait)
        s_crimson = thumbnail.score_frame(crimson_scene)

        self.assertGreater(s_centered, s_blurry)
        self.assertGreater(s_centered, s_dark)
        self.assertGreater(s_centered, s_edge)
        self.assertGreater(s_centered, s_edge_portrait)
        self.assertGreater(s_centered, s_crimson)

    @staticmethod
    def _make_hd_portrait(scale: float = 1.0, shift_x: int = 0) -> Image.Image:
        img = Image.new("RGB", (1280, 720), (38, 44, 72))
        draw = ImageDraw.Draw(img)
        cx, cy = 640 + shift_x, 290
        r = int(110 * scale)
        for x in range(0, 1280, 64):
            draw.rectangle((x, 0, x + 32, 720), fill=(44, 52, 82))
        draw.ellipse((cx - int(1.35 * r), cy - int(1.25 * r), cx + int(1.35 * r), cy + int(1.6 * r)), fill=(28, 22, 34))
        draw.ellipse((cx - r, cy - int(1.1 * r), cx + r, cy + int(1.05 * r)), fill=(222, 174, 148))
        for dx in range(-r + 12, r - 12, 8):
            draw.line((cx + dx, cy - int(1.05 * r), cx + dx - 4, cy - int(0.45 * r)), fill=(24, 18, 26), width=2)
        for side in (-1, 1):
            ex = cx + side * int(0.42 * r)
            ey = cy - int(0.14 * r)
            draw.ellipse((ex - 20, ey - 10, ex + 20, ey + 10), fill=(245, 245, 248))
            draw.ellipse((ex - 9, ey - 9, ex + 9, ey + 9), fill=(36, 24, 22))
            draw.ellipse((ex - 3, ey - 4, ex + 1, ey), fill=(255, 255, 255))
            draw.line((ex - 22, ey - 10, ex + 22, ey - 10), fill=(18, 14, 16), width=3)
            draw.line((ex - 24, ey - 20, ex + 24, ey - 22), fill=(32, 22, 22), width=4)
        draw.line((cx, cy - 4, cx - 4, cy + 26, cx + 6, cy + 28), fill=(165, 118, 96), width=2)
        draw.ellipse((cx - 26, cy + int(0.42 * r), cx + 26, cy + int(0.62 * r)), fill=(178, 72, 78))
        draw.line((cx - 22, cy + int(0.52 * r), cx + 22, cy + int(0.52 * r)), fill=(245, 240, 238), width=3)
        draw.rectangle((cx - int(1.5 * r), cy + int(1.1 * r), cx + int(1.5 * r), 719), fill=(24, 24, 30))
        for k in range(-3, 4):
            draw.line((cx + k * 36, cy + int(1.15 * r), cx + k * 42, 719), fill=(195, 200, 215), width=2)
        return img

    def test_score_frame_sharp_portrait_decisively_beats_hd_motion_blurred_closeup(self):
        def _motion_blur_h(img: Image.Image, ksize: int = 15) -> Image.Image:
            arr = np.asarray(img, dtype=np.float32)
            pad = ksize // 2
            padded = np.pad(arr, ((0, 0), (pad, pad), (0, 0)), mode="edge")
            cs = np.cumsum(np.pad(padded, ((0, 0), (1, 0), (0, 0))), axis=1)
            out = (cs[:, ksize:, :] - cs[:, :-ksize, :]) / float(ksize)
            return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")

        sharp_medium = self._make_hd_portrait(scale=0.65)
        smudge_closeup = _motion_blur_h(self._make_hd_portrait(scale=1.15), ksize=15)

        s_sharp_med = thumbnail.score_frame(sharp_medium)
        s_smudge_cu = thumbnail.score_frame(smudge_closeup)
        self.assertGreater(
            s_sharp_med,
            s_smudge_cu + 15.0,
            f"sharp portrait ({s_sharp_med:.1f}) must decisively beat motion-blurred close-up ({s_smudge_cu:.1f})",
        )

    def test_score_frame_penalizes_interframe_motion_whip_and_cut(self):
        steady_a = self._make_hd_portrait(scale=1.0, shift_x=0)
        steady_b = self._make_hd_portrait(scale=1.0, shift_x=2)
        whip_b = self._make_hd_portrait(scale=1.0, shift_x=110)

        s_steady = thumbnail.score_frame(steady_a, neighbor_img=steady_b)
        s_whip = thumbnail.score_frame(steady_a, neighbor_img=whip_b)
        self.assertGreater(
            s_steady,
            s_whip + 35.0,
            f"steady pair ({s_steady:.1f}) must beat camera-whip pair ({s_whip:.1f})",
        )

    def test_score_frame_penalizes_edge_pinned_subject_that_clamps_off_center(self):
        # Verify post-clamp centering geometry helper exists and detects off-center clamping.
        self.assertEqual(thumbnail._hero_panel_clamp_error(1280, 720, 0.50), 0.0)
        self.assertGreater(thumbnail._hero_panel_clamp_error(1280, 720, 0.82), 120.0)
        self.assertGreater(thumbnail._hero_panel_clamp_error(1280, 720, 0.18), 150.0)

        # Two equally sharp non-skin figures (e.g. stage-lit idol): centered vs pinned near x=0.80.
        def _stage_figure(cx: int) -> Image.Image:
            img = Image.new("RGB", (1280, 720), (18, 26, 46))
            draw = ImageDraw.Draw(img)
            draw.rectangle((0, 480, 1280, 720), fill=(36, 48, 68))
            draw.ellipse((cx - 48, 120, cx + 48, 224), fill=(195, 210, 235))
            draw.ellipse((cx - 20, 155, cx - 8, 167), fill=(20, 24, 38))
            draw.ellipse((cx + 8, 155, cx + 20, 167), fill=(20, 24, 38))
            draw.rectangle((cx - 56, 226, cx + 56, 520), fill=(215, 42, 76))
            for dy in range(240, 510, 18):
                draw.line((cx - 44, dy, cx + 44, dy + 8), fill=(250, 220, 225), width=2)
            return img

        centered = _stage_figure(640)
        edge_pinned = _stage_figure(1024)

        s_centered = thumbnail.score_frame(centered)
        s_edge_pinned = thumbnail.score_frame(edge_pinned)
        self.assertGreater(
            s_centered,
            s_edge_pinned + 50.0,
            f"centered figure ({s_centered:.1f}) must strongly beat edge-pinned figure ({s_edge_pinned:.1f})",
        )

    def test_score_frame_and_cover_crop_panel_share_identical_focus_and_center_within_12px(self):
        # Portrait shifted within the zero-clamp-error band (cx = 820 / 1280 = 0.641).
        img = self._make_hd_portrait(scale=1.0, shift_x=180)
        draw = ImageDraw.Draw(img)
        # Bright magenta centerline marker at x = 820 (the true subject center).
        draw.rectangle((816, 230, 824, 330), fill=(255, 0, 255))

        resolved_fx = thumbnail._resolve_hero_focus_x(img)
        self.assertEqual(thumbnail._hero_panel_clamp_error(1280, 720, resolved_fx), 0.0)

        x0, panel_w, subject_dst_x = thumbnail._hero_panel_geometry()
        target_visible_center_x = x0 + subject_dst_x
        self.assertAlmostEqual(target_visible_center_x, 885.75, delta=2.0)

        cropped = thumbnail.cover_crop_panel(
            img,
            panel_w,
            thumbnail.THUMB_HEIGHT,
            subject_dst_x=subject_dst_x,
            focus_y=0.35,
        )
        magenta_xs = [
            x for x in range(panel_w)
            if cropped.getpixel((x, 280))[0] > 200
            and cropped.getpixel((x, 280))[1] < 60
            and cropped.getpixel((x, 280))[2] > 200
        ]
        self.assertTrue(magenta_xs, "expected subject marker in cropped hero panel")
        rendered_center_x = x0 + (sum(magenta_xs) / len(magenta_xs))
        self.assertLessEqual(
            abs(rendered_center_x - target_visible_center_x),
            12.0,
            f"rendered subject center {rendered_center_x:.1f} drifted >12px from target {target_visible_center_x:.1f}",
        )

    def test_extract_best_frame_single_pass_invocation_count_and_no_timeout_fanout(self):
        with tempfile.TemporaryDirectory() as tmp:
            clip_path = Path(tmp) / "clip.mp4"
            clip_path.write_bytes(b"fake-mp4")

            # 1. Timeout in single-pass ffmpeg must return None immediately with exactly 1 ffmpeg call.
            ffmpeg_calls = []

            def fake_timeout(cmd, *args, **kwargs):
                if cmd[0] == "ffprobe":
                    return types.SimpleNamespace(returncode=0, stdout="r_frame_rate=30/1\nnb_frames=450\nduration=15.0\n", stderr="")
                ffmpeg_calls.append(cmd)
                raise subprocess.TimeoutExpired(cmd, timeout=45)

            with mock.patch.object(encoding, "_cached_duration", return_value=15.0), \
                 mock.patch.object(thumbnail.subprocess, "run", side_effect=fake_timeout):
                res = thumbnail.extract_best_frame(clip_path)
            self.assertIsNone(res)
            self.assertEqual(len(ffmpeg_calls), 1, f"expected exactly 1 ffmpeg call on timeout, got {len(ffmpeg_calls)}")

            # 2. Normal single-pass success invokes ffmpeg exactly once.
            ffmpeg_calls.clear()
            sample = self._make_hd_portrait(scale=1.0, shift_x=0)

            def fake_ok(cmd, *args, **kwargs):
                if cmd[0] == "ffprobe":
                    return types.SimpleNamespace(returncode=0, stdout="r_frame_rate=30/1\nnb_frames=450\nduration=15.0\n", stderr="")
                ffmpeg_calls.append(cmd)
                out_pat = cmd[-1]
                for idx in (1, 2, 3, 4):
                    sample.save(out_pat % idx, format="JPEG")
                return types.SimpleNamespace(returncode=0, stdout="", stderr="")

            with mock.patch.object(encoding, "_cached_duration", return_value=15.0), \
                 mock.patch.object(thumbnail.subprocess, "run", side_effect=fake_ok):
                ok_frame = thumbnail.extract_best_frame(clip_path)
            self.assertIsNotNone(ok_frame)
            self.assertEqual(len(ffmpeg_calls), 1, f"expected exactly 1 ffmpeg call on success, got {len(ffmpeg_calls)}")

    def test_sample_timestamps_uses_seven_points_for_long_clips_and_three_for_short(self):
        ts_15 = thumbnail._sample_timestamps(15.0)
        self.assertEqual(len(ts_15), 7)
        self.assertGreater(ts_15[0], 1.0)
        self.assertLess(ts_15[-1], 14.0)
        self.assertEqual(list(ts_15), sorted(ts_15))

        ts_4 = thumbnail._sample_timestamps(4.0)
        self.assertEqual(len(ts_4), 7)

        ts_short = thumbnail._sample_timestamps(3.0)
        self.assertEqual(len(ts_short), 3)

    @unittest.skipUnless(_HAS_FFMPEG, "ffmpeg is required for frame extraction test")
    def test_extract_best_frame_skips_black_fades_and_picks_bright_middle(self):
        with tempfile.TemporaryDirectory() as tmp:
            clip_path = Path(tmp) / "sample.mp4"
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
    def test_render_dimensions_jpeg_size_single_hero_and_geometric_fallback(self):
        copy = thumbnail.resolve_chart_copy(
            "kpop_new_week",
            [
                {"rank": "1", "release_date": "2026.11.28"},
                {"rank": "2", "release_date": "2026.12.04"},
            ],
            reference_date=date(2026, 12, 5),
        )
        hero = Image.new("RGB", (1280, 720), (210, 110, 70))

        with tempfile.TemporaryDirectory() as tmp:
            for label, image in (("fallback", None), ("hero", hero)):
                img, boxes = thumbnail.render_thumbnail_image(copy, image)
                self.assertEqual(img.size, (1280, 720))
                self.assertIn("title_0", boxes)
                self.assertIn("date_badge", boxes)

                out = Path(tmp) / f"thumb_{label}.jpg"
                thumbnail.save_thumbnail_jpeg(img, out)
                size_bytes = out.stat().st_size
                self.assertGreater(size_bytes, 10_000)
                self.assertLessEqual(size_bytes, thumbnail.MAX_THUMBNAIL_BYTES)
                with Image.open(out) as reopened:
                    self.assertEqual(reopened.format, "JPEG")
                    self.assertEqual(reopened.size, (1280, 720))

                if label == "hero":
                    # Single hero panel fills the right side continuously without vertical seams.
                    for sample_x in (733, 870, 1006):
                        r, g, b = img.getpixel((sample_x, 360))
                        self.assertGreater(r, 180, f"unexpected divider at x={sample_x}: {(r, g, b)}")

    def test_long_text_auto_shrinks_strictly_left_of_the_gold_diagonal_cut(self):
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
        hero = _make_pattern_image(1280, 720, (190, 90, 70), (245, 225, 160))
        img, boxes = thumbnail.render_thumbnail_image(long_copy, hero)

        for key, (x0, y0, x1, y1) in boxes.items():
            inner_cut_x = thumbnail.slab_right_x(y1) - (thumbnail.DIAGONAL_CUT_WIDTH / 2.0)
            self.assertGreaterEqual(x0, thumbnail.SPINE_WIDTH + 20, key)
            self.assertLessEqual(
                x1,
                inner_cut_x - 16,
                f"{key} box right edge {x1} intruded too close to the diagonal cut {inner_cut_x:.1f}",
            )

        for sample_y in (120, 360, 600):
            cx = int(round(thumbnail.slab_right_x(sample_y)))
            r, g, b = img.getpixel((cx, sample_y))
            self.assertGreater(r, 230)
            self.assertTrue(170 < g < 225, (cx, sample_y, g))
            self.assertLess(b, 90)
        # Seoul Rose spine on the left edge, Velvet Plum slab behind the text.
        self.assertEqual(img.getpixel((4, 360)), thumbnail.SEOUL_ROSE)
        self.assertEqual(img.getpixel((30, 700)), thumbnail.VELVET_PLUM)

    def test_encode_thumbnail_jpeg_respects_size_ceiling(self):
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

    def test_cli_thumbnail_date_forwards_reference_date_and_rejects_invalid_date(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_path = tmp_path / "kpop_new_week.csv"
            out_path = tmp_path / "week_thumb.jpg"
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
                    "release_date": "2026.12.04",
                    "last_views": "5000000",
                })

            captured = {}

            def fake_from_csv(csv_p, out_p, **kwargs):
                captured["csv"] = csv_p
                captured["out"] = out_p
                captured["kwargs"] = kwargs
                Path(out_p).write_bytes(b"jpg-placeholder")
                return Path(out_p)

            with mock.patch("sys.argv", [
                "run.py", "thumbnail",
                "--chart", "kpop_new_week",
                "--csv", str(csv_path),
                "--output", str(out_path),
                "--date", "2026-12-05",
                "--no-remote",
            ]), mock.patch.object(
                thumbnail, "generate_chart_thumbnail_from_csv", side_effect=fake_from_csv,
            ), contextlib.redirect_stdout(io.StringIO()):
                run.main()

            self.assertEqual(captured["kwargs"]["chart_name"], "kpop_new_week")
            self.assertEqual(captured["kwargs"]["reference_date"], date(2026, 12, 5))
            self.assertFalse(captured["kwargs"]["allow_remote"])

            with mock.patch("sys.argv", [
                "run.py", "thumbnail",
                "--chart", "kpop_new_week",
                "--date", "not-a-date",
            ]), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                run.main()
            self.assertEqual(cm.exception.code, 1)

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
                    stack.enter_context(mock.patch.object(pipeline, "detect_render_backend", return_value=None))
                    stack.enter_context(mock.patch.object(pipeline, "cached_clip", return_value=None))
                    stack.enter_context(mock.patch.object(pipeline, "pick_clip", return_value=(60.0, 75.0)))
                    stack.enter_context(mock.patch.object(pipeline, "download_song", return_value="fake_raw.mp4"))
                    stack.enter_context(mock.patch.object(pipeline, "_clip_failure_reason", return_value=None))
                    stack.enter_context(mock.patch.object(pipeline, "encode_song", return_value="seg_1.mp4"))
                    stack.enter_context(mock.patch.object(pipeline, "concatenate_clips"))
                    stack.enter_context(mock.patch.object(pipeline, "save_run_state"))
                    stack.enter_context(mock.patch.object(encoding, "download_extended_clip", side_effect=RuntimeError("no lead-in")))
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

            # 3. Thumbnail failure logs warning, removes stale thumbnail.jpg, and does not break render.
            thumb_file.parent.mkdir(parents=True, exist_ok=True)
            thumb_file.write_bytes(b"stale-thumbnail-bytes")
            output = _run_with_style(
                {
                    "canvas": {"width": 1920, "height": 1080, "fps": 30},
                    "transition": {"duration": 1.0},
                },
                thumb_side_effect=RuntimeError("simulated disk error"),
            )
            self.assertIn("WARNING - Thumbnail generation failed: simulated disk error", output)
            self.assertFalse(thumb_file.exists())

    def test_pipeline_passes_rendered_rows_and_allow_remote_matching_offline_flag(self):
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
                    "title": "Dropped Song",
                    "artist": "Artist 1",
                    "url": "https://www.youtube.com/watch?v=drop1234567",
                    "peak": "1",
                    "is_new_entry": "false",
                    "start": "00:01:00",
                    "end": "00:01:15",
                    "years_on_chart": "1",
                    "release_date": "2026.12.02",
                    "last_views": "9000000",
                    "last_rank": "1",
                    "views_baseline": "9000000",
                    "views_baseline_at": "2026-12-02",
                })
                writer.writerow({
                    "rank": "2",
                    "title": "Surviving Song",
                    "artist": "Artist 2",
                    "url": "https://www.youtube.com/watch?v=keep1234567",
                    "peak": "2",
                    "is_new_entry": "false",
                    "start": "00:01:00",
                    "end": "00:01:15",
                    "years_on_chart": "1",
                    "release_date": "2026.12.01",
                    "last_views": "500000",
                    "last_rank": "2",
                    "views_baseline": "500000",
                    "views_baseline_at": "2026-12-01",
                })

            def fake_download(rank, url, start, end, min_height=None):
                return "keep_raw.mp4"

            for offline_flag, expected_allow_remote in ((False, True), (True, False)):
                captured = {}

                def fake_generate(rows, output_path, **kwargs):
                    captured["rows"] = list(rows)
                    captured["allow_remote"] = kwargs.get("allow_remote")
                    return Path(output_path)

                meta = {
                    "https://www.youtube.com/watch?v=drop1234567": {
                        "views": 9000000, "release_date": "2026.12.02",
                        "release_year": 2026, "years_on_chart": 1,
                    },
                    "https://www.youtube.com/watch?v=keep1234567": {
                        "views": 500000, "release_date": "2026.12.01",
                        "release_year": 2026, "years_on_chart": 1,
                    },
                }

                with contextlib.ExitStack() as stack:
                    stack.enter_context(mock.patch.object(encoding, "RAW_CACHE_DIR", str(raw_dir)))
                    stack.enter_context(mock.patch.object(pipeline, "CLIPS_DIR", str(clips_dir)))
                    stack.enter_context(mock.patch.object(pipeline, "_select_backend", return_value=(lambda urls: meta, lambda *a, **k: [])))
                    stack.enter_context(mock.patch.object(pipeline, "load_style", return_value={
                        "canvas": {"width": 1920, "height": 1080, "fps": 30},
                        "transition": {"duration": 1.0},
                    }))
                    stack.enter_context(mock.patch.object(pipeline, "detect_render_backend", return_value=None))
                    stack.enter_context(mock.patch.object(pipeline, "cached_clip", return_value=None))
                    stack.enter_context(mock.patch.object(pipeline, "pick_clip", return_value=(60.0, 75.0)))
                    stack.enter_context(mock.patch.object(pipeline, "download_song", side_effect=fake_download))
                    stack.enter_context(mock.patch.object(pipeline, "_clip_failure_reason", return_value=None))
                    stack.enter_context(mock.patch.object(pipeline, "encode_song", return_value="seg_2.mp4"))
                    stack.enter_context(mock.patch.object(pipeline, "encode_transition", return_value="trans.mp4"))
                    stack.enter_context(mock.patch.object(pipeline, "concatenate_clips"))
                    stack.enter_context(mock.patch.object(pipeline, "save_run_state"))
                    stack.enter_context(mock.patch.object(thumbnail, "generate_chart_thumbnail", side_effect=fake_generate))
                    with contextlib.redirect_stdout(io.StringIO()):
                        pipeline.run_pipeline(
                            csv_file=str(csv_path),
                            offline=offline_flag,
                            download_workers=1,
                            encode_workers=1,
                        )

                self.assertEqual(sorted(r["title"] for r in captured["rows"]), ["Dropped Song", "Surviving Song"])
                self.assertEqual(captured["allow_remote"], expected_allow_remote)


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



class SiblingThumbnailUploadTest(unittest.TestCase):
    LANDSCAPE = (1920, 1080)
    VERTICAL = (1080, 1920)

    def _make_dir(self, tmp_dir: Path) -> Path:
        video = tmp_dir / "final_compilation.mp4"
        video.write_bytes(b"0" * 512)
        return video

    def _save_thumb(self, path: Path) -> Path:
        Image.new("RGB", (64, 36), (19, 36, 94)).save(path, format="PNG" if path.suffix == ".png" else "JPEG")
        return path

    def _dry_run(self, video: Path, size, **kwargs):
        with mock.patch.object(youtube_upload, "probe_video_size", return_value=size) as probe:
            result = youtube_upload.upload_video(video, title="Chart", dry_run=True, **kwargs)
        return result, probe

    def test_landscape_upload_attaches_first_valid_sibling_in_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = self._make_dir(root)
            png = self._save_thumb(root / "final_compilation-thumb.png")
            result, _ = self._dry_run(video, self.LANDSCAPE)
            self.assertEqual(result["thumbnail_path"], str(png))
            self.assertIn(f"Thumbnail: attaching sibling {png}", result["notices"])

            jpg = self._save_thumb(root / "final_compilation-thumb.jpg")
            result, _ = self._dry_run(video, self.LANDSCAPE)
            self.assertEqual(result["thumbnail_path"], str(jpg))

            chart_thumb = self._save_thumb(root / "thumbnail.jpg")
            result, _ = self._dry_run(video, self.LANDSCAPE)
            self.assertEqual(result["thumbnail_path"], str(chart_thumb))
            self.assertEqual(result["thumbnail_bytes"], chart_thumb.stat().st_size)

            chart_thumb.write_bytes(b"x" * (youtube_upload.MAX_THUMBNAIL_BYTES + 1))
            result, _ = self._dry_run(video, self.LANDSCAPE)
            self.assertEqual(result["thumbnail_path"], str(jpg))
            self.assertTrue(any("skipped sibling thumbnail" in n for n in result["notices"]))

    def test_no_sibling_uploads_without_thumbnail_and_skips_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = self._make_dir(Path(tmp))
            result, probe = self._dry_run(video, self.LANDSCAPE)
            self.assertNotIn("thumbnail_path", result)
            probe.assert_not_called()

    def test_vertical_short_and_unreadable_video_skip_the_sibling(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = self._make_dir(root)
            sibling = self._save_thumb(root / "thumbnail.jpg")
            for size in (self.VERTICAL, None):
                with self.subTest(size=size):
                    result, _ = self._dry_run(video, size)
                    self.assertNotIn("thumbnail_path", result)
                    self.assertTrue(any(str(sibling) in n and "not attached" in n for n in result["notices"]))

    def test_explicit_thumbnail_overrides_sibling_and_opt_out_attaches_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = self._make_dir(root)
            self._save_thumb(root / "thumbnail.jpg")
            explicit = self._save_thumb(root / "custom.jpg")

            result, probe = self._dry_run(video, self.LANDSCAPE, thumbnail_path=explicit)
            self.assertEqual(result["thumbnail_path"], str(explicit))
            probe.assert_not_called()

            result, probe = self._dry_run(video, self.LANDSCAPE, auto_thumbnail=False)
            self.assertNotIn("thumbnail_path", result)
            probe.assert_not_called()

    def test_cli_no_thumbnail_flag_and_conflict_with_thumbnail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = self._make_dir(root)
            sibling = self._save_thumb(root / "thumbnail.jpg")

            def run_cli(*extra):
                stdout, stderr = io.StringIO(), io.StringIO()
                with mock.patch("sys.argv", ["run.py", "upload", str(video), "--title", "Chart", "--dry-run", *extra]), \
                     mock.patch.object(youtube_upload, "probe_video_size", return_value=self.LANDSCAPE), \
                     contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                    run.main()
                return json.loads(stdout.getvalue()), stderr.getvalue()

            payload, err = run_cli()
            self.assertEqual(payload["thumbnail_path"], str(sibling))
            self.assertIn(f"Thumbnail: attaching sibling {sibling}", err)

            payload, _ = run_cli("--no-thumbnail")
            self.assertNotIn("thumbnail_path", payload)

            with mock.patch("sys.argv", ["run.py", "upload", str(video), "--title", "Chart",
                                         "--thumbnail", str(sibling), "--no-thumbnail"]), \
                 contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
                run.main()
            self.assertEqual(ctx.exception.code, 2)

    def test_live_upload_sets_the_sibling_thumbnail_and_logs_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = self._make_dir(root)
            sibling = self._save_thumb(root / "thumbnail.jpg")
            insert_req = mock.MagicMock()
            insert_req.next_chunk.return_value = (None, {"id": "vidOK123456"})
            service = mock.MagicMock()
            service.videos.return_value.insert.return_value = insert_req
            service.thumbnails.return_value.set.return_value.execute.return_value = {"items": []}
            stdout = io.StringIO()
            with mock.patch("googleapiclient.http.MediaFileUpload", _FakeMediaFileUpload), \
                 mock.patch.object(youtube_upload, "probe_video_size", return_value=self.LANDSCAPE), \
                 contextlib.redirect_stdout(stdout):
                result = youtube_upload.upload_video(video, title="Chart", youtube_service=service)
            self.assertTrue(result["thumbnail_set"])
            self.assertEqual(result["thumbnail_path"], str(sibling))
            self.assertIn(f"Thumbnail: attaching sibling {sibling}", stdout.getvalue())
            service.thumbnails.return_value.set.assert_called_once()

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs ffmpeg and ffprobe")
    def test_probe_video_size_reads_real_landscape_and_vertical_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, size in (("wide.mp4", "64x36"), ("tall.mp4", "36x64")):
                path = Path(tmp) / name
                subprocess.run(
                    ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=c=blue:s={size}:d=0.2",
                     "-pix_fmt", "yuv420p", str(path)],
                    check=True, stdin=subprocess.DEVNULL,
                )
                width, height = (int(v) for v in size.split("x"))
                self.assertEqual(youtube_upload.probe_video_size(path), (width, height))
            self.assertIsNone(youtube_upload.probe_video_size(Path(tmp) / "missing.mp4"))


if __name__ == "__main__":
    unittest.main()
