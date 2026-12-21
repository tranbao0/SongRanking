import contextlib
import io
import json
import os
import re
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

from . import context  # noqa: F401

import yaml

import charts
import run
from shared import config, render_meta, youtube_upload

from .test_shorts_titles import LONG_FORM_TITLES

DAY = date(2026, 12, 18)
EDITION_TITLES = {
    "kpop_girl_group_top100": "Top 100 Most Viewed K-Pop Girl Group Songs of All Time (Dec 2026)",
    "kpop_boy_group_top100": "Top 100 Most Viewed K-Pop Boy Group Songs of All Time (Dec 2026)",
    "kpop_3rd_gen_top100": "Top 100 Most Viewed 3rd Gen K-Pop Songs of All Time (Dec 2026)",
    "kpop_4th_gen_top100": "Top 100 Most Viewed 4th Gen K-Pop Songs of All Time (Dec 2026)",
    "kpop_girl_group_top50": "Top 50 Most Viewed K-Pop Girl Group Songs of All Time (Dec 2026)",
    "kpop_boy_group_top50": "Top 50 Most Viewed K-Pop Boy Group Songs of All Time (Dec 2026)",
    "kpop_3rd_gen_top50": "Top 50 Most Viewed 3rd Gen K-Pop Songs of All Time (Dec 2026)",
    "kpop_girl_group_top_song_each_15": "Top 15 Most Viewed K-Pop Songs From Each Girl Group (Dec 2026)",
    "kpop_group_debut_top100": "Top 100 Most Viewed K-Pop Group Debut Songs of All Time (Dec 2026)",
}
EDITION_DATE_RE = re.compile(r" \((?:[A-Z][a-z]{2}|[A-Z][a-z]+) \d{4}\)$")


def _definitions() -> dict[str, dict]:
    return {entry["name"]: entry for entry in yaml.safe_load(config.CHARTS_FILE.read_text(encoding="utf-8"))}


def _write_rows(path: Path, count: int, *, long_names: bool = False) -> None:
    lines = ["rank,title,artist,url,start,end"]
    for rank in range(1, count + 1):
        if long_names:
            title = f"아주 긴 랭킹 노래 제목 {rank:03d} (Very Long Ranked Song Title Number {rank:03d})"
            artist = f"Artist Group {rank:03d}"
        else:
            title = f"Song {rank}"
            artist = f"Artist {rank}"
        lines.append(f"{rank},{title},{artist},https://www.youtube.com/watch?v=vid{rank:08d},60,75")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class EvergreenLongFormTitleTest(unittest.TestCase):
    def setUp(self):
        self.definitions = _definitions()

    def test_each_evergreen_chart_gets_its_edition_title(self):
        for name, title in EDITION_TITLES.items():
            with self.subTest(chart=name):
                self.assertTrue(youtube_upload.is_evergreen_long_form(self.definitions[name]))
                self.assertEqual(youtube_upload.default_chart_title(name, target_date=DAY), title)
                self.assertEqual(LONG_FORM_TITLES[name], title)
                self.assertEqual(youtube_upload.validate_title(title), title)

    def test_every_evergreen_chart_in_the_config_is_dated(self):
        for name, definition in self.definitions.items():
            if not youtube_upload.is_evergreen_long_form(definition):
                continue
            with self.subTest(chart=name):
                title = youtube_upload.default_chart_title(name, target_date=DAY)
                self.assertIsNotNone(title)
                self.assertRegex(title, EDITION_DATE_RE)
                self.assertNotIn("(One Song Each)", title)

    def test_published_evergreen_charts_keep_a_views_baseline(self):
        for name, definition in self.definitions.items():
            if youtube_upload.is_evergreen_long_form(definition) and definition.get("playlist"):
                with self.subTest(chart=name):
                    self.assertIn(definition.get("views_delta_days"), (30, 90, 365))
        for name in EDITION_TITLES:
            with self.subTest(chart=name):
                self.assertEqual(self.definitions[name]["views_delta_days"], 90)
        self.assertEqual(self.definitions["kpop_alltime"]["views_delta_days"], 30)

    def test_edition_follows_the_chart_date(self):
        self.assertEqual(
            youtube_upload.default_chart_title("kpop_girl_group_top100", target_date=date(2027, 3, 2)),
            "Top 100 Most Viewed K-Pop Girl Group Songs of All Time (Mar 2027)",
        )
        self.assertEqual(
            youtube_upload.default_chart_title("kpop_3rd_gen_top100", active_count=98, target_date=DAY),
            "Top 98 Most Viewed 3rd Gen K-Pop Songs of All Time (Dec 2026)",
        )

    def test_other_charts_keep_their_titles(self):
        self.assertEqual(
            youtube_upload.default_chart_title("kpop_alltime", target_date=DAY),
            "The ACTUAL Top 200 Most Viewed K-Pop Songs of All Time (December 2026)",
        )
        for name, definition in self.definitions.items():
            if name == "kpop_alltime" or youtube_upload.is_evergreen_long_form(definition):
                continue
            with self.subTest(chart=name):
                self.assertIsNone(youtube_upload.default_chart_title(name, target_date=DAY))
        for name in (
            "kpop_top10_by_year_2006_2026", "kpop_new_week", "kpop_released_today", "kpop_top_year",
            "kpop_songs_of_year", "kpop_2026_top10_short", "kpop_4th_gen_girl_group_top10",
            "kpop_3rd_gen_top_song_each_short", "kpop_4th_gen_girl_group_acts_top20",
        ):
            with self.subTest(chart=name):
                self.assertFalse(youtube_upload.is_evergreen_long_form(self.definitions[name]))


class EvergreenLongFormDescriptionTest(unittest.TestCase):
    def test_views_date_follows_the_opener(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "rows.csv"
            _write_rows(csv_path, 3)
            for name in EDITION_TITLES:
                with self.subTest(chart=name):
                    body, info = youtube_upload.build_video_body(
                        tracklist_csv=csv_path, chart_name=name, target_date=DAY,
                    )
                    self.assertEqual(body["snippet"]["title"], youtube_upload.default_chart_title(
                        name, active_count=3, target_date=DAY,
                    ))
                    parts = body["snippet"]["description"].split("\n\n")
                    self.assertTrue(parts[0].startswith("Featuring #"))
                    self.assertEqual(parts[1], "Views as of Dec 18, 2026.")
                    self.assertTrue(parts[2].startswith("0:00 3. "))
                    self.assertEqual(info["chapter_count"], 3)

    def test_given_description_is_left_as_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "rows.csv"
            _write_rows(csv_path, 2)
            body, _ = youtube_upload.build_video_body(
                description="Custom text.", tracklist_csv=csv_path,
                chart_name="kpop_girl_group_top100", target_date=DAY,
            )
            self.assertTrue(body["snippet"]["description"].startswith("Custom text.\n\n0:00 "))
            self.assertNotIn("Views as of", body["snippet"]["description"])

    def test_views_date_stays_when_the_chapters_fill_the_description(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "rows.csv"
            _write_rows(csv_path, 100, long_names=True)
            body, info = youtube_upload.build_video_body(
                tracklist_csv=csv_path, chart_name="kpop_girl_group_top100", target_date=DAY,
            )
            desc = body["snippet"]["description"]
            self.assertLessEqual(len(desc.encode("utf-8")), youtube_upload.MAX_DESCRIPTION_BYTES)
            self.assertEqual(info["chapter_count"], 100)
            head, as_of, chapters = desc.split("\n\n", 2)
            self.assertIn("#KPop", head)
            self.assertEqual(as_of, "Views as of Dec 18, 2026.")
            self.assertTrue(chapters.startswith("0:00 100"))

    def test_non_evergreen_charts_get_no_views_date(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "rows.csv"
            _write_rows(csv_path, 3)
            for name in ("kpop_2026_top10_short", "kpop_top10_by_year_2006_2026", "kpop_songs_of_year"):
                with self.subTest(chart=name):
                    body, _ = youtube_upload.build_video_body(
                        title="Test Chart", tracklist_csv=csv_path, chart_name=name, target_date=DAY,
                    )
                    self.assertNotIn("Views as of", body["snippet"]["description"])

    def test_views_date_stays_when_the_opener_shrinks(self):
        opener = "Featuring #ActOne, #ActTwo, #ActThree, #ActFour and more across #KPop."
        short_opener = "#ActOne #ActTwo #ActThree #ActFour #KPop"
        as_of = "Views as of Dec 18, 2026."
        lines = [(f"{i}:00 Act - Song {i}", None) for i in range(9)]
        used = len(youtube_upload.compose_description("\n\n".join((short_opener, as_of)), lines)[0].encode("utf-8"))
        last = "9:00 Act - "
        lines.append((last + "x" * (youtube_upload.MAX_DESCRIPTION_BYTES - used - 1 - len(last)), None))
        desc, kept, dropped, _ = youtube_upload._compose_generated_description(opener, "", lines, as_of=as_of)
        self.assertEqual((kept, dropped), (10, 0))
        self.assertEqual(len(desc.encode("utf-8")), youtube_upload.MAX_DESCRIPTION_BYTES)
        self.assertEqual(desc.split("\n\n")[:2], [short_opener, as_of])


class EvergreenLongFormUploadCommandTest(unittest.TestCase):
    def test_upload_without_title_or_date_dates_the_title_and_description(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_dir = root / "cfg"
            cfg_dir.mkdir()
            video = root / "out.mp4"
            video.write_bytes(b"mp4bytes")
            csv_path = root / "tracklist.csv"
            _write_rows(csv_path, 3)
            render_meta.write_sidecar(root, {"song_starts": {"3": 0.0, "2": 15.0, "1": 30.0}})
            stdout = io.StringIO()
            with mock.patch.dict(os.environ, {"SONGRANKING_CONFIG_DIR": str(cfg_dir)}, clear=False), \
                 mock.patch("sys.argv", [
                     "run.py", "upload", str(video), "--tracklist-csv", str(csv_path),
                     "--chart-name", "kpop_girl_group_top100", "--privacy", "public", "--dry-run",
                 ]), \
                 mock.patch.object(run.config, "load_env"), \
                 mock.patch.object(run.config, "configure_console"), \
                 contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
                run.main()
            payload = json.loads(stdout.getvalue())
        today = charts.today_kst()
        snippet = payload["body"]["snippet"]
        self.assertEqual(
            snippet["title"],
            youtube_upload.default_chart_title("kpop_girl_group_top100", active_count=3, target_date=today),
        )
        self.assertTrue(snippet["title"].endswith(f"({youtube_upload._title_month_year(today)})"))
        parts = snippet["description"].split("\n\n")
        self.assertTrue(parts[0].startswith("Featuring #"))
        self.assertEqual(parts[1], youtube_upload.views_as_of_line(today))
        self.assertTrue(parts[2].startswith("0:00 3. "))


if __name__ == "__main__":
    unittest.main()
