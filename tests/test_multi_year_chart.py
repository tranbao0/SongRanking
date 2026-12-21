"""
Multi-year charts and song overrides: the override file, release-date,
merge and clip overrides at chart time, per-year blocks in playback order,
the saved chart state, and one chapter per year.
"""

import csv
import json
import os
import shutil
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

from .context import add_channel, add_snapshot, add_video, make_db

import charts
from registry import db
from render import chart_state
from shared import render_meta, youtube_upload
from shared.dates import today_kst

LINEUP_FIXTURE = Path(__file__).resolve().parent / "data" / "lineup_2006_2026.json"


def _write(path: Path, text: str) -> Path:
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


class SongOverridesFileTest(unittest.TestCase):
    def _load(self, text):
        path = _write(Path(self.enterContext(tempfile.TemporaryDirectory())) / "o.yaml", text)
        return charts.load_song_overrides(path)

    def test_loads_dates_merges_and_clips(self):
        overrides = self._load("""
            release_dates:
              aaaaaaaaaaa:
                date: '2007-09-13'
                source: https://example.org
              bbbbbbbbbbb: {date: 2008-02-01}
            merges:
              - song: One song
                videos: [ccccccccccc, ddddddddddd]
            representatives:
              - video: eeeeeeeeeee
        """)
        self.assertEqual(overrides.release_dates, {"aaaaaaaaaaa": "2007-09-13", "bbbbbbbbbbb": "2008-02-01"})
        self.assertEqual(overrides.merges, (("ccccccccccc", "ddddddddddd"),))
        self.assertEqual(overrides.representatives, frozenset({"eeeeeeeeeee"}))

    def test_invalid_entries_raise(self):
        for text, needle in (
            ("release_dates:\n  aaaaaaaaaaa: {date: '2007-13-01'}\n", "date"),
            ("merges:\n  - videos: [aaaaaaaaaaa]\n", "at least two"),
            ("merges:\n  - videos: [aaaaaaaaaaa, bbbbbbbbbbb]\n  - videos: [bbbbbbbbbbb, ccccccccccc]\n",
             "more than one merge"),
            ("representatives:\n  - video: ''\n", "video"),
        ):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, needle):
                self._load(text)

    def test_repo_file_holds_the_verified_lineup_corrections(self):
        overrides = charts.load_song_overrides()
        self.assertEqual(len(overrides.release_dates), 260)
        self.assertEqual(len(overrides.merges), 27)
        self.assertIn("QZBn1e9pr2Q", overrides.representatives)
        self.assertIn("8OAQ6RuYFGE", overrides.representatives)
        # Later uploads of older songs, dated by their original release.
        for video_id, day in (
            ("-CYezUeha1Q", "2006-07-20"),
            ("GYCD2KUB3WQ", "2006-11-22"),
            ("_6C5-abCx6g", "2006-12-04"),
            ("hPoRgIzXm5o", "2008-04-24"),
            ("zIRW_elc-rY", "2009-03-27"),
            ("LOXEVd-Z7NE", "2009-08-18"),
            ("qIt6KCwlFPw", "2009-11-13"),
            ("pcKR0LPwoYs", "2016-12-03"),
        ):
            self.assertEqual(overrides.release_dates.get(video_id), day, video_id)
        self.assertIn(("hPoRgIzXm5o", "P3a9-cKqWoU"), overrides.merges)
        self.assertIn(("yrLHPdZf-t8", "bmS-sBfQjLA"), overrides.merges)
        # Christmas songs split across two song groups.
        self.assertIn(("zi_6oaQyckM", "gfKPzQN_9ng"), overrides.merges)
        self.assertIn(("iGnVdD0vN8o", "gNLF7ysoc6w"), overrides.merges)
        # Group debut songs split across song groups.
        self.assertIn(("hVAc1Vf2ITU", "bKeU99EygzY"), overrides.merges)
        self.assertIn(("D968qfUZMUE", "G_ej20-QWng", "xaiNQDAx7Ag"), overrides.merges)


class MultiYearDefinitionTest(unittest.TestCase):
    def _load(self, yaml_text, name="t"):
        path = _write(Path(self.enterContext(tempfile.TemporaryDirectory())) / "charts.yaml", yaml_text)
        with mock.patch.object(charts, "CHARTS_FILE", path):
            return charts.load_definition(name)

    def test_marathon_chart_definition(self):
        definition = charts.load_definition("kpop_top10_by_year_2006_2026")
        self.assertEqual(definition["release_years"], (2006, 2026))
        self.assertEqual(definition["limit"], 10)
        self.assertTrue(definition["overrides"])
        self.assertFalse(definition["ranked"])
        self.assertEqual(definition["playback_order"], "reverse")
        self.assertEqual(definition["playlist"], "K-Pop Song Rankings")
        self.assertIsNone(definition.get("views_delta_days"))
        self.assertEqual(definition["thumbnail_hero"], "top")

    def test_invalid_fields_raise(self):
        base = "- name: t\n  genre: kpop\n  metric: cumulative\n  limit: 10\n"
        for extra, needle in (
            ("  release_years: [2010]\n", "release_years"),
            ("  release_years: [2012, 2010]\n", "release_years"),
            ("  release_years: 2010\n", "release_years"),
            ("  release_years: [2010, 2012]\n  release_year: 2011\n", "release_year"),
            ("  release_years: [2010, 2012]\n  entity: act\n", "song charts"),
            ("  overrides: yes please\n", "overrides"),
        ):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, needle):
                self._load(base + extra)
        with self.assertRaisesRegex(ValueError, "limit"):
            self._load("- name: t\n  genre: kpop\n  metric: cumulative\n  release_years: [2010, 2012]\n")


class MultiYearComputeChartTest(unittest.TestCase):
    """
    Upload dates put every song in 2008 except `late` (2009) and `y2007`.
    The override file moves `tell` to 2007, merges `tri` into `eng`'s song,
    and makes `kr` that song's clip.
    """

    def setUp(self):
        self.conn = make_db(keep_open=True)
        self.addCleanup(self.conn.really_close)
        self.enterContext(mock.patch.object(db, "get_connection", return_value=self.conn))
        self.enterContext(mock.patch.object(charts.snapshot, "take_snapshot"))
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.overrides_file = _write(tmp / "overrides.yaml", """
            release_dates:
              tell_______: {date: '2007-09-13'}
            merges:
              - videos: [eng________, tri________]
            representatives:
              - video: kr_________
        """)
        self.enterContext(mock.patch.object(charts, "OVERRIDES_FILE", self.overrides_file))
        add_channel(self.conn, "UC_a", genre="kpop", display_name="Artist A")
        today = today_kst().isoformat()
        for song_id, video_id, published, views in (
            (1, "tell_______", "2008-01-28T00:00:00Z", 300),
            (2, "eng________", "2008-12-14T00:00:00Z", 100),
            (2, "kr_________", "2008-09-22T00:00:00Z", 30),
            (3, "tri________", "2008-09-21T00:00:00Z", 5),
            (4, "plain______", "2008-05-01T00:00:00Z", 132),
            (5, "y2007______", "2007-03-01T00:00:00Z", 20),
            (6, "late_______", "2009-01-01T00:00:00Z", 999),
        ):
            add_video(self.conn, video_id, "UC_a", title=f"Artist A '{video_id.strip('_')}' MV",
                      published_at=published, song_id=song_id)
            add_snapshot(self.conn, video_id, today, views)
        self.conn.commit()

    def _chart(self, **extra):
        definition = {"name": "t", "genre": "kpop", "metric": "cumulative", "window_days": None,
                      "limit": 2, "release_years": (2007, 2008), "overrides": True, "ranked": False}
        definition.update(extra)
        with mock.patch.object(charts, "_load_definition", return_value=definition):
            return charts.compute_chart("t")

    def test_overrides_set_year_merge_songs_and_pick_the_clip(self):
        results = self._chart()
        self.assertEqual(
            [(r["chart_year"], r["year_rank"], r["id"], r["views"]) for r in results],
            [(2008, 1, "kr_________", 135), (2008, 2, "plain______", 132),
             (2007, 1, "tell_______", 300), (2007, 2, "y2007______", 20)],
        )
        tell = results[2]
        self.assertEqual((tell["release_year"], tell["release_date"]), (2007, "2007.09.13"))
        self.assertEqual(results[0]["release_date"], "2008.09.21")

    def test_clip_override_changes_only_the_clip(self):
        add_video(self.conn, "audio______", "UC_a", title="Artist A 'eng' (Official Audio)",
                  published_at="2008-12-20T00:00:00Z", song_id=2)
        add_snapshot(self.conn, "audio______", today_kst().isoformat(), 40)
        self.conn.commit()
        with_clip = self._chart()
        no_clip_file = _write(self.overrides_file.with_name("no_clip.yaml"), """
            release_dates:
              tell_______: {date: '2007-09-13'}
            merges:
              - videos: [eng________, tri________]
        """)
        with mock.patch.object(charts, "OVERRIDES_FILE", no_clip_file):
            without_clip = self._chart()

        clip_keys = {"id", "url", "title"}
        self.assertEqual(len(with_clip), len(without_clip))
        for picked, default in zip(with_clip, without_clip):
            self.assertEqual({k: v for k, v in picked.items() if k not in clip_keys},
                             {k: v for k, v in default.items() if k not in clip_keys})
        song = next(r for r in with_clip if r["views"] == 175)
        default = next(r for r in without_clip if r["views"] == 175)
        self.assertEqual((song["id"], default["id"]), ("kr_________", "eng________"))
        self.assertEqual((song["chart_year"], song["year_rank"], song["release_date"]), (2008, 1, "2008.09.21"))
        self.assertEqual(song["view_sources"], [("MV", 77), ("AUDIO", 23)])

    def test_charts_without_overrides_keep_registry_songs(self):
        results = self._chart(overrides=False)
        self.assertEqual(
            [(r["chart_year"], r["id"]) for r in results],
            [(2008, "tell_______"), (2008, "plain______"), (2007, "y2007______")],
        )

    def test_rows_carry_no_chart_history(self):
        for row in self._chart():
            self.assertFalse({"peak", "last_rank", "months_on_chart", "views_gained"} & row.keys())

    def test_two_runs_save_year_blocks_without_movement(self):
        csv_path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "t.csv"
        for run_views in (0, 50):
            if run_views:
                add_snapshot(self.conn, "plain______", "2099-01-01", 132 + run_views)
                self.conn.commit()
            history = chart_state.load_history(csv_path)
            songs = chart_state.songs_from_search(self._chart(), history)
            songs = chart_state.pre_fetch_all(songs, None, preserve_order=True, ranked=False)
            chart_state.save_run_state(songs, csv_path, ranked=False)
        played = list(reversed(songs))
        self.assertEqual(
            [(s["chart_year"], s["year_rank"]) for s in played],
            [("2007", "2"), ("2007", "1"), ("2008", "2"), ("2008", "1")],
        )
        self.assertEqual([s["rank"] for s in songs], ["1", "2", "3", "4"])
        for song in songs:
            self.assertEqual((song["_rank_change"], song["peak"], song["_views_gained"]), ("", "", None))
        with csv_path.open(encoding="utf-8") as handle:
            saved = list(csv.DictReader(handle))
        self.assertEqual([(r["chart_year"], r["year_rank"]) for r in saved],
                         [("2008", "1"), ("2008", "2"), ("2007", "1"), ("2007", "2")])
        self.assertTrue(all(r["peak"] == r["last_rank"] == r["months_on_chart"] == "" for r in saved))


class YearChapterTest(unittest.TestCase):
    def _csv(self, root: Path, years: range, per_year: int) -> Path:
        path = root / "kpop_top10_by_year.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["rank", "title", "artist", "url", "start", "end", "chart_year", "year_rank"])
            position = 0
            for year in reversed(years):
                for year_rank in range(1, per_year + 1):
                    position += 1
                    writer.writerow([position, f"Song {year}-{year_rank}", "Artist",
                                     "https://youtu.be/aaaaaaaaaaa", "60", "75", year, year_rank])
        return path

    def test_one_chapter_per_year_from_the_render_song_starts(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        csv_path = self._csv(root, range(2006, 2009), 2)
        video = root / "final_compilation.mp4"
        video.write_bytes(b"0" * 64)
        starts = {"6": 0.0, "5": 14.4, "4": 30.2, "3": 44.6, "2": 61.0, "1": 75.4}
        render_meta.write_sidecar(root, {"song_starts": starts})
        lines = youtube_upload.build_tracklist_lines(csv_path, video_path=video)
        self.assertEqual(lines, [("0:00 2006", None), ("0:30 2007", None), ("1:01 2008", None)])

    def test_marathon_chapters_count_order_and_length(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        csv_path = self._csv(root, range(2006, 2027), 10)
        video = root / "final_compilation.mp4"
        video.write_bytes(b"0" * 64)
        render_meta.write_sidecar(root, {"song_starts": {str(210 - i): i * 14.4 for i in range(210)}})
        lines = youtube_upload.build_tracklist_lines(csv_path, video_path=video)
        self.assertEqual([line.split(" ")[1] for line, _ in lines], [str(y) for y in range(2006, 2027)])
        self.assertEqual(lines[0][0], "0:00 2006")
        self.assertEqual(lines[1][0], "2:24 2007")
        description, kept, dropped, _ = youtube_upload.compose_description("Top 10 by year", lines)
        self.assertEqual((kept, dropped), (21, 0))
        self.assertLess(len(description), 5000)

    def test_year_chart_without_recorded_song_starts_fails_loudly(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        csv_path = self._csv(root, range(2006, 2009), 2)
        video = root / "final_compilation.mp4"
        video.write_bytes(b"0" * 64)
        render_meta.write_sidecar(root, {"intro_duration": 4.0})
        for kwargs in ({"video_path": video}, {"clip_duration": 15.0, "overlap": 0.6, "intro_duration": 0.0}):
            with self.subTest(**{k: str(v) for k, v in kwargs.items()}):
                with self.assertRaisesRegex(ValueError, "year-by-year chart"):
                    youtube_upload.build_tracklist_lines(csv_path, **kwargs)


@unittest.skipUnless(os.environ.get("SONGRANKING_LINEUP_DB"), "set SONGRANKING_LINEUP_DB to a registry DB copy")
class MarathonLineupTest(unittest.TestCase):
    """The approved 2006-2026 lineup, rebuilt from a copy of the registry DB."""

    def test_chart_matches_the_approved_lineup(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        db_copy = tmp / "registry.db"
        shutil.copyfile(os.environ["SONGRANKING_LINEUP_DB"], db_copy)
        self.enterContext(mock.patch.object(db, "LOCAL_WORKING_DB_PATH", db_copy))
        self.enterContext(mock.patch.object(charts.snapshot, "take_snapshot"))
        results = charts.compute_chart("kpop_top10_by_year_2006_2026")
        got = sorted((r["chart_year"], r["year_rank"], r["id"]) for r in results)
        expected = sorted(tuple(row) for row in json.loads(LINEUP_FIXTURE.read_text(encoding="utf-8")))
        self.assertEqual(len(results), 210)
        self.assertEqual([d for d in got if d not in expected], [])
        for row in results:
            self.assertEqual(row["release_year"], row["chart_year"])


if __name__ == "__main__":
    unittest.main()
