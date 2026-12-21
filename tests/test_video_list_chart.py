"""Curated video list charts: the video_list filter and the Christmas chart titles."""

import csv
import re
import tempfile
import textwrap
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

from .context import add_channel, add_snapshot, add_video

import charts
from registry import db
from shared import youtube_upload
from shared.dates import today_kst

DAY = date(2026, 12, 19)


class VideoListFilterTest(unittest.TestCase):
    def setUp(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.tmp = tmp
        self.enterContext(mock.patch.object(db, "LOCAL_WORKING_DB_PATH", tmp / ".registry_working.db"))
        self.conn = db.get_connection()
        self.addCleanup(self.conn.close)
        self.take_snapshot = self.enterContext(mock.patch.object(charts.snapshot, "take_snapshot"))
        today = today_kst().isoformat()
        add_channel(self.conn, "UC_a", "kpop", "Act A", "wikidata")
        add_channel(self.conn, "UC_b", "kpop", "Act B", "wikidata")
        songs = (
            # song_id, channel, title, [(video_id, views)]
            (1, "UC_a", "Act A 'Snow' MV", [("snow_mv_001", 500), ("snow_live01", 900)]),
            (2, "UC_b", "Act B 'Bells' MV", [("bells_mv_01", 1000)]),
            (3, "UC_a", "Act A 'Summer' MV", [("summer_mv_1", 9000)]),
            (4, "UC_b", "Act B 'Carol' MV", [("carol_mv_01", 300)]),
        )
        for song_id, channel, title, videos in songs:
            self.conn.execute(
                "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) VALUES (?, ?, ?, '2026-01-01')",
                (song_id, channel, title),
            )
            for video_id, views in videos:
                add_video(self.conn, video_id, channel, title=title, published_at="2020-12-01T00:00:00Z",
                          song_id=song_id)
                add_snapshot(self.conn, video_id, today, views)
        self.conn.commit()

    def _list(self, *ids) -> str:
        path = self.tmp / "list.yaml"
        path.write_text("".join(f"- video_id: {vid}  # comment\n" for vid in ids), encoding="utf-8")
        return str(path)

    def _compute(self, video_list, **overrides):
        definition = {
            "name": "list_test", "genre": "kpop", "metric": "cumulative", "window_days": None,
            "limit": 10, "video_list": video_list, **overrides,
        }
        with mock.patch.object(charts, "_load_definition", return_value=definition):
            return charts.compute_chart("list_test")

    def test_keeps_only_listed_songs_ranked_by_combined_views(self):
        # A listed live clip picks its whole song; the song ranks by every upload's views.
        rows = self._compute(self._list("snow_live01", "bells_mv_01", "carol_mv_01"))
        self.assertEqual([(r["id"], r["views"]) for r in rows],
                         [("snow_live01", 1400), ("bells_mv_01", 1000), ("carol_mv_01", 300)])
        self.assertNotIn("summer_mv_1", [r["id"] for r in rows])

    def test_limit_applies_after_the_list(self):
        rows = self._compute(self._list("snow_mv_001", "bells_mv_01", "carol_mv_01"), limit=2)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["views"], 1400)

    def test_every_listed_song_gets_fresh_views(self):
        self._compute(self._list("snow_mv_001", "bells_mv_01", "carol_mv_01"), limit=1)
        refreshed = set(self.take_snapshot.call_args.kwargs["video_ids"])
        self.assertEqual(refreshed, {"snow_mv_001", "snow_live01", "bells_mv_01", "carol_mv_01"})

    def test_a_listed_video_missing_from_the_registry_stops_the_chart(self):
        with self.assertRaisesRegex(ValueError, "missing from the registry: gone_video1"):
            self._compute(self._list("snow_mv_001", "gone_video1"))

    def test_list_file_validation(self):
        with self.assertRaisesRegex(ValueError, "file not found"):
            charts.load_video_list(str(self.tmp / "nope.yaml"))
        bad = self.tmp / "bad.yaml"
        for text in ("[]\n", "- video_id: short\n", "a: b\n"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                bad.write_text(text, encoding="utf-8")
                charts.load_video_list(str(bad))
        bad.write_text("- abcdefghijk\n- video_id: ABCDEFGHIJK\n", encoding="utf-8")
        self.assertEqual(charts.load_video_list(str(bad)), {"abcdefghijk", "ABCDEFGHIJK"})

    def test_load_definition_checks_the_list(self):
        charts_file = self.tmp / "charts.yaml"
        charts_file.write_text(textwrap.dedent(f"""\
            - name: listed
              genre: kpop
              metric: cumulative
              window_days: null
              limit: 5
              video_list: {self.tmp / 'missing.yaml'}
            """), encoding="utf-8")
        with mock.patch.object(charts, "CHARTS_FILE", charts_file), \
             self.assertRaisesRegex(ValueError, "'listed' video_list file not found"):
            charts.load_definition("listed")


class ChristmasChartsTest(unittest.TestCase):
    def test_both_charts_load_from_the_curated_list(self):
        short = charts.load_definition("kpop_christmas_top10_short")
        long_form = charts.load_definition("kpop_christmas_top50")
        self.assertEqual(short["video_list"], long_form["video_list"])
        ids = charts.load_video_list(long_form["video_list"])
        self.assertGreaterEqual(len(ids), long_form["limit"])
        self.assertEqual((short["limit"], short["style"], short["clip_duration"]), (10, "style_shorts_ranked.json", 5.2))
        self.assertEqual((long_form["limit"], long_form["style"], long_form["clip_duration"]), (50, "style.json", 15.0))
        self.assertEqual(long_form["views_delta_days"], 365)
        self.assertTrue(short["overrides"] and long_form["overrides"])
        self.assertEqual((long_form["thumbnail_hero"], long_form["thumbnail_layout"]), ("top", "multi_face"))
        self.assertEqual(long_form["thumbnail_title"], ["TOP 50", "CHRISTMAS"])

    def test_long_form_title_tags_and_views_date(self):
        self.assertEqual(
            youtube_upload.default_chart_title("kpop_christmas_top50", target_date=DAY),
            "Top 50 Most Viewed K-Pop Christmas Songs of All Time (Dec 2026)",
        )
        self.assertIsNone(youtube_upload.default_chart_title("kpop_christmas_top10_short", target_date=DAY))
        tags = youtube_upload.build_default_tags(charts.load_definition("kpop_christmas_top50"), [], target_day=DAY)
        for tag in ("kpop christmas songs", "most viewed kpop christmas songs", "kpop christmas"):
            self.assertIn(tag, tags)
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "rows.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["rank", "title", "artist", "url", "start", "end"])
                for rank, artist in ((1, "Stray Kids"), (2, "EXO"), (3, "TWICE")):
                    writer.writerow([rank, f"Song {rank}", artist, f"https://www.youtube.com/watch?v=vid{rank:08d}", 60, 75])
            body, _ = youtube_upload.build_video_body(
                tracklist_csv=csv_path, chart_name="kpop_christmas_top50", target_date=DAY,
            )
        snippet = body["snippet"]
        self.assertEqual(snippet["title"], "Top 3 Most Viewed K-Pop Christmas Songs of All Time (Dec 2026)")
        parts = snippet["description"].split("\n\n")
        self.assertTrue(parts[0].startswith("Featuring #StrayKids, #EXO and #TWICE"), parts[0])
        self.assertIn("#KPop", parts[0])
        self.assertEqual(parts[1], "Views as of Dec 19, 2026.")
        self.assertIn("kpop christmas songs", snippet["tags"])

    def test_short_title_files_in_the_shorts_playlist_only(self):
        pattern = re.compile(charts.load_definition("kpop_christmas_top10_short")["upload_title_pattern"], re.I)
        self.assertTrue(pattern.search("Top 10 Most Viewed K-Pop Christmas Songs of All Time"))
        self.assertFalse(pattern.search("Top 50 Most Viewed K-Pop Christmas Songs of All Time (Dec 2026)"))
        self.assertFalse(pattern.search("Top 10 Most Viewed K-Pop Christmas Songs of All Time Ever"))


class GroupDebutChartsTest(unittest.TestCase):
    def test_both_charts_load_from_the_curated_list(self):
        short = charts.load_definition("kpop_group_debut_top10_short")
        long_form = charts.load_definition("kpop_group_debut_top100")
        self.assertEqual(short["video_list"], long_form["video_list"])
        path = charts.video_list_path(long_form["video_list"])
        listed = [line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("- video_id:")]
        ids = charts.load_video_list(long_form["video_list"])
        self.assertEqual(len(ids), len(listed))
        self.assertGreaterEqual(len(ids), 110)
        self.assertEqual((short["limit"], short["style"], short["clip_duration"]), (10, "style_shorts_ranked.json", 5.2))
        self.assertEqual((short["header_title"], short["header_subtitle"]), ("K-POP DEBUT SONGS", "TOP 10"))
        self.assertEqual(short["intro_title"], ["MOST VIEWED", "K-POP DEBUT", "SONGS"])
        self.assertEqual((long_form["limit"], long_form["style"], long_form["clip_duration"]), (100, "style.json", 15.0))
        self.assertEqual(long_form["views_delta_days"], 90)
        self.assertEqual((long_form["thumbnail_hero"], long_form["thumbnail_layout"]), ("top", "multi_face"))
        self.assertEqual(long_form["thumbnail_title"], ["TOP 100", "K-POP DEBUTS"])

    def test_long_form_title_tags_and_views_date(self):
        self.assertEqual(
            youtube_upload.default_chart_title("kpop_group_debut_top100", target_date=DAY),
            "Top 100 Most Viewed K-Pop Group Debut Songs of All Time (Dec 2026)",
        )
        self.assertIsNone(youtube_upload.default_chart_title("kpop_group_debut_top10_short", target_date=DAY))
        tags = youtube_upload.build_default_tags(charts.load_definition("kpop_group_debut_top100"), [], target_day=DAY)
        for tag in (
            "kpop group debut songs", "most viewed kpop group debut songs",
            "kpop debut songs", "most viewed kpop debut songs", "kpop debut mv",
        ):
            self.assertIn(tag, tags)
        self.assertEqual(
            youtube_upload.views_as_of_line(DAY), "Views as of Dec 19, 2026.",
        )

    def test_short_title_files_in_the_shorts_playlist_only(self):
        pattern = re.compile(charts.load_definition("kpop_group_debut_top10_short")["upload_title_pattern"], re.I)
        self.assertTrue(pattern.search("Top 10 Most Viewed K-Pop Group Debut Songs of All Time"))
        self.assertFalse(pattern.search("Top 100 Most Viewed K-Pop Group Debut Songs of All Time (Dec 2026)"))


if __name__ == "__main__":
    unittest.main()
