"""
End-to-end cover for charts.compute_chart, exercising the view lookup
through the rendering path - including song grouping, where a chart
entry's view count is the sum across its videos.

Chart definitions are stubbed rather than read from data/charts.yaml, so
these tests don't break when a real chart's limit or window is retuned.
"""

import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

from .context import make_db, add_channel, add_video, add_snapshot

import charts
from render import chart_state
from shared.title_cleaner import normalize_chart_artists
from registry import db, discovery
from shared.dates import today_kst


class ComputeChartTest(unittest.TestCase):
    def setUp(self):
        self.conn = make_db(keep_open=True)
        self.addCleanup(self.conn.really_close)
        self.today = today_kst()

        patcher = mock.patch.object(db, "get_connection", return_value=self.conn)
        patcher.start()
        self.addCleanup(patcher.stop)
        # Snapshots here sit on the KST chart day; the live refresh keys on the host day.
        self.enterContext(mock.patch.object(charts.snapshot, "take_snapshot"))

        add_channel(self.conn, "UC_a", genre="kpop", display_name="Artist A")

    def _define(self, **overrides):
        definition = {"name": "t", "genre": "kpop", "metric": "cumulative",
                      "window_days": None, "limit": 10}
        definition.update(overrides)
        return mock.patch.object(charts, "_load_definition", return_value=definition)

    def _snapshot(self, video_id, days_ago, views):
        add_snapshot(self.conn, video_id, (self.today - timedelta(days=days_ago)).isoformat(), views)

    def _published(self, days_ago):
        return (self.today - timedelta(days=days_ago)).isoformat() + "T00:00:00Z"

    def test_cumulative_sums_views_across_a_songs_uploads(self):
        """
        The whole point of grouping: an MV plus its dance practice is one
        chart entry whose total is both uploads combined.
        """
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (1, 'UC_a', 'Grouped Song', '2026-01-01')"
        )
        add_video(self.conn, "mv", "UC_a", title="Grouped Song (Official MV)", song_id=1)
        add_video(self.conn, "practice", "UC_a", title="Grouped Song (Dance Practice)", song_id=1)
        add_video(self.conn, "solo", "UC_a", title="Ungrouped Song", song_id=2)
        self._snapshot("mv", 0, 700)
        self._snapshot("practice", 0, 300)
        self._snapshot("solo", 0, 900)
        self.conn.commit()

        with self._define():
            results = charts.compute_chart("t")

        self.assertEqual([(r["title"], r["views"]) for r in results],
                         [("Grouped Song (Official MV)", 1000), ("Ungrouped Song", 900)])

    def test_representative_is_the_highest_viewed_member(self):
        """It supplies the url that actually gets downloaded."""
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (1, 'UC_a', 'Song', '2026-01-01')"
        )
        add_video(self.conn, "low", "UC_a", song_id=1)
        add_video(self.conn, "high", "UC_a", song_id=1)
        self._snapshot("low", 0, 10)
        self._snapshot("high", 0, 999)
        self.conn.commit()

        with self._define():
            self.assertEqual(charts.compute_chart("t")[0]["url"],
                             "https://www.youtube.com/watch?v=high")

    def test_gained_ranks_by_delta_and_skips_videos_without_a_baseline(self):
        add_video(self.conn, "steady", "UC_a", title="Steady", song_id=1)
        add_video(self.conn, "surging", "UC_a", title="Surging", song_id=2)
        add_video(self.conn, "brand_new", "UC_a", title="Brand New", song_id=3)
        self._snapshot("steady", 10, 1000)
        self._snapshot("steady", 0, 1100)
        self._snapshot("surging", 10, 500)
        self._snapshot("surging", 0, 5000)
        self._snapshot("brand_new", 0, 400)  # no history old enough to compare
        self.conn.commit()

        with self._define(metric="gained", window_days=7):
            results = charts.compute_chart("t")

        self.assertEqual([r["title"] for r in results], ["Surging", "Steady"])

    def test_newest_ranks_by_publish_date(self):
        add_video(self.conn, "old", "UC_a", title="Old", published_at="2020-01-01T00:00:00Z", song_id=1)
        add_video(self.conn, "new", "UC_a", title="New", published_at="2026-01-01T00:00:00Z", song_id=2)
        self._snapshot("old", 0, 100)
        self._snapshot("new", 0, 100)
        self.conn.commit()

        with self._define(metric="newest"):
            self.assertEqual([r["title"] for r in charts.compute_chart("t")], ["New", "Old"])

    def test_limit_is_applied(self):
        for i in range(5):
            add_video(self.conn, f"v{i}", "UC_a", title=f"Song {i}", song_id=i + 1)
            self._snapshot(f"v{i}", 0, i * 100)
        self.conn.commit()

        with self._define(limit=2):
            self.assertEqual(len(charts.compute_chart("t")), 2)

    def test_a_passed_limit_overrides_the_yaml_definitions_limit(self):
        """The CLI's --limit takes priority over data/charts.yaml's own limit."""
        for i in range(5):
            add_video(self.conn, f"v{i}", "UC_a", title=f"Song {i}", song_id=i + 1)
            self._snapshot(f"v{i}", 0, i * 100)
        self.conn.commit()

        with self._define(limit=2):
            self.assertEqual(len(charts.compute_chart("t", limit=4)), 4)
            self.assertEqual(len(charts.compute_chart("t")), 2)

    def test_videos_without_snapshots_do_not_chart(self):
        add_video(self.conn, "unmeasured", "UC_a", title="Unmeasured", song_id=1)
        self.conn.commit()

        with self._define():
            self.assertEqual(charts.compute_chart("t"), [])

    def test_ungrouped_videos_never_chart(self):
        """
        song_id NULL means a real video awaiting (re-)grouping - never
        treated as its own singleton chart entry.
        """
        add_video(self.conn, "teaser", "UC_a", title="Teaser")
        self._snapshot("teaser", 0, 999999)
        self.conn.commit()

        with self._define():
            self.assertEqual(charts.compute_chart("t"), [])

    def test_empty_registry_returns_no_results(self):
        """run_pipeline treats this as 'run sync first' rather than crashing."""
        self.conn.commit()
        with self._define():
            self.assertEqual(charts.compute_chart("t"), [])

    def test_unknown_metric_is_rejected(self):
        add_video(self.conn, "v1", "UC_a", song_id=1)
        self._snapshot("v1", 0, 1)
        self.conn.commit()

        with self._define(metric="nonsense"), self.assertRaises(ValueError):
            charts.compute_chart("t")

    def test_result_shape_matches_what_songs_from_search_consumes(self):
        add_video(self.conn, "v1", "UC_a", title="Song", published_at="2024-05-13T00:00:00Z", song_id=1)
        self._snapshot("v1", 0, 1234)
        self.conn.commit()

        with self._define():
            entry = charts.compute_chart("t")[0]

        self.assertEqual(
            set(entry),
            {"id", "title", "uploader", "views", "upload_date", "duration",
             "release_year", "release_date", "years_on_chart",
             "url", "view_sources"},
        )
        self.assertEqual(entry["view_sources"], [("MV", 100)])
        self.assertEqual(entry["release_date"], "2024.05.13")
        self.assertEqual(entry["uploader"], "Artist A")

    def test_published_within_days_boundary(self):
        """Includes songs released across the last N inclusive calendar days (0..N-1 days ago)."""
        add_video(self.conn, "today", "UC_a", title="Today", published_at=self._published(0), song_id=1)
        add_video(self.conn, "edge_in", "UC_a", title="Edge In", published_at=self._published(29), song_id=2)
        add_video(self.conn, "edge_out", "UC_a", title="Edge Out", published_at=self._published(30), song_id=3)
        add_video(self.conn, "older", "UC_a", title="Older", published_at=self._published(31), song_id=4)
        self._snapshot("today", 0, 400)
        self._snapshot("edge_in", 0, 300)
        self._snapshot("edge_out", 0, 500)
        self._snapshot("older", 0, 1000)
        self.conn.commit()

        with self._define(metric="cumulative", published_within_days=30):
            results = charts.compute_chart("t")

        self.assertEqual([r["title"] for r in results], ["Today", "Edge In"])

    def test_published_within_days_with_explicit_target_date_enforces_exact_inclusive_window(self):
        days = [
            (1, "before", "2026-11-28T12:00:00Z"),
            (2, "start", "2026-11-29T00:00:00Z"),
            (3, "mid", "2026-12-02T12:00:00Z"),
            (4, "end", "2026-12-05T14:59:59Z"),
            (5, "after", "2026-12-05T15:00:00Z"),
        ]
        for sid, vid, pub in days:
            add_video(self.conn, vid, "UC_a", title=vid, published_at=pub, song_id=sid)
            self._snapshot(vid, 0, 100 * sid)
        self.conn.commit()

        with self._define(metric="newest", published_within_days=7, limit=10), \
             mock.patch.object(charts.snapshot, "take_snapshot"):
            results = charts.compute_chart("t", target_date="2026-12-05")

        self.assertEqual([r["id"] for r in results], ["end", "mid", "start"])

    def test_published_within_days_unpinned_run_keeps_utc_ahead_uploads(self):
        tomorrow_pub = (self.today + timedelta(days=1)).isoformat() + "T01:00:00Z"
        add_video(self.conn, "kst_ahead", "UC_a", title="KST Ahead", published_at=tomorrow_pub, song_id=1)
        add_video(self.conn, "in_window", "UC_a", title="In Window", published_at=self._published(6), song_id=2)
        add_video(self.conn, "too_old", "UC_a", title="Too Old", published_at=self._published(7), song_id=3)
        self._snapshot("kst_ahead", 0, 300)
        self._snapshot("in_window", 0, 200)
        self._snapshot("too_old", 0, 900)
        self.conn.commit()

        with self._define(metric="newest", published_within_days=7, limit=10), \
             mock.patch.object(charts.snapshot, "take_snapshot"):
            results = charts.compute_chart("t")

        self.assertEqual([r["id"] for r in results], ["kst_ahead", "in_window"])

    def test_candidate_video_ids_and_gained_baseline_anchor_to_target_date(self):
        add_video(self.conn, "before", "UC_a", title="Before", published_at="2026-11-28T00:00:00Z", song_id=1)
        add_video(self.conn, "start", "UC_a", title="Start", published_at="2026-11-29T00:00:00Z", song_id=2)
        add_video(self.conn, "end", "UC_a", title="End", published_at="2026-12-05T00:00:00Z", song_id=3)
        add_video(self.conn, "after", "UC_a", title="After", published_at="2026-12-06T00:00:00Z", song_id=4)
        for vid in ("before", "start", "end", "after"):
            add_snapshot(self.conn, vid, "2026-11-28", 100)
            add_snapshot(self.conn, vid, "2026-12-05", 500)
        self.conn.commit()

        candidates = charts._candidate_video_ids(
            self.conn,
            "kpop",
            limit=10,
            published_within_days=7,
            target_date=date(2026, 12, 5),
            enforce_upper_bound=True,
        )
        self.assertEqual(set(candidates), {"start", "end"})

        # Baseline lookup with reference_date anchors (ref_day - window_days) to reference_date.
        add_video(self.conn, "old_base", "UC_a", title="Old Base", published_at="2026-01-01T00:00:00Z", song_id=5)
        add_video(self.conn, "late_base", "UC_a", title="Late Base", published_at="2026-01-01T00:00:00Z", song_id=6)
        add_snapshot(self.conn, "old_base", "2026-11-28", 1000)
        add_snapshot(self.conn, "old_base", "2026-12-06", 2000)
        add_snapshot(self.conn, "late_base", "2026-11-29", 1000)
        add_snapshot(self.conn, "late_base", "2026-12-06", 5000)
        self.conn.commit()

        views_dec5 = charts._latest_and_baseline_views(
            self.conn, "kpop", window_days=7, reference_date=date(2026, 12, 5),
        )
        self.assertEqual(views_dec5["old_base"]["baseline"], 1000)
        self.assertIsNone(views_dec5["late_base"]["baseline"])

        with self._define(metric="gained", window_days=7, limit=10), \
             mock.patch.object(charts.snapshot, "take_snapshot"):
            gained = charts.compute_chart("t", target_date="2026-12-05")
            rolling = charts.compute_chart("t", today=date(2026, 12, 5))
        self.assertEqual([r["id"] for r in rolling], [r["id"] for r in gained])
        self.assertIn("old_base", [r["id"] for r in gained])
        self.assertNotIn("late_base", [r["id"] for r in gained])

    def test_published_within_days_filters_before_sort_and_limit(self):
        for i in range(3):
            add_video(self.conn, f"old{i}", "UC_a", title=f"Old {i}",
                      published_at=self._published(400 + i), song_id=i + 1)
            self._snapshot(f"old{i}", 0, 10_000_000 + i)

        add_video(self.conn, "r_high", "UC_a", title="Recent High", published_at=self._published(200), song_id=10)
        add_video(self.conn, "r_mid", "UC_a", title="Recent Mid", published_at=self._published(100), song_id=11)
        add_video(self.conn, "r_low", "UC_a", title="Recent Low", published_at=self._published(50), song_id=12)
        self._snapshot("r_high", 0, 300)
        self._snapshot("r_mid", 0, 200)
        self._snapshot("r_low", 0, 100)
        self.conn.commit()

        with self._define(metric="cumulative", published_within_days=365, limit=2):
            results = charts.compute_chart("t")

        self.assertEqual([r["title"] for r in results], ["Recent High", "Recent Mid"])

    def test_published_within_days_with_newest_and_limit_override(self):
        for sid, days in ((1, 5), (2, 10), (3, 15), (4, 20), (5, 40), (6, 50)):
            add_video(self.conn, f"v{sid}", "UC_a", title=f"D{days}",
                      published_at=self._published(days), song_id=sid)
            self._snapshot(f"v{sid}", 0, 100)
        self.conn.commit()

        with self._define(metric="newest", published_within_days=30, limit=2):
            self.assertEqual([r["title"] for r in charts.compute_chart("t")], ["D5", "D10"])
            self.assertEqual([r["title"] for r in charts.compute_chart("t", limit=3)],
                             ["D5", "D10", "D15"])
            self.assertEqual([r["title"] for r in charts.compute_chart("t", limit=10)],
                             ["D5", "D10", "D15", "D20"])

    def test_published_within_days_uses_earliest_upload_of_song_group(self):
        """A recent secondary upload does not make an older song count as a new release."""
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (1, 'UC_a', 'Old Hit', '2026-01-01')"
        )
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (2, 'UC_a', 'Fresh Song', '2026-01-01')"
        )
        add_video(self.conn, "old_mv", "UC_a", title="Old Hit", published_at=self._published(400), song_id=1)
        add_video(self.conn, "old_dance", "UC_a", title="Old Hit", published_at=self._published(5), song_id=1)
        add_video(self.conn, "new_mv", "UC_a", title="Fresh Song", published_at=self._published(20), song_id=2)
        add_video(self.conn, "new_dance", "UC_a", title="Fresh Song", published_at=self._published(10), song_id=2)
        self._snapshot("old_mv", 0, 5000)
        self._snapshot("old_dance", 0, 100)
        self._snapshot("new_mv", 0, 400)
        self._snapshot("new_dance", 0, 200)
        self.conn.commit()

        with self._define(metric="cumulative", published_within_days=30):
            results = charts.compute_chart("t")

        self.assertEqual([(r["title"], r["views"]) for r in results], [("Fresh Song", 600)])

    def test_chart_without_published_within_days_is_unchanged(self):
        add_video(self.conn, "old", "UC_a", title="Old", published_at=self._published(500), song_id=1)
        add_video(self.conn, "new", "UC_a", title="New", published_at=self._published(10), song_id=2)
        self._snapshot("old", 0, 900)
        self._snapshot("new", 0, 100)
        self.conn.commit()

        with self._define(metric="cumulative"):
            results = charts.compute_chart("t")

        self.assertEqual([r["title"] for r in results], ["Old", "New"])

    def test_candidate_refresh_scopes_to_published_within_days_pool(self):
        """
        Older catalog hits must not crowd out qualifying songs from the
        candidate view refresh pool.
        """
        for i in range(5):
            add_video(self.conn, f"old{i}", "UC_a", published_at=self._published(500 + i), song_id=i + 1)
            self._snapshot(f"old{i}", 0, 10_000_000 + i)

        # Older than _CANDIDATE_RECENT_DAYS (90) so they rely on ranked-group
        # selection inside the 365-day qualifying pool.
        for i, views in enumerate((400, 300, 200, 100), start=1):
            add_video(self.conn, f"qual{i}", "UC_a", published_at=self._published(150), song_id=10 + i)
            self._snapshot(f"qual{i}", 0, views)
        self.conn.commit()

        captured = []
        with self._define(metric="cumulative", published_within_days=365, limit=1), \
             mock.patch.object(charts.snapshot, "take_snapshot",
                               side_effect=lambda video_ids=None: captured.extend(video_ids or [])):
            charts.compute_chart("t")

        self.assertEqual(set(captured), {"qual1", "qual2", "qual3"})

    def test_song_release_date_governs_filter_newest_sort_and_display(self):
        """
        A song group's release date is its earliest upload; filter, newest
        sort, and displayed release date/age fields all use that same date.
        """
        for sid, title in ((1, "Older With Extra"), (2, "Newer MV"), (3, "Catalog With Extra")):
            self.conn.execute(
                "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
                "VALUES (?, 'UC_a', ?, '2026-01-01')",
                (sid, title),
            )
        # Song 1: MV 28 days ago, higher-viewed dance practice 1 day ago.
        add_video(self.conn, "s1_mv", "UC_a", title="Older With Extra", published_at=self._published(28), song_id=1)
        add_video(self.conn, "s1_dance", "UC_a", title="Older With Extra", published_at=self._published(1), song_id=1)
        # Song 2: MV 3 days ago.
        add_video(self.conn, "s2_mv", "UC_a", title="Newer MV", published_at=self._published(3), song_id=2)
        # Song 3: MV 400 days ago, extra upload 2 days ago.
        add_video(self.conn, "s3_mv", "UC_a", title="Catalog With Extra", published_at=self._published(400), song_id=3)
        add_video(self.conn, "s3_extra", "UC_a", title="Catalog With Extra", published_at=self._published(2), song_id=3)

        for vid, views in (("s1_mv", 100), ("s1_dance", 500), ("s2_mv", 200),
                           ("s3_mv", 1000), ("s3_extra", 100)):
            self._snapshot(vid, 0, views)
        self.conn.commit()

        d28 = self.today - timedelta(days=28)
        d3 = self.today - timedelta(days=3)
        d400 = self.today - timedelta(days=400)

        with self._define(metric="newest", published_within_days=30):
            thirty_day = charts.compute_chart("t")

        self.assertEqual(
            [(r["title"], r["release_date"]) for r in thirty_day],
            [("Newer MV", d3.strftime("%Y.%m.%d")),
             ("Older With Extra", d28.strftime("%Y.%m.%d"))],
        )
        self.assertEqual(thirty_day[1]["upload_date"], d28.strftime("%Y%m%d"))
        self.assertEqual(thirty_day[1]["release_year"], d28.year)
        # Representative url still comes from the highest-viewed member.
        self.assertEqual(thirty_day[1]["url"], "https://www.youtube.com/watch?v=s1_dance")

        # Unfiltered newest (e.g. kpop_newest) uses the same release date, so
        # a recent extra upload does not make a 400-day-old song rank as new.
        with self._define(metric="newest"):
            unfiltered_newest = charts.compute_chart("t")

        self.assertEqual(
            [(r["title"], r["release_date"]) for r in unfiltered_newest],
            [("Newer MV", d3.strftime("%Y.%m.%d")),
             ("Older With Extra", d28.strftime("%Y.%m.%d")),
             ("Catalog With Extra", d400.strftime("%Y.%m.%d"))],
        )

    def test_candidate_refresh_without_published_within_days_is_per_video(self):
        """
        Without published_within_days, an unmeasured or recent upload on a song
        outside the top buffer refreshes only that video, not older siblings.
        """
        for i in range(1, 4):
            add_video(self.conn, f"top{i}", "UC_a", published_at=self._published(500), song_id=i)
            self._snapshot(f"top{i}", 0, 1_000_000 * i)

        add_video(self.conn, "old_mv", "UC_a", published_at=self._published(500), song_id=10)
        add_video(self.conn, "recent_extra", "UC_a", published_at=self._published(10), song_id=10)
        self._snapshot("old_mv", 0, 10)
        self._snapshot("recent_extra", 0, 5)

        add_video(self.conn, "old_mv2", "UC_a", published_at=self._published(500), song_id=11)
        add_video(self.conn, "unmeasured_extra", "UC_a", published_at=self._published(500), song_id=11)
        self._snapshot("old_mv2", 0, 10)
        self.conn.commit()

        captured = []
        with self._define(metric="cumulative", limit=1), \
             mock.patch.object(charts.snapshot, "take_snapshot",
                               side_effect=lambda video_ids=None: captured.extend(video_ids or [])):
            charts.compute_chart("t")

        self.assertEqual(set(captured), {"top1", "top2", "top3", "recent_extra", "unmeasured_extra"})

    def test_required_video_kinds_filters_chart_and_flips_via_config(self):
        entries = [
            (1, "mv1", 'NiziU(니쥬) "Jolly Jolly" M/V'),
            (2, "lc1", "KickFlip(킥플립) “휘청 (Rockin’)” Live Clip"),
            (3, "au1", "CL - ‘ICONIC’ (Official Audio)"),
            (4, "dp1", "&TEAM 'Accelerate' Dance Practice (Fix ver.)"),
            (5, "pv1", "Hi-Fi Un!corn - “Crack” Performance Video"),
            (6, "st1", "SF9 ‘PRESSURE’ Stage Clip @2026 SF9 LIVE FANTASY #6"),
            (7, "vz1", "dita 'LOOK!' Lyric Visualizer"),
            (8, "ly1", "담준(DAMJUN) '인당수로 가는 길' Official Lyrics Video"),
            (9, "pv2", "[MV] UNIS(유니스) _ Sky Land, Star Land(하늘땅 별땅)(Performance Video)"),
        ]
        for sid, vid, title in entries:
            self.conn.execute(
                "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
                "VALUES (?, 'UC_a', ?, '2026-01-01')",
                (sid, title),
            )
            add_video(self.conn, vid, "UC_a", title=title, published_at=self._published(sid), song_id=sid)
            self._snapshot(vid, 0, 1000 - sid)
        self.conn.commit()

        with self._define(metric="newest", published_within_days=14, required_video_kinds=["mv", "live_clip"]):
            mv_and_live = [r["id"] for r in charts.compute_chart("t")]
        self.assertEqual(mv_and_live, ["mv1", "lc1"])

        # Flipping the setting admits a different set of kinds with no code change.
        with self._define(metric="newest", published_within_days=14, required_video_kinds=["mv", "audio"]):
            mv_and_audio = [r["id"] for r in charts.compute_chart("t")]
        self.assertEqual(mv_and_audio, ["mv1", "au1"])

        # Charts without required_video_kinds keep admitting every song group.
        with self._define(metric="cumulative"):
            unfiltered = [r["id"] for r in charts.compute_chart("t")]
        self.assertEqual(len(unfiltered), len(entries))

    def test_shipped_new_releases_chart_configures_required_video_kinds(self):
        new_week = charts.load_definition("kpop_new_week")
        self.assertEqual(new_week.get("genre"), "kpop")
        self.assertEqual(new_week.get("metric"), "newest")
        self.assertIsNone(new_week.get("window_days"))
        self.assertEqual(new_week.get("published_within_days"), 7)
        self.assertEqual(new_week.get("required_video_kinds"), ["mv", "live_clip"])
        self.assertEqual(new_week.get("limit"), 100)
        self.assertIsNone(charts.load_definition("kpop_alltime").get("required_video_kinds"))
        self.assertIsNone(charts.load_definition("kpop_top_year").get("required_video_kinds"))

    def test_solo_member_releases_display_soloist_name_while_group_releases_stay_group(self):
        add_channel(self.conn, "UC_twice", "kpop", "Twice", "wikidata")
        add_channel(self.conn, "UC_itzy", "kpop", "Itzy", "wikidata")
        add_channel(self.conn, "UC_shinee", "kpop", "SHINee", "wikidata")
        rows = [
            (101, "UC_twice", "v_pop", 'NAYEON "POP!" M/V', 5000),
            (102, "UC_itzy", "v_ice", 'YUNA “Ice Cream” M/V', 4000),
            (103, "UC_shinee", "v_gas", "KEY 키 '가솔린 (Gasoline)' MV", 3000),
            (104, "UC_twice", "v_grp", 'TWICE "Strategy" M/V', 2000),
        ]
        for sid, cid, vid, title, views in rows:
            self.conn.execute(
                "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
                "VALUES (?, ?, ?, '2026-01-01')",
                (sid, cid, title),
            )
            add_video(self.conn, vid, cid, title=title, published_at=self._published(10), song_id=sid)
            self._snapshot(vid, 0, views)
        self.conn.commit()

        with self._define(metric="cumulative", limit=10):
            results = charts.compute_chart("t")

        self.assertEqual(
            [(r["id"], r["uploader"]) for r in results],
            [("v_pop", "NAYEON"), ("v_ice", "YUNA"), ("v_gas", "KEY"), ("v_grp", "Twice")],
        )

    def test_act_chart_items_carry_the_act_debut_year(self):
        for cid, name, act_type in (("UC_itzy", "Itzy", "girl_group"), ("UC_dc", "Dreamcatcher", "girl_group")):
            add_channel(self.conn, cid, "kpop", name, "wikidata")
            self.conn.execute("UPDATE channels SET act_type = ? WHERE channel_id = ?", (act_type, cid))
        for sid, cid, vid, title, views in (
            (201, "UC_itzy", "v_wannabe", "ITZY 'WANNABE' M/V", 5000),
            (202, "UC_itzy", "v_dalla", "ITZY 'DALLA DALLA' M/V", 3000),
            (203, "UC_dc", "v_chase", "Dreamcatcher 'Chase Me' MV", 4000),
        ):
            self.conn.execute(
                "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
                "VALUES (?, ?, ?, '2026-01-01')",
                (sid, cid, title),
            )
            add_video(self.conn, vid, cid, title=title, published_at=self._published(10), song_id=sid)
            self._snapshot(vid, 0, views)
        self.conn.commit()
        self.enterContext(mock.patch.object(discovery, "act_debut_year_overrides", return_value={"Itzy": 2019}))

        with self._define(act_category="girl_group", entity="act"):
            results = charts.compute_chart("t")

        self.assertEqual(
            [(r["act"], r["debut_year"], r["releases"], r["views"]) for r in results],
            [("Itzy", 2019, 2, 8000), ("Dreamcatcher", None, 1, 4000)],
        )

    def _add_parent_and_unit_songs(self):
        for cid, name in (("UC_nct", "NCT"), ("UC_wayv", "WayV"), ("UC_bts", "BTS")):
            add_channel(self.conn, cid, "kpop", name, "wikidata")
            self.conn.execute("UPDATE channels SET act_type = 'boy_group' WHERE channel_id = ?", (cid,))
        for sid, cid, vid, title, views in (
            (301, "UC_nct", "v_nct", "NCT 'Resonance' MV", 3000),
            (302, "UC_wayv", "v_kick", "WayV 'Kick Back' MV", 7000),
            (303, "UC_wayv", "v_love", "WayV 'Love Talk' MV", 6000),
            (304, "UC_bts", "v_bts", "BTS 'Dynamite' MV", 4000),
        ):
            self.conn.execute(
                "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
                "VALUES (?, ?, ?, '2026-01-01')",
                (sid, cid, title),
            )
            add_video(self.conn, vid, cid, title=title, published_at=self._published(10), song_id=sid)
            self._snapshot(vid, 0, views)
        self.conn.commit()
        self.enterContext(mock.patch.object(
            discovery, "act_debut_year_overrides", return_value={"NCT": 2016, "WayV": 2019, "BTS": 2013},
        ))
        self.enterContext(mock.patch.object(discovery, "act_parent_overrides", return_value={"WayV": "NCT"}))

    def test_act_chart_folds_a_sub_unit_into_its_parent_group(self):
        self._add_parent_and_unit_songs()

        with self._define(act_category="boy_group", entity="act", generation="3rd_gen"):
            results = charts.compute_chart("t")
        with self._define(act_category="boy_group", entity="act", generation="4th_gen"):
            fourth_gen = charts.compute_chart("t")

        self.assertEqual(
            [(r["act"], r["debut_year"], r["releases"], r["views"], r["id"]) for r in results],
            [("NCT", 2016, 3, 16000, "v_kick"), ("BTS", 2013, 1, 4000, "v_bts")],
        )
        self.assertEqual(fourth_gen, [])

    def test_song_and_max_per_act_charts_keep_a_sub_unit_separate(self):
        self._add_parent_and_unit_songs()

        with self._define(act_category="boy_group", generation="4th_gen"):
            fourth_gen_songs = charts.compute_chart("t")
        with self._define(act_category="boy_group", max_per_act=1):
            capped = charts.compute_chart("t")

        self.assertEqual([r["id"] for r in fourth_gen_songs], ["v_kick", "v_love"])
        self.assertEqual([r["id"] for r in capped], ["v_kick", "v_bts", "v_nct"])

    def test_required_video_kinds_picks_admitted_representative_and_sums_all_views(self):
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (1, 'UC_a', 'Like You', '2026-01-01')"
        )
        add_video(self.conn, "au1", "UC_a", title="Artist A - Like You [Official Audio]",
                  published_at=self._published(2), song_id=1)
        add_video(self.conn, "mv1", "UC_a", title="Artist A - Like You MV",
                  published_at=self._published(2), song_id=1)
        add_video(self.conn, "ly1", "UC_a", title="Artist A - Like You Lyrics Video",
                  published_at=self._published(2), song_id=1)
        self._snapshot("au1", 0, 2478)
        self._snapshot("mv1", 0, 1721)
        self._snapshot("ly1", 0, 801)
        self.conn.commit()

        with self._define(metric="newest", published_within_days=7, required_video_kinds=["mv", "live_clip"]):
            results = charts.compute_chart("t")

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["id"], "mv1")
        self.assertEqual(results[0]["url"], "https://www.youtube.com/watch?v=mv1")
        self.assertEqual(results[0]["views"], 5000)

    def test_required_video_kinds_omits_group_when_no_admitted_member_has_snapshot(self):
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (1, 'UC_a', 'Pending Song', '2026-01-01')"
        )
        add_video(self.conn, "mv_unmeasured", "UC_a", title="Pending Song (Official MV)",
                  published_at=self._published(1), song_id=1)
        add_video(self.conn, "au1", "UC_a", title="Pending Song (Official Audio)",
                  published_at=self._published(1), song_id=1)
        add_video(self.conn, "pv1", "UC_a", title="Pending Song Performance Video",
                  published_at=self._published(1), song_id=1)
        self._snapshot("au1", 0, 4000)
        self._snapshot("pv1", 0, 3000)
        self.conn.commit()

        with self._define(metric="newest", published_within_days=7, required_video_kinds=["mv", "live_clip"]), \
             mock.patch.object(charts.snapshot, "take_snapshot"):
            self.assertEqual(charts.compute_chart("t"), [])

        members = [
            {"video_id": "mv_unmeasured", "title": "Pending Song (Official MV)", "published_at": self._published(1)},
            {"video_id": "au1", "title": "Pending Song (Official Audio)", "published_at": self._published(1)},
        ]
        views_by_id = {"au1": {"latest": 4000, "baseline": None}}
        self.assertIsNone(
            charts._build_group_entry(members, views_by_id, required_video_kinds=["mv", "live_clip"])
        )

    def test_required_video_kinds_picks_highest_viewed_among_multiple_admitted_members(self):
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (1, 'UC_a', 'Multi Admitted', '2026-01-01')"
        )
        add_video(self.conn, "au1", "UC_a", title="Multi Admitted (Official Audio)",
                  published_at=self._published(2), song_id=1)
        add_video(self.conn, "mv_low", "UC_a", title="Multi Admitted (Official MV)",
                  published_at=self._published(2), song_id=1)
        add_video(self.conn, "lc_high", "UC_a", title="Multi Admitted Live Clip",
                  published_at=self._published(1), song_id=1)
        add_video(self.conn, "mv_mid", "UC_a", title="Multi Admitted M/V",
                  published_at=self._published(1), song_id=1)
        self._snapshot("au1", 0, 9000)
        self._snapshot("mv_low", 0, 1000)
        self._snapshot("lc_high", 0, 3500)
        self._snapshot("mv_mid", 0, 2500)
        self.conn.commit()

        with self._define(metric="newest", published_within_days=7, required_video_kinds=["mv", "live_clip"]):
            results = charts.compute_chart("t")

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["id"], "lc_high")
        self.assertEqual(results[0]["views"], 16000)

        # When a static kind is explicitly listed in required_video_kinds, all listed kinds compete by views.
        with self._define(metric="newest", published_within_days=7, required_video_kinds=["mv", "audio"]):
            explicit_audio = charts.compute_chart("t")

        self.assertEqual(len(explicit_audio), 1)
        self.assertEqual(explicit_audio[0]["id"], "au1")
        self.assertEqual(explicit_audio[0]["views"], 16000)

    def test_unknown_required_video_kinds_raises_value_error(self):
        members = [
            {"video_id": "v1", "title": "Song (Official MV)", "published_at": self._published(1)},
        ]
        views_by_id = {"v1": {"latest": 100, "baseline": None}}

        with self.assertRaises(ValueError):
            charts._filter_by_video_kinds({1: members}, ["mv", "not_a_kind"])

        with self.assertRaises(ValueError):
            charts._build_group_entry(members, views_by_id, required_video_kinds=["mv", "not_a_kind"])

    def test_unfiltered_chart_prefers_visual_over_static_and_sums_cumulative_and_gained(self):
        cases = [
            (1, "mv", "Song 1 (Official MV)", "Song 1 (Official Audio)"),
            (2, "lc", "Song 2 Live Clip", "Song 2 Official Lyrics Video"),
            (3, "pv", "Song 3 Performance Video", "Song 3 Visualizer"),
            (4, "dp", "Song 4 Dance Practice", "Song 4 (Official Audio)"),
            (5, "st", "Song 5 Encore Stage", "Song 5 Visualizer"),
            (6, "ot", "Song 6", "Song 6 Lyrics Video"),
        ]
        for sid, prefix, visual_title, static_title in cases:
            self.conn.execute(
                "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
                "VALUES (?, 'UC_a', ?, '2026-01-01')",
                (sid, f"Song {sid}"),
            )
            visual_id = f"{prefix}_vis"
            static_id = f"{prefix}_stat"
            add_video(self.conn, static_id, "UC_a", title=static_title,
                      published_at=self._published(20), song_id=sid)
            add_video(self.conn, visual_id, "UC_a", title=visual_title,
                      published_at=self._published(15), song_id=sid)
            self._snapshot(static_id, 10, 1000 * sid)
            self._snapshot(static_id, 0, 5000 * sid)
            self._snapshot(visual_id, 10, 100 * sid)
            self._snapshot(visual_id, 0, 500 * sid)

        # Visual-only reference song: higher visual gain (1000) than Song 1's visual alone (400),
        # lower than Song 1's combined visual + static gain (4400).
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (7, 'UC_a', 'Visual Only', '2026-01-01')"
        )
        add_video(self.conn, "ref_mv", "UC_a", title="Visual Only (Official MV)",
                  published_at=self._published(15), song_id=7)
        self._snapshot("ref_mv", 10, 100)
        self._snapshot("ref_mv", 0, 1100)
        self.conn.commit()

        with self._define(metric="cumulative", limit=10):
            cumulative = charts.compute_chart("t")

        self.assertEqual(
            [(r["id"], r["views"]) for r in cumulative],
            [
                ("ot_vis", 33000),
                ("st_vis", 27500),
                ("dp_vis", 22000),
                ("pv_vis", 16500),
                ("lc_vis", 11000),
                ("mv_vis", 5500),
                ("ref_mv", 1100),
            ],
        )

        # Gained views also sum across static and visual members while keeping the visual representative.
        with self._define(metric="gained", window_days=7, limit=10):
            gained = charts.compute_chart("t")

        self.assertEqual(
            [r["id"] for r in gained],
            ["ot_vis", "st_vis", "dp_vis", "pv_vis", "lc_vis", "mv_vis", "ref_mv"],
        )

        # Empty required_video_kinds follows the same unfiltered visual-preference rule.
        with self._define(metric="cumulative", limit=10, required_video_kinds=[]):
            empty_kinds = charts.compute_chart("t")

        self.assertEqual([r["id"] for r in empty_kinds], [r["id"] for r in cumulative])

    def test_unfiltered_chart_falls_back_to_highest_viewed_static_when_no_visual_snapshot(self):
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (1, 'UC_a', 'Static Only', '2026-01-01')"
        )
        add_video(self.conn, "au1", "UC_a", title="Static Only (Official Audio)", song_id=1)
        add_video(self.conn, "vz1", "UC_a", title="Static Only Visualizer", song_id=1)
        add_video(self.conn, "ly1", "UC_a", title="Static Only Lyrics Video", song_id=1)
        self._snapshot("au1", 0, 1200)
        self._snapshot("vz1", 0, 3400)
        self._snapshot("ly1", 0, 900)

        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (2, 'UC_a', 'Unmeasured Song', '2026-01-01')"
        )
        add_video(self.conn, "mv_none", "UC_a", title="Unmeasured Song (Official MV)", song_id=2)
        add_video(self.conn, "au2", "UC_a", title="Unmeasured Song (Official Audio)", song_id=2)
        add_video(self.conn, "ly2", "UC_a", title="Unmeasured Song Lyrics Video", song_id=2)
        self._snapshot("au2", 0, 2000)
        self._snapshot("ly2", 0, 500)
        self.conn.commit()

        with self._define(metric="cumulative", limit=10), \
             mock.patch.object(charts.snapshot, "take_snapshot"):
            results = charts.compute_chart("t")

        self.assertEqual(
            [(r["id"], r["views"]) for r in results],
            [("vz1", 5500), ("au2", 2500)],
        )

    def test_representative_tie_breaking_and_zero_view_snapshots(self):
        pub = self._published(1)

        # Equal-view eligible members preserve iteration order.
        tied_visual = [
            {"video_id": "mv_first", "title": "Tie (Official MV)", "published_at": pub},
            {"video_id": "mv_second", "title": "Tie M/V", "published_at": pub},
        ]
        tied_views = {
            "mv_first": {"latest": 500, "baseline": None},
            "mv_second": {"latest": 500, "baseline": None},
        }
        self.assertEqual(
            charts._build_group_entry(tied_visual, tied_views)["representative"]["video_id"],
            "mv_first",
        )
        self.assertEqual(
            charts._build_group_entry(
                tied_visual, tied_views, required_video_kinds=["mv", "live_clip"],
            )["representative"]["video_id"],
            "mv_first",
        )

        # Equal-view static fallback members also preserve iteration order.
        tied_static = [
            {"video_id": "au_first", "title": "Tie (Official Audio)", "published_at": pub},
            {"video_id": "ly_second", "title": "Tie Lyrics Video", "published_at": pub},
        ]
        tied_static_views = {
            "au_first": {"latest": 0, "baseline": None},
            "ly_second": {"latest": 0, "baseline": None},
        }
        static_entry = charts._build_group_entry(tied_static, tied_static_views)
        self.assertIsNotNone(static_entry)
        self.assertEqual(static_entry["representative"]["video_id"], "au_first")
        self.assertEqual(static_entry["cumulative"], 0)

        # A zero-view visual or admitted member still wins over a higher-viewed static sibling.
        zero_visual_group = [
            {"video_id": "au_high", "title": "Zero Visual (Official Audio)", "published_at": pub},
            {"video_id": "mv_zero", "title": "Zero Visual (Official MV)", "published_at": pub},
        ]
        zero_visual_views = {
            "au_high": {"latest": 900, "baseline": None},
            "mv_zero": {"latest": 0, "baseline": None},
        }
        unfiltered_entry = charts._build_group_entry(zero_visual_group, zero_visual_views)
        self.assertEqual(unfiltered_entry["representative"]["video_id"], "mv_zero")
        self.assertEqual(unfiltered_entry["cumulative"], 900)

        required_entry = charts._build_group_entry(
            zero_visual_group, zero_visual_views, required_video_kinds=["mv", "live_clip"],
        )
        self.assertEqual(required_entry["representative"]["video_id"], "mv_zero")
        self.assertEqual(required_entry["cumulative"], 900)

    def test_pinned_lyric_video_represents_a_song_without_an_mv(self):
        pub = self._published(1)
        pinned = {"channel_source": "manual_video", "published_at": pub}
        lyric = {"video_id": "ly", "title": "Golden Official Lyric Video", **pinned}
        art_track = {"video_id": "au", "title": "Golden (Official Audio)", **pinned}
        label_lyric = {"video_id": "lb", "title": "Golden Lyric Video", "channel_source": "manual", "published_at": pub}
        stage = {"video_id": "st", "title": "Golden (Live Stage)", "channel_source": "manual", "published_at": pub}
        practice = {"video_id": "dp", "title": "Golden Dance Practice", "published_at": pub}
        mv = {"video_id": "mv", "title": "Golden (Official MV)", "channel_source": "manual", "published_at": pub}

        def ordered(members, views):
            return [m["video_id"] for m in charts._ordered_representatives(
                members, {vid: {"latest": n, "baseline": None} for vid, n in views.items()}, None,
            )]

        self.assertEqual(ordered([stage, practice, lyric], {"st": 68, "dp": 3, "ly": 1880}), ["ly", "st", "dp"])
        self.assertEqual(ordered([stage, lyric], {"st": 100, "ly": 50}), ["st", "ly"])
        self.assertEqual(ordered([stage, label_lyric], {"st": 1, "lb": 60}), ["st", "lb"])
        self.assertEqual(ordered([mv, lyric], {"mv": 10, "ly": 5000}), ["mv", "ly"])
        self.assertEqual(ordered([practice, art_track], {"dp": 3, "au": 5000}), ["dp", "au"])
        self.assertEqual(
            charts._build_group_entry(
                [practice, lyric], {"dp": {"latest": 3, "baseline": None}, "ly": {"latest": 900, "baseline": None}},
            )["representative"]["video_id"],
            "ly",
        )

    def test_verify_live_defaults_false_and_skips_youtube_batch_fetch(self):
        add_video(self.conn, "v1", "UC_a", title="Song 1 (Official MV)", song_id=1)
        self._snapshot("v1", 0, 500)
        self.conn.commit()

        with self._define(metric="cumulative", limit=5), \
             mock.patch.object(charts.snapshot, "take_snapshot"), \
             mock.patch("charts.youtube_api.batch_fetch_metadata") as fetch_mock:
            default_results = charts.compute_chart("t")
            explicit_false = charts.compute_chart("t", verify_live=False)

        self.assertEqual([r["id"] for r in default_results], ["v1"])
        self.assertEqual([r["id"] for r in explicit_false], ["v1"])
        fetch_mock.assert_not_called()

    def test_verify_live_keeps_all_live_representatives_in_one_packed_batch(self):
        for i in range(1, 6):
            add_video(self.conn, f"v{i}", "UC_a", title=f"Song {i} (Official MV)", song_id=i)
            self._snapshot(f"v{i}", 0, i * 100)
        self.conn.commit()

        calls = []

        def fake_fetch(urls):
            calls.append(list(urls))
            return {u: {"views": 1} for u in urls}

        with self._define(metric="cumulative", limit=3), \
             mock.patch.object(charts.snapshot, "take_snapshot"), \
             mock.patch("charts.youtube_api.batch_fetch_metadata", side_effect=fake_fetch):
            results = charts.compute_chart("t", verify_live=True)

        self.assertEqual([r["id"] for r in results], ["v5", "v4", "v3"])
        self.assertEqual(
            calls,
            [[
                "https://www.youtube.com/watch?v=v5",
                "https://www.youtube.com/watch?v=v4",
                "https://www.youtube.com/watch?v=v3",
            ]],
        )

    def test_verify_live_omits_dead_singletons_and_backfills_across_multiple_rounds(self):
        for i in range(1, 7):
            add_video(self.conn, f"v{i}", "UC_a", title=f"Song {i} (Official MV)", song_id=i)
            self._snapshot(f"v{i}", 0, (7 - i) * 100)
        self.conn.commit()

        # Sorted order: v1..v6. v2, v3, v4 are unavailable; v1, v5, v6 are live.
        live_urls = {
            "https://www.youtube.com/watch?v=v1",
            "https://www.youtube.com/watch?v=v5",
            "https://www.youtube.com/watch?v=v6",
        }
        calls = []

        def fake_fetch(urls):
            calls.append(list(urls))
            return {u: {"views": 1} for u in urls if u in live_urls}

        with self._define(metric="cumulative", limit=3), \
             mock.patch.object(charts.snapshot, "take_snapshot"), \
             mock.patch("charts.youtube_api.batch_fetch_metadata", side_effect=fake_fetch):
            results = charts.compute_chart("t", verify_live=True)

        self.assertEqual([r["id"] for r in results], ["v1", "v5", "v6"])
        self.assertEqual(
            calls,
            [
                [
                    "https://www.youtube.com/watch?v=v1",
                    "https://www.youtube.com/watch?v=v2",
                    "https://www.youtube.com/watch?v=v3",
                ],
                [
                    "https://www.youtube.com/watch?v=v4",
                    "https://www.youtube.com/watch?v=v5",
                ],
                [
                    "https://www.youtube.com/watch?v=v6",
                ],
            ],
        )

    def test_verify_live_required_video_kinds_fails_over_to_admitted_sibling_only_and_backfills(self):
        for sid, title in ((1, "Group A"), (2, "Group B"), (3, "Group C")):
            self.conn.execute(
                "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
                "VALUES (?, 'UC_a', ?, '2026-01-01')",
                (sid, title),
            )

        # Group A: highest MV is private, Live Clip and secondary MV are live, audio is non-admitted.
        add_video(self.conn, "a_au", "UC_a", title="Group A (Official Audio)",
                  published_at=self._published(6), song_id=1)
        add_video(self.conn, "a_mv1", "UC_a", title="Group A (Official MV)",
                  published_at=self._published(4), song_id=1)
        add_video(self.conn, "a_lc", "UC_a", title="Group A Live Clip",
                  published_at=self._published(2), song_id=1)
        add_video(self.conn, "a_mv2", "UC_a", title="Group A M/V",
                  published_at=self._published(1), song_id=1)
        self._snapshot("a_au", 10, 1000)
        self._snapshot("a_au", 0, 9000)
        self._snapshot("a_mv1", 10, 500)
        self._snapshot("a_mv1", 0, 5000)
        self._snapshot("a_lc", 10, 200)
        self._snapshot("a_lc", 0, 3000)
        self._snapshot("a_mv2", 10, 100)
        self._snapshot("a_mv2", 0, 1000)

        # Group B: only admitted MV is private; audio and performance video are live but non-admitted.
        add_video(self.conn, "b_mv", "UC_a", title="Group B (Official MV)",
                  published_at=self._published(3), song_id=2)
        add_video(self.conn, "b_au", "UC_a", title="Group B (Official Audio)",
                  published_at=self._published(3), song_id=2)
        add_video(self.conn, "b_pv", "UC_a", title="Group B Performance Video",
                  published_at=self._published(3), song_id=2)
        self._snapshot("b_mv", 10, 100)
        self._snapshot("b_mv", 0, 4000)
        self._snapshot("b_au", 10, 100)
        self._snapshot("b_au", 0, 8000)
        self._snapshot("b_pv", 10, 100)
        self._snapshot("b_pv", 0, 6000)

        # Group C: backfill entry.
        add_video(self.conn, "c_mv", "UC_a", title="Group C (Official MV)",
                  published_at=self._published(5), song_id=3)
        self._snapshot("c_mv", 10, 100)
        self._snapshot("c_mv", 0, 2000)
        self.conn.commit()

        live_urls = {
            "https://www.youtube.com/watch?v=a_au",
            "https://www.youtube.com/watch?v=a_lc",
            "https://www.youtube.com/watch?v=a_mv2",
            "https://www.youtube.com/watch?v=b_au",
            "https://www.youtube.com/watch?v=b_pv",
            "https://www.youtube.com/watch?v=c_mv",
        }
        calls = []

        def fake_fetch(urls):
            calls.append(list(urls))
            return {u: {"views": 1} for u in urls if u in live_urls}

        d6 = self.today - timedelta(days=6)
        with self._define(
            metric="gained", window_days=7, limit=2, required_video_kinds=["mv", "live_clip"],
        ), mock.patch.object(charts.snapshot, "take_snapshot"), \
           mock.patch("charts.youtube_api.batch_fetch_metadata", side_effect=fake_fetch):
            results = charts.compute_chart("t", verify_live=True)

        self.assertEqual([r["id"] for r in results], ["a_lc", "c_mv"])
        self.assertEqual(results[0]["views"], 18000)
        self.assertEqual(results[0]["release_date"], d6.strftime("%Y.%m.%d"))
        self.assertEqual(results[0]["upload_date"], d6.strftime("%Y%m%d"))
        # Non-admitted audio/performance siblings are never queried as fallback representatives.
        self.assertEqual(
            calls,
            [
                [
                    "https://www.youtube.com/watch?v=b_mv",
                    "https://www.youtube.com/watch?v=a_mv1",
                ],
                [
                    "https://www.youtube.com/watch?v=a_lc",
                    "https://www.youtube.com/watch?v=a_mv2",
                ],
                [
                    "https://www.youtube.com/watch?v=c_mv",
                ],
            ],
        )

    def test_verify_live_unfiltered_prefers_live_visual_before_static_and_falls_back_to_static(self):
        for sid, title in ((1, "Visual Failover"), (2, "Static Fallback"), (3, "All Dead"), (4, "Backfill")):
            self.conn.execute(
                "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
                "VALUES (?, 'UC_a', ?, '2026-01-01')",
                (sid, title),
            )

        # Group 1: primary MV dead, live dance practice wins over higher-viewed audio.
        add_video(self.conn, "g1_mv", "UC_a", title="Visual Failover (Official MV)",
                  published_at=self._published(10), song_id=1)
        add_video(self.conn, "g1_dp", "UC_a", title="Visual Failover Dance Practice",
                  published_at=self._published(8), song_id=1)
        add_video(self.conn, "g1_au", "UC_a", title="Visual Failover (Official Audio)",
                  published_at=self._published(9), song_id=1)
        self._snapshot("g1_mv", 0, 1000)
        self._snapshot("g1_dp", 0, 500)
        self._snapshot("g1_au", 0, 8500)

        # Group 2: all visual uploads dead, highest-viewed live static upload wins.
        add_video(self.conn, "g2_mv", "UC_a", title="Static Fallback (Official MV)",
                  published_at=self._published(12), song_id=2)
        add_video(self.conn, "g2_pv", "UC_a", title="Static Fallback Performance Video",
                  published_at=self._published(11), song_id=2)
        add_video(self.conn, "g2_au", "UC_a", title="Static Fallback (Official Audio)",
                  published_at=self._published(11), song_id=2)
        add_video(self.conn, "g2_ly", "UC_a", title="Static Fallback Lyrics Video",
                  published_at=self._published(11), song_id=2)
        self._snapshot("g2_mv", 0, 1000)
        self._snapshot("g2_pv", 0, 800)
        self._snapshot("g2_au", 0, 1200)
        self._snapshot("g2_ly", 0, 4000)

        # Group 3: all siblings dead -> omitted.
        add_video(self.conn, "g3_mv", "UC_a", title="All Dead (Official MV)",
                  published_at=self._published(5), song_id=3)
        add_video(self.conn, "g3_au", "UC_a", title="All Dead (Official Audio)",
                  published_at=self._published(5), song_id=3)
        self._snapshot("g3_mv", 0, 3000)
        self._snapshot("g3_au", 0, 2000)

        # Group 4: backfill entry.
        add_video(self.conn, "g4_mv", "UC_a", title="Backfill (Official MV)",
                  published_at=self._published(2), song_id=4)
        self._snapshot("g4_mv", 0, 1000)
        self.conn.commit()

        live_urls = {
            "https://www.youtube.com/watch?v=g1_dp",
            "https://www.youtube.com/watch?v=g1_au",
            "https://www.youtube.com/watch?v=g2_au",
            "https://www.youtube.com/watch?v=g2_ly",
            "https://www.youtube.com/watch?v=g4_mv",
        }
        d10 = self.today - timedelta(days=10)
        d12 = self.today - timedelta(days=12)

        for req_kinds in (None, []):
            calls = []

            def fake_fetch(urls):
                calls.append(list(urls))
                return {u: {"views": 1} for u in urls if u in live_urls}

            with self._define(metric="cumulative", limit=3, required_video_kinds=req_kinds), \
                 mock.patch.object(charts.snapshot, "take_snapshot"), \
                 mock.patch("charts.youtube_api.batch_fetch_metadata", side_effect=fake_fetch):
                results = charts.compute_chart("t", verify_live=True)

            self.assertEqual(
                [(r["id"], r["views"], r["release_date"]) for r in results],
                [
                    ("g1_dp", 10000, d10.strftime("%Y.%m.%d")),
                    ("g2_ly", 7000, d12.strftime("%Y.%m.%d")),
                    ("g4_mv", 1000, (self.today - timedelta(days=2)).strftime("%Y.%m.%d")),
                ],
            )
            # Slice 1 primaries, slice 1 packed siblings, slice 2 backfill primary.
            self.assertEqual(len(calls), 3)

    def test_verify_live_resolves_multi_sibling_failover_in_single_sibling_batch(self):
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (1, 'UC_a', 'Multi Sibling', '2026-01-01')"
        )
        add_video(self.conn, "mv_1", "UC_a", title="Multi Sibling (Official MV)", song_id=1)
        add_video(self.conn, "mv_2", "UC_a", title="Multi Sibling M/V", song_id=1)
        add_video(self.conn, "lc_3", "UC_a", title="Multi Sibling Live Clip", song_id=1)
        self._snapshot("mv_1", 0, 3000)
        self._snapshot("mv_2", 0, 2000)
        self._snapshot("lc_3", 0, 1000)
        self.conn.commit()

        calls = []

        def fake_fetch(urls):
            calls.append(list(urls))
            return {
                u: {"views": 1}
                for u in urls
                if u == "https://www.youtube.com/watch?v=lc_3"
            }

        with self._define(metric="cumulative", limit=1, required_video_kinds=["mv", "live_clip"]), \
             mock.patch.object(charts.snapshot, "take_snapshot"), \
             mock.patch("charts.youtube_api.batch_fetch_metadata", side_effect=fake_fetch):
            results = charts.compute_chart("t", verify_live=True)

        self.assertEqual([(r["id"], r["views"]) for r in results], [("lc_3", 6000)])
        self.assertEqual(
            calls,
            [
                ["https://www.youtube.com/watch?v=mv_1"],
                [
                    "https://www.youtube.com/watch?v=mv_2",
                    "https://www.youtube.com/watch?v=lc_3",
                ],
            ],
        )

    def test_verify_live_all_unavailable_returns_empty_list(self):
        for i in range(1, 4):
            add_video(self.conn, f"v{i}", "UC_a", title=f"Song {i} (Official MV)", song_id=i)
            self._snapshot(f"v{i}", 0, i * 100)
        self.conn.commit()

        with self._define(metric="cumulative", limit=3), \
             mock.patch.object(charts.snapshot, "take_snapshot"), \
             mock.patch("charts.youtube_api.batch_fetch_metadata", return_value={}):
            results = charts.compute_chart("t", verify_live=True)

        self.assertEqual(results, [])

    def test_verify_live_empty_entries_or_non_positive_limit_makes_zero_calls(self):
        with self._define(metric="cumulative", limit=5), \
             mock.patch.object(charts.snapshot, "take_snapshot"), \
             mock.patch("charts.youtube_api.batch_fetch_metadata") as fetch_mock:
            self.assertEqual(charts.compute_chart("t", verify_live=True), [])
        fetch_mock.assert_not_called()

        add_video(self.conn, "v1", "UC_a", title="Song 1 (Official MV)", song_id=1)
        self._snapshot("v1", 0, 500)
        self.conn.commit()

        with self._define(metric="cumulative", limit=5), \
             mock.patch.object(charts.snapshot, "take_snapshot"), \
             mock.patch("charts.youtube_api.batch_fetch_metadata") as fetch_mock:
            self.assertEqual(charts.compute_chart("t", limit=0, verify_live=True), [])
        fetch_mock.assert_not_called()

    def test_verify_live_raises_when_shutdown_requested_during_batch_fetch(self):
        add_video(self.conn, "v1", "UC_a", title="Song 1 (Official MV)", song_id=1)
        self._snapshot("v1", 0, 500)
        self.conn.commit()

        stop_flag = {"requested": False}

        def interrupted_fetch(urls):
            stop_flag["requested"] = True
            return {}

        with self._define(metric="cumulative", limit=5), \
             mock.patch.object(charts.snapshot, "take_snapshot"), \
             mock.patch("charts.shutdown.requested", side_effect=lambda: stop_flag["requested"]), \
             mock.patch("charts.youtube_api.batch_fetch_metadata", side_effect=interrupted_fetch):
            with self.assertRaisesRegex(RuntimeError, r"stopped by user \(Ctrl\+C\)"):
                charts.compute_chart("t", verify_live=True)

    def test_verify_live_propagates_non_fallback_fetch_errors(self):
        add_video(self.conn, "v1", "UC_a", title="Song 1 (Official MV)", song_id=1)
        self._snapshot("v1", 0, 500)
        self.conn.commit()

        with self._define(metric="cumulative", limit=5), \
             mock.patch.object(charts.snapshot, "take_snapshot"), \
             mock.patch("charts.youtube_api.batch_fetch_metadata", side_effect=RuntimeError("network unreachable")):
            with self.assertRaisesRegex(RuntimeError, "network unreachable"):
                charts.compute_chart("t", verify_live=True)

    def test_emits_representative_video_title_with_failover_and_empty_title_fallback(self):
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (1, 'UC_a', 'Song MV (JP Ver.)', '2026-01-01')"
        )
        add_video(self.conn, "jp_ver", "UC_a", title="Song MV (JP Ver.)", song_id=1)
        add_video(self.conn, "main_mv", "UC_a", title="Song M/V", song_id=1)
        add_video(self.conn, "live_clip", "UC_a", title="Song Live Clip", song_id=1)
        self._snapshot("jp_ver", 0, 100)
        self._snapshot("main_mv", 0, 500)
        self._snapshot("live_clip", 0, 300)

        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (2, 'UC_a', 'Fallback Canonical', '2026-01-01')"
        )
        add_video(self.conn, "blank_title", "UC_a", song_id=2)
        self.conn.execute("UPDATE videos SET title = '' WHERE video_id = 'blank_title'")
        self._snapshot("blank_title", 0, 200)
        self.conn.commit()

        with self._define(metric="cumulative", limit=10), \
             mock.patch.object(charts.snapshot, "take_snapshot"):
            results = charts.compute_chart("t")

        self.assertEqual(
            [(r["id"], r["title"]) for r in results],
            [("main_mv", "Song M/V"), ("blank_title", "Fallback Canonical")],
        )

        live_urls = {
            "https://www.youtube.com/watch?v=live_clip",
            "https://www.youtube.com/watch?v=blank_title",
        }
        with self._define(metric="cumulative", limit=10), \
             mock.patch.object(charts.snapshot, "take_snapshot"), \
             mock.patch(
                 "charts.youtube_api.batch_fetch_metadata",
                 side_effect=lambda urls: {u: {"views": 1} for u in urls if u in live_urls},
             ):
            verified = charts.compute_chart("t", verify_live=True)

        self.assertEqual(
            [(r["id"], r["title"]) for r in verified],
            [("live_clip", "Song Live Clip"), ("blank_title", "Fallback Canonical")],
        )

    def test_display_uploader_checks_representative_title_before_canonical_title(self):
        add_channel(self.conn, "UC_twice", "kpop", "Twice", "wikidata")
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (101, 'UC_twice', 'TWICE \"POP!\" MV (JP Ver.)', '2026-01-01')"
        )
        add_video(self.conn, "jp_ver", "UC_twice", title='TWICE "POP!" MV (JP Ver.)', song_id=101)
        add_video(self.conn, "solo_mv", "UC_twice", title='NAYEON "POP!" M/V', song_id=101)
        self._snapshot("jp_ver", 0, 100)
        self._snapshot("solo_mv", 0, 5000)
        self.conn.commit()

        with self._define(metric="cumulative", limit=10), \
             mock.patch.object(charts.snapshot, "take_snapshot"):
            results = charts.compute_chart("t")

        self.assertEqual(
            [(r["id"], r["title"], r["uploader"]) for r in results],
            [("solo_mv", 'NAYEON "POP!" M/V', "NAYEON")],
        )

    def test_performance_clip_cast_credit_displays_as_the_songs_own_act(self):
        add_channel(self.conn, "UC_huntrx", "kpop", "HUNTR/X", "wikidata")
        add_channel(self.conn, "UC_ejae", "kpop", "Ejae", "wikidata")
        add_channel(self.conn, "UC_studio", "kpop", "Studio Animation", "manual_video")
        add_channel(self.conn, "UC_talk_show", "kpop", "Late Night Show", "performance_source")
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (301, 'UC_studio', '“Golden” Official Lyric Video | KPop Demon Hunters', '2026-01-01')"
        )
        add_video(self.conn, "golden_lyric", "UC_studio",
                  title="“Golden” Official Lyric Video | KPop Demon Hunters", song_id=301)
        add_video(self.conn, "golden_audio", "UC_studio",
                  title="“Golden” KPop Demon Hunters (Soundtrack from the Netflix Film) | HUNTR/X", song_id=301)
        add_video(self.conn, "golden_tv", "UC_talk_show",
                  title="EJAE, Audrey Nuna and Rei Ami from KPop Demon Hunters: Golden | Late Night Show",
                  song_id=301)
        self.conn.execute("UPDATE videos SET video_kind = 'audio' WHERE video_id = 'golden_audio'")
        self.conn.execute("UPDATE videos SET video_kind = 'stage' WHERE video_id = 'golden_tv'")
        self._snapshot("golden_lyric", 0, 100)
        self._snapshot("golden_audio", 0, 20)
        self._snapshot("golden_tv", 0, 900)
        self.conn.commit()

        with self._define(metric="cumulative", limit=10):
            results = charts.compute_chart("t")

        self.assertEqual([r["id"] for r in results], ["golden_tv"])
        songs = chart_state.songs_from_search(results, {})
        cached_credits = {
            "EJAE, Audrey Nuna and Rei Ami": "HUNTR/X",
            "EJAE, Audrey Nuna & REI AMI": "HUNTR/X",
            "HUNTR/X feat. TWICE": "HUNTR/X feat. TWICE",
            "Ejae": "HUNTR/X",
        }
        for cached, expected in cached_credits.items():
            with self.subTest(cached=cached):
                song = dict(songs[0], artist=cached, title="Golden", title_cleaned="true")
                normalize_chart_artists([song], only_cleaned=True)
                self.assertEqual(song["artist"], expected)

        # A dominant pinned lyric video takes the slot from the stage clip and keeps the studio audio.
        self.conn.execute("UPDATE view_snapshots SET views = 9000 WHERE video_id = 'golden_lyric'")
        self.conn.commit()
        with self._define(metric="cumulative", limit=10):
            results = charts.compute_chart("t")
        self.assertEqual([(r["id"], r.get("audio_url")) for r in results],
                         [("golden_lyric", "https://www.youtube.com/watch?v=golden_audio")])

        unrelated = {"title": "Queencard", "artist": "(G)I-DLE", "title_cleaned": "true"}
        normalize_chart_artists([unrelated], only_cleaned=True)
        self.assertEqual(unrelated["artist"], "(G)I-DLE")

    def test_display_uploader_with_real_kpop_aliases_resolves_bts_soloists_and_dreamers(self):
        bts_cid = "UCLkAepWjdylmXSltofFvsYQ"
        fifa_cid = "UCpcTrCXblq78GZrTUTLWeBw"
        coldplay_cid = "UCDPM_n1atn2ijUwHd0NNRQw"
        hybe_cid = "UC3IZKseVpdzPSBaWxBxundA"
        add_channel(self.conn, bts_cid, "kpop", "BTS", "wikidata")
        add_channel(self.conn, "UC_phs", "kpop", "Park Hyo Shin", "wikidata")
        add_channel(self.conn, hybe_cid, "kpop", "HYBE LABELS", "manual")
        self.conn.execute("UPDATE channels SET is_shared = 1 WHERE channel_id = ?", (hybe_cid,))
        add_channel(self.conn, fifa_cid, "kpop", "FIFA", "manual_video")
        add_channel(self.conn, coldplay_cid, "kpop", "Coldplay", "manual_video")

        solo_songs = [
            (201, "seven_mv", hybe_cid, "정국 (Jung Kook) 'Seven (feat. Latto)' Official MV", 667_000_000),
            (202, "like_crazy_mv", hybe_cid, "지민 (Jimin) 'Like Crazy' Official MV", 193_000_000),
            (203, "mona_lisa_mv", hybe_cid, "j-hope 'MONA LISA' Official MV", 120_000_000),
            (204, "daechwita_mv", hybe_cid, "Agust D '대취타' MV", 496_000_000),
            (205, "winter_ahead_mv", hybe_cid, "V 'Winter Ahead (with PARK HYO SHIN)' Official MV", 28_000_000),
        ]
        for sid, vid, cid, title, views in solo_songs:
            self.conn.execute(
                "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
                "VALUES (?, ?, ?, '2026-01-01')",
                (sid, bts_cid, title),
            )
            add_video(self.conn, vid, cid, title=title, song_id=sid)
            self._snapshot(vid, 0, views)

        # Dreamers: FIFA official video (485M, kind=other) + BANGTANTV Opening Ceremony (242M) + FIFA live (68M).
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (206, ?, ?, '2026-01-01')",
            (bts_cid, "Jung Kook 정국 (of BTS) featuring Fahad Al Kubaisi - Dreamers | FIFA World Cup 2022 Soundtrack"),
        )
        add_video(
            self.conn, "IwzkfMmNMpM", fifa_cid,
            title="Jung Kook 정국 (of BTS) featuring Fahad Al Kubaisi - Dreamers | FIFA World Cup 2022 Soundtrack",
            song_id=206,
        )
        add_video(
            self.conn, "jEdfjuG0Fx4", bts_cid,
            title="정국 (Jung Kook) 'Dreamers' @ FIFA World Cup Qatar 2022 Opening Ceremony",
            song_id=206,
        )
        add_video(
            self.conn, "Jm29kLeWqDA", fifa_cid,
            title="Jung Kook (of BTS) - Dreamers (FIFA World Cup Opening Ceremony)",
            song_id=206,
        )
        self._snapshot("IwzkfMmNMpM", 0, 485_000_000)
        self._snapshot("jEdfjuG0Fx4", 0, 242_000_000)
        self._snapshot("Jm29kLeWqDA", 0, 68_000_000)

        # Group songs must remain credited to BTS even with solo-member focus or remix siblings.
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (207, ?, \"BTS (방탄소년단) 'Butter' Official MV\", '2026-01-01')",
            (bts_cid,),
        )
        add_video(self.conn, "butter_mv", hybe_cid, title="BTS (방탄소년단) 'Butter' Official MV", song_id=207)
        add_video(self.conn, "butter_jimin", bts_cid, title="지민 (Jimin) 'Butter' Focus Cam", song_id=207)
        self._snapshot("butter_mv", 0, 990_000_000)
        self._snapshot("butter_jimin", 0, 10_000_000)

        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (208, ?, 'Coldplay X BTS - My Universe (Official Video)', '2026-01-01')",
            (bts_cid,),
        )
        add_video(
            self.conn, "3YqPKLZF_WU", coldplay_cid,
            title="Coldplay X BTS - My Universe (Official Video)", song_id=208,
        )
        add_video(
            self.conn, "HwRozlhZeIU", coldplay_cid,
            title="Coldplay X BTS - My Universe (SUGA's Remix) (Official Lyric Video)", song_id=208,
        )
        self._snapshot("3YqPKLZF_WU", 0, 354_000_000)
        self._snapshot("HwRozlhZeIU", 0, 10_000_000)
        self.conn.commit()

        with self._define(metric="cumulative", limit=20), \
             mock.patch.object(charts.snapshot, "take_snapshot"):
            results = charts.compute_chart("t")

        by_id = {r["id"]: r for r in results}
        self.assertEqual(by_id["seven_mv"]["uploader"], "Jung Kook")
        self.assertEqual(by_id["like_crazy_mv"]["uploader"], "Jimin")
        self.assertEqual(by_id["mona_lisa_mv"]["uploader"], "j-hope")
        self.assertEqual(by_id["daechwita_mv"]["uploader"], "Agust D")
        self.assertEqual(by_id["winter_ahead_mv"]["uploader"], "V")
        self.assertIn("IwzkfMmNMpM", by_id)
        self.assertEqual(by_id["IwzkfMmNMpM"]["views"], 795_000_000)
        self.assertEqual(by_id["IwzkfMmNMpM"]["uploader"], "Jung Kook")
        self.assertEqual(by_id["butter_mv"]["uploader"], "BTS")
        self.assertEqual(by_id["3YqPKLZF_WU"]["uploader"], "BTS")

    def test_min_unconfirmed_distributor_views_filters_and_promotes_on_growth(self):
        add_channel(self.conn, "UC_dist", "kpop", "SUPER SOUND Bugs!", "manual")
        add_channel(self.conn, "UC_label", "kpop", "Brand New Music", "manual")
        add_channel(self.conn, "UC_artist", "kpop", "Confirmed Artist", "wikidata")
        self.conn.execute(
            "UPDATE channels SET is_shared = 1, open_distributor = 1 WHERE channel_id = 'UC_dist'"
        )
        self.conn.execute(
            "UPDATE channels SET is_shared = 1, open_distributor = 0 WHERE channel_id = 'UC_label'"
        )

        # 1. Unconfirmed open-distributor song below floor -> filtered initially, kept in DB.
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (1, 'UC_dist', 'Unknown Act - Low Views MV', '2026-01-01')"
        )
        add_video(self.conn, "unconf_low", "UC_dist", title="Unknown Act - Low Views MV",
                  published_at=self._published(2), song_id=1)
        self._snapshot("unconf_low", 1, 818)

        # 2. Unconfirmed open-distributor song at floor -> kept.
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (2, 'UC_dist', 'Unknown Act - Hit MV', '2026-01-01')"
        )
        add_video(self.conn, "unconf_high", "UC_dist", title="Unknown Act - Hit MV",
                  published_at=self._published(2), song_id=2)
        self._snapshot("unconf_high", 0, 5000)

        # 3. Confirmed artist-channel song below floor -> kept.
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (3, 'UC_artist', 'Confirmed Artist - Own Channel MV', '2026-01-01')"
        )
        add_video(self.conn, "artist_low", "UC_artist", title="Confirmed Artist - Own Channel MV",
                  published_at=self._published(2), song_id=3)
        self._snapshot("artist_low", 0, 400)

        # 4. Curated-label song below floor -> kept.
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (4, 'UC_label', 'Label Act - Curated MV', '2026-01-01')"
        )
        add_video(self.conn, "label_low", "UC_label", title="Label Act - Curated MV",
                  published_at=self._published(2), song_id=4)
        self._snapshot("label_low", 0, 900)

        # 5. Multi-member song anchored to open distributor with a curated-label sibling -> kept.
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (5, 'UC_dist', 'Verbal Jint - Collab MV', '2026-01-01')"
        )
        add_video(self.conn, "multi_dist", "UC_dist", title="Verbal Jint - Collab MV",
                  published_at=self._published(2), song_id=5)
        add_video(self.conn, "multi_label", "UC_label", title="Verbal Jint - Collab Official MV",
                  published_at=self._published(2), song_id=5)
        self._snapshot("multi_dist", 0, 2000)
        self._snapshot("multi_label", 0, 1196)

        # 6. Open-distributor song matching a confirmed artist in artist_index -> kept.
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (6, 'UC_dist', 'Confirmed Artist - Distributor MV', '2026-01-01')"
        )
        add_video(self.conn, "artist_on_dist", "UC_dist", title="Confirmed Artist - Distributor MV",
                  published_at=self._published(2), song_id=6)
        self._snapshot("artist_on_dist", 0, 614)
        self.conn.commit()

        captured_candidates = []
        with self._define(
            metric="cumulative",
            published_within_days=7,
            required_video_kinds=["mv", "live_clip"],
            min_unconfirmed_distributor_views=5000,
        ), mock.patch.object(
            charts.snapshot,
            "take_snapshot",
            side_effect=lambda video_ids=None: captured_candidates.extend(video_ids or []),
        ):
            initial = charts.compute_chart("t")

        self.assertEqual(
            {r["id"] for r in initial},
            {"unconf_high", "artist_low", "label_low", "multi_dist", "artist_on_dist"},
        )
        # Filtered song remains in DB and candidate refresh pool.
        self.assertIn("unconf_low", captured_candidates)
        self.assertEqual(
            self.conn.execute("SELECT COUNT(*) FROM videos WHERE video_id = 'unconf_low'").fetchone()[0],
            1,
        )
        self.assertEqual(
            self.conn.execute("SELECT COUNT(*) FROM songs WHERE song_id = 1").fetchone()[0],
            1,
        )

        # Crossing the threshold promotes the song automatically on the next computation.
        self._snapshot("unconf_low", 0, 5200)
        self.conn.commit()
        with self._define(
            metric="cumulative",
            published_within_days=7,
            required_video_kinds=["mv", "live_clip"],
            min_unconfirmed_distributor_views=5000,
        ), mock.patch.object(charts.snapshot, "take_snapshot"):
            promoted = charts.compute_chart("t")

        self.assertIn("unconf_low", {r["id"] for r in promoted})

    def test_compute_chart_omits_excluded_artists_and_ai_tagged_videos(self):
        add_channel(self.conn, "UC_dist", "kpop", "SUPER SOUND Bugs!", "manual")
        self.conn.execute(
            "UPDATE channels SET is_shared = 1, open_distributor = 1 WHERE channel_id = 'UC_dist'"
        )
        rows = [
            (1, "UC_dist", "v_bb1", "[MV] Bancha Bara(반차바라) - Worked on My Machine(내 로컬에선 됐는데)", "[]"),
            (2, "UC_dist", "v_bb2", "반차바라 - 새 노래 Official MV", "[]"),
            (3, "UC_dist", "v_banderous", "BANDEROUS(밴더러스) - Track Official MV", "[]"),
            (4, "UC_dist", "v_banderous_ko", "밴더러스 - 노래 Official MV", "[]"),
            (5, "UC_dist", "v_sentimental", "SENTIMENTAL SQUAD - Track Official MV", "[]"),
            (6, "UC_dist", "v_sentimental_ko", "감성단속반 - 노래 Official MV", "[]"),
            (7, "UC_dist", "v_bara", "BARA - 광명진언 Mantra of Light (Jazz Ver.) Official M/V", "[]"),
            (8, "UC_dist", "v_suno", "신동댕동 '왕관 대신 체크' MV", '["Suno"]'),
            (9, "UC_dist", "v_suno_ko", "다른 아티스트 '노래' MV", '["수노"]'),
            (10, "UC_dist", "v_clean", "[MV] OH MY GIRL(오마이걸) _ Bara Bam(바라밤)", '["kpop"]'),
            (11, "UC_dist", "v_clean_pipe", "[MV] OH MY GIRL | Bara Bam", '["kpop"]'),
            (12, "UC_dist", "v_clean_space", "[MV] OH MY GIRL Bara Bam", '["kpop"]'),
            (13, "UC_a", "v_artist_bara", "Artist A - Bara Bam Official MV", '["kpop"]'),
            (14, "UC_a", "v_artist_own", "BARA - Own Channel Official MV", '["kpop"]'),
        ]
        for sid, cid, vid, title, tags in rows:
            self.conn.execute(
                "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
                "VALUES (?, ?, ?, '2026-01-01')",
                (sid, cid, title),
            )
            add_video(self.conn, vid, cid, title=title, published_at=self._published(1), song_id=sid)
            self.conn.execute("UPDATE videos SET tags = ? WHERE video_id = ?", (tags, vid))
            self._snapshot(vid, 0, 10000)
        self.conn.commit()

        with self._define(metric="cumulative", limit=10), \
             mock.patch.object(charts.snapshot, "take_snapshot"):
            results = charts.compute_chart("t")

        self.assertEqual(
            {r["id"] for r in results},
            {"v_clean", "v_clean_pipe", "v_clean_space", "v_artist_bara", "v_artist_own"},
        )

    def test_latest_release_date_only_skips_ineligible_same_day_uploads_and_keeps_eligible_today(self):
        add_channel(self.conn, "UC_dist", "kpop", "SUPER SOUND Bugs!", "manual")
        self.conn.execute(
            "UPDATE channels SET is_shared = 1, open_distributor = 1 WHERE channel_id = 'UC_dist'"
        )
        # Confirmed release yesterday + below-floor unconfirmed distributor upload today + excluded today.
        for sid, cid, title in (
            (1, "UC_a", "Artist A - Yesterday Official MV"),
            (2, "UC_dist", "Unknown Act - Low Today MV"),
            (3, "UC_dist", "[MV] Bancha Bara(반차바라) - Worked on My Machine"),
        ):
            self.conn.execute(
                "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
                "VALUES (?, ?, ?, '2026-01-01')",
                (sid, cid, title),
            )
        add_video(self.conn, "yest_ok", "UC_a", title="Artist A - Yesterday Official MV",
                  published_at=self._published(1), song_id=1)
        add_video(self.conn, "today_low", "UC_dist", title="Unknown Act - Low Today MV",
                  published_at=self._published(0), song_id=2)
        add_video(self.conn, "today_excl", "UC_dist",
                  title="[MV] Bancha Bara(반차바라) - Worked on My Machine",
                  published_at=self._published(0), song_id=3)
        self._snapshot("yest_ok", 0, 800)
        self._snapshot("today_low", 0, 1500)
        self._snapshot("today_excl", 0, 50000)
        self.conn.commit()

        latest_def = self._define(
            metric="cumulative",
            latest_release_date_only=True,
            required_video_kinds=["mv", "live_clip"],
            min_unconfirmed_distributor_views=2000,
            limit=6,
        )
        captured = []
        with latest_def, mock.patch.object(
            charts.snapshot,
            "take_snapshot",
            side_effect=lambda video_ids=None: captured.extend(video_ids or []),
        ):
            results = charts.compute_chart("t")

        self.assertEqual([r["id"] for r in results], ["yest_ok"])
        self.assertIn("yest_ok", captured)
        self.assertIn("today_low", captured)
        self.assertNotIn("today_excl", captured)

        # Adding an eligible confirmed release today switches both refresh and chart output to today.
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (4, 'UC_a', 'Artist A - Today Official MV', '2026-01-01')"
        )
        add_video(self.conn, "today_ok", "UC_a", title="Artist A - Today Official MV",
                  published_at=self._published(0), song_id=4)
        self._snapshot("today_ok", 0, 900)
        self.conn.commit()

        captured.clear()
        with latest_def, mock.patch.object(
            charts.snapshot,
            "take_snapshot",
            side_effect=lambda video_ids=None: captured.extend(video_ids or []),
        ):
            results_today = charts.compute_chart("t")

        self.assertEqual([r["id"] for r in results_today], ["today_ok"])
        self.assertNotIn("yest_ok", captured)
        self.assertIn("today_ok", captured)

    def test_latest_release_date_only_verify_live_falls_back_to_previous_date_and_stops_on_first_live_date(self):
        for sid, title in (
            (1, "Today Synthetic"),
            (2, "Today Desc AI"),
            (3, "Yesterday Valid"),
            (4, "Older Valid"),
        ):
            self.conn.execute(
                "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
                "VALUES (?, 'UC_a', ?, '2026-01-01')",
                (sid, title),
            )

        add_video(self.conn, "today_synth", "UC_a", title="Today Synthetic (Official MV)",
                  published_at=self._published(0), song_id=1)
        add_video(self.conn, "today_desc", "UC_a", title="Today Desc AI (Official MV)",
                  published_at=self._published(0), song_id=2)
        add_video(self.conn, "yest_live", "UC_a", title="Yesterday Valid (Official MV)",
                  published_at=self._published(1), song_id=3)
        add_video(self.conn, "older_live", "UC_a", title="Older Valid (Official MV)",
                  published_at=self._published(2), song_id=4)
        self._snapshot("today_synth", 0, 5000)
        self._snapshot("today_desc", 0, 4000)
        self._snapshot("yest_live", 0, 3000)
        self._snapshot("older_live", 0, 9000)
        self.conn.commit()

        responses = {
            "https://www.youtube.com/watch?v=today_synth": {
                "views": 5000, "contains_synthetic_media": True, "tags": [], "description": "",
            },
            "https://www.youtube.com/watch?v=today_desc": {
                "views": 4000,
                "contains_synthetic_media": False,
                "tags": [],
                "description": "이 곡은 수노(Suno)로 만들었고 직접 편집했습니다.",
            },
            "https://www.youtube.com/watch?v=yest_live": {
                "views": 3000, "contains_synthetic_media": False, "tags": [], "description": "",
            },
            "https://www.youtube.com/watch?v=older_live": {
                "views": 9000, "contains_synthetic_media": False, "tags": [], "description": "",
            },
        }
        refreshed = []
        verified_calls = []

        def fake_fetch(urls):
            verified_calls.append(list(urls))
            return {u: responses[u] for u in urls if u in responses}

        latest_def = self._define(
            metric="cumulative",
            latest_release_date_only=True,
            required_video_kinds=["mv", "live_clip"],
            min_unconfirmed_distributor_views=2000,
            limit=6,
        )
        with latest_def, mock.patch.object(
            charts.snapshot,
            "take_snapshot",
            side_effect=lambda video_ids=None: refreshed.extend(video_ids or []),
        ), mock.patch("charts.youtube_api.batch_fetch_metadata", side_effect=fake_fetch):
            results = charts.compute_chart("t", verify_live=True)

        self.assertEqual([r["id"] for r in results], ["yest_live"])
        self.assertIn("yest_live", refreshed)
        self.assertNotIn("older_live", refreshed)
        self.assertEqual(
            verified_calls,
            [
                [
                    "https://www.youtube.com/watch?v=today_synth",
                    "https://www.youtube.com/watch?v=today_desc",
                ],
                ["https://www.youtube.com/watch?v=yest_live"],
            ],
        )

        # When the newest date already has a valid live release, older dates make zero verification calls.
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (5, 'UC_a', 'Today Clean', '2026-01-01')"
        )
        add_video(self.conn, "today_clean", "UC_a", title="Today Clean (Official MV)",
                  published_at=self._published(0), song_id=5)
        self._snapshot("today_clean", 0, 2500)
        self.conn.commit()
        responses["https://www.youtube.com/watch?v=today_clean"] = {
            "views": 2500, "contains_synthetic_media": False, "tags": [], "description": "",
        }
        verified_calls.clear()

        with latest_def, mock.patch.object(charts.snapshot, "take_snapshot"), \
             mock.patch("charts.youtube_api.batch_fetch_metadata", side_effect=fake_fetch):
            results_today = charts.compute_chart("t", verify_live=True)

        self.assertEqual([r["id"] for r in results_today], ["today_clean"])
        self.assertEqual(
            verified_calls,
            [[
                "https://www.youtube.com/watch?v=today_synth",
                "https://www.youtube.com/watch?v=today_desc",
                "https://www.youtube.com/watch?v=today_clean",
            ]],
        )

    def test_latest_release_date_only_gained_skips_newest_date_without_baseline(self):
        add_video(self.conn, "today_no_base", "UC_a", title="Today New (Official MV)",
                  published_at=self._published(0), song_id=1)
        add_video(self.conn, "yest_gained", "UC_a", title="Yesterday Gained (Official MV)",
                  published_at=self._published(1), song_id=2)
        self._snapshot("today_no_base", 0, 5000)
        self._snapshot("yest_gained", 10, 1000)
        self._snapshot("yest_gained", 0, 3500)
        self.conn.commit()

        with self._define(
            metric="gained", window_days=7, latest_release_date_only=True, limit=5,
        ), mock.patch.object(charts.snapshot, "take_snapshot"):
            results = charts.compute_chart("t")

        self.assertEqual([r["id"] for r in results], ["yest_gained"])

    def test_verify_live_treats_synthetic_media_as_ineligible_with_failover_and_backfill(self):
        for sid, title in (
            (1, "Group Failover"),
            (2, "Synthetic Singleton"),
            (3, "Desc Disclosed"),
            (4, "Clean Backfill"),
        ):
            self.conn.execute(
                "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
                "VALUES (?, 'UC_a', ?, '2026-01-01')",
                (sid, title),
            )

        add_video(self.conn, "g1_mv", "UC_a", title="Group Failover (Official MV)", song_id=1)
        add_video(self.conn, "g1_lc", "UC_a", title="Group Failover Live Clip", song_id=1)
        add_video(self.conn, "g2_mv", "UC_a", title="Synthetic Singleton (Official MV)", song_id=2)
        add_video(self.conn, "g3_mv", "UC_a", title="Desc Disclosed (Official MV)", song_id=3)
        add_video(self.conn, "g4_mv", "UC_a", title="Clean Backfill (Official MV)", song_id=4)
        self._snapshot("g1_mv", 0, 5000)
        self._snapshot("g1_lc", 0, 1000)
        self._snapshot("g2_mv", 0, 4000)
        self._snapshot("g3_mv", 0, 3000)
        self._snapshot("g4_mv", 0, 2000)
        self.conn.commit()

        responses = {
            "https://www.youtube.com/watch?v=g1_mv": {
                "views": 5000, "contains_synthetic_media": True, "tags": [], "description": "",
            },
            "https://www.youtube.com/watch?v=g1_lc": {
                "views": 1000, "contains_synthetic_media": False, "tags": [], "description": "",
            },
            "https://www.youtube.com/watch?v=g2_mv": {
                "views": 4000, "contains_synthetic_media": True, "tags": [], "description": "",
            },
            "https://www.youtube.com/watch?v=g3_mv": {
                "views": 3000,
                "contains_synthetic_media": False,
                "tags": [],
                "description": "이 곡은 수노(Suno)로 만들었고 직접 편집했습니다.",
            },
            "https://www.youtube.com/watch?v=g4_mv": {
                "views": 2000, "contains_synthetic_media": False, "tags": [], "description": "",
            },
        }

        with self._define(metric="cumulative", limit=2, required_video_kinds=["mv", "live_clip"]), \
             mock.patch.object(charts.snapshot, "take_snapshot"), \
             mock.patch(
                 "charts.youtube_api.batch_fetch_metadata",
                 side_effect=lambda urls: {u: responses[u] for u in urls if u in responses},
             ):
            results = charts.compute_chart("t", verify_live=True)

        self.assertEqual([(r["id"], r["views"]) for r in results], [("g1_lc", 6000), ("g4_mv", 2000)])


class KstReleaseDateTest(unittest.TestCase):
    """Release dates are KST calendar days on every date-scoped chart."""

    BOUNDARY = (
        ("a", "2026-12-06T14:59:59Z", date(2026, 12, 6)),
        ("b", "2026-12-06T15:00:00Z", date(2026, 12, 7)),
        ("c", "2026-12-07T14:59:59Z", date(2026, 12, 7)),
        ("d", "2026-12-07T15:00:00Z", date(2026, 12, 8)),
    )

    def setUp(self):
        self.conn = make_db(keep_open=True)
        self.addCleanup(self.conn.really_close)
        self.enterContext(mock.patch.object(db, "get_connection", return_value=self.conn))
        self.enterContext(mock.patch.object(charts.snapshot, "take_snapshot"))
        add_channel(self.conn, "UC_a", genre="kpop", display_name="Artist A")
        for sid, (vid, published_at, _) in enumerate(self.BOUNDARY, 1):
            add_video(self.conn, vid, "UC_a", title=f"Song {vid.upper()} (Official MV)",
                      published_at=published_at, song_id=sid)
            add_snapshot(self.conn, vid, "2026-12-08", 10_000 * sid)
        add_video(self.conn, "new_year", "UC_a", title="New Year (Official MV)",
                  published_at="2026-12-31T15:00:00Z", song_id=9)
        add_snapshot(self.conn, "new_year", "2026-12-08", 5_000)
        self.conn.commit()

    def _ids(self, name, target_date):
        results = charts.compute_chart(name, target_date=target_date, today=date(2026, 12, 9))
        return {r["id"] for r in results}

    def test_boundary_timestamps_convert_to_kst_days(self):
        from shared import dates

        for _, published_at, expected in self.BOUNDARY:
            with self.subTest(published_at=published_at):
                self.assertEqual(dates.to_kst_date(published_at), expected)
                self.assertEqual(dates.to_kst_date(published_at.replace("Z", "+00:00")), expected)
                self.assertEqual(dates.to_kst_date(published_at[:-1]), expected)
                stored = self.conn.execute(
                    f"SELECT {dates.KST_RELEASE_DATE_SQL} FROM videos WHERE published_at = ?",
                    (published_at,),
                ).fetchone()[0]
                self.assertEqual(stored, expected.isoformat())

    def test_released_today_buckets_by_kst_day(self):
        self.assertEqual(self._ids("kpop_released_today", "2026-12-06"), {"a"})
        self.assertEqual(self._ids("kpop_released_today", "2026-12-07"), {"b", "c"})
        self.assertEqual(self._ids("kpop_released_today", "2026-12-08"), {"d"})

    def test_new_week_window_ends_on_kst_target_day(self):
        self.assertEqual(self._ids("kpop_new_week", "2026-12-07"), {"a", "b", "c"})
        self.assertEqual(self._ids("kpop_new_week", "2026-12-08"), {"a", "b", "c", "d"})

    def test_release_date_and_year_display_use_kst(self):
        results = {r["id"]: r for r in charts.compute_chart("kpop_alltime")}
        self.assertEqual(
            {vid: results[vid]["release_date"] for vid, _, _ in self.BOUNDARY},
            {"a": "2026.12.06", "b": "2026.12.07", "c": "2026.12.07", "d": "2026.12.08"},
        )
        self.assertEqual(results["new_year"]["release_year"], 2027)
        self.assertEqual(results["new_year"]["release_date"], "2027.01.01")


class LoadDefinitionRankedTest(unittest.TestCase):
    def test_ranked_defaults_to_true_when_omitted(self):
        self.assertIs(charts.load_definition("kpop_alltime")["ranked"], True)
        self.assertIs(charts.load_definition("kpop_newest")["ranked"], True)

    def test_kpop_new_week_loads_ranked_false(self):
        self.assertIs(charts.load_definition("kpop_new_week")["ranked"], False)

    def test_min_unconfirmed_distributor_views_defaults_and_validation(self):
        import tempfile
        from pathlib import Path

        self.assertEqual(charts.load_definition("kpop_new_week").get("min_unconfirmed_distributor_views"), 5000)
        self.assertEqual(
            charts.load_definition("kpop_released_today").get("min_unconfirmed_distributor_views"), 2000
        )
        self.assertIsNone(charts.load_definition("kpop_alltime").get("min_unconfirmed_distributor_views"))
        self.assertIsNone(charts.load_definition("kpop_top_year").get("min_unconfirmed_distributor_views"))

        for bad in ("-1", '"5000"', "true", "false"):
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as tmpdir:
                chart_file = Path(tmpdir) / "charts.yaml"
                chart_file.write_text(
                    "- name: bad_chart\n"
                    "  genre: kpop\n"
                    "  metric: cumulative\n"
                    "  window_days: null\n"
                    "  limit: 10\n"
                    f"  min_unconfirmed_distributor_views: {bad}\n",
                    encoding="utf-8",
                )
                with mock.patch.object(charts, "CHARTS_FILE", chart_file), self.assertRaises(ValueError):
                    charts.load_definition("bad_chart")

    def test_published_within_days_validation_rejects_invalid_values(self):
        import tempfile
        from pathlib import Path

        for bad in ("0", "-1", '"7"', "true", "false", "7.5"):
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as tmpdir:
                chart_file = Path(tmpdir) / "charts.yaml"
                chart_file.write_text(
                    "- name: bad_window\n"
                    "  genre: kpop\n"
                    "  metric: newest\n"
                    "  window_days: null\n"
                    "  limit: 10\n"
                    f"  published_within_days: {bad}\n",
                    encoding="utf-8",
                )
                with mock.patch.object(charts, "CHARTS_FILE", chart_file), self.assertRaises(ValueError):
                    charts.load_definition("bad_window")


if __name__ == "__main__":
    unittest.main()


class ExcludedSongChartTest(unittest.TestCase):
    setUp = ComputeChartTest.setUp
    _define = ComputeChartTest._define
    _snapshot = ComputeChartTest._snapshot
    _published = ComputeChartTest._published

    def test_listed_upload_excludes_its_whole_song_before_any_filter(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.object(charts.discovery, "CHANNELS_DIR", folder))
        (folder / "kpop_exclude_songs.yaml").write_text(
            "- {video_id: unsnapped, reason: r, source: s}\n- {video_id: audio_kind, reason: r, source: s}\n",
            encoding="utf-8",
        )
        add_channel(self.conn, "UC_b", genre="kpop", display_name="Distributor B")
        for song_id, title, listed, kind in (
            (1, "Glow", "unsnapped", None), (2, "Bed", "audio_kind", "audio"), (3, "Clean", None, None),
        ):
            self.conn.execute(
                "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
                "VALUES (?, 'UC_a', ?, '2026-01-01')", (song_id, title),
            )
            add_video(self.conn, f"sibling{song_id}", "UC_a", title=f"Artist A - {title} MV", song_id=song_id)
            self._snapshot(f"sibling{song_id}", 0, 1000 * song_id)
            if listed:
                add_video(self.conn, listed, "UC_b", title=f"{title} (Audio)", song_id=song_id)
                self.conn.execute("UPDATE videos SET video_kind = ? WHERE video_id = ?", (kind, listed))
        self._snapshot("audio_kind", 0, 50_000)
        self.conn.commit()

        with self._define(required_video_kinds=["mv"]):
            results = charts.compute_chart("t")
        self.assertEqual([r["id"] for r in results], ["sibling3"])
        self.assertEqual(charts._candidate_video_ids(self.conn, "kpop", 10), ["sibling3"])

    def test_listed_upload_after_the_chart_day_still_excludes_its_song(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.object(charts.discovery, "CHANNELS_DIR", folder))
        (folder / "kpop_exclude_songs.yaml").write_text("- {video_id: later, reason: r, source: s}\n", encoding="utf-8")
        add_channel(self.conn, "UC_b", genre="kpop", display_name="Distributor B")
        for song_id, title in ((1, "Glow"), (2, "Clean")):
            self.conn.execute(
                "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
                "VALUES (?, 'UC_a', ?, '2026-01-01')", (song_id, title),
            )
            add_video(self.conn, f"sibling{song_id}", "UC_a", title=f"Artist A - {title} MV", song_id=song_id)
            self._snapshot(f"sibling{song_id}", 3, 1000 * song_id)
        # Published after the chart day, so a completed-days chart drops it before grouping.
        add_video(self.conn, "later", "UC_b", title="Glow (Audio)", published_at=self._published(0), song_id=1)
        self.conn.commit()

        with self._define(completed_days_only=True):
            results = charts.compute_chart("t", target_date=self.today - timedelta(days=2))
        self.assertEqual([r["id"] for r in results], ["sibling2"])
