import contextlib
import io
import os
import tempfile
import time
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from .context import add_channel, add_snapshot, add_video, make_db

import charts
import run
from render import pipeline, thumbnail
from shared import config, youtube_upload
from shared.dates import today_kst


COMPLETED_CHARTS = ("kpop_released_today", "kpop_new_week", "kpop_weekly_gainers")
ROLLING_CHARTS = ("kpop_alltime", "kpop_newest", "kpop_top_year")


class CompletedDayGuardTest(unittest.TestCase):
    def setUp(self):
        self.today = today_kst()
        self.yesterday = self.today - timedelta(days=1)
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.object(config, "CHARTS_DIR", self.root))
        self.enterContext(mock.patch.object(pipeline, "CLIPS_DIR", str(self.root)))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.video = self.root / "test.mp4"
        self.video.write_bytes(b"test")
        self.csv = self.root / "kpop_released_today.csv"
        self.csv.write_text(
            "rank,title,artist,url\n"
            "1,Song,Artist,https://www.youtube.com/watch?v=abcdefghijk\n",
            encoding="utf-8",
        )

    def test_compute_and_snapshot_refresh_use_completed_release_dates(self):
        conn = make_db(keep_open=True)
        self.addCleanup(conn.really_close)
        add_channel(conn, "UC_a", genre="kpop", display_name="Artist A")
        for i, (name, day) in enumerate((("current", self.today), ("completed", self.yesterday)), 1):
            add_video(conn, name, "UC_a", title=f"{name} (Official MV)", song_id=i,
                      published_at=f"{day}T00:00:00Z")
            for days_ago, views in ((8, 10000), (0, 20000)):
                add_snapshot(conn, name, (self.today - timedelta(days=days_ago)).isoformat(), views)
        conn.commit()

        with mock.patch.object(charts.db, "get_connection", return_value=conn), \
             mock.patch.object(charts.snapshot, "take_snapshot") as snapshot, \
             mock.patch.object(charts, "_latest_and_baseline_views",
                               wraps=charts._latest_and_baseline_views) as views:
            for name in COMPLETED_CHARTS:
                with self.subTest(chart=name):
                    results = charts.compute_chart(name)
                    self.assertEqual(views.call_args.kwargs["reference_date"], self.yesterday)
                    self.assertEqual([entry["id"] for entry in results], ["completed"])
                    self.assertEqual(snapshot.call_args.kwargs["video_ids"], ["completed"])
            for name in ROLLING_CHARTS:
                with self.subTest(chart=name):
                    results = charts.compute_chart(name)
                    self.assertIsNone(views.call_args.kwargs["reference_date"])
                    self.assertEqual({entry["id"] for entry in results}, {"current", "completed"})

    def test_pipeline_uses_completed_date_and_skips_empty_slate_on_zero_rows(self):
        with mock.patch.object(charts, "compute_chart", return_value=[]) as compute, \
             mock.patch("render.zero_release_short.render_zero_release_short") as slate:
            for name in (*COMPLETED_CHARTS, *ROLLING_CHARTS):
                with self.subTest(chart=name):
                    pipeline.run_pipeline(chart_name=name)
                    expected = self.yesterday if name in COMPLETED_CHARTS else None
                    self.assertEqual(compute.call_args.kwargs.get("target_date"), expected)
            slate.assert_not_called()

    def test_thumbnail_uses_completed_date_for_labels(self):
        first_of_month = date(2026, 12, 1)
        noon_kst = datetime(2026, 12, 1, 3, tzinfo=timezone.utc).timestamp()
        self.enterContext(mock.patch("time.time", return_value=noon_kst))
        for name in (*COMPLETED_CHARTS, *ROLLING_CHARTS):
            with self.subTest(chart=name):
                reference = date(2026, 11, 30) if name in COMPLETED_CHARTS else first_of_month
                actual = thumbnail.resolve_chart_copy(name, [])
                expected = thumbnail.resolve_chart_copy(name, [], reference_date=reference)
                self.assertEqual(actual, expected)

    def test_upload_uses_completed_date_for_all_completed_charts(self):
        resolved = []

        def record_date(*args, **kwargs):
            day = resolve_date(*args, **kwargs)
            resolved.append((args[0]["name"], day))
            return day

        resolve_date = charts.resolve_chart_target_date
        with mock.patch.object(charts, "resolve_chart_target_date", side_effect=record_date):
            for name in COMPLETED_CHARTS:
                with self.subTest(chart=name):
                    result = youtube_upload.upload_video(
                        self.video, title="Chart", chart_name=name, dry_run=True,
                    )
                    self.assertEqual(resolved[-1], (name, self.yesterday))
                    self.assertEqual(result["body"]["snippet"]["title"], "Chart")
        result = youtube_upload.upload_video(
            self.video, title="Chart", tracklist_csv=self.csv, dry_run=True,
        )
        expected_date = youtube_upload.format_empty_release_date(self.yesterday)
        self.assertIn(f"released on {expected_date}", result["body"]["snippet"]["description"])

    def test_explicit_current_and_future_dates_require_override(self):
        conn = make_db(keep_open=True)
        self.addCleanup(conn.really_close)
        self.enterContext(mock.patch.object(charts.db, "get_connection", return_value=conn))
        self.enterContext(mock.patch.object(charts.snapshot, "take_snapshot"))
        self.enterContext(mock.patch("render.zero_release_short.render_zero_release_short"))
        for name in COMPLETED_CHARTS:
            for day in (self.today, self.today + timedelta(days=1)):
                calls = {
                    "compute": lambda **kw: charts.compute_chart(name, target_date=day, **kw),
                    "pipeline": lambda **kw: pipeline.run_pipeline(chart_name=name, target_date=day, **kw),
                    "thumbnail": lambda **kw: thumbnail.resolve_chart_copy(name, [], reference_date=day, **kw),
                    "upload": lambda **kw: youtube_upload.upload_video(
                        self.video, title="Chart", chart_name=name, target_date=day, dry_run=True, **kw,
                    ),
                }
                for entry_point, call in calls.items():
                    with self.subTest(chart=name, day=day, entry_point=entry_point):
                        with self.assertRaisesRegex(ValueError, r"completed calendar date .*--allow-incomplete-date"):
                            call()
                        call(allow_incomplete_date=True)

    def test_cli_reports_completed_date_error_with_exit_code_one(self):
        cases = (
            ("chart", "--name", "kpop_released_today"),
            ("thumbnail", "--chart", "kpop_new_week"),
            ("upload", str(self.video), "--chart-name", "kpop_weekly_gainers", "--title", "Chart", "--dry-run"),
        )
        for command in cases:
            with self.subTest(command=command[0]), \
                 mock.patch("sys.argv", ["run.py", *command, "--date", str(self.today)]), \
                 mock.patch.object(run, "ensure_yt_dlp_up_to_date"), \
                 contextlib.redirect_stderr(io.StringIO()) as stderr, \
                 self.assertRaises(SystemExit) as exit_status:
                run.main()
            self.assertEqual(exit_status.exception.code, 1)
            self.assertIn("requires a completed calendar date", stderr.getvalue())

    def test_chart_definition_requires_a_boolean_completed_days_flag(self):
        definitions = self.root / "charts.yaml"
        definitions.write_text("- name: chart\n  completed_days_only: 'true'\n", encoding="utf-8")
        with mock.patch.object(charts, "CHARTS_FILE", definitions):
            with self.assertRaisesRegex(ValueError, "completed_days_only must be a boolean"):
                charts.load_definition("chart")


@unittest.skipUnless(hasattr(time, "tzset"), "host timezone switching needs time.tzset")
class CompletedDayHostTimezoneTest(unittest.TestCase):
    # 2026-12-08 03:30 UTC is Dec 7 19:30 in Los Angeles and Dec 8 12:30 in Seoul.
    INSTANT = datetime(2026, 12, 8, 3, 30, tzinfo=timezone.utc).timestamp()

    def setUp(self):
        original = os.environ.get("TZ")

        def restore():
            if original is None:
                os.environ.pop("TZ", None)
            else:
                os.environ["TZ"] = original
            time.tzset()

        self.addCleanup(restore)
        self.enterContext(mock.patch("time.time", return_value=self.INSTANT))

    def test_completed_day_resolution_ignores_host_timezone(self):
        definition = charts.load_definition("kpop_released_today")
        for zone in ("America/Los_Angeles", "Asia/Seoul", "UTC"):
            with self.subTest(zone=zone):
                os.environ["TZ"] = zone
                time.tzset()
                self.assertEqual(charts.resolve_chart_target_date(definition), date(2026, 12, 7))
                self.assertEqual(charts.resolve_chart_target_date(definition, "2026-12-07"), date(2026, 12, 7))
                with self.assertRaisesRegex(ValueError, "latest completed date is 2026-12-07"):
                    charts.resolve_chart_target_date(definition, "2026-12-08")
