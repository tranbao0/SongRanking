"""Tests for target_date_only chart filtering and zero-release skips."""

import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

import tests.context  # noqa: F401
from tests.context import add_channel, add_snapshot, add_video, make_db

import charts
from render import pipeline
from shared import config, youtube_upload


def setUpModule():
    resolve_date = charts.resolve_chart_target_date

    def resolve_with_fixture_date(*args, today=None, **kwargs):
        return resolve_date(*args, today=today or date(2026, 12, 8), **kwargs)

    patcher = mock.patch.object(charts, "resolve_chart_target_date", resolve_with_fixture_date)
    patcher.start()
    unittest.addModuleCleanup(patcher.stop)


class ReleasedTodayChartConfigAndFilteringTest(unittest.TestCase):
    def test_kpop_released_today_uses_target_date_only(self):
        defn = charts.load_definition("kpop_released_today")
        self.assertIs(defn.get("target_date_only"), True)
        self.assertFalse(defn.get("latest_release_date_only", False))

    def test_kpop_released_today_returns_empty_on_target_date_without_walking_back(self):
        conn = make_db(keep_open=True)
        self.addCleanup(conn.really_close)
        add_channel(conn, "UC_k", genre="kpop", display_name="K-Pop Label")
        add_video(
            conn,
            "dec04mv0001",
            "UC_k",
            title="December Fourth (Official MV)",
            published_at="2026-12-04T09:00:00Z",
            song_id=1,
        )
        add_snapshot(conn, "dec04mv0001", "2026-12-06", 250_000)
        conn.commit()

        with mock.patch.object(charts.db, "get_connection", return_value=conn), \
             mock.patch.object(charts.snapshot, "take_snapshot") as refresh:
            results = charts.compute_chart("kpop_released_today", target_date="2026-12-06")

        self.assertEqual(results, [])
        self.assertEqual(refresh.call_args.kwargs["video_ids"], [])

    def test_target_date_only_returns_strictly_matching_day_by_earliest_upload(self):
        conn = make_db(keep_open=True)
        self.addCleanup(conn.really_close)
        add_channel(conn, "UC_k", genre="kpop", display_name="K-Pop Label")
        add_video(
            conn, "dec04orig01", "UC_k", title="Old Song (Official MV)",
            published_at="2026-12-04T09:00:00Z", song_id=1,
        )
        add_video(
            conn, "dec06reup01", "UC_k", title="Old Song Live Clip",
            published_at="2026-12-06T09:00:00Z", song_id=1,
        )
        add_video(
            conn, "dec06new001", "UC_k", title="Brand New (Official MV)",
            published_at="2026-12-06T12:00:00Z", song_id=2,
        )
        add_video(
            conn, "dec07fut001", "UC_k", title="Tomorrow Song (Official MV)",
            published_at="2026-12-07T09:00:00Z", song_id=3,
        )
        for vid, views in (
            ("dec04orig01", 900_000),
            ("dec06reup01", 800_000),
            ("dec06new001", 120_000),
            ("dec07fut001", 999_000),
        ):
            add_snapshot(conn, vid, "2026-12-06", views)
        conn.commit()

        with mock.patch.object(charts.db, "get_connection", return_value=conn), \
             mock.patch.object(charts.snapshot, "take_snapshot") as refresh:
            dec6 = charts.compute_chart("kpop_released_today", target_date=date(2026, 12, 6))
            dec4 = charts.compute_chart("kpop_released_today", target_date="2026-12-04")
            dec5 = charts.compute_chart("kpop_released_today", target_date="2026-12-05")

        self.assertEqual([r["id"] for r in dec6], ["dec06new001"])
        self.assertEqual([r["id"] for r in dec4], ["dec04orig01"])
        self.assertEqual(dec5, [])
        self.assertEqual(refresh.call_args.kwargs["video_ids"], [])

    def test_target_date_only_verify_live_does_not_fall_back_to_previous_day(self):
        conn = make_db(keep_open=True)
        self.addCleanup(conn.really_close)
        add_channel(conn, "UC_k", genre="kpop", display_name="K-Pop Label")
        add_video(
            conn, "dec04live01", "UC_k", title="Dec 4 Live (Official MV)",
            published_at="2026-12-04T09:00:00Z", song_id=1,
        )
        add_video(
            conn, "dec06synth1", "UC_k", title="Dec 6 Synthetic (Official MV)",
            published_at="2026-12-06T09:00:00Z", song_id=2,
        )
        add_snapshot(conn, "dec04live01", "2026-12-06", 500_000)
        add_snapshot(conn, "dec06synth1", "2026-12-06", 300_000)
        conn.commit()

        responses = {
            "https://www.youtube.com/watch?v=dec06synth1": {
                "views": 300_000, "contains_synthetic_media": True, "tags": [], "description": "",
            },
            "https://www.youtube.com/watch?v=dec04live01": {
                "views": 500_000, "contains_synthetic_media": False, "tags": [], "description": "",
            },
        }
        with mock.patch.object(charts.db, "get_connection", return_value=conn), \
             mock.patch.object(charts.snapshot, "take_snapshot"), \
             mock.patch(
                 "charts.youtube_api.batch_fetch_metadata",
                 side_effect=lambda urls: {u: responses[u] for u in urls if u in responses},
             ):
            results = charts.compute_chart(
                "kpop_released_today", verify_live=True, target_date="2026-12-06",
            )

        self.assertEqual(results, [])

    def test_invalid_target_date_and_conflicting_flags_raise(self):
        with self.assertRaises(ValueError):
            charts.parse_target_date("2026/12/06")
        with self.assertRaises(ValueError):
            charts.parse_target_date("not-a-date")

        with tempfile.TemporaryDirectory() as tmp:
            bad_yaml = Path(tmp) / "charts.yaml"
            bad_yaml.write_text(
                "- name: conflicting_dates\n"
                "  genre: kpop\n"
                "  metric: cumulative\n"
                "  window_days: null\n"
                "  limit: 5\n"
                "  target_date_only: true\n"
                "  latest_release_date_only: true\n",
                encoding="utf-8",
            )
            with mock.patch.object(charts, "CHARTS_FILE", bad_yaml):
                with self.assertRaisesRegex(ValueError, "target_date_only"):
                    charts.load_definition("conflicting_dates")


class ReleasedTodayPipelineAndUploaderTest(unittest.TestCase):
    def test_cli_chart_kpop_released_today_with_zero_qualifying_rows_skips_render_and_exits_zero(self):
        import run as run_cli

        conn = make_db(keep_open=True)
        self.addCleanup(conn.really_close)
        add_channel(conn, "UC_k", genre="kpop", display_name="K-Pop Label")
        add_video(
            conn,
            "dec05mv0001",
            "UC_k",
            title="Yesterday Song (Official MV)",
            published_at="2026-12-05T09:00:00Z",
            song_id=1,
        )
        add_snapshot(conn, "dec05mv0001", "2026-12-06", 250_000)
        conn.commit()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            charts_dir = root / "charts"
            clips_dir = root / "clips"
            charts_dir.mkdir()
            clips_dir.mkdir()
            stdout_buf = io.StringIO()

            with mock.patch.object(config, "CHARTS_DIR", charts_dir), \
                 mock.patch.object(pipeline, "CLIPS_DIR", str(clips_dir)), \
                 mock.patch.object(pipeline, "_select_backend", return_value=(lambda u: {}, lambda *a, **k: [])), \
                 mock.patch.object(pipeline, "detect_render_backend", return_value=None), \
                 mock.patch.object(charts.db, "get_connection", return_value=conn), \
                 mock.patch.object(charts.snapshot, "take_snapshot"), \
                 mock.patch.object(run_cli, "ensure_yt_dlp_up_to_date"), \
                 mock.patch.object(youtube_upload, "upload_video") as upload_mock, \
                 mock.patch.object(
                     sys,
                     "argv",
                     ["run.py", "chart", "--name", "kpop_released_today", "--date", "2026-12-06"],
                 ), \
                 contextlib.redirect_stdout(stdout_buf):
                try:
                    run_cli.main()
                    exit_code = 0
                except SystemExit as exc:
                    exit_code = 0 if exc.code is None else exc.code

            self.assertEqual(exit_code, 0)
            self.assertEqual(list(clips_dir.rglob("*.mp4")), [])
            self.assertFalse((charts_dir / "kpop_released_today.csv").exists())
            upload_mock.assert_not_called()
            output = stdout_buf.getvalue()
            self.assertIn("No qualifying releases for kpop_released_today on 2026-12-06", output)

    def test_pipeline_skips_render_and_writes_no_files_on_zero_releases(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            charts_dir = root / "charts"
            clips_dir = root / "clips"
            charts_dir.mkdir()
            clips_dir.mkdir()
            stdout_buf = io.StringIO()

            with mock.patch.object(config, "CHARTS_DIR", charts_dir), \
                 mock.patch.object(pipeline, "CLIPS_DIR", str(clips_dir)), \
                 mock.patch.object(pipeline, "_select_backend", return_value=(lambda u: {}, lambda *a, **k: [])), \
                 mock.patch.object(pipeline, "detect_render_backend", return_value=None), \
                 mock.patch("charts.compute_chart", return_value=[]) as compute_mock, \
                 mock.patch("shared.title_cleaner.clean_titles", side_effect=AssertionError("must not call Gemini")):
                with contextlib.redirect_stdout(stdout_buf):
                    pipeline.run_pipeline(
                        chart_name="kpop_released_today",
                        target_date="2026-12-06",
                    )

            compute_mock.assert_called_once_with(
                "kpop_released_today",
                limit=None,
                verify_live=True,
                target_date=date(2026, 12, 6),
            )
            self.assertEqual(list(clips_dir.rglob("*.mp4")), [])
            self.assertFalse((charts_dir / "kpop_released_today.csv").exists())
            self.assertIn(
                "No qualifying releases for kpop_released_today on 2026-12-06. Skipping render.",
                stdout_buf.getvalue(),
            )

    def test_youtube_upload_rejects_empty_kpop_released_today_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            charts_dir = root / "charts"
            charts_dir.mkdir()
            csv_path = charts_dir / "kpop_released_today.csv"
            csv_path.write_text("rank,title,artist,url\n", encoding="utf-8")
            mp4_path = root / "final_compilation.mp4"
            mp4_path.write_bytes(b"fake-video-bytes")

            with self.assertRaisesRegex(ValueError, "no active ranked rows"):
                youtube_upload.build_tracklist_lines(
                    csv_path,
                    chart_name="kpop_released_today",
                )

            with mock.patch.object(youtube_upload, "get_authenticated_service") as auth_mock:
                with self.assertRaisesRegex(ValueError, "no active ranked rows"):
                    youtube_upload.upload_video(
                        mp4_path,
                        tracklist_csv=csv_path,
                        chart_name="kpop_released_today",
                        target_date="2026-12-06",
                        dry_run=False,
                    )
                auth_mock.assert_not_called()

    def test_cli_chart_date_and_upload_rejects_empty_day_csv(self):
        import run as run_cli

        with mock.patch.object(run_cli, "ensure_yt_dlp_up_to_date"), \
             mock.patch.object(run_cli, "run_pipeline") as pipe_mock, \
             mock.patch.object(sys, "argv", ["run.py", "chart", "--name", "kpop_released_today", "--date", "2026-12-06"]):
            run_cli.main()
        self.assertEqual(pipe_mock.call_args.kwargs["target_date"], date(2026, 12, 6))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "kpop_released_today.csv"
            csv_path.write_text("rank,title,artist,url\n", encoding="utf-8")
            mp4_path = root / "slate.mp4"
            mp4_path.write_bytes(b"mp4-bytes")
            stderr_buf = io.StringIO()
            with mock.patch.object(
                sys, "argv",
                [
                    "run.py", "upload", str(mp4_path),
                    "--tracklist-csv", str(csv_path),
                    "--chart-name", "kpop_released_today",
                    "--date", "2026-12-06",
                    "--dry-run",
                ],
            ), contextlib.redirect_stderr(stderr_buf), self.assertRaises(SystemExit) as exit_info:
                run_cli.main()
            self.assertEqual(exit_info.exception.code, 1)
            self.assertIn("no active ranked rows", stderr_buf.getvalue())


class ReleasedTodayEdgeCasesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_pipeline_zero_releases_keep_prior_csv_and_video(self):
        charts_dir = self.root / "charts"
        clips_dir = self.root / "clips"
        charts_dir.mkdir()
        clips_dir.mkdir()
        csv_path = charts_dir / "kpop_released_today.csv"
        prior_csv = "rank,title,artist,url,release_date\n1,Yesterday Song,Artist,https://youtu.be/abcdefghijk,2026.12.05\n"
        csv_path.write_text(prior_csv, encoding="utf-8")
        prior_mp4 = clips_dir / "kpop_released_today" / "final_compilation.mp4"
        prior_mp4.parent.mkdir(parents=True)
        prior_mp4.write_bytes(b"prior-valid-mp4")

        with mock.patch.object(config, "CHARTS_DIR", charts_dir), \
             mock.patch.object(pipeline, "CLIPS_DIR", str(clips_dir)), \
             mock.patch.object(pipeline, "_select_backend", return_value=(lambda u: {}, lambda *a, **k: [])), \
             mock.patch.object(pipeline, "detect_render_backend", return_value=None), \
             mock.patch("charts.compute_chart", return_value=[]):
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.run_pipeline(chart_name="kpop_released_today", target_date="2026-12-06")

        self.assertEqual(csv_path.read_text(encoding="utf-8"), prior_csv)
        self.assertEqual(prior_mp4.read_bytes(), b"prior-valid-mp4")
        self.assertEqual(list(prior_mp4.parent.glob("*.tmp.mp4")), [])

    def test_target_date_only_verify_live_raises_on_lookup_failure(self):
        conn = make_db(keep_open=True)
        self.addCleanup(conn.really_close)
        add_channel(conn, "UC_k", genre="kpop", display_name="K-Pop Label")
        add_video(
            conn, "dec06real01", "UC_k", title="Real Release (Official MV)",
            published_at="2026-12-06T09:00:00Z", song_id=1,
        )
        add_snapshot(conn, "dec06real01", "2026-12-06", 200_000)
        conn.commit()

        bot_err = subprocess.CalledProcessError(
            1, ["yt-dlp"], stderr="ERROR: [youtube] dec06real01: Sign in to confirm you're not a bot",
        )
        with mock.patch.object(charts.db, "get_connection", return_value=conn), \
             mock.patch.object(charts.snapshot, "take_snapshot"), \
             mock.patch.object(config, "youtube_api_key", return_value=""), \
             mock.patch("shared.metadata.fetch_metadata", side_effect=bot_err):
            with self.assertRaisesRegex(RuntimeError, "Live verification"):
                charts.compute_chart("kpop_released_today", verify_live=True, target_date="2026-12-06")

    def test_target_date_only_verify_live_drops_a_premiere_that_has_not_aired(self):
        conn = make_db(keep_open=True)
        self.addCleanup(conn.really_close)
        add_channel(conn, "UC_k", genre="kpop", display_name="K-Pop Label")
        add_video(
            conn, "dec06prem01", "UC_k", title="Late Release (Official MV)",
            published_at="2026-12-06T09:00:00Z", song_id=1,
        )
        add_snapshot(conn, "dec06prem01", "2026-12-06", 200_000)
        conn.commit()

        premiere_err = subprocess.CalledProcessError(
            1, ["yt-dlp"], stderr="ERROR: [youtube] dec06prem01: Premieres in 3 hours",
        )
        with mock.patch.object(charts.db, "get_connection", return_value=conn), \
             mock.patch.object(charts.snapshot, "take_snapshot"), \
             mock.patch.object(config, "youtube_api_key", return_value=""), \
             mock.patch("shared.metadata.fetch_metadata", side_effect=premiere_err), \
             contextlib.redirect_stdout(io.StringIO()):
            entries = charts.compute_chart("kpop_released_today", verify_live=True, target_date="2026-12-06")
        self.assertEqual(entries, [])

    def test_target_date_only_verify_live_drops_upcoming_and_live_premieres_on_the_api_path(self):
        conn = make_db(keep_open=True)
        self.addCleanup(conn.really_close)
        add_channel(conn, "UC_k", genre="kpop", display_name="K-Pop Label")
        states = {"dec06upcom1": "upcoming", "dec06onair1": "live", "dec06aired1": "none"}
        for song_id, video_id in enumerate(states, start=1):
            add_video(
                conn, video_id, "UC_k", title=f"{video_id} (Official MV)",
                published_at="2026-12-06T09:00:00Z", song_id=song_id,
            )
            add_snapshot(conn, video_id, "2026-12-06", 100_000 * song_id)
        conn.commit()

        def _fetch(urls):
            return {
                url: {
                    "views": 1000, "contains_synthetic_media": False, "tags": [], "description": "",
                    "live_broadcast": states[url.rsplit("=", 1)[1]],
                }
                for url in urls
            }

        with mock.patch.object(charts.db, "get_connection", return_value=conn), \
             mock.patch.object(charts.snapshot, "take_snapshot"), \
             mock.patch("charts.youtube_api.batch_fetch_metadata", side_effect=_fetch), \
             contextlib.redirect_stdout(io.StringIO()):
            entries = charts.compute_chart("kpop_released_today", verify_live=True, target_date="2026-12-06")
        self.assertEqual([e["id"] for e in entries], ["dec06aired1"])

    def test_pipeline_offline_and_fallback_filter_stale_prior_date_csv(self):
        charts_dir = self.root / "charts"
        clips_dir = self.root / "clips"
        charts_dir.mkdir()
        clips_dir.mkdir()
        csv_path = charts_dir / "kpop_released_today.csv"
        csv_path.write_text(
            "rank,title,artist,url,peak,is_new_entry,start,end,years_on_chart,release_date,last_views,last_rank,views_baseline,views_baseline_at,title_cleaned\n"
            "1,Dec 5 Hit,Artist,https://www.youtube.com/watch?v=abcdefghijk,,false,00:01:00,00:01:15,1,2026.12.05,50000,,,,true\n",
            encoding="utf-8",
        )

        with mock.patch.object(config, "CHARTS_DIR", charts_dir), \
             mock.patch.object(pipeline, "CLIPS_DIR", str(clips_dir)), \
             mock.patch.object(pipeline, "_select_backend", return_value=(lambda u: {}, lambda *a, **k: [])), \
             mock.patch("charts.compute_chart", side_effect=RuntimeError("Live verification lookup failed")), \
             mock.patch.object(pipeline, "pre_fetch_all", side_effect=AssertionError("must not render stale Dec 5 rows")):
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.run_pipeline(chart_name="kpop_released_today", target_date="2026-12-06")

        with mock.patch.object(config, "CHARTS_DIR", charts_dir), \
             mock.patch.object(pipeline, "CLIPS_DIR", str(clips_dir)), \
             mock.patch.object(pipeline, "_select_backend", return_value=(lambda u: {}, lambda *a, **k: [])), \
             mock.patch.object(pipeline, "pre_fetch_all", side_effect=AssertionError("must not render stale Dec 5 rows")):
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.run_pipeline(chart_name="kpop_released_today", target_date="2026-12-06", offline=True)

    def test_youtube_upload_rejects_non_empty_unranked_csv_for_released_today_chart(self):
        csv_path = self.root / "kpop_released_today.csv"
        csv_path.write_text(
            "rank,title,artist,url\n"
            ",Offchart Song,Some Artist,https://www.youtube.com/watch?v=abcdefghijk\n",
            encoding="utf-8",
        )
        mp4_path = self.root / "video.mp4"
        mp4_path.write_bytes(b"mp4-bytes")

        with self.assertRaisesRegex(ValueError, "no active ranked rows"):
            youtube_upload.build_tracklist_lines(csv_path, chart_name="kpop_released_today")

        with self.assertRaisesRegex(ValueError, "no active ranked rows"):
            youtube_upload.upload_video(
                mp4_path,
                tracklist_csv=csv_path,
                chart_name="kpop_released_today",
                target_date="2026-12-06",
                dry_run=True,
            )

    def test_unsnapshotted_target_day_release_raises_when_snapshot_lookup_fails(self):
        conn = make_db(keep_open=True)
        self.addCleanup(conn.really_close)
        add_channel(conn, "UC_k", genre="kpop", display_name="K-Pop Label")
        add_video(
            conn, "dec06nosnap", "UC_k", title="Fresh Unsnapshotted (Official MV)",
            published_at="2026-12-06T09:00:00Z", song_id=1,
        )
        conn.commit()

        bot_err = subprocess.CalledProcessError(
            1, ["yt-dlp"], stderr="ERROR: [youtube] dec06nosnap: Sign in to confirm you're not a bot",
        )
        with mock.patch.object(charts.db, "get_connection", return_value=conn), \
             mock.patch.object(charts.snapshot.db, "get_connection", return_value=conn), \
             mock.patch.object(config, "youtube_api_key", return_value=""), \
             mock.patch("shared.metadata.fetch_metadata", side_effect=bot_err):
            with self.assertRaisesRegex(RuntimeError, "Live verification"):
                charts.compute_chart("kpop_released_today", verify_live=True, target_date="2026-12-06")

    def test_upload_rejects_zero_byte_and_headerless_csv_for_released_today_chart(self):
        mp4_path = self.root / "video.mp4"
        mp4_path.write_bytes(b"mp4-bytes")

        for name, content in (("zero.csv", ""), ("no_rank_header.csv", "title,artist,url\n")):
            csv_path = self.root / name
            csv_path.write_text(content, encoding="utf-8")
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "no active ranked rows"):
                    youtube_upload.build_tracklist_lines(csv_path, chart_name="kpop_released_today")
                with self.assertRaisesRegex(ValueError, "no active ranked rows"):
                    youtube_upload.upload_video(
                        mp4_path,
                        tracklist_csv=csv_path,
                        chart_name="kpop_released_today",
                        target_date="2026-12-06",
                        dry_run=True,
                    )

    def test_pipeline_offline_empty_and_inactive_csv_skip_render_cleanly(self):
        charts_dir = self.root / "charts"
        clips_dir = self.root / "clips"
        charts_dir.mkdir()
        clips_dir.mkdir()

        csv_path = charts_dir / "kpop_released_today.csv"
        csv_path.write_text("rank,title,artist,url,release_date\n", encoding="utf-8")

        for call_kwargs in (
            {"chart_name": "kpop_released_today", "target_date": "2026-12-06", "offline": True},
            {"chart_name": "kpop_released_today", "target_date": "2026-12-07", "offline": True},
            {"csv_file": str(csv_path), "offline": True},
        ):
            with self.subTest(call_kwargs=call_kwargs):
                with mock.patch.object(config, "CHARTS_DIR", charts_dir), \
                     mock.patch.object(pipeline, "CLIPS_DIR", str(clips_dir)), \
                     mock.patch.object(pipeline, "_select_backend", return_value=(lambda u: {}, lambda *a, **k: [])), \
                     mock.patch.object(pipeline, "detect_render_backend", return_value=None), \
                     mock.patch.object(pipeline, "pre_fetch_all", side_effect=AssertionError("must not pre-fetch empty chart")):
                    with contextlib.redirect_stdout(io.StringIO()):
                        pipeline.run_pipeline(**call_kwargs)
                self.assertEqual(list(clips_dir.rglob("*.mp4")), [])

        csv_path.write_text(
            "rank,title,artist,url,peak,is_new_entry,start,end,years_on_chart,release_date,last_views,last_rank,views_baseline,views_baseline_at,title_cleaned\n"
            ",Offchart Song,Artist,https://www.youtube.com/watch?v=abcdefghijk,,false,00:01:00,00:01:15,1,2026.12.06,50000,,,,true\n",
            encoding="utf-8",
        )
        with mock.patch.object(config, "CHARTS_DIR", charts_dir), \
             mock.patch.object(pipeline, "CLIPS_DIR", str(clips_dir)), \
             mock.patch.object(pipeline, "_select_backend", return_value=(lambda u: {}, lambda *a, **k: [])), \
             mock.patch.object(pipeline, "pre_fetch_all", side_effect=AssertionError("must not pre-fetch inactive-only CSV")):
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.run_pipeline(csv_file=str(csv_path), offline=True)
        self.assertEqual(list(clips_dir.rglob("*.mp4")), [])


if __name__ == "__main__":
    unittest.main()
