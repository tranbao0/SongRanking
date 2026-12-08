"""End-to-end chart order and unranked behavior through run_pipeline."""

import contextlib
import csv
import io
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

from .context import make_db, add_channel, add_video, add_snapshot

import charts
from registry import db
from render import pipeline
from shared import config


class ChartPipelineOrderTest(unittest.TestCase):
    def setUp(self):
        self.conn = make_db(keep_open=True)
        self.addCleanup(self.conn.really_close)
        self.today = date.today()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

        self.charts_dir = Path(self.tmp.name) / "charts"
        self.clips_dir = Path(self.tmp.name) / "clips"

        add_channel(self.conn, "UC_a", genre="kpop", display_name="Artist A")

    def _snapshot(self, video_id, days_ago, views):
        add_snapshot(self.conn, video_id, (self.today - timedelta(days=days_ago)).isoformat(), views)

    def _published(self, days_ago):
        return (self.today - timedelta(days=days_ago)).isoformat() + "T00:00:00Z"

    def _run_chart(self, definition, compute_side_effect=None):
        encoded = []
        concatenated = []

        def fake_download(rank, url, start, end, min_height=None):
            return f"raw_{rank}.mp4"

        def fake_encode(style, raw_clip, **kwargs):
            encoded.append(kwargs)
            return f"seg_{kwargs['rank']}_{kwargs['title']}.mp4"

        def fake_concat(pieces, **kwargs):
            concatenated.extend(p.video_path for p in pieces)

        patches = [
            mock.patch.object(db, "get_connection", return_value=self.conn),
            mock.patch.object(charts, "_load_definition", return_value=definition),
            mock.patch.object(charts, "load_definition", return_value=definition),
            mock.patch.object(charts.snapshot, "take_snapshot"),
            mock.patch.object(
                charts.youtube_api,
                "batch_fetch_metadata",
                side_effect=lambda urls: {u: {"views": 0} for u in urls},
            ),
            mock.patch.object(config, "CHARTS_DIR", self.charts_dir),
            mock.patch.object(pipeline, "CLIPS_DIR", str(self.clips_dir)),
            mock.patch.object(pipeline, "_select_backend", return_value=(lambda urls: {}, lambda *a, **k: [])),
            mock.patch.object(pipeline, "load_style", return_value={"transition": {"duration": 0.0}}),
            mock.patch.object(pipeline, "detect_render_backend", return_value=None),
            mock.patch.object(pipeline, "cached_clip", return_value=None),
            mock.patch.object(pipeline, "pick_clip", return_value=(60.0, 75.0)),
            mock.patch.object(pipeline, "download_song", side_effect=fake_download),
            mock.patch.object(pipeline, "encode_song", side_effect=fake_encode),
            mock.patch.object(pipeline, "encode_transition", return_value="trans.mp4"),
            mock.patch.object(pipeline, "concatenate_clips", side_effect=fake_concat),
            mock.patch("render.thumbnail.generate_chart_thumbnail"),
            mock.patch("shared.title_cleaner.clean_titles", side_effect=lambda songs: songs),
        ]
        if compute_side_effect is not None:
            patches.append(mock.patch.object(charts, "compute_chart", side_effect=compute_side_effect))

        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            badges_spy = stack.enter_context(
                mock.patch.object(pipeline, "determine_badges", wraps=pipeline.determine_badges)
            )
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.run_pipeline(
                    chart_name=definition["name"],
                    download_workers=1,
                    encode_workers=1,
                )

        csv_path = self.charts_dir / f"{definition['name']}.csv"
        rows = []
        if csv_path.exists():
            with open(csv_path, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
        return encoded, concatenated, rows, badges_spy

    def test_newest_chart_keeps_release_date_order_over_views(self):
        add_video(self.conn, "older", "UC_a", title="Older Hit",
                  published_at=self._published(10), song_id=1)
        add_video(self.conn, "newer", "UC_a", title="Newer Release",
                  published_at=self._published(1), song_id=2)
        self._snapshot("older", 0, 5_000_000)
        self._snapshot("newer", 0, 20_000)
        self.conn.commit()

        definition = {
            "name": "test_newest",
            "genre": "kpop",
            "metric": "newest",
            "window_days": None,
            "limit": 10,
            "ranked": True,
        }
        encoded, concatenated, rows, badges_spy = self._run_chart(definition)

        by_title = {e["title"]: e for e in encoded}
        self.assertEqual(by_title["Newer Release"]["rank"], "1")
        self.assertEqual(by_title["Older Hit"]["rank"], "2")
        self.assertEqual(concatenated, ["seg_2_Older Hit.mp4", "seg_1_Newer Release.mp4"])
        self.assertEqual([(r["rank"], r["title"]) for r in rows],
                         [("1", "Newer Release"), ("2", "Older Hit")])
        badges_spy.assert_called_once()

    def test_gained_chart_keeps_gained_order_over_cumulative_views(self):
        add_video(self.conn, "steady", "UC_a", title="Steady Giant", song_id=1)
        add_video(self.conn, "surging", "UC_a", title="Surging New", song_id=2)
        self._snapshot("steady", 10, 10_000_000)
        self._snapshot("steady", 0, 10_000_500)
        self._snapshot("surging", 10, 10_000)
        self._snapshot("surging", 0, 500_000)
        self.conn.commit()

        definition = {
            "name": "test_gained",
            "genre": "kpop",
            "metric": "gained",
            "window_days": 7,
            "limit": 10,
            "ranked": True,
        }
        encoded, concatenated, rows, badges_spy = self._run_chart(definition)

        by_title = {e["title"]: e for e in encoded}
        self.assertEqual(by_title["Surging New"]["rank"], "1")
        self.assertEqual(by_title["Steady Giant"]["rank"], "2")
        self.assertEqual(concatenated, ["seg_2_Steady Giant.mp4", "seg_1_Surging New.mp4"])
        self.assertEqual([(r["rank"], r["title"]) for r in rows],
                         [("1", "Surging New"), ("2", "Steady Giant")])
        badges_spy.assert_called_once()

    def test_cumulative_chart_is_unchanged(self):
        add_video(self.conn, "low", "UC_a", title="Low", song_id=1)
        add_video(self.conn, "high", "UC_a", title="High", song_id=2)
        self._snapshot("low", 0, 100)
        self._snapshot("high", 0, 9_000)
        self.conn.commit()

        definition = {
            "name": "test_cumulative",
            "genre": "kpop",
            "metric": "cumulative",
            "window_days": None,
            "limit": 10,
            "ranked": True,
        }
        encoded, concatenated, rows, badges_spy = self._run_chart(definition)

        by_title = {e["title"]: e for e in encoded}
        self.assertEqual(by_title["High"]["rank"], "1")
        self.assertEqual(by_title["Low"]["rank"], "2")
        self.assertIs(by_title["High"]["ranked"], True)
        self.assertEqual(concatenated, ["seg_2_Low.mp4", "seg_1_High.mp4"])
        self.assertEqual([(r["rank"], r["title"]) for r in rows], [("1", "High"), ("2", "Low")])
        badges_spy.assert_called_once()

    def test_unranked_chart_skips_determine_badges_and_keeps_order(self):
        add_video(self.conn, "older", "UC_a", title="Older Hit",
                  published_at=self._published(10), song_id=1)
        add_video(self.conn, "newer", "UC_a", title="Newer Release",
                  published_at=self._published(1), song_id=2)
        self._snapshot("older", 0, 5_000_000)
        self._snapshot("newer", 0, 20_000)
        self.conn.commit()

        definition = {
            "name": "test_unranked",
            "genre": "kpop",
            "metric": "newest",
            "window_days": None,
            "published_within_days": 14,
            "limit": 10,
            "ranked": False,
        }
        encoded, concatenated, rows, badges_spy = self._run_chart(definition)

        badges_spy.assert_not_called()
        by_title = {e["title"]: e for e in encoded}
        self.assertEqual(by_title["Newer Release"]["rank"], "1")
        self.assertEqual(by_title["Older Hit"]["rank"], "2")
        self.assertEqual(by_title["Newer Release"]["entry_type"], "")
        self.assertEqual(by_title["Newer Release"]["rank_change"], "")
        self.assertEqual(by_title["Newer Release"]["peak"], "")
        self.assertIs(by_title["Newer Release"]["ranked"], False)
        self.assertIs(by_title["Older Hit"]["ranked"], False)
        self.assertEqual(concatenated, ["seg_2_Older Hit.mp4", "seg_1_Newer Release.mp4"])
        self.assertEqual([r["last_rank"] for r in rows], ["", ""])
        self.assertEqual([r["peak"] for r in rows], ["", ""])

    def test_chart_offline_fallback_keeps_saved_order_and_drops_offchart_rows(self):
        add_video(self.conn, "dropped", "UC_a", title="Dropped Giant",
                  published_at=self._published(12), song_id=1)
        add_video(self.conn, "older", "UC_a", title="Older Hit",
                  published_at=self._published(8), song_id=2)
        add_video(self.conn, "newer", "UC_a", title="Newer Release",
                  published_at=self._published(1), song_id=3)
        self._snapshot("dropped", 0, 9_000_000)
        self._snapshot("older", 0, 5_000_000)
        self._snapshot("newer", 0, 20_000)
        self.conn.commit()

        definition = {
            "name": "test_fallback",
            "genre": "kpop",
            "metric": "newest",
            "window_days": None,
            "limit": 2,
            "ranked": True,
        }
        # First run seeds the CSV with Dropped Giant (limit 3)
        self._run_chart({**definition, "limit": 3})
        # Second run drops Dropped Giant (limit 2)
        self._run_chart(definition)
        # Third run simulates compute_chart failing and falling back to cached CSV
        encoded, concatenated, _, _ = self._run_chart(
            definition,
            compute_side_effect=RuntimeError("API quota exhausted"),
        )

        self.assertEqual([e["title"] for e in encoded], ["Older Hit", "Newer Release"])
        self.assertEqual(concatenated, ["seg_2_Older Hit.mp4", "seg_1_Newer Release.mp4"])

    def test_gained_chart_second_run_tracks_movement_and_peak_in_gained_order(self):
        add_video(self.conn, "steady", "UC_a", title="Steady Giant", song_id=1)
        add_video(self.conn, "rising", "UC_a", title="Rising Song", song_id=2)
        self._snapshot("steady", 10, 10_000_000)
        self._snapshot("steady", 0, 10_500_000)   # +500k
        self._snapshot("rising", 10, 10_000)
        self._snapshot("rising", 0, 110_000)      # +100k
        self.conn.commit()

        definition = {
            "name": "test_gained_runs",
            "genre": "kpop",
            "metric": "gained",
            "window_days": 7,
            "limit": 10,
            "ranked": True,
        }
        # Run 1: Steady Giant (#1, +500k), Rising Song (#2, +100k)
        self._run_chart(definition)

        # Rising Song surges past Steady Giant in gained views while still far lower in cumulative views
        self.conn.execute(
            "UPDATE view_snapshots SET views = 1000000 WHERE video_id = 'rising' AND snapshot_date = ?",
            (self.today.isoformat(),),
        )
        self.conn.commit()

        encoded, _, rows, _ = self._run_chart(definition)
        by_title = {e["title"]: e for e in encoded}
        self.assertEqual(by_title["Rising Song"]["rank"], "1")
        self.assertEqual(by_title["Rising Song"]["rank_change"], "↑1")
        self.assertEqual(by_title["Rising Song"]["peak"], "1")
        self.assertEqual(by_title["Rising Song"]["entry_type"], "highest_jump")
        self.assertEqual(by_title["Steady Giant"]["rank"], "2")
        self.assertEqual(by_title["Steady Giant"]["rank_change"], "↓1")
        self.assertEqual(by_title["Steady Giant"]["peak"], "1")
        self.assertEqual([(r["rank"], r["last_rank"], r["peak"], r["title"]) for r in rows],
                         [("1", "1", "1", "Rising Song"), ("2", "2", "1", "Steady Giant")])

    def _run_csv(self, csv_path, definition=None, offline=True):
        encoded = []
        concatenated = []

        def fake_download(rank, url, start, end, min_height=None):
            return f"raw_{rank}.mp4"

        def fake_encode(style, raw_clip, **kwargs):
            encoded.append(kwargs)
            return f"seg_{kwargs['rank']}_{kwargs['title']}.mp4"

        def fake_concat(pieces, **kwargs):
            concatenated.extend(p.video_path for p in pieces)

        patches = [
            mock.patch.object(config, "CHARTS_DIR", self.charts_dir),
            mock.patch.object(pipeline, "CLIPS_DIR", str(self.clips_dir)),
            mock.patch.object(pipeline, "_select_backend", return_value=(lambda urls: {}, lambda *a, **k: [])),
            mock.patch.object(pipeline, "load_style", return_value={"transition": {"duration": 0.0}}),
            mock.patch.object(pipeline, "detect_render_backend", return_value=None),
            mock.patch.object(pipeline, "cached_clip", return_value=None),
            mock.patch.object(pipeline, "pick_clip", return_value=(60.0, 75.0)),
            mock.patch.object(pipeline, "download_song", side_effect=fake_download),
            mock.patch.object(pipeline, "encode_song", side_effect=fake_encode),
            mock.patch.object(pipeline, "encode_transition", return_value="trans.mp4"),
            mock.patch.object(pipeline, "concatenate_clips", side_effect=fake_concat),
            mock.patch("render.thumbnail.generate_chart_thumbnail"),
        ]
        if definition is not None:
            patches.append(mock.patch.object(charts, "load_definition", return_value=definition))

        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            badges_spy = stack.enter_context(
                mock.patch.object(pipeline, "determine_badges", wraps=pipeline.determine_badges)
            )
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.run_pipeline(
                    csv_file=str(csv_path),
                    offline=offline,
                    download_workers=1,
                    encode_workers=1,
                )

        with open(csv_path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        return encoded, concatenated, rows, badges_spy

    def test_csv_mode_on_unranked_chart_state_file_matches_chart_offline_fallback(self):
        add_video(self.conn, "dropped", "UC_a", title="Dropped Giant",
                  published_at=self._published(12), song_id=1)
        add_video(self.conn, "older", "UC_a", title="Older Hit",
                  published_at=self._published(8), song_id=2)
        add_video(self.conn, "newer", "UC_a", title="Newer Release",
                  published_at=self._published(1), song_id=3)
        self._snapshot("dropped", 0, 9_000_000)
        self._snapshot("older", 0, 5_000_000)
        self._snapshot("newer", 0, 20_000)
        self.conn.commit()

        definition = {
            "name": "test_unranked_csv",
            "genre": "kpop",
            "metric": "newest",
            "window_days": None,
            "published_within_days": 14,
            "limit": 2,
            "ranked": False,
        }
        # Seed CSV with 3 songs, then drop Dropped Giant so it remains as an off-chart history row.
        self._run_chart({**definition, "limit": 3})
        _, _, before_rows, _ = self._run_chart(definition)

        csv_path = self.charts_dir / f"{definition['name']}.csv"
        encoded, concatenated, after_rows, badges_spy = self._run_csv(csv_path, definition=definition)

        badges_spy.assert_not_called()
        by_title = {e["title"]: e for e in encoded}
        self.assertEqual(set(by_title), {"Newer Release", "Older Hit"})
        self.assertEqual(by_title["Newer Release"]["rank"], "1")
        self.assertEqual(by_title["Older Hit"]["rank"], "2")
        for title in ("Newer Release", "Older Hit"):
            self.assertEqual(by_title[title]["entry_type"], "")
            self.assertEqual(by_title[title]["rank_change"], "")
            self.assertEqual(by_title[title]["peak"], "")
        self.assertEqual(concatenated, ["seg_2_Older Hit.mp4", "seg_1_Newer Release.mp4"])
        self.assertEqual(
            [(r["title"], r["rank"], r["last_rank"], r["peak"]) for r in after_rows],
            [(r["title"], r["rank"], r["last_rank"], r["peak"]) for r in before_rows],
        )

    def test_csv_mode_on_gained_chart_state_file_keeps_gained_order(self):
        add_video(self.conn, "steady", "UC_a", title="Steady Giant", song_id=1)
        add_video(self.conn, "surging", "UC_a", title="Surging New", song_id=2)
        self._snapshot("steady", 10, 10_000_000)
        self._snapshot("steady", 0, 10_000_500)
        self._snapshot("surging", 10, 10_000)
        self._snapshot("surging", 0, 500_000)
        self.conn.commit()

        definition = {
            "name": "test_gained_csv",
            "genre": "kpop",
            "metric": "gained",
            "window_days": 7,
            "limit": 10,
            "ranked": True,
        }
        self._run_chart(definition)

        csv_path = self.charts_dir / f"{definition['name']}.csv"
        encoded, concatenated, rows, badges_spy = self._run_csv(csv_path, definition=definition)

        badges_spy.assert_called_once()
        by_title = {e["title"]: e for e in encoded}
        self.assertEqual(by_title["Surging New"]["rank"], "1")
        self.assertEqual(by_title["Steady Giant"]["rank"], "2")
        self.assertEqual(concatenated, ["seg_2_Steady Giant.mp4", "seg_1_Surging New.mp4"])
        self.assertEqual([(r["rank"], r["title"]) for r in rows],
                         [("1", "Surging New"), ("2", "Steady Giant")])

    def test_plain_songs_csv_mode_still_sorts_by_views_and_ranks(self):
        plain_csv = Path(self.tmp.name) / "songs.csv"
        with open(plain_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "rank", "title", "artist", "url", "peak", "is_new_entry",
                "start", "end", "years_on_chart", "release_date",
                "last_views", "last_rank", "views_baseline", "views_baseline_at",
            ])
            writer.writeheader()
            writer.writerow({
                "rank": "1", "title": "Low", "artist": "Artist A",
                "url": "https://www.youtube.com/watch?v=low",
                "peak": "", "is_new_entry": "false",
                "start": "00:01:00", "end": "00:01:15",
                "years_on_chart": "1", "release_date": "2026.12.01",
                "last_views": "20000", "last_rank": "",
                "views_baseline": "", "views_baseline_at": "",
            })
            writer.writerow({
                "rank": "2", "title": "High", "artist": "Artist A",
                "url": "https://www.youtube.com/watch?v=high",
                "peak": "", "is_new_entry": "false",
                "start": "00:01:00", "end": "00:01:15",
                "years_on_chart": "1", "release_date": "2026.11.01",
                "last_views": "5000000", "last_rank": "",
                "views_baseline": "", "views_baseline_at": "",
            })

        encoded, concatenated, rows, badges_spy = self._run_csv(plain_csv)

        badges_spy.assert_called_once()
        by_title = {e["title"]: e for e in encoded}
        self.assertEqual(by_title["High"]["rank"], "1")
        self.assertEqual(by_title["Low"]["rank"], "2")
        self.assertIs(by_title["High"]["ranked"], True)
        self.assertEqual(concatenated, ["seg_2_Low.mp4", "seg_1_High.mp4"])
        self.assertEqual([(r["rank"], r["last_rank"], r["peak"], r["title"]) for r in rows],
                         [("1", "1", "1", "High"), ("2", "2", "2", "Low")])


if __name__ == "__main__":
    unittest.main()
