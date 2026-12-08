"""Prevent debut rank-movement loss and scoreboard collapse on ranked charts."""

import contextlib
import csv
import io
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

from .context import add_channel, add_snapshot, add_video

import charts
from registry import db
from render import chart_state, overlay, pipeline
from shared import config


def _run_chart_pipeline(charts_dir, clips_dir, definition):
    encoded = []

    def fake_download(rank, url, start, end, min_height=None):
        return f"raw_{rank}.mp4"

    def fake_encode(style, raw_clip, **kwargs):
        encoded.append(dict(kwargs))
        return f"seg_{kwargs['rank']}_{kwargs['title']}.mp4"

    patches = [
        mock.patch.object(charts, "_load_definition", return_value=definition),
        mock.patch.object(charts, "load_definition", return_value=definition),
        mock.patch.object(charts.snapshot, "take_snapshot"),
        mock.patch.object(
            charts.youtube_api,
            "batch_fetch_metadata",
            side_effect=lambda urls: {u: {"views": 0} for u in urls},
        ),
        mock.patch.object(config, "CHARTS_DIR", charts_dir),
        mock.patch.object(pipeline, "CLIPS_DIR", str(clips_dir)),
        mock.patch.object(pipeline, "_select_backend", return_value=(lambda urls: {}, lambda *a, **k: [])),
        mock.patch.object(pipeline, "load_style", return_value={"transition": {"duration": 0.0}}),
        mock.patch.object(pipeline, "detect_render_backend", return_value=None),
        mock.patch.object(pipeline, "cached_clip", return_value=None),
        mock.patch.object(pipeline, "pick_clip", return_value=(60.0, 75.0)),
        mock.patch.object(pipeline, "download_song", side_effect=fake_download),
        mock.patch.object(pipeline, "encode_song", side_effect=fake_encode),
        mock.patch.object(pipeline, "encode_transition", return_value="trans.mp4"),
        mock.patch.object(pipeline, "concatenate_clips"),
        mock.patch("render.thumbnail.generate_chart_thumbnail"),
        mock.patch("shared.title_cleaner.clean_titles", side_effect=lambda songs: songs),
    ]

    with contextlib.ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        with contextlib.redirect_stdout(io.StringIO()):
            pipeline.run_pipeline(
                chart_name=definition["name"],
                download_workers=1,
                encode_workers=1,
            )

    csv_path = charts_dir / f"{definition['name']}.csv"
    rows = []
    if csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    return encoded, rows


def _expected_scoreboard_dividers(style):
    tmp = Image.new("RGBA", (style["canvas"]["width"], 300), (0, 0, 0, 0))
    draw = ImageDraw.Draw(tmp)
    max_rank_w, move_col_w = overlay._fixed_rank_panel_metrics(
        draw, style["font_bold"], style["rank"], style["rank_change"], style["divider"],
    )
    spine_w = style["bar"].get("spine_width", 0)
    d_w = int(style["divider"]["width"])
    rank_col_x0 = spine_w + 28
    div1_x = int(round(rank_col_x0 + max_rank_w + 28))
    move_col_x0 = div1_x + d_w + 20
    div2_x = int(round(move_col_x0 + move_col_w + 20))
    return div1_x, div2_x, d_w


class RankedScoreboardGridPreservationTest(unittest.TestCase):
    def setUp(self):
        self.style = overlay.load_style(config.TEMPLATES_DIR / "style.json")

    def test_overlay_keeps_full_scoreboard_grid_and_inner_divider_when_rank_change_empty(self):
        with_mark = overlay._build_bar_layers(
            self.style,
            rank=2,
            title="How You Like That",
            artist="BLACKPINK",
            peak=2,
            release_date="2020.06.26",
            months_on_chart=78,
            views=3_489_804_943,
            views_gained=12_500_000,
            rank_change="↑2",
            ranked=True,
            view_sources=[("MV", 65), ("DANCE", 35)],
        )
        without_mark = overlay._build_bar_layers(
            self.style,
            rank=2,
            title="How You Like That",
            artist="BLACKPINK",
            peak=2,
            release_date="2020.06.26",
            months_on_chart=78,
            views=3_489_804_943,
            views_gained=12_500_000,
            rank_change="",
            ranked=True,
            view_sources=[("MV", 65), ("DANCE", 35)],
        )

        # Backdrop and rank panel width stay pixel-identical with zero layout shift.
        self.assertTrue(
            np.array_equal(np.array(with_mark["base_plane"]), np.array(without_mark["base_plane"])),
            "Ranked bar base_plane shifted when rank_change was empty",
        )

        div1_x, div2_x, d_w = _expected_scoreboard_dividers(self.style)
        content_alpha = np.array(without_mark["content_plane"])[:, :, 3]
        bar_top = without_mark["bar_top_l"]
        bar_bot = without_mark["bar_bottom_l"]
        center_y = int(round((bar_top + bar_bot) / 2.0))

        # Short 100px inner divider (div1_x) is present around rank center and absent near bar edges.
        inner_mid = content_alpha[center_y - 45 : center_y + 45, div1_x : div1_x + d_w]
        inner_edge = content_alpha[bar_top + 26 : bar_top + 45, div1_x : div1_x + d_w]
        self.assertGreater(int(inner_mid.min()), 0, "Inner 100px scoreboard divider missing when rank_change is empty")
        self.assertEqual(int(inner_edge.max()), 0, "Inner divider extended past its 100px height")

        # Full-height outer divider (div2_x) is present across the bar height.
        outer_span = content_alpha[bar_top + 26 : bar_bot - 26, div2_x : div2_x + d_w]
        self.assertGreater(int(outer_span.min()), 0, "Outer scoreboard divider missing when rank_change is empty")

        # Content to the right of div2_x does not shift horizontally.
        right_with = np.array(with_mark["content_plane"])[:, div2_x:]
        right_without = np.array(without_mark["content_plane"])[:, div2_x:]
        self.assertTrue(
            np.array_equal(right_with, right_without),
            "Right-side info rows shifted when rank_change was empty",
        )


class SnapshotBaselineSeedingTest(unittest.TestCase):
    def setUp(self):
        self.today = date.today()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = Path(self.tmp.name) / "registry.db"
        self.enterContext(mock.patch.object(db, "LOCAL_WORKING_DB_PATH", self.db_path))
        self.conn = db.get_connection()
        self.addCleanup(self.conn.close)
        self.charts_dir = Path(self.tmp.name) / "charts"
        self.clips_dir = Path(self.tmp.name) / "clips"
        add_channel(self.conn, "UC_a", genre="kpop", display_name="Artist A")

    def _snap(self, video_id, days_ago, views):
        add_snapshot(self.conn, video_id, (self.today - timedelta(days=days_ago)).isoformat(), views)

    def _pub(self, days_ago):
        return (self.today - timedelta(days=days_ago)).isoformat() + "T00:00:00Z"

    def test_cumulative_chart_without_csv_seeds_from_closest_views_delta_days_snapshot(self):
        add_video(self.conn, "v_a", "UC_a", title="Song A", published_at=self._pub(200), song_id=1)
        add_video(self.conn, "v_b", "UC_a", title="Song B", published_at=self._pub(200), song_id=2)
        add_video(self.conn, "v_drop", "UC_a", title="Dropped Song", published_at=self._pub(200), song_id=3)
        add_video(self.conn, "v_new", "UC_a", title="Fresh Hit", published_at=self._pub(2), song_id=4)

        # Target views_delta_days=30 should pick day -32 over day -5.
        self._snap("v_a", 32, 1_000_000)
        self._snap("v_b", 32, 900_000)
        self._snap("v_drop", 32, 500_000)

        self._snap("v_a", 5, 1_050_000)
        self._snap("v_b", 5, 1_200_000)
        self._snap("v_drop", 5, 510_000)

        self._snap("v_a", 0, 1_100_000)
        self._snap("v_b", 0, 1_500_000)
        self._snap("v_drop", 0, 520_000)
        self._snap("v_new", 0, 700_000)
        self.conn.commit()

        definition = {
            "name": "test_alltime",
            "genre": "kpop",
            "metric": "cumulative",
            "window_days": None,
            "views_delta_days": 30,
            "limit": 3,
            "ranked": True,
        }
        encoded, _ = _run_chart_pipeline(self.charts_dir, self.clips_dir, definition)
        by_title = {e["title"]: e for e in encoded}

        self.assertEqual(by_title["Song B"]["rank"], "1")
        self.assertEqual(by_title["Song B"]["rank_change"], "↑1")
        self.assertEqual(by_title["Song B"]["views_gained"], 600_000)
        self.assertEqual(by_title["Song B"]["entry_type"], "highest_jump")
        self.assertEqual(by_title["Song B"]["peak"], "1")

        self.assertEqual(by_title["Song A"]["rank"], "2")
        self.assertEqual(by_title["Song A"]["rank_change"], "↓1")
        self.assertEqual(by_title["Song A"]["views_gained"], 100_000)
        self.assertEqual(by_title["Song A"]["entry_type"], "highest_increase")
        self.assertEqual(by_title["Song A"]["peak"], "2")

        self.assertEqual(by_title["Fresh Hit"]["rank"], "3")
        self.assertEqual(by_title["Fresh Hit"]["rank_change"], "")
        self.assertIsNone(by_title["Fresh Hit"]["views_gained"])
        self.assertEqual(by_title["Fresh Hit"]["entry_type"], "new_entry")

    def test_chart_without_delta_window_seeds_nearest_earlier_snapshot_and_respects_membership(self):
        add_video(self.conn, "v_old_giant", "UC_a", title="Old Catalog", published_at=self._pub(500), song_id=1)
        add_video(self.conn, "v_r1", "UC_a", title="Recent One", published_at=self._pub(40), song_id=2)
        add_video(self.conn, "v_r2", "UC_a", title="Recent Two", published_at=self._pub(40), song_id=3)

        self._snap("v_old_giant", 20, 99_000_000)
        self._snap("v_r1", 20, 100_000)
        self._snap("v_r2", 20, 200_000)

        self._snap("v_old_giant", 2, 99_500_000)
        self._snap("v_r1", 2, 300_000)
        self._snap("v_r2", 2, 400_000)

        self._snap("v_old_giant", 0, 99_900_000)
        self._snap("v_r1", 0, 550_000)
        self._snap("v_r2", 0, 450_000)
        self.conn.commit()

        definition = {
            "name": "test_top_year",
            "genre": "kpop",
            "metric": "cumulative",
            "window_days": None,
            "published_within_days": 365,
            "limit": 10,
            "ranked": True,
        }
        encoded, _ = _run_chart_pipeline(self.charts_dir, self.clips_dir, definition)
        by_title = {e["title"]: e for e in encoded}

        # Uses day -2 (nearest earlier date), and Old Catalog is excluded from prior ranks.
        self.assertEqual(set(by_title), {"Recent One", "Recent Two"})
        self.assertEqual(by_title["Recent One"]["rank"], "1")
        self.assertEqual(by_title["Recent One"]["rank_change"], "↑1")
        self.assertEqual(by_title["Recent One"]["views_gained"], 250_000)
        self.assertEqual(by_title["Recent Two"]["rank"], "2")
        self.assertEqual(by_title["Recent Two"]["rank_change"], "↓1")
        self.assertEqual(by_title["Recent Two"]["views_gained"], 50_000)

    def test_gained_chart_without_csv_seeds_from_window_days_prior_snapshot(self):
        add_video(self.conn, "v_a", "UC_a", title="Steady Hit", published_at=self._pub(100), song_id=1)
        add_video(self.conn, "v_b", "UC_a", title="Surging Hit", published_at=self._pub(100), song_id=2)

        # Day -14 -> day -7: Steady gained +500k (#1), Surging gained +100k (#2).
        self._snap("v_a", 14, 10_000_000)
        self._snap("v_b", 14, 1_000_000)
        self._snap("v_a", 7, 10_500_000)
        self._snap("v_b", 7, 1_100_000)

        # Day -7 -> today: Surging gained +900k (#1), Steady gained +200k (#2).
        self._snap("v_a", 0, 10_700_000)
        self._snap("v_b", 0, 2_000_000)
        self.conn.commit()

        definition = {
            "name": "test_weekly_gainers",
            "genre": "kpop",
            "metric": "gained",
            "window_days": 7,
            "limit": 10,
            "ranked": True,
        }
        encoded, _ = _run_chart_pipeline(self.charts_dir, self.clips_dir, definition)
        by_title = {e["title"]: e for e in encoded}

        self.assertEqual(by_title["Surging Hit"]["rank"], "1")
        self.assertEqual(by_title["Surging Hit"]["rank_change"], "↑1")
        self.assertEqual(by_title["Surging Hit"]["views_gained"], 900_000)
        self.assertEqual(by_title["Surging Hit"]["entry_type"], "highest_jump")
        self.assertEqual(by_title["Steady Hit"]["rank"], "2")
        self.assertEqual(by_title["Steady Hit"]["rank_change"], "↓1")
        self.assertEqual(by_title["Steady Hit"]["views_gained"], 200_000)

    def test_existing_csv_baseline_wins_over_view_snapshots(self):
        add_video(self.conn, "v_a", "UC_a", title="Song A", published_at=self._pub(200), song_id=1)
        add_video(self.conn, "v_b", "UC_a", title="Song B", published_at=self._pub(200), song_id=2)

        self._snap("v_a", 30, 1_000_000)
        self._snap("v_b", 30, 900_000)
        self._snap("v_a", 0, 1_200_000)
        self._snap("v_b", 0, 1_500_000)
        self.conn.commit()

        self.charts_dir.mkdir(parents=True, exist_ok=True)
        csv_path = self.charts_dir / "test_existing.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=chart_state.FIELDNAMES)
            writer.writeheader()
            writer.writerow({
                "rank": "5",
                "title": "Song B",
                "artist": "Artist A",
                "url": "https://www.youtube.com/watch?v=v_b",
                "peak": "5",
                "is_new_entry": "false",
                "start": "00:01:00",
                "end": "00:01:15",
                "years_on_chart": "1",
                "release_date": "2026.01.01",
                "last_views": "1400000",
                "last_rank": "5",
                "views_baseline": "",
                "views_baseline_at": "",
            })
            writer.writerow({
                "rank": "2",
                "title": "Song A",
                "artist": "Artist A",
                "url": "https://www.youtube.com/watch?v=v_a",
                "peak": "2",
                "is_new_entry": "false",
                "start": "00:01:00",
                "end": "00:01:15",
                "years_on_chart": "1",
                "release_date": "2026.01.01",
                "last_views": "1150000",
                "last_rank": "2",
                "views_baseline": "",
                "views_baseline_at": "",
            })

        definition = {
            "name": "test_existing",
            "genre": "kpop",
            "metric": "cumulative",
            "window_days": None,
            "limit": 10,
            "ranked": True,
        }
        with mock.patch.object(charts, "_load_definition", return_value=definition):
            loaded = chart_state.load_history(csv_path, chart_name="test_existing", definition=definition)
        self.assertEqual(loaded["https://www.youtube.com/watch?v=v_b"]["last_rank"], "5")
        self.assertEqual(loaded["https://www.youtube.com/watch?v=v_b"]["last_views"], "1400000")

        encoded, _ = _run_chart_pipeline(self.charts_dir, self.clips_dir, definition)
        by_title = {e["title"]: e for e in encoded}
        self.assertEqual(by_title["Song B"]["rank"], "1")
        self.assertEqual(by_title["Song B"]["rank_change"], "↑4")
        self.assertEqual(by_title["Song B"]["views_gained"], 100_000)
        self.assertEqual(by_title["Song A"]["rank"], "2")
        self.assertEqual(by_title["Song A"]["rank_change"], "\u2014")
        self.assertEqual(by_title["Song A"]["views_gained"], 50_000)

    def test_csv_with_empty_baseline_seeds_snapshots_while_preserving_clip_window(self):
        add_video(self.conn, "v_a", "UC_a", title="Song A", published_at=self._pub(200), song_id=1)
        add_video(self.conn, "v_b", "UC_a", title="Song B", published_at=self._pub(200), song_id=2)
        self._snap("v_a", 10, 1_000_000)
        self._snap("v_b", 10, 900_000)
        self._snap("v_a", 0, 1_100_000)
        self._snap("v_b", 0, 1_400_000)
        self.conn.commit()

        self.charts_dir.mkdir(parents=True, exist_ok=True)
        csv_path = self.charts_dir / "test_empty_baseline.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=chart_state.FIELDNAMES)
            writer.writeheader()
            writer.writerow({
                "rank": "1",
                "title": "Song B",
                "artist": "Artist A",
                "url": "https://www.youtube.com/watch?v=v_b",
                "peak": "",
                "is_new_entry": "false",
                "start": "00:00:42",
                "end": "00:00:57",
                "years_on_chart": "1",
                "release_date": "2026.01.01",
                "last_views": "",
                "last_rank": "",
                "views_baseline": "",
                "views_baseline_at": "",
            })

        definition = {
            "name": "test_empty_baseline",
            "genre": "kpop",
            "metric": "cumulative",
            "window_days": None,
            "limit": 10,
            "ranked": True,
        }
        with mock.patch.object(charts, "_load_definition", return_value=definition):
            loaded = chart_state.load_history(csv_path, chart_name="test_empty_baseline", definition=definition)

        entry_b = loaded["https://www.youtube.com/watch?v=v_b"]
        self.assertEqual(entry_b["last_rank"], "2")
        self.assertEqual(entry_b["last_views"], "900000")
        self.assertEqual(entry_b["peak"], "")
        self.assertEqual(entry_b["start"], "00:00:42")
        self.assertEqual(entry_b["end"], "00:00:57")

    def test_single_snapshot_date_leaves_last_rank_empty_and_keeps_scoreboard_column(self):
        add_video(self.conn, "v_a", "UC_a", title="Only Day A", published_at=self._pub(100), song_id=1)
        add_video(self.conn, "v_b", "UC_a", title="Only Day B", published_at=self._pub(100), song_id=2)
        self._snap("v_a", 0, 2_000_000)
        self._snap("v_b", 0, 1_000_000)
        self.conn.commit()

        definition = {
            "name": "test_single_snap",
            "genre": "kpop",
            "metric": "cumulative",
            "window_days": None,
            "limit": 10,
            "ranked": True,
        }
        encoded, _ = _run_chart_pipeline(self.charts_dir, self.clips_dir, definition)
        self.assertEqual(len(encoded), 2)
        for item in encoded:
            self.assertEqual(item["rank_change"], "")
            self.assertIsNone(item["views_gained"])
            self.assertEqual(item["entry_type"], "")

        # Render the debut song's overlay and verify both scoreboard dividers remain intact.
        style = overlay.load_style(config.TEMPLATES_DIR / "style.json")
        top = next(e for e in encoded if e["rank"] == "1")
        layers = overlay._build_bar_layers(
            style,
            rank=top["rank"],
            title=top["title"],
            artist=top["artist"],
            peak=top["peak"],
            release_date=top["release_date"],
            months_on_chart=top["months_on_chart"],
            views=top["views"],
            views_gained=top["views_gained"],
            rank_change=top["rank_change"],
            ranked=True,
        )
        div1_x, div2_x, d_w = _expected_scoreboard_dividers(style)
        content_alpha = np.array(layers["content_plane"])[:, :, 3]
        center_y = int(round((layers["bar_top_l"] + layers["bar_bottom_l"]) / 2.0))
        self.assertGreater(int(content_alpha[center_y - 45 : center_y + 45, div1_x : div1_x + d_w].min()), 0)
        self.assertGreater(int(content_alpha[layers["bar_top_l"] + 26 : layers["bar_bottom_l"] - 26, div2_x : div2_x + d_w].min()), 0)

    def test_mostly_untracked_songs_hold_their_prior_slot_without_seeded_values(self):
        # Five fully tracked songs establish the prior chart at day -30.
        add_video(self.conn, "v_a", "UC_a", title="Song A", published_at=self._pub(200), song_id=1)
        add_video(self.conn, "v_b", "UC_a", title="Song B", published_at=self._pub(200), song_id=2)
        add_video(self.conn, "v_c", "UC_a", title="Song C", published_at=self._pub(200), song_id=6)
        add_video(self.conn, "v_d", "UC_a", title="Song D", published_at=self._pub(200), song_id=7)
        add_video(self.conn, "v_e", "UC_a", title="Song E", published_at=self._pub(200), song_id=8)

        # Multi-member song where a large pre-existing member is first snapshotted after prior_date.
        add_video(self.conn, "v_m1", "UC_a", title="Multi Member Hit", published_at=self._pub(200), song_id=3)
        add_video(self.conn, "v_m2", "UC_a", title="Multi Member Hit", published_at=self._pub(200), song_id=3)

        # Single-member catalog song published before prior_date, first snapshotted after prior_date.
        add_video(self.conn, "v_old_untracked", "UC_a", title="Catalog Untracked", published_at=self._pub(200), song_id=4)

        # Genuine new release published after prior_date.
        add_video(self.conn, "v_fresh", "UC_a", title="Fresh Release", published_at=self._pub(2), song_id=5)

        self._snap("v_a", 30, 10_000_000)
        self._snap("v_b", 30, 8_000_000)
        self._snap("v_c", 30, 6_000_000)
        self._snap("v_d", 30, 4_000_000)
        self._snap("v_e", 30, 2_000_000)
        self._snap("v_m1", 30, 5_000_000)

        self._snap("v_a", 0, 11_000_000)
        self._snap("v_b", 0, 12_000_000)
        self._snap("v_c", 0, 6_500_000)
        self._snap("v_d", 0, 13_000_000)
        self._snap("v_e", 0, 2_100_000)
        self._snap("v_m1", 0, 5_200_000)
        self._snap("v_m2", 0, 50_000_000)
        self._snap("v_old_untracked", 0, 30_000_000)
        self._snap("v_fresh", 0, 11_500_000)
        self.conn.commit()

        definition = {
            "name": "test_untracked_prior",
            "genre": "kpop",
            "metric": "cumulative",
            "window_days": None,
            "views_delta_days": 30,
            "limit": 5,
            "ranked": True,
        }
        encoded, _ = _run_chart_pipeline(self.charts_dir, self.clips_dir, definition)
        by_title = {e["title"]: e for e in encoded}

        self.assertEqual(by_title["Multi Member Hit"]["rank"], "1")
        self.assertEqual(by_title["Multi Member Hit"]["rank_change"], "")
        self.assertIsNone(by_title["Multi Member Hit"]["views_gained"])
        self.assertEqual(by_title["Multi Member Hit"]["entry_type"], "")

        self.assertEqual(by_title["Catalog Untracked"]["rank"], "2")
        self.assertEqual(by_title["Catalog Untracked"]["rank_change"], "")
        self.assertIsNone(by_title["Catalog Untracked"]["views_gained"])
        self.assertEqual(by_title["Catalog Untracked"]["entry_type"], "")

        # Song D was sixth at day -30 behind both untracked songs, so it is a new entry.
        self.assertEqual(by_title["Song D"]["rank"], "3")
        self.assertEqual(by_title["Song D"]["rank_change"], "")
        self.assertIsNone(by_title["Song D"]["views_gained"])
        self.assertEqual(by_title["Song D"]["entry_type"], "new_entry")

        self.assertEqual(by_title["Song B"]["rank"], "4")
        self.assertEqual(by_title["Song B"]["rank_change"], "\u2014")
        self.assertEqual(by_title["Song B"]["views_gained"], 4_000_000)
        self.assertEqual(by_title["Song B"]["entry_type"], "highest_increase")

        self.assertEqual(by_title["Fresh Release"]["rank"], "5")
        self.assertEqual(by_title["Fresh Release"]["rank_change"], "")
        self.assertIsNone(by_title["Fresh Release"]["views_gained"])
        self.assertEqual(by_title["Fresh Release"]["entry_type"], "new_entry")

    def test_top_song_with_late_snapshotted_minor_member_keeps_rank_and_delta(self):
        add_video(self.conn, "v_top_mv", "UC_a", title="Top Hit", published_at=self._pub(200), song_id=1)
        add_video(self.conn, "v_top_clip", "UC_a", title="Top Hit Stage", published_at=self._pub(200), song_id=1)
        add_video(self.conn, "v_giant", "UC_a", title="Catalog Giant", published_at=self._pub(200), song_id=2)
        add_video(self.conn, "v_x", "UC_a", title="Climber", published_at=self._pub(200), song_id=3)
        add_video(self.conn, "v_y", "UC_a", title="Slider", published_at=self._pub(200), song_id=4)

        self._snap("v_top_mv", 30, 100_000_000)
        self._snap("v_x", 30, 50_000_000)
        self._snap("v_y", 30, 55_000_000)

        self._snap("v_top_mv", 0, 101_000_000)
        self._snap("v_top_clip", 0, 3_000_000)
        self._snap("v_giant", 0, 80_000_000)
        self._snap("v_x", 0, 60_000_000)
        self._snap("v_y", 0, 58_000_000)
        self.conn.commit()

        definition = {
            "name": "test_late_minor_member",
            "genre": "kpop",
            "metric": "cumulative",
            "window_days": None,
            "views_delta_days": 30,
            "limit": 4,
            "ranked": True,
        }
        encoded, rows = _run_chart_pipeline(self.charts_dir, self.clips_dir, definition)
        by_title = {e["title"]: e for e in encoded}

        self.assertEqual(by_title["Top Hit"]["rank"], "1")
        self.assertEqual(by_title["Top Hit"]["rank_change"], "\u2014")
        self.assertEqual(by_title["Top Hit"]["views_gained"], 1_000_000)

        self.assertEqual(by_title["Catalog Giant"]["rank"], "2")
        self.assertEqual(by_title["Catalog Giant"]["rank_change"], "")
        self.assertIsNone(by_title["Catalog Giant"]["views_gained"])
        self.assertEqual(by_title["Catalog Giant"]["entry_type"], "")

        self.assertEqual(by_title["Climber"]["rank"], "3")
        self.assertEqual(by_title["Climber"]["rank_change"], "↑1")
        self.assertEqual(by_title["Climber"]["views_gained"], 10_000_000)
        self.assertEqual(by_title["Climber"]["entry_type"], "highest_jump")

        self.assertEqual(by_title["Slider"]["rank"], "4")
        self.assertEqual(by_title["Slider"]["rank_change"], "↓1")
        self.assertEqual(by_title["Slider"]["views_gained"], 3_000_000)
        self.assertEqual(by_title["Slider"]["entry_type"], "highest_increase")

        self.assertEqual({r["title"]: r["peak"] for r in rows}, {
            "Top Hit": "1", "Catalog Giant": "2", "Climber": "3", "Slider": "4",
        })

    def test_song_seeds_only_when_tracked_members_hold_half_its_views(self):
        add_video(self.conn, "v_p1", "UC_a", title="Mostly New", published_at=self._pub(200), song_id=1)
        add_video(self.conn, "v_p2", "UC_a", title="Mostly New", published_at=self._pub(200), song_id=1)
        add_video(self.conn, "v_q1", "UC_a", title="Half Tracked", published_at=self._pub(200), song_id=2)
        add_video(self.conn, "v_q2", "UC_a", title="Half Tracked Stage", published_at=self._pub(200), song_id=2)
        add_video(self.conn, "v_r", "UC_a", title="Fully Tracked", published_at=self._pub(200), song_id=3)

        self._snap("v_p1", 30, 10_000_000)
        self._snap("v_q1", 30, 30_000_000)
        self._snap("v_r", 30, 45_000_000)

        # Tracked shares today: Mostly New 11M of 41M, Half Tracked 31M of 51M.
        self._snap("v_p1", 0, 11_000_000)
        self._snap("v_p2", 0, 30_000_000)
        self._snap("v_q1", 0, 31_000_000)
        self._snap("v_q2", 0, 20_000_000)
        self._snap("v_r", 0, 48_000_000)
        self.conn.commit()

        definition = {
            "name": "test_tracked_share",
            "genre": "kpop",
            "metric": "cumulative",
            "window_days": None,
            "views_delta_days": 30,
            "limit": 3,
            "ranked": True,
        }
        encoded, _ = _run_chart_pipeline(self.charts_dir, self.clips_dir, definition)
        by_title = {e["title"]: e for e in encoded}

        self.assertEqual(by_title["Half Tracked"]["rank"], "1")
        self.assertEqual(by_title["Half Tracked"]["rank_change"], "\u2014")
        self.assertEqual(by_title["Half Tracked"]["views_gained"], 1_000_000)

        self.assertEqual(by_title["Fully Tracked"]["rank"], "2")
        self.assertEqual(by_title["Fully Tracked"]["rank_change"], "\u2014")
        self.assertEqual(by_title["Fully Tracked"]["views_gained"], 3_000_000)
        self.assertEqual(by_title["Fully Tracked"]["entry_type"], "highest_increase")

        self.assertEqual(by_title["Mostly New"]["rank"], "3")
        self.assertEqual(by_title["Mostly New"]["rank_change"], "")
        self.assertIsNone(by_title["Mostly New"]["views_gained"])
        self.assertEqual(by_title["Mostly New"]["entry_type"], "")

    def test_gained_chart_does_not_seed_when_prior_window_baseline_is_stale(self):
        add_video(self.conn, "v_a", "UC_a", title="Song A", published_at=self._pub(200), song_id=1)
        add_video(self.conn, "v_b", "UC_a", title="Song B", published_at=self._pub(200), song_id=2)

        # Prior candidate day -8 has no baseline near day -15; its cutoff falls back 100+ days.
        self._snap("v_a", 118, 10_000_000)
        self._snap("v_b", 118, 5_000_000)
        self._snap("v_a", 8, 25_000_000)
        self._snap("v_b", 8, 6_000_000)
        self._snap("v_a", 1, 25_200_000)
        self._snap("v_b", 1, 6_800_000)
        self._snap("v_a", 0, 25_300_000)
        self._snap("v_b", 0, 7_000_000)
        self.conn.commit()

        definition = {
            "name": "test_weekly_stale_baseline",
            "genre": "kpop",
            "metric": "gained",
            "window_days": 7,
            "completed_days_only": True,
            "limit": 10,
            "ranked": True,
        }
        encoded, _ = _run_chart_pipeline(self.charts_dir, self.clips_dir, definition)
        self.assertEqual(len(encoded), 2)
        for item in encoded:
            self.assertEqual(item["rank_change"], "")
            self.assertIsNone(item["views_gained"])
            self.assertEqual(item["entry_type"], "")

    def test_gained_chart_accepts_nearby_prior_date_and_rejects_far_older_valid_window(self):
        # Nearby prior date (day -8 with baseline at day -16) is accepted for a 7-day window.
        add_video(self.conn, "v_a", "UC_a", title="Steady Hit", published_at=self._pub(100), song_id=1)
        add_video(self.conn, "v_b", "UC_a", title="Surging Hit", published_at=self._pub(100), song_id=2)

        self._snap("v_a", 16, 10_000_000)
        self._snap("v_b", 16, 1_000_000)
        self._snap("v_a", 8, 10_500_000)
        self._snap("v_b", 8, 1_100_000)
        self._snap("v_a", 0, 10_700_000)
        self._snap("v_b", 0, 2_000_000)
        self.conn.commit()

        definition = {
            "name": "test_weekly_nearby",
            "genre": "kpop",
            "metric": "gained",
            "window_days": 7,
            "limit": 10,
            "ranked": True,
        }
        encoded, _ = _run_chart_pipeline(self.charts_dir, self.clips_dir, definition)
        by_title = {e["title"]: e for e in encoded}
        self.assertEqual(by_title["Surging Hit"]["rank_change"], "↑1")
        self.assertEqual(by_title["Surging Hit"]["views_gained"], 900_000)

        # A valid 7-day window from months ago is too far from desired to seed the current chart.
        snap_dates = [
            self.today - timedelta(days=120),
            self.today - timedelta(days=113),
            self.today - timedelta(days=7),
            self.today,
        ]
        self.assertIsNone(charts._select_prior_snapshot_date(snap_dates, definition))

    def test_near_tie_and_stale_snapshot_songs_get_no_seeded_rank(self):
        add_video(self.conn, "v_n1", "UC_a", title="Near Tie Partial", published_at=self._pub(200), song_id=1)
        add_video(self.conn, "v_n2", "UC_a", title="Near Tie Partial", published_at=self._pub(200), song_id=1)
        add_video(self.conn, "v_f", "UC_a", title="Near Tie Full", published_at=self._pub(200), song_id=2)
        add_video(self.conn, "v_g", "UC_a", title="Far Below", published_at=self._pub(200), song_id=3)
        add_video(self.conn, "v_s", "UC_a", title="Stale Snapshot", published_at=self._pub(200), song_id=4)

        self._snap("v_s", 60, 20_000_000)
        self._snap("v_n1", 30, 100_000_000)
        self._snap("v_f", 30, 138_000_000)
        self._snap("v_g", 30, 50_000_000)

        # Near Tie Partial is 140M at day -30 with its clip at today's views, 136.4M when scaled.
        self._snap("v_n1", 0, 110_000_000)
        self._snap("v_n2", 0, 40_000_000)
        self._snap("v_f", 0, 139_000_000)
        self._snap("v_g", 0, 52_000_000)
        self._snap("v_s", 0, 30_000_000)
        self.conn.commit()

        definition = {
            "name": "test_near_tie",
            "genre": "kpop",
            "metric": "cumulative",
            "window_days": None,
            "views_delta_days": 30,
            "limit": 4,
            "ranked": True,
        }
        encoded, _ = _run_chart_pipeline(self.charts_dir, self.clips_dir, definition)
        by_title = {e["title"]: e for e in encoded}

        for title in ("Near Tie Partial", "Near Tie Full", "Stale Snapshot"):
            self.assertEqual(by_title[title]["rank_change"], "", title)
            self.assertIsNone(by_title[title]["views_gained"], title)
            self.assertEqual(by_title[title]["entry_type"], "", title)

        self.assertEqual(by_title["Far Below"]["rank"], "3")
        self.assertEqual(by_title["Far Below"]["rank_change"], "\u2014")
        self.assertEqual(by_title["Far Below"]["views_gained"], 2_000_000)

    def test_gained_chart_seeds_with_stale_and_late_found_videos_at_zero_prior_gain(self):
        add_video(self.conn, "v_a", "UC_a", title="Steady Hit", published_at=self._pub(100), song_id=1)
        add_video(self.conn, "v_b", "UC_a", title="Surging Hit", published_at=self._pub(100), song_id=2)
        add_video(self.conn, "v_c", "UC_a", title="Close Above", published_at=self._pub(100), song_id=3)
        add_video(self.conn, "v_d", "UC_a", title="Close Below", published_at=self._pub(100), song_id=4)
        add_video(self.conn, "v_d2", "UC_a", title="Close Below Stage", published_at=self._pub(100), song_id=4)
        add_video(self.conn, "v_stale", "UC_a", title="Forgotten Clip", published_at=self._pub(200), song_id=5)
        add_video(self.conn, "v_late", "UC_a", title="Backfilled Clip", published_at=self._pub(100), song_id=6)
        add_video(self.conn, "v_new", "UC_a", title="Prior Week Debut", published_at=self._pub(100), song_id=7)

        self._snap("v_stale", 60, 30_000)

        # Prior week gains: Steady 500k, Close Above 300k, Close Below 290k, Surging 100k.
        self._snap("v_a", 14, 10_000_000)
        self._snap("v_b", 14, 1_000_000)
        self._snap("v_c", 14, 5_000_000)
        self._snap("v_d", 14, 6_000_000)
        self._snap("v_a", 7, 10_500_000)
        self._snap("v_b", 7, 1_100_000)
        self._snap("v_c", 7, 5_300_000)
        self._snap("v_d", 7, 6_290_000)
        self._snap("v_new", 7, 40_000_000)

        self._snap("v_a", 0, 10_700_000)
        self._snap("v_b", 0, 2_000_000)
        self._snap("v_c", 0, 5_450_000)
        self._snap("v_d", 0, 6_400_000)
        self._snap("v_d2", 0, 5_000_000)
        self._snap("v_late", 0, 50_000_000)
        self._snap("v_new", 0, 41_000_000)
        self.conn.commit()

        definition = {
            "name": "test_weekly_zero_prior_gain",
            "genre": "kpop",
            "metric": "gained",
            "window_days": 7,
            "limit": 5,
            "ranked": True,
        }
        encoded, _ = _run_chart_pipeline(self.charts_dir, self.clips_dir, definition)
        by_title = {e["title"]: e for e in encoded}

        expected = {
            "Prior Week Debut": ("1", "", None, "new_entry"),
            "Surging Hit": ("2", "↑2", 900_000, "highest_jump"),
            "Steady Hit": ("3", "↓2", 200_000, "highest_increase"),
            "Close Above": ("4", "↓2", 150_000, ""),
            "Close Below": ("5", "↓2", 110_000, ""),
        }
        actual = {
            title: (item["rank"], item["rank_change"], item["views_gained"], item["entry_type"])
            for title, item in by_title.items()
        }
        self.assertEqual(actual, expected)

    def test_unmeasured_song_blanks_only_the_seeded_songs_it_could_have_passed(self):
        add_video(self.conn, "v_a", "UC_a", title="Fast Riser", published_at=self._pub(200), song_id=1)
        add_video(self.conn, "v_b", "UC_a", title="Close Neighbour", published_at=self._pub(200), song_id=2)
        add_video(self.conn, "v_z", "UC_a", title="Unmeasured Song", published_at=self._pub(200), song_id=3)
        add_video(self.conn, "v_c", "UC_a", title="Far Neighbour", published_at=self._pub(200), song_id=4)
        add_video(self.conn, "v_e", "UC_a", title="Bottom Song", published_at=self._pub(200), song_id=5)

        self._snap("v_a", 30, 100_000_000)
        self._snap("v_b", 30, 50_000_000)
        self._snap("v_c", 30, 45_000_000)
        self._snap("v_e", 30, 20_000_000)

        # Unmeasured Song held at most 50.2M at day -30, so it may have sat below Close Neighbour.
        self._snap("v_a", 0, 110_000_000)
        self._snap("v_b", 0, 52_000_000)
        self._snap("v_z", 0, 50_200_000)
        self._snap("v_c", 0, 47_000_000)
        self._snap("v_e", 0, 21_000_000)
        self.conn.commit()

        definition = {
            "name": "test_zero_coverage",
            "genre": "kpop",
            "metric": "cumulative",
            "window_days": None,
            "views_delta_days": 30,
            "limit": 5,
            "ranked": True,
        }
        encoded, _ = _run_chart_pipeline(self.charts_dir, self.clips_dir, definition)
        by_title = {e["title"]: e for e in encoded}

        for title in ("Close Neighbour", "Unmeasured Song"):
            self.assertEqual(by_title[title]["rank_change"], "", title)
            self.assertIsNone(by_title[title]["views_gained"], title)
            self.assertEqual(by_title[title]["entry_type"], "", title)

        self.assertEqual(by_title["Fast Riser"]["rank_change"], "\u2014")
        self.assertEqual(by_title["Far Neighbour"]["rank"], "4")
        self.assertEqual(by_title["Far Neighbour"]["rank_change"], "\u2014")
        self.assertEqual(by_title["Far Neighbour"]["views_gained"], 2_000_000)
        self.assertEqual(by_title["Bottom Song"]["rank_change"], "\u2014")

    def test_unmeasured_song_measured_twice_since_prior_date_uses_its_own_growth(self):
        add_video(self.conn, "v_a", "UC_a", title="Fast Riser", published_at=self._pub(200), song_id=1)
        add_video(self.conn, "v_b", "UC_a", title="Close Neighbour", published_at=self._pub(200), song_id=2)
        add_video(self.conn, "v_z", "UC_a", title="Unmeasured Song", published_at=self._pub(200), song_id=3)
        add_video(self.conn, "v_c", "UC_a", title="Far Neighbour", published_at=self._pub(200), song_id=4)

        self._snap("v_a", 30, 100_000_000)
        self._snap("v_b", 30, 50_000_000)
        self._snap("v_c", 30, 45_000_000)

        # Unmeasured Song grows about 0.1% a day, so it held about 48.7M at day -30.
        self._snap("v_z", 1, 50_150_000)

        self._snap("v_a", 0, 130_000_000)
        self._snap("v_b", 0, 52_000_000)
        self._snap("v_z", 0, 50_200_000)
        self._snap("v_c", 0, 47_000_000)
        self.conn.commit()

        definition = {
            "name": "test_zero_coverage_own_growth",
            "genre": "kpop",
            "metric": "cumulative",
            "window_days": None,
            "views_delta_days": 30,
            "limit": 4,
            "ranked": True,
        }
        encoded, _ = _run_chart_pipeline(self.charts_dir, self.clips_dir, definition)
        by_title = {e["title"]: e for e in encoded}

        self.assertEqual(by_title["Close Neighbour"]["rank_change"], "")
        self.assertIsNone(by_title["Close Neighbour"]["views_gained"])

        self.assertEqual(by_title["Far Neighbour"]["rank"], "4")
        self.assertEqual(by_title["Far Neighbour"]["rank_change"], "\u2014")
        self.assertEqual(by_title["Far Neighbour"]["views_gained"], 2_000_000)


if __name__ == "__main__":
    unittest.main()
