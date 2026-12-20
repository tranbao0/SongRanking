"""Debut ranked charts start without comparisons and keep the full scoreboard grid."""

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


def _run_chart_pipeline(charts_dir, clips_dir, definition, **run_kwargs):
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
                **run_kwargs,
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
        draw, style["font_bold"], style["rank"], style["rank_change"], style["divider"], overlay._rank_font_path(style),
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


def _csv_row(title, video_id, rank, last_views, *, peak=None, start="00:01:00", end="00:01:15"):
    return {
        "rank": rank,
        "title": title,
        "artist": "Artist A",
        "url": f"https://www.youtube.com/watch?v={video_id}",
        "peak": rank if peak is None else peak,
        "is_new_entry": "false",
        "start": start,
        "end": end,
        "years_on_chart": "1",
        "release_date": "2026.01.01",
        "last_views": last_views,
        "last_rank": rank,
        "views_baseline": "",
        "views_baseline_at": "",
    }


class DebutChartTest(unittest.TestCase):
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
        self.definition = {
            "name": "test_alltime",
            "genre": "kpop",
            "metric": "cumulative",
            "window_days": None,
            "views_delta_days": 30,
            "limit": 3,
            "ranked": True,
        }

    def _snap(self, video_id, days_ago, views):
        add_snapshot(self.conn, video_id, (self.today - timedelta(days=days_ago)).isoformat(), views)

    def _pub(self, days_ago):
        return (self.today - timedelta(days=days_ago)).isoformat() + "T00:00:00Z"

    def _add_songs_with_snapshot_history(self):
        # Day -32 snapshots would rank Song A over Song B, so any snapshot
        # seeding would show movement, view gains, and badges.
        add_video(self.conn, "v_a", "UC_a", title="Song A", published_at=self._pub(200), song_id=1)
        add_video(self.conn, "v_b", "UC_a", title="Song B", published_at=self._pub(200), song_id=2)
        add_video(self.conn, "v_new", "UC_a", title="Fresh Hit", published_at=self._pub(2), song_id=3)
        self._snap("v_a", 32, 1_000_000)
        self._snap("v_b", 32, 900_000)
        self._snap("v_a", 0, 1_100_000)
        self._snap("v_b", 0, 1_500_000)
        self._snap("v_new", 0, 700_000)
        self.conn.commit()

    def _write_csv(self, rows):
        self.charts_dir.mkdir(parents=True, exist_ok=True)
        csv_path = self.charts_dir / f"{self.definition['name']}.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=chart_state.FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)
        return csv_path

    def _stale_draft_rows(self):
        return [
            _csv_row("Song A", "v_a", "1", "1050000", peak="1", start="00:00:42", end="00:00:57"),
            _csv_row("Song B", "v_b", "2", "1200000"),
            _csv_row("Draft Only", "v_gone", "3", "400000"),
        ]

    def assertDebutInvariants(self, encoded, expected_titles):
        self.assertEqual([e["title"] for e in encoded], expected_titles)
        for item in encoded:
            with self.subTest(title=item["title"]):
                self.assertEqual(item["rank_change"], "")
                self.assertIsNone(item["views_gained"])
                self.assertEqual(item["entry_type"], "")
                self.assertEqual(item["peak"], item["rank"])
                self.assertEqual(item["months_on_chart"], 1)

    def test_chart_without_csv_ignores_view_snapshots(self):
        self._add_songs_with_snapshot_history()
        encoded, rows = _run_chart_pipeline(self.charts_dir, self.clips_dir, self.definition)
        self.assertDebutInvariants(encoded, ["Fresh Hit", "Song A", "Song B"])
        self.assertEqual(
            [(r["title"], r["rank"], r["last_rank"], r["peak"], r["last_views"]) for r in rows],
            [("Song B", "1", "1", "1", "1500000"), ("Song A", "2", "2", "2", "1100000"),
             ("Fresh Hit", "3", "3", "3", "700000")],
        )

    def test_debut_ignores_a_stale_csv_baseline_and_keeps_its_clip_windows(self):
        self._add_songs_with_snapshot_history()
        self._write_csv(self._stale_draft_rows())

        history = chart_state.load_history(self.charts_dir / "test_alltime.csv", debut=True)
        song_a = history["https://www.youtube.com/watch?v=v_a"]
        self.assertEqual({k: song_a[k] for k in chart_state.BASELINE_KEYS}, dict.fromkeys(chart_state.BASELINE_KEYS, ""))
        self.assertEqual((song_a["start"], song_a["end"]), ("00:00:42", "00:00:57"))

        encoded, rows = _run_chart_pipeline(self.charts_dir, self.clips_dir, self.definition, debut=True)
        self.assertDebutInvariants(encoded, ["Fresh Hit", "Song A", "Song B"])
        by_title = {r["title"]: r for r in rows}
        self.assertNotIn("Draft Only", by_title)
        self.assertEqual((by_title["Song A"]["start"], by_title["Song A"]["end"]), ("00:00:42", "00:00:57"))
        for row in rows:
            with self.subTest(title=row["title"]):
                self.assertEqual(row["last_rank"], row["rank"])
                self.assertEqual(row["peak"], row["rank"])
                self.assertEqual(row["views_baseline"], row["last_views"])
                self.assertEqual(row["months_on_chart"], "1")

    def test_offline_debut_ignores_the_csv_baseline(self):
        self._write_csv(self._stale_draft_rows())
        encoded, _ = _run_chart_pipeline(self.charts_dir, self.clips_dir, self.definition, debut=True, offline=True)
        self.assertDebutInvariants(encoded, ["Draft Only", "Song B", "Song A"])

        stale, _ = _run_chart_pipeline(self.charts_dir, self.clips_dir, self.definition, offline=True)
        self.assertTrue(all(item["rank_change"] == "\u2014" for item in stale))

    def test_episode_two_compares_against_the_saved_debut(self):
        self._add_songs_with_snapshot_history()
        self._write_csv(self._stale_draft_rows())
        _run_chart_pipeline(self.charts_dir, self.clips_dir, self.definition, debut=True)

        add_video(self.conn, "v_gone", "UC_a", title="Draft Only", published_at=self._pub(200), song_id=4)
        self._snap("v_gone", 0, 800_000)
        today = self.today.isoformat()
        for video_id, views in (("v_a", 3_000_000), ("v_new", 900_000)):
            self.conn.execute(
                "UPDATE view_snapshots SET views = ? WHERE video_id = ? AND snapshot_date = ?",
                (views, video_id, today),
            )
        self.conn.commit()
        self.definition["limit"] = 4

        encoded, _ = _run_chart_pipeline(self.charts_dir, self.clips_dir, self.definition)
        by_title = {e["title"]: e for e in encoded}

        self.assertEqual(by_title["Song A"]["rank"], "1")
        self.assertEqual(by_title["Song A"]["rank_change"], "↑1")
        self.assertEqual(by_title["Song A"]["views_gained"], 1_900_000)
        self.assertEqual(by_title["Song A"]["entry_type"], "highest_jump")
        self.assertEqual(by_title["Song A"]["peak"], "1")

        self.assertEqual(by_title["Song B"]["rank"], "2")
        self.assertEqual(by_title["Song B"]["rank_change"], "↓1")
        self.assertEqual(by_title["Song B"]["views_gained"], 0)
        self.assertEqual(by_title["Song B"]["peak"], "1")

        self.assertEqual(by_title["Fresh Hit"]["rank"], "3")
        self.assertEqual(by_title["Fresh Hit"]["rank_change"], "\u2014")
        self.assertEqual(by_title["Fresh Hit"]["views_gained"], 200_000)
        self.assertEqual(by_title["Fresh Hit"]["entry_type"], "highest_increase")

        # The draft-only song was dropped at the debut, so it is not a re-entry.
        self.assertEqual(by_title["Draft Only"]["rank"], "4")
        self.assertEqual(by_title["Draft Only"]["rank_change"], "")
        self.assertIsNone(by_title["Draft Only"]["views_gained"])
        self.assertEqual(by_title["Draft Only"]["entry_type"], "")
        self.assertEqual(by_title["Draft Only"]["peak"], "4")

        self.assertEqual(
            {title: item["months_on_chart"] for title, item in by_title.items()},
            {"Song A": 2, "Song B": 2, "Fresh Hit": 2, "Draft Only": 1},
        )

    def test_re_entry_continues_its_count(self):
        self._add_songs_with_snapshot_history()
        _run_chart_pipeline(self.charts_dir, self.clips_dir, self.definition, debut=True)

        self.definition["limit"] = 2
        encoded, rows = _run_chart_pipeline(self.charts_dir, self.clips_dir, self.definition)
        self.assertEqual({e["title"]: e["months_on_chart"] for e in encoded}, {"Song B": 2, "Song A": 2})
        dropped = next(r for r in rows if r["title"] == "Fresh Hit")
        self.assertEqual((dropped["rank"], dropped["months_on_chart"]), ("", "1"))

        self.definition["limit"] = 3
        encoded, _ = _run_chart_pipeline(self.charts_dir, self.clips_dir, self.definition)
        by_title = {e["title"]: e for e in encoded}
        self.assertEqual(by_title["Fresh Hit"]["entry_type"], "re_entry")
        self.assertEqual(
            {title: item["months_on_chart"] for title, item in by_title.items()},
            {"Song B": 3, "Song A": 3, "Fresh Hit": 2},
        )

    def test_overlay_draws_the_stored_count(self):
        self._add_songs_with_snapshot_history()
        _run_chart_pipeline(self.charts_dir, self.clips_dir, self.definition, debut=True)
        encoded, _ = _run_chart_pipeline(self.charts_dir, self.clips_dir, self.definition)
        top = next(e for e in encoded if e["rank"] == "1")

        drawn_texts = []
        real_text = ImageDraw.ImageDraw.text

        def record_text(draw_self, xy, text, *args, **kwargs):
            drawn_texts.append(text)
            return real_text(draw_self, xy, text, *args, **kwargs)

        style = overlay.load_style(config.TEMPLATES_DIR / "style.json")
        with mock.patch.object(ImageDraw.ImageDraw, "text", record_text):
            overlay.build_overlay_image(
                style, rank=top["rank"], title=top["title"], artist=top["artist"], peak=top["peak"],
                release_date=top["release_date"], months_on_chart=top["months_on_chart"],
                views=top["views"], entry_type=top["entry_type"], views_gained=top["views_gained"],
                rank_change=top["rank_change"],
            )
        after_label = drawn_texts[drawn_texts.index("MONTHS ON CHARTS:"):]
        self.assertEqual(next(t for t in after_label if t != "MONTHS ON CHARTS:"), "2")

    def test_debut_overlay_keeps_the_scoreboard_column(self):
        self._add_songs_with_snapshot_history()
        encoded, _ = _run_chart_pipeline(self.charts_dir, self.clips_dir, self.definition, debut=True)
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
        self.assertGreater(int(content_alpha[center_y, div1_x + d_w : div2_x].max()), 200)

if __name__ == "__main__":
    unittest.main()
