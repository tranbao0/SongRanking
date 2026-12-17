"""
Release-year, act-category, and act-entity charts: definition validation,
song filters, per-act aggregation, act-keyed chart state, and the act
chart's data-only run.
"""

import contextlib
import csv
import io
import tempfile
import textwrap
import unittest
from datetime import timedelta
from pathlib import Path
from unittest import mock

from .context import add_channel, add_snapshot, add_video

import charts
from registry import db
from render import chart_state, pipeline
from shared import config
from shared.dates import today_kst

YEAR = today_kst().year


class YearlyChartDefinitionTest(unittest.TestCase):
    def _load(self, yaml_text, name="t", **kwargs):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "charts.yaml"
        path.write_text(textwrap.dedent(yaml_text), encoding="utf-8")
        with mock.patch.object(charts, "CHARTS_FILE", path):
            return charts.load_definition(name, **kwargs)

    def test_default_lengths_follow_chart_kind(self):
        base = "- name: t\n  genre: kpop\n  metric: cumulative\n"
        self.assertEqual(self._load(base + "  release_year: current\n")["limit"], 100)
        self.assertEqual(
            self._load(base + "  release_year: current\n  act_category: girl_group\n")["limit"], 50,
        )
        self.assertEqual(
            self._load(base + "  release_year: current\n  act_category: girl_group\n  entity: act\n")["limit"], 10,
        )
        self.assertEqual(self._load(base + "  release_year: 2025\n  limit: 7\n")["limit"], 7)
        with self.assertRaisesRegex(ValueError, "limit"):
            self._load(base)

    def test_release_year_resolves_current_and_accepts_an_override(self):
        base = "- name: t\n  genre: kpop\n  metric: cumulative\n"
        self.assertEqual(self._load(base + "  release_year: current\n")["release_year"], YEAR)
        self.assertEqual(self._load(base + "  release_year: 2025\n")["release_year"], 2025)
        self.assertEqual(
            self._load(base + "  release_year: current\n", release_year=2024)["release_year"], 2024,
        )
        with self.assertRaisesRegex(ValueError, "release_year"):
            self._load(base + "  limit: 5\n", release_year=2024)

    def test_invalid_new_fields_raise(self):
        base = "- name: t\n  genre: kpop\n  metric: cumulative\n  limit: 5\n"
        for extra, needle in (
            ("  release_year: 26\n", "release_year"),
            ("  release_year: true\n", "release_year"),
            ("  release_year: last\n", "release_year"),
            ("  act_category: solo\n", "act_category"),
            ("  entity: album\n", "entity"),
        ):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, needle):
                self._load(base + extra)
        with self.assertRaisesRegex(ValueError, "entity"):
            self._load("- name: t\n  genre: kpop\n  metric: newest\n  entity: act\n  limit: 5\n")
        with self.assertRaisesRegex(ValueError, "release_year"):
            charts.load_definition("kpop_alltime", release_year=2025)

    def test_state_csv_is_per_release_year(self):
        self.assertEqual(
            charts.chart_csv_path("kpop_girl_group_acts", {"release_year": 2025}),
            config.CHARTS_DIR / "kpop_girl_group_acts-2025.csv",
        )
        self.assertEqual(charts.chart_csv_path("kpop_alltime", {}), config.CHARTS_DIR / "kpop_alltime.csv")
        self.assertEqual(charts.chart_name_for_csv_stem("kpop_girl_group_acts-2025"), ("kpop_girl_group_acts", 2025))
        self.assertEqual(charts.chart_name_for_csv_stem("kpop_alltime"), ("kpop_alltime", None))

    def test_repository_charts_load(self):
        expected = {
            "kpop_songs_of_year": (100, None, "song"),
            "kpop_girl_group_songs_of_year": (50, "girl_group", "song"),
            "kpop_girl_group_acts_of_year": (10, "girl_group", "act"),
        }
        for name, (limit, category, entity) in expected.items():
            with self.subTest(name=name):
                definition = charts.load_definition(name, release_year=2026)
                self.assertEqual(definition["release_year"], 2026)
                self.assertEqual(
                    (definition["limit"], definition.get("act_category"), definition["entity"]),
                    (limit, category, entity),
                )


class YearlyCategoryComputeTest(unittest.TestCase):
    """A small catalog where the act classifier reads real titles and the kpop act-type yaml."""

    def setUp(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.object(db, "LOCAL_WORKING_DB_PATH", tmp / ".registry_working.db"))
        self.conn = db.get_connection()
        self.addCleanup(self.conn.close)
        self.enterContext(mock.patch.object(charts.snapshot, "take_snapshot"))
        self.today = today_kst()
        for cid, name, source, is_shared, act_type in (
            ("UC_twice", "TWICE", "wikidata", 0, "girl_group"),
            ("UC_itzy", "ITZY", "wikidata", 0, "girl_group"),
            ("UC_aespa", "aespa", "wikidata", 0, "girl_group"),
            ("UC_gd", "G-DRAGON", "wikidata", 0, "male_solo"),
            ("UC_jisoo", "JISOO", "wikidata", 0, "female_solo"),
            ("UC_bts", "BTS", "wikidata", 0, "boy_group"),
            ("UC_sony", "Sony Pictures Animation", "manual_video", 0, None),
            ("UC_lol", "League of Legends", "manual_video", 0, None),
            ("UC_jyp", "JYP Entertainment", "manual", 1, None),
        ):
            add_channel(self.conn, cid, "kpop", name, source)
            self.conn.execute(
                "UPDATE channels SET is_shared = ?, act_type = ? WHERE channel_id = ?", (is_shared, act_type, cid),
            )
        self._song(1, "UC_twice", 'TWICE "Strategy" M/V', [("strategy_mv", 1000), ("strategy_dp", 200)])
        self._song(2, "UC_jyp", "TWICE X ITZY 'Together' M/V", [("together", 500)])
        self._song(3, "UC_itzy", "ITZY 'Wannabe (with TWICE)' M/V", [("wannabe", 400)])
        self._song(4, "UC_twice", "TWICE 'Song' (feat. ITZY) M/V", [("song_feat", 300)])
        self._song(5, "UC_aespa", "aespa 'Dirty Work (feat. G-DRAGON)' MV", [("dirty", 3000)])
        self._song(6, "UC_jisoo", "JISOO X G-DRAGON 'Pair' MV", [("pair", 2500)])
        self._song(7, "UC_twice", "TWICE X Mystery Person 'Odd' M/V", [("odd", 100)])
        self._song(8, "UC_sony", "Golden Official Lyric Video | KPop Demon Hunters", [("yebNIHKAC4A", 900)])
        self._song(9, "UC_lol", "POP/STARS Official MV", [("UOxkGD8qRB4", 50)])
        self._song(10, "UC_bts", "BTS 'Run' MV", [("run", 800)])
        self._song(11, "UC_twice", 'TWICE "Older" M/V', [("older", 9000)], published=f"{YEAR - 1}-06-01T00:00:00Z")
        # 15:30 UTC on December 31 is already January 1 in Korea.
        self._song(12, "UC_itzy", "ITZY 'New Year' M/V", [("newyear", 50)], published=f"{YEAR - 1}-12-31T15:30:00Z")
        self._song(13, "UC_itzy", "ITZY 'Late' M/V", [("late", 60)], published=f"{YEAR}-12-31T15:30:00Z")
        self.conn.commit()

    def _song(self, song_id, channel_id, title, videos, published=f"{YEAR}-03-01T00:00:00Z"):
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) VALUES (?, ?, ?, '2026-01-01')",
            (song_id, channel_id, title),
        )
        for video_id, views in videos:
            add_video(self.conn, video_id, channel_id, title=title, published_at=published, song_id=song_id)
            add_snapshot(self.conn, video_id, self.today.isoformat(), views)

    def _compute(self, limit=20, release_year=None, **overrides):
        definition = {"name": "t", "genre": "kpop", "metric": "cumulative", "window_days": None,
                      "limit": limit, "release_year": YEAR, **overrides}
        with mock.patch.object(charts, "_load_definition", return_value=definition):
            return charts.compute_chart("t", release_year=release_year)

    def test_release_year_keeps_only_songs_released_that_kst_year(self):
        titles = [r["title"] for r in self._compute()]
        self.assertIn("ITZY 'New Year' M/V", titles)
        self.assertNotIn('TWICE "Older" M/V', titles)
        self.assertNotIn("ITZY 'Late' M/V", titles)
        self.assertEqual(len(titles), 11)
        self.assertEqual(
            [r["title"] for r in self._compute(release_year=YEAR - 1)], ['TWICE "Older" M/V'],
        )

    def test_girl_group_songs_exclude_cross_gender_and_untyped_co_leads(self):
        titles = {r["title"] for r in self._compute(act_category="girl_group")}
        # A featured male guest keeps the girl group song; male or untyped co-leads do not.
        self.assertEqual(titles, {
            'TWICE "Strategy" M/V', "TWICE X ITZY 'Together' M/V", "ITZY 'Wannabe (with TWICE)' M/V",
            "TWICE 'Song' (feat. ITZY) M/V", "Golden Official Lyric Video | KPop Demon Hunters",
            "POP/STARS Official MV", "ITZY 'New Year' M/V", "aespa 'Dirty Work (feat. G-DRAGON)' MV",
        })

    def test_broad_female_and_male_songs_include_cross_gender_collabs(self):
        female = {r["title"] for r in self._compute(act_category="female")}
        male = {r["title"] for r in self._compute(act_category="male")}
        self.assertTrue({"aespa 'Dirty Work (feat. G-DRAGON)' MV", "JISOO X G-DRAGON 'Pair' MV",
                         "TWICE X Mystery Person 'Odd' M/V"} <= female)
        self.assertEqual(male, {"aespa 'Dirty Work (feat. G-DRAGON)' MV", "JISOO X G-DRAGON 'Pair' MV", "BTS 'Run' MV"})

    def _acts(self, category, **kwargs):
        rows = self._compute(act_category=category, entity="act", **kwargs)
        return [(r["act"], r["releases"], r["views"], r["title"]) for r in rows], rows

    def test_girl_group_acts_aggregate_year_releases_views_and_top_song(self):
        acts, rows = self._acts("girl_group")
        self.assertEqual(acts, [
            ("aespa", 1, 3000, "aespa 'Dirty Work (feat. G-DRAGON)' MV"),
            ("TWICE", 4, 2400, 'TWICE "Strategy" M/V'),
            ("ITZY", 3, 950, "TWICE X ITZY 'Together' M/V"),
            ("HUNTR/X", 1, 900, "Golden Official Lyric Video | KPop Demon Hunters"),
            ("K/DA", 1, 50, "POP/STARS Official MV"),
        ])
        twice = rows[1]
        self.assertEqual(twice["url"], "https://www.youtube.com/watch?v=strategy_mv")
        self.assertEqual(twice["uploader"], "TWICE")
        self.assertEqual(twice["act_type"], "girl_group")

    def test_feat_credits_only_the_lead_and_x_credits_both_leads(self):
        female, _ = self._acts("female")
        male, _ = self._acts("male")
        female_by_act = {a[0]: a for a in female}
        male_by_act = {a[0]: a for a in male}
        self.assertEqual(female_by_act["aespa"][1:3], (1, 3000))
        self.assertEqual(female_by_act["JISOO"][1:3], (1, 2500))
        # The untyped co-lead is skipped; TWICE keeps its credit.
        self.assertEqual(female_by_act["TWICE"][1:3], (5, 2500))
        self.assertNotIn("Mystery Person", female_by_act)
        self.assertEqual(male_by_act["G-DRAGON"][1:3], (1, 2500))
        self.assertEqual(set(male_by_act), {"G-DRAGON", "BTS"})

    def test_act_limit_applies_after_aggregation(self):
        acts, _ = self._acts("girl_group", limit=2)
        self.assertEqual([a[0] for a in acts], ["aespa", "TWICE"])

    def test_act_chart_seeds_prior_ranks_keyed_by_act(self):
        prior = (self.today - timedelta(days=7)).isoformat()
        for video_id, views in (("strategy_mv", 10), ("strategy_dp", 10), ("together", 10), ("wannabe", 380),
                                ("song_feat", 10), ("yebNIHKAC4A", 890), ("UOxkGD8qRB4", 40), ("newyear", 40), ("dirty", 1)):
            add_snapshot(self.conn, video_id, prior, views)
        self.conn.commit()
        definition = {"name": "t", "genre": "kpop", "metric": "cumulative", "window_days": None, "limit": 10,
                      "release_year": YEAR, "act_category": "girl_group", "entity": "act"}
        history = charts.snapshot_baseline_history("t", definition=definition)
        self.assertEqual(history["HUNTR/X"]["last_rank"], "1")
        self.assertEqual(history["ITZY"]["last_rank"], "2")
        self.assertEqual(history["K/DA"]["last_rank"], "4")
        self.assertEqual(history["TWICE"]["last_rank"], "3")
        self.assertEqual(history["aespa"]["last_rank"], "5")


class ActChartStateTest(unittest.TestCase):
    def _result(self, act, url, views, releases):
        return {"url": url, "title": f"{act} hit", "uploader": act, "views": views, "release_year": 2026,
                "release_date": "2026.03.01", "years_on_chart": 1,
                "act": act, "act_type": "girl_group", "releases": releases}

    def test_history_follows_the_act_when_its_featured_song_changes(self):
        csv_path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "acts-2026.csv"
        first = chart_state.songs_from_search([self._result("TWICE", "u1", 100, 2)], {})
        for song in first:
            song.update(rank="1", peak="1", _views_gained=None)
        chart_state.save_run_state(first, csv_path, views_delta_days=30)
        with csv_path.open(newline="", encoding="utf-8") as f:
            row = next(csv.DictReader(f))
        self.assertEqual((row["act"], row["releases"], row["url"]), ("TWICE", "2", "u1"))

        history = chart_state.load_history(csv_path)
        second = chart_state.songs_from_search([self._result("TWICE", "u2", 150, 3)], history)
        self.assertEqual((second[0]["last_rank"], second[0]["peak"], second[0]["last_views"]), ("1", "1", "100"))
        self.assertEqual(second[0]["releases"], "3")


class ActChartDataOnlyRunTest(unittest.TestCase):
    def test_act_chart_without_template_saves_ranked_csv_then_stops(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        charts_dir = root / "charts"
        charts_dir.mkdir()
        definition = {"name": "acts", "genre": "kpop", "metric": "cumulative", "limit": 10, "ranked": True,
                      "release_year": 2026, "act_category": "girl_group", "entity": "act",
                      "style": "style_acts_missing.json", "views_delta_days": 30}
        results = [
            {"url": "u1", "title": "Strategy", "uploader": "TWICE", "views": 2400, "release_year": 2026,
             "release_date": "2026.03.01", "years_on_chart": 1,
             "act": "TWICE", "act_type": "girl_group", "releases": 4},
        ]
        self.enterContext(mock.patch.object(charts, "load_definition", return_value=definition))
        self.enterContext(mock.patch.object(charts, "compute_chart", return_value=results))
        self.enterContext(mock.patch.object(charts, "snapshot_baseline_history", return_value={}))
        self.enterContext(mock.patch.object(config, "CHARTS_DIR", charts_dir))
        self.enterContext(mock.patch.object(pipeline, "CLIPS_DIR", str(root / "clips")))
        self.enterContext(mock.patch.object(pipeline, "_select_backend", return_value=(mock.Mock(), None)))
        self.enterContext(mock.patch("shared.title_cleaner.clean_titles", side_effect=lambda songs: songs))
        download = self.enterContext(mock.patch.object(pipeline, "download_song"))

        with contextlib.redirect_stdout(io.StringIO()) as out, \
                self.assertRaisesRegex(ValueError, "style_acts_missing.json"):
            pipeline.run_pipeline(chart_name="acts", download_workers=1, encode_workers=1)

        download.assert_not_called()
        with (charts_dir / "acts-2026.csv").open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(
            [(r["rank"], r["act"], r["artist"], r["releases"], r["last_views"], r["peak"]) for r in rows],
            [("1", "TWICE", "TWICE", "4", "2400", "1")],
        )
        self.assertIn("TWICE", out.getvalue())

    def test_offline_act_chart_without_template_keeps_the_saved_csv(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        charts_dir = root / "charts"
        charts_dir.mkdir()
        csv_path = charts_dir / "acts-2026.csv"
        csv_path.write_text(
            "rank,title,artist,url,peak,is_new_entry,start,end,years_on_chart,release_date,last_views,last_rank,"
            "views_baseline,views_baseline_at,title_cleaned,act,releases\n"
            "1,Strategy,TWICE,u1,1,false,00:01:00,00:01:15,1,2026.03.01,2400,1,2000,2026-12-01,true,TWICE,4\n",
            encoding="utf-8",
        )
        saved = csv_path.read_text(encoding="utf-8")
        definition = {"name": "acts", "genre": "kpop", "metric": "cumulative", "limit": 10, "ranked": True,
                      "release_year": 2026, "act_category": "girl_group", "entity": "act",
                      "style": "style_acts_missing.json", "views_delta_days": 30}
        self.enterContext(mock.patch.object(charts, "load_definition", return_value=definition))
        self.enterContext(mock.patch.object(config, "CHARTS_DIR", charts_dir))
        self.enterContext(mock.patch.object(pipeline, "_select_backend", return_value=(mock.Mock(), None)))
        save = self.enterContext(mock.patch.object(pipeline, "save_run_state"))

        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "style_acts_missing.json"):
            pipeline.run_pipeline(csv_file=str(csv_path), download_workers=1, encode_workers=1)
        save.assert_not_called()
        self.assertEqual(csv_path.read_text(encoding="utf-8"), saved)


class YearlyChartUploadTest(unittest.TestCase):
    def test_year_csv_resolves_its_chart_and_has_no_generic_intro(self):
        from shared import youtube_upload
        name, entry = youtube_upload._resolve_chart_entry(config.CHARTS_DIR / "kpop_girl_group_acts_of_year-2025.csv")
        self.assertEqual((name, entry["style"]), ("kpop_girl_group_acts_of_year", "style_acts.json"))
        self.assertEqual(youtube_upload._resolve_chart_entry(config.CHARTS_DIR / "kpop_alltime-2025.csv"), (None, None))
        for name in ("kpop_songs_of_year", "kpop_girl_group_songs_of_year", "kpop_girl_group_acts_of_year"):
            with self.subTest(name=name):
                self.assertEqual(youtube_upload.default_chart_description_intro(name), "")


if __name__ == "__main__":
    unittest.main()
