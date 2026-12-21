"""
Offline unit tests for act generation classification, curated debut_years
overrides, and generation chart filtering.
"""

import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

from .context import add_channel, add_snapshot, add_video

import charts
from registry import act_classifier, db, discovery
from shared import youtube_upload
from shared.dates import today_kst


class DebutYearTest(unittest.TestCase):
    def test_generation_boundary_years_and_unknown_debut(self):
        self.assertEqual(act_classifier.generation_for_debut_year(1997), "1st_gen")
        self.assertEqual(act_classifier.generation_for_debut_year(2002), "1st_gen")
        self.assertEqual(act_classifier.generation_for_debut_year(2003), "2nd_gen")
        self.assertEqual(act_classifier.generation_for_debut_year(2011), "2nd_gen")
        self.assertEqual(act_classifier.generation_for_debut_year(2012), "3rd_gen")
        self.assertEqual(act_classifier.generation_for_debut_year(2017), "3rd_gen")
        self.assertEqual(act_classifier.generation_for_debut_year(2018), "4th_gen")
        self.assertEqual(act_classifier.generation_for_debut_year(2022), "4th_gen")
        self.assertEqual(act_classifier.generation_for_debut_year(2023), "5th_gen")
        self.assertEqual(act_classifier.generation_for_debut_year(2026), "5th_gen")
        self.assertIsNone(act_classifier.generation_for_debut_year(None))
        self.assertIsNone(act_classifier.generation_for_debut_year(True))

    def test_kpop_act_types_yaml_debut_years_cover_4th_gen_and_exclude_5th_gen(self):
        overrides = discovery.act_debut_year_overrides("kpop")
        self.assertTrue(overrides)
        for act in (
            "Itzy", "I-dle", "NewJeans", "Ive", "Aespa", "Le Sserafim",
            "Iz*One", "STAYC", "Fifty Fifty", "Nmixx", "Everglow",
            "Kep1er", "Loona", "Fromis 9",
        ):
            with self.subTest(fourth_gen=act):
                year = overrides.get(act)
                self.assertIsNotNone(year, f"Missing curated debut_year for {act}")
                self.assertEqual(act_classifier.generation_for_debut_year(year), "4th_gen")

        for act in ("Babymonster", "Illit", "Kiss of Life", "TripleS", "KATSEYE", "MEOVV"):
            with self.subTest(fifth_gen=act):
                year = overrides.get(act)
                self.assertIsNotNone(year, f"Missing curated debut_year for {act}")
                self.assertEqual(act_classifier.generation_for_debut_year(year), "5th_gen")


    def test_kpop_act_types_yaml_debut_years_cover_4th_gen_boy_groups(self):
        overrides = discovery.act_debut_year_overrides("kpop")
        expected = {
            "3rd_gen": ("BTS", "Seventeen", "NCT", "The Boyz"),
            "4th_gen": (
                "Stray Kids", "Ateez", "Tomorrow X Together", "ENHYPEN", "Treasure", "WayV", "&TEAM",
                "Oneus", "P1Harmony", "SuperM", "Epex", "CIX", "Cravity", "Verivery", "WEi",
                "The New Six", "ATBO", "TO1", "Ghost9", "DRIPPIN", "Tempest", "Trendz", "LUMINOUS",
                "X1", "AB6IX", "TAN", "Blank2y", "BOY STORY", "BAE173", "Xdinary Heroes",
            ),
            "5th_gen": ("Zerobaseone", "Riize", "BoyNextDoor", "TWS", "Cortis", "Plave", "Xikers"),
        }
        for generation, acts in expected.items():
            for act in acts:
                with self.subTest(generation=generation, act=act):
                    year = overrides.get(act)
                    self.assertIsNotNone(year, f"Missing curated debut_year for {act}")
                    self.assertEqual(act_classifier.generation_for_debut_year(year), generation)

    def test_debut_years_loader_rejects_invalid_years(self):
        tmpdir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.object(discovery, "CHANNELS_DIR", tmpdir))
        path = tmpdir / "kpop_act_types.yaml"
        path.write_text("debut_years:\n  Itzy: 2019\n", encoding="utf-8")
        self.assertEqual(discovery.act_debut_year_overrides("kpop"), {"Itzy": 2019})
        for bad in ("true", "'2018'", "1899", "2101", "null"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                path.write_text(f"debut_years:\n  Itzy: {bad}\n", encoding="utf-8")
                discovery.act_debut_year_overrides("kpop")

class GenerationChartFilterTest(unittest.TestCase):
    def setUp(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.object(db, "LOCAL_WORKING_DB_PATH", tmp / ".registry_working.db"))
        self.conn = db.get_connection()
        self.addCleanup(self.conn.close)
        self.enterContext(mock.patch.object(charts.snapshot, "take_snapshot"))
        self.today = today_kst()

        channels = [
            ("UC_twice", "Twice", "wikidata", 0, "girl_group", 2015),
            ("UC_dc", "Dreamcatcher", "wikidata", 0, "girl_group", 2017),
            ("UC_idle", "I-dle", "wikidata", 0, "girl_group", 2018),
            ("UC_itzy", "Itzy", "wikidata", 0, "girl_group", 2019),
            ("UC_nj", "NewJeans", "wikidata", 0, "girl_group", 2022),
            ("UC_bm", "Babymonster", "wikidata", 0, "girl_group", 2023),
            ("UC_skz", "Stray Kids", "wikidata", 0, "boy_group", 2018),
            ("UC_unk", "Mystery Girls", "wikidata", 0, "girl_group", None),
            ("UC_jyp", "JYP Entertainment", "manual", 1, None, None),
        ]
        self.debut_years = debut_years = {}
        for cid, name, source, is_shared, act_type, debut_year in channels:
            add_channel(self.conn, cid, "kpop", name, source)
            self.conn.execute(
                "UPDATE channels SET is_shared = ?, act_type = ? WHERE channel_id = ?",
                (is_shared, act_type, cid),
            )
            if debut_year is not None:
                debut_years[name] = debut_year
        self.enterContext(mock.patch.object(discovery, "act_debut_year_overrides", return_value=debut_years))

        self._song(1, "UC_dc", "Dreamcatcher 'Chase Me' MV", [("dc_mv", 9000)])
        self._song(2, "UC_idle", "(G)I-DLE 'LATATA' Official MV", [("idle_mv", 8000)])
        self._song(3, "UC_itzy", "ITZY 'WANNABE' M/V", [("itzy_mv", 12000)])
        self._song(4, "UC_nj", "NewJeans 'Hype Boy' Official MV", [("nj_mv", 10000)])
        self._song(5, "UC_bm", "BABYMONSTER 'DRIP' M/V", [("bm_mv", 15000)])
        self._song(6, "UC_skz", "Stray Kids 'God's Menu' M/V", [("skz_mv", 14000)])
        self._song(7, "UC_unk", "Mystery Girls 'Debut' MV", [("unk_mv", 20000)])
        self._song(8, "UC_jyp", "NewJeans x BABYMONSTER 'CrossGen' MV", [("cross_mv", 11000)])
        self._song(9, "UC_jyp", "ITZY x NewJeans 'SameGen' MV", [("same_mv", 7000)])
        self._song(10, "UC_idle", "(G)I-DLE 'Track' (feat. Bruno Mars) MV", [("feat_mv", 6000)])
        self.conn.commit()

    def _song(self, song_id, channel_id, title, videos, published="2024-05-01T00:00:00Z"):
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) VALUES (?, ?, ?, '2026-01-01')",
            (song_id, channel_id, title),
        )
        for video_id, views in videos:
            add_video(self.conn, video_id, channel_id, title=title, published_at=published, song_id=song_id)
            add_snapshot(self.conn, video_id, self.today.isoformat(), views)

    def _compute(self, **overrides):
        definition = {
            "name": "gen_test",
            "genre": "kpop",
            "metric": "cumulative",
            "window_days": None,
            "limit": 20,
            **overrides,
        }
        with mock.patch.object(charts, "_load_definition", return_value=definition):
            return charts.compute_chart("gen_test")

    def test_generation_and_act_category_filter_boundary_years_unknowns_and_collabs(self):
        rows = self._compute(act_category="girl_group", generation="4th_gen")
        ids = [r["id"] for r in rows]
        # A featured male guest (feat. Bruno Mars) keeps the I-dle song in.
        self.assertEqual(ids, ["itzy_mv", "nj_mv", "idle_mv", "same_mv", "feat_mv"])
        # Boundary 2017 (Dreamcatcher), 2023 (BABYMONSTER), unknown debut (Mystery Girls),
        # boy_group (Stray Kids), and cross-gen collab (NewJeans x BABYMONSTER) excluded.
        for excluded in ("dc_mv", "bm_mv", "unk_mv", "skz_mv", "cross_mv"):
            self.assertNotIn(excluded, ids)

    def test_generation_only_includes_all_act_types_in_that_generation(self):
        rows = self._compute(generation="4th_gen")
        ids = {r["id"] for r in rows}
        self.assertEqual(ids, {"itzy_mv", "nj_mv", "idle_mv", "skz_mv", "same_mv", "feat_mv"})

    def test_generation_on_act_entity_chart_filters_credited_acts(self):
        rows = self._compute(act_category="girl_group", generation="4th_gen", entity="act")
        acts = [r["act"] for r in rows]
        self.assertEqual(acts, ["NewJeans", "Itzy", "I-dle"])

    def test_max_per_act_keeps_each_acts_top_song_once_then_applies_limit(self):
        self._song(11, "UC_jyp", "ITZY x (G)I-DLE 'Collab' MV", [("collab_mv", 9000)])
        self.conn.commit()
        rows = self._compute(act_category="girl_group", generation="4th_gen", max_per_act=1)
        # The collab is I-dle's top song but not Itzy's, so it shows once and replaces I-dle's solo song.
        self.assertEqual([r["id"] for r in rows], ["itzy_mv", "nj_mv", "collab_mv"])
        rows = self._compute(act_category="girl_group", generation="4th_gen", max_per_act=2)
        self.assertEqual([r["id"] for r in rows], ["itzy_mv", "nj_mv", "collab_mv", "idle_mv", "same_mv"])
        rows = self._compute(act_category="girl_group", generation="4th_gen", max_per_act=1, limit=2)
        self.assertEqual([r["id"] for r in rows], ["itzy_mv", "nj_mv"])

    def test_max_per_act_on_chart_without_act_filters(self):
        rows = self._compute(max_per_act=1)
        self.assertEqual(
            [r["id"] for r in rows],
            ["unk_mv", "bm_mv", "skz_mv", "itzy_mv", "cross_mv", "dc_mv", "idle_mv"],
        )

    def test_max_per_act_refreshes_every_qualifying_song(self):
        ids = charts._candidate_video_ids(
            self.conn, "kpop", 1, None, None, act_category="girl_group", generation="4th_gen", max_per_act=1,
        )
        self.assertEqual(set(ids), {"itzy_mv", "nj_mv", "idle_mv", "same_mv", "feat_mv"})

    def test_max_per_act_validation(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "charts.yaml"
        self.enterContext(mock.patch.object(charts, "CHARTS_FILE", path))
        base = "- name: cap\n  genre: kpop\n  metric: cumulative\n  limit: 10\n"
        for bad in ("0", "-1", "true", "'1'", "1.5", "act_entity"):
            extra = "  entity: act\n  max_per_act: 1\n" if bad == "act_entity" else f"  max_per_act: {bad}\n"
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "max_per_act"):
                path.write_text(base + extra, encoding="utf-8")
                charts.load_definition("cap")
        path.write_text(base + "  max_per_act: 2\n", encoding="utf-8")
        self.assertEqual(charts.load_definition("cap")["max_per_act"], 2)

    def test_top_song_each_repository_entry(self):
        defn = charts.load_definition("kpop_4th_gen_girl_group_top_song_each")
        top10 = charts.load_definition("kpop_4th_gen_girl_group_top10")
        self.assertEqual(defn["max_per_act"], 1)
        self.assertEqual(defn["header_subtitle"], "TOP SONG EACH")
        for key in (
            "genre", "metric", "act_category", "generation", "ranked", "limit", "style",
            "clip_duration", "header_title", "playback_order",
        ):
            self.assertEqual(defn[key], top10[key], key)

    def test_boy_group_repository_entries_mirror_girl_group_entries(self):
        for suffix in ("top10", "top_song_each"):
            boy = charts.load_definition(f"kpop_4th_gen_boy_group_{suffix}")
            girl = charts.load_definition(f"kpop_4th_gen_girl_group_{suffix}")
            self.assertEqual(boy["act_category"], "boy_group")
            self.assertEqual(boy["header_title"], "4TH GEN BOY GROUPS")
            for key in set(boy) | set(girl):
                if key not in ("name", "act_category", "header_title"):
                    self.assertEqual(boy.get(key), girl.get(key), f"{suffix}: {key}")

    def test_boy_group_charts_on_fixture_data(self):
        for cid, name, year in (
            ("UC_bts", "BTS", 2013), ("UC_ateez", "Ateez", 2018), ("UC_zb1", "Zerobaseone", 2023),
            ("UC_unkb", "Mystery Boys", None),
        ):
            add_channel(self.conn, cid, "kpop", name, "wikidata")
            self.conn.execute("UPDATE channels SET act_type = 'boy_group' WHERE channel_id = ?", (cid,))
            if year is not None:
                self.debut_years[name] = year
        self._song(11, "UC_bts", "BTS 'Dynamite' Official MV", [("bts_mv", 30000)])
        self._song(12, "UC_ateez", "ATEEZ 'BOUNCY' Official MV", [("ateez_a", 13000)])
        self._song(13, "UC_ateez", "ATEEZ 'WONDERLAND' Official MV", [("ateez_b", 12500)])
        self._song(14, "UC_zb1", "ZEROBASEONE 'In Bloom' MV", [("zb1_mv", 16000)])
        self._song(15, "UC_unkb", "Mystery Boys 'Debut' MV", [("unkb_mv", 50000)])
        self._song(16, "UC_skz", "Stray Kids 'MIROH' M/V", [("skz_b", 11000)])
        self.conn.commit()
        top10 = charts.compute_chart("kpop_4th_gen_boy_group_top10")
        self.assertEqual([r["id"] for r in top10], ["skz_mv", "ateez_a", "ateez_b", "skz_b"])
        top_each = charts.compute_chart("kpop_4th_gen_boy_group_top_song_each")
        self.assertEqual([r["id"] for r in top_each], ["skz_mv", "ateez_a"])

    def test_charts_yaml_definition_validation_and_repository_entry(self):
        defn = charts.load_definition("kpop_4th_gen_girl_group_top10")
        self.assertEqual(defn["genre"], "kpop")
        self.assertEqual(defn["metric"], "cumulative")
        self.assertEqual(defn["act_category"], "girl_group")
        self.assertEqual(defn["generation"], "4th_gen")
        self.assertIs(defn["ranked"], True)
        self.assertEqual(defn["limit"], 10)
        self.assertEqual(defn["style"], "style_shorts_ranked.json")
        self.assertEqual(defn["clip_duration"], 5.2)
        self.assertEqual(defn["header_title"], "4TH GEN GIRL GROUPS")
        self.assertEqual(defn["header_subtitle"], "TOP 10")
        self.assertEqual(defn["playback_order"], "reverse")
        self.assertEqual(youtube_upload.default_chart_description_intro("kpop_4th_gen_girl_group_top10"), "")

        bad_path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "charts.yaml"
        bad_path.write_text(
            textwrap.dedent(
                """
                - name: bad_gen
                  genre: kpop
                  metric: cumulative
                  generation: 9th_gen
                  limit: 10
                """
            ),
            encoding="utf-8",
        )
        with mock.patch.object(charts, "CHARTS_FILE", bad_path):
            with self.assertRaisesRegex(ValueError, "generation"):
                charts.load_definition("bad_gen")

    def test_generation_act_top20_repository_entries(self):
        for generation in ("3rd_gen", "4th_gen", "5th_gen"):
            for category in ("girl_group", "boy_group"):
                name = f"kpop_{generation}_{category}_acts_top20"
                with self.subTest(name=name):
                    defn = charts.load_definition(name)
                    self.assertEqual(defn["genre"], "kpop")
                    self.assertEqual(defn["metric"], "cumulative")
                    self.assertIsNone(defn["window_days"])
                    self.assertEqual(defn["act_category"], category)
                    self.assertEqual(defn["generation"], generation)
                    self.assertEqual(defn["entity"], "act")
                    self.assertIs(defn["ranked"], True)
                    self.assertEqual(defn["limit"], 20)
                    self.assertEqual(defn["clip_duration"], 15.0)
                    self.assertEqual(defn["style"], "style_gen_acts.json")
                    self.assertTrue(charts.resolve_style_path(defn["style"]).is_file())
                    self.assertEqual(defn["playback_order"], "reverse")
                    self.assertEqual(defn["thumbnail_hero"], "top")
                    self.assertEqual(youtube_upload.default_chart_description_intro(name), "")


if __name__ == "__main__":
    unittest.main()
