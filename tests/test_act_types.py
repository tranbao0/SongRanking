"""
Offline unit tests for channel act_type schema, Wikidata wbgetentities
classification, curated YAML overrides, and sync-act-types wiring.

No test reaches the network.
"""

import io
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest import mock

import requests
import yaml

from .context import add_channel, make_db

import run
from registry import db, discovery
from registry.providers import wikidata


def _claim(qid: str, *, rank: str = "normal") -> dict:
    return {
        "rank": rank,
        "mainsnak": {
            "snaktype": "value",
            "datavalue": {"type": "wikibase-entityid", "value": {"id": qid}},
        },
    }


def _entity(
    qid: str,
    *,
    p31: list[str] | None = None,
    p21: list[str] | None = None,
    p527: list[str] | None = None,
    extra_claims: dict | None = None,
    redirects: dict | None = None,
) -> dict:
    claims: dict[str, list[dict]] = {}
    if p31:
        claims["P31"] = [_claim(x) for x in p31]
    if p21:
        claims["P21"] = [_claim(x) for x in p21]
    if p527:
        claims["P527"] = [_claim(x) for x in p527]
    if extra_claims:
        for prop, stmts in extra_claims.items():
            claims.setdefault(prop, []).extend(stmts)
    ent = {"id": qid, "claims": claims}
    if redirects:
        ent["redirects"] = redirects
    return ent


def _mock_wbgetentities_response(entities: dict[str, dict]) -> mock.Mock:
    resp = mock.Mock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {"entities": entities}
    return resp


class ActTypeDbSchemaTest(unittest.TestCase):
    def test_valid_act_types_constant(self):
        self.assertEqual(
            db.VALID_ACT_TYPES,
            frozenset({"girl_group", "boy_group", "coed_group", "female_solo", "male_solo"}),
        )

    def test_fresh_db_has_nullable_act_type_column(self):
        conn = make_db()
        self.addCleanup(conn.close)
        columns = {row["name"]: row for row in conn.execute("PRAGMA table_info(channels)")}
        self.assertIn("act_type", columns)
        self.assertEqual(columns["act_type"]["notnull"], 0)

    def test_migration_adds_act_type_to_legacy_db_and_is_idempotent(self):
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        self.addCleanup(conn.close)
        conn.execute("""
            CREATE TABLE channels (
                channel_id TEXT PRIMARY KEY,
                genre TEXT NOT NULL,
                display_name TEXT NOT NULL,
                source TEXT NOT NULL,
                source_ref TEXT,
                added_date TEXT NOT NULL
            )
        """)
        conn.execute(
            "INSERT INTO channels VALUES ('UC_1', 'kpop', 'BTS', 'wikidata', 'Q13580495', '2026-01-01')"
        )
        conn.commit()

        for _ in range(3):
            db._apply_schema(conn)

        columns = {row["name"] for row in conn.execute("PRAGMA table_info(channels)")}
        self.assertIn("act_type", columns)
        row = conn.execute("SELECT act_type FROM channels WHERE channel_id = 'UC_1'").fetchone()
        self.assertIsNone(row["act_type"])

    def test_set_channel_act_types_updates_clears_and_rejects_invalid_values(self):
        conn = make_db()
        self.addCleanup(conn.close)
        add_channel(conn, "UC_a", "kpop", "Act A")
        add_channel(conn, "UC_b", "kpop", "Act B")
        add_channel(conn, "UC_j", "jpop", "Act J")
        conn.commit()

        def _query_act_types(genre=None):
            if genre is None:
                rows = conn.execute("SELECT channel_id, act_type FROM channels")
            else:
                rows = conn.execute(
                    "SELECT channel_id, act_type FROM channels WHERE genre = ?",
                    (genre,),
                )
            return {row["channel_id"]: row["act_type"] for row in rows}

        db.set_channel_act_types(conn, [("UC_a", "girl_group")])
        db.set_channel_act_types(conn, [("UC_b", "male_solo"), ("UC_j", "female_solo")])
        conn.commit()

        self.assertEqual(
            _query_act_types(genre="kpop"),
            {"UC_a": "girl_group", "UC_b": "male_solo"},
        )
        self.assertEqual(
            _query_act_types(),
            {"UC_a": "girl_group", "UC_b": "male_solo", "UC_j": "female_solo"},
        )

        # None clears the act_type cleanly.
        db.set_channel_act_types(conn, [("UC_a", None)])
        self.assertIsNone(_query_act_types(genre="kpop")["UC_a"])

        # Invalid act_type raises ValueError before mutating any row.
        with self.assertRaises(ValueError):
            db.set_channel_act_types(conn, [("UC_a", "boy_group"), ("UC_b", "invalid_type")])
        self.assertIsNone(_query_act_types(genre="kpop")["UC_a"])
        self.assertEqual(_query_act_types(genre="kpop")["UC_b"], "male_solo")


class WikidataFetchActTypesTest(unittest.TestCase):
    def test_empty_and_invalid_qids_make_no_http_calls(self):
        with mock.patch.object(wikidata.requests, "get", side_effect=AssertionError("must not call HTTP")):
            self.assertEqual(wikidata.fetch_act_types([]), {})
            self.assertEqual(wikidata.fetch_act_types(["", "  ", "not-a-qid", "123"]), {})

    def test_classifies_q5_human_soloists_and_skips_untyped_humans(self):
        entities = {
            "Q1": _entity("Q1", p31=["Q5"], p21=["Q6581072"]),
            "Q2": _entity("Q2", p31=["Q5"], p21=["Q6581097"]),
            "Q3": _entity("Q3", p31=["Q5"], p21=["Q1052281"]),
            "Q4": _entity("Q4", p31=["Q5"], p21=["Q2449503"]),
            "Q5_UNKNOWN": _entity("Q5_UNKNOWN", p31=["Q5"]),
        }
        with mock.patch.object(
            wikidata.requests, "get", return_value=_mock_wbgetentities_response(entities)
        ) as get:
            result = wikidata.fetch_act_types(["Q1", "Q2", "Q3", "Q4", "Q500"])

        self.assertEqual(
            result,
            {
                "Q1": "female_solo",
                "Q2": "male_solo",
                "Q3": "female_solo",
                "Q4": "male_solo",
            },
        )
        self.assertEqual(get.call_count, 1)
        self.assertEqual(get.call_args.args[0], wikidata.WIKIDATA_API_ENDPOINT)
        self.assertEqual(get.call_args.kwargs["params"]["action"], "wbgetentities")
        self.assertIn("SongRankingBot", get.call_args.kwargs["headers"]["User-Agent"])

    def test_classifies_groups_via_p31_and_group_p21(self):
        entities = {
            "Q10": _entity("Q10", p31=["Q641066"]),
            "Q11": _entity("Q11", p31=["Q11446438"]),
            "Q12": _entity("Q12", p31=["Q109289221"]),
            "Q13": _entity("Q13", p31=["Q216337"]),
            "Q14": _entity("Q14", p31=["Q11578153"]),
            "Q15": _entity("Q15", p31=["Q28503947"]),
            "Q16": _entity("Q16", p31=["Q215380"], p21=["Q6581072"]),
            "Q17": _entity("Q17", p31=["Q215380"], p21=["Q6581097"]),
            "Q18": _entity("Q18", p31=["Q215380"], p21=["Q6581072", "Q6581097"]),
            "Q19": {"id": "Q19", "missing": ""},
        }
        with mock.patch.object(
            wikidata.requests, "get", return_value=_mock_wbgetentities_response(entities)
        ):
            result = wikidata.fetch_act_types([f"Q{i}" for i in range(10, 20)])

        self.assertEqual(
            result,
            {
                "Q10": "girl_group",
                "Q11": "girl_group",
                "Q12": "girl_group",
                "Q13": "boy_group",
                "Q14": "boy_group",
                "Q15": "coed_group",
                "Q16": "girl_group",
                "Q17": "boy_group",
                "Q18": "coed_group",
            },
        )

    def test_classifies_groups_via_p527_member_genders_ignoring_deprecated(self):
        group_entities = {
            "Q100": _entity("Q100", p31=["Q215380"], p527=["Q201", "Q202"]),
            "Q101": _entity("Q101", p31=["Q215380"], p527=["Q203", "Q204"]),
            "Q102": _entity("Q102", p31=["Q215380"], p527=["Q201", "Q203"]),
            "Q103": _entity(
                "Q103",
                p31=["Q215380"],
                extra_claims={"P527": [_claim("Q201"), _claim("Q203", rank="deprecated")]},
            ),
            "Q104": _entity("Q104", p31=["Q215380"], p527=["Q299"]),
        }
        member_entities = {
            "Q201": _entity("Q201", p31=["Q5"], p21=["Q6581072"]),
            "Q202": _entity("Q202", p31=["Q5"], p21=["Q6581072"]),
            "Q203": _entity("Q203", p31=["Q5"], p21=["Q6581097"]),
            "Q204": _entity("Q204", p31=["Q5"], p21=["Q6581097"]),
            "Q299": _entity("Q299", p31=["Q5"]),
        }
        with mock.patch.object(
            wikidata.requests,
            "get",
            side_effect=[
                _mock_wbgetentities_response(group_entities),
                _mock_wbgetentities_response(member_entities),
            ],
        ) as get:
            result = wikidata.fetch_act_types(["Q100", "Q101", "Q102", "Q103", "Q104"])

        self.assertEqual(
            result,
            {
                "Q100": "girl_group",
                "Q101": "boy_group",
                "Q102": "coed_group",
                "Q103": "girl_group",
            },
        )
        self.assertEqual(get.call_count, 2)

    def test_batches_more_than_50_qids_and_handles_redirects_and_retries(self):
        qids = [f"Q{i}" for i in range(1, 121)]
        seen_batch_sizes = []
        attempts = {"n": 0}

        def _fake_get(url, *, params=None, headers=None, timeout=None):
            self.assertEqual(url, wikidata.WIKIDATA_API_ENDPOINT)
            batch = params["ids"].split("|")
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise requests.ConnectionError("transient blip")
            seen_batch_sizes.append(len(batch))
            entities = {}
            for q in batch:
                if q == "Q1":
                    entities["Q9999"] = _entity(
                        "Q9999",
                        p31=["Q641066"],
                        redirects={"from": "Q1", "to": "Q9999"},
                    )
                else:
                    entities[q] = _entity(q, p31=["Q216337"])
            return _mock_wbgetentities_response(entities)

        with mock.patch.object(wikidata.requests, "get", side_effect=_fake_get), \
             mock.patch.object(wikidata.time, "sleep"):
            result = wikidata.fetch_act_types(qids)

        self.assertEqual(seen_batch_sizes, [50, 50, 20])
        self.assertEqual(len(result), 120)
        self.assertEqual(result["Q1"], "girl_group")
        self.assertEqual(result["Q120"], "boy_group")


class CuratedYamlValidationTest(unittest.TestCase):
    def test_kpop_act_types_yaml_schema_and_valid_values(self):
        path = discovery.CHANNELS_DIR / "kpop_act_types.yaml"
        self.assertTrue(path.is_file(), f"Missing {path}")
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.assertIsInstance(raw, dict)
        allowed = {"channels", "acts", "aliases", "parent_act", "debut_years", "external_acts"}
        self.assertTrue({"channels", "acts"} <= set(raw.keys()) <= allowed)
        self.assertIn("Charlie Puth", discovery.act_external_names("kpop"))

        overrides = discovery.act_type_overrides("kpop")
        self.assertEqual(set(overrides.keys()), {"channels", "acts"})
        for section in ("channels", "acts"):
            self.assertIsInstance(overrides[section], dict)
            self.assertTrue(overrides[section], f"Expected non-empty {section!r}")
            for key, act_type in overrides[section].items():
                with self.subTest(section=section, key=key):
                    self.assertTrue(key.strip())
                    self.assertIn(act_type, db.VALID_ACT_TYPES)

    def test_kpop_aliases_yaml_includes_allday_project_alias(self):
        aliases = discovery.artist_aliases("kpop")
        self.assertIn(("ADP", "ALLDAY PROJECT", ("ADP",), True), aliases)

    def test_kpop_manual_yaml_contains_verified_allday_project_channel(self):
        manual = discovery._manual_channels("kpop")
        by_id = {entry["channel_id"]: entry for entry in manual}
        self.assertIn("UCKOY4n0sv1pAPs5E4LxtSXQ", by_id)
        self.assertEqual(by_id["UCKOY4n0sv1pAPs5E4LxtSXQ"]["display_name"], "ALLDAY PROJECT")

    def test_kpop_manual_yaml_tracks_mamamoo_as_a_girl_group_artist_channel(self):
        # Wikidata tags MAMAMOO with pop, jazz and R&B but not K-pop, so the
        # genre query never returns its channel.
        manual = discovery._manual_channels("kpop")
        entry = {e["channel_id"]: e for e in manual}["UCuhAUMLzJxlP1W7mEk0_6lA"]
        self.assertEqual(entry["display_name"], "MAMAMOO")
        self.assertFalse(entry["is_shared"])
        acts = {name.lower(): act_type for name, act_type in discovery.act_type_overrides("kpop")["acts"].items()}
        self.assertEqual(acts["mamamoo"], "girl_group")


class SyncActTypesTest(unittest.TestCase):
    def setUp(self):
        self.conn = make_db(keep_open=True)
        self.addCleanup(self.conn.really_close)
        self.tmpdir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.object(discovery, "CHANNELS_DIR", self.tmpdir))

    def _insert_channel(self, channel_id, display_name, *, source="wikidata", source_ref=None, act_type=None, is_shared=0):
        self.conn.execute(
            "INSERT INTO channels "
            "(channel_id, genre, display_name, source, source_ref, added_date, is_shared, act_type) "
            "VALUES (?, 'kpop', ?, ?, ?, '2026-01-01', ?, ?)",
            (channel_id, display_name, source, source_ref, is_shared, act_type),
        )

    def _act_types(self) -> dict[str, str | None]:
        rows = self.conn.execute(
            "SELECT channel_id, act_type FROM channels WHERE genre = 'kpop'"
        )
        return {row["channel_id"]: row["act_type"] for row in rows}

    def test_curated_yaml_overrides_wikidata_and_skips_already_filled_unless_forced(self):
        (self.tmpdir / "kpop_act_types.yaml").write_text(
            "channels:\n"
            "  UC_override_id: coed_group\n"
            "acts:\n"
            "  Override By Name: girl_group\n"
            "  Manual Solo: female_solo\n",
            encoding="utf-8",
        )
        self._insert_channel("UC_override_id", "Wrong Name", source_ref="Q1", act_type="boy_group")
        self._insert_channel("UC_override_name", "Override By Name", source_ref="Q2", act_type="boy_group")
        self._insert_channel("UC_manual", "Manual Solo", source="manual", source_ref=None, act_type=None)
        self._insert_channel("UC_new_wd", "New Artist", source_ref="Q3", act_type=None)
        self._insert_channel("UC_filled_wd", "Filled Artist", source_ref="Q4", act_type="male_solo")
        self._insert_channel("UC_shared", "Manual Solo", source="manual", source_ref=None, is_shared=1)
        self.conn.commit()

        with mock.patch.object(
            discovery.wikidata,
            "fetch_act_types",
            return_value={"Q3": "boy_group", "Q4": "female_solo"},
        ) as fetch:
            stats = discovery.sync_act_types(self.conn, genre="kpop")

        # Only Q3 needed a Wikidata lookup (Q1/Q2 have curated overrides; Q4 already populated).
        fetch.assert_called_once_with(["Q3"])
        self.assertEqual(stats["updated"], 4)
        self.assertEqual(stats["from_overrides"], 3)
        self.assertEqual(stats["from_wikidata"], 1)

        actual = self._act_types()
        self.assertEqual(actual["UC_override_id"], "coed_group")
        self.assertEqual(actual["UC_override_name"], "girl_group")
        self.assertEqual(actual["UC_manual"], "female_solo")
        self.assertEqual(actual["UC_new_wd"], "boy_group")
        self.assertEqual(actual["UC_filled_wd"], "male_solo")
        self.assertIsNone(actual["UC_shared"])

        # With force=True, non-overridden Wikidata channels (Q3, Q4) are re-queried.
        with mock.patch.object(
            discovery.wikidata,
            "fetch_act_types",
            return_value={"Q3": "boy_group", "Q4": "female_solo"},
        ) as fetch_force:
            stats_force = discovery.sync_act_types(self.conn, genre="kpop", force=True)

        self.assertEqual(sorted(fetch_force.call_args.args[0]), ["Q3", "Q4"])
        self.assertEqual(stats_force["updated"], 1)
        self.assertEqual(self._act_types()["UC_filled_wd"], "female_solo")

    def test_sync_channels_hooks_incremental_backfill_only_for_null_act_types(self):
        (self.tmpdir / "kpop_act_types.yaml").write_text(
            "channels: {}\n"
            "acts:\n"
            "  Manual Act: girl_group\n",
            encoding="utf-8",
        )
        self._insert_channel("UC_existing", "Existing", source_ref="Q10", act_type="boy_group")
        self.conn.commit()

        discovered = [
            {
                "channel_id": "UC_existing", "genre": "kpop", "display_name": "Existing",
                "source": "wikidata", "source_ref": "Q10", "added_date": "2026-01-01",
            },
            {
                "channel_id": "UC_fresh", "genre": "kpop", "display_name": "Fresh",
                "source": "wikidata", "source_ref": "Q20", "added_date": "2026-01-01",
            },
            {
                "channel_id": "UC_man", "genre": "kpop", "display_name": "Manual Act",
                "source": "manual", "source_ref": None, "added_date": "2026-01-01",
            },
        ]
        with mock.patch.object(db, "get_connection", return_value=self.conn), \
             mock.patch.object(discovery, "discover_genre", return_value=discovered), \
             mock.patch.object(
                 discovery.wikidata, "fetch_act_types", return_value={"Q20": "female_solo"}
             ) as fetch:
            counts = discovery.sync_channels(["kpop"])

        self.assertEqual(counts, {"kpop": 3})
        fetch.assert_called_once_with(["Q20"])
        actual = self._act_types()
        self.assertEqual(actual["UC_existing"], "boy_group")
        self.assertEqual(actual["UC_fresh"], "female_solo")
        self.assertEqual(actual["UC_man"], "girl_group")

    def test_sync_channels_keeps_overrides_when_wikidata_act_type_fetch_fails(self):
        (self.tmpdir / "kpop_act_types.yaml").write_text(
            "channels: {}\n"
            "acts:\n"
            "  Manual Act: girl_group\n",
            encoding="utf-8",
        )
        discovered = [
            {
                "channel_id": "UC_wd", "genre": "kpop", "display_name": "WD Act",
                "source": "wikidata", "source_ref": "Q99", "added_date": "2026-01-01",
            },
            {
                "channel_id": "UC_man", "genre": "kpop", "display_name": "Manual Act",
                "source": "manual", "source_ref": None, "added_date": "2026-01-01",
            },
        ]
        with mock.patch.object(db, "get_connection", return_value=self.conn), \
             mock.patch.object(discovery, "discover_genre", return_value=discovered), \
             mock.patch.object(
                 discovery.wikidata, "fetch_act_types", side_effect=requests.ConnectionError("down")
             ):
            counts = discovery.sync_channels(["kpop"])

        self.assertEqual(counts, {"kpop": 2})
        actual = self._act_types()
        self.assertEqual(actual["UC_man"], "girl_group")
        self.assertIsNone(actual["UC_wd"])

    def test_invalid_yaml_act_types_raise_value_error(self):
        (self.tmpdir / "kpop_act_types.yaml").write_text(
            "channels:\n  UC_bad: invalid_type\n",
            encoding="utf-8",
        )
        with self.assertRaises(ValueError):
            discovery.act_type_overrides("kpop")

        (self.tmpdir / "kpop_act_types.yaml").write_text(
            "acts:\n  Some Act: null\n",
            encoding="utf-8",
        )
        with self.assertRaises(ValueError):
            discovery.act_type_overrides("kpop")

    def test_external_acts_must_be_typed_under_acts(self):
        path = self.tmpdir / "kpop_act_types.yaml"
        path.write_text('acts:\n  "Bruno Mars": male_solo\nexternal_acts:\n  - "Bruno Mars"\n', encoding="utf-8")
        self.assertEqual(discovery.act_external_names("kpop"), frozenset({"Bruno Mars"}))
        path.write_text('acts:\n  "Bruno Mars": male_solo\nexternal_acts:\n  - "Halsey"\n', encoding="utf-8")
        with self.assertRaises(ValueError):
            discovery.act_external_names("kpop")


class SyncActTypesCliTest(unittest.TestCase):
    def test_run_sync_act_types_wires_genre_and_force_and_push_reminder(self):
        tmpdir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        db_path = tmpdir / ".registry_working.db"
        self.enterContext(mock.patch.object(db, "LOCAL_WORKING_DB_PATH", db_path))
        self.enterContext(mock.patch.object(run.config, "load_env"))
        self.enterContext(mock.patch.object(run.config, "configure_console"))

        with closing(db.get_connection()) as conn:
            add_channel(conn, "UC_a", "kpop", "Artist A")
            conn.commit()

        with mock.patch("sys.argv", ["run.py", "sync-act-types", "--genre", "kpop", "--force"]), \
             mock.patch.object(
                 discovery,
                 "sync_act_types",
                 return_value={"updated": 2, "from_wikidata": 1, "from_overrides": 1, "queried_qids": 1},
             ) as sync_fn, \
             redirect_stdout(io.StringIO()) as out:
            run.main()

        self.assertEqual(sync_fn.call_count, 1)
        self.assertEqual(sync_fn.call_args.kwargs, {"genre": "kpop", "force": True})
        self.assertIn("Local working copy updated - not pushed.", out.getvalue())

        with mock.patch("sys.argv", ["run.py", "sync-act-types", "--genre", "kpop"]), \
             mock.patch.object(
                 discovery,
                 "sync_act_types",
                 return_value={"updated": 0, "from_wikidata": 0, "from_overrides": 0, "queried_qids": 0},
             ), \
             redirect_stdout(io.StringIO()) as out_noop:
            run.main()

        self.assertNotIn("Local working copy updated - not pushed.", out_noop.getvalue())


if __name__ == "__main__":
    unittest.main()
