"""
Guards discovery.sync_channels's per-genre commit and failure isolation.

Each genre commits independently and a discover_genre() failure skips only
that genre, so a Wikidata blip on a later genre does not discard earlier
genres' discovered channels or abort the run.

No test reaches the network.
"""

import unittest
from unittest import mock

import requests

from .context import make_db

from registry import catalog, db, discovery


class SyncChannelsResilienceTest(unittest.TestCase):
    def setUp(self):
        self.conn = make_db(keep_open=True)
        self.addCleanup(self.conn.really_close)
        patcher = mock.patch.object(db, "get_connection", return_value=self.conn)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _channel(self, channel_id, genre):
        return {
            "channel_id": channel_id, "genre": genre, "display_name": channel_id,
            "source": "wikidata", "source_ref": None, "added_date": "2026-01-01", "is_shared": 0,
        }

    def test_a_later_genres_failure_does_not_discard_an_earlier_genres_work(self):
        def _discover(genre):
            if genre == "jpop":
                raise requests.RequestException("boom")
            return [self._channel("UC_kpop", "kpop")]

        with mock.patch.object(discovery, "discover_genre", side_effect=_discover):
            counts = discovery.sync_channels(["kpop", "jpop"])

        self.assertEqual(counts, {"kpop": 1})
        self.assertEqual(
            [r["channel_id"] for r in self.conn.execute("SELECT channel_id FROM channels")],
            ["UC_kpop"],
        )

    def test_a_failed_genre_is_omitted_from_the_result_not_raised(self):
        with mock.patch.object(discovery, "discover_genre", side_effect=requests.RequestException("boom")):
            counts = discovery.sync_channels(["kpop"])
        self.assertEqual(counts, {})

    def test_all_genres_succeed_normally(self):
        with mock.patch.object(discovery, "discover_genre",
                                side_effect=lambda g: [self._channel(f"UC_{g}", g)]):
            counts = discovery.sync_channels(["kpop", "jpop"])
        self.assertEqual(counts, {"kpop": 1, "jpop": 1})


class WikidataRetryTest(unittest.TestCase):
    """discover_channels retries a transient failure before giving up."""

    def test_succeeds_after_a_transient_failure(self):
        from registry.providers import wikidata

        calls = {"n": 0}

        def _get(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise requests.ConnectionError("temporary")
            resp = mock.Mock()
            resp.raise_for_status.return_value = None
            resp.json.return_value = {"results": {"bindings": []}}
            return resp

        with mock.patch("registry.providers.wikidata.requests.get", side_effect=_get), \
             mock.patch("registry.providers.wikidata.time.sleep"):
            result = wikidata.discover_channels("kpop")

        self.assertEqual(result, [])
        self.assertEqual(calls["n"], 2)

    def test_raises_after_exhausting_retries(self):
        from registry.providers import wikidata

        with mock.patch("registry.providers.wikidata.requests.get",
                         side_effect=requests.ConnectionError("down")), \
             mock.patch("registry.providers.wikidata.time.sleep"):
            with self.assertRaises(requests.ConnectionError):
                wikidata.discover_channels("kpop")


class WikidataLabelTest(unittest.TestCase):
    def _response(self, bindings):
        response = mock.Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"results": {"bindings": bindings}}
        return response

    def _row(self, qid, label):
        return {
            "artist": {"value": f"http://www.wikidata.org/entity/{qid}"},
            "artistLabel": {"value": label},
            "youtubeChannel": {"value": f"UC_{qid}"},
        }

    def test_resolves_qid_label_using_first_language_tag(self):
        from registry.providers import wikidata
        main = self._response([self._row("Q1", "Q1")])
        fallback = self._response([
            {"artist": {"value": "http://www.wikidata.org/entity/Q1"},
             "label": {"value": "Zulu", "xml:lang": "zu"}},
            {"artist": {"value": "http://www.wikidata.org/entity/Q1"},
             "label": {"value": "Alpha", "xml:lang": "aa"}},
        ])
        with mock.patch.object(wikidata.requests, "get", side_effect=[main, fallback]) as get:
            result = wikidata.discover_channels("kpop")
        self.assertEqual(result[0]["display_name"], "Alpha")
        self.assertEqual(get.call_count, 2)

    def test_fallback_label_names_every_channel_of_the_artist(self):
        from registry.providers import wikidata
        second = self._row("Q1", "Q1")
        second["youtubeChannel"] = {"value": "UC_Q1_b"}
        main = self._response([self._row("Q1", "Q1"), second])
        fallback = self._response([
            {"artist": {"value": "http://www.wikidata.org/entity/Q1"},
             "label": {"value": "Name", "xml:lang": "id"}},
        ])
        with mock.patch.object(wikidata.requests, "get", side_effect=[main, fallback]) as get:
            result = wikidata.discover_channels("kpop")
        self.assertEqual([c["display_name"] for c in result], ["Name", "Name"])
        self.assertEqual(get.call_count, 2)

    def test_skips_fallback_when_labels_exist(self):
        from registry.providers import wikidata
        with mock.patch.object(wikidata.requests, "get", return_value=self._response([
            self._row("Q1", "Artist")
        ])) as get:
            result = wikidata.discover_channels("kpop")
        self.assertEqual(result[0]["display_name"], "Artist")
        self.assertEqual(get.call_count, 1)

    def test_query_requires_genre_country_language_group_or_wiki_anchor(self):
        from registry.providers import wikidata
        seen_queries = {}
        for genre in ("kpop", "jpop"):
            with mock.patch.object(wikidata.requests, "get", return_value=self._response([])) as get:
                wikidata.discover_channels(genre)
            seen_queries[genre] = get.call_args.kwargs["params"]["query"]

        for genre, country, lang, wiki in (
            ("kpop", "wd:Q884", "wd:Q9176", "https://ko.wikipedia.org/"),
            ("jpop", "wd:Q17", "wd:Q5287", "https://ja.wikipedia.org/"),
        ):
            query = seen_queries[genre]
            self.assertIn("FILTER(", query)
            self.assertIn(country, query)
            self.assertIn(lang, query)
            self.assertIn("wdt:P463/wdt:P495", query)
            self.assertIn(wiki, query)


class ManualChannelFlagsTest(unittest.TestCase):
    def setUp(self):
        self.conn = make_db(keep_open=True)
        self.addCleanup(self.conn.really_close)

    def test_kpop_manual_and_exclude_yaml_sync_expected_flags(self):
        with mock.patch.object(db, "get_connection", return_value=self.conn), \
             mock.patch.object(discovery.wikidata, "discover_channels", return_value=[]):
            discovery.sync_channels(["kpop"])

        rows = {
            r["channel_id"]: (
                r["display_name"],
                r["is_shared"],
                r["require_confirmed_artist"],
                r["open_distributor"],
            )
            for r in self.conn.execute(
                "SELECT channel_id, display_name, is_shared, require_confirmed_artist, open_distributor "
                "FROM channels"
            )
        }

        gated_curated = {
            "UC3IZKseVpdzPSBaWxBxundA": "HYBE LABELS",
            "UC5BMQOsAB8hKUyHu9KI6yig": "KBS WORLD TV",
            "UCesY-UN9tgibpFJ-lw3y_1A": "Music Universe K-909",
            "UCZECMCJJJE47ei170XCXgdA": "FNCEnt",
        }
        for cid, name in gated_curated.items():
            self.assertEqual(rows.get(cid), (name, 1, 1, 0), cid)

        gated_open_distributors = {
            "UCLvhr40dgoBcV4XBlOhauNw": "Warner Music Korea",
            "UCpmctTnUfbeoycGhieZQAmw": "DanalEntertainment",
            "UCnhZuoNcL89qNax7YlWvavQ": "Mirrorball Music",
            "UCNS7BQ7gEJxTbEDsffsGqkg": "POCLANOS",
        }
        for cid, name in gated_open_distributors.items():
            self.assertEqual(rows.get(cid), (name, 1, 1, 1), cid)

        open_distributors = {
            "UCweOkPb1wVVH0Q0Tlj4a5Pw": "1theK",
            "UC_pwIXKXNm5KGhdEVzmY60A": "Stone Music Entertainment",
            "UCd-OrgPLrnQiQBcq19j5oEQ": "GENIE MUSIC",
            "UC9PVYlrwFSlqG7w8TDsqRvQ": "SUPER SOUND Bugs!",
            "UCxOZuUWuWhnsJqnlTcLlSYg": "VLENDING",
        }
        for cid, name in open_distributors.items():
            self.assertEqual(rows.get(cid), (name, 1, 0, 1), cid)

        curated_shared = {
            "UCEf_Bc-KVd7onSeifS3py9g": "SMTOWN",
            "UCaO6TYtlC8U5ttz62hTrZgg": "JYP Entertainment",
            "UCYDmx2Sfpnaxg488yBpZIGg": "Starship Entertainment",
            "UCQdq-lqPEq_yZ_wP_kuVB9Q": "KQ ENTERTAINMENT",
            "UC3lz95UPhKJW1aS3_za6SuQ": "Cube Entertainment",
            "UCoQIdt0bWPv3-_xuybJvTjQ": "Woollim Entertainment",
            "UCwW6D9G9hegNPKYrQ0zivvQ": "Antenna",
            "UCg8ZzloDPTrOiGztK0C9txQ": "THEBLACKLABEL",
            "UCAkWpyeieFjzS7GzSJMArhQ": "Brand New Music",
            "UCprCY6XHC6L0kFJb4zeiCwQ": "AMOEBACULTURE",
            "UCW5gbSGTGIukUDsPt2sdhGw": "AOMG",
            "UCFAvMvIqZA7sAKOD4Dz1V3A": "Mystic Story",
            "UC6YMr57knEIYXOOKMmYAFXQ": "BPM Entertainment",
            "UCBEu7Q6arDR7GdfnwBL2AUw": "HIGH UP Entertainment",
            "UC4Rt2GpPPCr6IEhm1Jt967A": "RBW",
            "UCDXkn3VPpnQzWN6Xx3OgVQQ": "DSPmedia",
            "UCQi67q4kGdmnJaRzX81uK5g": "YG Entertainment",
        }
        for cid, name in curated_shared.items():
            self.assertEqual(rows.get(cid), (name, 1, 0, 0), cid)

        expected_open_ids = set(gated_open_distributors) | set(open_distributors)
        actual_open_ids = {cid for cid, vals in rows.items() if vals[3] == 1}
        self.assertEqual(actual_open_ids, expected_open_ids)

        self.assertEqual(rows.get("UChXC6ok0LaZIpf-50SIFf0Q"), ("ARTMS", 0, 0, 0))
        self.assertNotIn("UCkN6oIPrS-ovf5AU9BD7KCg", rows)

        excluded = discovery._excluded_channel_ids("kpop")
        for cid in ("UCpoVBgMggBOwAe9SDo4S_Og", "UCTv63hdYuhVyORy6r4HdEEw", "UCqq-ovGE01ErlXakPihhKDA"):
            self.assertIn(cid, excluded)

    def test_kpop_manual_videos_yaml_syncs_channel_display_names_and_bruno_mars_pin(self):
        with mock.patch.object(db, "get_connection", return_value=self.conn), \
             mock.patch.object(discovery.wikidata, "discover_channels", return_value=[]):
            discovery.sync_channels(["kpop"])

        rows = {
            r["channel_id"]: (
                r["display_name"],
                r["source"],
                r["is_shared"],
                r["require_confirmed_artist"],
                r["open_distributor"],
            )
            for r in self.conn.execute(
                "SELECT channel_id, display_name, source, is_shared, require_confirmed_artist, open_distributor "
                "FROM channels"
            )
        }
        self.assertEqual(
            rows.get("UCnLuLSV-Oi0ctqjxGgxFlmg"),
            ("Sony Pictures Animation", "manual_video", 0, 0, 0),
        )
        self.assertEqual(
            rows.get("UCoUM-UJ7rirJYP8CQ0EIaHA"),
            ("Bruno Mars", "manual_video", 0, 0, 0),
        )

        pinned_by_id = {entry["video_id"]: entry for entry in discovery.manual_videos("kpop")}
        self.assertIn("8Ebqe2Dbzls", pinned_by_id)
        bruno = pinned_by_id["8Ebqe2Dbzls"]
        self.assertEqual(bruno["channel_id"], "UCoUM-UJ7rirJYP8CQ0EIaHA")
        self.assertEqual(bruno["channel_display_name"], "Bruno Mars")
        self.assertEqual(bruno["artist"], "Rosé")

    def test_kpop_manual_and_manual_videos_sync_collaborator_channels_and_preserve_bts_wikidata(self):
        wikidata_rows = [
            {
                "channel_id": "UCLkAepWjdylmXSltofFvsYQ",
                "genre": "kpop",
                "display_name": "BTS",
                "source": "wikidata",
                "source_ref": "Q13580495",
                "added_date": "2026-01-01",
            },
            {
                "channel_id": "UC35HKvKYPkri4Grd5KXl3wQ",
                "genre": "kpop",
                "display_name": "Lisa",
                "source": "wikidata",
                "source_ref": "Q26707663",
                "added_date": "2026-01-01",
            },
        ]
        with mock.patch.object(db, "get_connection", return_value=self.conn), \
             mock.patch.object(discovery.wikidata, "discover_channels", return_value=wikidata_rows):
            discovery.sync_channels(["kpop"])

        rows = {
            r["channel_id"]: (
                r["display_name"],
                r["source"],
                r["is_shared"],
                r["require_confirmed_artist"],
                r["open_distributor"],
            )
            for r in self.conn.execute(
                "SELECT channel_id, display_name, source, is_shared, require_confirmed_artist, open_distributor "
                "FROM channels"
            )
        }

        self.assertEqual(rows.get("UC6-BgjsBa5R3PZQ_kZ8hKPg"), ("Lisa", "manual", 0, 0, 0))
        self.assertEqual(rows.get("UClOZoLNwJVdNzkEhzeevBSA"), ("ZICO", "manual", 0, 0, 0))
        self.assertEqual(rows.get("UCTk7wEWFxDGd1p1BUnUBINg"), ("KOZ Entertainment", "manual", 1, 0, 0))
        self.assertEqual(rows.get("UCLkAepWjdylmXSltofFvsYQ"), ("BTS", "wikidata", 0, 0, 0))

        expected_manual_video_channels = {
            "UC0WP5P-ufpRfjbNrmOWwLBQ": "The Weeknd",
            "UCF_fDSgPpBQuh1MsUTgIARQ": "TheWeekndVEVO",
            "UC2t5bjwHdUX4vM2g8TRDq5g": "League of Legends",
            "UCpcTrCXblq78GZrTUTLWeBw": "FIFA",
            "UCwppdrjsBPAZg5_cUwQjfMQ": "Charlie Puth",
            "UCDPM_n1atn2ijUwHd0NNRQw": "Coldplay",
            "UC-J-KZfRV8c13fOCkhXdLiQ": "Dua Lipa",
            "UC1oPBUWifc0QOOY8DEKhLuQ": "avex",
            "UCGkSXL5saM8y3VvJD_PdMFQ": "DJSnakeVEVO",
        }
        for cid, name in expected_manual_video_channels.items():
            self.assertEqual(rows.get(cid), (name, "manual_video", 0, 0, 0), cid)

        _, channels_by_genre = catalog._confirmed_artists(self.conn)
        self.assertEqual(
            set(channels_by_genre["kpop"]["Lisa"]),
            {"UC35HKvKYPkri4Grd5KXl3wQ", "UC6-BgjsBa5R3PZQ_kZ8hKPg"},
        )

    def test_apply_manual_shared_flags_updates_require_confirmed_artist_and_migrates_legacy_db(self):
        import sqlite3

        legacy = sqlite3.connect(":memory:")
        self.addCleanup(legacy.close)
        legacy.execute("""
            CREATE TABLE channels (
                channel_id TEXT PRIMARY KEY, genre TEXT, display_name TEXT,
                source TEXT, source_ref TEXT, added_date TEXT,
                is_shared INTEGER NOT NULL DEFAULT 0
            )
        """)
        legacy.execute(
            "INSERT INTO channels VALUES ('UC3IZKseVpdzPSBaWxBxundA', 'kpop', 'HYBE LABELS', "
            "'manual', NULL, '2026-01-01', 1)"
        )
        legacy.execute(
            "INSERT INTO channels VALUES ('UC_pwIXKXNm5KGhdEVzmY60A', 'kpop', 'Stone Music Entertainment', "
            "'manual', NULL, '2026-01-01', 0)"
        )

        changed = discovery.apply_manual_shared_flags(legacy, ["kpop"])
        self.assertEqual(changed, 2)
        flags = {
            r[0]: (r[1], r[2], r[3])
            for r in legacy.execute(
                "SELECT channel_id, is_shared, require_confirmed_artist, open_distributor FROM channels"
            )
        }
        self.assertEqual(flags, {
            "UC3IZKseVpdzPSBaWxBxundA": (1, 1, 0),
            "UC_pwIXKXNm5KGhdEVzmY60A": (1, 0, 1),
        })
        self.assertEqual(discovery.apply_manual_shared_flags(legacy, ["kpop"]), 0)

    def test_excluded_artists_loads_kpop_yaml_and_supports_string_and_dict_entries(self):
        import tempfile
        from pathlib import Path

        kpop_excluded = discovery.excluded_artists("kpop")
        for expected in (
            ("Bancha Bara", ("Bancha Bara", "반차바라")),
            ("BANDEROUS", ("BANDEROUS", "밴더러스")),
            ("SENTIMENTAL SQUAD", ("SENTIMENTAL SQUAD", "감성단속반")),
            ("BARA", ("BARA",)),
        ):
            self.assertIn(expected, kpop_excluded)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            (tmp / "testgenre_exclude_artists.yaml").write_text(
                "- Solo Name\n"
                "- name: Dict Default\n"
                "- name: Custom Terms\n"
                "  match:\n"
                "    - Custom Terms\n"
                "    - 커스텀\n"
                "    - '   '\n"
                "- '   '\n"
                "- name: ''\n"
                "  match:\n"
                "    - Ignored\n",
                encoding="utf-8",
            )
            with mock.patch.object(discovery, "CHANNELS_DIR", tmp):
                self.assertEqual(
                    discovery.excluded_artists("testgenre"),
                    [
                        ("Solo Name", ("Solo Name",)),
                        ("Dict Default", ("Dict Default",)),
                        ("Custom Terms", ("Custom Terms", "커스텀")),
                    ],
                )


if __name__ == "__main__":
    unittest.main()
