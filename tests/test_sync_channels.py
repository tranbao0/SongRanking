"""
Guards discovery.sync_channels's per-genre commit and failure isolation.

Each genre commits independently and a discover_genre() failure skips only
that genre, so a Wikidata blip on a later genre does not discard earlier
genres' discovered channels or abort the run.

No test reaches the network.
"""

import json
import sqlite3
import subprocess
import tempfile
import threading
import unittest
from datetime import timedelta
from pathlib import Path
from unittest import mock

import requests

from .context import add_channel, add_video, make_db

from registry import catalog, db, discovery, song_grouping
from shared import api_budget, metadata, shutdown, youtube_api
from shared.dates import today_kst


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
    def setUp(self):
        from registry.providers import wikidata
        patcher = mock.patch.object(wikidata, "fetch_native_names", return_value={})
        patcher.start()
        self.addCleanup(patcher.stop)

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
            "UCEIi7zFR_wE23jFncVtd6-A": "STUDIO CHOOM [스튜디오 춤]",
            "UCqq-ovGE01ErlXakPihhKDA": "1theK Originals",
            "UCtCiO5t2voB14CmZKTkIzPQ": "dingo music",
            "UCB9e3pof1o83aa0kkaoeJGA": "it's Live",
            "UCbD8EppRX3ZwJSou-TVo90A": "Mnet K-POP",
            "UCS_hnpJLQTvBkqALgapi_4g": "SBS KPOP",
            "UCe52oeb7Xv_KaJsEzcKXJJg": "MBCkpop",
            "UCeLPm9yH_a_QH8n6445G-Ow": "KBS Kpop",
            "UCTQVIXvcHrR9jYoJ6qaBAow": "M2",
            "UC3Ea2-Ut3navgOlTfoq790g": "fantagio",
            "UCn-SYb1TUz-1itK_uz4imUA": "A2O WORLD",
            "UC7F_AKQ44cowz9q5WXJPoLA": "AT AREA",
            "UCve0b6qhfxTpKeqzZ4u0MjQ": "TOON STUDIO",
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
        for cid in ("UCpoVBgMggBOwAe9SDo4S_Og", "UCTv63hdYuhVyORy6r4HdEEw"):
            self.assertIn(cid, excluded)
        self.assertNotIn("UCqq-ovGE01ErlXakPihhKDA", excluded)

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
             mock.patch.object(discovery.wikidata, "discover_channels", return_value=wikidata_rows), \
             mock.patch.object(
                 discovery.wikidata,
                 "fetch_act_types",
                 return_value={"Q13580495": "boy_group", "Q26707663": "female_solo"},
             ):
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


class _FakeHttpResp:
    def __init__(self, status):
        self.status = status
        self.reason = "err"


def _http_error(status, reason_detail):
    err = catalog.HttpError(_FakeHttpResp(status), b"{}")
    err.error_details = [{"reason": reason_detail}]
    return err


def _playlist_item(video_id, title, published_at):
    return {
        "snippet": {
            "resourceId": {"videoId": video_id},
            "title": title,
            "publishedAt": published_at,
        }
    }


def _playlist_client(pages):
    calls = []

    def _list(part=None, playlistId=None, maxResults=50, pageToken=None):
        calls.append((playlistId, pageToken))
        page = pages[(playlistId, pageToken)]
        if isinstance(page, Exception):
            raise page
        if callable(page):
            page = page()
        return mock.Mock(execute=mock.Mock(return_value=page))

    youtube = mock.Mock()
    youtube.playlistItems.return_value.list = _list
    return youtube, calls


class ConfirmedArtistDigestSchemaTest(unittest.TestCase):
    def test_migration_adds_confirmed_artist_digest_idempotently_to_legacy_db(self):
        legacy = sqlite3.connect(":memory:")
        legacy.row_factory = sqlite3.Row
        self.addCleanup(legacy.close)
        legacy.executescript("""
            CREATE TABLE channels (
                channel_id TEXT PRIMARY KEY,
                genre TEXT NOT NULL,
                display_name TEXT NOT NULL,
                source TEXT NOT NULL,
                source_ref TEXT,
                added_date TEXT NOT NULL,
                is_shared INTEGER NOT NULL DEFAULT 0,
                require_confirmed_artist INTEGER NOT NULL DEFAULT 0,
                open_distributor INTEGER NOT NULL DEFAULT 0,
                last_catalog_sync TEXT,
                last_known_video_count INTEGER
            );
            CREATE TABLE songs (
                song_id INTEGER PRIMARY KEY AUTOINCREMENT,
                channel_id TEXT NOT NULL,
                canonical_title TEXT NOT NULL,
                grouped_at TEXT NOT NULL
            );
            CREATE TABLE videos (
                video_id TEXT PRIMARY KEY,
                channel_id TEXT NOT NULL,
                title TEXT NOT NULL,
                url TEXT NOT NULL,
                published_at TEXT NOT NULL,
                discovered_at TEXT NOT NULL
            );
            CREATE TABLE view_snapshots (
                video_id TEXT NOT NULL,
                snapshot_date TEXT NOT NULL,
                views INTEGER NOT NULL,
                PRIMARY KEY (video_id, snapshot_date)
            );
            CREATE TABLE rejected_videos (
                video_id TEXT PRIMARY KEY,
                channel_id TEXT NOT NULL,
                title TEXT NOT NULL,
                checked_at TEXT NOT NULL
            );
        """)
        legacy.execute(
            "INSERT INTO channels (channel_id, genre, display_name, source, source_ref, added_date, "
            "is_shared, require_confirmed_artist, open_distributor, last_catalog_sync, last_known_video_count) "
            "VALUES ('UC_hybe', 'kpop', 'HYBE LABELS', 'manual', NULL, '2026-01-01', 1, 1, 0, '2026-12-01', 100)"
        )
        legacy.commit()

        for _ in range(2):
            db._apply_schema(legacy)

        columns = {r["name"] for r in legacy.execute("PRAGMA table_info(channels)")}
        self.assertIn("confirmed_artist_digest", columns)
        row = legacy.execute(
            "SELECT last_known_video_count, confirmed_artist_digest FROM channels WHERE channel_id = 'UC_hybe'"
        ).fetchone()
        self.assertEqual(row["last_known_video_count"], 100)
        self.assertIsNone(row["confirmed_artist_digest"])

    def test_dump_and_load_round_trips_null_and_non_null_digests_and_legacy_dumps(self):
        src = make_db()
        self.addCleanup(src.close)
        add_channel(src, "UC_null", "kpop", "Artist A", "wikidata")
        add_channel(src, "UC_set", "kpop", "HYBE LABELS", "manual")
        digest = "a" * 64
        src.execute(
            "UPDATE channels SET is_shared = 1, require_confirmed_artist = 1, "
            "confirmed_artist_digest = ?, history_complete = 1 WHERE channel_id = 'UC_set'",
            (digest,),
        )
        src.commit()

        with tempfile.TemporaryDirectory() as tmpdir:
            dump_path = Path(tmpdir) / "channels.sql"
            db._dump_table_full(src, "channels", dump_path)

            dst = make_db()
            self.addCleanup(dst.close)
            db._load_dump_file(dst, dump_path)
            rows = {
                r["channel_id"]: r["confirmed_artist_digest"]
                for r in dst.execute("SELECT channel_id, confirmed_artist_digest FROM channels")
            }
            self.assertEqual(rows, {"UC_null": None, "UC_set": digest})
            complete = dict(dst.execute("SELECT channel_id, history_complete FROM channels").fetchall())
            self.assertEqual(complete, {"UC_null": 0, "UC_set": 1})

            legacy_dump = Path(tmpdir) / "legacy_channels.sql"
            legacy_dump.write_text(
                "INSERT INTO channels (channel_id, genre, display_name, source, source_ref, added_date, "
                "is_shared, require_confirmed_artist, open_distributor, last_catalog_sync, last_known_video_count) "
                "VALUES ('UC_old', 'kpop', 'KBS WORLD TV', 'manual', NULL, '2026-01-01', 1, 1, 0, '2026-12-01', 50);\n",
                encoding="utf-8",
            )
            legacy_dst = make_db()
            self.addCleanup(legacy_dst.close)
            db._load_dump_file(legacy_dst, legacy_dump)
            loaded = legacy_dst.execute(
                "SELECT last_known_video_count, confirmed_artist_digest, history_complete "
                "FROM channels WHERE channel_id = 'UC_old'"
            ).fetchone()
            self.assertEqual(loaded["last_known_video_count"], 50)
            self.assertEqual(loaded["history_complete"], 0)
            self.assertIsNone(loaded["confirmed_artist_digest"])


class ConfirmedArtistDigestCalculationTest(unittest.TestCase):
    def _digest_for_genre(self, conn, genre="kpop"):
        patterns, _ = catalog._confirmed_artists(conn)
        return catalog._confirmed_artist_digest(patterns.get(genre, ()))

    def test_digest_is_invariant_to_video_counts_channel_order_and_other_genres(self):
        conn_a = make_db()
        self.addCleanup(conn_a.close)
        add_channel(conn_a, "UC_bts", "kpop", "BTS", "wikidata")
        add_channel(conn_a, "UC_twice", "kpop", "Twice", "wikidata")
        conn_a.commit()

        conn_b = make_db()
        self.addCleanup(conn_b.close)
        add_channel(conn_b, "UC_twice", "kpop", "Twice", "wikidata")
        add_channel(conn_b, "UC_bts", "kpop", "BTS", "wikidata")
        add_channel(conn_b, "UC_jpop", "jpop", "Perfume", "wikidata")
        add_video(conn_b, "v1", "UC_twice", title="Twice - Song 1")
        add_video(conn_b, "v2", "UC_twice", title="Twice - Song 2")
        conn_b.commit()

        d_a = self._digest_for_genre(conn_a, "kpop")
        d_b = self._digest_for_genre(conn_b, "kpop")
        self.assertEqual(len(d_a), 64)
        self.assertEqual(d_a, d_b)

    def test_digest_changes_on_artist_alias_match_terms_and_performer_only_changes(self):
        conn = make_db()
        self.addCleanup(conn.close)
        add_channel(conn, "UC_bts", "kpop", "BTS", "wikidata")
        conn.commit()

        with mock.patch.object(discovery, "artist_aliases", return_value=[]):
            d_base = self._digest_for_genre(conn)

        with mock.patch.object(
            discovery, "artist_aliases",
            return_value=[("Jung Kook", "BTS", ("Jung Kook", "정국"), False)],
        ):
            d_with_jk = self._digest_for_genre(conn)
        self.assertNotEqual(d_base, d_with_jk)

        with mock.patch.object(
            discovery, "artist_aliases",
            return_value=[
                ("Jung Kook", "BTS", ("Jung Kook", "정국"), False),
                ("j-hope", "BTS", ("j-hope", "제이홉"), False),
                ("Jimin", "BTS", ("지민 (Jimin)",), False),
                ("Agust D", "BTS", None, False),
            ],
        ):
            d_with_more_aliases = self._digest_for_genre(conn)
        self.assertNotEqual(d_with_jk, d_with_more_aliases)

        with mock.patch.object(
            discovery, "artist_aliases",
            return_value=[("Jung Kook", "BTS", ("Jung Kook", "Jungkook", "정국"), False)],
        ):
            d_changed_terms = self._digest_for_genre(conn)
        self.assertNotEqual(d_with_jk, d_changed_terms)

        with mock.patch.object(
            discovery, "artist_aliases",
            return_value=[("Jung Kook", "BTS", ("Jung Kook", "정국"), True)],
        ):
            d_performer_only = self._digest_for_genre(conn)
        self.assertNotEqual(d_with_jk, d_performer_only)

        with mock.patch.object(discovery, "artist_aliases", return_value=[]):
            add_channel(conn, "UC_zico", "kpop", "ZICO", "manual")
            conn.commit()
            d_with_zico = self._digest_for_genre(conn)
        self.assertNotEqual(d_base, d_with_zico)


class SharedChannelConfirmedArtistBackfillTest(unittest.TestCase):
    HYBE_ID = "UC3IZKseVpdzPSBaWxBxundA"
    BTS_ID = "UCLkAepWjdylmXSltofFvsYQ"
    ZICO_ID = "UClOZoLNwJVdNzkEhzeevBSA"

    def setUp(self):
        self.conn = make_db(keep_open=True)
        self.addCleanup(self.conn.really_close)
        add_channel(self.conn, self.BTS_ID, "kpop", "BTS", "wikidata")
        add_channel(self.conn, self.HYBE_ID, "kpop", "HYBE LABELS", "manual")
        self.conn.execute(
            "UPDATE channels SET is_shared = 1, require_confirmed_artist = 1, "
            "last_known_video_count = 100 WHERE channel_id = ?",
            (self.HYBE_ID,),
        )
        add_video(
            self.conn, "vid_known_mv", self.HYBE_ID,
            title="BTS 'Butter' Official MV",
            published_at="2026-12-01T00:00:00Z",
        )
        self.conn.execute(
            "INSERT INTO rejected_videos (video_id, channel_id, title, checked_at) "
            "VALUES ('vid_known_teaser', ?, 'BTS Butter Official Teaser', '2026-12-01T00:00:00')",
            (self.HYBE_ID,),
        )
        self.conn.commit()

        patcher = mock.patch.object(db, "get_connection", return_value=self.conn)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _current_kpop_digest(self):
        patterns, _ = catalog._confirmed_artists(self.conn)
        return catalog._confirmed_artist_digest(patterns["kpop"])

    def _stored_digest(self, channel_id=None):
        cid = channel_id or self.HYBE_ID
        row = self.conn.execute(
            "SELECT confirmed_artist_digest FROM channels WHERE channel_id = ?", (cid,)
        ).fetchone()
        return row["confirmed_artist_digest"]

    def _base_pages(self):
        return {
            ("PL_hybe", None): {
                "items": [
                    _playlist_item("vid_known_mv", "BTS 'Butter' Official MV", "2026-12-01T00:00:00Z"),
                    _playlist_item("vid_known_teaser", "BTS Butter Official Teaser", "2026-11-30T00:00:00Z"),
                ],
                "nextPageToken": "p2",
            },
            ("PL_hybe", "p2"): {
                "items": [
                    _playlist_item(
                        "vid_zico_spot",
                        "ZICO (지코) 'SPOT! (feat. JENNIE)' Official MV",
                        "2024-04-26T00:00:00Z",
                    ),
                    _playlist_item(
                        "vid_jk_seven",
                        "정국 (Jung Kook) 'Seven (feat. Latto)' Official MV",
                        "2023-07-14T00:00:00Z",
                    ),
                    _playlist_item(
                        "vid_jhope_cns",
                        "j-hope 'Chicken Noodle Soup (feat. Becky G)' Official MV",
                        "2019-09-27T00:00:00Z",
                    ),
                    _playlist_item(
                        "vid_unrelated",
                        "Unknown Indie Act 'Random Song' Official MV",
                        "2024-01-01T00:00:00Z",
                    ),
                ],
            },
        }

    def _sync_hybe(self, pages, video_count, *, published_after=None, details_side_effect=None):
        youtube, calls = _playlist_client(pages)
        fetched_details = []

        def _fake_details(yt, video_ids):
            fetched_details.extend(video_ids)
            if details_side_effect is not None:
                return details_side_effect(yt, video_ids)
            return {
                vid: {"duration": 200, "tags": [], "contains_synthetic_media": False, "description": ""}
                for vid in video_ids
            }

        with mock.patch.object(catalog, "get_client", return_value=youtube), \
             mock.patch.object(catalog, "_prefetch_channel_statuses",
                               return_value={self.HYBE_ID: ("PL_hybe", video_count)}), \
             mock.patch.object(catalog, "_fetch_video_details", side_effect=_fake_details), \
             mock.patch.object(discovery, "manual_videos", return_value=[]), \
             mock.patch.object(song_grouping, "call_gemini", side_effect=AssertionError("AI must not run")):
            added = catalog.sync_videos([self.HYBE_ID], published_after=published_after, use_ai=False)
        return added, calls, fetched_details

    def test_backfill_rescues_aliases_and_new_artists_with_steady_state_skip(self):
        initial_digest = self._current_kpop_digest()
        added, calls, fetched = self._sync_hybe(self._base_pages(), video_count=100)

        self.assertEqual(added, 2)
        self.assertEqual(calls, [("PL_hybe", None), ("PL_hybe", "p2")])
        self.assertEqual(fetched, ["vid_jk_seven", "vid_jhope_cns"])
        self.assertEqual(self._stored_digest(), initial_digest)

        anchors = dict(self.conn.execute(
            "SELECT v.video_id, s.channel_id FROM videos v JOIN songs s ON s.song_id = v.song_id"
        ))
        self.assertEqual(anchors, {"vid_jk_seven": self.BTS_ID, "vid_jhope_cns": self.BTS_ID})

        rejected_ids = {r["video_id"] for r in self.conn.execute("SELECT video_id FROM rejected_videos")}
        self.assertEqual(rejected_ids, {"vid_known_teaser"})
        self.assertNotIn("vid_zico_spot", rejected_ids)
        self.assertNotIn("vid_unrelated", rejected_ids)

        added2, calls2, fetched2 = self._sync_hybe(self._base_pages(), video_count=100)
        self.assertEqual(added2, 0)
        self.assertEqual(calls2, [])
        self.assertEqual(fetched2, [])

        pages_with_new = self._base_pages()
        pages_with_new[("PL_hybe", None)]["items"].insert(
            0,
            _playlist_item("vid_bts_new", "BTS 'Dynamite' Official MV", "2026-12-05T00:00:00Z"),
        )
        added3, calls3, fetched3 = self._sync_hybe(pages_with_new, video_count=101)
        self.assertEqual(added3, 1)
        self.assertEqual(calls3, [("PL_hybe", None)])
        self.assertEqual(fetched3, ["vid_bts_new"])
        self.assertEqual(self._stored_digest(), initial_digest)

        add_channel(self.conn, self.ZICO_ID, "kpop", "ZICO", "manual")
        self.conn.commit()
        updated_digest = self._current_kpop_digest()
        self.assertNotEqual(updated_digest, initial_digest)

        added4, calls4, fetched4 = self._sync_hybe(pages_with_new, video_count=101)
        self.assertEqual(added4, 1)
        self.assertEqual(calls4, [("PL_hybe", None), ("PL_hybe", "p2")])
        self.assertEqual(fetched4, ["vid_zico_spot"])
        self.assertEqual(self._stored_digest(), updated_digest)

        zico_anchor = self.conn.execute(
            "SELECT s.channel_id FROM videos v JOIN songs s ON s.song_id = v.song_id "
            "WHERE v.video_id = 'vid_zico_spot'"
        ).fetchone()["channel_id"]
        self.assertEqual(zico_anchor, self.ZICO_ID)
        rejected_after = {r["video_id"] for r in self.conn.execute("SELECT video_id FROM rejected_videos")}
        self.assertNotIn("vid_unrelated", rejected_after)

    def test_bounded_published_after_keeps_stop_on_known_and_preserves_null_digest(self):
        added_skip, calls_skip, fetched_skip = self._sync_hybe(
            self._base_pages(), video_count=100, published_after="2026-11-15",
        )
        self.assertEqual(added_skip, 0)
        self.assertEqual(calls_skip, [])
        self.assertEqual(fetched_skip, [])
        self.assertIsNone(self._stored_digest())

        pages = self._base_pages()
        pages[("PL_hybe", None)]["items"].insert(
            0,
            _playlist_item("vid_recent", "BTS 'Permission to Dance' Official MV", "2026-12-03T00:00:00Z"),
        )
        added_bounded, calls_bounded, fetched_bounded = self._sync_hybe(
            pages, video_count=101, published_after="2026-11-15",
        )
        self.assertEqual(added_bounded, 1)
        self.assertEqual(calls_bounded, [("PL_hybe", None)])
        self.assertEqual(fetched_bounded, ["vid_recent"])
        self.assertIsNone(self._stored_digest())

        added_full, calls_full, fetched_full = self._sync_hybe(pages, video_count=101)
        self.assertEqual(added_full, 2)
        self.assertEqual(calls_full, [("PL_hybe", None), ("PL_hybe", "p2")])
        self.assertEqual(fetched_full, ["vid_jk_seven", "vid_jhope_cns"])
        self.assertEqual(self._stored_digest(), self._current_kpop_digest())

    def test_zero_upload_gated_channel_records_digest_only_on_unbounded_sync(self):
        zero_id = "UC_zero_gated"
        add_channel(self.conn, zero_id, "kpop", "Zero Gated", "manual")
        self.conn.execute(
            "UPDATE channels SET is_shared = 1, require_confirmed_artist = 1 WHERE channel_id = ?",
            (zero_id,),
        )
        self.conn.commit()

        youtube, calls = _playlist_client({})
        with mock.patch.object(catalog, "get_client", return_value=youtube), \
             mock.patch.object(catalog, "_prefetch_channel_statuses",
                               return_value={zero_id: ("PL_zero", 0)}), \
             mock.patch.object(discovery, "manual_videos", return_value=[]):
            catalog.sync_videos([zero_id], published_after="2026-11-15", use_ai=False)

        self.assertEqual(calls, [])
        self.assertIsNone(self._stored_digest(zero_id))

        with mock.patch.object(catalog, "get_client", return_value=youtube), \
             mock.patch.object(catalog, "_prefetch_channel_statuses",
                               return_value={zero_id: ("PL_zero", 0)}), \
             mock.patch.object(discovery, "manual_videos", return_value=[]):
            catalog.sync_videos([zero_id], use_ai=False)

        self.assertEqual(calls, [])
        row = self.conn.execute(
            "SELECT last_known_video_count, confirmed_artist_digest FROM channels WHERE channel_id = ?",
            (zero_id,),
        ).fetchone()
        self.assertEqual(row["last_known_video_count"], 0)
        self.assertEqual(row["confirmed_artist_digest"], self._current_kpop_digest())

    def test_mid_backfill_quota_error_preserves_digest_for_retry(self):
        old_digest = "0" * 64
        self.conn.execute(
            "UPDATE channels SET confirmed_artist_digest = ? WHERE channel_id = ?",
            (old_digest, self.HYBE_ID),
        )
        self.conn.commit()

        failing_pages = self._base_pages()
        failing_pages[("PL_hybe", "p2")] = api_budget.QuotaExceededError("budget exhausted")

        added_fail, calls_fail, fetched_fail = self._sync_hybe(failing_pages, video_count=100)
        self.assertEqual(added_fail, 0)
        self.assertEqual(calls_fail, [("PL_hybe", None), ("PL_hybe", "p2")])
        self.assertEqual(fetched_fail, [])
        self.assertEqual(self._stored_digest(), old_digest)

        added_retry, calls_retry, fetched_retry = self._sync_hybe(self._base_pages(), video_count=100)
        self.assertEqual(added_retry, 2)
        self.assertEqual(calls_retry, [("PL_hybe", None), ("PL_hybe", "p2")])
        self.assertEqual(fetched_retry, ["vid_jk_seven", "vid_jhope_cns"])
        self.assertEqual(self._stored_digest(), self._current_kpop_digest())

    def test_mid_backfill_non_quota_http_error_preserves_digest_for_retry(self):
        failing_pages = self._base_pages()
        failing_pages[("PL_hybe", "p2")] = _http_error(500, "backendError")

        added_fail, calls_fail, fetched_fail = self._sync_hybe(failing_pages, video_count=100)
        self.assertEqual(added_fail, 0)
        self.assertEqual(calls_fail, [("PL_hybe", None), ("PL_hybe", "p2")])
        self.assertEqual(fetched_fail, [])
        self.assertIsNone(self._stored_digest())

        added_retry, calls_retry, fetched_retry = self._sync_hybe(self._base_pages(), video_count=100)
        self.assertEqual(added_retry, 2)
        self.assertEqual(calls_retry, [("PL_hybe", None), ("PL_hybe", "p2")])
        self.assertEqual(fetched_retry, ["vid_jk_seven", "vid_jhope_cns"])
        self.assertEqual(self._stored_digest(), self._current_kpop_digest())

    def _api_video_item(self, video_id, duration_iso="PT3M20S", live_broadcast="none",
                        published_at="2024-01-01T00:00:00Z"):
        return {
            "id": video_id,
            "statistics": {"viewCount": "1000"},
            "contentDetails": {"duration": duration_iso},
            "snippet": {
                "publishedAt": published_at,
                "tags": [],
                "description": "",
                "liveBroadcastContent": live_broadcast,
            },
            "status": {"containsSyntheticMedia": False},
        }

    def _ytdlp_json(self, duration=200):
        return subprocess.CompletedProcess(
            ["yt-dlp"], 0,
            json.dumps({
                "view_count": 1000,
                "duration": duration,
                "upload_date": "20240101",
                "tags": [],
                "description": "",
                "contains_synthetic_media": False,
            }),
            "",
        )

    def _sync_hybe_real_details(
        self, pages, video_count, *, videos_list_side_effect=None,
        ytdlp_side_effect=None, api_key="test-key", published_after=None,
    ):
        youtube, calls = _playlist_client(pages)
        api_video_calls = []

        def _videos_list(part=None, id=None):
            ids = id.split(",") if id else []
            api_video_calls.append(ids)
            if videos_list_side_effect is not None:
                resp = videos_list_side_effect(ids)
            else:
                resp = {"items": [self._api_video_item(vid) for vid in ids]}
            return mock.Mock(execute=mock.Mock(return_value=resp))

        api_client = mock.Mock()
        api_client.videos.return_value.list = _videos_list

        ytdlp_calls = []

        def _run_ytdlp(*args):
            url = args[-1]
            ytdlp_calls.append(url)
            if ytdlp_side_effect is not None:
                return ytdlp_side_effect(url)
            return self._ytdlp_json()

        with mock.patch.object(catalog, "get_client", return_value=youtube), \
             mock.patch.object(catalog, "_prefetch_channel_statuses",
                               return_value={self.HYBE_ID: ("PL_hybe", video_count)}), \
             mock.patch.object(youtube_api.config, "youtube_api_key", return_value=api_key), \
             mock.patch.object(youtube_api, "get_client", return_value=api_client), \
             mock.patch.object(metadata, "run_ytdlp", side_effect=_run_ytdlp), \
             mock.patch.object(discovery, "manual_videos", return_value=[]), \
             mock.patch.object(song_grouping, "call_gemini", side_effect=AssertionError("AI must not run")):
            added = catalog.sync_videos([self.HYBE_ID], published_after=published_after, use_ai=False)
        return added, calls, api_video_calls, ytdlp_calls

    def test_unavailable_video_omitted_by_videos_list_is_rejected_and_completes_backfill(self):
        old_digest = "0" * 64
        self.conn.execute(
            "UPDATE channels SET confirmed_artist_digest = ? WHERE channel_id = ?",
            (old_digest, self.HYBE_ID),
        )
        self.conn.commit()

        pages = {
            ("PL_hybe", None): {
                "items": [
                    _playlist_item("vid_known_mv", "BTS 'Butter' Official MV", "2026-12-01T00:00:00Z"),
                    _playlist_item("vid_known_teaser", "BTS Butter Official Teaser", "2026-11-30T00:00:00Z"),
                ],
                "nextPageToken": "p2",
            },
            ("PL_hybe", "p2"): {
                "items": [
                    _playlist_item(
                        "JkSeven0001",
                        "정국 (Jung Kook) 'Seven (feat. Latto)' Official MV",
                        "2023-07-14T00:00:00Z",
                    ),
                    _playlist_item(
                        "DeadVid0001",
                        "j-hope 'Deleted Track' Official MV",
                        "2019-09-27T00:00:00Z",
                    ),
                ],
            },
        }

        def _omit_dead(ids):
            return {"items": [self._api_video_item(vid) for vid in ids if vid != "DeadVid0001"]}

        added, calls, api_calls, ytdlp_calls = self._sync_hybe_real_details(
            pages, video_count=101, videos_list_side_effect=_omit_dead,
        )
        self.assertEqual(added, 1)
        self.assertEqual(calls, [("PL_hybe", None), ("PL_hybe", "p2")])
        self.assertEqual(api_calls, [["JkSeven0001", "DeadVid0001"]])
        self.assertEqual(ytdlp_calls, [])

        rejected_ids = {r["video_id"] for r in self.conn.execute("SELECT video_id FROM rejected_videos")}
        self.assertIn("DeadVid0001", rejected_ids)

        row = self.conn.execute(
            "SELECT last_known_video_count, confirmed_artist_digest FROM channels WHERE channel_id = ?",
            (self.HYBE_ID,),
        ).fetchone()
        self.assertEqual(row["last_known_video_count"], 101)
        self.assertEqual(row["confirmed_artist_digest"], self._current_kpop_digest())

        added2, calls2, api_calls2, ytdlp_calls2 = self._sync_hybe_real_details(
            pages, video_count=101, videos_list_side_effect=_omit_dead,
        )
        self.assertEqual(added2, 0)
        self.assertEqual(calls2, [])
        self.assertEqual(api_calls2, [])
        self.assertEqual(ytdlp_calls2, [])

    def test_terminal_ytdlp_error_rejects_unavailable_video_and_completes_backfill(self):
        pages = {
            ("PL_hybe", None): {
                "items": [
                    _playlist_item("vid_known_mv", "BTS 'Butter' Official MV", "2026-12-01T00:00:00Z"),
                ],
                "nextPageToken": "p2",
            },
            ("PL_hybe", "p2"): {
                "items": [
                    _playlist_item(
                        "JkSeven0001",
                        "정국 (Jung Kook) 'Seven (feat. Latto)' Official MV",
                        "2023-07-14T00:00:00Z",
                    ),
                    _playlist_item(
                        "DeadVid0002",
                        "j-hope 'Removed Track' Official MV",
                        "2019-09-27T00:00:00Z",
                    ),
                ],
            },
        }

        def _quota_blocked(ids):
            raise api_budget.QuotaExceededError("budget exhausted")

        def _ytdlp_terminal(url):
            if url.endswith("DeadVid0002"):
                raise subprocess.CalledProcessError(
                    1, ["yt-dlp"], output="", stderr="ERROR: [youtube] DeadVid0002: Private video",
                )
            return self._ytdlp_json()

        added, calls, _, ytdlp_calls = self._sync_hybe_real_details(
            pages, video_count=101,
            videos_list_side_effect=_quota_blocked,
            ytdlp_side_effect=_ytdlp_terminal,
        )
        self.assertEqual(added, 1)
        self.assertEqual(calls, [("PL_hybe", None), ("PL_hybe", "p2")])
        self.assertEqual(len(ytdlp_calls), 2)

        rejected_ids = {r["video_id"] for r in self.conn.execute("SELECT video_id FROM rejected_videos")}
        self.assertIn("DeadVid0002", rejected_ids)
        row = self.conn.execute(
            "SELECT last_known_video_count, confirmed_artist_digest FROM channels WHERE channel_id = ?",
            (self.HYBE_ID,),
        ).fetchone()
        self.assertEqual(row["last_known_video_count"], 101)
        self.assertEqual(row["confirmed_artist_digest"], self._current_kpop_digest())

    def test_incremental_sync_holds_back_newer_uploads_when_older_upload_times_out_in_ytdlp(self):
        current_digest = self._current_kpop_digest()
        self.conn.execute(
            "UPDATE channels SET confirmed_artist_digest = ?, history_complete = 1 WHERE channel_id = ?",
            (current_digest, self.HYBE_ID),
        )
        self.conn.commit()

        pages = {
            ("PL_hybe", None): {
                "items": [
                    _playlist_item("Teaser00001", "BTS 'Dynamite' Official Teaser", "2026-12-06T00:00:00Z"),
                    _playlist_item("Short000001", "BTS 'Interlude' Official MV", "2026-12-05T00:00:00Z"),
                    _playlist_item("NewMv000001", "BTS 'Dynamite' Official MV", "2026-12-04T00:00:00Z"),
                    _playlist_item("SlowMv00001", "BTS 'Spring Day' Official MV", "2026-12-03T00:00:00Z"),
                    _playlist_item("OlderMv0001", "BTS 'DNA' Official MV", "2026-12-02T00:00:00Z"),
                    _playlist_item("vid_known_mv", "BTS 'Butter' Official MV", "2026-12-01T00:00:00Z"),
                ],
                "nextPageToken": "p2",
            },
            ("PL_hybe", "p2"): {
                "items": [
                    _playlist_item("Page2Mv0001", "BTS 'Oldest' Official MV", "2020-01-01T00:00:00Z"),
                ],
            },
        }

        def _quota_blocked(ids):
            raise api_budget.QuotaExceededError("budget exhausted")

        def _ytdlp_timeout(url):
            if url.endswith("SlowMv00001"):
                raise subprocess.TimeoutExpired(["yt-dlp"], 30)
            if url.endswith("Short000001"):
                return self._ytdlp_json(duration=15)
            return self._ytdlp_json(duration=200)

        added_first, calls_first, _, _ = self._sync_hybe_real_details(
            pages, video_count=105,
            videos_list_side_effect=_quota_blocked,
            ytdlp_side_effect=_ytdlp_timeout,
        )
        self.assertEqual(added_first, 1)
        self.assertEqual(calls_first, [("PL_hybe", None)])

        video_ids = {r["video_id"] for r in self.conn.execute("SELECT video_id FROM videos")}
        rejected_ids = {r["video_id"] for r in self.conn.execute("SELECT video_id FROM rejected_videos")}
        self.assertIn("OlderMv0001", video_ids)
        for held_back in ("Teaser00001", "Short000001", "NewMv000001", "SlowMv00001"):
            self.assertNotIn(held_back, video_ids)
            self.assertNotIn(held_back, rejected_ids)

        row_after_first = self.conn.execute(
            "SELECT last_known_video_count, confirmed_artist_digest FROM channels WHERE channel_id = ?",
            (self.HYBE_ID,),
        ).fetchone()
        self.assertEqual(row_after_first["last_known_video_count"], 100)
        self.assertEqual(row_after_first["confirmed_artist_digest"], current_digest)

        def _api_retry(ids):
            items = []
            for vid in ids:
                dur = "PT15S" if vid == "Short000001" else "PT3M20S"
                items.append(self._api_video_item(vid, duration_iso=dur))
            return {"items": items}

        added_retry, calls_retry, api_calls_retry, _ = self._sync_hybe_real_details(
            pages, video_count=105, videos_list_side_effect=_api_retry,
        )
        self.assertEqual(added_retry, 2)
        self.assertEqual(calls_retry, [("PL_hybe", None)])
        self.assertEqual(api_calls_retry, [["Short000001", "NewMv000001", "SlowMv00001"]])

        video_ids_after = {r["video_id"] for r in self.conn.execute("SELECT video_id FROM videos")}
        rejected_ids_after = {r["video_id"] for r in self.conn.execute("SELECT video_id FROM rejected_videos")}
        self.assertTrue({"OlderMv0001", "NewMv000001", "SlowMv00001"}.issubset(video_ids_after))
        self.assertTrue({"Teaser00001", "Short000001"}.issubset(rejected_ids_after))

        row_after_retry = self.conn.execute(
            "SELECT last_known_video_count, confirmed_artist_digest FROM channels WHERE channel_id = ?",
            (self.HYBE_ID,),
        ).fetchone()
        self.assertEqual(row_after_retry["last_known_video_count"], 105)
        self.assertEqual(row_after_retry["confirmed_artist_digest"], current_digest)

    def test_unbounded_backfill_ytdlp_timeout_saves_resolved_and_retries_unresolved(self):
        old_digest = "0" * 64
        self.conn.execute(
            "UPDATE channels SET confirmed_artist_digest = ? WHERE channel_id = ?",
            (old_digest, self.HYBE_ID),
        )
        self.conn.commit()

        pages = {
            ("PL_hybe", None): {
                "items": [
                    _playlist_item("vid_known_mv", "BTS 'Butter' Official MV", "2026-12-01T00:00:00Z"),
                    _playlist_item("vid_known_teaser", "BTS Butter Official Teaser", "2026-11-30T00:00:00Z"),
                ],
                "nextPageToken": "p2",
            },
            ("PL_hybe", "p2"): {
                "items": [
                    _playlist_item(
                        "JkSeven0001",
                        "정국 (Jung Kook) 'Seven (feat. Latto)' Official MV",
                        "2023-07-14T00:00:00Z",
                    ),
                    _playlist_item(
                        "JhopeCns001",
                        "j-hope 'Chicken Noodle Soup (feat. Becky G)' Official MV",
                        "2019-09-27T00:00:00Z",
                    ),
                ],
            },
        }

        def _quota_blocked(ids):
            raise api_budget.QuotaExceededError("budget exhausted")

        def _ytdlp_partial_timeout(url):
            if url.endswith("JhopeCns001"):
                raise subprocess.TimeoutExpired(["yt-dlp"], 30)
            return self._ytdlp_json()

        added_partial, calls_partial, _, ytdlp_partial = self._sync_hybe_real_details(
            pages, video_count=101,
            videos_list_side_effect=_quota_blocked,
            ytdlp_side_effect=_ytdlp_partial_timeout,
        )
        self.assertEqual(added_partial, 1)
        self.assertEqual(calls_partial, [("PL_hybe", None), ("PL_hybe", "p2")])
        self.assertEqual(len(ytdlp_partial), 2)

        video_ids = {r["video_id"] for r in self.conn.execute("SELECT video_id FROM videos")}
        rejected_ids = {r["video_id"] for r in self.conn.execute("SELECT video_id FROM rejected_videos")}
        self.assertIn("JkSeven0001", video_ids)
        self.assertNotIn("JhopeCns001", video_ids)
        self.assertEqual(rejected_ids, {"vid_known_teaser"})

        row_after_partial = self.conn.execute(
            "SELECT last_known_video_count, confirmed_artist_digest FROM channels WHERE channel_id = ?",
            (self.HYBE_ID,),
        ).fetchone()
        self.assertEqual(row_after_partial["last_known_video_count"], 100)
        self.assertEqual(row_after_partial["confirmed_artist_digest"], old_digest)

        added_retry, calls_retry, api_calls_retry, _ = self._sync_hybe_real_details(
            pages, video_count=101,
        )
        self.assertEqual(added_retry, 1)
        self.assertEqual(calls_retry, [("PL_hybe", None), ("PL_hybe", "p2")])
        self.assertEqual(api_calls_retry, [["JhopeCns001"]])

        row_after_retry = self.conn.execute(
            "SELECT last_known_video_count, confirmed_artist_digest FROM channels WHERE channel_id = ?",
            (self.HYBE_ID,),
        ).fetchone()
        self.assertEqual(row_after_retry["last_known_video_count"], 101)
        self.assertEqual(row_after_retry["confirmed_artist_digest"], self._current_kpop_digest())

        jhope_anchor = self.conn.execute(
            "SELECT s.channel_id FROM videos v JOIN songs s ON s.song_id = v.song_id "
            "WHERE v.video_id = 'JhopeCns001'"
        ).fetchone()["channel_id"]
        self.assertEqual(jhope_anchor, self.BTS_ID)

    def test_unbounded_backfill_shutdown_during_ytdlp_preserves_state_and_retries(self):
        old_digest = "0" * 64
        self.conn.execute(
            "UPDATE channels SET confirmed_artist_digest = ? WHERE channel_id = ?",
            (old_digest, self.HYBE_ID),
        )
        self.conn.commit()

        pages = {
            ("PL_hybe", None): {
                "items": [
                    _playlist_item("vid_known_mv", "BTS 'Butter' Official MV", "2026-12-01T00:00:00Z"),
                    _playlist_item("vid_known_teaser", "BTS Butter Official Teaser", "2026-11-30T00:00:00Z"),
                ],
                "nextPageToken": "p2",
            },
            ("PL_hybe", "p2"): {
                "items": [
                    _playlist_item(
                        "JkSeven0001",
                        "정국 (Jung Kook) 'Seven (feat. Latto)' Official MV",
                        "2023-07-14T00:00:00Z",
                    ),
                    _playlist_item(
                        "JhopeCns001",
                        "j-hope 'Chicken Noodle Soup (feat. Becky G)' Official MV",
                        "2019-09-27T00:00:00Z",
                    ),
                ],
            },
        }

        stop_flag = [False]
        first_done = threading.Event()

        def _ytdlp_interrupt(url):
            if url.endswith("JkSeven0001"):
                stop_flag[0] = True
                first_done.set()
                return self._ytdlp_json()
            first_done.wait(timeout=5)
            raise subprocess.CalledProcessError(1, ["yt-dlp"], output="", stderr="Interrupted by user")

        with mock.patch.object(shutdown, "requested", side_effect=lambda: stop_flag[0]):
            added_partial, _, _, _ = self._sync_hybe_real_details(
                pages, video_count=101, api_key="", ytdlp_side_effect=_ytdlp_interrupt,
            )

        self.assertEqual(added_partial, 1)
        video_ids = {r["video_id"] for r in self.conn.execute("SELECT video_id FROM videos")}
        rejected_ids = {r["video_id"] for r in self.conn.execute("SELECT video_id FROM rejected_videos")}
        self.assertIn("JkSeven0001", video_ids)
        self.assertNotIn("JhopeCns001", video_ids)
        self.assertEqual(rejected_ids, {"vid_known_teaser"})

        row_after_partial = self.conn.execute(
            "SELECT last_known_video_count, confirmed_artist_digest FROM channels WHERE channel_id = ?",
            (self.HYBE_ID,),
        ).fetchone()
        self.assertEqual(row_after_partial["last_known_video_count"], 100)
        self.assertEqual(row_after_partial["confirmed_artist_digest"], old_digest)

        stop_flag[0] = False
        orig_group = song_grouping.group_channel_videos

        def _group_then_shutdown(*args, **kwargs):
            result = orig_group(*args, **kwargs)
            stop_flag[0] = True
            return result

        with mock.patch.object(shutdown, "requested", side_effect=lambda: stop_flag[0]), \
             mock.patch.object(song_grouping, "group_channel_videos", side_effect=_group_then_shutdown):
            added_late_stop, _, api_calls_late, _ = self._sync_hybe_real_details(
                pages, video_count=101,
            )

        self.assertEqual(added_late_stop, 1)
        self.assertEqual(api_calls_late, [["JhopeCns001"]])
        row_after_late_stop = self.conn.execute(
            "SELECT last_known_video_count, confirmed_artist_digest FROM channels WHERE channel_id = ?",
            (self.HYBE_ID,),
        ).fetchone()
        self.assertEqual(row_after_late_stop["last_known_video_count"], 100)
        self.assertEqual(row_after_late_stop["confirmed_artist_digest"], old_digest)

        stop_flag[0] = False
        with mock.patch.object(shutdown, "requested", side_effect=lambda: stop_flag[0]):
            added_clean, _, api_calls_clean, _ = self._sync_hybe_real_details(
                pages, video_count=101,
            )

        self.assertEqual(added_clean, 0)
        self.assertEqual(api_calls_clean, [])
        row_after_clean = self.conn.execute(
            "SELECT last_known_video_count, confirmed_artist_digest FROM channels WHERE channel_id = ?",
            (self.HYBE_ID,),
        ).fetchone()
        self.assertEqual(row_after_clean["last_known_video_count"], 101)
        self.assertEqual(row_after_clean["confirmed_artist_digest"], self._current_kpop_digest())

    def _channel_state(self):
        return self.conn.execute(
            "SELECT last_known_video_count, confirmed_artist_digest FROM channels WHERE channel_id = ?",
            (self.HYBE_ID,),
        ).fetchone()

    def _stored_ids(self, table):
        return {r["video_id"] for r in self.conn.execute(f"SELECT video_id FROM {table}")}

    def _premiere_pages(self):
        return {
            ("PL_hybe", None): {
                "items": [
                    _playlist_item("Teaser00009", "BTS 'Fake Love' Official Teaser", "2026-12-07T00:00:00Z"),
                    _playlist_item("Premiere001", "BTS 'Fake Love' Official MV", "2026-12-06T00:00:00Z"),
                    _playlist_item("OlderMv0009", "BTS 'DNA' Official MV", "2026-12-02T00:00:00Z"),
                    _playlist_item("vid_known_mv", "BTS 'Butter' Official MV", "2026-12-01T00:00:00Z"),
                ],
            },
        }

    def _premiere_details(self, state, published_at=None, duration_iso=None):
        published_at = published_at or f"{today_kst().isoformat()}T00:00:00Z"
        if duration_iso is None:
            duration_iso = "P0D" if state == "upcoming" else "PT3M"

        def _videos(ids):
            items = []
            for vid in ids:
                if vid == "Premiere001" and (state != "none" or duration_iso == "P0D"):
                    items.append(self._api_video_item(vid, duration_iso=duration_iso,
                                                      live_broadcast=state, published_at=published_at))
                else:
                    items.append(self._api_video_item(vid))
            return {"items": items}
        return _videos

    def test_scheduled_premiere_is_held_back_until_it_airs_at_an_unchanged_video_count(self):
        current_digest = self._current_kpop_digest()
        self.conn.execute(
            "UPDATE channels SET confirmed_artist_digest = ? WHERE channel_id = ?",
            (current_digest, self.HYBE_ID),
        )
        self.conn.commit()

        for state in ("upcoming", "live"):
            with self.subTest(state=state):
                added, calls, _, _ = self._sync_hybe_real_details(
                    self._premiere_pages(), video_count=103,
                    videos_list_side_effect=self._premiere_details(state),
                )
                self.assertEqual(calls, [("PL_hybe", None)])
                self.assertIn("OlderMv0009", self._stored_ids("videos"))
                for held in ("Teaser00009", "Premiere001"):
                    self.assertNotIn(held, self._stored_ids("videos"))
                    self.assertNotIn(held, self._stored_ids("rejected_videos"))
                row = self._channel_state()
                self.assertIsNone(row["last_known_video_count"])
                self.assertEqual(row["confirmed_artist_digest"], current_digest)

        added, calls, api_calls, _ = self._sync_hybe_real_details(
            self._premiere_pages(), video_count=103,
            videos_list_side_effect=self._premiere_details("none"),
        )
        self.assertEqual(added, 1)
        self.assertEqual(calls, [("PL_hybe", None)])
        self.assertEqual(api_calls, [["Premiere001"]])
        premiere = self.conn.execute(
            "SELECT song_id FROM videos WHERE video_id = 'Premiere001'"
        ).fetchone()
        self.assertIsNotNone(premiere["song_id"])
        self.assertIn("Teaser00009", self._stored_ids("rejected_videos"))
        self.assertNotIn("Premiere001", self._stored_ids("rejected_videos"))
        self.assertEqual(self._channel_state()["last_known_video_count"], 103)

        added, calls, _, _ = self._sync_hybe_real_details(
            self._premiere_pages(), video_count=103,
            videos_list_side_effect=self._premiere_details("none"),
        )
        self.assertEqual((added, calls), (0, []))

    def test_backfill_stamps_digest_and_holds_a_scheduled_premiere_for_the_next_incremental_walk(self):
        self.conn.execute(
            "UPDATE channels SET confirmed_artist_digest = ? WHERE channel_id = ?",
            ("0" * 64, self.HYBE_ID),
        )
        self.conn.commit()

        added, calls, _, _ = self._sync_hybe_real_details(
            self._premiere_pages(), video_count=100,
            videos_list_side_effect=self._premiere_details("upcoming"),
        )
        self.assertEqual(added, 1)
        self.assertIn("OlderMv0009", self._stored_ids("videos"))
        for held in ("Teaser00009", "Premiere001"):
            self.assertNotIn(held, self._stored_ids("videos") | self._stored_ids("rejected_videos"))
        row = self._channel_state()
        self.assertIsNone(row["last_known_video_count"])
        self.assertEqual(row["confirmed_artist_digest"], self._current_kpop_digest())

        added, calls, _, _ = self._sync_hybe_real_details(
            self._premiere_pages(), video_count=100,
            videos_list_side_effect=self._premiere_details("none"),
        )
        self.assertEqual(added, 1)
        self.assertEqual(calls, [("PL_hybe", None)])
        self.assertIn("Premiere001", self._stored_ids("videos"))
        self.assertIn("Teaser00009", self._stored_ids("rejected_videos"))
        self.assertEqual(self._channel_state()["last_known_video_count"], 100)

    def test_old_pending_or_zero_duration_upload_never_holds_the_channel(self):
        old = (today_kst() - timedelta(days=30)).isoformat() + "T00:00:00Z"
        yesterday = (today_kst() - timedelta(days=1)).isoformat() + "T00:00:00Z"
        three_days_ago = (today_kst() - timedelta(days=3)).isoformat() + "T00:00:00Z"
        cases = [
            ("upcoming", old, "P0D", False),
            ("live", old, "P0D", False),
            ("none", three_days_ago, "P0D", False),
            ("none", yesterday, "P0D", True),
        ]
        for state, published_at, duration_iso, held in cases:
            with self.subTest(state=state, published_at=published_at):
                self.conn.execute("DELETE FROM videos WHERE video_id IN ('Premiere001', 'OlderMv0009')")
                self.conn.execute("DELETE FROM rejected_videos")
                self.conn.execute(
                    "UPDATE channels SET confirmed_artist_digest = ?, last_known_video_count = NULL "
                    "WHERE channel_id = ?",
                    ("0" * 64, self.HYBE_ID),
                )
                self.conn.commit()

                self._sync_hybe_real_details(
                    self._premiere_pages(), video_count=100,
                    videos_list_side_effect=self._premiere_details(
                        state, published_at=published_at, duration_iso=duration_iso,
                    ),
                )
                self.assertIn("OlderMv0009", self._stored_ids("videos"))
                self.assertNotIn("Premiere001", self._stored_ids("videos"))
                if held:
                    self.assertNotIn("Premiere001", self._stored_ids("rejected_videos"))
                    self.assertIsNone(self._channel_state()["last_known_video_count"])
                else:
                    self.assertIn("Premiere001", self._stored_ids("rejected_videos"))
                    self.assertIn("Teaser00009", self._stored_ids("rejected_videos"))
                    self.assertEqual(self._channel_state()["last_known_video_count"], 100)

    def test_ytdlp_fallback_holds_a_scheduled_premiere_until_it_airs(self):
        self.conn.execute(
            "UPDATE channels SET confirmed_artist_digest = ?, history_complete = 1 WHERE channel_id = ?",
            (self._current_kpop_digest(), self.HYBE_ID),
        )
        self.conn.commit()

        def _quota_blocked(ids):
            raise api_budget.QuotaExceededError("budget exhausted")

        def _ytdlp(url):
            if url.endswith("Premiere001"):
                raise subprocess.CalledProcessError(
                    1, ["yt-dlp"], stderr="ERROR: [youtube] Premiere001: Premieres in 3 hours",
                )
            return self._ytdlp_json()

        added, _, _, _ = self._sync_hybe_real_details(
            self._premiere_pages(), video_count=103,
            videos_list_side_effect=_quota_blocked, ytdlp_side_effect=_ytdlp,
        )
        self.assertEqual(added, 1)
        self.assertIn("OlderMv0009", self._stored_ids("videos"))
        for held in ("Teaser00009", "Premiere001"):
            self.assertNotIn(held, self._stored_ids("videos") | self._stored_ids("rejected_videos"))
        self.assertNotEqual(self._channel_state()["last_known_video_count"], 103)

        added, _, _, _ = self._sync_hybe_real_details(
            self._premiere_pages(), video_count=103,
            videos_list_side_effect=self._premiere_details("none"),
        )
        self.assertEqual(added, 1)
        self.assertIn("Premiere001", self._stored_ids("videos"))
        self.assertIn("Teaser00009", self._stored_ids("rejected_videos"))
        self.assertEqual(self._channel_state()["last_known_video_count"], 103)

    def test_innertube_zero_length_is_not_read_as_a_duration(self):
        page = {"contents": [
            {"playlistVideoRenderer": {
                "videoId": "Premiere002", "title": {"simpleText": "BTS 'Jump' Official MV"}, "lengthSeconds": "0",
            }},
            {"playlistVideoRenderer": {
                "videoId": "Aired000002", "title": {"simpleText": "BTS 'Run' Official MV"}, "lengthSeconds": "200",
            }},
        ]}
        items, _, recognized = catalog._extract_innertube_playlist_page(page)
        self.assertTrue(recognized)
        self.assertNotIn("duration", items[0])
        self.assertEqual(items[1]["duration"], 200)


if __name__ == "__main__":
    unittest.main()
