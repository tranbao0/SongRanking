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

from registry import db, discovery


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


if __name__ == "__main__":
    unittest.main()
