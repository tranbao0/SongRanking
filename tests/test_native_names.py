"""Native-script (Hangul) artist names from Wikidata and the alias file."""

import json
import unittest
from unittest import mock

import requests

from .context import add_channel, make_db

from registry import catalog, db, discovery, song_grouping
from registry.providers import wikidata


def _response(bindings):
    response = mock.Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"results": {"bindings": bindings}}
    return response


def _name_row(qid, name, lang="ko"):
    return {
        "artist": {"value": f"http://www.wikidata.org/entity/{qid}"},
        "name": {"value": name, "xml:lang": lang},
    }


def _artist_row(qid, label):
    return {
        "artist": {"value": f"http://www.wikidata.org/entity/{qid}"},
        "artistLabel": {"value": label},
        "youtubeChannel": {"value": f"UC_{qid}"},
    }


class FetchNativeNamesTest(unittest.TestCase):
    def test_keeps_only_hangul_names_with_collapsed_spaces(self):
        rows = [
            _name_row("Q1", "솔라"),
            _name_row("Q1", "Solar"),
            _name_row("Q1", "金容仙"),
            _name_row("Q2", "니　콜"),
            _name_row("Q2", "니콜"),
            _name_row("Q2", "니콜"),
            _name_row("Q3", "비에이이173"),
        ]
        with mock.patch.object(wikidata.requests, "get", return_value=_response(rows)) as get:
            names = wikidata.fetch_native_names("kpop", ["Q1", "Q2", "Q3", "bogus"])
        self.assertEqual(names, {"Q1": ["솔라"], "Q2": ["니 콜", "니콜"], "Q3": ["비에이이173"]})
        query = get.call_args.kwargs["params"]["query"]
        self.assertIn("wd:Q1 wd:Q2 wd:Q3", query)
        self.assertIn('LANG(?name) = "ko"', query)
        self.assertIn("skos:altLabel", query)

    def test_batches_large_qid_lists(self):
        qids = [f"Q{i}" for i in range(1, 302)]
        with mock.patch.object(wikidata.requests, "get", return_value=_response([])) as get:
            wikidata.fetch_native_names("kpop", qids)
        self.assertEqual(get.call_count, 3)

    def test_discover_channels_attaches_native_names(self):
        responses = [
            _response([_artist_row("Q1", "Solar")]),
            _response([_name_row("Q1", "솔라")]),
        ]
        with mock.patch.object(wikidata.requests, "get", side_effect=responses):
            channels = wikidata.discover_channels("kpop")
        self.assertEqual(channels[0]["native_names"], ["솔라"])

    def test_failed_lookup_leaves_native_names_unset(self):
        responses = [_response([_artist_row("Q1", "Solar")])] + [requests.ConnectionError("down")] * 3
        with mock.patch.object(wikidata.requests, "get", side_effect=responses), \
             mock.patch.object(wikidata.time, "sleep"):
            channels = wikidata.discover_channels("kpop")
        self.assertEqual(channels[0]["display_name"], "Solar")
        self.assertNotIn("native_names", channels[0])

    def test_genre_without_native_language_skips_lookup(self):
        with mock.patch.object(wikidata.requests, "get",
                               return_value=_response([_artist_row("Q1", "Artist")])) as get:
            channels = wikidata.discover_channels("jpop")
        self.assertEqual(get.call_count, 1)
        self.assertNotIn("native_names", channels[0])


class SyncNativeNamesTest(unittest.TestCase):
    def setUp(self):
        self.conn = make_db(keep_open=True)
        self.addCleanup(self.conn.really_close)
        patcher = mock.patch.object(db, "get_connection", return_value=self.conn)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _sync(self, **extra):
        channel = {
            "channel_id": "UC_solar", "genre": "kpop", "display_name": "Solar",
            "source": "wikidata", "source_ref": "Q1", "added_date": "2026-01-01", **extra,
        }
        with mock.patch.object(discovery, "discover_genre", return_value=[channel]), \
             mock.patch.object(discovery, "sync_act_types"):
            discovery.sync_channels(["kpop"])
        return self.conn.execute(
            "SELECT native_names FROM channels WHERE channel_id = 'UC_solar'"
        ).fetchone()["native_names"]

    def test_stores_names_and_keeps_them_when_a_lookup_fails(self):
        self.assertEqual(json.loads(self._sync(native_names=["솔라"])), ["솔라"])
        self.assertEqual(json.loads(self._sync()), ["솔라"])
        self.assertEqual(json.loads(self._sync(native_names=[])), [])


class ConfirmedArtistNativeNamesTest(unittest.TestCase):
    GATED = {
        "display_name": "Warner Music Korea", "genre": "kpop",
        "is_shared": 1, "require_confirmed_artist": 1,
    }

    def setUp(self):
        self.conn = make_db()
        self._artist("UC_solar", "Solar", ["솔라", "김용선"])
        self._artist("UC_bada", "Bada", ["바다"])
        self._artist("UC_highlight", "Highlight", ["하이라이트"])
        self._artist("UC_idle", "I-dle", ["아이들"])
        self._artist("UC_csr", "CSR", ["첫사랑"])
        self._artist("UC_lay", "Lay", ["레이"])
        self._artist("UC_rei", "Rei", ["레이"])
        self._artist("UC_btob", "BtoB", ["비투비"])
        self._artist("UC_jsj", "Jung Seo Joo", None, source="manual")
        self._artist("UC_svt", "Seventeen", ["세븐틴"])
        self._artist("UC_enhypen", "Enhypens", ["엔하이픈"])
        self._artist("UC_bf", "BF", ["보이프렌드"])
        self._artist("UC_yena", "Choi Ye-na", ["최예나"])
        self._artist("UC_bravegirls", "Brave Girls", ["브레이브걸스"])
        self._artist("UC_fromis", "Fromis 9", ["프로미스나인"])
        self._artist("UC_wheein", "Wheein", ["휘인"])

    def _artist(self, channel_id, name, native_names, source="wikidata"):
        add_channel(self.conn, channel_id, display_name=name, source=source)
        if native_names is not None:
            self.conn.execute(
                "UPDATE channels SET native_names = ? WHERE channel_id = ?",
                (json.dumps(native_names, ensure_ascii=False), channel_id),
            )

    def _index(self):
        patterns, homes = catalog._confirmed_artists(self.conn)
        return song_grouping.build_artist_index(patterns["kpop"]), homes["kpop"], patterns["kpop"]

    def _kept(self, titles):
        index, _, _ = self._index()
        uploads = [{"video_id": f"v{i}", "title": t} for i, t in enumerate(titles)]
        kept, _ = catalog._prefilter_uploads(self.GATED, uploads, index, None)
        return [u["title"] for u in kept]

    def test_hangul_only_credits_pass_the_gate(self):
        titles = [
            "정서주 Digital Single ’꿈에‘ MV",
            "정서주 Digital Single ’꿈에‘ LIVE CLIP (Duet with 조덕배)",
            "[MV] 이창섭, 솔라 (마마무) - 혼자 깨어나도",
            "비투비 (BTOB) - 노래 (Official MV)",
        ]
        self.assertEqual(self._kept(titles), titles)

    def test_hangul_names_resolve_to_the_artist_home_channel(self):
        index, homes, _ = self._index()
        self.assertEqual(homes[index.match("정서주 Digital Single ’꿈에‘ MV")], ["UC_jsj"])
        self.assertEqual(homes[index.match("[MV] 김용선 - 노래")], ["UC_solar"])
        self.assertEqual(homes[index.match("[REC. FULL] 이창섭, 솔라 (마마무) - 혼자 깨어나도")], ["UC_btob"])

    def test_short_names_match_only_as_a_performer_credit(self):
        index, homes, patterns = self._index()
        self.assertIn("바다", patterns.performer_only_aliases)
        self.assertEqual(homes[index.match("바다 - 노래 (Official MV)")], ["UC_bada"])
        self.assertIsNone(index.match("[MV] 푸른 바다 위에서 노래해"))

    def test_common_word_name_matches_only_as_a_gloss(self):
        index, homes, _ = self._index()
        self.assertIsNone(index.match("[하이라이트] 결승 무대 모아보기"))
        self.assertEqual(homes[index.match("하이라이트(Highlight) - 노래 MV")], ["UC_highlight"])

    def test_wikidata_names_match_only_as_the_performer_credit(self):
        index, homes, patterns = self._index()
        self.assertIn("아이들", patterns.performer_only_aliases)
        for title in (
            "[MV] 어떤가수 - 아이들",
            "슈퍼맨이 돌아왔다 아이들의 하루",
            "[MV] 어떤가수 - 첫사랑",
            "[MV] Someone - First Love (첫사랑)",
            "KBS Entertain 아이들",
        ):
            with self.subTest(title=title):
                self.assertIsNone(index.match(title))
        self.assertEqual(homes[index.match("아이들 - 노래 MV")], ["UC_idle"])

    def test_hangul_gloss_of_a_latin_credit_names_the_artist(self):
        index, homes, _ = self._index()
        for title, home in (
            ("ENHYPEN (엔하이픈) 'FEVER' Official Teaser 2", "UC_enhypen"),
            ("[골든 웨이브] ENHYPEN (엔하이픈) - 'Bite Me' ♪ | JTBC 240504 방송", "UC_enhypen"),
            ("BOYFRIEND(보이프렌드) - 너와 나", "UC_bf"),
            ("#ENHYPEN (#엔하이픈) 'Knife' Official MV", "UC_enhypen"),
            ("YENA チェイェナ 최예나 - 착하다는 말이 제일 싫어 [Music Bank] | KBS WORLD TV 251026", "UC_yena"),
            ("브레이브걸스 디지털 싱글 '치맛바람' MV", "UC_bravegirls"),
        ):
            with self.subTest(title=title):
                self.assertEqual(homes[index.match(title)], [home])

    def test_performer_credit_the_title_scan_cannot_see_still_counts(self):
        index, _, _ = self._index()
        self.assertEqual(index.match("[MV] Whee In - water color"), "Wheein")
        self.assertEqual(index.match("[🔊8D Bank] fromis_9 - Vitamin ME | KBS WORLD TV 260731"), "Fromis 9")

    def test_name_claimed_by_two_artists_is_left_out(self):
        _, homes, _ = self._index()
        self.assertNotIn("레이", homes)
        self.assertIn("Lay", homes)

    def test_english_name_outranks_a_hangul_alias(self):
        index, _, _ = self._index()
        self.assertEqual(index.match("Seventeen 세븐틴 - 노래 MV"), "Seventeen")
        self.assertEqual(index.match("세븐틴 (Seventeen) - 노래 MV"), "Seventeen")

    def test_curated_alias_wins_over_a_wikidata_name(self):
        self._artist("UC_other", "Other", ["정서주"])
        index, homes, _ = self._index()
        self.assertEqual(homes[index.match("정서주 Digital Single ’꿈에‘ MV")], ["UC_jsj"])

    def test_adding_native_names_changes_the_roster_digest(self):
        _, _, before = self._index()
        self.conn.execute(
            "UPDATE channels SET native_names = ? WHERE channel_id = 'UC_bada'",
            (json.dumps(["바다", "최성희"], ensure_ascii=False),),
        )
        _, _, after = self._index()
        self.assertNotEqual(
            catalog._confirmed_artist_digest(before), catalog._confirmed_artist_digest(after),
        )


if __name__ == "__main__":
    unittest.main()
