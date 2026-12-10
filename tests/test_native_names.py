"""Native-script (Hangul) artist names from Wikidata and the alias file."""

import json
import unittest
from pathlib import Path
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


class GlossedNativeNameTest(unittest.TestCase):
    """A Hangul name next to a Latin credit names the act only when the credit is the act's own name."""

    def setUp(self):
        self.conn = make_db()
        for channel_id, name, native_names in (
            ("UC_babysoul", "Baby Soul", ["베이비소울", "이수정"]),
            ("UC_leo", "Leo", ["리오", "리오 리"]),
            ("UC_subin", "Subin", ["박수빈", "수빈"]),
            ("UC_soojin", "Soojin", ["서수진", "서탱", "수진"]),
            ("UC_kyuhyun", "Cho Kyuhyun", ["규현"]),
            ("UC_chuu", "Chuu", ["김지우", "츄"]),
            ("UC_uee", "Uee", ["김유진", "유이"]),
            ("UC_enhypen", "Enhypens", ["엔하이픈"]),
            ("UC_yena", "Choi Ye-na", ["최예나"]),
            ("UC_wheein", "Wheein", ["휘인"]),
            ("UC_fromis", "Fromis 9", ["프로미스나인"]),
            ("UC_txt", "Tomorrow X Together", ["투모로우바이투게더"]),
            ("UC_jaypark", "Jay Park", ["박재범"]),
            ("UC_kwoneunbi", "Kwon Eun-bi", ["권은비"]),
            ("UC_jsw", "Jeong Sewoon", ["정세운"]),
        ):
            add_channel(self.conn, channel_id, display_name=name)
            self.conn.execute(
                "UPDATE channels SET native_names = ? WHERE channel_id = ?",
                (json.dumps(native_names, ensure_ascii=False), channel_id),
            )
        patterns, homes = catalog._confirmed_artists(self.conn)
        self.homes = homes["kpop"]
        self.index = song_grouping.build_artist_index(patterns["kpop"])

    def test_a_different_latin_credit_is_not_the_act(self):
        for title in (
            "[Official Audio] CHAI (이수정) - Bloom",
            "CHAI(이수정) - ‘Alright’ (Official Audio)",
            "[Official Audio] 이수정(Crystal Lee) - 첫이별",
            "[MV] 리오 (RIO) - Ivy / Official Lyric Video",
            "수빈 (SOOBIN) 'Sunday Driver' Official MV",
            "[Official Audio] SUBEEN(수빈) - Dear. Love (사랑아, 나는 널)",
            "[Official Audio] 로닌 (Ronin), 수빈 (svbin) - Answer me",
            "[M/V] Sujin (수진) - Spring (봄)",
            "[Audio] Soojin Suh (서수진) - Colorist L - On The Hill (For Andrew Hill)",
            "[Official Audio] 규현 (Kyou Hyun) - 가야테마파크송",
            "[MV] Kim Jiwoo (김지우) - Journey (여행)",
            "[MV] 김유진 (YUJIN KIM) - Blank / Official Lyric Video",
        ):
            with self.subTest(title=title):
                self.assertIsNone(self.index.match(title))

    def test_the_act_own_latin_name_or_no_latin_credit_keeps_the_match(self):
        for title, home in (
            ("ENHYPEN (엔하이픈) 'FEVER' Official Teaser 2", "UC_enhypen"),
            ("YENA チェイェナ 최예나 - 착하다는 말이 제일 싫어 [Music Bank] | KBS WORLD TV 251026", "UC_yena"),
            ("[MV] 휘인 (Whee In) - water color", "UC_wheein"),
            ("[MV] 프로미스나인 (fromis_9) - FUN!", "UC_fromis"),
            ("Deja Vu - TOMORROW X TOGETHER(투모로우바이투게더) [뮤직뱅크 글로벌페스티벌 IN JAPAN]", "UC_txt"),
            ("다영 X 박재범 (DAYOUNG X Jay Park) - FLIRTY [더 시즌즈] | KBS 260821 방송", "UC_jaypark"),
            ("권은비 - 'Underwater' MV", "UC_kwoneunbi"),
            ("[MV] 정세운 - 노래", "UC_jsw"),
            ("[MV] 이수정 - 노래", "UC_babysoul"),
        ):
            with self.subTest(title=title):
                self.assertEqual(self.homes[self.index.match(title)], [home])


class LiveNativeNameOwnershipTest(unittest.TestCase):
    """
    Every native name the catalog accepts from the stored K-pop Wikidata
    names belongs to one act: no other channel, curated alias, act_types
    spelling or member act, or excluded artist uses the same name.
    """

    FIXTURE = Path(__file__).parent / "data" / "kpop_native_names.json"

    def setUp(self):
        self.conn = make_db()
        self.rows = json.loads(self.FIXTURE.read_text(encoding="utf-8"))
        for row in self.rows:
            add_channel(self.conn, row["channel_id"], display_name=row["display_name"], source=row["source"])
            if row["native_names"] is not None:
                self.conn.execute(
                    "UPDATE channels SET native_names = ? WHERE channel_id = ?",
                    (json.dumps(row["native_names"], ensure_ascii=False), row["channel_id"]),
                )

    def _owners_by_name(self):
        """
        Who uses each name key, read from the fixture and the yaml files: the
        act of a tracked channel, a curated alias, an act_types entry or an
        excluded artist. Groups maps every act to its group: the spellings of
        one act_types entry without an anchor are one act with the tracked acts
        they name; a member act or an excluded artist is its own act.
        """
        key = song_grouping.name_key
        tracked = {key(row["display_name"]) for row in self.rows}
        users: dict[str, set] = {}
        for row in self.rows:
            act = ("tracked", key(row["display_name"]))
            for name in (row["display_name"], *(row["native_names"] or ())):
                users.setdefault(key(name), set()).add(act)
        for alias, target, terms, _performer_only in discovery.artist_aliases("kpop"):
            if key(target) in tracked:
                for name in (alias, *terms):
                    users.setdefault(key(name), set()).add(("tracked", key(target)))
        groups: dict[tuple, tuple] = {}

        def group(act):
            while groups.get(act, act) != act:
                act = groups[act]
            return act

        for canon, anchor, terms, _performer_only, _act_type in discovery.act_classifier_aliases("kpop"):
            names = (canon, *terms)
            own = ("act_types", canon) if anchor is None else ("member", canon)
            if anchor is None:
                for name in names:
                    if key(name) in tracked:
                        groups[group(("tracked", key(name)))] = group(own)
            for name in names:
                users.setdefault(key(name), set()).add(own)
        for canon, terms in discovery.excluded_artists("kpop"):
            for name in (canon, *terms):
                users.setdefault(key(name), set()).add(("excluded", canon))
        return users, group

    def _assert_one_act_per_accepted_name(self):
        patterns, homes = catalog._confirmed_artists(self.conn)
        patterns, homes = patterns["kpop"], homes["kpop"]
        key = song_grouping.name_key
        users, group = self._owners_by_name()
        act_of_channel = {row["channel_id"]: ("tracked", key(row["display_name"])) for row in self.rows}
        accepted = sorted(patterns.native_latin)
        self.assertGreater(len(accepted), 300)
        for name in accepted:
            owners = {group(act) for act in users.get(key(name), ())}
            with self.subTest(name=name):
                self.assertEqual(owners, {group(act_of_channel[homes[name][0]])}, sorted(users.get(key(name), ())))
        return accepted

    def test_accepted_native_names_belong_to_one_act(self):
        self._assert_one_act_per_accepted_name()

    def test_a_member_act_does_not_join_a_tracked_act_of_the_same_name(self):
        patterns, _ = catalog._confirmed_artists(self.conn)
        self.assertEqual(patterns["kpop"].native_latin["박명은"], ("JIN",))

    def test_a_name_another_act_also_uses_is_left_out(self):
        real_members = discovery.act_classifier_aliases("kpop")
        real_excluded = discovery.excluded_artists("kpop")
        cases = (
            ("member", ("LEE SU JEONG", "Twice", ("이수정",), False, "female_solo"), None,
             "이수정", "[MV] 이수정 - 노래"),
            ("excluded", None, ("CHAI", ("CHAI", "이수정")), "이수정", "[MV] 이수정 - 노래"),
            ("homonym member", ("Subin", "Victon", ("Subin", "수빈", "SOOBIN"), False, "male_solo"), None,
             "수빈", "수빈 (SOOBIN) 'Sunday Driver' Official MV"),
            ("homonym excluded", None, ("Subin", ("Subin", "수빈", "SOOBIN")),
             "수빈", "수빈 (SOOBIN) 'Sunday Driver' Official MV"),
        )
        for label, member, excluded, native, title in cases:
            with self.subTest(label), mock.patch.object(
                discovery, "act_classifier_aliases", return_value=[*real_members, *([member] if member else [])],
            ), mock.patch.object(
                discovery, "excluded_artists", return_value=[*real_excluded, *([excluded] if excluded else [])],
            ):
                accepted = self._assert_one_act_per_accepted_name()
                self.assertNotIn(native, accepted)
                patterns, _ = catalog._confirmed_artists(self.conn)
                index = song_grouping.build_artist_index(patterns["kpop"])
                self.assertIsNone(index.match(title))


if __name__ == "__main__":
    unittest.main()
