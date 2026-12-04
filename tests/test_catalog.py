"""Checks artist lookup and existing uploads across channels."""

import unittest
from unittest import mock

from .context import make_db, add_channel, add_video

from registry import catalog, db, song_grouping


def _names(patterns_by_genre):
    return {genre: [name for name, _ in pairs] for genre, pairs in patterns_by_genre.items()}


class ExistingVideosTest(unittest.TestCase):
    """
    A song first catalogued from an aggregator or broadcast channel is
    anchored to the artist's own channel, but its video row stays on the
    aggregator. Matching only by videos.channel_id would never surface it,
    so the artist's own upload of that song would start a second song -
    and on a bootstrap the aggregators are catalogued first, so this is
    the common order rather than an edge case.
    """

    def setUp(self):
        self.conn = make_db()
        self.addCleanup(self.conn.close)
        add_channel(self.conn, "UC_aggregator", display_name="1theK", source="manual")
        add_channel(self.conn, "UC_artist", display_name="BTS")
        # Song discovered via the aggregator, anchored to the artist.
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (1, 'UC_artist', 'Dynamite', '2026-01-01')"
        )
        add_video(self.conn, "agg_vid", "UC_aggregator", title="[MV] BTS - Dynamite", song_id=1)
        self.conn.commit()

    def _ids(self, channel_id):
        return {r["video_id"] for r in catalog._existing_videos(self.conn, channel_id)}

    def test_artist_channel_sees_songs_anchored_to_it(self):
        """Without anchor matching, the artist's own MV duplicates the song."""
        self.assertEqual(self._ids("UC_artist"), {"agg_vid"})

    def test_channel_still_sees_its_own_videos(self):
        add_video(self.conn, "own_vid", "UC_artist", title="BTS - Butter")
        self.conn.commit()
        self.assertEqual(self._ids("UC_artist"), {"agg_vid", "own_vid"})

    def test_aggregator_still_sees_the_video_it_hosts(self):
        self.assertEqual(self._ids("UC_aggregator"), {"agg_vid"})

    def test_a_video_matching_both_halves_is_returned_once(self):
        """UNION, not UNION ALL - a duplicate row would skew canonical-title choice."""
        add_video(self.conn, "both", "UC_artist", title="BTS - Dynamite (Dance Practice)", song_id=1)
        self.conn.commit()
        rows = catalog._existing_videos(self.conn, "UC_artist")
        self.assertEqual(len(rows), len({r["video_id"] for r in rows}))

    def test_unrelated_channels_are_not_pulled_in(self):
        add_channel(self.conn, "UC_other", display_name="Other")
        add_video(self.conn, "other_vid", "UC_other")
        self.conn.commit()
        self.assertNotIn("other_vid", self._ids("UC_artist"))

    def test_ungrouped_videos_do_not_leak_across_channels(self):
        """song_id NULL must not join every other ungrouped video."""
        add_video(self.conn, "loose_agg", "UC_aggregator", title="Loose One")
        add_video(self.conn, "loose_art", "UC_artist", title="Loose Two")
        self.conn.commit()
        self.assertEqual(self._ids("UC_artist"), {"agg_vid", "loose_art"})

    def test_lookup_uses_an_index_rather_than_scanning_videos(self):
        plan = " ".join(
            row["detail"] for row in self.conn.execute(
                "EXPLAIN QUERY PLAN " + catalog._EXISTING_VIDEOS_SQL, {"channel_id": "UC_artist"}
            )
        )
        self.assertNotIn("SCAN videos", plan)


class ConfirmedArtistsTest(unittest.TestCase):
    def setUp(self):
        self.conn = make_db()
        self.addCleanup(self.conn.close)

    def test_primary_channel_has_most_tracked_videos_with_id_as_tiebreaker(self):
        add_channel(self.conn, "UC_first", "kpop", "Artist")
        add_channel(self.conn, "UC_second", "kpop", "Artist")
        add_channel(self.conn, "UC_third", "kpop", "Artist")
        _, channels = catalog._confirmed_artists(self.conn)
        self.assertEqual(channels["kpop"]["Artist"], ["UC_first", "UC_second", "UC_third"])

        add_video(self.conn, "tracked", "UC_third")
        patterns, channels = catalog._confirmed_artists(self.conn)
        self.assertEqual(_names(patterns), {"kpop": ["Artist"]})
        self.assertEqual(channels["kpop"]["Artist"], ["UC_third", "UC_first", "UC_second"])

    def test_artist_lookup_accepts_manual_artists_and_skips_shared_or_pinned_channels(self):
        add_channel(self.conn, "UC_label", "kpop", "Label Channel")
        self.conn.execute("UPDATE channels SET is_shared = 1 WHERE channel_id = 'UC_label'")
        add_channel(self.conn, "UC_manual", "kpop", "Manual Pick", "manual")
        add_channel(self.conn, "UC_pinned", "kpop", "Pinned Pick", "manual_video")

        patterns, channels = catalog._confirmed_artists(self.conn)
        self.assertEqual(_names(patterns), {"kpop": ["Manual Pick"]})
        self.assertEqual(channels, {"kpop": {"Manual Pick": ["UC_manual"]}})

    def test_blank_display_names_are_skipped(self):
        add_channel(self.conn, "UC_blank", "kpop", "   ", "wikidata")
        self.conn.commit()

        patterns, home_channels = catalog._confirmed_artists(self.conn)
        self.assertEqual(patterns, {})
        self.assertEqual(home_channels, {})

    def test_patterns_are_grouped_per_genre(self):
        add_channel(self.conn, "UC_bts", "kpop", "BTS", "wikidata")
        add_channel(self.conn, "UC_perfume", "jpop", "Perfume", "wikidata")
        self.conn.commit()

        patterns, _ = catalog._confirmed_artists(self.conn)
        names = _names(patterns)
        self.assertEqual(set(names), {"kpop", "jpop"})
        self.assertIn("BTS", names["kpop"])
        self.assertNotIn("Perfume", names["kpop"])
        self.assertEqual(names["jpop"], ["Perfume"])

    def test_names_with_regex_metacharacters_are_escaped_and_matchable(self):
        """Real display_names include things like (G)I-DLE, f(x) and MAMAMOO+."""
        for channel_id, name, hit, miss in [
            ("UC_gidle", "(G)I-DLE", "[(G)I-DLE] Queencard (Official MV)", "GIDLE Queencard"),
            ("UC_fx", "f(x)", "f(x) 4 Walls (Official MV)", "fx 4 Walls"),
            ("UC_mmm", "MAMAMOO+", "MAMAMOO+ - HIP", "MAMAMOO - HIP"),
        ]:
            with self.subTest(name=name):
                add_channel(self.conn, channel_id, "kpop", name, "wikidata")
                self.conn.commit()
                patterns, _ = catalog._confirmed_artists(self.conn)
                pattern = dict(patterns["kpop"])[name]
                self.assertTrue(pattern.search(hit))
                self.assertFalse(pattern.search(miss))

    def test_solo_and_stage_name_aliases_resolve_to_tracked_home_channels(self):
        add_channel(self.conn, "UC_twice", "kpop", "Twice", "wikidata")
        add_channel(self.conn, "UC_itzy", "kpop", "Itzy", "wikidata")
        add_channel(self.conn, "UC_baek", "kpop", "Byun Baek-hyun", "wikidata")
        self.conn.commit()

        patterns, channels = catalog._confirmed_artists(self.conn)
        index = song_grouping.build_artist_index(patterns["kpop"])

        self.assertEqual(index.match('NAYEON "POP!" M/V'), "NAYEON")
        self.assertEqual(channels["kpop"]["NAYEON"], ["UC_twice"])
        self.assertEqual(index.match('YUNA “Ice Cream” M/V'), "YUNA")
        self.assertEqual(channels["kpop"]["YUNA"], ["UC_itzy"])
        self.assertEqual(index.match("BAEKHYUN 백현 'Bambi' MV"), "BAEKHYUN")
        self.assertEqual(channels["kpop"]["BAEKHYUN"], ["UC_baek"])

    def test_aliases_do_not_override_standalone_artist_channels(self):
        add_channel(self.conn, "UC_twice", "kpop", "Twice", "wikidata")
        add_channel(self.conn, "UC_nayeon", "kpop", "NAYEON", "wikidata")
        self.conn.commit()

        _, channels = catalog._confirmed_artists(self.conn)
        self.assertEqual(channels["kpop"]["NAYEON"], ["UC_nayeon"])

    def test_member_aliases_yield_to_group_names_and_skip_common_words(self):
        for cid, name in (
            ("UC_nct127", "NCT 127"),
            ("UC_nct", "NCT"),
            ("UC_got7", "Got7"),
            ("UC_enhypen", "Enhypen"),
            ("UC_shinee", "SHINee"),
            ("UC_rv", "Red Velvet"),
            ("UC_twice", "Twice"),
            ("UC_itzy", "Itzy"),
        ):
            add_channel(self.conn, cid, "kpop", name, "wikidata")
        self.conn.commit()

        patterns, channels = catalog._confirmed_artists(self.conn)
        index = song_grouping.build_artist_index(patterns["kpop"])

        self.assertEqual(index.match("[#TAEYONG Focus] NCT 127 'Regular' Dance Practice"), "NCT 127")
        self.assertEqual(index.match('[Mark 직캠(Fancam)] GOT7 "딱 좋아(Just right)" Stage'), "Got7")
        self.assertEqual(index.match("[EN-TER key] 'Drunk-Dazed' Stage CAM - ENHYPEN (엔하이픈)"), "Enhypen")
        self.assertIsNone(index.match("[Dance Practice] 강다니엘(KANGDANIEL) - Joy Ride (Rehearsal ver.)"))
        self.assertIsNone(index.match("럭키(LUCK KEY) M/V 뮤직비디오 (조정민-JO JUNG MIN)"))
        self.assertIsNone(index.match("[MV] CNBLUE (씨엔블루) _ Killer Joy"))
        self.assertIsNone(index.match("&TEAM 'Mark on Me' Official MV"))
        self.assertIsNone(index.match("[M/V] 김유나 (KIM YUNA) - 마중"))
        self.assertEqual(index.match("TAEYONG 태용 '샤랄라 (SHALALA)' MV"), "TAEYONG")
        self.assertEqual(channels["kpop"]["TAEYONG"], ["UC_nct"])
        self.assertEqual(index.match("KEY 키 '가솔린 (Gasoline)' MV"), "KEY")
        self.assertEqual(index.match("KEY キー 'Tongue Tied' MV"), "KEY")
        self.assertEqual(channels["kpop"]["KEY"], ["UC_shinee"])
        self.assertEqual(index.match("TEN 텐 'STUNNER' MV"), "TEN")
        self.assertEqual(index.match("TEN テン 'Silence' MV"), "TEN")
        self.assertEqual(channels["kpop"]["TEN"], ["UC_nct"])
        self.assertEqual(index.match("MARK 마크 '1999' MV"), "MARK")
        self.assertEqual(channels["kpop"]["MARK"], ["UC_nct"])
        self.assertEqual(index.match("JOY 조이 '안녕 (Hello)' MV"), "JOY")
        self.assertEqual(channels["kpop"]["JOY"], ["UC_rv"])
        self.assertEqual(index.match_performer("KEY 키 '가솔린 (Gasoline)' MV"), "KEY")
        self.assertEqual(index.match_performer("TEN 텐 'STUNNER' MV"), "TEN")
        self.assertEqual(index.match_performer("MARK 마크 '1999' MV"), "MARK")
        self.assertEqual(index.match_performer("JOY 조이 '안녕 (Hello)' MV"), "JOY")
        self.assertEqual(index.match_performer("NCT U 엔시티 유 'BOSS' Dance Practice"), "NCT U")
        self.assertEqual(channels["kpop"]["NCT U"], ["UC_nct"])

    def test_txt_ace_and_svt_aliases_resolve_to_tracked_artists(self):
        add_channel(self.conn, "UC_txt", "kpop", "Tomorrow X Together", "wikidata")
        add_channel(self.conn, "UC_ace", "kpop", "A.C.E", "wikidata")
        add_channel(self.conn, "UC_svt", "kpop", "Seventeen", "wikidata")
        self.conn.commit()

        patterns, channels = catalog._confirmed_artists(self.conn)
        index = song_grouping.build_artist_index(patterns["kpop"])

        self.assertEqual(index.match("TXT (투모로우바이투게더) 'Sweet Dreams' Official MV"), "TXT")
        self.assertEqual(channels["kpop"]["TXT"], ["UC_txt"])
        self.assertEqual(index.match("에이스 (ACE) - MALA BACHATA Official M/V"), "ACE")
        self.assertEqual(index.match("ACE(에이스) - MALA BACHATA Official M/V"), "ACE")
        self.assertIsNone(index.match("Other Artist - Ace of Spades Official MV"))
        self.assertEqual(channels["kpop"]["ACE"], ["UC_ace"])
        self.assertEqual(index.match("SVT (세븐틴) 'Super' Official MV"), "SVT")
        self.assertEqual(channels["kpop"]["SVT"], ["UC_svt"])

    def test_shared_match_and_ace_collab_anchor_via_confirmed_artists(self):
        for cid, name in (
            ("UC_taeyang", "Taeyang"),
            ("UC_cl", "CL"),
            ("UC_rain", "Rain"),
            ("UC_triples", "TripleS"),
            ("UC_wjsn", "WJSN"),
            ("UC_exo", "EXO"),
            ("UC_rescene", "Rescene"),
            ("UC_ace", "A.C.E"),
            ("UC_forestella", "Forestella"),
            ("UC_lsf", "LE SSERAFIM"),
            ("UC_stayc", "STAYC"),
            ("UC_txt", "Tomorrow X Together"),
        ):
            add_channel(self.conn, cid, "kpop", name, "wikidata")
        self.conn.commit()

        patterns, channels = catalog._confirmed_artists(self.conn)
        index = song_grouping.build_artist_index(patterns["kpop"])

        for rejected in (
            "MV | 김태양 (TaeYang Kim) - Rather Be Alone",
            "[MV] 아륜 (A Ryun) - cl♡ver | Official Music Video",
            "A Ryun - Dancing With Rain",
            "A Ryun - Down by Rain",
            "A Ryun / Rain - Official Music Video",
        ):
            with self.subTest(rejected=rejected):
                self.assertIsNone(index.match(rejected))

        self.assertEqual(
            index.match("MV / 서다현 (tripleS) - Like You / 러브 와이파이 궁 OST Part.1"),
            "TripleS",
        )
        self.assertEqual(
            index.match("MV | 서다현 (tripleS) - Like You | 러브 와이파이 궁 OST Part.1"),
            "TripleS",
        )
        self.assertEqual(index.match("[MV] 우주소녀 더 블랙 (WJSN THE BLACK) - Easy"), "WJSN")
        self.assertEqual(index.match("ZHOUMI 조미 'Rewind (feat. 찬열 of EXO)' MV"), "EXO")
        self.assertEqual(
            index.match("[MV] HANHAE(한해), Moon Se Yoon(문세윤) _ Love Again (feat. 제나 of RESCENE)"),
            "Rescene",
        )
        self.assertEqual(index.match("LE SSERAFIM FEARLESS OFFICIAL M/V"), "LE SSERAFIM")
        self.assertEqual(
            index.match("[🌈Color Coded Lyric] BEBE - STAYC ステイシー 스테이씨 | KBS WORLD TV"),
            "STAYC",
        )
        self.assertEqual(
            index.match("'Guilty - YEONJUN (Original Song: 태민(TAEMIN))' stage @ PRESENT X TOGETHER | T:TIME | TXT"),
            "TXT",
        )

        collab = "[MV] A.C.E(에이스),SHY(손호영),Forestella(포레스텔라) _ Christmas Time"
        self.assertEqual(index.match(collab), "A.C.E")
        self.assertEqual(index.match_performer(collab), "A.C.E")
        self.assertEqual(index.match("에이스 (ACE) - MALA BACHATA Official M/V"), "ACE")
        self.assertEqual(channels["kpop"]["ACE"], ["UC_ace"])

    def test_starship_slash_collab_upload_merges_into_seeded_ive_song(self):
        conn = make_db(keep_open=True)
        self.addCleanup(conn.really_close)
        add_channel(conn, "UC_ive", "kpop", "IVE", "wikidata")
        add_channel(conn, "UC_starship", "kpop", "Starship Entertainment", "manual")
        conn.execute(
            "UPDATE channels SET is_shared = 1, require_confirmed_artist = 0 "
            "WHERE channel_id = 'UC_starship'"
        )
        conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (1, 'UC_ive', 'THE SQUAD / IVE - Renegade (Official Audio)', '2026-12-01')"
        )
        add_video(
            conn, "ive_audio", "UC_ive",
            title="THE SQUAD / IVE - Renegade (Official Audio)",
            published_at="2026-12-01T00:00:00Z",
            song_id=1,
        )
        conn.commit()

        uploads = [{
            "video_id": "Zsxo-9dW_2Y",
            "title": "THE SQUAD / IVE - Renegade MV",
            "published_at": "2026-12-02T00:00:00Z",
        }]

        with mock.patch.object(db, "get_connection", return_value=conn), \
             mock.patch.object(catalog, "get_client", return_value=mock.Mock()), \
             mock.patch.object(catalog, "_prefetch_channel_statuses",
                               return_value={"UC_starship": ("PL_starship", 2403)}), \
             mock.patch.object(catalog, "_list_new_uploads", return_value=uploads), \
             mock.patch.object(catalog, "_fetch_video_details",
                               return_value={"Zsxo-9dW_2Y": {"duration": 200, "tags": []}}), \
             mock.patch.object(song_grouping, "call_gemini", side_effect=AssertionError("AI must not run")):
            added = catalog.sync_videos(["UC_starship"], use_ai=False)

        self.assertEqual(added, 1)
        songs = conn.execute("SELECT song_id, channel_id FROM songs").fetchall()
        self.assertEqual([(r["song_id"], r["channel_id"]) for r in songs], [(1, "UC_ive")])
        row = conn.execute("SELECT song_id FROM videos WHERE video_id = 'Zsxo-9dW_2Y'").fetchone()
        self.assertEqual(row["song_id"], 1)


if __name__ == "__main__":
    unittest.main()
