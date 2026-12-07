"""
Guards merge_versions, which merges already-grouped `songs` rows split
only by an arrangement or language tag.

What is pinned here mirrors test_decouple.py's concerns for the same
reason: this also merges view counts across chart entries, so it refuses to
act without confirmation, takes a backup first, never touches videos
directly, and its clustering must respect the same channel-anchor and
artist scoping song_grouping's matching uses - a merge across the wrong
scope silently fuses two different songs' view counts.
"""

import unittest
from pathlib import Path
from unittest import mock

from .context import make_db, add_channel, add_video

from registry import db, merge_versions


class MergeVersionsTest(unittest.TestCase):
    def setUp(self):
        self.conn = make_db(keep_open=True)
        self.addCleanup(self.conn.really_close)
        add_channel(self.conn, "UC_k", "kpop", "Kpop Act", "wikidata")
        add_channel(self.conn, "UC_j", "jpop", "Jpop Act", "wikidata")
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) VALUES "
            "(1,'UC_k','Dynamite','2026-01-01'),"                 # survives, gains video 3
            "(2,'UC_k','Dynamite (Remix)','2026-01-01'),"         # merges into 1
            "(3,'UC_k','Lonely Song','2026-01-01'),"               # unrelated, stays alone
            "(4,'UC_j','Dynamite','2026-01-01')"                   # other genre/channel, stays alone
        )
        add_video(self.conn, "k1", "UC_k", title="Dynamite (Official MV)", song_id=1)
        add_video(self.conn, "k2", "UC_k", title="Dynamite (Remix)", song_id=2)
        add_video(self.conn, "k3", "UC_k", title="Lonely Song (Official MV)", song_id=3)
        add_video(self.conn, "j1", "UC_j", title="Dynamite (Official MV)", song_id=4)
        self.conn.commit()

        for target in ("get_connection",):
            p = mock.patch.object(db, target, return_value=self.conn)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.object(
            merge_versions, "_write_backup",
            return_value=Path("data/registry.20260101-000000.pre-merge-versions.db"),
        )
        self.write_backup = p.start()
        self.addCleanup(p.stop)

    def _song_ids(self):
        return {r["song_id"] for r in self.conn.execute("SELECT song_id FROM songs")}

    def _video_song_map(self):
        return {r["video_id"]: r["song_id"] for r in self.conn.execute("SELECT video_id, song_id FROM videos")}

    def test_find_clusters_groups_a_remix_with_the_plain_song_only(self):
        clusters = merge_versions.find_clusters(self.conn)
        self.assertEqual(clusters, [[1, 2]])

    def test_cross_channel_songs_never_cluster_even_with_the_same_title(self):
        """Song 4 (UC_j, 'Dynamite') must never merge with song 1 (UC_k,
        'Dynamite') - clustering is anchor-channel-scoped, same as
        song_grouping's own matching."""
        clusters = merge_versions.find_clusters(self.conn)
        merged_ids = {sid for cluster in clusters for sid in cluster}
        self.assertNotIn(4, merged_ids)

    def test_summarise_counts_the_merge(self):
        clusters = merge_versions.find_clusters(self.conn)
        s = merge_versions.summarise(self.conn, clusters)
        self.assertEqual(s["songs_before"], 4)
        self.assertEqual(s["clusters"], 1)
        self.assertEqual(s["songs_after"], 3)
        self.assertEqual(s["videos_touched"], 2)

    def test_cancelling_changes_nothing(self):
        with mock.patch("builtins.input", return_value="no"):
            self.assertFalse(merge_versions.merge_versions())
        self.assertEqual(self._song_ids(), {1, 2, 3, 4})
        self.write_backup.assert_not_called()

    def test_a_bare_yes_does_not_confirm(self):
        for answer in ("y", "yes", "Y", ""):
            with self.subTest(answer=answer):
                with mock.patch("builtins.input", return_value=answer):
                    self.assertFalse(merge_versions.merge_versions())
        self.assertEqual(self._song_ids(), {1, 2, 3, 4})

    def test_confirming_merges_lowest_song_id_survives(self):
        with mock.patch("builtins.input", return_value="merge"):
            changed = merge_versions.merge_versions()
        self.assertTrue(changed)
        self.assertEqual(self._song_ids(), {1, 3, 4})  # song 2 gone, nothing else touched

    def test_videos_are_reassigned_to_the_survivor(self):
        with mock.patch("builtins.input", return_value="merge"):
            merge_versions.merge_versions()
        songs = self._video_song_map()
        self.assertEqual(songs["k1"], 1)
        self.assertEqual(songs["k2"], 1)  # was song 2, now merged into 1
        self.assertEqual(songs["k3"], 3)  # unrelated song untouched
        self.assertEqual(songs["j1"], 4)  # other channel untouched

    def test_canonical_title_resets_to_the_shortest_video_title(self):
        """'Dynamite (Remix)' (17 chars) is shorter than 'Dynamite (Official
        MV)' (23 chars) - the convention is literal shortest string, same
        as docs/manual-grouping-prompt.md's "How to apply a merge"."""
        with mock.patch("builtins.input", return_value="merge"):
            merge_versions.merge_versions()
        title = self.conn.execute(
            "SELECT canonical_title FROM songs WHERE song_id = 1"
        ).fetchone()["canonical_title"]
        self.assertEqual(title, "Dynamite (Remix)")

    def test_no_videos_are_deleted(self):
        before = self.conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0]
        with mock.patch("builtins.input", return_value="merge"):
            merge_versions.merge_versions()
        after = self.conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0]
        self.assertEqual(before, after)

    def test_a_backup_is_taken_before_writing(self):
        with mock.patch("builtins.input", return_value="merge"):
            merge_versions.merge_versions()
        self.write_backup.assert_called_once_with()

    def test_assume_yes_skips_the_prompt(self):
        with mock.patch("builtins.input", side_effect=AssertionError("must not prompt")):
            self.assertTrue(merge_versions.merge_versions(assume_yes=True))
        self.assertEqual(self._song_ids(), {1, 3, 4})

    def test_nothing_to_merge_is_a_no_op_without_prompting(self):
        merge_versions.merge_versions(assume_yes=True)  # merges the one real cluster
        with mock.patch("builtins.input", side_effect=AssertionError("must not prompt")):
            self.assertFalse(merge_versions.merge_versions())

    def test_genre_scope_leaves_other_genres_alone(self):
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) VALUES "
            "(5,'UC_j','Dynamite (Remix)','2026-01-01')"
        )
        add_video(self.conn, "j2", "UC_j", title="Dynamite (Remix)", song_id=5)
        self.conn.commit()

        merge_versions.merge_versions(genre="kpop", assume_yes=True)
        self.assertEqual(self._song_ids(), {1, 3, 4, 5})  # 4/5 (jpop) untouched, 2 merged away

    def test_merges_across_an_artists_multiple_channels_and_shared_anchors(self):
        add_channel(self.conn, "UC_itzy_kr", "kpop", "Itzy", "wikidata")
        add_channel(self.conn, "UC_itzy_jp", "kpop", "Itzy", "wikidata")
        add_channel(self.conn, "UC_jyp", "kpop", "JYP Entertainment", "manual")
        self.conn.execute("UPDATE channels SET is_shared = 1 WHERE channel_id = 'UC_jyp'")
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) VALUES "
            "(10, 'UC_jyp', 'ITZY \"WANNABE\" M/V @ITZY', '2026-01-01'),"
            "(11, 'UC_itzy_kr', 'ITZY \"WANNABE\" Dance Practice', '2026-01-01'),"
            "(12, 'UC_itzy_jp', 'ITZY「WANNABE -Japanese ver.-」Music Video', '2026-01-01')"
        )
        add_video(self.conn, "w1", "UC_jyp", title='ITZY "WANNABE" M/V @ITZY', song_id=10)
        add_video(self.conn, "w2", "UC_itzy_kr", title='ITZY "WANNABE" Dance Practice', song_id=11)
        add_video(self.conn, "w3", "UC_itzy_jp", title='ITZY「WANNABE -Japanese ver.-」Music Video', song_id=12)
        self.conn.commit()

        clusters = merge_versions.find_clusters(self.conn, genre="kpop")
        self.assertIn([10, 11, 12], [sorted(c) for c in clusters])

        merge_versions.merge_versions(genre="kpop", assume_yes=True)
        anchor = self.conn.execute(
            "SELECT channel_id FROM songs WHERE song_id = 10"
        ).fetchone()["channel_id"]
        self.assertIn(anchor, {"UC_itzy_kr", "UC_itzy_jp"})

    def test_merges_when_a_member_video_matches_even_if_canonical_title_differs(self):
        add_channel(self.conn, "UC_twice", "kpop", "Twice", "wikidata")
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) VALUES "
            "(20, 'UC_twice', 'TWICE \"I CAN''T STOP ME\" M/V', '2026-01-01'),"
            "(21, 'UC_twice', 'Choreography Video ''I CAN''T STOP ME''', '2026-01-01')"
        )
        add_video(self.conn, "t1", "UC_twice", title='TWICE "I CAN\'T STOP ME" M/V', song_id=20)
        add_video(self.conn, "t2", "UC_twice", title="Choreography Video 'I CAN'T STOP ME'", song_id=21)
        add_video(self.conn, "t3", "UC_twice", title='TWICE "I CAN\'T STOP ME" Dance Practice Video', song_id=21)
        self.conn.commit()

        clusters = merge_versions.find_clusters(self.conn, genre="kpop")
        self.assertIn([20, 21], [sorted(c) for c in clusters])

    def test_shared_channel_guest_feature_does_not_merge_into_guest_channel(self):
        add_channel(self.conn, "UC_guest", "kpop", "EXO", "wikidata")
        add_channel(self.conn, "UC_sm", "kpop", "SMTOWN", "manual")
        self.conn.execute("UPDATE channels SET is_shared = 1 WHERE channel_id = 'UC_sm'")
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) VALUES "
            "(30, 'UC_sm', 'ZHOUMI ''Rewind (feat. 찬열 of EXO)'' MV', '2026-01-01'),"
            "(31, 'UC_guest', 'ZHOUMI ''Rewind (feat. 찬열 of EXO)'' Live Clip', '2026-01-01')"
        )
        add_video(self.conn, "g1", "UC_sm", title="ZHOUMI 'Rewind (feat. 찬열 of EXO)' MV", song_id=30)
        add_video(self.conn, "g2", "UC_guest", title="ZHOUMI 'Rewind (feat. 찬열 of EXO)' Live Clip", song_id=31)
        self.conn.commit()

        clusters = merge_versions.find_clusters(self.conn, genre="kpop")
        self.assertNotIn([30, 31], [sorted(c) for c in clusters])

    def test_merges_manual_video_and_wikidata_song_reanchoring_to_artist_in_either_id_order(self):
        add_channel(self.conn, "UC_rose", "kpop", "Rosé", "wikidata")
        add_channel(self.conn, "UC_bruno", "kpop", "Bruno Mars", "manual_video")

        for manual_first in (False, True):
            with self.subTest(manual_first=manual_first):
                self.conn.execute("DELETE FROM videos WHERE video_id IN ('apt_r', 'apt_b')")
                self.conn.execute("DELETE FROM songs WHERE song_id IN (40, 41)")
                if manual_first:
                    self.conn.execute(
                        "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) VALUES "
                        "(40, 'UC_bruno', 'ROSÉ & Bruno Mars - APT. (Official Lyric Video)', '2026-01-01'),"
                        "(41, 'UC_rose', 'ROSÉ & Bruno Mars - APT. (Official Music Video)', '2026-01-01')"
                    )
                    add_video(self.conn, "apt_b", "UC_bruno", title="ROSÉ & Bruno Mars - APT. (Official Lyric Video)", song_id=40)
                    add_video(self.conn, "apt_r", "UC_rose", title="ROSÉ & Bruno Mars - APT. (Official Music Video)", song_id=41)
                else:
                    self.conn.execute(
                        "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) VALUES "
                        "(40, 'UC_rose', 'ROSÉ & Bruno Mars - APT. (Official Music Video)', '2026-01-01'),"
                        "(41, 'UC_bruno', 'ROSÉ & Bruno Mars - APT. (Official Lyric Video)', '2026-01-01')"
                    )
                    add_video(self.conn, "apt_r", "UC_rose", title="ROSÉ & Bruno Mars - APT. (Official Music Video)", song_id=40)
                    add_video(self.conn, "apt_b", "UC_bruno", title="ROSÉ & Bruno Mars - APT. (Official Lyric Video)", song_id=41)
                self.conn.commit()

                with mock.patch.object(merge_versions.discovery, "manual_videos", return_value=[]):
                    clusters = merge_versions.find_clusters(self.conn, genre="kpop")
                    self.assertIn([40, 41], [sorted(c) for c in clusters])
                    merge_versions.merge_versions(genre="kpop", assume_yes=True)

                anchor = self.conn.execute(
                    "SELECT channel_id FROM songs WHERE song_id = 40"
                ).fetchone()["channel_id"]
                self.assertEqual(anchor, "UC_rose")
                self.assertIsNone(
                    self.conn.execute("SELECT 1 FROM songs WHERE song_id = 41").fetchone()
                )

    def test_merges_two_manual_video_songs_and_reanchors_to_confirmed_artist(self):
        add_channel(self.conn, "UC_jennie", "kpop", "Jennie", "wikidata")
        add_channel(self.conn, "UC_weeknd", "kpop", "The Weeknd", "manual_video")
        add_channel(self.conn, "UC_weeknd_vevo", "kpop", "TheWeekndVEVO", "manual_video")
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) VALUES "
            "(50, 'UC_weeknd', 'The Weeknd, JENNIE & Lily Rose Depp - One Of The Girls (Official Audio)', '2026-01-01'),"
            "(51, 'UC_weeknd_vevo', 'The Weeknd, JENNIE & Lily Rose Depp - One Of The Girls (Official Video)', '2026-01-01')"
        )
        add_video(
            self.conn, "ootg1", "UC_weeknd",
            title="The Weeknd, JENNIE & Lily Rose Depp - One Of The Girls (Official Audio)", song_id=50,
        )
        add_video(
            self.conn, "ootg2", "UC_weeknd_vevo",
            title="The Weeknd, JENNIE & Lily Rose Depp - One Of The Girls (Official Video)", song_id=51,
        )
        self.conn.commit()

        with mock.patch.object(merge_versions.discovery, "manual_videos", return_value=[]):
            clusters = merge_versions.find_clusters(self.conn, genre="kpop")
            self.assertIn([50, 51], [sorted(c) for c in clusters])
            merge_versions.merge_versions(genre="kpop", assume_yes=True)

        anchor = self.conn.execute("SELECT channel_id FROM songs WHERE song_id = 50").fetchone()["channel_id"]
        self.assertEqual(anchor, "UC_jennie")

    def test_merges_standalone_manual_video_pair_without_merging_untargeted_feat_into_guest(self):
        add_channel(self.conn, "UC_ultra", "kpop", "Ultra Records", "manual_video")
        add_channel(self.conn, "UC_aoki", "kpop", "Steve Aoki", "manual_video")
        add_channel(self.conn, "UC_idle", "kpop", "(G)I-DLE", "wikidata")
        add_channel(self.conn, "UC_riot", "kpop", "League of Legends", "manual_video")
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) VALUES "
            "(60, 'UC_ultra', 'Steve Aoki - Waste It On Me feat. BTS (Official Video)', '2026-01-01'),"
            "(61, 'UC_aoki', 'Steve Aoki - Waste It On Me feat. BTS (Lyric Video)', '2026-01-01'),"
            "(62, 'UC_riot', 'K/DA - POP/STARS (ft. Madison Beer, (G)I-DLE, Jaira Burns)', '2026-01-01'),"
            "(63, 'UC_idle', 'K/DA - POP/STARS (ft. Madison Beer, (G)I-DLE, Jaira Burns) Live', '2026-01-01')"
        )
        add_video(self.conn, "w_u", "UC_ultra", title="Steve Aoki - Waste It On Me feat. BTS (Official Video)", song_id=60)
        add_video(self.conn, "w_a", "UC_aoki", title="Steve Aoki - Waste It On Me feat. BTS (Lyric Video)", song_id=61)
        add_video(
            self.conn, "kda_r", "UC_riot",
            title="K/DA - POP/STARS (ft. Madison Beer, (G)I-DLE, Jaira Burns)", song_id=62,
        )
        add_video(
            self.conn, "kda_i", "UC_idle",
            title="K/DA - POP/STARS (ft. Madison Beer, (G)I-DLE, Jaira Burns) Live", song_id=63,
        )
        self.conn.commit()

        with mock.patch.object(merge_versions.discovery, "manual_videos", return_value=[]):
            clusters = merge_versions.find_clusters(self.conn, genre="kpop")
            sorted_clusters = [sorted(c) for c in clusters]
            self.assertIn([60, 61], sorted_clusters)
            self.assertNotIn([62, 63], sorted_clusters)
            merge_versions.merge_versions(genre="kpop", assume_yes=True)

        self.assertEqual(
            self.conn.execute("SELECT channel_id FROM songs WHERE song_id = 60").fetchone()["channel_id"],
            "UC_ultra",
        )
        self.assertIsNotNone(self.conn.execute("SELECT 1 FROM songs WHERE song_id = 62").fetchone())
        self.assertIsNotNone(self.conn.execute("SELECT 1 FROM songs WHERE song_id = 63").fetchone())

    def test_merges_explicit_yaml_targeted_feat_song_with_target_artist(self):
        add_channel(self.conn, "UC_bts", "kpop", "BTS", "wikidata")
        add_channel(self.conn, "UC_charlie", "kpop", "Charlie Puth", "manual_video")
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) VALUES "
            "(70, 'UC_charlie', 'Charlie Puth - Left And Right (feat. Jung Kook of BTS) [Official Video]', '2026-01-01'),"
            "(71, 'UC_bts', 'Charlie Puth - Left And Right (feat. Jung Kook of BTS) (Live)', '2026-01-01')"
        )
        add_video(
            self.conn, "lr_c", "UC_charlie",
            title="Charlie Puth - Left And Right (feat. Jung Kook of BTS) [Official Video]", song_id=70,
        )
        add_video(
            self.conn, "lr_b", "UC_bts",
            title="Charlie Puth - Left And Right (feat. Jung Kook of BTS) (Live)", song_id=71,
        )
        self.conn.commit()

        pinned = [
            {
                "video_id": "lr_c",
                "channel_id": "UC_charlie",
                "genre": "kpop",
                "display_name": "Left And Right",
                "artist": "BTS",
            },
        ]
        with mock.patch.object(merge_versions.discovery, "manual_videos", return_value=pinned):
            clusters = merge_versions.find_clusters(self.conn, genre="kpop")
            self.assertIn([70, 71], [sorted(c) for c in clusters])
            merge_versions.merge_versions(genre="kpop", assume_yes=True)

        anchor = self.conn.execute("SELECT channel_id FROM songs WHERE song_id = 70").fetchone()["channel_id"]
        self.assertEqual(anchor, "UC_bts")

    def test_merges_sibling_manual_video_pins_when_only_one_names_artist_and_reanchors(self):
        cases = [
            ("targeted_lower_id", "UC_ultra", "UC_aoki"),
            ("untargeted_lower_id", "UC_aoki", "UC_ultra"),
            ("targeted_already_on_artist_anchor", "UC_bts", "UC_aoki"),
        ]
        for label, first_anchor, second_anchor in cases:
            with self.subTest(case=label):
                self.conn.execute("DELETE FROM videos")
                self.conn.execute("DELETE FROM songs")
                self.conn.execute("DELETE FROM channels")
                add_channel(self.conn, "UC_bts", "kpop", "BTS", "wikidata")
                add_channel(self.conn, "UC_ultra", "kpop", "Ultra Records", "manual_video")
                add_channel(self.conn, "UC_aoki", "kpop", "Steve Aoki", "manual_video")
                first_video_channel = "UC_ultra" if first_anchor in ("UC_ultra", "UC_bts") else "UC_aoki"
                second_video_channel = "UC_aoki" if first_video_channel == "UC_ultra" else "UC_ultra"
                first_vid = "w_u" if first_video_channel == "UC_ultra" else "w_a"
                second_vid = "w_a" if first_vid == "w_u" else "w_u"
                self.conn.execute(
                    "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) VALUES "
                    "(80, ?, 'Steve Aoki - Waste It On Me feat. BTS (Official Video)', '2026-01-01'),"
                    "(81, ?, 'Steve Aoki - Waste It On Me feat. BTS (Lyric Video)', '2026-01-01')",
                    (first_anchor, second_anchor),
                )
                add_video(
                    self.conn, first_vid, first_video_channel,
                    title="Steve Aoki - Waste It On Me feat. BTS (Official Video)", song_id=80,
                )
                add_video(
                    self.conn, second_vid, second_video_channel,
                    title="Steve Aoki - Waste It On Me feat. BTS (Lyric Video)", song_id=81,
                )
                self.conn.commit()

                pinned = [
                    {
                        "video_id": "w_u",
                        "channel_id": "UC_ultra",
                        "genre": "kpop",
                        "display_name": "Waste It On Me (Official Video)",
                        "artist": "BTS",
                    },
                    {
                        "video_id": "w_a",
                        "channel_id": "UC_aoki",
                        "genre": "kpop",
                        "display_name": "Waste It On Me (Lyric Video)",
                    },
                ]
                with mock.patch.object(merge_versions.discovery, "manual_videos", return_value=pinned):
                    clusters = merge_versions.find_clusters(self.conn, genre="kpop")
                    self.assertEqual([sorted(c) for c in clusters], [[80, 81]])
                    changed = merge_versions.merge_versions(genre="kpop", assume_yes=True)

                self.assertTrue(changed)
                rows = self.conn.execute("SELECT song_id, channel_id FROM songs").fetchall()
                self.assertEqual([(r["song_id"], r["channel_id"]) for r in rows], [(80, "UC_bts")])
                vids = self.conn.execute("SELECT video_id, song_id FROM videos ORDER BY video_id").fetchall()
                self.assertEqual([(r["video_id"], r["song_id"]) for r in vids], [("w_a", 80), ("w_u", 80)])

    def test_manual_video_title_matching_keeps_different_artists_and_untargeted_wikidata_separate(self):
        self.conn.execute("DELETE FROM videos")
        self.conn.execute("DELETE FROM songs")
        self.conn.execute("DELETE FROM channels")
        add_channel(self.conn, "UC_ch1", "kpop", "Label One", "manual_video")
        add_channel(self.conn, "UC_ch2", "kpop", "Label Two", "manual_video")
        add_channel(self.conn, "UC_idle", "kpop", "(G)I-DLE", "wikidata")
        add_channel(self.conn, "UC_riot", "kpop", "League of Legends", "manual_video")
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) VALUES "
            "(90, 'UC_ch1', 'Artist A - Closer (Official Video)', '2026-01-01'),"
            "(91, 'UC_ch2', 'Artist B - Closer (Lyric Video)', '2026-01-01'),"
            "(92, 'UC_riot', 'K/DA - POP/STARS (ft. Madison Beer, (G)I-DLE, Jaira Burns)', '2026-01-01'),"
            "(93, 'UC_idle', 'K/DA - POP/STARS (ft. Madison Beer, (G)I-DLE, Jaira Burns) Live', '2026-01-01')"
        )
        add_video(self.conn, "c_a", "UC_ch1", title="Artist A - Closer (Official Video)", song_id=90)
        add_video(self.conn, "c_b", "UC_ch2", title="Artist B - Closer (Lyric Video)", song_id=91)
        add_video(
            self.conn, "kda_r", "UC_riot",
            title="K/DA - POP/STARS (ft. Madison Beer, (G)I-DLE, Jaira Burns)", song_id=92,
        )
        add_video(
            self.conn, "kda_i", "UC_idle",
            title="K/DA - POP/STARS (ft. Madison Beer, (G)I-DLE, Jaira Burns) Live", song_id=93,
        )
        self.conn.commit()

        with mock.patch.object(merge_versions.discovery, "manual_videos", return_value=[]):
            clusters = merge_versions.find_clusters(self.conn, genre="kpop")
        self.assertEqual(clusters, [])

    def test_manual_video_title_matching_keeps_conflicting_resolved_artists_separate(self):
        cases = [
            ("manual_video_yaml_targets", "UC_ch1", "UC_ch2"),
            ("already_reanchored_artist_channels", "UC_bts", "UC_jennie"),
        ]
        pinned = [
            {
                "video_id": "cl_bts",
                "channel_id": "UC_ch1",
                "genre": "kpop",
                "display_name": "Closer (BTS)",
                "artist": "BTS",
            },
            {
                "video_id": "cl_jennie",
                "channel_id": "UC_ch2",
                "genre": "kpop",
                "display_name": "Closer (Jennie)",
                "artist": "Jennie",
            },
        ]
        for label, anchor_bts, anchor_jennie in cases:
            with self.subTest(case=label):
                self.conn.execute("DELETE FROM videos")
                self.conn.execute("DELETE FROM songs")
                self.conn.execute("DELETE FROM channels")
                add_channel(self.conn, "UC_bts", "kpop", "BTS", "wikidata")
                add_channel(self.conn, "UC_jennie", "kpop", "Jennie", "wikidata")
                add_channel(self.conn, "UC_ch1", "kpop", "Label One", "manual_video")
                add_channel(self.conn, "UC_ch2", "kpop", "Label Two", "manual_video")
                self.conn.execute(
                    "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) VALUES "
                    "(100, ?, 'Closer (Official Video)', '2026-01-01'),"
                    "(101, ?, 'Closer (Lyric Video)', '2026-01-01')",
                    (anchor_bts, anchor_jennie),
                )
                add_video(self.conn, "cl_bts", "UC_ch1", title="Closer (Official Video)", song_id=100)
                add_video(self.conn, "cl_jennie", "UC_ch2", title="Closer (Lyric Video)", song_id=101)
                self.conn.commit()

                with mock.patch.object(merge_versions.discovery, "manual_videos", return_value=pinned):
                    clusters = merge_versions.find_clusters(self.conn, genre="kpop")
                self.assertEqual(clusters, [])

    def test_manual_video_title_matching_keeps_conflicting_performer_matches_separate(self):
        self.conn.execute("DELETE FROM videos")
        self.conn.execute("DELETE FROM songs")
        self.conn.execute("DELETE FROM channels")
        add_channel(self.conn, "UC_bts", "kpop", "BTS", "wikidata")
        add_channel(self.conn, "UC_jennie", "kpop", "Jennie", "wikidata")
        add_channel(self.conn, "UC_ch1", "kpop", "Label One", "manual_video")
        add_channel(self.conn, "UC_ch2", "kpop", "Label Two", "manual_video")
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) VALUES "
            "(105, 'UC_ch1', 'Closer (Official Video)', '2026-01-01'),"
            "(106, 'UC_ch2', 'Closer (Lyric Video)', '2026-01-01')"
        )
        add_video(self.conn, "cl_b1", "UC_ch1", title="Closer (Official Video)", song_id=105)
        add_video(self.conn, "cl_b2", "UC_ch1", title="BTS - Closer (Official MV)", song_id=105)
        add_video(self.conn, "cl_j1", "UC_ch2", title="Closer (Lyric Video)", song_id=106)
        add_video(self.conn, "cl_j2", "UC_ch2", title="JENNIE - Closer (Official MV)", song_id=106)
        self.conn.commit()

        with mock.patch.object(merge_versions.discovery, "manual_videos", return_value=[]):
            clusters = merge_versions.find_clusters(self.conn, genre="kpop")
        self.assertEqual(clusters, [])

    def test_manual_video_title_matching_leaves_ambiguous_three_song_group_separate_in_any_order(self):
        pinned = [
            {
                "video_id": "cl_bts",
                "channel_id": "UC_ch1",
                "genre": "kpop",
                "display_name": "Closer (BTS)",
                "artist": "BTS",
            },
            {
                "video_id": "cl_jennie",
                "channel_id": "UC_ch2",
                "genre": "kpop",
                "display_name": "Closer (Jennie)",
                "artist": "Jennie",
            },
            {
                "video_id": "cl_untargeted",
                "channel_id": "UC_ch3",
                "genre": "kpop",
                "display_name": "Closer (Audio)",
            },
        ]
        orderings = [
            ("untargeted_first_manual_anchors", [
                (110, "UC_ch3", "cl_untargeted", "UC_ch3", "Closer (Official Audio)"),
                (111, "UC_ch1", "cl_bts", "UC_ch1", "Closer (Official Video)"),
                (112, "UC_ch2", "cl_jennie", "UC_ch2", "Closer (Lyric Video)"),
            ]),
            ("untargeted_middle_manual_anchors", [
                (110, "UC_ch1", "cl_bts", "UC_ch1", "Closer (Official Video)"),
                (111, "UC_ch3", "cl_untargeted", "UC_ch3", "Closer (Official Audio)"),
                (112, "UC_ch2", "cl_jennie", "UC_ch2", "Closer (Lyric Video)"),
            ]),
            ("untargeted_last_reanchored", [
                (110, "UC_bts", "cl_bts", "UC_ch1", "Closer (Official Video)"),
                (111, "UC_jennie", "cl_jennie", "UC_ch2", "Closer (Lyric Video)"),
                (112, "UC_ch3", "cl_untargeted", "UC_ch3", "Closer (Official Audio)"),
            ]),
        ]
        for label, entries in orderings:
            with self.subTest(case=label):
                self.conn.execute("DELETE FROM videos")
                self.conn.execute("DELETE FROM songs")
                self.conn.execute("DELETE FROM channels")
                add_channel(self.conn, "UC_bts", "kpop", "BTS", "wikidata")
                add_channel(self.conn, "UC_jennie", "kpop", "Jennie", "wikidata")
                add_channel(self.conn, "UC_ch1", "kpop", "Label One", "manual_video")
                add_channel(self.conn, "UC_ch2", "kpop", "Label Two", "manual_video")
                add_channel(self.conn, "UC_ch3", "kpop", "Label Three", "manual_video")
                for song_id, song_anchor, video_id, video_channel, title in entries:
                    self.conn.execute(
                        "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
                        "VALUES (?, ?, ?, '2026-01-01')",
                        (song_id, song_anchor, title),
                    )
                    add_video(self.conn, video_id, video_channel, title=title, song_id=song_id)
                self.conn.commit()

                with mock.patch.object(merge_versions.discovery, "manual_videos", return_value=pinned):
                    clusters = merge_versions.find_clusters(self.conn, genre="kpop")
                self.assertEqual(clusters, [])

    def test_merges_event_ceremony_tour_and_named_mix_clusters_while_respecting_scope(self):
        self.conn.execute("DELETE FROM videos")
        self.conn.execute("DELETE FROM songs")
        self.conn.execute("DELETE FROM channels")
        add_channel(self.conn, "UC_bts", "kpop", "BTS", "wikidata")
        add_channel(self.conn, "UC_jennie", "kpop", "Jennie", "wikidata")
        add_channel(self.conn, "UC_bp", "kpop", "Blackpink", "wikidata")
        add_channel(self.conn, "UC_lisa", "kpop", "Lisa", "wikidata")
        add_channel(self.conn, "UC_lisa_m", "kpop", "Lisa", "manual")
        add_channel(self.conn, "UC_idle", "kpop", "(G)I-DLE", "wikidata")
        add_channel(self.conn, "UC_riot", "kpop", "League of Legends", "manual_video")

        song_rows = [
            (201, "UC_bts", "정국 (Jung Kook) 'Dreamers' @ FIFA World Cup Qatar 2022 Opening Ceremony"),
            (202, "UC_bts", "정국 Jung Kook (of BTS) featuring Fahad Al Kubaisi - Dreamers | FIFA World Cup 2022 Soundtrack"),
            (203, "UC_bts", "Jung Kook from BTS performs 'Dreamers' at FIFA World Cup opening ceremony"),
            (204, "UC_jennie", "The Weeknd, JENNIE & Lily Rose Depp - One Of The Girls (Official Audio)"),
            (205, "UC_jennie", "The Weeknd & JENNIE - One Of The Girls (Live in Seoul, South Korea)"),
            (206, "UC_riot", "K/DA - POP/STARS (ft. Madison Beer, (G)I-DLE, Jaira Burns) | Music Video - League of Legends"),
            (207, "UC_riot", "POP/STARS - Opening Ceremony Presented by Mastercard | Finals | 2018 World Championship"),
            (208, "UC_idle", "(여자)아이들((G)I-DLE) - 'POP/STARS' Stage Cam @ MYONGJI UNIVERSITY"),
            (209, "UC_bts", "Coldplay X BTS - My Universe (Official Video)"),
            (210, "UC_bts", "Coldplay X BTS - My Universe (SUPERNOVA 7 MIX)"),
            (211, "UC_bts", "Charlie Puth - Left And Right (feat. Jung Kook of BTS) [Official Video]"),
            (212, "UC_bts", "Charlie Puth - Left And Right (Live from The TODAY Show)"),
            (213, "UC_bp", "Dua Lipa & BLACKPINK - Kiss and Make Up (Official Audio)"),
            (214, "UC_bp", 'BLACKPINK - Kiss and Make Up (BLACKPINK ARENA TOUR 2018 "SPECIAL FINAL IN KYOCERA DOME OSAKA")'),
            (215, "UC_lisa", "LISA - Rockstar (Lyric Video)"),
            (216, "UC_lisa_m", "LISA performing Rockstar live from the Victoria’s Secret Fashion Show 2024"),
            (217, "UC_lisa", "LISA - ROCKSTAR Special Stage Performance (w/ HolyBang)"),
            (218, "UC_lisa", "LISA - MOONLIT FLOOR (Official Audio)"),
            (219, "UC_lisa_m", "LISA performing Moonlit Floor live from the Victoria’s Secret Fashion Show 2024"),
        ]
        for sid, cid, title in song_rows:
            self.conn.execute(
                "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) VALUES (?, ?, ?, '2026-01-01')",
                (sid, cid, title),
            )
            add_video(self.conn, f"v_{sid}", cid, title=title, song_id=sid)
        add_video(
            self.conn, "v_204b", "UC_jennie",
            title="The Weeknd, JENNIE, Lily-Rose Depp - One Of The Girls (Official Video)", song_id=204,
        )
        self.conn.commit()

        with mock.patch.object(merge_versions.discovery, "manual_videos", return_value=[]):
            clusters = [sorted(c) for c in merge_versions.find_clusters(self.conn, genre="kpop")]
            expected = [
                [201, 202, 203],
                [204, 205],
                [206, 207],
                [209, 210],
                [211, 212],
                [213, 214],
                [215, 216, 217],
                [218, 219],
            ]
            self.assertEqual(sorted(clusters), expected)
            changed = merge_versions.merge_versions(genre="kpop", assume_yes=True)

        self.assertTrue(changed)
        self.assertEqual(
            self._song_ids(),
            {201, 204, 206, 208, 209, 211, 213, 215, 218},
        )

    def test_event_core_guards_keep_solo_feat_medley_and_artist_collisions_separate(self):
        self.conn.execute("DELETE FROM videos")
        self.conn.execute("DELETE FROM songs")
        self.conn.execute("DELETE FROM channels")
        add_channel(self.conn, "UC_lisa", "kpop", "Lisa", "wikidata")
        add_channel(self.conn, "UC_lsf", "kpop", "Le Sserafim", "wikidata")
        add_channel(self.conn, "UC_bts", "kpop", "BTS", "wikidata")
        add_channel(self.conn, "UC_txt", "kpop", "Tomorrow X Together", "wikidata")
        add_channel(self.conn, "UC_jmh", "kpop", "Jin Min Ho", "manual")
        add_channel(self.conn, "UC_ch1", "kpop", "Label One", "manual_video")
        add_channel(self.conn, "UC_ch2", "kpop", "Label Two", "manual_video")

        song_rows = [
            (301, "UC_lisa", "LISA - Rapunzel (Kiki Solo Version) (Lyric Video)"),
            (302, "UC_lisa", "LISA - Rapunzel feat. Megan Thee Stallion (Lyric Video)"),
            (303, "UC_lsf", "LE SSERAFIM (르세라핌) 'BOOMPALA' OFFICIAL MV"),
            (304, "UC_lsf", "LE SSERAFIM (르세라핌) 'BOOMPALA (feat. Ayra Starr)' Official Visualizer"),
            (305, "UC_lsf", "LE SSERAFIM (르세라핌) 'BOOMPALA (feat. GURU RANDHAWA)' Official Visualizer"),
            (306, "UC_bts", "j-hope ‘Killin’ It Girl (Solo Version)’ Lyric Video"),
            (307, "UC_bts", "j-hope ‘Killin' It Girl (feat. GloRilla) (West Coast Remix)’ Visualizer"),
            (308, "UC_txt", "[T:TIME] ‘CROWN’ & ’Run Away' stage @ 29th SMA - TXT (투모로우바이투게더)"),
            (309, "UC_txt", "TXT (투모로우바이투게더) ‘어느날 머리에서 뿔이 자랐다 (CROWN)’ Dance Practice"),
            (310, "UC_jmh", "녹아들어 - 진민호 LIVE AT HOME ( 꽃선비 열애사 ost )"),
            (311, "UC_jmh", "I (아이) - 진민호 LIVE AT HOME"),
            (312, "UC_ch1", "Artist A - Closer (Official Video)"),
            (313, "UC_ch2", "Artist B - Closer (Live in Seoul)"),
        ]
        for sid, cid, title in song_rows:
            self.conn.execute(
                "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) VALUES (?, ?, ?, '2026-01-01')",
                (sid, cid, title),
            )
            add_video(self.conn, f"g_{sid}", cid, title=title, song_id=sid)
        add_video(
            self.conn, "g_303_cam", "UC_lsf",
            title="'BOOMPALA' Stage Cam @ 2026 Weverse Con Festival", song_id=303,
        )
        add_video(
            self.conn, "g_306_cam", "UC_bts",
            title="[CHOREOGRAPHY] j-hope ‘Killin’ It Girl (Solo Version)’ Stage CAM @ 2025 Tour", song_id=306,
        )
        add_video(
            self.conn, "g_309_aaa", "UC_txt",
            title="[T:TIME] 'CROWN' stage @2019 AAA - TXT (투모로우바이투게더)", song_id=309,
        )
        self.conn.commit()

        with mock.patch.object(merge_versions.discovery, "manual_videos", return_value=[]):
            clusters = merge_versions.find_clusters(self.conn, genre="kpop")
        self.assertEqual(clusters, [])

        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) VALUES "
            "(314, 'UC_bts', 'j-hope ‘Killin'' It Girl’ Stage CAM @ ''HOPE ON THE STAGE'' FINAL Day 2', '2026-01-01')"
        )
        add_video(
            self.conn, "g_314", "UC_bts",
            title="j-hope ‘Killin' It Girl’ Stage CAM @ 'HOPE ON THE STAGE' FINAL Day 2", song_id=314,
        )
        self.conn.commit()
        with mock.patch.object(merge_versions.discovery, "manual_videos", return_value=[]):
            clusters = [sorted(c) for c in merge_versions.find_clusters(self.conn, genre="kpop")]
        self.assertEqual(clusters, [[306, 314]])

    def test_event_core_guards_block_promo_quotes_shared_unresolved_and_reversed_titles(self):
        self.conn.execute("DELETE FROM videos")
        self.conn.execute("DELETE FROM songs")
        self.conn.execute("DELETE FROM channels")
        add_channel(self.conn, "UC_superm", "kpop", "SuperM", "wikidata")
        add_channel(self.conn, "UC_bts", "kpop", "BTS", "wikidata")
        add_channel(self.conn, "UC_jmh", "kpop", "Jin Min Ho", "manual")
        add_channel(self.conn, "UC_kol", "kpop", "Kiss of Life", "wikidata")
        add_channel(self.conn, "UC_sm", "kpop", "SMTOWN", "manual")
        add_channel(self.conn, "UC_1thek", "kpop", "1theK", "manual")
        add_channel(self.conn, "UC_koz", "kpop", "KOZ Entertainment", "manual")
        self.conn.execute(
            "UPDATE channels SET is_shared = 1 WHERE channel_id IN ('UC_sm', 'UC_1thek', 'UC_koz')"
        )

        song_rows = [
            (401, "UC_superm", "Come 'Jopping' with us on the day of SuperM's debut stage!"),
            (402, "UC_superm", "[4K] SuperM 슈퍼엠 'Jopping' @Live From Capitol Records in Hollywood"),
            (403, "UC_sm", "H.O.T. '빛 (Hope)' MV"),
            (404, "UC_sm", 'SMTOWN \'빛 (Hope)\' Official Video @SMTOWN LIVE "Culture Humanity"'),
            (405, "UC_1thek", "Artist A - Closer (Official MV)"),
            (406, "UC_1thek", "Artist B - Closer (Live in Seoul)"),
            (407, "UC_bts", "[BANGTAN BOMB] V's hard dance practice - BTS (방탄소년단)"),
            (408, "UC_bts", "[BANGTAN BOMB] Special Stage @ SBS 가요대전 2016 - BTS (방탄소년단)"),
            (409, "UC_bts", "Dynamite - BTS (Official MV)"),
            (410, "UC_bts", "Butter - BTS @ 2024 MMA"),
            (411, "UC_jmh", "녹아들어 - 진민호 (Official MV)"),
            (412, "UC_jmh", "I (아이) - 진민호 LIVE AT HOME"),
            (413, "UC_kol", "KISS OF LIFE (키스오브라이프) 'Igloo' Official MV"),
            (414, "UC_kol", "KISS OF LIFE (키스오브라이프) | 1ST WORLD TOUR [KISS ROAD] in SEOUL ENCORE VCR"),
            (415, "UC_koz", "Live Clip|다운 (Dvwn) - 마지막 (Last) Live in Netherlands"),
            (416, "UC_koz", "다운 (Dvwn) - 마지막 (Last) Official Music Video"),
        ]
        for sid, cid, title in song_rows:
            self.conn.execute(
                "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) VALUES (?, ?, ?, '2026-01-01')",
                (sid, cid, title),
            )
            add_video(self.conn, f"v_{sid}", cid, title=title, song_id=sid)
        self.conn.commit()

        with mock.patch.object(merge_versions.discovery, "manual_videos", return_value=[]):
            clusters = [sorted(c) for c in merge_versions.find_clusters(self.conn, genre="kpop")]
        self.assertEqual(clusters, [[415, 416]])

    def test_pipe_segment_live_clips_merge_with_matching_uploads_without_concert_core(self):
        self.conn.execute("DELETE FROM videos")
        self.conn.execute("DELETE FROM songs")
        self.conn.execute("DELETE FROM channels")
        add_channel(self.conn, "UC_lsy", "kpop", "LEE SEUNG YOON", "manual")
        add_channel(self.conn, "UC_kol", "kpop", "Kiss of Life", "wikidata")
        add_channel(self.conn, "UC_koz", "kpop", "KOZ Entertainment", "manual")
        self.conn.execute("UPDATE channels SET is_shared = 1 WHERE channel_id = 'UC_koz'")

        song_rows = [
            (501, "UC_lsy", "이승윤 - 웃어주었어(Upon A Smile) | Live Performance"),
            (502, "UC_lsy", "이승윤 | 웃어주었어 (Upon A Smile) Live Clip @ 2023 LEE SEUNG YOON 'DOCKING' ENCORE CONCERT"),
            (503, "UC_lsy", "LEE SEUNG YOON - 꿈의 거처 (Shelter Of Dreams) Official MV"),
            (504, "UC_lsy", "이승윤 | 꿈의 거처 (Shelter Of Dreams) Live Clip @ 2023 LEE SEUNG YOON 'DOCKING' ENCORE CONCERT"),
            (505, "UC_lsy", "이승윤 - 야생마(Wild Horse) | Live Performance"),
            (506, "UC_lsy", "이승윤 | 야생마 (Wild Horse) Live Clip @ 2023 LEE SEUNG YOON 'DOCKING' ENCORE CONCERT"),
            (507, "UC_kol", "KISS OF LIFE (키스오브라이프) 'Igloo' Official MV"),
            (508, "UC_kol", "KISS OF LIFE (키스오브라이프) | 1ST WORLD TOUR [KISS ROAD] in SEOUL ENCORE VCR"),
            (509, "UC_koz", "Live Clip|다운 (Dvwn) - 마지막 (Last) Live in Netherlands"),
            (510, "UC_koz", "다운 (Dvwn) - 마지막 (Last) Official Music Video"),
        ]
        for sid, cid, title in song_rows:
            self.conn.execute(
                "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) VALUES (?, ?, ?, '2026-01-01')",
                (sid, cid, title),
            )
            add_video(self.conn, f"p_{sid}", cid, title=title, song_id=sid)
        self.conn.commit()

        with mock.patch.object(merge_versions.discovery, "manual_videos", return_value=[]):
            clusters = sorted(sorted(c) for c in merge_versions.find_clusters(self.conn, genre="kpop"))
        self.assertEqual(clusters, [[501, 502], [503, 504], [505, 506], [509, 510]])


if __name__ == "__main__":
    unittest.main()
