"""
Guards regroup.regroup_all, the companion to decouple that re-derives
groupings for videos decouple left with song_id NULL - without any
YouTube or Gemini API call.

What's pinned here: only NULL-song_id videos are touched, genre scoping,
that confirmed-artist (wikidata) channels are grouped before shared/label
channels so cross-channel matching actually finds something to link to,
that free tiers 1/2 run with use_ai=False (no Gemini), that provisional
singletons are minted so same-run cross-channel tier-1 still works, and
that the CLI agent handoff fires only when new song rows were created.
"""

import unittest
from unittest import mock

from .context import make_db, add_channel, add_video

from registry import db, regroup


class RegroupAllTest(unittest.TestCase):
    def setUp(self):
        self.conn = make_db(keep_open=True)
        self.addCleanup(self.conn.really_close)
        p = mock.patch.object(db, "get_connection", return_value=self.conn)
        p.start()
        self.addCleanup(p.stop)
        # Regroup hands new provisionals to the CLI agent - keep tests offline.
        handoff = mock.patch.object(regroup.grouping_audit, "run_regroup_handoff", return_value=False)
        handoff.start()
        self.addCleanup(handoff.stop)
        self.handoff = regroup.grouping_audit.run_regroup_handoff

    def _song_ids(self):
        return {r["video_id"]: r["song_id"] for r in self.conn.execute("SELECT video_id, song_id FROM videos")}

    def test_only_ungrouped_videos_are_touched(self):
        add_channel(self.conn, "UC_a", "kpop", "Artist A")
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (1, 'UC_a', 'Already Grouped', '2026-01-01')"
        )
        add_video(self.conn, "already", "UC_a", title="Already Grouped (Official MV)", song_id=1)
        add_video(self.conn, "new1", "UC_a", title="Already Grouped (Dance Practice)")
        self.conn.commit()

        changed = regroup.regroup_all()

        self.assertTrue(changed)
        song_ids = self._song_ids()
        self.assertEqual(song_ids["already"], 1)
        self.assertEqual(song_ids["new1"], 1)
        # Linked into an existing song - no provisional row for the agent.
        self.handoff.assert_not_called()

    def test_local_tier_merges_same_batch_upload_types(self):
        add_channel(self.conn, "UC_a", "kpop", "Artist A")
        add_video(self.conn, "mv", "UC_a", title="Supernova (Official MV)")
        add_video(self.conn, "dance", "UC_a", title="Supernova (Dance Practice)")
        self.conn.commit()

        regroup.regroup_all()

        song_ids = self._song_ids()
        self.assertIsNotNone(song_ids["mv"])
        self.assertEqual(song_ids["mv"], song_ids["dance"])
        # One new song from a confident local cluster - agent should review.
        self.handoff.assert_called_once()
        self.assertEqual(self.handoff.call_args.kwargs["new_song_count"], 1)

    def test_unresolved_titles_become_provisional_songs_for_cli_agent(self):
        add_channel(self.conn, "UC_a", "kpop", "Artist A")
        add_video(self.conn, "a", "UC_a", title="Song A (Official MV)")
        add_video(self.conn, "b", "UC_a", title="Song B (Official MV)")
        self.conn.commit()

        changed = regroup.regroup_all()

        self.assertTrue(changed)
        song_ids = self._song_ids()
        self.assertNotEqual(song_ids["a"], song_ids["b"])
        self.handoff.assert_called_once()
        self.assertEqual(self.handoff.call_args.kwargs["new_song_count"], 2)

    def test_genre_scoping_leaves_other_genres_ungrouped(self):
        add_channel(self.conn, "UC_k", "kpop", "Kpop Act")
        add_channel(self.conn, "UC_j", "jpop", "Jpop Act")
        add_video(self.conn, "k1", "UC_k", title="Kpop Song (Official MV)")
        add_video(self.conn, "k2", "UC_k", title="Kpop Song (Dance Practice)")
        add_video(self.conn, "j1", "UC_j", title="Jpop Song (Official MV)")
        add_video(self.conn, "j2", "UC_j", title="Jpop Song (Dance Practice)")
        self.conn.commit()

        changed = regroup.regroup_all(genre="kpop")

        self.assertTrue(changed)
        song_ids = self._song_ids()
        self.assertEqual(song_ids["k1"], song_ids["k2"])
        self.assertIsNone(song_ids["j1"])
        self.assertIsNone(song_ids["j2"])

    def test_artist_channels_are_grouped_before_shared_channels(self):
        add_channel(self.conn, "UC_z_artist", "kpop", "Solo Artist", "wikidata")
        add_channel(self.conn, "UC_a_label", "kpop", "Big Label", "manual")
        self.conn.execute(
            "UPDATE channels SET is_shared = 1 WHERE channel_id = 'UC_a_label'"
        )
        add_video(self.conn, "own", "UC_z_artist", title="Solo Artist - Firework (Official MV)")
        add_video(self.conn, "label_upload", "UC_a_label", title="Solo Artist - Firework (Dance Practice)")
        self.conn.commit()

        regroup.regroup_all()

        song_ids = self._song_ids()
        self.assertIsNotNone(song_ids["own"])
        self.assertEqual(song_ids["own"], song_ids["label_upload"])
        row = self.conn.execute(
            "SELECT channel_id FROM songs WHERE song_id = ?", (song_ids["own"],)
        ).fetchone()
        self.assertEqual(row["channel_id"], "UC_z_artist")

    def test_rerunning_is_a_no_op(self):
        add_channel(self.conn, "UC_a", "kpop", "Artist A")
        add_video(self.conn, "a", "UC_a", title="Song A (Official MV)")
        add_video(self.conn, "b", "UC_a", title="Song A (Dance Practice)")
        self.conn.commit()

        first = regroup.regroup_all()
        second = regroup.regroup_all()

        self.assertTrue(first)
        self.assertFalse(second)

    def test_no_ungrouped_videos_is_a_clean_no_op(self):
        add_channel(self.conn, "UC_a", "kpop", "Artist A")
        self.conn.commit()

        self.assertFalse(regroup.regroup_all())
        self.handoff.assert_not_called()

    def test_does_not_call_gemini(self):
        add_channel(self.conn, "UC_a", "kpop", "Artist A")
        add_video(self.conn, "a", "UC_a", title="Unique Title A")
        self.conn.commit()

        with mock.patch.object(regroup.song_grouping, "call_gemini") as call_gemini:
            regroup.regroup_all()
        call_gemini.assert_not_called()

    def test_manual_video_channels_run_after_artist_and_shared_channels_and_join_rose_apt(self):
        add_channel(self.conn, "UC_a_bruno", "kpop", "Bruno Mars", "manual_video")
        add_channel(self.conn, "UC_m_label", "kpop", "Shared Label", "manual")
        self.conn.execute("UPDATE channels SET is_shared = 1 WHERE channel_id = 'UC_m_label'")
        add_channel(self.conn, "UC_z_rose", "kpop", "Rosé", "wikidata")
        add_video(self.conn, "rose_mv", "UC_z_rose", title="ROSÉ & Bruno Mars - APT. (Official Music Video)")
        add_video(self.conn, "label_live", "UC_m_label", title="ROSÉ & Bruno Mars - APT. (Live)")
        add_video(self.conn, "bruno_lyric", "UC_a_bruno", title="ROSÉ & Bruno Mars - APT. (Official Lyric Video)")
        self.conn.commit()

        with mock.patch.object(regroup.discovery, "manual_videos", return_value=[]):
            changed = regroup.regroup_all(genre="kpop", use_ai=False)

        self.assertTrue(changed)
        song_ids = self._song_ids()
        self.assertIsNotNone(song_ids["rose_mv"])
        self.assertEqual(song_ids["rose_mv"], song_ids["label_live"])
        self.assertEqual(song_ids["rose_mv"], song_ids["bruno_lyric"])
        anchor = self.conn.execute(
            "SELECT channel_id FROM songs WHERE song_id = ?", (song_ids["rose_mv"],)
        ).fetchone()["channel_id"]
        self.assertEqual(anchor, "UC_z_rose")

    def test_regroup_merges_multi_channel_manual_video_pairs_with_and_without_tracked_artist(self):
        add_channel(self.conn, "UC_jennie", "kpop", "Jennie", "wikidata")
        add_channel(self.conn, "UC_weeknd", "kpop", "The Weeknd", "manual_video")
        add_channel(self.conn, "UC_weeknd_vevo", "kpop", "TheWeekndVEVO", "manual_video")
        add_channel(self.conn, "UC_aoki", "kpop", "Steve Aoki", "manual_video")
        add_channel(self.conn, "UC_ultra", "kpop", "Ultra Records", "manual_video")
        add_video(
            self.conn, "ootg_audio", "UC_weeknd",
            title="The Weeknd, JENNIE & Lily Rose Depp - One Of The Girls (Official Audio)",
        )
        add_video(
            self.conn, "ootg_mv", "UC_weeknd_vevo",
            title="The Weeknd, JENNIE & Lily Rose Depp - One Of The Girls (Official Video)",
        )
        add_video(
            self.conn, "waste_mv", "UC_ultra",
            title="Steve Aoki - Waste It On Me feat. BTS (Official Video)",
        )
        add_video(
            self.conn, "waste_lyric", "UC_aoki",
            title="Steve Aoki - Waste It On Me feat. BTS (Lyric Video)",
        )
        self.conn.commit()

        with mock.patch.object(regroup.discovery, "manual_videos", return_value=[]):
            regroup.regroup_all(genre="kpop", use_ai=False)

        song_ids = self._song_ids()
        self.assertEqual(song_ids["ootg_audio"], song_ids["ootg_mv"])
        ootg_anchor = self.conn.execute(
            "SELECT channel_id FROM songs WHERE song_id = ?", (song_ids["ootg_audio"],)
        ).fetchone()["channel_id"]
        self.assertEqual(ootg_anchor, "UC_jennie")

        self.assertEqual(song_ids["waste_mv"], song_ids["waste_lyric"])
        waste_anchor = self.conn.execute(
            "SELECT channel_id FROM songs WHERE song_id = ?", (song_ids["waste_mv"],)
        ).fetchone()["channel_id"]
        self.assertEqual(waste_anchor, "UC_aoki")

    def test_regroup_honors_explicit_yaml_artist_and_keeps_standalone_pins_anchored(self):
        add_channel(self.conn, "UC_bts", "kpop", "BTS", "wikidata")
        add_channel(self.conn, "UC_twice", "kpop", "TWICE", "wikidata")
        add_channel(self.conn, "UC_charlie", "kpop", "Charlie Puth", "manual_video")
        add_channel(self.conn, "UC_sony", "kpop", "Sony Pictures Animation", "manual_video")
        add_video(
            self.conn, "v_lr", "UC_charlie",
            title="Charlie Puth - Left And Right (feat. Jung Kook of BTS) [Official Video]",
        )
        add_video(self.conn, "v_golden", "UC_sony", title="HUNTR/X - Golden Official Lyric Video")
        add_video(
            self.conn, "v_takedown", "UC_sony",
            title="“Takedown” Official Lyric Video feat. Jeongyeon, Jihyo and Chaeyoung from TWICE | KPop Demon Hunters",
        )
        self.conn.commit()

        pinned = [
            {
                "video_id": "v_lr",
                "channel_id": "UC_charlie",
                "genre": "kpop",
                "display_name": "Left And Right",
                "artist": "BTS",
            },
            {
                "video_id": "v_golden",
                "channel_id": "UC_sony",
                "genre": "kpop",
                "display_name": "HUNTR/X - Golden",
            },
            {
                "video_id": "v_takedown",
                "channel_id": "UC_sony",
                "genre": "kpop",
                "display_name": "HUNTR/X - Takedown (feat. TWICE)",
            },
        ]
        with mock.patch.object(regroup.discovery, "manual_videos", return_value=pinned):
            regroup.regroup_all(genre="kpop", use_ai=False)

        anchors = {
            r["video_id"]: r["song_channel"]
            for r in self.conn.execute(
                "SELECT v.video_id, s.channel_id AS song_channel "
                "FROM videos v JOIN songs s ON s.song_id = v.song_id"
            )
        }
        self.assertEqual(anchors["v_lr"], "UC_bts")
        self.assertEqual(anchors["v_golden"], "UC_sony")
        self.assertEqual(anchors["v_takedown"], "UC_sony")

    def test_regroup_preserves_video_kind_for_bare_art_tracks_and_variant_guard(self):
        add_channel(self.conn, "UC_bp", "kpop", "BLACKPINK", "wikidata")
        add_channel(self.conn, "UC_bb", "kpop", "BIGBANG", "wikidata")
        existing = (
            (1, "UC_bp", "mv_stay", "BLACKPINK - 'STAY' M/V", "at_stay", "STAY"),
            (2, "UC_bp", "mv_jump", "BLACKPINK - ‘뛰어(JUMP)’ M/V", "at_jump", "JUMP"),
            (3, "UC_bp", "mv_ice", "BLACKPINK - 'Ice Cream (with Selena Gomez)' M/V", "at_ice", "Ice Cream"),
            (4, "UC_bb", "mv_sober", "BIGBANG - 맨정신(SOBER) M/V", "at_sober", "SOBER"),
            (5, "UC_bb", "mv_haru", "BIGBANG - 하루하루(HARU HARU) M/V", "at_haru", "Haru Haru"),
        )
        for sid, cid, mv_id, mv_title, at_id, at_title in existing:
            self.conn.execute(
                "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
                "VALUES (?, ?, ?, '2026-01-01')",
                (sid, cid, mv_title),
            )
            add_video(self.conn, mv_id, cid, title=mv_title, song_id=sid)
            db.upsert_video(
                self.conn, at_id, cid, at_title, f"https://www.youtube.com/watch?v={at_id}",
                "2020-01-01T00:00:00Z", "2026-01-01", song_id=None, video_kind="audio",
            )
        db.upsert_video(
            self.conn, "at_haru_live", "UC_bb", "Haru Haru (Live)",
            "https://www.youtube.com/watch?v=at_haru_live",
            "2020-01-01T00:00:00Z", "2026-01-01", song_id=None, video_kind="audio",
        )
        db.upsert_video(
            self.conn, "at_haru_inst", "UC_bb", "Haru Haru (Instrumental)",
            "https://www.youtube.com/watch?v=at_haru_inst",
            "2020-01-01T00:00:00Z", "2026-01-01", song_id=None, video_kind="audio",
        )
        self.conn.commit()

        changed = regroup.regroup_all(genre="kpop", use_ai=False)

        self.assertTrue(changed)
        song_ids = self._song_ids()
        for sid, _, _, _, at_id, _ in existing:
            self.assertEqual(song_ids[at_id], sid, at_id)
        self.assertEqual(song_ids["at_haru_live"], 5)
        self.assertIsNone(song_ids["at_haru_inst"])
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM songs").fetchone()[0], 5)
        self.handoff.assert_not_called()


if __name__ == "__main__":
    unittest.main()
