"""
Guards channel exclusion, the mechanism for pruning genre false positives.

No title-level filter can separate an international act's well-formatted
upload (such as an Oasis "Official Lyric Video") from a K-pop upload.
The channel has to be pruned, and the pruning has to reach content already
catalogued from it.
"""

import unittest
import unittest.mock

from .context import make_db, add_channel, add_video

from registry import discovery


class PurgeExcludedTest(unittest.TestCase):
    def setUp(self):
        self.conn = make_db()
        self.addCleanup(self.conn.close)
        add_channel(self.conn, "UC_keep", "kpop", "Real Kpop Act", "manual")
        add_channel(self.conn, "UC_drop", "kpop", "Oasis", "manual")
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (1, 'UC_keep', 'Real Song', '2026-01-01'), "
            "       (2, 'UC_drop', 'Wonderwall', '2026-01-01')"
        )
        add_video(self.conn, "keep_vid", "UC_keep", title="Real Song (Official MV)", song_id=1)
        add_video(self.conn, "drop_vid", "UC_drop", title="Oasis - Wonderwall (Official Video)", song_id=2)
        self.conn.execute(
            "INSERT INTO view_snapshots (video_id, snapshot_date, views) "
            "VALUES ('keep_vid', '2026-01-01', 10), ('drop_vid', '2026-01-01', 20)"
        )
        self.conn.commit()

    def _purge(self, excluded):
        with unittest.mock.patch.object(discovery, "_excluded_channel_ids", return_value=excluded):
            n = discovery._purge_excluded(self.conn, "kpop")
        self.conn.commit()
        violations = [tuple(row) for row in self.conn.execute("PRAGMA foreign_key_check")]
        missing_anchors = self.conn.execute(
            "SELECT COUNT(*) FROM songs WHERE channel_id NOT IN (SELECT channel_id FROM channels)"
        ).fetchone()[0]
        self.assertEqual((violations, missing_anchors), ([], 0))
        return n

    def _count(self, table):
        return self.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

    def test_excluded_channel_and_its_content_are_removed(self):
        self.assertEqual(self._purge({"UC_drop"}), 1)
        self.assertEqual(
            [r["channel_id"] for r in self.conn.execute("SELECT channel_id FROM channels")],
            ["UC_keep"],
        )
        self.assertEqual(self._count("videos"), 1)
        self.assertEqual(self._count("songs"), 1)

    def test_videos_are_removed_not_just_the_channel_row(self):
        """
        Charts read videos joined to channels. Leaving the videos behind
        would keep an excluded channel's uploads charting under the genre
        they were wrongly tagged with.
        """
        self._purge({"UC_drop"})
        self.assertEqual(
            [r["video_id"] for r in self.conn.execute("SELECT video_id FROM videos")], ["keep_vid"]
        )

    def test_snapshots_of_removed_videos_are_cleaned_up(self):
        self._purge({"UC_drop"})
        self.assertEqual(
            [r["video_id"] for r in self.conn.execute("SELECT video_id FROM view_snapshots")],
            ["keep_vid"],
        )

    def test_kept_channel_is_untouched(self):
        self._purge({"UC_drop"})
        self.assertEqual(self._count("videos"), 1)
        self.assertEqual(
            self.conn.execute("SELECT canonical_title FROM songs").fetchone()[0], "Real Song"
        )
        self.assertEqual(self._song_anchor(1), "UC_keep")

    def test_empty_exclude_list_changes_nothing(self):
        self.assertEqual(self._purge(set()), 0)
        self.assertEqual(self._count("channels"), 2)
        self.assertEqual(self._count("videos"), 2)

    def test_a_song_keeping_videos_elsewhere_survives(self):
        """Only songs left with no videos at all are dropped."""
        add_video(self.conn, "shared_vid", "UC_keep", title="Wonderwall Cover (Official MV)", song_id=2)
        self.conn.commit()
        self._purge({"UC_drop"})
        self.assertEqual(self._count("songs"), 2)

    def _song_anchor(self, song_id):
        return self.conn.execute(
            "SELECT channel_id FROM songs WHERE song_id = ?", (song_id,)
        ).fetchone()[0]

    def _add_shared_channel(self, channel_id):
        add_channel(self.conn, channel_id)
        self.conn.execute("UPDATE channels SET is_shared = 1 WHERE channel_id = ?", (channel_id,))

    def test_reanchor_prefers_non_shared_channel(self):
        self._add_shared_channel("UC_compilation")
        add_video(self.conn, "compilation_vid", "UC_compilation", song_id=2)
        add_video(self.conn, "artist_vid", "UC_keep", song_id=2)

        self._purge({"UC_drop"})

        self.assertEqual(self._song_anchor(2), "UC_keep")

    def test_reanchor_prefers_channel_with_more_videos(self):
        self._add_shared_channel("UC_compilation")
        self._add_shared_channel("UC_playlist")
        add_video(self.conn, "compilation_vid", "UC_compilation", song_id=2)
        add_video(self.conn, "playlist_vid_1", "UC_playlist", song_id=2)
        add_video(self.conn, "playlist_vid_2", "UC_playlist", song_id=2)

        self._purge({"UC_drop"})

        self.assertEqual(self._song_anchor(2), "UC_playlist")

    def test_reanchor_breaks_ties_by_channel_id(self):
        add_channel(self.conn, "UC_artist")
        add_video(self.conn, "later_channel_vid", "UC_keep", song_id=2)
        add_video(self.conn, "earlier_channel_vid", "UC_artist", song_id=2)

        self._purge({"UC_drop"})

        self.assertEqual(self._song_anchor(2), "UC_artist")


class RealExcludeFileTest(unittest.TestCase):
    def test_the_shipped_kpop_exclude_file_parses(self):
        ids = discovery._excluded_channel_ids("kpop")
        self.assertTrue(ids, "kpop_exclude.yaml should list the known genre false positives")
        for channel_id in ids:
            with self.subTest(channel_id=channel_id):
                self.assertTrue(channel_id.startswith("UC"))

    def test_known_non_kpop_wikidata_channels_are_excluded(self):
        ids = discovery._excluded_channel_ids("kpop")
        for channel_id in (
            "UC-6lK20fJE_YVW_nshsDwaA",  # El Bogueto
            "UCmge8Zf3Pu4pmWdpDDBG1Qw",  # Eve Rak
            "UCES2WzhPIl9BkvA2nnCRGlw",  # KAJ
            "UCGZg4ZMd0Xr4Q8W42N9d5Kw",  # Markus VMG
        ):
            with self.subTest(channel_id=channel_id):
                self.assertIn(channel_id, ids)


if __name__ == "__main__":
    unittest.main()
