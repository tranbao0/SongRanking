import io
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest import mock

from .context import add_channel, add_video
from registry import db, db_hygiene, discovery


class CleanDbAnchorsTest(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(folder) / "registry.db"
        self.enterContext(mock.patch.object(db, "LOCAL_WORKING_DB_PATH", self.path))
        self.enterContext(mock.patch.object(discovery, "CHANNELS_DIR", Path(folder)))
        self.conn = self.enterContext(closing(db.get_connection()))
        self.add_channel("alpha", "NiziU")
        self.add_channel("beta-home", "Dreamcatcher")
        self.add_channel("beta-secondary", "Dreamcatcher")
        self.add_channel("gamma", "aespa")
        self.add_channel("show-a", "Broadcaster A", shared=True)
        self.add_channel("show-b", "Broadcaster B", shared=True)
        self.add_channel("pinned", "Pinned", source="manual_video")
        add_video(self.conn, "home-counter", "beta-home", "Dreamcatcher BOCA Official MV")

    def add_channel(self, channel_id, name, *, shared=False, genre="kpop", source="wikidata"):
        add_channel(self.conn, channel_id, genre=genre, display_name=name, source=source)
        if shared:
            self.conn.execute("UPDATE channels SET is_shared = 1 WHERE channel_id = ?", (channel_id,))

    def add_song(self, anchor, *uploads):
        song_id = self.conn.execute(
            "INSERT INTO songs (channel_id, canonical_title, grouped_at) VALUES (?, ?, 'today')",
            (anchor, f"Song {len(self.anchors(self.conn))}"),
        ).lastrowid
        for number, (host, title) in enumerate(uploads):
            add_video(self.conn, f"{song_id}-{number}", host, title, song_id=song_id)
        return song_id

    @staticmethod
    def anchors(conn):
        return dict(conn.execute("SELECT song_id, channel_id FROM songs ORDER BY song_id"))

    def backups(self):
        return list(self.path.parent.glob("*.pre-clean-db.db"))

    def clean(self, *, assume_yes=True):
        self.conn.commit()
        with redirect_stdout(io.StringIO()) as output:
            db_hygiene.clean_db(assume_yes=assume_yes)
        return output.getvalue()

    def test_artist_votes_use_the_anchor_genre_and_keep_existing_home_channels(self):
        self.add_channel("other-alpha", "Eve", genre="jpop")
        self.add_channel("other-beta", "Aimer", genre="jpop")
        self.add_channel("other-aimer", "Aimer", genre="kpop")
        wrong = self.add_song("alpha", ("show-a", "Dreamcatcher 'Boca' Official MV"))
        correct = self.add_song("alpha", ("show-a", "NiziU 'Make you happy' Live"))
        secondary = self.add_song("beta-secondary", ("show-a", "Dreamcatcher 'Boca' Live"))
        majority = self.add_song(
            "gamma", ("show-a", "Dreamcatcher Live"), ("show-a", "NiziU Live"),
            ("show-b", "NiziU Official MV"),
        )
        length_tie = self.add_song("gamma", ("show-a", "NiziU Live"), ("show-b", "Dreamcatcher Live"))
        name_tie = self.add_song("beta-home", ("show-a", "aespa Live"), ("show-b", "NiziU Live"))
        other_genre = self.add_song("other-alpha", ("show-a", "Aimer 'Brave Shine' Live"))

        self.assertIn("  Re-anchor 5 song(s) to the channel of their artist.", self.clean())
        self.assertEqual(self.anchors(self.conn), {
            wrong: "beta-home",
            correct: "alpha",
            secondary: "beta-secondary",
            majority: "alpha",
            length_tie: "beta-home",
            name_tie: "alpha",
            other_genre: "other-beta",
        })

    def test_unmatched_songs_use_host_order_and_ineligible_songs_stay(self):
        non_shared = self.add_song(
            "alpha", ("show-a", "Clip One"), ("show-a", "Clip Two"), ("pinned", "Clip Three"),
        )
        most_videos = self.add_song(
            "alpha", ("show-a", "Clip One"), ("show-b", "Clip Two"), ("show-b", "Clip Three"),
        )
        host_tie = self.add_song("alpha", ("show-b", "Clip One"), ("show-a", "Clip Two"))
        on_anchor = self.add_song("alpha", ("alpha", "Clip One"), ("show-a", "Dreamcatcher Live"))
        unmatched_shared = self.add_song("show-a", ("show-b", "Clip One"))
        no_videos = self.add_song("alpha")

        self.assertIn("  Re-anchor 3 song(s) to the channel of their artist.", self.clean())
        self.assertEqual(self.anchors(self.conn), {
            non_shared: "pinned",
            most_videos: "show-b",
            host_tie: "show-a",
            on_anchor: "alpha",
            unmatched_shared: "show-a",
            no_videos: "alpha",
        })

    def test_shared_anchor_songs_reanchor_to_matched_artist_or_non_shared_host(self):
        hosted_on_label = self.add_song("show-a", ("show-a", "Dreamcatcher 'BOCA' MV"))
        cross_shared = self.add_song("show-a", ("show-b", "NiziU 'Jolly Jolly' M/V"))
        unmatched_non_shared = self.add_song("show-a", ("pinned", "Pinned Official MV"))
        unmatched_shared = self.add_song("show-a", ("show-a", "Unknown Artist Official MV"))

        self.assertIn("  Re-anchor 3 song(s) to the channel of their artist.", self.clean())
        self.assertEqual(self.anchors(self.conn), {
            hosted_on_label: "beta-home",
            cross_shared: "alpha",
            unmatched_non_shared: "pinned",
            unmatched_shared: "show-a",
        })

    def test_blocked_grouped_uploads_are_excised_while_manual_videos_survive(self):
        bad_solo = self.add_song(
            "alpha", ("alpha", "[몬채널][B] EP.525 THE X : NEXUS ENCORE MD&poster shooting"),
        )
        mixed = self.add_song(
            "alpha",
            ("alpha", "Intro+SUN KISS (MAMA ver.) Dance Practice"),
            ("alpha", "TUIDE 'SUN KISS' Official Music Video"),
        )
        self.conn.execute(
            "UPDATE songs SET canonical_title = ? WHERE song_id = ?",
            ("Intro+SUN KISS (MAMA ver.) Dance Practice", mixed),
        )
        pinned_cover = self.add_song("pinned", ("pinned", "Studio Vocal Cover | Official Song Clip"))

        output = self.clean()
        self.assertIn("  Remove 2 blocked grouped upload(s).", output)
        remaining_songs = dict(self.conn.execute("SELECT song_id, canonical_title FROM songs"))
        self.assertNotIn(bad_solo, remaining_songs)
        self.assertEqual(remaining_songs[mixed], "TUIDE 'SUN KISS' Official Music Video")
        self.assertIn(pinned_cover, remaining_songs)
        rejected_ids = {r[0] for r in self.conn.execute("SELECT video_id FROM rejected_videos")}
        self.assertEqual(rejected_ids, {f"{bad_solo}-0", f"{mixed}-0"})

    def test_excluded_channels_are_purged_during_cleanup(self):
        self.add_channel("UC_bad", "El Bogueto")
        bad_song = self.add_song("UC_bad", ("UC_bad", "El Bogueto - Song Official Video"))
        (self.path.parent / "kpop_exclude.yaml").write_text(
            "- channel_id: UC_bad\n", encoding="utf-8",
        )

        output = self.clean()
        self.assertIn("  Remove 1 excluded channel(s).", output)
        self.assertIsNone(
            self.conn.execute("SELECT 1 FROM channels WHERE channel_id = 'UC_bad'").fetchone()
        )
        self.assertIsNone(
            self.conn.execute("SELECT 1 FROM songs WHERE song_id = ?", (bad_song,)).fetchone()
        )

    def test_ungrouped_upload_on_excluded_channel_is_purged_not_re_rejected(self):
        self.add_channel("UC_bad", "El Bogueto")
        self.conn.execute(
            "INSERT INTO videos (video_id, channel_id, title, url, published_at, discovered_at, song_id) "
            "VALUES ('bad-legacy', 'UC_bad', 'El Bogueto Behind Vlog', 'https://youtu.be/bad-legacy', "
            "'2026-01-01', '2026-01-01', NULL)"
        )
        self.conn.commit()
        (self.path.parent / "kpop_exclude.yaml").write_text(
            "- channel_id: UC_bad\n", encoding="utf-8",
        )

        output = self.clean()
        self.assertIn("  Remove 1 excluded channel(s).", output)
        self.assertIn("  Move 0 legacy upload(s) to rejected videos.", output)
        self.assertEqual(
            self.conn.execute("SELECT video_id FROM rejected_videos").fetchall(),
            [],
        )
        self.assertIn("  Move 0 legacy upload(s) to rejected videos.", self.clean())
        self.assertEqual(len(self.backups()), 1)

    def test_featured_guests_never_set_anchors_and_self_attribution_survives(self):
        self.add_channel("UC_kandis", "Kandis")
        guest_on_shared = self.add_song("show-a", ("show-a", 'Other Act "Song (Feat. Dreamcatcher)" M/V'))
        misanchored_guest = self.add_song(
            "beta-home", ("show-a", "[MV] HANHAE _ Love Again (feat. Member of Dreamcatcher)"),
        )
        own_song = self.add_song(
            "UC_kandis",
            ("UC_kandis", "KandiSilkWayStar | Live Performance | EP01 'Playground' (Original song by Kandis)"),
        )

        output = self.clean()
        self.assertIn("  Re-anchor 1 song(s) to the channel of their artist.", output)
        self.assertNotIn("blocked grouped upload", output)
        self.assertEqual(self.anchors(self.conn), {
            guest_on_shared: "show-a",
            misanchored_guest: "show-a",
            own_song: "UC_kandis",
        })

    def test_preview_confirmation_backup_and_repeat_run(self):
        song = self.add_song("alpha", ("show-a", "Dreamcatcher 'Boca' Official MV"))
        videos = self.conn.execute("SELECT * FROM videos ORDER BY video_id").fetchall()
        groups = self.conn.execute(
            "SELECT song_id, canonical_title, grouped_at FROM songs ORDER BY song_id"
        ).fetchall()

        with mock.patch("builtins.input", return_value="n") as prompt:
            self.assertIn("  Re-anchor 1 song(s) to the channel of their artist.", self.clean(assume_yes=False))
        prompt.assert_called_once()
        self.assertEqual(self.anchors(self.conn), {song: "alpha"})
        self.assertEqual(self.backups(), [])

        self.assertIn("  Re-anchor 1 song(s) to the channel of their artist.", self.clean())
        self.assertEqual(self.anchors(self.conn), {song: "beta-home"})
        self.assertEqual(self.conn.execute("SELECT * FROM videos ORDER BY video_id").fetchall(), videos)
        self.assertEqual(self.conn.execute(
            "SELECT song_id, canonical_title, grouped_at FROM songs ORDER BY song_id"
        ).fetchall(), groups)
        backups = self.backups()
        self.assertEqual(len(backups), 1)
        with closing(sqlite3.connect(backups[0])) as backup:
            self.assertEqual(self.anchors(backup), {song: "alpha"})

        self.assertIn("  Re-anchor 0 song(s) to the channel of their artist.", self.clean())
        self.assertEqual(self.backups(), backups)

    def test_reanchors_use_the_shared_flags_saved_by_cleanup(self):
        (self.path.parent / "kpop_manual.yaml").write_text(
            "- channel_id: beta-home\n  shared: true\n", encoding="utf-8",
        )
        song = self.add_song("alpha", ("show-a", "Dreamcatcher Live"))

        self.assertIn("  Re-anchor 1 song(s) to the channel of their artist.", self.clean())
        self.assertEqual(self.anchors(self.conn), {song: "beta-secondary"})
        self.assertIn("  Re-anchor 0 song(s) to the channel of their artist.", self.clean())
        self.assertEqual(len(self.backups()), 1)

    def test_cleanup_refreshes_require_confirmed_artist_flag_from_yaml(self):
        (self.path.parent / "kpop_manual.yaml").write_text(
            "- channel_id: show-a\n  shared: true\n  require_confirmed_artist: true\n",
            encoding="utf-8",
        )
        output = self.clean()
        self.assertIn("  Update 1 shared channel flag(s).", output)
        row = self.conn.execute(
            "SELECT is_shared, require_confirmed_artist FROM channels WHERE channel_id = 'show-a'"
        ).fetchone()
        self.assertEqual((row["is_shared"], row["require_confirmed_artist"]), (1, 1))
        self.assertEqual(len(self.backups()), 1)
        self.assertNotIn("Update", self.clean())
