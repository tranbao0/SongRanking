import io
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest import mock

from .context import add_channel, add_snapshot, add_video
from registry import catalog, db, db_hygiene, discovery, song_grouping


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

    def test_attach_only_channels_never_become_anchors(self):
        (self.path.parent / "kpop_manual.yaml").write_text(
            "- channel_id: show-a\n"
            "  display_name: Broadcaster A\n"
            "  shared: true\n"
            "  require_confirmed_artist: true\n"
            "  attach_only: true\n",
            encoding="utf-8",
        )
        stage_only = self.add_song("alpha", ("show-a", "NiziU - Jolly Jolly [Music Bank] | KBS WORLD TV"))

        self.assertIn("  Re-anchor 0 song(s) to the channel of their artist.", self.clean())
        self.assertEqual(self.anchors(self.conn)[stage_only], "alpha")

    def test_songs_owned_by_attach_only_channels_are_removed_and_uploads_rejected(self):
        (self.path.parent / "kpop_manual.yaml").write_text(
            "- channel_id: show-a\n"
            "  display_name: Broadcaster A\n"
            "  shared: true\n"
            "  require_confirmed_artist: true\n"
            "  attach_only: true\n",
            encoding="utf-8",
        )
        owned = self.add_song("show-a", ("show-a", "[DEBUT & PRESENT STAGE] Through the Years"))
        joined = self.add_song(
            "show-a",
            ("show-a", "NiziU - Jolly Jolly [Music Bank]"),
            ("alpha", "NiziU 'Jolly Jolly' M/V"),
        )
        stage_only = self.add_song("alpha", ("show-a", "NiziU - Take a picture [Music Bank]"))

        self.assertIn("  Remove 1 song(s) that only attach-only channels upload.", self.clean())
        anchors = self.anchors(self.conn)
        self.assertNotIn(owned, anchors)
        self.assertIn(joined, anchors)
        self.assertIn(stage_only, anchors)
        self.assertEqual(
            [tuple(r) for r in self.conn.execute("SELECT video_id, reason FROM rejected_videos")],
            [(f"{owned}-0", "grouping")],
        )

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
        rejected = dict(self.conn.execute("SELECT video_id, reason FROM rejected_videos"))
        self.assertEqual(rejected, {f"{bad_solo}-0": "title", f"{mixed}-0": "title"})

    def test_legacy_moves_record_why_each_upload_left(self):
        add_video(self.conn, "legacy-blocked", "alpha", "NiziU Jolly Jolly Teaser")
        add_video(self.conn, "legacy-ungrouped", "alpha", "NiziU 'Jolly Jolly' M/V")
        add_snapshot(self.conn, "legacy-ungrouped", "2026-01-01", 10)
        grouped = self.add_song("alpha", ("alpha", "NiziU 'Take a picture' M/V"))
        add_snapshot(self.conn, f"{grouped}-0", "2026-01-02", 10)

        self.assertIn("  Move 2 legacy upload(s) to rejected videos.", self.clean())
        self.assertEqual(
            dict(self.conn.execute("SELECT video_id, reason FROM rejected_videos")),
            {"legacy-blocked": "title", "legacy-ungrouped": "grouping"},
        )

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

    def test_cleanup_refreshes_open_distributor_flag_on_existing_and_legacy_db(self):
        (self.path.parent / "kpop_manual.yaml").write_text(
            "- channel_id: show-a\n  shared: true\n  open_distributor: true\n",
            encoding="utf-8",
        )
        output = self.clean()
        self.assertIn("  Update 1 shared channel flag(s).", output)
        row = self.conn.execute(
            "SELECT is_shared, require_confirmed_artist, open_distributor FROM channels WHERE channel_id = 'show-a'"
        ).fetchone()
        self.assertEqual((row["is_shared"], row["require_confirmed_artist"], row["open_distributor"]), (1, 0, 1))
        self.assertEqual(len(self.backups()), 1)
        self.assertNotIn("Update", self.clean())

        # Legacy DB missing recent columns migrates, updates flags, and excises blocked uploads cleanly.
        legacy_dir = self.enterContext(tempfile.TemporaryDirectory())
        legacy_path = Path(legacy_dir) / "legacy.db"
        (Path(legacy_dir) / "kpop_manual.yaml").write_text(
            "- channel_id: show-a\n  shared: true\n  open_distributor: true\n",
            encoding="utf-8",
        )
        with closing(sqlite3.connect(legacy_path)) as legacy:
            legacy.executescript("""
                CREATE TABLE channels (
                    channel_id TEXT PRIMARY KEY, genre TEXT NOT NULL, display_name TEXT NOT NULL,
                    source TEXT NOT NULL, source_ref TEXT, added_date TEXT NOT NULL,
                    is_shared INTEGER NOT NULL DEFAULT 0,
                    require_confirmed_artist INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE songs (
                    song_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    channel_id TEXT NOT NULL, canonical_title TEXT NOT NULL, grouped_at TEXT NOT NULL
                );
                CREATE TABLE videos (
                    video_id TEXT PRIMARY KEY, channel_id TEXT NOT NULL, title TEXT NOT NULL,
                    url TEXT NOT NULL, published_at TEXT NOT NULL, discovered_at TEXT NOT NULL,
                    song_id INTEGER, tags TEXT
                );
                CREATE TABLE view_snapshots (
                    video_id TEXT NOT NULL, snapshot_date TEXT NOT NULL, views INTEGER NOT NULL,
                    PRIMARY KEY (video_id, snapshot_date)
                );
                CREATE TABLE rejected_videos (
                    video_id TEXT PRIMARY KEY, channel_id TEXT NOT NULL, title TEXT NOT NULL,
                    checked_at TEXT NOT NULL
                );
                INSERT INTO channels VALUES (
                    'show-a', 'kpop', 'Broadcaster A', 'manual', NULL, '2026-01-01', 1, 0
                );
                INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) VALUES (
                    1, 'show-a', 'Artist - Song AI MV', '2026-01-01'
                );
                INSERT INTO videos VALUES (
                    'legacy-blocked', 'show-a', 'Artist - Song AI MV',
                    'https://youtu.be/legacy-blocked', '2026-01-01', '2026-01-01', 1, NULL
                );
            """)
            legacy.commit()

        with mock.patch.object(db, "LOCAL_WORKING_DB_PATH", legacy_path), \
             mock.patch.object(discovery, "CHANNELS_DIR", Path(legacy_dir)), \
             redirect_stdout(io.StringIO()) as legacy_out:
            self.assertTrue(db_hygiene.clean_db(assume_yes=True))
        self.assertIn("  Update 1 shared channel flag(s).", legacy_out.getvalue())
        self.assertIn("  Remove 1 blocked grouped upload(s).", legacy_out.getvalue())
        with closing(sqlite3.connect(legacy_path)) as legacy:
            self.assertEqual(
                legacy.execute(
                    "SELECT is_shared, require_confirmed_artist, open_distributor "
                    "FROM channels WHERE channel_id = 'show-a'"
                ).fetchone(),
                (1, 0, 1),
            )
            self.assertEqual(
                legacy.execute("SELECT video_id, reason FROM rejected_videos").fetchall(),
                [("legacy-blocked", "title")],
            )
            self.assertEqual(legacy.execute("SELECT video_id FROM videos").fetchall(), [])
            self.assertEqual(legacy.execute("SELECT song_id FROM songs").fetchall(), [])

    def test_cleanup_excises_excluded_shared_artists_and_ai_music_markers_while_keeping_controls(self):
        from shared import config

        # Use the real kpop_exclude_artists.yaml while keeping the temp kpop_manual.yaml isolated.
        (self.path.parent / "kpop_exclude_artists.yaml").write_text(
            (config.CHANNELS_DIR / "kpop_exclude_artists.yaml").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        bb = self.add_song("show-a", ("show-a", "[MV] Bancha Bara(반차바라) - Worked on My Machine"))
        bara = self.add_song("show-a", ("show-a", "BARA - 광명진언 Mantra of Light (Jazz Ver.) Official M/V"))
        banderous = self.add_song("show-a", ("show-a", "BANDEROUS(밴더러스) - Track Official MV"))
        sentimental = self.add_song("show-a", ("show-a", "감성단속반 - Track Official MV"))
        ai_title = self.add_song("show-a", ("show-a", "Act X - Song AI MV"))
        ai_tagged = self.add_song("alpha", ("alpha", "신동댕동 '왕관 대신 체크' MV"))
        self.conn.execute(
            "UPDATE videos SET tags = ? WHERE song_id = ?",
            ('["Suno", "수노"]', ai_tagged),
        )
        keep_bara_bam = self.add_song("show-a", ("show-a", "[MV] OH MY GIRL(오마이걸) _ Bara Bam(바라밤)"))
        keep_bara_pipe = self.add_song("show-a", ("show-a", "[MV] OH MY GIRL | Bara Bam"))
        keep_bara_space = self.add_song("show-a", ("show-a", "[MV] OH MY GIRL Bara Bam"))
        keep_non_shared = self.add_song("alpha", ("alpha", "BARA - Solo Channel MV"))
        self.conn.execute(
            "UPDATE videos SET tags = 'not-json' WHERE song_id = ?",
            (keep_non_shared,),
        )

        output = self.clean()
        self.assertIn("  Remove 6 blocked grouped upload(s).", output)
        remaining_songs = set(r[0] for r in self.conn.execute("SELECT song_id FROM songs"))
        self.assertEqual(remaining_songs, {keep_bara_bam, keep_bara_pipe, keep_bara_space, keep_non_shared})
        rejected_ids = {r[0] for r in self.conn.execute("SELECT video_id FROM rejected_videos")}
        self.assertEqual(
            rejected_ids,
            {f"{sid}-0" for sid in (bb, bara, banderous, sentimental, ai_title, ai_tagged)},
        )

        # Verify newly promoted shared channels from kpop_manual.yaml also excise excluded artists in one pass.
        self.add_channel("newly-shared", "Newly Shared Dist", shared=False)
        (self.path.parent / "kpop_manual.yaml").write_text(
            "- channel_id: newly-shared\n  shared: true\n",
            encoding="utf-8",
        )
        promoted_excl = self.add_song("newly-shared", ("newly-shared", "BANDEROUS - Track Official MV"))
        output2 = self.clean()
        self.assertIn("  Update 1 shared channel flag(s).", output2)
        self.assertIn("  Remove 1 blocked grouped upload(s).", output2)
        self.assertIsNone(
            self.conn.execute("SELECT 1 FROM songs WHERE song_id = ?", (promoted_excl,)).fetchone()
        )

    def test_listed_song_leaves_whole_and_never_returns_while_a_clean_song_stays(self):
        self.addCleanup(lambda: self.conn.close())
        listed = self.path.parent / "kpop_exclude_songs.yaml"
        listed.write_text("- {video_id: listed-mv, reason: r, source: s}\n", encoding="utf-8")
        song = self.conn.execute(
            "INSERT INTO songs (channel_id, canonical_title, grouped_at) VALUES ('alpha', 'Glow', 'today')"
        ).lastrowid
        add_video(self.conn, "listed-mv", "alpha", "NiziU - Glow MV", song_id=song)
        add_video(self.conn, "sibling", "show-a", "[MV] NiziU _ Glow", song_id=song)
        clean = self.add_song("alpha", ("alpha", "NiziU - Clean MV"))

        def recheck_and_resync():
            meta = {"views": 9, "duration": 200, "release_date": "2026.12.01", "tags": [], "description": ""}
            with mock.patch.object(catalog, "batch_fetch_metadata", side_effect=lambda urls, **_: {u: meta for u in urls}), \
                 mock.patch.object(song_grouping, "call_gemini", side_effect=AssertionError("AI must not run")):
                summary = catalog.recheck_rejected_videos("kpop", create_songs=True)

            uploads = {
                "alpha": [("listed-mv", "NiziU - Glow MV"), ("fresh-mv", "NiziU - Fresh MV")],
                "show-a": [("sibling", "[MV] NiziU _ Glow")],
            }
            with mock.patch.object(catalog, "get_client"), \
                 mock.patch.object(catalog, "_prefetch_channel_statuses",
                                   return_value={c: (f"PL_{c}", 9) for c in uploads}), \
                 mock.patch.object(catalog, "_list_new_uploads", side_effect=lambda yt, playlist, *a, **k: [
                     {"video_id": v, "title": t, "published_at": "2026-12-01T00:00:00Z"}
                     for v, t in uploads[playlist[3:]]
                 ]), \
                 mock.patch.object(catalog, "_fetch_video_details", side_effect=lambda yt, ids: {
                     v: {"duration": 200, "tags": [], "contains_synthetic_media": False, "description": ""} for v in ids
                 }), \
                 mock.patch.object(song_grouping, "call_gemini", side_effect=AssertionError("AI must not run")), \
                 redirect_stdout(io.StringIO()):
                catalog.sync_videos(list(uploads), use_ai=False)
            self.conn.close()
            self.conn = db.get_connection()
            return summary

        # One listed upload keeps its whole mixed-channel song linked and names the sibling to vet.
        self.assertIn(f"  Keep excluded song {song}. Vet and list sibling first.", self.clean())
        self.assertEqual(
            {r[0] for r in self.conn.execute("SELECT video_id FROM videos WHERE song_id = ?", (song,))},
            {"listed-mv", "sibling"},
        )

        recheck_and_resync()
        self.assertEqual(
            dict(self.conn.execute("SELECT video_id, song_id FROM videos WHERE video_id IN ('listed-mv', 'sibling')")),
            {"listed-mv": song, "sibling": song},
        )
        self.assertIsNone(self.conn.execute("SELECT 1 FROM rejected_videos").fetchone())

        listed.write_text(listed.read_text() + "- {video_id: sibling, reason: r, source: s}\n", encoding="utf-8")
        self.assertIn("  Remove 2 blocked grouped upload(s).", self.clean())
        self.conn.close()
        self.conn = db.get_connection()
        self.assertIsNone(self.conn.execute("SELECT 1 FROM songs WHERE song_id = ?", (song,)).fetchone())
        summary = recheck_and_resync()
        self.assertEqual((summary["rows_checked"], summary["candidates"], summary["rescued"]), (2, 0, 0))

        # Unseen again, the listed uploads stay out of a full resync while a new clean upload joins.
        self.conn.execute("DELETE FROM rejected_videos")
        self.conn.commit()
        recheck_and_resync()
        self.conn.close()
        self.conn = db.get_connection()
        self.assertEqual(
            dict(self.conn.execute("SELECT video_id, reason FROM rejected_videos ORDER BY video_id")),
            {"listed-mv": "metadata", "sibling": "metadata"},
        )
        videos = {r[0] for r in self.conn.execute("SELECT video_id FROM videos")}
        self.assertFalse(videos & {"listed-mv", "sibling"})
        self.assertIn("fresh-mv", videos)
        self.assertIsNotNone(self.conn.execute("SELECT 1 FROM songs WHERE song_id = ?", (clean,)).fetchone())

    def test_listed_ungrouped_upload_and_listed_song_leave_in_one_run(self):
        self.addCleanup(lambda: self.conn.close())
        (self.path.parent / "kpop_exclude_songs.yaml").write_text(
            "- {video_id: listed-mv, reason: r, source: s}\n- {video_id: loose, reason: r, source: s}\n",
            encoding="utf-8",
        )
        song = self.add_song("alpha", ("alpha", "NiziU - Glow MV"))
        self.conn.execute("UPDATE videos SET video_id = 'listed-mv' WHERE song_id = ?", (song,))
        add_video(self.conn, "loose", "alpha", "NiziU - Loose MV")
        clean = self.add_song("alpha", ("alpha", "NiziU - Clean MV"))

        self.assertIn("  Remove 2 blocked grouped upload(s).", self.clean())
        self.conn.close()
        self.conn = db.get_connection()
        self.assertEqual(
            dict(self.conn.execute("SELECT video_id, reason FROM rejected_videos ORDER BY video_id")),
            {"listed-mv": "metadata", "loose": "metadata"},
        )
        self.assertFalse({r[0] for r in self.conn.execute("SELECT video_id FROM videos")} & {"listed-mv", "loose"})
        self.assertIsNone(self.conn.execute("SELECT 1 FROM songs WHERE song_id = ?", (song,)).fetchone())
        self.assertIsNotNone(self.conn.execute("SELECT 1 FROM songs WHERE song_id = ?", (clean,)).fetchone())

    def test_blocked_grouped_uploads_handles_legacy_schema_without_video_tags_or_is_shared(self):
        with closing(sqlite3.connect(":memory:")) as legacy:
            legacy.row_factory = sqlite3.Row
            legacy.executescript("""
                CREATE TABLE channels (
                    channel_id TEXT PRIMARY KEY, genre TEXT NOT NULL, display_name TEXT NOT NULL,
                    source TEXT NOT NULL
                );
                CREATE TABLE videos (
                    video_id TEXT PRIMARY KEY, channel_id TEXT NOT NULL, title TEXT NOT NULL,
                    song_id INTEGER
                );
                INSERT INTO channels VALUES ('c1', 'kpop', 'Artist', 'wikidata');
                INSERT INTO videos VALUES ('v_ok', 'c1', 'Artist - Song Official MV', 1);
                INSERT INTO videos VALUES ('v_ai', 'c1', 'Artist - Song AI MV', 2);
            """)
            blocked = db_hygiene._blocked_grouped_uploads(legacy)
        self.assertEqual([row["video_id"] for row in blocked], ["v_ai"])

    def test_legacy_uploads_preserves_ungrouped_manual_video_with_blocked_title_or_snapshots(self):
        grouped_song = self.add_song("alpha", ("alpha", "NiziU - Current MV"))
        add_video(self.conn, "pin-blocked", "pinned", "Behind The Scenes Making Film", song_id=None)
        add_video(self.conn, "pin-snapped", "pinned", "Pinned Soundtrack Clip", song_id=None)
        add_video(self.conn, "alpha-blocked", "alpha", "Behind The Scenes Making Film", song_id=None)
        self.conn.execute(
            "INSERT INTO view_snapshots (video_id, snapshot_date, views) VALUES "
            "(?, '2026-01-02', 1000), ('pin-snapped', '2026-01-01', 500)",
            (f"{grouped_song}-0",),
        )
        self.conn.commit()

        output = self.clean()
        self.assertIn("  Move 1 legacy upload(s) to rejected videos.", output)
        remaining = {r["video_id"] for r in self.conn.execute("SELECT video_id FROM videos")}
        rejected = {r["video_id"] for r in self.conn.execute("SELECT video_id FROM rejected_videos")}
        self.assertIn("pin-blocked", remaining)
        self.assertIn("pin-snapped", remaining)
        self.assertEqual(rejected, {"alpha-blocked"})

    def test_clean_db_honors_yaml_target_and_match_performer_on_manual_video_anchors(self):
        self.add_channel("UC_bts", "BTS")
        self.add_channel("UC_rose", "Rosé")
        self.add_channel("UC_charlie", "Charlie Puth", source="manual_video")
        self.add_channel("UC_bruno", "Bruno Mars", source="manual_video")

        lr_anchored = self.add_song(
            "UC_bts",
            ("UC_charlie", "Charlie Puth - Left And Right (feat. Jung Kook of BTS) [Official Video]"),
        )
        lr_on_charlie = self.add_song(
            "UC_charlie",
            ("UC_charlie", "Charlie Puth - Left And Right (feat. Jung Kook of BTS) [Lyric Video]"),
        )
        apt_on_bruno = self.add_song(
            "UC_bruno",
            ("UC_bruno", "ROSÉ & Bruno Mars - APT. (Official Lyric Video)"),
        )
        (self.path.parent / "kpop_manual_videos.yaml").write_text(
            f"- video_id: {lr_anchored}-0\n"
            f"  channel_id: UC_charlie\n"
            f"  artist: BTS\n"
            f"- video_id: {lr_on_charlie}-0\n"
            f"  channel_id: UC_charlie\n"
            f"  artist: BTS\n",
            encoding="utf-8",
        )

        output = self.clean()
        self.assertIn("  Re-anchor 2 song(s) to the channel of their artist.", output)
        self.assertEqual(self.anchors(self.conn), {
            lr_anchored: "UC_bts",
            lr_on_charlie: "UC_bts",
            apt_on_bruno: "UC_rose",
        })
        self.assertIn("  Re-anchor 0 song(s) to the channel of their artist.", self.clean())

    def test_clean_db_leaves_hosted_standalone_manual_video_songs_anchored(self):
        self.add_channel("UC_twice", "TWICE")
        self.add_channel("UC_sony", "Sony Pictures Animation", source="manual_video")
        self.add_channel("UC_partner", "Partner Studio", source="manual_video")

        takedown = self.add_song(
            "UC_sony",
            ("UC_sony", "“Takedown” Official Lyric Video feat. Jeongyeon, Jihyo and Chaeyoung from TWICE | KPop Demon Hunters"),
        )
        multi_host = self.add_song(
            "UC_sony",
            ("UC_sony", "HUNTR/X - Golden Official Lyric Video"),
            ("UC_partner", "HUNTR/X - Golden Official Audio"),
            ("UC_partner", "HUNTR/X - Golden Visualizer"),
        )
        confirmed_beats_manual = self.add_song(
            "show-a",
            ("pinned", "Unmatched Collab Cut 1"),
            ("pinned", "Unmatched Collab Cut 2"),
            ("alpha", "Unmatched Collab Cut 3"),
        )

        output = self.clean()
        self.assertIn("  Re-anchor 1 song(s) to the channel of their artist.", output)
        self.assertEqual(self.anchors(self.conn), {
            takedown: "UC_sony",
            multi_host: "UC_sony",
            confirmed_beats_manual: "alpha",
        })

    def test_clean_db_preserves_pinned_override_on_tracked_channel_in_legacy_and_blocked_grouped(self):
        bts_cid = "UCLkAepWjdylmXSltofFvsYQ"
        self.add_channel(bts_cid, "BTS", source="wikidata")
        (self.path.parent / "kpop_manual_videos.yaml").write_text(
            "- video_id: jEdfjuG0Fx4\n"
            f"  channel_id: {bts_cid}\n"
            "  artist: BTS\n"
            "- video_id: pinned-grouped-mix\n"
            f"  channel_id: {bts_cid}\n"
            "  artist: BTS\n",
            encoding="utf-8",
        )

        # Ungrouped pinned override with blocked title + snapshot must survive _legacy_uploads,
        # while a non-pinned ungrouped blocked video on the same tracked channel is moved.
        grouped_song = self.add_song(bts_cid, (bts_cid, "BTS - Dynamite Official MV"))
        add_video(self.conn, "jEdfjuG0Fx4", bts_cid, "Behind The Scenes Making Film", song_id=None)
        add_video(self.conn, "bts-unpinned-blocked", bts_cid, "Behind The Scenes Making Film", song_id=None)
        self.conn.execute(
            "INSERT INTO view_snapshots (video_id, snapshot_date, views) VALUES "
            "(?, '2026-01-02', 1000), ('jEdfjuG0Fx4', '2026-01-01', 500)",
            (f"{grouped_song}-0",),
        )

        # Grouped pinned override with an explicitly blocked title must survive _blocked_grouped_uploads,
        # while a non-pinned grouped explicitly blocked video on the same channel is excised.
        pinned_song_id = self.conn.execute(
            "INSERT INTO songs (channel_id, canonical_title, grouped_at) VALUES (?, 'Pinned Mix Song', 'today')",
            (bts_cid,),
        ).lastrowid
        add_video(
            self.conn, "pinned-grouped-mix", bts_cid,
            "BTS - Pinned Track (SUPERNOVA 7 MIX)", song_id=pinned_song_id,
        )
        unpinned_blocked_song = self.add_song(bts_cid, (bts_cid, "BTS - Track AI MV"))
        self.conn.commit()

        output = self.clean()
        self.assertIn("  Remove 1 blocked grouped upload(s).", output)
        self.assertIn("  Move 1 legacy upload(s) to rejected videos.", output)

        remaining = {r["video_id"] for r in self.conn.execute("SELECT video_id FROM videos")}
        rejected = {r["video_id"] for r in self.conn.execute("SELECT video_id FROM rejected_videos")}
        self.assertIn("jEdfjuG0Fx4", remaining)
        self.assertIn("pinned-grouped-mix", remaining)
        self.assertEqual(rejected, {"bts-unpinned-blocked", f"{unpinned_blocked_song}-0"})

    def test_clean_db_keeps_what_attach_only_ingest_admits_and_never_rehomes_from_it(self):
        self.add_channel("UC_mnet", "Mnet K-POP", shared=True, source="manual")
        self.add_channel("UC_nct", "NCT DREAM")
        self.add_channel("UC_huntrx", "HUNTR/X")
        self.add_channel("UC_ejae", "EJAE")
        self.add_channel("UC_sony", "Sony Pictures Animation", source="manual_video")
        self.add_channel("UC_tonight", "The Tonight Show Starring Jimmy Fallon", shared=True, source="performance_source")
        (self.path.parent / "kpop_manual.yaml").write_text(
            "- channel_id: UC_mnet\n  display_name: Mnet K-POP\n  shared: true\n  attach_only: true\n",
            encoding="utf-8",
        )
        stage_title = "[NCT DREAM - Candy] Comeback Stage | #엠카운트다운 EP.778 | Mnet 221229 방송"
        stage_song = self.add_song("UC_nct", ("UC_nct", "NCT DREAM 'Candy' MV"), ("UC_mnet", stage_title))
        golden = self.add_song(
            "UC_sony",
            ("UC_sony", "“Golden” KPop Demon Hunters (Soundtrack from the Netflix Film) | HUNTR/X"),
            ("UC_tonight", "EJAE, Audrey Nuna and Rei Ami from KPop Demon Hunters: Golden | The Tonight Show"),
            ("UC_tonight", "EJAE, Audrey Nuna & REI AMI from KPop Demon Hunters - Golden (Glowin’ Version)"),
        )
        mnet = self.conn.execute("SELECT * FROM channels WHERE channel_id = 'UC_mnet'").fetchone()
        admitted, blocked = catalog._prefilter_uploads(
            {**dict(mnet), "require_confirmed_artist": 0},
            [{"video_id": "ingest", "title": stage_title}],
            None,
            None,
            attach_only=discovery.is_attach_only_channel("kpop", "UC_mnet", mnet["source"]),
        )
        self.assertEqual(([u["video_id"] for u in admitted], blocked), (["ingest"], []))

        self.clean()

        videos = {r["video_id"] for r in self.conn.execute("SELECT video_id FROM videos")}
        self.assertIn(f"{stage_song}-1", videos)
        self.assertEqual(self.anchors(self.conn)[golden], "UC_huntrx")
