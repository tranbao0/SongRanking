import ast
import importlib
import json
import sqlite3
import tempfile
import unittest
import unicodedata
from pathlib import Path
from unittest import mock

from .context import add_channel, add_snapshot, add_video, make_db
from registry import catalog, db, discovery, merge_versions, regroup, song_grouping
from shared import gemini_client, mv_filter, title_cleaner
import charts
import run


class PipelineGroupingTest(unittest.TestCase):
    def setUp(self):
        self.conn = make_db(keep_open=True)
        self.addCleanup(self.conn.really_close)
        add_channel(self.conn, "solo", display_name="NiziU")
        add_channel(self.conn, "extra", display_name="NiziU", source="manual")
        add_channel(self.conn, "label", display_name="Label")

    def test_old_schema_migrates_when_opened(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "registry.db"
            with sqlite3.connect(path) as old:
                old.execute("""CREATE TABLE channels (
                    channel_id TEXT PRIMARY KEY, genre TEXT, display_name TEXT,
                    source TEXT, source_ref TEXT, added_date TEXT
                )""")
                add_channel(old, "old")
            old.close()
            with mock.patch.object(db, "LOCAL_WORKING_DB_PATH", path):
                conn = db.get_connection()
                self.addCleanup(conn.close)
                self.assertEqual(conn.execute("SELECT is_shared FROM channels").fetchone()[0], 0)
                self.assertEqual(conn.execute("SELECT require_confirmed_artist FROM channels").fetchone()[0], 0)
                conn.close()

    def test_shared_channels_are_explicit_and_excluded_rejections_are_removed(self):
        self.conn.execute(
            "INSERT INTO rejected_videos (video_id, channel_id, title, checked_at) "
            "VALUES ('r', 'label', 'Teaser', 'today')"
        )
        with mock.patch.object(db, "get_connection", return_value=self.conn), \
             mock.patch.object(discovery.wikidata, "discover_channels", return_value=[]), \
             mock.patch.object(discovery, "_excluded_channel_ids", return_value={"label"}):
            discovery.sync_channels(["kpop"])
        self.assertIsNone(self.conn.execute("SELECT 1 FROM rejected_videos").fetchone())
        flags = dict(self.conn.execute("SELECT display_name, is_shared FROM channels"))
        for name in ("1theK", "HYBE LABELS", "KQ ENTERTAINMENT", "KBS WORLD TV", "SMTOWN",
                     "JYP Entertainment", "Starship Entertainment", "Antenna", "Woollim Entertainment",
                     "Cube Entertainment", "Music Universe K-909"):
            self.assertEqual(flags[name], 1, name)
        for name in ("BBGIRLS", "MEOVV", "cosmosy"):
            self.assertEqual(flags[name], 0, name)

    def test_regroup_links_shared_and_sibling_uploads(self):
        self.conn.execute("UPDATE channels SET is_shared = 1 WHERE channel_id = 'label'")
        song_id = self.conn.execute(
            "INSERT INTO songs (channel_id, canonical_title, grouped_at) VALUES ('solo', 'Sour Grapes', 'today')"
        ).lastrowid
        add_video(self.conn, "original", "solo", "NiziU 'Sour Grapes' Official MV", song_id=song_id)
        add_video(self.conn, "practice", "extra", "NiziU 'Sour Grapes' Dance Practice")
        add_video(self.conn, "stage", "label", "NiziU 'Sour Grapes' Stage Clip")
        with mock.patch.object(db, "get_connection", return_value=self.conn), \
             mock.patch.object(regroup.grouping_audit, "run_regroup_handoff") as handoff:
            self.assertTrue(regroup.regroup_all())
        handoff.assert_not_called()
        self.assertEqual({r[0] for r in self.conn.execute("SELECT song_id FROM videos")}, {song_id})
        self.assertEqual({v["uploader"] for v in charts._video_rows(self.conn, "kpop")}, {"NiziU"})

    def test_normal_catalog_sync_normalizes_titles_and_persists_rejections(self):
        uploads = [
            {"video_id": "song", "title": unicodedata.normalize("NFD", "한글 Official MV")},
            {"video_id": "reject", "title": unicodedata.normalize("NFD", "응원 Official MV")},
            {"video_id": "blocked", "title": unicodedata.normalize("NFD", "응원법 Official MV")},
        ]
        for upload in uploads:
            upload["published_at"] = "2026-11-29"
        details = {upload["video_id"]: {"duration": 120} for upload in uploads}
        response = '{"groups":[{"existing_id":null,"members":[1]}],"rejected":[2]}'
        with mock.patch.object(db, "get_connection", return_value=self.conn), \
             mock.patch.object(catalog, "get_client"), \
             mock.patch.object(catalog, "_prefetch_channel_statuses", return_value={"solo": ("playlist", 1000)}), \
             mock.patch.object(catalog, "_list_new_uploads", return_value=uploads), \
             mock.patch.object(catalog, "_fetch_video_details", return_value=details), \
             mock.patch.object(song_grouping, "call_gemini", return_value=response):
            self.assertEqual(catalog.sync_videos(channel_ids=["solo"]), 1)
        self.assertEqual(dict(self.conn.execute("SELECT video_id, title FROM videos")),
                         {"song": "한글 Official MV"})
        self.assertEqual(dict(self.conn.execute("SELECT video_id, title FROM rejected_videos")),
                         {"blocked": "응원법 Official MV", "reject": "응원 Official MV"})
        self.assertEqual(self.conn.execute("SELECT canonical_title FROM songs").fetchone()[0], "한글 Official MV")

    def test_chart_reports_the_artist_anchor_for_a_label_upload(self):
        self.conn.execute("INSERT INTO songs VALUES (1, 'solo', 'Sour Grapes', 'today')")
        add_video(self.conn, "stage", "label", song_id=1)
        self.assertEqual(charts._video_rows(self.conn, "kpop")[0]["uploader"], "NiziU")

    def test_artist_boundaries(self):
        self.assertIsNone(song_grouping.artist_pattern("JIN").search("Lee Mu-jin"))
        for name in ("f(x)", "MAMAMOO+", "100%", "15&", "MAVE:", "ICHILLIN'"):
            self.assertIsNotNone(song_grouping.artist_pattern(name).search(f"{name} Song"))
    def test_upload_formats(self):
        for marker in ("performance mv", "live dance practice", "special performance", "stage practice",
                       "stage clip", "stage cam", "live performance", "choreography demo"):
            with self.subTest(marker=marker):
                self.assertEqual(song_grouping.normalize_title(f"Song {marker}"), "song")

    def test_title_filter_preserves_song_names(self):
        for marker in ("Commentary", "코멘터리", "리액션", "응원법", "Fanchant", "Countdown",
                       "Poster Shooting", "MD&poster", "LIVE in New York Behind"):
            self.assertTrue(mv_filter.is_blocked_title(f"Artist Song {marker}"), marker)
        for title in ("Behind U", "Behind You", "Behind The Shine", "Behind the page", "Hands Behind My Back"):
            self.assertFalse(mv_filter.is_blocked_title(f"{title} Official MV"), title)

    def test_song_and_stage_titles_can_contain_promotion_words(self):
        titles = (
            'KISS OF LIFE "Countdown (BELLE Solo)" Official MV',
            'AMBER "Countdown (Feat. LDN Noise)" Music Video',
            'TWS "Countdown!" Official MV',
            '1TEAM "COUNTDOWN" Dance Practice',
            'P1Harmony "Countdown To Love" Performance Video',
            'Song Stage CAM @ M COUNTDOWN',
            'Song Stage at Mnet M! Countdown',
            'Song Live at COUNTDOWN JAPAN',
            'Song Choreography Video(응원법 Ver.)',
            "'Commentary' Official MV",
            "'코멘터리' Official MV",
            "'리액션' Official MV",
            "'응원법' Official MV",
            "'Fanchant' Official MV",
            "'Poster Shooting' Official MV",
            "'MD&poster' Official MV",
            "'Live in Tokyo Behind' Official MV",
        )
        for title in titles:
            with self.subTest(title=title):
                self.assertFalse(mv_filter.is_blocked_title(title))

    def test_hyphenated_subunits_match_the_artist_roster(self):
        cases = (
            ("JIN", "[MV] Kwon Jin-Ah(권진아) _ Behind the page", None),
            ("Joo", "Song Joo-hee - Love", None),
            ("Lee Jung", "Lee Jung-seob - Song", None),
            ("Min", "GIRL'S DAY MIN-AH - JUST ONCE", None),
            ("JIN", "Lee Mu-jin", None),
            ("Seo", "Kim Seo-yeon", None),
            ("JIN", "Park Jin-young(박진영)", None),
            ("JIN", "Kim Jin-woo", None),
            ("Min", "Lee Min-woo", None),
            ("Min", "Kim Min-wook", None),
            ("Hyun", "Lee Hyun-woo", None),
            ("Seung", "Cho Seung-woo", None),
            ("JIN", "Park Jin-yoon", None),
            ("EXO", "EXO-CBX", "EXO"),
            ("EXO", "EXO-SC", "EXO"),
            ("EXO", "EXO-K", "EXO"),
            ("EXO", "EXO-M", "EXO"),
            ("Super Junior", "SUPER JUNIOR-D&E", "Super Junior"),
            ("Super Junior", "Super Junior-M", "Super Junior"),
            ("Super Junior", "SUPER JUNIOR-K.R.Y.", "Super Junior"),
            ("Super Junior", "Super Junior-L.S.S.", "Super Junior"),
            ("Super Junior", "Super Junior-HAPPY", "Super Junior"),
            ("Super Junior", "Super Junior-YESUNG", "Super Junior"),
            ("Super Junior", "Super Junior-83Z", "Super Junior"),
            ("Super Junior", "Super Junior-T", "Super Junior"),
            ("Girls' Generation", "Girls' Generation-TTS", "Girls' Generation"),
            ("Girls' Generation", "Girls' Generation-Oh!GG", "Girls' Generation"),
            ("BtoB", "BtoB-BLUE(비투비-블루)", "BtoB"),
            ("JIN", "JIN 'Running Wild' MV", "JIN"),
        )
        for number, artist in enumerate(sorted({case[0] for case in cases})):
            add_channel(self.conn, f"artist-{number}", display_name=artist)
        patterns, _ = catalog._confirmed_artists(self.conn)
        index = song_grouping.build_artist_index(patterns["kpop"])
        by_artist = dict(patterns["kpop"])
        for artist, title, expected in cases:
            with self.subTest(title=title, matcher="pattern"):
                self.assertEqual(bool(by_artist[artist].search(title)), expected is not None)
            with self.subTest(title=title, matcher="index"):
                self.assertEqual(index.match(title), expected)

        for artist, subunit in (("EXO", "EXO-CBX"), ("SUPER JUNIOR", "SUPER JUNIOR-D&E"),
                                ("BTOB", "BTOB-BLUE")):
            with self.subTest(subunit=subunit):
                self.assertIsNotNone(song_grouping.artist_pattern(artist).search(f"{subunit} Stage Cam"))
                self.assertIsNotNone(song_grouping.artist_pattern(subunit).search(f"{subunit} Stage Cam"))

    def test_artist_match_order_does_not_follow_channel_ranking(self):
        add_channel(self.conn, "unit", display_name="NiziU Unit")
        add_video(self.conn, "main", "solo")
        for channel in ("extra", "unit"):
            patterns, homes = catalog._confirmed_artists(self.conn)
            index = song_grouping.build_artist_index(patterns["kpop"])
            self.assertEqual(index.match("NiziU Unit with NiziU"), "NiziU Unit")
            for number in range(2):
                add_video(self.conn, f"{channel}{number}", channel)
        _, homes = catalog._confirmed_artists(self.conn)
        self.assertEqual(homes["kpop"]["NiziU"], ["extra", "solo"])

    def test_local_regroup_loads_flags_before_grouping(self):
        label = "UCaO6TYtlC8U5ttz62hTrZgg"
        add_channel(self.conn, label, display_name="JYP Entertainment")
        add_video(self.conn, "artist", "solo", "NiziU Sour Grapes Official MV")
        add_video(self.conn, "broadcast", label, "NiziU Sour Grapes Stage Clip")
        with mock.patch.object(db, "get_connection", return_value=self.conn), \
             mock.patch.object(discovery.wikidata, "discover_channels", side_effect=AssertionError), \
             mock.patch.object(regroup.grouping_audit, "run_regroup_handoff"):
            regroup.regroup_all()
        self.assertEqual(self.conn.execute("SELECT is_shared FROM channels WHERE channel_id = ?", (label,)).fetchone()[0], 1)
        self.assertEqual(self.conn.execute("SELECT COUNT(DISTINCT song_id) FROM videos").fetchone()[0], 1)

    def test_format_words_can_appear_in_a_song_title(self):
        for name in ("Performance MV", "Live Dance Practice", "Special Performance",
                     "Stage Practice", "Stage Clip", "Stage Cam", "Live Performance", "Choreography Demo"):
            with self.subTest(name=name):
                self.assertFalse(mv_filter.is_blocked_title(f"Artist '{name}' Official MV"))

    def test_promotion_markers_outside_song_titles_are_blocked(self):
        for marker in ("MV Commentary", "MV 코멘터리", "MV 리액션", "MV 응원법", "MV Fanchant",
                       "Release Countdown", "Countdown Timer", "Poster Shooting", "MD&poster",
                       "LIVE in Tokyo Behind"):
            with self.subTest(marker=marker):
                self.assertTrue(mv_filter.is_blocked_title(f"Artist 'Song' Official MV {marker}"))

    def test_merge_versions_loads_shared_flags_before_finding_clusters(self):
        label = "UCaO6TYtlC8U5ttz62hTrZgg"
        add_channel(self.conn, label)
        with mock.patch.object(db, "get_connection", return_value=self.conn), \
             mock.patch.object(merge_versions, "find_clusters", return_value=[]) as find, \
             mock.patch.object(merge_versions, "_write_backup", return_value=Path("backup.db")):
            def check_flags(conn, genre=None):
                self.assertEqual(conn.execute("SELECT is_shared FROM channels WHERE channel_id = ?", (label,)).fetchone()[0], 1)
                return []
            find.side_effect = check_flags
            self.assertTrue(merge_versions.merge_versions(assume_yes=True))
        self.assertEqual(self.conn.execute("SELECT is_shared FROM channels WHERE channel_id = ?", (label,)).fetchone()[0], 1)

    def test_cleanup_backs_up_before_refreshing_flags(self):
        hygiene = importlib.import_module("registry.db_hygiene")
        label = "UCaO6TYtlC8U5ttz62hTrZgg"
        artist = "UCowiwt93gqGlNG4k5VDxO-w"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "registry.db"
            with mock.patch.object(db, "LOCAL_WORKING_DB_PATH", path):
                conn = db.get_connection()
                add_channel(conn, label)
                add_channel(conn, artist)
                conn.execute("UPDATE channels SET is_shared = 1 WHERE channel_id = ?", (artist,))
                conn.commit()
                hygiene.clean_db(assume_yes=True)
                self.assertEqual(dict(conn.execute("SELECT channel_id, is_shared FROM channels")),
                                 {label: 1, artist: 0})
                conn.close()
            with sqlite3.connect(next(path.parent.glob("*.pre-clean-db.db"))) as backup:
                self.assertEqual(dict(backup.execute("SELECT channel_id, is_shared FROM channels")),
                                 {label: 0, artist: 1})
            backup.close()

    def test_gemini_configuration(self):
        self.assertEqual(gemini_client.MODEL, "gemini-3.8-flash")
        self.assertEqual(gemini_client.CHUNK_SIZE, 140)
        self.assertEqual(title_cleaner._THINKING_LEVEL, "medium")
        self.assertEqual(song_grouping._GROUP_MODEL, "gemini-helium")
        self.assertEqual(song_grouping._GROUP_THINKING_LEVEL, "low")
        for module in (gemini_client, title_cleaner, song_grouping):
            tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
            self.assertFalse(any(isinstance(node, ast.Constant) and node.value == "minimal"
                                 for node in ast.walk(tree)), module.__name__)
    def test_chunks_link_across_calls_and_keep_rejected_and_failed_uploads_out(self):
        videos = [{"video_id": str(i), "title": title} for i, title in enumerate(
            ("First", "Alternate title", "Unrelated upload", "Retry")
        )]

        def classify(prompt, *, model, response_schema, thinking_level):
            self.assertEqual(model, "gemini-helium")
            self.assertEqual(thinking_level, "low")
            self.assertEqual(response_schema["required"], ["groups", "rejected"])
            if "1. First" in prompt:
                return '{"groups":[{"existing_id":null,"members":[1]}],"rejected":[]}'
            if "1. Alternate title" in prompt:
                song = self.conn.execute("SELECT song_id FROM songs").fetchone()
                self.assertIn(f"{song[0]}: First", prompt)
                return json.dumps({"groups": [{"existing_id": song[0], "members": [1, 2]}],
                                   "rejected": [2, 2]})
            return None

        rejected = set()
        with mock.patch.object(song_grouping, "chunked", return_value=[videos[:1], videos[1:3], videos[3:]]), \
             mock.patch.object(song_grouping, "call_gemini", side_effect=classify):
            result = song_grouping.group_channel_videos(self.conn, "solo", [], videos, rejected_out=rejected)
        self.assertEqual(set(result), {"0", "1"})
        self.assertEqual(result["0"], result["1"])
        self.assertEqual(rejected, {"2"})

    def test_ai_regroup_moves_rejected_upload(self):
        add_video(self.conn, "reject", "solo", "Unrelated upload")
        add_snapshot(self.conn, "reject", "2026-05-01", 5)
        with mock.patch.object(db, "get_connection", return_value=self.conn), \
             mock.patch.object(song_grouping, "call_gemini", return_value='{"groups":[],"rejected":[1]}'), \
             mock.patch.object(regroup.grouping_audit, "run_regroup_handoff") as handoff:
            self.assertTrue(regroup.regroup_all(use_ai=True))
        handoff.assert_not_called()
        self.assertEqual(self.conn.execute("SELECT video_id FROM rejected_videos").fetchone()[0], "reject")
        for table in ("videos", "view_snapshots", "songs"):
            self.assertIsNone(self.conn.execute(f"SELECT 1 FROM {table}").fetchone())

    def test_sync_defaults_to_pulled_registry_genres(self):
        with mock.patch("sys.argv", ["run.py", "sync"]), \
             mock.patch.object(run.config, "load_env"), \
             mock.patch.object(db, "pull_to_local"), mock.patch.object(db, "push_from_local"), \
             mock.patch.object(db, "get_connection", return_value=self.conn), \
             mock.patch.object(discovery, "sync_channels", return_value={}) as discover, \
             mock.patch.object(catalog, "sync_videos", return_value=0), \
             mock.patch(
                 "registry.art_tracks.sync_art_tracks",
                 return_value={"channels_checked": 0, "discovered": 0, "added": 0, "unmatched": 0, "rejected": 0},
             ), \
             mock.patch("registry.snapshot.take_snapshot", return_value=0), \
             mock.patch("registry.grouping_audit.snapshot_before_sync"), \
             mock.patch("registry.grouping_audit.audit_after_sync"):
            run.main()
        discover.assert_called_once_with(["kpop"])

    def test_cleanup_backs_up_and_preserves_new_or_decoupled_uploads(self):
        hygiene = importlib.import_module("registry.db_hygiene")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "registry.db"
            with mock.patch.object(db, "LOCAL_WORKING_DB_PATH", path), \
                 mock.patch("builtins.input") as prompt:
                conn = db.get_connection()
                self.addCleanup(conn.close)
                add_channel(conn, "c")
                title = unicodedata.normalize("NFD", "한글")
                conn.execute("INSERT INTO songs VALUES (1, 'c', ?, 'today')", (title,))
                add_video(conn, "grouped", "c", title, song_id=1)
                add_video(conn, "new", "c", f"{title} Official MV")
                add_video(conn, "old", "c")
                add_snapshot(conn, "old", "2026-08-04", 10)
                add_snapshot(conn, "grouped", "2026-11-29", 11)
                add_snapshot(conn, "new", "2026-11-29", 12)
                conn.execute(
                    "INSERT INTO rejected_videos (video_id, channel_id, title, checked_at) "
                    "VALUES ('grouped', 'c', 'Overlap', 'today')"
                )
                conn.commit()
                hygiene.clean_db(assume_yes=True)
                self.assertEqual(conn.execute("SELECT title FROM videos WHERE video_id='grouped'").fetchone()[0], "한글")
                self.assertEqual(conn.execute("SELECT canonical_title FROM songs").fetchone()[0], "한글")
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0], 3)
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM rejected_videos").fetchone()[0], 0)
                backups = list(path.parent.glob("*.pre-clean-db.db"))
                self.assertEqual(len(backups), 1)
                with sqlite3.connect(backups[0]) as backup:
                    self.assertEqual(backup.execute("SELECT canonical_title FROM songs").fetchone()[0], title)
                backup.close()
                conn.execute("DELETE FROM view_snapshots WHERE video_id = 'new'")
                conn.commit()
                hygiene.clean_db(assume_yes=True)
                self.assertEqual({r[0] for r in conn.execute("SELECT video_id FROM videos")}, {"grouped", "new"})
                self.assertEqual(conn.execute("SELECT video_id FROM rejected_videos").fetchone()[0], "old")
                before = path.read_bytes()
                hygiene.clean_db(assume_yes=True)
                self.assertEqual(path.read_bytes(), before)
                self.assertEqual(len(list(path.parent.glob("*.pre-clean-db.db"))), 2)
                prompt.assert_not_called()
                conn.close()

    def test_styled_unicode_titles_normalize_in_hygiene_grouping_and_artist_matching(self):
        hygiene = importlib.import_module("registry.db_hygiene")
        add_channel(self.conn, "jayb", display_name="𝗝𝗔𝗬 𝗕")
        styled_pattern = song_grouping.artist_pattern("𝗝𝗔𝗬 𝗕")
        self.assertIsNotNone(styled_pattern.search("JAY B - Archive 1: [Road Runner] 'CLOUD NINE' MV"))
        self.assertTrue(song_grouping.artist_mentioned("𝗝𝗔𝗬 𝗕", "JAY B(제이비) 'CLOUD NINE' MV"))

        direct_index = song_grouping.build_artist_index(
            song_grouping.ArtistPatterns(
                [("𝗝𝗔𝗬 𝗕", styled_pattern), ("𝗔𝗹𝗶𝗮𝘀", song_grouping.artist_pattern("𝗔𝗹𝗶𝗮𝘀", ("𝗝𝗕",)))],
                aliases=("𝗔𝗹𝗶𝗮𝘀",),
                match_terms={"𝗔𝗹𝗶𝗮𝘀": ("𝗝𝗕",)},
            )
        )
        styled_title = "𝗝𝗔𝗬 𝗕 - 𝗔𝗿𝗰𝗵𝗶𝘃𝗲 𝟭: [𝗥𝗼𝗮𝗱 𝗥𝘂𝗻𝗻𝗲𝗿] 'CLOUD NINE' MV"
        plain_title = "JAY B - Archive 1: [Road Runner] 'CLOUD NINE' Official MV"
        self.assertEqual(direct_index.match(styled_title), "𝗝𝗔𝗬 𝗕")
        self.assertEqual(direct_index.match(plain_title), "𝗝𝗔𝗬 𝗕")
        self.assertEqual(direct_index.match("JB 'CLOUD NINE' Live Clip"), "𝗔𝗹𝗶𝗮𝘀")

        with mock.patch.object(discovery, "artist_aliases", return_value=[("𝗝𝗕", "𝗝𝗔𝗬 𝗕", ("𝗝𝗕",))]):
            patterns, homes = catalog._confirmed_artists(self.conn)
        index = song_grouping.build_artist_index(patterns["kpop"])
        self.assertEqual(index.match(styled_title), "JAY B")
        self.assertEqual(index.match(plain_title), "JAY B")
        self.assertEqual(index.match_performer(styled_title), "JAY B")
        self.assertEqual(index.match("JB 'CLOUD NINE' Live Clip"), "JB")
        self.assertEqual(homes["kpop"]["JAY B"], ["jayb"])
        self.assertEqual(homes["kpop"]["JB"], ["jayb"])

        self.assertEqual(
            song_grouping.normalize_title("HYOLYN (효린) ‘𝑴𝒚 𝑺𝒂𝒏𝒕𝒂’ Live Clip"),
            song_grouping.normalize_title("HYOLYN (효린) ‘My Santa’ Official MV"),
        )
        self.assertEqual(
            song_grouping.normalize_title("ｶﾞｰﾙｽﾞ Official MV"),
            song_grouping.normalize_title("ガールズ Official MV"),
        )

        # Styled and plain uploads resolve to one song_id through group_channel_videos.
        self.conn.execute("UPDATE channels SET is_shared = 1 WHERE channel_id = 'label'")
        existing_song_id = self.conn.execute(
            "INSERT INTO songs (channel_id, canonical_title, grouped_at) VALUES ('jayb', ?, 'today')",
            ("JAY B 'CLOUD NINE' Official MV",),
        ).lastrowid
        existing = [{
            "video_id": "cloud-plain",
            "title": "JAY B 'CLOUD NINE' Official MV",
            "song_id": existing_song_id,
            "song_channel_id": "jayb",
        }]
        song_map = song_grouping.group_channel_videos(
            self.conn,
            "label",
            existing,
            [
                {"video_id": "cloud-styled", "title": "𝗝𝗔𝗬 𝗕 '𝑪𝑳𝑶𝑼𝑫 𝑵𝑰𝑵𝑬' Live Clip"},
                {"video_id": "santa-styled", "title": "HYOLYN (효린) ‘𝑴𝒚 𝑺𝒂𝒏𝒕𝒂’ Live Clip"},
                {"video_id": "santa-plain", "title": "HYOLYN (효린) ‘My Santa’ Official MV"},
            ],
            artist_patterns=index,
            artist_home_channels=homes["kpop"],
            use_ai=False,
        )
        self.assertEqual(song_map["cloud-styled"], existing_song_id)
        self.assertEqual(song_map["santa-styled"], song_map["santa-plain"])

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "registry.db"
            with mock.patch.object(db, "LOCAL_WORKING_DB_PATH", path):
                conn = db.get_connection()
                self.addCleanup(conn.close)
                add_channel(conn, "hyolyn", display_name="HYOLYN")
                conn.execute(
                    "INSERT INTO songs VALUES (1, 'hyolyn', ?, 'today')",
                    ("HYOLYN (효린) ‘𝑴𝒚 𝑺𝒂𝒏𝒕𝒂’ Live Clip\u200b",),
                )
                add_video(conn, "santa", "hyolyn", "HYOLYN (효린) ‘𝑴𝒚 𝑺𝒂𝒏𝒕𝒂’ Live Clip\u200b", song_id=1)
                conn.execute(
                    "INSERT INTO songs VALUES (2, 'hyolyn', ?, 'today')",
                    ("Stray Kids 『“My Pace-Japanese ver.-”＆“Double Knot -Japanese ver.-”』Dance Practice Video",),
                )
                add_video(
                    conn,
                    "medley",
                    "hyolyn",
                    "Stray Kids 『“My Pace-Japanese ver.-”＆“Double Knot -Japanese ver.-”』Dance Practice Video",
                    song_id=2,
                )
                conn.commit()
                self.assertTrue(hygiene.clean_db(assume_yes=True))
                self.assertEqual(
                    conn.execute("SELECT title FROM videos WHERE video_id = 'santa'").fetchone()[0],
                    "HYOLYN (효린) ‘My Santa’ Live Clip",
                )
                self.assertEqual(
                    conn.execute("SELECT canonical_title FROM songs WHERE song_id = 1").fetchone()[0],
                    "HYOLYN (효린) ‘My Santa’ Live Clip",
                )
                self.assertIsNone(conn.execute("SELECT 1 FROM videos WHERE video_id = 'medley'").fetchone())
                self.assertIsNone(conn.execute("SELECT 1 FROM songs WHERE song_id = 2").fetchone())
                self.assertEqual(
                    conn.execute("SELECT video_id FROM rejected_videos WHERE video_id = 'medley'").fetchone()[0],
                    "medley",
                )
                self.assertFalse(hygiene.clean_db(assume_yes=True))
                conn.close()
