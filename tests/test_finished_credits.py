import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from . import context

from shared import config, gemini_client, title_cleaner, youtube_upload


def _write_registry_db(path: Path, channels: list[tuple[str, str, str, int]]) -> Path:
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            "CREATE TABLE channels (channel_id TEXT PRIMARY KEY, genre TEXT NOT NULL, "
            "display_name TEXT NOT NULL, source TEXT NOT NULL, is_shared INTEGER NOT NULL DEFAULT 0)"
        )
        conn.executemany(
            "INSERT INTO channels (channel_id, genre, display_name, source, is_shared) VALUES (?, 'kpop', ?, ?, ?)",
            channels,
        )
        conn.commit()
    finally:
        conn.close()
    return path


def _row(rank, title, artist, **extra):
    return {"rank": str(rank), "title": title, "artist": artist, "url": f"https://youtu.be/vid{rank:08d}",
            "title_cleaned": "true", **extra}


class NonPerformerUploadersTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.channels_dir = self.tmp / "channels"
        self.channels_dir.mkdir()
        (self.channels_dir / "kpop_manual.yaml").write_text(
            "- channel_id: UC_label\n  display_name: Label Hub\n  shared: true\n"
            "- channel_id: UC_solo\n  display_name: Solo Star\n",
            encoding="utf-8",
        )
        (self.channels_dir / "kpop_performance_sources.yaml").write_text(
            "channels:\n  - channel_id: UC_show\n    display_name: Late Night Show\n    category: tv\n",
            encoding="utf-8",
        )
        (self.channels_dir / "kpop_manual_videos.yaml").write_text(
            "- video_id: aaaaaaaaaaa\n  channel_id: UC_game\n  channel_display_name: Game Studio\n"
            "  display_name: Pixel Band - Anthem (Official Music Video)\n  non_performer: true\n"
            "- video_id: bbbbbbbbbbb\n  channel_id: UC_guest\n  channel_display_name: Guest Singer\n"
            "  display_name: Idol - Duet (feat. Guest Singer)\n  artist: Idol\n"
            "- video_id: ccccccccccc\n  channel_id: UC_vevo\n  channel_display_name: PartnerVEVO\n"
            "  display_name: Partner, Idol - Song (Official Video)\n  artist: Idol\n  non_performer: true\n"
            "- video_id: ddddddddddd\n  channel_id: UC_unlabeled\n  channel_display_name: Mystery Channel\n"
            "- video_id: eeeeeeeeeee\n  channel_id: UC_free\n  channel_display_name: Free Text Host\n"
            "  display_name: Bad Decisions (Idol & Free Text Host)\n  artist: Idol\n"
            "- video_id: fffffffffff\n  channel_id: UC_accent\n  channel_display_name: ROSÉ\n"
            "  display_name: ROSE & Bruno Mars - APT.\n  artist: Rosé\n"
            "- video_id: ggggggggggg\n  channel_id: UC_blank\n  channel_display_name: Blank Credit Host\n"
            "  display_name: Blank Credit Host - Song\n  artist: \"\"\n",
            encoding="utf-8",
        )
        self.db_path = _write_registry_db(self.tmp / "registry.db", [
            ("UC_broadcast", "Broadcast Hub", "manual", 1),
            ("UC_untyped", "Untyped Label Co", "wikidata", 0),
            ("UC_solo", "Solo Star", "manual", 0),
        ])
        self.enterContext(mock.patch.object(config, "CHANNELS_DIR", self.channels_dir))

    def test_every_registry_source_names_its_non_performer_channels(self):
        with mock.patch.object(config, "LOCAL_WORKING_DB_PATH", self.db_path):
            labels = set(title_cleaner.non_performer_uploaders())
        for name in ("label hub", "late night show", "game studio", "partnervevo", "broadcast hub"):
            with self.subTest(name=name):
                self.assertIn(name, labels)
        for name in ("solo star", "guest singer", "untyped label co", "mystery channel", "pixel band",
                     "free text host", "rose", "blank credit host"):
            with self.subTest(performer=name):
                self.assertNotIn(name, labels)

    def test_yaml_sources_still_load_without_a_registry_db(self):
        with mock.patch.object(config, "LOCAL_WORKING_DB_PATH", self.tmp / "missing.db"):
            labels = set(title_cleaner.non_performer_uploaders())
        self.assertTrue({"label hub", "late night show", "game studio", "partnervevo"} <= labels)
        self.assertNotIn("broadcast hub", labels)

    def test_collaborators_on_their_own_channels_stay_performers(self):
        with mock.patch.object(config, "LOCAL_WORKING_DB_PATH", self.tmp / "missing.db"):
            for artist in ("Guest Singer", "Idol & Guest Singer", "Free Text Host", "ROSÉ", "Rosé & Bruno Mars",
                           "Blank Credit Host"):
                with self.subTest(artist=artist):
                    self.assertEqual(title_cleaner.find_credit_issues([_row(1, "Song", artist)]), [])
            self.assertEqual(len(title_cleaner.find_credit_issues([_row(1, "Anthem", "Game Studio")])), 1)

    def test_db_change_refreshes_the_set(self):
        with mock.patch.object(config, "LOCAL_WORKING_DB_PATH", self.db_path):
            self.assertFalse(title_cleaner.has_uncleaned_metadata("Song", "New Distributor"))
            conn = sqlite3.connect(self.db_path)
            conn.execute("INSERT INTO channels VALUES ('UC_new', 'kpop', 'New Distributor', 'manual', 1)")
            conn.commit()
            conn.close()
            self.assertTrue(title_cleaner.has_uncleaned_metadata("Song", "New Distributor"))


class FindCreditIssuesTest(unittest.TestCase):
    """Checks the repo registry with no registry DB, as an offline render sees it."""

    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(mock.patch.object(config, "LOCAL_WORKING_DB_PATH", Path(tmp) / "missing.db"))

    def test_known_good_performer_credits_pass(self):
        rows = [
            _row(1, "POP/STARS", "K/DA"),
            _row(2, "TRAP (feat. Kyuhyun, Taemin)", "Henry"),
            _row(3, "U R Man", "SS501"),
            _row(4, "Airplane", "Turtles"),
            _row(5, "Waiting", "Younha"),
            _row(6, "Golden", "HUNTR/X"),
            _row(7, "APT.", "ROSÉ & Bruno Mars"),
            _row(8, "One Of The Girls", "The Weeknd, JENNIE & Lily-Rose Depp"),
            _row(9, "Neol (널)", "Lee So-ra (이소라)"),
            _row(10, "Hope from KWANGYA", "SMTOWN", act="SMTOWN"),
        ]
        self.assertEqual(title_cleaner.find_credit_issues(rows), [])

    def test_source_names_match_whole_credited_names_only(self):
        rows = [
            _row(1, "Hello", "True Colors"),
            _row(2, "Song", "Oscars Night Band"),
            _row(3, "Song", "Fifa Rangers"),
            _row(4, "Song", "League of Legends Tribute Choir"),
        ]
        self.assertEqual(title_cleaner.find_credit_issues(rows), [])
        for artist in ("COLORS", "1theK (원더케이)", "HYBE LABELS and BIGHIT MUSIC", "Idol & FIFA",
                       "The Late Show with Stephen Colbert", "Sony Pictures Animation, Idol"):
            with self.subTest(artist=artist):
                issues = title_cleaner.find_credit_issues([_row(1, "Song", artist)])
                self.assertEqual(len(issues), 1)
                self.assertIn("not the performer", issues[0])

    def test_registered_act_on_its_own_label_channel_passes(self):
        rows = [
            _row(1, "Hope from KWANGYA", "SMTOWN", _raw_title="SMTOWN - Hope from KWANGYA"),
            _row(2, "Dear My Family", "SMTOWN", _raw_title="[STATION] SMTOWN 'Dear My Family' MV"),
            _row(3, "Hope from KWANGYA", "SMTOWN"),
            _row(4, "Sound of Your Heart", "SMTOWN & Steve Barakatt",
                 _raw_title="[STATION] SMTOWN X Steve Barakatt '너의 목소리 (Sound of Your Heart)' MV"),
            _row(5, "BOOM BOOM", "SMTOWN", _raw_title="SMTOWN_BOOM BOOM(SUNG BY TVXQ!, Super Junior, SHINee)_MUSIC VIDEO"),
        ]
        self.assertEqual(title_cleaner.find_credit_issues(rows), [])

    def test_registered_act_from_the_uploader_alone_is_rejected(self):
        rows = [
            _row(1, "TRAP (Feat. Kyuhyun & Taemin)", "SMTOWN",
                 _raw_title="HENRY 헨리 'TRAP (Feat. Kyuhyun & Taemin)' MV"),
            _row(2, "HENRY 헨리 'TRAP (Feat. Kyuhyun & Taemin)' MV", "SMTOWN", title_cleaned="false"),
            _row(3, "TVXQ! Intro", "SMTOWN", _raw_title="SMTOWN LIVE in TOKYO SPECIAL EDITION_TVXQ!_INTRO Clip"),
            _row(4, "Keep Your Head Down", "SMTOWN",
                 _raw_title="TVXQ! 동방신기 '왜 (Keep Your Head Down)' SMTOWN LIVE in NEW YORK"),
        ]
        issues = title_cleaner.find_credit_issues(rows)
        self.assertEqual(len(issues), 4)
        for issue in issues:
            self.assertIn("SMTOWN", issue)
            self.assertIn("not the performer", issue)

    def test_cleanup_keeps_a_registered_act_only_when_the_raw_title_leads_with_it(self):
        songs = [
            {"title": "SMTOWN - Hope from KWANGYA", "artist": "SMTOWN"},
            {"title": "HENRY 헨리 'TRAP (Feat. Kyuhyun & Taemin)' MV", "artist": "SMTOWN"},
        ]
        response = json.dumps([
            {"title": "Hope from KWANGYA", "artist": "SMTOWN"},
            {"title": "TRAP (Feat. Kyuhyun & Taemin)", "artist": "SMTOWN"},
        ])
        with mock.patch.object(gemini_client, "is_available", return_value=True), \
             mock.patch.object(title_cleaner, "call_gemini", return_value=response):
            title_cleaner.clean_titles(songs)

        self.assertEqual((songs[0]["title"], songs[0]["title_cleaned"]), ("Hope from KWANGYA", "true"))
        self.assertEqual(songs[1]["title"], "HENRY 헨리 'TRAP (Feat. Kyuhyun & Taemin)' MV")
        self.assertNotEqual(songs[1].get("title_cleaned"), "true")
        issues = title_cleaner.find_credit_issues(songs)
        self.assertEqual(len(issues), 1)
        self.assertIn("SMTOWN - HENRY", issues[0])

    def test_blank_title_or_artist_is_rejected_on_song_rows(self):
        issues = title_cleaner.find_credit_issues([
            _row(1, "POP/STARS", ""),
            _row(2, "", "K/DA"),
            _row(3, "  ", "  "),
        ])
        self.assertEqual(len(issues), 3)
        self.assertIn("rank 1: (no artist) - POP/STARS", issues[0])
        self.assertIn("artist is blank", issues[0])
        self.assertIn("rank 2: K/DA - (no title)", issues[1])
        self.assertIn("title is blank", issues[1])
        self.assertIn("title is blank, artist is blank", issues[2])
        self.assertEqual(title_cleaner.find_credit_issues([_row(1, "", "", act="BTS")]), [])

    def test_uncleaned_flag_alone_does_not_reject_a_finished_credit(self):
        rows = [_row(1, "Blueming", "IU", title_cleaned="false"), {"rank": "2", "title": "LOVE DIVE", "artist": "IVE"}]
        self.assertEqual(title_cleaner.find_credit_issues(rows), [])

    def test_each_non_performer_uploader_is_rejected_even_when_marked_cleaned(self):
        leaks = (
            ("Airplane", "SUPER SOUND Bugs!"),
            ("U R Man", "DSPmedia"),
            ("TRAP (Feat. Kyuhyun & Taemin)", "SMTOWN"),
            ("POP/STARS", "League of Legends"),
            ("Dreamers", "FIFA"),
            ("Kiss and Make Up", "avex"),
            ("One Of The Girls", "TheWeekndVEVO"),
            ("SG", "DJSnakeVEVO"),
            ("Seven", "THE FIRST TAKE"),
            ("Golden", "Sony Pictures Animation"),
        )
        for rank, (title, artist) in enumerate(leaks, start=1):
            with self.subTest(artist=artist):
                row = _row(rank, title, artist)
                if artist == "SMTOWN":
                    row["_raw_title"] = "HENRY 헨리 'TRAP (Feat. Kyuhyun & Taemin)' MV"
                issues = title_cleaner.find_credit_issues([row])
                self.assertEqual(len(issues), 1)
                self.assertIn(f"rank {rank}: {artist} - {title}", issues[0])
                self.assertIn("artist is a label or source channel, not the performer", issues[0])

    def test_raw_tags_and_missing_latin_names_are_rejected(self):
        issues = title_cleaner.find_credit_issues([
            _row(1, "Shut Down M/V", "Blackpink"),
            _row(2, "널", "Lee So-ra (이소라)"),
            _row(3, "Waiting", "엔하이픈"),
            _row(4, "Golden", "HUNTR/X - Golden (pinned video only)"),
        ])
        self.assertEqual(len(issues), 4)
        self.assertIn("raw video tags in the title", issues[0])
        self.assertIn("title has no Latin name", issues[1])
        self.assertIn("artist has no Latin name", issues[2])
        self.assertIn("not the performer", issues[3])

    def test_require_finished_credits_names_every_bad_row(self):
        with self.assertRaisesRegex(ValueError, r"chart\.csv has 2 song\(s\) without a finished credit") as raised:
            title_cleaner.require_finished_credits(
                [_row(1, "POP/STARS", "League of Legends"), _row(2, "TRAP", "Henry"), _row(3, "U R Man", "DSPmedia")],
                source="chart.csv",
            )
        message = str(raised.exception)
        self.assertIn("rank 1: League of Legends - POP/STARS", message)
        self.assertIn("rank 3: DSPmedia - U R Man", message)
        self.assertNotIn("Henry", message)


class UploadCreditGateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.object(config, "LOCAL_WORKING_DB_PATH", self.tmp / "missing.db"))

    def _write(self, rows):
        csv_path = self.tmp / "chart.csv"
        csv_path.write_text(
            "rank,title,artist,url,title_cleaned\n"
            + "".join(f"{rank},{title},{artist},https://youtu.be/vid{rank:08d},true\n" for rank, title, artist in rows),
            encoding="utf-8",
        )
        return csv_path

    def test_chapters_list_verified_performers(self):
        csv_path = self._write([(1, "POP/STARS", "K/DA"), (2, "TRAP", "Henry"), (3, "U R Man", "SS501")])
        lines = youtube_upload.build_tracklist_lines(csv_path, ranked=True, clip_duration=15.0, overlap=0.6)
        self.assertEqual([line for line, _ in lines], [
            "0:00 3. SS501 - U R Man", "0:14 2. Henry - TRAP", "0:28 1. K/DA - POP/STARS",
        ])

    def test_chapters_keep_a_registered_act_that_cleanup_accepted(self):
        csv_path = self._write([(1, "Hope from KWANGYA", "SMTOWN"), (2, "Hello", "True Colors")])
        lines = youtube_upload.build_tracklist_lines(csv_path, ranked=True, clip_duration=15.0, overlap=0.6)
        self.assertEqual([line for line, _ in lines], [
            "0:00 2. True Colors - Hello", "0:14 1. SMTOWN - Hope from KWANGYA",
        ])

    def test_upload_stops_before_chapters_name_a_source_channel(self):
        csv_path = self._write([(1, "POP/STARS", "League of Legends"), (2, "TRAP", "Henry")])
        with self.assertRaisesRegex(ValueError, r"1 song\(s\) without a finished credit:\n  rank 1: League of Legends"):
            youtube_upload.build_tracklist_lines(csv_path, ranked=True, clip_duration=15.0, overlap=0.6)
        with self.assertRaisesRegex(ValueError, "without a finished credit"):
            youtube_upload.build_video_body(title="Chart", tracklist_csv=csv_path)


    def test_upload_stops_before_chapters_show_a_bare_mv_tag(self):
        csv_path = self.tmp / "chart.csv"
        csv_path.write_text(
            "rank,title,artist,url,title_cleaned\n"
            "1,SG WANNA BE (SG워너비) - 라라라 (Ver.2) MV,SG WANNA BE,https://youtu.be/hPoRgIzXm5o,true\n"
            "2,TRAP,Henry,https://youtu.be/vid00000002,true\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, r"1 song\(s\) without a finished credit:\n  rank 1: SG WANNA BE") as raised:
            youtube_upload.build_tracklist_lines(csv_path, ranked=True, clip_duration=15.0, overlap=0.6)
        self.assertIn("raw video tags in the title", str(raised.exception))
        self.assertNotIn("Henry", str(raised.exception))
        with self.assertRaisesRegex(ValueError, r"without a finished credit:\n  rank 1: SG WANNA BE") as raised:
            youtube_upload.build_video_body(title="Chart", tracklist_csv=csv_path)
        self.assertIn("raw video tags in the title", str(raised.exception))
        self.assertNotIn("Henry", str(raised.exception))

if __name__ == "__main__":
    unittest.main()
