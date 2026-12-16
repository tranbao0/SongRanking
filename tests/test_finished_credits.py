import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from . import context

from shared import config, title_cleaner, youtube_upload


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
            "  display_name: Pixel Band - Anthem (Official Music Video)\n"
            "- video_id: bbbbbbbbbbb\n  channel_id: UC_guest\n  channel_display_name: Guest Singer\n"
            "  display_name: Guest Singer & Idol - Duet (Official Video)\n  artist: Idol\n"
            "- video_id: ccccccccccc\n  channel_id: UC_vevo\n  channel_display_name: PartnerVEVO\n"
            "  display_name: Partner, Idol - Song (Official Video)\n  artist: Idol\n"
            "- video_id: ddddddddddd\n  channel_id: UC_unlabeled\n  channel_display_name: Mystery Channel\n",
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
        for name in ("solo star", "guest singer", "untyped label co", "mystery channel", "pixel band"):
            with self.subTest(performer=name):
                self.assertNotIn(name, labels)

    def test_yaml_sources_still_load_without_a_registry_db(self):
        with mock.patch.object(config, "LOCAL_WORKING_DB_PATH", self.tmp / "missing.db"):
            labels = set(title_cleaner.non_performer_uploaders())
        self.assertTrue({"label hub", "late night show", "game studio", "partnervevo"} <= labels)
        self.assertNotIn("broadcast hub", labels)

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

    def test_uncleaned_flag_alone_does_not_reject_a_finished_credit(self):
        rows = [_row(1, "Blueming", "IU", title_cleaned="false"), {"rank": "2", "title": "LOVE DIVE", "artist": "IVE"}]
        self.assertEqual(title_cleaner.find_credit_issues(rows), [])

    def test_each_non_performer_uploader_is_rejected_even_when_marked_cleaned(self):
        leaks = (
            ("Airplane", "SUPER SOUND Bugs!"),
            ("U R Man", "DSPmedia"),
            ("TRAP", "SMTOWN"),
            ("POP/STARS", "League of Legends"),
            ("Dreamers", "FIFA"),
            ("Kiss and Make Up", "avex"),
            ("Seven", "THE FIRST TAKE"),
            ("Golden", "Sony Pictures Animation"),
        )
        for rank, (title, artist) in enumerate(leaks, start=1):
            with self.subTest(artist=artist):
                issues = title_cleaner.find_credit_issues([_row(rank, title, artist)])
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

    def test_upload_stops_before_chapters_name_a_source_channel(self):
        csv_path = self._write([(1, "POP/STARS", "League of Legends"), (2, "TRAP", "Henry")])
        with self.assertRaisesRegex(ValueError, r"1 song\(s\) without a finished credit:\n  rank 1: League of Legends"):
            youtube_upload.build_tracklist_lines(csv_path, ranked=True, clip_duration=15.0, overlap=0.6)
        with self.assertRaisesRegex(ValueError, "without a finished credit"):
            youtube_upload.build_video_body(title="Chart", tracklist_csv=csv_path)


if __name__ == "__main__":
    unittest.main()
