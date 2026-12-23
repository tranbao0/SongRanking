"""
Verifies that run.py prints the push reminder after local registry commands
only when the local working copy changed, and prints the audit publishing
notice only when the audit agent runs to completion.
"""

import io
import tempfile
import unittest
import unicodedata
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from .context import add_channel, add_video

import run
from registry import db, discovery, grouping_audit, song_grouping

PUSH_REMINDER = (
    "Local working copy updated - not pushed. Review the result, then "
    "`python run.py push` when you're ready to publish it to the data repo."
)
AUDIT_PUSH_REMINDER = (
    "Audit ran on the local working copy and nothing was pushed; "
    "run `python run.py push` to publish its changes if it made any."
)


class PushReminderTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.db_path = self.folder / ".registry_working.db"
        self.enterContext(mock.patch.object(db, "LOCAL_WORKING_DB_PATH", self.db_path))
        self.enterContext(mock.patch.object(discovery, "CHANNELS_DIR", self.folder))
        self.enterContext(mock.patch.object(run.config, "load_env"))
        self.enterContext(mock.patch.object(run.config, "configure_console"))
        self.enterContext(mock.patch.object(grouping_audit, "run_regroup_handoff", return_value=False))
        self.enterContext(mock.patch.object(grouping_audit, "STATE_FILE", self.folder / "state.json"))

    def _run_cli(self, *args: str) -> str:
        with mock.patch("sys.argv", ["run.py", *args]), redirect_stdout(io.StringIO()) as out:
            run.main()
        return out.getvalue()

    def _seed_grouped_song(self):
        with closing(db.get_connection()) as conn:
            add_channel(conn, "UC_a", "kpop", "Artist A")
            conn.execute(
                "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
                "VALUES (1, 'UC_a', 'Dynamite', '2026-01-01')"
            )
            add_video(conn, "v1", "UC_a", title="Dynamite (Official MV)", song_id=1)
            conn.commit()

    def _seed_version_pair(self):
        with closing(db.get_connection()) as conn:
            add_channel(conn, "UC_a", "kpop", "Artist A")
            conn.execute(
                "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) VALUES "
                "(1, 'UC_a', 'Dynamite', '2026-01-01'), "
                "(2, 'UC_a', 'Dynamite (Remix)', '2026-01-01')"
            )
            add_video(conn, "v1", "UC_a", title="Dynamite (Official MV)", song_id=1)
            add_video(conn, "v2", "UC_a", title="Dynamite (Remix)", song_id=2)
            conn.commit()

    def _seed_cleanable_title(self):
        with closing(db.get_connection()) as conn:
            add_channel(conn, "UC_a", "kpop", "Artist A")
            title = unicodedata.normalize("NFD", "한글")
            conn.execute(
                "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
                "VALUES (1, 'UC_a', ?, '2026-01-01')",
                (title,),
            )
            add_video(conn, "v1", "UC_a", title=title, song_id=1)
            conn.commit()

    def test_decouple_prints_reminder_after_change(self):
        self._seed_grouped_song()
        output = self._run_cli("decouple", "--yes")
        self.assertIn(PUSH_REMINDER, output)

    def test_decouple_omits_reminder_when_cancelled(self):
        self._seed_grouped_song()
        with mock.patch("builtins.input", return_value="no"):
            output = self._run_cli("decouple")
        self.assertIn("Cancelled - nothing was changed.", output)
        self.assertNotIn(PUSH_REMINDER, output)

    def test_decouple_omits_reminder_when_nothing_to_change(self):
        with closing(db.get_connection()) as conn:
            add_channel(conn, "UC_a", "kpop", "Artist A")
            conn.commit()
        output = self._run_cli("decouple")
        self.assertNotIn(PUSH_REMINDER, output)

    def test_regroup_prints_reminder_after_grouping_videos(self):
        with closing(db.get_connection()) as conn:
            add_channel(conn, "UC_a", "kpop", "Artist A")
            add_video(conn, "v1", "UC_a", title="Supernova (Official MV)")
            conn.commit()
        output = self._run_cli("regroup")
        self.assertIn(PUSH_REMINDER, output)

    def test_regroup_prints_reminder_when_ai_only_rejects_uploads(self):
        with closing(db.get_connection()) as conn:
            add_channel(conn, "UC_a", "kpop", "Artist A")
            add_video(conn, "v1", "UC_a", title="Unrelated Upload")
            conn.commit()
        with mock.patch.object(song_grouping, "call_gemini", return_value='{"groups":[],"rejected":[1]}'):
            output = self._run_cli("regroup", "--ai")
        self.assertIn(PUSH_REMINDER, output)

    def test_regroup_prints_reminder_when_only_shared_flags_change(self):
        with closing(db.get_connection()) as conn:
            add_channel(conn, "UC_label", "kpop", "Label")
            conn.commit()
        (self.folder / "kpop_manual.yaml").write_text(
            "- channel_id: UC_label\n  shared: true\n", encoding="utf-8",
        )
        output = self._run_cli("regroup")
        self.assertIn(PUSH_REMINDER, output)

    def test_regroup_omits_reminder_when_nothing_to_change(self):
        with closing(db.get_connection()) as conn:
            add_channel(conn, "UC_a", "kpop", "Artist A")
            conn.commit()
        output = self._run_cli("regroup")
        self.assertNotIn(PUSH_REMINDER, output)

    def test_regroup_omits_reminder_when_ai_leaves_uploads_unassigned(self):
        with closing(db.get_connection()) as conn:
            add_channel(conn, "UC_a", "kpop", "Artist A")
            add_video(conn, "v1", "UC_a", title="Unique Song")
            conn.commit()
        with mock.patch.object(song_grouping, "call_gemini", return_value=None):
            output = self._run_cli("regroup", "--ai")
        self.assertNotIn(PUSH_REMINDER, output)

    def test_merge_versions_prints_reminder_after_change(self):
        self._seed_version_pair()
        output = self._run_cli("merge-versions", "--yes")
        self.assertIn(PUSH_REMINDER, output)

    def test_merge_versions_prints_reminder_when_only_shared_flags_change(self):
        with closing(db.get_connection()) as conn:
            add_channel(conn, "UC_label", "kpop", "Label")
            conn.commit()
        (self.folder / "kpop_manual.yaml").write_text(
            "- channel_id: UC_label\n  shared: true\n", encoding="utf-8",
        )
        output = self._run_cli("merge-versions", "--yes")
        self.assertIn(PUSH_REMINDER, output)

    def test_merge_versions_omits_reminder_when_cancelled(self):
        self._seed_version_pair()
        with mock.patch("builtins.input", return_value="no"):
            output = self._run_cli("merge-versions")
        self.assertIn("Cancelled - nothing was changed.", output)
        self.assertNotIn(PUSH_REMINDER, output)

    def test_merge_versions_omits_reminder_when_nothing_to_change(self):
        self._seed_grouped_song()
        output = self._run_cli("merge-versions")
        self.assertNotIn(PUSH_REMINDER, output)

    def test_clean_db_prints_reminder_after_change(self):
        self._seed_cleanable_title()
        output = self._run_cli("clean-db", "--yes")
        self.assertIn(PUSH_REMINDER, output)

    def test_clean_db_omits_reminder_when_cancelled(self):
        self._seed_cleanable_title()
        with mock.patch("builtins.input", return_value="n"):
            output = self._run_cli("clean-db")
        self.assertNotIn(PUSH_REMINDER, output)

    def test_clean_db_omits_reminder_when_nothing_to_change(self):
        self._seed_grouped_song()
        output = self._run_cli("clean-db", "--yes")
        self.assertNotIn(PUSH_REMINDER, output)

    def test_clean_db_omits_reminder_when_local_registry_is_missing(self):
        output = self._run_cli("clean-db", "--yes")
        self.assertNotIn(PUSH_REMINDER, output)

    def test_audit_prints_publishing_notice_when_agent_completes(self):
        with mock.patch.object(grouping_audit, "_invoke_agent", return_value=True):
            output = self._run_cli("audit")
        self.assertIn(AUDIT_PUSH_REMINDER, output)
        self.assertNotIn(PUSH_REMINDER, output)

    def test_audit_omits_publishing_notice_when_agent_does_not_complete(self):
        with mock.patch.object(grouping_audit, "_invoke_agent", return_value=False):
            output = self._run_cli("audit")
        self.assertNotIn(AUDIT_PUSH_REMINDER, output)
        self.assertNotIn(PUSH_REMINDER, output)


class SyncCliFlagsTest(unittest.TestCase):
    def test_sync_wires_published_after_no_ai_art_tracks_and_skip_audit(self):
        with mock.patch("sys.argv", [
            "run.py", "sync", "--genre", "kpop",
            "--published-after", "2026-11-15", "--no-ai", "--skip-audit",
        ]), \
             mock.patch.object(run.config, "load_env"), \
             mock.patch.object(run.config, "configure_console"), \
             mock.patch.object(db, "pull_to_local"), \
             mock.patch.object(db, "push_from_local"), \
             mock.patch.object(discovery, "sync_channels", return_value={"kpop": 1}), \
             mock.patch("registry.catalog.sync_videos", return_value=2) as sync_videos, \
             mock.patch(
                 "registry.catalog.recheck_rejected_videos",
                 return_value={"channels_checked": 0, "rescued": 0},
             ) as recheck, \
             mock.patch(
                 "registry.art_tracks.sync_art_tracks",
                 return_value={"channels_checked": 1, "discovered": 2, "added": 1, "unmatched": 1, "rejected": 0},
             ) as sync_art, \
             mock.patch("registry.snapshot.take_snapshot", return_value=2), \
             mock.patch("registry.grouping_audit.snapshot_before_sync") as snap_audit, \
             mock.patch("registry.grouping_audit.audit_after_sync") as run_audit, \
             redirect_stdout(io.StringIO()) as out:
            run.main()

        sync_videos.assert_called_once_with(
            genres=["kpop"],
            published_after="2026-11-15",
            use_ai=False,
        )
        recheck.assert_called_once_with("kpop", stale_only=True)
        sync_art.assert_called_once_with("kpop", use_ai=False, max_releases=3)
        snap_audit.assert_not_called()
        run_audit.assert_not_called()
        self.assertIn("disabled via --no-ai", out.getvalue())

    def test_sync_skip_art_tracks_omits_art_track_sync(self):
        with mock.patch("sys.argv", [
            "run.py", "sync", "--genre", "kpop", "--skip-audit", "--skip-art-tracks",
        ]), \
             mock.patch.object(run.config, "load_env"), \
             mock.patch.object(run.config, "configure_console"), \
             mock.patch.object(db, "pull_to_local"), \
             mock.patch.object(db, "push_from_local"), \
             mock.patch.object(discovery, "sync_channels", return_value={"kpop": 1}), \
             mock.patch("registry.catalog.sync_videos", return_value=0), \
             mock.patch(
                 "registry.catalog.recheck_rejected_videos",
                 return_value={"channels_checked": 0, "rescued": 0},
             ), \
             mock.patch("registry.art_tracks.sync_art_tracks") as sync_art, \
             mock.patch("registry.snapshot.take_snapshot", return_value=0), \
             redirect_stdout(io.StringIO()):
            run.main()

        sync_art.assert_not_called()

    def _sync_calls(self, *args):
        with mock.patch("sys.argv", ["run.py", "sync", "--genre", "kpop", "--skip-audit", *args]), \
             mock.patch.object(db, "pull_to_local"), \
             mock.patch.object(db, "push_from_local"), \
             mock.patch.object(discovery, "sync_channels", return_value={"kpop": 1}), \
             mock.patch("registry.catalog.sync_videos", return_value=2) as sync_videos, \
             mock.patch(
                 "registry.catalog.recheck_rejected_videos",
                 return_value={"channels_checked": 0, "rescued": 0},
             ), \
             mock.patch(
                 "registry.art_tracks.sync_art_tracks",
                 return_value={"channels_checked": 0, "discovered": 0, "added": 0, "unmatched": 0, "rejected": 0},
             ), \
             mock.patch("registry.snapshot.take_snapshot", return_value=2), \
             redirect_stdout(io.StringIO()):
            run.main()
        return sync_videos.call_args_list

    def test_sync_complete_history_runs_a_catch_up_after_a_bounded_sync(self):
        calls = self._sync_calls("--published-after", "2026-12-01", "--complete-history", "--no-ai")
        self.assertEqual(calls, [
            mock.call(genres=["kpop"], published_after="2026-12-01", use_ai=False),
            mock.call(genres=["kpop"], history_only=True, use_ai=False),
        ])

    def test_sync_complete_history_adds_no_second_pass_without_a_cutoff(self):
        calls = self._sync_calls("--complete-history")
        self.assertEqual(calls, [mock.call(genres=["kpop"], published_after=None, use_ai=True)])

    def test_sync_rejects_malformed_published_after_before_pull(self):
        stderr = io.StringIO()
        with mock.patch("sys.argv", ["run.py", "sync", "--published-after", "2026/11/15"]), \
             mock.patch.object(run.config, "load_env"), \
             mock.patch.object(run.config, "configure_console"), \
             mock.patch.object(db, "pull_to_local") as pull, \
             redirect_stdout(io.StringIO()), \
             redirect_stderr(stderr), \
             self.assertRaises(SystemExit):
            run.main()

        pull.assert_not_called()
        error_lines = [line for line in stderr.getvalue().splitlines() if "error:" in line.lower()]
        self.assertTrue(error_lines)
        self.assertNotIn("unrecognized arguments", error_lines[-1])
        self.assertIn("YYYY-MM-DD", error_lines[-1])


if __name__ == "__main__":
    unittest.main()
