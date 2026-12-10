"""
Re-evaluation of cached rejected_videos against the current filter and
grouping rules: attach-only by default, deterministic, and stamped per
channel so a rules change re-opens every cached rejection exactly once.
The song-creating mode turns rejected MVs that now pass every rule into
new songs.
"""

import io
import unittest
from pathlib import Path
from contextlib import redirect_stdout
from unittest import mock

from .context import add_channel, add_video, make_db

from registry import catalog, db, discovery, song_grouping
from shared import metadata
from shared.dates import today_kst

_META_OK = {
    "views": 3_000_000,
    "duration": 210,
    "release_date": "2025.10.24",
    "tags": [],
    "description": "",
    "contains_synthetic_media": False,
}


def _url(video_id):
    return f"https://www.youtube.com/watch?v={video_id}"


class RecheckRejectedPassTest(unittest.TestCase):
    def setUp(self):
        self.conn = make_db(keep_open=True)
        self.addCleanup(self.conn.really_close)
        self.enterContext(mock.patch.object(db, "get_connection", return_value=self.conn))
        self.enterContext(mock.patch.object(discovery, "attach_only_channel_ids", return_value={"UC_kbs"}))
        self.enterContext(
            mock.patch.object(song_grouping, "call_gemini", side_effect=AssertionError("AI must not run"))
        )

        add_channel(self.conn, "UC_hwasa", "kpop", "HWASA", "wikidata")
        add_channel(self.conn, "UC_kbs", "kpop", "KBS Kpop", "manual")
        self.conn.execute(
            "UPDATE channels SET is_shared = 1, require_confirmed_artist = 1 WHERE channel_id = 'UC_kbs'"
        )
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (1, 'UC_hwasa', 'HWASA - ''Good Goodbye'' MV', '2026-01-01')"
        )
        add_video(self.conn, "gg_mv", "UC_hwasa", title="HWASA - 'Good Goodbye' MV", song_id=1)
        self.conn.executemany(
            "INSERT INTO rejected_videos (video_id, channel_id, title, checked_at, reason) "
            "VALUES (?, ?, ?, '2026-01-01T00:00:00', ?)",
            [
                ("kbs_stage", "UC_kbs", "HWASA - Good Goodbye [Music Bank] | KBS WORLD TV 251024", "grouping"),
                ("kbs_legacy", "UC_kbs", "HWASA - Good Goodbye [Music Bank] | KBS WORLD TV 251017", None),
                ("kbs_short", "UC_kbs", "HWASA - Good Goodbye [Music Bank] | KBS WORLD TV 251031", "metadata"),
                ("kbs_nosong", "UC_kbs", "HWASA - Maria [Music Bank] | KBS WORLD TV 200710", "grouping"),
                ("kbs_fancam", "UC_kbs", "[FanCam] HWASA - Good Goodbye | KBS WORLD TV 251024", "title"),
                ("hw_teaser", "UC_hwasa", "HWASA - 'Good Goodbye' Teaser", None),
            ],
        )
        self.conn.commit()
        self.fetched: list[str] = []

    def _fetch(self, urls, **kwargs):
        self.fetched.extend(urls)
        return {
            url: {**_META_OK, "duration": 30} if url == _url("kbs_short") else dict(_META_OK)
            for url in urls
        }

    def _state(self):
        return {
            table: [tuple(r) for r in self.conn.execute(f"SELECT * FROM {table} ORDER BY 1")]
            for table in ("channels", "songs", "videos", "rejected_videos", "view_snapshots")
        }

    def _run(self, **kwargs):
        with mock.patch.object(catalog, "batch_fetch_metadata", side_effect=self._fetch), \
             redirect_stdout(io.StringIO()):
            return catalog.recheck_rejected_videos("kpop", **kwargs)

    def test_dry_run_reports_outcomes_and_writes_nothing(self):
        before = self._state()
        summary = self._run(dry_run=True)

        self.assertEqual(self._state(), before)
        self.assertEqual(summary["rescued"], 2)
        self.assertEqual(
            {item["video_id"] for item in summary["attached"]}, {"kbs_stage", "kbs_legacy"}
        )
        self.assertTrue(all(item["song_id"] == 1 for item in summary["attached"]))
        self.assertEqual(summary["by_reason"]["grouping"], {"attach": 1, "no_match": 1})
        self.assertEqual(summary["by_reason"]["metadata"], {"invalid": 1})
        self.assertEqual(summary["by_reason"]["title"], {"blocked": 1})
        self.assertEqual(summary["by_reason"]["none"], {"attach": 1, "blocked": 1})
        self.assertEqual(summary["by_channel"]["KBS Kpop"]["attach"], 2)

    def test_metadata_is_fetched_only_for_uploads_that_match_an_existing_song(self):
        self._run(dry_run=True)
        self.assertEqual(set(self.fetched), {_url("kbs_stage"), _url("kbs_legacy"), _url("kbs_short")})

    def test_pass_attaches_matches_and_never_mints_or_touches_rows_that_stay_rejected(self):
        before_rejected = {
            r["video_id"]: tuple(r) for r in self.conn.execute("SELECT * FROM rejected_videos")
        }
        summary = self._run()

        self.assertEqual(summary["rescued"], 2)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM songs").fetchone()[0], 1)
        videos = {r["video_id"]: r for r in self.conn.execute("SELECT * FROM videos")}
        for vid in ("kbs_stage", "kbs_legacy"):
            self.assertEqual(videos[vid]["song_id"], 1)
            self.assertEqual(videos[vid]["video_kind"], "stage")
        for vid in ("kbs_short", "kbs_nosong", "kbs_fancam", "hw_teaser"):
            self.assertNotIn(vid, videos)
        after_rejected = {
            r["video_id"]: tuple(r) for r in self.conn.execute("SELECT * FROM rejected_videos")
        }
        self.assertEqual(set(after_rejected), set(before_rejected) - {"kbs_stage", "kbs_legacy"})
        for vid, row in after_rejected.items():
            self.assertEqual(row, before_rejected[vid])
        snaps = dict(self.conn.execute("SELECT video_id, views FROM view_snapshots"))
        self.assertEqual(snaps, {"kbs_stage": 3_000_000, "kbs_legacy": 3_000_000})

    def test_stale_pass_runs_once_per_rules_digest(self):
        self._run(stale_only=True)
        digests = dict(self.conn.execute("SELECT channel_id, rejected_rules_digest FROM channels"))
        self.assertTrue(digests["UC_kbs"])
        self.assertTrue(digests["UC_hwasa"])
        self.assertNotEqual(digests["UC_kbs"], digests["UC_hwasa"])

        self.fetched.clear()
        repeat = self._run(stale_only=True)
        self.assertEqual(repeat["channels_checked"], 0)
        self.assertEqual(self.fetched, [])

        with mock.patch.object(catalog, "_reject_rules_source_digest", return_value="changed rules"):
            changed = self._run(stale_only=True)
        self.assertEqual(changed["channels_checked"], 2)

    def test_rejections_without_a_reason_attach_once_they_pass_the_filter(self):
        self.conn.execute(
            "INSERT INTO rejected_videos (video_id, channel_id, title, checked_at, reason) "
            "VALUES ('hw_dance', 'UC_hwasa', 'HWASA ''Good Goodbye'' Dance Practice (Full Cam Ver.)', "
            "'2026-01-01T00:00:00', NULL)"
        )
        self.conn.commit()

        summary = self._run()

        self.assertIn("hw_dance", {item["video_id"] for item in summary["attached"]})
        self.assertEqual(
            self.conn.execute("SELECT song_id FROM videos WHERE video_id = 'hw_dance'").fetchone()[0], 1
        )

    def test_rules_digest_covers_the_recheck_eligibility_rule(self):
        self.assertIn(Path(catalog.__file__), catalog._REJECT_RULE_SOURCES)

    def test_dry_run_does_not_stamp_digest(self):
        self._run(stale_only=True, dry_run=True)
        digests = [r[0] for r in self.conn.execute("SELECT rejected_rules_digest FROM channels")]
        self.assertEqual(digests, [None, None])

    def test_incomplete_metadata_lookup_leaves_channel_stale(self):
        with mock.patch.object(catalog, "batch_fetch_metadata", return_value={}), \
             mock.patch.object(metadata, "get_last_lookup_errors", return_value=["quota"]), \
             redirect_stdout(io.StringIO()):
            summary = catalog.recheck_rejected_videos("kpop", stale_only=True)

        self.assertEqual(summary["rescued"], 0)
        self.assertEqual(summary["by_reason"]["grouping"], {"unresolved": 1, "no_match": 1})
        digests = dict(self.conn.execute("SELECT channel_id, rejected_rules_digest FROM channels"))
        self.assertIsNone(digests["UC_kbs"])
        self.assertTrue(digests["UC_hwasa"])



class RecheckRejectedFixedPointTest(unittest.TestCase):
    """
    A stage credited as "TOMORROW X TOGETHER - ..." shares no artist word
    with the song's attached stages ("TXT (투모로우바이투게더) - ..."), so it
    matches only after the bilingual "투모로우바이투게더 (TOMORROW X
    TOGETHER) - ..." stage is attached. The bridging stage sits on a
    channel checked after one of the stages it unlocks.
    """

    def setUp(self):
        self.conn = make_db(keep_open=True)
        self.addCleanup(self.conn.really_close)
        self.enterContext(mock.patch.object(db, "get_connection", return_value=self.conn))
        self.enterContext(
            mock.patch.object(discovery, "attach_only_channel_ids", return_value={"UC_mbc", "UC_mnet"})
        )
        self.enterContext(
            mock.patch.object(song_grouping, "call_gemini", side_effect=AssertionError("AI must not run"))
        )

        add_channel(self.conn, "UC_txt", "kpop", "Tomorrow X Together", "wikidata")
        add_channel(self.conn, "UC_mbc", "kpop", "MBC WORLD", "manual")
        add_channel(self.conn, "UC_mnet", "kpop", "Mnet K-POP", "manual")
        self.conn.execute(
            "UPDATE channels SET is_shared = 1, require_confirmed_artist = 1 "
            "WHERE channel_id IN ('UC_mbc', 'UC_mnet')"
        )
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (1, 'UC_txt', 'TXT (투모로우바이투게더) ''Deja Vu'' Official MV', '2026-01-01')"
        )
        add_video(self.conn, "dv_mv", "UC_txt", title="TXT (투모로우바이투게더) 'Deja Vu' Official MV", song_id=1)
        add_video(
            self.conn, "dv_mcd", "UC_mnet",
            title="TXT (투모로우바이투게더) - Deja Vu #엠카운트다운 EP.840 | Mnet 240404 방송", song_id=1,
        )
        self.conn.executemany(
            "INSERT INTO rejected_videos (video_id, channel_id, title, checked_at, reason) "
            "VALUES (?, ?, ?, '2026-01-01T00:00:00', 'grouping')",
            [
                ("dv_bridge", "UC_mnet",
                 "[SHINE STAGE 특집] 투모로우바이투게더 (TOMORROW X TOGETHER) - Deja Vu #엠카운트다운 EP.842 | Mnet 240509 방송"),
                ("dv_mama", "UC_mnet", "[#2024MAMA] TOMORROW X TOGETHER - Deja Vu | Mnet 241122 broadcast"),
                ("dv_core", "UC_mbc",
                 "TOMORROW X TOGETHER - Deja Vu | Show! MusicCore | aired on MBC240413 #TXT"),
            ],
        )
        self.conn.commit()

    def _run(self, **kwargs):
        with mock.patch.object(
            catalog, "batch_fetch_metadata", side_effect=lambda urls, **kw: {url: dict(_META_OK) for url in urls}
        ), redirect_stdout(io.StringIO()):
            return catalog.recheck_rejected_videos("kpop", **kwargs)

    def test_one_run_attaches_uploads_that_match_only_after_a_sibling_attaches(self):
        summary = self._run(stale_only=True)

        self.assertEqual(
            {item["video_id"] for item in summary["attached"]}, {"dv_bridge", "dv_mama", "dv_core"}
        )
        self.assertEqual(summary["by_reason"], {"grouping": {"attach": 3}})
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM rejected_videos").fetchone()[0], 0)
        songs = dict(self.conn.execute(
            "SELECT video_id, song_id FROM videos WHERE video_id IN ('dv_bridge', 'dv_mama', 'dv_core')"
        ))
        self.assertEqual(songs, {"dv_bridge": 1, "dv_mama": 1, "dv_core": 1})
        self.assertEqual(self._run(stale_only=True)["channels_checked"], 0)

    def test_dry_run_reports_every_pass_and_writes_nothing(self):
        before = [tuple(r) for r in self.conn.execute("SELECT * FROM rejected_videos ORDER BY 1")]
        summary = self._run(dry_run=True)

        self.assertEqual(summary["rescued"], 3)
        self.assertEqual(
            [tuple(r) for r in self.conn.execute("SELECT * FROM rejected_videos ORDER BY 1")], before
        )
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0], 2)


class RulesDigestTest(unittest.TestCase):
    def test_source_digest_ignores_line_endings(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            lf = Path(tmp) / "lf.py"
            crlf = Path(tmp) / "crlf.py"
            lf.write_bytes(b"A = 1\nB = 2\n")
            crlf.write_bytes(b"A = 1\r\nB = 2\r\n")
            self.assertEqual(catalog._files_digest([lf]), catalog._files_digest([crlf]))
            crlf.write_bytes(b"A = 1\r\nB = 3\r\n")
            self.assertNotEqual(catalog._files_digest([lf]), catalog._files_digest([crlf]))


class RecheckCreateSongsTest(unittest.TestCase):
    def setUp(self):
        self.conn = make_db(keep_open=True)
        self.addCleanup(self.conn.really_close)
        self.enterContext(mock.patch.object(db, "get_connection", return_value=self.conn))
        self.enterContext(mock.patch.object(discovery, "attach_only_channel_ids", return_value={"UC_kbs"}))
        self.enterContext(
            mock.patch.object(song_grouping, "call_gemini", side_effect=AssertionError("AI must not run"))
        )

        add_channel(self.conn, "UC_akmu", "kpop", "AKMU", "wikidata")
        add_channel(self.conn, "UC_kiof", "kpop", "KISS OF LIFE", "wikidata")
        add_channel(self.conn, "UC_hwasa", "kpop", "HWASA", "wikidata")
        add_channel(self.conn, "UC_kbs", "kpop", "KBS Kpop", "manual")
        self.conn.execute(
            "UPDATE channels SET is_shared = 1, require_confirmed_artist = 1 WHERE channel_id = 'UC_kbs'"
        )
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (1, 'UC_hwasa', 'HWASA - ''Good Goodbye'' MV', '2026-01-01')"
        )
        add_video(self.conn, "gg_mv", "UC_hwasa", title="HWASA - 'Good Goodbye' MV", song_id=1)
        self.conn.executemany(
            "INSERT INTO rejected_videos (video_id, channel_id, title, checked_at, reason) "
            "VALUES (?, ?, ?, '2026-12-01T00:00:00', ?)",
            [
                ("akmu_guest", "UC_akmu", "AKMU - '손님 (The Guest)' M/V", None),
                ("kiof_sweat", "UC_kiof", "KISS OF LIFE (키스오브라이프) 'SWEAT' Official Music Video", "metadata"),
                ("akmu_promo", "UC_akmu", "AKMU - 'Promo' M/V", "metadata"),
                ("akmu_later", "UC_akmu", "AKMU - 'Later' M/V", "metadata"),
                ("akmu_judged", "UC_akmu", "AKMU - 'Judged' M/V", "grouping"),
                ("kbs_new_mv", "UC_kbs", "HWASA - 'Maria' Official MV", "metadata"),
                ("hw_remv", "UC_hwasa", "HWASA - 'Good Goodbye' Official MV", "metadata"),
                ("kbs_stage", "UC_kbs", "HWASA - Good Goodbye [Music Bank] | KBS WORLD TV 251024", "grouping"),
            ],
        )
        self.conn.commit()
        self.fetched: list[str] = []

    def _fetch(self, urls, **kwargs):
        self.fetched.extend(urls)
        result = {}
        for url in urls:
            meta = {**_META_OK, "published_at": "2026-12-01T09:00:08Z", "live_broadcast": "none"}
            if url == _url("akmu_promo"):
                meta["duration"] = 45
            elif url == _url("akmu_later"):
                meta.update(duration=0, live_broadcast="upcoming",
                            published_at=f"{today_kst().isoformat()}T09:00:08Z")
            result[url] = meta
        return result

    def _run(self, **kwargs):
        with mock.patch.object(catalog, "batch_fetch_metadata", side_effect=self._fetch), \
             redirect_stdout(io.StringIO()):
            return catalog.recheck_rejected_videos("kpop", **kwargs)

    def _rejected_ids(self):
        return {r[0] for r in self.conn.execute("SELECT video_id FROM rejected_videos")}

    def test_default_recheck_never_creates_songs(self):
        summary = self._run()

        self.assertEqual(summary["created"], 0)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM songs").fetchone()[0], 1)
        self.assertEqual({item["video_id"] for item in summary["attached"]}, {"kbs_stage"})
        self.assertIn("akmu_guest", self._rejected_ids())

    def test_create_songs_turns_aired_mvs_into_songs_and_leaves_the_rest_rejected(self):
        summary = self._run(create_songs=True)

        self.assertEqual(
            {item["video_id"] for item in summary["created_songs"]}, {"akmu_guest", "kiof_sweat"}
        )
        self.assertEqual(summary["created"], 2)
        self.assertEqual({item["video_id"] for item in summary["attached"]}, {"kbs_stage", "hw_remv"})
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM songs").fetchone()[0], 3)
        songs = dict(self.conn.execute("SELECT video_id, song_id FROM videos"))
        self.assertEqual(songs["hw_remv"], 1)
        self.assertNotEqual(songs["akmu_guest"], songs["kiof_sweat"])
        self.assertNotIn(1, (songs["akmu_guest"], songs["kiof_sweat"]))
        song_channels = dict(self.conn.execute("SELECT song_id, channel_id FROM songs"))
        self.assertEqual(song_channels[songs["akmu_guest"]], "UC_akmu")
        self.assertEqual(song_channels[songs["kiof_sweat"]], "UC_kiof")
        published = self.conn.execute(
            "SELECT published_at FROM videos WHERE video_id = 'akmu_guest'"
        ).fetchone()[0]
        self.assertEqual(published, "2026-12-01T09:00:08Z")
        self.assertEqual(
            self._rejected_ids(), {"akmu_promo", "akmu_later", "akmu_judged", "kbs_new_mv"}
        )
        self.assertNotIn(_url("akmu_judged"), self.fetched)
        self.assertNotIn(_url("kbs_new_mv"), self.fetched)
        self.assertEqual(summary["by_channel"]["AKMU"], {"create": 1, "invalid": 1, "scheduled": 1})
        snaps = dict(self.conn.execute("SELECT video_id, views FROM view_snapshots"))
        self.assertEqual(snaps["akmu_guest"], 3_000_000)

        repeat = self._run(create_songs=True)
        self.assertEqual(repeat["created"], 0)

    def test_create_songs_dry_run_reports_and_writes_nothing(self):
        before = {
            table: [tuple(r) for r in self.conn.execute(f"SELECT * FROM {table} ORDER BY 1")]
            for table in ("channels", "songs", "videos", "rejected_videos", "view_snapshots")
        }
        summary = self._run(create_songs=True, dry_run=True)

        self.assertEqual(summary["created"], 2)
        after = {
            table: [tuple(r) for r in self.conn.execute(f"SELECT * FROM {table} ORDER BY 1")]
            for table in before
        }
        self.assertEqual(after, before)


if __name__ == "__main__":
    unittest.main()
