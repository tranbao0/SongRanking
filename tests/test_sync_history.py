"""
A channel's upload history counts as complete only after a sync with no
date cutoff lists its whole uploads playlist (or YouTube's 20,000-upload
listing cap) with every detail lookup done. Until then, every sync with no
date cutoff walks the whole playlist, so a date-bounded first sync never
hides a channel's older uploads. A complete channel goes back to that full
walk when a date-bounded sync stops on an unseen upload older than the
cutoff, or when a walk that skips known uploads holds back a Premiere.

No test reaches the network.
"""

import io
import unittest
from contextlib import redirect_stdout
from unittest import mock

from .context import make_db, add_channel, add_video

from registry import catalog, db, discovery, song_grouping
from shared import shutdown
from shared.dates import today_kst


NEW = ("new_mv", "Fresh Act - New Song Official MV", "2026-12-05T00:00:00Z")
OLD = ("old_mv", "Old Act - Old Song Official MV", "2019-08-27T00:00:00Z")

KINDS = {
    "artist channel": dict(source="wikidata", is_shared=0, rca=0, od=0),
    "open shared distributor": dict(source="manual", is_shared=1, rca=0, od=1),
    "shared label hub": dict(source="manual", is_shared=1, rca=0, od=0),
    "gated shared channel": dict(source="manual", is_shared=1, rca=1, od=0),
}


def _data_api(pages):
    """A Data API client that serves `pages` (lists of upload tuples) in order."""
    calls = []

    def _list(part=None, playlistId=None, maxResults=50, pageToken=None):
        index = int(pageToken or 0)
        calls.append(index)
        response = {
            "items": [
                {"snippet": {"resourceId": {"videoId": v}, "title": t, "publishedAt": p}}
                for v, t, p in pages[index]
            ],
        }
        if index + 1 < len(pages):
            response["nextPageToken"] = str(index + 1)
        return mock.Mock(execute=mock.Mock(return_value=response))

    youtube = mock.Mock()
    youtube.playlistItems.return_value.list = _list
    return youtube, calls


def _innertube_page(uploads, next_token=None):
    items = [
        {
            "lockupViewModel": {
                "contentId": vid,
                "contentImage": {"thumbnailViewModel": {"overlays": []}},
                "metadata": {"lockupMetadataViewModel": {"title": {"content": title}}},
            }
        }
        for vid, title, _published in uploads
    ]
    if next_token:
        items.append({
            "continuationItemRenderer": {
                "continuationEndpoint": {"continuationCommand": {"token": next_token}},
            }
        })
    return {"contents": {"items": items}}


class _InnerTubeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        if isinstance(self._payload, Exception):
            raise self._payload

    def json(self):
        return self._payload


class _InnerTubeSession:
    """Serves `pages` in order: the first browse request, then one continuation each."""

    def __init__(self, pages):
        self.pages = list(pages)
        self.posts = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def post(self, url, json=None, headers=None, timeout=None):
        page = self.pages[min(self.posts, len(self.pages) - 1)]
        self.posts += 1
        return _InnerTubeResponse(page)


def _details(youtube, ids):
    return {v: {"duration": 200, "tags": []} for v in ids}


class SyncHistoryTestBase(unittest.TestCase):
    def setUp(self):
        self.conn = make_db(keep_open=True)
        self.addCleanup(self.conn.really_close)
        for target, kwargs in (
            (db, dict(get_connection=mock.Mock(return_value=self.conn))),
            (catalog, dict(_fetch_video_details=mock.Mock(side_effect=_details))),
            (song_grouping, dict(call_gemini=mock.Mock(side_effect=AssertionError("AI must not run")))),
            (discovery, dict(manual_videos=mock.Mock(return_value=[]))),
        ):
            patcher = mock.patch.multiple(target, **kwargs)
            patcher.start()
            self.addCleanup(patcher.stop)

    def add(self, channel_id="UC_x", *, source="wikidata", is_shared=0, rca=0, od=0, complete=0, name=None):
        add_channel(self.conn, channel_id, "kpop", name or channel_id, source)
        self.conn.execute(
            "UPDATE channels SET is_shared=?, require_confirmed_artist=?, open_distributor=?, "
            "history_complete=? WHERE channel_id=?",
            (is_shared, rca, od, complete, channel_id),
        )
        self.conn.commit()

    def sync(self, youtube, statuses, *, session=None, **kwargs):
        out = io.StringIO()
        patches = [
            mock.patch.object(catalog, "get_client", return_value=youtube),
            mock.patch.object(catalog, "_prefetch_channel_statuses", return_value=statuses),
        ]
        if session is not None:
            patches.append(mock.patch.object(catalog.requests, "Session", return_value=session))
        for patcher in patches:
            patcher.start()
        try:
            with redirect_stdout(out):
                catalog.sync_videos(**{"use_ai": False, **kwargs})
        finally:
            for patcher in reversed(patches):
                patcher.stop()
        return out.getvalue()

    def seen(self):
        return {
            r[0] for r in self.conn.execute(
                "SELECT video_id FROM videos UNION SELECT video_id FROM rejected_videos"
            )
        }

    def complete(self, channel_id="UC_x"):
        return self.conn.execute(
            "SELECT history_complete FROM channels WHERE channel_id = ?", (channel_id,)
        ).fetchone()[0]


class BoundedThenFullSyncTest(SyncHistoryTestBase):
    """A date-bounded first sync must not make a channel look fully walked."""

    def test_every_channel_kind_lists_its_older_uploads_on_the_next_full_sync(self):
        for name, kind in KINDS.items():
            with self.subTest(name):
                self.conn = make_db(keep_open=True)
                self.addCleanup(self.conn.really_close)
                db.get_connection.return_value = self.conn
                self.add(**kind)
                if kind["rca"]:
                    # A gated channel keeps only uploads that name a confirmed artist.
                    self.add("UC_fresh", name="Fresh Act", complete=1)
                    self.add("UC_old", name="Old Act", complete=1)
                youtube, _ = _data_api([[NEW, OLD]])
                self.sync(youtube, {"UC_x": ("PL_x", 2)}, channel_ids=["UC_x"], published_after="2026-12-01")
                self.assertEqual(self.seen(), {"new_mv"})
                self.assertEqual(self.complete(), 0)

                self.sync(youtube, {"UC_x": ("PL_x", 2)}, channel_ids=["UC_x"])
                self.assertEqual(self.seen(), {"new_mv", "old_mv"})
                self.assertEqual(self.complete(), 1)

    def test_a_changed_count_walks_past_the_newest_known_upload(self):
        self.add()
        youtube, _ = _data_api([[NEW, OLD]])
        self.sync(youtube, {"UC_x": ("PL_x", 2)}, channel_ids=["UC_x"], published_after="2026-12-01")
        newer = ("newer_mv", "Fresh Act - Next Song Official MV", "2026-12-10T00:00:00Z")
        youtube, _ = _data_api([[newer, NEW, OLD]])
        self.sync(youtube, {"UC_x": ("PL_x", 3)}, channel_ids=["UC_x"])
        self.assertEqual(self.seen(), {"newer_mv", "new_mv", "old_mv"})
        self.assertEqual(self.complete(), 1)

    def test_a_known_rejected_first_upload_does_not_stop_the_walk(self):
        self.add()
        self.conn.execute(
            "INSERT INTO rejected_videos (video_id, channel_id, title, checked_at) "
            "VALUES ('teaser', 'UC_x', 'Teaser', '2026-12-01')"
        )
        self.conn.execute("UPDATE channels SET last_known_video_count = 2 WHERE channel_id = 'UC_x'")
        self.conn.commit()
        youtube, _ = _data_api([[("teaser", "Teaser", "2026-12-06T00:00:00Z"), OLD]])
        self.sync(youtube, {"UC_x": ("PL_x", 2)}, channel_ids=["UC_x"])
        self.assertIn("old_mv", self.seen())
        self.assertEqual(self.complete(), 1)

    def test_a_bounded_first_sync_that_lists_nothing_leaves_history_incomplete(self):
        self.add(name="Quiet Act")
        youtube, _ = _data_api([[OLD]])
        out = self.sync(youtube, {"UC_x": ("PL_x", 1)}, channel_ids=["UC_x"], published_after="2026-12-01")
        self.assertEqual(self.seen(), set())
        self.assertEqual(self.complete(), 0)
        self.assertIn("incomplete upload history", out)
        self.assertIn("Quiet Act", out)

        out = self.sync(youtube, {"UC_x": ("PL_x", 1)}, channel_ids=["UC_x"])
        self.assertEqual(self.seen(), {"old_mv"})
        self.assertEqual(self.complete(), 1)
        self.assertNotIn("incomplete upload history", out)

    def test_a_walk_with_missing_details_leaves_history_incomplete(self):
        self.add()
        youtube, _ = _data_api([[NEW, OLD]])
        with mock.patch.object(catalog.metadata, "get_last_lookup_errors", return_value=["timeout"]):
            self.sync(youtube, {"UC_x": ("PL_x", 2)}, channel_ids=["UC_x"])
        self.assertEqual(self.complete(), 0)

    def test_a_channel_with_no_uploads_is_complete(self):
        self.add()
        youtube, _ = _data_api([[]])
        self.sync(youtube, {"UC_x": ("PL_x", 0)}, channel_ids=["UC_x"])
        self.assertEqual(self.complete(), 1)

    def test_a_bounded_sync_never_marks_history_complete(self):
        self.add()
        youtube, _ = _data_api([[NEW, OLD]])
        self.sync(youtube, {"UC_x": ("PL_x", 2)}, channel_ids=["UC_x"], published_after="2019-01-01")
        self.assertEqual(self.seen(), {"new_mv", "old_mv"})
        self.assertEqual(self.complete(), 0)


class CompleteChannelTest(SyncHistoryTestBase):
    """A complete channel goes back to the cheap incremental walk."""

    def test_an_unchanged_complete_channel_is_not_walked(self):
        self.add(complete=1)
        self.conn.execute("UPDATE channels SET last_known_video_count = 2 WHERE channel_id = 'UC_x'")
        self.conn.commit()
        youtube, calls = _data_api([[NEW, OLD]])
        self.sync(youtube, {"UC_x": ("PL_x", 2)}, channel_ids=["UC_x"])
        self.assertEqual(calls, [])
        self.assertEqual(self.complete(), 1)

    def test_a_changed_complete_channel_stops_at_the_newest_known_upload(self):
        self.add(complete=1)
        add_video(self.conn, "new_mv", "UC_x", NEW[1])
        self.conn.commit()
        newer = ("newer_mv", "Fresh Act - Next Song Official MV", "2026-12-10T00:00:00Z")
        youtube, calls = _data_api([[newer, NEW], [OLD]])
        self.sync(youtube, {"UC_x": ("PL_x", 3)}, channel_ids=["UC_x"])
        self.assertEqual(calls, [0])
        self.assertNotIn("old_mv", self.seen())
        self.assertEqual(self.complete(), 1)


class HeldPremiereTest(SyncHistoryTestBase):
    """A Premiere held below a known upload is listed once it airs."""

    def setUp(self):
        super().setUp()
        today = f"{today_kst().isoformat()}T00:00:00Z"
        self.known = ("known_mv", "Known Act - Known Song Official MV", today)
        self.premiere = ("premiere", "Fresh Act - Premiere Song Official MV", today)
        add_video(self.conn, "known_mv", "UC_x", self.known[1])
        self.conn.commit()

        def upcoming(youtube, ids):
            pending = {"duration": 0, "tags": [], "live_broadcast": "upcoming", "published_at": today}
            return {v: pending if v == "premiere" else {"duration": 200, "tags": []} for v in ids}
        self.upcoming = upcoming

    def _sync_until_aired(self, **kwargs):
        youtube, _ = _data_api([[self.known, self.premiere, OLD]])
        with mock.patch.object(catalog, "_fetch_video_details", side_effect=self.upcoming):
            self.sync(youtube, {"UC_x": ("PL_x", 3)}, channel_ids=["UC_x"], **kwargs)
        self.assertNotIn("premiere", self.seen())
        self.assertIn("old_mv", self.seen())
        self.assertEqual(self.complete(), 0)

        self.sync(youtube, {"UC_x": ("PL_x", 3)}, channel_ids=["UC_x"])
        self.assertIn("premiere", self.seen())
        self.assertEqual(self.complete(), 1)

    def test_a_full_history_walk_with_a_held_premiere_stays_incomplete(self):
        self.add()
        self._sync_until_aired()

    def test_a_confirmed_artist_backfill_with_a_held_premiere_resets_history(self):
        self.add(source="manual", is_shared=1, rca=1, complete=1)
        for channel_id, name in (("UC_fresh", "Fresh Act"), ("UC_old", "Old Act"), ("UC_known", "Known Act")):
            self.add(channel_id, name=name, complete=1)
        self.conn.execute("UPDATE channels SET last_known_video_count = 3 WHERE channel_id = 'UC_x'")
        self.conn.commit()
        self._sync_until_aired()


class BoundedSyncGapTest(SyncHistoryTestBase):
    """A date-bounded sync on a complete channel keeps unseen older uploads in reach."""

    GAP = ("gap_mv", "Gap Act - Gap Song Official MV", "2026-11-01T00:00:00Z")
    KNOWN = ("known_mv", "Known Act - Known Song Official MV", "2026-10-01T00:00:00Z")

    def setUp(self):
        super().setUp()
        self.add(complete=1)
        add_video(self.conn, "known_mv", "UC_x", self.KNOWN[1])
        self.conn.execute("UPDATE channels SET last_known_video_count = 2 WHERE channel_id = 'UC_x'")
        self.conn.commit()

    def count(self):
        return self.conn.execute(
            "SELECT last_known_video_count FROM channels WHERE channel_id = 'UC_x'"
        ).fetchone()[0]

    def test_a_cutoff_on_an_unseen_upload_resets_history(self):
        youtube, _ = _data_api([[NEW, self.GAP, self.KNOWN]])
        self.sync(youtube, {"UC_x": ("PL_x", 3)}, channel_ids=["UC_x"], published_after="2026-12-01")
        self.assertEqual(self.seen(), {"new_mv", "known_mv"})
        self.assertEqual(self.complete(), 0)
        self.assertNotEqual(self.count(), 3)

        self.sync(youtube, {"UC_x": ("PL_x", 3)}, channel_ids=["UC_x"])
        self.assertIn("gap_mv", self.seen())
        self.assertEqual(self.complete(), 1)
        self.assertEqual(self.count(), 3)

    def test_a_cutoff_on_a_seen_upload_keeps_history_complete(self):
        self.add("UC_sibling", complete=1)
        add_video(self.conn, "gap_mv", "UC_sibling", self.GAP[1])
        self.conn.execute(
            "INSERT INTO rejected_videos (video_id, channel_id, title, checked_at, reason) "
            "VALUES ('teaser', 'UC_sibling', 'Gap Act - Gap Song Teaser', '2026-12-01', 'metadata')"
        )
        self.conn.commit()
        teaser = ("teaser", "Gap Act - Gap Song Teaser", self.GAP[2])
        for listing in ([NEW, self.KNOWN], [NEW, self.GAP, self.KNOWN], [NEW, teaser, self.KNOWN]):
            with self.subTest(cutoff=listing[1][0]):
                self.conn.execute("DELETE FROM videos WHERE video_id = 'new_mv'")
                self.conn.execute("UPDATE channels SET last_known_video_count = 2 WHERE channel_id = 'UC_x'")
                self.conn.commit()
                youtube, _ = _data_api([listing])
                self.sync(youtube, {"UC_x": ("PL_x", 3)}, channel_ids=["UC_x"], published_after="2026-12-01")
                self.assertIn("new_mv", self.seen())
                self.assertEqual(self.complete(), 1)
                self.assertEqual(self.count(), 3)


class InnerTubeHistoryTest(SyncHistoryTestBase):
    """Channels with 1,000 or more uploads are walked through the quota-free listing."""

    def test_an_interrupted_listing_leaves_history_incomplete(self):
        self.add()

        class _Session(_InnerTubeSession):
            def post(self, url, json=None, headers=None, timeout=None):
                self.posts += 1
                if "continuation" in json:
                    raise catalog.requests.ConnectionError("reset")
                return _InnerTubeResponse(_innertube_page([NEW], "tok_2"))

        self.sync(mock.Mock(), {"UC_x": ("PL_x", 1500)}, channel_ids=["UC_x"], session=_Session([]))
        self.assertEqual(self.complete(), 0)

    def test_a_shutdown_during_the_listing_leaves_history_incomplete(self):
        self.add()
        session = _InnerTubeSession([_innertube_page([NEW], "tok_2"), _innertube_page([OLD])])
        checks = iter([False, True])
        with mock.patch.object(shutdown, "requested", side_effect=lambda: next(checks, True)):
            self.sync(mock.Mock(), {"UC_x": ("PL_x", 1500)}, channel_ids=["UC_x"], session=session)
        self.assertEqual(self.complete(), 0)

    def test_a_long_form_listing_shorter_than_the_upload_count_is_complete(self):
        # The long-form listing leaves out Shorts, so it can end well short of the upload count.
        self.add()
        session = _InnerTubeSession([_innertube_page([NEW], "tok_2"), _innertube_page([OLD])])
        out = self.sync(mock.Mock(), {"UC_x": ("PL_x", 1500)}, channel_ids=["UC_x"], session=session)
        self.assertEqual(self.seen(), {"new_mv", "old_mv"})
        self.assertEqual(self.complete(), 1)
        self.assertNotIn("incomplete upload history", out)

    def test_the_listing_cap_counts_as_the_end_of_history(self):
        self.add()
        session = _InnerTubeSession([_innertube_page([NEW], "tok_2"), _innertube_page([OLD])])
        out = self.sync(mock.Mock(), {"UC_x": ("PL_x", 23_240)}, channel_ids=["UC_x"], session=session)
        self.assertIn("playlist listing stops at the newest 20,000", out)
        self.assertEqual(self.complete(), 1)

        again = _InnerTubeSession([_innertube_page([NEW])])
        self.sync(mock.Mock(), {"UC_x": ("PL_x", 23_240)}, channel_ids=["UC_x"], session=again)
        self.assertEqual(again.posts, 0)


class EmptyOrForeignListingTest(SyncHistoryTestBase):
    def test_an_empty_listing_on_a_channel_with_uploads_stays_incomplete(self):
        self.add()
        youtube, _ = _data_api([[]])
        self.sync(youtube, {"UC_x": ("PL_x", 47)}, channel_ids=["UC_x"])
        self.assertEqual(self.complete(), 0)

    def test_a_listing_of_uploads_owned_by_other_channels_is_complete(self):
        self.add()
        self.add("UC_sibling")
        add_video(self.conn, "new_mv", "UC_sibling", NEW[1])
        self.conn.execute(
            "INSERT INTO rejected_videos (video_id, channel_id, title, checked_at, reason) "
            "VALUES ('teaser', 'UC_sibling', 'Old Act - Old Song Teaser', '2026-12-01', 'metadata')"
        )
        self.conn.commit()
        youtube, _ = _data_api([[NEW, ("teaser", "Old Act - Old Song Teaser", OLD[2])]])
        self.sync(youtube, {"UC_x": ("PL_x", 2)}, channel_ids=["UC_x"])
        self.assertEqual(
            self.conn.execute("SELECT COUNT(*) FROM videos WHERE channel_id = 'UC_x'").fetchone()[0], 0,
        )
        self.assertEqual(self.complete(), 1)


class CatchUpTest(SyncHistoryTestBase):
    def test_history_only_walks_only_incomplete_channels(self):
        self.add("UC_done", complete=1)
        self.add("UC_todo")
        self.add("UC_pin", source="manual_video")
        youtube, _ = _data_api([[NEW, OLD]])
        prefetch = mock.Mock(return_value={"UC_todo": ("PL_x", 2)})
        with mock.patch.object(catalog, "get_client", return_value=youtube), \
             mock.patch.object(catalog, "_prefetch_channel_statuses", prefetch), \
             redirect_stdout(io.StringIO()):
            catalog.sync_videos(genres=["kpop"], history_only=True, use_ai=False)
        self.assertEqual(prefetch.call_args.args[1], ["UC_todo"])
        self.assertEqual(self.complete("UC_todo"), 1)

    def test_history_only_refuses_a_date_cutoff(self):
        with self.assertRaises(ValueError):
            catalog.sync_videos(history_only=True, published_after="2026-12-01")

    def test_the_report_leaves_out_channels_that_are_never_walked_in_full(self):
        self.add("UC_artist", name="Artist")
        self.add("UC_pin", source="manual_video", name="Pinned")
        self.add("UC_attach", source="manual", name="Attach")
        youtube, _ = _data_api([[]])
        statuses = {"UC_artist": ("PL_a", 0), "UC_attach": ("PL_b", 0)}
        with mock.patch.object(discovery, "attach_only_channel_ids", return_value={"UC_attach"}):
            out = self.sync(youtube, statuses, genres=["kpop"], published_after="2026-12-01")
        line = next(l for l in out.splitlines() if "incomplete upload history" in l)
        self.assertIn("Artist", line)
        self.assertNotIn("Pinned", line)
        self.assertNotIn("Attach", line)


class PolicyChangeResetTest(SyncHistoryTestBase):
    def _entry(self, channel_id, source="wikidata", **flags):
        return {
            "channel_id": channel_id, "genre": "kpop", "display_name": channel_id,
            "source": source, "source_ref": None, "added_date": "2026-01-01",
            "is_shared": flags.get("is_shared", 0),
            "require_confirmed_artist": flags.get("require_confirmed_artist", 0),
            "open_distributor": flags.get("open_distributor", 0),
        }

    def _sync_channels(self, entries):
        with mock.patch.object(discovery, "discover_genre", return_value=entries), \
             mock.patch.object(discovery, "_manual_channels", return_value=[]), \
             mock.patch.object(discovery, "sync_act_types", return_value={}), \
             redirect_stdout(io.StringIO()):
            discovery.sync_channels(["kpop"])

    def test_promoting_a_pinned_video_channel_resets_history(self):
        self.add("UC_pin", source="manual_video", complete=1)
        self.add("UC_same", complete=1)
        self._sync_channels([self._entry("UC_pin"), self._entry("UC_same")])
        self.assertEqual(self.complete("UC_pin"), 0)
        self.assertEqual(self.complete("UC_same"), 1)

    def test_a_shared_flag_change_resets_history(self):
        self.add("UC_hub", source="manual", complete=1)
        self._sync_channels([self._entry("UC_hub", source="manual", is_shared=1)])
        self.assertEqual(self.complete("UC_hub"), 0)

    def test_a_manual_flag_refresh_resets_history(self):
        self.add("UC_hub", source="manual", complete=1)
        manual = [{**self._entry("UC_hub", source="manual"), "open_distributor": 1, "is_shared": 1}]
        with mock.patch.object(discovery, "_manual_channels", return_value=manual):
            self.assertEqual(discovery.apply_manual_shared_flags(self.conn, ["kpop"], preview=True), 1)
            self.assertEqual(self.complete("UC_hub"), 1)
            discovery.apply_manual_shared_flags(self.conn, ["kpop"])
        self.assertEqual(self.complete("UC_hub"), 0)


if __name__ == "__main__":
    unittest.main()
