"""
Guards a sync against one channel taking the whole run down with it.

A roster of several hundred always contains channels that are deleted,
private, region-blocked, or that have never uploaded - a channel with zero
videos still reports an uploads playlist ID, but asking for that
playlist's items is a 404. A bootstrap that aborts on the first of those
never reaches the remaining hundreds, and the failure is unrecoverable
without a code change.

The exception is running out of quota, where every remaining channel would
fail identically and stopping is correct.

No test reaches the network.
"""

import io
import unittest
from contextlib import redirect_stdout
from unittest import mock

from .context import make_db, add_channel, add_video, fake_gemini_assign_singles

from registry import catalog, db, song_grouping


class _FakeResp:
    def __init__(self, status):
        self.status = status
        self.reason = "err"


def _http_error(status, reason_detail):
    """Build something shaped like googleapiclient's HttpError."""
    err = catalog.HttpError(_FakeResp(status), b"{}")
    err.error_details = [{"reason": reason_detail}]
    return err


def _channel_item(channel_id, playlist_id, count):
    """One channels().list() response item, shaped like the real API's."""
    return {
        "id": channel_id,
        "contentDetails": {"relatedPlaylists": {"uploads": playlist_id}},
        "statistics": {"videoCount": str(count)},
    }


class SyncResilienceTest(unittest.TestCase):
    def setUp(self):
        self.conn = make_db(keep_open=True)
        self.addCleanup(self.conn.really_close)
        for i in range(3):
            add_channel(self.conn, f"UC_{i}", "kpop", f"Artist {i}", "wikidata")
        # These channels take the incremental walk.
        self.conn.execute("UPDATE channels SET history_complete = 1")
        self.conn.commit()
        patcher = mock.patch.object(db, "get_connection", return_value=self.conn)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _sync(self, status_side_effect, uploads_side_effect=None):
        # sync_videos reads channel status from _prefetch_channel_statuses
        # (see catalog.py), so this stub stands in for that batch. See
        # PrefetchChannelStatusesTest below for batching itself, and the
        # fallback tests in this class for channels omitted from the batch.
        def _prefetch(youtube, channel_ids):
            return {cid: status_side_effect(youtube, cid) for cid in channel_ids}

        with mock.patch.object(catalog, "get_client", return_value=mock.Mock()), \
             mock.patch.object(catalog, "_prefetch_channel_statuses", side_effect=_prefetch), \
             mock.patch.object(catalog, "_list_new_uploads",
                               side_effect=uploads_side_effect or (lambda *a: [])), \
             mock.patch.object(catalog, "_fetch_video_details", return_value={}), \
             mock.patch.object(song_grouping, "call_gemini", fake_gemini_assign_singles):
            return catalog.sync_videos()

    def _synced(self):
        return {
            r["channel_id"]
            for r in self.conn.execute(
                "SELECT channel_id FROM channels WHERE last_catalog_sync IS NOT NULL"
            )
        }

    def test_a_channel_with_no_uploads_is_skipped_not_walked(self):
        """
        videoCount 0 still yields a playlist ID, but that playlist 404s.
        It must never be paginated at all.
        """
        walked = []

        def _uploads(youtube, playlist_id, known):
            walked.append(playlist_id)
            return []

        self._sync(lambda yt, cid: ("PL_" + cid, 0), _uploads)
        self.assertEqual(walked, [], "a zero-upload channel must not be paginated")
        self.assertEqual(len(self._synced()), 3)

    def test_a_404_on_one_channel_does_not_end_the_run(self):
        def _uploads(youtube, playlist_id, known):
            if playlist_id == "PL_UC_1":
                raise _http_error(404, "playlistNotFound")
            return []

        self._sync(lambda yt, cid: ("PL_" + cid, 5), _uploads)
        # All three attempted; the broken one recorded so it isn't retried.
        self.assertEqual(self._synced(), {"UC_0", "UC_1", "UC_2"})

    def test_a_private_channel_does_not_end_the_run(self):
        def _uploads(youtube, playlist_id, known):
            if playlist_id == "PL_UC_0":
                raise _http_error(403, "forbidden")
            return []

        self._sync(lambda yt, cid: ("PL_" + cid, 5), _uploads)
        self.assertEqual(self._synced(), {"UC_0", "UC_1", "UC_2"})

    def test_quota_exhaustion_stops_the_run(self):
        """
        The opposite case: every remaining channel would fail the same
        way, so continuing just logs the same error hundreds of times.
        """
        def _uploads(youtube, playlist_id, known):
            if playlist_id == "PL_UC_1":
                raise _http_error(403, "quotaExceeded")
            return []

        self._sync(lambda yt, cid: ("PL_" + cid, 5), _uploads)
        self.assertNotIn("UC_2", self._synced(), "should stop, not carry on")
        self.assertIn("UC_0", self._synced(), "work already done stays committed")

    def test_quota_errors_are_recognised_by_reason(self):
        for reason in ["quotaExceeded", "dailyLimitExceeded", "rateLimitExceeded"]:
            with self.subTest(reason=reason):
                self.assertTrue(catalog._is_quota_error(_http_error(403, reason)))
        for reason in ["playlistNotFound", "forbidden", "notFound"]:
            with self.subTest(reason=reason):
                self.assertFalse(catalog._is_quota_error(_http_error(404, reason)))

    def test_a_skipped_channel_costs_one_unit_next_run(self):
        """Recording the count is what makes the next run cheap."""
        self._sync(lambda yt, cid: ("PL_" + cid, 0))
        counts = {
            r["channel_id"]: r["last_known_video_count"]
            for r in self.conn.execute("SELECT channel_id, last_known_video_count FROM channels")
        }
        self.assertEqual(set(counts.values()), {0})

    def test_quota_exhaustion_during_status_prefetch_stops_before_any_channel(self):
        """
        Quota running out during the upfront batch prefetch itself (see
        _prefetch_channel_statuses) degrades cleanly: zero channels
        committed and no crash.
        """
        with mock.patch.object(catalog, "get_client", return_value=mock.Mock()), \
             mock.patch.object(catalog, "_prefetch_channel_statuses",
                               side_effect=_http_error(403, "quotaExceeded")):
            result = catalog.sync_videos()
        self.assertEqual(result, 0)
        self.assertEqual(self._synced(), set())

    def test_a_channel_missed_by_the_batch_prefetch_still_gets_processed(self):
        """
        A channel absent from _prefetch_channel_statuses' returned dict
        (its chunk hit a transient, non-quota error) falls back to a
        single _channel_status call rather than being silently skipped
        for the whole run.
        """
        def _prefetch(youtube, channel_ids):
            return {cid: ("PL_" + cid, 5) for cid in channel_ids if cid != "UC_1"}

        with mock.patch.object(catalog, "get_client", return_value=mock.Mock()), \
             mock.patch.object(catalog, "_prefetch_channel_statuses", side_effect=_prefetch), \
             mock.patch.object(catalog, "_channel_status", return_value=("PL_UC_1", 5)) as status, \
             mock.patch.object(catalog, "_list_new_uploads", return_value=[]), \
             mock.patch.object(catalog, "_fetch_video_details", return_value={}), \
             mock.patch.object(song_grouping, "call_gemini", fake_gemini_assign_singles):
            catalog.sync_videos()

        status.assert_called_once_with(mock.ANY, "UC_1")
        self.assertEqual(self._synced(), {"UC_0", "UC_1", "UC_2"})


class UngroupedTipTest(unittest.TestCase):
    """
    After sync, leftover song_id NULL rows must be obvious in the log so
    the operator runs regroup instead of assuming grouping finished.
    """

    def setUp(self):
        self.conn = make_db(keep_open=True)
        self.addCleanup(self.conn.really_close)
        add_channel(self.conn, "UC_a", "kpop", "Artist", "wikidata")
        add_video(self.conn, "orphan", "UC_a", title="Orphan MV", song_id=None)
        self.conn.commit()
        patcher = mock.patch.object(db, "get_connection", return_value=self.conn)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_sync_mentions_regroup_when_null_song_ids_remain(self):
        import io
        import contextlib

        buf = io.StringIO()
        with mock.patch.object(catalog, "get_client", return_value=mock.Mock()), \
             mock.patch.object(catalog, "_prefetch_channel_statuses",
                               return_value={"UC_a": ("PL_a", 0)}), \
             mock.patch.object(song_grouping, "call_gemini", fake_gemini_assign_singles), \
             contextlib.redirect_stdout(buf):
            catalog.sync_videos()
        out = buf.getvalue()
        self.assertIn("song_id NULL", out)
        self.assertIn("python run.py regroup", out)


class PrefetchChannelStatusesTest(unittest.TestCase):
    """
    Guards _prefetch_channel_statuses: batched channel status lookup (50
    channels per call; see catalog.py). No test reaches the network -
    youtube.channels().list() is a fake queue of canned responses/errors.
    """

    def _fake_client(self, responses):
        queue = list(responses)
        calls = []

        def _list(part=None, id=None):
            calls.append(id)
            resp = queue.pop(0)
            if isinstance(resp, Exception):
                raise resp
            return mock.Mock(execute=mock.Mock(return_value=resp))

        youtube = mock.Mock()
        youtube.channels.return_value.list = _list
        return youtube, calls

    def test_batches_ids_into_chunks_of_50(self):
        channel_ids = [f"UC_{i}" for i in range(120)]
        youtube, calls = self._fake_client([{"items": []}, {"items": []}, {"items": []}])

        catalog._prefetch_channel_statuses(youtube, channel_ids)

        self.assertEqual([len(c.split(",")) for c in calls], [50, 50, 20])

    def test_returns_playlist_and_count_per_channel(self):
        youtube, _ = self._fake_client([
            {"items": [_channel_item("UC_0", "PL_0", 5), _channel_item("UC_1", "PL_1", 10)]},
        ])
        result = catalog._prefetch_channel_statuses(youtube, ["UC_0", "UC_1"])
        self.assertEqual(result, {"UC_0": ("PL_0", 5), "UC_1": ("PL_1", 10)})

    def test_channel_missing_from_the_response_gets_none_none(self):
        """Deleted/private channel - same as _channel_status's own empty-items case."""
        youtube, _ = self._fake_client([{"items": [_channel_item("UC_0", "PL_0", 5)]}])
        result = catalog._prefetch_channel_statuses(youtube, ["UC_0", "UC_1"])
        self.assertEqual(result["UC_1"], (None, None))

    def test_quota_error_propagates_and_stops_further_chunks(self):
        channel_ids = [f"UC_{i}" for i in range(120)]
        youtube, calls = self._fake_client([
            {"items": []},
            _http_error(403, "quotaExceeded"),
            {"items": []},
        ])
        with self.assertRaises(catalog.HttpError):
            catalog._prefetch_channel_statuses(youtube, channel_ids)
        self.assertEqual(len(calls), 2, "must stop at the quota error, never attempting the third chunk")

    def test_non_quota_chunk_error_is_skipped_not_fatal(self):
        channel_ids = [f"UC_{i}" for i in range(50)] + ["UC_50"]
        youtube, calls = self._fake_client([
            _http_error(500, "backendError"),
            {"items": [_channel_item("UC_50", "PL_50", 1)]},
        ])
        result = catalog._prefetch_channel_statuses(youtube, channel_ids)
        self.assertEqual(len(calls), 2, "a non-quota failure must not stop later chunks")
        self.assertNotIn("UC_0", result, "the failed chunk's channels are simply absent, not (None, None)")
        self.assertEqual(result["UC_50"], ("PL_50", 1))


def _innertube_page(video_ids, next_token=None):
    """One InnerTube playlist page shaped like the real browse response."""
    items = [
        {
            "lockupViewModel": {
                "contentId": vid,
                "contentImage": {"thumbnailViewModel": {"overlays": []}},
                "metadata": {"lockupMetadataViewModel": {"title": {"content": f"Song {vid}"}}},
            }
        }
        for vid in video_ids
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
        pass

    def json(self):
        if self._payload == "malformed":
            raise catalog.requests.exceptions.JSONDecodeError("Expecting value", "{", 1)
        return self._payload


class _InnerTubeSession:
    """Serves page 1, then replays `continuation_pages` in order for page 2."""

    def __init__(self, continuation_pages):
        self._continuation_pages = list(continuation_pages)
        self.continuation_posts = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def post(self, url, json=None, headers=None, timeout=None):
        if "continuation" not in json:
            return _InnerTubeResponse(_innertube_page(["v1", "v2"], "tok_2"))
        self.continuation_posts += 1
        page = self._continuation_pages[min(self.continuation_posts, len(self._continuation_pages)) - 1]
        return _InnerTubeResponse(page)


class InnerTubePageRetryTest(unittest.TestCase):
    """One bad InnerTube page retries the same request instead of ending the channel's sync."""

    def _walk(self, continuation_pages, **kwargs):
        session = _InnerTubeSession(continuation_pages)
        with mock.patch.object(catalog.requests, "Session", return_value=session):
            try:
                return session, catalog._list_uploads_innertube("UC_big", set(), **kwargs)
            except catalog._InnerTubeListingError as err:
                return session, err

    def test_a_malformed_page_is_retried_and_the_walk_finishes(self):
        session, uploads = self._walk(["malformed", _innertube_page(["v3"])])
        self.assertEqual([u["video_id"] for u in uploads], ["v1", "v2", "v3"])
        self.assertEqual(session.continuation_posts, 2)

    def test_an_unrecognized_page_is_retried_and_the_walk_finishes(self):
        session, uploads = self._walk([{}, _innertube_page(["v3"])])
        self.assertEqual([u["video_id"] for u in uploads], ["v1", "v2", "v3"])
        self.assertEqual(session.continuation_posts, 2)

    def test_a_page_that_stays_malformed_stops_after_the_cap(self):
        session, err = self._walk(["malformed"])
        self.assertIsInstance(err, catalog._InnerTubeListingError)
        self.assertEqual(session.continuation_posts, catalog._INNERTUBE_PAGE_ATTEMPTS)

    def test_a_page_that_stays_unrecognized_stops_after_the_cap(self):
        session, err = self._walk([{}])
        self.assertIsInstance(err, catalog._InnerTubeListingError)
        self.assertIn("unrecognized continuation response on page 2", str(err))
        self.assertEqual(session.continuation_posts, catalog._INNERTUBE_PAGE_ATTEMPTS)


class InnerTubeListingCapTest(unittest.TestCase):
    """The playlist listing serves only the newest 20,000 uploads, so a full walk of a larger channel says so."""

    def _walk_output(self, upload_count, known=()):
        session = _InnerTubeSession([_innertube_page(["v3"])])
        buf = io.StringIO()
        with mock.patch.object(catalog.requests, "Session", return_value=session), redirect_stdout(buf):
            catalog._list_uploads_innertube("UC_big", set(known), upload_count=upload_count)
        return buf.getvalue()

    def test_a_full_walk_of_a_channel_past_the_cap_reports_the_shortfall(self):
        self.assertIn(
            "listed 3 of 39,676 uploads (playlist listing stops at the newest 20,000)",
            self._walk_output(39_676),
        )

    def test_a_channel_under_the_cap_reports_nothing(self):
        self.assertNotIn("listed", self._walk_output(15_000))

    def test_a_walk_that_stops_at_a_known_upload_reports_nothing(self):
        self.assertNotIn("listed", self._walk_output(39_676, known={"v2"}))


if __name__ == "__main__":
    unittest.main()
