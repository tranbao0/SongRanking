"""
Guards catalog.sync_videos's `genres` scope so `run.py sync --genre kpop`
restricts catalog sync to that genre instead of walking every tracked
channel.

No test reaches the network.
"""

import unittest
from unittest import mock

from .context import make_db, add_channel

from registry import catalog, db


class SyncVideosGenreScopeTest(unittest.TestCase):
    def setUp(self):
        self.conn = make_db(keep_open=True)
        self.addCleanup(self.conn.really_close)
        add_channel(self.conn, "UC_kpop", "kpop", "Kpop Act", "wikidata")
        add_channel(self.conn, "UC_jpop", "jpop", "Jpop Act", "wikidata")
        self.conn.commit()
        patcher = mock.patch.object(db, "get_connection", return_value=self.conn)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _sync(self, **kwargs):
        walked = []

        # sync_videos reads channel status from _prefetch_channel_statuses
        # (see catalog.py); this stub stands in for that batch.
        def _prefetch(youtube, channel_ids):
            walked.extend(channel_ids)
            return {cid: (f"PL_{cid}", 0) for cid in channel_ids}

        with mock.patch.object(catalog, "get_client", return_value=mock.Mock()), \
             mock.patch.object(catalog, "_prefetch_channel_statuses", side_effect=_prefetch):
            catalog.sync_videos(**kwargs)
        return walked

    def test_no_scope_walks_every_channel(self):
        self.assertEqual(set(self._sync()), {"UC_kpop", "UC_jpop"})

    def test_genres_narrows_to_that_genre_only(self):
        self.assertEqual(self._sync(genres=["kpop"]), ["UC_kpop"])

    def test_channel_ids_and_genres_intersect(self):
        self.assertEqual(self._sync(channel_ids=["UC_kpop", "UC_jpop"], genres=["jpop"]), ["UC_jpop"])


if __name__ == "__main__":
    unittest.main()
