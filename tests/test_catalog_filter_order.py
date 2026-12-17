"""
Guards the order catalog applies its filters in.

Every rejection that needs only a title has to happen before durations are
fetched, because durations cost a YouTube quota unit per 50 videos - the
same rate as walking the playlist. Getting the order wrong is invisible in
the output (the resulting set is identical either way) and only shows up
as quota burned on answers that are then discarded, which is why it is
pinned here rather than left to review.

No test reaches the network: the API client is stubbed.
"""

import unittest
from unittest import mock

from .context import make_db, add_channel, fake_gemini_assign_singles

from registry import catalog, db, song_grouping


class FilterOrderTest(unittest.TestCase):
    def setUp(self):
        self.conn = make_db(keep_open=True)
        self.addCleanup(self.conn.really_close)

        add_channel(self.conn, "UC_bts", "kpop", "BTS", "wikidata")
        add_channel(self.conn, "UC_broadcast", "kpop", "KBS WORLD TV", "manual")
        self.conn.execute(
            "UPDATE channels SET is_shared = 1, require_confirmed_artist = 1 "
            "WHERE channel_id = 'UC_broadcast'"
        )
        self.conn.commit()

        patcher = mock.patch.object(db, "get_connection", return_value=self.conn)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _run_sync(self, uploads):
        """Sync the broadcast channel with `uploads`, returning fetched duration IDs."""
        fetched = []

        def _fake_details(youtube, video_ids):
            fetched.extend(video_ids)
            return {vid: {"duration": 200, "tags": []} for vid in video_ids}  # all inside the MV window

        with mock.patch.object(catalog, "get_client", return_value=mock.Mock()), \
             mock.patch.object(catalog, "_prefetch_channel_statuses",
                               return_value={"UC_broadcast": ("PL_x", 9999)}), \
             mock.patch.object(catalog, "_list_new_uploads", return_value=uploads), \
             mock.patch.object(catalog, "_fetch_video_details", side_effect=_fake_details), \
             mock.patch.object(song_grouping, "call_gemini", fake_gemini_assign_singles):
            catalog.sync_videos(["UC_broadcast"])
        return fetched

    @staticmethod
    def _upload(video_id, title):
        return {"video_id": video_id, "title": title, "published_at": "2024-01-01T00:00:00Z"}

    def test_durations_not_fetched_for_titles_without_a_confirmed_artist(self):
        """
        The expensive case: a broadcast archive where most uploads name no
        tracked artist. That check is pure text and must precede the spend.
        """
        uploads = [
            self._upload("keep", "BTS - Dynamite Official MV"),
            self._upload("news", "KBS News Today Full Episode"),
            self._upload("other", "Untracked Artist Song Official MV"),
            self._upload("drama", "Korean Drama Highlight Clip"),
            self._upload("talk", "Talk Show Special Guest"),
        ]
        fetched = self._run_sync(uploads)
        self.assertEqual(fetched, ["keep"])

    def test_durations_not_fetched_for_blocklisted_titles(self):
        uploads = [
            self._upload("keep", "BTS - Dynamite Official MV"),
            self._upload("comp", "BTS Best Of Compilation"),
            self._upload("teaser", "BTS - Dynamite Teaser"),
        ]
        self.assertEqual(self._run_sync(uploads), ["keep"])

    def test_surviving_videos_are_still_duration_checked(self):
        """Pre-filtering must not let a too-short clip through."""
        uploads = [self._upload("short", "BTS - Dynamite Official MV")]
        with mock.patch.object(catalog, "get_client", return_value=mock.Mock()), \
             mock.patch.object(catalog, "_prefetch_channel_statuses",
                               return_value={"UC_broadcast": ("PL_x", 9999)}), \
             mock.patch.object(catalog, "_list_new_uploads", return_value=uploads), \
             mock.patch.object(catalog, "_fetch_video_details", return_value={"short": {"duration": 5, "tags": []}}), \
             mock.patch.object(song_grouping, "call_gemini", fake_gemini_assign_singles):
            catalog.sync_videos(["UC_broadcast"])

        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0], 0)

    def test_blocklisted_titles_are_recorded_as_rejected_not_a_video(self):
        """
        A blocked title (teaser, making-of, behind-the-scenes, ...) never
        becomes a `videos` row at all - it's recorded in rejected_videos
        instead, so it can never count as its own chart entry and can never
        be picked up by regroup.py's "song_id IS NULL" query, while its
        video_id still stops a later sync's pagination from walking past it
        again (see the comment on `blocked`/`rejected` in sync_videos).
        """
        uploads = [
            self._upload("keep", "BTS - Dynamite Official MV"),
            self._upload("teaser", "BTS - Dynamite Teaser"),
            self._upload("making", "BTS Dynamite MV Making Video"),
        ]
        self._run_sync(uploads)

        video_ids = {r["video_id"] for r in self.conn.execute("SELECT video_id FROM videos").fetchall()}
        self.assertEqual(video_ids, {"keep"})

        rejected_ids = {
            r["video_id"] for r in self.conn.execute("SELECT video_id FROM rejected_videos").fetchall()
        }
        self.assertEqual(rejected_ids, {"teaser", "making"})
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM songs").fetchone()[0], 1)

    def test_the_kept_video_is_actually_stored(self):
        self._run_sync([self._upload("keep", "BTS - Dynamite Official MV")])
        rows = self.conn.execute("SELECT video_id, channel_id FROM videos").fetchall()
        self.assertEqual([(r["video_id"], r["channel_id"]) for r in rows], [("keep", "UC_broadcast")])

    def test_new_song_anchors_to_the_confirmed_artists_own_channel(self):
        """
        What makes an aggregator worth cataloguing: its uploads seed songs
        that the artist's own channel later joins instead of duplicating.
        """
        self._run_sync([self._upload("keep", "BTS - Dynamite Official MV")])
        song = self.conn.execute("SELECT channel_id FROM songs").fetchone()
        self.assertEqual(song["channel_id"], "UC_bts")
        # ...and that anchor is now visible when UC_bts itself syncs.
        self.assertEqual(
            {r["video_id"] for r in catalog._existing_videos(self.conn, "UC_bts")}, {"keep"}
        )


class SharedGateAndBoundedSyncTest(unittest.TestCase):
    def setUp(self):
        self.conn = make_db(keep_open=True)
        self.addCleanup(self.conn.really_close)

        add_channel(self.conn, "UC_bts", "kpop", "BTS", "wikidata")
        add_channel(self.conn, "UC_dist", "kpop", "Stone Music Entertainment", "manual")
        add_channel(self.conn, "UC_gated", "kpop", "KBS WORLD TV", "manual")
        self.conn.execute(
            "UPDATE channels SET is_shared = 1, require_confirmed_artist = 0 WHERE channel_id = 'UC_dist'"
        )
        self.conn.execute(
            "UPDATE channels SET is_shared = 1, require_confirmed_artist = 1 WHERE channel_id = 'UC_gated'"
        )
        self.conn.commit()

        patcher = mock.patch.object(db, "get_connection", return_value=self.conn)
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def _playlist_client(pages):
        calls = []

        def _list(part=None, playlistId=None, maxResults=50, pageToken=None):
            calls.append((playlistId, pageToken))
            page = pages[(playlistId, pageToken)]
            return mock.Mock(execute=mock.Mock(return_value=page))

        youtube = mock.Mock()
        youtube.playlistItems.return_value.list = _list
        return youtube, calls

    @staticmethod
    def _item(video_id, title, published_at):
        return {
            "snippet": {
                "resourceId": {"videoId": video_id},
                "title": title,
                "publishedAt": published_at,
            }
        }

    def test_open_shared_distributor_admits_unmatched_mvs_and_anchors_confirmed_artists(self):
        uploads = [
            {"video_id": "known_art", "title": "BTS - Dynamite Official MV", "published_at": "2026-11-25T00:00:00Z"},
            {"video_id": "new_art", "title": "LATENCY - STUPID Official MV", "published_at": "2026-11-24T00:00:00Z"},
            {"video_id": "teaser", "title": "LATENCY - STUPID Teaser", "published_at": "2026-11-23T00:00:00Z"},
        ]
        fetched = []

        def _fake_details(youtube, video_ids):
            fetched.extend(video_ids)
            return {vid: {"duration": 200, "tags": []} for vid in video_ids}

        with mock.patch.object(catalog, "get_client", return_value=mock.Mock()), \
             mock.patch.object(catalog, "_prefetch_channel_statuses",
                               return_value={"UC_dist": ("PL_dist", 10)}), \
             mock.patch.object(catalog, "_list_new_uploads", return_value=uploads), \
             mock.patch.object(catalog, "_fetch_video_details", side_effect=_fake_details), \
             mock.patch.object(song_grouping, "call_gemini", side_effect=AssertionError("AI must not run")):
            added = catalog.sync_videos(["UC_dist"], use_ai=False)

        self.assertEqual(added, 2)
        self.assertEqual(fetched, ["known_art", "new_art"])
        anchors = dict(self.conn.execute(
            "SELECT v.video_id, s.channel_id FROM videos v JOIN songs s ON s.song_id = v.song_id"
        ))
        self.assertEqual(anchors, {"known_art": "UC_bts", "new_art": "UC_dist"})

    def test_gated_shared_channel_rejects_partial_name_and_song_title_collisions_pre_duration(self):
        for cid, name in (
            ("UC_taeyang", "Taeyang"),
            ("UC_cl", "CL"),
            ("UC_rain", "Rain"),
            ("UC_triples", "TripleS"),
            ("UC_rescene", "Rescene"),
            ("UC_lsf", "LE SSERAFIM"),
            ("UC_stayc", "STAYC"),
            ("UC_txt", "Tomorrow X Together"),
        ):
            add_channel(self.conn, cid, "kpop", name, "wikidata")
        self.conn.commit()

        uploads = [
            {"video_id": "false_taeyang", "title": "MV | 김태양 (TaeYang Kim) - Rather Be Alone", "published_at": "2026-12-01T00:00:00Z"},
            {"video_id": "false_cl", "title": "[MV] 아륜 (A Ryun) - cl♡ver | Official Music Video", "published_at": "2026-12-01T00:00:00Z"},
            {"video_id": "false_with", "title": "A Ryun - Dancing With Rain Official MV", "published_at": "2026-12-01T00:00:00Z"},
            {"video_id": "false_by", "title": "A Ryun - Down by Rain Official MV", "published_at": "2026-12-01T00:00:00Z"},
            {"video_id": "false_slash", "title": "A Ryun / Rain - Official Music Video", "published_at": "2026-12-01T00:00:00Z"},
            {"video_id": "real_triples", "title": "MV | 서다현 (tripleS) - Like You | 러브 와이파이 궁 OST Part.1", "published_at": "2026-12-02T00:00:00Z"},
            {"video_id": "real_credit", "title": "[MV] HANHAE(한해), Moon Se Yoon(문세윤) _ Love Again (feat. 제나 of RESCENE)", "published_at": "2026-12-02T00:00:00Z"},
            {"video_id": "real_unquoted", "title": "LE SSERAFIM FEARLESS OFFICIAL M/V", "published_at": "2026-12-02T00:00:00Z"},
            {"video_id": "real_kbs", "title": "[🌈Color Coded Lyric] BEBE - STAYC ステイシー 스테이씨 | KBS WORLD TV", "published_at": "2026-12-02T00:00:00Z"},
            {"video_id": "real_stage", "title": "'Guilty - YEONJUN' stage @ PRESENT X TOGETHER | T:TIME | TXT", "published_at": "2026-12-02T00:00:00Z"},
        ]
        fetched = []

        def _fake_details(youtube, video_ids):
            fetched.extend(video_ids)
            return {vid: {"duration": 200, "tags": []} for vid in video_ids}

        with mock.patch.object(catalog, "get_client", return_value=mock.Mock()), \
             mock.patch.object(catalog, "_prefetch_channel_statuses",
                               return_value={"UC_gated": ("PL_gated", 10)}), \
             mock.patch.object(catalog, "_list_new_uploads", return_value=uploads), \
             mock.patch.object(catalog, "_fetch_video_details", side_effect=_fake_details), \
             mock.patch.object(song_grouping, "call_gemini", side_effect=AssertionError("AI must not run")):
            added = catalog.sync_videos(["UC_gated"], use_ai=False)

        expected_ids = ["real_triples", "real_credit", "real_unquoted", "real_kbs", "real_stage"]
        self.assertEqual(added, 5)
        self.assertEqual(fetched, expected_ids)
        video_ids = {r["video_id"] for r in self.conn.execute("SELECT video_id FROM videos")}
        self.assertEqual(video_ids, set(expected_ids))

    def test_list_new_uploads_stops_at_published_after_and_validates_date(self):
        pages = {
            ("PL_a", None): {
                "items": [
                    self._item("v1", "Song 1 Official MV", "2026-11-20T00:00:00Z"),
                    self._item("v2", "Song 2 Official MV", "2026-11-15T00:00:00Z"),
                    self._item("v3", "Song 3 Official MV", "2026-11-14T23:59:59Z"),
                ],
                "nextPageToken": "p2",
            },
        }
        youtube, calls = self._playlist_client(pages)
        uploads = catalog._list_new_uploads(youtube, "PL_a", set(), published_after="2026-11-15")
        self.assertEqual([u["video_id"] for u in uploads], ["v1", "v2"])
        self.assertEqual(calls, [("PL_a", None)])

        for bad in ("2026/11/15", "2026-02-30", "2026-1-5", "not-a-date"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                catalog._list_new_uploads(youtube, "PL_a", set(), published_after=bad)

        with mock.patch.object(catalog, "get_client", side_effect=AssertionError("must validate upfront")), \
             self.assertRaises(ValueError):
            catalog.sync_videos(["UC_dist"], published_after="2026/11/15")

    def test_published_after_backfills_open_shared_channels_past_known_ids_and_count(self):
        self.conn.execute(
            "UPDATE channels SET last_known_video_count = 100 WHERE channel_id IN ('UC_bts', 'UC_dist', 'UC_gated')"
        )
        self.conn.execute(
            "INSERT INTO videos (video_id, channel_id, title, url, published_at, discovered_at, song_id) "
            "VALUES ('already_known', 'UC_dist', 'BTS - Known Official MV', "
            "'https://www.youtube.com/watch?v=already_known', '2026-11-20T00:00:00Z', '2026-11-20', NULL)"
        )
        self.conn.commit()

        pages = {
            ("PL_dist", None): {
                "items": [
                    self._item("already_known", "BTS - Known Official MV", "2026-11-20T00:00:00Z"),
                    self._item("missed_mv", "New Act - Fresh Official MV", "2026-11-18T00:00:00Z"),
                ],
                "nextPageToken": "p2",
            },
            ("PL_dist", "p2"): {
                "items": [
                    self._item("too_old", "Old Act - Old Official MV", "2026-11-14T00:00:00Z"),
                ],
            },
        }
        youtube, calls = self._playlist_client(pages)
        statuses = {
            "UC_bts": ("PL_bts", 100),
            "UC_dist": ("PL_dist", 100),
            "UC_gated": ("PL_gated", 100),
        }

        with mock.patch.object(catalog, "get_client", return_value=youtube), \
             mock.patch.object(catalog, "_prefetch_channel_statuses", return_value=statuses), \
             mock.patch.object(catalog, "_fetch_video_details",
                               side_effect=lambda yt, ids: {vid: {"duration": 200, "tags": []} for vid in ids}), \
             mock.patch.object(song_grouping, "call_gemini", side_effect=AssertionError("AI must not run")):
            added = catalog.sync_videos(published_after="2026-11-15", use_ai=False)

        self.assertEqual(added, 1)
        self.assertEqual(calls, [("PL_dist", None), ("PL_dist", "p2")])
        video_ids = {r["video_id"] for r in self.conn.execute("SELECT video_id FROM videos")}
        self.assertEqual(video_ids, {"already_known", "missed_mv"})

    def test_published_after_keeps_stop_on_known_for_artist_and_gated_shared_channels(self):
        self.conn.execute(
            "INSERT INTO videos (video_id, channel_id, title, url, published_at, discovered_at, song_id) VALUES "
            "('known_artist', 'UC_bts', 'BTS - Known Official MV', "
            "'https://www.youtube.com/watch?v=known_artist', '2026-11-20T00:00:00Z', '2026-11-20', NULL), "
            "('known_gated', 'UC_gated', 'BTS - Gated Official MV', "
            "'https://www.youtube.com/watch?v=known_gated', '2026-11-20T00:00:00Z', '2026-11-20', NULL)"
        )
        self.conn.commit()

        pages = {
            ("PL_bts", None): {
                "items": [
                    self._item("known_artist", "BTS - Known Official MV", "2026-11-20T00:00:00Z"),
                    self._item("behind_known_artist", "BTS - Older Official MV", "2026-11-18T00:00:00Z"),
                ],
            },
            ("PL_gated", None): {
                "items": [
                    self._item("known_gated", "BTS - Gated Official MV", "2026-11-20T00:00:00Z"),
                    self._item("behind_known_gated", "BTS - Older Gated Official MV", "2026-11-18T00:00:00Z"),
                ],
            },
        }
        youtube, calls = self._playlist_client(pages)
        statuses = {"UC_bts": ("PL_bts", 101), "UC_gated": ("PL_gated", 101)}

        with mock.patch.object(catalog, "get_client", return_value=youtube), \
             mock.patch.object(catalog, "_prefetch_channel_statuses", return_value=statuses), \
             mock.patch.object(catalog, "_fetch_video_details", return_value={}), \
             mock.patch.object(song_grouping, "call_gemini", side_effect=AssertionError("AI must not run")):
            added = catalog.sync_videos(["UC_bts", "UC_gated"], published_after="2026-11-15", use_ai=False)

        self.assertEqual(added, 0)
        self.assertEqual(calls, [("PL_bts", None), ("PL_gated", None)])

    def test_manual_video_sync_respects_use_ai_false(self):
        add_channel(self.conn, "UC_pin", "kpop", "Studio", "manual_video")
        self.conn.commit()
        pinned = [{"video_id": "pin1", "channel_id": "UC_pin", "genre": "kpop", "display_name": "Pinned"}]
        youtube = mock.Mock()
        youtube.videos.return_value.list.return_value.execute.return_value = {
            "items": [{
                "id": "pin1",
                "snippet": {"title": "Artist - Pinned Song", "publishedAt": "2026-11-25T00:00:00Z"},
            }]
        }

        with mock.patch.object(catalog, "get_client", return_value=youtube), \
             mock.patch.object(catalog.discovery, "manual_videos", return_value=pinned), \
             mock.patch.object(catalog.api_budget, "record_youtube_units"), \
             mock.patch.object(song_grouping, "call_gemini", side_effect=AssertionError("AI must not run")):
            added = catalog.sync_videos(["UC_pin"], use_ai=False)

        self.assertEqual(added, 1)

    def test_excluded_artists_on_shared_channel_are_rejected_before_duration_fetch(self):
        uploads = [
            {
                "video_id": "excl_en_ko",
                "title": "[MV] Bancha Bara(반차바라) - Worked on My Machine(내 로컬에선 됐는데)",
                "published_at": "2026-12-02T03:00:13Z",
            },
            {
                "video_id": "excl_ko",
                "title": "반차바라 - 새 노래 Official MV",
                "published_at": "2026-12-02T04:00:00Z",
            },
            {
                "video_id": "excl_banderous",
                "title": "[MV] BANDEROUS(밴더러스) - Track Official MV",
                "published_at": "2026-12-02T04:15:00Z",
            },
            {
                "video_id": "excl_banderous_ko",
                "title": "밴더러스 - 노래 Official MV",
                "published_at": "2026-12-02T04:20:00Z",
            },
            {
                "video_id": "excl_sentimental",
                "title": "SENTIMENTAL SQUAD(감성단속반) - Track Official MV",
                "published_at": "2026-12-02T04:30:00Z",
            },
            {
                "video_id": "excl_sentimental_ko",
                "title": "감성단속반 - 노래 Official MV",
                "published_at": "2026-12-02T04:35:00Z",
            },
            {
                "video_id": "excl_bara",
                "title": "BARA - 광명진언 Mantra of Light (Jazz Ver.) Official M/V",
                "published_at": "2026-12-02T05:00:00Z",
            },
            {
                "video_id": "keep_bara_bam",
                "title": "[MV] OH MY GIRL(오마이걸) _ Bara Bam(바라밤)",
                "published_at": "2026-12-02T05:30:00Z",
            },
            {
                "video_id": "keep_bara_pipe",
                "title": "[MV] OH MY GIRL | Bara Bam",
                "published_at": "2026-12-02T05:35:00Z",
            },
            {
                "video_id": "keep_bara_space",
                "title": "[MV] OH MY GIRL Bara Bam",
                "published_at": "2026-12-02T05:40:00Z",
            },
            {
                "video_id": "keep_bts",
                "title": "BTS - Dynamite Official MV",
                "published_at": "2026-12-02T06:00:00Z",
            },
        ]
        fetched = []

        def _fake_details(youtube, video_ids):
            fetched.extend(video_ids)
            return {
                vid: {"duration": 200, "tags": [], "contains_synthetic_media": False}
                for vid in video_ids
            }

        with mock.patch.object(catalog, "get_client", return_value=mock.Mock()), \
             mock.patch.object(catalog, "_prefetch_channel_statuses",
                               return_value={"UC_dist": ("PL_dist", 20)}), \
             mock.patch.object(catalog, "_list_new_uploads", return_value=uploads), \
             mock.patch.object(catalog, "_fetch_video_details", side_effect=_fake_details), \
             mock.patch.object(song_grouping, "call_gemini", side_effect=AssertionError("AI must not run")):
            added = catalog.sync_videos(["UC_dist"], use_ai=False)

        self.assertEqual(added, 4)
        self.assertEqual(fetched, ["keep_bara_bam", "keep_bara_pipe", "keep_bara_space", "keep_bts"])
        video_ids = {r["video_id"] for r in self.conn.execute("SELECT video_id FROM videos")}
        self.assertEqual(video_ids, {"keep_bara_bam", "keep_bara_pipe", "keep_bara_space", "keep_bts"})
        rejected_ids = {r["video_id"] for r in self.conn.execute("SELECT video_id FROM rejected_videos")}
        self.assertEqual(
            rejected_ids,
            {
                "excl_en_ko", "excl_ko", "excl_banderous", "excl_banderous_ko",
                "excl_sentimental", "excl_sentimental_ko", "excl_bara",
            },
        )

    def test_synthetic_media_and_ai_tagged_uploads_are_rejected_into_rejected_videos(self):
        uploads = [
            {"video_id": "clean_mv", "title": "BTS - Dynamite Official MV", "published_at": "2026-12-02T00:00:00Z"},
            {"video_id": "synth_mv", "title": "Act A - Synthetic Official MV", "published_at": "2026-12-02T01:00:00Z"},
            {"video_id": "suno_tag", "title": "Act B - Tagged Official MV", "published_at": "2026-12-02T02:00:00Z"},
            {"video_id": "ko_tag", "title": "Act D - Korean Tagged Official MV", "published_at": "2026-12-02T02:30:00Z"},
            {"video_id": "desc_ai", "title": "Act E - Disclosed Official MV", "published_at": "2026-12-02T02:45:00Z"},
            {"video_id": "ai_title", "title": "Act C - Song AI MV", "published_at": "2026-12-02T03:00:00Z"},
        ]
        fetched = []

        def _fake_details(youtube, video_ids):
            fetched.extend(video_ids)
            return {
                "clean_mv": {"duration": 200, "tags": ["kpop"], "contains_synthetic_media": False, "description": ""},
                "synth_mv": {"duration": 200, "tags": [], "contains_synthetic_media": True, "description": ""},
                "suno_tag": {"duration": 200, "tags": ["Suno"], "contains_synthetic_media": False, "description": ""},
                "ko_tag": {"duration": 200, "tags": ["수노"], "contains_synthetic_media": False, "description": ""},
                "desc_ai": {
                    "duration": 200, "tags": [], "contains_synthetic_media": False,
                    "description": "이 곡은 수노(Suno)로 만들었고 직접 편집했습니다.",
                },
            }

        with mock.patch.object(catalog, "get_client", return_value=mock.Mock()), \
             mock.patch.object(catalog, "_prefetch_channel_statuses",
                               return_value={"UC_dist": ("PL_dist", 25)}), \
             mock.patch.object(catalog, "_list_new_uploads", return_value=uploads), \
             mock.patch.object(catalog, "_fetch_video_details", side_effect=_fake_details), \
             mock.patch.object(song_grouping, "call_gemini", side_effect=AssertionError("AI must not run")):
            added = catalog.sync_videos(["UC_dist"], use_ai=False)

        self.assertEqual(added, 1)
        self.assertEqual(fetched, ["clean_mv", "synth_mv", "suno_tag", "ko_tag", "desc_ai"])
        video_ids = {r["video_id"] for r in self.conn.execute("SELECT video_id FROM videos")}
        self.assertEqual(video_ids, {"clean_mv"})
        rejected_ids = {r["video_id"] for r in self.conn.execute("SELECT video_id FROM rejected_videos")}
        self.assertEqual(rejected_ids, {"synth_mv", "suno_tag", "ko_tag", "desc_ai", "ai_title"})


if __name__ == "__main__":
    unittest.main()


class ExcludedSongPrefilterTest(unittest.TestCase):
    def test_dupamo_titles_in_both_scripts_and_listed_ids_on_any_channel_are_blocked(self):
        index = catalog._excluded_artist_index("kpop")
        shared = {"display_name": "1theK", "is_shared": 1, "require_confirmed_artist": 0, "genre": "kpop"}
        own = {**shared, "display_name": "GLINK", "is_shared": 0}
        uploads = [
            {"video_id": "unseen_both", "title": "[MV] DUPAMO(듀파모) _ Snow Song(눈 노래)"},
            {"video_id": "unseen_latin", "title": "[MV] DUPAMO _ Snow Song"},
            {"video_id": "unseen_hangul", "title": "[MV] 듀파모 _ 눈 노래"},
            {"video_id": "control", "title": "[MV] OH MY GIRL(오마이걸) _ Bara Bam(바라밤)"},
        ]
        kept, blocked = catalog._prefilter_uploads(shared, uploads, None, index)
        self.assertEqual([u["video_id"] for u in kept], ["control"])
        self.assertEqual([u["video_id"] for u in blocked], ["unseen_both", "unseen_latin", "unseen_hangul"])

        listed = [
            {"video_id": "ECsHFtx7oO4", "title": "GLINK (글링크) - Glow Connection Official M/V"},
            {"video_id": "unlisted", "title": "GLINK (글링크) - Bed Galaxy Official M/V"},
        ]
        kept, blocked = catalog._prefilter_uploads(
            own, listed, None, index, excluded_ids=catalog.discovery.excluded_song_ids("kpop"),
        )
        self.assertEqual([u["video_id"] for u in kept], ["unlisted"])
        self.assertEqual([(u["video_id"], u["reason"]) for u in blocked], [("ECsHFtx7oO4", "metadata")])
