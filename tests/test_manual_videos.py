"""
Guards the manual-video pinning path (discovery.py's `<genre>_manual_videos.yaml`
and catalog.py's `_sync_manual_video_channel`), which tracks an individual
song on a channel that is mostly another genre - a movie studio or a
late-night show - without adopting that channel's whole upload history via
`<genre>_manual.yaml`.

No test reaches the network.
"""

import unittest
from unittest import mock

from .context import make_db, add_channel, add_video, fake_gemini_assign_singles

from registry import catalog, db, discovery, song_grouping
from shared import api_budget


class ManualVideosParsingTest(unittest.TestCase):
    def test_parses_entries_with_genre_and_default_display_name(self):
        entries = [
            {"video_id": "vid1", "channel_id": "UC_studio", "display_name": "Song A"},
            {"video_id": "vid2", "channel_id": "UC_studio"},
        ]
        with mock.patch.object(discovery, "_load_yaml_list", return_value=entries):
            result = discovery.manual_videos("kpop")
        self.assertEqual(result, [
            {
                "video_id": "vid1", "channel_id": "UC_studio", "genre": "kpop", "display_name": "Song A",
                "artist": None, "anchor_channel_id": None, "channel_display_name": None,
            },
            {
                "video_id": "vid2", "channel_id": "UC_studio", "genre": "kpop", "display_name": "vid2",
                "artist": None, "anchor_channel_id": None, "channel_display_name": None,
            },
        ])

    def test_parses_optional_metadata_and_strips_blanks(self):
        entries = [
            {
                "video_id": "vid1",
                "channel_id": "UC_collab",
                "display_name": "Collab Song",
                "artist": "  Rosé  ",
                "anchor_channel_id": "  UC_rose  ",
                "channel_display_name": "  Bruno Mars  ",
            },
            {
                "video_id": "vid2",
                "channel_id": "UC_collab",
                "artist": "   ",
                "anchor_channel_id": "",
                "channel_display_name": " ",
            },
        ]
        with mock.patch.object(discovery, "_load_yaml_list", return_value=entries):
            result = discovery.manual_videos("kpop")
        self.assertEqual(result, [
            {
                "video_id": "vid1",
                "channel_id": "UC_collab",
                "genre": "kpop",
                "display_name": "Collab Song",
                "artist": "Rosé",
                "anchor_channel_id": "UC_rose",
                "channel_display_name": "Bruno Mars",
            },
            {
                "video_id": "vid2",
                "channel_id": "UC_collab",
                "genre": "kpop",
                "display_name": "vid2",
                "artist": None,
                "anchor_channel_id": None,
                "channel_display_name": None,
            },
        ])

    def test_no_file_yields_no_entries(self):
        with mock.patch.object(discovery, "_load_yaml_list", return_value=[]):
            self.assertEqual(discovery.manual_videos("kpop"), [])

    def test_real_kpop_manual_videos_yaml_has_unique_ids_and_collaborator_entries(self):
        entries = discovery.manual_videos("kpop")
        ids = [entry["video_id"] for entry in entries]
        self.assertEqual(len(ids), len(set(ids)))

        by_id = {entry["video_id"]: entry for entry in entries}
        expected = {
            "f1r0XZLNlGQ": ("UC0WP5P-ufpRfjbNrmOWwLBQ", "The Weeknd", "Jennie"),
            "Mx92lTYxrJQ": ("UCF_fDSgPpBQuh1MsUTgIARQ", "TheWeekndVEVO", "Jennie"),
            "9B_Fbnx6Ewg": ("UC0WP5P-ufpRfjbNrmOWwLBQ", "The Weeknd", "Jennie"),
            "UOxkGD8qRB4": ("UC2t5bjwHdUX4vM2g8TRDq5g", "League of Legends", None),
            "p9oDlvOV3qs": ("UC2t5bjwHdUX4vM2g8TRDq5g", "League of Legends", None),
            "3VTkBuxU4yk": ("UC2t5bjwHdUX4vM2g8TRDq5g", "League of Legends", None),
            "IwzkfMmNMpM": ("UCpcTrCXblq78GZrTUTLWeBw", "FIFA", "BTS"),
            "Jm29kLeWqDA": ("UCpcTrCXblq78GZrTUTLWeBw", "FIFA", "BTS"),
            "jEdfjuG0Fx4": ("UCLkAepWjdylmXSltofFvsYQ", None, "BTS"),
            "a7GITgqwDVg": ("UCwppdrjsBPAZg5_cUwQjfMQ", "Charlie Puth", "BTS"),
            "6_tpVzBhIII": ("UCwppdrjsBPAZg5_cUwQjfMQ", "Charlie Puth", "BTS"),
            "aJ3_PzuU_jY": ("UCwppdrjsBPAZg5_cUwQjfMQ", "Charlie Puth", "BTS"),
            "WNQketqy7cE": ("UCwppdrjsBPAZg5_cUwQjfMQ", "Charlie Puth", "BTS"),
            "3YqPKLZF_WU": ("UCDPM_n1atn2ijUwHd0NNRQw", "Coldplay", "BTS"),
            "bZYPI4mYwhw": ("UCDPM_n1atn2ijUwHd0NNRQw", "Coldplay", "BTS"),
            "9L3aw9PfDpw": ("UCDPM_n1atn2ijUwHd0NNRQw", "Coldplay", "BTS"),
            "fQQsvUGXEY4": ("UCDPM_n1atn2ijUwHd0NNRQw", "Coldplay", "BTS"),
            "HwRozlhZeIU": ("UCDPM_n1atn2ijUwHd0NNRQw", "Coldplay", "BTS"),
            "0mTgbA-B0VI": ("UCDPM_n1atn2ijUwHd0NNRQw", "Coldplay", "BTS"),
            "f1mKf7mjLgo": ("UCDPM_n1atn2ijUwHd0NNRQw", "Coldplay", "BTS"),
            "AnBP4sqp5MM": ("UCDPM_n1atn2ijUwHd0NNRQw", "Coldplay", "BTS"),
            "THpDRLWaL-I": ("UCDPM_n1atn2ijUwHd0NNRQw", "Coldplay", "BTS"),
            "S4_cMv5UcYg": ("UCDPM_n1atn2ijUwHd0NNRQw", "Coldplay", "BTS"),
            "O32dCVY15oo": ("UCDPM_n1atn2ijUwHd0NNRQw", "Coldplay", "BTS"),
            "8W8NIGKpGoQ": ("UCDPM_n1atn2ijUwHd0NNRQw", "Coldplay", "BTS"),
            "AX3Bsiq-13k": ("UC-J-KZfRV8c13fOCkhXdLiQ", "Dua Lipa", "Blackpink"),
            "jubpICnlc-Q": ("UC1oPBUWifc0QOOY8DEKhLuQ", "avex", "Blackpink"),
            "tJXPfNDVF4I": ("UCGkSXL5saM8y3VvJD_PdMFQ", "DJSnakeVEVO", "Lisa"),
        }
        self.assertEqual(len(expected), 28)
        for vid, (cid, chan_name, artist) in expected.items():
            with self.subTest(video_id=vid):
                self.assertIn(vid, by_id)
                entry = by_id[vid]
                self.assertEqual(entry["channel_id"], cid)
                self.assertEqual(entry["channel_display_name"], chan_name)
                self.assertEqual(entry["artist"], artist)


class DiscoverGenrePinnedChannelTest(unittest.TestCase):
    def _pinned(self, video_id="vid1", channel_id="UC_studio"):
        return [{"video_id": video_id, "channel_id": channel_id, "genre": "kpop", "display_name": "Song A"}]

    def test_a_pinned_videos_channel_gets_a_manual_video_placeholder(self):
        with mock.patch.object(discovery, "manual_videos", return_value=self._pinned()), \
             mock.patch.object(discovery.wikidata, "discover_channels", return_value=[]), \
             mock.patch.object(discovery, "_manual_channels", return_value=[]), \
             mock.patch.object(discovery, "_excluded_channel_ids", return_value=set()):
            result = discovery.discover_genre("kpop")
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["channel_id"], "UC_studio")
        self.assertEqual(result[0]["source"], "manual_video")

    def test_a_fully_tracked_channel_is_not_downgraded_to_a_placeholder(self):
        """
        A channel already tracked via Wikidata or the full manual yaml
        already reaches the pinned video through its normal walk, so the
        fuller entry (and its real source) must win.
        """
        full_entry = {
            "channel_id": "UC_studio", "genre": "kpop", "display_name": "Real Artist",
            "source": "wikidata", "source_ref": "Q1", "added_date": "2026-01-01",
        }
        with mock.patch.object(discovery, "manual_videos", return_value=self._pinned()), \
             mock.patch.object(discovery.wikidata, "discover_channels", return_value=[full_entry]), \
             mock.patch.object(discovery, "_manual_channels", return_value=[]), \
             mock.patch.object(discovery, "_excluded_channel_ids", return_value=set()):
            result = discovery.discover_genre("kpop")
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["source"], "wikidata")

    def test_excluding_a_pinned_channel_still_works(self):
        with mock.patch.object(discovery, "manual_videos", return_value=self._pinned()), \
             mock.patch.object(discovery.wikidata, "discover_channels", return_value=[]), \
             mock.patch.object(discovery, "_manual_channels", return_value=[]), \
             mock.patch.object(discovery, "_excluded_channel_ids", return_value={"UC_studio"}):
            result = discovery.discover_genre("kpop")
        self.assertEqual(result, [])

    def test_explicit_channel_display_name_wins_even_on_later_entry(self):
        pinned = [
            {"video_id": "vid1", "channel_id": "UC_studio", "genre": "kpop", "display_name": "HUNTR/X - Golden"},
            {
                "video_id": "vid2",
                "channel_id": "UC_studio",
                "genre": "kpop",
                "display_name": "HUNTR/X - Takedown",
                "channel_display_name": "Sony Pictures Animation",
            },
            {
                "video_id": "vid3",
                "channel_id": "UC_studio",
                "genre": "kpop",
                "display_name": "Saja Boys - Soda Pop",
                "channel_display_name": "Later Override Ignored",
            },
        ]
        with mock.patch.object(discovery, "manual_videos", return_value=pinned), \
             mock.patch.object(discovery.wikidata, "discover_channels", return_value=[]), \
             mock.patch.object(discovery, "_manual_channels", return_value=[]), \
             mock.patch.object(discovery, "_excluded_channel_ids", return_value=set()):
            result = discovery.discover_genre("kpop")
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["display_name"], "Sony Pictures Animation")

    def test_omitting_channel_display_name_preserves_pinned_video_fallback(self):
        pinned = [
            {"video_id": "vid1", "channel_id": "UC_studio", "genre": "kpop", "display_name": "Song A"},
            {"video_id": "vid2", "channel_id": "UC_studio", "genre": "kpop", "display_name": "Song B"},
        ]
        with mock.patch.object(discovery, "manual_videos", return_value=pinned), \
             mock.patch.object(discovery.wikidata, "discover_channels", return_value=[]), \
             mock.patch.object(discovery, "_manual_channels", return_value=[]), \
             mock.patch.object(discovery, "_excluded_channel_ids", return_value=set()):
            result = discovery.discover_genre("kpop")
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["display_name"], "Song A (pinned video only)")


class _FakeVideosResource:
    """Mimics youtube.videos() for a fixed id->snippet map."""

    def __init__(self, snippets: dict[str, dict]):
        self._snippets = snippets

    def list(self, part, id):
        ids = id.split(",")
        items = [{"id": vid, "snippet": self._snippets[vid]} for vid in ids if vid in self._snippets]
        return mock.Mock(execute=lambda: {"items": items})


def _fake_youtube(snippets: dict[str, dict]):
    return mock.Mock(videos=mock.Mock(return_value=_FakeVideosResource(snippets)))


class SyncManualVideoChannelTest(unittest.TestCase):
    def setUp(self):
        self.conn = make_db(keep_open=True)
        self.addCleanup(self.conn.really_close)
        add_channel(self.conn, "UC_studio", "kpop", "Some Movie Studio", "manual_video")
        self.conn.commit()

        # Must not depend on real accumulated daily quota on disk (see
        # api_budget.USAGE_FILE) - every other sync test avoids this by
        # mocking out the caller that would touch it; this one calls
        # _sync_manual_video_channel directly, which records real usage.
        patcher = mock.patch.object(api_budget, "record_youtube_units")
        patcher.start()
        self.addCleanup(patcher.stop)

    def _pinned(self, entries):
        return mock.patch.object(discovery, "manual_videos", return_value=entries)

    def test_fetches_only_the_pinned_video_never_a_playlist(self):
        pinned = [{"video_id": "song1", "channel_id": "UC_studio", "genre": "kpop", "display_name": "Song"}]
        youtube = _fake_youtube({"song1": {"title": "Artist - Song (Official Video)", "publishedAt": "2025-01-01T00:00:00Z"}})

        with self._pinned(pinned), \
             mock.patch.object(catalog, "_channel_status", side_effect=AssertionError("must not list a playlist")):
            added = catalog._sync_manual_video_channel(self.conn, youtube, "UC_studio", "kpop", ["UC_studio"])

        self.assertEqual(added, 1)
        rows = self.conn.execute("SELECT video_id, channel_id, title FROM videos").fetchall()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["video_id"], "song1")
        self.assertEqual(rows[0]["channel_id"], "UC_studio")

    def test_a_title_mv_filter_would_reject_is_kept_anyway(self):
        """A pinned video is a deliberate choice - mv_filter never runs on it."""
        pinned = [{"video_id": "teaser1", "channel_id": "UC_studio", "genre": "kpop", "display_name": "Song"}]
        youtube = _fake_youtube({"teaser1": {"title": "Official Trailer", "publishedAt": "2025-01-01T00:00:00Z"}})

        with self._pinned(pinned):
            added = catalog._sync_manual_video_channel(self.conn, youtube, "UC_studio", "kpop", ["UC_studio"])

        self.assertEqual(added, 1)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0], 1)

    def test_already_known_pinned_video_is_not_refetched(self):
        add_video(self.conn, "song1", "UC_studio", title="Old Title", song_id=None)
        self.conn.commit()
        pinned = [{"video_id": "song1", "channel_id": "UC_studio", "genre": "kpop", "display_name": "Song"}]

        def _boom(*a, **k):
            raise AssertionError("must not call the API for an already-known video")

        youtube = mock.Mock(videos=_boom)
        with self._pinned(pinned):
            added = catalog._sync_manual_video_channel(self.conn, youtube, "UC_studio", "kpop", ["UC_studio"])
        self.assertEqual(added, 0)

    def test_sibling_channels_existing_videos_are_offered_for_grouping(self):
        """
        A performance clip pinned to a different real channel than the
        studio upload should still be able to join the same song - the
        sibling's already-tracked videos must reach group_channel_videos.
        """
        add_channel(self.conn, "UC_talkshow", "kpop", "Some Talk Show", "manual_video")
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (1, 'UC_studio', 'Song', '2026-01-01')"
        )
        add_video(self.conn, "studio_upload", "UC_studio", title="Song (Official Video)", song_id=1)
        self.conn.commit()

        pinned = [{"video_id": "live_clip", "channel_id": "UC_talkshow", "genre": "kpop", "display_name": "Song Live"}]
        youtube = _fake_youtube({"live_clip": {"title": "Artist performs Song live", "publishedAt": "2025-02-01T00:00:00Z"}})

        captured = {}
        real_group = song_grouping.group_channel_videos

        def _spy(conn, channel_id, existing_videos, new_videos, **kwargs):
            captured["existing_video_ids"] = {v["video_id"] for v in existing_videos}
            return real_group(conn, channel_id, existing_videos, new_videos, **kwargs)

        with self._pinned(pinned), \
             mock.patch.object(song_grouping, "call_gemini", fake_gemini_assign_singles), \
             mock.patch.object(catalog.song_grouping, "group_channel_videos", side_effect=_spy):
            catalog._sync_manual_video_channel(
                self.conn, youtube, "UC_talkshow", "kpop", ["UC_studio", "UC_talkshow"],
            )

        self.assertIn("studio_upload", captured["existing_video_ids"])

    def test_bruno_mars_apt_joins_rose_existing_song_in_tier_one(self):
        add_channel(self.conn, "UCBo1hnzxV9rz3WVsv__Rn1g", "kpop", "Rosé", "wikidata")
        add_channel(self.conn, "UCoUM-UJ7rirJYP8CQ0EIaHA", "kpop", "Bruno Mars", "manual_video")
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (7826, 'UCBo1hnzxV9rz3WVsv__Rn1g', 'ROSÉ & Bruno Mars - APT. (Official Music Video)', '2026-01-01')"
        )
        add_video(
            self.conn, "ekr2nIex040", "UCBo1hnzxV9rz3WVsv__Rn1g",
            title="ROSÉ & Bruno Mars - APT. (Official Music Video)", song_id=7826,
        )
        self.conn.commit()

        for with_artist in (True, False):
            with self.subTest(with_artist=with_artist):
                self.conn.execute("DELETE FROM videos WHERE video_id = '8Ebqe2Dbzls'")
                self.conn.execute("DELETE FROM songs WHERE song_id != 7826")
                self.conn.commit()
                entry = {
                    "video_id": "8Ebqe2Dbzls",
                    "channel_id": "UCoUM-UJ7rirJYP8CQ0EIaHA",
                    "genre": "kpop",
                    "display_name": "ROSÉ & Bruno Mars - APT. (Official Lyric Video)",
                }
                if with_artist:
                    entry["artist"] = "Rosé"
                youtube = _fake_youtube({
                    "8Ebqe2Dbzls": {
                        "title": "ROSÉ & Bruno Mars - APT. (Official Lyric Video)",
                        "publishedAt": "2024-10-24T23:00:11Z",
                    }
                })
                with self._pinned([entry]), \
                     mock.patch.object(song_grouping, "call_gemini", side_effect=AssertionError("must not call Gemini")):
                    added = catalog._sync_manual_video_channel(
                        self.conn, youtube, "UCoUM-UJ7rirJYP8CQ0EIaHA", "kpop",
                        ["UCoUM-UJ7rirJYP8CQ0EIaHA"],
                    )
                self.assertEqual(added, 1)
                row = self.conn.execute(
                    "SELECT song_id FROM videos WHERE video_id = '8Ebqe2Dbzls'"
                ).fetchone()
                self.assertEqual(row["song_id"], 7826)
                self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM songs").fetchone()[0], 1)

    def test_explicit_targets_anchor_collabs_while_standalone_pins_stay_on_manual_channel(self):
        add_channel(self.conn, "UC_bts", "kpop", "BTS", "wikidata")
        add_channel(self.conn, "UC_twice", "kpop", "TWICE", "wikidata")
        add_channel(self.conn, "UC_idle", "kpop", "(G)I-DLE", "wikidata")
        add_channel(self.conn, "UC_artist_kr", "kpop", "Multi Act", "wikidata")
        add_channel(self.conn, "UC_artist_jp", "kpop", "Multi Act", "wikidata")
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (50, 'UC_artist_kr', 'Multi Act - Dual Track', '2026-01-01')"
        )
        add_video(self.conn, "kr_mv", "UC_artist_kr", title="Multi Act - Dual Track (Official MV)", song_id=50)
        self.conn.commit()

        pinned = [
            {
                "video_id": "v_lr",
                "channel_id": "UC_studio",
                "genre": "kpop",
                "display_name": "Left And Right",
                "artist": "BTS",
            },
            {
                "video_id": "v_jp_anchor",
                "channel_id": "UC_studio",
                "genre": "kpop",
                "display_name": "Brand New JP Collab",
                "artist": "BTS",
                "anchor_channel_id": "UC_artist_jp",
            },
            {
                "video_id": "v_takedown",
                "channel_id": "UC_studio",
                "genre": "kpop",
                "display_name": "HUNTR/X - Takedown (feat. TWICE)",
            },
            {
                "video_id": "v_kda",
                "channel_id": "UC_studio",
                "genre": "kpop",
                "display_name": "K/DA - POP/STARS",
            },
        ]
        youtube = _fake_youtube({
            "v_lr": {
                "title": "Charlie Puth - Left And Right (feat. Jung Kook of BTS) [Official Video]",
                "publishedAt": "2022-06-24T00:00:00Z",
            },
            "v_jp_anchor": {
                "title": "Western Producer - Brand New Collab",
                "publishedAt": "2025-03-01T00:00:00Z",
            },
            "v_takedown": {
                "title": "“Takedown” Official Lyric Video feat. Jeongyeon, Jihyo and Chaeyoung from TWICE | KPop Demon Hunters",
                "publishedAt": "2025-06-20T00:00:00Z",
            },
            "v_kda": {
                "title": "K/DA - POP/STARS (ft. Madison Beer, (G)I-DLE, Jaira Burns) | Music Video - League of Legends",
                "publishedAt": "2018-11-03T00:00:00Z",
            },
        })

        captured = {}
        real_group = song_grouping.group_channel_videos

        def _spy(conn, channel_id, existing_videos, new_videos, **kwargs):
            captured["existing_video_ids"] = {v["video_id"] for v in existing_videos}
            return real_group(conn, channel_id, existing_videos, new_videos, **kwargs)

        with self._pinned(pinned), \
             mock.patch.object(catalog.song_grouping, "group_channel_videos", side_effect=_spy):
            added = catalog._sync_manual_video_channel(
                self.conn, youtube, "UC_studio", "kpop", ["UC_studio"], use_ai=False,
            )

        self.assertEqual(added, 4)
        self.assertIn("kr_mv", captured["existing_video_ids"])
        anchors = {
            r["video_id"]: r["song_channel"]
            for r in self.conn.execute(
                "SELECT v.video_id, s.channel_id AS song_channel "
                "FROM videos v JOIN songs s ON s.song_id = v.song_id"
            )
        }
        self.assertEqual(anchors["v_lr"], "UC_bts")
        self.assertEqual(anchors["v_jp_anchor"], "UC_artist_jp")
        self.assertEqual(anchors["v_takedown"], "UC_studio")
        self.assertEqual(anchors["v_kda"], "UC_studio")

    def test_invalid_anchor_channel_id_falls_back_safely_without_fk_error(self):
        pinned = [
            {
                "video_id": "v_bad_anchor",
                "channel_id": "UC_studio",
                "genre": "kpop",
                "display_name": "Fallback Song",
                "anchor_channel_id": "UC_untracked_channel",
                "artist": "Unknown Act",
            },
        ]
        youtube = _fake_youtube({
            "v_bad_anchor": {
                "title": "Studio Act - Fallback Song (Official Video)",
                "publishedAt": "2025-05-01T00:00:00Z",
            },
        })
        with self._pinned(pinned):
            added = catalog._sync_manual_video_channel(
                self.conn, youtube, "UC_studio", "kpop", ["UC_studio"], use_ai=False,
            )
        self.assertEqual(added, 1)
        row = self.conn.execute(
            "SELECT s.channel_id FROM videos v JOIN songs s ON s.song_id = v.song_id "
            "WHERE v.video_id = 'v_bad_anchor'"
        ).fetchone()
        self.assertEqual(row["channel_id"], "UC_studio")

    def test_multi_home_anchor_channel_id_exposes_sibling_artist_home_to_tier_three(self):
        add_channel(self.conn, "UC_bts_kr", "kpop", "BTS", "wikidata")
        add_channel(self.conn, "UC_bts_jp", "kpop", "BTS", "wikidata")
        add_channel(self.conn, "UC_twice", "kpop", "TWICE", "wikidata")
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) VALUES "
            "(90, 'UC_bts_kr', 'BTS - Alternate Romanized Single', '2026-01-01'),"
            "(91, 'UC_twice', 'TWICE - Unrelated Track', '2026-01-01')"
        )
        add_video(self.conn, "bts_kr_mv", "UC_bts_kr", title="BTS - Alternate Romanized Single", song_id=90)
        add_video(self.conn, "twice_mv", "UC_twice", title="TWICE - Unrelated Track", song_id=91)
        self.conn.commit()

        pinned = [
            {
                "video_id": "v_jp_pin",
                "channel_id": "UC_studio",
                "genre": "kpop",
                "display_name": "Alternate Collab",
                "anchor_channel_id": "UC_bts_jp",
            },
        ]
        youtube = _fake_youtube({
            "v_jp_pin": {
                "title": "Western Producer - Stylized Collab Cut",
                "publishedAt": "2025-04-01T00:00:00Z",
            },
        })
        prompts = []

        def _fake_gemini(prompt, model=None, **kwargs):
            prompts.append(prompt)
            return '{"groups":[{"existing_id":90,"members":[1]}],"rejected":[]}'

        with self._pinned(pinned), \
             mock.patch.object(song_grouping.gemini_client, "is_available", return_value=True), \
             mock.patch.object(song_grouping, "call_gemini", _fake_gemini):
            added = catalog._sync_manual_video_channel(
                self.conn, youtube, "UC_studio", "kpop", ["UC_studio"], use_ai=True,
            )

        self.assertEqual(added, 1)
        self.assertEqual(len(prompts), 1)
        self.assertIn("90: BTS - Alternate Romanized Single", prompts[0])
        self.assertNotIn("91: TWICE - Unrelated Track", prompts[0])
        row = self.conn.execute(
            "SELECT song_id FROM videos WHERE video_id = 'v_jp_pin'"
        ).fetchone()
        self.assertEqual(row["song_id"], 90)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM songs").fetchone()[0], 2)


class SyncVideosSkipsManualVideoChannelsTest(unittest.TestCase):
    """The main sync_videos loop must route "manual_video" rows away from the normal channel walk."""

    def setUp(self):
        self.conn = make_db(keep_open=True)
        self.addCleanup(self.conn.really_close)
        add_channel(self.conn, "UC_normal", "kpop", "Real Act", "wikidata")
        add_channel(self.conn, "UC_studio", "kpop", "Studio", "manual_video")
        self.conn.commit()
        patcher = mock.patch.object(db, "get_connection", return_value=self.conn)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_only_the_normal_channel_is_walked(self):
        walked = []

        # sync_videos excludes "manual_video" rows before asking
        # _prefetch_channel_statuses for status; this stub records which
        # channel IDs were passed to the batch check.
        def _prefetch(youtube, channel_ids):
            walked.extend(channel_ids)
            return {cid: (f"PL_{cid}", 0) for cid in channel_ids}

        with mock.patch.object(catalog, "get_client", return_value=mock.Mock()), \
             mock.patch.object(catalog, "_prefetch_channel_statuses", side_effect=_prefetch), \
             mock.patch.object(discovery, "manual_videos", return_value=[]):
            catalog.sync_videos()

        self.assertEqual(walked, ["UC_normal"])
        synced = {
            r["channel_id"] for r in
            self.conn.execute("SELECT channel_id FROM channels WHERE last_catalog_sync IS NOT NULL")
        }
        self.assertEqual(synced, {"UC_normal", "UC_studio"})

    def test_scoped_sync_videos_pulls_db_manual_video_siblings_and_anchors_to_artist(self):
        add_channel(self.conn, "UC_jennie", "kpop", "Jennie", "wikidata")
        add_channel(self.conn, "UC_oac", "kpop", "The Weeknd", "manual_video")
        add_channel(self.conn, "UC_vevo", "kpop", "TheWeekndVEVO", "manual_video")
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (10, 'UC_jennie', 'The Weeknd, JENNIE & Lily Rose Depp - One Of The Girls', '2026-01-01')"
        )
        add_video(
            self.conn, "oac_vid", "UC_oac",
            title="The Weeknd, JENNIE & Lily Rose Depp - One Of The Girls (Official Audio)",
            song_id=10,
        )
        self.conn.commit()

        pinned = [
            {
                "video_id": "oac_vid",
                "channel_id": "UC_oac",
                "genre": "kpop",
                "display_name": "One Of The Girls (Audio)",
            },
            {
                "video_id": "vevo_vid",
                "channel_id": "UC_vevo",
                "genre": "kpop",
                "display_name": "One Of The Girls (Video)",
            },
        ]
        youtube = _fake_youtube({
            "vevo_vid": {
                "title": "The Weeknd, JENNIE & Lily Rose Depp - One Of The Girls (Official Video)",
                "publishedAt": "2023-07-06T00:00:00Z",
            },
        })

        with mock.patch.object(catalog, "get_client", return_value=youtube), \
             mock.patch.object(api_budget, "record_youtube_units"), \
             mock.patch.object(discovery, "manual_videos", return_value=pinned):
            added = catalog.sync_videos(channel_ids=["UC_vevo"], use_ai=False)

        self.assertEqual(added, 1)
        row = self.conn.execute(
            "SELECT v.song_id, s.channel_id FROM videos v JOIN songs s ON s.song_id = v.song_id "
            "WHERE v.video_id = 'vevo_vid'"
        ).fetchone()
        self.assertEqual(row["song_id"], 10)
        self.assertEqual(row["channel_id"], "UC_jennie")

    def test_sync_videos_orders_confirmed_and_shared_channels_before_manual_video(self):
        self.conn.execute("DELETE FROM channels")
        add_channel(self.conn, "UC_a_bruno", "kpop", "Bruno Mars", "manual_video")
        add_channel(self.conn, "UC_m_label", "kpop", "Shared Label", "manual")
        self.conn.execute("UPDATE channels SET is_shared = 1 WHERE channel_id = 'UC_m_label'")
        add_channel(self.conn, "UC_z_rose", "kpop", "Rosé", "wikidata")
        self.conn.commit()

        order = []

        def _sync_stub(conn, youtube, row, *args, **kwargs):
            order.append(row["channel_id"])
            return 0

        with mock.patch.object(catalog, "get_client", return_value=mock.Mock()), \
             mock.patch.object(catalog, "_prefetch_channel_statuses", return_value={}), \
             mock.patch.object(catalog, "_sync_channel", side_effect=_sync_stub):
            catalog.sync_videos()

        self.assertEqual(order, ["UC_z_rose", "UC_m_label", "UC_a_bruno"])

    def test_tracked_channel_unchanged_rescues_rejected_pinned_override_and_skips_when_known(self):
        bts_cid = "UCLkAepWjdylmXSltofFvsYQ"
        fifa_cid = "UCpcTrCXblq78GZrTUTLWeBw"
        add_channel(self.conn, bts_cid, "kpop", "BTS", "wikidata")
        add_channel(self.conn, fifa_cid, "kpop", "FIFA", "manual_video")
        self.conn.execute(
            "UPDATE channels SET last_known_video_count = 100 WHERE channel_id = ?",
            (bts_cid,),
        )
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (42, ?, 'Jung Kook - Dreamers', '2026-01-01')",
            (fifa_cid,),
        )
        add_video(
            self.conn, "IwzkfMmNMpM", fifa_cid,
            title="Jung Kook (of BTS) feat. Fahad Al Kubaisi - Dreamers (FIFA World Cup 2022 Soundtrack)",
            song_id=42,
        )
        self.conn.execute(
            "INSERT INTO rejected_videos (video_id, channel_id, title, checked_at) "
            "VALUES ('jEdfjuG0Fx4', ?, '정국 (Jung Kook) Dreamers', '2026-01-01')",
            (bts_cid,),
        )
        self.conn.commit()

        pinned = [
            {
                "video_id": "IwzkfMmNMpM",
                "channel_id": fifa_cid,
                "genre": "kpop",
                "display_name": "Jung Kook - Dreamers",
                "channel_display_name": "FIFA",
                "artist": "BTS",
            },
            {
                "video_id": "jEdfjuG0Fx4",
                "channel_id": bts_cid,
                "genre": "kpop",
                "display_name": "Jung Kook - Dreamers @ FIFA World Cup Qatar 2022 Opening Ceremony",
                "artist": "BTS",
            },
        ]
        youtube = _fake_youtube({
            "jEdfjuG0Fx4": {
                "title": "정국 (Jung Kook) 'Dreamers' @ FIFA World Cup Qatar 2022 Opening Ceremony",
                "publishedAt": "2022-11-22T00:00:00Z",
            },
        })

        captured = {}
        real_group = song_grouping.group_channel_videos

        def _spy(conn, channel_id, existing_videos, new_videos, **kwargs):
            captured["existing_video_ids"] = {v["video_id"] for v in existing_videos}
            return real_group(conn, channel_id, existing_videos, new_videos, **kwargs)

        with mock.patch.object(catalog, "get_client", return_value=youtube), \
             mock.patch.object(api_budget, "record_youtube_units"), \
             mock.patch.object(catalog, "_prefetch_channel_statuses", return_value={bts_cid: ("PL_bts", 100)}), \
             mock.patch.object(catalog, "_list_new_uploads", side_effect=AssertionError("must not walk unchanged channel")), \
             mock.patch.object(discovery, "manual_videos", return_value=pinned), \
             mock.patch.object(catalog.song_grouping, "group_channel_videos", side_effect=_spy):
            added = catalog.sync_videos(channel_ids=[bts_cid], use_ai=False)

        self.assertEqual(added, 1)
        self.assertIn("IwzkfMmNMpM", captured["existing_video_ids"])
        self.assertIsNotNone(
            self.conn.execute("SELECT 1 FROM videos WHERE video_id = 'jEdfjuG0Fx4'").fetchone()
        )
        self.assertIsNone(
            self.conn.execute("SELECT 1 FROM rejected_videos WHERE video_id = 'jEdfjuG0Fx4'").fetchone()
        )
        self.assertIsNotNone(
            self.conn.execute(
                "SELECT last_catalog_sync FROM channels WHERE channel_id = ?", (bts_cid,)
            ).fetchone()["last_catalog_sync"]
        )

        # Once the pinned override is in videos, a follow-up sync makes zero videos.list calls.
        def _boom(*args, **kwargs):
            raise AssertionError("must not call videos.list for already-ingested pinned override")

        youtube_second = mock.Mock(videos=_boom)
        with mock.patch.object(catalog, "get_client", return_value=youtube_second), \
             mock.patch.object(api_budget, "record_youtube_units"), \
             mock.patch.object(catalog, "_prefetch_channel_statuses", return_value={bts_cid: ("PL_bts", 100)}), \
             mock.patch.object(catalog, "_list_new_uploads", side_effect=AssertionError("must not walk unchanged channel")), \
             mock.patch.object(discovery, "manual_videos", return_value=pinned):
            second_added = catalog.sync_videos(channel_ids=[bts_cid], use_ai=False)

        self.assertEqual(second_added, 0)

    def test_tracked_channel_walk_runs_before_pinned_override_rescue(self):
        bts_cid = "UCLkAepWjdylmXSltofFvsYQ"
        add_channel(self.conn, bts_cid, "kpop", "BTS", "wikidata")
        self.conn.execute(
            "INSERT INTO rejected_videos (video_id, channel_id, title, checked_at) "
            "VALUES ('jEdfjuG0Fx4', ?, '정국 (Jung Kook) Dreamers', '2026-01-01')",
            (bts_cid,),
        )
        self.conn.commit()

        pinned = [
            {
                "video_id": "jEdfjuG0Fx4",
                "channel_id": bts_cid,
                "genre": "kpop",
                "display_name": "Jung Kook - Dreamers @ FIFA World Cup Qatar 2022 Opening Ceremony",
                "artist": "BTS",
            },
        ]
        events = []

        def _fake_list_new(youtube, playlist_id, known_ids, **kwargs):
            events.append("walk")
            self.assertIsNone(
                self.conn.execute("SELECT 1 FROM videos WHERE video_id = 'jEdfjuG0Fx4'").fetchone()
            )
            return [
                {
                    "video_id": "new_mv_1",
                    "title": "BTS 'Dynamite' Official MV",
                    "published_at": "2020-08-21T00:00:00Z",
                },
            ]

        class _RecordingVideosResource(_FakeVideosResource):
            def list(self, part, id):
                events.append("pinned_fetch")
                return super().list(part, id)

        youtube = mock.Mock(
            videos=mock.Mock(return_value=_RecordingVideosResource({
                "jEdfjuG0Fx4": {
                    "title": "정국 (Jung Kook) 'Dreamers' @ FIFA World Cup Qatar 2022 Opening Ceremony",
                    "publishedAt": "2022-11-22T00:00:00Z",
                },
            }))
        )

        with mock.patch.object(catalog, "get_client", return_value=youtube), \
             mock.patch.object(api_budget, "record_youtube_units"), \
             mock.patch.object(catalog, "_prefetch_channel_statuses", return_value={bts_cid: ("PL_bts", 2)}), \
             mock.patch.object(catalog, "_list_new_uploads", side_effect=_fake_list_new), \
             mock.patch.object(
                 catalog, "_fetch_video_details",
                 return_value={"new_mv_1": {"duration": 220, "tags": [], "contains_synthetic_media": False, "description": ""}},
             ), \
             mock.patch.object(discovery, "manual_videos", return_value=pinned):
            added = catalog.sync_videos(channel_ids=[bts_cid], use_ai=False)

        self.assertEqual(added, 2)
        self.assertEqual(events, ["walk", "pinned_fetch"])
        video_ids = {r["video_id"] for r in self.conn.execute("SELECT video_id FROM videos WHERE channel_id = ?", (bts_cid,))}
        self.assertEqual(video_ids, {"new_mv_1", "jEdfjuG0Fx4"})
        self.assertIsNone(
            self.conn.execute("SELECT 1 FROM rejected_videos WHERE video_id = 'jEdfjuG0Fx4'").fetchone()
        )

    def test_tracked_channel_first_walk_defers_mv_passing_pinned_override_to_manual_grouping(self):
        bts_cid = "UCLkAepWjdylmXSltofFvsYQ"
        fifa_cid = "UCpcTrCXblq78GZrTUTLWeBw"
        add_channel(self.conn, bts_cid, "kpop", "BTS", "wikidata")
        add_channel(self.conn, fifa_cid, "kpop", "FIFA", "manual_video")
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (42, ?, 'Jung Kook - Dreamers', '2026-01-01')",
            (fifa_cid,),
        )
        add_video(
            self.conn, "IwzkfMmNMpM", fifa_cid,
            title="Jung Kook - Dreamers (Official Music Video)",
            song_id=42,
        )
        self.conn.commit()

        pinned = [
            {
                "video_id": "IwzkfMmNMpM",
                "channel_id": fifa_cid,
                "genre": "kpop",
                "display_name": "Jung Kook - Dreamers",
                "channel_display_name": "FIFA",
                "artist": "BTS",
            },
            {
                "video_id": "pin_mv_1",
                "channel_id": bts_cid,
                "genre": "kpop",
                "display_name": "Jung Kook - Dreamers (Official MV)",
                "artist": "BTS",
            },
        ]

        detail_fetch_ids = []

        def _fake_details(youtube, video_ids):
            detail_fetch_ids.extend(video_ids)
            return {
                vid: {"duration": 220, "tags": [], "contains_synthetic_media": False, "description": ""}
                for vid in video_ids
            }

        pinned_fetches = []

        class _RecordingVideosResource(_FakeVideosResource):
            def list(self, part, id):
                pinned_fetches.extend(id.split(","))
                return super().list(part, id)

        youtube = mock.Mock(
            videos=mock.Mock(return_value=_RecordingVideosResource({
                "pin_mv_1": {
                    "title": "Jung Kook - Dreamers (Official MV)",
                    "publishedAt": "2022-11-22T00:00:00Z",
                },
            }))
        )

        grouping_calls = []
        real_group = song_grouping.group_channel_videos

        def _spy(conn, channel_id, existing_videos, new_videos, **kwargs):
            if new_videos:
                grouping_calls.append({
                    "new_ids": [v["video_id"] for v in new_videos],
                    "existing_ids": {v["video_id"] for v in existing_videos},
                    "extra_candidate_channels": list(kwargs.get("extra_candidate_channels") or ()),
                })
            return real_group(conn, channel_id, existing_videos, new_videos, **kwargs)

        uploads = [
            {
                "video_id": "pin_mv_1",
                "title": "Jung Kook - Dreamers (Official MV)",
                "published_at": "2022-11-22T00:00:00Z",
            },
        ]

        with mock.patch.object(catalog, "get_client", return_value=youtube), \
             mock.patch.object(api_budget, "record_youtube_units"), \
             mock.patch.object(catalog, "_prefetch_channel_statuses", return_value={bts_cid: ("PL_bts", 1)}), \
             mock.patch.object(catalog, "_list_new_uploads", return_value=uploads), \
             mock.patch.object(catalog, "_fetch_video_details", side_effect=_fake_details), \
             mock.patch.object(discovery, "manual_videos", return_value=pinned), \
             mock.patch.object(catalog.song_grouping, "group_channel_videos", side_effect=_spy):
            added = catalog.sync_videos(channel_ids=[bts_cid], use_ai=False)

        self.assertEqual(added, 1)
        row = self.conn.execute(
            "SELECT song_id FROM videos WHERE video_id = 'pin_mv_1'"
        ).fetchone()
        self.assertEqual(row["song_id"], 42)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM songs").fetchone()[0], 1)
        self.assertEqual(detail_fetch_ids, [])
        self.assertEqual(pinned_fetches, ["pin_mv_1"])
        self.assertEqual(len(grouping_calls), 1)
        self.assertEqual(grouping_calls[0]["new_ids"], ["pin_mv_1"])
        self.assertIn("IwzkfMmNMpM", grouping_calls[0]["existing_ids"])
        self.assertIn(fifa_cid, grouping_calls[0]["extra_candidate_channels"])
        channel_row = self.conn.execute(
            "SELECT last_catalog_sync, last_known_video_count FROM channels WHERE channel_id = ?",
            (bts_cid,),
        ).fetchone()
        self.assertIsNotNone(channel_row["last_catalog_sync"])
        self.assertEqual(channel_row["last_known_video_count"], 1)

    def test_tracked_channel_walk_defers_blocked_and_mv_pinned_overrides_alongside_normal_upload(self):
        bts_cid = "UCLkAepWjdylmXSltofFvsYQ"
        fifa_cid = "UCpcTrCXblq78GZrTUTLWeBw"
        anchor_cid = "UC_collab_anchor"
        add_channel(self.conn, bts_cid, "kpop", "BTS", "wikidata")
        add_channel(self.conn, fifa_cid, "kpop", "FIFA", "manual_video")
        add_channel(self.conn, anchor_cid, "kpop", "Collab Partner", "wikidata")
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (42, ?, 'Jung Kook - Dreamers', '2026-01-01')",
            (fifa_cid,),
        )
        add_video(
            self.conn, "IwzkfMmNMpM", fifa_cid,
            title="Jung Kook - Dreamers (Official Music Video)",
            song_id=42,
        )
        self.conn.commit()

        pinned = [
            {
                "video_id": "IwzkfMmNMpM",
                "channel_id": fifa_cid,
                "genre": "kpop",
                "display_name": "Jung Kook - Dreamers",
                "channel_display_name": "FIFA",
                "artist": "BTS",
            },
            {
                "video_id": "pin_mv_1",
                "channel_id": bts_cid,
                "genre": "kpop",
                "display_name": "Jung Kook - Dreamers (Official MV)",
                "artist": "BTS",
            },
            {
                "video_id": "pin_blocked_1",
                "channel_id": bts_cid,
                "genre": "kpop",
                "display_name": "Partner - Special Collab (Official Teaser)",
                "anchor_channel_id": anchor_cid,
            },
        ]

        detail_fetch_ids = []

        def _fake_details(youtube, video_ids):
            detail_fetch_ids.extend(video_ids)
            return {
                vid: {"duration": 220, "tags": [], "contains_synthetic_media": False, "description": ""}
                for vid in video_ids
            }

        youtube = _fake_youtube({
            "pin_mv_1": {
                "title": "Jung Kook - Dreamers (Official MV)",
                "publishedAt": "2022-11-22T00:00:00Z",
            },
            "pin_blocked_1": {
                "title": "Partner - Special Collab (Official Teaser)",
                "publishedAt": "2023-01-01T00:00:00Z",
            },
        })

        uploads = [
            {
                "video_id": "normal_mv_1",
                "title": "BTS 'Dynamite' Official MV",
                "published_at": "2020-08-21T00:00:00Z",
            },
            {
                "video_id": "pin_mv_1",
                "title": "Jung Kook - Dreamers (Official MV)",
                "published_at": "2022-11-22T00:00:00Z",
            },
            {
                "video_id": "pin_blocked_1",
                "title": "Partner - Special Collab (Official Teaser)",
                "published_at": "2023-01-01T00:00:00Z",
            },
        ]

        with mock.patch.object(catalog, "get_client", return_value=youtube), \
             mock.patch.object(api_budget, "record_youtube_units"), \
             mock.patch.object(catalog, "_prefetch_channel_statuses", return_value={bts_cid: ("PL_bts", 3)}), \
             mock.patch.object(catalog, "_list_new_uploads", return_value=uploads), \
             mock.patch.object(catalog, "_fetch_video_details", side_effect=_fake_details), \
             mock.patch.object(discovery, "manual_videos", return_value=pinned):
            added = catalog.sync_videos(channel_ids=[bts_cid], use_ai=False)

        self.assertEqual(added, 3)
        self.assertEqual(detail_fetch_ids, ["normal_mv_1"])
        self.assertEqual(
            self.conn.execute("SELECT song_id FROM videos WHERE video_id = 'pin_mv_1'").fetchone()["song_id"],
            42,
        )
        blocked_anchor = self.conn.execute(
            "SELECT s.channel_id FROM videos v JOIN songs s ON s.song_id = v.song_id "
            "WHERE v.video_id = 'pin_blocked_1'"
        ).fetchone()
        self.assertEqual(blocked_anchor["channel_id"], anchor_cid)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM rejected_videos").fetchone()[0], 0)
        channel_row = self.conn.execute(
            "SELECT last_catalog_sync, last_known_video_count FROM channels WHERE channel_id = ?",
            (bts_cid,),
        ).fetchone()
        self.assertIsNotNone(channel_row["last_catalog_sync"])
        self.assertEqual(channel_row["last_known_video_count"], 3)


if __name__ == "__main__":
    unittest.main()
