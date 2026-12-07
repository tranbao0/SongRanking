"""
Offline unit tests for widened non-MV sources, broadcast/Art Track grouping,
videos.video_kind schema & chart behavior, Art Track discovery/sync, and
recheck-rejected recovery. All network calls are mocked.
"""

import io
import unittest
from contextlib import redirect_stdout
from datetime import date
from unittest import mock

import requests

from .context import add_channel, add_snapshot, add_video, make_db

import charts
import run
from registry import catalog, db, song_grouping
from shared import mv_filter


class _FakeResponse:
    def __init__(self, payload, status_code=200, json_error=False):
        self._payload = payload
        self.status_code = status_code
        self._json_error = json_error

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        if self._json_error:
            raise ValueError("Invalid JSON")
        return self._payload


class MvFilterNonMvSourcesTest(unittest.TestCase):
    def test_newly_allowed_dance_live_broadcast_and_concert_titles_pass(self):
        cases = (
            ("TWICE 'FANCY' Dance Video", "performance"),
            ("BLACKPINK - 'How You Like That' DANCE VIDEO", "performance"),
            ("IU - 'Through the Night' (Live Ver.)", "stage"),
            ("BTS - 'Spring Day' Live Version", "stage"),
            ("TAEYEON - 'INVU' Live Session", "stage"),
            ("NewJeans 'Ditto' Live Video", "stage"),
            ("BIGBANG - 'FANTASTIC BABY' Live Concert", "stage"),
            ("BLACKPINK - 'STAY' 1106 SBS Inkigayo", "stage"),
            ("ROSÉ - 'Gone' 0314 SBS Inkigayo", "stage"),
            ("PSY_0722_SBS Inkigayo_GANGNAM STYLE (강남스타일)", "stage"),
            ("EXO 'Love Shot' M COUNTDOWN", "stage"),
            ("EXO 'Tempo' MCOUNTDOWN", "stage"),
            ("IVE 'I AM' Show! Music Core", "stage"),
            ("BTS 'Dynamite' SBS Gayo Daejun", "stage"),
            ("SEVENTEEN 'Super' CDTV Live! Live!", "stage"),
            ("TWICE 'Talk that Talk' MUSIC BLOOD", "stage"),
            ("Stray Kids 'S-Class' Mnet K-CON", "stage"),
            ("BIGBANG - 'BANG BANG BANG' JAPAN DOME TOUR", "stage"),
            ("BLACKPINK - 'DDU-DU DDU-DU' (WORLD TOUR IN SEOUL)", "stage"),
            ("TWICE 'TT' DOME TOUR 2019", "stage"),
            ("aespa 'Next Level' ARENA TOUR 2023", "stage"),
            ("BTS 'IDOL' @ Tokyo Dome", "stage"),
            ("PSY 'Gangnam Style' @ Seoul Plaza", "stage"),
            ("NewJeans 'OMG' @ Lollapalooza", "stage"),
            ("BLACKPINK 'Kill This Love' @ Coachella", "stage"),
            ("BTS 'Mikrokosmos' @ MUSTER", "stage"),
            ("BTS 'Yet To Come' @ Proof", "stage"),
            ("Artist 'Song' @ GNTM", "stage"),
            ("TXT '0X1=LOVESONG' @ 0XFESTA", "stage"),
            ("IVE 'LOVE DIVE' @ Comeback Showcase", "stage"),
        )
        for title, expected_kind in cases:
            with self.subTest(title=title):
                self.assertFalse(mv_filter.is_explicitly_blocked_title(title))
                self.assertFalse(mv_filter.is_blocked_title(title))
                self.assertTrue(mv_filter.is_valid_mv(title, 210))
                self.assertEqual(mv_filter.video_kind(title), expected_kind)

    def test_bare_live_on_and_promos_behinds_member_focus_stay_rejected(self):
        blocked = (
            "BLACKPINK Live On YouTube",
            "BTS Live on V LIVE",
            "BLACKPINK SBS Inkigayo Behind",
            "EXO M Countdown Behind",
            "IVE Music Bank Behind",
            "aespa Show! Music Core Behind",
            "BTS 2024 SBS Gayo Daejun Behind",
            "SEVENTEEN CDTV Live! Live! Behind",
            "BLACKPINK Coachella Festival Behind",
            "TWICE World Tour in Seoul Behind",
            "BLACKPINK Tour Report | Dance Video",
            "TWICE Tour Cam | Stage",
            "IVE Tour Vlog | Live Video",
            "aespa Tour Diary | Live Video",
            "BTS Tour Spot | Japan Dome Tour",
            "EXO Tour Announcement | Dome Tour 2024",
            "Stray Kids Tour Highlight | Live Concert",
            "NCT Tour Recap | Arena Tour 2024",
            "BLACKPINK World Tour in Seoul Spot",
            "TWICE Japan Dome Tour 2024 Diary",
            "aespa Arena Tour 2023 Report",
            "IVE MC Clip | Show! Music Core",
            "aespa Comeback Intro | M Countdown",
            "NewJeans Photobooth | Live Video",
            "TWICE Sneak Peek | Dance Video",
            "EXO 'Love Shot' Fancam | SBS Inkigayo",
            "블랙핑크 인기가요 대기실 SBS Inkigayo",
            "아이브 퇴근길 Show! Music Core",
            "방탄소년단 응원 멘트 SBS Gayo Daejun",
            "에스파 공식 예고 M Countdown",
            "트와이스 콘서트에 초대합니다 Japan Dome Tour",
            "[#CHANYEOL Focus] EXO 엑소 'Love Shot' Dance Practice",
            "[#KAI Focus] EXO 엑소 'Tempo' Stage",
            "[CHANYEOL Focus] EXO 'Love Shot' Performance Video",
            "(#KAI Focus) EXO 'Love Shot' Dance Practice",
        )
        for title in blocked:
            with self.subTest(title=title):
                self.assertTrue(mv_filter.is_blocked_title(title))
                self.assertFalse(mv_filter.is_valid_mv(title, 210))

    def test_full_focus_is_allowed_while_member_focus_is_explicitly_blocked(self):
        full_focus = "[#FULL Focus] EXO 엑소 'Love Shot' Dance Practice"
        member_focus = "[#CHANYEOL Focus] EXO 엑소 'Love Shot' Dance Practice"
        self.assertFalse(mv_filter.is_explicitly_blocked_title(full_focus))
        self.assertFalse(mv_filter.is_blocked_title(full_focus))
        self.assertEqual(mv_filter.video_kind(full_focus), "dance_practice")
        self.assertTrue(mv_filter.is_explicitly_blocked_title(member_focus))
        self.assertEqual(mv_filter.video_kind(member_focus), "other")


class SongGroupingBroadcastAndArtTracksTest(unittest.TestCase):
    def setUp(self):
        self.conn = make_db()
        self.addCleanup(self.conn.close)

    def _seed_song(self, channel_id, song_id, video_id, title):
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (?, ?, ?, '2026-01-01')",
            (song_id, channel_id, title),
        )
        add_video(self.conn, video_id, channel_id, title=title, song_id=song_id)

    def test_broadcast_date_and_show_markers_match_existing_mvs_deterministically(self):
        add_channel(self.conn, "UC_bp", "kpop", "BLACKPINK")
        add_channel(self.conn, "UC_rose", "kpop", "ROSÉ")
        add_channel(self.conn, "UC_psy", "kpop", "PSY")
        self._seed_song("UC_bp", 1, "bp_mv", "BLACKPINK - 'STAY' M/V")
        self._seed_song("UC_rose", 2, "rose_mv", "ROSÉ - 'Gone' M/V")
        self._seed_song("UC_psy", 3, "psy_mv", "PSY - GANGNAM STYLE(강남스타일) M/V")
        self.conn.commit()

        bp_map = song_grouping.group_channel_videos(
            self.conn,
            "UC_bp",
            catalog._existing_videos(self.conn, "UC_bp"),
            [
                {"video_id": "bp_inki", "title": "BLACKPINK - 'STAY' 1106 SBS Inkigayo"},
                {"video_id": "bp_no1", "title": "BLACKPINK - 'STAY' 1106 SBS Inkigayo : NO.1 OF THE WEEK"},
                {"video_id": "bp_plus", "title": "BLACKPINK - 'STAY' 1106 SBS Inkigayo + NO.1 OF THE WEEK"},
            ],
            use_ai=False,
        )
        self.assertEqual(bp_map, {"bp_inki": 1, "bp_no1": 1, "bp_plus": 1})

        rose_map = song_grouping.group_channel_videos(
            self.conn,
            "UC_rose",
            catalog._existing_videos(self.conn, "UC_rose"),
            [{"video_id": "rose_inki", "title": "ROSÉ - 'Gone' 0314 SBS Inkigayo"}],
            use_ai=False,
        )
        self.assertEqual(rose_map, {"rose_inki": 2})

        psy_map = song_grouping.group_channel_videos(
            self.conn,
            "UC_psy",
            catalog._existing_videos(self.conn, "UC_psy"),
            [{"video_id": "psy_inki", "title": "PSY_0722_SBS Inkigayo_GANGNAM STYLE (강남스타일)"}],
            use_ai=False,
        )
        self.assertEqual(psy_map, {"psy_inki": 3})

    def test_bare_art_tracks_match_existing_anchor_songs_including_bilingual_reordering(self):
        add_channel(self.conn, "UC_exo", "kpop", "EXO")
        add_channel(self.conn, "UC_psy", "kpop", "PSY")
        add_channel(self.conn, "UC_bp", "kpop", "BLACKPINK")
        add_channel(self.conn, "UC_snsd", "kpop", "Girls' Generation")

        self._seed_song("UC_exo", 10, "exo_ls_mv", "EXO 엑소 'Love Shot' MV")
        self._seed_song("UC_exo", 11, "exo_gr_mv", "EXO 엑소 '으르렁 (Growl)' MV (Korean Ver.)")
        self._seed_song("UC_psy", 12, "psy_gs_mv", "PSY - GANGNAM STYLE(강남스타일) M/V")
        self._seed_song("UC_bp", 13, "bp_ps_aud", "BLACKPINK - 'Pretty Savage' (Official Audio)")
        self._seed_song("UC_snsd", 14, "snsd_gee_mv", "Girls' Generation 소녀시대 'Gee' MV")
        self.conn.commit()

        exo_map = song_grouping.group_channel_videos(
            self.conn,
            "UC_exo",
            catalog._existing_videos(self.conn, "UC_exo"),
            [
                {"video_id": "at_ls", "title": "Love Shot", "video_kind": "audio"},
                {"video_id": "at_gr", "title": "으르렁 Growl", "video_kind": "audio"},
            ],
            use_ai=False,
        )
        self.assertEqual(exo_map, {"at_ls": 10, "at_gr": 11})

        psy_map = song_grouping.group_channel_videos(
            self.conn,
            "UC_psy",
            catalog._existing_videos(self.conn, "UC_psy"),
            [{"video_id": "at_gs", "title": "강남스타일 (Gangnam Style)", "video_kind": "audio"}],
            use_ai=False,
        )
        self.assertEqual(psy_map, {"at_gs": 12})

        bp_map = song_grouping.group_channel_videos(
            self.conn,
            "UC_bp",
            catalog._existing_videos(self.conn, "UC_bp"),
            [{"video_id": "at_ps", "title": "Pretty Savage", "video_kind": "audio"}],
            use_ai=False,
        )
        self.assertEqual(bp_map, {"at_ps": 13})

        snsd_map = song_grouping.group_channel_videos(
            self.conn,
            "UC_snsd",
            catalog._existing_videos(self.conn, "UC_snsd"),
            [{"video_id": "at_gee", "title": "Gee", "video_kind": "audio"}],
            use_ai=False,
        )
        self.assertEqual(snsd_map, {"at_gee": 14})

    def test_art_track_matcher_guards_variants_instrumentals_and_shared_channels(self):
        add_channel(self.conn, "UC_exo", "kpop", "EXO")
        add_channel(self.conn, "UC_shared", "kpop", "Shared Label")
        self.conn.execute("UPDATE channels SET is_shared = 1 WHERE channel_id = 'UC_shared'")
        self._seed_song("UC_exo", 20, "exo_ls_mv", "EXO 엑소 'Love Shot' MV")
        self._seed_song("UC_exo", 21, "bare_mv", "Tempo (Official MV)")
        self._seed_song("UC_shared", 22, "sh_mv", "EXO 엑소 'Love Shot' MV")
        self.conn.commit()

        exo_map = song_grouping.group_channel_videos(
            self.conn,
            "UC_exo",
            catalog._existing_videos(self.conn, "UC_exo"),
            [
                {"video_id": "at_rmx", "title": "Love Shot (Remix)", "video_kind": "audio"},
                {"video_id": "at_inst", "title": "Love Shot (Instrumental)", "video_kind": "audio"},
                {"video_id": "at_jpn", "title": "Love Shot (Japanese Ver.)", "video_kind": "audio"},
                {"video_id": "at_bare_rmx", "title": "Tempo (Remix)", "video_kind": "audio"},
                {"video_id": "at_bare_inst", "title": "Tempo (Inst.)", "video_kind": "audio"},
            ],
            use_ai=False,
        )
        for vid in ("at_rmx", "at_inst", "at_jpn"):
            self.assertNotEqual(exo_map[vid], 20, vid)
        for vid in ("at_bare_rmx", "at_bare_inst"):
            self.assertNotEqual(exo_map[vid], 21, vid)

        shared_map = song_grouping.group_channel_videos(
            self.conn,
            "UC_shared",
            catalog._existing_videos(self.conn, "UC_shared"),
            [{"video_id": "sh_at", "title": "Love Shot", "video_kind": "audio"}],
            use_ai=False,
        )
        self.assertNotEqual(shared_map["sh_at"], 22)


class DbVideoKindAndChartsTest(unittest.TestCase):
    def setUp(self):
        self.conn = make_db(keep_open=True)
        self.addCleanup(self.conn.really_close)
        patcher = mock.patch.object(db, "get_connection", return_value=self.conn)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_video_kind_migration_upsert_preservation_and_record_snapshot(self):
        columns = {r["name"] for r in self.conn.execute("PRAGMA table_info(videos)")}
        self.assertIn("video_kind", columns)

        add_channel(self.conn, "UC_exo", "kpop", "EXO")
        db.upsert_video(
            self.conn, "at1", "UC_exo", "Love Shot",
            "https://www.youtube.com/watch?v=at1",
            "2018-12-13T00:00:00Z", "2026-12-07",
            song_id=None, tags="[]", video_kind="audio",
        )
        db.upsert_video(
            self.conn, "at1", "UC_exo", "Love Shot",
            "https://www.youtube.com/watch?v=at1",
            "2018-12-13T00:00:00Z", "2026-12-07",
            song_id=1, tags="[]", video_kind=None,
        )
        row = self.conn.execute("SELECT song_id, video_kind FROM videos WHERE video_id = 'at1'").fetchone()
        self.assertEqual((row["song_id"], row["video_kind"]), (1, "audio"))

        db.record_snapshot(self.conn, "at1", 145_000_000, snapshot_date="2026-12-07")
        db.record_snapshot(self.conn, "at1", 999_999_999, snapshot_date="2026-12-07")
        snaps = self.conn.execute(
            "SELECT views FROM view_snapshots WHERE video_id = 'at1' AND snapshot_date = '2026-12-07'"
        ).fetchall()
        self.assertEqual([r["views"] for r in snaps], [145_000_000])

    def test_charts_treat_art_track_as_static_audio_and_never_pick_over_mv(self):
        add_channel(self.conn, "UC_exo", "kpop", "EXO")
        today_iso = date.today().isoformat()
        pub_iso = f"{today_iso}T00:00:00Z"
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) VALUES "
            "(1, 'UC_exo', 'Love Shot', '2026-01-01'), "
            "(2, 'UC_exo', 'Audio Only Track', '2026-01-01')"
        )
        db.upsert_video(
            self.conn, "mv1", "UC_exo", "EXO 엑소 'Love Shot' MV",
            "https://www.youtube.com/watch?v=mv1", pub_iso, today_iso, song_id=1,
        )
        db.upsert_video(
            self.conn, "at1", "UC_exo", "Love Shot",
            "https://www.youtube.com/watch?v=at1", pub_iso, today_iso, song_id=1, video_kind="audio",
        )
        db.upsert_video(
            self.conn, "at_only", "UC_exo", "Audio Only Track",
            "https://www.youtube.com/watch?v=at_only", pub_iso, today_iso, song_id=2, video_kind="audio",
        )
        add_snapshot(self.conn, "mv1", today_iso, 100_000_000)
        add_snapshot(self.conn, "at1", today_iso, 200_000_000)
        add_snapshot(self.conn, "at_only", today_iso, 50_000_000)
        self.conn.commit()

        unfiltered_def = {
            "name": "alltime", "genre": "kpop", "metric": "cumulative",
            "window_days": None, "limit": 10,
        }
        with mock.patch.object(charts, "_load_definition", return_value=unfiltered_def), \
             mock.patch.object(charts.snapshot, "take_snapshot"):
            results = charts.compute_chart("alltime")
        self.assertEqual([(r["id"], r["views"]) for r in results], [("mv1", 300_000_000), ("at_only", 50_000_000)])

        mv_only_def = {
            "name": "new_week", "genre": "kpop", "metric": "cumulative",
            "window_days": None, "limit": 10, "required_video_kinds": ["mv", "live_clip"],
        }
        with mock.patch.object(charts, "_load_definition", return_value=mv_only_def), \
             mock.patch.object(charts.snapshot, "take_snapshot"):
            filtered = charts.compute_chart("new_week")
        self.assertEqual([(r["id"], r["views"]) for r in filtered], [("mv1", 300_000_000)])


class ArtTracksDiscoveryAndSyncTest(unittest.TestCase):
    def setUp(self):
        self.conn = make_db(keep_open=True)
        self.addCleanup(self.conn.really_close)
        patcher = mock.patch.object(db, "get_connection", return_value=self.conn)
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def _song_item(video_id, title):
        return {
            "musicResponsiveListItemRenderer": {
                "playlistItemData": {"videoId": video_id},
                "flexColumns": [
                    {
                        "musicResponsiveListItemFlexColumnRenderer": {
                            "text": {"runs": [{"text": title}]}
                        }
                    }
                ],
            }
        }

    def test_discover_channel_art_tracks_follows_more_playlist_dedupes_and_handles_errors(self):
        from registry import art_tracks

        artist_payload = {
            "contents": {
                "singleColumnBrowseResultsRenderer": {
                    "tabs": [{
                        "tabRenderer": {
                            "content": {
                                "sectionListRenderer": {
                                    "contents": [
                                        {
                                            "musicShelfRenderer": {
                                                "title": {"runs": [{"text": "Top songs"}]},
                                                "bottomEndpoint": {
                                                    "browseEndpoint": {"browseId": "VLOLAK5uy_more123"}
                                                },
                                                "contents": [
                                                    self._song_item("vid_a", "Love Shot"),
                                                    self._song_item("vid_b", "으르렁 Growl"),
                                                ],
                                            }
                                        },
                                        {
                                            "musicShelfRenderer": {
                                                "title": {"runs": [{"text": "Albums"}]},
                                                "contents": [self._song_item("vid_ignore", "Album Item")],
                                            }
                                        },
                                    ]
                                }
                            }
                        }
                    }]
                }
            }
        }
        more_payload = {
            "contents": {
                "twoColumnBrowseResultsRenderer": {
                    "secondaryContents": {
                        "sectionListRenderer": {
                            "contents": [{
                                "musicPlaylistShelfRenderer": {
                                    "contents": [
                                        self._song_item("vid_b", "으르렁 Growl"),
                                        self._song_item("vid_c", "Tempo"),
                                    ]
                                }
                            }]
                        }
                    }
                }
            }
        }

        calls = []

        class _FakeSession:
            def post(self, url, json=None, headers=None, timeout=None):
                calls.append((url, json["browseId"], json["context"]["client"]["clientName"]))
                if json["browseId"] == "UC_exo":
                    return _FakeResponse(artist_payload)
                return _FakeResponse(more_payload)

        found = art_tracks.discover_channel_art_tracks("UC_exo", session=_FakeSession())
        self.assertEqual(
            found,
            [
                {"video_id": "vid_a", "title": "Love Shot"},
                {"video_id": "vid_b", "title": "으르렁 Growl"},
                {"video_id": "vid_c", "title": "Tempo"},
            ],
        )
        self.assertEqual(calls[0][1:], ("UC_exo", "WEB_REMIX"))
        self.assertEqual(calls[1][1:], ("VLOLAK5uy_more123", "WEB_REMIX"))

        class _ErrorSession:
            def post(self, url, json=None, headers=None, timeout=None):
                return _FakeResponse({}, status_code=500)

        with redirect_stdout(io.StringIO()):
            self.assertEqual(art_tracks.discover_channel_art_tracks("UC_exo", session=_ErrorSession()), [])

        class _BadJsonSession:
            def post(self, url, json=None, headers=None, timeout=None):
                return _FakeResponse({}, status_code=200, json_error=True)

        with redirect_stdout(io.StringIO()):
            self.assertEqual(art_tracks.discover_channel_art_tracks("UC_exo", session=_BadJsonSession()), [])

    def test_is_official_art_track_validates_description_duration_and_filters(self):
        from registry import art_tracks

        good_meta = {
            "description": "Provided to YouTube by SM Entertainment\n\nLove Shot · EXO\n\nAuto-generated by YouTube.",
            "duration": 200,
            "tags": ["EXO", "Love Shot"],
            "contains_synthetic_media": False,
        }
        self.assertTrue(art_tracks.is_official_art_track("Love Shot", good_meta))
        self.assertFalse(art_tracks.is_official_art_track("Love Shot", {**good_meta, "description": "Provided to YouTube only"}))
        self.assertFalse(art_tracks.is_official_art_track("Love Shot", {**good_meta, "description": "Auto-generated by YouTube only"}))
        self.assertFalse(art_tracks.is_official_art_track("Love Shot", {**good_meta, "duration": 30}))
        self.assertFalse(art_tracks.is_official_art_track("Love Shot", {**good_meta, "duration": 900}))
        self.assertFalse(art_tracks.is_official_art_track("Love Shot (Instrumental)", good_meta))
        self.assertFalse(art_tracks.is_official_art_track("Love Shot", {**good_meta, "tags": ["Suno"]}))
        self.assertFalse(art_tracks.is_official_art_track("Love Shot", {**good_meta, "tags": ["SM Classics"]}))

    def test_sync_art_tracks_filters_channels_upserts_snapshots_and_groups(self):
        from registry import art_tracks

        add_channel(self.conn, "UC_exo", "kpop", "EXO", "wikidata")
        add_channel(self.conn, "UC_shared", "kpop", "Shared", "manual")
        add_channel(self.conn, "UC_manual", "kpop", "Manual", "manual_video")
        self.conn.execute("UPDATE channels SET is_shared = 1 WHERE channel_id = 'UC_shared'")
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (1, 'UC_exo', 'EXO 엑소 ''Love Shot'' MV', '2026-01-01')"
        )
        add_video(self.conn, "mv_ls", "UC_exo", title="EXO 엑소 'Love Shot' MV", song_id=1)
        self.conn.execute(
            "INSERT INTO rejected_videos (video_id, channel_id, title, checked_at) "
            "VALUES ('already_rej', 'UC_exo', 'Old', '2026-01-01')"
        )
        self.conn.commit()

        discovered_calls = []

        def _fake_discover(channel_id, session=None):
            discovered_calls.append(channel_id)
            return [
                {"video_id": "mv_ls", "title": "Love Shot"},
                {"video_id": "already_rej", "title": "Old"},
                {"video_id": "at_ls", "title": "Love Shot"},
                {"video_id": "not_art", "title": "Fan Upload"},
            ]

        fake_meta = {
            "https://www.youtube.com/watch?v=at_ls": {
                "views": 145_000_000,
                "duration": 200,
                "release_date": "2018.12.13",
                "tags": ["EXO"],
                "description": "Provided to YouTube by SM\n\nAuto-generated by YouTube.",
                "contains_synthetic_media": False,
            },
            "https://www.youtube.com/watch?v=not_art": {
                "views": 500,
                "duration": 200,
                "release_date": "2020.01.01",
                "tags": [],
                "description": "Regular user upload",
                "contains_synthetic_media": False,
            },
        }

        with mock.patch.object(art_tracks, "discover_channel_art_tracks", side_effect=_fake_discover), \
             mock.patch.object(art_tracks.youtube_api, "batch_fetch_metadata", return_value=fake_meta) as fetch, \
             mock.patch.object(song_grouping, "call_gemini", side_effect=AssertionError("AI must not run")), \
             redirect_stdout(io.StringIO()):
            summary = art_tracks.sync_art_tracks("kpop", use_ai=False)

        self.assertEqual(discovered_calls, ["UC_exo"])
        self.assertEqual(
            set(fetch.call_args[0][0]),
            {
                "https://www.youtube.com/watch?v=at_ls",
                "https://www.youtube.com/watch?v=not_art",
            },
        )
        self.assertEqual(summary["channels_checked"], 1)
        self.assertEqual(summary["added"], 1)
        self.assertEqual(summary["rejected"], 1)

        row = self.conn.execute(
            "SELECT song_id, video_kind, published_at FROM videos WHERE video_id = 'at_ls'"
        ).fetchone()
        self.assertEqual(row["song_id"], 1)
        self.assertEqual(row["video_kind"], "audio")
        self.assertEqual(row["published_at"], "2018-12-13T00:00:00Z")

        snap = self.conn.execute(
            "SELECT views FROM view_snapshots WHERE video_id = 'at_ls'"
        ).fetchone()
        self.assertEqual(snap["views"], 145_000_000)

        rejected_ids = {r["video_id"] for r in self.conn.execute("SELECT video_id FROM rejected_videos")}
        self.assertIn("not_art", rejected_ids)
        self.assertNotIn("at_ls", rejected_ids)


class RecheckRejectedAndCliTest(unittest.TestCase):
    def setUp(self):
        self.conn = make_db(keep_open=True)
        self.addCleanup(self.conn.really_close)
        patcher = mock.patch.object(db, "get_connection", return_value=self.conn)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_recheck_rejected_videos_rescues_newly_allowed_and_respects_shared_gate(self):
        add_channel(self.conn, "UC_bp", "kpop", "BLACKPINK", "wikidata")
        add_channel(self.conn, "UC_gated", "kpop", "Broadcast TV", "manual")
        self.conn.execute(
            "UPDATE channels SET is_shared = 1, require_confirmed_artist = 1 WHERE channel_id = 'UC_gated'"
        )
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (1, 'UC_bp', 'BLACKPINK - ''STAY'' M/V', '2026-01-01')"
        )
        add_video(self.conn, "bp_mv", "UC_bp", title="BLACKPINK - 'STAY' M/V", song_id=1)
        self.conn.executemany(
            "INSERT INTO rejected_videos (video_id, channel_id, title, checked_at) VALUES (?, ?, ?, '2026-01-01')",
            [
                ("bp_inki", "UC_bp", "BLACKPINK - 'STAY' 1106 SBS Inkigayo"),
                ("bp_behind", "UC_bp", "BLACKPINK SBS Inkigayo Behind"),
                ("bp_short", "UC_bp", "BLACKPINK - 'STAY' Dance Video"),
                ("sh_bp", "UC_gated", "BLACKPINK - 'STAY' 1106 SBS Inkigayo"),
                ("sh_other", "UC_gated", "Untracked Act - 'Song' Dance Video"),
            ],
        )
        self.conn.commit()

        fetched_urls = []

        def _fake_fetch(urls, **kwargs):
            fetched_urls.extend(urls)
            return {
                "https://www.youtube.com/watch?v=bp_inki": {
                    "views": 12_345_678,
                    "duration": 230,
                    "release_date": "2016.11.06",
                    "tags": ["BLACKPINK"],
                    "description": "",
                    "contains_synthetic_media": False,
                },
                "https://www.youtube.com/watch?v=bp_short": {
                    "views": 1000,
                    "duration": 25,
                    "release_date": "2016.11.06",
                    "tags": [],
                    "description": "",
                    "contains_synthetic_media": False,
                },
                "https://www.youtube.com/watch?v=sh_bp": {
                    "views": 5_000_000,
                    "duration": 230,
                    "release_date": "2016.11.06",
                    "tags": [],
                    "description": "",
                    "contains_synthetic_media": False,
                },
            }

        with mock.patch.object(catalog, "batch_fetch_metadata", side_effect=_fake_fetch), \
             mock.patch.object(song_grouping, "call_gemini", side_effect=AssertionError("AI must not run")), \
             redirect_stdout(io.StringIO()):
            summary = catalog.recheck_rejected_videos("kpop", use_ai=False)

        self.assertEqual(
            set(fetched_urls),
            {
                "https://www.youtube.com/watch?v=bp_inki",
                "https://www.youtube.com/watch?v=bp_short",
                "https://www.youtube.com/watch?v=sh_bp",
            },
        )
        self.assertEqual(summary["rescued"], 2)

        rows = {
            r["video_id"]: r["song_id"]
            for r in self.conn.execute("SELECT video_id, song_id FROM videos")
        }
        self.assertEqual(rows["bp_inki"], 1)
        self.assertEqual(rows["sh_bp"], 1)
        self.assertNotIn("bp_short", rows)
        self.assertNotIn("bp_behind", rows)
        self.assertNotIn("sh_other", rows)

        rejected = {r["video_id"] for r in self.conn.execute("SELECT video_id FROM rejected_videos")}
        self.assertNotIn("bp_inki", rejected)
        self.assertNotIn("sh_bp", rejected)
        self.assertIn("bp_behind", rejected)
        self.assertIn("bp_short", rejected)
        self.assertIn("sh_other", rejected)

        snaps = dict(self.conn.execute("SELECT video_id, views FROM view_snapshots"))
        self.assertEqual(snaps["bp_inki"], 12_345_678)
        self.assertEqual(snaps["sh_bp"], 5_000_000)

    def test_cli_wires_sync_art_tracks_and_recheck_rejected_subcommands(self):
        from registry import art_tracks

        with mock.patch("sys.argv", [
            "run.py", "sync-art-tracks", "--genre", "kpop", "--channel", "UC_a", "--channel", "UC_b",
        ]), \
             mock.patch.object(run.config, "load_env"), \
             mock.patch.object(run.config, "configure_console"), \
             mock.patch.object(
                 art_tracks, "sync_art_tracks",
                 return_value={"channels_checked": 2, "discovered": 3, "added": 1, "rejected": 0},
             ) as sync_fn, \
             redirect_stdout(io.StringIO()) as out:
            run.main()

        sync_fn.assert_called_once_with("kpop", channel_ids=["UC_a", "UC_b"], use_ai=False)
        self.assertIn(run._PUSH_REMINDER, out.getvalue())

        with mock.patch("sys.argv", [
            "run.py", "recheck-rejected", "--genre", "kpop", "--channel", "UC_a", "--ai",
        ]), \
             mock.patch.object(run.config, "load_env"), \
             mock.patch.object(run.config, "configure_console"), \
             mock.patch.object(
                 catalog, "recheck_rejected_videos",
                 return_value={"channels_checked": 1, "candidates": 2, "rescued": 0},
             ) as recheck_fn, \
             redirect_stdout(io.StringIO()) as out2:
            run.main()

        recheck_fn.assert_called_once_with("kpop", channel_ids=["UC_a"], use_ai=True)
        self.assertNotIn(run._PUSH_REMINDER, out2.getvalue())


if __name__ == "__main__":
    unittest.main()
