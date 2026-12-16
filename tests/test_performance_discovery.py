import contextlib
import io
import sqlite3
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

import requests

from . import context  # puts src/ on sys.path

import charts
import run
from registry import catalog, db, discovery, performance_discovery, regroup
from render import studio_audio
from shared import gemini_client, mv_filter, youtube_api, youtube_upload


EXPECTED_PERFORMANCE_CHANNELS = {
    "UCa6vGFO9ty8v5KZJXQxdhaw": "Jimmy Kimmel Live",
    "UC8-Th83bH_thdKZDJCrn88g": "The Tonight Show Starring Jimmy Fallon",
    "UCMtFAi84ehTSYSE9XoHefig": "The Late Show with Stephen Colbert",
    "UCH1oRy1dINbMVp3UFWrKP0w": "Good Morning America",
    "UCmSQ47G2NHhcjRAm9Px6R3g": "The Kelly Clarkson Show",
    "UCqFzWxSCi39LnW1JKFR3efg": "Saturday Night Live",
    "UC4eYXhJI4-7wSWc8UNRwD4A": "NPR Music",
    "UC9zY_E8mcAo_Oq772LEZq8Q": "THE FIRST TAKE",
    "UC-FQUIVQ-bZiefzBiQAa8Fw": "BBC Radio 1",
    "UCxAICW_LdkfFYwTqTHHE0vg": "MTV",
    "UCq4isO8ZYOZfmvGJ-_1UdIA": "Recording Academy / GRAMMYs",
    "UCb-vZWBeWA5Q2818JmmJiqQ": "Oscars",
    "UCWOA1ZGywLbqmigxE4Qlvuw": "Netflix",
    "UCnLuLSV-Oi0ctqjxGgxFlmg": "Sony Pictures Animation",
    "UCE4pdOAge35Ylr-DJgvllbQ": "Republic Records",
    "UCHF66aWLOxBW4l6VkSrS3cQ": "Coachella",
    "UC-QVOEJcRTmqXTEwUFbPRLA": "Lollapalooza",
    "UC2pmfLm7iq6Ov1UwYrWYkZA": "Vevo",
    "UC2Qw1dzXDBAZPwS7zm37g8g": "COLORS",
}


class _StayOpenConnection:
    def __init__(self, conn: sqlite3.Connection):
        self._conn = conn

    def close(self):
        pass

    def really_close(self):
        self._conn.close()

    def __getattr__(self, name):
        return getattr(self._conn, name)


def _make_db() -> _StayOpenConnection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    db._apply_schema(conn)
    return _StayOpenConnection(conn)


def _seed_channel(
    conn,
    channel_id: str,
    display_name: str,
    *,
    genre: str = "kpop",
    source: str = "wikidata",
    is_shared: int = 0,
    require_confirmed_artist: int = 0,
):
    conn.execute(
        "INSERT OR REPLACE INTO channels "
        "(channel_id, genre, display_name, source, added_date, is_shared, require_confirmed_artist, open_distributor) "
        "VALUES (?, ?, ?, ?, '2026-01-01', ?, ?, 0)",
        (channel_id, genre, display_name, source, is_shared, require_confirmed_artist),
    )


def _seed_song(
    conn,
    song_id: int,
    channel_id: str,
    canonical_title: str,
    videos: list[tuple[str, str, str, int, str | None]],
):
    conn.execute(
        "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
        "VALUES (?, ?, ?, '2026-01-01T00:00:00Z')",
        (song_id, channel_id, canonical_title),
    )
    for vid, v_chan, title, views, kind in videos:
        db.upsert_video(
            conn,
            vid,
            v_chan,
            title,
            f"https://www.youtube.com/watch?v={vid}",
            "2025-06-01T00:00:00Z",
            "2026-01-01",
            song_id=song_id,
            video_kind=kind,
        )
        db.record_snapshot(conn, vid, views, snapshot_date=date.today().isoformat())
    conn.commit()


def _search_response(items: list[tuple[str, str, str | None]], *, empty_message: bool = False) -> dict:
    sections = []
    for vid, title, dur in items:
        renderer = {
            "videoId": vid,
            "title": {"runs": [{"text": title}]},
        }
        if dur is not None:
            renderer["lengthText"] = {"simpleText": dur}
        sections.append({"itemSectionRenderer": {"contents": [{"videoRenderer": renderer}]}})
    if empty_message and not sections:
        sections.append({
            "itemSectionRenderer": {
                "contents": [{"messageRenderer": {"text": {"simpleText": "This channel has no videos matching."}}}]
            }
        })
    return {
        "contents": {
            "twoColumnBrowseResultsRenderer": {
                "tabs": [
                    {
                        "expandableTabRenderer": {
                            "selected": True,
                            "content": {"sectionListRenderer": {"contents": sections}},
                        }
                    }
                ]
            }
        }
    }


def _meta(
    title: str, channel_id: str, *, duration: int = 210, views: int = 5_000_000,
    published_at: str = "2025-10-01T00:00:00Z", tags: list[str] | None = None,
    description: str = "", synthetic: bool = False,
) -> dict:
    return {
        "title": title, "channel_id": channel_id, "views": views, "duration": duration,
        "release_year": 2025, "release_date": "2025.10.01", "published_at": published_at,
        "years_on_chart": 2, "tags": tags or [],
        "description": description, "contains_synthetic_media": synthetic,
    }


class PerformanceSourceConfigTest(unittest.TestCase):
    def test_verified_allowlist_channels_present_and_not_excluded(self):
        sources = discovery.performance_sources("kpop")
        by_id = {entry["channel_id"]: entry for entry in sources}
        excluded = discovery._excluded_channel_ids("kpop")
        for cid, expected_name in EXPECTED_PERFORMANCE_CHANNELS.items():
            with self.subTest(channel=expected_name, channel_id=cid):
                self.assertIn(cid, by_id)
                self.assertTrue(cid.startswith("UC"))
                self.assertEqual(len(cid), 24)
                self.assertNotIn(cid, excluded)
                self.assertIn(by_id[cid]["default_kind"], mv_filter.VIDEO_KINDS)

    def test_adding_channel_is_data_only_via_yaml(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            yaml_path = Path(tmpdir) / "kpop_performance_sources.yaml"
            yaml_path.write_text(
                "channels:\n"
                "  - channel_id: UCcustom1234567890123456\n"
                "    display_name: Custom Late Night\n"
                "    default_kind: stage\n"
                "    studio_live: true\n",
                encoding="utf-8",
            )
            with mock.patch.object(discovery, "CHANNELS_DIR", Path(tmpdir)):
                sources = discovery.performance_sources("kpop")
                self.assertEqual([s["channel_id"] for s in sources], ["UCcustom1234567890123456"])
                self.assertEqual(discovery.studio_live_channel_ids("kpop"), {"UCcustom1234567890123456"})


def _resolve_one(target, title, source_cfg, *, duration=210, **kwargs):
    norm, parses, block_reason = performance_discovery._pre_gate_candidate(
        title, source_cfg, duration=duration, **kwargs,
    )
    if parses is None:
        return performance_discovery.CandidateVerdict(False, reason=block_reason)
    _, verdict = performance_discovery._resolve_candidate_target(
        norm, parses, source_cfg, [target], {target.song_id},
    )
    return verdict


def _target(
    song_id: int,
    artist_names: tuple[str, ...],
    title_variants: tuple[str, ...],
    canonical_title: str,
    *,
    anchor_channel_id: str = "UC_test_anchor",
    franchise_terms: tuple[str, ...] = (),
) -> performance_discovery.SongTarget:
    return performance_discovery.SongTarget(
        song_id=song_id, genre="kpop", anchor_channel_id=anchor_channel_id,
        artist_names=artist_names, title_variants=title_variants,
        franchise_terms=franchise_terms, canonical_title=canonical_title,
    )


class PerformanceTitleFilterAndMatchTest(unittest.TestCase):
    def setUp(self):
        self.sources = {s["channel_id"]: s for s in discovery.performance_sources("kpop")}
        self.aliases = discovery.performance_artist_aliases("kpop")
        self.bts_dynamite = _target(1505, ("BTS", "방탄소년단"), ("dynamite",), "Dynamite")
        self.bts_mic_drop = _target(1615, ("BTS", "방탄소년단"), ("mic drop",), "BTS (방탄소년단) 'MIC Drop (Steve Aoki Remix)' Official MV")
        self.bts_boy_with_luv = _target(1613, ("BTS", "방탄소년단"), ("boy with luv", "작은 것들을 위한 시"), "BTS (방탄소년단) '작은 것들을 위한 시 (Boy With Luv) (feat. Halsey)' Official MV")
        self.bp_hylt = _target(7562, ("Blackpink", "블랙핑크"), ("how you like that",), "BLACKPINK - 'How You Like That' M/V")
        self.bp_pink_venom = _target(7559, ("Blackpink", "블랙핑크"), ("pink venom",), "BLACKPINK - 'Pink Venom' M/V")
        self.rose_apt = _target(7826, ("Rosé", "ROSE", "로제"), ("apt",), "ROSÉ & Bruno Mars - APT. (Official Music Video)")
        self.golden = _target(18151, ("HUNTR/X", *self.aliases.get("HUNTR/X", ())), ("golden",), "“Golden” Official Lyric Video | KPop Demon Hunters | Sony Animation", franchise_terms=("kpop demon hunters",))
        self.twice_feels = _target(9001, ("Twice", "트와이스"), ("the feels",), "TWICE 'The Feels' M/V")
        self.skz_ccb = _target(9002, ("Stray Kids", "스트레이 키즈"), ("chk chk boom",), "Stray Kids 'Chk Chk Boom' M/V")
        self.dean_love = _target(9003, ("DEAN",), ("love",), "DEAN - love")
        self.jennie_solo = _target(7563, ("Jennie", "제니"), ("solo",), "JENNIE - 'SOLO' M/V")
        self.lisa_money = _target(7583, ("Lisa", "리사"), ("money",), "MONEY")
        self.twice_takedown = _target(9004, ("Twice", "트와이스"), ("takedown",), "TWICE 'Takedown'")
        self.itzy_sneakers = _target(553, ("Itzy", "있지"), ("sneakers",), 'ITZY “SNEAKERS” M/V @ITZY')
        self.jk_seven = _target(1471, ("Jung Kook", "Jungkook", "정국"), ("seven",), "정국 (Jung Kook) 'Seven' Official MV")
        self.jk_snty = _target(1381, ("Jung Kook", "Jungkook", "정국"), ("standing next to you",), "정국 (Jung Kook) 'Standing Next to You' Official MV")
        self.aespa_bm = _target(9005, ("aespa", "에스파"), ("black mamba",), "aespa 'Black Mamba' MV")

    def test_admitted_real_performance_fixtures_and_buckets(self):
        cases = [
            (self.golden, "UCa6vGFO9ty8v5KZJXQxdhaw", "EJAE, Audrey Nuna & REI AMI from KPop Demon Hunters - Golden (Glowin’ Version)", "stage", "LIVE"),
            (self.bts_mic_drop, "UCa6vGFO9ty8v5KZJXQxdhaw", "BTS - Mic Drop Remix", "stage", "LIVE"),
            (self.golden, "UC8-Th83bH_thdKZDJCrn88g", "EJAE, Audrey Nuna and Rei Ami from KPop Demon Hunters: Golden | The Tonight Show", "stage", "LIVE"),
            (self.bts_dynamite, "UC8-Th83bH_thdKZDJCrn88g", "BTS: Dynamite | The Tonight Show Starring Jimmy Fallon", "stage", "LIVE"),
            (self.bts_dynamite, "UC8-Th83bH_thdKZDJCrn88g", "BTS, Jimmy Fallon and The Roots Sing Dynamite | The Tonight Show", "stage", "LIVE"),
            (self.bp_hylt, "UC8-Th83bH_thdKZDJCrn88g", "BLACKPINK: How You Like That (The Tonight Show: At Home Edition)", "stage", "LIVE"),
            (self.bts_boy_with_luv, "UCMtFAi84ehTSYSE9XoHefig", '"Boy With Luv" - BTS (LIVE on The Late Show)', "stage", "LIVE"),
            (self.bts_dynamite, "UCMtFAi84ehTSYSE9XoHefig", 'BTS: "Dynamite"', "stage", "LIVE"),
            (self.bts_dynamite, "UCH1oRy1dINbMVp3UFWrKP0w", "BTS performs ‘Dynamite’ l GMA", "stage", "LIVE"),
            (self.twice_feels, "UCmSQ47G2NHhcjRAm9Px6R3g", "TWICE Performs 'The Feels' | The Kelly Clarkson Show", "stage", "LIVE"),
            (self.bts_boy_with_luv, "UCqFzWxSCi39LnW1JKFR3efg", "BTS: Boy with Luv (Live) - SNL", "stage", "LIVE"),
            (self.bts_mic_drop, "UCqFzWxSCi39LnW1JKFR3efg", "BTS: Mic Drop (Live) - SNL", "stage", "LIVE"),
            (self.bts_dynamite, "UC4eYXhJI4-7wSWc8UNRwD4A", "BTS - Dynamite | Tiny Desk Concert", "stage", "LIVE"),
            (self.skz_ccb, "UC9zY_E8mcAo_Oq772LEZq8Q", "Stray Kids - Chk Chk Boom -Japanese ver.- / THE FIRST TAKE", "stage", "LIVE"),
            (self.bts_dynamite, "UC-FQUIVQ-bZiefzBiQAa8Fw", "BTS - Dynamite in the Live Lounge", "stage", "LIVE"),
            (self.bts_dynamite, "UCxAICW_LdkfFYwTqTHHE0vg", "BTS Is “Dynamite” In Their Animated 2020 VMA Performance 🧨✨MTV", "stage", "LIVE"),
            (self.bp_pink_venom, "UCxAICW_LdkfFYwTqTHHE0vg", 'BLACKPINK Performs "Pink Venom" | 2022 VMAs | MTV', "stage", "LIVE"),
            (self.bts_dynamite, "UCq4isO8ZYOZfmvGJ-_1UdIA", "BTS Performs “Dynamite” LIVE at the 2021 GRAMMYs", "stage", "LIVE"),
            (self.golden, "UCb-vZWBeWA5Q2818JmmJiqQ", "HUNTR/X Performs “Golden” LIVE at the 98th Oscars", "stage", "LIVE"),
            (self.bp_hylt, "UCHF66aWLOxBW4l6VkSrS3cQ", "BLACKPINK - How You Like That - Live at Coachella 2023", "stage", "LIVE"),
            (self.dean_love, "UC2Qw1dzXDBAZPwS7zm37g8g", "DEAN - love | A COLORS SHOW", "performance", "PERF"),
            (self.golden, "UCWOA1ZGywLbqmigxE4Qlvuw", "“Golden” Official Choreography | KPop Demon Hunters | Netflix", "dance_practice", "DANCE"),
            (self.golden, "UCE4pdOAge35Ylr-DJgvllbQ", "“Golden” KPop Demon Hunters (Soundtrack from the Netflix Film) | HUNTR/X", "audio", "AUDIO"),
        ]
        for target, cid, title, expected_kind, expected_bucket in cases:
            with self.subTest(title=title, cid=cid):
                verdict = _resolve_one(target, title, self.sources[cid], duration=210)
                self.assertTrue(verdict.admitted, msg=f"Expected admit, got block reason: {verdict.reason}")
                self.assertEqual(verdict.video_kind, expected_kind)
                self.assertEqual(mv_filter.view_source_bucket(title, video_kind=verdict.video_kind), expected_bucket)

    def test_blocked_real_non_performance_fixtures(self):
        cases = [
            (self.bp_hylt, "UCa6vGFO9ty8v5KZJXQxdhaw", "Jimmy Kimmel Interviews BLACKPINK!", 443),
            (self.bts_dynamite, "UCxAICW_LdkfFYwTqTHHE0vg", "BTS Nervous For VMAs Performance Debut With “Dynamite” (Extended Interview) | MTV", 250),
            (self.bts_dynamite, "UCxAICW_LdkfFYwTqTHHE0vg", "BTS Tease “Dynamite” Performance At The VMAs | #MTVFreshOut", 348),
            (self.rose_apt, "UC8-Th83bH_thdKZDJCrn88g", "ROSÉ Reminisces on Her BLACKPINK Audition, Shows Jimmy How to Play the APT. Drinking Game (Extended)", 442),
            (self.golden, "UC8-Th83bH_thdKZDJCrn88g", 'EJAE, Audrey Nuna & Rei Ami from KPop Demon Hunters Get Surprised with Platinum Record for "Golden"', 777),
            (self.golden, "UC8-Th83bH_thdKZDJCrn88g", 'EJAE, Audrey Nuna and Rei Ami from KPop Demon Hunters Take On a Demon, Talk and Perform "Golden"', 650),
            (self.golden, "UCb-vZWBeWA5Q2818JmmJiqQ", "‘Golden’ from ‘KPop Demon Hunters’ Wins Best Original Song | 98th Oscars Speech (2026)", 105),
            (self.golden, "UCb-vZWBeWA5Q2818JmmJiqQ", "Golden from Kpop Demon Hunters Best Original Song Press Room Speech | 98th Oscars (2026)", 478),
            (self.bts_dynamite, "UCH1oRy1dINbMVp3UFWrKP0w", "BTS talks new single ‘Dynamite’ l GMA", 180),
            (self.bts_dynamite, "UCa6vGFO9ty8v5KZJXQxdhaw", "Jimmy Kimmel Monologue - BTS Dynamite", 300),
            (self.bp_hylt, "UC8-Th83bH_thdKZDJCrn88g", "Try Not to Laugh Challenge with BLACKPINK", 255),
            (self.rose_apt, "UC8-Th83bH_thdKZDJCrn88g", "Charades with Kate McKinnon and ROSÉ | The Tonight Show Starring Jimmy Fallon", 418),
            (self.bp_hylt, "UCa6vGFO9ty8v5KZJXQxdhaw", "BLACKPINK Teaches Guillermo the How You Like That Dance", 160),
            (self.bts_dynamite, "UCqFzWxSCi39LnW1JKFR3efg", "BTS: Dynamite Sketch - SNL", 240),
            (self.bts_dynamite, "UCqFzWxSCi39LnW1JKFR3efg", "Weekend Update: BTS Dynamite - SNL", 240),
            (self.golden, "UCmSQ47G2NHhcjRAm9Px6R3g", "'Golden' from Kpop Demon Hunters | Kelly Clarkson Kellyoke Cover", 161),
            (self.bts_dynamite, "UC-FQUIVQ-bZiefzBiQAa8Fw", "Olivia Rodrigo - Dynamite (BTS Cover) in the Live Lounge", 200),
            (self.golden, "UCmSQ47G2NHhcjRAm9Px6R3g", "Kelly Clarkson Sings 'Golden' | The Kelly Clarkson Show", 190),
            (self.bts_dynamite, "UCq4isO8ZYOZfmvGJ-_1UdIA", "Watch BTS, KEITH URBAN & Audience Reactions At The 2022 GRAMMYs", 140),
            (self.bts_dynamite, "UCa6vGFO9ty8v5KZJXQxdhaw", "Behind the Scenes with Jimmy Kimmel & BTS - Dynamite", 293),
            (self.bts_dynamite, "UC8-Th83bH_thdKZDJCrn88g", "BTS: Dynamite (Behind The Scenes) | The Tonight Show", 240),
            (self.rose_apt, "UC8-Th83bH_thdKZDJCrn88g", "ROSÉ: APT./toxic till the end Medley | The Tonight Show Starring Jimmy Fallon", 343),
            (self.bts_dynamite, "UC8-Th83bH_thdKZDJCrn88g", "BTS: Dynamite / Butter | The Tonight Show Starring Jimmy Fallon", 310),
            (self.bts_dynamite, "UC8-Th83bH_thdKZDJCrn88g", "BTS: Dynamite + Butter | The Tonight Show", 310),
            (self.bts_dynamite, "UC4eYXhJI4-7wSWc8UNRwD4A", "BTS: Tiny Desk (Home) Concert", 847),
            (self.bts_dynamite, "UCxAICW_LdkfFYwTqTHHE0vg", "BTS - Dynamite VMA Performance | MTV #Shorts", 120),
            (self.skz_ccb, "UC9zY_E8mcAo_Oq772LEZq8Q", "Stray Kids - Chk Chk Boom -Japanese ver.- / THE FIRST TAKE", 39),
            (self.bts_dynamite, "UC8-Th83bH_thdKZDJCrn88g", "BTS: Dynamite | The Tonight Show Starring Jimmy Fallon", 89),
            (self.golden, "UC8-Th83bH_thdKZDJCrn88g", "Harry Styles: Golden | The Tonight Show Starring Jimmy Fallon", 210),
            (self.bts_dynamite, "UCH1oRy1dINbMVp3UFWrKP0w", "Taio Cruz performs ‘Dynamite’ l GMA", 210),
            (self.jennie_solo, "UC-FQUIVQ-bZiefzBiQAa8Fw", "Clean Bandit - Solo in the Live Lounge", 210),
            (self.lisa_money, "UCHF66aWLOxBW4l6VkSrS3cQ", "Pink Floyd - Money - Live at Coachella 2023", 210),
            (self.bts_dynamite, "UC8-Th83bH_thdKZDJCrn88g", "BTS: Butter | The Tonight Show Starring Jimmy Fallon", 210),
        ]
        for target, cid, title, duration in cases:
            with self.subTest(title=title, duration=duration):
                self.assertFalse(_resolve_one(target, title, self.sources[cid], duration=duration).admitted, msg=f"Expected block for {title!r}")

    def test_blocked_sentence_performer_slots(self):
        cases = [
            (self.twice_takedown, "UCH1oRy1dINbMVp3UFWrKP0w", "Twice told 'Kpop Demon Hunters' director this about singing 'Takedown' | GMA", 119),
            (self.bts_dynamite, "UCH1oRy1dINbMVp3UFWrKP0w", 'Jimmy asks BTS about performing "Dynamite" at the VMAs | GMA', 180),
            (self.bts_dynamite, "UCH1oRy1dINbMVp3UFWrKP0w", 'BTS on what it was like singing "Dynamite" for the first time', 180),
            (self.bts_dynamite, "UCxAICW_LdkfFYwTqTHHE0vg", 'Why BTS almost did not perform "Dynamite" at the VMAs | MTV', 180),
            (self.bts_dynamite, "UCxAICW_LdkfFYwTqTHHE0vg", 'Why BTS almost did not have a "Dynamite" VMA Performance | MTV', 180),
            (self.bts_dynamite, "UCxAICW_LdkfFYwTqTHHE0vg", 'Jimmy asks BTS about their "Dynamite" VMA Performance | MTV', 180),
            (self.bts_dynamite, "UCH1oRy1dINbMVp3UFWrKP0w", 'BTS and why they loved singing "Dynamite" | GMA', 180),
            (self.bts_dynamite, "UCH1oRy1dINbMVp3UFWrKP0w", 'BTS, on what it was like singing "Dynamite" | GMA', 180),
            (self.bts_dynamite, "UCxAICW_LdkfFYwTqTHHE0vg", 'BTS Is Nervous About Their "Dynamite" VMA Performance | MTV', 180),
            (self.bts_dynamite, "UC8-Th83bH_thdKZDJCrn88g", 'BTS and Jimmy Surprise Unsuspecting Fans While They Sing "Dynamite" | The Tonight Show', 250),
            (self.itzy_sneakers, "UCMtFAi84ehTSYSE9XoHefig", 'Why ITZY "SNEAKERS"', 197),
            (self.rose_apt, "UCq4isO8ZYOZfmvGJ-_1UdIA", 'Why ROSÉ & Bruno Mars Almost Did Not Open The 2026 Grammys With "APT." Performance', 191),
        ]
        for target, cid, title, duration in cases:
            with self.subTest(title=title, cid=cid):
                self.assertFalse(_resolve_one(target, title, self.sources[cid], duration=duration).admitted, msg=f"Expected block for {title!r}")

    def test_admitted_generalized_format_families(self):
        cases = [
            (self.rose_apt, "UC-FQUIVQ-bZiefzBiQAa8Fw", "ROSÉ - APT. in the Radio 1 Live Lounge", "stage", "LIVE"),
            (self.rose_apt, "UCq4isO8ZYOZfmvGJ-_1UdIA", 'ROSÉ & Bruno Mars Open The 2026 Grammys With A Rock-Fueled "APT." Performance', "stage", "LIVE"),
            (self.rose_apt, "UCq4isO8ZYOZfmvGJ-_1UdIA", 'ROSÉ & Bruno Mars Open the 2026 GRAMMYs with “APT.” 🔥', "stage", "LIVE"),
            (self.rose_apt, "UCq4isO8ZYOZfmvGJ-_1UdIA", 'ROSÉ & Bruno Mars Close The 2026 Grammys With "APT." Performance', "stage", "LIVE"),
            (self.itzy_sneakers, "UCMtFAi84ehTSYSE9XoHefig", 'ITZY "SNEAKERS"', "stage", "LIVE"),
            (self.itzy_sneakers, "UCMtFAi84ehTSYSE9XoHefig", 'ITZY "SNEAKERS" (LIVE on The Late Show)', "stage", "LIVE"),
            (self.jk_seven, "UC-FQUIVQ-bZiefzBiQAa8Fw", "Jung Kook - 'Seven' in the Live Lounge", "stage", "LIVE"),
            (self.jk_snty, "UC8-Th83bH_thdKZDJCrn88g", "Jung Kook: Standing Next to You | The Tonight Show Starring Jimmy Fallon", "stage", "LIVE"),
            (self.aespa_bm, "UCH1oRy1dINbMVp3UFWrKP0w", "aespa performs their debut single ‘Black Mamba’ l GMA", "stage", "LIVE"),
        ]
        for target, cid, title, expected_kind, expected_bucket in cases:
            with self.subTest(title=title, cid=cid):
                verdict = _resolve_one(target, title, self.sources[cid], duration=200)
                self.assertTrue(verdict.admitted, msg=f"Expected admit, got block reason: {verdict.reason}")
                self.assertEqual(verdict.video_kind, expected_kind)
                self.assertEqual(mv_filter.view_source_bucket(title, video_kind=verdict.video_kind), expected_bucket)


class InnerTubeSearchErrorTest(unittest.TestCase):
    def test_error_alert_raises_and_never_silently_skips(self):
        fake_session = mock.MagicMock()
        fake_resp = mock.MagicMock()
        fake_resp.json.return_value = {
            "alerts": [{"alertRenderer": {"type": "ERROR", "text": {"simpleText": "Channel unavailable"}}}]
        }
        fake_session.post.return_value = fake_resp

        with self.assertRaises(performance_discovery._InnerTubeSearchError) as ctx:
            performance_discovery.search_channel_innertube(
                "UC8-Th83bH_thdKZDJCrn88g", "BTS Dynamite", session=fake_session,
            )
        self.assertIn("Channel unavailable", str(ctx.exception))

    def test_unrecognized_payload_raises(self):
        fake_session = mock.MagicMock()
        fake_resp = mock.MagicMock()
        fake_resp.json.return_value = {"unexpected": True}
        fake_session.post.return_value = fake_resp

        with self.assertRaises(performance_discovery._InnerTubeSearchError):
            performance_discovery.search_channel_innertube(
                "UC8-Th83bH_thdKZDJCrn88g", "BTS Dynamite", session=fake_session,
            )

    def test_http_failure_raises(self):
        fake_session = mock.MagicMock()
        fake_session.post.side_effect = requests.ConnectionError("network down")

        with self.assertRaises(performance_discovery._InnerTubeSearchError):
            performance_discovery.search_channel_innertube(
                "UC8-Th83bH_thdKZDJCrn88g", "BTS Dynamite", session=fake_session,
            )

    def test_valid_empty_channel_search_returns_empty_list(self):
        fake_session = mock.MagicMock()
        fake_resp = mock.MagicMock()
        fake_resp.json.return_value = _search_response([], empty_message=True)
        fake_session.post.return_value = fake_resp

        hits = performance_discovery.search_channel_innertube(
            "UC-QVOEJcRTmqXTEwUFbPRLA", "BTS Dynamite", session=fake_session,
        )
        self.assertEqual(hits, [])

    def test_playlist_only_search_response_returns_empty_list(self):
        fake_session = mock.MagicMock()
        fake_resp = mock.MagicMock()
        fake_resp.json.return_value = {
            "contents": {
                "twoColumnBrowseResultsRenderer": {
                    "tabs": [
                        {
                            "expandableTabRenderer": {
                                "selected": True,
                                "content": {
                                    "sectionListRenderer": {
                                        "contents": [
                                            {"itemSectionRenderer": {"contents": [{"playlistRenderer": {"playlistId": "PL123"}}]}}
                                        ]
                                    }
                                },
                            }
                        }
                    ]
                }
            }
        }
        fake_session.post.return_value = fake_resp

        hits = performance_discovery.search_channel_innertube(
            "UC2pmfLm7iq6Ov1UwYrWYkZA", "BTS Dynamite", session=fake_session,
        )
        self.assertEqual(hits, [])

    def test_non_search_tab_response_raises(self):
        fake_session = mock.MagicMock()
        fake_resp = mock.MagicMock()
        fake_resp.json.return_value = {
            "contents": {
                "twoColumnBrowseResultsRenderer": {
                    "tabs": [
                        {"tabRenderer": {"selected": True, "content": {"sectionListRenderer": {"contents": []}}}}
                    ]
                }
            }
        }
        fake_session.post.return_value = fake_resp

        with self.assertRaises(performance_discovery._InnerTubeSearchError):
            performance_discovery.search_channel_innertube(
                "UC8-Th83bH_thdKZDJCrn88g", "BTS Dynamite", session=fake_session,
            )


class DiscoveryWorkflowAndProductionCallersTest(unittest.TestCase):
    def test_attaches_verified_performances_dedups_existing_and_uses_zero_gemini(self):
        conn = _make_db()
        self.addCleanup(conn.really_close)
        _seed_channel(conn, "UCLkAepWjdylmXSltofFvsYQ", "BTS")
        _seed_song(
            conn,
            1505,
            "UCLkAepWjdylmXSltofFvsYQ",
            "Dynamite",
            [("gdZLi9oWNZg", "UCLkAepWjdylmXSltofFvsYQ", "BTS (방탄소년단) 'Dynamite' Official MV", 2_000_000_000, "mv")],
        )
        # Seed a video already in DB on another channel to verify cross-channel dedup.
        _seed_channel(conn, "UCother12345678901234567", "Other Tracked", source="manual", is_shared=1)
        db.upsert_video(
            conn,
            "alreadyInDb",
            "UCother12345678901234567",
            "BTS: Dynamite | The Tonight Show Starring Jimmy Fallon",
            "https://www.youtube.com/watch?v=alreadyInDb",
            "2020-09-29T00:00:00Z",
            "2026-01-01",
            song_id=1505,
            video_kind="stage",
        )
        conn.commit()

        fallon_cid = "UC8-Th83bH_thdKZDJCrn88g"
        bbc_cid = "UC-FQUIVQ-bZiefzBiQAa8Fw"

        def fake_search(channel_id, query, session=None):
            if channel_id == fallon_cid:
                return [
                    {"video_id": "lPi7cQGNqcM", "title": "BTS: Dynamite | The Tonight Show Starring Jimmy Fallon", "duration": 294},
                    {"video_id": "alreadyInDb", "title": "BTS: Dynamite | The Tonight Show Starring Jimmy Fallon", "duration": 294},
                    {"video_id": "fanSpoof123", "title": "BTS: Dynamite | The Tonight Show Starring Jimmy Fallon", "duration": 294},
                    {"video_id": "interview01", "title": "BTS Talks Dynamite | The Tonight Show", "duration": 360},
                ]
            if channel_id == bbc_cid:
                return [
                    {"video_id": "HkjOky9FL04", "title": "BTS - Dynamite in the Live Lounge", "duration": 216},
                ]
            return []

        fetched_urls: list[str] = []

        def fake_batch_fetch(urls, **kwargs):
            fetched_urls.extend(urls)
            return {
                "https://www.youtube.com/watch?v=lPi7cQGNqcM": _meta(
                    "BTS: Dynamite | The Tonight Show Starring Jimmy Fallon",
                    fallon_cid,
                    duration=294,
                    views=80_000_000,
                ),
                # Spoofed/fan re-upload whose actual channelId does not match allowlist.
                "https://www.youtube.com/watch?v=fanSpoof123": _meta(
                    "BTS: Dynamite | The Tonight Show Starring Jimmy Fallon",
                    "UCfanReupload00000000000",
                    duration=294,
                    views=1_000_000,
                ),
                "https://www.youtube.com/watch?v=HkjOky9FL04": _meta(
                    "BTS - Dynamite in the Live Lounge",
                    bbc_cid,
                    duration=216,
                    views=40_000_000,
                ),
            }

        with mock.patch.object(db, "get_connection", return_value=conn), \
             mock.patch.object(performance_discovery, "search_channel_innertube", side_effect=fake_search), \
             mock.patch.object(youtube_api, "batch_fetch_metadata", side_effect=fake_batch_fetch), \
             mock.patch.object(gemini_client, "call_gemini", side_effect=AssertionError("Gemini must not be called")):
            summary = performance_discovery.discover_performances(
                "kpop",
                song_ids=[1505],
                channel_ids=[fallon_cid, bbc_cid],
                dry_run=False,
            )

        # alreadyInDb and interview01 must be filtered BEFORE videos.list.
        self.assertNotIn("https://www.youtube.com/watch?v=alreadyInDb", fetched_urls)
        self.assertNotIn("https://www.youtube.com/watch?v=interview01", fetched_urls)
        self.assertEqual(summary["added"], 2)
        # Only 1 song still exists (never minted a new song).
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM songs").fetchone()[0], 1)

        rows = {
            r["video_id"]: dict(r)
            for r in conn.execute("SELECT video_id, channel_id, song_id, video_kind FROM videos")
        }
        self.assertEqual(rows["lPi7cQGNqcM"]["song_id"], 1505)
        self.assertEqual(rows["lPi7cQGNqcM"]["video_kind"], "stage")
        self.assertEqual(rows["HkjOky9FL04"]["song_id"], 1505)
        self.assertEqual(rows["HkjOky9FL04"]["video_kind"], "stage")
        self.assertNotIn("fanSpoof123", rows)

        # Verify performance_source channels are stored with source='performance_source'.
        ch_source = conn.execute(
            "SELECT source, is_shared, require_confirmed_artist FROM channels WHERE channel_id = ?",
            (fallon_cid,),
        ).fetchone()
        self.assertEqual((ch_source["source"], ch_source["is_shared"], ch_source["require_confirmed_artist"]), ("performance_source", 1, 1))

        # Production caller 1: charts.compute_chart includes attached performance views and LIVE bucket.
        with mock.patch.object(db, "get_connection", return_value=conn), \
             mock.patch.object(charts.snapshot, "take_snapshot", return_value=0):
            chart_rows = charts.compute_chart("kpop_alltime", limit=10)
        self.assertEqual(len(chart_rows), 1)
        self.assertEqual(chart_rows[0]["views"], 2_000_000_000 + 80_000_000 + 40_000_000)
        buckets = dict(mv_filter.parse_view_sources(chart_rows[0]["view_sources"]))
        self.assertIn("MV", buckets)
        self.assertIn("LIVE", buckets)

        # Verify charts._select_studio_audio_sibling honors studio_live via compute_chart when a stage leads.
        conn.execute(
            "UPDATE view_snapshots SET views = 5000000000 WHERE video_id = 'HkjOky9FL04'"
        )
        conn.commit()
        with mock.patch.object(db, "get_connection", return_value=conn), \
             mock.patch.object(charts.snapshot, "take_snapshot", return_value=0):
            bbc_lead = charts.compute_chart("kpop_alltime", limit=10)
        self.assertEqual(bbc_lead[0]["id"], "HkjOky9FL04")
        self.assertNotIn("audio_url", bbc_lead[0])

        conn.execute(
            "UPDATE view_snapshots SET views = 6000000000 WHERE video_id = 'lPi7cQGNqcM'"
        )
        conn.commit()
        with mock.patch.object(db, "get_connection", return_value=conn), \
             mock.patch.object(charts.snapshot, "take_snapshot", return_value=0):
            fallon_lead = charts.compute_chart("kpop_alltime", limit=10)
        self.assertEqual(fallon_lead[0]["id"], "lPi7cQGNqcM")
        self.assertEqual(fallon_lead[0]["audio_url"], "https://www.youtube.com/watch?v=gdZLi9oWNZg")

        # Production caller 2: catalog.sync_videos skips performance_source channels (0 prefetch/walk).
        fake_yt = mock.MagicMock()
        with mock.patch.object(db, "get_connection", return_value=conn), \
             mock.patch.object(catalog, "get_client", return_value=fake_yt):
            catalog.sync_videos(channel_ids=[fallon_cid, bbc_cid], use_ai=False)
        fake_yt.channels.assert_not_called()
        fake_yt.playlistItems.assert_not_called()

        # Production caller 3: studio_audio & charts respect studio_live config.
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "reg.db"
            disk_conn = sqlite3.connect(db_file)
            conn._conn.backup(disk_conn)
            disk_conn.close()
            # BBC Radio 1 Live Lounge has studio_live: true -> keeps its own live studio audio.
            self.assertFalse(
                studio_audio.should_pair_studio_audio(
                    {"url": "https://www.youtube.com/watch?v=HkjOky9FL04", "title": "BTS - Dynamite in the Live Lounge"},
                    cache_dir=Path(tmpdir),
                    db_path=db_file,
                )
            )
            # Jimmy Fallon TV stage has studio_live: false -> pairs studio audio.
            self.assertTrue(
                studio_audio.should_pair_studio_audio(
                    {"url": "https://www.youtube.com/watch?v=lPi7cQGNqcM", "title": "BTS: Dynamite | The Tonight Show Starring Jimmy Fallon"},
                    cache_dir=Path(tmpdir),
                    db_path=db_file,
                )
            )

        # Production caller 4: regroup on ungrouped performance_source video stays attach-only with 0 Gemini calls.
        conn.execute("UPDATE videos SET song_id = NULL WHERE video_id = 'lPi7cQGNqcM'")
        conn.commit()
        with mock.patch.object(db, "get_connection", return_value=conn), \
             mock.patch.object(gemini_client, "call_gemini", side_effect=AssertionError("Gemini must not be called")):
            regroup.regroup_all(genre="kpop", use_ai=True)
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM songs").fetchone()[0], 1)

    def test_listed_uploads_and_excluded_songs_take_no_performance(self):
        conn = _make_db()
        self.addCleanup(conn.really_close)
        bts = "UCLkAepWjdylmXSltofFvsYQ"
        _seed_channel(conn, bts, "BTS")
        _seed_song(conn, 1505, bts, "Dynamite", [("gdZLi9oWNZg", bts, "BTS (방탄소년단) 'Dynamite' Official MV", 2_000_000_000, "mv")])
        _seed_song(conn, 1506, bts, "Butter", [("butterMv001", bts, "BTS (방탄소년단) 'Butter' Official MV", 900_000_000, "mv")])

        fallon_cid = "UC8-Th83bH_thdKZDJCrn88g"
        bbc_cid = "UC-FQUIVQ-bZiefzBiQAa8Fw"
        dynamite_title = "BTS: Dynamite | The Tonight Show Starring Jimmy Fallon"
        butter_title = "BTS: Butter | The Tonight Show Starring Jimmy Fallon"

        def fake_search(channel_id, query, session=None):
            if channel_id == fallon_cid:
                return [
                    {"video_id": "lPi7cQGNqcM", "title": dynamite_title, "duration": 294},
                    {"video_id": "butterStage", "title": butter_title, "duration": 200},
                    # Search shows Dynamite, the verified title is Butter.
                    {"video_id": "swapStage01", "title": dynamite_title, "duration": 200},
                ]
            if channel_id == bbc_cid:
                return [{"video_id": "HkjOky9FL04", "title": "BTS - Dynamite in the Live Lounge", "duration": 216}]
            return []

        fetched_urls: list[str] = []

        def fake_batch_fetch(urls, **kwargs):
            fetched_urls.extend(urls)
            meta = {
                "lPi7cQGNqcM": _meta(dynamite_title, fallon_cid, duration=294, views=80_000_000),
                "butterStage": _meta(butter_title, fallon_cid, duration=200, views=30_000_000),
                "swapStage01": _meta(butter_title, fallon_cid, duration=200, views=20_000_000),
                "HkjOky9FL04": _meta("BTS - Dynamite in the Live Lounge", bbc_cid, duration=216, views=40_000_000),
            }
            return {f"https://www.youtube.com/watch?v={vid}": m for vid, m in meta.items()}

        with mock.patch.object(db, "get_connection", return_value=conn), \
             mock.patch.object(performance_discovery, "search_channel_innertube", side_effect=fake_search), \
             mock.patch.object(youtube_api, "batch_fetch_metadata", side_effect=fake_batch_fetch), \
             mock.patch.object(
                 performance_discovery.discovery, "excluded_song_ids",
                 return_value=frozenset({"butterMv001", "HkjOky9FL04"}),
             ), \
             mock.patch.object(gemini_client, "call_gemini", side_effect=AssertionError("Gemini must not be called")), \
             contextlib.redirect_stdout(io.StringIO()):
            summary = performance_discovery.discover_performances(
                "kpop", song_ids=[1505, 1506], channel_ids=[fallon_cid, bbc_cid], dry_run=False,
            )

        # A listed upload and a stage of a song holding a listed upload are blocked before videos.list.
        self.assertNotIn("https://www.youtube.com/watch?v=HkjOky9FL04", fetched_urls)
        self.assertNotIn("https://www.youtube.com/watch?v=butterStage", fetched_urls)
        # A stage that resolves to the excluded song only after verification is blocked too.
        self.assertIn("https://www.youtube.com/watch?v=swapStage01", fetched_urls)
        rows = {r["video_id"]: r["song_id"] for r in conn.execute("SELECT video_id, song_id FROM videos")}
        self.assertEqual(rows, {"gdZLi9oWNZg": 1505, "butterMv001": 1506, "lPi7cQGNqcM": 1505})
        self.assertEqual(summary["added"], 1)

    def test_preexisting_allowlisted_channel_keeps_source_behavior(self):
        conn = _make_db()
        self.addCleanup(conn.really_close)

        spa_cid = "UCnLuLSV-Oi0ctqjxGgxFlmg"  # Sony Pictures Animation (manual_video)
        rep_cid = "UCE4pdOAge35Ylr-DJgvllbQ"  # Republic Records (manual)
        atl_cid = "UCe4LM_eKc9ywRmVuBm5pjQg"  # Atlantic Records (wikidata)
        nflx_cid = "UCWOA1ZGywLbqmigxE4Qlvuw"  # Netflix (manual_video)
        bbc_cid = "UC-FQUIVQ-bZiefzBiQAa8Fw"  # BBC Radio 1 (allowlisted studio_live: true, here pre-existing manual_video)

        _seed_channel(conn, spa_cid, "Sony Pictures Animation", source="manual_video", is_shared=0)
        _seed_channel(conn, rep_cid, "Republic Records", source="manual", is_shared=0)
        _seed_channel(conn, atl_cid, "Atlantic Records", source="wikidata", is_shared=0)
        _seed_channel(conn, nflx_cid, "Netflix", source="manual_video", is_shared=0)
        _seed_channel(conn, bbc_cid, "BBC Radio 1", source="manual_video", is_shared=0)

        # Ungrouped manual_video / manual / wikidata uploads on allowlisted channels.
        db.upsert_video(
            conn, "yebNIHKAC4A", spa_cid,
            '“Golden” Official Lyric Video | KPop Demon Hunters | Sony Animation',
            "https://www.youtube.com/watch?v=yebNIHKAC4A",
            "2025-06-20T00:00:00Z", "2026-01-01", song_id=None, video_kind="lyric",
        )
        db.upsert_video(
            conn, "repTrack001", rep_cid,
            '“Soda Pop” Official Lyric Video | KPop Demon Hunters',
            "https://www.youtube.com/watch?v=repTrack001",
            "2025-06-20T00:00:00Z", "2026-01-01", song_id=None, video_kind="lyric",
        )
        db.upsert_video(
            conn, "atlTrack001", atl_cid,
            "ROSÉ & Bruno Mars - APT. (Official Music Video)",
            "https://www.youtube.com/watch?v=atlTrack001",
            "2024-10-18T00:00:00Z", "2026-01-01", song_id=None, video_kind="mv",
        )
        db.upsert_video(
            conn, "nflxTrack01", nflx_cid,
            '“How It’s Done” Official Song Clip | KPop Demon Hunters | Netflix',
            "https://www.youtube.com/watch?v=nflxTrack01",
            "2025-06-20T00:00:00Z", "2026-01-01", song_id=None, video_kind="mv",
        )
        conn.commit()

        # 1. regroup_all must NOT treat pre-existing non-performance_source channels as attach-only.
        with mock.patch.object(db, "get_connection", return_value=conn), \
             mock.patch.object(regroup.grouping_audit, "run_regroup_handoff"):
            regroup.regroup_all(genre="kpop", use_ai=False)

        vids = {
            r["video_id"]: r["song_id"]
            for r in conn.execute("SELECT video_id, song_id FROM videos")
        }
        self.assertIsNotNone(vids.get("yebNIHKAC4A"))
        self.assertIsNotNone(vids.get("repTrack001"))
        self.assertIsNotNone(vids.get("atlTrack001"))
        self.assertIsNotNone(vids.get("nflxTrack01"))

        # 2. catalog.sync_videos must NOT skip pre-existing manual/wikidata allowlisted channels.
        fake_yt = mock.MagicMock()
        fake_yt.channels.return_value.list.return_value.execute.return_value = {"items": []}
        with mock.patch.object(db, "get_connection", return_value=conn), \
             mock.patch.object(catalog, "get_client", return_value=fake_yt):
            catalog.sync_videos(channel_ids=[rep_cid, atl_cid], use_ai=False)
        fake_yt.channels.assert_called()

        # 3 & 4. charts.compute_chart and studio_audio must NOT apply studio_live to a pre-existing
        # non-performance_source channel even though its ID has studio_live: true in the allowlist.
        _seed_channel(conn, "UCLkAepWjdylmXSltofFvsYQ", "BTS", source="wikidata", is_shared=0)
        _seed_song(
            conn, 1505, "UCLkAepWjdylmXSltofFvsYQ", "Dynamite",
            [
                ("gdZLi9oWNZg", "UCLkAepWjdylmXSltofFvsYQ", "BTS 'Dynamite' Official MV", 2_000_000_000, "mv"),
                ("bbcStage001", bbc_cid, "BTS - Dynamite (Live Stage)", 5_000_000_000, "stage"),
            ],
        )
        with mock.patch.object(db, "get_connection", return_value=conn), \
             mock.patch.object(charts.snapshot, "take_snapshot", return_value=0):
            rows = charts.compute_chart("kpop_alltime", limit=10)
        dyn = next(r for r in rows if r["id"] == "bbcStage001")
        self.assertEqual(dyn.get("audio_url"), "https://www.youtube.com/watch?v=gdZLi9oWNZg")

        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "reg.db"
            disk_conn = sqlite3.connect(db_file)
            conn._conn.backup(disk_conn)
            disk_conn.close()
            self.assertTrue(
                studio_audio.should_pair_studio_audio(
                    {"url": "https://www.youtube.com/watch?v=bbcStage001", "title": "BTS - Dynamite (Live Stage)"},
                    cache_dir=Path(tmpdir),
                    db_path=db_file,
                )
            )

    def test_load_song_targets_resolves_member_solo_and_subunit_on_group_channel(self):
        conn = _make_db()
        self.addCleanup(conn.really_close)
        bts_cid = "UCLkAepWjdylmXSltofFvsYQ"
        twice_cid = "UCzgxx_DM2Dcb9Y1spb9mUJA"
        nct_cid = "UCwgtORdDtUKhpjE1VBv6XfA"
        _seed_channel(conn, bts_cid, "BTS", source="wikidata", is_shared=0)
        _seed_channel(conn, twice_cid, "Twice", source="wikidata", is_shared=0)
        _seed_channel(conn, nct_cid, "NCT", source="wikidata", is_shared=0)

        _seed_song(
            conn, 1471, bts_cid, "정국 (Jung Kook) ‘Seven’ Stage CAM @ The One Show",
            [
                ("QU9c0053UAU", bts_cid, "정국 (Jung Kook) 'Seven (feat. Latto)' Official MV", 600_000_000, "mv"),
                ("1QYBiNRu1ok", bts_cid, "정국 (Jung Kook) 'Seven (feat. Latto)' Official Performance Video", 100_000_000, "performance"),
            ],
        )
        _seed_song(
            conn, 1381, bts_cid, "정국 (Jung Kook) 'Standing Next to You' Lyric Video",
            [("UNo0TG9LwwI", bts_cid, "정국 (Jung Kook) 'Standing Next to You' Official MV", 300_000_000, "mv")],
        )
        _seed_song(
            conn, 1473, bts_cid, "정국 (Jung Kook) '3D (feat. Jack Harlow) - Sped Up' Visualizer",
            [("mHNCM-YALSA", bts_cid, "정국 (Jung Kook) '3D (feat. Jack Harlow)' Official MV", 250_000_000, "mv")],
        )
        _seed_song(
            conn, 20863, bts_cid, "정국 (Jung Kook) 'Dreamers' @ FIFA World Cup Qatar 2022 Opening Ceremony",
            [("jEdfjuG0Fx4", bts_cid, "정국 (Jung Kook) 'Dreamers' @ FIFA World Cup Qatar 2022 Opening Ceremony", 200_000_000, "stage")],
        )
        _seed_song(
            conn, 21703, bts_cid, "Agust D '대취타' MV",
            [("qGjAWJ2zWWI", bts_cid, "Agust D '대취타' MV", 450_000_000, "mv")],
        )
        _seed_song(
            conn, 6637, twice_cid, 'NAYEON "POP!" M/V',
            [("f6YDKF0LVWw", twice_cid, 'NAYEON "POP!" M/V', 280_000_000, "mv")],
        )
        _seed_song(
            conn, 1931, nct_cid, "NCT U 엔시티 유 'BOSS' MV",
            [("0AUFyFEt35g", nct_cid, "NCT U 엔시티 유 'BOSS' MV", 200_000_000, "mv")],
        )
        _seed_song(
            conn, 1505, bts_cid, "Dynamite",
            [
                ("gdZLi9oWNZg", bts_cid, "BTS (방탄소년단) 'Dynamite' Official MV", 2_000_000_000, "mv"),
                ("eRnJFpDt1uk", bts_cid, "j-hope 'Dynamite (Tropical Remix)' @ Lollapalooza 2022", 5_000_000, "stage"),
            ],
        )

        targets = {
            t.song_id: t
            for t in performance_discovery.load_song_targets(
                conn, "kpop", song_ids=[1471, 1381, 1473, 20863, 21703, 6637, 1931, 1505],
            )
        }
        sources = {s["channel_id"]: s for s in discovery.performance_sources("kpop")}

        for sid in (1471, 1381, 1473, 20863):
            self.assertIn("Jung Kook", targets[sid].artist_names)
            self.assertNotIn("BTS", targets[sid].artist_names)

        self.assertIn("Agust D", targets[21703].artist_names)
        self.assertNotIn("BTS", targets[21703].artist_names)
        self.assertIn("NAYEON", targets[6637].artist_names)
        self.assertNotIn("Twice", targets[6637].artist_names)
        self.assertIn("NCT U", targets[1931].artist_names)
        self.assertNotIn("NCT", targets[1931].artist_names)

        # Group song with one member remix clip still resolves to the group, not the member.
        self.assertIn("BTS", targets[1505].artist_names)
        self.assertNotIn("j-hope", targets[1505].artist_names)

        # Member solo targets now admit their real TV/radio performances.
        v_seven = _resolve_one(
            targets[1471],
            "Jung Kook - 'Seven' in the Live Lounge",
            sources["UC-FQUIVQ-bZiefzBiQAa8Fw"],
            duration=193,
        )
        self.assertTrue(v_seven.admitted, msg=f"Expected admit, got {v_seven.reason}")

        v_snty = _resolve_one(
            targets[1381],
            "Jung Kook: Standing Next to You | The Tonight Show Starring Jimmy Fallon",
            sources["UC8-Th83bH_thdKZDJCrn88g"],
            duration=238,
        )
        self.assertTrue(v_snty.admitted, msg=f"Expected admit, got {v_snty.reason}")

    def test_dry_run_does_not_mutate_db(self):
        conn = _make_db()
        self.addCleanup(conn.really_close)
        _seed_channel(conn, "UCLkAepWjdylmXSltofFvsYQ", "BTS")
        _seed_song(
            conn,
            1505,
            "UCLkAepWjdylmXSltofFvsYQ",
            "Dynamite",
            [("gdZLi9oWNZg", "UCLkAepWjdylmXSltofFvsYQ", "BTS (방탄소년단) 'Dynamite' Official MV", 2_000_000_000, "mv")],
        )
        fallon_cid = "UC8-Th83bH_thdKZDJCrn88g"

        with mock.patch.object(db, "get_connection", return_value=conn), \
             mock.patch.object(
                 performance_discovery,
                 "search_channel_innertube",
                 return_value=[{"video_id": "lPi7cQGNqcM", "title": "BTS: Dynamite | The Tonight Show Starring Jimmy Fallon", "duration": 294}],
             ), \
             mock.patch.object(
                 youtube_api,
                 "batch_fetch_metadata",
                 return_value={
                     "https://www.youtube.com/watch?v=lPi7cQGNqcM": _meta(
                         "BTS: Dynamite | The Tonight Show Starring Jimmy Fallon", fallon_cid, duration=294,
                     )
                 },
             ):
            summary = performance_discovery.discover_performances(
                "kpop", song_ids=[1505], channel_ids=[fallon_cid], dry_run=True,
            )

        self.assertEqual(summary["admitted"], 1)
        self.assertEqual(summary["added"], 0)
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0], 1)
        self.assertEqual(
            conn.execute("SELECT COUNT(*) FROM channels WHERE channel_id = ?", (fallon_cid,)).fetchone()[0],
            0,
        )

    def test_failed_channel_search_prints_channel_and_reason(self):
        conn = _make_db()
        self.addCleanup(conn.really_close)
        _seed_channel(conn, "UCLkAepWjdylmXSltofFvsYQ", "BTS")
        _seed_song(
            conn,
            1505,
            "UCLkAepWjdylmXSltofFvsYQ",
            "Dynamite",
            [("gdZLi9oWNZg", "UCLkAepWjdylmXSltofFvsYQ", "BTS (방탄소년단) 'Dynamite' Official MV", 2_000_000_000, "mv")],
        )
        fallon_cid = "UC8-Th83bH_thdKZDJCrn88g"
        buf = io.StringIO()
        with mock.patch.object(db, "get_connection", return_value=conn), \
             mock.patch.object(
                 performance_discovery,
                 "search_channel_innertube",
                 side_effect=performance_discovery._InnerTubeSearchError("unrecognized search response"),
             ), \
             contextlib.redirect_stdout(buf):
            summary = performance_discovery.discover_performances(
                "kpop", song_ids=[1505], channel_ids=[fallon_cid], dry_run=True,
            )
        out = buf.getvalue()
        self.assertIn(fallon_cid, out)
        self.assertIn("unrecognized search response", out)
        self.assertEqual(len(summary["errors"]), 1)

    def test_cli_discover_performances_wires_arguments(self):
        with mock.patch("registry.performance_discovery.discover_performances") as mock_discover:
            mock_discover.return_value = {
                "songs_checked": 1,
                "channels_checked": 2,
                "candidates": 3,
                "admitted": 1,
                "blocked": 2,
                "added": 0,
                "errors": [],
                "by_channel": {},
                "admitted_by_bucket": {},
            }
            with mock.patch("sys.argv", [
                "run.py", "discover-performances",
                "--genre", "kpop", "--song-id", "18151", "--dry-run",
            ]):
                run.main()
        mock_discover.assert_called_once_with(
            "kpop",
            song_ids=[18151],
            top=None,
            channel_ids=None,
            dry_run=True,
        )

    def test_ranked_description_intro_covers_tv_and_session_channels(self):
        cumulative = youtube_upload.default_chart_description_intro("kpop_alltime")
        gained = youtube_upload.default_chart_description_intro("kpop_weekly_gainers")
        for intro in (cumulative, gained):
            self.assertIn("TV", intro)
            self.assertIn("session", intro)
            self.assertIn("official broadcast performance channels", intro)
            self.assertNotIn("\u2014", intro)


def _run_dry_discover(conn, song_ids: list[int], hits_by_cid: dict[str, list[dict]]) -> dict[str, int]:
    fake_meta = {
        f"https://www.youtube.com/watch?v={h['video_id']}": _meta(h["title"], cid, duration=h.get("duration", 200))
        for cid, hits in hits_by_cid.items()
        for h in hits
    }
    with mock.patch.object(db, "get_connection", return_value=conn), \
         mock.patch.object(performance_discovery, "search_channel_innertube", side_effect=lambda cid, q: list(hits_by_cid.get(cid, []))), \
         mock.patch.object(youtube_api, "batch_fetch_metadata", return_value=fake_meta):
        summary = performance_discovery.discover_performances(
            "kpop", song_ids=song_ids, channel_ids=list(hits_by_cid), dry_run=True,
        )
    return {
        item["video_id"]: item["song_id"]
        for items in summary["admitted_by_bucket"].values()
        for item in items
    }


class SongVariantAndDisambiguationTest(unittest.TestCase):
    def test_extract_title_variants_drops_tour_show_event_and_preserves_exact_song(self):
        norm = performance_discovery._norm_key

        back_door_vars = performance_discovery._extract_title_variants(
            'Stray Kids "Back Door" M/V',
            [
                'Stray Kids "Back Door" M/V',
                '【LIVE】『Stray Kids 2nd World Tour “MANIAC” ENCORE in JAPAN』 / 「Back Door」',
                'Stray Kids『Back Door -Japanese ver.-』Special Performance Movie (「バズリズム02」 OA)',
                'Back Door',
            ],
            ("Stray Kids",),
        )
        bd_keys = {norm(v) for v in back_door_vars}
        self.assertIn("back door", bd_keys)
        self.assertNotIn("maniac", bd_keys)

        thunderous_vars = performance_discovery._extract_title_variants(
            'Stray Kids "소리꾼(Thunderous)" M/V',
            [
                'Stray Kids "소리꾼(Thunderous)" M/V',
                '【LIVE】『Stray Kids 2nd World Tour “MANIAC” ENCORE in JAPAN』 / 「Thunderous」',
            ],
            ("Stray Kids",),
        )
        th_keys = {norm(v) for v in thunderous_vars}
        self.assertIn("thunderous", th_keys)
        self.assertNotIn("maniac", th_keys)

        run_bts_vars = performance_discovery._extract_title_variants(
            "[CHOREOGRAPHY] BTS (방탄소년단) '달려라 방탄 (Run BTS)' Dance Practice",
            [
                "[CHOREOGRAPHY] BTS (방탄소년단) '달려라 방탄 (Run BTS)' Dance Practice",
                "Run BTS",
            ],
            ("BTS", "방탄소년단"),
        )
        rb_keys = {norm(v) for v in run_bts_vars}
        self.assertIn("run bts", rb_keys)
        self.assertNotIn("run", rb_keys)

        like_jennie_vars = performance_discovery._extract_title_variants(
            "JENNIE - like JENNIE (Official Video)",
            ["JENNIE - like JENNIE (Official Video)", "like JENNIE"],
            ("Jennie", "제니"),
        )
        lj_keys = {norm(v) for v in like_jennie_vars}
        self.assertIn("like jennie", lj_keys)
        self.assertNotIn("like", lj_keys)

        whiplash_vars = performance_discovery._extract_title_variants(
            "aespa 에스파 'Whiplash' MV",
            [
                "aespa 에스파 'Whiplash' MV",
                "aespa - Whiplash (The Seasons) | KBS WORLD TV 241114",
            ],
            ("Aespa", "에스파"),
        )
        self.assertNotIn("the seasons", {norm(v) for v in whiplash_vars})

        supernova_vars = performance_discovery._extract_title_variants(
            "aespa 에스파 'Supernova' MV",
            [
                "aespa 에스파 'Supernova' MV",
                "aespa - SUPERNOVA (The Seasons) | KBS WORLD TV 241114",
                "KENZIE X aespa 'Supernova (KENZIE RE:WORKS)' MV",
            ],
            ("Aespa", "에스파"),
        )
        sn_keys = {norm(v) for v in supernova_vars}
        self.assertNotIn("the seasons", sn_keys)
        self.assertNotIn("kenzie re works", sn_keys)

        iu_ttn_vars = performance_discovery._extract_title_variants(
            "[MV] IU(아이유) _ Through the Night(밤편지)",
            [
                "[MV] IU(아이유) _ Through the Night(밤편지)",
                "[IU] Through the Night(밤편지) Concert Live Clip (@ 2017 Tour ‘Palette’)",
            ],
            ("IU", "아이유"),
        )
        ttn_keys = {norm(v) for v in iu_ttn_vars}
        self.assertIn("through the night", ttn_keys)
        self.assertNotIn("palette", ttn_keys)

        iu_blueming_vars = performance_discovery._extract_title_variants(
            "[MV] IU(아이유) _ Blueming(블루밍)",
            [
                "[MV] IU(아이유) _ Blueming(블루밍)",
                "[IU] Blueming Live Clip (2019 IU Tour Concert 'Love, poem')",
            ],
            ("IU", "아이유"),
        )
        bl_keys = {norm(v) for v in iu_blueming_vars}
        self.assertIn("blueming", bl_keys)
        self.assertNotIn("love poem", bl_keys)

        bb_fb_vars = performance_discovery._extract_title_variants(
            "BIGBANG - FANTASTIC BABY M/V",
            [
                "BIGBANG - FANTASTIC BABY M/V",
                "BIGBANG - FANTASTIC BABY (from JAPAN DOME TOUR 2014 ~ 2015 'X')",
                "BIGBANG - FANTASTIC BABY (JAPAN DOME TOUR 2017 -LAST DANCE-)",
            ],
            ("BigBang", "빅뱅"),
        )
        fb_keys = {norm(v) for v in bb_fb_vars}
        self.assertIn("fantastic baby", fb_keys)
        self.assertNotIn("x", fb_keys)
        self.assertNotIn("japan dome tour 2017 last dance", fb_keys)

        # Legitimate cross-script / bilingual translations and Japanese-quoted titles stay intact.
        lsf_vars = performance_discovery._extract_title_variants(
            "LE SSERAFIM (르세라핌) ‘이브, 프시케 그리고 푸른 수염의 아내’ OFFICIAL M/V",
            [
                "LE SSERAFIM (르세라핌) ‘이브, 프시케 그리고 푸른 수염의 아내’ OFFICIAL M/V",
                "Eve, Psyche & The Bluebeard’s wife",
            ],
            ("Le Sserafim", "르세라핌"),
        )
        self.assertIn("eve psyche the bluebeards wife", {norm(v) for v in lsf_vars})

        omg_vars = performance_discovery._extract_title_variants(
            "(G)I-DLE - 「Oh my god」(Japanese ver.) MUSIC VIDEO",
            ["(G)I-DLE - 「Oh my god」(Japanese ver.) MUSIC VIDEO"],
            ("I-dle", "(G)I-DLE", "(여자)아이들"),
        )
        self.assertIn("oh my god", {norm(v) for v in omg_vars})

    def test_discover_performances_order_independent_and_wrong_song_id_isolated(self):
        import itertools

        conn = _make_db()
        self.addCleanup(conn.really_close)

        skz_cid = "UC9rMiEjNaCSsebs31MRDCRA"
        bts_cid = "UCLkAepWjdylmXSltofFvsYQ"
        aespa_cid = "UC9GtSLeksfK4yuJ_g1lgQbg"
        _seed_channel(conn, skz_cid, "Stray Kids", source="wikidata", is_shared=0)
        _seed_channel(conn, bts_cid, "BTS", source="wikidata", is_shared=0)
        _seed_channel(conn, aespa_cid, "Aespa", source="wikidata", is_shared=0)

        _seed_song(
            conn, 12253, skz_cid, 'Stray Kids "Back Door" M/V',
            [
                ("bd_mv", skz_cid, 'Stray Kids "Back Door" M/V', 400_000_000, "mv"),
                ("bd_jp", skz_cid, '【LIVE】『Stray Kids 2nd World Tour “MANIAC” ENCORE in JAPAN』 / 「Back Door」', 10_000_000, "stage"),
            ],
        )
        _seed_song(
            conn, 13734, skz_cid, 'Stray Kids "소리꾼(Thunderous)" M/V',
            [
                ("th_mv", skz_cid, 'Stray Kids "소리꾼(Thunderous)" M/V', 450_000_000, "mv"),
                ("th_jp", skz_cid, '【LIVE】『Stray Kids 2nd World Tour “MANIAC” ENCORE in JAPAN』 / 「Thunderous」', 12_000_000, "stage"),
            ],
        )
        _seed_song(
            conn, 14141, skz_cid, 'Stray Kids "MANIAC" M/V',
            [
                ("mn_mv", skz_cid, 'Stray Kids "MANIAC" M/V', 350_000_000, "mv"),
            ],
        )
        _seed_song(
            conn, 1502, bts_cid, "[CHOREOGRAPHY] BTS (방탄소년단) '달려라 방탄 (Run BTS)' Dance Practice",
            [
                ("rb_dp", bts_cid, "[CHOREOGRAPHY] BTS (방탄소년단) '달려라 방탄 (Run BTS)' Dance Practice", 120_000_000, "dance_practice"),
                ("rb_at", bts_cid, "Run BTS", 80_000_000, "audio"),
            ],
        )
        _seed_song(
            conn, 1372, bts_cid, "[MV] BTS(방탄소년단) _ Run",
            [
                ("rn_mv", bts_cid, "[MV] BTS(방탄소년단) _ Run", 200_000_000, "mv"),
                ("rn_ov", bts_cid, "BTS (방탄소년단) 'RUN' Official MV", 150_000_000, "mv"),
            ],
        )
        _seed_song(
            conn, 2087, aespa_cid, "aespa 에스파 'Whiplash' MV",
            [
                ("wp_mv", aespa_cid, "aespa 에스파 'Whiplash' MV", 250_000_000, "mv"),
                ("wp_ts", aespa_cid, "aespa - Whiplash (The Seasons) | KBS WORLD TV 241114", 5_000_000, "stage"),
            ],
        )
        _seed_song(
            conn, 2092, aespa_cid, "aespa 에스파 'Supernova' MV",
            [
                ("sn_mv", aespa_cid, "aespa 에스파 'Supernova' MV", 260_000_000, "mv"),
                ("sn_ts", aespa_cid, "aespa - SUPERNOVA (The Seasons) | KBS WORLD TV 241114", 6_000_000, "stage"),
            ],
        )

        mtv_cid = "UCxAICW_LdkfFYwTqTHHE0vg"
        fallon_cid = "UC8-Th83bH_thdKZDJCrn88g"

        fake_hits = {
            mtv_cid: [
                {"video_id": "JTRqAcRQSKw", "title": "Stray Kids Performs 'Maniac' | #MTVFreshOut", "duration": 207},
            ],
            fallon_cid: [
                {"video_id": "btsRunVid01", "title": "BTS: Run | The Tonight Show Starring Jimmy Fallon", "duration": 220},
                {"video_id": "btsRunBts01", "title": "BTS: Run BTS | The Tonight Show Starring Jimmy Fallon", "duration": 215},
                {"video_id": "aespaSeas01", "title": "aespa: The Seasons | The Tonight Show Starring Jimmy Fallon", "duration": 205},
            ],
        }
        fake_meta = {
            "https://www.youtube.com/watch?v=JTRqAcRQSKw": _meta("Stray Kids Performs 'Maniac' | #MTVFreshOut", mtv_cid, duration=207),
            "https://www.youtube.com/watch?v=btsRunVid01": _meta("BTS: Run | The Tonight Show Starring Jimmy Fallon", fallon_cid, duration=220),
            "https://www.youtube.com/watch?v=btsRunBts01": _meta("BTS: Run BTS | The Tonight Show Starring Jimmy Fallon", fallon_cid, duration=215),
            "https://www.youtube.com/watch?v=aespaSeas01": _meta("aespa: The Seasons | The Tonight Show Starring Jimmy Fallon", fallon_cid, duration=205),
        }

        def _fake_search(cid, query):
            return list(fake_hits.get(cid, []))

        real_load = performance_discovery.load_song_targets

        # 1. Every permutation of Stray Kids songs attaches MANIAC strictly to 14141,
        #    and every order of BTS RUN / Run BTS and aespa Whiplash / Supernova produces identical results.
        all_targets_map = {t.song_id: t for t in real_load(conn, "kpop", song_ids=[12253, 13734, 14141, 1502, 1372, 2087, 2092])}
        for skz_order in itertools.permutations([12253, 13734, 14141]):
            for bts_order in ([1502, 1372], [1372, 1502]):
                ordered = [all_targets_map[sid] for sid in (*skz_order, *bts_order, 2087, 2092)]
                with mock.patch.object(db, "get_connection", return_value=conn), \
                     mock.patch.object(performance_discovery, "load_song_targets", return_value=ordered), \
                     mock.patch.object(performance_discovery, "search_channel_innertube", side_effect=_fake_search), \
                     mock.patch.object(youtube_api, "batch_fetch_metadata", return_value=fake_meta):
                    summary = performance_discovery.discover_performances(
                        "kpop",
                        song_ids=list(skz_order) + list(bts_order) + [2087, 2092],
                        channel_ids=[mtv_cid, fallon_cid],
                        dry_run=True,
                    )
                assigned = {
                    item["video_id"]: item["song_id"]
                    for items in summary["admitted_by_bucket"].values()
                    for item in items
                }
                self.assertEqual(
                    assigned,
                    {"JTRqAcRQSKw": 14141, "btsRunVid01": 1372, "btsRunBts01": 1502},
                    msg=f"Order-dependent or wrong assignment for order {skz_order}/{bts_order}: {assigned}",
                )

        # 2. Requesting ONLY the wrong candidates (--song-id 13734 12253 1502) must NOT attach MANIAC or RUN.
        with mock.patch.object(db, "get_connection", return_value=conn), \
             mock.patch.object(performance_discovery, "search_channel_innertube", side_effect=_fake_search), \
             mock.patch.object(youtube_api, "batch_fetch_metadata", return_value=fake_meta):
            summary = performance_discovery.discover_performances(
                "kpop",
                song_ids=[13734, 12253, 1502],
                channel_ids=[mtv_cid, fallon_cid],
                dry_run=True,
            )
        assigned = {
            item["video_id"]: item["song_id"]
            for items in summary["admitted_by_bucket"].values()
            for item in items
        }
        self.assertEqual(assigned, {"btsRunBts01": 1502})

    def test_uniqueness_and_best_match_guard_rejects_ambiguous_or_worse_match_any_order(self):
        conn = _make_db()
        self.addCleanup(conn.really_close)

        skz_cid = "UC9rMiEjNaCSsebs31MRDCRA"
        aespa_cid = "UC9GtSLeksfK4yuJ_g1lgQbg"
        _seed_channel(conn, skz_cid, "Stray Kids", source="wikidata", is_shared=0)
        _seed_channel(conn, aespa_cid, "Aespa", source="wikidata", is_shared=0)
        _seed_song(conn, 12253, skz_cid, 'Stray Kids "Back Door" M/V', [("bd_mv", skz_cid, 'Stray Kids "Back Door" M/V', 400_000_000, "mv")])
        _seed_song(conn, 14141, skz_cid, 'Stray Kids "MANIAC" M/V', [("mn_mv", skz_cid, 'Stray Kids "MANIAC" M/V', 350_000_000, "mv")])
        _seed_song(conn, 2087, aespa_cid, "aespa 에스파 'Whiplash' MV", [("wp_mv", aespa_cid, "aespa 에스파 'Whiplash' MV", 250_000_000, "mv")])
        _seed_song(conn, 2092, aespa_cid, "aespa 에스파 'Supernova' MV", [("sn_mv", aespa_cid, "aespa 에스파 'Supernova' MV", 260_000_000, "mv")])

        mtv_cid = "UCxAICW_LdkfFYwTqTHHE0vg"
        fallon_cid = "UC8-Th83bH_thdKZDJCrn88g"

        # Synthetic targets with colliding secondary variants exercise the disambiguation guard directly.
        t_back_door = performance_discovery.SongTarget(
            song_id=12253, genre="kpop", anchor_channel_id=skz_cid,
            artist_names=("Stray Kids",), title_variants=("Back Door", "MANIAC"),
            franchise_terms=(), canonical_title='Stray Kids "Back Door" M/V',
        )
        t_maniac = performance_discovery.SongTarget(
            song_id=14141, genre="kpop", anchor_channel_id=skz_cid,
            artist_names=("Stray Kids",), title_variants=("MANIAC",),
            franchise_terms=(), canonical_title='Stray Kids "MANIAC" M/V',
        )
        t_whiplash = performance_discovery.SongTarget(
            song_id=2087, genre="kpop", anchor_channel_id=aespa_cid,
            artist_names=("Aespa",), title_variants=("Whiplash", "The Seasons"),
            franchise_terms=(), canonical_title="aespa 에스파 'Whiplash' MV",
        )
        t_supernova = performance_discovery.SongTarget(
            song_id=2092, genre="kpop", anchor_channel_id=aespa_cid,
            artist_names=("Aespa",), title_variants=("Supernova", "The Seasons"),
            franchise_terms=(), canonical_title="aespa 에스파 'Supernova' MV",
        )

        fake_hits = {
            mtv_cid: [{"video_id": "JTRqAcRQSKw", "title": "Stray Kids Performs 'Maniac' | #MTVFreshOut", "duration": 207}],
            fallon_cid: [{"video_id": "aespaSeas01", "title": "aespa: The Seasons | The Tonight Show Starring Jimmy Fallon", "duration": 205}],
        }
        fake_meta = {
            "https://www.youtube.com/watch?v=JTRqAcRQSKw": _meta("Stray Kids Performs 'Maniac' | #MTVFreshOut", mtv_cid, duration=207),
            "https://www.youtube.com/watch?v=aespaSeas01": _meta("aespa: The Seasons | The Tonight Show Starring Jimmy Fallon", fallon_cid, duration=205),
        }

        # Exact canonical match (14141) beats secondary variant (12253) regardless of order,
        # and tied secondary variants (2087 vs 2092 on "The Seasons") are rejected as ambiguous.
        for order in (
            [t_back_door, t_maniac, t_whiplash, t_supernova],
            [t_maniac, t_back_door, t_supernova, t_whiplash],
        ):
            with mock.patch.object(db, "get_connection", return_value=conn), \
                 mock.patch.object(performance_discovery, "load_song_targets", return_value=order), \
                 mock.patch.object(performance_discovery, "search_channel_innertube", side_effect=lambda cid, q: list(fake_hits[cid])), \
                 mock.patch.object(youtube_api, "batch_fetch_metadata", return_value=fake_meta):
                summary = performance_discovery.discover_performances(
                    "kpop",
                    song_ids=[t.song_id for t in order],
                    channel_ids=[mtv_cid, fallon_cid],
                    dry_run=True,
                )
            assigned = {
                item["video_id"]: item["song_id"]
                for items in summary["admitted_by_bucket"].values()
                for item in items
            }
            self.assertEqual(assigned, {"JTRqAcRQSKw": 14141})

        # Even when only the worse-matching song_id=[12253] is requested, another tracked song in the DB
        # (14141) is an exact canonical match, so 12253 must NOT claim the video.
        with mock.patch.object(db, "get_connection", return_value=conn), \
             mock.patch.object(performance_discovery, "load_song_targets", return_value=[t_back_door]), \
             mock.patch.object(performance_discovery, "search_channel_innertube", side_effect=lambda cid, q: list(fake_hits[cid])), \
             mock.patch.object(youtube_api, "batch_fetch_metadata", return_value=fake_meta):
            summary = performance_discovery.discover_performances(
                "kpop",
                song_ids=[12253],
                channel_ids=[mtv_cid],
                dry_run=True,
            )
        self.assertEqual(summary["admitted"], 0)

    def test_non_performance_keywords_inside_song_title_admitted_while_outside_rejected(self):
        conn = _make_db()
        self.addCleanup(conn.really_close)
        songs = [
            (6636, "UCzgxx_DM2Dcb9Y1spb9mUJA", "Twice", "k6jqx9kZgPM", 'TWICE "Talk that Talk" M/V'),
            (2289, "UC9GtSLeksfK4yuJ_g1lgQbg", "Aespa", "z2ZjutyxmjA", "aespa 에스파 'Life's Too Short (English Ver.)' MV"),
            (59, "UCQdq-lqPEq_yZ_wP_kuVB9Q", "Ateez", "yW7wZX3Bh-Y", "ATEEZ(에이티즈) - 'Answer' Official MV"),
            (2177, "UCd_test_riize_000000001", "Riize", "gJMHe21B2sQ", "RIIZE 라이즈 'Talk Saxy' MV"),
            (203, "UCtiObj3CsEAdNU6ZPWDsddQ", "Tomorrow X Together", "txtTalk0001", "TOMORROW X TOGETHER 'Talk to You' Official MV"),
        ]
        for sid, cid, artist, vid, title in songs:
            _seed_channel(conn, cid, artist)
            _seed_song(conn, sid, cid, title, [(vid, cid, title, 100_000_000, "mv")])

        hits = {
            "UC8-Th83bH_thdKZDJCrn88g": [
                {"video_id": "adm_ttt", "title": "TWICE: Talk that Talk | The Tonight Show Starring Jimmy Fallon", "duration": 200},
                {"video_id": "adm_lts", "title": "aespa: Life's Too Short | The Tonight Show Starring Jimmy Fallon", "duration": 195},
                {"video_id": "adm_ts", "title": "RIIZE: Talk Saxy | The Tonight Show Starring Jimmy Fallon", "duration": 210},
                {"video_id": "adm_tty", "title": "TOMORROW X TOGETHER: Talk to You | The Tonight Show Starring Jimmy Fallon", "duration": 205},
                {"video_id": "blk_int", "title": "TWICE: Talk that Talk (Extended Interview) | The Tonight Show Starring Jimmy Fallon", "duration": 240},
                {"video_id": "blk_reh", "title": 'TWICE: "Talk that Talk" Rehearsal | The Tonight Show Starring Jimmy Fallon', "duration": 220},
                {"video_id": "blk_tlk", "title": 'TWICE Talks About "Talk that Talk" | The Tonight Show Starring Jimmy Fallon', "duration": 230},
            ],
            "UCa6vGFO9ty8v5KZJXQxdhaw": [
                {"video_id": "adm_ans", "title": "ATEEZ - Answer | Jimmy Kimmel Live", "duration": 225},
                {"video_id": "blk_cov", "title": "ATEEZ - Answer (Cover) | Jimmy Kimmel Live", "duration": 215},
                {"video_id": "blk_qa", "title": 'ATEEZ - "Answer" Q&A | Jimmy Kimmel Live', "duration": 250},
            ],
        }
        assigned = _run_dry_discover(conn, [s[0] for s in songs], hits)
        self.assertEqual(assigned, {"adm_ttt": 6636, "adm_lts": 2289, "adm_ans": 59, "adm_ts": 2177, "adm_tty": 203})

    def test_artist_matching_uses_shared_artist_index_and_alias_main_name(self):
        conn = _make_db()
        self.addCleanup(conn.really_close)
        idle_cid, txt_cid = "UCritGVo7pLJLUS8wEu32vow", "UCtiObj3CsEAdNU6ZPWDsddQ"
        _seed_channel(conn, idle_cid, "I-dle")
        _seed_channel(conn, txt_cid, "Tomorrow X Together")
        _seed_song(conn, 12956, idle_cid, "(여자)아이들((G)I-DLE) - '퀸카 (Queencard)' Official Music Video",
                   [("7HDeem-JaSY", idle_cid, "(여자)아이들((G)I-DLE) - '퀸카 (Queencard)' Official Music Video", 380_000_000, "mv")])
        _seed_song(conn, 358, txt_cid, "[T:TIME] 'Run Away' stage @2019 AAA - TXT (투모로우바이투게더)",
                   [("6yWPfUz0z94", txt_cid, "TXT (투모로우바이투게더) '9와 4분의 3 승강장에서 너를 기다려 (Run Away)' Official MV", 190_000_000, "mv")])
        assigned = _run_dry_discover(conn, [12956, 358], {
            "UC8-Th83bH_thdKZDJCrn88g": [
                {"video_id": "idle_qc01", "title": "(G)I-DLE: Queencard | The Tonight Show Starring Jimmy Fallon", "duration": 200},
                {"video_id": "txt_ra01", "title": "TOMORROW X TOGETHER: Run Away | The Tonight Show Starring Jimmy Fallon", "duration": 210},
            ]
        })
        self.assertEqual(assigned, {"idle_qc01": 12956, "txt_ra01": 358})

    def test_same_song_language_version_ties_resolve_while_different_songs_stay_ambiguous(self):
        conn = _make_db()
        self.addCleanup(conn.really_close)
        ch = {
            "bp": ("UCOmHUn--16B90oW2L6FRR3A", "Blackpink"),
            "tw": ("UCzgxx_DM2Dcb9Y1spb9mUJA", "Twice"),
            "tw_jp": ("UCCRb6nYKaT8tzLA8CwDdUtw", "Twice"),
            "bb": ("UCzw-C7fNfs018R1FzIKnlaA", "BigBang"),
            "gd": ("UC_gd_solo_0000000000001", "G-Dragon"),
            "il": ("UCEpFoWeCMCo5z3EvWaz6hQQ", "Illit"),
            "da": ("UC_distinct_artist_00001", "DistinctAct"),
        }
        for cid, name in ch.values():
            _seed_channel(conn, cid, name)
        seeded = [
            (7615, ch["bp"][0], "bp_orig", "BLACKPINK - '마지막처럼 (AS IF IT'S YOUR LAST)' M/V", 2_100_000_000, "mv"),
            (7610, ch["bp"][0], "bp_jp", "BLACKPINK - AS IF IT'S YOUR LAST (JP Ver.) M/V", 9_000_000, "mv"),
            (21864, ch["bp"][0], "bp_rmx", "BLACKPINK - ‘마지막처럼 (AS IF IT’S YOUR LAST) Remix ver.' 0723 SBS Inkigayo", 22_000_000, "stage"),
            (12310, ch["tw"][0], "tw_orig", 'TWICE "Like OOH-AHH(OOH-AHH하게)" M/V', 655_000_000, "mv"),
            (6789, ch["tw_jp"][0], "tw_jp", 'TWICE「Like OOH-AHH -Japanese ver.-」Making Music Video (short ver.)', 10_000_000, "mv"),
            (14936, ch["bb"][0], "gd_kr", "G-DRAGON - 삐딱하게(CROOKED) M/V", 421_000_000, "mv"),
            (22071, ch["bb"][0], "gd_jp", "G-DRAGON - ピタカゲ (CROOKED) (from 『BIGBANG JAPAN DOME TOUR 2013~2014』)", 10_000_000, "stage"),
            (4724, ch["il"][0], "il_mv", "ILLIT (아일릿) ‘Cherish (My Love)’ Official MV", 175_000_000, "mv"),
            (4719, ch["il"][0], "il_m1", "ILLIT (아일릿) 제39회 골든디스크어워즈 ‘Intro & Cherish (My Love) (Moonlight Remix)’ Dance Practice", 10_000_000, "dance_practice"),
            (4722, ch["il"][0], "il_m2", "ILLIT (아일릿) 2024 MAMA AWARDS ‘Magnetic & Cherish (My Love)’ Dance Practice", 12_000_000, "dance_practice"),
            (9901, ch["da"][0], "da_1", "DistinctAct - '사랑 (Daydream)' Official MV", 50_000_000, "mv"),
            (9902, ch["da"][0], "da_2", "DistinctAct - '영원 (Daydream)' Official MV", 40_000_000, "mv"),
        ]
        for sid, cid, vid, title, views, kind in seeded:
            _seed_song(conn, sid, cid, title, [(vid, cid, title, views, kind)])

        assigned = _run_dry_discover(conn, [s[0] for s in seeded], {
            "UC8-Th83bH_thdKZDJCrn88g": [
                {"video_id": "v_bp", "title": "Blackpink: AS IF IT'S YOUR LAST | The Tonight Show Starring Jimmy Fallon", "duration": 215},
                {"video_id": "v_tw", "title": "Twice: Like OOH-AHH | The Tonight Show Starring Jimmy Fallon", "duration": 210},
                {"video_id": "v_gd", "title": "G-Dragon: CROOKED | The Tonight Show Starring Jimmy Fallon", "duration": 220},
                {"video_id": "v_il", "title": "ILLIT: My Love | The Tonight Show Starring Jimmy Fallon", "duration": 195},
                {"video_id": "v_amb", "title": "DistinctAct: Daydream | The Tonight Show Starring Jimmy Fallon", "duration": 200},
            ]
        })
        self.assertEqual(assigned, {"v_bp": 7615, "v_tw": 12310, "v_gd": 14936, "v_il": 4724})

    def test_hangul_show_suffixes_and_canonical_noise_excluded_without_show_list(self):
        norm = performance_discovery._norm_key
        wh_keys = {norm(v) for v in performance_discovery._extract_title_variants(
            "aespa 에스파 'Whiplash' MV",
            [
                "aespa 에스파 'Whiplash' MV",
                "aespa - Whiplash (지코의 아티스트) | KBS WORLD TV",
                "aespa - Whiplash (이영지의 레인보우) | KBS WORLD TV",
                "aespa - Whiplash [더 시즌즈-이영지의 레인보우] | KBS 241114 방송",
            ],
            ("Aespa", "에스파"),
        )}
        self.assertIn("whiplash", wh_keys)
        self.assertNotIn(norm("지코의 아티스트"), wh_keys)
        self.assertNotIn(norm("이영지의 레인보우"), wh_keys)

        for canon_title, artists, forbidden in (
            ("Monsta X - WHO DO U LOVE? (Audio) ft. French Montana", ("Monsta X",), "audio"),
            ("Jay Park X 1MILLION / 'All I Wanna Do (K) (feat. Hoody & Loco)' [Choreography Version]", ("Jay Park",), "k"),
            ("LE SSERAFIM (르세라핌) 'Kawaii (Prod. Gen Hoshino)' OFFICIAL MV", ("Le Sserafim", "르세라핌"), "prod gen hoshino"),
            ("Jackson Wang - LMLY (3D Performance)", ("Jackson Wang",), "3d performance"),
            ("ITZY - Run Away (Audio Clip)", ("Itzy",), "audio clip"),
            ("Apink Special Album '별의 별' M/V", ("Apink",), "m v"),
        ):
            with self.subTest(canon_title=canon_title):
                cvars = performance_discovery._extract_canonical_variants(canon_title, artists)
                self.assertNotIn(forbidden, {norm(v) for v in cvars}, msg=f"Unexpected junk {forbidden!r} in {cvars}")

        apink_cvars = performance_discovery._extract_canonical_variants("Apink Special Album '별의 별' M/V", ("Apink",))
        self.assertIn(norm("별의 별"), {norm(v) for v in apink_cvars})


if __name__ == "__main__":
    unittest.main()
