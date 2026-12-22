import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from PIL import ImageDraw

import charts
from registry import db, discovery
from render import chart_state, overlay
from shared import config, mv_filter


class ViewSourcesCalculationTest(unittest.TestCase):
    def test_view_source_bucket_maps_all_six_buckets_and_other_fallbacks(self):
        cases = [
            ("BTS (방탄소년단) 'Butter' Official MV", "MV"),
            ("TWICE 'FANCY' Dance Practice Video", "DANCE"),
            ("BLACKPINK - 'How You Like That' DANCE PERFORMANCE VIDEO", "PERF"),
            ("ROSÉ - 'Gone' Live Clip", "LIVE"),
            ("BLACKPINK - 'Typa Girl' (Live at Coachella 2023)", "LIVE"),
            ("Coldplay X BTS - My Universe (Official Lyric Video)", "LYRIC"),
            ("Dua Lipa & BLACKPINK - Kiss and Make Up (Official Audio)", "AUDIO"),
            ("HUNTR/X - Golden (Official Visualizer)", "AUDIO"),
            ("BLACKPINK - Kiss and Make Up (BLACKPINK ARENA TOUR 2018)", "LIVE"),
            ("Coldplay X BTS - My Universe (Live on The Graham Norton Show)", "LIVE"),
            ("Coldplay X BTS - My Universe (Official Acoustic Version)", "AUDIO"),
        ]
        for title, expected in cases:
            with self.subTest(title=title):
                self.assertEqual(mv_filter.view_source_bucket(title), expected)

    def test_view_source_bucket_routes_other_uploads_by_their_format_signal(self):
        cases = [
            ('"Your Idol" | Official Song Clip | KPop Demon Hunters | Sony Animation', "PERF"),
            ('"What It Sounds Like " | Official Song Clip | KPop Demon Hunters | Sony Animation', "PERF"),
            ("HUNTR/X - Takedown | Official Song Clip | KPop Demon Hunters", "PERF"),
            ("Saja Boys - Soda Pop (Official Film Clip)", "PERF"),
            ("[jammin22 house LIVE PERFORMANCES AT HIS ROOM] mushroom24 - meme recorder is mine", "LIVE"),
            ("[은영티비] [가사Lyrics] SINDY HOLIC PROJET Vol.4 'Love Hate' (vocal. 김은영)", "LYRIC"),
            ("정국 Jung Kook (of BTS) featuring Fahad Al Kubaisi - Dreamers | FIFA World Cup 2022 Soundtrack", "MV"),
            ("IVE 아이브 'ELEVEN' MV EXTRA CUT", "MV"),
            ("BIGBANG - 'LOSER' M/V SOLO CLIP : T.O.P", "MV"),
            ("LYRICINEMA(리릭시네마): Min Chae(민채) _ What Can I Do(가을하늘 아래 우리는)", "LYRIC"),
            ("IU - Ending Scene | 2025 Remaster Soundtrack", "MV"),
        ]
        for title, expected in cases:
            for kind in (None, "other"):
                with self.subTest(title=title, video_kind=kind):
                    self.assertEqual(mv_filter.video_kind(title), "other")
                    self.assertEqual(mv_filter.view_source_bucket(title, video_kind=kind), expected)

    def test_view_source_bucket_routes_mv_performance_and_dance_editions_without_moving_song_titles(self):
        perf_mvs = [
            "NewJeans (뉴진스) 'OMG' Official MV (Performance ver.1)",
            "NewJeans (뉴진스) 'Hype Boy' Official MV (Performance ver.2)",
            "(여자)아이들((G)I-DLE) - '퀸카 (Queencard)' M/V (Performance Ver.)",
            "aespa 에스파 'Armageddon' MV (Performance Ver.)",
            "ATEEZ(에이티즈) - ‘HALA HALA (Hearts Awakened, Live Alive)’ Official MV (Performance ver.)",
            "VICTON 빅톤 'EYEZ EYEZ' M/V (Performance.ver)",
            "IZ*ONE (아이즈원) ‘Panorama’ MV Performance Ver.",
        ]
        dance_mvs = [
            "BTS (방탄소년단) 'Dynamite' Official MV (Choreography ver.)",
            "j-hope ‘Killin' It Girl (Solo Version)’ Official MV (Choreography ver.)",
            "LE SSERAFIM (르세라핌) 'Perfect Night' OFFICIAL M/V with OVERWATCH 2 (Choreography ver.)",
            "BTS (방탄소년단) 'Not Today' Official MV (Choreography Version)",
            "BoA 보아 'Only One' MV (Dance ver.)",
            "Girls' Generation 少女時代 'GALAXY SUPERNOVA' MV Dance ver.",
            "[MV] GFRIEND(여자친구) _ FINGERTIP (Choreography A Ver.)",
            "Girls' Generation 少女時代 'PAPARAZZI' MV Dance Edit GOLD",
            "INFINITE BTD M/V DANCE FULL Ver",
            "TEEN TOP '박수'  M/V 안무버전",
            "TXT (투모로우바이투게더) '0X1=LOVESONG (I Know I Love You) feat. Seori' Official MV (Choreo Close-up ver.)",
            "TXT (투모로우바이투게더) '0X1=LOVESONG (I Know I Love You) feat. Seori' Official MV (Choreo Full Shot ver.)",
            "나인뮤지스A [9MUSES A] - '입술에 입술'(Lip 2 Lip) DanceVer mv",
            "[Crayon Pop] 크레용팝 빠빠빠(Bar Bar Bar) - M/V (안무버젼)",
        ]
        plain_mvs = [
            "BTS (방탄소년단) 'Permission to Dance' Official MV",
            'TWICE "Dance The Night Away" M/V',
            "BIGBANG - ‘LAST DANCE’ M/V",
            "(MV)오마이걸(OH MY GIRL)_Dun Dun Dance",
            "ILLIT (아일릿) '빌려온 고양이 (Do the Dance)' Official MV",
            "(MV)온앤오프 (ONF)_춤춰 (Ugly Dance)",
            "SNUPER-Shall We Dance(English version music video)",
        ]

        for title in perf_mvs:
            with self.subTest(perf_mv=title):
                self.assertEqual(mv_filter.video_kind(title), "mv")
                self.assertFalse(mv_filter.needs_studio_audio(title))
                self.assertEqual(mv_filter.view_source_bucket(title), "PERF")
                self.assertEqual(mv_filter.view_source_bucket(title, video_kind="mv"), "PERF")

        for title in dance_mvs:
            with self.subTest(dance_mv=title):
                self.assertEqual(mv_filter.video_kind(title), "mv")
                self.assertFalse(mv_filter.needs_studio_audio(title))
                self.assertEqual(mv_filter.view_source_bucket(title), "DANCE")
                self.assertEqual(mv_filter.view_source_bucket(title, video_kind="mv"), "DANCE")

        for title in plain_mvs:
            with self.subTest(plain_mv=title):
                self.assertEqual(mv_filter.video_kind(title), "mv")
                self.assertFalse(mv_filter.needs_studio_audio(title))
                self.assertEqual(mv_filter.view_source_bucket(title), "MV")
                self.assertEqual(mv_filter.view_source_bucket(title, video_kind="mv"), "MV")

    def test_largest_remainder_percentages_sum_to_100_and_omit_zeros(self):
        # Three-way tie: 33.33% each -> canonical order gets the +1 remainder.
        eq = mv_filter.compute_view_source_percentages({"MV": 1, "DANCE": 1, "PERF": 1})
        self.assertEqual(sum(p for _, p in eq), 100)
        self.assertEqual(eq, [("MV", 34), ("DANCE", 33), ("PERF", 33)])

        # Non-zero slices strictly under 1% stay visible as "<1" while >=1% buckets sum to 100.
        tiny = mv_filter.compute_view_source_percentages({"MV": 999, "DANCE": 1})
        self.assertEqual(tiny, [("MV", 100), ("DANCE", "<1")])

        small = mv_filter.compute_view_source_percentages({"MV": 994, "DANCE": 6})
        self.assertEqual(small, [("MV", 100), ("DANCE", "<1")])

        # Exact 1.0% threshold stays a whole integer percentage.
        exact_one = mv_filter.compute_view_source_percentages({"MV": 990, "DANCE": 10})
        self.assertEqual(exact_one, [("MV", 99), ("DANCE", 1)])

        # Zero-view buckets stay omitted even alongside <1% buckets.
        spot = mv_filter.compute_view_source_percentages({
            "MV": 161_000_000,
            "AUDIO": 148_679_588,
            "LIVE": 445_802,
            "DANCE": 0,
        })
        self.assertEqual(spot, [("MV", 52), ("AUDIO", 48), ("LIVE", "<1")])
        self.assertEqual(sum(p for _, p in spot if isinstance(p, int)), 100)

        # Multiple <1% buckets sort after whole percentages in canonical bucket order.
        multi_sub = mv_filter.compute_view_source_percentages({
            "MV": 500, "DANCE": 200, "PERF": 150, "LIVE": 140, "AUDIO": 4, "LYRIC": 6,
        })
        self.assertEqual(
            multi_sub,
            [("MV", 51), ("DANCE", 20), ("PERF", 15), ("LIVE", 14), ("LYRIC", "<1"), ("AUDIO", "<1")],
        )
        self.assertEqual(sum(p for _, p in multi_sub if isinstance(p, int)), 100)

        # Descending sort regardless of input order.
        ordered = mv_filter.compute_view_source_percentages({
            "AUDIO": 30, "PERF": 640, "DANCE": 70, "MV": 260,
        })
        self.assertEqual(ordered, [("PERF", 64), ("MV", 26), ("DANCE", 7), ("AUDIO", 3)])

    def test_parse_view_sources_accepts_text_and_list_forms_only(self):
        self.assertEqual(
            mv_filter.parse_view_sources(" audio: 3%, mv:65, dance:27, bogus:50, lyric:0 "),
            [("MV", 65), ("DANCE", 27), ("AUDIO", 3)],
        )
        self.assertEqual(
            mv_filter.parse_view_sources([("PERF", 33), ("MV", 33), ("DANCE", 34), ("LIVE", 0)]),
            [("DANCE", 34), ("MV", 33), ("PERF", 33)],
        )
        self.assertEqual(
            mv_filter.parse_view_sources(" live: <1%, audio: 48, mv: 52, dance: 0 "),
            [("MV", 52), ("AUDIO", 48), ("LIVE", "<1")],
        )
        self.assertEqual(
            mv_filter.parse_view_sources([("AUDIO", "<1"), ("MV", 52), ("LIVE", "<1%"), ("PERF", 48), ("DANCE", 0)]),
            [("MV", 52), ("PERF", 48), ("LIVE", "<1"), ("AUDIO", "<1")],
        )
        self.assertEqual(mv_filter.parse_view_sources({"MV": 100}), [])
        self.assertEqual(mv_filter.parse_view_sources(""), [])
        self.assertEqual(mv_filter.parse_view_sources(None), [])


class FilmSoundtrackStudioAudioTest(unittest.TestCase):
    def test_needs_studio_audio_covers_film_song_clips_but_excludes_official_soundtrack_audio(self):
        needs = [
            '"Your Idol" | Official Song Clip | KPop Demon Hunters | Sony Animation',
            '"What It Sounds Like " | Official Song Clip | KPop Demon Hunters | Sony Animation',
            '“Golden” Official Lyric Video | KPop Demon Hunters | Sony Animation',
            '“Takedown” Official Lyric Video feat. Jeongyeon, Jihyo and Chaeyoung from TWICE | KPop Demon Hunters',
            "Hero Song | Official Song Clip | Some Animated Movie",
        ]
        for title in needs:
            with self.subTest(needs=title):
                self.assertTrue(mv_filter.needs_studio_audio(title))

        studio_tracks = [
            '“Golden” KPop Demon Hunters (Soundtrack from the Netflix Film) | HUNTR/X',
            '“Soda Pop” KPop Demon Hunters (Soundtrack from the Netflix Film) | Saja Boys',
            '“TAKEDOWN” (JEONGYEON, JIHYO, CHAEYOUNG) KPop Demon Hunters | TWICE (Official Audio)',
            "BTS 'Butter' Official MV",
        ]
        for title in studio_tracks:
            with self.subTest(studio=title):
                self.assertFalse(mv_filter.needs_studio_audio(title))

    def test_kpop_manual_videos_pins_all_six_kpop_demon_hunters_studio_audio_urls(self):
        by_id = {entry["video_id"]: entry for entry in discovery.manual_videos("kpop")}
        expected = {
            "yebNIHKAC4A": "https://www.youtube.com/watch?v=fPLAgY5bU1Y",
            "983bBbJx0Mk": "https://www.youtube.com/watch?v=9cZ7Nl3Ynxo",
            "QGsevnbItdU": "https://www.youtube.com/watch?v=5TCOCqw1A58",
            "l8Dr7vzMSVE": "https://www.youtube.com/watch?v=nMNvAnkIFyM",
            "cWppAbqm9I8": "https://www.youtube.com/watch?v=mq2dq_KeV0M",
            "TbMEMCvFbZk": "https://www.youtube.com/watch?v=-3WxYln6NWk",
        }
        for vid, url in expected.items():
            with self.subTest(video_id=vid):
                self.assertIn(vid, by_id)
                self.assertEqual(by_id[vid].get("audio_url"), url)

    def test_select_studio_audio_prefers_manual_pin_audio_url(self):
        rep = {"video_id": "yebNIHKAC4A", "title": '“Golden” Official Lyric Video | KPop Demon Hunters', "canonical_title": "Golden"}
        chosen = charts._select_studio_audio_sibling(
            rep, [rep], {"yebNIHKAC4A": {"latest": 100}},
            manual_audio_by_id={"yebNIHKAC4A": "https://www.youtube.com/watch?v=fPLAgY5bU1Y"},
        )
        self.assertEqual(chosen, "https://www.youtube.com/watch?v=fPLAgY5bU1Y")

    def test_group_view_sources_buckets_art_track_with_stored_audio_kind_as_audio(self):
        members = [
            {"video_id": "dp_love_shot", "title": "EXO 'Love Shot' Dance Practice Video", "video_kind": None},
            {"video_id": "mv_love_shot", "title": "EXO 'Love Shot' MV", "video_kind": None},
            {"video_id": "at_love_shot", "title": "Love Shot", "video_kind": "audio"},
        ]
        views_by_id = {
            "dp_love_shot": {"latest": 100_000_000},
            "mv_love_shot": {"latest": 600_000_000},
            "at_love_shot": {"latest": 300_000_000},
        }
        sources = charts._group_view_sources(members, views_by_id)
        self.assertEqual(sources, [("MV", 60), ("AUDIO", 30), ("DANCE", 10)])

    def test_select_studio_audio_sibling_prefers_art_track_with_stored_audio_kind(self):
        rep = {
            "video_id": "dp_love_shot",
            "title": "EXO 'Love Shot' Dance Practice Video",
            "canonical_title": "Love Shot",
            "url": "https://www.youtube.com/watch?v=dp_love_shot",
            "video_kind": None,
        }
        mv = {
            "video_id": "mv_love_shot",
            "title": "EXO 'Love Shot' MV",
            "canonical_title": "Love Shot",
            "url": "https://www.youtube.com/watch?v=mv_love_shot",
            "video_kind": None,
        }
        art_track = {
            "video_id": "at_love_shot",
            "title": "Love Shot",
            "canonical_title": "Love Shot",
            "url": "https://www.youtube.com/watch?v=at_love_shot",
            "video_kind": "audio",
        }
        views_by_id = {
            "dp_love_shot": {"latest": 100_000_000},
            "mv_love_shot": {"latest": 600_000_000},
            "at_love_shot": {"latest": 300_000_000},
        }

        chosen_over_mv = charts._select_studio_audio_sibling(
            rep, [rep, mv, art_track], views_by_id,
        )
        self.assertEqual(chosen_over_mv, "https://www.youtube.com/watch?v=at_love_shot")

        chosen_alone = charts._select_studio_audio_sibling(
            rep, [rep, art_track], views_by_id,
        )
        self.assertEqual(chosen_alone, "https://www.youtube.com/watch?v=at_love_shot")

    def test_select_studio_audio_sibling_prefers_studio_art_track_over_rearranged_or_live_variant(self):
        rep = {
            "video_id": "dp_cupid",
            "title": "FIFTY FIFTY - 'Cupid' Dance Practice",
            "canonical_title": "Cupid",
            "url": "https://www.youtube.com/watch?v=dp_cupid",
            "video_kind": None,
        }
        studio_art = {
            "video_id": "at_cupid",
            "title": "Cupid (Twin Version)",
            "canonical_title": "Cupid",
            "url": "https://www.youtube.com/watch?v=at_cupid",
            "video_kind": "audio",
        }
        live_art = {
            "video_id": "at_cupid_live",
            "title": "Cupid (Twin Ver.) (Live Studio Version OT4)",
            "canonical_title": "Cupid",
            "url": "https://www.youtube.com/watch?v=at_cupid_live",
            "video_kind": "audio",
        }
        sped_art = {
            "video_id": "at_cupid_sped",
            "title": "Cupid - Twin Ver. (Sped Up Version)",
            "canonical_title": "Cupid",
            "url": "https://www.youtube.com/watch?v=at_cupid_sped",
            "video_kind": "audio",
        }
        views_by_id = {
            "dp_cupid": {"latest": 10_000_000},
            "at_cupid": {"latest": 20_000_000},
            "at_cupid_live": {"latest": 90_000_000},
            "at_cupid_sped": {"latest": 80_000_000},
        }
        chosen = charts._select_studio_audio_sibling(
            rep, [rep, live_art, sped_art, studio_art], views_by_id,
        )
        self.assertEqual(chosen, "https://www.youtube.com/watch?v=at_cupid")

    def test_select_studio_audio_sibling_prefers_official_audio_over_higher_view_lyric_video(self):
        rep = {
            "video_id": "choreo_golden",
            "title": "“Golden” Official Choreography | KPop Demon Hunters | Netflix",
            "canonical_title": "Golden",
            "url": "https://www.youtube.com/watch?v=choreo_golden",
            "video_kind": "dance_practice",
        }
        lyric = {
            "video_id": "lyric_golden",
            "title": "“Golden” Official Lyric Video | KPop Demon Hunters | Sony Animation",
            "canonical_title": "Golden",
            "url": "https://www.youtube.com/watch?v=lyric_golden",
            "video_kind": None,
        }
        official_audio = {
            "video_id": "audio_golden",
            "title": "“Golden” KPop Demon Hunters (Soundtrack from the Netflix Film) | HUNTR/X",
            "canonical_title": "Golden",
            "url": "https://www.youtube.com/watch?v=audio_golden",
            "video_kind": "audio",
        }
        views_by_id = {
            "choreo_golden": {"latest": 50_000_000},
            "lyric_golden": {"latest": 900_000_000},
            "audio_golden": {"latest": 20_000_000},
        }

        chosen = charts._select_studio_audio_sibling(rep, [rep, lyric, official_audio], views_by_id)
        self.assertEqual(chosen, "https://www.youtube.com/watch?v=audio_golden")

        chosen_without_audio = charts._select_studio_audio_sibling(rep, [rep, lyric], views_by_id)
        self.assertEqual(chosen_without_audio, "https://www.youtube.com/watch?v=lyric_golden")


class ViewSourcesStateTest(unittest.TestCase):
    def test_csv_round_trip_persists_optional_view_sources(self):
        songs = chart_state.songs_from_search(
            [
                {
                    "title": "Solo MV Song",
                    "uploader": "Artist A",
                    "url": "https://www.youtube.com/watch?v=aaaaaaaaaaa",
                    "views": 1_000_000,
                    "release_year": 2024,
                    "release_date": "2024.01.01",
                    "years_on_chart": 3,
                    "view_sources": [("MV", 100)],
                },
                {
                    "title": "Perf Only Song",
                    "uploader": "Artist B",
                    "url": "https://www.youtube.com/watch?v=bbbbbbbbbbb",
                    "views": 900_000,
                    "release_year": 2024,
                    "release_date": "2024.02.01",
                    "years_on_chart": 3,
                    "view_sources": [("PERF", 60), ("LIVE", 40)],
                },
            ],
            history={},
        )
        songs[0]["rank"] = "1"
        songs[1]["rank"] = "2"

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "chart.csv"
            chart_state.save_run_state(songs, str(csv_path))
            reloaded = chart_state.songs_from_csv(str(csv_path))
            self.assertEqual(reloaded[0]["view_sources"], "MV:100")
            self.assertEqual(reloaded[1]["view_sources"], "PERF:60,LIVE:40")

    def test_csv_round_trip_persists_sub_one_percent_view_sources_and_drops_zeros(self):
        songs = chart_state.songs_from_search(
            [
                {
                    "title": "SPOT!",
                    "uploader": "ZICO",
                    "url": "https://www.youtube.com/watch?v=spot0000001",
                    "views": 310_125_390,
                    "release_year": 2024,
                    "release_date": "2024.04.26",
                    "years_on_chart": 2,
                    "view_sources": [("MV", 52), ("AUDIO", 48), ("LIVE", "<1"), ("DANCE", 0)],
                },
            ],
            history={},
        )
        songs[0]["rank"] = "1"

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "chart.csv"
            chart_state.save_run_state(songs, str(csv_path))
            reloaded = chart_state.songs_from_csv(str(csv_path))
            self.assertEqual(reloaded[0]["view_sources"], "MV:52,AUDIO:48,LIVE:<1")
            self.assertEqual(
                mv_filter.parse_view_sources(reloaded[0]["view_sources"]),
                [("MV", 52), ("AUDIO", 48), ("LIVE", "<1")],
            )


class ViewSourcesBarWidthTest(unittest.TestCase):
    def test_segments_and_gaps_fill_the_track_exactly(self):
        sub = mv_filter.VIEW_SOURCE_SUB_ONE
        mixes = [
            [99, 1, sub], [99, 1], [98, 2, sub], [96, 4, sub, sub], [99, sub, sub, sub],
            [97, 1, 1, 1], [50, 50], [34, 33, 33], [1, 99, sub], [100], [sub, 100],
            [52, 48, sub, sub, sub, sub], [94, 1, 1, 1, 1, 1, 1, sub],
        ]
        for total_width in (180, 400, 642, 643, 700):
            for gap, min_width in ((2, 4), (2, 6)):
                for pcts in mixes:
                    with self.subTest(width=total_width, gap=gap, min_width=min_width, pcts=pcts):
                        widths = overlay._allocate_bar_segment_widths(pcts, total_width, gap, min_width)
                        self.assertEqual(sum(widths) + gap * (len(pcts) - 1), total_width)
                        self.assertGreaterEqual(min(widths), min_width)

    def test_sub_one_percent_buckets_keep_the_floor_width(self):
        sub = mv_filter.VIEW_SOURCE_SUB_ONE
        self.assertEqual(overlay._allocate_bar_segment_widths([99, 1, sub], 642, 2, 6), [626, 6, 6])


class ViewSourcesV11OverlayPixelTest(unittest.TestCase):
    def setUp(self):
        self.style = overlay.load_style(config.TEMPLATES_DIR / "style.json")

    def test_ranked_uses_248_height_and_unranked_stays_196_without_row3(self):
        ranked_layers = overlay._build_bar_layers(
            self.style,
            rank=9, title="Butter", artist="BTS", peak=7,
            release_date="2021.05.21", months_on_chart=67,
            views=2_009_211_715, views_gained=14_820_450,
            rank_change="↑2", ranked=True,
            view_sources=[("MV", 65), ("DANCE", 27), ("PERF", 5), ("AUDIO", 3)],
        )
        unranked_layers = overlay._build_bar_layers(
            self.style,
            rank=1, title="Butter", artist="BTS", peak=1,
            release_date="2021.05.21", months_on_chart=1,
            views=2_009_211_715, ranked=False,
            view_sources=[("MV", 65), ("DANCE", 35)],
        )
        self.assertEqual(ranked_layers["bar_bottom_l"] - ranked_layers["bar_top_l"], 248)
        self.assertEqual(unranked_layers["bar_bottom_l"] - unranked_layers["bar_top_l"], 196)

        # Static hold matches settled side-swipe entrance frame pixel-for-pixel with Row 3.
        img = overlay.build_overlay_image(
            self.style,
            rank=9, title="Butter", artist="BTS", peak=7,
            release_date="2021.05.21", months_on_chart=67,
            views=2_009_211_715, views_gained=14_820_450,
            rank_change="↑2", entry_type="", include_badge=False, ranked=True,
            view_sources=[("MV", 65), ("DANCE", 27), ("PERF", 5), ("AUDIO", 3)],
        )
        f_end = overlay._render_bar_transition_frame(ranked_layers, 1.0, mode="enter")
        static_strip = img.crop((0, ranked_layers["band_top"], ranked_layers["cw"], ranked_layers["band_top"] + ranked_layers["band_h"]))
        self.assertEqual(f_end.tobytes(), static_strip.tobytes())

    def test_period_free_rank_and_fixed_scoreboard_width_without_rank_change(self):
        drawn = []
        real_text = ImageDraw.ImageDraw.text

        def record_text(draw_self, xy, text, *args, **kwargs):
            drawn.append(text)
            return real_text(draw_self, xy, text, *args, **kwargs)

        with mock.patch.object(ImageDraw.ImageDraw, "text", record_text):
            overlay.build_overlay_image(
                self.style,
                rank=9, title="Butter", artist="BTS", peak=7,
                release_date="2021.05.21", months_on_chart=67,
                views=2_009_211_715, rank_change="↑2",
                view_sources="MV:65,DANCE:35",
            )
        self.assertIn("9", drawn)
        self.assertNotIn("9.", drawn)

        with_move = overlay._build_bar_layers(
            self.style,
            rank=2, title="How You Like That", artist="BLACKPINK", peak=2,
            release_date="2020.06.26", months_on_chart=78, views=3_489_804_943,
            rank_change="↑2",
        )
        without_move = overlay._build_bar_layers(
            self.style,
            rank=2, title="How You Like That", artist="BLACKPINK", peak=2,
            release_date="2020.06.26", months_on_chart=78, views=3_489_804_943,
            rank_change="",
        )
        # Ranked bars keep the exact same left scoreboard grid width even when rank_change is empty.
        self.assertTrue(np.array_equal(np.array(with_move["base_plane"]), np.array(without_move["base_plane"])))

    def test_worst_case_all_three_rows_clear_circular_badge(self):
        layers = overlay._build_bar_layers(
            self.style,
            rank=1,
            title="Extremely Long K-Pop Song Title With Extra Subtitle That Must Truncate Cleanly",
            artist="BLACKPINK FEATURING COLLABORATOR",
            peak=1,
            release_date="2012.07.15",
            months_on_chart=173,
            views=9_999_999_999,
            views_gained=999_999_999,
            rank_change="↑199",
            ranked=True,
            view_sources=[
                ("MV", 30), ("DANCE", 20), ("PERF", 15),
                ("LIVE", 15), ("LYRIC", 10), ("AUDIO", 10),
            ],
        )
        _, badge_x, _ = overlay.badge_geometry(self.style)
        clearance = int(self.style["view_sources"]["badge_clearance"])
        content_alpha = np.array(layers["content_plane"])[:, :, 3]
        # No text, bar, or legend pixel may intrude past the badge clearance line.
        intrusion = content_alpha[:, badge_x - clearance + 4:]
        self.assertEqual(int(intrusion.max()), 0, f"Content intruded into badge clearance zone at x>={badge_x - clearance + 4}")

    def test_overlay_renders_live_sub1pct_label_and_sliver_within_badge_clearance_on_5_and_6_source_rows(self):
        _, badge_x, _ = overlay.badge_geometry(self.style)
        vs_cfg = self.style["view_sources"]
        clearance = int(vs_cfg["badge_clearance"])
        min_slice_w = int(vs_cfg["min_slice_width"])
        live_rgb = tuple(vs_cfg["colors"]["LIVE"])

        cases = [
            (
                "5-source",
                "MV:50,DANCE:25,PERF:15,AUDIO:10,LIVE:<1",
            ),
            (
                "6-source-one-sub1",
                "MV:40,DANCE:25,PERF:15,LYRIC:10,AUDIO:10,LIVE:<1",
            ),
            (
                "6-source-multi-sub1",
                "MV:52,AUDIO:48,DANCE:<1,PERF:<1,LIVE:<1,LYRIC:<1",
            ),
        ]

        for label, vs_raw in cases:
            with self.subTest(case=label):
                drawn = []
                real_text = ImageDraw.ImageDraw.text

                def record_text(draw_self, xy, text, *args, **kwargs):
                    drawn.append(text)
                    return real_text(draw_self, xy, text, *args, **kwargs)

                with mock.patch.object(ImageDraw.ImageDraw, "text", record_text):
                    layers = overlay._build_bar_layers(
                        self.style,
                        rank=42,
                        title="SPOT! (feat. JENNIE)",
                        artist="ZICO",
                        peak=42,
                        release_date="2024.04.26",
                        months_on_chart=1,
                        views=310_125_390,
                        views_gained=12_345_678,
                        rank_change="↑12",
                        ranked=True,
                        view_sources=vs_raw,
                    )

                self.assertIn("LIVE", drawn)
                self.assertIn("<1%", drawn)

                rgba = np.array(layers["content_plane"])
                alpha = rgba[:, :, 3]
                # Measure real rendered pixels against the exact badge_x - 36 right safe boundary.
                intrusion = alpha[:, badge_x - clearance:]
                self.assertEqual(
                    int(intrusion.max()),
                    0,
                    f"{label}: content intruded at x>={badge_x - clearance}",
                )

                # Measure the rendered proportion bar sliver pixels at Row 3 center y.
                row3_cy = layers["bar_top_l"] + 198
                bar_row = rgba[row3_cy, :, :]
                # Restrict to the proportion bar left of the legend swatches (bar starts right of outer divider).
                is_live_pixel = (
                    (bar_row[:, 0] == live_rgb[0])
                    & (bar_row[:, 1] == live_rgb[1])
                    & (bar_row[:, 2] == live_rgb[2])
                    & (bar_row[:, 3] == 255)
                )
                # Find contiguous horizontal runs of opaque LIVE color on Row 3's centerline:
                # first run is the bar sliver; later run is the legend swatch + text.
                runs = []
                in_run = False
                start = 0
                for x, hit in enumerate(is_live_pixel):
                    if hit and not in_run:
                        start = x
                        in_run = True
                    elif not hit and in_run:
                        runs.append((start, x - start))
                        in_run = False
                if in_run:
                    runs.append((start, len(is_live_pixel) - start))

                self.assertGreaterEqual(len(runs), 2, f"{label}: expected bar sliver and legend swatch runs for LIVE")
                sliver_x, sliver_w = runs[0]
                self.assertEqual(
                    sliver_w,
                    min_slice_w,
                    f"{label}: expected {min_slice_w}px LIVE sliver at x={sliver_x}, got {sliver_w}px",
                )


if __name__ == "__main__":
    unittest.main()
