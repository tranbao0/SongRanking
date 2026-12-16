import csv
import json
import re
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from . import context

from render import pipeline
from shared import config, gemini_client, title_cleaner


class CleanTitlesTest(unittest.TestCase):
    def test_needs_latin_name(self):
        for name, expected in (
            ("널", True),
            ("이소라", True),
            ("あいみょん", True),
            ("널 (Neol)", False),
            ("WENDY", False),
            ("BLACKPINK 블랙핑크", False),
            ("딴소리 (feat. 안신애)", True),
            ("딴소리 (Ttansori) (feat. 안신애)", False),
            ("딴소리 (feat. 안신애) (Ttansori)", False),
            ("흰눈 [feat. Halsey]", True),
            ("[2027] 흰눈", True),
            ("(2027) 흰눈", True),
            ("[2027] 흰눈 (White Snow)", False),
            ("(2027) 흰눈 (White Snow)", False),
            ("첫 눈 (Orchestra Ver.)", True),
            ("첫 눈 (Cheot Nun) (Orchestra Ver.)", False),
            ("첫 눈 (Orchestra Version)", True),
            ("첫 눈 (Dance Remix)", True),
            ("딴소리 (FT. Artist) (Prod. Producer)", True),
            ("딴소리 (with 안신애 (Artist))", True),
            ("PINKBLACK (feat. 도은 (YOUNG POSSE))", False),
            ("あい (Aï)", False),
            ("é", False),
            ("2002", False),
            ("...!", False),
            ("", False),
        ):
            with self.subTest(name=name):
                self.assertEqual(title_cleaner.needs_latin_name(name), expected)

    def test_cleanup_requires_latin_names_for_title_and_artist(self):
        for title, artist, complete in (
            ("널", "Lee Sora (이소라)", False),
            ("Neol (널)", "이소라", False),
            ("Neol (널)", "Lee Sora (이소라)", True),
            ("딴소리 (feat. 안신애)", "Artist", False),
            ("Ttansori (딴소리) (feat. 안신애)", "Artist", True),
            ("2002", "Lee Sora (이소라)", True),
        ):
            with self.subTest(title=title, artist=artist):
                songs = [{"title": "널", "artist": "이소라"}]
                response = json.dumps([{"title": title, "artist": artist}])

                with mock.patch.object(gemini_client, "is_available", return_value=True), \
                     mock.patch.object(title_cleaner, "call_gemini", return_value=response) as clean:
                    title_cleaner.clean_titles(songs)

                self.assertEqual((songs[0]["title"], songs[0]["artist"]), (title, artist))
                self.assertEqual(songs[0].get("title_cleaned") == "true", complete)
                self.assertIn("standard romanization", clean.call_args.args[0])

    def test_cleanup_prompt_places_the_latin_name_before_tags(self):
        songs = [{"title": "Ttansori (딴소리) (feat. 안신애)", "artist": "Artist"}]
        response = json.dumps(songs)

        with mock.patch.object(gemini_client, "is_available", return_value=True), \
             mock.patch.object(title_cleaner, "call_gemini", return_value=response) as clean:
            title_cleaner.clean_titles(songs)

        prompt = clean.call_args.args[0]
        for expected in (
            "English / Romanized (Hangul)",
            "Neol (널)",
            "Lee So-ra (이소라)",
            "At Last, Love (비로소 사랑)",
            "J_ust (그_냥)",
            "Ttansori (딴소리) (feat. 안신애)",
            "Do You Know (알고있나요) (2026 ver.)",
            "Seo Dahyun (서다현) (tripleS)",
        ):
            with self.subTest(expected=expected):
                self.assertIn(expected, prompt)
        self.assertEqual(songs[0]["title"], "Ttansori (딴소리) (feat. 안신애)")

    def test_cut_off_chunk_is_cleaned_in_two_halves(self):
        songs = [{"title": f"Song {i} Official MV", "artist": "Artist Official"} for i in range(120)]
        sizes = []

        def clean(prompt, **kwargs):
            titles = re.findall(r"^\d+\. title: (.+) Official MV \| artist:", prompt, re.MULTILINE)
            sizes.append(len(titles))
            if len(titles) > 60:
                raise gemini_client.ResponseCutOff
            return json.dumps([{"title": title, "artist": "Artist"} for title in titles])

        with mock.patch.object(gemini_client, "is_available", return_value=True), \
             mock.patch.object(title_cleaner, "call_gemini", side_effect=clean):
            self.assertIs(title_cleaner.clean_titles(songs), songs)

        self.assertEqual(sizes, [120, 60, 60])
        self.assertEqual(songs, [
            {"title": f"Song {i}", "artist": "Artist", "title_cleaned": "true"} for i in range(120)
        ])

    def test_cut_off_at_split_limit_preserves_original_titles(self):
        songs = [{"title": f"Song {i} Official MV", "artist": "Artist Official"} for i in range(10)]
        original = [song.copy() for song in songs]

        with mock.patch.object(gemini_client, "is_available", return_value=True), \
             mock.patch.object(title_cleaner, "call_gemini", side_effect=gemini_client.ResponseCutOff) as clean:
            title_cleaner.clean_titles(songs)

        self.assertEqual(songs, original)
        clean.assert_called_once()

    def test_normalizes_styled_unicode_when_gemini_returns_it_unchanged(self):
        songs = [{"title": "HYOLYN (효린) ‘𝑴𝒚 𝑺𝒂𝒏𝒕𝒂’ Live Clip", "artist": "𝑯𝒀𝑶𝑳𝒀𝑵"}]
        response = json.dumps([{"title": "𝑴𝒚 𝑺𝒂𝒏𝒕𝒂", "artist": "𝑯𝒚𝒐𝒍𝒚𝒏"}])

        with mock.patch.object(gemini_client, "is_available", return_value=True), \
             mock.patch.object(title_cleaner, "call_gemini", return_value=response):
            title_cleaner.clean_titles(songs)

        self.assertEqual(songs, [{"title": "My Santa", "artist": "Hyolyn", "title_cleaned": "true"}])

    def test_normalizes_styled_unicode_when_gemini_is_unavailable(self):
        songs = [{"title": "𝑴𝒚 𝑺𝒂𝒏𝒕𝒂\u200b", "artist": "𝑯𝒀𝑶𝑳𝒀𝑵"}]

        with mock.patch.object(gemini_client, "is_available", return_value=False):
            title_cleaner.clean_titles(songs)

        self.assertEqual(songs, [{"title": "My Santa", "artist": "HYOLYN"}])

    def test_normalizes_styled_unicode_when_gemini_cuts_off(self):
        songs = [{"title": "𝑴𝒚 𝑺𝒂𝒏𝒕𝒂", "artist": "𝑯𝒀𝑶𝑳𝒀𝑵"}]

        with mock.patch.object(gemini_client, "is_available", return_value=True), \
             mock.patch.object(title_cleaner, "call_gemini", side_effect=gemini_client.ResponseCutOff):
            title_cleaner.clean_titles(songs)

        self.assertEqual(songs, [{"title": "My Santa", "artist": "HYOLYN"}])

    def test_prompt_template_lists_distributor_and_label_uploaders(self):
        for channel in (
            "1theK",
            "Stone Music Entertainment",
            "GENIE MUSIC",
            "SUPER SOUND Bugs!",
            "VLENDING",
            "THEBLACKLABEL",
            "Brand New Music",
        ):
            self.assertIn(channel, title_cleaner._PROMPT_TEMPLATE)

    def test_has_uncleaned_metadata_detects_dirty_titles_and_artists(self):
        dirty_titles = (
            "[MV] Song",
            "[M/V] Song",
            "[CHOREOGRAPHY] BTS (방탄소년단) '피 땀 눈물 (Blood Sweat & Tears)' Dance Practice",
            "[BANGTAN BOMB] Song",
            "[STATION] Song",
            '"Soda Pop" Official Lyric Video | KPop Demon Hunters | Sony Animation',
            '"Soda Pop" ｜ KPop Demon Hunters ｜ Sony Animation',
            "Song Official MV",
            "Song Official M/V",
            "Song Official Music Video",
            "Song Official Video",
            "Song Official Lyric Video",
            "Song Official Lyrics Video",
            "Song Official Audio",
            "Song Official Song Clip",
            "Song Lyric Video",
            "Song Lyrics Video",
            "Song Dance Practice",
            "Song Dance Practice Video",
            "Song Performance Video",
            "Song Dance Performance Video",
            "Song Exclusive Performance Video",
            "Song Special Performance Video",
            "Song Stage Video",
            "Song Stage Cam",
            "Song Stage Clip",
            "Song Live Clip",
            "BLACKPINK - 'Shut Down' M/V",
            "Song 𝑶𝒇𝒇𝒊𝒄𝒊𝒂𝒍 𝑴𝑽",
        )
        for title in dirty_titles:
            with self.subTest(title=title):
                self.assertTrue(title_cleaner.has_uncleaned_metadata(title, "Artist"))
                self.assertTrue(title_cleaner.needs_title_cleanup(title, "Artist"))

        for title, artist in (
            ("SG WANNA BE (SG워너비) - 라라라 (Ver.2) MV", "SG WANNA BE"),
            ("IVE 아이브 'LOVE DIVE' MV", "IVE"),
            ("La La La MV  ", "SG WANNA BE"),
            ("La La La [MV]", "SG WANNA BE"),
            ("La La La (MV)", "SG WANNA BE"),
            ("(MV) La La La", "SG WANNA BE"),
            ("La La La [MV] Ver.2", "SG WANNA BE"),
        ):
            with self.subTest(title=title):
                self.assertTrue(title_cleaner.has_uncleaned_metadata(title, artist))
                self.assertTrue(title_cleaner.needs_title_cleanup(title, artist))

        dirty_artists = (
            "Artist (pinned video only)",
            "HUNTR/X - Golden (pinned video only)",
            "HYBE LABELS",
            "HYBE LABELS and BIGHIT MUSIC",
            "BIGHIT MUSIC",
            "1theK (원더케이)",
            "1theK Originals",
            "SUPER SOUND Bugs!",
            "Sony Animation",
            "Sony Pictures Animation",
            "Netflix",
            "Sony Music Korea",
            "Universal Music Korea",
            "Cube Entertainment",
            "KQ ENTERTAINMENT",
            "Woollim Entertainment",
            "Antenna",
            "KBS WORLD TV",
            "Music Universe K-909",
            "FNCEnt",
            "𝑯𝒀𝑩𝑬 𝑳𝑨𝑩𝑬𝑳𝑺",
            "RBW",
            "AOMG",
            "SMTOWN",
        )
        for artist in dirty_artists:
            with self.subTest(artist=artist):
                self.assertTrue(title_cleaner.has_uncleaned_metadata("Golden", artist))
                self.assertTrue(title_cleaner.needs_title_cleanup("Golden", artist))

    def test_shared_label_uploaders_load_from_manual_yaml_and_fail_soft(self):
        with tempfile.TemporaryDirectory() as tmp:
            channels_dir = Path(tmp)
            (channels_dir / "jpop_manual.yaml").write_bytes(
                "- channel_id: UC_utf16\n  display_name: Bad Encoding\n  shared: true\n".encode("utf-16")
            )
            (channels_dir / "kpop_manual.yaml").write_text(
                "- channel_id: UC_shared\n"
                "  display_name: Custom Label Hub\n"
                "  shared: true\n"
                "- channel_id: UC_artist\n"
                "  display_name: Solo Artist Official\n"
                "  shared: false\n",
                encoding="utf-8",
            )
            (channels_dir / "broken_manual.yaml").write_text(":::bad yaml:::\n  [\n", encoding="utf-8")

            with mock.patch.object(config, "CHANNELS_DIR", channels_dir):
                self.assertTrue(title_cleaner.has_uncleaned_metadata("Song", "Custom Label Hub"))
                self.assertFalse(title_cleaner.has_uncleaned_metadata("Song", "Solo Artist Official"))
                self.assertTrue(title_cleaner.has_uncleaned_metadata("Song", "Sony Animation"))
                self.assertTrue(title_cleaner.has_uncleaned_metadata("Song", "Sony Pictures Animation"))

        missing_dir = Path(tmp) / "does_not_exist"
        with mock.patch.object(config, "CHANNELS_DIR", missing_dir):
            self.assertTrue(title_cleaner.has_uncleaned_metadata("Song", "Sony Animation"))
            self.assertTrue(title_cleaner.has_uncleaned_metadata("Song", "Sony Pictures Animation"))
            self.assertFalse(title_cleaner.has_uncleaned_metadata("Golden", "HUNTR/X"))

    def test_has_uncleaned_metadata_avoids_false_positives_on_clean_rows(self):
        clean_pairs = (
            ("Golden", "HUNTR/X"),
            ("Soda Pop", "Saja Boys"),
            ("피 땀 눈물 (Blood Sweat & Tears)", "BTS (방탄소년단)"),
            ("작은 것들을 위한 시 (Boy With Luv) (feat. Halsey)", "BTS (방탄소년단)"),
            ("MIC Drop (Steve Aoki Remix)", "BTS (방탄소년단)"),
            ("첫 눈 (Cheot Nun) (Orchestra Ver.)", "EXO"),
            ("알고있나요 (Do You Know) (2026 ver.)", "SOMEDAY (썸데이)"),
            ("APT.", "ROSÉ & Bruno Mars"),
            ("Live", "Artist"),
            ("Stage", "Artist"),
            ("Performance", "Artist"),
            ("Song", "Arbwz"),
            ("Song", "Caomg"),
            ("MVP", "Artist"),
            ("MVPLAYER", "Artist"),
            ("Take It", "MVP"),
            ("La La La", "SG WANNA BE"),
            ("Song mv", "Artist"),
            ("Song Mv", "Artist"),
            ("Song MV Remix", "Artist"),
            ("SongMV", "Artist"),
        )
        for title, artist in clean_pairs:
            with self.subTest(title=title, artist=artist):
                self.assertFalse(title_cleaner.has_uncleaned_metadata(title, artist))
                self.assertFalse(title_cleaner.needs_title_cleanup(title, artist))

        self.assertTrue(title_cleaner.needs_title_cleanup("널", "Artist"))
        self.assertTrue(title_cleaner.needs_title_cleanup("Golden", "이소라"))
        self.assertFalse(title_cleaner.has_uncleaned_metadata(
            "La La La", "SG WANNA BE", raw_title="SG WANNA BE (SG워너비) - 라라라 (Ver.2) MV", cleaned=True,
        ))

    def test_cleanup_rejects_dirty_output_and_clears_stale_title_cleaned_flag(self):
        dirty_cases = (
            (
                "[CHOREOGRAPHY] BTS (방탄소년단) '피 땀 눈물 (Blood Sweat & Tears)' Dance Practice",
                "HYBE LABELS",
            ),
            (
                '"Soda Pop" Official Lyric Video | KPop Demon Hunters | Sony Animation',
                "HUNTR/X - Golden (pinned video only)",
            ),
            ("Golden", "Sony Animation"),
            ("Golden", "Sony Pictures Animation"),
            ("Crybaby", "Cube Entertainment"),
            ("SG WANNA BE (SG워너비) - 라라라 (Ver.2) MV", "SG WANNA BE"),
            ("", "BTS"),
            ("Golden", ""),
        )
        for title, artist in dirty_cases:
            with self.subTest(title=title, artist=artist, stale=False):
                songs = [{"title": "Fresh Title", "artist": "Fresh Artist"}]
                response = json.dumps([{"title": title, "artist": artist}])
                with mock.patch.object(gemini_client, "is_available", return_value=True), \
                     mock.patch.object(title_cleaner, "call_gemini", return_value=response):
                    title_cleaner.clean_titles(songs)
                self.assertEqual(songs[0], {"title": "Fresh Title", "artist": "Fresh Artist"})

            with self.subTest(title=title, artist=artist, stale=True):
                songs = [{"title": "Fresh Title", "artist": "Fresh Artist", "title_cleaned": "true"}]
                response = json.dumps([{"title": title, "artist": artist}])
                with mock.patch.object(gemini_client, "is_available", return_value=True), \
                     mock.patch.object(title_cleaner, "call_gemini", return_value=response):
                    title_cleaner.clean_titles(songs)
                self.assertEqual(
                    songs[0],
                    {"title": "Fresh Title", "artist": "Fresh Artist", "title_cleaned": "false"},
                )

        with self.subTest(case="missing_latin_clears_stale_flag"):
            songs = [{"title": "Raw Title", "artist": "Raw Artist", "title_cleaned": "true"}]
            response = json.dumps([{"title": "널", "artist": "이소라 (Lee Sora)"}])
            with mock.patch.object(gemini_client, "is_available", return_value=True), \
                 mock.patch.object(title_cleaner, "call_gemini", return_value=response):
                title_cleaner.clean_titles(songs)
            self.assertEqual(
                songs[0],
                {"title": "널", "artist": "Lee Sora (이소라)", "title_cleaned": "false"},
            )

        songs = [{"title": "Golden Official MV | Sony Animation", "artist": "Sony Animation"}]
        response = json.dumps([{"title": "Golden", "artist": "HUNTR/X"}])
        with mock.patch.object(gemini_client, "is_available", return_value=True), \
             mock.patch.object(title_cleaner, "call_gemini", return_value=response):
            title_cleaner.clean_titles(songs)
        self.assertEqual(songs, [{"title": "Golden", "artist": "HUNTR/X", "title_cleaned": "true"}])

    def test_prompt_template_covers_pinned_video_only_and_soundtrack_pipe_stripping(self):
        prompt = title_cleaner._PROMPT_TEMPLATE
        for phrase in (
            "(pinned video only)",
            "Sony Animation",
            "Sony Pictures Animation",
            "Official Song Clip",
            "Stage Cam",
            "[CHOREOGRAPHY]",
            "Cube Entertainment",
            "KQ ENTERTAINMENT",
            "Woollim Entertainment",
            "Antenna",
            "KBS WORLD TV",
            "Music Universe K-909",
            "FNCEnt",
        ):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, prompt)

    def test_prompt_template_keeps_version_tags_and_strips_edition_live_language_tags(self):
        prompt = title_cleaner._PROMPT_TEMPLATE
        song_title_rule = prompt.split("- Artist name:", 1)[0]
        self.assertNotIn("keep only the clean song name", song_title_rule)
        self.assertIn(
            "keep the song name and its featuring, producer, and version tags",
            song_title_rule,
        )
        for keep_example in (
            "(Prod. X)",
            "(2026 ver.)",
            "(Orchestra Ver.)",
            "(Acoustic Version)",
            "(Dance Remix)",
        ):
            with self.subTest(keep_example=keep_example):
                self.assertIn(keep_example, song_title_rule)
        for strip_example in (
            "(Performance ver.1)",
            "(MOVING VER.)",
            "(Halloween ver.)",
            "(Live at Coachella 2023)",
            "(Korean Ver.)",
            "(KOR Ver.)",
        ):
            with self.subTest(strip_example=strip_example):
                self.assertIn(strip_example, song_title_rule)

    def test_format_bilingual_name_titles(self):
        cases = (
            ("널 (Neol)", "Neol (널)"),
            ("At Last, Love(비로소 사랑)", "At Last, Love (비로소 사랑)"),
            ("딴소리 (Ttansori) (feat. 안신애)", "Ttansori (딴소리) (feat. 안신애)"),
            ("알고있나요 (Do You Know) (2026 ver.)", "Do You Know (알고있나요) (2026 ver.)"),
            ("노을은 내일도 만나 See you tomorrow, Sunset", "See you tomorrow, Sunset (노을은 내일도 만나)"),
            ("집 Home (feat. Lil′ Wu)", "Home (집) (feat. Lil′ Wu)"),
            ("흰눈 White Snow(2027)", "White Snow (흰눈) (2027)"),
            ("광명진언 Mantra of Light (Jazz Ver.)", "Mantra of Light (광명진언) (Jazz Ver.)"),
            ("하얀 겨울 White Winter(2027)", "White Winter (하얀 겨울) (2027)"),
            ("작은 것들을 위한 시 (Boy With Luv) (feat. Halsey)", "Boy With Luv (작은 것들을 위한 시) (feat. Halsey)"),
            ("피 땀 눈물 (Blood Sweat & Tears)", "Blood Sweat & Tears (피 땀 눈물)"),
            ("GANGNAM STYLE(강남스타일)", "GANGNAM STYLE (강남스타일)"),
            ("산, 삶(Mountain, Life)", "Mountain, Life (산, 삶)"),
            ("비가오고, 샤랄라 치마를 입고 (It's Raining)", "It's Raining (비가오고, 샤랄라 치마를 입고)"),
            ("X도 Back Do", "X도 Back Do"),
            ("PINKBLACK (feat. 도은 (YOUNG POSSE))", "PINKBLACK (feat. 도은 (YOUNG POSSE))"),
            ("Renegade", "Renegade"),
            ("Shadows", "Shadows"),
            ("MIC Drop (Steve Aoki Remix)", "MIC Drop (Steve Aoki Remix)"),
            ("あい (Aï)", "あい (Aï)"),
            ("2002", "2002"),
            ("...!", "...!"),
            ("흰눈 (2027) (White Snow)", "White Snow (흰눈) (2027)"),
            ("Boy With Luv (feat. Halsey) (작은 것들을 위한 시)", "Boy With Luv (작은 것들을 위한 시) (feat. Halsey)"),
            ("딴소리 (feat. 안신애) (Ttansori)", "Ttansori (딴소리) (feat. 안신애)"),
            ("흰눈 [2027] (White Snow)", "White Snow (흰눈) [2027]"),
            ("[2027] 흰눈 (White Snow)", "White Snow (흰눈) [2027]"),
            ("(2027) 흰눈 (White Snow)", "White Snow (흰눈) (2027)"),
            ("(2027)", "(2027)"),
            ("[2027]", "[2027]"),
            ("소녀 (하슬) Let Me In", "소녀 (하슬) Let Me In"),
            ("런투유 (스테이시) RUN2U", "런투유 (스테이시) RUN2U"),
            ("SHiVER (Track Video)", "SHiVER"),
            ("Love is Blind (Feat. Jung Kook of BTS) (Visual Artwork)", "Love is Blind (Feat. Jung Kook of BTS)"),
            ("[REC. FULL] Even If I Wake Up Alone", "Even If I Wake Up Alone"),
            ("FOR.EVER [Stray Kids : SKZ-PLAYER]", "FOR.EVER"),
        )
        for raw, expected in cases:
            with self.subTest(raw=raw):
                formatted = title_cleaner.format_bilingual_name(raw, is_title=True)
                self.assertEqual(formatted, expected)
                self.assertEqual(title_cleaner.format_bilingual_name(formatted, is_title=True), expected)

    def test_format_bilingual_name_artists_and_group_affiliation_guard(self):
        cases = (
            ("이소라 (Lee So-ra)", "Lee So-ra (이소라)"),
            ("이파란 (Lee Paran)", "Lee Paran (이파란)"),
            ("임영웅 (Lim Young Woong)", "Lim Young Woong (임영웅)"),
            ("백예린 (Yerin Baek)", "Yerin Baek (백예린)"),
            ("밴더러스 (Wanderus)", "Wanderus (밴더러스)"),
            ("버벌진트 (Verbal Jint)", "Verbal Jint"),
            ("조영 (Cho Young)", "Cho Young (조영)"),
            ("아이유 (IU)", "IU (아이유)"),
            ("J_ust(그_냥)", "J_ust (그_냥)"),
            ("음율 UmYull", "UmYull (음율)"),
            ("유영현 Yoo Younghyun", "Yoo Younghyun (유영현)"),
            ("초원 CHOWON", "CHOWON (초원)"),
            ("방탄소년단 (BTS)", "BTS"),
            ("트리플에스 (tripleS)", "tripleS"),
            ("서다현 (tripleS)", "서다현 (tripleS)"),
            ("도은 (YOUNG POSSE)", "도은 (YOUNG POSSE)"),
            ("정국 (BTS)", "정국 (BTS)"),
            ("서다현 (STAYC)", "서다현 (STAYC)"),
            ("이서 (IVE)", "이서 (IVE)"),
            ("김민지 (NEWGROUP)", "김민지 (NEWGROUP)"),
            ("김민지 (MEOVV)", "김민지 (MEOVV)"),
            ("한동근 (Han Dong Geun)", "Han Dong Geun (한동근)"),
            ("이진아 (Lee Jin Ah)", "Lee Jin Ah (이진아)"),
            ("서다현 (Seo Dahyun) (tripleS)", "Seo Dahyun (서다현) (tripleS)"),
            ("Seo Dahyun (서다현) (tripleS)", "Seo Dahyun (서다현) (tripleS)"),
            ("(G)I-DLE", "(G)I-DLE"),
            ("(G)I-DLE ((여자)아이들)", "(G)I-DLE"),
            ("(여자)아이들 ((G)I-DLE)", "(G)I-DLE"),
            ("SUNGTAE(POSTMEN)(성태(포스트맨))", "SUNGTAE (POSTMEN) (성태 (포스트맨))"),
            ("KIM JAE WON(김재원(Kimis06))", "KIM JAE WON (김재원 (Kimis06))"),
            ("YEJAN (Gavy NJ)(예잔 (가비엔제이))", "YEJAN (Gavy NJ) (예잔 (가비엔제이))"),
            ("순순희 (기태) gitae, 백예슬 Baek Yeseul", "gitae (순순희 (기태)), Baek Yeseul (백예슬)"),
            ("순순희 (기태) gitae", "gitae (순순희 (기태))"),
            ("순순희 (지환) Jihwan", "Jihwan (순순희 (지환))"),
            ("순순희 (기태) (gitae)", "gitae (순순희 (기태))"),
            ("순순희 (기태) SoonSoonHee", "SoonSoonHee (순순희 (기태))"),
            ("윤민수 (바이브) Yun Min Soo", "Yun Min Soo (윤민수 (바이브))"),
            ("효정 (오마이걸) Hyojung", "Hyojung (효정 (오마이걸))"),
            ("김민석 (멜로망스) Kim Min Seok", "Kim Min Seok (김민석 (멜로망스))"),
            ("순순희 (기태) BTS", "순순희 (기태) BTS"),
            ("순순희 (기태) (BTS)", "순순희 (기태) (BTS)"),
            ("순순희 (기태) NEWGROUP", "순순희 (기태) NEWGROUP"),
            ("순순희 (기태) (NEWGROUP)", "순순희 (기태) (NEWGROUP)"),
            ("순순희 (기태) - Gitae", "순순희 (기태) - Gitae"),
            ("순순희 (기태) & Gitae", "순순희 (기태) & Gitae"),
            ("순순희 (기태) x Gitae", "순순희 (기태) x Gitae"),
            ("순순희 (기태) feat. Gitae", "순순희 (기태) feat. Gitae"),
            ("순순희 (기태) ft. Gitae", "순순희 (기태) ft. Gitae"),
            ("순순희 (기태) with Gitae", "순순희 (기태) with Gitae"),
            ("순순희 (기태) prod. Gitae", "순순희 (기태) prod. Gitae"),
            ("순순희 (기태) vs. Gitae", "순순희 (기태) vs. Gitae"),
            ("순순희 (기태) gitae feat.", "순순희 (기태) gitae feat."),
            ("순순희 (기태) gitae feat. Baek Yeseul", "gitae (순순희 (기태)) feat. Baek Yeseul"),
            ("순순희 (기태) gitae & Baek Yeseul", "gitae (순순희 (기태)) & Baek Yeseul"),
            ("순순희 (기태) gitae & Baek Yeseul (백예슬)", "gitae (순순희 (기태)) & Baek Yeseul (백예슬)"),
            ("순순희 (기태) gitae feat. Baek Yeseul (백예슬)", "gitae (순순희 (기태)) feat. Baek Yeseul (백예슬)"),
            ("순순희 (기태) (gitae) & Baek Yeseul", "gitae (순순희 (기태)) & Baek Yeseul"),
            ("순순희 (기태) (gitae) & Baek Yeseul (백예슬)", "gitae (순순희 (기태)) & Baek Yeseul (백예슬)"),
            ("순순희 (기태) (gitae) feat. Baek Yeseul (백예슬)", "gitae (순순희 (기태)) feat. Baek Yeseul (백예슬)"),
            ("순순희 (기태) & 백예슬 (Baek Yeseul)", "순순희 (기태) & Baek Yeseul (백예슬)"),
            ("순순희 (기태) (BTS) & Baek Yeseul (백예슬)", "순순희 (기태) (BTS) & Baek Yeseul (백예슬)"),
            ("순순희 (기태) gitae & 백예슬 Baek Yeseul", "gitae (순순희 (기태)) & Baek Yeseul (백예슬)"),
            ("순순희 (기태) gitae & 순순희 (지환) Jihwan", "gitae (순순희 (기태)) & Jihwan (순순희 (지환))"),
            ("순순희 (기태) BTS feat. Baek Yeseul", "순순희 (기태) BTS feat. Baek Yeseul"),
            ("순순희 (기태) gitae x Baek Yeseul", "순순희 (기태) gitae x Baek Yeseul"),
            ("순순희 (기태) gitae - Baek Yeseul", "순순희 (기태) gitae - Baek Yeseul"),
            ("순순희 (기태) gitae – Baek Yeseul", "순순희 (기태) gitae – Baek Yeseul"),
            ("순순희 (기태) gitae | Baek Yeseul", "순순희 (기태) gitae | Baek Yeseul"),
            ("순순희 (기태) gitae / Baek Yeseul", "순순희 (기태) gitae / Baek Yeseul"),
            ("음율 UmYull feat. Baek Yeseul", "UmYull (음율) feat. Baek Yeseul"),
            ("음율 UmYull & Baek Yeseul", "UmYull (음율) & Baek Yeseul"),
            ("음율 UmYull & 백예슬 Baek Yeseul", "UmYull (음율) & Baek Yeseul (백예슬)"),
            ("음율 UmYull x Baek Yeseul", "음율 UmYull x Baek Yeseul"),
            ("폴킴 feat. Baek Yeseul", "폴킴 feat. Baek Yeseul"),
            ("폴킴 & Baek Yeseul", "폴킴 & Baek Yeseul"),
            ("투모로우바이투게더 Tomorrow X Together", "Tomorrow X Together"),
            ("몬스타엑스 Monsta X", "Monsta X"),
            ("투엑스 Two X", "Two X (투엑스)"),
            ("오메가엑스 OMEGA X", "OMEGA X"),
            ("김 & 이 Kim & Lee", "Kim & Lee (김 & 이)"),
            ("박재범 & 기린 (Jay Park & Kirin)", "Jay Park & Kirin (박재범 & 기린)"),
            ("Super Junior Donghae & Eunhyuk (슈퍼주니어 동해 & 은혁)", "Super Junior Donghae & Eunhyuk (슈퍼주니어 동해 & 은혁)"),
            ("슈퍼주니어 동해 & 은혁 Super Junior Donghae & Eunhyuk", "Super Junior Donghae & Eunhyuk (슈퍼주니어 동해 & 은혁)"),
            ("효정 (오마이걸) (with YooA)", "효정 (오마이걸) (with YooA)"),
            ("효정 (오마이걸) Hyojung (with YooA)", "Hyojung (효정 (오마이걸)) (with YooA)"),
            ("폴킴 (feat. Crush)", "폴킴 (feat. Crush)"),
            ("아이유 (with YooA)", "아이유 (with YooA)"),
            ("순순희 (기태) (gitae & Baek Yeseul)", "순순희 (기태) (gitae & Baek Yeseul)"),
            ("순순희 (기태) (gitae feat. Baek Yeseul)", "순순희 (기태) (gitae feat. Baek Yeseul)"),
            ("백퍼센트(100%)_Want U Back", "백퍼센트 (100%)_Want U Back"),
            ("아샤트리 Ashatree, 여전히 YEOJEONHI", "Ashatree (아샤트리), YEOJEONHI (여전히)"),
            ("서다현 (tripleS), 도은 (YOUNG POSSE)", "서다현 (tripleS), 도은 (YOUNG POSSE)"),
            ("IVE", "IVE"),
            ("Wendy", "Wendy"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            missing_db = Path(tmp) / "missing.db"
            with mock.patch.object(config, "LOCAL_WORKING_DB_PATH", missing_db):
                for raw, expected in cases:
                    with self.subTest(raw=raw):
                        formatted = title_cleaner.format_bilingual_name(raw, is_title=False)
                        self.assertEqual(formatted, expected)
                        self.assertEqual(title_cleaner.format_bilingual_name(formatted, is_title=False), expected)

    def test_parentheses_inside_a_name_keep_their_spacing(self):
        names = (
            "f(x)",
            "F(X)",
            "ALL(H)OURS",
            "(G)I-DLE",
            "tripleS +(KR)ystal Eyes",
            "FRI(END)S",
        )
        for name in names:
            for is_title in (True, False):
                with self.subTest(name=name, is_title=is_title):
                    formatted = title_cleaner.format_bilingual_name(name, is_title=is_title)
                    self.assertEqual(formatted, name)
                    self.assertFalse(title_cleaner.needs_latin_name(formatted, is_title=is_title))
        spaced = (
            ("f(x) & EXO", False, "f(x) & EXO"),
            ("SOYEON((G)I-DLE)", True, "SOYEON ((G)I-DLE)"),
            ("(G)I-DLE((여자)아이들)", True, "(G)I-DLE ((여자)아이들)"),
            ("KIM MYUNG SOO(L)", True, "KIM MYUNG SOO (L)"),
            ("V(뷔)", True, "V (뷔)"),
            ("Love(사랑)", True, "Love (사랑)"),
            ("Electric Shock(일렉트릭 쇼크)", True, "Electric Shock (일렉트릭 쇼크)"),
            ("효린(HYOLYN)X창모(CHANGMO)", False, "효린 (HYOLYN)X창모 (CHANGMO)"),
            ("ONEUS(원어스)가 전하는 인사", True, "ONEUS (원어스)가 전하는 인사"),
            ("레인보우(Rainbow)Full HD", True, "레인보우 (Rainbow)Full HD"),
            ("My Hero(마이 히어로)M/V", True, "My Hero (마이 히어로)M/V"),
        )
        for raw, is_title, expected in spaced:
            with self.subTest(raw=raw):
                self.assertEqual(title_cleaner.format_bilingual_name(raw, is_title=is_title), expected)

    def test_needs_latin_name_handles_group_affiliation_and_year_tags(self):
        artist_cases = (
            ("서다현 (tripleS)", True),
            ("도은 (YOUNG POSSE)", True),
            ("정국 (BTS)", True),
            ("서다현 (STAYC)", True),
            ("이서 (IVE)", True),
            ("김민지 (NEWGROUP)", True),
            ("서다현 (tripleS), 도은 (YOUNG POSSE)", True),
            ("방탄소년단 (BTS)", False),
            ("트리플에스 (tripleS)", False),
            ("Seo Dahyun (서다현) (tripleS)", False),
            ("이소라 (Lee So-ra)", False),
            ("순순희 (기태) (gitae)", False),
            ("gitae (순순희 (기태))", False),
            ("순순희 (기태) (BTS)", True),
            ("순순희 (기태) (NEWGROUP)", True),
            ("순순희 (기태) gitae & Baek Yeseul (백예슬)", False),
            ("순순희 (기태) gitae feat. Baek Yeseul (백예슬)", False),
            ("순순희 (기태) (gitae) & Baek Yeseul", False),
            ("순순희 (기태) (gitae) & Baek Yeseul (백예슬)", False),
            ("순순희 (기태) (gitae) feat. Baek Yeseul (백예슬)", False),
            ("순순희 (기태) & Baek Yeseul (백예슬)", True),
            ("순순희 (기태) & 백예슬 (Baek Yeseul)", True),
            ("순순희 (기태) (BTS) & Baek Yeseul (백예슬)", True),
            ("박재범 & 기린 (Jay Park & Kirin)", False),
            ("Super Junior Donghae & Eunhyuk (슈퍼주니어 동해 & 은혁)", False),
            ("슈퍼주니어 동해 & 은혁 Super Junior Donghae & Eunhyuk", False),
            ("순순희 (기태) (gitae & Baek Yeseul)", True),
            ("효정 (오마이걸) (with YooA)", True),
            ("효정 (오마이걸) Hyojung (with YooA)", False),
            ("Hyojung (효정 (오마이걸)) (with YooA)", False),
            ("폴킴 (feat. Crush)", True),
            ("아이유 (with YooA)", True),
            ("Paul Kim (폴킴) (feat. Crush)", False),
            ("IU (아이유) (with YooA)", False),
            ("YongHoon (ONEWE)", False),
            ("IVE", False),
        )
        for artist, expected in artist_cases:
            with self.subTest(artist=artist):
                self.assertEqual(title_cleaner.needs_latin_name(artist, is_title=False), expected)

        self.assertTrue(title_cleaner.needs_latin_name("흰눈 (2027)"))
        self.assertFalse(title_cleaner.needs_latin_name("White Snow (흰눈) (2027)"))

    def test_cleanup_normalizes_bilingual_output_and_guards_group_affiliation_artists(self):
        songs = [{"title": "널", "artist": "이소라"}]
        response = json.dumps([{"title": "널 (Neol)", "artist": "이소라 (Lee So-ra)"}])
        with mock.patch.object(gemini_client, "is_available", return_value=True), \
             mock.patch.object(title_cleaner, "call_gemini", return_value=response):
            title_cleaner.clean_titles(songs)
        self.assertEqual(songs, [{"title": "Neol (널)", "artist": "Lee So-ra (이소라)", "title_cleaned": "true"}])

        unromanized_member = [{"title": "Like You", "artist": "서다현 (tripleS)", "title_cleaned": "true"}]
        response = json.dumps([{"title": "Like You", "artist": "서다현 (tripleS)"}])
        with mock.patch.object(gemini_client, "is_available", return_value=True), \
             mock.patch.object(title_cleaner, "call_gemini", return_value=response):
            title_cleaner.clean_titles(unromanized_member)
        self.assertEqual(
            unromanized_member,
            [{"title": "Like You", "artist": "서다현 (tripleS)", "title_cleaned": "false"}],
        )

        romanized_member = [{"title": "Like You", "artist": "서다현 (tripleS)"}]
        response = json.dumps([{"title": "Like You", "artist": "서다현 (Seo Dahyun) (tripleS)"}])
        with mock.patch.object(gemini_client, "is_available", return_value=True), \
             mock.patch.object(title_cleaner, "call_gemini", return_value=response):
            title_cleaner.clean_titles(romanized_member)
        self.assertEqual(
            romanized_member,
            [{"title": "Like You", "artist": "Seo Dahyun (서다현) (tripleS)", "title_cleaned": "true"}],
        )

        raw_songs = [{"title": "널 (Neol)", "artist": "이소라 (Lee So-ra)"}]
        with mock.patch.object(gemini_client, "is_available", return_value=False):
            title_cleaner.clean_titles(raw_songs)
        self.assertEqual(raw_songs, [{"title": "널 (Neol)", "artist": "이소라 (Lee So-ra)"}])

        mid_tag_songs = [
            {"title": "Raw 1", "artist": "Artist"},
            {"title": "Raw 2", "artist": "BTS"},
            {"title": "Raw 3", "artist": "Artist"},
            {"title": "Raw 4", "artist": "Artist"},
            {"title": "Raw 5", "artist": "Artist", "title_cleaned": "true"},
            {"title": "Raw 6", "artist": "Artist", "title_cleaned": "true"},
        ]
        response = json.dumps([
            {"title": "흰눈 (2027) (White Snow)", "artist": "Artist"},
            {"title": "Boy With Luv (feat. Halsey) (작은 것들을 위한 시)", "artist": "BTS (방탄소년단)"},
            {"title": "[2027] 흰눈 (White Snow)", "artist": "Artist"},
            {"title": "(2027) 흰눈 (White Snow)", "artist": "Artist"},
            {"title": "흰눈 [feat. Halsey]", "artist": "Artist"},
            {"title": "[2027] 흰눈", "artist": "Artist"},
        ])
        with mock.patch.object(gemini_client, "is_available", return_value=True), \
             mock.patch.object(title_cleaner, "call_gemini", return_value=response):
            title_cleaner.clean_titles(mid_tag_songs)
        self.assertEqual(
            mid_tag_songs,
            [
                {"title": "White Snow (흰눈) (2027)", "artist": "Artist", "title_cleaned": "true"},
                {
                    "title": "Boy With Luv (작은 것들을 위한 시) (feat. Halsey)",
                    "artist": "BTS",
                    "title_cleaned": "true",
                },
                {"title": "White Snow (흰눈) [2027]", "artist": "Artist", "title_cleaned": "true"},
                {"title": "White Snow (흰눈) (2027)", "artist": "Artist", "title_cleaned": "true"},
                {"title": "흰눈 [feat. Halsey]", "artist": "Artist", "title_cleaned": "false"},
                {"title": "흰눈 [2027]", "artist": "Artist", "title_cleaned": "false"},
            ],
        )

    def test_load_known_groups_ignores_non_utf8_yaml_files(self):
        self.addCleanup(title_cleaner._load_known_groups.cache_clear)
        with tempfile.TemporaryDirectory() as tmp:
            channels_dir = Path(tmp)
            (channels_dir / "kpop_aliases.yaml").write_bytes(
                "- artist: CustomGroup\n".encode("utf-16")
            )
            (channels_dir / "kpop_manual.yaml").write_bytes(
                "- channel_id: UC_test\n  display_name: CustomManual\n".encode("utf-16")
            )
            with mock.patch.object(config, "CHANNELS_DIR", channels_dir):
                title_cleaner._load_known_groups.cache_clear()
                groups = title_cleaner._load_known_groups()
                self.assertIn("bts", groups)
                self.assertEqual(
                    title_cleaner.format_bilingual_name("서다현 (tripleS)", is_title=False),
                    "서다현 (tripleS)",
                )
                self.assertTrue(title_cleaner.needs_latin_name("서다현 (tripleS)", is_title=False))

    def _create_temp_registry_db(self, path: Path, channels: list[tuple[str, str, str, int]]) -> Path:
        conn = sqlite3.connect(path)
        try:
            conn.execute(
                """
                CREATE TABLE channels (
                    channel_id TEXT PRIMARY KEY,
                    genre TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    source TEXT NOT NULL,
                    is_shared INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.executemany(
                "INSERT INTO channels (channel_id, genre, display_name, source, is_shared) VALUES (?, 'kpop', ?, ?, ?)",
                channels,
            )
            conn.commit()
        finally:
            conn.close()
        return path

    def test_canonical_artist_strips_redundant_hangul_and_keeps_korean_only_and_titles(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = self._create_temp_registry_db(
                Path(tmp) / "registry.db",
                [
                    ("UC_bts", "BTS", "wikidata", 0),
                    ("UC_hwasa", "Hwasa", "wikidata", 0),
                    ("UC_zico", "ZICO", "manual", 0),
                    ("UC_wendy", "Wendy", "wikidata", 0),
                    ("UC_oyeon", "OYEON", "manual", 0),
                    ("UC_siso", "siso", "manual", 0),
                    ("UC_latency", "Latency", "wikidata", 0),
                    ("UC_narsha", "Narsha", "wikidata", 0),
                    ("UC_kimnayoung", "Kim Na-young", "wikidata", 0),
                    ("UC_yoonjongshin", "Yoon Jong Shin", "wikidata", 0),
                    ("UC_baekjiyoung", "Baek Ji-young", "wikidata", 0),
                    ("UC_handonggeun", "Han Dong Geun", "manual", 0),
                    ("UC_leejinah", "Lee Jin Ah", "manual", 0),
                    ("UC_iu", "IU", "wikidata", 0),
                    ("UC_kimjohan", "김조한", "manual", 0),
                    ("UC_hybe", "HYBE LABELS", "manual", 1),
                    ("UC_sony", "Sony Pictures Animation", "manual_video", 0),
                ],
            )
            with mock.patch.object(config, "LOCAL_WORKING_DB_PATH", db_path):
                artist_cases = (
                    ("BTS (방탄소년단)", "BTS"),
                    ("방탄소년단 (BTS)", "BTS"),
                    ("Jung Kook (정국)", "Jung Kook"),
                    ("정국 (Jung Kook)", "Jung Kook"),
                    ("Jung Kook (정국) feat. Latto", "Jung Kook feat. Latto"),
                    ("Jung Kook (정국) (BTS)", "Jung Kook (BTS)"),
                    ("Jimin (지민)", "Jimin"),
                    ("SUGA (슈가)", "SUGA"),
                    ("HWASA (화사)", "HWASA"),
                    ("ZICO (지코)", "ZICO"),
                    ("WENDY (웬디)", "WENDY"),
                    ("OYEON (오연)", "OYEON"),
                    ("siso (시소)", "siso"),
                    ("LATENCY (레이턴시)", "LATENCY"),
                    ("Narsha(나르샤)", "Narsha"),
                    ("아이유 (IU)", "IU"),
                    ("트리플에스 (tripleS)", "tripleS"),
                    ("(G)I-DLE ((여자)아이들)", "(G)I-DLE"),
                    ("(여자)아이들 ((G)I-DLE)", "(G)I-DLE"),
                    ("Verbal Jint (버벌진트)", "Verbal Jint"),
                    # Romanized Korean personal names and untracked acts keep Romanized (Hangul).
                    ("김나영 (Kim Na Young)", "Kim Na Young (김나영)"),
                    ("Kim Na Young (김나영)", "Kim Na Young (김나영)"),
                    ("Yoon Jong Shin (윤종신)", "Yoon Jong Shin (윤종신)"),
                    ("Baek Ji-young (백지영)", "Baek Ji-young (백지영)"),
                    ("Han Dong Geun (한동근)", "Han Dong Geun (한동근)"),
                    ("Lee Jin Ah (이진아)", "Lee Jin Ah (이진아)"),
                    ("Lee So-ra (이소라)", "Lee So-ra (이소라)"),
                    ("이소라 (Lee So-ra)", "Lee So-ra (이소라)"),
                    ("Kim Jo-han (김조한)", "Kim Jo-han (김조한)"),
                    ("J_ust (그_냥)", "J_ust (그_냥)"),
                    ("BUMJIN (범진)", "BUMJIN (범진)"),
                    ("Dosie (도시)", "Dosie (도시)"),
                    # Collaborations, group affiliation tags, and featured credits stay intact.
                    ("Coldplay X BTS", "Coldplay X BTS"),
                    ("Coldplay X BTS (방탄소년단)", "Coldplay X BTS"),
                    ("ROSÉ & Bruno Mars", "ROSÉ & Bruno Mars"),
                    ("gitae (순순희 (기태)), Baek Yeseul (백예슬)", "gitae (순순희 (기태)), Baek Yeseul (백예슬)"),
                    ("Seo Dahyun (서다현) (tripleS)", "Seo Dahyun (서다현) (tripleS)"),
                    ("YongHoon (ONEWE)", "YongHoon (ONEWE)"),
                    ("WENDY (레드벨벳)", "WENDY (레드벨벳)"),
                    ("김민석 (멜로망스) Kim Min Seok", "Kim Min Seok (김민석 (멜로망스))"),
                    ("순순희 (기태) gitae feat. Baek Yeseul (백예슬)", "gitae (순순희 (기태)) feat. Baek Yeseul (백예슬)"),
                    ("IU (아이유) (with YooA)", "IU (with YooA)"),
                )
                for raw, expected in artist_cases:
                    with self.subTest(artist=raw):
                        formatted = title_cleaner.format_bilingual_name(raw, is_title=False)
                        self.assertEqual(formatted, expected)
                        self.assertEqual(
                            title_cleaner.format_bilingual_name(formatted, is_title=False),
                            expected,
                        )

                # Bilingual song titles remain untouched.
                title_cases = (
                    ("FIRE (불타오르네)", "FIRE (불타오르네)"),
                    ("GANGNAM STYLE (강남스타일)", "GANGNAM STYLE (강남스타일)"),
                    ("피 땀 눈물 (Blood Sweat & Tears)", "Blood Sweat & Tears (피 땀 눈물)"),
                )
                for raw, expected in title_cases:
                    with self.subTest(title=raw):
                        self.assertEqual(title_cleaner.format_bilingual_name(raw, is_title=True), expected)

    def test_cached_title_cleaned_rows_heal_and_unify_artist_spellings_across_chart(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_path = self._create_temp_registry_db(
                tmp_path / "registry.db",
                [
                    ("UC_bts", "BTS", "wikidata", 0),
                    ("UC_hwasa", "Hwasa", "wikidata", 0),
                    ("UC_zico", "ZICO", "manual", 0),
                    ("UC_wendy", "Wendy", "wikidata", 0),
                    ("UC_oyeon", "OYEON", "manual", 0),
                ],
            )
            csv_path = tmp_path / "chart.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(("rank", "title", "artist", "url", "peak", "last_views", "release_date", "title_cleaned"))
                writer.writerow(("1", "Dynamite", "BTS (방탄소년단)", "https://www.youtube.com/watch?v=1", "1", "100", "2020.08.21", "true"))
                writer.writerow(("2", "FIRE (불타오르네)", "BTS (방탄소년단)", "https://www.youtube.com/watch?v=2", "2", "90", "2016.05.02", "true"))
                writer.writerow(("3", "Spring Day (봄날)", "BTS", "https://www.youtube.com/watch?v=3", "3", "80", "2017.02.13", "true"))
                writer.writerow(("4", "Good Goodbye", "HWASA (화사)", "https://www.youtube.com/watch?v=4", "4", "70", "2025.01.01", "true"))
                writer.writerow(("5", "SPOT! (feat. JENNIE)", "ZICO (지코)", "https://www.youtube.com/watch?v=5", "5", "60", "2024.04.26", "true"))
                writer.writerow(("6", "Wish You Hell", "Wendy", "https://www.youtube.com/watch?v=6", "6", "50", "2024.03.12", "true"))
                writer.writerow(("7", "Shadows", "WENDY (웬디)", "https://www.youtube.com/watch?v=7", "7", "45", "2026.01.01", "true"))
                writer.writerow(("8", "Track A", "OYEON", "https://www.youtube.com/watch?v=8", "8", "40", "2026.01.01", "true"))
                writer.writerow(("9", "Track B", "OYEON (오연)", "https://www.youtube.com/watch?v=9", "9", "35", "2026.01.01", "true"))
                writer.writerow(("10", "Neol (널)", "Lee So-ra (이소라)", "https://www.youtube.com/watch?v=10", "10", "30", "2026.01.01", "true"))
                writer.writerow(("11", "Love Shot", "EXO", "https://www.youtube.com/watch?v=11", "11", "25", "2018.12.13", "true"))
                writer.writerow(("12", "MAMA", "EXO-K", "https://www.youtube.com/watch?v=12", "12", "20", "2012.04.08", "true"))

            with mock.patch.object(config, "LOCAL_WORKING_DB_PATH", db_path), \
                 mock.patch.object(title_cleaner, "call_gemini", side_effect=AssertionError("0 Gemini calls allowed")):
                songs = pipeline._load_offline(csv_path, limit=None, label="songs")

            artists = [s["artist"] for s in songs]
            self.assertEqual(
                artists,
                [
                    "BTS",
                    "BTS",
                    "BTS",
                    "HWASA",
                    "ZICO",
                    "Wendy",
                    "Wendy",
                    "OYEON",
                    "OYEON",
                    "Lee So-ra (이소라)",
                    "EXO",
                    "EXO-K",
                ],
            )
            self.assertEqual(songs[1]["title"], "FIRE (불타오르네)")
            # No act appears under two conflicting spellings across the chart.
            seen_by_key: dict[str, set[str]] = {}
            for artist in artists:
                base = re.sub(r"\s*\([^A-Za-z()]*[\uAC00-\uD7A3][^A-Za-z()]*\)\s*$", "", artist).strip()
                key = re.sub(r"[\s\-]+", "", base).lower()
                seen_by_key.setdefault(key, set()).add(artist)
            conflicts = {k: v for k, v in seen_by_key.items() if len(v) > 1}
            self.assertEqual(conflicts, {})

    def test_prompt_template_strips_redundant_hangul_for_official_latin_artists(self):
        prompt = title_cleaner._PROMPT_TEMPLATE
        self.assertIn("BTS (방탄소년단) -> BTS", prompt)
        self.assertIn("official", prompt.lower())

    def test_normalize_chart_artists_handles_untracked_conflicts_and_corrupt_db(self):
        with tempfile.TemporaryDirectory() as tmp:
            corrupt_db = Path(tmp) / "corrupt.db"
            corrupt_db.write_bytes(b"not a sqlite file")
            songs = [
                {"rank": "1", "title": "Song 1", "artist": "Taeyeon", "title_cleaned": "true"},
                {"rank": "2", "title": "Song 2", "artist": "TAEYEON", "title_cleaned": "true"},
                {"rank": "3", "title": "Song 3", "artist": "IndieAct", "title_cleaned": "true"},
                {"rank": "4", "title": "Song 4", "artist": "IndieAct (인디액트)", "title_cleaned": "true"},
                {"rank": "5", "title": "Song 5", "artist": "Coldplay X BTS (방탄소년단)", "title_cleaned": "true"},
                {"rank": "6", "title": "Song 6", "artist": "BTS (방탄소년단)", "title_cleaned": "false"},
            ]
            with mock.patch.object(config, "LOCAL_WORKING_DB_PATH", corrupt_db):
                title_cleaner.normalize_chart_artists(songs, only_cleaned=True)

        self.assertEqual(
            [s["artist"] for s in songs],
            [
                "Taeyeon",
                "Taeyeon",
                "IndieAct",
                "IndieAct",
                "Coldplay X BTS",
                "BTS (방탄소년단)",
            ],
        )

    def test_romanized_personal_names_unchanged_when_added_to_registry(self):
        personal_cases = (
            ("Lee So-ra (이소라)", "Lee So-ra (이소라)"),
            ("Kim Na Young (김나영)", "Kim Na Young (김나영)"),
            ("Yoon Jong Shin (윤종신)", "Yoon Jong Shin (윤종신)"),
            ("Baek Ji-young (백지영)", "Baek Ji-young (백지영)"),
            ("Han Dong Geun (한동근)", "Han Dong Geun (한동근)"),
            ("Lee Jin Ah (이진아)", "Lee Jin Ah (이진아)"),
            ("Yerin Baek (백예린)", "Yerin Baek (백예린)"),
            ("Seo Dahyun (서다현)", "Seo Dahyun (서다현)"),
            ("Sunwoo Jung A (선우정아)", "Sunwoo Jung A (선우정아)"),
        )
        stage_cases = (
            ("BTS (방탄소년단)", "BTS"),
            ("HWASA (화사)", "HWASA"),
            ("ZICO (지코)", "ZICO"),
            ("WENDY (웬디)", "WENDY"),
            ("LATENCY (레이턴시)", "LATENCY"),
            ("Narsha(나르샤)", "Narsha"),
            ("siso (시소)", "siso"),
            ("OYEON (오연)", "OYEON"),
            ("The Rose (더로즈)", "The Rose"),
            ("Jay Park (박재범)", "Jay Park"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_without = self._create_temp_registry_db(
                tmp_path / "without.db",
                [
                    ("UC_bts", "BTS", "wikidata", 0),
                    ("UC_hwasa", "Hwasa", "wikidata", 0),
                    ("UC_zico", "ZICO", "manual", 0),
                    ("UC_wendy", "Wendy", "wikidata", 0),
                    ("UC_latency", "Latency", "wikidata", 0),
                    ("UC_narsha", "Narsha", "wikidata", 0),
                    ("UC_siso", "siso", "manual", 0),
                    ("UC_oyeon", "OYEON", "manual", 0),
                    ("UC_therose", "The Rose", "wikidata", 0),
                    ("UC_jaypark", "Jay Park", "wikidata", 0),
                ],
            )
            db_with = self._create_temp_registry_db(
                tmp_path / "with.db",
                [
                    ("UC_bts", "BTS", "wikidata", 0),
                    ("UC_hwasa", "Hwasa", "wikidata", 0),
                    ("UC_zico", "ZICO", "manual", 0),
                    ("UC_wendy", "Wendy", "wikidata", 0),
                    ("UC_latency", "Latency", "wikidata", 0),
                    ("UC_narsha", "Narsha", "wikidata", 0),
                    ("UC_siso", "siso", "manual", 0),
                    ("UC_oyeon", "OYEON", "manual", 0),
                    ("UC_therose", "The Rose", "wikidata", 0),
                    ("UC_jaypark", "Jay Park", "wikidata", 0),
                    ("UC_leesora", "Lee So-ra", "wikidata", 0),
                    ("UC_kimnayoung", "Kim Na-young", "wikidata", 0),
                    ("UC_yoonjongshin", "Yoon Jong Shin", "wikidata", 0),
                    ("UC_baekjiyoung", "Baek Ji-young", "wikidata", 0),
                    ("UC_handonggeun", "Han Dong Geun", "manual", 0),
                    ("UC_leejinah", "Lee Jin Ah", "manual", 0),
                    ("UC_yerinbaek", "Yerin Baek", "wikidata", 0),
                    ("UC_seodahyun", "Seo Dahyun", "wikidata", 0),
                    ("UC_sunwoojunga", "Sunwoo Jung A", "manual", 0),
                ],
            )
            empty_channels = tmp_path / "empty_channels"
            empty_channels.mkdir()
            with mock.patch.object(config, "CHANNELS_DIR", empty_channels), \
                 mock.patch.object(config, "LOCAL_WORKING_DB_PATH", db_without):
                before_results = {
                    raw: title_cleaner.format_bilingual_name(raw, is_title=False)
                    for raw, _ in personal_cases
                }
            with mock.patch.object(config, "LOCAL_WORKING_DB_PATH", db_with):
                for raw, expected in personal_cases:
                    with self.subTest(personal=raw):
                        after = title_cleaner.format_bilingual_name(raw, is_title=False)
                        self.assertEqual(after, expected)
                        self.assertEqual(after, before_results[raw])
                for raw, expected in stage_cases:
                    with self.subTest(stage=raw):
                        self.assertEqual(title_cleaner.format_bilingual_name(raw, is_title=False), expected)

    def test_aliased_stage_names_strip_before_personal_name_rule(self):
        kept_personal = (
            "Lee So-ra (이소라)",
            "Kim Na Young (김나영)",
            "Han Dong Geun (한동근)",
            "Lee Jin Ah (이진아)",
            "Yoon Jong Shin (윤종신)",
            "Baek Ji-young (백지영)",
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_path = self._create_temp_registry_db(
                tmp_path / "registry.db",
                [
                    ("UC_leesora", "Lee So-ra", "wikidata", 0),
                    ("UC_kimnayoung", "Kim Na-young", "wikidata", 0),
                    ("UC_handonggeun", "Han Dong Geun", "manual", 0),
                    ("UC_leejinah", "Lee Jin Ah", "manual", 0),
                    ("UC_yoonjongshin", "Yoon Jong Shin", "wikidata", 0),
                    ("UC_baekjiyoung", "Baek Ji-young", "wikidata", 0),
                    ("UC_junjin", "Jun Jin", "wikidata", 0),
                ],
            )
            with mock.patch.object(config, "LOCAL_WORKING_DB_PATH", db_path):
                for raw, expected in (
                    ("Jung Kook (정국)", "Jung Kook"),
                    ("정국 (Jung Kook)", "Jung Kook"),
                    ("Jung Kook (정국) feat. Latto", "Jung Kook feat. Latto"),
                    ("Jung Kook (방탄소년단)", "Jung Kook (방탄소년단)"),
                    ("Jun Jin (전진)", "Jun Jin (전진)"),
                ):
                    with self.subTest(real_alias=raw):
                        self.assertEqual(title_cleaner.format_bilingual_name(raw, is_title=False), expected)
                for raw in kept_personal:
                    with self.subTest(kept=raw):
                        self.assertEqual(title_cleaner.format_bilingual_name(raw, is_title=False), raw)

                songs = [
                    {"rank": "1", "title": "Dynamite", "artist": "BTS (방탄소년단)", "title_cleaned": "true"},
                    {"rank": "2", "title": "Seven", "artist": "Jung Kook (정국)", "title_cleaned": "true"},
                    {"rank": "3", "title": "3D", "artist": "정국 (Jung Kook)", "title_cleaned": "true"},
                    {"rank": "4", "title": "Who", "artist": "Jimin (지민)", "title_cleaned": "true"},
                ]
                title_cleaner.normalize_chart_artists(songs, only_cleaned=True)
                self.assertEqual(
                    [s["artist"] for s in songs],
                    ["BTS", "Jung Kook", "Jung Kook", "Jimin"],
                )

            custom_channels = tmp_path / "custom_channels"
            custom_channels.mkdir()
            (custom_channels / "kpop_aliases.yaml").write_text(
                "- artist: Shinhwa\n"
                "  aliases:\n"
                "    - name: Jun Jin\n"
                "      match: [\"Jun Jin\", \"전진\"]\n"
                "- artist: BTS\n"
                "  aliases:\n"
                "    - name: Jung Kook\n"
                "      match: [\"정국 (Jung Kook)\"]\n",
                encoding="utf-8",
            )
            with mock.patch.object(config, "CHANNELS_DIR", custom_channels), \
                 mock.patch.object(config, "LOCAL_WORKING_DB_PATH", db_path):
                for raw, expected in (
                    ("Jun Jin (전진)", "Jun Jin"),
                    ("전진 (Jun Jin)", "Jun Jin"),
                    ("Jung Kook (정국)", "Jung Kook"),
                    ("정국 (Jung Kook)", "Jung Kook"),
                ):
                    with self.subTest(custom_alias=raw):
                        self.assertEqual(title_cleaner.format_bilingual_name(raw, is_title=False), expected)
                for raw in kept_personal:
                    with self.subTest(custom_kept=raw):
                        self.assertEqual(title_cleaner.format_bilingual_name(raw, is_title=False), raw)
