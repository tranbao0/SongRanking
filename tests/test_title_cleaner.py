import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from . import context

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
        )
        for title, artist in clean_pairs:
            with self.subTest(title=title, artist=artist):
                self.assertFalse(title_cleaner.has_uncleaned_metadata(title, artist))
                self.assertFalse(title_cleaner.needs_title_cleanup(title, artist))

        self.assertTrue(title_cleaner.needs_title_cleanup("널", "Artist"))
        self.assertTrue(title_cleaner.needs_title_cleanup("Golden", "이소라"))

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
            ("버벌진트 (Verbal Jint)", "Verbal Jint (버벌진트)"),
            ("조영 (Cho Young)", "Cho Young (조영)"),
            ("아이유 (IU)", "IU (아이유)"),
            ("J_ust(그_냥)", "J_ust (그_냥)"),
            ("음율 UmYull", "UmYull (음율)"),
            ("유영현 Yoo Younghyun", "Yoo Younghyun (유영현)"),
            ("초원 CHOWON", "CHOWON (초원)"),
            ("방탄소년단 (BTS)", "BTS (방탄소년단)"),
            ("트리플에스 (tripleS)", "tripleS (트리플에스)"),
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
            ("(G)I-DLE ((여자)아이들)", "(G)I-DLE ((여자)아이들)"),
            ("(여자)아이들 ((G)I-DLE)", "(G)I-DLE ((여자)아이들)"),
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
            ("투모로우바이투게더 Tomorrow X Together", "Tomorrow X Together (투모로우바이투게더)"),
            ("몬스타엑스 Monsta X", "Monsta X (몬스타엑스)"),
            ("투엑스 Two X", "Two X (투엑스)"),
            ("오메가엑스 OMEGA X", "OMEGA X (오메가엑스)"),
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
        for raw, expected in cases:
            with self.subTest(raw=raw):
                formatted = title_cleaner.format_bilingual_name(raw, is_title=False)
                self.assertEqual(formatted, expected)
                self.assertEqual(title_cleaner.format_bilingual_name(formatted, is_title=False), expected)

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
                    "artist": "BTS (방탄소년단)",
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
