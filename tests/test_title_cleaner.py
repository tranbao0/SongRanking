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
            ("딴소리 (feat. 안신애) (Ttansori)", True),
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
            ("널", "이소라 (Lee Sora)", False),
            ("널 (Neol)", "이소라", False),
            ("널 (Neol)", "이소라 (Lee Sora)", True),
            ("딴소리 (feat. 안신애)", "Artist", False),
            ("딴소리 (Ttansori) (feat. 안신애)", "Artist", True),
            ("2002", "이소라 (Lee Sora)", True),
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
        songs = [{"title": "딴소리 (Ttansori) (feat. 안신애)", "artist": "Artist"}]
        response = json.dumps(songs)

        with mock.patch.object(gemini_client, "is_available", return_value=True), \
             mock.patch.object(title_cleaner, "call_gemini", return_value=response) as clean:
            title_cleaner.clean_titles(songs)

        prompt = clean.call_args.args[0]
        self.assertIn("before any tags", prompt)
        self.assertIn("Keep an existing Latin name in parentheses", prompt)
        self.assertEqual(songs[0]["title"], "딴소리 (Ttansori) (feat. 안신애)")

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
                {"title": "널", "artist": "이소라 (Lee Sora)", "title_cleaned": "false"},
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
