import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from . import context

import charts
from render import pipeline
from shared import config, gemini_client, title_cleaner


class ChartTitleCleanupTest(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(temp)
        self.csv_path = root / "charts" / "test.csv"
        self.csv_path.parent.mkdir()
        self.results = [
            {
                "url": f"https://www.youtube.com/watch?v={name}",
                "title": f"[MV] {name}",
                "uploader": "1theK",
                "views": 100,
                "release_year": 2024,
                "release_date": "2024.01.01",
                "years_on_chart": 2,
            }
            for name in ("First", "Second")
        ]
        self.compute = self.enterContext(mock.patch.object(charts, "compute_chart", return_value=self.results))
        self.enterContext(mock.patch.object(charts, "load_definition", return_value={}))
        self.enterContext(mock.patch.object(config, "CHARTS_DIR", self.csv_path.parent))
        self.enterContext(mock.patch.object(pipeline, "CLIPS_DIR", str(root / "clips")))
        unexpected_fetch = mock.Mock(side_effect=AssertionError("Unexpected metadata fetch"))
        self.enterContext(mock.patch.object(pipeline, "_select_backend", return_value=(unexpected_fetch, None)))
        self.enterContext(mock.patch.object(pipeline, "load_style", return_value={"transition": {"duration": 0}}))
        self.enterContext(mock.patch.object(pipeline, "detect_render_backend", return_value=None))
        self.enterContext(mock.patch.object(pipeline, "cached_clip", return_value=None))
        self.enterContext(mock.patch.object(pipeline, "pick_clip", return_value=(60.0, 75.0)))
        self.enterContext(mock.patch.object(pipeline, "download_song", return_value="raw.mp4"))
        self.enterContext(mock.patch.object(pipeline, "encode_song", return_value="song.mp4"))
        self.enterContext(mock.patch.object(pipeline, "encode_transition", return_value="transition.mp4"))
        self.enterContext(mock.patch.object(pipeline, "concatenate_clips"))
        self.enterContext(mock.patch("render.thumbnail.generate_chart_thumbnail"))
        self.available = self.enterContext(mock.patch.object(gemini_client, "is_available", return_value=True))
        self.gemini = self.enterContext(mock.patch.object(title_cleaner, "call_gemini", side_effect=self.clean))

    def clean(self, prompt, **kwargs):
        return json.dumps([
            {"title": title, "artist": "Artist"}
            for title in ("First", "Second")
            if f"title: [MV] {title} | artist: 1theK" in prompt
        ])

    def run_chart(self, name="test", **kwargs):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            pipeline.run_pipeline(chart_name=name, download_workers=1, encode_workers=1, **kwargs)
        with (self.csv_path.parent / f"{name}.csv").open(newline="", encoding="utf-8") as state:
            rows = list(csv.DictReader(state))
        return [(row["title"], row["artist"], row.get("title_cleaned")) for row in rows], output.getvalue()

    def run_chart_rejected(self, count, name="test", **kwargs):
        """Run a chart whose credits stay unfinished; it must stop before any download."""
        pipeline.download_song.reset_mock()
        csv_path = self.csv_path.parent / f"{name}.csv"
        before = csv_path.read_bytes() if csv_path.exists() else None
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(
            ValueError, rf"has {count} song\(s\) without a finished credit",
        ) as raised:
            pipeline.run_pipeline(chart_name=name, download_workers=1, encode_workers=1, **kwargs)
        pipeline.download_song.assert_not_called()
        self.assertEqual(csv_path.read_bytes() if csv_path.exists() else None, before)
        return str(raised.exception)

    def test_interrupted_render_reuses_cleaned_titles_without_advancing_chart_history(self):
        self.csv_path.write_text(
            "rank,last_rank,last_views,peak,views_baseline,title,artist,url,title_cleaned\n"
            f"1,1,100,1,90,First,Artist,{self.results[0]['url']},true\n",
            encoding="utf-8",
        )
        original = self.csv_path.read_bytes()
        self.results[0]["views"] = 200
        pipeline.concatenate_clips.side_effect = RuntimeError("concat boom")
        with self.assertRaisesRegex(RuntimeError, "concat boom"):
            self.run_chart()
        self.gemini.assert_called_once()
        self.assertEqual(self.csv_path.read_bytes(), original)

        self.gemini.reset_mock()
        pipeline.concatenate_clips.side_effect = None
        rows, _ = self.run_chart()
        self.gemini.assert_not_called()
        self.assertEqual(rows, [("First", "Artist", "true"), ("Second", "Artist", "true")])
        self.assertFalse((Path(pipeline.CLIPS_DIR) / "test" / ".pending_titles.json").exists())

    def test_cleaned_titles_are_reused_by_video_id_across_charts(self):
        names = ("Alpha", "Beta", "Gamma")
        ids = ("AAAAAAAAAA1", "BBBBBBBBBB2", "CCCCCCCCCC3")
        self.compute.return_value = [
            {**self.results[0], "url": f"https://www.youtube.com/watch?v={video_id}",
             "title": f"[MV] {name}", "views": views}
            for name, video_id, views in zip(names, ids, (300, 200, 100))
        ]
        with (self.csv_path.parent / "other.csv").open("w", newline="", encoding="utf-8") as state:
            writer = csv.writer(state)
            writer.writerow(("rank", "title", "artist", "url", "peak", "title_cleaned"))
            writer.writerow(("1", "Alpha Song", "Alpha Artist", f"https://youtu.be/{ids[0]}", "1", "true"))
        with (self.csv_path.parent / "acts.csv").open("w", newline="", encoding="utf-8") as state:
            writer = csv.writer(state)
            writer.writerow(("rank", "title", "artist", "url", "peak", "title_cleaned", "act"))
            writer.writerow(("1", "Beta Song", "Beta Act", f"https://www.youtube.com/watch?v={ids[1]}",
                             "1", "true", "Beta Act"))
        self.gemini.side_effect = lambda prompt, **kwargs: json.dumps([
            {"title": f"{name} Song", "artist": "Artist"}
            for name in names
            if f"title: [MV] {name} | artist: 1theK" in prompt
        ])

        rows, _ = self.run_chart()

        self.gemini.assert_called_once()
        entries_text = self.gemini.call_args.args[0].split("\n\n", 1)[1]
        self.assertNotIn("Alpha", entries_text)
        self.assertIn("title: [MV] Beta | artist: 1theK", entries_text)
        self.assertIn("title: [MV] Gamma | artist: 1theK", entries_text)
        expected = [("Alpha Song", "Alpha Artist", "true"), ("Beta Song", "Artist", "true"),
                    ("Gamma Song", "Artist", "true")]
        self.assertEqual(rows, expected)

        self.gemini.reset_mock()
        rows, _ = self.run_chart(name="second")
        self.gemini.assert_not_called()
        self.assertEqual(rows, expected)

    def test_line_breaks_in_registry_cached_shared_and_pending_titles_are_saved_as_single_spaces(self):
        ids = ("AAAAAAAAAA1", "BBBBBBBBBB2", "CCCCCCCCCC3", "DDDDDDDDDD4")
        urls = [f"https://www.youtube.com/watch?v={video_id}" for video_id in ids]
        self.compute.return_value = [
            {**self.results[0], "url": url, "title": title, "uploader": uploader, "views": views}
            for url, title, uploader, views in zip(
                urls,
                ("Beautiful Criminals\r(아름다운 범죄)", "[MV] Two", "[MV] Three", "[MV] Four"),
                ("Red\r\nVelvet", "1theK", "1theK", "1theK"),
                (400, 300, 200, 100),
            )
        ]
        with self.csv_path.open("w", newline="", encoding="utf-8") as state:
            writer = csv.writer(state)
            writer.writerow(("rank", "title", "artist", "url", "peak", "title_cleaned"))
            writer.writerow(("2", "Love \r\nShot", "PARK JI\r\nHOON", urls[1], "2", "true"))
        with (self.csv_path.parent / "other.csv").open("w", newline="", encoding="utf-8") as state:
            writer = csv.writer(state)
            writer.writerow(("rank", "title", "artist", "url", "peak", "title_cleaned"))
            writer.writerow(("1", "Lonely\n\rNight", "Siha", f"https://youtu.be/{ids[2]}", "1", "true"))
        pending_path = pipeline._pending_titles_cache_path(str(self.csv_path))
        pending_path.parent.mkdir(parents=True)
        pending_path.write_text(json.dumps({
            urls[3]: {"title": "Four\r\n\r\nSong", "artist": "Four \n Artist", "title_cleaned": "true"},
        }), encoding="utf-8")
        self.available.return_value = False

        rows, _ = self.run_chart()

        self.gemini.assert_not_called()
        self.assertEqual(rows, [
            ("Beautiful Criminals (아름다운 범죄)", "Red Velvet", "false"),
            ("Love Shot", "PARK JI HOON", "true"),
            ("Lonely Night", "Siha", "true"),
            ("Four Song", "Four Artist", "true"),
        ])

    def test_offline_rows_with_line_breaks_render_as_single_spaces(self):
        from render import overlay

        with self.csv_path.open("w", newline="", encoding="utf-8") as state:
            writer = csv.writer(state)
            writer.writerow(("rank", "title", "artist", "url", "peak", "last_views", "release_date", "title_cleaned"))
            writer.writerow(("1", "Love\r\nShot", "EXO", "https://www.youtube.com/watch?v=1", "1", "100", "2018.12.13", "true"))
            writer.writerow(("2", "[M/V] STi(스티) - Beautiful Criminals\r(아름다운 범죄)", "1the\nK",
                             "https://www.youtube.com/watch?v=2", "2", "90", "2019.12.09", "true"))
            writer.writerow(("3", "Beautiful Criminals\n(아름다운 범죄)", "STi\r\n", "https://www.youtube.com/watch?v=3",
                             "3", "80", "2019.12.09", "false"))

        songs = pipeline._load_offline(self.csv_path, limit=None, label="songs")

        self.assertEqual(songs[0]["title"], "Love Shot")
        style = overlay.load_style()
        for song in songs:
            with self.subTest(title=song["title"]):
                params = dict(rank=int(song["rank"]), peak=1, release_date=song["release_date"],
                              months_on_chart=1, views=int(song["last_views"]))
                single_line = {key: " ".join(song[key].split()) for key in ("title", "artist")}
                self.assertEqual(
                    overlay.build_overlay_image(style, title=song["title"], artist=song["artist"], **params).tobytes(),
                    overlay.build_overlay_image(style, **single_line, **params).tobytes(),
                )

    def test_failed_chunk_is_saved_and_only_that_song_is_retried(self):
        def fail_second(prompt, **kwargs):
            if "title: [MV] Second |" in prompt:
                return "invalid JSON"
            return self.clean(prompt, **kwargs)

        self.gemini.side_effect = fail_second
        with mock.patch.object(title_cleaner, "_CHUNK_SIZE", 1):
            message = self.run_chart_rejected(1)

        self.assertIn("song 2: 1theK - [MV] Second", message)
        self.gemini.reset_mock(side_effect=True)
        self.gemini.side_effect = self.clean
        rows, _ = self.run_chart()
        self.gemini.assert_called_once()
        prompt = self.gemini.call_args.args[0]
        self.assertIn("title: [MV] Second | artist: 1theK", prompt)
        self.assertNotIn("title: [MV] First |", prompt)
        self.assertEqual(rows, [("First", "Artist", "true"), ("Second", "Artist", "true")])

    def test_unavailable_gemini_leaves_all_new_songs_pending_until_next_run(self):
        self.available.return_value = False
        self.run_chart_rejected(2)
        self.gemini.assert_not_called()
        self.available.return_value = True
        rows, _ = self.run_chart()
        with self.subTest(run="retry"):
            self.gemini.assert_called_once()
            self.assertEqual(rows, [("First", "Artist", "true"), ("Second", "Artist", "true")])

    def test_search_with_unavailable_gemini_retries_raw_titles_next_run(self):
        data_file = self.csv_path.parent.parent / "songs.csv"
        self.enterContext(mock.patch.object(pipeline, "DATA_FILE", str(data_file)))
        results = [
            {**self.results[0], "url": "https://www.youtube.com/watch?v=IVEIVEIVE01",
             "title": "IVE 아이브 'LOVE DIVE' MV", "uploader": "STARSHIP", "views": 200},
            {**self.results[0], "url": "https://www.youtube.com/watch?v=IUIUIUIUI02",
             "title": "IU - Blueming", "uploader": "IU Official", "views": 100},
        ]
        search = mock.Mock(return_value=results)
        unexpected_fetch = mock.Mock(side_effect=AssertionError("Unexpected metadata fetch"))
        self.enterContext(mock.patch.object(pipeline, "_select_backend", return_value=(unexpected_fetch, search)))
        self.gemini.side_effect = lambda prompt, **kwargs: json.dumps([
            {"title": title, "artist": artist}
            for raw, title, artist in (("LOVE DIVE", "LOVE DIVE", "IVE"), ("Blueming", "Blueming", "IU"))
            if raw in prompt
        ])

        def run_search():
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.run_pipeline(search="kpop", download_workers=1, encode_workers=1)
            with data_file.open(newline="", encoding="utf-8") as state:
                return [(row["title"], row["artist"], row.get("title_cleaned")) for row in csv.DictReader(state)]

        self.available.return_value = False
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(
            ValueError, r"1 song\(s\) without a finished credit:\n  song 1: STARSHIP - IVE 아이브 'LOVE DIVE' MV",
        ):
            pipeline.run_pipeline(search="kpop", download_workers=1, encode_workers=1)
        self.gemini.assert_not_called()
        pipeline.download_song.assert_not_called()
        self.assertFalse(data_file.exists())
        self.available.return_value = True
        rows = run_search()
        with self.subTest(run="retry"):
            self.gemini.assert_called_once()
            self.assertEqual(rows, [("LOVE DIVE", "IVE", "true"), ("Blueming", "IU", "true")])

    def test_legacy_chart_rows_are_reused_and_migrate_even_if_off_chart(self):
        with self.csv_path.open("w", newline="", encoding="utf-8") as state:
            writer = csv.writer(state)
            writer.writerow(("rank", "title", "artist", "url", "peak"))
            writer.writerow(("1", "Approved First", "Approved Artist", self.results[0]["url"], "1"))
            writer.writerow(("2", "Approved Second", "Approved Artist", self.results[1]["url"], "2"))
        self.compute.return_value = self.results[:1]
        rows, _ = self.run_chart()
        self.gemini.assert_not_called()
        self.assertEqual(rows, [("Approved First", "Approved Artist", "true"),
                                ("Approved Second", "Approved Artist", "true")])
        self.compute.return_value = self.results
        self.run_chart()
        self.gemini.assert_not_called()

    def test_cleaned_rows_are_never_resent(self):
        self.run_chart()
        self.gemini.reset_mock()
        rows, _ = self.run_chart()
        self.gemini.assert_not_called()
        self.assertEqual(rows, [("First", "Artist", "true"), ("Second", "Artist", "true")])

    def test_cached_rows_with_non_latin_names_are_sent_for_cleanup(self):
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                with self.csv_path.open("w", newline="", encoding="utf-8") as state:
                    writer = csv.writer(state)
                    headers = ("rank", "title", "artist", "url", "peak")
                    cleaned = () if legacy else ("true",)
                    writer.writerow(headers if legacy else (*headers, "title_cleaned"))
                    writer.writerow(("1", "널", "이소라", self.results[0]["url"], "1", *cleaned))
                    writer.writerow(("2", "Shadows", "WENDY", self.results[1]["url"], "2", *cleaned))
                self.gemini.reset_mock(side_effect=True)
                self.gemini.return_value = json.dumps([{"title": "Neol (널)", "artist": "Lee Sora (이소라)"}])

                rows, _ = self.run_chart()

                self.gemini.assert_called_once()
                prompt = self.gemini.call_args.args[0]
                self.assertIn("title: 널 | artist: 이소라", prompt)
                self.assertNotIn("title: [MV] Second |", prompt)
                self.assertEqual(rows, [("Neol (널)", "Lee Sora (이소라)", "true"),
                                        ("Shadows", "WENDY", "true")])

    def test_cached_title_with_tags_survives_failed_cleanup_and_is_retried(self):
        title = "딴소리 (feat. 안신애)"
        artist = "김동률 (Kim Dong Ryul)"
        formatted_artist = "Kim Dong Ryul (김동률)"
        with self.csv_path.open("w", newline="", encoding="utf-8") as state:
            writer = csv.writer(state)
            writer.writerow(("rank", "title", "artist", "url", "peak", "title_cleaned"))
            writer.writerow(("1", title, artist, self.results[0]["url"], "1", "true"))
            writer.writerow(("2", "Shadows", "WENDY", self.results[1]["url"], "2", "true"))

        failures = (
            ("empty reply", True, None, None),
            ("no key", False, None, None),
            ("cutoff", True, None, gemini_client.ResponseCutOff),
            ("wrong row count", True, "[]", None),
        )
        for failure, available, reply, error in failures:
            with self.subTest(failure=failure):
                self.available.return_value = available
                self.gemini.reset_mock()
                self.gemini.side_effect = error
                self.gemini.return_value = reply

                message = self.run_chart_rejected(1)

                if available:
                    self.gemini.assert_called_once()
                    self.assertIn(f"title: {title} | artist: {formatted_artist}", self.gemini.call_args.args[0])
                else:
                    self.gemini.assert_not_called()
                self.assertIn(f"song 1: {formatted_artist} - {title}", message)
                self.assertIn("title has no Latin name", message)

    def test_cleanup_without_a_latin_name_warns_and_retries(self):
        self.gemini.side_effect = None
        self.gemini.return_value = json.dumps([
            {"title": "Neol (널)", "artist": "이소라"},
            {"title": "Shadows", "artist": "WENDY"},
        ])

        message = self.run_chart_rejected(1)
        self.assertIn("song 1: 이소라 - Neol (널)", message)
        self.assertIn("artist has no Latin name", message)

        self.gemini.reset_mock()
        self.gemini.return_value = json.dumps([{"title": "Neol (널)", "artist": "Lee Sora (이소라)"}])
        rows, _ = self.run_chart()
        self.gemini.assert_called_once()
        self.assertEqual(rows, [("Neol (널)", "Lee Sora (이소라)", "true"), ("Shadows", "WENDY", "true")])

    def test_dirty_cached_rows_use_fresh_representative_metadata_for_cleanup(self):
        fresh_results = [
            {
                "url": "https://www.youtube.com/watch?v=hmE9f-TEutc",
                "title": "BTS (방탄소년단) '피 땀 눈물 (Blood Sweat & Tears)' Official MV",
                "uploader": "BTS",
                "views": 300,
                "release_year": 2016,
                "release_date": "2016.10.09",
                "years_on_chart": 11,
            },
            {
                "url": "https://www.youtube.com/watch?v=983bBbJx0Mk",
                "title": '"Soda Pop" Official Song Clip | KPop Demon Hunters',
                "uploader": "Sony Animation",
                "views": 200,
                "release_year": 2025,
                "release_date": "2025.06.23",
                "years_on_chart": 2,
            },
            {
                "url": "https://www.youtube.com/watch?v=yebNIHKAC4A",
                "title": '"Golden" Official MV | KPop Demon Hunters | Sony Animation',
                "uploader": "Sony Animation",
                "views": 100,
                "release_year": 2025,
                "release_date": "2025.06.23",
                "years_on_chart": 2,
            },
        ]
        self.compute.return_value = fresh_results

        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                with self.csv_path.open("w", newline="", encoding="utf-8") as state:
                    writer = csv.writer(state)
                    headers = ("rank", "title", "artist", "url", "peak")
                    cleaned = () if legacy else ("true",)
                    writer.writerow(headers if legacy else (*headers, "title_cleaned"))
                    writer.writerow((
                        "1",
                        "[CHOREOGRAPHY] BTS (방탄소년단) '피 땀 눈물 (Blood Sweat & Tears)' Dance Practice",
                        "HYBE LABELS",
                        fresh_results[0]["url"],
                        "1",
                        *cleaned,
                    ))
                    writer.writerow((
                        "2",
                        '"Soda Pop" Official Lyric Video | KPop Demon Hunters | Sony Animation',
                        "HUNTR/X - Golden (pinned video only)",
                        fresh_results[1]["url"],
                        "2",
                        *cleaned,
                    ))
                    writer.writerow((
                        "3",
                        "Golden",
                        "HUNTR/X",
                        fresh_results[2]["url"],
                        "3",
                        *cleaned,
                    ))

                self.gemini.reset_mock(side_effect=True)
                self.gemini.return_value = json.dumps([
                    {"title": "피 땀 눈물 (Blood Sweat & Tears)", "artist": "BTS (방탄소년단)"},
                    {"title": "Soda Pop", "artist": "Saja Boys"},
                ])

                rows, _ = self.run_chart()

                self.gemini.assert_called_once()
                entries_text = self.gemini.call_args.args[0].split("\n\n", 1)[1]
                self.assertIn(
                    "title: BTS (방탄소년단) '피 땀 눈물 (Blood Sweat & Tears)' Official MV | artist: BTS",
                    entries_text,
                )
                self.assertIn(
                    'title: "Soda Pop" Official Song Clip | KPop Demon Hunters | artist: Sony Animation',
                    entries_text,
                )
                self.assertNotIn("[CHOREOGRAPHY]", entries_text)
                self.assertNotIn("HYBE LABELS", entries_text)
                self.assertNotIn("(pinned video only)", entries_text)
                self.assertNotIn("Golden", entries_text)
                self.assertEqual(
                    rows,
                    [
                        ("Blood Sweat & Tears (피 땀 눈물)", "BTS", "true"),
                        ("Soda Pop", "Saja Boys", "true"),
                        ("Golden", "HUNTR/X", "true"),
                    ],
                )

    def test_dirty_cached_row_keeps_fresh_representative_when_cleanup_fails_or_stays_dirty(self):
        fresh_results = [
            {
                "url": "https://www.youtube.com/watch?v=hmE9f-TEutc",
                "title": "BTS (방탄소년단) '피 땀 눈물 (Blood Sweat & Tears)' Official MV",
                "uploader": "BTS",
                "views": 300,
                "release_year": 2016,
                "release_date": "2016.10.09",
                "years_on_chart": 11,
            },
            {
                "url": "https://www.youtube.com/watch?v=yebNIHKAC4A",
                "title": '"Golden" Official MV | KPop Demon Hunters | Sony Animation',
                "uploader": "Sony Animation",
                "views": 100,
                "release_year": 2025,
                "release_date": "2025.06.23",
                "years_on_chart": 2,
            },
        ]
        self.compute.return_value = fresh_results

        cases = (
            ("gemini_unavailable", False, None),
            ("gemini_empty_reply", True, None),
            (
                "gemini_dirty_reply",
                True,
                json.dumps([{"title": "피 땀 눈물 (Blood Sweat & Tears) Official MV", "artist": "HYBE LABELS"}]),
            ),
            (
                "gemini_shared_label_reply",
                True,
                json.dumps([{"title": "피 땀 눈물 (Blood Sweat & Tears)", "artist": "Cube Entertainment"}]),
            ),
            (
                "gemini_studio_label_reply",
                True,
                json.dumps([{"title": "Golden", "artist": "Sony Pictures Animation"}]),
            ),
        )
        for label, available, reply in cases:
            with self.subTest(case=label):
                with self.csv_path.open("w", newline="", encoding="utf-8") as state:
                    writer = csv.writer(state)
                    writer.writerow(("rank", "title", "artist", "url", "peak", "title_cleaned"))
                    writer.writerow((
                        "1",
                        "[CHOREOGRAPHY] BTS (방탄소년단) '피 땀 눈물 (Blood Sweat & Tears)' Dance Practice",
                        "HYBE LABELS",
                        fresh_results[0]["url"],
                        "1",
                        "true",
                    ))
                    writer.writerow(("2", "Golden", "HUNTR/X", fresh_results[1]["url"], "2", "true"))

                self.available.return_value = available
                self.gemini.reset_mock(side_effect=True)
                self.gemini.return_value = reply

                message = self.run_chart_rejected(1)

                self.assertIn("song 1: BTS - BTS (방탄소년단) '피 땀 눈물 (Blood Sweat & Tears)' Official MV", message)
                self.assertIn("raw video tags in the title", message)
                self.assertNotIn("HUNTR/X", message)

    def test_cached_row_with_shared_label_uploader_is_not_reused(self):
        fresh_results = [
            {
                "url": "https://www.youtube.com/watch?v=crybaby0001",
                "title": "신지훈 (Shin Ji Hoon) - 울보 (Crybaby) Official MV",
                "uploader": "Cube Entertainment",
                "views": 300,
                "release_year": 2014,
                "release_date": "2014.05.22",
                "years_on_chart": 13,
            },
            {
                "url": "https://www.youtube.com/watch?v=yebNIHKAC4A",
                "title": '"Golden" Official Lyric Video | KPop Demon Hunters | Sony Animation',
                "uploader": "Sony Pictures Animation",
                "views": 200,
                "release_year": 2025,
                "release_date": "2025.06.23",
                "years_on_chart": 2,
            },
            {
                "url": "https://www.youtube.com/watch?v=983bBbJx0Mk",
                "title": '"Soda Pop" Official Song Clip | KPop Demon Hunters',
                "uploader": "Sony Pictures Animation",
                "views": 100,
                "release_year": 2025,
                "release_date": "2025.06.23",
                "years_on_chart": 2,
            },
        ]
        self.compute.return_value = fresh_results
        with self.csv_path.open("w", newline="", encoding="utf-8") as state:
            writer = csv.writer(state)
            writer.writerow(("rank", "title", "artist", "url", "peak", "title_cleaned"))
            writer.writerow(("1", "울보 (Crybaby)", "Cube Entertainment", fresh_results[0]["url"], "1", "true"))
            writer.writerow(("2", "Golden", "Sony Pictures Animation", fresh_results[1]["url"], "2", "true"))
            writer.writerow(("3", "Soda Pop", "Saja Boys", fresh_results[2]["url"], "3", "true"))

        self.gemini.reset_mock(side_effect=True)
        self.gemini.return_value = json.dumps([
            {"title": "울보 (Crybaby)", "artist": "신지훈 (Shin Ji Hoon)"},
            {"title": "Golden", "artist": "HUNTR/X"},
        ])

        rows, _ = self.run_chart()

        self.gemini.assert_called_once()
        entries_text = self.gemini.call_args.args[0].split("\n\n", 1)[1]
        self.assertIn("신지훈 (Shin Ji Hoon) - 울보 (Crybaby) Official MV", entries_text)
        self.assertIn('"Golden" Official Lyric Video | KPop Demon Hunters | Sony Animation', entries_text)
        self.assertNotIn("Soda Pop", entries_text)
        self.assertEqual(
            rows,
            [
                ("Crybaby (울보)", "Shin Ji Hoon (신지훈)", "true"),
                ("Golden", "HUNTR/X", "true"),
                ("Soda Pop", "Saja Boys", "true"),
            ],
        )

    def _source_channel_results(self):
        return [
            {**self.results[0], "url": "https://www.youtube.com/watch?v=UOxkGD8qRB4",
             "title": "K/DA - POP/STARS (ft Madison Beer, (G)I-DLE, Jaira Burns) | Music Video",
             "uploader": "League of Legends", "views": 300},
            {**self.results[0], "url": "https://www.youtube.com/watch?v=IsXB5eRMRno",
             "title": "HENRY 헨리 'TRAP (Feat. Kyuhyun & Taemin)' MV", "uploader": "SMTOWN", "views": 200},
            {**self.results[0], "url": "https://www.youtube.com/watch?v=zu0O4MgfeVg",
             "title": "SS501 - U R Man M/V", "uploader": "DSPmedia", "views": 100},
        ]

    def test_cleanup_that_keeps_a_source_channel_as_artist_stops_before_render(self):
        self.compute.return_value = self._source_channel_results()
        self.gemini.side_effect = None
        self.gemini.return_value = json.dumps([
            {"title": "POP/STARS (ft. Madison Beer, (G)I-DLE, Jaira Burns)", "artist": "League of Legends"},
            {"title": "TRAP (feat. Kyuhyun, Taemin)", "artist": "Henry"},
            {"title": "U R Man", "artist": "SS501"},
        ])

        message = self.run_chart_rejected(1)

        self.assertIn("song 1: League of Legends - K/DA - POP/STARS", message)
        self.assertIn("not the performer", message)

    def test_cached_clean_title_with_a_bare_mv_tag_is_recleaned_and_stops_before_render(self):
        title = "SG WANNA BE (SG워너비) - 라라라 (Ver.2) MV"
        self.compute.return_value = [
            {**self.results[0], "url": "https://www.youtube.com/watch?v=hPoRgIzXm5o", "title": title,
             "uploader": "SG WANNA BE"},
            self.results[1],
        ]
        with self.csv_path.open("w", newline="", encoding="utf-8") as state:
            writer = csv.writer(state)
            writer.writerow(("rank", "title", "artist", "url", "peak", "title_cleaned"))
            writer.writerow(("1", title, "SG WANNA BE", self.compute.return_value[0]["url"], "1", "true"))
            writer.writerow(("2", "Shadows", "WENDY", self.results[1]["url"], "2", "true"))
        self.gemini.side_effect = None
        self.gemini.return_value = json.dumps([{"title": title, "artist": "SG WANNA BE"}])

        message = self.run_chart_rejected(1)

        self.gemini.assert_called_once()
        self.assertIn(f"title: {title} | artist: SG WANNA BE", self.gemini.call_args.args[0])
        self.assertIn(f"song 1: SG WANNA BE - {title}", message)
        self.assertIn("raw video tags in the title", message)
        self.assertNotIn("WENDY", message)

    def test_saved_performer_credits_render_without_cleanup_calls(self):
        self.compute.return_value = self._source_channel_results()
        with self.csv_path.open("w", newline="", encoding="utf-8") as state:
            writer = csv.writer(state)
            writer.writerow(("rank", "title", "artist", "url", "peak", "title_cleaned"))
            writer.writerow(("1", "POP/STARS (ft. Madison Beer, (G)I-DLE, Jaira Burns)", "K/DA",
                             "https://www.youtube.com/watch?v=UOxkGD8qRB4", "1", "true"))
            writer.writerow(("2", "TRAP (feat. Kyuhyun, Taemin)", "Henry",
                             "https://www.youtube.com/watch?v=IsXB5eRMRno", "2", "true"))
            writer.writerow(("3", "U R Man", "SS501", "https://www.youtube.com/watch?v=zu0O4MgfeVg", "3", "true"))
        self.available.return_value = False

        rows, _ = self.run_chart()

        self.gemini.assert_not_called()
        self.assertEqual(rows, [
            ("POP/STARS (ft. Madison Beer, (G)I-DLE, Jaira Burns)", "K/DA", "true"),
            ("TRAP (feat. Kyuhyun, Taemin)", "Henry", "true"),
            ("U R Man", "SS501", "true"),
        ])

    def test_cached_bilingual_rows_normalize_without_gemini_calls(self):
        with self.csv_path.open("w", newline="", encoding="utf-8") as state:
            writer = csv.writer(state)
            writer.writerow(("rank", "title", "artist", "url", "peak", "title_cleaned"))
            writer.writerow(("1", "널 (Neol)", "이소라 (Lee So-ra)", self.results[0]["url"], "1", "true"))
            writer.writerow(("2", "At Last, Love(비로소 사랑)", "J_ust(그_냥)", self.results[1]["url"], "2", "true"))

        rows, _ = self.run_chart()

        self.gemini.assert_not_called()
        self.assertEqual(
            rows,
            [
                ("Neol (널)", "Lee So-ra (이소라)", "true"),
                ("At Last, Love (비로소 사랑)", "J_ust (그_냥)", "true"),
            ],
        )

    def test_cached_names_with_inner_parentheses_display_unchanged(self):
        with self.csv_path.open("w", newline="", encoding="utf-8") as state:
            writer = csv.writer(state)
            writer.writerow(("rank", "title", "artist", "url", "peak", "title_cleaned"))
            writer.writerow(("1", "Electric Shock", "f(x)", self.results[0]["url"], "1", "true"))
            writer.writerow(("2", "FRI(END)S", "ALL(H)OURS", self.results[1]["url"], "2", "true"))

        rows, _ = self.run_chart()
        offline = pipeline._load_offline(self.csv_path, limit=None, label="songs")

        self.gemini.assert_not_called()
        expected = [("Electric Shock", "f(x)"), ("FRI(END)S", "ALL(H)OURS")]
        self.assertEqual([row[:2] for row in rows], expected)
        self.assertEqual([(s["title"], s["artist"]) for s in offline], expected)

    def test_cached_mid_string_title_tags_normalize_without_gemini_calls(self):
        with self.csv_path.open("w", newline="", encoding="utf-8") as state:
            writer = csv.writer(state)
            writer.writerow(("rank", "title", "artist", "url", "peak", "title_cleaned"))
            writer.writerow(("1", "흰눈 (2027) (White Snow)", "이소라 (Lee So-ra)", self.results[0]["url"], "1", "true"))
            writer.writerow((
                "2",
                "Boy With Luv (feat. Halsey) (작은 것들을 위한 시)",
                "BTS (방탄소년단)",
                self.results[1]["url"],
                "2",
                "true",
            ))

        rows, _ = self.run_chart()

        self.gemini.assert_not_called()
        self.assertEqual(
            rows,
            [
                ("White Snow (흰눈) (2027)", "Lee So-ra (이소라)", "true"),
                ("Boy With Luv (작은 것들을 위한 시) (feat. Halsey)", "BTS", "true"),
            ],
        )

    def test_cached_leading_and_bracket_title_tags_normalize_and_queue_missing_latin(self):
        with self.csv_path.open("w", newline="", encoding="utf-8") as state:
            writer = csv.writer(state)
            writer.writerow(("rank", "title", "artist", "url", "peak", "title_cleaned"))
            writer.writerow(("1", "[2027] 흰눈 (White Snow)", "이소라 (Lee So-ra)", self.results[0]["url"], "1", "true"))
            writer.writerow(("2", "(2027) 흰눈 (White Snow)", "BTS (방탄소년단)", self.results[1]["url"], "2", "true"))

        rows, _ = self.run_chart()

        self.gemini.assert_not_called()
        self.assertEqual(
            rows,
            [
                ("White Snow (흰눈) [2027]", "Lee So-ra (이소라)", "true"),
                ("White Snow (흰눈) (2027)", "BTS", "true"),
            ],
        )

        with self.csv_path.open("w", newline="", encoding="utf-8") as state:
            writer = csv.writer(state)
            writer.writerow(("rank", "title", "artist", "url", "peak", "title_cleaned"))
            writer.writerow(("1", "흰눈 [feat. Halsey]", "Artist", self.results[0]["url"], "1", "true"))
            writer.writerow(("2", "[2027] 흰눈", "Artist", self.results[1]["url"], "2", "true"))

        self.gemini.reset_mock(side_effect=True)
        self.gemini.return_value = json.dumps([
            {"title": "White Snow (흰눈) [feat. Halsey]", "artist": "Artist"},
            {"title": "White Snow (흰눈) [2027]", "artist": "Artist"},
        ])

        rows, _ = self.run_chart()

        self.gemini.assert_called_once()
        entries_text = self.gemini.call_args.args[0].split("\n\n", 1)[1]
        self.assertIn("title: 흰눈 [feat. Halsey] | artist: Artist", entries_text)
        self.assertIn("title: 흰눈 [2027] | artist: Artist", entries_text)
        self.assertEqual(
            rows,
            [
                ("White Snow (흰눈) [feat. Halsey]", "Artist", "true"),
                ("White Snow (흰눈) [2027]", "Artist", "true"),
            ],
        )

    def test_cached_reuse_survives_non_utf8_channel_yaml_files(self):
        self.addCleanup(title_cleaner._load_known_groups.cache_clear)
        with tempfile.TemporaryDirectory() as tmp:
            channels_dir = Path(tmp)
            (channels_dir / "kpop_aliases.yaml").write_bytes("- artist: BadEncoding\n".encode("utf-16"))
            (channels_dir / "kpop_manual.yaml").write_bytes(
                "- channel_id: UC_bad\n  display_name: BadManual\n".encode("utf-16")
            )
            with self.csv_path.open("w", newline="", encoding="utf-8") as state:
                writer = csv.writer(state)
                writer.writerow(("rank", "title", "artist", "url", "peak", "title_cleaned"))
                writer.writerow(("1", "널 (Neol)", "방탄소년단 (BTS)", self.results[0]["url"], "1", "true"))
                writer.writerow(("2", "Shadows", "WENDY", self.results[1]["url"], "2", "true"))

            with mock.patch.object(config, "CHANNELS_DIR", channels_dir):
                title_cleaner._load_known_groups.cache_clear()
                rows, _ = self.run_chart()

        self.gemini.assert_not_called()
        self.assertEqual(
            rows,
            [
                ("Neol (널)", "BTS", "true"),
                ("Shadows", "WENDY", "true"),
            ],
        )

    def test_cached_member_with_group_tag_is_sent_for_cleanup(self):
        with self.csv_path.open("w", newline="", encoding="utf-8") as state:
            writer = csv.writer(state)
            writer.writerow(("rank", "title", "artist", "url", "peak", "title_cleaned"))
            writer.writerow(("1", "Like You", "서다현 (tripleS)", self.results[0]["url"], "1", "true"))
            writer.writerow(("2", "Shadows", "WENDY", self.results[1]["url"], "2", "true"))

        self.gemini.reset_mock(side_effect=True)
        self.gemini.return_value = json.dumps([{"title": "Like You", "artist": "Seo Dahyun (서다현) (tripleS)"}])

        rows, _ = self.run_chart()

        self.gemini.assert_called_once()
        entries_text = self.gemini.call_args.args[0].split("\n\n", 1)[1]
        self.assertIn("title: Like You | artist: 서다현 (tripleS)", entries_text)
        self.assertNotIn("Shadows", entries_text)
        self.assertEqual(
            rows,
            [
                ("Like You", "Seo Dahyun (서다현) (tripleS)", "true"),
                ("Shadows", "WENDY", "true"),
            ],
        )

    def test_load_offline_normalizes_clean_rows_and_leaves_uncleaned_or_dirty_rows(self):
        with self.csv_path.open("w", newline="", encoding="utf-8") as state:
            writer = csv.writer(state)
            writer.writerow(("rank", "title", "artist", "url", "peak", "last_views", "release_date", "title_cleaned"))
            writer.writerow(("1", "널 (Neol)", "이소라 (Lee So-ra)", "https://www.youtube.com/watch?v=1", "1", "100", "2024.01.01", "true"))
            writer.writerow(("2", "At Last, Love(비로소 사랑)", "J_ust(그_냥)", "https://www.youtube.com/watch?v=2", "2", "90", "2024.01.01", "true"))
            writer.writerow(("3", "널 (Neol)", "이소라 (Lee So-ra)", "https://www.youtube.com/watch?v=3", "3", "80", "2024.01.01", "false"))
            writer.writerow(("4", "피 땀 눈물 (Blood Sweat & Tears) Official MV", "HYBE LABELS", "https://www.youtube.com/watch?v=4", "4", "70", "2024.01.01", "true"))
            writer.writerow(("5", "흰눈 (2027) (White Snow)", "이소라 (Lee So-ra)", "https://www.youtube.com/watch?v=5", "5", "60", "2024.01.01", "true"))
            writer.writerow(("6", "Boy With Luv (feat. Halsey) (작은 것들을 위한 시)", "BTS (방탄소년단)", "https://www.youtube.com/watch?v=6", "6", "50", "2024.01.01", "true"))
            writer.writerow(("7", "[2027] 흰눈 (White Snow)", "이소라 (Lee So-ra)", "https://www.youtube.com/watch?v=7", "7", "40", "2024.01.01", "true"))
            writer.writerow(("8", "(2027) 흰눈 (White Snow)", "BTS (방탄소년단)", "https://www.youtube.com/watch?v=8", "8", "30", "2024.01.01", "true"))

        songs = pipeline._load_offline(self.csv_path, limit=None, label="songs")

        self.assertEqual(
            [(s["title"], s["artist"]) for s in songs],
            [
                ("Neol (널)", "Lee So-ra (이소라)"),
                ("At Last, Love (비로소 사랑)", "J_ust (그_냥)"),
                ("널 (Neol)", "이소라 (Lee So-ra)"),
                ("피 땀 눈물 (Blood Sweat & Tears) Official MV", "HYBE LABELS"),
                ("White Snow (흰눈) (2027)", "Lee So-ra (이소라)"),
                ("Boy With Luv (작은 것들을 위한 시) (feat. Halsey)", "BTS"),
                ("White Snow (흰눈) [2027]", "Lee So-ra (이소라)"),
                ("White Snow (흰눈) (2027)", "BTS"),
            ],
        )


class SharedTitlePrecedenceTest(unittest.TestCase):
    IDS = ("AAAAAAAAAA1", "BBBBBBBBBB2", "CCCCCCCCCC3")

    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.charts_dir = root / "charts"
        self.charts_dir.mkdir()
        charts_file = root / "charts.yaml"
        charts_file.write_text(
            "- name: aaa_old\n- name: zzz_reviewed\n  reviewed_titles: true\n", encoding="utf-8",
        )
        self.enterContext(mock.patch.object(config, "CHARTS_DIR", self.charts_dir))
        self.enterContext(mock.patch.object(charts, "CHARTS_FILE", charts_file))

    def write_chart(self, name, rows):
        with (self.charts_dir / f"{name}.csv").open("w", newline="", encoding="utf-8") as state:
            writer = csv.writer(state)
            writer.writerow(("rank", "title", "artist", "url", "title_cleaned"))
            for rank, (video_id, title, artist) in enumerate(rows, start=1):
                writer.writerow((rank, title, artist, f"https://www.youtube.com/watch?v={video_id}", "true"))

    def resolve(self, pending_titles=None):
        songs = [
            {"url": f"https://www.youtube.com/watch?v={video_id}", "title": "[MV] raw", "artist": "1theK"}
            for video_id in self.IDS
        ]
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            pending = pipeline._songs_needing_title_cleanup(
                songs, str(self.charts_dir / "new_chart.csv"), pending_titles or {}, include_act_rows=False,
            )
        title_cleaner.normalize_chart_artists(songs, only_cleaned=True)
        return [(s["artist"], s["title"]) for s in songs], pending, output.getvalue()

    def test_reviewed_chart_wins_over_a_chart_that_sorts_first(self):
        self.write_chart("aaa_old", [
            (self.IDS[0], "It’s Me", "ILLIT"), (self.IDS[1], "REDRED", "Cortis"), (self.IDS[2], "Same", "Act"),
        ])
        self.write_chart("zzz_reviewed-2026", [
            (self.IDS[0], "It's Me", "ILLIT"), (self.IDS[1], "REDRED", "CORTIS"), (self.IDS[2], "Same", "Act"),
        ])

        songs, pending, log = self.resolve()

        self.assertEqual(pending, [])
        self.assertEqual(songs, [("ILLIT", "It's Me"), ("CORTIS", "REDRED"), ("Act", "Same")])
        conflicts = [line.strip() for line in log.splitlines() if "Title conflict" in line]
        self.assertEqual(conflicts, [
            f"Title conflict for {self.IDS[0]}: zzz_reviewed-2026.csv: \"ILLIT - It's Me\" | "
            f"aaa_old.csv: 'ILLIT - It’s Me'; using \"ILLIT - It's Me\"",
            f"Title conflict for {self.IDS[1]}: zzz_reviewed-2026.csv: 'CORTIS - REDRED' | "
            f"aaa_old.csv: 'Cortis - REDRED'; using 'CORTIS - REDRED'",
        ])

    def test_matching_charts_reuse_the_title_without_a_conflict_line(self):
        rows = [(self.IDS[0], "It's Me", "ILLIT"), (self.IDS[1], "REDRED", "CORTIS")]
        self.write_chart("aaa_old", rows)
        self.write_chart("bbb_other", rows)

        songs, pending, log = self.resolve()

        self.assertEqual(songs[:2], [("ILLIT", "It's Me"), ("CORTIS", "REDRED")])
        self.assertEqual([s["url"][-11:] for s in pending], [self.IDS[2]])
        self.assertNotIn("Title conflict", log)

    def test_unreviewed_charts_keep_file_name_order(self):
        self.write_chart("bbb_other", [(self.IDS[0], "Second", "Act")])
        self.write_chart("aaa_old", [(self.IDS[0], "First", "Act")])

        songs, _, log = self.resolve()

        self.assertEqual(songs[0], ("Act", "First"))
        self.assertIn(f"Title conflict for {self.IDS[0]}: aaa_old.csv: 'Act - First' | bbb_other.csv: 'Act - Second'", log)

    def test_reviewed_chart_beats_pending_titles_and_pending_titles_beat_other_charts(self):
        self.write_chart("aaa_old", [(self.IDS[0], "Old", "Act"), (self.IDS[1], "Old", "Act")])
        self.write_chart("zzz_reviewed", [(self.IDS[0], "Reviewed", "Act")])
        pending_titles = {
            f"https://www.youtube.com/watch?v={video_id}": {"title": "Pending", "artist": "Act", "title_cleaned": "true"}
            for video_id in self.IDS[:2]
        }

        songs, _, _ = self.resolve(pending_titles)

        self.assertEqual(songs[:2], [("Act", "Reviewed"), ("Act", "Pending")])

    def test_marathon_chart_titles_are_marked_reviewed(self):
        with mock.patch.object(charts, "CHARTS_FILE", config.CHARTS_FILE):
            self.assertIn("kpop_top10_by_year_2006_2026", charts.reviewed_title_charts())

    def test_reviewed_titles_must_be_a_boolean(self):
        charts.CHARTS_FILE.write_text("- name: bad\n  genre: kpop\n  metric: cumulative\n  reviewed_titles: 'yes'\n",
                                      encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "reviewed_titles must be a boolean"):
            charts.load_definition("bad")
