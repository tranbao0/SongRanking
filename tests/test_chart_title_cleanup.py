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
                "months_on_chart": 24,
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
        self.enterContext(mock.patch.object(pipeline, "detect_hw_encoder", return_value=None))
        self.enterContext(mock.patch.object(pipeline, "cached_clip", return_value=None))
        self.enterContext(mock.patch.object(pipeline, "pick_clip", return_value=(60.0, 75.0)))
        self.enterContext(mock.patch.object(pipeline, "download_song", return_value="raw.mp4"))
        self.enterContext(mock.patch.object(pipeline, "encode_song", return_value="song.mp4"))
        self.enterContext(mock.patch.object(pipeline, "encode_transition", return_value="transition.mp4"))
        self.enterContext(mock.patch.object(pipeline, "concatenate_clips"))
        self.available = self.enterContext(mock.patch.object(gemini_client, "is_available", return_value=True))
        self.gemini = self.enterContext(mock.patch.object(title_cleaner, "call_gemini", side_effect=self.clean))

    def clean(self, prompt, **kwargs):
        return json.dumps([
            {"title": title, "artist": "Artist"}
            for title in ("First", "Second")
            if f"title: [MV] {title} | artist: 1theK" in prompt
        ])

    def run_chart(self, **kwargs):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            pipeline.run_pipeline(chart_name="test", download_workers=1, encode_workers=1, **kwargs)
        with self.csv_path.open(newline="", encoding="utf-8") as state:
            rows = list(csv.DictReader(state))
        return [(row["title"], row["artist"], row.get("title_cleaned")) for row in rows], output.getvalue()

    def assert_raw_title_warning(self, output, count):
        lines = [line for line in output.splitlines() if "left raw titles" in line]
        self.assertEqual(lines, [f"WARNING - Title cleanup left raw titles for {count} song(s)."],
                         msg=output)

    def test_failed_chunk_is_saved_and_only_that_song_is_retried(self):
        def fail_second(prompt, **kwargs):
            if "title: [MV] Second |" in prompt:
                return "invalid JSON"
            return self.clean(prompt, **kwargs)

        self.gemini.side_effect = fail_second
        with mock.patch.object(title_cleaner, "_CHUNK_SIZE", 1):
            rows, output = self.run_chart()

        with self.subTest(run="first"):
            self.assertEqual(rows, [("First", "Artist", "true"), ("[MV] Second", "1theK", "false")])
        self.gemini.reset_mock(side_effect=True)
        self.gemini.side_effect = self.clean
        rows, _ = self.run_chart()
        self.gemini.assert_called_once()
        prompt = self.gemini.call_args.args[0]
        self.assertIn("title: [MV] Second | artist: 1theK", prompt)
        self.assertNotIn("title: [MV] First |", prompt)
        self.assertEqual(rows, [("First", "Artist", "true"), ("Second", "Artist", "true")])
        self.assert_raw_title_warning(output, 1)

    def test_unavailable_gemini_leaves_all_new_songs_pending_until_next_run(self):
        self.available.return_value = False
        rows, output = self.run_chart()
        self.gemini.assert_not_called()
        with self.subTest(run="first"):
            self.assertEqual(rows, [("[MV] First", "1theK", "false"), ("[MV] Second", "1theK", "false")])
        self.available.return_value = True
        rows, _ = self.run_chart()
        with self.subTest(run="retry"):
            self.gemini.assert_called_once()
            self.assertEqual(rows, [("First", "Artist", "true"), ("Second", "Artist", "true")])
        self.assert_raw_title_warning(output, 2)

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
                self.gemini.return_value = json.dumps([{"title": "널 (Neol)", "artist": "이소라 (Lee Sora)"}])

                rows, _ = self.run_chart()

                self.gemini.assert_called_once()
                prompt = self.gemini.call_args.args[0]
                self.assertIn("title: 널 | artist: 이소라", prompt)
                self.assertNotIn("title: [MV] Second |", prompt)
                self.assertEqual(rows, [("널 (Neol)", "이소라 (Lee Sora)", "true"),
                                        ("Shadows", "WENDY", "true")])

    def test_cached_title_with_tags_survives_failed_cleanup_and_is_retried(self):
        title = "딴소리 (feat. 안신애)"
        artist = "김동률 (Kim Dong Ryul)"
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

                rows, output = self.run_chart()

                if available:
                    self.gemini.assert_called_once()
                    self.assertIn(f"title: {title} | artist: {artist}", self.gemini.call_args.args[0])
                else:
                    self.gemini.assert_not_called()
                self.assertEqual(rows, [(title, artist, "false"), ("Shadows", "WENDY", "true")])
                self.assert_raw_title_warning(output, 1)

    def test_cleanup_without_a_latin_name_warns_and_retries(self):
        self.gemini.side_effect = None
        self.gemini.return_value = json.dumps([
            {"title": "널 (Neol)", "artist": "이소라"},
            {"title": "Shadows", "artist": "WENDY"},
        ])

        rows, output = self.run_chart()
        self.assertEqual(rows, [("널 (Neol)", "이소라", "false"), ("Shadows", "WENDY", "true")])
        self.assert_raw_title_warning(output, 1)

        self.gemini.reset_mock()
        self.gemini.return_value = json.dumps([{"title": "널 (Neol)", "artist": "이소라 (Lee Sora)"}])
        rows, _ = self.run_chart()
        self.gemini.assert_called_once()
        self.assertEqual(rows, [("널 (Neol)", "이소라 (Lee Sora)", "true"), ("Shadows", "WENDY", "true")])
