"""Appending to songs.csv keeps every value under its own header."""

import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from . import context  # noqa: F401  puts src/ on sys.path

from shared import build_csv


class AppendTest(unittest.TestCase):
    def test_append_uses_the_existing_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "songs.csv"
            header = ["rank", "title", "artist", "url", "peak", "start", "end", "title_cleaned"]
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=header)
                writer.writeheader()
                writer.writerow({"rank": "1", "title": "Old", "artist": "A", "url": "u_old", "peak": "1",
                                 "start": "00:00:10", "end": "00:00:25", "title_cleaned": "true"})

            new_row = {"rank": "2", "title": "New", "artist": "B", "url": "u_new", "peak": "2",
                       "start": "00:01:00", "end": "00:01:15", "last_views": ""}
            with (
                mock.patch.object(build_csv, "OUTPUT_FILE", str(csv_path)),
                mock.patch.object(build_csv.sys, "argv", ["build_csv.py", "--append", "u_new"]),
                mock.patch.object(build_csv, "fetch_title_artist", return_value=("New", "B")),
                mock.patch.object(build_csv, "prompt_song_details", return_value=new_row),
                mock.patch.object(build_csv.config, "load_env"),
                mock.patch.object(build_csv.config, "configure_console"),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                build_csv.main()

            with open(csv_path, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[1], {**dict.fromkeys(header, ""), **{k: new_row[k] for k in header if k in new_row}})


if __name__ == "__main__":
    unittest.main()
