"""Rank-change movement formatting, order preservation, and badge assignment in chart_state."""

import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path

from . import context  # noqa: F401  puts src/ on sys.path

from render.chart_state import determine_badges, pre_fetch_all, save_run_state


def _song(url, views, last_rank="", last_views="", title="Song", artist="Artist"):
    return {
        "url": url,
        "title": title,
        "artist": artist,
        "rank": "",
        "peak": "",
        "start": "00:01:00",
        "end": "00:01:15",
        "last_views": last_views,
        "last_rank": last_rank,
        "views_baseline": "",
        "views_baseline_at": "",
        "_meta": {
            "views": views,
            "release_date": "2024.01.01",
            "years_on_chart": 2,
            "months_on_chart": 18,
            "release_year": 2024,
        },
    }


def _rank(songs):
    with contextlib.redirect_stdout(io.StringIO()):
        ranked = pre_fetch_all(songs, lambda urls: {})
    return determine_badges(ranked)


class RankChangeMovementTest(unittest.TestCase):
    def test_up_down_same_new_and_re_entry(self):
        songs = [
            _song("u_up",      500, last_rank="4", last_views="490"),
            _song("u_same",    400, last_rank="2", last_views="390"),
            _song("u_new",     300, last_rank="",  last_views=""),
            _song("u_reentry", 200, last_rank="",  last_views="195"),
            _song("u_down",    100, last_rank="2", last_views="95"),
        ]
        by_url = {s["url"]: s for s in _rank(songs)}

        self.assertEqual(by_url["u_up"]["rank"], "1")
        self.assertEqual(by_url["u_up"]["_rank_change"], "↑3")

        self.assertEqual(by_url["u_same"]["rank"], "2")
        self.assertEqual(by_url["u_same"]["_rank_change"], "\u2014")

        self.assertEqual(by_url["u_new"]["rank"], "3")
        self.assertEqual(by_url["u_new"]["_rank_change"], "")
        self.assertEqual(by_url["u_new"]["_entry_type"], "new_entry")

        self.assertEqual(by_url["u_reentry"]["rank"], "4")
        self.assertEqual(by_url["u_reentry"]["_rank_change"], "")
        self.assertEqual(by_url["u_reentry"]["_entry_type"], "re_entry")

        self.assertEqual(by_url["u_down"]["rank"], "5")
        self.assertEqual(by_url["u_down"]["_rank_change"], "↓3")

    def test_two_digit_up_and_down_amounts(self):
        songs = [
            _song("u_climb", 2000, last_rank="14", last_views="1900"),
            *[
                _song(f"u_mid_{i}", 1900 - i * 50, last_rank=str(i + 2), last_views="100")
                for i in range(11)
            ],
            _song("u_drop", 100, last_rank="1", last_views="99"),
        ]
        by_url = {s["url"]: s for s in _rank(songs)}

        self.assertEqual(by_url["u_climb"]["rank"], "1")
        self.assertEqual(by_url["u_climb"]["_rank_change"], "↑13")

        self.assertEqual(by_url["u_drop"]["rank"], "13")
        self.assertEqual(by_url["u_drop"]["_rank_change"], "↓12")


class PreserveOrderAndUnrankedTest(unittest.TestCase):
    def test_preserve_order_keeps_input_order_over_views(self):
        songs = [
            _song("u_newer", 50_000, last_rank="2", last_views="40000", title="Newer"),
            _song("u_older", 1_000_000, last_rank="1", last_views="990000", title="Older"),
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            result = pre_fetch_all(songs, lambda urls: {}, preserve_order=True)

        self.assertEqual([s["title"] for s in result], ["Newer", "Older"])
        self.assertEqual([s["rank"] for s in result], ["1", "2"])
        self.assertEqual(result[0]["_rank_change"], "↑1")
        self.assertEqual(result[1]["_rank_change"], "↓1")

    def test_default_pre_fetch_all_still_sorts_by_views(self):
        songs = [
            _song("u_low", 50_000, title="Low"),
            _song("u_high", 1_000_000, title="High"),
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            result = pre_fetch_all(songs, lambda urls: {})

        self.assertEqual([s["title"] for s in result], ["High", "Low"])
        self.assertEqual([s["rank"] for s in result], ["1", "2"])

    def test_unranked_pre_fetch_clears_movement_peak_and_entry_type(self):
        song = _song("u_1", 50_000, last_rank="3", last_views="40000", title="New")
        song["peak"] = "1"
        with contextlib.redirect_stdout(io.StringIO()):
            result = pre_fetch_all([song], lambda urls: {}, preserve_order=True, ranked=False)

        self.assertEqual(result[0]["rank"], "1")
        self.assertEqual(result[0]["_rank_change"], "")
        self.assertEqual(result[0]["_entry_type"], "")
        self.assertEqual(result[0]["peak"], "")

    def test_save_run_state_unranked_clears_last_rank_and_peak(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "unranked.csv"
            songs = [
                _song("u_newer", 50_000, title="Newer"),
                _song("u_older", 1_000_000, title="Older"),
            ]
            with contextlib.redirect_stdout(io.StringIO()):
                ordered = pre_fetch_all(songs, lambda urls: {}, preserve_order=True, ranked=False)
            save_run_state(ordered, csv_path, ranked=False)

            with open(csv_path, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))

            self.assertEqual([r["title"] for r in rows], ["Newer", "Older"])
            self.assertEqual([r["rank"] for r in rows], ["1", "2"])
            self.assertEqual([r["last_rank"] for r in rows], ["", ""])
            self.assertEqual([r["peak"] for r in rows], ["", ""])
            self.assertEqual([r["last_views"] for r in rows], ["50000", "1000000"])

    def test_save_run_state_clears_rank_on_offchart_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "chart.csv"
            first = [_song("u_dropped", 500, title="Dropped"), _song("u_kept", 400, title="Kept")]
            with contextlib.redirect_stdout(io.StringIO()):
                first = determine_badges(pre_fetch_all(first, lambda urls: {}, preserve_order=True))
            save_run_state(first, csv_path)

            second = [_song("u_kept", 450, title="Kept")]
            with contextlib.redirect_stdout(io.StringIO()):
                second = determine_badges(pre_fetch_all(second, lambda urls: {}, preserve_order=True))
            save_run_state(second, csv_path)

            with open(csv_path, newline="", encoding="utf-8") as f:
                by_url = {r["url"]: r for r in csv.DictReader(f)}

            self.assertEqual(by_url["u_kept"]["rank"], "1")
            self.assertEqual(by_url["u_kept"]["last_rank"], "1")
            self.assertEqual(by_url["u_dropped"]["rank"], "")
            self.assertEqual(by_url["u_dropped"]["last_rank"], "")
            self.assertEqual(by_url["u_dropped"]["last_views"], "500")


class SaveRunStateClipWindowTest(unittest.TestCase):
    def _read_by_url(self, csv_path):
        with open(csv_path, newline="", encoding="utf-8") as f:
            return {r["url"]: r for r in csv.DictReader(f)}

    def test_updates_clip_window_on_existing_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "chart.csv"
            initial_repick = _song("u_repick", 500, title="Repick")
            initial_capped = _song("u_capped", 400, title="Capped")
            initial_capped["start"] = "45.00"
            initial_capped["end"] = "65.00"
            with contextlib.redirect_stdout(io.StringIO()):
                first = determine_badges(
                    pre_fetch_all([initial_repick, initial_capped], lambda urls: {}, preserve_order=True)
                )
            save_run_state(first, csv_path)

            updated_repick = _song("u_repick", 550, title="Repick")
            updated_repick["start"] = "74.50"
            updated_repick["end"] = "89.50"
            updated_capped = _song("u_capped", 450, title="Capped")
            updated_capped["start"] = "45.00"
            updated_capped["end"] = "60.00"
            with contextlib.redirect_stdout(io.StringIO()):
                second = determine_badges(
                    pre_fetch_all([updated_repick, updated_capped], lambda urls: {}, preserve_order=True)
                )
            save_run_state(second, csv_path)

            by_url = self._read_by_url(csv_path)
            self.assertEqual(by_url["u_repick"]["start"], "74.50")
            self.assertEqual(by_url["u_repick"]["end"], "89.50")
            self.assertEqual(by_url["u_capped"]["start"], "45.00")
            self.assertEqual(by_url["u_capped"]["end"], "60.00")

    def test_preserves_existing_clip_window_when_omitted_or_blank(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "chart.csv"
            s1 = _song("u_omitted", 500, title="Omitted")
            s1["start"], s1["end"] = "74.50", "89.50"
            s2 = _song("u_blank", 400, title="Blank")
            s2["start"], s2["end"] = "30.00", "45.00"
            s3 = _song("u_partial", 300, title="Partial")
            s3["start"], s3["end"] = "50.00", "65.00"
            with contextlib.redirect_stdout(io.StringIO()):
                first = determine_badges(pre_fetch_all([s1, s2, s3], lambda urls: {}, preserve_order=True))
            save_run_state(first, csv_path)

            u1 = _song("u_omitted", 550, title="Omitted")
            del u1["start"]
            del u1["end"]
            u2 = _song("u_blank", 450, title="Blank")
            u2["start"] = ""
            u2["end"] = "   "
            u3 = _song("u_partial", 350, title="Partial")
            u3["start"] = "80.00"
            u3["end"] = ""
            with contextlib.redirect_stdout(io.StringIO()):
                second = determine_badges(pre_fetch_all([u1, u2, u3], lambda urls: {}, preserve_order=True))
            save_run_state(second, csv_path)

            by_url = self._read_by_url(csv_path)
            self.assertEqual(by_url["u_omitted"]["start"], "74.50")
            self.assertEqual(by_url["u_omitted"]["end"], "89.50")
            self.assertEqual(by_url["u_blank"]["start"], "30.00")
            self.assertEqual(by_url["u_blank"]["end"], "45.00")
            self.assertEqual(by_url["u_partial"]["start"], "50.00")
            self.assertEqual(by_url["u_partial"]["end"], "65.00")

    def test_new_row_uses_default_clip_window_when_omitted_or_blank(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "chart.csv"
            s1 = _song("u_new_omitted", 500, title="NewOmitted")
            del s1["start"]
            del s1["end"]
            s2 = _song("u_new_blank", 400, title="NewBlank")
            s2["start"] = ""
            s2["end"] = "   "
            with contextlib.redirect_stdout(io.StringIO()):
                ranked = determine_badges(pre_fetch_all([s1, s2], lambda urls: {}, preserve_order=True))
            save_run_state(ranked, csv_path)

            by_url = self._read_by_url(csv_path)
            self.assertEqual(by_url["u_new_omitted"]["start"], "00:01:00")
            self.assertEqual(by_url["u_new_omitted"]["end"], "00:01:15")
            self.assertEqual(by_url["u_new_blank"]["start"], "00:01:00")
            self.assertEqual(by_url["u_new_blank"]["end"], "00:01:15")

    def test_adds_missing_start_and_end_headers_to_existing_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "minimal.csv"
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["title", "artist", "url"])
                writer.writeheader()
                writer.writerow({"title": "Active", "artist": "Artist A", "url": "u_active"})
                writer.writerow({"title": "Omitted", "artist": "Artist B", "url": "u_omitted"})
                writer.writerow({"title": "Offchart", "artist": "Artist C", "url": "u_off"})

            active = _song("u_active", 500, title="Active", artist="Artist A")
            active["start"] = "74.50"
            active["end"] = "89.50"
            omitted = _song("u_omitted", 400, title="Omitted", artist="Artist B")
            del omitted["start"]
            del omitted["end"]
            with contextlib.redirect_stdout(io.StringIO()):
                ranked = determine_badges(
                    pre_fetch_all([active, omitted], lambda urls: {}, preserve_order=True)
                )
            save_run_state(ranked, csv_path)

            with open(csv_path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                fieldnames = reader.fieldnames
                by_url = {r["url"]: r for r in reader}

            self.assertIn("start", fieldnames)
            self.assertIn("end", fieldnames)
            self.assertEqual(by_url["u_active"]["start"], "74.50")
            self.assertEqual(by_url["u_active"]["end"], "89.50")
            self.assertEqual(by_url["u_omitted"]["start"], "")
            self.assertEqual(by_url["u_omitted"]["end"], "")
            self.assertEqual(by_url["u_off"]["start"], "")
            self.assertEqual(by_url["u_off"]["end"], "")

    def test_adds_single_missing_clip_header_to_existing_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "partial_headers.csv"
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["title", "artist", "url", "start"])
                writer.writeheader()
                writer.writerow({
                    "title": "Updated", "artist": "Artist A", "url": "u_upd", "start": "00:01:00",
                })
                writer.writerow({
                    "title": "Kept", "artist": "Artist B", "url": "u_kept", "start": "32.00",
                })

            upd = _song("u_upd", 500, title="Updated", artist="Artist A")
            upd["start"] = "60.00"
            upd["end"] = "75.00"
            kept = _song("u_kept", 400, title="Kept", artist="Artist B")
            del kept["start"]
            del kept["end"]
            with contextlib.redirect_stdout(io.StringIO()):
                ranked = determine_badges(
                    pre_fetch_all([upd, kept], lambda urls: {}, preserve_order=True)
                )
            save_run_state(ranked, csv_path)

            with open(csv_path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                fieldnames = reader.fieldnames
                by_url = {r["url"]: r for r in reader}

            self.assertIn("start", fieldnames)
            self.assertIn("end", fieldnames)
            self.assertEqual(by_url["u_upd"]["start"], "60.00")
            self.assertEqual(by_url["u_upd"]["end"], "75.00")
            self.assertEqual(by_url["u_kept"]["start"], "32.00")
            self.assertEqual(by_url["u_kept"]["end"], "")


if __name__ == "__main__":
    unittest.main()
