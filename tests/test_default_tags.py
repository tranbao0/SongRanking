import contextlib
import csv
import io
import json
import os
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

from . import context  # noqa: F401

import yaml

import run
from shared import config, render_meta, youtube_upload

FIXED = ["kpop", "k-pop", "kpop songs", "most viewed kpop songs"]
ROWS = (
    # rank, title, artist, views
    (1, "How You Like That", "BLACKPINK", 100),
    (2, "ICONIC BY MISTAKE", "LE SSERAFIM x ILLIT x KATSEYE", 900),
    (3, "Girls Never Die", "tripleS", 300),
    (4, "Queencard (퀸카)", "(G)I-DLE", 700),
    (5, "Golden", "HUNTR/X", 500),
    (6, "Love wins all", "IU", 50),
)


def _write_csv(path: Path, rows, *, extra: dict | None = None) -> Path:
    fields = ["rank", "title", "artist", "url", "start", "end", "last_views", *(extra or {})]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for rank, title, artist, views in rows:
            writer.writerow({
                "rank": rank, "title": title, "artist": artist,
                "url": f"https://www.youtube.com/watch?v=vid{rank:08d}",
                "start": "60", "end": "75", "last_views": views,
                **{key: value(rank) for key, value in (extra or {}).items()},
            })
    return path


def _rows(rows) -> list[tuple[int, dict]]:
    return [(rank, {"title": title, "artist": artist, "last_views": str(views)}) for rank, title, artist, views in rows]


class DefaultTagRulesTest(unittest.TestCase):
    def test_phrases_then_acts_then_song_titles(self):
        tags = youtube_upload.build_default_tags({"genre": "kpop", "metric": "cumulative"}, _rows(ROWS))
        self.assertEqual(tags, [
            *FIXED, "most viewed kpop songs of all time",
            "BLACKPINK", "LE SSERAFIM", "tripleS", "(G)I-DLE", "HUNTR/X", "IU",
            "How You Like That", "ICONIC BY MISTAKE", "Girls Never Die", "Queencard", "Golden", "Love wins all",
        ])

    def test_dedupes_case_insensitively_across_phrases_acts_and_titles(self):
        rows = _rows([
            (1, "KPOP", "IVE", 1), (2, "Love Dive", "ive", 1), (3, "LOVE DIVE", "IVE x aespa", 1),
            (4, "Golden", "Golden", 1),
        ])
        tags = youtube_upload.build_default_tags({"genre": "kpop"}, rows)
        self.assertEqual(tags, [*FIXED, "IVE", "Golden", "Love Dive"])
        self.assertEqual(len({tag.casefold() for tag in tags}), len(tags))

    def test_cleans_tag_text(self):
        rows = _rows([
            (1, "Yes, And? #1 <live>", "A\u2014B", 1),
            (2, "Boy With Luv (작은 것들을 위한 시) (feat. Halsey)", "BTS", 1),
            (3, "MIC Drop (Steve Aoki Remix)", "BTS", 1),
            (4, 'Say "Hi" \u2014 Again', "C", 1),
        ])
        tags = youtube_upload.build_default_tags({"genre": "kpop"}, rows)
        self.assertEqual(tags[len(FIXED):], [
            "A B", "BTS", "C", "Yes And? 1 (live)", "Boy With Luv", "MIC Drop (Steve Aoki Remix)", "Say Hi Again",
        ])
        for tag in tags:
            self.assertFalse(set(tag) & set(',#<>"\u2014'), tag)

    def test_budget_uses_the_quoted_comma_accounting_with_long_korean_tracklists(self):
        rows = _rows([
            (rank, f"아주 긴 한국어 노래 제목 번호 {rank} " + "가" * (rank % 40), f"그룹 이름 {rank} " + "나" * (rank % 30), rank)
            for rank in range(1, 201)
        ])
        definition = {"genre": "kpop", "metric": "cumulative", "release_years": [2006, 2026]}
        tags = youtube_upload.build_default_tags(definition, rows, ranked=False)
        total = sum(len(t) + (2 if " " in t else 0) for t in tags) + len(tags) - 1
        self.assertEqual(youtube_upload.tags_char_count(tags), total)
        self.assertLessEqual(total, youtube_upload.MAX_TAGS_CHARS)
        self.assertEqual(youtube_upload.parse_tags(tags), tags)
        self.assertTrue(all(len(t) + 2 <= youtube_upload.MAX_TAG_CHARS for t in tags))
        self.assertEqual(tags[:6], [*FIXED, "kpop songs by year", "kpop songs 2006 to 2026"])
        self.assertTrue(any("그룹" in t for t in tags))

    def test_fills_with_shorter_tags_when_a_long_one_no_longer_fits(self):
        rows = _rows([(1, "x" * 60, "A", 9), (2, "short", "B", 8)])
        with mock.patch.object(youtube_upload, "MAX_TAGS_CHARS", 100):
            tags = youtube_upload.build_default_tags({"genre": "kpop"}, rows)
        self.assertLessEqual(youtube_upload.tags_char_count(tags), 100)
        self.assertEqual(tags, [*FIXED, "A", "B", "short"])

    def test_drops_tags_over_100_chars(self):
        rows = _rows([(1, "y" * 100, "A", 1), (2, "z " * 50, "B", 1), (3, "w " * 49, "C", 1)])
        tags = youtube_upload.build_default_tags({"genre": "kpop"}, rows)
        self.assertIn("y" * 100, tags)
        self.assertNotIn(("z " * 50).strip(), tags)
        self.assertIn(("w " * 49).strip(), tags)

    def test_caps_acts_and_song_titles(self):
        rows = _rows([(rank, f"S{rank}", f"Act{rank}", 0) for rank in range(1, 40)])
        tags = youtube_upload.build_default_tags({"genre": "kpop"}, rows)
        self.assertEqual(sum(t.startswith("Act") for t in tags), youtube_upload.DEFAULT_TAG_ARTISTS)
        self.assertEqual(sum(t.startswith("S") and t[1:].isdigit() for t in tags), youtube_upload.DEFAULT_TAG_SONGS)

    def test_deterministic(self):
        definition = {"genre": "kpop", "metric": "newest"}
        first = youtube_upload.build_default_tags(definition, _rows(ROWS), ranked=False)
        self.assertEqual(first, youtube_upload.build_default_tags(definition, list(reversed(_rows(ROWS))), ranked=False))

    def test_new_release_and_unranked_charts_order_by_views(self):
        tags = youtube_upload.build_default_tags({"genre": "kpop", "metric": "newest"}, _rows(ROWS))
        acts = tags[tags.index("new kpop songs") + 1:][:3]
        self.assertEqual(acts, ["LE SSERAFIM", "(G)I-DLE", "HUNTR/X"])

    def test_no_chart_still_gets_genre_phrases(self):
        self.assertEqual(youtube_upload.build_default_tags(None, []), FIXED)
        self.assertEqual(youtube_upload.build_default_tags(None, [], vertical=True), [*FIXED, "K-Pop Shorts", "Shorts"])


class ChartFamilyTagsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.definitions = {
            entry["name"]: entry for entry in yaml.safe_load(config.CHARTS_FILE.read_text(encoding="utf-8"))
        }

    def tearDown(self):
        self.tmp.cleanup()

    def _body(self, chart_name, *, title="Test Chart", tags=None, csv_name=None, target_date=date(2026, 12, 6)):
        definition = self.definitions[chart_name]
        csv_path = self.root / (csv_name or f"{chart_name}.csv")
        video = None
        if definition.get("release_years"):
            _write_csv(csv_path, ROWS, extra={"chart_year": lambda rank: 2006 + rank, "year_rank": lambda rank: 1})
            video = self.root / "final_compilation.mp4"
            render_meta.write_sidecar(self.root, {"song_starts": {str(r): 15.0 * i for i, (r, *_) in enumerate(ROWS)}})
        else:
            _write_csv(csv_path, ROWS)
        body, _ = youtube_upload.build_video_body(
            title=title, tags=tags, tracklist_csv=csv_path, chart_name=chart_name,
            target_date=target_date, allow_incomplete_date=True, video_path=video,
        )
        return body["snippet"]["tags"]

    def test_chart_phrases_per_family(self):
        cases = {
            "kpop_alltime": ["most viewed kpop songs of all time"],
            "jpop_alltime": ["most viewed jpop songs of all time"],
            "kpop_weekly_gainers": ["trending kpop songs"],
            "kpop_top_year": ["top kpop songs 2026"],
            "kpop_2026_top10_short": ["kpop songs 2026", "K-Pop Shorts", "Shorts"],
            "kpop_girl_group_songs_of_year": ["kpop girl groups", "kpop girl group songs", "kpop girl group songs 2026"],
            "kpop_girl_group_acts_of_year": ["kpop girl groups", "kpop girl groups 2026"],
            "kpop_girl_group_top_song_each_15": [
                "kpop girl groups", "kpop girl group songs", "most viewed kpop girl group songs of all time",
            ],
            "kpop_4th_gen_girl_group_top10": [
                "kpop girl groups", "kpop girl group songs", "kpop 4th gen", "4th gen girl groups",
                "most viewed kpop girl group songs of all time",
            ],
            "kpop_4th_gen_boy_group_acts_top20": [
                "kpop boy groups", "kpop 4th gen", "4th gen boy groups", "most popular kpop boy groups",
            ],
            "kpop_top10_by_year_2006_2026": ["kpop songs by year", "kpop songs 2006 to 2026"],
            "kpop_newest": ["new kpop releases", "new kpop songs", "new kpop songs 2026"],
            "kpop_new_week": ["new kpop releases", "new kpop songs", "new kpop songs 2026"],
            "kpop_released_today": ["new kpop releases", "new kpop songs", "new kpop songs 2026"],
        }
        for chart_name, specific in cases.items():
            with self.subTest(chart_name=chart_name):
                tags = self._body(chart_name)
                genre = "jpop" if chart_name.startswith("jpop") else "kpop"
                fixed = [phrase.replace("kpop", genre).replace("k-pop", f"{genre[0]}-pop") for phrase in FIXED]
                self.assertEqual(tags[:len(fixed) + len(specific)], [*fixed, *specific])
                self.assertNotIn("\u2014", "".join(tags))
                self.assertLessEqual(youtube_upload.tags_char_count(tags), youtube_upload.MAX_TAGS_CHARS)

    def test_every_chart_gets_tags_within_budget(self):
        for chart_name, definition in self.definitions.items():
            with self.subTest(chart_name=chart_name):
                tags = self._body(chart_name)
                self.assertGreater(len(tags), len(FIXED))
                self.assertIn("Golden", tags)
                self.assertLessEqual(youtube_upload.tags_char_count(tags), youtube_upload.MAX_TAGS_CHARS)
                vertical = str(definition.get("style") or "").startswith("style_shorts")
                self.assertEqual("Shorts" in tags, vertical)

    def test_chart_style_sets_shorts_tags_without_a_tracklist(self):
        vertical_charts = {
            name for name, definition in self.definitions.items()
            if str(definition.get("style") or "").startswith("style_shorts")
        }
        self.assertLessEqual({
            "kpop_released_today", "kpop_2026_top10_short", "kpop_4th_gen_girl_group_top10",
            "kpop_4th_gen_girl_group_top_song_each", "kpop_4th_gen_boy_group_top10",
            "kpop_4th_gen_boy_group_top_song_each",
        }, vertical_charts)
        for chart_name in self.definitions:
            with self.subTest(chart_name=chart_name):
                body, _ = youtube_upload.build_video_body(
                    title="Top 10 Most Viewed K-Pop Songs of 2026", chart_name=chart_name,
                    target_date=date(2026, 12, 6), allow_incomplete_date=True,
                )
                tags = body["snippet"]["tags"]
                self.assertEqual("K-Pop Shorts" in tags, chart_name in vertical_charts)
                self.assertEqual("Shorts" in tags, chart_name in vertical_charts)

    def test_daily_short_keeps_the_shorts_tags(self):
        tags = self._body("kpop_released_today", title="New K-Pop Releases (Dec 6, 2026) #Shorts")
        self.assertIn("K-Pop Shorts", tags)
        self.assertIn("Shorts", tags)
        self.assertLess(tags.index("Shorts"), tags.index("LE SSERAFIM"))

    def test_release_year_comes_from_the_csv_name_for_current_year_charts(self):
        tags = self._body("kpop_songs_of_year", csv_name="kpop_songs_of_year-2024.csv")
        self.assertIn("kpop songs 2024", tags)
        with mock.patch("charts.today_kst", return_value=date(2031, 1, 2)):
            tags = self._body("kpop_songs_of_year", csv_name="tracklist.csv")
        self.assertIn("kpop songs 2031", tags)

    def test_explicit_tags_win_unchanged(self):
        self.assertEqual(self._body("kpop_alltime", tags=["Mine, kpop", "MINE"]), ["Mine", "kpop"])
        self.assertEqual(
            self._body("kpop_released_today", tags="K-Pop,KPop,New K-Pop,K-Pop Shorts,Shorts"),
            ["K-Pop", "KPop", "New K-Pop", "K-Pop Shorts", "Shorts"],
        )

    def test_explicit_empty_tags_send_no_tags(self):
        body, _ = youtube_upload.build_video_body(title="T", tags=[])
        self.assertNotIn("tags", body["snippet"])
        body, _ = youtube_upload.build_video_body(title="T", tags="")
        self.assertNotIn("tags", body["snippet"])

    def test_upload_without_a_chart_gets_genre_phrases_and_shorts_from_the_title(self):
        body, _ = youtube_upload.build_video_body(title="Plain Video")
        self.assertEqual(body["snippet"]["tags"], FIXED)
        body, _ = youtube_upload.build_video_body(title="Top 10 Songs #kpop #shorts")
        self.assertEqual(body["snippet"]["tags"], [*FIXED, "K-Pop Shorts", "Shorts"])

    def test_cli_upload_without_tags_sends_default_tags(self):
        cfg_dir = self.root / "cfg"
        cfg_dir.mkdir()
        video = self.root / "out.mp4"
        video.write_bytes(b"mp4bytes")
        csv_path = _write_csv(self.root / "tracklist.csv", ROWS)
        render_meta.write_sidecar(self.root, {"song_starts": {str(r): 15.0 * i for i, (r, *_) in enumerate(ROWS)}})
        stdout = io.StringIO()
        with mock.patch.dict(os.environ, {"SONGRANKING_CONFIG_DIR": str(cfg_dir)}, clear=False), \
             mock.patch("sys.argv", [
                 "run.py", "upload", str(video), "--title", "CLI Dry Run",
                 "--tracklist-csv", str(csv_path), "--chart-name", "kpop_alltime",
                 "--dry-run",
             ]), \
             mock.patch.object(run.config, "load_env"), \
             mock.patch.object(run.config, "configure_console"), \
             contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
            run.main()
        tags = json.loads(stdout.getvalue())["body"]["snippet"]["tags"]
        self.assertEqual(tags[:5], [*FIXED, "most viewed kpop songs of all time"])
        self.assertIn("BLACKPINK", tags)


if __name__ == "__main__":
    unittest.main()
