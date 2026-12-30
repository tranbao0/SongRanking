import contextlib
import csv
import io
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from . import context  # noqa: F401

import yaml

import run
from shared import config, render_meta, youtube_playlists, youtube_upload

SHORTS_PLAYLIST = "Top 10 K-Pop Shorts"

# One title per chart, written the way the channel titles each series. Ranked Shorts
# leave #Shorts out of the title.
SHORT_TITLES = {
    "kpop_4th_gen_girl_group_top10": "Top 10 Most Viewed 4th Gen K-Pop Girl Group Songs (Dec 2026)",
    "kpop_4th_gen_girl_group_top_song_each":
        "Top 10 Most Viewed 4th Gen K-Pop Girl Group Songs, One Song Per Group (Dec 2026)",
    "kpop_4th_gen_boy_group_top10": "Top 10 Most Viewed 4th Gen K-Pop Boy Group Songs (Dec 2026)",
    "kpop_4th_gen_boy_group_top_song_each": "Top 10 Most Viewed 4th Gen K-Pop Boy Group Songs (1 Per Group)",
    "kpop_2026_top10_short": "Top 10 Most Viewed K-Pop Songs of 2026 (Dec 2026)",
    "kpop_2025_top10_short": "Top 10 Most Viewed K-Pop Songs of 2025",
    "kpop_2024_top10_short": "Top 10 Most Viewed K-Pop Songs of 2024",
    "kpop_2023_top10_short": "Top 10 Most Viewed K-Pop Songs of 2023",
    "kpop_2022_top10_short": "Top 10 Most Viewed K-Pop Songs of 2022",
    "kpop_2021_top10_short": "Top 10 Most Viewed K-Pop Songs of 2021",
    "kpop_2020_top10_short": "Top 10 Most Viewed K-Pop Songs of 2020",
    "kpop_2019_top10_short": "Top 10 Most Viewed K-Pop Songs of 2019",
    "kpop_2018_top10_short": "Top 10 Most Viewed K-Pop Songs of 2018",
    "kpop_2017_top10_short": "Top 10 Most Viewed K-Pop Songs of 2017",
    "kpop_2016_top10_short": "Top 10 Most Viewed K-Pop Songs of 2016",
    "kpop_2015_top10_short": "Top 10 Most Viewed K-Pop Songs of 2015",
    "kpop_2014_top10_short": "Top 10 Most Viewed K-Pop Songs of 2014",
    "kpop_2013_top10_short": "Top 10 Most Viewed K-Pop Songs of 2013",
    "kpop_2012_top10_short": "Top 10 Most Viewed K-Pop Songs of 2012",
    "kpop_2011_top10_short": "Top 10 Most Viewed K-Pop Songs of 2011",
    "kpop_2010_top10_short": "Top 10 Most Viewed K-Pop Songs of 2010",
    "kpop_2009_top10_short": "Top 10 Most Viewed K-Pop Songs of 2009",
    "kpop_female_solo_top10_short": "Top 10 Most Viewed K-Pop Female Solo Songs (Dec 2026)",
    "kpop_male_solo_top10_short": "Top 10 Most Viewed K-Pop Male Solo Songs (Dec 2026)",
    "kpop_3rd_gen_top_song_each_short": "Top 10 Most Viewed 3rd Gen K-Pop Songs, One Song Per Act (Dec 2026)",
    "kpop_4th_gen_top_song_each_short": "Top 10 Most Viewed 4th Gen K-Pop Songs, One Song Per Act (Dec 2026)",
    "kpop_2nd_gen_top_song_each_short": "Top 10 Most Viewed 2nd Gen K-Pop Songs, 1 Per Group",
    "kpop_boy_group_top_song_each_short": "Top 10 Most Viewed K-Pop Boy Group Songs, 1 Per Group",
    "kpop_christmas_top10_short": "Top 10 Most Viewed K-Pop Christmas Songs of All Time",
    "kpop_group_debut_top10_short": "Top 10 Most Viewed K-Pop Group Debut Songs of All Time",
}
LONG_FORM_TITLES = {
    "kpop_alltime": "The ACTUAL Top 200 Most Viewed K-Pop Songs of All Time (December 2026)",
    "kpop_new_week": "New K-Pop Releases This Week (Nov 27 - Dec 4, 2026)",
    "kpop_girl_group_top_song_each_15": "Top 15 Most Viewed K-Pop Songs From Each Girl Group (Dec 2026)",
    "kpop_top10_by_year_2006_2026": "Top 10 Most Viewed K-Pop Songs Every Year (2006-2026)",
    "kpop_girl_group_acts_of_year": "Top 10 Most Viewed K-Pop Girl Group Acts of 2026",
    "kpop_songs_of_year": "Top 100 Most Viewed K-Pop Songs of 2026",
    "kpop_2026_top100": "Top 100 Most Viewed K-Pop Songs of 2026 (Dec 2026)",
    "kpop_girl_group_songs_of_year": "Top 50 Most Viewed K-Pop Girl Group Songs of 2026",
    "kpop_4th_gen_girl_group_acts_top20": "Top 20 Most Viewed 4th Gen K-Pop Girl Groups",
    "kpop_top_year": "Top 100 Most Viewed K-Pop Songs of the Last 365 Days",
    "kpop_girl_group_top50": "Top 50 Most Viewed K-Pop Girl Group Songs of All Time (Dec 2026)",
    "kpop_boy_group_top50": "Top 50 Most Viewed K-Pop Boy Group Songs of All Time (Dec 2026)",
    "kpop_3rd_gen_top50": "Top 50 Most Viewed 3rd Gen K-Pop Songs of All Time (Dec 2026)",
    "kpop_boy_group_top100": "Top 100 Most Viewed K-Pop Boy Group Songs of All Time (Dec 2026)",
    "kpop_girl_group_top100": "Top 100 Most Viewed K-Pop Girl Group Songs of All Time (Dec 2026)",
    "kpop_2nd_gen_top100": "Top 100 Most Viewed 2nd Gen K-Pop Songs of All Time (Dec 2026)",
    "kpop_3rd_gen_top100": "Top 100 Most Viewed 3rd Gen K-Pop Songs of All Time (Dec 2026)",
    "kpop_4th_gen_top100": "Top 100 Most Viewed 4th Gen K-Pop Songs of All Time (Dec 2026)",
    "kpop_christmas_top50": "Top 50 Most Viewed K-Pop Christmas Songs of All Time (Dec 2026)",
    "kpop_group_debut_top100": "Top 100 Most Viewed K-Pop Group Debut Songs of All Time (Dec 2026)",
}
ROWS = (
    # rank, title, artist, views
    (1, "Song A", "BLACKPINK", 100),
    (2, "Song B", "LE SSERAFIM", 900),
    (3, "Song C", "tripleS", 300),
    (4, "Song D", "(G)I-DLE", 700),
    (5, "Song E", "IU", 500),
)


def _matched(rules, title: str) -> list[str]:
    return sorted({playlist for _, pattern, playlist in rules if pattern.search(title)})


def _hashtags(text: str) -> list[str]:
    return [f"#{tag}" for tag in re.findall(r"#(\w+)", text) if not tag.isdigit()]


class ShortsTitlePatternTest(unittest.TestCase):
    def setUp(self):
        self.entries = {
            entry["name"]: entry for entry in yaml.safe_load(config.CHARTS_FILE.read_text(encoding="utf-8"))
        }
        self.rules = youtube_playlists.title_rules()

    def _is_short(self, name: str) -> bool:
        style = self.entries[name].get("style")
        return bool(style) and youtube_upload._style_is_vertical(youtube_upload._chart_style_path(self.entries[name]))

    def test_every_ranked_short_chart_is_covered(self):
        ranked_shorts = {
            name for name, entry in self.entries.items()
            if self._is_short(name) and youtube_upload._chart_ranked(entry)
        }
        self.assertEqual(ranked_shorts, set(SHORT_TITLES))
        for name in LONG_FORM_TITLES:
            self.assertFalse(self._is_short(name), name)

    def test_short_titles_match_their_playlist_with_or_without_the_hashtag(self):
        for name, title in SHORT_TITLES.items():
            playlist = self.entries[name]["playlist"]
            self.assertEqual(playlist, SHORTS_PLAYLIST)
            for variant in (title, f"{title} #Shorts", f"{title} #kpop #shorts"):
                with self.subTest(chart=name, title=variant):
                    self.assertEqual(_matched(self.rules, variant), [playlist])

    def test_long_form_titles_never_match_the_shorts_pattern(self):
        for name, title in LONG_FORM_TITLES.items():
            own_pattern = self.entries[name].get("upload_title_pattern")
            expected = [" ".join(self.entries[name]["playlist"].split())] if own_pattern else []
            with self.subTest(chart=name, title=title):
                self.assertEqual(_matched(self.rules, title), expected)
                self.assertNotIn(SHORTS_PLAYLIST, _matched(self.rules, title))


class ShortsUploadWithoutHashtagTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _dry_run(self, chart_name: str, title: str) -> dict:
        cfg_dir = self.root / "cfg"
        cfg_dir.mkdir(exist_ok=True)
        video = self.root / "out.mp4"
        video.write_bytes(b"mp4bytes")
        csv_path = self.root / "tracklist.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["rank", "title", "artist", "url", "start", "end", "last_views"])
            writer.writeheader()
            for rank, song, artist, views in ROWS:
                writer.writerow({
                    "rank": rank, "title": song, "artist": artist,
                    "url": f"https://www.youtube.com/watch?v=vid{rank:08d}",
                    "start": "60", "end": "75", "last_views": views,
                })
        render_meta.write_sidecar(self.root, {"song_starts": {str(r): 6.0 * i for i, (r, *_) in enumerate(ROWS)}})
        stdout = io.StringIO()
        with mock.patch.dict(os.environ, {"SONGRANKING_CONFIG_DIR": str(cfg_dir)}, clear=False), \
             mock.patch("sys.argv", [
                 "run.py", "upload", str(video), "--title", title,
                 "--tracklist-csv", str(csv_path), "--chart-name", chart_name,
                 "--privacy", "public", "--allow-incomplete-date", "--dry-run",
             ]), \
             mock.patch.object(run.config, "load_env"), \
             mock.patch.object(run.config, "configure_console"), \
             contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
            run.main()
        return json.loads(stdout.getvalue())

    def test_short_without_the_title_hashtag_files_in_shorts_and_leads_with_artist_hashtags(self):
        title = SHORT_TITLES["kpop_2026_top10_short"]
        payload = self._dry_run("kpop_2026_top10_short", title)
        snippet = payload["body"]["snippet"]
        self.assertEqual(payload["playlist"], SHORTS_PLAYLIST)
        self.assertEqual(snippet["title"], title)
        self.assertNotIn("#", snippet["title"])
        self.assertIn("K-Pop Shorts", snippet["tags"])
        self.assertIn("Shorts", snippet["tags"])
        tags = _hashtags(snippet["description"])
        self.assertEqual(tags[:3], ["#BLACKPINK", "#LESSERAFIM", "#tripleS"])
        self.assertIn("#KPop", tags)
        self.assertIn("#Shorts", tags)

    def test_long_form_upload_is_unchanged(self):
        name = "kpop_girl_group_top_song_each_15"
        payload = self._dry_run(name, LONG_FORM_TITLES[name])
        snippet = payload["body"]["snippet"]
        self.assertEqual(payload["playlist"], "K-Pop Song Rankings")
        self.assertNotIn("Shorts", snippet["tags"])
        self.assertNotIn("K-Pop Shorts", snippet["tags"])
        self.assertNotIn("#Shorts", snippet["description"])


if __name__ == "__main__":
    unittest.main()
