import tempfile
import unittest
from datetime import date
from pathlib import Path

from . import context  # noqa: F401

import charts
from shared import youtube_playlists, youtube_upload

SHORT_TITLE = "Top 10 Most Viewed K-Pop Songs of 2026 (Dec 2026) #Shorts"
TOP_SONG_EACH_TITLE = "Top 15 Most Viewed K-Pop Songs From Each Girl Group (Dec 2026)"
RANKED_SHORT_PATTERN = (
    r"^Top \d+ .*#shorts\b|^Top 10 Most Viewed (?:\d+(?:st|nd|rd|th) Gen )?K-Pop "
    r"(?:(?:Girl|Boy) Group |(?:Female|Male) Solo |Christmas |Group Debut )?Songs(?:,| \(| of \d{4}\b| of All Time$|$)"
)


class RankedChartDefinitionsTest(unittest.TestCase):
    def test_2026_top10_short_loads_as_a_ranked_short(self):
        definition = charts.load_definition("kpop_2026_top10_short")
        expected = {
            "genre": "kpop",
            "metric": "cumulative",
            "window_days": None,
            "release_year": 2026,
            "ranked": True,
            "limit": 10,
            "entity": "song",
            "style": "style_shorts_ranked.json",
            "clip_duration": 5.2,
            "header_title": "K-POP SONGS OF 2026",
            "header_subtitle": "TOP 10",
            "intro_title": ["MOST VIEWED", "K-POP SONGS", "OF 2026"],
            "playback_order": "reverse",
            "playlist": "Top 10 K-Pop Shorts",
            "upload_title_pattern": RANKED_SHORT_PATTERN,
        }
        for key, value in expected.items():
            self.assertEqual(definition[key], value, key)
        self.assertEqual(
            charts.chart_csv_path("kpop_2026_top10_short", definition).name,
            "kpop_2026_top10_short-2026.csv",
        )

    def test_girl_group_top_song_each_loads_as_a_long_form_chart(self):
        definition = charts.load_definition("kpop_girl_group_top_song_each_15")
        expected = {
            "genre": "kpop",
            "metric": "cumulative",
            "window_days": None,
            "act_category": "girl_group",
            "max_per_act": 1,
            "ranked": True,
            "limit": 15,
            "entity": "song",
            "style": "style.json",
            "clip_duration": 15.0,
            "thumbnail_hero": "top",
            "thumbnail_kicker": "ALL-TIME TOP 15",
            "thumbnail_title": ["K-POP", "GIRL", "GROUPS"],
            "thumbnail_subtitle": "TOP SONG EACH",
            "playlist": "K-Pop Song Rankings",
        }
        for key, value in expected.items():
            self.assertEqual(definition[key], value, key)
        self.assertIsNone(definition.get("release_year"))
        self.assertIsNone(definition.get("upload_title_pattern"))

    def test_sibling_charts_keep_their_definitions(self):
        for name, header_subtitle, max_per_act in (
            ("kpop_4th_gen_girl_group_top10", "TOP 10", None),
            ("kpop_4th_gen_girl_group_top_song_each", "TOP SONG EACH", 1),
            ("kpop_4th_gen_boy_group_top10", "TOP 10", None),
            ("kpop_4th_gen_boy_group_top_song_each", "TOP SONG EACH", 1),
        ):
            with self.subTest(name=name):
                definition = charts.load_definition(name)
                self.assertEqual(definition["generation"], "4th_gen")
                self.assertEqual(definition["limit"], 10)
                self.assertEqual(definition["style"], "style_shorts_ranked.json")
                self.assertEqual(definition["clip_duration"], 5.2)
                self.assertEqual(definition["header_subtitle"], header_subtitle)
                self.assertEqual(definition.get("max_per_act"), max_per_act)
                self.assertEqual(definition["playlist"], "Top 10 K-Pop Shorts")
                self.assertEqual(definition["upload_title_pattern"], RANKED_SHORT_PATTERN)
        songs_of_year = charts.load_definition("kpop_girl_group_songs_of_year", release_year=2026)
        self.assertEqual(
            (songs_of_year["act_category"], songs_of_year["limit"], songs_of_year["playlist"]),
            ("girl_group", 50, "K-Pop Song Rankings"),
        )
        self.assertIsNone(songs_of_year.get("max_per_act"))

    def test_new_ranked_shorts_load_with_their_filters_and_copy(self):
        for name, filters, header_title, header_subtitle, intro_title in (
            ("kpop_female_solo_top10_short", {"act_category": "female_solo"},
             "FEMALE SOLOISTS", "TOP 10", ["MOST VIEWED", "K-POP FEMALE", "SOLO SONGS"]),
            ("kpop_male_solo_top10_short", {"act_category": "male_solo"},
             "MALE SOLOISTS", "TOP 10", ["MOST VIEWED", "K-POP MALE", "SOLO SONGS"]),
            ("kpop_3rd_gen_top_song_each_short", {"generation": "3rd_gen", "max_per_act": 1},
             "3RD GEN K-POP", "TOP SONG EACH", ["MOST VIEWED", "3RD GEN K-POP", "TOP SONG EACH"]),
            *(
                (f"kpop_{year}_top10_short", {"release_year": year},
                 f"K-POP SONGS OF {year}", "TOP 10", ["MOST VIEWED", "K-POP SONGS", f"OF {year}"])
                for year in (2024, 2023, 2022, 2021, 2020)
            ),
        ):
            with self.subTest(name=name):
                definition = charts.load_definition(name)
                expected = {
                    "genre": "kpop", "metric": "cumulative", "window_days": None, "ranked": True,
                    "limit": 10, "entity": "song", "style": "style_shorts_ranked.json", "clip_duration": 5.2,
                    "header_title": header_title, "header_subtitle": header_subtitle, "intro_title": intro_title,
                    "playback_order": "reverse", "playlist": "Top 10 K-Pop Shorts",
                    "upload_title_pattern": RANKED_SHORT_PATTERN, **filters,
                }
                for key, value in expected.items():
                    self.assertEqual(definition.get(key), value, key)
        for year in (2024, 2023, 2022, 2021, 2020):
            name = f"kpop_{year}_top10_short"
            self.assertEqual(charts.chart_csv_path(name, charts.load_definition(name)).name, f"{name}-{year}.csv")

    def test_titles_map_to_the_chart_playlists(self):
        rules = youtube_playlists.title_rules()
        for title, playlists in (
            (SHORT_TITLE, ["Top 10 K-Pop Shorts"]),
            (TOP_SONG_EACH_TITLE, []),
        ):
            with self.subTest(title=title):
                matched = sorted({playlist for _, pattern, playlist in rules if pattern.search(title)})
                self.assertEqual(matched, playlists)

    def test_upload_body_takes_the_given_title_and_starts_with_chapters(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "sample.csv"
            csv_path.write_text(
                "rank,title,artist,url,start,end\n"
                "1,Song One,Artist One,https://www.youtube.com/watch?v=vid00000001,60,75\n",
                encoding="utf-8",
            )
            body, _ = youtube_upload.build_video_body(
                title=SHORT_TITLE, tracklist_csv=csv_path, chart_name="kpop_2026_top10_short",
            )
            self.assertIsNone(youtube_upload.default_chart_title("kpop_2026_top10_short"))
            self.assertEqual(youtube_upload.default_chart_description_intro("kpop_2026_top10_short"), "")
            self.assertEqual(body["snippet"]["title"], SHORT_TITLE)
            self.assertEqual(
                body["snippet"]["description"].split("\n\n"),
                [
                    "Featuring #ArtistOne across #KPop.",
                    "0:00 1. Artist One - Song One",
                    "Which group or year should we rank next? Comment below.",
                ],
            )

            day = date(2026, 12, 18)
            self.assertEqual(
                youtube_upload.default_chart_title("kpop_girl_group_top_song_each_15", target_date=day),
                TOP_SONG_EACH_TITLE,
            )
            self.assertEqual(youtube_upload.default_chart_description_intro("kpop_girl_group_top_song_each_15"), "")
            body, _ = youtube_upload.build_video_body(
                title=TOP_SONG_EACH_TITLE, tracklist_csv=csv_path,
                chart_name="kpop_girl_group_top_song_each_15", target_date=day,
            )
            self.assertEqual(body["snippet"]["title"], TOP_SONG_EACH_TITLE)
            self.assertEqual(
                body["snippet"]["description"].split("\n\n"),
                [
                    "Featuring #ArtistOne across #KPop.",
                    "Views as of Dec 18, 2026.",
                    "0:00 1. Artist One - Song One",
                ],
            )


if __name__ == "__main__":
    unittest.main()
