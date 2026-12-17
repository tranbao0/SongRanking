import csv
import re
import tempfile
import unittest
from datetime import date
from pathlib import Path

from . import context  # noqa: F401

import yaml

from shared import config, render_meta, youtube_upload

ARTISTS = (
    # rank, artist, views
    (1, "BLACKPINK", 100),
    (2, "LE SSERAFIM x ILLIT x KATSEYE", 900),
    (3, "tripleS", 300),
    (4, "(G)I-DLE", 700),
    (5, "HUNTR/X", 500),
    (6, "IU", 50),
)


def _write_csv(path: Path, rows, *, extra: dict | None = None) -> Path:
    fields = ["rank", "title", "artist", "url", "start", "end", "last_views", *(extra or {})]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for rank, artist, views in rows:
            writer.writerow({
                "rank": rank,
                "title": f"Song {rank}",
                "artist": artist,
                "url": f"https://www.youtube.com/watch?v=vid{rank:08d}",
                "start": "60",
                "end": "75",
                "last_views": views,
                **{key: value(rank) for key, value in (extra or {}).items()},
            })
    return path


def _hashtags(text: str) -> list[str]:
    return [f"#{tag}" for tag in re.findall(r"#(\w+)", text) if not tag.isdigit()]


def _chapters(text: str) -> list[str]:
    return [line for line in text.splitlines() if re.match(r"^\d+:\d\d", line)]


class ArtistHashtagTest(unittest.TestCase):
    def test_sanitizes_names_into_valid_hashtags(self):
        cases = {
            "BLACKPINK": "#BLACKPINK",
            "LE SSERAFIM": "#LESSERAFIM",
            "tripleS": "#tripleS",
            "(G)I-DLE": "#GIDLE",
            "HUNTR/X": "#HUNTRX",
            "IU": "#IU",
            "G-DRAGON": "#GDRAGON",
            "2NE1": "#2NE1",
            "아이유": "#아이유",
            "ROSÉ": "#ROSÉ",
            "Ｂ１Ａ４": "#B1A4",
            "Kep1er 🔥": "#Kep1er",
            "🔥✨": "",
            "1999": "",
            "12 34": "",
            "": "",
            None: "",
        }
        for name, expected in cases.items():
            with self.subTest(name=name):
                self.assertEqual(youtube_upload.artist_hashtag(name), expected)

    def test_primary_credited_act_reuses_the_credit_split(self):
        cases = {
            "LE SSERAFIM x ILLIT x KATSEYE": "LE SSERAFIM",
            "ROSÉ & Bruno Mars": "ROSÉ",
            "JENNIE, Doechii": "JENNIE",
            "Jung Kook feat. Latto": "Jung Kook",
            "TOMORROW X TOGETHER": "TOMORROW X TOGETHER",
            "HanChaeMin (한채민)": "HanChaeMin",
            "한채민 (HanChaeMin)": "HanChaeMin",
            "(G)I-DLE ((여자)아이들)": "(G)I-DLE",
            "아이유": "아이유",
            "f(x)": "f(x)",
            "KIM JAE WON (김재원 (Kimis06))": "KIM JAE WON",
            "SUNGTAE(POSTMEN)(성태(포스트맨))": "SUNGTAE",
            "YEJAN (Gavy NJ)(예잔 (가비엔제이))": "YEJAN",
        }
        for artist, expected in cases.items():
            with self.subTest(artist=artist):
                self.assertEqual(youtube_upload.primary_credited_act({"artist": artist}), expected)
        self.assertEqual(
            youtube_upload.primary_credited_act({"artist": "aespa x Someone", "act": "aespa"}), "aespa",
        )

    def test_parentheses_in_an_act_name_stay_in_its_hashtag(self):
        cases = {
            "f(x)": "#fx",
            "(G)I-DLE": "#GIDLE",
            "(G)I-DLE ((여자)아이들)": "#GIDLE",
            "HanChaeMin (한채민)": "#HanChaeMin",
            "Narsha(나르샤)": "#Narsha",
        }
        for name, expected in cases.items():
            for column in ("artist", "act"):
                with self.subTest(name=name, column=column):
                    self.assertEqual(
                        youtube_upload.artist_hashtag(youtube_upload.primary_credited_act({column: name})), expected,
                    )

    def test_dedupes_acts_case_insensitively_and_by_lead_act(self):
        rows = [
            (1, {"artist": "IVE"}),
            (2, {"artist": "ive"}),
            (3, {"artist": "IVE x aespa"}),
            (4, {"artist": "🔥"}),
            (5, {"artist": "aespa"}),
        ]
        self.assertEqual(
            youtube_upload.select_artist_hashtags(rows, by_views=False, limit=4), ["#IVE", "#aespa"],
        )

    def test_orders_by_rank_or_by_views(self):
        rows = [(rank, {"artist": artist, "last_views": str(views)}) for rank, artist, views in ARTISTS]
        self.assertEqual(
            youtube_upload.select_artist_hashtags(rows, by_views=False, limit=4),
            ["#BLACKPINK", "#LESSERAFIM", "#tripleS", "#GIDLE"],
        )
        self.assertEqual(
            youtube_upload.select_artist_hashtags(rows, by_views=True, limit=3),
            ["#LESSERAFIM", "#GIDLE", "#HUNTRX"],
        )

    def test_count_hashtags_skips_digit_only_tags(self):
        self.assertEqual(youtube_upload.count_hashtags("#1 #200. #KPop #2NE1 # #ab_c"), 3)


class DescriptionOpenerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.definitions = {
            entry["name"]: entry for entry in yaml.safe_load(config.CHARTS_FILE.read_text(encoding="utf-8"))
        }

    def tearDown(self):
        self.tmp.cleanup()

    def _body(self, chart_name, *, rows=ARTISTS, title="Test Chart", description="", target_date=None):
        definition = self.definitions[chart_name]
        if definition.get("release_years"):
            csv_path = _write_csv(
                self.root / f"{chart_name}.csv", rows,
                extra={"chart_year": lambda rank: 2006 + rank, "year_rank": lambda rank: 1},
            )
            video = self.root / "final_compilation.mp4"
            render_meta.write_sidecar(self.root, {"song_starts": {str(r): 15.0 * i for i, (r, _, _) in enumerate(rows)}})
        else:
            csv_path = _write_csv(self.root / f"{chart_name}.csv", rows)
            video = None
        return youtube_upload.build_video_body(
            title=title,
            description=description,
            tracklist_csv=csv_path,
            chart_name=chart_name,
            target_date=target_date,
            allow_incomplete_date=True,
            video_path=video,
        )

    def test_every_chart_opens_with_artist_hashtags_then_the_genre(self):
        new_release = {"kpop_newest", "jpop_newest", "kpop_new_week", "kpop_released_today"}
        by_rank = ["#BLACKPINK", "#LESSERAFIM", "#tripleS", "#GIDLE"]
        by_views = ["#LESSERAFIM", "#GIDLE", "#HUNTRX", "#tripleS"]
        for chart_name, definition in self.definitions.items():
            with self.subTest(chart_name=chart_name):
                body, info = self._body(chart_name, target_date=date(2026, 12, 6))
                desc = body["snippet"]["description"]
                opener = desc.split("\n\n", 1)[0]
                genre_tag = "#JPop" if definition["genre"] == "jpop" else "#KPop"
                ranked = definition.get("ranked", True)
                expected = (by_views if (chart_name in new_release or not ranked) else by_rank)
                expected = expected[:3] if chart_name in new_release else expected
                vertical = str(definition.get("style") or "").startswith("style_shorts")
                tags = [*expected, genre_tag, *(["#Shorts"] if vertical else [])]
                self.assertEqual(_hashtags(desc), tags)
                self.assertEqual(_hashtags(opener), tags)
                self.assertTrue(4 <= len(_hashtags(desc)) <= 6)
                if chart_name in new_release:
                    self.assertTrue(opener.startswith(f"New releases from {', '.join(expected)} and more. "))
                else:
                    self.assertEqual(
                        opener,
                        f"Featuring {', '.join(expected)} and more across {genre_tag}." + (" #Shorts" if vertical else ""),
                    )
                self.assertNotIn("\u2014", desc)
                self.assertNotIn("This unranked showcase", desc)
                self.assertGreater(info["chapter_count"], 0)
                self.assertEqual(info["truncated_chapters"], 0)

    def test_release_openers_name_the_day_or_week(self):
        body, _ = self._body(
            "kpop_released_today", title="New K-Pop Releases (Dec 6, 2026) #Shorts", target_date="2026-12-06",
        )
        opener = body["snippet"]["description"].split("\n\n", 1)[0]
        self.assertEqual(
            opener,
            "New releases from #LESSERAFIM, #GIDLE, #HUNTRX and more. These #KPop songs came out on December 6, 2026.",
        )
        body, _ = self._body("kpop_new_week", target_date="2026-12-06")
        self.assertIn(
            "These #KPop songs came out from November 30 to December 6, 2026.",
            body["snippet"]["description"].split("\n\n", 1)[0],
        )
        body, _ = self._body("kpop_new_week", target_date="2027-01-02")
        self.assertIn(
            "came out from December 27, 2026 to January 2, 2027.",
            body["snippet"]["description"].split("\n\n", 1)[0],
        )

    def test_shorts_hashtag_only_when_vertical_and_missing_from_the_title(self):
        with_tag, _ = self._body("kpop_2026_top10_short", title="Top 10 K-Pop Songs of 2026 #shorts")
        self.assertNotIn("#Shorts", with_tag["snippet"]["description"])
        without_tag, _ = self._body("kpop_2026_top10_short", title="Top 10 K-Pop Songs of 2026")
        desc = without_tag["snippet"]["description"]
        self.assertEqual(_hashtags(desc), ["#BLACKPINK", "#LESSERAFIM", "#tripleS", "#GIDLE", "#KPop", "#Shorts"])
        landscape, _ = self._body("kpop_girl_group_top_song_each_15", title="Top 15")
        self.assertNotIn("#Shorts", landscape["snippet"]["description"])

    def test_and_more_only_when_more_songs_follow(self):
        body, _ = self._body("kpop_alltime", rows=[(1, "IVE", 10), (2, "aespa", 5)])
        self.assertEqual(body["snippet"]["description"].split("\n\n", 1)[0], "Featuring #IVE and #aespa across #KPop.")

    def test_no_and_more_when_repeated_artists_cover_every_song(self):
        rows = [(1, "IVE", 50), (2, "aespa", 40), (3, "ive", 30), (4, "IVE x aespa", 20), (5, "aespa", 10)]
        body, _ = self._body("kpop_alltime", rows=rows)
        self.assertEqual(body["snippet"]["description"].split("\n\n", 1)[0], "Featuring #IVE and #aespa across #KPop.")
        body, _ = self._body(
            "kpop_released_today", rows=[(1, "Artist A", 30), (2, "Artist A", 20), (3, "Artist B", 10)],
            title="New K-Pop Releases #Shorts", target_date="2026-12-06",
        )
        self.assertEqual(
            body["snippet"]["description"].split("\n\n", 1)[0],
            "New releases from #ArtistA and #ArtistB. These #KPop songs came out on December 6, 2026.",
        )

    def test_and_more_when_an_unlisted_act_remains(self):
        body, _ = self._body("kpop_alltime", rows=[(1, "IVE", 30), (2, "aespa", 20), (3, "IVE", 15), (4, "100%", 10)])
        self.assertEqual(
            body["snippet"]["description"].split("\n\n", 1)[0], "Featuring #IVE, #aespa and more across #KPop.",
        )
        rows = [(rank, f"Act {chr(64 + rank)}", 100 - rank) for rank in range(1, 6)]
        body, _ = self._body("kpop_alltime", rows=rows)
        self.assertEqual(
            body["snippet"]["description"].split("\n\n", 1)[0],
            "Featuring #ActA, #ActB, #ActC, #ActD and more across #KPop.",
        )

    def test_function_notation_act_keeps_its_hashtag_in_a_year_chart(self):
        rows = [
            (1, "PSY", 6559568221), (2, "PSY", 856920392), (3, "BIGBANG", 816659856), (4, "BIGBANG", 261874815),
            (5, "BIGBANG", 233994131), (6, "SISTAR", 203573479), (7, "f(x)", 179037904), (8, "EXO-K", 159329247),
            (9, "EXO-K", 153481283), (10, "G-DRAGON", 137995369),
        ]
        body, _ = self._body("kpop_songs_of_year", rows=rows)
        self.assertEqual(
            body["snippet"]["description"].split("\n\n", 1)[0],
            "Featuring #PSY, #BIGBANG, #SISTAR, #fx and more across #KPop.",
        )

    def test_falls_back_to_the_genre_hashtag_when_no_artist_tag_is_valid(self):
        rows = [(1, "🔥", 10), (2, "1999", 5)]
        body, _ = self._body("kpop_girl_group_top_song_each_15", rows=rows)
        self.assertEqual(body["snippet"]["description"].split("\n\n", 1)[0], "Featuring songs across #KPop.")
        body, _ = self._body(
            "kpop_released_today", rows=rows, title="New K-Pop Releases #Shorts", target_date="2026-12-06",
        )
        self.assertEqual(
            body["snippet"]["description"].split("\n\n", 1)[0],
            "These #KPop songs came out on December 6, 2026.",
        )

    def test_explicit_description_stays_verbatim(self):
        for chart_name in ("kpop_alltime", "kpop_released_today", "kpop_2026_top10_short"):
            with self.subTest(chart_name=chart_name):
                body, _ = self._body(chart_name, description="My own words.", target_date="2026-12-06")
                desc = body["snippet"]["description"]
                self.assertTrue(desc.startswith("My own words.\n\n0:00 "))
                self.assertEqual(_hashtags(desc), [])

    def test_hashtags_in_song_titles_keep_the_total_at_15(self):
        csv_path = self.root / "tagged.csv"
        csv_path.write_text(
            "rank,title,artist,url,start,end\n" + "".join(
                f"{rank},Song #tag{rank},Artist {chr(64 + rank)},https://youtu.be/abcdefgh{rank:03d},60,75\n"
                for rank in range(1, 14)
            ),
            encoding="utf-8",
        )
        body, _ = youtube_upload.build_video_body(
            title="Tagged", tracklist_csv=csv_path, chart_name="kpop_girl_group_top_song_each_15",
        )
        desc = body["snippet"]["description"]
        self.assertEqual(youtube_upload.count_hashtags(desc), 15)
        self.assertEqual(desc.split("\n\n", 1)[0], "Featuring #ArtistA and more across #KPop.")

    def test_long_korean_tracklists_stay_in_budget_without_losing_chapters(self):
        rows = [
            (rank, f"Very Long Artist Group {rank:03d} (아주 긴 아티스트 그룹 이름 {rank:03d})", 10_000 - rank)
            for rank in range(1, 201)
        ]
        for chart_name in ("kpop_alltime", "kpop_new_week", "kpop_girl_group_songs_of_year"):
            with self.subTest(chart_name=chart_name):
                csv_path = _write_csv(self.root / f"{chart_name}.csv", rows)
                lines = youtube_upload.build_tracklist_lines(csv_path, chart_name=chart_name)
                intro = youtube_upload.default_chart_description_intro(
                    chart_name, self.definitions[chart_name], target_date=date(2026, 12, 6),
                )
                intro_only_kept = youtube_upload.compose_description(intro, lines)[1]
                body, info = youtube_upload.build_video_body(
                    title="Long", tracklist_csv=csv_path, chart_name=chart_name,
                    target_date="2026-12-06", allow_incomplete_date=True,
                )
                desc = body["snippet"]["description"]
                self.assertLessEqual(len(desc.encode("utf-8")), youtube_upload.MAX_DESCRIPTION_BYTES)
                self.assertEqual(info["description_bytes"], len(desc.encode("utf-8")))
                self.assertGreaterEqual(info["chapter_count"], intro_only_kept)
                self.assertEqual(len(_chapters(desc)), info["chapter_count"])
                self.assertTrue(_hashtags(desc)[0].startswith("#VeryLongArtistGroup001"))
                self.assertLessEqual(len(_hashtags(desc)), 6)
                self.assertNotIn("\u2014", desc)


if __name__ == "__main__":
    unittest.main()
