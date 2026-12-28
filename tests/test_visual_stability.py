import csv
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from PIL import Image

from render import bookends, chart_state, overlay, thumbnail
from shared import config, title_cleaner, youtube_upload


class LandscapeBarStabilityTest(unittest.TestCase):
    def test_ranked_bar_base_and_columns_stay_fixed_across_ranks_and_deltas(self):
        style = overlay.load_style(config.TEMPLATES_DIR / "style.json")
        cases = [
            ("1", "GANGNAM STYLE", "PSY", "1", "2012.07.15", "173", 5900000000, None, ""),
            ("26", "Blood Sweat & Tears", "BTS", "15", "2016.10.09", "122", 1045123456, 1234567, "↓4"),
            ("50", "DDU-DU DDU-DU", "BLACKPINK", "2", "2018.06.15", "102", 2200000000, None, "\u2014"),
            ("188", "RINGA LINGA", "TAEYANG", "188", "2013.11.09", "157", 252876543, None, ""),
            ("200", "BILLIONAIRE", "BABYMONSTER", "200", "2024.11.21", "24", 243799806, 543210, "↑125"),
        ]
        rendered = [
            overlay._build_bar_layers(
                style,
                rank=r,
                title=t,
                artist=a,
                peak=p,
                release_date=rel,
                months_on_chart=m,
                views=v,
                views_gained=vg,
                rank_change=rc,
                ranked=True,
            )
            for (r, t, a, p, rel, m, v, vg, rc) in cases
        ]

        ref_base = np.array(rendered[0]["base_plane"])
        ref_cy = rendered[0]["rank_center_y"]
        for item in rendered[1:]:
            self.assertEqual(item["rank_center_y"], ref_cy)
            self.assertTrue(
                np.array_equal(np.array(item["base_plane"]), ref_base),
                "Bar backdrop and rank panel geometry shifted between songs",
            )

        # Row 2 gold VIEWS digits must sit at the same tabular column x (allowing only
        # natural glyph left side-bearing between "1" and "5") and exact same y baseline
        # even when PEAK changes from 1 to 200 and MONTHS changes from 24 to 173.
        views_starts = []
        views_ys = []
        for item in rendered:
            arr = np.array(item["content_plane"])
            # VIEWS value is Signal Gold [255, 199, 46] in style.json (right side of bar).
            r_ch, g_ch, b_ch, a_ch = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2], arr[:, :, 3]
            gold_views = (a_ch > 200) & (r_ch > 240) & (g_ch > 180) & (b_ch < 70)
            gold_views[:, :1200] = False
            ys, xs = np.where(gold_views)
            self.assertGreater(len(xs), 20)
            views_starts.append(int(xs.min()))
            views_ys.append(int(ys.min()))
        self.assertLessEqual(max(views_starts) - min(views_starts), 4)
        self.assertLessEqual(max(views_ys) - min(views_ys), 1)


class GoldDateBadgeCenteringTest(unittest.TestCase):
    def _assert_dark_ink_centered_in_gold_box(self, rgb_arr: np.ndarray, label: str):
        r, g, b = rgb_arr[:, :, 0], rgb_arr[:, :, 1], rgb_arr[:, :, 2]
        # Gold strip (#FFC72E) lives in the lower-left half of the slab.
        h, w = r.shape
        gold_mask = (r > 235) & (g > 180) & (g < 215) & (b < 70)
        gold_mask[:, :30] = False
        gold_mask[:, w // 2:] = False
        gold_mask[: h // 2, :] = False
        gys, gxs = np.where(gold_mask)
        self.assertGreater(len(gxs), 500, f"Gold date strip missing on {label}")
        gx0, gx1 = int(gxs.min()), int(gxs.max())
        gy0, gy1 = int(gys.min()), int(gys.max())

        patch = rgb_arr[gy0:gy1 + 1, gx0:gx1 + 1]
        dark_ink = (patch[:, :, 0] < 60) & (patch[:, :, 1] < 60) & (patch[:, :, 2] < 80)
        dys, dxs = np.where(dark_ink)
        self.assertGreater(len(dxs), 50, f"Date text ink missing on {label}")

        box_cx = (gx1 - gx0) / 2.0
        ink_cx = (int(dxs.min()) + int(dxs.max())) / 2.0
        box_cy = (gy1 - gy0) / 2.0
        ink_cy = (int(dys.min()) + int(dys.max())) / 2.0
        self.assertLessEqual(
            abs(ink_cx - box_cx), 2.5,
            f"{label} date text off-center horizontally: ink_cx={ink_cx:.1f} vs box_cx={box_cx:.1f}",
        )
        self.assertLessEqual(
            abs(ink_cy - box_cy), 2.5,
            f"{label} date text off-center vertically: ink_cy={ink_cy:.1f} vs box_cy={box_cy:.1f}",
        )

    def test_thumbnail_and_intro_center_date_badge_text(self):
        for chart_name, rows, ref in [
            ("kpop_alltime", [{"rank": str(i)} for i in range(1, 201)], date(2026, 12, 6)),
            ("kpop_new_week", [{"rank": str(i), "release_date": "2026.12.05"} for i in range(1, 36)], date(2026, 12, 5)),
        ]:
            copy_obj = thumbnail.resolve_chart_copy(chart_name, rows, reference_date=ref)
            thumb_img, _ = thumbnail.render_thumbnail_image(copy_obj)
            self._assert_dark_ink_centered_in_gold_box(np.array(thumb_img), f"thumbnail:{chart_name}")

            layers = bookends.build_intro_layers(copy_obj, cw=1280, ch=720)
            intro_rgba = bookends.render_intro_frame(layers, t=2.5, duration=6.0)
            comp = Image.new("RGBA", (1280, 720), (20, 30, 60, 255))
            comp.alpha_composite(intro_rgba, (0, 0))
            self._assert_dark_ink_centered_in_gold_box(np.array(comp.convert("RGB")), f"intro:{chart_name}")


class ShortsBarBaselineStabilityTest(unittest.TestCase):
    def test_shorts_lower_bar_row3_y_stays_fixed_when_title_shrinks(self):
        style = overlay.load_style(config.TEMPLATES_DIR / "style_shorts.json")
        short_bar = overlay._build_vertical_bar_layers(
            style,
            title="APT.",
            artist="ROSÉ",
            release_date="2026.12.05",
            item_index=1,
            total_items=6,
        )
        long_bar = overlay._build_vertical_bar_layers(
            style,
            title="I Was Lonely Either Way (혼자 있을 땐 항상 불안했었고, 함께 있을 땐 외로웠어)",
            artist="CHUHWAJEONG (추화정)",
            release_date="2026.12.05",
            item_index=6,
            total_items=6,
        )

        def _row3_gold_top(layers):
            arr = np.array(layers["content_plane"])
            r, g, b, a = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2], arr[:, :, 3]
            gold = (a > 180) & (r > 235) & (g > 180) & (b < 70)
            ys, _ = np.where(gold)
            self.assertGreater(len(ys), 20)
            return int(ys.min())

        self.assertLessEqual(abs(_row3_gold_top(short_bar) - _row3_gold_top(long_bar)), 1)


class DebutAndExpansionBadgeTest(unittest.TestCase):
    def test_debut_chart_assigns_no_new_entry_badges(self):
        songs = [
            {"rank": str(i), "peak": "", "last_views": "", "last_rank": "", "_views_gained": None}
            for i in range(1, 11)
        ]
        chart_state.determine_badges(songs)
        self.assertEqual([s["_entry_type"] for s in songs], [""] * 10)

    def test_chart_expansion_suppresses_new_entry_in_expanded_tail_only(self):
        songs = []
        for i in range(1, 11):
            if i == 4:
                # True newcomer inside previous Top 5 range.
                songs.append({"rank": str(i), "peak": "", "last_views": "", "last_rank": "", "_views_gained": None})
            elif i <= 5:
                songs.append({"rank": str(i), "peak": str(i), "last_views": "1000", "last_rank": str(i), "_views_gained": 10})
            else:
                # Newly added slots 6..10 from expanding a Top 5 chart to Top 10.
                songs.append({"rank": str(i), "peak": "", "last_views": "", "last_rank": "", "_views_gained": None})
        chart_state.determine_badges(songs)
        self.assertEqual(songs[3]["_entry_type"], "new_entry")
        for idx in range(5, 10):
            self.assertEqual(songs[idx]["_entry_type"], "")


class UploadFormattingDefaultsTest(unittest.TestCase):
    def test_alltime_200_uses_actual_title_rules_and_all_200_clean_timestamps(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "kpop_alltime.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["rank", "title", "artist", "url", "start", "end"])
                writer.writeheader()
                for i in range(1, 201):
                    writer.writerow({
                        "rank": str(i),
                        "title": f"Song Title Number {i} (Official Track)",
                        "artist": f"Artist Group {i}",
                        "url": f"https://www.youtube.com/watch?v=vid{i:08d}",
                        "start": "60",
                        "end": "75",
                    })
            body, info = youtube_upload.build_video_body(
                tracklist_csv=csv_path,
                chart_name="kpop_alltime",
                target_date=date(2026, 12, 6),
            )
            self.assertEqual(
                body["snippet"]["title"],
                "The ACTUAL Top 200 Most Viewed K-Pop Songs of All Time (December 2026)",
            )
            desc = body["snippet"]["description"]
            opener, _, rest = desc.partition("\n\n")
            self.assertEqual(opener, "Featuring #ArtistGroup1, #ArtistGroup2, #ArtistGroup3, #ArtistGroup4 and more across #KPop.")
            as_of, _, rest = rest.partition("\n\n")
            self.assertEqual(as_of, "Views as of Dec 6, 2026.")
            self.assertTrue(rest.startswith(youtube_upload.RANKED_DESCRIPTION_INTRO))
            self.assertEqual(info["chapter_count"], 200)
            self.assertEqual(info["truncated_chapters"], 0)
            self.assertIn("\n0:00 200.\n", desc)
            self.assertTrue(desc.endswith("1."))
            self.assertNotIn("#200", desc)
            self.assertNotIn("https://", desc)

    def test_description_intro_matches_each_chart_genre_metric_and_window(self):
        import yaml

        self.assertFalse(hasattr(youtube_upload, "WEEKLY_NEW_RELEASES_INTRO"))
        self.assertFalse(hasattr(youtube_upload, "DAILY_SHORT_RELEASES_INTRO"))

        definitions = {
            entry["name"]: entry
            for entry in yaml.safe_load(config.CHARTS_FILE.read_text(encoding="utf-8"))
        }
        expectations = {
            "kpop_alltime": {
                "as_of": True,
                "must_include": ("K-pop", "total YouTube views"),
                "must_exclude": ("J-pop", "views gained", "7 days", "365 days", "this week", "Use the timestamps", "Use the links"),
            },
            "jpop_alltime": {
                "as_of": True,
                "must_include": ("J-pop", "total YouTube views"),
                "must_exclude": ("K-pop", "views gained", "7 days", "365 days", "this week", "Use the timestamps", "Use the links"),
            },
            "kpop_top_year": {
                "must_include": ("K-pop", "total YouTube views", "365 days"),
                "must_exclude": ("J-pop", "views gained", "7 days", "this week", "Use the timestamps", "Use the links"),
            },
            "kpop_weekly_gainers": {
                "must_include": ("K-pop", "views gained", "7 days"),
                "must_exclude": ("J-pop", "total YouTube views", "365 days", "this week", "Use the timestamps", "Use the links"),
            },
            "kpop_newest": {"empty": True},
            "jpop_newest": {"empty": True},
            "kpop_songs_of_year": {"empty": True},
            "kpop_2026_top100": {"empty": True},
            "kpop_top10_by_year_2006_2026": {"empty": True},
            "kpop_girl_group_songs_of_year": {"empty": True},
            "kpop_girl_group_acts_of_year": {"empty": True},
            "kpop_4th_gen_girl_group_top10": {"empty": True},
            "kpop_4th_gen_girl_group_top_song_each": {"empty": True},
            "kpop_4th_gen_boy_group_top10": {"empty": True},
            "kpop_4th_gen_boy_group_top_song_each": {"empty": True},
            "kpop_2026_top10_short": {"empty": True},
            "kpop_2025_top10_short": {"empty": True},
            "kpop_girl_group_top_song_each_15": {"empty": True, "as_of": True},
            "kpop_boy_group_top50": {"empty": True, "as_of": True},
            "kpop_girl_group_top50": {"empty": True, "as_of": True},
            "kpop_3rd_gen_top50": {"empty": True, "as_of": True},
            "kpop_boy_group_top100": {"empty": True, "as_of": True},
            "kpop_girl_group_top100": {"empty": True, "as_of": True},
            "kpop_2nd_gen_top100": {"empty": True, "as_of": True},
            "kpop_3rd_gen_top100": {"empty": True, "as_of": True},
            "kpop_4th_gen_top100": {"empty": True, "as_of": True},
            "kpop_2024_top10_short": {"empty": True},
            "kpop_2023_top10_short": {"empty": True},
            "kpop_2022_top10_short": {"empty": True},
            "kpop_2021_top10_short": {"empty": True},
            "kpop_2020_top10_short": {"empty": True},
            "kpop_2019_top10_short": {"empty": True},
            "kpop_2018_top10_short": {"empty": True},
            "kpop_2017_top10_short": {"empty": True},
            "kpop_2016_top10_short": {"empty": True},
            "kpop_2015_top10_short": {"empty": True},
            "kpop_2014_top10_short": {"empty": True},
            "kpop_2013_top10_short": {"empty": True},
            "kpop_female_solo_top10_short": {"empty": True},
            "kpop_male_solo_top10_short": {"empty": True},
            "kpop_3rd_gen_top_song_each_short": {"empty": True},
            "kpop_4th_gen_top_song_each_short": {"empty": True},
            "kpop_christmas_top10_short": {"empty": True},
            "kpop_christmas_top50": {"empty": True, "as_of": True},
            "kpop_group_debut_top10_short": {"empty": True},
            "kpop_group_debut_top100": {"empty": True, "as_of": True},
            "kpop_3rd_gen_girl_group_acts_top20": {"empty": True},
            "kpop_4th_gen_girl_group_acts_top20": {"empty": True},
            "kpop_5th_gen_girl_group_acts_top20": {"empty": True},
            "kpop_3rd_gen_boy_group_acts_top20": {"empty": True},
            "kpop_4th_gen_boy_group_acts_top20": {"empty": True},
            "kpop_5th_gen_boy_group_acts_top20": {"empty": True},
            "kpop_new_week": {
                "must_include": ("K-pop", "music videos and live clips", "last 7 days", "up to 100 tracks", "oldest to newest"),
                "must_exclude": ("J-pop", "views gained", "365 days", "Use the timestamps", "Use the links"),
            },
            "kpop_released_today": {
                "target_date": date(2026, 12, 6),
                "must_include": ("K-pop", "music videos and live clips", "Dec 6, 2026", "up to 6 tracks", "total YouTube views"),
                "must_exclude": ("J-pop", "views gained", "7 days", "365 days", "Use the timestamps", "Use the links"),
            },
        }
        self.assertEqual(set(expectations.keys()), set(definitions.keys()))

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "sample.csv"
            csv_path.write_text(
                "rank,title,artist,url,start,end\n"
                "1,Song One,Artist One,https://www.youtube.com/watch?v=vid00000001,60,75\n",
                encoding="utf-8",
            )
            for chart_id, spec in expectations.items():
                with self.subTest(chart_id=chart_id):
                    target = spec.get("target_date")
                    intro = youtube_upload.default_chart_description_intro(
                        chart_id, definitions[chart_id], target_date=target,
                    )
                    body, _ = youtube_upload.build_video_body(
                        title="Test Chart",
                        tracklist_csv=csv_path,
                        chart_name=chart_id,
                        target_date=target,
                    )
                    opener, _, desc = body["snippet"]["description"].partition("\n\n")
                    genre_tag = "#JPop" if definitions[chart_id]["genre"] == "jpop" else "#KPop"
                    self.assertIn("#ArtistOne", opener)
                    self.assertIn(genre_tag, opener)
                    if spec.get("as_of"):
                        as_of, _, desc = desc.partition("\n\n")
                        self.assertEqual(as_of, youtube_upload.views_as_of_line(target))
                    self.assertNotIn("Views as of", desc)
                    if spec.get("empty"):
                        self.assertEqual(intro, "")
                        self.assertTrue(desc.startswith("0:00 "))
                    else:
                        self.assertTrue(desc.startswith(intro))
                        for phrase in spec["must_include"]:
                            self.assertIn(phrase, intro)
                        for phrase in spec["must_exclude"]:
                            self.assertNotIn(phrase, intro)

        self.assertEqual(youtube_upload.default_chart_description_intro(None, None), "")
        self.assertEqual(
            youtube_upload.default_chart_description_intro("custom", {"ranked": True}),
            "",
        )
        self.assertEqual(
            youtube_upload.default_chart_description_intro(
                "custom_cpop", {"ranked": True, "genre": "cpop", "metric": "cumulative"},
            ),
            "",
        )


class TitleEditionStripperAndMovementTest(unittest.TestCase):
    def test_strips_upload_edition_live_and_language_tags_while_keeping_remixes(self):
        cases = [
            ("OMG (Performance ver.1)", "OMG"),
            ("Hype Boy (Performance ver.1)", "Hype Boy"),
            ("Growl (으르렁) (Korean Ver.)", "Growl (으르렁)"),
            ("The Boys (KOR Ver.)", "The Boys"),
            ("Don't Know What To Do (MOVING VER.)", "Don't Know What To Do"),
            ("Forever Young (MOVING VER.)", "Forever Young"),
            ("Go Go (고민보다 GO) (Halloween ver.)", "Go Go (고민보다 GO)"),
            ("Typa Girl (Live at Coachella 2023)", "Typa Girl"),
            ('Kiss and Make Up (BLACKPINK ARENA TOUR 2018 "SPECIAL FINAL IN KYOCERA DOME OSAKA")', "Kiss and Make Up"),
            # Preserved genuine remixes, features, and official song subtitles:
            ("MIC Drop (Steve Aoki Remix)", "MIC Drop (Steve Aoki Remix)"),
            ("Savage Love (Laxed - Siren Beat) [BTS Remix]", "Savage Love (Laxed - Siren Beat) [BTS Remix]"),
            ("Yet To Come (The Most Beautiful Moment)", "Yet To Come (The Most Beautiful Moment)"),
            ("UNFORGIVEN (feat. Nile Rodgers)", "UNFORGIVEN (feat. Nile Rodgers)"),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(title_cleaner.format_bilingual_name(raw, is_title=True), expected)

    def test_outlier_mutator_is_removed(self):
        self.assertFalse(hasattr(chart_state, "validate_chart_outliers"))


if __name__ == "__main__":
    unittest.main()
