import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from . import context  # noqa: F401
import charts
from render import chart_state, thumbnail


def song(rank, video_id, *, last_rank="", entry="", release="2012.07.15"):
    return {
        "rank": str(rank),
        "title": f"Song {video_id}",
        "artist": "Artist",
        "url": f"https://www.youtube.com/watch?v={video_id}",
        "last_rank": str(last_rank),
        "_entry_type": entry,
        "_meta": {"views": 1_000_000_000 - rank, "release_date": release},
    }


def solid_chart(*extra):
    """A Top 30 chart whose #1 held its rank and whose other songs held theirs too."""
    rows = [song(r, f"song{r:07d}", last_rank=r) for r in range(1, 31)]
    for row in extra:
        rows[int(row["rank"]) - 1] = row
    return rows


class HeroMediaMixin:
    def pick(self, rows, *, media=None, dynamic=True, prior_hero="", current_hero=""):
        image = Image.new("RGB", (16, 9))

        def find(url, video_id=None, clip_paths=None):
            return f"{video_id}.mp4" if media is None or video_id in media else None

        with mock.patch.object(thumbnail, "find_local_clip", side_effect=find), \
             mock.patch.object(thumbnail, "extract_best_frame", return_value=image), \
             contextlib.redirect_stdout(io.StringIO()):
            return thumbnail.resolve_hero(
                rows,
                dynamic=dynamic,
                prior_hero=prior_hero,
                current_hero=current_hero,
                allow_remote=False,
            )


class DynamicHeroTest(HeroMediaMixin, unittest.TestCase):

    def test_new_number_one_wins(self):
        rows = solid_chart(
            song(1, "newtop00001", last_rank=2),
            song(2, "oldtop00001", last_rank=1, entry="highest_increase"),
        )
        hero = self.pick(rows)
        self.assertEqual((hero.song["_video_id"], hero.reason), ("newtop00001", "new #1"))

    def test_highest_increase_beats_solidified_number_one(self):
        rows = solid_chart(
            song(2, "jumper00001", last_rank=6, entry="highest_jump"),
            song(3, "gainer00001", last_rank=3, entry="highest_increase"),
        )
        hero = self.pick(rows)
        self.assertEqual((hero.song["_video_id"], hero.reason), ("gainer00001", "highest increase"))

    def test_highest_jump_follows_when_no_increase(self):
        rows = solid_chart(song(5, "jumper00001", last_rank=12, entry="highest_jump"))
        hero = self.pick(rows)
        self.assertEqual((hero.song["_video_id"], hero.reason), ("jumper00001", "highest jump"))

    def test_highest_ranked_entry_follows_movers(self):
        rows = solid_chart(
            song(4, "newent00001", entry="new_entry"),
            song(9, "reentr00001", entry="re_entry"),
        )
        hero = self.pick(rows)
        self.assertEqual((hero.song["_video_id"], hero.reason), ("newent00001", "new entry"))

    def test_debut_all_time_chart_picks_newest_release_in_top_25(self):
        rows = [song(r, f"song{r:07d}", release=f"2015.01.{r:02d}") for r in range(1, 31)]
        rows[11] = song(12, "fresh000001", release="2026.11.20")
        rows[29] = song(30, "outside0001", release="2026.12.01")
        hero = self.pick(rows)
        self.assertEqual((hero.song["_video_id"], hero.reason), ("fresh000001", "newest in Top 25"))

    def test_prior_hero_is_not_repeated_when_another_candidate_exists(self):
        rows = solid_chart(
            song(3, "gainer00001", last_rank=3, entry="highest_increase"),
            song(6, "jumper00001", last_rank=9, entry="highest_jump"),
        )
        hero = self.pick(rows, prior_hero="gainer00001")
        self.assertEqual((hero.song["_video_id"], hero.reason), ("jumper00001", "highest jump"))

        only_prior = self.pick(rows, prior_hero="gainer00001", media={"gainer00001"})
        self.assertEqual(only_prior.song["_video_id"], "gainer00001")

    def test_new_number_one_wins_even_when_it_was_the_prior_hero(self):
        rows = solid_chart(song(1, "newtop00001", last_rank=2), song(2, "oldtop00001", last_rank=1))
        hero = self.pick(rows, prior_hero="newtop00001")
        self.assertEqual((hero.song["_video_id"], hero.reason), ("newtop00001", "new #1"))

    def test_recorded_hero_of_the_same_episode_is_kept(self):
        rows = solid_chart(song(3, "gainer00001", last_rank=3, entry="highest_increase"))
        hero = self.pick(rows, current_hero="song0000007")
        self.assertEqual((hero.song["_video_id"], hero.reason), ("song0000007", "recorded hero"))

    def test_missing_media_falls_down_the_list(self):
        rows = solid_chart(
            song(3, "gainer00001", last_rank=3, entry="highest_increase"),
            song(6, "jumper00001", last_rank=9, entry="highest_jump"),
        )
        hero = self.pick(rows, media={"jumper00001", "song0000001"})
        self.assertEqual(hero.song["_video_id"], "jumper00001")

        top_only = self.pick(rows, media={"song0000001"})
        self.assertEqual((top_only.song["_video_id"], top_only.reason), ("song0000001", "#1"))

    def test_top_mode_picks_number_one_over_movers(self):
        rows = solid_chart(song(3, "gainer00001", last_rank=3, entry="highest_increase"))
        hero = self.pick(rows, dynamic=False)
        self.assertEqual((hero.song["_video_id"], hero.reason), ("song0000001", "#1"))


class ThumbnailHeroConfigTest(unittest.TestCase):

    def test_dynamic_defaults_only_on_ranked_all_time_cumulative_charts(self):
        modes = {name: charts.load_definition(name)["thumbnail_hero"] for name in (
            "kpop_alltime", "jpop_alltime", "kpop_weekly_gainers", "kpop_new_week",
            "kpop_released_today", "kpop_top_year", "kpop_songs_of_year", "kpop_newest",
        )}
        self.assertEqual({n for n, m in modes.items() if m == "dynamic"}, {"kpop_alltime", "jpop_alltime"})
        self.assertEqual(charts.load_definition("unknown_chart", allow_unknown=True).get("thumbnail_hero"), None)

    def test_thumbnail_hero_setting_overrides_default_and_rejects_other_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "charts.yaml"
            path.write_text(
                "- {name: fixed, genre: kpop, metric: cumulative, window_days: null, limit: 10, thumbnail_hero: top}\n"
                "- {name: bad, genre: kpop, metric: cumulative, window_days: null, limit: 10, thumbnail_hero: first}\n",
                encoding="utf-8",
            )
            with mock.patch.object(charts, "CHARTS_FILE", path):
                self.assertEqual(charts.load_definition("fixed")["thumbnail_hero"], "top")
                with self.assertRaises(ValueError):
                    charts.load_definition("bad")


class ThumbnailHeroStateTest(unittest.TestCase):

    def test_save_run_state_records_one_hero_and_keeps_it_when_none_is_given(self):
        songs = [
            {**song(r, f"song{r:07d}"), "_meta": {"views": 100 - r, "release_date": "2012.07.15", "years_on_chart": 1}}
            for r in (1, 2, 3)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = str(Path(tmp) / "chart.csv")
            chart_state.save_run_state(songs, csv_path, thumbnail_hero=(songs[1]["url"], "2026-11-08"))
            self.assertEqual(chart_state.load_thumbnail_hero(csv_path), (songs[1]["url"], "2026-11-08"))

            chart_state.save_run_state(songs, csv_path, thumbnail_hero=(songs[2]["url"], "2026-12-08"))
            with open(csv_path, newline="", encoding="utf-8") as handle:
                marks = [row["thumbnail_hero"] for row in csv.DictReader(handle)]
            self.assertEqual(marks, ["", "", "2026-12-08"])

            chart_state.save_run_state(songs, csv_path)
            self.assertEqual(chart_state.load_thumbnail_hero(csv_path), (songs[2]["url"], "2026-12-08"))


if __name__ == "__main__":
    unittest.main()
