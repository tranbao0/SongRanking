import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

from . import context  # noqa: F401
import charts
from render import face_detect, thumbnail


def row(rank, video_id):
    return {"rank": str(rank), "title": f"Song {rank}", "artist": "Artist",
            "url": f"https://www.youtube.com/watch?v={video_id}", "last_views": str(10_000 - rank)}


ROWS = [row(1, "faceless001"), row(2, "animated001"), row(3, "cleanface01"), row(4, "cleanface02")]


def portrait(quality, single=True):
    return thumbnail.HeroPortrait((800.0, 100.0, 1000.0, 400.0), single, quality, 40.0, 2.0, 0.0)


def noisy_frame(seed=0):
    rng = np.random.default_rng(seed)
    pixels = rng.normal(90, 12, (720, 1280, 3)).clip(0, 255).astype(np.uint8)
    return Image.fromarray(pixels)


def captioned(img, *, glyphs=7, top=40, right=1240):
    """Draw a corner-logo style line of white block letters, each with a dark counter."""
    out = img.copy()
    draw = ImageDraw.Draw(out)
    width, height, gap = 26, 40, 10
    x = right - glyphs * (width + gap)
    for _ in range(glyphs):
        draw.rectangle((x, top, x + width, top + height), fill=(245, 245, 245))
        draw.rectangle((x + 8, top + 10, x + width - 8, top + height - 10), fill=(40, 40, 40))
        x += width + gap
    return out


class OverlayTextTest(unittest.TestCase):

    def glyphs(self, img):
        with mock.patch.object(face_detect, "available", return_value=False):
            return thumbnail.hero_overlay_glyphs(img)

    def test_corner_logo_text_is_overlay_text(self):
        self.assertGreaterEqual(self.glyphs(captioned(noisy_frame())), thumbnail.HERO_TEXT_MIN_GLYPHS)

    def test_bottom_caption_is_overlay_text(self):
        self.assertGreaterEqual(self.glyphs(captioned(noisy_frame(), glyphs=9, top=600, right=1150)),
                                thumbnail.HERO_TEXT_MIN_GLYPHS)

    def test_plain_footage_has_no_overlay_text(self):
        self.assertEqual(self.glyphs(noisy_frame()), 0)

    def test_short_words_and_text_on_a_slant_are_not_overlay_text(self):
        self.assertLess(self.glyphs(captioned(noisy_frame(), glyphs=2)), thumbnail.HERO_TEXT_MIN_GLYPHS)
        slanted = noisy_frame()
        draw = ImageDraw.Draw(slanted)
        for i in range(7):
            x, y = 700 + 36 * i, 100 + 24 * i
            draw.rectangle((x, y, x + 26, y + 40), fill=(245, 245, 245))
            draw.rectangle((x + 8, y + 10, x + 18, y + 30), fill=(40, 40, 40))
        self.assertLess(self.glyphs(slanted), thumbnail.HERO_TEXT_MIN_GLYPHS)

    def test_text_on_the_hero_face_does_not_count(self):
        img = captioned(noisy_frame(), top=300, right=1000)
        with mock.patch.object(face_detect, "available", return_value=False):
            face = thumbnail.HeroPortrait((700.0, 250.0, 1010.0, 400.0), True, 0.9, 40.0, 2.0, 0.0)
            self.assertEqual(thumbnail.hero_overlay_glyphs(img, face), 0)

    def test_frame_key_ranks_clean_frames_first_inside_a_face_rank(self):
        clean = thumbnail._hero_frame_key(10.0, portrait(0.6))
        overlaid = thumbnail._hero_frame_key(10.0, portrait(0.9), overlay=True)
        crowded = thumbnail._hero_frame_key(10.0, portrait(0.9, single=False))
        self.assertGreater(clean, overlaid)
        self.assertGreater(overlaid, crowded)


class CleanHeroTest(unittest.TestCase):
    """Golden case: #1 has no face, #2 is a weak single face with overlay text, #3 is a clean portrait."""

    def pick(self, frames, rows=ROWS, **kwargs):
        """`frames` maps video IDs to `(portrait, overlay glyphs)` for their clip's best frame."""
        images = {vid: Image.new("RGB", (16, 9), (i, i, i)) for i, vid in enumerate(frames, start=1)}
        by_color = {images[vid].getpixel((0, 0)): value for vid, value in frames.items()}

        def find(url, video_id=None, clip_paths=None):
            return f"{video_id}.mp4" if video_id in frames else None

        with mock.patch.object(thumbnail, "find_local_clip", side_effect=find), \
             mock.patch.object(thumbnail, "extract_best_frame", side_effect=lambda path: images[path[:-4]]), \
             mock.patch.object(thumbnail, "hero_portrait", side_effect=lambda img: by_color[img.getpixel((0, 0))][0]), \
             mock.patch.object(thumbnail, "hero_overlay_glyphs",
                               side_effect=lambda img, p=None: by_color[img.getpixel((0, 0))][1]), \
             mock.patch.object(face_detect, "available", return_value=True), \
             contextlib.redirect_stdout(io.StringIO()):
            return thumbnail.resolve_hero(rows, allow_remote=False, **kwargs)

    GOLDEN = {
        "faceless001": (None, 0),
        "animated001": (portrait(0.47), 9),
        "cleanface01": (portrait(0.83), 0),
        "cleanface02": (portrait(0.86), 0),
    }

    def test_weak_overlaid_single_face_gives_way_to_the_next_clean_portrait(self):
        # The animated song is the first single focused face, the rule that picked it before.
        self.assertTrue(self.GOLDEN["animated001"][0].single)
        hero = self.pick(self.GOLDEN)
        self.assertEqual((hero.song["_video_id"], hero.reason), ("cleanface01", "#3 by views, first with a single focused face"))

    def test_overlay_text_alone_skips_a_strong_portrait(self):
        hero = self.pick(dict(self.GOLDEN, animated001=(portrait(0.9), 22)))
        self.assertEqual(hero.song["_video_id"], "cleanface01")

    def test_low_quality_alone_skips_a_portrait(self):
        hero = self.pick(dict(self.GOLDEN, animated001=(portrait(0.47), 0)))
        self.assertEqual(hero.song["_video_id"], "cleanface01")

    def test_clean_number_one_stays_the_hero(self):
        hero = self.pick(dict(self.GOLDEN, faceless001=(portrait(0.7), 0)))
        self.assertEqual((hero.song["_video_id"], hero.reason), ("faceless001", "#1"))

    def test_first_single_face_stays_the_hero_when_none_is_clean(self):
        frames = dict(self.GOLDEN, cleanface01=(portrait(0.5), 0), cleanface02=(portrait(0.9), 6))
        hero = self.pick(frames)
        self.assertEqual((hero.song["_video_id"], hero.reason),
                         ("animated001", "#2 by views, first with a single focused face, none clean"))

    def test_fixed_hero_wins_over_the_auto_pick(self):
        hero = self.pick(self.GOLDEN, hero_video_id="cleanface02")
        self.assertEqual((hero.song["_video_id"], hero.reason), ("cleanface02", thumbnail.CHART_HERO_REASON))

    def test_excluded_videos_are_never_the_hero(self):
        hero = self.pick(self.GOLDEN, hero_exclude=["cleanface01"])
        self.assertEqual(hero.song["_video_id"], "cleanface02")

    def test_fixed_hero_must_be_a_chart_song_with_an_image(self):
        with self.assertRaisesRegex(ValueError, "not a song of this chart"):
            self.pick(self.GOLDEN, hero_video_id="elsewhere01")
        with self.assertRaisesRegex(ValueError, "no clip or thumbnail image"):
            self.pick({"faceless001": (None, 0)}, hero_video_id="cleanface02")
        with self.assertRaisesRegex(ValueError, "exclude list"):
            self.pick(self.GOLDEN, hero_video_id="cleanface02", hero_exclude=["cleanface02"])

    def test_chart_settings_apply_and_arguments_win(self):
        definition = {"name": "chart", "thumbnail_hero_video_id": "cleanface02", "thumbnail_hero_exclude": ["cleanface01"]}
        with mock.patch.object(charts, "load_definition", return_value=definition):
            from_chart = self.pick(self.GOLDEN, chart_name="chart")
            from_args = self.pick(self.GOLDEN, chart_name="chart", hero_video_id="", hero_exclude=[])
            exclude_arg = self.pick(self.GOLDEN, chart_name="chart", hero_video_id="", hero_exclude=["cleanface02"])
        self.assertEqual(from_chart.song["_video_id"], "cleanface02")
        self.assertEqual(from_args.song["_video_id"], "cleanface01")
        self.assertEqual(exclude_arg.song["_video_id"], "cleanface01")

    def test_explicit_hero_drops_the_chart_exclude_list(self):
        definition = {"name": "chart", "thumbnail_hero_exclude": ["cleanface01"]}
        with mock.patch.object(charts, "load_definition", return_value=definition):
            hero = self.pick(self.GOLDEN, chart_name="chart", hero_video_id="cleanface01")
        self.assertEqual((hero.song["_video_id"], hero.reason), ("cleanface01", thumbnail.CHART_HERO_REASON))

    def test_explicit_exclude_drops_the_chart_fixed_hero_it_names(self):
        definition = {"name": "chart", "thumbnail_hero_video_id": "cleanface01"}
        with mock.patch.object(charts, "load_definition", return_value=definition):
            excluded = self.pick(self.GOLDEN, chart_name="chart", hero_exclude=["cleanface01"])
            other = self.pick(self.GOLDEN, chart_name="chart", hero_exclude=["cleanface02"])
        self.assertEqual(excluded.song["_video_id"], "cleanface02")
        self.assertNotEqual(excluded.reason, thumbnail.CHART_HERO_REASON)
        self.assertEqual((other.song["_video_id"], other.reason), ("cleanface01", thumbnail.CHART_HERO_REASON))

    def test_explicit_hero_in_the_explicit_exclude_list_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "exclude list"):
            self.pick(self.GOLDEN, hero_video_id="cleanface02", hero_exclude=["cleanface01", "cleanface02"])

    def test_bad_hero_arguments_are_rejected(self):
        cases = [
            {"hero_video_id": 12345},
            {"hero_video_id": True},
            {"hero_video_id": "https://youtu.be/cleanface01"},
            {"hero_video_id": " cleanface01"},
            {"hero_exclude": 123},
            {"hero_exclude": "cleanface01"},
            {"hero_exclude": "abc"},
            {"hero_exclude": [""]},
            {"hero_exclude": [12345678901]},
            {"hero_exclude": ["bad id"]},
        ]
        for kwargs in cases:
            with self.subTest(**kwargs), self.assertRaisesRegex(ValueError, "YouTube video id"):
                self.pick(self.GOLDEN, **kwargs)

    def test_dynamic_charts_skip_excluded_videos_and_honor_the_fixed_hero(self):
        hero = self.pick(self.GOLDEN, dynamic=True, hero_exclude=["cleanface01"])
        self.assertEqual(hero.song["_video_id"], "cleanface02")
        fixed = self.pick(self.GOLDEN, dynamic=True, current_hero="cleanface01", hero_video_id="animated001")
        self.assertEqual(fixed.song["_video_id"], "animated001")


class HeroSettingValidationTest(unittest.TestCase):

    def load(self, extra):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "charts.yaml"
            path.write_text(
                "- name: test_chart\n  genre: kpop\n  metric: cumulative\n  window_days: null\n  limit: 10\n" + extra,
                encoding="utf-8",
            )
            with mock.patch.object(charts, "CHARTS_FILE", path):
                return charts.load_definition("test_chart")

    def test_valid_settings_load(self):
        definition = self.load("  thumbnail_hero_video_id: i0p1bmr0EmE\n  thumbnail_hero_exclude: [yebNIHKAC4A]\n")
        self.assertEqual(definition["thumbnail_hero_video_id"], "i0p1bmr0EmE")
        self.assertEqual(definition["thumbnail_hero_exclude"], ["yebNIHKAC4A"])

    def test_invalid_settings_are_rejected(self):
        for extra, message in (
            ("  thumbnail_hero_video_id: https://youtu.be/i0p1bmr0EmE\n", "thumbnail_hero_video_id"),
            ("  thumbnail_hero_video_id: 12345\n", "thumbnail_hero_video_id"),
            ("  thumbnail_hero_exclude: yebNIHKAC4A\n", "thumbnail_hero_exclude"),
            ("  thumbnail_hero_exclude: [short]\n", "thumbnail_hero_exclude"),
            ("  thumbnail_hero_video_id: i0p1bmr0EmE\n  thumbnail_hero_exclude: [i0p1bmr0EmE]\n", "lists the"),
        ):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, message):
                self.load(extra)

    def test_every_chart_definition_loads(self):
        import yaml
        for entry in yaml.safe_load(charts.CHARTS_FILE.read_text(encoding="utf-8")):
            charts.load_definition(entry["name"])


if __name__ == "__main__":
    unittest.main()
