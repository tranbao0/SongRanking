"""
Every label release marker must mean the same thing to every title consumer:
admission, video kind, song grouping keys, and display-title cleaning.
"""

import unittest

from . import context

from registry.song_grouping import event_song_core, normalize_title
from shared import mv_filter
from shared.title_cleaner import strip_edition_tags

_MARKER_KINDS = {
    "track video": "mv",
    "track film": "mv",
    "skz-player": "mv",
    "skz-record": "mv",
    "special video": "mv",
    "visual artwork": "visualizer",
    "rec. full": "live_clip",
}
_SONG_TITLE = "WayV 'Good Life'"
_MV_TITLE = f"{_SONG_TITLE} MV"


def _shapes(marker: str) -> list[str]:
    shapes = []
    for label in (marker.title(), marker.upper()):
        if marker == mv_filter.STUDIO_RECORDING_MARKER:
            shapes += [f"[{label}] {_SONG_TITLE}", f"{_SONG_TITLE} [{label}]"]
        else:
            shapes += [
                f"{_SONG_TITLE} {label}",
                f"{_SONG_TITLE} ({label})",
                f"[{label}] {_SONG_TITLE}",
                f"{_SONG_TITLE} Official {label}",
                f"{_SONG_TITLE} (Official {label})",
            ]
    return shapes


class ReleaseMarkerConsumersTest(unittest.TestCase):
    def test_every_marker_has_a_kind(self):
        self.assertEqual(set(mv_filter.RELEASE_MARKERS), set(_MARKER_KINDS))

    def test_every_marker_shape_is_admitted_with_its_kind(self):
        for marker in mv_filter.RELEASE_MARKERS:
            for title in _shapes(marker):
                with self.subTest(title=title):
                    self.assertFalse(mv_filter.is_blocked_title(title))
                    self.assertEqual(mv_filter.video_kind(title), _MARKER_KINDS[marker])

    def test_every_marker_shape_groups_with_the_mv(self):
        mv_core = event_song_core(_MV_TITLE)[0]
        mv_key = normalize_title(_MV_TITLE)
        self.assertIsNotNone(mv_core)
        for marker in mv_filter.RELEASE_MARKERS:
            for title in _shapes(marker):
                with self.subTest(title=title):
                    self.assertEqual(event_song_core(title)[0], mv_core)
                    self.assertEqual(normalize_title(title), mv_key)

    def test_every_marker_tag_is_cleaned_from_display_titles(self):
        for marker in mv_filter.RELEASE_MARKERS:
            for label in (marker.title(), marker.upper()):
                for tag in (f"({label})", f"[{label}]", f"(Official {label})"):
                    with self.subTest(tag=tag):
                        self.assertEqual(strip_edition_tags(f"Good Life {tag}"), "Good Life")

    def test_concert_release_videos_are_stages(self):
        for title in [
            "SUPER JUNIOR 슈퍼주니어 'Celebrate' Special Video @SUPER SHOW 9 : ROAD in MANILA",
            "Dragon Pony (드래곤포니) 'Waste (TAIPEI ver.)' Special Video | 1st Concert 'Not Out' in TAIPEI",
            "KEY 키 'Easy' Special Video @G.O.A.T. (Greatest Of All Time) IN THE KEYLAND",
            "xikers(싸이커스) - 'Run' Special Video in xikers WORLD TOUR [TRICKY HOUSE : FIRST ENCOUNTER]",
        ]:
            with self.subTest(title=title):
                self.assertEqual(mv_filter.video_kind(title), "stage")


if __name__ == "__main__":
    unittest.main()
