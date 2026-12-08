"""
Guards the official Korean broadcast and live-stage channels in
kpop_manual.yaml. They are attach-only sources: their uploads only join
songs that already exist, and only for confirmed artists.
"""

import unittest

from . import context  # noqa: F401

from registry import discovery
from shared.mv_filter import is_blocked_title
from shared.text_norm import normalize_text

BROADCAST_CHANNELS = {
    "UCK1sVuXaDvJeNwl9noN5nOA": "KBS Entertain",
    "UC5BMQOsAB8hKUyHu9KI6yig": "KBS WORLD TV",
    "UCeLPm9yH_a_QH8n6445G-Ow": "KBS Kpop",
    "UCmjNKt6kITwaZTqvWuaSPLg": "SBS Entertainment",
    "UCS_hnpJLQTvBkqALgapi_4g": "SBS KPOP",
    "UCoRXPcv8XK5fAplLbk9PTww": "THE K-POP",
    "UCiBr0bK06imaMbLc8sAEz0A": "MBCentertainment",
    "UCe52oeb7Xv_KaJsEzcKXJJg": "MBCkpop",
    "UC70u2e8gK14R7QfFs7ehNDw": "MBC WORLD",
    "UCPde4guD9yFBRzkxk2PatoA": "ALL THE K-POP",
    "UCbD8EppRX3ZwJSou-TVo90A": "Mnet K-POP",
    "UCTQVIXvcHrR9jYoJ6qaBAow": "M2",
    "UC_6zPf4uuteHFFctnQtEaXQ": "ARIRANG K-POP",
    "UCqq-ovGE01ErlXakPihhKDA": "1theK Originals",
    "UCkt5auxw8j76wvEuH4u-JJg": "1theK Live",
}


class BroadcastChannelRegistryTest(unittest.TestCase):
    def setUp(self):
        self.manual = {e["channel_id"]: e for e in discovery._manual_channels("kpop")}
        self.attach_only = discovery.attach_only_channel_ids("kpop")

    def test_official_broadcast_and_live_stage_channels_are_attach_only(self):
        for channel_id, name in BROADCAST_CHANNELS.items():
            with self.subTest(channel=name):
                self.assertIn(channel_id, self.manual)
                self.assertIn(channel_id, self.attach_only)

    def test_attach_only_channels_only_admit_confirmed_artists(self):
        for channel_id in self.attach_only:
            entry = self.manual[channel_id]
            with self.subTest(channel=entry["display_name"]):
                self.assertTrue(entry["is_shared"])
                self.assertTrue(entry["require_confirmed_artist"])
                self.assertFalse(entry["open_distributor"])


class BroadcastUploadTitleTest(unittest.TestCase):
    BLOCKED = [
        "[리액션캠] 화사 + 박정민 - Good Goodbye 축하공연 [제46회 청룡영화상 시상식] | KBS 방송",
        "[리액션캠] 화사 + 박정민 - Good Goodbye [Music Bank] | KBS 방송",
        "[Fancam/Clean] KIIRAS - OVER U | Show Champion | EP.621 | 12/02/26",
        "[Fancam/Clean] KIIRAS - OVER U | Show! MusicCore | aired on MBC261205",
        "[덕질캡처용♥CLEAN] KEYVITUP (키빗업) - NAGARI l Show Champion l EP.621 l 261202",
    ]
    ADMITTED = [
        "ILLIT - You’re Under Arrest | Show! MusicCore | aired on MBC261205 #ILLIT",
        "POW ‘Love Again’ LIVE CLIP | [Pocket Soundtrack]",
    ]

    def test_reaction_and_clean_fancams_stay_blocked(self):
        for title in self.BLOCKED:
            with self.subTest(title=title):
                self.assertTrue(is_blocked_title(normalize_text(title), attach_only=True))

    def test_program_stages_pass_the_title_rules(self):
        for title in self.ADMITTED:
            with self.subTest(title=title):
                self.assertFalse(is_blocked_title(normalize_text(title), attach_only=True))


if __name__ == "__main__":
    unittest.main()
