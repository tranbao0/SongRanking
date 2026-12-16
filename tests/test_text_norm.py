import unicodedata
import unittest

from . import context  # noqa: F401  (puts src/ on sys.path)

from shared import text_norm
from shared.text_norm import normalize_text


class NormalizeTextTest(unittest.TestCase):
    def test_folds_math_alphanumeric_and_letterlike_font_variants(self):
        cases = (
            ("𝑴𝒚 𝑺𝒂𝒏𝒕𝒂", "My Santa"),
            ("HYOLYN (효린) ‘𝑴𝒚 𝑺𝒂𝒏𝒕𝒂’ Live Clip", "HYOLYN (효린) ‘My Santa’ Live Clip"),
            ("𝗝𝗔𝗬 𝗕 - 𝗔𝗿𝗰𝗵𝗶𝘃𝗲 𝟭: [𝗥𝗼𝗮𝗱 𝗥𝘂𝗻𝗻𝗲𝗿]", "JAY B - Archive 1: [Road Runner]"),
            ("[𝓣𝓱𝓮 𝓒𝓵𝓪𝓼𝓼𝓲𝓬]", "[The Classic]"),
            ("ℒℴ𝓋ℯ ℳ𝒶ℊ𝒾𝒸 ℎ", "Love Magic h"),
        )
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(normalize_text(raw), expected)

    def test_folds_fullwidth_halfwidth_small_and_enclosed_compatibility_chars(self):
        cases = (
            ("［M/V］Rocket Punch 'Bubble Up！'｜Stage（black）＆Live", "[M/V]Rocket Punch 'Bubble Up!'|Stage(black)&Live"),
            ("WON(￦) & ONLY", "WON(₩) & ONLY"),
            ("Special Performance Movie (｢ABEMA｣ OA)", "Special Performance Movie (「ABEMA」 OA)"),
            ("🄰🄱🄲 ⒶⒷⒸ 🄛🄞🄥🄔 ﹙test﹚", "ABC ABC (L)(O)(V)(E) (test)"),
            ("ｶﾞｰﾙｽﾞ ﾊﾟｰﾃｨｰ", "ガールズ パーティー"),
        )
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(normalize_text(raw), expected)

    def test_normalizes_non_ascii_spaces_and_strips_invisible_format_and_variation_selectors(self):
        cases = (
            ("KARA - 「マンマミーア！」Music\u3000Video", "KARA - 「マンマミーア!」Music Video"),
            ("NCT 127\xa0'Wakey-Wakey'\xa0MV", "NCT 127 'Wakey-Wakey' MV"),
            ("\u200b[BANGTAN BOMB] \u200b'\u200bFAKE LOVE' @ITZY\u200b", "[BANGTAN BOMB] 'FAKE LOVE' @ITZY"),
            ("2AM \"Can't Let\ufeff You Go\" MV\u202c", "2AM \"Can't Let You Go\" MV"),
            ("\u202aWOOYOUNG\u2060\u00ad", "WOOYOUNG"),
            ("ILLIT 'paw, paw!' | PRESS START♥\ufe0e ENCORE☀️\ufe0f", "ILLIT 'paw, paw!' | PRESS START♥ ENCORE☀"),
            ("BASKETBALL VER.⛹\ufe0f\u200d♂\ufe0f🏀", "BASKETBALL VER.⛹♂🏀"),
        )
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(normalize_text(raw), expected)

    def test_preserves_hangul_jamo_nfc_composition_and_supported_symbols(self):
        nfd_hangul = unicodedata.normalize("NFD", "한글 공식 뮤비")
        nfd_accent = "ROSE\u0301 & Bruno Mars"
        self.assertEqual(normalize_text(nfd_hangul), "한글 공식 뮤비")
        self.assertEqual(normalize_text(nfd_accent), "ROSÉ & Bruno Mars")

        preserved = (
            "CLOSE YOUR EYES ‘ㅠ’ Live Clip",
            "박재범 'ㅎㄷㄷ Put 'Em Up' ㅋㅋ ㅠㅠ",
            "[Thank you for L.O.ㅅ.E] NU'EST",
            "오마이걸 'CLOSER' Stage Videoㅣ2025 CONCERT",
            "j-hope 'What if…' Visualizer",
            "Brand™ 2² H₂O 360º 11˚ LV Ⅱ Ⅲ Ⅳ Ⅴ ♡ ☆ ♪ ♥",
            "RAIN STAR *:・ﾟ(별비그대 *:・ﾟ)",
        )
        for text in preserved:
            with self.subTest(text=text):
                self.assertEqual(normalize_text(text), text)

    def test_collapses_each_line_break_run_and_its_adjacent_spaces_into_one_space(self):
        cases = (
            ("Beautiful Criminals\r(아름다운 범죄)", "Beautiful Criminals (아름다운 범죄)"),
            ("Beautiful Criminals\n(아름다운 범죄)", "Beautiful Criminals (아름다운 범죄)"),
            ("Beautiful Criminals\r\n(아름다운 범죄)", "Beautiful Criminals (아름다운 범죄)"),
            ("[M/V] PARK JI HOON(박지훈) - 360\r (Performance ver.)", "[M/V] PARK JI HOON(박지훈) - 360 (Performance ver.)"),
            ("Siha(시하) - I Don`t Want to Cry\n\r\n \r(Live Clip)", "Siha(시하) - I Don`t Want to Cry (Live Clip)"),
            ("ＳＴｉ　\r\n스티", "STi 스티"),
            ("360\r (Performance ver.)", "360 (Performance ver.)"),
            ("Love\r\nShot", "Love Shot"),
            ("Love \t\n\r\n\tShot", "Love Shot"),
            ("\r\nLove Shot\n", " Love Shot "),
            ("A\x1cB\x1dC\x1eD\x85E F", "A B C D E F"),
        )
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(normalize_text(raw), expected)

    def test_keeps_other_whitespace_and_line_break_free_ascii_unchanged(self):
        for text in ("Plain ASCII Title", "Tab\tSeparated", "Two  Spaces", "VT\x0bFF\x0c", "Line Separator"):
            with self.subTest(text=text):
                self.assertEqual(normalize_text(text), text)

    def test_is_idempotent(self):
        samples = (
            "",
            "Plain ASCII Title",
            "360\r (Performance ver.)\r\n",
            "Beautiful Criminals\r\n\n(아름다운 범죄)",
            "HYOLYN (효린) ‘𝑴𝒚 𝑺𝒂𝒏𝒕𝒂’ Live Clip\u200b",
            "［M/V］\xa0‘첫눈처럼’｜규현 [𝓣𝓱𝓮 𝓒𝓵𝓪𝓼𝓼𝓲𝓬] ｢OA｣",
            "박재범 'ㅎㄷㄷ' ㅋㅋ ㅠㅠ … ™ ² ˚",
        )
        for sample in samples:
            once = normalize_text(sample)
            self.assertEqual(normalize_text(once), once)

    def test_format_act_display_name_uppercases_and_normalizes_for_display(self):
        cases = (
            ("aespa", "AESPA"),
            ("Itzy", "ITZY"),
            ("Le Sserafim", "LE SSERAFIM"),
            ("Stray Kids", "STRAY KIDS"),
            ("Tomorrow X Together", "TOMORROW X TOGETHER"),
            ("Iz*One", "IZ*ONE"),
            ("fromis_9", "FROMIS_9"),
            ("  𝑯𝒚𝒐𝒍𝒚𝒏\u200b  ", "HYOLYN"),
            ("ROSE\u0301", "ROSÉ"),
            ("페퍼톤스", "페퍼톤스"),
            ("", ""),
            (None, ""),
        )
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(text_norm.format_act_display_name(raw), expected)


if __name__ == "__main__":
    unittest.main()
