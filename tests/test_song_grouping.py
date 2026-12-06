import random
import re
import unittest
from unittest import mock

from .context import make_db, add_channel, fake_gemini_assign_singles

from registry import catalog, discovery, song_grouping
from registry.song_grouping import normalize_title


def _reference_matched_artist(title, patterns):
    main = []
    credits = []
    for name, pattern in patterns:
        classified = song_grouping._classify_artist_mention(name, title, pattern)
        if classified is None:
            continue
        mention, position = classified
        group = main if mention is song_grouping._Mention.MAIN else credits
        group.append((position, -len(name), name))
    winner = min(main or credits, default=None)
    return winner[2] if winner else None


def _compile(names):
    return [(n, song_grouping.artist_pattern(n)) for n in names]


# Chosen to cover what real display_names actually contain: regex
# metacharacters, names whose first or last character isn't a word
# character, one name being a substring of another, case variation, and
# non-ASCII scripts.
_ARTIST_NAMES = [
    "BTS", "IU", "IU BAND", "(G)I-DLE", "f(x)", "IZ*ONE", "NCT 127",
    "aespa", "에스파", "TWICE", "Red Velvet", "Velvet", "PSY", "NewJeans",
    "MAMAMOO+", "100%", "ICHILLIN'",
]


class ArtistIndexTest(unittest.TestCase):
    def test_glossed_person_name_excludes_short_artist_names(self):
        index = song_grouping.build_artist_index(_compile(["JIN", "Min"]))
        self.assertIsNone(index.match("[MV] Jin Minho(진민호) _ Half(반만)"))

    def test_glossed_artist_name_requires_the_full_name(self):
        title = "NCT WISH (엔시티위시) - Steady [Lyrics]"
        for names, expected in [(["NCT"], None), (["NCT WISH", "NCT"], "NCT WISH")]:
            with self.subTest(names=names):
                index = song_grouping.build_artist_index(_compile(names))
                self.assertEqual(index.match(title), expected)

    def test_parenthetical_credit_inside_the_song_slot(self):
        title = "[MV] IU(아이유) _ eight(에잇) (Prod.&Feat. SUGA of BTS)"
        for names, expected in [(["IU", "BTS"], "IU"), (["BTS"], "BTS")]:
            with self.subTest(names=names):
                index = song_grouping.build_artist_index(_compile(names))
                self.assertEqual(index.match(title), expected)

    def test_glossed_hyphenated_subunit_mentions_base_artist(self):
        index = song_grouping.build_artist_index(_compile(["EXO"]))
        self.assertEqual(index.match("EXO-CBX (첸백시) 'Hey Mama!' MV"), "EXO")

    def test_main_artist_takes_precedence_over_quoted_song_credit(self):
        index = song_grouping.build_artist_index(_compile(["IU", "BTS"]))
        self.assertEqual(index.match("IU(아이유) 'eight' (Prod.&Feat. SUGA of BTS)"), "IU")

    def test_longer_main_artist_wins_at_the_same_position(self):
        index = song_grouping.build_artist_index(_compile(["NCT 127", "NCT"]))
        self.assertEqual(index.match("NCT 127 'Kick It'"), "NCT 127")

    def test_earliest_main_artist_wins_in_a_comma_list(self):
        for names, title, expected in [
            (["WENDY", "NINGNING", "BoA"],
             "BoA, WENDY, NINGNING '원 (Time After Time)' Stage Video", "BoA"),
            (["Bumkey", "Jooyoung", "Hyolyn"],
             "[MV] Hyolyn(효린), Bumkey(범키), Jooyoung(주영) _ Love Line", "Hyolyn"),
            (["OH MY GIRL", "ONF", "B1A4"],
             "[MV] B1A4, OH MY GIRL(오마이걸), ONF(온앤오프) _ Timing(타이밍)", "B1A4"),
        ]:
            with self.subTest(title=title):
                index = song_grouping.build_artist_index(_compile(names))
                self.assertEqual(index.match(title), expected)

    def test_earliest_main_artist_wins_in_an_ampersand_list(self):
        index = song_grouping.build_artist_index(_compile(["SUPER JUNIOR", "TVXQ!"]))
        title = "TVXQ! & SUPER JUNIOR 동방신기 & 슈퍼주니어 'Show Me Your Love' MV"
        self.assertEqual(index.match(title), "TVXQ!")

    def test_main_artist_wins_over_an_earlier_credit(self):
        index = song_grouping.build_artist_index(_compile(["NINGNING", "BoA"]))
        self.assertEqual(index.match("[feat. NINGNING] BoA 'Song'"), "BoA")

    def test_main_position_ignores_earlier_credits_and_rejected_hits(self):
        index = song_grouping.build_artist_index(_compile(["NINGNING", "BoA"]))
        for title in ("[feat. NINGNING] BoA & NINGNING 'Song'", "'NINGNING' BoA & NINGNING"):
            with self.subTest(title=title):
                self.assertEqual(index.match(title), "BoA")

    def test_glossed_person_name_does_not_set_main_position(self):
        index = song_grouping.build_artist_index(_compile(["JIN", "IU"]))
        self.assertEqual(index.match("[MV] Jin Minho(진민호), IU, JIN _ Song"), "IU")

    def test_earliest_credit_wins_when_there_is_no_main_artist(self):
        index = song_grouping.build_artist_index(_compile(["NINGNING", "BoA"]))
        self.assertEqual(index.match("Singer 'Song' (feat. BoA, NINGNING)"), "BoA")

    def test_rejected_song_slot_hit_falls_through_to_artist(self):
        index = song_grouping.build_artist_index(_compile(["Good Day", "IU"]))
        self.assertEqual(index.match("[MV] IU(아이유) _ Good Day(좋은 날)"), "IU")

    def test_quoted_song_slot_requires_a_credit(self):
        index = song_grouping.build_artist_index(_compile(["BTS"]))
        self.assertIsNone(index.match("Singer - “BTS”"))
        self.assertEqual(index.match("Singer - “Song with BTS”"), "BTS")
        self.assertEqual(index.match("Singer - “BTS” (with BTS)"), "BTS")

    def test_credit_after_a_closed_gloss_in_the_song_slot(self):
        index = song_grouping.build_artist_index(_compile(["Huh Gak", "Day6"]))
        self.assertEqual(index.match(
            "[MV] Skull(스컬) _ Your Record(오래된 엘피) (Feat. Mad Clown(매드클라운), Huh Gak(허각))"
        ), "Huh Gak")
        self.assertEqual(index.match("[MV] Singer(가수) _ Song(노래) (Feat. WONPIL(원필)(DAY6))"), "Day6")

    def test_credit_word_between_hangul_and_artist(self):
        index = song_grouping.build_artist_index(_compile(["EXO"]))
        self.assertEqual(index.match("ZHOUMI 조미 'Rewind (feat. 찬열 of EXO)' MV"), "EXO")
        self.assertEqual(index.match("[STATION] 유재석 X EXO 'Dancing King' MV"), "EXO")

    def test_apostrophe_does_not_open_a_quote(self):
        index = song_grouping.build_artist_index(_compile(["TWICE", "NCT"]))
        self.assertEqual(index.match("Let's Dance(렛츠댄스): TWICE(트와이스)_'Heart Shaker'"), "TWICE")
        self.assertEqual(index.match("[N'-56] NCT in SMTOWN OSAKA ‘빛 (Hope)’"), "NCT")

    def test_matches_reference_on_randomised_titles(self):
        rng = random.Random(20260801)
        patterns = _compile(_ARTIST_NAMES)
        index = song_grouping.build_artist_index(patterns)

        fragments = _ARTIST_NAMES + [
            "Official MV", "Dance Practice", "Supernova", "2024", "|", "-",
            "Making Film", "feat.", "그룹", "bts", "iu", "nobody",
        ]
        titles = [
            " ".join(rng.choice(fragments) for _ in range(rng.randint(1, 6)))
            for _ in range(3000)
        ]
        titles += ["", "   ", "(((", "BTSX", "XIU", "IU'S SONG", "IU-BAND"]

        for title in titles:
            with self.subTest(title=title):
                self.assertEqual(index.match(title), _reference_matched_artist(title, patterns))

    def test_prefilter_agrees_with_any_artist_mention(self):
        patterns = _compile(_ARTIST_NAMES)
        index = song_grouping.build_artist_index(patterns)
        for title in ["BTS - Dynamite", "unrelated upload", "f(x) 4 Walls",
                      "에스파 Supernova", "IZ*ONE La Vie en Rose", "", "BTSX only",
                      "Singer _ BTS", "Singer _ Song (feat. BTS)"]:
            with self.subTest(title=title):
                self.assertEqual(
                    index.match(title) is not None,
                    any(song_grouping.artist_mentioned(name, title) for name, _ in patterns),
                )

    def test_memo_returns_consistent_results(self):
        index = song_grouping.build_artist_index(_compile(_ARTIST_NAMES))
        title = "BTS - Dynamite (Official MV)"
        self.assertEqual(index.match(title), index.match(title))
        self.assertEqual(index.match(title), "BTS")

    def test_empty_index_is_falsy_and_never_matches(self):
        """Non-shared channels pass no patterns; that must stay the cheap path."""
        index = song_grouping.build_artist_index([])
        self.assertFalse(index)
        self.assertIsNone(index.match("BTS - Dynamite"))
        self.assertIsNone(index.match_performer("BTS - Dynamite"))

    def test_tracked_artist_beats_earlier_alias_while_alias_beats_credit(self):
        index = song_grouping.build_artist_index(
            _compile(["NCT 127", "Stray Kids", "TAEYONG", "NAYEON"]),
            aliases={"TAEYONG", "NAYEON"},
        )
        self.assertEqual(
            index.match("[#TAEYONG Focus] NCT 127 'Regular' Dance Practice"),
            "NCT 127",
        )
        self.assertEqual(
            index.match('NAYEON "NO PROBLEM (Feat. Felix of Stray Kids)" Band Live Clip'),
            "NAYEON",
        )
        self.assertEqual(index.match('NAYEON "POP!" M/V'), "NAYEON")

    def test_parenthesized_romanized_gloss_blocks_partial_alias_match(self):
        index = song_grouping.build_artist_index(
            _compile(["YUNA", "Kim Sung-kyu", "WJSN"]),
            aliases={"YUNA"},
        )
        self.assertIsNone(index.match("[M/V] 김유나 (KIM YUNA) - 마중"))
        self.assertEqual(index.match("김성규 (KIM SUNG KYU) '널 떠올리면' MV"), "Kim Sung-kyu")
        self.assertEqual(index.match("[MV] 우주소녀 더 블랙 (WJSN THE BLACK) - Easy"), "WJSN")

    def test_match_performer_excludes_parenthesized_and_inline_credits(self):
        index = song_grouping.build_artist_index(
            _compile(["BAEKHYUN", "EXO", "Jackson Wang", "Rescene", "IU", "Dean", "San E", "Wheesung", "SuperM"]),
            aliases={"BAEKHYUN"},
        )
        credit_only = (
            ("[MV] BOL4(볼빨간사춘기) _ Leo(나비와 고양이) (feat. BAEKHYUN(백현))", "BAEKHYUN"),
            ("ZHOUMI 조미 'Rewind (feat. 찬열 of EXO)' MV", "EXO"),
            ('BOY STORY "Too Busy (Feat. Jackson Wang(王嘉尔))" M/V', "Jackson Wang"),
            ("[MV] HANHAE(한해), Moon Se Yoon(문세윤) _ Love Again (feat. 제나 of RESCENE)", "Rescene"),
            ("[MV] 케이윌(K.will) - 가슴이 뛴다 (My heart beating) with 아이유(IU), 이준(Mblaq Joon)", "IU"),
            ("정기고(Junggigo) Feat. Zion.T, Crush, DEAN _ 일주일(247) Music Video", "Dean"),
            ('알파벳(Rphabet) Feat. San E "Black Suit" MV', "San E"),
        )
        for title, expected_credit in credit_only:
            with self.subTest(title=title):
                self.assertEqual(index.match(title), expected_credit)
                self.assertIsNone(index.match_performer(title))

        self.assertEqual(
            index.match_performer("[EN-TER key] 'Drunk-Dazed' Stage CAM - SuperM (슈퍼엠)"),
            "SuperM",
        )
        self.assertIsNone(
            index.match_performer("Come 'Jopping' with us on the day of SuperM's debut stage!"),
        )

    def test_match_performer_requires_whole_performer_name_not_partial_word_or_song_title(self):
        index = song_grouping.build_artist_index(
            _compile([
                "Min", "JIN", "Solar", "One", "Rain", "Girls Girls", "Yerin", "JIYEON",
                "Lee Jung", "Leejung", "f(x)", "NCT 127", "WayV", "Super Junior", "TAEMIN",
                "Kiss of Life", "Taeyeon", "Seventeen", "SeeYa", "WJSN",
            ]),
            aliases={"TAEMIN"},
        )
        non_matches = (
            "Min Jiwoon 민지운 'Someone' MV",
            "[STATION] KIM MIN JONG 김민종 '긴 밤 (Endless Night)' MV",
            "YOO YOUNG JIN 유영진 '...지애 (之愛) (Agape)' MV",
            "페퍼톤스(Peppertones) - SOLAR SYSTEM SUPER STARS M/V",
            "[Nizi Project Season 2] Part 2 - 3rd Stage / All For One ♬Hard Carry",
            "[Nizi Project Season 2] Part 2 - 2nd Stage / Rain Boys ♬It’s Raining",
            "[Nizi Project Season 2] Part 2 - 1st Stage / ユウ(YU) ♬Girls Girls Girls",
            'Yerin Baek "Maybe It\'s Not Our Fault" M/V',
            "ISAK N JIYEON 이삭 앤 지연 'One' MV",
            "[MV] KOTA(Ahn Jin A)(코타(안진아)) _ Jackpot(로또가 답이다)",
            "[MV] Park Hajung(박하정) (Park kunhee, Song Ha Ye Choi Min Jeong) _ I'm glad it rained",
        )
        for title in non_matches:
            with self.subTest(non_match=title):
                self.assertIsNone(index.match_performer(title))

        self.assertEqual(
            index.match_performer("TAE MIN 태민 '발걸음 (Steps)' (From KBS Drama) MV"),
            "TAEMIN",
        )
        self.assertEqual(
            index.match_performer("[MV] HA DONG QN(하동균), 이정(LEE JUNG)_I will be waiting"),
            "Lee Jung",
        )
        self.assertEqual(index.match_performer("f(x) 에프엑스 '4 Walls' MV"), "f(x)")
        self.assertEqual(index.match_performer("NCT 127 엔시티 127 '소방차 (Fire Truck)' MV"), "NCT 127")
        self.assertEqual(index.match_performer("WayV 威神V 'Love Talk' MV"), "WayV")
        self.assertEqual(index.match_performer("SUPER JUNIOR-D&E 슈퍼주니어-D&E 'B.A.D' MV"), "Super Junior")
        self.assertEqual(
            index.match_performer("[MV] Solar(솔라) (MAMAMOO(마마무)) _ EXIT"),
            "Solar",
        )
        self.assertEqual(
            index.match_performer("[MV] KISS OF LIFE _ SWEAT (Performance Video)"),
            "Kiss of Life",
        )
        self.assertEqual(
            index.match_performer("[MV] 태연 (TAEYEON)_ 만찬가"),
            "Taeyeon",
        )
        self.assertEqual(
            index.match_performer("SEVENTEEN (세븐틴) ’あいのちから’ Official MV"),
            "Seventeen",
        )
        self.assertEqual(
            index.match_performer("[MV] 씨야 SEEYA - Stay(The 4th Album title)"),
            "SeeYa",
        )
        self.assertEqual(
            index.match_performer("[MV] 우주소녀(WJSN (Cosmic Girls)) _ MoMoMo (모모모)"),
            "WJSN",
        )

    def test_match_blocks_song_slot_and_glossed_false_positives_while_admitting_all_title_styles(self):
        index = song_grouping.build_artist_index(
            _compile([
                "Taeyang", "CL", "Rain", "SKYE", "Joo", "TripleS", "EXO", "Rescene",
                "BAEKHYUN", "IU", "Jackson Wang", "Dean", "San E", "MAMAMOO", "DAY6", "WJSN",
                "LE SSERAFIM", "STAYC", "TXT", "SuperM", "BTS", "IVE", "Xikers",
            ]),
            aliases={"BAEKHYUN", "TXT"},
        )
        rejected = (
            "MV | 김태양 (TaeYang Kim) - Rather Be Alone",
            "[MV] 아륜 (A Ryun) - cl♡ver | Official Music Video",
            "[MV] 아륜 (A Ryun) - cl♡ver / Official Music Video",
            "[Official Audio] 일라잇(ilight) - Rain’s Lullaby",
            "[Official Audio] Sign of Elma - Melting Rain",
            "[MV] 프레야 스카이 (Freya Skye) - Winter Dream",
            "[Official Audio] 주태중(JOO TAE JOONG) - 그대로 있고 싶어라",
            "Some Artist - Song (Feat. 김태양 (TaeYang Kim)) Official MV",
            "A Ryun - Dancing With Rain",
            "A Ryun - Down by Rain",
            "A Ryun / Rain - Official Music Video",
        )
        for title in rejected:
            with self.subTest(rejected=title):
                self.assertIsNone(index.match(title))

        admitted = (
            ("LE SSERAFIM FEARLESS OFFICIAL M/V", "LE SSERAFIM"),
            ("[🌈Color Coded Lyric] BEBE - STAYC ステイシー 스테이씨 | KBS WORLD TV", "STAYC"),
            ("'Guilty - YEONJUN (Original Song: 태민(TAEMIN))' stage @ PRESENT X TOGETHER | T:TIME | TXT", "TXT"),
            ("MV / 서다현 (tripleS) - Like You / 러브 와이파이 궁 OST Part.1", "TripleS"),
            ("MV | 서다현 (tripleS) - Like You | 러브 와이파이 궁 OST Part.1", "TripleS"),
            ("ZHOUMI 조미 'Rewind (feat. 찬열 of EXO)' MV", "EXO"),
            ("[MV] HANHAE(한해), Moon Se Yoon(문세윤) _ Love Again (feat. 제나 of RESCENE)", "Rescene"),
            ("[MV] 우주소녀 더 블랙 (WJSN THE BLACK) - Easy", "WJSN"),
            ("[MV] Solar(솔라) (MAMAMOO(마마무)) _ EXIT", "MAMAMOO"),
            ("[MV] Singer(가수) _ Song(노래) (Feat. WONPIL(원필)(DAY6))", "DAY6"),
            ("[MV] BOL4(볼빨간사춘기) _ Leo(나비와 고양이) (feat. BAEKHYUN(백현))", "BAEKHYUN"),
            ("[MV] 케이윌(K.will) - 가슴이 뛴다 (My heart beating) with 아이유(IU), 이준(Mblaq Joon)", "IU"),
            ('BOY STORY "Too Busy (Feat. Jackson Wang(王嘉尔))" M/V', "Jackson Wang"),
            ("정기고(Junggigo) Feat. Zion.T, Crush, DEAN _ 일주일(247) Music Video", "Dean"),
            ('알파벳(Rphabet) Feat. San E "Black Suit" MV', "San E"),
            ("Artist - Song (Prod. by IU) Official MV", "IU"),
            ("[EN-TER key] 'Drunk-Dazed' Stage CAM - SuperM (슈퍼엠)", "SuperM"),
            ("Official MV - BTS", "BTS"),
            ("THE SQUAD / IVE - Renegade MV", "IVE"),
            ("'JUST FOR FUN' Live Clip / xikers(싸이커스) 민재 & 수민 & 예찬", "Xikers"),
        )
        for title, expected in admitted:
            with self.subTest(admitted=title):
                self.assertEqual(index.match(title), expected)

        self.assertIsNone(index.match_performer("A Ryun / Rain - Official Music Video"))
        self.assertEqual(index.match_performer("THE SQUAD / IVE - Renegade MV"), "IVE")
        self.assertEqual(
            index.match_performer("MV / 서다현 (tripleS) - Like You / 러브 와이파이 궁 OST Part.1"),
            "TripleS",
        )
        self.assertEqual(
            index.match_performer("MV | 서다현 (tripleS) - Like You | 러브 와이파이 궁 OST Part.1"),
            "TripleS",
        )

    def test_match_slot_prefers_tracked_artist_over_earlier_alias_form(self):
        patterns = song_grouping.ArtistPatterns(
            [
                ("A.C.E", song_grouping.artist_pattern("A.C.E")),
                ("Forestella", song_grouping.artist_pattern("Forestella")),
                ("Tomorrow X Together", song_grouping.artist_pattern("Tomorrow X Together")),
                ("ACE", song_grouping.artist_pattern("ACE", ("에이스 (ACE)", "ACE(에이스)", "에이스(ACE)"))),
                ("TXT", song_grouping.artist_pattern("TXT")),
            ],
            aliases={"ACE", "TXT"},
            match_terms={"ACE": ("에이스 (ACE)", "ACE(에이스)", "에이스(ACE)")},
        )
        index = song_grouping.build_artist_index(patterns)

        self.assertEqual(
            index.match_performer("[MV] A.C.E(에이스) _ Favorite Boys(도깨비)"),
            "A.C.E",
        )
        self.assertEqual(
            index.match_performer("A.C.E(에이스) / Forestella - Song MV"),
            "A.C.E",
        )
        self.assertEqual(
            index.match("에이스 (ACE) - MALA BACHATA Official M/V"),
            "ACE",
        )
        self.assertEqual(
            index.match_performer("에이스 (ACE) - MALA BACHATA Official M/V"),
            "A.C.E",
        )
        self.assertEqual(
            index.match_performer("TXT (투모로우바이투게더) 'Sweet Dreams' Official MV"),
            "TXT",
        )

    def test_build_artist_index_is_idempotent(self):
        index = song_grouping.build_artist_index(_compile(_ARTIST_NAMES))
        self.assertIs(song_grouping.build_artist_index(index), index)

    def test_names_ending_in_a_non_word_character_are_matchable(self):
        """
        Artist names ending in a non-word character (such as "MAMAMOO+") must
        still match: a plain \\b after "+" finds no word/non-word transition
        and would drop that artist's uploads on shared channels.
        """
        index = song_grouping.build_artist_index(_compile(_ARTIST_NAMES))
        for title, expected in [
            ("MAMAMOO+ - HIP (Official MV)", "MAMAMOO+"),
            ("f(x) 4 Walls (Official MV)", "f(x)"),
            ("100% - Better Day", "100%"),
            ("ICHILLIN' - Fresh", "ICHILLIN'"),
            ("[(G)I-DLE] Queencard (Official MV)", "(G)I-DLE"),
        ]:
            with self.subTest(title=title):
                self.assertEqual(index.match(title), expected)

    def test_names_glued_to_a_longer_word_still_do_not_match(self):
        """Artist anchoring must not match substrings inside a longer word."""
        index = song_grouping.build_artist_index(_compile(_ARTIST_NAMES))
        for title in ["BTSX - Not Them", "XIU - Different", "f(x)4WALLS", "100%COTTON"]:
            with self.subTest(title=title):
                self.assertIsNone(index.match(title))

    def test_word_edged_names_anchor_exactly_as_word_boundaries_did(self):
        """
        For artist names that start and end with word characters,
        artist_pattern must match the same boundaries as \\b.
        """
        for name in ["BTS", "IU", "aespa", "에스파", "NCT 127", "NewJeans"]:
            old = re.compile(r"\b" + re.escape(name) + r"\b", re.IGNORECASE)
            new = song_grouping.artist_pattern(name)
            for title in [f"{name} - Song (Official MV)", f"X{name}Y", f"[{name}] Song",
                          f"song by {name}", name, f"{name}!", f"({name})"]:
                with self.subTest(name=name, title=title):
                    self.assertEqual(bool(new.search(title)), bool(old.search(title)))

    def test_earliest_main_artist_wins_in_an_x_list(self):
        patterns = _compile(["TWICE", "BTS"])
        index = song_grouping.build_artist_index(patterns)
        title = "BTS X TWICE - Collab Stage"
        self.assertEqual(index.match(title), "BTS")
        self.assertEqual(index.match(title), _reference_matched_artist(title, patterns))

    def test_hyphenated_titles_match_spaced_artist_names(self):
        patterns = _compile(["LEE MU JIN", "Kwon Jin Ah"])
        index = song_grouping.build_artist_index(patterns)
        self.assertEqual(
            index.match("Lee Mu-jin - Night Stage [Open Concert] | KBS"), "LEE MU JIN",
        )
        self.assertEqual(
            index.match("[MV] Kwon Jin-Ah(권진아) _ Behind the page"), "Kwon Jin Ah",
        )

    def test_performer_only_alias_matches_performer_slot_without_full_title_false_positives(self):
        patterns = song_grouping.ArtistPatterns(
            [
                ("BTS", song_grouping.artist_pattern("BTS")),
                ("CNBLUE", song_grouping.artist_pattern("CNBLUE")),
                ("Park Hyo Shin", song_grouping.artist_pattern("Park Hyo Shin")),
                ("V", song_grouping.artist_pattern("V", ("V", "뷔"))),
            ],
            aliases={"V"},
            match_terms={"V": ("V", "뷔")},
            performer_only_aliases={"V"},
        )
        index = song_grouping.build_artist_index(patterns)

        for title in (
            "V 'Slow Dancing' Official MV",
            "V ‘FRI(END)S’ Official MV",
            "V 'Winter Ahead (with PARK HYO SHIN)' Official MV",
            "[MV] V(뷔) _ Sweet Night",
            "[MV] V _ Christmas Tree",
        ):
            with self.subTest(v_title=title):
                self.assertEqual(index.match(title), "V")
                self.assertEqual(index.match_performer(title), "V")

        self.assertEqual(index.match("CNBLUE - I'm Sorry M/V"), "CNBLUE")
        self.assertEqual(index.match("BTS (방탄소년단) 'Dynamite' Official MV"), "BTS")
        self.assertIsNone(index.match("Unknown Artist - Symphony V Official MV"))
        self.assertIsNone(index.match_performer("Unknown Artist - Symphony V Official MV"))

    def test_artist_aliases_parses_performer_only_and_confirmed_artists_accepts_three_or_four_tuples(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            (tmp / "testgenre_aliases.yaml").write_text(
                "- artist: BTS\n"
                "  aliases:\n"
                "    - RM\n"
                "    - name: V\n"
                "      performer_only: true\n"
                "      match: ['V', '뷔']\n"
                "    - name: X\n"
                "      performer_only: true\n",
                encoding="utf-8",
            )
            with mock.patch.object(discovery, "CHANNELS_DIR", tmp):
                parsed = discovery.artist_aliases("testgenre")
        self.assertEqual(
            parsed,
            [
                ("RM", "BTS", ("RM",), False),
                ("V", "BTS", ("V", "뷔"), True),
                ("X", "BTS", ("X",), True),
            ],
        )

        conn = make_db()
        self.addCleanup(conn.close)
        add_channel(conn, "UC_bts", genre="kpop", display_name="BTS", source="wikidata")
        conn.commit()
        mixed_aliases = [
            ("RM", "BTS", ("RM",)),
            ("Q", "BTS", ("Q",), False),
            ("V", "BTS", ("V", "뷔"), True),
        ]
        with mock.patch.object(discovery, "artist_aliases", return_value=mixed_aliases):
            patterns, homes = catalog._confirmed_artists(conn)
        self.assertIn("RM", homes["kpop"])
        self.assertNotIn("Q", homes["kpop"])
        self.assertEqual(homes["kpop"]["V"], ["UC_bts"])
        index = song_grouping.build_artist_index(patterns["kpop"])
        self.assertEqual(index.match("V 'Love Me Again' Official MV"), "V")
        self.assertIsNone(index.match("Unknown Artist - Symphony V Official MV"))

    def test_real_kpop_aliases_yaml_maps_bts_soloists_and_zico_without_false_positives(self):
        conn = make_db()
        self.addCleanup(conn.close)
        add_channel(conn, "UCLkAepWjdylmXSltofFvsYQ", genre="kpop", display_name="BTS", source="wikidata")
        add_channel(conn, "UClOZoLNwJVdNzkEhzeevBSA", genre="kpop", display_name="ZICO", source="manual")
        add_channel(conn, "UC_idle", genre="kpop", display_name="(G)I-DLE", source="wikidata")
        add_channel(conn, "UC_phs", genre="kpop", display_name="Park Hyo Shin", source="wikidata")
        conn.commit()

        patterns, homes = catalog._confirmed_artists(conn)
        kpop_homes = homes["kpop"]
        for alias in ("RM", "j-hope", "Jung Kook", "Jimin", "SUGA", "Agust D", "V"):
            with self.subTest(bts_alias=alias):
                self.assertEqual(kpop_homes.get(alias), ["UCLkAepWjdylmXSltofFvsYQ"])
        self.assertNotIn("Jin", kpop_homes)
        self.assertEqual(kpop_homes.get("지코"), ["UClOZoLNwJVdNzkEhzeevBSA"])

        index = song_grouping.build_artist_index(patterns["kpop"])
        positive = (
            ("j-hope 'MONA LISA' Official MV", "j-hope"),
            ("정국 (Jung Kook) 'Seven (feat. Latto)' Official MV", "Jung Kook"),
            ("지민 (Jimin) 'Like Crazy' Official MV", "Jimin"),
            ("SUGA 'Haegeum' Official MV", "SUGA"),
            ("Agust D '대취타' MV", "Agust D"),
            ("V 'Winter Ahead (with PARK HYO SHIN)' Official MV", "V"),
            ("지코 (ZICO) - 아무노래 (Any song) Official MV", "ZICO"),
        )
        for title, expected in positive:
            with self.subTest(positive=title):
                self.assertEqual(index.match(title), expected)
                self.assertEqual(index.match_performer(title), expected)

        for title in (
            "[MV] JIMIN (AOA) (지민 (AOA)) _ Hey",
            'Jimin Park "Stay Beautiful" M/V',
            "지코바 치킨 Official MV",
            "Unknown Artist - Symphony V Official MV",
        ):
            with self.subTest(negative=title):
                self.assertIsNone(index.match(title))
                self.assertIsNone(index.match_performer(title))

        self.assertIsNone(
            index.match_performer("K/DA - POP/STARS (ft. Madison Beer, (G)I-DLE, Jaira Burns)")
        )


class GroupPromptTest(unittest.TestCase):
    """
    Pins grouping rules that are decisions rather than mechanics, so
    they can't be edited out of the prompt unnoticed.
    """

    def test_rearranged_versions_are_declared_the_same_song(self):
        """Arrangements merge while sequels and native-script differences stay separate."""
        prompt = song_grouping._GROUP_PROMPT.lower()
        for term in ("remix", "acoustic", "instrumental"):
            self.assertIn(term, prompt)
        self.assertIn("merge uploads of the same song", prompt)
        self.assertIn("numbered or qualified sequels", prompt)
        self.assertIn("native-script", prompt)

    def test_behind_the_scenes_content_is_excluded(self):
        prompt = song_grouping._GROUP_PROMPT.lower()
        self.assertIn("behind the scenes", prompt)
        self.assertIn("put each of their numbers in rejected", prompt)

    def test_tags_are_declared_a_hint_not_authoritative(self):
        prompt = song_grouping._GROUP_PROMPT.lower()
        self.assertIn("tags", prompt)
        self.assertIn("supporting hint", prompt)

    def test_prompt_formats_with_settled_rules(self):
        prompt = song_grouping._GROUP_PROMPT.format(existing="1: X", entries="1. Y", n=1)
        self.assertIn("Original Stage", prompt)
        self.assertIn("Judge the content, not the keyword", prompt)

    def test_medleys_and_separate_songs_are_not_rejected(self):
        prompt = song_grouping._GROUP_PROMPT.format(existing="1: X", entries="1. Y", n=1)
        self.assertIn("Never merge a medley into one of the songs it names", prompt)
        self.assertIn("never put it in rejected", prompt)
        self.assertIn("'Intro' +", prompt)

    def test_every_ver_tag_merges_in_prompt_and_normalization(self):
        merge_section, separate_section = song_grouping._GROUP_PROMPT.split(
            "Keep these as separate songs", 1
        )
        self.assertNotIn("ver.", separate_section.lower())
        self.assertNotIn("official mix", separate_section.lower())
        self.assertNotIn("KARMA", separate_section)
        self.assertIn("KARMA Version", merge_section)
        self.assertEqual(
            normalize_title("'CEREMONY (KARMA Version)'"),
            normalize_title("'CEREMONY'"),
        )
        self.assertEqual(
            normalize_title("Song (Rock Ver.)"),
            normalize_title("Song"),
        )


class VideoTagsLabelTest(unittest.TestCase):
    """
    _video_tags_label formats a video's tags for the AI prompt only - see
    song_grouping's module docstring for why this stays out of every
    deterministic tier's matching key.
    """

    def test_json_encoded_tags_are_parsed_and_joined(self):
        v = {"title": "x", "tags": '["Dynamite", "BTS", "Official"]'}
        self.assertEqual(song_grouping._video_tags_label(v), "Dynamite, BTS, Official")

    def test_a_list_is_accepted_directly(self):
        """A video dict built fresh this sync run (not yet round-tripped
        through the database's JSON-encoded column) has a plain list."""
        v = {"title": "x", "tags": ["Dynamite", "BTS"]}
        self.assertEqual(song_grouping._video_tags_label(v), "Dynamite, BTS")

    def test_missing_tags_column_yields_empty_string(self):
        """A video dict with no 'tags' key returns an empty string."""
        self.assertEqual(song_grouping._video_tags_label({"title": "x"}), "")

    def test_null_and_empty_tags_yield_empty_string(self):
        for tags in (None, "", "[]", []):
            with self.subTest(tags=tags):
                self.assertEqual(song_grouping._video_tags_label({"title": "x", "tags": tags}), "")

    def test_unparseable_tags_yield_empty_string_not_a_crash(self):
        v = {"title": "x", "tags": "not valid json"}
        self.assertEqual(song_grouping._video_tags_label(v), "")

    def test_a_non_list_json_value_yields_empty_string(self):
        v = {"title": "x", "tags": '"just a string"'}
        self.assertEqual(song_grouping._video_tags_label(v), "")

    def test_long_tag_lists_are_capped(self):
        v = {"title": "x", "tags": [f"tag{i}" for i in range(50)]}
        label = song_grouping._video_tags_label(v)
        self.assertEqual(label.count(","), song_grouping._MAX_TAGS_IN_PROMPT - 1)

    def test_a_very_long_individual_tag_is_truncated(self):
        v = {"title": "x", "tags": ["x" * 500]}
        label = song_grouping._video_tags_label(v)
        self.assertEqual(len(label), song_grouping._MAX_TAG_LEN)


class NormalizeTitleTest(unittest.TestCase):
    """
    Guards title normalization for the free deterministic grouping tiers,
    which strip upload-type markers, version tags, arrangements, and
    language tags so predictable same-song pairs merge without AI calls.
    """

    def _same(self, a, b):
        return normalize_title(a) == normalize_title(b)

    def test_unbracketed_upload_markers_are_stripped(self):
        """The house style on most label channels - no brackets."""
        for other in ["Dynamite Official MV", "Dynamite Dance Practice", "Dynamite Lyric Video",
                      "Dynamite Official Music Video", "Dynamite Performance Video",
                      "Dynamite Special Performance Video", "Dynamite Choreography Version"]:
            with self.subTest(other=other):
                self.assertTrue(self._same("Dynamite", other), f"{other!r} should match 'Dynamite'")

    def test_bracketed_markers_still_stripped(self):
        self.assertTrue(self._same("Dynamite", "Dynamite (Official Video)"))
        self.assertTrue(self._same("Dynamite", "Dynamite [M/V]"))

    def test_real_titles_ending_in_a_marker_word_are_preserved(self):
        """
        'Last Dance' and 'Video Games' are real songs. Stripping a bare
        trailing 'dance' or 'video' would truncate them into a key that
        could collide with a genuinely different song.
        """
        self.assertEqual(normalize_title("Last Dance"), "last dance")
        self.assertEqual(normalize_title("Video Games"), "video games")
        self.assertFalse(self._same("Last Dance", "Last"))
        # ...while still linking their own alternate uploads.
        self.assertTrue(self._same("Last Dance", "Last Dance (Official MV)"))
        self.assertTrue(self._same("Video Games", "Video Games Official MV"))

    def test_numbered_sequels_stay_distinct(self):
        self.assertFalse(self._same("Supernova", "Supernova 2"))

    def test_behind_the_scenes_does_not_collapse_into_the_song(self):
        self.assertFalse(self._same("Super Shy", "Super Shy Making Film"))
        self.assertFalse(self._same("Pink Venom", "Pink Venom Behind The Scenes"))

    def test_all_marker_title_keeps_a_usable_key(self):
        """A song genuinely called 'Audio' must not normalise to nothing."""
        self.assertEqual(normalize_title("Audio"), "audio")
        self.assertTrue(self._same("Audio", "Audio (Official MV)"))

    def test_hangul_titles_are_preserved(self):
        self.assertEqual(normalize_title("에스파 Supernova Official MV"), "에스파 supernova")

    def test_award_show_live_performances_match_the_official_upload(self):
        """
        "Live at <award show>" and "live from <event>" name a performance
        the same way "Official MV" names a studio cut - both should
        normalize to the same key so tier 1 links them without needing
        the AI tier to recognise it every time.
        """
        self.assertTrue(self._same(
            "ROSÉ & Bruno Mars - APT. (Official Music Video)",
            "ROSÉ & Bruno Mars - APT. (Live at the 68th Annual Grammy Awards)",
        ))
        self.assertTrue(self._same(
            "ROSÉ & Bruno Mars - APT. (Official Music Video)",
            "ROSÉ & Bruno Mars - APT. (live from 2024 MAMA AWARDS)",
        ))

    def test_camera_angle_qualifiers_on_dance_practice_match_the_mv(self):
        """
        A camera/take qualifier - "(Moving Cam ver.)", "(Fix ver.)" - names
        which camera recorded the same dance practice and must strip cleanly
        so the upload matches the official MV.
        """
        self.assertTrue(self._same(
            "빅스(VIXX) - '향 (Scentist)' Official M/V",
            "빅스(VIXX) - 향 (Scentist) Dance Practice Video (Moving Cam ver.)",
        ))
        self.assertTrue(self._same(
            "ATEEZ(에이티즈) - 'BAD' Official MV",
            "ATEEZ(에이티즈) - 'BAD' Dance Practice (FIX Ver.)",
        ))

    def test_any_ver_tag_on_a_dance_or_performance_video_matches_the_mv(self):
        """
        Named Ver. tags on a Dance Practice or Performance Video (such as
        costume themes or camera takes) merge with the official MV.
        """
        self.assertTrue(self._same(
            "OH MY GIRL(오마이걸) - BLACK MIRROR M/V",
            "OH MY GIRL(오마이걸) - BLACK MIRROR Dance Practice (Halloween ver.)",
        ))
        self.assertTrue(self._same(
            "에이스(A.C.E) 'My Girl' M/V",
            "에이스(A.C.E) 'My Girl' Performance Video (Moving ver.)",
        ))

    def test_language_ver_tag_merges_regardless_of_video_type(self):
        """
        Different-language re-recordings merge with the original and with
        each other regardless of video type (for example, RIIZE's
        "Love 119 (Japanese Ver.)" and ZHOUMI's Chinese/Korean pair).
        """
        self.assertTrue(self._same(
            "RIIZE 라이즈 'Love 119' Performance Video",
            "RIIZE 라이즈 'Love 119 (Japanese Ver.)' Dance Practice",
        ))
        self.assertTrue(self._same(
            "ZHOUMI 'Starry Night' (Chinese Ver.) Uncontact LIVE Performance Video",
            "ZHOUMI 'Starry Night' (Korean Ver.) Uncontact LIVE Performance Video",
        ))

    def test_named_ver_tag_off_a_dance_or_performance_video_merges(self):
        """
        A producer/DJ-alias Ver. tag and a language Ver. tag on a Lyric
        Video or Official MV merge with the plain upload.
        """
        self.assertTrue(self._same(
            "ATEEZ(에이티즈) - 'BAD' Official MV",
            "ATEEZ(에이티즈) - 'BAD (Steve Aoki Ver.)' Lyric Video",
        ))
        self.assertTrue(self._same(
            "ATEEZ(에이티즈) - 'BAD' Official MV",
            "ATEEZ(에이티즈) - 'BAD (Japanese Ver.)' Official MV",
        ))

    def test_bare_numbered_ver_tag_matches_regardless_of_video_type(self):
        """A bare numbered Ver. tag merges with the plain title."""
        self.assertTrue(self._same("OH MY GIRL 'LIAR LIAR'", "OH MY GIRL 'LIAR LIAR (ver.2)'"))

    def test_remix_and_named_producer_remix_merge_with_the_original(self):
        """A bare or named producer/DJ remix merges with the original."""
        self.assertTrue(self._same("Dynamite", "Dynamite (Remix)"))
        self.assertTrue(self._same("LEMONADE", "LEMONADE (2Spade Remix)"))
        self.assertTrue(self._same("LEMONADE", "LEMONADE (Sara Landry Remix)"))

    def test_arrangement_variants_merge_with_the_original(self):
        """Acoustic, instrumental, vocal, karaoke, a cappella, sped-up,
        and slowed versions merge with the original."""
        for other in [
            "Dynamite (Acoustic Ver.)", "Dynamite (Instrumental)", "Dynamite (Inst.)",
            "Dynamite (Vocal Ver.)", "Dynamite (Karaoke Ver.)", "Dynamite (A Cappella)",
            "Dynamite (Acapella)", "Dynamite (Sped Up Ver.)", "Dynamite (Slowed)",
        ]:
            with self.subTest(other=other):
                self.assertTrue(self._same("Dynamite", other), f"{other!r} should match 'Dynamite'")

    def test_bare_language_bracket_merges_with_the_original(self):
        """A bracketed language name alone, with no "Ver." tag, also merges -
        the language check doesn't depend on _VER_TAG_RE firing too."""
        self.assertTrue(self._same("Dynamite", "Dynamite (Japanese)"))

    def test_nfd_titles_match_their_nfc_counterpart(self):
        """
        Titles with Hangul stored as NFD (decomposed Jamo) must normalize
        to the same key as their visually identical NFC (precomposed) form.
        """
        import unicodedata
        nfc_title = "장나라 Jang nara - 아마도 사랑이겠죠 M/V"
        nfd_title = unicodedata.normalize("NFD", nfc_title)
        self.assertNotEqual(nfc_title, nfd_title, "test fixture should actually differ byte-for-byte")
        self.assertTrue(self._same(nfc_title, nfd_title))

    def test_trailing_handles_inline_ver_tags_and_quality_markers_normalize(self):
        groups = (
            (
                'ITZY "WANNABE" M/V @ITZY',
                'ITZY "WANNABE" Dance Practice',
                'ITZY「WANNABE -Japanese ver.-」Music Video',
            ),
            (
                "BLACKPINK - 'How You Like That' M/V",
                "BLACKPINK - 「How you like that -JP Ver.-」 MV",
            ),
            (
                "BIGBANG - FANTASTIC BABY M/V",
                "BIGBANG - FANTASTIC BABY -Ver. Final- M/V (Japanese Short Ver.)",
                "BIGBANG - FANTASTIC BABY -Ver.0- M/V (Japanese Short Ver.)",
            ),
            (
                'YUNA “Ice Cream” M/V',
                "YUNA - Ice Cream (Audio Clip)",
                'YUNA "Ice Cream" Dance Practice (Moving Ver.) (4K)',
            ),
            (
                'Stray Kids "This & That" M/V',
                'Stray Kids "This & That (That Version)" Lyric Visualizer',
            ),
            (
                'Stray Kids "CASE 143" M/V',
                'Stray Kids 『CASE 143 -Japanese ver.-』 Music Video',
            ),
        )
        for titles in groups:
            with self.subTest(titles=titles):
                keys = {normalize_title(t) for t in titles}
                self.assertEqual(len(keys), 1, f"expected one key, got {keys}")


class MatchKeyTest(unittest.TestCase):
    def test_key_is_bare_title_without_artists(self):
        index = song_grouping.build_artist_index([])
        self.assertEqual(song_grouping._match_key("Dynamite (Official MV)", index), "dynamite")

    def test_key_is_artist_scoped_with_artists(self):
        index = song_grouping.build_artist_index(_compile(_ARTIST_NAMES))
        self.assertEqual(
            song_grouping._match_key("BTS Dynamite (Official MV)", index), ("BTS", "bts dynamite")
        )

    def test_same_title_different_artists_do_not_collide(self):
        """The whole reason artist tagging exists on shared channels."""
        index = song_grouping.build_artist_index(_compile(_ARTIST_NAMES))
        self.assertNotEqual(
            song_grouping._match_key("BTS - Spring Day", index),
            song_grouping._match_key("TWICE - Spring Day", index),
        )

    def test_untitled_after_normalisation_is_none(self):
        index = song_grouping.build_artist_index([])
        self.assertIsNone(song_grouping._match_key("(Official MV)", index))


class GroupChannelVideosTest(unittest.TestCase):
    def setUp(self):
        self.conn = make_db()
        self.addCleanup(self.conn.close)
        # These tests exercise the AI tier, which is skipped entirely when
        # no key is configured - and the test environment has none. The
        # call itself is still stubbed per-test; this only gets us past the
        # availability check that guards the tier.
        patcher = mock.patch.object(song_grouping.gemini_client, "is_available", return_value=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        add_channel(self.conn, "UC_a", display_name="Artist A")
        self.conn.commit()

    def _group(self, existing, new, **kwargs):
        """Runs grouping with Gemini stubbed out, returning (map, call_count)."""
        calls = []

        def _fake_call_gemini(prompt, model=None, **kwargs):
            calls.append(prompt)
            return None  # forces song_id NULL (recoverable via regroup)

        with mock.patch.object(song_grouping, "call_gemini", _fake_call_gemini):
            result = song_grouping.group_channel_videos(self.conn, "UC_a", existing, new, **kwargs)
        return result, len(calls)

    def test_no_new_videos_makes_no_gemini_calls(self):
        result, calls = self._group([], [])
        self.assertEqual(result, {})
        self.assertEqual(calls, 0)

    def test_exact_title_match_against_existing_skips_gemini(self):
        """Tier 1 must stay free - this is the common duplicate-upload case."""
        existing = [{"video_id": "old", "title": "Dynamite (Official MV)", "song_id": 7}]
        new = [{"video_id": "new", "title": "Dynamite [M/V]"}]

        result, calls = self._group(existing, new)
        self.assertEqual(result, {"new": 7})
        self.assertEqual(calls, 0)

    def test_same_batch_duplicates_group_without_gemini(self):
        """Tier 2 must stay free too."""
        new = [
            {"video_id": "a", "title": "Supernova (Official MV)"},
            {"video_id": "b", "title": "Supernova (Performance Video)"},
        ]
        result, calls = self._group([], new)
        self.assertEqual(calls, 0)
        self.assertEqual(result["a"], result["b"])

    def test_same_batch_cluster_checks_existing_songs_via_tier_three(self):
        existing = [{"video_id": "mv", "title": 'NAYEON "BABY ANGEL" M/V', "song_id": 7}]
        new = [
            {"video_id": "fix", "title": 'BABY ANGEL Choreography Video (Fix ver.)'},
            {"video_id": "mov", "title": 'BABY ANGEL Choreography Video (Moving ver.)'},
        ]
        prompts = []

        def _fake(prompt, model=None, **kwargs):
            prompts.append(prompt)
            return '{"groups":[{"existing_id":7,"members":[1]}],"rejected":[]}'

        with mock.patch.object(song_grouping, "call_gemini", _fake):
            result = song_grouping.group_channel_videos(self.conn, "UC_a", existing, new)

        self.assertEqual(len(prompts), 1)
        self.assertIn('7: NAYEON "BABY ANGEL" M/V', prompts[0])
        self.assertEqual(result, {"fix": 7, "mov": 7})

    def test_same_batch_cluster_rejection_applies_to_every_member(self):
        existing = [{"video_id": "mv", "title": 'Artist "Hit Song" M/V', "song_id": 9}]
        new = [
            {"video_id": "r1", "title": 'Artist "Hit Song" Behind Clip (Fix ver.)'},
            {"video_id": "r2", "title": 'Artist "Hit Song" Behind Clip (Moving ver.)'},
        ]
        rejected = set()
        with mock.patch.object(
            song_grouping, "call_gemini",
            lambda prompt, model=None, **kwargs: '{"groups":[],"rejected":[1]}',
        ):
            result = song_grouping.group_channel_videos(
                self.conn, "UC_a", existing, new, rejected_out=rejected,
            )

        self.assertEqual(result, {})
        self.assertEqual(rejected, {"r1", "r2"})

    def test_ai_prompt_includes_tags_for_a_video_that_has_them(self):
        """Tags reach the AI tier's prompt (as a hint, not a matching key -
        see GroupPromptTest) but only for videos that actually carry them."""
        calls = []

        def _fake_call_gemini(prompt, model=None, **kwargs):
            calls.append(prompt)
            return None

        new = [
            {"video_id": "a", "title": "Distinct Song A", "tags": '["Dynamite", "BTS"]'},
            {"video_id": "b", "title": "Distinct Song B"},
        ]
        with mock.patch.object(song_grouping, "call_gemini", _fake_call_gemini):
            song_grouping.group_channel_videos(self.conn, "UC_a", [], new)

        prompt = calls[0]
        self.assertIn("Distinct Song A [tags: Dynamite, BTS]", prompt)
        self.assertIn("Distinct Song B", prompt)
        self.assertNotIn("Distinct Song B [tags:", prompt)

    def test_gemini_call_count_is_one_per_chunk_of_unresolved_titles(self):
        """
        The budget-relevant invariant: requests scale with the number of
        chunks of genuinely unresolved titles, and nothing else.
        """
        from shared.gemini_client import CHUNK_SIZE

        for count in (1, CHUNK_SIZE, CHUNK_SIZE + 1, CHUNK_SIZE * 3):
            with self.subTest(unresolved=count):
                new = [{"video_id": f"v{i}", "title": f"Distinct Song {i}"} for i in range(count)]
                _, calls = self._group([], new)
                self.assertEqual(calls, -(-count // CHUNK_SIZE))  # ceil division

    def test_failed_chunks_leave_the_existing_song_candidates_available(self):
        from shared.gemini_client import CHUNK_SIZE

        existing = [{"video_id": "old", "title": "Tracked Song", "song_id": 5}]
        new = [{"video_id": f"v{i}", "title": f"Distinct Song {i}"} for i in range(CHUNK_SIZE * 2)]
        seen = []

        def _fake(prompt, model=None, **kwargs):
            seen.append(prompt.split("New titles to classify")[0])
            return None

        with mock.patch.object(song_grouping, "call_gemini", _fake):
            song_grouping.group_channel_videos(self.conn, "UC_a", existing, new)

        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[0], seen[1])

    def test_cut_off_chunk_splits_and_second_half_sees_first_half_songs(self):
        new = [{"video_id": f"v{i}", "title": f"Distinct Song {i}"} for i in range(140)]
        sizes = []

        def classify(prompt, **kwargs):
            count = int(re.search(r"numbered 1 to (\d+)", prompt).group(1))
            sizes.append(count)
            if count > 70:
                raise song_grouping.gemini_client.ResponseCutOff
            return fake_gemini_assign_singles(prompt)

        with mock.patch.object(song_grouping, "call_gemini", side_effect=classify) as classify_call:
            result = song_grouping.group_channel_videos(self.conn, "UC_a", [], new)

        self.assertEqual(sizes, [140, 70, 70])
        self.assertEqual(set(result), {video["video_id"] for video in new})
        candidates = classify_call.call_args.args[0].split("New titles to classify")[0]
        self.assertIn(f'{result["v0"]}: Distinct Song 0', candidates)

    def test_repeated_cutoffs_leave_videos_unassigned_and_stop_splitting(self):
        new = [{"video_id": f"v{i}", "title": f"Distinct Song {i}"} for i in range(140)]

        with mock.patch.object(song_grouping, "call_gemini",
                               side_effect=song_grouping.gemini_client.ResponseCutOff) as classify:
            result = song_grouping.group_channel_videos(self.conn, "UC_a", [], new)

        self.assertEqual(result, {})
        self.assertEqual(classify.call_count, 31)

    def _group_with_responses(self, new, responses):
        """Runs grouping with call_gemini returning `responses` in order."""
        calls = []

        def _fake_call_gemini(prompt, model=None, **kwargs):
            calls.append({"prompt": prompt, "model": model, **kwargs})
            return responses[min(len(calls) - 1, len(responses) - 1)]

        with mock.patch.object(song_grouping, "call_gemini", _fake_call_gemini):
            result = song_grouping.group_channel_videos(self.conn, "UC_a", [], new)
        return result, len(calls), calls

    def test_ai_calls_pass_structured_response_schema(self):
        """Grouping calls pass the response schema so the API enforces JSON shape."""
        new = [{"video_id": "a", "title": "Song One"}]
        good = '[{"existing_id": null, "members": [1]}]'
        _, calls, recorded = self._group_with_responses(new, [good])
        self.assertEqual(calls, 1)
        self.assertEqual(recorded[0]["model"], "gemini-4-hydrogen")
        self.assertEqual(recorded[0]["response_schema"], song_grouping._GROUP_RESPONSE_SCHEMA)
        self.assertEqual(recorded[0]["thinking_level"], "low")

    def test_unreadable_response_leaves_videos_unassigned(self):
        """
        Structured outputs make a second parse attempt almost never worth
        the billed request - leave song_id NULL so regroup can finish.
        """
        new = [{"video_id": "a", "title": "Song One"}, {"video_id": "b", "title": "Song One Alt"}]

        result, calls, _ = self._group_with_responses(new, ["not json at all", '[{"existing_id": null, "members": [1, 2]}]'])
        self.assertEqual(calls, song_grouping._MAX_PARSE_ATTEMPTS)
        self.assertEqual(calls, 1)
        self.assertEqual(result, {})

    def test_transport_failure_is_not_re_asked(self):
        """
        call_gemini returns None only after exhausting its own retries, so
        asking again here just bills the same failure a second time.
        """
        new = [{"video_id": "a", "title": "Song One"}]
        result, calls, _ = self._group_with_responses(new, [None])
        self.assertEqual(calls, 1)
        self.assertEqual(result, {})

    def test_valid_response_costs_exactly_one_request(self):
        new = [{"video_id": "a", "title": "Song One"}, {"video_id": "b", "title": "Song Two"}]
        good = '[{"existing_id": null, "members": [1]}, {"existing_id": null, "members": [2]}]'

        result, calls, _ = self._group_with_responses(new, [good])
        self.assertEqual(calls, 1)
        self.assertNotEqual(result["a"], result["b"])

    def test_json_that_parses_but_is_odd_is_not_re_asked(self):
        """
        Content-level weirdness is already handled tolerantly - skipped
        entries, hallucinated ids, unmentioned videos - so it must not
        trigger a retry and spend another request.
        """
        new = [{"video_id": "a", "title": "Song One"}, {"video_id": "b", "title": "Song Two"}]
        odd = '[{"existing_id": 999, "members": [1, 47]}]'  # bad id, out-of-range member, b unmentioned

        result, calls, _ = self._group_with_responses(new, [odd])
        self.assertEqual(calls, 1)
        self.assertEqual(set(result), {"a", "b"})

    def test_failed_gemini_call_leaves_videos_unassigned(self):
        """Failure must not mint locked singletons - NULL stays regroupable."""
        new = [{"video_id": f"v{i}", "title": f"Distinct Song {i}"} for i in range(3)]
        result, _ = self._group([], new)

        self.assertEqual(result, {})

    def test_use_ai_false_skips_gemini_but_still_assigns(self):
        """Regroup mode: no Gemini; leftovers still become provisional songs."""
        new = [
            {"video_id": "a", "title": "Song A (Official MV)"},
            {"video_id": "b", "title": "Song A (Dance Practice)"},
            {"video_id": "c", "title": "Unrelated Song"},
        ]
        with mock.patch.object(song_grouping, "call_gemini") as call_gemini:
            result = song_grouping.group_channel_videos(
                self.conn, "UC_a", [], new, use_ai=False,
            )
        call_gemini.assert_not_called()
        self.assertEqual(result["a"], result["b"])
        self.assertIn("c", result)
        self.assertNotEqual(result["a"], result["c"])

    def test_existing_videos_are_never_regrouped(self):
        """Additive-only: settled song_ids must survive untouched."""
        existing = [{"video_id": "old", "title": "Old Song", "song_id": 42}]
        new = [{"video_id": "new", "title": "Old Song (Dance Practice)"}]

        result, calls = self._group(existing, new)
        self.assertNotIn("old", result)
        self.assertEqual(result["new"], 42)
        self.assertEqual(calls, 0)

    def test_new_song_anchors_to_the_artists_home_channel(self):
        add_channel(self.conn, "UC_home", display_name="TWICE")
        self.conn.commit()
        index = song_grouping.build_artist_index(_compile(["TWICE"]))
        new = [{"video_id": "v1", "title": "TWICE - Brand New Song"}]
        good = '[{"existing_id": null, "members": [1]}]'

        with mock.patch.object(song_grouping, "call_gemini", lambda p, model=None, **kwargs: good):
            result = song_grouping.group_channel_videos(
                self.conn, "UC_a", [], new,
                artist_patterns=index, artist_home_channels={"TWICE": "UC_home"},
            )
        anchored = self.conn.execute(
            "SELECT channel_id FROM songs WHERE song_id = ?", (result["v1"],)
        ).fetchone()
        self.assertEqual(anchored["channel_id"], "UC_home")

    def test_new_song_does_not_anchor_to_featured_guest(self):
        add_channel(self.conn, "UC_rescene", display_name="Rescene")
        self.conn.commit()
        index = song_grouping.build_artist_index(_compile(["Rescene"]))
        new = [{
            "video_id": "v1",
            "title": "[MV] HANHAE(한해), Moon Se Yoon(문세윤) _ Love Again (feat. 제나 of RESCENE)",
        }]
        result = song_grouping.group_channel_videos(
            self.conn, "UC_a", [], new,
            artist_patterns=index, artist_home_channels={"Rescene": "UC_rescene"},
            use_ai=False,
        )
        anchored = self.conn.execute(
            "SELECT channel_id FROM songs WHERE song_id = ?", (result["v1"],)
        ).fetchone()
        self.assertEqual(anchored["channel_id"], "UC_a")

    def test_accepts_a_raw_pattern_list_as_well_as_an_index(self):
        """group_channel_videos accepts both a raw pattern list and a prebuilt index."""
        patterns = _compile(["TWICE"])
        new = [{"video_id": "v1", "title": "TWICE - Some Song"}]

        from_list = song_grouping.group_channel_videos(
            self.conn, "UC_a", [], list(new), artist_patterns=patterns, use_ai=False,
        )
        from_index = song_grouping.group_channel_videos(
            self.conn, "UC_a", [], list(new),
            artist_patterns=song_grouping.build_artist_index(patterns), use_ai=False,
        )
        self.assertEqual(set(from_list), set(from_index))

    def test_video_anchor_channels_overrides_match_performer_and_primary_channel(self):
        add_channel(self.conn, "UC_bts", display_name="BTS")
        add_channel(self.conn, "UC_twice", display_name="TWICE")
        self.conn.commit()
        index = song_grouping.build_artist_index(_compile(["BTS", "TWICE"]))
        new = [
            {"video_id": "v_feat", "title": "Charlie Puth - Left And Right (feat. Jung Kook of BTS)"},
            {"video_id": "v_override", "title": "TWICE - Special Collab"},
            {"video_id": "v_plain", "title": "Standalone Soundtrack Cut"},
        ]
        result = song_grouping.group_channel_videos(
            self.conn, "UC_a", [], new,
            artist_patterns=index,
            artist_home_channels={"BTS": ["UC_bts"], "TWICE": ["UC_twice"]},
            primary_channel_id="UC_a",
            video_anchor_channels={"v_feat": "UC_bts", "v_override": "UC_bts"},
            use_ai=False,
        )
        anchors = {
            vid: self.conn.execute("SELECT channel_id FROM songs WHERE song_id = ?", (sid,)).fetchone()["channel_id"]
            for vid, sid in result.items()
        }
        self.assertEqual(anchors, {"v_feat": "UC_bts", "v_override": "UC_bts", "v_plain": "UC_a"})

    def test_scoped_candidates_retains_video_anchor_and_extra_candidate_channels(self):
        index = song_grouping.build_artist_index(_compile(["BTS", "TWICE"]))
        existing_songs = {
            1: "BTS Existing Song",
            2: "Sibling Pinned Song",
            3: "Self Channel Song",
            4: "TWICE Unrelated Song",
        }
        song_anchors = {
            1: "UC_bts",
            2: "UC_sibling",
            3: "UC_a",
            4: "UC_twice",
        }
        chunk = [{"video_id": "v_feat", "title": "Charlie Puth - Left And Right (feat. Jung Kook of BTS)"}]
        scoped = song_grouping._scoped_candidates(
            chunk, existing_songs, song_anchors, index,
            {"BTS": ["UC_bts"], "TWICE": ["UC_twice"]},
            "UC_a",
            video_anchor_channels={"v_feat": "UC_bts"},
            extra_candidate_channels=["UC_sibling"],
        )
        self.assertEqual(set(scoped), {1, 2, 3})
        self.assertNotIn(4, scoped)

        prompts = []
        existing_rows = [
            {"video_id": "e1", "title": "BTS Existing Song", "song_id": 1, "song_channel_id": "UC_bts"},
            {"video_id": "e2", "title": "Sibling Pinned Song", "song_id": 2, "song_channel_id": "UC_sibling"},
            {"video_id": "e4", "title": "TWICE Unrelated Song", "song_id": 4, "song_channel_id": "UC_twice"},
        ]

        def _fake(prompt, model=None, **kwargs):
            prompts.append(prompt)
            return '{"groups":[{"existing_id":1,"members":[1]}],"rejected":[]}'

        with mock.patch.object(song_grouping, "call_gemini", _fake):
            result = song_grouping.group_channel_videos(
                self.conn, "UC_a", existing_rows, chunk,
                artist_patterns=index,
                artist_home_channels={"BTS": ["UC_bts"], "TWICE": ["UC_twice"]},
                video_anchor_channels={"v_feat": "UC_bts"},
                extra_candidate_channels=["UC_sibling"],
            )
        self.assertEqual(result, {"v_feat": 1})
        self.assertEqual(len(prompts), 1)
        self.assertIn("1: BTS Existing Song", prompts[0])
        self.assertIn("2: Sibling Pinned Song", prompts[0])
        self.assertNotIn("4: TWICE Unrelated Song", prompts[0])

    def test_scoped_candidates_expands_video_anchor_channel_to_all_artist_home_channels(self):
        index = song_grouping.build_artist_index(_compile(["BTS", "TWICE"]))
        existing_songs = {
            1: "BTS Korean Home Song",
            2: "BTS Japanese Home Song",
            3: "TWICE Unrelated Song",
            4: "Unmapped Anchor Song",
        }
        song_anchors = {
            1: "UC_bts_kr",
            2: "UC_bts_jp",
            3: "UC_twice",
            4: "UC_other_anchor",
        }
        artist_homes = {
            "BTS": ["UC_bts_kr", "UC_bts_jp"],
            "TWICE": ["UC_twice"],
        }
        chunk = [{"video_id": "v_pin", "title": "Western Producer - Stylized Collab Title"}]
        scoped = song_grouping._scoped_candidates(
            chunk, existing_songs, song_anchors, index,
            artist_homes,
            "UC_a",
            video_anchor_channels={"v_pin": "UC_bts_jp"},
        )
        self.assertEqual(set(scoped), {1, 2})
        self.assertNotIn(3, scoped)

        scoped_unmapped = song_grouping._scoped_candidates(
            chunk, existing_songs, song_anchors, index,
            artist_homes,
            "UC_a",
            video_anchor_channels={"v_pin": "UC_other_anchor"},
        )
        self.assertEqual(set(scoped_unmapped), {4})

        prompts = []
        existing_rows = [
            {"video_id": "e1", "title": "BTS Korean Home Song", "song_id": 1, "song_channel_id": "UC_bts_kr"},
            {"video_id": "e2", "title": "BTS Japanese Home Song", "song_id": 2, "song_channel_id": "UC_bts_jp"},
            {"video_id": "e3", "title": "TWICE Unrelated Song", "song_id": 3, "song_channel_id": "UC_twice"},
        ]

        def _fake(prompt, model=None, **kwargs):
            prompts.append(prompt)
            return '{"groups":[{"existing_id":1,"members":[1]}],"rejected":[]}'

        with mock.patch.object(song_grouping, "call_gemini", _fake):
            result = song_grouping.group_channel_videos(
                self.conn, "UC_a", existing_rows, chunk,
                artist_patterns=index,
                artist_home_channels=artist_homes,
                video_anchor_channels={"v_pin": "UC_bts_jp"},
            )
        self.assertEqual(result, {"v_pin": 1})
        self.assertEqual(len(prompts), 1)
        self.assertIn("1: BTS Korean Home Song", prompts[0])
        self.assertIn("2: BTS Japanese Home Song", prompts[0])
        self.assertNotIn("3: TWICE Unrelated Song", prompts[0])


if __name__ == "__main__":
    unittest.main()
