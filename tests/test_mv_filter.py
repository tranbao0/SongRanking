"""
Guards consistency between is_blocked_title and is_valid_mv.

catalog.py rejects blocklisted titles before spending a YouTube quota
unit learning their duration, so any title is_blocked_title rejects must
also be rejected by is_valid_mv at every possible duration.
"""

import json
import unittest
from pathlib import Path

from . import context  # noqa: F401  (puts src/ on sys.path)

from shared import mv_filter
from shared.mv_filter import MAX_DURATION, MIN_DURATION, is_blocked_title, is_valid_mv


class NonVocalRenditionTest(unittest.TestCase):
    def test_ensemble_and_orchestral_renditions_are_blocked(self):
        titles = (
            "[SM Classics] 서울시립교향악단 '첫 눈 (Orchestra Ver.)' MV",
            "[SM Classics] 'Golden Age' MV",
            "SM Classics TOWN Orchestra 'Song' MV",
            "SM Jazz Trio 'Song' MV",
            "[STATION] 서울시향 X 박인영 ‘빨간 맛 (Red Flavor) (Orchestra Ver.)’ MV",
            "[STATION] 서울시향 X 박인영 ‘하루의 끝 (End of a day) (Orchestra Ver.)’ Official Video",
            "서울시립교향악단 '곡명' MV",
            "코리안 필하모닉 '곡명' MV",
            "Seoul Philharmonic 'Song' MV",
            "City Symphony Orchestra 'Song' Official Audio",
            "City Chamber Orchestra 'Song' Live Clip",
            "[STATION] 문정재 X PACE 'Nikolai Kapustin : Piano Quintet No.1' MV",
            "Artist 'String Quintet' Official Audio",
            "Artist 'Wind Quintet' Official Audio",
            "Artist 'Brass Quintet' Official Audio",
            "Artist 'String Quartet' Official Audio",
            "City Orchestra 'Song (Orchestra Ver.)' MV",
            "City Symphony Orchestra X Town Philharmonic 'Song (Orchestra Ver.)' MV",
            "SM Classics X Singer 'Song (Orchestra Ver.) (Inst.)' MV",
            "City Symphony Orchestra 'Song X Singer (Orchestra Ver.)' MV",
            "SM CLASSICS X 려욱 (RYEOWOOK) '아무것도 하지 않아도 돼 (Orchestra Ver.)' Live Video Teaser",
            "SM Classics 'Song (Orchestra Ver.)' Lyric Video",
            "City Symphony Orchestra 'Song (Orchestra Ver.)' Dance Practice",
        )
        self.assert_blocked_renditions(titles)

    def test_backing_tracks_are_blocked_across_upload_formats(self):
        titles = (
            "Artist 'Snow Globe (Instrumental)' Lyric Video",
            "Artist 'Song [Instrumental]' MV",
            "Artist - Song instrumental [Audio]",
            "Artist 'Instrumental #1' LIVE CLIP",
            "Eb Instrumental | Encore Stage",
            "Artist 'Song (Inst.)' Lyrics M/V",
            "Artist 'Song (Inst)' MV",
            "Artist 'Song [Inst.]' Official Audio",
            "Artist 'Song [Inst]' Official Audio",
            "Artist 'Song (Inst ver.)' Lyric Video",
            "Artist 'Song (Inst Version)' Official Audio",
            '"BTD(Before the Dawn) Inst Ver." Official Music Video',
            "Artist 'Song' Official Audio Inst.",
            "Artist 'Song (Orchestra Ver.) (Inst.)' Lyric Video",
            "Artist 'Song (Off Vocal)' Live Clip",
            "Artist 'Song (Off-Vocal)' MV",
            "LE SSERAFIM 'BOOMPALA (Karaoke ver.)' Official Visualizer",
            "Artist 'Song (Karaoke Version)' MV",
            "Artist '곡명 (노래방 버전)' MV",
            "Artist 'Song (MR)' Official Audio",
            "Artist 'Song [MR]' Official Audio",
            "Artist 'Song (MR ver.)' MV",
            "Artist '곡명 (MR 버전)' MV",
            "친구가 축가를 부탁했다 MR | 홍대광 Official Audio",
            "Artist - Song Official Audio MR",
            "Artist 'Song (𝑰𝒏𝒔𝒕.)' 𝐋𝐲𝐫𝐢𝐜 𝐕𝐢𝐝𝐞𝐨",
            "[ＳＭ_Ｃｌａｓｓｉｃｓ] Artist 'Song' MV",
        )
        self.assert_blocked_renditions(titles)

    def assert_blocked_renditions(self, titles):
        for title in titles:
            with self.subTest(title=title):
                self.assertEqual(
                    (
                        mv_filter.is_explicitly_blocked_title(title),
                        is_blocked_title(title),
                        is_valid_mv(title, 200),
                        mv_filter.video_kind(title),
                    ),
                    (True, True, False, "other"),
                )

    def test_vocal_arrangements_and_accompaniment_are_kept(self):
        cases = (
            ("송하예 '니 소식' (Orchestra Ver.) MV", "mv"),
            ("ATEEZ(에이티즈) 'UP (Orchestra Ver.)' Official Audio", "audio"),
            ("Artist - Song (Orchestral Version) Official Audio", "audio"),
            ("Artist '곡명 (오케스트라 버전)' MV", "mv"),
            ("Artist 'Lyric Video (Orchestra Ver.)' MV", "mv"),
            ("유니크노트 (uniqnote) -떠나지마(feat.맥켈리)_Live Clip", "live_clip"),
            ("Singer X City Symphony Orchestra - Song (Orchestra Ver.) | Performance Video", "performance"),
            ("[MV] City Philharmonic, Singer 'Song (Orchestral Version)'", "mv"),
            ("ATEEZ(에이티즈) - 'UP (Orchestra Ver.)' Lyric Video", "lyric"),
            ("[Dance Practice] UP10TION(업텐션)_하얗게 불태웠어(White Night) Orchestra ver.", "dance_practice"),
            ("[DANCE PRACTICE] 백퍼센트(100%)_나쁜놈 오케스트라 버전 안무연습 영상", "dance_practice"),
            ("FTISLAND (FT아일랜드) - 'Missing You' LIVE CLIP @FTISLAND with SYMPHONY", "stage"),
            ("김준수 (XIA)ㅣ좋니(Like it) Live Clip @윤종신 (2019 XIA Ballad&Musical Concert with Orchestra Vol.6)", "stage"),
            ("[Live Clip] 선우정아 - 더 바라지도 않겠어 (Peacock) | Acoustic Live with String Quartet", "live_clip"),
            ("Lke a rain like a music M/V in Praha.Czech(with Czech Philharmonic Orchestra)", "mv"),
            ("[MV] Gyeonggi Libera Orchestra(경기리베라오케스트라), YERIN(예린) _ The sky in me(나의 하늘을 담아)(Symphonic Ver.)", "mv"),
            ("유다빈밴드 X 경기리베라오케스트라 - 커튼콜 | Performance Video", "performance"),
            ("포레스텔라(Forestella) ‘Armageddon’ Live Clip (THE LEGACY: SYMPHONY ver.)", "live_clip"),
            ("A Million Dreams Lyrics Young Angels Choir & Orchestra Zipper Hall 2023", "lyric"),
            ("[MV] 2026 월간 윤종신 Repair 11월호 - 바다 이야기(with 박재정)", "mv"),
            ("[MV] Big Ocean 빅오션 '촛불하나(Make a wish)' Official MV", "mv"),
            ("[LIVE | 4K] SOMEDAY (썸데이) - 알고있나요 (2026 ver.) | Special Live Clip", "live_clip"),
            ("BARA - 광명진언 Mantra of Light (Jazz Ver.) Official M/V", "mv"),
            ("JENNIE - ‘You & Me (Jazz ver.)’ LIVE CLIP", "live_clip"),
            ("[MV] 10CM _ Follow Your Steps(춤) (Feat. BIBI(비비)) (Piano ver.) (Live Clip)", "live_clip"),
            ("로이킴 (Roy Kim) - 달리 표현할 수 없어요 (No Words Can Say) Live Clip (Piano ver.)", "live_clip"),
            ("[LIVE CLIP] 케이시 (Kassy) - 너의 발걸음에 빛을 비춰줄게 (Prod. 조영수) [Piano by. 조영수] (ENG)", "live_clip"),
            ("2013 월간 윤종신 Repair 11월호 - 그댄 여전히 멋있는 사람 with 김윤아 (String Ver.) [Official Audio]", "audio"),
            ("[무반주 라이브] HYOLYN(효린) '9LIVES' LIVE CLIP", "live_clip"),
            ("[LIVE CLIP] 케이시(Kassy)_'속는 셈 치고 다시 만나자' (무반주 ver.)", "live_clip"),
        )
        for title, kind in cases:
            with self.subTest(title=title):
                self.assertFalse(mv_filter.is_explicitly_blocked_title(title))
                self.assertFalse(is_blocked_title(title))
                self.assertTrue(is_valid_mv(title, 200))
                self.assertEqual(mv_filter.video_kind(title), kind)

    def test_sm_classics_vocal_collaboration_is_not_blocked(self):
        title = "SM CLASSICS X 려욱 (RYEOWOOK) '아무것도 하지 않아도 돼 (It's okay) (Orchestra Ver.)' Live Video"
        self.assertFalse(mv_filter.is_explicitly_blocked_title(title))

    def test_lookalike_vocal_titles_are_kept(self):
        titles = (
            "[MV] ‘첫눈처럼 (Like Our First Snow)’|규현 (KYUHYUN) EP [The Classic]",
            "Weeekly 위클리 'Classic' 안무 연습 영상 (Choreography Practice Video) (4K)",
            'J.Y. Park(박진영), Taecyeon(택연), Wooyoung(우영), Suzy(수지) "Classic" M/V',
            "[MV] PIANO MAN(피아노맨) _ Rain(비가) (Feat.Parc Jae Jung(박재정))",
            "[MV] #Annyeong(#안녕) - Piano(피아노(2026) : 저 사람을 원하고 사모하다.)",
            '원필(WONPIL) "피아노" M/V',
            "알레프 (ALEPH) - Instant Lover (MV)",
            'JUNHO (준호) Of 2PM "Instant love" M/V',
            'Xdinary Heroes "iNSTEAD! (Feat. YB Yoon Do Hyun)" M/V',
            "Rain 2nd - Instead of Saying Goodbye (안녕이란 말대신) M/V Full version",
            "24K(투포케이) 'Welcome to The MAINSTREET' MV",
            "[MV] Against All Odds - Wheesung [2006.04.17]",
            "Artist - Instinct, Instagram or Institution | MV",
            "SUPER JUNIOR 슈퍼주니어 'Mr. Simple' MV",
            "Apink 에이핑크 4TH MINI [Pink Blossom] 'Mr.Chu' (미스터 츄) M/V",
            'ITZY "Mr. Vampire" M/V @ITZY',
            "Girls' Generation 少女時代 'MR. TAXI' MV (JPN Ver.)",
            "Girls' Generation 소녀시대 'Mr.Mr.' MV",
            "[MV] 2018 월간 윤종신 8월호 - MR.REAL",
            "Artist 'Mr.Bass' MV",
            "Artist 'Mr.Black' MV",
            "[앤씨아/NC.A]서은광(비투비),앤씨아 _ 노래방에서 MV",
            'Twitch Highlights "중앙대 행사, 노래방" Live Performance At CAU, Karaoke, Etc',
        )
        for title in titles:
            with self.subTest(title=title):
                self.assertFalse(mv_filter.is_explicitly_blocked_title(title))
                self.assertFalse(is_blocked_title(title))
                self.assertTrue(is_valid_mv(title, 200))
                self.assertNotEqual(mv_filter.video_kind(title), "other")


class BlockedTitleTest(unittest.TestCase):
    def test_pre_filtering_never_changes_the_outcome(self):
        """
        The property the quota saving rests on: dropping blocked titles
        early must be indistinguishable from filtering them at the end.
        """
        titles = [
            "BTS - Dynamite (Official MV)", "Top 10 Kpop Songs 2024",
            "aespa 'Supernova' Teaser", "Best of BLACKPINK", "kpop mix 2024",
            "NewJeans 'Super Shy' Dance Practice", "Full Album Stream",
            "Greatest Hits Collection", "TWICE - The Feels M/V", "Song Mash-Up",
            "(G)I-DLE - Queencard", "IVE LOG Vlog", "Making Film 1",
        ]
        for title in titles:
            for duration in (0, MIN_DURATION - 1, MIN_DURATION, 200, MAX_DURATION, MAX_DURATION + 1):
                with self.subTest(title=title, duration=duration):
                    end_filtered = is_valid_mv(title, duration)
                    pre_filtered = (not is_blocked_title(title)) and is_valid_mv(title, duration)
                    self.assertEqual(end_filtered, pre_filtered)

    def test_blocked_titles_can_never_be_valid(self):
        for title in ["Top 10 Kpop Songs", "Best of BLACKPINK", "kpop mix 2024",
                      "aespa Teaser", "Full Album", "Greatest Hits", "Mash-Up", "Compilation"]:
            with self.subTest(title=title):
                self.assertTrue(is_blocked_title(title))
                self.assertFalse(is_valid_mv(title, 200))

    def test_ordinary_mv_titles_are_not_blocked(self):
        for title in ["BTS - Dynamite (Official MV)", "aespa 에스파 'Supernova' MV",
                      "NewJeans 'Super Shy' Dance Practice", "IU 'Knees' Lyric Video",
                      "SEVENTEEN 'God of Music' Special Performance Video",
                      "TWICE 'The Feels' Encore Stage", "[Live Clip] Mad Clown - Kong"]:
            with self.subTest(title=title):
                self.assertFalse(is_blocked_title(title))
                self.assertTrue(is_valid_mv(title, 200))

    def test_titles_naming_no_song_focal_type_are_rejected(self):
        """
        The allowlist's deliberate tradeoff: unmarked titles are mostly
        non-song content (vlogs, photo-shoot sketches, album intros,
        variety segments), so they are rejected even though that also drops
        bare "Artist - Song" and numbered album-track uploads. Pinned so
        the tradeoff can't be reversed unknowingly.
        """
        for title in ["(G)I-DLE - Queencard", "BTS - Dynamite", "iKON - Have a Little", "01. REBEL HEART",
                      "[Real 2PM] Fun Photo Shoot Spot Together"]:
            with self.subTest(title=title):
                self.assertTrue(is_blocked_title(title))
                self.assertFalse(is_valid_mv(title, 200))

    def test_official_release_markers_are_admitted(self):
        for title in [
            "온앤오프(ONF) '화이트 (White)' Special Video",
            "AMBER 엠버 'Beautiful' Special Video",
            "NAYEON \"SHiVER\" TRACK VIDEO",
            "IDID 아이딧 'Attent!on' Track Film #IDID #아이딧 #FLY #Attention",
            "P1Harmony (피원하모니) - [HARMONY : ZERO IN] P-SIDE TRACK VIDEO #3 Swagger",
            "Seungmin \"FOR.EVER\" | [Stray Kids : SKZ-PLAYER]",
            "Bang Chan \"Roman Empire\" | [Stray Kids : SKZ-RECORD]",
            "CODE KUNST - Love is Blind (Feat. Jung Kook of BTS) (Visual Artwork)",
            "[REC. FULL] 이창섭, 솔라 (마마무) - 혼자 깨는 밤이 오면 (Even If I Wake Up Alone)",
        ]:
            with self.subTest(title=title):
                self.assertFalse(is_blocked_title(title))
                self.assertTrue(is_valid_mv(title, 200))

    _RELEASE_MARKER_KINDS = [
        ("온앤오프(ONF) '화이트 (White)' Special Video", "mv"),
        ("AMBER 엠버 'Beautiful' Special Video", "mv"),
        ("Seungmin \"FOR.EVER\" | [Stray Kids : SKZ-PLAYER]", "mv"),
        ("Bang Chan \"Roman Empire\" | [Stray Kids : SKZ-RECORD]", "mv"),
        ("NAYEON \"SHiVER\" TRACK VIDEO", "mv"),
        ("IDID 아이딧 'Attent!on' Track Film #IDID #아이딧 #FLY #Attention", "mv"),
        ("CODE KUNST - Love is Blind (Feat. Jung Kook of BTS) (Visual Artwork)", "visualizer"),
        ("[REC. FULL] 이창섭, 솔라 (마마무) - 혼자 깨는 밤이 오면 (Even If I Wake Up Alone)", "live_clip"),
    ]

    def test_release_markers_classify_to_a_chart_kind(self):
        for title, kind in self._RELEASE_MARKER_KINDS:
            with self.subTest(title=title):
                self.assertEqual(mv_filter.video_kind(title), kind)

    def test_kind_restricted_charts_keep_mv_and_live_clip_release_markers(self):
        import charts

        definitions = [
            charts.load_definition(name) for name in ("kpop_released_today", "kpop_new_week")
        ]
        for definition in definitions:
            required = definition["required_video_kinds"]
            for title, kind in self._RELEASE_MARKER_KINDS:
                with self.subTest(chart=definition["name"], title=title):
                    kept = charts._filter_by_video_kinds({1: [{"title": title, "video_kind": None}]}, required)
                    self.assertEqual(bool(kept), kind in ("mv", "live_clip"))

    def test_special_video_kind_follows_its_admission_gate(self):
        for title in [
            "온앤오프 (ONF) - 바람이 분다 (Love Effect) Special Video",
            "[SPECIAL VIDEO] 'Happy New Year' Greeting Message",
        ]:
            with self.subTest(title=title):
                self.assertNotEqual(mv_filter.video_kind(title), "mv")
        self.assertNotEqual(
            mv_filter.video_kind("AMBER 엠버 'Beautiful' Special Video", attach_only=True), "mv"
        )

    def test_special_video_needs_a_quoted_song_and_no_non_song_marker(self):
        for title in [
            "Special Video for ZEROSE 🫴🫳",
            "온앤오프 (ONF) - 바람이 분다 (Love Effect) Special Video",
            "[Special Video] 윤두준(YOON DU JUN) - HAPPY DUJUN DAY 💙 윤두준의 ASMR",
            "Celebrating My Day's 6th Anniversary🎉 DAY6 Photo Frame Event Special Video💝",
            "SNUPER(스누퍼) 4th Mini Album 'I Wanna?' COMEBACK SPECIAL VIDEO Ⅱ",
            "[SPECIAL VIDEO] 'Happy New Year' Greeting Message",
            "[SPECIAL VIDEO] TEAM 'Song' 추석 인사",
            "[SPECIAL VIDEO] NU'EST W (뉴이스트W) - NU'EST W FANMEETING 'L.O.ㅅ.E & DREAM' BEHIND SCENE",
            "[SPECIAL VIDEO] ATEEZ(에이티즈) 성화 'Troye Sivan - Angel Baby'",
            "SOLO 'Song' Special Video Teaser",
            "SOLO 'Song' Special Video Making Film",
            "SOLO 'Song' Special Video (Dance Cover)",
        ]:
            with self.subTest(title=title):
                self.assertTrue(is_blocked_title(title))
                self.assertFalse(is_valid_mv(title, 200))

    def test_special_clip_is_not_a_release_marker_on_artist_channels(self):
        for title in [
            "IVE 아이브 'NOT YOUR GIRL' Special Clip",
            "[Special Clip] IVE 2023 Christmas Message",
            "[Special Clip] Dreamcatcher(드림캐쳐) 지유 '그댄 달라요' Cover #드림캐쳐",
        ]:
            with self.subTest(title=title):
                self.assertTrue(is_blocked_title(title))

    def test_release_markers_keep_promo_and_cover_guards(self):
        for title in [
            "NAYEON \"SHiVER\" Track Video Teaser",
            "WayV 'Good Life' Track Video Behind The Scenes",
            "WayV 'Good Life' Track Video Making Film",
            "Artist 'Song' Track Video (Vocal Cover)",
            "Seungmin \"FOR.EVER\" | [Stray Kids : SKZ-PLAYER] Behind",
            "[REC. FULL] Artist - Song (Cover by Someone)",
            "WayV 威神V 'No One But You + INVINCIBLE (极限)' Track Video",
            "\"HARD\" Track Video BEHIND (short ver.) | #NEXZ",
            "\"HARD\" Special Video BEHIND (Full)",
        ]:
            with self.subTest(title=title):
                self.assertTrue(is_blocked_title(title))

    def test_focus_cams_hashtag_covers_and_behind_scenes_are_blocked_on_every_format(self):
        for title in [
            "TWS (투어스) 'SODA SODA' Performance Video | VISUAL FOCUS CAM",
            "Dreamcatcher(드림캐쳐) 지유 '그댄 달라요' Special Video Cover #드림캐쳐",
            "[MV] NU'EST W - 'Dejavu' BEHIND SCENE",
        ]:
            with self.subTest(title=title):
                self.assertTrue(is_blocked_title(title))

    def test_promotional_formats_are_rejected(self):
        for title in ["ENHYPEN 'THE SIN' Trailer vol.1 Film",
                      "f(x) 'NU ABO' Making Film", "IVE LOG WONYOUNG in SPAIN Vlog",
                      "BABYMONSTER 'HOT SAUCE' RECORDING BEHIND THE SCENES",
                      "EXO Drama Episode #2", "Cast Interview", "Concept Photo Clip",
                      "SMTOWN Recap Video", "Album Unboxing"]:
            with self.subTest(title=title):
                self.assertTrue(is_blocked_title(title))

    def test_highlight_the_group_is_not_caught_by_the_highlight_rule(self):
        """
        'Highlight' is a K-pop group. The rule is phrase-anchored to
        highlight clip/medley/video/reel so the group keeps its catalogue.
        """
        self.assertFalse(is_blocked_title("Highlight - Alone (Official MV)"))
        self.assertTrue(is_blocked_title("2024 Comeback Highlight Medley"))

    def test_remix_is_not_caught_by_the_mix_blocklist_entry(self):
        """'mix' is word-bounded so 'remix' must survive - it's a real upload."""
        self.assertFalse(is_blocked_title("BTS - Dynamite (Remix) Official MV"))
        self.assertTrue(is_blocked_title("Kpop Mix 2024 Official MV"))

    def test_duration_window_still_applies_to_unblocked_titles(self):
        t = "BTS - Dynamite (Official MV)"
        self.assertFalse(is_valid_mv(t, MIN_DURATION - 1))
        self.assertFalse(is_valid_mv(t, MAX_DURATION + 1))
        self.assertTrue(is_valid_mv(t, MIN_DURATION))
        self.assertTrue(is_valid_mv(t, MAX_DURATION))

    def test_a_full_concert_film_is_still_rejected_by_duration(self):
        """Live formats are allowed, but only at single-song length."""
        self.assertTrue(is_valid_mv("[Live Clip] Artist - Song", 300))
        self.assertFalse(is_valid_mv("SMTOWN LIVE Concert Stage", 7200))

    def test_award_show_live_performances_are_not_blocked(self):
        """
        "Live at/from <event>" names an award-show or broadcast performance
        the same way "Live Clip" or "Performance" does, just without either
        of those exact words - it should survive equally.
        """
        for title in ["ROSÉ & Bruno Mars - APT. (Live at the 68th Annual Grammy Awards)",
                      "ROSÉ & Bruno Mars - APT. (live from 2024 MAMA AWARDS)",
                      "ROSÉ & PSY - APT. (live from SUMMERSWAG 2025)"]:
            with self.subTest(title=title):
                self.assertFalse(is_blocked_title(title))
                self.assertTrue(is_valid_mv(title, 200))

    def test_bare_live_without_a_venue_is_still_rejected(self):
        """Only "live at/from/in" is allowlisted - a bare "Live" is not."""
        self.assertTrue(is_blocked_title("BABYMONSTER Live Q&A"))

    def test_missing_duration_defaults_to_rejection(self):
        """catalog passes 0 when a duration lookup failed."""
        self.assertFalse(is_valid_mv("BTS - Dynamite (Official MV)", 0))

    def test_multi_digit_episodes_are_blocked(self):
        for title in (
            "[몬채널][B] EP.525 THE X : NEXUS ENCORE MD&poster shooting",
            "Lee Mu-jin - Night Stage [Open Concert : EP.1599] | KBS KOREA 261122",
            "[THE ORIGIN] EP.04 STAGE | TEAM B 'THRILL RIDE' (THE BOYZ)",
        ):
            with self.subTest(title=title):
                self.assertTrue(mv_filter.is_explicitly_blocked_title(title))
                self.assertTrue(is_blocked_title(title))

    def test_covers_are_blocked_while_real_songs_and_mirrored_original_choreo_survive(self):
        blocked = (
            "cosmosy ‘How You Like That’ Dance Practice (원곡: BLACKPINK) | KCON LA 2026 ver.",
            "CLOSE YOUR EYES ‘미스터(Mr.)’ (Original Song by KARA) Performance Rehearsal | 2026 FANCON",
            "CLOSE YOUR EYES ‘반짝반짝’ (Original Song by Girl’s Day) Performance Rehearsal | 2026 FANCON",
            "OURBIRTHDAY “Love Me Like This” Dance Practice | Original Song by NMIXX",
            "Out of Touch GTA 6 | Hall & Oates Cover | GTA VI Music Video",
            "Song of the Ancients | NieR Replicant OST | Vocal Cover & Music Video | Eve Rak",
            "xikers(싸이커스) - ‘영웅 (英雄; Kick It)’ Cover Dance Practice",
            "[Cover] ENHYPEN JUNGWON - I’ll Show You (Choreography: Alexander Chung)",
            "IRENE, SEULGI, KARINA, WINTER 'Chu~♡' (f(x)) Cover Stage @SMTOWN LIVE 2025-26",
            "[LIVE CLIP] The Weeknd - Out Of Time | Covered by YUJU 유주",
            "[CHOREO-COVER] 공원소녀 GWSN ‘피카부 (Peek-A-Boo)' Dance Practice",
        )
        for title in blocked:
            with self.subTest(blocked=title):
                self.assertTrue(mv_filter.is_explicitly_blocked_title(title))
                self.assertTrue(is_blocked_title(title))

        allowed = (
            "[MV] INFINITE(인피니트) _ Cover Girl (Live Ver.)",
            "A.C.E (에이스) - UNDER COVER M/V",
            "A.C.E(에이스) - UNDER COVER Dance Practice",
            "Stray Kids - Cover Me Official Audio",
            "TAEYEON 태연 'Cover Up' Lyric Video",
            "SUNGJIN - Covered in Love (Official Audio)",
            "[Mirrored] VIXX(빅스)_'Shangri-La' Choreography(도원경 거울모드 안무영상)_1theK Dance Cover Contest",
        )
        for title in allowed:
            with self.subTest(allowed=title):
                self.assertFalse(mv_filter.is_explicitly_blocked_title(title))
                self.assertFalse(is_blocked_title(title))

    def test_medleys_and_intro_combos_are_blocked_while_real_plus_songs_survive(self):
        blocked = (
            "ONEWE(원위) 'Laputa + Alice + Shoot It Out' LIVE CLIP | ONEWE 6th Live Concert 'O! NEW E!volution Ⅵ'",
            "ALPHA DRIVE ONE (알파드라이브원) 2026 MAMA Dance Practice ‘Diamond Hour + Raw Flame + BORN DIRE’ (4K)",
            "ENHYPEN (엔하이픈) 2026 MAMA AWARDS ‘Big Girls Don’t Cry’ & ‘Knife’ Performance Practice",
            "NCT WISH 엔시티 위시 'Everglow+I SPY (2026 MAMA Ver.)' Performance Practice",
            "'Michael Jackson - Jam + Dangerous' Choreography by DKB",
            "Intro+SUN KISS (MAMA ver.) Dance Practice",
            "CLOSE YOUR EYES ‘Intro + Drop That!’ Dance Practice | 2026 KGMA",
            "Stray Kids \"특(S-Class)\" + \"락 (樂) (LALALALA)\" Performance | 2023 Billboard Music Awards",
        )
        for title in blocked:
            with self.subTest(blocked=title):
                self.assertTrue(mv_filter.is_explicitly_blocked_title(title))
                self.assertTrue(is_blocked_title(title))

        allowed = (
            "SHINee 샤이니 'Sherlock•셜록 (Clue + Note)' MV",
            "SEVENTEEN (세븐틴) 'Darl+ing' Official MV",
            "TWICE “ME+YOU” M/V",
            "Weeekly 위클리 'A+' Performance Video",
            "MARK 마크 '+82 Pressin' (Feat. 해찬)' MV",
            "tripleS(트리플에스) +(KR)ystal Eyes ‘Touch+’ MV",
            "TWS (투어스) ‘너+나=7942’ Stage Cam @ 1ST FANMEETING",
            "[IU] 'Havana' Live Clip (2023 IU Fan Concert 'I+UN1VER5E')",
            "FLY TO THE SKY 플라이 투 더 스카이 'Intro + Day By Day' MV",
            "BOBBY - “moon+너가 그러라한다면” MV",
            "GROUP SHINHWA - '세월의 흔적 다 버리고 + 천생연분' Official Music Video",
            "GDM ㅣ우디 (Woody) '두 사람 (Two of us)' OFFICIAL MV : WISH+ EP. 03 [KOR/ENG]",
            "[박서진XSK magic] EP. 03 '꿀팁 (SK 매직 케어 리크루팅 ver)' 뮤직비디오 | Official MV |박서진, MC가 간다",
        )
        for title in allowed:
            with self.subTest(allowed=title):
                self.assertFalse(mv_filter.is_explicitly_blocked_title(title))
                self.assertFalse(is_blocked_title(title))

    def test_videos_about_an_mv_are_blocked_and_not_classified_as_mv(self):
        about_mv = (
            "용준형 (Yong Junhyung) - FLOWER (BTS: Music Video)",
            "BEAST - 'SHOCK' (BTS: Music Video pt.1)",
            "적재 정규 2집 [The LIGHTS] : 'Runaway' & '빛' MV Sketch Film",
            "Hearts2Hearts 하츠투하츠 ‘STYLE’ MV CommentaryㅣCrunchy Hearts EP.4",
            '[SECRET STUDIO] "SLAM" M/V 자체 제작기 Ep.1 | (ENG SUB)',
            "[ARCHIVE X] EP.3 X1 'FLASH' MV SHOOTING DAY 1",
            "[YELLOW DAYS] EP.3 ‘YELLOW’ M/V BEHINDㅣ🎥 주문하신 캠퍼스 로맨스물 말아드립니다",
            "핫펠트(HA:TFELT) - 'Summertime' EP.3 | Music Video Shoot",
            "[윤쿠쿠캠] Ep.3 언제 들어도 명곡! 지룽이의 'In the Rain' M/V 촬영기",
            "1위 팀엔 🍎패드⁉ 좌충우돌 골차의 MV 대항전🎞 | 골든차일드 | CH.GOL-CHA4! Ep.4",
            "'Yukiakari' 뮤직비디오 촬영장 인터뷰 | &TEAM",
            "TEEN TOP ON AIR - 사각지대 뮤직비디오 BEHIND STORY",
            'Lovelyz "Candy Jelly Love" (Behind the MV)',
            "[Behind] 'Young Blood' MV | DRIPPIN(드리핀)",
            "아이유(IU) : [BEHIND] ‘어젯밤 이야기(Eojetbam Iyagi : Last night story)’ M/V Filming",
        )
        for title in about_mv:
            with self.subTest(title=title):
                self.assertTrue(is_blocked_title(title))
                self.assertNotEqual(mv_filter.video_kind(title), "mv")

    def test_making_and_ng_cuts_of_an_mv_are_blocked(self):
        making_or_ng = (
            "[MV] Seo Dahyun(서다현) (tripleS(트리플에스)) _ More Than Yesterday(오늘도 너야) (Making Ver.)",
            "[MV] SEUNGKWAN(승관)(SEVENTEEN) _ Still You (Making Ver.)",
            "2YOON - '24/7' (M/V NG Film)",
            "[MV] Artist _ Song (Making Version)",
            "Artist - 'Song' MV NG Cut",
            "Artist 'Song' M/V Bloopers",
            "Artist 'Song' Music Video Outtakes",
            "Artist 'Song' MV B-Cut",
        )
        for title in making_or_ng:
            with self.subTest(title=title):
                self.assertTrue(mv_filter.is_explicitly_blocked_title(title))
                self.assertTrue(is_blocked_title(title))
        song = "Artist - 'Making Love' (Official MV)"
        self.assertFalse(is_blocked_title(song))
        self.assertEqual(mv_filter.video_kind(song), "mv")

    def test_original_song_by_the_uploading_channel_is_not_a_cover(self):
        own = "KandiSilkWayStar | Live Performance | EP01 'Playground' (Original song by Kandis)"
        other = "KandiSilkWayStar | Live Performance | EP06 'Golden' (Original song by HUNTR/X)"
        self.assertFalse(mv_filter.is_explicitly_blocked_title(own, channel_name="Kandis"))
        self.assertFalse(is_blocked_title(own, channel_name="Kandis"))
        self.assertTrue(mv_filter.is_explicitly_blocked_title(other, channel_name="Kandis"))
        self.assertTrue(mv_filter.is_explicitly_blocked_title(own))

    def test_award_show_practices_without_a_song_are_blocked(self):
        blocked = (
            "JENNIE - 2025 MMA Performance Rehearsal",
            "IVE 아이브 2026 MAMA PERFORMANCE REHEARSAL",
            "LE SSERAFIM (르세라핌) 2026 MAMA AWARDS Dance Practice",
            "ENHYPEN (엔하이픈) 2023 MAMA AWARDS Performance Practice",
            "ATEEZ(에이티즈) - 2025 SBS 가요대전 Performance Practice",
        )
        for title in blocked:
            with self.subTest(blocked=title):
                self.assertTrue(mv_filter.is_explicitly_blocked_title(title))
                self.assertTrue(is_blocked_title(title))

        allowed = (
            "니콜(Nicole) - MAMA 안무영상(Dance Practice)",
            "SF9 – 팡파레(Fanfare) 안무 연습영상(Dance Practice Video) MAMA Performance Ver.",
            "[CHOREOGRAPHY] BTS (방탄소년단) 2020 MAMA ‘ON’ Dance Practice",
            "더보이즈 (THE BOYZ) 주연&큐&선우 ‘Like I Love You' Dance Practice｜2025 KBS 가요대축제",
        )
        for title in allowed:
            with self.subTest(allowed=title):
                self.assertFalse(mv_filter.is_explicitly_blocked_title(title))
                self.assertFalse(is_blocked_title(title))

    def test_video_kind_classifies_real_upload_types(self):
        cases = (
            ('NiziU(니쥬) "Jolly Jolly" M/V', "mv"),
            ("케이시 (Kassy) - Still Blue | Official Video", "mv"),
            ("VIXX 빅스_다이너마이트 (Dynamite)_Music Video", "mv"),
            ("KickFlip(킥플립) “휘청 (Rockin’)” Live Clip", "live_clip"),
            ("'JUST FOR FUN' Live Clip | xikers(싸이커스) 민재 & 수민 & 예찬", "live_clip"),
            ("HYOLYN (효린) ‘My Santa’ Live Clip", "live_clip"),
            ("LIVE CLIPㅣ바다(BADA) - 소란스런 이별", "live_clip"),
            ("WOODZ 'Come into my world!' Live Clip (2026 WOODZ WORLD TOUR Archive. 1)", "stage"),
            ("이승윤 - 웃어주었어 Live Clip @ 2026 부산국제록페스티벌", "stage"),
            ("CL - ‘ICONIC’ (Official Audio)", "audio"),
            ("&TEAM 'Accelerate' Dance Practice (Fix ver.)", "dance_practice"),
            ("Hi-Fi Un!corn - “Crack” Performance Video", "performance"),
            ("izna 'IWALY (사랑으로 남길)'ㅣSpecial Performance Video", "performance"),
            ("LIGHTSUM (ライトサム) - 「メリキス (Merry Kiss)」Dance Performance Video", "performance"),
            ("앰퍼샌드원 (AMPERS&ONE) 'King's Way' Performance MV", "performance"),
            ("[SPECIAL VIDEO] 황민현 (HWANG MIN HYUN) - ‘Know You Better’ Stage Cam @ 2026 황민현 팬미팅", "stage"),
            ("SF9 ‘PRESSURE’ Stage Clip @2026 SF9 LIVE FANTASY #6", "stage"),
            ("dita 'LOOK!' Lyric Visualizer", "visualizer"),
            ("SLEEQ - I Was In The Visualizer", "visualizer"),
            ("담준(DAMJUN) '인당수로 가는 길(I ain't Eve)' Official Lyrics Video", "lyric"),
            ("알레프 (ALEPH) - 피그말리온 & 갈라테이아 (Pygmalion & Galatea lyrics MV)", "lyric"),
            ("[MV] KISS OF LIFE _ SWEAT (Performance Video)", "performance"),
            ("[MV] UNIS(유니스) _ Sky Land, Star Land(하늘땅 별땅)(Performance Video)", "performance"),
            ("[MV] CNBLUE (씨엔블루) _ Still, a Flower (그러나 꽃이었다) (LYRIC VIDEO)", "lyric"),
            ("[MV] KARD(카드) _ Without You (Alok Remix) (Radio Edit) _ VISUALIZER", "visualizer"),
            ("[MV] INFINITE(인피니트) _ Be Mine(내꺼하자) (Dance Version)", "dance_practice"),
            ("[Dance Practice] UP10TION(업텐션) Light (M/V ver.)", "dance_practice"),
            ("NiziU「COCONUT」Performance Video (M/V ver.)", "performance"),
            ("[MV] Huh Gak(허각) _ Crazy Love Song(미친 사랑의 노래) (Live Clip)", "live_clip"),
            ("JENNIE - Mantra MV Rehearsal", "stage"),
            ("IU '라망(L'amant)' Live Clip (2025 IU FAN MEET-UP [Bye, Summer])", "stage"),
            ("ILLIT (아일릿) ‘Tick-Tack’ Official MV (Performance ver.)", "mv"),
            ("aespa 에스파 'Armageddon' MV (Performance Ver.)", "mv"),
            ("[박서진XSK magic] EP. 03 '꿀팁 (SK 매직 케어 리크루팅 ver)' 뮤직비디오 | Official MV |박서진, MC가 간다", "mv"),
        )
        for title, expected in cases:
            with self.subTest(title=title):
                self.assertEqual(mv_filter.video_kind(title), expected)

    def test_non_mv_uploads_mentioning_mv_lose_mv_kind_without_blocking_songs(self):
        song_non_mvs = (
            ("LEE JIN HYUK (이진혁) '5K' 안무 영상 (MV ver.)", "dance_practice"),
            ("82MAJOR(82메이저) ‘뭘 봐 (TAKEOVER)’ MV CHOREOGRAPHY", "dance_practice"),
            ("EVERGLOW - 'SLAY' M/V Performance", "performance"),
            ("포레스텔라(FORESTELLA) - 'Save our lives' M/V Bae Doohoon BEAT Cam (Moonlight/Fixed ver.)", "performance"),
            ("[CHEN-LOG] ‘우리 어떻게 할까요’ MV – Close Up Cam", "performance"),
            ("정승환 '언제라도 어디에서라도' M/V Special Video (정승환 Focus) | Jung Seung Hwan 'Whenever Wherever'", "performance"),
            ("Dreamcatcher(드림캐쳐) 'BONVOYAGE (Farewell Ver.)' MV (Lyrics)", "lyric"),
            ("[MV] 차은우(CHAEUNWOO)(ASTRO) _ 'Focus on me' Official Music Video (Lyric ver.)", "lyric"),
            ("신진주 (JIN JU) - 매화꽃, 봄 (Hoa Mai, Xuân) | MV Lyrics", "lyric"),
            ("BTS (방탄소년단) 'FAKE LOVE' Self MV @Music Bank Encore stage", "stage"),
            ("JONGHYUN 종현 '데자-부 (Déjà-Boo) (feat. Zion.T)' MV (Showcase Stage @SMTOWN THEATRE)", "stage"),
            ("N.Flying (엔플라잉) – 봄이 부시게 (Spring Memories) 김재현 Focused (M/V ver.)", "other"),
            ("UP10TION(업텐션) Destiny (M/V Fix ver.)", "other"),
            ("IVE 아이브 'ELEVEN' MV EXTRA CUT", "other"),
            ("ZEROBASEONE (제로베이스원) 'NOW OR NEVER' MV BONUS CUT", "other"),
            ("Jackson Wang - Cruel (MV Demo)", "other"),
            ("BIGBANG - 'LOSER' M/V SOLO CLIP : T.O.P", "other"),
            ('DAY6 "Beautiful Feeling" M/V Spin-off (Studio ver.)', "other"),
            ("이예준 - 약속 (Photo Music Video)", "other"),
        )
        for title, expected in song_non_mvs:
            with self.subTest(title=title):
                self.assertEqual(mv_filter.video_kind(title), expected)
                self.assertFalse(is_blocked_title(title))

    def test_meta_and_cover_uploads_mentioning_mv_are_blocked_and_other(self):
        meta_or_cover = (
            "Out of Touch GTA 6 | Hall & Oates Cover | GTA VI Music Video",
            "YOO BYUNG JAE - '센치해(SENTIMENTAL)' BY WINNER COVER M/V",
            "Baby One More Time Cover (Cinematic Music Video) Eve Rak",
            "임재범 (Yim Jae Beum) - 여행자 (Traveler) MV (Behind.Ver)",
            "BEAST - '아름다운 밤이야' Music Video (Making Ver)",
            "골든차일드(Golden Child) '나침반' MV(Sketch ver.)",
            "BOYNEXTDOOR (보이넥스트도어) [WHO!] MV Highlight",
            '"락 (樂) (LALALALA)" M/V | [Stray Kids : Docuseries]',
            "JEONGHAN X WONWOO (SEVENTEEN) '어젯밤 (Guitar by 박주원)' Official MV｜Director's Note",
            "Gain's Sixth Sense(Unseen in the MV)",
            "선미(SUNMI) 'STRANGER' MV Short Film : Who is STRANGER #1 - Writer's block",
            "[MV] SOHEE(소희) _ Lady Monster (MV Film Dialogue)",
            "[황민호] 박진영 (J.Y.Park) 'FEVER' M/V PARODY 뮤비패러디",
            "[FMV] 산이 LOVESICK M/V by 김종선",
            "쉬는 시간 소울 형들이랑 'HIGH BEAM' MV 보기 | Xtra",
            "14년을 함께한 반려견과 MV 출연  (오래있어줘-조정민X아크)",
            "[OMG MV-번외편] SoYou(소유), Kwon Soonil(권순일), Park Yongin(박용인)(Urban Zakapa) _ The Space Between(틈)",
            "VERIVERY - 반할 수밖에 (DIY M/V 상영회 직캠 ver.)",
            "TWICE「STAY BY MY SIDE」Making Music Video",
            "TRI.BE(트라이비) 둠둠타(DOOM DOOM TA) MV 500만뷰 달성🎉",
            "[Special] ONEUS(원어스) - '태양이 떨어진다 (Twilight)' MV 공약 스페셜 안무 영상",
        )
        for title in meta_or_cover:
            with self.subTest(title=title):
                self.assertEqual(mv_filter.video_kind(title), "other")
                self.assertTrue(is_blocked_title(title))

    def test_underscore_joined_meta_titles_are_blocked_and_other(self):
        for title in (
            "길구봉구(GB9) - HIGHLIGHT MEDLEY_Lyric ver.",
            "오마이걸(OH MY GIRL)_비밀정원(Secret Garden)_MV Making",
            "SHINHWA 13TH - TOUCH_MV TEASER_CLIP#1_MINWOO & ERIC",
        ):
            with self.subTest(title=title):
                self.assertEqual(mv_filter.video_kind(title), "other")
                self.assertTrue(is_blocked_title(title))

    def test_official_mvs_with_trailing_metadata_keep_mv_kind(self):
        official_mvs = (
            'ITZY "WANNABE" M/V @ITZY',
            "RIIZE 라이즈 'Inside My Love' MV | ODYSSEY - The 1st Album",
            "LE SSERAFIM (르세라핌) 'Perfect Night' OFFICIAL M/V with OVERWATCH 2",
            "BTS (방탄소년단) 'Life Goes On' Official MV : in the forest",
            "서태지(SEOTAIJI) - 모아이(MOAI) M/V (4k)",
            "VERIVERY - '딱 잘라서 말해 (From Now)' DIY M/V (Produced by VERIVERY)",
            "TEEN TOP - CLAP ENCORE (박수 앙코르) MV",
            "ILLIT (아일릿) 'bomb' Brand Film (little monster MV)",
            "A.C.E (에이스) - UNDER COVER M/V",
        )
        for title in official_mvs:
            with self.subTest(title=title):
                self.assertEqual(mv_filter.video_kind(title), "mv")
                self.assertFalse(is_blocked_title(title))

    def test_styled_unicode_format_markers_and_medleys_are_classified_consistently(self):
        self.assertFalse(is_blocked_title("HYOLYN (효린) ‘𝑴𝒚 𝑺𝒂𝒏𝒕𝒂’ 𝑳𝒊𝒗𝒆 𝑪𝒍𝒊𝒑"))
        self.assertEqual(mv_filter.video_kind("HYOLYN (효린) ‘𝑴𝒚 𝑺𝒂𝒏𝒕𝒂’ 𝑳𝒊𝒗𝒆 𝑪𝒍𝒊𝒑"), "live_clip")
        self.assertFalse(is_blocked_title("안예은 (AHN YEEUN) - '𝐃𝐄𝐍𝐘' 𝐎𝐟𝐟𝐢𝐜𝐢𝐚𝐥 𝐌/𝐕"))
        self.assertEqual(mv_filter.video_kind("안예은 (AHN YEEUN) - '𝐃𝐄𝐍𝐘' 𝐎𝐟𝐟𝐢𝐜𝐢𝐚𝐥 𝐌/𝐕"), "mv")
        self.assertTrue(is_blocked_title("Artist 'Song' 𝑻𝒆𝒂𝒔𝒆𝒓 Official MV"))
        self.assertTrue(mv_filter.is_explicitly_blocked_title("Artist 'Song' 𝑻𝒆𝒂𝒔𝒆𝒓 Official MV"))
        self.assertTrue(mv_filter.is_explicitly_blocked_title(
            "Stray Kids 『“My Pace-Japanese ver.-”＆“Double Knot -Japanese ver.-”』Dance Practice Video"
        ))

    def test_korean_subtitled_foreign_uploads_and_shorts_promos_are_blocked(self):
        blocked = (
            "[MV] 칼리 레이 젭슨 (Carly Rae Jepsen) - Run Away With Meㅣ한글자막 뮤직비디오",
            "[한글가사 MV] 자라 라슨 (Zara Larsson) - Blue Moon",
            "[한글 가사 MV] 리사 (LISA) - Tarantino",
            "Artist - Song Official MV 한글 번역",
            "테디 스윔스 (Teddy Swims) - Perfect Man (Live from Green Room Sessions) 가사 번역 라이브",
            "Artist - Song Official MV 가사 해석",
            "범진 (BUMJIN) - 너의 눈을 바라보면 MV #Shorts",
            "Artist - Song Official MV #shorts",
            "CL - 'ICONIC' M/V OUT NOW!",
            "CL - 'ICONIC' MV OUT NOW",
        )
        for title in blocked:
            with self.subTest(blocked=title):
                self.assertTrue(mv_filter.is_explicitly_blocked_title(title))
                self.assertTrue(is_blocked_title(title))
                self.assertFalse(is_valid_mv(title, 200))
                self.assertEqual(mv_filter.video_kind(title), "other")

        allowed = (
            "[MV] LATENCY(레이턴시) _ STUPID",
            "범진 (BUMJIN) - 너의 눈을 바라보면 (In Your Eyes) MV",
            "CL - ‘ICONIC’ M/V",
            "Artist - Song Official MV #shortstory",
        )
        for title in allowed:
            with self.subTest(allowed=title):
                self.assertFalse(mv_filter.is_explicitly_blocked_title(title))
                self.assertFalse(is_blocked_title(title))
                self.assertTrue(is_valid_mv(title, 200))

    def test_ai_music_marker_rejects_explicit_titles_and_tags_without_false_positives(self):
        marked_titles = (
            "Artist - Song (Suno Official MV)",
            "Artist - Song [Udio] Official MV",
            "Artist - Song AI MV",
            "Artist - Song AI M/V",
            "Artist - Song AI Music",
            "Artist - Song AI Music Video",
            "아티스트 - 노래 생성형 AI MV",
            "아티스트 - 노래 생성형AI MV",
            "Artist - Song_AI_MV",
            "아티스트 - 수노 Official MV",
            "아티스트 - 노래 AI 뮤직비디오",
            "아티스트 - 노래 AI 뮤비",
            "아티스트 - 노래 AI 음악 MV",
        )
        for title in marked_titles:
            with self.subTest(marked_title=title):
                self.assertTrue(mv_filter.contains_ai_music_marker(title))
                self.assertTrue(mv_filter.is_explicitly_blocked_title(title))
                self.assertTrue(is_blocked_title(title))
                self.assertFalse(is_valid_mv(title, 200))
                self.assertEqual(mv_filter.video_kind(title), "other")

        benign = "신동댕동 '왕관 대신 체크' MV"
        self.assertFalse(mv_filter.contains_ai_music_marker(benign))
        self.assertFalse(is_blocked_title(benign))
        self.assertTrue(is_valid_mv(benign, 200))
        for tag in (
            "Suno", "Udio", "AI MV", "AI M/V", "AI Music", "AI Music Video",
            "생성형 AI", "생성형AI", "수노", "AI 뮤직비디오", "AI 뮤비", "AI 음악",
        ):
            with self.subTest(tag=tag):
                self.assertTrue(mv_filter.contains_ai_music_marker(benign, tags=[tag]))
                self.assertFalse(is_valid_mv(benign, 200, tags=[tag]))

        marked_descriptions = (
            "이 노래는 수노(Suno)로 만들었고 뮤비도 직접 편집했습니다.",
            "Suno로 만든 첫 곡입니다.",
            "Track made with Suno AI and mastered in Logic.",
            "Full song at https://suno.com/song/123",
            "Instrumental generated by Udio.",
        )
        for desc in marked_descriptions:
            with self.subTest(marked_description=desc):
                self.assertTrue(mv_filter.contains_ai_music_marker(benign, description=desc))
                self.assertFalse(is_valid_mv(benign, 200, description=desc))

        safe_desc = "Directed by Studio X. VFX and AI upscaling by Post House."
        self.assertFalse(mv_filter.contains_ai_music_marker(benign, description=safe_desc))
        self.assertTrue(is_valid_mv(benign, 200, description=safe_desc))

        safe_titles = (
            "PLAVE(플레이브) 'WAY 4 LUV' M/V",
            "BTS (방탄소년단) 'Dynamite' Official MV",
            "IVE 아이브 'I AM' MV",
            "AIMYON - Marigold Official Music Video",
            "DAIGO - Song Official MV",
            "SHINee 샤이니 'Replay' MV",
            "KAI 카이 'Mmmh' MV",
            "MAI - Song Official MV",
            "TAI - Song Official MV",
            "YAI - Song Official MV",
            "ENHYPEN SUNOO - Song Live Clip",
            "김선우 - Song Official MV",
            "스노우 - 겨울 노래 Official MV",
            "밤하늘에 수놓다 Official MV",
            "수노래방 라이브 Official MV",
            "Studio Choom - Artist Performance Video",
            "Artist - Song (Official Audio)",
        )
        for title in safe_titles:
            with self.subTest(safe_title=title):
                self.assertFalse(mv_filter.contains_ai_music_marker(title, tags=[title], description=safe_desc))
                self.assertFalse(mv_filter.is_explicitly_blocked_title(title))
                self.assertTrue(is_valid_mv(title, 200, tags=[title], description=safe_desc))

    def test_non_song_promo_formats_and_instrumental_solos_are_blocked(self):
        blocked = (
            "강다니엘(KANGDANIEL) - [Glow to Haze] Audio Guide",
            "정재형 Jung Jae Hyung 'Avec Piano'|AUDIO GUIDE",
            'DAY6 - "Like a flowing wind(마치 흘러가는 바람처럼)" WONPIL Guide Audio',
            'DAY6 - "Afraid" SUNGJIN Guide Audio',
            "Artist - Album Voice Guide | Official Audio",
            "Artist - Album Listening Guide | Official Audio",
            "Artist - Album Guide | Official Audio",
            "Artist - Track Guide | Official Audio",
            "Artist - Song Guide Video | Official Audio",
            "Artist - Song Guide Track | Official Audio",
            "Artist - Song Guide Ver. | Official Audio",
            "Artist - Song Guide Version | Official Audio",
            "아티스트 - 앨범 오디오 가이드 Official Audio",
            "아티스트 - 앨범 오디오가이드 Official Audio",
            "아티스트 - 노래 가이드 영상 Official Audio",
            "HENRY - JOURNEY [Audio Highlights]",
            "QI.X jiGook 'Song' Performance Highlight Clips",
            "ONEWE '點 : The Quiver' HIGHLIGHT LYRICS BOOK",
            "ONEWE '面 : Unknown Atlas' HIGHLIGHT LYRICS BOOK",
            "LEE CHAE YEON WATERBOMB BUSAN 2024 Stage Highlights",
            "Artist - Album Highlights Official Audio",
            "Artist - Track Highlights Official Audio",
            "Artist - Song Highlights Official Audio",
            "Artist - Concert Highlights Stage",
            'TWICE "ONE SPARK" Lyrics Behind+Snippet',
            "Artist - Song Lyric Behind | Lyric Video",
            "Artist - Song Snippet Official Audio",
            "Artist - Song Audio Preview",
            "Artist - Song Audio Teaser",
            "Artist - Song Audio Trailer",
            "Artist - Song Audio Spoiler",
            "Artist - Song Audio Sampler",
            "Artist - Song Audio Snippet",
            'GOT7 "NANANA" [LYRIC ASMR]',
            "SUPER JUNIOR-K.R.Y. 'When We Were Us' Lyric ASMR",
            "TREASURE 'JIKJIN' LYRIC ASMR",
            "Ha Hyun Sang 'Song' Lyric Asmr",
            "DONGHAE 'California Love' Lyric Calligraphy ASMR",
            "TEEN TOP 'To You' ASMR ver. | Dance Practice Video",
            "Artist 'Song' (ASMR Version) Official Audio",
            "이진아 ‘냠냠냠’ Piano Solo • Lee Jin Ah ‘Yum Yum Yum’ / Live Performance",
            "Artist 'Song' Violin Solo | Live Clip",
            "Artist 'Song' Cello Solo | Official Audio",
            "Artist 'Song' Flute Solo | Official Audio",
            "Artist 'Song' Harp Solo | Official Audio",
            "Artist 'Song' Saxophone Solo | Official Audio",
            "Artist 'Song' Sax Solo | Official Audio",
            "Artist 'Song' Guitar Solo | Live Clip",
            "Artist 'Song' Drum Solo | Stage",
            "Artist 'Song' Bass Solo | Live Clip",
            "Artist 'Song' Organ Solo | Official Audio",
            "Artist 'Song' Trumpet Solo | Live Clip",
            "Artist 'Song' Clarinet Solo | Official Audio",
            "공원소녀(GWSN) - Puzzle Moon(퍼즐문) Point Dance Tutorial",
            "Artist 'Song' Dance Tutorial | Choreography",
            "Artist 'Song' Choreography Tutorial | Dance Practice",
            "Artist 'Song' 𝐀𝐮𝐝𝐢𝐨 𝐆𝐮𝐢𝐝𝐞",
            "Artist 'Song'_Audio_Highlights",
            "Artist 'Song' 𝐋𝐲𝐫𝐢𝐜 𝐀𝐒𝐌𝐑",
            "Artist 'Song' 𝑷𝒊𝒂𝒏𝒐 𝑺𝒐𝒍𝒐 | Live Performance",
            "Artist_Song_Point_Dance_Tutorial",
        )
        for title in blocked:
            with self.subTest(blocked=title):
                self.assertTrue(mv_filter.is_explicitly_blocked_title(title))
                self.assertTrue(is_blocked_title(title))
                self.assertFalse(is_valid_mv(title, 200))
                self.assertEqual(mv_filter.video_kind(title), "other")

    def test_highlight_solo_and_acoustic_vocal_lookalikes_are_kept(self):
        allowed = (
            "Highlight - Alone (Official MV)",
            "[MV] SEVENTEEN(세븐틴) _ HIGHLIGHT",
            "[MV] Blue Smile(블루 스마일) - Highlight",
            "QWER '불꽃놀이(Make Our Highlight)' STAGE CAM | 'MANITO' SHOWCASE",
            "[WE : Dream Chaser] ONEWE(원위) '별 헤는 밤 (The Starry Night)' │Highlight LIVE CLIP",
            'Twitch Highlights "중앙대 행사, 노래방" Live Performance At CAU, Karaoke, Etc',
            "JENNIE 'SOLO' M/V",
            "선우정아 (swja) - ‘포옹 (Solo Ver.)’ with 425 hugs [Lyric Video]",
            "BARA - 광명진언 Mantra of Light (Jazz Ver.) Official M/V",
            "JENNIE - ‘You & Me (Jazz ver.)’ LIVE CLIP",
            "치즈 (CHEEZE) - Room #501 (JAZZ Rmx) [Official Audio]",
            "[MV] 10CM _ Follow Your Steps(춤) (Feat. BIBI(비비)) (Piano ver.) (Live Clip)",
            "로이킴 (Roy Kim) - 달리 표현할 수 없어요 (No Words Can Say) Live Clip (Piano ver.)",
            "선우정아 (swja) - 뒹굴뒹굴 (Piano Trio ver) [Audio Visualizer]",
        )
        for title in allowed:
            with self.subTest(allowed=title):
                self.assertFalse(mv_filter.is_explicitly_blocked_title(title))
                self.assertFalse(is_blocked_title(title))
                self.assertTrue(is_valid_mv(title, 200))
                self.assertNotEqual(mv_filter.video_kind(title), "other")

    def test_non_vocal_tags_reject_ensemble_and_karaoke_uploads_while_keeping_vocal_tags(self):
        jazz_mv = "[STATION] 요한킴 X 황호규 '우리들의 맹세 (The Promise of H.O.T.) (Jazz Ver.)' MV"
        self.assertFalse(is_blocked_title(jazz_mv))
        self.assertTrue(is_valid_mv(jazz_mv, 210))
        self.assertTrue(mv_filter.contains_non_vocal_tag(["SM Classics", "STATION"]))
        self.assertFalse(is_valid_mv(jazz_mv, 210, tags=["SM Classics", "STATION"]))

        blocked_tags = (
            "SM Classics",
            "SM_Classics",
            "𝐒𝐌 𝐂𝐥𝐚𝐬𝐬𝐢𝐜𝐬",
            "SM Jazz Trio",
            "서울시향",
            "서울시립교향악단",
            "코리안 필하모닉",
            "off-vocal",
            "Off Vocal",
            "Karaoke Ver.",
            "Karaoke Version",
            "노래방 버전",
            "노래방버전",
        )
        for tag in blocked_tags:
            with self.subTest(blocked_tag=tag):
                self.assertTrue(mv_filter.contains_non_vocal_tag([tag]))
                self.assertFalse(is_valid_mv(jazz_mv, 210, tags=[tag]))

        vocal_cases = (
            ("[MV] 케이시(Kassy) _ '행복하니(Are you fine)'", ["케이시", "inst", "발라드"]),
            ("JENNIE - ‘You & Me (Jazz ver.)’ LIVE CLIP", ["JENNIE", "jazz"]),
            ("BTS - Dynamite (Official MV)", None),
            ("BTS - Dynamite (Official MV)", []),
            ("BTS - Dynamite (Official MV)", ()),
        )
        for title, tags in vocal_cases:
            with self.subTest(title=title, tags=tags):
                self.assertFalse(mv_filter.contains_non_vocal_tag(tags))
                self.assertTrue(is_valid_mv(title, 200, tags=tags))


def _verdicts(title, channel_name=None):
    return {
        flag: (
            mv_filter.is_valid_mv(title, 220, channel_name=channel_name, attach_only=flag),
            mv_filter.is_attach_only_stage(title, attach_only=flag),
            mv_filter.video_kind(title, attach_only=flag),
        )
        for flag in (False, True)
    }


class SingleSongEventStageTest(unittest.TestCase):
    """Official single-song stages at events, award shows, and live-session series."""

    ADMITTED = (
        "화사 (HWASA) - ‘Good Goodbye’ at 싸이흠뻑쇼 SUMMERSWAG 2026",
        "화사 (HWASA) - ‘Good Goodbye’ at Rock in Rio 2026",
        "HWASA 'Good Goodbye' at 연세대학교 | 2026 연세여 사랑한다",
        "HWASA 'Good Goodbye' at 연세대학교🦅 | 2026 연세여 사랑한다  #화사 #HWASA #GoodGoodbye #PNATION #피네이션",
        "HWASA (화사) - Good Goodbye [The 46th Blue Dragon Film Awards] | KBS WORLD TV 251219",
        "화사 (HWASA) ‘Good Goodbye’ | Record Delivery | Self Recording @HWASA's Home",
        "화사 (HWASA) ‘Good Goodbye’ | Record Delivery | Self Recording",
        "Artist 'Song' | 레코드 딜리버리 | 셀프 레코딩",
        "Girls' Generation 少女時代 'LOVE&GIRLS' at UNIVERSAL STUDIOS JAPAN®",
        "Big Ocean ‘Glow’ at the 2025 Seoul Senior Fashion Show #BigOcean #빅오션",
        "HyunA ‘Attitude’ AT AREA",
        "“Radio” at 12/25 Fan Meet 📻",
        "Kim Jang Hoon 'Shiny Day' at Toronto (with 유희열)",
        "BTS (방탄소년단) 'Butter' @ 2021 American Music Awards",
        "LIM KIM - ULT [The 45th Blue Dragon Film Awards] | KBS WORLD TV 241214",
        "ZICO - SPOT! (feat. JENNIE) [The 45th Blue Dragon Film Awards] | KBS WORLD TV 241214",
        "Kang Seungyoon - She Woke Me Up [2025 KBS Drama Awards] | KBS WORLD TV 260225",
        "[5th GAONCHART K-POP AWARDS] So Chan Whee(소찬휘) - Tears",
        "[2024 시상식 축하공연] Artist - Song",
    )

    def test_single_song_event_award_and_session_stages_attach_as_live(self):
        for title in self.ADMITTED:
            with self.subTest(title=title):
                for flag, (valid, attach_stage, kind) in _verdicts(title).items():
                    self.assertTrue(valid, f"attach_only={flag}")
                    self.assertTrue(attach_stage, f"attach_only={flag}")
                    self.assertIn(kind, ("stage", "live_clip"), f"attach_only={flag}")
                    self.assertEqual(mv_filter.view_source_bucket(title, video_kind=kind), "LIVE")
                self.assertEqual(mv_filter.view_source_bucket(title), "LIVE")

    def test_live_session_series_classify_as_live_clip(self):
        for title in (
            "화사 (HWASA) ‘Good Goodbye’ | Record Delivery | Self Recording",
            "Artist 'Song' | 레코드 딜리버리 | 셀프 레코딩",
        ):
            for flag in (False, True):
                with self.subTest(title=title, attach_only=flag):
                    self.assertEqual(mv_filter.video_kind(title, attach_only=flag), "live_clip")

    def test_prose_non_song_and_derived_event_titles_stay_out(self):
        blocked = (
            # Prose around a quoted phrase, or a lowercase place after "at".
            "JISOO honored with the ‘Rising Star Award’ at Canneseries 2026#JISOO #Canneseries",
            "[HAPPY CAM] ~🐚TAEYEON being 'HAPPY' at the Aquarium🐬~",
            "\"What I eat\" at my new home 🍎🥦🍳🥐🥑🥩",
            "Starin' at the stars💫",
            "Sang 'Lalala means I love you' at a longtime fan's Wedding🎶",
            "[HIT Village] What if ENHYPEN sang BTS's 'I NEED U' at karaoke in the OOO version?🎤 (ENG SUB)",
            "ZB1 at 2025 MAMA AWARDS🏆",
            # Award-show content without one performed song.
            "Grand Award [2023 KBS Drama Awards] | KBS WORLD TV 231231",
            "Entertainer of the Year Award PT. 2 [2025 KBS Entertainment Awards] | KBS WORLD TV 260102",
            "[2015 MelOn Music Awards] Part.1 (1부)",
            "[MMA 2021] TOP 10 수상소감 -  릴보이 (lIIBOI) | MELON MUSIC AWARDS 2021",
            "[SPEECH] BTS (방탄소년단) Acceptance Speech (수상소감) @ the 9th Shorty Awards",
            "LE SSERAFIM (르세라핌) The 39th GOLDEN DISC AWARDS Dress Rehearsal",
            "Artist - Red Carpet [The 38th Golden Disc Awards]",
            "Artist - Song Backstage [2025 Seoul Music Awards]",
            "Artist 'Song' at Rock in Rio 2026 Backstage",
            "[제 30회 골든디스크 어워즈] 디지털 음원부분 - 풀영상_3",
            "'Gas On It' Special Clip (Feat. 킥킥어워즈)",
            "나하은 (Na Haeun) - 2018 멜론 뮤직 어워드 베스트 댄스 후보소개 댄스 (2018 Melon Music Awards Best Dance Nominees Dance)",
            # Medleys and covers at award shows.
            "Sajja Boys 사짜 보이즈 - Your Idol + Soda Pop [2025 KBS Entertainment Awards] | KBS WORLD TV 260102",
            "Forestella 포레스텔라 - DESPACITO (Luis Fonsi) [2025 KBS Entertainment Awards] | KBS WORLD TV 260102",
            "화사 (HWASA) - ‘So Cute + Good Goodbye’ at 2025 MAMA AWARDS",
            "BIGBANG - ‘뱅뱅뱅(BANG BANG BANG)’ + ‘맨정신(SOBER)’ + ‘FANTASTIC BABY’ 1107 MELON MUSIC AWARDS",
            # Derived clips of an event stage.
            "HWASA ‘Good Goodbye’ Rehearsal Behind at 싸이흠뻑쇼 SUMMERSWAG 2026 💦 #화사 #HWASA",
            "HWASA 'Good Goodbye' at Rock in Rio 2026 (HWASA FanCam)",
            "HWASA 'Good Goodbye' 직캠 at Rock in Rio 2026",
            "HWASA 'Good Goodbye' at Rock in Rio 2026 Reaction",
            "HWASA 'Good Goodbye' at Rock in Rio 2026 #Shorts",
            "화사 (HWASA) ‘Good Goodbye’ | Record Delivery | Self Recording Behind",
            "화사 (HWASA) ‘Good Goodbye’ | Record Delivery | Teaser",
        )
        for title in blocked:
            with self.subTest(title=title):
                for flag in (False, True):
                    self.assertFalse(mv_filter.is_valid_mv(title, 220, attach_only=flag), f"attach_only={flag}")

    def test_good_goodbye_rejections_keep_their_verdict(self):
        blocked = (
            ("화사 (HWASA) - 'Good Goodbye' MV Behind The Scenes", "Hwasa"),
            ("화사 (HWASA) - ‘Good Goodbye’ Music Show Behind The Scenes 👋", "Hwasa"),
            ("화사 (HWASA) - 'Good Goodbye' MV Reaction", "Hwasa"),
            ("화사 (HWASA) - ‘Good Goodbye' 응원법 (Cheering Guide)", "Hwasa"),
            ("'Good Goodbye' 화사 (HWASA) Covered by ZEROBASEONE (제로베이스원) TAE RAE", "Zerobaseone"),
            ("화사 - 'Good Goodbye(굿굿바이)' 이지혜 COVER", "Lee Ji-hye"),
            ("[#2026MAMA] 화사 (HWASA) - So Cute + Good Goodbye | Mnet 261121 방송", "Mnet K-POP"),
            ("[#2026MAMA] REACTION CAM ♬ 화사 (HWASA) - So Cute + Good Goodbye", "Mnet K-POP"),
            ("[MPD직캠] 화사 직캠 4K 'Good Goodbye' (HWASA FanCam) | @MCOUNTDOWN_2025.10.23", "M2"),
            ("[얼빡직캠 4K] 화사 'Good Goodbye' (HWASA Facecam) @뮤직뱅크(Music Bank) 251017", "KBS Kpop"),
            ("[#음중풀캠] HWASA (화사) – Good Goodbye FullCam | 쇼! 음악중심 | MBC251018", "MBCkpop"),
        )
        for title, channel_name in blocked:
            with self.subTest(title=title):
                self.assertFalse(mv_filter.is_valid_mv(title, 220, channel_name=channel_name, attach_only=True))
        broadcast_stage = "[2025 MCD SUMMER AWARDS] G-DRAGON - TOO BAD (feat. Anderson .Paak) #엠카운트다운 EP.899 | Mnet 250731 방송"
        self.assertTrue(mv_filter.is_valid_mv(broadcast_stage, 220, attach_only=True))
        self.assertTrue(mv_filter.is_attach_only_stage(broadcast_stage, attach_only=True))

    def test_alternate_camera_angles_are_blocked_on_every_channel(self):
        cams = (
            ("[HomeTheaterFullCam4K] Billlie 'ZAP' @SBSKPOPCON Billlie COMEBACK SHOWCASE 260506", None),
            ("[In-Room 1st Row FullCam 4K] &TEAM 'Love Jang' @UNVEIL &TEAM COMEBACK SHOWCASE 260908", None),
            ("[Front Row at Home Full Cam 4K] EPEX 'ECHO' @SBSKPOPCON EPEX COMEBACK SHOWCASE 260609", None),
            ("[#음중풀캠8K] NAYEON (나연) – ABCD 풀캠 | 쇼! 음악중심 | MBC240615방송", None),
            ("[초고화질 8K] 아일릿 'Magnetic' (ILLIT FullCam)│@SBS Inkigayo 240331", None),
            ("[Full Cam] TXT(투모로우바이투게더) - Good Boy Gone Bad (4K) | @TXT COMEBACKSHOW : Thursday's Child", None),
            ("[SkyCam4K] ITZY 'TUNNEL VISION' (ITZY Sky Cam) @SBS Inkigayo 251116", None),
            ("[4K Sky Cam] CORTIS 'What You Want' @SBS Inkigayo 250824", None),
            ("[Air Cam4K] Kiiikiii '404(New Era)' (KiiiKiii Sky Cam) @SBS Inkigayo 260201", None),
            ("[AirCam4K] NEXZ 'Beat-Boxer' (NEXZ Sky Cam) @SBS Inkigayo 251102", None),
            ("[항공캠4K] 정국 'Seven (feat. Latto)' (Jung Kook Sky Cam) @SBS Inkigayo 230730", None),
            ("[VVS] VANNER 'PURGE DAY' (FULL CAM) @PEAK TIME CONCERT", "Vanner"),
            ("TEEN TOP 'Everglow (Stage Performance Full Cam)' @2026 TEEN TOP CONCERT", "Teen Top"),
            ("WINNER - HOLIDAY IN THE CITY 'I LOVE U' STAGE FULL CAM", "Winner"),
            ("AIMERS 또 한번의 겨울 Special Live Clip (Full Cam Fix ver.)", "Aimers"),
        )
        for title, channel_name in cams:
            for attach_only in (False, True):
                with self.subTest(title=title, attach_only=attach_only):
                    self.assertTrue(mv_filter.is_explicitly_blocked_title(
                        title, channel_name=channel_name, attach_only=attach_only
                    ))
                    self.assertFalse(mv_filter.is_valid_mv(
                        title, 220, channel_name=channel_name, attach_only=attach_only
                    ))
        for title in ("Artist 'Full Camera Roll' Official MV", "Artist 'Fair Camp' Official MV"):
            for attach_only in (False, True):
                with self.subTest(title=title, attach_only=attach_only):
                    self.assertTrue(mv_filter.is_valid_mv(
                        title, 220, channel_name="Artist", attach_only=attach_only
                    ))

    def test_dance_practice_full_cam_version_stays_in_the_dance_bucket(self):
        titles = (
            ("Stray Kids \"Get Cool\" Dance Practice (Full Cam Ver.)", "Stray Kids"),
            ("Stray Kids \"I am YOU\" Dance Practice (Full Cam Ver.)", "Stray Kids"),
            ("ARTIST 'Song' Choreography (Full Cam Ver.)", "ARTIST"),
            ("ARTIST 'Song' Choreography Video (Full Cam ver.)", "ARTIST"),
        )
        for title, channel_name in titles:
            for attach_only in (False, True):
                with self.subTest(title=title, attach_only=attach_only):
                    self.assertFalse(mv_filter.is_explicitly_blocked_title(
                        title, channel_name=channel_name, attach_only=attach_only
                    ))
                    self.assertTrue(mv_filter.is_valid_mv(
                        title, 220, channel_name=channel_name, attach_only=attach_only
                    ))
                    kind = mv_filter.video_kind(title, attach_only=attach_only)
                    self.assertEqual(kind, "dance_practice")
                    self.assertEqual(mv_filter.view_source_bucket(title, kind), "DANCE")


class AnchoredBroadcastStageTest(unittest.TestCase):
    def test_single_song_stage_shapes_are_admitted_on_attach_only_channels(self):
        titles = (
            "RESCENE(리센느) – Deja Vu l Show Champion l EP.563 l 250716",
            "[COMEBACK] 라이즈(RIIZE) - Boom Boom Bass l Show Champion l EP.523 l 240626",
            "[HOT DEBUT] 율(YUL) – 아니라고 말해요 l Show Champion l EP.562 l 250709",
            "[최초 공개] fromis_9 - DM (프로미스나인 - 디엠) | Show Champion | EP.421",
            "OMEGA X - WHAT'S GOIN' ON (오메가엑스 - 왓츠 고잉 온) | Show Champion | EP.411",
            "빌리 - 댕! (호커스 포커스) l #쇼챔피언┃EP.497",
            "KINGDOM, Black Crown(킹덤,Black Crown) [THE SHOW 211026]",
            "VERIVERY, TRIGGER (베리베리, TRIGGER) [THE SHOW 210831] UHD",
            "Give Me Love – cosmosy [THE SHOW] 261110 방송",
            "Diamond Hour – ALPHA DRIVE ONE [THE SHOW] Broadcast on 09/01/26",
            "[COMEBACK] Hearts2Hearts(하츠투하츠) - FOCUS l Show Champion l EP.575 l 251029",
            "Hearts2Hearts (하츠투하츠), FOCUS [THE SHOW 251028]",
            "ILLIT (아일릿) 축하공연 〈♬ 체포하겠어〉 [제47회 청룡영화상 시상식] | KBS 261125 방송",
            "김원준(Kim Won-jun) 축하공연 〈♬ Show〉 [제47회 청룡영화상 시상식] | KBS 261125 방송",
            "김민하 (Kim Min Ha) 축하공연 〈♬ That’s Life〉 [제5회 청룡시리즈어워즈] | KBS 260731 방송",
            "미각보이즈(MIGAKBOYS) with 황석호(이상이) 축하공연 〈♬ My Flavor〉 [제5회 청룡시리즈어워즈] | KBS 260731 방송",
        )
        for title in titles:
            with self.subTest(title=title):
                self.assertTrue(mv_filter.is_valid_mv(title, 220, channel_name="Broadcaster", attach_only=True))
                self.assertEqual(mv_filter.video_kind(title, attach_only=True), "stage")
                self.assertTrue(mv_filter.is_attach_only_stage(title, attach_only=True))

    def test_unknown_leading_tags_and_segments_stay_blocked(self):
        titles = (
            "[덕질캡처용♥CLEAN] KEYVITUP (키빗업) - NAGARI l Show Champion l EP.621 l 261202",
            "[For Fan Captures♥CLEAN] AMPERS&ONE - King’s Way | Show Champion | EP.621 | 12/02/26",
            "[STAGE:ON] SAY MY NAME (세이마이네임) - 꾸꾸꾸+8llowme l Show Champion l EP.618 l 261111",
            "[SPECIAL STAGE] 이펙스(EPEX) - 예쁘다 (원곡 : SEVENTEEN) l Show Champion l EP.500 l 231115",
            "[쇼챔 1위] 5월 2주 챔피언송 <LE SSERAFIM - UNFORGIVEN> 앵콜 Full ver. l Show Champion l EP.475",
            "[STAGE CHAMPION] SHOW CHAMPION 560회 BEST CLIP TOP3✨ l Show Champion l EP.561 l 250702",
            "[JJaeLiView] AEN [THE SHOW] 09/01/26 Broadcast",
            "(OLD VER.) EVERGLOW, PLAYER [THE SHOW 200324]",
            "(CLEAN.VER) IZ*ONE, FIESTA [THE SHOW 200225]",
            "fromis_9, LOVE RUMPUMPUM [THE SHOW, Fancam, 190716] 60P",
            "김윤아 (Kim Yun A) 축하공연 〈♬ Going Home + 타인의 고통 + 장밋빛 인생〉 [제47회 청룡영화상 시상식] | KBS 261125 방송",
            "최예나 (YENA) 축하공연 〈♬ 네모네모(NEMONEMO) + 캐치캐치(Catch Catch)〉 [제5회 청룡시리즈어워즈] | KBS 260731 방송",
            "Tiger JK with Mimi of Oh My Girl + Lee Eun-ji Special Performance 〈♬ Angel + Good Life + Monster〉",
            "[청룡직캠] 아일릿(ILLIT) 이로하(IROHA) 직캠 - 체포하겠어 (You’re Under Arrest) [제47회 청룡영화상 시상식] | KBS 방송",
            "[청룡풀캠] 아일릿(ILLIT) - 체포하겠어 (You’re Under Arrest) [제47회 청룡영화상 시상식] | KBS 방송",
        )
        for title in titles:
            with self.subTest(title=title):
                self.assertTrue(mv_filter.is_blocked_title(title, channel_name="Broadcaster", attach_only=True))

    def test_cam_and_segment_formats_are_explicit_blocks(self):
        titles = (
            "[쇼챔 원픽캠 4K] RESCENE LIV (리센느 리브) - Pretty Girl | Show Champion | EP.603 | 260715",
            "[Show Champion One Pick Cam 4K] HAN YISEO - Subway | Show Champion | EP.621 | 12/02/26",
            "[FAN PICK CAM 4K] THE SHOW CHOICE - A2O SOUL 'ZAI' [THE SHOW] 11/17/26 Broadcast",
            "[Show Champion 4K] KO1KEYZ KOSUKE - KO1KEYZ (Korean ver.) | Show Champion | EP.614 | 261014",
            "[엔딩원샷] EVNNE(이븐) - UGLY l Show Champion l EP.504 l 240207",
            "[Show Champion Vocal Cam] 87dance - Beautiful Complex | Show Champion | EP.614 | 10/14/26",
            "[MC Corner] A friendly comeback interview! ‘&TEAM’ is here!✋🏻 l Show Champion l EP.595 l 260429",
            "8TURN, TIC TAC 해민 포커스, 하이! 컨택 [THE SHOW 230221]",
            "TOMORROW X TOGETHER, THE SHOW CHOICE! [THE SHOW 200526]",
            "Apink, LUV (에이핑크, LUV) [더쇼 팬PD 170724]",
            "EPEX, Breathe in Love (이펙스, Breathe in Love) [THE SHOW 가을소풍 in 금산 241015]",
            "WJSN, The Show; On the Way Out! (191203)",
            "[MC TALK] MC Jjaerippo ❤ xikers MINJAE & FLARE U RIEWOO ❤ [THE SHOW] Broadcast on 11/17/26",
            "[리액션캠] 보이넥스트도어 - 오늘만 I LOVE YOU 축하공연 [제46회 청룡영화상 시상식] | KBS 방송",
            "[리액션캠  4K] 원밀리언 'Natural (원곡: Imagine Dragons)' 축하공연 [제44회 청룡영화상 시상식] | KBS 231124 방송",
            "[리허설 CAM 4k] BOYNEXTDOOR(보이넥스트도어) - 오늘만 I LOVE YOU [제46회 청룡영화상 시상식] | KBS 방송",
            "ATEEZ, WONDERLAND SAN Focus [THE SHOW 191015]",
            "OH HAYOUNG, Don't Make Me Laugh Focus cam [THE SHOW 190827]",
            "TOMORROW X TOGETHER, Run Away BEOMGYU FocusT [THE SHOW 191029]",
            "WEi, OVERDRIVE Kim Jun-seo Focus, High! Contact [THE SHOW 230704]",
            "Show Champion MC Cuts: Keum Dong-hyun & Gaon - 5th Week of May 📁 | Show Champion | EP.519 | 05/29/24",
            "ENHYPEN, Self PT Full ver. (엔하이픈, 셀피티 풀버젼) [THE SHOW 210525]",
            "CIX, HAPPY STAN LIVE Full Version (씨아이엑스, 행덕라이브) [THE SHOW 201110]",
            "CLC, Waiting LIVE Full Ver. [THE SHOW 190924]",
            "PARK JIHOON, KK DANCE (박지훈, ㅋㅋ댄스) [THE SHOW 200602]",
            "2주 연속 1위 ♥ IVE - ELEVEN 앵콜 Full ver. (6분할 앵콜은 처음이지? ^-^) | Show Champion | EP.420",
            "♥I HAVE 챔피언송♥ IVE - ELEVEN 앵콜 Full ver. | Show Champion | EP.419",
        )
        for title in titles:
            with self.subTest(title=title):
                self.assertTrue(
                    mv_filter.is_explicitly_blocked_title(title, channel_name="Broadcaster", attach_only=True)
                )

    def test_song_names_with_the_show_keep_their_result(self):
        titles = (
            ("DAY6(데이식스) \"Welcome to the Show\" M/V", "JYP Entertainment", False, "mv"),
            ("Welcome to the Show - DAY6 [Music Bank] | KBS WORLD TV 240322", "KBS WORLD TV", True, "stage"),
            ("HENRY LAU - 'ENJOY THE SHOW' (Live Performance)", "Henry Lau", False, "stage"),
        )
        for title, channel_name, attach_only, kind in titles:
            with self.subTest(title=title):
                self.assertFalse(
                    mv_filter.is_blocked_title(title, channel_name=channel_name, attach_only=attach_only)
                )
                self.assertEqual(mv_filter.video_kind(title, attach_only=attach_only), kind)


class MvNoiseTitleTest(unittest.TestCase):
    """Videos about an MV stay out; label release videos and real MVs stay in."""

    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parent / "data" / "mv_noise_titles.json"
        cls.titles = json.loads(path.read_text(encoding="utf-8"))

    def test_videos_about_an_mv_are_blocked(self):
        for title in self.titles["blocked"]:
            with self.subTest(title=title):
                self.assertTrue(is_blocked_title(title))
                self.assertFalse(is_valid_mv(title, 200))

    def test_release_videos_and_mvs_stay_admitted_as_mv(self):
        for title in self.titles["admitted"]:
            with self.subTest(title=title):
                self.assertFalse(is_blocked_title(title))
                self.assertEqual(mv_filter.video_kind(title), "mv")

    def test_song_titles_and_alternate_cuts_that_share_noise_words_stay_admitted(self):
        for title in [
            'GOT7 "I WON\'T LET YOU GO" M/V (Vertical Ver.)',
            "BTS (방탄소년단) 'Make It Right' Official MV (Vertical ver.)",
            "[MV] Hur Joung Joo(허정주) _ Creating Love(사랑 만들기) (Feat.Mighty Mouth(마이티 마우스))",
            "[MV] Urban Zakapa(어반자카파) _ One Spring Day(봄을 그리다)",
            "[MV] tripleS(트리플에스) _ Cameo Love",
            "잔나비(JANNABI) - Wish (unofficial M/V)",
            "[몬채널][S] Perfect Girl Self-cam MV",
            "ONEUS(원어스) 'Grenade' Dance Practice (Fix Cam Ver.)",
            "[BANGTAN BOMB] 'Dynamite' Stage CAM (BTS focus) @ 2020 MTV VMAs - BTS (방탄소년단)",
            "[EN-TER key] 'Not For Sale' Stage CAM @ 2021 BOF #HYCAM - ENHYPEN (엔하이픈)",
            "[MV] BTS(방탄소년단) _ DNA",
            "BTS (방탄소년단) 'DNA' Official MV",
        ]:
            with self.subTest(title=title):
                self.assertFalse(is_blocked_title(title))

    def test_noise_words_glued_to_other_words_are_blocked(self):
        for title in [
            "[살리고]MV 비하인드컷",
            "통편집된 아이폰 셀피컷 비하인드Unseen iPhone Selfie Cut from the MV",
            "xikers(싸이커스) - '도깨비집 (TRICKY HOUSE)' MV Reaction인 줄 알았지?",
            "TEEN TOP ON AIR - 2015 NATURAL BORN TEEN TOP LIVE IN SEOUL 비하인드1",
            "빅스(VIXX) 미공개영상 - 전광판 티저뜬날(Unofficial Video-Electronic Display open day)",
            "항해(이상운focus) Live at ’HAVE A NICE TRIP 2023‘",
        ]:
            with self.subTest(title=title):
                self.assertTrue(is_blocked_title(title))
                self.assertFalse(is_valid_mv(title, 200))
        self.assertFalse(
            is_blocked_title(
                "우진영 데뷔? 소년+101+Mix된 이 시대의 아이돌 보러가기! | 디원스 _ 깨워 | D1CE _ Wake Up | 수트댄스 | Suit Dance",
                attach_only=True,
            )
        )

    def test_comment_view_count_pledge_and_reaction_videos_about_an_mv_are_blocked(self):
        for title in [
            "우기 ((여자)아이들), 하이퍼타임 - Not Cinderella MV 댓글 모음📁",
            "[이벤트당첨발표LIVE]브로콜리너마저 '속물들' M/V 댓글 이벤트, 그 결과는?",
            "DUDUDU MV 100만 조회수를 앞두고..",
            "'DU DU DU' MV 100만 조회수 공약, Dance Part Change",
            "[M/V 조회수 1000만 돌파 SPECIAL VIDEO] LEE JIN HYUK (이진혁) '난장판 (Bedlam)' 안무영상 (N배속 ver.)",
            "SORN & Hong Seok React to 'crazy stupid lovers' Music Video",
            "[MV] GAIN(가인) _ Set Me Free (Making) (VIP OST Pt.2)",
            "[Heize] #이진욱 인터뷰 I 입술(Feat. 10CM) MV Benind I The 8th Mini Album [Last Winter]",
            "U10SECONDS 115sec - 오늘이 딱이야 M/V 엔딩에 숨겨진 비밀",
            "U10SECONDS 79sec - 옹기종기 '나한테만 집중해'' M/V 확인하러 가요",
        ]:
            with self.subTest(title=title):
                self.assertTrue(is_blocked_title(title))
                self.assertFalse(is_valid_mv(title, 200))

    def test_skz_release_rows_need_a_quoted_song(self):
        self.assertTrue(is_blocked_title("Bang Chan X Changbin X HAN | [Stray Kids : SKZ-PLAYER]"))
        self.assertTrue(is_blocked_title("Lee Know X Hyunjin X Felix | [Stray Kids : SKZ-RECORD]"))
        self.assertFalse(is_blocked_title('HAN "Close" | [Stray Kids : SKZ-PLAYER]'))


if __name__ == "__main__":
    unittest.main()
