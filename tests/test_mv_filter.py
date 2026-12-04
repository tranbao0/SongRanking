"""
Guards consistency between is_blocked_title and is_valid_mv.

catalog.py rejects blocklisted titles before spending a YouTube quota
unit learning their duration, so any title is_blocked_title rejects must
also be rejected by is_valid_mv at every possible duration.
"""

import unittest

from . import context  # noqa: F401  (puts src/ on sys.path)

from shared import mv_filter
from shared.mv_filter import MAX_DURATION, MIN_DURATION, is_blocked_title, is_valid_mv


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
        for title in ["(G)I-DLE - Queencard", "BTS - Dynamite", "01. REBEL HEART",
                      "[Real 2PM] Fun Photo Shoot Spot Together",
                      "AMBER 엠버 'Beautiful' Special Video"]:
            with self.subTest(title=title):
                self.assertTrue(is_blocked_title(title))
                self.assertFalse(is_valid_mv(title, 200))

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
        )
        for title in about_mv:
            with self.subTest(title=title):
                self.assertTrue(is_blocked_title(title))
                self.assertNotEqual(mv_filter.video_kind(title), "mv")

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
            ("[Special] ONEUS(원어스) - '태양이 떨어진다 (Twilight)' MV 공약 스페셜 안무 영상", "dance_practice"),
            ("EVERGLOW - 'SLAY' M/V Performance", "performance"),
            ("포레스텔라(FORESTELLA) - 'Save our lives' M/V Bae Doohoon BEAT Cam (Moonlight/Fixed ver.)", "performance"),
            ("[CHEN-LOG] ‘우리 어떻게 할까요’ MV – Close Up Cam", "performance"),
            ("VERIVERY - 반할 수밖에 (DIY M/V 상영회 직캠 ver.)", "performance"),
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
            ("TWICE「STAY BY MY SIDE」Making Music Video", "other"),
            ("이예준 - 약속 (Photo Music Video)", "other"),
            ("TRI.BE(트라이비) 둠둠타(DOOM DOOM TA) MV 500만뷰 달성🎉", "other"),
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


if __name__ == "__main__":
    unittest.main()
