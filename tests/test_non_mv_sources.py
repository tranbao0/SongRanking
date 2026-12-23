"""
Offline unit tests for widened non-MV sources, broadcast/Art Track grouping,
videos.video_kind schema & chart behavior, Art Track discovery/sync, and
recheck-rejected recovery. All network calls are mocked.
"""

import io
import unittest
from contextlib import redirect_stdout
from datetime import date
from unittest import mock

import requests

from .context import add_channel, add_snapshot, add_video, make_db

import charts
import run
from registry import catalog, db, song_grouping
from shared import mv_filter


class _FakeResponse:
    def __init__(self, payload, status_code=200, json_error=False):
        self._payload = payload
        self.status_code = status_code
        self._json_error = json_error

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        if self._json_error:
            raise ValueError("Invalid JSON")
        return self._payload


class MvFilterNonMvSourcesTest(unittest.TestCase):
    def test_newly_allowed_dance_live_broadcast_and_concert_titles_pass(self):
        cases = (
            ("TWICE 'FANCY' Dance Video", "performance"),
            ("BLACKPINK - 'How You Like That' DANCE VIDEO", "performance"),
            ("IU - 'Through the Night' (Live Ver.)", "stage"),
            ("BTS - 'Spring Day' Live Version", "stage"),
            ("TAEYEON - 'INVU' Live Session", "stage"),
            ("NewJeans 'Ditto' Live Video", "stage"),
            ("BIGBANG - 'FANTASTIC BABY' Live Concert", "stage"),
            ("BLACKPINK - 'STAY' 1106 SBS Inkigayo", "stage"),
            ("ROSÉ - 'Gone' 0314 SBS Inkigayo", "stage"),
            ("PSY_0722_SBS Inkigayo_GANGNAM STYLE (강남스타일)", "stage"),
            ("EXO 'Love Shot' M COUNTDOWN", "stage"),
            ("EXO 'Tempo' MCOUNTDOWN", "stage"),
            ("IVE 'I AM' Show! Music Core", "stage"),
            ("BTS 'Dynamite' SBS Gayo Daejun", "stage"),
            ("SEVENTEEN 'Super' CDTV Live! Live!", "stage"),
            ("TWICE 'Talk that Talk' MUSIC BLOOD", "stage"),
            ("Stray Kids 'S-Class' Mnet K-CON", "stage"),
            ("BIGBANG - 'BANG BANG BANG' JAPAN DOME TOUR", "stage"),
            ("BLACKPINK - 'DDU-DU DDU-DU' (WORLD TOUR IN SEOUL)", "stage"),
            ("TWICE 'TT' DOME TOUR 2019", "stage"),
            ("aespa 'Next Level' ARENA TOUR 2023", "stage"),
            ("BTS 'IDOL' @ Tokyo Dome", "stage"),
            ("PSY 'Gangnam Style' @ Seoul Plaza", "stage"),
            ("NewJeans 'OMG' @ Lollapalooza", "stage"),
            ("BLACKPINK 'Kill This Love' @ Coachella", "stage"),
            ("BTS 'Mikrokosmos' @ MUSTER", "stage"),
            ("BTS 'Yet To Come' @ Proof", "stage"),
            ("Artist 'Song' @ GNTM", "stage"),
            ("TXT '0X1=LOVESONG' @ 0XFESTA", "stage"),
            ("IVE 'LOVE DIVE' @ Comeback Showcase", "stage"),
        )
        for title, expected_kind in cases:
            with self.subTest(title=title):
                self.assertFalse(mv_filter.is_explicitly_blocked_title(title))
                self.assertFalse(mv_filter.is_blocked_title(title))
                self.assertTrue(mv_filter.is_valid_mv(title, 210))
                self.assertEqual(mv_filter.video_kind(title), expected_kind)

    def test_bare_live_on_and_promos_behinds_member_focus_stay_rejected(self):
        blocked = (
            "BLACKPINK Live On YouTube",
            "BTS Live on V LIVE",
            "BLACKPINK SBS Inkigayo Behind",
            "EXO M Countdown Behind",
            "IVE Music Bank Behind",
            "aespa Show! Music Core Behind",
            "BTS 2024 SBS Gayo Daejun Behind",
            "SEVENTEEN CDTV Live! Live! Behind",
            "BLACKPINK Coachella Festival Behind",
            "TWICE World Tour in Seoul Behind",
            "BLACKPINK Tour Report | Dance Video",
            "TWICE Tour Cam | Stage",
            "IVE Tour Vlog | Live Video",
            "aespa Tour Diary | Live Video",
            "BTS Tour Spot | Japan Dome Tour",
            "EXO Tour Announcement | Dome Tour 2024",
            "Stray Kids Tour Highlight | Live Concert",
            "NCT Tour Recap | Arena Tour 2024",
            "BLACKPINK World Tour in Seoul Spot",
            "TWICE Japan Dome Tour 2024 Diary",
            "aespa Arena Tour 2023 Report",
            "IVE MC Clip | Show! Music Core",
            "aespa Comeback Intro | M Countdown",
            "NewJeans Photobooth | Live Video",
            "TWICE Sneak Peek | Dance Video",
            "EXO 'Love Shot' Fancam | SBS Inkigayo",
            "블랙핑크 인기가요 대기실 SBS Inkigayo",
            "아이브 퇴근길 Show! Music Core",
            "방탄소년단 응원 멘트 SBS Gayo Daejun",
            "에스파 공식 예고 M Countdown",
            "트와이스 콘서트에 초대합니다 Japan Dome Tour",
            "[#CHANYEOL Focus] EXO 엑소 'Love Shot' Dance Practice",
            "[#KAI Focus] EXO 엑소 'Tempo' Stage",
            "[CHANYEOL Focus] EXO 'Love Shot' Performance Video",
            "(#KAI Focus) EXO 'Love Shot' Dance Practice",
        )
        for title in blocked:
            with self.subTest(title=title):
                self.assertTrue(mv_filter.is_blocked_title(title))
                self.assertFalse(mv_filter.is_valid_mv(title, 210))

    def test_show_and_tour_chatter_without_song_marker_or_with_promo_markers_are_blocked(self):
        blocked = (
            '[Off_the_NIK] Behind story for "M COUNTDOWN"',
            "ZB1 at M COUNTDOWN X MEGA CONCERT",
            "15& DEBUT SPOT [120930 SBS Inkigayo]",
            "[Secret Cut] Artist M COUNTDOWN Green Room",
            "MCOUNTDOWN RIDE - We Girls",
            "TWICE LIVE DVD & Blu-ray 『TWICE ＜THIS IS FOR＞ WORLD TOUR IN JAPAN』 Digest Video",
            "TWICE WORLD TOUR IN JAPAN - Message from CHAEYOUNG",
            'BIGBANG - 2012 LIVE CONCERT DVD "ALIVE TOUR IN SEOUL" Spot',
            "#TWICE_THISISFOR_WORLD_TOUR_IN_SEOUL",
            "[BANGTAN BOMB] BTS won the 1st & Piggyback @190425 M COUNTDOWN - BTS (방탄소년단)",
        )
        for title in blocked:
            with self.subTest(title=title):
                self.assertTrue(mv_filter.is_blocked_title(title))
                self.assertFalse(mv_filter.is_valid_mv(title, 210))

    def test_unquoted_artist_dash_song_with_show_or_tour_and_real_spot_or_message_titles_pass(self):
        allowed = (
            "BLACKPINK - STAY M COUNTDOWN",
            "BIGBANG - BANG BANG BANG JAPAN DOME TOUR",
            "ZICO (지코) ‘SPOT! (feat. JENNIE)’ Official MV",
            "세상의 끝이라도 : A Single Message Live clip(swan Ver.)",
        )
        for title in allowed:
            with self.subTest(title=title):
                self.assertFalse(mv_filter.is_blocked_title(title))
                self.assertTrue(mv_filter.is_valid_mv(title, 210))
        self.assertFalse(mv_filter.is_explicitly_blocked_title("SPOT! (feat. JENNIE)"))

    def test_commute_home_song_titles_survive_while_promo_shapes_are_blocked(self):
        allowed = (
            '박진영 (J.Y. Park) "Happy Hour (퇴근길) (With 권진아)" M/V',
            "100% V(백퍼센트 V)_퇴근길(Missing you) M/V",
            "[DANCE PRACTICE] '퇴근길' 라이브 안무 연습영상",
            "Artist '퇴근길 영상' Official MV",
        )
        for title in allowed:
            with self.subTest(allowed=title):
                self.assertFalse(mv_filter.is_explicitly_blocked_title(title))
                self.assertFalse(mv_filter.is_blocked_title(title))
                self.assertTrue(mv_filter.is_valid_mv(title, 210))

        blocked = (
            "아이브 'I AM' 퇴근길 직캠 Show! Music Core",
            "아이브 'I AM' 퇴근길 영상 Live Video",
            "아이브 'I AM' 퇴근길 브이로그 Dance Video",
        )
        for title in blocked:
            with self.subTest(blocked=title):
                self.assertTrue(mv_filter.is_explicitly_blocked_title(title))
                self.assertTrue(mv_filter.is_blocked_title(title))

    def test_full_focus_is_allowed_while_member_focus_is_explicitly_blocked(self):
        full_focus = "[#FULL Focus] EXO 엑소 'Love Shot' Dance Practice"
        member_focus = "[#CHANYEOL Focus] EXO 엑소 'Love Shot' Dance Practice"
        self.assertFalse(mv_filter.is_explicitly_blocked_title(full_focus))
        self.assertFalse(mv_filter.is_blocked_title(full_focus))
        self.assertEqual(mv_filter.video_kind(full_focus), "dance_practice")
        self.assertTrue(mv_filter.is_explicitly_blocked_title(member_focus))
        self.assertEqual(mv_filter.video_kind(member_focus), "other")

    def test_promo_and_fancam_markers_block_clips_across_all_admitted_formats(self):
        blocked = (
            "웬디 (WENDY) X 멜로망스 (MeloMance) '안부 (Miracle)' Live Video Behind",
            "TAEMIN 태민 '2 KIDS' Live Video Behind 📽  널 그리도록",
            "A.C.E(에이스) - 5TAR LIVE VIDEO Behind",
            "SF9 Special Album [About Love] 'Broken Way' LIVE VIDEO BEHIND",
            "[HAPPY CAM] 💗TAEYEON 'Happy' Live Video shooting day-log💗",
            "[BANGTAN BOMB] '봄날(Spring Day)' Win & 1st place pledge @ M Countdown - BTS (방탄소년단)",
            "IZ*ONE 에너지 캠 플러스(ENOZI Cam +) 'La Vie en Rose' 1st Win! @M Countdown",
            "GOT the beat 갓 더 비트 ‘Stamp On It’ M COUNTDOWN & SEOUL MUSIC AWARDS Behind",
            "WONHO WORLD TOUR in JAPAN 'STAY AWAKE' Practice film 📸",
            "[GHOST9] 'Peace' Opening Video @COMEBACK SHOWCASE 'W.ALL' in Busan",
            "[0to1CAM] 'Puzzle Moon' Show! Music Core Last Broadcast Mini Fan-Meeting!",
            "브레이브걸스(Brave Girls) - 치맛바람 (Chi Mat Ba Ram) Next Week on M COUNTDOWN",
            "LIGHTSUM(라잇썸) - SUMIT! See you at M COUNTDOWN!",
            "더보이즈 (THE BOYZ) 'THE BLAZE' WORLD TOUR in SEOUL QR Special Contents Highlight",
            "ONEWE 3rd Live Concert 'O! NEW E!volution Ⅲ’ D-1 #원위 #ONEWE",
            "緊急告知!MISAMO JAPAN DOME TOUR 2024 “HAUTE COUTURE” 追加公演開催決定!",
            "MISAMO JAPAN DOME TOUR 2024 “HAUTE COUTURE”を輝かせてくださったONCEの皆さん本当にありがとうございました🥰✨",
            "[찐'HYUK] ♨핫♨했던 아기태양의 열기 | 2023 LEE JIN HYUK LIVE CONCERT [4eVer] BEHIND",
            "[찐'HYUK] 브이단 청춘 속 진혁이 한 스푼🫶🏻 | 2023 LEE JIN HYUK LIVE CONCERT [4eVer] in TAIPEI BEHIND",
            "KickFlip ‘FREEZE’ 직캠 @Lollapalooza Chicago 2025",
            "[BANGTAN BOMB] Follow Cam of 'Not Today' @ M countdown - BTS (방탄소년단)",
            "LIGHTSUM(라잇썸) - 'Whoopie' (유정 Focus) @ COMEBACK SHOWCASE",
            "[Cam/직캠] DRIPPIN - ZERO @ Comeback Showcase",
            "[BANGTAN BOMB] 'Dynamite' Stage CAM (SUGA focus) @ 2020 AMAs - BTS (방탄소년단)",
            "[ONF직캠] 온앤오프(ONF) 민균 - Open The Door l Special Stage 260620",
            "TEMPEST - Bad At Love|Debut Showcase Stage Video [4K 직캠]",
            "ILLIT (아일릿) 'oops!' | #MOKA Focus | GLITTERDAY ENCORE",
            "진(JIN) Focus | 러블리즈(Lovelyz) 'Obliviate' Stage Cam | 'Unforgettable' Comeback Showcase",
            "NCT 127 DANCE PRACTICE FOCUS ON ver. #YUTA",
            "[Special Clips] 천지(TEEN TOP), 은하(GFRIEND) - Hold Your Hand (왼손 오른손) M COUNTDOWN 은하 Focus",
            "[IRENE Focus] Red Velvet - IRENE & SEULGI 'Monster' (Top Note Ver.) @IRENE & SEULGI THE STAGE",
        )
        for title in blocked:
            with self.subTest(title=title):
                self.assertTrue(mv_filter.is_blocked_title(title))
                self.assertFalse(mv_filter.is_valid_mv(title, 210))

    def test_zico_spot_stages_and_real_live_performances_are_allowed(self):
        allowed = (
            'ZICO "SPOT!" Stage @ M COUNTDOWN',
            "ZICO 'SPOT!' Stage @ M COUNTDOWN",
            "ZICO 'SPOT! (feat. JENNIE)' Concert Live Video",
            "ZICO(지코) - SPOT! (feat. JENNIE) 0505 SBS Inkigayo",
            "BAEKHYUN 백현 '놀이공원 (Amusement Park)' Live Video",
            "KYUHYUN 규현 '연애소설 (Love Story)' Live Video",
            "BIGBANG 0317 M COUNTDOWN 'TONIGHT'",
            "WINNER - ‘센치해(SENTIMENTAL)’ 0221 SBS Inkigayo",
            "j-hope 'MORE' @ Lollapalooza Berlin 2025",
            "[BANGTAN BOMB] 'Dynamite' Stage CAM (BTS focus) @ 2020 iHeartRadio Music Festival - BTS (방탄소년단)",
            "TXT (투모로우바이투게더) '5시 53분의 하늘에서 발견한 너와 나 (Blue Hour)' (TXT focus) @ CDTV Live! Live! Christmas Special",
            "ENHYPEN (엔하이픈) 'Given-Taken' (ENHYPEN focus) @ CDTV Live! Live!",
            "[#FULL Focus] EXO 엑소 'Love Shot' @0xFESTA with EXO",
            "[MV] Highlight(하이라이트) _ Alone",
            "TAN(티에이엔) - Fix You Dance Practice Film(field sound)",
            "[MV] NIEL(니엘) (TEEN TOP) _ BEHIND YOU(너의 뒤에서)",
        )
        for title in allowed:
            with self.subTest(title=title):
                self.assertFalse(mv_filter.is_explicitly_blocked_title(title))
                self.assertFalse(mv_filter.is_blocked_title(title))
                self.assertTrue(mv_filter.is_valid_mv(title, 210))

        promo_spots = (
            "공원소녀(GWSN) - Pinky Star (RUN) Choreography MV Spot Ver.",
            "15& DEBUT SPOT [120930 SBS Inkigayo]",
            "BTS Tour Spot | Japan Dome Tour",
            "BIGBANG - '2015 WORLD TOUR IN SEOUL' SPOT",
        )
        for title in promo_spots:
            with self.subTest(promo_spot=title):
                self.assertTrue(mv_filter.is_blocked_title(title))
                self.assertFalse(mv_filter.is_valid_mv(title, 210))

    def test_university_festival_and_broadcast_single_song_live_stages_are_admitted(self):
        admitted = (
            "(여자)아이들((G)I-DLE) - '퀸카 (Queencard)' @ PUSAN NATIONAL UNIVERSITY",
            "i-dle (아이들) '퀸카 (Queencard)' @ HANYANG UNIVERSITY ERICA",
            "i-dle (아이들) '퀸카 (Queencard)' @ MYONGJI UNIVERSITY",
            "i-dle (아이들) '퀸카 (Queencard)' @ HANKUK UNIVERSITY OF FOREIGN STUDIES",
            "82MAJOR(82메이저) ‘Sign’ @ 2026 Weverse Con Festival",
            "82MAJOR(82메이저) ‘뭘 봐 (TAKEOVER)’ @ 2025 Weverse Con Festival",
            "권은비(KWON EUNBI) 'Hello Stranger' @ WATERBOMB SEOUL 2025",
            "i-dle 아이들 - Queencard [The Seasons S8 EP.20] | KBS WORLD TV 260213",
            "[골든 웨이브] (G)I-DLE ((여자)아이들) - '퀸카 (Queencard)' ♪ | JTBC 240504 방송",
            "[COMEBACK] IVE アイヴ 아이브 - BLACKHOLE [Music Bank] | KBS WORLD TV 260227",
            "백퍼센트 (100%) - 맘 (Heart) @ 뮤직뱅크 (Music Bank) 180907",
            "[4K] LE SSERAFIM (르세라핌) - ANTIFRAGILE l @JTBC K-909 221022 방송",
            "TWICE(트와이스) \"CHEER UP\" @ STADIUM",
            "하현상 (Ha Hyun Sang) - 'RADIO RADIO' @ 2026 Weverse Con Festival",
            "[SPECIAL🎉] LE SSERAFIM ルセラフィム 르세라핌 - DIFFERENT (English ver.) [Music Bank] | KBS WORLD TV 250704",
        )
        for title in admitted:
            with self.subTest(admitted=title):
                self.assertFalse(mv_filter.is_explicitly_blocked_title(title))
                self.assertFalse(mv_filter.is_blocked_title(title))
                self.assertTrue(mv_filter.is_valid_mv(title, 200))
                self.assertEqual(mv_filter.video_kind(title), "stage")
                self.assertEqual(mv_filter.view_source_bucket(title), "LIVE")
                self.assertTrue(mv_filter.needs_studio_audio(title))

    def test_medleys_focus_cams_covers_promos_and_non_stage_broadcast_clips_stay_rejected(self):
        rejected = (
            "i-dle - LATATA + Queencard + TOMBOY (The Seasons) | KBS WORLD TV 250606",
            "[99초 글로벌 차트] 제로베이스원이 부르는 Bite Me, HARD, Still With You, 퀸카♬ l @JTBC K-909 230722 방송",
            "[골든 웨이브] TWS (투어스) - 'INTRO + 내가 S면 넌 나의 N이 되어줘' ♪ | JTBC4 250405 방송",
            "(여자)아이들((G)I-DLE) - '퀸카 (Queencard)' (민니 Focus) @ HANSUNG UNIVERSITY",
            "[909 포커스캠 4K] IVE (아이브) 가을 직캠 'I AM' (GAEUL FanCam) | @JTBC K-909 230506",
            "[골든 웨이브] ONEUS (원어스) - 'Now (Original by Fin.K.L)' ♪ | JTBC 241108 방송",
            "[골든 웨이브] JD1 (정동원) - 'Miracle (원곡 : SUPER JUNIOR)' ♪ | JTBC 240504 방송",
            "[EPISODE] LE SSERAFIM (르세라핌) @ 2025 Weverse Con Festival",
            "[#HASHTALK] EP.24 You wanna be the 퀸카 (Feat. 소연의 퀸카 박스 제작기) | (여자)아이들 ((G)I-DLE)",
            "Next Stop is…YOKOHAMA📅 2026.06.20.SAT - 06.21.SUN @ K-ARENA",
            "2026.11.21 - 22 / ROYKIM CONCERT / @KSPO DOME",
            "TWICE 5TH WORLD TOUR 'READY TO BE' IN MEXICO CITY @ Foro Sol Stadium | Gracias Mexico",
            "NAYEON “ABCD” Live @ 2024 WATERBOMB SEOUL Highlight #TWICE #NAYEON",
            "[ENG/IND] MEOVV TALK & STAGE (The Seasons) | KBS WORLD TV 250516",
            "[Eng] 12년 만의 재회! 다시 보아를 만난 KARD 'BM' l @JTBC K-909 230527 방송",
            "모브닝 (MOVNING) - 어쩔 수 없는 것들 (Loves scattered by the seasons)",
            "[1HR LOOP] IVE 아이브 - BLACKHOLE [Music Bank] | KBS WORLD TV 260227",
            "[Best Comments] How Sweet - NewJeans [Music Bank] | KBS WORLD TV",
            "[IDOL TRACKING CAM] ILLIT 'Tick-Tack' [Music Bank] | KBS WORLD TV",
            "[BANGTAN BOMB] 'Blood Sweat & Tears' 2nd Win @ Music Bank - BTS (방탄소년단)",
            "#QueencardChallenge with #KARINA #NINGNING @aespa",
            "2024 어의대동제 @ Seoul National University of Science and Technology #LE_SSERAFIM #shorts",
            "[3회 선공개] Stray Kids (승민, 아이엔) - '나 너 좋아하나봐' ㅣ [K-909] 10/8 (토) 오후 4시 40분 방송",
            "Mr. (KARA) - STAYC 스테이씨 [2024 MUSIC BANK GFJ]  KBS WORLD TV 241219",
            "ENHYPEN (엔하이픈) 'Permission To Dance/Tamed-Dashed'  @ FNS MUSIC FESTIVAL",
            "[BANGTAN BOMB] 'Dynamite' Dance Break (BTS focus) @ 2020 MMA - BTS (방탄소년단)",
            "[BANGTAN BOMB] BTS '봄날' Won @ Music bank (feat. 봄날 New dance by Jin) - BTS (방탄소년단)",
            "[LIVE CAM] Young K - Best Part @ 서울파크뮤직페스티벌 2023 리허설",
            "P1Harmony 'JUMP' Camera Rehearsal ver. @PRE-COMEBACK SHOWCASE",
            "[SPECIAL] LILY (NMIXX) - Psycho (Red Velvet) [Music Bank]",
            "[SPECIAL🎉] LILY 릴리 (NMIXX) - Psycho (Red Velvet) [Music Bank] | KBS WORLD TV 251205",
        )
        for title in rejected:
            with self.subTest(rejected=title):
                self.assertTrue(mv_filter.is_blocked_title(title))
                self.assertFalse(mv_filter.is_valid_mv(title, 200))

    def test_non_stage_plus_attribution_and_quoted_dance_break_practice_stay_admitted(self):
        admitted = (
            "tripleS +(KR)ystal Eyes 'Cherry Talk' (Official Lyric Ver.)",
            "Natural +(내추럴 플러스) 'Anytime' (Official Lyric Ver.)",
            "[CHOREOGRAPHY] BTS (방탄소년단) 2020 MMA 'Dynamite' Dance Break Practice",
            "CHUU 츄 'Howl(Band ver.)' Stage + Closing Comment | CHUU 1ST TINY-CON 'MY PALACE'",
            "ONEUS(원어스)가 전하는 2021 설날 인사 메시지 + '반박불가 (No diggity)' Dance Practice (한복 ver.)",
            "ONEUS(원어스) ‘Now (Original by Fin.K.L)’ MV",
            "[MV] ONEUS(원어스) _ Now (Original by Fin.K.L)",
            "ONEUS(원어스) 'Now (Original by Fin.K.L)' Dance Practice",
            "원어스(ONEUS) 'Now (Original by Fin.K.L)' Performance Video",
            "tripleS +(KR)ystal Eyes 'Cherry Talk' [Music Bank] | KBS WORLD TV 230505",
        )
        for title in admitted:
            with self.subTest(admitted=title):
                self.assertFalse(mv_filter.is_explicitly_blocked_title(title))
                self.assertFalse(mv_filter.is_blocked_title(title))
                self.assertTrue(mv_filter.is_valid_mv(title, 200))

        self.assertFalse(mv_filter.is_explicitly_blocked_title("Now (Original by Fin.K.L)"))
        bts_title = "[CHOREOGRAPHY] BTS (방탄소년단) 2020 MMA 'Dynamite' Dance Break Practice"
        self.assertEqual(mv_filter.video_kind(bts_title), "dance_practice")
        self.assertEqual(mv_filter.view_source_bucket(bts_title), "DANCE")


class SongGroupingBroadcastAndArtTracksTest(unittest.TestCase):
    def setUp(self):
        self.conn = make_db()
        self.addCleanup(self.conn.close)

    def _seed_song(self, channel_id, song_id, video_id, title):
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (?, ?, ?, '2026-01-01')",
            (song_id, channel_id, title),
        )
        add_video(self.conn, video_id, channel_id, title=title, song_id=song_id)

    def test_broadcast_date_and_show_markers_match_existing_mvs_deterministically(self):
        add_channel(self.conn, "UC_bp", "kpop", "BLACKPINK")
        add_channel(self.conn, "UC_rose", "kpop", "ROSÉ")
        add_channel(self.conn, "UC_psy", "kpop", "PSY")
        self._seed_song("UC_bp", 1, "bp_mv", "BLACKPINK - 'STAY' M/V")
        self._seed_song("UC_rose", 2, "rose_mv", "ROSÉ - 'Gone' M/V")
        self._seed_song("UC_psy", 3, "psy_mv", "PSY - GANGNAM STYLE(강남스타일) M/V")
        self.conn.commit()

        bp_map = song_grouping.group_channel_videos(
            self.conn,
            "UC_bp",
            catalog._existing_videos(self.conn, "UC_bp"),
            [
                {"video_id": "bp_inki", "title": "BLACKPINK - 'STAY' 1106 SBS Inkigayo"},
                {"video_id": "bp_no1", "title": "BLACKPINK - 'STAY' 1106 SBS Inkigayo : NO.1 OF THE WEEK"},
                {"video_id": "bp_plus", "title": "BLACKPINK - 'STAY' 1106 SBS Inkigayo + NO.1 OF THE WEEK"},
            ],
            use_ai=False,
        )
        self.assertEqual(bp_map, {"bp_inki": 1, "bp_no1": 1, "bp_plus": 1})

        rose_map = song_grouping.group_channel_videos(
            self.conn,
            "UC_rose",
            catalog._existing_videos(self.conn, "UC_rose"),
            [{"video_id": "rose_inki", "title": "ROSÉ - 'Gone' 0314 SBS Inkigayo"}],
            use_ai=False,
        )
        self.assertEqual(rose_map, {"rose_inki": 2})

        psy_map = song_grouping.group_channel_videos(
            self.conn,
            "UC_psy",
            catalog._existing_videos(self.conn, "UC_psy"),
            [{"video_id": "psy_inki", "title": "PSY_0722_SBS Inkigayo_GANGNAM STYLE (강남스타일)"}],
            use_ai=False,
        )
        self.assertEqual(psy_map, {"psy_inki": 3})

    def test_university_festival_and_broadcast_stages_strip_tags_and_group_deterministically(self):
        add_channel(self.conn, "UC_idle", "kpop", "I-dle")
        add_channel(self.conn, "UC_82m", "kpop", "82Major")
        add_channel(self.conn, "UC_lsf", "kpop", "Le Sserafim")
        self._seed_song("UC_idle", 101, "idle_mv", "(여자)아이들((G)I-DLE) - '퀸카 (Queencard)' Official Music Video")
        self._seed_song("UC_82m", 102, "m82_sign", "82MAJOR(82메이저) 'Sign' Official MV")
        self._seed_song("UC_82m", 103, "m82_takeover", "82MAJOR(82메이저) '뭘 봐 (TAKEOVER)' Official MV")
        self._seed_song("UC_lsf", 104, "lsf_anti", "LE SSERAFIM (르세라핌) 'ANTIFRAGILE' OFFICIAL M/V")
        self.conn.commit()

        self.assertEqual(
            song_grouping.event_song_core("i-dle 아이들 - Queencard [The Seasons S8 EP.20] | KBS WORLD TV 260213")[:2],
            ("queencard", True),
        )
        self.assertEqual(
            song_grouping.event_song_core("[골든 웨이브] (G)I-DLE ((여자)아이들) - '퀸카 (Queencard)' ♪ | JTBC 240504 방송")[:2],
            ("퀸카 queencard", True),
        )
        self.assertEqual(
            song_grouping.event_song_core("[4K] LE SSERAFIM (르세라핌) - ANTIFRAGILE l @JTBC K-909 221022 방송")[:2],
            ("antifragile", True),
        )

        idle_map = song_grouping.group_channel_videos(
            self.conn,
            "UC_idle",
            catalog._existing_videos(self.conn, "UC_idle"),
            [
                {"video_id": "qc_pnu", "title": "(여자)아이들((G)I-DLE) - '퀸카 (Queencard)' @ PUSAN NATIONAL UNIVERSITY"},
                {"video_id": "qc_hyu", "title": "i-dle (아이들) '퀸카 (Queencard)' @ HANYANG UNIVERSITY ERICA"},
                {"video_id": "qc_seasons", "title": "i-dle 아이들 - Queencard [The Seasons S8 EP.20] | KBS WORLD TV 260213"},
                {"video_id": "qc_gwave", "title": "[골든 웨이브] (G)I-DLE ((여자)아이들) - '퀸카 (Queencard)' ♪ | JTBC 240504 방송"},
            ],
            use_ai=False,
        )
        self.assertEqual(
            idle_map,
            {"qc_pnu": 101, "qc_hyu": 101, "qc_seasons": 101, "qc_gwave": 101},
        )

        m82_map = song_grouping.group_channel_videos(
            self.conn,
            "UC_82m",
            catalog._existing_videos(self.conn, "UC_82m"),
            [
                {"video_id": "s_wcf", "title": "82MAJOR(82메이저) ‘Sign’ @ 2026 Weverse Con Festival"},
                {"video_id": "t_wcf", "title": "82MAJOR(82메이저) ‘뭘 봐 (TAKEOVER)’ @ 2025 Weverse Con Festival"},
            ],
            use_ai=False,
        )
        self.assertEqual(m82_map, {"s_wcf": 102, "t_wcf": 103})

        lsf_map = song_grouping.group_channel_videos(
            self.conn,
            "UC_lsf",
            catalog._existing_videos(self.conn, "UC_lsf"),
            [
                {"video_id": "anti_k909", "title": "[4K] LE SSERAFIM (르세라핌) - ANTIFRAGILE l @JTBC K-909 221022 방송"},
            ],
            use_ai=False,
        )
        self.assertEqual(lsf_map, {"anti_k909": 104})

        add_channel(self.conn, "UC_aespa", "kpop", "Aespa")
        add_channel(self.conn, "UC_kbs", "kpop", "KBS WORLD TV")
        self.conn.execute("UPDATE channels SET is_shared = 1 WHERE channel_id = 'UC_kbs'")
        self._seed_song("UC_aespa", 105, "aespa_sup", "aespa 에스파 'Supernova' MV")
        self.conn.commit()
        shared_idx = song_grouping.build_artist_index([
            ("Aespa", song_grouping.artist_pattern("Aespa")),
        ])
        kbs_map = song_grouping.group_channel_videos(
            self.conn,
            "UC_kbs",
            catalog._existing_videos(self.conn, "UC_aespa"),
            [
                {"video_id": "sup_mb", "title": "Supernova - aespa エスパ 에스파 [Music Bank] | KBS WORLD TV 240517"},
            ],
            artist_patterns=shared_idx,
            artist_home_channels={"Aespa": ["UC_aespa"]},
            use_ai=False,
        )
        self.assertEqual(kbs_map, {"sup_mb": 105})

    def test_extended_stage_admission_attaches_only_and_never_mints_unmatched_covers(self):
        add_channel(self.conn, "UC_idle", "kpop", "I-dle")
        add_channel(self.conn, "UC_kbs", "kpop", "KBS WORLD TV")
        self.conn.execute("UPDATE channels SET is_shared = 1 WHERE channel_id = 'UC_kbs'")
        self._seed_song("UC_idle", 201, "idle_qc_mv", "(여자)아이들((G)I-DLE) - '퀸카 (Queencard)' Official Music Video")
        self.conn.commit()

        shared_idx = song_grouping.build_artist_index([
            ("I-dle", song_grouping.artist_pattern("I-dle", ("I-dle", "(G)I-DLE", "아이들"))),
        ])
        rejected = set()
        kbs_map = song_grouping.group_channel_videos(
            self.conn,
            "UC_kbs",
            catalog._existing_videos(self.conn, "UC_idle"),
            [
                {"video_id": "qc_seasons", "title": "i-dle 아이들 - Queencard [The Seasons S8 EP.20] | KBS WORLD TV 260213"},
                {"video_id": "cover_seasons", "title": "i-dle 아이들 - Psycho [The Seasons S8 EP.21] | KBS WORLD TV 260220"},
                {"video_id": "cover_dup_a", "title": "i-dle 아이들 - Cheer Song [The Seasons S8 EP.22] | KBS WORLD TV 260227"},
                {"video_id": "cover_dup_b", "title": "i-dle 아이들 - Cheer Song [The Seasons S8 EP.23] | KBS WORLD TV 260306"},
            ],
            artist_patterns=shared_idx,
            artist_home_channels={"I-dle": ["UC_idle"]},
            rejected_out=rejected,
            use_ai=False,
        )
        self.assertEqual(kbs_map, {"qc_seasons": 201})
        self.assertEqual(rejected, {"cover_seasons", "cover_dup_a", "cover_dup_b"})
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM songs").fetchone()[0], 1)

        ai_rejected = set()
        ai_response = '{"groups":[{"existing_id":201,"members":[1]},{"existing_id":null,"members":[2]}],"rejected":[]}'
        with mock.patch.object(song_grouping, "call_gemini", return_value=ai_response):
            ai_map = song_grouping.group_channel_videos(
                self.conn,
                "UC_kbs",
                catalog._existing_videos(self.conn, "UC_idle"),
                [
                    {"video_id": "qc_alt", "title": "i-dle 아이들 - Queen Card [The Seasons S8 EP.24] | KBS WORLD TV 260313"},
                    {"video_id": "cover_ai", "title": "i-dle 아이들 - Unmatched Cover [The Seasons S8 EP.25] | KBS WORLD TV 260320"},
                ],
                artist_patterns=shared_idx,
                artist_home_channels={"I-dle": ["UC_idle"]},
                rejected_out=ai_rejected,
                use_ai=True,
            )
        self.assertEqual(ai_map, {"qc_alt": 201})
        self.assertEqual(ai_rejected, {"cover_ai"})
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM songs").fetchone()[0], 1)

    def test_bare_art_tracks_match_existing_anchor_songs_including_bilingual_reordering(self):
        add_channel(self.conn, "UC_exo", "kpop", "EXO")
        add_channel(self.conn, "UC_psy", "kpop", "PSY")
        add_channel(self.conn, "UC_bp", "kpop", "BLACKPINK")
        add_channel(self.conn, "UC_snsd", "kpop", "Girls' Generation")

        self._seed_song("UC_exo", 10, "exo_ls_mv", "EXO 엑소 'Love Shot' MV")
        self._seed_song("UC_exo", 11, "exo_gr_mv", "EXO 엑소 '으르렁 (Growl)' MV (Korean Ver.)")
        self._seed_song("UC_psy", 12, "psy_gs_mv", "PSY - GANGNAM STYLE(강남스타일) M/V")
        self._seed_song("UC_bp", 13, "bp_ps_aud", "BLACKPINK - 'Pretty Savage' (Official Audio)")
        self._seed_song("UC_snsd", 14, "snsd_gee_mv", "Girls' Generation 소녀시대 'Gee' MV")
        self.conn.commit()

        exo_map = song_grouping.group_channel_videos(
            self.conn,
            "UC_exo",
            catalog._existing_videos(self.conn, "UC_exo"),
            [
                {"video_id": "at_ls", "title": "Love Shot", "video_kind": "audio"},
                {"video_id": "at_gr", "title": "으르렁 Growl", "video_kind": "audio"},
            ],
            use_ai=False,
        )
        self.assertEqual(exo_map, {"at_ls": 10, "at_gr": 11})

        psy_map = song_grouping.group_channel_videos(
            self.conn,
            "UC_psy",
            catalog._existing_videos(self.conn, "UC_psy"),
            [{"video_id": "at_gs", "title": "강남스타일 (Gangnam Style)", "video_kind": "audio"}],
            use_ai=False,
        )
        self.assertEqual(psy_map, {"at_gs": 12})

        bp_map = song_grouping.group_channel_videos(
            self.conn,
            "UC_bp",
            catalog._existing_videos(self.conn, "UC_bp"),
            [{"video_id": "at_ps", "title": "Pretty Savage", "video_kind": "audio"}],
            use_ai=False,
        )
        self.assertEqual(bp_map, {"at_ps": 13})

        snsd_map = song_grouping.group_channel_videos(
            self.conn,
            "UC_snsd",
            catalog._existing_videos(self.conn, "UC_snsd"),
            [{"video_id": "at_gee", "title": "Gee", "video_kind": "audio"}],
            use_ai=False,
        )
        self.assertEqual(snsd_map, {"at_gee": 14})

    def test_art_track_matcher_matches_vocal_variants_and_guards_non_vocal_and_shared_channels(self):
        add_channel(self.conn, "UC_exo", "kpop", "EXO")
        add_channel(self.conn, "UC_shared", "kpop", "Shared Label")
        self.conn.execute("UPDATE channels SET is_shared = 1 WHERE channel_id = 'UC_shared'")
        self._seed_song("UC_exo", 20, "exo_ls_mv", "EXO 엑소 'Love Shot' MV")
        self._seed_song("UC_exo", 21, "bare_mv", "Tempo (Official MV)")
        self._seed_song("UC_shared", 22, "sh_mv", "EXO 엑소 'Love Shot' MV")
        self.conn.commit()

        exo_map = song_grouping.group_channel_videos(
            self.conn,
            "UC_exo",
            catalog._existing_videos(self.conn, "UC_exo"),
            [
                {"video_id": "at_rmx", "title": "Love Shot (Remix)", "video_kind": "audio"},
                {"video_id": "at_inst", "title": "Love Shot (Instrumental)", "video_kind": "audio"},
                {"video_id": "at_jpn", "title": "Love Shot (Japanese Ver.)", "video_kind": "audio"},
                {"video_id": "at_bare_rmx", "title": "Tempo (Remix)", "video_kind": "audio"},
                {"video_id": "at_bare_inst", "title": "Tempo (Inst.)", "video_kind": "audio"},
                {"video_id": "at_karaoke", "title": "Love Shot (Karaoke)", "video_kind": "audio"},
                {"video_id": "at_cover", "title": "Love Shot (Cover)", "video_kind": "audio"},
                {"video_id": "at_medley", "title": "Love Shot (Medley)", "video_kind": "audio"},
            ],
            use_ai=False,
        )
        self.assertEqual(exo_map, {"at_rmx": 20, "at_jpn": 20, "at_bare_rmx": 21})
        for vid in ("at_inst", "at_bare_inst", "at_karaoke", "at_cover", "at_medley"):
            self.assertNotIn(vid, exo_map, vid)

        shared_map = song_grouping.group_channel_videos(
            self.conn,
            "UC_shared",
            catalog._existing_videos(self.conn, "UC_shared"),
            [{"video_id": "sh_at", "title": "Love Shot", "video_kind": "audio"}],
            use_ai=False,
        )
        self.assertNotIn("sh_at", shared_map)
        song_ids = {r["song_id"] for r in self.conn.execute("SELECT song_id FROM songs")}
        self.assertEqual(song_ids, {20, 21, 22})

    def test_art_track_matcher_handles_dash_artist_and_featured_vocal_variants(self):
        add_channel(self.conn, "UC_ff", "kpop", "Fifty Fifty")
        self._seed_song("UC_ff", 50, "ff_cupid_mv", "FIFTY FIFTY (피프티피프티) - 'Cupid' Official MV")
        self.conn.commit()

        ff_map = song_grouping.group_channel_videos(
            self.conn,
            "UC_ff",
            catalog._existing_videos(self.conn, "UC_ff"),
            [
                {"video_id": "at_orig", "title": "Cupid", "video_kind": "audio"},
                {"video_id": "at_twin", "title": "Cupid (Twin Version)", "video_kind": "audio"},
                {"video_id": "at_feat", "title": "Cupid (Twin Ver.) (feat. Sabrina Carpenter)", "video_kind": "audio"},
                {"video_id": "at_dash_feat", "title": "Cupid – Twin Ver. (feat. Sabrina Carpenter)", "video_kind": "audio"},
                {"video_id": "at_sped", "title": "Cupid - Twin Ver. (FIFTY FIFTY) (Sped Up Version)", "video_kind": "audio"},
                {"video_id": "at_live", "title": "Cupid (Twin Ver.) (Live Studio Version OT4)", "video_kind": "audio"},
                {"video_id": "at_slow", "title": "Cupid - Twin Ver. (Slowed Down Version)", "video_kind": "audio"},
                {"video_id": "at_dash", "title": "Cupid - Twin Ver.", "video_kind": "audio"},
                {"video_id": "at_inst", "title": "Cupid - Instrumental", "video_kind": "audio"},
                {"video_id": "at_plain_feat", "title": "Cupid (feat. Unrelated Artist)", "video_kind": "audio"},
            ],
            use_ai=False,
        )
        for vid in ("at_orig", "at_twin", "at_feat", "at_dash_feat", "at_sped", "at_live", "at_slow", "at_dash"):
            self.assertEqual(ff_map.get(vid), 50, vid)
        self.assertNotIn("at_inst", ff_map)
        self.assertNotIn("at_plain_feat", ff_map)

    def test_bare_art_tracks_match_bilingual_script_parts_and_ignore_existing_credits(self):
        add_channel(self.conn, "UC_bp", "kpop", "BLACKPINK")
        add_channel(self.conn, "UC_bb", "kpop", "BIGBANG")
        self._seed_song("UC_bp", 30, "bp_jump", "BLACKPINK - ‘뛰어(JUMP)’ M/V")
        self._seed_song("UC_bp", 31, "bp_ice", "BLACKPINK - 'Ice Cream (with Selena Gomez)' M/V")
        self._seed_song("UC_bb", 32, "bb_sober", "BIGBANG - 맨정신(SOBER) M/V")
        self._seed_song("UC_bb", 33, "bb_haru", "BIGBANG - 하루하루(HARU HARU) M/V")
        self._seed_song("UC_bb", 34, "bb_lie", "BIGBANG - 거짓말(LIE) M/V")
        self.conn.commit()

        bp_map = song_grouping.group_channel_videos(
            self.conn,
            "UC_bp",
            catalog._existing_videos(self.conn, "UC_bp"),
            [
                {"video_id": "at_jump", "title": "JUMP", "video_kind": "audio"},
                {"video_id": "at_ice", "title": "Ice Cream", "video_kind": "audio"},
            ],
            use_ai=False,
        )
        self.assertEqual(bp_map, {"at_jump": 30, "at_ice": 31})

        bb_map = song_grouping.group_channel_videos(
            self.conn,
            "UC_bb",
            catalog._existing_videos(self.conn, "UC_bb"),
            [
                {"video_id": "at_sober", "title": "SOBER", "video_kind": "audio"},
                {"video_id": "at_haru", "title": "Haru Haru", "video_kind": "audio"},
                {"video_id": "at_haru_live", "title": "Haru Haru (Live)", "video_kind": "audio"},
                {"video_id": "at_haru_inst", "title": "Haru Haru (Instrumental)", "video_kind": "audio"},
                {"video_id": "at_lies", "title": "Lies", "video_kind": "audio"},
                {"video_id": "at_lies_rmx", "title": "Lies (Remix Version)", "video_kind": "audio"},
            ],
            use_ai=False,
        )
        self.assertEqual(bb_map, {"at_sober": 32, "at_haru": 33, "at_haru_live": 33})
        song_ids = {r["song_id"] for r in self.conn.execute("SELECT song_id FROM songs")}
        self.assertEqual(song_ids, {30, 31, 32, 33, 34})

    def test_bilingual_script_part_matching_keeps_ambiguity_guard(self):
        add_channel(self.conn, "UC_dup", "kpop", "Artist")
        self._seed_song("UC_dup", 40, "mv_a", "Artist - '가(Echo)' M/V")
        self._seed_song("UC_dup", 41, "mv_b", "Artist - '나(Echo)' M/V")
        self.conn.commit()

        result = song_grouping.group_channel_videos(
            self.conn,
            "UC_dup",
            catalog._existing_videos(self.conn, "UC_dup"),
            [{"video_id": "at_echo", "title": "Echo", "video_kind": "audio"}],
            use_ai=False,
        )
        self.assertEqual(result, {})
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM songs").fetchone()[0], 2)

    def test_bilingual_art_track_rejects_conflicting_hangul_and_generic_intro_part(self):
        add_channel(self.conn, "UC_vic", "kpop", "Victon")
        add_channel(self.conn, "UC_bb2", "kpop", "BigBang")
        self._seed_song("UC_vic", 42, "vic_mv", "VICTON 빅톤 '뺏길까봐' 안무 영상")
        self._seed_song("UC_bb2", 43, "bb_intro", "TAEYANG - WHITE NIGHT 'Intro' M/V")
        db.upsert_video(
            self.conn, "at_vic_orig", "UC_vic", "STAY WITH ME (뺏길까봐)",
            "https://www.youtube.com/watch?v=at_vic_orig", "2017-01-01T00:00:00Z", "2026-01-01",
            song_id=42, video_kind="audio",
        )
        self.conn.commit()

        vic_map = song_grouping.group_channel_videos(
            self.conn,
            "UC_vic",
            catalog._existing_videos(self.conn, "UC_vic"),
            [{"video_id": "at_vic_other", "title": "Stay With Me (뒤돌지마)", "video_kind": "audio"}],
            use_ai=False,
        )
        self.assertEqual(vic_map, {})

        bb_map = song_grouping.group_channel_videos(
            self.conn,
            "UC_bb2",
            catalog._existing_videos(self.conn, "UC_bb2"),
            [{"video_id": "at_bb_other", "title": "모두 다 소리쳐 (Intro)", "video_kind": "audio"}],
            use_ai=False,
        )
        self.assertEqual(bb_map, {})


class DbVideoKindAndChartsTest(unittest.TestCase):
    def setUp(self):
        self.conn = make_db(keep_open=True)
        self.addCleanup(self.conn.really_close)
        patcher = mock.patch.object(db, "get_connection", return_value=self.conn)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_video_kind_migration_upsert_preservation_and_record_snapshot(self):
        columns = {r["name"] for r in self.conn.execute("PRAGMA table_info(videos)")}
        self.assertIn("video_kind", columns)

        add_channel(self.conn, "UC_exo", "kpop", "EXO")
        db.upsert_video(
            self.conn, "at1", "UC_exo", "Love Shot",
            "https://www.youtube.com/watch?v=at1",
            "2018-12-13T00:00:00Z", "2026-12-07",
            song_id=None, tags="[]", video_kind="audio",
        )
        db.upsert_video(
            self.conn, "at1", "UC_exo", "Love Shot",
            "https://www.youtube.com/watch?v=at1",
            "2018-12-13T00:00:00Z", "2026-12-07",
            song_id=1, tags="[]", video_kind=None,
        )
        row = self.conn.execute("SELECT song_id, video_kind FROM videos WHERE video_id = 'at1'").fetchone()
        self.assertEqual((row["song_id"], row["video_kind"]), (1, "audio"))

        db.record_snapshot(self.conn, "at1", 145_000_000, snapshot_date="2026-12-07")
        db.record_snapshot(self.conn, "at1", 999_999_999, snapshot_date="2026-12-07")
        snaps = self.conn.execute(
            "SELECT views FROM view_snapshots WHERE video_id = 'at1' AND snapshot_date = '2026-12-07'"
        ).fetchall()
        self.assertEqual([r["views"] for r in snaps], [145_000_000])

    def test_charts_treat_art_track_as_static_audio_and_never_pick_over_mv(self):
        add_channel(self.conn, "UC_exo", "kpop", "EXO")
        today_iso = date.today().isoformat()
        pub_iso = f"{today_iso}T00:00:00Z"
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) VALUES "
            "(1, 'UC_exo', 'Love Shot', '2026-01-01'), "
            "(2, 'UC_exo', 'Audio Only Track', '2026-01-01')"
        )
        db.upsert_video(
            self.conn, "mv1", "UC_exo", "EXO 엑소 'Love Shot' MV",
            "https://www.youtube.com/watch?v=mv1", pub_iso, today_iso, song_id=1,
        )
        db.upsert_video(
            self.conn, "at1", "UC_exo", "Love Shot",
            "https://www.youtube.com/watch?v=at1", pub_iso, today_iso, song_id=1, video_kind="audio",
        )
        db.upsert_video(
            self.conn, "at_only", "UC_exo", "Audio Only Track",
            "https://www.youtube.com/watch?v=at_only", pub_iso, today_iso, song_id=2, video_kind="audio",
        )
        add_snapshot(self.conn, "mv1", today_iso, 100_000_000)
        add_snapshot(self.conn, "at1", today_iso, 200_000_000)
        add_snapshot(self.conn, "at_only", today_iso, 50_000_000)
        self.conn.commit()

        unfiltered_def = {
            "name": "alltime", "genre": "kpop", "metric": "cumulative",
            "window_days": None, "limit": 10,
        }
        with mock.patch.object(charts, "_load_definition", return_value=unfiltered_def), \
             mock.patch.object(charts.snapshot, "take_snapshot"):
            results = charts.compute_chart("alltime")
        self.assertEqual([(r["id"], r["views"]) for r in results], [("mv1", 300_000_000), ("at_only", 50_000_000)])

        mv_only_def = {
            "name": "new_week", "genre": "kpop", "metric": "cumulative",
            "window_days": None, "limit": 10, "required_video_kinds": ["mv", "live_clip"],
        }
        with mock.patch.object(charts, "_load_definition", return_value=mv_only_def), \
             mock.patch.object(charts.snapshot, "take_snapshot"):
            filtered = charts.compute_chart("new_week")
        self.assertEqual([(r["id"], r["views"]) for r in filtered], [("mv1", 300_000_000)])


class ArtTracksDiscoveryAndSyncTest(unittest.TestCase):
    def setUp(self):
        self.conn = make_db(keep_open=True)
        self.addCleanup(self.conn.really_close)
        patcher = mock.patch.object(db, "get_connection", return_value=self.conn)
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def _song_item(video_id, title):
        return {
            "musicResponsiveListItemRenderer": {
                "playlistItemData": {"videoId": video_id},
                "flexColumns": [
                    {
                        "musicResponsiveListItemFlexColumnRenderer": {
                            "text": {"runs": [{"text": title}]}
                        }
                    }
                ],
            }
        }

    def test_discover_channel_art_tracks_follows_more_playlist_dedupes_and_handles_errors(self):
        from registry import art_tracks

        artist_payload = {
            "contents": {
                "singleColumnBrowseResultsRenderer": {
                    "tabs": [{
                        "tabRenderer": {
                            "content": {
                                "sectionListRenderer": {
                                    "contents": [
                                        {
                                            "musicShelfRenderer": {
                                                "title": {"runs": [{"text": "Top songs"}]},
                                                "bottomEndpoint": {
                                                    "browseEndpoint": {"browseId": "VLOLAK5uy_more123"}
                                                },
                                                "contents": [
                                                    self._song_item("vid_a", "Love Shot"),
                                                    self._song_item("vid_b", "으르렁 Growl"),
                                                ],
                                            }
                                        },
                                        {
                                            "musicShelfRenderer": {
                                                "title": {"runs": [{"text": "Albums"}]},
                                                "contents": [self._song_item("vid_ignore", "Album Item")],
                                            }
                                        },
                                    ]
                                }
                            }
                        }
                    }]
                }
            }
        }
        more_payload = {
            "contents": {
                "twoColumnBrowseResultsRenderer": {
                    "secondaryContents": {
                        "sectionListRenderer": {
                            "contents": [{
                                "musicPlaylistShelfRenderer": {
                                    "contents": [
                                        self._song_item("vid_b", "으르렁 Growl"),
                                        self._song_item("vid_c", "Tempo"),
                                    ]
                                }
                            }]
                        }
                    }
                }
            }
        }

        calls = []

        class _FakeSession:
            def post(self, url, json=None, headers=None, timeout=None):
                calls.append((url, json["browseId"], json["context"]["client"]["clientName"]))
                if json["browseId"] == "UC_exo":
                    return _FakeResponse(artist_payload)
                return _FakeResponse(more_payload)

        found = art_tracks.discover_channel_art_tracks("UC_exo", session=_FakeSession())
        self.assertEqual(
            found,
            [
                {"video_id": "vid_a", "title": "Love Shot"},
                {"video_id": "vid_b", "title": "으르렁 Growl"},
                {"video_id": "vid_c", "title": "Tempo"},
            ],
        )
        self.assertEqual(calls[0][1:], ("UC_exo", "WEB_REMIX"))
        self.assertEqual(calls[1][1:], ("VLOLAK5uy_more123", "WEB_REMIX"))

        class _ErrorSession:
            def post(self, url, json=None, headers=None, timeout=None):
                return _FakeResponse({}, status_code=500)

        with redirect_stdout(io.StringIO()):
            self.assertEqual(art_tracks.discover_channel_art_tracks("UC_exo", session=_ErrorSession()), [])

        class _BadJsonSession:
            def post(self, url, json=None, headers=None, timeout=None):
                return _FakeResponse({}, status_code=200, json_error=True)

        with redirect_stdout(io.StringIO()):
            self.assertEqual(art_tracks.discover_channel_art_tracks("UC_exo", session=_BadJsonSession()), [])

    def test_discover_channel_art_tracks_browses_albums_and_singles_release_playlists(self):
        from registry import art_tracks

        def _release_card(title, playlist_id):
            return {
                "musicTwoRowItemRenderer": {
                    "title": {"runs": [{"text": title}]},
                    "thumbnailOverlay": {
                        "musicItemThumbnailOverlayRenderer": {
                            "content": {
                                "musicPlayButtonRenderer": {
                                    "playNavigationEndpoint": {
                                        "watchPlaylistEndpoint": {"playlistId": playlist_id}
                                    }
                                }
                            }
                        }
                    },
                }
            }

        artist_payload = {
            "contents": {
                "singleColumnBrowseResultsRenderer": {
                    "tabs": [{
                        "tabRenderer": {
                            "content": {
                                "sectionListRenderer": {
                                    "contents": [
                                        {
                                            "musicShelfRenderer": {
                                                "title": {"runs": [{"text": "Top songs"}]},
                                                "contents": [self._song_item("vid_twin", "Cupid (Twin Version)")],
                                            }
                                        },
                                        {
                                            "musicCarouselShelfRenderer": {
                                                "header": {
                                                    "musicCarouselShelfBasicHeaderRenderer": {
                                                        "title": {"runs": [{"text": "Albums"}]},
                                                    }
                                                },
                                                "contents": [_release_card("The Beginning", "OLAK5uy_album1")],
                                            }
                                        },
                                        {
                                            "musicCarouselShelfRenderer": {
                                                "header": {
                                                    "musicCarouselShelfBasicHeaderRenderer": {
                                                        "title": {"runs": [{"text": "Singles & EPs"}]},
                                                        "moreContentButton": {
                                                            "buttonRenderer": {
                                                                "navigationEndpoint": {
                                                                    "browseEndpoint": {"browseId": "MPAD_singles"}
                                                                }
                                                            }
                                                        },
                                                    }
                                                },
                                                "contents": [_release_card("The Beginning: Cupid", "OLAK5uy_single1")],
                                            }
                                        },
                                        {
                                            "musicCarouselShelfRenderer": {
                                                "header": {
                                                    "musicCarouselShelfBasicHeaderRenderer": {
                                                        "title": {"runs": [{"text": "Playlists by FIFTY FIFTY"}]},
                                                    }
                                                },
                                                "contents": [_release_card("Ignore Playlist", "OLAK5uy_ignored")],
                                            }
                                        },
                                    ]
                                }
                            }
                        }
                    }]
                }
            }
        }
        more_singles_payload = {
            "contents": {
                "gridRenderer": {
                    "items": [
                        _release_card("The Beginning: Cupid", "OLAK5uy_single1"),
                        _release_card("Cupid (feat. Sabrina)", "OLAK5uy_single2"),
                    ]
                }
            }
        }
        playlists = {
            "VLOLAK5uy_album1": [self._song_item("vid_album_twin", "Cupid (Twin Version)")],
            "VLOLAK5uy_single1": [
                self._song_item("vid_kor", "Cupid"),
                self._song_item("vid_twin", "Cupid (Twin Version)"),
            ],
            "VLOLAK5uy_single2": [self._song_item("vid_feat", "Cupid (Twin Ver.) (feat. Sabrina Carpenter)")],
        }
        calls = []

        class _FakeSession:
            def post(self, url, json=None, headers=None, timeout=None):
                bid = json["browseId"]
                calls.append(bid)
                if bid == "UC_ff":
                    return _FakeResponse(artist_payload)
                if bid == "MPAD_singles":
                    return _FakeResponse(more_singles_payload)
                return _FakeResponse({"musicPlaylistShelfRenderer": {"contents": playlists.get(bid, [])}})

        found = art_tracks.discover_channel_art_tracks("UC_ff", session=_FakeSession())
        self.assertEqual(
            found,
            [
                {"video_id": "vid_twin", "title": "Cupid (Twin Version)"},
                {"video_id": "vid_album_twin", "title": "Cupid (Twin Version)"},
                {"video_id": "vid_kor", "title": "Cupid"},
                {"video_id": "vid_feat", "title": "Cupid (Twin Ver.) (feat. Sabrina Carpenter)"},
            ],
        )
        self.assertNotIn("VLOLAK5uy_ignored", calls)
        self.assertEqual(calls.count("VLOLAK5uy_single1"), 1)

        bounded_calls = []

        class _BoundedFakeSession:
            def post(self, url, json=None, headers=None, timeout=None):
                bid = json["browseId"]
                bounded_calls.append(bid)
                if bid == "UC_ff":
                    return _FakeResponse(artist_payload)
                return _FakeResponse({"musicPlaylistShelfRenderer": {"contents": playlists.get(bid, [])}})

        bounded = art_tracks.discover_channel_art_tracks("UC_ff", session=_BoundedFakeSession(), max_releases=1)
        self.assertNotIn("MPAD_singles", bounded_calls)
        self.assertEqual([item["video_id"] for item in bounded], ["vid_twin", "vid_album_twin", "vid_kor"])

    def test_sync_art_tracks_max_releases_backfills_new_channels_and_bounds_synced_channels(self):
        from registry import art_tracks

        add_channel(self.conn, "UC_new", "kpop", "New Act", "wikidata")
        add_channel(self.conn, "UC_old", "kpop", "Old Act", "wikidata")
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (1, 'UC_old', 'Old Act - Hit MV', '2026-01-01')"
        )
        db.upsert_video(
            self.conn, "old_at", "UC_old", "Hit", "https://www.youtube.com/watch?v=old_at",
            "2025-01-01T00:00:00Z", "2026-01-01", song_id=1, video_kind="audio",
        )
        self.conn.commit()

        seen_limits = {}

        def _fake_discover(channel_id, session=None, max_releases=None):
            seen_limits[channel_id] = max_releases
            return []

        with mock.patch.object(art_tracks, "discover_channel_art_tracks", side_effect=_fake_discover):
            art_tracks.sync_art_tracks("kpop", use_ai=False, max_releases=3)

        self.assertEqual(seen_limits, {"UC_new": None, "UC_old": 3})

    def test_is_official_art_track_validates_description_duration_and_filters(self):
        from registry import art_tracks

        good_meta = {
            "description": "Provided to YouTube by SM Entertainment\n\nLove Shot · EXO\n\nAuto-generated by YouTube.",
            "duration": 200,
            "tags": ["EXO", "Love Shot"],
            "contains_synthetic_media": False,
        }
        self.assertTrue(art_tracks.is_official_art_track("Love Shot", good_meta))
        self.assertFalse(art_tracks.is_official_art_track("Love Shot", {**good_meta, "description": "Provided to YouTube only"}))
        self.assertFalse(art_tracks.is_official_art_track("Love Shot", {**good_meta, "description": "Auto-generated by YouTube only"}))
        self.assertFalse(art_tracks.is_official_art_track("Love Shot", {**good_meta, "duration": 30}))
        self.assertFalse(art_tracks.is_official_art_track("Love Shot", {**good_meta, "duration": 900}))
        self.assertFalse(art_tracks.is_official_art_track("Love Shot (Instrumental)", good_meta))
        self.assertFalse(art_tracks.is_official_art_track("Love Shot", {**good_meta, "tags": ["Suno"]}))
        self.assertFalse(art_tracks.is_official_art_track("Love Shot", {**good_meta, "tags": ["SM Classics"]}))

    def test_sync_art_tracks_filters_channels_upserts_snapshots_and_groups(self):
        from registry import art_tracks

        add_channel(self.conn, "UC_exo", "kpop", "EXO", "wikidata")
        add_channel(self.conn, "UC_shared", "kpop", "Shared", "manual")
        add_channel(self.conn, "UC_manual", "kpop", "Manual", "manual_video")
        self.conn.execute("UPDATE channels SET is_shared = 1 WHERE channel_id = 'UC_shared'")
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (1, 'UC_exo', 'EXO 엑소 ''Love Shot'' MV', '2026-01-01')"
        )
        add_video(self.conn, "mv_ls", "UC_exo", title="EXO 엑소 'Love Shot' MV", song_id=1)
        self.conn.executemany(
            "INSERT INTO rejected_videos (video_id, channel_id, title, checked_at, reason) VALUES (?, ?, ?, '2026-01-01', ?)",
            [
                ("already_rej", "UC_exo", "Old", "metadata"),
                ("legacy_title_rej", "UC_exo", "Love Shot (Remix)", None),
            ],
        )
        self.conn.commit()

        discovered_calls = []

        def _fake_discover(channel_id, session=None):
            discovered_calls.append(channel_id)
            return [
                {"video_id": "mv_ls", "title": "Love Shot"},
                {"video_id": "already_rej", "title": "Old"},
                {"video_id": "legacy_title_rej", "title": "Love Shot (Remix)"},
                {"video_id": "at_ls", "title": "Love Shot"},
                {"video_id": "at_unmatched", "title": "Album B-Side"},
                {"video_id": "not_art", "title": "Fan Upload"},
            ]

        fake_meta = {
            "https://www.youtube.com/watch?v=at_ls": {
                "views": 145_000_000,
                "duration": 200,
                "release_date": "2018.12.13",
                "tags": ["EXO"],
                "description": "Provided to YouTube by SM\n\nAuto-generated by YouTube.",
                "contains_synthetic_media": False,
            },
            "https://www.youtube.com/watch?v=legacy_title_rej": {
                "views": 12_000_000,
                "duration": 200,
                "release_date": "2018.12.13",
                "tags": ["EXO"],
                "description": "Provided to YouTube by SM\n\nAuto-generated by YouTube.",
                "contains_synthetic_media": False,
            },
            "https://www.youtube.com/watch?v=at_unmatched": {
                "views": 5_000_000,
                "duration": 195,
                "release_date": "2018.12.13",
                "tags": ["EXO"],
                "description": "Provided to YouTube by SM\n\nAuto-generated by YouTube.",
                "contains_synthetic_media": False,
            },
            "https://www.youtube.com/watch?v=not_art": {
                "views": 500,
                "duration": 200,
                "release_date": "2020.01.01",
                "tags": [],
                "description": "Regular user upload",
                "contains_synthetic_media": False,
            },
        }

        with mock.patch.object(art_tracks, "discover_channel_art_tracks", side_effect=_fake_discover), \
             mock.patch.object(art_tracks.youtube_api, "batch_fetch_metadata", return_value=fake_meta) as fetch, \
             mock.patch.object(song_grouping, "call_gemini", side_effect=AssertionError("AI must not run")), \
             redirect_stdout(io.StringIO()):
            summary = art_tracks.sync_art_tracks("kpop", use_ai=False)

        self.assertEqual(discovered_calls, ["UC_exo"])
        self.assertEqual(
            set(fetch.call_args[0][0]),
            {
                "https://www.youtube.com/watch?v=legacy_title_rej",
                "https://www.youtube.com/watch?v=at_ls",
                "https://www.youtube.com/watch?v=at_unmatched",
                "https://www.youtube.com/watch?v=not_art",
            },
        )
        self.assertEqual(summary["channels_checked"], 1)
        self.assertEqual(summary["added"], 2)
        self.assertEqual(summary["unmatched"], 1)
        self.assertEqual(summary["rejected"], 1)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM songs").fetchone()[0], 1)
        self.assertIsNone(
            self.conn.execute("SELECT 1 FROM videos WHERE video_id = 'at_unmatched'").fetchone()
        )
        self.assertIsNone(
            self.conn.execute("SELECT 1 FROM rejected_videos WHERE video_id = 'at_unmatched'").fetchone()
        )

        row = self.conn.execute(
            "SELECT song_id, video_kind, published_at FROM videos WHERE video_id = 'at_ls'"
        ).fetchone()
        self.assertEqual(row["song_id"], 1)
        self.assertEqual(row["video_kind"], "audio")
        self.assertEqual(row["published_at"], "2018-12-13T00:00:00Z")

        rescued_row = self.conn.execute(
            "SELECT song_id, video_kind FROM videos WHERE video_id = 'legacy_title_rej'"
        ).fetchone()
        self.assertEqual((rescued_row["song_id"], rescued_row["video_kind"]), (1, "audio"))

        snap = self.conn.execute(
            "SELECT views FROM view_snapshots WHERE video_id = 'at_ls'"
        ).fetchone()
        self.assertEqual(snap["views"], 145_000_000)

        rejected_ids = {r["video_id"] for r in self.conn.execute("SELECT video_id FROM rejected_videos")}
        self.assertIn("not_art", rejected_ids)
        self.assertIn("already_rej", rejected_ids)
        self.assertNotIn("legacy_title_rej", rejected_ids)
        self.assertNotIn("at_ls", rejected_ids)

    def test_sync_art_tracks_keeps_listed_tracks_and_excluded_songs_out(self):
        from registry import art_tracks

        add_channel(self.conn, "UC_exo", "kpop", "EXO", "wikidata")
        for song_id, vid, song in ((1, "mv_ls", "Love Shot"), (2, "mv_listed", "Monster"), (3, "mv_growl", "Growl")):
            self.conn.execute(
                "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
                "VALUES (?, 'UC_exo', ?, '2026-01-01')",
                (song_id, f"EXO 엑소 '{song}' MV"),
            )
            add_video(self.conn, vid, "UC_exo", title=f"EXO 엑소 '{song}' MV", song_id=song_id)
        self.conn.commit()

        def _art_meta(views):
            return {
                "views": views, "duration": 200, "release_date": "2018.12.13", "tags": ["EXO"],
                "description": "Provided to YouTube by SM\n\nAuto-generated by YouTube.",
                "contains_synthetic_media": False,
            }

        fake_meta = {
            "https://www.youtube.com/watch?v=at_ls": _art_meta(145_000_000),
            "https://www.youtube.com/watch?v=at_monster": _art_meta(90_000_000),
            "https://www.youtube.com/watch?v=at_listed": _art_meta(80_000_000),
        }
        discovered = [
            {"video_id": "at_ls", "title": "Love Shot"},
            {"video_id": "at_monster", "title": "Monster"},
            {"video_id": "at_listed", "title": "Growl"},
        ]

        with mock.patch.object(art_tracks, "discover_channel_art_tracks", return_value=discovered), \
             mock.patch.object(art_tracks.youtube_api, "batch_fetch_metadata", return_value=fake_meta) as fetch, \
             mock.patch.object(
                 art_tracks.discovery, "excluded_song_ids", return_value=frozenset({"mv_listed", "at_listed"}),
             ), \
             mock.patch.object(song_grouping, "call_gemini", side_effect=AssertionError("AI must not run")), \
             redirect_stdout(io.StringIO()):
            summary = art_tracks.sync_art_tracks("kpop", use_ai=False)

        # A listed Art Track is rejected before any metadata lookup.
        self.assertNotIn("https://www.youtube.com/watch?v=at_listed", fetch.call_args[0][0])
        self.assertEqual(
            self.conn.execute("SELECT reason FROM rejected_videos WHERE video_id = 'at_listed'").fetchone()["reason"],
            "metadata",
        )
        # An Art Track of a song holding a listed upload stays out, and the song keeps only its listed upload.
        self.assertIsNone(self.conn.execute("SELECT 1 FROM videos WHERE video_id = 'at_monster'").fetchone())
        self.assertEqual(
            [r["video_id"] for r in self.conn.execute("SELECT video_id FROM videos WHERE song_id = 2")],
            ["mv_listed"],
        )
        # The unlisted song of the same act still gains its Art Track.
        self.assertEqual(
            self.conn.execute("SELECT song_id FROM videos WHERE video_id = 'at_ls'").fetchone()["song_id"], 1,
        )
        self.assertEqual((summary["added"], summary["unmatched"], summary["rejected"]), (1, 1, 1))


class RecheckRejectedAndCliTest(unittest.TestCase):
    def setUp(self):
        self.conn = make_db(keep_open=True)
        self.addCleanup(self.conn.really_close)
        patcher = mock.patch.object(db, "get_connection", return_value=self.conn)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_recheck_rejected_videos_rescues_newly_allowed_and_respects_shared_gate(self):
        add_channel(self.conn, "UC_bp", "kpop", "BLACKPINK", "wikidata")
        add_channel(self.conn, "UC_gated", "kpop", "Broadcast TV", "manual")
        self.conn.execute(
            "UPDATE channels SET is_shared = 1, require_confirmed_artist = 1 WHERE channel_id = 'UC_gated'"
        )
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (1, 'UC_bp', 'BLACKPINK - ''STAY'' M/V', '2026-01-01')"
        )
        add_video(self.conn, "bp_mv", "UC_bp", title="BLACKPINK - 'STAY' M/V", song_id=1)
        self.conn.executemany(
            "INSERT INTO rejected_videos (video_id, channel_id, title, checked_at) VALUES (?, ?, ?, '2026-01-01')",
            [
                ("bp_inki", "UC_bp", "BLACKPINK - 'STAY' 1106 SBS Inkigayo"),
                ("bp_behind", "UC_bp", "BLACKPINK SBS Inkigayo Behind"),
                ("bp_short", "UC_bp", "BLACKPINK - 'STAY' Dance Video"),
                ("sh_bp", "UC_gated", "BLACKPINK - 'STAY' 1106 SBS Inkigayo"),
                ("sh_other", "UC_gated", "Untracked Act - 'Song' Dance Video"),
            ],
        )
        self.conn.commit()

        fetched_urls = []

        def _fake_fetch(urls, **kwargs):
            fetched_urls.extend(urls)
            return {
                "https://www.youtube.com/watch?v=bp_inki": {
                    "views": 12_345_678,
                    "duration": 230,
                    "release_date": "2016.11.06",
                    "tags": ["BLACKPINK"],
                    "description": "",
                    "contains_synthetic_media": False,
                },
                "https://www.youtube.com/watch?v=bp_short": {
                    "views": 1000,
                    "duration": 25,
                    "release_date": "2016.11.06",
                    "tags": [],
                    "description": "",
                    "contains_synthetic_media": False,
                },
                "https://www.youtube.com/watch?v=sh_bp": {
                    "views": 5_000_000,
                    "duration": 230,
                    "release_date": "2016.11.06",
                    "tags": [],
                    "description": "",
                    "contains_synthetic_media": False,
                },
            }

        with mock.patch.object(catalog, "batch_fetch_metadata", side_effect=_fake_fetch), \
             mock.patch.object(song_grouping, "call_gemini", side_effect=AssertionError("AI must not run")), \
             redirect_stdout(io.StringIO()):
            summary = catalog.recheck_rejected_videos("kpop")

        self.assertEqual(
            set(fetched_urls),
            {
                "https://www.youtube.com/watch?v=bp_inki",
                "https://www.youtube.com/watch?v=bp_short",
                "https://www.youtube.com/watch?v=sh_bp",
            },
        )
        self.assertEqual(summary["rescued"], 2)

        rows = {
            r["video_id"]: r["song_id"]
            for r in self.conn.execute("SELECT video_id, song_id FROM videos")
        }
        self.assertEqual(rows["bp_inki"], 1)
        self.assertEqual(rows["sh_bp"], 1)
        self.assertNotIn("bp_short", rows)
        self.assertNotIn("bp_behind", rows)
        self.assertNotIn("sh_other", rows)

        rejected = {r["video_id"] for r in self.conn.execute("SELECT video_id FROM rejected_videos")}
        self.assertNotIn("bp_inki", rejected)
        self.assertNotIn("sh_bp", rejected)
        self.assertIn("bp_behind", rejected)
        self.assertIn("bp_short", rejected)
        self.assertIn("sh_other", rejected)

        snaps = dict(self.conn.execute("SELECT video_id, views FROM view_snapshots"))
        self.assertEqual(snaps["bp_inki"], 12_345_678)
        self.assertEqual(snaps["sh_bp"], 5_000_000)

    def test_recheck_rejected_skips_grouping_and_base_allowed_rows_and_rescues_title_rejections(self):
        add_channel(self.conn, "UC_bp", "kpop", "BLACKPINK", "wikidata")
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (1, 'UC_bp', 'BLACKPINK - ''STAY'' M/V', '2026-01-01')"
        )
        add_video(self.conn, "bp_mv", "UC_bp", title="BLACKPINK - 'STAY' M/V", song_id=1)
        columns = {r["name"] for r in self.conn.execute("PRAGMA table_info(rejected_videos)")}
        self.assertIn("reason", columns)
        self.conn.executemany(
            "INSERT INTO rejected_videos (video_id, channel_id, title, checked_at, reason) "
            "VALUES (?, ?, ?, '2026-01-01', ?)",
            [
                ("grp_mv", "UC_bp", "BLACKPINK - 'STAY' M/V", "grouping"),
                ("grp_new", "UC_bp", "BLACKPINK - 'STAY' Dance Video", "grouping"),
                ("meta_row", "UC_bp", "BLACKPINK - 'STAY' Dance Video", "metadata"),
                ("legacy_mv", "UC_bp", "[Making] BLACKPINK 'STAY' MV #1", None),
                ("legacy_base_ok", "UC_bp", "Storyboards to Final MV", None),
                ("legacy_title_new", "UC_bp", "BLACKPINK - 'STAY' 1106 SBS Inkigayo", None),
                ("explicit_title", "UC_bp", "BLACKPINK - 'STAY' Dance Video", "title"),
            ],
        )
        self.conn.commit()

        fetched_urls = []

        def _fake_fetch(urls, **kwargs):
            fetched_urls.extend(urls)
            return {
                url: {
                    "views": 1_000_000,
                    "duration": 220,
                    "release_date": "2016.11.06",
                    "tags": ["BLACKPINK"],
                    "description": "",
                    "contains_synthetic_media": False,
                }
                for url in urls
            }

        with mock.patch.object(catalog, "batch_fetch_metadata", side_effect=_fake_fetch), \
             mock.patch.object(song_grouping, "call_gemini", side_effect=AssertionError("AI must not run")), \
             redirect_stdout(io.StringIO()):
            summary = catalog.recheck_rejected_videos("kpop")

        self.assertEqual(
            set(fetched_urls),
            {
                "https://www.youtube.com/watch?v=legacy_title_new",
                "https://www.youtube.com/watch?v=explicit_title",
            },
        )
        self.assertEqual(summary["rescued"], 2)
        videos = {r["video_id"] for r in self.conn.execute("SELECT video_id FROM videos")}
        self.assertIn("legacy_title_new", videos)
        self.assertIn("explicit_title", videos)
        for stayed in ("grp_mv", "grp_new", "meta_row", "legacy_mv", "legacy_base_ok"):
            self.assertNotIn(stayed, videos, stayed)
        rejected = {r["video_id"] for r in self.conn.execute("SELECT video_id FROM rejected_videos")}
        for stayed in ("grp_mv", "grp_new", "meta_row", "legacy_mv", "legacy_base_ok"):
            self.assertIn(stayed, rejected, stayed)

    def test_recheck_rejected_attaches_legit_stages_and_rejects_unmatched_covers_without_minting(self):
        add_channel(self.conn, "UC_idle", "kpop", "I-dle", "wikidata")
        add_channel(self.conn, "UC_unis", "kpop", "UNIS", "wikidata")
        add_channel(self.conn, "UC_kbs", "kpop", "KBS WORLD TV", "manual")
        self.conn.execute(
            "UPDATE channels SET is_shared = 1, require_confirmed_artist = 1 WHERE channel_id = 'UC_kbs'"
        )
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (1, 'UC_idle', '(여자)아이들((G)I-DLE) - ''퀸카 (Queencard)'' Official Music Video', '2026-01-01')"
        )
        add_video(
            self.conn,
            "idle_qc_mv",
            "UC_idle",
            title="(여자)아이들((G)I-DLE) - '퀸카 (Queencard)' Official Music Video",
            song_id=1,
        )
        self.conn.executemany(
            "INSERT INTO rejected_videos (video_id, channel_id, title, checked_at, reason) "
            "VALUES (?, ?, ?, '2026-01-01', 'title')",
            [
                ("qc_seasons", "UC_kbs", "i-dle 아이들 - Queencard [The Seasons S8 EP.20] | KBS WORLD TV 260213"),
                ("idle_cover", "UC_kbs", "i-dle 아이들 - Lady Marmalade [The Seasons S8 EP.21] | KBS WORLD TV 260220"),
                ("unis_cheer", "UC_unis", "UNIS '연세여 사랑한다' @YONSEI UNIVERSITY"),
            ],
        )
        self.conn.commit()

        def _fake_fetch(urls, **kwargs):
            return {
                url: {
                    "views": 2_000_000,
                    "duration": 210,
                    "release_date": "2026.02.13",
                    "tags": [],
                    "description": "",
                    "contains_synthetic_media": False,
                }
                for url in urls
            }

        with mock.patch.object(catalog, "batch_fetch_metadata", side_effect=_fake_fetch), \
             mock.patch.object(song_grouping, "call_gemini", side_effect=AssertionError("AI must not run")), \
             redirect_stdout(io.StringIO()):
            summary = catalog.recheck_rejected_videos("kpop")

        self.assertEqual(summary["rescued"], 1)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM songs").fetchone()[0], 1)
        videos = dict(self.conn.execute("SELECT video_id, song_id FROM videos"))
        self.assertEqual(videos.get("qc_seasons"), 1)
        self.assertNotIn("idle_cover", videos)
        self.assertNotIn("unis_cheer", videos)
        rejected = dict(self.conn.execute("SELECT video_id, reason FROM rejected_videos"))
        self.assertNotIn("qc_seasons", rejected)
        self.assertEqual(rejected.get("idle_cover"), "title")
        self.assertEqual(rejected.get("unis_cheer"), "title")

    def test_recheck_rejected_retries_unattached_stages_and_skips_non_stage_grouping_rows(self):
        add_channel(self.conn, "UC_aespa", "kpop", "Aespa", "wikidata")
        add_channel(self.conn, "UC_kbs", "kpop", "KBS WORLD TV", "manual")
        self.conn.execute(
            "UPDATE channels SET is_shared = 1, require_confirmed_artist = 1 WHERE channel_id = 'UC_kbs'"
        )
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (1, 'UC_aespa', 'aespa 에스파 ''Supernova'' MV', '2026-01-01')"
        )
        add_video(self.conn, "aespa_sup_mv", "UC_aespa", title="aespa 에스파 'Supernova' MV", song_id=1)
        self.conn.executemany(
            "INSERT INTO rejected_videos (video_id, channel_id, title, checked_at, reason) "
            "VALUES (?, ?, ?, '2026-01-01', ?)",
            [
                ("stage_wait", "UC_kbs", "LEMONADE - aespa 에스파 [Music Bank] | KBS WORLD TV 250912", "title"),
                ("non_stage_grp", "UC_aespa", "aespa 에스파 'Supernova' Dance Video", "grouping"),
            ],
        )
        self.conn.commit()

        fetched_urls = []

        def _fake_fetch(urls, **kwargs):
            fetched_urls.extend(urls)
            return {
                url: {
                    "views": 1_500_000,
                    "duration": 200,
                    "release_date": "2025.09.12",
                    "tags": [],
                    "description": "",
                    "contains_synthetic_media": False,
                }
                for url in urls
            }

        with mock.patch.object(catalog, "batch_fetch_metadata", side_effect=_fake_fetch), \
             mock.patch.object(song_grouping, "call_gemini", side_effect=AssertionError("AI must not run")), \
             redirect_stdout(io.StringIO()):
            first = catalog.recheck_rejected_videos("kpop")

        self.assertEqual(first["candidates"], 1)
        self.assertEqual(first["rescued"], 0)
        self.assertEqual(fetched_urls, [])
        rejected_after_first = dict(self.conn.execute("SELECT video_id, reason FROM rejected_videos"))
        self.assertEqual(rejected_after_first, {"stage_wait": "title", "non_stage_grp": "grouping"})

        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (2, 'UC_aespa', 'aespa 에스파 ''LEMONADE'' MV', '2026-01-01')"
        )
        add_video(self.conn, "aespa_lem_mv", "UC_aespa", title="aespa 에스파 'LEMONADE' MV", song_id=2)
        self.conn.commit()

        fetched_urls.clear()
        with mock.patch.object(catalog, "batch_fetch_metadata", side_effect=_fake_fetch), \
             mock.patch.object(song_grouping, "call_gemini", side_effect=AssertionError("AI must not run")), \
             redirect_stdout(io.StringIO()):
            second = catalog.recheck_rejected_videos("kpop")

        self.assertEqual(second["candidates"], 1)
        self.assertEqual(second["rescued"], 1)
        self.assertEqual(fetched_urls, ["https://www.youtube.com/watch?v=stage_wait"])
        videos = dict(self.conn.execute("SELECT video_id, song_id FROM videos"))
        self.assertEqual(videos.get("stage_wait"), 2)
        self.assertNotIn("non_stage_grp", videos)
        rejected_after_second = dict(self.conn.execute("SELECT video_id, reason FROM rejected_videos"))
        self.assertEqual(rejected_after_second, {"non_stage_grp": "grouping"})

    def test_sync_videos_records_title_metadata_and_grouping_rejection_reasons(self):
        add_channel(self.conn, "UC_bp", "kpop", "BLACKPINK", "wikidata")
        uploads = [
            {"video_id": "keep_mv", "title": "BLACKPINK - 'STAY' M/V", "published_at": "2026-01-01T00:00:00Z"},
            {"video_id": "rej_title", "title": "BLACKPINK - 'STAY' Teaser", "published_at": "2026-01-01T00:00:00Z"},
            {"video_id": "rej_meta", "title": "BLACKPINK - 'STAY' Dance Video", "published_at": "2026-01-01T00:00:00Z"},
            {"video_id": "rej_group", "title": "BLACKPINK - 'Talk' M/V", "published_at": "2026-01-01T00:00:00Z"},
        ]
        details = {
            "keep_mv": {"duration": 220, "tags": [], "description": "", "contains_synthetic_media": False},
            "rej_meta": {"duration": 25, "tags": [], "description": "", "contains_synthetic_media": False},
            "rej_group": {"duration": 220, "tags": [], "description": "", "contains_synthetic_media": False},
        }
        response = '{"groups":[{"existing_id":null,"members":[1]}],"rejected":[2]}'
        with mock.patch.object(catalog, "get_client"), \
             mock.patch.object(catalog, "_prefetch_channel_statuses", return_value={"UC_bp": ("pl", 4)}), \
             mock.patch.object(catalog, "_list_new_uploads", return_value=uploads), \
             mock.patch.object(catalog, "_fetch_video_details", return_value=details), \
             mock.patch.object(song_grouping, "call_gemini", return_value=response), \
             redirect_stdout(io.StringIO()):
            catalog.sync_videos(channel_ids=["UC_bp"], use_ai=True)

        reasons = dict(self.conn.execute("SELECT video_id, reason FROM rejected_videos"))
        self.assertEqual(
            reasons,
            {"rej_title": "title", "rej_meta": "metadata", "rej_group": "grouping"},
        )

    def test_cli_wires_sync_art_tracks_and_recheck_rejected_subcommands(self):
        from registry import art_tracks

        with mock.patch("sys.argv", [
            "run.py", "sync-art-tracks", "--genre", "kpop", "--channel", "UC_a", "--channel", "UC_b",
        ]), \
             mock.patch.object(run.config, "load_env"), \
             mock.patch.object(run.config, "configure_console"), \
             mock.patch.object(
                 art_tracks, "sync_art_tracks",
                 return_value={"channels_checked": 2, "discovered": 5, "added": 1, "unmatched": 4, "rejected": 0},
             ) as sync_fn, \
             redirect_stdout(io.StringIO()) as out:
            run.main()

        sync_fn.assert_called_once_with("kpop", channel_ids=["UC_a", "UC_b"], use_ai=False)
        self.assertIn("4 unmatched", out.getvalue())
        self.assertIn(run._PUSH_REMINDER, out.getvalue())

        with mock.patch("sys.argv", [
            "run.py", "recheck-rejected", "--genre", "kpop", "--channel", "UC_a", "--dry-run",
        ]), \
             mock.patch.object(run.config, "load_env"), \
             mock.patch.object(run.config, "configure_console"), \
             mock.patch.object(
                 catalog, "recheck_rejected_videos",
                 return_value={
                     "channels_checked": 1, "rows_checked": 3, "candidates": 2, "rescued": 1, "created": 0,
                     "by_reason": {"grouping": {"attach": 1, "no_match": 1}},
                     "by_channel": {"KBS Kpop": {"attach": 1, "no_match": 1}},
                     "attached": [{
                         "video_id": "kbs_stage", "song_id": 7, "channel": "KBS Kpop",
                         "title": "HWASA - Good Goodbye [Music Bank]", "views": 10, "reason": "grouping",
                     }],
                     "created_songs": [],
                 },
             ) as recheck_fn, \
             redirect_stdout(io.StringIO()) as out2:
            run.main()

        recheck_fn.assert_called_once_with("kpop", channel_ids=["UC_a"], dry_run=True, create_songs=False)
        self.assertIn("would attach kbs_stage to song 7 (KBS Kpop)", out2.getvalue())
        self.assertIn("rejected for grouping: attach 1, no_match 1", out2.getvalue())
        self.assertNotIn(run._PUSH_REMINDER, out2.getvalue())

        with mock.patch("sys.argv", ["run.py", "recheck-rejected", "--create-songs"]), \
             mock.patch.object(run.config, "load_env"), \
             mock.patch.object(run.config, "configure_console"), \
             mock.patch.object(
                 catalog, "recheck_rejected_videos",
                 return_value={
                     "channels_checked": 1, "rows_checked": 1, "candidates": 1, "rescued": 0, "created": 1,
                     "by_reason": {"metadata": {"create": 1}},
                     "by_channel": {"AKMU": {"create": 1}},
                     "attached": [],
                     "created_songs": [{
                         "video_id": "akmu_guest", "song_id": 9, "channel": "AKMU",
                         "title": "AKMU - 'The Guest' M/V", "views": 2990011, "reason": "metadata",
                     }],
                 },
             ) as create_fn, \
             redirect_stdout(io.StringIO()) as out3:
            run.main()

        create_fn.assert_called_once_with("kpop", channel_ids=None, dry_run=False, create_songs=True)
        self.assertIn("1 new song(s) created", out3.getvalue())
        self.assertIn("created song 9 from akmu_guest (AKMU, 2,990,011 views)", out3.getvalue())
        self.assertIn(run._PUSH_REMINDER, out3.getvalue())


if __name__ == "__main__":
    unittest.main()
