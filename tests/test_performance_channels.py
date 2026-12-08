"""
Offline unit tests for official Korean performance and broadcast channels:
channel config, single-song full-group filtering, View Sources bucketing,
deterministic cross-channel grouping, quota-safe InnerTube playlist discovery,
cross-channel DB deduplication, and ranked-chart description honesty.
"""

import io
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import requests

from .context import add_channel, add_snapshot, add_video, make_db

import charts
from registry import catalog, db, discovery, snapshot, song_grouping
from render import studio_audio
from shared import api_budget, mv_filter, shutdown, youtube_upload


EXPECTED_KOREAN_PERFORMANCE_CHANNELS = {
    "UCEIi7zFR_wE23jFncVtd6-A": "STUDIO CHOOM [스튜디오 춤]",
    "UCqq-ovGE01ErlXakPihhKDA": "1theK Originals",
    "UCtCiO5t2voB14CmZKTkIzPQ": "dingo music",
    "UCB9e3pof1o83aa0kkaoeJGA": "it's Live",
    "UCbD8EppRX3ZwJSou-TVo90A": "Mnet K-POP",
    "UCS_hnpJLQTvBkqALgapi_4g": "SBS KPOP",
    "UCe52oeb7Xv_KaJsEzcKXJJg": "MBCkpop",
    "UCeLPm9yH_a_QH8n6445G-Ow": "KBS Kpop",
    "UCTQVIXvcHrR9jYoJ6qaBAow": "M2",
}


class _FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


class _FakeSession:
    def __init__(self, handler):
        self._handler = handler

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def post(self, url, json=None, headers=None, timeout=None):
        return self._handler(json or {})


def _lockup_item(video_id: str, title: str, duration_text: str | None = "3:30") -> dict:
    overlays = []
    if duration_text is not None:
        overlays.append({
            "thumbnailBottomOverlayViewModel": {
                "badges": [{"thumbnailBadgeViewModel": {"text": duration_text}}],
            }
        })
    return {
        "lockupViewModel": {
            "contentId": video_id,
            "contentImage": {"thumbnailViewModel": {"overlays": overlays}},
            "metadata": {
                "lockupMetadataViewModel": {
                    "title": {"content": title},
                }
            },
        }
    }


def _continuation_item(token: str) -> dict:
    return {
        "continuationItemRenderer": {
            "continuationEndpoint": {
                "continuationCommand": {"token": token},
            }
        }
    }


class KoreanPerformanceChannelConfigTest(unittest.TestCase):
    def test_all_nine_channels_are_configured_with_confirmed_artist_gate_and_not_excluded(self):
        excluded = discovery._excluded_channel_ids("kpop")
        for cid in EXPECTED_KOREAN_PERFORMANCE_CHANNELS:
            with self.subTest(not_excluded=cid):
                self.assertNotIn(cid, excluded)

        conn = make_db(keep_open=True)
        self.addCleanup(conn.really_close)
        with mock.patch.object(db, "get_connection", return_value=conn), \
             mock.patch.object(discovery.wikidata, "discover_channels", return_value=[]):
            discovery.sync_channels(["kpop"])

        rows = {
            r["channel_id"]: (
                r["display_name"],
                r["is_shared"],
                r["require_confirmed_artist"],
                r["open_distributor"],
            )
            for r in conn.execute(
                "SELECT channel_id, display_name, is_shared, require_confirmed_artist, open_distributor "
                "FROM channels WHERE genre = 'kpop'"
            )
        }
        attach_only = discovery.attach_only_channel_ids("kpop")
        for cid, name in EXPECTED_KOREAN_PERFORMANCE_CHANNELS.items():
            with self.subTest(channel=name, cid=cid):
                self.assertEqual(rows.get(cid), (name, 1, 1, 0))
                self.assertIn(cid, attach_only)


class KoreanPerformanceFilterAndBucketTest(unittest.TestCase):
    def test_admitted_perf_bucket_titles_keep_studio_audio_and_attach_only(self):
        perf_titles = (
            "[BE ORIGINAL] Stray Kids '神메뉴(God's Menu)' (4K)",
            "ENHYPEN(엔하이픈) 'I Want You' (4K) | STUDIO CHOOM ORIGINAL",
            "(Full Focused) ITZY(있지) 'WANNABE' 4K | [BE ORIGINAL]",
            "AMPERS&ONE(앰퍼샌드원) 'King's Way' (4K) | MOVE TO PERFORMANCE",
            "TXT(투모로우바이투게더) 'Angel Bite' (4K) | BE BASIC",
            "VIVIZ(비비지) - MANIAC | 매니악 | 수트댄스 | Suit Dance | Performance | 4K",
            "뉴진스(NewJeans) _ OMG | 1theKILLPO | 원더킬포 | 킬포인트 | 퍼포먼스 | Performance | 4K | 민지 하니 다니엘 해린 혜인",
            "MINHO 'Out Of My Hands'｜On the Spot",
            "HyunA _ I’m Not Cool | 현아 | 스페셜클립 | 퍼포먼스 | Special Clip | Performance | P NATION",
            "KIIRAS - OVER U | Dance Society | Performance | 4K",
            "[릴레이댄스] Stray Kids(스트레이 키즈) - 神메뉴(God's Menu) (4K)",
            "[릴레이댄스] TWICE (트와이스) - Alcohol-Free (4K)",
            "[Performance37] TXT(투모로우바이투게더) '내일에서 기다릴게 (I'll See You There Tomorrow)' (4K)",
            "xikers(싸이커스) - BREATHE | MOVE REC. | PERFORMANCE VIDEOㅣ딩고뮤직ㅣDingo Music",
        )
        for title in perf_titles:
            with self.subTest(perf_title=title):
                self.assertFalse(mv_filter.is_explicitly_blocked_title(title, attach_only=True))
                self.assertFalse(mv_filter.is_blocked_title(title, attach_only=True))
                self.assertTrue(mv_filter.is_valid_mv(title, 200, attach_only=True))
                kind = mv_filter.video_kind(title, attach_only=True)
                self.assertIn(mv_filter.view_source_bucket(title, video_kind=kind), ("PERF", "DANCE"))
                self.assertFalse(mv_filter.needs_studio_audio(title, video_kind=kind, attach_only=True))
                self.assertTrue(mv_filter.is_attach_only_stage(title, attach_only=True))

    def test_admitted_live_bucket_titles_classify_and_set_audio_fidelity(self):
        live_studio_mic = (
            "[4K] BABYMONSTER - “SHEESH” Band LIVE Concert [it's Live] K-POP live music show",
            "[4K] KISS OF LIFE “Greedy” Band LIVE [it's Live] K-POP live music show",
            "NMIXX – Funky Glitter Christmas | dingo live | Dingo Music",
            "Yoon Jong Shin - Like it | SERO LIVE | Dingo Music",
            "도경수 (D.O.) – DarlingㅣO’CLOCK (오클락) | 딩고뮤직ㅣdingo Music",
            "IU(아이유) 'Blueming(블루밍)' 라이브🎤🎤(밴드ver.) | 가사 | 스페셜클립 | Special Clip | LYRICS [4K]",
            "진영(GOT7) _ DIVE | 스페셜클립 | Special Clip | JIN YOUNG | 갓세븐 | 라이브 | Live | 가사 | Lyric | 4K",
            "[LIVE] 유아(YooA) - Rooftop | dancEAR | 댄스이어 | 라이브 퍼포먼스 | Live Performance | 4K | 오마이걸 | OH MY GIRL",
            "권진아 - Love & Hate | [TEXTED] Kwon Jin-Ah | 가사 (Lyrics) | 딩고뮤직 | Dingo Music",
        )
        for title in live_studio_mic:
            with self.subTest(studio_live=title):
                self.assertFalse(mv_filter.is_explicitly_blocked_title(title, attach_only=True))
                self.assertFalse(mv_filter.is_blocked_title(title, attach_only=True))
                self.assertTrue(mv_filter.is_valid_mv(title, 220, attach_only=True))
                kind = mv_filter.video_kind(title, attach_only=True)
                self.assertEqual(mv_filter.view_source_bucket(title, video_kind=kind), "LIVE")
                self.assertFalse(mv_filter.needs_studio_audio(title, video_kind=kind, attach_only=True))
                self.assertTrue(mv_filter.is_attach_only_stage(title, attach_only=True))

        live_broadcast = (
            "[BTS - Boy With Luv] Comeback Special Stage | M COUNTDOWN 190418 EP.615",
            "[2016 MAMA] BTS - FIRE",
            "[#2024MAMA] G-DRAGON - HOME SWEET HOME (feat. Taeyang, Daesung) | Mnet 241123",
            'Produce101(프로듀스101) - "PICK ME" M COUNTDOWN 151217 EP.453',
            "BLACKPINK(블랙핑크) - Pink Venom @인기가요 inkigayo 20220828",
            "I Want You - ENHYPEN (엔하이픈) | SBS 261206 방송",
            "[단독샷캠4K] 블랙핑크 'Pink Venom' 단독샷 별도녹화│BLACKPINK ONE TAKE STAGE @SBS Inkigayo 220828",
            "[ONE TAKE CAM 4K] MEOVV 'GO HARD' One Take Separate Recording│MEOVV ONE TAKE STAGE│",
            "Girls' Generation - Lion Heart @ popular song Inkigayo 20150906",
            "ENHYPEN (엔하이픈) - I Want You | Show! MusicCore | MBC261205방송",
            "[Comeback Stage] BLACKPINK - DDU-DU DDU-DU , 블랙핑크 - 뚜두뚜두 Show Music core 20180616",
            "(ENGsub) BTS - DOPE [Show! Music Core] 20150704",
            "For Youth - 방탄소년단 (BTS) [뮤직뱅크/Music Bank] | KBS 220617 방송",
            "ROSÉ (로제) - number one girl [더 시즌즈-이영지의 레인보우] | KBS 241129 방송",
            "[뮤뱅 원테이크 4K] 뉴진스(NewJeans) 'Attention' 4K Bonus Ver. @뮤직뱅크(Music Bank) 220805",
            "[K-Choreo 8K] ENHYPEN Focus 'I Want You' (ENHYPEN Choreography) @MusicBank 12/04/26",
            "[최초공개] LE SSERAFIM(르세라핌) - ANTIFRAGILE (4K) | LE SSERAFIM COMEBACKSHOW | Mnet 221017 방송",
        )
        for title in live_broadcast:
            with self.subTest(broadcast=title):
                self.assertFalse(mv_filter.is_explicitly_blocked_title(title, attach_only=True))
                self.assertFalse(mv_filter.is_blocked_title(title, attach_only=True))
                self.assertTrue(mv_filter.is_valid_mv(title, 220, attach_only=True))
                kind = mv_filter.video_kind(title, attach_only=True)
                self.assertEqual(mv_filter.view_source_bucket(title, video_kind=kind), "LIVE")
                self.assertTrue(mv_filter.is_attach_only_stage(title, attach_only=True))

    def test_fancams_medleys_behinds_interviews_covers_shorts_and_mr_removed_are_blocked(self):
        blocked = (
            # Individual member fancams and series cams
            "[UNFILTERED CAM] ENHYPEN SUNOO(선우) 'I Want You' 4K | STUDIO CHOOM ORIGINAL",
            "[EyeContact Ver.] 에스파 (aespa) _ Drama | 1theKILLPO | 원더킬포 | 아이컨택 | Facecam | 4K",
            "[안방1열 풀캠4K] 아일릿 '체포하겠어' (ILLIT 'You’re Under Arrest' FullCam) @SBS Inkigayo 261206",
            "[안방1열 직캠4K] 블랙핑크 'How You Like That' (BLACKPINK Full Cam)│@SBS Inkigayo_2020.7.12",
            "[앵콜캠4K] 아일릿 '체포하겠어' (ILLIT 'You’re Under Arrest' Encore Fancam) @SBS Inkigayo 261206",
            "[얼빡직캠 4K] 아일릿 민주 '체포하겠어' (ILLIT MINJU Facecam) @뮤직뱅크(Music Bank) 261204",
            "[K-Fancam] ENHYPEN JAY Fancam 'I Want You' @Music Bank 261204",
            "[#최애직캠] ENHYPEN SUNGHOON (엔하이픈 성훈) – I Want You | 쇼! 음악중심 | MBC261205",
            "[#음중직캠] ENHYPEN NI-KI (엔하이픈 니키) – I Want You FanCam | 쇼! 음악중심 | MBC261205",
            "[입덕직캠] 방탄소년단 뷔 직캠 4K ‘작은 것들을 위한 시 (Boy With Luv)’ (BTS V FanCam) | @MCOUNTDOWN_2019.4.25",
            "[MPD직캠] 방탄소년단 지민 직캠 4K 'FAKE LOVE' (BTS JI MIN FanCam) | @MCOUNTDOWN_2018.5.31",
            "[페이스캠4K] 에스파 윈터 'Whiplash' (aespa WINTER FaceCam) @SBS Inkigayo",
            "[세로] 효린X성시경 - 친구라도 될 걸 그랬어 (시경 CAM) [더 시즌즈-성시경의 고막남친] | KBS 261204 방송",
            # Multi-song medleys and compilations
            "아이유(IU)의 킬링보이스를 라이브로! - 하루 끝, 너의 의미, Blueming ㅣ 딩고뮤직",
            "TOMORROW X TOGETHER's Killing Voice Live!- Angel Or Devil, 0X1=LOVESONG (I Know I Love You)",
            "[4K] MAMAMOO's KILLING VOICE with perfect HARMONY/Egoistic, HIP | Dingo Music",
            "100-Second Listen: Apink, Wheein, Hui | Christmas Recipe",
            "[LIVE] TWS 영재&경민 - 투어스 메들리 (내가 태양이라면 / 너의 이름) | 우쥬레코드 투어스 편",
            "[LIVE] TWS 라이브 모아 듣기 | 우쥬레코드 투어스 편",
            "[#2024MAMA] G-DRAGON - Untitled (2014)+POWER+HOME SWEET HOME+BANG BANG BANG",
            "[#2026MAMA] IVE | ALL MOMENTS",
            "INTRO. + I Want You (in Midnight Love Song) - ENHYPEN (엔하이픈) | [엔하이픈 특집 쇼] MBC 261206 방송",
            "&TEAM - Love Jang + Night to howl!|Spatial Audio🎧Live|SoundBOMB360˚[SUB]",
            # Covers and singing-competition cover shows
            "[MIX & MAX] 'Break My Heart Myself' covered by ITZY YEJI & RYUJIN (예지 & 류진) (4K)",
            "[Artist Of The Month] 'River' covered by ITZY YEJI(예지) | March 2021 (4K)",
            "'Sweet but psycho' by SIN B(GFRIEND) X MINA MYOUNG l [COVERS]",
            "펜타곤(PENTAGON) 'Lovesick Boys' 블랙핑크(BLACKPINK) ‘Lovesick Girls’ 커버(콘서트 상사병..) [it's KPOP LIVE 잇츠라이브]",
            "BTS - Perfect Man (Original by, SHINHWA)",
            "[#복가스테이지풀캠] #강승윤의 오프닝 무대 🎵Welcome to the Show🎵 | 현장 직캠 | MBC261206방송 #복면가왕",
            "에일리 - I will always love you [불후의 명곡2].20140412",
            # Reaction, behind, interview, teaser, variety
            "(Behind) RESCENE(리센느) 'With' | STUDIO CHOOM ORIGINAL (ENG/JPN)",
            "(Teaser) ENHYPEN(엔하이픈) 'I Want You' (4K) | STUDIO CHOOM ORIGINAL",
            "[#2026MAMA] REACTION CAM ♬ WOODZ - Come into my world!",
            "(ENG)[MusicBank Interview Cam] 엔하이픈&아일릿 (ENHYPEN & ILLIT Interview) l @MusicBank KBS 261204",
            "블랙핑크의 텐션 넘치는 감옥 탈출 | BLACKPINK_Lovesick Girls | 인터뷰감옥 | Prison Interview",
            "세븐틴(SEVENTEEN) - Left & Right | MAFIA DANCE | Dingo Music",
            # Shorts
            "IVE 'I AM' | STUDIO CHOOM ORIGINAL #shorts",
            # MR Removed
            "IVE 'I AM' MR Removed | 1theK Originals",
            "BLACKPINK 'How You Like That' MR제거 | Performance",
            "김호중 신곡 라이브 최초 공개! | 빛이 나는 사람 | MR은 거들뿐 | Vocals Only Live | LYRICS | LIVE | 4K",
        )
        for title in blocked:
            with self.subTest(blocked=title):
                self.assertTrue(mv_filter.is_blocked_title(title, attach_only=True))
                self.assertFalse(mv_filter.is_valid_mv(title, 210, attach_only=True))

        # Short-duration clips fail is_valid_mv even with an admitted performance title.
        self.assertFalse(
            mv_filter.is_valid_mv("ENHYPEN(엔하이픈) 'I Want You' (4K) | STUDIO CHOOM ORIGINAL", 45, attach_only=True)
        )

    def test_third_party_series_bracketed_and_unbracketed_forms_agree_on_bucket_and_grouping(self):
        pairs = (
            (
                "권진아 - Love & Hate | [TEXTED] Kwon Jin-Ah | 가사 (Lyrics) | 딩고뮤직 | Dingo Music",
                "권진아 - Love & Hate | TEXTED | 가사 (Lyrics) | 딩고뮤직 | Dingo Music",
                "LIVE",
                False,
            ),
            (
                "[BE ORIGINAL] Stray Kids '神메뉴(God's Menu)' (4K)",
                "Stray Kids '神메뉴(God's Menu)' (4K) | BE ORIGINAL",
                "PERF",
                False,
            ),
            (
                "TXT(투모로우바이투게더) 'Angel Bite' (4K) | BE BASIC",
                "TXT(투모로우바이투게더) 'Angel Bite' (4K) | [BE BASIC]",
                "PERF",
                False,
            ),
            (
                "MINHO 'Out Of My Hands'｜On the Spot",
                "MINHO 'Out Of My Hands' | [On the Spot]",
                "PERF",
                False,
            ),
            (
                "도경수 (D.O.) – DarlingㅣO’CLOCK (오클락) | 딩고뮤직ㅣdingo Music",
                "도경수 (D.O.) – Darling | [O’CLOCK] | 딩고뮤직",
                "LIVE",
                False,
            ),
            (
                "[4K] BABYMONSTER - “SHEESH” Band LIVE [it's Live]",
                "BABYMONSTER - “SHEESH” | it's Live",
                "LIVE",
                False,
            ),
        )
        for form_a, form_b, expected_bucket, expected_needs_audio in pairs:
            for title in (form_a, form_b):
                with self.subTest(title=title):
                    self.assertFalse(mv_filter.is_blocked_title(title, attach_only=True))
                    self.assertTrue(mv_filter.is_valid_mv(title, 210, attach_only=True))
                    kind = mv_filter.video_kind(title, attach_only=True)
                    self.assertEqual(mv_filter.view_source_bucket(title, video_kind=kind), expected_bucket)
                    self.assertEqual(
                        mv_filter.needs_studio_audio(title, video_kind=kind, attach_only=True),
                        expected_needs_audio,
                    )
                    self.assertTrue(mv_filter.is_attach_only_stage(title, attach_only=True))

        for title in (
            "권진아 - Love & Hate | [TEXTED] Kwon Jin-Ah | 가사 (Lyrics) | 딩고뮤직 | Dingo Music",
            "권진아 - Love & Hate | TEXTED | 가사 (Lyrics) | 딩고뮤직 | Dingo Music",
        ):
            with self.subTest(texted_core=title):
                core, is_ev, _, _ = song_grouping.event_song_core(title, artist_names=["권진아", "Kwon Jin-Ah"])
                self.assertEqual(core, "love hate")
                self.assertTrue(is_ev)

    def test_song_first_broadcast_titles_ending_in_exclamation_or_question_admitted_as_live(self):
        admitted = (
            "HAH! - Keyveatz | SBS 261206 방송",
            "Drop That! - CLOSE YOUR EYES | SBS 261011 방송",
            "What is Love? - TWICE (트와이스) [뮤직뱅크/Music Bank] | KBS 180413 방송",
            "Drop That! - CLOSE YOUR EYES | Show! MusicCore | MBC261011방송",
            "Drop That! - CLOSE YOUR EYES | Mnet 261011 방송",
            "What is Love? - TWICE | M COUNTDOWN 180412",
        )
        for title in admitted:
            with self.subTest(title=title):
                self.assertFalse(mv_filter.is_explicitly_blocked_title(title, attach_only=True))
                self.assertFalse(mv_filter.is_blocked_title(title, attach_only=True))
                self.assertTrue(mv_filter.is_valid_mv(title, 210, attach_only=True))
                kind = mv_filter.video_kind(title, attach_only=True)
                self.assertEqual(mv_filter.view_source_bucket(title, video_kind=kind), "LIVE")

        self.assertTrue(mv_filter.is_blocked_title("Thank you Seoul! - BTS @ Tokyo Dome", attach_only=True))

    def test_regular_channels_keep_existing_verdicts_and_buckets(self):
        existing_cases = (
            (
                "SEVENTEEN (세븐틴) '_WORLD' Official MV (Eye Contact Ver.)",
                "HYBE LABELS", "mv", "MV", False,
            ),
            (
                "TXT (투모로우바이투게더) '하굣길 (Way Home)' Official MV (Eye Contact ver.)",
                "HYBE LABELS", "mv", "MV", False,
            ),
            (
                "BTS (방탄소년단) '작은 것들을 위한 시 (Boy With Luv)' Dance Practice (Eye contact ver.)",
                "BANGTANTV", "dance_practice", "DANCE", False,
            ),
            (
                "[Eye Contact Cam] SUPER JUNIOR-D&E 'B.A.D' @SUPER JUNIOR-D&E THE STAGE",
                "Super Junior", "stage", "LIVE", False,
            ),
            (
                "LUN8 루네이트 - 'Voyager' FACE CAM Ver. DANCE PRACTICE",
                "Lun8", "dance_practice", "DANCE", False,
            ),
            (
                "에이머스 AIMERS '집착' Dance Practice | KBS 불후의명곡 - 아티스트 골든걸스 편",
                "Aimers", "dance_practice", "DANCE", False,
            ),
            (
                "xikers(싸이커스) - '멍청이 (twit)' Dance practice (KBS 불후의 명곡 Ver.)",
                "Xikers", "dance_practice", "DANCE", False,
            ),
            (
                'GOT7 "A" Stage @ SBS Inkigayo 2014.07.06',
                "JYP Entertainment", "stage", "LIVE", False,
            ),
            (
                "하현상 (Ha Hyun Sang) - 시간과 흔적 (Time and Trace) M/V (BAND LIVE Ver.)",
                "Ha Hyeon-sang", "mv", "MV", False,
            ),
            (
                "복면가왕 김장훈(꽃미남뱀파이어ㅎ) 지금은 알수없어 (audio+사진들)",
                "Kim Jang-hoon", "audio", "AUDIO", False,
            ),
        )
        for title, channel_name, expected_kind, expected_bucket, expected_attach in existing_cases:
            with self.subTest(existing=title):
                self.assertFalse(mv_filter.is_explicitly_blocked_title(title, channel_name=channel_name))
                self.assertFalse(mv_filter.is_blocked_title(title, channel_name=channel_name))
                self.assertTrue(mv_filter.is_valid_mv(title, 210, channel_name=channel_name))
                self.assertEqual(mv_filter.video_kind(title), expected_kind)
                self.assertEqual(mv_filter.view_source_bucket(title), expected_bucket)
                self.assertEqual(mv_filter.is_attach_only_stage(title), expected_attach)

        # Broadcast-channel series labels do not admit titles on non-configured channels.
        for title in (
            "[BE ORIGINAL] Stray Kids '神메뉴(God's Menu)' (4K)",
            "[세로라이브] 예린 (YERIN), BünyTune (버니튠) '별 너머의 너에게'",
            "I Want You - ENHYPEN (엔하이픈) | SBS 261206 방송",
        ):
            with self.subTest(regular_channel_no_admit=title):
                self.assertTrue(mv_filter.is_blocked_title(title))
                self.assertFalse(mv_filter.is_valid_mv(title, 210))

    def test_behind_chat_letter_vlog_and_bare_live_block_before_series_admit(self):
        blocked_everywhere = (
            ('[Special Clip] "Suzy\'s letter to say A" from miss A 1000 Days LIVE Chat Event', 238),
            ("[Behind] 권은비(KWON EUNBI) ‘The Flash' Suit Dance", 165),
            ("[ohhoho😎] 반전 매력 가득한 'BLUE' 활동💙 수트댄스🕺 & NOW. 일기📻  l 원호 WONHO", 563),
            ("(Behind) VIVIZ(비비지) - MANIAC | 수트댄스 | Suit Dance | Performance | 4K", 200),
            ("[Special Clip] miss A 1000 Days LIVE Chat Event", 238),
            ("[Special Clip] ENHYPEN Live Reaction to 'I Want You' | Live", 240),
            ("[Special Clip] WONHO Vlog Live in Seoul", 300),
            ("[Special Clip] Artist Video Letter to Fans | Live", 220),
            ("[2026 MAMA AWARDS BEHIND] Dec 4 (Fri) 8 PM Mnet Broadcast", 180),
        )
        for title, duration in blocked_everywhere:
            for attach_only in (False, True):
                with self.subTest(non_song=title, attach_only=attach_only):
                    self.assertTrue(mv_filter.is_blocked_title(title, attach_only=attach_only))
                    self.assertFalse(mv_filter.is_valid_mv(title, duration, attach_only=attach_only))

        # On configured performance/broadcast channels, bracketed Behind blocks before any series or Performance admit.
        blocked_on_perf_channels = (
            ("[Behind] VIVIZ(비비지) - MANIAC | 수트댄스 | Suit Dance | Performance | 4K", 200),
            ("[Suit Dance Behind] VIVIZ(비비지) - MANIAC | Suit Dance | Performance | 4K", 200),
        )
        for title, duration in blocked_on_perf_channels:
            with self.subTest(perf_channel_behind=title):
                self.assertTrue(mv_filter.is_blocked_title(title, attach_only=True))
                self.assertFalse(mv_filter.is_valid_mv(title, duration, attach_only=True))

        # Real song titles containing "Letter" / "편지" on dingo live still pass on configured channels.
        song_with_letter = "박종민 (Park JongMin) – 또 기다리는 편지 (Another Waiting Letter) | dingo Live | 딩고뮤직 | Dingo Music"
        self.assertTrue(mv_filter.is_valid_mv(song_with_letter, 168, attach_only=True))
        self.assertEqual(
            mv_filter.view_source_bucket(
                song_with_letter,
                video_kind=mv_filter.video_kind(song_with_letter, attach_only=True),
            ),
            "LIVE",
        )


class KoreanPerformanceGroupingTest(unittest.TestCase):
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

    def test_performance_and_broadcast_uploads_group_to_existing_songs_and_reject_unmatched_covers(self):
        artists = (
            ("UC_skz", "Stray Kids", ("Stray Kids", "스트레이 키즈")),
            ("UC_enhypen", "ENHYPEN", ("ENHYPEN", "엔하이픈")),
            ("UC_viviz", "VIVIZ", ("VIVIZ", "비비지")),
            ("UC_nj", "NewJeans", ("NewJeans", "뉴진스")),
            ("UC_bm", "BABYMONSTER", ("BABYMONSTER", "베이비몬스터")),
            ("UC_nmixx", "NMIXX", ("NMIXX", "엔믹스")),
            ("UC_bts", "BTS", ("BTS", "방탄소년단")),
            ("UC_bp", "BLACKPINK", ("BLACKPINK", "블랙핑크")),
            ("UC_rose", "ROSÉ", ("ROSÉ", "로제")),
            ("UC_lsf", "LE SSERAFIM", ("LE SSERAFIM", "르세라핌")),
        )
        for cid, name, _ in artists:
            add_channel(self.conn, cid, "kpop", name)
        add_channel(self.conn, "UC_perf", "kpop", "Broadcast Hub", "manual")
        self.conn.execute(
            "UPDATE channels SET is_shared = 1, require_confirmed_artist = 1 WHERE channel_id = 'UC_perf'"
        )

        self._seed_song("UC_skz", 1, "mv_gm", "Stray Kids '神메뉴(God's Menu)' M/V")
        self._seed_song("UC_enhypen", 2, "mv_iwy", "ENHYPEN (엔하이픈) 'I Want You' Official MV")
        self._seed_song("UC_viviz", 3, "mv_maniac", "VIVIZ (비비지) - 'MANIAC' MV")
        self._seed_song("UC_nj", 4, "mv_omg", "NewJeans (뉴진스) 'OMG' Official MV")
        self._seed_song("UC_bm", 5, "mv_sheesh", "BABYMONSTER - 'SHEESH' M/V")
        self._seed_song("UC_nmixx", 6, "mv_fgc", "NMIXX 'Funky Glitter Christmas' M/V")
        self._seed_song("UC_bts", 7, "mv_bwl", "BTS (방탄소년단) '작은 것들을 위한 시 (Boy With Luv) (feat. Halsey)' Official MV")
        self._seed_song("UC_bts", 8, "mv_fire", "BTS (방탄소년단) '불타오르네 (FIRE)' Official MV")
        self._seed_song("UC_bts", 9, "mv_fy", "BTS (방탄소년단) 'For Youth' Official MV")
        self._seed_song("UC_bp", 10, "mv_pv", "BLACKPINK - 'Pink Venom' M/V")
        self._seed_song("UC_bp", 11, "mv_d4", "BLACKPINK - '뚜두뚜두 (DDU-DU DDU-DU)' M/V")
        self._seed_song("UC_rose", 12, "mv_nog", "ROSÉ - number one girl (official music video)")
        self._seed_song("UC_lsf", 13, "mv_anti", "LE SSERAFIM (르세라핌) 'ANTIFRAGILE' OFFICIAL M/V")
        self.conn.commit()

        patterns = song_grouping.ArtistPatterns(
            [(name, song_grouping.artist_pattern(name, terms)) for _, name, terms in artists],
            aliases={name for _, name, _ in artists},
            match_terms={name: terms for _, name, terms in artists},
        )
        shared_idx = song_grouping.build_artist_index(patterns)
        artist_homes = {name: [cid] for cid, name, _ in artists}

        existing = []
        for cid, _, _ in artists:
            existing.extend(catalog._existing_videos(self.conn, cid))

        new_videos = [
            {"video_id": "sc_gm", "title": "[BE ORIGINAL] Stray Kids '神메뉴(God's Menu)' (4K)"},
            {"video_id": "m2_gm", "title": "[릴레이댄스] Stray Kids(스트레이 키즈) - 神메뉴(God's Menu) (4K)"},
            {"video_id": "sc_iwy", "title": "ENHYPEN(엔하이픈) 'I Want You' (4K) | STUDIO CHOOM ORIGINAL"},
            {"video_id": "sbs_iwy", "title": "I Want You - ENHYPEN (엔하이픈) | SBS 261206 방송"},
            {"video_id": "mbc_iwy", "title": "ENHYPEN (엔하이픈) - I Want You | Show! MusicCore | MBC261205방송"},
            {"video_id": "suit_maniac", "title": "VIVIZ(비비지) - MANIAC | 매니악 | 수트댄스 | Suit Dance | Performance | 4K"},
            {"video_id": "killpo_omg", "title": "뉴진스(NewJeans) _ OMG | 1theKILLPO | 원더킬포 | 퍼포먼스 | Performance | 4K | 민지 하니"},
            {"video_id": "its_sheesh", "title": "[4K] BABYMONSTER - “SHEESH” Band LIVE Concert [it's Live] K-POP live music show"},
            {"video_id": "dingo_fgc", "title": "NMIXX – Funky Glitter Christmas | dingo live | Dingo Music"},
            {"video_id": "mcd_bwl", "title": "[BTS - Boy With Luv] Comeback Special Stage | M COUNTDOWN 190418 EP.615"},
            {"video_id": "mama_fire", "title": "[2016 MAMA] BTS - FIRE"},
            {"video_id": "kbs_fy", "title": "For Youth - 방탄소년단 (BTS) [뮤직뱅크/Music Bank] | KBS 220617 방송"},
            {"video_id": "sbs_pv", "title": "BLACKPINK(블랙핑크) - Pink Venom @인기가요 inkigayo 20220828"},
            {"video_id": "sbs_pv_1t", "title": "[단독샷캠4K] 블랙핑크 'Pink Venom' 단독샷 별도녹화│BLACKPINK ONE TAKE STAGE @SBS Inkigayo 220828"},
            {"video_id": "mbc_d4", "title": "[Comeback Stage] BLACKPINK - DDU-DU DDU-DU , 블랙핑크 - 뚜두뚜두 Show Music core 20180616"},
            {"video_id": "kbs_nog", "title": "ROSÉ (로제) - number one girl [더 시즌즈-이영지의 레인보우] | KBS 241129 방송"},
            {"video_id": "m2_anti", "title": "[최초공개] LE SSERAFIM(르세라핌) - ANTIFRAGILE (4K) | LE SSERAFIM COMEBACKSHOW | Mnet 221017 방송"},
            # Unmarked covers on broadcast shows must NOT mint new songs.
            {"video_id": "cover_fancy", "title": "FANCY - Stray Kids(스트레이 키즈) [뮤직뱅크 Music Bank] 20190628"},
            {"video_id": "cover_demons", "title": "ENHYPEN(엔하이픈) - Demons [더 시즌즈-박보검의 칸타빌레] | KBS 250606 방송"},
        ]
        rejected = set()
        song_map = song_grouping.group_channel_videos(
            self.conn, "UC_perf", existing, new_videos,
            artist_patterns=shared_idx, artist_home_channels=artist_homes,
            rejected_out=rejected, use_ai=False, attach_only=True,
        )

        expected = {
            "sc_gm": 1,
            "m2_gm": 1,
            "sc_iwy": 2,
            "sbs_iwy": 2,
            "mbc_iwy": 2,
            "suit_maniac": 3,
            "killpo_omg": 4,
            "its_sheesh": 5,
            "dingo_fgc": 6,
            "mcd_bwl": 7,
            "mama_fire": 8,
            "kbs_fy": 9,
            "sbs_pv": 10,
            "sbs_pv_1t": 10,
            "mbc_d4": 11,
            "kbs_nog": 12,
            "m2_anti": 13,
        }
        self.assertEqual(song_map, expected)
        self.assertEqual(rejected, {"cover_fancy", "cover_demons"})
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM songs").fetchone()[0], 13)

    def test_attach_only_channel_never_calls_gemini_even_when_use_ai_and_available(self):
        add_channel(self.conn, "UC_enhypen", "kpop", "ENHYPEN")
        add_channel(self.conn, "UC_perf", "kpop", "SBS KPOP", "manual")
        self.conn.execute(
            "UPDATE channels SET is_shared = 1, require_confirmed_artist = 1 WHERE channel_id = 'UC_perf'"
        )
        self._seed_song("UC_enhypen", 1, "mv_iwy", "ENHYPEN (엔하이픈) 'I Want You' Official MV")
        self.conn.commit()

        patterns = song_grouping.ArtistPatterns(
            [("ENHYPEN", song_grouping.artist_pattern("ENHYPEN", ("ENHYPEN", "엔하이픈")))],
            aliases={"ENHYPEN"},
            match_terms={"ENHYPEN": ("ENHYPEN", "엔하이픈")},
        )
        shared_idx = song_grouping.build_artist_index(patterns)
        existing = catalog._existing_videos(self.conn, "UC_enhypen")
        new_videos = [
            {"video_id": "sbs_iwy", "title": "I Want You - ENHYPEN (엔하이픈) | SBS 261206 방송"},
            {"video_id": "cover_single", "title": "ENHYPEN(엔하이픈) - Demons [더 시즌즈-박보검의 칸타빌레] | KBS 250606 방송"},
            {"video_id": "cover_dup_a", "title": "ENHYPEN(엔하이픈) - Mystery Cover | SBS 261206 방송"},
            {"video_id": "cover_dup_b", "title": "ENHYPEN(엔하이픈) - Mystery Cover | KBS 261206 방송"},
        ]
        rejected = set()
        with mock.patch.object(song_grouping.gemini_client, "is_available", return_value=True), \
             mock.patch.object(
                 song_grouping, "call_gemini", side_effect=AssertionError("Gemini must not be called")
             ) as gemini_mock:
            song_map = song_grouping.group_channel_videos(
                self.conn, "UC_perf", existing, new_videos,
                artist_patterns=shared_idx, artist_home_channels={"ENHYPEN": ["UC_enhypen"]},
                rejected_out=rejected, use_ai=True, attach_only=True,
            )

        gemini_mock.assert_not_called()
        self.assertEqual(song_map, {"sbs_iwy": 1})
        self.assertEqual(rejected, {"cover_single", "cover_dup_a", "cover_dup_b"})
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM songs").fetchone()[0], 1)

    def test_oclock_song_title_preserves_key_while_dingo_series_label_strips(self):
        song_title = "'12시야'(12 o'clock) M/V"
        self.assertEqual(song_grouping.normalize_title(song_title), "12시야 12 o clock")
        core, is_ev, _, _ = song_grouping.event_song_core(song_title)
        self.assertEqual(core, "12시야")
        self.assertFalse(is_ev)
        self.assertEqual(song_grouping.normalize_title("Artist | 12 o'clock"), "artist 12 o clock")

        series_titles = (
            "도경수 (D.O.) – DarlingㅣO’CLOCK (오클락) | 딩고뮤직ㅣdingo Music",
            "도경수 (D.O.) – Darling | [O’CLOCK] | 딩고뮤직",
            "[O'CLOCK] 도경수 (D.O.) - Darling",
        )
        for title in series_titles:
            with self.subTest(series_title=title):
                series_core, series_ev, _, _ = song_grouping.event_song_core(
                    title, artist_names=["도경수", "D.O."],
                )
                self.assertEqual(series_core, "darling")
                self.assertTrue(series_ev)


class PerformanceChannelChartAndStudioAudioTest(unittest.TestCase):
    def test_compute_chart_keeps_live_vocals_for_studio_mic_clips_and_buckets_from_stored_kind(self):
        conn = make_db(keep_open=True)
        self.addCleanup(conn.really_close)

        dingo_id = "UCtCiO5t2voB14CmZKTkIzPQ"
        its_live_id = "UCB9e3pof1o83aa0kkaoeJGA"
        mnet_id = "UCbD8EppRX3ZwJSou-TVo90A"
        choom_id = "UCEIi7zFR_wE23jFncVtd6-A"

        add_channel(conn, "UC_nmixx", "kpop", "NMIXX")
        add_channel(conn, "UC_bm", "kpop", "BABYMONSTER")
        add_channel(conn, "UC_bts", "kpop", "BTS")
        add_channel(conn, "UC_skz", "kpop", "Stray Kids")
        for cid, name in (
            (dingo_id, "dingo music"),
            (its_live_id, "it's Live"),
            (mnet_id, "Mnet K-POP"),
            (choom_id, "STUDIO CHOOM [스튜디오 춤]"),
        ):
            add_channel(conn, cid, "kpop", name, "manual")
            conn.execute(
                "UPDATE channels SET is_shared = 1, require_confirmed_artist = 1 WHERE channel_id = ?",
                (cid,),
            )

        def _insert_song(song_id, artist_cid, canonical, rep_id, rep_cid, rep_title, rep_views, mv_id, mv_title, mv_views):
            conn.execute(
                "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
                "VALUES (?, ?, ?, '2026-01-01')",
                (song_id, artist_cid, canonical),
            )
            add_video(conn, mv_id, artist_cid, title=mv_title, song_id=song_id)
            add_snapshot(conn, mv_id, "2026-12-01", mv_views)
            add_video(conn, rep_id, rep_cid, title=rep_title, song_id=song_id)
            stored_kind = mv_filter.video_kind(rep_title, attach_only=True)
            if stored_kind not in ("audio", "other"):
                conn.execute("UPDATE videos SET video_kind = ? WHERE video_id = ?", (stored_kind, rep_id))
            add_snapshot(conn, rep_id, "2026-12-01", rep_views)

        _insert_song(
            1, "UC_nmixx", "Funky Glitter Christmas",
            "dingo_fgc01", dingo_id, "NMIXX – Funky Glitter Christmas | dingo live | Dingo Music", 8_000_000,
            "mv_fgc00001", "NMIXX 'Funky Glitter Christmas' M/V", 2_000_000,
        )
        _insert_song(
            2, "UC_bm", "SHEESH",
            "itslive_sh1", its_live_id, "[4K] BABYMONSTER - “SHEESH” Band LIVE Concert [it's KPOP LIVE]", 7_000_000,
            "mv_sh000001", "BABYMONSTER - 'SHEESH' M/V", 3_000_000,
        )
        _insert_song(
            3, "UC_bts", "Boy With Luv",
            "mnet_bwl001", mnet_id, "[BTS - Boy With Luv] Comeback Special Stage | M COUNTDOWN 190418 EP.615", 6_000_000,
            "mv_bwl00001", "BTS (방탄소년단) '작은 것들을 위한 시 (Boy With Luv)' Official MV", 4_000_000,
        )
        _insert_song(
            4, "UC_skz", "God's Menu",
            "choom_gm001", choom_id, "[BE ORIGINAL] Stray Kids '神메뉴(God's Menu)' (4K)", 5_500_000,
            "mv_gm000001", "Stray Kids \"神메뉴(God's Menu)\" M/V", 4_500_000,
        )
        conn.commit()

        chart_def = {
            "name": "test_kpop_alltime",
            "genre": "kpop",
            "metric": "cumulative",
            "limit": 10,
        }
        with mock.patch.object(charts, "_load_definition", return_value=chart_def), \
             mock.patch.object(db, "get_connection", return_value=conn), \
             mock.patch.object(snapshot, "take_snapshot", return_value=0), \
             mock.patch.object(discovery, "manual_videos", return_value=[]), \
             redirect_stdout(io.StringIO()):
            results = charts.compute_chart("test_kpop_alltime")

        by_id = {item["id"]: item for item in results}
        self.assertEqual(set(by_id), {"dingo_fgc01", "itslive_sh1", "mnet_bwl001", "choom_gm001"})

        self.assertNotIn("audio_url", by_id["dingo_fgc01"])
        self.assertEqual(by_id["dingo_fgc01"]["view_sources"], [("LIVE", 80), ("MV", 20)])

        self.assertNotIn("audio_url", by_id["itslive_sh1"])
        self.assertEqual(by_id["itslive_sh1"]["view_sources"], [("LIVE", 70), ("MV", 30)])

        self.assertEqual(
            by_id["mnet_bwl001"].get("audio_url"),
            "https://www.youtube.com/watch?v=mv_bwl00001",
        )
        self.assertEqual(by_id["mnet_bwl001"]["view_sources"], [("LIVE", 60), ("MV", 40)])

        self.assertNotIn("audio_url", by_id["choom_gm001"])
        self.assertEqual(by_id["choom_gm001"]["view_sources"], [("PERF", 55), ("MV", 45)])

    def test_should_pair_studio_audio_respects_attach_only_channel_membership(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_dir = root / "audio_cache"
            cache_dir.mkdir()
            reg_path = root / "registry.db"
            conn = sqlite3.connect(reg_path)
            try:
                conn.executescript(db._SCHEMA)
                for migration in db._MIGRATIONS:
                    try:
                        conn.execute(migration)
                    except sqlite3.OperationalError as err:
                        if "duplicate column" not in str(err):
                            raise

                dingo_id = "UCtCiO5t2voB14CmZKTkIzPQ"
                its_live_id = "UCB9e3pof1o83aa0kkaoeJGA"
                one_the_k_id = "UCqq-ovGE01ErlXakPihhKDA"
                mnet_id = "UCbD8EppRX3ZwJSou-TVo90A"
                sbs_id = "UCS_hnpJLQTvBkqALgapi_4g"
                for cid, name in (
                    (dingo_id, "dingo music"),
                    (its_live_id, "it's Live"),
                    (one_the_k_id, "1theK Originals"),
                    (mnet_id, "Mnet K-POP"),
                    (sbs_id, "SBS KPOP"),
                    ("UC_regular", "Regular Channel"),
                ):
                    add_channel(conn, cid, genre="kpop", display_name=name, source="manual")

                studio_mic_cases = (
                    ("dingo000001", dingo_id, "NMIXX – Funky Glitter Christmas | dingo live | Dingo Music", "Funky Glitter Christmas"),
                    ("oclock00001", dingo_id, "도경수 (D.O.) – DarlingㅣO’CLOCK (오클락) | 딩고뮤직ㅣdingo Music", "Darling"),
                    ("itslive0001", its_live_id, "[4K] KISS OF LIFE “Greedy” Band LIVE [it's KPOP LIVE]", "Greedy"),
                    ("itslive0002", its_live_id, "[4K] BABYMONSTER - “SHEESH” Band LIVE Concert [it's KPOP LIVE]", "SHEESH"),
                    ("specclip001", one_the_k_id, "진영(GOT7) _ DIVE | 스페셜클립 | Special Clip | JIN YOUNG | 갓세븐 | 라이브 | Live | 가사 | Lyric | 4K", "DIVE"),
                    ("dancear0001", one_the_k_id, "[LIVE] 유아(YooA) - Rooftop | dancEAR | 댄스이어 | 라이브 퍼포먼스 | Live Performance | 4K | 오마이걸 | OH MY GIRL", "Rooftop"),
                    ("texted00001", dingo_id, "권진아 - Love & Hate | [TEXTED] Kwon Jin-Ah | 가사 (Lyrics) | 딩고뮤직 | Dingo Music", "Love & Hate"),
                )
                for vid, cid, raw_title, _ in studio_mic_cases:
                    add_video(conn, vid, cid, title=raw_title)
                    conn.execute(
                        "UPDATE videos SET video_kind = ? WHERE video_id = ?",
                        (mv_filter.video_kind(raw_title, attach_only=True), vid),
                    )

                add_video(conn, "mnet0000001", mnet_id, title="[BTS - Boy With Luv] Comeback Special Stage | M COUNTDOWN 190418 EP.615")
                conn.execute("UPDATE videos SET video_kind = 'stage' WHERE video_id = 'mnet0000001'")

                add_video(conn, "sbs00000001", sbs_id, title="I Want You - ENHYPEN (엔하이픈) | SBS 261206 방송")
                conn.execute("UPDATE videos SET video_kind = 'stage' WHERE video_id = 'sbs00000001'")

                add_video(conn, "regdingo001", "UC_regular", title="NMIXX – Funky Glitter Christmas | dingo live | Dingo Music")
                conn.execute("UPDATE videos SET video_kind = 'stage' WHERE video_id = 'regdingo001'")
                conn.commit()
            finally:
                conn.close()

            for vid, _, raw_title, clean_title in studio_mic_cases:
                url = f"https://www.youtube.com/watch?v={vid}"
                for song in (
                    {"title": clean_title, "_raw_title": raw_title, "url": url},
                    {"title": clean_title, "url": url},
                ):
                    with self.subTest(studio_mic=vid, has_raw="_raw_title" in song):
                        self.assertFalse(
                            studio_audio.should_pair_studio_audio(song, cache_dir=cache_dir, db_path=reg_path)
                        )

            self.assertTrue(
                studio_audio.should_pair_studio_audio(
                    {"title": "Boy With Luv", "url": "https://www.youtube.com/watch?v=mnet0000001"},
                    cache_dir=cache_dir,
                    db_path=reg_path,
                )
            )
            self.assertTrue(
                studio_audio.should_pair_studio_audio(
                    {"title": "I Want You", "url": "https://www.youtube.com/watch?v=sbs00000001"},
                    cache_dir=cache_dir,
                    db_path=reg_path,
                )
            )
            self.assertTrue(
                studio_audio.should_pair_studio_audio(
                    {"title": "Funky Glitter Christmas", "url": "https://www.youtube.com/watch?v=regdingo001"},
                    cache_dir=cache_dir,
                    db_path=reg_path,
                )
            )


class QuotaSafeInnerTubeAndGlobalDedupTest(unittest.TestCase):
    def setUp(self):
        self.conn = make_db(keep_open=True)
        self.addCleanup(self.conn.really_close)
        patcher = mock.patch.object(db, "get_connection", return_value=self.conn)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_large_channel_uses_quota_free_innertube_prefilters_and_skips_videos_already_in_db(self):
        choom_id = "UCEIi7zFR_wE23jFncVtd6-A"
        add_channel(self.conn, "UC_artist", "kpop", "ENHYPEN", "wikidata")
        add_channel(self.conn, "UC_other", "kpop", "Other Channel", "manual")
        add_channel(self.conn, choom_id, "kpop", "STUDIO CHOOM [스튜디오 춤]", "manual")
        self.conn.execute(
            "UPDATE channels SET is_shared = 1, require_confirmed_artist = 1 WHERE channel_id = ?",
            (choom_id,),
        )
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (1, 'UC_artist', 'I Want You', '2026-01-01')"
        )
        add_video(self.conn, "mv_iwy", "UC_artist", title="ENHYPEN 'I Want You' Official MV", song_id=1)
        # Already in DB under another channel: must be skipped on STUDIO CHOOM without stopping pagination.
        add_video(
            self.conn, "shared_dup", "UC_other",
            title="ENHYPEN(엔하이픈) 'I Want You' (4K) | STUDIO CHOOM ORIGINAL",
            song_id=1,
        )
        self.conn.commit()

        page1 = {
            "contents": {
                "items": [
                    _lockup_item("shared_dup", "ENHYPEN(엔하이픈) 'I Want You' (4K) | STUDIO CHOOM ORIGINAL", "3:33"),
                    _lockup_item("short_clip", "ENHYPEN(엔하이픈) 'I Want You' (4K) | STUDIO CHOOM ORIGINAL", "0:42"),
                    _lockup_item("fancam_1", "[UNFILTERED CAM] ENHYPEN SUNOO(선우) 'I Want You' 4K | STUDIO CHOOM ORIGINAL", "3:48"),
                    _lockup_item("long_behind", "(Behind) ENHYPEN 'I Want You' | STUDIO CHOOM ORIGINAL", "18:35"),
                    _continuation_item("tok_page2"),
                ]
            }
        }
        page2 = {
            "contents": {
                "items": [
                    _lockup_item("unconfirmed_act", "UNKNOWN ACT 'Random Song' (4K) | STUDIO CHOOM ORIGINAL", "3:15"),
                    _lockup_item("good_perf", "ENHYPEN(엔하이픈) 'I Want You' (4K) | STUDIO CHOOM ORIGINAL", "3:57"),
                ]
            }
        }

        browse_calls = []

        def _handle(payload):
            browse_calls.append((payload.get("browseId"), payload.get("continuation")))
            return _FakeResponse(page2 if payload.get("continuation") == "tok_page2" else page1)

        youtube = mock.Mock()
        youtube.playlistItems.return_value.list.side_effect = AssertionError(
            "Large channels must not burn Data API quota on playlistItems.list"
        )

        fetched_ids = []

        def _fake_details(yt, video_ids):
            fetched_ids.extend(video_ids)
            return {
                "good_perf": {
                    "duration": 237,
                    "tags": ["STUDIO CHOOM"],
                    "contains_synthetic_media": False,
                    "description": "",
                    "published_at": "2026-11-30T12:00:00Z",
                }
            }

        with mock.patch.object(catalog, "get_client", return_value=youtube), \
             mock.patch.object(catalog, "_prefetch_channel_statuses", return_value={choom_id: ("UU_choom", 4800)}), \
             mock.patch.object(catalog.requests, "Session", return_value=_FakeSession(_handle)), \
             mock.patch.object(catalog, "_fetch_video_details", side_effect=_fake_details), \
             mock.patch.object(discovery, "manual_videos", return_value=[]), \
             mock.patch.object(api_budget, "record_youtube_units") as quota_mock, \
             mock.patch.object(song_grouping, "call_gemini", side_effect=AssertionError("AI must not run")), \
             redirect_stdout(io.StringIO()):
            added = catalog.sync_videos([choom_id], use_ai=False)

        self.assertEqual(added, 1)
        self.assertEqual(browse_calls, [(f"VLUULF{choom_id[2:]}", None), (None, "tok_page2")])
        self.assertEqual(fetched_ids, ["good_perf"])
        quota_mock.assert_not_called()

        rows = {
            r["video_id"]: (r["channel_id"], r["song_id"], r["published_at"], r["video_kind"])
            for r in self.conn.execute("SELECT video_id, channel_id, song_id, published_at, video_kind FROM videos")
        }
        self.assertEqual(rows["shared_dup"], ("UC_other", 1, "2024-01-01T00:00:00Z", None))
        self.assertEqual(rows["good_perf"], (choom_id, 1, "2026-11-30T12:00:00Z", "performance"))

        rejected_ids = {r["video_id"] for r in self.conn.execute("SELECT video_id FROM rejected_videos")}
        self.assertNotIn("shared_dup", rejected_ids)
        self.assertIn("fancam_1", rejected_ids)
        self.assertIn("short_clip", rejected_ids)

    def test_same_video_on_two_channels_is_added_once(self):
        ch1 = "UCEIi7zFR_wE23jFncVtd6-A"
        ch2 = "UCqq-ovGE01ErlXakPihhKDA"
        add_channel(self.conn, "UC_artist", "kpop", "ENHYPEN", "wikidata")
        add_channel(self.conn, ch1, "kpop", "STUDIO CHOOM [스튜디오 춤]", "manual")
        add_channel(self.conn, ch2, "kpop", "1theK Originals", "manual")
        self.conn.execute(
            "UPDATE channels SET is_shared = 1, require_confirmed_artist = 1 WHERE channel_id IN (?, ?)",
            (ch1, ch2),
        )
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (1, 'UC_artist', 'I Want You', '2026-01-01')"
        )
        add_video(self.conn, "mv_iwy", "UC_artist", title="ENHYPEN 'I Want You' Official MV", song_id=1)
        self.conn.commit()

        shared_upload = [
            {
                "video_id": "cross_vid",
                "title": "ENHYPEN(엔하이픈) 'I Want You' (4K) | STUDIO CHOOM ORIGINAL",
                "published_at": "2026-11-30T00:00:00Z",
            }
        ]
        fetched = []

        def _fake_details(yt, video_ids):
            fetched.extend(video_ids)
            return {
                vid: {
                    "duration": 210,
                    "tags": [],
                    "contains_synthetic_media": False,
                    "description": "",
                    "published_at": "2026-11-30T00:00:00Z",
                }
                for vid in video_ids
            }

        with mock.patch.object(catalog, "get_client", return_value=mock.Mock()), \
             mock.patch.object(
                 catalog, "_prefetch_channel_statuses",
                 return_value={ch1: ("PL1", 5), ch2: ("PL2", 5)},
             ), \
             mock.patch.object(catalog, "_list_new_uploads", return_value=shared_upload), \
             mock.patch.object(catalog, "_fetch_video_details", side_effect=_fake_details), \
             mock.patch.object(discovery, "manual_videos", return_value=[]), \
             mock.patch.object(song_grouping, "call_gemini", side_effect=AssertionError("AI must not run")), \
             redirect_stdout(io.StringIO()):
            added = catalog.sync_videos([ch1, ch2], use_ai=False)

        self.assertEqual(added, 1)
        self.assertEqual(fetched, ["cross_vid"])
        row = self.conn.execute(
            "SELECT channel_id, song_id FROM videos WHERE video_id = 'cross_vid'"
        ).fetchone()
        self.assertEqual((row["channel_id"], row["song_id"]), (ch1, 1))
        self.assertEqual(
            self.conn.execute("SELECT COUNT(*) FROM rejected_videos WHERE video_id = 'cross_vid'").fetchone()[0],
            0,
        )

    def test_fetch_video_details_forwards_published_at_when_present(self):
        fake = {
            "https://www.youtube.com/watch?v=vid_pub": {
                "duration": 215,
                "tags": ["kpop"],
                "contains_synthetic_media": False,
                "description": "",
                "published_at": "2026-11-30T12:00:00Z",
            }
        }
        with mock.patch.object(catalog, "batch_fetch_metadata", return_value=fake):
            details = catalog._fetch_video_details(mock.Mock(), ["vid_pub"])
        self.assertEqual(details["vid_pub"]["published_at"], "2026-11-30T12:00:00Z")

    def test_partial_innertube_walk_failure_does_not_commit_and_next_run_fetches_older_pages(self):
        choom_id = "UCEIi7zFR_wE23jFncVtd6-A"
        add_channel(self.conn, "UC_artist", "kpop", "ENHYPEN", "wikidata")
        add_channel(self.conn, choom_id, "kpop", "STUDIO CHOOM [스튜디오 춤]", "manual")
        self.conn.execute(
            "UPDATE channels SET is_shared = 1, require_confirmed_artist = 1 WHERE channel_id = ?",
            (choom_id,),
        )
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (1, 'UC_artist', 'I Want You', '2026-01-01')"
        )
        add_video(self.conn, "mv_iwy", "UC_artist", title="ENHYPEN 'I Want You' Official MV", song_id=1)
        self.conn.commit()

        page1 = {
            "contents": {
                "items": [
                    _lockup_item("perf_p1", "ENHYPEN(엔하이픈) 'I Want You' (4K) | STUDIO CHOOM ORIGINAL", "3:57"),
                    _continuation_item("tok_page2"),
                ]
            }
        }
        page2 = {
            "contents": {
                "items": [
                    _lockup_item("perf_p2", "ENHYPEN(엔하이픈) 'I Want You' (4K) | BE BASIC", "3:55"),
                ]
            }
        }

        fail_page2 = {"enabled": True}

        def _flaky_handler(payload):
            if payload.get("continuation") == "tok_page2":
                if fail_page2["enabled"]:
                    raise requests.ConnectionError("page 2 failed")
                return _FakeResponse(page2)
            return _FakeResponse(page1)

        def _fake_details(yt, video_ids):
            return {
                vid: {
                    "duration": 235,
                    "tags": [],
                    "contains_synthetic_media": False,
                    "description": "",
                    "published_at": "2026-11-30T12:00:00Z",
                }
                for vid in video_ids
            }

        def _run_sync():
            buf = io.StringIO()
            with mock.patch.object(catalog, "get_client", return_value=mock.Mock()), \
                 mock.patch.object(catalog, "_prefetch_channel_statuses", return_value={choom_id: ("UU_choom", 4800)}), \
                 mock.patch.object(catalog.requests, "Session", side_effect=lambda: _FakeSession(_flaky_handler)), \
                 mock.patch.object(catalog, "_fetch_video_details", side_effect=_fake_details), \
                 mock.patch.object(discovery, "manual_videos", return_value=[]), \
                 redirect_stdout(buf):
                return catalog.sync_videos([choom_id], use_ai=False), buf.getvalue()

        added, out = _run_sync()
        self.assertEqual(added, 0)
        http_skip_lines = [line for line in out.splitlines() if choom_id in line and "STUDIO CHOOM" in line]
        self.assertEqual(len(http_skip_lines), 1, out)
        self.assertIn("page 2 failed", http_skip_lines[0])
        self.assertEqual(
            {r["video_id"] for r in self.conn.execute("SELECT video_id FROM videos WHERE channel_id = ?", (choom_id,))},
            set(),
        )
        self.assertIsNone(
            self.conn.execute("SELECT last_known_video_count FROM channels WHERE channel_id = ?", (choom_id,)).fetchone()[0]
        )

        fail_page2["enabled"] = False
        added_retry, _ = _run_sync()
        self.assertEqual(added_retry, 2)
        self.assertEqual(
            {r["video_id"] for r in self.conn.execute("SELECT video_id FROM videos WHERE channel_id = ?", (choom_id,))},
            {"perf_p1", "perf_p2"},
        )

        # Shutdown mid-walk also aborts without committing partial page 1 uploads.
        with mock.patch.object(catalog.requests, "Session", return_value=_FakeSession(lambda _: _FakeResponse(page1))), \
             mock.patch.object(shutdown, "requested", return_value=True), \
             self.assertRaises(catalog._InnerTubeListingError):
            catalog._list_uploads_innertube(choom_id, set())

    def test_unrecognized_innertube_response_raises_error_while_empty_playlist_renderer_succeeds(self):
        empty_obj = lambda _: _FakeResponse({})
        with mock.patch.object(catalog.requests, "Session", return_value=_FakeSession(empty_obj)), \
             self.assertRaises(catalog._InnerTubeListingError):
            catalog._list_uploads_innertube("UC_choom", set())

        add_channel(self.conn, "UC_choom", "kpop", "STUDIO CHOOM [스튜디오 춤]", "manual")
        self.conn.commit()
        with mock.patch.object(catalog, "get_client", return_value=mock.Mock()), \
             mock.patch.object(catalog, "_prefetch_channel_statuses", return_value={"UC_choom": ("UU_choom", 4800)}), \
             mock.patch.object(catalog.requests, "Session", return_value=_FakeSession(empty_obj)), \
             mock.patch.object(discovery, "manual_videos", return_value=[]), \
             redirect_stdout(io.StringIO()):
            catalog.sync_videos(["UC_choom"], use_ai=False)
        self.assertIsNone(
            self.conn.execute("SELECT last_known_video_count FROM channels WHERE channel_id = 'UC_choom'").fetchone()[0]
        )

        # A recognised empty playlist renderer is a valid empty listing.
        empty_playlist = {"contents": {"playlistVideoListRenderer": {"contents": []}}}
        with mock.patch.object(catalog.requests, "Session", return_value=_FakeSession(lambda _: _FakeResponse(empty_playlist))):
            uploads = catalog._list_uploads_innertube("UC_choom", set())
        self.assertEqual(uploads, [])

        # An unrecognised continuation response also raises _InnerTubeListingError.
        page1 = {"contents": {"items": [_lockup_item("v1", "Song", "3:00"), _continuation_item("tok_2")]}}
        bad_cont = lambda p: _FakeResponse({} if p.get("continuation") else page1)
        with mock.patch.object(catalog.requests, "Session", return_value=_FakeSession(bad_cont)), \
             self.assertRaises(catalog._InnerTubeListingError):
            catalog._list_uploads_innertube("UC_choom", set())

    def test_innertube_page_with_token_or_entries_yielding_zero_videos_raises_error(self):
        # Renamed item type + continuation token (no playlist container, like SBS KPOP page 1).
        renamed_with_token = {
            "contents": {
                "items": [
                    {"renamedLockupViewModel": {"contentId": "v1"}},
                    _continuation_item("tok_next"),
                ]
            }
        }
        renamed_cont_end = {
            "onResponseReceivedActions": [
                {
                    "appendContinuationItemsAction": {
                        "continuationItems": [{"renamedLockupViewModel": {"contentId": "v2"}}],
                    }
                }
            ]
        }
        renamed_handler = lambda p: _FakeResponse(renamed_cont_end if p.get("continuation") else renamed_with_token)
        with mock.patch.object(
            catalog.requests, "Session", return_value=_FakeSession(renamed_handler)
        ), self.assertRaises(catalog._InnerTubeListingError):
            catalog._list_uploads_innertube("UC_sbs", set())

        # Title field moved inside lockupViewModel + continuation token.
        moved_title_with_token = {
            "contents": {
                "items": [
                    {"lockupViewModel": {"contentId": "v1", "metadata": {"movedTitle": "Song"}}},
                    _continuation_item("tok_next"),
                ]
            }
        }
        moved_handler = lambda p: _FakeResponse(renamed_cont_end if p.get("continuation") else moved_title_with_token)
        with mock.patch.object(
            catalog.requests, "Session", return_value=_FakeSession(moved_handler)
        ), self.assertRaises(catalog._InnerTubeListingError):
            catalog._list_uploads_innertube("UC_sbs", set())

        # Non-empty playlistVideoListRenderer with unparseable entries and no token.
        renamed_in_playlist = {
            "contents": {
                "playlistVideoListRenderer": {
                    "contents": [{"renamedVideoRenderer": {"videoId": "v1"}}],
                }
            }
        }
        with mock.patch.object(
            catalog.requests, "Session", return_value=_FakeSession(lambda _: _FakeResponse(renamed_in_playlist))
        ), self.assertRaises(catalog._InnerTubeListingError):
            catalog._list_uploads_innertube("UC_sbs", set())

        # Real SBS KPOP shape: page 1 has 100 items + next token and no playlist container;
        # page 2 wrapped in appendContinuationItemsAction with unparseable entries must fail.
        sbs_page1 = {
            "contents": {
                "items": [
                    *[_lockup_item(f"v{i}", f"Song {i}", "3:10") for i in range(100)],
                    _continuation_item("tok_p2"),
                ]
            }
        }
        sbs_bad_page2 = {
            "onResponseReceivedActions": [
                {
                    "appendContinuationItemsAction": {
                        "continuationItems": [{"renamedVideoRenderer": {"videoId": "v100"}}],
                    }
                }
            ]
        }
        with mock.patch.object(
            catalog.requests,
            "Session",
            return_value=_FakeSession(lambda p: _FakeResponse(sbs_bad_page2 if p.get("continuation") else sbs_page1)),
        ), self.assertRaises(catalog._InnerTubeListingError):
            catalog._list_uploads_innertube("UC_sbs", set())

        # Real SBS KPOP shape with parseable page 2 in appendContinuationItemsAction succeeds.
        sbs_good_page2 = {
            "onResponseReceivedActions": [
                {
                    "appendContinuationItemsAction": {
                        "continuationItems": [_lockup_item("v100", "Song 100", "3:15")],
                    }
                }
            ]
        }
        with mock.patch.object(
            catalog.requests,
            "Session",
            return_value=_FakeSession(lambda p: _FakeResponse(sbs_good_page2 if p.get("continuation") else sbs_page1)),
        ):
            uploads = catalog._list_uploads_innertube("UC_sbs", set())
        self.assertEqual(len(uploads), 101)

        # Sync must not record last_known_video_count when schema drift yields 0 parsed videos,
        # and must log one skip line carrying channel name, channel ID, and reason.
        add_channel(self.conn, "UC_sbs", "kpop", "SBS KPOP", "manual")
        self.conn.commit()
        buf = io.StringIO()
        with mock.patch.object(catalog, "get_client", return_value=mock.Mock()), \
             mock.patch.object(catalog, "_prefetch_channel_statuses", return_value={"UC_sbs": ("UU_sbs", 15000)}), \
             mock.patch.object(
                 catalog.requests, "Session", return_value=_FakeSession(renamed_handler)
             ), \
             mock.patch.object(discovery, "manual_videos", return_value=[]), \
             redirect_stdout(buf):
            catalog.sync_videos(["UC_sbs"], use_ai=False)
        self.assertIsNone(
            self.conn.execute("SELECT last_known_video_count FROM channels WHERE channel_id = 'UC_sbs'").fetchone()[0]
        )
        skip_lines = [line for line in buf.getvalue().splitlines() if "UC_sbs" in line and "SBS KPOP" in line]
        self.assertEqual(len(skip_lines), 1, buf.getvalue())
        self.assertIn("InnerTube", skip_lines[0])
        self.assertIn("unrecognized", skip_lines[0].lower())

        # A continuation parse failure also logs one line with channel name, channel ID, and reason.
        cont_buf = io.StringIO()
        with mock.patch.object(catalog, "get_client", return_value=mock.Mock()), \
             mock.patch.object(catalog, "_prefetch_channel_statuses", return_value={"UC_sbs": ("UU_sbs", 15000)}), \
             mock.patch.object(
                 catalog.requests,
                 "Session",
                 return_value=_FakeSession(lambda p: _FakeResponse(sbs_bad_page2 if p.get("continuation") else sbs_page1)),
             ), \
             mock.patch.object(discovery, "manual_videos", return_value=[]), \
             redirect_stdout(cont_buf):
            catalog.sync_videos(["UC_sbs"], use_ai=False)
        cont_skip_lines = [line for line in cont_buf.getvalue().splitlines() if "UC_sbs" in line and "SBS KPOP" in line]
        self.assertEqual(len(cont_skip_lines), 1, cont_buf.getvalue())
        self.assertIn("InnerTube", cont_skip_lines[0])
        self.assertIn("continuation", cont_skip_lines[0].lower())

    def test_sync_and_recheck_scope_broadcast_rules_to_configured_attach_only_channels(self):
        add_channel(self.conn, "UC_regular", "kpop", "HYBE LABELS", "manual")
        self.conn.execute(
            "INSERT INTO songs (song_id, channel_id, canonical_title, grouped_at) "
            "VALUES (1, 'UC_regular', '_WORLD', '2026-01-01')"
        )
        add_video(self.conn, "mv_world", "UC_regular", title="SEVENTEEN (세븐틴) '_WORLD' Official MV", song_id=1)
        self.conn.executemany(
            "INSERT INTO rejected_videos (video_id, channel_id, title, checked_at, reason) VALUES (?, ?, ?, ?, ?)",
            [
                (
                    "rej_suzy",
                    "UC_regular",
                    '[Special Clip] "Suzy\'s letter to say A" from miss A 1000 Days LIVE Chat Event',
                    "2026-01-01",
                    "title",
                ),
                (
                    "rej_behind_suit",
                    "UC_regular",
                    "[Behind] 권은비(KWON EUNBI) ‘The Flash' Suit Dance",
                    "2026-01-01",
                    "title",
                ),
                (
                    "rej_series",
                    "UC_regular",
                    "[BE ORIGINAL] SEVENTEEN '_WORLD' (4K)",
                    "2026-01-01",
                    "title",
                ),
            ],
        )
        self.conn.commit()

        uploads = [
            {
                "video_id": "eye_mv",
                "title": "SEVENTEEN (세븐틴) '_WORLD' Official MV (Eye Contact Ver.)",
                "published_at": "2026-11-30T00:00:00Z",
            },
            {
                "video_id": "regular_series",
                "title": "[BE ORIGINAL] SEVENTEEN '_WORLD' (4K)",
                "published_at": "2026-11-30T00:00:00Z",
            },
        ]

        def _fake_details(yt, video_ids):
            return {
                vid: {
                    "duration": 210,
                    "tags": [],
                    "contains_synthetic_media": False,
                    "description": "",
                    "published_at": "2026-11-30T00:00:00Z",
                }
                for vid in video_ids
            }

        with mock.patch.object(catalog, "get_client", return_value=mock.Mock()), \
             mock.patch.object(catalog, "_prefetch_channel_statuses", return_value={"UC_regular": ("PL_reg", 10)}), \
             mock.patch.object(catalog, "_list_new_uploads", return_value=uploads), \
             mock.patch.object(catalog, "_fetch_video_details", side_effect=_fake_details), \
             mock.patch.object(discovery, "manual_videos", return_value=[]), \
             redirect_stdout(io.StringIO()):
            added = catalog.sync_videos(["UC_regular"], use_ai=False)

        self.assertEqual(added, 1)
        synced = {r["video_id"] for r in self.conn.execute("SELECT video_id FROM videos WHERE channel_id = 'UC_regular'")}
        self.assertIn("eye_mv", synced)
        self.assertNotIn("regular_series", synced)

        with mock.patch.object(
            catalog, "batch_fetch_metadata", side_effect=AssertionError("recheck must not rescue rejected non-songs")
        ):
            summary = catalog.recheck_rejected_videos("kpop", channel_ids=["UC_regular"], use_ai=False)
        self.assertEqual(summary["candidates"], 0)
        self.assertEqual(summary["rescued"], 0)


class RankedDescriptionHonestyTest(unittest.TestCase):
    def test_ranked_chart_intros_mention_official_broadcast_performance_channels(self):
        cumulative = youtube_upload.default_chart_description_intro("kpop_alltime")
        gained = youtube_upload.default_chart_description_intro("kpop_weekly_gainers")
        for intro in (cumulative, gained):
            self.assertIn("artist", intro)
            self.assertIn("label", intro)
            self.assertIn("official broadcast performance channels", intro)
            self.assertNotIn("\u2014", intro)


if __name__ == "__main__":
    unittest.main()
