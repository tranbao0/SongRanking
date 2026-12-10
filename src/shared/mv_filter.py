"""
Shared filter for identifying official music videos among search/catalog
results. Used by search.py, youtube_api.py, and catalog.py so the
compilation/duration heuristics live in exactly one place.
"""

import re

from shared.text_norm import normalize_text

# Label-specific release words. Admission, video kind, song grouping, and
# title cleaning all build their marker patterns from this one list.
RELEASE_MV_MARKERS = ("track video", "track film", "skz-player", "skz-record")
SPECIAL_RELEASE_MARKER = "special video"
VISUAL_ARTWORK_MARKER = "visual artwork"
STUDIO_RECORDING_MARKER = "rec. full"
RELEASE_MARKERS = (*RELEASE_MV_MARKERS, SPECIAL_RELEASE_MARKER, VISUAL_ARTWORK_MARKER, STUDIO_RECORDING_MARKER)


def marker_pattern(marker: str) -> str:
    """Return a regex for a marker phrase that allows any spacing between its words."""
    return r"\s*".join(re.escape(word) for word in marker.split())


def markers_pattern(markers: tuple[str, ...] = RELEASE_MARKERS) -> str:
    """Return one regex alternation for marker phrases."""
    return "|".join(marker_pattern(marker) for marker in markers)


# Python's \b counts Hangul as a word letter, so a particle or compound glued to a
# noise word ("비하인드컷", "Reaction인") hides the word edge. Block patterns mark word
# edges against Latin letters and digits only, and keep Hangul words unbounded.
_LATIN_WORD_EDGE = r"(?:(?<![a-z0-9])(?=[a-z0-9])|(?<=[a-z0-9])(?![a-z0-9]))"


def _latin_edges(pattern: str) -> str:
    return pattern.replace(r"\b", _LATIN_WORD_EDGE)


# Videos about an MV rather than the MV itself: shoots, reviews, reactions, view
# events, and label variety series. Admission and video kind share these lists.
MV_WORDS = ("m/v", "mv", "music video", "official video", "뮤비", *RELEASE_MV_MARKERS, SPECIAL_RELEASE_MARKER)
# Phrases right before an MV word ("Making M/V", "Before shooting MV").
MV_NOISE_PREFIXES = (
    "making", "bts:", "before shooting", "the day before the", "join our next",
    "behind photo", "storyboards to final", "react to",
)
# Phrases right after an MV word, or after its bracketed tag ("MV Review", "M/V (DRAMA ver.) Making").
MV_NOISE_SUFFIXES = (
    "review", "리뷰", "theory", "해석", "event", "quiz", "monitoring", "bts",
    "self cam", "셀프캠", "v-log", "filming", "찍", "현장", "속", "에피소드", "댓글",
    "secret mission", "sketch", "making", "behind", "where is it",
)
# Phrases anywhere in a title that names an MV: label series tags and non-song video types.
MV_NOISE_MARKERS = (
    "[remember?]", "itzy? itzy!", "en-ter key", "bangtan bomb", "wayv-ehind", "the real 100%",
    "everyday joong", "teen top on air", "비트콤", "[c-real]", "[몬채널][b]", "secret cut", "tour bts", "u10seconds",
    "[making]", "(making)", "making film", "making flim", "behind the story", "re:action", "reacting", "engreaction",
    "thank you message", "축하 영상", "만 뷰", "조회수", "공약", "보는 법", "가 보는", "인터뷰",
    "까메오", "카메오", "showcase fix cam", "meet the actors", "다큐", "họp báo", "ủng hộ",
)
# Release markers that name a song only next to a quoted song title.
QUOTED_SONG_RELEASE_MARKERS = ("skz-player", "skz-record")


def _bounded_markers_pattern(markers: tuple[str, ...]) -> str:
    """Return one alternation that keeps Latin markers whole and lets Hangul markers take particles."""

    def bounded(marker: str) -> str:
        pattern = marker_pattern(marker)
        if re.match(r"[a-z0-9]", marker):
            pattern = r"(?<![a-z0-9])" + pattern
        if re.search(r"[a-z0-9]$", marker):
            pattern += r"(?![a-z0-9])"
        return pattern

    return "|".join(bounded(marker) for marker in markers)


_MV_WORD_PATTERN = rf"(?:{_bounded_markers_pattern(MV_WORDS)})"
_MV_WORD_RE = re.compile(_MV_WORD_PATTERN, re.IGNORECASE)
_MV_NOISE_RE = re.compile(
    rf"(?:{_bounded_markers_pattern(MV_NOISE_PREFIXES)})\s*{_MV_WORD_PATTERN}"
    rf"|{_MV_WORD_PATTERN}\s*(?:[\(\[][^\)\]]*[\)\]]\s*)?(?:{_bounded_markers_pattern(MV_NOISE_SUFFIXES)})"
    rf"|{_bounded_markers_pattern(MV_NOISE_MARKERS)}"
    # A member hashtag on a vertical cut marks a member cam, not the group's vertical MV.
    rf"|#[^\s#]+\s.*{_LATIN_WORD_EDGE}vertical\s+ver",
    re.IGNORECASE,
)
_QUOTED_SONG_RELEASE_RE = re.compile(
    _latin_edges(rf"\b(?:{markers_pattern(QUOTED_SONG_RELEASE_MARKERS)})\b"), re.IGNORECASE
)

_RELEASE_MV_PATTERN = rf"\b(?:{markers_pattern(RELEASE_MV_MARKERS)})\b"
_SPECIAL_RELEASE_PATTERN = rf"\b{marker_pattern(SPECIAL_RELEASE_MARKER)}\b"
_VISUAL_ARTWORK_PATTERN = rf"\b{marker_pattern(VISUAL_ARTWORK_MARKER)}\b"
# The studio recording marker counts only in its bracket tag "[REC. FULL]".
_STUDIO_RECORDING_PATTERN = rf"\[\s*{marker_pattern(STUDIO_RECORDING_MARKER)}\s*\]"

# Titles matching this pattern are almost certainly compilations, playlists,
# or aggregator videos rather than individual official MVs.
BLOCKLIST = re.compile(_latin_edges(
    r"(?:"
    r"\b("
    r"compilation|playlist|mixtape|medley"
    r"|top\s*\d+"
    r"|best\s+of"
    r"|all\s+songs?"
    r"|full\s+album"
    r"|greatest\s+hits"
    r"|mash.?up"
    r"|collection"
    r"|ranking"
    r"|mix(?![가-힣])"  # "kpop mix 2024" - distinct from "remix" (no word boundary match) and "Mix된" (mixed)
    r"|teaser"        # pre-release promo clip, not the song itself - excluded even when
                       # it clears MIN_DURATION (some run well past a typical teaser length)

    r"|trailer|preview|documentary|docuseries|recap|interview|spoiler|unboxing|vlog|reaction|parody|fmv"
    r"|behind[\s-]the[\s-]scenes?"
    r"|making\s+(?:film|of|ver\.?|version)"
    r"|ng\s+(?:film|cut|clip|scenes?)"
    r"|(?:mv|m/v|music\s+video)\s+(?:ng|bloopers?|outtakes?|b[\s-]?cut)"
    r"|concept\s+(?:film|photo|clip|trailer)"
    r"|episode"
    r"|director'?s\s+note"
    r"|unseen\s+in\s+the\s+(?:m\s*/\s*v|mv)"

    # "Behind" and "making" as standalone video-type markers, catching
    # label-channel shapes like "MV Shooting Behind", "Stage Behind",
    # "Live Clip Behind", "VCR Behind", "MV Making Video", and their Korean
    # equivalents - roughly 750 videos in a registry of ~15,000 titles, none
    # of them a song. Anchored to a production/format noun (mv, stage, clip,
    # practice, vcr, concert, shooting, bonus) rather than a bare
    # "\bbehind\b", because a bare match is unsafe: real song titles
    # contain "Behind" as an ordinary word ("Behind U", "Behind You",
    # "Hands Behind My Back", "Behind The Shine", "Behind the page" are
    # genuine OST/single titles) and a bare match would drop them. Add new
    # shapes here rather than loosening the anchor. The filler between
    # anchor and "behind" allows quote marks too (e.g. "'Live Clip' Behind").
    r"|(?:mv|m/v|music\s+video|lyrics?(?:\s+video)?|stage|clip|practice|vcr|concert|shooting|bonus|encore|performance(?:\s+video)?"
    r"|inkigayo|m\s*countdown|music\s+bank|music\s+core|gayo|cdtv\s+live!?\s*live!?|festival|tour"
    rf"|{_SPECIAL_RELEASE_PATTERN}|{_RELEASE_MV_PATTERN}|{_VISUAL_ARTWORK_PATTERN}|{_STUDIO_RECORDING_PATTERN})"
    r"[\s'\"(\[]*(?:[\w'\"]+[\s'\"]*){0,2}?behind\b"
    r"|tour\s+(?:report|cam|vlog|diary|spot|announcement|highlight|recap)s?"
    r"|(?:world|dome|arena|asia|live)\s+tour\b.*\b(?:cam|vlog|diary|report|announcement)s?"
    r"|mc\s+clip|comeback\s+intro|photobooth|sneak\s+peek"
    r"|digest|green\s+room|dvd"
    r"|message\s+(?:from|to|video|clip)"
    r"|(?:debut|teaser|promo|concert|tour|stage|show|mv|m/v|music\s+video|live|cf|tv|event|comeback|album|dvd)\s+spot"
    r"|spot\s*(?:#\d+|\d+|video|clip|ver\.?|version|film|teaser)"
    r"|behind\s+(?:the\s+)?(?:[\w']+\s+){0,2}?(?:stage|cut)\b"
    r"|mv\s*making|m/v\s*making|making\s+video|making\s+movie"
    r"|(?:mv|m/v|music\s+video)\s*[\(\[]\s*making\b"
    r"|shooting\s+sketch|shoot\s+sketch|mv\s+sketch"
    r"|(?:mv|m/v|music\s+video)\s*[\(\[]\s*(?:[\w'-]+\s+){0,2}?sketch\b"
    r"|(?:mv|m/v|music\s+video)\s+(?:shoot(?:ing)?|set|short\s+film|film\s+dialogue)\b"
    r"|(?:audio|voice|listening|album|track)\s+guide|guide\s+(?:audio|video|track|ver\.?|version)"
    r"|snippet|audio\s+(?:preview|teaser|trailer|spoiler|sampler|snippet)"
    r"|lyrics?\s+(?:[\w'-]+\s+){0,2}?asmr|asmr\s+(?:ver\.?|version)"
    r"|(?:point\s+)?(?:dance|choreography)\s+tutorial"

    # Phrase-anchored on purpose: "Highlight" is itself a K-pop group, so a
    # bare word match here would reject that artist's entire catalogue.
    # Same reasoning keeps "making" tied to film/of rather than standing
    # alone, which would catch a song like "Making Love".
    r"|highlight\s+(?:clips?|medley|video|reel|lyrics?\s+book)"
    r"|(?:mv|m/v|music\s+video|audio|album|track|song|stage|concert)\s+highlights?"
    r"|(?:m\s*/\s*v|mv)\s+out\s+now"
    r")\b"
    r"|#shorts\b"
    r"|한글\s*(?:자막|가사|번역)|가사\s*(?:번역|해석)"
    r"|비하인드|메이킹|촬영|제작\s*(?:현장|기)|티저|패러디|번외편|오디오\s*가이드|가이드\s*영상"
    r"|대기실|응원\s*멘트|공식\s*예고|초대합니다"
    r")"),
    re.IGNORECASE,
)
_TOEGUENGIL_PROMO_RE = re.compile(r"퇴근길\s*(?:직캠|영상|브이로그)")
_BRACKETED_SEGMENT_RE = re.compile(r"[\(\[][^\)\]]*[\)\]]")
_NON_HASH_UNDERSCORE_RE = re.compile(r"(?:^|[\s(])#\S+|_")

# Format-independent non-song and promo markers evaluated against format_text
# (quoted song titles masked), so every admitted format shares one blocklist.
_NON_SONG_PROMO_RE = re.compile(_latin_edges(
    r"(?:"
    r"\[\s*behind\s*\]"
    r"|\bbehind\b(?:\s+(?:the\s+(?:scenes?|stage|mv|m/v|music\s+video)|scenes?|story|cut|cam|video|film|clip|log|diary|sketch|making|talk|movie|ver\.?|version|with)\b"
    r"|(?=\s*(?:$|[|/),!?.#:~\-+]|[^\x00-\x7f])))"
    r"|\bfan\s*cam\b|\bfollow\s*cam\b|직캠|셀캠"
    # Single-camera angle cuts; "HomeTheaterFullCam4K" has no word boundaries.
    r"|full\s*cam(?![a-z])|(?<![a-z])(?:sky|air)\s*cam(?![a-z])|풀\s*캠|항공\s*캠|스카이\s*캠|에어\s*캠"
    r"|\b(?:\d+(?:st|nd|rd|th)\s+(?:win|place|award)|win\s*&|won\s+(?:the\s+1st|on|at)|place\s+pledge)\b"
    r"|\bwon\s+@"
    r"|\bday[\s-]*log\b|\bshooting\s+(?:day|log|diary|vlog|clip|film|video)\b"
    r"|\bmaking\s+(?:shorts?|clip|diary|log|story)\b"
    r"|(?<!dance\s)\bpractice\s+film\b|\bpracticing\s+for\b|\bpersonal\s+practice\b|\bspecial\s+mc\b"
    r"|\bdance\s+break\b(?!\s*(?:(?:remix\s+)?ver(?:sion)?\.?|practice\b))"
    r"|\bopening\s+video\b|\binvitation\s+(?:video|for)\b|\bcall\s+out\s+video\b"
    r"|\bsketch\s+(?:video|film|clip)\b|\bstoryboard\b|\bhangout\b"
    r"|\b(?:best\s+comments|tracking\s+cam|\d+\s*h(?:r|our)s?\s+loop|next\s+stop\s+is|magazine\s+shoot|mukbang|mic\s+work)\b"
    r"|\btalk\s*&\s*stage\b"
    r"|\b(?:tour|festival|waterbomb|coachella|lollapalooza|university|stadium|arena|dome|concert)\b[^|]*\bhighlights?\b"
    r"|\bhighlights?\s*@"
    r"|(?<!@\s)(?<!@)\bmini\s+fan[\s-]*meeting\b"
    r"|\bnext\s+week\s+on\b|\bsee\s+you\s+(?:at|on|in|soon)\b|\bcoming\s+soon\b"
    r"|\bd-\d+\b(?!\s+live\b)"
    r"|\bshorts\b(?!\s+challenge\b)"
    r"|['\"”’\)\]]\s*spot\b(?!\s*!)"
    r"|\[\s*highlight(?:\s+release)?\s*\]"
    r"|(?:dance\s+video|contents?|qr|in\s+[a-z]+)\s+highlights?\b"
    r"|\]\s+highlights?\s*(?:$|#)"
    r"|미리보기|토크|연습\s*모음|모음\.?zip|라이브\s*클립\s*모음|노래\s*모음|에서\s*만나요|많관부"
    r"|\d+회\s*선공개|맛보기|예고편|먹방|안무\s*배우기|밀착취재|결말\s*영상|99초\s*글로벌\s*차트"
    r"|긴급\s*공지|緊急告知|追加公演|開催決定|ありがとうございました"
    r")"),
    re.IGNORECASE,
)
_ATTACH_ONLY_BLOCK_RE = re.compile(_latin_edges(
    r"(?:"
    r"인터뷰|메들리|모아\s*듣기"
    r"|(?:music\s*bank|music\s*core)[\s'\"(\[]*(?:[\w'\"]+[\s'\"]*){0,2}?behind\b"
    r")"),
    re.IGNORECASE,
)
_ATTACH_ONLY_PROMO_RE = re.compile(_latin_edges(
    r"(?:"
    r"[\(\[][^\)\]]*\bbehind\b[^\)\]]*[\)\]]|\bbehind\b(?=\s*[\)\]])"
    r"|\bface\s*cam\b|\bunfiltered\s+cam\b|\beye\s*contact\b"
    r"|페이스캠|안방1열|아이컨택|앵콜캠|포커스캠|원캠|멤버캠|직찍|\(\s*[가-힣]{2,4}\s+cam\s*\)"
    r"|\bmr\s*removed\b|mr\s*제거|mr은\s*거들뿐|\bvocals?\s+only\s+live\b"
    r"|\bkilling\s+(?:voice|verse)\b|킬링\s*보이스|킬링\s*벌스"
    r"|\b100[\s-]*seconds?\s+listen\b|100초로\s*보는|\ball\s+moments\b"
    r"|\bmafia\s+dance\b|마피아\s*댄스|\bdance\s+trap\s+battle\b|함정판\s*댄스"
    r"|\bmasked\s+singer\b|복면가왕|불후의\s*명곡"
    r"|\bv[\s-]?log\b|브이로그|일기"
    r"|\bchat\s+(?:event|room)\b|\blive\s+chat\b|\bsecret\s+chat\b|채팅\s*(?:이벤트|방)"
    r"|\bletter\s+to\b|\b(?:fan|video|handwritten|voice)\s+letter\b|손편지|영상\s*편지"
    r"|원픽캠|\b(?:one|fan)\s*pick\s+cam\b|거치캠|셀프캠|엔딩\s*원샷|\[\s*show\s+champion\s+4k\s*\]"
    r"|\b(?:vocal|guitar|bass|drum|keyboard)\s+cam\b|(?:보컬|기타|베이스|드럼|건반)캠"
    r"|하이!?\s*컨택|\bhi(?:gh)?!\s*contact\b|팬\s*pd(?![a-z])|가을\s*소풍|\bthe\s+show\s+choice\b|\bon\s+the\s+way\s+out\b"
    r"|\bmc\s+(?:talk|corner|cuts?)\b|mc석|리허설\s*(?:cam\b|캠)"
    # Member focus cams name the member between the song and the show tag ("Song MEMBER Focus [THE SHOW ...]").
    r"|[\w)]\s+focus(?:t|\s*cam)?\s*\["
    r"|\bkk\s*dance\b|ㅋㅋ\s*(?:dance|댄스)|\bself\s*pt\b|셀피티|\bhappy\s*stan\s*live\b|행덕\s*라이브|\bwaiting\s+live\b"
    r"|\d+\s*주\s*연속\s*1\s*위|챔피언\s*송"
    r")"),
    re.IGNORECASE,
)
_DANCE_BREAK_PRACTICE_RE = re.compile(_latin_edges(r"\bdance\s+break\s+practice\b"), re.IGNORECASE)
_FOCUS_ENCLOSED_RE = re.compile(
    _latin_edges(r"[\(\[]\s*([^\)\]]*?)\bfocus\.?(?:\s+(?:cam|ver\.?|version))?\s*[\)\]]"),
    re.IGNORECASE,
)
_FOCUS_UNENCLOSED_RE = re.compile(_latin_edges(
    r"(?:"
    r"#(?!full\b)\S+\s+focus\b"
    r"|\bfocus\s+on\s+ver\.?\s*#\S+"
    r"|(?:^|\|)\s*[^|\[\]]+\bfocus(?:\s*cam)?\b(?=\s*\||$)"
    r"|\b(?:m\s*countdown|inkigayo|music\s+core|music\s+bank|gayo|stage|showcase|encore)\b[^|()\[\]]*\bfocus\b(?=\s*(?:$|[|]))"
    r")"),
    re.IGNORECASE,
)

_PROMOTION_TYPES = re.compile(_latin_edges(
    r"코멘터리|리액션|응원법|\b(?:m\s*/\s*v|mv)\s*(?:보기|출연)"
    r"|\b(?:commentary|fanchant"
    r"|release\s+countdown|countdown\s+(?:clock|timer|calendar)"
    r"|poster\s+shooting|md\s*&\s*poster"
    r"|live\s+in\s+(?:[\w'-]+\s+){1,4}?behind)\b"),
    re.IGNORECASE,
)
_SINGLE_QUOTED = r"(?<!\w)['‘](?:[^'’\n]|(?<=\w)['’](?=\w))+?['’](?!\w)"
_DOUBLE_QUOTED = r'["“][^"”\n]+?["”]'
_QUOTED_TITLE = re.compile(rf"{_SINGLE_QUOTED}|{_DOUBLE_QUOTED}")
# Variant tags of an official choreography video; "(Full Cam Ver.)" names its wide shot,
# not a broadcast camera cut.
_CHOREOGRAPHY_VARIANT_TAG = re.compile(
    r"(\bchoreography\s+video)\s*\(\s*(?:응원법|fanchant)\s+ver\.?\s*\)"
    r"|(\b(?:dance\s+practice|choreography(?:\s+video)?))\s*\(\s*full\s*cam\s+ver\.?\s*\)",
    re.IGNORECASE,
)
_PIPE_SEPARATOR_RE = re.compile(r"[ㅣ｜]")
_ATTACH_ONLY_PIPE_SEPARATOR_RE = re.compile(r"[ㅣ｜│]")
_BTS_BEHIND_RE = re.compile(r"\(\s*bts\s*:", re.IGNORECASE)
_EPISODE_NUMBER_RE = re.compile(r"\bep(?:\.\s*|\s+)\d+\b", re.IGNORECASE)
_EXPLICIT_MV_RE = re.compile(
    r"(?:\bm\s*/\s*v\b|\bmv\b|\bmusic\s+video\b|\bofficial\s+video\b)",
    re.IGNORECASE,
)
_OFFICIAL_MV_RE = re.compile(r"\bofficial\s+(?:m\s*/\s*v|mv|music\s+video)\b", re.IGNORECASE)
_ORIGINAL_SONG_ATTRIBUTION_RE = re.compile(
    r"(?:\boriginal(?:\s+song)?\s+by\b|원곡\s*:?\s*)\s*([^()\[\]|]+)",
    re.IGNORECASE,
)
_ATTACH_ONLY_ORIGINAL_SONG_ATTRIBUTION_RE = re.compile(
    r"(?:\boriginal(?:\s+song)?\s+by\b\s*,?|원곡\s*:?\s*)\s*([^()\[\]|]+)",
    re.IGNORECASE,
)
_INLINE_ATTRIBUTION_RE = re.compile(r"(?:\boriginal(?:\s+song)?\s+by\b|원곡)", re.IGNORECASE)
_ATTACH_ONLY_INLINE_ATTRIBUTION_RE = re.compile(r"(?:\boriginal(?:\s+song)?\s+by\b\s*,?|원곡)", re.IGNORECASE)
_NAME_KEY_RE = re.compile(r"[\W_]+")
_MIRRORED_COVER_CONTEST = re.compile(r"\[mirrored\].*cover\s+contest", re.IGNORECASE)
_COVER_MARKERS = re.compile(
    r"(?:"
    r"\boriginal\s+song\b"
    r"|원곡"
    r"|\b(?:vocal|dance|song|band|piano|acoustic|drum|guitar|live|performance|choreography|stage|mv|m/v)\s+cover\b"
    r"|\bcover(?:ed)?\s+by\b"
    r"|\bby\s+[^()\[\]|]+\bcover\s+(?:m\s*/\s*v|mv|music\s+video)\b"
    r"|\bcover\s+(?:ver\.?|version|visualizer|project|contest)\b"
    r"|\bcover\s*\([^)]*(?:m\s*/\s*v|mv|music\s+video)"
    r"|(?:^|[\(\)\[\]\|])\s*cover(?:\s+(?:stage|dance|performance|video|clip|mv|m/v))?(?=\s*[\)\]\|.:+\(@]|$|\s+(?:practice|video|clip|ver\.?|version)\b)"
    r"|\bcover(?=\s*[\(\)\]\|.:#]|$)"
    r")",
    re.IGNORECASE,
)
_ATTACH_ONLY_COVER_MARKERS = re.compile(
    r"(?:"
    r"\boriginal(?:\s+song)?\s+by\b\s*,"
    r"|(?:^|[\(\)\[\]\|])\s*covers(?:\s+(?:stage|dance|performance|video|clip|mv|m/v))?(?=\s*[\)\]\|.:+\(@]|$|\s+(?:practice|video|clip|ver\.?|version)\b)"
    r"|\bcovers(?=\s*[\)\]\|.:]|$)"
    r"|(?:^|[\s\(\[\|])커버(?=\s*[\(\)\[\]\|.:]|$|영상|무대|댄스|보컬)"
    r")",
    re.IGNORECASE,
)
_INTRO_PLUS_MEDLEY = re.compile(r"\bintro\s*\+\s*\S", re.IGNORECASE)
_ATTACH_ONLY_INTRO_PLUS_MEDLEY = re.compile(r"\bintro\.?\s*\+\s*\S", re.IGNORECASE)
_QUOTED_PAIR_MEDLEY = re.compile(
    rf"(?:{_SINGLE_QUOTED}|{_DOUBLE_QUOTED})\s*(?:\+|&)\s*(?:{_SINGLE_QUOTED}|{_DOUBLE_QUOTED})"
)
_PAREN_RE = re.compile(r"\([^)]*\)")
_PLUS_ATTACHED_BRACKET_RE = re.compile(r"\+[\(\[][^\)\]]*[\)\]]")
_SPACED_PLUS_RE = re.compile(r"\S\s+\+\s+\S")
_UNSPACED_MEDLEY_PLUS_RE = re.compile(
    r"(?:[A-Za-z가-힣]{3,}[^\s+]*\+[A-Za-z가-힣]{2,}|[A-Za-z가-힣]{2,}\+[A-Za-z가-힣]{3,}|\)\+[A-Za-z가-힣]{2,})"
)
_NO1_PLUS_RE = re.compile(r"\+\s*no\.?\s*1\s+of\s+the\s+week\b", re.IGNORECASE)
_MEDLEY_TAIL_SPLIT_RE = re.compile(r"\s*[|｜ㅣ]\s*|\s+@")
_LATIN_TITLE_PART_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9\s\-'.!&]*")
_MV_OR_WITH_SLASH_RE = re.compile(r"\bm\s*/\s*v\b|\bw/", re.IGNORECASE)
_AWARD_SHOW_PRACTICE = re.compile(
    r"(?:"
    r"\b20\d\d\s+(?:(?:sbs|kbs|mbc)\s+)?(?:가요대전|가요대축제|가요대제전)\b"
    r"|\b(?:20\d\d\s+)?(?:mama\s+awards|sbs\s+가요대전|kbs\s+가요대축제|mbc\s+가요대제전)\b"
    r"|\b20\d\d\s+(?:mama|mma|aaa|gda|sma|kgma|tma)\b"
    r"|\b(?:mama|mma|aaa|gda|sma|kgma|tma)\s+20\d\d\b"
    r").*?\b(?:rehearsal|dance\s+practice|performance\s+practice)\b"
    r"|\b(?:rehearsal|dance\s+practice|performance\s+practice)\b.*?(?:"
    r"\b20\d\d\s+(?:mama|mma|aaa|gda|sma|kgma|tma)\b"
    r"|\b(?:mama|mma|aaa|gda|sma|kgma|tma)\s+20\d\d\b"
    r"|\bmama\s+awards\b"
    r")",
    re.IGNORECASE,
)
_NON_VOCAL_UNCONDITIONAL_RE = re.compile(_latin_edges(
    r"\bsm\s+jazz\s+trio\b"
    r"|\binstrumental\b"
    r"|[\(\[]\s*inst\.?(?:\s+(?:ver\.?|version))?\s*[\)\]]"
    r"|\binst\.?\s+ver(?:sion)?\b"
    r"|\binst\.(?=\s|[\)\]|]|$)"
    r"|\boff[\s-]vocal\b"
    r"|\bkaraoke\s+(?:live\s+)?ver(?:sion)?\b|노래방\s*버전"
    r"|[\(\[]\s*mr\s*[\)\]]|\bmr\s+(?:ver(?:sion)?\b|버전)|\bmr(?=\s*\||$)"
    r"|\b(?:piano|violin|cello|flute|harp|sax(?:ophone)?|guitar|drum|bass|organ|trumpet|clarinet)\s+solo\b"),
    re.IGNORECASE,
)
_NON_VOCAL_TAG_RE = re.compile(
    r"(?:\bsm\s+classics\b|\bsm\s+jazz\s+trio\b|서울시향|교향악단|필하모닉"
    r"|\boff[\s-]vocal\b|\bkaraoke\s+ver(?:sion)?\b|노래방\s*버전)",
    re.IGNORECASE,
)
_CLASSICAL_ENSEMBLE = (
    r"(?:philharmonic(?:\s+orchestra)?|(?:symphony|chamber)\s+orchestra"
    r"|(?:piano|string|wind|brass)\s+quintet|string\s+quartet)"
)
_CLASSICAL_ENSEMBLE_RE = re.compile(
    _latin_edges(rf"\bsm\s+classics\b|서울시향|교향악단|필하모닉|\b{_CLASSICAL_ENSEMBLE}\b"),
    re.IGNORECASE,
)
_ENSEMBLE_ACCOMPANIMENT_RE = re.compile(
    _latin_edges(rf"\bwith\s+(?:[\w'.-]+\s+){{0,3}}?(?:{_CLASSICAL_ENSEMBLE}|orchestra)\b"),
    re.IGNORECASE,
)
_ORCHESTRA_VER_RE = re.compile(
    _latin_edges(r"\borchestra(?:l)?\s+ver(?:sion)?\b|오케스트라\s*버전"),
    re.IGNORECASE,
)
_ORCHESTRA_NAME_RE = re.compile(_latin_edges(r"\b(?:orchestra|symphony)\b|오케스트라"), re.IGNORECASE)
_BILLING_END_RE = re.compile(rf"{_QUOTED_TITLE.pattern}|\s+[-–|]\s+")
_BILLING_SEPARATOR_RE = re.compile(r"\s+x\s+|,\s+", re.IGNORECASE)
# The Seoul Philharmonic's SM STATION releases credit Inyoung Park for orchestral arrangement.
_ORCHESTRA_ARRANGER_BILLING_RE = re.compile(r"(?:\[station\]\s*)?서울시향\s+x\s+박인영", re.IGNORECASE)
_AI_MUSIC_MARKER_RE = re.compile(_latin_edges(
    r"(?:\b(?:suno|udio)\b|\bai\s+(?:m\s*/\s*v|mv|music(?:\s+video)?)\b|\b(?:m\s*/\s*v|mv)\s+ai\b"
    r"|\bai\s*(?:뮤직비디오|뮤비|음악)|생성형\s*ai|(?<![가-힣])수노(?![가-힣]))"),
    re.IGNORECASE,
)
_AI_MUSIC_DESC_RE = re.compile(
    r"(?:\b(?:made\s+with\s+(?:suno|udio)|generated\s+(?:with|by)\s+(?:suno|udio)"
    r"|suno\.com|suno\s+ai|udio\s+ai)\b|수노\s*\(\s*suno\s*\)|suno\s*(?:으로|로)\s*만든)",
    re.IGNORECASE,
)


# Official MV duration window: 90 s (short singles) -> 720 s (extended cuts).
# Anything shorter is a teaser/clip; longer is a live set or compilation.
MIN_DURATION = 90
MAX_DURATION = 720


# Upload types where the song itself is the content, rather than something
# about the song. A title must name one of these to be catalogued.
#
# This allowlist favors precision over recall. A blocklist can only reject
# what it has been taught to name, and label channels invent new
# promotional formats constantly - measured on a real registry, titles
# carrying no recognised type marker are mostly non-song content (vlogs,
# photo-shoot sketches, album intros, variety segments, concert clips).
#
# Trade-off: genuine uploads that announce no type are also rejected,
# losing bare "Artist - Song" titles and numbered album-track uploads
# like "01. REBEL HEART". Roughly half of short unmarked titles are of
# that kind. Widen this pattern to accept more of those.
_LIVE_FORMAT_PATTERN = r"\blive\s+(?:ver\b\.?|version\b|session\b|video\b)"
_THIRD_PARTY_PERF_RE = re.compile(
    r"(?:"
    r"(?:\[\s*be\s+original\s*\]|\|\s*be\s+original\b)"
    r"|\bstudio\s+choom\s+original\b"
    r"|\bmove\s+to\s+performance\b"
    r"|\bmove\s+rec(?:\.(?!\w)|\b)"
    r"|(?:\[\s*be\s+basic\s*\]|\|\s*be\s+basic\b)"
    r"|(?:\[\s*(?:suit\s+dance|수트\s*댄스)\s*\]|\|\s*(?:suit\s+dance|수트\s*댄스)\b)"
    r"|\b1thekillpo\b|원더킬포"
    r"|\bgap\s+crush\b|내돌의\s*온도차"
    r"|(?:\[\s*on\s+the\s+spot\s*\]|\|\s*on\s+the\s+spot\b)"
    r"|\bdance\s+society\b"
    r"|(?:\[\s*(?:relay\s+dance|릴레이\s*댄스)\s*\]|\|\s*(?:relay\s+dance|릴레이\s*댄스)\b)"
    r"|\bperformance\s*37\b"
    r")",
    re.IGNORECASE,
)
_THIRD_PARTY_LIVE_PATTERN = (
    r"\bband\s+live\b"
    r"|(?:\[\s*it'?s\s+(?:k-?pop\s+)?live[^\]]*\]|\|\s*it'?s\s+(?:k-?pop\s+)?live\b)"
    r"|\bdingo\s+live\b|딩고\s*라이브"
    r"|\bsero\s+live\b|세로\s*라이브"
    r"|(?:\[\s*o['’]?clock\s*\]|\|\s*o['’]?clock\b)|오클락\s*\)\s*\|\s*(?:딩고\s*뮤직|dingo\s+music)"
    r"|\bmoving\s+voices\b|무빙\s*보이스"
    r"|(?:\[\s*texted\s*\]|\|\s*texted\b)"
    r"|\bdancear\b|댄스이어"
)
_THIRD_PARTY_LIVE_RE = re.compile(rf"(?:{_THIRD_PARTY_LIVE_PATTERN})", re.IGNORECASE)
_SPECIAL_CLIP_RE = re.compile(r"(?:\bspecial\s+clip\b|스페셜\s*클립)", re.IGNORECASE)
_LIVE_STAGE_MARKER_RE = re.compile(
    r"(?:"
    r"[\(\[]\s*live(?:\s+(?:ver\.?|version|clip|stage|session|performance|video))?\s*[\)\]]"
    r"|(?:^|\|)\s*live\s*(?:\||$)"
    r"|\blive\s+(?:ver\.?|version|clip|stage|session|performance|video)\b"
    r"|\b(?:band|acoustic|studio|vocal)\s+live\b"
    r"|라이브(?=\s*(?:$|[|(\[)\]🎤🎵🎶]|ver|버전|클립|무대|영상|퍼포먼스|세션))"
    r")",
    re.IGNORECASE,
)
_PERF_CUE_RE = re.compile(r"(?:\bperformance\b|퍼포먼스)", re.IGNORECASE)
_BROADCAST_EPISODE_PREFIX_RE = re.compile(
    r"(?:\b(?:m\s*countdown|music\s*bank|show!?\s*music\s*core|inkigayo)\b|엠카운트다운)"
    r"(?:\s+\d{2,6}(?:[/.]\d{2}){0,2})?\s*$",
    re.IGNORECASE,
)
_BASELINE_BROADCAST_STAGE_PATTERN = (
    r"\b(?:sbs\s+inkigayo|m\s*countdown|show!?\s*music\s+core"
    r"|sbs\s+gayo\s+daejun|music\s+blood|mnet\s+k-?con)\b"
    r"|\bcdtv\s+live!\s*live!(?!\w)"
)
_EXTRA_BROADCAST_STAGE_PATTERN = (
    r"[\(\[]\s*the\s+seasons\b[^\)\]]*[\)\]]"
    r"|[\(\[]\s*(?:(?:20\d{2}|kbs2?)\s+)?music\s+bank(?:\s+\d+)?\s*[\)\]]"
    r"|[\(\[]\s*(?:뮤직뱅크(?:\s*/\s*music\s+bank)?|골든\s*웨이브|golden\s+wave"
    r"|인기가요(?:\s*\d{6})?|쇼!?\s*음악중심|(?:mbc\s+)?음악중심(?:\s*\d+)?)\s*[\)\]]"
    r"|(?:^|\s)@\s*(?:(?:jtbc\s+)?k-?909|(?:kbs2?\s+)?music\s*bank"
    r"|(?:mbc\s+)?(?:show!?\s*)?music\s*core|(?:sbs\s+)?inkigayo)\b"
    r"|(?:^|\s)@\s*(?:뮤직뱅크|인기가요|쇼!?\s*음악중심|음악중심|가요대(?:전|축제|제전))"
    r"|\b(?:\d{4,6}\s+)?(?:(?:kbs2?\s+)?music\s+bank|(?:mbc\s+)?music\s+core"
    r"|(?:sbs|kbs|mbc)\s+gayo(?:\s+dae(?:jun|chukje|jejeon|jejun))?)\b"
    r"(?!\s*(?:ver\.?|version|behind|backstage|playlist|k-?chart|gfj|global\s+festival))"
    r"|\b\d{4}\s+inkigayo\b"
    r"|\b(?:kbs2?\s+뮤직뱅크|sbs\s+인기가요)\b"
)
_ATTACH_ONLY_EXTRA_BROADCAST_STAGE_PATTERN = (
    r"[\(\[]\s*더\s*시즌즈[^\)\]]*[\)\]]"
    r"|[\(\[]\s*#?20\d{2}\s*mama(?:\s+in\s+[^\)\]]+)?\s*[\)\]]"
    r"|[\(\[]\s*(?:(?:20\d{2}|kbs2?)\s+)?musicbank(?:\s+\d+)?\s*[\)\]]"
    r"|[\(\[]\s*(?:(?:20\d{2}|mbc)\s+)?show!?\s*music\s*core\s*[\)\]]"
    r"|[\(\[]\s*(?:뮤직뱅크[^\)\]]*|(?:20\d{2}\s+)?(?:sbs|kbs|mbc)\s+가요대(?:전|축제|제전))\s*[\)\]]"
    r"|(?:^|\s)@\s*popular\s+song\s+inkigayo\b"
    r"|\bshow!?\s*musiccore\b"
    r"|\bshow!?\s*music\s*core\s+\d{6,8}\b"
    r"|\b(?:\d{4,6}\s+)?(?:(?:kbs2?\s+)?musicbank|(?:mbc\s+)?musiccore)\b"
    r"(?!\s*(?:ver\.?|version|behind|backstage|playlist|k-?chart|gfj|global\s+festival))"
    r"|\|\s*(?:sbs|kbs|mbc|mnet)\s*\d{6}\s*방송"
    r"|\bone\s+take\s+stage\b"
    r"|\bcomeback\s*show\b"
    r"|#엠카운트다운"
)
_BROADCAST_STAGE_PATTERN = rf"(?:{_BASELINE_BROADCAST_STAGE_PATTERN}|{_EXTRA_BROADCAST_STAGE_PATTERN})"
_ATTACH_ONLY_EXTRA_COMBINED_PATTERN = (
    rf"(?:{_EXTRA_BROADCAST_STAGE_PATTERN}|{_ATTACH_ONLY_EXTRA_BROADCAST_STAGE_PATTERN})"
)
_ATTACH_ONLY_BROADCAST_STAGE_PATTERN = (
    rf"(?:{_BROADCAST_STAGE_PATTERN}|{_ATTACH_ONLY_EXTRA_BROADCAST_STAGE_PATTERN})"
)
_AWARD_SHOW_WORD = r"(?:\bawards?\b|어워즈|어워드|시상식|축하\s*공연)"
_AWARD_SHOW_BRACKET_PATTERN = (
    rf"[\(\[](?![^\)\]]*\bver(?:sion)?\b)(?!\s*(?:feat|ft|with|prod)\b)[^\)\]]*{_AWARD_SHOW_WORD}[^\)\]]*[\)\]]"
)
# "'Song' at <Event>": one quoted title, then "at" and a named place or event.
# A lowercase word other than "the" after "at" reads as prose ("at my new home").
_AT_EVENT_PATTERN = r"(?:(?<=['’\"”])|^)\s+at\s+(?=(?-i:the\s|[^\sa-z|#]))"
_CONCERT_TOUR_STAGE_PATTERN = (
    r"\b(?:japan\s+dome\s+tour|world\s+tour\s+in|(?:dome|arena)\s+tour\s+\d{4}|live\s+concert)\b"
    r"|(?:^|\s)@\s*(?:[^|()\[\]#]{0,60}?[\s-])?(?:"
    r"tokyo\s+dome|seoul\s+plaza|lollapalooza|coachella"
    r"|muster|proof|gntm|0xfesta|comeback\s+showcase"
    r"|university|festival|weverse\s+con|waterbomb|summer\s+sonic"
    r"|(?:mama\s+)?awards?|mma|gda|mama"
    r"|(?:(?:sbs|kbs|mbc)\s+)?gayo(?:\s+dae\w+)?"
    r"|arena|dome|stadium"
    r")\b"
    r"|(?:^|\s)@\s*[^|()\[\]#]{0,40}?(?:대학교|페스티벌|워터밤|가요대(?:전|축제|제전)|시상식|어워즈|어워드)"
    rf"|{_AWARD_SHOW_BRACKET_PATTERN}"
    rf"|{_AT_EVENT_PATTERN}"
)
_BASELINE_BROADCAST_STAGE_RE = re.compile(_BASELINE_BROADCAST_STAGE_PATTERN, re.IGNORECASE)
_EXTRA_BROADCAST_STAGE_RE = re.compile(_EXTRA_BROADCAST_STAGE_PATTERN, re.IGNORECASE)
_BROADCAST_STAGE_RE = re.compile(_BROADCAST_STAGE_PATTERN, re.IGNORECASE)
_ATTACH_ONLY_EXTRA_BROADCAST_STAGE_RE = re.compile(_ATTACH_ONLY_EXTRA_COMBINED_PATTERN, re.IGNORECASE)
_ATTACH_ONLY_BROADCAST_STAGE_RE = re.compile(_ATTACH_ONLY_BROADCAST_STAGE_PATTERN, re.IGNORECASE)
_CONCERT_TOUR_STAGE_RE = re.compile(_CONCERT_TOUR_STAGE_PATTERN, re.IGNORECASE)
_VENUE_NON_STAGE_RE = re.compile(
    r"(?:\brehearsal\b|리허설|\bred\s*carpet\b|레드\s*카펫|\bbackstage\b|백스테이지"
    r"|\bacceptance\s+speech\b|수상\s*소감"
    r"|풀\s*영상|\bfull\s+(?:show|broadcast)\b|\bpart\.?\s*\d+\b|\d부)",
    re.IGNORECASE,
)
_AT_EVENT_RE = re.compile(_AT_EVENT_PATTERN, re.IGNORECASE)
_AWARD_SHOW_WORD_RE = re.compile(_AWARD_SHOW_WORD, re.IGNORECASE)
_AWARD_SHOW_BRACKET_RE = re.compile(_AWARD_SHOW_BRACKET_PATTERN, re.IGNORECASE)
# English sentence words before the quote mark prose ("JISOO honored with the 'Award' at ..."),
# not an artist billing. Lowercase artist names ("aespa", "wave to earth") carry none of them.
_PROSE_BEFORE_QUOTE_RE = re.compile(
    r"(?-i:\b(?:the|a|an|my|your|his|her|our|their|is|are|was|were|be|been|for|if|what|when|how|who)\b"
    r"|\b[a-z]{2,}(?:ing|ed)\b)",
    re.IGNORECASE,
)
_LIVE_SESSION_SERIES_RE = re.compile(
    r"\brecord\s+delivery\b|레코드\s*딜리버리|\bself[\s-]*recording\b|셀프\s*레코딩",
    re.IGNORECASE,
)
_SPECIAL_STAGE_TAG_RE = re.compile(
    r"^\s*\[\s*special(?:\s+stage)?(?:\s*[^\w\s\[\]]+)?\s*\]",
    re.IGNORECASE,
)
_STAGE_COVER_PAREN_RE = re.compile(r"\(([^()]+)\)\s*$")
_STAGE_ALLOWED_PAREN_RE = re.compile(
    r"(?:\b(?:ver(?:sion)?\.?|feat\.?|ft\.?|with|prod\.?|remix|mix|ost|live|band|acoustic"
    r"|solo|intro|outro|english|korean|japanese|chinese|eng|kor|jpn|full|short|clean|explicit|edit|remaster\w*)\b"
    r"|버[전젼])",
    re.IGNORECASE,
)
_HANGUL_CHAR_RE = re.compile(r"[가-힣]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")
_SHOW_OR_TOUR_RE = re.compile(
    rf"(?:{_BROADCAST_STAGE_PATTERN}|{_CONCERT_TOUR_STAGE_PATTERN})",
    re.IGNORECASE,
)
_ATTACH_ONLY_SHOW_OR_TOUR_RE = re.compile(
    rf"(?:{_ATTACH_ONLY_BROADCAST_STAGE_PATTERN}|{_CONCERT_TOUR_STAGE_PATTERN})",
    re.IGNORECASE,
)
_BROADCAST_DATE_SHOW_RE = re.compile(
    r"\b\d{4}(?:\d{2})?[\s_]+(?:sbs\s+inkigayo|m\s*countdown|show!?\s*music\s+core"
    r"|sbs\s+gayo\s+daejun|mnet\s+k-?con)\b",
    re.IGNORECASE,
)
_LEADING_BRACKET_PREFIX_RE = re.compile(r"^(?:\[[^\]]*\]\s*)+")
_DATE_RANGE_END_RE = re.compile(r"(?:\d{4}[./]\d{1,2}[./]\d{1,2}|\d{1,2}[./]\d{1,2})(?:\.[A-Z]{3})?$", re.IGNORECASE)
_DATE_RANGE_START_RE = re.compile(r"^\d{1,2}(?:[./]\d{1,2})?(?:\.[A-Z]{3})?(?:\s|/|$)", re.IGNORECASE)
_TOUR_NAME_BEFORE_QUOTE_RE = re.compile(r"\b(?:world|dome|arena|asia|live|concert)\s+tour\s*$", re.IGNORECASE)
_PROSE_AFTER_QUOTE_RE = re.compile(r"[!?]|(?:[가-힣]{2,}\s+){2,}[가-힣]+")
_K909_ENG_TALK_RE = re.compile(r"^\s*\[\s*eng\s*\]", re.IGNORECASE)
_NO_SONG_BETWEEN_RE = re.compile(
    r"^(?:\d{4}|\d+(?:st|nd|rd|th)|(?:20\d{2}\s+)?(?:sbs|kbs2?|mbc|mnet|jtbc4?))$",
    re.IGNORECASE,
)
_STAGE_TAIL_SPLIT_RE = re.compile(r"\s*[|｜ㅣ]\s*|\s+@")
_TRACK_NUM_RE = re.compile(r"\[\s*track\s*#?\d+\b", re.IGNORECASE)
_HASHTAG_RE = re.compile(r"#\S+")
_ATTACH_ONLY_HASHTAG_RE = re.compile(r"(?<!\[)#(?!엠카운트다운\b)\S+")
_SPACED_DASH_RE = re.compile(r"\s+[-–]\s+")
# Whole-title shapes of official single-song stages whose show name is not a
# broadcast pattern above. Each is anchored at both ends, so an unknown leading
# tag or segment name fails closed. ` l ` and `┃` are separators only here.
_SHOW_SEP = r"(?:\s+l\s+|\s*[|┃]\s*)"
_ANCHORED_STAGE_RES = (
    re.compile(
        r"^(?:\[\s*(?:comeback|(?:solo\s+)?hot\s+debut|최초\s*공개)\s*\]\s*)?"
        r"(?P<billing>[^|┃\[\]]+?\s[-–]\s[^|┃\[\]]+?)"
        rf"{_SHOW_SEP}#?(?:show\s*champion|쇼챔피언){_SHOW_SEP}ep\.?\s*\d+"
        rf"(?:{_SHOW_SEP}(?:\d{{6}}|\d{{1,2}}/\d{{1,2}}/\d{{2}}))?\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?!\([^)]*\bver\b)(?P<artist>[^,|\[\]]+?),\s*(?P<song>[^|\[\]]+?)\s*"
        r"\[\s*(?:the\s*show|더\s*쇼)\s+\d{6}\s*\](?:\s*uhd)?\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?P<song>[^|\[\]]+?)\s[-–]\s(?P<artist>[^|\[\]]+?)\s*\[\s*the\s*show\s*\]\s*"
        r"(?:\d{6}\s*방송|broadcast\s+on\s+\d{1,2}/\d{1,2}/\d{2}|\d{1,2}/\d{1,2}/\d{2}\s+broadcast)\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?P<artist>[^|\[\]〈〉]+?)\s+축하\s*공연\s*〈\s*♬\s*(?P<song>[^〈〉]+?)\s*〉\s*"
        rf"\[[^\[\]]*{_AWARD_SHOW_WORD}[^\[\]]*\](?:\s*\|\s*(?:kbs|sbs|mbc)\s*\d{{6}}\s*방송)?\s*$",
        re.IGNORECASE,
    ),
)

_BASE_ALLOWED_TYPES_PATTERN = (
    r"\bm\s*/\s*v\b|\bmv\b"
    r"|music\s+video|official\s+video"
    r"|dance\s+practice|dance\s+version|choreograph"
    r"|lyric"
    r"|encore"
    # Live formats are included because encore stages are - a single-song
    # live clip has the song as its focal point just as a studio cut does.
    # Full concert films don't slip in behind this: MAX_DURATION rejects
    # them, and recap/highlight edits are named in BLOCKLIST.
    #
    # "live at/from/in ..." catches award-show and broadcast performance
    # titles ("Live at the 68th Annual Grammy Awards", "live from 2024 MAMA
    # AWARDS") that name a venue/event rather than the word "clip" or
    # "performance" itself. Bare "live" or "live on" isn't matched - that
    # would catch livestreams ("Live On YouTube") and "Live Q&A".
    r"|performance|\bstage\b|live\s+clip|live\s+(?:at|from|in)\b"
    r"|visualizer"          # static/looping visual, but the song is the content
    r"|official\s+audio|\baudio\b"
    rf"|{_RELEASE_MV_PATTERN}|{_VISUAL_ARTWORK_PATTERN}|{_STUDIO_RECORDING_PATTERN}"
)
ALLOWED_TYPES = re.compile(
    rf"({_BASE_ALLOWED_TYPES_PATTERN}|\bdance\s+video\b|{_LIVE_FORMAT_PATTERN})",
    re.IGNORECASE,
)


# "Special Video" also labels greetings, fan-club notices, and event clips,
# so it admits a title only when the title quotes a song.
_SPECIAL_RELEASE_RE = re.compile(_SPECIAL_RELEASE_PATTERN, re.IGNORECASE)
_SPECIAL_NON_SONG_RE = re.compile(
    r"(?:\bgreetings?\b|\bmessages?\b|\brecruit\w*|\banniversary\b|\bevent\b|\basmr\b"
    r"|\bexhibition\b|\bpop[\s-]?up\b|\bphoto\s*book\b|\bto\.\s*\w|\bcomeback\b|\bcheck\s+it\s+out\b"
    r"|인사|응원|모집|이벤트|기념일|사주|관상|인터뷰|같이\s*들어요|만들기|그리다)",
    re.IGNORECASE,
)
# A quoted "Artist - Song" names another act's song.
_QUOTED_BILLED_SONG_RE = re.compile(r"['‘\"“][^'’\"”\n]+?\s[-–]\s[^'’\"”\n]+?['’\"”]")


def _is_special_release(norm: str) -> bool:
    spaced = _space_underscores(norm)
    if not _SPECIAL_RELEASE_RE.search(spaced):
        return False
    unquoted = _QUOTED_TITLE.sub(" ", spaced)
    if _SPECIAL_NON_SONG_RE.search(unquoted) or _QUOTED_BILLED_SONG_RE.search(spaced):
        return False
    return bool(_QUOTED_TITLE.search(spaced))


def _space_underscores(text: str) -> str:
    # Keep underscores inside standalone hashtags intact so tags like #MEGA_STAGE
    # do not match format words.
    return _NON_HASH_UNDERSCORE_RE.sub(
        lambda match: match.group(0) if "#" in match.group(0) else " ",
        text,
    )


def _is_special_stage_cover_attribution(spaced: str, song_text: str) -> bool:
    if not (_SPECIAL_STAGE_TAG_RE.match(spaced) or _AWARD_SHOW_BRACKET_RE.search(spaced)):
        return False
    match = _STAGE_COVER_PAREN_RE.search(song_text)
    if not match:
        return False
    prefix = song_text[:match.start()].strip()
    inner = match.group(1).strip()
    if not prefix or not inner or _STAGE_ALLOWED_PAREN_RE.search(inner):
        return False
    bilingual = (
        bool(_HANGUL_CHAR_RE.search(prefix)) != bool(_HANGUL_CHAR_RE.search(inner))
        and bool(_LATIN_CHAR_RE.search(prefix)) != bool(_LATIN_CHAR_RE.search(inner))
    )
    return not bilingual


def anchored_stage_billing(title: str) -> str | None:
    """Return "ARTIST - Song" from a whole-title stage shape, or None."""
    text = normalize_text(title).strip()
    for shape in _ANCHORED_STAGE_RES:
        match = shape.match(text)
        if match is None:
            continue
        if "billing" in match.groupdict():
            return match.group("billing").strip()
        song = match.group("song").strip()
        if _is_special_stage_cover_attribution(text, song):
            return None
        return f"{match.group('artist').strip()} - {song}"
    return None


def _matches_show_or_tour_stage(norm: str, *, attach_only: bool = False) -> bool:
    if attach_only and anchored_stage_billing(norm):
        return True
    hashtag_re = _ATTACH_ONLY_HASHTAG_RE if attach_only else _HASHTAG_RE
    show_or_tour_re = _ATTACH_ONLY_SHOW_OR_TOUR_RE if attach_only else _SHOW_OR_TOUR_RE
    broadcast_re = _ATTACH_ONLY_BROADCAST_STAGE_RE if attach_only else _BROADCAST_STAGE_RE
    no_hashtags = hashtag_re.sub(" ", norm)
    spaced = no_hashtags.replace("_", " ")
    show_match = show_or_tour_re.search(spaced)
    if show_match is None:
        return False
    venue_match = bool(
        _CONCERT_TOUR_STAGE_RE.search(show_match.group(0))
        or _CONCERT_TOUR_STAGE_RE.match(spaced, show_match.start())
    )
    if venue_match and _VENUE_NON_STAGE_RE.search(_QUOTED_TITLE.sub(" ", spaced)):
        return False
    at_event = bool(_AT_EVENT_RE.match(spaced, show_match.start()))
    if _BROADCAST_DATE_SHOW_RE.search(spaced) or _TRACK_NUM_RE.search(norm):
        return True
    if re.search(r"k-?909", show_match.group(0), re.IGNORECASE) and _K909_ENG_TALK_RE.match(spaced):
        return False

    lead_match = _LEADING_BRACKET_PREFIX_RE.match(spaced)
    if lead_match and show_match.end() <= lead_match.end():
        song_region = _STAGE_TAIL_SPLIT_RE.split(spaced[lead_match.end():], maxsplit=1)[0]
        song_region_raw = _STAGE_TAIL_SPLIT_RE.split(no_hashtags[lead_match.end():], maxsplit=1)[0]
    else:
        song_region = spaced[:show_match.start()]
        song_region_raw = no_hashtags[:show_match.start()]

    for quoted in _QUOTED_TITLE.finditer(song_region_raw):
        before_quote = song_region[:quoted.start()].strip()
        after_quote = song_region[quoted.end():].strip()
        if "@" in before_quote or _TOUR_NAME_BEFORE_QUOTE_RE.search(before_quote):
            continue
        if re.search(r"[!?]", before_quote) or _PROSE_AFTER_QUOTE_RE.search(after_quote):
            continue
        if at_event and (after_quote or _PROSE_BEFORE_QUOTE_RE.search(before_quote)):
            continue
        if show_or_tour_re.search(quoted.group(0)[1:-1].replace("_", " ")):
            continue
        if _is_special_stage_cover_attribution(spaced, quoted.group(0)[1:-1].strip()):
            continue
        return True
    dash = _SPACED_DASH_RE.search(song_region)
    if dash is not None and not at_event:
        before = song_region[:dash.start()].strip()
        between = song_region[dash.end():].strip(" ()[]|@'\"‘’“”")
        between_raw = song_region[dash.end():].strip(" |@'\"‘’“”")
        allow_punct_before = attach_only and bool(broadcast_re.search(show_match.group(0)))
        if (
            before
            and between
            and between.lower() != before.lower()
            and not _NO_SONG_BETWEEN_RE.fullmatch(between)
            and not _AWARD_SHOW_WORD_RE.search(between)
            and not _DATE_RANGE_END_RE.search(before)
            and not _DATE_RANGE_START_RE.search(between)
            and not show_or_tour_re.search(before)
            and (not re.search(r"[?!]\s*$", before) or allow_punct_before)
            and not _is_special_stage_cover_attribution(spaced, between_raw)
        ):
            return True
    return False


def _has_non_broadcast_episode(norm: str, *, attach_only: bool = False) -> bool:
    if attach_only and anchored_stage_billing(norm):
        return False
    broadcast_re = _ATTACH_ONLY_BROADCAST_STAGE_RE if attach_only else _BROADCAST_STAGE_RE
    for match in _EPISODE_NUMBER_RE.finditer(norm):
        inside_broadcast_tag = False
        for seg in _BRACKETED_SEGMENT_RE.finditer(norm):
            if seg.start() <= match.start() and match.end() <= seg.end():
                if broadcast_re.search(seg.group(0).replace("_", " ")):
                    inside_broadcast_tag = True
                    break
        if inside_broadcast_tag:
            continue
        if attach_only:
            prefix = norm[max(0, match.start() - 40):match.start()].replace("_", " ")
            if _BROADCAST_EPISODE_PREFIX_RE.search(prefix):
                continue
        return True
    return False


def _is_special_clip_perf(text: str) -> bool:
    return bool(_SPECIAL_CLIP_RE.search(text) and _PERF_CUE_RE.search(text))


def _is_special_clip_live(text: str) -> bool:
    return bool(
        _SPECIAL_CLIP_RE.search(text)
        and _LIVE_STAGE_MARKER_RE.search(text)
        and not _PERF_CUE_RE.search(text)
    )


def _is_third_party_series(norm: str) -> bool:
    piped = _ATTACH_ONLY_PIPE_SEPARATOR_RE.sub(" | ", norm)
    spaced = _space_underscores(piped)
    return bool(
        _THIRD_PARTY_PERF_RE.search(spaced)
        or _THIRD_PARTY_LIVE_RE.search(spaced)
        or _is_special_clip_perf(spaced)
        or _is_special_clip_live(spaced)
    )


def _has_allowed_type(norm: str, *, attach_only: bool = False) -> bool:
    if _LIVE_SESSION_SERIES_RE.search(_space_underscores(norm)):
        return True
    if not attach_only:
        return bool(
            ALLOWED_TYPES.search(_space_underscores(norm))
            or _is_special_release(norm)
            or _matches_show_or_tour_stage(norm)
        )
    piped = _ATTACH_ONLY_PIPE_SEPARATOR_RE.sub(" | ", norm)
    return bool(
        ALLOWED_TYPES.search(_space_underscores(piped))
        or _is_third_party_series(piped)
        or _matches_show_or_tour_stage(piped, attach_only=True)
    )


def is_attach_only_stage(title: str, *, attach_only: bool = False) -> bool:
    """Return True when a title is admitted only through extended broadcast, performance-series, or venue patterns."""
    norm, format_text = _prepare_title(title, attach_only=attach_only)
    if _LIVE_SESSION_SERIES_RE.search(_space_underscores(norm)):
        return _classify_kind(norm, format_text, attach_only=attach_only) != "mv"
    if not attach_only:
        if ALLOWED_TYPES.search(_space_underscores(norm)):
            kind = _classify_kind(norm, format_text)
            return kind != "mv" and bool(_EPISODE_NUMBER_RE.search(norm)) and not _has_non_broadcast_episode(norm)
        if not _matches_show_or_tour_stage(norm):
            return False
        spaced = _HASHTAG_RE.sub(" ", norm).replace("_", " ")
        if _BROADCAST_DATE_SHOW_RE.search(spaced) or _TRACK_NUM_RE.search(norm):
            return False
        return not (_BASELINE_BROADCAST_STAGE_RE.search(spaced) and not _EXTRA_BROADCAST_STAGE_RE.search(spaced))
    kind = _classify_kind(norm, format_text, attach_only=True)
    if kind == "mv":
        return False
    if _is_third_party_series(norm):
        return True
    if _EPISODE_NUMBER_RE.search(norm) and not _has_non_broadcast_episode(norm, attach_only=True):
        return True
    spaced = _ATTACH_ONLY_HASHTAG_RE.sub(" ", norm).replace("_", " ")
    if ALLOWED_TYPES.search(_space_underscores(norm)):
        return bool(_ATTACH_ONLY_EXTRA_BROADCAST_STAGE_RE.search(spaced))
    if not _matches_show_or_tour_stage(norm, attach_only=True):
        return False
    if _BROADCAST_DATE_SHOW_RE.search(spaced) or _TRACK_NUM_RE.search(norm):
        return False
    return not (
        _BASELINE_BROADCAST_STAGE_RE.search(spaced)
        and not _ATTACH_ONLY_EXTRA_BROADCAST_STAGE_RE.search(spaced)
    )


def _is_medley_title(title: str, *, stage_path: bool = False, attach_only: bool = False) -> bool:
    intro_re = _ATTACH_ONLY_INTRO_PLUS_MEDLEY if attach_only else _INTRO_PLUS_MEDLEY
    if intro_re.search(title) or _QUOTED_PAIR_MEDLEY.search(title):
        return True
    # Strip parenthetical subtitles/event names so titles like 'Sherlock (Clue + Note)' stay intact.
    protected = _PLUS_ATTACHED_BRACKET_RE.sub("+X", title)
    unparenthesized = _PAREN_RE.sub(" ", protected)
    for match in _QUOTED_TITLE.finditer(unparenthesized):
        inner = match.group(0)[1:-1]
        if "/" in inner and " / " not in inner and not _MV_OR_WITH_SLASH_RE.search(inner):
            slash_parts = [part.strip() for part in inner.split("/")]
            if (
                len(slash_parts) >= 2
                and all(len(part) >= 5 and _LATIN_TITLE_PART_RE.fullmatch(part) for part in slash_parts)
                and all((" " in part or "-" in part) for part in slash_parts)
            ):
                return True
        if "+" not in inner or "=" in inner:
            continue
        if _SPACED_PLUS_RE.search(inner):
            return True
        parts = [part.strip() for part in inner.split("+")]
        if len(parts) >= 2 and all(len(part) >= 2 for part in parts) and (
            len(parts) >= 3 or any(" " in part for part in parts)
        ):
            return True
    if stage_path or (attach_only and not _QUOTED_TITLE.search(title)):
        unbracketed = _NO1_PLUS_RE.sub(" ", _BRACKETED_SEGMENT_RE.sub(" ", unparenthesized))
        if "=" not in unbracketed:
            song_head = _MEDLEY_TAIL_SPLIT_RE.split(unbracketed, maxsplit=1)[0]
            if _SPACED_PLUS_RE.search(song_head) or (attach_only and _UNSPACED_MEDLEY_PLUS_RE.search(song_head)):
                return True
    return False


def _strip_self_attribution(text: str, channel_name: str | None, *, attach_only: bool = False) -> str:
    if not channel_name:
        return text
    channel_key = _NAME_KEY_RE.sub("", normalize_text(channel_name)).lower()
    if not channel_key:
        return text

    def replace(match):
        attributed_key = _NAME_KEY_RE.sub("", match.group(1)).lower()
        return "" if attributed_key == channel_key else match.group(0)

    attr_re = _ATTACH_ONLY_ORIGINAL_SONG_ATTRIBUTION_RE if attach_only else _ORIGINAL_SONG_ATTRIBUTION_RE
    return attr_re.sub(replace, text)


def _prepare_title(title: str, *, attach_only: bool = False) -> tuple[str, str]:
    pipe_re = _ATTACH_ONLY_PIPE_SEPARATOR_RE if attach_only else _PIPE_SEPARATOR_RE
    broadcast_re = _ATTACH_ONLY_BROADCAST_STAGE_RE if attach_only else _BROADCAST_STAGE_RE
    show_or_tour_re = _ATTACH_ONLY_SHOW_OR_TOUR_RE if attach_only else _SHOW_OR_TOUR_RE
    hashtag_re = _ATTACH_ONLY_HASHTAG_RE if attach_only else _HASHTAG_RE
    norm = pipe_re.sub(" | ", normalize_text(title))
    lead_match = _LEADING_BRACKET_PREFIX_RE.match(norm)
    has_leading_broadcast = bool(
        lead_match and broadcast_re.search(lead_match.group(0).replace("_", " "))
    )

    def mask_song_title(match):
        tail = norm[match.end():]
        inner_spaced = match.group(0)[1:-1].replace("_", " ")
        if ALLOWED_TYPES.search(tail.replace("_", " ")) or _LIVE_SESSION_SERIES_RE.search(tail) or (
            (
                show_or_tour_re.search(hashtag_re.sub(" ", tail).replace("_", " "))
                or (has_leading_broadcast and match.start() >= lead_match.end())
            )
            and not show_or_tour_re.search(inner_spaced)
        ):
            return " | "
        return match.group()

    format_text = _QUOTED_TITLE.sub(mask_song_title, norm)
    format_text = _CHOREOGRAPHY_VARIANT_TAG.sub(lambda m: m.group(1) or m.group(2), format_text)
    return norm, format_text


def _is_non_vocal_rendition(norm_spaced: str) -> bool:
    if _NON_VOCAL_UNCONDITIONAL_RE.search(norm_spaced):
        return True
    ensemble_text = _ENSEMBLE_ACCOMPANIMENT_RE.sub(" ", norm_spaced)
    arrangement = _ORCHESTRA_VER_RE.search(ensemble_text)
    classical_ensemble = _CLASSICAL_ENSEMBLE_RE.search(ensemble_text)
    if not (arrangement or classical_ensemble):
        return False

    billing_end = _BILLING_END_RE.search(ensemble_text)
    if billing_end is None:
        return bool(classical_ensemble)

    billing = ensemble_text[:billing_end.start()].strip()
    ensemble_credits = [
        bool(_CLASSICAL_ENSEMBLE_RE.search(credit) or _ORCHESTRA_NAME_RE.search(credit))
        for credit in _BILLING_SEPARATOR_RE.split(billing)
    ]
    vocal_collaboration = (
        any(ensemble_credits)
        and not all(ensemble_credits)
        and not _ORCHESTRA_ARRANGER_BILLING_RE.fullmatch(billing)
    )
    if vocal_collaboration:
        return bool(_CLASSICAL_ENSEMBLE_RE.search(ensemble_text, billing_end.start()))
    return bool(
        classical_ensemble
        or (arrangement and arrangement.start() >= billing_end.start() and _ORCHESTRA_NAME_RE.search(billing))
    )


def contains_non_vocal_tag(tags: list[str] | tuple[str, ...] | None) -> bool:
    """Return True when tags mark a non-vocal ensemble or backing-track upload."""
    if not tags:
        return False
    for tag in tags:
        if isinstance(tag, str) and _NON_VOCAL_TAG_RE.search(normalize_text(tag).replace("_", " ")):
            return True
    return False


def contains_ai_music_marker(
    title: str,
    tags: list[str] | tuple[str, ...] | None = None,
    description: str | None = None,
) -> bool:
    """Return True when title, tags, or description mark synthetic music or an AI MV."""
    if title and _AI_MUSIC_MARKER_RE.search(normalize_text(title).replace("_", " ")):
        return True
    if tags:
        for tag in tags:
            if isinstance(tag, str) and _AI_MUSIC_MARKER_RE.search(normalize_text(tag).replace("_", " ")):
                return True
    if description and _AI_MUSIC_DESC_RE.search(normalize_text(description)):
        return True
    return False


def _is_focus_cam(format_spaced: str, channel_name: str | None = None) -> bool:
    for match in _FOCUS_ENCLOSED_RE.finditer(format_spaced):
        full_match = match.group(0)
        raw_subject = match.group(1).strip()
        subject = raw_subject.lstrip("#").strip()
        if subject.lower() == "full":
            continue
        # Keep "(Focus Ver.)" dance/performance variants without a member subject.
        if not subject and re.search(r"\bver(?:sion)?\b", full_match, re.IGNORECASE):
            continue
        if not subject or full_match.startswith("[") or raw_subject.startswith("#"):
            return True
        subject_key = _NAME_KEY_RE.sub("", subject).lower()
        if channel_name and subject_key == _NAME_KEY_RE.sub("", channel_name).lower():
            continue
        # Full-act stage cams name the uploading act itself (e.g. "(BTS focus)", "(TXT focus)").
        outside = format_spaced[:match.start()] + " " + format_spaced[match.end():]
        if subject_key and re.search(
            rf"(?<![\w가-힣&,])\s*{re.escape(subject)}(?!\s*[&,])(?![\w가-힣])",
            outside,
            re.IGNORECASE,
        ):
            continue
        return True
    return bool(_FOCUS_UNENCLOSED_RE.search(format_spaced))


def _is_meta_title(
    norm: str,
    format_text: str,
    channel_name: str | None = None,
    *,
    attach_only: bool = False,
) -> bool:
    norm_spaced = _space_underscores(norm)
    format_spaced = _space_underscores(format_text)
    unquoted = _BRACKETED_SEGMENT_RE.sub(" ", _QUOTED_TITLE.sub(" ", norm_spaced))
    return bool(
        BLOCKLIST.search(norm_spaced)
        or (attach_only and _ATTACH_ONLY_BLOCK_RE.search(norm_spaced))
        or _BTS_BEHIND_RE.search(norm_spaced)
        or _PROMOTION_TYPES.search(format_spaced)
        or _NON_SONG_PROMO_RE.search(format_spaced)
        or (_MV_WORD_RE.search(norm_spaced) and _MV_NOISE_RE.search(_QUOTED_TITLE.sub(" ", norm_spaced)))
        or (_QUOTED_SONG_RELEASE_RE.search(norm_spaced) and not _QUOTED_TITLE.search(norm))
        or (attach_only and _ATTACH_ONLY_PROMO_RE.search(format_spaced))
        or (not _QUOTED_TITLE.search(norm) and _DANCE_BREAK_PRACTICE_RE.search(format_spaced))
        or _TOEGUENGIL_PROMO_RE.search(unquoted)
        or _is_focus_cam(format_spaced, channel_name=channel_name)
        or _is_non_vocal_rendition(norm_spaced)
        or _AI_MUSIC_MARKER_RE.search(norm_spaced)
    )


def _has_cover_marker(text: str, *, attach_only: bool = False) -> bool:
    return bool(_COVER_MARKERS.search(text) or (attach_only and _ATTACH_ONLY_COVER_MARKERS.search(text)))


def _mv_kind(norm: str, format_text: str, text: str, channel_name: str | None, *, attach_only: bool) -> str:
    cover_text = _strip_self_attribution(text, channel_name, attach_only=attach_only)
    if _has_cover_marker(cover_text, attach_only=attach_only) and not _MIRRORED_COVER_CONTEST.search(norm):
        return "other"
    if _MV_CAM_FOCUS_RE.search(text):
        return "performance"
    if _MV_DERIVED_CLIP_RE.search(text):
        return "other"
    if _EPISODE_NUMBER_RE.search(norm) and not _OFFICIAL_MV_RE.search(format_text):
        return "other"
    return "mv"


def _classify_kind(
    norm: str,
    format_text: str,
    channel_name: str | None = None,
    *,
    attach_only: bool = False,
) -> str:
    if _is_meta_title(norm, format_text, channel_name=channel_name, attach_only=attach_only):
        return "other"
    text = format_text.replace("_", " ")
    # Explicit non-MV format qualifiers beat a channel-level "[MV]" prefix or "(M/V ver.)" tag.
    if _EXPLICIT_DANCE_RE.search(text):
        return "dance_practice"
    if _EXPLICIT_PERF_RE.search(text) or (
        attach_only and (_THIRD_PARTY_PERF_RE.search(text) or _is_special_clip_perf(text))
    ):
        return "performance"
    if attach_only and (_THIRD_PARTY_LIVE_RE.search(text) or _is_special_clip_live(text)):
        return "stage"
    if _VISUALIZER_RE.search(text):
        return "visualizer"
    if _EXPLICIT_LYRIC_RE.search(text):
        return "lyric"
    if _LIVE_CLIP_RE.search(text) or _LIVE_SESSION_SERIES_RE.search(text):
        return "stage" if _CONCERT_LIVE_RE.search(text) else "live_clip"
    if _EXPLICIT_STAGE_RE.search(text):
        return "stage"
    mv_text = _MV_VER_MODIFIER_RE.sub(" ", text)
    if _EXPLICIT_MV_RE.search(mv_text):
        return _mv_kind(norm, format_text, text, channel_name, attach_only=attach_only)
    if attach_only and _K_CHOREO_RE.search(text) and _ATTACH_ONLY_BROADCAST_STAGE_RE.search(text):
        return "stage"
    if _CHOREO_RE.search(text):
        return "dance_practice"
    if _PERFORMANCE_RE.search(text):
        return "performance"
    if _AUDIO_RE.search(text):
        return "audio"
    if _LYRIC_RE.search(text):
        return "lyric"
    if _STAGE_RE.search(text) or _matches_show_or_tour_stage(norm, attach_only=attach_only):
        return "stage"
    # Label release words name an MV only when no format word names another kind.
    # A release video filmed at a concert, tour, or fan meeting is a stage.
    if _RELEASE_MV_RE.search(text) or (not attach_only and _is_special_release(norm)):
        if _CONCERT_LIVE_RE.search(text):
            return "stage"
        return _mv_kind(norm, format_text, text, channel_name, attach_only=attach_only)
    return "other"


def is_explicitly_blocked_title(
    title: str,
    channel_name: str | None = None,
    *,
    attach_only: bool = False,
) -> bool:
    """Return True for blocked formats, covers, medleys, award-show rehearsals, and non-vocal renditions."""
    norm, format_text = _prepare_title(title, attach_only=attach_only)
    if _is_meta_title(norm, format_text, channel_name=channel_name, attach_only=attach_only):
        return True
    kind = _classify_kind(norm, format_text, channel_name=channel_name, attach_only=attach_only)
    stage_path = _matches_show_or_tour_stage(norm, attach_only=attach_only)
    # An MV named only by a label release word keeps the medley and episode guards.
    named_mv = kind == "mv" and _EXPLICIT_MV_RE.search(_MV_VER_MODIFIER_RE.sub(" ", format_text.replace("_", " ")))
    if not named_mv and (
        _has_non_broadcast_episode(norm, attach_only=attach_only)
        or _is_medley_title(norm, stage_path=stage_path, attach_only=attach_only)
    ):
        return True
    cover_text = _strip_self_attribution(format_text, channel_name, attach_only=attach_only)
    norm_attr = _strip_self_attribution(norm, channel_name, attach_only=attach_only)
    inline_attr_re = _ATTACH_ONLY_INLINE_ATTRIBUTION_RE if attach_only else _INLINE_ATTRIBUTION_RE
    if (
        _has_cover_marker(cover_text, attach_only=attach_only)
        or (stage_path and inline_attr_re.search(norm_attr))
    ) and not _MIRRORED_COVER_CONTEST.search(norm):
        return True
    if not _QUOTED_TITLE.search(norm) and _AWARD_SHOW_PRACTICE.search(norm):
        return True
    return False


def is_blocked_title(
    title: str,
    channel_name: str | None = None,
    *,
    attach_only: bool = False,
) -> bool:
    """
    Title-only check used by is_valid_mv and by callers that pay to learn
    a video's duration. A title rejected here can never pass whatever its
    duration is, so catalog.py rejects those before spending YouTube quota
    fetching durations it cannot use.

    Rejects both promotional formats (BLOCKLIST) and anything that doesn't
    name a type where the song is the focal point (ALLOWED_TYPES).
    """
    normalized = normalize_text(title)
    return (
        is_explicitly_blocked_title(normalized, channel_name=channel_name, attach_only=attach_only)
        or not _has_allowed_type(normalized, attach_only=attach_only)
    )


def is_valid_mv(
    title: str,
    duration: int,
    channel_name: str | None = None,
    tags: list[str] | tuple[str, ...] | None = None,
    description: str | None = None,
    *,
    attach_only: bool = False,
) -> bool:
    """Return True if the video is likely an official single/MV."""
    if duration < MIN_DURATION or duration > MAX_DURATION:
        return False
    if is_blocked_title(title, channel_name=channel_name, attach_only=attach_only):
        return False
    if contains_ai_music_marker(title, tags=tags, description=description):
        return False
    if contains_non_vocal_tag(tags):
        return False
    return True


VIDEO_KINDS = frozenset({
    "mv", "live_clip", "audio", "performance", "dance_practice",
    "stage", "lyric", "visualizer", "other",
})

_CONCERT_LIVE_RE = re.compile(
    r"(?:@|\b(?:concert|world\s+tour|live\s+tour|asia\s+tour|tour|festival|"
    r"fan\s*meet(?:-?up|ing)?|fan\s*-?\s*con)\b|콘서트|페스티벌|팬미팅)",
    re.IGNORECASE,
)
_EXPLICIT_DANCE_RE = re.compile(
    r"(?:\bdance\s+practice\b|\bdance\s+version\b"
    r"|\bchoreography\s+(?:video|practice|demo|film|m\s*/\s*v|mv|music\s+video)\b"
    r"|\b(?:m\s*/\s*v|mv|music\s+video)\s+choreography\b(?!\s*(?:ver\.?|version))"
    r"|안무\s*영상)",
    re.IGNORECASE,
)
_EXPLICIT_PERF_RE = re.compile(
    r"(?:\b(?:performance|dance)\s+(?:m\s*/\s*v|mv|music\s+video|video|film)\b"
    r"|\b(?:m\s*/\s*v|mv|music\s+video)\s+performance\s+video\b"
    r"|\b(?:m\s*/\s*v|mv|music\s+video)\s+performance\b(?!\s*\.?\s*(?:ver\.?|version))"
    r"|\bspecial\s+performance\b|\bperformance\s+practice\b|\bdance\s+performance\b)",
    re.IGNORECASE,
)
_VISUALIZER_RE = re.compile(rf"\bvisualizer\b|{_VISUAL_ARTWORK_PATTERN}", re.IGNORECASE)
_EXPLICIT_LYRIC_RE = re.compile(
    r"(?:\blyrics?\s+(?:m\s*/\s*v|mv|music\s+video|video|ver\.?|version)\b"
    r"|\b(?:m\s*/\s*v|mv|music\s+video)\s*[\(\[\-\s]*lyrics?\b)",
    re.IGNORECASE,
)
_LIVE_CLIP_RE = re.compile(rf"\blive\s+clip\b|{_STUDIO_RECORDING_PATTERN}", re.IGNORECASE)
_RELEASE_MV_RE = re.compile(_RELEASE_MV_PATTERN, re.IGNORECASE)
_EXPLICIT_STAGE_RE = re.compile(r"(?:\brehearsal\b|\b(?:encore|showcase)\s+stage\b)", re.IGNORECASE)
_MV_VER_MODIFIER_RE = re.compile(
    r"[\(\[]\s*(?:m\s*/\s*v|mv)\s+(?:fix\s+)?ver\.?\s*[\)\]]",
    re.IGNORECASE,
)
_MV_CAM_FOCUS_RE = re.compile(
    r"(?:\b(?:beat|close[\s-]up|performance)\s+cam\b|\bfocused\b"
    r"|\(\s*[^)]*\bfocus\s*\)|\[\s*#?[^\]]*\bfocus\s*\])",
    re.IGNORECASE,
)
_MV_DERIVED_CLIP_RE = re.compile(
    r"(?:\b(?:making|photo)\s+music\s+video\b"
    r"|\b(?:m\s*/\s*v|mv|music\s+video)\s+(?:demo|(?:extra|bonus)\s+cut|solo\s+clip|spin-?off)\b"
    r"|미공개\s*컷"
    r"|(?:조회수|만\s*뷰).*?(?:공약|돌파|달성)"
    r"|(?:m\s*/\s*v|mv)\s*(?:\d[\d,]*\s*)?(?:만\s*(?:조회수|뷰)\s*)?(?:공약|돌파|달성))",
    re.IGNORECASE,
)
_K_CHOREO_RE = re.compile(r"\bk-?choreo\b", re.IGNORECASE)
_CHOREO_RE = re.compile(r"choreograph", re.IGNORECASE)
_PERFORMANCE_RE = re.compile(r"\bperformance\s+(?:version|ver\.?)\b", re.IGNORECASE)
_AUDIO_RE = re.compile(r"(?:\bofficial\s+audio\b|\baudio\b)", re.IGNORECASE)
_LYRIC_RE = re.compile(r"\blyrics?\b", re.IGNORECASE)
_STAGE_RE = re.compile(
    rf"(?:\bstage\b|\bencore\b|\blive\s+(?:at|from|in)\b|\bperformance\b|{_LIVE_FORMAT_PATTERN})",
    re.IGNORECASE,
)


_STUDIO_AUDIO_KINDS = frozenset({"mv", "performance", "audio", "lyric", "visualizer", "live_clip"})
_STUDIO_LIVE_SESSION_RE = re.compile(
    r"(?:\bstudio\s+(?:live|session|ver\.?|version)\b"
    r"|\blive\s+studio(?:\s+session)?\b"
    r"|\blive\s+(?:at|from|in)\s+(?:the\s+)?studio\b"
    r"|\btiny\s+desk\b|\bit'?s\s+live\b|\bkilling\s+voice\b|\bthe\s+first\s+take\b)",
    re.IGNORECASE,
)
_ATTACH_ONLY_STUDIO_LIVE_RE = re.compile(
    rf"(?:\bit'?s\s+k-?pop\s+live\b|{_THIRD_PARTY_LIVE_PATTERN})",
    re.IGNORECASE,
)
_FILM_CLIP_AUDIO_RE = re.compile(
    r"(?:\bofficial\s+song\s+clip\b"
    r"|\bsony\s+(?:pictures\s+)?animation\b"
    r"|\bkpop\s+demon\s+hunters\b)",
    re.IGNORECASE,
)
_SOUNDTRACK_STUDIO_AUDIO_RE = re.compile(
    r"(?:\bsoundtrack\s+from\s+the\b|\bofficial\s+audio\b)",
    re.IGNORECASE,
)
_LOW_FIDELITY_TITLE_RE = re.compile(
    r"(?:"
    r"\bdance\s+practice\b|\bchoreograph\w*\b|안무\s*영상"
    r"|\bmoving\s+ver(?:sion|\.)?\b"
    r"|\bhalloween\s+ver(?:sion|\.)?\b"
    r"|\b(?:arena|world|dome|stadium|live|asia|encore)\s+tour\b"
    r"|\b(?:coachella|lollapalooza|glastonbury|summer\s+sonic)\b"
    r"|\b(?:concert|festival|rehearsal)\b|콘서트|페스티벌"
    r"|\blive\s+(?:at|from|in)\b"
    r")",
    re.IGNORECASE,
)

VIEW_SOURCE_BUCKETS = ("MV", "DANCE", "PERF", "LIVE", "LYRIC", "AUDIO")
VIEW_SOURCE_SUB_ONE = "<1"
_VIEW_SOURCE_ORDER = {bucket: idx for idx, bucket in enumerate(VIEW_SOURCE_BUCKETS)}
_KIND_TO_VIEW_SOURCE = {
    "mv": "MV",
    "dance_practice": "DANCE",
    "performance": "PERF",
    "stage": "LIVE",
    "live_clip": "LIVE",
    "lyric": "LYRIC",
    "audio": "AUDIO",
    "visualizer": "AUDIO",
}
_MV_PERF_EDITION_RE = re.compile(
    r"(?:\bperformance(?:(?:[\s.]+(?:full|short|shot|close[\s-]?up|[ab12])){0,2}[\s.]+|\s*)ver(?:sion)?(?:\b|\d)"
    r"|퍼포먼스\s*(?:ver(?:sion)?(?:\b|\d)|버[전젼]))",
    re.IGNORECASE,
)
_MV_DANCE_EDITION_RE = re.compile(
    r"(?:\b(?:choreo(?:graph\w*)?|dance)(?:(?:[\s.]+(?:full|short|shot|close[\s-]?up|[ab12])){0,2}[\s.]+|\s*)ver(?:sion)?(?:\b|\d)"
    r"|\bdance\s+edit\b"
    r"|(?:안무|댄스)\s*(?:ver(?:sion)?(?:\b|\d)|버[전젼]))",
    re.IGNORECASE,
)
_OTHER_LIVE_SOURCE_RE = re.compile(
    r"(?:\bopening\s+ceremony\b|\blive\s+on\b|\bperforms\b|\blive\s+performances?\b"
    r"|\b(?:arena|world|dome|stadium|live|asia)\s+tour\b|@)",
    re.IGNORECASE,
)
_OTHER_AUDIO_SOURCE_RE = re.compile(
    r"(?:\bacoustic\s+version\b|\b(?:remix|mix)\b|\bsoundtrack\s+from\s+the\b)",
    re.IGNORECASE,
)
_OTHER_PERF_SOURCE_RE = re.compile(r"\b(?:song|film|movie)\s+clip\b", re.IGNORECASE)
# The leading guard admits a Hangul prefix such as "가사Lyrics".
_OTHER_LYRIC_SOURCE_RE = re.compile(r"(?<![a-z])lyric(?:s|inema)?\b", re.IGNORECASE)


def video_kind(title: str, *, attach_only: bool = False) -> str:
    """Classify an upload title into one of VIDEO_KINDS."""
    norm, format_text = _prepare_title(title, attach_only=attach_only)
    return _classify_kind(norm, format_text, attach_only=attach_only)


def view_source_bucket(title: str, video_kind: str | None = None) -> str:
    """Map an upload title and optional stored video_kind to one of the six View Sources buckets."""
    norm, format_text = _prepare_title(title)
    kind = (video_kind or "").strip().lower() or _classify_kind(norm, format_text)
    if kind == "mv":
        format_spaced = format_text.replace("_", " ")
        if _MV_PERF_EDITION_RE.search(format_spaced):
            return "PERF"
        if _MV_DANCE_EDITION_RE.search(format_spaced):
            return "DANCE"
        return "MV"
    bucket = _KIND_TO_VIEW_SOURCE.get(kind)
    if bucket is not None:
        return bucket
    text = norm.replace("_", " ")
    if _OTHER_PERF_SOURCE_RE.search(text):
        return "PERF"
    if _OTHER_LIVE_SOURCE_RE.search(text):
        return "LIVE"
    if _OTHER_AUDIO_SOURCE_RE.search(text):
        return "AUDIO"
    if _OTHER_LYRIC_SOURCE_RE.search(text):
        return "LYRIC"
    # A title with no non-MV format label is an unlabeled main upload or an MV extra.
    return "MV"


def _view_source_sort_key(item: tuple[str, int | str]) -> tuple[int, int]:
    pct_rank = 0 if item[1] == VIEW_SOURCE_SUB_ONE else int(item[1])
    return (-pct_rank, _VIEW_SOURCE_ORDER[item[0]])


def compute_view_source_percentages(bucket_views: dict[str, int]) -> list[tuple[str, int | str]]:
    """
    Convert raw view totals per View Sources bucket into largest-remainder
    integer percentages summing to 100 across >= 1% buckets, keeping non-zero
    < 1% buckets as '<1', omitting 0-view buckets, and sorting descending by
    percentage (canonical bucket order breaks ties).
    """
    totals = {
        bucket: int(bucket_views.get(bucket, 0) or 0)
        for bucket in VIEW_SOURCE_BUCKETS
        if int(bucket_views.get(bucket, 0) or 0) > 0
    }
    grand_total = sum(totals.values())
    if grand_total <= 0:
        return []

    major = {bucket: views for bucket, views in totals.items() if views * 100 >= grand_total}
    minor = [bucket for bucket in VIEW_SOURCE_BUCKETS if bucket in totals and bucket not in major]

    major_total = sum(major.values())
    floors = {bucket: (views * 100) // major_total for bucket, views in major.items()}
    rem_num = {bucket: (views * 100) % major_total for bucket, views in major.items()}
    remainder = 100 - sum(floors.values())
    ranked_rem = sorted(
        major.keys(),
        key=lambda b: (-rem_num[b], -major[b], _VIEW_SOURCE_ORDER[b]),
    )
    for bucket in ranked_rem[:remainder]:
        floors[bucket] += 1

    entries: list[tuple[str, int | str]] = list(floors.items())
    entries.extend((bucket, VIEW_SOURCE_SUB_ONE) for bucket in minor)
    entries.sort(key=_view_source_sort_key)
    return entries


def _parse_view_source_pct(raw_val) -> int | str | None:
    if isinstance(raw_val, str):
        pct_str = raw_val.strip().rstrip("%").strip()
        if pct_str == VIEW_SOURCE_SUB_ONE:
            return VIEW_SOURCE_SUB_ONE
        if pct_str.isdigit():
            pct = int(pct_str)
            return pct if pct > 0 else None
        return None
    if isinstance(raw_val, bool):
        return None
    try:
        pct = int(raw_val)
    except (TypeError, ValueError):
        return None
    return pct if pct > 0 else None


def parse_view_sources(raw) -> list[tuple[str, int | str]]:
    """Parse serialized ('MV:52,AUDIO:48,LIVE:<1') or list View Sources into sorted [(bucket, pct), ...]."""
    if not raw:
        return []
    items: list[tuple[str, int | str]] = []
    if isinstance(raw, str):
        for part in raw.split(","):
            chunk = part.strip()
            if not chunk or ":" not in chunk:
                continue
            bucket, pct_raw = chunk.split(":", 1)
            key = bucket.strip().upper()
            if key in _VIEW_SOURCE_ORDER:
                pct = _parse_view_source_pct(pct_raw)
                if pct is not None:
                    items.append((key, pct))
    elif isinstance(raw, (list, tuple)):
        for entry in raw:
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                continue
            key = str(entry[0]).strip().upper()
            if key in _VIEW_SOURCE_ORDER:
                pct = _parse_view_source_pct(entry[1])
                if pct is not None:
                    items.append((key, pct))
    items.sort(key=_view_source_sort_key)
    return items


def needs_studio_audio(
    raw_title: str | None,
    video_kind: str | None = None,
    *,
    attach_only: bool = False,
    studio_live: bool = False,
) -> bool:
    """Return True when a clip likely carries room-mic, live-crowd, or movie-SFX audio."""
    title = raw_title or ""
    norm, format_text = _prepare_title(title, attach_only=attach_only) if title else ("", "")
    norm_spaced = norm.replace("_", " ")
    text = format_text.replace("_", " ")
    kind = (video_kind or "").strip().lower() or (
        _classify_kind(norm, format_text, attach_only=attach_only) if title else "other"
    )

    if norm_spaced and _FILM_CLIP_AUDIO_RE.search(norm_spaced) and not _SOUNDTRACK_STUDIO_AUDIO_RE.search(norm_spaced):
        return True
    if kind in _STUDIO_AUDIO_KINDS:
        return False
    if kind == "dance_practice":
        return True
    if studio_live:
        return False
    if text and (
        _STUDIO_LIVE_SESSION_RE.search(text)
        or (attach_only and (_ATTACH_ONLY_STUDIO_LIVE_RE.search(text) or _is_special_clip_live(text)))
    ):
        return False
    if kind == "stage":
        return True
    return bool(text and _LOW_FIDELITY_TITLE_RE.search(text))
