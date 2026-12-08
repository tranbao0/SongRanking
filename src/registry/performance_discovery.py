"""
Official third-party TV, award, radio, live-session, festival, and soundtrack
performance discovery.

Searches allowlisted official channels via quota-free YouTube InnerTube
channel-scoped browse search, gates candidates deterministically on exact
confirmed artist + single-song performance criteria, verifies survivors in
50-ID batches via videos.list, and attaches matches to existing songs without
minting songs or calling Gemini.
"""

from __future__ import annotations

import concurrent.futures
from collections import Counter
import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import date

import requests

from registry import catalog, db, discovery, song_grouping
from shared import mv_filter, shutdown, youtube_api
from shared.text_norm import normalize_text

_INNERTUBE_BROWSE_URL = "https://www.youtube.com/youtubei/v1/browse?prettyPrint=false"
_INNERTUBE_CLIENT_CONTEXT = {
    "clientName": "WEB",
    "clientVersion": "2.20261201.00.00",
    "hl": "en",
    "gl": "US",
}
_INNERTUBE_HEADERS = {
    "Content-Type": "application/json",
    "Origin": "https://www.youtube.com",
    "User-Agent": "Mozilla/5.0",
}
# Encoded browse params for a YouTube channel's Search tab.
_CHANNEL_SEARCH_PARAMS = "EgZzZWFyY2jyBgQKAloA"
_REQUEST_TIMEOUT = 20
_SEARCH_WORKERS = 4
_RECOGNIZED_NON_VIDEO_RENDERERS = frozenset({
    "messageRenderer",
    "playlistRenderer",
    "lockupViewModel",
    "channelRenderer",
    "backstagePostThreadRenderer",
    "postRenderer",
    "reelShelfRenderer",
    "reelItemRenderer",
    "shortsLockupViewModel",
    "shelfRenderer",
    "showingResultsForRenderer",
    "didYouMeanRenderer",
    "backgroundPromoRenderer",
})

_PIPE_SEP_RE = re.compile(r"\s*(?:[|｜ㅣ│]|\bl\s+(?=gma\b))\s*", re.IGNORECASE)
_ANY_QUOTED_RE = re.compile(
    r"(?<!\w)['‘]((?:[^'’\n]|(?<=\w)['’](?=\w)){1,120})['’](?!\w)"
    r"|[\"“]([^\"”\n]{1,120})[\"”]"
    r"|「([^」\n]{1,120})」"
    r"|『([^』\n]{1,120})』"
)

_NON_PERFORMANCE_RE = re.compile(
    r"(?:"
    r"\bmonologues?\b|\bskits?\b|\bsketch(?:es)?\b|\bcold\s+open\b|\bweekend\s+update\b"
    r"|\bkellyoke\b"
    r"|\bspeech(?:es)?\b|\bpress\s+room\b|\bred\s+carpet\b|\barriv(?:es?|al|ing)\b"
    r"|\bbackstage\b|\bacceptance\b|\bwins?\s+best\b|\bnominat(?:ed|ion|ions)\b"
    r"|\b(?:pop\s+)?quiz\b|\bcharades\b|\btry\s+not\s+to\b|\bchallenge\b"
    r"|\bdrinking\s+game\b|\bburning\s+questions?\b|\bexplains?\b|\breminisces?\b"
    r"|\bbreaks?\s+down\b|\btalks?\b|\bspeaks?\s+out\b|\bannounces?\b|\banswers?\b"
    r"|\binterviews?\b|\bjokes?\s+with\b|\bteaches?\b|\bsurprises?\b|\bget(?:s)?\s+surprised\b"
    r"|\blaughs?\b|\btalk\s+and\s+perform\b|\btease[sd]?\b|\bpromos?\b"
    r"|\blive\s*stream\b|\bwebcast\b|\bphotoshoot\b|\bmilitary\s+duty\b"
    r"|\bme\s+more\b|\bnever\s+before\s+seen\b|\bmoments\b"
    r"|\bpop\s+video\s+weekly\b|\bglobal\s+video\s+of\s+the\s+week\b"
    r"|\blip\s+sync\b|\bkaraoke\b|\breacts?\b|\breactions?\b|\bside[\s-]by[\s-]side\b"
    r"|\bcomparison\b|\btribute\b|\bcover(?:s|ed|ing)?\b|\bmedley\b"
    r"|\brehearsal\b|\bbehind\s+the\s+scenes\b|\bshorts?\b|#shorts\b"
    r"|\bextended\s+interview\b|\btake\s+on\b|\bafter\s+party\b|\bquestion\s+and\s+answer\b|\bq\s*&\s*a\b"
    r"|\bon\s+new\s+album\b|\bgolden\s+globes?\b"
    r")",
    re.IGNORECASE,
)

_SHOW_SEGMENT_RE = re.compile(
    r"(?:"
    r"\bthe\s+tonight\s+show(?:\s+starring\s+jimmy\s+fallon)?\b"
    r"|\bjimmy\s+kimmel\s+live\b"
    r"|\bthe\s+late\s+show(?:\s+with\s+stephen\s+colbert)?\b"
    r"|\bgood\s+morning\s+america\b|\bgma\b"
    r"|\bthe\s+kelly\s+clarkson\s+show\b"
    r"|\bsaturday\s+night\s+live\b|\bsnl\b"
    r"|\b(?:npr\s+music\s+)?tiny\s+desk(?:\s+\(home\))?\s+concert\b|\btiny\s+desk\b"
    r"|\bthe\s+first\s+take\b"
    r"|\bbbc\s+radio\s+1(?:'s)?(?:\s+live\s+lounge)?\b|\blive\s+lounge\b"
    r"|\ba\s+colors\s+(?:show|encore)\b|\bcolors\b"
    r"|\b(?:\d{4}\s+)?(?:mtv\s+)?vmas?\b|\bmtv\b"
    r"|\b(?:(?:\d+(?:st|nd|rd|th)|20\d{2})\s+)?(?:annual\s+)?grammys?(?:\s+awards?)?\b"
    r"|\b(?:(?:\d+(?:st|nd|rd|th)|20\d{2})\s+)?(?:oscars?|academy\s+awards?)\b"
    r"|\bcoachella(?:\s+\d{4})?\b|\blollapalooza(?:\s+\d{4})?\b"
    r"|\bnetflix\b|\bsony\s+(?:pictures\s+)?animation\b|\brepublic\s+records\b|\batlantic\s+records\b|\bvevo\b"
    r")",
    re.IGNORECASE,
)

_INLINE_SHOW_TAIL_RE = re.compile(
    r"(?:"
    r"\s+in\s+the\s+(?:(?:bbc\s+)?radio\s+1(?:'s)?\s+)?live\s+lounge\b.*$"
    r"|\s+/\s*the\s+first\s+take\b.*$"
    r"|\s+[-–]\s*(?:snl|saturday\s+night\s+live|jimmy\s+kimmel\s+live|the\s+tonight\s+show|"
    r"the\s+late\s+show|gma|good\s+morning\s+america|the\s+kelly\s+clarkson\s+show|"
    r"(?:bbc\s+)?radio\s+1(?:'s)?|mtv|vevo)\b.*$"
    r"|\s+(?:[-–]\s*)?live\s+(?:at|from|on|in)\s+(?:the\s+)?.*$"
    r"|\s+at\s+(?:the\s+)?(?:\d+(?:st|nd|rd|th)\s+)?(?:20\d{2}\s+)?"
    r"(?:grammys?|oscars?|vmas?|mtv\s+vmas?|coachella|lollapalooza|grand\s+central\s+terminal|"
    r"(?:bbc\s+)?radio\s+1(?:'s)?\s+big\s+weekend)\b.*$"
    r"|\s+for\s+(?:the\s+)?(?:tonight\s+show|late\s+show|kelly\s+clarkson\s+show|bbc\s+radio\s+1)\b.*$"
    r"|\s+on\s+(?:the\s+)?(?:tonight\s+show|late\s+show|kelly\s+clarkson\s+show|gma|good\s+morning\s+america|snl|(?:bbc\s+)?radio\s+1)\b.*$"
    r")",
    re.IGNORECASE,
)

_SHOW_PAREN_RE = re.compile(
    r"[\(\[]\s*(?:"
    r"live(?:\s+(?:on|at|from|in)\s+[^\)\]]+)?|"
    r"the\s+tonight\s+show[^\)\]]*|"
    r"the\s+late\s+show[^\)\]]*|"
    r"(?:bbc\s+)?radio\s+1[^\)\]]*|"
    r"tv\s+debut|at\s+home\s+edition|"
    r"tiny\s+desk[^\)\]]*|"
    r"official\s+[^\)\]]*|"
    r"soundtrack\s+from\s+[^\)\]]*|"
    r"from\s+[^\)\]]*|"
    r"[^\)\]]*\b(?:ver(?:sion)?\.?|remix|mix|acoustic|stripped|unplugged|extended|live)\b[^\)\]]*|"
    r"feat\.?[^\)\]]*|ft\.?[^\)\]]*|with\s+[^\)\]]*|"
    r"4k|hd|uhd"
    r")\s*[\)\]]",
    re.IGNORECASE,
)

_INLINE_VER_SUFFIX_RE = re.compile(
    r"\s*(?:-\s*(?:(?:japanese|korean|english|chinese|spanish|portuguese)\s+)?ver(?:sion)?\.?\s*-?"
    r"|\b(?:remix|acoustic|stripped|unplugged|live)\b(?:\s+ver(?:sion)?\.?)?)\s*$",
    re.IGNORECASE,
)

_EXPLICIT_FORMAT_RE = re.compile(
    r"(?:"
    r"\bofficial\s+(?:music\s+video|m\s*/\s*v|mv|video|lyric(?:s)?\s+video|audio|choreography|"
    r"dance\s+(?:practice|performance)|performance(?:\s+video)?|song\s+clip)\b"
    r"|\bofficial\s+[a-z]+\s+lyric(?:s)?\s+video\b"
    r"|\bsoundtrack\s+from\s+the\b"
    r"|\blive\s+(?:performance|session|from|at|in|on)\b"
    r"|\b(?:vma|grammy|oscar)\s+performance\b"
    r"|\bperform(?:s|ing)?\b"
    r")",
    re.IGNORECASE,
)

_PERFORMS_RE = re.compile(
    r"^(?:watch\s+)?(?P<performer>.+?)\s+(?:performs?|performing|sings?|singing)\s+(?P<rest>.+)$",
    re.IGNORECASE,
)
_EDITORIAL_STAGE_VERB_RE = re.compile(
    r"^(?:watch\s+)?(?P<performer>.+?)\s+(?:opens?|closes?)\s+(?P<rest>.+)$",
    re.IGNORECASE,
)
_EDITORIAL_IS_RE = re.compile(
    r"^(?:watch\s+)?(?P<performer>.+?)\s+(?:is|are)\s+(?P<rest>['‘\"“「『][^'’\"”」』\n]{1,120}['’\"”」』].*)$",
    re.IGNORECASE,
)
_QUOTED_TITLE_RE = re.compile(
    r"^(?:watch\s+)?(?P<performer>.+?)\s+['‘\"“「『](?P<song>(?:[^'’\"”」』\n]|(?<=\w)['’](?=\w)){1,120})['’\"”」』]$",
    re.IGNORECASE,
)
_EDITORIAL_PERF_RE = re.compile(
    r"\b(?:vma|grammy|oscar|live|musical)\s+performance\b|\bperformance\b.*\b(?:vmas?|grammys?|oscars?|mtv)\b",
    re.IGNORECASE,
)
_STAGE_EVENT_WITH_RE = re.compile(
    r"\bperformance\b|\b(?:grammys?|vmas?|oscars?|coachella|lollapalooza)\b.*\bwith\b",
    re.IGNORECASE,
)
_CREDIT_JOINER_PAT = r",|&|\+|×|\bx\b|\band\b|\bwith\b|\bfeat(?:uring|\.)?|\bft\.?"
_CREDIT_JOINER_RE = re.compile(rf"\s*(?:{_CREDIT_JOINER_PAT})\s*", re.IGNORECASE)
_EDGE_JOINER_RE = re.compile(
    rf"^(?:{_CREDIT_JOINER_PAT})(?:\s|$)|(?:^|\s)(?:{_CREDIT_JOINER_PAT})$", re.IGNORECASE,
)
_AFFILIATION_TAIL_RE = re.compile(
    r"(?:\s*\((?:from|of)\s+(?P<p_aff>[^\)]+)\)|\s+(?:from|of)\s+(?P<t_aff>.+))\s*$",
    re.IGNORECASE,
)
_CREDIT_TOKEN_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)
_NON_CREDIT_WORDS = frozenset((
    "why how what when where who whose which whether if that because before after while until since "
    "about into onto over under through during without between against on for to at as "
    "i me my we us our you your he him his she her it its they them their this these those here there "
    "is am are was were be been being do does did dont doesnt didnt not never almost just really ever "
    "always still actually nearly barely also only even very so too can cant could couldnt will wont "
    "would wouldnt should shouldnt have has had "
    "asks asked ask asking told tell tells telling says said say saying talks talked talk talking "
    "speaks spoke speak shares shared share reveals revealed reveal explains explained explain "
    "discusses discussed remembers remembered recalls recalled reacts reacted react laughs laughed "
    "cries cried loves loved love likes liked like wants wanted tries tried gets got makes made "
    "takes took gives gave sees saw knows knew thinks thought feels felt shows showed plays played "
    "surprises surprised surprise prepares prepared opens opened open closes closed close "
    "performs performed perform performing sings sang sing singing watches watched watch "
    "first time director fans unsuspecting nervous"
).split())
_LIVE_STAGE_HINT_RE = re.compile(
    r"\b(?:live|tiny\s+desk|first\s+take|live\s+lounge|tonight\s+show|kimmel|late\s+show|"
    r"gma|good\s+morning\s+america|kelly\s+clarkson|snl|saturday\s+night\s+live|"
    r"vmas?|grammys?|oscars?|coachella|lollapalooza)\b",
    re.IGNORECASE,
)
_COLORS_PERF_RE = re.compile(r"\ba\s+colors\s+(?:show|encore)\b", re.IGNORECASE)
_SOUNDTRACK_AUDIO_RE = re.compile(r"\bsoundtrack\s+from\s+the\b|\bofficial\s+audio\b", re.IGNORECASE)
_OFFICIAL_CHOREO_RE = re.compile(r"\bofficial\s+choreography\b|\bdance\s+practice\b", re.IGNORECASE)
_OFFICIAL_LYRIC_RE = re.compile(r"\bofficial\s+(?:[a-z]+\s+)?lyric(?:s)?\s+video\b|\blyric(?:s)?\s+video\b", re.IGNORECASE)
_OFFICIAL_PERF_RE = re.compile(r"\bofficial\s+performance\b|\bperformance\s+(?:video|film|ver(?:sion)?\.?)\b", re.IGNORECASE)
_OFFICIAL_MV_RE = re.compile(r"\bofficial\s+(?:music\s+video|m\s*/\s*v|mv|video)\b", re.IGNORECASE)

_LEADING_WATCH_RE = re.compile(r"^watch\s+", re.IGNORECASE)
_FEAT_TAIL_RE = re.compile(r"\s+(?:feat\.?|ft\.?|featuring)\b.*$", re.IGNORECASE)
_NON_WORD_RE = re.compile(r"[^\w\s]+")
_SPACE_RE = re.compile(r"\s+")
_MEDLEY_SEP_RE = re.compile(r"\s*(?:/|\+|\s&\s)\s*")
_FRANCHISE_IGNORE_RE = re.compile(
    r"^(?:official\s+.*|sony\s+(?:pictures\s+)?animation|netflix|republic\s+records|"
    r"atlantic\s+records|vevo|lyric\s+video|song\s+clip|music\s+video|m/v|mv)$",
    re.IGNORECASE,
)

# Generic tour, concert, festival, and live-event markers used to strip non-song
# names before harvesting song-title variants from tracked uploads.
_TITLE_EVENT_MARKER_RE = re.compile(
    r"(?:"
    r"\b(?:world\s+tour|arena\s+tour|dome\s+tour|tour\s+concert|"
    r"encore(?:\s+in\b)?|special\s+final|mini\s+concert|concert|tour|"
    r"comeback\s*show|festival|showcase|fan-?con|fan\s*meeting|awards?|"
    r"live\s+(?:in|at|from|on)\b|oa)\b"
    r"|단독\s*콘서트|콘서트|페스티벌|컴백쇼|쇼케이스"
    r")",
    re.IGNORECASE,
)
_TITLE_PAREN_NOISE_RE = re.compile(
    r"(?:"
    r"^\s*@|^\s*(?:19|20)\d{2}\s*$|^\s*w/\s|^\s*with\.?\s+|^\s*from\s+"
    r"|^\s*(?:prod|narr|arr|composed|written|lyrics|guitar|piano|vocal|sung|original)\b\.?"
    r"|^\s*(?:live|official|audio(?:\s+clip)?|lyrics?|visualizer|performance|side\s+[ab])\s*$"
    r"|\b(?:feat\.?|ft\.?|featuring|ver(?:sion)?\.?|remix|mix|re:?works?|"
    r"acoustic|stripped|unplugged|extended|sped[\s-]?up|slowed|inst(?:rumental)?\.?|"
    r"official\s+(?:mv|m/v|video|music\s+video|audio|lyric|visualizer|live|performance|choreography)|"
    r"music\s+video|lyric(?:s)?(?:\s+video)?|visualizer|audio\s+clip|"
    r"dance\s+(?:practice|performance)(?:\s+video)?|choreography(?:\s+(?:practice\s+)?video)?|"
    r"(?:\d+d\s+)?performance(?:\s+(?:video|movie|clip|film|ver(?:sion)?\.?))?|"
    r"live\s+(?:clip|stage|performance|session|ver(?:sion)?\.?|at|from|in|on)|"
    r"stage\s+cam|special\s+stage|m\s*/\s*v|mv|focus|bonus\s+track|deluxe\s+edition|"
    r"4k|hd|uhd|ost)\b"
    r"|\S+\s+solo\b"
    r"|안무\s*영상|세로|가로|원테이크|릴레이\s*댄스|최초\s*공개|방송|미방분|^가사$"
    r")",
    re.IGNORECASE,
)
_ALBUM_QUOTE_RE = re.compile(
    r"(?:\b\d+(?:st|nd|rd|th)\s+)?(?:\b(?:mini|full|regular|single|repackage|special|digital)\s+)?\balbum\s+"
    r"(?:['‘](?:[^'’\n]|(?<=\w)['’](?=\w)){1,120}['’]|[\"“][^\"”\n]{1,120}[\"”]|「[^」\n]{1,120}」|『[^』\n]{1,120}』)",
    re.IGNORECASE,
)
_LEADING_BRACKET_TAG_RE = re.compile(r"^(?:\s*(?:\[[^\]]*\]|【[^】]*】))+")
_TRAILING_BRACKET_TAG_RE = re.compile(r"(?<=\S)\s*\[[^\[\]\n]+\]\s*$")
_DECORATIVE_BRACKET_RE = re.compile(r"【[^】]*】")
_PIPE_UPLOAD_PREFIX_RE = re.compile(
    r"^(?:official\s+|special\s+|color\s+coded\s+)*"
    r"(?:m\s*/\s*v|mv|music\s+video|lyric(?:s)?(?:\s+video)?|dance\s+practice(?:\s+video)?|"
    r"dance\s+performance(?:\s+video)?|performance(?:\s+(?:video|clip|stage))?|"
    r"live\s+(?:clip|stage|performance)|stage\s+cam|visualizer|audio(?:\s+clip)?)$",
    re.IGNORECASE,
)
_TRAILING_UPLOAD_SUFFIX_RE = re.compile(
    r"(?:\s+"
    r"(?:official\s+(?:music\s+video|m\s*/\s*v|mv|video|lyric(?:s)?\s+video|audio|"
    r"choreography|dance\s+(?:practice|performance)(?:\s+video)?|performance(?:\s+video)?|visualizer)"
    r"|special\s+(?:stage(?:\s+performance)?|performance(?:\s+(?:video|movie))?)"
    r"|dance\s+(?:practice|performance)(?:\s+video)?"
    r"|choreography(?:\s+(?:practice\s+)?video)?"
    r"|performance\s+(?:video|movie|clip|film)"
    r"|concert\s+live\s+clip|live\s+(?:clip|stage|performance)"
    r"|music\s+video|lyric(?:s)?\s+video|stage\s+cam|visualizer|m\s*/\s*v|mv"
    r"|-\s*(?:sped[\s-]?up|slowed|bonus\s+track|(?:jp|jpn|kr|kor|en|eng|japanese|korean|english)\s+ver(?:sion)?\.?)"
    r"))+\s*$",
    re.IGNORECASE,
)
_HANGUL_RE = re.compile(r"[\uAC00-\uD7A3]")
_KANA_RE = re.compile(r"[\u3040-\u30FF]")
_CJK_OR_HANGUL_RE = re.compile(r"[\uAC00-\uD7A3\u3040-\u30FF\u4E00-\u9FFF]")
_LATIN_RE = re.compile(r"[A-Za-z]")


class _InnerTubeSearchError(RuntimeError):
    """Raised when quota-free InnerTube channel search fails or returns an unrecognized response."""


@dataclass(frozen=True)
class SongTarget:
    song_id: int
    genre: str
    anchor_channel_id: str
    artist_names: tuple[str, ...]
    title_variants: tuple[str, ...]
    franchise_terms: tuple[str, ...]
    canonical_title: str
    canonical_variants: tuple[str, ...] = ()
    total_views: int = 0


@dataclass(frozen=True)
class CandidateVerdict:
    admitted: bool
    video_kind: str | None = None
    reason: str = ""
    match_tier: int = 0


def _norm_key(text: str) -> str:
    """Normalize a song or artist string to lowercase ASCII/Hangul/CJK word tokens."""
    clean = normalize_text(text)
    decomposed = unicodedata.normalize("NFKD", clean)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    # Collapse apostrophes inside contractions ("It's" -> "its", "God's" -> "gods").
    no_apos = re.sub(r"(?<=\w)['’](?=\w)", "", stripped)
    spaced = _NON_WORD_RE.sub(" ", no_apos)
    return _SPACE_RE.sub(" ", spaced).strip().lower()


def _runs_text(node) -> str:
    if not isinstance(node, dict):
        return ""
    if isinstance(node.get("simpleText"), str):
        return node["simpleText"].strip()
    return "".join(
        run.get("text", "")
        for run in node.get("runs", [])
        if isinstance(run, dict)
    ).strip()


def _extract_channel_search_page(data: dict) -> list[dict]:
    from registry.art_tracks import _walk_renderers

    if not isinstance(data, dict):
        raise _InnerTubeSearchError("channel search response is not a JSON object")
    if "error" in data:
        err_msg = (data.get("error") or {}).get("message") or str(data["error"])
        raise _InnerTubeSearchError(f"InnerTube error: {err_msg}")
    for alert in _walk_renderers(data, "alertRenderer"):
        if str(alert.get("type") or "").upper() == "ERROR":
            raise _InnerTubeSearchError(_runs_text(alert.get("text")) or "channel error")

    browse = (data.get("contents") or {}).get("twoColumnBrowseResultsRenderer")
    tabs = browse.get("tabs") if isinstance(browse, dict) else None
    if not isinstance(tabs, list):
        raise _InnerTubeSearchError("unrecognized channel search response (missing browse tabs)")

    selected_tab = next(
        (tab.get("expandableTabRenderer") for tab in tabs
         if isinstance(tab, dict) and isinstance(tab.get("expandableTabRenderer"), dict)
         and tab["expandableTabRenderer"].get("selected")),
        None,
    )
    section_list = (selected_tab.get("content") or {}).get("sectionListRenderer") if selected_tab else None
    if not isinstance(section_list, dict):
        raise _InnerTubeSearchError("unrecognized channel search response (missing search tab)")

    items: list[dict] = []
    seen: set[str] = set()
    saw_video_node = saw_recognized_non_video = False
    for section in section_list.get("contents") or []:
        item_section = section.get("itemSectionRenderer") if isinstance(section, dict) else None
        if not isinstance(item_section, dict):
            continue
        contents = item_section.get("contents") or []
        if not contents:
            saw_recognized_non_video = True
        for entry in contents:
            if not isinstance(entry, dict):
                continue
            if any(key in entry for key in _RECOGNIZED_NON_VIDEO_RENDERERS):
                saw_recognized_non_video = True
                if "videoRenderer" not in entry:
                    continue
            renderer = entry.get("videoRenderer")
            if not isinstance(renderer, dict):
                continue
            saw_video_node = True
            vid, title = renderer.get("videoId"), _runs_text(renderer.get("title"))
            if not vid or not title or vid in seen:
                continue
            seen.add(vid)
            is_short = bool((renderer.get("navigationEndpoint") or {}).get("reelWatchEndpoint"))
            duration = catalog._parse_duration_badge(_runs_text(renderer.get("lengthText")))
            if duration is None:
                for overlay in renderer.get("thumbnailOverlays") or []:
                    badge = (overlay.get("thumbnailOverlayTimeStatusRenderer") or {}) if isinstance(overlay, dict) else {}
                    if str(badge.get("style") or "").upper() == "SHORTS":
                        is_short, duration = True, 0
                        break
                    if (parsed := catalog._parse_duration_badge(_runs_text(badge.get("text")))) is not None:
                        duration = parsed
                        break
            item = {"video_id": vid, "title": normalize_text(title)}
            if duration is not None:
                item["duration"] = duration
            if is_short:
                item["is_short"] = True
            items.append(item)

    if saw_video_node and not items:
        raise _InnerTubeSearchError("unrecognized channel search response (videoRenderer had no parseable items)")
    if not items and not saw_recognized_non_video and section_list.get("contents"):
        raise _InnerTubeSearchError("unrecognized channel search response (no video or empty-state renderer)")
    return items


def search_channel_innertube(channel_id: str, query: str, *, session=None) -> list[dict]:
    """Search one YouTube channel via quota-free InnerTube browse search."""
    if not channel_id.startswith("UC") or len(channel_id) < 3:
        raise _InnerTubeSearchError(f"unsupported channel ID {channel_id!r}")
    owns_session = session is None
    client = requests.Session() if owns_session else session
    payload = {
        "context": {"client": _INNERTUBE_CLIENT_CONTEXT},
        "browseId": channel_id,
        "params": _CHANNEL_SEARCH_PARAMS,
        "query": query,
    }
    try:
        try:
            response = client.post(_INNERTUBE_BROWSE_URL, json=payload, headers=_INNERTUBE_HEADERS, timeout=_REQUEST_TIMEOUT)
            response.raise_for_status()
            data = response.json()
        except (requests.RequestException, ValueError, TypeError) as err:
            raise _InnerTubeSearchError(f"channel search request failed: {err}") from err
        return _extract_channel_search_page(data)
    finally:
        if owns_session:
            client.close()


def _clean_song_slot(raw: str) -> str:
    text = normalize_text(raw).strip()
    text = _SHOW_PAREN_RE.sub(" ", text).strip()
    text = _INLINE_SHOW_TAIL_RE.sub("", text).strip()
    text = _INLINE_VER_SUFFIX_RE.sub("", text).strip()
    text = _FEAT_TAIL_RE.sub("", text).strip()
    text = text.strip(" \t\r\n'\"‘’“”-–|:/")
    return _SPACE_RE.sub(" ", text).strip()


def _extract_quoted_texts(text: str) -> list[str]:
    out: list[str] = []
    for match in _ANY_QUOTED_RE.finditer(text):
        quoted = next((g for g in match.groups() if g), "").strip()
        if quoted:
            out.append(quoted)
    return out


def _is_clean_name_phrase(text: str) -> bool:
    clean = normalize_text(text).strip()
    if not clean or _ANY_QUOTED_RE.search(clean) or re.search(r'[?!;:"“”]', clean):
        return False
    tokens = _CREDIT_TOKEN_RE.findall(clean)
    if not tokens or len(tokens) > 4:
        return False
    for tok in tokens:
        if re.sub(r"['’]", "", tok).lower() in _NON_CREDIT_WORDS:
            return False
    return True


def _key_matches_target_artist(
    key: str, target_keys: set[str], target_mains: set[str], alias_to_main: dict[str, str] | None,
) -> bool:
    if not key:
        return False
    if key in target_keys or key in target_mains:
        return True
    main = alias_to_main.get(key) if alias_to_main else None
    return bool(main and (main in target_keys or main in target_mains))


def _matches_exact_artist(
    chunk: str,
    target_keys: set[str],
    *,
    artist_index=None,
    alias_to_main: dict[str, str] | None = None,
    target_mains: set[str] | None = None,
) -> bool:
    clean = normalize_text(chunk).strip()
    if not clean or _ANY_QUOTED_RE.search(clean):
        return False
    mains = target_mains or set()
    if _key_matches_target_artist(_norm_key(clean), target_keys, mains, alias_to_main):
        return True
    if artist_index:
        for form in song_grouping._strict_unit_forms(clean):
            hit = artist_index._match_whole_form(form, strict=True)
            if hit is not None and _key_matches_target_artist(_norm_key(hit[1]), target_keys, mains, alias_to_main):
                return True
    paren = re.match(r"^([^\(\)]+?)\s*\(([^\(\)]+)\)\s*$", clean)
    if paren:
        outer, inner = paren.group(1).strip(), paren.group(2).strip()
        outer_hit = _key_matches_target_artist(_norm_key(outer), target_keys, mains, alias_to_main)
        inner_hit = _key_matches_target_artist(_norm_key(inner), target_keys, mains, alias_to_main)
        return (outer_hit and (inner_hit or _is_clean_name_phrase(inner))) or (inner_hit and _is_clean_name_phrase(outer))
    return False


def _match_artist_slot(
    slot: str,
    artist_names: tuple[str, ...],
    franchise_terms: tuple[str, ...] = (),
    *,
    artist_index=None,
    alias_to_main: dict[str, str] | None = None,
    main_names_by_key: dict[str, str] | None = None,
) -> str | None:
    text = normalize_text(slot).strip() if slot else ""
    if not text or _ANY_QUOTED_RE.search(text):
        return None
    target_keys = {_norm_key(name) for name in artist_names if _norm_key(name)}
    if not target_keys:
        return None
    target_mains = {alias_to_main[k] for k in target_keys if k in alias_to_main} if alias_to_main else set()
    match_kw = {"artist_index": artist_index, "alias_to_main": alias_to_main, "target_mains": target_mains}
    if _matches_exact_artist(text, target_keys, **match_kw):
        return text

    # Strip one trailing group/franchise affiliation like "from KPop Demon Hunters" or "(of BTS)".
    franchise_keys = {_norm_key(t) for t in franchise_terms if _norm_key(t)}
    aff_match = _AFFILIATION_TAIL_RE.search(text)
    if aff_match:
        aff = (aff_match.group("p_aff") or aff_match.group("t_aff") or "").strip()
        prefix = text[:aff_match.start()].strip()
        aff_key = _norm_key(aff)
        if prefix and (aff_key in franchise_keys or aff_key in target_keys or _is_clean_name_phrase(aff)):
            text = prefix
            if _matches_exact_artist(text, target_keys, **match_kw):
                return text

    # Preserve target artist names (and alias main names) containing credit joiners (e.g. "Tomorrow X Together").
    mask_names = list(artist_names)
    if main_names_by_key:
        mask_names.extend(main_names_by_key[mk] for mk in target_mains if mk in main_names_by_key)
    masked = text
    placeholders: dict[str, str] = {}
    for idx, name in enumerate(mask_names):
        clean_name = normalize_text(name).strip()
        if not clean_name or not _CREDIT_JOINER_RE.search(clean_name):
            continue
        pat = re.compile(rf"(?<!\w){re.escape(clean_name)}(?!\w)", re.IGNORECASE)
        m = pat.search(masked)
        if m:
            token = f"__TARGET_{idx}__"
            masked = pat.sub(token, masked)
            placeholders[token] = m.group(0)

    if _EDGE_JOINER_RE.search(masked):
        return None
    chunks = [c.strip() for c in _CREDIT_JOINER_RE.split(masked) if c.strip()]
    matched_chunk: str | None = None
    for chunk in chunks:
        if chunk in placeholders:
            matched_chunk = matched_chunk or placeholders[chunk]
        elif _matches_exact_artist(chunk, target_keys, **match_kw):
            matched_chunk = matched_chunk or chunk
        elif not _is_clean_name_phrase(chunk):
            return None
    return matched_chunk


def _matches_any_artist(
    slot: str,
    artist_names: tuple[str, ...],
    franchise_terms: tuple[str, ...] = (),
) -> bool:
    return _match_artist_slot(slot, artist_names, franchise_terms) is not None


def _matches_any_franchise(text: str, franchise_terms: tuple[str, ...]) -> bool:
    if not franchise_terms:
        return False
    text_key = _norm_key(text)
    for term in franchise_terms:
        term_key = _norm_key(term)
        if term_key and re.search(rf"(?<!\w){re.escape(term_key)}(?!\w)", text_key):
            return True
    return False


def _match_song_slot(raw_song_slot: str, target_variants: tuple[str, ...]) -> str | None:
    cleaned = _clean_song_slot(raw_song_slot)
    if not cleaned:
        return None
    cleaned_key = _norm_key(cleaned)
    if not cleaned_key:
        return None
    target_keys = {_norm_key(v) for v in target_variants if _norm_key(v)}
    if not target_keys:
        return None

    # Reject multi-song medleys separated by '/', '+', or ' & ' unless the target title itself contains it.
    if _MEDLEY_SEP_RE.search(cleaned):
        raw_lower = cleaned.lower()
        target_raw_lowers = {v.lower() for v in target_variants}
        if raw_lower not in target_raw_lowers and cleaned_key not in target_keys:
            return None
        parts = [p.strip() for p in _MEDLEY_SEP_RE.split(cleaned) if p.strip()]
        if len(parts) >= 2 and cleaned_key not in target_keys:
            return None

    if cleaned_key in target_keys:
        return cleaned

    # Also check quoted song title inside a decorated song slot like `"Dynamite" (Official Audio)`.
    quoted_list = _extract_quoted_texts(raw_song_slot)
    if len(quoted_list) == 1:
        q_clean = _clean_song_slot(quoted_list[0])
        if _norm_key(q_clean) in target_keys and not _MEDLEY_SEP_RE.search(q_clean):
            return q_clean
    return None


def _parse_performance_slots(
    title: str,
    source_cfg: dict,
) -> list[tuple[str, str, bool]]:
    """
    Extract candidate (performer_slot, song_slot, franchise_only) parses from a
    performance-source title. Returns an empty list if the title does not follow
    a recognized music-performance structure.
    """
    norm = normalize_text(title).strip()
    pipe_parts = [p.strip() for p in _PIPE_SEP_RE.split(norm) if p.strip()]
    primary = pipe_parts[0] if pipe_parts else norm
    trailing_pipes = pipe_parts[1:]
    core_no_parens = _SHOW_PAREN_RE.sub(" ", primary).strip()
    core_no_parens = _INLINE_SHOW_TAIL_RE.sub("", core_no_parens).strip()
    core_no_parens = _SPACE_RE.sub(" ", core_no_parens).strip()
    core = _INLINE_SHOW_TAIL_RE.sub("", primary).strip()

    parses: list[tuple[str, str, bool]] = []

    # 1. "Artist Performs/Sings Song ..."
    perf_match = _PERFORMS_RE.match(core)
    if perf_match:
        performer = perf_match.group("performer").strip()
        rest = perf_match.group("rest").strip()
        quoted = _extract_quoted_texts(rest)
        if len(quoted) == 1:
            parses.append((performer, quoted[0], False))
        elif not quoted:
            parses.append((performer, rest, False))

    # 2. "Artist: Song" (Fallon, SNL, Colbert)
    if ":" in core_no_parens:
        left, right = core_no_parens.split(":", 1)
        left = _LEADING_WATCH_RE.sub("", left).strip()
        right = right.strip()
        if left and right and not _SHOW_SEGMENT_RE.fullmatch(left):
            parses.append((left, right, False))

    # 3. "Artist - Song" and inverted `"Song" - Artist` (Kimmel, BBC Radio 1, FIRST TAKE, COLORS, Colbert)
    dash_parts = re.split(r"\s+[-–]\s+", core_no_parens, maxsplit=1)
    if len(dash_parts) == 2:
        left, right = dash_parts[0].strip(), dash_parts[1].strip()
        if left and right:
            left_quotes = _extract_quoted_texts(left)
            if left_quotes and not _extract_quoted_texts(right):
                parses.append((right, left_quotes[0], False))
            parses.append((left, right, False))

    # 4. Late-night / TV quoted title: `ITZY "SNEAKERS"`
    if source_cfg.get("category") == "tv":
        q_title = _QUOTED_TITLE_RE.match(core_no_parens)
        if q_title:
            parses.append((q_title.group("performer").strip(), q_title.group("song").strip(), False))

    # 5. Editorial award/TV performance with pure performer credit before the stage verb:
    #    `ROSÉ & Bruno Mars Open The 2026 Grammys With A Rock-Fueled "APT." Performance`
    #    `BTS Is "Dynamite" In Their Animated 2020 VMA Performance`
    stage_match = _EDITORIAL_STAGE_VERB_RE.match(primary)
    if stage_match and _STAGE_EVENT_WITH_RE.search(norm):
        rest_quotes = _extract_quoted_texts(stage_match.group("rest"))
        if len(rest_quotes) == 1:
            parses.append((stage_match.group("performer").strip(), rest_quotes[0], False))
    elif _EDITORIAL_PERF_RE.search(norm):
        is_match = _EDITORIAL_IS_RE.match(primary)
        if is_match:
            rest_quotes = _extract_quoted_texts(is_match.group("rest"))
            if len(rest_quotes) == 1:
                parses.append((is_match.group("performer").strip(), rest_quotes[0], False))

    # 6. Soundtrack / official-format upload with quoted song first:
    #    `"Golden" KPop Demon Hunters (Soundtrack from the Netflix Film) | HUNTR/X`
    #    `"Golden" Official Choreography | KPop Demon Hunters | Netflix`
    if source_cfg.get("soundtrack"):
        primary_quotes = _extract_quoted_texts(primary)
        if len(primary_quotes) == 1:
            song_cand = primary_quotes[0]
            non_show_tails = [
                seg for seg in trailing_pipes if not _SHOW_SEGMENT_RE.fullmatch(seg.strip())
            ]
            if non_show_tails:
                parses.append((" ".join(non_show_tails), song_cand, False))
            parses.append(("", song_cand, True))

    return parses


def _classify_performance_kind(title: str, source_cfg: dict) -> str:
    norm = normalize_text(title)
    if _OFFICIAL_CHOREO_RE.search(norm):
        return "dance_practice"
    if _OFFICIAL_LYRIC_RE.search(norm):
        return "lyric"
    if _SOUNDTRACK_AUDIO_RE.search(norm) and not _OFFICIAL_MV_RE.search(norm):
        return "audio"
    if _COLORS_PERF_RE.search(norm):
        return "performance"
    if _OFFICIAL_PERF_RE.search(norm):
        return "performance"
    if _OFFICIAL_MV_RE.search(norm):
        return "mv"
    if _LIVE_STAGE_HINT_RE.search(norm) or _PERFORMS_RE.match(norm):
        return "stage"
    default_kind = source_cfg.get("default_kind") or "stage"
    return default_kind if default_kind in mv_filter.VIDEO_KINDS else "stage"


def _target_canonical_variants(target: SongTarget) -> tuple[str, ...]:
    if target.canonical_variants:
        return target.canonical_variants
    if target.canonical_title:
        derived = _extract_canonical_variants(target.canonical_title, target.artist_names)
        if derived:
            return derived
    return target.title_variants


def _replace_phrase_once(text: str, phrase: str, replacement: str, *, start_hint: int = 0) -> str:
    clean = normalize_text(phrase).strip()
    if not clean:
        return text
    parts = [re.sub(r"['’]", "['’]", re.escape(tok)) for tok in clean.split()]
    body = r"\s+".join(parts)
    prefix = r"(?<!\w)" if clean[0].isalnum() else ""
    suffix = r"(?!\w)" if clean[-1].isalnum() else ""
    pat = re.compile(prefix + body + suffix, re.IGNORECASE)
    if start_hint > 0:
        m = pat.search(text, pos=start_hint)
        if m:
            return text[:m.start()] + replacement + text[m.end():]
    m = pat.search(text)
    if m:
        return text[:m.start()] + replacement + text[m.end():]
    return text


def _block_reason_outside_slots(
    norm: str,
    matched_song: str,
    matched_artist: str,
    song_slot: str,
    source_cfg: dict,
) -> str:
    slot_pos = norm.lower().find(song_slot.lower()) if song_slot else -1
    hint = slot_pos if slot_pos >= 0 else 0
    outside = _replace_phrase_once(norm, matched_song, " ", start_hint=hint)
    if matched_artist:
        outside = _replace_phrase_once(outside, matched_artist, " ")
    if _NON_PERFORMANCE_RE.search(outside):
        return "non_performance"
    # Mask the matched song as a quoted placeholder so song words like "COVER" or "FOCUS"
    # do not trigger title-level format/cover filters outside the song name.
    mv_text = _replace_phrase_once(norm, matched_song, '"SONG"', start_hint=hint)
    if mv_filter.is_explicitly_blocked_title(
        mv_text, channel_name=source_cfg.get("display_name"), attach_only=True,
    ):
        return "explicitly_blocked"
    return ""


def _pre_gate_candidate(
    title: str,
    source_cfg: dict,
    *,
    duration: int | None = None,
    tags: list[str] | tuple[str, ...] | None = None,
    description: str | None = None,
    contains_synthetic_media: bool = False,
    is_short: bool = False,
) -> tuple[str, list[tuple[str, str, bool]] | None, str]:
    norm = normalize_text(title).strip()
    if not norm:
        return norm, None, "empty_title"
    if is_short:
        return norm, None, "short"
    if duration is not None and (duration < mv_filter.MIN_DURATION or duration > mv_filter.MAX_DURATION):
        return norm, None, "duration"
    if contains_synthetic_media:
        return norm, None, "synthetic_media"
    if mv_filter.contains_ai_music_marker(norm, tags=tags, description=description):
        return norm, None, "ai_music"
    if mv_filter.contains_non_vocal_tag(tags):
        return norm, None, "non_vocal"
    if source_cfg.get("require_format_marker") and not _EXPLICIT_FORMAT_RE.search(norm):
        return norm, None, "missing_format_marker"

    parses = _parse_performance_slots(norm, source_cfg)
    if not parses:
        return norm, None, "unstructured_title"
    return norm, parses, ""


def _candidate_song_slot_keys(parses: list[tuple[str, str, bool]]) -> set[str]:
    keys: set[str] = set()
    for _, song_slot, _ in parses:
        cleaned = _clean_song_slot(song_slot)
        if cleaned:
            key = _norm_key(cleaned)
            if key:
                keys.add(key)
        for quoted in _extract_quoted_texts(song_slot):
            q_clean = _clean_song_slot(quoted)
            if q_clean:
                q_key = _norm_key(q_clean)
                if q_key:
                    keys.add(q_key)
    return keys


def _evaluate_target_on_parses(
    target: SongTarget,
    norm: str,
    parses: list[tuple[str, str, bool]],
    source_cfg: dict,
    *,
    artist_index=None,
    alias_to_main: dict[str, str] | None = None,
    main_names_by_key: dict[str, str] | None = None,
) -> CandidateVerdict:
    canonical_variants = _target_canonical_variants(target)
    best_tier = 0
    blocked_reason = ""
    for performer_slot, song_slot, franchise_only in parses:
        matched_song = _match_song_slot(song_slot, canonical_variants) if canonical_variants else None
        tier = 3 if matched_song else 0
        if not matched_song and (matched_song := _match_song_slot(song_slot, target.title_variants)):
            tier = 2
        if tier <= best_tier or not matched_song:
            continue
        if franchise_only:
            if not (source_cfg.get("soundtrack") and _EXPLICIT_FORMAT_RE.search(norm)
                    and _matches_any_franchise(norm, target.franchise_terms)):
                continue
            matched_artist = ""
        else:
            matched_artist = _match_artist_slot(
                performer_slot, target.artist_names, target.franchise_terms,
                artist_index=artist_index, alias_to_main=alias_to_main, main_names_by_key=main_names_by_key,
            )
            if not matched_artist:
                continue
        if block := _block_reason_outside_slots(norm, matched_song, matched_artist, song_slot, source_cfg):
            blocked_reason = blocked_reason or block
            continue
        best_tier = tier

    if best_tier == 0:
        return CandidateVerdict(False, reason=blocked_reason or "artist_or_song_mismatch")
    return CandidateVerdict(True, video_kind=_classify_performance_kind(norm, source_cfg), reason="admitted", match_tier=best_tier)


def _strip_at_event_tail(text: str) -> str:
    """Strip an unquoted trailing `@ ...` venue, broadcast, or handle suffix."""
    in_single = False
    in_double = False
    cjk_depth = 0
    for idx, ch in enumerate(text):
        if ch in ("「", "『"):
            cjk_depth += 1
        elif ch in ("」", "』") and cjk_depth > 0:
            cjk_depth -= 1
        elif ch in ('"', "“", "”") and cjk_depth == 0:
            in_double = not in_double
        elif ch in ("'", "‘", "’") and cjk_depth == 0 and not in_double:
            prev_w = idx > 0 and text[idx - 1].isalnum()
            next_w = idx + 1 < len(text) and text[idx + 1].isalnum()
            if not (prev_w and next_w):
                in_single = not in_single
        elif ch == "@" and not in_single and not in_double and cjk_depth == 0:
            if idx == 0 or text[idx - 1].isspace():
                return text[:idx].strip()
    return text


def _strip_bracketed_noise(text: str) -> str:
    # Remove tour/event 『...』 quotes before extracting song quotes so nested
    # tour names like 『... World Tour “MANIAC” ...』 do not leak as song titles.
    text = re.sub(
        r"『([^』\n]+)』",
        lambda m: " " if _TITLE_EVENT_MARKER_RE.search(m.group(1)) else m.group(0),
        text,
    )
    text = _LEADING_BRACKET_TAG_RE.sub("", _DECORATIVE_BRACKET_RE.sub(" ", text)).strip()
    for _ in range(2):
        prev = text
        for pat in (r"\[([^\[\]\n]+)\]", r"\(([^\(\)\n]+)\)"):
            text = re.sub(
                pat,
                lambda m: " " if (_TITLE_EVENT_MARKER_RE.search(m.group(1)) or _TITLE_PAREN_NOISE_RE.search(m.group(1))) else m.group(0),
                text,
            )
        if text == prev:
            break
    while _TRAILING_BRACKET_TAG_RE.search(text):
        text = _TRAILING_BRACKET_TAG_RE.sub("", text).strip()
    # Strip an album quote only when another quote remains for the track title.
    if len(_extract_quoted_texts(text)) >= 2:
        text = _ALBUM_QUOTE_RE.sub(" ", text)
    return _SPACE_RE.sub(" ", _strip_at_event_tail(text)).strip()


def _strip_leading_artists(text: str, artist_names: tuple[str, ...]) -> str:
    cur = text.strip()
    ordered = sorted(
        (normalize_text(a).strip() for a in artist_names if normalize_text(a).strip()),
        key=len,
        reverse=True,
    )
    if not ordered:
        return cur
    for _ in range(4):
        matched = False
        for a in ordered:
            m = re.match(
                rf"^(?:\(\s*)?{re.escape(a)}(?:\s*\))?(?=$|[\s\(\[\-–_:|/])",
                cur,
                re.IGNORECASE,
            )
            if m:
                rest = cur[m.end():].lstrip(" \t-–_:|/")
                cur = rest
                matched = True
                break
        if not matched:
            break
    return cur.strip()


def _is_artist_credit_segment(seg: str, artist_names: tuple[str, ...]) -> bool:
    clean = normalize_text(seg).strip()
    if not clean or _ANY_QUOTED_RE.search(clean):
        return False
    if _matches_any_artist(clean, artist_names):
        return True
    stripped = _strip_leading_artists(clean, artist_names)
    if not stripped:
        return True
    # Handle artist + parenthesized alias or script gloss like "(G)I-DLE ((여자)아이들)"
    # or "aespa エスパ 에스파".
    no_parens = re.sub(r"\([^\(\)]*\)", " ", stripped).strip()
    no_parens = _strip_leading_artists(no_parens, artist_names)
    if not no_parens:
        return True
    if stripped != clean and len(no_parens.split()) <= 2 and _CJK_OR_HANGUL_RE.search(no_parens):
        return True
    return False


def _select_title_pipe_segment(raw: str, artist_names: tuple[str, ...]) -> tuple[str, bool]:
    parts = [p.strip() for p in _PIPE_SEP_RE.split(raw) if p.strip()]
    if len(parts) <= 1:
        return raw.strip(), False
    for idx, seg in enumerate(parts):
        if idx + 1 < len(parts):
            if _PIPE_UPLOAD_PREFIX_RE.fullmatch(seg):
                continue
            if _is_artist_credit_segment(seg, artist_names) and not _TITLE_EVENT_MARKER_RE.search(parts[idx + 1]):
                continue
        return seg, idx + 1 < len(parts)
    return parts[0], len(parts) > 1


def _clean_extracted_variant(raw: str) -> str:
    text = _clean_song_slot(raw)
    text = _TRAILING_UPLOAD_SUFFIX_RE.sub("", text).strip()
    text = _clean_song_slot(text)
    return text


def _extract_bilingual_parts(text: str, *, allow_same_script: bool = True) -> list[str]:
    clean = normalize_text(text).strip()
    if not clean:
        return []
    parts = [clean]
    # Split patterns like "작은 것들을 위한 시 (Boy With Luv)" or "GANGNAM STYLE(강남스타일)".
    paren = re.match(r"^([^\(\)]+?)\s*\(([^\(\)]+)\)\s*$", clean)
    if paren:
        outer = paren.group(1).strip()
        inner = paren.group(2).strip()
        if outer and inner:
            if _TITLE_EVENT_MARKER_RE.search(inner) or _TITLE_PAREN_NOISE_RE.search(inner):
                return [outer]
            if _PIPE_UPLOAD_PREFIX_RE.fullmatch(outer):
                return [inner]
            if _MEDLEY_SEP_RE.search(outer):
                return [clean]
            outer_cjk = bool(_CJK_OR_HANGUL_RE.search(outer))
            inner_cjk = bool(_CJK_OR_HANGUL_RE.search(inner))
            outer_lat = bool(_LATIN_RE.search(outer))
            inner_lat = bool(_LATIN_RE.search(inner))
            different_script = (outer_cjk and inner_lat and not inner_cjk) or (
                inner_cjk and outer_lat and not outer_cjk
            )
            inner_is_single_latin = not inner_cjk and len(_norm_key(inner)) <= 1
            if different_script or (allow_same_script and not inner_is_single_latin):
                parts.extend([outer, inner])
            else:
                parts.append(outer)
    return parts


def _extract_song_slot_info(raw: str, artist_names: tuple[str, ...]) -> tuple[str, bool]:
    norm = normalize_text(raw).strip()
    if not norm:
        return "", False
    segment, has_trailing_pipe = _select_title_pipe_segment(norm, artist_names)
    cleaned = _strip_bracketed_noise(segment)
    if not cleaned:
        return "", has_trailing_pipe

    quoted = _extract_quoted_texts(cleaned)
    if len(quoted) == 1:
        return quoted[0], False

    # Split "Artist - Song", "Artist _ Song", or "Song - Artist".
    sep_parts = re.split(r"\s+[-–_]\s+", cleaned, maxsplit=1)
    if len(sep_parts) == 2:
        left, right = sep_parts[0].strip(), sep_parts[1].strip()
        left_artist = _is_artist_credit_segment(left, artist_names)
        right_artist = _is_artist_credit_segment(right, artist_names)
        if left_artist and not right_artist:
            return right, has_trailing_pipe
        if right_artist and not left_artist:
            return left, has_trailing_pipe
        if left_artist:
            return right, has_trailing_pipe

    # Strip only a leading artist prefix so song titles containing the artist name
    # (e.g. "Run BTS", "like JENNIE") are preserved verbatim.
    without_leading = _strip_leading_artists(cleaned, artist_names)
    if without_leading and without_leading != cleaned:
        # Handle "BTS (방탄소년단) Dynamite" where an alias paren follows the leading artist.
        paren_after = re.match(r"^\(([^\(\)]+)\)\s+(.+)$", without_leading)
        if paren_after and _is_artist_credit_segment(paren_after.group(1), artist_names):
            without_leading = paren_after.group(2).strip()
        return without_leading, has_trailing_pipe
    return cleaned, has_trailing_pipe


def _is_format_only_variant(text: str) -> bool:
    return bool(_PIPE_UPLOAD_PREFIX_RE.fullmatch(text))


def _extract_canonical_variants(
    canonical_title: str,
    artist_names: tuple[str, ...],
) -> tuple[str, ...]:
    if not canonical_title:
        return ()
    slot, _ = _extract_song_slot_info(canonical_title, artist_names)
    cleaned = _clean_extracted_variant(slot)
    if not cleaned:
        return ()
    artist_keys = {_norm_key(a) for a in artist_names if _norm_key(a)}
    variants: list[str] = []
    seen: set[str] = set()
    for piece in _extract_bilingual_parts(cleaned, allow_same_script=True):
        piece_clean = _clean_extracted_variant(piece)
        key = _norm_key(piece_clean)
        if not key or key in seen or key in artist_keys or _is_format_only_variant(piece_clean):
            continue
        seen.add(key)
        variants.append(piece_clean)
    return tuple(variants)


def _extract_title_variants(
    canonical_title: str,
    member_titles: list[str],
    artist_names: tuple[str, ...],
) -> tuple[str, ...]:
    canonical_variants = _extract_canonical_variants(canonical_title, artist_names)
    variants: list[str] = list(canonical_variants)
    seen: set[str] = {_norm_key(v) for v in variants if _norm_key(v)}
    artist_keys = {_norm_key(a) for a in artist_names if _norm_key(a)}

    canon_keys = set(seen)
    canon_compact = {k.replace(" ", "") for k in canon_keys}
    canon_has_latin = any(_LATIN_RE.search(v) for v in canonical_variants)
    canon_has_cjk = any(_CJK_OR_HANGUL_RE.search(v) for v in canonical_variants)
    # Extract clean script-only halves from mixed-script canonical variants
    # (e.g. "In the morning" from "마.피.아. In the morning").
    canon_script_halves: set[str] = set()
    for cv in canonical_variants:
        if _CJK_OR_HANGUL_RE.search(cv) and _LATIN_RE.search(cv):
            latin_only = _norm_key(_CJK_OR_HANGUL_RE.sub(" ", cv))
            cjk_only = _norm_key(_LATIN_RE.sub(" ", cv))
            if latin_only:
                canon_script_halves.add(latin_only)
            if cjk_only:
                canon_script_halves.add(cjk_only)

    def _add(piece_clean: str) -> None:
        key = _norm_key(piece_clean)
        if not key or key in seen or key in artist_keys or _is_format_only_variant(piece_clean):
            return
        seen.add(key)
        variants.append(piece_clean)

    for raw in member_titles:
        if not raw:
            continue
        slot, is_broadcast_piped = _extract_song_slot_info(raw, artist_names)
        cleaned = _clean_extracted_variant(slot)
        if not cleaned:
            continue
        if is_broadcast_piped:
            # On unquoted piped broadcast titles like "Artist - Song (Show) | Channel",
            # do not harvest parenthesized show/series suffixes as standalone song variants.
            paren = re.match(r"^([^\(\)]+?)\s*\(([^\(\)]+)\)\s*$", cleaned)
            if paren:
                outer = _clean_extracted_variant(paren.group(1))
                inner = _clean_extracted_variant(paren.group(2))
                ok, ik = _norm_key(outer), _norm_key(inner)
                if ok in canon_keys or ok.replace(" ", "") in canon_compact:
                    raw_pieces = [outer]
                elif ik in canon_keys or ik.replace(" ", "") in canon_compact:
                    raw_pieces = [outer, inner]
                else:
                    raw_pieces = [outer]
            else:
                raw_pieces = [cleaned]
        else:
            raw_pieces = [_clean_extracted_variant(p) for p in _extract_bilingual_parts(cleaned, allow_same_script=False)]
        pieces = [p for p in raw_pieces if p and _norm_key(p) and _norm_key(p) not in artist_keys]
        if not pieces:
            continue

        # Accept all pieces of a bilingual member title when one piece matches canonical
        # (e.g. "사랑을 했다 (LOVE SCENARIO)" paired with canonical "LOVE SCENARIO").
        matches_canon = any(
            _norm_key(p) in canon_keys or _norm_key(p).replace(" ", "") in canon_compact
            for p in pieces
        )
        if matches_canon:
            for p in pieces:
                if not _TITLE_EVENT_MARKER_RE.search(p) and not _is_format_only_variant(p):
                    _add(p)
            continue

        for p in pieces:
            pk = _norm_key(p)
            if pk in canon_script_halves:
                _add(p)
                continue
            if _TITLE_EVENT_MARKER_RE.search(p) or _is_format_only_variant(p):
                continue
            if len(pk) <= 1 or pk.isdigit():
                continue
            has_lat = bool(_LATIN_RE.search(p))
            has_cjk = bool(_CJK_OR_HANGUL_RE.search(p))
            # Allow a clean alternate-script translation when canonical lacks that script
            # (e.g. English Art Track for a Hangul-only canonical MV).
            if (not canon_has_latin and has_lat and not has_cjk) or (not canon_has_cjk and has_cjk and not has_lat):
                _add(p)
            elif not canonical_variants:
                _add(p)

    return tuple(variants)


def _extract_franchise_terms(member_titles: list[str], artist_names: tuple[str, ...]) -> tuple[str, ...]:
    terms: list[str] = []
    seen: set[str] = set()
    for title in member_titles:
        norm = normalize_text(title)
        parts = [p.strip() for p in _PIPE_SEP_RE.split(norm) if p.strip()]
        for seg in parts[1:]:
            if _FRANCHISE_IGNORE_RE.match(seg) or _SHOW_SEGMENT_RE.fullmatch(seg):
                continue
            if _matches_any_artist(seg, artist_names):
                continue
            key = _norm_key(seg)
            if key and len(key) >= 4 and key not in seen:
                seen.add(key)
                terms.append(seg)
    return tuple(terms)


def _search_queries_for_target(target: SongTarget) -> list[str]:
    # Prefer clean Latin title variants for US/global channel search.
    pure_latin = [
        t for t in target.title_variants
        if re.search(r"[A-Za-z]", t)
        and not re.search(r"[\uAC00-\uD7A3\u3040-\u30FF\u4E00-\u9FFF]", t)
        and not re.search(r"\b(?:m/?v|official)\b", t, re.IGNORECASE)
    ]
    latin_titles = pure_latin or [t for t in target.title_variants if re.search(r"[A-Za-z]", t)]
    best_title = latin_titles[0] if latin_titles else (target.title_variants[0] if target.title_variants else "")
    if not best_title:
        return []
    primary_artist = target.artist_names[0] if target.artist_names else ""
    queries: list[str] = []
    if target.franchise_terms:
        queries.append(f"{target.franchise_terms[0]} {best_title}")
    if primary_artist:
        q = f"{primary_artist} {best_title}"
        if q not in queries:
            queries.append(q)
    return queries


_SONG_ROW_SELECT = (
    "SELECT s.song_id, s.channel_id, s.canonical_title, c.display_name, c.is_shared, c.source "
    "FROM songs s JOIN channels c ON c.channel_id = s.channel_id"
)


def _load_target_context(conn, genre: str) -> dict:
    patterns_by_genre, channels_by_genre = catalog._confirmed_artists(conn)
    perf_aliases = discovery.performance_artist_aliases(genre)
    genre_aliases = list(discovery.artist_aliases(genre))
    alias_to_main: dict[str, str] = {}
    main_names_by_key: dict[str, str] = {}
    for alias_name, target_artist, _, _ in genre_aliases:
        ak, tk = _norm_key(alias_name), _norm_key(target_artist)
        if ak and tk:
            alias_to_main[ak] = tk
            main_names_by_key.setdefault(tk, target_artist)
    return {
        "artist_index": song_grouping.build_artist_index(patterns_by_genre.get(genre, ())),
        "artist_channels": channels_by_genre.get(genre, {}),
        "perf_aliases_by_key": {_norm_key(k): v for k, v in perf_aliases.items() if _norm_key(k)},
        "pin_by_vid": {entry["video_id"]: entry for entry in discovery.manual_videos(genre)},
        "genre_aliases": genre_aliases,
        "alias_to_main": alias_to_main,
        "main_names_by_key": main_names_by_key,
    }


def _build_targets_from_rows(conn, genre: str, song_rows: list, context: dict) -> list[SongTarget]:
    if not song_rows:
        return []

    artist_index = context["artist_index"]
    artist_channels = context["artist_channels"]
    perf_aliases_by_key = context["perf_aliases_by_key"]
    pin_by_vid = context["pin_by_vid"]
    genre_aliases = context["genre_aliases"]

    sids = [int(r["song_id"]) for r in song_rows]
    has_row_views = "total_views" in song_rows[0].keys()
    members_by_song: dict[int, list] = {sid: [] for sid in sids}
    views_by_song: dict[int, int] = {sid: 0 for sid in sids}
    views_col = "" if has_row_views else (
        ", COALESCE((SELECT vs.views FROM view_snapshots vs "
        "WHERE vs.video_id = v.video_id ORDER BY vs.snapshot_date DESC LIMIT 1), 0) AS latest_views"
    )
    for start in range(0, len(sids), 500):
        chunk = sids[start:start + 500]
        placeholders = ",".join("?" for _ in chunk)
        for m in conn.execute(
            f"SELECT v.song_id, v.video_id, v.channel_id, v.title, v.video_kind{views_col} "
            f"FROM videos v WHERE v.song_id IN ({placeholders})",
            chunk,
        ).fetchall():
            msid = int(m["song_id"])
            members_by_song[msid].append(m)
            if not has_row_views:
                views_by_song[msid] += int(m["latest_views"] or 0)

    targets: list[SongTarget] = []
    for row in song_rows:
        sid = int(row["song_id"])
        member_rows = members_by_song.get(sid, ())
        member_titles = [r["title"] for r in member_rows if r["title"]]
        all_titles = [row["canonical_title"], *member_titles]
        credited = catalog._credited_artist(
            all_titles, row["channel_id"], artist_index, artist_channels,
            [r["channel_id"] for r in member_rows if r["video_kind"] == "audio"],
        )

        artist_names: list[str] = []
        seen_artists: set[str] = set()

        def _add_artist(name: str | None) -> None:
            clean = normalize_text(name).strip() if name else ""
            key = _norm_key(clean)
            if not clean or not key or key in seen_artists:
                return
            seen_artists.add(key)
            artist_names.append(clean)
            for alias in perf_aliases_by_key.get(key, ()):
                _add_artist(alias)

        if credited:
            _add_artist(credited)
        elif not row["is_shared"] and row["source"] in ("wikidata", "manual"):
            # Resolve member solo and subunit releases hosted on a group channel from
            # the song's own titles, keeping the channel name only when the song is the group's.
            canon_perf = artist_index.match_performer(row["canonical_title"], strict=True)
            perf_counts: Counter[str] = Counter()
            for t in all_titles:
                perf = artist_index.match_performer(t, strict=True)
                if perf and (row["channel_id"] in artist_channels.get(perf, ()) or perf == canon_perf):
                    perf_counts[perf] += 1
            if perf_counts:
                top_count = perf_counts.most_common(1)[0][1]
                dominant = [p for p, cnt in perf_counts.most_common() if cnt == top_count]
                if any(_norm_key(p) == _norm_key(row["display_name"]) for p in dominant):
                    _add_artist(row["display_name"])
                else:
                    for perf in dominant:
                        _add_artist(perf)
            else:
                _add_artist(row["display_name"])
        else:
            for m in member_rows:
                pin = pin_by_vid.get(m["video_id"])
                if pin and pin.get("artist"):
                    _add_artist(pin["artist"])
                elif pin and pin.get("display_name") and " - " in pin["display_name"]:
                    _add_artist(pin["display_name"].split(" - ", 1)[0])
            for t in all_titles:
                _add_artist(artist_index.match_performer(t))

        for alias_name, _, match_terms, _ in genre_aliases:
            if _norm_key(alias_name) in seen_artists:
                for term in match_terms:
                    _add_artist(term)

        artists_t = tuple(artist_names)
        canonical_variants = _extract_canonical_variants(row["canonical_title"], artists_t)
        title_variants = _extract_title_variants(row["canonical_title"], member_titles, artists_t)
        franchise_terms = _extract_franchise_terms(all_titles, artists_t) if row["source"] == "manual_video" else ()
        if not artist_names or not title_variants:
            continue
        targets.append(SongTarget(
            song_id=sid, genre=genre, anchor_channel_id=row["channel_id"],
            artist_names=artists_t, title_variants=title_variants, franchise_terms=franchise_terms,
            canonical_title=row["canonical_title"], canonical_variants=canonical_variants,
            total_views=int(row["total_views"] or 0) if has_row_views else views_by_song.get(sid, 0),
        ))
    return targets


def load_song_targets(
    conn, genre: str, *, song_ids: list[int] | None = None, top: int | None = None, context: dict | None = None,
) -> list[SongTarget]:
    """Load target songs in `genre` with confirmed artists, title variants, and franchise terms."""
    ctx = context if context is not None else _load_target_context(conn, genre)
    if song_ids:
        placeholders = ",".join("?" for _ in song_ids)
        song_rows = conn.execute(
            f"{_SONG_ROW_SELECT} WHERE c.genre = ? AND s.song_id IN ({placeholders}) ORDER BY s.song_id",
            [genre, *song_ids],
        ).fetchall()
    else:
        limit = int(top) if top is not None else 200
        song_rows = conn.execute(
            """
            WITH latest_snap AS (
                SELECT video_id, views,
                       ROW_NUMBER() OVER (PARTITION BY video_id ORDER BY snapshot_date DESC) AS rn
                FROM view_snapshots
            )
            SELECT s.song_id, s.channel_id, s.canonical_title,
                   c.display_name, c.is_shared, c.source,
                   COALESCE(SUM(ls.views), 0) AS total_views
            FROM songs s
            JOIN channels c ON c.channel_id = s.channel_id
            JOIN videos v ON v.song_id = s.song_id
            LEFT JOIN latest_snap ls ON ls.video_id = v.video_id AND ls.rn = 1
            WHERE c.genre = ?
            GROUP BY s.song_id
            ORDER BY total_views DESC, s.song_id ASC
            LIMIT ?
            """,
            (genre, limit),
        ).fetchall()
    return _build_targets_from_rows(conn, genre, song_rows, ctx)


def _load_peer_targets_for_artists(
    conn, genre: str, seed_targets: list[SongTarget], existing_song_ids: set[int], *, context: dict | None = None,
) -> list[SongTarget]:
    """Load other tracked songs in `genre` belonging to the same artists as `seed_targets`."""
    if not seed_targets:
        return []
    ctx = context if context is not None else _load_target_context(conn, genre)
    artist_index, artist_channels, alias_to_main = ctx["artist_index"], ctx["artist_channels"], ctx["alias_to_main"]

    seed_artist_keys = {_norm_key(a) for t in seed_targets for a in t.artist_names if _norm_key(a)}
    seed_artist_keys.update(alias_to_main[k] for k in list(seed_artist_keys) if k in alias_to_main)
    seed_franchise_keys = {_norm_key(f) for t in seed_targets for f in t.franchise_terms if _norm_key(f)}

    cand_channel_ids = {t.anchor_channel_id for t in seed_targets if t.anchor_channel_id}
    for artist, ch_ids in artist_channels.items():
        ak = _norm_key(artist)
        if ak in seed_artist_keys or alias_to_main.get(ak) in seed_artist_keys:
            cand_channel_ids.update(ch_ids)

    peer_rows: list = []
    seen_sids = set(existing_song_ids)
    if cand_channel_ids:
        ch_list = sorted(cand_channel_ids)
        placeholders = ",".join("?" for _ in ch_list)
        for r in conn.execute(
            f"{_SONG_ROW_SELECT} WHERE c.genre = ? AND s.channel_id IN ({placeholders}) ORDER BY s.song_id",
            [genre, *ch_list],
        ).fetchall():
            if int(r["song_id"]) not in seen_sids:
                seen_sids.add(int(r["song_id"]))
                peer_rows.append(r)

    for r in conn.execute(
        f"{_SONG_ROW_SELECT} WHERE c.genre = ? AND (c.is_shared = 1 OR c.source = 'manual_video') ORDER BY s.song_id",
        (genre,),
    ).fetchall():
        sid = int(r["song_id"])
        if sid in seen_sids:
            continue
        title = r["canonical_title"] or ""
        perf = artist_index.match_performer(title)
        pk = _norm_key(perf) if perf else ""
        if (pk and (pk in seed_artist_keys or alias_to_main.get(pk) in seed_artist_keys)) or any(
            fk in _norm_key(title) for fk in seed_franchise_keys
        ):
            seen_sids.add(sid)
            peer_rows.append(r)

    if not peer_rows:
        return []
    built = _build_targets_from_rows(conn, genre, peer_rows, ctx)
    return [
        t for t in built
        if ({_norm_key(a) for a in t.artist_names} & seed_artist_keys)
        or ({alias_to_main.get(_norm_key(a), "") for a in t.artist_names} & seed_artist_keys)
        or ({_norm_key(f) for f in t.franchise_terms} & seed_franchise_keys)
    ]


def _song_script_signature(target: SongTarget) -> tuple[set[str], set[str], set[str], set[str], bool]:
    cvs = _target_canonical_variants(target)
    all_keys = {_norm_key(v) for v in cvs if _norm_key(v)}
    hangul = {_norm_key(v) for v in cvs if _HANGUL_RE.search(v) and _norm_key(v)}
    kana = {_norm_key(v) for v in cvs if _KANA_RE.search(v) and _norm_key(v)}
    latin_primary: set[str] = set()
    is_medley = False
    if cvs:
        primary = cvs[0]
        is_medley = bool(_MEDLEY_SEP_RE.search(primary))
        paren = re.match(r"^([^\(\)]+?)\s*\(([^\(\)]+)\)\s*$", primary)
        if paren and not _CJK_OR_HANGUL_RE.search(primary):
            ok = _norm_key(paren.group(1))
            if ok:
                latin_primary.add(ok)
        else:
            for v in cvs:
                if _LATIN_RE.search(v) and not _CJK_OR_HANGUL_RE.search(v):
                    vk = _norm_key(v)
                    if vk:
                        latin_primary.add(vk)
    return all_keys, hangul, kana, latin_primary, is_medley


def _are_same_song_targets(
    targets: list[SongTarget],
    alias_to_main: dict[str, str] | None = None,
) -> bool:
    if len(targets) <= 1:
        return True
    amap = alias_to_main or {}
    artist_sets = [
        {amap.get(_norm_key(a), _norm_key(a)) for a in t.artist_names if _norm_key(a)}
        for t in targets
    ]
    if not artist_sets or not set.intersection(*artist_sets):
        return False

    sigs = [_song_script_signature(t) for t in targets]
    for i in range(len(sigs)):
        keys_a, hangul_a, kana_a, lat_a, medley_a = sigs[i]
        for j in range(i + 1, len(sigs)):
            keys_b, hangul_b, kana_b, lat_b, medley_b = sigs[j]
            if medley_a != medley_b or not (keys_a & keys_b):
                return False
            if hangul_a and hangul_b and not (hangul_a & hangul_b):
                return False
            if kana_a and kana_b and not (kana_a & kana_b):
                return False
            if lat_a and lat_b and not (lat_a & lat_b):
                return False
    return True


def _resolve_candidate_target(
    norm: str,
    parses: list[tuple[str, str, bool]],
    source_cfg: dict,
    candidate_targets: list[SongTarget],
    requested_song_ids: set[int],
    *,
    artist_index=None,
    alias_to_main: dict[str, str] | None = None,
    main_names_by_key: dict[str, str] | None = None,
) -> tuple[SongTarget | None, CandidateVerdict]:
    """
    Resolve a pre-gated candidate upload to a unique best-matching tracked song
    independently of target iteration order, merging same-song language/version
    rows and rejecting ambiguous ties or better out-of-scope matches.
    """
    matches: list[tuple[SongTarget, CandidateVerdict]] = []
    seen_sids: set[int] = set()
    block_reason = ""
    for target in candidate_targets:
        if target.song_id in seen_sids:
            continue
        seen_sids.add(target.song_id)
        verdict = _evaluate_target_on_parses(
            target, norm, parses, source_cfg,
            artist_index=artist_index, alias_to_main=alias_to_main, main_names_by_key=main_names_by_key,
        )
        if verdict.admitted:
            matches.append((target, verdict))
        elif verdict.reason in ("non_performance", "explicitly_blocked") and not block_reason:
            block_reason = verdict.reason

    if not matches:
        return None, CandidateVerdict(False, reason=block_reason or "artist_or_song_mismatch")

    best_tier = max(v.match_tier for _, v in matches)
    top_matches = [(t, v) for t, v in matches if v.match_tier == best_tier]
    if len(top_matches) == 1:
        winner, verdict = top_matches[0]
    elif best_tier < 3 or not _are_same_song_targets([t for t, _ in top_matches], alias_to_main):
        return None, CandidateVerdict(False, reason="ambiguous_target")
    else:
        winner, verdict = max(top_matches, key=lambda pair: (pair[0].total_views, -pair[0].song_id))

    if winner.song_id not in requested_song_ids:
        return None, CandidateVerdict(False, reason="better_match_outside_scope")
    return winner, verdict


def _ensure_performance_channel(conn, source_cfg: dict, genre: str, today: str) -> None:
    conn.execute(
        """
        INSERT OR IGNORE INTO channels (
            channel_id, genre, display_name, source, source_ref, added_date,
            is_shared, require_confirmed_artist, open_distributor
        )
        VALUES (?, ?, ?, ?, NULL, ?, 1, 1, 0)
        """,
        (source_cfg["channel_id"], genre, source_cfg["display_name"], discovery.PERFORMANCE_SOURCE, today),
    )


def discover_performances(
    genre: str,
    *,
    song_ids: list[int] | None = None,
    top: int | None = None,
    channel_ids: list[str] | None = None,
    dry_run: bool = False,
) -> dict:
    """
    Search allowlisted official third-party channels for tracked songs, verify
    survivors via batched videos.list, and attach confirmed performances to
    existing songs. Never mints new songs and never calls Gemini.
    """
    sources = discovery.performance_sources(genre)
    if channel_ids:
        allowed = set(channel_ids)
        sources = [s for s in sources if s["channel_id"] in allowed]
    source_by_id = {s["channel_id"]: s for s in sources}

    conn = db.get_connection()
    today = date.today().isoformat()
    by_channel = {
        s["channel_id"]: {"display_name": s["display_name"], "found": 0, "admitted": 0, "blocked": 0, "already_known": 0}
        for s in sources
    }
    admitted_by_bucket: dict[str, list[dict]] = {}
    errors: list[dict] = []

    def _summary(songs_checked: int, admitted: int = 0, added: int = 0) -> dict:
        return {
            "songs_checked": songs_checked,
            "channels_checked": len(sources),
            "candidates": sum(c["found"] for c in by_channel.values()),
            "admitted": admitted,
            "blocked": sum(c["blocked"] for c in by_channel.values()),
            "added": added,
            "errors": errors,
            "by_channel": by_channel,
            "admitted_by_bucket": admitted_by_bucket,
        }

    try:
        context = _load_target_context(conn, genre)
        targets = load_song_targets(conn, genre, song_ids=song_ids, top=top, context=context)
        if not targets or not sources:
            return _summary(len(targets))

        requested_song_ids = {t.song_id for t in targets}

        # Deduplicate (channel_id, query) pairs across targets.
        query_pairs: list[tuple[str, str]] = []
        seen_pairs: set[tuple[str, str]] = set()
        for target in targets:
            for query in _search_queries_for_target(target):
                for source in sources:
                    pair = (source["channel_id"], query)
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        query_pairs.append(pair)

        def _run_search(pair: tuple[str, str]):
            cid, q = pair
            if shutdown.requested():
                return cid, q, None, None
            try:
                return cid, q, search_channel_innertube(cid, q), None
            except _InnerTubeSearchError as err:
                return cid, q, None, str(err)

        search_results: list[tuple[str, str, list[dict]]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=_SEARCH_WORKERS) as pool:
            for cid, q, hits, err in pool.map(_run_search, query_pairs):
                if err is not None:
                    cname = source_by_id[cid]["display_name"]
                    print(f"  [performance_discovery] ERROR {cname} ({cid}) query={q!r}: {err}")
                    errors.append({"channel_id": cid, "display_name": cname, "query": q, "reason": err})
                elif hits is not None:
                    search_results.append((cid, q, hits))

        all_hit_ids = list({hit["video_id"] for _, _, hits in search_results for hit in hits if hit.get("video_id")})
        existing_db_ids = catalog._existing_db_video_ids(conn, all_hit_ids)

        seen_per_channel: dict[str, set[str]] = {cid: set() for cid in source_by_id}
        known_per_channel: dict[str, set[str]] = {cid: set() for cid in source_by_id}
        blocked_per_channel: dict[str, set[str]] = {cid: set() for cid in source_by_id}
        unique_hits: dict[str, tuple[str, dict]] = {}

        for cid, _, hits in search_results:
            for hit in hits:
                vid = hit["video_id"]
                if vid not in seen_per_channel[cid]:
                    seen_per_channel[cid].add(vid)
                    by_channel[cid]["found"] += 1
                if vid in existing_db_ids:
                    known_per_channel[cid].add(vid)
                elif vid not in unique_hits:
                    unique_hits[vid] = (cid, hit)

        resolve_kwargs = {
            "artist_index": context["artist_index"],
            "alias_to_main": context["alias_to_main"],
            "main_names_by_key": context["main_names_by_key"],
        }

        # Load artist-compatible peer songs once so candidate resolution is order-independent.
        peer_targets = (
            _load_peer_targets_for_artists(conn, genre, targets, requested_song_ids, context=context)
            if unique_hits else []
        )
        pool_by_variant: dict[str, list[SongTarget]] = {}
        for t in (*targets, *peer_targets):
            for variant in (*_target_canonical_variants(t), *t.title_variants):
                if vkey := _norm_key(variant):
                    pool_by_variant.setdefault(vkey, []).append(t)

        def _resolve_hit(title: str, source_cfg: dict, extra: tuple[SongTarget, ...] = (), **gate_kw):
            norm, parses, _ = _pre_gate_candidate(title, source_cfg, **gate_kw)
            if parses is None:
                return None, None
            pool = list(extra)
            for sk in _candidate_song_slot_keys(parses):
                pool.extend(pool_by_variant.get(sk, ()))
            if not pool:
                return None, None
            winner, verdict = _resolve_candidate_target(
                norm, parses, source_cfg, pool, requested_song_ids, **resolve_kwargs,
            )
            return (winner, verdict) if winner is not None and verdict.admitted else (None, None)

        # Resolve unknown hits deterministically in one pass before spending videos.list quota.
        pending_by_vid: dict[str, tuple[SongTarget, dict, dict, CandidateVerdict]] = {}
        for vid, (cid, hit) in unique_hits.items():
            source_cfg = source_by_id[cid]
            winner, verdict = _resolve_hit(
                hit["title"], source_cfg, duration=hit.get("duration"), is_short=bool(hit.get("is_short")),
            )
            if winner is not None:
                pending_by_vid[vid] = (winner, source_cfg, hit, verdict)
            else:
                blocked_per_channel[cid].add(vid)

        for cid, vids in known_per_channel.items():
            by_channel[cid]["already_known"] = len(vids)
        for cid, vids in blocked_per_channel.items():
            by_channel[cid]["blocked"] += len(vids)

        # Verify all surviving candidates in 50-ID batches via videos.list.
        admitted_rows: list[tuple[str, SongTarget, dict, dict, CandidateVerdict]] = []
        if pending_by_vid and not shutdown.requested():
            url_by_id = {vid: f"https://www.youtube.com/watch?v={vid}" for vid in pending_by_vid}
            fetched = youtube_api.batch_fetch_metadata(list(url_by_id.values()))
            for vid, (pre_target, source_cfg, hit, _) in pending_by_vid.items():
                cid = source_cfg["channel_id"]
                meta = fetched.get(url_by_id[vid])
                actual_cid = (meta.get("channel_id") or "").strip() if meta is not None else ""
                if meta is None or (actual_cid and actual_cid != cid):
                    by_channel[cid]["blocked"] += 1
                    continue
                verified_title = normalize_text(meta.get("title") or hit["title"])
                target, verdict = _resolve_hit(
                    verified_title, source_cfg, extra=(pre_target,),
                    duration=meta.get("duration", 0), tags=meta.get("tags"),
                    description=meta.get("description"),
                    contains_synthetic_media=bool(meta.get("contains_synthetic_media")),
                )
                if target is None:
                    by_channel[cid]["blocked"] += 1
                    continue
                by_channel[cid]["admitted"] += 1
                admitted_rows.append((vid, target, source_cfg, meta, verdict))
                bucket = mv_filter.view_source_bucket(verified_title, video_kind=verdict.video_kind)
                admitted_by_bucket.setdefault(bucket, []).append({
                    "video_id": vid, "song_id": target.song_id, "channel_id": cid,
                    "channel_name": source_cfg["display_name"], "title": verified_title,
                    "video_kind": verdict.video_kind, "views": int(meta.get("views") or 0),
                    "duration": int(meta.get("duration") or 0),
                })

        added = 0
        if admitted_rows and not dry_run:
            for vid, target, source_cfg, meta, verdict in admitted_rows:
                cid = source_cfg["channel_id"]
                _ensure_performance_channel(conn, source_cfg, genre, today)
                db.upsert_video(
                    conn, vid, cid, normalize_text(meta["title"]), f"https://www.youtube.com/watch?v={vid}",
                    meta.get("published_at") or f"{today}T00:00:00Z", today,
                    song_id=target.song_id, tags=json.dumps(meta.get("tags", [])), video_kind=verdict.video_kind,
                )
                db.record_snapshot(conn, vid, int(meta.get("views") or 0), snapshot_date=today)
                added += 1
            conn.commit()

        return _summary(len(targets), admitted=len(admitted_rows), added=added)
    finally:
        conn.close()
