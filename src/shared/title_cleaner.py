"""
AI-powered title cleanup for YouTube search results using Google Gemini.

Sends raw yt-dlp titles and uploader names to Gemini and gets back
short, display-ready song titles and artist names for the overlay.

Requires GEMINI_API_KEY in .env (or environment).
If the key is missing or a call fails, original titles are kept unchanged
for whichever chunk failed - chunks are independent, so one bad response
doesn't lose the whole batch.
"""

import concurrent.futures
import functools
import json
import re
import sqlite3
import unicodedata
from pathlib import Path

import yaml

from shared import config, gemini_client, mv_filter
from shared.gemini_client import MIN_SPLIT_SIZE, ResponseCutOff, call_gemini, chunked
from shared.text_norm import normalize_text

# Chunks are independent - each cleans a disjoint slice of `songs` in place -
# so running them concurrently only hides each call's network latency.
# Capped the same as song_grouping's AI chunking so a large chart doesn't
# open a burst wide enough to trip a rate limit.
_CHUNK_WORKERS = 4

# Title cleanup has no candidate-song catalogue - only short title/artist
# pairs - so each call's fixed preamble/thinking cost is amortized better
# with larger chunks than song_grouping's CHUNK_SIZE (sized for catalogue
# blast radius, not for this task).
_CHUNK_SIZE = 120

# Flash supports low, medium, and high thinking levels.
_THINKING_LEVEL = "medium"

_PROMPT_TEMPLATE = """\
You clean up YouTube video metadata for a K-pop song ranking overlay.
Rules:
- Song title: keep the song name and its featuring, producer, and version tags \
(such as (feat. X), (Prod. X), (2026 ver.), (Orchestra Ver.), (Acoustic Version), \
and (Dance Remix)). \
Remove leading video-tag brackets like "[MV]", "[M/V]", "[CHOREOGRAPHY]", \
"[BANGTAN BOMB]", and "[STATION]". Remove video-edition, live-venue/tour, and \
language-version suffixes such as "Official MV", "M/V", "Official Music Video", \
"Official Video", "Official Lyric Video", "Lyric Video", "Official Song Clip", \
"Performance Video", "(Performance ver.1)", "(MOVING VER.)", "(Halloween ver.)", \
"Dance Practice", "Stage Cam", "Stage Clip", "Live Clip", "(Live at Coachella 2023)", \
arena/world tour or concert parentheticals, "(Korean Ver.)", "(KOR Ver.)", \
"Special Performance", "Visualizer", "Official Audio", and any soundtrack or \
studio suffixes after a "|" pipe (such as "| KPop Demon Hunters | Sony Animation").
- Artist name: keep only the actual performing group or artist name (keep fictional \
group names such as "HUNTR/X" or "Saja Boys"). Remove "(pinned video only)" and \
any song title prefix from artist/uploader strings (such as \
"HUNTR/X - Golden (pinned video only)"). Remove studio, distributor, or label \
prefixes/suffixes like "HYBE LABELS", "HYBE LABELS and", "JYP Entertainment", \
"SM Entertainment", "YG Entertainment", "Big Hit Music", "Sony Animation", \
"Sony Pictures Animation", and similar. Remove "Official" or "and X more".
- Distributor, label, studio, broadcaster, game, and soundtrack uploader channels: \
when the artist field is such a channel name (such as "1theK", "HYBE LABELS", \
"Stone Music Entertainment", "GENIE MUSIC", "SUPER SOUND Bugs!", "VLENDING", \
"THEBLACKLABEL", "Brand New Music", "SMTOWN", "Starship Entertainment", \
"Cube Entertainment", "KQ ENTERTAINMENT", "Woollim Entertainment", "Antenna", \
"KBS WORLD TV", "Music Universe K-909", "AMOEBACULTURE", "AOMG", \
"Mystic Story", "BPM Entertainment", "HIGH UP Entertainment", "RBW", \
"DSPmedia", "FNCEnt", "Warner Music Korea", "DanalEntertainment", \
"Mirrorball Music", "POCLANOS", "Sony Animation", or "Sony Pictures Animation"), \
extract the performing artist from the video title so the artist field names \
the performer.
- If you cannot determine a clean title, use the original title for the next step.
- Bilingual format: format bilingual song titles as \
"English / Romanized (Hangul)" with a single space before "(" (such as \
"FIRE (불타오르네)" or "GANGNAM STYLE (강남스타일)"). Apply this to both newly \
romanized Hangul-only names and existing YouTube bilingual pairs. \
For artist names that have an official Latin/English name (such as "BTS", \
"HWASA", "ZICO", "WENDY", "TWICE", or "BLACKPINK"), output only the clean \
official Latin name without redundant parenthetical Hangul (for example, \
BTS (방탄소년단) -> BTS, HWASA (화사) -> HWASA, ZICO (지코) -> ZICO, \
WENDY (웬디) -> WENDY), and use one consistent spelling for every song by \
the same act. Keep "English / Romanized (Hangul)" for artists whose canonical \
name is Korean-only or a romanized Korean personal name (such as \
이소라 -> Lee So-ra (이소라) or 한동근 -> Han Dong Geun (한동근)). \
When a song name or artist name has letters with no Latin letters, use the \
official English name or a standard romanization before "(Hangul)". Keep \
pure-English names (such as "Renegade", "IVE", "Shadows", "Wendy") plain \
without adding Hangul, and keep names with no letters unchanged. Keep \
version, collaboration, and year tags such as (feat. X), (ft. X), (with X), \
(Prod. X), (2026 ver.), (Orchestra Ver.), (Acoustic Version), (Dance Remix), \
and (2027) at the end, after "(Hangul)", and ignore letters inside those tags \
when deciding whether a song name needs a Latin name. For a Hangul-only solo \
member followed by a "(Group)" tag, romanize the member before "(Hangul)" and \
keep "(Group)" at the end. \
Examples: 널 -> Neol (널), 이소라 -> Lee So-ra (이소라), \
At Last, Love(비로소 사랑) -> At Last, Love (비로소 사랑), \
J_ust(그_냥) -> J_ust (그_냥), \
딴소리 (feat. 안신애) -> Ttansori (딴소리) (feat. 안신애), \
알고있나요 (Do You Know) (2026 ver.) -> Do You Know (알고있나요) (2026 ver.), \
and 서다현 (tripleS) -> Seo Dahyun (서다현) (tripleS).
- Be particularly careful with upload channel name versus artist name; if the artist is fictional, KEEP THE ARTIST NAME
Return one object per input row, in the same order, with cleaned title and artist.

{entries}"""

_CLEAN_RESPONSE_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "artist": {"type": "string"},
        },
        "required": ["title", "artist"],
    },
}


_TITLE_TAG = re.compile(
    r"^(?:feat|ft|with|prod)(?:\.|\s)|(?:^|\s)(?:ver\.?|version|remix)$|^(?:19|20)\d{2}$",
    re.IGNORECASE,
)

_PAREN_SPACE_RE = re.compile(r"(?<=[^\s(\['\"‘“])\(")
# A "(" inside a Latin name token is part of the name: a Latin-letter group with a Latin letter
# glued after ")" and no other-script letter before "(" (ALL(H)OURS, +(KR)ystal), or one-letter
# function notation (f(x)).
_GLUED_GROUP_RE = re.compile(r"(?<![^\W\d_A-Za-z])\([A-Za-z]+\)[A-Za-z]")
_FUNCTION_NOTATION_RE = re.compile(r"(?<!\w)[A-Za-z]\([A-Za-z]\)")
_SPACE_CONNECTORS = frozenset({"&", "+", "/", "-", "–", "|"})
_COLLAB_CONNECTOR_WORDS = frozenset({"feat", "feat.", "ft", "ft.", "with", "prod", "prod.", "vs", "vs."})
_TRAILING_CONNECTOR_WORDS = _COLLAB_CONNECTOR_WORDS | frozenset({"x"})
_ARTIST_SPLIT_CONNECTORS = _COLLAB_CONNECTOR_WORDS | frozenset({"&", "+"})
_HARD_ARTIST_SEPARATORS = (" - ", " – ", " | ", " / ")
_DUO_CONJ_RE = re.compile(r"(?:&|\+|\band\b)", re.IGNORECASE)
_DUO_SPLIT_RE = re.compile(r"\s+(?:&|\+|and)\s+", re.IGNORECASE)

_KNOWN_GROUP_KOREAN_NAMES: dict[str, frozenset[str]] = {
    "bts": frozenset({"방탄소년단"}),
    "triples": frozenset({"트리플에스"}),
    "young posse": frozenset({"영파씨"}),
    "blackpink": frozenset({"블랙핑크"}),
    "twice": frozenset({"트와이스"}),
    "exo": frozenset({"엑소"}),
    "shinee": frozenset({"샤이니"}),
    "red velvet": frozenset({"레드벨벳"}),
    "nct": frozenset({"엔시티"}),
    "nct 127": frozenset({"엔시티127"}),
    "nct dream": frozenset({"엔시티드림"}),
    "nct wish": frozenset({"엔시티위시"}),
    "nct u": frozenset({"엔시티유"}),
    "wayv": frozenset({"웨이션브이"}),
    "seventeen": frozenset({"세븐틴"}),
    "svt": frozenset({"세븐틴"}),
    "stray kids": frozenset({"스트레이키즈"}),
    "itzy": frozenset({"있지"}),
    "nmixx": frozenset({"엔믹스"}),
    "ive": frozenset({"아이브"}),
    "aespa": frozenset({"에스파"}),
    "newjeans": frozenset({"뉴진스"}),
    "le sserafim": frozenset({"르세라핌"}),
    "enhypen": frozenset({"엔하이픈"}),
    "txt": frozenset({"투모로우바이투게더"}),
    "tomorrow x together": frozenset({"투모로우바이투게더"}),
    "ateez": frozenset({"에이티즈"}),
    "monsta x": frozenset({"몬스타엑스"}),
    "got7": frozenset({"갓세븐"}),
    "bigbang": frozenset({"빅뱅"}),
    "2ne1": frozenset({"투애니원"}),
    "girls' generation": frozenset({"소녀시대"}),
    "snsd": frozenset({"소녀시대"}),
    "wjsn": frozenset({"우주소녀"}),
    "oh my girl": frozenset({"오마이걸"}),
    "(g)i-dle": frozenset({"(여자)아이들", "여자아이들"}),
    "i-dle": frozenset({"아이들", "(여자)아이들", "여자아이들"}),
    "mamamoo": frozenset({"마마무"}),
    "gfriend": frozenset({"여자친구"}),
    "viviz": frozenset({"비비지"}),
    "stayc": frozenset({"스테이씨"}),
    "kep1er": frozenset({"케플러"}),
    "zerobaseone": frozenset({"제로베이스원"}),
    "zb1": frozenset({"제로베이스원"}),
    "riize": frozenset({"라이즈"}),
    "boynextdoor": frozenset({"보이넥스트도어"}),
    "tws": frozenset({"투어스"}),
    "plave": frozenset({"플레이브"}),
    "illit": frozenset({"아일릿"}),
    "kiss of life": frozenset({"키스오브라이프"}),
    "babymonster": frozenset({"베이비몬스터"}),
    "meovv": frozenset({"미야오"}),
    "onewe": frozenset({"원위"}),
    "oneus": frozenset({"원어스"}),
    "one pact": frozenset({"원팩트"}),
    "btob": frozenset({"비투비"}),
    "infinite": frozenset({"인피니트"}),
    "sistar": frozenset({"씨스타"}),
    "super junior": frozenset({"슈퍼주니어"}),
    "tvxq": frozenset({"동방신기"}),
    "tvxq!": frozenset({"동방신기"}),
    "day6": frozenset({"데이식스"}),
    "the boyz": frozenset({"더보이즈"}),
    "fromis_9": frozenset({"프로미스나인"}),
    "dreamcatcher": frozenset({"드림캐쳐"}),
    "apink": frozenset({"에이핑크"}),
    "a.c.e": frozenset({"에이스"}),
    "postmen": frozenset({"포스트맨"}),
    "gavy nj": frozenset({"가비엔제이"}),
    "rescene": frozenset({"리센느"}),
    "fifty fifty": frozenset({"피프티피프티"}),
    "artms": frozenset({"아르테미스"}),
    "loona": frozenset({"이달의소녀"}),
    "billlie": frozenset({"빌리"}),
    "purple kiss": frozenset({"퍼플키스"}),
    "everglow": frozenset({"에버글로우"}),
    "niziu": frozenset({"니쥬"}),
    "&team": frozenset({"앤팀"}),
    "xikers": frozenset({"싸이커스"}),
    "cravity": frozenset({"크래비티"}),
    "p1harmony": frozenset({"피원하모니"}),
    "sf9": frozenset({"에스에프나인"}),
    "pentagon": frozenset({"펜타곤"}),
    "astro": frozenset({"아스트로"}),
    "vixx": frozenset({"빅스"}),
    "akmu": frozenset({"악뮤", "악동뮤지션"}),
    "bol4": frozenset({"볼빨간사춘기"}),
    "davichi": frozenset({"다비치"}),
    "winner": frozenset({"위너"}),
    "ikon": frozenset({"아이콘"}),
    "treasure": frozenset({"트레저"}),
    "qwer": frozenset({"큐더블유이알"}),
    "katseye": frozenset({"캣츠아이"}),
    "hearts2hearts": frozenset({"하츠투하츠"}),
    "kiiikiii": frozenset({"키키"}),
    "kickflip": frozenset({"킥플립"}),
    "izna": frozenset({"이즈나"}),
    "unis": frozenset({"유니스"}),
    "highlight": frozenset({"하이라이트"}),
    "cnblue": frozenset({"씨엔블루"}),
    "ftisland": frozenset({"에프티아일랜드"}),
    "n.flying": frozenset({"엔플라잉"}),
    "xdinary heroes": frozenset({"엑스디너리히어로즈"}),
    "2pm": frozenset({"투피엠"}),
    "2am": frozenset({"투에이엠"}),
    "exid": frozenset({"이엑스아이디"}),
    "aoa": frozenset({"에이오에이"}),
    "kara": frozenset({"카라"}),
    "t-ara": frozenset({"티아라"}),
    "bbgirls": frozenset({"브브걸"}),
    "h.o.t.": frozenset({"에이치오티"}),
    "huntr/x": frozenset({"헌트릭스"}),
    "saja boys": frozenset({"사자보이즈"}),
}

_ALL_KNOWN_GROUP_KOREAN_NAMES: frozenset[str] = frozenset().union(
    *_KNOWN_GROUP_KOREAN_NAMES.values()
)

# Indexed by Unicode Hangul syllable choseong order: ㄱ ㄲ ㄴ ㄷ ㄸ ㄹ ㅁ ㅂ ㅃ ㅅ ㅆ ㅇ ㅈ ㅉ ㅊ ㅋ ㅌ ㅍ ㅎ.
_CHOSEONG_LATIN: tuple[frozenset[str], ...] = (
    frozenset({"g", "k"}),
    frozenset({"k", "g"}),
    frozenset({"n"}),
    frozenset({"d", "t"}),
    frozenset({"t", "d"}),
    frozenset({"r", "l"}),
    frozenset({"m"}),
    frozenset({"b", "p", "v", "w"}),
    frozenset({"p", "b"}),
    frozenset({"s"}),
    frozenset({"s", "c"}),
    frozenset({"a", "e", "i", "o", "u", "y", "w"}),
    frozenset({"j", "z", "c", "g"}),
    frozenset({"j", "z", "c"}),
    frozenset({"c"}),
    frozenset({"k", "c", "q"}),
    frozenset({"t"}),
    frozenset({"p", "f"}),
    frozenset({"h"}),
)

_SURNAME_LATIN_EXCEPTIONS: dict[str, frozenset[str]] = {
    "이": frozenset({"l", "r"}),
    "임": frozenset({"l"}),
    "유": frozenset({"r", "l"}),
    "양": frozenset({"r", "l"}),
    "노": frozenset({"r"}),
    "나": frozenset({"r"}),
    "황": frozenset({"w"}),
}

_KOREAN_SURNAMES: frozenset[str] = frozenset(
    "김이박최정강조윤장임한오서신권황안송류유전홍고문양손배백허남심노하곽성차주우구민진나지엄채원천방공현함변염여추도소석선설마길연위표명기반라왕금옥육인맹제모탁국어은편용예경봉사부가복태목형계피두감음빈동온호범좌승간갈단견당평옹"
)

_KOREAN_COMPOUND_SURNAMES: frozenset[str] = frozenset({
    "남궁", "선우", "제갈", "황보", "사공", "서문", "독고", "동방", "어금", "망절",
})

_PERSONAL_NAME_WORD_RE = re.compile(r"^[A-Za-z]+(?:-[A-Za-z]+)?$")

_UNCLEANED_TITLE_RE = re.compile(
    r"^\s*\[(?:MV|M/V|CHOREOGRAPHY|BANGTAN\s+BOMB|STATION)\]"
    r"|\|"
    r"|\b(?:Official\s+(?:M/?V|Music\s+Video|Video|Lyric(?:s)?\s+Video|Audio|Song\s+Clip)"
    r"|Lyric(?:s)?\s+Video"
    r"|Dance\s+Practice(?:\s+Video)?"
    r"|(?:Dance\s+|Exclusive\s+|Special\s+)?Performance\s+Video"
    r"|Stage\s+(?:Video|Cam|Clip)"
    r"|Live\s+Clip)\b"
    r"|(?<![A-Za-z])M/V(?![A-Za-z])"
    r"|\[MV\]|\(MV\)"
    # A bare final tag matches only in capitals, so "Song mv" stays a title.
    r"|(?-i:\bMV\s*$)",
    re.IGNORECASE,
)

_SUPPLEMENTAL_LABEL_UPLOADERS = (
    "big hit music",
    "bighit music",
    "sony animation",
    "sony pictures animation",
    "netflix",
    "super sound bugs",
    "1thek originals",
    "sony music korea",
    "universal music korea",
)


def _read_yaml(path: Path) -> object:
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError):
        return None


def _glob_sorted(channels_dir: Path, pattern: str) -> list[Path]:
    try:
        return sorted(channels_dir.glob(pattern))
    except OSError:
        return []


_CREDIT_EDGE_RE = re.compile(r"^[^\w]+|[^\w]+$")


def _uploader_key(name: object) -> str:
    """Fold accents, case, spacing, and edge punctuation so credit and channel names compare equal."""
    if not isinstance(name, str):
        return ""
    decomposed = unicodedata.normalize("NFKD", normalize_text(name))
    folded = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    folded = " ".join(unicodedata.normalize("NFC", folded).casefold().split())
    return _CREDIT_EDGE_RE.sub("", folded)


# Joins between credited names. "with", "/", and "-" stay inside one name
# ("The Late Show with Stephen Colbert", "K/DA", "Mnet K-POP").
_CREDIT_CONNECTOR_RE = re.compile(
    r"[,&+()\[\]（）;|]|\s(?:and|x|feat\.?|ft\.?|featuring)(?=\s)",
    re.IGNORECASE,
)

_PINNED_ONLY_RE = re.compile(r"\(\s*pinned\s+video\s+only\s*\)", re.IGNORECASE)

_LEADING_TAG_RE = re.compile(r"^\s*(?:\[[^\]]*\]\s*)+")

_TITLE_CREDIT_END_RE = re.compile(r"['‘’\"“”]|\s-\s|_")


def _credit_spans(credit: str) -> set[str]:
    """
    Every run of whole credited names in `credit`, keyed by _uploader_key:
    "1theK (원더케이)" gives "1thek", "원더케이", and the whole string.
    """
    text = normalize_text(credit)
    cuts = [0]
    for match in _CREDIT_CONNECTOR_RE.finditer(text):
        cuts.extend((match.start(), match.end()))
    cuts.append(len(text))
    pieces = [(cuts[i], cuts[i + 1]) for i in range(0, len(cuts), 2)]
    spans = set()
    for i, (start, _) in enumerate(pieces):
        for _, end in pieces[i:]:
            key = _uploader_key(text[start:end])
            if key:
                spans.add(key)
    return spans


@functools.cache
def _load_non_performer_uploaders(
    channels_dir: Path,
    db_path: Path,
    db_sig: tuple[int, int] | None,
) -> frozenset[str]:
    """
    Uploader names that are never the performing artist: shared channels in
    *_manual.yaml, every *_performance_sources.yaml channel, channels whose
    *_manual_videos.yaml pins carry non_performer: true, and every shared
    channel in the registry DB.
    """
    labels = {_uploader_key(name) for name in _SUPPLEMENTAL_LABEL_UPLOADERS}
    for path in _glob_sorted(channels_dir, "*_manual.yaml"):
        entries = _read_yaml(path)
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, dict) and entry.get("shared"):
                    labels.add(_uploader_key(entry.get("display_name")))
    for path in _glob_sorted(channels_dir, "*_performance_sources.yaml"):
        data = _read_yaml(path)
        entries = data.get("channels") if isinstance(data, dict) else None
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, dict):
                    labels.add(_uploader_key(entry.get("display_name")))
    for path in _glob_sorted(channels_dir, "*_manual_videos.yaml"):
        entries = _read_yaml(path)
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, dict) and entry.get("non_performer") is True:
                    labels.add(_uploader_key(entry.get("channel_display_name")))

    if db_sig is not None:
        conn = None
        try:
            conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
            for (display_name,) in conn.execute("SELECT display_name FROM channels WHERE is_shared = 1"):
                labels.add(_uploader_key(display_name))
        except (sqlite3.Error, OSError, ValueError):
            pass
        finally:
            if conn is not None:
                conn.close()

    labels.discard("")
    return frozenset(labels)


@functools.cache
def _load_registered_acts(channels_dir: Path) -> frozenset[str]:
    """Act names in the `acts:` section of every *_act_types.yaml."""
    acts = set()
    for path in _glob_sorted(channels_dir, "*_act_types.yaml"):
        data = _read_yaml(path)
        entries = data.get("acts") if isinstance(data, dict) else None
        if isinstance(entries, dict):
            acts.update(_uploader_key(name) for name in entries)
    acts.discard("")
    return frozenset(acts)


def _registry_db_sig(db_path: Path) -> tuple[int, int] | None:
    try:
        stat = db_path.stat()
    except OSError:
        return None
    return (stat.st_mtime_ns, stat.st_size)


def non_performer_uploaders() -> frozenset[str]:
    """Return the folded uploader names that never name the performing artist."""
    db_path = Path(config.LOCAL_WORKING_DB_PATH)
    return _load_non_performer_uploaders(Path(config.CHANNELS_DIR), db_path, _registry_db_sig(db_path))


def _title_credits_act(act_key: str, raw_title: str) -> bool:
    """
    Return whether the credit part of `raw_title` (past any leading [TAG],
    up to the quoted song name, " - ", or "_") names the act as a whole name.
    """
    lead = _LEADING_TAG_RE.sub("", normalize_text(raw_title))
    credit = _TITLE_CREDIT_END_RE.split(lead, maxsplit=1)[0]
    return act_key in _credit_spans(credit)


def _has_uncleaned_title(title: str) -> bool:
    return bool(_UNCLEANED_TITLE_RE.search(normalize_text(title or "")))


def _has_non_performer_artist(artist: str, *, raw_title: str | None = None, cleaned: bool = False) -> bool:
    """
    Return whether a credited name in `artist` is a label or source channel.
    A channel name that is also a registered act (SMTOWN) counts as the
    performer when the raw title credits that act. With no raw title, a
    row that title cleanup marked cleaned already passed that check.
    """
    artist = normalize_text(artist or "")
    if _PINNED_ONLY_RE.search(artist):
        return True
    labels = non_performer_uploaders()
    acts = _load_registered_acts(Path(config.CHANNELS_DIR))
    for span in _credit_spans(artist) & labels:
        if span not in acts:
            return True
        if raw_title is not None:
            if not _title_credits_act(span, raw_title):
                return True
        elif not cleaned:
            return True
    return False


def has_uncleaned_metadata(
    title: str, artist: str, *, raw_title: str | None = None, cleaned: bool = False,
) -> bool:
    """
    Return whether title or artist still carries raw video tags or a label
    uploader name. `raw_title` is the YouTube title the credit came from, and
    `cleaned` says title cleanup already accepted this pair.
    """
    return _has_uncleaned_title(title) or _has_non_performer_artist(artist, raw_title=raw_title, cleaned=cleaned)


def find_credit_issues(rows) -> list[str]:
    """
    Return one message per row whose finished credit is not fit to show: a
    blank title or artist, raw video tags in the title, a label, distributor,
    broadcaster, studio, or other source channel as the artist, or a name
    with no Latin letters. Act chart rows show their act, so only their
    title counts, and it may be blank.
    """
    issues = []
    for position, row in enumerate(rows, start=1):
        title = (row.get("title") or "").strip()
        act = (row.get("act") or "").strip()
        artist = act or (row.get("artist") or "").strip()
        raw_title = row.get("_raw_title")
        problems = []
        if not act and not title:
            problems.append("title is blank")
        if title and _has_uncleaned_title(title):
            problems.append("raw video tags in the title")
        if title and needs_latin_name(title):
            problems.append("title has no Latin name")
        if not act:
            if not artist:
                problems.append("artist is blank")
            elif _has_non_performer_artist(
                artist,
                raw_title=raw_title if isinstance(raw_title, str) and raw_title.strip() else None,
                cleaned=row.get("title_cleaned") == "true",
            ):
                problems.append("artist is a label or source channel, not the performer")
            if artist and needs_latin_name(artist, is_title=False):
                problems.append("artist has no Latin name")
        if problems:
            rank = str(row.get("rank") or "").strip()
            issues.append(
                f"{f'rank {rank}' if rank else f'song {position}'}: {artist or '(no artist)'} - {title or '(no title)'} "
                f"({row.get('url') or 'no url'}): {', '.join(problems)}"
            )
    return issues


def require_finished_credits(rows, *, source: str) -> None:
    """Raise ValueError naming every row of `source` that find_credit_issues rejects."""
    issues = find_credit_issues(rows)
    if issues:
        raise ValueError(
            f"{source} has {len(issues)} song(s) without a finished credit:\n  "
            + "\n  ".join(issues)
            + "\nFix the title and artist in the chart CSV, or rerun title cleanup, then try again."
        )


def needs_title_cleanup(title: str, artist: str) -> bool:
    """Return whether a title/artist pair needs Latin naming or metadata cleanup."""
    return (
        needs_latin_name(title)
        or needs_latin_name(artist, is_title=False)
        or has_uncleaned_metadata(title, artist)
    )


def _has_hangul(text: str) -> bool:
    for ch in text:
        code = ord(ch)
        if (0xAC00 <= code <= 0xD7A3) or (0x3130 <= code <= 0x318F) or (0x1100 <= code <= 0x11FF):
            return True
    return False


def _has_latin(text: str) -> bool:
    for char in text:
        if not char.isalpha():
            continue
        for letter in unicodedata.normalize("NFKC", char):
            if "LATIN" in unicodedata.name(letter, "").split():
                return True
    return False


def _has_letters_without_latin(text: str) -> bool:
    has_letters = False
    for char in text:
        if not char.isalpha():
            continue
        has_letters = True
        for letter in unicodedata.normalize("NFKC", char):
            if "LATIN" in unicodedata.name(letter, "").split():
                return False
    return has_letters


def _normalize_key(text: str) -> str:
    return re.sub(r"\s+", " ", normalize_text(text).strip()).lower()


def _canonical_artist_key(text: str) -> str:
    folded = unicodedata.normalize("NFD", normalize_text(text).strip())
    stripped = "".join(ch for ch in folded if unicodedata.category(ch) != "Mn")
    return re.sub(r"[\s\-]+", "", stripped).lower()


def _extract_alias_hangul(latin_key: str, raw_term: object) -> str | None:
    if not isinstance(raw_term, str):
        return None
    term = _normalize_paren_spacing(raw_term)
    if not term or not _has_hangul(term):
        return None
    if not _has_latin(term):
        if "(" in term or ")" in term:
            return None
        return re.sub(r"\s+", "", term)
    split = _split_trailing_paren(term)
    if split:
        outer, inner, _ = split
        if (
            _has_latin(outer)
            and not _has_hangul(outer)
            and _has_hangul(inner)
            and not _has_latin(inner)
            and "(" not in inner
            and ")" not in inner
            and _canonical_artist_key(outer) == latin_key
        ):
            return re.sub(r"\s+", "", inner)
        if (
            _has_hangul(outer)
            and not _has_latin(outer)
            and _has_latin(inner)
            and not _has_hangul(inner)
            and "(" not in outer
            and ")" not in outer
            and _canonical_artist_key(inner) == latin_key
        ):
            return re.sub(r"\s+", "", outer)
        return None
    if "(" in term or ")" in term:
        return None
    latin_tokens: list[str] = []
    hangul_tokens: list[str] = []
    for tok in term.split():
        has_l = _has_latin(tok)
        has_h = _has_hangul(tok)
        if has_l and not has_h:
            latin_tokens.append(tok)
        elif has_h and not has_l:
            hangul_tokens.append(tok)
        else:
            return None
    if latin_tokens and hangul_tokens and _canonical_artist_key(" ".join(latin_tokens)) == latin_key:
        return "".join(hangul_tokens)
    return None


@functools.cache
def _load_canonical_latin_artists(
    channels_dir: Path,
    db_path: Path,
    db_sig: tuple[int, int] | None,
) -> tuple[frozenset[str], frozenset[tuple[str, str]]]:
    artists = {_canonical_artist_key(name) for name in _KNOWN_GROUP_KOREAN_NAMES}
    alias_hangul_pairs: set[tuple[str, str]] = set()

    def _add_latin(raw_name: object) -> str | None:
        if not isinstance(raw_name, str):
            return None
        name = normalize_text(raw_name).strip()
        if name and _has_latin(name) and not _has_hangul(name):
            key = _canonical_artist_key(name)
            artists.add(key)
            return key
        return None

    try:
        manual_paths = sorted(channels_dir.glob("*_manual.yaml"))
    except OSError:
        manual_paths = []
    for path in manual_paths:
        try:
            entries = yaml.safe_load(path.read_text(encoding="utf-8")) or []
        except (OSError, UnicodeError, yaml.YAMLError):
            continue
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, dict) and not entry.get("shared"):
                    _add_latin(entry.get("display_name"))

    try:
        alias_paths = sorted(channels_dir.glob("*_aliases.yaml"))
    except OSError:
        alias_paths = []
    for path in alias_paths:
        try:
            entries = yaml.safe_load(path.read_text(encoding="utf-8")) or []
        except (OSError, UnicodeError, yaml.YAMLError):
            continue
        if isinstance(entries, list):
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                artist_key = _add_latin(entry.get("artist"))
                for alias in entry.get("aliases") or ():
                    if isinstance(alias, str):
                        _add_latin(alias)
                        if artist_key:
                            hangul = _extract_alias_hangul(artist_key, alias)
                            if hangul:
                                alias_hangul_pairs.add((artist_key, hangul))
                    elif isinstance(alias, dict):
                        alias_key = _add_latin(alias.get("name"))
                        raw_match = alias.get("match")
                        if alias_key and isinstance(raw_match, list):
                            for term in raw_match:
                                hangul = _extract_alias_hangul(alias_key, term)
                                if hangul:
                                    alias_hangul_pairs.add((alias_key, hangul))

    try:
        act_type_paths = sorted(channels_dir.glob("*_act_types.yaml"))
    except OSError:
        act_type_paths = []
    for path in act_type_paths:
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except (OSError, UnicodeError, yaml.YAMLError):
            continue
        if isinstance(data, dict) and isinstance(data.get("acts"), dict):
            for act_name in data["acts"]:
                _add_latin(act_name)

    if db_sig is not None:
        conn = None
        try:
            conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
            rows = conn.execute(
                "SELECT display_name FROM channels WHERE is_shared = 0 AND source IN ('wikidata', 'manual')"
            ).fetchall()
            for (display_name,) in rows:
                _add_latin(display_name)
        except (sqlite3.Error, OSError, ValueError):
            pass
        finally:
            if conn is not None:
                conn.close()

    return frozenset(artists), frozenset(alias_hangul_pairs)


def _canonical_latin_artists() -> tuple[frozenset[str], frozenset[tuple[str, str]]]:
    channels_dir = Path(config.CHANNELS_DIR)
    db_path = Path(config.LOCAL_WORKING_DB_PATH)
    return _load_canonical_latin_artists(channels_dir, db_path, _registry_db_sig(db_path))


def _split_x_collab_parts(text: str) -> tuple[list[str], list[str]]:
    parts: list[str] = []
    connectors: list[str] = []
    depth = 0
    part_start = 0
    for match in re.finditer(r"\S+", text):
        tok = match.group(0)
        if depth == 0 and tok.lower() == "x":
            left = text[part_start:match.start()].strip()
            right = text[match.end():].strip()
            if left and right and not (
                left.lower().endswith("tomorrow") and right.lower().startswith("together")
            ):
                parts.append(left)
                connectors.append(tok)
                part_start = match.end()
                continue
        for ch in tok:
            if ch in "([":
                depth += 1
            elif ch in ")]" and depth > 0:
                depth -= 1
    tail = text[part_start:].strip()
    if tail:
        parts.append(tail)
    if not parts:
        return [text], []
    return parts, connectors


def _matches_two_syllable_word(word: str, first: str, second: str) -> bool:
    if "-" in word:
        left, _, right = word.partition("-")
        return (
            bool(left)
            and bool(right)
            and left[0].lower() in _syllable_latin_initials(first)
            and right[0].lower() in _syllable_latin_initials(second)
        )
    lowered = word.lower()
    return (
        len(lowered) >= 2
        and lowered[0] in _syllable_latin_initials(first)
        and any(ch in _syllable_latin_initials(second) for ch in lowered[1:])
    )


def _matches_romanized_given_name(words: list[str], syllables: list[str]) -> bool:
    if len(syllables) == 1:
        return (
            len(words) == 1
            and "-" not in words[0]
            and words[0][0].lower() in _syllable_latin_initials(syllables[0])
        )
    if len(syllables) == 2:
        if len(words) == 2:
            return (
                "-" not in words[0]
                and "-" not in words[1]
                and words[0][0].lower() in _syllable_latin_initials(syllables[0])
                and words[1][0].lower() in _syllable_latin_initials(syllables[1])
            )
        if len(words) == 1:
            return _matches_two_syllable_word(words[0], syllables[0], syllables[1])
    return False


def _is_romanized_korean_personal_name(outer: str, inner: str) -> bool:
    # Keep Romanized (Hangul) for surname-plus-given-name romanizations regardless of registry rows.
    inner_compact = re.sub(r"\s+", "", inner.strip())
    if not inner_compact or not all(0xAC00 <= ord(ch) <= 0xD7A3 for ch in inner_compact):
        return False
    syllables = list(inner_compact)
    if not (2 <= len(syllables) <= 4):
        return False
    words = outer.strip().split()
    if not (2 <= len(words) <= 3) or not all(_PERSONAL_NAME_WORD_RE.match(w) for w in words):
        return False

    splits: list[tuple[list[str], list[str]]] = []
    if len(syllables) in (2, 3) and syllables[0] in _KOREAN_SURNAMES:
        splits.append((syllables[:1], syllables[1:]))
    if len(syllables) in (3, 4) and "".join(syllables[:2]) in _KOREAN_COMPOUND_SURNAMES:
        splits.append((syllables[:2], syllables[2:]))

    for surname_syls, given_syls in splits:
        def _matches_surname(word: str) -> bool:
            if len(surname_syls) == 1:
                return "-" not in word and word[0].lower() in _syllable_latin_initials(surname_syls[0])
            return _matches_two_syllable_word(word, surname_syls[0], surname_syls[1])

        if _matches_surname(words[0]) and _matches_romanized_given_name(words[1:], given_syls):
            return True
        if _matches_surname(words[-1]) and _matches_romanized_given_name(words[:-1], given_syls):
            return True
    return False


def _strip_redundant_artist_hangul(
    core: str,
    canonical_artists: frozenset[str],
    alias_hangul_pairs: frozenset[tuple[str, str]] = frozenset(),
) -> str:
    split = _split_trailing_paren(core)
    if not split:
        return core
    outer, inner, _ = split
    if not (_has_latin(outer) and not _has_hangul(outer) and _has_hangul(inner) and not _has_latin(inner)):
        return core
    outer_compact = _canonical_artist_key(outer)
    if outer_compact not in canonical_artists:
        return core
    inner_compact = re.sub(r"\s+", "", inner.strip())
    known_korean = _KNOWN_GROUP_KOREAN_NAMES.get(_normalize_key(outer))
    if known_korean and inner_compact in known_korean:
        return outer
    if "(" in inner or ")" in inner:
        return core
    # Curated alias pairings identify official Latin stage names before the personal-name check.
    if (outer_compact, inner_compact) in alias_hangul_pairs:
        return outer
    if inner_compact in _ALL_KNOWN_GROUP_KOREAN_NAMES and not _hangul_matches_latin_artist(inner, outer):
        return core
    if _is_romanized_korean_personal_name(outer, inner):
        return core
    return outer


def _normalize_paren_spacing(text: str) -> str:
    cleaned = normalize_text(text or "").strip()
    if not cleaned:
        return ""
    cleaned = _PAREN_SPACE_RE.sub(_space_paren, cleaned)
    return re.sub(r" {2,}", " ", cleaned)


def _space_paren(match: re.Match) -> str:
    text, index = match.string, match.start()
    if _GLUED_GROUP_RE.match(text, index) or _FUNCTION_NOTATION_RE.match(text, index - 1):
        return "("
    return " ("


@functools.cache
def _load_known_groups() -> frozenset[str]:
    groups = set(_KNOWN_GROUP_KOREAN_NAMES.keys())
    aliases_path = config.CHANNELS_DIR / "kpop_aliases.yaml"
    if aliases_path.is_file():
        try:
            entries = yaml.safe_load(aliases_path.read_text(encoding="utf-8")) or []
        except (OSError, UnicodeError, yaml.YAMLError):
            entries = []
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, dict) and entry.get("artist"):
                    groups.add(_normalize_key(str(entry["artist"])))
    manual_path = config.CHANNELS_DIR / "kpop_manual.yaml"
    if manual_path.is_file():
        try:
            entries = yaml.safe_load(manual_path.read_text(encoding="utf-8")) or []
        except (OSError, UnicodeError, yaml.YAMLError):
            entries = []
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, dict) and not entry.get("shared") and entry.get("display_name"):
                    groups.add(_normalize_key(str(entry["display_name"])))
    return frozenset(groups)


def _syllable_latin_initials(syllable: str) -> frozenset[str]:
    choseong_idx = (ord(syllable) - 0xAC00) // 588
    initials = _CHOSEONG_LATIN[choseong_idx]
    extra = _SURNAME_LATIN_EXCEPTIONS.get(syllable)
    return initials | extra if extra else initials


def _first_latin_letter(word: str) -> str | None:
    for ch in word:
        if not ch.isalpha():
            continue
        for letter in unicodedata.normalize("NFKC", ch):
            if "LATIN" in unicodedata.name(letter, "").split():
                return unicodedata.normalize("NFD", letter)[0].lower()
    return None


def _has_hard_artist_separator(text: str) -> bool:
    if any(sep in text for sep in _HARD_ARTIST_SEPARATORS):
        return True
    return " x " in text.lower().replace("tomorrow x together", "")


def _hangul_matches_latin_artist(hangul: str, latin: str) -> bool:
    stripped = latin.strip()
    if not stripped or _TITLE_TAG.search(stripped):
        return False
    tokens = stripped.split()
    if not tokens or tokens[0].lower() in _TRAILING_CONNECTOR_WORDS:
        return False
    if _has_hard_artist_separator(stripped):
        return False
    for token in tokens:
        if token in _SPACE_CONNECTORS and not (token in {"&", "+"} and token in hangul):
            return False
        if token.lower() in _COLLAB_CONNECTOR_WORDS:
            return False
    hangul_parts = _DUO_SPLIT_RE.split(hangul.strip())
    latin_parts = _DUO_SPLIT_RE.split(stripped)
    if len(hangul_parts) > 1 and len(hangul_parts) == len(latin_parts):
        return all(
            _hangul_matches_latin_artist(h_part, l_part)
            for h_part, l_part in zip(hangul_parts, latin_parts)
        )
    syllables = [ch for ch in hangul if 0xAC00 <= ord(ch) <= 0xD7A3]
    words = [letter for token in tokens if (letter := _first_latin_letter(token))]
    if not syllables or not words:
        return False
    if words[0] in _syllable_latin_initials(syllables[0]):
        return True
    # Accept Western given-name-first order for multi-word artist names.
    if (
        len(words) >= 2
        and len(syllables) >= 2
        and words[-1] in _syllable_latin_initials(syllables[0])
        and words[0] in _syllable_latin_initials(syllables[1])
    ):
        return True
    return False


def _hangul_matches_latin_artist_or_member(outer: str, latin: str) -> bool:
    if _hangul_matches_latin_artist(outer, latin):
        return True
    sub = _split_trailing_paren(outer)
    if sub is not None:
        sub_outer, sub_inner, _ = sub
        if _has_hangul(sub_inner) and not _has_latin(sub_inner):
            return (
                _hangul_matches_latin_artist(sub_inner, latin)
                or _hangul_matches_latin_artist(sub_outer, latin)
            )
    return False


def _is_group_affiliation_tag(outer: str, inner: str) -> bool:
    if not _has_latin(inner) or _has_hangul(inner):
        return False
    inner_key = re.sub(r"\s+", " ", inner.strip()).lower()
    outer_compact = re.sub(r"\s+", "", outer.strip())
    if inner_key in _load_known_groups():
        known_korean = _KNOWN_GROUP_KOREAN_NAMES.get(inner_key)
        if known_korean:
            return outer_compact not in known_korean
        if _has_hangul(outer) and not _has_latin(outer):
            return not _hangul_matches_latin_artist_or_member(outer, inner)
        return False
    if _has_hangul(outer) and not _has_latin(outer):
        return not _hangul_matches_latin_artist_or_member(outer, inner)
    return False


def _split_top_level_commas(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for index, char in enumerate(text):
        if char == "(":
            depth += 1
        elif char == ")" and depth:
            depth -= 1
        elif char == "," and depth == 0:
            part = text[start:index].strip()
            if part:
                parts.append(part)
            start = index + 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _split_trailing_paren(text: str) -> tuple[str, str, str] | None:
    if not text.endswith(")"):
        return None
    depth = 0
    open_idx = -1
    for index in range(len(text) - 1, -1, -1):
        char = text[index]
        if char == ")":
            depth += 1
        elif char == "(":
            depth -= 1
            if depth == 0:
                open_idx = index
                break
    if open_idx <= 0:
        return None
    outer = text[:open_idx].strip()
    inner = text[open_idx + 1:-1].strip()
    if not outer or not inner:
        return None
    return outer, inner, f"({inner})"


def _extract_title_tags(text: str) -> tuple[str, list[str]]:
    matched: list[tuple[int, int, str]] = []
    open_char = ""
    close_char = ""
    depth = 0
    start = 0
    for index, char in enumerate(text):
        if depth == 0:
            if char == "(":
                open_char, close_char = "(", ")"
                depth = 1
                start = index
            elif char == "[":
                open_char, close_char = "[", "]"
                depth = 1
                start = index
        elif char == open_char:
            depth += 1
        elif char == close_char:
            depth -= 1
            if depth == 0:
                inner = text[start + 1:index].strip()
                if inner and _TITLE_TAG.search(inner):
                    matched.append((start, index + 1, f"{open_char}{inner}{close_char}"))
    if not matched:
        return text, []
    parts: list[str] = []
    cursor = 0
    for start, end, _ in matched:
        parts.append(text[cursor:start])
        cursor = end
    parts.append(text[cursor:])
    core = re.sub(r" {2,}", " ", " ".join(parts)).strip()
    if not core:
        return text, []
    return core, [tag for _, _, tag in matched]


def _peel_group_tags(text: str) -> tuple[str, list[str]]:
    core = text
    tags: list[str] = []
    while True:
        split = _split_trailing_paren(core)
        if not split:
            break
        outer, inner, tag = split
        if not (_is_group_affiliation_tag(outer, inner) or _TITLE_TAG.search(inner)):
            break
        tags.append(tag)
        core = outer
    tags.reverse()
    return core, tags


def _find_hangul_paren_boundary(text: str) -> int:
    depth = 0
    boundary = -1
    for index, char in enumerate(text):
        if char == "(":
            depth += 1
        elif char == ")":
            if depth == 0:
                return -1
            depth -= 1
            if depth == 0:
                if _has_latin(text[:index + 1]):
                    break
                boundary = index
    return boundary


def _is_single_bilingual_duo(segment: str) -> bool:
    core, _ = _peel_group_tags(segment)
    split = _split_trailing_paren(core)
    if split:
        outer, inner, _ = split
        if _DUO_CONJ_RE.search(outer) and _DUO_CONJ_RE.search(inner):
            outer_hangul = _has_hangul(outer) and not _has_latin(outer)
            outer_latin = _has_latin(outer) and not _has_hangul(outer)
            inner_hangul = _has_hangul(inner) and not _has_latin(inner)
            inner_latin = _has_latin(inner) and not _has_hangul(inner)
            if (outer_hangul and inner_latin) or (outer_latin and inner_hangul):
                return True
    if "(" not in core and ")" not in core and _has_hangul(core) and _has_latin(core):
        tokens = core.split()
        for idx in range(1, len(tokens)):
            if (
                tokens[idx - 1] in _SPACE_CONNECTORS
                or tokens[idx] in _SPACE_CONNECTORS
                or tokens[idx - 1].lower() in _COLLAB_CONNECTOR_WORDS
                or tokens[idx].lower() in _COLLAB_CONNECTOR_WORDS
            ):
                continue
            left = " ".join(tokens[:idx]).strip()
            right = " ".join(tokens[idx:]).strip()
            if (
                _has_hangul(left)
                and not _has_latin(left)
                and _has_latin(right)
                and not _has_hangul(right)
                and _DUO_CONJ_RE.search(left)
                and _DUO_CONJ_RE.search(right)
            ):
                return True
    return False


def _split_top_level_artist_credits(segment: str) -> tuple[list[str], list[str]]:
    if _is_single_bilingual_duo(segment):
        return [segment], []
    parts: list[str] = []
    connectors: list[str] = []
    depth = 0
    part_start = 0
    for match in re.finditer(r"\S+", segment):
        tok = match.group(0)
        if depth == 0 and tok.lower() in _ARTIST_SPLIT_CONNECTORS:
            left = segment[part_start:match.start()].strip()
            right = segment[match.end():].strip()
            if left and right:
                parts.append(left)
                connectors.append(tok)
                part_start = match.end()
                continue
        for ch in tok:
            if ch in "([":
                depth += 1
            elif ch in ")]" and depth > 0:
                depth -= 1
    tail = segment[part_start:].strip()
    if tail:
        parts.append(tail)
    if not parts:
        return [segment], []
    return parts, connectors


def _join_artist_credits(parts: list[str], connectors: list[str]) -> str:
    out = [parts[0]]
    for conn, part in zip(connectors, parts[1:]):
        out.append(conn)
        out.append(part)
    return " ".join(out)


def _format_artist_pair(left: str, right: str) -> str | None:
    right_tokens = right.split()
    if not right_tokens:
        return None
    if right_tokens[0] in _SPACE_CONNECTORS or right_tokens[0].lower() in _TRAILING_CONNECTOR_WORDS:
        return None
    if right_tokens[-1] in _SPACE_CONNECTORS or right_tokens[-1].lower() in _COLLAB_CONNECTOR_WORDS:
        return None
    if _has_hard_artist_separator(right):
        return None
    if any(tok in _SPACE_CONNECTORS and tok not in right for tok in left.split()):
        return None
    if any(tok in _SPACE_CONNECTORS and tok not in left for tok in right_tokens):
        return None
    if any(tok.lower() in _COLLAB_CONNECTOR_WORDS for tok in right_tokens):
        return None
    if (
        "(" not in right
        and ")" not in right
        and _has_latin(right)
        and not _has_hangul(right)
        and not _is_group_affiliation_tag(left, right)
    ):
        return f"{right} ({left})"
    return None


def _format_single_segment(text: str, *, is_title: bool) -> str:
    core, tags = _extract_title_tags(text) if is_title else _peel_group_tags(text)
    split = _split_trailing_paren(core)
    if split:
        outer, inner, _ = split
        if _has_hangul(outer) and not _has_latin(outer) and _has_latin(inner) and not _has_hangul(inner):
            core = f"{inner} ({outer})"
    elif "(" not in core and ")" not in core and _has_hangul(core) and _has_latin(core):
        tokens = core.split()
        for index in range(1, len(tokens)):
            left = " ".join(tokens[:index]).rstrip(",").strip()
            right = " ".join(tokens[index:]).strip()
            if not left or not right:
                continue
            if tokens[index - 1] in _SPACE_CONNECTORS or tokens[index] in _SPACE_CONNECTORS:
                continue
            if is_title:
                if _has_hangul(left) and not _has_latin(left) and _has_latin(right) and not _has_hangul(right):
                    core = f"{right} ({left})"
                    break
            elif _has_hangul(left) and not _has_latin(left) and not _has_hangul(tokens[index]):
                formatted = _format_artist_pair(left, right)
                if formatted is not None:
                    core = formatted
                    break
                if _has_latin(tokens[index]):
                    break
    elif not is_title and _has_hangul(core) and _has_latin(core):
        close_idx = _find_hangul_paren_boundary(core)
        if 0 < close_idx < len(core) - 1 and core[close_idx + 1].isspace():
            left = core[:close_idx + 1].strip()
            right = core[close_idx + 1:].strip()
            if left and right and _has_hangul(left) and not _has_latin(left):
                sub = _split_trailing_paren(left)
                if sub is not None and _has_hangul(sub[1]) and not _has_latin(sub[1]):
                    formatted = _format_artist_pair(left, right)
                    if formatted is not None:
                        core = formatted
    if not is_title:
        canonical_artists, alias_hangul_pairs = _canonical_latin_artists()
        stripped = _strip_redundant_artist_hangul(core, canonical_artists, alias_hangul_pairs)
        if stripped != core:
            core = stripped
        else:
            x_parts, x_connectors = _split_x_collab_parts(core)
            if x_connectors:
                stripped_parts = [
                    _strip_redundant_artist_hangul(part, canonical_artists, alias_hangul_pairs)
                    for part in x_parts
                ]
                core = _join_artist_credits(stripped_parts, x_connectors)
    return f"{core} {' '.join(tags)}" if tags else core


_EDITION_TAG_RE = re.compile(
    r"^(?:"
    r"(?:official\s+)?(?:m/?v|music\s+video|video|lyric(?:s)?\s+video|audio|song\s+clip|visualizer)"
    r"|(?:dance\s+|exclusive\s+|special\s+)?performance(?:\s+(?:video|ver\.?|version)(?:\s*\d+)?)?"
    r"|moving\s+ver\.?|halloween\s+ver\.?"
    r"|dance\s+practice(?:\s+video)?|choreography(?:\s+(?:video|ver\.?|version))?"
    r"|stage\s+(?:video|cam|clip)|special\s+clip"
    # "[Stray Kids : SKZ-PLAYER]" names the series before the colon.
    r"|(?:[^:]*:\s*)?(?:official\s+)?(?:" + mv_filter.markers_pattern() + r")"
    r"|live\s+(?:at|in|from|on)\b.*"
    r"|live\s+(?:clip|video|stage|performance|ver\.?|version)\b.*"
    r"|.*\b(?:arena\s+tour|world\s+tour|dome\s+tour|kyocera\s+dome|tokyo\s+dome|coachella)\b.*"
    r"|(?:korean|kor|kr|english|eng|japanese|jpn|jp|chinese|chn)\s+ver(?:sion|\.)?"
    r")$",
    re.IGNORECASE,
)


def strip_edition_tags(title: str) -> str:
    """
    Strip non-remix video-edition, live-venue/tour, and language-version
    parenthetical or bracketed suffixes from a song display title while
    preserving remixes, featuring credits, dual-script titles, and song subtitles.
    """
    cleaned = _normalize_paren_spacing(title)
    if not cleaned:
        return ""
    tokens = []
    pos = 0
    for match in re.finditer(r"(\([^()]*\)|\[[^\[\]]*\])", cleaned):
        inner = match.group(0)[1:-1].strip()
        if (
            inner
            and not re.search(r"\b(?:remix|feat\.?|ft\.?|prod\.?)\b", inner, re.IGNORECASE)
            and _EDITION_TAG_RE.match(inner)
        ):
            tokens.append(cleaned[pos:match.start()])
            pos = match.end()
    if pos == 0:
        return cleaned
    tokens.append(cleaned[pos:])
    stripped = re.sub(r"\s{2,}", " ", "".join(tokens)).strip()
    return stripped if stripped else cleaned


def format_bilingual_name(text: str, *, is_title: bool = True) -> str:
    """Format bilingual Korean/Latin titles and artists as English / Romanized (Hangul)."""
    cleaned = strip_edition_tags(text) if is_title else _normalize_paren_spacing(text)
    if not cleaned:
        return ""
    if not is_title:
        segments = _split_top_level_commas(cleaned)
        if not segments:
            return _format_single_segment(cleaned, is_title=False)
        formatted_segments: list[str] = []
        for segment in segments:
            parts, connectors = _split_top_level_artist_credits(segment)
            formatted_parts = [_format_single_segment(part, is_title=False) for part in parts]
            formatted_segments.append(_join_artist_credits(formatted_parts, connectors))
        return ", ".join(formatted_segments)
    return _format_single_segment(cleaned, is_title=True)


def _artist_core_identity(core: str) -> tuple[str | None, bool]:
    if _has_latin(core) and not _has_hangul(core):
        return _canonical_artist_key(core), True
    split = _split_trailing_paren(core)
    if not split:
        return None, False
    outer, inner, _ = split
    if not (_has_latin(outer) and not _has_hangul(outer) and _has_hangul(inner) and not _has_latin(inner)):
        return None, False
    if "(" in inner or ")" in inner:
        return None, False
    inner_compact = re.sub(r"\s+", "", inner.strip())
    if inner_compact in _ALL_KNOWN_GROUP_KOREAN_NAMES and not _hangul_matches_latin_artist(inner, outer):
        return None, False
    return _canonical_artist_key(outer), False


def _transform_artist_cores(artist: str, transform) -> str:
    segments = _split_top_level_commas(artist)
    if not segments:
        return artist
    out_segments: list[str] = []
    for segment in segments:
        parts, connectors = _split_top_level_artist_credits(segment)
        out_parts: list[str] = []
        for part in parts:
            core, tags = _peel_group_tags(part)
            x_parts, x_connectors = _split_x_collab_parts(core)
            if x_connectors:
                new_x_parts = []
                for x_part in x_parts:
                    x_core, x_tags = _peel_group_tags(x_part)
                    x_core = transform(x_core)
                    new_x_parts.append(f"{x_core} {' '.join(x_tags)}" if x_tags else x_core)
                new_core = _join_artist_credits(new_x_parts, x_connectors)
            else:
                new_core = transform(core)
            out_parts.append(f"{new_core} {' '.join(tags)}" if tags else new_core)
        out_segments.append(_join_artist_credits(out_parts, connectors))
    return ", ".join(out_segments)


_BILLING_CREDIT_SPLIT_RE = re.compile(r"\s*(?:,|&|\band\b)\s*", re.IGNORECASE)


def _is_billing_credit(artist: str, act: str, aliases) -> bool:
    """Return whether every name in `artist` is `act` or one of its billing aliases (its singing cast)."""
    names = {normalize_text(name).strip().casefold() for name in (act, *aliases)}
    parts = [part for part in _BILLING_CREDIT_SPLIT_RE.split(artist) if part.strip()]
    return bool(parts) and all(normalize_text(part).strip().casefold() in names for part in parts)


def normalize_chart_artists(songs: list[dict], *, only_cleaned: bool = False) -> list[dict]:
    """
    Normalize artist display names deterministically across a chart and unify
    conflicting spellings of the same act to one canonical spelling.
    """
    eligible: list[tuple[int, dict]] = []
    for idx, song in enumerate(songs):
        artist = song.get("artist")
        if not isinstance(artist, str) or not artist.strip():
            continue
        if only_cleaned and song.get("title_cleaned") != "true":
            continue
        if has_uncleaned_metadata(
            song.get("title", ""), artist,
            raw_title=song.get("_raw_title") or None, cleaned=song.get("title_cleaned") == "true",
        ):
            continue
        song["artist"] = format_bilingual_name(artist, is_title=False)
        act = song.get("_credit_act")
        if act and _is_billing_credit(song["artist"], act, song.get("_credit_aliases") or ()):
            song["artist"] = act
        eligible.append((idx, song))

    # Track per-act spelling statistics so conflicting variants unify deterministically.
    stats: dict[str, dict[str, list]] = {}
    for order_idx, (_, song) in enumerate(eligible):
        raw_rank = str(song.get("rank") or "").strip()
        rank_val = int(raw_rank) if raw_rank.isdigit() else 10**9

        def _record(core: str) -> str:
            act_key, is_plain = _artist_core_identity(core)
            if act_key:
                variants = stats.setdefault(act_key, {})
                entry = variants.get(core)
                if entry is None:
                    variants[core] = [is_plain, 1, rank_val, order_idx]
                else:
                    entry[1] += 1
                    if rank_val < entry[2]:
                        entry[2] = rank_val
            return core

        _transform_artist_cores(song["artist"], _record)

    canonical_by_key: dict[str, str] = {}
    for act_key, variants in stats.items():
        if len(variants) <= 1:
            continue
        canonical_by_key[act_key] = max(
            variants,
            key=lambda name: (
                variants[name][0],
                variants[name][1],
                -variants[name][2],
                -variants[name][3],
            ),
        )

    if canonical_by_key:
        def _replace(core: str) -> str:
            act_key, _ = _artist_core_identity(core)
            return canonical_by_key.get(act_key, core) if act_key else core

        for _, song in eligible:
            song["artist"] = _transform_artist_cores(song["artist"], _replace)

    return songs


def needs_latin_name(text: str, *, is_title: bool = True) -> bool:
    """Return whether the name contains letters and none are Latin."""
    cleaned = _normalize_paren_spacing(text)
    if is_title:
        core, _ = _extract_title_tags(cleaned)
        return _has_letters_without_latin(core)
    segments = _split_top_level_commas(cleaned)
    for segment in segments:
        parts, _ = _split_top_level_artist_credits(segment)
        for part in parts:
            core, _ = _peel_group_tags(part)
            if _has_letters_without_latin(core):
                return True
    return False


def _clean_chunk(songs: list[dict]) -> None:
    """Clean titles and artists in place, splitting chunks on cutoffs."""
    entries = "\n".join(
        f"{i + 1}. title: {s['title']} | artist: {s['artist']}"
        for i, s in enumerate(songs)
    )

    try:
        text = call_gemini(
            _PROMPT_TEMPLATE.format(entries=entries),
            response_schema=_CLEAN_RESPONSE_SCHEMA,
            thinking_level=_THINKING_LEVEL,
        )
    except ResponseCutOff:
        if len(songs) > MIN_SPLIT_SIZE:
            middle = len(songs) // 2
            print(f"  [title_cleaner] Gemini response cut off - splitting {len(songs)} titles.")
            _clean_chunk(songs[:middle])
            _clean_chunk(songs[middle:])
        else:
            print("  [title_cleaner] Gemini response cut off - using original titles.")
        return
    if text is None:
        return

    try:
        cleaned = json.loads(text)
        if not isinstance(cleaned, list) or len(cleaned) != len(songs):
            raise ValueError("Response length mismatch")
    except (json.JSONDecodeError, ValueError) as e:
        print(f"  [title_cleaner] Chunk cleanup failed ({e}) - using original titles.")
        return

    for song, item in zip(songs, cleaned):
        raw_title = item.get("title") if isinstance(item, dict) else None
        raw_artist = item.get("artist") if isinstance(item, dict) else None
        cand_title = normalize_text(raw_title.strip()) if isinstance(raw_title, str) else ""
        cand_artist = normalize_text(raw_artist.strip()) if isinstance(raw_artist, str) else ""
        source_title = song.get("_raw_title") or song.get("title") or ""
        if (not cand_title or not cand_artist
                or has_uncleaned_metadata(cand_title, cand_artist, raw_title=source_title)):
            if song.get("title_cleaned") == "true":
                song["title_cleaned"] = "false"
            continue

        formatted_title = format_bilingual_name(cand_title, is_title=True)
        formatted_artist = format_bilingual_name(cand_artist, is_title=False)
        song["title"] = formatted_title
        song["artist"] = formatted_artist
        title_cleaned = not needs_latin_name(formatted_title)
        artist_cleaned = not needs_latin_name(formatted_artist, is_title=False)
        if title_cleaned and artist_cleaned:
            song["title_cleaned"] = "true"
        elif song.get("title_cleaned") == "true":
            song["title_cleaned"] = "false"


def clean_titles(songs: list[dict]) -> list[dict]:
    """
    Call Gemini to clean up raw YouTube titles and uploader names, in
    small chunks rather than one large request (keeps each prompt
    focused, and one bad/failed chunk doesn't affect the rest). Chunks
    run concurrently since they're independent - see _CHUNK_WORKERS.

    Updates titles and artists in place and marks complete pairs as cleaned.
    Returns the same list (modified).
    """
    for song in songs:
        if song.get("title"):
            song["title"] = normalize_text(song["title"])
        if song.get("artist"):
            song["artist"] = normalize_text(song["artist"])

    if not gemini_client.is_available():
        return songs

    chunks = chunked(songs, size=_CHUNK_SIZE)
    if len(chunks) <= 1:
        for chunk in chunks:
            _clean_chunk(chunk)
    else:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(_CHUNK_WORKERS, len(chunks))
        ) as pool:
            list(pool.map(_clean_chunk, chunks))

    print(f"  [title_cleaner] Finished cleanup requests for {len(songs)} song(s).\n")
    return songs
