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
import unicodedata
from pathlib import Path

import yaml

from shared import config, gemini_client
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
- Song title: keep the song name and its featuring, producer, and version tags. \
Remove leading video-tag brackets like "[MV]", "[M/V]", "[CHOREOGRAPHY]", \
"[BANGTAN BOMB]", and "[STATION]". Remove suffixes like "Official MV", \
"M/V", "Official Music Video", "Official Video", "Official Lyric Video", \
"Lyric Video", "Official Song Clip", "Performance Video", "Dance Practice", \
"Stage Cam", "Stage Clip", "Live Clip", "Special Performance", "Visualizer", \
"Official Audio", and any soundtrack or studio suffixes after a "|" pipe \
(such as "| KPop Demon Hunters | Sony Animation").
- Artist name: keep only the actual performing group or artist name (keep fictional \
group names such as "HUNTR/X" or "Saja Boys"). Remove "(pinned video only)" and \
any song title prefix from artist/uploader strings (such as \
"HUNTR/X - Golden (pinned video only)"). Remove studio, distributor, or label \
prefixes/suffixes like "HYBE LABELS", "HYBE LABELS and", "JYP Entertainment", \
"SM Entertainment", "YG Entertainment", "Big Hit Music", "Sony Animation", \
"Sony Pictures Animation", and similar. Remove "Official" or "and X more".
- Distributor, label, and studio uploader channels: when the artist field is a \
distributor, label, or studio channel name (such as "1theK", "HYBE LABELS", \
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
- Keep the cleaned title and artist in their original script. Add the official English name \
in parentheses when the song name or artist name has letters but no Latin letters. \
Use a standard romanization if there is no official English name. For a title, put the \
Latin name immediately after the song name, before any tags such as (feat. X), (ft. X), \
(with X), (Prod. X), (Orchestra Ver.), (Acoustic Version), or (Dance Remix). \
Ignore any letters in those tags when deciding if the song name needs a Latin name. \
Keep an existing Latin name in parentheses in place. Keep names with Latin letters or \
with no letters unchanged at this step. \
Examples: 널 becomes 널 (Neol), 아이유 becomes 아이유 (IU), and \
딴소리 (feat. 안신애) becomes 딴소리 (Ttansori) (feat. 안신애).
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
    r"^(?:feat|ft|with|prod)(?:\.|\s)|(?:^|\s)(?:ver\.?|version|remix)$",
    re.IGNORECASE,
)

_UNCLEANED_TITLE_RE = re.compile(
    r"^\s*\[(?:MV|M/V|CHOREOGRAPHY|BANGTAN\s+BOMB|STATION)\]"
    r"|\|"
    r"|\b(?:Official\s+(?:M/?V|Music\s+Video|Video|Lyric(?:s)?\s+Video|Audio|Song\s+Clip)"
    r"|Lyric(?:s)?\s+Video"
    r"|Dance\s+Practice(?:\s+Video)?"
    r"|(?:Dance\s+|Exclusive\s+|Special\s+)?Performance\s+Video"
    r"|Stage\s+(?:Video|Cam|Clip)"
    r"|Live\s+Clip)\b"
    r"|(?<![A-Za-z])M/V(?![A-Za-z])",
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


@functools.cache
def _load_shared_label_uploaders(channels_dir: Path) -> tuple[str, ...]:
    """Load shared distributor/label uploader names from manual channel lists."""
    labels = set(_SUPPLEMENTAL_LABEL_UPLOADERS)
    try:
        paths = sorted(channels_dir.glob("*_manual.yaml"))
    except OSError:
        paths = []
    for path in paths:
        try:
            entries = yaml.safe_load(path.read_text(encoding="utf-8")) or []
        except (OSError, UnicodeError, yaml.YAMLError):
            continue
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if isinstance(entry, dict) and entry.get("shared") and entry.get("display_name"):
                name = normalize_text(str(entry["display_name"]).strip()).lower()
                if name:
                    labels.add(name)
    return tuple(sorted(labels, key=len, reverse=True))


@functools.cache
def _uncleaned_artist_re(channels_dir: Path) -> re.Pattern[str]:
    labels = _load_shared_label_uploaders(channels_dir)
    return re.compile(
        r"\(\s*pinned\s+video\s+only\s*\)"
        r"|(?:^|(?<![A-Za-z0-9]))(?:"
        + "|".join(re.escape(label) for label in labels)
        + r")(?:$|(?![A-Za-z0-9]))",
        re.IGNORECASE,
    )


def has_uncleaned_metadata(title: str, artist: str) -> bool:
    """Return whether title or artist still carries raw video tags or label uploader names."""
    norm_title = normalize_text(title or "")
    norm_artist = normalize_text(artist or "")
    return bool(
        _UNCLEANED_TITLE_RE.search(norm_title)
        or _uncleaned_artist_re(Path(config.CHANNELS_DIR)).search(norm_artist)
    )


def needs_title_cleanup(title: str, artist: str) -> bool:
    """Return whether a title/artist pair needs Latin naming or metadata cleanup."""
    return (
        needs_latin_name(title)
        or needs_latin_name(artist, is_title=False)
        or has_uncleaned_metadata(title, artist)
    )


def _title_before_tags(title: str) -> str:
    depth = 0
    start = 0
    for index, char in enumerate(title):
        if char == "(":
            if depth == 0:
                start = index
            depth += 1
        elif char == ")" and depth:
            depth -= 1
            if depth == 0 and _TITLE_TAG.search(title[start + 1:index].strip()):
                return title[:start]
    return title


def needs_latin_name(text: str, *, is_title: bool = True) -> bool:
    """Return whether the name contains letters and none are Latin."""
    if is_title:
        text = _title_before_tags(text)
    has_letters = False
    for char in text:
        if not char.isalpha():
            continue
        has_letters = True
        for letter in unicodedata.normalize("NFKC", char):
            if "LATIN" in unicodedata.name(letter, "").split():
                return False
    return has_letters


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
        if not cand_title or not cand_artist or has_uncleaned_metadata(cand_title, cand_artist):
            if song.get("title_cleaned") == "true":
                song["title_cleaned"] = "false"
            continue

        song["title"] = cand_title
        song["artist"] = cand_artist
        title_cleaned = not needs_latin_name(cand_title)
        artist_cleaned = not needs_latin_name(cand_artist, is_title=False)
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
