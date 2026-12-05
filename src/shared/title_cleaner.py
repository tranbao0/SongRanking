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
import json
import re
import unicodedata

from shared import gemini_client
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
Remove suffixes like "Official MV", \
"M/V", "Official Music Video", "Official Video", "Official Lyric Video", \
"Lyric Video", "Performance Video", "Dance Practice", "Stage Clip", "Live Clip", \
"Special Performance", "Visualizer", "Official Audio", and anything after a "|" pipe.
- Artist name: keep only the group or artist name. Remove label prefixes/suffixes \
like "HYBE LABELS", "HYBE LABELS and", "JYP Entertainment", "SM Entertainment", \
"YG Entertainment", "Big Hit Music", and similar. Remove "Official" or "and X more".
- Distributor and label uploader channels: when the artist field is a distributor or \
label channel name (such as "1theK", "Stone Music Entertainment", "GENIE MUSIC", \
"SUPER SOUND Bugs!", "VLENDING", "THEBLACKLABEL", "Brand New Music", "SMTOWN", \
"Starship Entertainment", "AMOEBACULTURE", "AOMG", "Mystic Story", "BPM Entertainment", \
"HIGH UP Entertainment", "RBW", "DSPmedia", "FNCEnt", "Warner Music Korea", \
"DanalEntertainment", "Mirrorball Music", or "POCLANOS"), extract the performing \
artist from the video title so the artist field names the performer.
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
        title_cleaned = False
        artist_cleaned = False
        if item.get("title"):
            song["title"] = normalize_text(item["title"].strip())
            title_cleaned = bool(song["title"]) and not needs_latin_name(song["title"])
        if item.get("artist"):
            song["artist"] = normalize_text(item["artist"].strip())
            artist_cleaned = bool(song["artist"]) and not needs_latin_name(song["artist"], is_title=False)
        if title_cleaned and artist_cleaned:
            song["title_cleaned"] = "true"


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
