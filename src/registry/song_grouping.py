"""
Groups a channel's videos into songs, so multiple uploads of the same
underlying song (official MV + performance video + dance practice +
lyric video, etc.) aggregate into one chart entry instead of splitting
view counts across separate rows.

Teasers are not part of this - mv_filter's blocklist excludes them before
a video ever reaches catalog sync, since a teaser isn't the song itself
and shouldn't contribute views to it (or exist as its own chart entry).

Additive, not a full recompute: once a video has a song_id it's never
re-classified, so a sync only ever spends work (local or AI) on videos
that don't have one yet.

On most channels a title alone is enough - the channel already implies a
single artist. On shared channels, every tier folds the confirmed artist into its matching
key/context, so two different artists' identically-titled songs can't
collide into one group.

Grouping is channel-scoped by default (existing_videos/new_videos are
whatever the caller passes in), but callers can merge in another
channel's existing videos too - e.g. catalog.py does this when a shared
channel's video matches a confirmed artist that already has its own
tracked channel - so the same song uploaded to two different channels
(an artist's own channel and a broadcast/stage channel re-uploading
them, for example) still resolves to one song_id instead of two. A
newly created song is anchored to that artist's own channel when
artist_home_channels resolves one, so a later upload on a third channel
can still find it.

Three tiers, cheapest first:
  1. Exact match against every already-grouped existing video's
     normalized title - free, no AI, and the common case for a video
     that's an official-cut duplicate of something already tracked.
  2. Local normalization among the remaining new videos (free, no AI) -
     strips predictable video-type suffixes ("Official MV", "Dance
     Practice", ...) and groups same-batch videos whose normalized
     titles match exactly.
  3. Chunked AI pass (Gemini, via gemini_client) for whatever's left -
     stylized titles, alternate romanizations, etc. Given each existing
     song's canonical title as a candidate, so a new upload can link to
     an existing song instead of spawning a duplicate. On transport or
     parse failure the chunk's videos are left with song_id NULL (omitted
     from the return map) so `regroup` can finish them later - minting
     singletons here would lock them permanently, since grouping is
     additive and never revisits an assigned song_id.

A re-arranged version of a song - remix, acoustic, instrumental, vocal,
karaoke, a cappella, sped-up/slowed - counts as the same song and merges
into the original's entry, just like an official MV and its dance
practice. A different-language re-recording ("(Japanese Ver.)",
"(English Ver.)", ...) merges the same way.

Each Gemini chunk sees the songs created by earlier chunks on the same channel.
"""

import json
import re
from collections import deque
from datetime import datetime
from enum import Enum, auto

from shared import gemini_client
from shared.gemini_client import MIN_SPLIT_SIZE, ResponseCutOff, call_gemini, chunked
from shared.text_norm import normalize_text

_VIDEO_TYPE_KEYWORDS = (
    "official", "mv", "m/v", "lyric", "performance", "practice",
    "choreography", "video", "audio", "visualizer", "live",
)

# Camera-angle/take qualifiers on a Dance Practice or Performance Video -
# "(Moving Cam ver.)", "(Fix ver.)", "(Close-up ver.)" - name which camera
# recorded the same performance and merge with the plain upload. Matched
# with \b rather than substring-in-content so words like "cam" do not match
# inside unrelated words. Checked separately from _VIDEO_TYPE_KEYWORDS
# because a bracket containing only one of these words (e.g. "(Moving Cam)")
# has no other video-type keyword and would otherwise stay intact.
_CAMERA_ANGLE_RE = re.compile(
    r"\b(moving|fix(?:ed)?|cam|close-?up|onetake|one-take|front-?cam|vertical|horizontal)\b",
    re.IGNORECASE,
)

# A "(...Ver.)" tag merges with the plain upload regardless of its wording
# or video type: costume themes ("Halloween ver."), camera angles,
# occasions, producer/remix aliases ("Steve Aoki Ver."), and languages
# ("Japanese Ver.") all count as versions of the same song.
_VER_TAG_RE = re.compile(r"\bver(?:sion)?\.?\b", re.IGNORECASE)

# Rearrangement/mix markers - "(Remix)", named producer/DJ remixes
# ("(Sara Landry Remix)"), "(Acoustic Ver.)", "(Instrumental)"/"(Inst.)",
# "(Vocal Ver.)", "(Karaoke Ver.)", "(A Cappella)"/"(Acapella)", "(Sped Up
# Ver.)", "(Slowed)" - merge with the plain upload. Matched with \b rather
# than substring-in-content so "inst" does not match inside unrelated words.
_ARRANGEMENT_RE = re.compile(
    r"\b(remix|acoustic|instrumental|inst\.?|vocal|karaoke|a\s*cappella|acapella|"
    r"sped[\s-]?up|slowed)\b",
    re.IGNORECASE,
)

# Bracketed language names with or without a "Ver." tag - "(Japanese
# Ver.)", "(Japanese)", "(Chinese Ver.)" - merge with the plain upload as
# versions of the same song.
_LANGUAGE_RE = re.compile(
    r"\b(korean|japanese|chinese|english|mandarin|cantonese|thai|spanish|french|german)\b",
    re.IGNORECASE,
)

_BRACKET_RE = re.compile(r"[\(\[\{][^\)\]\}]*[\)\]\}]")
_QUALITY_BRACKET_RE = re.compile(r"[\(\[\{]\s*(?:4k|uhd|hd|fhd|1080p|60fps)\s*[\)\]\}]", re.IGNORECASE)
_INLINE_VER_RE = re.compile(
    r"-\s*(?:(?:jp|jpn|kr|kor|cn|chn|en|eng|korean|japanese|chinese|english|"
    r"mandarin|cantonese|thai|spanish|french|german)\s+)?"
    r"ver(?:sion)?\.?(?:\s*[\w.]+)?\s*-",
    re.IGNORECASE,
)
_TRAILING_HANDLE_RE = re.compile(r"(?:\s+@[\w.-]+)+\s*$")
_MV_TOKEN_RE = re.compile(r"\bm\s*/\s*v\b|\bmv\b", re.IGNORECASE)
_PERFORMANCE_MV_SUFFIX = re.compile(r"\s+performance\s+(?:m\s*/\s*v|mv)\b\W*$", re.IGNORECASE)
_PUNCT_RE = re.compile(r"[^\w\s]")
_WHITESPACE_RE = re.compile(r"\s+")

# Strip whole upload-type phrases at the end of the title.
_UPLOAD_TYPE_MARKERS = [
    "official music video", "official lyric video", "official performance video",
    "official dance practice", "special performance video", "dance performance video",
    "choreography version", "choreography video", "performance version", "official video",
    "official audio", "official mv", "music video hd", "music video", "lyric video",
    "lyrics video", "lyric visualizer", "lyrics visualizer", "dance practice video",
    "choreography practice video", "choreography practice", "dance practice",
    "dance version", "dance performance", "dance video", "performance video",
    "performance practice", "performance film", "practice video", "band version",
    "visualizer", "official", "audio clip", "audio", "instrumental", "remix",
    "acoustic", "vocal", "karaoke", "acapella", "a cappella", "sped up", "slowed",
    "performance mv", "live dance practice", "special performance", "stage practice",
    "stage video", "stage clip", "stage cam", "live performance", "live clip",
    "live stage", "choreography demo", "mv hd",
]
_TRAILING_MARKER_RE = re.compile(
    r"(?:\s+(?:" + "|".join(sorted((re.escape(m) for m in _UPLOAD_TYPE_MARKERS), key=len, reverse=True)) + r"))+$"
)

# Grouping runs on Gemini 4 Hydrogen with low thinking.
_GROUP_MODEL = "gemini-4-hydrogen"
_GROUP_THINKING_LEVEL = "low"

_GROUP_PROMPT = """\
Classify YouTube uploads by the underlying song and artist.

Merge uploads of the same song by the same artist:
- Any presentation format: official MV, M/V, lyric video, ENG lyric video, dance
  practice (any camera: fix, moving cam, close-up, front cam, vertical, day 1/2/3
  progress), choreography video or demo, performance MV, video or film, special or
  conceptual performance film and its rehearsal, stage practice, live clip, stage,
  stage cam, broadcast stage, encore, showcase, concert or festival stage, fancam,
  member focus cam, visualizer, lyric ASMR and lyric calligraphy videos, plain audio,
  and game or avatar dance videos (ZEPETO).
- Intro performances, special stages, and award-show or year-end stages of the
  artist's own song, and their practice videos ('IDOL' Intro Performance @2018 MMA,
  2019 MMA 'Dionysus' Intro Performance Dance Practice).
- Channel series clips (BANGTAN BOMB, T:TIME, and similar) that show a stage or
  practice of one named song (Last day of 'FAKE LOVE' stage, V's hard dance
  practice), and dance practice or performance video sketch clips of one song.
- Repeat broadcasts that differ only by date or show name, different live occasions
  of the same song, and a cross-edit (교차 편집) of one song's stages.
- Arrangements: remix (including named producer/DJ remixes), acoustic, instrumental,
  vocal, karaoke, a cappella, sped-up, slowed, band ver., piano ver., live ver., and
  any "(... Ver.)" or "(... Version)" tag, also inside the quoted title, including a
  named official mix (CEREMONY (KARMA Version)), an arrangement for a named occasion
  (Rock Ver. at a festival), bare Ver. A / Ver. B / Ver.1 / Ver.2, themed tags
  (Winter ver., SKZOO ver., Halloween ver., Moonlight/Sunlight cut), Director's Cut,
  Extended ver., Uncut, B-side, Plan A / Plan B, Part.1 / Part.2 cuts of one release,
  and #1 MV / #2 Performance Video.
- Language versions: (Japanese Ver.), (English Ver.), (Chinese Ver.), (Korean Ver.),
  and explicit translated title pairs (Love Shot / 宣告 (Love Shot)).
- The same song in another romanization or in native script (Supernova / 슈퍼노바),
  and differences in stylized punctuation, spacing, brackets, an [MV] prefix,
  abbreviation, or expansion.
- An upload that names the song only by an unambiguous hashtag (#babystep).
- A producer credit and a feat. credit that name the same collaborator. An upload of
  the same language version can omit a headline feat. credit.
- Self MVs, fan music video projects, and member-produced alternate edits of the song.
- A combined talk-and-stage broadcast that includes an actual performance of the song.

Match romanizations and artist names across scripts and formatting: PLAVE and
PLAVE(플레이브), Eric Nam and Eric Nam (에릭남), and MIMI (OH MY GIRL) and
MIMI(미미) (OH MY GIRL) each refer to the same artist.

Keep these as separate songs. Each one is still a song upload: give it its own
group (or merge it only with uploads of that same cover, medley, or take), and
never put it in rejected:
- Different artists, even with the same title, including two artists' takes on one
  OST title.
- Numbered or qualified sequels: "Supernova" and "Supernova 2".
- Native-script (Hangul, Japanese, Chinese) titles that differ by even one character,
  unless they are an explicit language-version pair. Compare them character by
  character.
- Different feat. or collaboration credits (feat. X and feat. Y, or a version with an
  added guest verse and one without).
- Covers: "Original Song by X" or "Original Song: X", special stages of another
  artist's song, cover contests, survival-show contestants, a self-cam
  cover of another artist's song, and comedic MV parody series.
- Medleys or combo videos that name two or more songs ('Candle' & 'I Feel You'),
  including titles that pair 'Intro' with a song ('Intro' + 'Given-Taken',
  'Intro+SUN KISS', "Intro" & "Just right").
  Never merge a medley into one of the songs it names.
- Per-member solo "Original Stage" takes where each member performs the whole song
  alone.
- When the identity is uncertain, keep the uploads separate.

Use [artist: X] labels as artist context. Use [tags: ...] only as a supporting hint.

Reject non-song uploads and put each of their numbers in rejected:
- Behind the scenes, making, MV behind, stage behind, MV shooting, MV shooting sketches,
  메이킹, 비하인드, 촬영 현장, 촬영기, filming-set footage, NG cuts, and bloopers. In old
  2010s titles, "BTS" can mean behind the scenes ('SHOCK' (BTS: Music Video pt.1)).
- MV commentary, 코멘터리, MV 해석, and MV theory.
- Reactions, 리액션, watch-alongs, and series that revisit other artists' MVs.
- Fanchant and 응원법 guides.
- Release countdowns, MV event milestone celebrations (달성 영상), and view-milestone
  or pledge (공약) videos, even when they name a content type.
- Poster, MD, and jacket shoots.
- Vlogs, talk segments, episodes of the artist's own variety or vlog shows, dorm logs,
  afterparty talks, standby or monitoring footage, greetings, announcements, and
  episodic MV documentaries.
- Teasers, trailers, 미리보기 previews, audio snippets or audio guides that span
  several tracks, spots, viewing guides, tech demos, casting or fan-event promos,
  encore VCRs that name no song, and concert history retrospectives.
Real song titles can contain these words ("Behind U", "Behind The Shine", "Talk that
Talk", "Small Talk", "BODY TALK", "Love Talk"). Judge the content, not the keyword:
never reject a song performance because of a word in its title. Covers, medleys,
special stages, stage cams, lyric clips that play the song, and talk-and-stage
broadcasts with a performance are song uploads: never reject them.

Songs already tracked and their stable IDs:
{existing}

New titles to classify (numbered 1 to {n}):
{entries}

For each song group, set existing_id to the matching tracked song ID, or null for a
new song. Put each number in exactly one group's members list or in rejected.
A song with one upload can form its own group."""

_GROUP_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "groups": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "existing_id": {"type": ["integer", "null"]},
                    "members": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["existing_id", "members"],
            },
        },
        "rejected": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["groups", "rejected"],
}


def normalize_title(title: str) -> str:
    """
    Build a matching key from normalized text, ignoring upload types and punctuation.
    Preserve a key for titles made entirely of format markers.
    """
    def _strip_bracket(match):
        content = match.group(0).lower()
        is_marker = (
            any(kw in content for kw in _VIDEO_TYPE_KEYWORDS)
            or _CAMERA_ANGLE_RE.search(content)
            or _VER_TAG_RE.search(content)
            or _ARRANGEMENT_RE.search(content)
            or _LANGUAGE_RE.search(content)
            or bool(_QUALITY_BRACKET_RE.fullmatch(content))
        )
        return "" if is_marker else match.group(0)

    text = normalize_text(title)
    text = _TRAILING_HANDLE_RE.sub("", text)
    text = _INLINE_VER_RE.sub(" ", text)
    text = _BRACKET_RE.sub(_strip_bracket, text)
    text = _PERFORMANCE_MV_SUFFIX.sub("", text)
    text = _MV_TOKEN_RE.sub(" ", text)
    text = _PUNCT_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip().lower()
    return _TRAILING_MARKER_RE.sub("", text).strip() or text


# Match base artists before subunit tags. A hyphen followed by one romanized
# Korean syllable at a word boundary continues a given name.
_ARTIST_PREFIX = r"(?<![\w-])"
_ARTIST_SUFFIX = (
    r"(?!\w|-"
    r"(?:kk|tt|pp|ss|jj|ch|sh|[gkndtrlmbpsjch])?"
    r"[wy]?(?:ae|ah|eo|eu|ee|oo|ou|oe|ui|[aeiou])"
    r"(?:ng|[nmlkptbg])?"
    r"(?!\w))"
)


def _artist_regex_body(name: str) -> str:
    # Spaces in an artist name match spaces or hyphens ("LEE MU JIN" matches "Lee Mu-jin").
    parts = [re.escape(part) for part in re.split(r"[\s-]+", name) if part]
    if len(parts) > 1 and not name[0].isspace() and not name[-1].isspace() and "-" not in (name[0], name[-1]):
        return r"[\s-]+".join(parts)
    return re.escape(name)


def artist_pattern(name: str, match_terms: tuple[str, ...] | None = None) -> re.Pattern:
    """
    Compile a confirmed-artist name (or explicit match phrases) into its
    title-matching regex. The single source of truth for that anchoring -
    _ArtistIndex builds its combined prefilter from the same anchors, and a
    prefilter anchored differently from the individual patterns would reject
    titles those patterns would have matched.
    """
    terms = tuple(normalize_text(term) for term in (match_terms or (name,)))
    body = "|".join(_artist_regex_body(term) for term in terms)
    if len(terms) > 1:
        body = f"(?:{body})"
    return re.compile(_ARTIST_PREFIX + body + _ARTIST_SUFFIX, re.IGNORECASE)


def _pattern_body(name: str, pattern: re.Pattern) -> str:
    raw = pattern.pattern
    if raw.startswith(_ARTIST_PREFIX) and raw.endswith(_ARTIST_SUFFIX):
        return raw[len(_ARTIST_PREFIX):-len(_ARTIST_SUFFIX)]
    return _artist_regex_body(normalize_text(name))


_ROMANIZED_TOKEN = r"[A-Za-z0-9][A-Za-z0-9&*.!'’+\-]*"
_ROMANIZED_RUN = rf"{_ROMANIZED_TOKEN}(?: {_ROMANIZED_TOKEN})*"
_HANGUL_GLOSS_AFTER = re.compile(
    rf"(?<![A-Za-z0-9&*.!'’+\-])({_ROMANIZED_RUN}) ?\(\s*[가-힣]"
)
_HANGUL_GLOSS_BEFORE = re.compile(rf"[가-힣]+ ({_ROMANIZED_RUN})(?![A-Za-z0-9])")
_HANGUL_GLOSS_BEFORE_PAREN = re.compile(rf"[가-힣]+ ?\(\s*({_ROMANIZED_RUN})\s*\)")
_INNER_CREDIT = re.compile(r" (?:of|with|feat\.?|ft\.?|x|and) ", re.IGNORECASE)
_LEADING_CREDIT = re.compile(
    r"^(?:(?:feat|ft|prod|with|by|of|and|x|vs)\.?(?:&feat\.?)?\s+)+",
    re.IGNORECASE,
)
# A quote mark right after a letter or digit is an apostrophe (Let's, N'-56).
_QUOTED_SONG = re.compile(r"""(?<![A-Za-z0-9])['‘’"“”]([^'‘’"“”]+)['‘’"“”]""")
_CREDIT_WORD = r"(?:feat|ft|with|prod|of|by)"
_SONG_CREDIT = re.compile(rf"{_CREDIT_WORD}[.:]?\s*[^()]*$", re.IGNORECASE)
_CREDIT_TOKENS = re.compile(rf"(?<!\w){_CREDIT_WORD}(?!\w)|[()\[\]]", re.IGNORECASE)
_NAME_PUNCTUATION = re.compile(r"[\W_]")
_SPACE_KEY_SEP_RE = re.compile(r"[\s\-–\u2014]+")
_SUBUNIT_SUFFIX_RE = re.compile(_ARTIST_SUFFIX, re.IGNORECASE)
_LEADING_BRACKET_RE = re.compile(r"^\[([^\]]*)[\]\}]\s*")
_LEADING_FORMAT_PAREN_RE = re.compile(
    r"^\(\s*(?:official\s+)?(?:m/?v|music\s+video|live\s+clip|special\s+clip|"
    r"performance\s+m/?v|golden\s+stage|audio)\s*\)\s*",
    re.IGNORECASE,
)
_PIPE_CHAR_RE = re.compile(r"[|｜ㅣ]")
_PIPE_SPLIT_RE = re.compile(r"\s*[|｜ㅣ]\s*")
_SPACED_SLASH_RE = re.compile(r"\s+/\s+")
_STANDALONE_M_END_RE = re.compile(r"(?<![A-Za-z0-9])[Mm]$")
_STANDALONE_V_START_RE = re.compile(r"^[Vv](?![A-Za-z0-9])")
_SPACED_DASH_RE = re.compile(r"\s+[-–\u2014]\s+")
_SONG_DELIM_RE = re.compile(r"\s+_|_\s+|(?<=[\w\)])_(?=\S)|[♬♪]|(?<![A-Za-z0-9])['‘’\"“”「『]")
_TRAILING_BRACKET_RE = re.compile(r"(?:\s*\[[^\]]*\])+\s*$")
_INLINE_FEAT_CUT_RE = re.compile(r"(?<!\w)(?:feat|ft|prod|with)\.?(?!\w).*$", re.IGNORECASE)
_INLINE_OF_CUT_RE = re.compile(r"(?<!\w)of(?!\w).*$", re.IGNORECASE)
_FORMAT_HEADER_RE = re.compile(
    r"^(?:(?:official|special|full|4k|hd)\s+)*"
    r"(?:m\s*/\s*v|mv|music\s+video|official\s+video|live(?:\s+clip)?|"
    r"official\s+audio|audio|performance(?:\s+video)?|dance\s+practice|"
    r"lyric(?:\s+video)?|visualizer|stage(?:\s+clip)?|clip)$",
    re.IGNORECASE,
)
_RHS_FORMAT_SUFFIX_RE = re.compile(
    r"\s+(?:official\s+)?(?:m\s*/\s*v|mv|music\s+video|video|audio|"
    r"lyric(?:s)?\s+video|live\s+clip|dance\s+practice|"
    r"performance(?:\s+video)?|stage(?:\s+(?:clip|cam|video))?|visualizer)\b.*$",
    re.IGNORECASE,
)
_DASH_INLINE_CREDIT_RE = re.compile(
    r"(?:(?<!\w)(?:feat|ft|prod)\.?(?:\s*&\s*feat\.?)?\s+|(?<=[)'’”\"\u3131-\uD7A3])\s+with\b)",
    re.IGNORECASE,
)
_RELEASE_SUFFIX_RE = re.compile(
    r"\s+(?:(?:1st|2nd|3rd|\d+th|debut|digital|special|pre-?release|mini|full|repackage)\s+)*"
    r"(?:single|album|ep|track|song|unit|video|performance\s+video|special\s+video|"
    r"dance\s+practice|lyric\s+video|music\s+video|live(?:\s+clip)?|official\s+m/?v|m/?v)\b.*$",
    re.IGNORECASE,
)
_TRAILING_NATIVE_GLOSS_RE = re.compile(
    r"^([A-Za-z0-9(][A-Za-z0-9()&*.!'’+\-\s]*?)\s+[가-힣一-龥ぁ-んァ-ン].*$"
)
_LEADING_NATIVE_GLOSS_RE = re.compile(
    r"^[가-힣一-龥ぁ-んァ-ン]+\s+([A-Za-z0-9(][A-Za-z0-9()&*.!'’+\-\s]*)$"
)
_LATIN_OR_DIGIT_RE = re.compile(r"[A-Za-z0-9]")
_COLLAB_SPLIT_RE = re.compile(
    r",|\s+[xX×&]\s+|(?<=\))\s*[xX×&]\s*|(?<=[가-힣])\s*[xX×]\s*(?=[가-힣A-Za-z])"
)


class _Mention(Enum):
    NONE = auto()
    CREDIT = auto()
    MAIN = auto()


def _glossed_name_spans(title: str, include_paren: bool = False) -> list[tuple[int, int]]:
    spans = []
    for match in _HANGUL_GLOSS_AFTER.finditer(title):
        name = _INNER_CREDIT.split(match[1])[-1]
        name = _LEADING_CREDIT.sub("", name)
        end = match.end(1)
        spans.append((end - len(name), end))
    for match in _HANGUL_GLOSS_BEFORE.finditer(title):
        name = _LEADING_CREDIT.sub("", match[1])
        start = match.end(1) - len(name)
        name = _INNER_CREDIT.split(name)[0]
        spans.append((start, start + len(name)))
    if include_paren:
        for match in _HANGUL_GLOSS_BEFORE_PAREN.finditer(title):
            name = _LEADING_CREDIT.sub("", match[1])
            start = match.end(1) - len(name)
            name = _INNER_CREDIT.split(name)[0]
            spans.append((start, start + len(name)))
    return spans


def _top_level_matches(text: str, pattern: re.Pattern, *, exclude_mv_slash: bool = False) -> list[re.Match]:
    quote_spans = [(m.start(1), m.end(1)) for m in _QUOTED_SONG.finditer(text)]
    matches: list[re.Match] = []
    paren_depth = 0
    bracket_depth = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "(":
            paren_depth += 1
            i += 1
        elif ch == ")" and paren_depth > 0:
            paren_depth -= 1
            i += 1
        elif ch == "[":
            bracket_depth += 1
            i += 1
        elif ch == "]" and bracket_depth > 0:
            bracket_depth -= 1
            i += 1
        elif paren_depth == 0 and bracket_depth == 0:
            match = pattern.match(text, i)
            if match and not any(qs <= i < qe for qs, qe in quote_spans):
                if exclude_mv_slash:
                    left = text[:match.start()]
                    right = text[match.end():]
                    if _STANDALONE_M_END_RE.search(left) and _STANDALONE_V_START_RE.match(right):
                        i += 1
                        continue
                matches.append(match)
                i = match.end()
                continue
            i += 1
        else:
            i += 1
    return matches


def _is_format_header(text: str) -> bool:
    remainder = text.strip()
    while True:
        m_brkt = _LEADING_BRACKET_RE.match(remainder)
        if m_brkt:
            remainder = remainder[m_brkt.end():].strip()
            continue
        m_paren = _LEADING_FORMAT_PAREN_RE.match(remainder)
        if m_paren:
            remainder = remainder[m_paren.end():].strip()
            continue
        break
    return not remainder or bool(_FORMAT_HEADER_RE.fullmatch(remainder))


def _rhs_matches_artist(rhs: str, name: str) -> bool:
    slot = _TRAILING_BRACKET_RE.sub("", rhs).strip()
    slot = _RHS_FORMAT_SUFFIX_RE.sub("", slot).strip()
    slot = _RELEASE_SUFFIX_RE.sub("", slot).strip()
    if not slot:
        return False
    norm_name = normalize_text(name)
    name_sk = _space_key(norm_name)
    name_ck = _compact_key(norm_name)
    name_lower = norm_name.lower()
    subunit_prefix = name_lower + "-"
    the_subunit_prefix = name_lower + " the "
    units = _split_top_level_collab(slot) or [slot]
    for unit in units:
        for form in _unit_candidate_forms(unit):
            if _space_key(form) == name_sk or (name_ck and _compact_key(form) == name_ck):
                return True
            form_lower = form.lower()
            if len(form) > len(subunit_prefix) and form_lower.startswith(subunit_prefix):
                return True
            if len(form) > len(the_subunit_prefix) and form_lower.startswith(the_subunit_prefix):
                return True
    return False


def _song_slot_mention(title: str, hit: re.Match, name: str | None = None) -> _Mention:
    for quote in _QUOTED_SONG.finditer(title):
        if quote.start(1) <= hit.start() and hit.end() <= quote.end(1):
            prefix = title[quote.start(1):hit.start()]
            return _Mention.CREDIT if _is_credited(title, prefix, hit) else _Mention.NONE

    seg_start = 0
    seg_end = len(title)
    for sep in _PIPE_CHAR_RE.finditer(title):
        if sep.end() <= hit.start():
            seg_start = sep.end()
        elif sep.start() >= hit.end():
            seg_end = sep.start()
            break
    seg = title[seg_start:seg_end]
    rel_start = hit.start() - seg_start
    rel_end = hit.end() - seg_start

    separator = seg.find(" _ ")
    if separator != -1 and rel_start > separator:
        prefix = seg[separator + 3:rel_start]
        open_group = prefix.count("(") > prefix.count(")")
        if open_group and _is_credited(title, prefix, hit):
            return _Mention.CREDIT
        return _Mention.NONE

    slashes = _top_level_matches(seg, _SPACED_SLASH_RE, exclude_mv_slash=True)
    dashes = _top_level_matches(seg, _SPACED_DASH_RE)
    after_hit = seg[rel_end:]
    has_following_song_delim = bool(" _ " in after_hit or _QUOTED_SONG.search(after_hit))
    if not has_following_song_delim:
        for dash in dashes:
            if dash.start() >= rel_end:
                rhs_end = len(seg)
                for s in slashes:
                    if dash.end() <= s.start() < rhs_end:
                        rhs_end = s.start()
                        break
                if not _is_format_header(seg[dash.end():rhs_end]):
                    has_following_song_delim = True
                break

    for slash in slashes:
        if slash.end() <= rel_start:
            left = seg[:slash.start()]
            if _is_format_header(left) or _QUOTED_SONG.search(left) or has_following_song_delim:
                continue
            prefix = seg[slash.end():rel_start]
            open_group = prefix.count("(") > prefix.count(")") or prefix.count("[") > prefix.count("]")
            if open_group and _is_credited(title, prefix, hit):
                return _Mention.CREDIT
            return _Mention.NONE

    prev_dash = None
    next_dash = None
    for dash in dashes:
        if dash.end() <= rel_start:
            prev_dash = dash
        elif dash.start() >= rel_end:
            next_dash = dash
            break

    if prev_dash is not None:
        rhs_end = next_dash.start() if next_dash is not None else len(seg)
        for slash in slashes:
            if rel_end <= slash.start() < rhs_end:
                rhs_end = slash.start()
                break
        rhs = seg[prev_dash.end():rhs_end]
        if name is not None and _rhs_matches_artist(rhs, name):
            return _Mention.MAIN
        prefix = seg[prev_dash.end():rel_start]
        open_group = prefix.count("(") > prefix.count(")") or prefix.count("[") > prefix.count("]")
        if (open_group and _is_credited(title, prefix, hit)) or _DASH_INLINE_CREDIT_RE.search(prefix):
            return _Mention.CREDIT
        return _Mention.NONE

    return _Mention.MAIN


def _is_credited(title: str, prefix: str, hit: re.Match) -> bool:
    return bool(_SONG_CREDIT.search(prefix)) or _has_open_credit(title, hit.start())


def _has_open_credit(title: str, end: int) -> bool:
    closing_tokens = {"(": ")", "[": "]"}
    groups = []
    for match in _CREDIT_TOKENS.finditer(title, 0, end):
        token = match[0]
        if token in closing_tokens:
            groups.append((closing_tokens[token], False))
        elif groups and token == groups[-1][0]:
            groups.pop()
        elif groups and token not in (")", "]"):
            groups[-1] = (groups[-1][0], True)
    return any(credited for _, credited in groups)


def _is_glossed_name_match(
    name: str, title: str, hit: re.Match, spans: list[tuple[int, int]],
) -> bool:
    covering_names = [
        title[start:end] for start, end in spans if start <= hit.start() and hit.end() <= end
    ]
    if not covering_names:
        return True
    norm_name = normalize_text(name)
    name_lower = norm_name.lower()
    name_key = _NAME_PUNCTUATION.sub("", norm_name).lower()
    subunit_prefix = name_lower + "-"
    the_subunit_prefix = name_lower + " the "
    for unit in covering_names:
        if _NAME_PUNCTUATION.sub("", unit).lower() == name_key:
            return True
        unit_lower = unit.lower()
        if len(unit) > len(subunit_prefix) and unit_lower.startswith(subunit_prefix):
            return True
        if len(unit) > len(the_subunit_prefix) and unit_lower.startswith(the_subunit_prefix):
            return True
    return False


def _classify_artist_mention(
    name: str, title: str, pattern: re.Pattern, *, is_alias: bool = False,
) -> tuple[_Mention, int] | None:
    first_credit = None
    spans = None
    for hit in pattern.finditer(title):
        song_slot = _song_slot_mention(title, hit, name=name)
        if song_slot is _Mention.NONE:
            continue
        if spans is None:
            spans = _glossed_name_spans(title, include_paren=True)
        if not _is_glossed_name_match(name, title, hit, spans):
            continue
        if song_slot is _Mention.MAIN and not _has_open_credit(title, hit.start()):
            return _Mention.MAIN, hit.start()
        if first_credit is None:
            first_credit = _Mention.CREDIT, hit.start()
    return first_credit


def artist_mentioned(name: str, title: str) -> bool:
    return _classify_artist_mention(name, normalize_text(title), artist_pattern(name)) is not None


def _space_key(text: str) -> str:
    cleaned = normalize_text(text).replace("’", "'")
    return _SPACE_KEY_SEP_RE.sub(" ", cleaned).strip().lower()


def _compact_key(text: str) -> str:
    return _NAME_PUNCTUATION.sub("", normalize_text(text)).lower()


def _strip_balanced_parens(text: str) -> tuple[str, list[str]]:
    outer: list[str] = []
    parens: list[str] = []
    current: list[str] = []
    depth = 0
    for ch in text:
        if ch == "(":
            if depth == 0:
                current = []
            else:
                current.append(ch)
            depth += 1
        elif ch == ")" and depth > 0:
            depth -= 1
            if depth == 0:
                inner = "".join(current).strip()
                if inner:
                    parens.append(inner)
            else:
                current.append(ch)
        elif depth == 0:
            outer.append(ch)
        else:
            current.append(ch)
    return _WHITESPACE_RE.sub(" ", "".join(outer)).strip(), parens


def _cut_top_level(text: str, pattern: re.Pattern) -> str:
    for match in pattern.finditer(text):
        pos = match.start()
        if text[:pos].count("(") - text[:pos].count(")") <= 0:
            return text[:pos].strip()
    return text


def _split_top_level_collab(text: str) -> list[str]:
    parts: list[str] = []
    start = 0
    depth = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "(":
            depth += 1
            i += 1
        elif ch == ")" and depth > 0:
            depth -= 1
            i += 1
        elif depth == 0:
            match = _COLLAB_SPLIT_RE.match(text, i)
            if match:
                segment = text[start:i].strip()
                if segment:
                    parts.append(segment)
                start = match.end()
                i = match.end()
                continue
            i += 1
        else:
            i += 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _unit_candidate_forms(unit: str) -> list[str]:
    cleaned = _TRAILING_BRACKET_RE.sub("", unit).strip(" :-")
    if not cleaned:
        return []
    forms: list[str] = []
    seen: set[str] = set()

    def add(value: str) -> None:
        v = _WHITESPACE_RE.sub(" ", value).strip(" :-")
        if v and v not in seen:
            seen.add(v)
            forms.append(v)

    add(cleaned)
    no_release = _RELEASE_SUFFIX_RE.sub("", cleaned).strip()
    add(no_release)
    for base in (cleaned, no_release):
        for gloss_re in (_TRAILING_NATIVE_GLOSS_RE, _LEADING_NATIVE_GLOSS_RE):
            m = gloss_re.match(base)
            if m:
                add(m.group(1))
    outer, parens = _strip_balanced_parens(no_release)
    add(outer)
    for gloss_re in (_TRAILING_NATIVE_GLOSS_RE, _LEADING_NATIVE_GLOSS_RE):
        m_outer = gloss_re.match(outer)
        if m_outer:
            add(m_outer.group(1))
    if not _LATIN_OR_DIGIT_RE.search(outer):
        for inner in parens:
            add(inner)
            inner_outer, _ = _strip_balanced_parens(inner)
            add(inner_outer)
            for base_inner in (inner, inner_outer):
                for gloss_re in (_TRAILING_NATIVE_GLOSS_RE, _LEADING_NATIVE_GLOSS_RE):
                    m_inner = gloss_re.match(base_inner)
                    if m_inner:
                        add(m_inner.group(1))
    return forms


def _split_at_matches(text: str, matches: list[re.Match]) -> list[str]:
    parts: list[str] = []
    start = 0
    for match in matches:
        segment = text[start:match.start()].strip()
        if segment:
            parts.append(segment)
        start = match.end()
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _extract_performer_slots(title: str) -> tuple[list[str], list[str]]:
    text = normalize_text(title).strip()
    text = _TRAILING_HANDLE_RE.sub("", text).strip()
    leading_brackets: list[str] = []
    while True:
        m_brkt = _LEADING_BRACKET_RE.match(text)
        if m_brkt:
            inner = m_brkt.group(1).strip()
            if inner:
                leading_brackets.append(inner)
            text = text[m_brkt.end():].strip()
            continue
        m_paren = _LEADING_FORMAT_PAREN_RE.match(text)
        if m_paren:
            text = text[m_paren.end():].strip()
            continue
        break

    slashes = _top_level_matches(text, _SPACED_SLASH_RE, exclude_mv_slash=True)
    if slashes and _is_format_header(text[:slashes[0].start()]):
        text = text[slashes[0].end():].strip()

    pipe_parts = [p.strip() for p in _PIPE_SPLIT_RE.split(text) if p.strip()]
    first_pipe = pipe_parts[0] if pipe_parts else ""
    primary: list[str] = []
    secondary: list[str] = []
    if first_pipe:
        trimmed_first = first_pipe
        first_dashes = _top_level_matches(trimmed_first, _SPACED_DASH_RE)
        if first_dashes and _is_format_header(trimmed_first[first_dashes[-1].end():]):
            trimmed_first = trimmed_first[:first_dashes[-1].start()].strip()

        delim = _SONG_DELIM_RE.search(trimmed_first)
        lead = trimmed_first[:delim.start()].strip() if delim else trimmed_first
        if lead:
            lead_dashes = _top_level_matches(lead, _SPACED_DASH_RE)
            if lead_dashes:
                primary.append(lead)
                artist_lead = lead[:lead_dashes[0].start()].strip()
                if artist_lead:
                    primary.append(artist_lead)
                    lead_slashes = _top_level_matches(artist_lead, _SPACED_SLASH_RE, exclude_mv_slash=True)
                    if lead_slashes:
                        primary.extend(_split_at_matches(artist_lead, lead_slashes))
            else:
                lead_slashes = _top_level_matches(lead, _SPACED_SLASH_RE, exclude_mv_slash=True)
                if lead_slashes and not delim:
                    before_slash = lead[:lead_slashes[0].start()].strip()
                    if before_slash:
                        primary.append(before_slash)
                else:
                    primary.append(lead)
                    if lead_slashes:
                        primary.extend(_split_at_matches(lead, lead_slashes))
            if ": " in lead:
                after_colon = lead.split(": ", 1)[1].strip()
                if after_colon:
                    secondary.append(after_colon)

    if len(pipe_parts) >= 2:
        for seg in (pipe_parts[1], *(pipe_parts[-1:] if len(pipe_parts) >= 3 else ())):
            secondary.append(seg)
            delim = _SONG_DELIM_RE.search(seg)
            seg_lead = seg[:delim.start()].strip() if delim else seg
            if seg_lead and seg_lead != seg:
                secondary.append(seg_lead)
            if seg_lead:
                seg_dash = _SPACED_DASH_RE.split(seg_lead)
                if len(seg_dash) >= 2 and seg_dash[0].strip():
                    secondary.append(seg_dash[0].strip())
    if first_pipe:
        dash_parts = _SPACED_DASH_RE.split(first_pipe)
        if len(dash_parts) >= 2:
            left_of_last = " - ".join(dash_parts[:-1])
            if _QUOTED_SONG.search(left_of_last):
                secondary.append(dash_parts[-1].strip())
        first_slashes = _top_level_matches(first_pipe, _SPACED_SLASH_RE, exclude_mv_slash=True)
        for slash in first_slashes:
            if _QUOTED_SONG.search(first_pipe[:slash.start()]):
                right = first_pipe[slash.end():].strip()
                if right:
                    secondary.append(right)
    secondary.extend(leading_brackets)
    return primary, secondary


class ArtistPatterns(list):
    """List of (name, pattern) pairs carrying member aliases and explicit match phrases."""

    def __init__(self, items, aliases=(), match_terms=None, performer_only_aliases=()):
        super().__init__(items)
        self.aliases = frozenset(aliases)
        self.match_terms = dict(match_terms or {})
        self.performer_only_aliases = frozenset(performer_only_aliases)


class _ArtistIndex:
    """
    Confirmed-artist (name, regex) pairs plus the two things that make
    matching them affordable at catalogue scale, where the list is one
    entry per Wikidata-confirmed artist in the genre (~630 for kpop):

      - a single combined alternation, used only as a prefilter. A title
        containing no confirmed artist at all - the common case on a
        shared channel's non-genre uploads - is rejected in one pass
        instead of one pass per artist.
      - a per-title memo. The same title is matched repeatedly within a
        sync (catalogue filter, cross-channel lookup, match key, local
        cluster, AI prompt label, new-song anchor) and the answer can't
        change mid-run.

    Main mentions take precedence over credits, and tracked artist names take
    precedence over member aliases. Within each tier the earliest mention wins.
    At the same position, longer names win, then alphabetical order breaks ties.
    """

    def __init__(self, patterns, aliases=None, match_terms=None, performer_only_aliases=None):
        self._patterns = sorted(patterns, key=lambda item: (-len(item[0]), item[0]))
        resolved_aliases = getattr(patterns, "aliases", ()) if aliases is None else aliases
        resolved_performer_only = (
            getattr(patterns, "performer_only_aliases", ())
            if performer_only_aliases is None else performer_only_aliases
        )
        self._performer_only_aliases = frozenset(resolved_performer_only)
        self._aliases = frozenset(resolved_aliases) | self._performer_only_aliases
        resolved_terms = getattr(patterns, "match_terms", None) if match_terms is None else match_terms
        self._match_terms = dict(resolved_terms or {})
        self._any_memo: dict[str, str | None] = {}
        self._performer_memo: dict[str, str | None] = {}
        self._tracked_space: dict[str, str] = {}
        self._tracked_compact: dict[str, str] = {}
        self._alias_space: dict[str, str] = {}
        self._alias_compact: dict[str, str] = {}
        self._build_performer_tables()
        self._regex_patterns = [
            item for item in self._patterns if item[0] not in self._performer_only_aliases
        ]
        self._prefilter = (
            re.compile(
                _ARTIST_PREFIX
                + "(?:"
                + "|".join(_pattern_body(n, p) for n, p in self._regex_patterns)
                + ")"
                + _ARTIST_SUFFIX,
                re.IGNORECASE,
            )
            if self._regex_patterns else None
        )

    def _build_performer_tables(self) -> None:
        tracked_compact_hits: dict[str, set[str]] = {}
        alias_compact_hits: dict[str, set[str]] = {}
        for name, _ in self._patterns:
            is_alias = name in self._aliases
            terms = self._match_terms.get(name) if is_alias else None
            phrases = terms if terms else (name,)
            space_map = self._alias_space if is_alias else self._tracked_space
            compact_hits = alias_compact_hits if is_alias else tracked_compact_hits
            for phrase in phrases:
                sk = _space_key(phrase)
                if sk:
                    space_map.setdefault(sk, name)
                ck = _compact_key(phrase)
                if ck:
                    compact_hits.setdefault(ck, set()).add(name)
        for ck, names in tracked_compact_hits.items():
            if len(names) == 1:
                self._tracked_compact[ck] = next(iter(names))
        for ck, names in alias_compact_hits.items():
            if len(names) == 1:
                self._alias_compact[ck] = next(iter(names))

    @property
    def aliases(self) -> frozenset[str]:
        return self._aliases

    def __bool__(self) -> bool:
        """False for the no-confirmed-artists case, so `if artist_patterns:` still reads naturally."""
        return bool(self._patterns)

    def _match_whole_form(self, form: str) -> tuple[bool, str] | None:
        sk = _space_key(form)
        if sk in self._tracked_space:
            return False, self._tracked_space[sk]
        ck = _compact_key(form)
        if ck in self._tracked_compact:
            return False, self._tracked_compact[ck]
        if "-" in form:
            head, tail = form.split("-", 1)
            head = head.strip()
            if len(head) >= 3 and tail and _SUBUNIT_SUFFIX_RE.match("-" + tail):
                hsk = _space_key(head)
                if hsk in self._tracked_space:
                    return False, self._tracked_space[hsk]
                hck = _compact_key(head)
                if hck in self._tracked_compact:
                    return False, self._tracked_compact[hck]
        if sk in self._alias_space:
            return True, self._alias_space[sk]
        if ck in self._alias_compact:
            return True, self._alias_compact[ck]
        return None

    def _match_collab(self, text: str) -> tuple[bool, str] | None:
        units = _split_top_level_collab(text)
        if len(units) <= 1:
            return None
        best_alias = None
        for unit in units:
            for form in _unit_candidate_forms(unit):
                hit = self._match_whole_form(form)
                if hit is None:
                    continue
                is_alias, name = hit
                if not is_alias:
                    return False, name
                if best_alias is None:
                    best_alias = (True, name)
        return best_alias

    def _match_slot(self, slot: str) -> tuple[bool, str] | None:
        best_alias = None
        for candidate in (
            slot,
            _cut_top_level(slot, _INLINE_FEAT_CUT_RE),
            _cut_top_level(_cut_top_level(slot, _INLINE_FEAT_CUT_RE), _INLINE_OF_CUT_RE),
        ):
            if not candidate:
                continue
            for form in _unit_candidate_forms(candidate):
                hit = self._match_whole_form(form)
                if hit is None:
                    continue
                is_alias, name = hit
                if not is_alias:
                    return False, name
                if best_alias is None:
                    best_alias = (True, name)
        cleaned = _cut_top_level(_cut_top_level(slot, _INLINE_FEAT_CUT_RE), _INLINE_OF_CUT_RE)
        if not cleaned:
            return best_alias
        hit = self._match_collab(cleaned)
        if hit is not None:
            is_alias, name = hit
            if not is_alias:
                return False, name
            if best_alias is None:
                best_alias = (True, name)
        outer, parens = _strip_balanced_parens(cleaned)
        if not _LATIN_OR_DIGIT_RE.search(outer):
            for inner in parens:
                hit = self._match_collab(inner)
                if hit is not None:
                    is_alias, name = hit
                    if not is_alias:
                        return False, name
                    if best_alias is None:
                        best_alias = (True, name)
        return best_alias

    def match(self, title: str) -> str | None:
        """First confirmed artist mentioned in the title (main mentions before credits)."""
        if not self._patterns:
            return None
        title = normalize_text(title)
        try:
            return self._any_memo[title]
        except KeyError:
            pass
        result = None
        best = None
        first_hit = self._prefilter.search(title) if self._prefilter else None
        if first_hit:
            for name, pattern in self._regex_patterns:
                is_alias = name in self._aliases
                classified = _classify_artist_mention(name, title, pattern, is_alias=is_alias)
                if classified is None:
                    continue
                mention, position = classified
                rank = (mention is _Mention.CREDIT, is_alias, position)
                if best is None or rank < best:
                    best = rank
                    result = name
                if mention is _Mention.MAIN and not is_alias and position == first_hit.start():
                    break
        if self._performer_only_aliases and (best is None or best[0]):
            performer = self.match_performer(title)
            if performer in self._performer_only_aliases:
                result = performer
        self._any_memo[title] = result
        return result

    def match_performer(self, title: str) -> str | None:
        """Confirmed main performer when the title's performer slot as a whole names that act."""
        if not self._patterns:
            return None
        title = normalize_text(title)
        try:
            return self._performer_memo[title]
        except KeyError:
            pass
        primary, secondary = _extract_performer_slots(title)
        result = None
        best_alias = None
        for slots in (primary, secondary):
            for slot in slots:
                hit = self._match_slot(slot)
                if hit is None:
                    continue
                is_alias, name = hit
                if not is_alias:
                    result = name
                    break
                if best_alias is None:
                    best_alias = name
            if result is not None or best_alias is not None:
                break
        if result is None:
            result = best_alias
        self._performer_memo[title] = result
        return result


def build_artist_index(patterns, aliases=None) -> _ArtistIndex:
    """
    Wrap (artist_name, regex) pairs for matching. Build one per genre and
    reuse it - compiling the combined prefilter isn't free, and sharing an
    instance also shares its per-title memo across channels.
    """
    if isinstance(patterns, _ArtistIndex) and aliases is None:
        return patterns
    return _ArtistIndex(patterns, aliases=aliases)


def _matched_artist(title: str, artist_patterns) -> str | None:
    """First confirmed artist mentioned in the title."""
    return build_artist_index(artist_patterns).match(title)


def _match_key(title: str, artist_index: _ArtistIndex):
    """
    Matching key for `title`: (matched_artist, normalized_title) when
    `artist_index` is non-empty (shared/multi-artist channels), else just
    normalized_title - so two different confirmed artists' identically
    titled songs can't collide into the same key. None means the title
    had nothing left after normalization (e.g. an all-bracket title).
    """
    title_key = normalize_title(title)
    if not title_key:
        return None
    return (artist_index.match(title), title_key) if artist_index else title_key


def _local_cluster(videos: list[dict], artist_index: _ArtistIndex) -> dict:
    groups: dict = {}
    for v in videos:
        key = _match_key(v["title"], artist_index) or f"__unmatched__{v['video_id']}"
        groups.setdefault(key, []).append(v)
    return groups


_MALFORMED_RESPONSE_ERRORS = (
    ValueError, TypeError, KeyError, AttributeError,
)

# How many times a chunk is asked to classify before giving up and leaving
# it ungrouped. Applies only to a response that arrives but can't be read -
# call_gemini already retries the transport itself, so a None from it is
# a failure that has exhausted its own retries and won't improve here.
#
# Set to 1 because response_format enforces JSON shape at the API: a parse
# failure under structured outputs is rare and almost never fixed by
# re-asking, each re-ask is a full billed request, and failed chunks stay
# unassigned (song_id NULL) for regroup.
_MAX_PARSE_ATTEMPTS = 1


def _row_get(row, key, default=None):
    """Read an optional column from a sqlite3.Row or a plain dict."""
    try:
        return row[key]
    except (IndexError, KeyError):
        return default


# Caps on what reaches the AI prompt, not on what's stored - catalog.py
# persists the uploader's full tag list. A handful of channels tag videos
# with dozens of keywords; capped here so one chunky video doesn't blow up
# a chunk's prompt size, since tags are only ever a supporting hint (see
# _GROUP_PROMPT) and diminishing tags past the first few rarely add signal.
_MAX_TAGS_IN_PROMPT = 8
_MAX_TAG_LEN = 40


def _video_tags_label(v) -> str:
    """
    Comma-joined tags for one video, ready to drop into an AI-tier prompt
    label - "" (meaning: omit the "[tags: ...]" suffix entirely) for a
    video with no tags, a missing tags column, or an unparseable tags
    value. `videos.tags` is stored as a JSON-encoded
    list (see catalog.py); tolerant of it already being a list (a video
    dict built fresh in this sync run, not yet round-tripped through the
    database) so callers don't need to care which shape they have.
    """
    raw = _row_get(v, "tags")
    if not raw:
        return ""
    if isinstance(raw, str):
        try:
            tags = json.loads(raw)
        except json.JSONDecodeError:
            return ""
    else:
        tags = raw
    if not isinstance(tags, list):
        return ""
    trimmed = [str(t)[:_MAX_TAG_LEN] for t in tags[:_MAX_TAGS_IN_PROMPT] if t]
    return ", ".join(trimmed)


def home_channels(home: list[str] | str | None) -> list[str]:
    return [home] if isinstance(home, str) else home or []


def _scoped_candidates(
    chunk, existing_songs, song_anchors, artist_index, artist_home_channels, channel_id,
    video_anchor_channels: dict[str, str] | None = None,
    extra_candidate_channels: list[str] | set[str] | tuple[str, ...] | None = None,
):
    """
    Narrow the candidate list sent with one chunk to songs a title in that
    chunk could actually be.

    The full list is every song on every channel the caller merged in. On
    a shared channel that means one entry per song of every confirmed
    artist appearing anywhere on it - hundreds of artists, thousands of
    songs - repeated in full in each chunk's prompt, even though a title
    by one artist can never be another artist's song. That is the single
    largest input-token cost in a catalogue sync, and it grows as the
    registry fills.

    Scoping is by artist rather than by text similarity on purpose. A
    title and its match may share no words at all - an alternate
    romanization or native-script rendering is exactly the case tier 3
    exists to catch - so dropping candidates that merely look unrelated
    would defeat the tier. Which artist a song belongs to is instead read
    from its anchor channel, which is exact.

    Returns `existing_songs` unchanged whenever scoping can't be done
    safely: no artist patterns (a single-artist channel's list is already
    small), no anchor information, or a chunk whose titles resolve to no
    confirmed artist at all.
    """
    if not artist_index or not song_anchors:
        return existing_songs

    homes_by_channel: dict[str, set[str]] = {}
    if video_anchor_channels and artist_home_channels:
        for chs in artist_home_channels.values():
            group = home_channels(chs)
            for cid in group:
                homes_by_channel.setdefault(cid, set()).update(group)

    homes = set()
    for v in chunk:
        artist = artist_index.match(v["title"])
        home = artist_home_channels.get(artist) if artist else None
        homes.update(home_channels(home))
        vid = _row_get(v, "video_id")
        if video_anchor_channels and vid in video_anchor_channels:
            anchor_cid = video_anchor_channels[vid]
            homes.update(homes_by_channel.get(anchor_cid, (anchor_cid,)))
    if not homes:
        return existing_songs

    # Songs anchored here too: this channel's own back catalogue is
    # relevant to anything uploaded to it, whatever the title says.
    homes.add(channel_id)
    if extra_candidate_channels:
        homes.update(extra_candidate_channels)
    scoped = {
        song_id: title
        for song_id, title in existing_songs.items()
        if song_anchors.get(song_id) in homes
    }
    return scoped


def _parse_group_response(
    text: str, videos: list[dict], existing_songs: dict[int, str],
) -> tuple[list[tuple[int | None, list[dict]]], set[str]]:
    response = json.loads(text)
    raw_groups = response["groups"] if isinstance(response, dict) else response
    raw_rejected = response["rejected"] if isinstance(response, dict) else []
    if not isinstance(raw_groups, list) or not isinstance(raw_rejected, list):
        raise ValueError("Expected lists of groups and rejected uploads")
    rejected = {i for i in raw_rejected if type(i) is int and 1 <= i <= len(videos)}
    seen = rejected.copy()
    groups = []
    for raw in raw_groups:
        members = []
        for i in raw.get("members", []):
            if type(i) is int and 1 <= i <= len(videos) and i not in seen:
                seen.add(i)
                members.append(videos[i - 1])
        if members:
            existing_id = raw.get("existing_id")
            groups.append((existing_id if type(existing_id) is int and existing_id in existing_songs else None,
                           members))
    for i, video in enumerate(videos, start=1):
        if i not in seen:
            groups.append((None, [video]))
    return groups, {videos[i - 1]["video_id"] for i in rejected}


def _ai_group_chunk(
    videos: list[dict], existing_songs: dict[int, str], artist_index: _ArtistIndex,
    label_existing_artists: bool = True,
) -> tuple[list[tuple[int | None, list[dict]]], set[str]] | None:
    """
    Cluster one small chunk via Gemini, matching against `existing_songs`
    ({song_id: canonical_title}) so a stylized/alternate-romanization title
    can link to an already-tracked song instead of spawning a duplicate.
    When `artist_index` is non-empty (shared/multi-artist channels), new
    titles are labeled with their matched confirmed artist so the model
    won't merge two different artists' identically titled songs.

    `label_existing_artists` adds the same tag on candidate songs. After
    `_scoped_candidates` has already narrowed to one artist's catalogue,
    those tags are redundant and only inflate the repeated prompt prefix -
    pass False in that case. New titles still get artist labels whenever
    `artist_index` is non-empty.

    Candidate songs are emitted in song_id order for a stable prompt prefix.

    Returns groups and the rejected video IDs. Returns None on
    transport/parse failure after retries are spent. The caller must leave
    those videos unassigned (song_id NULL) rather than minting singletons.
    """
    def _label(title, tags="", *, with_artist: bool):
        artist = artist_index.match(title) if with_artist and artist_index else None
        label = f"{title} [artist: {artist}]" if artist else title
        return f"{label} [tags: {tags}]" if tags else label

    # Sorted for a stable cacheable prefix across chunks of the same artist.
    existing_list = "\n".join(
        f"{sid}: {_label(title, with_artist=label_existing_artists)}"
        for sid, title in sorted(existing_songs.items())
    ) or "(none tracked yet)"
    entries = "\n".join(
        f"{i + 1}. {_label(v['title'], _video_tags_label(v), with_artist=True)}"
        for i, v in enumerate(videos)
    )
    prompt = _GROUP_PROMPT.format(existing=existing_list, entries=entries, n=len(videos))

    text = None
    for attempt in range(_MAX_PARSE_ATTEMPTS):
        text = call_gemini(
            prompt,
            model=_GROUP_MODEL,
            response_schema=_GROUP_RESPONSE_SCHEMA,
            thinking_level=_GROUP_THINKING_LEVEL,
        )
        if text is None:
            break  # transport failure, already retried inside call_gemini
        try:
            return _parse_group_response(text, videos, existing_songs)
        except _MALFORMED_RESPONSE_ERRORS as e:
            remaining = _MAX_PARSE_ATTEMPTS - attempt - 1
            if remaining:
                print(f"  [song_grouping] Unreadable AI response ({e}) - re-asking "
                      f"({remaining} attempt(s) left).")
            else:
                print(f"  [song_grouping] AI grouping failed ({e}) - leaving "
                      f"{len(videos)} video(s) with song_id NULL for regroup.")
                return None

    print(f"  [song_grouping] AI call failed - leaving {len(videos)} video(s) "
          f"with song_id NULL for regroup.")
    return None


def group_channel_videos(
    conn, channel_id: str, existing_videos: list, new_videos: list[dict],
    artist_patterns=(), artist_home_channels: dict[str, list[str] | str] | None = None,
    use_ai: bool = True, rejected_out: set[str] | None = None,
    primary_channel_id: str | None = None,
    video_anchor_channels: dict[str, str] | None = None,
    extra_candidate_channels: list[str] | set[str] | tuple[str, ...] | None = None,
) -> dict[str, int]:
    """
    Assign each of `new_videos` a song_id, additively - `existing_videos`'
    song_id assignments (each a row with at least video_id/title/song_id)
    are never touched or recomputed, so AI is only ever spent on videos
    that haven't been resolved before. `existing_videos` may span more
    than one channel (see module docstring) - matching doesn't care which
    channel a candidate came from, only its title/artist. `artist_patterns`
    (Wikidata-confirmed artist name -> regex) should only be passed for
    channels known to host more than one artist - see module docstring -
    and folds the matched artist into every tier's matching key/context so
    two different artists' identically titled songs can't collide.
    `artist_home_channels` (artist name -> channel_id) anchors a newly
    created song to that artist's own channel instead of `channel_id` when
    resolvable, so a later upload on yet another channel can still find
    it.

    `use_ai` (default True) runs the Gemini tier for titles free tiers
    could not resolve. When False - regroup's mode - only tiers 1 and 2
    run, then leftover singles are still minted as provisional songs
    (so same-run cross-channel tier-1 matching still works) without any
    Gemini call. The caller is expected to hand those provisionals to the
    CLI agent for merge review. Returns {video_id: song_id} for the
    videos this call assigned.
    """
    if not new_videos:
        return {}

    artist_home_channels = artist_home_channels or {}
    primary_channel_id = primary_channel_id or channel_id
    video_anchor_channels = video_anchor_channels or {}
    # Callers that match artists on more than one channel should build the
    # index once and pass it in (see build_artist_index), so its per-title
    # memo and compiled prefilter are shared rather than rebuilt per call.
    artist_index = build_artist_index(artist_patterns)

    existing_by_key: dict = {}
    for v in existing_videos:
        song_id = v["song_id"]
        if song_id is None:
            continue
        key = _match_key(v["title"], artist_index)
        if key is not None:
            existing_by_key.setdefault(key, song_id)

    video_song_map: dict[str, int] = {}
    unresolved = []
    for v in new_videos:
        key = _match_key(v["title"], artist_index)
        song_id = existing_by_key.get(key) if key is not None else None
        if song_id is not None:
            video_song_map[v["video_id"]] = song_id
        else:
            unresolved.append(v)

    if not unresolved:
        return video_song_map

    local_groups = _local_cluster(unresolved, artist_index)
    confident = [members for members in local_groups.values() if len(members) > 1]
    singles    = [members[0] for members in local_groups.values() if len(members) == 1]

    # Derived from existing_videos rather than a fresh `songs` query, so
    # this automatically covers whatever channels the caller merged in
    # (see module docstring) with no extra query - same shortest-title
    # convention used below when a group becomes a new song.
    existing_songs: dict[int, str] = {}
    song_anchors: dict[int, str] = {}
    for v in existing_videos:
        song_id = v["song_id"]
        if song_id is None:
            continue
        title = v["title"]
        if song_id not in existing_songs or len(title) < len(existing_songs[song_id]):
            existing_songs[song_id] = title
        # Which artist's channel the song belongs to, used to scope each
        # chunk's candidate list (see _scoped_candidates). Absent when a
        # caller supplies rows without it, in which case scoping is
        # skipped rather than guessed at.
        anchor = _row_get(v, "song_channel_id")
        if anchor is not None:
            song_anchors[song_id] = anchor

    ai_available = use_ai and (call_gemini is not gemini_client.call_gemini or gemini_client.is_available())
    cluster_members: dict[str, list[dict]] = {}
    ai_items = list(singles)
    resolved: list[tuple[int | None, list[dict]]] = []
    if confident and existing_songs and ai_available:
        # Send one shortest-title representative per local cluster to tier 3
        # so multi-upload batches still match against existing songs and rejections.
        for members in confident:
            rep = min(members, key=lambda v: len(v["title"]))
            cluster_members[rep["video_id"]] = members
            ai_items.append(rep)
    else:
        resolved = [(None, members) for members in confident]

    # Checked before any chunking work: with no key there is nothing for the
    # AI tier to do, and building prompts only to discard them would cost a
    # pass over every remaining title plus a log line per chunk.
    chunks = chunked(ai_items) if ai_available else []
    if chunks:
        # Print progress even for a single chunk: a network call can retry
        # with growing backoff on a rate limit, and silence looks like a hang.
        print(f"    {len(ai_items)} title(s) need AI grouping ({len(chunks)} chunk(s))...")

    if singles and not chunks:
        if use_ai:
            # Gemini unavailable on a sync path: same outcome as a failed
            # call - leave song_id NULL so regroup (free tiers + CLI agent)
            # can finish without a decouple.
            print(f"    {len(singles)} title(s) left with song_id NULL "
                  f"(AI unavailable; run regroup to finish)")
        else:
            # Free-tiers-only (regroup): still mint singletons so later
            # channels in the same run can tier-1 against them (wikidata-
            # first ordering). Gemini is skipped; the CLI agent merges
            # any false splits afterward.
            print(f"    {len(singles)} title(s) minted as provisional songs "
                  f"(free tiers only; CLI agent will review)")
            resolved.extend((None, [v]) for v in singles)

    now = datetime.now().isoformat()

    def assign(groups):
        for song_id, members in groups:
            if song_id is None:
                override_anchor = next(
                    (video_anchor_channels[m["video_id"]] for m in members if m["video_id"] in video_anchor_channels),
                    None,
                )
                if override_anchor is not None:
                    anchor = override_anchor
                else:
                    artist = artist_index.match_performer(members[0]["title"])
                    homes = home_channels(artist_home_channels.get(artist))
                    anchor = homes[0] if homes else primary_channel_id
                title = normalize_text(min(members, key=lambda v: len(v["title"]))["title"])
                song_id = conn.execute(
                    "INSERT INTO songs (channel_id, canonical_title, grouped_at) VALUES (?, ?, ?)",
                    (anchor, title, now),
                ).lastrowid
                existing_songs[song_id] = title
                song_anchors[song_id] = anchor
            for video in members:
                video_song_map[video["video_id"]] = song_id

    assign(resolved)
    pending = deque(chunks)
    processed = 0
    while pending:
        chunk = pending.popleft()
        processed += 1
        candidates = _scoped_candidates(
            chunk, existing_songs, song_anchors, artist_index, artist_home_channels, channel_id,
            video_anchor_channels=video_anchor_channels,
            extra_candidate_channels=extra_candidate_channels,
        )
        anchors = {song_anchors[sid] for sid in candidates if sid in song_anchors}
        try:
            result = _ai_group_chunk(chunk, candidates, artist_index, label_existing_artists=len(anchors) != 1)
        except ResponseCutOff:
            if len(chunk) > MIN_SPLIT_SIZE:
                middle = len(chunk) // 2
                print(f"  [song_grouping] Gemini response cut off - splitting {len(chunk)} videos.")
                pending.appendleft(chunk[middle:])
                pending.appendleft(chunk[:middle])
            else:
                print(f"  [song_grouping] Gemini response cut off - leaving {len(chunk)} "
                      "video(s) with song_id NULL for regroup.")
            result = None
        if result is not None:
            groups, rejected = result
            expanded_groups = [
                (
                    song_id,
                    [item for video in members for item in cluster_members.get(video["video_id"], [video])],
                )
                for song_id, members in groups
            ]
            assign(expanded_groups)
            if rejected_out is not None:
                for vid in rejected:
                    expanded = cluster_members.get(vid)
                    if expanded:
                        rejected_out.update(member["video_id"] for member in expanded)
                    else:
                        rejected_out.add(vid)
        if processed % 5 == 0:
            print(f"      ...chunk {processed}/{processed + len(pending)}")

    return video_song_map
