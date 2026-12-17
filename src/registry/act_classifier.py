"""
Credited-performer song and act classifier for category and act charts.

Resolves credited performers using the confirmed-artist and alias rules from
catalog._confirmed_artists and song_grouping._ArtistIndex, anchoring to the
channel's act before global lookup and falling back to channel act_type only
when the title carries no conflicting performer slot. Offline and read-only.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass

from registry import catalog, discovery, song_grouping
from shared.text_norm import normalize_text
from shared.title_cleaner import _KNOWN_GROUP_KOREAN_NAMES

CATEGORY_ORDER = ("girl_group", "boy_group", "female", "male", "female_solo", "male_solo")
GENERATION_RANGES: dict[str, tuple[int, int | None]] = {
    "1st_gen": (1990, 2002),
    "2nd_gen": (2003, 2011),
    "3rd_gen": (2012, 2017),
    "4th_gen": (2018, 2022),
    "5th_gen": (2023, None),
}
GENERATION_ORDER = tuple(GENERATION_RANGES)
COLLAB_ATTRIBUTION_CO_BILLED = "co_billed"
COLLAB_ATTRIBUTION_ALL = "all"
COLLAB_ATTRIBUTION_PRIMARY = "primary_only"
VALID_COLLAB_ATTRIBUTION = frozenset({
    COLLAB_ATTRIBUTION_CO_BILLED,
    COLLAB_ATTRIBUTION_ALL,
    COLLAB_ATTRIBUTION_PRIMARY,
})

_FEMALE_ACT_TYPES = frozenset({"girl_group", "female_solo", "coed_group"})
_MALE_ACT_TYPES = frozenset({"boy_group", "male_solo", "coed_group"})
_GROUP_ACT_TYPES = frozenset({"girl_group", "boy_group", "coed_group"})
_SOLO_ACT_TYPES = frozenset({"female_solo", "male_solo"})

_WHOLE_TITLE_QUOTES_RE = re.compile(r'^["“]([^"“”]+)["”]$')
_LEADING_WIDE_BRACKET_RE = re.compile(r"^【[^】]*】\s*")
_ANGLE_TAG_RE = re.compile(r"\s*[<《「『][^>》」』]*[>》」』]\s*")
_STRONG_SONG_DELIM_RE = re.compile(r"\s+_|_\s+|(?<=[)가-힣])_(?=\S)|[♬♪「『]|(?<![A-Za-z0-9])['‘’\"“”]")
_PAREN_DASH_RE = re.compile(r"(?<=\))[-–]\s+")
_UNSPACED_UNDERSCORE_RE = re.compile(r"(?<=\w)_(?=\S)")
_PURE_NATIVE_TAIL_RE = re.compile(r"^[가-힣一-龥ぁ-んァ-ン\s]+$")
_LATIN_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_LEADING_SLOT_NOISE_RE = re.compile(
    r"^(?:official\s+|(?:official\s+)?(?:m\s*/\s*v|mv|live(?:\s+clip)?)\s+[Il]\s+)",
    re.IGNORECASE,
)
_SLOT_NOISE_TAIL_RE = re.compile(
    r"\s+(?:pre-?release|world\s+tour|arena\s+tour|japan\s+(?:tour|1st|2nd|3rd|\d+th|single|mini|album|debut)|"
    r"dome\s+tour|concert|digital\s+single|special\s+single|mini\s+album|full\s+album|"
    r"repackage\s+album|debut\s+single|(?:the\s+)?(?:first|second|third)\s+(?:album|mini|single)|"
    r"(?:go\s+)?live\s+on\s+stage|20\d{2}\s+|1st|2nd|3rd|\d+th)\b.*$",
    re.IGNORECASE,
)
_INLINE_OF_FROM_CUT_RE = re.compile(r"(?<!\w)(?:of|from)(?!\w)\s*(.*)$", re.IGNORECASE)
_PAREN_FEAT_RE = re.compile(
    r"^(?:prod\.?\s*(?:by\s+)?(?:&|and)\s*)?(?:feat\.\s*|ft\.\s*|(?:feat|ft|featuring)\s+)(.+)$",
    re.IGNORECASE,
)
_PAREN_WITH_RE = re.compile(r"^(?:(?:duet\s+)?with\s+|w/\s*)(.+)$", re.IGNORECASE)
_INLINE_FEAT_START_RE = re.compile(r"(?<!\w)(?:feat\.\s*|ft\.\s*|(?:feat|ft|featuring)\s+)", re.IGNORECASE)
_INLINE_FEAT_TRAILING_RE = re.compile(
    r"(?:\s+[-–]\s+.*|\s+(?:official\s+)?(?:music\s+video|m\s*/\s*v|mv|lyric(?:s)?\s+video|"
    r"performance\s+video|dance\s+practice|visualizer|audio|video|live|stage\s+cam)\b.*)$",
    re.IGNORECASE,
)
_NON_PARTNER_CREDIT_SUFFIX_RE = re.compile(
    r"(?:\bver(?:sion)?\.?|\bremix|\bmix|\bedit|\bcam|\bfocus|\blyrics?|\bsub(?:s|titles?)?|\bcaptions?)\s*$",
    re.IGNORECASE,
)
_STUDIO_TITLE_RE = re.compile(
    r"\b(?:official\s+(?:m\s*/\s*v|mv|music\s+video|video|audio|lyric(?:s)?\s+video)|"
    r"m\s*/\s*v|mv|music\s+video|lyric(?:s)?\s+video|visualizer)\b",
    re.IGNORECASE,
)
_ALTERNATE_TITLE_RE = re.compile(
    r"\b(?:stage\s+cam|fancam|dance\s+practice|choreography|live\s+(?:from|at|in|on|clip|stage)|"
    r"remix|sped[\s-]?up|slowed|acoustic|instrumental|inst\.?|karaoke|solo\s+ver(?:sion)?\.?)\b",
    re.IGNORECASE,
)
_FORMAT_PAREN_RE = re.compile(
    r"^(?:official\b|m\s*/\s*v$|mv$|music\s+video$|lyric|audio|visualizer|"
    r"live\b|ver(?:sion)?\.?$|.*\b(?:ver(?:sion)?\.?|remix|mix|video|audio|cam|edit)$)",
    re.IGNORECASE,
)
_EXTRA_PARTNER_SEP_RE = re.compile(r"\s+(?:\+|and|vs\.?)\s+|(?<=\))\s*\+\s*", re.IGNORECASE)
_TIGHT_AMP_RE = re.compile(r"(?<=\w)&(?=\w)")
_NAMED_SOLO_PAREN_RE = re.compile(r"^(.+?)\s+solo$", re.IGNORECASE)
_BARE_SOLO_RE = re.compile(r"(?<!\S)(?:solo|솔로)(?!\S)", re.IGNORECASE)
_MEMBER_DUET_JOINER_RE = re.compile(r"^(?:x|×|&|with)$", re.IGNORECASE)
_SEGMENT_SEP_RE = re.compile(r"\s+[-–_]\s+")
_QUOTE_CHARS = "'‘’\"“”「『"
_NON_MEMBER_SOLO_WORDS = frozenset({
    "solo", "member", "piano", "guitar", "drum", "bass", "dance", "vocal",
    "band", "acoustic", "live", "inst", "instrumental", "stage", "full",
    "short", "clean", "explicit", "original",
})
_IGNORED_PARTNERS = frozenset({
    "you", "me", "us", "or without you", "stay", "lyrics", "eng sub",
    "love", "pubg mobile", "tayo", "1million",
})
_NATIVE_SCRIPT_RE = re.compile(r"[가-힣一-龥ぁ-んァ-ン]")
_HANGUL_ONLY_RE = re.compile(r"^[가-힣\s]+$")
_NATIVE_THEN_LATIN_RE = re.compile(r"^([가-힣一-龥ぁ-んァ-ン][가-힣一-龥ぁ-んァ-ン\s]*?)[\s•·]*([A-Za-z0-9][^가-힣一-龥ぁ-んァ-ン]*)$")
_LATIN_THEN_NATIVE_RE = re.compile(r"^([A-Za-z0-9][^가-힣一-龥ぁ-んァ-ン]*?)[\s•·]*([가-힣一-龥ぁ-んァ-ン][가-힣一-龥ぁ-んァ-ン\s]*)$")

_ResolvedAct = tuple[str, str, bool]


@dataclass(frozen=True)
class CreditedAct:
    """One credited performer on a song and its resolved act_type."""

    name: str
    act_type: str | None
    role: str = "primary"
    tracked: bool = False
    debut_year: int | None = None
    parent: CreditedAct | None = None
    external: bool = False

    @property
    def generation(self) -> str | None:
        return generation_for_debut_year(self.debut_year)


@dataclass(frozen=True)
class SongClassification:
    """Classification output for a song."""

    acts: tuple[CreditedAct, ...]
    categories: frozenset[str]
    source: str
    unresolved_acts: tuple[str, ...] = ()

    @property
    def generations(self) -> frozenset[str]:
        return generations_for_acts(self.acts)


def generation_for_debut_year(debut_year: int | None) -> str | None:
    """Map an integer debut year to its K-pop generation bucket, or None if unknown."""
    if debut_year is None or isinstance(debut_year, bool) or not isinstance(debut_year, int):
        return None
    for gen, (start, end) in GENERATION_RANGES.items():
        if debut_year >= start and (end is None or debut_year <= end):
            return gen
    return None


def validate_generation(generation: str | None) -> str | None:
    """Validate a generation name against GENERATION_RANGES, allowing None."""
    if generation is None:
        return None
    if not isinstance(generation, str) or generation not in GENERATION_RANGES:
        allowed = ", ".join(GENERATION_ORDER)
        raise ValueError(f"Invalid generation {generation!r}; expected one of: {allowed}")
    return generation


def generations_for_acts(acts: Sequence[CreditedAct]) -> frozenset[str]:
    """Return the shared generation of a song's primary acts; mixed or unknown primaries return empty."""
    primary = [act for act in acts if act.role == "primary"]
    if not primary:
        return frozenset()
    gens = {act.generation for act in primary}
    if None in gens or len(gens) != 1:
        return frozenset()
    return frozenset(gens)


def validate_collab_attribution(mode: str) -> str:
    """Validate collab attribution mode for credited_acts()."""
    if not isinstance(mode, str) or mode not in VALID_COLLAB_ATTRIBUTION:
        allowed = ", ".join(sorted(VALID_COLLAB_ATTRIBUTION))
        raise ValueError(f"Invalid collab_attribution {mode!r}; expected one of: {allowed}")
    return mode


def categories_for_acts(acts: Sequence[CreditedAct]) -> frozenset[str]:
    """
    Compute matching chart categories from a song's credited acts.
    Every act counts toward female and male. Group and solo categories look only at the
    primary acts, so a featured guest (feat.) never removes the lead's category. A solo
    song has exactly one primary act. An external act never grants a group or solo
    category; as a co-lead it still counts like any other.
    """
    primary = [act for act in acts if act.role == "primary"]
    if not primary:
        return frozenset()
    resolved_types = {act.act_type for act in acts if act.act_type is not None}
    if not resolved_types:
        return frozenset()

    categories: set[str] = set()
    if resolved_types & _FEMALE_ACT_TYPES:
        categories.add("female")
    if resolved_types & _MALE_ACT_TYPES:
        categories.add("male")
    primary_types = {act.act_type for act in primary}
    lead_types = {act.act_type for act in primary if not act.external}
    if None not in primary_types:
        if "girl_group" in lead_types and primary_types <= {"girl_group", "female_solo"}:
            categories.add("girl_group")
        elif "boy_group" in lead_types and primary_types <= {"boy_group", "male_solo"}:
            categories.add("boy_group")
        elif len(primary) == 1 and lead_types & _SOLO_ACT_TYPES:
            categories.add(primary[0].act_type)
    return frozenset(categories)


def credited_acts(
    classification: SongClassification,
    *,
    collab_attribution: str = COLLAB_ATTRIBUTION_CO_BILLED,
) -> list[CreditedAct]:
    """Return credited acts for a classified song under the chosen collab attribution."""
    mode = validate_collab_attribution(collab_attribution)
    if mode == COLLAB_ATTRIBUTION_ALL:
        return list(classification.acts)
    primary = [act for act in classification.acts if act.role == "primary"]
    if mode == COLLAB_ATTRIBUTION_CO_BILLED:
        return primary
    return primary[:1] if primary else list(classification.acts[:1])


def chart_acts(
    classification: SongClassification,
    category: str | None = None,
    generation: str | None = None,
    *,
    fold_units: bool = False,
) -> list[CreditedAct]:
    """
    Co-billed acts a song credits toward a category/generation act tally; untyped acts get none.
    With fold_units, a sub-unit counts as its parent group, once per song.
    """
    acts = credited_acts(classification)
    if fold_units:
        by_key: dict[str, CreditedAct] = {}
        for act in acts:
            folded = act.parent or act
            by_key.setdefault(song_grouping._compact_key(folded.name) or folded.name.casefold(), folded)
        acts = list(by_key.values())
    return [
        act for act in acts
        if (cats := categories_for_acts([act]))
        and (category is None or category in cats)
        and (generation is None or act.generation == generation)
    ]


def _unwrap_whole_title_quotes(title: str) -> str:
    stripped = normalize_text(title).strip()
    m = _WHOLE_TITLE_QUOTES_RE.match(stripped)
    return m.group(1).strip() if m else stripped


def _strip_leading_tags(text: str) -> str:
    while m := (
        song_grouping._LEADING_BRACKET_RE.match(text)
        or _LEADING_WIDE_BRACKET_RE.match(text)
        or song_grouping._LEADING_FORMAT_PAREN_RE.match(text)
    ):
        text = text[m.end():].strip()
    return text


def _iter_balanced_groups(text: str) -> list[tuple[int, int, str]]:
    """Return top-level balanced (...) and [...] spans as (start, end, inner)."""
    pairs = {"(": ")", "[": "]"}
    groups: list[tuple[int, int, str]] = []
    stack: list[tuple[str, int]] = []
    for i, ch in enumerate(text):
        if ch in pairs:
            stack.append((pairs[ch], i))
        elif stack and ch == stack[-1][0]:
            _, start = stack.pop()
            if not stack and (inner := text[start + 1:i].strip()):
                groups.append((start, i + 1, inner))
    return groups


def _strip_balanced_groups(text: str) -> tuple[str, list[str]]:
    """Strip top-level balanced (...) and [...] spans, returning (outer, inner_list)."""
    spans = _iter_balanced_groups(text)
    if not spans:
        return song_grouping._WHITESPACE_RE.sub(" ", text).strip(), []
    outer_parts: list[str] = []
    pos = 0
    for start, end, _ in spans:
        outer_parts.append(text[pos:start])
        pos = end
    outer_parts.append(text[pos:])
    outer = song_grouping._WHITESPACE_RE.sub(" ", " ".join(outer_parts)).strip()
    return outer, [inner for _, _, inner in spans]


def _split_partners(text: str) -> list[str]:
    parts: list[str] = []
    for piece in song_grouping._split_top_level_collab(text):
        extra = song_grouping._top_level_matches(piece, _EXTRA_PARTNER_SEP_RE)
        parts.extend(song_grouping._split_at_matches(piece, extra) if extra else ([piece] if piece else []))
    return parts


def _is_ignored_partner(raw: str) -> bool:
    cleaned = raw.strip(" -–:.,'\"‘’“”")
    return (
        not cleaned or cleaned.startswith("#")
        or bool(_NON_PARTNER_CREDIT_SUFFIX_RE.search(cleaned))
        or cleaned.lower() in _IGNORED_PARTNERS
    )


def _extract_credit_chunks(title: str) -> list[tuple[str, str]]:
    """Extract raw (partner_chunk, role) pairs from bracketed feat./with and inline feat. credits."""
    text = _unwrap_whole_title_quotes(title)
    chunks: list[tuple[str, str]] = []
    groups = _iter_balanced_groups(text)
    for _, _, inner in groups:
        sub_cands = [inner] + ([s for _, _, s in _iter_balanced_groups(inner)] if "(" in inner or "[" in inner else [])
        for cand in sub_cands:
            role = None
            if m := _PAREN_FEAT_RE.match(cand):
                role = "collaborator"
            elif m := _PAREN_WITH_RE.match(cand):
                role = "primary"
            if m and role:
                body = m.group(1).strip()
                if body and not _is_ignored_partner(body):
                    chunks.append((body, role))
                if cand is inner:
                    break

    covered = [False] * len(text)
    for start, end, _ in groups:
        covered[start:end] = [True] * (end - start)
    for match in _INLINE_FEAT_START_RE.finditer(text):
        if covered[match.start()]:
            continue
        pos, end, depth = match.end(), len(text), 0
        for i in range(pos, len(text)):
            ch = text[i]
            if ch in "([":
                if depth == 0:
                    close_idx = text.find(")" if ch == "(" else "]", i + 1)
                    if close_idx != -1 and not (close_idx + 1 < len(text) and text[close_idx + 1].isalnum()):
                        if _FORMAT_PAREN_RE.match(text[i + 1:close_idx].strip()):
                            end = i
                            break
                depth += 1
            elif ch in ")]" and depth > 0:
                depth -= 1
            elif depth == 0 and ch in "|｜ㅣ'‘’\"“”「『":
                end = i
                break
        raw_chunk = _INLINE_FEAT_TRAILING_RE.sub("", text[pos:end]).strip(" -–:.,")
        if raw_chunk and not _is_ignored_partner(raw_chunk):
            chunks.append((raw_chunk, "collaborator"))
    return chunks


def _has_video_marker(title: str) -> bool:
    return bool(
        song_grouping._LEADING_BRACKET_RE.match(title)
        or _LEADING_WIDE_BRACKET_RE.match(title)
        or _STUDIO_TITLE_RE.search(title)
        or _ALTERNATE_TITLE_RE.search(title)
    )


def _extract_named_solo_tag(title: str) -> str | None:
    """Extract '<Member>' from a parenthetical '(<Member> Solo)' tag, or None."""
    for _, _, inner in _iter_balanced_groups(_unwrap_whole_title_quotes(title)):
        for cand in [inner] + ([s for _, _, s in _iter_balanced_groups(inner)] if "(" in inner else []):
            if m := _NAMED_SOLO_PAREN_RE.match(cand.strip()):
                member = m.group(1).strip(" -–:.,")
                if member and member.lower() not in _NON_MEMBER_SOLO_WORDS:
                    return member
    return None


def _extract_bare_solo_name(title: str) -> str | None:
    """Extract the name before a bare 'solo' / '솔로' word outside brackets, as in '경리 솔로 어젯밤', or None."""
    text = _unwrap_whole_title_quotes(title)
    groups = _iter_balanced_groups(text)
    for m in _BARE_SOLO_RE.finditer(text):
        if any(start <= m.start() < end for start, end, _ in groups):
            continue
        if (after := text[m.end():].split(None, 1)) and after[0].lower().startswith("ver"):
            continue
        before = text[:m.start()].split()
        member = before[-1].strip(" -–:.,") if before else ""
        if member and member[0] not in _QUOTE_CHARS and member[-1] not in _QUOTE_CHARS and member.lower() not in _NON_MEMBER_SOLO_WORDS:
            return member
    return None


def _extract_explicit_performer_slot(title: str) -> str | None:
    """Return the leading performer slot only when the title separates performer from song."""
    text = _strip_leading_tags(song_grouping._TRAILING_HANDLE_RE.sub("", _unwrap_whole_title_quotes(title)).strip())
    slashes = song_grouping._top_level_matches(text, song_grouping._SPACED_SLASH_RE, exclude_mv_slash=True)
    if slashes and song_grouping._is_format_header(text[:slashes[0].start()]):
        text = text[slashes[0].end():].strip()
    pipe_parts = [p.strip() for p in song_grouping._PIPE_SPLIT_RE.split(text) if p.strip()]
    if not pipe_parts:
        return None
    first = pipe_parts[0]
    if len(pipe_parts) >= 2 and (
        song_grouping._is_format_header(first) or song_grouping._PIPE_UPLOAD_LABEL_RE.match(first)
    ):
        first = pipe_parts[1]
    first_dashes = song_grouping._top_level_matches(first, song_grouping._SPACED_DASH_RE)
    if first_dashes and song_grouping._is_format_header(first[first_dashes[-1].end():]):
        first = first[:first_dashes[-1].start()].strip()

    # Prefer top-level strong song delimiters over an unspaced ASCII underscore like 'fromis_9'.
    strong_delims = song_grouping._top_level_matches(first, _STRONG_SONG_DELIM_RE)
    dashes = song_grouping._top_level_matches(first, song_grouping._SPACED_DASH_RE)
    paren_dashes = song_grouping._top_level_matches(first, _PAREN_DASH_RE)
    strong_pos = [
        matches[0].start()
        for matches in (strong_delims, dashes, paren_dashes)
        if matches
    ]
    if strong_pos:
        cut_pos = min(strong_pos)
        return (first[:cut_pos].strip(" -–:") or None) if cut_pos > 0 else None
    if unspaced := song_grouping._top_level_matches(first, _UNSPACED_UNDERSCORE_RE):
        cut_pos = unspaced[0].start()
        return (first[:cut_pos].strip(" -–:") or None) if cut_pos > 0 else None
    return None


def _has_unbalanced_brackets(text: str) -> bool:
    pairs = {"(": ")", "[": "]"}
    stack: list[str] = []
    for ch in text:
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in (")", "]"):
            if not stack or stack[-1] != ch:
                return True
            stack.pop()
    return bool(stack)


def _rank_titles(canonical_title: str, video_titles: Sequence[str]) -> list[str]:
    """Order candidate titles so original studio/MV releases precede stage cams and remixes."""
    seen: set[str] = set()
    ordered: list[tuple[str, int, bool]] = []
    for idx, title in enumerate(video_titles):
        if title and title not in seen:
            seen.add(title)
            ordered.append((title, idx, False))
    if canonical_title and canonical_title not in seen:
        ordered.append((canonical_title, len(ordered), True))

    def _key(item: tuple[str, int, bool]) -> tuple[int, int]:
        title, idx, is_canonical = item
        is_studio, is_alt = bool(_STUDIO_TITLE_RE.search(title)), bool(_ALTERNATE_TITLE_RE.search(title))
        return ((0 if is_studio else 1 if is_canonical else 2) if not is_alt else (3 if is_studio else 4), idx)

    return [title for title, _, _ in sorted(ordered, key=_key)]


def _clean_slot_noise(slot: str) -> list[str]:
    base_slot = _strip_leading_tags(slot) or slot
    variants = [base_slot]
    no_leading = _LEADING_SLOT_NOISE_RE.sub("", base_slot).strip(" -–:")
    if no_leading and no_leading not in variants:
        variants.append(no_leading)
    for base in list(variants):
        no_angle = _ANGLE_TAG_RE.sub(" ", base).strip(" -–:")
        if no_angle and no_angle not in variants:
            variants.append(no_angle)
    for base in list(variants):
        trimmed = _SLOT_NOISE_TAIL_RE.sub("", base).strip(" -–:")
        if trimmed and trimmed not in variants:
            variants.append(trimmed)
    return variants


def _split_non_ignored_partners(text: str) -> list[str]:
    base = song_grouping._cut_top_level(text, song_grouping._INLINE_FEAT_CUT_RE).strip()
    if not base:
        return []
    parts = _split_partners(base)
    if len(parts) < 2 and (tight := song_grouping._top_level_matches(base, _TIGHT_AMP_RE)):
        parts = song_grouping._split_at_matches(base, tight)
    return [p for p in parts if not _is_ignored_partner(p)]


def _channels_act_type_expr(conn: sqlite3.Connection, alias: str = "") -> str:
    cols = {row[1] for row in conn.execute("PRAGMA table_info(channels)")}
    return f"{alias}act_type" if "act_type" in cols else "NULL"


class _NameTable:
    """Space-key and unambiguous compact-key lookup table with optional performer_only keys."""

    def __init__(self) -> None:
        self.space: dict[str, _ResolvedAct] = {}
        self.compact: dict[str, _ResolvedAct] = {}
        self._hits: dict[str, set[_ResolvedAct]] = {}
        self.perf_keys: set[str] = set()

    def add(self, phrase: str, entry: _ResolvedAct, *, overwrite: bool = False, performer_only: bool = False) -> None:
        norm = normalize_text(phrase).strip()
        if not norm:
            return
        sk, ck = song_grouping._space_key(norm), song_grouping._compact_key(norm)
        if sk and (overwrite or sk not in self.space):
            self.space[sk] = entry
        if ck:
            self._hits[ck] = {entry} if overwrite else (self._hits.get(ck, set()) | {entry})
        if performer_only:
            self.perf_keys.update(k for k in (sk, ck) if k)

    def remove(self, phrase: str) -> None:
        norm = normalize_text(phrase).strip()
        if norm:
            self.space.pop(song_grouping._space_key(norm), None)
            self._hits.pop(song_grouping._compact_key(norm), None)

    def finalize(self) -> None:
        self.compact = {ck: next(iter(vals)) for ck, vals in self._hits.items() if len(vals) == 1}

    def get(self, sk: str, ck: str, *, allow_performer_only: bool = True) -> _ResolvedAct | None:
        if sk in self.space and (allow_performer_only or sk not in self.perf_keys):
            return self.space[sk]
        if ck in self.compact and (allow_performer_only or ck not in self.perf_keys):
            return self.compact[ck]
        return None


class ActClassifier:
    """Resolve credited acts and chart categories for songs in one genre."""

    def __init__(
        self,
        *,
        channels: Sequence[dict],
        act_overrides: dict[str, str],
        channel_overrides: dict[str, str],
        aliases: Sequence[tuple],
        classifier_aliases: Sequence[tuple] = (),
        manual_videos: Sequence[dict] = (),
        debut_year_overrides: dict[str, int] | None = None,
        parent_acts: dict[str, str] | None = None,
        external_acts: Collection[str] = (),
    ):
        self._channel_by_id: dict[str, tuple[str, str | None, bool, bool]] = {}
        self._canonical_rename: dict[str, str] = {}
        self._debut_year_by_name: dict[str, int] = {}
        self._tracked, self._aliases, self._perf = _NameTable(), _NameTable(), _NameTable()
        self._anchors: dict[str, _NameTable] = {}
        self._anchor_alias_names: dict[str, set[str]] = {}
        self._group_korean_compact: dict[str, set[str]] = {}
        self._manual_by_video_id: dict[str, dict] = {e["video_id"]: e for e in manual_videos if e.get("video_id")}

        # 0. Build canonical spelling renames from classifier-only spelling maps.
        for raw_entry in classifier_aliases:
            raw_canon, raw_anchor, raw_terms = raw_entry[:3]
            performer_only = bool(raw_entry[3]) if len(raw_entry) > 3 else False
            alias_act_type = raw_entry[4] if len(raw_entry) > 4 else None
            canon = normalize_text(raw_canon).strip()
            if canon and raw_anchor is None and alias_act_type is None and not performer_only:
                for raw_term in raw_terms:
                    term = normalize_text(raw_term).strip()
                    if term:
                        self._canonical_rename.setdefault(term.lower(), canon)

        act_overrides_lower = {normalize_text(k).strip().lower(): v for k, v in act_overrides.items()}
        canonical_by_lower: dict[str, _ResolvedAct] = {}

        # 1. Tracked non-shared channels, unified under canonical spelling renames.
        for ch in channels:
            cid, raw_name = ch["channel_id"], normalize_text(ch["display_name"]).strip()
            name = self._canonical_rename.get(raw_name.lower(), raw_name)
            is_shared = bool(ch.get("is_shared"))
            is_tracked = not is_shared and (ch.get("source") or "") in ("wikidata", "manual")
            eff_type = channel_overrides.get(cid)
            if eff_type is None and not is_shared:
                eff_type = (
                    act_overrides_lower.get(name.lower())
                    or act_overrides_lower.get(raw_name.lower())
                    or ch.get("act_type")
                )
            self._channel_by_id[cid] = (name, eff_type, is_shared, is_tracked)
            if is_tracked and name and eff_type:
                entry: _ResolvedAct = (name, eff_type, True)
                canonical_by_lower.setdefault(name.lower(), entry)
                canonical_by_lower.setdefault(raw_name.lower(), entry)
                for reg_name in (name, raw_name):
                    if len(reg_name) >= catalog._MIN_ARTIST_NAME_LENGTH:
                        self._tracked.add(reg_name, entry)

        # 2. Curated acts from <genre>_act_types.yaml (untracked unless matching a tracked channel).
        for raw_name, act_type in act_overrides.items():
            raw_clean = normalize_text(raw_name).strip()
            if not raw_clean:
                continue
            clean = self._canonical_rename.get(raw_clean.lower(), raw_clean)
            existing = canonical_by_lower.get(clean.lower()) or canonical_by_lower.get(raw_clean.lower())
            entry = (existing[0], act_type, existing[2]) if existing else (clean, act_type, False)
            canonical_by_lower[clean.lower()] = entry
            canonical_by_lower[raw_clean.lower()] = entry
            target_tbl = self._tracked if entry[2] else self._aliases
            for reg_name in (clean, raw_clean):
                if len(reg_name) >= catalog._MIN_ARTIST_NAME_LENGTH:
                    target_tbl.add(reg_name, entry, overwrite=bool(existing))

        hangul_owner: dict[str, _ResolvedAct] = {}

        def _register_alias(
            alias_name: str,
            target_key: str,
            raw_terms: Sequence[str],
            *,
            performer_only: bool,
            alias_act_type: str | None,
        ) -> None:
            canon_target = self._canonical_rename.get(target_key, target_key).lower()
            target_info = canonical_by_lower.get(canon_target) or canonical_by_lower.get(target_key)
            if not alias_name or (alias_act_type is None and target_info is None):
                return
            entry = (
                (alias_name, alias_act_type, target_info[2] if target_info else False)
                if alias_act_type
                else target_info
            )
            anchor_key = target_info[0].lower() if target_info else canon_target
            self._anchor_alias_names.setdefault(anchor_key, set()).add(entry[0].lower())
            phrases = tuple(normalize_text(t).strip() for t in raw_terms if normalize_text(t).strip()) or (alias_name,)

            anchor_tbl = self._anchors.setdefault(anchor_key, _NameTable())
            for phrase in (alias_name, *phrases):
                anchor_tbl.add(phrase, entry, overwrite=True, performer_only=performer_only)
            global_tbl = self._perf if performer_only else self._aliases
            for phrase in phrases:
                if len(phrase) < catalog._MIN_ARTIST_NAME_LENGTH and not performer_only:
                    continue
                global_tbl.add(phrase, entry, overwrite=True, performer_only=performer_only)
                if performer_only:
                    self._aliases.remove(phrase)
            for phrase in phrases:
                if _HANGUL_ONLY_RE.match(phrase) and (ck := song_grouping._compact_key(phrase)):
                    hangul_owner[ck] = entry

        # Acts declared with their own act type in <genre>_act_types.yaml (members, sub-units), by every form.
        declared_acts: dict[str, tuple[str, str, str]] = {}
        for raw_entry in classifier_aliases:
            raw_canon, raw_anchor, raw_terms = raw_entry[:3]
            alias_act_type = raw_entry[4] if len(raw_entry) > 4 else None
            if raw_anchor and alias_act_type:
                canon = normalize_text(raw_canon).strip()
                for form in (canon, *raw_terms):
                    if ck := song_grouping._compact_key(normalize_text(form).strip()):
                        declared_acts.setdefault(ck, (canon, normalize_text(raw_anchor).strip().lower(), alias_act_type))

        # 3a. Grouping aliases from <genre>_aliases.yaml. A form of a declared member or sub-unit
        # routes every phrase of its alias to that act, so a member never resolves as the group.
        for raw_entry in aliases:
            raw_alias, raw_target, raw_terms = raw_entry[:3]
            performer_only = bool(raw_entry[3]) if len(raw_entry) > 3 else False
            alias_act_type = raw_entry[4] if len(raw_entry) > 4 else None
            alias_name = normalize_text(raw_alias).strip()
            target_key = normalize_text(raw_target).strip().lower()
            declared = next(
                (
                    declared_acts[ck]
                    for form in (alias_name, *raw_terms)
                    if (ck := song_grouping._compact_key(normalize_text(form).strip())) in declared_acts
                ),
                None,
            )
            if declared:
                alias_name, target_key, alias_act_type = declared
            _register_alias(
                alias_name,
                target_key,
                raw_terms,
                performer_only=performer_only,
                alias_act_type=alias_act_type,
            )

        # 3b. Classifier-only spelling and member-soloist aliases from <genre>_act_types.yaml.
        for raw_entry in classifier_aliases:
            raw_canon, raw_anchor, raw_terms = raw_entry[:3]
            performer_only = bool(raw_entry[3]) if len(raw_entry) > 3 else False
            alias_act_type = raw_entry[4] if len(raw_entry) > 4 else None
            canon = normalize_text(raw_canon).strip()
            target_key = normalize_text(raw_anchor).strip().lower() if raw_anchor else canon.lower()
            _register_alias(
                canon,
                target_key,
                raw_terms,
                performer_only=performer_only,
                alias_act_type=alias_act_type,
            )

        # A Hangul phrase names its group only if the group is the phrase's final owner.
        for ck, entry in hangul_owner.items():
            if entry[1] in _GROUP_ACT_TYPES:
                self._group_korean_compact.setdefault(entry[0].lower(), set()).add(ck)

        # 4. Known Korean group names from title_cleaner.
        for tbl in (self._tracked, self._aliases, self._perf):
            tbl.finalize()
        for eng_lower, hangul_forms in _KNOWN_GROUP_KOREAN_NAMES.items():
            resolved = self._resolve_exact(eng_lower, allow_performer_only=True)
            if resolved is None:
                continue
            canon_lower = resolved[0].lower()
            korean_set = self._group_korean_compact.setdefault(canon_lower, set())
            anchor_tbl = self._anchors.setdefault(canon_lower, _NameTable())
            for hangul in hangul_forms:
                self._aliases.add(hangul, resolved)
                anchor_tbl.add(hangul, resolved)
                if ck := song_grouping._compact_key(hangul):
                    korean_set.add(ck)

        self._aliases.finalize()
        for tbl in self._anchors.values():
            tbl.finalize()

        for raw_name, year in (debut_year_overrides or {}).items():
            raw_clean = normalize_text(raw_name).strip()
            if not raw_clean or isinstance(year, bool) or not isinstance(year, int):
                continue
            canon = self._canonical_rename.get(raw_clean.lower(), raw_clean)
            self._debut_year_by_name[canon.lower()] = year
            self._debut_year_by_name[raw_clean.lower()] = year

        self._external = {self.canonical_name(name).lower() for name in external_acts}
        self._parent_by_name: dict[str, tuple[str, _ResolvedAct | None]] = {}
        for raw_unit, raw_parent in (parent_acts or {}).items():
            if unit := self._resolve_exact(normalize_text(raw_unit).strip()):
                parent = self._resolve_exact(normalize_text(raw_parent).strip())
                self._parent_by_name[unit[0].lower()] = (raw_parent, parent)

    def canonical_name(self, name: str) -> str:
        """Return the classifier's canonical spelling of an act or channel name."""
        clean = normalize_text(name).strip()
        return self._canonical_rename.get(clean.lower(), clean)

    def debut_year_for(self, name: str) -> int | None:
        """Return the resolved debut year for an act name, or None if unknown."""
        clean = normalize_text(name).strip()
        if not clean:
            return None
        canon = self._canonical_rename.get(clean.lower(), clean)
        return self._debut_year_by_name.get(canon.lower()) or self._debut_year_by_name.get(clean.lower())

    @classmethod
    def from_connection(cls, conn: sqlite3.Connection, genre: str = "kpop") -> ActClassifier:
        """Build a classifier for one genre from the registry DB and local YAML files."""
        act_type_col = _channels_act_type_expr(conn)
        rows = conn.execute(
            f"SELECT channel_id, display_name, {act_type_col} AS act_type, is_shared, source "
            "FROM channels WHERE genre = ? ORDER BY channel_id",
            (genre,),
        ).fetchall()
        overrides = discovery.act_type_overrides(genre)
        return cls(
            channels=[dict(row) for row in rows],
            act_overrides=overrides["acts"],
            channel_overrides=overrides["channels"],
            aliases=discovery.artist_aliases(genre),
            classifier_aliases=discovery.act_classifier_aliases(genre),
            manual_videos=discovery.manual_videos(genre),
            debut_year_overrides=discovery.act_debut_year_overrides(genre),
            parent_acts=discovery.act_parent_overrides(genre),
            external_acts=discovery.act_external_names(genre),
        )

    def _resolve_exact(
        self, form: str, *, anchor_artist: str | None = None, allow_performer_only: bool = True,
    ) -> _ResolvedAct | None:
        sk, ck = song_grouping._space_key(form), song_grouping._compact_key(form)
        if anchor_artist and (tbl := self._anchors.get(anchor_artist.lower())):
            if hit := tbl.get(sk, ck, allow_performer_only=allow_performer_only):
                return hit
        # An exact spelling in either table wins over a punctuation-blind match, so "MAMAMOO" never resolves to "MAMAMOO+".
        if hit := (
            self._tracked.space.get(sk) or self._aliases.space.get(sk)
            or self._tracked.compact.get(ck) or self._aliases.compact.get(ck)
        ):
            return hit
        if allow_performer_only and (hit := self._perf.get(sk, ck)):
            return hit
        if "-" in form:
            head, tail = form.split("-", 1)
            head = head.strip()
            if len(head) >= 3 and tail and song_grouping._SUBUNIT_SUFFIX_RE.match("-" + tail):
                return self._tracked.get(song_grouping._space_key(head), song_grouping._compact_key(head))
        return None

    def _is_group_affiliation_tag(self, outer: str, resolved: _ResolvedAct) -> bool:
        """Reject group tags attached to a member name like '태연 (소녀시대)' or '부석순 (SEVENTEEN)'."""
        if resolved[1] not in _GROUP_ACT_TYPES or not _HANGUL_ONLY_RE.match(outer.strip()):
            return False
        known_korean = self._group_korean_compact.get(resolved[0].lower())
        return bool(known_korean) and song_grouping._compact_key(outer.strip()) not in known_korean

    def _is_member_suffix_on_group(self, outer: str, form: str, resolved: _ResolvedAct) -> bool:
        """Reject stripping a Hangul member name off a group prefix like 'AOA 지민' -> 'AOA'."""
        if resolved[1] not in _GROUP_ACT_TYPES or form == outer:
            return False
        known_korean = self._group_korean_compact.get(resolved[0].lower())
        m = song_grouping._TRAILING_NATIVE_GLOSS_RE.match(outer) if known_korean else None
        if not m or m.group(1).strip() != form:
            return False
        tail_outer, _ = song_grouping._strip_balanced_parens(outer[m.end(1):].strip())
        if not tail_outer or not _HANGUL_ONLY_RE.match(tail_outer):
            return False
        tail_ck = song_grouping._compact_key(tail_outer)
        return not any(tail_ck.startswith(k) for k in known_korean)

    def _is_valid_gloss(self, outer: str, inner: str, resolved: _ResolvedAct) -> bool:
        """Return True only when inner is a script-crossing romanization/translation gloss of outer."""
        if " - " in outer or not outer.strip():
            return False
        outer_has_native = bool(_NATIVE_SCRIPT_RE.search(outer))
        outer_has_latin = bool(song_grouping._LATIN_OR_DIGIT_RE.search(outer))
        inner_has_native = bool(_NATIVE_SCRIPT_RE.search(inner))
        inner_has_latin = bool(song_grouping._LATIN_OR_DIGIT_RE.search(inner))

        # Same-script parentheticals (Native(Native) or Latin(Latin)) are affiliation or metadata tags.
        if outer_has_native and not outer_has_latin:
            if not inner_has_latin or inner_has_native:
                return False
            return not self._is_group_affiliation_tag(outer, resolved)
        if outer_has_native and outer_has_latin:
            if inner_has_native or not inner_has_latin:
                return False
            inner_ck = song_grouping._compact_key(inner)
            outer_latin = [tok.lower() for tok in _LATIN_TOKEN_RE.findall(outer)]
            return bool(outer_latin) and all(tok in inner_ck for tok in outer_latin)
        # Latin-only outer: a group tag in parens is an affiliation tag.
        if inner_has_native and not inner_has_latin:
            return resolved[1] not in _GROUP_ACT_TYPES
        return False

    def _resolve_unit_forms(
        self, cleaned: str, *, anchor_artist: str | None = None, allow_performer_only: bool = True,
    ) -> _ResolvedAct | None:
        if direct := self._resolve_exact(cleaned, anchor_artist=anchor_artist, allow_performer_only=allow_performer_only):
            return direct
        no_release = song_grouping._RELEASE_SUFFIX_RE.sub("", cleaned).strip(" -–:.,")
        if no_release and no_release != cleaned:
            if hit := self._resolve_exact(no_release, anchor_artist=anchor_artist, allow_performer_only=allow_performer_only):
                return hit

        outer, groups = _strip_balanced_groups(no_release or cleaned)
        outer = song_grouping._RELEASE_SUFFIX_RE.sub("", outer).strip(" -–:.,")

        # 1. Try outer forms first (before any parenthetical/bracket glosses), guarding group suffixes.
        outer_forms: list[str] = []
        if outer:
            outer_forms.append(outer)
        for base in (outer, no_release):
            if not base:
                continue
            for gloss_re in (song_grouping._TRAILING_NATIVE_GLOSS_RE, song_grouping._LEADING_NATIVE_GLOSS_RE):
                if m := gloss_re.match(base):
                    cand = m.group(1).strip(" -–:.,")
                    # Parenthetical/bracket fragments are evaluated only by _is_valid_gloss below.
                    if gloss_re is song_grouping._LEADING_NATIVE_GLOSS_RE and cand.startswith(("(", "[")):
                        continue
                    if cand and cand not in outer_forms:
                        outer_forms.append(cand)
        for form in outer_forms:
            if form == cleaned or len(form) < catalog._MIN_ARTIST_NAME_LENGTH:
                continue
            hit = self._resolve_exact(form, anchor_artist=anchor_artist, allow_performer_only=allow_performer_only)
            if hit is None:
                continue
            if self._is_member_suffix_on_group(outer, form, hit) or self._is_member_suffix_on_group(no_release, form, hit):
                continue
            return hit

        # 2. Try bracketed/parenthetical gloss of outer only when it is a valid romanization/translation gloss.
        for idx, inner in enumerate(groups):
            if idx > 0 and not _FORMAT_PAREN_RE.match(groups[0]):
                break
            inner_candidates = [inner]
            inner_outer, _ = _strip_balanced_groups(inner)
            if inner_outer and inner_outer != inner:
                inner_candidates.append(inner_outer)
            for cand in inner_candidates:
                if len(cand) < catalog._MIN_ARTIST_NAME_LENGTH:
                    continue
                hit = self._resolve_exact(cand, anchor_artist=anchor_artist, allow_performer_only=allow_performer_only)
                if hit is not None and self._is_valid_gloss(outer, cand, hit):
                    return hit

        # 3. '<Group> <Member>' prefix (e.g. 'ITZY YEJI'): match rest only in that group's own aliases.
        if " " in outer and " - " not in outer:
            head, rest = outer.split(None, 1)
            group_hit = self._resolve_exact(head, allow_performer_only=False)
            if group_hit and group_hit[1] in _GROUP_ACT_TYPES and (anchor_tbl := self._anchors.get(group_hit[0].lower())):
                member_hit = anchor_tbl.get(
                    song_grouping._space_key(rest), song_grouping._compact_key(rest),
                    allow_performer_only=allow_performer_only,
                )
                if member_hit is not None and member_hit[1] in _SOLO_ACT_TYPES:
                    return member_hit

        # 4. Native and Latin names side by side (e.g. '브라운 아이드 걸스 Brown Eyed Girls'): both halves must name the same act.
        for pair_re in (_NATIVE_THEN_LATIN_RE, _LATIN_THEN_NATIVE_RE):
            if m := pair_re.match(outer or cleaned):
                hits = [
                    self._resolve_exact(half.strip(), anchor_artist=anchor_artist, allow_performer_only=allow_performer_only)
                    for half in m.groups()
                ]
                if hits[0] is not None and hits[1] is not None and hits[0][0] == hits[1][0]:
                    return hits[0]
        return None

    def resolve_act(
        self, raw_unit: str, *, anchor_artist: str | None = None, allow_performer_only: bool = True,
    ) -> _ResolvedAct | None:
        """Resolve one artist phrase, trying exact forms before cutting 'of'/'from' tags."""
        cleaned = normalize_text(raw_unit).strip(" -–:.,")
        if not cleaned:
            return None
        if hit := self._resolve_unit_forms(cleaned, anchor_artist=anchor_artist, allow_performer_only=allow_performer_only):
            return hit
        cut = song_grouping._cut_top_level(cleaned, _INLINE_OF_FROM_CUT_RE).strip(" -–:.,")
        if cut and cut != cleaned:
            of_anchor = anchor_artist
            if tail_match := _INLINE_OF_FROM_CUT_RE.search(cleaned[len(cut):]):
                group_tail = tail_match.group(1).strip(" -–:.,()")
                if group_tail and (group_hit := self._resolve_unit_forms(group_tail, allow_performer_only=False)):
                    of_anchor = group_hit[0]
            return self._resolve_unit_forms(cut, anchor_artist=of_anchor, allow_performer_only=allow_performer_only)
        return None

    def _resolve_partner_list(
        self,
        parts: Sequence[str],
        *,
        anchor_artist: str | None,
        allow_performer_only: bool,
        role: str,
    ) -> tuple[list[CreditedAct], bool]:
        resolved: list[CreditedAct] = []
        any_known = False
        for part in parts:
            if _is_ignored_partner(part):
                continue
            if hit := self.resolve_act(part, anchor_artist=anchor_artist, allow_performer_only=allow_performer_only):
                any_known = True
                resolved.append(CreditedAct(hit[0], hit[1], role, tracked=hit[2]))
            else:
                clean_label = song_grouping._cut_top_level(part, _INLINE_OF_FROM_CUT_RE).strip(" -–:.,")
                if clean_label and not _is_ignored_partner(clean_label):
                    resolved.append(CreditedAct(clean_label, None, role, tracked=False))
        return resolved, any_known

    def _parse_slot(self, slot: str, *, anchor_artist: str | None = None) -> list[CreditedAct]:
        """Parse one performer slot, checking whole exact matches and top-level collabs before glosses."""
        has_dash = bool(song_grouping._top_level_matches(slot, song_grouping._SPACED_DASH_RE))
        for variant in _clean_slot_noise(slot):
            base = song_grouping._cut_top_level(variant, song_grouping._INLINE_FEAT_CUT_RE).strip(" -–:.,")
            if not base:
                continue
            no_release = song_grouping._RELEASE_SUFFIX_RE.sub("", base).strip(" -–:.,")
            whole_cands = [base]
            if no_release and no_release != base:
                whole_cands.append(no_release)
            outer_base, _ = _strip_balanced_groups(no_release or base)
            if outer_base and outer_base not in whole_cands:
                whole_cands.append(outer_base)
            # Strip a pure native-script gloss tail (e.g. 'MONSTA X 몬스타엑스') before collab splitting.
            if m := song_grouping._TRAILING_NATIVE_GLOSS_RE.match(outer_base):
                if _PURE_NATIVE_TAIL_RE.match(outer_base[m.end(1):].strip()):
                    head_latin = m.group(1).strip(" -–:.,")
                    if head_latin and head_latin not in whole_cands:
                        whole_cands.append(head_latin)
            for whole in whole_cands:
                if whole and (hit := self._resolve_exact(whole, anchor_artist=anchor_artist, allow_performer_only=True)):
                    if self._is_member_suffix_on_group(outer_base, whole, hit):
                        continue
                    return [CreditedAct(hit[0], hit[1], "primary", tracked=hit[2])]
            if has_dash:
                continue

            parts = _split_partners(base)
            if len(parts) < 2 and (tight := song_grouping._top_level_matches(base, _TIGHT_AMP_RE)):
                parts = song_grouping._split_at_matches(base, tight)
            if len(parts) >= 2:
                resolved_parts, any_known = self._resolve_partner_list(
                    parts, anchor_artist=anchor_artist, allow_performer_only=True, role="primary",
                )
                return resolved_parts if (any_known and resolved_parts) else []

            # Try whole-slot resolution (including script-crossing glosses) before splitting inside parentheses.
            if hit := self.resolve_act(base, anchor_artist=anchor_artist, allow_performer_only=True):
                return [CreditedAct(hit[0], hit[1], "primary", tracked=hit[2])]

            outer, groups = _strip_balanced_groups(base)
            if not song_grouping._LATIN_OR_DIGIT_RE.search(outer) and not self._resolve_exact(outer, anchor_artist=anchor_artist):
                inner_parts = next((p for inner in groups if len(p := _split_partners(inner)) >= 2), [])
                if len(inner_parts) >= 2:
                    resolved_parts, any_known = self._resolve_partner_list(
                        inner_parts, anchor_artist=anchor_artist, allow_performer_only=True, role="primary",
                    )
                    if any_known and resolved_parts:
                        return resolved_parts
        return []

    def _parse_delimiterless_lead(self, unwrapped: str, *, anchor_artist: str | None = None) -> list[CreditedAct]:
        """Match a leading act token in delimiter-less video titles like '[M/V]SS501 LOVEYA M/V'."""
        if not _has_video_marker(unwrapped):
            return []
        text = _strip_leading_tags(song_grouping._TRAILING_HANDLE_RE.sub("", unwrapped).strip())
        base = song_grouping._cut_top_level(text, song_grouping._INLINE_FEAT_CUT_RE).strip()
        tokens = base.split()
        if len(tokens) < 2:
            return []
        for width in (3, 2, 1):
            if width >= len(tokens):
                continue
            cand = " ".join(tokens[:width])
            if len(cand) < catalog._MIN_ARTIST_NAME_LENGTH:
                continue
            sk = song_grouping._space_key(cand)
            hit = (
                (self._anchors.get(anchor_artist.lower()).space.get(sk) if anchor_artist and anchor_artist.lower() in self._anchors else None)
                or self._tracked.space.get(sk)
                or self._aliases.space.get(sk)
            )
            if hit is None:
                continue
            next_tok = tokens[width]
            if hit[1] in _GROUP_ACT_TYPES:
                if (anchor_tbl := self._anchors.get(hit[0].lower())) and (
                    member_hit := anchor_tbl.get(
                        song_grouping._space_key(next_tok), song_grouping._compact_key(next_tok),
                    )
                ):
                    if member_hit[1] in _SOLO_ACT_TYPES:
                        return [CreditedAct(member_hit[0], member_hit[1], "primary", tracked=member_hit[2])]
                if _HANGUL_ONLY_RE.match(next_tok):
                    known_kr = self._group_korean_compact.get(hit[0].lower(), ())
                    if not known_kr or song_grouping._compact_key(next_tok) not in known_kr:
                        continue
            return [CreditedAct(hit[0], hit[1], "primary", tracked=hit[2])]
        return []

    def _member_duet_acts(self, title: str, anchor_artist: str) -> list[CreditedAct]:
        """
        A member duet after the group channel's name, as in '나인뮤지스[9MUSES] - 경리 X 최낙타 "봄봄" MV':
        a later segment that opens with the group's own soloist member and a duet joiner names the performers.
        """
        if not (anchor_tbl := self._anchors.get(anchor_artist.lower())):
            return []
        text = _strip_leading_tags(_unwrap_whole_title_quotes(title))
        for sep in song_grouping._top_level_matches(text, _SEGMENT_SEP_RE):
            tokens = text[sep.end():].split()
            for width in (2, 1):
                if width >= len(tokens) or not _MEMBER_DUET_JOINER_RE.match(tokens[width]):
                    continue
                lead = " ".join(tokens[:width])
                member = anchor_tbl.get(song_grouping._space_key(lead), song_grouping._compact_key(lead))
                if member is None or member[1] not in _SOLO_ACT_TYPES:
                    continue
                credit = re.split(f"[{_QUOTE_CHARS}]|{_SEGMENT_SEP_RE.pattern}", text[sep.end():], maxsplit=1)[0]
                acts = self._parse_slot(credit, anchor_artist=anchor_artist)
                if acts and acts[0].name == member[0]:
                    return acts
        return []

    def _song_first_broadcast_acts(
        self, lhs: str, rhs: str, pipe_parts: Sequence[str], slot_acts: Sequence[CreditedAct], anchor_artist: str,
    ) -> list[CreditedAct] | None:
        """
        The channel's own act or member on the right of a broadcaster upload such as 'Boyfriend - POW(파우) [Music Bank] | KBS',
        where the left of the dash is the song even when it matches another act.
        A broadcast tag or a performer with a quoted song on the left ('NAYEON 'POP!' @ SBS Inkigayo - TWICE') makes the left
        the performance and the right the channel's signature.
        """
        broadcast = song_grouping._PIPE_BROADCAST_CHANNEL_RE
        if not lhs or not rhs or broadcast.search(lhs):
            return None
        if (quoted := song_grouping._QUOTED_SONG.search(lhs)) and lhs[:quoted.start()].strip():
            return None
        if not (broadcast.search(rhs) or any(broadcast.search(p) for p in pipe_parts[1:])):
            return None
        own_names = {anchor_artist.lower(), *self._anchor_alias_names.get(anchor_artist.lower(), ())}
        if any(a.name.lower() in own_names for a in slot_acts):
            return None
        own = self._parse_slot(rhs, anchor_artist=anchor_artist)
        return own if own and all(a.name.lower() in own_names for a in own) else None

    def _extract_title_acts(
        self, title: str, *, anchor_artist: str | None = None,
    ) -> tuple[list[CreditedAct], list[CreditedAct]]:
        """Extract (slot_acts, feat_acts) from a single video title."""
        unwrapped = _unwrap_whole_title_quotes(title)
        sg_primary, sg_secondary = song_grouping._extract_performer_slots(unwrapped)
        explicit_slot = _extract_explicit_performer_slot(unwrapped)
        # A title with no separator and no video marker is a bare song name, so 'Boyfriend' or 'Jewelry (Prod. imase)'
        # never credits the act of that name.
        if not explicit_slot and not sg_secondary and sg_primary == [unwrapped.strip()] and not _has_video_marker(unwrapped):
            sg_primary = []
        raw_primary = [*([] if not explicit_slot else [explicit_slot]), *(s for s in sg_primary if s != explicit_slot)]
        primary_slots = sorted(raw_primary, key=lambda s: bool(song_grouping._top_level_matches(s, song_grouping._SPACED_DASH_RE)))

        raw_secondary = list(sg_secondary)
        pipe_parts = [p.strip() for p in song_grouping._PIPE_SPLIT_RE.split(_strip_leading_tags(unwrapped)) if p.strip()]
        lhs = rhs = ""
        if pipe_parts:
            first_dashes = song_grouping._top_level_matches(pipe_parts[0], song_grouping._SPACED_DASH_RE)
            if first_dashes:
                lhs = pipe_parts[0][:first_dashes[-1].start()].strip()
                rhs = pipe_parts[0][first_dashes[-1].end():].strip()
                if rhs and not song_grouping._is_format_header(rhs) and rhs not in raw_secondary:
                    raw_secondary.append(rhs)
        # A slot that opens with a quote is the song: "'BF' Live" or "Artist - 'Song'" never credits the act of that name.
        raw_secondary = [s for s in raw_secondary if not song_grouping._QUOTED_SONG.match(s.strip())]
        secondary_slots = sorted(raw_secondary, key=lambda s: bool(song_grouping._top_level_matches(s, song_grouping._SPACED_DASH_RE)))

        slot_acts: list[CreditedAct] = []
        # Check exact whole-slot matches first so subunit names containing ' - ' (e.g. 'Red Velvet - IRENE & SEULGI')
        # resolve before dash-splitting into the parent group.
        for s in raw_primary:
            if song_grouping._top_level_matches(s, song_grouping._SPACED_DASH_RE):
                if hit := self._resolve_exact(s, anchor_artist=anchor_artist, allow_performer_only=True):
                    slot_acts = [CreditedAct(hit[0], hit[1], "primary", tracked=hit[2])]
                    break
        if not slot_acts:
            for slots in (primary_slots, secondary_slots):
                slot_acts = next((p for s in slots if (p := self._parse_slot(s, anchor_artist=anchor_artist))), [])
                if slot_acts:
                    break
        if anchor_artist and slot_acts and (
            own := self._song_first_broadcast_acts(lhs, rhs, pipe_parts, slot_acts, anchor_artist)
        ):
            slot_acts = own
        if not slot_acts and anchor_artist is None and explicit_slot is None and len(pipe_parts) <= 1:
            slot_acts = self._parse_delimiterless_lead(unwrapped, anchor_artist=anchor_artist)

        feat_acts: list[CreditedAct] = []
        for chunk, role in _extract_credit_chunks(unwrapped):
            if whole_hit := self.resolve_act(chunk, anchor_artist=anchor_artist, allow_performer_only=False):
                feat_acts.append(CreditedAct(whole_hit[0], whole_hit[1], role, tracked=whole_hit[2]))
            else:
                chunk_acts, _ = self._resolve_partner_list(
                    _split_partners(chunk), anchor_artist=anchor_artist, allow_performer_only=False, role=role,
                )
                feat_acts.extend(chunk_acts)
        return slot_acts, feat_acts

    def _dedupe_and_order_acts(
        self, acts: Sequence[CreditedAct], *, anchor_name: str | None = None, anchor_tracked: bool = False,
    ) -> tuple[CreditedAct, ...]:
        seen: set[str] = set()
        deduped: list[CreditedAct] = []
        for act in acts:
            key = song_grouping._compact_key(act.name) or act.name.lower()
            if key not in seen:
                seen.add(key)
                deduped.append(act)

        if anchor_name and anchor_tracked and len(deduped) > 1:
            anchor_lower = anchor_name.lower()
            alias_names = self._anchor_alias_names.get(anchor_lower, ())
            promote_idx = next(
                (i for i, a in enumerate(deduped) if a.role == "primary" and a.name.lower() == anchor_lower),
                None,
            )
            if promote_idx is None and alias_names:
                promote_idx = next(
                    (i for i, a in enumerate(deduped) if a.role == "primary" and a.name.lower() in alias_names),
                    None,
                )
            if promote_idx is not None:
                deduped = [deduped[promote_idx], *(a for i, a in enumerate(deduped) if i != promote_idx)]
        return tuple(deduped)

    def _channel_info(
        self,
        channel_id: str | None,
        channel_display_name: str | None,
        channel_act_type: str | None,
        channel_is_shared: bool,
    ) -> tuple[str | None, str | None, bool, bool]:
        if channel_is_shared:
            return None, None, True, False
        if channel_id and channel_id in self._channel_by_id:
            ch_name, ch_type, ch_shared, ch_tracked = self._channel_by_id[channel_id]
            if ch_shared:
                return None, None, True, False
            eff_name = ch_name or (normalize_text(channel_display_name).strip() if channel_display_name else None)
            if eff_name:
                eff_name = self._canonical_rename.get(eff_name.lower(), eff_name)
            return eff_name, (ch_type or channel_act_type), False, ch_tracked
        if channel_display_name:
            raw_dn = normalize_text(channel_display_name).strip()
            return self._canonical_rename.get(raw_dn.lower(), raw_dn), channel_act_type, False, bool(channel_act_type)
        return None, channel_act_type, False, False

    def classify_song(
        self,
        *,
        canonical_title: str = "",
        video_titles: Sequence[str] = (),
        video_ids: Sequence[str] = (),
        channel_id: str | None = None,
        channel_display_name: str | None = None,
        channel_act_type: str | None = None,
        channel_is_shared: bool = False,
    ) -> SongClassification:
        """Classify a song by credited performers first, falling back to manual_videos and channel."""
        ch_name, ch_type, ch_shared, ch_tracked = self._channel_info(
            channel_id, channel_display_name, channel_act_type, channel_is_shared,
        )
        anchor_artist = ch_name if (ch_name and not ch_shared) else None
        titles = _rank_titles(canonical_title, video_titles)
        slot_acts: list[CreditedAct] = []
        feat_acts: list[CreditedAct] = []

        # Feat credits come only from the best-ranked title (titles[0]) so remix or guest-stage
        # sibling uploads never inject collaborators into the original studio release.
        for idx, title in enumerate(titles):
            parsed_slot, parsed_feat = self._extract_title_acts(title, anchor_artist=anchor_artist)
            if not slot_acts and parsed_slot:
                slot_acts = parsed_slot
            if idx == 0 and parsed_feat:
                feat_acts = parsed_feat
            if slot_acts:
                break

        source = "credited"
        if ch_type in _GROUP_ACT_TYPES and titles and (
            not slot_acts or (len(slot_acts) == 1 and slot_acts[0].act_type in _GROUP_ACT_TYPES)
        ):
            if solo_member := _extract_named_solo_tag(titles[0]):
                if hit := self.resolve_act(solo_member, anchor_artist=anchor_artist, allow_performer_only=True):
                    slot_acts = [CreditedAct(hit[0], hit[1], "primary", tracked=hit[2])]
                else:
                    slot_acts = [CreditedAct(solo_member, None, "primary", tracked=False)]
                    source = "partial"
            # A bare 'solo' word is also a song or show word ('Solo Day', 'Solo Stage'), so only a known soloist before it counts.
            elif (bare_solo := _extract_bare_solo_name(titles[0])) and (
                hit := self.resolve_act(bare_solo, anchor_artist=anchor_artist, allow_performer_only=True)
            ) and hit[1] in _SOLO_ACT_TYPES:
                slot_acts = [CreditedAct(hit[0], hit[1], "primary", tracked=hit[2])]
            elif anchor_artist and (duet_acts := self._member_duet_acts(titles[0], anchor_artist)):
                slot_acts = duet_acts

        if not slot_acts:
            for vid in video_ids:
                if not (mv := self._manual_by_video_id.get(vid)):
                    continue
                mv_acts: list[CreditedAct] = []
                if mv.get("artist") and (hit := self.resolve_act(mv["artist"], anchor_artist=anchor_artist)):
                    mv_acts = [CreditedAct(hit[0], hit[1], "primary", tracked=hit[2])]
                if not mv_acts and mv.get("display_name"):
                    mv_acts, mv_feat = self._extract_title_acts(mv["display_name"], anchor_artist=anchor_artist)
                    if not feat_acts and mv_feat:
                        feat_acts = mv_feat
                if mv_acts:
                    slot_acts, source = mv_acts, "manual_video"
                    break

        if not slot_acts:
            explicit_slot = _extract_explicit_performer_slot(titles[0]) if titles else None
            if explicit_slot and _has_unbalanced_brackets(explicit_slot):
                explicit_slot = None
            is_multi_partner = bool(explicit_slot and len(_split_non_ignored_partners(explicit_slot)) >= 2)
            block_fallback = bool(explicit_slot and (ch_type in _GROUP_ACT_TYPES or (ch_type in _SOLO_ACT_TYPES and is_multi_partner)))
            if ch_name and ch_type and not ch_shared and not block_fallback:
                slot_acts, source = [CreditedAct(ch_name, ch_type, "primary", tracked=ch_tracked)], "channel_fallback"
            elif explicit_slot:
                slot_acts, source = [CreditedAct(explicit_slot, None, "primary", tracked=False)], "partial"
            else:
                source = "unresolved"

        implied_gender = (
            {"female"} if source == "partial" and ch_type in ("girl_group", "female_solo")
            else {"male"} if source == "partial" and ch_type in ("boy_group", "male_solo")
            else set()
        )
        combined = self._dedupe_and_order_acts([*slot_acts, *feat_acts], anchor_name=ch_name, anchor_tracked=ch_tracked)
        combined = tuple(
            CreditedAct(
                act.name,
                act.act_type,
                act.role,
                tracked=act.tracked,
                debut_year=self.debut_year_for(act.name),
                parent=self._parent_act(act),
                external=act.name.lower() in self._external,
            )
            for act in combined
        )
        unresolved = tuple(act.name for act in combined if act.act_type is None)
        if not slot_acts:
            return SongClassification(combined, frozenset(), "unresolved", unresolved)
        categories = categories_for_acts(combined) | frozenset(implied_gender)
        if not categories:
            return SongClassification(combined, frozenset(), "unresolved", unresolved)
        return SongClassification(combined, categories, source, unresolved)

    def _parent_act(self, act: CreditedAct) -> CreditedAct | None:
        entry = self._parent_by_name.get(act.name.lower())
        if entry is None:
            return None
        raw_parent, parent = entry
        # Checked per credited unit: a registry can know a unit from the YAML alone and hold no songs of it.
        if parent is None:
            raise ValueError(f"parent_act {raw_parent!r} for {act.name!r} is not a known act")
        name, act_type, tracked = parent
        return CreditedAct(name, act_type, act.role, tracked=tracked, debut_year=self.debut_year_for(name))

    def credited_acts(
        self, *, collab_attribution: str = COLLAB_ATTRIBUTION_CO_BILLED, **kwargs,
    ) -> list[CreditedAct]:
        """Classify a song and return its credited acts under collab_attribution."""
        return credited_acts(self.classify_song(**kwargs), collab_attribution=collab_attribution)


def _song_view_totals(conn: sqlite3.Connection, genre: str) -> dict[int, int]:
    rows = conn.execute(
        """
        SELECT v.song_id, SUM(vs.views) AS total_views
        FROM videos v
        JOIN channels c ON c.channel_id = v.channel_id
        JOIN view_snapshots vs ON vs.video_id = v.video_id
        WHERE c.genre = ? AND v.song_id IS NOT NULL
          AND vs.snapshot_date = (
              SELECT MAX(vs2.snapshot_date) FROM view_snapshots vs2 WHERE vs2.video_id = vs.video_id
          )
        GROUP BY v.song_id
        """,
        (genre,),
    ).fetchall()
    return {row["song_id"]: int(row["total_views"] or 0) for row in rows}


def _classified_song_rows(
    conn: sqlite3.Connection,
    genre: str,
    song_ids: Collection[int] | None = None,
    classifier: ActClassifier | None = None,
) -> Iterator[tuple[sqlite3.Row, SongClassification]]:
    """Classify each song of a genre (or only `song_ids`) from its anchor channel and upload titles."""
    wanted = None if song_ids is None else set(song_ids)
    classifier = classifier or ActClassifier.from_connection(conn, genre=genre)
    song_rows = conn.execute(
        "SELECT s.song_id, s.channel_id, s.canonical_title, c.display_name AS channel_display_name, "
        f"{_channels_act_type_expr(conn, 'c.')} AS channel_act_type, c.is_shared AS channel_is_shared "
        "FROM songs s JOIN channels c ON c.channel_id = s.channel_id WHERE c.genre = ? ORDER BY s.song_id",
        (genre,),
    ).fetchall()

    videos_by_song: dict[int, list[tuple[str, str]]] = {}
    for vrow in conn.execute(
        "SELECT v.song_id, v.video_id, v.title "
        "FROM videos v JOIN songs s ON s.song_id = v.song_id JOIN channels c ON c.channel_id = s.channel_id "
        "WHERE c.genre = ? AND v.song_id IS NOT NULL ORDER BY v.song_id, v.published_at ASC, v.video_id ASC",
        (genre,),
    ):
        if wanted is None or vrow["song_id"] in wanted:
            videos_by_song.setdefault(vrow["song_id"], []).append((vrow["video_id"], vrow["title"]))

    for row in song_rows:
        if wanted is not None and row["song_id"] not in wanted:
            continue
        vids = videos_by_song.get(row["song_id"], ())
        yield row, classifier.classify_song(
            canonical_title=row["canonical_title"] or "",
            video_titles=[t for _, t in vids],
            video_ids=[vid for vid, _ in vids],
            channel_id=row["channel_id"],
            channel_display_name=row["channel_display_name"],
            channel_act_type=row["channel_act_type"],
            channel_is_shared=bool(row["channel_is_shared"]),
        )


def classify_songs(
    conn: sqlite3.Connection, genre: str, song_ids: Collection[int] | None = None,
) -> dict[int, SongClassification]:
    """Return {song_id: SongClassification} for a genre's songs, or only for `song_ids`."""
    return {row["song_id"]: result for row, result in _classified_song_rows(conn, genre, song_ids)}


def _qid_key(name: str) -> str:
    """Space- and case-insensitive name key; keeps symbols so "MAMAMOO+" never matches "MAMAMOO"."""
    return "".join(normalize_text(name).casefold().split())


def audit_acts(
    conn: sqlite3.Connection,
    *,
    genres: Sequence[str] | None = None,
    sample_limit: int = 20,
    wikidata_years: Callable[[Iterable[str]], dict[str, int]] | None = None,
) -> dict[str, dict]:
    """
    Audit act-type classification and group debut-year coverage across the
    registry DB (read-only). With `wikidata_years`, also propose years for
    undated groups and list debut_years entries that disagree with Wikidata.
    """
    target_genres = (
        [row[0] for row in conn.execute("SELECT DISTINCT genre FROM channels ORDER BY genre")]
        if genres is None else list(genres)
    )
    has_act_type_col = "act_type" in {row[1] for row in conn.execute("PRAGMA table_info(channels)")}

    report: dict[str, dict] = {}
    for genre in target_genres:
        non_shared_channels = conn.execute(
            "SELECT COUNT(*) FROM channels WHERE genre = ? AND is_shared = 0 AND source IN ('wikidata', 'manual')",
            (genre,),
        ).fetchone()[0]
        typed_channels = (
            conn.execute(
                "SELECT COUNT(*) FROM channels WHERE genre = ? AND is_shared = 0 "
                "AND source IN ('wikidata', 'manual') AND act_type IS NOT NULL",
                (genre,),
            ).fetchone()[0]
            if has_act_type_col else 0
        )
        if not has_act_type_col or (non_shared_channels > 0 and typed_channels == 0):
            total_songs = conn.execute(
                "SELECT COUNT(*) FROM songs s JOIN channels c ON c.channel_id = s.channel_id WHERE c.genre = ?",
                (genre,),
            ).fetchone()[0]
            error = (
                "channels.act_type column is missing; run `python run.py sync-act-types` first."
                if not has_act_type_col
                else (
                    f"0/{non_shared_channels} tracked channels have act_type populated; "
                    f"run `python run.py sync-act-types --genre {genre}` first."
                )
            )
            report[genre] = {
                "status": "missing_act_types",
                "error": error,
                "typed_channels": typed_channels,
                "non_shared_channels": non_shared_channels,
                "total_songs": total_songs,
            }
            continue

        views_by_song = _song_view_totals(conn, genre)
        song_count = 0
        category_counts = {cat: 0 for cat in CATEGORY_ORDER}
        source_counts = {"credited": 0, "manual_video": 0, "channel_fallback": 0, "partial": 0, "unresolved": 0}
        classified_songs, unresolved_non_shared, unresolved_partner_songs = 0, 0, 0
        unresolved_shared: list[dict] = []
        group_acts: dict[str, dict] = {}
        classifier = ActClassifier.from_connection(conn, genre=genre)

        for row, result in _classified_song_rows(conn, genre, classifier=classifier):
            sid = row["song_id"]
            song_count += 1
            source_counts[result.source] = source_counts.get(result.source, 0) + 1
            if result.categories:
                classified_songs += 1
                for cat in result.categories:
                    category_counts[cat] += 1
            if result.source == "unresolved":
                if row["channel_is_shared"]:
                    unresolved_shared.append({
                        "song_id": sid, "channel": row["channel_display_name"],
                        "title": row["canonical_title"], "views": views_by_song.get(sid, 0),
                    })
                else:
                    unresolved_non_shared += 1
            elif result.unresolved_acts:
                unresolved_partner_songs += 1
            for category in ("girl_group", "boy_group"):
                if category not in result.categories:
                    continue
                for act in chart_acts(result, category):
                    key = song_grouping._compact_key(act.name) or act.name.casefold()
                    tally = group_acts.setdefault(key, {
                        "name": act.name, "act_type": act.act_type, "debut_year": act.debut_year,
                        "songs": 0, "views": 0,
                    })
                    tally["songs"] += 1
                    tally["views"] += views_by_song.get(sid, 0)

        unresolved_shared.sort(key=lambda item: (-item["views"], item["song_id"]))
        qid_by_key = {
            _qid_key(classifier.canonical_name(r["display_name"])): r["source_ref"]
            for r in conn.execute(
                "SELECT display_name, source_ref FROM channels "
                "WHERE genre = ? AND is_shared = 0 AND source = 'wikidata' AND source_ref IS NOT NULL",
                (genre,),
            )
        }
        undated = sorted(
            (t for t in group_acts.values() if t["debut_year"] is None),
            key=lambda t: (-t["views"], t["name"].casefold()),
        )
        dated_entries = [
            (name, year, qid_by_key.get(_qid_key(classifier.canonical_name(name))))
            for name, year in discovery.act_debut_year_overrides(genre).items()
        ]
        undated_qids = [qid_by_key.get(_qid_key(t["name"])) for t in undated]
        years = (
            wikidata_years([q for q in (*undated_qids, *(e[2] for e in dated_entries)) if q])
            if wikidata_years else {}
        )
        report[genre] = {
            "status": "undated_group_acts" if undated else "ok",
            "undated_group_acts": [
                {"name": t["name"], "act_type": t["act_type"], "songs": t["songs"], "views": t["views"],
                 "qid": qid, "wikidata_year": years.get(qid)}
                for t, qid in zip(undated, undated_qids)
            ],
            "debut_year_conflicts": [
                {"name": name, "year": year, "qid": qid, "wikidata_year": years[qid]}
                for name, year, qid in dated_entries
                if qid in years and years[qid] != year
            ],
            "typed_channels": typed_channels,
            "non_shared_channels": non_shared_channels,
            "total_songs": song_count,
            "classified_songs": classified_songs,
            "category_counts": category_counts,
            "source_counts": source_counts,
            "unresolved_total": source_counts["unresolved"],
            "unresolved_shared": len(unresolved_shared),
            "unresolved_non_shared": unresolved_non_shared,
            "unresolved_partner_songs": unresolved_partner_songs,
            "unresolved_shared_sample": unresolved_shared[: max(0, sample_limit)],
        }
    return report


def format_audit_report(results: dict[str, dict]) -> str:
    """Format audit_acts() results as a plain-text report."""
    if not results:
        return "No genres found in registry."
    lines: list[str] = []
    for genre, stats in results.items():
        if "error" in stats:
            lines.append(f"[{genre}] ERROR: {stats['error']}")
            continue
        total, classified = stats["total_songs"], stats["classified_songs"]
        pct = (100.0 * classified / total) if total else 0.0
        src = stats["source_counts"]
        lines.extend([
            f"[{genre}] {classified}/{total} songs classified ({pct:.1f}%) "
            f"(typed channels: {stats['typed_channels']}/{stats['non_shared_channels']})",
            f"  sources: credited={src['credited']}, manual_video={src['manual_video']}, "
            f"channel_fallback={src['channel_fallback']}, partial={src['partial']}, unresolved={src['unresolved']}",
            "  categories:",
            *(f"    {cat:12s}: {stats['category_counts'][cat]}" for cat in CATEGORY_ORDER),
            f"  unresolved: total={stats['unresolved_total']} "
            f"(shared={stats['unresolved_shared']}, non_shared={stats['unresolved_non_shared']}), "
            f"songs_with_unresolved_partner={stats['unresolved_partner_songs']}",
        ])
        sample = stats["unresolved_shared_sample"]
        if sample:
            lines.append(f"  unresolved shared-channel sample (top {len(sample)}):")
            lines.extend(
                f"    [{i['song_id']}] ({i['channel']}) {i['title']} (views={i['views']:,})" for i in sample
            )
        undated = stats["undated_group_acts"]
        lines.append(f"  group acts with no debut year: {len(undated)}")
        lines.extend(
            f"    {a['name']} ({a['act_type']}) songs={a['songs']} views={a['views']:,}"
            + (f" Wikidata {a['wikidata_year']} ({a['qid']})" if a["wikidata_year"] else "")
            for a in undated
        )
        conflicts = stats["debut_year_conflicts"]
        if conflicts:
            lines.append(f"  debut_years entries that disagree with Wikidata: {len(conflicts)}")
            lines.extend(
                f"    {c['name']}: debut_years {c['year']}, Wikidata {c['wikidata_year']} ({c['qid']})"
                for c in conflicts
            )
    return "\n".join(lines)
