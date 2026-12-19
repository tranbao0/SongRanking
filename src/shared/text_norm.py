"""Normalize Unicode titles and names into consistent, renderable text."""

import re
import unicodedata

# Paragraph separators (Unicode bidi class B). Pillow and raqm cannot lay out a single line that holds one.
_PARAGRAPH_BREAK = "\n\r\x1c\x1d\x1e\x85\u2029"
_HAS_PARAGRAPH_BREAK_RE = re.compile(f"[{_PARAGRAPH_BREAK}]")
_PARAGRAPH_BREAK_RUN_RE = re.compile(f"[ \t]*(?:[{_PARAGRAPH_BREAK}][ \t]*)+")

_FOLD_TAGS = frozenset({"<font>", "<wide>", "<narrow>", "<small>", "<circle>", "<square>"})


def _is_parenthesized_compat(codepoint: int) -> bool:
    return (0x2474 <= codepoint <= 0x24B5) or (0x1F110 <= codepoint <= 0x1F129)


def _is_invisible_format_or_selector(codepoint: int, category: str) -> bool:
    return (
        category == "Cf"
        or (0xFE00 <= codepoint <= 0xFE0F)
        or (0xE0100 <= codepoint <= 0xE01EF)
    )


def _is_halfwidth_katakana_base(codepoint: int) -> bool:
    return 0xFF66 <= codepoint <= 0xFF9D


def _fold_char(ch: str, prev_codepoint: int | None = None) -> str:
    codepoint = ord(ch)
    if codepoint < 0x80:
        return ch
    category = unicodedata.category(ch)
    if _is_invisible_format_or_selector(codepoint, category):
        return ""
    if category == "Zs":
        return " "
    # Keep Hangul Compatibility Jamo intact so standalone Korean letters stay composable and readable.
    if 0x3130 <= codepoint <= 0x318F:
        return ch
    # Fold halfwidth katakana voicing marks only when attached to a halfwidth katakana base letter.
    if codepoint in (0xFF9E, 0xFF9F):
        if prev_codepoint is not None and _is_halfwidth_katakana_base(prev_codepoint):
            return unicodedata.normalize("NFKC", ch)
        return ch
    decomp = unicodedata.decomposition(ch)
    if decomp.startswith("<"):
        tag = decomp.split(" ", 1)[0]
        if tag in _FOLD_TAGS or _is_parenthesized_compat(codepoint):
            folded = unicodedata.normalize("NFKC", ch)
            if folded and not any(
                unicodedata.category(c).startswith("M") or (0x1100 <= ord(c) <= 0x11FF)
                for c in folded
            ):
                return folded
    return ch


def normalize_text(text: str) -> str:
    """
    Normalize a single-line title or name: NFC, fold styled compatibility
    characters and non-ASCII spaces, drop invisible format controls and
    variation selectors, and collapse each run of line breaks (CR, LF, CRLF and
    other paragraph separators) with its adjacent spaces and tabs into one
    space, while preserving Hangul Compatibility Jamo and standard symbols.
    """
    if not text:
        return text
    if not text.isascii():
        nfc = unicodedata.normalize("NFC", text)
        parts: list[str] = []
        prev_codepoint: int | None = None
        for ch in nfc:
            parts.append(_fold_char(ch, prev_codepoint))
            prev_codepoint = ord(ch)
        text = unicodedata.normalize("NFC", "".join(parts))
    if _HAS_PARAGRAPH_BREAK_RE.search(text):
        text = _PARAGRAPH_BREAK_RUN_RE.sub(" ", text)
    return text


_NAME_PARENTHETICAL_RE = re.compile(
    r"\s*[(\uff08](?:[^()\uff08\uff09]|[(\uff08][^()\uff08\uff09]*[)\uff09])*[)\uff09]"
)
_LATIN_RE = re.compile(r"[A-Za-z]")
_CJK_RE = re.compile(r"[\u1100-\u11ff\u3040-\u30ff\u3130-\u318f\u3400-\u9fff\uac00-\ud7af]")


def _drop_native_name_duplicates(name: str) -> str:
    """
    Drop parentheticals that only repeat a Latin-script name in Hangul, kana
    or Han, as in "BTS (방탄소년단)". Parentheticals with Latin letters, such
    as "(G)I-DLE" or "(KickFlip)", stay.
    """
    if not _LATIN_RE.search(_NAME_PARENTHETICAL_RE.sub("", name)):
        return name
    shorter = _NAME_PARENTHETICAL_RE.sub(
        lambda m: "" if _CJK_RE.search(m.group(0)) and not _LATIN_RE.search(m.group(0)) else m.group(0),
        name,
    )
    return re.sub(r"\s+,", ",", shorter).strip() or name


def format_act_display_name(name: str | None) -> str:
    """Format an act or artist name in ALL CAPS for chart display."""
    if not name:
        return ""
    return _drop_native_name_duplicates(normalize_text(name).strip()).upper()
