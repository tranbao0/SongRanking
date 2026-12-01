"""
Shared filter for identifying official music videos among search/catalog
results. Used by search.py, youtube_api.py, and catalog.py so the
compilation/duration heuristics live in exactly one place.
"""

import re

# Titles matching this pattern are almost certainly compilations, playlists,
# or aggregator videos rather than individual official MVs.
BLOCKLIST = re.compile(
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
    r"|mix"           # "kpop mix 2024" - distinct from "remix" (no word boundary match)
    r"|teaser"        # pre-release promo clip, not the song itself - excluded even when
                       # it clears MIN_DURATION (some run well past a typical teaser length)

    r"|trailer|preview|documentary|recap|interview|spoiler|unboxing|vlog|reaction"
    r"|behind[\s-]the[\s-]scenes?"
    r"|making\s+(?:film|of)"
    r"|concept\s+(?:film|photo|clip|trailer)"
    r"|episode|ep\.\s*\d"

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
    r"|(?:mv|m/v|music\s+video|lyric\s+video|stage|clip|practice|vcr|concert|shooting|bonus|encore|performance(?:\s+video)?)"
    r"[\s'\"]*(?:[\w'\"]+[\s'\"]*){0,2}?behind\b"
    r"|behind\s+(?:the\s+)?(?:[\w']+\s+){0,2}?(?:stage|cut)\b"
    r"|mv\s*making|m/v\s*making|making\s+video|making\s+movie"
    r"|shooting\s+sketch|shoot\s+sketch"
    r"|비하인드|메이킹|촬영\s*(?:현장|비하인드)|제작\s*현장"

    # Phrase-anchored on purpose: "Highlight" is itself a K-pop group, so a
    # bare word match here would reject that artist's entire catalogue.
    # Same reasoning keeps "making" tied to film/of rather than standing
    # alone, which would catch a song like "Making Love".
    r"|highlight\s+(?:clip|medley|video|reel)"
    r")\b",
    re.IGNORECASE,
)

_PROMOTION_TYPES = re.compile(
    r"\b(?:commentary|코멘터리|리액션|응원법|fanchant"
    r"|release\s+countdown|countdown\s+(?:clock|timer|calendar)"
    r"|poster\s+shooting|md\s*&\s*poster"
    r"|live\s+in\s+(?:[\w'-]+\s+){1,4}?behind)\b",
    re.IGNORECASE,
)
_QUOTED_TITLE = re.compile(r"""(?<!\w)'[^\n]+?'(?!\w)|"[^"\n]+"|‘[^’\n]+’|“[^”\n]+”""")
_CHANT_CHOREOGRAPHY = re.compile(
    r"(\bchoreography\s+video)\s*\(\s*(?:응원법|fanchant)\s+ver\.?\s*\)",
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
ALLOWED_TYPES = re.compile(
    r"("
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
    # "performance" itself. Bare "live" alone isn't matched - that would
    # also catch "Livestream" in spirit and titles like "Live Q&A" - but
    # BLOCKLIST already removes the vlog/reaction/etc. shapes that would
    # otherwise slip through this wider net.
    r"|performance|\bstage\b|live\s+clip|live\s+(?:at|from|in)\b"
    r"|visualizer"          # static/looping visual, but the song is the content
    r"|official\s+audio|\baudio\b"
    r")",
    re.IGNORECASE,
)


def is_blocked_title(title: str) -> bool:
    """
    Title-only check used by is_valid_mv and by callers that pay to learn
    a video's duration. A title rejected here can never pass whatever its
    duration is, so catalog.py rejects those before spending YouTube quota
    fetching durations it cannot use.

    Rejects both promotional formats (BLOCKLIST) and anything that doesn't
    name a type where the song is the focal point (ALLOWED_TYPES).
    """
    if BLOCKLIST.search(title):
        return True
    # Promotional words inside song titles or choreography credits describe the song.
    def mask_song_title(match):
        return " | " if ALLOWED_TYPES.search(title, match.end()) else match.group()

    format_text = _QUOTED_TITLE.sub(mask_song_title, title)
    format_text = _CHANT_CHOREOGRAPHY.sub(r"\1", format_text)
    return bool(_PROMOTION_TYPES.search(format_text)) or not ALLOWED_TYPES.search(title)


def is_valid_mv(title: str, duration: int) -> bool:
    """Return True if the video is likely an official single/MV."""
    if duration < MIN_DURATION or duration > MAX_DURATION:
        return False
    if is_blocked_title(title):
        return False
    return True
