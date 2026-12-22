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

from shared import gemini_client, mv_filter
from shared.gemini_client import MIN_SPLIT_SIZE, ResponseCutOff, call_gemini, chunked
from shared.text_norm import normalize_text

_VIDEO_TYPE_KEYWORDS = (
    "official", "mv", "m/v", "lyric", "performance", "practice",
    "choreography", "video", "audio", "visualizer", "live",
    *mv_filter.RELEASE_MARKERS,
)
_RELEASE_MARKERS_PATTERN = mv_filter.markers_pattern()

# Camera-angle/take qualifiers on a Dance Practice or Performance Video -
# "(Moving Cam ver.)", "(Fix ver.)", "(Close-up ver.)" - name which camera
# recorded the same performance and merge with the plain upload. Matched
# with \b rather than substring-in-content so words like "cam" do not match
# inside unrelated words. Checked separately from _VIDEO_TYPE_KEYWORDS
# because a bracket containing only one of these words (e.g. "(Moving Cam)")
# has no other video-type keyword and would otherwise stay intact.
_CAMERA_ANGLE_RE = re.compile(
    r"\b(moving|fix(?:ed)?|cam|close-?up|onetake|one-take|front-?cam|vertical|horizontal|full\s+focused)\b",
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
    r"\b(remix|mix|acoustic|instrumental|inst\.?|vocal|karaoke|a\s*cappella|acapella|"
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

_EVENT_BRACKET_RE = re.compile(
    r"(?:\b(?:(?:opening|closing)\s+ceremony|ceremony|world\s+cup|championship|"
    r"(?:arena|world|japan|dome|concert|live|encore|asia|europe|us|usa)\s+tour|"
    r"tour\s+concert|fashion\s+show|soundtrack|awards?|coachella|lollapalooza|"
    r"glastonbury|waterbomb|summer\s+sonic|weverse\s+con|kyocera\s+dome|"
    r"tokyo\s+dome|gocheok|sbs\s+inkigayo|m\s*countdown|show!?\s*music\s*core|"
    r"sbs\s+gayo\s+daejun|cdtv\s+live!?\s*live!?|music\s+blood|mnet\s+k-?con|"
    r"the\s+seasons|music\s*bank|golden\s+wave|k-?909|"
    r"(?:sbs|kbs|mbc)\s+gayo(?:\s+dae\w+)?|inkigayo|(?:mbc\s+)?music\s*core|"
    r"be\s+original|be\s+basic|"
    r"it'?s\s+(?:k-?pop\s+)?live|relay\s+dance|performance\s*37|"
    r"comeback\s*show|k-?choreo\w*|one\s+take\s+cam\w*|#?20\d{2}\s*mama)\b|"
    r"^\[\s*o['’]?clock\s*\]$|"
    r"더\s*시즌즈|뮤직뱅크|골든\s*웨이브|인기가요|쇼!?\s*음악중심|음악중심|가요대(?:전|축제|제전)|"
    r"릴레이\s*댄스|최초\s*공개|단독샷캠\w*|뮤뱅\s*원테이크\w*)",
    re.IGNORECASE,
)
_AT_EVENT_BRACKET_RE = re.compile(r"^\(\s*@\s*(?!me\s*\)$).+\)$", re.IGNORECASE)
_LIVE_FROM_BRACKET_RE = re.compile(r"\blive\s+(?:from|at|in|on)\b", re.IGNORECASE)
_BROADCAST_DATE_SHOW_RE = re.compile(
    r"(?:\b\d{4}(?:\d{2})?\s+(?:sbs\s+inkigayo|inkigayo|m\s*countdown|show!?\s*music\s*core"
    r"|(?:mbc\s+)?music\s*core|(?:kbs2?\s+)?music\s*bank(?!\s*(?:global\s+festival|gfj))"
    r"|sbs\s+gayo\s+daejun|mnet\s+k-?con(?:\s+\d{4})?)\b"
    r"|\b(?:show!?\s*music\s*core|sbs\s+inkigayo|inkigayo|m\s*countdown|music\s*bank)"
    r"\s+\d{6,8}(?:\s+ep\.?\s*\d+)?\b)",
    re.IGNORECASE,
)
_BROADCAST_UNDERSCORE_RE = re.compile(
    r"_\d{4}(?:\d{2})?_(?:sbs\s+inkigayo|inkigayo|m\s*countdown|show!?\s*music\s+core"
    r"|(?:mbc\s+)?music\s+core|(?:kbs2?\s+)?music\s+bank|sbs\s+gayo\s+daejun|mnet\s+k-?con(?:\s+\d{4})?)_",
    re.IGNORECASE,
)
_BROADCAST_NO1_RE = re.compile(r"(?::|\+)\s*no\.?\s*1\s+of\s+the\s+week\b", re.IGNORECASE)
# Non-vocal renditions and non-single-song mixes that an Art Track must never
# merge into a plain vocal song locally.
_ART_TRACK_BLOCKED_RE = re.compile(
    r"(?:"
    r"\b(?:instrumental|karaoke|off[\s-]vocal|a\s*cappella|acapella|mash-?up|medley)\b"
    r"|[\(\[]\s*inst\.?\s*[\)\]]|\binst\.(?=\s|[\)\]]|$)"
    r"|[\(\[]\s*cover\b[^\)\]]*[\)\]]"
    r"|-\s*(?:instrumental|inst\.?|karaoke|off[\s-]vocal|cover)\b"
    r")",
    re.IGNORECASE,
)
# Vocal variant markers on Art Tracks (language/twin versions, remixes, live,
# sped-up/slowed, etc.): these count as versions of the underlying song, while
# studio-audio selection prefers plain studio masters over rearranged/live cuts.
_ART_TRACK_VOCAL_VARIANT_RE = re.compile(
    r"(?:"
    r"\b(?:remix|rmx|sped[\s-]?up|slowed(?:\s+down)?|ver(?:sion)?\.?)\b"
    r"|[\(\[]\s*(?:live|acoustic|demo|orchestra(?:l)?|piano|band|rock|jazz"
    r"|extended|radio\s+edit|club\s+edit|korean|japanese|chinese|english)\b[^\)\]]*[\)\]]"
    r"|[-–\u2014]\s*(?:live|acoustic|demo|remix|rmx|sped[\s-]?up|slowed(?:\s+down)?"
    r"|korean|japanese|chinese|english)\b"
    r")",
    re.IGNORECASE,
)
_ART_TRACK_REARRANGED_AUDIO_RE = re.compile(
    r"(?:"
    r"\b(?:remix|rmx|sped[\s-]?up|slowed(?:\s+down)?|acoustic|orchestra(?:l)?|demo)\b"
    r"|[\(\[]\s*(?:live|piano|band|rock|jazz|extended|radio\s+edit|club\s+edit)\b[^\)\]]*[\)\]]"
    r"|[-–\u2014]\s*(?:live|acoustic|demo|remix|rmx|sped[\s-]?up|slowed(?:\s+down)?)\b"
    r")",
    re.IGNORECASE,
)
_ART_TRACK_EXTRA_BRACKET_RE = re.compile(
    r"[\(\[]\s*(?:demo|orchestra(?:l)?|piano|band|rock|jazz|extended|radio\s+edit|club\s+edit)\b[^\)\]]*[\)\]]",
    re.IGNORECASE,
)
_ART_TRACK_DASH_VARIANT_RE = re.compile(
    r"\s+[-–\u2014]\s+[^-–\u2014]*\b(?:"
    r"ver(?:sion)?\.?|remix|rmx|sped[\s-]?up|slowed(?:\s+down)?|acoustic|live|"
    r"radio\s+edit|club\s+edit|extended|demo|orchestra(?:l)?|"
    r"korean|japanese|chinese|english"
    r")\b[^-–\u2014]*$",
    re.IGNORECASE,
)
_EXISTING_VARIANT_ONLY_RE = re.compile(
    r"(?:"
    r"\b(?:remix|rmx|instrumental|karaoke|off[\s-]vocal|a\s*cappella|acapella"
    r"|sped[\s-]?up|slowed|mash-?up|medley)\b"
    r"|[\(\[]\s*inst\.?\s*[\)\]]|\binst\.(?=\s|[\)\]]|$)"
    r"|[\(\[]\s*(?:acoustic|demo|orchestra(?:l)?|japanese|chinese|english)\b[^\)\]]*[\)\]]"
    r")",
    re.IGNORECASE,
)

_BRACKET_RE = re.compile(r"[\(\[\{][^\)\]\}]*[\)\]\}]")
_QUALITY_BRACKET_RE = re.compile(
    r"[\(\[\{]\s*(?:4k|8k|uhd|hd|fhd|1080p|60fps|eng\s*sub)\s*[\)\]\}]",
    re.IGNORECASE,
)
_INLINE_VER_RE = re.compile(
    r"-\s*(?:(?:jp|jpn|kr|kor|cn|chn|en|eng|korean|japanese|chinese|english|"
    r"mandarin|cantonese|thai|spanish|french|german)\s+)?"
    r"ver(?:sion)?\.?(?:\s*[\w.]+)?\s*-",
    re.IGNORECASE,
)
_TRAILING_HANDLE_RE = re.compile(r"(?:\s+@[\w.-]+)+\s*$")
_SINGLE_TOKEN_AT_EVENT_RE = re.compile(
    r"(?:coachella|lollapalooza|waterbomb|muster|0xfesta|stadium|arena|dome|festival|university|"
    r"inkigayo|musicbank|musiccore|k-?909|대학교|페스티벌|워터밤|뮤직뱅크|인기가요|음악중심|가요대)",
    re.IGNORECASE,
)
_AT_TAIL_PIPE_SEP_RE = re.compile(r"\s+[l|｜ㅣ]\s*$")
_MV_TOKEN_RE = re.compile(r"\bm\s*/\s*v\b|\bmv\b", re.IGNORECASE)
_PERFORMANCE_MV_SUFFIX = re.compile(r"\s+performance\s+(?:m\s*/\s*v|mv)\b\W*$", re.IGNORECASE)
_PUNCT_RE = re.compile(r"[^\w\s]")
_WHITESPACE_RE = re.compile(r"\s+")

# Strip whole upload-type phrases at the end of the title.
_UPLOAD_TYPE_MARKERS = [
    "official music video", "official lyric video", "official performance video",
    "official dance practice", "official performance stage",
    "special stage performance", "special performance video", "dance performance video",
    "choreography version", "choreography video", "performance version", "official video",
    "official audio", "official mv", "music video hd", "music video", "lyric video",
    "lyrics video", "lyric visualizer", "lyrics visualizer", "dance practice video",
    "choreography practice video", "choreography practice", "dance practice",
    "dance version", "dance performance", "dance video", "performance video",
    "performance practice", "performance film", "practice video", "band version",
    "visualizer", "official", "audio clip", "audio", "instrumental", "remix",
    "acoustic", "vocal", "karaoke", "acapella", "a cappella", "sped up", "slowed",
    "performance mv", "live dance practice", "special performance", "special stage",
    "stage practice", "stage video", "stage clip", "stage cam", "live performance",
    "live clip", "live stage", "choreography demo", "mv hd",
    *(" ".join(_PUNCT_RE.sub(" ", marker).split()) for marker in mv_filter.RELEASE_MARKERS),
]
_TRAILING_MARKER_RE = re.compile(
    r"(?:\s+(?:" + "|".join(sorted((re.escape(m) for m in _UPLOAD_TYPE_MARKERS), key=len, reverse=True)) + r"))+$"
)

_PIPE_UPLOAD_LABEL_RE = re.compile(
    r"^(?:\[[^\]]*\]\s*)?"
    r"(?:official\s+|special\s+|dance\s+|live\s+|stage\s+)*"
    r"(?:music\s+video|m\s*/\s*v|mv|lyric(?:s)?\s+video|performance\s+(?:video|film|stage)|"
    r"dance\s+practice(?:\s+video)?|choreography\s+(?:video|practice)|"
    r"live\s+(?:clip|stage|performance|video)|stage\s+(?:video|clip|cam)|"
    r"song\s+clip|audio(?:\s+clip)?|visualizer|special\s+stage(?:\s+performance)?|"
    r"studio\s+choom(?:\s+original)?|move\s+to\s+performance|be\s+basic|"
    r"on\s+the\s+spot|dance\s+society|suit\s+dance|1thekillpo|gap\s+crush|special\s+clip|"
    + _RELEASE_MARKERS_PATTERN
    + r")(?:\s*[-–]\s*.+)?$",
    re.IGNORECASE,
)
_PIPE_BROADCAST_CHANNEL_RE = re.compile(
    r"(?:\b(?:kbs(?:\s+world\s+tv)?|mnet|sbs|mbc|jtbc4?|inkigayo|music\s*bank|music\s*core|"
    r"m\s+countdown|k-?909|the\s+seasons|golden\s+wave|comeback\s*show|"
    r"dingo\s+(?:music|live)|sero\s+live|moving\s+voices)\b|"
    r"^\s*(?:\[\s*)?o['’]?clock\b|"
    r"\b(?:sbs|kbs|mbc|mnet)\d{6}(?:\s*방송)?|"
    r"골든\s*웨이브|뮤직뱅크|인기가요|음악중심|가요대(?:전|축제|제전)|"
    r"딩고\s*(?:뮤직|라이브)|세로\s*라이브|오클락|무빙\s*보이스)",
    re.IGNORECASE,
)
_PIPE_BROADCAST_OR_EVENT_RE = re.compile(
    r"(?:\b(?:kbs(?:\s+world\s+tv)?|mnet|sbs|mbc|jtbc4?|inkigayo|music\s*bank|music\s*core|m\s*countdown|"
    r"gayo\s+daejun|cdtv\s+live|music\s+blood|k-?con|k-?909|the\s+seasons|golden\s+wave|"
    r"comeback\s*show|dingo\s+(?:music|live)|sero\s+live|moving\s+voices|"
    r"studio\s+choom(?:\s+original)?|move\s+to\s+performance|move\s+rec\.?|be\s+basic|"
    r"on\s+the\s+spot|dance\s+society|suit\s+dance|1thekillpo|gap\s+crush|special\s+clip|"
    r"dancear|texted|visual\s+track|one\s+take\s+stage|"
    r"live\s+(?:from|at|in|on)|(?:opening|closing)\s+ceremony|ceremony|world\s+cup|"
    r"championship|fashion\s+show|awards?|festival|concert|tour|fan-?con|fan\s*meeting|"
    r"showcase|finals?|in\s+[a-z][a-z\s]+\s+20\d{2})\b|"
    r"^\s*(?:\[\s*)?o['’]?clock\b|"
    r"\b(?:sbs|kbs|mbc|mnet)\d{6}(?:\s*방송)?|"
    r"골든\s*웨이브|뮤직뱅크|인기가요|음악중심|가요대(?:전|축제|제전)|"
    r"딩고\s*(?:뮤직|라이브)|세로\s*라이브|오클락|무빙\s*보이스|^\s*@\s*\S)",
    re.IGNORECASE,
)
_PIPE_SERIES_CUT_RE = re.compile(
    r"(?:\b(?:1thekillpo|suit\s+dance|dance\s+society|gap\s+crush|special\s+clip|"
    r"on\s+the\s+spot|one\s+take\s+stage|dancear|texted|move\s+rec\.?|visual\s+track)\b"
    r"|원더킬포|수트\s*댄스|스페셜\s*클립|내돌의\s*온도차|댄스이어)",
    re.IGNORECASE,
)
_STAGE_SUFFIX_LABEL_RE = re.compile(
    r"^(?:(?:comeback|debut|hot\s+debut|special|goodbye|first)\s+)*stage\b",
    re.IGNORECASE,
)
_TRAILING_BROADCAST_DATE_RE = re.compile(r"\s+(?:20\d{6}|\d{6})\s*$")
_PIPE_METADATA_TAIL_RE = re.compile(
    r"\b(?:soundtrack|league\s+of\s+legends|sony\s+animation|kpop\s+demon\s+hunters)\b",
    re.IGNORECASE,
)
_PIPE_TAIL_SEG_RE = re.compile(
    r"(?:"
    + _PIPE_UPLOAD_LABEL_RE.pattern
    + r"|"
    + _PIPE_BROADCAST_OR_EVENT_RE.pattern
    + r"|"
    + _PIPE_METADATA_TAIL_RE.pattern
    + r")",
    re.IGNORECASE,
)
_VCR_RE = re.compile(r"\bvcr\b", re.IGNORECASE)
_PIPE_SONG_DELIM_RE = re.compile(r"「|『|\s+[-–\u2014]\s+|(?<=[\w)])_(?=\S)|\s+_\s+")
_PROMO_QUOTE_BEFORE_RE = re.compile(
    r"^(?:come|join|watch|listen(?:\s+to)?|check(?:\s+out)?|how\s+to|"
    r"let['’]?s|get\s+ready(?:\s+to)?|welcome(?:\s+to)?|thank(?:s|\s+you)?)\b",
    re.IGNORECASE,
)
_NON_SONG_QUOTE_CONTEXT_RE = re.compile(
    r"\b(?:making\s+(?:music\s+video|film|video)|behind\s+(?:the\s+scenes|story|cam)|how\s+to\s+shoot)\b",
    re.IGNORECASE,
)
_QUOTED_SONG_AFTER_RE = re.compile(
    r"^(?:[\|｜ㅣ\-–\u2014/:\(\[\{#@♪♬]|l\s+|"
    r"(?:official|m\s*/\s*v|mv|music\s+video|lyric(?:s)?|dance|choreography|"
    r"performance|practice|stage|live|clip|cam|audio|visualizer|special|"
    r"concert|showcase|film|video|ver(?:sion)?\.?|remix|mix|acoustic|"
    r"inst(?:rumental)?\.?|vocal|karaoke|a\s*cappella|acapella|sped|slowed|"
    r"full|short|band|piano|selfcam|fancam|focus|mirrored|feat\.?|ft\.?|"
    r"featuring|w/|with\s+(?!us\b|me\b|you\b|everyone\b|fans\b)|prod\.?|ost|"
    r"session|original|ai\s+generated|smtown|encore|intro|outro|part|pt\.?|4k|8k|uhd|one\s+take|"
    + _RELEASE_MARKERS_PATTERN
    + r")\b|단독샷)",
    re.IGNORECASE,
)
_UNBRACKETED_LIVE_TAIL_RE = re.compile(r"\s+\blive\s+(?:from|at|in|on)\s+[^_:|]+$", re.IGNORECASE)
_UNBRACKETED_CEREMONY_TAIL_RE = re.compile(
    r"(?:\s+[-–]\s*|\s+at\s+)(?:(?:the\s+)?(?:[\w\s]+?\s+)?)?(?:opening|closing)\s+ceremony\b.*$",
    re.IGNORECASE,
)
_PERFORMS_VERB_RE = re.compile(r"\bperform(?:s|ing)\s+", re.IGNORECASE)
_PERFORMS_WORD_RE = re.compile(r"\bperform(?:s|ing)\b", re.IGNORECASE)
_SPECIAL_STAGE_RE = re.compile(r"\bspecial\s+stage(?:\s+performance)?\b", re.IGNORECASE)
_SOLO_OR_MEMBER_VER_RE = re.compile(r"\b(?:solo|member)\s+ver(?:sion)?\.?\b", re.IGNORECASE)
_COVER_OR_MEDLEY_RE = re.compile(r"\b(?:cover|original\s+song|medley|메들리|blu-?ray)\b", re.IGNORECASE)
_STUDIO_RELEASE_RE = re.compile(
    r"\b(?:official\s+(?:m\s*/\s*v|mv|music\s+video|audio|visualizer)|visualizer)\b",
    re.IGNORECASE,
)
# Broadcast residue around a stage's song slot. Applied only when reading a
# stage's song core, so tier-1 match keys keep their full text.
_STAGE_LABEL_QUOTE_RE = re.compile(
    r"^['‘’\"“”]\s*(?:최초\s*공개|단독\s*공개|comeback|(?:hot\s+)?(?:solo\s+|unit\s+)?debut|"
    r"special\s+stage|1위|world\s+premiere)(?:\s*/\s*4k)?\s*['‘’\"“”]\s+",
    re.IGNORECASE,
)
_SHOW_HASHTAG_TAIL_RE = re.compile(
    r"\s+#(?:엠카운트다운|m_?countdown|인기가요|inkigayo|뮤직뱅크|music_?bank|음악중심|music_?core|"
    r"더시즌즈|the_?seasons)(?:\s+ep\.?\s*\d+)?\s*$",
    re.IGNORECASE,
)
_BROADCAST_STAMP_TAIL_RE = re.compile(
    r"(?:\s*,\s*|\s+)(?:kbs\s*2?|sbs|mbc|mnet|jtbc)\s*\d{6}(?:\s*방송)?\s*$", re.IGNORECASE,
)
# Award-show celebration tag after the song slot: "축하공연" and award-name
# brackets, or "축하공연 〈♬ Song〉" naming the song inside the tag.
_AWARD_STAGE_TAIL_RE = re.compile(
    r"(?:\s+축하\s*공연)?(?:\s*\[[^\[\]]*(?:시상식|어워즈|\bawards?\b)[^\[\]]*\])+\s*$|\s+축하\s*공연\s*$",
    re.IGNORECASE,
)
_AWARD_STAGE_SONG_RE = re.compile(r"\s+축하\s*공연\s*〈\s*♬\s*([^〈〉]+?)\s*〉\s*$")
_GUEST_NOTE_RE = re.compile(r"\s*[\(\[]\s*(?:special\s+)?(?:guest|게스트)\b[^\)\]]*[\)\]]", re.IGNORECASE)
_QUOTE_AT_EVENT_RE = re.compile(r"^\s+at\s+(?=[^\s|#])", re.IGNORECASE)
_FEAT_OPEN_RE = re.compile(r"^(?:(?:feat\.?|ft\.?|featuring|with|prod\.?)\b|w/)", re.IGNORECASE)
_FEAT_INLINE_RE = re.compile(
    r"\s+(?:prod\.?\s*(?:&|and)\s*)?(?:\b(?:feat\.?|ft\.?|featuring)\b|w/)\s*(.*)$", re.IGNORECASE,
)
_CREDIT_WORD_RE = re.compile(r"\b(?:feat|ft|featuring|prod|with|w)\b")

# Grouping runs on Gemini Helium with low thinking.
_GROUP_MODEL = "gemini-helium"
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


def _find_quoted_song_spans(text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        closers: tuple[str, ...] | None = None
        if ch == '"':
            closers = ('"',)
        elif ch == "“":
            closers = ("”", "“")
        elif ch == "「":
            closers = ("」",)
        elif ch == "『":
            closers = ("』",)
        elif ch == "‘":
            closers = ("’", "'")
        elif ch in ("'", "’"):
            if i == 0 or not text[i - 1].isalnum():
                closers = ("'", "’")

        if closers is None:
            i += 1
            continue

        is_single = ch in ("'", "‘", "’")
        j = i + 1
        found_end = -1
        while j < n:
            c = text[j]
            if c in closers:
                if is_single:
                    # Skip apostrophes inside contractions (Can't, It's, I'll).
                    if j > i + 1 and text[j - 1].isalnum() and j + 1 < n and text[j + 1].isalnum():
                        j += 1
                        continue
                    # Skip trailing apostrophe in -in' words when another closing
                    # single quote follows without an intervening opener.
                    if j + 1 < n and text[j + 1] == c and j > i + 1 and text[j - 1].isalnum():
                        j += 1
                        continue
                    if (
                        j >= i + 2
                        and text[j - 2:j].lower() == "in"
                        and j + 1 < n
                        and text[j + 1].isspace()
                    ):
                        next_q = -1
                        for k in range(j + 1, n):
                            if text[k] in ("'", "’", "‘"):
                                next_q = k
                                break
                        if (
                            next_q != -1
                            and text[next_q] in ("'", "’")
                            and not (text[next_q - 1].isspace() or text[next_q - 1] in "([{/&+")
                        ):
                            j += 1
                            continue
                found_end = j
                break
            j += 1

        if found_end > i + 1:
            inner = text[i + 1:found_end].strip()
            if inner:
                spans.append((i, found_end + 1, inner))
            i = found_end + 1
        else:
            i += 1
    return spans


def _find_quoted_songs(text: str) -> list[str]:
    return [inner for _, _, inner in _find_quoted_song_spans(text)]


def _has_song_structure(text: str) -> bool:
    return bool(
        _find_quoted_songs(text)
        or _PIPE_SONG_DELIM_RE.search(text)
        or _PERFORMS_WORD_RE.search(text)
    )


def _has_non_marker_text(text: str) -> bool:
    cleaned = _WHITESPACE_RE.sub(" ", _PUNCT_RE.sub(" ", text)).strip().lower()
    if not cleaned:
        return False
    return bool(_TRAILING_MARKER_RE.sub("", " " + cleaned).strip())


def _has_song_before_event(prefix: str) -> bool:
    stripped = prefix.strip()
    if not stripped or _is_format_header(stripped):
        return False
    if _find_quoted_songs(stripped) or _PIPE_SONG_DELIM_RE.search(stripped):
        return True
    pipe_parts = [part.strip() for part in _PIPE_SPLIT_RE.split(stripped) if part.strip()]
    if len(pipe_parts) >= 2:
        song_part = pipe_parts[-1]
        return not _is_format_header(song_part) and _has_non_marker_text(song_part)
    cleaned = _WHITESPACE_RE.sub(" ", _PUNCT_RE.sub(" ", stripped)).strip().lower()
    if not cleaned:
        return False
    without_marker = _TRAILING_MARKER_RE.sub("", " " + cleaned).strip()
    if without_marker != cleaned and not _PERFORMS_WORD_RE.search(stripped):
        return False
    return bool(without_marker)


def _strip_event_pipe_tails(text: str) -> tuple[str, bool]:
    parts = _PIPE_SPLIT_RE.split(text)
    if len(parts) < 2:
        return text, False
    while len(parts) >= 2 and parts[0].strip() and _is_format_header(parts[0].strip()):
        rest = " | ".join(parts[1:]).strip()
        if not rest or _is_format_header(rest):
            break
        parts.pop(0)
    head = parts[0].strip()
    if (
        len(parts) >= 2
        and any(_PIPE_SERIES_CUT_RE.search(seg) for seg in parts[1:])
        and _has_song_before_event(head)
        and (_has_song_structure(head) or _find_quoted_songs(head))
    ):
        return head, True
    is_live_event = False
    while len(parts) >= 2:
        tail = parts[-1].strip()
        if not tail:
            parts.pop()
            continue
        if _find_quoted_songs(tail) or _VCR_RE.search(tail) or not _PIPE_TAIL_SEG_RE.search(tail):
            break
        is_upload_label = bool(_PIPE_UPLOAD_LABEL_RE.fullmatch(tail))
        if not is_upload_label:
            if "@" in tail and not tail.lstrip().startswith("@"):
                break
            live_m = _LIVE_FROM_BRACKET_RE.search(tail)
            if live_m and _PIPE_SONG_DELIM_RE.search(tail[:live_m.start()]):
                break
        candidate = " | ".join(parts[:-1]).strip()
        if not _has_song_before_event(candidate):
            break
        if (
            not is_upload_label
            and not _PIPE_BROADCAST_CHANNEL_RE.search(tail)
            and not _PIPE_METADATA_TAIL_RE.search(tail)
            and not _has_song_structure(candidate)
        ):
            break
        if _PIPE_BROADCAST_OR_EVENT_RE.search(tail) and not _PIPE_METADATA_TAIL_RE.search(tail):
            is_live_event = True
        parts.pop()
    return " | ".join(parts), is_live_event


def _strip_at_event_tail(text: str) -> tuple[str, bool]:
    quote_spans = [(start, end) for start, end, _ in _find_quoted_song_spans(text)]
    paren_depth = 0
    bracket_depth = 0
    brace_depth = 0
    for i, ch in enumerate(text):
        if ch == "(":
            paren_depth += 1
        elif ch == ")" and paren_depth > 0:
            paren_depth -= 1
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]" and bracket_depth > 0:
            bracket_depth -= 1
        elif ch == "{":
            brace_depth += 1
        elif ch == "}" and brace_depth > 0:
            brace_depth -= 1
        elif (
            ch == "@"
            and paren_depth == 0
            and bracket_depth == 0
            and brace_depth == 0
            and i > 0
            and text[i - 1].isspace()
            and not any(qs <= i < qe for qs, qe in quote_spans)
        ):
            prefix = _AT_TAIL_PIPE_SEP_RE.sub("", text[:i].strip()).strip()
            if _has_song_before_event(prefix):
                return prefix, True
    return text, False


_BILLING_DASH_RE = re.compile(r"\s[-–]\s")


def _preprocess_title(title: str) -> tuple[str, bool]:
    billing = mv_filter.anchored_stage_billing(normalize_text(title))
    if billing:
        # Clean each side of the known ARTIST - Song split on its own so a tail
        # rule never cuts the song off at an @handle or tag in the artist credit.
        artist, song = _BILLING_DASH_RE.split(billing, maxsplit=1)
        return f"{_preprocess_text(artist)[0].strip()} - {_preprocess_text(song)[0].strip()}", True
    return _preprocess_text(title)


def _preprocess_text(title: str) -> tuple[str, bool]:
    is_live_event = False

    def _strip_bracket(match):
        nonlocal is_live_event
        content = match.group(0).lower()
        is_event_bracket = (
            bool(_EVENT_BRACKET_RE.search(content))
            or bool(_AT_EVENT_BRACKET_RE.fullmatch(content))
            or bool(_LIVE_FROM_BRACKET_RE.search(content))
        )
        is_marker = (
            any(kw in content for kw in _VIDEO_TYPE_KEYWORDS)
            or _CAMERA_ANGLE_RE.search(content)
            or _VER_TAG_RE.search(content)
            or _ARRANGEMENT_RE.search(content)
            or _LANGUAGE_RE.search(content)
            or is_event_bracket
            or bool(_QUALITY_BRACKET_RE.fullmatch(content))
        )
        if is_event_bracket:
            is_live_event = True
        return "" if is_marker else match.group(0)

    text = normalize_text(title)
    handle_match = _TRAILING_HANDLE_RE.search(text)
    if handle_match and not _SINGLE_TOKEN_AT_EVENT_RE.search(handle_match.group(0)):
        text = text[:handle_match.start()]
    text = _INLINE_VER_RE.sub(" ", text)
    text = _BRACKET_RE.sub(_strip_bracket, text)

    for broadcast_re in (_BROADCAST_NO1_RE, _BROADCAST_UNDERSCORE_RE, _BROADCAST_DATE_SHOW_RE):
        updated = broadcast_re.sub(" ", text)
        if updated != text:
            text = updated
            is_live_event = True

    text, pipe_event = _strip_event_pipe_tails(text)
    if pipe_event:
        is_live_event = True

    text, at_event = _strip_at_event_tail(text)
    if at_event:
        is_live_event = True

    live_match = _UNBRACKETED_LIVE_TAIL_RE.search(text)
    if live_match and " - " not in live_match.group(0) and " – " not in live_match.group(0):
        candidate = text[:live_match.start()].strip()
        if _has_song_before_event(candidate):
            text = candidate
            is_live_event = True

    ceremony_match = _UNBRACKETED_CEREMONY_TAIL_RE.search(text)
    if ceremony_match:
        candidate = text[:ceremony_match.start()].strip()
        if candidate:
            text = candidate
            is_live_event = True

    if is_live_event:
        text = _PERFORMS_VERB_RE.sub("", text)
        text = _TRAILING_BROADCAST_DATE_RE.sub("", text).strip()

    return text, is_live_event


def _finalize_title_key(text: str) -> str:
    text = _PERFORMANCE_MV_SUFFIX.sub("", text)
    text = _MV_TOKEN_RE.sub(" ", text)
    text = _PUNCT_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip().lower()
    return _TRAILING_MARKER_RE.sub("", text).strip() or text


def normalize_title(title: str) -> str:
    """
    Build a matching key from normalized text, ignoring upload types and punctuation.
    Preserve a key for titles made entirely of format markers.
    """
    text, _ = _preprocess_title(title)
    return _finalize_title_key(text)


def _strip_balanced_feat_brackets(text: str) -> tuple[str, list[str]]:
    out: list[str] = []
    feats: list[str] = []
    n = len(text)
    i = 0
    pairs = {"(": ")", "[": "]"}
    while i < n:
        ch = text[i]
        if ch in pairs:
            close_ch = pairs[ch]
            depth = 1
            j = i + 1
            while j < n and depth > 0:
                if text[j] == ch:
                    depth += 1
                elif text[j] == close_ch:
                    depth -= 1
                j += 1
            if depth == 0:
                inner = text[i + 1:j - 1].strip()
                m = _FEAT_OPEN_RE.match(inner)
                if m:
                    credit = inner[m.end():].strip()
                    if credit:
                        feats.append(credit)
                    i = j
                    continue
        out.append(ch)
        i += 1
    return "".join(out), feats


def _normalize_feat_credit(parts: list[str]) -> str | None:
    if not parts:
        return None
    joined = _PUNCT_RE.sub(" ", " ".join(parts)).lower()
    cleaned = _WHITESPACE_RE.sub(" ", _CREDIT_WORD_RE.sub(" ", joined)).strip()
    return cleaned or None


_LISTED_SONG_BEFORE_RE = re.compile(r"\s[-–\u2014]\s+[^,]+,\s*$")
# "Jus2 "FOCUS" TRACK FILM 01. FOCUS ON ME" and "2. NEXT YOU | TEEN TOP '4SHO'"
# number the track, so the quote names the album.
_NUMBERED_TRACK_RE = re.compile(r"(?<![\w.])\d{1,2}\.\s+[^\W\d_]")


def _follows_listed_song(text: str, start: int) -> bool:
    # "ARTIST - INTRO, 'Song'" lists two songs; a comma after the quote fails _QUOTED_SONG_AFTER_RE.
    return bool(_LISTED_SONG_BEFORE_RE.search(text[:start]))


def _is_valid_quoted_song_framing(text: str, start: int, end: int) -> bool:
    paren_depth = 0
    bracket_depth = 0
    for ch in text[:start]:
        if ch == "(":
            paren_depth += 1
        elif ch == ")" and paren_depth > 0:
            paren_depth -= 1
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]" and bracket_depth > 0:
            bracket_depth -= 1
    if paren_depth > 0 or bracket_depth > 0:
        return False

    before = text[:start].strip()
    after = text[end:].strip()
    if _PROMO_QUOTE_BEFORE_RE.search(before) or _follows_listed_song(text, start):
        return False
    if _NUMBERED_TRACK_RE.search(before) or _NUMBERED_TRACK_RE.search(after):
        return False
    if _NON_SONG_QUOTE_CONTEXT_RE.search(before) or _NON_SONG_QUOTE_CONTEXT_RE.search(after):
        return False
    if after and not _QUOTED_SONG_AFTER_RE.match(after):
        return False
    return True


def _matches_any_artist_name(text: str, artist_names: frozenset[str] | set[str], norm_artist_names: set[str]) -> bool:
    if not artist_names:
        return False
    key = _finalize_title_key(text)
    outer_key = _finalize_title_key(_strip_balanced_parens(text)[0])
    if key in norm_artist_names or outer_key in norm_artist_names:
        return True
    return any(_rhs_matches_artist(text, name) for name in artist_names if name)


def _strip_stage_tails(text: str) -> tuple[str, bool]:
    is_event = False
    text = _GUEST_NOTE_RE.sub("", text)
    while True:
        tail = (
            _BROADCAST_STAMP_TAIL_RE.search(text)
            or _SHOW_HASHTAG_TAIL_RE.search(text)
            or _AWARD_STAGE_TAIL_RE.search(text)
        )
        if not tail or tail.start() == 0:
            break
        text = text[:tail.start()]
        is_event = True
    award_song = _AWARD_STAGE_SONG_RE.search(text)
    if award_song and award_song.start() > 0:
        text = f"{text[:award_song.start()]} - {award_song.group(1)}"
        is_event = True
    spans = _find_quoted_song_spans(text)
    if len(spans) == 1 and _QUOTE_AT_EVENT_RE.match(text[spans[0][1]:]):
        text = text[:spans[0][1]]
        is_event = True
    return text.strip(), is_event


def _strip_stage_label(text: str) -> tuple[str, bool]:
    m = _STAGE_LABEL_QUOTE_RE.match(text)
    if m and _top_level_matches(text[m.end():], _SPACED_DASH_RE):
        return text[m.end():], True
    return text, False


def event_song_core(
    title: str, *, artist_names: frozenset[str] | set[str] = frozenset(),
) -> tuple[str | None, bool, str | None, str | None]:
    raw = normalize_text(title)
    if _SOLO_OR_MEMBER_VER_RE.search(raw) or _COVER_OR_MEDLEY_RE.search(raw):
        return None, False, None, None

    text, is_live_event = _preprocess_title(title)
    text, tail_event = _strip_stage_tails(text)
    if tail_event or _SPECIAL_STAGE_RE.search(raw):
        is_live_event = True

    text = text.strip()
    m_stage_brkt = _LEADING_BRACKET_RE.match(text)
    if m_stage_brkt:
        brkt_inner = m_stage_brkt.group(0)[1:-1].strip()
        brkt_rest = text[m_stage_brkt.end():].strip()
        if " - " in brkt_inner and _STAGE_SUFFIX_LABEL_RE.match(brkt_rest):
            text = brkt_inner
            is_live_event = True
    while True:
        m_brkt = _LEADING_BRACKET_RE.match(text)
        if not m_brkt:
            break
        text = text[m_brkt.end():].strip()
    text, label_event = _strip_stage_label(text)
    if label_event:
        is_live_event = True

    text_nb, feats = _strip_balanced_feat_brackets(text)
    text_nb = _WHITESPACE_RE.sub(" ", text_nb).strip()

    norm_artist_names = {_finalize_title_key(name) for name in artist_names if name} - {""}

    quote_spans = _find_quoted_song_spans(text_nb)
    song_slot: str | None = None
    dash_lhs: str | None = None
    used_quote = False
    if len(quote_spans) > 1:
        return None, False, _normalize_feat_credit(feats), None
    if len(quote_spans) == 1:
        q_start, q_end, q_inner = quote_spans[0]
        if _is_valid_quoted_song_framing(text_nb, q_start, q_end):
            song_slot = q_inner
            used_quote = True
    else:
        dashes = _top_level_matches(text_nb, _SPACED_DASH_RE)
        if dashes:
            lhs = text_nb[:dashes[0].start()].strip()
            rhs = text_nb[dashes[0].end():].strip()
            if is_live_event and "," in rhs:
                comma_head, comma_tail = rhs.split(",", 1)
                if " - " in comma_tail or _SPACED_DASH_RE.search(comma_tail):
                    tail_lhs = _SPACED_DASH_RE.split(comma_tail.strip(), maxsplit=1)[0].strip()
                    if _matches_any_artist_name(tail_lhs, artist_names, norm_artist_names):
                        rhs = comma_head.strip()
            rhs_key = _finalize_title_key(rhs)
            if rhs_key and not _matches_any_artist_name(rhs, artist_names, norm_artist_names):
                song_slot = rhs
                dash_lhs = _finalize_title_key(lhs) or None
            elif (
                is_live_event
                and rhs_key
                and _matches_any_artist_name(rhs, artist_names, norm_artist_names)
                and not _is_format_header(lhs)
                and not _matches_any_artist_name(lhs, artist_names, norm_artist_names)
            ):
                song_slot = lhs
                dash_lhs = rhs_key or None
        elif " _ " in text_nb:
            song_slot = text_nb.split(" _ ", 1)[1].strip()
        elif _PIPE_CHAR_RE.search(text_nb):
            pipe_parts = [part.strip() for part in _PIPE_SPLIT_RE.split(text_nb) if part.strip()]
            if (
                len(pipe_parts) == 2
                and not _is_format_header(pipe_parts[1])
                and not _VCR_RE.search(pipe_parts[1])
                and _has_non_marker_text(pipe_parts[1])
                and (
                    _matches_any_artist_name(pipe_parts[0], artist_names, norm_artist_names)
                    or is_live_event
                )
            ):
                song_slot = pipe_parts[1]
        elif is_live_event:
            song_slot = text_nb

    if not song_slot or " + " in song_slot:
        return None, False, _normalize_feat_credit(feats), None

    slot_nb, slot_feats = _strip_feat_credits(song_slot)
    feats.extend(slot_feats)

    core = _finalize_title_key(slot_nb)
    if len(core) < 3 or (not used_quote and _matches_any_artist_name(slot_nb, artist_names, norm_artist_names)):
        return None, False, _normalize_feat_credit(feats), None

    is_event_only = is_live_event and not bool(_STUDIO_RELEASE_RE.search(raw))
    return core, is_event_only, _normalize_feat_credit(feats), dash_lhs


def event_core_compatible(ev_feats: set[str] | frozenset[str], target_feats: set[str] | frozenset[str]) -> bool:
    return not (ev_feats and target_feats and ev_feats.isdisjoint(target_feats))


def event_only_dash_compatible(dash_lhs_sets: list[set[str]]) -> bool:
    if len(dash_lhs_sets) < 2 or not all(dash_lhs_sets):
        return True
    token_sets = [
        {tok for lhs in lhs_set for tok in lhs.split() if tok}
        for lhs_set in dash_lhs_sets
    ]
    compact_sets = [
        {"".join(lhs.split()) for lhs in lhs_set if lhs.strip()}
        for lhs_set in dash_lhs_sets
    ]
    if not all(token_sets):
        return True
    for i in range(len(token_sets)):
        for j in range(i + 1, len(token_sets)):
            if token_sets[i].isdisjoint(token_sets[j]) and compact_sets[i].isdisjoint(compact_sets[j]):
                return False
    return True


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
    r"performance\s+m/?v|golden\s+stage|audio|"
    + _RELEASE_MARKERS_PATTERN
    + r")\s*\)\s*",
    re.IGNORECASE,
)
_PIPE_CHAR_RE = re.compile(r"[|｜ㅣ]")
_PIPE_SPLIT_RE = re.compile(r"\s*[|｜ㅣ]\s*")
_SPACED_SLASH_RE = re.compile(r"\s+/\s+")
_STANDALONE_M_END_RE = re.compile(r"(?<![A-Za-z0-9])[Mm]$")
_STANDALONE_V_START_RE = re.compile(r"^[Vv](?![A-Za-z0-9])")
_SPACED_DASH_RE = re.compile(r"\s+[-–\u2014]\s+")
# "fromis_9": an underscore before a one- or two-digit word ends a name, not a song slot.
_SONG_DELIM_RE = re.compile(r"\s+_|_\s+|(?<=[\w\)])_(?=\S)(?!\d{1,2}(?:\s|$))|[♬♪]|(?<![A-Za-z0-9])['‘’\"“”「『]")
_TRAILING_BRACKET_RE = re.compile(r"(?:\s*\[[^\]]*\])+\s*$")
_INLINE_FEAT_CUT_RE = re.compile(r"(?<!\w)(?:feat|ft|prod|with)\.?(?!\w).*$", re.IGNORECASE)
_INLINE_OF_CUT_RE = re.compile(r"(?<!\w)of(?!\w).*$", re.IGNORECASE)
_FORMAT_HEADER_RE = re.compile(
    r"^(?:(?:official|special|full|4k|hd)\s+)*"
    r"(?:m\s*/\s*v|mv|music\s+video|official\s+video|live(?:\s+clip)?|"
    r"official\s+audio|audio|performance(?:\s+video)?|dance\s+practice|"
    r"lyric(?:\s+video)?|visualizer|stage(?:\s+clip)?|clip|"
    + _RELEASE_MARKERS_PATTERN
    + r")$",
    re.IGNORECASE,
)
_RHS_FORMAT_SUFFIX_RE = re.compile(
    r"\s+(?:official\s+)?(?:m\s*/\s*v|mv|music\s+video|video|audio|"
    r"lyric(?:s)?\s+video|live\s+clip|dance\s+practice|"
    r"performance(?:\s+video)?|stage(?:\s+(?:clip|cam|video))?|visualizer|"
    + _RELEASE_MARKERS_PATTERN
    + r")\b.*$",
    re.IGNORECASE,
)
_DASH_INLINE_CREDIT_RE = re.compile(
    r"(?:(?<!\w)(?:feat|ft|prod)\.?(?:\s*&\s*feat\.?)?\s+|(?<=[)'’”\"\u3131-\uD7A3])\s+with\b)",
    re.IGNORECASE,
)
_RELEASE_SUFFIX_RE = re.compile(
    r"\s+(?:(?:1st|2nd|3rd|\d+th|debut|digital|special|pre-?release|mini|full|repackage)\s+)*"
    r"(?:single|album|ep|track|song|unit|video|performance\s+video|special\s+video|"
    r"dance\s+practice|lyric\s+video|music\s+video|live(?:\s+clip)?|official\s+m/?v|m/?v)\b.*$"
    r"|\s+(?:(?:디지털|미니|정규|스페셜|리패키지|싱글|새|첫)\s*)*(?:싱글|앨범|\d+집)(?![가-힣]).*$",
    re.IGNORECASE,
)
_TRAILING_NATIVE_GLOSS_RE = re.compile(
    r"^([A-Za-z0-9(][A-Za-z0-9()&*.!'’+\-\s]*?)\s+[가-힣一-龥ぁ-んァ-ン].*$"
)
_LEADING_NATIVE_GLOSS_RE = re.compile(
    r"^[가-힣一-龥ぁ-んァ-ン]+\s+([A-Za-z0-9(][A-Za-z0-9()&*.!'’+\-\s]*)$"
)
# Hangul glosses of a Latin credit: "ENHYPEN (엔하이픈)", and "KWON EUNBI クォン・ウンビ 권은비",
# where a Japanese reading between the two marks the Hangul as a name.
_PAREN_HANGUL_GLOSS_RE = re.compile(r"[A-Za-z0-9][^()]*?\s?\(\s*([가-힣]+(?: [가-힣]+)*)\s*\)")
_KANA_HANGUL_GLOSS_RE = re.compile(r"[A-Za-z0-9].*?\s[ぁ-んァ-ヶー・一-龥]+\s+([가-힣]+(?: [가-힣]+)*)")
_HASHTAG_MARK_RE = re.compile(r"(?<![^\s(])#")
_LATIN_OR_DIGIT_RE = re.compile(r"[A-Za-z0-9]")
_KANA_RUN_RE = re.compile(r"[ぁ-んァ-ヶー・]+")
_HANGUL_BRACKET_RE = re.compile(r"\([^()]*[가-힣][^()]*\)")
_LATIN_CREDIT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.'’:!&+*\-\u2010\u2011\s]*")
_CREDIT_PART_SPLIT_RE = re.compile(
    r"\s+[-–\u2014]\s+|,|(?<!\w)(?:feat|ft|prod|with|of)\.?(?!\w)", re.IGNORECASE
)
_CREDIT_PAIR_SPLIT_RE = re.compile(r"\s+[xX×&]\s+")
_CREDIT_TAG_RE = re.compile(r"(?<!\w)official(?!\w)", re.IGNORECASE)
_COLLAB_SPLIT_RE = re.compile(
    r",|\s+[xX×&]\s+|(?<=\))\s*[xX×&]\s*|(?<=[가-힣])\s*[xX×]\s*(?=[가-힣A-Za-z])"
)


class _Mention(Enum):
    NONE = auto()
    CREDIT = auto()
    MAIN = auto()


def _glossed_name_spans(title: str) -> list[tuple[int, int]]:
    spans = []
    for match in _HANGUL_GLOSS_AFTER.finditer(title):
        name = _INNER_CREDIT.split(match[1])[-1]
        name = _LEADING_CREDIT.sub("", name)
        end = match.end(1)
        spans.append((end - len(name), end))
    for gloss_re in (_HANGUL_GLOSS_BEFORE, _HANGUL_GLOSS_BEFORE_PAREN):
        for match in gloss_re.finditer(title):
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
    units = _split_top_level_collab(slot) or [slot]
    for unit in units:
        for form in _unit_candidate_forms(unit):
            if (
                _space_key(form) == name_sk
                or (name_ck and _compact_key(form) == name_ck)
                or _names_subunit(form, name_lower)
            ):
                return True
    return False


def _names_subunit(form: str, name_lower: str) -> bool:
    form_lower = form.lower()
    return any(
        len(form) > len(prefix) and form_lower.startswith(prefix)
        for prefix in (name_lower + "-", name_lower + " the ")
    )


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
    name_key = _NAME_PUNCTUATION.sub("", norm_name).lower()
    return any(
        _NAME_PUNCTUATION.sub("", unit).lower() == name_key or _names_subunit(unit, norm_name.lower())
        for unit in covering_names
    )


def _classify_artist_mention(name: str, title: str, pattern: re.Pattern) -> tuple[_Mention, int] | None:
    first_credit = None
    spans = None
    for hit in pattern.finditer(title):
        song_slot = _song_slot_mention(title, hit, name=name)
        if song_slot is _Mention.NONE:
            continue
        if spans is None:
            spans = _glossed_name_spans(title)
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


def name_key(text: str) -> str:
    """Case-, space- and punctuation-free form of an artist name."""
    return _compact_key(text)


def _name_keys(name: str, every_tail: bool = False) -> set[str]:
    # The full name and the given name alone: "Choi Ye-na" also answers to "YENA". A credit
    # also gives every shorter tail, for the words before a name ("LE SSERAFIM SAKURA").
    tokens = name.split()
    tails = range(len(tokens)) if every_tail else range(min(len(tokens), 2))
    keys = {_compact_key(" ".join(tokens[start:])) for start in tails}
    keys.discard("")
    return keys


def _latin_credits(text: str) -> list[set[str]]:
    """
    Name keys of each Latin credit in a performer unit, read around its
    Hangul and kana names: "CHAI (이수정)" gives CHAI, "이수정(Crystal Lee)"
    Crystal Lee, "YENA チェイェナ 최예나" YENA. Hangul brackets ("(of 마마무)")
    and tags are not credits.
    """
    text = _TRAILING_BRACKET_RE.sub("", text)
    text = _RELEASE_SUFFIX_RE.sub("", text)
    text = _KANA_RUN_RE.sub(" ", _CREDIT_TAG_RE.sub(" ", text.replace("#", " ")))
    previous = None
    while previous != text:
        previous = text
        text = _HANGUL_BRACKET_RE.sub(" ", text)
    credits = []
    for run in _LATIN_CREDIT_RE.findall(text):
        if not re.search(r"[A-Za-z]", run):
            continue
        # A run can hold several names ("DAYOUNG X Jay Park", "SOMIN of KARD"); any of them may be the act.
        keys = _name_keys(run.strip(), every_tail=True)
        for part in _CREDIT_PART_SPLIT_RE.split(run):
            keys |= _name_keys(part.strip(" .'’:!&+*-"), every_tail=True)
            for pair in _CREDIT_PAIR_SPLIT_RE.split(part):
                keys |= _name_keys(pair.strip(" .'’:!&+*-"), every_tail=True)
        if len(_compact_key(run)) > 1:
            credits.append(keys)
    return credits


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

    def add_glosses(*bases: str) -> None:
        for base in bases:
            for gloss_re in (_TRAILING_NATIVE_GLOSS_RE, _LEADING_NATIVE_GLOSS_RE):
                m = gloss_re.match(base)
                if m:
                    add(m.group(1))

    add(cleaned)
    no_release = _RELEASE_SUFFIX_RE.sub("", cleaned).strip()
    add(no_release)
    add_glosses(cleaned, no_release)
    outer, parens = _strip_balanced_parens(no_release)
    add(outer)
    add_glosses(outer)
    if not _LATIN_OR_DIGIT_RE.search(outer):
        for inner in parens:
            add(inner)
            inner_outer, _ = _strip_balanced_parens(inner)
            add(inner_outer)
            add_glosses(inner, inner_outer)
    glossed = _HASHTAG_MARK_RE.sub("", no_release)
    if not _SPACED_DASH_RE.search(glossed):
        for gloss_re in (_PAREN_HANGUL_GLOSS_RE, _KANA_HANGUL_GLOSS_RE):
            m = gloss_re.fullmatch(glossed)
            if m:
                add(m.group(1))
    return forms


def _strict_unit_forms(unit: str) -> list[str]:
    # A quoted form is a song title, and a form with an unclosed parenthesis is a cut fragment.
    return [
        form for form in _unit_candidate_forms(unit)
        if form[0] not in "'‘’\"“”" and form.count("(") == form.count(")")
    ]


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
    text = _strip_stage_label(normalize_text(title).strip())[0]
    text = _TRAILING_HANDLE_RE.sub("", text).strip()
    m_stage_brkt = _LEADING_BRACKET_RE.match(text)
    if m_stage_brkt:
        brkt_inner = m_stage_brkt.group(1).strip()
        brkt_rest = text[m_stage_brkt.end():].strip()
        if " - " in brkt_inner and _STAGE_SUFFIX_LABEL_RE.match(brkt_rest):
            text = brkt_inner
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
            last_part = dash_parts[-1].strip()
            if _QUOTED_SONG.search(left_of_last):
                secondary.append(last_part)
            else:
                trailing_brkt = _TRAILING_BRACKET_RE.search(last_part)
                if trailing_brkt and _EVENT_BRACKET_RE.search(trailing_brkt.group(0)):
                    artist_rhs = last_part[:trailing_brkt.start()].strip()
                    if artist_rhs:
                        secondary.append(artist_rhs)
                elif len(pipe_parts) >= 2 and any(_PIPE_BROADCAST_CHANNEL_RE.search(seg) for seg in pipe_parts[1:]):
                    if last_part:
                        secondary.append(last_part)
        first_slashes = _top_level_matches(first_pipe, _SPACED_SLASH_RE, exclude_mv_slash=True)
        for slash in first_slashes:
            if _QUOTED_SONG.search(first_pipe[:slash.start()]):
                right = first_pipe[slash.end():].strip()
                if right:
                    secondary.append(right)
    secondary.extend(leading_brackets)
    return primary, secondary


def _first_tracked(hits) -> tuple[bool, str] | None:
    """First (False, name) tracked-artist hit, else the first (True, name) alias hit."""
    best_alias = None
    for hit in hits:
        if hit is not None and not hit[0]:
            return hit
        if best_alias is None:
            best_alias = hit
    return best_alias


class ArtistPatterns(list):
    """List of (name, pattern) pairs carrying member aliases and explicit match phrases."""

    def __init__(self, items, aliases=(), match_terms=None, performer_only_aliases=(), native_latin=None):
        super().__init__(items)
        self.aliases = frozenset(aliases)
        self.match_terms = dict(match_terms or {})
        self.performer_only_aliases = frozenset(performer_only_aliases)
        # Native name -> the act's own Latin names, which a Latin credit next to it must match.
        self.native_latin = dict(native_latin or {})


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

    def __init__(self, patterns, aliases=None):
        self._patterns = sorted(patterns, key=lambda item: (-len(item[0]), item[0]))
        resolved_aliases = getattr(patterns, "aliases", ()) if aliases is None else aliases
        self._performer_only_aliases = frozenset(getattr(patterns, "performer_only_aliases", ()))
        self._aliases = frozenset(resolved_aliases) | self._performer_only_aliases
        self._match_terms = dict(getattr(patterns, "match_terms", None) or {})
        self._native_latin = {
            native: set().union(*(_name_keys(name) for name in names))
            for native, names in (getattr(patterns, "native_latin", None) or {}).items()
        }
        self._any_memo: dict[str, str | None] = {}
        self._performer_memo: dict[str | tuple[str, bool], str | None] = {}
        self._tracked_space: dict[str, str] = {}
        self._tracked_compact: dict[str, str] = {}
        self._alias_space: dict[str, str] = {}
        self._alias_compact: dict[str, str] = {}
        self._build_performer_tables()
        self._regex_patterns = [
            item for item in self._patterns if item[0] not in self._performer_only_aliases
        ]
        self._pattern_by_name = dict(self._regex_patterns)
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

    def _match_whole_form(self, form: str, strict: bool = False) -> tuple[bool, str] | None:
        sk = _space_key(form)
        if sk in self._tracked_space:
            return False, self._tracked_space[sk]
        ck = _compact_key(form)
        if ck in self._tracked_compact:
            return False, self._tracked_compact[ck]
        if "-" in form and not strict:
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

    def _match_unit_form(
        self, unit: str, form: str, strict: bool = False, whole: str | None = None,
    ) -> tuple[bool, str] | None:
        """
        _match_whole_form, where a native name read next to a Latin credit
        counts only when the credit is one of the act's own names: "CHAI (이수정)"
        is not Baby Soul (이수정), "SOOBIN (수빈)" is not Subin. A unit with an
        unclosed parenthesis is cut ("프로미스나인 (fromis" from "fromis_9"), so
        its credit is not read. A collab unit with a credit is checked against
        every credit of the whole collab, since a split can cut a name
        ("TOMORROW X TOGETHER").
        """
        hit = self._match_whole_form(form, strict)
        if hit is not None and hit[1] in self._native_latin and unit.count("(") == unit.count(")"):
            credits = _latin_credits(unit)
            if credits and whole is not None:
                credits = _latin_credits(whole)
            own = self._native_latin[hit[1]]
            if credits and not any(keys & own for keys in credits):
                return None
        return hit

    def _match_collab(self, text: str) -> tuple[bool, str] | None:
        units = _split_top_level_collab(text)
        if len(units) <= 1:
            return None
        return _first_tracked(
            self._match_unit_form(unit, form, whole=text)
            for unit in units for form in _unit_candidate_forms(unit)
        )

    def _match_slot(self, slot: str, strict: bool = False) -> tuple[bool, str] | None:
        no_feat = _cut_top_level(slot, _INLINE_FEAT_CUT_RE)
        cleaned = _cut_top_level(no_feat, _INLINE_OF_CUT_RE)
        unit_forms = _strict_unit_forms if strict else _unit_candidate_forms

        def hits():
            for candidate in (slot, no_feat, cleaned):
                if candidate:
                    for form in unit_forms(candidate):
                        yield self._match_unit_form(candidate, form, strict)
            if not cleaned:
                return
            yield self._match_collab(cleaned)
            outer, parens = _strip_balanced_parens(cleaned)
            if not _LATIN_OR_DIGIT_RE.search(outer):
                for inner in parens:
                    yield self._match_collab(inner)

        return _first_tracked(hits())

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
                classified = _classify_artist_mention(name, title, pattern)
                if classified is None:
                    continue
                mention, position = classified
                rank = (mention is _Mention.CREDIT, is_alias, position)
                if best is None or rank < best:
                    best = rank
                    result = name
                if mention is _Mention.MAIN and not is_alias and position == first_hit.start():
                    break
        if best is None or best[0]:
            # A performer credit the scan cannot see ("휘인 (Whee In)" for Wheein) still
            # counts; a name the scan saw and ruled out stays out.
            performer = self.match_performer(title)
            if performer is not None and (
                performer in self._performer_only_aliases
                or not self._pattern_by_name[performer].search(title)
            ):
                result = performer
        self._any_memo[title] = result
        return result

    def match_performer(self, title: str, strict: bool = False) -> str | None:
        """
        Confirmed main performer when the title's performer slot as a whole
        names that act. A strict match skips the parent act of a sub-unit
        ("GROUP-D&E") and quoted or cut-off forms.
        """
        if not self._patterns:
            return None
        title = normalize_text(title)
        memo_key = (title, True) if strict else title
        try:
            return self._performer_memo[memo_key]
        except KeyError:
            pass
        result = None
        for slots in _extract_performer_slots(title):
            hit = _first_tracked(self._match_slot(slot, strict) for slot in slots)
            if hit is not None:
                result = hit[1]
                break
        self._performer_memo[memo_key] = result
        return result

    def mentioned(self, title: str, names) -> set[str]:
        """Which of `names` the title names anywhere outside its quoted song titles."""
        title = normalize_text(title)
        quotes = _find_quoted_song_spans(title)
        return {
            name for name, pattern in self._regex_patterns
            if name in names and any(
                not any(start <= hit.start() and hit.end() <= end for start, end, _ in quotes)
                for hit in pattern.finditer(title)
            )
        }


def build_artist_index(patterns, aliases=None) -> _ArtistIndex:
    """
    Wrap (artist_name, regex) pairs for matching. Build one per genre and
    reuse it - compiling the combined prefilter isn't free, and sharing an
    instance also shares its per-title memo across channels.
    """
    if isinstance(patterns, _ArtistIndex) and aliases is None:
        return patterns
    return _ArtistIndex(patterns, aliases=aliases)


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


def _local_cluster(
    videos: list[dict],
    artist_index: _ArtistIndex,
    *,
    scope_for_video,
    artist_names_for_scope,
    existing_studio_cores: set[tuple] | frozenset[tuple],
) -> dict:
    groups: dict = {}
    for v in videos:
        key = _match_key(v["title"], artist_index) or f"__unmatched__{v['video_id']}"
        groups.setdefault(key, []).append(v)

    if len(groups) < 2:
        return groups

    group_keys = list(groups.keys())
    group_is_event_only: dict = {}
    group_feats: dict = {}
    group_dash_lhs: dict = {}
    group_qualified: dict = {}
    base_groups: set = set()
    by_core: dict[tuple, list] = {}

    for gk in group_keys:
        members = groups[gk]
        all_event = True
        has_core = False
        feats: set[str] = set()
        dash_lhs_set: set[str] = set()
        seen_cores: set[tuple] = set()
        qualified = False
        for v in members:
            scope = scope_for_video(v)
            artist_names = artist_names_for_scope(scope)
            core, is_ev, feat, dash_lhs = event_song_core(v["title"], artist_names=artist_names)
            qualified = qualified or _has_version_qualifier(v["title"])
            if _is_base_upload(v["title"], is_ev, feat):
                base_groups.add(gk)
            if not is_ev:
                all_event = False
            if feat:
                feats.add(feat)
            if dash_lhs:
                dash_lhs_set.add(dash_lhs)
            if core is not None and scope is not None:
                has_core = True
                seen_cores.add((scope, core))
        group_is_event_only[gk] = all_event and has_core
        group_feats[gk] = feats
        group_dash_lhs[gk] = dash_lhs_set
        group_qualified[gk] = qualified
        for scoped_core in seen_cores:
            by_core.setdefault(scoped_core, []).append(gk)

    parent = {gk: gk for gk in group_keys}

    def _find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(target, source):
        rt, rs = _find(target), _find(source)
        if rt != rs:
            parent[rs] = rt

    for scoped_core, gks in by_core.items():
        if len(gks) < 2:
            continue
        studio_gks = [gk for gk in gks if not group_is_event_only[gk]]
        event_gks = [gk for gk in gks if group_is_event_only[gk]]
        if not event_gks:
            continue
        if studio_gks:
            if scoped_core in existing_studio_cores:
                continue
            for ev_gk in event_gks:
                ev_feats = group_feats[ev_gk]
                if len(studio_gks) > 1 and len(ev_feats) > 1:
                    continue
                named = _narrow_same_core_songs(
                    studio_gks, next(iter(ev_feats), None), group_qualified[ev_gk], group_feats, base_groups,
                )
                if len(named) == 1:
                    target = named[0]
                    if (
                        event_core_compatible(group_feats[ev_gk], group_feats[target])
                        and event_only_dash_compatible([group_dash_lhs[ev_gk], group_dash_lhs[target]])
                    ):
                        _union(target, ev_gk)
        else:
            if not event_only_dash_compatible([group_dash_lhs[gk] for gk in event_gks]):
                continue
            non_empty_feats = [group_feats[gk] for gk in event_gks if group_feats[gk]]
            feats_agree = all(
                not non_empty_feats[i].isdisjoint(non_empty_feats[j])
                for i in range(len(non_empty_feats))
                for j in range(i + 1, len(non_empty_feats))
            )
            if feats_agree:
                anchor = event_gks[0]
                for ev_gk in event_gks[1:]:
                    _union(anchor, ev_gk)

    merged: dict = {}
    for gk in group_keys:
        root = _find(gk)
        merged.setdefault(root, []).extend(groups[gk])
    return merged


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
    return {
        song_id: title
        for song_id, title in existing_songs.items()
        if song_anchors.get(song_id) in homes
    }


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


def _channel_metadata(conn) -> tuple[dict[str, str], set[str], set[str]]:
    display_names: dict[str, str] = {}
    shared_channels: set[str] = set()
    manual_video_channels: set[str] = set()
    if conn is None:
        return display_names, shared_channels, manual_video_channels
    try:
        rows = conn.execute(
            "SELECT channel_id, display_name, is_shared, source FROM channels"
        ).fetchall()
    except Exception:
        return display_names, shared_channels, manual_video_channels
    for row in rows:
        cid = row["channel_id"]
        if row["display_name"]:
            display_names[cid] = row["display_name"]
        if row["is_shared"]:
            shared_channels.add(cid)
        if row["source"] == "manual_video":
            manual_video_channels.add(cid)
    return display_names, shared_channels, manual_video_channels


def _build_event_core_context(
    conn,
    channel_id: str,
    primary_channel_id: str,
    artist_index: _ArtistIndex,
    artist_home_channels: dict[str, list[str] | str],
    video_anchor_channels: dict[str, str],
):
    display_names, shared_channels, manual_video_channels = _channel_metadata(conn)
    primary_by_channel: dict[str, str] = {}
    for homes in artist_home_channels.values():
        chs = home_channels(homes)
        if chs:
            primary = chs[0]
            for cid in chs:
                primary_by_channel.setdefault(cid, primary)

    names_by_scope: dict[object, set[str]] = {}
    for cid, disp in display_names.items():
        if cid not in shared_channels and disp:
            scope = primary_by_channel.get(cid, cid)
            names_by_scope.setdefault(scope, set()).add(disp)

    def add_artist_names(scope, artist_name: str) -> None:
        target_names = names_by_scope.setdefault(scope, set())
        target_names.add(artist_name)
        target_names.update(term for term in artist_index._match_terms.get(artist_name) or () if term)

    for artist_name, homes in artist_home_channels.items():
        chs = home_channels(homes)
        if chs:
            add_artist_names(primary_by_channel.get(chs[0], chs[0]), artist_name)
    for artist_name, _ in artist_index._patterns:
        add_artist_names(("artist", artist_name), artist_name)

    frozen_names = {scope: frozenset(names) for scope, names in names_by_scope.items()}
    channel_scope = primary_by_channel.get(primary_channel_id, primary_channel_id)
    is_manual_channel = channel_id in manual_video_channels

    def scope_for_video(v, *, is_new: bool):
        if not artist_index:
            return channel_scope
        vid = _row_get(v, "video_id")
        if vid is not None and vid in video_anchor_channels:
            anchor = video_anchor_channels[vid]
            return primary_by_channel.get(anchor, anchor)
        song_cid = _row_get(v, "song_channel_id")
        if (
            song_cid is not None
            and song_cid not in shared_channels
            and song_cid not in manual_video_channels
            and (song_cid != channel_id or is_manual_channel)
        ):
            return primary_by_channel.get(song_cid, song_cid)
        performer = artist_index.match_performer(v["title"])
        if performer is not None:
            homes = home_channels(artist_home_channels.get(performer))
            if homes:
                return primary_by_channel.get(homes[0], homes[0])
            return ("artist", performer)
        fallback_cid = song_cid or _row_get(v, "channel_id") or (channel_id if is_new else None)
        if fallback_cid is not None and fallback_cid in manual_video_channels:
            return primary_by_channel.get(fallback_cid, fallback_cid)
        return None

    def artist_names_for_scope(scope) -> frozenset[str]:
        if scope is None:
            return frozenset()
        return frozen_names.get(scope, frozenset())

    return scope_for_video, artist_names_for_scope, shared_channels


_HANGUL_CHAR_RE = re.compile(r"[가-힣]")
_ASCII_LETTER_RE = re.compile(r"[a-z]")


def _is_blocked_art_track_variant(title: str) -> bool:
    return bool(_ART_TRACK_BLOCKED_RE.search(normalize_text(title)))


def is_rearranged_art_track(title: str) -> bool:
    """Return True when an Art Track title names a live, remix, sped-up, slowed, or acoustic cut."""
    return bool(_ART_TRACK_REARRANGED_AUDIO_RE.search(normalize_text(title)))


def _tier1_match(
    v: dict,
    artist_index: _ArtistIndex,
    existing_by_key: dict,
    existing_plain_sids: set[int],
) -> int | None:
    key = _match_key(v["title"], artist_index)
    song_id = existing_by_key.get(key) if key is not None else None
    if (
        song_id is not None
        and _row_get(v, "video_kind") == "audio"
        and _is_blocked_art_track_variant(v["title"])
        and song_id in existing_plain_sids
    ):
        return None
    return song_id


def _bilingual_script_parts(key: str) -> list[str]:
    tokens = key.split()
    if len(tokens) < 2:
        return []
    hangul = [tok for tok in tokens if _HANGUL_CHAR_RE.search(tok)]
    latin = [tok for tok in tokens if _LATIN_OR_DIGIT_RE.search(tok) and not _HANGUL_CHAR_RE.search(tok)]
    if not hangul or not latin:
        return []
    parts = [" ".join(hangul)]
    latin_key = " ".join(latin)
    if len(latin_key) >= 2 and _ASCII_LETTER_RE.search(latin_key):
        parts.append(latin_key)
    return parts


_BRACKETED_VER_RE = re.compile(r"[\(\[][^\)\]]*\bver(?:sion)?\b[^\)\]]*[\)\]]", re.IGNORECASE)


def _has_version_qualifier(title: str) -> bool:
    raw = normalize_text(title)
    return bool(
        _EXISTING_VARIANT_ONLY_RE.search(raw) or _BRACKETED_VER_RE.search(raw) or _INLINE_VER_RE.search(raw)
    )


def _is_base_upload(title: str, is_event: bool, feat: str | None) -> bool:
    return not is_event and not feat and not _has_version_qualifier(title)


def _narrow_same_core_songs(
    song_ids, cand_feat: str | None, cand_qualified: bool,
    feats_by_song: dict, base_songs: set,
) -> list:
    """
    Narrow two or more songs sharing a candidate's core to the one it names.
    A credited candidate keeps the songs carrying its credit, and a plain
    candidate keeps the base songs (an upload with no credit and no version
    qualifier), and among several base songs the single one with no credited
    upload. A candidate with another qualifier names none of them.
    """
    song_ids = list(song_ids)
    if len(song_ids) < 2:
        return song_ids
    if cand_feat:
        return [sid for sid in song_ids if cand_feat in feats_by_song.get(sid, ())]
    if cand_qualified:
        return []
    base = [sid for sid in song_ids if sid in base_songs]
    uncredited = [sid for sid in base if not feats_by_song.get(sid)]
    return uncredited if len(base) > 1 and len(uncredited) == 1 else base


def _strip_feat_credits(text: str) -> tuple[str, list[str]]:
    base, feats = _strip_balanced_feat_brackets(text)
    m_inline = _FEAT_INLINE_RE.search(base)
    if m_inline:
        inline_credit = m_inline.group(1).strip()
        if inline_credit:
            feats.append(inline_credit)
        base = base[:m_inline.start()].strip()
    return base, feats


def _match_bare_art_tracks(
    unresolved: list[dict],
    known_existing: list[tuple[dict, int, bool]],
    artist_names: frozenset[str],
    existing_feats: dict[int, set[str]],
) -> dict[str, int]:
    """Match bare YouTube Music Art Track titles to existing songs on a non-shared channel."""
    song_has_plain: dict[int, bool] = {}
    base_sids: set[int] = set()
    exact_to_sids: dict[str, set[int]] = {}
    tokens_to_sids: dict[frozenset[str], set[int]] = {}
    norm_artist_names = {_finalize_title_key(name) for name in artist_names if name} - {""}

    song_hangul_cores: dict[int, set[str]] = {}
    for v, song_id, _ in known_existing:
        raw_title = normalize_text(v["title"])
        if not _EXISTING_VARIANT_ONLY_RE.search(raw_title):
            song_has_plain[song_id] = True
        else:
            song_has_plain.setdefault(song_id, False)

        keys: set[str] = set()
        norm = normalize_title(raw_title)
        if norm:
            keys.add(norm)
        raw_no_feat, _ = _strip_feat_credits(raw_title)
        norm_no_feat = normalize_title(raw_no_feat)
        if norm_no_feat:
            keys.add(norm_no_feat)

        song_keys: set[str] = set()
        core, is_ev, feat, _ = event_song_core(raw_title, artist_names=artist_names)
        if _is_base_upload(raw_title, is_ev, feat):
            base_sids.add(song_id)
        if core:
            song_keys.add(core)
        else:
            spans = _find_quoted_song_spans(raw_title)
            if len(spans) == 1:
                span_base, _ = _strip_feat_credits(spans[0][2])
                quoted_key = _finalize_title_key(span_base)
                if len(quoted_key) >= 2 and not _follows_listed_song(raw_title, spans[0][0]):
                    song_keys.add(quoted_key)
            elif norm_no_feat and not any(name in norm_no_feat for name in norm_artist_names):
                song_keys.add(norm_no_feat)
        for sk in list(song_keys):
            for hpart in _bilingual_script_parts(sk):
                if _HANGUL_CHAR_RE.search(hpart):
                    song_hangul_cores.setdefault(song_id, set()).add(hpart.replace(" ", ""))
            if _HANGUL_CHAR_RE.search(sk) and not _ASCII_LETTER_RE.search(sk):
                song_hangul_cores.setdefault(song_id, set()).add(sk.replace(" ", ""))
            song_keys.update(_bilingual_script_parts(sk))
        keys.update(song_keys)

        for key in keys:
            exact_to_sids.setdefault(key, set()).add(song_id)
            toks = frozenset(key.split())
            if len(toks) >= 2:
                tokens_to_sids.setdefault(toks, set()).add(song_id)

    def _strip_artist_brackets(text: str) -> str:
        if not norm_artist_names:
            return text
        return _BRACKET_RE.sub(
            lambda m: "" if _finalize_title_key(m.group(0)[1:-1]) in norm_artist_names else m.group(0),
            text,
        )

    matches: dict[str, int] = {}
    for v in unresolved:
        if _row_get(v, "video_kind") != "audio":
            continue
        raw_title = normalize_text(v["title"])
        if _ART_TRACK_BLOCKED_RE.search(raw_title):
            continue
        base, feats = _strip_feat_credits(raw_title)
        art_feat = _normalize_feat_credit(feats)
        is_variant = bool(_ART_TRACK_VOCAL_VARIANT_RE.search(raw_title))
        cleaned = _strip_artist_brackets(base)
        cleaned = _ART_TRACK_EXTRA_BRACKET_RE.sub(" ", cleaned)
        cleaned, _ = _preprocess_title(cleaned)
        while True:
            trimmed = _ART_TRACK_DASH_VARIANT_RE.sub("", cleaned).strip()
            if not trimmed or trimmed == cleaned:
                break
            cleaned = trimmed
        art_norm = _finalize_title_key(cleaned)
        if not art_norm:
            continue

        def _compatible(sids: set[int]) -> list[int]:
            plain = [sid for sid in sids if song_has_plain.get(sid)]
            if art_feat:
                feat_hits = [sid for sid in plain if art_feat in existing_feats.get(sid, set())]
                if feat_hits:
                    return _narrow_same_core_songs(feat_hits, art_feat, False, existing_feats, base_sids)
                if not is_variant:
                    return []
                return _narrow_same_core_songs(plain, None, False, existing_feats, base_sids)
            return _narrow_same_core_songs(plain, None, False, existing_feats, base_sids)

        exact_hits = _compatible(exact_to_sids.get(art_norm, set()))
        if len(exact_hits) == 1:
            matches[v["video_id"]] = exact_hits[0]
            continue
        if not exact_hits:
            art_tokens = frozenset(art_norm.split())
            if len(art_tokens) >= 2:
                token_hits = _compatible(tokens_to_sids.get(art_tokens, set()))
                if len(token_hits) == 1:
                    matches[v["video_id"]] = token_hits[0]
                    continue
            part_hits: set[int] = set()
            bilingual_parts = _bilingual_script_parts(art_norm)
            art_hangul = next((p.replace(" ", "") for p in bilingual_parts if _HANGUL_CHAR_RE.search(p)), "")
            for part in bilingual_parts:
                if part in ("intro", "outro", "interlude", "skit"):
                    continue
                for sid in _compatible(exact_to_sids.get(part, set())):
                    existing_h = song_hangul_cores.get(sid)
                    if art_hangul and existing_h and not any(
                        art_hangul in h or h in art_hangul for h in existing_h
                    ):
                        continue
                    part_hits.add(sid)
            if len(part_hits) == 1:
                matches[v["video_id"]] = next(iter(part_hits))
    return matches


def group_channel_videos(
    conn, channel_id: str, existing_videos: list, new_videos: list[dict],
    artist_patterns=(), artist_home_channels: dict[str, list[str] | str] | None = None,
    use_ai: bool = True, rejected_out: set[str] | None = None,
    primary_channel_id: str | None = None,
    video_anchor_channels: dict[str, str] | None = None,
    extra_candidate_channels: list[str] | set[str] | tuple[str, ...] | None = None,
    attach_only: bool = False,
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
    existing_plain_sids: set[int] = set()
    for v in existing_videos:
        song_id = v["song_id"]
        if song_id is None:
            continue
        if not _EXISTING_VARIANT_ONLY_RE.search(normalize_text(v["title"])):
            existing_plain_sids.add(song_id)
        key = _match_key(v["title"], artist_index)
        if key is not None:
            existing_by_key.setdefault(key, song_id)

    video_song_map: dict[str, int] = {}
    tier1_matched: list[tuple[dict, int]] = []
    unresolved = []
    for v in new_videos:
        song_id = _tier1_match(v, artist_index, existing_by_key, existing_plain_sids)
        if song_id is not None:
            video_song_map[v["video_id"]] = song_id
            tier1_matched.append((v, song_id))
        else:
            unresolved.append(v)

    scope_for_video, artist_names_for_scope, shared_channels = _build_event_core_context(
        conn, channel_id, primary_channel_id, artist_index,
        artist_home_channels, video_anchor_channels,
    )

    existing_studio_cores: set[tuple] = set()
    if unresolved and existing_videos:
        existing_all_event: dict[int, bool] = {}
        existing_has_core: dict[int, bool] = {}
        existing_feats: dict[int, set[str]] = {}
        existing_dash_lhs: dict[int, set[str]] = {}
        existing_studio_keys_by_sid: dict[int, set] = {}
        existing_base_sids: set[int] = set()
        existing_by_core: dict[tuple, set[int]] = {}
        existing_by_core_part: dict[tuple, set[int]] = {}
        known_existing = [
            (v, v["song_id"], False) for v in existing_videos if v["song_id"] is not None
        ] + [(v, sid, True) for v, sid in tier1_matched]
        for v, song_id, is_new in known_existing:
            scope = scope_for_video(v, is_new=is_new)
            artist_names = artist_names_for_scope(scope)
            core, is_ev, feat, dash_lhs = event_song_core(v["title"], artist_names=artist_names)
            existing_all_event[song_id] = existing_all_event.get(song_id, True) and is_ev
            if not is_ev:
                mkey = _match_key(v["title"], artist_index) or v["video_id"]
                existing_studio_keys_by_sid.setdefault(song_id, set()).add(mkey)
            if _is_base_upload(v["title"], is_ev, feat):
                existing_base_sids.add(song_id)
            if feat:
                existing_feats.setdefault(song_id, set()).add(feat)
            if dash_lhs:
                existing_dash_lhs.setdefault(song_id, set()).add(dash_lhs)
            if core is not None and scope is not None:
                existing_has_core[song_id] = True
                existing_by_core.setdefault((scope, core), set()).add(song_id)
                for part in _bilingual_script_parts(core):
                    existing_by_core_part.setdefault((scope, part), set()).add(song_id)

        existing_is_event_only = {
            sid: existing_all_event.get(sid, False) and existing_has_core.get(sid, False)
            for sid in existing_all_event
        }
        existing_studio_cores = {
            scoped_core
            for scoped_core, sids in existing_by_core.items()
            if any(not existing_is_event_only.get(sid, False) for sid in sids)
        }

        parsed_unresolved = []
        batch_studio_keys: dict[tuple, set] = {}
        for v in unresolved:
            scope = scope_for_video(v, is_new=True)
            artist_names = artist_names_for_scope(scope)
            core, is_ev, feat, dash_lhs = event_song_core(v["title"], artist_names=artist_names)
            parsed_unresolved.append((v, scope, core, is_ev, feat, dash_lhs))
            if core is not None and scope is not None and not is_ev:
                mkey = _match_key(v["title"], artist_index) or v["video_id"]
                batch_studio_keys.setdefault((scope, core), set()).add(mkey)

        still_unresolved = []
        newly_keyed = False
        for v, scope, core, is_ev, feat, dash_lhs in parsed_unresolved:
            matched_sid = None
            if core is not None and scope is not None:
                qualified = _has_version_qualifier(v["title"])
                candidates = existing_by_core.get((scope, core))
                if not candidates and is_ev:
                    part_candidates = existing_by_core_part.get((scope, core))
                    if part_candidates:
                        part_studio_sids = _narrow_same_core_songs(
                            [sid for sid in part_candidates if not existing_is_event_only.get(sid, False)],
                            feat, qualified, existing_feats, existing_base_sids,
                        )
                        if len(part_studio_sids) == 1:
                            candidates = {part_studio_sids[0]}
                if candidates:
                    studio_sids = [sid for sid in candidates if not existing_is_event_only.get(sid, False)]
                    event_sids = [sid for sid in candidates if existing_is_event_only.get(sid, False)]
                    existing_studio_keys = set().union(
                        *(existing_studio_keys_by_sid.get(sid, set()) for sid in studio_sids)
                    )
                    extra_batch_studio = batch_studio_keys.get((scope, core), set()) - existing_studio_keys
                    total_studio_count = len(studio_sids) + len(extra_batch_studio)
                    v_feats = {feat} if feat else set()
                    v_dash = {dash_lhs} if dash_lhs else set()
                    target = None
                    if is_ev and studio_sids:
                        if not extra_batch_studio:
                            named = _narrow_same_core_songs(
                                studio_sids, feat, qualified, existing_feats, existing_base_sids,
                            )
                            if len(named) == 1:
                                target = named[0]
                    elif is_ev:
                        if len(event_sids) == 1 and total_studio_count <= 1:
                            target = event_sids[0]
                    elif not studio_sids and len(event_sids) == 1 and total_studio_count == 1:
                        target = event_sids[0]
                    if (
                        target is not None
                        and event_core_compatible(v_feats, existing_feats.get(target, set()))
                        and event_only_dash_compatible([v_dash, existing_dash_lhs.get(target, set())])
                    ):
                        matched_sid = target
            if matched_sid is not None:
                video_song_map[v["video_id"]] = matched_sid
                mkey = _match_key(v["title"], artist_index)
                if mkey is not None and mkey not in existing_by_key:
                    existing_by_key[mkey] = matched_sid
                    newly_keyed = True
            else:
                still_unresolved.append(v)

        if newly_keyed and still_unresolved:
            final_unresolved = []
            for v in still_unresolved:
                song_id = _tier1_match(v, artist_index, existing_by_key, existing_plain_sids)
                if song_id is not None:
                    video_song_map[v["video_id"]] = song_id
                else:
                    final_unresolved.append(v)
            unresolved = final_unresolved
        else:
            unresolved = still_unresolved

        if (
            unresolved
            and not artist_index
            and channel_id not in shared_channels
            and any(_row_get(v, "video_kind") == "audio" for v in unresolved)
        ):
            channel_scope = scope_for_video(unresolved[0], is_new=True)
            # Each pass also matches against the Art Tracks earlier passes
            # placed, so one sync places what a rerun would.
            art_matches: dict[str, int] = {}
            while True:
                remaining = [v for v in unresolved if v["video_id"] not in art_matches]
                found = _match_bare_art_tracks(
                    remaining,
                    known_existing + [
                        (v, art_matches[v["video_id"]], True)
                        for v in unresolved if v["video_id"] in art_matches
                    ],
                    artist_names_for_scope(channel_scope),
                    existing_feats,
                )
                for v in remaining:
                    if v["video_id"] in found:
                        mkey = _match_key(v["title"], artist_index)
                        if mkey is not None:
                            existing_by_key.setdefault(mkey, found[v["video_id"]])
                for v in remaining:
                    if v["video_id"] not in found:
                        song_id = _tier1_match(v, artist_index, existing_by_key, existing_plain_sids)
                        if song_id is not None:
                            found[v["video_id"]] = song_id
                if not found:
                    break
                art_matches.update(found)
            if art_matches:
                video_song_map.update(art_matches)
                unresolved = [v for v in unresolved if v["video_id"] not in art_matches]

    if attach_only:
        if rejected_out is not None:
            rejected_out.update(v["video_id"] for v in unresolved)
        return video_song_map

    unmatched_art_tracks: list[dict] = []
    if not use_ai:
        unmatched_art_tracks = [v for v in unresolved if _row_get(v, "video_kind") == "audio"]
        if unmatched_art_tracks:
            unresolved = [v for v in unresolved if _row_get(v, "video_kind") != "audio"]

    if not unresolved:
        return video_song_map

    local_groups = _local_cluster(
        unresolved,
        artist_index,
        scope_for_video=lambda v: scope_for_video(v, is_new=True),
        artist_names_for_scope=artist_names_for_scope,
        existing_studio_cores=existing_studio_cores,
    )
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

    attach_only_ids = {
        v["video_id"] for v in new_videos if mv_filter.is_attach_only_stage(v["title"])
    }

    def _reject_attach_only(members: list[dict]) -> None:
        if rejected_out is not None:
            rejected_out.update(m["video_id"] for m in members)

    ai_available = use_ai and (call_gemini is not gemini_client.call_gemini or gemini_client.is_available())
    cluster_members: dict[str, list[dict]] = {}
    ai_items = []
    for v in singles:
        if v["video_id"] in attach_only_ids and not (existing_songs and ai_available):
            _reject_attach_only([v])
        else:
            ai_items.append(v)
    resolved: list[tuple[int | None, list[dict]]] = []
    if confident and existing_songs and ai_available:
        # Send one shortest-title representative per local cluster to tier 3
        # so multi-upload batches still match against existing songs and rejections.
        for members in confident:
            rep = min(members, key=lambda v: len(v["title"]))
            cluster_members[rep["video_id"]] = members
            ai_items.append(rep)
    else:
        for members in confident:
            if all(m["video_id"] in attach_only_ids for m in members):
                _reject_attach_only(members)
            else:
                resolved.append((None, members))

    # Checked before any chunking work: with no key there is nothing for the
    # AI tier to do, and building prompts only to discard them would cost a
    # pass over every remaining title plus a log line per chunk.
    chunks = chunked(ai_items) if ai_available else []
    if chunks:
        # Print progress even for a single chunk: a network call can retry
        # with growing backoff on a rate limit, and silence looks like a hang.
        print(f"    {len(ai_items)} title(s) need AI grouping ({len(chunks)} chunk(s))...")

    mintable_singles = [v for v in singles if v["video_id"] not in attach_only_ids]
    if mintable_singles and not chunks:
        if use_ai:
            # Gemini unavailable on a sync path: same outcome as a failed
            # call - leave song_id NULL so regroup (free tiers + CLI agent)
            # can finish without a decouple.
            print(f"    {len(mintable_singles)} title(s) left with song_id NULL "
                  f"(AI unavailable; run regroup to finish)")
        else:
            # Free-tiers-only (regroup): still mint singletons so later
            # channels in the same run can tier-1 against them (wikidata-
            # first ordering). Gemini is skipped; the CLI agent merges
            # any false splits afterward.
            print(f"    {len(mintable_singles)} title(s) minted as provisional songs "
                  f"(free tiers only; CLI agent will review)")
            resolved.extend((None, [v]) for v in mintable_singles)

    now = datetime.now().isoformat()

    def assign(groups):
        for song_id, members in groups:
            if song_id is None:
                if members and all(m["video_id"] in attach_only_ids for m in members):
                    _reject_attach_only(members)
                    continue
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
    if (
        unmatched_art_tracks
        and resolved
        and not artist_index
        and channel_id not in shared_channels
    ):
        newly_assigned = [
            (v, video_song_map[v["video_id"]], True)
            for _, members in resolved
            for v in members
            if v["video_id"] in video_song_map
        ]
        if newly_assigned:
            channel_scope = scope_for_video(unmatched_art_tracks[0], is_new=True)
            artist_names = artist_names_for_scope(channel_scope)
            new_feats: dict[int, set[str]] = {}
            for v, sid, _ in newly_assigned:
                _, _, feat, _ = event_song_core(v["title"], artist_names=artist_names)
                if feat:
                    new_feats.setdefault(sid, set()).add(feat)
            video_song_map.update(
                _match_bare_art_tracks(unmatched_art_tracks, newly_assigned, artist_names, new_feats)
            )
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
        requeued = False
        try:
            result = _ai_group_chunk(chunk, candidates, artist_index, label_existing_artists=len(anchors) != 1)
        except ResponseCutOff:
            if len(chunk) > MIN_SPLIT_SIZE:
                middle = len(chunk) // 2
                print(f"  [song_grouping] Gemini response cut off - splitting {len(chunk)} videos.")
                pending.appendleft(chunk[middle:])
                pending.appendleft(chunk[:middle])
                requeued = True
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
        elif not requeued:
            for video in chunk:
                expanded = cluster_members.get(video["video_id"], [video])
                if all(m["video_id"] in attach_only_ids for m in expanded):
                    _reject_attach_only(expanded)
        if processed % 5 == 0:
            print(f"      ...chunk {processed}/{processed + len(pending)}")

    return video_song_map
