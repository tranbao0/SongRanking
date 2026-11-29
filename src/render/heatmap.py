"""
YouTube "most replayed" heatmap detection, used to pick where a song's
clip starts instead of a fixed 00:01:00.

YouTube's own web player shows a heat graph under the scrubber built from
per-segment replay intensity ("heat markers") baked into the same watch-page
player response yt-dlp already parses for every other metadata field. yt-dlp
exposes it natively as info_dict["heatmap"] -- no separate/deprecated API
involved, and nothing to fall back to there.

The YouTube Data API v3 has no equivalent: it exposes no heatmap, retention,
or "most replayed" data at all (that's YouTube Analytics API territory, and
even that doesn't expose this specific signal for arbitrary third-party
videos). So there's no alternate official backend to wire up here regardless
of whether YOUTUBE_API_KEY is set -- this module always goes through yt-dlp.

yt-dlp's heatmap field is also always the raw per-segment marker list
(start_time/end_time/value, value normalized 0-1), never a pre-labeled list
of "most replayed" ranges -- YouTube doesn't publish it that way, so there's
no richer variant to prefer. Sections are derived here by grouping
consecutive markers whose value clears HEAT_THRESHOLD.
"""

import random

import yt_dlp

from shared import config, shutdown, ytdlp_throttle


CLIP_DURATION  = 20.0
HEAT_THRESHOLD = 0.8
DEFAULT_START  = 60.0

# A heat marker in these opening seconds is usually the logo/intro bump or
# an autoplay scrub-back artifact, not a real "most replayed" moment - and
# picking it verbatim (start_time - 1.0) can land the clip right on 00:00,
# which looks like a broken/empty cold open. Excluded from candidates
# entirely so a picked clip never opens that early, no matter how hot the
# marker is.
MIN_SECTION_START = 3.0


class _ExtractionLog:
    def __init__(self):
        self.messages = []

    def debug(self, message):
        pass

    def warning(self, message):
        self.messages.append(message)

    error = warning


def _extract_info(url, cookie_options):
    log = _ExtractionLog()
    extractor_args = {
        "youtube": {
            "player_client": ["web"],
            "player_skip": ["js"],
            "skip": ["dash", "hls"],
        },
    }
    base_url = config.ytdlp_pot_base_url()
    if base_url.rstrip("/") != config.DEFAULT_POT_BASE_URL:
        extractor_args["youtubepot-bgutilhttp"] = {"base_url": [base_url]}
    opts = {
        "quiet": True,
        "logger": log,
        "skip_download": True,
        "noplaylist": True,
        "ignore_no_formats_error": True,
        "js_runtimes": ytdlp_throttle.JS_RUNTIMES_OPT,
        "socket_timeout": min(30, config.ytdlp_download_attempt_timeout()),
        "extractor_args": extractor_args,
        **cookie_options,
    }
    ytdlp_throttle.throttle()
    if shutdown.requested():
        return {}, "Interrupted by user"
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False) or {}
    except (yt_dlp.utils.DownloadError, OSError) as error:
        info = {}
        log.error(str(error))
    return info, "\n".join(log.messages)


def _fetch_heatmap(url):
    """Return the watch page's replay data and the video duration."""
    cookie_options = {}
    for attempt in range(2):
        info, message = _extract_info(url, cookie_options)
        kind = ytdlp_throttle.classify_ytdlp_error(message, shutdown_requested=shutdown.requested())
        if kind is ytdlp_throttle.YtdlpErrorKind.RATE_LIMIT:
            ytdlp_throttle.note_rate_limit()
            break
        if (kind is not ytdlp_throttle.YtdlpErrorKind.BOT_OR_CLIENT
                or info.get("heatmap") or not ytdlp_throttle.is_bot_wall(message)):
            if info and kind is ytdlp_throttle.YtdlpErrorKind.BOT_OR_CLIENT:
                ytdlp_throttle.note_success()
            break
        if attempt == 0:
            if cookie_file := config.ytdlp_cookies_file():
                cookie_options = {"cookiefile": cookie_file}
            elif browser := config.ytdlp_cookies_browser():
                cookie_options = {"cookiesfrombrowser": (browser,)}
            else:
                break
    return info.get("heatmap"), info.get("duration")


def _hot_sections(heatmap):
    """Group consecutive heat markers with value >= HEAT_THRESHOLD into runs."""
    sections = []
    current = None
    for point in sorted(heatmap, key=lambda p: p["start_time"]):
        if point["value"] >= HEAT_THRESHOLD:
            if current is None:
                current = {"start_time": point["start_time"], "end_time": point["end_time"]}
            else:
                current["end_time"] = point["end_time"]
        elif current is not None:
            sections.append(current)
            current = None
    if current is not None:
        sections.append(current)
    return sections


def pick_clip(url, clip_duration=CLIP_DURATION, default_start=DEFAULT_START):
    """
    Pick a `clip_duration`-second (start, end) window in seconds to download
    for `url`.

    When a heatmap is available: prefers markers at or after
    MIN_SECTION_START (see its comment), collapsing them into hot sections
    (>= HEAT_THRESHOLD intensity) and rolling a dice among them if there's
    more than one, then starting the clip 1 second before that section
    begins rather than exactly on top of it. Falls back to the single
    hottest marker at or after MIN_SECTION_START if no section clears the
    threshold there. Only if the video's heat data is entirely confined to
    its opening seconds does it fall back further, to the hottest marker
    overall - still floored to MIN_SECTION_START so the clip never opens on
    00:00. `default_start` is reserved for when the video has no heatmap at
    all, or extraction fails outright - never as a substitute for real heat
    data just because it happened to cluster near the start.
    """
    try:
        heatmap, duration = _fetch_heatmap(url)
    except Exception:
        heatmap, duration = None, None

    if not heatmap:
        return default_start, default_start + clip_duration

    candidates = [p for p in heatmap if p["start_time"] >= MIN_SECTION_START]
    pool = candidates or heatmap

    sections = _hot_sections(pool)
    section = random.choice(sections) if sections else max(pool, key=lambda p: p["value"])

    start = max(section["start_time"] - 1.0, MIN_SECTION_START)
    end   = start + clip_duration
    if duration and end > duration:
        end   = duration
        start = max(end - clip_duration, MIN_SECTION_START)
    return start, end
