"""
Clip window selection combining YouTube "most replayed" heatmap data, chapter
boundaries, and audio verification of the chosen 15-second song window.

YouTube's web player exposes per-segment replay intensity ("heat markers")
and chapter metadata in the watch-page player response that yt-dlp parses
as `info_dict["heatmap"]` and `info_dict["chapters"]`.
"""

import os
import re
import tempfile

import yt_dlp

from render import song_section, sponsorblock
from shared import config, shutdown, ytdlp_throttle


CLIP_DURATION  = 15.0
HEAT_THRESHOLD = 0.8
DEFAULT_START  = 60.0

# Exclude opening seconds so a logo bump or autoplay scrub-back marker never
# opens a clip on 00:00.
MIN_SECTION_START = 3.0

_TAIL_BUFFER_MIN_S = 15.0
_TAIL_BUFFER_RATIO = 0.10
_HEAT_ALIGNMENT_OFFSETS = (-1.0, 0.0, 1.0, 2.0, 3.0, 4.0)

_PROBE_AUDIO_FORMAT = "ba[abr<=96]/wa/ba"
_PROBE_AUDIO_SORT = "proto:m3u8,abr:64"

_NON_SONG_CHAPTER_RE = re.compile(
    r"\b(intro|prologue|story|drama|skit|interlude|outro|credits|ending|epilogue|behind|preview|teaser)\b",
    re.IGNORECASE,
)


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


def _fetch_watch_metadata(url):
    """Return `(heatmap, duration, chapters)` from the watch page."""
    cookie_options = {}
    info = {}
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
    return info.get("heatmap"), info.get("duration"), info.get("chapters")


def _fetch_heatmap(url):
    """Return the watch page's replay data and the video duration."""
    heatmap, duration, _ = _fetch_watch_metadata(url)
    return heatmap, duration


_ORIG_FETCH_HEATMAP = _fetch_heatmap


def _fetch_probe_audio(url, temp_dir):
    """Download a compact audio-only probe stream into `temp_dir` via yt-dlp."""
    out_template = os.path.join(temp_dir, "probe.%(ext)s")

    def _attempt(extra_args):
        return ytdlp_throttle.run_attempt(
            "-f", _PROBE_AUDIO_FORMAT,
            "-S", _PROBE_AUDIO_SORT,
            *extra_args,
            "--no-playlist",
            "--force-overwrites",
            "-o", out_template,
            url,
        )

    result, _ = ytdlp_throttle.run_with_fallback(
        _attempt,
        clients=ytdlp_throttle.download_fallback_clients,
        cookies=ytdlp_throttle.cookie_args,
    )
    if result.returncode != 0:
        return None
    try:
        entries = sorted(os.listdir(temp_dir))
    except OSError:
        return None
    for name in entries:
        if name.endswith((".part", ".ytdl")):
            continue
        candidate = os.path.join(temp_dir, name)
        if os.path.isfile(candidate) and os.path.getsize(candidate) > 0:
            return candidate
    return None


def _excluded_chapter_ranges(chapters, duration):
    """Extract `(start, end)` intervals for chapters labeled as non-song sections."""
    if not chapters:
        return []
    excluded = []
    for ch in chapters:
        title = (ch.get("title") or "").strip()
        if not title or not _NON_SONG_CHAPTER_RE.search(title):
            continue
        start = ch.get("start_time")
        end = ch.get("end_time")
        if start is None:
            continue
        if end is None:
            end = duration
        if end is not None and float(end) > float(start):
            excluded.append((float(start), float(end)))
    excluded.sort()
    return excluded


def _overlaps_excluded(start, end, excluded):
    return any(start < ex_end - 1e-6 and end > ex_start + 1e-6 for ex_start, ex_end in excluded)


def _usable_bounds(duration, clip_duration):
    """Compute `(min_start, usable_end)` keeping a tail guard off the video end."""
    if not duration or duration <= 0:
        return MIN_SECTION_START, None
    duration = float(duration)
    if duration <= clip_duration:
        return 0.0, duration
    min_start = MIN_SECTION_START if duration >= MIN_SECTION_START + clip_duration else 0.0
    tail_buffer = max(_TAIL_BUFFER_MIN_S, duration * _TAIL_BUFFER_RATIO)
    guarded_end = duration - tail_buffer
    usable_end = max(guarded_end, min(duration, min_start + clip_duration))
    return min_start, usable_end


def _hot_sections(heatmap):
    """Group consecutive heat markers with value >= HEAT_THRESHOLD into runs."""
    sections = []
    current = None
    for point in sorted(heatmap, key=lambda p: p["start_time"]):
        val = float(point["value"])
        if val >= HEAT_THRESHOLD:
            if current is None:
                current = {
                    "start_time": float(point["start_time"]),
                    "end_time": float(point["end_time"]),
                    "peak_value": val,
                    "_sum": val,
                    "_count": 1,
                }
            else:
                current["end_time"] = float(point["end_time"])
                current["peak_value"] = max(current["peak_value"], val)
                current["_sum"] += val
                current["_count"] += 1
        elif current is not None:
            current["mean_value"] = current.pop("_sum") / current.pop("_count")
            sections.append(current)
            current = None
    if current is not None:
        current["mean_value"] = current.pop("_sum") / current.pop("_count")
        sections.append(current)
    return sections


def _window_in_bounds(start, clip_duration, min_start, usable_end):
    end = start + clip_duration
    if start < min_start - 1e-6:
        return False
    if usable_end is not None and end > usable_end + 1e-6:
        return False
    return True


def _pick_passing_hot_section(
    profile, sections, clip_duration, min_start, max_end, excluded, *, allow_low_vocal=False,
):
    for section in sections:
        best_for_section = None
        for offset in _HEAT_ALIGNMENT_OFFSETS:
            start = section["start_time"] + offset
            end = start + clip_duration
            if not _window_in_bounds(start, clip_duration, min_start, max_end):
                continue
            if _overlaps_excluded(start, end, excluded):
                continue
            ev = song_section.score_song_window(
                profile, start, clip_duration=clip_duration, allow_low_vocal=allow_low_vocal,
            )
            if ev.passed and (best_for_section is None or ev.score > best_for_section[0]):
                best_for_section = (ev.score, start, end)
        if best_for_section is not None:
            return best_for_section[1], best_for_section[2]
    return None


def _pick_from_audio(profile, heatmap, clip_duration, min_start, usable_end, full_end, excluded):
    sections = []
    if heatmap:
        candidates = [p for p in heatmap if p["start_time"] >= min_start]
        sections = _hot_sections(candidates or heatmap)
        sections.sort(key=lambda s: (s["peak_value"], s["mean_value"]), reverse=True)

    has_wider_end = full_end is not None and (usable_end is None or full_end > usable_end + 1e-6)
    end_bounds = [usable_end]
    if has_wider_end:
        end_bounds.append(full_end)
    start_bounds = [min_start]
    if min_start > 0.0:
        start_bounds.append(0.0)
    search_pairs = [(lo, hi) for lo in start_bounds for hi in end_bounds]

    # Tier 1: full semantic, vocal, and RMS gate across search bounds.
    for lo, hi in search_pairs:
        if sections:
            picked = _pick_passing_hot_section(
                profile, sections, clip_duration, lo, hi, excluded, allow_low_vocal=False,
            )
            if picked is not None:
                return picked
        picked = song_section.pick_best_song_window(
            profile,
            clip_duration=clip_duration,
            min_start=lo,
            max_end=hi,
            excluded_ranges=excluded,
            step=1.0,
            require_pass=True,
            allow_low_vocal=False,
        )
        if picked is not None:
            return picked

    # Tier 2: relax only the track-relative vocal floor while keeping semantic
    # movie/SFX rejection and RMS continuity active.
    if profile.semantic is not None:
        for lo, hi in search_pairs:
            if sections:
                picked = _pick_passing_hot_section(
                    profile, sections, clip_duration, lo, hi, excluded, allow_low_vocal=True,
                )
                if picked is not None:
                    return picked
            picked = song_section.pick_best_song_window(
                profile,
                clip_duration=clip_duration,
                min_start=lo,
                max_end=hi,
                excluded_ranges=excluded,
                step=1.0,
                require_pass=True,
                allow_low_vocal=True,
            )
            if picked is not None:
                return picked

    # Tier 3: relaxed audio scoring outside excluded ranges.
    for lo, hi in search_pairs:
        picked = song_section.pick_best_song_window(
            profile,
            clip_duration=clip_duration,
            min_start=lo,
            max_end=hi,
            excluded_ranges=excluded,
            step=1.0,
            require_pass=False,
            allow_low_vocal=True,
        )
        if picked is not None:
            return picked

    # Tier 4: fall back to excluded ranges only when zero non-excluded windows fit.
    if excluded:
        last_resort_passes = [(True, False)]
        if profile.semantic is not None:
            last_resort_passes.append((True, True))
        last_resort_passes.append((False, True))
        for require_pass, allow_low_vocal in last_resort_passes:
            picked = song_section.pick_best_song_window(
                profile,
                clip_duration=clip_duration,
                min_start=0.0,
                max_end=full_end,
                excluded_ranges=(),
                step=1.0,
                require_pass=require_pass,
                allow_low_vocal=allow_low_vocal,
            )
            if picked is not None:
                return picked
    return None


def _clamp_window(start, clip_duration, min_start, usable_end):
    start = max(float(start), min_start)
    end = start + clip_duration
    if usable_end is not None and end > usable_end:
        end = usable_end
        start = max(end - clip_duration, min_start)
    return start, end


def _pick_fallback(heatmap, clip_duration, default_start, min_start, usable_end, full_end, excluded):
    has_wider_end = full_end is not None and (usable_end is None or full_end > usable_end + 1e-6)
    end_bounds = [usable_end]
    if has_wider_end:
        end_bounds.append(full_end)

    for bound in end_bounds:
        if heatmap:
            candidates = [
                p for p in heatmap
                if p["start_time"] >= min_start
                and not _overlaps_excluded(p["start_time"], p["start_time"] + clip_duration, excluded)
            ]
            sections = _hot_sections(candidates)
            sections.sort(key=lambda s: (s["peak_value"], s["mean_value"]), reverse=True)
            for section in sections:
                start = max(section["start_time"] - 1.0, min_start)
                end = start + clip_duration
                if _window_in_bounds(start, clip_duration, min_start, bound) and not _overlaps_excluded(start, end, excluded):
                    return start, end

            for point in sorted(candidates or heatmap, key=lambda p: p["value"], reverse=True):
                start, end = _clamp_window(point["start_time"] - 1.0, clip_duration, min_start, bound)
                if not _overlaps_excluded(start, end, excluded):
                    return start, end

        start, end = _clamp_window(default_start, clip_duration, min_start, bound)
        if not excluded or not _overlaps_excluded(start, end, excluded):
            return start, end

        if bound is not None:
            for lo in ([min_start, 0.0] if min_start > 0.0 else [min_start]):
                for t in song_section.candidate_window_starts(
                    lo, bound - clip_duration, clip_duration, excluded, step=1.0,
                ):
                    if not _overlaps_excluded(t, t + clip_duration, excluded):
                        return t, t + clip_duration
        else:
            cand = max(float(default_start), float(min_start))
            for ex_start, ex_end in sorted(excluded):
                if cand < ex_end - 1e-6 and cand + clip_duration > ex_start + 1e-6:
                    cand = max(cand, float(ex_end))
            return cand, cand + clip_duration

    return _clamp_window(default_start, clip_duration, min_start, usable_end)


def pick_clip(url, clip_duration=CLIP_DURATION, default_start=DEFAULT_START, extra_excluded=()):
    """
    Pick a `clip_duration`-second `(start, end)` song window in seconds for `url`.

    Fetches watch metadata (heatmap, duration, chapters) and downloads a small
    audio probe stream to verify that the selected window contains continuous
    music outside non-song chapters and end-of-video tails. Falls back cleanly
    to tail-guarded, chapter-filtered heatmap or clamped default selection when
    probe audio is unavailable.
    """
    try:
        if _fetch_heatmap is not _ORIG_FETCH_HEATMAP:
            heatmap, duration = _fetch_heatmap(url)
            chapters = None
        else:
            heatmap, duration, chapters = _fetch_watch_metadata(url)
    except Exception:
        heatmap, duration, chapters = None, None, None

    excluded = _excluded_chapter_ranges(chapters, duration)
    try:
        offtopic = sponsorblock.fetch_offtopic_segments(url, duration=duration)
    except Exception:
        offtopic = []
    excluded.extend(offtopic)
    for item in extra_excluded or ():
        start_ex, end_ex = float(item[0]), float(item[1])
        if end_ex > start_ex:
            excluded.append((start_ex, end_ex))
    if excluded:
        excluded.sort()

    profile = None
    with tempfile.TemporaryDirectory(prefix="sr_probe_") as temp_dir:
        try:
            probe_path = _fetch_probe_audio(url, temp_dir)
        except Exception:
            probe_path = None
        if probe_path:
            profile = song_section.analyze_audio(probe_path)

    effective_duration = duration
    if profile is not None:
        effective_duration = (
            min(float(duration), profile.duration) if duration else profile.duration
        )

    min_start, usable_end = _usable_bounds(effective_duration, clip_duration)

    if profile is not None:
        picked = _pick_from_audio(
            profile, heatmap, clip_duration, min_start, usable_end, effective_duration, excluded,
        )
        if picked is not None:
            return picked

    return _pick_fallback(
        heatmap, clip_duration, default_start, min_start, usable_end, effective_duration, excluded,
    )
