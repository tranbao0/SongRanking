"""
YouTube Data API v3 backend for metadata fetching and search.

Used automatically by pipeline.py when YOUTUBE_API_KEY is set in .env,
falling back to yt-dlp (metadata.py / search.py) when the key is absent.
Both backends expose batch_fetch_metadata() and search_kpop() with the
same shapes, so callers never branch on which one is active.

Everything here is written around one fact: quota is the scarce resource,
not time. A videos.list call costs the same single unit whether it
carries one ID or fifty, so requests are always packed to MAX_IDS_PER_
REQUEST; a search costs a hundred times as much as a list, which is why
discovery resolves channels by other means rather than searching per
artist. Unit costs are named constants below rather than magic numbers at
the call sites, so the expensive one is impossible to reach for by
accident.

Setup:
  pip install google-api-python-client python-dotenv
"""

import concurrent.futures
import json
import re
from datetime import date
from threading import Event

from googleapiclient.errors import HttpError

from shared import api_budget, config
from shared.dates import to_kst_date, today_kst
from shared.mv_filter import is_valid_mv

# Published quota costs. A search is 100x a list - the whole reason the
# registry is built from channel walks rather than per-artist searches.
UNITS_PER_LIST = 1
UNITS_PER_SEARCH = 100

# videos.list accepts this many IDs per call and bills the same one unit
# regardless, so a request is never sent narrower than it has to be.
MAX_IDS_PER_REQUEST = 50

_VIDEO_ID_RE = re.compile(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})")
_ISO_DURATION_RE = re.compile(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?")


_FALLBACK_REASONS = {
    "quotaExceeded", "dailyLimitExceeded", "rateLimitExceeded",
    "userRateLimitExceeded", "keyInvalid", "accessNotConfigured", "API_KEY_INVALID",
}


def _can_fallback(error: HttpError) -> bool:
    if error.resp.status not in (400, 403):
        return False
    try:
        details = json.loads(error.content)["error"]
        entries = details.get("errors", []) + details.get("details", [])
        return any(entry.get("reason") in _FALLBACK_REASONS for entry in entries)
    except (ValueError, TypeError, AttributeError, KeyError):
        return False


def get_client():
    """
    Build an API client. Callers that fan out across threads must each
    build their own: the underlying httplib2 transport isn't thread-safe,
    and sharing one silently corrupts concurrent responses.
    """
    from googleapiclient.discovery import build  # type: ignore

    api_key = config.youtube_api_key()
    if not api_key:
        raise EnvironmentError("YOUTUBE_API_KEY is not set. Add it to .env.")
    return build("youtube", "v3", developerKey=api_key)


def extract_video_id(url: str) -> str:
    """The 11-character video ID in a watch or youtu.be URL."""
    match = _VIDEO_ID_RE.search(url)
    if not match:
        raise ValueError(f"Cannot extract video ID from URL: {url}")
    return match.group(1)


def parse_iso_duration(duration_str: str) -> int:
    """ISO 8601 duration (PT1H2M3S) as whole seconds. Unparseable is 0."""
    match = _ISO_DURATION_RE.match(duration_str or "")
    if not match:
        return 0
    hours, minutes, seconds = (int(g or 0) for g in match.groups())
    return hours * 3600 + minutes * 60 + seconds


def chunked_ids(video_ids: list[str]) -> list[list[str]]:
    """Split IDs into the widest requests the API will accept."""
    return [
        video_ids[i:i + MAX_IDS_PER_REQUEST]
        for i in range(0, len(video_ids), MAX_IDS_PER_REQUEST)
    ]


def _published_date(item: dict) -> date:
    """
    An item's KST publish date, falling back to KST today when the field is
    missing or truncated - the alternative is raising on an otherwise
    usable video, and every consumer of this treats the date as
    presentational.
    """
    published = item.get("snippet", {}).get("publishedAt", "")
    if len(published) < 10:
        return today_kst()
    return to_kst_date(published)


PENDING_BROADCASTS = ("upcoming", "live")


def broadcast_pending(meta: dict) -> bool:
    """True while a Premiere or stream has not aired or is still airing."""
    return meta.get("live_broadcast") in PENDING_BROADCASTS


def _meta_from_item(item: dict) -> dict:
    """
    The metadata shape shared with the yt-dlp backend. `duration` is 0 for
    an item fetched without contentDetails in its `part` - present so
    catalog.py's MV-duration check can share this fetch (and its yt-dlp
    quota fallback) instead of running its own separate videos().list call.

    `tags` (the uploader's own creator-supplied keywords, empty if none)
    rides along on the same snippet already being requested here - no
    extra quota cost - so catalog.py can persist them for song_grouping's
    AI tier to use as extra context. Never used to decide a match itself:
    tags are unstructured and inconsistent across channels, so only the
    tier that applies judgment (not the free deterministic tiers) reads
    them - see song_grouping's module docstring.

    `live_broadcast` is the snippet's liveBroadcastContent: "upcoming" for a
    scheduled Premiere or stream, "live" while it airs, "none" otherwise.
    A scheduled Premiere reports a zero duration until it airs.
    """
    release_date = _published_date(item)
    snippet = item.get("snippet", {})
    return {
        "title":                    snippet.get("title", ""),
        "channel_id":               snippet.get("channelId") or "",
        "views":                    int(item["statistics"].get("viewCount", 0)),
        "duration":                 parse_iso_duration(item.get("contentDetails", {}).get("duration", "")),
        "release_year":             release_date.year,
        "release_date":             release_date.strftime("%Y.%m.%d"),
        "published_at":             snippet.get("publishedAt") or f"{release_date.isoformat()}T00:00:00Z",
        "years_on_chart":           max(1, today_kst().year - release_date.year + 1),
        "tags":                     snippet.get("tags", []),
        "description":              snippet.get("description", ""),
        "contains_synthetic_media": bool(item.get("status", {}).get("containsSyntheticMedia")),
        "live_broadcast":           snippet.get("liveBroadcastContent") or "none",
    }


def _search_result_from_item(item: dict) -> dict:
    """One search hit, in the shape search.py's yt-dlp backend returns."""
    video_id = item["id"]
    return {
        **_meta_from_item(item),
        "id":          video_id,
        "title":       item["snippet"]["title"],
        "uploader":    item["snippet"]["channelTitle"],
        "upload_date": item["snippet"].get("publishedAt", "")[:10],
        "url":         f"https://www.youtube.com/watch?v={video_id}",
    }


def batch_fetch_metadata(urls: list[str], max_workers: int = 10, on_result=None) -> dict[str, dict]:
    """
    Fetch metadata for many videos at once, returning {url: meta}. `meta`
    includes `duration` (seconds) alongside the view/release fields, so
    catalog.py's MV-duration check can share this fetch - and its yt-dlp
    quota fallback below - instead of running a separate videos().list
    call of its own.

    Packing IDs 50 to a request cuts quota use by up to 50x against
    fetching one at a time, and the packed requests are then run
    concurrently, so a 500-song list resolves in roughly one round trip
    rather than ten sequential ones.

    URLs with no extractable video ID, and videos that no longer exist,
    are simply absent from the result. Callers already treat a missing
    URL as "couldn't fetch, skip" (see chart_state.pre_fetch_all), so
    partial results degrade the same way a single dead video does.

    A chunk that's turned away by the quota guard is not treated the same
    as a dead video, though: its IDs are retried through yt-dlp (see
    shared.metadata, which returns the identical {url: meta} shape) once
    every chunk has had a chance to run, so a quota cutoff mid-batch
    degrades to "slower" rather than "silently missing" for the rest of
    that batch.

    If given, on_result(url, meta) is called as each video's metadata
    becomes available - once per completed 50-ID chunk on this path, and
    per-video on the yt-dlp fallback - so a caller can persist progress
    incrementally rather than only after the whole list resolves.
    """
    from shared import metadata as metadata_mod
    from shared.metadata import batch_fetch_metadata as ytdlp_batch_fetch_metadata

    metadata_mod.clear_last_lookup_errors()
    if not config.youtube_api_key():
        return ytdlp_batch_fetch_metadata(urls, max_workers=max_workers, on_result=on_result)

    api_blocked = Event()
    url_by_id: dict[str, str] = {}
    for url in urls:
        try:
            url_by_id[extract_video_id(url)] = url
        except ValueError:
            continue

    def _fetch(chunk: list[str]) -> list[dict] | None:
        if api_blocked.is_set():
            return None
        try:
            api_budget.record_youtube_units(UNITS_PER_LIST)
            response = get_client().videos().list(
                part="statistics,snippet,contentDetails,status", id=",".join(chunk),
            ).execute()
        except (api_budget.QuotaExceededError, EnvironmentError):
            api_blocked.set()
            return None
        except HttpError as error:
            if not _can_fallback(error):
                raise
            api_blocked.set()
            return None
        return response.get("items", [])

    chunks = chunked_ids(list(url_by_id))
    if not chunks:
        return {}

    total_chunks = len(chunks)
    # Only a large call needs a progress trickle - most calls resolve in a
    # handful of chunks well within a second.
    log_interval = max(1, total_chunks // 10)

    results: dict[str, dict] = {}
    fallback_ids: list[str] = []
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for chunk, items in zip(chunks, pool.map(_fetch, chunks)):
            if items is None:
                fallback_ids.extend(chunk)
            else:
                for item in items:
                    url = url_by_id[item["id"]]
                    meta = _meta_from_item(item)
                    results[url] = meta
                    if on_result:
                        on_result(url, meta)
            done += 1
            if total_chunks > 20 and done % log_interval == 0:
                print(f"  [youtube_api] ...{done}/{total_chunks} chunk(s) fetched")

    if fallback_ids:
        fallback_urls = [url_by_id[vid] for vid in fallback_ids]
        print(f"  [youtube_api] YouTube API unavailable after {len(results)} video(s) - "
              f"falling back to yt-dlp for the remaining {len(fallback_urls)}.")
        results.update(ytdlp_batch_fetch_metadata(fallback_urls, max_workers=max_workers, on_result=on_result))

    print(f"  [youtube_api] Fetched metadata for {len(results)}/{len(url_by_id)} video(s).")
    return results


def search_kpop(query: str, limit: int = 50, filter_mv: bool = True) -> list[dict]:
    """
    Search YouTube and return results sorted by view count, descending.
    Same shape as search.search_kpop(), so pipeline.py can use either.

    Two calls: search.list finds IDs (100 units), then one videos.list
    fetches the stats and durations for all of them (1 unit). Over-fetches
    when filtering, since MV filtering happens after the search and would
    otherwise return short. The API caps a search at 50 results.
    """
    from shared.search import search_kpop as ytdlp_search

    if config.youtube_api_key():
        try:
            return _search_with_api(query, limit, filter_mv)
        except (api_budget.QuotaExceededError, EnvironmentError):
            pass
        except HttpError as error:
            if not _can_fallback(error):
                raise

    print("  [youtube_api] YouTube API unavailable. Searching with yt-dlp.")
    return ytdlp_search(query, limit=limit, filter_mv=filter_mv)


def _search_with_api(query, limit, filter_mv):
    youtube = get_client()
    fetch_n = min(MAX_IDS_PER_REQUEST, limit * 2 if filter_mv else limit)

    api_budget.record_youtube_units(UNITS_PER_SEARCH)
    search_response = youtube.search().list(
        part="snippet", q=query, type="video", maxResults=fetch_n,
        videoCategoryId="10",  # Music
    ).execute()

    video_ids = [item["id"]["videoId"] for item in search_response.get("items", [])]
    if not video_ids:
        return []

    api_budget.record_youtube_units(UNITS_PER_LIST)
    details = youtube.videos().list(
        part="statistics,snippet,contentDetails,status", id=",".join(video_ids),
    ).execute()

    songs = [_search_result_from_item(item) for item in details.get("items", [])]

    if filter_mv:
        kept = [
            s for s in songs
            if not s.get("contains_synthetic_media")
            and is_valid_mv(
                s["title"], s["duration"],
                tags=s.get("tags"),
                description=s.get("description"),
            )
        ]
        if len(kept) != len(songs):
            print(f"  Filtered out {len(songs) - len(kept)} non-MV result(s) via YouTube API.")
        songs = kept

    songs.sort(key=lambda s: s["views"], reverse=True)
    return songs[:limit]
