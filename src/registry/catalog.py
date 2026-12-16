"""
Per-channel video discovery: pulls each tracked channel's uploads via the
YouTube Data API, filters to official MVs with mv_filter, groups
same-song duplicates via song_grouping, and upserts survivors into the
`videos` table for snapshot.py to track. Filters and Gemini record
rejected uploads in `rejected_videos`. A video without a song_id remains
available for regrouping.

Steady-state runs are budget-aware and resumable:
  - A channel's uploads-playlist ID and current video count are fetched
    in one combined call (1 unit total). If the count hasn't changed
    since last sync, that's the entire cost for this channel - no
    pagination at all.
  - When something *has* changed, pagination stops as soon as it reaches
    a video already in `videos` or `rejected_videos` - the uploads
    playlist is newest-first, so anything after that point was already
    seen (and, if rejected, already judged) on a prior sync and doesn't
    need re-fetching.
  - Artist channels are processed before shared channels. Within each
    group, the oldest sync runs first. Each channel is committed separately
    so the next sync can resume after an interruption.

Channel/playlist listing has no substitute and simply stops the run on
quota exhaustion, relying on the resumability above - a channel caught
mid-listing isn't lost, just retried next run. Duration-checking is
different: it shares youtube_api.batch_fetch_metadata with snapshot.py's
view-count fetch, so a chunk the quota guard turns away falls back to
yt-dlp (see _fetch_video_details) instead of ending the run over what's
usually the smaller half of a channel's quota cost.

A channel tracked via discovery.py's manual-videos yaml (source
"manual_video") skips all of the above: it never lists a playlist, is
never MV-filtered, and is handled by _sync_manual_video_channel instead -
see that function's docstring.
"""

import hashlib
import json
import re
from datetime import date, datetime
from pathlib import Path

import requests

from registry import db, discovery, song_grouping
from shared import api_budget, metadata, mv_filter, shutdown, text_norm, youtube_api
from shared.dates import to_kst_date, today_kst
from shared.mv_filter import (
    MAX_DURATION,
    MIN_DURATION,
    is_attach_only_stage,
    is_blocked_title,
    is_valid_mv,
    video_kind,
)
from shared.text_norm import normalize_text
from shared.youtube_api import batch_fetch_metadata, chunked_ids, get_client

# How often (in pages) to print pagination progress for a large channel -
# without this, a channel with thousands of uploads walks silently for
# several minutes, which looks identical to a hang.
_PAGE_LOG_INTERVAL = 10

# Confirmed-artist names shorter than this are dropped from the matching
# roster. "I" and "N" are both genuinely Wikidata-confirmed kpop acts, but
# a one-character name matches the word "I" in any English title (296
# false matches on non-kpop channels in a real registry). Those two
# artists' own uploads are lost from shared channels as a result, which is
# the accepted cost of not mislabelling everything else as theirs.
_MIN_ARTIST_NAME_LENGTH = 2
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_INNERTUBE_BROWSE_URL = "https://www.youtube.com/youtubei/v1/browse?prettyPrint=false"
_INNERTUBE_CLIENT_CONTEXT = {
    "clientName": "WEB",
    "clientVersion": "2.20261201.00.00",
    "hl": "en",
    "gl": "US",
}
_INNERTUBE_HEADERS = {
    "Content-Type": "application/json",
    "Origin": "https://www.youtube.com",
    "User-Agent": "Mozilla/5.0",
}
_INNERTUBE_TIMEOUT = 20
_INNERTUBE_UPLOAD_THRESHOLD = 1000
# A truncated JSON body or an unrecognized continuation page is usually a
# one-off server hiccup, so the same request is sent again up to this many times.
_INNERTUBE_PAGE_ATTEMPTS = 3
# Uploads playlists list only a channel's newest 20,000 uploads.
_PLAYLIST_LISTING_CAP = 20_000
_INNERTUBE_PLAYLIST_CONTAINERS = (
    ("playlistVideoListRenderer", "contents"),
    ("appendContinuationItemsAction", "continuationItems"),
)
_DURATION_BADGE_RE = re.compile(r"^(\d+):(\d{2})(?::(\d{2}))?$")


def _validate_published_after(published_after: str | None) -> str | None:
    if published_after is None:
        return None
    if not isinstance(published_after, str) or not _ISO_DATE_RE.fullmatch(published_after):
        raise ValueError(f"published_after must use YYYY-MM-DD format, got {published_after!r}")
    date.fromisoformat(published_after)
    return published_after


def _channel_status(youtube, channel_id: str) -> tuple[str | None, int | None]:
    """
    One call returning both the uploads playlist ID and the channel's
    current public video count (1 unit total, instead of two separate
    1-unit calls) - used for the cheap unchanged-channel skip and, when
    something did change, to seed the paginated walk below.

    Single-channel fallback for _prefetch_channel_statuses: normal sync
    runs never call this directly (see sync_videos), only a channel whose
    batched chunk hit a transient, non-quota error during that prefetch.
    """
    response = youtube.channels().list(part="contentDetails,statistics", id=channel_id).execute()
    api_budget.record_youtube_units(1)
    return _status_from_item((response.get("items") or [None])[0])


def _status_from_item(item) -> tuple[str | None, int | None]:
    if item is None:
        return None, None
    playlist_id = item["contentDetails"]["relatedPlaylists"]["uploads"]
    count = item["statistics"].get("videoCount")
    return playlist_id, (int(count) if count is not None else None)


def _prefetch_channel_statuses(youtube, channel_ids: list[str]) -> dict[str, tuple[str | None, int | None]]:
    """
    Uploads-playlist ID + current video count for every channel_id, via
    channels().list's own id="a,b,c,...,50" batching - the same one unit
    per call regardless of ID count that videos.list already gets used
    for elsewhere (see youtube_api.py). A channel-by-channel loop calling
    _channel_status once per row costs one full unit per channel; this
    answers up to 50 at a time for that same one unit, so a run tracking
    ~600 channels spends ~12 units on status checks instead of ~600.

    Every ID gets an entry: (None, None) for one absent from a completed
    chunk's response (deleted/private channel - same as _channel_status's
    own empty-items case), or no entry at all for an ID whose chunk
    itself failed with something other than a quota error (rare -
    transient network blip). sync_videos falls back to _channel_status
    per-channel for exactly those missing IDs, so a blip during the
    prefetch never silently drops a channel for the whole run.

    A quota-exceeded error is NOT caught here - it propagates to
    sync_videos, because every remaining chunk and channel would fail the
    same way, so the whole run stops immediately.
    """
    statuses: dict[str, tuple[str | None, int | None]] = {}
    for chunk in chunked_ids(channel_ids):
        try:
            response = youtube.channels().list(part="contentDetails,statistics", id=",".join(chunk)).execute()
        except _HTTP_ERRORS as e:
            if _is_quota_error(e):
                raise
            print(f"  [catalog] Batched status check failed for {len(chunk)} channel(s) "
                  f"({e}) - will check them individually.")
            continue
        api_budget.record_youtube_units(1)
        found = {item["id"]: item for item in response.get("items", [])}
        for channel_id in chunk:
            statuses[channel_id] = _status_from_item(found.get(channel_id))
    return statuses


class _InnerTubeListingError(RuntimeError):
    """Raised when quota-free InnerTube listing fails so sync skips without Data API fallback."""


def _list_new_uploads(
    youtube,
    playlist_id: str,
    known_video_ids: set[str],
    *,
    published_after: str | None = None,
    stop_on_known: bool = True,
    innertube_channel_id: str | None = None,
    upload_count: int | None = None,
    outcome: dict | None = None,
) -> list[dict]:
    """
    List uploads not already in `known_video_ids`. When `innertube_channel_id`
    is passed, uses quota-free InnerTube playlist paging; otherwise paginates
    `playlistItems.list`.

    When `outcome` is passed, the walk records how it ended there:
    "examined" is the number of listed uploads, and "end" is "end" (the
    listing ran out, which includes YouTube's 20,000-upload cap), "cutoff"
    (an upload older than `published_after` that is not in
    `known_video_ids`, with its ID in "cutoff_video_id"), or "known"
    (stop_on_known reached a known upload, or the upload older than
    `published_after` is known).
    """
    published_after = _validate_published_after(published_after)
    if innertube_channel_id:
        return _list_uploads_innertube(
            innertube_channel_id, known_video_ids,
            stop_on_known=stop_on_known, upload_count=upload_count, outcome=outcome,
        )

    videos, page_token, page_num, examined, end, cutoff_id = [], None, 0, 0, "end", None
    while True:
        response = youtube.playlistItems().list(
            part="snippet", playlistId=playlist_id, maxResults=50, pageToken=page_token,
        ).execute()
        api_budget.record_youtube_units(1)
        page_num += 1
        if page_num % _PAGE_LOG_INTERVAL == 0:
            print(f"    ...page {page_num} ({len(videos)} new video(s) so far, still paginating)")

        stop = False
        for item in response.get("items", []):
            examined += 1
            snippet = item["snippet"]
            published_at = snippet["publishedAt"]
            video_id = snippet["resourceId"]["videoId"]
            if published_after is not None and published_at[:10] < published_after:
                stop = True
                if video_id in known_video_ids:
                    end = "known"
                else:
                    end, cutoff_id = "cutoff", video_id
                break
            if video_id in known_video_ids:
                if stop_on_known:
                    stop, end = True, "known"
                    break
                continue
            videos.append({
                "video_id":     video_id,
                "title":        snippet["title"],
                "published_at": published_at,
            })

        page_token = response.get("nextPageToken")
        if stop or not page_token:
            break
    if outcome is not None:
        outcome.update(examined=examined, end=end, cutoff_video_id=cutoff_id)
    return videos


def _parse_duration_badge(text: str | None) -> int | None:
    raw = (text or "").strip()
    if not raw:
        return None
    if raw.upper() == "SHORTS":
        return 0
    match = _DURATION_BADGE_RE.match(raw)
    if not match:
        return None
    first, second, third = match.groups()
    if third is not None:
        return int(first) * 3600 + int(second) * 60 + int(third)
    return int(first) * 60 + int(second)


def _extract_innertube_playlist_page(data: dict) -> tuple[list[dict], str | None, bool]:
    from registry.art_tracks import _walk_renderers

    items: list[dict] = []
    saw_video_node = False
    for lockup in _walk_renderers(data, "lockupViewModel"):
        saw_video_node = True
        vid = lockup.get("contentId")
        title = (
            ((lockup.get("metadata") or {}).get("lockupMetadataViewModel") or {})
            .get("title", {})
            .get("content", "")
        )
        if not vid or not title:
            continue
        duration = None
        for badge in _walk_renderers(lockup.get("contentImage"), "thumbnailBadgeViewModel"):
            parsed = _parse_duration_badge(badge.get("text"))
            if parsed is not None:
                duration = parsed
                break
        entry = {"video_id": vid, "title": title, "published_at": ""}
        if duration is not None:
            entry["duration"] = duration
        items.append(entry)

    if not items:
        for renderer in _walk_renderers(data, "playlistVideoRenderer"):
            saw_video_node = True
            vid = renderer.get("videoId")
            title_node = renderer.get("title") or {}
            title = title_node.get("simpleText") or "".join(
                run.get("text", "") for run in title_node.get("runs", []) if isinstance(run, dict)
            )
            if not vid or not title:
                continue
            entry = {"video_id": vid, "title": title, "published_at": ""}
            raw_len = renderer.get("lengthSeconds")
            # A scheduled Premiere lists a zero length until it airs.
            if raw_len is not None and str(raw_len).isdigit() and int(raw_len) > 0:
                entry["duration"] = int(raw_len)
            items.append(entry)

    tokens = [
        cmd.get("token")
        for cmd in _walk_renderers(data, "continuationCommand")
        if cmd.get("token")
    ]
    next_token = tokens[-1] if tokens else None
    if items:
        recognized = True
    elif next_token or saw_video_node:
        recognized = False
    else:
        # Only a genuinely empty playlist container is valid with zero parsed videos.
        found_container = False
        empty_containers = True
        for key, entries_key in _INNERTUBE_PLAYLIST_CONTAINERS:
            for container in _walk_renderers(data, key):
                found_container = True
                entries = container.get(entries_key)
                if entries is not None and (not isinstance(entries, list) or len(entries) > 0):
                    empty_containers = False
                    break
            if not empty_containers:
                break
        recognized = found_container and empty_containers
    return items, next_token, recognized


def _list_uploads_innertube(
    channel_id: str,
    known_video_ids: set[str],
    *,
    stop_on_known: bool = True,
    upload_count: int | None = None,
    outcome: dict | None = None,
) -> list[dict]:
    """
    Page a channel's long-form uploads playlist (VLUULF, fallback VLUU) via
    YouTube InnerTube at zero YouTube Data API quota cost. Raises
    _InnerTubeListingError on any failed, unrecognised, or interrupted walk.
    `upload_count` is the channel's total upload count, used to report a
    walk that reached the end of the listing without reaching every upload.
    `outcome` works as in _list_new_uploads and is filled only when the walk
    finishes. The long-form listing leaves out Shorts, so its end, not the
    upload count, marks the end of a channel's history.
    """
    if not channel_id.startswith("UC") or len(channel_id) < 3:
        raise _InnerTubeListingError("unsupported channel ID")
    suffix = channel_id[2:]
    browse_ids = (f"VLUULF{suffix}", f"VLUU{suffix}")

    def _post(session, payload: dict) -> dict:
        for attempt in range(1, _INNERTUBE_PAGE_ATTEMPTS + 1):
            try:
                response = session.post(
                    _INNERTUBE_BROWSE_URL,
                    json=payload,
                    headers=_INNERTUBE_HEADERS,
                    timeout=_INNERTUBE_TIMEOUT,
                )
                response.raise_for_status()
                data = response.json()
            except (requests.RequestException, ValueError, TypeError) as err:
                # requests' JSONDecodeError is both a RequestException and a ValueError.
                if isinstance(err, ValueError) and attempt < _INNERTUBE_PAGE_ATTEMPTS:
                    continue
                raise _InnerTubeListingError(f"browse request failed: {err}") from err
            if not isinstance(data, dict):
                raise _InnerTubeListingError("browse response is not a JSON object")
            return data

    videos: list[dict] = []
    with requests.Session() as session:
        page_items: list[dict] = []
        next_token: str | None = None
        recognized = False
        for browse_id in browse_ids:
            data = _post(session, {"context": {"client": _INNERTUBE_CLIENT_CONTEXT}, "browseId": browse_id})
            page_items, next_token, recognized = _extract_innertube_playlist_page(data)
            if page_items or next_token:
                break
        if not recognized:
            raise _InnerTubeListingError("unrecognized playlist response")

        page_num = 1
        listed = 0
        end = "end"
        while True:
            stop = False
            listed += len(page_items)
            for item in page_items:
                vid = item["video_id"]
                if vid in known_video_ids:
                    if stop_on_known:
                        stop, end = True, "known"
                        break
                    continue
                videos.append(item)

            if page_num % _PAGE_LOG_INTERVAL == 0:
                print(f"    ...InnerTube page {page_num} ({len(videos)} new video(s) so far)")

            if stop:
                break
            if not next_token:
                if upload_count is not None and upload_count > _PLAYLIST_LISTING_CAP:
                    print(
                        f"    listed {listed:,} of {upload_count:,} uploads "
                        f"(playlist listing stops at the newest {_PLAYLIST_LISTING_CAP:,})"
                    )
                break
            if shutdown.requested():
                raise _InnerTubeListingError("interrupted by shutdown")

            page_num += 1
            payload = {"context": {"client": _INNERTUBE_CLIENT_CONTEXT}, "continuation": next_token}
            for attempt in range(1, _INNERTUBE_PAGE_ATTEMPTS + 1):
                page_items, next_token, page_recognized = _extract_innertube_playlist_page(_post(session, payload))
                if page_recognized:
                    break
                if attempt == _INNERTUBE_PAGE_ATTEMPTS:
                    raise _InnerTubeListingError(f"unrecognized continuation response on page {page_num}")

    if outcome is not None:
        outcome.update(examined=listed, end=end)
    return videos


def _fetch_video_details(youtube, video_ids: list[str]) -> dict[str, dict]:
    """
    {video_id: {"duration": seconds, "tags": [...], "contains_synthetic_media": bool,
    "description": str, "live_broadcast": str, "published_at": str}} via youtube_api.batch_fetch_metadata -
    the same chunked, concurrently-fetched call snapshot.py uses for view counts.
    Sharing it means a chunk turned away by the quota guard falls back to yt-dlp
    (bot-detection-paced - see metadata.py's _throttle) instead of this step
    ending the whole channel loop the moment quota runs out. `youtube` is
    unused because batch_fetch_metadata builds its own per-thread client.
    Duration, tags, description, published_at, live-broadcast state, and
    synthetic-media status ride along on the same metadata fetch at no extra
    quota cost.
    """
    if not video_ids:
        return {}
    url_by_id = {vid: f"https://www.youtube.com/watch?v={vid}" for vid in video_ids}
    fetched = batch_fetch_metadata(list(url_by_id.values()))
    result: dict[str, dict] = {}
    for vid, url in url_by_id.items():
        if url not in fetched:
            continue
        item = fetched[url]
        entry = {
            "duration": item["duration"],
            "tags": item.get("tags", []),
            "contains_synthetic_media": bool(item.get("contains_synthetic_media")),
            "description": item.get("description") or "",
            "live_broadcast": item.get("live_broadcast") or "none",
        }
        if item.get("published_at"):
            entry["published_at"] = item["published_at"]
        result[vid] = entry
    return result


# Holds are bounded by upload age so a cancelled Premiere, a standing
# stream or a finished upload stuck at zero duration never stalls a
# channel: a Premiere or stream holds for two weeks after its watch page
# goes up, and a zero duration only while YouTube may still be processing
# a new upload. Anything older is judged as it is.
_PENDING_HOLD_DAYS = 14
_ZERO_DURATION_HOLD_DAYS = 1


def _is_scheduled(detail: dict) -> bool:
    """
    True for a recent upload that has not aired yet or is airing now. A
    scheduled Premiere sits in the uploads playlist with a zero duration
    until it airs, so judging it before then would reject a real MV for
    being too short.
    """
    try:
        age_days = (today_kst() - to_kst_date(detail.get("published_at") or "")).days
    except ValueError:
        return False
    if youtube_api.broadcast_pending(detail):
        return age_days <= _PENDING_HOLD_DAYS
    return not detail.get("duration") and age_days <= _ZERO_DURATION_HOLD_DAYS


# A song is recorded against its artist's own channel when one is known,
# even though the video that created it may sit on an aggregator or
# broadcast channel that happened to upload it first (see song_grouping's
# artist_home_channels). Matching only on videos.channel_id would never
# find those, so the artist's own upload of the same song would start a
# second song rather than joining the existing one - and on a bootstrap
# the aggregators are exactly the channels that get catalogued first,
# since a distributor's back catalogue dwarfs any single artist's.
# song_channel_id (the anchor) rides along so song_grouping can tell which
# artist each candidate song belongs to without re-parsing its title -
# an artist's own upload is often just the song name, with the artist
# nowhere in the text.
_EXISTING_VIDEOS_SQL = """
    SELECT v.video_id, v.title, v.url, v.published_at, v.discovered_at, v.song_id,
           s.channel_id AS song_channel_id
    FROM videos v
    LEFT JOIN songs s ON s.song_id = v.song_id
    WHERE v.channel_id = :channel_id
    UNION
    SELECT v.video_id, v.title, v.url, v.published_at, v.discovered_at, v.song_id,
           s.channel_id
    FROM videos v
    JOIN songs s ON s.song_id = v.song_id
    WHERE s.channel_id = :channel_id
"""


try:
    from googleapiclient.errors import HttpError  # type: ignore
    _HTTP_ERRORS: tuple = (HttpError,)
except ImportError:  # googleapiclient is only needed for the API backend
    _HTTP_ERRORS = ()

# YouTube reasons meaning the day's quota is gone. Every remaining channel
# would fail the same way, so the run stops rather than burning through
# 600-odd channels logging the same error - and stopping leaves the
# already-committed ones to be skipped cheaply on the next run.
_QUOTA_REASONS = {"quotaExceeded", "dailyLimitExceeded", "rateLimitExceeded", "userRateLimitExceeded"}


def _is_quota_error(error) -> bool:
    reason = ""
    for detail in getattr(error, "error_details", None) or []:
        if isinstance(detail, dict):
            reason = detail.get("reason", "") or reason
    if not reason:
        reason = str(error)
    return any(r in reason for r in _QUOTA_REASONS)


def _mark_synced(conn, channel_id: str, **columns) -> None:
    """
    Record that this channel is done for now. Storing the count is what
    makes the next run cost one unit for it instead of a full walk.
    """
    columns = {"last_catalog_sync": datetime.now().isoformat(), **columns}
    conn.execute(
        f"UPDATE channels SET {', '.join(f'{name} = ?' for name in columns)} WHERE channel_id = ?",
        (*columns.values(), channel_id),
    )
    conn.commit()


def _existing_videos(conn, channel_id: str) -> list:
    """
    Everything a new upload on `channel_id` should be matched against:
    that channel's own videos, plus any video belonging to a song already
    anchored to it. UNION rather than UNION ALL, so a video that satisfies
    both halves is offered once.
    """
    return conn.execute(_EXISTING_VIDEOS_SQL, {"channel_id": channel_id}).fetchall()


def _rejected_video_ids(conn, channel_id: str) -> set[str]:
    """Find rejected uploads that sync has already seen."""
    return {
        r["video_id"]
        for r in conn.execute("SELECT video_id FROM rejected_videos WHERE channel_id = ?", (channel_id,))
    }


def _existing_db_video_ids(conn, video_ids: list[str]) -> set[str]:
    """Return video IDs already present in `videos` under any channel."""
    if not video_ids:
        return set()
    found: set[str] = set()
    for i in range(0, len(video_ids), 500):
        chunk = video_ids[i:i + 500]
        placeholders = ",".join("?" for _ in chunk)
        found.update(
            r["video_id"]
            for r in conn.execute(
                f"SELECT video_id FROM videos WHERE video_id IN ({placeholders})", chunk,
            )
        )
    return found


def _songs_with_uploads(conn, video_ids) -> set[int]:
    """Song IDs that hold any of `video_ids`."""
    if not video_ids:
        return set()
    placeholders = ",".join("?" for _ in video_ids)
    return {
        r[0] for r in conn.execute(
            f"SELECT DISTINCT song_id FROM videos WHERE song_id IS NOT NULL AND video_id IN ({placeholders})",
            list(video_ids),
        )
    }


def _confirmed_artists(conn):
    """Build genre-specific artist patterns and rank each artist's channels."""
    rows = conn.execute("""
        SELECT genre, display_name, channel_id, native_names
        FROM channels c
        WHERE is_shared = 0 AND source IN ('wikidata', 'manual')
        ORDER BY (SELECT COUNT(*) FROM videos v WHERE v.channel_id = c.channel_id) DESC,
                 channel_id ASC
    """)
    channels_by_genre = {}
    native_targets_by_genre = {}
    for row in rows:
        name = normalize_text(row["display_name"]).strip()
        if len(name) >= _MIN_ARTIST_NAME_LENGTH:
            artists = channels_by_genre.setdefault(row["genre"], {})
            artists.setdefault(name, []).append(row["channel_id"])
            native_targets = native_targets_by_genre.setdefault(row["genre"], {})
            for native in json.loads(row["native_names"] or "[]"):
                native_targets.setdefault(normalize_text(native).strip(), set()).add(name.lower())
    aliases_by_genre = {}
    match_terms_by_genre = {}
    performer_only_by_genre = {}
    native_latin_by_genre = {}
    for genre, artists in channels_by_genre.items():
        by_lower = {name.lower(): homes for name, homes in artists.items()}
        genre_aliases = set()
        genre_terms = {}
        genre_performer_only = set()
        act_names = [(name, homes[0]) for name, homes in artists.items()]
        for entry in discovery.artist_aliases(genre):
            raw_alias, raw_target, raw_terms = entry[:3]
            performer_only = bool(entry[3]) if len(entry) > 3 else False
            alias = normalize_text(raw_alias).strip()
            target = normalize_text(raw_target).strip()
            if not alias or (len(alias) < _MIN_ARTIST_NAME_LENGTH and not performer_only) or alias.lower() in by_lower:
                continue
            homes = by_lower.get(target.lower())
            if homes:
                terms = tuple(normalize_text(term) for term in raw_terms) if raw_terms else None
                artists[alias] = homes
                by_lower[alias.lower()] = homes
                genre_aliases.add(alias)
                genre_terms[alias] = terms
                if performer_only:
                    genre_performer_only.add(alias)
                act_names.extend((name, homes[0]) for name in (alias, *(terms or ())))
        native_targets = native_targets_by_genre.get(genre, {})
        claims, names_by_act, act_of = _act_name_claims(genre, act_names, native_targets, by_lower)
        genre_native_latin = {}
        for native, targets in native_targets.items():
            # A name several acts use (one Wikidata label, another act's alias or member
            # spelling, an excluded artist) would resolve by load order, so it is left out.
            if (
                len(native) < _MIN_ARTIST_NAME_LENGTH
                or len(targets) != 1
                or native.lower() in by_lower
                or len(claims.get(song_grouping.name_key(native), ())) != 1
            ):
                continue
            # Wikidata labels include common words (아이들, 여자친구, 하이라이트), so a native
            # name matches only as the performer credit, alone or as a gloss ("ENHYPEN (엔하이픈)").
            homes = by_lower[next(iter(targets))]
            artists[native] = homes
            by_lower[native.lower()] = homes
            genre_aliases.add(native)
            genre_terms[native] = (native,)
            genre_performer_only.add(native)
            genre_native_latin[native] = tuple(sorted(
                name for name in names_by_act.get(act_of[homes[0]], ()) if _LATIN_LETTER_RE.search(name)
            ))
        aliases_by_genre[genre] = genre_aliases
        match_terms_by_genre[genre] = genre_terms
        performer_only_by_genre[genre] = genre_performer_only
        native_latin_by_genre[genre] = genre_native_latin
    patterns = {
        genre: song_grouping.ArtistPatterns(
            [
                (name, song_grouping.artist_pattern(name, match_terms_by_genre.get(genre, {}).get(name)))
                for name in artists
            ],
            aliases=aliases_by_genre.get(genre, ()),
            match_terms=match_terms_by_genre.get(genre, {}),
            performer_only_aliases=performer_only_by_genre.get(genre, ()),
            native_latin=native_latin_by_genre.get(genre, {}),
        )
        for genre, artists in channels_by_genre.items()
    }
    return patterns, channels_by_genre


def _act_name_claims(genre, act_names, native_targets, by_lower):
    """
    Which acts use each name, by name key, every name of each act, and the
    act each home channel belongs to.

    An act is its first home channel, or the canonical name of an act_types
    entry or excluded artist. Tracked names, curated aliases and Wikidata
    native names claim for their own act. The spellings of one act_types
    entry without an anchor are one act, so an entry that names tracked acts
    joins them ("BBGIRLS": BB Girls, Brave Girls). A member act or an excluded
    artist is its own act even when it shares a stage name with a tracked act
    (BTS member "Jin" is not the tracked "JIN" of Lovelyz).
    """
    parent: dict[object, object] = {}

    def find(act):
        while parent.get(act, act) != act:
            act = parent[act]
        return act

    entries = [[(name, act)] for name, act in act_names]
    entries += [
        [(native, by_lower[target][0]) for target in targets]
        for native, targets in native_targets.items()
    ]
    tracked: dict[str, set] = {}
    for name, act in act_names:
        tracked.setdefault(song_grouping.name_key(name), set()).add(act)
    outside = [
        ((canon, *terms), ("act", canon.lower()), anchor is None)
        for canon, anchor, terms, _performer_only, _act_type in discovery.act_classifier_aliases(genre)
    ] + [
        ((name, *terms), ("excluded", name.lower()), False)
        for name, terms in discovery.excluded_artists(genre)
    ]
    for raw_names, own, joins_tracked in outside:
        names = [normalize_text(name).strip() for name in raw_names]
        if joins_tracked:
            for name in names:
                for act in tracked.get(song_grouping.name_key(name), ()):
                    parent[find(act)] = find(own)
        entries.append([(name, own) for name in names])

    claims: dict[str, set] = {}
    names_by_act: dict[object, set[str]] = {}
    for entry in entries:
        for name, act in entry:
            key = song_grouping.name_key(name)
            if key:
                claims.setdefault(key, set()).add(find(act))
                names_by_act.setdefault(find(act), set()).add(name)
    act_of = {act: find(act) for _, act in act_names}
    return claims, names_by_act, act_of


def _confirmed_artist_digest(patterns) -> str:
    aliases = getattr(patterns, "aliases", frozenset())
    performer_only = getattr(patterns, "performer_only_aliases", frozenset())
    match_terms = getattr(patterns, "match_terms", {})
    native_latin = getattr(patterns, "native_latin", {})
    by_name = {}
    for name, _ in patterns:
        terms = match_terms.get(name)
        by_name[name] = (
            name,
            name in aliases,
            name in performer_only,
            list(terms) if terms else None,
        )
        if name in native_latin:
            by_name[name] += (list(native_latin[name]),)
    entries = [by_name[name] for name in sorted(by_name)]
    payload = json.dumps(entries, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _excluded_artist_index(genre: str):
    entries = []
    for raw_name, raw_terms in discovery.excluded_artists(genre):
        name = normalize_text(raw_name).strip()
        terms = tuple(
            term for term in (normalize_text(t).strip() for t in raw_terms) if term
        )
        if name and terms:
            entries.append((name, terms))
    if not entries:
        return song_grouping.build_artist_index([])
    # Mark names as aliases so _ArtistIndex indexes multi-script match_terms for match_performer().
    patterns = song_grouping.ArtistPatterns(
        [(name, song_grouping.artist_pattern(name, terms)) for name, terms in entries],
        aliases={name for name, _ in entries},
        match_terms={name: terms for name, terms in entries},
    )
    return song_grouping.build_artist_index(patterns)


def _credited_artist(
    titles, anchor_channel_id: str, artist_index, artist_channels, art_track_channels=(),
) -> str | None:
    """
    The other tracked artist a song on an artist channel belongs to: every
    title that names a performer names the same artist, and that artist's
    own channels do not include the song's anchor. A solo release uploaded
    to the group's channel ("MEMBER - 'Song' M/V") resolves to the member.
    A title that also names an act of the anchor's channel is that act's
    cover ("OTHER GROUP 'Song' Dance Stage | ANCHOR Performance"), and an
    Art Track belongs to the artist whose channel hosts it, so a song with
    either does not resolve to another artist.
    """
    performers = {artist_index.match_performer(title, strict=True) for title in titles if title} - {None}
    if not performers or any(name not in artist_channels for name in performers):
        return None
    if len({artist_channels[name][0] for name in performers}) != 1:
        return None
    artist = min(performers)
    homes = artist_channels[artist]
    if anchor_channel_id in homes:
        return None
    if any(channel_id not in homes for channel_id in art_track_channels):
        return None
    anchor_names = {
        name for name, name_homes in artist_channels.items()
        if anchor_channel_id in name_homes
        and not any(song_grouping.artist_pattern(name).search(performer) for performer in performers)
    }
    if any(artist_index.mentioned(title, anchor_names) for title in titles if title):
        return None
    return artist


def _credited_song_videos(conn, genre: str, artist_index, artist_channels) -> list[tuple[str, object]]:
    """(artist, video) for each video of a song on an artist channel that credits another tracked artist."""
    rows = conn.execute(
        """
        SELECT v.video_id, v.title, v.url, v.published_at, v.discovered_at, v.song_id,
               v.channel_id, v.video_kind, s.channel_id AS song_channel_id, s.canonical_title
        FROM songs s
        JOIN channels c ON c.channel_id = s.channel_id
        JOIN videos v ON v.song_id = s.song_id
        WHERE c.genre = ? AND c.is_shared = 0 AND c.source != 'manual_video'
        """,
        (genre,),
    ).fetchall()
    by_song: dict[int, list] = {}
    for row in rows:
        by_song.setdefault(row["song_id"], []).append(row)
    credited = []
    for members in by_song.values():
        artist = _credited_artist(
            [members[0]["canonical_title"], *(m["title"] for m in members)],
            members[0]["song_channel_id"], artist_index, artist_channels,
            [m["channel_id"] for m in members if m["video_kind"] == "audio"],
        )
        if artist is not None:
            credited.extend((artist, m) for m in members)
    return credited


def _grouping_context(conn, row, videos, artist_index, artist_channels, own_videos):
    """
    Split `videos` into batches, each with the existing videos it is matched
    against, and return them with the number of other channels checked and
    the channel new songs anchor to. On a shared channel one batch sees this
    channel's videos and the channels of every artist its titles mention. On
    an artist channel each title is matched only within one artist: the
    tracked artist it credits, else this channel's artist. That artist's
    batch sees the songs of that artist on this channel, on its home
    channels, and on other artist channels that credit it, and never
    another artist's song, so a member's solo song on the group's channel
    and on the member's own channel stays one song while another artist's
    same-titled song or cover stays apart. A song that holds uploads of
    this channel also belongs to every artist whose batch one of those
    uploads would join as a new upload, so the next upload of that song
    always reaches it.
    """
    channel_id = row["channel_id"]
    home_ids = artist_channels.get(normalize_text(row["display_name"]).strip(), []) if not row["is_shared"] else []
    if channel_id not in home_ids:
        home_ids = []
    host = home_ids[0] if home_ids else channel_id
    homes_by_owner = {homes[0]: homes for homes in artist_channels.values()}
    by_credit = artist_index and not row["is_shared"]

    def upload_owner(title, video_kind):
        artist = _credited_artist(
            [title], channel_id, artist_index, artist_channels,
            [channel_id] if video_kind == "audio" else (),
        ) if by_credit else None
        return artist_channels[artist][0] if artist is not None else host

    batches: dict[str, list] = {}
    for video in videos:
        batches.setdefault(upload_owner(video["title"], video.get("video_kind")), []).append(video)
    mentioned = set()
    if row["is_shared"]:
        for video in videos:
            mentioned.update(artist_channels.get(artist_index.match(video["title"]), []))
    credited = _credited_song_videos(conn, row["genre"], artist_index, artist_channels) if by_credit and videos else []
    credit_owner = {video["video_id"]: artist_channels[artist][0] for artist, video in credited}
    channel_owner = {channel: homes[0] for homes in artist_channels.values() for channel in homes}
    upload_owners: dict[int, set] = {}
    if by_credit and videos:
        for video in conn.execute(
            "SELECT title, song_id, video_kind FROM videos WHERE channel_id = ? AND song_id IS NOT NULL",
            (channel_id,),
        ):
            upload_owners.setdefault(video["song_id"], set()).add(upload_owner(video["title"], video["video_kind"]))

    result = []
    checked = set()
    for owner, batch in batches.items():
        related = (set(homes_by_owner.get(owner, home_ids)) | mentioned) - {channel_id}
        checked |= related
        pool = list(own_videos)
        for related_id in sorted(related):
            pool.extend(_existing_videos(conn, related_id))
        pool.extend(video for _, video in credited)
        existing = {}
        for video in pool:
            song_channel = video["song_channel_id"]
            song_owner = credit_owner.get(video["video_id"], channel_owner.get(song_channel, host))
            if not by_credit or song_owner == owner or owner in upload_owners.get(video["song_id"], ()):
                existing.setdefault(video["video_id"], video)
        result.append((batch, list(existing.values())))
    return result, len(checked), host


def _prefilter_uploads(
    row,
    uploads: list[dict],
    shared_index,
    excluded_index,
    *,
    log_unconfirmed: bool = False,
    attach_only: bool = False,
    excluded_ids: frozenset[str] = frozenset(),
) -> tuple[list[dict], list[dict]]:
    channel_name = row["display_name"]
    blocked = []
    candidates = []
    for upload in uploads:
        if upload["video_id"] in excluded_ids:
            blocked.append({**upload, "reason": "metadata"})
        elif is_blocked_title(upload["title"], channel_name=channel_name, attach_only=attach_only):
            blocked.append({**upload, "reason": "title"})
        else:
            candidates.append(upload)

    if row["is_shared"] and excluded_index:
        kept = []
        for upload in candidates:
            if excluded_index.match_performer(upload["title"]) is not None:
                blocked.append({**upload, "reason": "title"})
            else:
                kept.append(upload)
        candidates = kept

    if row["is_shared"] and row["require_confirmed_artist"]:
        before = len(candidates)
        candidates = [v for v in candidates if shared_index.match(v["title"]) is not None]
        if log_unconfirmed and len(candidates) != before:
            print(f"    filtered {before - len(candidates)} video(s) not matching a "
                  f"confirmed {row['genre']} artist on the shared channel")
    return candidates, blocked


def _upsert_row(conn, row: dict, video_kind: str | None) -> None:
    db.upsert_video(
        conn, row["video_id"], row["channel_id"], row["title"], row["url"], row["published_at"],
        row["discovered_at"], song_id=row["song_id"], tags=row.get("tags"), video_kind=video_kind,
    )


def _upsert_grouped_uploads(conn, channel_id, videos, song_map, ai_rejected, rejected):
    rows = [
        {**v, "channel_id": channel_id, "song_id": song_map.get(v["video_id"])}
        for v in videos if v["video_id"] not in ai_rejected
    ]
    for row in rows:
        _upsert_row(conn, row, row.get("video_kind"))
    checked_at = datetime.now().isoformat()
    rejected_uploads = [
        (v["video_id"], channel_id, normalize_text(v["title"]), checked_at, v.get("reason"))
        for v in rejected
    ] + [
        (v["video_id"], channel_id, normalize_text(v["title"]), checked_at, "grouping")
        for v in videos if v["video_id"] in ai_rejected
    ]
    conn.executemany(
        """
        INSERT INTO rejected_videos (video_id, channel_id, title, checked_at, reason)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(video_id) DO UPDATE SET
            title=excluded.title,
            checked_at=excluded.checked_at,
            reason=COALESCE(excluded.reason, rejected_videos.reason)
        """,
        rejected_uploads,
    )
    return len(rows), sum(row["song_id"] is None for row in rows), len(rejected_uploads)


def _video_url(video_id: str) -> str:
    return f"https://www.youtube.com/watch?v={video_id}"


def _new_video(video_id: str, title: str, published_at: str, today: str, tags, attach_only: bool = False) -> dict:
    entry = {
        "video_id":      video_id,
        "title":         title,
        "url":           _video_url(video_id),
        "published_at":  published_at,
        "discovered_at": today,
        "tags":          json.dumps(tags),
    }
    if attach_only:
        kind = video_kind(title, attach_only=True)
        if kind not in ("audio", "other"):
            entry["video_kind"] = kind
    return entry


def _manual_video_channel_ids(conn, genre: str) -> list[str]:
    return [
        r["channel_id"]
        for r in conn.execute(
            "SELECT channel_id FROM channels WHERE genre = ? AND source = 'manual_video' ORDER BY channel_id",
            (genre,),
        )
    ]


def _manual_video_targets(conn, genre: str, artist_channels: dict[str, list[str]]) -> dict[str, list[str]]:
    pinned = discovery.manual_videos(genre)
    if not pinned:
        return {}
    known_channels = {
        r["channel_id"]
        for r in conn.execute("SELECT channel_id FROM channels WHERE genre = ?", (genre,))
    }
    artist_by_lower = {name.lower(): homes for name, homes in artist_channels.items()}
    homes_by_channel = {cid: homes for homes in artist_channels.values() for cid in homes}
    targets: dict[str, list[str]] = {}
    for entry in pinned:
        vid = entry["video_id"]
        anchor_channel_id = (entry.get("anchor_channel_id") or "").strip()
        if anchor_channel_id and anchor_channel_id in known_channels:
            if anchor_channel_id in homes_by_channel:
                targets[vid] = [
                    anchor_channel_id,
                    *(cid for cid in homes_by_channel[anchor_channel_id] if cid != anchor_channel_id),
                ]
            else:
                targets[vid] = [anchor_channel_id]
            continue
        artist = normalize_text(entry.get("artist") or "").strip()
        if artist:
            homes = artist_by_lower.get(artist.lower())
            if homes:
                targets[vid] = list(homes)
    return targets


def _manual_video_grouping_context(
    conn, genre: str, channel_id: str, videos: list[dict],
    artist_index, artist_channels: dict[str, list[str]], own_videos: list,
    *, sibling_channel_ids: list[str] | None = None,
) -> tuple[list, int, dict[str, str], list[str]]:
    targets = _manual_video_targets(conn, genre, artist_channels)
    video_anchor_channels = {
        v["video_id"]: targets[v["video_id"]][0]
        for v in videos
        if v["video_id"] in targets
    }
    siblings = sorted((set(_manual_video_channel_ids(conn, genre)) | set(sibling_channel_ids or ())) - {channel_id})
    related_artist_ids: set[str] = set()
    for video in videos:
        vid = video["video_id"]
        if vid in targets:
            related_artist_ids.update(targets[vid])
        elif artist_index:
            # Strict main-performer matching keeps untargeted feat. pins on their upload channel.
            performer = artist_index.match_performer(video["title"])
            if performer:
                related_artist_ids.update(artist_channels.get(performer, ()))
    related_artist_ids.discard(channel_id)
    existing = {v["video_id"]: v for v in own_videos}
    for cid in sorted(set(siblings) | related_artist_ids):
        for v in _existing_videos(conn, cid):
            existing.setdefault(v["video_id"], v)
    return list(existing.values()), len(related_artist_ids), video_anchor_channels, siblings


def _pending_manual_video_audios(
    conn,
    entries: list[dict],
) -> tuple[list[dict], list[tuple[int, str]]]:
    """
    Resolve manual-video entries that pin an audio_url against the registry.

    Returns (to_fetch, to_link):
      - to_fetch: audio uploads not yet in videos whose parent already has a song_id.
      - to_link: (parent_song_id, audio_id) for existing ungrouped rows.
    """
    candidates: list[tuple[dict, str]] = []
    seen_audio_ids: set[str] = set()
    for entry in entries:
        audio_id = discovery.manual_video_audio_id(entry)
        if not audio_id or audio_id in seen_audio_ids:
            continue
        seen_audio_ids.add(audio_id)
        candidates.append((entry, audio_id))
    if not candidates:
        return [], []

    parent_ids = list(dict.fromkeys(entry["video_id"] for entry, _ in candidates))
    parent_ph = ",".join("?" for _ in parent_ids)
    parent_by_id = {
        r["video_id"]: r
        for r in conn.execute(
            f"SELECT video_id, channel_id, song_id FROM videos WHERE video_id IN ({parent_ph})",
            parent_ids,
        )
        if r["song_id"] is not None
    }
    if not parent_by_id:
        return [], []

    audio_ids = [audio_id for entry, audio_id in candidates if entry["video_id"] in parent_by_id]
    audio_ph = ",".join("?" for _ in audio_ids)
    existing_audio = {
        r["video_id"]: r["song_id"]
        for r in conn.execute(
            f"SELECT video_id, song_id FROM videos WHERE video_id IN ({audio_ph})",
            audio_ids,
        )
    }

    to_fetch: list[dict] = []
    to_link: list[tuple[int, str]] = []
    for entry, audio_id in candidates:
        parent = parent_by_id.get(entry["video_id"])
        if parent is None:
            continue
        if audio_id not in existing_audio:
            to_fetch.append({
                "audio_id": audio_id,
                "url": f"https://www.youtube.com/watch?v={audio_id}",
                "channel_id": parent["channel_id"],
                "song_id": parent["song_id"],
            })
        elif existing_audio[audio_id] is None:
            to_link.append((parent["song_id"], audio_id))
    return to_fetch, to_link


def _persist_manual_video_audios(
    conn,
    to_link: list[tuple[int, str]],
    fetched_rows: list[dict],
) -> int:
    """Persist fetched or linked pinned audio uploads in the caller's transaction."""
    cleared_ids: list[tuple[str]] = []
    for song_id, audio_id in to_link:
        conn.execute(
            "UPDATE videos SET song_id = ? WHERE video_id = ? AND song_id IS NULL",
            (song_id, audio_id),
        )
        cleared_ids.append((audio_id,))
    for row in fetched_rows:
        _upsert_row(conn, row, "audio")
        cleared_ids.append((row["video_id"],))
    if cleared_ids:
        conn.executemany("DELETE FROM rejected_videos WHERE video_id = ?", cleared_ids)
    return len(to_link) + len(fetched_rows)


def sync_manual_video_audios(
    conn,
    entries: list[dict],
    *,
    today: str | None = None,
) -> tuple[int, int]:
    """
    Ingest and snapshot pinned audio_url uploads under their parent song.

    Returns (discovered, added). Existing rows keep their video_kind; only
    newly inserted rows receive video_kind='audio'.
    """
    to_fetch, to_link = _pending_manual_video_audios(conn, entries)
    if not to_fetch and not to_link:
        return 0, 0

    today = today or date.today().isoformat()
    fetched = (
        youtube_api.batch_fetch_metadata([item["url"] for item in to_fetch])
        if to_fetch else {}
    )
    fetched_rows = []
    for item in to_fetch:
        meta = fetched.get(item["url"])
        if meta is None or youtube_api.broadcast_pending(meta):
            continue
        fetched_rows.append({
            "video_id": item["audio_id"],
            "channel_id": item["channel_id"],
            "title": normalize_text(meta["title"]),
            "url": item["url"],
            "published_at": meta["published_at"],
            "discovered_at": today,
            "song_id": item["song_id"],
            "tags": json.dumps(meta.get("tags", [])),
        })
    added = _persist_manual_video_audios(conn, to_link, fetched_rows)
    for row in fetched_rows:
        db.record_snapshot(conn, row["video_id"], fetched[row["url"]]["views"], snapshot_date=today)
    if added:
        conn.commit()
    return len(to_fetch) + len(to_link), added


def _sync_manual_video_channel(
    conn, youtube, channel_id: str, genre: str, sibling_channel_ids: list[str] | None = None,
    *, use_ai: bool = True, artist_index=None, artist_channels=None,
    rescue_rejected: bool = False,
) -> int:
    """
    Fetch only this channel's individually pinned videos (discovery.py's
    manual-videos yaml) - never its upload history, since a "manual_video"
    source channel is typically mostly a different genre (a movie studio,
    a collaborator channel) and only specific uploads belong here.

    When `rescue_rejected` is True (pinned overrides on an already-tracked
    channel), known IDs come only from `videos` so a pinned upload that
    previously landed in `rejected_videos` is fetched, grouped, and cleared
    from `rejected_videos`.

    Grouping context folds in sibling "manual_video" channels in `genre`
    and any confirmed artist home channels resolved via explicit YAML
    targets or strict main-performer title matching. Skips MV title/
    duration filtering because each pinned video is curated individually.
    Any entry that also pins a studio `audio_url` ingests any new upload
    with `video_kind='audio'` under its parent video's song.
    """
    pinned = discovery.manual_videos(genre)
    own_entries = [v for v in pinned if v["channel_id"] == channel_id]
    own_pinned_ids = list(dict.fromkeys(v["video_id"] for v in own_entries))
    if not own_pinned_ids:
        return 0
    if rescue_rejected:
        known_ids = _existing_db_video_ids(conn, own_pinned_ids)
    else:
        existing = _existing_videos(conn, channel_id)
        known_ids = (
            {r["video_id"] for r in existing}
            | _rejected_video_ids(conn, channel_id)
            | _existing_db_video_ids(conn, own_pinned_ids)
        )
    new_ids = [vid for vid in own_pinned_ids if vid not in known_ids]

    upserted = 0
    if new_ids:
        if rescue_rejected:
            existing = _existing_videos(conn, channel_id)

        details: dict[str, dict] = {}
        for chunk in chunked_ids(new_ids):
            response = youtube.videos().list(part="snippet", id=",".join(chunk)).execute()
            api_budget.record_youtube_units(1)
            for item in response.get("items", []):
                details[item["id"]] = item["snippet"]

        new_video_dicts = [
            _new_video(
                vid, normalize_text(details[vid]["title"]), details[vid]["publishedAt"],
                date.today().isoformat(), details[vid].get("tags", []),
            )
            for vid in new_ids
            if vid in details
            and details[vid].get("liveBroadcastContent") not in youtube_api.PENDING_BROADCASTS
        ]
        if new_video_dicts:
            if artist_index is None or artist_channels is None:
                patterns_by_genre, channels_by_genre = _confirmed_artists(conn)
                if artist_index is None:
                    artist_index = song_grouping.build_artist_index(patterns_by_genre.get(genre, ()))
                if artist_channels is None:
                    artist_channels = channels_by_genre.get(genre, {})

            existing_context, _, video_anchor_channels, siblings = _manual_video_grouping_context(
                conn, genre, channel_id, new_video_dicts, artist_index, artist_channels, existing,
                sibling_channel_ids=sibling_channel_ids,
            )

            ai_rejected: set[str] = set()
            song_map = song_grouping.group_channel_videos(
                conn, channel_id, existing_context, new_video_dicts,
                artist_patterns=artist_index, artist_home_channels=artist_channels,
                rejected_out=ai_rejected, primary_channel_id=channel_id, use_ai=use_ai,
                video_anchor_channels=video_anchor_channels, extra_candidate_channels=siblings,
            )
            upserted, _, _ = _upsert_grouped_uploads(conn, channel_id, new_video_dicts, song_map, ai_rejected, [])
            upserted_ids = [(v["video_id"],) for v in new_video_dicts if v["video_id"] not in ai_rejected]
            if upserted_ids:
                conn.executemany("DELETE FROM rejected_videos WHERE video_id = ?", upserted_ids)
            conn.commit()

    _, audio_added = sync_manual_video_audios(conn, own_entries)
    upserted += audio_added
    return upserted


def _tracks_history(row, attach_only: bool) -> bool:
    """
    Return True when sync lists the channel's whole upload history.
    Pinned-video, performance-source, and attach-only channels only take
    the uploads their configured limits allow, so they never need it.
    """
    return (
        row["source"] != "manual_video"
        and not discovery.is_performance_source_channel(row["source"])
        and not attach_only
    )


def _sync_channel(
    conn, youtube, row, progress,
    manual_video_siblings: dict[str, list[str]],
    channel_statuses: dict[str, tuple[str | None, int | None]],
    artist_index_by_genre, no_artist_index, channels_by_genre,
    *, published_after: str | None = None, use_ai: bool = True,
    excluded_artist_index_by_genre,
    confirmed_artist_digest_by_genre: dict[str, str],
    empty_artist_digest: str,
    attach_only_by_genre: dict[str, set[str]],
) -> int | None:
    """
    Sync one channel's new uploads and upsert them. `manual_video_siblings`,
    `channel_statuses`, `artist_index_by_genre`/`no_artist_index`, and
    `channels_by_genre` are all built once per run by sync_videos and shared
    unchanged across every call.

    With no `published_after`, a channel whose history_complete is 0 is
    walked in full, past known uploads and with no unchanged-count skip.
    history_complete becomes 1 only when that walk reaches the end of the
    listing with every detail lookup done.

    Returns the number of new videos upserted for this channel, or None if
    a non-quota YouTube HTTP error skipped this channel so the caller does
    not advance `processed` for a broken channel. Raises
    api_budget.QuotaExceededError or a quota-flavored HTTP error to tell
    the caller to stop the whole run.
    """
    channel_id = row["channel_id"]
    artist_index = artist_index_by_genre.get(row["genre"], no_artist_index)
    artist_channels = channels_by_genre.get(row["genre"], {})

    def _sync_overrides(rescue_rejected: bool = True) -> int:
        return _sync_manual_video_channel(
            conn, youtube, channel_id, row["genre"],
            manual_video_siblings.get(row["genre"], []),
            use_ai=use_ai,
            artist_index=artist_index,
            artist_channels=artist_channels,
            rescue_rejected=rescue_rejected,
        )

    try:
        if discovery.is_performance_source_channel(row["source"]):
            return 0
        if row["source"] == "manual_video":
            added = _sync_overrides(rescue_rejected=False)
            _mark_synced(conn, channel_id, last_known_video_count=None)
            print(f"  {progress} {channel_id}: pinned video(s) checked, {added} new upserted")
            return added

        attach_only_channel = discovery.is_attach_only_channel(
            row["genre"], channel_id, row["source"],
            attach_only_ids=attach_only_by_genre.get(row["genre"], frozenset()),
        )
        full_history = (
            published_after is None
            and not row["history_complete"]
            and _tracks_history(row, attach_only_channel)
        )

        if channel_id in channel_statuses:
            playlist_id, video_count = channel_statuses[channel_id]
        else:
            # This channel's chunk hit a transient, non-quota error
            # during the upfront batch (see _prefetch_channel_statuses) -
            # fall back to asking about it alone rather than losing it
            # for the whole run.
            playlist_id, video_count = _channel_status(youtube, channel_id)
        if playlist_id is None:
            print(f"  {progress} {channel_id}: no uploads playlist (channel deleted/private?), skipping")
            return 0

        is_gated_shared = bool(row["is_shared"] and row["require_confirmed_artist"])
        current_digest = None
        if is_gated_shared:
            current_digest = confirmed_artist_digest_by_genre.get(row["genre"], empty_artist_digest)
        digest_update = (
            {"confirmed_artist_digest": current_digest} if published_after is None and is_gated_shared else {}
        )

        if video_count == 0:
            # A channel that has never published anything still
            # reports an uploads playlist ID, but that playlist
            # doesn't exist - asking for its items is a 404. Record
            # the count so the unchanged-channel check below skips
            # it for one unit next time.
            print(f"  {progress} {channel_id}: no uploads yet, skipping")
            history_update = {"history_complete": 1} if full_history else {}
            _mark_synced(conn, channel_id, last_known_video_count=video_count, **digest_update, **history_update)
            return 0

        backfill_shared = bool(
            published_after and row["is_shared"] and not row["require_confirmed_artist"]
        )
        backfill_confirmed_artists = bool(
            published_after is None
            and is_gated_shared
            and row["confirmed_artist_digest"] != current_digest
        )
        if (
            not full_history
            and not backfill_shared
            and not backfill_confirmed_artists
            and video_count is not None
            and video_count == row["last_known_video_count"]
        ):
            pinned_added = _sync_overrides()
            _mark_synced(conn, channel_id)
            if pinned_added:
                print(
                    f"  {progress} {channel_id}: unchanged ({video_count} videos), "
                    f"{pinned_added} pinned video(s) upserted"
                )
            else:
                print(f"  {progress} {channel_id}: unchanged ({video_count} videos), skipped")
            return pinned_added

        if full_history:
            print(f"  {progress} {channel_id}: upload history incomplete, walking every upload...")
        elif backfill_shared and video_count == row["last_known_video_count"]:
            print(f"  {progress} {channel_id}: backfilling shared uploads since {published_after}...")
        elif backfill_confirmed_artists and video_count == row["last_known_video_count"]:
            print(f"  {progress} {channel_id}: confirmed-artist roster changed, backfilling uploads...")
        else:
            print(f"  {progress} {channel_id}: video count changed "
                  f"({row['last_known_video_count']} -> {video_count}), walking new uploads...")

        existing = _existing_videos(conn, channel_id)
        known_ids = {r["video_id"] for r in existing} | _rejected_video_ids(conn, channel_id)

        shared_index = artist_index if row["is_shared"] else no_artist_index

        stop_on_known = not (backfill_shared or backfill_confirmed_artists or full_history)
        walk_outcome: dict = {}
        walk_kwargs = {"outcome": walk_outcome} if full_history or published_after is not None else {}
        if (
            published_after is None
            and video_count is not None
            and video_count >= _INNERTUBE_UPLOAD_THRESHOLD
        ):
            try:
                new_uploads = _list_new_uploads(
                    youtube, playlist_id, known_ids,
                    stop_on_known=stop_on_known,
                    innertube_channel_id=channel_id,
                    upload_count=video_count,
                    **walk_kwargs,
                )
            except _InnerTubeListingError as err:
                display_name = row["display_name"]
                label = f"{display_name} ({channel_id})" if display_name and display_name != channel_id else channel_id
                print(f"  [catalog] InnerTube listing skipped for {label}: {err}")
                return None
        elif published_after is not None or not stop_on_known:
            new_uploads = _list_new_uploads(
                youtube, playlist_id, known_ids,
                published_after=published_after, stop_on_known=stop_on_known,
                **walk_kwargs,
            )
        else:
            new_uploads = _list_new_uploads(youtube, playlist_id, known_ids)
        if new_uploads:
            already_in_db = _existing_db_video_ids(conn, [u["video_id"] for u in new_uploads])
            deduped = []
            for upload in new_uploads:
                vid = upload["video_id"]
                if vid in already_in_db:
                    continue
                already_in_db.add(vid)
                deduped.append(upload)
            new_uploads = deduped
        for upload in new_uploads:
            upload["title"] = normalize_text(upload["title"])
        if new_uploads:
            own_pinned_ids = set()
            for v in discovery.manual_videos(row["genre"]):
                if v["channel_id"] == channel_id:
                    own_pinned_ids.add(v["video_id"])
                    audio_id = discovery.manual_video_audio_id(v)
                    if audio_id:
                        own_pinned_ids.add(audio_id)
            if own_pinned_ids:
                # Defer pinned uploads to _sync_overrides() so they use manual-video grouping context.
                new_uploads = [u for u in new_uploads if u["video_id"] not in own_pinned_ids]
        new_mvs = []
        rejected = []
        details: dict[str, dict] = {}
        details_complete = True
        scheduled_ids: set[str] = set()
        if new_uploads:
            # Every rejection that needs only the title runs before
            # any duration is fetched. Durations cost a quota unit
            # per 50 videos - the same rate as walking the playlist
            # itself - so anything already ruled out is quota spent
            # on an answer that gets discarded. The survivors are
            # duration-checked below.
            #
            # This matters most exactly where the bill is largest.
            # A broadcast archive can carry tens of thousands of
            # uploads of which only a small fraction name a
            # confirmed artist at all, and that check is pure text.
            channel_name = row["display_name"]
            excluded_index = (
                excluded_artist_index_by_genre.get(row["genre"], no_artist_index)
                if row["is_shared"] else no_artist_index
            )
            candidates, blocked = _prefilter_uploads(
                row,
                new_uploads,
                shared_index,
                excluded_index,
                log_unconfirmed=True,
                attach_only=attach_only_channel,
                excluded_ids=discovery.excluded_song_ids(row["genre"]),
            )
            if candidates:
                in_bounds = []
                for cand in candidates:
                    hint_duration = cand.get("duration")
                    if hint_duration is not None and (hint_duration < MIN_DURATION or hint_duration > MAX_DURATION):
                        blocked.append({**cand, "reason": "metadata"})
                    else:
                        in_bounds.append(cand)
                candidates = in_bounds

            metadata.clear_last_lookup_errors()
            details = _fetch_video_details(youtube, [v["video_id"] for v in candidates])
            lookup_incomplete = bool(metadata.get_last_lookup_errors()) or shutdown.requested()
            unresolved_ids = (
                {v["video_id"] for v in candidates if v["video_id"] not in details}
                if lookup_incomplete else set()
            )
            details_complete = not lookup_incomplete
            scheduled_ids = {
                v["video_id"] for v in candidates
                if v["video_id"] in details and _is_scheduled(details[v["video_id"]])
            }
            resolved_candidates = [
                v for v in candidates
                if v["video_id"] not in unresolved_ids and v["video_id"] not in scheduled_ids
            ]
            new_mvs = [
                v for v in resolved_candidates
                if not details.get(v["video_id"], {}).get("contains_synthetic_media")
                and is_valid_mv(
                    v["title"], details.get(v["video_id"], {}).get("duration", 0),
                    channel_name=channel_name,
                    tags=details.get(v["video_id"], {}).get("tags"),
                    description=details.get(v["video_id"], {}).get("description"),
                    attach_only=attach_only_channel,
                )
            ]
            new_mv_ids = {v["video_id"] for v in new_mvs}
            duration_rejected = [
                {**v, "reason": "metadata"}
                for v in resolved_candidates if v["video_id"] not in new_mv_ids
            ]

            # Recording rejected IDs makes them pagination markers for the next sync.
            rejected = blocked + duration_rejected
            # Scheduled uploads anchor a hold-back in every walk mode: once the
            # newer uploads are held too, the next incremental walk reaches them.
            hold_anchor_ids = set(scheduled_ids)
            if not details_complete and stop_on_known:
                hold_anchor_ids |= unresolved_ids
            if hold_anchor_ids:
                # Hold back uploads at or newer than the oldest held upload so
                # incremental pagination reaches it on the next sync.
                oldest_held_idx = max(
                    i for i, upload in enumerate(new_uploads)
                    if upload["video_id"] in hold_anchor_ids
                )
                held_back_ids = {u["video_id"] for u in new_uploads[:oldest_held_idx + 1]}
                new_mvs = [v for v in new_mvs if v["video_id"] not in held_back_ids]
                rejected = [v for v in rejected if v["video_id"] not in held_back_ids]

        today = date.today().isoformat()
        new_video_dicts = [
            _new_video(
                v["video_id"], v["title"],
                (
                    v.get("published_at")
                    or details.get(v["video_id"], {}).get("published_at")
                    or f"{today}T00:00:00Z"
                ),
                today, details.get(v["video_id"], {}).get("tags", []), attach_only_channel,
            )
            for v in new_mvs
        ]

        batches, related_count, primary = _grouping_context(
            conn, row, new_video_dicts, artist_index, artist_channels, existing,
        )
        if new_video_dicts:
            extra = f" (cross-checking {related_count} artist channel(s))" if related_count else ""
            print(f"    grouping {len(new_video_dicts)} new video(s) into songs...{extra}")
        ai_rejected: set[str] = set()
        song_map: dict[str, int] = {}
        for batch, existing in batches:
            song_map.update(song_grouping.group_channel_videos(
                conn, channel_id, existing, batch,
                artist_patterns=shared_index, artist_home_channels=artist_channels,
                rejected_out=ai_rejected, primary_channel_id=primary, use_ai=use_ai,
                attach_only=attach_only_channel,
            ))
        upserted, unassigned, rejected_count = _upsert_grouped_uploads(
            conn, channel_id, new_video_dicts, song_map, ai_rejected, rejected,
        )
        # A date-bounded walk that stops on an unseen upload older than the
        # cutoff leaves that upload unlisted. A walk that skips known uploads
        # can hold a Premiere below one of them, where the next incremental
        # walk stops before it. Either case sends the channel back to a full
        # walk. Uploads found under another channel count as seen.
        cutoff_id = walk_outcome.get("cutoff_video_id")
        history_gap = bool(
            row["history_complete"]
            and (
                (
                    cutoff_id
                    and not _existing_db_video_ids(conn, [cutoff_id])
                    and not conn.execute(
                        "SELECT 1 FROM rejected_videos WHERE video_id = ?", (cutoff_id,)
                    ).fetchone()
                )
                or (scheduled_ids and not stop_on_known)
            )
        )
        if history_gap:
            history_update = {"history_complete": 0}
        elif (
            # An empty listing on a channel that reports uploads proves
            # nothing. Uploads found under another channel count as listed.
            # A held upload is listed only once it airs.
            full_history
            and not scheduled_ids
            and walk_outcome.get("end") == "end"
            and walk_outcome.get("examined", 0) > 0
        ):
            history_update = {"history_complete": 1}
        else:
            history_update = {}
        if details_complete and not shutdown.requested() and scheduled_ids:
            # A Premiere airing need not change the video count, so the count
            # is cleared to make the next sync walk this channel again.
            _mark_synced(conn, channel_id, last_known_video_count=None, **digest_update, **history_update)
        elif details_complete and not shutdown.requested() and not history_gap:
            _mark_synced(conn, channel_id, last_known_video_count=video_count, **digest_update, **history_update)
        else:
            _mark_synced(conn, channel_id, **({"history_complete": 0} if history_gap else {}))
        # Run after the normal walk so an older pinned video never stops pagination early.
        pinned_added = _sync_overrides()
        rejected_note = f", {rejected_count} rejected" if rejected_count else ""
        unassigned_note = (
            f", {unassigned} left song_id NULL (run regroup to finish)"
            if unassigned else ""
        )
        pinned_note = f", {pinned_added} pinned upserted" if pinned_added else ""
        scheduled_note = (
            f", held {len(scheduled_ids)} scheduled upload(s) until they air" if scheduled_ids else ""
        )
        print(
            f"    done - {upserted} new video(s) upserted"
            f"{pinned_note}{rejected_note}{unassigned_note}{scheduled_note}"
        )
        return upserted + pinned_added

    except _HTTP_ERRORS as e:
        # One channel failing must not end the run. A roster of
        # several hundred always contains a few that are deleted,
        # private, region-blocked, or whose uploads playlist has
        # gone missing - and a bootstrap that aborts on the first
        # of them never reaches the rest.
        if _is_quota_error(e):
            raise
        status = getattr(getattr(e, "resp", None), "status", "?")
        print(f"  {progress} {channel_id}: YouTube returned {status}, skipping this channel")
        # Marked synced so a permanently broken channel isn't
        # re-attempted on every future run. A channel that starts
        # working again changes its video count, which brings it
        # back through the normal path.
        _mark_synced(conn, channel_id, last_known_video_count=row["last_known_video_count"])
        return None


def sync_videos(
    channel_ids: list[str] | None = None,
    genres: list[str] | None = None,
    *,
    published_after: str | None = None,
    use_ai: bool = True,
    history_only: bool = False,
) -> int:
    """
    Discover new uploads for the given channels (all tracked channels,
    oldest-synced-first, if neither scope is given), filter to official
    MVs, group same-song duplicates (only new uploads are (re-)classified -
    see song_grouping's module docstring), and upsert into the videos
    table. Stops early (without crashing) if the YouTube API budget is
    exhausted - channels completed so far are already committed and will
    be skipped on the next run via last_catalog_sync ordering.

    Every non-manual-video channel's status (uploads playlist + video
    count) is batch-fetched once up front via _prefetch_channel_statuses
    before per-channel walking, grouping, and commits start. Each channel
    is then walked and committed individually in order, so a
    QuotaExceededError mid-run preserves all channels committed so far; if
    quota runs out during the initial status batch, the run stops before
    processing any channel.

    `channel_ids` and `genres` are independent, combinable scopes (both
    given narrows to their intersection) - same pattern as
    snapshot.take_snapshot's `genre`/`video_ids`. Neither given syncs
    every tracked channel.

    `history_only` narrows the scope to channels whose upload history is
    not complete yet and walks each of them in full. It takes no
    `published_after`. Every run ends by naming the in-scope channels whose
    history is still incomplete.
    Returns the number of new videos upserted.
    """
    published_after = _validate_published_after(published_after)
    if history_only and published_after is not None:
        raise ValueError("history_only walks have no published_after cutoff")
    conn = db.get_connection()
    try:
        query = (
            "SELECT channel_id, genre, display_name, source, is_shared, "
            "require_confirmed_artist, last_known_video_count, confirmed_artist_digest, "
            "history_complete FROM channels"
        )
        clauses: list = ["history_complete = 0"] if history_only else []
        params: list = []
        if channel_ids is not None:
            placeholders = ",".join("?" for _ in channel_ids)
            clauses.append(f"channel_id IN ({placeholders})")
            params.extend(channel_ids)
        if genres is not None:
            placeholders = ",".join("?" for _ in genres)
            clauses.append(f"genre IN ({placeholders})")
            params.extend(genres)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY (source = 'manual_video'), is_shared, last_catalog_sync ASC NULLS FIRST, channel_id"
        rows = conn.execute(query, params).fetchall()
        attach_only_by_genre = {
            genre: discovery.attach_only_channel_ids(genre) for genre in {row["genre"] for row in rows}
        }
        history_rows = [
            row for row in rows
            if _tracks_history(row, row["channel_id"] in attach_only_by_genre[row["genre"]])
        ]
        if history_only:
            rows = history_rows

        total = len(rows)
        print(f"  [catalog] {total} channel(s) to check")

        artist_patterns, channels_by_genre = _confirmed_artists(conn)
        # Built once per genre rather than per channel: every shared channel
        # in a genre matches against the same confirmed-artist list, and a
        # shared index also shares its compiled prefilter and per-title memo
        # (see song_grouping._ArtistIndex).
        artist_index_by_genre = {
            genre: song_grouping.build_artist_index(patterns)
            for genre, patterns in artist_patterns.items()
        }
        confirmed_artist_digest_by_genre = {
            genre: _confirmed_artist_digest(patterns)
            for genre, patterns in artist_patterns.items()
        }
        empty_artist_digest = _confirmed_artist_digest(())
        excluded_artist_index_by_genre = {
            genre: _excluded_artist_index(genre)
            for genre in {row["genre"] for row in rows}
        }
        no_artist_index = song_grouping.build_artist_index([])
        youtube = get_client()
        upserted = 0
        processed = 0

        manual_video_siblings: dict[str, list[str]] = {}
        row_genres = sorted({row["genre"] for row in rows})
        if row_genres:
            placeholders = ",".join("?" for _ in row_genres)
            for sibling in conn.execute(
                f"SELECT genre, channel_id FROM channels "
                f"WHERE source = 'manual_video' AND genre IN ({placeholders}) "
                f"ORDER BY channel_id",
                row_genres,
            ):
                manual_video_siblings.setdefault(sibling["genre"], []).append(sibling["channel_id"])

        status_channel_ids = [
            row["channel_id"]
            for row in rows
            if row["source"] != "manual_video"
            and not discovery.is_performance_source_channel(row["source"])
        ]
        try:
            channel_statuses = _prefetch_channel_statuses(youtube, status_channel_ids)
        except api_budget.QuotaExceededError as e:
            print(f"  [catalog] {e}")
            print("  [catalog] Stopped before checking any channel - "
                  "already-synced channels will be skipped on the next `sync` run.")
            return upserted
        except _HTTP_ERRORS as e:
            if _is_quota_error(e):
                print(f"  [catalog] YouTube quota exhausted: {e}")
                print("  [catalog] Stopped before checking any channel - "
                      "already-synced channels will be skipped on the next `sync` run.")
                return upserted
            raise

        for i, row in enumerate(rows, start=1):
            if shutdown.requested():
                print(f"  [catalog] Stopped after {processed}/{total} channel(s) - "
                      f"already-synced channels will be skipped on the next `sync` run.")
                break
            progress = f"[catalog {i}/{total}]"
            try:
                added = _sync_channel(
                    conn, youtube, row, progress, manual_video_siblings, channel_statuses,
                    artist_index_by_genre, no_artist_index, channels_by_genre,
                    published_after=published_after, use_ai=use_ai,
                    excluded_artist_index_by_genre=excluded_artist_index_by_genre,
                    confirmed_artist_digest_by_genre=confirmed_artist_digest_by_genre,
                    empty_artist_digest=empty_artist_digest,
                    attach_only_by_genre=attach_only_by_genre,
                )
            except api_budget.QuotaExceededError as e:
                print(f"  [catalog] {e}")
                print(f"  [catalog] Stopped after {processed}/{total} channel(s) - "
                      f"already-synced channels will be skipped on the next `sync` run.")
                break
            except _HTTP_ERRORS as e:
                # _sync_channel only re-raises an _HTTP_ERRORS it caught
                # when _is_quota_error(e) was true - a single channel's own
                # non-quota HTTP error is handled inside it instead (see its
                # docstring), so reaching here always means the whole run's
                # budget is exhausted.
                print(f"  [catalog] YouTube quota exhausted: {e}")
                print(f"  [catalog] Stopped after {processed}/{total} channel(s) - "
                      f"already-synced channels will be skipped on the next `sync` run.")
                break

            if added is not None:
                upserted += added
                processed += 1

        _report_incomplete_history(conn, history_rows, bounded=published_after is not None)

        ungrouped = conn.execute(
            "SELECT COUNT(*) AS c FROM videos WHERE song_id IS NULL"
        ).fetchone()["c"]
        if ungrouped:
            print(f"  [catalog] {ungrouped} video(s) have song_id NULL "
                  f"(Gemini miss/failure or free-tier residue). "
                  f"Finish with: python run.py regroup")

        return upserted
    finally:
        conn.close()


def _report_incomplete_history(conn, rows, *, bounded: bool) -> None:
    """Print one line naming the channels in `rows` whose upload history is still incomplete."""
    names = []
    for i in range(0, len(rows), 500):
        chunk = {row["channel_id"]: row for row in rows[i:i + 500]}
        placeholders = ",".join("?" for _ in chunk)
        incomplete = {
            r["channel_id"]
            for r in conn.execute(
                f"SELECT channel_id FROM channels WHERE history_complete = 0 AND channel_id IN ({placeholders})",
                list(chunk),
            )
        }
        names.extend(
            row["display_name"] or channel_id for channel_id, row in chunk.items() if channel_id in incomplete
        )
    if not names:
        return
    hint = " (`sync --complete-history` lists their older uploads)" if bounded else ""
    print(f"  [catalog] {len(names)} channel(s) with incomplete upload history{hint}: {', '.join(names)}")


_REJECT_RULE_SOURCES = (
    Path(mv_filter.__file__),
    Path(song_grouping.__file__),
    Path(text_norm.__file__),
    Path(__file__),
)


def _files_digest(paths) -> str:
    digest = hashlib.sha256()
    for path in paths:
        content = Path(path).read_bytes().replace(b"\r\n", b"\n")
        digest.update(f"{len(content)}:".encode("ascii"))
        digest.update(content)
    return digest.hexdigest()


def _reject_rules_source_digest(genre: str) -> str:
    """Digest of the filter and grouping code plus the genre's channel files."""
    channel_files = sorted(Path(discovery.CHANNELS_DIR).glob(f"{genre}_*.yaml"))
    return _files_digest([*_REJECT_RULE_SOURCES, *channel_files])


def _channel_rules_digest(rules_digest: str, row, attach_only: bool) -> str:
    flags = f"{int(attach_only)}{int(row['is_shared'])}{int(row['require_confirmed_artist'])}"
    return hashlib.sha256(f"{rules_digest}:{flags}".encode("utf-8")).hexdigest()


# Rejection reasons a song-creating re-check may overturn. A "grouping"
# rejection is a judgment on the song itself, so it stays.
_CREATE_ELIGIBLE_REASONS = (None, "title", "metadata")


def _recheck_eligible(reason: str | None, title: str, channel_attach_only: bool) -> bool:
    """
    Title rejections and rejections with no recorded reason always get
    another look. Grouping and metadata rejections only do when the upload
    is a stage that can attach to a song that may exist now.
    """
    if reason is None or reason == "title":
        return True
    return channel_attach_only or is_attach_only_stage(title)


def _create_eligible(reason: str | None, title: str, channel_attach_only: bool) -> bool:
    """An upload a song-creating re-check may turn into a new song."""
    return (
        not channel_attach_only
        and reason in _CREATE_ELIGIBLE_REASONS
        and video_kind(title) == "mv"
    )


def recheck_rejected_videos(
    genre: str,
    *,
    channel_ids: list[str] | None = None,
    dry_run: bool = False,
    stale_only: bool = False,
    create_songs: bool = False,
) -> dict:
    """
    Re-evaluate cached rejected_videos rows against the current filter
    and grouping rules. By default an upload is attached only to a song
    that already exists: rows are matched to existing songs first, metadata
    is fetched only for matches, and nothing creates a song. Gemini never
    runs. Rows that stay rejected are left untouched.

    Some uploads match a song only once a sibling upload of that song is
    attached, so the matching pass repeats over the uploads that found no
    song until a pass attaches nothing. Every repeated pass attaches at
    least one row from a finite set, so the loop always ends.

    `create_songs` also re-checks MV uploads on channels that are not
    attach-only whose rejection was for the title, the metadata, or has
    no recorded reason, such as a Premiere judged before it aired. An MV
    that still finds no song after the matching passes has its metadata
    fetched and, if it now passes every rule, becomes a new song through
    the free grouping tiers, never Gemini. An upload that has still not
    aired stays rejected. The matching passes then run once more, so
    other uploads can attach to the new songs.

    Each channel is stamped with a digest of the rules it was checked
    against, once the passes stop and every lookup for it succeeded.
    `stale_only` checks only channels whose stamp differs from the current
    rules. `dry_run` runs the same passes and rolls every write back,
    stamps included.
    """
    conn = db.get_connection()
    today = date.today().isoformat()
    summary = {
        "channels_checked": 0, "rows_checked": 0, "candidates": 0, "rescued": 0, "created": 0,
        "by_reason": {}, "by_channel": {}, "attached": [], "created_songs": [],
    }

    def count(reason, channel_name, outcome, n=1):
        if not n:
            return
        for bucket in (
            summary["by_reason"].setdefault(reason or "none", {}),
            summary["by_channel"].setdefault(channel_name, {}),
        ):
            bucket[outcome] = bucket.get(outcome, 0) + n

    try:
        query = (
            "SELECT c.channel_id, c.genre, c.display_name, c.source, c.is_shared, "
            "c.require_confirmed_artist, c.rejected_rules_digest "
            "FROM channels c "
            "WHERE c.genre = ? AND c.source NOT IN ('manual_video', ?) "
            "  AND EXISTS (SELECT 1 FROM rejected_videos r WHERE r.channel_id = c.channel_id)"
        )
        params: list = [genre, discovery.PERFORMANCE_SOURCE]
        if channel_ids:
            placeholders = ",".join("?" for _ in channel_ids)
            query += f" AND c.channel_id IN ({placeholders})"
            params.extend(channel_ids)
        query += " ORDER BY c.is_shared, c.channel_id"
        rows = conn.execute(query, params).fetchall()

        rules_digest = _reject_rules_source_digest(genre)
        attach_only_channels = discovery.attach_only_channel_ids(genre)
        artist_patterns, channels_by_genre = _confirmed_artists(conn)
        genre_artist_index = song_grouping.build_artist_index(artist_patterns.get(genre, ()))
        excluded_index = _excluded_artist_index(genre)
        excluded_ids = discovery.excluded_song_ids(genre)
        no_artist_index = song_grouping.build_artist_index([])
        artist_channels = channels_by_genre.get(genre, {})

        if dry_run:
            conn.execute("SAVEPOINT recheck_dry_run")
        checks = []
        for row in rows:
            if shutdown.requested():
                break
            channel_id = row["channel_id"]
            channel_name = row["display_name"]
            channel_attach_only = discovery.is_attach_only_channel(
                genre, channel_id, row["source"], attach_only_ids=attach_only_channels,
            )
            channel_digest = _channel_rules_digest(rules_digest, row, channel_attach_only)
            if stale_only and row["rejected_rules_digest"] == channel_digest:
                continue
            summary["channels_checked"] += 1

            eligible = []
            for r in conn.execute(
                """
                SELECT r.video_id, r.title, r.reason
                FROM rejected_videos r
                WHERE r.channel_id = ?
                  AND NOT EXISTS (SELECT 1 FROM videos v WHERE v.video_id = r.video_id)
                ORDER BY r.video_id
                """,
                (channel_id,),
            ):
                title = normalize_text(r["title"])
                creatable = create_songs and _create_eligible(r["reason"], title, channel_attach_only)
                if creatable or _recheck_eligible(r["reason"], title, channel_attach_only):
                    eligible.append({
                        "video_id": r["video_id"], "title": title, "reason": r["reason"],
                        "creatable": creatable,
                    })
            summary["rows_checked"] += len(eligible)

            shared_index = genre_artist_index if row["is_shared"] else no_artist_index
            candidates, _ = _prefilter_uploads(
                row, eligible, shared_index, excluded_index, attach_only=channel_attach_only,
                excluded_ids=excluded_ids,
            )
            summary["candidates"] += len(candidates)
            candidate_ids = {c["video_id"] for c in candidates}
            for upload in eligible:
                if upload["video_id"] not in candidate_ids:
                    count(upload["reason"], channel_name, "blocked")
            checks.append({
                "row": row, "attach_only": channel_attach_only, "digest": channel_digest,
                "shared_index": shared_index, "pending": candidates, "complete": True,
            })

        def group_map(check, uploads, *, attach_only=True):
            if not uploads:
                return {}
            row = check["row"]
            batches, _, primary = _grouping_context(
                conn, row, uploads, genre_artist_index, artist_channels,
                _existing_videos(conn, row["channel_id"]),
            )
            song_map: dict[str, int] = {}
            for batch, existing in batches:
                song_map.update(song_grouping.group_channel_videos(
                    conn, row["channel_id"], existing, batch,
                    artist_patterns=check["shared_index"], artist_home_channels=artist_channels,
                    rejected_out=set(), primary_channel_id=primary, use_ai=False,
                    attach_only=attach_only,
                ))
            return song_map

        def fetch_meta(check, uploads):
            if not uploads:
                return {}
            metadata.clear_last_lookup_errors()
            fetched = batch_fetch_metadata([_video_url(c["video_id"]) for c in uploads])
            if metadata.get_last_lookup_errors():
                check["complete"] = False
            return fetched

        def store(check, cand, video, song_id, meta, outcome):
            vid = cand["video_id"]
            _upsert_row(
                conn, {**video, "channel_id": check["row"]["channel_id"], "song_id": song_id},
                video.get("video_kind"),
            )
            db.record_snapshot(conn, vid, meta["views"], snapshot_date=today)
            conn.execute("DELETE FROM rejected_videos WHERE video_id = ?", (vid,))
            count(cand["reason"], check["row"]["display_name"], outcome)
            return {
                "video_id": vid, "song_id": song_id, "channel": check["row"]["display_name"],
                "title": cand["title"], "views": meta["views"], "reason": cand["reason"] or "none",
            }

        def attach_passes():
            attached_in_pass = True
            while attached_in_pass and not shutdown.requested():
                attached_in_pass = False
                for check in checks:
                    if shutdown.requested():
                        break
                    if not check["pending"]:
                        continue
                    channel_name = check["row"]["display_name"]
                    channel_attach_only = check["attach_only"]

                    # Grouping never reads published_at, so a placeholder date
                    # lets every candidate be matched before any metadata is paid for.
                    matched_ids = set(group_map(check, [
                        _new_video(c["video_id"], c["title"], f"{today}T00:00:00Z", today, [], channel_attach_only)
                        for c in check["pending"]
                    ]))
                    matched = [c for c in check["pending"] if c["video_id"] in matched_ids]
                    no_match = [c for c in check["pending"] if c["video_id"] not in matched_ids]

                    fetched = fetch_meta(check, matched)
                    survivors = []
                    for cand in matched:
                        meta = fetched.get(_video_url(cand["video_id"]))
                        if meta is None:
                            count(cand["reason"], channel_name, "unresolved")
                        elif _is_scheduled(meta):
                            count(cand["reason"], channel_name, "scheduled")
                        elif not meta.get("contains_synthetic_media") and is_valid_mv(
                            cand["title"],
                            meta["duration"],
                            channel_name=channel_name,
                            tags=meta.get("tags"),
                            description=meta.get("description"),
                            attach_only=channel_attach_only,
                        ):
                            survivors.append((cand, meta))
                        else:
                            count(cand["reason"], channel_name, "invalid")

                    new_videos = {
                        cand["video_id"]: _new_video(
                            cand["video_id"], cand["title"],
                            f"{meta['release_date'].replace('.', '-')}T00:00:00Z",
                            today, meta.get("tags", []), channel_attach_only,
                        )
                        for cand, meta in survivors
                    }
                    song_map = group_map(check, list(new_videos.values()))
                    for cand, meta in survivors:
                        song_id = song_map.get(cand["video_id"])
                        if song_id is None:
                            no_match.append(cand)
                            continue
                        summary["attached"].append(
                            store(check, cand, new_videos[cand["video_id"]], song_id, meta, "attach")
                        )
                        summary["rescued"] += 1
                        attached_in_pass = True
                    check["pending"] = no_match
                    if not dry_run:
                        conn.commit()

        def create_pass():
            created_any = False
            for check in checks:
                if shutdown.requested():
                    break
                creatable = [c for c in check["pending"] if c["creatable"]]
                if not creatable:
                    continue
                check["pending"] = [c for c in check["pending"] if not c["creatable"]]
                channel_name = check["row"]["display_name"]
                fetched = fetch_meta(check, creatable)
                survivors = []
                for cand in creatable:
                    meta = fetched.get(_video_url(cand["video_id"]))
                    if meta is None:
                        count(cand["reason"], channel_name, "unresolved")
                    elif _is_scheduled(meta):
                        count(cand["reason"], channel_name, "scheduled")
                    elif not meta.get("contains_synthetic_media") and is_valid_mv(
                        cand["title"],
                        meta["duration"],
                        channel_name=channel_name,
                        tags=meta.get("tags"),
                        description=meta.get("description"),
                    ):
                        survivors.append((cand, meta))
                    else:
                        count(cand["reason"], channel_name, "invalid")

                new_videos = {
                    cand["video_id"]: _new_video(
                        cand["video_id"], cand["title"],
                        meta.get("published_at") or f"{meta['release_date'].replace('.', '-')}T00:00:00Z",
                        today, meta.get("tags", []),
                    )
                    for cand, meta in survivors
                }
                newest_song_id = conn.execute("SELECT COALESCE(MAX(song_id), 0) FROM songs").fetchone()[0]
                song_map = group_map(check, list(new_videos.values()), attach_only=False)
                for cand, meta in survivors:
                    song_id = song_map.get(cand["video_id"])
                    if song_id is None:
                        count(cand["reason"], channel_name, "no_match")
                        continue
                    stored = store(
                        check, cand, new_videos[cand["video_id"]], song_id, meta,
                        "create" if song_id > newest_song_id else "attach",
                    )
                    if song_id > newest_song_id:
                        summary["created"] += 1
                        summary["created_songs"].append(stored)
                    else:
                        summary["rescued"] += 1
                        summary["attached"].append(stored)
                    created_any = True
                if not dry_run:
                    conn.commit()
            return created_any

        attach_passes()
        if create_songs and create_pass():
            attach_passes()

        for check in checks:
            for upload in check["pending"]:
                count(upload["reason"], check["row"]["display_name"], "no_match")
        if dry_run:
            conn.execute("ROLLBACK TO recheck_dry_run")
            conn.execute("RELEASE recheck_dry_run")
        elif not shutdown.requested():
            conn.executemany(
                "UPDATE channels SET rejected_rules_digest = ? WHERE channel_id = ?",
                [(check["digest"], check["row"]["channel_id"]) for check in checks if check["complete"]],
            )
            conn.commit()
        return summary
    finally:
        conn.close()
