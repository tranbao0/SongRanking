"""
YouTube playlist helpers: idempotent playlist and playlist-item writes, the
chart-to-playlist table from data/charts.yaml, and the channel upload organizer.
"""

import re
from pathlib import Path

import yaml

from shared import config

PAGE_SIZE = 50
LIST_UNITS = 1
INSERT_UNITS = 50
FILED_PRIVACY = "public"


class NonPublicVideoError(ValueError):
    """A public playlist shows its videos to everyone, so it must hold only public videos."""


def _pages(method, **params):
    """Yield (items, response) for each page of a YouTube list call."""
    page_token = None
    while True:
        request_params = dict(params, maxResults=PAGE_SIZE)
        if page_token:
            request_params["pageToken"] = page_token
        response = method(**request_params).execute() or {}
        yield response.get("items") or [], response
        page_token = response.get("nextPageToken")
        if not page_token:
            return


def _title_key(title: str) -> str:
    return " ".join(str(title).split()).casefold()


def _validate_title(title: str) -> str:
    cleaned = " ".join(str(title or "").split())
    if not cleaned:
        raise ValueError("Playlist title must not be empty")
    return cleaned


def find_playlists(youtube, usage: dict | None = None) -> dict[str, str]:
    """Map each of the channel's playlist titles (case-insensitive key) to its playlist id."""
    found: dict[str, str] = {}
    for items, _ in _pages(youtube.playlists().list, part="snippet,status", mine=True):
        if usage is not None:
            usage["list"] = usage.get("list", 0) + 1
        for item in items:
            title = (item.get("snippet") or {}).get("title")
            playlist_id = item.get("id")
            if isinstance(title, str) and isinstance(playlist_id, str):
                found.setdefault(_title_key(title), playlist_id)
    return found


def ensure_playlist(youtube, title: str, description: str = "", privacy: str = "public") -> str:
    """Return the id of the channel playlist with this title, and create it only when none exists."""
    cleaned = _validate_title(title)
    existing = find_playlists(youtube).get(_title_key(cleaned))
    if existing:
        return existing
    response = youtube.playlists().insert(
        part="snippet,status",
        body={
            "snippet": {"title": cleaned, "description": description or ""},
            "status": {"privacyStatus": privacy},
        },
    ).execute()
    playlist_id = (response or {}).get("id")
    if not isinstance(playlist_id, str) or not playlist_id:
        raise RuntimeError(f"YouTube did not return an id for the new playlist {cleaned!r}")
    print(f"Created playlist: {cleaned} ({playlist_id})")
    return playlist_id


def playlist_video_ids(youtube, playlist_id: str, usage: dict | None = None) -> set[str]:
    video_ids: set[str] = set()
    for items, _ in _pages(youtube.playlistItems().list, part="snippet", playlistId=playlist_id):
        if usage is not None:
            usage["list"] = usage.get("list", 0) + 1
        for item in items:
            video_id = ((item.get("snippet") or {}).get("resourceId") or {}).get("videoId")
            if isinstance(video_id, str):
                video_ids.add(video_id)
    return video_ids


def find_playlist_privacy(youtube, playlist_id: str) -> str:
    response = youtube.playlists().list(part="status", id=playlist_id, maxResults=1).execute() or {}
    items = response.get("items") or []
    return ((items[0].get("status") or {}).get("privacyStatus") or "") if items else ""


def add_video_to_playlist(
    youtube,
    playlist_id: str,
    video_id: str,
    existing_ids: set[str] | None = None,
    *,
    video_privacy: str,
    playlist_privacy: str | None = None,
) -> bool:
    """Add a video to a playlist unless it is already there. Return True when it was added.

    Raise NonPublicVideoError for a video that is not public when the playlist is public.
    """
    if video_privacy != FILED_PRIVACY:
        if playlist_privacy is None:
            playlist_privacy = find_playlist_privacy(youtube, playlist_id)
        # An unknown playlist privacy counts as public.
        if playlist_privacy not in ("unlisted", "private"):
            raise NonPublicVideoError(
                f"The video {video_id} is {video_privacy or 'not public'} and the playlist is public"
            )
    current = existing_ids if existing_ids is not None else playlist_video_ids(youtube, playlist_id)
    if video_id in current:
        return False
    youtube.playlistItems().insert(
        part="snippet",
        body={
            "snippet": {
                "playlistId": playlist_id,
                "resourceId": {"kind": "youtube#video", "videoId": video_id},
            }
        },
    ).execute()
    current.add(video_id)
    return True


def _load_chart_entries(charts_file: Path | None = None) -> list[dict]:
    path = charts_file if charts_file is not None else config.CHARTS_FILE
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or []
    if not isinstance(raw, list):
        return []
    return [item for item in raw if isinstance(item, dict) and isinstance(item.get("name"), str)]


def chart_playlists(charts_file: Path | None = None) -> dict[str, str]:
    """Map each chart name to its series playlist from data/charts.yaml."""
    out: dict[str, str] = {}
    for entry in _load_chart_entries(charts_file):
        playlist = entry.get("playlist")
        if isinstance(playlist, str) and playlist.strip():
            out[entry["name"]] = " ".join(playlist.split())
    return out


def title_rules(charts_file: Path | None = None) -> list[tuple[str, re.Pattern, str]]:
    """Return (chart name, title pattern, playlist) for each chart with an upload_title_pattern."""
    rules = []
    for entry in _load_chart_entries(charts_file):
        pattern = entry.get("upload_title_pattern")
        playlist = entry.get("playlist")
        if pattern is None:
            continue
        if not isinstance(playlist, str) or not playlist.strip():
            raise ValueError(f"Chart {entry['name']!r} upload_title_pattern needs a playlist")
        try:
            compiled = re.compile(str(pattern), re.IGNORECASE)
        except re.error as err:
            raise ValueError(f"Chart {entry['name']!r} upload_title_pattern is not a valid pattern: {err}") from err
        rules.append((entry["name"], compiled, " ".join(playlist.split())))
    return rules


def list_channel_uploads(youtube, usage: dict | None = None) -> list[dict]:
    """Return id, title, privacy, and publish time for every upload on the signed-in channel."""
    response = youtube.channels().list(part="contentDetails", mine=True).execute() or {}
    if usage is not None:
        usage["list"] = usage.get("list", 0) + 1
    channels = response.get("items") or []
    if not channels:
        raise RuntimeError("The signed-in YouTube account has no channel")
    uploads_id = ((channels[0].get("contentDetails") or {}).get("relatedPlaylists") or {}).get("uploads")
    if not uploads_id:
        raise RuntimeError("YouTube did not return the channel's uploads playlist")

    video_ids: list[str] = []
    for items, _ in _pages(youtube.playlistItems().list, part="contentDetails", playlistId=uploads_id):
        if usage is not None:
            usage["list"] = usage.get("list", 0) + 1
        for item in items:
            video_id = (item.get("contentDetails") or {}).get("videoId")
            if isinstance(video_id, str) and video_id not in video_ids:
                video_ids.append(video_id)

    videos: list[dict] = []
    for start in range(0, len(video_ids), PAGE_SIZE):
        batch = video_ids[start:start + PAGE_SIZE]
        response = youtube.videos().list(part="snippet,status", id=",".join(batch), maxResults=PAGE_SIZE).execute() or {}
        if usage is not None:
            usage["list"] = usage.get("list", 0) + 1
        by_id = {item.get("id"): item for item in response.get("items") or []}
        for video_id in batch:
            item = by_id.get(video_id)
            if item is None:
                continue
            snippet = item.get("snippet") or {}
            status = item.get("status") or {}
            videos.append({
                "video_id": video_id,
                "title": snippet.get("title") or "",
                "privacy": status.get("privacyStatus") or "",
                "published_at": snippet.get("publishedAt") or "",
            })
    return videos


def plan_organize(youtube, charts_file: Path | None = None) -> dict:
    """Map each channel upload to its series playlist and list what is missing. Makes only list calls."""
    rules = title_rules(charts_file)
    usage: dict = {"list": 0}
    videos = list_channel_uploads(youtube, usage)
    playlists = find_playlists(youtube, usage)
    members: dict[str, set[str]] = {}

    rows = []
    for video in videos:
        row = dict(video, playlist=None, status="", reason="")
        targets = sorted({playlist for _, pattern, playlist in rules if pattern.search(video["title"])})
        if video["privacy"] != FILED_PRIVACY:
            row.update(
                playlist=targets[0] if len(targets) == 1 else None,
                status="skipped",
                reason=f"video is {video['privacy'] or 'not public'}",
            )
        elif not targets:
            row.update(status="unmatched", reason="no chart title pattern matches")
        elif len(targets) > 1:
            row.update(status="ambiguous", reason="matches " + ", ".join(targets))
        else:
            row["playlist"] = targets[0]
            playlist_id = playlists.get(_title_key(targets[0]))
            if playlist_id is not None and playlist_id not in members:
                members[playlist_id] = playlist_video_ids(youtube, playlist_id, usage)
            if playlist_id is not None and video["video_id"] in members[playlist_id]:
                row["status"] = "in_playlist"
            else:
                row["status"] = "add"
        rows.append(row)

    missing = sorted(
        {row["playlist"] for row in rows if row["status"] == "add" and _title_key(row["playlist"]) not in playlists}
    )
    adds = sum(1 for row in rows if row["status"] == "add")
    return {
        "rows": rows,
        "playlists": playlists,
        "members": members,
        "missing_playlists": missing,
        "read_units": usage["list"] * LIST_UNITS,
        # An apply run lists the playlists again for each new playlist, then inserts.
        "apply_units": len(missing) * (INSERT_UNITS + LIST_UNITS) + adds * INSERT_UNITS,
    }


def apply_organize(youtube, plan: dict) -> dict:
    """Create the missing playlists and add the planned videos. Keep going past a failed item."""
    playlist_ids = {key: value for key, value in plan["playlists"].items()}
    members = {key: set(value) for key, value in plan["members"].items()}
    created, added, errors = [], [], []
    for title in plan["missing_playlists"]:
        try:
            playlist_ids[_title_key(title)] = ensure_playlist(youtube, title)
            created.append(title)
        except Exception as err:
            errors.append(f"Could not create playlist {title!r}: {err}")
    for row in plan["rows"]:
        if row["status"] != "add":
            continue
        playlist_id = playlist_ids.get(_title_key(row["playlist"]))
        if playlist_id is None:
            errors.append(f"Skipped {row['video_id']}: playlist {row['playlist']!r} is missing")
            continue
        try:
            if add_video_to_playlist(youtube, playlist_id, row["video_id"], members.setdefault(playlist_id, set()),
                                     video_privacy=row["privacy"]):
                added.append(row["video_id"])
        except Exception as err:
            errors.append(f"Could not add {row['video_id']} to {row['playlist']!r}: {err}")
    return {"created": created, "added": added, "errors": errors}
