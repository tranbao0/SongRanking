"""
Reusable YouTube Data API v3 resumable uploader with OAuth 2.0 Desktop App
authentication, metadata and scheduled-publish validation, and chart-aware
chapter tracklist generation.
"""

import csv
import http.client
import json
import logging
import math
import os
import re
import secrets
import stat
import subprocess
import sys
import time
import unicodedata
import webbrowser
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import yaml

import charts
from shared import config, render_meta, shutdown, title_cleaner, youtube_playlists
from shared.text_norm import format_act_display_name, normalize_text
from shared.title_cleaner import require_finished_credits

UPLOAD_SCOPE = "https://www.googleapis.com/auth/youtube.upload"
YOUTUBE_SCOPE = "https://www.googleapis.com/auth/youtube"
SCOPES = [YOUTUBE_SCOPE]
CHUNK_SIZE = 16 * 1024 * 1024
RETRIABLE_STATUS_CODES = frozenset({500, 502, 503, 504})
MAX_CHUNK_RETRIES = 5
MAX_TITLE_CHARS = 100
MAX_DESCRIPTION_BYTES = 5000
MAX_TAGS_CHARS = 500
MAX_THUMBNAIL_BYTES = 2 * 1024 * 1024
THUMBNAIL_MIMETYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
}
SIBLING_THUMBNAIL_NAMES = ("thumbnail.jpg", "{stem}-thumb.jpg", "{stem}-thumb.png")
PRIVACY_CHOICES = ("unlisted", "private", "public")
PLAYBACK_ORDER_CHOICES = ("reverse", "forward")
DEFAULT_CATEGORY_ID = "10"
DEFAULT_PRIVACY = "unlisted"
DEFAULT_CLIP_DURATION = 15.0
DEFAULT_OVERLAP_SECONDS = 0.6
DEFAULT_PLAYBACK_ORDER = "reverse"

_OAUTH_TIMEOUT_SECONDS = 300
_OAUTH_SUCCESS_MESSAGE = "YouTube authorization complete. You may close this window."
_MONTH_TITLE_ABBR = (
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
)
_MONTH_TITLE_FULL = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)

_GENRE_LABELS = {
    "kpop": "K-pop",
    "jpop": "J-pop",
}

_GENRE_HASHTAGS = {
    "kpop": "#KPop",
    "jpop": "#JPop",
}
DEFAULT_GENRE_HASHTAG = "#KPop"
SHORTS_HASHTAG = "#Shorts"
SHORTS_COMMENT_CTA = "Which group or year should we rank next? Comment below."
MAX_YOUTUBE_HASHTAGS = 15
RANKED_OPENER_ARTISTS = 4
RELEASE_OPENER_ARTISTS = 3

_GENRE_SEARCH_TERMS = {
    "kpop": ("kpop", "k-pop"),
    "jpop": ("jpop", "j-pop"),
}
_GENRE_SHORTS_TAGS = {
    "kpop": "K-Pop Shorts",
    "jpop": "J-Pop Shorts",
}
# title_theme -> more search phrases people use for that theme; {genre} is the genre search term.
_THEME_SEARCH_PHRASES = {
    "group debut": ("{genre} debut songs", "most viewed {genre} debut songs", "{genre} debut mv", "{genre} debuts"),
}
# act_category -> (acts, songs) as people search them: "kpop girl groups", "kpop girl group songs".
_ACT_CATEGORY_SEARCH_TERMS = {
    "girl_group": ("girl groups", "girl group songs"),
    "boy_group": ("boy groups", "boy group songs"),
    "female_solo": ("female soloists", "female solo songs"),
    "male_solo": ("male soloists", "male solo songs"),
    "female": ("female artists", "female artist songs"),
    "male": ("male artists", "male artist songs"),
}
DEFAULT_TAG_ARTISTS = 15
DEFAULT_TAG_SONGS = 15
MAX_TAG_CHARS = 100
_HASHTAG_TOKEN_RE = re.compile(r"#(\w+)")

_VIDEO_KIND_LABELS = {
    "mv": "music videos",
    "live_clip": "live clips",
    "audio": "audio tracks",
    "performance": "performance videos",
    "dance_practice": "dance practices",
    "stage": "stage videos",
    "lyric": "lyric videos",
    "visualizer": "visualizers",
    "other": "uploads",
}


def _build_ranked_description_intro(
    genre_label: str,
    *,
    metric: str,
    window_days: int | None = None,
    published_within_days: int | None = None,
) -> str:
    if published_within_days is None:
        scope = f"{genre_label} songs"
    elif (
        isinstance(published_within_days, int)
        and not isinstance(published_within_days, bool)
        and published_within_days > 0
    ):
        day_word = "day" if published_within_days == 1 else "days"
        scope = f"{genre_label} songs released in the last {published_within_days} {day_word}"
    else:
        return ""

    rules_note = (
        " Only single-song official uploads count, excluding unofficial fan uploads and "
        "multi-song medleys, and View Sources shows under 1% for smaller counted sources."
    )

    if metric == "cumulative":
        return (
            f"This chart ranks {scope} by total YouTube views across all official uploads "
            "for each track. Each song's total combines its official music video, performance "
            "video, dance practice, live clip, lyric video, and official audio from artist, "
            "label, TV, live-session, and official broadcast performance channels. Official "
            f"collaborations with international artists count when a {genre_label} artist is "
            f"credited on the track.{rules_note}"
        )
    if (
        metric == "gained"
        and isinstance(window_days, int)
        and not isinstance(window_days, bool)
        and window_days > 0
    ):
        day_word = "day" if window_days == 1 else "days"
        return (
            f"This chart ranks {scope} by YouTube views gained over the last {window_days} "
            f"{day_word} across all official uploads for each track. Each song's count combines "
            "its official music video, performance video, dance practice, live clip, lyric "
            "video, and official audio from artist, label, TV, live-session, and official "
            "broadcast performance channels. Official collaborations with international artists "
            f"count when a {genre_label} artist is credited on the track.{rules_note}"
        )
    return ""


RANKED_DESCRIPTION_INTRO = _build_ranked_description_intro("K-pop", metric="cumulative")


def _build_unranked_description_intro(
    genre_label: str,
    definition: dict,
    *,
    target_date: date | str | None = None,
) -> str:
    raw_kinds = definition.get("required_video_kinds")
    if raw_kinds is None or (isinstance(raw_kinds, (list, tuple, set, frozenset)) and not raw_kinds):
        kinds_phrase = "songs"
    elif isinstance(raw_kinds, (list, tuple, set, frozenset)):
        labels: list[str] = []
        seen: set[str] = set()
        for item in raw_kinds:
            if not isinstance(item, str):
                return ""
            key = item.strip().lower()
            label = _VIDEO_KIND_LABELS.get(key)
            if not label:
                return ""
            if key not in seen:
                seen.add(key)
                labels.append(label)
        if len(labels) == 1:
            kinds_phrase = labels[0]
        elif len(labels) == 2:
            kinds_phrase = f"{labels[0]} and {labels[1]}"
        else:
            kinds_phrase = f"{', '.join(labels[:-1])}, and {labels[-1]}"
    else:
        return ""

    target_date_only = bool(definition.get("target_date_only"))
    latest_release_date_only = bool(definition.get("latest_release_date_only"))
    if target_date_only and latest_release_date_only:
        return ""
    if target_date_only:
        if target_date is not None:
            window_clause = f" released on {format_empty_release_date(target_date)}"
        else:
            window_clause = " released on that day"
    elif latest_release_date_only:
        window_clause = " released on the latest release date"
    elif definition.get("published_within_days") is not None:
        days = definition["published_within_days"]
        if isinstance(days, bool) or not isinstance(days, int) or days <= 0:
            return ""
        day_word = "day" if days == 1 else "days"
        window_clause = f" released in the last {days} {day_word}"
    else:
        window_clause = ""

    raw_limit = definition.get("limit")
    if raw_limit is None:
        cap_phrase = "tracks"
    elif isinstance(raw_limit, int) and not isinstance(raw_limit, bool) and raw_limit > 0:
        track_word = "track" if raw_limit == 1 else "tracks"
        cap_phrase = f"up to {raw_limit} {track_word}"
    else:
        return ""

    raw_order = definition.get("playback_order")
    if raw_order is None:
        order = DEFAULT_PLAYBACK_ORDER
    elif isinstance(raw_order, str) and raw_order.strip().lower() in PLAYBACK_ORDER_CHOICES:
        order = raw_order.strip().lower()
    else:
        return ""

    metric = str(definition.get("metric") or "").strip().lower()
    if metric == "newest":
        order_phrase = "from newest to oldest" if order == "forward" else "from oldest to newest"
    elif metric == "cumulative":
        order_phrase = (
            "from highest to lowest total YouTube views"
            if order == "forward"
            else "from lowest to highest total YouTube views"
        )
    elif metric == "gained":
        window_days = definition.get("window_days")
        if isinstance(window_days, bool) or not isinstance(window_days, int) or window_days <= 0:
            return ""
        day_word = "day" if window_days == 1 else "days"
        direction = "highest to lowest" if order == "forward" else "lowest to highest"
        order_phrase = f"from {direction} YouTube views gained in the last {window_days} {day_word}"
    else:
        return ""

    return (
        f"The list covers official {genre_label} {kinds_phrase}{window_clause}. "
        "Tracks come from artist, label, and distributor channels. "
        f"The video plays {cap_phrase} {order_phrase}."
    )


_GENRE_TITLE_LABELS = {
    "kpop": "K-Pop",
    "jpop": "J-Pop",
}

_ACT_CATEGORY_TITLE_LABELS = {
    "girl_group": "Girl Group",
    "boy_group": "Boy Group",
    "female_solo": "Female Solo",
    "male_solo": "Male Solo",
}

_EACH_ACT_TITLE_LABELS = {
    "girl_group": "Girl Group",
    "boy_group": "Boy Group",
}

_GENERATION_TITLE_RE = re.compile(r"^(\d+)(st|nd|rd|th)_gen$")

_WINDOWED_CHART_KEYS = (
    "release_year",
    "release_years",
    "published_within_days",
    "target_date_only",
    "latest_release_date_only",
)


def is_evergreen_long_form(definition: dict | None) -> bool:
    """
    True for a ranked all-time song chart that renders as a landscape video. Each run of
    such a chart is a new edition of the same ranking, so its upload carries the edition
    date in the title and the views date in the description.
    """
    if not definition:
        return False
    if str(definition.get("metric") or "").strip().lower() != "cumulative":
        return False
    if not _chart_ranked(definition):
        return False
    if str(definition.get("entity") or "song").strip().lower() != "song":
        return False
    if any(definition.get(key) for key in _WINDOWED_CHART_KEYS):
        return False
    return not _style_is_vertical(_chart_style_path(definition))


def _title_month_year(target_date: date | str | None) -> str:
    day = charts.parse_target_date(target_date)
    return f"{_MONTH_TITLE_ABBR[day.month - 1]} {day.year}"


def _evergreen_title_subject(definition: dict) -> str | None:
    genre = _GENRE_TITLE_LABELS.get(str(definition.get("genre") or "").strip().lower())
    if not genre:
        return None
    generation = definition.get("generation")
    if generation is not None:
        match = _GENERATION_TITLE_RE.match(str(generation).strip().lower())
        if not match:
            return None
        genre = f"{match.group(1)}{match.group(2)} Gen {genre}"
    category = definition.get("act_category")
    max_per_act = definition.get("max_per_act")
    theme = str(definition.get("title_theme") or "").strip()
    songs = f"{theme} Songs" if theme else "Songs"
    if max_per_act is not None:
        label = _EACH_ACT_TITLE_LABELS.get(str(category or "").strip().lower())
        if max_per_act != 1 or not label:
            return None
        return f"{genre} {songs} From Each {label}"
    if category is None:
        return f"{genre} {songs} of All Time"
    label = _ACT_CATEGORY_TITLE_LABELS.get(str(category).strip().lower())
    if not label:
        return None
    return f"{genre} {label} {songs} of All Time"


def default_chart_title(
    chart_name: str | None,
    *,
    active_count: int = 0,
    target_date: date | str | None = None,
    definition: dict | None = None,
) -> str | None:
    """Return the default upload title for a chart when none is supplied."""
    name = (chart_name or "").strip().lower()
    if name == "kpop_alltime":
        day = charts.parse_target_date(target_date)
        month_year = f"{_MONTH_TITLE_FULL[day.month - 1]} {day.year}"
        top_n = active_count if active_count > 0 else 200
        return f"The ACTUAL Top {top_n} Most Viewed K-Pop Songs of All Time ({month_year})"
    if definition is None and name:
        definition = _load_charts_map(config.CHARTS_FILE).get(name)
    if not is_evergreen_long_form(definition):
        return None
    subject = _evergreen_title_subject(definition)
    limit = definition.get("limit")
    if active_count > 0:
        top_n = active_count
    elif isinstance(limit, int) and not isinstance(limit, bool) and limit > 0:
        top_n = limit
    else:
        return None
    if not subject:
        return None
    return f"Top {top_n} Most Viewed {subject} ({_title_month_year(target_date)})"


def views_as_of_line(target_date: date | str | None = None) -> str:
    """The description line that dates an evergreen chart's view counts."""
    return f"Views as of {format_empty_release_date(target_date)}."


def default_chart_description_intro(
    chart_name: str | None,
    definition: dict | None = None,
    *,
    target_date: date | str | None = None,
) -> str:
    """Return the default opening description blurb when a chart matches known rules."""
    if definition is None:
        name = (chart_name or "").strip().lower()
        if not name:
            return ""
        definition = _load_charts_map(config.CHARTS_FILE).get(name)
        if definition is None:
            return ""

    genre_key = str(definition.get("genre") or "").strip().lower()
    genre_label = _GENRE_LABELS.get(genre_key)
    if not genre_label:
        return ""
    if (
        definition.get("release_year") is not None
        or definition.get("release_years") is not None
        or definition.get("act_category") is not None
        or definition.get("generation") is not None
        or definition.get("video_list") is not None
        or definition.get("entity") == "act"
    ):
        return ""

    ranked = _chart_ranked(definition)
    if not ranked:
        return _build_unranked_description_intro(
            genre_label,
            definition,
            target_date=target_date,
        )
    if definition.get("target_date_only") or definition.get("latest_release_date_only"):
        return ""

    metric = str(definition.get("metric") or "").strip().lower()
    return _build_ranked_description_intro(
        genre_label,
        metric=metric,
        window_days=definition.get("window_days"),
        published_within_days=definition.get("published_within_days"),
    )


def format_empty_release_date(target_date: date | str | None = None) -> str:
    """Format a target release date as `<Mon D, YYYY>` (e.g. `Dec 6, 2026`)."""
    day = charts.parse_target_date(target_date)
    return f"{_MONTH_TITLE_ABBR[day.month - 1]} {day.day}, {day.year}"


class AuthorizationTimeoutError(TimeoutError):
    """The browser sign-in did not reach the local callback before the deadline."""


class MissingScopeError(PermissionError):
    """The saved YouTube sign-in does not allow playlist changes."""


def _token_scopes(raw_token: dict) -> set[str]:
    raw = raw_token.get("scopes")
    if isinstance(raw, str):
        raw = raw.split()
    if not isinstance(raw, (list, tuple)):
        return set()
    return {scope for scope in raw if isinstance(scope, str)}


def _assert_outside_repo(path: Path) -> Path:
    expanded = Path(path).expanduser()
    resolved = expanded.resolve()
    lexical = Path(os.path.abspath(str(expanded)))
    repo_root = config.REPO_ROOT.resolve()
    repo_lexical = Path(os.path.abspath(str(config.REPO_ROOT)))
    if (
        resolved.is_relative_to(repo_root)
        or lexical.is_relative_to(repo_root)
        or lexical.is_relative_to(repo_lexical)
    ):
        raise ValueError(
            "YouTube OAuth credential and token paths must stay outside the repository root"
        )
    return resolved


def _is_posix() -> bool:
    return os.name == "posix"


def _ensure_owner_only_dir(directory: Path) -> Path:
    resolved = _assert_outside_repo(directory)
    resolved.mkdir(parents=True, exist_ok=True, mode=0o700)
    if _is_posix() and stat.S_IMODE(resolved.stat().st_mode) != 0o700:
        os.chmod(resolved, 0o700)
    return resolved


def _tighten_file_permissions(path: Path) -> None:
    if _is_posix() and path.is_file() and stat.S_IMODE(path.stat().st_mode) != 0o600:
        os.chmod(path, 0o600)


def _save_token_atomic(token_path: Path, token_json: str) -> None:
    resolved = _assert_outside_repo(token_path)
    config_dir = _assert_outside_repo(config.user_config_dir())
    if resolved.parent == config_dir:
        _ensure_owner_only_dir(config_dir)
    else:
        resolved.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = resolved.parent / f".{resolved.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    replaced = False
    try:
        with os.fdopen(fd, "wb") as handle:
            fd = -1
            if _is_posix():
                os.chmod(tmp_path, 0o600)
            handle.write(token_json.encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, resolved)
        replaced = True
    finally:
        if fd != -1:
            os.close(fd)
        if not replaced:
            tmp_path.unlink(missing_ok=True)


def get_authenticated_service(
    client_secret_path: Path | None = None,
    token_path: Path | None = None,
    *,
    need_playlists: bool = False,
    interactive: bool | None = None,
):
    from google.auth.exceptions import RefreshError
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow, WSGITimeoutError
    from googleapiclient.discovery import build

    resolved_secret = _assert_outside_repo(
        Path(client_secret_path) if client_secret_path is not None else config.youtube_client_secret_path()
    )
    resolved_token = _assert_outside_repo(
        Path(token_path) if token_path is not None else config.youtube_token_path()
    )

    config_dir = _assert_outside_repo(config.user_config_dir())
    if config_dir.is_dir():
        _ensure_owner_only_dir(config_dir)
    credential_paths = (
        config.youtube_client_secret_path(),
        config.youtube_token_path(),
        resolved_secret,
        resolved_token,
    )
    for path in credential_paths:
        resolved = path.resolve()
        if resolved.parent == config_dir:
            _tighten_file_permissions(resolved)

    creds = None
    if resolved_token.is_file():
        try:
            raw_token = json.loads(resolved_token.read_text(encoding="utf-8"))
            if not isinstance(raw_token, dict):
                raise ValueError("Token file must contain a JSON object")
            # Scopes come from the token file, so a refresh asks only for what the user granted.
            creds = Credentials.from_authorized_user_info(raw_token)
        except (ValueError, OSError, TypeError, AttributeError, KeyError):
            resolved_token.unlink(missing_ok=True)
            creds = None
        if creds is not None and need_playlists and YOUTUBE_SCOPE not in _token_scopes(raw_token):
            if interactive is None:
                interactive = sys.stdin is not None and sys.stdin.isatty()
            if not interactive:
                raise MissingScopeError(
                    f"The saved YouTube sign-in at {resolved_token} does not allow playlist changes. "
                    "Run `python run.py playlists` in a terminal and sign in again to allow them."
                )
            print(
                "The saved YouTube sign-in does not allow playlist changes. Sign in again to allow them.",
                file=sys.stderr,
                flush=True,
            )
            # The old token stays on disk until the new sign-in replaces it.
            creds = None

    if creds is not None and not creds.valid:
        if creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
                _save_token_atomic(resolved_token, creds.to_json())
            except RefreshError:
                resolved_token.unlink(missing_ok=True)
                creds = None
        else:
            creds = None

    if creds is None or not creds.valid:
        if not resolved_secret.is_file():
            raise FileNotFoundError(
                f"YouTube OAuth client secret not found at {resolved_secret}. "
                "Download a Google Cloud OAuth 2.0 Desktop App client_secret.json and save it there "
                "(default location: ~/.config/SongRanking/client_secret.json)."
            )
        # The loopback URL is assigned just before the flow builds the sign-in link.
        class BrowserFlow(InstalledAppFlow):
            def authorization_url(self, **kwargs):
                url, state = super().authorization_url(**kwargs)
                print(
                    "Open this link to sign in to YouTube. In WSL, use your Windows browser.",
                    url,
                    sep="\n",
                    file=sys.stderr,
                    flush=True,
                )
                try:
                    webbrowser.get().open(url, new=1, autoraise=True)
                except (webbrowser.Error, OSError):
                    pass
                return url, state

        flow = BrowserFlow.from_client_secrets_file(str(resolved_secret), SCOPES)
        # The callback request log includes the authorization code.
        flow_logger = logging.getLogger("google_auth_oauthlib.flow")
        previous_level = flow_logger.level
        flow_logger.setLevel(max(previous_level, logging.WARNING))
        try:
            creds = flow.run_local_server(
                host="127.0.0.1",
                port=0,
                open_browser=False,
                authorization_prompt_message=None,
                timeout_seconds=_OAUTH_TIMEOUT_SECONDS,
                success_message=_OAUTH_SUCCESS_MESSAGE,
            )
        except WSGITimeoutError:
            raise AuthorizationTimeoutError("YouTube sign-in timed out. Run the upload again to retry.") from None
        finally:
            flow_logger.setLevel(previous_level)
        _save_token_atomic(resolved_token, creds.to_json())

    return build("youtube", "v3", credentials=creds)


def validate_video_file(video_path: str | Path) -> Path:
    path = Path(video_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Video path is not a regular file: {path}")
    if path.stat().st_size <= 0:
        raise ValueError(f"Video file is empty (0 bytes): {path}")
    return path


def validate_thumbnail_file(thumbnail_path: str | Path) -> tuple[Path, str, int]:
    path = Path(thumbnail_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Thumbnail file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Thumbnail path is not a regular file: {path}")
    suffix = path.suffix.lower()
    mimetype = THUMBNAIL_MIMETYPES.get(suffix)
    if mimetype is None:
        allowed = ", ".join(sorted(THUMBNAIL_MIMETYPES))
        raise ValueError(
            f"Unsupported thumbnail format '{suffix or '(none)'}' (expected one of {allowed})"
        )
    size_bytes = path.stat().st_size
    if size_bytes <= 0:
        raise ValueError(f"Thumbnail file is empty (0 bytes): {path}")
    if size_bytes > MAX_THUMBNAIL_BYTES:
        raise ValueError(
            f"Thumbnail file exceeds {MAX_THUMBNAIL_BYTES} bytes (2 MB) limit ({size_bytes} bytes): {path}"
        )
    return path, mimetype, size_bytes


def probe_video_size(video_path: str | Path) -> tuple[int, int] | None:
    """Return `(width, height)` of the first video stream, or None when ffprobe cannot read it."""
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x",
        str(video_path),
    ]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    try:
        width, height = (int(v) for v in result.stdout.strip().splitlines()[0].split("x")[:2])
    except (ValueError, IndexError):
        return None
    return (width, height) if width > 0 and height > 0 else None


def find_sibling_thumbnail(video_path: Path) -> tuple[Path | None, list[str]]:
    """Return the first valid thumbnail beside the video in SIBLING_THUMBNAIL_NAMES order, plus skip notices."""
    notices: list[str] = []
    for pattern in SIBLING_THUMBNAIL_NAMES:
        candidate = video_path.parent / pattern.format(stem=video_path.stem)
        if not candidate.is_file():
            continue
        try:
            validate_thumbnail_file(candidate)
        except ValueError as exc:
            notices.append(f"Notice: skipped sibling thumbnail: {exc}")
            continue
        return candidate, notices
    return None, notices


def resolve_sibling_thumbnail(video_path: Path) -> tuple[Path | None, list[str]]:
    """Pick the sibling thumbnail for a landscape video; vertical Shorts never get one."""
    candidate, notices = find_sibling_thumbnail(video_path)
    if candidate is None:
        return None, notices
    size = probe_video_size(video_path)
    if size is None:
        notices.append(
            f"Notice: could not read the video frame size, so {candidate} is not attached. "
            "Use --thumbnail to attach it."
        )
        return None, notices
    width, height = size
    if height > width:
        notices.append(f"Thumbnail: vertical video, so {candidate} is not attached.")
        return None, notices
    notices.append(f"Thumbnail: attaching sibling {candidate}")
    return candidate, notices


def validate_title(title: str) -> str:
    cleaned = title.strip()
    if not cleaned:
        raise ValueError("Video title must not be empty")
    if len(cleaned) > MAX_TITLE_CHARS:
        raise ValueError(f"Video title exceeds {MAX_TITLE_CHARS} characters ({len(cleaned)})")
    if "<" in cleaned or ">" in cleaned:
        raise ValueError("Video title must not contain '<' or '>'")
    return cleaned


def validate_manual_description(description: str) -> str:
    text = description.replace("\r\n", "\n").replace("\r", "\n").rstrip()
    if "<" in text or ">" in text:
        raise ValueError("Description must not contain '<' or '>'")
    byte_len = len(text.encode("utf-8"))
    if byte_len > MAX_DESCRIPTION_BYTES:
        raise ValueError(
            f"Description exceeds {MAX_DESCRIPTION_BYTES} UTF-8 bytes ({byte_len})"
        )
    return text


def _tag_chars(tag: str) -> int:
    return len(tag) + (2 if any(c.isspace() for c in tag) else 0)


def tags_char_count(tags: list[str]) -> int:
    """Length YouTube counts toward the 500-char tag limit: multi-word tags get quotes, plus comma separators."""
    return sum(_tag_chars(t) for t in tags) + max(0, len(tags) - 1)


def parse_tags(raw_tags: str | list[str] | tuple[str, ...] | None) -> list[str]:
    if raw_tags is None:
        return []
    chunks = [raw_tags] if isinstance(raw_tags, str) else list(raw_tags)
    tags: list[str] = []
    seen: set[str] = set()
    for chunk in chunks:
        for part in str(chunk).split(","):
            cleaned = part.strip()
            if not cleaned:
                continue
            if "<" in cleaned or ">" in cleaned:
                raise ValueError("Tags must not contain '<' or '>'")
            key = cleaned.casefold()
            if key in seen:
                continue
            seen.add(key)
            tags.append(cleaned)

    total_chars = tags_char_count(tags)
    if total_chars > MAX_TAGS_CHARS:
        raise ValueError(
            f"Combined tag length exceeds {MAX_TAGS_CHARS} characters ({total_chars})"
        )
    return tags


def validate_category_id(category_id: str) -> str:
    cleaned = str(category_id).strip()
    if not cleaned or not (cleaned.isascii() and cleaned.isdigit()):
        raise ValueError(f"Category ID must be numeric: {category_id!r}")
    return cleaned


def normalize_publish_at(publish_at: str, *, now: datetime | None = None) -> str:
    text = publish_at.strip()
    if not text:
        raise ValueError("publish_at must be a timezone-aware ISO-8601 timestamp")
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as err:
        raise ValueError(f"Invalid ISO-8601 publish_at timestamp: {publish_at!r}") from err
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(
            "publish_at must include a timezone offset or 'Z' (naive datetimes are not allowed)"
        )
    utc_dt = dt.astimezone(timezone.utc)
    current = now.astimezone(timezone.utc) if now is not None else datetime.now(timezone.utc)
    if utc_dt <= current:
        raise ValueError("publish_at must be in the future")
    return utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_privacy_and_schedule(
    privacy: str,
    publish_at: str | None = None,
    *,
    now: datetime | None = None,
) -> tuple[str, str | None, list[str]]:
    if privacy not in PRIVACY_CHOICES:
        raise ValueError(
            f"Invalid privacy status: {privacy!r} (expected one of {', '.join(PRIVACY_CHOICES)})"
        )
    notices: list[str] = []
    if publish_at is None:
        return privacy, None, notices

    normalized = normalize_publish_at(publish_at, now=now)
    effective_privacy = "private"
    if privacy != "private":
        notices.append(
            f"Notice: --publish-at requires privacyStatus='private' in YouTube Data API v3; "
            f"overriding requested privacy '{privacy}' to 'private'."
        )
    return effective_privacy, normalized, notices


def _load_charts_map(charts_file: Path) -> dict[str, dict]:
    if not charts_file.is_file():
        return {}
    raw = yaml.safe_load(charts_file.read_text(encoding="utf-8")) or []
    if not isinstance(raw, list):
        return {}
    return {
        item["name"]: item
        for item in raw
        if isinstance(item, dict) and isinstance(item.get("name"), str) and item["name"]
    }


def _read_style_overlap(style_path: Path) -> float:
    try:
        data = json.loads(style_path.read_text(encoding="utf-8"))
        transition = data.get("transition") if isinstance(data, dict) else None
        raw_duration = transition.get("duration") if isinstance(transition, dict) else None
        if raw_duration is not None and not isinstance(raw_duration, bool):
            val = float(raw_duration)
            if math.isfinite(val) and val >= 0.0:
                return val
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return DEFAULT_OVERLAP_SECONDS


def _read_style(style_path: Path) -> dict:
    try:
        data = json.loads(style_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _style_has_intro(style_path: Path) -> bool:
    """
    Mirror of render.overlay.is_vertical_stack and render.bookends.is_bookends_enabled:
    Shorts and landscape bookends both open with an intro pre-roll.
    """
    data = _read_style(style_path)
    bookends = data.get("bookends")
    return data.get("layout") == "vertical_stack" or bool(isinstance(bookends, dict) and bookends.get("enabled"))


def _style_is_vertical(style_path: Path) -> bool:
    return _read_style(style_path).get("layout") == "vertical_stack"


def _chart_ranked(entry: dict | None) -> bool:
    ranked = (entry or {}).get("ranked")
    return True if ranked is None else bool(ranked)


def _chart_style_path(
    entry: dict | None,
    *,
    templates_dir: Path | None = None,
    style_file: Path | None = None,
) -> Path:
    """The style file a chart renders with: its own style when it names one that exists, else the default."""
    resolved_templates_dir = templates_dir if templates_dir is not None else config.TEMPLATES_DIR
    chosen_style = style_file if style_file is not None else config.STYLE_FILE
    style_ref = (entry or {}).get("style")
    if isinstance(style_ref, str) and style_ref.strip():
        ref = style_ref.strip()
        candidates = [resolved_templates_dir / ref]
        if Path(ref).suffix == "":
            candidates.append(resolved_templates_dir / f"{ref}.json")
        candidates.append(config.REPO_ROOT / ref)
        for candidate in candidates:
            if candidate.is_file():
                return candidate
    return chosen_style


def _validate_playback_order(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError(
            f"Invalid playback_order: {value!r} (expected one of {', '.join(PLAYBACK_ORDER_CHOICES)})"
        )
    cleaned = value.strip().lower()
    if cleaned not in PLAYBACK_ORDER_CHOICES:
        raise ValueError(
            f"Invalid playback_order: {value!r} (expected one of {', '.join(PLAYBACK_ORDER_CHOICES)})"
        )
    return cleaned


def _resolve_chart_entry(
    csv_path: str | Path | None,
    chart_name: str | None = None,
    *,
    charts_file: Path | None = None,
    charts_dir: Path | None = None,
) -> tuple[str | None, dict | None]:
    resolved_charts_file = charts_file if charts_file is not None else config.CHARTS_FILE
    resolved_charts_dir = charts_dir if charts_dir is not None else config.CHARTS_DIR

    if chart_name is not None:
        charts_map = _load_charts_map(resolved_charts_file)
        if chart_name not in charts_map:
            raise ValueError(f"Unknown chart name in {resolved_charts_file.name}: {chart_name!r}")
        return chart_name, charts_map[chart_name]

    if csv_path is None:
        return None, None

    csv_p = Path(csv_path).expanduser()
    if (
        csv_p.resolve().parent == resolved_charts_dir.resolve()
        and csv_p.suffix.lower() == ".csv"
    ):
        charts_map = _load_charts_map(resolved_charts_file)
        if csv_p.stem in charts_map:
            return csv_p.stem, charts_map[csv_p.stem]
        name, year = charts.chart_name_for_csv_stem(csv_p.stem)
        if year is not None and (charts_map.get(name) or {}).get("release_year") is not None:
            return name, charts_map[name]
    return None, None


def infer_chart_settings(
    csv_path: str | Path,
    chart_name: str | None = None,
    *,
    playback_order: str | None = None,
    charts_file: Path | None = None,
    templates_dir: Path | None = None,
    style_file: Path | None = None,
    charts_dir: Path | None = None,
) -> dict:
    resolved_charts_file = charts_file if charts_file is not None else config.CHARTS_FILE
    resolved_charts_dir = charts_dir if charts_dir is not None else config.CHARTS_DIR

    resolved_name, entry = _resolve_chart_entry(
        csv_path,
        chart_name=chart_name,
        charts_file=resolved_charts_file,
        charts_dir=resolved_charts_dir,
    )

    ranked = _chart_ranked(entry)
    description_links = False
    clip_duration = DEFAULT_CLIP_DURATION
    chosen_style = _chart_style_path(entry, templates_dir=templates_dir, style_file=style_file)
    resolved_playback_order = DEFAULT_PLAYBACK_ORDER

    if entry is not None:
        description_links = entry.get("description_links") is True
        raw_clip = entry.get("clip_duration")
        if raw_clip is not None and not isinstance(raw_clip, bool):
            try:
                val = float(raw_clip)
                if math.isfinite(val) and val > 0.0:
                    clip_duration = val
            except (ValueError, TypeError):
                pass

        raw_order = entry.get("playback_order")
        if raw_order is not None:
            resolved_playback_order = _validate_playback_order(raw_order)

    if playback_order is not None:
        resolved_playback_order = _validate_playback_order(playback_order)

    overlap = _read_style_overlap(chosen_style)
    return {
        "chart_name": resolved_name,
        "ranked": ranked,
        "description_links": description_links,
        "clip_duration": clip_duration,
        "overlap": overlap,
        "playback_order": resolved_playback_order,
        "intro": _style_has_intro(chosen_style),
        "vertical": _style_is_vertical(chosen_style),
    }


def _parse_secs(value: str | None) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if ":" in text:
        parts = text.split(":")
        try:
            if len(parts) == 2:
                minutes = int(parts[0])
                seconds = float(parts[1])
                if minutes >= 0 and math.isfinite(seconds) and seconds >= 0.0:
                    return minutes * 60.0 + seconds
            elif len(parts) == 3:
                hours = int(parts[0])
                minutes = int(parts[1])
                seconds = float(parts[2])
                if hours >= 0 and minutes >= 0 and math.isfinite(seconds) and seconds >= 0.0:
                    return hours * 3600.0 + minutes * 60.0 + seconds
        except ValueError:
            return None
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    return val if math.isfinite(val) and val >= 0.0 else None


def format_chapter_timestamp(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def _sanitize_tracklist_field(text: str | None) -> str:
    if text is None:
        return ""
    cleaned = " ".join(str(text).replace("\r", " ").replace("\n", " ").split())
    return cleaned.replace("<", "(").replace(">", ")")


def _tracklist_video_link(url: str | None) -> str | None:
    try:
        parts = urlsplit((url or "").strip())
    except ValueError:
        return None
    if parts.scheme not in ("http", "https"):
        return None

    if parts.hostname == "youtu.be":
        video_id = parts.path.removeprefix("/")
    elif parts.hostname in ("youtube.com", "www.youtube.com", "m.youtube.com") and parts.path == "/watch":
        video_id = parse_qs(parts.query).get("v", [""])[0]
    else:
        return None

    if re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        return f"https://youtu.be/{video_id}"
    return None


def read_render_intro_duration(video_path: str | Path | None) -> float | None:
    """Song #0 intro pre-roll the render recorded for this video; None when no source has it."""
    if video_path is None:
        return None
    return render_meta.read_intro_duration(video_path)


def _computed_chapter_starts(rows, clip_duration: float, overlap: float, intro_duration: float) -> list[float]:
    """Chapter start seconds rebuilt from clip length and crossfade, for videos with no recorded song start times."""
    cursor = 0.0
    starts = []
    for idx, row in enumerate(rows):
        start_s = _parse_secs(row.get("start"))
        end_s = _parse_secs(row.get("end"))
        if start_s is not None and end_s is not None and end_s > start_s:
            clip_len = min(end_s - start_s, clip_duration)
        else:
            clip_len = clip_duration
        if idx == 0 and intro_duration > 0.0:
            clip_len += intro_duration
        starts.append(cursor)
        cursor += max(0.0, clip_len - overlap)
    return starts


def build_tracklist_lines(
    csv_path: str | Path,
    *,
    chart_name: str | None = None,
    ranked: bool | None = None,
    clip_duration: float | None = None,
    overlap: float | None = None,
    playback_order: str | None = None,
    charts_file: Path | None = None,
    templates_dir: Path | None = None,
    style_file: Path | None = None,
    charts_dir: Path | None = None,
    intro_duration: float | None = None,
    video_path: str | Path | None = None,
) -> list[tuple[str, str | None]]:
    lines, _, _ = _build_tracklist(
        csv_path,
        chart_name=chart_name,
        ranked=ranked,
        clip_duration=clip_duration,
        overlap=overlap,
        playback_order=playback_order,
        charts_file=charts_file,
        templates_dir=templates_dir,
        style_file=style_file,
        charts_dir=charts_dir,
        intro_duration=intro_duration,
        video_path=video_path,
    )
    return lines


def _build_tracklist(
    csv_path: str | Path,
    *,
    chart_name: str | None = None,
    ranked: bool | None = None,
    clip_duration: float | None = None,
    overlap: float | None = None,
    playback_order: str | None = None,
    charts_file: Path | None = None,
    templates_dir: Path | None = None,
    style_file: Path | None = None,
    charts_dir: Path | None = None,
    intro_duration: float | None = None,
    video_path: str | Path | None = None,
) -> tuple[list[tuple[str, str | None]], list[tuple[int, dict]], dict]:
    """Return the chapter lines, the (rank, row) pairs that got a chapter, and the chart settings used."""
    if playback_order is not None:
        _validate_playback_order(playback_order)

    path = Path(csv_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Tracklist CSV not found: {path}")
    if not path.is_file():
        raise ValueError(f"Tracklist CSV path is not a regular file: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        active_rows = []
        for row in reader:
            rank_str = (row.get("rank") or "").strip()
            if rank_str.isascii() and rank_str.isdigit():
                active_rows.append((int(rank_str), row))

    if not active_rows:
        raise ValueError(f"Tracklist CSV contains no active ranked rows: {path}")

    inferred = infer_chart_settings(
        path,
        chart_name=chart_name,
        playback_order=playback_order,
        charts_file=charts_file,
        templates_dir=templates_dir,
        style_file=style_file,
        charts_dir=charts_dir,
    )

    effective_ranked = inferred["ranked"] if ranked is None else bool(ranked)
    effective_clip_duration = (
        inferred["clip_duration"] if clip_duration is None else float(clip_duration)
    )
    effective_overlap = inferred["overlap"] if overlap is None else float(overlap)
    effective_playback_order = (
        inferred["playback_order"]
        if playback_order is None
        else _validate_playback_order(playback_order)
    )

    active_rows.sort(
        key=lambda item: item[0],
        reverse=(effective_playback_order != "forward"),
    )

    explicit_timing = clip_duration is not None or overlap is not None or intro_duration is not None
    song_starts = None
    if video_path is not None and not explicit_timing:
        song_starts = render_meta.read_song_starts(video_path)
    year_chart = all((row.get("chart_year") or "").strip() for _, row in active_rows)
    if year_chart and song_starts is None:
        raise ValueError(
            f"Cannot place chapters: {path} is a year-by-year chart, and its chapter times come only from "
            f"the song start times a render records. Upload final_compilation.mp4 from its render folder."
        )
    if song_starts is not None:
        missing = sorted(set(song_starts) - {rank_num for rank_num, _ in active_rows})
        if missing:
            raise ValueError(
                f"Cannot place chapters: {video_path} has ranks {missing} that are not active in {path}. "
                f"Use the CSV the render saved."
            )
        # A song that failed to render stays in the saved CSV but has no chapter.
        active_rows = [item for item in active_rows if item[0] in song_starts]
        active_rows.sort(key=lambda item: song_starts[item[0]])
        chapter_starts = [song_starts[rank_num] for rank_num, _ in active_rows]
    else:
        if video_path is not None and not explicit_timing and inferred["chart_name"] is None:
            raise ValueError(
                f"Cannot place chapters: {video_path} has no song start times in {render_meta.SIDECAR_NAME} "
                f"or its MP4 tags, and {path} is not a chart in {config.CHARTS_FILE.name}, so its clip "
                f"length and crossfade are unknown. Render the video again and upload that render."
            )
        if intro_duration is not None:
            effective_intro_duration = max(0.0, float(intro_duration))
        else:
            recorded = read_render_intro_duration(video_path)
            if recorded is None and video_path is not None and inferred["intro"]:
                raise ValueError(
                    f"Cannot place chapters: {video_path} has no {render_meta.SIDECAR_NAME} beside it "
                    f"and no intro length in its MP4 tags, and the chart style opens with an intro. "
                    f"Upload final_compilation.mp4 from its render folder."
                )
            effective_intro_duration = recorded or 0.0
        chapter_starts = _computed_chapter_starts(
            [row for _, row in active_rows], effective_clip_duration, effective_overlap, effective_intro_duration,
        )

    require_finished_credits([row for _, row in active_rows], source=str(path))

    settings = {**inferred, "ranked": effective_ranked}
    if year_chart:
        return _year_chapter_lines(active_rows, chapter_starts), active_rows, settings

    lines: list[tuple[str, str | None]] = []
    for (rank_num, row), chapter_start in zip(active_rows, chapter_starts):
        ts = format_chapter_timestamp(chapter_start)
        raw_act = (row.get("act") or "").strip()
        if raw_act:
            artist = _sanitize_tracklist_field(format_act_display_name(raw_act))
        else:
            artist = _sanitize_tracklist_field(row.get("artist"))
        song_title = _sanitize_tracklist_field(row.get("title"))
        if artist and song_title:
            label = f"{artist} - {song_title}"
        else:
            label = artist or song_title

        if effective_ranked:
            line = f"{ts} {rank_num}. {label}" if label else f"{ts} {rank_num}."
        else:
            line = f"{ts} {label}" if label else ts
        link = _tracklist_video_link(row.get("url")) if inferred["description_links"] else None
        lines.append((line, link))

    return lines, active_rows, settings


def _year_chapter_lines(
    active_rows: list[tuple[int, dict]],
    chapter_starts: list[float],
) -> list[tuple[str, str | None]]:
    """One `ts <year>` chapter per chart year, at the first song of that year in playback order."""
    return [
        (f"{format_chapter_timestamp(chapter_starts[index])} {year}", None)
        for index, year in charts.chart_year_starts([row for _, row in active_rows])
    ]


def _compact_ranked_tracklist_lines(
    tracklist_lines: list[tuple[str, str | None]],
) -> list[tuple[str, str | None]] | None:
    """Shorten `ts <rank>. Artist - Title` lines to `ts <rank>.` when all entries are ranked."""
    compact: list[tuple[str, str | None]] = []
    for chapter, _ in tracklist_lines:
        parts = chapter.split(" ", 2)
        if len(parts) < 2 or not (parts[1].endswith(".") and parts[1][:-1].isdigit()):
            return None
        compact.append((f"{parts[0]} {parts[1]}", None))
    return compact


def compose_description(
    base_description: str = "",
    tracklist_lines: list[tuple[str, str | None]] | None = None,
    *,
    max_bytes: int = MAX_DESCRIPTION_BYTES,
) -> tuple[str, int, int, int]:
    """Return the description, kept and dropped chapter counts, and dropped link count."""
    base_desc = validate_manual_description(base_description)
    remaining_bytes = max_bytes - len(base_desc.encode("utf-8"))
    if remaining_bytes < 0:
        raise ValueError(f"Description exceeds {max_bytes} UTF-8 bytes")
    if not tracklist_lines:
        return base_desc, 0, 0, 0

    def _fit_lines(entries: list[tuple[str, str | None]]) -> tuple[str, int, int, int]:
        rem = remaining_bytes
        count = 0
        sep = 2 if base_desc else 0
        for chapter, _ in entries:
            c_bytes = sep + len(chapter.encode("utf-8"))
            if c_bytes > rem:
                break
            rem -= c_bytes
            count += 1
            sep = 1

        dropped_chapters = len(entries) - count
        dropped_links = sum(link is not None for _, link in entries)
        out_lines = []
        keep_links = dropped_chapters == 0
        for chapter, link in entries[:count]:
            out_lines.append(chapter)
            if keep_links and link is not None:
                l_bytes = 1 + len(link.encode("utf-8"))
                if l_bytes <= rem:
                    out_lines.append(link)
                    rem -= l_bytes
                    dropped_links -= 1
                else:
                    keep_links = False

        tracklist = "\n".join(out_lines)
        final_text = f"{base_desc}\n\n{tracklist}" if base_desc and out_lines else base_desc or tracklist
        return final_text, count, dropped_chapters, dropped_links

    final_desc, chapter_count, truncated_chapters, omitted_links = _fit_lines(tracklist_lines)
    has_links = any(link is not None for _, link in tracklist_lines)
    if truncated_chapters > 0 and not has_links:
        compact_entries = _compact_ranked_tracklist_lines(tracklist_lines)
        if compact_entries is not None:
            compact_desc, compact_count, compact_trunc, compact_omitted = _fit_lines(compact_entries)
            if compact_count > chapter_count:
                return compact_desc, compact_count, compact_trunc, compact_omitted
    return final_desc, chapter_count, truncated_chapters, omitted_links


def artist_hashtag(name: str | None) -> str:
    """
    Turn an artist name into a YouTube hashtag: `(G)I-DLE` gives `#GIDLE`.
    Only letters (any script) and digits stay; a name that leaves nothing or only digits gives "".
    """
    text = normalize_text(name or "")
    kept = "".join(ch for ch in text if unicodedata.category(ch).startswith("L") or unicodedata.category(ch) == "Nd")
    if not kept or all(unicodedata.category(ch) == "Nd" for ch in kept):
        return ""
    return f"#{kept}"


def count_hashtags(text: str) -> int:
    """Count the hashtags YouTube reads in `text`; digit-only tags like `#1` are not hashtags."""
    return sum(
        any(not ch.isdigit() and ch != "_" for ch in match.group(1))
        for match in _HASHTAG_TOKEN_RE.finditer(text or "")
    )


def primary_credited_act(row: dict) -> str:
    """The first credited act of a chart row: the `act` column, else the lead name of the `artist` credit."""
    raw_act = normalize_text(row.get("act") or "").strip()
    name = raw_act or normalize_text(row.get("artist") or "").strip()
    if not raw_act and name:
        segments = title_cleaner._split_top_level_commas(name) or [name]
        parts, _ = title_cleaner._split_top_level_artist_credits(segments[0])
        core, _ = title_cleaner._peel_group_tags(parts[0])
        x_parts, _ = title_cleaner._split_x_collab_parts(core)
        name = title_cleaner._peel_group_tags(x_parts[0])[0].strip() or name
    # A bilingual name keeps its romanized half: "HanChaeMin (한채민)" and "한채민 (HanChaeMin)" both give
    # HanChaeMin. Parentheses that are part of the name stay: f(x), (G)I-DLE.
    spaced = title_cleaner._normalize_paren_spacing(name)
    gloss = title_cleaner._split_trailing_paren(spaced)
    if gloss and not spaced.startswith(f"{gloss[0]}("):
        outer, inner, _ = gloss
        if title_cleaner._has_latin(outer) and any(title_cleaner._has_letters_without_latin(ch) for ch in inner):
            # The gloss can hide a group tag: "SUNGTAE(POSTMEN)(성태(포스트맨))" gives SUNGTAE.
            name = title_cleaner._peel_group_tags(outer)[0]
        elif title_cleaner._has_letters_without_latin(outer) and title_cleaner._has_latin(inner):
            name = inner
    return name.strip()


def _row_views(row: dict) -> int:
    for key in ("views", "last_views"):
        raw = str(row.get(key) or "").strip().replace(",", "")
        if raw.isascii() and raw.isdigit() and int(raw) > 0:
            return int(raw)
    return 0


def select_artist_hashtags(
    rows: list[tuple[int, dict]],
    *,
    by_views: bool,
    limit: int,
) -> list[str]:
    """Hashtags for the top `limit` distinct lead acts, by views (rank breaks ties) or by rank."""
    return [artist_hashtag(name) for name in select_lead_acts(rows, by_views=by_views, limit=limit)]


def _ordered_rows(rows: list[tuple[int, dict]], *, by_views: bool) -> list[tuple[int, dict]]:
    if by_views:
        return sorted(rows, key=lambda item: (-_row_views(item[1]), item[0]))
    return sorted(rows, key=lambda item: item[0])


def select_lead_acts(
    rows: list[tuple[int, dict]],
    *,
    by_views: bool,
    limit: int,
) -> list[str]:
    """Names of the top `limit` distinct lead acts, by views (rank breaks ties) or by rank."""
    if limit <= 0:
        return []
    names: list[str] = []
    seen: set[str] = set()
    for _, row in _ordered_rows(rows, by_views=by_views):
        name = primary_credited_act(row)
        key = artist_hashtag(name).casefold()
        if not key or key in seen:
            continue
        seen.add(key)
        names.append(name)
        if len(names) >= limit:
            break
    return names


def _full_date(day: date) -> str:
    return f"{_MONTH_TITLE_FULL[day.month - 1]} {day.day}, {day.year}"


def _date_span(start: date, end: date) -> str:
    if start.year == end.year:
        return f"{_MONTH_TITLE_FULL[start.month - 1]} {start.day} to {_full_date(end)}"
    return f"{_full_date(start)} to {_full_date(end)}"


def _is_new_release_chart(definition: dict, ranked: bool) -> bool:
    metric = str(definition.get("metric") or "").strip().lower()
    return (
        metric == "newest"
        or bool(definition.get("target_date_only"))
        or bool(definition.get("latest_release_date_only"))
        or (not ranked and definition.get("published_within_days") is not None)
    )


def _release_window_sentence(definition: dict, genre_tag: str, target_day: date | None) -> str:
    days = definition.get("published_within_days")
    if target_day is not None and definition.get("target_date_only"):
        return f"These {genre_tag} songs came out on {_full_date(target_day)}."
    if (
        target_day is not None
        and isinstance(days, int)
        and not isinstance(days, bool)
        and days > 0
        and not definition.get("latest_release_date_only")
    ):
        if days == 1:
            return f"These {genre_tag} songs came out on {_full_date(target_day)}."
        start = target_day - timedelta(days=days - 1)
        return f"These {genre_tag} songs came out from {_date_span(start, target_day)}."
    if definition.get("latest_release_date_only"):
        return f"These are the latest {genre_tag} releases."
    return f"These are the newest {genre_tag} releases."


def _join_hashtags(tags: list[str], *, more: bool) -> str:
    if more:
        return f"{', '.join(tags)} and more"
    if len(tags) == 1:
        return tags[0]
    return f"{', '.join(tags[:-1])} and {tags[-1]}"


def build_description_opener(
    definition: dict | None,
    rows: list[tuple[int, dict]],
    *,
    ranked: bool = True,
    target_day: date | None = None,
    title: str = "",
    vertical: bool = False,
    max_hashtags: int = MAX_YOUTUBE_HASHTAGS,
) -> str:
    """
    Opening line for a generated description: the chart's lead acts as hashtags,
    then the genre hashtag, plus #Shorts on a vertical video whose title lacks it.
    """
    entry = definition or {}
    genre_tag = _GENRE_HASHTAGS.get(str(entry.get("genre") or "").strip().lower(), DEFAULT_GENRE_HASHTAG)
    shorts_tag = vertical and SHORTS_HASHTAG.casefold() not in (title or "").casefold() and max_hashtags >= 2
    if max_hashtags < 1:
        return ""
    new_release = _is_new_release_chart(entry, ranked)
    artist_limit = min(
        RELEASE_OPENER_ARTISTS if new_release else RANKED_OPENER_ARTISTS,
        max_hashtags - 1 - int(shorts_tag),
    )
    by_views = new_release or not ranked
    tags = select_artist_hashtags(rows, by_views=by_views, limit=artist_limit)
    listed = {tag.casefold() for tag in tags}
    more = any(artist_hashtag(primary_credited_act(row)).casefold() not in listed for _, row in rows)

    if new_release:
        window = _release_window_sentence(entry, genre_tag, target_day)
        opener = f"New releases from {_join_hashtags(tags, more=more)}. {window}" if tags else window
    elif tags:
        opener = f"Featuring {_join_hashtags(tags, more=more)} across {genre_tag}."
    else:
        opener = f"Featuring songs across {genre_tag}."
    if shorts_tag:
        opener = f"{opener} {SHORTS_HASHTAG}"
    return opener


def _clean_tag(text: str | None) -> str:
    """Tag text YouTube keeps as one tag: no commas, quotes, hashtags, angle brackets, or em dashes."""
    cleaned = normalize_text(text or "")
    for ch in ',"#<>\u2014':
        cleaned = cleaned.replace(ch, " ")
    return " ".join(cleaned.split())


_CREDIT_PAREN_RE = re.compile(r"^(feat|ft|featuring|with|prod)\b\.?", re.IGNORECASE)


def _song_search_title(title: str | None) -> str:
    """A song title as people search it: `Boy With Luv (작은 것들을 위한 시) (feat. Halsey)` gives `Boy With Luv`."""
    text = _sanitize_tracklist_field(title)
    while (split := title_cleaner._split_trailing_paren(text)) is not None:
        outer, inner, _ = split
        if not (title_cleaner._has_letters_without_latin(inner) or _CREDIT_PAREN_RE.match(inner)):
            break
        text = outer
    return text


def _release_year_of(row: dict) -> int | None:
    raw = str(row.get("release_date") or "").strip()[:4]
    return int(raw) if raw.isascii() and raw.isdigit() else None


def chart_release_year(
    definition: dict | None,
    rows: list[tuple[int, dict]] = (),
    *,
    csv_path: str | Path | None = None,
) -> int | None:
    """The release year a release_year chart covers: its own year, the CSV's year, its songs' year, or this year."""
    value = (definition or {}).get("release_year")
    if value is None:
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if csv_path is not None:
        _, year = charts.chart_name_for_csv_stem(Path(csv_path).stem)
        if year is not None:
            return year
    years = {_release_year_of(row) for _, row in rows}
    if len(years) == 1 and None not in years:
        return years.pop()
    return charts.today_kst().year


def _chart_search_phrases(
    definition: dict | None,
    *,
    ranked: bool,
    vertical: bool,
    target_day: date | None,
    release_year: int | None,
) -> list[str]:
    entry = definition or {}
    genre_key = str(entry.get("genre") or "").strip().lower()
    if genre_key not in _GENRE_SEARCH_TERMS:
        genre_key = "kpop"
    genre, genre_alt = _GENRE_SEARCH_TERMS[genre_key]
    phrases = [genre, genre_alt, f"{genre} songs", f"most viewed {genre} songs"]

    acts_term, songs_term = _ACT_CATEGORY_SEARCH_TERMS.get(
        str(entry.get("act_category") or "").strip().lower(), (None, None),
    )
    generation = str(entry.get("generation") or "").strip().lower().replace("_", " ")
    act_chart = str(entry.get("entity") or "").strip().lower() == "act"
    subject = (acts_term or "artists") if act_chart else (songs_term or "songs")
    theme = str(entry.get("title_theme") or "").strip().lower()
    if theme and not act_chart:
        subject = f"{theme} {subject}"
        phrases.extend([f"{genre} {subject}", f"most viewed {genre} {subject}", f"{genre} {theme}"])
        phrases.extend(text.format(genre=genre) for text in _THEME_SEARCH_PHRASES.get(theme, ()))
    if acts_term:
        phrases.append(f"{genre} {acts_term}")
        if not act_chart:
            phrases.append(f"{genre} {songs_term}")
    if generation:
        phrases.append(f"{genre} {generation}")
        if acts_term:
            phrases.append(f"{generation} {acts_term}")

    years = entry.get("release_years")
    metric = str(entry.get("metric") or "").strip().lower()
    if release_year is not None:
        phrases.append(f"{genre} {subject} {release_year}")
    elif isinstance(years, (list, tuple)) and len(years) == 2:
        phrases.extend([f"{genre} songs by year", f"{genre} songs {years[0]} to {years[1]}"])
    elif _is_new_release_chart(entry, ranked):
        phrases.extend([f"new {genre} releases", f"new {genre} songs"])
        if target_day is not None:
            phrases.append(f"new {genre} songs {target_day.year}")
    elif metric == "gained":
        phrases.append(f"trending {genre} songs")
    elif metric == "cumulative" and entry.get("published_within_days") is not None:
        year = target_day.year if target_day is not None else charts.today_kst().year
        phrases.append(f"top {genre} {subject} {year}")
    elif metric == "cumulative":
        phrases.append(f"most popular {genre} {subject}" if act_chart else f"most viewed {genre} {subject} of all time")

    if vertical:
        phrases.extend([_GENRE_SHORTS_TAGS[genre_key], "Shorts"])
    return phrases


def build_default_tags(
    definition: dict | None,
    rows: list[tuple[int, dict]],
    *,
    ranked: bool = True,
    vertical: bool = False,
    target_day: date | None = None,
    release_year: int | None = None,
) -> list[str]:
    """
    Search tags for an upload given no tags: search phrases for the genre and the
    chart, then the lead acts, then the song titles, within YouTube's tag limit.
    """
    phrases = _chart_search_phrases(
        definition, ranked=ranked, vertical=vertical, target_day=target_day, release_year=release_year,
    )
    by_views = _is_new_release_chart(definition or {}, ranked) or not ranked
    acts = select_lead_acts(rows, by_views=by_views, limit=DEFAULT_TAG_ARTISTS)
    songs = [_song_search_title(row.get("title")) for _, row in _ordered_rows(rows, by_views=by_views)]

    tags: list[str] = []
    seen: set[str] = set()
    song_count = 0
    for kind, candidate in (
        *(("phrase", text) for text in phrases),
        *(("act", text) for text in acts),
        *(("song", text) for text in songs),
    ):
        if kind == "song" and song_count >= DEFAULT_TAG_SONGS:
            break
        tag = _clean_tag(candidate)
        if not tag or tag.casefold() in seen or _tag_chars(tag) > MAX_TAG_CHARS:
            continue
        if tags_char_count([*tags, tag]) > MAX_TAGS_CHARS:
            continue
        seen.add(tag.casefold())
        tags.append(tag)
        song_count += kind == "song"
    return tags


def _hashtag_line(opener: str) -> str:
    return " ".join(f"#{match.group(1)}" for match in _HASHTAG_TOKEN_RE.finditer(opener))


def _compose_generated_description(
    opener: str,
    intro: str,
    tracklist_lines: list[tuple[str, str | None]],
    *,
    as_of: str = "",
    footer: str = "",
) -> tuple[str, int, int, int]:
    """
    Compose the opener, the views date line, the chart intro, and the chapters. When the
    opener would cost chapters, the intro goes first, then the opener shrinks to its
    hashtags. The views date line stays in every version; an optional footer appends
    after the chapters only when it fits without costing any chapter or link.
    """
    baseline = "\n\n".join(part for part in (as_of, intro) if part)
    baseline_kept = compose_description(baseline, tracklist_lines)[1]
    short_opener = _hashtag_line(opener)
    candidates = []
    for head, tail in ((opener, intro), (opener, ""), (short_opener, intro), (short_opener, "")):
        text = "\n\n".join(part for part in (head, as_of, tail) if part)
        if text and text not in candidates:
            candidates.append(text)
    best = None
    for text in candidates:
        try:
            result = compose_description(text, tracklist_lines)
        except ValueError:
            continue
        if result[1] >= baseline_kept:
            best = result
            break
        if best is None or result[1] > best[1]:
            best = result
    if best is None:
        best = compose_description(baseline, tracklist_lines)
    clean_footer = footer.strip()
    if clean_footer:
        desc, kept, dropped_ch, dropped_links = best
        with_footer = f"{desc}\n\n{clean_footer}" if desc else clean_footer
        if len(with_footer.encode("utf-8")) <= MAX_DESCRIPTION_BYTES:
            return with_footer, kept, dropped_ch, dropped_links
    return best


def build_video_body(
    *,
    title: str | None = None,
    description: str = "",
    tags: str | list[str] | None = None,
    category_id: str = DEFAULT_CATEGORY_ID,
    privacy: str = DEFAULT_PRIVACY,
    publish_at: str | None = None,
    tracklist_csv: str | Path | None = None,
    chart_name: str | None = None,
    target_date: date | str | None = None,
    allow_incomplete_date: bool = False,
    now: datetime | None = None,
    video_path: str | Path | None = None,
    intro_duration: float | None = None,
) -> tuple[dict, dict]:
    resolved_chart_name, definition = _resolve_chart_entry(tracklist_csv, chart_name)
    target_day = charts.resolve_chart_target_date(
        definition or {}, target_date, allow_incomplete_date=allow_incomplete_date,
    )
    tracklist_lines = None
    tracklist_rows: list[tuple[int, dict]] = []
    tracklist_settings: dict = {}
    if tracklist_csv is not None:
        tracklist_lines, tracklist_rows, tracklist_settings = _build_tracklist(
            tracklist_csv,
            chart_name=chart_name,
            video_path=video_path,
            intro_duration=intro_duration,
        )
    resolved_title = title
    resolved_description = description
    if resolved_title is None or not str(resolved_title).strip():
        inferred_title = default_chart_title(
            resolved_chart_name or chart_name,
            active_count=len(tracklist_lines or ()),
            target_date=target_day,
            definition=definition,
        )
        if inferred_title:
            resolved_title = inferred_title
    generate_description = not resolved_description.strip() and bool(tracklist_lines)
    if generate_description:
        resolved_description = default_chart_description_intro(
            resolved_chart_name or chart_name,
            definition,
            target_date=target_day,
        )

    clean_title = validate_title(resolved_title or "")
    chart_ranked = tracklist_settings["ranked"] if "ranked" in tracklist_settings else _chart_ranked(definition)
    chart_vertical = (
        tracklist_settings["vertical"] if "vertical" in tracklist_settings
        else _style_is_vertical(_chart_style_path(definition))
    )
    if tags is None:
        clean_tags = parse_tags(build_default_tags(
            definition,
            tracklist_rows,
            ranked=chart_ranked,
            vertical=chart_vertical or "#shorts" in clean_title.casefold(),
            target_day=target_day,
            release_year=chart_release_year(definition, tracklist_rows, csv_path=tracklist_csv),
        ))
    else:
        clean_tags = parse_tags(tags)
    clean_category = validate_category_id(category_id)
    effective_privacy, normalized_publish_at, notices = resolve_privacy_and_schedule(
        privacy, publish_at, now=now,
    )

    if generate_description:
        existing_tags = count_hashtags(resolved_description) + sum(
            count_hashtags(f"{line} {link or ''}") for line, link in tracklist_lines
        )
        opener = build_description_opener(
            definition,
            tracklist_rows,
            ranked=chart_ranked,
            target_day=target_day,
            title=clean_title,
            vertical=chart_vertical,
            max_hashtags=MAX_YOUTUBE_HASHTAGS - existing_tags,
        )
        as_of = views_as_of_line(target_day) if is_evergreen_long_form(definition) else ""
        footer = SHORTS_COMMENT_CTA if (chart_vertical and chart_ranked) else ""
        final_description, chapter_count, truncated_chapters, omitted_links = _compose_generated_description(
            opener, resolved_description, tracklist_lines, as_of=as_of, footer=footer,
        )
    else:
        final_description, chapter_count, truncated_chapters, omitted_links = compose_description(
            resolved_description, tracklist_lines,
        )
    if truncated_chapters > 0:
        notices.append(
            f"Notice: truncated {truncated_chapters} tracklist chapter(s) to stay within "
            f"{MAX_DESCRIPTION_BYTES} UTF-8 bytes."
        )
    if omitted_links > 0:
        notices.append(
            f"Notice: left out video links for {omitted_links} song(s) to stay within "
            f"{MAX_DESCRIPTION_BYTES} UTF-8 bytes."
        )

    snippet: dict = {
        "title": clean_title,
        "description": final_description,
        "categoryId": clean_category,
    }
    if clean_tags:
        snippet["tags"] = clean_tags

    status: dict = {
        "privacyStatus": effective_privacy,
        "selfDeclaredMadeForKids": False,
    }
    if normalized_publish_at is not None:
        status["publishAt"] = normalized_publish_at

    body = {"snippet": snippet, "status": status}
    info = {
        "description_bytes": len(final_description.encode("utf-8")),
        "chapter_count": chapter_count,
        "truncated_chapters": truncated_chapters,
        "notices": notices,
    }
    return body, info


def upload_video(
    video_path: str | Path,
    *,
    title: str | None = None,
    description: str | None = None,
    description_file: str | Path | None = None,
    tracklist_csv: str | Path | None = None,
    chart_name: str | None = None,
    target_date: date | str | None = None,
    allow_incomplete_date: bool = False,
    tags: str | list[str] | None = None,
    category_id: str = DEFAULT_CATEGORY_ID,
    privacy: str = DEFAULT_PRIVACY,
    publish_at: str | None = None,
    thumbnail_path: str | Path | None = None,
    auto_thumbnail: bool = True,
    dry_run: bool = False,
    client_secret_path: Path | None = None,
    token_path: Path | None = None,
    youtube_service=None,
    sleep_fn=time.sleep,
    now: datetime | None = None,
    intro_duration: float | None = None,
    playlist: str | None = None,
    file_in_playlist: bool = True,
) -> dict:
    if description is not None and description_file is not None:
        raise ValueError("Specify either description or description_file, not both")

    if description_file is not None:
        desc_path = Path(description_file).expanduser()
        if not desc_path.exists():
            raise FileNotFoundError(f"Description file not found: {desc_path}")
        if not desc_path.is_file():
            raise ValueError(f"Description path is not a regular file: {desc_path}")
        base_description = desc_path.read_text(encoding="utf-8-sig")
    else:
        base_description = "" if description is None else description

    resolved_video = validate_video_file(video_path)
    video_bytes = resolved_video.stat().st_size

    resolved_thumbnail: Path | None = None
    thumbnail_mimetype: str | None = None
    thumbnail_bytes: int | None = None
    thumbnail_notices: list[str] = []
    if thumbnail_path is None and auto_thumbnail:
        thumbnail_path, thumbnail_notices = resolve_sibling_thumbnail(resolved_video)
    if thumbnail_path is not None:
        resolved_thumbnail, thumbnail_mimetype, thumbnail_bytes = validate_thumbnail_file(
            thumbnail_path,
        )

    body, info = build_video_body(
        title=title,
        description=base_description,
        tags=tags,
        category_id=category_id,
        privacy=privacy,
        publish_at=publish_at,
        tracklist_csv=tracklist_csv,
        chart_name=chart_name,
        target_date=target_date,
        allow_incomplete_date=allow_incomplete_date,
        now=now,
        video_path=resolved_video,
        intro_duration=intro_duration,
    )
    info["notices"].extend(thumbnail_notices)
    playlist_title = resolve_upload_playlist(
        tracklist_csv, chart_name, playlist=playlist, file_in_playlist=file_in_playlist,
    )
    video_privacy = body["status"]["privacyStatus"]
    if playlist_title is not None and video_privacy != youtube_playlists.FILED_PRIVACY:
        info["notices"].append(
            f'The video is {video_privacy}, so SongRanking does not add it to the playlist "{playlist_title}". '
            'After you publish the video, run "python run.py playlists --apply".'
        )
        playlist_title = None

    if dry_run:
        preview = {
            "dry_run": True,
            "video_path": str(resolved_video),
            "video_bytes": video_bytes,
            "description_bytes": info["description_bytes"],
            "chapter_count": info["chapter_count"],
            "truncated_chapters": info["truncated_chapters"],
            "notices": info["notices"],
            "body": body,
            "playlist": playlist_title,
        }
        if resolved_thumbnail is not None:
            preview["thumbnail_path"] = str(resolved_thumbnail)
            preview["thumbnail_bytes"] = thumbnail_bytes
        return preview

    for notice in info["notices"]:
        print(notice)

    if shutdown.requested():
        raise KeyboardInterrupt("Upload cancelled by user")

    playlist_error: str | None = None
    if youtube_service is not None:
        service = youtube_service
    else:
        try:
            service = get_authenticated_service(
                client_secret_path=client_secret_path,
                token_path=token_path,
                need_playlists=playlist_title is not None,
                interactive=False,
            )
        except MissingScopeError as err:
            # The upload scope is enough for the video itself. Only `run.py playlists` asks for a new sign-in.
            playlist_error = str(err)
            service = get_authenticated_service(client_secret_path=client_secret_path, token_path=token_path)

    from googleapiclient.errors import HttpError
    from googleapiclient.http import MediaFileUpload
    from httplib2 import ServerNotFoundError

    media = MediaFileUpload(
        str(resolved_video),
        mimetype="video/mp4",
        chunksize=CHUNK_SIZE,
        resumable=True,
    )
    response = None
    try:
        insert_request = service.videos().insert(
            part="snippet,status",
            body=body,
            media_body=media,
        )
        retries = 0
        while response is None:
            if shutdown.requested():
                raise KeyboardInterrupt("Upload cancelled by user")
            try:
                status, response = insert_request.next_chunk()
                retries = 0
                if status is not None:
                    print(f"  [upload] {int(status.progress() * 100)}%")
            except HttpError as err:
                status_code = getattr(getattr(err, "resp", None), "status", None)
                if status_code not in RETRIABLE_STATUS_CODES:
                    raise
                retries += 1
                if retries > MAX_CHUNK_RETRIES:
                    raise
                if shutdown.requested():
                    raise KeyboardInterrupt("Upload cancelled by user")
                sleep_fn(min(2 ** retries, 32))
            except (OSError, http.client.HTTPException, ServerNotFoundError):
                retries += 1
                if retries > MAX_CHUNK_RETRIES:
                    raise
                if shutdown.requested():
                    raise KeyboardInterrupt("Upload cancelled by user")
                sleep_fn(min(2 ** retries, 32))
    finally:
        stream = media.stream() if hasattr(media, "stream") else None
        if stream is not None and not getattr(stream, "closed", False):
            stream.close()

    video_id = response.get("id") if isinstance(response, dict) else None
    if not isinstance(video_id, str) or not video_id.strip():
        raise RuntimeError("YouTube upload response did not include a video id")
    video_id = video_id.strip()
    url = f"https://youtu.be/{video_id}"
    print(f"Uploaded: {video_id} -> {url}")

    notices = list(info["notices"])
    thumbnail_set: bool | None = None
    if resolved_thumbnail is not None:
        thumb_media = MediaFileUpload(
            str(resolved_thumbnail),
            mimetype=thumbnail_mimetype,
            resumable=False,
        )
        try:
            service.thumbnails().set(
                videoId=video_id,
                media_body=thumb_media,
            ).execute()
            thumbnail_set = True
            print(f"Thumbnail set -> {resolved_thumbnail}")
        except HttpError as err:
            status_code = getattr(getattr(err, "resp", None), "status", None)
            if status_code == 403:
                thumbnail_set = False
                warning = (
                    "Warning: custom thumbnail was rejected with HTTP 403 "
                    "(verify the YouTube channel phone number to enable custom thumbnails); "
                    f"video upload succeeded at {url}."
                )
                print(warning, file=sys.stderr)
                notices.append(warning)
            else:
                raise
        finally:
            thumb_stream = thumb_media.stream() if hasattr(thumb_media, "stream") else None
            if thumb_stream is not None and not getattr(thumb_stream, "closed", False):
                thumb_stream.close()

    playlist_result = None
    if playlist_title is not None:
        playlist_result = _file_upload_in_playlist(
            service, playlist_title, video_id, video_privacy, url, playlist_error,
        )
        if playlist_result["error"] is not None:
            notices.append(playlist_result["error"])

    result = {
        "dry_run": False,
        "video_id": video_id,
        "url": url,
        "video_path": str(resolved_video),
        "video_bytes": video_bytes,
        "description_bytes": info["description_bytes"],
        "chapter_count": info["chapter_count"],
        "truncated_chapters": info["truncated_chapters"],
        "notices": notices,
        "body": body,
        "playlist": playlist_result,
    }
    if resolved_thumbnail is not None:
        result["thumbnail_path"] = str(resolved_thumbnail)
        result["thumbnail_bytes"] = thumbnail_bytes
        result["thumbnail_set"] = thumbnail_set
    return result


def resolve_upload_playlist(
    tracklist_csv: str | Path | None,
    chart_name: str | None,
    *,
    playlist: str | None = None,
    file_in_playlist: bool = True,
) -> str | None:
    """Return the playlist for an upload: the given name, else the chart's playlist in data/charts.yaml."""
    if not file_in_playlist:
        return None
    if playlist is not None:
        cleaned = " ".join(playlist.split())
        if not cleaned:
            raise ValueError("Playlist name must not be empty")
        return cleaned
    resolved_name, _ = _resolve_chart_entry(tracklist_csv, chart_name)
    if resolved_name is None:
        return None
    return youtube_playlists.chart_playlists(config.CHARTS_FILE).get(resolved_name)


def _file_upload_in_playlist(
    service, playlist_title: str, video_id: str, video_privacy: str, url: str, scope_error: str | None,
) -> dict:
    """Add an uploaded video to its playlist. A failure becomes a warning, because the upload already succeeded."""
    outcome = {"title": playlist_title, "id": None, "added": False, "error": None}
    if scope_error is not None:
        outcome["error"] = f"Warning: the video was not added to the playlist {playlist_title!r}. {scope_error}"
    else:
        try:
            outcome["id"] = youtube_playlists.ensure_playlist(service, playlist_title)
            outcome["added"] = youtube_playlists.add_video_to_playlist(
                service, outcome["id"], video_id, video_privacy=video_privacy,
            )
            state = "Added to playlist" if outcome["added"] else "Already in playlist"
            print(f"{state}: {playlist_title}")
            return outcome
        except Exception as err:
            outcome["error"] = (
                f"Warning: the video was not added to the playlist {playlist_title!r} ({err}); "
                f"video upload succeeded at {url}."
            )
    print(outcome["error"], file=sys.stderr)
    return outcome
