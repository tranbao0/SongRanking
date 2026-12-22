"""
Generic chart engine: turns a named chart definition (data/charts.yaml)
into a ranked song list shaped exactly like youtube_api.search_kpop()'s
output, so chart_state.songs_from_search() consumes it unchanged. Adding
a chart is a new yaml entry; only a genuinely new metric needs a new
branch here.

Ranks by song, not by individual video: a song can have multiple YouTube
uploads (official MV, performance video, dance practice, etc.) that
song_grouping.py has already clustered via videos.song_id. Views are
summed across a group's members; one representative member supplies the
url/title used for rendering (the highest-viewed snapshotted member
matching required_video_kinds when configured, or the highest-viewed
snapshotted visual member with static uploads as a fallback otherwise).

Videos with song_id NULL are excluded entirely, not charted as their own
singleton: song_grouping always assigns a real MV a song_id, matching an
existing song or minting a new one, so NULL here only ever means a real
video decouple.py cleared that regroup.py hasn't re-grouped yet (blocked
non-song uploads never enter `videos` at all; see catalog.py's module
docstring) - it doesn't belong in a chart until it's grouped.
"""

import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import yaml

from registry import act_classifier, catalog, db, discovery, snapshot, song_grouping
from shared import config, metadata, mv_filter, shutdown, youtube_api, ytdlp_throttle
from shared.dates import KST, to_kst_date, today_kst

CHARTS_FILE = config.CHARTS_FILE
OVERRIDES_FILE = config.DATA_DIR / "release_date_overrides.yaml"
_VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")


@dataclass(frozen=True)
class SongOverrides:
    """Song corrections a chart applies when it ranks songs; every entry names a video of the song."""
    release_dates: dict[str, str]
    merges: tuple[tuple[str, ...], ...]
    representatives: frozenset[str]


def _override_video_id(value, where: str) -> str:
    if not isinstance(value, str) or not _VIDEO_ID.fullmatch(value):
        raise ValueError(f"{where}: not a video id: {value!r}")
    return value


def load_song_overrides(path: Path | None = None) -> SongOverrides:
    """Read and validate the song override file (data/release_date_overrides.yaml)."""
    path = Path(path or OVERRIDES_FILE)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    release_dates = {}
    for video_id, entry in (raw.get("release_dates") or {}).items():
        _override_video_id(video_id, f"{path.name} release_dates")
        value = entry.get("date") if isinstance(entry, dict) else None
        try:
            release_dates[video_id] = date.fromisoformat(str(value)).isoformat()
        except ValueError as err:
            raise ValueError(f"{path.name} release_dates {video_id}: bad date {value!r}") from err
    merges = []
    merged = set()
    for entry in raw.get("merges") or ():
        videos = tuple(_override_video_id(v, f"{path.name} merges") for v in entry.get("videos") or ())
        if len(set(videos)) < 2:
            raise ValueError(f"{path.name} merges: a merge needs at least two videos: {videos!r}")
        if merged & set(videos):
            raise ValueError(f"{path.name} merges: a video is in more than one merge: {sorted(merged & set(videos))}")
        merged.update(videos)
        merges.append(videos)
    representatives = frozenset(
        _override_video_id(entry.get("video"), f"{path.name} representatives")
        for entry in raw.get("representatives") or ()
    )
    return SongOverrides(release_dates, tuple(merges), representatives)


# Keys `_apply_song_overrides` adds to the video rows of a corrected song.
_RELEASE_OVERRIDE = "release_override"
_CLIP_OVERRIDE = "clip_override"


def _apply_song_overrides(rows: list, overrides: SongOverrides | None) -> list:
    """
    Apply merges, release dates, and clip picks to video rows. A merged video's
    rows move to the first listed video's song. Rows of a corrected song become
    dicts that carry the song's release timestamp and whether the row is its clip.
    """
    if overrides is None:
        return rows
    song_of = {r["video_id"]: r["song_id"] for r in rows}
    merged_into = {}
    for videos in overrides.merges:
        songs = [song_of[v] for v in videos if v in song_of]
        merged_into.update({sid: songs[0] for sid in songs[1:] if sid != songs[0]})
    release = {}
    clips = {}
    for r in rows:
        sid = merged_into.get(r["song_id"], r["song_id"])
        day = overrides.release_dates.get(r["video_id"])
        if day is not None and release.setdefault(sid, day) != day:
            raise ValueError(f"Song {sid} has two override release dates: {release[sid]} and {day}")
        if r["video_id"] in overrides.representatives:
            clips[sid] = r["video_id"]
    targets = set(merged_into.values()) | release.keys() | clips.keys()
    out = []
    for r in rows:
        sid = merged_into.get(r["song_id"], r["song_id"])
        if sid not in targets:
            out.append(r)
            continue
        row = dict(r)
        row["song_id"] = sid
        day = release.get(sid)
        # KST midnight in the registry's UTC timestamp format, so the KST release day is `day`.
        row[_RELEASE_OVERRIDE] = (
            datetime.combine(date.fromisoformat(day), time(), KST)
            .astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            if day else None
        )
        row[_CLIP_OVERRIDE] = clips.get(sid) == r["video_id"]
        out.append(row)
    return out


def _open_snapshot_connection():
    """Return a read-only connection to the local registry working DB, if present."""
    path = Path(db.LOCAL_WORKING_DB_PATH)
    if not path.is_file():
        return None
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def resolve_style_path(style_name: str | Path | None, default_style: str | Path = config.STYLE_FILE) -> Path:
    """Use an explicit path or look up a filename in the templates directory."""
    if not style_name:
        return Path(default_style)
    candidate = Path(style_name)
    if candidate.is_absolute() or candidate.is_file():
        return candidate
    return Path(default_style).parent / candidate


def parse_target_date(target_date: date | str | None = None) -> date:
    """Parse an optional YYYY-MM-DD KST date string or date object, defaulting to KST today."""
    if target_date is None:
        return today_kst()
    if isinstance(target_date, datetime):
        return target_date.date()
    if isinstance(target_date, date):
        return target_date
    if isinstance(target_date, str):
        raw = target_date.strip()
        if len(raw) == 10:
            try:
                return date.fromisoformat(raw)
            except ValueError:
                pass
    raise ValueError(f"target_date must be a YYYY-MM-DD date string or date object: {target_date!r}")


def _completed_days_only(definition: dict) -> bool:
    completed_days_only = definition.get("completed_days_only", False)
    if not isinstance(completed_days_only, bool):
        raise ValueError(
            f"Chart {definition['name']!r} completed_days_only must be a boolean: {completed_days_only!r}"
        )
    return completed_days_only


def resolve_chart_target_date(
    definition: dict,
    target_date: date | str | None = None,
    *,
    allow_incomplete_date: bool = False,
    today: date | None = None,
) -> date | None:
    """Resolve the chart date, leaving omitted rolling dates unset."""
    completed_days_only = _completed_days_only(definition)
    current_day = today if today is not None else today_kst()
    if target_date is None:
        if completed_days_only:
            return current_day - timedelta(days=1)
        return current_day if definition.get("target_date_only") else None

    target_day = parse_target_date(target_date)
    if completed_days_only and target_day >= current_day and not allow_incomplete_date:
        latest = current_day - timedelta(days=1)
        raise ValueError(
            f"Chart {definition['name']!r} requires a completed calendar date "
            f"(latest completed date is {latest}, got {target_day}). "
            "Pass --allow-incomplete-date to override."
        )
    return target_day


def _validate_published_within_days(
    value, *, chart_name: str | None = None
) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        label = f"Chart {chart_name!r} " if chart_name else ""
        raise ValueError(
            f"{label}published_within_days must be a positive integer: {value!r}"
        )
    return value


def _validate_min_unconfirmed_distributor_views(
    value, *, chart_name: str | None = None
) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        label = f"Chart {chart_name!r} " if chart_name else ""
        raise ValueError(
            f"{label}min_unconfirmed_distributor_views must be a non-negative integer: {value!r}"
        )
    return value


ENTITIES = ("song", "act")
THUMBNAIL_HERO_MODES = ("dynamic", "top")
THUMBNAIL_LAYOUTS = ("obsidian_plum_slab", "multi_face")
DEFAULT_THUMBNAIL_LAYOUT = "obsidian_plum_slab"
# Older names a chart or the command line may still use, and the layout each now means.
THUMBNAIL_LAYOUT_ALIASES = {"cobalt_slab": "obsidian_plum_slab"}
_DEFAULT_ACT_LIMIT = 10
_DEFAULT_CATEGORY_SONG_LIMIT = 50
_DEFAULT_YEAR_SONG_LIMIT = 100


def _validate_release_year(value, *, chart_name: str | None = None) -> int | None:
    """Return a release year as an int; "current" is the KST calendar year."""
    if value is None:
        return None
    if value == "current":
        return today_kst().year
    if isinstance(value, bool) or not isinstance(value, int) or not 1900 <= value <= 9999:
        label = f"Chart {chart_name!r} " if chart_name else ""
        raise ValueError(f"{label}release_year must be 'current' or a four-digit year: {value!r}")
    return value


def _apply_release_year(definition: dict, release_year: int | None = None) -> dict:
    """Resolve the definition's release_year, replaced by `release_year` when given."""
    name = definition.get("name")
    if definition.get("release_year") is None:
        if release_year is not None:
            raise ValueError(f"Chart {name!r} has no release_year, so it takes no year")
        return definition
    value = definition["release_year"] if release_year is None else release_year
    return {**definition, "release_year": _validate_release_year(value, chart_name=name)}


def _validate_release_years(out: dict) -> None:
    """Resolve release_years [first, last] to a tuple and check the fields it rules out."""
    name = out["name"]
    value = out.get("release_years")
    if value is None:
        return
    if (
        not isinstance(value, (list, tuple)) or len(value) != 2
        or any(isinstance(y, bool) or not isinstance(y, int) or not 1900 <= y <= 9999 for y in value)
        or value[0] > value[1]
    ):
        raise ValueError(f"Chart {name!r} release_years must be [first, last] four-digit years: {value!r}")
    if out.get("release_year") is not None:
        raise ValueError(f"Chart {name!r} cannot set both release_year and release_years")
    if out.get("entity") not in (None, "song"):
        raise ValueError(f"Chart {name!r} release_years only applies to song charts")
    out["release_years"] = tuple(value)


def chart_year_starts(rows) -> list[tuple[int, str]]:
    """
    `(index, year)` of the first row of each chart year block, for rows in
    playback order. The render opens these rows with a year card and the
    upload puts a chapter on each, so both read the year blocks from here.
    """
    starts = []
    previous = ""
    for index, row in enumerate(rows):
        year = str(row.get("chart_year") or "").strip()
        if year and year != previous:
            starts.append((index, year))
        previous = year
    return starts


def validate_thumbnail_layout(value, label: str) -> str:
    """
    Return the thumbnail layout `value` names (an older alias gives its current
    layout), else raise ValueError naming `label`.
    """
    value = THUMBNAIL_LAYOUT_ALIASES.get(value, value) if isinstance(value, str) else value
    if value not in THUMBNAIL_LAYOUTS:
        allowed = " or ".join(repr(layout) for layout in THUMBNAIL_LAYOUTS)
        raise ValueError(f"{label} must be {allowed}: {value!r}")
    return value


def _thumbnail_layout(definition: dict) -> str:
    """Resolve thumbnail_layout: obsidian_plum_slab unless the chart sets multi_face."""
    value = definition.get("thumbnail_layout")
    if value is None:
        return DEFAULT_THUMBNAIL_LAYOUT
    return validate_thumbnail_layout(value, f"Chart {definition['name']!r} thumbnail_layout")


def _thumbnail_hero(definition: dict) -> str:
    """
    Resolve thumbnail_hero: dynamic on ranked all-time cumulative charts, top
    otherwise. A multi_face thumbnail shows four acts, so it has no single
    hero to rotate and is always top.
    """
    value = definition.get("thumbnail_hero")
    if definition.get("thumbnail_layout") == "multi_face":
        if value not in (None, "top"):
            raise ValueError(
                f"Chart {definition['name']!r} thumbnail_hero {value!r} needs the obsidian_plum_slab thumbnail_layout"
            )
        return "top"
    if value is None:
        all_time = (
            definition.get("metric") == "cumulative"
            and definition.get("ranked", True)
            and definition.get("release_year") is None
            and definition.get("published_within_days") is None
        )
        return "dynamic" if all_time else "top"
    if value not in THUMBNAIL_HERO_MODES:
        raise ValueError(
            f"Chart {definition['name']!r} thumbnail_hero must be 'dynamic' or 'top': {value!r}"
        )
    return value


def validate_hero_video_id(value, label: str) -> str:
    """Return `value` when it is a YouTube video id, else raise ValueError naming `label`."""
    if not isinstance(value, str) or not _VIDEO_ID.fullmatch(value):
        raise ValueError(f"{label} must be a YouTube video id: {value!r}")
    return value


def validate_hero_exclude(value, label: str) -> tuple[str, ...]:
    """Return `value` as a tuple when it is a list or tuple of YouTube video ids, else raise ValueError naming `label`."""
    if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) and _VIDEO_ID.fullmatch(v) for v in value):
        raise ValueError(f"{label} must be a list of YouTube video ids: {value!r}")
    return tuple(value)


def _validate_thumbnail_hero_videos(out: dict) -> None:
    """Validate thumbnail_hero_video_id (a video id) and thumbnail_hero_exclude (a list of video ids)."""
    name = out["name"]
    hero = out.get("thumbnail_hero_video_id")
    if hero is not None:
        validate_hero_video_id(hero, f"Chart {name!r} thumbnail_hero_video_id")
    exclude = out.get("thumbnail_hero_exclude")
    if exclude is None:
        return
    validate_hero_exclude(exclude, f"Chart {name!r} thumbnail_hero_exclude")
    if hero is not None and hero in exclude:
        raise ValueError(f"Chart {name!r} thumbnail_hero_exclude lists the thumbnail_hero_video_id {hero!r}")


def _validate_max_per_act(value, *, chart_name: str | None = None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        label = f"Chart {chart_name!r} " if chart_name else ""
        raise ValueError(f"{label}max_per_act must be a positive integer: {value!r}")
    return value


def video_list_path(value, *, chart_name: str | None = None) -> Path | None:
    """The curated video list file a chart's video_list names, relative to the repo root."""
    if value is None:
        return None
    label = f"Chart {chart_name!r} " if chart_name else ""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label}video_list must be a file path: {value!r}")
    path = Path(value.strip())
    return path if path.is_absolute() else config.REPO_ROOT / path


def load_video_list(value, *, chart_name: str | None = None) -> frozenset[str] | None:
    """
    The video ids a video_list file lists: a YAML list of `video_id:` entries (plain ids also
    work). Each id picks its whole song, so the list needs one upload per song.
    """
    path = video_list_path(value, chart_name=chart_name)
    if path is None:
        return None
    label = f"Chart {chart_name!r} " if chart_name else ""
    if not path.is_file():
        raise ValueError(f"{label}video_list file not found: {path}")
    entries = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{label}video_list must be a non-empty list of video ids: {path}")
    ids = []
    for entry in entries:
        video_id = entry.get("video_id") if isinstance(entry, dict) else entry
        ids.append(validate_hero_video_id(video_id, f"{label}video_list entry in {path.name}"))
    return frozenset(ids)


def _filter_by_video_list(
    groups: dict[int, list],
    rows: list,
    video_ids: frozenset[str] | None,
    *,
    chart_name: str | None = None,
) -> dict[int, list]:
    """Keep the songs a listed video belongs to; every listed video must be in the registry."""
    if video_ids is None:
        return groups
    song_ids = {row["song_id"] for row in rows if row["video_id"] in video_ids}
    missing = sorted(video_ids - {row["video_id"] for row in rows})
    if missing:
        label = f"Chart {chart_name!r} " if chart_name else ""
        raise ValueError(f"{label}video_list has videos missing from the registry: {', '.join(missing)}")
    return {sid: members for sid, members in groups.items() if sid in song_ids}


def _validate_chart_kind(out: dict) -> None:
    """Validate act_category, generation, entity, and max_per_act, and default limit by chart kind."""
    name = out["name"]
    category = out.get("act_category")
    if category is not None and category not in act_classifier.CATEGORY_ORDER:
        allowed = ", ".join(act_classifier.CATEGORY_ORDER)
        raise ValueError(f"Chart {name!r} act_category must be one of {allowed}: {category!r}")
    generation = out.get("generation")
    if generation is not None:
        try:
            act_classifier.validate_generation(generation)
        except ValueError as err:
            raise ValueError(f"Chart {name!r} {err}") from err
    entity = "song" if out.get("entity") is None else out["entity"]
    if entity not in ENTITIES:
        raise ValueError(f"Chart {name!r} entity must be 'song' or 'act': {entity!r}")
    if entity == "act" and out.get("metric") != "cumulative":
        raise ValueError(f"Chart {name!r} entity 'act' needs metric 'cumulative': {out.get('metric')!r}")
    out["entity"] = entity
    if _validate_max_per_act(out.get("max_per_act"), chart_name=name) is not None and entity == "act":
        raise ValueError(f"Chart {name!r} max_per_act only applies to song charts")
    if out.get("limit") is None:
        if entity == "act":
            out["limit"] = _DEFAULT_ACT_LIMIT
        elif category is not None or generation is not None:
            out["limit"] = _DEFAULT_CATEGORY_SONG_LIMIT
        elif out.get("release_year") is not None:
            out["limit"] = _DEFAULT_YEAR_SONG_LIMIT
        else:
            raise ValueError(f"Chart {name!r} needs a limit")


def _validate_playlist_fields(out: dict) -> None:
    """Validate the optional YouTube playlist title and its upload title pattern."""
    name = out["name"]
    playlist = out.get("playlist")
    if playlist is not None and (not isinstance(playlist, str) or not playlist.strip()):
        raise ValueError(f"Chart {name!r} playlist must be a non-empty string: {playlist!r}")
    pattern = out.get("upload_title_pattern")
    if pattern is None:
        return
    if playlist is None:
        raise ValueError(f"Chart {name!r} upload_title_pattern needs a playlist")
    if not isinstance(pattern, str) or not pattern.strip():
        raise ValueError(f"Chart {name!r} upload_title_pattern must be a non-empty string: {pattern!r}")
    try:
        re.compile(pattern)
    except re.error as err:
        raise ValueError(f"Chart {name!r} upload_title_pattern is not a valid pattern: {err}") from err


def _validate_thumbnail_copy(out: dict) -> None:
    """Validate the optional thumbnail and intro card copy: kicker, title lines, and subtitle."""
    name = out["name"]
    for key in ("thumbnail_kicker", "thumbnail_subtitle"):
        value = out.get(key)
        if value is not None and not isinstance(value, str):
            raise ValueError(f"Chart {name!r} {key} must be a string: {value!r}")
    title = out.get("thumbnail_title")
    if title is None:
        return
    if (
        not isinstance(title, list)
        or not 1 <= len(title) <= 3
        or not all(isinstance(line, str) and line.strip() for line in title)
    ):
        raise ValueError(f"Chart {name!r} thumbnail_title must be a list of 1 to 3 non-empty strings: {title!r}")


def chart_csv_path(name: str, definition: dict) -> Path:
    """State CSV for a chart; a release-year chart keeps one CSV per year."""
    year = definition.get("release_year")
    return config.CHARTS_DIR / (f"{name}-{year}.csv" if year is not None else f"{name}.csv")


def chart_name_for_csv_stem(stem: str) -> tuple[str, int | None]:
    """Split a state CSV stem into its chart name and release year, if any."""
    name, sep, year = stem.rpartition("-")
    if sep and len(year) == 4 and year.isdigit():
        return name, int(year)
    return stem, None


def reviewed_title_charts() -> frozenset[str]:
    """Names of the charts with `reviewed_titles: true` in data/charts.yaml."""
    definitions = yaml.safe_load(CHARTS_FILE.read_text(encoding="utf-8")) or []
    return frozenset(
        entry["name"] for entry in definitions
        if isinstance(entry, dict) and entry.get("reviewed_titles") is True
    )


def load_definition(name: str, *, allow_unknown: bool = False, release_year: int | None = None) -> dict:
    """Return the named chart entry from data/charts.yaml, with release_year resolved."""
    definitions = yaml.safe_load(CHARTS_FILE.read_text(encoding="utf-8"))
    for entry in definitions:
        if entry["name"] == name:
            ranked = True if entry.get("ranked") is None else bool(entry["ranked"])
            out = {**entry, "ranked": ranked}
            if out.get("clip_duration") is not None:
                clip_duration = float(out["clip_duration"])
                if clip_duration <= 0:
                    raise ValueError(f"Chart {name!r} clip_duration must be positive: {clip_duration!r}")
                out["clip_duration"] = clip_duration
            playback_order = (
                "reverse"
                if out.get("playback_order") is None
                else str(out["playback_order"]).strip().lower()
            )
            if playback_order not in ("forward", "reverse"):
                raise ValueError(
                    f"Chart {name!r} playback_order must be 'forward' or 'reverse': {playback_order!r}"
                )
            out["playback_order"] = playback_order
            if out.get("published_within_days") is not None:
                out["published_within_days"] = _validate_published_within_days(
                    out["published_within_days"], chart_name=name
                )
            if out.get("min_unconfirmed_distributor_views") is not None:
                out["min_unconfirmed_distributor_views"] = _validate_min_unconfirmed_distributor_views(
                    out["min_unconfirmed_distributor_views"], chart_name=name
                )
            for flag in ("target_date_only", "latest_release_date_only", "overrides", "reviewed_titles"):
                if out.get(flag) is not None and not isinstance(out[flag], bool):
                    raise ValueError(f"Chart {name!r} {flag} must be a boolean: {out[flag]!r}")
            _completed_days_only(out)
            if out.get("target_date_only") and out.get("latest_release_date_only"):
                raise ValueError(
                    f"Chart {name!r} cannot enable both target_date_only and latest_release_date_only"
                )
            _validate_playlist_fields(out)
            _validate_thumbnail_copy(out)
            _validate_thumbnail_hero_videos(out)
            _validate_release_years(out)
            load_video_list(out.get("video_list"), chart_name=name)
            if out.get("title_theme") is not None and (
                not isinstance(out["title_theme"], str) or not out["title_theme"].strip()
            ):
                raise ValueError(f"Chart {name!r} title_theme must be a non-empty string: {out['title_theme']!r}")
            out = _apply_release_year(out, release_year)
            _validate_chart_kind(out)
            out["thumbnail_layout"] = _thumbnail_layout(out)
            out["thumbnail_hero"] = _thumbnail_hero(out)
            return out
    if allow_unknown:
        return {"name": name}
    raise ValueError(f"No chart named {name!r} in {CHARTS_FILE}")


# Kept as an alias so tests that patch the private name keep working; new code should call load_definition.
_load_definition = load_definition


def _video_rows(conn, genre: str) -> list:
    return conn.execute(
        """
        SELECT v.video_id, v.channel_id, v.title, v.url, v.published_at, v.song_id, v.tags, v.video_kind,
               s.channel_id AS anchor_channel_id,
               c.source AS channel_source,
               c.is_shared AS channel_is_shared,
               c.open_distributor AS channel_open_distributor,
               sc.is_shared AS anchor_is_shared,
               sc.open_distributor AS anchor_open_distributor,
               CASE WHEN sc.channel_id IS NOT NULL AND sc.is_shared = 0
                    THEN sc.display_name ELSE c.display_name END AS uploader,
               s.canonical_title
        FROM videos v
        JOIN channels c ON c.channel_id = v.channel_id
        LEFT JOIN songs s ON s.song_id = v.song_id
        LEFT JOIN channels sc ON sc.channel_id = s.channel_id
        WHERE c.genre = ? AND v.song_id IS NOT NULL
        """,
        (genre,),
    ).fetchall()


def _parse_tags(raw_tags) -> list[str]:
    if not raw_tags:
        return []
    if isinstance(raw_tags, (list, tuple)):
        return [t for t in raw_tags if isinstance(t, str)]
    try:
        parsed = json.loads(raw_tags)
    except (TypeError, ValueError):
        return []
    if not isinstance(parsed, list):
        return []
    return [t for t in parsed if isinstance(t, str)]


def _is_excluded_song_group(members: list, excluded_index, excluded_ids=frozenset()) -> bool:
    if any(m["video_id"] in excluded_ids for m in members):
        return True
    for member in members:
        if mv_filter.contains_ai_music_marker(member["title"], tags=_parse_tags(member["tags"])):
            return True
    if not excluded_index:
        return False
    if any(m["anchor_is_shared"] == 0 or m["channel_is_shared"] == 0 for m in members):
        return False
    texts = [
        members[0]["canonical_title"],
        *(m["title"] for m in members),
    ]
    for text in texts:
        if not text:
            continue
        if excluded_index.match_performer(text) is not None:
            return True
    return False


def _without_excluded_songs(groups: dict[int, list], rows: list, genre: str, excluded_index) -> dict[int, list]:
    """
    Drop each song group that is excluded by any of its uploads in `rows`,
    so no date, kind or view filter can hide the upload that excludes it.
    `groups` holds only per-song filters, so the check runs on the songs
    still in contention before any cap, act or cross-song step.
    """
    excluded_ids = discovery.excluded_song_ids(genre)
    full = _group_videos([r for r in rows if r["song_id"] in groups])
    return {
        sid: members for sid, members in groups.items()
        if not _is_excluded_song_group(full[sid], excluded_index, excluded_ids)
    }


def _is_confirmed_song_group(members: list, artist_index) -> bool:
    if any(m["anchor_is_shared"] == 0 or m["channel_is_shared"] == 0 for m in members):
        return True
    if any(
        (m["channel_is_shared"] == 1 and m["channel_open_distributor"] == 0)
        or (m["anchor_is_shared"] == 1 and m["anchor_open_distributor"] == 0)
        for m in members
    ):
        return True
    if not artist_index:
        return False
    titles = [members[0]["canonical_title"], *(m["title"] for m in members)]
    return any(title and artist_index.match_performer(title) is not None for title in titles)


def _display_uploader(members: list, rep, artist_index, artist_channels: dict) -> str:
    """Resolve solo-member / subunit releases anchored to a group channel to the soloist name."""
    uploader = rep["uploader"]
    anchor = rep["anchor_channel_id"]
    if not artist_index or not anchor:
        return uploader
    titles = [rep["title"], rep["canonical_title"], *(v["title"] for v in members)]
    for title in titles:
        if not title:
            continue
        performer = artist_index.match_performer(title)
        if performer is None:
            continue
        if performer in artist_index.aliases and anchor in artist_channels.get(performer, ()):
            return performer
        return uploader
    return uploader


def _song_act(members: list, artist_index, attach_only_channel_ids) -> str | None:
    """The one tracked act the song's own uploads name; attach-only clips bill performers their own way."""
    if not artist_index:
        return None
    acts = {
        artist_index.match_performer(m["title"], strict=True)
        for m in members
        if m["title"] and not discovery.is_attach_only_channel(
            None, m["channel_id"], m["channel_source"], attach_only_ids=attach_only_channel_ids,
        )
    } - {None}
    return acts.pop() if len(acts) == 1 else None


def _group_videos(videos: list) -> dict[int, list]:
    """Group video rows by song_id."""
    groups: dict[int, list] = {}
    for v in videos:
        groups.setdefault(v["song_id"], []).append(v)
    return groups


def _group_published_at(members: list) -> str:
    """Release timestamp of a song group: its override release date, else its earliest upload's published_at."""
    first = members[0]
    if _RELEASE_OVERRIDE in first.keys() and first[_RELEASE_OVERRIDE]:
        return first[_RELEASE_OVERRIDE]
    return min(v["published_at"] for v in members)


def _release_day(published_at: str) -> str:
    """KST release date (YYYY-MM-DD) of a UTC published_at timestamp."""
    return to_kst_date(published_at).isoformat()


def _release_year(members: list) -> int:
    """KST release year of a song group."""
    return to_kst_date(_group_published_at(members)).year


def _filter_by_published_within(
    groups: dict[int, list],
    published_within_days: int | None,
    *,
    reference_date: date | None = None,
    enforce_upper_bound: bool = False,
) -> dict[int, list]:
    """Keep only song groups released within the last N inclusive calendar days."""
    days = _validate_published_within_days(published_within_days)
    if days is None:
        return groups
    end_day = reference_date or today_kst()
    start_iso = (end_day - timedelta(days=days - 1)).isoformat()
    end_iso = end_day.isoformat()
    return {
        sid: members
        for sid, members in groups.items()
        if (pub := _release_day(_group_published_at(members))) >= start_iso
        and (not enforce_upper_bound or pub <= end_iso)
    }


def _eligible_groups(
    rows: list,
    published_within_days: int | None,
    required_video_kinds: list[str] | None,
    latest_release_date_only: bool,
    target_date_iso: str | None = None,
    *,
    target_date: date | None = None,
    enforce_upper_bound: bool = False,
    completed_days_only: bool = False,
    release_year: int | None = None,
    release_years: tuple[int, int] | None = None,
) -> dict[int, list]:
    if completed_days_only:
        end_iso = target_date.isoformat()
        rows = [row for row in rows if _release_day(row["published_at"]) <= end_iso]
    groups = _filter_by_video_kinds(
        _filter_by_published_within(
            _group_videos(rows),
            published_within_days,
            reference_date=target_date,
            enforce_upper_bound=enforce_upper_bound,
        ),
        required_video_kinds,
    )
    if release_year is not None:
        year_prefix = f"{release_year}-"
        groups = {
            sid: members
            for sid, members in groups.items()
            if _release_day(_group_published_at(members)).startswith(year_prefix)
        }
    if release_years is not None:
        groups = {
            sid: members
            for sid, members in groups.items()
            if release_years[0] <= _release_year(members) <= release_years[1]
        }
    if target_date_iso is not None:
        groups = {
            sid: members
            for sid, members in groups.items()
            if _release_day(_group_published_at(members)) == target_date_iso
        }
    elif latest_release_date_only and groups:
        release_dates = {
            sid: _release_day(_group_published_at(members))
            for sid, members in groups.items()
        }
        latest = max(release_dates.values())
        groups = {sid: members for sid, members in groups.items() if release_dates[sid] == latest}
    return groups


def _classified_groups(
    conn,
    genre: str,
    groups: dict[int, list],
    act_category: str | None,
    entity: str,
    generation: str | None = None,
    max_per_act: int | None = None,
) -> tuple[dict[int, list], dict]:
    """Keep song groups matching act_category and generation, returning classifications for act and max_per_act charts."""
    if act_category is None and generation is None and entity != "act" and max_per_act is None:
        return groups, {}
    classified = act_classifier.classify_songs(conn, genre, groups.keys())
    if act_category is not None:
        groups = {
            sid: members
            for sid, members in groups.items()
            if sid in classified and act_category in classified[sid].categories
        }
    if generation is not None:
        if entity == "act":
            groups = {
                sid: members
                for sid, members in groups.items()
                if sid in classified
                and act_classifier.chart_acts(classified[sid], act_category, generation, fold_units=True)
            }
        else:
            groups = {
                sid: members
                for sid, members in groups.items()
                if sid in classified and generation in classified[sid].generations
            }
    return groups, classified


def _aggregate_act_entries(
    entries: list[dict],
    classified: dict,
    act_category: str | None,
    generation: str | None = None,
) -> list[dict]:
    """
    Fold song entries into one entry per credited act, with sub-units under their
    parent group: its song count, summed views, and its highest-viewed song as
    the featured song.
    """
    by_act: dict[str, dict] = {}
    for entry in sorted(entries, key=lambda e: e["cumulative"], reverse=True):
        classification = classified.get(entry["representative"]["song_id"])
        if classification is None:
            continue
        for act in act_classifier.chart_acts(classification, act_category, generation, fold_units=True):
            key = song_grouping._compact_key(act.name) or act.name.casefold()
            if key not in by_act:
                by_act[key] = {
                    "act": act.name,
                    "act_type": act.act_type,
                    "debut_year": act.debut_year,
                    "songs": [],
                    "members": [],
                    "representative": entry["representative"],
                    "published_at": entry["published_at"],
                    "cumulative": 0,
                    "gained": None,
                }
            act_entry = by_act[key]
            act_entry["songs"].append(entry)
            act_entry["members"].extend(entry["members"])
            act_entry["cumulative"] += entry["cumulative"]
    return list(by_act.values())


def _cap_entries_per_act(
    entries: list[dict],
    classified: dict,
    max_per_act: int,
    act_category: str | None,
    generation: str | None,
) -> list[dict]:
    """Keep a song when it is among the top `max_per_act` songs of at least one of its counted acts."""
    kept = []
    counts: dict[str, int] = {}
    for entry in entries:
        classification = classified.get(entry["representative"]["song_id"])
        if classification is None:
            continue
        if act_category is None and generation is None:
            acts = act_classifier.credited_acts(classification)
        else:
            acts = act_classifier.chart_acts(classification, act_category, generation)
        keys = {song_grouping._compact_key(act.name) or act.name.casefold() for act in acts}
        if any(counts.get(key, 0) < max_per_act for key in keys):
            kept.append(entry)
        for key in keys:
            counts[key] = counts.get(key, 0) + 1
    return kept


def _entry_key(entry: dict):
    """Chart identity of an entry: the act on act charts, the song otherwise."""
    return entry["act"] if "act" in entry else entry["representative"]["song_id"]


_STATIC_VIDEO_KINDS = frozenset({"audio", "lyric", "visualizer"})
_STUDIO_SIBLING_KINDS = frozenset({"mv", "performance", "audio", "lyric", "visualizer"})
# Official audio carries the studio master; lyric videos can be mixed quieter, so views only rank inside a tier.
_STUDIO_AUDIO_TIERS = {"audio": 0, "lyric": 1}


def _select_studio_audio_sibling(
    rep,
    members: list,
    views_by_id: dict,
    manual_audio_by_id: dict[str, str] | None = None,
    *,
    attach_only_channel_ids: set[str] | frozenset[str] | None = None,
    studio_live_channel_ids: set[str] | frozenset[str] | None = None,
) -> str | None:
    """Return an explicit manual or studio-audio sibling URL when the clip needs studio audio."""
    if manual_audio_by_id:
        explicit = manual_audio_by_id.get(rep["video_id"])
        if explicit:
            return explicit

    rep_title = rep["title"] or rep["canonical_title"] or ""
    rep_channel_id = rep["channel_id"] if "channel_id" in rep.keys() else None
    rep_channel_source = rep["channel_source"] if "channel_source" in rep.keys() else None
    rep_attach_only = discovery.is_attach_only_channel(
        None, rep_channel_id, rep_channel_source, attach_only_ids=attach_only_channel_ids or frozenset(),
    )
    rep_studio_live = discovery.is_studio_live_channel(
        None, rep_channel_id, rep_channel_source, studio_live_ids=studio_live_channel_ids,
    )
    rep_kind = (
        rep["video_kind"]
        if "video_kind" in rep.keys() and rep["video_kind"]
        else mv_filter.video_kind(rep_title, attach_only=rep_attach_only)
    )
    if not mv_filter.needs_studio_audio(
        rep_title, video_kind=rep_kind, attach_only=rep_attach_only, studio_live=rep_studio_live,
    ):
        return None

    candidates: list[tuple[int, int, int, int, str]] = []
    for idx, member in enumerate(members):
        if member["video_id"] == rep["video_id"]:
            continue
        kind = _member_video_kind(member)
        if kind not in _STUDIO_SIBLING_KINDS:
            continue
        data = views_by_id.get(member["video_id"])
        latest = data["latest"] if (data is not None and data["latest"] is not None) else -1
        tier = _STUDIO_AUDIO_TIERS.get(kind, 2)
        rearranged = 1 if (kind == "audio" and song_grouping.is_rearranged_art_track(member["title"] or "")) else 0
        candidates.append((tier, rearranged, -latest, idx, member["url"]))

    if not candidates:
        return None
    candidates.sort()
    return candidates[0][4]


def _group_view_sources(members: list, views_by_id: dict) -> list[tuple[str, int | str]]:
    """Compute View Sources percentages across a song group's members, keeping <1% buckets."""
    bucket_views: dict[str, int] = {}
    for member in members:
        data = views_by_id.get(member["video_id"])
        if data is None or data["latest"] is None or data["latest"] <= 0:
            continue
        bucket = mv_filter.view_source_bucket(
            member["title"] or "", video_kind=_member_video_kind(member),
        )
        bucket_views[bucket] = bucket_views.get(bucket, 0) + int(data["latest"])
    return mv_filter.compute_view_source_percentages(bucket_views)


def _verification_lookup_errors() -> list[str]:
    # An upload that has not aired yet is not live, which is not a failed lookup.
    return [e for e in metadata.get_last_lookup_errors() if not ytdlp_throttle.is_not_aired(e)]


def _validate_required_video_kinds(
    required_video_kinds: list[str] | set[str] | frozenset[str] | None,
) -> frozenset[str] | None:
    if not required_video_kinds:
        return None
    required = frozenset(required_video_kinds)
    unknown = required - mv_filter.VIDEO_KINDS
    if unknown:
        raise ValueError(f"Unknown required_video_kinds: {sorted(unknown)!r}")
    return required


def _member_video_kind(row) -> str:
    explicit = row["video_kind"] if "video_kind" in row.keys() and row["video_kind"] else None
    return explicit or mv_filter.video_kind(row["title"] or "")


def _filter_by_video_kinds(
    groups: dict[int, list],
    required_video_kinds: list[str] | set[str] | frozenset[str] | None,
) -> dict[int, list]:
    """Keep only song groups that contain at least one video of a required kind."""
    required = _validate_required_video_kinds(required_video_kinds)
    if required is None:
        return groups
    return {
        sid: members
        for sid, members in groups.items()
        if any(_member_video_kind(v) in required for v in members)
    }


# Both variants resolve each video's snapshots with an index seek against
# view_snapshots' (video_id, snapshot_date) primary key rather than reading
# them. The straightforward "select every snapshot for the genre and keep
# the last one per video in Python" costs one row per video per day tracked
# - hundreds of thousands of rows within a few months of daily snapshots,
# every one of them materialised as a sqlite3.Row - to produce at most two
# numbers per video. These ask for exactly those two numbers instead, so
# cost scales with the video count and not with how long history has been
# accumulating.
_LATEST_VIEWS_SQL = """
    SELECT v.video_id,
           (SELECT s.views FROM view_snapshots s
             WHERE s.video_id = v.video_id
             ORDER BY s.snapshot_date DESC LIMIT 1) AS latest,
           NULL AS baseline
    FROM videos v
    JOIN channels c ON c.channel_id = v.channel_id
    WHERE c.genre = ?
"""

_LATEST_AND_BASELINE_VIEWS_SQL = """
    SELECT v.video_id,
           (SELECT s.views FROM view_snapshots s
             WHERE s.video_id = v.video_id
             ORDER BY s.snapshot_date DESC LIMIT 1) AS latest,
           (SELECT s.views FROM view_snapshots s
             WHERE s.video_id = v.video_id AND s.snapshot_date <= ?
             ORDER BY s.snapshot_date DESC LIMIT 1) AS baseline
    FROM videos v
    JOIN channels c ON c.channel_id = v.channel_id
    WHERE c.genre = ?
"""


_VIEWS_AS_OF_SQL = """
    SELECT v.video_id,
           (SELECT s.views FROM view_snapshots s
             WHERE s.video_id = v.video_id AND s.snapshot_date = ?) AS latest,
           NULL AS baseline
    FROM videos v
    JOIN channels c ON c.channel_id = v.channel_id
    WHERE c.genre = ?
"""

_VIEWS_AND_BASELINE_AS_OF_SQL = """
    SELECT v.video_id,
           (SELECT s.views FROM view_snapshots s
             WHERE s.video_id = v.video_id AND s.snapshot_date = ?) AS latest,
           (SELECT s.views FROM view_snapshots s
             WHERE s.video_id = v.video_id AND s.snapshot_date <= ?
             ORDER BY s.snapshot_date DESC LIMIT 1) AS baseline
    FROM videos v
    JOIN channels c ON c.channel_id = v.channel_id
    WHERE c.genre = ?
"""

_GENRE_SNAPSHOT_DATES_SQL = """
    SELECT DISTINCT s.snapshot_date
    FROM view_snapshots s
    JOIN videos v ON v.video_id = s.video_id
    JOIN channels c ON c.channel_id = v.channel_id
    WHERE c.genre = ? AND v.song_id IS NOT NULL
    ORDER BY s.snapshot_date ASC
"""


def _latest_and_baseline_views(
    conn,
    genre: str,
    window_days: int | None,
    *,
    reference_date: date | None = None,
    as_of_date: date | None = None,
) -> dict[str, dict]:
    """
    Per video_id: {"latest": int, "baseline": int | None}. baseline is the
    snapshot nearest but not after (reference_date - window_days); None if
    there's no snapshot that old yet (too little history to compute an
    accurate delta, so callers should skip rather than guess). When
    `as_of_date` is set, latest is the snapshot taken on that date.

    Videos with no snapshots at all are omitted entirely, so a caller
    can't mistake "never measured" for a real zero.
    """
    if as_of_date is not None:
        as_of_iso = as_of_date.isoformat()
        if window_days:
            cutoff = (as_of_date - timedelta(days=window_days)).isoformat()
            rows = conn.execute(_VIEWS_AND_BASELINE_AS_OF_SQL, (as_of_iso, cutoff, genre))
        else:
            rows = conn.execute(_VIEWS_AS_OF_SQL, (as_of_iso, genre))
    elif window_days:
        ref_day = reference_date or date.today()
        cutoff = (ref_day - timedelta(days=window_days)).isoformat()
        rows = conn.execute(_LATEST_AND_BASELINE_VIEWS_SQL, (cutoff, genre))
    else:
        # No baseline is needed for cumulative/newest, so it isn't looked up.
        rows = conn.execute(_LATEST_VIEWS_SQL, (genre,))

    return {
        row["video_id"]: {"latest": row["latest"], "baseline": row["baseline"]}
        for row in rows
        if row["latest"] is not None
    }


# Refreshing every tracked video before every chart computation costs one
# YouTube API unit per 50 videos regardless of how small the chart is (see
# shared.youtube_api.batch_fetch_metadata) - for a 200-song chart drawn
# from a genre with ~15,000 tracked videos, that's paying for a ~300-unit
# genre-wide sweep to serve a request that only needed a few hundred of
# them, and it only gets more lopsided as the registry grows. `sync`'s own
# daily pass already re-measures every tracked video regardless of what
# any chart needs, so it remains the backstop that guarantees nothing is
# missed for more than a day; this pool only has to hold what could
# plausibly change *this chart's* outcome right now.
_CANDIDATE_RECENT_DAYS = 90  # a viral new release - the "APT." case - is how a video jumps into contention between two `sync` runs
_CANDIDATE_BUFFER = 3        # top (limit * buffer) songs by last-known views: the only ones actually close enough to be competitive

_CANDIDATE_ROWS_SQL = """
    SELECT v.video_id, v.title, v.song_id, v.published_at, v.tags, v.video_kind,
           c.is_shared AS channel_is_shared,
           c.open_distributor AS channel_open_distributor,
           sc.is_shared AS anchor_is_shared,
           sc.open_distributor AS anchor_open_distributor,
           CASE WHEN sc.channel_id IS NOT NULL AND sc.is_shared = 0
                THEN sc.display_name ELSE c.display_name END AS uploader,
           s.canonical_title,
           (SELECT vs.views FROM view_snapshots vs
             WHERE vs.video_id = v.video_id
             ORDER BY vs.snapshot_date DESC LIMIT 1) AS last_views
    FROM videos v
    JOIN channels c ON c.channel_id = v.channel_id
    LEFT JOIN songs s ON s.song_id = v.song_id
    LEFT JOIN channels sc ON sc.channel_id = s.channel_id
    WHERE c.genre = ? AND v.song_id IS NOT NULL
"""


def _candidate_video_ids(
    conn,
    genre: str,
    limit: int,
    published_within_days: int | None = None,
    required_video_kinds: list[str] | None = None,
    latest_release_date_only: bool = False,
    min_unconfirmed_distributor_views: int | None = None,
    artist_index=None,
    excluded_index=None,
    verify_live: bool = False,
    target_date_only: bool = False,
    target_date: date | None = None,
    *,
    enforce_upper_bound: bool = False,
    completed_days_only: bool = False,
    release_year: int | None = None,
    act_category: str | None = None,
    generation: str | None = None,
    entity: str = "song",
    max_per_act: int | None = None,
    release_years: tuple[int, int] | None = None,
    overrides: SongOverrides | None = None,
    video_ids: frozenset[str] | None = None,
    chart_name: str | None = None,
) -> list[str]:
    """
    Videos worth fetching a fresh view count for before computing this
    chart, rather than every video tracked in the genre - see the module
    comment above for why the rest is left to `sync`. When
    `published_within_days` is set, only song groups released within that
    window are considered, so older catalog entries neither get refreshed
    nor crowd out qualifying songs. A video qualifies if any of these hold:

      - never snapshotted: no baseline to even guess a rank from, so it
        could debut anywhere, including first.
      - published within _CANDIDATE_RECENT_DAYS: a new release going
        viral is how a video jumps into contention between two `sync`
        runs, and that's always a recent release, never a catalog title
        that's been sitting untouched for years.
      - a member of one of the current top (limit * _CANDIDATE_BUFFER)
        qualifying songs by last-known cumulative views (whatever the most
        recent snapshot on file says, even if stale) - the only songs
        actually close enough to the cutoff to matter. An act chart sums
        every qualifying song, and a max_per_act chart can reach far below the
        cutoff, so for both all of them qualify. A release_years chart takes
        that many songs from each year.

    Every member of a qualifying song is included, not just the one that
    triggered it, so the group's cumulative total is refreshed
    consistently rather than mixing one fresh member with stale ones.
    """
    rows = _apply_song_overrides(conn.execute(_CANDIDATE_ROWS_SQL, (genre,)).fetchall(), overrides)
    target_date_iso = target_date.isoformat() if (target_date_only and target_date is not None) else None
    groups = _eligible_groups(
        rows,
        published_within_days,
        required_video_kinds,
        latest_release_date_only=False,
        target_date_iso=target_date_iso,
        target_date=target_date,
        enforce_upper_bound=enforce_upper_bound,
        completed_days_only=completed_days_only,
        release_year=release_year,
        release_years=release_years,
    )
    groups = _filter_by_video_list(groups, rows, video_ids, chart_name=chart_name)
    groups = _without_excluded_songs(groups, rows, genre, excluded_index)
    groups, _ = _classified_groups(conn, genre, groups, act_category, entity, generation, max_per_act)
    if latest_release_date_only and groups:
        release_dates = {
            sid: _release_day(_group_published_at(members))
            for sid, members in groups.items()
        }
        eligible_dates = sorted(
            {
                release_dates[sid]
                for sid, members in groups.items()
                if not min_unconfirmed_distributor_views
                or _is_confirmed_song_group(members, artist_index)
                or any(r["last_views"] is None for r in members)
                or sum(r["last_views"] or 0 for r in members) >= min_unconfirmed_distributor_views
            },
            reverse=True,
        )
        if eligible_dates:
            # Live verification can drop every upload on the newest date, so refresh one fallback date too.
            keep_index = min(1, len(eligible_dates) - 1) if verify_live else 0
            cutoff_date = eligible_dates[keep_index]
            groups = {
                sid: members
                for sid, members in groups.items()
                if release_dates[sid] >= cutoff_date
            }

    recent_cutoff = ((target_date or today_kst()) - timedelta(days=_CANDIDATE_RECENT_DAYS)).isoformat()
    candidates: set[str] = set()

    for members in groups.values():
        for r in members:
            if r["last_views"] is None or _release_day(r["published_at"]) >= recent_cutoff:
                candidates.add(r["video_id"])

    ranked_groups = sorted(
        groups.values(),
        key=lambda members: sum(r["last_views"] or 0 for r in members),
        reverse=True,
    )
    whole_pool = entity == "act" or max_per_act is not None or video_ids is not None
    if whole_pool:
        contenders = ranked_groups
    elif release_years is not None:
        by_year: dict[int, list] = {}
        for members in ranked_groups:
            by_year.setdefault(_release_year(members), []).append(members)
        contenders = [m for year_groups in by_year.values() for m in year_groups[:limit * _CANDIDATE_BUFFER]]
    else:
        contenders = ranked_groups[:limit * _CANDIDATE_BUFFER]
    for members in contenders:
        candidates.update(r["video_id"] for r in members)

    return list(candidates)


def _ordered_representatives(
    members: list,
    views_by_id: dict,
    required: frozenset[str] | None,
) -> list:
    """
    Return snapshotted eligible members ordered by representative priority.

    When `required` is non-empty, only members whose video kind is in
    `required` qualify, ordered by latest views descending. Otherwise,
    visual members (kinds outside `_STATIC_VIDEO_KINDS`) come first ordered
    by latest views descending, followed by static members ordered by latest
    views descending. Equal-view ties preserve member iteration order. In a
    group with no MV, a pinned lyric video (from `<genre>_manual_videos.yaml`)
    counts as visual because each pin is a deliberate official pick. A
    clip override from the song override file comes first when it qualifies.
    """
    eligible = []
    for v in members:
        data = views_by_id.get(v["video_id"])
        if data is None or data["latest"] is None:
            continue
        eligible.append((v, _member_video_kind(v)))
    has_mv = any(kind == "mv" for _, kind in eligible)

    primary = []
    fallback = []
    for v, kind in eligible:
        if required is not None:
            if kind in required:
                primary.append(v)
        elif kind not in _STATIC_VIDEO_KINDS or (kind == "lyric" and not has_mv and _is_pinned_video(v)):
            primary.append(v)
        else:
            fallback.append(v)

    primary.sort(key=lambda v: views_by_id[v["video_id"]]["latest"], reverse=True)
    if required is None:
        fallback.sort(key=lambda v: views_by_id[v["video_id"]]["latest"], reverse=True)
        primary += fallback
    primary.sort(key=lambda v: _CLIP_OVERRIDE in v.keys() and v[_CLIP_OVERRIDE], reverse=True)
    return primary


def _is_pinned_video(row) -> bool:
    return "channel_source" in row.keys() and row["channel_source"] == "manual_video"


def _build_group_entry(
    members: list,
    views_by_id: dict,
    required_video_kinds: list[str] | set[str] | frozenset[str] | None = None,
) -> dict | None:
    """
    Compute everything a chart needs from one song group: summed
    cumulative views, summed gained views across members that have both
    a latest and baseline snapshot, the group's release timestamp
    (earliest upload, via _group_published_at), and a representative
    member that supplies the url/title used for rendering.

    Representative priority follows _ordered_representatives. Returns
    None if no eligible member has view data yet.
    """
    required = _validate_required_video_kinds(required_video_kinds)
    candidates = _ordered_representatives(members, views_by_id, required)
    if not candidates:
        return None

    cumulative_total = 0
    gained_total = 0
    has_gained = False
    for v in members:
        data = views_by_id.get(v["video_id"])
        if data is None or data["latest"] is None:
            continue
        cumulative_total += data["latest"]
        if data["baseline"] is not None:
            has_gained = True
            gained_total += data["latest"] - data["baseline"]

    return {
        "representative": candidates[0],
        "members":        members,
        "published_at":   _group_published_at(members),
        "cumulative":     cumulative_total,
        "gained":         gained_total if has_gained else None,
    }


def _verify_live_entries(
    entries: list[dict],
    limit: int,
    views_by_id: dict,
    required_video_kinds: list[str] | set[str] | frozenset[str] | None,
    *,
    raise_on_lookup_failure: bool = False,
) -> list[dict]:
    """
    Verify candidate representatives against YouTube in packed batches.

    When a group's primary representative is unavailable, check its
    remaining eligible siblings from `_ordered_representatives` in one
    packed batch and switch to the highest-priority live sibling while
    preserving group-level views, members, and release timestamp. Groups
    with no live eligible upload are omitted and backfilled from later
    entries until `limit` live entries are collected or `entries` ends.
    """
    if not entries or limit <= 0:
        return []

    required = _validate_required_video_kinds(required_video_kinds)
    live_by_url: dict[str, bool] = {}

    def _check_urls(urls: list[str]) -> None:
        pending = list(dict.fromkeys(u for u in urls if u not in live_by_url))
        if not pending:
            return
        if shutdown.requested():
            raise RuntimeError("stopped by user (Ctrl+C)")
        metadata.clear_last_lookup_errors()
        fetched = youtube_api.batch_fetch_metadata(pending)
        if shutdown.requested():
            raise RuntimeError("stopped by user (Ctrl+C)")
        if raise_on_lookup_failure:
            lookup_errors = _verification_lookup_errors()
            if lookup_errors:
                raise RuntimeError(f"Live verification lookup failed: {lookup_errors[0]}")
        for url in pending:
            live_by_url[url] = (
                (url in fetched)
                and not youtube_api.broadcast_pending(fetched[url])
                and not bool(fetched[url].get("contains_synthetic_media"))
                and not mv_filter.contains_ai_music_marker(
                    "",
                    tags=fetched[url].get("tags"),
                    description=fetched[url].get("description"),
                )
            )

    verified: list[dict] = []
    cursor = 0
    while len(verified) < limit and cursor < len(entries):
        needed = limit - len(verified)
        slice_entries = entries[cursor : cursor + needed]
        cursor += len(slice_entries)

        _check_urls([entry["representative"]["url"] for entry in slice_entries])

        fallbacks_by_entry: dict[int, list] = {}
        sibling_urls: list[str] = []
        for entry in slice_entries:
            rep_url = entry["representative"]["url"]
            if live_by_url.get(rep_url):
                continue
            candidates = _ordered_representatives(entry["members"], views_by_id, required)
            fallbacks = [c for c in candidates if c["url"] != rep_url]
            fallbacks_by_entry[id(entry)] = fallbacks
            sibling_urls.extend(c["url"] for c in fallbacks)

        if sibling_urls:
            _check_urls(sibling_urls)

        for entry in slice_entries:
            rep_url = entry["representative"]["url"]
            if live_by_url.get(rep_url):
                verified.append(entry)
                continue
            live_fallback = next(
                (c for c in fallbacks_by_entry.get(id(entry), ()) if live_by_url.get(c["url"])),
                None,
            )
            if live_fallback is not None:
                verified.append({**entry, "representative": live_fallback})

    return verified


def _select_act_entries(
    entries: list[dict],
    limit: int,
    views_by_id: dict,
    required_video_kinds: list[str] | set[str] | frozenset[str] | None,
    verify_live: bool,
) -> list[dict]:
    """
    Take the top `limit` acts, each featuring its highest-viewed song; with
    `verify_live`, its highest-viewed live song, and acts with none are skipped.
    """
    selected = []
    for entry in entries:
        if len(selected) >= limit:
            break
        songs = (
            _verify_live_entries(entry["songs"], 1, views_by_id, required_video_kinds)
            if verify_live
            else entry["songs"][:1]
        )
        if songs:
            selected.append({**entry, "representative": songs[0]["representative"], "top_song": songs[0]})
    return selected


def _sort_chart_entries(entries: list[dict], metric: str) -> list[dict]:
    if metric == "newest":
        return sorted(entries, key=lambda e: e["published_at"], reverse=True)
    if metric == "cumulative":
        return sorted(entries, key=lambda e: e["cumulative"], reverse=True)
    if metric == "gained":
        return sorted(entries, key=lambda e: e["gained"], reverse=True)
    raise ValueError(f"Unknown chart metric: {metric!r}")


def _rank_chart_entries(
    conn,
    definition: dict,
    *,
    video_rows: list | None = None,
    artist_index=None,
    excluded_index=None,
    target_day: date | None = None,
    target_date_iso: str | None = None,
    enforce_upper_bound: bool = False,
    completed_days_only: bool = False,
    views_by_id: dict[str, dict] | None = None,
) -> tuple[list[dict], dict[str, dict]]:
    """Build and filter eligible song (or act) entries, from latest views unless `views_by_id` is given."""
    chart_name = definition.get("name")
    genre = definition["genre"]
    metric = definition["metric"]
    window_days = definition.get("window_days")
    published_within_days = _validate_published_within_days(
        definition.get("published_within_days"), chart_name=chart_name
    )
    required_video_kinds = definition.get("required_video_kinds")
    min_unconfirmed_distributor_views = _validate_min_unconfirmed_distributor_views(
        definition.get("min_unconfirmed_distributor_views"), chart_name=chart_name
    )

    act_category = definition.get("act_category")
    generation = act_classifier.validate_generation(definition.get("generation"))
    entity = definition.get("entity") or "song"
    max_per_act = _validate_max_per_act(definition.get("max_per_act"), chart_name=chart_name)

    rows = _video_rows(conn, genre) if video_rows is None else video_rows
    rows = _apply_song_overrides(rows, load_song_overrides() if definition.get("overrides") else None)
    groups = _eligible_groups(
        rows,
        published_within_days,
        required_video_kinds,
        latest_release_date_only=False,
        target_date_iso=target_date_iso,
        target_date=target_day,
        enforce_upper_bound=enforce_upper_bound,
        completed_days_only=completed_days_only,
        release_year=_validate_release_year(definition.get("release_year"), chart_name=chart_name),
        release_years=definition.get("release_years"),
    )
    groups = _filter_by_video_list(
        groups, rows, load_video_list(definition.get("video_list"), chart_name=chart_name), chart_name=chart_name,
    )
    groups = _without_excluded_songs(groups, rows, genre, excluded_index)
    groups, classified = _classified_groups(conn, genre, groups, act_category, entity, generation, max_per_act)

    if views_by_id is None:
        views_by_id = _latest_and_baseline_views(
            conn,
            genre,
            window_days if metric == "gained" else None,
            reference_date=target_day,
        )

    entries = [
        e
        for e in (
            _build_group_entry(m, views_by_id, required_video_kinds)
            for m in groups.values()
        )
        if e is not None
    ]

    if metric not in ("newest", "cumulative", "gained"):
        raise ValueError(f"Unknown chart metric: {metric!r}")

    if min_unconfirmed_distributor_views:
        entries = [
            e for e in entries
            if e["cumulative"] >= min_unconfirmed_distributor_views
            or _is_confirmed_song_group(e["members"], artist_index)
        ]
    if metric == "gained":
        entries = [e for e in entries if e["gained"] is not None]
    if entity == "act":
        entries = _aggregate_act_entries(entries, classified, act_category, generation)
    elif max_per_act is not None:
        entries = _cap_entries_per_act(
            _sort_chart_entries(entries, metric), classified, max_per_act, act_category, generation
        )

    return entries, views_by_id


def _window_tolerance_days(days: int) -> int:
    return min(7, max(1, int(days) // 2))


def _select_prior_snapshot_date(
    snap_dates: list[date],
    definition: dict,
    *,
    target_day: date | None = None,
    explicit_target_date: bool = False,
) -> date | None:
    """Pick the comparison snapshot date for seeding a missing chart baseline."""
    if len(snap_dates) < 2:
        return None
    latest_snap = snap_dates[-1]
    upper_bound = (
        target_day
        if (explicit_target_date and target_day is not None and target_day < latest_snap)
        else latest_snap
    )
    earlier = [d for d in snap_dates if d < upper_bound]
    if not earlier:
        return None

    metric = definition.get("metric")
    window_days = definition.get("window_days")
    if metric == "gained" and window_days:
        window = int(window_days)
        window_tol = _window_tolerance_days(window)
        anchor = target_day or latest_snap
        delta_days = int(definition.get("views_delta_days") or window)
        desired = anchor - timedelta(days=delta_days)
        delta_tol = _window_tolerance_days(delta_days)
        candidates = []
        for d in earlier:
            if d >= anchor or abs((d - desired).days) > delta_tol:
                continue
            cutoff = d - timedelta(days=window)
            baseline_snap = max((s for s in snap_dates if s <= cutoff), default=None)
            if baseline_snap is not None and (cutoff - baseline_snap).days <= window_tol:
                candidates.append(d)
        if not candidates:
            return None
        return min(candidates, key=lambda d: (abs((d - desired).days), d > desired))

    delta_days = definition.get("views_delta_days")
    if delta_days:
        anchor = target_day or latest_snap
        desired = anchor - timedelta(days=int(delta_days))
        return min(earlier, key=lambda d: (abs((d - desired).days), d > desired))
    return earlier[-1]


_MIN_SEED_TRACKED_SHARE = 0.5


def _tracked_split(
    members: list, latest_views: dict, prior_views: dict, untracked_ids: set,
) -> tuple[float, float, int]:
    """
    Return the share of a song's current views held by members with a
    prior-date snapshot, its old views scaled from those members' growth,
    and its current views.
    """
    total = tracked = tracked_old = 0
    for v in members:
        data = latest_views.get(v["video_id"])
        if data is None:
            continue
        total += data["latest"]
        if v["video_id"] not in untracked_ids and v["video_id"] in prior_views:
            tracked += data["latest"]
            tracked_old += prior_views[v["video_id"]]["latest"]
    if not tracked:
        return 0.0, float(total), total
    return tracked / total, total * tracked_old / tracked, total


def snapshot_baseline_history(
    name: str,
    *,
    definition: dict | None = None,
    target_date: date | str | None = None,
    allow_incomplete_date: bool = False,
    today: date | None = None,
) -> dict[str, dict]:
    """
    Derive prior-date chart history from view_snapshots for a ranked chart
    that has no CSV baseline yet, keyed by video url (by act on act charts).
    Returns {} when the chart is unranked or when no earlier comparison
    snapshot date exists.
    """
    chart_def = definition if definition is not None else _load_definition(name)
    if not chart_def or not chart_def.get("ranked", True):
        return {}
    genre = chart_def.get("genre")
    metric = chart_def.get("metric")
    limit = chart_def.get("limit")
    if not genre or not metric or not limit or int(limit) <= 0:
        return {}

    target_day = resolve_chart_target_date(
        chart_def, target_date, allow_incomplete_date=allow_incomplete_date, today=today,
    )
    conn = _open_snapshot_connection()
    if conn is None:
        return {}
    try:
        snap_dates = sorted({
            date.fromisoformat(str(row["snapshot_date"])[:10])
            for row in conn.execute(_GENRE_SNAPSHOT_DATES_SQL, (genre,)).fetchall()
        })

        prior_date = _select_prior_snapshot_date(
            snap_dates,
            chart_def,
            target_day=target_day,
            explicit_target_date=target_date is not None,
        )
        if prior_date is None:
            return {}

        patterns_by_genre, _ = catalog._confirmed_artists(conn)
        artist_index = song_grouping.build_artist_index(patterns_by_genre.get(genre, ()))
        excluded_index = catalog._excluded_artist_index(genre)
        all_rows = _video_rows(conn, genre)
        latest_views = _latest_and_baseline_views(conn, genre, None)
        window_days = chart_def.get("window_days") if metric == "gained" else None
        prior_views = _latest_and_baseline_views(
            conn, genre, window_days, as_of_date=prior_date,
        )

        # prior_date is a snapshot_date, the host-local day the snapshot ran;
        # it stands in for the KST chart day of the prior ranking below.
        prior_iso = prior_date.isoformat()
        untracked_ids = {
            r["video_id"] for r in all_rows
            if _release_day(r["published_at"]) <= prior_iso
            and r["video_id"] in latest_views
            and r["video_id"] not in prior_views
        }
        # A member published by prior_date but not snapshotted on it counts at
        # its current views on both sides, so a song's change is measured over
        # its tracked members only. On a cumulative or newest chart its
        # unmeasured growth makes the old value an upper bound, so a song gets
        # no seed when such members hold most of its views or when scaling them
        # by the tracked growth moves its old rank. On a gained chart it has no
        # prior-window baseline, so it gains nothing, as in the live ranking.
        ranking_views = {**latest_views, **prior_views}
        entries, _ = _rank_chart_entries(
            conn,
            chart_def,
            video_rows=all_rows,
            artist_index=artist_index,
            excluded_index=excluded_index,
            target_day=prior_date,
            target_date_iso=prior_iso if chart_def.get("target_date_only") else None,
            enforce_upper_bound=True,
            completed_days_only=True,
            views_by_id=ranking_views,
        )
        if chart_def.get("latest_release_date_only") and entries:
            latest_date = max(_release_day(e["published_at"]) for e in entries)
            entries = [e for e in entries if _release_day(e["published_at"]) == latest_date]

        required = _validate_required_video_kinds(chart_def.get("required_video_kinds"))
        current_rows = (
            [r for r in all_rows if _release_day(r["published_at"]) <= target_day.isoformat()]
            if (chart_def.get("completed_days_only") and target_day is not None)
            else all_rows
        )
        current_groups = _group_videos(current_rows)

        splits = {
            _entry_key(e): _tracked_split(
                e["members"], latest_views, prior_views, untracked_ids,
            )
            for e in entries
        }
        ordered = _sort_chart_entries(entries, metric)
        prior_ranks = {
            _entry_key(e): rank for rank, e in enumerate(ordered, start=1)
        }

        # A second ranking takes the other end of each unmeasured value, and a
        # song whose rank differs between the two gets no seed. A song with no
        # tracked member shrinks by its own growth between the two newest
        # snapshot dates, stretched back to the prior date, or else by the
        # fastest growth among the chart's seeded songs.
        alt_entries = []
        if metric == "cumulative":
            growth = [
                total / old
                for share, old, total in (
                    splits[_entry_key(e)] for e in ordered[:int(limit)]
                )
                if share >= _MIN_SEED_TRACKED_SHARE and old > 0
            ]
            top_growth = max(growth, default=1.0)
            recent_views, stretch = {}, 1.0
            if snap_dates[-2] > prior_date:
                recent_views = _latest_and_baseline_views(
                    conn, genre, None, as_of_date=snap_dates[-2],
                )
                stretch = (snap_dates[-1] - prior_date) / (snap_dates[-1] - snap_dates[-2])
            for e in entries:
                share, old, total = splits[_entry_key(e)]
                if not share:
                    recent_share, recent_old, _ = _tracked_split(
                        e["members"], latest_views, recent_views, set(),
                    )
                    if recent_share >= _MIN_SEED_TRACKED_SHARE and recent_old > 0:
                        old = total / (total / recent_old) ** stretch
                    else:
                        old = total / top_growth
                alt_entries.append({**e, "cumulative": old})
        alt_ordered = _sort_chart_entries(alt_entries, metric) if alt_entries else ordered
        alt_ranks = {
            _entry_key(e): rank for rank, e in enumerate(alt_ordered, start=1)
        }

        history: dict[str, dict] = {}
        for entry in ordered + [
            e for e in alt_ordered if _entry_key(e) not in prior_ranks
        ]:
            key = _entry_key(entry)
            prior_rank = prior_ranks.get(key)
            if "act" in entry:
                history_key = key
            else:
                current_reps = _ordered_representatives(
                    current_groups.get(key, entry["members"]), latest_views, required,
                )
                if not current_reps:
                    continue
                history_key = current_reps[0]["url"]
            if (
                prior_rank is None
                or (metric != "gained" and splits[key][0] < _MIN_SEED_TRACKED_SHARE)
                or alt_ranks.get(key) != prior_rank
            ):
                history[history_key] = {"_untracked_prior": True}
            elif prior_rank <= int(limit):
                history[history_key] = {
                    "last_views": str(entry["cumulative"]),
                    "last_rank": str(prior_rank),
                }
        return history
    finally:
        conn.close()


def compute_chart(
    name: str,
    limit: int | None = None,
    verify_live: bool = False,
    target_date: date | str | None = None,
    *,
    allow_incomplete_date: bool = False,
    today: date | None = None,
    release_year: int | None = None,
) -> list[dict]:
    """
    `limit`, when given, overrides the chart definition's own limit (e.g.
    the CLI's --limit) - narrows the candidate-refresh pool and how many
    entries are returned, without touching data/charts.yaml. When
    `verify_live` is True, selected representatives are checked live via
    `youtube_api.batch_fetch_metadata` with sibling failover and backfill.
    When the chart sets `target_date_only`, eligible songs are restricted
    strictly to the resolved target date. `release_year` replaces the chart's
    own release_year. An act chart returns one entry per act, featuring its
    highest-viewed live song. A release_years chart returns the top `limit`
    songs of each year, newest year first and each year from its #1, with
    the year and the rank in it on every entry, so reverse playback runs
    from the first year's last rank to the last year's #1.
    """
    definition = _apply_release_year(_load_definition(name), release_year)
    genre                 = definition["genre"]
    metric                = definition["metric"]
    limit                 = limit if limit is not None else definition["limit"]
    published_within_days = _validate_published_within_days(
        definition.get("published_within_days"), chart_name=name
    )
    required_video_kinds  = definition.get("required_video_kinds")
    latest_release_date_only = bool(definition.get("latest_release_date_only", False))
    target_date_only      = bool(definition.get("target_date_only", False))
    completed_days_only = definition.get("completed_days_only", False)
    enforce_upper_bound = target_date is not None or completed_days_only
    target_day = resolve_chart_target_date(
        definition, target_date, allow_incomplete_date=allow_incomplete_date, today=today,
    ) or today
    target_date_iso = target_day.isoformat() if (target_date_only and target_day is not None) else None
    min_unconfirmed_distributor_views = _validate_min_unconfirmed_distributor_views(
        definition.get("min_unconfirmed_distributor_views"), chart_name=name
    )
    act_category = definition.get("act_category")
    generation = act_classifier.validate_generation(definition.get("generation"))
    entity = definition.get("entity") or "song"
    max_per_act = _validate_max_per_act(definition.get("max_per_act"), chart_name=name)
    release_years = definition.get("release_years")

    # Reads the local working copy, like every registry command - the data
    # repo itself is files in git, not a queryable database (see db.py's
    # module docstring). Only `sync`, `pull`, and `push` reach the data
    # repo; run `python run.py pull` first for the latest pushed state.
    conn = db.get_connection()
    try:
        patterns_by_genre, channels_by_genre = catalog._confirmed_artists(conn)
        artist_index = song_grouping.build_artist_index(patterns_by_genre.get(genre, ()))
        artist_channels = channels_by_genre.get(genre, {})
        excluded_index = catalog._excluded_artist_index(genre)

        # Refresh view_snapshots for the candidate pool before reading it,
        # so a chart run following an incomplete or skipped `sync` still has
        # current view data instead of zero. Narrowed to a candidate pool
        # rather than every tracked video - see _candidate_video_ids - and a
        # no-op for anything in that pool that already has today's snapshot.
        candidate_ids = _candidate_video_ids(
            conn, genre, limit, published_within_days, required_video_kinds,
            latest_release_date_only=latest_release_date_only,
            min_unconfirmed_distributor_views=min_unconfirmed_distributor_views,
            artist_index=artist_index,
            excluded_index=excluded_index,
            verify_live=verify_live,
            target_date_only=target_date_only,
            target_date=target_day,
            enforce_upper_bound=enforce_upper_bound,
            completed_days_only=completed_days_only,
            release_year=definition.get("release_year"),
            act_category=act_category,
            generation=generation,
            entity=entity,
            max_per_act=max_per_act,
            release_years=release_years,
            overrides=load_song_overrides() if definition.get("overrides") else None,
            video_ids=load_video_list(definition.get("video_list"), chart_name=name),
            chart_name=name,
        )
        print(f"  Refreshing view data for genre {genre!r} "
              f"({len(candidate_ids)} candidate video(s))...")
        metadata.clear_last_lookup_errors()
        snapshot.take_snapshot(video_ids=candidate_ids)
        if target_date_only and verify_live and candidate_ids:
            if shutdown.requested():
                raise RuntimeError("stopped by user (Ctrl+C)")
            snapshot_errors = _verification_lookup_errors()
            if snapshot_errors:
                raise RuntimeError(f"Live verification lookup failed: {snapshot_errors[0]}")

        entries, views_by_id = _rank_chart_entries(
            conn,
            definition,
            artist_index=artist_index,
            excluded_index=excluded_index,
            target_day=target_day,
            target_date_iso=target_date_iso,
            enforce_upper_bound=enforce_upper_bound,
            completed_days_only=completed_days_only,
        )

        if entity == "act":
            selected = _select_act_entries(
                _sort_chart_entries(entries, metric), limit, views_by_id, required_video_kinds, verify_live,
            )
        elif latest_release_date_only and verify_live:
            selected = []
            if limit > 0 and entries:
                by_date: dict[str, list[dict]] = {}
                for entry in entries:
                    by_date.setdefault(_release_day(entry["published_at"]), []).append(entry)
                for release_day in sorted(by_date, reverse=True):
                    date_entries = _sort_chart_entries(by_date[release_day], metric)
                    selected = _verify_live_entries(date_entries, limit, views_by_id, required_video_kinds)
                    if selected:
                        break
        else:
            if latest_release_date_only and entries:
                latest_date = max(_release_day(e["published_at"]) for e in entries)
                entries = [e for e in entries if _release_day(e["published_at"]) == latest_date]
            entries = _sort_chart_entries(entries, metric)
            blocks = (
                [
                    (year, [e for e in entries if to_kst_date(e["published_at"]).year == year])
                    for year in range(release_years[1], release_years[0] - 1, -1)
                ]
                if release_years is not None
                else [(None, entries)]
            )
            selected = []
            for year, block in blocks:
                picked = (
                    _verify_live_entries(
                        block,
                        limit,
                        views_by_id,
                        required_video_kinds,
                        raise_on_lookup_failure=target_date_only,
                    )
                    if verify_live
                    else (block[:limit] if limit > 0 else [])
                )
                if year is not None:
                    picked = [{**e, "chart_year": year, "year_rank": i} for i, e in enumerate(picked, 1)]
                selected.extend(picked)

        manual_audio_by_id = {
            entry["video_id"]: entry["audio_url"]
            for entry in discovery.manual_videos(genre)
            if entry.get("audio_url")
        }
        attach_only_channels = discovery.attach_only_channel_ids(genre)
        studio_live_channels = discovery.studio_live_channel_ids(genre)
        billing_aliases = {
            act.casefold(): (act, aliases)
            for act, aliases in discovery.performance_artist_aliases(genre).items()
        }
        results = []
        for entry in selected:
            song = entry.get("top_song", entry)
            rep = song["representative"]
            release_date = to_kst_date(song["published_at"])
            item = {
                "id":              rep["video_id"],
                "title":           rep["title"] or rep["canonical_title"],
                "uploader":        entry.get("act") or _display_uploader(
                    entry["members"], rep, artist_index, artist_channels,
                ),
                "views":           entry["cumulative"],
                "upload_date":     release_date.strftime("%Y%m%d"),
                "duration":        0,
                "release_year":    release_date.year,
                "release_date":    release_date.strftime("%Y.%m.%d"),
                "years_on_chart":  max(1, today_kst().year - release_date.year + 1),
                "url":             rep["url"],
            }
            view_sources = _group_view_sources(entry["members"], views_by_id)
            if view_sources:
                item["view_sources"] = view_sources
            audio_url = _select_studio_audio_sibling(
                rep,
                song["members"],
                views_by_id,
                manual_audio_by_id=manual_audio_by_id,
                attach_only_channel_ids=attach_only_channels,
                studio_live_channel_ids=studio_live_channels,
            )
            if audio_url:
                item["audio_url"] = audio_url
            act = _song_act(song["members"], artist_index, attach_only_channels) if billing_aliases else None
            if act and act.casefold() in billing_aliases:
                item["credit_act"], aliases = billing_aliases[act.casefold()]
                item["credit_aliases"] = list(aliases)
            if "act" in entry:
                item.update(act=entry["act"], act_type=entry["act_type"], releases=len(entry["songs"]),
                            debut_year=entry["debut_year"])
            if "chart_year" in entry:
                item.update(chart_year=entry["chart_year"], year_rank=entry["year_rank"])
            results.append(item)
        return results
    finally:
        conn.close()
