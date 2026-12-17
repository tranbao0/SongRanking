"""
Merges channel discovery across providers into the `channels` table.

Wikidata is the only automated source, and is authoritative: an artist it
tags with the genre and links to a YouTube channel is included. A manual
per-genre yaml adds what it cannot - label, distributor and broadcaster
channels have no Wikidata artist entry however much of the genre they
carry - and an exclude yaml prunes anything that shouldn't be tracked.

Genre membership is decided per channel: uploads from other genres carry
the same standard label formatting, so no title-level filter can separate
them.

A third yaml, `<genre>_manual_videos.yaml`, pins individual videos rather
than whole channels - for a genre song that sits on a channel which is
mostly something else entirely (a movie studio's channel, a late-night
show's channel), where adding the channel via the manual yaml above would
pull in everything else it has ever posted. Each pinned video still needs
a row in `channels` (videos have a NOT NULL FK to it), so one is
synthesized here with source "manual_video" - catalog.py recognizes that
source and fetches only the pinned video ID(s) for it, never that
channel's upload history.
"""

import json
from datetime import date
from pathlib import Path

import requests
import yaml

from registry import db
from registry.providers import wikidata
from shared import config
from shared.youtube_api import extract_video_id

CHANNELS_DIR = config.CHANNELS_DIR

KNOWN_GENRES = sorted(wikidata.GENRE_QIDS)


def _load_yaml_list(path: Path) -> list:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or []


def _load_yaml_dict(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return data


def _manual_channels(genre: str) -> list[dict]:
    entries = _load_yaml_list(CHANNELS_DIR / f"{genre}_manual.yaml")
    return [
        {
            "channel_id":               e["channel_id"],
            "genre":                    genre,
            "display_name":             e.get("display_name", e["channel_id"]),
            "source":                   "manual",
            "is_shared":                int(bool(e.get("shared"))),
            "require_confirmed_artist": int(bool(e.get("require_confirmed_artist"))),
            "open_distributor":         int(bool(e.get("open_distributor"))),
            "source_ref":               None,
            "added_date":               date.today().isoformat(),
        }
        for e in entries
    ]


def apply_manual_shared_flags(conn, genres=None, *, preview=False) -> int:
    """
    Refresh existing channels from local YAML and return the number of changed rows.
    A changed row's upload history is walked in full again on the next sync.
    """
    if genres is None:
        genres = [row[0] for row in conn.execute("SELECT DISTINCT genre FROM channels")]
    flags = {
        (entry["genre"], entry["channel_id"]): (
            entry["is_shared"],
            entry["require_confirmed_artist"],
            entry["open_distributor"],
        )
        for genre in genres for entry in _manual_channels(genre)
    }
    columns = {row[1] for row in conn.execute("PRAGMA table_info(channels)")}
    has_shared = "is_shared" in columns
    has_require = "require_confirmed_artist" in columns
    has_open = "open_distributor" in columns
    shared_column = "is_shared" if has_shared else "0"
    require_column = "require_confirmed_artist" if has_require else "0"
    open_column = "open_distributor" if has_open else "0"
    updates = []
    for genre, channel_id, shared, require, open_dist in conn.execute(
        f"SELECT genre, channel_id, {shared_column}, {require_column}, {open_column} FROM channels"
    ):
        target = flags.get((genre, channel_id), (shared, require, open_dist))
        if target != (shared, require, open_dist):
            updates.append((target[0], target[1], target[2], channel_id))
    if updates and not preview:
        if not has_shared:
            conn.execute(db._ADD_SHARED_FLAG)
        if not has_require:
            conn.execute(db._ADD_REQUIRE_CONFIRMED_ARTIST_FLAG)
        if not has_open:
            conn.execute(db._ADD_OPEN_DISTRIBUTOR_FLAG)
        history_reset = ", history_complete = 0" if "history_complete" in columns else ""
        conn.executemany(
            "UPDATE channels SET is_shared = ?, require_confirmed_artist = ?, open_distributor = ?"
            f"{history_reset} WHERE channel_id = ?",
            updates,
        )
    return len(updates)


def _excluded_channel_ids(genre: str) -> set[str]:
    entries = _load_yaml_list(CHANNELS_DIR / f"{genre}_exclude.yaml")
    return {e["channel_id"] if isinstance(e, dict) else e for e in entries}


def attach_only_channel_ids(genre: str) -> set[str]:
    """Return channel IDs configured with `attach_only: true` in `<genre>_manual.yaml`."""
    entries = _load_yaml_list(CHANNELS_DIR / f"{genre}_manual.yaml")
    return {
        e["channel_id"]
        for e in entries
        if isinstance(e, dict) and e.get("channel_id") and e.get("attach_only")
    }


PERFORMANCE_SOURCE = "performance_source"


def is_performance_source_channel(channel_source: str | None) -> bool:
    """Return True when a channel row is managed by performance discovery."""
    return channel_source == PERFORMANCE_SOURCE


def is_attach_only_channel(
    genre: str | None,
    channel_id: str | None,
    channel_source: str | None,
    *,
    attach_only_ids: set[str] | frozenset[str] | None = None,
) -> bool:
    """Return True when a channel's uploads only attach to existing songs: `attach_only` and performance-source channels."""
    if is_performance_source_channel(channel_source):
        return True
    if not channel_id:
        return False
    ids = attach_only_ids if attach_only_ids is not None else (attach_only_channel_ids(genre) if genre else ())
    return channel_id in ids


def performance_sources(genre: str) -> list[dict]:
    """Load verified third-party performance channels from `<genre>_performance_sources.yaml`."""
    doc = _load_yaml_dict(CHANNELS_DIR / f"{genre}_performance_sources.yaml")
    entries = doc.get("channels") or []
    sources: list[dict] = []
    for entry in entries:
        if not isinstance(entry, dict) or not entry.get("channel_id"):
            continue
        cid = str(entry["channel_id"]).strip()
        if not cid:
            continue
        default_kind = str(entry.get("default_kind") or "stage").strip().lower()
        sources.append({
            "channel_id": cid,
            "display_name": str(entry.get("display_name") or cid).strip(),
            "category": str(entry.get("category") or "tv").strip().lower(),
            "default_kind": default_kind,
            "studio_live": bool(entry.get("studio_live")),
            "require_format_marker": bool(entry.get("require_format_marker")),
            "soundtrack": bool(entry.get("soundtrack")),
        })
    return sources


def studio_live_channel_ids(genre: str) -> set[str]:
    """Return performance-source channel IDs whose live sessions keep studio-quality mic audio."""
    return {
        entry["channel_id"]
        for entry in performance_sources(genre)
        if entry.get("studio_live")
    }


def is_studio_live_channel(
    genre: str | None,
    channel_id: str | None,
    channel_source: str | None,
    *,
    studio_live_ids: set[str] | frozenset[str] | None = None,
) -> bool:
    """Return True when a performance_source channel keeps its own live studio audio."""
    if not is_performance_source_channel(channel_source) or not channel_id:
        return False
    ids = (
        studio_live_ids
        if studio_live_ids is not None
        else (studio_live_channel_ids(genre) if genre else ())
    )
    return channel_id in ids


def performance_artist_aliases(genre: str) -> dict[str, tuple[str, ...]]:
    """Load optional performance-billing aliases (e.g. cast vocalists) from `<genre>_performance_sources.yaml`."""
    doc = _load_yaml_dict(CHANNELS_DIR / f"{genre}_performance_sources.yaml")
    raw_aliases = doc.get("artist_aliases") or {}
    if not isinstance(raw_aliases, dict):
        raise ValueError(f"Expected mapping for 'artist_aliases' in {genre}_performance_sources.yaml")
    aliases: dict[str, tuple[str, ...]] = {}
    for artist, names in raw_aliases.items():
        clean_artist = str(artist).strip()
        if not clean_artist or not isinstance(names, list):
            continue
        terms = tuple(str(n).strip() for n in names if str(n).strip())
        if terms:
            aliases[clean_artist] = terms
    return aliases


def excluded_artists(genre: str) -> list[tuple[str, tuple[str, ...]]]:
    """Return (artist_name, match_terms) tuples from `<genre>_exclude_artists.yaml`."""
    entries = _load_yaml_list(CHANNELS_DIR / f"{genre}_exclude_artists.yaml")
    excluded: list[tuple[str, tuple[str, ...]]] = []
    for raw in entries:
        if isinstance(raw, dict):
            name = str(raw.get("name") or "").strip()
            raw_terms = raw.get("match")
            if raw_terms is None:
                terms = (name,) if name else ()
            else:
                terms = tuple(str(t).strip() for t in raw_terms if str(t).strip())
        else:
            name = str(raw or "").strip()
            terms = (name,) if name else ()
        if name and terms:
            excluded.append((name, terms))
    return excluded


def excluded_song_ids(genre: str) -> frozenset[str]:
    """
    Video IDs from `<genre>_exclude_songs.yaml`, whose songs stay out of the
    registry and charts on every channel. A pinned upload and its pinned
    audio are one recording, so listing either one excludes both.
    """
    ids = set()
    for entry in _load_yaml_list(CHANNELS_DIR / f"{genre}_exclude_songs.yaml"):
        if not (entry.get("video_id") and entry.get("reason") and entry.get("source")):
            raise ValueError(f"Each {genre}_exclude_songs.yaml entry needs video_id, reason and source: {entry}")
        ids.add(str(entry["video_id"]).strip())
    if ids:
        for entry in _load_yaml_list(CHANNELS_DIR / f"{genre}_manual_videos.yaml"):
            linked = {entry["video_id"], manual_video_audio_id(entry)} - {None}
            if linked & ids:
                ids |= linked
    return frozenset(ids)


def artist_aliases(genre: str) -> list[tuple[str, str, tuple[str, ...], bool]]:
    """Return (alias_name, target_artist, match_terms, performer_only) tuples from `<genre>_aliases.yaml`."""
    entries = _load_yaml_list(CHANNELS_DIR / f"{genre}_aliases.yaml")
    aliases: list[tuple[str, str, tuple[str, ...], bool]] = []
    for entry in entries:
        artist = entry["artist"].strip()
        if not artist:
            continue
        for raw in entry.get("aliases") or []:
            if isinstance(raw, dict):
                name = str(raw["name"]).strip()
                raw_terms = raw.get("match")
                if raw_terms is None:
                    terms = (name,) if name else ()
                else:
                    terms = tuple(str(t).strip() for t in raw_terms if str(t).strip())
                performer_only = bool(raw.get("performer_only"))
            else:
                name = str(raw).strip()
                terms = (name,) if name else ()
                performer_only = False
            if name and terms:
                aliases.append((name, artist, terms, performer_only))
    return aliases


def _validated_act_type_map(raw_map, section: str, path: Path) -> dict[str, str]:
    if raw_map is None:
        return {}
    if not isinstance(raw_map, dict):
        raise ValueError(f"Expected mapping for {section!r} in {path}")
    result: dict[str, str] = {}
    for key, value in raw_map.items():
        clean_key = str(key).strip()
        if not clean_key:
            continue
        validated = db.validate_act_type(str(value).strip() if value is not None else None)
        if validated is None:
            raise ValueError(f"Null act_type for {clean_key!r} in {section!r} ({path})")
        result[clean_key] = validated
    return result


def act_type_overrides(genre: str) -> dict[str, dict[str, str]]:
    """Load and validate curated channel and act overrides from `<genre>_act_types.yaml`."""
    path = CHANNELS_DIR / f"{genre}_act_types.yaml"
    data = _load_yaml_dict(path)
    return {
        "channels": _validated_act_type_map(data.get("channels"), "channels", path),
        "acts": _validated_act_type_map(data.get("acts"), "acts", path),
    }


def act_external_names(genre: str) -> frozenset[str]:
    """Load `external_acts`: names typed under `acts:` that are not acts of this genre."""
    path = CHANNELS_DIR / f"{genre}_act_types.yaml"
    data = _load_yaml_dict(path)
    names = frozenset(str(name).strip() for name in data.get("external_acts") or () if str(name).strip())
    if missing := names - set(_validated_act_type_map(data.get("acts"), "acts", path)):
        raise ValueError(f"external_acts not typed under 'acts' in {path}: {sorted(missing)}")
    return names


def act_debut_year_overrides(genre: str) -> dict[str, int]:
    """Load and validate curated act debut years from `<genre>_act_types.yaml`."""
    path = CHANNELS_DIR / f"{genre}_act_types.yaml"
    raw = _load_yaml_dict(path).get("debut_years")
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping for 'debut_years' in {path}")
    result: dict[str, int] = {}
    for key, value in raw.items():
        clean_key = str(key).strip()
        if not clean_key:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or not 1950 <= value <= 2100:
            raise ValueError(
                f"Invalid debut year {value!r} for {clean_key!r} in 'debut_years' ({path}); "
                "expected an integer year in 1950..2100"
            )
        result[clean_key] = value
    return result


def act_parent_overrides(genre: str) -> dict[str, str]:
    """Load curated sub-unit to parent group names from `<genre>_act_types.yaml`."""
    path = CHANNELS_DIR / f"{genre}_act_types.yaml"
    raw = _load_yaml_dict(path).get("parent_act")
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping for 'parent_act' in {path}")
    result = {str(unit).strip(): str(parent or "").strip() for unit, parent in raw.items() if str(unit).strip()}
    units = {unit.casefold() for unit in result}
    for unit, parent in result.items():
        if not parent or parent.casefold() in units:
            raise ValueError(
                f"Invalid parent {parent!r} for {unit!r} in 'parent_act' ({path}); "
                "expected a group name that is not itself a sub-unit"
            )
    return result


def act_classifier_aliases(genre: str) -> list[tuple[str, str | None, tuple[str, ...], bool, str | None]]:
    """Load classifier-only spelling and member-act aliases from `<genre>_act_types.yaml`."""
    path = CHANNELS_DIR / f"{genre}_act_types.yaml"
    raw_aliases = _load_yaml_dict(path).get("aliases")
    if raw_aliases is None:
        return []
    if not isinstance(raw_aliases, dict):
        raise ValueError(f"Expected mapping for 'aliases' in {path}")
    entries: list[tuple[str, str | None, tuple[str, ...], bool, str | None]] = []
    for raw_canon, spec in raw_aliases.items():
        canon = str(raw_canon).strip()
        if not canon:
            continue
        if isinstance(spec, list):
            anchor = None
            terms = tuple(str(t).strip() for t in spec if str(t).strip())
            performer_only = False
            act_type = None
        elif isinstance(spec, dict):
            raw_anchor = spec.get("anchor")
            anchor = str(raw_anchor).strip() or None if raw_anchor is not None else None
            raw_match = spec.get("match")
            if raw_match is None:
                terms = (canon,)
            else:
                terms = tuple(str(t).strip() for t in raw_match if str(t).strip())
            performer_only = bool(spec.get("performer_only"))
            raw_act_type = spec.get("act_type")
            act_type = (
                db.validate_act_type(str(raw_act_type).strip())
                if raw_act_type is not None
                else None
            )
        else:
            raise ValueError(f"Invalid alias spec for {canon!r} in 'aliases' ({path})")
        if terms:
            entries.append((canon, anchor, terms, performer_only, act_type))
    return entries


def sync_act_types(conn, genre: str = "kpop", *, force: bool = False) -> dict[str, int]:
    """
    Backfill channels.act_type for one genre from curated overrides and
    Wikidata wbgetentities. Curated YAML overrides always win over Wikidata.

    Unless force=True, only channels with source_ref IS NOT NULL and
    act_type IS NULL (and without a curated override) are queried from
    Wikidata. Operates in the caller's transaction.
    """
    overrides = act_type_overrides(genre)
    channel_overrides = overrides["channels"]
    act_overrides = {name.lower(): act_type for name, act_type in overrides["acts"].items()}

    rows = conn.execute(
        "SELECT channel_id, display_name, source_ref, act_type, is_shared "
        "FROM channels WHERE genre = ? ORDER BY channel_id",
        (genre,),
    ).fetchall()

    override_updates: list[tuple[str, str]] = []
    wikidata_candidates: list[tuple[str, str, str | None]] = []

    for row in rows:
        channel_id = row["channel_id"]
        current = row["act_type"]
        override = channel_overrides.get(channel_id)
        if override is None and not row["is_shared"]:
            override = act_overrides.get((row["display_name"] or "").strip().lower())
        if override is not None:
            if override != current:
                override_updates.append((channel_id, override))
            continue
        source_ref = (row["source_ref"] or "").strip()
        if source_ref and (force or current is None):
            wikidata_candidates.append((channel_id, source_ref, current))

    if override_updates:
        db.set_channel_act_types(conn, override_updates)

    qids_to_fetch = list(dict.fromkeys(qid for _, qid, _ in wikidata_candidates))
    wikidata_types = wikidata.fetch_act_types(qids_to_fetch) if qids_to_fetch else {}

    wikidata_updates: list[tuple[str, str]] = []
    for channel_id, source_ref, current in wikidata_candidates:
        resolved = wikidata_types.get(source_ref)
        if resolved is not None and resolved != current:
            wikidata_updates.append((channel_id, resolved))

    if wikidata_updates:
        db.set_channel_act_types(conn, wikidata_updates)

    return {
        "updated": len(override_updates) + len(wikidata_updates),
        "from_wikidata": len(wikidata_updates),
        "from_overrides": len(override_updates),
        "queried_qids": len(qids_to_fetch),
    }


def manual_videos(genre: str) -> list[dict]:
    """
    Individually pinned videos for `genre`, from `<genre>_manual_videos.yaml`.
    Each entry names the real channel that uploaded it - catalog.py uses
    that to fetch just this video rather than the channel's history. A pin
    of an excluded song is left out, so the exclusion wins.
    """
    entries = _load_yaml_list(CHANNELS_DIR / f"{genre}_manual_videos.yaml")
    excluded = excluded_song_ids(genre)
    out: list[dict] = []
    for e in entries:
        if e["video_id"] in excluded:
            continue
        item = {
            "video_id":             e["video_id"],
            "channel_id":           e["channel_id"],
            "genre":                genre,
            "display_name":         e.get("display_name", e["video_id"]),
            "artist":               str(e["artist"]).strip() or None if e.get("artist") is not None else None,
            "anchor_channel_id":    (
                str(e["anchor_channel_id"]).strip() or None
                if e.get("anchor_channel_id") is not None else None
            ),
            "channel_display_name": (
                str(e["channel_display_name"]).strip() or None
                if e.get("channel_display_name") is not None else None
            ),
        }
        audio_url = str(e["audio_url"]).strip() if e.get("audio_url") is not None else ""
        if audio_url:
            item["audio_url"] = audio_url
        out.append(item)
    return out


def manual_video_audio_id(entry: dict) -> str | None:
    """Return the YouTube video ID from a manual-video entry's audio_url, or None."""
    audio_url = (entry.get("audio_url") or "").strip()
    if not audio_url:
        return None
    try:
        audio_id = extract_video_id(audio_url)
    except ValueError:
        return None
    return None if audio_id == entry.get("video_id") else audio_id


def discover_genre(genre: str) -> list[dict]:
    """
    Cross-reference all sources for one genre and return the merged,
    de-duplicated, exclude-filtered channel list (not yet persisted).
    """
    merged: dict[str, dict] = {}
    explicit_display_name: set[str] = set()

    # Lowest priority: a placeholder so a pinned video's channel has
    # somewhere to live (see module docstring). Full channel entries below
    # overwrite this placeholder, since their normal walk already reaches
    # the pinned video.
    for video in manual_videos(genre):
        cid = video["channel_id"]
        chan_name = (video.get("channel_display_name") or "").strip() or None
        if cid not in merged:
            merged[cid] = {
                "channel_id":               cid,
                "genre":                    genre,
                "display_name":             chan_name if chan_name else f"{video['display_name']} (pinned video only)",
                "source":                   "manual_video",
                "is_shared":                0,
                "require_confirmed_artist": 0,
                "open_distributor":         0,
                "source_ref":               None,
                "added_date":               date.today().isoformat(),
            }
            if chan_name:
                explicit_display_name.add(cid)
        elif chan_name and cid not in explicit_display_name:
            merged[cid]["display_name"] = chan_name
            explicit_display_name.add(cid)

    for entry in wikidata.discover_channels(genre):
        merged[entry["channel_id"]] = {
            **entry,
            "is_shared": 0,
            "require_confirmed_artist": 0,
            "open_distributor": 0,
        }
    for entry in _manual_channels(genre):
        native_names = merged.get(entry["channel_id"], {}).get("native_names")
        merged[entry["channel_id"]] = entry  # manual overrides everything
        if native_names is not None:
            entry["native_names"] = native_names

    for channel_id in _excluded_channel_ids(genre):
        merged.pop(channel_id, None)

    return list(merged.values())


_BEST_SONG_HOST = """
    SELECT channels.channel_id
    FROM videos
    JOIN channels ON channels.channel_id = videos.channel_id
    WHERE videos.song_id = songs.song_id
    GROUP BY channels.channel_id
    ORDER BY (channels.is_shared = 0 AND channels.source IN ('wikidata', 'manual')) DESC,
             (channels.is_shared = 0) DESC,
             COUNT(*) DESC,
             channels.channel_id
    LIMIT 1
"""


def _purge_excluded(conn, genre: str) -> int:
    """
    Remove excluded channels, their videos, and songs left with no videos.

    Move each surviving song anchored to an excluded channel to a channel
    that still hosts its videos. Prefer non-shared channels, then more
    videos, then the lowest channel ID. Return the number of channels removed.
    """
    excluded = _excluded_channel_ids(genre)
    if not excluded:
        return 0

    params = list(excluded)
    placeholders = ",".join("?" for _ in params)
    conn.execute(
        f"""DELETE FROM view_snapshots WHERE video_id IN
            (SELECT video_id FROM videos WHERE channel_id IN ({placeholders}))""",
        params,
    )
    conn.execute(f"DELETE FROM rejected_videos WHERE channel_id IN ({placeholders})", params)
    conn.execute(f"DELETE FROM videos WHERE channel_id IN ({placeholders})", params)
    conn.execute(
        "DELETE FROM songs WHERE song_id NOT IN "
        "(SELECT song_id FROM videos WHERE song_id IS NOT NULL)"
    )
    conn.execute(
        f"""UPDATE songs
            SET channel_id = ({_BEST_SONG_HOST})
            WHERE songs.channel_id IN ({placeholders})""",
        params,
    )
    cursor = conn.execute(f"DELETE FROM channels WHERE channel_id IN ({placeholders})", params)
    return cursor.rowcount


def sync_channels(genres: list[str]) -> dict[str, int]:
    """
    Run discovery for each genre and upsert results into the local registry.
    Committed per genre rather than once at the end, and one genre's
    Wikidata failure doesn't take the rest down with it - discover_channels
    already retries a transient error itself (see wikidata.py), so a genre
    only lands here if that's exhausted. Returns {genre: channel_count} for
    reporting; a genre whose discovery failed is omitted from it.
    """
    conn = db.get_connection()
    counts = {}
    try:
        for genre in genres:
            print(f"  [discovery] {genre}: querying Wikidata and manual sources...")

            # Excluded channels are dropped from the registry, not merely
            # left out of this run's discovery. Filtering discover_genre()'s
            # output alone would silently do nothing for a channel already
            # catalogued - the upsert below only inserts and updates - so
            # adding an entry to the exclude file would appear to have no
            # effect on exactly the channel it was written for. Independent
            # of the Wikidata query below, so it's committed on its own and
            # applies even when that query ends up failing.
            _purge_excluded(conn, genre)
            apply_manual_shared_flags(conn, [genre])
            conn.commit()

            try:
                channels = discover_genre(genre)
            except requests.RequestException as e:
                print(f"  [discovery] {genre}: Wikidata query failed ({e}), skipping this genre")
                continue

            rows = [
                {
                    **channel,
                    "is_shared": int(bool(channel.get("is_shared"))),
                    "require_confirmed_artist": int(bool(channel.get("require_confirmed_artist"))),
                    "open_distributor": int(bool(channel.get("open_distributor"))),
                    "native_names": (
                        json.dumps(channel["native_names"], ensure_ascii=False)
                        if channel.get("native_names") is not None else None
                    ),
                }
                for channel in channels
            ]
            conn.executemany(
                """
                INSERT INTO channels (
                    channel_id, genre, display_name, source, source_ref, added_date,
                    is_shared, require_confirmed_artist, open_distributor, native_names
                )
                VALUES (
                    :channel_id, :genre, :display_name, :source, :source_ref, :added_date,
                    :is_shared, :require_confirmed_artist, :open_distributor, :native_names
                )
                ON CONFLICT(channel_id) DO UPDATE SET
                    history_complete=CASE
                        WHEN channels.source = 'manual_video' AND excluded.source != 'manual_video' THEN 0
                        WHEN channels.is_shared != excluded.is_shared
                          OR channels.require_confirmed_artist != excluded.require_confirmed_artist
                          OR channels.open_distributor != excluded.open_distributor THEN 0
                        ELSE channels.history_complete
                    END,
                    genre=excluded.genre,
                    display_name=excluded.display_name,
                    source=excluded.source,
                    source_ref=excluded.source_ref,
                    is_shared=excluded.is_shared,
                    require_confirmed_artist=excluded.require_confirmed_artist,
                    open_distributor=excluded.open_distributor,
                    native_names=COALESCE(excluded.native_names, channels.native_names)
                """,
                rows,
            )
            conn.commit()
            try:
                sync_act_types(conn, genre=genre)
            except requests.RequestException as e:
                print(f"  [discovery] {genre}: Wikidata act_type lookup failed ({e}), keeping overrides only")
            conn.commit()
            counts[genre] = len(channels)
    finally:
        conn.close()
    return counts
