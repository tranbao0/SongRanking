"""Clean the local registry and keep a copy of its previous state."""

import json
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import datetime
from itertools import groupby

from registry import catalog, db, discovery, song_grouping
from shared.mv_filter import contains_ai_music_marker, is_blocked_title, is_explicitly_blocked_title
from shared.text_norm import normalize_text


def _title_updates(conn, table, key, title_column):
    updates = []
    for row in conn.execute(f"SELECT {key}, {title_column} FROM {table}"):
        title = normalize_text(row[title_column])
        if title != row[title_column]:
            updates.append((title, row[key]))
    return updates


def _pinned_video_ids(conn) -> set[str]:
    genres = [row[0] for row in conn.execute("SELECT DISTINCT genre FROM channels")]
    pinned: set[str] = set()
    for genre in genres:
        for v in discovery.manual_videos(genre):
            pinned.add(v["video_id"])
            audio_id = discovery.manual_video_audio_id(v)
            if audio_id:
                pinned.add(audio_id)
    return pinned


def _attach_only_rule(conn):
    ids = {
        genre: discovery.attach_only_channel_ids(genre)
        for (genre,) in conn.execute("SELECT DISTINCT genre FROM channels")
    }
    return lambda genre, channel_id, source: discovery.is_attach_only_channel(
        genre, channel_id, source, attach_only_ids=ids.get(genre, frozenset()),
    )


def _legacy_uploads(conn):
    newest = conn.execute("SELECT MAX(snapshot_date) FROM view_snapshots").fetchone()[0]
    decoupled = conn.execute("""
        SELECT 1 FROM view_snapshots s
        JOIN videos v ON v.video_id = s.video_id
        WHERE s.snapshot_date = ? AND v.song_id IS NULL
        LIMIT 1
    """, (newest,)).fetchone()
    if decoupled:
        print("  Skipping legacy upload cleanup. Run regroup first.")
        return []

    rows = conn.execute("""
        SELECT v.video_id, v.channel_id, v.title, c.display_name, c.genre, c.source,
               EXISTS(SELECT 1 FROM view_snapshots s WHERE s.video_id = v.video_id) AS has_snapshots
        FROM videos v
        LEFT JOIN channels c ON c.channel_id = v.channel_id
        WHERE v.song_id IS NULL AND COALESCE(c.source, '') != 'manual_video'
        ORDER BY v.video_id
    """)
    pinned_ids = _pinned_video_ids(conn)
    is_attach_only = _attach_only_rule(conn)
    uploads = []
    for row in rows:
        if row["video_id"] in pinned_ids:
            continue
        title = normalize_text(row["title"])
        attach_only = is_attach_only(row["genre"], row["channel_id"], row["source"])
        if is_blocked_title(title, channel_name=row["display_name"], attach_only=attach_only):
            uploads.append({**dict(row), "title": title, "reason": "title"})
        elif row["has_snapshots"]:
            uploads.append({**dict(row), "title": title, "reason": "grouping"})
    return uploads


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


def _blocked_grouped_uploads(conn):
    video_columns = {row[1] for row in conn.execute("PRAGMA table_info(videos)")}
    channel_columns = {row[1] for row in conn.execute("PRAGMA table_info(channels)")}
    tags_column = "v.tags" if "tags" in video_columns else "NULL AS tags"
    shared_column = "c.is_shared" if "is_shared" in channel_columns else "0 AS is_shared"
    rows = conn.execute(f"""
        SELECT v.video_id, v.channel_id, v.song_id, v.title, {tags_column},
               c.display_name, c.genre, c.source, {shared_column}
        FROM videos v
        JOIN channels c ON c.channel_id = v.channel_id
        WHERE v.song_id IS NOT NULL AND c.source != 'manual_video'
        ORDER BY v.video_id
    """)
    pinned_ids = _pinned_video_ids(conn)
    is_attach_only = _attach_only_rule(conn)
    excluded_indexes = {}
    uploads = []
    for row in rows:
        if row["video_id"] in pinned_ids:
            continue
        title = normalize_text(row["title"])
        tags = _parse_tags(row["tags"])
        attach_only = is_attach_only(row["genre"], row["channel_id"], row["source"])
        if is_explicitly_blocked_title(title, channel_name=row["display_name"], attach_only=attach_only):
            uploads.append({**dict(row), "title": title, "reason": "title"})
            continue
        if contains_ai_music_marker(title, tags=tags):
            uploads.append({**dict(row), "title": title, "reason": "metadata"})
            continue
        if row["is_shared"]:
            genre = row["genre"]
            if genre not in excluded_indexes:
                excluded_indexes[genre] = catalog._excluded_artist_index(genre)
            excluded_index = excluded_indexes[genre]
            if excluded_index and excluded_index.match_performer(title) is not None:
                uploads.append({**dict(row), "title": title, "reason": "title"})
    return uploads


def _excluded_song_uploads(conn):
    """
    Uploads of songs that hold an upload from `<genre>_exclude_songs.yaml`, and
    the songs kept whole. A song leaves only when the list names every upload it
    holds. An unlisted upload keeps its whole song linked, so charts still
    exclude it, and is printed for vetting.
    """
    uploads, kept = [], set()
    for (genre,) in conn.execute("SELECT DISTINCT genre FROM channels").fetchall():
        listed = discovery.excluded_song_ids(genre)
        songs = catalog._songs_with_uploads(conn, listed)
        placeholders = ",".join("?" for _ in listed)
        rows = conn.execute(f"""
            SELECT v.video_id, v.channel_id, v.song_id, v.title
            FROM videos v JOIN channels c ON c.channel_id = v.channel_id
            WHERE c.genre = ? AND (v.video_id IN ({placeholders})
                OR v.song_id IN ({",".join("?" for _ in songs)}))
            ORDER BY v.song_id, v.video_id
        """, [genre, *listed, *songs]).fetchall() if listed else []
        for song_id, members in groupby(rows, key=lambda row: row["song_id"]):
            members = list(members)
            unlisted = [m["video_id"] for m in members if m["video_id"] not in listed]
            if unlisted:
                kept.add(song_id)
                print(f"  Keep excluded song {song_id}. Vet and list {', '.join(unlisted)} first.")
            else:
                uploads.extend({**dict(m), "title": normalize_text(m["title"]), "reason": "metadata"} for m in members)
    return uploads, kept


def _attach_only_songs(conn):
    """Uploads of songs whose anchor and every upload are on attach-only channels."""
    rows = conn.execute("""
        SELECT v.video_id, v.channel_id, v.song_id, v.title, s.channel_id AS anchor,
               anchor.genre, anchor.source AS anchor_source, host.source AS host_source
        FROM songs s
        JOIN channels anchor ON anchor.channel_id = s.channel_id
        JOIN videos v ON v.song_id = s.song_id
        LEFT JOIN channels host ON host.channel_id = v.channel_id
        ORDER BY s.song_id, v.video_id
    """)
    is_attach_only = _attach_only_rule(conn)
    uploads = []
    for _, members in groupby(rows, key=lambda row: row["song_id"]):
        members = list(members)
        first = members[0]
        if is_attach_only(first["genre"], first["anchor"], first["anchor_source"]) and all(
            is_attach_only(first["genre"], m["channel_id"], m["host_source"]) for m in members
        ):
            uploads.extend(
                {**dict(m), "title": normalize_text(m["title"]), "reason": "grouping"} for m in members
            )
    return uploads


def _excise_blocked_grouped(conn, uploads, checked_at):
    if not uploads:
        return
    db.reject_ungrouped_videos(conn, uploads, checked_at)
    # Listed ungrouped uploads have no song to delete or retitle.
    touched = sorted({row["song_id"] for row in uploads if row["song_id"] is not None})
    for song_id in touched:
        shortest = conn.execute(
            "SELECT title FROM videos WHERE song_id = ? ORDER BY LENGTH(title) ASC, video_id ASC LIMIT 1",
            (song_id,),
        ).fetchone()
        if shortest is None:
            conn.execute("DELETE FROM songs WHERE song_id = ?", (song_id,))
        else:
            conn.execute(
                "UPDATE songs SET canonical_title = ? WHERE song_id = ?",
                (normalize_text(shortest["title"]), song_id),
            )


def _purge_excluded_channels(conn):
    genres = [row[0] for row in conn.execute("SELECT DISTINCT genre FROM channels")]
    return sum(discovery._purge_excluded(conn, genre) for genre in genres)


def _anchor_updates(conn):
    rows = conn.execute("""
        SELECT songs.song_id, songs.channel_id, anchor.genre, anchor.is_shared,
               anchor.source AS anchor_source, video.video_id,
               video.channel_id AS video_channel_id, video.title,
               host.source AS video_channel_source
        FROM songs
        JOIN channels anchor ON anchor.channel_id = songs.channel_id
        JOIN videos video ON video.song_id = songs.song_id
        LEFT JOIN channels host ON host.channel_id = video.channel_id
        WHERE anchor.is_shared = 1
           OR anchor.source = 'manual_video'
           OR NOT EXISTS (
               SELECT 1 FROM videos hosted
               WHERE hosted.song_id = songs.song_id AND hosted.channel_id = songs.channel_id
           )
        ORDER BY songs.song_id
    """)
    patterns, channels_by_genre = catalog._confirmed_artists(conn)
    is_attach_only = _attach_only_rule(conn)
    indexes = {}
    targets_by_genre = {}
    updates = []
    for song_id, videos in groupby(rows, key=lambda row: row["song_id"]):
        videos = list(videos)
        genre = videos[0]["genre"]
        current = videos[0]["channel_id"]
        is_shared_anchor = bool(videos[0]["is_shared"])
        is_manual_video_anchor = videos[0]["anchor_source"] == "manual_video"
        if genre not in targets_by_genre:
            targets_by_genre[genre] = catalog._manual_video_targets(
                conn, genre, channels_by_genre.get(genre, {}),
            )
        targets = targets_by_genre[genre]
        target_votes = Counter(
            tuple(targets[video["video_id"]]) for video in videos if video["video_id"] in targets
        )
        if target_votes:
            homes = min(target_votes, key=lambda h: (-target_votes[h], h[0]))
            anchor = current if current in homes else homes[0]
        else:
            if genre not in indexes:
                indexes[genre] = song_grouping.build_artist_index(patterns.get(genre, ()))
            index = indexes[genre]
            # Attach-only uploads join existing songs and never decide whose song it is.
            votes = Counter(
                index.match_performer(normalize_text(video["title"]))
                for video in videos
                if not is_attach_only(genre, video["video_channel_id"], video["video_channel_source"])
            )
            votes.pop(None, None)
            if votes:
                artist = min(votes, key=lambda name: (-votes[name], -len(name), name))
                homes = channels_by_genre[genre][artist]
                anchor = current if current in homes else homes[0]
            else:
                host = conn.execute(
                    f"SELECT ({discovery._BEST_SONG_HOST}) FROM songs WHERE song_id = ?",
                    (song_id,),
                ).fetchone()[0]
                host_row = conn.execute(
                    "SELECT is_shared, source FROM channels WHERE channel_id = ?", (host,),
                ).fetchone()
                if host_row and is_attach_only(genre, host, host_row["source"]):
                    anchor = current
                elif is_shared_anchor:
                    anchor = host if host_row and not host_row["is_shared"] else current
                elif is_manual_video_anchor:
                    if any(video["video_channel_id"] == current for video in videos):
                        if (
                            host_row
                            and not host_row["is_shared"]
                            and host_row["source"] in ("wikidata", "manual")
                        ):
                            anchor = host
                        else:
                            anchor = current
                    else:
                        anchor = host
                else:
                    anchor = host
        if anchor != current:
            updates.append((anchor, song_id))
    return updates


def _preview_cleanup(conn):
    # Preview all cleanup steps inside a savepoint so the committed DB stays intact for backup.
    conn.execute("SAVEPOINT channel_cleanup")
    changed_flags = discovery.apply_manual_shared_flags(conn)
    removed_channels = _purge_excluded_channels(conn)
    excluded_songs, kept_songs = _excluded_song_uploads(conn)
    excluded_ids = {row["video_id"] for row in excluded_songs}
    blocked_grouped = excluded_songs + [
        row for row in _blocked_grouped_uploads(conn)
        if row["song_id"] not in kept_songs and row["video_id"] not in excluded_ids
    ]
    _excise_blocked_grouped(conn, blocked_grouped, "preview")
    attach_only_songs = _attach_only_songs(conn)
    _excise_blocked_grouped(conn, attach_only_songs, "preview")
    anchors = _anchor_updates(conn)
    video_titles = _title_updates(conn, "videos", "video_id", "title")
    song_titles = _title_updates(conn, "songs", "song_id", "canonical_title")
    overlaps = conn.execute("""
        SELECT r.video_id FROM rejected_videos r
        JOIN videos v ON v.video_id = r.video_id
        WHERE v.song_id IS NOT NULL
    """).fetchall()
    legacy = _legacy_uploads(conn)
    conn.execute("ROLLBACK TO channel_cleanup")
    conn.execute("RELEASE channel_cleanup")
    return (
        changed_flags, removed_channels, blocked_grouped, attach_only_songs, anchors,
        video_titles, song_titles, overlaps, legacy,
    )


def clean_db(assume_yes: bool = False) -> bool:
    path = db.LOCAL_WORKING_DB_PATH
    if not path.is_file():
        print("  The local registry does not exist. Run pull first.")
        return False

    uri = path.resolve().as_uri()
    with closing(sqlite3.connect(f"{uri}?mode=rw", uri=True)) as conn, conn:
        conn.row_factory = sqlite3.Row
        db._apply_schema(conn)
        conn.execute("BEGIN IMMEDIATE")
        (
            changed_flags, removed_channels, blocked_grouped, attach_only_songs, anchors,
            video_titles, song_titles, overlaps, legacy,
        ) = _preview_cleanup(conn)

        if changed_flags:
            print(f"  Update {changed_flags} shared channel flag(s).")
        if removed_channels:
            print(f"  Remove {removed_channels} excluded channel(s).")
        if blocked_grouped:
            print(f"  Remove {len(blocked_grouped)} blocked grouped upload(s).")
        if attach_only_songs:
            removed_songs = len({row["song_id"] for row in attach_only_songs})
            print(f"  Remove {removed_songs} song(s) that only attach-only channels upload.")
        print(f"  Normalize titles for {len(video_titles)} video(s) and {len(song_titles)} song(s).")
        print(f"  Remove {len(overlaps)} rejected record(s) for grouped videos.")
        print(f"  Move {len(legacy)} legacy upload(s) to rejected videos.")
        print(f"  Re-anchor {len(anchors)} song(s) to the channel of their artist.")
        for row in legacy[:10]:
            print(f"    {row['title']}")
        if not (changed_flags or removed_channels or blocked_grouped or attach_only_songs or video_titles or song_titles or overlaps or legacy or anchors):
            conn.rollback()
            return False
        if not assume_yes and input("Apply these changes? [y/N] ").strip().lower() not in {"y", "yes"}:
            conn.rollback()
            return False

        # Release the preview transaction so the backup reads committed data without holding a journal.
        conn.rollback()
        now = datetime.now()
        backup = path.with_name(f"registry.{now:%Y%m%d-%H%M%S-%f}.pre-clean-db.db")
        with closing(sqlite3.connect(backup)) as destination:
            conn.backup(destination)
        print(f"  Backup saved to {backup}")

        conn.execute("BEGIN IMMEDIATE")
        discovery.apply_manual_shared_flags(conn)
        _purge_excluded_channels(conn)
        _excise_blocked_grouped(conn, blocked_grouped, now.isoformat())
        _excise_blocked_grouped(conn, attach_only_songs, now.isoformat())
        conn.executemany("UPDATE songs SET channel_id = ? WHERE song_id = ?", anchors)
        conn.executemany("UPDATE videos SET title = ? WHERE video_id = ?", video_titles)
        conn.executemany("UPDATE songs SET canonical_title = ? WHERE song_id = ?", song_titles)
        conn.executemany("DELETE FROM rejected_videos WHERE video_id = ?", overlaps)
        db.reject_ungrouped_videos(conn, legacy, now.isoformat())
        return True
