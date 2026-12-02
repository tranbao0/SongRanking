"""
Merges already-grouped `songs` rows that split a single underlying song
across separate rows purely because of an arrangement or language tag
(remix, acoustic, instrumental, vocal, karaoke, a cappella, sped-up,
slowed, or language version).

Normal `sync` and `regroup` do not pick these up on their own: grouping is
additive (see song_grouping's module docstring) and never revisits a video
that already has a song_id, so already-grouped videos that normalize to
the same key stay split unless explicitly reconsidered.

Follows docs/manual-grouping-prompt.md's "How to apply a merge" convention:
the lowest song_id survives, canonical_title resets to the shortest title
among the group's videos, and any songs row left with no videos is deleted.

Matches version pairs whose titles normalize to the same key - mainly
bracket-tagged cases ("(Acoustic Ver.)", "(Remix)", "(Japanese Ver.)",
"(Sped Up Ver.)", ...). Non-bracket-shaped exceptions (such as a
producer-collab title like "WORK Pt.2 - ATEEZ X Don Diablo") are left for
an AI-assisted or manual pass.
"""

import shutil
from datetime import datetime
from pathlib import Path

from registry import db, discovery, song_grouping
from registry.catalog import _confirmed_artists


def _write_backup() -> Path:
    """Copy the local working copy as-is, before this run's own changes."""
    backup = db.LOCAL_WORKING_DB_PATH.parent / f"registry.{datetime.now().strftime('%Y%m%d-%H%M%S')}.pre-merge-versions.db"
    shutil.copy2(db.LOCAL_WORKING_DB_PATH, backup)
    return backup


def _artist_scope(conn):
    artist_patterns, channels_by_genre = _confirmed_artists(conn)
    index_by_genre = {
        genre: song_grouping.build_artist_index(patterns)
        for genre, patterns in artist_patterns.items()
    }
    primary_by_channel: dict[str, str] = {}
    for artists in channels_by_genre.values():
        for homes in artists.values():
            primary = homes[0]
            for channel_id in homes:
                primary_by_channel.setdefault(channel_id, primary)
    return index_by_genre, channels_by_genre, primary_by_channel


def find_clusters(conn, genre: str | None = None) -> list[list[int]]:
    """
    Group existing songs across an artist's channels by song_grouping's match
    key across canonical and member video titles. Returns clusters of 2+
    song_ids that should become one song.
    """
    index_by_genre, channels_by_genre, primary_by_channel = _artist_scope(conn)
    no_index = song_grouping.build_artist_index([])

    query = (
        "SELECT s.song_id, s.channel_id, s.canonical_title, c.genre, c.is_shared "
        "FROM songs s JOIN channels c ON c.channel_id = s.channel_id"
    )
    params: list = []
    if genre is not None:
        query += " WHERE c.genre = ?"
        params.append(genre)
    songs = conn.execute(query, params).fetchall()
    if not songs:
        return []

    song_ids = {row["song_id"] for row in songs}
    titles_by_song: dict[int, list[str]] = {row["song_id"]: [row["canonical_title"]] for row in songs}
    for row in conn.execute("SELECT song_id, title FROM videos WHERE song_id IS NOT NULL"):
        if row["song_id"] in song_ids:
            titles_by_song[row["song_id"]].append(row["title"])

    parent: dict[int, int] = {}

    def _find(x: int) -> int:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    first_seen: dict[tuple, int] = {}
    for row in songs:
        sid = row["song_id"]
        titles = titles_by_song[sid]
        song_genre = row["genre"]
        index = index_by_genre.get(song_genre, no_index)
        if row["is_shared"]:
            homes_by_artist = channels_by_genre.get(song_genre, {})
            matched_homes = None
            for title in titles:
                artist = index.match_performer(title)
                if artist and artist in homes_by_artist:
                    matched_homes = homes_by_artist[artist]
                    break
            if matched_homes:
                bucket = matched_homes[0]
                key_index = no_index
            else:
                bucket = row["channel_id"]
                key_index = index
        else:
            bucket = primary_by_channel.get(row["channel_id"], row["channel_id"])
            key_index = no_index

        for title in titles:
            key = song_grouping._match_key(title, key_index)
            if key is None:
                continue
            scoped_key = (bucket, key)
            existing = first_seen.get(scoped_key)
            if existing is not None:
                _union(existing, sid)
            else:
                first_seen[scoped_key] = sid

    grouped: dict[int, list[int]] = {}
    for row in songs:
        sid = row["song_id"]
        grouped.setdefault(_find(sid), []).append(sid)

    return [sorted(ids) for ids in grouped.values() if len(ids) > 1]


def summarise(conn, clusters: list[list[int]], genre: str | None = None) -> dict:
    """What a merge would affect, without changing anything."""
    if genre is None:
        songs_before = conn.execute("SELECT COUNT(*) FROM songs").fetchone()[0]
    else:
        songs_before = conn.execute(
            "SELECT COUNT(*) FROM songs s JOIN channels c ON c.channel_id = s.channel_id "
            "WHERE c.genre = ?",
            (genre,),
        ).fetchone()[0]
    removed = sum(len(ids) - 1 for ids in clusters)
    videos_touched = 0
    for ids in clusters:
        placeholders = ",".join("?" * len(ids))
        videos_touched += conn.execute(
            f"SELECT COUNT(*) FROM videos WHERE song_id IN ({placeholders})", ids
        ).fetchone()[0]

    return {
        "songs_before": songs_before,
        "clusters": len(clusters),
        "songs_after": songs_before - removed,
        "videos_touched": videos_touched,
    }


def describe(summary: dict) -> str:
    """The summary shown before anything is written."""
    lines = [
        "",
        "=" * 68,
        "  MERGE-VERSIONS - about to merge remix/acoustic/language/etc. version pairs",
        "=" * 68,
        f"  songs before           : {summary['songs_before']}",
        f"  clusters to merge      : {summary['clusters']}",
        f"  songs after            : {summary['songs_after']}",
        f"  videos reassigned      : {summary['videos_touched']}",
        "",
        "  Each cluster is a set of songs for the same artist (across its channels",
        "  and any shared-channel uploads) whose titles normalize to the same key",
        "  because arrangement, version, and language tags are ignored (see",
        "  song_grouping.py's module docstring).",
        "  Survivor = lowest song_id; canonical_title resets to the shortest title",
        "  among the group's videos, per docs/manual-grouping-prompt.md's merge",
        "  convention. A timestamped backup is written before any change.",
        "=" * 68,
    ]
    return "\n".join(lines)


def merge_versions(genre: str | None = None, assume_yes: bool = False) -> bool:
    """
    Merge every cluster find_clusters finds and return whether the local
    working copy changed.
    """
    conn = db.get_connection()
    try:
        genres = [genre] if genre is not None else None
        conn.execute("SAVEPOINT preview_shared_flags")
        changed_flags = discovery.apply_manual_shared_flags(conn, genres)
        clusters = find_clusters(conn, genre=genre)
        conn.execute("ROLLBACK TO preview_shared_flags")
        conn.execute("RELEASE preview_shared_flags")

        if not clusters:
            print("  [merge_versions] Nothing to merge - no version pairs found.")
            if not changed_flags:
                return False
        else:
            print(describe(summarise(conn, clusters, genre=genre)))
        if changed_flags:
            print(f"  [merge_versions] Update {changed_flags} shared channel flag(s).")
        if not assume_yes:
            # A typed word rather than y/N, same as decouple.py - this
            # merges view counts across chart entries, not something to
            # confirm out of habit.
            answer = input("  Type 'merge' to confirm, anything else to cancel: ").strip()
            if answer != "merge":
                print("  [merge_versions] Cancelled - nothing was changed.")
                return False

        backup = _write_backup()
        print(f"  [merge_versions] Backup written to {backup.name}")

        discovery.apply_manual_shared_flags(conn, genres)
        removed = 0
        for song_ids in clusters:
            survivor = min(song_ids)
            others = [sid for sid in song_ids if sid != survivor]
            placeholders = ",".join("?" * len(others))
            all_placeholders = ",".join("?" * len(song_ids))

            non_shared = conn.execute(
                f"SELECT s.channel_id FROM songs s JOIN channels c ON c.channel_id = s.channel_id "
                f"WHERE s.song_id IN ({all_placeholders}) AND c.is_shared = 0 "
                f"ORDER BY s.song_id ASC LIMIT 1",
                song_ids,
            ).fetchone()
            if non_shared:
                conn.execute(
                    "UPDATE songs SET channel_id = ? WHERE song_id = ? AND channel_id IN "
                    "(SELECT channel_id FROM channels WHERE is_shared = 1)",
                    (non_shared["channel_id"], survivor),
                )

            conn.execute(
                f"UPDATE videos SET song_id = ? WHERE song_id IN ({placeholders})",
                [survivor, *others],
            )
            shortest = conn.execute(
                "SELECT title FROM videos WHERE song_id = ? ORDER BY LENGTH(title) ASC, video_id ASC LIMIT 1",
                (survivor,),
            ).fetchone()
            if shortest:
                conn.execute(
                    "UPDATE songs SET canonical_title = ? WHERE song_id = ?",
                    (shortest["title"], survivor),
                )
            conn.execute(f"DELETE FROM songs WHERE song_id IN ({placeholders})", others)
            removed += len(others)
        conn.commit()

        print(f"  [merge_versions] {len(clusters)} cluster(s) merged, {removed} song row(s) removed.")
        print("  [merge_versions] Videos are intact - only song_id reassignment and canonical_title changed.")
        return True
    finally:
        conn.close()
