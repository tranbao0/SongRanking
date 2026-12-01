"""Clean the local registry and keep a copy of its previous state."""

import sqlite3
import unicodedata
from collections import Counter
from contextlib import closing
from datetime import datetime
from itertools import groupby

from registry import catalog, db, discovery, song_grouping
from shared.mv_filter import is_blocked_title


def _title_updates(conn, table, key, title_column):
    updates = []
    for row in conn.execute(f"SELECT {key}, {title_column} FROM {table}"):
        title = unicodedata.normalize("NFC", row[title_column])
        if title != row[title_column]:
            updates.append((title, row[key]))
    return updates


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
        SELECT v.video_id, v.channel_id, v.title,
               EXISTS(SELECT 1 FROM view_snapshots s WHERE s.video_id = v.video_id) AS has_snapshots
        FROM videos v
        WHERE v.song_id IS NULL
        ORDER BY v.video_id
    """)
    uploads = []
    for row in rows:
        title = unicodedata.normalize("NFC", row["title"])
        if row["has_snapshots"] or is_blocked_title(title):
            uploads.append({**dict(row), "title": title})
    return uploads


def _anchor_updates(conn):
    rows = conn.execute("""
        SELECT songs.song_id, songs.channel_id, anchor.genre, video.title
        FROM songs
        JOIN channels anchor ON anchor.channel_id = songs.channel_id
        JOIN videos video ON video.song_id = songs.song_id
        WHERE anchor.is_shared = 0 AND NOT EXISTS (
            SELECT 1 FROM videos hosted
            WHERE hosted.song_id = songs.song_id AND hosted.channel_id = songs.channel_id
        )
        ORDER BY songs.song_id
    """)
    patterns, channels_by_genre = catalog._confirmed_artists(conn)
    indexes = {}
    updates = []
    for song_id, videos in groupby(rows, key=lambda row: row["song_id"]):
        videos = list(videos)
        genre = videos[0]["genre"]
        current = videos[0]["channel_id"]
        if genre not in indexes:
            indexes[genre] = song_grouping.build_artist_index(patterns.get(genre, ()))
        index = indexes[genre]
        votes = Counter(index.match(unicodedata.normalize("NFC", video["title"])) for video in videos)
        votes.pop(None, None)
        if votes:
            artist = min(votes, key=lambda name: (-votes[name], -len(name), name))
            homes = channels_by_genre[genre][artist]
            anchor = current if current in homes else homes[0]
        else:
            anchor = conn.execute(
                f"SELECT ({discovery._BEST_SONG_HOST}) FROM songs WHERE song_id = ?",
                (song_id,),
            ).fetchone()[0]
        if anchor != current:
            updates.append((anchor, song_id))
    return updates


def _preview_channel_cleanup(conn):
    # Preview anchors with refreshed flags and keep the committed registry available for backup.
    conn.execute("SAVEPOINT channel_cleanup")
    changed_flags = discovery.apply_manual_shared_flags(conn)
    if all(row[1] != "is_shared" for row in conn.execute("PRAGMA table_info(channels)")):
        conn.execute(db._ADD_SHARED_FLAG)
    anchors = _anchor_updates(conn)
    conn.execute("ROLLBACK TO channel_cleanup")
    conn.execute("RELEASE channel_cleanup")
    return changed_flags, anchors


def clean_db(assume_yes: bool = False) -> bool:
    path = db.LOCAL_WORKING_DB_PATH
    if not path.is_file():
        print("  The local registry does not exist. Run pull first.")
        return False

    uri = path.resolve().as_uri()
    with closing(sqlite3.connect(f"{uri}?mode=rw", uri=True)) as conn, conn:
        conn.row_factory = sqlite3.Row
        conn.execute("BEGIN IMMEDIATE")
        changed_flags, anchors = _preview_channel_cleanup(conn)
        video_titles = _title_updates(conn, "videos", "video_id", "title")
        song_titles = _title_updates(conn, "songs", "song_id", "canonical_title")
        overlaps = conn.execute("""
            SELECT r.video_id FROM rejected_videos r
            JOIN videos v ON v.video_id = r.video_id
            WHERE v.song_id IS NOT NULL
        """).fetchall()
        legacy = _legacy_uploads(conn)

        if changed_flags:
            print(f"  Update {changed_flags} shared channel flag(s).")
        print(f"  Normalize titles for {len(video_titles)} video(s) and {len(song_titles)} song(s).")
        print(f"  Remove {len(overlaps)} rejected record(s) for grouped videos.")
        print(f"  Move {len(legacy)} legacy upload(s) to rejected videos.")
        print(f"  Re-anchor {len(anchors)} song(s) to the channel of their artist.")
        for row in legacy[:10]:
            print(f"    {row['title']}")
        if not (changed_flags or video_titles or song_titles or overlaps or legacy or anchors):
            return False
        if not assume_yes and input("Apply these changes? [y/N] ").strip().lower() not in {"y", "yes"}:
            return False

        now = datetime.now()
        backup = path.with_name(f"registry.{now:%Y%m%d-%H%M%S-%f}.pre-clean-db.db")
        # A separate reader can back up the committed data while the write lock holds.
        with closing(sqlite3.connect(f"{uri}?mode=ro", uri=True)) as source:
            with closing(sqlite3.connect(backup)) as destination:
                source.backup(destination)
        print(f"  Backup saved to {backup}")

        discovery.apply_manual_shared_flags(conn)
        conn.executemany("UPDATE videos SET title = ? WHERE video_id = ?", video_titles)
        conn.executemany("UPDATE songs SET canonical_title = ? WHERE song_id = ?", song_titles)
        conn.executemany("UPDATE songs SET channel_id = ? WHERE song_id = ?", anchors)
        conn.executemany("DELETE FROM rejected_videos WHERE video_id = ?", overlaps)
        db.reject_ungrouped_videos(conn, legacy, now.isoformat())
        return True
