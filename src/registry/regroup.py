"""
Group videos whose song_id is NULL using their existing catalog metadata.

Catalog sync skips uploads already recorded in the registry. Regroup uses
those records directly and makes no YouTube requests. The free tiers match
existing titles and cluster new ones. By default, unmatched uploads form
provisional songs for the configured CLI agent to review. With --ai,
Gemini classifies the unmatched uploads and records any rejected uploads.

Artist channels run first so shared channels can match their grouped
songs later in the same run. Only channels with ungrouped uploads are
selected, so an interrupted run can resume from the local registry.
"""

from datetime import datetime

from registry import catalog, db, discovery, grouping_audit, song_grouping
from registry.catalog import (
    _confirmed_artists, _existing_videos, _grouping_context, _manual_video_grouping_context,
)


def _channels_with_ungrouped_videos(conn, genre: str | None):
    query = """
        SELECT DISTINCT c.channel_id, c.genre, c.display_name, c.is_shared, c.source
        FROM channels c
        JOIN videos v ON v.channel_id = c.channel_id
        WHERE v.song_id IS NULL
    """
    params: list = []
    if genre is not None:
        query += " AND c.genre = ?"
        params.append(genre)
    # Populate confirmed artist and shared catalogues before manual_video pins.
    query += " ORDER BY (c.source = 'manual_video'), c.is_shared, c.channel_id"
    return conn.execute(query, params).fetchall()


def _song_count(conn, genre: str | None) -> int:
    if genre is None:
        return conn.execute("SELECT COUNT(*) AS c FROM songs").fetchone()["c"]
    return conn.execute(
        "SELECT COUNT(*) AS c FROM songs s "
        "JOIN channels c ON c.channel_id = s.channel_id WHERE c.genre = ?",
        (genre,),
    ).fetchone()["c"]


def regroup_all(genre: str | None = None, use_ai: bool = False) -> bool:
    """Group ungrouped uploads and return whether the local working copy changed."""
    grouped = rejected = unassigned = changed_flags = 0
    conn = db.get_connection()
    try:
        changed_flags = discovery.apply_manual_shared_flags(conn, [genre] if genre is not None else None)
        conn.commit()
        rows = _channels_with_ungrouped_videos(conn, genre)
        total = len(rows)
        mode = "Gemini enabled" if use_ai else "free tiers only"
        print(f"  [regroup] {total} channel(s) with ungrouped video(s) ({mode})")

        artist_patterns, channels_by_genre = _confirmed_artists(conn)
        artist_index_by_genre = {
            g: song_grouping.build_artist_index(patterns) for g, patterns in artist_patterns.items()
        }
        no_artist_index = song_grouping.build_artist_index([])

        songs_before = _song_count(conn, genre)
        pinned_entries_by_genre: dict[str, list[dict]] = {}
        deferred_audio_by_genre: dict[str, set[str]] = {}
        for i, row in enumerate(rows, start=1):
            channel_id = row["channel_id"]
            row_genre = row["genre"]
            progress = f"[regroup {i}/{total}]"

            if row_genre not in pinned_entries_by_genre:
                pinned_entries = discovery.manual_videos(row_genre)
                pinned_entries_by_genre[row_genre] = pinned_entries
                audio_parents = {
                    audio_id: entry["video_id"]
                    for entry in pinned_entries
                    if (audio_id := discovery.manual_video_audio_id(entry))
                }
                if audio_parents:
                    parent_ids = list(dict.fromkeys(audio_parents.values()))
                    ph = ",".join("?" for _ in parent_ids)
                    present_parents = {
                        r["video_id"]
                        for r in conn.execute(
                            f"SELECT video_id FROM videos WHERE video_id IN ({ph})", parent_ids,
                        )
                    }
                    deferred_audio_by_genre[row_genre] = {
                        audio_id
                        for audio_id, parent_id in audio_parents.items()
                        if parent_id in present_parents
                    }
                else:
                    deferred_audio_by_genre[row_genre] = set()

            new_rows = conn.execute(
                "SELECT video_id, channel_id, title, url, published_at, discovered_at, tags, video_kind "
                "FROM videos WHERE channel_id = ? AND song_id IS NULL",
                (channel_id,),
            ).fetchall()
            deferred_audio = deferred_audio_by_genre[row_genre]
            new_video_dicts = [dict(r) for r in new_rows if r["video_id"] not in deferred_audio]
            if not new_video_dicts:
                continue
            artist_channels = channels_by_genre.get(row_genre, {})
            video_anchors = None
            extra_candidates = None
            if row["source"] == "manual_video":
                shared_index = artist_index_by_genre.get(row_genre, no_artist_index)
                existing, related_count, video_anchors, extra_candidates = _manual_video_grouping_context(
                    conn, row_genre, channel_id, new_video_dicts,
                    shared_index, artist_channels, _existing_videos(conn, channel_id),
                )
                batches = [(new_video_dicts, existing)]
                primary = channel_id
            else:
                shared_index = (
                    artist_index_by_genre.get(row_genre, no_artist_index)
                    if row["is_shared"] else no_artist_index
                )
                batches, related_count, primary = _grouping_context(
                    conn, row, new_video_dicts, artist_index_by_genre.get(row_genre, no_artist_index),
                    artist_channels,
                    _existing_videos(conn, channel_id),
                )
            extra = f" (cross-checking {related_count} artist channel(s))" if related_count else ""
            print(f"  {progress} {channel_id}: grouping {len(new_video_dicts)} video(s)...{extra}")
            attach_only_channel = (
                channel_id in discovery.attach_only_channel_ids(row_genre)
                or discovery.is_performance_source_channel(row["source"])
            )
            ai_rejected: set[str] = set()
            song_map: dict[str, int] = {}
            for batch, existing in batches:
                song_map.update(song_grouping.group_channel_videos(
                    conn, channel_id, existing, batch,
                    artist_patterns=shared_index, artist_home_channels=artist_channels,
                    use_ai=use_ai, rejected_out=ai_rejected, primary_channel_id=primary,
                    video_anchor_channels=video_anchors, extra_candidate_channels=extra_candidates,
                    attach_only=attach_only_channel,
                ))
            if song_map:
                conn.executemany(
                    "UPDATE videos SET song_id = :song_id WHERE video_id = :video_id",
                    [{"video_id": vid, "song_id": sid} for vid, sid in song_map.items()],
                )
            if ai_rejected:
                rejected_rows = [v for v in new_video_dicts if v["video_id"] in ai_rejected]
                db.reject_ungrouped_videos(conn, rejected_rows, datetime.now().isoformat(), reason="grouping")
            conn.commit()
            grouped += len(song_map)
            rejected += len(ai_rejected)
            unassigned += len(new_video_dicts) - len(song_map) - len(ai_rejected)

        for entries in pinned_entries_by_genre.values():
            _, to_link = catalog._pending_manual_video_audios(conn, entries)
            if to_link:
                linked = catalog._persist_manual_video_audios(conn, to_link, [])
                conn.commit()
                grouped += linked

        new_songs = _song_count(conn, genre) - songs_before
        print(f"  [regroup] {grouped} grouped ({new_songs} new songs), "
              f"{rejected} rejected, {unassigned} left unassigned.")
    finally:
        conn.close()

    if not use_ai:
        if new_songs:
            grouping_audit.run_regroup_handoff(genre=genre, new_song_count=new_songs)
        else:
            print("  [regroup] Nothing new for the CLI agent to review.")

    return bool(changed_flags or grouped or rejected)
