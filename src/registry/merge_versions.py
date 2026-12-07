"""
Merges already-grouped `songs` rows that split a single underlying song
across separate rows purely because of an arrangement or language tag
(remix, acoustic, instrumental, vocal, karaoke, a cappella, sped-up,
slowed, or language version), and a member's solo song split between the
group's channel and the member's own channel.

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

A song on one artist channel whose titles credit another tracked artist as
performer counts as that artist's song (see catalog._credited_artist), and
that artist's Art Track on its own channel can bridge the two.
"""

from collections import Counter
import shutil
from datetime import datetime
from pathlib import Path

from registry import db, discovery, song_grouping
from registry.catalog import _confirmed_artists, _credited_artist, _manual_video_targets
from shared.text_norm import normalize_text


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
    artist_names_by_primary: dict[str, set[str]] = {}
    for genre, artists in channels_by_genre.items():
        match_terms = getattr(artist_patterns.get(genre), "match_terms", {})
        for artist_name, homes in artists.items():
            primary = homes[0]
            for channel_id in homes:
                primary_by_channel.setdefault(channel_id, primary)
            names = artist_names_by_primary.setdefault(primary, set())
            names.add(artist_name)
            for term in match_terms.get(artist_name) or ():
                if term:
                    names.add(term)
    return index_by_genre, channels_by_genre, primary_by_channel, artist_names_by_primary


def find_clusters(conn, genre: str | None = None) -> list[list[int]]:
    """
    Group existing songs across an artist's channels by song_grouping's match
    key across canonical and member video titles. Returns clusters of 2+
    song_ids that should become one song.
    """
    index_by_genre, channels_by_genre, primary_by_channel, artist_names_by_primary = _artist_scope(conn)
    no_index = song_grouping.build_artist_index([])

    query = (
        "SELECT s.song_id, s.channel_id, s.canonical_title, c.display_name, c.genre, c.is_shared, c.source "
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
    manual_video_channels = {
        row["channel_id"]
        for row in conn.execute("SELECT channel_id FROM channels WHERE source = 'manual_video'")
    }
    titles_by_song: dict[int, list[str]] = {row["song_id"]: [row["canonical_title"]] for row in songs}
    video_titles_by_song: dict[int, list[str]] = {row["song_id"]: [] for row in songs}
    video_ids_by_song: dict[int, list[str]] = {row["song_id"]: [] for row in songs}
    manual_video_titles_by_song: dict[int, list[str]] = {row["song_id"]: [] for row in songs}
    art_tracks_by_song: dict[int, list[dict]] = {}
    for row in conn.execute(
        "SELECT song_id, video_id, channel_id, title, video_kind FROM videos WHERE song_id IS NOT NULL"
    ):
        if row["song_id"] in song_ids:
            titles_by_song[row["song_id"]].append(row["title"])
            video_titles_by_song[row["song_id"]].append(row["title"])
            video_ids_by_song[row["song_id"]].append(row["video_id"])
            if row["channel_id"] in manual_video_channels:
                manual_video_titles_by_song[row["song_id"]].append(row["title"])
            if row["video_kind"] == "audio":
                art_tracks_by_song.setdefault(row["song_id"], []).append(dict(row))

    parent: dict[int, int] = {}
    root_artist: dict[int, str | None] = {}

    def _find(x: int) -> int:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra == rb:
            return
        aa = root_artist.get(ra)
        ab = root_artist.get(rb)
        if aa is not None and ab is not None and aa != ab:
            return
        if ra < rb:
            parent[rb] = ra
            root_artist[ra] = aa or ab
        else:
            parent[ra] = rb
            root_artist[rb] = aa or ab

    targets_by_genre: dict[str, dict[str, list[str]]] = {}
    first_seen: dict[tuple, int] = {}
    manual_video_title_groups: dict[tuple[str, str], set[int]] = {}
    core_bucket_by_song: dict[int, object] = {}
    display_name_by_song: dict[int, str] = {}
    credited_songs: set[int] = set()

    def _register(scoped_key: tuple, sid: int) -> None:
        existing = first_seen.get(scoped_key)
        if existing is not None:
            _union(existing, sid)
        else:
            first_seen[scoped_key] = sid

    for row in songs:
        sid = row["song_id"]
        titles = titles_by_song[sid]
        song_genre = row["genre"]
        index = index_by_genre.get(song_genre, no_index)
        homes_by_artist = channels_by_genre.get(song_genre, {})
        resolved_artist: str | None = None
        if row["source"] == "manual_video":
            if song_genre not in targets_by_genre:
                targets_by_genre[song_genre] = _manual_video_targets(conn, song_genre, homes_by_artist)
            targets = targets_by_genre[song_genre]
            target_homes = next((targets[vid] for vid in video_ids_by_song[sid] if vid in targets), None)
            if target_homes:
                resolved_artist = primary_by_channel.get(target_homes[0], target_homes[0])
                bucket = resolved_artist
                core_bucket = resolved_artist
                key_index = no_index
            else:
                matched_homes = None
                for title in titles:
                    artist = index.match_performer(title)
                    if artist and artist in homes_by_artist:
                        matched_homes = homes_by_artist[artist]
                        break
                if matched_homes:
                    resolved_artist = primary_by_channel.get(matched_homes[0], matched_homes[0])
                    bucket = resolved_artist
                    core_bucket = resolved_artist
                    key_index = no_index
                else:
                    bucket = ("manual_video", song_genre)
                    core_bucket = ("manual_video", row["channel_id"])
                    key_index = index
        elif row["is_shared"]:
            matched_homes = None
            for title in titles:
                artist = index.match_performer(title)
                if artist and artist in homes_by_artist:
                    matched_homes = homes_by_artist[artist]
                    break
            if matched_homes:
                resolved_artist = primary_by_channel.get(matched_homes[0], matched_homes[0])
                bucket = resolved_artist
                core_bucket = resolved_artist
                key_index = no_index
            else:
                bucket = row["channel_id"]
                core_bucket = None
                key_index = index
        else:
            credited = _credited_artist(
                titles, row["channel_id"], index, homes_by_artist,
                [video["channel_id"] for video in art_tracks_by_song.get(sid, ())],
            )
            if credited is not None:
                credited_songs.add(sid)
            home = homes_by_artist[credited][0] if credited is not None else row["channel_id"]
            resolved_artist = primary_by_channel.get(home, home)
            bucket = resolved_artist
            core_bucket = resolved_artist
            key_index = no_index

        root_artist[sid] = resolved_artist
        core_bucket_by_song[sid] = core_bucket
        if not row["is_shared"]:
            display_name_by_song[sid] = row["display_name"]

        for title in titles:
            key = song_grouping._match_key(title, key_index)
            if key is not None:
                _register((bucket, key), sid)

        manual_titles = titles if row["source"] == "manual_video" else manual_video_titles_by_song[sid]
        for title in manual_titles:
            title_key = song_grouping._match_key(title, no_index)
            if title_key is not None:
                manual_video_title_groups.setdefault((song_genre, title_key), set()).add(sid)

    # Only bridge manual_video title groups when at most one resolved artist is present.
    for _, group_sids in sorted(manual_video_title_groups.items()):
        ordered_sids = sorted(group_sids)
        if len(ordered_sids) < 2:
            continue
        artists = {
            root_artist.get(_find(sid))
            for sid in ordered_sids
            if root_artist.get(_find(sid)) is not None
        }
        if len(artists) > 1:
            continue
        anchor_sid = ordered_sids[0]
        for sid in ordered_sids[1:]:
            _union(anchor_sid, sid)

    # An Art Track on an artist's own channel joins that artist's song on
    # another artist channel (a solo release on the group's channel) when
    # the Art Track matcher finds exactly one such song among all of the
    # artist's songs through a title that names one song, and that song
    # credits no featured artist the Art Track's own song does not.
    songs_by_artist: dict[str, list[int]] = {}
    for row in songs:
        artist = root_artist.get(row["song_id"])
        if artist is not None and not row["is_shared"] and row["source"] != "manual_video":
            songs_by_artist.setdefault(artist, []).append(row["song_id"])
    for artist, artist_sids in sorted(songs_by_artist.items()):
        if not any(sid in credited_songs for sid in artist_sids):
            continue
        artist_names = frozenset(artist_names_by_primary.get(artist, ()))
        for sid in artist_sids:
            if sid in credited_songs or sid not in art_tracks_by_song:
                continue
            own_feats = set()
            for title in video_titles_by_song[sid]:
                _, _, feat, _ = song_grouping.event_song_core(title, artist_names=artist_names)
                if feat:
                    own_feats.add(feat)
            known = []
            feats: dict[int, set[str]] = {}
            for other in artist_sids:
                root = _find(other)
                if root == _find(sid):
                    continue
                for title in video_titles_by_song[other]:
                    core, _, feat, _ = song_grouping.event_song_core(title, artist_names=artist_names)
                    if feat:
                        feats.setdefault(root, set()).add(feat)
                    if core is not None or other not in credited_songs:
                        known.append(({"title": title}, root, False))
            hits = set(
                song_grouping._match_bare_art_tracks(art_tracks_by_song[sid], known, artist_names, feats).values()
            )
            if len(hits) == 1:
                hit = hits.pop()
                if feats.get(hit, set()) <= own_feats and any(
                    other in credited_songs and _find(other) == hit for other in artist_sids
                ):
                    _union(hit, sid)

    # Post-base component pass: bridge event-only performances to a unique studio counterpart
    # (or merge compatible event-only components) sharing the same (bucket, core).
    components: dict[int, list[int]] = {}
    for row in songs:
        sid = row["song_id"]
        components.setdefault(_find(sid), []).append(sid)

    comp_is_event_only: dict[int, bool] = {}
    comp_feats: dict[int, set[str]] = {}
    comp_dash_lhs: dict[int, set[str]] = {}
    core_buckets: dict[tuple, list[int]] = {}

    for root, member_sids in components.items():
        buckets = {
            core_bucket_by_song[sid]
            for sid in member_sids
            if core_bucket_by_song.get(sid) is not None
        }
        artist_names: set[str] = {
            display_name_by_song[sid]
            for sid in member_sids
            if display_name_by_song.get(sid)
        }
        for bucket in buckets:
            if isinstance(bucket, str):
                artist_names.update(artist_names_by_primary.get(bucket, ()))
        all_event = True
        has_core = False
        feats: set[str] = set()
        dash_lhs_set: set[str] = set()
        cores: set[str] = set()
        for sid in member_sids:
            vtitles = video_titles_by_song[sid] or [titles_by_song[sid][0]]
            for title in vtitles:
                core, is_ev, feat, dash_lhs = song_grouping.event_song_core(
                    title, artist_names=artist_names,
                )
                if not is_ev:
                    all_event = False
                if feat:
                    feats.add(feat)
                if dash_lhs:
                    dash_lhs_set.add(dash_lhs)
                if core is not None:
                    has_core = True
                    cores.add(core)
        comp_is_event_only[root] = all_event and has_core
        comp_feats[root] = feats
        comp_dash_lhs[root] = dash_lhs_set
        for bucket in buckets:
            for core in cores:
                core_buckets.setdefault((bucket, core), []).append(root)

    for roots in core_buckets.values():
        if len(roots) < 2:
            continue
        studio_roots = [r for r in roots if not comp_is_event_only[r]]
        event_roots = [r for r in roots if comp_is_event_only[r]]
        if not event_roots:
            continue
        if studio_roots:
            if len(studio_roots) == 1:
                target = studio_roots[0]
                for ev_root in event_roots:
                    if (
                        song_grouping.event_core_compatible(comp_feats[ev_root], comp_feats[target])
                        and song_grouping.event_only_dash_compatible([comp_dash_lhs[ev_root], comp_dash_lhs[target]])
                    ):
                        _union(target, ev_root)
        else:
            if not song_grouping.event_only_dash_compatible([comp_dash_lhs[r] for r in event_roots]):
                continue
            non_empty_feats = [comp_feats[r] for r in event_roots if comp_feats[r]]
            feats_agree = all(
                not non_empty_feats[i].isdisjoint(non_empty_feats[j])
                for i in range(len(non_empty_feats))
                for j in range(i + 1, len(non_empty_feats))
            )
            if feats_agree:
                anchor = event_roots[0]
                for ev_root in event_roots[1:]:
                    _union(anchor, ev_root)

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
        "  Each cluster is a set of songs for the same artist (across its channels,",
        "  shared-channel uploads, and other artist channels that credit it) whose",
        "  titles normalize to the same key because arrangement, version, and",
        "  language tags are ignored (see song_grouping.py's module docstring), or",
        "  whose Art Track matches the artist's song on another artist channel.",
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
        index_by_genre, channels_by_genre, _, _ = _artist_scope(conn)
        targets_by_genre: dict[str, dict[str, list[str]]] = {}
        removed = 0
        for song_ids in clusters:
            survivor = min(song_ids)
            others = [sid for sid in song_ids if sid != survivor]
            placeholders = ",".join("?" * len(others))
            all_placeholders = ",".join("?" * len(song_ids))

            survivor_row = conn.execute(
                "SELECT s.channel_id, c.genre, c.source, c.is_shared "
                "FROM songs s JOIN channels c ON c.channel_id = s.channel_id "
                "WHERE s.song_id = ?",
                (survivor,),
            ).fetchone()
            best = conn.execute(
                f"SELECT s.channel_id, c.source, c.is_shared "
                f"FROM songs s JOIN channels c ON c.channel_id = s.channel_id "
                f"WHERE s.song_id IN ({all_placeholders}) "
                f"ORDER BY CASE "
                f"             WHEN c.is_shared = 0 AND c.source IN ('wikidata', 'manual') THEN 0 "
                f"             WHEN c.source = 'manual_video' THEN 1 "
                f"             ELSE 2 "
                f"         END ASC, "
                f"         s.song_id ASC "
                f"LIMIT 1",
                song_ids,
            ).fetchone()
            if survivor_row and best:
                if not best["is_shared"] and best["source"] in ("wikidata", "manual"):
                    desired_anchor = best["channel_id"]
                else:
                    cluster_genre = survivor_row["genre"]
                    homes_by_artist = channels_by_genre.get(cluster_genre, {})
                    if cluster_genre not in targets_by_genre:
                        targets_by_genre[cluster_genre] = _manual_video_targets(conn, cluster_genre, homes_by_artist)
                    targets = targets_by_genre[cluster_genre]
                    cluster_videos = conn.execute(
                        f"SELECT video_id, title FROM videos WHERE song_id IN ({all_placeholders})",
                        song_ids,
                    ).fetchall()
                    target_votes = Counter(
                        tuple(targets[v["video_id"]]) for v in cluster_videos if v["video_id"] in targets
                    )
                    if target_votes:
                        desired_anchor = min(target_votes, key=lambda h: (-target_votes[h], h[0]))[0]
                    else:
                        index = index_by_genre.get(cluster_genre)
                        votes = Counter(
                            index.match_performer(normalize_text(v["title"]))
                            for v in cluster_videos
                        ) if index else Counter()
                        votes.pop(None, None)
                        matched_votes = {a: c for a, c in votes.items() if a in homes_by_artist}
                        if matched_votes:
                            artist = min(matched_votes, key=lambda name: (-matched_votes[name], -len(name), name))
                            desired_anchor = homes_by_artist[artist][0]
                        else:
                            desired_anchor = best["channel_id"]

                if (
                    (survivor_row["is_shared"] or survivor_row["source"] == "manual_video")
                    and desired_anchor != survivor_row["channel_id"]
                ):
                    conn.execute(
                        "UPDATE songs SET channel_id = ? WHERE song_id = ?",
                        (desired_anchor, survivor),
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
