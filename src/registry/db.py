"""
Local-working-copy-backed registry, synced with a git repo (the
"data repo"): genre-tagged channels, their catalogued videos, song
groupings across duplicate uploads, and daily view-count snapshots. This
is the historical data store that chart computation (charts.py) reads
from - separate from data/songs.csv, which is the render pipeline's
per-chart working file.

The data repo (REGISTRY_DATA_REPO_URL) holds the registry as deterministic
SQL text, not a binary database file - see DATA_REPO_PATH's layout below.
Text diffs and compresses far better than a SQLite file's binary layout
(which re-diffs almost entirely on nearly any change), and lets each daily
push double as real version control (git log/diff/revert over readable
INSERT statements) without committing a binary blob. `channels`, `songs`,
and `videos` stay small (low tens of thousands of rows) and are fully
re-dumped on every push - simple, and cheap enough to redo every time.
`rejected_videos` and `view_snapshots` are the two tables with real
long-term growth (hundreds of thousands of rows and climbing by design),
so those are append-only chunk files (one or more per calendar month,
keyed off each row's own date column and split under a byte cap) - a
routine push only touches the current month's last file, never rewrites
history, which keeps git's history growing
proportional to new content rather than to total size. See
_FULL_DUMP_TABLES/_APPEND_TABLES below.

Registry commands do not read or write the data repo statement by
statement - every command runs against the local working copy
(LOCAL_WORKING_DB_PATH) at local-disk speed. `sync` is the only work
command that pulls and pushes automatically: it calls `pull_to_local()`
at the start to materialize LOCAL_WORKING_DB_PATH from the data repo's
files and `push_from_local()` at the end to re-derive those files,
commit, and push. Only `sync`, `pull`, and `push` reach the data repo;
every other registry command operates on LOCAL_WORKING_DB_PATH only, and
its changes stay local until `python run.py push` calls `push_from_local()`.
Running `pull` or `sync` before pushing rebuilds
LOCAL_WORKING_DB_PATH from the data repo and overwrites unpushed local
changes in the working copy (after saving a pre-pull backup).

The data repo has exactly one writer and is the single source of truth;
everyone else pulls a read-only copy. Both pull and push are always full
operations: `pull_to_local()` always rebuilds the local working copy from
scratch from the data repo, and `push_from_local()` always publishes the
local working copy's complete current state.
"""

import shutil
import sqlite3
import subprocess
import sys
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

from shared import config, shutdown


def __getattr__(name):
    if name == "DATA_REPO_URL":
        return config.registry_data_repo_url()
    raise AttributeError(name)


LOCAL_WORKING_DB_PATH = config.LOCAL_WORKING_DB_PATH

# The data repo's local checkout - its own separate git repository, not
# tracked by this one (see .gitignore). Persists between runs so a pull
# is normally an incremental `git pull`, not a fresh clone.
DATA_REPO_PATH = config.DATA_REPO_PATH

_SCHEMA = """
CREATE TABLE IF NOT EXISTS channels (
    channel_id   TEXT PRIMARY KEY,
    genre        TEXT NOT NULL,
    display_name TEXT NOT NULL,
    source       TEXT NOT NULL,
    source_ref   TEXT,
    added_date               TEXT NOT NULL,
    is_shared                INTEGER NOT NULL DEFAULT 0,
    require_confirmed_artist INTEGER NOT NULL DEFAULT 0,
    open_distributor         INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS songs (
    song_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    channel_id      TEXT NOT NULL REFERENCES channels(channel_id),
    canonical_title TEXT NOT NULL,
    grouped_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS videos (
    video_id      TEXT PRIMARY KEY,
    channel_id    TEXT NOT NULL REFERENCES channels(channel_id),
    title         TEXT NOT NULL,
    url           TEXT NOT NULL,
    published_at  TEXT NOT NULL,
    discovered_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS view_snapshots (
    video_id      TEXT NOT NULL REFERENCES videos(video_id),
    snapshot_date TEXT NOT NULL,
    views         INTEGER NOT NULL,
    PRIMARY KEY (video_id, snapshot_date)
);

-- Sync uses rejected uploads as pagination markers.
CREATE TABLE IF NOT EXISTS rejected_videos (
    video_id      TEXT PRIMARY KEY,
    channel_id    TEXT NOT NULL REFERENCES channels(channel_id),
    title         TEXT NOT NULL,
    checked_at    TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_videos_channel ON videos(channel_id);
CREATE INDEX IF NOT EXISTS idx_rejected_videos_channel ON rejected_videos(channel_id);
"""

_POST_MIGRATION_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_videos_song ON videos(song_id);
CREATE INDEX IF NOT EXISTS idx_snapshots_date ON view_snapshots(snapshot_date);
CREATE INDEX IF NOT EXISTS idx_channels_genre ON channels(genre);
CREATE INDEX IF NOT EXISTS idx_songs_channel ON songs(channel_id);
DROP INDEX IF EXISTS idx_snapshots_video;
"""

_ADD_SHARED_FLAG = "ALTER TABLE channels ADD COLUMN is_shared INTEGER NOT NULL DEFAULT 0"
_ADD_REQUIRE_CONFIRMED_ARTIST_FLAG = (
    "ALTER TABLE channels ADD COLUMN require_confirmed_artist INTEGER NOT NULL DEFAULT 0"
)
_ADD_OPEN_DISTRIBUTOR_FLAG = (
    "ALTER TABLE channels ADD COLUMN open_distributor INTEGER NOT NULL DEFAULT 0"
)
_ADD_ACT_TYPE_COLUMN = "ALTER TABLE channels ADD COLUMN act_type TEXT"

VALID_ACT_TYPES = frozenset({
    "girl_group",
    "boy_group",
    "coed_group",
    "female_solo",
    "male_solo",
})

# Schema migrations for columns added to existing databases. SQLite's
# ALTER TABLE ADD COLUMN has no IF NOT EXISTS form, so each runs
# individually and "duplicate column" errors are ignored.
_MIGRATIONS = [
    "ALTER TABLE videos ADD COLUMN song_id INTEGER REFERENCES songs(song_id)",
    "ALTER TABLE channels ADD COLUMN last_catalog_sync TEXT",
    "ALTER TABLE channels ADD COLUMN last_known_video_count INTEGER",
    # JSON-encoded list of the uploader's creator-supplied tags, empty or
    # NULL when absent. Used only as a supporting hint in the AI grouping
    # prompt, never in a deterministic tier's matching key.
    "ALTER TABLE videos ADD COLUMN tags TEXT",
    _ADD_SHARED_FLAG,
    _ADD_REQUIRE_CONFIRMED_ARTIST_FLAG,
    _ADD_OPEN_DISTRIBUTOR_FLAG,
    "ALTER TABLE channels ADD COLUMN confirmed_artist_digest TEXT",
    _ADD_ACT_TYPE_COLUMN,
    "ALTER TABLE videos ADD COLUMN video_kind TEXT",
    "ALTER TABLE rejected_videos ADD COLUMN reason TEXT",
    # Digest of the filter and grouping rules this channel's rejected
    # uploads were last re-checked against (see catalog.recheck_rejected_videos).
    "ALTER TABLE channels ADD COLUMN rejected_rules_digest TEXT",
    # JSON-encoded list of the artist's native-script names from Wikidata
    # (see wikidata.fetch_native_names), NULL when never fetched.
    "ALTER TABLE channels ADD COLUMN native_names TEXT",
    # 1 once a walk with no date cutoff listed the channel's whole uploads
    # playlist (or YouTube's listing cap) with every detail lookup done.
    # Upload counts and bounded walks never set it.
    "ALTER TABLE channels ADD COLUMN history_complete INTEGER NOT NULL DEFAULT 0",
]

# Small, routinely-mutated tables (channels.last_catalog_sync bumps every
# sync; videos.song_id changes via regroup/decouple) - fully re-dumped to
# a single file on every push. Ordered by primary key so an unchanged row
# produces a byte-identical line, letting git's own line diff carry the
# "what actually changed" signal instead of a custom diff needing to.
_FULL_DUMP_TABLES = ("channels", "songs", "videos")

# Large tables with mostly new rows. Push regenerates chunks after deletions
# or when a chunk file is past _APPEND_CHUNK_MAX_BYTES.
_APPEND_TABLES = ("rejected_videos", "view_snapshots")

# The date column each append table's chunk files are bucketed by (one
# file per calendar month of this column's value) - not "today", so a
# push after a multi-day gap still files rows under the month they
# actually belong to rather than lumping them into the push date's month.
_APPEND_DATE_COLUMN = {"rejected_videos": "checked_at", "view_snapshots": "snapshot_date"}

# Byte cap per chunk file, under the git host's 50 MB file limit. A month
# past the cap continues in part files: 2026-08.sql, 2026-08_2.sql, ...
_APPEND_CHUNK_MAX_BYTES = 40 * 1024 * 1024

_TABLES = _FULL_DUMP_TABLES + _APPEND_TABLES

# Primary key column(s) per table - used for full-dump ORDER BY and as
# the tie-breaker ordering within a regenerated append-table chunk file.
# Must match _SCHEMA exactly - view_snapshots is the only composite key.
_PRIMARY_KEYS = {
    "channels": ("channel_id",),
    "songs": ("song_id",),
    "videos": ("video_id",),
    "view_snapshots": ("video_id", "snapshot_date"),
    "rejected_videos": ("video_id",),
}

# How many pre-pull backups pull_to_local() keeps around. Each is a full
# copy of the local working copy (tens of MB), taken every pull, so this
# caps disk use rather than letting them accumulate forever - 3 is enough
# to recover from "that last pull clobbered local work I meant to push"
# without needing to reach back further than the last couple of runs.
_LOCAL_BACKUP_KEEP = 3


def _apply_schema(conn) -> None:
    conn.executescript(_SCHEMA)
    for migration in _MIGRATIONS:
        try:
            conn.execute(migration)
        except Exception as e:
            if "duplicate column" not in str(e):
                raise
    conn.executescript(_POST_MIGRATION_INDEXES)
    conn.commit()


def get_connection() -> sqlite3.Connection:
    """
    Open a connection to the local working copy, creating the schema (and
    applying any pending column migrations) on first use. Row factory
    returns dict-like rows so callers can index by column name. Every
    registry command, grouping_audit.py's headless agent, and charts.py
    read or write this file directly - only `sync`, `pull`, and `push`
    reach the data repo, so call pull_to_local() first if you want it to
    reflect the data repo's latest pushed state.

    If schema application fails (for example, on a corrupted file), the
    connection is closed before the error propagates so Windows does not
    keep the file open.
    """
    LOCAL_WORKING_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(LOCAL_WORKING_DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        _apply_schema(conn)
    except Exception:
        conn.close()
        raise
    return conn


def _backup_and_prune_local() -> None:
    """
    Copy the local working copy aside before pull_to_local() rebuilds it,
    then delete all but the _LOCAL_BACKUP_KEEP most recent such backups.
    """
    if not LOCAL_WORKING_DB_PATH.exists():
        return
    backup = LOCAL_WORKING_DB_PATH.parent / f"registry.{datetime.now().strftime('%Y%m%d-%H%M%S')}.pre-pull.db"
    shutil.copy2(LOCAL_WORKING_DB_PATH, backup)

    # Timestamp format sorts lexicographically in chronological order, so
    # the oldest backups are just the leading entries of the sorted glob.
    backups = sorted(LOCAL_WORKING_DB_PATH.parent.glob("registry.*.pre-pull.db"))
    for stale in backups[:-_LOCAL_BACKUP_KEEP]:
        stale.unlink()


def _run_git(*args: str, cwd: Path) -> subprocess.CompletedProcess:
    result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed:\n{result.stderr.strip()}")
    return result


def _sync_data_repo() -> None:
    """
    Bring DATA_REPO_PATH's checkout up to date: clone it if it doesn't
    exist yet, otherwise a plain fast-forward pull. --ff-only rather than
    a merge/rebase pull is deliberate - this checkout is only ever
    fast-forwarded by this same pull, or advanced by this machine's own
    push; a real divergence would mean something unexpected happened to
    the checkout (or the single-writer assumption was violated), which
    should surface as an error here rather than silently merge.
    """
    data_repo_url = sys.modules[__name__].DATA_REPO_URL
    if not data_repo_url:
        raise EnvironmentError(
            "REGISTRY_DATA_REPO_URL is not set. Add it to .env - see README's "
            "\"Git-synced registry database\" section."
        )
    if (DATA_REPO_PATH / ".git").is_dir():
        _run_git("pull", "--ff-only", cwd=DATA_REPO_PATH)
    else:
        DATA_REPO_PATH.parent.mkdir(parents=True, exist_ok=True)
        _run_git("clone", data_repo_url, str(DATA_REPO_PATH), cwd=DATA_REPO_PATH.parent)


def _sql_literal(value) -> str:
    """
    Encode a Python value as a SQLite text literal, for the INSERT
    statements this module writes into the data repo's dump files. Only
    the value shapes this registry's columns actually hold (TEXT,
    INTEGER, NULL) are exercised; float/blob handling is included for
    completeness, not because a column here uses them.
    """
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, (bytes, bytearray)):
        return "x'" + value.hex() + "'"
    return "'" + str(value).replace("'", "''") + "'"


def _insert_line(table: str, columns: list[str], values: tuple) -> str:
    cols = ", ".join(columns)
    vals = ", ".join(_sql_literal(v) for v in values)
    return f"INSERT INTO {table} ({cols}) VALUES ({vals});"


def _load_dump_file(conn: sqlite3.Connection, path: Path) -> None:
    """
    Load one dump file's INSERT statements into `conn`, wrapped in a
    single explicit transaction. Without this, executescript() commits
    each statement individually (Python's sqlite3 module only commits a
    *pending* transaction before running a script, it doesn't wrap the
    script's own statements in one) - for a chunk file with hundreds of
    thousands of rows, that's hundreds of thousands of individual fsyncs
    (several minutes instead of a few seconds for the largest table).
    """
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8").strip()
    if text:
        conn.executescript(f"BEGIN;\n{text}\nCOMMIT;")


def pull_to_local() -> None:
    """
    Rebuild the local working copy from scratch from the data repo's
    current files: pull the data repo's checkout, back up whatever the
    local working copy currently holds (see _backup_and_prune_local - a
    pull discards not-yet-pushed local work, so this is what makes that
    recoverable), then replay channels.sql/songs.sql/videos.sql followed
    by every rejected_videos/*.sql and view_snapshots/*.sql chunk file into
    a fresh schema (load order does not matter: every row has its own
    primary key).

    Always a full rebuild from the data repo. Called by `pull` and at the
    start of `sync` so a sync sees whatever was last pushed and skips
    re-spending YouTube/Gemini budget on channels the data repo already
    has current data for.
    """
    _sync_data_repo()
    _backup_and_prune_local()
    if LOCAL_WORKING_DB_PATH.exists():
        LOCAL_WORKING_DB_PATH.unlink()

    local = get_connection()
    try:
        with shutdown.critical_section():
            for table in _FULL_DUMP_TABLES:
                _load_dump_file(local, DATA_REPO_PATH / f"{table}.sql")
            for table in _APPEND_TABLES:
                table_dir = DATA_REPO_PATH / table
                if table_dir.is_dir():
                    for chunk in sorted(table_dir.glob("*.sql")):
                        _load_dump_file(local, chunk)
            local.commit()
    finally:
        local.close()


def _dump_table_full(conn: sqlite3.Connection, table: str, path: Path) -> None:
    pk_cols = _PRIMARY_KEYS[table]
    cursor = conn.execute(f"SELECT * FROM {table} ORDER BY {', '.join(pk_cols)}")
    columns = [d[0] for d in cursor.description]
    lines = [_insert_line(table, columns, tuple(row)) for row in cursor.fetchall()]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _existing_append_pks(table: str, table_dir: Path) -> set[tuple]:
    """
    The set of primary keys already recorded in `table`'s chunk files, by
    actually replaying those files (the same way pull_to_local() does)
    into a scratch in-memory database rather than parsing the SQL text by
    hand - correct by construction, since it's the exact same INSERT
    statements SQLite itself will later execute for real.
    """
    if not table_dir.is_dir():
        return set()
    scratch = sqlite3.connect(":memory:")
    scratch.row_factory = sqlite3.Row
    try:
        _apply_schema(scratch)
        for chunk in sorted(table_dir.glob("*.sql")):
            _load_dump_file(scratch, chunk)
        pk_cols = _PRIMARY_KEYS[table]
        return {tuple(row) for row in scratch.execute(f"SELECT {', '.join(pk_cols)} FROM {table}")}
    finally:
        scratch.close()


def _chunk_path(table_dir: Path, month: str, part: int) -> Path:
    return table_dir / (f"{month}.sql" if part == 1 else f"{month}_{part}.sql")


def _chunk_size(path: Path) -> int:
    """
    `path`'s size as git stores it: a checkout with CRLF line endings is
    measured without the CRs.
    """
    size = path.stat().st_size
    if size > _APPEND_CHUNK_MAX_BYTES:
        size -= path.read_bytes().count(b"\r\n")
    return size


def _append_chunk_lines(table_dir: Path, month: str, lines: list[str]) -> None:
    """
    Append `lines` to `month`'s last part file, starting a new part
    whenever the next line would take the current one past
    _APPEND_CHUNK_MAX_BYTES.
    """
    part = 1
    while _chunk_path(table_dir, month, part + 1).exists():
        part += 1
    path = _chunk_path(table_dir, month, part)
    size = _chunk_size(path) if path.exists() else 0
    pending: list[str] = []
    for line in lines:
        line_bytes = len(line.encode("utf-8")) + 1
        if size and size + line_bytes > _APPEND_CHUNK_MAX_BYTES:
            if pending:
                _append_text(path, pending)
                pending = []
            part += 1
            path = _chunk_path(table_dir, month, part)
            size = 0
        pending.append(line)
        size += line_bytes
    if pending:
        _append_text(path, pending)


def _append_text(path: Path, lines: list[str]) -> None:
    # newline="\n" keeps the bytes on disk equal to the bytes counted against the cap.
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def _regenerate_append_table(conn: sqlite3.Connection, table: str, table_dir: Path) -> None:
    """
    Rebuild every chunk file for `table` from its current local state,
    replacing whatever chunk files exist - the correctness-over-cleverness
    fallback _sync_append_table takes when a previously-recorded row is no
    longer present locally.
    """
    date_col = _APPEND_DATE_COLUMN[table]
    pk_cols = _PRIMARY_KEYS[table]

    if table_dir.is_dir():
        for stale in table_dir.glob("*.sql"):
            stale.unlink()

    cursor = conn.execute(f"SELECT * FROM {table} ORDER BY {date_col}, {', '.join(pk_cols)}")
    columns = [d[0] for d in cursor.description]
    by_month: dict[str, list[tuple]] = defaultdict(list)
    for row in cursor.fetchall():
        by_month[row[date_col][:7]].append(tuple(row))

    if by_month:
        table_dir.mkdir(parents=True, exist_ok=True)
    for month, rows in by_month.items():
        _append_chunk_lines(table_dir, month, [_insert_line(table, columns, v) for v in rows])


def _sync_append_table(conn: sqlite3.Connection, table: str, table_dir: Path) -> None:
    """
    Bring `table`'s chunk files up to date with the local working copy's
    current state: append whatever primary keys exist locally but aren't
    in the chunk files yet (see _existing_append_pks) to their date
    column's last chunk file, without touching existing content - unless a
    primary key the chunk files already have is now missing locally, in
    which case that's a deletion the append-only path can't represent
    (see _regenerate_append_table's docstring), or a chunk file is past
    _APPEND_CHUNK_MAX_BYTES, so every chunk file is rebuilt from scratch
    instead.

    Diffing full primary-key sets against each other, rather than
    tracking a watermark, is deliberate: SQLite's implicit rowid is *not*
    a safe append-order marker here - it's reassigned as "one more than
    the current max in the table", so deleting the highest-rowid row and
    inserting a new one can silently reuse that same rowid. A primary-key
    set diff has no such failure mode, and at this registry's actual
    scale (hundreds of thousands of rows, entirely local/in-memory, no
    network) is fast enough to just do on every push.
    """
    pk_cols = _PRIMARY_KEYS[table]
    date_col = _APPEND_DATE_COLUMN[table]
    existing = _existing_append_pks(table, table_dir)

    cursor = conn.execute(f"SELECT * FROM {table}")
    columns = [d[0] for d in cursor.description]
    pk_idx = [columns.index(c) for c in pk_cols]
    date_idx = columns.index(date_col)

    current_pks = set()
    new_rows = []
    for row in cursor.fetchall():
        values = tuple(row)
        pk = tuple(values[i] for i in pk_idx)
        current_pks.add(pk)
        if pk not in existing:
            new_rows.append(values)

    oversize = table_dir.is_dir() and any(
        _chunk_size(chunk) > _APPEND_CHUNK_MAX_BYTES for chunk in table_dir.glob("*.sql")
    )
    if existing - current_pks or oversize:
        _regenerate_append_table(conn, table, table_dir)
        return
    if not new_rows:
        return

    by_month: dict[str, list[tuple]] = defaultdict(list)
    for values in new_rows:
        by_month[values[date_idx][:7]].append(values)

    table_dir.mkdir(parents=True, exist_ok=True)
    for month, month_rows in by_month.items():
        _append_chunk_lines(table_dir, month, [_insert_line(table, columns, v) for v in month_rows])


def push_from_local() -> None:
    """
    Publish the local working copy's complete current state to the data
    repo: fully re-dump channels/songs/videos, append-or-regenerate
    rejected_videos/view_snapshots (see _sync_append_table), then commit
    and push - inside a single shutdown.critical_section() (a git commit
    is itself transactional, so this only guards the narrower window
    between commit and push: a Ctrl+C there leaves an already-valid local
    commit simply not yet on the remote, which the next push carries
    along harmlessly).

    Always a full publish of the local working copy. Called by `push` and
    at the end of `sync` once discovery, catalog, snapshot, and any
    grouping_audit pass finish.
    """
    _sync_data_repo()
    local = get_connection()
    try:
        for table in _FULL_DUMP_TABLES:
            _dump_table_full(local, table, DATA_REPO_PATH / f"{table}.sql")
        for table in _APPEND_TABLES:
            _sync_append_table(local, table, DATA_REPO_PATH / table)

        with shutdown.critical_section():
            _run_git("add", "-A", cwd=DATA_REPO_PATH)
            status = _run_git("status", "--porcelain", cwd=DATA_REPO_PATH)
            if not status.stdout.strip():
                return
            timestamp = datetime.now().isoformat(timespec="seconds")
            _run_git("commit", "-m", f"registry update {timestamp}", cwd=DATA_REPO_PATH)
            # -u origin HEAD (rather than a bare `git push`) so the very
            # first push from a freshly-cloned empty data repo doesn't fail
            # with "no upstream branch" - harmless to repeat on every push
            # after that, since it's already set from then on.
            _run_git("push", "-u", "origin", "HEAD", cwd=DATA_REPO_PATH)
    finally:
        local.close()


def upsert_video(
    conn: sqlite3.Connection,
    video_id: str,
    channel_id: str,
    title: str,
    url: str,
    published_at: str,
    discovered_at: str,
    *,
    song_id: int | None = None,
    tags: str | None = None,
    video_kind: str | None = None,
) -> None:
    """Insert or update one video row, preserving any existing non-null video_kind."""
    conn.execute(
        """
        INSERT INTO videos (
            video_id, channel_id, title, url, published_at, discovered_at, song_id, tags, video_kind
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(video_id) DO UPDATE SET
            title = excluded.title,
            song_id = COALESCE(excluded.song_id, videos.song_id),
            tags = COALESCE(excluded.tags, videos.tags),
            video_kind = COALESCE(excluded.video_kind, videos.video_kind)
        """,
        (video_id, channel_id, title, url, published_at, discovered_at, song_id, tags, video_kind),
    )


def record_snapshot(
    conn: sqlite3.Connection,
    video_id: str,
    views: int,
    snapshot_date: str | None = None,
) -> None:
    """Record a view_snapshots row idempotently for snapshot_date (defaults to today)."""
    snap_date = snapshot_date or date.today().isoformat()
    conn.execute(
        "INSERT OR IGNORE INTO view_snapshots (video_id, snapshot_date, views) VALUES (?, ?, ?)",
        (video_id, snap_date, int(views)),
    )


def reject_ungrouped_videos(
    conn: sqlite3.Connection,
    rows: list[dict],
    checked_at: str,
    *,
    reason: str | None = None,
) -> None:
    """Move ungrouped uploads and remove their snapshots in the caller's transaction."""
    if not rows:
        return
    conn.executemany(
        """
        INSERT INTO rejected_videos (video_id, channel_id, title, checked_at, reason)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(video_id) DO NOTHING
        """,
        [(r["video_id"], r["channel_id"], r["title"], checked_at, r.get("reason", reason)) for r in rows],
    )
    ids = [(r["video_id"],) for r in rows]
    conn.executemany("DELETE FROM view_snapshots WHERE video_id = ?", ids)
    conn.executemany("DELETE FROM videos WHERE video_id = ?", ids)


def validate_act_type(act_type: str | None) -> str | None:
    """Validate an act_type value against VALID_ACT_TYPES, allowing None."""
    if act_type is None:
        return None
    if not isinstance(act_type, str) or act_type not in VALID_ACT_TYPES:
        allowed = ", ".join(sorted(VALID_ACT_TYPES))
        raise ValueError(f"Invalid act_type {act_type!r}; expected one of: {allowed}")
    return act_type


def set_channel_act_types(
    conn: sqlite3.Connection,
    updates: list[tuple[str, str | None]],
) -> int:
    """Validate all act_type values first, then batch-update channels in the caller's transaction."""
    params = [(validate_act_type(act_type), channel_id) for channel_id, act_type in updates]
    if not params:
        return 0
    cursor = conn.executemany(
        "UPDATE channels SET act_type = ? WHERE channel_id = ?",
        params,
    )
    return cursor.rowcount
