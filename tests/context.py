"""
Puts src/ on sys.path so tests import the same way run.py does, and gives
tests a throwaway registry database.

Nothing here touches data/.registry_working.db or any real API. Every test builds
its own temporary database, and no test imports a module at a point where
it would make a network call - the goal is that `python -m unittest` is
always safe to run mid-sync.
"""

import atexit
import os
import shlex
import socket
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


from shared import api_budget

_usage_directory = tempfile.TemporaryDirectory()
atexit.register(_usage_directory.cleanup)
api_budget.USAGE_FILE = Path(_usage_directory.name) / ".api_usage.json"
os.environ["SONGRANKING_CACHE_DIR"] = str(Path(_usage_directory.name) / "cache")

from render import audio_classifier, sponsorblock

audio_classifier.ENABLED = False
sponsorblock.ENABLED = False

NETWORK_LEAKS: list[str] = []
_NETWORK_GUARD_INSTALLED = False
_YTDLP_BINARIES = frozenset({"yt_dlp", "yt-dlp", "yt_dlp.exe", "yt-dlp.exe"})


def clear_network_leaks() -> None:
    NETWORK_LEAKS.clear()


def _command_tokens(args, executable=None) -> list[str]:
    if isinstance(args, (str, bytes, os.PathLike)):
        text = os.fsdecode(args)
        try:
            tokens = shlex.split(text)
        except ValueError:
            tokens = text.split()
    else:
        tokens = [os.fsdecode(part) for part in args]
    if executable is not None:
        tokens.append(os.fsdecode(executable))
    return tokens


def _is_ytdlp_command(args, executable=None) -> bool:
    for token in _command_tokens(args, executable):
        name = os.path.basename(token.replace("\\", "/")).lower()
        if name in _YTDLP_BINARIES:
            return True
    return False


def _format_command_preview(args) -> list[str] | str:
    if isinstance(args, (str, bytes, os.PathLike)):
        return os.fsdecode(args)[:120]
    return [os.fsdecode(part) for part in args][:6]


def _install_offline_network_guard() -> None:
    global _NETWORK_GUARD_INSTALLED
    if _NETWORK_GUARD_INSTALLED or getattr(socket.getaddrinfo, "_offline_network_guard", False):
        _NETWORK_GUARD_INSTALLED = True
        return

    def _guarded_getaddrinfo(*args, **kwargs):
        entry = f"socket.getaddrinfo({args[:2]!r})"
        NETWORK_LEAKS.append(entry)
        raise RuntimeError(f"Offline test guard blocked {entry}")

    def _guarded_create_connection(*args, **kwargs):
        entry = f"socket.create_connection({args[:1]!r})"
        NETWORK_LEAKS.append(entry)
        raise RuntimeError(f"Offline test guard blocked {entry}")

    def _make_guarded_connect(method, orig):
        def _guarded(self, *args, **kwargs):
            if self.family in (socket.AF_INET, socket.AF_INET6):
                entry = f"socket.{method}({args[:1]!r})"
                NETWORK_LEAKS.append(entry)
                raise RuntimeError(f"Offline test guard blocked {entry}")
            return orig(self, *args, **kwargs)
        return _guarded

    orig_popen = subprocess.Popen

    class _OfflineGuardedPopen(orig_popen):
        def __init__(self, args, *rest, **kwargs):
            executable = kwargs.get("executable")
            if executable is None and len(rest) >= 2:
                executable = rest[1]
            if _is_ytdlp_command(args, executable):
                cmd_preview = _format_command_preview(args)
                entry = f"subprocess.yt_dlp({cmd_preview!r})"
                NETWORK_LEAKS.append(entry)
                raise RuntimeError(f"Offline test guard blocked {entry}")
            super().__init__(args, *rest, **kwargs)

    # Guard connect methods so unconnected AF_INET6 capability probes stay quiet on import.
    _guarded_getaddrinfo._offline_network_guard = True
    socket.getaddrinfo = _guarded_getaddrinfo
    socket.create_connection = _guarded_create_connection
    socket.socket.connect = _make_guarded_connect("connect", socket.socket.connect)
    socket.socket.connect_ex = _make_guarded_connect("connect_ex", socket.socket.connect_ex)
    subprocess.Popen = _OfflineGuardedPopen
    _NETWORK_GUARD_INSTALLED = True


_install_offline_network_guard()


class KeepOpenConnection(sqlite3.Connection):
    """
    A connection whose close() is a no-op, for testing the sync entry
    points - they own their connection and close it in a finally block,
    which would otherwise discard an in-memory database before the test
    could assert against it. Connection.close is read-only, so this has to
    be a subclass rather than a patched attribute.
    """

    def close(self):
        pass

    def really_close(self):
        super().close()


def make_db(keep_open: bool = False) -> sqlite3.Connection:
    """
    An in-memory registry with the same schema get_connection() produces,
    including the migrated columns. Built by replaying db.py's own schema
    statements rather than by copying them, so a schema change there is
    picked up here automatically.
    """
    from registry import db

    conn = sqlite3.connect(
        ":memory:",
        factory=KeepOpenConnection if keep_open else sqlite3.Connection,
    )
    conn.row_factory = sqlite3.Row
    conn.executescript(db._SCHEMA)
    for migration in db._MIGRATIONS:
        try:
            conn.execute(migration)
        except sqlite3.OperationalError as e:
            if "duplicate column" not in str(e):
                raise
    conn.executescript(db._POST_MIGRATION_INDEXES)
    conn.commit()
    return conn


def add_channel(conn, channel_id, genre="kpop", display_name=None, source="wikidata"):
    conn.execute(
        "INSERT INTO channels (channel_id, genre, display_name, source, source_ref, added_date) "
        "VALUES (?, ?, ?, ?, NULL, '2026-01-01')",
        (channel_id, genre, display_name or channel_id, source),
    )


def add_video(conn, video_id, channel_id, title=None, published_at="2024-01-01T00:00:00Z", song_id=None):
    conn.execute(
        "INSERT INTO videos (video_id, channel_id, title, url, published_at, discovered_at, song_id) "
        "VALUES (?, ?, ?, ?, ?, '2026-01-01', ?)",
        (video_id, channel_id, title or video_id,
         f"https://www.youtube.com/watch?v={video_id}", published_at, song_id),
    )


def add_snapshot(conn, video_id, snapshot_date, views):
    conn.execute(
        "INSERT INTO view_snapshots (video_id, snapshot_date, views) VALUES (?, ?, ?)",
        (video_id, snapshot_date, views),
    )


def fake_gemini_assign_singles(prompt, model=None, **kwargs):
    """
    Stub for call_gemini that succeeds and assigns every numbered title
    its own new song. Failed calls leave song_id NULL, so tests that need
    a grouped row must return a valid grouping response.
    """
    import re
    match = re.search(r"numbered 1 to (\d+)", prompt)
    n = int(match.group(1)) if match else 1
    groups = ",".join(
        f'{{"existing_id": null, "members": [{i}]}}' for i in range(1, n + 1)
    )
    return f"[{groups}]"
