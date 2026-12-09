"""
Content-addressed store of encoded song and transition pieces.

A piece's key hashes every input that decides its pixels: the call
arguments, the bytes of each input clip, the style, the font files the
renderer can load, the encoder profile, the ffmpeg build, the imaging
library versions, and the render source code. A repeat render copies a
stored piece instead of encoding it again. Each entry carries a sha256
sidecar, so a damaged or partial entry is discarded and encoded again.
"""

import hashlib
import json
import os
import platform
import subprocess
import tempfile
import threading
from functools import cache
from pathlib import Path

import numpy
import PIL

from render import overlay
from shared import config

_CHUNK = 1 << 20
_FONT_SUFFIXES = (".ttf", ".otf", ".ttc")
_digest_lock = threading.Lock()
_file_digests: dict[tuple[str, int, int], str] = {}


def _hash_file(path, sink=None) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as src:
        for chunk in iter(lambda: src.read(_CHUNK), b""):
            digest.update(chunk)
            if sink is not None:
                sink.write(chunk)
    return digest.hexdigest()


def file_digest(path) -> str:
    """sha256 of a file's bytes, memoized per path, size, and mtime."""
    st = os.stat(path)
    memo_key = (os.path.abspath(path), st.st_size, st.st_mtime_ns)
    with _digest_lock:
        known = _file_digests.get(memo_key)
    if known is None:
        known = _hash_file(path)
        with _digest_lock:
            _file_digests[memo_key] = known
    return known


def _ffmpeg_version() -> bytes:
    return subprocess.run(["ffmpeg", "-version"], capture_output=True).stdout


@cache
def environment_digest() -> str:
    """Hash of the ffmpeg build, imaging libraries, and render source code."""
    digest = hashlib.sha256()
    digest.update(_ffmpeg_version())
    digest.update(f"{platform.python_version()} {PIL.__version__} {numpy.__version__}".encode())
    src_root = config.REPO_ROOT / "src"
    for source in sorted([*src_root.glob("render/*.py"), *src_root.glob("shared/*.py")]):
        digest.update(source.relative_to(src_root).as_posix().encode())
        digest.update(source.read_bytes())
    return digest.hexdigest()


def _style_strings(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from _style_strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _style_strings(item)
    elif isinstance(value, str):
        yield value


def _font_files(style) -> list[str]:
    """Every existing font file the renderer can load for this style."""
    candidates = {s for s in _style_strings(style or {}) if s.lower().endswith(_FONT_SUFFIXES)}
    candidates.update(overlay._FALLBACK_FONTS)
    candidates.update(path for path, _ in overlay._GLYPH_FALLBACK_FONTS)
    candidates.update(str(p) for p in config.FONTS_DIR.glob("*") if p.suffix.lower() in _FONT_SUFFIXES)
    return sorted(p for p in candidates if os.path.isfile(p))


def piece_key(kind: str, params: dict, files: dict, style) -> str:
    """Key for one encoded piece. `files` maps a role to an input file path or None."""
    payload = {
        "kind": kind,
        "params": params,
        "style": style,
        "files": {role: file_digest(path) if path else None for role, path in files.items()},
        "fonts": {path: file_digest(path) for path in _font_files(style)},
        "environment": environment_digest(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def _entry_paths(key: str) -> tuple[Path, Path]:
    root = config.segment_cache_dir()
    return root / f"{key}.mp4", root / f"{key}.sha256"


def fetch(key: str, out_path) -> bool:
    """Copy a verified entry to `out_path`. A missing or damaged entry returns False."""
    entry, digest_path = _entry_paths(key)
    try:
        expected = digest_path.read_text(encoding="ascii").strip()
        with open(out_path, "wb") as sink:
            actual = _hash_file(entry, sink)
    except (OSError, UnicodeDecodeError):
        actual = None
    if actual is not None and actual == expected:
        # The entry's mtime marks its last use for cache cleanup.
        os.utime(entry)
        return True
    for path in (entry, digest_path, out_path):
        Path(path).unlink(missing_ok=True)
    return False


def _write_atomic(dest: Path, write) -> None:
    fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=f"{dest.stem}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as sink:
            write(sink)
        os.replace(tmp, dest)
    finally:
        Path(tmp).unlink(missing_ok=True)


def store(key: str, path) -> None:
    """Add an encoded piece to the cache. A failed write leaves no entry behind."""
    entry, digest_path = _entry_paths(key)
    try:
        entry.parent.mkdir(parents=True, exist_ok=True)
        digest = {}
        _write_atomic(entry, lambda sink: digest.setdefault("hex", _hash_file(path, sink)))
        _write_atomic(digest_path, lambda sink: sink.write(digest["hex"].encode("ascii")))
    except OSError as err:
        print(f"WARNING - Could not store {os.path.basename(str(path))} in the segment cache: {err}")
