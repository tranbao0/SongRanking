"""
Studio-audio pairing for low-fidelity visual uploads (dance practices,
choreography clips, arena tours, and live concert recordings).

Resolves a studio audio track from a song-group sibling URL or a cached
YouTube Topic / Official Audio search, caches the audio-only M4A under
assets/clips/audio/studio_<id>.m4a, aligns it against the visual clip via
16 kHz multi-band log-RMS and onset-flux cross-correlation with a half-clip
tempo-drift check, and muxes the studio audio onto the original HD video
stream only when alignment is confirmed.
"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from registry import db, discovery
from render import encoding, song_section
from shared import config, mv_filter, shutdown, ytdlp_throttle
from shared.text_norm import normalize_text
from shared.youtube_api import extract_video_id

AUDIO_CACHE_DIR = config.CLIPS_DIR / "audio"

ALIGN_SAMPLE_RATE = song_section.SAMPLE_RATE
_FRAME_LEN = 1024
_HOP_LEN = 320
_BAND_EDGES_HZ = (
    (60.0, 250.0),
    (250.0, 800.0),
    (800.0, 2000.0),
    (2000.0, 3800.0),
)
MIN_CORRELATION = 0.22
MIN_PEAK_Z = 5.0
MIN_HALF_CORRELATION = 0.18
# A repeat of the clip's section (a second chorus) scoring within this much of
# the strongest match is a real candidate: live noise shifts raw correlation
# between repeats by a few hundredths, while unrelated sections score far lower.
REPEAT_SECTION_MARGIN = 0.12
MAX_HALF_LAG_DRIFT_S = 0.10
_HALF_SEARCH_WINDOW_S = 2.0

_AUDIO_SAMPLE_RATE = 48000
_DOWNLOAD_TIMEOUT_S = 180

_NOISE_TAG_RE = re.compile(
    r"[\(\[\{][^)\]\}]*(?:"
    r"moving\s+ver|fix(?:ed)?\s+(?:cam|ver)|halloween\s+ver|costume\s+ver|"
    r"dance\s+practice|choreograph|arena\s+tour|world\s+tour|dome\s+tour|"
    r"live\s+(?:at|from|in)|coachella|concert|festival|stage|rehearsal|ver\.?"
    r")[^)\]\}]*[\)\]\}]",
    re.IGNORECASE,
)
_NOISE_PHRASE_RE = re.compile(
    r"\b(?:dance\s+practice(?:\s+video)?|choreography(?:\s+video)?|"
    r"moving\s+ver(?:sion|\.)?|halloween\s+ver(?:sion|\.)?|arena\s+tour|"
    r"world\s+tour|live\s+at\s+coachella(?:\s+\d{4})?)\b",
    re.IGNORECASE,
)
_ALTERED_AUDIO_WORDS = (
    "remix", "sped up", "slowed", "reverb", "nightcore", "8d",
    "karaoke", "instrumental", "piano", "acoustic", "lo-fi", "lofi",
)
_TOKEN_RE = re.compile(r"[a-z0-9가-힣]+", re.IGNORECASE)


@dataclass(frozen=True)
class AlignmentResult:
    offset_s: float
    confidence: float
    peak_z: float
    aligned: bool
    method: str


def _resolve_cache_dir(cache_dir: str | Path | None) -> Path:
    return Path(AUDIO_CACHE_DIR) if cache_dir is None else Path(cache_dir)


def studio_audio_cache_path(video_id: str, cache_dir: str | Path | None = None) -> Path:
    """Return the cached M4A path for a studio audio video ID."""
    return _resolve_cache_dir(cache_dir) / f"studio_{video_id}.m4a"


def _studio_map_path(visual_video_id: str, cache_dir: Path) -> Path:
    return cache_dir / f"studio_map_{visual_video_id}.json"


def _read_studio_map(visual_video_id: str, cache_dir: Path) -> str | None:
    map_path = _studio_map_path(visual_video_id, cache_dir)
    if not map_path.is_file():
        return None
    try:
        payload = json.loads(map_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    url = payload.get("audio_url")
    return url.strip() if isinstance(url, str) and url.strip() else None


def _write_studio_map(visual_video_id: str, audio_url: str, cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    map_path = _studio_map_path(visual_video_id, cache_dir)
    tmp_path = cache_dir / f".{map_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        audio_id = extract_video_id(audio_url)
    except ValueError:
        audio_id = ""
    payload = json.dumps({"audio_url": audio_url, "audio_id": audio_id}, sort_keys=True)
    try:
        tmp_path.write_text(payload, encoding="utf-8")
        os.replace(tmp_path, map_path)
    except OSError:
        pass
    finally:
        tmp_path.unlink(missing_ok=True)


def _lookup_registry_video(
    video_id: str,
    db_path: str | Path | None = None,
) -> tuple[str | None, str | None, str | None, str | None, str | None]:
    path = Path(db.LOCAL_WORKING_DB_PATH) if db_path is None else Path(db_path)
    if not path.is_file():
        return None, None, None, None, None
    conn = None
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        row = conn.execute(
            """
            SELECT v.title, v.video_kind, v.channel_id, c.genre, c.source
            FROM videos v
            LEFT JOIN channels c ON c.channel_id = v.channel_id
            WHERE v.video_id = ?
            """,
            (video_id,),
        ).fetchone()
        if row:
            title = row[0].strip() if isinstance(row[0], str) and row[0].strip() else None
            kind = row[1].strip() if isinstance(row[1], str) and row[1].strip() else None
            channel_id = row[2].strip() if isinstance(row[2], str) and row[2].strip() else None
            genre = row[3].strip() if isinstance(row[3], str) and row[3].strip() else None
            source = row[4].strip() if isinstance(row[4], str) and row[4].strip() else None
            return title, kind, channel_id, genre, source
    except sqlite3.Error:
        return None, None, None, None, None
    finally:
        if conn is not None:
            conn.close()
    return None, None, None, None, None


def should_pair_studio_audio(
    song: dict,
    *,
    cache_dir: str | Path | None = None,
    db_path: str | Path | None = None,
) -> bool:
    """Return True when `song` should attempt studio-audio pairing."""
    if (song.get("audio_url") or "").strip():
        return True
    visual_id = None
    visual_url = (song.get("url") or "").strip()
    if visual_url:
        try:
            visual_id = extract_video_id(visual_url)
        except ValueError:
            visual_id = None
    if visual_id and _read_studio_map(visual_id, _resolve_cache_dir(cache_dir)):
        return True
    reg_title = reg_kind = channel_id = genre = channel_source = None
    if visual_id:
        reg_title, reg_kind, channel_id, genre, channel_source = _lookup_registry_video(
            visual_id, db_path=db_path,
        )
    raw_title = (song.get("_raw_title") or song.get("raw_title") or "").strip() or (reg_title or "")
    if not raw_title:
        raw_title = (song.get("title") or "").strip()
    attach_only = discovery.is_attach_only_channel(genre, channel_id, channel_source)
    studio_live = discovery.is_studio_live_channel(genre, channel_id, channel_source)
    return mv_filter.needs_studio_audio(
        raw_title, video_kind=reg_kind, attach_only=attach_only, studio_live=studio_live,
    )


def _clean_search_title(title: str) -> str:
    cleaned = _NOISE_TAG_RE.sub(" ", normalize_text(title))
    cleaned = _NOISE_PHRASE_RE.sub(" ", cleaned)
    cleaned = re.sub(r"[-–|]+$", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -|'")
    return cleaned or title.strip()


def _tokens(text: str) -> set[str]:
    return {tok for tok in _TOKEN_RE.findall(normalize_text(text).lower()) if len(tok) >= 2}


def _score_search_candidate(
    entry: dict,
    song_title: str,
    artist: str,
    visual_id: str | None,
) -> int | None:
    vid = (entry.get("id") or "").strip()
    if not vid or (visual_id and vid == visual_id):
        return None

    title = (entry.get("title") or "").strip()
    if not title:
        return None

    duration = entry.get("duration")
    if isinstance(duration, (int, float)) and duration > 0:
        if duration < mv_filter.MIN_DURATION or duration > mv_filter.MAX_DURATION:
            return None

    uploader = (entry.get("uploader") or entry.get("channel") or "").strip()
    description = (entry.get("description") or "").strip()

    if mv_filter.is_explicitly_blocked_title(title, channel_name=uploader):
        return None
    if mv_filter.needs_studio_audio(title):
        return None

    title_lower = normalize_text(title).lower()
    desc_lower = description.lower()
    uploader_lower = uploader.lower()
    orig_lower = normalize_text(song_title).lower()

    title_toks = _tokens(song_title) or set(_TOKEN_RE.findall(orig_lower))
    artist_toks = _tokens(artist)
    required_title_toks = (title_toks - artist_toks) or title_toks
    cand_title_toks = _tokens(title) or set(_TOKEN_RE.findall(title_lower))
    if not required_title_toks or not (required_title_toks & cand_title_toks):
        return None

    score = 0
    if "provided to youtube" in desc_lower:
        score += 50
    if uploader_lower.endswith(" - topic"):
        score += 40
    if "official audio" in title_lower:
        score += 30

    kind = mv_filter.video_kind(title)
    if kind in ("audio", "lyric", "visualizer"):
        score += 20
    elif kind in ("mv", "performance"):
        score += 10

    overlap = len(required_title_toks & cand_title_toks) / len(required_title_toks)
    score += int(round(overlap * 20))

    cand_artist_toks = _tokens(f"{title} {uploader}")
    if artist_toks and (artist_toks & cand_artist_toks):
        score += 10

    for marker in _ALTERED_AUDIO_WORDS:
        if marker in title_lower and marker not in orig_lower:
            score -= 50

    return score if score > 0 else None


def resolve_studio_audio_url(
    song: dict,
    *,
    offline: bool = False,
    cache_dir: str | Path | None = None,
) -> str | None:
    """
    Resolve a studio audio YouTube URL for `song`.

    Uses `song["audio_url"]` when already attached (for example from a
    song-group sibling), otherwise checks the local visual->studio map, and
    when online queries YouTube once via `ytsearch5:` preferring Topic /
    Provided-to-YouTube / Official Audio uploads.
    """
    explicit = (song.get("audio_url") or "").strip()
    if explicit:
        return explicit

    resolved_dir = _resolve_cache_dir(cache_dir)
    visual_url = (song.get("url") or "").strip()
    visual_id = None
    if visual_url:
        try:
            visual_id = extract_video_id(visual_url)
        except ValueError:
            visual_id = None

    if visual_id:
        mapped = _read_studio_map(visual_id, resolved_dir)
        if mapped:
            if not offline:
                return mapped
            try:
                mapped_id = extract_video_id(mapped)
            except ValueError:
                mapped_id = ""
            if mapped_id:
                cached = studio_audio_cache_path(mapped_id, resolved_dir)
                if cached.is_file() and cached.stat().st_size > 0:
                    return mapped

    if offline:
        return None

    clean_title = _clean_search_title(song.get("title") or song.get("_raw_title") or "")
    artist = (song.get("artist") or "").strip()
    if not clean_title:
        return None

    if artist and normalize_text(artist).lower() not in normalize_text(clean_title).lower():
        query = f"{artist} {clean_title} official audio"
    else:
        query = f"{clean_title} official audio"

    def _attempt(extra_args: list[str]) -> subprocess.CompletedProcess:
        return ytdlp_throttle.run_attempt(
            *extra_args,
            "--dump-json",
            "--skip-download",
            "--no-playlist",
            "--no-warnings",
            f"ytsearch5:{query}",
        )

    try:
        result, err_kind = ytdlp_throttle.run_with_fallback(_attempt)
    except (OSError, subprocess.SubprocessError):
        return None

    if err_kind is ytdlp_throttle.YtdlpErrorKind.INTERRUPTED or shutdown.requested():
        raise RuntimeError("stopped by user (Ctrl+C)")
    if result.returncode != 0 or not result.stdout:
        return None

    best_score = -1
    best_id: str | None = None
    for line in result.stdout.splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            entry = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(entry, dict):
            continue
        score = _score_search_candidate(entry, clean_title, artist, visual_id)
        if score is not None and score > best_score:
            best_score = score
            best_id = str(entry["id"]).strip()

    if not best_id:
        return None

    resolved_url = f"https://www.youtube.com/watch?v={best_id}"
    if visual_id:
        _write_studio_map(visual_id, resolved_url, resolved_dir)
    return resolved_url


def download_studio_audio(
    audio_url: str,
    *,
    offline: bool = False,
    cache_dir: str | Path | None = None,
    timeout: int = _DOWNLOAD_TIMEOUT_S,
) -> Path | None:
    """Download and cache an audio-only M4A studio track, returning its path or None."""
    try:
        audio_id = extract_video_id(audio_url)
    except ValueError:
        return None

    resolved_dir = _resolve_cache_dir(cache_dir)
    cache_path = studio_audio_cache_path(audio_id, resolved_dir)
    if cache_path.is_file() and cache_path.stat().st_size > 0:
        return cache_path
    if offline:
        return None

    return encoding.download_audio_m4a(
        cache_path,
        audio_url,
        format_selector="bestaudio[ext=m4a]/bestaudio/best",
        tmp_prefix="studio_audio_",
        sample_rate=_AUDIO_SAMPLE_RATE,
        timeout=timeout,
        raise_on_interrupt=True,
    )


def _extract_alignment_features(samples: np.ndarray) -> np.ndarray:
    """
    Extract multi-band log-RMS and positive onset-flux envelopes at 50 Hz
    (20 ms hop) from 16 kHz mono audio. Returns shape (num_channels, num_frames).
    """
    if len(samples) < _FRAME_LEN + _HOP_LEN:
        return np.empty((0, 0), dtype=np.float64)

    n_frames = 1 + (len(samples) - _FRAME_LEN) // _HOP_LEN
    strides = (samples.strides[0] * _HOP_LEN, samples.strides[0])
    frames = np.lib.stride_tricks.as_strided(
        samples, shape=(n_frames, _FRAME_LEN), strides=strides,
    )

    window = np.hanning(_FRAME_LEN)
    windowed = frames * window
    power = np.abs(np.fft.rfft(windowed, axis=1)) ** 2
    freqs = np.fft.rfftfreq(_FRAME_LEN, d=1.0 / ALIGN_SAMPLE_RATE)

    log_channels: list[np.ndarray] = []
    # Broadband log-RMS captures overall song dynamics.
    broadband_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-10)
    log_channels.append(np.log(broadband_rms + 1e-5))

    for lo_hz, hi_hz in _BAND_EDGES_HZ:
        mask = (freqs >= lo_hz) & (freqs < hi_hz)
        band_rms = np.sqrt(np.mean(power[:, mask], axis=1) + 1e-10)
        log_channels.append(np.log(band_rms + 1e-5))

    onset_channels: list[np.ndarray] = []
    for ch in log_channels:
        diff = np.empty_like(ch)
        diff[0] = 0.0
        diff[1:] = np.maximum(0.0, ch[1:] - ch[:-1])
        onset_channels.append(diff)

    return np.vstack(log_channels + onset_channels)


def _ncc_single_channel(studio: np.ndarray, clip: np.ndarray) -> np.ndarray | None:
    """Sliding normalized cross-correlation of `clip` across `studio` via FFT."""
    n = len(studio)
    m = len(clip)
    if n < m or m < 10:
        return None

    c = clip - float(np.mean(clip))
    c_norm = float(np.sqrt(np.dot(c, c)))
    if c_norm < 1e-6:
        return None

    fft_len = 1 << int(math.ceil(math.log2(n + m)))
    corr_full = np.fft.irfft(
        np.fft.rfft(studio, fft_len) * np.conj(np.fft.rfft(c, fft_len)),
        fft_len,
    )
    corr = corr_full[: n - m + 1]

    cs = np.concatenate(([0.0], np.cumsum(studio)))
    cs2 = np.concatenate(([0.0], np.cumsum(studio * studio)))
    win_sum = cs[m:] - cs[:-m]
    win_sq = cs2[m:] - cs2[:-m]
    win_var = np.maximum(0.0, win_sq - (win_sum * win_sum) / m)
    denom = np.sqrt(win_var) * c_norm

    out = np.zeros_like(corr)
    valid = denom > 1e-6
    out[valid] = corr[valid] / denom[valid]
    return np.clip(out, -1.0, 1.0)


def _ncc_multi_channel(s_feat: np.ndarray, v_feat: np.ndarray) -> np.ndarray | None:
    n_lags = s_feat.shape[1] - v_feat.shape[1] + 1
    if n_lags <= 0:
        return None
    accum = np.zeros(n_lags, dtype=np.float64)
    active_channels = 0
    for ch_idx in range(v_feat.shape[0]):
        ncc = _ncc_single_channel(s_feat[ch_idx], v_feat[ch_idx])
        if ncc is not None:
            accum += ncc
            active_channels += 1
    return (accum / active_channels) if active_channels > 0 else None


def _halves_agree(s_feat: np.ndarray, v_feat: np.ndarray, best_idx: int) -> bool:
    """Verify both halves of the clip lock to consistent lags without tempo drift."""
    m = v_feat.shape[1]
    half = m // 2
    if half < 10 or (m - half) < 10:
        return False
    hop_s = _HOP_LEN / float(ALIGN_SAMPLE_RATE)
    win = int(round(_HALF_SEARCH_WINDOW_S / hop_s))

    s1_lo = max(0, best_idx - win)
    s1_hi = min(s_feat.shape[1], best_idx + win + half)
    score1 = _ncc_multi_channel(s_feat[:, s1_lo:s1_hi], v_feat[:, :half])

    s2_lo = max(0, best_idx + half - win)
    s2_hi = min(s_feat.shape[1], best_idx + half + win + (m - half))
    score2 = _ncc_multi_channel(s_feat[:, s2_lo:s2_hi], v_feat[:, half:])
    if score1 is None or score2 is None:
        return False

    rel1 = int(np.argmax(score1))
    rel2 = int(np.argmax(score2))
    if float(score1[rel1]) < MIN_HALF_CORRELATION or float(score2[rel2]) < MIN_HALF_CORRELATION:
        return False
    idx1 = s1_lo + rel1
    idx2 = s2_lo + rel2
    return abs((idx2 - half) - idx1) * hop_s <= MAX_HALF_LAG_DRIFT_S


def align_studio_audio(
    visual_clip: str | Path,
    studio_audio: str | Path,
    *,
    hint_offset_s: float | None = None,
) -> AlignmentResult:
    """
    Find where `visual_clip` sits inside `studio_audio` using 16 kHz multi-band
    log-RMS and onset-flux cross-correlation.

    Returns `aligned=True` only when the full-clip correlation peak is strong
    and prominent and both halves of the clip agree within MAX_HALF_LAG_DRIFT_S.
    When the clip's section repeats in the studio track (a second chorus), the
    passing repeat nearest `hint_offset_s`, the clip's start in its source
    video, wins over a slightly stronger repeat elsewhere.
    """
    visual_pcm = np.asarray(song_section.decode_audio_pcm(str(visual_clip)), dtype=np.float64) / 32768.0
    studio_pcm = np.asarray(song_section.decode_audio_pcm(str(studio_audio)), dtype=np.float64) / 32768.0

    v_feat = _extract_alignment_features(visual_pcm)
    s_feat = _extract_alignment_features(studio_pcm)
    if v_feat.size == 0 or s_feat.size == 0 or s_feat.shape[1] < v_feat.shape[1]:
        return AlignmentResult(
            offset_s=0.0, confidence=0.0, peak_z=0.0,
            aligned=False, method="unaligned",
        )

    score = _ncc_multi_channel(s_feat, v_feat)
    if score is None:
        return AlignmentResult(
            offset_s=0.0, confidence=0.0, peak_z=0.0,
            aligned=False, method="unaligned",
        )

    best_idx = int(np.argmax(score))
    best = _check_peak(score, s_feat, v_feat, best_idx)
    if not best.aligned or hint_offset_s is None:
        return best

    hint_idx = max(0.0, float(hint_offset_s)) * ALIGN_SAMPLE_RATE / _HOP_LEN
    for idx in sorted(_repeat_section_peaks(score, v_feat.shape[1]), key=lambda i: abs(i - hint_idx)):
        if idx == best_idx:
            return best
        candidate = _check_peak(score, s_feat, v_feat, idx)
        if candidate.aligned:
            return candidate
    return best


def _repeat_section_peaks(score: np.ndarray, clip_frames: int) -> list[int]:
    """
    Distinct peaks within REPEAT_SECTION_MARGIN of the strongest one, strongest
    first. A peak closer than one clip length to a stronger peak is the same
    placement shifted by a beat or bar, so it is not a separate repeat.
    """
    floor = max(MIN_CORRELATION, float(np.max(score)) - REPEAT_SECTION_MARGIN)
    above = np.flatnonzero(score >= floor)
    peaks: list[int] = []
    for idx in above[np.argsort(-score[above], kind="stable")]:
        if all(abs(int(idx) - p) > clip_frames for p in peaks):
            peaks.append(int(idx))
    return peaks


def _check_peak(score: np.ndarray, s_feat: np.ndarray, v_feat: np.ndarray, idx: int) -> AlignmentResult:
    """Apply the correlation, prominence, and half-clip drift gates to the lag `idx`."""
    n_lags = len(score)
    peak_corr = float(score[idx])

    # Compute peak prominence against background frames outside +/- 1.0 s of the peak.
    excl = int(round(ALIGN_SAMPLE_RATE / _HOP_LEN))
    mask = np.ones(n_lags, dtype=bool)
    mask[max(0, idx - excl) : min(n_lags, idx + excl + 1)] = False
    bg = score[mask]
    if bg.size >= 10:
        bg_med = float(np.median(bg))
        bg_mad = float(np.median(np.abs(bg - bg_med))) * 1.4826
        bg_std = max(bg_mad, float(np.std(bg)) * 0.5, 1e-6)
        peak_z = (peak_corr - bg_med) / bg_std
    else:
        peak_z = 0.0

    if peak_corr < MIN_CORRELATION or peak_z < MIN_PEAK_Z:
        return AlignmentResult(
            offset_s=0.0,
            confidence=peak_corr,
            peak_z=peak_z,
            aligned=False,
            method="unaligned",
        )

    if not _halves_agree(s_feat, v_feat, idx):
        return AlignmentResult(
            offset_s=0.0,
            confidence=peak_corr,
            peak_z=peak_z,
            aligned=False,
            method="drift",
        )

    return AlignmentResult(
        offset_s=idx * (_HOP_LEN / float(ALIGN_SAMPLE_RATE)),
        confidence=peak_corr,
        peak_z=peak_z,
        aligned=True,
        method="correlation",
    )


def mux_studio_audio(
    visual_clip: str | Path,
    studio_audio: str | Path,
    out_clip: str | Path,
    *,
    hint_offset_s: float | None = None,
) -> AlignmentResult:
    """
    Align and mux studio audio onto `visual_clip`'s video stream without
    re-encoding video (`-map 0:v:0 -map 1:a:0 -c:v copy`).

    Leaves `out_clip` untouched and returns the unaligned result when
    alignment is not confirmed.
    """
    visual_path = Path(visual_clip)
    studio_path = Path(studio_audio)
    out_path = Path(out_clip)

    alignment = align_studio_audio(visual_path, studio_path, hint_offset_s=hint_offset_s)
    if not alignment.aligned:
        return alignment

    target_dur = encoding._probe_duration(str(visual_path))
    if target_dur is None or target_dur <= 0:
        raise RuntimeError(f"Could not probe visual clip duration for {visual_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    start_s = max(0.0, alignment.offset_s)
    af_chain = ",".join([
        f"aresample={_AUDIO_SAMPLE_RATE}:first_pts=0",
        f"aformat=sample_fmts=fltp:sample_rates={_AUDIO_SAMPLE_RATE}:channel_layouts=stereo",
        "apad",
        f"atrim=0:{target_dur:.3f}",
        "asetpts=PTS-STARTPTS",
    ])

    tmp_out = out_path.with_name(f".{out_path.name}.{os.getpid()}.{threading.get_ident()}.tmp.mp4")
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-i", str(visual_path),
        "-ss", f"{start_s:.3f}", "-t", f"{target_dur + 0.5:.3f}", "-i", str(studio_path),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy",
        "-af", af_chain,
        "-c:a", "aac", "-ar", str(_AUDIO_SAMPLE_RATE), "-ac", "2", "-b:a", "192k",
        "-shortest",
        "-movflags", "+faststart",
        str(tmp_out),
    ]
    try:
        res = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"ffmpeg studio audio mux failed (exit {res.returncode}): {res.stderr[-400:]}"
            )
        probed_dur = encoding._probe_duration(str(tmp_out))
        if probed_dur is None or not encoding._audio_covers_clip(str(tmp_out), probed_dur):
            raise RuntimeError(f"Muxed studio clip failed audio coverage check: {tmp_out}")
        os.replace(tmp_out, out_path)
        encoding._forget_duration(str(out_path))
    finally:
        tmp_out.unlink(missing_ok=True)

    return alignment


def pair_clip_with_studio_audio(
    song: dict,
    visual_clip: str | Path,
    out_clip: str | Path,
    *,
    offline: bool = False,
    cache_dir: str | Path | None = None,
    hint_offset_s: float | None = None,
) -> str:
    """
    Fail-soft entry point for pipeline clip preparation.

    Resolves and caches studio audio for `song`, aligns and muxes it onto
    `visual_clip` at `out_clip`, and returns `str(out_clip)`. On any failure,
    unconfirmed alignment, or offline cache miss, logs a message and returns
    `str(visual_clip)`.
    """
    visual_str = str(visual_clip)
    rank = song.get("rank", "?")
    title = song.get("title") or song.get("_raw_title") or ""

    audio_url = resolve_studio_audio_url(song, offline=offline, cache_dir=cache_dir)
    if not audio_url:
        reason = "offline with no cached studio audio" if offline else "no studio audio match found"
        encoding._log(f"  [rank {rank}] Studio audio skipped ({reason}); keeping original clip audio.")
        return visual_str

    studio_path = download_studio_audio(audio_url, offline=offline, cache_dir=cache_dir)
    if studio_path is None:
        reason = "offline cache miss" if offline else "download failed"
        encoding._log(
            f"  [rank {rank}] WARNING: Studio audio unavailable for {title!r} ({reason}); "
            "keeping original clip audio."
        )
        return visual_str

    try:
        alignment = mux_studio_audio(
            visual_clip,
            studio_path,
            out_clip,
            hint_offset_s=hint_offset_s,
        )
    except Exception as err:
        if shutdown.requested():
            raise
        encoding._log(
            f"  [rank {rank}] WARNING: Studio audio pairing failed for {title!r} ({err}); "
            "keeping original clip audio."
        )
        return visual_str

    if not alignment.aligned:
        encoding._log(
            f"  [rank {rank}] Studio audio alignment rejected for {title!r} "
            f"({alignment.method}, corr={alignment.confidence:.2f}, z={alignment.peak_z:.1f}); "
            "keeping original clip audio."
        )
        return visual_str

    if not song.get("audio_url"):
        song["audio_url"] = audio_url

    encoding._log(
        f"  [rank {rank}] Paired studio audio "
        f"(aligned @{alignment.offset_s:.2f}s, corr={alignment.confidence:.2f}, z={alignment.peak_z:.1f})"
    )
    return str(out_clip)
