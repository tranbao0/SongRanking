"""
Studio-audio pairing for low-fidelity visual uploads (dance practices,
choreography clips, arena tours, and live concert recordings).

Resolves a studio audio track from a song-group sibling URL or a cached
YouTube Topic / Official Audio search, caches the audio-only M4A under
assets/clips/audio/studio_<id>.m4a, aligns it against the visual clip via
8 kHz multi-band log-RMS and onset-flux cross-correlation (falling back to
the studio track's best chorus window when confidence is weak), and muxes
the clean studio audio onto the original HD video stream.
"""

from __future__ import annotations

import array
import json
import math
import os
import re
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from render import encoding, song_section
from shared import config, mv_filter, shutdown, ytdlp_throttle
from shared.text_norm import normalize_text
from shared.youtube_api import extract_video_id

AUDIO_CACHE_DIR = config.CLIPS_DIR / "audio"

ALIGN_SAMPLE_RATE = 8000
_FRAME_LEN = 512
_HOP_LEN = 160
_BAND_EDGES_HZ = (
    (60.0, 250.0),
    (250.0, 800.0),
    (800.0, 2000.0),
    (2000.0, 3800.0),
)
MIN_CORRELATION = 0.22
MIN_PEAK_Z = 5.0

_AUDIO_SAMPLE_RATE = 48000
_DEFAULT_CHORUS_FADE_S = 0.35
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

    title_toks = _tokens(song_title)
    cand_title_toks = _tokens(title)
    if title_toks:
        overlap = len(title_toks & cand_title_toks) / len(title_toks)
        score += int(round(overlap * 20))
        if overlap == 0.0:
            score -= 25

    artist_toks = _tokens(artist)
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

    resolved_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="studio_audio_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        out_tmpl = str(tmp_root / "dl.%(ext)s")

        def _clear_tmp() -> None:
            for item in tmp_root.iterdir():
                if item.is_file():
                    item.unlink(missing_ok=True)

        def _downloaded_files() -> list[Path]:
            return [
                p for p in sorted(tmp_root.iterdir())
                if p.is_file() and p.stat().st_size > 0 and not p.name.endswith(".part")
            ]

        def _attempt(extra_args: list[str]) -> subprocess.CompletedProcess:
            _clear_tmp()
            res = ytdlp_throttle.run_attempt(
                *extra_args,
                "--no-playlist",
                "--no-warnings",
                "--format", "bestaudio[ext=m4a]/bestaudio/best",
                "-o", out_tmpl,
                audio_url,
            )
            if res.returncode == 0 and not _downloaded_files():
                return subprocess.CompletedProcess(
                    res.args, 1, res.stdout, res.stderr or "yt-dlp produced no studio audio file",
                )
            return res

        try:
            res, err_kind = ytdlp_throttle.run_with_fallback(_attempt)
        except (OSError, subprocess.SubprocessError):
            return None

        if err_kind is ytdlp_throttle.YtdlpErrorKind.INTERRUPTED or shutdown.requested():
            raise RuntimeError("stopped by user (Ctrl+C)")
        if res.returncode != 0:
            return None

        downloaded = _downloaded_files()
        if not downloaded:
            return None

        tmp_cache = resolved_dir / f".{cache_path.name}.{os.getpid()}.{threading.get_ident()}.tmp.m4a"
        try:
            ff = subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-y",
                    "-i", str(downloaded[0]),
                    "-vn",
                    "-c:a", "aac", "-ar", str(_AUDIO_SAMPLE_RATE), "-ac", "2", "-b:a", "160k",
                    "-movflags", "+faststart",
                    str(tmp_cache),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
            )
            if ff.returncode != 0 or not tmp_cache.is_file() or tmp_cache.stat().st_size <= 0:
                tmp_cache.unlink(missing_ok=True)
                return None
            os.replace(tmp_cache, cache_path)
            return cache_path
        except (OSError, subprocess.SubprocessError):
            tmp_cache.unlink(missing_ok=True)
            return None


def _decode_pcm_8khz(path: str | Path) -> np.ndarray:
    """Decode mono 8 kHz s16le PCM normalized to [-1, 1] float64."""
    result = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", str(path),
            "-af", f"aresample={ALIGN_SAMPLE_RATE}:first_pts=0",
            "-vn", "-ac", "1", "-ar", str(ALIGN_SAMPLE_RATE),
            "-f", "s16le", "pipe:1",
        ],
        capture_output=True,
    )
    if result.returncode != 0:
        stderr = (result.stderr or b"").decode("utf-8", errors="replace")[-300:]
        raise RuntimeError(f"ffmpeg 8 kHz PCM decode failed for {path}: {stderr}")
    usable = len(result.stdout) - (len(result.stdout) % 2)
    pcm = array.array("h")
    pcm.frombytes(result.stdout[:usable])
    return np.asarray(pcm, dtype=np.float64) / 32768.0


def _extract_alignment_features(samples: np.ndarray) -> np.ndarray:
    """
    Extract multi-band log-RMS and positive onset-flux envelopes at 50 Hz
    (20 ms hop) from 8 kHz mono audio. Returns shape (num_channels, num_frames).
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


def pick_studio_chorus_offset(
    studio_audio: str | Path,
    clip_duration: float = 15.0,
) -> float:
    """Pick the studio track's best musical chorus start offset via song_section."""
    profile = song_section.analyze_audio(str(studio_audio))
    if profile is not None:
        window = song_section.pick_best_song_window(profile, clip_duration=clip_duration)
        if window is not None:
            return max(0.0, float(window[0]))
        if profile.duration > clip_duration:
            return max(0.0, (profile.duration - clip_duration) * 0.35)
    dur = encoding._probe_duration(str(studio_audio))
    if dur is not None and dur > clip_duration:
        return max(0.0, (dur - clip_duration) * 0.35)
    return 0.0


def align_studio_audio(
    visual_clip: str | Path,
    studio_audio: str | Path,
    *,
    hint_offset_s: float | None = None,
) -> AlignmentResult:
    """
    Find where `visual_clip` sits inside `studio_audio` using 8 kHz multi-band
    log-RMS and onset-flux cross-correlation.

    Returns `aligned=True` with the exact offset when the correlation peak is
    strong and prominent; otherwise falls back to the studio track's best
    chorus window with `aligned=False`.
    """
    visual_pcm = _decode_pcm_8khz(visual_clip)
    studio_pcm = _decode_pcm_8khz(studio_audio)
    visual_dur = len(visual_pcm) / float(ALIGN_SAMPLE_RATE)

    v_feat = _extract_alignment_features(visual_pcm)
    s_feat = _extract_alignment_features(studio_pcm)
    if v_feat.size == 0 or s_feat.size == 0 or s_feat.shape[1] < v_feat.shape[1]:
        chorus_s = pick_studio_chorus_offset(studio_audio, clip_duration=max(2.0, visual_dur))
        return AlignmentResult(
            offset_s=chorus_s, confidence=0.0, peak_z=0.0,
            aligned=False, method="chorus_fallback",
        )

    n_lags = s_feat.shape[1] - v_feat.shape[1] + 1
    accum = np.zeros(n_lags, dtype=np.float64)
    active_channels = 0
    for ch_idx in range(v_feat.shape[0]):
        ncc = _ncc_single_channel(s_feat[ch_idx], v_feat[ch_idx])
        if ncc is not None:
            accum += ncc
            active_channels += 1

    if active_channels == 0:
        chorus_s = pick_studio_chorus_offset(studio_audio, clip_duration=max(2.0, visual_dur))
        return AlignmentResult(
            offset_s=chorus_s, confidence=0.0, peak_z=0.0,
            aligned=False, method="chorus_fallback",
        )

    score = accum / active_channels
    best_idx = int(np.argmax(score))
    peak_corr = float(score[best_idx])

    if hint_offset_s is not None and n_lags > 1:
        hint_idx = int(round(max(0.0, float(hint_offset_s)) * ALIGN_SAMPLE_RATE / _HOP_LEN))
        near_max = np.flatnonzero(score >= peak_corr - 0.02)
        if len(near_max) > 1:
            best_idx = int(near_max[int(np.argmin(np.abs(near_max - hint_idx)))])
            peak_corr = float(score[best_idx])

    # Compute peak prominence against background frames outside +/- 1.0 s of the peak.
    excl = int(round(ALIGN_SAMPLE_RATE / _HOP_LEN))
    mask = np.ones(n_lags, dtype=bool)
    mask[max(0, best_idx - excl) : min(n_lags, best_idx + excl + 1)] = False
    bg = score[mask]
    if bg.size >= 10:
        bg_med = float(np.median(bg))
        bg_mad = float(np.median(np.abs(bg - bg_med))) * 1.4826
        bg_std = max(bg_mad, float(np.std(bg)) * 0.5, 1e-6)
        peak_z = (peak_corr - bg_med) / bg_std
    else:
        peak_z = 0.0

    if peak_corr >= MIN_CORRELATION and peak_z >= MIN_PEAK_Z:
        offset_s = best_idx * (_HOP_LEN / float(ALIGN_SAMPLE_RATE))
        return AlignmentResult(
            offset_s=offset_s,
            confidence=peak_corr,
            peak_z=peak_z,
            aligned=True,
            method="correlation",
        )

    chorus_s = pick_studio_chorus_offset(studio_audio, clip_duration=max(2.0, visual_dur))
    return AlignmentResult(
        offset_s=chorus_s,
        confidence=peak_corr,
        peak_z=peak_z,
        aligned=False,
        method="chorus_fallback",
    )


def mux_studio_audio(
    visual_clip: str | Path,
    studio_audio: str | Path,
    out_clip: str | Path,
    *,
    offset_s: float | None = None,
    aligned: bool | None = None,
    duration_s: float | None = None,
    fade_duration: float = _DEFAULT_CHORUS_FADE_S,
    normalize_loudness: bool = True,
    hint_offset_s: float | None = None,
) -> AlignmentResult:
    """
    Mux the aligned (or chorus-fallback) studio audio onto `visual_clip`'s
    video stream without re-encoding video (`-map 0:v:0 -map 1:a:0 -c:v copy`).
    """
    visual_path = Path(visual_clip)
    studio_path = Path(studio_audio)
    out_path = Path(out_clip)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    target_dur = duration_s if (duration_s is not None and duration_s > 0) else encoding._probe_duration(str(visual_path))
    if target_dur is None or target_dur <= 0:
        raise RuntimeError(f"Could not probe visual clip duration for {visual_path}")

    if offset_s is None:
        alignment = align_studio_audio(visual_path, studio_path, hint_offset_s=hint_offset_s)
    else:
        is_aligned = True if aligned is None else bool(aligned)
        alignment = AlignmentResult(
            offset_s=max(0.0, float(offset_s)),
            confidence=1.0 if is_aligned else 0.0,
            peak_z=0.0,
            aligned=is_aligned,
            method="correlation" if is_aligned else "chorus_fallback",
        )

    start_s = max(0.0, alignment.offset_s)
    af_parts = [
        f"aresample={_AUDIO_SAMPLE_RATE}:first_pts=0",
        f"aformat=sample_fmts=fltp:sample_rates={_AUDIO_SAMPLE_RATE}:channel_layouts=stereo",
        "apad",
        f"atrim=0:{target_dur:.3f}",
        "asetpts=PTS-STARTPTS",
    ]
    if normalize_loudness:
        af_parts.append("loudnorm=I=-14:TP=-1.5:LRA=11")
        af_parts.append(f"aresample={_AUDIO_SAMPLE_RATE}")
    if not alignment.aligned and fade_duration > 0:
        fade = min(float(fade_duration), target_dur / 4.0)
        fade_out_start = max(0.0, target_dur - fade)
        af_parts.append(f"afade=t=in:st=0:d={fade:.3f}:curve=qsin")
        af_parts.append(f"afade=t=out:st={fade_out_start:.3f}:d={fade:.3f}:curve=qsin")
    af_chain = ",".join(af_parts)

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
    `visual_clip` at `out_clip`, and returns `str(out_clip)`. On any failure
    or offline cache miss, logs a warning and returns `str(visual_clip)`.
    """
    visual_str = str(visual_clip)
    rank = song.get("rank", "?")
    title = song.get("title") or song.get("_raw_title") or ""

    audio_url = resolve_studio_audio_url(song, offline=offline, cache_dir=cache_dir)
    if not audio_url:
        reason = "offline with no cached studio audio" if offline else "no studio audio match found"
        encoding._log(f"  [rank {rank}] Studio audio skipped ({reason}); keeping original clip audio.")
        return visual_str

    if not song.get("audio_url"):
        song["audio_url"] = audio_url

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

    mode_label = (
        f"aligned @{alignment.offset_s:.2f}s (corr={alignment.confidence:.2f}, z={alignment.peak_z:.1f})"
        if alignment.aligned
        else f"chorus fallback @{alignment.offset_s:.2f}s (corr={alignment.confidence:.2f})"
    )
    encoding._log(f"  [rank {rank}] Paired studio audio ({mode_label})")
    return str(out_clip)
