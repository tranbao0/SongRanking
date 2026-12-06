"""
Local YAMNet ONNX semantic audio classifier for song-section gating and
chorus window scoring.

Evaluates 16 kHz mono waveforms with a cached CPU ONNX Runtime session,
slicing outputs to complete 0.96 s frames (0.48 s hop) to compute per-frame
music, vocal, speech, sound-effect, and instrumental score probabilities.
"""

# The downloaded yamnet.onnx model is exported from Google LLC's YAMNet
# (Apache-2.0) with the AudioSet ontology (CC BY 4.0).

from __future__ import annotations

import array
import hashlib
import math
import os
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import requests

from shared import config, shutdown


ENABLED = True

SAMPLE_RATE = 16000
FRAME_WINDOW_SAMPLES = 15360
FRAME_HOP_SAMPLES = 7680
FRAME_WIN_S = 0.96
FRAME_HOP_S = 0.48

MODEL_SOURCES: tuple[tuple[str, str], ...] = (
    (
        "https://huggingface.co/audiomagic/yamnet-onnx/resolve/f25b741c2f0bdc6d7e6db24b5fddda23347dbafd/yamnet.onnx",
        "d3835ffbbd4a1bb3e777f0ca217b5007907f5171dd5d17c4236b95b2af8f908e",
    ),
    (
        "https://huggingface.co/mydubber-org/yamnet-onnx/resolve/fc1697c7001385c7aead5a7411cf0474a4812a5d/yamnet.onnx",
        "844ee869ca5426d12c6aa1876280c40099487bda74827da1ccbeeaffbe7143dd",
    ),
)
EXPECTED_SHA256S = frozenset(sha for _, sha in MODEL_SOURCES)

# 0-based AudioSet class indices from yamnet_class_map.csv.
SONG_MUSIC_INDICES = (
    132, 211, 212, 214, 219, 221, 222, 234, 235, 238, 239, 240, 255, 260, 269,
)
VOCAL_INDICES = (24, 25, 27, 29, 30, 31, 249, 250)
SCORE_INSTR_INDICES = (
    133, 147, 148, 149, 179, 186, 187, 188, 189, 232, 241, 248, 262, 263, 265,
)
SPEECH_CORE_INDICES = (0, 1, 2, 3, 4)
ACTING_EXTRA_INDICES = (
    6, 7, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20, 23, 36, 39, 61, 62, 63, 64, 65,
)
SPEECH_INDICES = SPEECH_CORE_INDICES + ACTING_EXTRA_INDICES
MOVIE_SFX_INDICES = (
    46, 48,
    *range(277, 294),
    *range(294, 348),
    348, 349, 351, 352, 353,
    378, 382, 383, 384, 385, 386, 389, 390, 391, 393, 394, 395, 400, 410, 411,
    420, 421, 424, 426, 427, 428, 430, 435, 436, 437,
    453, 454, 460, 461, 463, 464, 465, 466, 467, 468, 469,
    470, 471, 472, 473, 474, 475, 476, 477, 478, 493,
    494, 498, 507, 508, 509, 514, 515, 518, 519,
)

# Semantic gate thresholds for clip verification and window selection.
_SEM_MUSIC_MEAN_MIN = 0.72
_SEM_WORST_2S_MUSIC_MIN = 0.48
_SEM_NON_SONG_RATIO_MAX = 0.15
_SEM_MAX_BAD_RUN = 2
_SEM_SPEECH_MEAN_MAX = 0.12
_SEM_SPEECH_DOM_MAX = 1
_SEM_SFX_DOM_MAX = 1

_download_lock = threading.Lock()
_session_lock = threading.Lock()
_session = None
_session_model_path: Path | None = None


class _DownloadInterrupted(RuntimeError):
    pass


@dataclass(frozen=True)
class YamnetProfile:
    duration: float
    music: tuple[float, ...]
    vocal: tuple[float, ...]
    speech: tuple[float, ...]
    sfx: tuple[float, ...]
    score_instr: tuple[float, ...]
    track_vocal_p90: float


@dataclass(frozen=True)
class SemanticWindowMetrics:
    n_frames: int
    music_mean: float
    music_p20: float
    worst_2s_music: float
    vocal_mean: float
    vocal_p80: float
    speech_mean: float
    speech_max: float
    sfx_mean: float
    sfx_max: float
    score_instr_mean: float
    non_song_ratio: float
    max_bad_run: int
    speech_dom_frames: int
    sfx_dom_frames: int


def is_enabled() -> bool:
    return bool(ENABLED)


def reset_session() -> None:
    global _session, _session_model_path
    with _session_lock:
        _session = None
        _session_model_path = None


def _file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def ensure_yamnet_model(model_path: Path | None = None, timeout: float = 30.0) -> Path:
    """Return a SHA-256 verified local yamnet.onnx path, downloading on cache miss."""
    target = Path(model_path) if model_path is not None else config.yamnet_model_path()
    with _download_lock:
        if target.is_file() and _file_sha256(target) in EXPECTED_SHA256S:
            return target
        if shutdown.requested():
            raise RuntimeError("Interrupted by user")

        target.parent.mkdir(parents=True, exist_ok=True)
        errors: list[str] = []

        for url, expected_sha in MODEL_SOURCES:
            if shutdown.requested():
                raise RuntimeError("Interrupted by user")

            fd, tmp_name = tempfile.mkstemp(
                prefix=".yamnet.", suffix=".tmp", dir=str(target.parent),
            )
            tmp_path = Path(tmp_name)
            committed = False
            try:
                hasher = hashlib.sha256()
                with os.fdopen(fd, "wb") as tmp_file:
                    with requests.get(url, stream=True, timeout=timeout) as response:
                        response.raise_for_status()
                        for chunk in response.iter_content(chunk_size=65536):
                            if shutdown.requested():
                                raise _DownloadInterrupted("Interrupted by user")
                            if chunk:
                                tmp_file.write(chunk)
                                hasher.update(chunk)

                digest = hasher.hexdigest()
                if digest != expected_sha:
                    raise ValueError(
                        f"checksum mismatch: got {digest}, expected {expected_sha}"
                    )
                os.replace(tmp_path, target)
                committed = True
                return target
            except _DownloadInterrupted:
                raise
            except Exception as exc:
                errors.append(f"{url}: {exc}")
            finally:
                if not committed and tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass

        detail = "; ".join(errors) if errors else "no model sources configured"
        raise RuntimeError(f"Failed to download yamnet.onnx: {detail}")


def _get_session(model_path: Path | None = None):
    global _session, _session_model_path
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "onnxruntime is required for semantic audio checks; run: pip install -r requirements.txt"
        ) from exc

    resolved = ensure_yamnet_model(model_path).resolve()
    with _session_lock:
        if _session is None or _session_model_path != resolved:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            _session = ort.InferenceSession(
                str(resolved),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            _session_model_path = resolved
        return _session


def complete_frame_count(num_samples: int) -> int:
    """Return the number of unpadded 0.96 s YAMNet frames covered by `num_samples`."""
    if num_samples <= 0:
        return 0
    if num_samples < FRAME_WINDOW_SAMPLES:
        return 1
    return (num_samples - FRAME_WINDOW_SAMPLES) // FRAME_HOP_SAMPLES + 1


def _percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * fraction
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(ordered[lo])
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo))


def build_profile_from_probs(probs, duration: float) -> YamnetProfile:
    """Aggregate 521-class per-frame probabilities into a YamnetProfile."""
    n = len(probs)
    if n == 0:
        return YamnetProfile(
            duration=float(duration),
            music=(),
            vocal=(),
            speech=(),
            sfx=(),
            score_instr=(),
            track_vocal_p90=0.0,
        )

    if hasattr(probs, "ndim") and probs.ndim == 2:
        music = tuple(float(v) for v in probs[:, SONG_MUSIC_INDICES].max(axis=1).tolist())
        vocal = tuple(float(v) for v in probs[:, VOCAL_INDICES].max(axis=1).tolist())
        speech = tuple(float(v) for v in probs[:, SPEECH_INDICES].max(axis=1).tolist())
        sfx = tuple(float(v) for v in probs[:, MOVIE_SFX_INDICES].max(axis=1).tolist())
        score_instr = tuple(float(v) for v in probs[:, SCORE_INSTR_INDICES].max(axis=1).tolist())
    else:
        music = tuple(float(max(row[i] for i in SONG_MUSIC_INDICES)) for row in probs)
        vocal = tuple(float(max(row[i] for i in VOCAL_INDICES)) for row in probs)
        speech = tuple(float(max(row[i] for i in SPEECH_INDICES)) for row in probs)
        sfx = tuple(float(max(row[i] for i in MOVIE_SFX_INDICES)) for row in probs)
        score_instr = tuple(float(max(row[i] for i in SCORE_INSTR_INDICES)) for row in probs)

    music_vocals = [vocal[f] for f in range(n) if music[f] >= 0.45]
    vocal_pool = music_vocals if len(music_vocals) >= 5 else vocal
    track_vocal_p90 = _percentile(vocal_pool, 0.90) if vocal_pool else 0.0

    return YamnetProfile(
        duration=float(duration),
        music=music,
        vocal=vocal,
        speech=speech,
        sfx=sfx,
        score_instr=score_instr,
        track_vocal_p90=track_vocal_p90,
    )


def _to_float32_waveform(samples):
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "onnxruntime is required for semantic audio checks; run: pip install -r requirements.txt"
        ) from exc

    if isinstance(samples, array.array) and samples.typecode == "h":
        wave = np.asarray(samples, dtype=np.float32) / 32768.0
    elif isinstance(samples, (bytes, bytearray)):
        wave = np.frombuffer(samples, dtype=np.int16).astype(np.float32) / 32768.0
    elif isinstance(samples, memoryview) and samples.format == "h":
        wave = np.asarray(samples, dtype=np.float32) / 32768.0
    else:
        raw = np.asarray(samples)
        if raw.dtype == np.int16:
            wave = raw.astype(np.float32) / 32768.0
        else:
            wave = np.asarray(raw, dtype=np.float32)
    return np.ascontiguousarray(wave.reshape(-1), dtype=np.float32)


def analyze_pcm(
    samples,
    sample_rate: int = SAMPLE_RATE,
    model_path: Path | None = None,
) -> YamnetProfile:
    """Classify 16 kHz mono PCM samples into a YamnetProfile."""
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE} Hz PCM, got {sample_rate} Hz")

    if isinstance(samples, (array.array, bytes, bytearray, list, tuple)) and len(samples) == 0:
        return YamnetProfile(
            duration=0.0,
            music=(),
            vocal=(),
            speech=(),
            sfx=(),
            score_instr=(),
            track_vocal_p90=0.0,
        )

    wave = _to_float32_waveform(samples)
    if len(wave) == 0:
        return YamnetProfile(
            duration=0.0,
            music=(),
            vocal=(),
            speech=(),
            sfx=(),
            score_instr=(),
            track_vocal_p90=0.0,
        )

    session = _get_session(model_path=model_path)
    n_complete = complete_frame_count(len(wave))
    probs = session.run(["output_0"], {"waveform": wave})[0][:n_complete]
    return build_profile_from_probs(probs, duration=len(wave) / float(sample_rate))


def window_frame_slice(profile: YamnetProfile, start: float, duration: float) -> tuple[int, int]:
    """Return the half-open frame slice covering `[start, start + duration]`."""
    n = len(profile.music)
    if n == 0:
        return 0, 0
    i0 = max(0, int(round(start / FRAME_HOP_S)))
    i1 = min(n, int(math.floor((start + duration - FRAME_WIN_S + 0.05) / FRAME_HOP_S)) + 1)
    i0 = min(i0, n - 1)
    i1 = min(n, max(i1, i0 + 1))
    return i0, i1


def measure_semantic_window(
    profile: YamnetProfile,
    start: float,
    duration: float,
) -> SemanticWindowMetrics | None:
    """Compute semantic summary metrics across `[start, start + duration]`."""
    if not profile.music:
        return None

    i0, i1 = window_frame_slice(profile, start, duration)
    music = profile.music[i0:i1]
    vocal = profile.vocal[i0:i1]
    speech = profile.speech[i0:i1]
    sfx = profile.sfx[i0:i1]
    score_instr = profile.score_instr[i0:i1]
    n_frames = len(music)

    music_mean = sum(music) / n_frames
    music_p20 = _percentile(music, 0.20)
    if n_frames >= 4:
        worst_2s_music = min(
            sum(music[idx : idx + 4]) / 4.0 for idx in range(n_frames - 3)
        )
    else:
        worst_2s_music = music_mean

    vocal_mean = sum(vocal) / n_frames
    vocal_p80 = _percentile(vocal, 0.80)
    speech_mean = sum(speech) / n_frames
    speech_max = max(speech)
    sfx_mean = sum(sfx) / n_frames
    sfx_max = max(sfx)
    score_instr_mean = sum(score_instr) / n_frames

    speech_dom_frames = 0
    sfx_dom_frames = 0
    bad_frames = 0
    max_bad_run = 0
    cur_bad_run = 0

    for idx in range(n_frames):
        m = music[idx]
        sp = speech[idx]
        sf = sfx[idx]
        speech_dom = sp >= 0.35 and sp > m * 0.85
        sfx_dom = sf >= 0.35 and sf > m * 0.85
        if speech_dom:
            speech_dom_frames += 1
        if sfx_dom:
            sfx_dom_frames += 1
        if m < 0.45 or speech_dom or sfx_dom:
            bad_frames += 1
            cur_bad_run += 1
            if cur_bad_run > max_bad_run:
                max_bad_run = cur_bad_run
        else:
            cur_bad_run = 0

    return SemanticWindowMetrics(
        n_frames=n_frames,
        music_mean=music_mean,
        music_p20=music_p20,
        worst_2s_music=worst_2s_music,
        vocal_mean=vocal_mean,
        vocal_p80=vocal_p80,
        speech_mean=speech_mean,
        speech_max=speech_max,
        sfx_mean=sfx_mean,
        sfx_max=sfx_max,
        score_instr_mean=score_instr_mean,
        non_song_ratio=bad_frames / n_frames,
        max_bad_run=max_bad_run,
        speech_dom_frames=speech_dom_frames,
        sfx_dom_frames=sfx_dom_frames,
    )


def semantic_gate_reasons(
    metrics: SemanticWindowMetrics,
    track_vocal_p90: float | None = None,
    *,
    allow_low_vocal: bool = False,
) -> list[str]:
    """Return failure reasons when a window fails semantic music or vocal checks."""
    reasons: list[str] = []
    if metrics.music_mean < _SEM_MUSIC_MEAN_MIN:
        reasons.append(f"sem_low_music({metrics.music_mean:.2f})")
    if metrics.worst_2s_music < _SEM_WORST_2S_MUSIC_MIN:
        reasons.append(f"sem_drop_2s({metrics.worst_2s_music:.2f})")
    if metrics.non_song_ratio > _SEM_NON_SONG_RATIO_MAX:
        reasons.append(f"sem_non_song({metrics.non_song_ratio:.2f})")
    if metrics.max_bad_run > _SEM_MAX_BAD_RUN:
        reasons.append(f"sem_non_song_run({metrics.max_bad_run}f)")
    if metrics.speech_mean > _SEM_SPEECH_MEAN_MAX:
        reasons.append(f"sem_speech({metrics.speech_mean:.2f})")
    if metrics.speech_dom_frames > _SEM_SPEECH_DOM_MAX:
        reasons.append(f"sem_speech_dom({metrics.speech_dom_frames}f)")
    if metrics.sfx_dom_frames > _SEM_SFX_DOM_MAX:
        reasons.append(f"sem_sfx({metrics.sfx_dom_frames}f)")
    if (
        not allow_low_vocal
        and track_vocal_p90 is not None
        and track_vocal_p90 >= 0.020
        and metrics.vocal_mean < 0.20 * track_vocal_p90
        and metrics.vocal_p80 < 0.35 * track_vocal_p90
    ):
        reasons.append(
            f"non_vocal_score(voc={metrics.vocal_mean:.3f} vs p90={track_vocal_p90:.3f})"
        )
    return reasons


def score_semantic_window(
    metrics: SemanticWindowMetrics,
    track_vocal_p90: float,
) -> float:
    """Compute a semantic quality score favoring sustained vocal song sections."""
    voc_bonus = (
        min(1.5, metrics.vocal_mean / track_vocal_p90) * 4.0
        if track_vocal_p90 >= 0.015
        else 0.0
    )
    score_penalty = (
        metrics.score_instr_mean * 3.0
        if (track_vocal_p90 >= 0.020 and metrics.vocal_mean < track_vocal_p90 * 0.4)
        else 0.0
    )
    return (
        metrics.music_mean * 6.0
        + metrics.worst_2s_music * 4.0
        + voc_bonus
        - metrics.speech_mean * 12.0
        - metrics.sfx_mean * 12.0
        - score_penalty
    )
