"""
Audio-based song-section analysis for 15-second clip selection and cache
validation.

Decodes mono 16 kHz s16le PCM through ffmpeg to compute 100 ms frame RMS
energy prefix sums for O(1) window queries alongside optional YAMNet
semantic audio classification.
"""

from __future__ import annotations

import array
import math
import os
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Sequence

from render import audio_classifier, loudness


SAMPLE_RATE = 16000
FRAMES_PER_SECOND = 10
FRAME_SAMPLES = SAMPLE_RATE // FRAMES_PER_SECOND
SILENCE_DB = -120.0
_MIN_ENERGY = 1e-12
_SCALE_SQ = 32768.0 * 32768.0

# Track-level musical body floor for computing track p80 loudness.
ACTIVE_TRACK_FLOOR_DB = -45.0

# Track-relative margins applied on top of the clip gate during full-track selection.
_TRACK_MEAN_REL_DB = 10.0
_TRACK_P75_REL_DB = 9.0
_TRACK_MIN2_REL_DB = 12.0
_TRACK_P75_MIN2_DIFF_DB = 12.0
_TRACK_HEAD2_REL_DB = 12.0
_TRACK_HEAD1_REL_DB = 14.0
_TRACK_TAIL3_REL_DB = 11.0
_TRACK_TAIL1_REL_DB = 13.0

# Shared clip gate thresholds used for both selection and cached-clip validation.
_CLIP_P80_MIN_DB = -21.0
_CLIP_MEAN_MIN_DB = -22.0
_CLIP_MIN2_ABS_DB = -28.0
_CLIP_MIN2_DROP_DB = 14.0
_CLIP_HEAD_ABS_DB = -28.0
_CLIP_TAIL1_ABS_DB = -28.0
_CLIP_TAIL1_DROP_DB = 14.0
_CLIP_TAIL3_ABS_DB = -26.0
_CLIP_TAIL3_DROP_DB = 12.0
_CLIP_ACTIVE_RATIO_MIN = 0.75
_CLIP_MAX_DROP_GAP_S = 1.0
_CLIP_SPREAD_MAX_DB = 12.0

_ACTIVE_FRAME_REL_DB = 14.0
_ACTIVE_FRAME_ABS_DB = -38.0
_DROP_FRAME_REL_DB = 12.0
_DROP_FRAME_ABS_DB = -36.0

# Audible floor for quiet music. The quietest real chart clips measure about
# -26 dB mean, while silence and steady noise fall under it or fail the music
# checks.
_AUDIBLE_MEAN_FLOOR_DB = -32.0
_AUDIBLE_MIN2_FLOOR_DB = -38.0


@dataclass(frozen=True)
class AudioProfile:
    duration: float
    frame_energies: tuple[float, ...]
    frame_db: tuple[float, ...]
    prefix_energies: tuple[float, ...]
    track_p80_db: float
    semantic: audio_classifier.YamnetProfile | None = None


@dataclass(frozen=True)
class WindowMetrics:
    start: float
    end: float
    mean_1s: float
    p80_1s: float
    p75_1s: float
    p50_1s: float
    p25_1s: float
    p20_1s: float
    spread_1s: float
    p80_100: float
    min_2s: float
    head_1s: float
    head_2s: float
    tail_1s: float
    tail_3s: float
    active_ratio: float
    max_drop_gap_s: float


@dataclass(frozen=True)
class WindowEvaluation:
    passed: bool
    score: float
    reasons: tuple[str, ...]
    metrics: WindowMetrics


def _sum_squares(chunk) -> float:
    if hasattr(math, "sumprod"):
        return float(math.sumprod(chunk, chunk))
    return float(sum(v * v for v in chunk))


def _energy_to_db(mean_sq: float) -> float:
    if mean_sq <= _MIN_ENERGY:
        return SILENCE_DB
    return 10.0 * math.log10(mean_sq)


def _percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return SILENCE_DB
    ordered = sorted(values)
    idx = (len(ordered) - 1) * fraction
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def decode_audio_pcm(path: str, max_duration: float | None = None) -> array.array:
    """Decode audio from `path` to 16 kHz mono signed 16-bit PCM anchored at container t=0."""
    cmd = ["ffmpeg", "-v", "error", "-i", path]
    if max_duration is not None:
        cmd += ["-t", f"{max_duration:.3f}"]
    cmd += [
        "-af", f"aresample={SAMPLE_RATE}:first_pts=0",
        "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
        "-f", "s16le", "pipe:1",
    ]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        stderr = (result.stderr or b"").decode("utf-8", errors="replace")[-300:]
        raise RuntimeError(f"ffmpeg PCM decode failed for {path}: {stderr}")
    samples = array.array("h")
    usable = len(result.stdout) - (len(result.stdout) % 2)
    samples.frombytes(result.stdout[:usable])
    return samples


def analyze_samples(
    samples: array.array,
    *,
    semantic: audio_classifier.YamnetProfile | None = None,
) -> AudioProfile:
    """Build a 100 ms frame energy profile and prefix-sum table from 16 kHz PCM."""
    view = memoryview(samples)
    frame_count = len(samples) // FRAME_SAMPLES
    denom = FRAME_SAMPLES * _SCALE_SQ

    energies: list[float] = []
    dbs: list[float] = []
    prefix: list[float] = [0.0]
    running = 0.0
    for idx in range(frame_count):
        base = idx * FRAME_SAMPLES
        mean_sq = _sum_squares(view[base : base + FRAME_SAMPLES]) / denom
        energies.append(mean_sq)
        dbs.append(_energy_to_db(mean_sq))
        running += mean_sq
        prefix.append(running)

    active_dbs = [d for d in dbs if d > ACTIVE_TRACK_FLOOR_DB]
    track_p80 = _percentile(active_dbs, 0.80) if active_dbs else SILENCE_DB

    return AudioProfile(
        duration=frame_count / FRAMES_PER_SECOND,
        frame_energies=tuple(energies),
        frame_db=tuple(dbs),
        prefix_energies=tuple(prefix),
        track_p80_db=track_p80,
        semantic=semantic,
    )


def analyze_audio(path: str, max_duration: float | None = None) -> AudioProfile | None:
    """Decode `path` and return its AudioProfile, or None when unreadable."""
    try:
        samples = decode_audio_pcm(path, max_duration=max_duration)
    except (OSError, RuntimeError):
        return None
    if len(samples) < FRAME_SAMPLES * FRAMES_PER_SECOND * 2:
        return None
    semantic = (
        audio_classifier.analyze_pcm(samples, sample_rate=SAMPLE_RATE)
        if audio_classifier.is_enabled()
        else None
    )
    return analyze_samples(samples, semantic=semantic)


def _range_rms_db(prefix: Sequence[float], start_idx: int, end_idx: int) -> float:
    count = end_idx - start_idx
    if count <= 0:
        return SILENCE_DB
    mean_sq = (prefix[end_idx] - prefix[start_idx]) / count
    return _energy_to_db(mean_sq)


def _measure_window(
    profile: AudioProfile,
    start: float,
    clip_duration: float,
    reference_db: float | None = None,
) -> WindowMetrics | None:
    n_frames = len(profile.frame_energies)
    start_idx = max(0, int(round(start * FRAMES_PER_SECOND)))
    win_frames = int(round(clip_duration * FRAMES_PER_SECOND))
    end_idx = min(n_frames, start_idx + win_frames)
    if end_idx - start_idx < FRAMES_PER_SECOND * 2:
        return None

    prefix = profile.prefix_energies
    f100 = profile.frame_db[start_idx:end_idx]

    # Non-overlapping 1.0s sub-windows across the candidate span.
    f1s = [
        _range_rms_db(prefix, idx, idx + FRAMES_PER_SECOND)
        for idx in range(start_idx, end_idx - FRAMES_PER_SECOND + 1, FRAMES_PER_SECOND)
    ]
    if not f1s:
        return None

    # Rolling 2.0s windows at 0.5s hop.
    win_2s_frames = FRAMES_PER_SECOND * 2
    hop_half = FRAMES_PER_SECOND // 2
    w2s = [
        _range_rms_db(prefix, idx, idx + win_2s_frames)
        for idx in range(start_idx, end_idx - win_2s_frames + 1, hop_half)
    ]

    p80_1s = _percentile(f1s, 0.80)
    p75_1s = _percentile(f1s, 0.75)
    p50_1s = _percentile(f1s, 0.50)
    p25_1s = _percentile(f1s, 0.25)
    p20_1s = _percentile(f1s, 0.20)
    mean_1s = sum(f1s) / len(f1s)
    p80_100 = _percentile(f100, 0.80)

    min_2s = min(w2s) if w2s else min(f1s)
    head_1s = _range_rms_db(prefix, start_idx, min(end_idx, start_idx + FRAMES_PER_SECOND))
    head_2s = _range_rms_db(prefix, start_idx, min(end_idx, start_idx + win_2s_frames))
    tail_1s = _range_rms_db(prefix, max(start_idx, end_idx - FRAMES_PER_SECOND), end_idx)
    tail_3s = _range_rms_db(prefix, max(start_idx, end_idx - FRAMES_PER_SECOND * 3), end_idx)

    ref_db = max(p80_100, reference_db) if reference_db is not None else p80_100
    active_thresh = max(_ACTIVE_FRAME_ABS_DB, ref_db - _ACTIVE_FRAME_REL_DB)
    active_ratio = sum(1 for db in f100 if db >= active_thresh) / len(f100)

    drop_thresh = max(_DROP_FRAME_ABS_DB, ref_db - _DROP_FRAME_REL_DB)
    max_gap = 0
    cur_gap = 0
    for db in f100:
        if db < drop_thresh:
            cur_gap += 1
            if cur_gap > max_gap:
                max_gap = cur_gap
        else:
            cur_gap = 0

    return WindowMetrics(
        start=start_idx / FRAMES_PER_SECOND,
        end=end_idx / FRAMES_PER_SECOND,
        mean_1s=mean_1s,
        p80_1s=p80_1s,
        p75_1s=p75_1s,
        p50_1s=p50_1s,
        p25_1s=p25_1s,
        p20_1s=p20_1s,
        spread_1s=p80_1s - p20_1s,
        p80_100=p80_100,
        min_2s=min_2s,
        head_1s=head_1s,
        head_2s=head_2s,
        tail_1s=tail_1s,
        tail_3s=tail_3s,
        active_ratio=active_ratio,
        max_drop_gap_s=max_gap / FRAMES_PER_SECOND,
    )


def _musical_score(metrics: WindowMetrics, track_p80_db: float, track_duration: float) -> float:
    # Favor sustained musical body near the track's p80 loudness with steady
    # continuity and a small tie-breaker for the 20%..75% song body.
    p50_closeness = -abs(track_p80_db - metrics.p50_1s)
    p25_closeness = -abs(track_p80_db - metrics.p25_1s)
    mid_ratio = ((metrics.start + metrics.end) * 0.5) / track_duration if track_duration > 0 else 0.5
    body_bonus = 0.5 if 0.20 <= mid_ratio <= 0.75 else 0.0
    return (
        p50_closeness * 1.2
        + p25_closeness * 0.8
        + metrics.active_ratio * 10.0
        - metrics.max_drop_gap_s * 3.0
        - metrics.spread_1s * 0.25
        + body_bonus
    )


def _probe_container_duration(path: str) -> float | None:
    """Read container duration in seconds via ffprobe, or None if unavailable."""
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                path,
            ],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
    except OSError:
        return None
    if result.returncode != 0:
        return None
    try:
        dur = float(result.stdout.strip().splitlines()[0])
        return dur if dur > 0 else None
    except (ValueError, IndexError):
        return None


def _clip_gate_reasons(metrics: WindowMetrics, *, absolute: bool = True) -> list[str]:
    """
    Evaluate standalone loudness, continuity, and duty-cycle rules.
    `absolute` False skips the fixed level limits and keeps the relative ones.
    """
    reasons: list[str] = []
    if absolute and metrics.p80_1s < _CLIP_P80_MIN_DB:
        reasons.append(f"quiet_p80({metrics.p80_1s:.1f}dB)")
    if absolute and metrics.mean_1s < _CLIP_MEAN_MIN_DB:
        reasons.append(f"quiet_mean({metrics.mean_1s:.1f}dB)")
    if absolute and metrics.min_2s < _CLIP_MIN2_ABS_DB:
        reasons.append(f"low_min2s({metrics.min_2s:.1f}dB)")
    if metrics.p80_1s - metrics.min_2s > _CLIP_MIN2_DROP_DB:
        reasons.append(f"drop_2s({metrics.p80_1s - metrics.min_2s:.1f}dB)")
    if absolute and (metrics.head_1s < _CLIP_HEAD_ABS_DB or metrics.head_2s < _CLIP_HEAD_ABS_DB):
        reasons.append(f"quiet_head({metrics.head_1s:.1f}/{metrics.head_2s:.1f}dB)")
    tail1_low = absolute and metrics.tail_1s < _CLIP_TAIL1_ABS_DB
    if tail1_low or metrics.p80_1s - metrics.tail_1s > _CLIP_TAIL1_DROP_DB:
        reasons.append(f"tail1_drop({metrics.tail_1s:.1f}dB, -{metrics.p80_1s - metrics.tail_1s:.1f}dB)")
    tail3_low = absolute and metrics.tail_3s < _CLIP_TAIL3_ABS_DB
    if tail3_low or metrics.p80_1s - metrics.tail_3s > _CLIP_TAIL3_DROP_DB:
        reasons.append(f"tail3_drop({metrics.tail_3s:.1f}dB, -{metrics.p80_1s - metrics.tail_3s:.1f}dB)")
    if metrics.active_ratio < _CLIP_ACTIVE_RATIO_MIN:
        reasons.append(f"low_active({metrics.active_ratio:.2f})")
    if metrics.max_drop_gap_s > _CLIP_MAX_DROP_GAP_S:
        reasons.append(f"drop_gap({metrics.max_drop_gap_s:.1f}s)")
    if metrics.spread_1s > _CLIP_SPREAD_MAX_DB:
        reasons.append(f"high_spread({metrics.spread_1s:.1f}dB)")
    return reasons


def score_song_window(
    profile: AudioProfile,
    start: float,
    clip_duration: float = 15.0,
    *,
    allow_low_vocal: bool = False,
) -> WindowEvaluation:
    """Evaluate a candidate window against clip-level, track-relative, and semantic gates."""
    metrics = _measure_window(profile, start, clip_duration, reference_db=profile.track_p80_db)
    if metrics is None:
        empty = WindowMetrics(
            start=start, end=start,
            mean_1s=SILENCE_DB, p80_1s=SILENCE_DB, p75_1s=SILENCE_DB,
            p50_1s=SILENCE_DB, p25_1s=SILENCE_DB, p20_1s=SILENCE_DB,
            spread_1s=0.0, p80_100=SILENCE_DB, min_2s=SILENCE_DB,
            head_1s=SILENCE_DB, head_2s=SILENCE_DB,
            tail_1s=SILENCE_DB, tail_3s=SILENCE_DB,
            active_ratio=0.0, max_drop_gap_s=clip_duration,
        )
        return WindowEvaluation(passed=False, score=-1e9, reasons=("too_short",), metrics=empty)

    p80 = profile.track_p80_db
    reasons = _clip_gate_reasons(metrics)

    if metrics.mean_1s < p80 - _TRACK_MEAN_REL_DB:
        reasons.append(f"track_quiet_mean({metrics.mean_1s:.1f}dB vs track {p80:.1f}dB)")
    if metrics.p75_1s < p80 - _TRACK_P75_REL_DB:
        reasons.append(f"track_quiet_p75({metrics.p75_1s:.1f}dB vs track {p80:.1f}dB)")
    if metrics.min_2s < p80 - _TRACK_MIN2_REL_DB:
        reasons.append(f"track_low_min2s({metrics.min_2s:.1f}dB)")
    if metrics.p75_1s - metrics.min_2s > _TRACK_P75_MIN2_DIFF_DB:
        reasons.append(f"internal_drop({metrics.p75_1s - metrics.min_2s:.1f}dB)")
    if metrics.head_2s < p80 - _TRACK_HEAD2_REL_DB:
        reasons.append(f"track_quiet_head2s({metrics.head_2s:.1f}dB)")
    if metrics.head_1s < p80 - _TRACK_HEAD1_REL_DB:
        reasons.append(f"track_quiet_head1s({metrics.head_1s:.1f}dB)")
    if metrics.tail_3s < p80 - _TRACK_TAIL3_REL_DB:
        reasons.append(f"track_quiet_tail3s({metrics.tail_3s:.1f}dB)")
    if metrics.p75_1s - metrics.tail_3s > _TRACK_TAIL3_REL_DB:
        reasons.append(f"track_tail3_drop({metrics.p75_1s - metrics.tail_3s:.1f}dB)")
    if metrics.tail_1s < p80 - _TRACK_TAIL1_REL_DB:
        reasons.append(f"track_quiet_tail1s({metrics.tail_1s:.1f}dB)")
    if metrics.p75_1s - metrics.tail_1s > _TRACK_TAIL1_REL_DB:
        reasons.append(f"track_tail1_drop({metrics.p75_1s - metrics.tail_1s:.1f}dB)")

    score = _musical_score(metrics, p80, profile.duration)
    if profile.semantic is not None:
        sem_metrics = audio_classifier.measure_semantic_window(
            profile.semantic, start, clip_duration,
        )
        if sem_metrics is not None:
            reasons.extend(
                audio_classifier.semantic_gate_reasons(
                    sem_metrics,
                    profile.semantic.track_vocal_p90,
                    allow_low_vocal=allow_low_vocal,
                )
            )
            score += audio_classifier.score_semantic_window(
                sem_metrics,
                profile.semantic.track_vocal_p90,
            )

    return WindowEvaluation(
        passed=len(reasons) == 0,
        score=score,
        reasons=tuple(reasons),
        metrics=metrics,
    )


def _overlaps_any(start: float, end: float, ranges: Sequence[tuple[float, float]]) -> bool:
    return any(start < ex_end - 1e-6 and end > ex_start + 1e-6 for ex_start, ex_end in ranges)


def candidate_window_starts(
    min_start: float,
    last_start: float,
    clip_duration: float,
    excluded_ranges: Sequence[tuple[float, float]] = (),
    step: float = 1.0,
) -> list[float]:
    """Build sorted unique candidate starts combining grid steps and exclusion boundaries."""
    if last_start < min_start - 1e-6:
        return []
    raw: list[float] = []
    t = float(min_start)
    while t <= last_start + 1e-6:
        raw.append(min(t, last_start))
        t += step
    raw.append(float(last_start))
    for ex_start, ex_end in excluded_ranges:
        raw.append(float(ex_end))
        raw.append(float(ex_start) - clip_duration)

    valid = sorted(
        min(max(c, float(min_start)), float(last_start))
        for c in raw
        if min_start - 1e-6 <= c <= last_start + 1e-6
    )
    deduped: list[float] = []
    for c in valid:
        if not deduped or c - deduped[-1] > 1e-6:
            deduped.append(c)
    return deduped


def pick_best_song_window(
    profile: AudioProfile,
    clip_duration: float = 15.0,
    min_start: float = 3.0,
    max_end: float | None = None,
    excluded_ranges: Sequence[tuple[float, float]] = (),
    step: float = 1.0,
    require_pass: bool = False,
    *,
    allow_low_vocal: bool = False,
) -> tuple[float, float] | None:
    """Scan grid and boundary-aligned candidates and pick the best song window."""
    effective_end = profile.duration if max_end is None else min(profile.duration, max_end)
    last_start = effective_end - clip_duration
    if last_start < min_start - 1e-6:
        return None

    best_passing: tuple[float, float, float] | None = None
    best_low_vocal_passing: tuple[float, float, float] | None = None
    best_relaxed: tuple[float, float, float] | None = None
    best_any: tuple[float, float, float] | None = None

    for start in candidate_window_starts(min_start, last_start, clip_duration, excluded_ranges, step=step):
        end = start + clip_duration
        if not _overlaps_any(start, end, excluded_ranges):
            ev = score_song_window(
                profile,
                start,
                clip_duration=clip_duration,
                allow_low_vocal=allow_low_vocal,
            )
            candidate = (ev.score, start, end)
            if ev.passed and (best_passing is None or candidate[0] > best_passing[0]):
                best_passing = candidate
            if not require_pass:
                if (
                    profile.semantic is not None
                    and not allow_low_vocal
                    and not ev.passed
                ):
                    ev_low_vocal = score_song_window(
                        profile,
                        start,
                        clip_duration=clip_duration,
                        allow_low_vocal=True,
                    )
                    if ev_low_vocal.passed:
                        lv_candidate = (ev_low_vocal.score, start, end)
                        if (
                            best_low_vocal_passing is None
                            or lv_candidate[0] > best_low_vocal_passing[0]
                        ):
                            best_low_vocal_passing = lv_candidate
                if (
                    ev.metrics.mean_1s >= _AUDIBLE_MEAN_FLOOR_DB
                    and ev.metrics.min_2s >= _AUDIBLE_MIN2_FLOOR_DB
                    and (best_relaxed is None or candidate[0] > best_relaxed[0])
                ):
                    best_relaxed = candidate
                if best_any is None or candidate[0] > best_any[0]:
                    best_any = candidate

    winner = (
        best_passing
        if require_pass
        else (best_passing or best_low_vocal_passing or best_relaxed or best_any)
    )
    if winner is None:
        return None
    return winner[1], winner[2]


def _evaluate_clip(path: str, duration: float) -> tuple[WindowEvaluation | None, bool]:
    """Run the full gate over `[0 .. min(container_dur, duration)]`; the flag says the music checks ran."""
    try:
        samples = decode_audio_pcm(path, max_duration=duration)
    except (OSError, RuntimeError):
        return None, False
    if len(samples) < FRAME_SAMPLES * FRAMES_PER_SECOND * 2:
        return None, False
    raw_audio_dur = len(samples) / SAMPLE_RATE
    # Classify unpadded PCM so container-tail zero-padding affects only RMS checks.
    sem_profile = (
        audio_classifier.analyze_pcm(samples, sample_rate=SAMPLE_RATE)
        if audio_classifier.is_enabled()
        else None
    )

    container_dur = _probe_container_duration(path)
    if container_dur is not None:
        expected_dur = min(container_dur, duration)
        expected_samples = int(round(expected_dur * SAMPLE_RATE))
        if len(samples) < expected_samples:
            samples.extend([0] * (expected_samples - len(samples)))

    profile = analyze_samples(samples, semantic=sem_profile)
    span = min(profile.duration, duration)
    metrics = _measure_window(profile, 0.0, span, reference_db=None)
    if metrics is None:
        return None, False

    reasons = _clip_gate_reasons(metrics)
    min_container_dur = max(2.0, duration - 0.05)
    min_audio_dur = max(2.0, duration - 0.10)
    if (
        (container_dur is not None and container_dur < min_container_dur)
        or raw_audio_dur < min_audio_dur
        or profile.duration < min_audio_dur
    ):
        reasons.append("short_clip")
    score = _musical_score(metrics, metrics.p80_1s, span)
    sem_metrics = None
    if sem_profile is not None:
        sem_metrics = audio_classifier.measure_semantic_window(
            sem_profile, 0.0, min(raw_audio_dur, duration),
        )
        if sem_metrics is not None:
            reasons.extend(
                audio_classifier.semantic_gate_reasons(sem_metrics, track_vocal_p90=None)
            )
            score += audio_classifier.score_semantic_window(
                sem_metrics,
                sem_profile.track_vocal_p90,
            )
    evaluation = WindowEvaluation(
        passed=len(reasons) == 0,
        score=score,
        reasons=tuple(reasons),
        metrics=metrics,
    )
    return evaluation, sem_metrics is not None


def _fails_level_limits_alone(evaluation: WindowEvaluation, music_checked: bool) -> bool:
    """True when only the fixed level limits reject audible, continuous music."""
    metrics = evaluation.metrics
    return (
        not evaluation.passed
        and music_checked
        and evaluation.reasons == tuple(_clip_gate_reasons(metrics))
        and not _clip_gate_reasons(metrics, absolute=False)
        and metrics.mean_1s >= _AUDIBLE_MEAN_FLOOR_DB
        and metrics.min_2s >= _AUDIBLE_MIN2_FLOOR_DB
    )


def _leveled_evaluation(path: str, duration: float) -> WindowEvaluation | None:
    """Full gate over `path` after the mix's leveling gain and peak limiter, or None when unmeasured."""
    chain = loudness.slice_chain(0, round(duration * loudness.MIX_SAMPLE_RATE))
    filters = loudness.leveling_filters(loudness.measure(path, chain))
    if not filters:
        return None
    with tempfile.TemporaryDirectory(prefix="leveled_clip_") as tmp:
        leveled_path = os.path.join(tmp, "leveled.wav")
        try:
            result = subprocess.run(
                ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", path, "-vn",
                 "-af", ",".join([chain, *filters]), "-c:a", "pcm_f32le", leveled_path],
                capture_output=True,
            )
        except OSError:
            return None
        if result.returncode != 0:
            return None
        return _evaluate_clip(leveled_path, duration)[0]


def evaluate_song_clip(path: str, duration: float = 15.0) -> WindowEvaluation | None:
    """
    Evaluate `[0 .. min(container_dur, duration)]` of a standalone cached clip.
    A clip that fails only the fixed level limits is judged again, in full, at
    the level the final mix plays it. The source file stays unchanged.
    """
    evaluation, music_checked = _evaluate_clip(path, duration)
    if evaluation is None or not _fails_level_limits_alone(evaluation, music_checked):
        return evaluation
    leveled = _leveled_evaluation(path, duration)
    return leveled if leveled is not None and leveled.passed else evaluation


def is_valid_song_clip(path: str, duration: float = 15.0) -> bool:
    """Return True when `[0 .. duration]` of `path` passes continuous song checks."""
    evaluation = evaluate_song_clip(path, duration=duration)
    return bool(evaluation and evaluation.passed)
