"""
Per-clip loudness leveling for the final audio mix.

Each clip slice is measured once with EBU R128 (integrated loudness and
4x oversampled true peak, ffmpeg ebur128) and brought to TARGET_LUFS by
one linear gain. Only when that gain would lift the true peak above
TRUE_PEAK_DBTP does a lookahead limiter run, at 4x the sample rate so it
holds true peaks and not only sample peaks. The limiter touches the short
peaks alone, so the clip keeps its dynamics and does not pump.

Lossy encoding can lift a limited peak past the ceiling, so the mix is
checked again after the final codec with frame_true_peaks.
"""

import re
import subprocess
import threading
from dataclasses import dataclass

from render import segment_cache

TARGET_LUFS = -14.0
TRUE_PEAK_DBTP = -1.0
MIX_SAMPLE_RATE = 48000
MIX_AUDIO_FORMAT = f"aformat=sample_fmts=fltp:sample_rates={MIX_SAMPLE_RATE}:channel_layouts=stereo"

# ebur128 reports -70 LUFS when every block falls under the absolute gate.
_SILENT_LUFS = -70.0
_OVERSAMPLE = 4
_LIMITER_ATTACK_MS = 1
_LIMITER_RELEASE_MS = 50
_FRAME_S = 0.1
# The ebur128 frame log rounds peaks to 0.1 dB.
_LOG_ROUNDING_DB = 0.05
_FRAME_LOG = re.compile(r"\bt:\s*([\d.]+)\s.*FTPK:\s*(.*?)\s*dBFS")

_lock = threading.Lock()
_measured: dict[tuple[str, str], "Loudness | None"] = {}


@dataclass(frozen=True)
class Loudness:
    integrated: float
    true_peak: float


def _parse_summary(stderr: str) -> Loudness | None:
    summary = stderr[stderr.rfind("Summary:"):]
    integrated = re.search(r"I:\s*(-?[\d.]+) LUFS", summary)
    peak = re.search(r"Peak:\s*(-?[\d.]+|-inf) dBFS", summary)
    if not integrated or not peak:
        return None
    return Loudness(float(integrated.group(1)), float(peak.group(1)))


def slice_chain(start_sample: int, end_sample: int) -> str:
    """Filters that cut samples `start_sample`..`end_sample` of a clip as the mix plays them."""
    # first_pts=0 anchors sample 0 to container time 0 when a raw clip's
    # audio stream starts past 0; apad fills clips whose audio ends early.
    return (
        f"aresample={MIX_SAMPLE_RATE}:first_pts=0,"
        f"{MIX_AUDIO_FORMAT},apad,atrim=start_sample={start_sample}:end_sample={end_sample},"
        f"asetpts=PTS-STARTPTS"
    )


def measure(path, decode_chain: str) -> Loudness | None:
    """
    Loudness of `path`'s audio after `decode_chain`, the filters that cut the
    slice the mix plays. Memoized per clip bytes and chain; an unreadable
    clip returns None.
    """
    try:
        memo_key = (segment_cache.file_digest(path), decode_chain)
    except OSError:
        return None
    with _lock:
        if memo_key in _measured:
            return _measured[memo_key]
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-vn",
         "-af", f"{decode_chain},ebur128=peak=true:framelog=quiet", "-f", "null", "-"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    loudness = _parse_summary(result.stderr) if result.returncode == 0 else None
    with _lock:
        _measured[memo_key] = loudness
    return loudness


def frame_true_peaks(path, encode_args: list[str], encoded_path) -> list[tuple[float, float, float]] | None:
    """
    Encode `path` with `encode_args` to `encoded_path`, decode it, and return
    (start, end, peak) for each 100 ms frame: start and end in seconds, peak
    the highest true peak the rounded log allows, in dBTP. A mix that cannot
    be encoded or read returns None.
    """
    encoded = subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", path, *encode_args, encoded_path],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if encoded.returncode != 0:
        return None
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-v", "verbose", "-i", encoded_path, "-vn",
         "-af", "ebur128=peak=true:framelog=verbose", "-f", "null", "-"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if result.returncode != 0:
        return None
    frames = []
    for end, peaks in _FRAME_LOG.findall(result.stderr):
        peak = max(float(value) for value in peaks.split())
        frames.append((float(end) - _FRAME_S, float(end), peak + _LOG_ROUNDING_DB))
    return frames


def leveled_true_peak(loudness: Loudness, ceiling_dbtp: float = TRUE_PEAK_DBTP) -> float:
    """True peak of a measured slice after leveling, before any encode."""
    return min(loudness.true_peak + TARGET_LUFS - loudness.integrated, ceiling_dbtp)


def leveling_filters(loudness: Loudness | None, sample_rate: int = MIX_SAMPLE_RATE,
                     ceiling_dbtp: float = TRUE_PEAK_DBTP) -> list[str]:
    """
    Filters that bring a measured slice to the target with its true peak at
    or under `ceiling_dbtp`. Silent or unmeasured slices keep their level.
    """
    if loudness is None or loudness.integrated <= _SILENT_LUFS:
        return []
    gain_db = TARGET_LUFS - loudness.integrated
    filters = [f"volume={gain_db:.2f}dB"]
    if loudness.true_peak + gain_db > ceiling_dbtp:
        ceiling = 10 ** (ceiling_dbtp / 20)
        filters += [
            f"aresample={sample_rate * _OVERSAMPLE}",
            f"alimiter=limit={ceiling:.6f}:attack={_LIMITER_ATTACK_MS}:release={_LIMITER_RELEASE_MS}"
            ":level=false:latency=true",
            f"aresample={sample_rate},aformat=sample_fmts=fltp:channel_layouts=stereo",
        ]
    return filters
