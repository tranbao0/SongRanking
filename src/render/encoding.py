"""
Download + encode stage: pulling clips with yt-dlp, burning in overlays with
ffmpeg, and concatenating the final compilation. Kept separate from
pipeline.py so orchestration logic stays decoupled from subprocess and
ffmpeg plumbing.
"""

import concurrent.futures
import functools
import glob
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

try:
    import fcntl
except ImportError:
    fcntl = None

try:
    import msvcrt
except ImportError:
    msvcrt = None

from render import cinema_bars, loudness, segment_cache, song_section
from render import shorts_intro as shorts_intro_mod
from render.overlay import (
    badge_geometry, build_frame_overlay_image, build_overlay_image,
    build_song_filter_complex, build_transition_filter_complex,
    extract_beat_envelope, format_header_date, format_header_month_year,
    is_vertical_stack, landscape_source_crop, render_badge_animation, render_bar_animation,
    vertical_picture_rect,
)
from shared import config, shutdown, ytdlp_throttle
from shared.youtube_api import extract_video_id
from shared.ytdlp_throttle import (
    download_fallback_clients, quality_upgrade_clients,
    attempt_error, cookie_args, run_attempt, run_with_fallback, YtdlpErrorKind,
)

CLIPS_DIR = str(config.CLIPS_DIR)

# Raw clips are cached here permanently, keyed by video ID rather than by
# chart rank (which shifts run to run) - so a song still on the chart next
# time reuses the exact same clip instead of re-downloading it, and reuses
# the exact same window rather than re-rolling heatmap.pick_clip's random
# choice among hot sections (see pipeline.py's _download). Filenames are
# `{video_id}_{height}p.mp4` (legacy `{video_id}.mp4` is still accepted and
# renamed on touch). Never evicted: a 15s clip is small even at thousands
# of songs.
RAW_CACHE_DIR = str(config.RAW_CACHE_DIR)

_print_lock = threading.Lock()
_clip_usage_lock = threading.Lock()


# Floor for raw-clip video height. Below this, ensure_raw_quality retries
# with quality-preserving clients and keeps the taller file if one lands.
# Override with YTDLP_MIN_RAW_HEIGHT; pipeline also passes the style canvas
# height so a 1440p canvas raises the floor automatically. Default 1440
# matches the 2560x1440 style canvas.
def __getattr__(name):
    if name == "DOWNLOAD_ATTEMPT_TIMEOUT":
        return ytdlp_throttle.DOWNLOAD_ATTEMPT_TIMEOUT
    if name == "MIN_RAW_HEIGHT":
        return config.ytdlp_min_raw_height()
    raise AttributeError(name)


_module = sys.modules[__name__]


def _log(msg):
    """Thread-safe print - avoids interleaved/garbled lines when songs process concurrently."""
    with _print_lock:
        print(msg)


def safe_filename(text, max_len=50):
    s = re.sub(r"[^\w]+", "_", text.lower()).strip("_")
    return s[:max_len]


_HW_ENCODE_ARGS = {
    "h264_nvenc": ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "22", "-b:v", "0", "-bf", "0"],
    "h264_qsv":   ["-c:v", "h264_qsv", "-preset", "fast", "-global_quality", "22", "-bf", "0"],
    "h264_amf":   ["-c:v", "h264_amf", "-quality", "speed", "-rc", "cqp", "-qp_i", "22", "-qp_p", "22", "-bf", "0"],
    "h264_videotoolbox": ["-c:v", "h264_videotoolbox", "-q:v", "65", "-bf", "0"],
}
_CPU_ENCODE_ARGS = ["-c:v", "libx264", "-preset", "fast", "-crf", "22", "-bf", "0"]


@dataclass(frozen=True)
class GpuFilters:
    """
    FFmpeg arguments that decode and scale a song clip on one GPU and hand
    CPU frames to the song filter graph, which composites every overlay on
    the CPU. GPU overlay filters blend chroma with point-sampled alpha, so
    text edges would change color.
    """
    encoder: str
    device: tuple   # global args: create the device as "gpu"
    decode: tuple   # input args: decode the clip into device frames
    scale: str      # filter chain template with {w} and {h}: scale on the device, then download


_GPU_BACKENDS = {
    "cuda": GpuFilters(
        "h264_nvenc", ("-init_hw_device", "cuda=gpu"),
        ("-hwaccel", "cuda", "-hwaccel_device", "gpu", "-hwaccel_output_format", "cuda"),
        "scale_cuda=w={w}:h={h}:interp_algo=bicubic:format=yuv420p,hwdownload,format=yuv420p",
    ),
    "qsv": GpuFilters(
        "h264_qsv", ("-init_hw_device", "qsv=gpu"),
        ("-hwaccel", "qsv", "-hwaccel_device", "gpu", "-hwaccel_output_format", "qsv"),
        "scale_qsv=w={w}:h={h}:format=nv12,hwdownload,format=nv12",
    ),
}
# Preference order for "auto": GPU filter backends, then hardware encoders behind CPU filters.
RENDER_BACKENDS = (*_GPU_BACKENDS, *_HW_ENCODE_ARGS)

# A GPU filter backend must reproduce the CPU filter graph within this PSNR
# (dB, worst frame) on the probe clip, both sides lossy. A faithful bicubic
# GPU scale measures about 40; nearest-neighbour scaling drops to 33.
_PROBE_MIN_PSNR = 36.0
_PROBE_TIMEOUT = 60
_probe_results = {}
_probe_lock = threading.Lock()

# Concurrent hardware encode sessions: consumer drivers cap them (some at 3),
# and one hardware encoder saturates before that.
_HW_MAX_WORKERS = 3
_CPU_MAX_WORKERS = 3
# One libx264 encode at 2560x1440 peaks near 1.3 GB RSS before the overlay
# graph and the yuv444p transition pieces; 4 GB leaves room for those.
_CPU_WORKER_MEMORY = 4 * 1024 ** 3


def _encode_args(codec):
    gpu = _GPU_BACKENDS.get(codec)
    return _HW_ENCODE_ARGS.get(gpu.encoder if gpu else codec, _CPU_ENCODE_ARGS)


def detect_render_backend(choice="auto", runner=None):
    """
    Return the render backend for this machine: a GPU filter backend
    ("cuda", "qsv"), a hardware encoder behind CPU filters ("h264_nvenc", ...),
    or None for CPU (libx264 and CPU filters).

    "auto" runs a tiny real encode for each backend in RENDER_BACKENDS order
    and keeps the first that works; a GPU filter backend must also decode on
    the GPU and match the CPU filter graph's pixels. A named choice is probed
    alone and falls back to CPU when it fails. "cpu" probes nothing. Results
    are kept for the process unless `runner` replaces subprocess.run.
    """
    if choice == "cpu":
        return None
    if choice != "auto" and choice not in RENDER_BACKENDS:
        raise ValueError(f"Unknown render backend {choice!r}: use auto, cpu, or {', '.join(RENDER_BACKENDS)}")
    for name in RENDER_BACKENDS if choice == "auto" else (choice,):
        if runner is not None:
            works = _probe_backend(name, runner)
        else:
            with _probe_lock:
                if name not in _probe_results:
                    _probe_results[name] = _probe_backend(name, subprocess.run)
                works = _probe_results[name]
        if works:
            return name
    return None


def _probe_backend(name, run):
    def run_ok(cmd):
        try:
            result = run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                         timeout=_PROBE_TIMEOUT)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return result if result.returncode == 0 else None

    gpu = _GPU_BACKENDS.get(name)
    if gpu is None:
        return run_ok(["ffmpeg", "-hide_banner", "-v", "error", "-f", "lavfi",
                       "-i", "testsrc2=s=320x180:r=30:d=0.2", *_encode_args(name), "-f", "null", "-"]) is not None

    from PIL import Image

    with tempfile.TemporaryDirectory(prefix="render_probe_") as work:
        src, hold, bar = (os.path.join(work, n) for n in ("src.mp4", "hold.png", "bar.png"))
        layer = Image.new("RGBA", (640, 360), (40, 120, 220, 128))
        layer.paste((250, 250, 250, 255), (64, 40, 320, 120))
        layer.save(hold)
        Image.new("RGBA", (640, 80), (255, 200, 0, 200)).save(bar)
        if not run_ok(["ffmpeg", "-hide_banner", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=1",
                       *_CPU_ENCODE_ARGS, "-pix_fmt", "yuv420p", "-y", src]):
            return False
        layout = dict(raw_clip=src, overlay_png=hold, bar_in_mov=bar, bar_out_mov=bar, cw=640, ch=360, fps=30,
                      trim_start=0.0, trim_duration=1.0, total_frames=30, bar_y=280, in_start_frame=2,
                      in_end_frame=8, out_start_frame=20, out_end_frame=26, badge_mov=bar, badge_pos=(0, 0),
                      badge_start_frame=4)
        outs = {}
        for key, codec in (("gpu", name), ("cpu", None)):
            outs[key] = os.path.join(work, f"{key}.mp4")
            if not run_ok(_build_song_video_cmd(codec, **{**layout, "out_path": outs[key]})):
                return False
        compared = run_ok(["ffmpeg", "-hide_banner", "-i", outs["gpu"], "-i", outs["cpu"],
                           "-lavfi", "[0:v][1:v]psnr", "-f", "null", "-"])
    match = compared and re.search(r"PSNR .*?min:(inf|[\d.]+)", compared.stderr)
    return bool(match) and float(match.group(1)) >= _PROBE_MIN_PSNR


def describe_render_backend(codec):
    if codec in _GPU_BACKENDS:
        return (f"GPU render: {codec} decode and scaling, CPU overlays, {_GPU_BACKENDS[codec].encoder}"
                " (per clip falls back to CPU filters, then CPU)")
    if codec:
        return f"Hardware encoder: {codec} with CPU filters (per clip falls back to CPU)"
    return "CPU render: libx264 and CPU filters"


def _available_memory():
    """Bytes of memory free for new processes, or None when the platform does not report it."""
    try:
        with open("/proc/meminfo", encoding="ascii") as meminfo:
            for line in meminfo:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):
        return None


def resolve_encode_workers(requested, codec, cpu_count=None, available_memory=None):
    """
    Concurrent segment encodes: `requested` when given, else sized from the
    backend and CPU cores. libx264 already spreads each encode over every
    core, so CPU workers mostly overlap filter graphs and overlay builds (one
    per 4 cores) and each holds its own frame buffers, so they also stay
    within the available memory (`available_memory` in bytes, read from the
    system when omitted). Hardware backends leave the cores to that work (one
    per 2 cores) and stay under the hardware session limit.
    """
    if requested is not None:
        return max(1, int(requested))
    cores = cpu_count or os.cpu_count() or 1
    if codec is None:
        workers = min(_CPU_MAX_WORKERS, cores // 4)
        memory = available_memory if available_memory is not None else _available_memory()
        if memory is not None:
            workers = min(workers, memory // _CPU_WORKER_MEMORY)
        return max(1, workers)
    return max(1, min(_HW_MAX_WORKERS, cores // 2))


def _fallbacks(codec):
    chain = [codec]
    if codec in _GPU_BACKENDS:
        chain.append(_GPU_BACKENDS[codec].encoder)
    if codec:
        chain.append(None)
    return chain


def _run_ffmpeg(build_cmd, codec, args, error_label):
    """
    Runs an ffmpeg command built by `build_cmd(codec, *args)`. When a
    hardware backend fails on this clip, retries with CPU filters on the same
    hardware encoder, then fully on CPU; an attempt whose command equals the
    previous one is skipped. Shared by every encode_* function
    below so the fallback logic lives in one place. Returns the backend that
    produced the output (None for CPU).
    """
    previous = None
    for attempt in _fallbacks(codec):
        cmd = build_cmd(attempt, *args)
        if cmd == previous:
            continue
        previous = cmd
        result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if result.returncode == 0:
            return attempt
    raise RuntimeError(f"{error_label} failed (ffmpeg exit {result.returncode}): {result.stderr[-500:]}")


def _piece_key(kind, inputs, codec, files):
    """Segment cache key for one encode call's `inputs` (its arguments) under `codec`."""
    params = {k: v for k, v in inputs.items() if k not in ("style", "clips_dir", "out_path", "use_cache", *files)}
    params["codec"] = codec
    params["encode_args"] = _encode_args(codec)
    return segment_cache.piece_key(kind, params, {role: inputs[role] for role in files}, inputs["style"])


# Song and transition pieces carry video only (-an); concatenate_clips builds
# the compilation's single audio track directly from the raw clips.
def _build_song_video_cmd(
    codec, raw_clip, overlay_png, bar_in_mov, bar_out_mov,
    cw, ch, fps, trim_start, trim_duration, total_frames, bar_y,
    in_start_frame, in_end_frame, out_start_frame, out_end_frame,
    out_path, badge_mov=None, badge_pos=None, badge_start_frame=0, badge_end_frame=None,
    style=None, frame_overlay_png=None,
    intro_mov=None, intro_frames=0, video_fade_in_duration=0.0,
    video_fade_out_duration=0.0, narrow_backdrop=False,
):
    gpu = _GPU_BACKENDS.get(codec)
    dec_args = video_decoder_args(raw_clip)
    source_crop = cinema_bars.clip_picture_box(raw_clip)
    if gpu and (
        dec_args
        or is_vertical_stack(style)
        or landscape_source_crop(source_crop, cw, ch) is not None
        or not _fits_canvas(raw_clip, cw, ch)
    ):
        gpu = None
    video_args = _encode_args(codec)
    extra_inputs = ["-i", bar_in_mov, "-i", bar_out_mov]
    if badge_mov:
        extra_inputs += ["-i", badge_mov]
    if frame_overlay_png:
        extra_inputs += ["-i", frame_overlay_png]
    if intro_mov:
        extra_inputs += ["-i", intro_mov]
    start_frame = max(0, round(float(trim_start or 0.0) * fps))
    fg = build_song_filter_complex(
        cw, ch, fps, total_frames, bar_y,
        in_start_frame, in_end_frame, out_start_frame, out_end_frame,
        badge_pos=badge_pos, badge_start_frame=badge_start_frame,
        badge_end_frame=badge_end_frame,
        style=style, has_frame_overlay=bool(frame_overlay_png),
        has_intro_overlay=bool(intro_mov),
        intro_frames=intro_frames,
        video_fade_in_duration=video_fade_in_duration if intro_mov else 0.0,
        video_scale=gpu.scale.format(w=cw, h=ch) if gpu else None,
        source_crop=source_crop,
        narrow_backdrop=narrow_backdrop,
        start_frame=start_frame,
    )
    # Anchor fade-out to the last frame timestamp so the final frame hits pure black.
    last_ts = max(0.0, (int(total_frames) - 1) / float(fps))
    max_fade = last_ts * 0.45
    post_fades = []
    if not intro_mov and video_fade_in_duration and float(video_fade_in_duration) > 0.0:
        fi = min(float(video_fade_in_duration), max_fade)
        if fi > 0.0:
            post_fades.append(f"fade=t=in:st=0:d={fi:.3f}")
    if video_fade_out_duration and float(video_fade_out_duration) > 0.0:
        fo = min(float(video_fade_out_duration), max_fade)
        if fo > 0.0:
            st = math.floor(max(0.0, last_ts - fo) * 1000.0) / 1000.0
            post_fades.append(f"fade=t=out:st={st:.3f}:d={fo:.3f}")
    vout_pad = "[vout]"
    if post_fades:
        fg = f"{fg};\n[vout]{','.join(post_fades)}[vfade]"
        vout_pad = "[vfade]"
    # Decode raw_clip from frame 0 and trim accurately in the filtergraph
    # (`start_frame`) so AV1 clips never rewind to keyframe 0 on `-ss` before `-i`.
    return [
        "ffmpeg",
        *((*gpu.device, *gpu.decode) if gpu else dec_args),
        "-i", raw_clip,
        "-loop", "1", "-t", str(trim_duration), "-i", overlay_png,
        *extra_inputs,
        "-filter_complex", fg,
        "-map", vout_pad, "-an",
        *video_args,
        "-r", str(fps), "-fps_mode", "cfr",
        "-y", out_path,
    ]


def _fits_canvas(path, cw, ch):
    """True when the clip scales to exactly cw x ch upright, so it needs no letterbox or rotation."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height:stream_side_data=rotation", "-of", "json", path],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    try:
        stream = json.loads(result.stdout)["streams"][0]
        width, height = int(stream["width"]), int(stream["height"])
    except (ValueError, KeyError, IndexError, TypeError):
        return False
    rotated = any(side.get("rotation") for side in stream.get("side_data_list", []))
    return width * ch == height * cw and not rotated


# Player-client fallbacks live in shared.ytdlp_throttle (web_embedded after
# the default client rotation). See download_fallback_clients() and
# DOWNLOAD_ATTEMPT_TIMEOUT for the live list and per-attempt ceiling.

# The cookies tier leaves player_client unset so yt-dlp picks from its full
# authenticated client list and recovers full resolution when guest clients fail.


def _probe_duration(path):
    """Always spawns ffprobe. Use _cached_duration for files known to be final."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", path],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    try:
        return float(result.stdout.strip())
    except ValueError:
        return None


# concatenate_clips reads audio across a raw clip's whole window, right up to
# its tail (and edge clips include their bare bookends), so a clip whose
# audio track is drastically shorter than its video - seen on some yt-dlp
# downloads, e.g. a botched video+audio merge where one track truncates
# early - looks fine by _probe_duration (that reads the container's
# overall/video-driven duration) but makes ffmpeg's AAC decoder choke with
# "Decode error rate ... exceeds maximum" the moment a seek goes past
# where the real audio data ends. That's a hard ffmpeg failure, not
# something a later encode step can route around, so it has to be caught
# here instead: at least this much of the clip's own duration must
# actually have audio behind it. Allows some slack (not 1.0) since a
# handful of source clips genuinely end on a few frames of trailing
# silence the container still counts as covered.
_MIN_AUDIO_COVERAGE = 0.9


def _probe_audio_duration(path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a",
         "-show_entries", "stream=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", path],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    try:
        return float(result.stdout.strip().splitlines()[0])
    except (ValueError, IndexError):
        return None


def _audio_covers_clip(path, duration):
    """Whether `path` has a readable video stream and an audio track spanning (most of) `duration`."""
    if probe_height(path) is None:
        return False
    audio_duration = _probe_audio_duration(path)
    if audio_duration is None:
        return False
    return audio_duration >= duration * _MIN_AUDIO_COVERAGE


# A raw clip's duration gets asked for repeatedly once it's on disk: by
# encode_song, then again by each transition segment built against it, and
# again whenever _run_ffmpeg rebuilds a command for its CPU-fallback retry.
# Every one of those is a process spawn (~370ms on the dev machine) for a
# number that can't change, since nothing rewrites a clip after download.
#
# Deliberately not used by download_song: it probes to decide whether an
# attempt produced a usable file at all, and a retry rewrites that same
# path - so it probes uncached and seeds this only once a file is final.
_duration_cache: dict[str, float] = {}
_video_codec_cache: dict[str, str] = {}
_duration_cache_lock = threading.Lock()


@functools.cache
def _has_libaom_av1_decoder() -> bool:
    try:
        res = subprocess.run(
            ["ffmpeg", "-hide_banner", "-decoders"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
    except OSError:
        return False
    return res.returncode == 0 and "libaom-av1" in res.stdout


def _cached_video_codec(path) -> str:
    if not path or not os.path.isfile(path):
        return ""
    with _duration_cache_lock:
        cached = _video_codec_cache.get(path)
    if cached is not None:
        return cached
    try:
        res = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=codec_name",
             "-of", "default=noprint_wrappers=1:nokey=1", path],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        codec_name = res.stdout.strip().splitlines()[0].lower() if res.stdout.strip() else ""
    except (OSError, IndexError):
        codec_name = ""
    if codec_name:
        with _duration_cache_lock:
            _video_codec_cache[path] = codec_name
    return codec_name


def video_decoder_args(path) -> list[str]:
    """Input decoder flags ahead of `-i path`.

    Stream-copied AV1 clips from yt-dlp carry MP4 edit-list pre-roll packets
    marked AV_PKT_FLAG_DISCARD. In FFmpeg 6.1, libdav1d and av1_cuvid leak
    those pre-roll frames inconsistently across thread counts (and libdav1d
    multi-threaded can abort on short transitions), causing visible jumps at
    segment/transition seams. libaom-av1 honours edit-list discard packets
    bit-exactly.
    """
    if _cached_video_codec(path) != "av1":
        return []
    if _has_libaom_av1_decoder():
        return ["-c:v", "libaom-av1"]
    return ["-threads", "1"]


def _cached_duration(path):
    """Duration of a file that won't be rewritten, probed at most once."""
    with _duration_cache_lock:
        cached = _duration_cache.get(path)
    if cached is not None:
        return cached

    duration = _probe_duration(path)
    if duration is not None:
        with _duration_cache_lock:
            _duration_cache[path] = duration
    return duration


def raw_staging_path(video_id: str) -> str:
    """In-progress download target; renamed to `{id}_{height}p.mp4` on commit."""
    return f"{RAW_CACHE_DIR}/{video_id}.download.tmp.mp4"


def raw_named_path(video_id: str, height: int) -> str:
    """Final cache filename including probed height, e.g. `abc123_1080p.mp4`."""
    return f"{RAW_CACHE_DIR}/{video_id}_{int(height)}p.mp4"


def legacy_raw_path(video_id: str) -> str:
    """Pre-height naming (`{id}.mp4`); still accepted and migrated on touch."""
    return f"{RAW_CACHE_DIR}/{video_id}.mp4"


def cached_clip_path(url: str) -> str:
    """
    Staging path for a fresh download of `url`. Final on-disk name includes
    height after commit_raw_clip; use cached_clip() to find an existing file.
    """
    return raw_staging_path(extract_video_id(url))


_RAW_HEIGHT_NAME_RE = re.compile(r"^(.+)_(\d+)p\.mp4$", re.IGNORECASE)


def video_id_from_raw_path(path: str) -> str:
    """Recover the YouTube video id from a raw/staging/legacy filename."""
    base = os.path.basename(path)
    for suffix in (".download.tmp.mp4", ".upgrade.tmp.mp4", ".shift.tmp.mp4"):
        if base.endswith(suffix):
            return base[: -len(suffix)]
    m = _RAW_HEIGHT_NAME_RE.match(base)
    if m:
        return m.group(1)
    if base.lower().endswith(".mp4"):
        return base[:-4]
    return base


def video_id_for_clip(raw_clip: str) -> str:
    """Resolve the YouTube video ID from a watch/short URL or a raw clip path."""
    if not raw_clip:
        return ""
    try:
        return extract_video_id(raw_clip)
    except ValueError:
        return video_id_from_raw_path(raw_clip)


_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def clip_usage_path(raw_cache_dir: str | Path | None = None) -> Path:
    base = RAW_CACHE_DIR if raw_cache_dir is None else raw_cache_dir
    return Path(base) / config.CLIP_USAGE_FILENAME


def read_clip_usage(raw_cache_dir: str | Path | None = None) -> dict[str, str]:
    path = clip_usage_path(raw_cache_dir)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    usage: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key or not isinstance(value, str):
            continue
        if not _ISO_DATE_RE.match(value):
            continue
        try:
            date.fromisoformat(value)
        except ValueError:
            continue
        usage[key] = value
    return usage


def _write_clip_usage(usage: dict[str, str], raw_cache_dir: str | Path | None = None) -> Path:
    path = clip_usage_path(raw_cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False,
        ) as file:
            tmp_path = Path(file.name)
            json.dump(usage, file, indent=2, sort_keys=True)
        os.replace(tmp_path, path)
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
    return path


@contextmanager
def _clip_usage_file_lock(raw_cache_dir: str | Path | None = None):
    lock_path = clip_usage_path(raw_cache_dir).parent / config.CLIP_USAGE_LOCK_FILENAME
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with _clip_usage_lock:
        with open(lock_path, "a+b") as lock_file:
            if fcntl is not None:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            elif msvcrt is not None:
                lock_file.seek(0, os.SEEK_END)
                if lock_file.tell() == 0:
                    lock_file.write(b"\0")
                    lock_file.flush()
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                elif msvcrt is not None:
                    lock_file.seek(0)
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)


def record_clip_usage(
    video_ids,
    used_date: date | str | None = None,
    *,
    raw_cache_dir: str | Path | None = None,
) -> dict[str, str]:
    if used_date is None:
        iso_date = date.today().isoformat()
    elif isinstance(used_date, datetime):
        iso_date = used_date.date().isoformat()
    elif isinstance(used_date, date):
        iso_date = used_date.isoformat()
    elif isinstance(used_date, str):
        if not _ISO_DATE_RE.match(used_date):
            raise ValueError(f"Expected YYYY-MM-DD date string, got: {used_date!r}")
        iso_date = date.fromisoformat(used_date).isoformat()
    else:
        raise TypeError(f"Unsupported used_date type: {type(used_date).__name__}")

    unique_ids = [vid for vid in dict.fromkeys(str(v).strip() for v in video_ids if v is not None) if vid]
    if not unique_ids:
        return read_clip_usage(raw_cache_dir)
    with _clip_usage_file_lock(raw_cache_dir):
        usage = read_clip_usage(raw_cache_dir)
        for vid in unique_ids:
            usage[vid] = iso_date
        _write_clip_usage(usage, raw_cache_dir)
        return usage


def remove_clip_usage_entries(
    video_ids,
    *,
    raw_cache_dir: str | Path | None = None,
) -> dict[str, str]:
    to_remove = {str(v).strip() for v in video_ids if v is not None and str(v).strip()}
    if not to_remove:
        return read_clip_usage(raw_cache_dir)
    with _clip_usage_file_lock(raw_cache_dir):
        usage = read_clip_usage(raw_cache_dir)
        removed = False
        for vid in to_remove:
            if vid in usage:
                del usage[vid]
                removed = True
        if removed:
            _write_clip_usage(usage, raw_cache_dir)
        return usage


def height_from_raw_path(path: str) -> int | None:
    """Height encoded in `{id}_{height}p.mp4`, or None for legacy/staging."""
    m = _RAW_HEIGHT_NAME_RE.match(os.path.basename(path))
    return int(m.group(2)) if m else None


def raw_window_path_for_id(video_id: str) -> str:
    """Stable sidecar keyed by video id (survives height renames)."""
    return f"{RAW_CACHE_DIR}/{video_id}.window"


def raw_window_path(raw_clip: str) -> str:
    """Sidecar for this raw clip's video id (preferred) or legacy beside-file."""
    return raw_window_path_for_id(video_id_from_raw_path(raw_clip))


def write_raw_window(raw_clip: str, start, end) -> None:
    """Persist the section window so a later quality-upgrade can re-fetch it."""
    os.makedirs(RAW_CACHE_DIR, exist_ok=True)
    with open(raw_window_path(raw_clip), "w", encoding="utf-8") as f:
        f.write(f"{start}\n{end}\n")


def read_raw_window(raw_clip: str) -> tuple[str, str] | None:
    """(start, end) written by write_raw_window, or None if missing/corrupt."""
    candidates = [raw_window_path(raw_clip)]
    # Legacy beside-file sidecar.
    beside = f"{raw_clip}.window"
    if beside not in candidates:
        candidates.append(beside)
    for path in candidates:
        if not os.path.exists(path):
            continue
        try:
            with open(path, encoding="utf-8") as f:
                lines = [ln.strip() for ln in f.read().splitlines() if ln.strip()]
            if len(lines) >= 2:
                return lines[0], lines[1]
        except OSError:
            continue
    return None


def probe_height(path: str) -> int | None:
    """Video stream height in pixels, or None if unreadable."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=height",
         "-of", "default=noprint_wrappers=1:nokey=1", path],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    try:
        return int(float(result.stdout.strip().splitlines()[0]))
    except (ValueError, IndexError):
        return None


def list_raw_candidates(video_id: str) -> list[str]:
    """
    On-disk raws for `video_id`, tallest first. Includes `{id}_{h}p.mp4` and
    legacy `{id}.mp4`. Staging/tmp files are ignored.
    """
    if not os.path.isdir(RAW_CACHE_DIR):
        return []
    found: list[str] = []
    legacy = legacy_raw_path(video_id)
    if os.path.exists(legacy):
        found.append(legacy)
    prefix = f"{video_id}_"
    try:
        names = os.listdir(RAW_CACHE_DIR)
    except OSError:
        return found
    for name in names:
        if not name.startswith(prefix):
            continue
        m = _RAW_HEIGHT_NAME_RE.match(name)
        if m and m.group(1) == video_id:
            found.append(f"{RAW_CACHE_DIR}/{name}")

    def sort_key(path: str) -> int:
        named = height_from_raw_path(path)
        if named is not None:
            return named
        return probe_height(path) or 0

    found.sort(key=sort_key, reverse=True)
    return found


def _forget_duration(path: str) -> None:
    with _duration_cache_lock:
        _duration_cache.pop(path, None)
        _video_codec_cache.pop(path, None)


def _remove_raw_variant(path: str) -> None:
    _forget_duration(path)
    targets = [path, f"{path}.window"]
    try:
        targets.extend(glob.glob(f"{glob.escape(path)}.*"))
    except OSError:
        pass
    seen: set[str] = set()
    for target in targets:
        if target in seen:
            continue
        seen.add(target)
        try:
            if os.path.isfile(target) or os.path.islink(target):
                os.remove(target)
        except OSError:
            pass


def remove_orphaned_raw_sidecars(path: str) -> None:
    """Remove video-level cache sidecars once no raw clip variant remains."""
    video_id = video_id_from_raw_path(path)
    if not video_id or list_raw_candidates(video_id):
        return
    targets = (
        raw_window_path_for_id(video_id),
        f"{legacy_raw_path(video_id)}.window",
        os.path.join(RAW_CACHE_DIR, f"{video_id}.quality.json"),
    )
    for target in targets:
        try:
            if os.path.isfile(target) or os.path.islink(target):
                os.remove(target)
        except OSError:
            pass


def commit_raw_clip(src_path: str, video_id: str) -> str:
    """
    Move `src_path` to `{video_id}_{height}p.mp4` and drop other variants for
    the same id so the cache always has one canonical raw per video.
    """
    height = probe_height(src_path)
    if height is None or height <= 0:
        dest = legacy_raw_path(video_id)
    else:
        dest = raw_named_path(video_id, height)

    if os.path.abspath(src_path) != os.path.abspath(dest):
        legacy_beside = f"{src_path}.window"
        if os.path.isfile(legacy_beside):
            if not os.path.exists(raw_window_path_for_id(video_id)):
                saved = read_raw_window(src_path)
                if saved is not None:
                    write_raw_window(src_path, saved[0], saved[1])
            try:
                os.remove(legacy_beside)
            except OSError:
                pass
        # Drop an existing dest first so os.replace can't fail on Windows
        # when replacing across "same name already taken by another handle"
        # edge cases after a prior partial upgrade.
        if os.path.exists(dest) and os.path.abspath(dest) != os.path.abspath(src_path):
            _remove_raw_variant(dest)
        os.makedirs(RAW_CACHE_DIR, exist_ok=True)
        os.replace(src_path, dest)
        _forget_duration(src_path)

    duration = _probe_duration(dest)
    if duration is not None:
        with _duration_cache_lock:
            _duration_cache[dest] = duration

    for other in list_raw_candidates(video_id):
        if os.path.abspath(other) != os.path.abspath(dest):
            _remove_raw_variant(other)
    return dest


def cached_clip(url: str, max_duration: float | None = 15.0) -> str | None:
    """
    The best cached raw clip for `url` if one exists and still probes as a
    real clip, else None. Prefers the tallest `{id}_{height}p.mp4`; migrates
    a legacy `{id}.mp4` into the height-named form on first successful hit.
    """
    video_id = extract_video_id(url)
    for path in list_raw_candidates(video_id):
        duration = _cached_duration(path)
        if duration is None:
            continue
        check_duration = min(duration, max_duration) if max_duration is not None else duration
        if not _audio_covers_clip(path, check_duration):
            continue
        named_h = height_from_raw_path(path)
        probed_h = probe_height(path)
        if probed_h is not None and (named_h is None or named_h != probed_h):
            return commit_raw_clip(path, video_id)
        return path
    return None


# Prefer HLS (m3u8) up to 2160p so ffmpeg section downloads seek cleanly,
# then prefer MP4/M4A when protocol and resolution tie.
DOWNLOAD_FORMAT_SORT = "proto:m3u8,res:2160,ext:mp4:m4a"
_WEB_EMBEDDED_MAX_HEIGHT = 1080


def _download_section(url, dest, window_start, window_end, extra_args, *, seed_duration_for=None):
    """
    One yt-dlp --download-sections attempt into `dest`. Returns a
    CompletedProcess; on "success" that still fails duration/audio
    postchecks, returncode is forced to 1. When seed_duration_for is set
    and the attempt is good, that path's duration memo is updated.
    """
    result = run_attempt(
        "--download-sections", f"*{window_start}-{window_end}",
        "-S", DOWNLOAD_FORMAT_SORT,
        *extra_args,
        "--no-playlist",
        "--force-overwrites",
        "-o", dest,
        url,
    )
    # yt-dlp can exit 0 even when the section download itself produced
    # nothing usable - e.g. a video bucketed into a player-client
    # experiment whose adaptive-format URLs reject the byte-range
    # requests --download-sections relies on. ffmpeg then writes an
    # empty file while yt-dlp still reports success, so exit code
    # alone isn't a reliable success signal - the output has to
    # actually probe as a real clip too.
    if result.returncode == 0:
        duration = _probe_duration(dest)
        if duration is None:
            result.returncode = 1
            result.stderr += "\n(postcheck) downloaded file has no readable duration - treating as a failed attempt"
        elif not _audio_covers_clip(dest, duration):
            result.returncode = 1
            result.stderr += "\n(postcheck) downloaded file's audio track doesn't cover its video duration (corrupt/mismatched merge) - treating as a failed attempt"
        elif seed_duration_for is not None:
            with _duration_cache_lock:
                _duration_cache[seed_duration_for] = duration
    return result


QUALITY_CHECK_TTL_SECONDS = 7 * 86400


def _quality_is_known(path, height, min_height):
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        age = time.time() - record["checked_at"]
        return (
            0 <= age < QUALITY_CHECK_TTL_SECONDS
            and record["attempted_min_height"] >= min_height
            and 0 < record["max_height"] <= height
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _write_quality_record(path, height, min_height):
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False,
        ) as file:
            tmp_path = Path(file.name)
            json.dump({
                "max_height": height,
                "attempted_min_height": min_height,
                "checked_at": time.time(),
            }, file)
        tmp_path.replace(path)
    except OSError as error:
        _log(f"  Could not save the source height for {path.stem}: {error}")
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def ensure_raw_quality(rank, url, start, end, raw_clip, min_height=None):
    """
    If `raw_clip` is shorter than `min_height` (default MIN_RAW_HEIGHT),
    re-fetch the same section via quality-preserving clients and replace
    the cache only when the new file is taller. Saves the window
    sidecar so a later run can upgrade without re-rolling the heatmap.
    Returns the canonical height-named path.
    """
    if min_height is None:
        min_height = _module.MIN_RAW_HEIGHT
    video_id = extract_video_id(url)
    if not os.path.isfile(raw_window_path(raw_clip)) or read_raw_window(raw_clip) != (str(start), str(end)):
        write_raw_window(raw_clip, start, end)

    height = probe_height(raw_clip)
    if height is None:
        return raw_clip
    # Normalize naming even when already tall enough (legacy -> `{id}_{h}p`).
    if height_from_raw_path(raw_clip) != height:
        raw_clip = commit_raw_clip(raw_clip, video_id)
    if height >= min_height:
        return raw_clip

    record = Path(RAW_CACHE_DIR) / f"{video_id}.quality.json"
    if _quality_is_known(record, height, min_height):
        _log(f"  [rank {rank}] Cached clip is at its known maximum source height ({height}p)")
        return raw_clip

    original_height = height
    _log(f"  [rank {rank}] Cached clip is {height}p. Checking for a {min_height}p source...")
    tmp_path = Path(RAW_CACHE_DIR) / f"{video_id}.upgrade.tmp.mp4"

    source_seen = False

    def _upgrade_clients():
        clients = quality_upgrade_clients()
        if height >= _WEB_EMBEDDED_MAX_HEIGHT:
            return [c for c in clients if c != "web_embedded"]
        return clients

    def _try_upgrade(extra_args):
        nonlocal height, raw_clip, source_seen
        result = _download_section(url, str(tmp_path), start, end, extra_args)
        if result.returncode != 0:
            return result
        if os.path.isfile(str(tmp_path)) and not song_section.is_valid_song_clip(str(tmp_path), duration=15.0):
            return subprocess.CompletedProcess([], 1, "", "upgraded clip failed song-section check")
        source_seen = True
        new_height = probe_height(str(tmp_path))
        if new_height is not None and new_height > height:
            raw_clip = commit_raw_clip(str(tmp_path), video_id)
            height = new_height
        if height < min_height:
            return subprocess.CompletedProcess([], 1, "", f"Best clip is {height}p")
        return result

    try:
        _, kind = run_with_fallback(_try_upgrade, clients=_upgrade_clients, cookies=cookie_args)
        # Record a height only when a download reached the source; a pass that hit
        # only bot walls or timeouts says nothing about what the source offers.
        if kind is YtdlpErrorKind.TERMINAL or (
            source_seen and kind not in (YtdlpErrorKind.INTERRUPTED, YtdlpErrorKind.RATE_LIMIT)
        ):
            _write_quality_record(record, height, min_height)
        if height > original_height:
            _log(f"  [rank {rank}] Upgraded raw clip {original_height}p -> {height}p")
    finally:
        _remove_raw_variant(str(tmp_path))

    return raw_clip


def _parse_time_to_seconds(t):
    """
    `HH:MM:SS`/`MM:SS`/plain-seconds -> float seconds. download_song's
    start/end come in either shape - the CSV default ("00:01:00") or
    heatmap.pick_clip's already-numeric seconds - and the leading-silence
    correction below needs to do arithmetic on them regardless of which one
    a given caller passed in.
    """
    if ":" in t:
        secs = 0.0
        for part in t.split(":"):
            secs = secs * 60 + float(part)
        return secs
    return float(t)


_LEADING_SILENCE_NOISE_DB = "-50dB"
_LEADING_SILENCE_MIN_DUR = 0.3


def _leading_silence_duration(path, probe_window=8.0):
    """
    Seconds of true silence at the very start of `path`'s audio, or 0.0 if
    none is detected (including on probe failure). Exists because heatmap.
    pick_clip starts a clip 1 second before the video's "most replayed"
    spike - usually the chorus/drop - and plenty of songs have a real
    production pause right before that downbeat, so the clip's own audio
    sometimes opens on dead air instead of content. That's inaudible on its
    own clip but lands right where the crossfade into it happens, so the
    transition appears to fade into silence and then hard-cut into the song
    a second or two later. See download_song's use of this.
    """
    # silencedetect logs its findings at ffmpeg's *info* level, not error -
    # "-v error" (used everywhere else in this file) would silently discard
    # the very lines this function parses, so this call needs its own,
    # more permissive verbosity instead.
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-t", str(probe_window), "-i", path,
         "-af", f"silencedetect=noise={_LEADING_SILENCE_NOISE_DB}:d={_LEADING_SILENCE_MIN_DUR}",
         "-f", "null", "-"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    for line in result.stderr.splitlines():
        m = re.search(r"silence_start:\s*([\d.]+)", line)
        if m:
            if float(m.group(1)) > 0.05:
                return 0.0  # silence starts mid-clip, not at the head - nothing to correct
            continue
        m = re.search(r"silence_end:\s*[\d.]+\s*\|\s*silence_duration:\s*([\d.]+)", line)
        if m:
            return float(m.group(1))
    return 0.0


def _trailing_silence_duration(path, duration):
    """
    Seconds of true silence at the very END of `path`'s audio (running
    through to EOF), or 0.0 if none is detected. The tail-side mirror of
    _leading_silence_duration: a downloaded window's audio can just as
    easily run dry a moment before the clip itself ends - not every
    picked window's last second has real content either - and that spot
    is exactly what encode_song's own wipe-off window and an
    OUTGOING transition draw from. Undetected, a crossfade out of this
    clip fades into real silence instead of the song.

    Unlike the leading check (which only needs a short window at the
    head), this scans the whole clip and looks at the LAST silence region
    found, whichever of two shapes it comes in: still open when the file
    ends (no matching "silence_end" at all - silencedetect never emits a
    synthetic one at EOF), or one ffmpeg closes a handful of milliseconds
    before EOF (seen in practice - the detector's own windowing finds a
    sliver of "signal" a few ms before the true end that isn't real
    content resuming). Both count as trailing dead air for this purpose.
    """
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", path,
         "-af", f"silencedetect=noise={_LEADING_SILENCE_NOISE_DB}:d={_LEADING_SILENCE_MIN_DUR}",
         "-f", "null", "-"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    pending_start = None
    last_region = None  # (start, end_or_None) of the most recent silence run
    for line in result.stderr.splitlines():
        m = re.search(r"silence_start:\s*([\d.]+)", line)
        if m:
            pending_start = float(m.group(1))
            last_region = (pending_start, None)
            continue
        m = re.search(r"silence_end:\s*([\d.]+)", line)
        if m and pending_start is not None:
            last_region = (pending_start, float(m.group(1)))
            pending_start = None
    if last_region is None:
        return 0.0
    region_start, region_end = last_region
    if region_end is None or duration - region_end < 0.1:
        return max(0.0, duration - region_start)
    return 0.0


def download_song(rank, url, start="00:01:00", end="00:01:15", min_height=None):
    """
    I/O-bound stage: pull the clip down with yt-dlp into the raw-clip
    cache (RAW_CACHE_DIR), keyed by video ID rather than by rank/title so
    a later run reuses the file outright - see RAW_CACHE_DIR. Overwrites
    any existing cache entry for this video, which is what a caller wants
    when it already decided (see pipeline.py's _download) that this call
    is for an explicit start/end override rather than a cache-eligible
    default clip.

    Downloads land on a staging file, then commit_raw_clip renames them to
    `{video_id}_{height}p.mp4`. After silence-shift corrections,
    ensure_raw_quality may replace a low-res fallback clip with a taller
    re-fetch of the same window. `min_height` defaults to MIN_RAW_HEIGHT.

    Runs in the download pool, paced by shared.ytdlp_throttle for guest limits.
    """
    os.makedirs(RAW_CACHE_DIR, exist_ok=True)
    video_id = extract_video_id(url)
    staging = raw_staging_path(video_id)
    used_args = None

    def _attempt(extra_args, window_start=start, window_end=end, out_path=None):
        nonlocal used_args
        dest = out_path or staging
        seed = staging if dest == staging else None
        result = _download_section(
            url, dest, window_start, window_end, extra_args, seed_duration_for=seed,
        )
        if out_path is None and result.returncode == 0:
            used_args = list(extra_args)
        return result

    shift_error = None

    def _try_silence_shift(window_start, window_end, label):
        """Replace the staged clip after the corrected window passes validation."""
        nonlocal shift_error
        tmp_path = f"{RAW_CACHE_DIR}/{video_id}.shift.tmp.mp4"
        try:
            shifted = _attempt(
                [], window_start=window_start, window_end=window_end, out_path=tmp_path,
            )
            shift_error = attempt_error(shifted)
            if shift_error is not None:
                _log(f"  [rank {rank}] {label} failed, keeping original clip")
                return False
            os.replace(tmp_path, staging)
            duration = _probe_duration(staging)
            if duration is not None:
                with _duration_cache_lock:
                    _duration_cache[staging] = duration
            return True
        finally:
            _remove_raw_variant(tmp_path)

    _log(f"  [rank {rank}] Downloading clip...")
    result, _ = run_with_fallback(_attempt, clients=download_fallback_clients, cookies=cookie_args)
    if result.returncode != 0:
        _remove_raw_variant(staging)
        raise RuntimeError(f"DOWNLOAD failed (yt-dlp exit {result.returncode}): {result.stderr[-500:]}")

    # Two corrective passes, leading then trailing (see _leading_silence_
    # duration / _trailing_silence_duration). Each is capped at half the
    # window so a clip that's genuinely mostly silent (a broken download,
    # not just a pre-drop pause or a quiet outro) doesn't get shifted
    # arbitrarily far from the section heatmap.pick_clip actually chose.
    # Composed on the same effective_start/effective_end rather than each
    # computed independently off the original start/end, so a clip
    # needing both corrections ends up shifted by their sum, not just
    # whichever ran second.
    effective_start = _parse_time_to_seconds(start)
    effective_end = _parse_time_to_seconds(end)
    window_span = effective_end - effective_start

    silence = _leading_silence_duration(staging)
    if 0 < silence < window_span * 0.5:
        _log(f"  [rank {rank}] {silence:.2f}s of leading silence - re-downloading shifted forward...")
        if _try_silence_shift(
            f"{effective_start + silence:.2f}", f"{effective_end + silence:.2f}",
            "shifted re-download",
        ):
            effective_start += silence
            effective_end += silence

    duration = _cached_duration(staging)
    trailing_silence = _trailing_silence_duration(staging, duration) if duration else 0.0
    can_retry = shift_error in (None, YtdlpErrorKind.BOT_OR_CLIENT)
    if can_retry and 0 < trailing_silence < window_span * 0.5:
        _log(f"  [rank {rank}] {trailing_silence:.2f}s of trailing silence - re-downloading shifted backward...")
        if _try_silence_shift(
            f"{effective_start - trailing_silence:.2f}",
            f"{effective_end - trailing_silence:.2f}",
            "shifted re-download",
        ):
            effective_start -= trailing_silence
            effective_end -= trailing_silence

    raw_clip = commit_raw_clip(staging, video_id)
    window_start_str = f"{effective_start:.2f}"
    window_end_str = f"{effective_end:.2f}"
    if shift_error not in (None, YtdlpErrorKind.BOT_OR_CLIENT):
        write_raw_window(raw_clip, window_start_str, window_end_str)
        return raw_clip
    # The default client rotation already requests the full HLS ladder up to 2160p,
    # so a freshly downloaded clip from it does not need an immediate upgrade retry.
    if used_args == []:
        write_raw_window(raw_clip, window_start_str, window_end_str)
        target_height = _module.MIN_RAW_HEIGHT if min_height is None else min_height
        height = height_from_raw_path(raw_clip)
        if height is not None and height < target_height:
            record = Path(RAW_CACHE_DIR) / f"{video_id}.quality.json"
            _write_quality_record(record, height, target_height)
        return raw_clip
    return ensure_raw_quality(
        rank, url,
        window_start_str, window_end_str,
        raw_clip, min_height=min_height,
    )


def download_extended_clip(rank, url, start, end, out_path, min_height=None):
    """
    Download an extended per-run pre-chorus clip (`[start, end]`) directly into
    `out_path` inside the run's clips directory without touching or mutating
    the shared 15 s cache in `RAW_CACHE_DIR`.
    """
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    staged = dest.parent / f".{dest.name}.{os.getpid()}.tmp.mp4"

    def _attempt(extra_args):
        _remove_raw_variant(str(staged))
        return _download_section(url, str(staged), start, end, extra_args)

    _log(f"  [rank {rank}] Downloading extended intro clip ({start}-{end})...")
    try:
        result, _ = run_with_fallback(_attempt, clients=download_fallback_clients, cookies=cookie_args)
        if result.returncode != 0 or not staged.is_file():
            raise RuntimeError(
                f"EXTENDED DOWNLOAD failed (yt-dlp exit {result.returncode}): {result.stderr[-400:]}"
            )
        os.replace(staged, dest)
        _forget_duration(str(dest))
        dur = _probe_duration(str(dest))
        if dur is not None:
            with _duration_cache_lock:
                _duration_cache[str(dest)] = dur
        return str(dest)
    finally:
        _remove_raw_variant(str(staged))


_AUDIO_SAMPLE_RATE = loudness.MIX_SAMPLE_RATE
_HARD_CUT_FADE_MS = 5


@dataclass(frozen=True)
class SongPiece:
    """One encoded song segment and the raw-clip info needed for final assembly."""
    video_path: str
    raw_clip: str
    head_trim: float
    tail_trim: float
    transition_after: str | None = None
    level_audio: bool = True
    loop_transition: str | None = None


def _effective_clip_duration(path, max_duration=None):
    full_dur = _cached_duration(path)
    if full_dur is None:
        return None
    if max_duration is not None:
        return min(full_dur, max_duration)
    return full_dur


def encode_song(style, raw_clip, rank, title, artist, peak, entry_type,
                views, release_date, months_on_chart, views_gained=None, rank_change="",
                codec=None, head_trim=0.0, tail_trim=0.0, clips_dir=CLIPS_DIR, ranked=True,
                max_duration=None, item_index=None, total_items=None,
                header_title=None, header_date=None, header_subtitle=None,
                intro_mov=None, intro_frames=0, video_fade_in_duration=0.0,
                video_fade_out_duration=0.0, view_sources=None, act=None, use_cache=False,
                views_label=None, shorts_intro=None, chart_year=None, year_rank=None,
                narrow_backdrop=False, rank_ladder=None, ladder_extra=None):
    """
    Encode one video-only song segment with its overlay timeline:

        [bare (edge clips only)] -> choreographed bar entrance -> static bar hold
        -> choreographed bar exit -> [bare (edge clips only)]

    One unbroken video stream (see build_song_filter_complex) keeps frame-rate
    conversion continuous and caps output at exact whole frames. Entrance and
    exit run for `overlay_duration` and `overlay_exit_duration` seconds; badged
    songs layer a detached beat-reactive badge animation over the hold window.
    Bare bookend windows appear only for edge clips (`head_trim`/`tail_trim` == 0),
    while interior boundaries are rendered by `encode_transition`. Leaves
    `raw_clip` in `RAW_CACHE_DIR` for transition encoding and final audio assembly.
    With `use_cache`, an identical earlier encode is reused from the segment cache.
    On a ranked chart, `views_label` replaces the style's Row 2 views label.
    On a vertical stack, `shorts_intro` (a shorts_intro.IntroCopy) opens the
    segment with the Shorts cold-open intro and delays the bar entrance to it.
    A Short whose style has no cold-open intro (shorts_intro.opens_with_intro)
    shows the bar from the first frame of its opening clip, with no entrance.
    A hard-loop Short (shorts_intro.loops_hard) also holds the bar to the last
    frame of its closing clip, with no exit.
    `chart_year` puts the year tag in the bar, which then shows `year_rank`
    and the view sources. `rank_ladder` lists the lineup as `(rank, artist,
    title)` in play order for the ranked Short rank ladder, with this song active. `narrow_backdrop` fills the sides of a landscape
    picture narrower than the canvas with its own blur.
    """
    vertical    = is_vertical_stack(style)
    if vertical and header_date is None:
        if (style.get("header") or {}).get("date_format") == "month_year":
            header_date = format_header_month_year()
        else:
            header_date = format_header_date(release_date)
    inputs      = dict(locals())
    # Unset optional inputs stay out of the cache key, so segments cached without them still match.
    for optional in ("views_label", "shorts_intro", "chart_year", "year_rank", "rank_ladder", "ladder_extra"):
        if inputs[optional] is None:
            del inputs[optional]
    if not narrow_backdrop:
        del inputs["narrow_backdrop"]
    slug        = safe_filename(title)
    final_clip  = f"{clips_dir}/seg_{slug}_rank{rank}.mp4"
    cache_files = ("raw_clip", "intro_mov")
    if use_cache and segment_cache.fetch(_piece_key("song", inputs, codec, cache_files), final_clip):
        _log(f"  [rank {rank}] Reused cached segment -> {final_clip}")
        return final_clip
    overlay_png = f"{clips_dir}/overlay_{slug}_rank{rank}.png"
    bar_in_mov  = f"{clips_dir}/bar_in_{slug}_rank{rank}.mov"
    bar_out_mov = f"{clips_dir}/bar_out_{slug}_rank{rank}.mov"
    has_badge   = bool(not vertical and ranked and entry_type and entry_type in style.get("badge_types", {}))
    badge_mov   = None
    frame_overlay_png = None
    shorts_intro_mov = None

    _log(f"  [rank {rank}] Rendering overlay...")
    overlay_extra = {}
    if vertical:
        overlay_extra = {
            "item_index": item_index,
            "total_items": total_items,
            "include_frame": False,
        }
    show_sources = bool(view_sources) and (ranked or chart_year is not None)
    bar_rank = rank if year_rank is None else int(year_rank)
    if show_sources:
        overlay_extra["view_sources"] = view_sources
    if ranked and views_label:
        overlay_extra["views_label"] = views_label
    if chart_year is not None:
        overlay_extra["chart_year"] = chart_year
    img = build_overlay_image(
        style,
        rank=bar_rank, title=title, artist=artist,
        peak=peak, release_date=release_date, months_on_chart=months_on_chart,
        views=views, entry_type=entry_type,
        views_gained=views_gained,
        rank_change=rank_change,
        include_badge=not has_badge,
        ranked=ranked,
        act=act,
        **overlay_extra,
    )
    img.save(overlay_png)

    cw  = style.get("canvas", {}).get("width", 1920)
    ch  = style.get("canvas", {}).get("height", 1080)
    fps = style.get("canvas", {}).get("fps", 30)
    transition_cfg      = style.get("transition", {})
    overlay_duration    = transition_cfg.get("overlay_duration", 0.7)
    overlay_exit_dur    = transition_cfg.get("overlay_exit_duration", overlay_duration)
    # Bare bookend windows on edge clips match the transition duration so
    # intro/outro pacing aligns with interior crossfades.
    boundary_duration   = transition_cfg.get("duration", 1.0)

    try:
        full_dur = _effective_clip_duration(raw_clip, max_duration=max_duration)
        if full_dur is None:
            raise RuntimeError(f"OVERLAY failed: rank {rank} raw clip has no readable duration (corrupt/empty download).")
        window_start = head_trim
        window_end   = full_dur - tail_trim
        window_dur   = window_end - window_start
        lead_bare    = boundary_duration if head_trim == 0 else 0.0
        trail_bare   = boundary_duration if tail_trim == 0 else 0.0

        # Derive every timeline boundary from whole integer frame numbers.
        total_frames    = max(1, round(window_dur * fps))
        use_intro       = bool(not vertical and intro_mov and int(intro_frames) > 0)
        in_frames       = max(1, round(overlay_duration * fps))
        out_frames      = max(1, round(overlay_exit_dur * fps))
        # The last clip of a hard-loop Short holds its bar to the final frame,
        # so the loop seam back to Clip 1 never shows a bare picture.
        bar_to_last_frame = bool(vertical and tail_trim == 0 and shorts_intro_mod.loops_hard(style))
        if bar_to_last_frame:
            out_end_frame = out_start_frame = total_frames
        else:
            out_end_frame   = total_frames - round(trail_bare * fps)
            out_start_frame = out_end_frame - out_frames
        if vertical and shorts_intro is not None:
            if out_start_frame > shorts_intro_mod.bar_enter_frame(fps) + in_frames:
                use_intro = True
            else:
                _log(f"  [rank {rank}] Clip too short for the Shorts intro; rendering it without one.")
        bar_from_first_frame = bool(
            vertical and not use_intro and head_trim == 0
            and not shorts_intro_mod.opens_with_intro(style)
        )
        if use_intro:
            in_start_frame = int(intro_frames) if not vertical else shorts_intro_mod.bar_enter_frame(fps)
        elif bar_from_first_frame:
            in_start_frame = 0
        else:
            in_start_frame = round(lead_bare * fps)
        # An empty entrance window holds the static bar from in_start_frame.
        in_end_frame    = in_start_frame + (0 if bar_from_first_frame else in_frames)
        if out_start_frame <= in_end_frame:
            raise RuntimeError(
                f"OVERLAY failed: clip for rank {rank} ({full_dur:.2f}s) is too short "
                f"to fit a {overlay_duration}s overlay transition on each side."
            )

        if vertical:
            frame_overlay_png = f"{clips_dir}/frame_{slug}_rank{rank}.png"
            frame_kwargs = {
                "header_title": header_title,
                "header_date": header_date,
                "item_index": item_index,
                "total_items": total_items,
                "source_crop": cinema_bars.clip_picture_box(raw_clip),
            }
            if header_subtitle is not None:
                frame_kwargs["header_subtitle"] = header_subtitle
            if rank_ladder is not None:
                frame_kwargs["rank_ladder"] = {
                    "entries": rank_ladder,
                    "active_rank": rank,
                    **(ladder_extra or {}),
                }
            build_frame_overlay_image(style, include_header=not use_intro, **frame_kwargs).save(frame_overlay_png)
            if use_intro:
                layout = shorts_intro_mod.build_intro_layout(
                    shorts_intro, cw=cw, ch=ch, font_path=style["font_bold"],
                    header_layer=build_frame_overlay_image(style, include_borders=False, **frame_kwargs),
                )
                shorts_intro_mov = f"{clips_dir}/intro_{slug}_rank{rank}.mov"
                intro_frames = shorts_intro_mod.render_chrome_animation(layout, shorts_intro_mov, fps)
                intro_mov = shorts_intro_mov

        bar_anim_extra = (
            {"item_index": item_index, "total_items": total_items}
            if vertical else {}
        )
        if show_sources:
            bar_anim_extra["view_sources"] = view_sources
        if ranked and views_label:
            bar_anim_extra["views_label"] = views_label
        if chart_year is not None:
            bar_anim_extra["chart_year"] = chart_year
        _, bar_y = render_bar_animation(
            style, rank=bar_rank, title=title, artist=artist, peak=peak,
            release_date=release_date, months_on_chart=months_on_chart,
            views=views, views_gained=views_gained, rank_change=rank_change,
            mode="enter", duration=in_frames / fps, fps=fps, out_path=bar_in_mov,
            ranked=ranked, act=act, **bar_anim_extra,
        )
        render_bar_animation(
            style, rank=bar_rank, title=title, artist=artist, peak=peak,
            release_date=release_date, months_on_chart=months_on_chart,
            views=views, views_gained=views_gained, rank_change=rank_change,
            mode="exit", duration=out_frames / fps, fps=fps, out_path=bar_out_mov,
            ranked=ranked, act=act, **bar_anim_extra,
        )

        badge_pos = None
        badge_start_frame = 0
        badge_end_frame = None
        if has_badge:
            badge_mov = f"{clips_dir}/badge_{slug}_rank{rank}.mov"
            badge_start_frame = in_start_frame + round(in_frames * 0.48)
            badge_end_frame = out_end_frame - max(1, round(0.04 * fps))
            badge_frames = badge_end_frame - badge_start_frame
            _, bx, by = badge_geometry(style)
            badge_pos = (bx, by)
            beat_env = extract_beat_envelope(
                raw_clip, window_start + badge_start_frame / fps, badge_frames / fps, fps=fps,
            )
            render_badge_animation(
                style, entry_type, badge_frames / fps, fps, badge_mov, beat_envelope=beat_env,
            )

        video_args = (
            raw_clip, overlay_png, bar_in_mov, bar_out_mov,
            cw, ch, fps, window_start, window_dur, total_frames, bar_y,
            in_start_frame, in_end_frame, out_start_frame, out_end_frame,
            final_clip,
        )
        has_video_fade = bool(
            (video_fade_in_duration and float(video_fade_in_duration) > 0.0)
            or (video_fade_out_duration and float(video_fade_out_duration) > 0.0)
        )
        if use_intro or has_video_fade:
            video_args = (
                *video_args, badge_mov, badge_pos, badge_start_frame, badge_end_frame,
                style, frame_overlay_png,
                intro_mov if use_intro else None,
                int(intro_frames) if use_intro else 0,
                float(video_fade_in_duration or 0.0),
                float(video_fade_out_duration or 0.0),
            )
        elif vertical:
            video_args = (
                *video_args, badge_mov, badge_pos, badge_start_frame, badge_end_frame,
                style, frame_overlay_png,
            )
        elif has_badge:
            video_args = (
                *video_args, badge_mov, badge_pos, badge_start_frame, badge_end_frame,
            )

        build_cmd = (
            functools.partial(_build_song_video_cmd, narrow_backdrop=True)
            if narrow_backdrop else _build_song_video_cmd
        )
        used_codec = _run_ffmpeg(
            build_cmd, codec,
            video_args,
            f"OVERLAY[rank {rank}]",
        )
        if use_cache:
            segment_cache.store(_piece_key("song", inputs, used_codec, cache_files), final_clip)
    finally:
        for tmp_path in (overlay_png, frame_overlay_png, badge_mov, bar_in_mov, bar_out_mov, shorts_intro_mov):
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

    _log(f"  [rank {rank}] Done -> {final_clip}")
    return final_clip


def _build_transition_cmd(
    codec, clip_a, clip_b, cw, ch, fps, video_transition, duration, out_path, max_duration=None,
    style=None, frame_overlay_png=None, frame_overlay_b_png=None, narrow_backdrop=False,
):
    video_args = _encode_args(codec)
    dur_a = _effective_clip_duration(clip_a, max_duration=max_duration)
    if dur_a is None:
        raise RuntimeError(f"TRANSITION failed: {clip_a} has no readable duration.")
    extra_inputs = []
    if frame_overlay_png:
        extra_inputs += ["-i", frame_overlay_png]
    if frame_overlay_b_png:
        extra_inputs += ["-i", frame_overlay_b_png]
    start_frame_a = max(0, round(max(dur_a - duration, 0.0) * fps))
    return [
        "ffmpeg",
        *video_decoder_args(clip_a), "-i", clip_a,
        *video_decoder_args(clip_b), "-i", clip_b,
        *extra_inputs,
        "-filter_complex", build_transition_filter_complex(
            cw, ch, video_transition, duration, fps,
            style=style,
            has_frame_overlay=bool(frame_overlay_png),
            has_dual_frame_overlay=bool(frame_overlay_png and frame_overlay_b_png),
            source_crops=(cinema_bars.clip_picture_box(clip_a), cinema_bars.clip_picture_box(clip_b)),
            narrow_backdrop=narrow_backdrop,
            start_frame_a=start_frame_a,
        ),
        "-map", "[vout]", "-an",
        *video_args,
        "-r", str(fps), "-fps_mode", "cfr",
        "-t", str(duration),
        "-y", out_path,
    ]


def encode_transition(
    clip_a, clip_b, cw, ch, fps, out_path, codec=None,
    video_transition="fade", duration=1.0, max_duration=None,
    style=None, header_title=None, header_date=None, header_subtitle=None,
    item_index_a=None, item_index_b=None, total_items=None, use_cache=False,
    narrow_backdrop=False, rank_ladder=None, ladder_ranks=None, ladder_extra=None,
):
    """
    Encode the short video-only transition piece between two adjacent clips'
    bare footage (see build_transition_filter_complex). With `use_cache`, an
    identical earlier encode is reused from the segment cache.
    `narrow_backdrop` fills the sides of a landscape picture narrower than the
    canvas with its own blur. `rank_ladder` (see encode_song) crossfades the
    ranked Short rank ladder from clip A's song to clip B's, the ranks in
    `ladder_ranks`.
    """
    inputs = dict(locals())
    if not narrow_backdrop:
        del inputs["narrow_backdrop"]
    for optional in ("rank_ladder", "ladder_ranks", "ladder_extra"):
        if inputs[optional] is None:
            del inputs[optional]
    cache_files = ("clip_a", "clip_b")
    if use_cache and segment_cache.fetch(_piece_key("transition", inputs, codec, cache_files), out_path):
        return out_path
    vertical = is_vertical_stack(style)
    frame_overlay_png = None
    frame_overlay_b_png = None
    try:
        if vertical:
            resolved_date = "" if header_date is None else header_date
            right_slot = str(((style or {}).get("header") or {}).get("right_slot", "counter")).strip().lower()
            has_distinct_counters = (
                right_slot != "date"
                and total_items is not None
                and int(total_items) > 0
                and item_index_a is not None
                and item_index_b is not None
                and int(item_index_a) != int(item_index_b)
            )
            subtitle_kw = {"header_subtitle": header_subtitle} if header_subtitle is not None else {}
            crop_a, crop_b = cinema_bars.clip_picture_box(clip_a), cinema_bars.clip_picture_box(clip_b)
            single_index = item_index_a if item_index_a is not None else item_index_b
            rank_a, rank_b = ladder_ranks if ladder_ranks is not None else (None, None)
            ladder_a = ladder_b = {}
            if rank_ladder is not None:
                if isinstance(ladder_extra, tuple) and len(ladder_extra) == 2:
                    extra_a, extra_b = ladder_extra[0] or {}, ladder_extra[1] or {}
                else:
                    extra_a = extra_b = ladder_extra or {}
                ladder_a = {"rank_ladder": {"entries": rank_ladder, "active_rank": rank_a, **extra_a}}
                ladder_b = {"rank_ladder": {"entries": rank_ladder, "active_rank": rank_b, **extra_b}}
            has_distinct_ladders = ladder_a != ladder_b
            if (
                has_distinct_counters or has_distinct_ladders
                or vertical_picture_rect(style, crop_a) != vertical_picture_rect(style, crop_b)
            ):
                index_a, index_b = (item_index_a, item_index_b) if has_distinct_counters else (single_index,) * 2
                frame_overlay_png = f"{out_path}.frame_a.png"
                frame_overlay_b_png = f"{out_path}.frame_b.png"
                build_frame_overlay_image(
                    style, header_title=header_title, header_date=resolved_date,
                    item_index=index_a, total_items=total_items, source_crop=crop_a, **subtitle_kw, **ladder_a,
                ).save(frame_overlay_png)
                build_frame_overlay_image(
                    style, header_title=header_title, header_date=resolved_date,
                    item_index=index_b, total_items=total_items, source_crop=crop_b, **subtitle_kw, **ladder_b,
                ).save(frame_overlay_b_png)
            else:
                frame_overlay_png = f"{out_path}.frame.png"
                build_frame_overlay_image(
                    style, header_title=header_title, header_date=resolved_date,
                    item_index=single_index, total_items=total_items, source_crop=crop_a, **subtitle_kw, **ladder_a,
                ).save(frame_overlay_png)
        args = (clip_a, clip_b, cw, ch, fps, video_transition, duration, out_path, max_duration)
        if vertical:
            args = (*args, style, frame_overlay_png, frame_overlay_b_png)
        build_cmd = (
            functools.partial(_build_transition_cmd, narrow_backdrop=True)
            if narrow_backdrop else _build_transition_cmd
        )
        used_codec = _run_ffmpeg(
            build_cmd, codec,
            args,
            f"TRANSITION[{os.path.basename(out_path)}]",
        )
        if use_cache:
            segment_cache.store(_piece_key("transition", inputs, used_codec, cache_files), out_path)
    finally:
        for tmp_path in (frame_overlay_png, frame_overlay_b_png):
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)
    return out_path


def _probe_frame_count(path):
    """Count video packets in an encoded piece file via ffprobe."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
         "-show_entries", "stream=nb_read_packets",
         "-of", "default=noprint_wrappers=1:nokey=1", path],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    try:
        count = int(result.stdout.strip().splitlines()[0])
        return count if count > 0 else None
    except (ValueError, IndexError):
        return None


_CONCAT_AUDIO_BATCH_SIZE = 32
_CONCAT_AUDIO_FORMAT = loudness.MIX_AUDIO_FORMAT
_FINAL_AUDIO_ARGS = ["-c:a", "aac", "-ar", str(_AUDIO_SAMPLE_RATE), "-ac", "2", "-b:a", "384k"]
# Mix passes that lower a song's limiter ceiling when the final AAC encode
# lifts its true peak over the target.
_TRUE_PEAK_PASSES = 4
_TRUE_PEAK_RETRY_MARGIN_DB = 0.25


def _write_video_concat_list(list_path, video_pieces):
    with open(list_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("ffconcat version 1.0\n")
        for piece in video_pieces:
            escaped = os.path.abspath(piece).replace("\\", "/").replace("'", "'\\''")
            handle.write(f"file '{escaped}'\n")


def _compute_audio_slice_plan(songs, seg_frames, trans_frames, fps):
    seg_samples = [round(frames * _AUDIO_SAMPLE_RATE / fps) for frames in seg_frames]
    hard_cut_fade = round(_AUDIO_SAMPLE_RATE * _HARD_CUT_FADE_MS / 1000)

    head_overlap = [0] * len(songs)
    tail_overlap = [0] * len(songs)
    join_samples = []
    for i in range(len(songs) - 1):
        if trans_frames[i]:
            overlap = round(trans_frames[i] * _AUDIO_SAMPLE_RATE / fps)
            tail_overlap[i] = overlap
            head_overlap[i + 1] = overlap
            join_samples.append(overlap)
        else:
            # Missing transition piece: 5 ms crossfade across the cut keeps
            # total duration unchanged and avoids a click at the boundary.
            tail_overlap[i] = hard_cut_fade
            join_samples.append(hard_cut_fade)

    if songs and trans_frames[-1]:
        # Trailing loop transition appended after the last song: extend the last
        # song's audio slice across it so mixed audio matches video duration.
        tail_overlap[-1] = round(trans_frames[-1] * _AUDIO_SAMPLE_RATE / fps)

    return seg_samples, head_overlap, tail_overlap, join_samples


def _append_acrossfades(parts, joins):
    current = "a0"
    for i, ns in enumerate(joins):
        out_tag = "aout" if i == len(joins) - 1 else f"am{i}"
        parts.append(f"[{current}][a{i + 1}]acrossfade=ns={ns}:o=1[{out_tag}]")
        current = out_tag


def _audio_slice_bounds(songs, plan, i):
    seg_samples, head_overlap, tail_overlap, _ = plan
    start_sample = max(0, round(songs[i].head_trim * _AUDIO_SAMPLE_RATE) - head_overlap[i])
    return start_sample, start_sample + head_overlap[i] + seg_samples[i] + tail_overlap[i]


def _audio_slice_chain(songs, plan, i):
    """Filters that cut song `i`'s mixed slice out of its raw clip."""
    return loudness.slice_chain(*_audio_slice_bounds(songs, plan, i))


def _measure_audio_loudness(songs, plan):
    """Loudness of each song's slice; pieces with `level_audio` off measure as None."""
    def measure(i):
        if not songs[i].level_audio:
            return None
        return loudness.measure(songs[i].raw_clip, _audio_slice_chain(songs, plan, i))

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(songs))) as pool:
        return list(pool.map(measure, range(len(songs))))


def _mix_slice_spans(plan):
    """(start, end) seconds of each song's slice in the mixed audio."""
    seg_samples, head_overlap, tail_overlap, join_samples = plan
    spans = []
    start = 0
    for i, seg in enumerate(seg_samples):
        end = start + head_overlap[i] + seg + tail_overlap[i]
        spans.append((start / _AUDIO_SAMPLE_RATE, end / _AUDIO_SAMPLE_RATE))
        start = end - (join_samples[i] if i < len(join_samples) else 0)
    return spans


def _encoded_peaks_over_ceiling(measured, plan, mix_path, encoded_path):
    """Leveled songs whose slice peaks over the ceiling after the final AAC encode, with that peak."""
    frames = loudness.frame_true_peaks(
        mix_path, ["-af", _CONCAT_AUDIO_FORMAT, *_FINAL_AUDIO_ARGS], encoded_path,
    ) or []
    over = {}
    for i, (start, end) in enumerate(_mix_slice_spans(plan)):
        if measured[i] is None:
            continue
        peak = max((p for f_start, f_end, p in frames if f_start < end and f_end > start), default=None)
        if peak is not None and peak > loudness.TRUE_PEAK_DBTP:
            over[i] = peak
    return over


def _build_audio_slice_filters(songs, plan, lo, hi, input_offset, fade_in_duration,
                               fade_out_duration=0.0, levels=None):
    """Slice filters for songs lo..hi; `levels[i]` holds song i's leveling filters."""
    seg_samples = plan[0]
    parts = []
    for k, i in enumerate(range(lo, hi)):
        start_sample, end_sample = _audio_slice_bounds(songs, plan, i)
        out_tag = "aout" if hi - lo == 1 else f"a{k}"
        max_fade = (seg_samples[i] / float(_AUDIO_SAMPLE_RATE)) * 0.45
        fade_filters = ""
        if i == 0 and fade_in_duration and float(fade_in_duration) > 0.0:
            fi = min(float(fade_in_duration), max_fade)
            if fi > 0.0:
                fade_filters += f",afade=t=in:st=0:d={fi:.3f}:curve=qsin"
        if i == len(songs) - 1 and fade_out_duration and float(fade_out_duration) > 0.0:
            fo = min(float(fade_out_duration), max_fade)
            if fo > 0.0:
                slice_dur = (end_sample - start_sample) / float(_AUDIO_SAMPLE_RATE)
                st_out = math.floor(max(0.0, slice_dur - fo) * 1000.0) / 1000.0
                fade_filters += f",afade=t=out:st={st_out:.3f}:d={fo:.3f}:curve=qsin"
        level_filters = "".join(f",{f}" for f in (levels[i] if levels else ()))
        parts.append(
            f"[{input_offset + k}:a]{_audio_slice_chain(songs, plan, i)}"
            f"{level_filters}{fade_filters}[{out_tag}]"
        )
    _append_acrossfades(parts, plan[3][lo:hi - 1])
    return parts


def _build_concat_filter_graph(songs, cw, ch, fps):
    video_pieces = []
    for i, song in enumerate(songs):
        video_pieces.append(song.video_path)
        if i < len(songs) - 1 and song.transition_after:
            video_pieces.append(song.transition_after)
        elif i == len(songs) - 1 and song.loop_transition:
            video_pieces.append(song.loop_transition)

    # Audio is premixed to a single WAV so -f concat stays single-audio-input,
    # avoids ffmpeg 8 filtergraph scheduler deadlocks, and the mix can be
    # checked after encoding before the video encode runs.
    parts = [
        f"[0:v]scale={cw}:{ch}:force_original_aspect_ratio=decrease,"
        f"pad={cw}:{ch}:(ow-iw)/2:(oh-ih)/2:color=black,fps={fps},setsar=1[vout]",
        f"[1:a]{_CONCAT_AUDIO_FORMAT}[aout]",
    ]
    return video_pieces, ";\n".join(parts)


def _write_concat_filter_script(path, songs, cw, ch, fps):
    """Write the assembly filter graph to `path` and return the ordered video pieces."""
    video_pieces, graph = _build_concat_filter_graph(songs, cw, ch, fps)
    with open(path, "w", encoding="utf-8") as f:
        f.write(graph)
    return video_pieces


def _build_audio_batch_cmd(codec, input_paths, filter_script, output_wav):
    return [
        "ffmpeg", *[arg for path in input_paths for arg in ("-i", path)],
        "-filter_complex_script", filter_script, "-map", "[aout]",
        "-c:a", "pcm_f32le", "-ar", str(_AUDIO_SAMPLE_RATE), "-ac", "2",
        "-rf64", "auto", "-y", output_wav,
    ]


def _reduce_audio_batches_to_wav(songs, seg_frames, trans_frames, fps, output_path,
                                 fade_in_duration, batch_size, temp_files,
                                 fade_out_duration=0.0, levels=None):
    batch_size = max(2, int(batch_size))
    plan = _compute_audio_slice_plan(songs, seg_frames, trans_frames, fps)
    joins = plan[3]
    inputs = [song.raw_clip for song in songs]
    level = 0

    while level == 0 or len(inputs) > 1:
        wavs = []
        next_joins = []
        for batch_idx, lo in enumerate(range(0, len(inputs), batch_size)):
            hi = min(lo + batch_size, len(inputs))
            if hi < len(inputs):
                next_joins.append(joins[hi - 1])
            if level > 0 and hi - lo == 1:
                wavs.append(inputs[lo])
                continue

            if level == 0:
                parts = _build_audio_slice_filters(
                    songs, plan, lo, hi, 0, fade_in_duration,
                    fade_out_duration=fade_out_duration, levels=levels,
                )
            else:
                parts = [f"[{k}:a]{_CONCAT_AUDIO_FORMAT}[a{k}]" for k in range(hi - lo)]
                _append_acrossfades(parts, joins[lo:hi - 1])
            chunk = f"{output_path}.achunk_{level}_{batch_idx}"
            script_path, wav_path = f"{chunk}.filter.txt", f"{chunk}.wav"
            temp_files.extend((script_path, wav_path))
            with open(script_path, "w", encoding="utf-8") as handle:
                handle.write(";\n".join(parts))
            _run_ffmpeg(_build_audio_batch_cmd, None, (inputs[lo:hi], script_path, wav_path),
                        f"CONCAT_AUDIO[{level}_{batch_idx}]")
            wavs.append(wav_path)
        inputs, joins = wavs, next_joins
        level += 1
    return inputs[0]


def _build_concat_filter_cmd(codec, vconcat_list_path, audio_input_path, filter_script, fps, output_path,
                             metadata=None):
    video_args = _encode_args(codec)
    metadata_args = [arg for key, value in (metadata or {}).items() for arg in ("-metadata", f"{key}={value}")]
    return [
        "ffmpeg", "-f", "concat", "-safe", "0", "-i", vconcat_list_path,
        "-i", audio_input_path,
        "-filter_complex_script", filter_script,
        "-map", "[vout]", "-map", "[aout]",
        *video_args,
        "-r", str(fps), "-fps_mode", "cfr",
        *_FINAL_AUDIO_ARGS,
        *metadata_args,
        "-y", output_path,
    ]


def assembly_frame_counts(songs):
    """
    `(seg_frames, trans_frames)` of the pieces `concatenate_clips` joins, where
    `trans_frames[i]` is the transition after song `i` (0 when there is none).
    Raises RuntimeError when a piece has no readable frame count.
    """
    seg_frames = []
    trans_frames = []
    for i, song in enumerate(songs):
        frames = _probe_frame_count(song.video_path)
        if frames is None:
            raise RuntimeError(f"CONCAT failed: could not read frame count for {song.video_path}")
        seg_frames.append(frames)
        if i < len(songs) - 1 and song.transition_after:
            t_frames = _probe_frame_count(song.transition_after)
            if t_frames is None:
                raise RuntimeError(f"CONCAT failed: could not read frame count for {song.transition_after}")
            trans_frames.append(t_frames)
        elif i == len(songs) - 1 and song.loop_transition:
            t_frames = _probe_frame_count(song.loop_transition)
            if t_frames is None:
                raise RuntimeError(f"CONCAT failed: could not read frame count for {song.loop_transition}")
            trans_frames.append(t_frames)
        else:
            trans_frames.append(0)
    return seg_frames, trans_frames


def song_start_times(seg_frames, trans_frames, fps):
    """
    Seconds where each song starts in the assembled video: the first frame of
    the transition into it, or the first frame of its own piece after a cut.
    """
    starts = []
    frame = 0
    for i, seg in enumerate(seg_frames):
        if i == 0:
            starts.append(0.0)
        else:
            starts.append((frame - trans_frames[i - 1]) / float(fps))
        frame += seg + trans_frames[i]
    return starts


def concatenate_clips(songs, output_path="final_compilation.mp4", codec=None, cw=1920, ch=1080, fps=30,
                      fade_in_duration=0.0, fade_out_duration=0.0, metadata=None, frame_counts=None,
                      _audio_batch_size=_CONCAT_AUDIO_BATCH_SIZE):
    """
    Assemble video pieces and crossfade frame-aligned audio slices from the
    raw clips, each slice leveled to the loudness target first. When the AAC
    encode of the mix lifts a song's true peak over the ceiling, that song's
    limiter ceiling drops below its mixed peak by the overshoot plus a margin
    and the audio is mixed again, up to _TRUE_PEAK_PASSES mixes. `metadata`
    tags are written into the output container. `frame_counts` is
    `assembly_frame_counts(songs)` when the caller already has it.
    """
    seg_frames, trans_frames = frame_counts if frame_counts is not None else assembly_frame_counts(songs)

    plan = _compute_audio_slice_plan(songs, seg_frames, trans_frames, fps)
    measured = _measure_audio_loudness(songs, plan)
    ceilings = [loudness.TRUE_PEAK_DBTP] * len(songs)
    filter_script = f"{output_path}.filter.txt"
    vconcat_list = f"{output_path}.vconcat.txt"
    encoded_probe = f"{output_path}.peak.m4a"
    temp_files = [filter_script, vconcat_list, encoded_probe]
    try:
        video_pieces = _write_concat_filter_script(filter_script, songs, cw, ch, fps)
        _write_video_concat_list(vconcat_list, video_pieces)
        for mix_pass in range(1, _TRUE_PEAK_PASSES + 1):
            levels = [
                loudness.leveling_filters(m, _AUDIO_SAMPLE_RATE, ceiling)
                for m, ceiling in zip(measured, ceilings)
            ]
            audio_input = _reduce_audio_batches_to_wav(
                songs, seg_frames, trans_frames, fps, output_path,
                fade_in_duration, _audio_batch_size, temp_files,
                fade_out_duration=fade_out_duration, levels=levels,
            )
            over = _encoded_peaks_over_ceiling(measured, plan, audio_input, encoded_probe)
            if not over:
                break
            peaks = ", ".join(f"song {i + 1} {peak:.2f} dBTP" for i, peak in over.items())
            if mix_pass == _TRUE_PEAK_PASSES:
                _log(f"  WARNING: true peak over {loudness.TRUE_PEAK_DBTP} dBTP after AAC: {peaks}")
                break
            _log(f"  AAC lifts true peak over {loudness.TRUE_PEAK_DBTP} dBTP ({peaks}); mixing again")
            for i, peak in over.items():
                mix_peak = loudness.leveled_true_peak(measured[i], ceilings[i])
                ceilings[i] = mix_peak - (peak - loudness.TRUE_PEAK_DBTP) - _TRUE_PEAK_RETRY_MARGIN_DB
        _log(f"  Concatenating {len(video_pieces)} segment(s) -> {output_path}...")
        _run_ffmpeg(
            _build_concat_filter_cmd, codec,
            (vconcat_list, audio_input, filter_script, fps, output_path, metadata),
            f"CONCAT[{os.path.basename(output_path)}]",
        )
    finally:
        for path in temp_files:
            if os.path.exists(path):
                os.remove(path)


def download_audio_m4a(
    cache_path: str | Path,
    audio_url: str,
    *,
    section: tuple[float, float] | None = None,
    format_selector: str = "bestaudio/best",
    tmp_prefix: str = "audio_dl_",
    sample_rate: int = _AUDIO_SAMPLE_RATE,
    timeout: int = 180,
    raise_on_interrupt: bool = False,
    faststart: bool = True,
    on_error=None,
) -> Path | None:
    """Download audio with yt-dlp and atomically cache a stereo AAC M4A at `cache_path`."""
    target = Path(cache_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=tmp_prefix) as tmp_dir:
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
            args = [
                *extra_args,
                "--no-playlist",
                "--no-warnings",
                "--format", format_selector,
            ]
            if section is not None:
                args += ["--download-sections", f"*{section[0]:.2f}-{section[1]:.2f}"]
            args += ["-o", out_tmpl, audio_url]
            res = ytdlp_throttle.run_attempt(*args)
            if res.returncode == 0 and not _downloaded_files():
                return subprocess.CompletedProcess(
                    res.args, 1, res.stdout, res.stderr or "yt-dlp produced no audio file",
                )
            return res

        try:
            res, err_kind = ytdlp_throttle.run_with_fallback(_attempt)
        except (OSError, subprocess.SubprocessError) as err:
            if on_error is not None:
                on_error("failed", err)
            return None

        if err_kind is ytdlp_throttle.YtdlpErrorKind.INTERRUPTED or shutdown.requested():
            if raise_on_interrupt:
                raise RuntimeError("stopped by user (Ctrl+C)")
            return None
        if res.returncode != 0:
            if on_error is not None:
                on_error("unavailable", None)
            return None

        downloaded = _downloaded_files()
        if not downloaded:
            return None

        tmp_cache = target.parent / f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp.m4a"
        cmd = [
            "ffmpeg", "-v", "error", "-y",
            "-i", str(downloaded[0]),
            "-vn",
        ]
        if section is not None:
            cmd += ["-t", f"{section[1] - section[0]:.3f}"]
        cmd += ["-c:a", "aac", "-ar", str(sample_rate), "-ac", "2", "-b:a", "160k"]
        if faststart:
            cmd += ["-movflags", "+faststart"]
        cmd.append(str(tmp_cache))
        try:
            ff = subprocess.run(
                cmd,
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
            os.replace(tmp_cache, target)
            return target
        except (OSError, subprocess.SubprocessError):
            tmp_cache.unlink(missing_ok=True)
            return None
