"""
Coherent single-song #2 upset cold-open hook for ranked 9:16 YouTube Shorts.

Opens at t=0.00s (zero black fade, zero blur) on #2's loudest, sharpest
face-first MV excerpt with matching chorus audio. In `hero_crop` layout
(council-approved Dec 2026), the 0-3.2s hook hides the empty rank ladder,
frames a large subject-aware 1080x1000 hero crop beneath the anchored
`TOP 10 | <TOPIC>` display header, blends the lower edge into Stage Obsidian,
and sets a bold song-naming upset headline (`BTS  #2 with 3.85B views` /
`DYNAMITE` / `WASN'T #1`) clear of the right action rail. Right before the
0.4s crossfade into #10, the headline swipes out cleanly and the normal
uncropped 16:9 countdown layout + live rank ladder crossfade in. When #2
returns later in the countdown, a distinct non-repeating segment of its cached
clip plays.
"""
from __future__ import annotations

import math
import os
import subprocess
import tempfile

import numpy as np
from PIL import Image

from render import cinema_bars, encoding, face_detect, overlay, segment_cache

DEFAULT_HOOK_RANK = 2
DEFAULT_DURATION = 3.6
DEFAULT_TRANSITION_DURATION = 0.4
DEFAULT_LOOP_TRANSITION_DURATION = 0.0
DEFAULT_BAR_EXIT_DURATION = 0.4
DEFAULT_HEADLINE_PREFIX = "THIS WAS ONLY "
DEFAULT_HEADLINE_HIGHLIGHT = "#2"
DEFAULT_SUBHEADLINE_PREFIX = "WASN'T "
DEFAULT_SUBHEADLINE_HIGHLIGHT = "#1"
DEFAULT_LADDER_PLACEHOLDER = "???"


def hook_teaser_cfg(style) -> dict:
    """Return the `hook_teaser` config dict from `style`, or `{}`."""
    cfg = (style or {}).get("hook_teaser")
    return cfg if isinstance(cfg, dict) else {}


def uses_hero_crop(style) -> bool:
    """True when `hook_teaser.layout` uses the 1080x1000 hero-crop opening."""
    return str(hook_teaser_cfg(style).get("layout", "bar")).strip().lower() == "hero_crop"


def hook_teaser_applies(style, countdown, *, ranked=True) -> bool:
    """
    True when a ranked vertical-stack Short should open with the single-song
    #2 upset cold-open: enabled in `style["hook_teaser"]`, ranked, reverse
    countdown with at least 4 songs, and both rank #1 and the hook rank (#2)
    present.
    """
    if not ranked or not overlay.is_vertical_stack(style):
        return False
    cfg = hook_teaser_cfg(style)
    if not cfg.get("enabled", False):
        return False
    songs = list(countdown or ())
    if len(songs) < 4:
        return False
    target_rank = int(cfg.get("rank", DEFAULT_HOOK_RANK))
    ranks = {int(s["rank"]) for s in songs if s.get("rank") is not None}
    return 1 in ranks and target_rank in ranks and target_rank > 1


def hook_timing(style) -> tuple[float, float, float, float]:
    """
    Return `(total_dur, transition_dur, body_dur, bar_exit_dur)` in seconds.
    `body_dur = total_dur - transition_dur` is the solo hook video length before
    the crossfade into #10.
    """
    cfg = hook_teaser_cfg(style)
    total_dur = max(0.8, float(cfg.get("duration", DEFAULT_DURATION)))
    trans_dur = max(0.0, float(cfg.get("transition_duration", DEFAULT_TRANSITION_DURATION)))
    trans_dur = min(trans_dur, max(0.0, total_dur - 0.5))
    body_dur = total_dur - trans_dur
    exit_dur = max(0.0, float(cfg.get("bar_exit_duration", DEFAULT_BAR_EXIT_DURATION)))
    exit_dur = min(exit_dur, max(0.0, body_dur - 0.3))
    return total_dur, trans_dur, body_dur, exit_dur


def loop_transition_duration(style) -> float:
    """Duration in seconds of the seamless end-of-#1 loop dissolve back to frame 0."""
    cfg = hook_teaser_cfg(style)
    if not cfg.get("enabled", False):
        return 0.0
    return max(0.0, float(cfg.get("loop_transition_duration", DEFAULT_LOOP_TRANSITION_DURATION)))


def select_hook_song(countdown, *, style=None, target_rank=None) -> dict | None:
    """Return the single song for the opening upset hook (rank #2 by default), never #1."""
    if target_rank is None:
        target_rank = int(hook_teaser_cfg(style).get("rank", DEFAULT_HOOK_RANK))
    target = max(2, int(target_rank))
    for song in (countdown or ()):
        if song.get("rank") is not None and int(song["rank"]) == target:
            return song
    non_top = sorted(
        (s for s in (countdown or ()) if s.get("rank") is not None and int(s["rank"]) > 1),
        key=lambda s: int(s["rank"]),
    )
    return non_top[0] if non_top else None


def _song_views(song) -> int:
    meta = song.get("_meta")
    if isinstance(meta, dict) and meta.get("views") is not None:
        return int(meta["views"])
    for key in ("views", "last_views"):
        val = song.get(key)
        if val not in (None, ""):
            try:
                return int(val)
            except (TypeError, ValueError):
                pass
    return 0


def format_compact_views(views: int) -> str:
    """Format a view count cleanly for the hook eyebrow (`3.85B`, `1.71B`, `792M`)."""
    n = max(0, int(views))
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.2f}B"
    if n >= 100_000_000:
        return f"{n / 1_000_000:.0f}M"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.0f}K"
    return f"{n:,}"


def _short_hook_title(title: str) -> str:
    """Drop trailing parenthetical subtitles (e.g. Korean translations) for giant display type."""
    variants = overlay._ladder_title_variants(str(title or "").strip())
    return (variants[-1] if variants else "").strip().upper()


def hook_eyebrow_segments(style, song) -> list[tuple[str, list[int]]]:
    """Eyebrow segments for hero-crop hook: e.g. `BTS` + `  #2 with ` + `3.85B` + ` views`."""
    warm_paper = list(style.get("title", {}).get("color", [244, 241, 234]))
    muted = list(style.get("title", {}).get("artist_color", [176, 170, 184]))
    signal_gold = list(style.get("views", {}).get("value_color", [255, 199, 46]))
    rank = int(song["rank"])
    artist = overlay.format_act_display_name(song.get("artist") or "").strip()
    views = _song_views(song)
    segs = []
    if artist:
        segs.append((artist, warm_paper))
    if views > 0:
        prefix = f"  #{rank} with " if artist else f"#{rank} with "
        segs.append((prefix, muted))
        segs.append((format_compact_views(views), signal_gold))
        segs.append((" views", muted))
    else:
        prefix = f"  #{rank}" if artist else f"#{rank}"
        segs.append((prefix, signal_gold))
    return segs


def hook_song_headline_segments(style, song) -> list[tuple[str, list[int]]]:
    """Giant display song title for hero-crop hook (e.g. `DYNAMITE`, `MONEY`)."""
    warm_paper = list(style.get("title", {}).get("color", [244, 241, 234]))
    title = _short_hook_title(song.get("title") or "")
    return [(title, warm_paper)] if title else hook_headline_segments(style, rank=int(song["rank"]))


def hook_headline_segments(style, rank=DEFAULT_HOOK_RANK) -> list[tuple[str, list[int]]]:
    """Legacy display headline segments: e.g. `THIS WAS ONLY ` (Warm Paper) + `#2` (Signal Gold)."""
    cfg = hook_teaser_cfg(style)
    warm_paper = list(style.get("title", {}).get("color", [244, 241, 234]))
    signal_gold = list(style.get("views", {}).get("value_color", [255, 199, 46]))
    prefix = str(cfg.get("headline_prefix", DEFAULT_HEADLINE_PREFIX))
    highlight = str(cfg.get("headline_highlight", f"#{int(rank)}"))
    segs = []
    if prefix:
        segs.append((prefix, warm_paper))
    if highlight:
        segs.append((highlight, signal_gold))
    return segs


def hook_subheadline_segments(style) -> list[tuple[str, list[int]]]:
    """Secondary display punchline: e.g. `WASN'T ` (Warm Paper) + `#1` (Seoul Rose)."""
    cfg = hook_teaser_cfg(style)
    warm_paper = list(style.get("title", {}).get("color", [244, 241, 234]))
    seoul_rose = list(style.get("bar", {}).get("spine_color", [255, 46, 122]))
    prefix = str(cfg.get("subheadline_prefix", DEFAULT_SUBHEADLINE_PREFIX))
    highlight = str(cfg.get("subheadline_highlight", DEFAULT_SUBHEADLINE_HIGHLIGHT))
    segs = []
    if prefix:
        segs.append((prefix, warm_paper))
    if highlight:
        segs.append((highlight, seoul_rose))
    return segs


def hook_ladder_extra(style) -> dict:
    """Extra `draw_rank_ladder` kwargs for the legacy bar hook (`#2` active only, `#1` = `???`)."""
    cfg = hook_teaser_cfg(style)
    return {
        "hook_only": True,
        "teaser_rank": 1,
        "teaser_text": str(cfg.get("ladder_placeholder", DEFAULT_LADDER_PLACEHOLDER)),
    }


def countdown_ladder_extra(hook_rank, style) -> dict:
    """
    Extra `draw_rank_ladder` kwargs for the main countdown (`#10..#1`) after
    the opening hook: keeps `hook_rank` (#2) revealed in muted text and `#1`
    showing `???` in Signal Gold until `#1` plays.
    """
    cfg = hook_teaser_cfg(style)
    return {
        "pre_revealed_ranks": (int(hook_rank),),
        "teaser_rank": 1,
        "teaser_text": str(cfg.get("ladder_placeholder", DEFAULT_LADDER_PLACEHOLDER)),
    }


def build_hook_bar_layers(style, song):
    """Build the lower-third display layers for the opening #2 upset hook."""
    if uses_hero_crop(style):
        return overlay._build_vertical_hero_hook_layers(
            style,
            eyebrow_segments=hook_eyebrow_segments(style, song),
            headline_segments=hook_song_headline_segments(style, song),
            subheadline_segments=hook_subheadline_segments(style),
        )
    rank = int(song["rank"])
    return overlay._build_vertical_hook_bar_layers(
        style,
        eyebrow_title=song.get("title") or "",
        eyebrow_artist=song.get("artist") or "",
        headline_segments=hook_headline_segments(style, rank=rank),
        subheadline_segments=hook_subheadline_segments(style),
    )


def build_hook_overlay_image(
    style,
    hook_song,
    *,
    header_title=None,
    header_date=None,
    header_subtitle=None,
    total_items=None,
    source_crop=None,
    rank_ladder=None,
):
    """
    Render the full-canvas 9:16 hook preview image (hero-crop overlay + song
    headline when `layout == 'hero_crop'`, else legacy bar + ladder).
    """
    if uses_hero_crop(style):
        img = overlay.build_hero_hook_frame_overlay(
            style,
            header_title=header_title,
            header_date=header_date,
            header_subtitle=header_subtitle,
            total_items=total_items,
        )
    else:
        hook_rank = int(hook_song["rank"])
        ladder_arg = (
            {"entries": rank_ladder, "active_rank": hook_rank, **hook_ladder_extra(style)}
            if rank_ladder is not None else None
        )
        img = overlay.build_frame_overlay_image(
            style,
            header_title=header_title,
            header_date=header_date,
            total_items=total_items,
            header_subtitle=header_subtitle,
            source_crop=source_crop,
            include_borders=True,
            include_header=True,
            rank_ladder=ladder_arg,
        )
    layers = build_hook_bar_layers(style, hook_song)
    band_top = layers["band_top"]
    img.alpha_composite(layers["base_plane"], (0, band_top))
    img.alpha_composite(layers["content_plane"], (0, band_top))
    return img


def _sample_audio_rms_db(raw_clip, step_s=0.5) -> list[float]:
    """Return per-step RMS loudness in dBFS across `raw_clip` using fast 8kHz mono PCM."""
    sr = 8000
    res = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", raw_clip,
            "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-",
        ],
        capture_output=True,
    )
    if res.returncode != 0 or not res.stdout:
        return []
    samples = np.frombuffer(res.stdout, dtype=np.float32)
    chunk = max(1, int(round(sr * step_s)))
    levels = []
    for lo in range(0, len(samples), chunk):
        seg = samples[lo:lo + chunk]
        if seg.size < chunk // 2:
            break
        rms = float(np.sqrt(np.mean(seg * seg)))
        db = 20.0 * math.log10(max(rms, 1e-6))
        levels.append(db)
    return levels


def _sample_frames_metrics(raw_clip, *, step_s=0.5, source_crop=None, max_dur=None):
    """
    Sample `raw_clip` at `1 / step_s` fps and score each frame for:
      - face prominence (`face_score` in 0..~1.5)
      - dominant face horizontal center (`face_cx` in 0..1 or None)
      - sharpness (`sharpness`, normalized edge gradient)
      - luma (`mean_luma` in 0..255)
    """
    fps_val = 1.0 / float(step_s)
    vf_parts = []
    if source_crop is not None:
        x, y, w, h = source_crop
        vf_parts.append(f"crop={w}:{h}:{x}:{y}")
    vf_parts.append(f"fps={fps_val:g}")
    vf_parts.append("scale=480:-2")
    with tempfile.TemporaryDirectory(prefix="hook_scan_") as tmp:
        out_pat = os.path.join(tmp, "f_%04d.jpg")
        cmd = [
            "ffmpeg", "-v", "error",
            *encoding.video_decoder_args(raw_clip),
            "-i", raw_clip,
        ]
        if max_dur is not None:
            cmd.extend(["-t", f"{float(max_dur):.3f}"])
        cmd.extend(["-vf", ",".join(vf_parts), "-q:v", "4", "-y", out_pat])
        res = subprocess.run(cmd, capture_output=True)
        if res.returncode != 0:
            return []
        files = sorted(f for f in os.listdir(tmp) if f.endswith(".jpg"))
        metrics = []
        for name in files:
            with Image.open(os.path.join(tmp, name)) as im:
                rgb = im.convert("RGB")
                gray = np.asarray(rgb.convert("L"), dtype=np.float32)
                mean_luma = float(np.mean(gray))
                gx = np.abs(np.diff(gray, axis=1))
                gy = np.abs(np.diff(gray, axis=0))
                sharpness = float(np.mean(gx) + np.mean(gy))
                faces = face_detect.detect_faces(rgb) or []
                face_score = 0.0
                face_cx = None
                if faces:
                    # Rank by face height * confidence so close-ups dominate distant crowds.
                    ranked = sorted(
                        faces,
                        key=lambda f: ((f.box[3] - f.box[1]) / max(1.0, float(rgb.height))) * f.score,
                        reverse=True,
                    )
                    best = ranked[0]
                    h_frac = (best.box[3] - best.box[1]) / max(1.0, float(rgb.height))
                    face_score = min(1.0, h_frac * 2.4) * float(best.score)
                    if len(ranked) >= 2:
                        face_score += min(0.25, 0.10 * (len(ranked) - 1))
                    # Weighted centroid of top faces so duo/trio shots stay framed cleanly.
                    top_faces = [
                        f for f in ranked[:3]
                        if (f.box[3] - f.box[1]) >= 0.60 * (best.box[3] - best.box[1])
                    ]
                    ws = [((f.box[3] - f.box[1]) * f.score) for f in top_faces]
                    cxs = [((f.box[0] + f.box[2]) / 2.0) / max(1.0, float(rgb.width)) for f in top_faces]
                    face_cx = sum(c * w for c, w in zip(cxs, ws)) / max(1e-6, sum(ws))
                metrics.append({
                    "face_score": face_score,
                    "face_cx": face_cx,
                    "sharpness": sharpness,
                    "luma": mean_luma,
                })
        return metrics


def detect_hook_face_cx(raw_clip, *, sample_dur=3.2, source_crop=None) -> float:
    """Return weighted horizontal face center (0.0..1.0) across the hook clip, defaulting to 0.5."""
    metrics = _sample_frames_metrics(raw_clip, step_s=0.4, source_crop=source_crop, max_dur=sample_dur)
    cxs = [m["face_cx"] for m in metrics if m["face_cx"] is not None]
    if not cxs:
        return 0.5
    cxs.sort()
    return float(cxs[len(cxs) // 2])


def select_hook_and_countdown_offsets(raw_clip, *, hook_total_dur, clip_duration, source_crop=None):
    """
    Pick the highest-scoring `(hook_offset, countdown_offset)` pair in `raw_clip`
    (non-overlapping, leaving room for both segments). Prioritizes large, sharp
    faces in the first 1.5s and rejects quiet openings more than 2 dB below the
    clip's loud chorus level. Returns `(None, None)` when the clip is too short
    to split.
    """
    raw_dur = encoding._effective_clip_duration(raw_clip)
    hook_need = float(hook_total_dur) + 0.20
    cd_need = float(clip_duration) + 0.25
    if raw_dur is None or raw_dur < hook_need + cd_need:
        return None, None

    step_s = 0.5
    crop = source_crop if source_crop is not None else cinema_bars.clip_picture_box(raw_clip)
    frames = _sample_frames_metrics(raw_clip, step_s=step_s, source_crop=crop)
    rms_db = _sample_audio_rms_db(raw_clip, step_s=step_s)
    if not frames:
        # Safe fallback when frame scan fails: keep legacy 0.0 / after-hook split.
        cd_off = max(float(clip_duration), float(hook_total_dur) + 0.6)
        if raw_dur < cd_off + cd_need:
            cd_off = max(float(hook_total_dur), raw_dur - cd_need)
        return 0.0, cd_off

    n_steps = len(frames)
    hook_steps = max(2, int(round(float(hook_total_dur) / step_s)))
    cd_steps = max(2, int(round(float(clip_duration) / step_s)))
    med_sharp = float(np.median([m["sharpness"] for m in frames])) or 1.0
    loud_ref = float(np.percentile(rms_db, 75)) if rms_db else -14.0

    def _window_score(start_idx, length_steps, *, prioritize_opening=True):
        end_idx = min(n_steps, start_idx + length_steps)
        if end_idx <= start_idx:
            return -1e9
        score = 0.0
        w_sum = 0.0
        faceless_run = 0
        max_faceless = 0
        for k, idx in enumerate(range(start_idx, end_idx)):
            m = frames[idx]
            # Weight the first 1.5s (3 steps) heavily for Shorts scroll-stop impact.
            w = 2.6 if (prioritize_opening and k < 3) else 1.0
            sharp_ratio = min(1.5, m["sharpness"] / max(1e-3, med_sharp))
            luma_pen = -0.35 if m["luma"] < 22.0 else 0.0
            blur_pen = -0.40 if sharp_ratio < 0.55 else 0.0
            frame_val = m["face_score"] * 2.2 + 0.35 * sharp_ratio + luma_pen + blur_pen
            score += w * frame_val
            w_sum += w
            if m["face_score"] < 0.08:
                faceless_run += 1
                max_faceless = max(max_faceless, faceless_run)
            else:
                faceless_run = 0
        avg = score / max(1e-6, w_sum)
        # Penalize opening stretches with no visible face.
        if prioritize_opening and frames[start_idx]["face_score"] < 0.08:
            avg -= 0.75
        if max_faceless >= 3:
            avg -= 0.35 * (max_faceless - 2)
        if rms_db:
            first_slice = rms_db[start_idx:min(len(rms_db), start_idx + 2)]
            if first_slice:
                first_db = float(np.mean(first_slice))
                quiet_gap = max(0.0, (loud_ref - 2.0) - first_db)
                avg -= 0.45 * quiet_gap
        return avg

    best_pair = None
    max_hook_off = raw_dur - hook_need
    for h_idx in range(0, n_steps):
        h_off = h_idx * step_s
        if h_off > max_hook_off + 1e-6:
            break
        # Find the best non-overlapping countdown offset either before or after h_off.
        cd_candidates = []
        if h_off >= cd_need:
            max_before = int(math.floor((h_off - cd_need) / step_s))
            for c_idx in range(0, max_before + 1):
                cd_candidates.append(c_idx)
        after_min = h_off + hook_need
        if raw_dur - after_min >= cd_need:
            min_after = int(math.ceil(after_min / step_s))
            max_after = int(math.floor((raw_dur - cd_need) / step_s))
            for c_idx in range(min_after, max_after + 1):
                cd_candidates.append(c_idx)
        if not cd_candidates:
            continue
        h_score = _window_score(h_idx, hook_steps, prioritize_opening=True)
        best_c_idx = max(cd_candidates, key=lambda c: _window_score(c, cd_steps, prioritize_opening=False))
        c_score = _window_score(best_c_idx, cd_steps, prioritize_opening=False)
        total = h_score + 0.15 * c_score
        if best_pair is None or total > best_pair[0]:
            best_pair = (total, h_off, best_c_idx * step_s)

    if best_pair is None:
        return None, None
    return best_pair[1], best_pair[2]


def _trim_subclip(raw_clip, out_path, offset_s, dur_s):
    res = subprocess.run(
        [
            "ffmpeg", "-v", "error",
            *encoding.video_decoder_args(raw_clip),
            "-i", raw_clip,
            "-ss", f"{float(offset_s):.3f}",
            "-t", f"{float(dur_s):.3f}",
            "-c:v", "libx264", "-crf", "14", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "384k",
            "-y", out_path,
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if res.returncode != 0 or not os.path.isfile(out_path):
        return raw_clip
    return out_path


def split_hook_and_countdown(raw_clip, hook_out_path, countdown_out_path, *, hook_total_dur, clip_duration):
    """
    Pick and slice the best loud face-first opening hook excerpt and a distinct
    non-overlapping countdown excerpt from #2's cached raw clip. Returns
    `(hook_clip_path, countdown_clip_path)`.
    """
    raw_dur = encoding._effective_clip_duration(raw_clip)
    hook_off, cd_off = select_hook_and_countdown_offsets(
        raw_clip, hook_total_dur=hook_total_dur, clip_duration=clip_duration,
    )
    if hook_off is None or cd_off is None or raw_dur is None:
        return raw_clip, raw_clip
    hook_dur = min(raw_dur - hook_off, float(hook_total_dur) + 0.40)
    cd_dur = min(raw_dur - cd_off, float(clip_duration) + 0.75)
    hook_clip = raw_clip if hook_off <= 0.01 else _trim_subclip(raw_clip, hook_out_path, hook_off, hook_dur)
    countdown_clip = _trim_subclip(raw_clip, countdown_out_path, cd_off, cd_dur)
    return hook_clip, countdown_clip


def extract_countdown_segment(raw_clip, out_path, *, hook_total_dur, clip_duration):
    """
    Slice a distinct non-repeating segment of #2's cached raw clip for its
    later countdown slot when enough footage exists.
    """
    raw_dur = encoding._effective_clip_duration(raw_clip)
    need = float(clip_duration) + 0.25
    if raw_dur is None or raw_dur < float(hook_total_dur) + need:
        return raw_clip
    preferred_offset = max(float(clip_duration), float(hook_total_dur) + 0.6)
    if raw_dur >= preferred_offset + need:
        offset = preferred_offset
    else:
        offset = max(float(hook_total_dur), raw_dur - need)
    seg_dur = min(raw_dur - offset, float(clip_duration) + 0.75)
    return _trim_subclip(raw_clip, out_path, offset, seg_dur)


def _hero_crop_base_parts(
    in_idx, out_tag, style, cw, ch, fps, *,
    start_frame=0, total_frames=None, prefix="h0", source_crop=None, face_cx=0.5,
):
    """
    Build the FFmpeg filter steps for the hero-crop 0-3.2s hook canvas:
    ambient blurred dark backdrop behind a large subject-aware `cw x hero_h`
    crop centered on `face_cx` at `y = hero_y` (default `392`, height `1000`).
    """
    vf = style.get("video_frame", {})
    h_cfg = hook_teaser_cfg(style)
    hero_y = int(h_cfg.get("hero_y", 392))
    hero_h = int(h_cfg.get("hero_height", 1000))
    blur_sigma = float(vf.get("blur_sigma", 36))
    tint_rgb = overlay._rgb(vf.get("backdrop_tint_color", [12, 10, 18]))
    tint_alpha = float(vf.get("backdrop_tint_alpha", 0.67))
    cx = max(0.0, min(1.0, float(face_cx)))

    src_filters = [f"{overlay._crop_prefix(source_crop)}fps={fps}"]
    sf = max(0, int(start_frame or 0))
    if total_frames is not None:
        if sf > 0:
            src_filters.append(f"trim=start_frame={sf}:end_frame={sf + total_frames}")
        else:
            src_filters.append(f"trim=end_frame={total_frames}")
        src_filters.extend([f"settb=1/{fps}", "setpts=PTS-STARTPTS"])
    src_filters.append("setsar=1")

    bg_src = f"{prefix}_bgsrc"
    fg_src = f"{prefix}_fgsrc"
    bg_tag = f"{prefix}_bg"
    fg_tag = f"{prefix}_fg"
    bg_chain = overlay._backdrop_chain(cw, ch, blur_sigma, tint_rgb, tint_alpha)
    # Scale to cover cw x hero_h, then pan crop horizontally onto detected face center.
    crop_x_expr = f"'max(0,min(iw-{cw},round(iw*{cx:.4f}-{cw}/2)))'"
    crop_y_expr = f"'max(0,min(ih-{hero_h},round((ih-{hero_h})*0.25)))'"
    fg_chain = (
        f"scale={cw}:{hero_h}:force_original_aspect_ratio=increase,"
        f"crop={cw}:{hero_h}:{crop_x_expr}:{crop_y_expr},setsar=1"
    )
    return [
        f"[{in_idx}:v]{','.join(src_filters)},split=2[{bg_src}][{fg_src}]",
        f"[{bg_src}]{bg_chain}[{bg_tag}]",
        f"[{fg_src}]{fg_chain}[{fg_tag}]",
        f"[{bg_tag}][{fg_tag}]overlay=x=0:y={hero_y}:format=auto,format=yuv420p[{out_tag}]",
    ]


def build_hook_filter_complex(
    body_frames, exit_start_frame, bar_y, style, cw, ch, fps, *,
    source_crop=None, has_bar_exit=True, face_cx=0.5,
) -> str:
    """
    Single-pass FFmpeg filter_complex for the coherent single-song #2 hook:
      [0:v] = #2 raw clip trimmed to `body_frames`
      [1:v] = static frame overlay PNG (hero scrim + header, or legacy header + ladder + borders)
      [2:v] = static hook typography PNG (shown on frames [0, exit_start_frame))
      [3:v] = optional eased exit RGBA .mov (shown on frames [exit_start_frame, body_frames))
    """
    if uses_hero_crop(style):
        parts = _hero_crop_base_parts(
            0, "hbase", style, cw, ch, fps,
            total_frames=body_frames, prefix="h0", source_crop=source_crop, face_cx=face_cx,
        )
    else:
        parts = overlay._vertical_stack_base_parts(
            0, "hbase", style, cw, ch, fps,
            total_frames=body_frames, prefix="h0", source_crop=source_crop,
        )
    parts.append(
        "[hbase][1:v]overlay=x=0:y=0:eof_action=repeat:format=auto[hframe]"
    )
    if has_bar_exit and exit_start_frame < body_frames:
        parts.append(
            f"[hframe][2:v]overlay=x=0:y={bar_y}:eof_action=repeat:format=auto:"
            f"enable='lt(n,{exit_start_frame})'[hhold]"
        )
        parts.append(
            f"[3:v]fps={fps},settb=1/{fps},setpts=PTS-STARTPTS+{exit_start_frame}[hexit]"
        )
        parts.append(
            f"[hhold][hexit]overlay=x=0:y={bar_y}:eof_action=pass:format=auto,"
            f"format=yuv420p[vout]"
        )
    else:
        parts.append(
            f"[hframe][2:v]overlay=x=0:y={bar_y}:eof_action=repeat:format=auto,"
            f"format=yuv420p[vout]"
        )
    return ";\n".join(parts)


def _build_hook_cmd(codec, raw_clip, frame_png, bar_png, bar_exit_mov, filter_script, fps, out_path):
    cmd = ["ffmpeg", *encoding.video_decoder_args(raw_clip), "-i", raw_clip, "-i", frame_png, "-i", bar_png]
    if bar_exit_mov:
        cmd.extend(["-i", bar_exit_mov])
    cmd.extend([
        "-filter_complex_script", filter_script,
        "-map", "[vout]",
        *encoding._encode_args(codec),
        "-r", str(fps), "-fps_mode", "cfr",
        "-an",
        "-y", out_path,
    ])
    return cmd


def encode_shorts_hook(
    style,
    hook_song,
    hook_raw_clip,
    *,
    out_path,
    codec=None,
    header_title=None,
    header_date=None,
    header_subtitle=None,
    total_items=None,
    rank_ladder=None,
    use_cache=False,
    face_cx=None,
):
    """
    Render the video-only single-song #2 upset hook MP4 at `out_path`.
    Returns `(out_path, body_frames)` where `body_frames = round(body_dur * fps)`.
    """
    cw = int(style.get("canvas", {}).get("width", 1080))
    ch = int(style.get("canvas", {}).get("height", 1920))
    fps = int(style.get("canvas", {}).get("fps", 30))
    _, _, body_dur, exit_dur = hook_timing(style)
    body_frames = max(1, round(body_dur * fps))
    exit_frames = round(exit_dur * fps) if exit_dur > 0 else 0
    if exit_frames >= body_frames:
        exit_frames = 0
    exit_start_frame = body_frames - exit_frames

    crop = cinema_bars.clip_picture_box(hook_raw_clip)
    resolved_face_cx = (
        float(face_cx)
        if face_cx is not None
        else (detect_hook_face_cx(hook_raw_clip, sample_dur=body_dur, source_crop=crop) if uses_hero_crop(style) else 0.5)
    )

    hook_rank = int(hook_song["rank"])
    cache_inputs = {
        "style": style,
        "hook_rank": hook_rank,
        "hook_title": hook_song.get("title") or "",
        "hook_artist": hook_song.get("artist") or "",
        "hook_views": _song_views(hook_song),
        "body_frames": body_frames,
        "exit_frames": exit_frames,
        "face_cx": round(resolved_face_cx, 4),
        "header_title": header_title,
        "header_date": header_date,
        "header_subtitle": header_subtitle,
        "total_items": total_items,
        "rank_ladder": rank_ladder,
        "hook_raw_clip": hook_raw_clip,
    }
    cache_files = ("hook_raw_clip",)
    if use_cache and segment_cache.fetch(encoding._piece_key("shorts_hook", cache_inputs, codec, cache_files), out_path):
        encoding._log(f"  [hook] Reused cached hook teaser -> {out_path}")
        return out_path, body_frames

    frame_png = f"{out_path}.frame.png"
    bar_png = f"{out_path}.bar.png"
    bar_exit_mov = f"{out_path}.bar_exit.mov" if exit_frames > 0 else None
    filter_script = f"{out_path}.filter.txt"
    temp_files = [frame_png, bar_png, filter_script]
    if bar_exit_mov:
        temp_files.append(bar_exit_mov)
    try:
        if uses_hero_crop(style):
            overlay.build_hero_hook_frame_overlay(
                style,
                header_title=header_title,
                header_date=header_date,
                header_subtitle=header_subtitle,
                total_items=total_items,
            ).save(frame_png)
        else:
            ladder_arg = (
                {"entries": rank_ladder, "active_rank": hook_rank, **hook_ladder_extra(style)}
                if rank_ladder is not None else None
            )
            overlay.build_frame_overlay_image(
                style,
                header_title=header_title,
                header_date=header_date,
                total_items=total_items,
                header_subtitle=header_subtitle,
                source_crop=crop,
                include_borders=True,
                include_header=True,
                rank_ladder=ladder_arg,
            ).save(frame_png)

        layers = build_hook_bar_layers(style, hook_song)
        bar_y = layers["band_top"]
        static_bar = layers["base_plane"].copy()
        static_bar.alpha_composite(layers["content_plane"], (0, 0))
        static_bar.save(bar_png)

        if bar_exit_mov:
            overlay.render_bar_animation_from_layers(
                layers,
                mode="exit",
                duration=exit_frames / float(fps),
                fps=fps,
                out_path=bar_exit_mov,
            )

        graph = build_hook_filter_complex(
            body_frames,
            exit_start_frame,
            bar_y,
            style,
            cw,
            ch,
            fps,
            source_crop=crop,
            has_bar_exit=bool(bar_exit_mov),
            face_cx=resolved_face_cx,
        )
        with open(filter_script, "w", encoding="utf-8") as handle:
            handle.write(graph)

        used_codec = encoding._run_ffmpeg(
            _build_hook_cmd, codec,
            (hook_raw_clip, frame_png, bar_png, bar_exit_mov, filter_script, fps, out_path),
            f"SHORTS_HOOK[{os.path.basename(out_path)}]",
        )
        if use_cache:
            segment_cache.store(encoding._piece_key("shorts_hook", cache_inputs, used_codec, cache_files), out_path)
    finally:
        for tmp in temp_files:
            if tmp and os.path.exists(tmp):
                os.remove(tmp)
    return out_path, body_frames


def _build_hook_trans_cmd(codec, clip_a, clip_b, frame_a_png, frame_b_png, filter_script, fps, out_path):
    return [
        "ffmpeg",
        *encoding.video_decoder_args(clip_a), "-i", clip_a,
        *encoding.video_decoder_args(clip_b), "-i", clip_b,
        "-i", frame_a_png,
        "-i", frame_b_png,
        "-filter_complex_script", filter_script,
        "-map", "[vout]",
        *encoding._encode_args(codec),
        "-r", str(fps), "-fps_mode", "cfr",
        "-an",
        "-y", out_path,
    ]


def encode_hook_transition(
    style,
    hook_raw_clip,
    next_raw_clip,
    *,
    out_path,
    codec=None,
    video_transition="fade",
    duration=0.4,
    hook_total_dur=3.6,
    header_title=None,
    header_date=None,
    header_subtitle=None,
    total_items=None,
    rank_ladder=None,
    next_rank=10,
    countdown_ladder_extra_kw=None,
    use_cache=False,
    face_cx=None,
):
    """
    Encode the smooth transition from the hero-crop #2 opening hook (header +
    Obsidian scrim, no ladder) into #10's normal uncropped 16:9 countdown frame
    (same anchored header + live rank ladder + MV borders).
    """
    cw = int(style.get("canvas", {}).get("width", 1080))
    ch = int(style.get("canvas", {}).get("height", 1920))
    fps = int(style.get("canvas", {}).get("fps", 30))
    n_frames = max(1, round(float(duration) * fps))
    crop_a = cinema_bars.clip_picture_box(hook_raw_clip)
    crop_b = cinema_bars.clip_picture_box(next_raw_clip)
    dur_a = encoding._effective_clip_duration(hook_raw_clip, hook_total_dur) or float(hook_total_dur)
    start_a = max(0.0, dur_a - float(duration))
    start_frame_a = max(0, round(start_a * fps))
    resolved_face_cx = (
        float(face_cx)
        if face_cx is not None
        else detect_hook_face_cx(hook_raw_clip, sample_dur=max(1.0, dur_a - float(duration)), source_crop=crop_a)
    )

    cache_inputs = {
        "style": style,
        "video_transition": video_transition,
        "duration": float(duration),
        "start_frame_a": start_frame_a,
        "face_cx": round(resolved_face_cx, 4),
        "header_title": header_title,
        "header_date": header_date,
        "header_subtitle": header_subtitle,
        "total_items": total_items,
        "rank_ladder": rank_ladder,
        "next_rank": int(next_rank),
        "countdown_ladder_extra": countdown_ladder_extra_kw,
        "clip_a": hook_raw_clip,
        "clip_b": next_raw_clip,
    }
    cache_files = ("clip_a", "clip_b")
    if use_cache and segment_cache.fetch(encoding._piece_key("shorts_hook_trans", cache_inputs, codec, cache_files), out_path):
        return out_path

    frame_a_png = f"{out_path}.frame_a.png"
    frame_b_png = f"{out_path}.frame_b.png"
    filter_script = f"{out_path}.filter.txt"
    temp_files = [frame_a_png, frame_b_png, filter_script]
    try:
        overlay.build_hero_hook_frame_overlay(
            style,
            header_title=header_title,
            header_date=header_date,
            header_subtitle=header_subtitle,
            total_items=total_items,
        ).save(frame_a_png)

        ladder_b = (
            {
                "entries": rank_ladder,
                "active_rank": int(next_rank),
                **(countdown_ladder_extra_kw or {}),
            }
            if rank_ladder is not None else None
        )
        overlay.build_frame_overlay_image(
            style,
            header_title=header_title,
            header_date=header_date,
            total_items=total_items,
            header_subtitle=header_subtitle,
            source_crop=crop_b,
            include_borders=True,
            include_header=True,
            rank_ladder=ladder_b,
        ).save(frame_b_png)

        parts = [
            *_hero_crop_base_parts(
                0, "bgA", style, cw, ch, fps,
                start_frame=start_frame_a, total_frames=n_frames, prefix="ha",
                source_crop=crop_a, face_cx=resolved_face_cx,
            ),
            *overlay._vertical_stack_base_parts(
                1, "bgB", style, cw, ch, fps,
                start_frame=0, total_frames=n_frames, prefix="hb", source_crop=crop_b,
            ),
            "[bgA][2:v]overlay=x=0:y=0:eof_action=repeat:format=auto,format=yuv420p[compA]",
            "[bgB][3:v]overlay=x=0:y=0:eof_action=repeat:format=auto,format=yuv420p[compB]",
            (
                f"[compA][compB]xfade=transition={video_transition}:duration={duration}:offset=0,"
                f"trim=end_frame={n_frames},settb=1/{fps},setpts=PTS-STARTPTS,format=yuv420p[vout]"
            ),
        ]
        with open(filter_script, "w", encoding="utf-8") as handle:
            handle.write(";\n".join(parts))

        used_codec = encoding._run_ffmpeg(
            _build_hook_trans_cmd, codec,
            (hook_raw_clip, next_raw_clip, frame_a_png, frame_b_png, filter_script, fps, out_path),
            f"SHORTS_HOOK_TRANS[{os.path.basename(out_path)}]",
        )
        if use_cache:
            segment_cache.store(encoding._piece_key("shorts_hook_trans", cache_inputs, used_codec, cache_files), out_path)
    finally:
        for tmp in temp_files:
            if tmp and os.path.exists(tmp):
                os.remove(tmp)
    return out_path


def _build_loop_trans_cmd(codec, last_raw_clip, hook_mp4, frame_a_png, filter_script, fps, out_path):
    return [
        "ffmpeg",
        *encoding.video_decoder_args(last_raw_clip), "-i", last_raw_clip,
        *encoding.video_decoder_args(hook_mp4), "-i", hook_mp4,
        "-i", frame_a_png,
        "-filter_complex_script", filter_script,
        "-map", "[vout]",
        *encoding._encode_args(codec),
        "-r", str(fps), "-fps_mode", "cfr",
        "-an",
        "-y", out_path,
    ]


def encode_loop_transition(
    style,
    last_raw_clip,
    hook_mp4,
    *,
    out_path,
    codec=None,
    video_transition="fade",
    duration=0.4,
    last_max_dur=None,
    header_title=None,
    header_date=None,
    header_subtitle=None,
    total_items=None,
    rank_ladder=None,
    last_rank=1,
    countdown_ladder_extra_kw=None,
    use_cache=False,
):
    """
    Encode the seamless end-of-#1 loop dissolve back into frame 0 of `hook_mp4`
    (the exact opening frame of the Short) so Shorts replay loops without an
    abrupt cut or black flash.
    """
    cw = int(style.get("canvas", {}).get("width", 1080))
    ch = int(style.get("canvas", {}).get("height", 1920))
    fps = int(style.get("canvas", {}).get("fps", 30))
    n_frames = max(1, round(float(duration) * fps))
    crop_a = cinema_bars.clip_picture_box(last_raw_clip)
    dur_a = encoding._effective_clip_duration(last_raw_clip, last_max_dur) or float(last_max_dur or duration)
    start_a = max(0.0, dur_a - float(duration))
    start_frame_a = max(0, round(start_a * fps))

    cache_inputs = {
        "style": style,
        "video_transition": video_transition,
        "duration": float(duration),
        "start_frame_a": start_frame_a,
        "header_title": header_title,
        "header_date": header_date,
        "header_subtitle": header_subtitle,
        "total_items": total_items,
        "rank_ladder": rank_ladder,
        "last_rank": int(last_rank),
        "countdown_ladder_extra": countdown_ladder_extra_kw,
        "clip_a": last_raw_clip,
        "hook_mp4": hook_mp4,
    }
    cache_files = ("clip_a", "hook_mp4")
    if use_cache and segment_cache.fetch(encoding._piece_key("shorts_loop_trans", cache_inputs, codec, cache_files), out_path):
        return out_path

    frame_a_png = f"{out_path}.frame_a.png"
    filter_script = f"{out_path}.filter.txt"
    temp_files = [frame_a_png, filter_script]
    try:
        ladder_a = (
            {
                "entries": rank_ladder,
                "active_rank": int(last_rank),
                **(countdown_ladder_extra_kw or {}),
            }
            if rank_ladder is not None else None
        )
        overlay.build_frame_overlay_image(
            style,
            header_title=header_title,
            header_date=header_date,
            total_items=total_items,
            header_subtitle=header_subtitle,
            source_crop=crop_a,
            include_borders=True,
            include_header=True,
            rank_ladder=ladder_a,
        ).save(frame_a_png)

        hold_dur = float(duration) + 0.1
        parts = [
            *overlay._vertical_stack_base_parts(
                0, "bgA", style, cw, ch, fps,
                start_frame=start_frame_a, total_frames=n_frames, prefix="la", source_crop=crop_a,
            ),
            "[bgA][2:v]overlay=x=0:y=0:eof_action=repeat:format=auto,format=yuv420p[compA]",
            (
                f"[1:v]trim=start_frame=0:end_frame=1,setpts=PTS-STARTPTS,"
                f"tpad=stop_mode=clone:stop_duration={hold_dur:.4f},fps={fps},"
                f"trim=end_frame={n_frames},settb=1/{fps},setpts=PTS-STARTPTS,"
                f"scale={cw}:{ch}:force_original_aspect_ratio=decrease,"
                f"pad={cw}:{ch}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,format=yuv420p[compB]"
            ),
            (
                f"[compA][compB]xfade=transition={video_transition}:duration={duration}:offset=0,"
                f"trim=end_frame={n_frames},settb=1/{fps},setpts=PTS-STARTPTS,format=yuv420p[vout]"
            ),
        ]
        with open(filter_script, "w", encoding="utf-8") as handle:
            handle.write(";\n".join(parts))

        used_codec = encoding._run_ffmpeg(
            _build_loop_trans_cmd, codec,
            (last_raw_clip, hook_mp4, frame_a_png, filter_script, fps, out_path),
            f"SHORTS_LOOP_TRANS[{os.path.basename(out_path)}]",
        )
        if use_cache:
            segment_cache.store(encoding._piece_key("shorts_loop_trans", cache_inputs, used_codec, cache_files), out_path)
    finally:
        for tmp in temp_files:
            if tmp and os.path.exists(tmp):
                os.remove(tmp)
    return out_path
