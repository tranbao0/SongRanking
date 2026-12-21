"""
Coherent single-song #2 upset cold-open hook for ranked 9:16 YouTube Shorts.

Instead of cold-starting on #10 (or flashing mismatched multi-song cuts), a
ranked Short opens at t=0.00s (zero black fade, zero blur) on #2's own MV and
matching chorus audio with its real lower-third identity (`2 | <Title> by
<Artist> | ONLY #2 - WHO BEAT IT?`, View Sources hidden during the hook). The
rank ladder shows #2 active (Seoul Rose border) and #1 as `???` (Signal Gold).
Right before the crossfade into #10, the lower bar performs the video's native
eased horizontal exit swipe and crossfades cleanly (video + audio + ladder)
into #10 while #2 remains revealed in muted text. When #2 returns later in the
countdown, a distinct non-repeating segment of its cached clip plays.
"""
from __future__ import annotations

import os
import subprocess

from render import cinema_bars, encoding, overlay, segment_cache

DEFAULT_HOOK_RANK = 2
DEFAULT_DURATION = 3.6
DEFAULT_TRANSITION_DURATION = 0.4
DEFAULT_BAR_EXIT_DURATION = 0.4
DEFAULT_HEADLINE_PREFIX = "THIS WAS ONLY "
DEFAULT_HEADLINE_HIGHLIGHT = "#2"
DEFAULT_SUBHEADLINE_PREFIX = "WHO TOOK "
DEFAULT_SUBHEADLINE_HIGHLIGHT = "#1?"
DEFAULT_LADDER_PLACEHOLDER = "???"


def hook_teaser_cfg(style) -> dict:
    """Return the `hook_teaser` config dict from `style`, or `{}`."""
    cfg = (style or {}).get("hook_teaser")
    return cfg if isinstance(cfg, dict) else {}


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


def hook_headline_segments(style, rank=DEFAULT_HOOK_RANK) -> list[tuple[str, list[int]]]:
    """Big display headline segments: e.g. `THIS WAS ONLY ` (Warm Paper) + `#2` (Signal Gold)."""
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
    """Secondary display punchline: e.g. `WHO TOOK ` (Warm Paper) + `#1?` (Seoul Rose)."""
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
    """Extra `draw_rank_ladder` kwargs for the opening hook (`#2` active only, `#1` = `???`)."""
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
    """Build the bold display lower-third bar layers for the single-song #2 upset hook."""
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
    Render the full-canvas 9:16 hook preview image: display header, rank ladder
    with #2 active and #1 as `???`, MV hairlines for `source_crop`, and the
    0-px-aligned lower-third upset bar (`2 | <Title> by <Artist> | ONLY #2 - WHO BEAT IT?`).
    """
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


def extract_countdown_segment(raw_clip, out_path, *, hook_total_dur, clip_duration):
    """
    Slice a distinct non-repeating segment of #2's cached raw clip for its
    later countdown slot when enough footage exists. Prefers starting at
    `clip_duration` (e.g. 4.5s into a 15s chorus clip) or right after the hook;
    returns `raw_clip` unchanged if the source clip is too short to split.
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
    res = subprocess.run(
        [
            "ffmpeg", "-v", "error",
            *encoding.video_decoder_args(raw_clip),
            "-i", raw_clip,
            "-ss", f"{offset:.3f}",
            "-t", f"{seg_dur:.3f}",
            "-c:v", "libx264", "-crf", "14", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "384k",
            "-y", out_path,
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if res.returncode != 0 or not os.path.isfile(out_path):
        return raw_clip
    return out_path


def build_hook_filter_complex(
    body_frames, exit_start_frame, bar_y, style, cw, ch, fps, *, source_crop=None, has_bar_exit=True,
) -> str:
    """
    Single-pass FFmpeg filter_complex for the coherent single-song #2 hook:
      [0:v] = #2 raw clip trimmed to `body_frames`
      [1:v] = static frame overlay PNG (display header + #2-active/#1-??? ladder + MV borders)
      [2:v] = static hook lower-third bar strip PNG (shown on frames [0, exit_start_frame))
      [3:v] = optional eased bar exit RGBA .mov (shown on frames [exit_start_frame, body_frames))
    """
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

    hook_rank = int(hook_song["rank"])
    cache_inputs = {
        "style": style,
        "hook_rank": hook_rank,
        "hook_title": hook_song.get("title") or "",
        "hook_artist": hook_song.get("artist") or "",
        "body_frames": body_frames,
        "exit_frames": exit_frames,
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

    crop = cinema_bars.clip_picture_box(hook_raw_clip)
    frame_png = f"{out_path}.frame.png"
    bar_png = f"{out_path}.bar.png"
    bar_exit_mov = f"{out_path}.bar_exit.mov" if exit_frames > 0 else None
    filter_script = f"{out_path}.filter.txt"
    temp_files = [frame_png, bar_png, filter_script]
    if bar_exit_mov:
        temp_files.append(bar_exit_mov)
    try:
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
