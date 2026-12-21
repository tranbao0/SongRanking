"""
High-energy 0-2s opening hook teaser for ranked 9:16 YouTube Shorts.

Instead of cold-starting on #10 (often the quietest or least-known song in a
Top 10), a ranked Short opens at t=0.00s (zero black fade, zero blur) with a
fast 3-cut hype montage of top hits from ranks #2..#5 (preferring distinct
artists, ending on #2, and never spoiling #1) paired with #2's continuous
chorus audio and a data-driven #1 mystery bar showing #1's exact view count
and View Sources breakdown (`WHO TAKES #1?` / `#1 VIEWS: ...`). At t=1.80s it
hard-cuts directly into #10 with zero layout shift.
"""
from __future__ import annotations

import os

from render import cinema_bars, encoding, overlay, segment_cache

DEFAULT_CUT_DURATION = 0.6
DEFAULT_CUT_COUNT = 3
DEFAULT_HEADLINE = "WHO TAKES #1?"
DEFAULT_VIEWS_LABEL = "#1 VIEWS:"
DEFAULT_RANK_GLYPH = "?"
DEFAULT_LADDER_PLACEHOLDER = "???"


def hook_teaser_cfg(style) -> dict:
    """Return the `hook_teaser` config dict from `style`, or `{}`."""
    cfg = (style or {}).get("hook_teaser")
    return cfg if isinstance(cfg, dict) else {}


def hook_teaser_applies(style, countdown, *, ranked=True) -> bool:
    """
    True when a ranked vertical-stack Short should open with the fast-cut hook
    teaser: enabled in `style["hook_teaser"]`, ranked, reverse countdown with
    at least 4 songs, and rank #1 present.
    """
    if not ranked or not overlay.is_vertical_stack(style):
        return False
    cfg = hook_teaser_cfg(style)
    if not cfg.get("enabled", False):
        return False
    songs = list(countdown or ())
    if len(songs) < 4:
        return False
    ranks = {int(s["rank"]) for s in songs if s.get("rank") is not None}
    return 1 in ranks and any(r >= 2 for r in ranks)


def _artist_key(song) -> str:
    return " ".join(str(song.get("artist") or "").casefold().split())


def select_hook_songs(countdown, *, cut_count=DEFAULT_CUT_COUNT) -> list[dict]:
    """
    Choose up to `cut_count` songs from `countdown` for the opening visual
    montage, NEVER including rank #1 so #1 stays unspoiled.

    Always places the highest available non-#1 rank (normally #2) last so the
    montage builds upward and #2 supplies the continuous chorus audio bed.
    Prefers distinct artists from ranks #2..#5 so viewers flash-see multiple
    major fandoms; falls back to adjacent top ranks when a chart shares one act.
    Returns songs in montage play order (lowest rank first, #2 last).
    """
    n_cuts = max(1, int(cut_count))
    non_top = sorted(
        (s for s in (countdown or ()) if int(s["rank"]) > 1),
        key=lambda s: int(s["rank"]),
    )
    if not non_top:
        return []
    if len(non_top) <= n_cuts:
        return list(reversed(non_top))

    # Anchor on #2 (best non-#1 hit), then prefer distinct artists from #3..#5,
    # widening to remaining ranks before falling back to repeat-artist top hits.
    chosen = [non_top[0]]
    seen_artists = {_artist_key(non_top[0])}
    pool = non_top[1:min(len(non_top), max(5, n_cuts + 2))]
    for song in pool:
        if len(chosen) >= n_cuts:
            break
        key = _artist_key(song)
        if key and key not in seen_artists:
            chosen.append(song)
            seen_artists.add(key)
    if len(chosen) < n_cuts:
        for song in non_top[1:]:
            if len(chosen) >= n_cuts:
                break
            if song in chosen:
                continue
            key = _artist_key(song)
            if key and key not in seen_artists:
                chosen.append(song)
                seen_artists.add(key)
    if len(chosen) < n_cuts:
        for song in non_top[1:]:
            if len(chosen) >= n_cuts:
                break
            if song not in chosen:
                chosen.append(song)
    # Play order: build up from lower rank toward #2.
    chosen.sort(key=lambda s: int(s["rank"]), reverse=True)
    return chosen


def hook_audio_song(hook_songs):
    """The song supplying the continuous chorus audio bed (always the final cut, #2)."""
    return hook_songs[-1] if hook_songs else None


def build_hook_overlay_image(
    style,
    *,
    top_views,
    view_sources=None,
    header_title=None,
    header_date=None,
    header_subtitle=None,
    total_items=None,
    source_crop=None,
    rank_ladder=None,
):
    """
    Render the full-canvas 9:16 hook overlay PNG: display header, rank ladder
    with #1 highlighted as `???`, MV hairlines for `source_crop`, and the
    0-px-aligned lower-third hook bar (`? | WHO TAKES #1? | #1 VIEWS: ...`).
    """
    cfg = hook_teaser_cfg(style)
    teaser_text = str(cfg.get("ladder_placeholder", DEFAULT_LADDER_PLACEHOLDER))
    ladder_arg = (
        {"entries": rank_ladder, "active_rank": None, "teaser_rank": 1, "teaser_text": teaser_text}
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
    layers = overlay._build_vertical_ranked_bar_layers(
        style,
        rank=str(cfg.get("rank_glyph", DEFAULT_RANK_GLYPH)),
        title=str(cfg.get("headline", DEFAULT_HEADLINE)),
        artist="",
        views=int(top_views),
        view_sources=view_sources,
        views_label=str(cfg.get("views_label", DEFAULT_VIEWS_LABEL)),
    )
    band_top = layers["band_top"]
    img.alpha_composite(layers["base_plane"], (0, band_top))
    img.alpha_composite(layers["content_plane"], (0, band_top))
    return img


def build_hook_filter_complex(
    n_cuts, cut_frames, style, cw, ch, fps, *, source_crops=None, overlay_indices=None,
) -> str:
    """
    Build the single-pass FFmpeg filter_complex that trims `n_cuts` raw video
    inputs `[0:v]..[n-1:v]` to `cut_frames` each, stacks each into the 9:16
    ambient backdrop + MV frame, composites its hook overlay PNG, and concats
    them into `[vout]` with exact whole frame count `n_cuts * cut_frames`.
    """
    crops = list(source_crops) if source_crops is not None else [None] * n_cuts
    ov_indices = list(overlay_indices) if overlay_indices is not None else [n_cuts] * n_cuts
    parts = []
    # Split any shared static overlay input so every overlay filter gets a unique pad.
    counts = {}
    for idx in ov_indices:
        counts[idx] = counts.get(idx, 0) + 1
    ov_pads = {}
    for idx, cnt in counts.items():
        if cnt > 1:
            pads = [f"hov_{idx}_{k}" for k in range(cnt)]
            parts.append(f"[{idx}:v]split={cnt}{''.join(f'[{p}]' for p in pads)}")
            ov_pads[idx] = pads
        else:
            ov_pads[idx] = [f"{idx}:v"]

    out_tags = []
    for i in range(n_cuts):
        base_tag = f"hbase{i}"
        cut_tag = f"hcut{i}"
        ov_pad = ov_pads[ov_indices[i]].pop(0)
        parts.extend(
            overlay._vertical_stack_base_parts(
                i, base_tag, style, cw, ch, fps,
                total_frames=cut_frames, prefix=f"h{i}", source_crop=crops[i],
            )
        )
        parts.append(
            f"[{base_tag}][{ov_pad}]overlay=x=0:y=0:eof_action=repeat:format=auto,"
            f"format=yuv420p[{cut_tag}]"
        )
        out_tags.append(f"[{cut_tag}]")
    if len(out_tags) == 1:
        parts.append(f"{out_tags[0]}copy[vout]")
    else:
        parts.append(f"{''.join(out_tags)}concat=n={len(out_tags)}:v=1:a=0[vout]")
    return ";\n".join(parts)


def _build_hook_cmd(codec, clip_paths, overlay_paths, filter_script, fps, out_path):
    cmd = ["ffmpeg"]
    for path in clip_paths:
        cmd.extend(["-i", path])
    for path in overlay_paths:
        cmd.extend(["-i", path])
    cmd.extend([
        "-filter_complex_script", filter_script,
        "-map", "[vout]",
        *encoding._encode_args(codec),
        "-r", str(fps), "-fps_mode", "cfr",
        "-an",
        "-y", out_path,
    ])
    return cmd


def _song_views(song) -> int:
    meta = song.get("_meta")
    if isinstance(meta, dict) and meta.get("views") is not None:
        return int(meta["views"])
    return int(song["views"])


def _raw_clip_for_rank(raw_by_rank, rank):
    if rank in raw_by_rank:
        return raw_by_rank[rank]
    int_rank = int(rank)
    if int_rank in raw_by_rank:
        return raw_by_rank[int_rank]
    return raw_by_rank[str(int_rank)]


def encode_shorts_hook(
    style,
    hook_songs,
    raw_by_rank,
    top_song,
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
    Render the video-only opening hook teaser MP4 at `out_path`.
    Returns `(out_path, total_frames)` where `total_frames = len(hook_songs) * cut_frames`.
    """
    cfg = hook_teaser_cfg(style)
    cw = int(style.get("canvas", {}).get("width", 1080))
    ch = int(style.get("canvas", {}).get("height", 1920))
    fps = int(style.get("canvas", {}).get("fps", 30))
    cut_dur = float(cfg.get("cut_duration", DEFAULT_CUT_DURATION))
    cut_frames = max(1, round(cut_dur * fps))
    clip_paths = [_raw_clip_for_rank(raw_by_rank, song["rank"]) for song in hook_songs]
    total_frames = len(clip_paths) * cut_frames

    top_views = _song_views(top_song)
    cache_inputs = {
        "style": style,
        "cut_frames": cut_frames,
        "top_views": top_views,
        "view_sources": top_song.get("view_sources"),
        "header_title": header_title,
        "header_date": header_date,
        "header_subtitle": header_subtitle,
        "total_items": total_items,
        "rank_ladder": rank_ladder,
        "clip_count": len(clip_paths),
        **{f"clip_{i}": path for i, path in enumerate(clip_paths)},
    }
    cache_files = tuple(f"clip_{i}" for i in range(len(clip_paths)))
    if use_cache and segment_cache.fetch(encoding._piece_key("shorts_hook", cache_inputs, codec, cache_files), out_path):
        encoding._log(f"  [hook] Reused cached hook teaser -> {out_path}")
        return out_path, total_frames

    crops = [cinema_bars.clip_picture_box(path) for path in clip_paths]
    # Deduplicate overlay PNGs by effective MV picture rect so cuts with identical
    # framing share one PNG input.
    rect_to_ov_idx = {}
    overlay_paths = []
    overlay_indices = []
    filter_script = f"{out_path}.filter.txt"
    temp_files = [filter_script]
    try:
        for i, crop in enumerate(crops):
            rect = overlay.vertical_picture_rect(style, crop)
            if rect not in rect_to_ov_idx:
                ov_path = f"{out_path}.ov_{len(overlay_paths)}.png"
                build_hook_overlay_image(
                    style,
                    top_views=top_views,
                    view_sources=top_song.get("view_sources"),
                    header_title=header_title,
                    header_date=header_date,
                    header_subtitle=header_subtitle,
                    total_items=total_items,
                    source_crop=crop,
                    rank_ladder=rank_ladder,
                ).save(ov_path)
                rect_to_ov_idx[rect] = len(clip_paths) + len(overlay_paths)
                overlay_paths.append(ov_path)
                temp_files.append(ov_path)
            overlay_indices.append(rect_to_ov_idx[rect])

        graph = build_hook_filter_complex(
            len(clip_paths), cut_frames, style, cw, ch, fps,
            source_crops=crops, overlay_indices=overlay_indices,
        )
        with open(filter_script, "w", encoding="utf-8") as handle:
            handle.write(graph)

        used_codec = encoding._run_ffmpeg(
            _build_hook_cmd, codec,
            (clip_paths, overlay_paths, filter_script, fps, out_path),
            f"SHORTS_HOOK[{os.path.basename(out_path)}]",
        )
        if use_cache:
            segment_cache.store(encoding._piece_key("shorts_hook", cache_inputs, used_codec, cache_files), out_path)
    finally:
        for tmp in temp_files:
            if tmp and os.path.exists(tmp):
                os.remove(tmp)
    return out_path, total_frames
